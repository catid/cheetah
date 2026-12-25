#if defined(__x86_64__) || defined(_M_X64)

#include "core/regime1_gf256_lch.hpp"
#include "regime0/regime0_kernels_gfni.hpp"
#include "regime1_kernels_gfni.hpp"
#include "shard_ec/shard_ec_kernels.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <stdexcept>
#include <vector>

#include "core/nothrow_vec.hpp"
#include "core/quotient_repair.hpp"
#include "core/topology.hpp"

namespace cheetah_core {
#if defined(CHEETAH_INSTANTIATE_AVX512_GFNI)
namespace r1_avx512_detail {
using namespace cheetah_core::r1_avx512_gfni;
#else
namespace {
using namespace cheetah_core::r1_gfni;
#endif

struct R1DirectByteCmpSec {
    CHEETAH_FORCE_INLINE uint8_t xor_cmp_or_reduce(const uint8_t* a,
                                                  const uint8_t* b,
                                                  size_t len) const noexcept {
#if defined(CHEETAH_INSTANTIATE_AVX512_GFNI)
        return cheetah_core::r0_avx512_gfni::xor_cmp_or_reduce(a, b, len);
#else
        return cheetah_core::r0_gfni::xor_cmp_or_reduce(a, b, len);
#endif
    }
};
inline constexpr R1DirectByteCmpSec kR1DirectByteCmpSec{};
#define CHEETAH_R1_SEC_KERNELS() kR1DirectByteCmpSec

template <typename Fn>
CHEETAH_NOINLINE void r1_invoke_1t_range(const Fn& fn, size_t off, size_t len) {
    fn(off, len);
}

template <typename TileFn>
CHEETAH_NOINLINE void r1_invoke_1t_tiles(const TileFn& tile_fn,
                                         uint8_t* slab_base,
                                         size_t shard_bytes,
                                         size_t tile,
                                         size_t num_tiles) {
    for (size_t t = 0u; t < num_tiles; ++t) {
        const size_t off = t * tile;
        const size_t len = std::min(tile, shard_bytes - off);
        (void)tile_fn(slab_base, off, len, 0u, 1u, nullptr);
    }
}

template <typename Fn>
[[nodiscard]] CHEETAH_NOINLINE bool r1_pool_dispatch_subset(PinnedThreadPool* pool,
                                                            uint32_t nt,
                                                            const Fn& fn) noexcept {
    return pool->dispatch_subset(
        nt, [&fn](uint32_t rank, uint32_t nthr, const ThreadContext& ctx) noexcept {
            fn(rank, nthr, ctx);
        });
}

template <typename Fn>
[[nodiscard]] CHEETAH_NOINLINE bool r1_pool_dispatch_chunks(PinnedThreadPool* pool,
                                                            size_t num_chunks,
                                                            const Fn& fn) noexcept {
    return pool->dispatch_shard_chunk_parallel(
        num_chunks, [&fn](const ThreadContext& ctx, size_t sb, size_t se) noexcept {
            fn(ctx, sb, se);
        });
}

template <typename Fn>
[[nodiscard]] CHEETAH_NOINLINE bool r1_pool_dispatch_butterfly(PinnedThreadPool* pool,
                                                               const Fn& fn) noexcept {
    return pool->dispatch_butterfly_parallel([&fn](const ThreadContext& ctx) noexcept {
        fn(ctx);
    });
}

template <typename Fn>
[[nodiscard]] CHEETAH_NOINLINE bool r1_pool_dispatch_2d(PinnedThreadPool* pool,
                                                        size_t num_tiles,
                                                        const Fn& fn) noexcept {
    return pool->dispatch_2d_ccd_hybrid(
        num_tiles, [&fn](const ThreadContext& ctx, size_t tb, size_t te) noexcept {
            fn(ctx, tb, te);
        });
}

inline GF256DecoupledF4Prepared prepare_gf256_decoupled_f4(uint8_t mu0, uint8_t omega) noexcept {
    if (mu0 == 0) return GF256DecoupledF4Prepared{0, 0, 0, omega};
    const uint8_t k2 = static_cast<uint8_t>(gf256_square(mu0) ^ mu0);
    const uint8_t k3 = gf256_mul(mu0, k2);
    return GF256DecoupledF4Prepared{mu0, k2, k3, omega};
}

inline constexpr uint32_t kOrder8 = 256u;
inline constexpr uint32_t kModulus8 = 255u;
inline constexpr uint32_t kMaxBaryE = 24u;
inline constexpr uint32_t kSpilloverCauchyMaxD = 32u;
inline constexpr uint64_t kSpilloverCauchyMaxEntries = 131072ull;

enum class SpilloverMode : uint8_t {
    None = 0,
    Cauchy = 1,
    MiniLCH = 2
};

// Canonical GF(2^8) (0x11D) Cantor basis imported from cheetah_core::kCantor8
// (s_j(v_j) == 1 for j = 0..7; all 4 even stage pairs F_4-decoupled with omega = kF4_W = 0xD7).
using cheetah_core::kCantor8;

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
    // Use countl_zero (bsr 0f bd) rather than countr_zero so -mtune=znver5 never emits tzcnt (f3 0f bc).
    return (p <= 1u) ? 0u : (31u - static_cast<uint32_t>(std::countl_zero(p)));
}

inline size_t clamp_tile_bytes(size_t chunk_bytes) noexcept {
    if (chunk_bytes < 64u) return 64u;
    return chunk_bytes & ~size_t(63u);
}

inline size_t align64(size_t n) noexcept {
    return (n + 63u) & ~size_t(63u);
}

struct R1SubWorkspaceView {
    CodecWorkspace ws{};
    R1SubWorkspaceView(uint8_t* p, size_t n) noexcept {
        ws.storage.ptr = p;
        ws.storage.size = n;
    }
    ~R1SubWorkspaceView() noexcept {
        ws.storage.ptr = nullptr;
        ws.storage.size = 0u;
    }
    R1SubWorkspaceView(const R1SubWorkspaceView&) = delete;
    R1SubWorkspaceView& operator=(const R1SubWorkspaceView&) = delete;
};

inline bool is_aligned64_ptr(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & size_t{63u}) == 0u;
}

inline bool all_ptrs_aligned64_at(uint8_t* const* dsts,
                                  uint32_t count,
                                  size_t off,
                                  const uint8_t* write_mask = nullptr) noexcept {
    for (uint32_t i = 0u; i < count; ++i) {
        if (write_mask && write_mask[i] == 0u) continue;
        if (dsts[i] != nullptr && !is_aligned64_ptr(dsts[i] + off)) {
            return false;
        }
    }
    return true;
}

inline size_t r1_phys_bytes64(size_t shard_bytes) noexcept {
    if (shard_bytes == 0u) return 0u;
    return (shard_bytes <= (std::numeric_limits<size_t>::max() - size_t{63u}))
               ? std::max<size_t>(size_t{64u}, (shard_bytes + size_t{63u}) & ~size_t{63u})
               : (shard_bytes & ~size_t{63u});
}

CHEETAH_NOINLINE_NOVEC void r1_raid5_xor_batch_tail(uint8_t* dst,
                                                    const uint8_t* const* srcs,
                                                    uint32_t cnt,
                                                    size_t tail_off,
                                                    size_t tail,
                                                    bool first_batch) noexcept {
    if (cnt == 0u) {
        if (first_batch) std::memset(dst + tail_off, 0, tail);
        return;
    }
    alignas(64) uint8_t dst_pkt[64]{};
    alignas(64) uint8_t src_pkts[8][64];
    const uint8_t* sp[8];
    for (uint32_t u = 0u; u < 8u; ++u) sp[u] = src_pkts[u];
    if (!first_batch) {
        std::memcpy(dst_pkt, dst + tail_off, tail);
    }
    for (uint32_t jb = 0u; jb < cnt; jb += 8u) {
        const uint32_t jcnt = std::min<uint32_t>(8u, cnt - jb);
        for (uint32_t u = 0u; u < jcnt; ++u) {
            std::memcpy(src_pkts[u], srcs[jb + u] + tail_off, tail);
        }
        raid5_xor_batch_avx2(dst_pkt, sp, jcnt, 0u, 64u, first_batch && (jb == 0u), false);
    }
    std::memcpy(dst + tail_off, dst_pkt, tail);
}

inline void r1_raid5_xor_batch(uint8_t* dst,
                               const uint8_t* const* srcs,
                               uint32_t cnt,
                               size_t off,
                               size_t len,
                               bool first_batch,
                               bool nt_store) noexcept {
    const size_t bulk = len & ~size_t{63u};
    if (bulk > 0u) [[likely]] {
        const bool eff_nt = nt_store && is_aligned64_ptr(dst + off);
        raid5_xor_batch_avx2(dst, srcs, cnt, off, bulk, first_batch, eff_nt);
    }
    if (const size_t tail = len & size_t{63u}; tail > 0u) [[unlikely]] {
        r1_raid5_xor_batch_tail(dst, srcs, cnt, off + bulk, tail, first_batch);
    }
}

[[nodiscard]] inline bool barrier_sync_r1(SpinBarrier* bar) noexcept {
    return (bar == nullptr) || bar->try_arrive_and_wait();
}

inline constexpr size_t kR1StackSlabBytes = size_t{2048u};

template <typename TileFn>
#if defined(_MSC_VER)
__declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
void run_r1_stack_slab_range(size_t my_off,
                             size_t my_end,
                             size_t eff_tile,
                             TileFn&& tile_fn) {
    alignas(64) uint8_t stack_slab[kR1StackSlabBytes];
    const size_t my_len = my_end - my_off;
    const size_t k = (my_len + eff_tile - 1u) / eff_tile;
    if (k <= 1u) {
        (void)tile_fn(stack_slab, my_off, my_len, 0u, 1u, nullptr);
        return;
    }
    const size_t stripes = my_len >> 6;
    const size_t sub_b = stripes / k;
    const size_t sub_r = stripes % k;
    size_t cur_off = my_off;
    for (size_t i = 0u; i < k; ++i) {
        const size_t cur_len = (sub_b + (i < sub_r ? 1u : 0u)) << 6;
        (void)tile_fn(stack_slab, cur_off, cur_len, 0u, 1u, nullptr);
        cur_off += cur_len;
    }
}

// Fast division-free Mersenne mod-255 reduction for v < 65536 (since 2^8 == 1 mod 255).
inline uint8_t mod_255_u32(uint32_t v) noexcept {
    v = (v & 255u) + (v >> 8);
    v = (v & 255u) + (v >> 8);
    if (v >= 255u) v -= 255u;
    return static_cast<uint8_t>(v);
}

[[nodiscard]] bool formal_deriv_parallel_r1(uint8_t* slab,
                              uint32_t n,
                              size_t stride,
                              bool all_unit_deriv,
                              const uint8_t* deriv_scale,
                              uint32_t lt,
                              uint32_t ts,
                              SpinBarrier* bar) noexcept {
    if (n == 0) return true;
    if (n == 1u) {
        if (lt == 0) std::memset(slab, 0, stride);
        if (ts > 1u && !barrier_sync_r1(bar)) return false;
        return true;
    }
    if (ts <= 1u || !bar) {
        if (all_unit_deriv) {
            formal_deriv_cantor_range_avx2(slab, n, stride, 0, stride);
        } else {
            for (uint32_t r = 0; r < n; ++r) {
                formal_deriv_general_row_gfni(slab, r, n, stride, 0, stride, deriv_scale);
            }
        }
        return true;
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
        if (!barrier_sync_r1(bar)) return false;
        return true;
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
        if (!barrier_sync_r1(bar)) return false;
    }
    if (lt == 0) {
        std::memset(slab + static_cast<size_t>(n - 1u) * stride, 0, stride);
    }
    if (!barrier_sync_r1(bar)) return false;
    return true;
}

inline Regime1Profile choose_profile_auto(uint32_t K, uint32_t R) noexcept {
    // Stage 3: 100% Zero-MidRateFull across all (K, R) via Spillover Block-0!
    return (R <= K) ? Regime1Profile::HighRate : Regime1Profile::LowRate;
}

// Find smallest power-of-two u in [2, T/2] with h = T - u <= M such that
// k = M - h is either 0 or a power of two < u (C-2b aligned-block spillover).
inline uint32_t find_aligned_spillover_u(uint32_t T, uint32_t M) noexcept {
    if (T < 4u || M >= T) return 0u;
    for (uint32_t u = 2u; u <= (T >> 1); u <<= 1u) {
        const uint32_t h = T - u;
        if (M < h) continue;  // Mandatory M >= h check before unsigned k = M - h.
        const uint32_t k = M - h;
        if (k == 0u || (k < u && (k & (k - 1u)) == 0u)) {
            return u;
        }
    }
    return 0u;
}

}  // namespace

#if defined(CHEETAH_INSTANTIATE_AVX512_GFNI)
using namespace r1_avx512_detail;
#endif

#if !defined(CHEETAH_INSTANTIATE_AVX512_GFNI)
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
#endif  // !defined(CHEETAH_INSTANTIATE_AVX512_GFNI)

#if defined(CHEETAH_INSTANTIATE_AVX512_GFNI)
namespace avx512_backend {
#endif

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
    uint32_t aligned_spill_u = 0;
    uint32_t aligned_spill_a = 0;
    uint32_t aligned_spill_h = 0;
    uint32_t aligned_spill_k = 0;
    uint32_t aligned_spill_b = 0;
    Regime1Profile profile = Regime1Profile::HighRate;

    uint32_t chunk_bytes = 4096;
    uint32_t num_threads_hint = 1;
    uint32_t hw_num_ccds = 1;
    size_t hw_l2_bytes = size_t{1024u} * 1024u;
    size_t hw_l3_bytes_per_ccd = size_t{32u} * 1024u * 1024u;
    ParallelStrategy strategy = ParallelStrategy::ShardChunkParallel;
    uint8_t nt_policy = 0u;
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

    bool init_oom = false;

    // Static Block-0 Spillover Interpolation tables (Cauchy or Mini-LCH).
    NothrowVec<uint8_t> spill_cauchy{};
    NothrowVec<uint8_t> spill_mini_lam_surv{};
    NothrowVec<uint8_t> spill_mini_inv_lam_d{};

    // Precomputed MidRateFull systematic encode multipliers (zero FWHT at encode time!).
    std::array<uint8_t, 256> mid_enc_surv_lam{};
    std::array<uint8_t, 256> mid_enc_inv_ld{};
    // Precomputed HighRate Alg-5 block reveal factors c_T / S_T(subspace_pt[blk * T]).
    std::array<uint8_t, 256> high_blk_factor{};
    alignas(64) uint8_t lch_col_mat_[32 * 8]{};
    alignas(64) uint8_t lch_row_mat_[8 * 32]{};
    bool has_direct_lch_mat_ = false;
    bool has_col_lch_mat_ = false;
    bool lch_row0_ones_ = false;
    bool lch_col0_ones_ = false;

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

    // Direct GFNI SIMD locator over subspace_pt[0..n_par-1] (0 heap allocations, ~25-50x faster than scalar FWHT!).
    void eval_locator_logs(
        const uint8_t* erased_parent, uint8_t* out_logs) const noexcept {
        gf256_eval_locator_logs_gfni(
            erased_parent, subspace_pt.data(), kGF256Tables.log_table, n_par, out_logs);
    }

    void eval_block0_locator_logs(
        const uint8_t* erased_b0, uint8_t* out_logs) const noexcept {
        gf256_eval_locator_logs_gfni(
            erased_b0, subspace_pt.data(), kGF256Tables.log_table, block, out_logs);
    }

    [[nodiscard]] CHEETAH_NOINLINE_NOVEC bool init_spillover_static() noexcept {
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
                if (!spill_cauchy.try_resize(static_cast<size_t>(M) * d)) { init_oom = true; return false; }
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
                if (!spill_mini_lam_surv.try_resize(d)) { init_oom = true; return false; }
                for (uint32_t j = 0u; j < d; ++j) {
                    spill_mini_lam_surv[j] = kGF256Tables.exp_table[logs[M + j]];
                }
                if (!spill_mini_inv_lam_d.try_resize(M)) { init_oom = true; return false; }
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
                if (!spill_cauchy.try_resize(static_cast<size_t>(d) * K)) { init_oom = true; return false; }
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
                if (!spill_mini_lam_surv.try_resize(K)) { init_oom = true; return false; }
                for (uint32_t i = 0u; i < K; ++i) {
                    spill_mini_lam_surv[i] = kGF256Tables.exp_table[logs[i]];
                }
                if (!spill_mini_inv_lam_d.try_resize(d)) { init_oom = true; return false; }
                for (uint32_t j = 0u; j < d; ++j) {
                    spill_mini_inv_lam_d[j] = kGF256Tables.exp_table[kModulus8 - logs[K + j]];
                }
            }
        }
        return true;
    }

    CHEETAH_NOINLINE_NOVEC bool init(
        const ScheduleConfig& cfg, bool nt_stores, Regime1Profile force_profile) {
        N = cfg.N;
        K = cfg.K;
        M = cfg.N - cfg.K;
        if (cfg.basis.affine_shift > 0xFFu) {
            return false;
        }
        gamma = static_cast<uint8_t>(cfg.basis.affine_shift);
        use_nt_stores = nt_stores;
        chunk_bytes = static_cast<uint32_t>(clamp_tile_bytes(cfg.chunk_bytes));
        num_threads_hint = std::max<uint32_t>(1u, cfg.num_threads);
        strategy = cfg.parallel_strategy;
        nt_policy = cfg.nt_policy;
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
                return false;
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
            return false;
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
                    return false;
                }
                const uint8_t v8 = static_cast<uint8_t>(raw_v);
                if (!try_insert(v8)) {
                    return false;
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
                return false;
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
                    return false;
                }
                n_par = std::min<uint32_t>(kOrder8, next_pow2_u32(block + K));
                bulk_k = std::min<uint32_t>(K, n_par - block);
                spill = K - bulk_k;
                spill_d = block - M;
                has_spillover = (spill > 0u);
            } else if (profile == Regime1Profile::LowRate) {
                block = next_pow2_u32(K);
                if (block >= kOrder8) {
                    return false;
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
        aligned_spill_u = 0u;
        aligned_spill_a = 0u;
        aligned_spill_h = 0u;
        aligned_spill_k = 0u;
        aligned_spill_b = 0u;
        if (profile == Regime1Profile::HighRate && has_spillover && !has_gl8_conj) {
            aligned_spill_u = find_aligned_spillover_u(block, M);
            if (aligned_spill_u >= 2u) {
                aligned_spill_a = log2_pow2_u32(aligned_spill_u);
                aligned_spill_h = block - aligned_spill_u;
                aligned_spill_k = M - aligned_spill_h;
                aligned_spill_b = (aligned_spill_k > 0u) ? log2_pow2_u32(aligned_spill_k) : 0u;
            }
        }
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
            if (!init_spillover_static()) return false;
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
        high_blk_factor.fill(0u);
        if (profile == Regime1Profile::HighRate && block > 0u) {
            const uint8_t c_t = c[block_dim];
            const uint32_t nb = n_par / block;
            for (uint32_t blk = 1u; blk < nb; ++blk) {
                high_blk_factor[blk] = gf256_div(c_t, eval_s(block_dim, subspace_pt[blk * block]));
            }
        }

        // C-16: Precompute exact LCH generator matrix in both row-major and column-major layout
        // for small K <= 32, 2 <= M <= 8 (<= 256 B, e.g. AUTO 10+6, 26+6, 32+4, 32+5!) so encode &
        // verify_fused evaluate exact LCH parity via 1-pass pretransposed GFNI with 0 slab traffic!
        if (!has_gl8_conj && K >= 1u && K <= 32u && M >= 2u && M <= 8u) {
            alignas(64) uint8_t basis_data[32][64]{};
            alignas(64) uint8_t basis_par[8][64]{};
            const uint8_t* d_ptrs[32];
            uint8_t* p_ptrs[8];
            for (uint32_t j = 0u; j < K; ++j) {
                basis_data[j][j] = 1u;
                d_ptrs[j] = basis_data[j];
            }
            for (uint32_t r = 0u; r < M; ++r) {
                p_ptrs[r] = basis_par[r];
            }
            const size_t init_ws_b = required_workspace_bytes(64u);
            if (init_ws_b != kWorkspaceOverflow) {
                const size_t cap64 = std::max<size_t>(size_t{64u}, align64(init_ws_b));
                AlignedBuffer raw_ws = allocate_aligned_buffer(cap64, /*use_hugepage=*/false, /*populate=*/false);
                if (!raw_ws) {
                    init_oom = true;
                    return false;
                }
                std::memset(raw_ws.ptr, 0, cap64);
                R1SubWorkspaceView tmp_view(raw_ws.ptr, cap64);
                if (encode_aligned_internal(d_ptrs, p_ptrs, nullptr, 64u, tmp_view.ws, nullptr, 0u,
                                            /*allow_null_data=*/false, /*allow_nt=*/false) ==
                    CodecStatus::Ok) {
                    lch_row0_ones_ = true;
                    lch_col0_ones_ = true;
                    for (uint32_t r = 0u; r < M; ++r) {
                        for (uint32_t j = 0u; j < K; ++j) {
                            const uint8_t g_rj = basis_par[r][j];
                            lch_row_mat_[r * K + j] = g_rj;
                            lch_col_mat_[j * M + r] = g_rj;
                            if (r == 0u && g_rj != 1u) lch_row0_ones_ = false;
                            if (j == 0u && g_rj != 1u) lch_col0_ones_ = false;
                        }
                    }
                    has_direct_lch_mat_ = true;
                    has_col_lch_mat_ = (M >= 2u && M <= 8u);
                }
            }
        }
            return true;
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

    // Dynamic DRAM-threshold NT activation: activate streaming NT egress when explicitly requested,
    // when S >= 64 KiB with total stripe >= 4 MiB on zero-spillover codes (eliminating cold-DRAM
    // parity RFOs on e.g. 64+16 @ 64K/256K while preserving L3 residency on spillover codes like
    // 200+50 @ 64K), OR when total stripe reaches active CCD L3 capacity.
    inline bool effective_nt_for(size_t shard_bytes, PinnedThreadPool* pool) const noexcept {
        if (nt_policy == 1u) return false;
        if (use_nt_stores || nt_policy == 2u) return true;
        if (shard_bytes < size_t{65536u} || N == 0u) return false;
        const bool is_mt = (pool != nullptr && pool->num_threads() > 1u &&
                            strategy != ParallelStrategy::SingleThread);
        if (!is_mt && !has_spillover) {
            const uint64_t min_for_4m =
                (uint64_t{4u} * 1024u * 1024u - 1u) / static_cast<uint64_t>(N) + 1u;
            if (static_cast<uint64_t>(shard_bytes) >= min_for_4m) {
                return true;
            }
        }
        const uint32_t eff_ccds = is_mt ? std::max<uint32_t>(1u, pool->num_active_ccds()) : 1u;
        const uint64_t per_ccd = static_cast<uint64_t>(hw_l3_bytes_per_ccd);
        const uint64_t ccd_cnt = static_cast<uint64_t>(eff_ccds);
        if (per_ccd == 0u || ccd_cnt > std::numeric_limits<uint64_t>::max() / per_ccd) {
            return false;
        }
        const uint64_t l3_total = ccd_cnt * per_ccd;
        const uint64_t half_l3 = l3_total >> 1u;
        if (half_l3 == 0ULL) return false;
        return static_cast<uint64_t>(shard_bytes) > (half_l3 / static_cast<uint64_t>(N));
    }

    inline void store_shard_slice(uint8_t* dst_shard,
                                  const uint8_t* src,
                                  size_t off,
                                  size_t len,
                                  bool nt_store) const noexcept {
        const bool eff_nt = nt_store && is_aligned64_ptr(dst_shard + off);
        if (has_gl8_conj) {
            gf256_scale_gl8_store_gfni(dst_shard + off, src, 1u, gl8_inv, len, eff_nt);
        } else if (eff_nt) {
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
        const bool eff_nt = nt_store && is_aligned64_ptr(dst_shard + off);
        if (has_gl8_conj) {
            gf256_scale_gl8_store_gfni(dst_shard + off, src, scale, gl8_inv, len, eff_nt);
        } else if (eff_nt) {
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
            gf256_r8_fwd_gfni(slab, row_step, tw7, row_step);
            return;
        }
        if (step == 2u) {
            if (q < 2u) return;
            const uint32_t quarter = size >> 2;
            const uint32_t st_hi = q - 1u;
            const uint32_t st_lo = q - 2u;
            const size_t q_bytes = static_cast<size_t>(quarter) * stride;
            if (use_f4) {
                const uint8_t mu0 = stage_tw[st_lo][shift >> (st_lo + 1u)];
                const GF256DecoupledF4Prepared prep =
                    prepare_gf256_decoupled_f4(mu0, f4_omega[st_lo]);
                gf256_r4_decoupled_f4_fwd_prepared(
                    slab, slab + q_bytes, slab + 2u * q_bytes, slab + 3u * q_bytes,
                    prep, q_bytes);
            } else {
                const uint8_t tw02 = stage_tw[st_hi][shift >> (st_hi + 1u)];
                const uint8_t tw01 = stage_tw[st_lo][shift >> (st_lo + 1u)];
                const uint8_t tw23 = stage_tw[st_lo][(shift + 2u * quarter) >> (st_lo + 1u)];
                gf256_r4_cantor_fwd_gfni(
                    slab, slab + q_bytes, slab + 2u * q_bytes, slab + 3u * q_bytes,
                    tw02, tw01, tw23, q_bytes);
            }
            return;
        }
        const uint32_t half = size >> 1;
        const uint32_t st = q - 1u;
        const uint8_t tw = stage_tw[st][shift >> (st + 1u)];
        const size_t h_bytes = static_cast<size_t>(half) * stride;
        gf256_r2_fwd_gfni(slab, slab + h_bytes, tw, h_bytes, pf_bytes, unroll);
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
            gf256_r8_inv_gfni(slab, row_step, tw7, row_step);
            return;
        }
        if (step == 2u) {
            if (q < 2u) return;
            const uint32_t quarter = size >> 2;
            const uint32_t st_hi = q - 1u;
            const uint32_t st_lo = q - 2u;
            const size_t q_bytes = static_cast<size_t>(quarter) * stride;
            if (use_f4) {
                const uint8_t mu0 = stage_tw[st_lo][shift >> (st_lo + 1u)];
                const GF256DecoupledF4Prepared prep =
                    prepare_gf256_decoupled_f4(mu0, f4_omega[st_lo]);
                gf256_r4_decoupled_f4_inv_prepared(
                    slab, slab + q_bytes, slab + 2u * q_bytes, slab + 3u * q_bytes,
                    prep, q_bytes);
            } else {
                const uint8_t tw02 = stage_tw[st_hi][shift >> (st_hi + 1u)];
                const uint8_t tw01 = stage_tw[st_lo][shift >> (st_lo + 1u)];
                const uint8_t tw23 = stage_tw[st_lo][(shift + 2u * quarter) >> (st_lo + 1u)];
                gf256_r4_cantor_inv_gfni(
                    slab, slab + q_bytes, slab + 2u * q_bytes, slab + 3u * q_bytes,
                    tw02, tw01, tw23, q_bytes);
            }
            return;
        }
        const uint32_t half = size >> 1;
        const uint32_t st = q - 1u;
        const uint8_t tw = stage_tw[st][shift >> (st + 1u)];
        const size_t h_bytes = static_cast<size_t>(half) * stride;
        gf256_r2_inv_gfni(slab, slab + h_bytes, tw, h_bytes, pf_bytes, unroll);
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
            if (out_lim <= half) {
                const uint32_t st = q - 1u;
                const uint8_t tw = stage_tw[st][shift >> (st + 1u)];
                for (uint32_t i = 0; i < half; ++i) {
                    gf256_r2_fwd_lo_only_gfni(slab + static_cast<size_t>(i) * stride,
                                              slab + static_cast<size_t>(i + half) * stride,
                                              tw, stride);
                }
                fft_serial_rec(slab, q - 1u, shift, stride, out_lim);
                return;
            }
            uint32_t step = 1u;
            bool use_f4 = false;
            choose_step(q, step, use_f4);
            if (q > step && step >= 2u && !use_f4) {
                exec_top_fft_step(slab, q, shift, stride, step, false);
                const uint32_t sub_q = q - step;
                const uint32_t sub_sz = uint32_t{1} << sub_q;
                const uint32_t branches = uint32_t{1} << step;
                for (uint32_t b_idx = 0u; b_idx < branches; ++b_idx) {
                    const uint32_t b_off = b_idx * sub_sz;
                    if (b_off >= out_lim) break;
                    const uint32_t b_lim = std::min(sub_sz, out_lim - b_off);
                    fft_serial_rec(slab + static_cast<size_t>(b_off) * stride, sub_q,
                                   shift + b_off, stride, b_lim);
                }
                return;
            }
            const uint32_t st = q - 1u;
            const uint8_t tw = stage_tw[st][shift >> (st + 1u)];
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
            gf256_r8_fwd_oop_gfni(dst, src, row_step, tw7, row_step);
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
            gf256_r4_cantor_fwd_oop_gfni(dst, src, row_step, tw02, tw01, tw23, row_step);
            return;
        }
        const uint32_t half = size >> 1;
        const uint32_t st = q - 1u;
        const uint8_t tw = stage_tw[st][shift >> (st + 1u)];
        const size_t h_bytes = static_cast<size_t>(half) * stride;
        gf256_r2_fwd_oop_gfni(dst, dst + h_bytes, src, src + h_bytes, tw, h_bytes);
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
            gf256_r8_inv_xor_acc_gfni(acc, src, row_step, tw7, row_step);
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
            gf256_r4_cantor_inv_xor_acc_gfni(acc, src, row_step, tw02, tw01, tw23, row_step);
            return;
        }
        const uint32_t half = size >> 1;
        const uint32_t st = q - 1u;
        const uint8_t tw = stage_tw[st][shift >> (st + 1u)];
        const size_t h_bytes = static_cast<size_t>(half) * stride;
        gf256_r2_inv_xor_acc_gfni(acc, acc + h_bytes, src, src + h_bytes, tw, h_bytes);
    }

    // Single-pass leaf IFFT reading directly from src_ptrs[0..min(size, in_lim)-1] (zero-padded past in_lim).
    void exec_leaf_ifft_from_ptrs(uint8_t* dst,
                                  const uint8_t* const* src_ptrs,
                                  size_t src_off,
                                  uint32_t q,
                                  uint32_t shift,
                                  size_t stride,
                                  uint32_t in_lim,
                                  bool xor_acc,
                                  bool cold_pf = false) const noexcept {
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
                gf256_r8_inv_from_ptrs_xor_acc_gfni(dst, stride, sp, src_off, tw7, stride, cold_pf);
            } else {
                gf256_r8_inv_from_ptrs_gfni(dst, stride, sp, src_off, tw7, stride, cold_pf);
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
        if (nt_store) {
            const uint32_t lim = std::min<uint32_t>(out_lim, uint32_t{1u} << q);
            if (!all_ptrs_aligned64_at(dst_ptrs, lim, dst_off)) nt_store = false;
        }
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

    void ifft_serial_from_ptrs_rec(uint8_t* root_dst,
                                   const uint8_t* const* root_src_ptrs,
                                   size_t src_off,
                                   uint32_t root_q,
                                   uint32_t root_shift,
                                   size_t stride,
                                   uint32_t root_in_lim,
                                   bool cold_pf = false) const noexcept {
        // 100% iterative post-order explicit-stack traversal (GF(2^8) q <= 8 -> <= 32 tasks, 0 recursion!).
        enum class TaskKind : uint8_t {
            Visit = 0u,
            PostZeroHi = 1u,
            PostR2Inv = 2u,
            PostTopStep = 3u,
        };
        struct Task {
            uint32_t off;
            uint32_t in_lim;
            uint8_t  q;
            uint8_t  step;
            uint8_t  use_f4;
            TaskKind kind;
        };
        Task stk[48];
        uint32_t sp = 0u;
        stk[sp++] = Task{0u, root_in_lim, static_cast<uint8_t>(root_q), 0u, 0u, TaskKind::Visit};
        while (sp > 0u) {
            const Task t = stk[--sp];
            uint8_t* dst = root_dst + static_cast<size_t>(t.off) * stride;
            const uint8_t* const* src_ptrs = root_src_ptrs + t.off;
            const uint32_t q = t.q;
            const uint32_t shift = root_shift + t.off;
            if (t.kind == TaskKind::PostZeroHi) {
                const uint32_t half = uint32_t{1} << (q - 1u);
                const uint8_t tw = stage_tw[q - 1u][shift >> q];
                for (uint32_t i = 0u; i < half; ++i) {
                    gf256_r2_inv_zero_hi_gfni(dst + static_cast<size_t>(i) * stride,
                                              dst + static_cast<size_t>(i + half) * stride,
                                              tw, stride);
                }
                continue;
            }
            if (t.kind == TaskKind::PostR2Inv) {
                const uint32_t half = uint32_t{1} << (q - 1u);
                const uint8_t tw = stage_tw[q - 1u][shift >> q];
                for (uint32_t i = 0u; i < half; ++i) {
                    gf256_r2_inv_gfni(dst + static_cast<size_t>(i) * stride,
                                      dst + static_cast<size_t>(i + half) * stride,
                                      tw, stride, pf_bytes, unroll);
                }
                continue;
            }
            if (t.kind == TaskKind::PostTopStep) {
                exec_top_ifft_step(dst, q, shift, stride, t.step, t.use_f4 != 0u);
                continue;
            }
            if (q == 0u) {
                if (t.in_lim > 0u && src_ptrs[0] != nullptr) {
                    copy_mem_avx2(dst, src_ptrs[0] + src_off, stride);
                } else {
                    std::memset(dst, 0, stride);
                }
                continue;
            }
            const uint32_t size = uint32_t{1} << q;
            if (t.in_lim == 0u) {
                std::memset(dst, 0, static_cast<size_t>(size) * stride);
                continue;
            }
            uint32_t step = 1u;
            bool use_f4 = false;
            choose_step(q, step, use_f4);
            if (q == step && !use_f4) {
                exec_leaf_ifft_from_ptrs(dst, src_ptrs, src_off, q, shift, stride, t.in_lim, false, cold_pf);
                continue;
            }
            if (t.in_lim < size) {
                const uint32_t half = size >> 1;
                if (t.in_lim <= half) {
                    stk[sp++] = Task{t.off, 0u, static_cast<uint8_t>(q), 1u, 0u, TaskKind::PostZeroHi};
                    stk[sp++] = Task{t.off, t.in_lim, static_cast<uint8_t>(q - 1u), 0u, 0u, TaskKind::Visit};
                    continue;
                }
                if (q > step && step >= 2u && !use_f4) {
                    const uint32_t sub_q = q - step;
                    const uint32_t sub_sz = uint32_t{1} << sub_q;
                    const uint32_t branches = uint32_t{1} << step;
                    stk[sp++] = Task{t.off, 0u, static_cast<uint8_t>(q), static_cast<uint8_t>(step), 0u, TaskKind::PostTopStep};
                    for (uint32_t b_rev = branches; b_rev > 0u; --b_rev) {
                        const uint32_t b_off = (b_rev - 1u) * sub_sz;
                        const uint32_t b_lim = (t.in_lim > b_off) ? std::min(sub_sz, t.in_lim - b_off) : 0u;
                        stk[sp++] = Task{t.off + b_off, b_lim, static_cast<uint8_t>(sub_q), 0u, 0u, TaskKind::Visit};
                    }
                    continue;
                }
                stk[sp++] = Task{t.off, 0u, static_cast<uint8_t>(q), 1u, 0u, TaskKind::PostR2Inv};
                stk[sp++] = Task{t.off + half, t.in_lim - half, static_cast<uint8_t>(q - 1u), 0u, 0u, TaskKind::Visit};
                stk[sp++] = Task{t.off, half, static_cast<uint8_t>(q - 1u), 0u, 0u, TaskKind::Visit};
                continue;
            }
            if (q > step) {
                const uint32_t sub_q = q - step;
                const uint32_t sub_sz = uint32_t{1} << sub_q;
                const uint32_t branches = uint32_t{1} << step;
                stk[sp++] = Task{t.off, 0u, static_cast<uint8_t>(q), static_cast<uint8_t>(step),
                                 static_cast<uint8_t>(use_f4 ? 1u : 0u), TaskKind::PostTopStep};
                for (uint32_t b_rev = branches; b_rev > 0u; --b_rev) {
                    const uint32_t b_off = (b_rev - 1u) * sub_sz;
                    stk[sp++] = Task{t.off + b_off, sub_sz, static_cast<uint8_t>(sub_q), 0u, 0u, TaskKind::Visit};
                }
                continue;
            }
            for (uint32_t i = 0u; i < size; ++i) {
                if (i < t.in_lim && src_ptrs[i] != nullptr) {
                    copy_mem_avx2(dst + static_cast<size_t>(i) * stride, src_ptrs[i] + src_off, stride);
                } else {
                    std::memset(dst + static_cast<size_t>(i) * stride, 0, stride);
                }
            }
            exec_top_ifft_step(dst, q, shift, stride, step, true);
        }
    }

    void ifft_serial_from_ptrs_xor_acc(uint8_t* acc,
                                       uint8_t* tmp,
                                       const uint8_t* const* src_ptrs,
                                       size_t src_off,
                                       uint32_t q,
                                       uint32_t shift,
                                       size_t stride,
                                       uint32_t in_lim,
                                       bool cold_pf = false) const noexcept {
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
            exec_leaf_ifft_from_ptrs(acc, src_ptrs, src_off, q, shift, stride, in_lim, true, cold_pf);
            return;
        }
        if (in_lim < size) {
            const uint32_t half = size >> 1;
            if (in_lim <= half) {
                const uint32_t st = q - 1u;
                const uint8_t tw = stage_tw[st][shift >> (st + 1u)];
                ifft_serial_from_ptrs_rec(tmp, src_ptrs, src_off, q - 1u, shift, stride, in_lim, cold_pf);
                for (uint32_t i = 0u; i < half; ++i) {
                    gf256_r2_inv_zero_hi_xor_acc_gfni(acc + static_cast<size_t>(i) * stride,
                                                      acc + static_cast<size_t>(i + half) * stride,
                                                      tmp + static_cast<size_t>(i) * stride,
                                                      tw, stride);
                }
                return;
            }
            if (q > step && step >= 2u && !use_f4) {
                const uint32_t sub_q = q - step;
                const uint32_t sub_sz = uint32_t{1} << sub_q;
                const uint32_t branches = uint32_t{1} << step;
                for (uint32_t b_idx = 0u; b_idx < branches; ++b_idx) {
                    const uint32_t b_off = b_idx * sub_sz;
                    const uint32_t b_lim = (in_lim > b_off) ? std::min(sub_sz, in_lim - b_off) : 0u;
                    ifft_serial_from_ptrs_rec(tmp + static_cast<size_t>(b_off) * stride,
                                              src_ptrs + b_off, src_off, sub_q,
                                              shift + b_off, stride, b_lim, cold_pf);
                }
                exec_top_ifft_step_xor_acc(acc, tmp, q, shift, stride, step);
                return;
            }
            const uint32_t st = q - 1u;
            const uint8_t tw = stage_tw[st][shift >> (st + 1u)];
            ifft_serial_from_ptrs_rec(tmp, src_ptrs, src_off, q - 1u, shift, stride, half, cold_pf);
            ifft_serial_from_ptrs_rec(tmp + static_cast<size_t>(half) * stride, src_ptrs + half,
                                      src_off, q - 1u, shift + half, stride, in_lim - half, cold_pf);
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
                                          shift + b_idx * sub_sz, stride, sub_sz, cold_pf);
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

    void fft_serial_to_ptrs_rec(uint8_t* const* root_dst_ptrs,
                                size_t dst_off,
                                uint8_t* root_slab,
                                uint32_t root_q,
                                uint32_t root_shift,
                                size_t stride,
                                uint32_t root_out_lim,
                                bool nt_store) const noexcept {
        // 100% iterative pre-order explicit-stack traversal (GF(2^8) q <= 8 -> <= 24 tasks, 0 recursion!).
        if (root_out_lim == 0u) return;
        struct Task {
            uint32_t off;
            uint32_t out_lim;
            uint32_t q;
        };
        Task stk[32];
        uint32_t sp = 0u;
        stk[sp++] = Task{0u, root_out_lim, root_q};
        while (sp > 0u) {
            const Task t = stk[--sp];
            if (t.out_lim == 0u) continue;
            uint8_t* const* dst_ptrs = root_dst_ptrs + t.off;
            uint8_t* slab = root_slab + static_cast<size_t>(t.off) * stride;
            const uint32_t q = t.q;
            const uint32_t shift = root_shift + t.off;
            const uint32_t out_lim = t.out_lim;
            if (q == 0u) {
                if (dst_ptrs[0] != nullptr) {
                    if (nt_store && is_aligned64_ptr(dst_ptrs[0] + dst_off)) {
                        store_mem_nt_avx2(dst_ptrs[0] + dst_off, slab, stride);
                    } else {
                        copy_mem_avx2(dst_ptrs[0] + dst_off, slab, stride);
                    }
                }
                continue;
            }
            const uint32_t size = uint32_t{1} << q;
            uint32_t step = 1u;
            bool use_f4 = false;
            choose_step(q, step, use_f4);
            if (q == step && !use_f4) {
                exec_leaf_fft_to_ptrs(dst_ptrs, dst_off, slab, q, shift, stride, out_lim, nt_store);
                continue;
            }
            if (out_lim < size) {
                const uint32_t half = size >> 1;
                if (out_lim <= half) {
                    const uint32_t st = q - 1u;
                    const uint8_t tw = stage_tw[st][shift >> (st + 1u)];
                    for (uint32_t i = 0u; i < half; ++i) {
                        gf256_r2_fwd_lo_only_gfni(slab + static_cast<size_t>(i) * stride,
                                                  slab + static_cast<size_t>(i + half) * stride,
                                                  tw, stride);
                    }
                    stk[sp++] = Task{t.off, out_lim, q - 1u};
                    continue;
                }
                if (q > step && step >= 2u && !use_f4) {
                    exec_top_fft_step(slab, q, shift, stride, step, false);
                    const uint32_t sub_q = q - step;
                    const uint32_t sub_sz = uint32_t{1} << sub_q;
                    const uint32_t branches = uint32_t{1} << step;
                    for (uint32_t b_rev = branches; b_rev > 0u; --b_rev) {
                        const uint32_t b_off = (b_rev - 1u) * sub_sz;
                        if (b_off >= out_lim) continue;
                        const uint32_t b_lim = std::min(sub_sz, out_lim - b_off);
                        stk[sp++] = Task{t.off + b_off, b_lim, sub_q};
                    }
                    continue;
                }
                const uint32_t st = q - 1u;
                const uint8_t tw = stage_tw[st][shift >> (st + 1u)];
                for (uint32_t i = 0u; i < half; ++i) {
                    gf256_r2_fwd_gfni(slab + static_cast<size_t>(i) * stride,
                                      slab + static_cast<size_t>(i + half) * stride,
                                      tw, stride, pf_bytes, unroll);
                }
                stk[sp++] = Task{t.off + half, out_lim - half, q - 1u};
                stk[sp++] = Task{t.off, half, q - 1u};
                continue;
            }
            exec_top_fft_step(slab, q, shift, stride, step, use_f4);
            if (q > step) {
                const uint32_t sub_q = q - step;
                const uint32_t sub_sz = uint32_t{1} << sub_q;
                const uint32_t branches = uint32_t{1} << step;
                for (uint32_t b_rev = branches; b_rev > 0u; --b_rev) {
                    const uint32_t b_off = (b_rev - 1u) * sub_sz;
                    stk[sp++] = Task{t.off + b_off, sub_sz, sub_q};
                }
                continue;
            }
            for (uint32_t i = 0u; i < out_lim; ++i) {
                if (dst_ptrs[i] != nullptr) {
                    const uint8_t* src_row = slab + static_cast<size_t>(i) * stride;
                    if (nt_store && is_aligned64_ptr(dst_ptrs[i] + dst_off)) {
                        store_mem_nt_avx2(dst_ptrs[i] + dst_off, src_row, stride);
                    } else {
                        copy_mem_avx2(dst_ptrs[i] + dst_off, src_row, stride);
                    }
                }
            }
        }
    }

    // ========================================================================
    // Cooperative Multi-Thread / Intra-CCD FFT & IFFT
    // ========================================================================

    [[nodiscard]] bool par_stage_r2_fft(uint8_t* slab,
                          uint32_t size,
                          uint32_t shift,
                          uint32_t st,
                          size_t stride,
                          uint32_t out_lim,
                          uint32_t lt,
                          uint32_t ts,
                          SpinBarrier* bar) const noexcept {
        if (st >= 8u) return true;
        const uint32_t half = uint32_t{1} << st;
        const uint32_t step = half << 1;
        const uint32_t active_end = std::min(size, ((out_lim + step - 1u) / step) * step);
        const uint32_t total_b = active_end >> 1;
        const uint32_t bb = (total_b * lt) / ts;
        const uint32_t be = (total_b * (lt + 1u)) / ts;
        for (uint32_t b_idx = bb; b_idx < be; ) {
            const uint32_t grp = b_idx >> st;
            const uint32_t off = b_idx & (half - 1u);
            const uint32_t run = std::min(be - b_idx, half - off);
            const uint32_t r = grp << (st + 1u);
            const uint8_t tw = stage_tw[st][(shift + r) >> (st + 1u)];
            uint8_t* px = slab + static_cast<size_t>(r + off) * stride;
            uint8_t* py = slab + static_cast<size_t>(r + off + half) * stride;
            const size_t run_bytes = static_cast<size_t>(run) * stride;
            if (r + half < out_lim) {
                gf256_r2_fwd_gfni(px, py, tw, run_bytes, pf_bytes, unroll);
            } else {
                gf256_r2_fwd_lo_only_gfni(px, py, tw, run_bytes);
            }
            b_idx += run;
        }
        if (!barrier_sync_r1(bar)) return false;
            return true;
}

    [[nodiscard]] bool par_stage_r2_ifft(uint8_t* slab,
                           uint32_t size,
                           uint32_t shift,
                           uint32_t st,
                           size_t stride,
                           uint32_t in_lim,
                           uint32_t lt,
                           uint32_t ts,
                           SpinBarrier* bar) const noexcept {
        if (st >= 8u) return true;
        const uint32_t half = uint32_t{1} << st;
        const uint32_t step = half << 1;
        const uint32_t active_end = std::min(size, ((in_lim + step - 1u) / step) * step);
        const uint32_t total_b = active_end >> 1;
        const uint32_t bb = (total_b * lt) / ts;
        const uint32_t be = (total_b * (lt + 1u)) / ts;
        for (uint32_t b_idx = bb; b_idx < be; ) {
            const uint32_t grp = b_idx >> st;
            const uint32_t off = b_idx & (half - 1u);
            const uint32_t run = std::min(be - b_idx, half - off);
            const uint32_t r = grp << (st + 1u);
            const uint8_t tw = stage_tw[st][(shift + r) >> (st + 1u)];
            uint8_t* px = slab + static_cast<size_t>(r + off) * stride;
            uint8_t* py = slab + static_cast<size_t>(r + off + half) * stride;
            const size_t run_bytes = static_cast<size_t>(run) * stride;
            if (r + half < in_lim) {
                gf256_r2_inv_gfni(px, py, tw, run_bytes, pf_bytes, unroll);
            } else {
                gf256_r2_inv_zero_hi_gfni(px, py, tw, run_bytes);
            }
            b_idx += run;
        }
        if (!barrier_sync_r1(bar)) return false;
            return true;
}

    [[nodiscard]] bool par_stage_r8(uint8_t* slab,
                      uint32_t size,
                      uint32_t shift,
                      uint32_t st_lo,
                      size_t stride,
                      bool forward,
                      uint32_t lt,
                      uint32_t ts,
                      SpinBarrier* bar) const noexcept {
        if (st_lo >= 6u) return true;
        const uint32_t eighth = uint32_t{1} << st_lo;
        const uint32_t total_g = size >> 3;
        const uint32_t gb = (total_g * lt) / ts;
        const uint32_t ge = (total_g * (lt + 1u)) / ts;
        const size_t row_step = static_cast<size_t>(eighth) * stride;
        for (uint32_t g = gb; g < ge; ) {
            const uint32_t grp = g >> st_lo;
            const uint32_t off = g & (eighth - 1u);
            const uint32_t run = std::min(ge - g, eighth - off);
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
            uint8_t* base = slab + static_cast<size_t>(r + off) * stride;
            const size_t run_bytes = static_cast<size_t>(run) * stride;
            if (forward) gf256_r8_fwd_gfni(base, row_step, tw7, run_bytes);
            else gf256_r8_inv_gfni(base, row_step, tw7, run_bytes);
            g += run;
        }
        if (!barrier_sync_r1(bar)) return false;
            return true;
}

    [[nodiscard]] bool par_stage_r4(uint8_t* slab,
                      uint32_t size,
                      uint32_t shift,
                      uint32_t st_lo,
                      size_t stride,
                      bool forward,
                      bool use_f4,
                      uint32_t lt,
                      uint32_t ts,
                      SpinBarrier* bar) const noexcept {
        if (st_lo >= 7u) return true;
        const uint32_t quarter = uint32_t{1} << st_lo;
        const uint32_t total_g = size >> 2;
        const uint32_t gb = (total_g * lt) / ts;
        const uint32_t ge = (total_g * (lt + 1u)) / ts;
        const uint8_t om = f4_omega[st_lo];
        uint32_t last_grp = UINT32_MAX;
        GF256DecoupledF4Prepared f4_prep{};
        for (uint32_t g = gb; g < ge; ) {
            const uint32_t grp = g >> st_lo;
            const uint32_t off = g & (quarter - 1u);
            const uint32_t run = std::min(ge - g, quarter - off);
            const uint32_t r = grp << (st_lo + 2u);
            const uint32_t base_s = shift + r;
            uint8_t* p0 = slab + static_cast<size_t>(r + off) * stride;
            uint8_t* p1 = slab + static_cast<size_t>(r + off + quarter) * stride;
            uint8_t* p2 = slab + static_cast<size_t>(r + off + 2u * quarter) * stride;
            uint8_t* p3 = slab + static_cast<size_t>(r + off + 3u * quarter) * stride;
            const size_t run_bytes = static_cast<size_t>(run) * stride;
            if (use_f4) {
                if (grp != last_grp) {
                    const uint8_t mu0 = stage_tw[st_lo][base_s >> (st_lo + 1u)];
                    f4_prep = prepare_gf256_decoupled_f4(mu0, om);
                    last_grp = grp;
                }
                if (forward) gf256_r4_decoupled_f4_fwd_prepared(p0, p1, p2, p3, f4_prep, run_bytes);
                else gf256_r4_decoupled_f4_inv_prepared(p0, p1, p2, p3, f4_prep, run_bytes);
            } else {
                const uint8_t tw02 = stage_tw[st_lo + 1u][base_s >> (st_lo + 2u)];
                const uint8_t tw01 = stage_tw[st_lo][base_s >> (st_lo + 1u)];
                const uint8_t tw23 = stage_tw[st_lo][(base_s + 2u * quarter) >> (st_lo + 1u)];
                if (forward) gf256_r4_cantor_fwd_gfni(p0, p1, p2, p3, tw02, tw01, tw23, run_bytes);
                else gf256_r4_cantor_inv_gfni(p0, p1, p2, p3, tw02, tw01, tw23, run_bytes);
            }
            g += run;
        }
        if (!barrier_sync_r1(bar)) return false;
            return true;
}

    [[nodiscard]] bool fft_slab(uint8_t* slab,
                  uint32_t size,
                  uint32_t shift,
                  size_t stride,
                  uint32_t out_lim,
                  uint32_t lt,
                  uint32_t ts,
                  SpinBarrier* bar) const noexcept {
        if (size <= 1u || out_lim == 0) return true;
        const uint32_t q = log2_pow2_u32(size);
        if (ts <= 1u || !bar) {
            fft_serial_rec(slab, q, shift, stride, out_lim);
            return true;
        }

        const bool pow2_ts = (ts & (ts - 1u)) == 0;
        if (pow2_ts && size >= ts) {
            const uint32_t p = log2_pow2_u32(ts);
            const uint32_t sub_q = q - p;
            const uint32_t sub_sz = size >> p;
            if (out_lim < size) {
                for (uint32_t s = 0; s < p; ++s) {
                    if (!par_stage_r2_fft(slab, size, shift, q - 1u - s, stride, out_lim, lt, ts, bar)) return false;
                }
            } else {
                uint32_t cur_q = q;
                while (cur_q > sub_q) {
                    const uint32_t rem = cur_q - sub_q;
                    const StageRadix sr = stage_radices[cur_q - 1u];
                    if (rem >= 3u && sr == StageRadix::Radix8) {
                        if (!par_stage_r8(slab, size, shift, cur_q - 3u, stride, true, lt, ts, bar)) return false;
                        cur_q -= 3u;
                    } else if (rem >= 2u && sr == StageRadix::Radix4_DecoupledF4) {
                        if (f4_omega[cur_q - 2u] != 0) {
                            if (!par_stage_r4(slab, size, shift, cur_q - 2u, stride, true, true, lt, ts, bar)) return false;
                            cur_q -= 2u;
                        } else if (rem >= 3u && f4_omega[cur_q - 3u] != 0) {
                            if (!par_stage_r2_fft(slab, size, shift, cur_q - 1u, stride, size, lt, ts, bar)) return false;
                            cur_q -= 1u;
                        } else {
                            if (!par_stage_r4(slab, size, shift, cur_q - 2u, stride, true, false, lt, ts, bar)) return false;
                            cur_q -= 2u;
                        }
                    } else if (rem >= 2u &&
                               (sr == StageRadix::Radix4_Cantor || sr == StageRadix::Radix8)) {
                        if (!par_stage_r4(slab, size, shift, cur_q - 2u, stride, true, false, lt, ts, bar)) return false;
                        cur_q -= 2u;
                    } else {
                        if (!par_stage_r2_fft(slab, size, shift, cur_q - 1u, stride, size, lt, ts, bar)) return false;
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
            if (!barrier_sync_r1(bar)) return false;
            return true;
        }

        // General team size (e.g. 96T or size < ts): cooperative stage-by-stage pass.
        for (uint32_t s = 0; s < q; ++s) {
            if (!par_stage_r2_fft(slab, size, shift, q - 1u - s, stride, out_lim, lt, ts, bar)) return false;
        }
            return true;
}

    [[nodiscard]] bool ifft_slab(uint8_t* slab,
                   uint32_t size,
                   uint32_t shift,
                   size_t stride,
                   uint32_t in_lim,
                   uint32_t lt,
                   uint32_t ts,
                   SpinBarrier* bar) const noexcept {
        if (size <= 1u || in_lim == 0) return true;
        const uint32_t q = log2_pow2_u32(size);
        if (ts <= 1u || !bar) {
            ifft_serial_rec(slab, q, shift, stride, in_lim);
            return true;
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
            if (!barrier_sync_r1(bar)) return false;

            if (in_lim < size) {
                for (uint32_t st = sub_q; st < q; ++st) {
                    if (!par_stage_r2_ifft(slab, size, shift, st, stride, in_lim, lt, ts, bar)) return false;
                }
            } else {
                uint32_t st = sub_q;
                while (st < q) {
                    const uint32_t rem = q - st;
                    const StageRadix sr = stage_radices[st];
                    if (rem >= 3u && sr == StageRadix::Radix8) {
                        if (!par_stage_r8(slab, size, shift, st, stride, false, lt, ts, bar)) return false;
                        st += 3u;
                    } else if (rem >= 2u && sr == StageRadix::Radix4_DecoupledF4) {
                        if (f4_omega[st] != 0) {
                            if (!par_stage_r4(slab, size, shift, st, stride, false, true, lt, ts, bar)) return false;
                            st += 2u;
                        } else if (rem >= 3u && f4_omega[st + 1u] != 0) {
                            if (!par_stage_r2_ifft(slab, size, shift, st, stride, size, lt, ts, bar)) return false;
                            st += 1u;
                        } else {
                            if (!par_stage_r4(slab, size, shift, st, stride, false, false, lt, ts, bar)) return false;
                            st += 2u;
                        }
                    } else if (rem >= 2u &&
                               (sr == StageRadix::Radix4_Cantor || sr == StageRadix::Radix8)) {
                        if (!par_stage_r4(slab, size, shift, st, stride, false, false, lt, ts, bar)) return false;
                        st += 2u;
                    } else {
                        if (!par_stage_r2_ifft(slab, size, shift, st, stride, size, lt, ts, bar)) return false;
                        st += 1u;
                    }
                }
            }
            return true;
        }

        for (uint32_t st = 0; st < q; ++st) {
            if (!par_stage_r2_ifft(slab, size, shift, st, stride, in_lim, lt, ts, bar)) return false;
        }
            return true;
}

    // Run top forward FFT stages q-1 down to stop_q in-place on `slab[0..size)` at `shift`.
    [[nodiscard]] bool fft_top_stages(uint8_t* slab,
                        uint32_t size,
                        uint32_t shift,
                        uint32_t stop_q,
                        size_t stride,
                        uint32_t lt,
                        uint32_t ts,
                        SpinBarrier* bar) const noexcept {
        const uint32_t q = log2_pow2_u32(size);
        uint32_t cur_q = q;
        SpinBarrier* eff_bar = (ts > 1u) ? bar : nullptr;
        const uint32_t eff_lt = (ts > 1u) ? lt : 0u;
        const uint32_t eff_ts = (ts > 1u) ? ts : 1u;
        while (cur_q > stop_q) {
            const uint32_t rem = cur_q - stop_q;
            const StageRadix sr = stage_radices[cur_q - 1u];
            if (rem >= 3u && sr == StageRadix::Radix8) {
                if (!par_stage_r8(slab, size, shift, cur_q - 3u, stride, true, eff_lt, eff_ts, eff_bar)) return false;
                cur_q -= 3u;
            } else if (rem >= 2u && sr == StageRadix::Radix4_DecoupledF4) {
                if (f4_omega[cur_q - 2u] != 0u) {
                    if (!par_stage_r4(slab, size, shift, cur_q - 2u, stride, true, true, eff_lt, eff_ts,
                                 eff_bar)) return false;
                    cur_q -= 2u;
                } else if (rem >= 3u && f4_omega[cur_q - 3u] != 0u) {
                    if (!par_stage_r2_fft(slab, size, shift, cur_q - 1u, stride, size, eff_lt, eff_ts,
                                     eff_bar)) return false;
                    cur_q -= 1u;
                } else {
                    if (!par_stage_r4(slab, size, shift, cur_q - 2u, stride, true, false, eff_lt, eff_ts,
                                 eff_bar)) return false;
                    cur_q -= 2u;
                }
            } else if (rem >= 2u &&
                       (sr == StageRadix::Radix4_Cantor || sr == StageRadix::Radix8)) {
                if (!par_stage_r4(slab, size, shift, cur_q - 2u, stride, true, false, eff_lt, eff_ts,
                             eff_bar)) return false;
                cur_q -= 2u;
            } else {
                if (!par_stage_r2_fft(slab, size, shift, cur_q - 1u, stride, size, eff_lt, eff_ts,
                                 eff_bar)) return false;
                cur_q -= 1u;
            }
        }
            return true;
}

    // Run upper inverse FFT stages start_st .. q-1 in-place on `slab[0..size)` at `shift`.
    [[nodiscard]] bool ifft_upper_stages(uint8_t* slab,
                           uint32_t size,
                           uint32_t shift,
                           uint32_t start_st,
                           size_t stride,
                           uint32_t lt,
                           uint32_t ts,
                           SpinBarrier* bar) const noexcept {
        const uint32_t q = log2_pow2_u32(size);
        uint32_t st = start_st;
        SpinBarrier* eff_bar = (ts > 1u) ? bar : nullptr;
        const uint32_t eff_lt = (ts > 1u) ? lt : 0u;
        const uint32_t eff_ts = (ts > 1u) ? ts : 1u;
        while (st < q) {
            const uint32_t rem = q - st;
            const StageRadix sr = stage_radices[st];
            if (rem >= 3u && sr == StageRadix::Radix8) {
                if (!par_stage_r8(slab, size, shift, st, stride, false, eff_lt, eff_ts, eff_bar)) return false;
                st += 3u;
            } else if (rem >= 2u && sr == StageRadix::Radix4_DecoupledF4) {
                if (f4_omega[st] != 0u) {
                    if (!par_stage_r4(slab, size, shift, st, stride, false, true, eff_lt, eff_ts,
                                 eff_bar)) return false;
                    st += 2u;
                } else if (rem >= 3u && f4_omega[st + 1u] != 0u) {
                    if (!par_stage_r2_ifft(slab, size, shift, st, stride, size, eff_lt, eff_ts, eff_bar)) return false;
                    st += 1u;
                } else {
                    if (!par_stage_r4(slab, size, shift, st, stride, false, false, eff_lt, eff_ts,
                                 eff_bar)) return false;
                    st += 2u;
                }
            } else if (rem >= 2u &&
                       (sr == StageRadix::Radix4_Cantor || sr == StageRadix::Radix8)) {
                if (!par_stage_r4(slab, size, shift, st, stride, false, false, eff_lt, eff_ts, eff_bar)) return false;
                st += 2u;
            } else {
                if (!par_stage_r2_ifft(slab, size, shift, st, stride, size, eff_lt, eff_ts, eff_bar)) return false;
                st += 1u;
            }
        }
            return true;
}

    template <typename RowFinishFn>
    void cauchy_spill_accum_rows(uint8_t* acc,
                                 uint32_t max_out,
                                 const uint8_t* parity_write_mask,
                                 size_t len,
                                 uint32_t lt,
                                 uint32_t ts,
                                 RowFinishFn&& row_finish_fn) const noexcept {
        const uint32_t d = spill_d;
        const uint8_t* delta_ptrs[kSpilloverCauchyMaxD];
        for (uint32_t j = 0u; j < d; ++j) {
            delta_ptrs[j] = acc + static_cast<size_t>(M + j) * len;
        }
        uint8_t coeffs[kSpilloverCauchyMaxD * 8u] = {};
        uint32_t batch_ids[8] = {};
        uint32_t nb = 0u;
        auto flush_batch = [&]() {
            if (nb == 0u) return;
            if (nb == 8u) {
                for (uint32_t j = 0u; j < d; ++j) {
                    for (uint32_t m = 0u; m < 8u; ++m) {
                        coeffs[static_cast<size_t>(j) * 8u + m] =
                            spill_cauchy[static_cast<size_t>(batch_ids[m]) * d + j];
                    }
                }
                uint8_t* dsts[8];
                for (uint32_t m = 0u; m < 8u; ++m) {
                    dsts[m] = acc + static_cast<size_t>(batch_ids[m]) * len;
                }
                bary_accum_8_gf8_gfni(dsts, delta_ptrs, coeffs, d, 0u, len, false, false);
            } else {
                uint32_t pos = 0u;
                while (pos < nb) {
                    const uint32_t cur = std::min<uint32_t>(4u, nb - pos);
                    for (uint32_t j = 0u; j < d; ++j) {
                        for (uint32_t m = 0u; m < cur; ++m) {
                            coeffs[static_cast<size_t>(j) * 4u + m] =
                                spill_cauchy[static_cast<size_t>(batch_ids[pos + m]) * d + j];
                        }
                    }
                    uint8_t* r0 = acc + static_cast<size_t>(batch_ids[pos + 0u]) * len;
                    if (cur == 1u) {
                        bary_accum_1_gf8_gfni(r0, delta_ptrs, coeffs, d, 0u, len, false, false);
                    } else if (cur == 2u) {
                        uint8_t* r1 = acc + static_cast<size_t>(batch_ids[pos + 1u]) * len;
                        bary_accum_2_gf8_gfni(r0, r1, delta_ptrs, coeffs, d, 0u, len, false, false);
                    } else if (cur == 3u) {
                        uint8_t* r1 = acc + static_cast<size_t>(batch_ids[pos + 1u]) * len;
                        uint8_t* r2 = acc + static_cast<size_t>(batch_ids[pos + 2u]) * len;
                        bary_accum_3_gf8_gfni(r0, r1, r2, delta_ptrs, coeffs, d, 0u, len, false, false);
                    } else {
                        uint8_t* r1 = acc + static_cast<size_t>(batch_ids[pos + 1u]) * len;
                        uint8_t* r2 = acc + static_cast<size_t>(batch_ids[pos + 2u]) * len;
                        uint8_t* r3 = acc + static_cast<size_t>(batch_ids[pos + 3u]) * len;
                        bary_accum_4_gf8_gfni(r0, r1, r2, r3, delta_ptrs, coeffs, d, 0u, len, false, false);
                    }
                    pos += cur;
                }
            }
            for (uint32_t m = 0u; m < nb; ++m) {
                const uint32_t ri = batch_ids[m];
                row_finish_fn(ri, acc + static_cast<size_t>(ri) * len);
            }
            nb = 0u;
        };
        for (uint32_t i = lt; i < max_out; i += ts) {
            if (parity_write_mask && parity_write_mask[i] == 0u) continue;
            batch_ids[nb++] = i;
            if (nb == 8u) flush_batch();
        }
        flush_batch();
    }

    // Out-of-place FFT reading immutable `src` into `dst` (fuses top stage on 1T pass).
    [[nodiscard]] bool fft_slab_from_src(uint8_t* dst,
                           const uint8_t* src,
                           uint32_t size,
                           uint32_t shift,
                           size_t stride,
                           uint32_t out_lim,
                           uint32_t lt,
                           uint32_t ts,
                           SpinBarrier* bar) const noexcept {
        if (size == 0u || out_lim == 0u) return true;
        if (size == 1u) {
            if (lt == 0u) copy_mem_avx2(dst, src, stride);
            if (ts > 1u && !barrier_sync_r1(bar)) return false;
            return true;
        }
        if (ts <= 1u || !bar) {
            const uint32_t q = log2_pow2_u32(size);
            if (out_lim < size) {
                const uint32_t half = size >> 1;
                if (out_lim <= half) {
                    const uint32_t st = q - 1u;
                    const uint8_t tw = stage_tw[st][shift >> (st + 1u)];
                    for (uint32_t i = 0u; i < half; ++i) {
                        gf256_r2_fwd_lo_only_oop_gfni(dst + static_cast<size_t>(i) * stride,
                                                      src + static_cast<size_t>(i) * stride,
                                                      src + static_cast<size_t>(i + half) * stride,
                                                      tw, stride);
                    }
                    fft_serial_rec(dst, q - 1u, shift, stride, out_lim);
                    return true;
                }
                uint32_t step = 1u;
                bool use_f4 = false;
                choose_step(q, step, use_f4);
                if (q > step && step >= 2u && !use_f4) {
                    exec_top_fft_step_oop(dst, src, q, shift, stride, step);
                    const uint32_t sub_q = q - step;
                    const uint32_t sub_sz = uint32_t{1} << sub_q;
                    const uint32_t branches = uint32_t{1} << step;
                    for (uint32_t b_idx = 0u; b_idx < branches; ++b_idx) {
                        const uint32_t b_off = b_idx * sub_sz;
                        if (b_off >= out_lim) break;
                        const uint32_t b_lim = std::min(sub_sz, out_lim - b_off);
                        fft_serial_rec(dst + static_cast<size_t>(b_off) * stride, sub_q,
                                       shift + b_off, stride, b_lim);
                    }
                    return true;
                }
                const uint32_t st = q - 1u;
                const uint8_t tw = stage_tw[st][shift >> (st + 1u)];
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
                return true;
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
                return true;
            }
        }
        for (uint32_t i = lt; i < size; i += ts) {
            copy_mem_avx2(dst + static_cast<size_t>(i) * stride,
                          src + static_cast<size_t>(i) * stride, stride);
        }
        if (ts > 1u && !barrier_sync_r1(bar)) return false;
        if (!fft_slab(dst, size, shift, stride, out_lim, lt, ts, bar)) return false;
            return true;
}

    // Fused ingress IFFT: reads directly from src_ptrs[0..in_lim-1] (+ src_off) into dst slab (!has_gl8_conj).
    [[nodiscard]] bool ifft_slab_from_ptrs(uint8_t* dst,
                             const uint8_t* const* src_ptrs,
                             size_t src_off,
                             uint32_t size,
                             uint32_t shift,
                             size_t stride,
                             uint32_t in_lim,
                             uint32_t lt,
                             uint32_t ts,
                             SpinBarrier* bar,
                             bool cold_pf = false) const noexcept {
        if (size == 0u) return true;
        const uint32_t q = log2_pow2_u32(size);
        if (ts <= 1u || !bar) {
            ifft_serial_from_ptrs_rec(dst, src_ptrs, src_off, q, shift, stride, in_lim, cold_pf);
            return true;
        }
        if (in_lim == 0u) {
            for (uint32_t i = lt; i < size; i += ts) {
                std::memset(dst + static_cast<size_t>(i) * stride, 0, stride);
            }
            if (!barrier_sync_r1(bar)) return false;
            return true;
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
            if (!barrier_sync_r1(bar)) return false;

            if (in_lim < size) {
                for (uint32_t st = sub_q; st < q; ++st) {
                    if (!par_stage_r2_ifft(dst, size, shift, st, stride, in_lim, lt, ts, bar)) return false;
                }
            } else {
                uint32_t st = sub_q;
                while (st < q) {
                    const uint32_t rem = q - st;
                    const StageRadix sr = stage_radices[st];
                    if (rem >= 3u && sr == StageRadix::Radix8) {
                        if (!par_stage_r8(dst, size, shift, st, stride, false, lt, ts, bar)) return false;
                        st += 3u;
                    } else if (rem >= 2u && sr == StageRadix::Radix4_DecoupledF4) {
                        if (f4_omega[st] != 0) {
                            if (!par_stage_r4(dst, size, shift, st, stride, false, true, lt, ts, bar)) return false;
                            st += 2u;
                        } else if (rem >= 3u && f4_omega[st + 1u] != 0) {
                            if (!par_stage_r2_ifft(dst, size, shift, st, stride, size, lt, ts, bar)) return false;
                            st += 1u;
                        } else {
                            if (!par_stage_r4(dst, size, shift, st, stride, false, false, lt, ts, bar)) return false;
                            st += 2u;
                        }
                    } else if (rem >= 2u &&
                               (sr == StageRadix::Radix4_Cantor || sr == StageRadix::Radix8)) {
                        if (!par_stage_r4(dst, size, shift, st, stride, false, false, lt, ts, bar)) return false;
                        st += 2u;
                    } else {
                        if (!par_stage_r2_ifft(dst, size, shift, st, stride, size, lt, ts, bar)) return false;
                        st += 1u;
                    }
                }
            }
            return true;
        }
        for (uint32_t i = lt; i < size; i += ts) {
            if (i < in_lim && src_ptrs[i] != nullptr) {
                copy_mem_avx2(dst + static_cast<size_t>(i) * stride, src_ptrs[i] + src_off, stride);
            } else {
                std::memset(dst + static_cast<size_t>(i) * stride, 0, stride);
            }
        }
        if (!barrier_sync_r1(bar)) return false;
        if (!ifft_slab(dst, size, shift, stride, in_lim, lt, ts, bar)) return false;
            return true;
}

    // Fused ingress + XOR-accumulate IFFT: acc ^= IFFT(src_ptrs[0..in_lim-1]) (!has_gl8_conj).
    [[nodiscard]] bool ifft_slab_from_ptrs_xor_acc(uint8_t* acc,
                                     uint8_t* tmp,
                                     const uint8_t* const* src_ptrs,
                                     size_t src_off,
                                     uint32_t size,
                                     uint32_t shift,
                                     size_t stride,
                                     uint32_t in_lim,
                                     uint32_t lt,
                                     uint32_t ts,
                                     SpinBarrier* bar,
                                     bool cold_pf = false) const noexcept {
        if (size == 0u || in_lim == 0u) return true;
        const uint32_t q = log2_pow2_u32(size);
        if (ts <= 1u || !bar) {
            ifft_serial_from_ptrs_xor_acc(acc, tmp, src_ptrs, src_off, q, shift, stride, in_lim, cold_pf);
            return true;
        }
        if (!ifft_slab_from_ptrs(tmp, src_ptrs, src_off, size, shift, stride, in_lim, lt, ts, bar)) return false;
        for (uint32_t i = lt; i < size; i += ts) {
            xor_mem_avx2(acc + static_cast<size_t>(i) * stride,
                         tmp + static_cast<size_t>(i) * stride, stride);
        }
        if (!barrier_sync_r1(bar)) return false;
            return true;
}

    // Fused egress FFT: evaluates slab and writes final stage directly to non-null dst_ptrs (!has_gl8_conj).
    [[nodiscard]] bool fft_slab_to_ptrs(uint8_t* const* dst_ptrs,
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
        if (size == 0u || out_lim == 0u) return true;
        const uint32_t q = log2_pow2_u32(size);
        if (ts <= 1u || !bar) {
            fft_serial_to_ptrs_rec(dst_ptrs, dst_off, slab, q, shift, stride, out_lim, nt_store);
            return true;
        }
        const bool pow2_ts = (ts & (ts - 1u)) == 0u;
        if (pow2_ts && size >= ts) {
            const uint32_t p = log2_pow2_u32(ts);
            const uint32_t sub_q = q - p;
            const uint32_t sub_sz = size >> p;
            if (out_lim < size) {
                for (uint32_t s = 0u; s < p; ++s) {
                    if (!par_stage_r2_fft(slab, size, shift, q - 1u - s, stride, out_lim, lt, ts, bar)) return false;
                }
            } else {
                uint32_t cur_q = q;
                while (cur_q > sub_q) {
                    const uint32_t rem = cur_q - sub_q;
                    const StageRadix sr = stage_radices[cur_q - 1u];
                    if (rem >= 3u && sr == StageRadix::Radix8) {
                        if (!par_stage_r8(slab, size, shift, cur_q - 3u, stride, true, lt, ts, bar)) return false;
                        cur_q -= 3u;
                    } else if (rem >= 2u && sr == StageRadix::Radix4_DecoupledF4) {
                        if (f4_omega[cur_q - 2u] != 0) {
                            if (!par_stage_r4(slab, size, shift, cur_q - 2u, stride, true, true, lt, ts, bar)) return false;
                            cur_q -= 2u;
                        } else if (rem >= 3u && f4_omega[cur_q - 3u] != 0) {
                            if (!par_stage_r2_fft(slab, size, shift, cur_q - 1u, stride, size, lt, ts, bar)) return false;
                            cur_q -= 1u;
                        } else {
                            if (!par_stage_r4(slab, size, shift, cur_q - 2u, stride, true, false, lt, ts, bar)) return false;
                            cur_q -= 2u;
                        }
                    } else if (rem >= 2u &&
                               (sr == StageRadix::Radix4_Cantor || sr == StageRadix::Radix8)) {
                        if (!par_stage_r4(slab, size, shift, cur_q - 2u, stride, true, false, lt, ts, bar)) return false;
                        cur_q -= 2u;
                    } else {
                        if (!par_stage_r2_fft(slab, size, shift, cur_q - 1u, stride, size, lt, ts, bar)) return false;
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
            if (!barrier_sync_r1(bar)) return false;
            return true;
        }
        if (!fft_slab(slab, size, shift, stride, out_lim, lt, ts, bar)) return false;
        for (uint32_t i = lt; i < out_lim; i += ts) {
            if (dst_ptrs[i] != nullptr) {
                const uint8_t* src_row = slab + static_cast<size_t>(i) * stride;
                if (nt_store && is_aligned64_ptr(dst_ptrs[i] + dst_off)) {
                    store_mem_nt_avx2(dst_ptrs[i] + dst_off, src_row, stride);
                } else {
                    copy_mem_avx2(dst_ptrs[i] + dst_off, src_row, stride);
                }
            }
        }
        if (!barrier_sync_r1(bar)) return false;
            return true;
}

    // Fused out-of-place egress FFT keeping `src` immutable (!has_gl8_conj).
    // For single-pass sizes (P <= 8), reads `src` directly into `dst_ptrs` without touching `scratch`!
    [[nodiscard]] bool fft_slab_from_src_to_ptrs(uint8_t* const* dst_ptrs,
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
        if (size == 0u || out_lim == 0u) return true;
        if (size == 1u) {
            if (lt == 0u && dst_ptrs[0] != nullptr) {
                if (nt_store && is_aligned64_ptr(dst_ptrs[0] + dst_off)) {
                    store_mem_nt_avx2(dst_ptrs[0] + dst_off, src, stride);
                } else {
                    copy_mem_avx2(dst_ptrs[0] + dst_off, src, stride);
                }
            }
            if (ts > 1u && !barrier_sync_r1(bar)) return false;
            return true;
        }
        if (ts <= 1u || !bar) {
            const uint32_t q = log2_pow2_u32(size);
            uint32_t step = 1u;
            bool use_f4 = false;
            choose_step(q, step, use_f4);
            if (q == step && !use_f4) {
                exec_leaf_fft_to_ptrs(dst_ptrs, dst_off, src, q, shift, stride, out_lim, nt_store);
                return true;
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
                    return true;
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
                return true;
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
                return true;
            }
        }
        for (uint32_t i = lt; i < size; i += ts) {
            copy_mem_avx2(scratch + static_cast<size_t>(i) * stride,
                          src + static_cast<size_t>(i) * stride, stride);
        }
        if (ts > 1u && !barrier_sync_r1(bar)) return false;
        if (!fft_slab_to_ptrs(dst_ptrs, dst_off, scratch, size, shift, stride, out_lim, nt_store, lt,
                         ts, bar)) return false;
            return true;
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
    void fft_sparse_from_src_at(uint8_t* dst,
                                const uint8_t* src,
                                uint32_t q,
                                uint32_t shift,
                                size_t stride,
                                uint32_t local_base,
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
        const uint32_t mid = local_base + half;
        uint32_t tm = 0u;
        while (tm < count && targets[tm].index < mid) ++tm;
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
            fft_sparse_rec(dst, q - 1u, shift, stride, local_base, targets, 0u, tm, leaf_fn);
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
            fft_sparse_rec(dst, q - 1u, shift + half, stride, mid, targets, tm, count, leaf_fn);
            return;
        }
        for (uint32_t i = 0u; i < half; ++i) {
            gf256_r2_fwd_oop_gfni(dst + static_cast<size_t>(i) * stride,
                                  dst + static_cast<size_t>(i + half) * stride,
                                  src + static_cast<size_t>(i) * stride,
                                  src + static_cast<size_t>(i + half) * stride,
                                  tw, stride);
        }
        fft_sparse_rec(dst, q - 1u, shift, stride, local_base, targets, 0u, tm, leaf_fn);
        fft_sparse_rec(dst + static_cast<size_t>(half) * stride, q - 1u, shift + half, stride,
                       mid, targets, tm, count, leaf_fn);
    }

    template <typename LeafFn>
    void fft_sparse_from_src(uint8_t* dst,
                             const uint8_t* src,
                             uint32_t q,
                             uint32_t shift,
                             size_t stride,
                             const ErasedItem* targets,
                             uint32_t count,
                             LeafFn&& leaf_fn) const noexcept {
        fft_sparse_from_src_at(dst, src, q, shift, stride, 0u, targets, count,
                               std::forward<LeafFn>(leaf_fn));
    }

    // ========================================================================
    // ALGO-02 + ALGO-03: Reduced Subcoset Selector & Shifted Cropped Bulk IFFT
    // ========================================================================

    struct ReducedSubcoset {
        uint32_t q = 1u;
        uint32_t q_dim = 0u;
        uint32_t v = 0u;
        uint32_t ep_out = 0u;
        bool can_crop_bulk = false;
    };

    CHEETAH_NOINLINE_NOVEC ReducedSubcoset select_reduced_subcoset(
        const uint8_t* erased_mask, bool rec_all) const noexcept {
        const uint32_t T = block;
        ReducedSubcoset full{T, block_dim, 0u, 0u, false};
        if (has_gl8_conj || T <= 1u) return full;

        const uint32_t mapped_k = has_spillover ? bulk_k : K;
        uint32_t b = 0u;
        for (uint32_t j = 0u; j < mapped_k; ++j) {
            if (erased_mask[j] != 0u) ++b;
        }
        const uint32_t g = has_spillover ? spill_d : 0u;
        const uint32_t need_avail = b + g;

        uint8_t avail[128] = {};
        uint32_t total_ep = 0u;
        for (uint32_t i = 0u; i < T; ++i) {
            if (i < M) {
                if (erased_mask[K + i] == 0u) {
                    avail[i] = 1u;
                } else {
                    ++total_ep;
                }
            } else if (has_spillover) {
                const uint32_t sp_i = i - M;
                if (sp_i >= spill || erased_mask[bulk_k + sp_i] == 0u) {
                    avail[i] = 1u;
                }
            }
        }

        const uint32_t min_q = next_pow2_u32(std::max<uint32_t>(1u, need_avail));
        for (uint32_t q = min_q; q < T; q <<= 1u) {
            bool found = false;
            uint32_t best_v = 0u;
            uint32_t best_ep_out = total_ep;
            uint32_t best_avail = 0u;
            uint32_t best_bucket = 3u;
            for (uint32_t v = 0u; v < T; v += q) {
                uint32_t av = 0u;
                uint32_t ep_in = 0u;
                for (uint32_t j = 0u; j < q; ++j) {
                    const uint32_t idx = v + j;
                    av += avail[idx];
                    if (idx < M && erased_mask[K + idx] != 0u) ++ep_in;
                }
                if (av < need_avail) continue;
                const uint32_t ep_out = total_ep - ep_in;
                uint32_t bucket = 0u;
                if (rec_all && !has_spillover && gamma == 0u) {
                    bucket = (ep_out == 0u) ? 0u : ((ep_out <= 4u) ? 1u : 2u);
                }
                bool better = !found;
                if (!better) {
                    if (bucket != best_bucket) {
                        better = (bucket < best_bucket);
                    } else if (rec_all && ep_out != best_ep_out) {
                        better = (ep_out < best_ep_out);
                    } else if ((v == 0u) != (best_v == 0u)) {
                        better = (v == 0u);
                    } else if (av != best_avail) {
                        better = (av > best_avail);
                    }
                }
                if (better) {
                    found = true;
                    best_v = v;
                    best_ep_out = ep_out;
                    best_avail = av;
                    best_bucket = bucket;
                }
            }
            if (found) {
                ReducedSubcoset res{};
                res.q = q;
                res.q_dim = log2_pow2_u32(q);
                res.v = best_v;
                res.ep_out = best_ep_out;
                res.can_crop_bulk = (!has_gl8_conj && !has_spillover && gamma == 0u &&
                                     (!rec_all || (best_ep_out <= 4u && !bary_w_logs.empty())));
                return res;
            }
        }
        return full;
    }

    // Cropped bulk inverse transform I(T, q) with Carbon #1887 P0 shift fix (gamma == 0):
    //   - Starts with cur_shift = (blk * T) ^ v, cur_q = block_dim, target q_dim < block_dim.
    //   - At crop stage st in [q_dim, block_dim - 1]:
    //       w = stage_tw[st][cur_shift >> (st + 1)] ^ ((cur_shift >> st) & 1).
    //     Left child uses cur_shift; right child uses cur_shift ^ half (XOR, NEVER +!).
    //   - Scratch requirement: (cur_q - q_dim) * q <= T / 2 rows ALWAYS (0 workspace growth!).
    void ifft_cropped_serial_from_ptrs(uint8_t* dst,
                                       uint8_t* scratch,
                                       const uint8_t* const* src_ptrs,
                                       size_t src_off,
                                       uint32_t cur_q,
                                       uint32_t q_dim,
                                       uint32_t cur_shift,
                                       size_t stride,
                                       uint32_t in_lim) const noexcept {
        const uint32_t q_sz = uint32_t{1} << q_dim;
        if (in_lim == 0u) {
            std::memset(dst, 0, static_cast<size_t>(q_sz) * stride);
            return;
        }
        if (cur_q == q_dim) {
            ifft_serial_from_ptrs_rec(dst, src_ptrs, src_off, q_dim, cur_shift, stride, in_lim);
            return;
        }
        const uint32_t st = cur_q - 1u;
        const uint32_t half = uint32_t{1} << st;
        const uint8_t w = static_cast<uint8_t>(
            stage_tw[st][cur_shift >> (st + 1u)] ^ static_cast<uint8_t>((cur_shift >> st) & 1u));
        if (in_lim <= half) {
            if (w == 1u) {
                std::memset(dst, 0, static_cast<size_t>(q_sz) * stride);
                return;
            }
            ifft_cropped_serial_from_ptrs(dst, scratch, src_ptrs, src_off, cur_q - 1u, q_dim,
                                          cur_shift, stride, in_lim);
            if (w != 0u) {
                const uint8_t w1 = static_cast<uint8_t>(w ^ 1u);
                for (uint32_t i = 0u; i < q_sz; ++i) {
                    uint8_t* row = dst + static_cast<size_t>(i) * stride;
                    gf256_scale_mem_gfni(row, row, w1, stride);
                }
            }
            return;
        }
        if (w == 0u) {
            ifft_cropped_serial_from_ptrs(dst, scratch, src_ptrs, src_off, cur_q - 1u, q_dim,
                                          cur_shift, stride, half);
            return;
        }
        if (w == 1u) {
            ifft_cropped_serial_from_ptrs(dst, scratch, src_ptrs + half, src_off, cur_q - 1u, q_dim,
                                          cur_shift ^ half, stride, in_lim - half);
            return;
        }
        uint8_t* r_dst = scratch;
        uint8_t* next_scratch = scratch + static_cast<size_t>(q_sz) * stride;
        ifft_cropped_serial_from_ptrs(dst, next_scratch, src_ptrs, src_off, cur_q - 1u, q_dim,
                                      cur_shift, stride, half);
        ifft_cropped_serial_from_ptrs(r_dst, next_scratch, src_ptrs + half, src_off, cur_q - 1u,
                                      q_dim, cur_shift ^ half, stride, in_lim - half);
        for (uint32_t i = 0u; i < q_sz; ++i) {
            gf256_r2_inv_lo_only_gfni(dst + static_cast<size_t>(i) * stride,
                                      r_dst + static_cast<size_t>(i) * stride, w, stride);
        }
    }

    // Cooperative & serial wrapper accumulating cropped IFFT(T, q) into `acc[0..q-1]`.
    [[nodiscard]] bool ifft_cropped_slab_from_ptrs(uint8_t* acc,
                                     uint8_t* tmp,
                                     const uint8_t* const* src_ptrs,
                                     size_t src_off,
                                     uint32_t q_dim,
                                     uint32_t eff_shift,
                                     size_t stride,
                                     uint32_t in_lim,
                                     bool xor_acc,
                                     uint32_t lt,
                                     uint32_t ts,
                                     SpinBarrier* bar) const noexcept {
        const uint32_t T = block;
        const uint32_t q_sz = uint32_t{1} << q_dim;
        if (in_lim == 0u) {
            if (!xor_acc) {
                for (uint32_t i = lt; i < q_sz; i += ts) {
                    std::memset(acc + static_cast<size_t>(i) * stride, 0, stride);
                }
                if (ts > 1u && !barrier_sync_r1(bar)) return false;
            }
            return true;
        }
        if (ts <= 1u || !bar) {
            if (!xor_acc) {
                ifft_cropped_serial_from_ptrs(acc, tmp, src_ptrs, src_off, block_dim, q_dim,
                                              eff_shift, stride, in_lim);
            } else {
                ifft_cropped_serial_from_ptrs(tmp, tmp + static_cast<size_t>(q_sz) * stride,
                                              src_ptrs, src_off, block_dim, q_dim, eff_shift,
                                              stride, in_lim);
                for (uint32_t i = 0u; i < q_sz; ++i) {
                    xor_mem_avx2(acc + static_cast<size_t>(i) * stride,
                                 tmp + static_cast<size_t>(i) * stride, stride);
                }
            }
            return true;
        }

        // Parallel team (ts > 1): compute active size-q leaves into `work[0..T-1]`, then
        // run cooperative crop-reduction tree across stages st = q_dim .. block_dim - 1!
        uint8_t* work = xor_acc ? tmp : acc;
        const uint32_t num_sub = T >> q_dim;
        if (num_sub >= ts) {
            for (uint32_t sub = lt; sub < num_sub; sub += ts) {
                const uint32_t base_i = sub << q_dim;
                if (base_i >= in_lim) break;
                const uint32_t sub_lim = std::min(q_sz, in_lim - base_i);
                ifft_serial_from_ptrs_rec(work + static_cast<size_t>(base_i) * stride,
                                          src_ptrs + base_i, src_off, q_dim, eff_shift ^ base_i,
                                          stride, sub_lim);
            }
            if (!barrier_sync_r1(bar)) return false;
        } else {
            for (uint32_t sub = 0u; sub < num_sub; ++sub) {
                const uint32_t base_i = sub << q_dim;
                if (base_i >= in_lim) break;
                const uint32_t sub_lim = std::min(q_sz, in_lim - base_i);
                if (!ifft_slab_from_ptrs(work + static_cast<size_t>(base_i) * stride, src_ptrs + base_i,
                                    src_off, q_sz, eff_shift ^ base_i, stride, sub_lim, lt, ts,
                                    bar)) return false;
            }
        }

        for (uint32_t st = q_dim; st < block_dim; ++st) {
            const uint32_t half = uint32_t{1} << st;
            const uint32_t cur_groups = T >> (st + 1u);
            const uint32_t total_rows = cur_groups * q_sz;
            for (uint32_t idx = lt; idx < total_rows; idx += ts) {
                const uint32_t g = idx >> q_dim;
                const uint32_t r = idx & (q_sz - 1u);
                const uint32_t lo_base = g << (st + 1u);
                if (lo_base >= in_lim) continue;
                const uint32_t hi_base = lo_base + half;
                const uint32_t pair_shift = eff_shift ^ lo_base;
                const uint8_t w = static_cast<uint8_t>(
                    stage_tw[st][pair_shift >> (st + 1u)] ^
                    static_cast<uint8_t>((pair_shift >> st) & 1u));
                uint8_t* lo_row = work + static_cast<size_t>(lo_base + r) * stride;
                if (hi_base >= in_lim) {
                    if (w == 1u) {
                        std::memset(lo_row, 0, stride);
                    } else if (w != 0u) {
                        gf256_scale_mem_gfni(lo_row, lo_row, static_cast<uint8_t>(w ^ 1u), stride);
                    }
                } else if (w != 0u) {
                    const uint8_t* hi_row = work + static_cast<size_t>(hi_base + r) * stride;
                    if (w == 1u) {
                        copy_mem_avx2(lo_row, hi_row, stride);
                    } else {
                        gf256_r2_inv_lo_only_gfni(lo_row, hi_row, w, stride);
                    }
                }
            }
            if (!barrier_sync_r1(bar)) return false;
        }

        if (xor_acc) {
            for (uint32_t i = lt; i < q_sz; i += ts) {
                xor_mem_avx2(acc + static_cast<size_t>(i) * stride,
                             tmp + static_cast<size_t>(i) * stride, stride);
            }
            if (!barrier_sync_r1(bar)) return false;
        }
            return true;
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
        // Stage-3 #6A: explicit zero-alloc scratch for Wider Barycentric + step4/single-block ptrs.
        const size_t bary_meta = align64(static_cast<size_t>(K) * sizeof(uint8_t)) +
                                 align64(static_cast<size_t>(K) * sizeof(uint16_t)) +
                                 align64(static_cast<size_t>(kMaxBaryE) * sizeof(uint8_t)) +
                                 size_t{2048u};
        const size_t base_meta = std::max<size_t>({alg_meta, bary_meta, size_t{2048u}});
        return base_meta + size_t{960u};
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
                                    uint32_t max_t_per_ccd_override = 0u,
                                    uint32_t cb_override = 0u,
                                    bool allow_ceil_per_t = false) const noexcept {
        if (shard_bytes == 0) return 0;
        const size_t eff_cb =
            (cb_override > 0u) ? static_cast<size_t>(cb_override) : static_cast<size_t>(chunk_bytes);
        size_t cap = std::min(shard_bytes, eff_cb);
        if (strat == ParallelStrategy::ShardChunkParallel && nt > 1u) {
            const size_t per_t = allow_ceil_per_t
                                     ? (ceil_div_sz(ceil_div_sz(shard_bytes, 64u), nt) * 64u)
                                     : ((shard_bytes / nt) & ~size_t(63u));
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

    size_t min_tail_workspace_bytes() const noexcept {
        const size_t meta = metadata_scratch_bytes();
        const size_t min_sb = slab_bytes_for_tile(64u);
        const size_t pkt_bytes = align64(static_cast<size_t>(N) * size_t{64u}) +
                                 align64(static_cast<size_t>(N) * sizeof(uint8_t*));
        size_t base = 0u;
        size_t total = 0u;
        if (!checked_add_sz(meta, min_sb, base) ||
            !checked_add_sz(base, pkt_bytes, total)) {
            return kWorkspaceOverflow;
        }
        return total;
    }

    size_t required_workspace_bytes_for(size_t shard_bytes,
                                        ParallelStrategy st,
                                        uint32_t nt,
                                        uint32_t cb_in) const noexcept {
        if (M == 0 || shard_bytes == 0) return 0;
        if (profile == Regime1Profile::HighRate && M == 1u) return 0;
        const size_t ws_ceil = std::max<size_t>(
            size_t{65536u}, static_cast<size_t>(std::max<uint32_t>(1u, nt)) * size_t{64u});
        const size_t s_phys = std::min<size_t>(r1_phys_bytes64(shard_bytes), ws_ceil);
        const uint32_t hw_ccds = hw_num_ccds;
        const size_t meta = metadata_scratch_bytes();
        const size_t tile = effective_tile_bytes_for(s_phys, st, nt, hw_ccds, 0u, cb_in);
        size_t sb = 0u;
        if (!checked_mul_sz(slab_rows(), tile, sb)) return kWorkspaceOverflow;
        const size_t num_tiles = ceil_div_sz(s_phys, tile);
        size_t slabs = 1;
        if (st == ParallelStrategy::ShardChunkParallel) {
            slabs = std::min<size_t>(num_tiles, nt);
        } else if (st == ParallelStrategy::Hybrid2DCCD) {
            const uint32_t ccds = std::max<uint32_t>(1u, std::min<uint32_t>(nt, hw_ccds));
            slabs = (num_tiles <= 1u) ? 1u : std::min<size_t>(num_tiles, ccds);
        }
        size_t slabs_bytes = 0u;
        size_t total = 0u;
        if (!checked_mul_sz(slabs, sb, slabs_bytes) ||
            !checked_add_sz(meta, slabs_bytes, total)) {
            return kWorkspaceOverflow;
        }
        const size_t tail_min = min_tail_workspace_bytes();
        if (tail_min == kWorkspaceOverflow) return kWorkspaceOverflow;
        return std::max<size_t>(total, tail_min);
    }

    size_t required_workspace_bytes(size_t shard_bytes) const noexcept {
        return required_workspace_bytes_for(shard_bytes, strategy, num_threads_hint, chunk_bytes);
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
    CHEETAH_NOINLINE CodecStatus dispatch_tiles_coop_mt(size_t shard_bytes,
                                                        uint8_t* slab_base,
                                                        size_t avail,
                                                        ParallelStrategy eff_strat,
                                                        uint32_t nt,
                                                        uint32_t pool_ccds,
                                                        PinnedThreadPool* pool,
                                                        TileFn&& tile_fn,
                                                        bool eff_nt) const {
        auto finish_nt = [&]() noexcept {
            if (eff_nt) sfence_x86();
        };
        if (eff_strat == ParallelStrategy::ButterflyParallel) {
            const size_t desired = std::min(shard_bytes, static_cast<size_t>(chunk_bytes));
            const size_t tile = fit_tile_to_budget(shard_bytes, desired, 1u, avail);
            const size_t num_tiles = ceil_div_sz(shard_bytes, tile);
            if (!r1_pool_dispatch_butterfly(pool, [&](const ThreadContext& ctx) noexcept {
                    const uint32_t lt = ctx.global_tid;
                    const uint32_t ts = ctx.num_threads;
                    for (size_t t = 0; t < num_tiles; ++t) {
                        const size_t off = t * tile;
                        const size_t len = std::min(tile, shard_bytes - off);
                        if (!tile_fn(slab_base, off, len, lt, ts, ctx.global_barrier)) break;
                    }
                    finish_nt();
                })) {
                return CodecStatus::InternalError;
            }
            return CodecStatus::Ok;
        }
        const size_t desired = effective_tile_bytes_for(shard_bytes, eff_strat, nt, pool_ccds);
        const size_t tile = fit_tile_to_budget(shard_bytes, desired, pool_ccds, avail);
        const size_t sb = slab_bytes_for_tile(tile);
        const size_t num_tiles = ceil_div_sz(shard_bytes, tile);
        if (!r1_pool_dispatch_2d(
                pool, num_tiles, [&](const ThreadContext& ctx, size_t tb, size_t te) noexcept {
                    if (tb >= te) return;
                    const size_t slot =
                        (num_tiles < pool_ccds) ? tb : static_cast<size_t>(ctx.ccd_index);
                    uint8_t* slab = slab_base + slot * sb;
                    const uint32_t lt = ctx.local_tid;
                    const uint32_t ts = ctx.ccd_team_size;
                    for (size_t t = tb; t < te; ++t) {
                        const size_t off = t * tile;
                        const size_t len = std::min(tile, shard_bytes - off);
                        if (!tile_fn(slab, off, len, lt, ts, ctx.ccd_barrier)) break;
                    }
                    finish_nt();
                })) {
            return CodecStatus::InternalError;
        }
        return CodecStatus::Ok;
    }

    template <typename TileFn>
    CHEETAH_NOINLINE CodecStatus dispatch_tiles(size_t shard_bytes,
                                                CodecWorkspace& workspace,
                                                PinnedThreadPool* pool,
                                                TileFn&& tile_fn,
                                                uint32_t tile_flags = 0u) const {
        const bool eff_nt = (tile_flags & 1u) != 0u;
        const bool cold_dram = (tile_flags & 2u) != 0u;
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
        const bool is_cold = eff_nt || cold_dram;

        auto finish_nt = [&]() noexcept {
            if (eff_nt) sfence_x86();
        };

        if (!pool || pool->num_threads() <= 1u || strategy == ParallelStrategy::SingleThread) {
            size_t desired =
                effective_tile_bytes_for(shard_bytes, ParallelStrategy::SingleThread, 1u, 1u);
            const size_t rows = slab_rows();
            if (!is_cold && !has_spillover && shard_bytes >= size_t{2048u} && rows > 0u) {
                // Keep warm 1T zero-spillover FFT/IFFT slabs L1D-friendly (32 KiB for T<=16,
                // 64 KiB for T>=32, floor 512 B) while avoiding ragged splits on S < 2 KiB or
                // extra per-tile spillover passes on has_spillover codes (e.g. 200+50).
                const size_t l1_budget = (rows >= 64u) ? size_t{65536u} : size_t{32768u};
                const size_t l1_cap = std::max<size_t>(
                    size_t{512u}, (l1_budget / rows) & ~size_t(63u));
                if (desired > l1_cap) desired = l1_cap;
            } else if (is_cold && !has_spillover && !has_gl8_conj &&
                       profile == Regime1Profile::HighRate && block == 16u &&
                       stage_tw[3][0] == 0u && desired > size_t{2048u}) {
                // Keep the 16-row dual-acc slab (16 * 2112 B = 33 KiB) 100% inside 48 KiB L1D!
                desired = size_t{2048u};
            }
            const size_t tile = fit_tile_to_budget(shard_bytes, desired, 1u, avail);
            const size_t num_tiles = ceil_div_sz(shard_bytes, tile);
            r1_invoke_1t_tiles(tile_fn, slab_base, shard_bytes, tile, num_tiles);
            finish_nt();
            return CodecStatus::Ok;
        }

        const uint32_t nt = pool->num_threads();
        const uint32_t pool_ccds = pool->num_active_ccds();
        ParallelStrategy eff_strat = strategy;
        const size_t rows = slab_rows();
        const size_t stack_tile =
            (rows > 0u && kR1StackSlabBytes >= rows * size_t{64u})
                ? ((kR1StackSlabBytes / rows) & ~size_t(63u))
                : size_t{0u};

        if (eff_strat == ParallelStrategy::ShardChunkParallel) {
            // Stay lock-free whenever >= 2 64B stripes exist and either >= 2 workspace slabs
            // or a per-thread L1D/L2 stack slab can hold one full slab (+0 B WS!).
            if ((max_slabs_64 < 2u && stack_tile < 64u) || num_tiles_64 < 2u) {
                eff_strat = ParallelStrategy::ButterflyParallel;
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
            const uint32_t slot0_team = pool->ccd0_team_size();
            // On L3-warm Regime1 stripes (<= 2 MiB), stay strictly inside slot 0's local CCD
            // ONLY when the caller is currently running on slot 0's CCD and slot 0's CCD team
            // is substantial (>= 4 cores and >= half of min(nt, 8)) so narrow-CCD masks never
            // collapse a 16T pool to 2T and migrated callers never thrash a remote CCD!
            uint32_t eff_nt = nt;
            if (pool_ccds > 1u && !is_cold && fits_single_ccd_l3(N, shard_bytes) &&
                slot0_team >= 4u && slot0_team * 2u >= std::min<uint32_t>(nt, 8u) &&
                slot0_team < nt && pool->caller_on_slot0_ccd()) {
                eff_nt = slot0_team;
            }
            const size_t ws_active_cap =
                (stack_tile >= 64u) ? static_cast<size_t>(eff_nt)
                                    : std::min<size_t>(static_cast<size_t>(eff_nt), max_slabs_64);
            const size_t raw_active_64 = std::min<size_t>(ws_active_cap, num_tiles_64);
            // For non-spillover MTU packets (S < 4096, e.g. L74 64+16 & 128+32 S=1408: 22 x 64B),
            // use 64B partition units so 7-8 CCD-local workers balance to max 192B; for spillover
            // codes (e.g. 200+50 S=1408) or S >= 4096, keep 128B units to avoid odd-64B spillover tails.
            const bool use_unit128 =
                ((shard_bytes >= size_t{4096u}) || has_spillover) && ((shard_bytes & size_t{127u}) == 0u) &&
                (stack_tile >= 128u ||
                 (max_slabs_64 >> 1u) >=
                     std::min<size_t>(static_cast<size_t>(eff_nt), shard_bytes >> 7u));
            const size_t unit = use_unit128 ? size_t{128u} : size_t{64u};
            const size_t num_units = ceil_div_sz(shard_bytes, unit);
            const size_t raw_active = std::min<size_t>(raw_active_64, num_units);
            const size_t max_units_per_t = ceil_div_sz(num_units, raw_active);
            const uint32_t bal_nt =
                static_cast<uint32_t>(ceil_div_sz(num_units, max_units_per_t));
            const size_t max_my_bytes = std::min(shard_bytes, max_units_per_t * unit);

            size_t desired = effective_tile_bytes_for(
                shard_bytes, eff_strat, bal_nt, pool_ccds, max_ccd_team, 0u,
                /*allow_ceil_per_t=*/true);
            if (is_cold && !has_spillover && !has_gl8_conj &&
                profile == Regime1Profile::HighRate && block == 16u &&
                stage_tw[3][0] == 0u && desired > size_t{2048u}) {
                // Keep per-thread 16-row dual-acc slab (16 * 2112 B = 33 KiB) 100% L1D-resident!
                desired = size_t{2048u};
            } else if (!is_cold && !has_spillover && rows >= 128u &&
                       !(profile == Regime1Profile::HighRate && K <= block) &&
                       shard_bytes >= size_t{2048u} && desired > size_t{256u}) {
                // Keep per-thread 128-row slab+tmp (128 * 256 B = 32 KiB) inside 48 KiB L1D!
                desired = size_t{256u};
            }
            const size_t max_slab_tile = ((avail / rows) / bal_nt) & ~size_t(63u);
            const size_t target_tile = std::min(max_my_bytes, desired);
            const bool use_stack_slab =
                (stack_tile >= 64u) && (max_slab_tile < target_tile) && (stack_tile > max_slab_tile);
            const size_t eff_tile =
                use_stack_slab
                    ? std::max<size_t>(64u, std::min(target_tile, stack_tile))
                    : std::max<size_t>(64u, std::min(target_tile, max_slab_tile));
            const size_t base_u = num_units / bal_nt;
            const size_t rem_u = num_units % bal_nt;

            if (use_stack_slab) {
                if (!r1_pool_dispatch_subset(pool, bal_nt, [&](uint32_t rank, uint32_t, const ThreadContext&) noexcept {
                        const size_t rsz = static_cast<size_t>(rank);
                        const size_t sb_u = rsz * base_u + std::min<size_t>(rsz, rem_u);
                        const size_t se_u = sb_u + base_u + (rsz < rem_u ? 1u : 0u);
                        const size_t my_off = sb_u * unit;
                        const size_t my_end = std::min(shard_bytes, se_u * unit);
                        if (my_off >= my_end) return;
                        run_r1_stack_slab_range(my_off, my_end, eff_tile, tile_fn);
                        finish_nt();
                    })) {
                    return CodecStatus::InternalError;
                }
            } else {
                const size_t sb = slab_bytes_for_tile(eff_tile);
                if (!r1_pool_dispatch_subset(pool, bal_nt, [&](uint32_t rank, uint32_t, const ThreadContext&) noexcept {
                        const size_t rsz = static_cast<size_t>(rank);
                        const size_t sb_u = rsz * base_u + std::min<size_t>(rsz, rem_u);
                        const size_t se_u = sb_u + base_u + (rsz < rem_u ? 1u : 0u);
                        const size_t my_off = sb_u * unit;
                        const size_t my_end = std::min(shard_bytes, se_u * unit);
                        if (my_off >= my_end) return;
                        uint8_t* slab = slab_base + rsz * sb;
                        const size_t my_len = my_end - my_off;
                        const size_t k = ceil_div_sz(my_len, eff_tile);
                        if (k <= 1u) {
                            (void)tile_fn(slab, my_off, my_len, 0u, 1u, nullptr);
                        } else {
                            const size_t stripes = my_len >> 6;
                            const size_t sub_b = stripes / k;
                            const size_t sub_r = stripes % k;
                            size_t cur_off = my_off;
                            for (size_t i = 0u; i < k; ++i) {
                                const size_t cur_len = (sub_b + (i < sub_r ? 1u : 0u)) << 6;
                                (void)tile_fn(slab, cur_off, cur_len, 0u, 1u, nullptr);
                                cur_off += cur_len;
                            }
                        }
                        finish_nt();
                    })) {
                    return CodecStatus::InternalError;
                }
            }
            return CodecStatus::Ok;
        }

        return dispatch_tiles_coop_mt(shard_bytes, slab_base, avail, eff_strat, nt, pool_ccds,
                                      pool, std::forward<TileFn>(tile_fn), eff_nt);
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
        const bool eff_nt = allow_nt && effective_nt_for(shard_bytes, pool) &&
                            is_aligned64_ptr(dst_parity);
        auto run_range = [&](size_t off, size_t len) noexcept {
            for (size_t sub = 0; sub < len; sub += cb) {
                const size_t slen = std::min(cb, len - sub);
                for (uint32_t jb = 0; jb < K; jb += 32u) {
                    const uint32_t jcnt = std::min<uint32_t>(32u, K - jb);
                    const bool last = (jb + jcnt == K);
                    r1_raid5_xor_batch(dst_parity, data_shards + jb, jcnt, off + sub, slen,
                                       jb == 0, last && eff_nt);
                }
            }
            if (eff_nt) sfence_x86();
        };
        if (!pool || pool->num_threads() <= 1u || num_stripes <= 1u ||
            strategy == ParallelStrategy::SingleThread) {
            run_range(0, shard_bytes);
        } else {
            if (!pool->dispatch_shard_chunk_parallel(
                    num_stripes, [&](const ThreadContext&, size_t sb, size_t se) noexcept {
                        if (sb < se) run_range(sb * 64u, (se - sb) * 64u);
                    })) {
                return CodecStatus::InternalError;
            }
            if (const size_t tail = shard_bytes & size_t{63u}; tail > 0u) {
                run_range(num_stripes * 64u, tail);
            }
        }
        return CodecStatus::Ok;
    }

    // Algebraic Stage-3 Dual-Acc T=16 Ingress (+0 B WS, zero `tmp`, zero R2):
    // For Cantor LCH (stage_tw[3][0] == 0), accumulates directly into egress lo/hi slabs:
    //   p_lo = XOR_b ((tw_b ^ 1) * IFFT_8(L_b) ^ tw_b * IFFT_8(H_b))
    //   p_hi = XOR_b (tw_b * IFFT_8(L_b) ^ (tw_b ^ 1) * IFFT_8(H_b))
    void accum_t16_dual_acc_slab(uint8_t* p_lo,
                                 uint8_t* p_hi,
                                 size_t row_step,
                                 const uint8_t* const* data_shards,
                                 uint32_t mapped_k,
                                 size_t src_off,
                                 size_t len,
                                 uint32_t max_out,
                                 bool cold_pf) const noexcept {
        bool init_lo = false;
        bool init_hi = false;
        auto zero_half = [&](uint8_t* base) {
            for (uint32_t k = 0u; k < 8u; ++k) {
                std::memset(base + static_cast<size_t>(k) * row_step, 0, len);
            }
        };
        auto accum_half = [&](const uint8_t* const* sp_in, uint32_t in_lim,
                              uint32_t sub_shift, uint8_t w_lo) {
            if (in_lim == 0u) return;
            const uint8_t* sp8[8] = {};
            const uint8_t* const* sp = sp_in;
            if (in_lim < 8u) {
                for (uint32_t k = 0u; k < in_lim; ++k) sp8[k] = sp_in[k];
                sp = sp8;
            }
            const uint8_t tw7[7] = {
                stage_tw[2][sub_shift >> 3],
                stage_tw[1][sub_shift >> 2],
                stage_tw[1][(sub_shift + 4u) >> 2],
                stage_tw[0][sub_shift >> 1],
                stage_tw[0][(sub_shift + 2u) >> 1],
                stage_tw[0][(sub_shift + 4u) >> 1],
                stage_tw[0][(sub_shift + 6u) >> 1],
            };
            if (w_lo == 0u) {
                if (!init_hi) {
                    gf256_r8_inv_from_ptrs_gfni(p_hi, row_step, sp, src_off, tw7, len, cold_pf);
                    init_hi = true;
                } else {
                    gf256_r8_inv_from_ptrs_xor_acc_gfni(p_hi, row_step, sp, src_off, tw7, len,
                                                        cold_pf);
                }
            } else if (w_lo == 1u) {
                if (!init_lo) {
                    gf256_r8_inv_from_ptrs_gfni(p_lo, row_step, sp, src_off, tw7, len, cold_pf);
                    init_lo = true;
                } else {
                    gf256_r8_inv_from_ptrs_xor_acc_gfni(p_lo, row_step, sp, src_off, tw7, len,
                                                        cold_pf);
                }
            } else if (!init_lo && !init_hi) {
                gf256_r8_inv_from_ptrs_dual_acc_gfni(p_lo, p_hi, row_step, sp, src_off, tw7, w_lo,
                                                     len, true, cold_pf);
                init_lo = true;
                init_hi = true;
            } else {
                if (!init_lo) {
                    zero_half(p_lo);
                    init_lo = true;
                }
                if (!init_hi) {
                    zero_half(p_hi);
                    init_hi = true;
                }
                gf256_r8_inv_from_ptrs_dual_acc_gfni(p_lo, p_hi, row_step, sp, src_off, tw7, w_lo,
                                                     len, false, cold_pf);
            }
        };
        uint32_t pos = 0u;
        uint32_t shift = 16u;
        while (pos < mapped_k) {
            const uint32_t take = std::min<uint32_t>(16u, mapped_k - pos);
            const uint8_t tw_b = stage_tw[3][shift >> 4];
            accum_half(data_shards + pos, std::min<uint32_t>(8u, take), shift,
                       static_cast<uint8_t>(tw_b ^ 1u));
            if (take > 8u) {
                accum_half(data_shards + pos + 8u, take - 8u, shift + 8u, tw_b);
            }
            pos += take;
            shift += 16u;
        }
        if (!init_lo) zero_half(p_lo);
        if (!init_hi && max_out > 8u) zero_half(p_hi);
    }

    template <typename PtrT>
    CHEETAH_NOINLINE void run_raid5_slice_null_range_r1(const PtrT* data_shards,
                                                        uint8_t* parity_out,
                                                        size_t data_base_off,
                                                        uint32_t sd,
                                                        bool eff_nt,
                                                        size_t off,
                                                        size_t len) const {
        const size_t cb = chunk_bytes;
        const uint8_t* bsrcs[32];
        for (size_t sub = 0u; sub < len; sub += cb) {
            const size_t slen = std::min(cb, len - sub);
            uint32_t seen = 0u;
            uint32_t j = 0u;
            while (seen < sd) {
                uint32_t jcnt = 0u;
                while (j < K && jcnt < 32u) {
                    if (data_shards[j] != nullptr) {
                        bsrcs[jcnt++] = static_cast<const uint8_t*>(data_shards[j]) + data_base_off;
                    }
                    ++j;
                }
                const bool first = (seen == 0u);
                seen += jcnt;
                const bool last = (seen == sd);
                r1_raid5_xor_batch(parity_out, bsrcs, jcnt, off + sub, slen, first, last && eff_nt);
            }
        }
        if (eff_nt) sfence_x86();
    }

    template <typename PtrT>
    CHEETAH_NOINLINE CodecStatus encode_raid5_slice_null_r1(const PtrT* data_shards,
                                                            uint8_t* parity_out,
                                                            size_t shard_bytes,
                                                            PinnedThreadPool* pool,
                                                            size_t data_base_off,
                                                            bool allow_nt) const {
        uint32_t sd = 0u;
        for (uint32_t j = 0u; j < K; ++j) {
            if (data_shards[j] != nullptr) ++sd;
        }
        if (sd == 0u) {
            std::memset(parity_out, 0, shard_bytes);
            return CodecStatus::Ok;
        }
        const size_t num_stripes = shard_bytes / 64u;
        const bool eff_nt = allow_nt && effective_nt_for(shard_bytes, pool) &&
                            is_aligned64_ptr(parity_out);
        if (!pool || pool->num_threads() <= 1u || num_stripes <= 1u ||
            strategy == ParallelStrategy::SingleThread) {
            run_raid5_slice_null_range_r1(data_shards, parity_out, data_base_off, sd, eff_nt, 0u, shard_bytes);
        } else {
            if (!r1_pool_dispatch_chunks(
                    pool, num_stripes, [&](const ThreadContext&, size_t sb, size_t se) noexcept {
                        if (sb < se) {
                            run_raid5_slice_null_range_r1(data_shards, parity_out, data_base_off, sd,
                                                          eff_nt, sb * 64u, (se - sb) * 64u);
                        }
                    })) {
                return CodecStatus::InternalError;
            }
            if (const size_t tail = shard_bytes & size_t{63u}; tail > 0u) {
                run_raid5_slice_null_range_r1(data_shards, parity_out, data_base_off, sd,
                                              eff_nt, num_stripes * 64u, tail);
            }
        }
        return CodecStatus::Ok;
    }

    CHEETAH_NOINLINE CodecStatus encode_internal(const uint8_t* const* data_shards,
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
            return encode_raid5_slice_null_r1(data_shards, parity_shards[0], shard_bytes, pool,
                                              data_base_off, allow_nt);
        }

        const size_t tail = shard_bytes & size_t{63u};
        if (has_direct_lch_mat_ && parity_write_mask == nullptr &&
            !allow_null_data && data_base_off == 0u) [[likely]] {
            const size_t min_ws = (tail == 0u)
                                      ? (metadata_scratch_bytes() + slab_bytes_for_tile(64u))
                                      : min_tail_workspace_bytes();
            if (min_ws == kWorkspaceOverflow || workspace.capacity_bytes() < min_ws) [[unlikely]] {
                return CodecStatus::WorkspaceTooSmall;
            }
            if (!workspace.data() || !is_aligned64_ptr(workspace.data())) [[unlikely]] {
                return CodecStatus::UnalignedBuffer;
            }
#if defined(CHEETAH_INSTANTIATE_AVX512_GFNI)
            namespace r0_kns_lch = cheetah_core::r0_avx512_gfni;
#else
            namespace r0_kns_lch = cheetah_core::r0_gfni;
#endif
            const bool is_mt_pool = (pool != nullptr && pool->num_threads() > 1u &&
                                     strategy != ParallelStrategy::SingleThread);
            const bool direct_nt =
                (nt_policy != 1u) &&
                (effective_nt_for(shard_bytes, pool) ||
                 (!is_mt_pool && shard_bytes >= size_t{65536u} && N >= 12u));
            const bool eff_nt = allow_nt && direct_nt &&
                                all_ptrs_aligned64_at(parity_shards, M, 0u, nullptr);
            const size_t strip_cap1p = (M <= 4u) ? size_t{4096u} : size_t{2048u};
            const size_t strip1p = (chunk_bytes > 0u && chunk_bytes <= strip_cap1p)
                                       ? static_cast<size_t>(chunk_bytes)
                                       : strip_cap1p;
            auto eval_range = [&](size_t off, size_t len) noexcept {
                if (has_col_lch_mat_ && !eff_nt && len <= size_t{4096u}) {
                    r0_kns_lch::gf256_encode_1pass_pretransposed(
                        parity_shards, M, data_shards, K, lch_col_mat_,
                        off, len, lch_row0_ones_, lch_col0_ones_);
                } else {
                    r0_kns_lch::gf256_matmul_dispatch_range(
                        parity_shards, M, data_shards, K, lch_row_mat_,
                        off, len, strip1p, lch_row0_ones_, lch_col0_ones_, eff_nt);
                }
            };
            if (!pool || pool->num_threads() <= 1u || strategy == ParallelStrategy::SingleThread) [[likely]] {
                eval_range(0u, shard_bytes);
                return CodecStatus::Ok;
            }
            const uint64_t total_work = static_cast<uint64_t>(K + M) * static_cast<uint64_t>(shard_bytes);
            uint64_t max_useful = std::max<uint64_t>(uint64_t{1u}, total_work / (uint64_t{64u} * 1024u));
            const uint32_t ccd0_team = pool->thread_context(0u).ccd_team_size;
            if (total_work < (uint64_t{768u} * 1024u) && ccd0_team > 0u &&
                max_useful > static_cast<uint64_t>(ccd0_team)) {
                max_useful = static_cast<uint64_t>(ccd0_team);
            }
            const uint32_t active_t =
                static_cast<uint32_t>(std::min<uint64_t>(pool->num_threads(), max_useful));
            const unsigned unit_shift =
                (shard_bytes >= size_t{1048576u}) ? 12u : ((shard_bytes >= size_t{65536u}) ? 9u : 6u);
            const size_t unit_bytes = size_t{1u} << unit_shift;
            const size_t num_units = (shard_bytes + unit_bytes - size_t{1u}) >> unit_shift;
            if (active_t <= 1u || num_units <= 1u) {
                eval_range(0u, shard_bytes);
                return CodecStatus::Ok;
            }
            if (!pool->dispatch_subset_chunks(num_units, active_t, [&](uint32_t, size_t sb, size_t se) noexcept {
                    const size_t off = sb << unit_shift;
                    const size_t end = std::min(shard_bytes, se << unit_shift);
                    if (off < end) eval_range(off, end - off);
                })) {
                return CodecStatus::InternalError;
            }
            return CodecStatus::Ok;
        }
        if (tail == 0u) [[likely]] {
            return encode_aligned_internal(data_shards, parity_shards, parity_write_mask,
                                           shard_bytes, workspace, pool, data_base_off,
                                           allow_null_data, allow_nt);
        }
        bool any_out = true;
        if (parity_write_mask) {
            any_out = false;
            for (uint32_t r = 0u; r < M; ++r) {
                if (parity_write_mask[r] != 0u) {
                    any_out = true;
                    break;
                }
            }
        }
        if (!any_out) return CodecStatus::Ok;
        const size_t need_ws = min_tail_workspace_bytes();
        if (need_ws == kWorkspaceOverflow || workspace.capacity_bytes() < need_ws) {
            return CodecStatus::WorkspaceTooSmall;
        }
        if (!workspace.data() || !is_aligned64_ptr(workspace.data())) {
            return CodecStatus::UnalignedBuffer;
        }
        const size_t bulk = shard_bytes & ~size_t{63u};
        if (bulk > 0u) {
            const CodecStatus st = encode_aligned_internal(
                data_shards, parity_shards, parity_write_mask, bulk, workspace, pool,
                data_base_off, allow_null_data, allow_nt);
            if (st != CodecStatus::Ok) return st;
        }
        return encode_tail_64B(data_shards, parity_shards, parity_write_mask, bulk, tail,
                               workspace, data_base_off, allow_null_data);
    }

    CHEETAH_NOINLINE CodecStatus encode_tail_64B(const uint8_t* const* data_shards,
                                                 uint8_t* const* parity_shards,
                                                 const uint8_t* parity_write_mask,
                                                 size_t bulk,
                                                 size_t tail,
                                                 CodecWorkspace& workspace,
                                                 size_t data_base_off,
                                                 bool allow_null_data) const {
        const size_t sub_cap = metadata_scratch_bytes() + slab_bytes_for_tile(64u);
        uint8_t* pkt_base = workspace.data() + sub_cap;
        auto** ptr_tbl = reinterpret_cast<uint8_t**>(
            pkt_base + align64(static_cast<size_t>(N) * size_t{64u}));
        const auto** d_pkts = const_cast<const uint8_t**>(ptr_tbl);
        uint8_t** p_pkts = ptr_tbl + K;
        for (uint32_t j = 0u; j < K; ++j) {
            if (allow_null_data && data_shards[j] == nullptr) {
                d_pkts[j] = nullptr;
            } else {
                uint8_t* p = pkt_base + static_cast<size_t>(j) * 64u;
                std::memset(p, 0, 64u);
                std::memcpy(p, data_shards[j] + data_base_off + bulk, tail);
                d_pkts[j] = p;
            }
        }
        for (uint32_t r = 0u; r < M; ++r) {
            uint8_t* p = pkt_base + static_cast<size_t>(K + r) * 64u;
            std::memset(p, 0, 64u);
            p_pkts[r] = p;
        }
        R1SubWorkspaceView sub_view(workspace.data(), sub_cap);
        const CodecStatus tst = encode_aligned_internal(
            d_pkts, p_pkts, parity_write_mask, 64u, sub_view.ws, nullptr, 0u,
            allow_null_data, /*allow_nt=*/false);
        if (tst != CodecStatus::Ok) return tst;
        for (uint32_t r = 0u; r < M; ++r) {
            if (!parity_write_mask || parity_write_mask[r] != 0u) {
                std::memcpy(parity_shards[r] + bulk, p_pkts[r], tail);
            }
        }
        return CodecStatus::Ok;
    }

    CodecStatus encode_aligned_internal(const uint8_t* const* data_shards,
                                        uint8_t* const* parity_shards,
                                        const uint8_t* parity_write_mask,
                                        size_t shard_bytes,
                                        CodecWorkspace& workspace,
                                        PinnedThreadPool* pool,
                                        size_t data_base_off = 0u,
                                        bool allow_null_data = false,
                                        bool allow_nt = true) const {
        (void)allow_null_data;
        if (profile == Regime1Profile::HighRate) {
            const bool eff_nt = allow_nt && effective_nt_for(shard_bytes, pool) &&
                                all_ptrs_aligned64_at(parity_shards, M, 0u, parity_write_mask);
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
            if (!has_gl8_conj && parity_write_mask != nullptr) {
                for (uint32_t r = 0u; r < max_out; ++r) {
                    masked_out_ptrs[r] = (parity_write_mask[r] != 0u) ? parity_shards[r] : nullptr;
                }
                direct_out_ptrs = masked_out_ptrs;
            }
            const bool use_t16_dual_acc =
                (T == 16u && !has_spillover && !has_gl8_conj && stage_tw[3][0] == 0u);
            return dispatch_tiles(
                shard_bytes, workspace, pool,
                [&](uint8_t* slab, size_t off, size_t len, uint32_t lt, uint32_t ts,
                    SpinBarrier* bar) noexcept -> bool {
                    const size_t src_off = data_base_off + off;
                    if (use_t16_dual_acc && ts == 1u) {
                        const size_t row_step =
                            ((len & size_t{1023u}) == 0u) ? (len + size_t{64u}) : len;
                        uint8_t* p_lo = slab;
                        uint8_t* p_hi = slab + size_t{8u} * row_step;
                        accum_t16_dual_acc_slab(p_lo, p_hi, row_step, data_shards, mapped_k,
                                                src_off, len, max_out, eff_nt);
                        {
                            const uint8_t tw7_0[7] = {
                                stage_tw[2][0], stage_tw[1][0], stage_tw[1][1],
                                stage_tw[0][0], stage_tw[0][1], stage_tw[0][2], stage_tw[0][3],
                            };
                            uint8_t* dp8[8] = {};
                            uint8_t* const* dp = direct_out_ptrs;
                            if (max_out < 8u) {
                                for (uint32_t r = 0u; r < max_out; ++r) dp8[r] = direct_out_ptrs[r];
                                dp = dp8;
                            }
                            gf256_r8_fwd_to_ptrs_gfni(dp, off, p_lo, row_step, tw7_0, len, eff_nt);
                        }
                        if (max_out > 8u) {
                            const uint8_t tw7_8[7] = {
                                stage_tw[2][1], stage_tw[1][2], stage_tw[1][3],
                                stage_tw[0][4], stage_tw[0][5], stage_tw[0][6], stage_tw[0][7],
                            };
                            uint8_t* dp8[8] = {};
                            uint8_t* const* dp = direct_out_ptrs + 8u;
                            if (max_out < 16u) {
                                for (uint32_t r = 8u; r < max_out; ++r) {
                                    dp8[r - 8u] = direct_out_ptrs[r];
                                }
                                dp = dp8;
                            }
                            gf256_r8_fwd_to_ptrs_gfni(dp, off, p_hi, row_step, tw7_8, len, eff_nt);
                        }
                        return true;
                    }
                    uint8_t* acc = slab;
                    uint8_t* tmp = slab + static_cast<size_t>(T) * len;
                    bool acc_init = false;
                    uint32_t pos = 0;
                    uint32_t shift = T;
                    while (pos < mapped_k) {
                        const uint32_t take = std::min(T, mapped_k - pos);
                        if (!has_gl8_conj) {
                            if (!acc_init) {
                                if (!ifft_slab_from_ptrs(acc, data_shards + pos, src_off, T, shift, len,
                                                    take, lt, ts, bar, eff_nt)) return false;
                                acc_init = true;
                            } else {
                                if (!ifft_slab_from_ptrs_xor_acc(acc, tmp, data_shards + pos, src_off, T,
                                                            shift, len, take, lt, ts, bar, eff_nt)) return false;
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
                            if (ts > 1u && !barrier_sync_r1(bar)) return false;
                            if (!ifft_slab(dst_blk, T, shift, len, take, lt, ts, bar)) return false;
                            if (acc_init) {
                                for (uint32_t i = lt; i < T; i += ts) {
                                    xor_mem_avx2(acc + static_cast<size_t>(i) * len,
                                                 tmp + static_cast<size_t>(i) * len, len);
                                }
                                if (ts > 1u && !barrier_sync_r1(bar)) return false;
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
                        if (ts > 1u && !barrier_sync_r1(bar)) return false;
                    }
                    if (!has_spillover) {
                        if (!has_gl8_conj) {
                            if (!fft_slab_to_ptrs(direct_out_ptrs, off, acc, T, 0u, len, max_out,
                                             eff_nt, lt, ts, bar)) return false;
                            return true;
                        }
                        if (!fft_slab(acc, T, 0u, len, max_out, lt, ts, bar)) return false;
                        for (uint32_t r = lt; r < max_out; r += ts) {
                            if (!parity_write_mask || parity_write_mask[r] != 0) {
                                store_shard_slice(parity_shards[r],
                                                  acc + static_cast<size_t>(r) * len, off, len,
                                                  eff_nt);
                            }
                        }
                        if (ts > 1u && !barrier_sync_r1(bar)) return false;
                        return true;
                    }
                    if (aligned_spill_u >= 2u) {
                        // C-2b Wire-Exact Aligned-Block Spillover Solver (+0 B WS in [acc, tmp]):
                        //   u = 2^a in [2, T/2], h = T - u <= M, k = M - h in {0} U {2^b < u}.
                        const uint32_t u = aligned_spill_u;
                        const uint32_t a = aligned_spill_a;
                        const uint32_t h = aligned_spill_h;
                        const uint32_t k = aligned_spill_k;
                        const uint32_t b = aligned_spill_b;

                        // Phase A: Top log2(T/u) forward FFT stages on acc[0..T).
                        if (!fft_top_stages(acc, T, 0u, a, len, lt, ts, bar)) return false;

                        // Phase B: Populate tail slots tmp[k..u) (zeroing null & shortened slots)
                        // and run partial IFFTs.
                        const uint32_t tail_slots = u - k;
                        for (uint32_t idx = lt; idx < tail_slots; idx += ts) {
                            uint8_t* dst_row = tmp + static_cast<size_t>(k + idx) * len;
                            if (idx < spill && data_shards[bulk_k + idx] != nullptr) {
                                copy_mem_avx2(dst_row, data_shards[bulk_k + idx] + src_off, len);
                            } else {
                                std::memset(dst_row, 0, len);
                            }
                        }
                        if (ts > 1u && !barrier_sync_r1(bar)) return false;

                        if (k == 0u) {
                            if (!ifft_slab(tmp, u, h, len, u, lt, ts, bar)) return false;
                        } else {
                            const uint32_t num_m = u / k;
                            if (k > 1u) {
                                if (ts <= 1u || !bar || (num_m - 1u) >= ts || k <= 4u) {
                                    for (uint32_t m = 1u + lt; m < num_m; m += ts) {
                                        ifft_serial_rec(tmp + static_cast<size_t>(m * k) * len, b,
                                                        h + m * k, len, k);
                                    }
                                    if (ts > 1u && !barrier_sync_r1(bar)) return false;
                                } else {
                                    for (uint32_t m = 1u; m < num_m; ++m) {
                                        if (!ifft_slab(tmp + static_cast<size_t>(m * k) * len, k,
                                                  h + m * k, len, k, lt, ts, bar)) return false;
                                    }
                                }
                            }

                            // Phase C (k >= 1): Solve tmp[0..k), copy to disjoint tmp[u..u+k)
                            // (u + k < 2u <= T), emit [h, M) via direct_out_ptrs + h, and finish
                            // stages b..a-1 of the size-u IFFT on tmp[0..u) at shift h.
                            for (uint32_t r = lt; r < k; r += ts) {
                                uint8_t* dst_r = tmp + static_cast<size_t>(r) * len;
                                copy_mem_avx2(dst_r, acc + static_cast<size_t>(T - k + r) * len,
                                              len);
                                for (uint32_t m = 1u; m < num_m; ++m) {
                                    xor_mem_avx2(dst_r, tmp + static_cast<size_t>(m * k + r) * len,
                                                 len);
                                }
                                copy_mem_avx2(tmp + static_cast<size_t>(u + r) * len, dst_r, len);
                            }
                            if (ts > 1u && !barrier_sync_r1(bar)) return false;

                            if (max_out > h) {
                                const uint32_t tail_out = std::min<uint32_t>(k, max_out - h);
                                if (k == 1u) {
                                    if (lt == 0u && direct_out_ptrs[h] != nullptr) {
                                        if (eff_nt && is_aligned64_ptr(direct_out_ptrs[h] + off)) {
                                            store_mem_nt_avx2(direct_out_ptrs[h] + off,
                                                              tmp + static_cast<size_t>(u) * len,
                                                              len);
                                        } else {
                                            copy_mem_avx2(direct_out_ptrs[h] + off,
                                                          tmp + static_cast<size_t>(u) * len, len);
                                        }
                                    }
                                    if (ts > 1u && !barrier_sync_r1(bar)) return false;
                                } else {
                                    if (!fft_slab_to_ptrs(direct_out_ptrs + h, off,
                                                     tmp + static_cast<size_t>(u) * len, k, h, len,
                                                     tail_out, eff_nt, lt, ts, bar)) return false;
                                }
                            }

                            if (!ifft_upper_stages(tmp, u, h, b, len, lt, ts, bar)) return false;
                        }

                        // Phase D: Patch all cosets o in {0, u, ..., h - u} and emit [0, h)
                        // exclusively through direct_out_ptrs clamped by max_out.
                        for (uint32_t r = lt; r < tail_slots; r += ts) {
                            uint8_t* patch_r = tmp + static_cast<size_t>(r) * len;
                            xor_mem_avx2(patch_r, acc + static_cast<size_t>(h + r) * len, len);
                            for (uint32_t o = 0u; o < h; o += u) {
                                xor_mem_avx2(acc + static_cast<size_t>(o + r) * len, patch_r, len);
                            }
                        }
                        if (ts > 1u && !barrier_sync_r1(bar)) return false;

                        const uint32_t head_out = std::min<uint32_t>(h, max_out);
                        const uint32_t num_out_cosets = (head_out + u - 1u) / u;
                        if (ts <= 1u || !bar || num_out_cosets >= ts) {
                            for (uint32_t c_idx = lt; c_idx < num_out_cosets; c_idx += ts) {
                                const uint32_t o = c_idx * u;
                                const uint32_t lim = std::min<uint32_t>(u, head_out - o);
                                fft_serial_to_ptrs_rec(direct_out_ptrs + o, off,
                                                       acc + static_cast<size_t>(o) * len, a, o,
                                                       len, lim, eff_nt);
                            }
                            if (ts > 1u && !barrier_sync_r1(bar)) return false;
                        } else {
                            for (uint32_t c_idx = 0u; c_idx < num_out_cosets; ++c_idx) {
                                const uint32_t o = c_idx * u;
                                const uint32_t lim = std::min<uint32_t>(u, head_out - o);
                                if (!fft_slab_to_ptrs(direct_out_ptrs + o, off,
                                                 acc + static_cast<size_t>(o) * len, u, o, len, lim,
                                                 eff_nt, lt, ts, bar)) return false;
                            }
                        }
                        return true;
                    }
                    // General Spillover HighRate Block-0 Interpolation:
                    //   h0 = FFT_0(acc, T), delta[j] = h0[M+j] ^ (data[bulk_k+j] if j < spill else 0)
                    if (!fft_slab(acc, T, 0u, len, T, lt, ts, bar)) return false;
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
                    if (ts > 1u && !barrier_sync_r1(bar)) return false;
                    if (spill_mode == SpilloverMode::Cauchy) {
                        cauchy_spill_accum_rows(
                            acc, max_out, parity_write_mask, len, lt, ts,
                            [&](uint32_t ri, uint8_t* row) {
                                store_shard_slice(parity_shards[ri], row, off, len, eff_nt);
                            });
                        if (ts > 1u && !barrier_sync_r1(bar)) return false;
                    } else {
                        for (uint32_t i = lt; i < M; i += ts) {
                            std::memset(tmp + static_cast<size_t>(i) * len, 0, len);
                        }
                        for (uint32_t j = lt; j < spill_d; j += ts) {
                            gf256_scale_mem_gfni(tmp + static_cast<size_t>(M + j) * len,
                                                 acc + static_cast<size_t>(M + j) * len,
                                                 spill_mini_lam_surv[j], len);
                        }
                        if (ts > 1u && !barrier_sync_r1(bar)) return false;
                        if (!ifft_slab(tmp, T, 0u, len, T, lt, ts, bar)) return false;
                        if (!formal_deriv_parallel_r1(tmp, T, len, all_unit_deriv, deriv_scale.data(),
                                                 lt, ts, bar)) return false;
                        if (!fft_slab(tmp, T, 0u, len, max_out, lt, ts, bar)) return false;
                        for (uint32_t i = lt; i < max_out; i += ts) {
                            if (parity_write_mask && parity_write_mask[i] == 0) continue;
                            uint8_t* row = acc + static_cast<size_t>(i) * len;
                            gf256_scale_xor_mem_gfni(row, tmp + static_cast<size_t>(i) * len,
                                                     spill_mini_inv_lam_d[i], len);
                            store_shard_slice(parity_shards[i], row, off, len, eff_nt);
                        }
                        if (ts > 1u && !barrier_sync_r1(bar)) return false;
                    }
                                    return true;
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

            // Per-block masked pointers built inside tile (P <= 128) to keep outer frame lean.

            return dispatch_tiles(
                shard_bytes, workspace, pool,
                [&](uint8_t* slab, size_t off, size_t len, uint32_t lt, uint32_t ts,
                    SpinBarrier* bar) noexcept -> bool {
                    const size_t src_off = data_base_off + off;
                    uint8_t* coeffs = slab;
                    uint8_t* ev = slab + static_cast<size_t>(P) * len;
                    if (!has_spillover) {
                        if (!has_gl8_conj) {
                            if (!ifft_slab_from_ptrs(coeffs, data_shards, src_off, P, 0u, len, K, lt, ts,
                                                bar)) return false;
                        } else {
                            for (uint32_t i = lt; i < P; i += ts) {
                                if (i < K && data_shards[i] != nullptr) {
                                    load_shard_slice(coeffs + static_cast<size_t>(i) * len,
                                                     data_shards[i], src_off, len);
                                } else {
                                    std::memset(coeffs + static_cast<size_t>(i) * len, 0, len);
                                }
                            }
                            if (ts > 1u && !barrier_sync_r1(bar)) return false;
                            if (!ifft_slab(coeffs, P, 0u, len, K, lt, ts, bar)) return false;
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
                        if (ts > 1u && !barrier_sync_r1(bar)) return false;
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
                            if (ts > 1u && !barrier_sync_r1(bar)) return false;
                        } else {
                            for (uint32_t i = lt; i < K; i += ts) {
                                gf256_scale_mem_gfni(ev + static_cast<size_t>(i) * len,
                                                     coeffs + static_cast<size_t>(i) * len,
                                                     spill_mini_lam_surv[i], len);
                            }
                            if (ts > 1u && !barrier_sync_r1(bar)) return false;
                            if (!ifft_slab(ev, P, 0u, len, K, lt, ts, bar)) return false;
                            if (!formal_deriv_parallel_r1(ev, P, len, all_unit_deriv,
                                                     deriv_scale.data(), lt, ts, bar)) return false;
                            if (!fft_slab(ev, P, 0u, len, P, lt, ts, bar)) return false;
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
                            if (ts > 1u && !barrier_sync_r1(bar)) return false;
                        }
                        if (last_active_p_done == UINT32_MAX) return true;
                        if (!ifft_slab(coeffs, P, 0u, len, P, lt, ts, bar)) return false;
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
                                uint8_t* blk_par_buf[128];
                                uint8_t* const* blk_par_ptrs = parity_shards + p_done;
                                if (parity_write_mask != nullptr) {
                                    for (uint32_t i = 0u; i < blk_out; ++i) {
                                        blk_par_buf[i] = (parity_write_mask[p_done + i] != 0u)
                                                             ? parity_shards[p_done + i]
                                                             : nullptr;
                                    }
                                    blk_par_ptrs = blk_par_buf;
                                }
                                if (is_last) {
                                    if (!fft_slab_to_ptrs(blk_par_ptrs, off, coeffs, P,
                                                     shift, len, blk_out, eff_nt, lt, ts,
                                                     bar)) return false;
                                } else {
                                    if (!fft_slab_from_src_to_ptrs(blk_par_ptrs, off, ev,
                                                              coeffs, P, shift, len, blk_out,
                                                              eff_nt, lt, ts, bar)) return false;
                                }
                            } else {
                                uint8_t* ev_buf = is_last ? coeffs : ev;
                                if (is_last) {
                                    if (!fft_slab(coeffs, P, shift, len, blk_out, lt, ts, bar)) return false;
                                } else {
                                    if (!fft_slab_from_src(ev, coeffs, P, shift, len, blk_out, lt, ts,
                                                      bar)) return false;
                                }
                                for (uint32_t i = lt; i < blk_out; i += ts) {
                                    if (!parity_write_mask || parity_write_mask[p_done + i] != 0) {
                                        store_shard_slice(parity_shards[p_done + i],
                                                          ev_buf + static_cast<size_t>(i) * len,
                                                          off, len, eff_nt);
                                    }
                                }
                                if (ts > 1u && !barrier_sync_r1(bar)) return false;
                            }
                        }
                        p_done += take;
                        shift += P;
                    }
                                    return true;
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
                SpinBarrier* bar) noexcept -> bool {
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
                if (ts > 1u && !barrier_sync_r1(bar)) return false;
                if (!ifft_slab(slab, n_par, 0u, len, K, lt, ts, bar)) return false;
                if (!formal_deriv_parallel_r1(slab, n_par, len, all_unit_deriv, deriv_scale.data(),
                                         lt, ts, bar)) return false;
                if (!fft_slab(slab, n_par, 0u, len, max_out, lt, ts, bar)) return false;
                for (uint32_t r = lt; r < M; r += ts) {
                    if (!parity_write_mask || parity_write_mask[r] != 0) {
                        scale_and_store_shard_slice(parity_shards[r],
                                                    slab + static_cast<size_t>(K + r) * len, off,
                                                    len, mid_enc_inv_ld[r], eff_nt);
                    }
                }
                if (ts > 1u && !barrier_sync_r1(bar)) return false;
                            return true;
},
            eff_nt);
    }

    // Fused zero-external-syndrome-buffer parity verification (all 3 profiles + M==1 RAID-5).
    CodecStatus verify_fused_internal(const void* const* data_shards,
                                      const void* const* parity_shards,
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
        const auto& sec = CHEETAH_R1_SEC_KERNELS();
        std::atomic<uint32_t> mismatch{0u};

        // M == 1 RAID-5: 0B workspace (stack-buffered), accepts (NULL, 0) cleanly!
        if (profile == Regime1Profile::HighRate && M == 1u) {
            const size_t num_stripes = shard_bytes / 64u;
            const uint8_t* p_rec = static_cast<const uint8_t*>(parity_shards[0]);
            auto run_r = [&](size_t off, size_t len) noexcept {
                constexpr size_t kSub = 1024u;
                alignas(64) uint8_t tmp[kSub];
                const uint8_t* bsrcs[32];
                for (size_t sub = 0u; sub < len; ) {
                    if (mismatch.load(std::memory_order_relaxed) != 0u) return;
                    const size_t slen = std::min(kSub, len - sub);
                    const size_t cur = off + sub;
                    for (uint32_t jb = 0u; jb < K; jb += 32u) {
                        const uint32_t jcnt = std::min<uint32_t>(32u, K - jb);
                        for (uint32_t u = 0u; u < jcnt; ++u) bsrcs[u] = static_cast<const uint8_t*>(data_shards[jb + u]) + cur;
                        r1_raid5_xor_batch(tmp, bsrcs, jcnt, 0u, slen, jb == 0u, false);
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
                r1_invoke_1t_range(run_r, 0u, shard_bytes);
            } else {
                if (!r1_pool_dispatch_chunks(
                        pool, num_stripes, [&](const ThreadContext&, size_t sb, size_t se) noexcept {
                            if (sb < se) run_r(sb * 64u, (se - sb) * 64u);
                        })) {
                    out_match = false;
                    return CodecStatus::InternalError;
                }
                if (const size_t tail = shard_bytes & size_t{63u}; tail > 0u) {
                    r1_invoke_1t_range(run_r, num_stripes * 64u, tail);
                }
            }
            out_match = (mismatch.load(std::memory_order_acquire) == 0u);
            return CodecStatus::Ok;
        }

        const size_t v_tile_cap = compute_verify_tile_cap(
            static_cast<size_t>(M), size_t{64u}, static_cast<size_t>(block));
        const size_t v_tile = std::min(r1_phys_bytes64(shard_bytes), v_tile_cap);
        const size_t enc_ws = required_workspace_bytes(v_tile);
        size_t req_ws = 0u;
        if (enc_ws == kWorkspaceOverflow || !checked_align64_sz(enc_ws, req_ws) ||
            workspace.capacity_bytes() < req_ws) {
            return CodecStatus::WorkspaceTooSmall;
        }
        if (req_ws > 0u && (!workspace.data() || !is_aligned64_ptr(workspace.data()))) {
            return CodecStatus::UnalignedBuffer;
        }

        if (has_col_lch_mat_) [[likely]] {
#if defined(CHEETAH_INSTANTIATE_AVX512_GFNI)
            namespace r0_kns_lch = cheetah_core::r0_avx512_gfni;
#else
            namespace r0_kns_lch = cheetah_core::r0_gfni;
#endif
            auto run_v = [&](size_t off, size_t len) noexcept {
                constexpr size_t kSub = 512u;
                alignas(64) uint8_t tmp[8][kSub];
                uint8_t* tptrs[8];
                for (uint32_t r = 0u; r < M; ++r) tptrs[r] = tmp[r];
                const uint8_t* d_sub[32];
                for (size_t sub = 0u; sub < len; sub += kSub) {
                    if (mismatch.load(std::memory_order_relaxed) != 0u) return;
                    const size_t slen = std::min(kSub, len - sub);
                    const size_t cur = off + sub;
                    for (uint32_t j = 0u; j < K; ++j) d_sub[j] = static_cast<const uint8_t*>(data_shards[j]) + cur;
                    r0_kns_lch::gf256_encode_1pass_pretransposed(
                        tptrs, M, d_sub, K, lch_col_mat_,
                        0u, slen, lch_row0_ones_, lch_col0_ones_);
                    uint8_t acc_or = 0u;
                    for (uint32_t r = 0u; r < M; ++r) {
                        acc_or |= sec.xor_cmp_or_reduce(tmp[r], static_cast<const uint8_t*>(parity_shards[r]) + cur, slen);
                    }
                    if (acc_or != 0u) {
                        mismatch.store(1u, std::memory_order_relaxed);
                        return;
                    }
                }
            };
            const size_t num_stripes = shard_bytes / 64u;
            if (!pool || pool->num_threads() <= 1u || num_stripes <= 1u ||
                strategy == ParallelStrategy::SingleThread) [[likely]] {
                r1_invoke_1t_range(run_v, 0u, shard_bytes);
            } else {
                if (!r1_pool_dispatch_chunks(
                        pool, num_stripes, [&](const ThreadContext&, size_t sb, size_t se) noexcept {
                            if (sb < se) run_v(sb * 64u, (se - sb) * 64u);
                        })) {
                    out_match = false;
                    return CodecStatus::InternalError;
                }
                if (const size_t v_tail = shard_bytes & size_t{63u}; v_tail > 0u) {
                    r1_invoke_1t_range(run_v, num_stripes * 64u, v_tail);
                }
            }
            out_match = (mismatch.load(std::memory_order_acquire) == 0u);
            return CodecStatus::Ok;
        }

        const size_t tail = shard_bytes & size_t{63u};
        if (tail > 0u) {
            const size_t bulk = shard_bytes & ~size_t{63u};
            if (bulk > 0u) {
                bool bulk_ok = false;
                const CodecStatus bst = verify_fused_aligned_internal(
                    data_shards, parity_shards, bulk, workspace, bulk_ok, pool);
                if (bst != CodecStatus::Ok || !bulk_ok) {
                    out_match = false;
                    return bst;
                }
            }
            return verify_tail_64B(data_shards, parity_shards, bulk, tail, workspace, out_match);
        }
        return verify_fused_aligned_internal(data_shards, parity_shards, shard_bytes, workspace,
                                             out_match, pool);
    }

    CHEETAH_NOINLINE CodecStatus verify_tail_64B(const void* const* data_shards,
                                                 const void* const* parity_shards,
                                                 size_t bulk,
                                                 size_t tail,
                                                 CodecWorkspace& workspace,
                                                 bool& out_match) const {
        const auto& sec = CHEETAH_R1_SEC_KERNELS();
        const size_t sub_cap = metadata_scratch_bytes() + slab_bytes_for_tile(64u);
        uint8_t* pkt_base = workspace.data() + sub_cap;
        auto** ptr_tbl = reinterpret_cast<uint8_t**>(
            pkt_base + align64(static_cast<size_t>(N) * size_t{64u}));
        const auto** d_pkts = const_cast<const uint8_t**>(ptr_tbl);
        uint8_t** p_pkts = ptr_tbl + K;
        for (uint32_t j = 0u; j < K; ++j) {
            uint8_t* p = pkt_base + static_cast<size_t>(j) * 64u;
            std::memset(p, 0, 64u);
            std::memcpy(p, static_cast<const uint8_t*>(data_shards[j]) + bulk, tail);
            d_pkts[j] = p;
        }
        for (uint32_t r = 0u; r < M; ++r) {
            uint8_t* p = pkt_base + static_cast<size_t>(K + r) * 64u;
            std::memset(p, 0, 64u);
            p_pkts[r] = p;
        }
        R1SubWorkspaceView sub_view(workspace.data(), sub_cap);
        const CodecStatus tst = encode_aligned_internal(
            d_pkts, p_pkts, nullptr, 64u, sub_view.ws, nullptr, 0u, false, false);
        if (tst != CodecStatus::Ok) return tst;
        for (uint32_t r = 0u; r < M; ++r) {
            if (sec.xor_cmp_or_reduce(p_pkts[r], static_cast<const uint8_t*>(parity_shards[r]) + bulk, tail) != 0u) {
                out_match = false;
                return CodecStatus::Ok;
            }
        }
        out_match = true;
        return CodecStatus::Ok;
    }

    struct R1VerifySliceCtx {
        const uint8_t* const* data_shards;
        const uint8_t* const* parity_shards;
        std::atomic<uint32_t>* mismatch;
        size_t base;
        bool cold_verify;
        bool use_t16_dual_acc;
    };

    CHEETAH_NOINLINE void verify_cmp_row_r1(std::atomic<uint32_t>& mismatch,
                                            uint8_t* slab_row,
                                            const uint8_t* rec_shard,
                                            size_t abs_off,
                                            size_t len,
                                            uint8_t scale) const noexcept {
        const auto& sec = CHEETAH_R1_SEC_KERNELS();
        if (has_gl8_conj) {
            alignas(64) uint8_t gl8_tmp[64];
            for (size_t sub = 0u; sub < len; sub += sizeof(gl8_tmp)) {
                const size_t slen = std::min(sizeof(gl8_tmp), len - sub);
                gf256_scale_gl8_store_gfni(gl8_tmp, slab_row + sub, scale, gl8_inv, slen, false);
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
    }

    [[nodiscard]] CHEETAH_NOINLINE bool run_verify_highrate_tile_r1(const R1VerifySliceCtx& vc,
                                                      uint8_t* slab,
                                                      size_t off,
                                                      size_t len,
                                                      uint32_t lt,
                                                      uint32_t ts,
                                                      SpinBarrier* bar) const noexcept {
        const uint8_t* const* data_shards = vc.data_shards;
        const uint8_t* const* parity_shards = vc.parity_shards;
        const auto& sec = CHEETAH_R1_SEC_KERNELS();
        auto& mismatch = *vc.mismatch;
        const size_t base = vc.base;
        const bool cold_verify = vc.cold_verify;
        const bool use_t16_dual_acc = vc.use_t16_dual_acc;
        const uint32_t T = block;
        const uint32_t mapped_k = has_spillover ? bulk_k : K;
        auto cmp_row = [&](uint8_t* sr, const uint8_t* rs, size_t ao, size_t ln, uint8_t sc) noexcept {
            verify_cmp_row_r1(mismatch, sr, rs, ao, ln, sc);
        };
        {
                        if (ts == 1u && mismatch.load(std::memory_order_relaxed) != 0u) return true;
                        const size_t abs_off = base + off;
                        if (use_t16_dual_acc && ts == 1u) {
                            const size_t row_step =
                                ((len & size_t{1023u}) == 0u) ? (len + size_t{64u}) : len;
                            uint8_t* p_lo = slab;
                            uint8_t* p_hi = slab + size_t{8u} * row_step;
                            accum_t16_dual_acc_slab(p_lo, p_hi, row_step, data_shards, mapped_k,
                                                    abs_off, len, M, cold_verify);
                            const uint8_t tw7_0[7] = {
                                stage_tw[2][0], stage_tw[1][0], stage_tw[1][1],
                                stage_tw[0][0], stage_tw[0][1], stage_tw[0][2], stage_tw[0][3],
                            };
                            gf256_r8_fwd_gfni(p_lo, row_step, tw7_0, len);
                            const uint32_t lo_lim = std::min<uint32_t>(8u, M);
                            for (uint32_t r = 0u; r < lo_lim; ++r) {
                                if (sec.xor_cmp_or_reduce(p_lo + static_cast<size_t>(r) * row_step,
                                                          parity_shards[r] + abs_off, len) != 0u) {
                                    mismatch.store(1u, std::memory_order_relaxed);
                                    return true;
                                }
                            }
                            if (M > 8u) {
                                const uint8_t tw7_8[7] = {
                                    stage_tw[2][1], stage_tw[1][2], stage_tw[1][3],
                                    stage_tw[0][4], stage_tw[0][5], stage_tw[0][6], stage_tw[0][7],
                                };
                                gf256_r8_fwd_gfni(p_hi, row_step, tw7_8, len);
                                for (uint32_t r = 8u; r < M; ++r) {
                                    if (sec.xor_cmp_or_reduce(
                                            p_hi + static_cast<size_t>(r - 8u) * row_step,
                                            parity_shards[r] + abs_off, len) != 0u) {
                                        mismatch.store(1u, std::memory_order_relaxed);
                                        return true;
                                    }
                                }
                            }
                            return true;
                        }
                        uint8_t* acc = slab;
                        uint8_t* tmp = slab + static_cast<size_t>(T) * len;
                        bool acc_init = false;
                        uint32_t pos = 0u;
                        uint32_t shift = T;
                        while (pos < mapped_k) {
                            const uint32_t take = std::min(T, mapped_k - pos);
                            if (!has_gl8_conj) {
                                if (!acc_init) {
                                    if (!ifft_slab_from_ptrs(acc, data_shards + pos, abs_off, T, shift,
                                                        len, take, lt, ts, bar, cold_verify)) return false;
                                    acc_init = true;
                                } else {
                                    if (!ifft_slab_from_ptrs_xor_acc(acc, tmp, data_shards + pos,
                                                                abs_off, T, shift, len, take, lt,
                                                                ts, bar, cold_verify)) return false;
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
                                if (ts > 1u && !barrier_sync_r1(bar)) return false;
                                if (!ifft_slab(dst_blk, T, shift, len, take, lt, ts, bar)) return false;
                                if (acc_init) {
                                    for (uint32_t i = lt; i < T; i += ts) {
                                        xor_mem_avx2(acc + static_cast<size_t>(i) * len,
                                                     tmp + static_cast<size_t>(i) * len, len);
                                    }
                                    if (ts > 1u && !barrier_sync_r1(bar)) return false;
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
                            if (ts > 1u && !barrier_sync_r1(bar)) return false;
                        }
                        if (!has_spillover) {
                            if (!fft_slab(acc, T, 0u, len, M, lt, ts, bar)) return false;
                            for (uint32_t r = lt; r < M; r += ts) {
                                cmp_row(acc + static_cast<size_t>(r) * len, parity_shards[r],
                                        abs_off, len, 1u);
                            }
                            if (ts > 1u && !barrier_sync_r1(bar)) return false;
                            return true;
                        }
                        if (aligned_spill_u >= 2u) {
                            const uint32_t u = aligned_spill_u;
                            const uint32_t a = aligned_spill_a;
                            const uint32_t h = aligned_spill_h;
                            const uint32_t k = aligned_spill_k;
                            const uint32_t b = aligned_spill_b;

                            if (!fft_top_stages(acc, T, 0u, a, len, lt, ts, bar)) return false;

                            const uint32_t tail_slots = u - k;
                            for (uint32_t idx = lt; idx < tail_slots; idx += ts) {
                                uint8_t* dst_row = tmp + static_cast<size_t>(k + idx) * len;
                                if (idx < spill) {
                                    copy_mem_avx2(dst_row, data_shards[bulk_k + idx] + abs_off, len);
                                } else {
                                    std::memset(dst_row, 0, len);
                                }
                            }
                            if (ts > 1u && !barrier_sync_r1(bar)) return false;

                            if (k == 0u) {
                                if (!ifft_slab(tmp, u, h, len, u, lt, ts, bar)) return false;
                            } else {
                                const uint32_t num_m = u / k;
                                if (k > 1u) {
                                    if (ts <= 1u || !bar || (num_m - 1u) >= ts || k <= 4u) {
                                        for (uint32_t m = 1u + lt; m < num_m; m += ts) {
                                            ifft_serial_rec(tmp + static_cast<size_t>(m * k) * len,
                                                            b, h + m * k, len, k);
                                        }
                                        if (ts > 1u && !barrier_sync_r1(bar)) return false;
                                    } else {
                                        for (uint32_t m = 1u; m < num_m; ++m) {
                                            if (!ifft_slab(tmp + static_cast<size_t>(m * k) * len, k,
                                                      h + m * k, len, k, lt, ts, bar)) return false;
                                        }
                                    }
                                }
                                for (uint32_t r = lt; r < k; r += ts) {
                                    uint8_t* dst_r = tmp + static_cast<size_t>(r) * len;
                                    copy_mem_avx2(dst_r,
                                                  acc + static_cast<size_t>(T - k + r) * len, len);
                                    for (uint32_t m = 1u; m < num_m; ++m) {
                                        xor_mem_avx2(dst_r,
                                                     tmp + static_cast<size_t>(m * k + r) * len,
                                                     len);
                                    }
                                    copy_mem_avx2(tmp + static_cast<size_t>(u + r) * len, dst_r,
                                                  len);
                                }
                                if (ts > 1u && !barrier_sync_r1(bar)) return false;

                                if (k > 1u) {
                                    if (!fft_slab(tmp + static_cast<size_t>(u) * len, k, h, len, k, lt,
                                             ts, bar)) return false;
                                }
                                for (uint32_t r = lt; r < k; r += ts) {
                                    cmp_row(tmp + static_cast<size_t>(u + r) * len,
                                            parity_shards[h + r], abs_off, len, 1u);
                                }
                                if (!ifft_upper_stages(tmp, u, h, b, len, lt, ts, bar)) return false;
                            }

                            for (uint32_t r = lt; r < tail_slots; r += ts) {
                                uint8_t* patch_r = tmp + static_cast<size_t>(r) * len;
                                xor_mem_avx2(patch_r, acc + static_cast<size_t>(h + r) * len, len);
                                for (uint32_t o = 0u; o < h; o += u) {
                                    xor_mem_avx2(acc + static_cast<size_t>(o + r) * len, patch_r,
                                                 len);
                                }
                            }
                            if (ts > 1u && !barrier_sync_r1(bar)) return false;

                            const uint32_t num_cosets = h / u;
                            if (ts <= 1u || !bar || num_cosets >= ts) {
                                for (uint32_t c_idx = lt; c_idx < num_cosets; c_idx += ts) {
                                    const uint32_t o = c_idx * u;
                                    fft_serial_rec(acc + static_cast<size_t>(o) * len, a, o, len,
                                                   u);
                                    for (uint32_t r = 0u; r < u; ++r) {
                                        cmp_row(acc + static_cast<size_t>(o + r) * len,
                                                parity_shards[o + r], abs_off, len, 1u);
                                    }
                                }
                                if (ts > 1u && !barrier_sync_r1(bar)) return false;
                            } else {
                                for (uint32_t c_idx = 0u; c_idx < num_cosets; ++c_idx) {
                                    const uint32_t o = c_idx * u;
                                    if (!fft_slab(acc + static_cast<size_t>(o) * len, u, o, len, u, lt,
                                             ts, bar)) return false;
                                }
                                for (uint32_t r = lt; r < h; r += ts) {
                                    cmp_row(acc + static_cast<size_t>(r) * len, parity_shards[r],
                                            abs_off, len, 1u);
                                }
                                if (ts > 1u && !barrier_sync_r1(bar)) return false;
                            }
                            return true;
                        }
                        if (!fft_slab(acc, T, 0u, len, T, lt, ts, bar)) return false;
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
                        if (ts > 1u && !barrier_sync_r1(bar)) return false;
                        if (spill_mode == SpilloverMode::Cauchy) {
                            cauchy_spill_accum_rows(
                                acc, M, nullptr, len, lt, ts,
                                [&](uint32_t ri, uint8_t* row) {
                                    cmp_row(row, parity_shards[ri], abs_off, len, 1u);
                                });
                            if (ts > 1u && !barrier_sync_r1(bar)) return false;
                        } else {
                            for (uint32_t i = lt; i < M; i += ts) {
                                std::memset(tmp + static_cast<size_t>(i) * len, 0, len);
                            }
                            for (uint32_t j = lt; j < spill_d; j += ts) {
                                gf256_scale_mem_gfni(tmp + static_cast<size_t>(M + j) * len,
                                                     acc + static_cast<size_t>(M + j) * len,
                                                     spill_mini_lam_surv[j], len);
                            }
                            if (ts > 1u && !barrier_sync_r1(bar)) return false;
                            if (!ifft_slab(tmp, T, 0u, len, T, lt, ts, bar)) return false;
                            if (!formal_deriv_parallel_r1(tmp, T, len, all_unit_deriv,
                                                     deriv_scale.data(), lt, ts, bar)) return false;
                            if (!fft_slab(tmp, T, 0u, len, M, lt, ts, bar)) return false;
                            for (uint32_t i = lt; i < M; i += ts) {
                                uint8_t* row = acc + static_cast<size_t>(i) * len;
                                gf256_scale_xor_mem_gfni(row, tmp + static_cast<size_t>(i) * len,
                                                         spill_mini_inv_lam_d[i], len);
                                cmp_row(row, parity_shards[i], abs_off, len, 1u);
                            }
                            if (ts > 1u && !barrier_sync_r1(bar)) return false;
                        }
        }
            return true;
}

    [[nodiscard]] CHEETAH_NOINLINE bool run_verify_lowrate_tile_r1(const R1VerifySliceCtx& vc,
                                                     uint8_t* slab,
                                                     size_t off,
                                                     size_t len,
                                                     uint32_t lt,
                                                     uint32_t ts,
                                                     SpinBarrier* bar) const noexcept {
        const uint8_t* const* data_shards = vc.data_shards;
        const uint8_t* const* parity_shards = vc.parity_shards;
        const auto& sec = CHEETAH_R1_SEC_KERNELS();
        auto& mismatch = *vc.mismatch;
        const size_t base = vc.base;
        const uint32_t P = block;
        const uint32_t mapped_r = has_spillover ? bulk_r : M;
        auto cmp_row = [&](uint8_t* sr, const uint8_t* rs, size_t ao, size_t ln, uint8_t sc) noexcept {
            verify_cmp_row_r1(mismatch, sr, rs, ao, ln, sc);
        };
        {
                        if (ts == 1u && mismatch.load(std::memory_order_relaxed) != 0u) return true;
                        const size_t abs_off = base + off;
                        uint8_t* coeffs = slab;
                        uint8_t* ev = slab + static_cast<size_t>(P) * len;
                        if (!has_spillover) {
                            if (!has_gl8_conj) {
                                if (!ifft_slab_from_ptrs(coeffs, data_shards, abs_off, P, 0u, len, K,
                                                    lt, ts, bar)) return false;
                            } else {
                                for (uint32_t i = lt; i < P; i += ts) {
                                    if (i < K) {
                                        load_shard_slice(coeffs + static_cast<size_t>(i) * len,
                                                         data_shards[i], abs_off, len);
                                    } else {
                                        std::memset(coeffs + static_cast<size_t>(i) * len, 0, len);
                                    }
                                }
                                if (ts > 1u && !barrier_sync_r1(bar)) return false;
                                if (!ifft_slab(coeffs, P, 0u, len, K, lt, ts, bar)) return false;
                            }
                        } else {
                            for (uint32_t i = lt; i < K; i += ts) {
                                load_shard_slice(coeffs + static_cast<size_t>(i) * len,
                                                 data_shards[i], abs_off, len);
                            }
                            if (ts > 1u && !barrier_sync_r1(bar)) return false;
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
                                if (ts > 1u && !barrier_sync_r1(bar)) return false;
                            } else {
                                for (uint32_t i = lt; i < K; i += ts) {
                                    gf256_scale_mem_gfni(ev + static_cast<size_t>(i) * len,
                                                         coeffs + static_cast<size_t>(i) * len,
                                                         spill_mini_lam_surv[i], len);
                                }
                                if (ts > 1u && !barrier_sync_r1(bar)) return false;
                                if (!ifft_slab(ev, P, 0u, len, K, lt, ts, bar)) return false;
                                if (!formal_deriv_parallel_r1(ev, P, len, all_unit_deriv,
                                                         deriv_scale.data(), lt, ts, bar)) return false;
                                if (!fft_slab(ev, P, 0u, len, P, lt, ts, bar)) return false;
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
                                if (ts > 1u && !barrier_sync_r1(bar)) return false;
                            }
                            if (mapped_r == 0u) return true;
                            if (!ifft_slab(coeffs, P, 0u, len, P, lt, ts, bar)) return false;
                        }
                        uint32_t p_done = 0u;
                        uint32_t shift = P;
                        while (p_done < mapped_r) {
                            const uint32_t take = std::min(P, mapped_r - p_done);
                            const bool is_last = (p_done + take >= mapped_r);
                            uint8_t* ev_buf = is_last ? coeffs : ev;
                            if (is_last) {
                                if (!fft_slab(coeffs, P, shift, len, take, lt, ts, bar)) return false;
                            } else {
                                if (!fft_slab_from_src(ev, coeffs, P, shift, len, take, lt, ts, bar)) return false;
                            }
                            for (uint32_t i = lt; i < take; i += ts) {
                                cmp_row(ev_buf + static_cast<size_t>(i) * len,
                                        parity_shards[p_done + i], abs_off, len, 1u);
                            }
                            if (ts > 1u && !barrier_sync_r1(bar)) return false;
                            p_done += take;
                            shift += P;
                        }
        }
            return true;
}

    [[nodiscard]] CHEETAH_NOINLINE bool run_verify_midrate_tile_r1(const R1VerifySliceCtx& vc,
                                                     uint8_t* slab,
                                                     size_t off,
                                                     size_t len,
                                                     uint32_t lt,
                                                     uint32_t ts,
                                                     SpinBarrier* bar) const noexcept {
        const uint8_t* const* data_shards = vc.data_shards;
        const uint8_t* const* parity_shards = vc.parity_shards;
        auto& mismatch = *vc.mismatch;
        const size_t base = vc.base;
        auto cmp_row = [&](uint8_t* sr, const uint8_t* rs, size_t ao, size_t ln, uint8_t sc) noexcept {
            verify_cmp_row_r1(mismatch, sr, rs, ao, ln, sc);
        };
        {
                        if (ts == 1u && mismatch.load(std::memory_order_relaxed) != 0u) return true;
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
                        if (ts > 1u && !barrier_sync_r1(bar)) return false;
                        if (!ifft_slab(slab, n_par, 0u, len, K, lt, ts, bar)) return false;
                        if (!formal_deriv_parallel_r1(slab, n_par, len, all_unit_deriv,
                                                 deriv_scale.data(), lt, ts, bar)) return false;
                        if (!fft_slab(slab, n_par, 0u, len, N, lt, ts, bar)) return false;
                        for (uint32_t r = lt; r < M; r += ts) {
                            cmp_row(slab + static_cast<size_t>(K + r) * len, parity_shards[r],
                                    abs_off, len, mid_enc_inv_ld[r]);
                        }
                        if (ts > 1u && !barrier_sync_r1(bar)) return false;
        }
            return true;
}

    CHEETAH_NOINLINE CodecStatus verify_fused_aligned_internal(const void* const* raw_data_shards,
                                                               const void* const* raw_parity_shards,
                                                               size_t shard_bytes,
                                                               CodecWorkspace& workspace,
                                                               bool& out_match,
                                                               PinnedThreadPool* pool) const {
        out_match = false;
        CheckedWorkspaceLayout mlay(workspace.data(), metadata_scratch_bytes());
        const uint8_t** data_shards = mlay.alloc_array<const uint8_t*>(K);
        const uint8_t** parity_shards = mlay.alloc_array<const uint8_t*>(M);
        if (mlay.overflow || (K > 0u && !data_shards) || (M > 0u && !parity_shards)) {
            return CodecStatus::WorkspaceTooSmall;
        }
        for (uint32_t j = 0u; j < K; ++j) {
            data_shards[j] = static_cast<const uint8_t*>(raw_data_shards[j]);
        }
        for (uint32_t r = 0u; r < M; ++r) {
            parity_shards[r] = static_cast<const uint8_t*>(raw_parity_shards[r]);
        }
        std::atomic<uint32_t> mismatch{0u};
        const size_t v_tile_cap = compute_verify_tile_cap(
            static_cast<size_t>(M), size_t{64u}, static_cast<size_t>(block));
        const bool cold_verify = effective_nt_for(shard_bytes, pool);
        const bool use_t16_dual_acc =
            (block == 16u && !has_spillover && !has_gl8_conj && stage_tw[3][0] == 0u);

        for (size_t base = 0u; base < shard_bytes; ) {
            if (mismatch.load(std::memory_order_acquire) != 0u) break;
            const size_t cur_slice = std::min(v_tile_cap, shard_bytes - base);
            const R1VerifySliceCtx vc{
                data_shards, parity_shards, &mismatch, base, cold_verify, use_t16_dual_acc
            };
            CodecStatus st = CodecStatus::Ok;
            if (profile == Regime1Profile::HighRate) {
                st = dispatch_tiles(
                    cur_slice, workspace, pool,
                    [&vc, this](uint8_t* slab, size_t off, size_t len, uint32_t lt, uint32_t ts,
                                SpinBarrier* bar) noexcept -> bool {
                        if (!this->run_verify_highrate_tile_r1(vc, slab, off, len, lt, ts, bar)) return false;
                                            return true;
},
                    cold_verify ? 2u : 0u);
            } else if (profile == Regime1Profile::LowRate) {
                st = dispatch_tiles(
                    cur_slice, workspace, pool,
                    [&vc, this](uint8_t* slab, size_t off, size_t len, uint32_t lt, uint32_t ts,
                                SpinBarrier* bar) noexcept -> bool {
                        if (!this->run_verify_lowrate_tile_r1(vc, slab, off, len, lt, ts, bar)) return false;
                                            return true;
});
            } else {
                st = dispatch_tiles(
                    cur_slice, workspace, pool,
                    [&vc, this](uint8_t* slab, size_t off, size_t len, uint32_t lt, uint32_t ts,
                                SpinBarrier* bar) noexcept -> bool {
                        if (!this->run_verify_midrate_tile_r1(vc, slab, off, len, lt, ts, bar)) return false;
                                            return true;
});
            }
            if (st != CodecStatus::Ok) {
                out_match = false;
                return st;
            }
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
        const uint8_t* batch[32];
        if (N <= 33u) {
            uint32_t cnt = 0u;
            for (uint32_t i = 0u; i < N; ++i) {
                if (i != erased_idx) batch[cnt++] = shards[i];
            }
            if (cnt > 0u) {
                r1_raid5_xor_batch(dst, batch, cnt, off, len, true, eff_nt);
                if (eff_nt) sfence_x86();
            }
            return;
        }
        const size_t cb = chunk_bytes;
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
                r1_raid5_xor_batch(dst, batch, cnt, off + sub, slen, first,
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
        const bool eff_nt = effective_nt_for(shard_bytes, pool) &&
                            is_aligned64_ptr(shards[erased_idx]);
        if (!pool || pool->num_threads() <= 1u || num_stripes <= 1u ||
            strategy == ParallelStrategy::SingleThread) {
            decode_raid5_range(shards, erased_idx, 0, shard_bytes, eff_nt);
        } else {
            if (!pool->dispatch_shard_chunk_parallel(
                    num_stripes, [&](const ThreadContext& tctx, size_t sb, size_t se) noexcept {
                        if (sb < se) {
                            const size_t n_st = se - sb;
                            const bool ptrs_64k_al =
                                (N >= 4u) &&
                                (((reinterpret_cast<uintptr_t>(shards[0]) ^
                                   reinterpret_cast<uintptr_t>(shards[1])) & uintptr_t{0xFFC0u}) == 0u);
                            if (ptrs_64k_al && tctx.global_tid > 0u && n_st >= size_t{512u}) {
                                const size_t st_off =
                                    (static_cast<size_t>(tctx.global_tid) * size_t{320u}) % n_st;
                                const size_t sm = sb + st_off;
                                decode_raid5_range(shards, erased_idx, sm * 64u, (se - sm) * 64u, eff_nt);
                                if (sm > sb) {
                                    decode_raid5_range(shards, erased_idx, sb * 64u, (sm - sb) * 64u, eff_nt);
                                }
                            } else {
                                decode_raid5_range(shards, erased_idx, sb * 64u, n_st * 64u, eff_nt);
                            }
                        }
                    })) {
                return CodecStatus::InternalError;
            }
            if (const size_t tail = shard_bytes & size_t{63u}; tail > 0u) {
                decode_raid5_range(shards, erased_idx, num_stripes * 64u, tail, false);
            }
        }
        return CodecStatus::Ok;
    }

    // ========================================================================
    // Stage-3 #6A: Wider Zero-FWHT Barycentric Streaming (1 <= E_d <= 12)
    // ========================================================================

    inline bool should_use_direct_bary(uint32_t e_d, bool precomputed = false) const noexcept {
        if (has_gl8_conj) return false;
        const uint32_t eff_max_bary = (precomputed && K <= 64u) ? kMaxBaryE : 12u;
        if (M <= 1u || e_d == 0u || e_d > eff_max_bary) return false;
        const uint32_t num_blocks = std::max<uint32_t>(1u, n_par / block);
        const uint32_t log2_t = std::max<uint32_t>(1u, block_dim);
        return static_cast<uint64_t>(e_d) * static_cast<uint64_t>(K) * 2u <=
               static_cast<uint64_t>(num_blocks) * static_cast<uint64_t>(block) *
                   static_cast<uint64_t>(log2_t) * 3u;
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

    static inline void dispatch_bary_group_gf8_aligned(uint8_t* const* dsts,
                                                       uint32_t gn,
                                                       const uint8_t* const* srcs,
                                                       const uint8_t* coeffs,
                                                       uint32_t cnt,
                                                       size_t off,
                                                       size_t len,
                                                       bool first_batch,
                                                       bool nt_store) noexcept {
        const bool eff_nt = nt_store && all_ptrs_aligned64_at(dsts, gn, off);
        if (gn == 8u) {
            bary_accum_8_gf8_gfni(dsts, srcs, coeffs, cnt, off, len, first_batch, eff_nt);
        } else if (gn == 1u) {
            bary_accum_1_gf8_gfni(dsts[0], srcs, coeffs, cnt, off, len, first_batch, eff_nt);
        } else if (gn == 2u) {
            bary_accum_2_gf8_gfni(dsts[0], dsts[1], srcs, coeffs, cnt, off, len, first_batch,
                                  eff_nt);
        } else if (gn == 3u) {
            bary_accum_3_gf8_gfni(dsts[0], dsts[1], dsts[2], srcs, coeffs, cnt, off, len,
                                  first_batch, eff_nt);
        } else {
            bary_accum_4_gf8_gfni(dsts[0], dsts[1], dsts[2], dsts[3], srcs, coeffs, cnt, off, len,
                                  first_batch, eff_nt);
        }
    }

    static CHEETAH_NOINLINE_NOVEC void dispatch_bary_group_gf8_tail(uint8_t* const* dsts,
                                                                    uint32_t gn,
                                                                    const uint8_t* const* srcs,
                                                                    const uint8_t* coeffs,
                                                                    uint32_t cnt,
                                                                    size_t tail_off,
                                                                    size_t tail,
                                                                    bool first_batch) noexcept {
        if (gn == 0u) return;
        if (cnt == 0u) {
            if (first_batch) {
                for (uint32_t m = 0u; m < gn; ++m) std::memset(dsts[m] + tail_off, 0, tail);
            }
            return;
        }
        alignas(64) uint8_t dst_pkts[8][64]{};
        alignas(64) uint8_t src_pkts[16][64];
        uint8_t* dp[8];
        const uint8_t* sp[16];
        for (uint32_t m = 0u; m < gn; ++m) {
            dp[m] = dst_pkts[m];
            if (!first_batch) std::memcpy(dst_pkts[m], dsts[m] + tail_off, tail);
        }
        for (uint32_t u = 0u; u < cnt; ++u) {
            std::memcpy(src_pkts[u], srcs[u] + tail_off, tail);
            sp[u] = src_pkts[u];
        }
        dispatch_bary_group_gf8_aligned(dp, gn, sp, coeffs, cnt, 0u, 64u, first_batch, false);
        for (uint32_t m = 0u; m < gn; ++m) {
            std::memcpy(dsts[m] + tail_off, dst_pkts[m], tail);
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
        const size_t bulk = len & ~size_t{63u};
        if (bulk > 0u) [[likely]] {
            dispatch_bary_group_gf8_aligned(dsts, gn, srcs, coeffs, cnt, off, bulk, first_batch,
                                            nt_store);
        }
        if (const size_t tail = len & size_t{63u}; tail > 0u) [[unlikely]] {
            dispatch_bary_group_gf8_tail(dsts, gn, srcs, coeffs, cnt, off + bulk, tail,
                                         first_batch);
        }
    }

    struct Bary84Plan {
        uint32_t gn[4]{};
        uint32_t gstride[4]{};
        uint32_t goff[4]{};
        uint32_t cbyte_off[4]{};
        uint32_t num_grps = 0u;
        uint32_t total_stride = 0u;
    };

    static inline Bary84Plan make_bary84_plan(uint32_t ed) noexcept {
        Bary84Plan p{};
        uint32_t pos = 0u;
        while (pos < ed && p.num_grps < 4u) {
            const uint32_t rem = ed - pos;
            const uint32_t n = (rem >= 8u) ? 8u : ((rem >= 4u) ? 4u : rem);
            const uint32_t st = (n == 8u) ? 8u : 4u;
            p.gn[p.num_grps] = n;
            p.gstride[p.num_grps] = st;
            p.goff[p.num_grps] = pos;
            p.cbyte_off[p.num_grps] = p.total_stride;
            p.total_stride += st;
            pos += n;
            ++p.num_grps;
        }
        return p;
    }

    struct R1BaryOneshotWs {
        uint8_t* surv_log_D;
        uint16_t* surv_slots;
        uint8_t* log_N;
        uint32_t c_erased[kMaxBaryE];
        uint32_t c_psurv[kMaxBaryE];
        uint8_t* dsts[kMaxBaryE];
        const uint8_t* surv_ptrs_small[32];
        uint8_t coeffs_small[32u * kMaxBaryE];
        Bary84Plan bp;
        uint32_t s_pos;
        uint32_t sb_step;
        size_t eff_strip;
        bool hoisted_small;
        bool eff_nt;
    };

    CHEETAH_NOINLINE void run_direct_bary_oneshot_range_r1(uint8_t* const* shards,
                                                           const R1BaryOneshotWs& bws,
                                                           uint32_t e_d,
                                                           size_t off,
                                                           size_t len) const {
        if (bws.hoisted_small && bws.bp.num_grps > 1u) {
#if defined(CHEETAH_INSTANTIATE_AVX512_GFNI)
            namespace r0_kns_bary = cheetah_core::r0_avx512_gfni;
#else
            namespace r0_kns_bary = cheetah_core::r0_gfni;
#endif
            r0_kns_bary::gf256_matmul_dispatch_range(
                bws.dsts, e_d, bws.surv_ptrs_small, bws.s_pos, bws.coeffs_small,
                off, len, bws.eff_strip, /*row0_is_ones=*/false, /*col0_is_ones=*/false,
                bws.eff_nt);
            return;
        }
        if (bws.hoisted_small && bws.bp.num_grps == 1u && bws.s_pos <= bws.sb_step) [[likely]] {
            dispatch_bary_group_gf8(bws.dsts, bws.bp.gn[0], bws.surv_ptrs_small, bws.coeffs_small,
                                    bws.s_pos, off, len, true, bws.eff_nt);
            if (bws.eff_nt) sfence_x86();
            return;
        }
        const uint8_t* b_srcs[16];
        uint8_t b_grp[4][16u * 8u];
        const Bary84Plan& bp = bws.bp;
        for (size_t sub = 0u; sub < len; sub += bws.eff_strip) {
            const size_t slen = std::min(bws.eff_strip, len - sub);
            for (uint32_t sb = 0u; sb < bws.s_pos; sb += bws.sb_step) {
                const uint32_t bcnt = std::min<uint32_t>(bws.sb_step, bws.s_pos - sb);
                const bool first = (sb == 0u);
                const bool last = (sb + bcnt == bws.s_pos);
                const uint8_t* const* sp_use = nullptr;
                const uint8_t* g_use[4]{};
                if (bws.hoisted_small) {
                    sp_use = bws.surv_ptrs_small + sb;
                    for (uint32_t gi = 0u; gi < bp.num_grps; ++gi) {
                        g_use[gi] = bws.coeffs_small +
                                    static_cast<size_t>(bws.s_pos) * bp.cbyte_off[gi] +
                                    static_cast<size_t>(sb) * bp.gstride[gi];
                    }
                } else {
                    for (uint32_t u = 0u; u < bcnt; ++u) {
                        const uint32_t slot = bws.surv_slots[sb + u];
                        const uint32_t cs = coord_of_shard(slot);
                        b_srcs[u] = shards[slot];
                        for (uint32_t gi = 0u; gi < bp.num_grps; ++gi) {
                            compute_bary_group_coeffs(
                                cs, bws.surv_log_D[sb + u], bws.c_erased, bws.log_N,
                                bp.goff[gi], bp.goff[gi] + bp.gn[gi],
                                b_grp[gi] + static_cast<size_t>(u) * bp.gstride[gi]);
                        }
                    }
                    sp_use = b_srcs;
                    for (uint32_t gi = 0u; gi < bp.num_grps; ++gi) g_use[gi] = b_grp[gi];
                }
                for (uint32_t gi = 0u; gi < bp.num_grps; ++gi) {
                    dispatch_bary_group_gf8(bws.dsts + bp.goff[gi], bp.gn[gi], sp_use, g_use[gi],
                                            bcnt, off + sub, slen, first, last && bws.eff_nt);
                }
            }
        }
        if (bws.eff_nt) sfence_x86();
    }

    CHEETAH_NOINLINE R1BaryOneshotWs* setup_direct_bary_oneshot_r1(uint8_t* const* shards,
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
        cur += align64(static_cast<size_t>(kMaxBaryE) * sizeof(uint8_t));
        static_assert(sizeof(R1BaryOneshotWs) <= size_t{2048u}, "R1BaryOneshotWs fits in bary_meta");
        auto* bws = new (static_cast<void*>(cur)) R1BaryOneshotWs;
        bws->surv_log_D = surv_log_D;
        bws->surv_slots = surv_slots;
        bws->log_N = log_N;
        uint32_t* c_erased = bws->c_erased;
        uint32_t* c_psurv = bws->c_psurv;
        uint8_t** dsts = bws->dsts;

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

        const Bary84Plan bp = make_bary84_plan(e_d);
        bws->bp = bp;
        const uint8_t** surv_ptrs_small = bws->surv_ptrs_small;
        uint8_t* coeffs_small = bws->coeffs_small;
        const bool hoisted_small = (s_pos <= 32u);
        if (hoisted_small) {
            if (bp.num_grps > 1u) {
                for (uint32_t s = 0u; s < s_pos; ++s) {
                    const uint32_t slot = surv_slots[s];
                    const uint32_t cs = coord_of_shard(slot);
                    surv_ptrs_small[s] = shards[slot];
                    const uint32_t inv_ld = kModulus8 - surv_log_D[s];
                    for (uint32_t m = 0u; m < e_d; ++m) {
                        const uint32_t lg = static_cast<uint32_t>(log_N[m]) + inv_ld +
                                            (kModulus8 - subspace_log[c_erased[m] ^ cs]);
                        coeffs_small[static_cast<size_t>(m) * s_pos + s] =
                            kGF256Tables.exp_table[mod_255_u32(lg)];
                    }
                }
            } else {
                for (uint32_t s = 0u; s < s_pos; ++s) {
                    const uint32_t slot = surv_slots[s];
                    const uint32_t cs = coord_of_shard(slot);
                    surv_ptrs_small[s] = shards[slot];
                    for (uint32_t gi = 0u; gi < bp.num_grps; ++gi) {
                        compute_bary_group_coeffs(
                            cs, surv_log_D[s], c_erased, log_N,
                            bp.goff[gi], bp.goff[gi] + bp.gn[gi],
                            coeffs_small + static_cast<size_t>(s_pos) * bp.cbyte_off[gi] +
                                static_cast<size_t>(s) * bp.gstride[gi]);
                    }
                }
            }
        }

        const size_t strip_cap = (e_d <= 4u) ? size_t{4096u} : size_t{2048u};
        const size_t strip = std::min(shard_bytes, strip_cap) & ~size_t(63u);
        const bool is_mt_pool = (pool != nullptr && pool->num_threads() > 1u &&
                                 strategy != ParallelStrategy::SingleThread);
        const bool bary_nt =
            (nt_policy != 1u) &&
            (effective_nt_for(shard_bytes, pool) ||
             (!is_mt_pool && shard_bytes >= size_t{262144u} && N >= 12u));
        const bool eff_nt = (mode == DecodeMode::RecoverAllErased && erased_par_cnt > 0u)
                                ? false
                                : bary_nt;
        const bool bary_aliased =
            (!eff_nt && hoisted_small && s_pos > 8u && shard_bytes >= size_t{8192u}) &&
            ((((reinterpret_cast<uintptr_t>(surv_ptrs_small[0]) ^
                reinterpret_cast<uintptr_t>(surv_ptrs_small[1])) & uintptr_t{0xFFFFu}) == 0u) &&
             (((reinterpret_cast<uintptr_t>(surv_ptrs_small[1]) ^
                reinterpret_cast<uintptr_t>(surv_ptrs_small[2])) & uintptr_t{0xFFFFu}) == 0u));
        bws->s_pos = s_pos;
        bws->sb_step = (bary_aliased || s_pos > 16u) ? 8u : 16u;
        bws->eff_strip = std::max<size_t>(64u, strip);
        bws->hoisted_small = hoisted_small;
        bws->eff_nt = eff_nt;
        return bws;
    }

    CHEETAH_NOINLINE CodecStatus exec_direct_bary_oneshot(uint8_t* const* shards,
                                                          const uint8_t* erased_mask,
                                                          uint32_t e_d,
                                                          uint32_t erased_par_cnt,
                                                          size_t shard_bytes,
                                                          CodecWorkspace& workspace,
                                                          PinnedThreadPool* pool,
                                                          DecodeMode mode) const {
        const R1BaryOneshotWs* bws = setup_direct_bary_oneshot_r1(
            shards, erased_mask, e_d, erased_par_cnt, shard_bytes, workspace, pool, mode);
        const size_t num_stripes = shard_bytes / 64u;
        if (!pool || pool->num_threads() <= 1u || num_stripes <= 1u ||
            strategy == ParallelStrategy::SingleThread) {
            run_direct_bary_oneshot_range_r1(shards, *bws, e_d, 0u, shard_bytes);
        } else {
            if (!r1_pool_dispatch_chunks(
                    pool, num_stripes, [&](const ThreadContext&, size_t sb, size_t se) noexcept {
                        if (sb < se) {
                            run_direct_bary_oneshot_range_r1(shards, *bws, e_d, sb * 64u, (se - sb) * 64u);
                        }
                    })) {
                return CodecStatus::InternalError;
            }
            if (const size_t tail = shard_bytes & size_t{63u}; tail > 0u) {
                run_direct_bary_oneshot_range_r1(shards, *bws, e_d, num_stripes * 64u, tail);
            }
        }
        if (mode == DecodeMode::RecoverAllErased && erased_par_cnt > 0u) {
            return encode_internal(shards, shards + K, erased_mask + K, shard_bytes, workspace, pool);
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

    CHEETAH_NOINLINE CodecStatus exec_high_single_block(uint8_t* const* shards,
                                                        const uint8_t* erased_mask,
                                                        uint32_t erased_blk,
                                                        uint32_t erased_out_lim,
                                                        size_t shard_bytes,
                                                        CodecWorkspace& workspace,
                                                        PinnedThreadPool* pool) const {
        const size_t meta = metadata_scratch_bytes();
        if (workspace.capacity_bytes() < meta + slab_bytes_for_tile(64u)) {
            return CodecStatus::WorkspaceTooSmall;
        }
        if (workspace.data() == nullptr || !is_aligned64_ptr(workspace.data())) {
            return CodecStatus::UnalignedBuffer;
        }
        const uint32_t T = block;
        const uint32_t erased_pos = (erased_blk - 1u) * T;
        auto** dst_ptrs = reinterpret_cast<uint8_t**>(workspace.data());
        std::memset(dst_ptrs, 0, static_cast<size_t>(T) * sizeof(uint8_t*));
        if (!has_gl8_conj) {
            for (uint32_t i = 0u; i < erased_out_lim; ++i) {
                if (erased_mask[erased_pos + i] != 0u) {
                    dst_ptrs[i] = shards[erased_pos + i];
                }
            }
        }

        const bool eff_nt = effective_nt_for(shard_bytes, pool);
        return dispatch_tiles(
            shard_bytes, workspace, pool,
            [&](uint8_t* slab, size_t off, size_t len, uint32_t lt, uint32_t ts,
                SpinBarrier* bar) noexcept -> bool {
                if (!run_high_single_block_tile_r1(shards, erased_mask, dst_ptrs, erased_blk,
                                              erased_out_lim, eff_nt, slab, off, len, lt, ts, bar)) return false;
                            return true;
},
            eff_nt);
    }

    [[nodiscard]] CHEETAH_NOINLINE bool run_high_single_block_tile_r1(uint8_t* const* shards,
                                                        const uint8_t* erased_mask,
                                                        uint8_t* const* dst_ptrs,
                                                        uint32_t erased_blk,
                                                        uint32_t erased_out_lim,
                                                        bool eff_nt,
                                                        uint8_t* slab,
                                                        size_t off,
                                                        size_t len,
                                                        uint32_t lt,
                                                        uint32_t ts,
                                                        SpinBarrier* bar) const noexcept {
        const uint32_t T = block;
        const uint32_t num_blocks = n_par / T;
        const uint32_t erased_pos = (erased_blk - 1u) * T;
        const uint32_t erased_shift = erased_blk * T;
        {
                uint8_t* acc = slab;
                uint8_t* tmp = slab + static_cast<size_t>(T) * len;

                // Block 0 (all T parity shards) -> acc via IFFT_0.
                if (!has_gl8_conj) {
                    if (!ifft_slab_from_ptrs(acc, shards + K, off, T, 0u, len, T, lt, ts, bar)) return false;
                } else {
                    for (uint32_t i = lt; i < T; i += ts) {
                        load_shard_slice(acc + static_cast<size_t>(i) * len, shards[K + i], off,
                                         len);
                    }
                    if (ts > 1u && !barrier_sync_r1(bar)) return false;
                    if (!ifft_slab(acc, T, 0u, len, T, lt, ts, bar)) return false;
                }

                // Accumulate all surviving data blocks blk != erased_blk into acc.
                for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                    if (blk == erased_blk) continue;
                    const uint32_t pos = (blk - 1u) * T;
                    if (pos >= K) break;
                    const uint32_t take = std::min(T, K - pos);
                    const uint32_t shift = blk * T;
                    if (!has_gl8_conj) {
                        if (take == T) {
                            if (!ifft_slab_from_ptrs_xor_acc(acc, tmp, shards + pos, off, T, shift, len,
                                                        take, lt, ts, bar)) return false;
                        } else {
                            const uint8_t* blk_in_ptrs[128] = {};
                            for (uint32_t i = 0u; i < take; ++i) blk_in_ptrs[i] = shards[pos + i];
                            if (!ifft_slab_from_ptrs_xor_acc(acc, tmp, blk_in_ptrs, off, T, shift, len,
                                                        take, lt, ts, bar)) return false;
                        }
                    } else {
                        for (uint32_t i = lt; i < take; i += ts) {
                            load_shard_slice(tmp + static_cast<size_t>(i) * len, shards[pos + i],
                                             off, len);
                        }
                        if (ts > 1u && !barrier_sync_r1(bar)) return false;
                        if (!ifft_slab(tmp, T, shift, len, take, lt, ts, bar)) return false;
                        for (uint32_t i = lt; i < T; i += ts) {
                            xor_mem_avx2(acc + static_cast<size_t>(i) * len,
                                         tmp + static_cast<size_t>(i) * len, len);
                        }
                        if (ts > 1u && !barrier_sync_r1(bar)) return false;
                    }
                }

                // Output-pruned forward FFT on erased_blk directly into erased data shards.
                if (!has_gl8_conj) {
                    if (!fft_slab_to_ptrs(dst_ptrs, off, acc, T, erased_shift, len, erased_out_lim,
                                     eff_nt, lt, ts, bar)) return false;
                } else {
                    if (!fft_slab(acc, T, erased_shift, len, erased_out_lim, lt, ts, bar)) return false;
                    for (uint32_t i = lt; i < erased_out_lim; i += ts) {
                        if (erased_mask[erased_pos + i] != 0u) {
                            store_shard_slice(shards[erased_pos + i],
                                              acc + static_cast<size_t>(i) * len, off, len, eff_nt);
                        }
                    }
                    if (ts > 1u && !barrier_sync_r1(bar)) return false;
                }
        }
            return true;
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

    CHEETAH_NOINLINE CodecStatus exec_low_clean_block(uint8_t* const* shards,
                                                      const uint8_t* erased_mask,
                                                      uint32_t clean_blk,
                                                      size_t shard_bytes,
                                                      CodecWorkspace& workspace,
                                                      PinnedThreadPool* pool,
                                                      DecodeMode mode) const {
        const size_t meta = metadata_scratch_bytes();
        if (workspace.capacity_bytes() < meta + slab_bytes_for_tile(64u)) {
            return CodecStatus::WorkspaceTooSmall;
        }
        if (workspace.data() == nullptr || !is_aligned64_ptr(workspace.data())) {
            return CodecStatus::UnalignedBuffer;
        }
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

        auto** b0_dst_ptrs = reinterpret_cast<uint8_t**>(workspace.data());
        std::memset(b0_dst_ptrs, 0, static_cast<size_t>(P) * sizeof(uint8_t*));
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
        }

        const bool eff_nt = effective_nt_for(shard_bytes, pool);
        return dispatch_tiles(
            shard_bytes, workspace, pool,
            [&](uint8_t* slab, size_t off, size_t len, uint32_t lt, uint32_t ts,
                SpinBarrier* bar) noexcept -> bool {
                if (!run_low_clean_block_tile_r1(shards, erased_mask, b0_dst_ptrs, clean_blk,
                                            b0_out_lim, last_dirty_blk, rec_all, eff_nt,
                                            slab, off, len, lt, ts, bar)) return false;
                            return true;
},
            eff_nt);
    }

    [[nodiscard]] CHEETAH_NOINLINE bool run_low_clean_block_tile_r1(uint8_t* const* shards,
                                                      const uint8_t* erased_mask,
                                                      uint8_t* const* b0_dst_ptrs,
                                                      uint32_t clean_blk,
                                                      uint32_t b0_out_lim,
                                                      uint32_t last_dirty_blk,
                                                      bool rec_all,
                                                      bool eff_nt,
                                                      uint8_t* slab,
                                                      size_t off,
                                                      size_t len,
                                                      uint32_t lt,
                                                      uint32_t ts,
                                                      SpinBarrier* bar) const noexcept {
        const uint32_t P = block;
        const uint32_t mapped_bulk = has_spillover ? bulk_r : M;
        const uint32_t clean_shift = clean_blk * P;
        const uint32_t clean_p_off = (clean_blk - 1u) * P;
        {
                uint8_t* coeffs = slab;
                uint8_t* ev = slab + static_cast<size_t>(P) * len;

                if (!has_gl8_conj) {
                    if (!ifft_slab_from_ptrs(coeffs, shards + K + clean_p_off, off, P, clean_shift, len,
                                        P, lt, ts, bar)) return false;
                } else {
                    for (uint32_t i = lt; i < P; i += ts) {
                        load_shard_slice(coeffs + static_cast<size_t>(i) * len,
                                         shards[K + clean_p_off + i], off, len);
                    }
                    if (ts > 1u && !barrier_sync_r1(bar)) return false;
                    if (!ifft_slab(coeffs, P, clean_shift, len, P, lt, ts, bar)) return false;
                }

                if (b0_out_lim > 0u) {
                    const bool is_last = (last_dirty_blk == 0u);
                    if (!has_gl8_conj) {
                        if (is_last) {
                            if (!fft_slab_to_ptrs(b0_dst_ptrs, off, coeffs, P, 0u, len, b0_out_lim,
                                             eff_nt, lt, ts, bar)) return false;
                        } else {
                            if (!fft_slab_from_src_to_ptrs(b0_dst_ptrs, off, ev, coeffs, P, 0u, len,
                                                      b0_out_lim, eff_nt, lt, ts, bar)) return false;
                        }
                    } else {
                        uint8_t* buf = is_last ? coeffs : ev;
                        if (is_last) {
                            if (!fft_slab(coeffs, P, 0u, len, b0_out_lim, lt, ts, bar)) return false;
                        } else {
                            if (!fft_slab_from_src(ev, coeffs, P, 0u, len, b0_out_lim, lt, ts, bar)) return false;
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
                        if (ts > 1u && !barrier_sync_r1(bar)) return false;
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
                            uint8_t* blk_par_dst[128] = {};
                            for (uint32_t i = 0u; i < blk_out; ++i) {
                                if (erased_mask[K + p_off + i] != 0u) {
                                    blk_par_dst[i] = shards[K + p_off + i];
                                }
                            }
                            if (is_last) {
                                if (!fft_slab_to_ptrs(blk_par_dst, off, coeffs, P, blk * P, len,
                                                 blk_out, eff_nt, lt, ts, bar)) return false;
                            } else {
                                if (!fft_slab_from_src_to_ptrs(blk_par_dst, off, ev, coeffs, P,
                                                          blk * P, len, blk_out, eff_nt, lt,
                                                          ts, bar)) return false;
                            }
                        } else {
                            uint8_t* buf = is_last ? coeffs : ev;
                            if (is_last) {
                                if (!fft_slab(coeffs, P, blk * P, len, blk_out, lt, ts, bar)) return false;
                            } else {
                                if (!fft_slab_from_src(ev, coeffs, P, blk * P, len, blk_out, lt, ts,
                                                  bar)) return false;
                            }
                            for (uint32_t i = lt; i < blk_out; i += ts) {
                                if (erased_mask[K + p_off + i] != 0u) {
                                    store_shard_slice(shards[K + p_off + i],
                                                      buf + static_cast<size_t>(i) * len, off, len,
                                                      eff_nt);
                                }
                            }
                            if (ts > 1u && !barrier_sync_r1(bar)) return false;
                        }
                    }
                }
        }
            return true;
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

        const size_t tail = shard_bytes & size_t{63u};
        const size_t min_ws =
            (tail == 0u || (total_erased == 1u && has_zero_punctured()) ||
             (should_use_direct_bary(erased_data_cnt) &&
              (mode == DecodeMode::RecoverDataOnly || erased_par_cnt == 0u)))
                ? (metadata_scratch_bytes() + slab_bytes_for_tile(64u))
                : min_tail_workspace_bytes();
        if (min_ws == kWorkspaceOverflow || workspace.capacity_bytes() < min_ws) {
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

        // CH-ALG-R4-01: Outlined Erasure-Adaptive Quotient Decoding (keeps 64+16 hot decode loop untouched!).
        if (M >= 32u && K >= 96u && erased_data_cnt <= 4u) [[unlikely]] {
            CodecStatus qst = CodecStatus::Ok;
            if (try_exec_quotient_oneshot(shards, erased_mask, erased_data_cnt, erased_par_cnt,
                                          shard_bytes, workspace, pool, mode, qst)) {
                return qst;
            }
        }

        // Stage-3 #6A: Wider Zero-FWHT Barycentric Streaming (1 <= E_d <= 12, all 4 profiles!).
        if (should_use_direct_bary(erased_data_cnt)) {
            return exec_direct_bary_oneshot(shards, erased_mask, erased_data_cnt, erased_par_cnt,
                                            shard_bytes, workspace, pool, mode);
        }

        if (tail > 0u) {
            const size_t bulk = shard_bytes & ~size_t{63u};
            if (bulk > 0u) {
                const CodecStatus bst =
                    decode_lch_aligned_internal(shards, erased_mask, erased_par_cnt, bulk,
                                                workspace, pool, mode);
                if (bst != CodecStatus::Ok) return bst;
            }
            return decode_tail_64B(shards, erased_mask, erased_par_cnt, bulk, tail, workspace, mode);
        }
        return decode_lch_aligned_internal(shards, erased_mask, erased_par_cnt, shard_bytes,
                                           workspace, pool, mode);
    }

    CHEETAH_NOINLINE CodecStatus decode_tail_64B(uint8_t* const* shards,
                                                 const uint8_t* erased_mask,
                                                 uint32_t erased_par_cnt,
                                                 size_t bulk,
                                                 size_t tail,
                                                 CodecWorkspace& workspace,
                                                 DecodeMode mode) const {
        const size_t sub_cap = metadata_scratch_bytes() + slab_bytes_for_tile(64u);
        uint8_t* pkt_base = workspace.data() + sub_cap;
        auto** pkt_shards = reinterpret_cast<uint8_t**>(
            pkt_base + align64(static_cast<size_t>(N) * size_t{64u}));
        for (uint32_t i = 0u; i < N; ++i) {
            const bool is_erased = (erased_mask[i] != 0u);
            const bool need = !is_erased || (mode == DecodeMode::RecoverAllErased) || (i < K);
            if (!need) {
                pkt_shards[i] = nullptr;
            } else {
                uint8_t* p = pkt_base + static_cast<size_t>(i) * 64u;
                std::memset(p, 0, 64u);
                if (!is_erased) std::memcpy(p, shards[i] + bulk, tail);
                pkt_shards[i] = p;
            }
        }
        R1SubWorkspaceView sub_view(workspace.data(), sub_cap);
        const CodecStatus tst = decode_lch_aligned_internal(
            pkt_shards, erased_mask, erased_par_cnt, 64u, sub_view.ws, nullptr, mode);
        if (tst != CodecStatus::Ok) return tst;
        for (uint32_t i = 0u; i < N; ++i) {
            if (erased_mask[i] != 0u && (mode == DecodeMode::RecoverAllErased || i < K)) {
                std::memcpy(shards[i] + bulk, pkt_shards[i], tail);
            }
        }
        return CodecStatus::Ok;
    }

    CHEETAH_NOINLINE CodecStatus decode_lch_aligned_internal(uint8_t* const* shards,
                                            const uint8_t* erased_mask,
                                            uint32_t erased_par_cnt,
                                            size_t shard_bytes,
                                            CodecWorkspace& workspace,
                                            PinnedThreadPool* pool,
                                            DecodeMode mode) const {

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

    // Regenerate 1..4 scattered outside erased parities via single-stream barycentric pass
    // (HighRate, !has_spillover, !has_gl8_conj, after all K data shards are intact!).
    CHEETAH_NOINLINE CodecStatus regen_highrate_outside_parities_bary(uint8_t* const* shards,
                                                     const uint32_t* out_par_idx,
                                                     uint32_t ep_out,
                                                     size_t shard_bytes,
                                                     PinnedThreadPool* pool) const {
        if (ep_out == 0u || shard_bytes == 0u) return CodecStatus::Ok;
        const uint32_t T = block;
        uint8_t* dsts[4] = {};
        for (uint32_t m = 0u; m < ep_out; ++m) dsts[m] = shards[K + out_par_idx[m]];

        const size_t strip_cap = size_t{4096u};
        const size_t eff_strip = std::max<size_t>(64u, std::min(shard_bytes, strip_cap) & ~size_t(63u));
        const bool eff_nt = effective_nt_for(shard_bytes, pool);
        auto run_range = [&](size_t off, size_t len) noexcept {
            uint8_t coeffs[256u * 4u];
            for (uint32_t j = 0u; j < K; ++j) {
                const uint32_t cj = T + j;
                const uint32_t inv_wd = kModulus8 - bary_w_logs[cj];
                for (uint32_t m = 0u; m < ep_out; ++m) {
                    const uint32_t rm = out_par_idx[m];
                    const uint32_t lg = static_cast<uint32_t>(bary_w_logs[rm]) + inv_wd +
                                        (kModulus8 - subspace_log[rm ^ cj]);
                    coeffs[j * 4u + m] = kGF256Tables.exp_table[mod_255_u32(lg)];
                }
            }
            const uint8_t* bsrcs[8];
            for (size_t sub = 0u; sub < len; sub += eff_strip) {
                const size_t slen = std::min(eff_strip, len - sub);
                for (uint32_t jb = 0u; jb < K; jb += 8u) {
                    const uint32_t bcnt = std::min<uint32_t>(8u, K - jb);
                    for (uint32_t bi = 0u; bi < bcnt; ++bi) bsrcs[bi] = shards[jb + bi];
                    const bool first = (jb == 0u);
                    const bool last = (jb + bcnt == K);
                    dispatch_bary_group_gf8(dsts, ep_out, bsrcs, coeffs + jb * 4u, bcnt, off + sub,
                                            slen, first, last && eff_nt);
                }
            }
            if (eff_nt) sfence_x86();
        };

        const size_t num_stripes = shard_bytes / 64u;
        if (!pool || pool->num_threads() <= 1u || num_stripes <= 1u ||
            strategy == ParallelStrategy::SingleThread) {
            r1_invoke_1t_range(run_range, 0u, shard_bytes);
        } else {
            if (!r1_pool_dispatch_chunks(
                    pool, num_stripes, [&](const ThreadContext&, size_t sb, size_t se) noexcept {
                        if (sb < se) run_range(sb * 64u, (se - sb) * 64u);
                    })) {
                return CodecStatus::InternalError;
            }
            if (const size_t tail = shard_bytes & size_t{63u}; tail > 0u) {
                r1_invoke_1t_range(run_range, num_stripes * 64u, tail);
            }
        }
        return CodecStatus::Ok;
    }

#if defined(CHEETAH_INSTANTIATE_AVX512_GFNI)
    void populate_t16_alg5_plan(R1T16Alg5Plan& plan,
                                uint8_t* const* shards,
                                const uint8_t* erased_parent,
                                const HighBlockMeta* blocks,
                                uint32_t num_blocks,
                                uint32_t last_erased_blk,
                                const uint8_t* blk0_lam,
                                const uint16_t* step4_slot,
                                const uint8_t* step4_scales,
                                const uint32_t* step4_leaf_mask) const noexcept {
        auto fill_leaf_tw7 = [&](uint8_t* out, uint32_t g_shift) noexcept {
            out[0] = stage_tw[2][g_shift >> 3];
            out[1] = stage_tw[1][g_shift >> 2];
            out[2] = stage_tw[1][(g_shift + 4u) >> 2];
            out[3] = stage_tw[0][g_shift >> 1];
            out[4] = stage_tw[0][(g_shift + 2u) >> 1];
            out[5] = stage_tw[0][(g_shift + 4u) >> 1];
            out[6] = stage_tw[0][(g_shift + 6u) >> 1];
        };

        uint32_t ns1 = 0u;
        for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
            const auto& bm = blocks[blk];
            if (bm.surv_in_lim == 0u) continue;
            const uint8_t tw_b = stage_tw[3][bm.off >> 4];
            for (uint32_t g = 0u; g < 2u; ++g) {
                const uint32_t g_off = g << 3;
                if (bm.surv_in_lim <= g_off) continue;
                const uint32_t g_shift = bm.off + g_off;
                bool any = false;
                auto& sh = plan.s1[ns1];
                for (uint32_t k = 0u; k < 8u; ++k) {
                    const uint32_t local = g_off + k;
                    const uint32_t coord = bm.off + local;
                    const uint8_t* p = (local < bm.surv_in_lim && erased_parent[coord] == 0u)
                                           ? shards[coord - 16u]
                                           : nullptr;
                    if (p != nullptr) {
                        sh.lanes[k] = R1SrcLane{p, ~size_t(0)};
                        any = true;
                    } else {
                        sh.lanes[k] = R1SrcLane{kR1ZeroVec128, size_t(0)};
                    }
                }
                if (!any) continue;
                fill_leaf_tw7(sh.tw7, g_shift);
                sh.w_lo = (g == 0u) ? static_cast<uint8_t>(tw_b ^ 1u) : tw_b;
                ++ns1;
            }
        }
        plan.num_s1 = ns1;

        for (uint32_t k = 0u; k < 16u; ++k) {
            const uint8_t* p = (erased_parent[k] == 0u && k < M) ? shards[K + k] : nullptr;
            plan.par_lanes[k] = (p != nullptr) ? R1SrcLane{p, ~size_t(0)}
                                               : R1SrcLane{kR1ZeroVec128, size_t(0)};
        }
        std::memcpy(plan.blk0_lam, blk0_lam, size_t{16u});
        fill_leaf_tw7(plan.b0_tw7[0], 0u);
        fill_leaf_tw7(plan.b0_tw7[1], 8u);

        uint32_t ns4 = 0u;
        for (uint32_t blk = 1u; blk <= last_erased_blk; ++blk) {
            const auto& bm = blocks[blk];
            if (bm.erased_out_lim == 0u) continue;
            const uint32_t lmask = step4_leaf_mask[blk];
            const uint8_t tw0 = stage_tw[3][bm.off >> 4];
            for (uint32_t g = 0u; g < 2u; ++g) {
                if (((lmask >> g) & 1u) == 0u) continue;
                const uint32_t g_off = g << 3;
                const uint32_t g_shift = bm.off + g_off;
                auto& s4 = plan.s4[ns4];
                uint8_t dm = 0u;
                for (uint32_t k = 0u; k < 8u; ++k) {
                    const uint16_t sl = step4_slot[g_shift + k];
                    uint8_t* dp = (sl != 0xFFFFu) ? shards[sl] : nullptr;
                    s4.dsts[k] = dp;
                    s4.scales[k] = step4_scales[g_shift + k];
                    if (dp != nullptr) dm |= static_cast<uint8_t>(1u << k);
                }
                if (dm == 0u) continue;
                fill_leaf_tw7(s4.tw7, g_shift);
                s4.tw_top = (g == 0u) ? tw0 : static_cast<uint8_t>(tw0 ^ 1u);
                s4.dst_mask = dm;
                ++ns4;
            }
        }
        plan.num_s4 = ns4;
    }

    CHEETAH_NOINLINE CodecStatus exec_high_alg5_t16_singlepass_1t(
        uint8_t* const* shards,
        const uint8_t* erased_parent,
        const HighBlockMeta* blocks,
        uint32_t num_blocks,
        uint32_t last_erased_blk,
        const uint8_t* blk0_lam,
        const uint16_t* step4_slot,
        const uint8_t* step4_scales,
        const uint32_t* step4_leaf_mask,
        size_t shard_bytes) const noexcept {
        R1T16Alg5Plan plan;
        populate_t16_alg5_plan(plan, shards, erased_parent, blocks, num_blocks, last_erased_blk,
                               blk0_lam, step4_slot, step4_scales, step4_leaf_mask);
        if (plan.num_s4 > 0u) {
            gf256_t16_alg5_decode_gfni(&plan, 0u, shard_bytes, false);
        }
        return CodecStatus::Ok;
    }

    CHEETAH_NOINLINE CodecStatus exec_high_alg5_t16_singlepass(
        uint8_t* const* shards,
        const uint8_t* erased_parent,
        const HighBlockMeta* blocks,
        uint32_t num_blocks,
        uint32_t last_erased_blk,
        const uint8_t* blk0_lam,
        const uint16_t* step4_slot,
        const uint8_t* step4_scales,
        const uint32_t* step4_leaf_mask,
        size_t shard_bytes,
        CodecWorkspace& workspace,
        PinnedThreadPool* pool) const noexcept {
        const size_t num_stripes = shard_bytes >> 6;
        uint32_t active_nt = 1u;
        if (pool && pool->num_threads() > 1u && strategy != ParallelStrategy::SingleThread &&
            num_stripes > 1u) {
            const uint32_t nt = pool->num_threads();
            const uint32_t pool_ccds = pool->num_active_ccds();
            const uint32_t slot0_team = pool->ccd0_team_size();
            uint32_t eff_nt = nt;
            if (pool_ccds > 1u && fits_single_ccd_l3(N, shard_bytes) &&
                slot0_team >= 4u && slot0_team * 2u >= std::min<uint32_t>(nt, 8u) &&
                slot0_team < nt && pool->caller_on_slot0_ccd()) {
                eff_nt = slot0_team;
            }
            active_nt = static_cast<uint32_t>(std::min<size_t>(eff_nt, num_stripes));
        }
        if (active_nt <= 1u) {
            return exec_high_alg5_t16_singlepass_1t(
                shards, erased_parent, blocks, num_blocks, last_erased_blk, blk0_lam, step4_slot,
                step4_scales, step4_leaf_mask, shard_bytes);
        }
        const size_t meta = metadata_scratch_bytes();
        const size_t avail = workspace.capacity_bytes() - meta;
        if (avail < sizeof(R1T16Alg5Plan)) {
            return CodecStatus::UnsupportedConfig;
        }
        auto* plan = reinterpret_cast<R1T16Alg5Plan*>(workspace.data() + meta);
        populate_t16_alg5_plan(*plan, shards, erased_parent, blocks, num_blocks, last_erased_blk,
                               blk0_lam, step4_slot, step4_scales, step4_leaf_mask);
        if (plan->num_s4 == 0u) return CodecStatus::Ok;
        const size_t base_s = num_stripes / active_nt;
        const size_t rem_s = num_stripes % active_nt;
        if (!r1_pool_dispatch_subset(pool, active_nt, [&](uint32_t rank, uint32_t, const ThreadContext&) noexcept {
                const size_t rsz = static_cast<size_t>(rank);
                const size_t sb = rsz * base_s + std::min<size_t>(rsz, rem_s);
                const size_t cnt = base_s + (rsz < rem_s ? 1u : 0u);
                if (cnt > 0u) {
                    gf256_t16_alg5_decode_gfni(plan, sb << 6, cnt << 6, false);
                }
            })) {
            return CodecStatus::InternalError;
        }
        return CodecStatus::Ok;
    }

    void populate_t64_alg5_plan(R1T64Alg5Plan& plan,
                                uint8_t* const* shards,
                                const uint8_t* erased_parent,
                                const HighBlockMeta* blocks,
                                uint32_t num_blocks,
                                uint32_t last_erased_blk,
                                const uint8_t* blk0_lam,
                                const uint16_t* step4_slot,
                                const uint8_t* step4_scales,
                                const uint32_t* step4_leaf_mask) const noexcept {
        auto fill_top_tw7 = [&](uint8_t* out, uint32_t boff) noexcept {
            out[0] = stage_tw[5][boff >> 6];
            out[1] = stage_tw[4][boff >> 5];
            out[2] = stage_tw[4][(boff + 32u) >> 5];
            out[3] = stage_tw[3][boff >> 4];
            out[4] = stage_tw[3][(boff + 16u) >> 4];
            out[5] = stage_tw[3][(boff + 32u) >> 4];
            out[6] = stage_tw[3][(boff + 48u) >> 4];
        };
        auto fill_blk_leaf_tw7 = [&](uint8_t* out56, uint32_t boff) noexcept {
            for (uint32_t g = 0u; g < 8u; ++g) {
                const uint32_t gs = boff + (g << 3);
                uint8_t* lt7 = out56 + g * 7u;
                lt7[0] = stage_tw[2][gs >> 3];
                lt7[1] = stage_tw[1][gs >> 2];
                lt7[2] = stage_tw[1][(gs + 4u) >> 2];
                lt7[3] = stage_tw[0][gs >> 1];
                lt7[4] = stage_tw[0][(gs + 2u) >> 1];
                lt7[5] = stage_tw[0][(gs + 4u) >> 1];
                lt7[6] = stage_tw[0][(gs + 6u) >> 1];
            }
        };

        uint32_t ns1 = 0u;
        for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
            const auto& bm = blocks[blk];
            if (bm.surv_in_lim == 0u) continue;
            auto& sb = plan.s1[ns1];
            uint8_t any_mask = 0u;
            for (uint32_t g = 0u; g < 8u; ++g) {
                bool g_any = false;
                for (uint32_t k = 0u; k < 8u; ++k) {
                    const uint32_t idx = g * 8u + k;
                    const uint32_t coord = bm.off + idx;
                    const uint8_t* p = (idx < bm.surv_in_lim && erased_parent[coord] == 0u)
                                           ? shards[coord - 64u]
                                           : nullptr;
                    if (p != nullptr) {
                        sb.lanes[idx] = R1SrcLane{p, ~size_t(0)};
                        g_any = true;
                    } else {
                        sb.lanes[idx] = R1SrcLane{kR1ZeroVec128, size_t(0)};
                    }
                }
                if (g_any) any_mask |= static_cast<uint8_t>(1u << g);
            }
            if (any_mask == 0u) continue;
            sb.g_any_mask = any_mask;
            fill_top_tw7(sb.top_tw7, bm.off);
            fill_blk_leaf_tw7(sb.leaf_tw7, bm.off);
            ++ns1;
        }
        plan.num_s1 = ns1;

        for (uint32_t k = 0u; k < 64u; ++k) {
            const uint8_t* p = (erased_parent[k] == 0u && k < M) ? shards[K + k] : nullptr;
            plan.par_lanes[k] = (p != nullptr) ? R1SrcLane{p, ~size_t(0)}
                                               : R1SrcLane{kR1ZeroVec128, size_t(0)};
        }
        std::memcpy(plan.blk0_lam, blk0_lam, size_t{64u});
        fill_top_tw7(plan.b0_top_tw7, 0u);
        fill_blk_leaf_tw7(plan.b0_leaf_tw7, 0u);

        uint32_t ns4 = 0u;
        for (uint32_t blk = 1u; blk <= last_erased_blk; ++blk) {
            const auto& bm = blocks[blk];
            if (bm.erased_out_lim == 0u) continue;
            const uint32_t lmask = step4_leaf_mask[blk];
            if (lmask == 0u) continue;
            auto& s4 = plan.s4[ns4];
            for (uint32_t idx = 0u; idx < 64u; ++idx) {
                const uint16_t sl = step4_slot[bm.off + idx];
                s4.dsts[idx] = (sl != 0xFFFFu) ? shards[sl] : nullptr;
            }
            std::memcpy(s4.scales, step4_scales + bm.off, size_t{64u});
            s4.leaf_active_mask = static_cast<uint8_t>(lmask);
            for (uint32_t g = 0u; g < 8u; ++g) {
                uint8_t dm = 0u;
                if ((lmask >> g) & 1u) {
                    for (uint32_t k = 0u; k < 8u; ++k) {
                        if (s4.dsts[g * 8u + k] != nullptr) dm |= static_cast<uint8_t>(1u << k);
                    }
                }
                s4.gmask[g] = dm;
            }
            fill_top_tw7(s4.top_tw7, bm.off);
            fill_blk_leaf_tw7(s4.leaf_tw7, bm.off);
            ++ns4;
        }
        plan.num_s4 = ns4;
    }

    CHEETAH_NOINLINE CodecStatus exec_high_alg5_t64_singlepass_1t(
        uint8_t* const* shards,
        const uint8_t* erased_parent,
        const HighBlockMeta* blocks,
        uint32_t num_blocks,
        uint32_t last_erased_blk,
        const uint8_t* blk0_lam,
        const uint16_t* step4_slot,
        const uint8_t* step4_scales,
        const uint32_t* step4_leaf_mask,
        size_t shard_bytes,
        uint8_t* slab_base,
        size_t avail) const noexcept {
        auto max_tile_for = [](size_t budget) noexcept -> size_t {
            if (budget < size_t{17664u}) return size_t{64u};
            return ((budget - size_t{1280u}) / size_t{128u}) & ~size_t{127u};
        };
        R1T64Alg5Plan plan;
        populate_t64_alg5_plan(plan, shards, erased_parent, blocks, num_blocks, last_erased_blk,
                               blk0_lam, step4_slot, step4_scales, step4_leaf_mask);
        if (plan.num_s4 > 0u) {
            const size_t want_t = std::min<size_t>(size_t{256u}, shard_bytes & ~size_t{127u});
            const size_t tile_b = (shard_bytes < 128u) ? size_t{64u}
                                                       : std::min<size_t>(want_t, max_tile_for(avail));
            gf256_t64_alg5_decode_gfni(&plan, slab_base, tile_b, 0u, shard_bytes);
        }
        return CodecStatus::Ok;
    }

    CHEETAH_NOINLINE CodecStatus exec_high_alg5_t64_singlepass(
        uint8_t* const* shards,
        const uint8_t* erased_parent,
        const HighBlockMeta* blocks,
        uint32_t num_blocks,
        uint32_t last_erased_blk,
        const uint8_t* blk0_lam,
        const uint16_t* step4_slot,
        const uint8_t* step4_scales,
        const uint32_t* step4_leaf_mask,
        size_t shard_bytes,
        CodecWorkspace& workspace,
        PinnedThreadPool* pool) const noexcept {
        const size_t meta = metadata_scratch_bytes();
        uint8_t* slab_base = workspace.data() + meta;
        const size_t avail = workspace.capacity_bytes() - meta;
        auto ws_need_for = [](size_t t) noexcept -> size_t {
            return (t < 128u) ? size_t{8192u} : (size_t{128u} * t + size_t{1280u});
        };
        auto max_tile_for = [](size_t budget) noexcept -> size_t {
            if (budget < size_t{17664u}) return size_t{64u};
            return ((budget - size_t{1280u}) / size_t{128u}) & ~size_t{127u};
        };

        if (!pool || pool->num_threads() <= 1u || strategy == ParallelStrategy::SingleThread) {
            return exec_high_alg5_t64_singlepass_1t(
                shards, erased_parent, blocks, num_blocks, last_erased_blk, blk0_lam, step4_slot,
                step4_scales, step4_leaf_mask, shard_bytes, slab_base, avail);
        }
        const size_t plan_bytes = align64(sizeof(R1T64Alg5Plan));
        const uint32_t nt = pool->num_threads();
        const uint32_t pool_ccds = pool->num_active_ccds();
        const uint32_t slot0_team = pool->ccd0_team_size();
        uint32_t eff_nt = nt;
        if (pool_ccds > 1u && fits_single_ccd_l3(N, shard_bytes) &&
            slot0_team >= 4u && slot0_team * 2u >= std::min<uint32_t>(nt, 8u) &&
            slot0_team < nt && pool->caller_on_slot0_ccd()) {
            eff_nt = slot0_team;
        }
        const bool use_u128 = ((shard_bytes & size_t{127u}) == 0u) && ((shard_bytes >> 7) >= eff_nt);
        const uint32_t shift_u = use_u128 ? 7u : 6u;
        const size_t num_units = shard_bytes >> shift_u;
        const size_t min_per_t = (shard_bytes < 128u) ? size_t{8192u} : size_t{17664u};
        const size_t rem_avail = (avail > plan_bytes) ? (avail - plan_bytes) : 0u;
        const size_t max_ws_nt = std::max<size_t>(size_t{1u}, rem_avail / min_per_t);
        const uint32_t active_nt =
            static_cast<uint32_t>(std::min<size_t>({static_cast<size_t>(eff_nt), num_units, max_ws_nt}));
        if (active_nt <= 1u || rem_avail < 2u * min_per_t) {
            return exec_high_alg5_t64_singlepass_1t(
                shards, erased_parent, blocks, num_blocks, last_erased_blk, blk0_lam, step4_slot,
                step4_scales, step4_leaf_mask, shard_bytes, slab_base, avail);
        }
        auto* plan = reinterpret_cast<R1T64Alg5Plan*>(slab_base);
        populate_t64_alg5_plan(*plan, shards, erased_parent, blocks, num_blocks, last_erased_blk,
                               blk0_lam, step4_slot, step4_scales, step4_leaf_mask);
        if (plan->num_s4 == 0u) return CodecStatus::Ok;
        uint8_t* worker_base = slab_base + plan_bytes;
        const size_t per_t_budget = rem_avail / active_nt;
        const size_t base_u = num_units / active_nt;
        const size_t rem_u = num_units % active_nt;
        const size_t max_cnt_bytes = (base_u + (rem_u > 0u ? 1u : 0u)) << shift_u;
        const size_t tile_b =
            (max_cnt_bytes < 128u)
                ? size_t{64u}
                : std::min<size_t>({size_t{256u}, max_cnt_bytes & ~size_t{127u},
                                    max_tile_for(per_t_budget)});
        const size_t per_t_stride = (ws_need_for(tile_b) + size_t{63u}) & ~size_t{63u};
        struct T64DispCtx {
            const R1T64Alg5Plan* plan;
            uint8_t* worker_base;
            size_t per_t_stride;
            size_t tile_b;
            size_t base_u;
            size_t rem_u;
            uint32_t shift_u;
        };
        const T64DispCtx dc{plan, worker_base, per_t_stride, tile_b, base_u, rem_u, shift_u};
        if (!r1_pool_dispatch_subset(pool, active_nt, [&dc](uint32_t rank, uint32_t, const ThreadContext&) noexcept {
                const size_t rsz = static_cast<size_t>(rank);
                const size_t sb = rsz * dc.base_u + std::min<size_t>(rsz, dc.rem_u);
                const size_t cnt = dc.base_u + (rsz < dc.rem_u ? 1u : 0u);
                if (cnt > 0u) {
                    gf256_t64_alg5_decode_gfni(dc.plan, dc.worker_base + rsz * dc.per_t_stride, dc.tile_b,
                                               sb << dc.shift_u, cnt << dc.shift_u);
                }
            })) {
            return CodecStatus::InternalError;
        }
        return CodecStatus::Ok;
    }
#endif

    struct R1HighAlg5Params {
        const uint8_t* erased_parent;
        const uint8_t* blk0_lam;
        const HighBlockMeta* blocks;
        const ErasedItem* erased_items;
        const ErasedItem* blk0_inside;
        const ErasedItem* blk0_outside;
        const uint32_t* out_par_idx;
        uint32_t q;
        uint32_t q_dim;
        uint32_t v;
        uint32_t q_active_lim;
        uint32_t last_erased_blk;
        uint32_t blk0_inside_cnt;
        uint32_t blk0_inside_out_lim;
        uint32_t blk0_outside_cnt;
        uint32_t blk0_outside_out_lim;
        uint32_t ep_out_bary;
        bool can_crop_bulk;
    };

    struct R1HighAlg5TileCtx {
        uint8_t* const* shards;
        const R1HighAlg5Params* p;
        const uint8_t* step4_ws;
        bool can_r8_leaf_fuse;
        bool can_fuse_s23;
        bool skip_t16_ifft;
        bool eff_nt;
    };

    CHEETAH_NOINLINE void init_high_alg5_step4_ws_r1(uint8_t* step4_ws,
                                                     const HighBlockMeta* blocks,
                                                     const ErasedItem* erased_items,
                                                     uint32_t last_erased_blk,
                                                     bool can_r8_leaf_fuse) const noexcept {
        if (!can_r8_leaf_fuse || last_erased_blk == 0u) return;
        const uint32_t T = block;
        auto* step4_slot = reinterpret_cast<uint16_t*>(step4_ws);
        uint8_t* step4_scales = step4_ws + size_t{512u};
        auto* step4_leaf_mask = reinterpret_cast<uint32_t*>(step4_ws + size_t{768u});
        for (uint32_t blk = 1u; blk <= last_erased_blk; ++blk) {
            const auto& bm = blocks[blk];
            if (bm.erased_out_lim == 0u) {
                step4_leaf_mask[blk] = 0u;
                continue;
            }
            std::memset(step4_slot + bm.off, 0xFF, static_cast<size_t>(T) * sizeof(uint16_t));
            std::memset(step4_scales + bm.off, 0, static_cast<size_t>(T));
            const ErasedItem* items = erased_items + bm.item_begin;
            uint32_t lmask = 0u;
            for (uint32_t idx = 0u; idx < bm.item_count; ++idx) {
                const uint32_t local = items[idx].index;
                step4_slot[bm.off + local] = items[idx].slot;
                step4_scales[bm.off + local] = items[idx].scale;
                lmask |= (uint32_t{1u} << (local >> 3));
            }
            step4_leaf_mask[blk] = lmask;
        }
    }

    // Unified ALGO-02 + ALGO-03 HighRate Alg-5 Executor (shared by one-shot & prepared repair!).
    CHEETAH_NOINLINE CodecStatus exec_high_alg5_params(uint8_t* const* shards,
                                                       const R1HighAlg5Params& prm,
                                                       size_t shard_bytes,
                                                       CodecWorkspace& workspace,
                                                       PinnedThreadPool* pool) const {
        const uint8_t* erased_parent = prm.erased_parent;
        const uint8_t* blk0_lam = prm.blk0_lam;
        (void)erased_parent;
        (void)blk0_lam;
        const uint32_t q = prm.q;
        const bool can_crop_bulk = prm.can_crop_bulk;
        const HighBlockMeta* blocks = prm.blocks;
        const ErasedItem* erased_items = prm.erased_items;
        const uint32_t last_erased_blk = prm.last_erased_blk;
        const uint32_t blk0_inside_cnt = prm.blk0_inside_cnt;
        const uint32_t blk0_outside_cnt = prm.blk0_outside_cnt;
        const uint32_t v = prm.v;
        const uint32_t* out_par_idx = prm.out_par_idx;
        const uint32_t ep_out_bary = prm.ep_out_bary;
        const uint32_t T = block;
        const uint32_t num_blocks = n_par / T;
        bool any_bulk_surv = false;
        if (!has_gl8_conj) {
            for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                if (blocks[blk].surv_in_lim > 0u) {
                    any_bulk_surv = true;
                    break;
                }
            }
        }

        const bool can_r8_leaf_fuse =
            !has_gl8_conj && (q == T) && (T >= 8u) &&
            (stage_radices[2] == StageRadix::Radix8);
        const bool can_fuse_s23 =
            can_r8_leaf_fuse && !has_spillover && !can_crop_bulk &&
            (blk0_inside_cnt == 0u) && (blk0_outside_cnt == 0u) &&
            (v == 0u) && any_bulk_surv;
        const bool skip_t16_ifft = can_fuse_s23 && (T == 16u) && (stage_tw[3][0] == 0u);

        const size_t meta_total = metadata_scratch_bytes();
        if (workspace.capacity_bytes() < meta_total + slab_bytes_for_tile(64u)) {
            return CodecStatus::WorkspaceTooSmall;
        }
        if (workspace.data() == nullptr || !is_aligned64_ptr(workspace.data())) {
            return CodecStatus::UnalignedBuffer;
        }
        uint8_t* step4_ws = workspace.data() + (meta_total - size_t{960u});
        init_high_alg5_step4_ws_r1(step4_ws, blocks, erased_items, last_erased_blk, can_r8_leaf_fuse);
        [[maybe_unused]] auto* step4_slot = reinterpret_cast<uint16_t*>(step4_ws);
        [[maybe_unused]] uint8_t* step4_scales = step4_ws + size_t{512u};
        [[maybe_unused]] auto* step4_leaf_mask = reinterpret_cast<uint32_t*>(step4_ws + size_t{768u});

        const bool eff_nt = (ep_out_bary > 0u) ? false : effective_nt_for(shard_bytes, pool);
#if defined(CHEETAH_INSTANTIATE_AVX512_GFNI)
        if (skip_t16_ifft && !eff_nt && (last_erased_blk > 0u) && (num_blocks <= 16u) &&
            ((shard_bytes & size_t{63u}) == 0u)) {
            const CodecStatus st16 = exec_high_alg5_t16_singlepass(
                shards, erased_parent, blocks, num_blocks, last_erased_blk, blk0_lam,
                step4_slot, step4_scales, step4_leaf_mask, shard_bytes, workspace, pool);
            if (st16 != CodecStatus::UnsupportedConfig) {
                if (st16 != CodecStatus::Ok) return st16;
                if (ep_out_bary > 0u) {
                    return regen_highrate_outside_parities_bary(shards, out_par_idx, ep_out_bary,
                                                                shard_bytes, pool);
                }
                return CodecStatus::Ok;
            }
        }
        const size_t t64_avail = workspace.capacity_bytes() - metadata_scratch_bytes();
        const size_t t64_min_ws = (shard_bytes < 128u) ? size_t{8192u} : size_t{17664u};
        if (can_fuse_s23 && (T == 64u) && (stage_radices[5] == StageRadix::Radix8) &&
            !eff_nt && (last_erased_blk > 0u) && (num_blocks <= 4u) &&
            ((shard_bytes & size_t{63u}) == 0u) && (t64_avail >= t64_min_ws)) {
            const CodecStatus st64 = exec_high_alg5_t64_singlepass(
                shards, erased_parent, blocks, num_blocks, last_erased_blk, blk0_lam,
                step4_slot, step4_scales, step4_leaf_mask, shard_bytes, workspace, pool);
            if (st64 != CodecStatus::Ok) return st64;
            if (ep_out_bary > 0u) {
                return regen_highrate_outside_parities_bary(shards, out_par_idx, ep_out_bary,
                                                            shard_bytes, pool);
            }
            return CodecStatus::Ok;
        }
#endif
        const R1HighAlg5TileCtx tc{
            shards, &prm, step4_ws,
            can_r8_leaf_fuse, can_fuse_s23, skip_t16_ifft, eff_nt
        };
        const CodecStatus st = dispatch_tiles(
            shard_bytes, workspace, pool,
            [&tc, this](uint8_t* slab, size_t off, size_t len, uint32_t lt, uint32_t ts,
                        SpinBarrier* bar) noexcept -> bool {
                if (!this->run_high_alg5_tile_body_r1(tc, slab, off, len, lt, ts, bar)) return false;
                            return true;
},
            eff_nt);
        if (st != CodecStatus::Ok) return st;

        if (ep_out_bary > 0u) {
            return regen_highrate_outside_parities_bary(shards, out_par_idx, ep_out_bary,
                                                        shard_bytes, pool);
        }
        return CodecStatus::Ok;
    }

    [[nodiscard]] CHEETAH_NOINLINE bool run_high_alg5_tile_body_r1(const R1HighAlg5TileCtx& tc,
                                                     uint8_t* slab,
                                                     size_t off,
                                                     size_t len,
                                                     uint32_t lt,
                                                     uint32_t ts,
                                                     SpinBarrier* bar) const noexcept {
        const uint32_t T = block;
        const uint32_t num_blocks = n_par / T;
        const uint32_t mapped_k = has_spillover ? bulk_k : K;
        uint8_t* const* shards = tc.shards;
        const uint8_t* erased_parent = tc.p->erased_parent;
        const uint8_t* blk0_lam = tc.p->blk0_lam;
        const uint32_t q = tc.p->q;
        const uint32_t q_dim = tc.p->q_dim;
        const uint32_t v = tc.p->v;
        const bool can_crop_bulk = tc.p->can_crop_bulk;
        const uint32_t q_active_lim = tc.p->q_active_lim;
        const HighBlockMeta* blocks = tc.p->blocks;
        const ErasedItem* erased_items = tc.p->erased_items;
        const uint32_t last_erased_blk = tc.p->last_erased_blk;
        const ErasedItem* blk0_inside = tc.p->blk0_inside;
        const uint32_t blk0_inside_cnt = tc.p->blk0_inside_cnt;
        const uint32_t blk0_inside_out_lim = tc.p->blk0_inside_out_lim;
        const ErasedItem* blk0_outside = tc.p->blk0_outside;
        const uint32_t blk0_outside_cnt = tc.p->blk0_outside_cnt;
        const uint32_t blk0_outside_out_lim = tc.p->blk0_outside_out_lim;
        const auto* step4_slot = reinterpret_cast<const uint16_t*>(tc.step4_ws);
        const uint8_t* step4_scales = tc.step4_ws + size_t{512u};
        const auto* step4_leaf_mask = reinterpret_cast<const uint32_t*>(tc.step4_ws + size_t{768u});
        const bool can_r8_leaf_fuse = tc.can_r8_leaf_fuse;
        const bool can_fuse_s23 = tc.can_fuse_s23;
        const bool skip_t16_ifft = tc.skip_t16_ifft;
        const bool eff_nt = tc.eff_nt;
        {
                uint8_t* h_later = slab;
                uint8_t* tmp = slab + static_cast<size_t>(T) * len;

                // Fused Step 1 + Step 2 + Step 3 fastpath (0 extra WS, zero R8 slab spill!):
                //   - For T == 16 Cantor (stage_tw[3][0] == 0, ts == 1): dual-acc R8 Step 1 skips
                //     tmp AND Stage-3 IFFT/FFT completely, then fuses FFT_8 + XOR*Lambda + IFFT_8!
                //   - For general T >= 8 (e.g. 192+64): fuses leaf FFT_8 + XOR*Lambda + IFFT_8!
                bool acc_init = false;
                const bool eff_skip_t16_ifft = skip_t16_ifft && (ts == 1u) && (mapped_k <= 128u);
                if (can_fuse_s23) {
                    acc_init = true;
                    const uint8_t* blk_ptrs[128];
                    auto fill_blk_ptrs = [&](const HighBlockMeta& bm) noexcept {
                        for (uint32_t i = 0u; i < bm.surv_in_lim; ++i) {
                            const uint32_t coord = bm.off + i;
                            blk_ptrs[i] = (erased_parent[coord] == 0u) ? shards[coord - T] : nullptr;
                        }
                        if (bm.surv_in_lim < T) {
                            std::memset(blk_ptrs + bm.surv_in_lim, 0,
                                        static_cast<size_t>(T - bm.surv_in_lim) * sizeof(const uint8_t*));
                        }
                    };
                    if (eff_skip_t16_ifft) {
                        for (uint32_t j = 0u; j < mapped_k; ++j) {
                            const uint32_t coord = 16u + j;
                            blk_ptrs[j] = (erased_parent[coord] == 0u) ? shards[j] : nullptr;
                        }
                        accum_t16_dual_acc_slab(h_later, h_later + size_t{8u} * len, len,
                                                blk_ptrs, mapped_k, off, len, 16u, false);
                    } else {
                        bool s1_init = false;
                        for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                            const auto& bm = blocks[blk];
                            if (bm.surv_in_lim == 0u) continue;
                            fill_blk_ptrs(bm);
                            if (!s1_init) {
                                if (!ifft_slab_from_ptrs(h_later, blk_ptrs, off, T, bm.off,
                                                    len, bm.surv_in_lim, lt, ts, bar)) return false;
                                s1_init = true;
                            } else {
                                if (!ifft_slab_from_ptrs_xor_acc(h_later, tmp, blk_ptrs,
                                                            off, T, bm.off, len, bm.surv_in_lim,
                                                            lt, ts, bar)) return false;
                            }
                        }
                        if (T > 8u) {
                            if (!fft_top_stages(h_later, T, 0u, 3u, len, lt, ts, bar)) return false;
                        }
                    }
                    const uint32_t ng = T >> 3;
                    for (uint32_t g = lt; g < ng; g += ts) {
                        const uint32_t g_off = g << 3;
                        const uint8_t* par8[8];
                        for (uint32_t k = 0u; k < 8u; ++k) {
                            const uint32_t j = g_off + k;
                            par8[k] = (erased_parent[j] == 0u && j < M) ? shards[K + j] : nullptr;
                        }
                        const uint8_t tw7[7] = {
                            stage_tw[2][g_off >> 3],
                            stage_tw[1][g_off >> 2],
                            stage_tw[1][(g_off + 4u) >> 2],
                            stage_tw[0][g_off >> 1],
                            stage_tw[0][(g_off + 2u) >> 1],
                            stage_tw[0][(g_off + 4u) >> 1],
                            stage_tw[0][(g_off + 6u) >> 1],
                        };
                        gf256_r8_fwd_xor_scale_inv_gfni(
                            h_later + static_cast<size_t>(g_off) * len, len,
                            par8, off, blk0_lam + g_off, tw7, len);
                    }
                    if (ts > 1u && !barrier_sync_r1(bar)) return false;
                    if (T > 8u && !eff_skip_t16_ifft) {
                        if (!ifft_upper_stages(h_later, T, 0u, 3u, len, lt, ts, bar)) return false;
                    }
                } else {
                // Step 1: Accumulate bulk blocks (cropped I(T, q) with shift (blk*T)^v when ALGO-02!).
                const uint8_t* blk_ptrs[128];
                for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                    const auto& bm = blocks[blk];
                    if (bm.surv_in_lim == 0u) continue;
                    if (can_crop_bulk || !has_gl8_conj) {
                        for (uint32_t i = 0u; i < bm.surv_in_lim; ++i) {
                            const uint32_t coord = bm.off + i;
                            blk_ptrs[i] = (erased_parent[coord] == 0u) ? shards[coord - T] : nullptr;
                        }
                        if (bm.surv_in_lim < T) {
                            std::memset(blk_ptrs + bm.surv_in_lim, 0,
                                        static_cast<size_t>(T - bm.surv_in_lim) * sizeof(const uint8_t*));
                        }
                    }
                    if (can_crop_bulk) {
                        if (!ifft_cropped_slab_from_ptrs(h_later, tmp, blk_ptrs, off,
                                                    q_dim, bm.off ^ v, len, bm.surv_in_lim,
                                                    acc_init, lt, ts, bar)) return false;
                        acc_init = true;
                    } else if (!has_gl8_conj) {
                        if (!acc_init) {
                            if (!ifft_slab_from_ptrs(h_later, blk_ptrs, off, T, bm.off, len,
                                                bm.surv_in_lim, lt, ts, bar)) return false;
                            acc_init = true;
                        } else {
                            if (!ifft_slab_from_ptrs_xor_acc(h_later, tmp, blk_ptrs, off, T,
                                                        bm.off, len, bm.surv_in_lim, lt, ts, bar)) return false;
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
                        if (ts > 1u && !barrier_sync_r1(bar)) return false;
                        if (!ifft_slab(dst_blk, T, bm.off, len, bm.surv_in_lim, lt, ts, bar)) return false;
                        if (acc_init) {
                            for (uint32_t i = lt; i < T; i += ts) {
                                xor_mem_avx2(h_later + static_cast<size_t>(i) * len,
                                             tmp + static_cast<size_t>(i) * len, len);
                            }
                            if (ts > 1u && !barrier_sync_r1(bar)) return false;
                        } else {
                            acc_init = true;
                        }
                    }
                }

                // Step 2: Evaluate H_0 on Block-0 subcoset [v, v+q) (or full [0, T)), pre-seed targets,
                // and form z_eval[0..q-1] = (H_0(omega_{v+j}) ^ f_0(omega_{v+j})) * Lambda(omega_{v+j}).
                if (acc_init) {
                    if (can_crop_bulk) {
                        const uint32_t b0_rel_lim =
                            (blk0_inside_out_lim > v) ? (blk0_inside_out_lim - v) : 0u;
                        const uint32_t h_fft_lim_q = std::max(q_active_lim, b0_rel_lim);
                        // Carbon #1887 P0 fix: cropped IFFT used shift (blk*T)^v -> final FFT_q uses shift 0!
                        if (!fft_slab(h_later, q, 0u, len, h_fft_lim_q, lt, ts, bar)) return false;
                        if (blk0_inside_cnt > 0u) {
                            for (uint32_t idx = lt; idx < blk0_inside_cnt; idx += ts) {
                                const uint32_t rel = blk0_inside[idx].index - v;
                                const uint32_t slot = blk0_inside[idx].slot;
                                copy_mem_avx2(shards[slot] + off,
                                              h_later + static_cast<size_t>(rel) * len, len);
                            }
                            if (ts > 1u && !barrier_sync_r1(bar)) return false;
                        }
                        for (uint32_t j = lt; j < q_active_lim; j += ts) {
                            const uint32_t coord = v + j;
                            uint8_t* row = h_later + static_cast<size_t>(j) * len;
                            if (erased_parent[coord] == 0u) {
                                gf256_xor_scale_inplace_gfni(row, shards[K + coord] + off,
                                                             blk0_lam[j], len);
                            } else {
                                std::memset(row, 0, len);
                            }
                        }
                        if (ts > 1u && !barrier_sync_r1(bar)) return false;
                    } else {
                        const uint32_t h_fft_lim = std::max(
                            v + q_active_lim,
                            std::max(blk0_inside_out_lim, blk0_outside_out_lim));
                        if (!fft_slab(h_later, T, 0u, len, h_fft_lim, lt, ts, bar)) return false;
                        if (blk0_inside_cnt > 0u) {
                            for (uint32_t idx = lt; idx < blk0_inside_cnt; idx += ts) {
                                const uint32_t coord = blk0_inside[idx].index;
                                const uint32_t slot = blk0_inside[idx].slot;
                                const uint8_t* src_row = h_later + static_cast<size_t>(coord) * len;
                                if (!has_gl8_conj) {
                                    copy_mem_avx2(shards[slot] + off, src_row, len);
                                } else {
                                    gf256_scale_gl8_store_gfni(shards[slot] + off, src_row, 1u,
                                                               gl8_inv, len, false);
                                }
                            }
                        }
                        if (blk0_outside_cnt > 0u) {
                            for (uint32_t idx = lt; idx < blk0_outside_cnt; idx += ts) {
                                const uint32_t coord = blk0_outside[idx].index;
                                const uint32_t slot = blk0_outside[idx].slot;
                                const uint8_t* src_row = h_later + static_cast<size_t>(coord) * len;
                                copy_mem_avx2(shards[slot] + off, src_row, len);
                            }
                        }
                        if ((blk0_inside_cnt > 0u || blk0_outside_cnt > 0u) && ts > 1u) {
                            if (!barrier_sync_r1(bar)) return false;
                        }
                        // Note: v is aligned to q, so [0, q) and [v, v+q) are identical (v==0) or
                        // strictly disjoint (v>=q) -> zero inter-thread write aliasing!
                        for (uint32_t j = lt; j < q_active_lim; j += ts) {
                            const uint32_t coord = v + j;
                            uint8_t* dst_row = h_later + static_cast<size_t>(j) * len;
                            const uint8_t* src_row = h_later + static_cast<size_t>(coord) * len;
                            if (erased_parent[coord] == 0u) {
                                if (coord < M) {
                                    if (!has_gl8_conj) {
                                        if (v > 0u) copy_mem_avx2(dst_row, src_row, len);
                                        gf256_xor_scale_inplace_gfni(dst_row, shards[K + coord] + off,
                                                                     blk0_lam[j], len);
                                    } else {
                                        uint8_t* p_tmp = tmp + static_cast<size_t>(coord) * len;
                                        load_shard_slice(p_tmp, shards[K + coord], off, len);
                                        gf256_xor_scale_inplace_gfni(dst_row, p_tmp, blk0_lam[j],
                                                                     len);
                                    }
                                } else if (has_spillover && (coord - M) < spill) {
                                    const uint32_t sp_slot = bulk_k + (coord - M);
                                    if (!has_gl8_conj) {
                                        if (v > 0u) copy_mem_avx2(dst_row, src_row, len);
                                        gf256_xor_scale_inplace_gfni(dst_row, shards[sp_slot] + off,
                                                                     blk0_lam[j], len);
                                    } else {
                                        uint8_t* p_tmp = tmp + static_cast<size_t>(coord) * len;
                                        load_shard_slice(p_tmp, shards[sp_slot], off, len);
                                        gf256_xor_scale_inplace_gfni(dst_row, p_tmp, blk0_lam[j],
                                                                     len);
                                    }
                                } else {
                                    gf256_scale_mem_gfni(dst_row, src_row, blk0_lam[j], len);
                                }
                            } else {
                                std::memset(dst_row, 0, len);
                            }
                        }
                        if (ts > 1u && !barrier_sync_r1(bar)) return false;
                    }
                } else {
                    for (uint32_t j = lt; j < q_active_lim; j += ts) {
                        const uint32_t coord = v + j;
                        uint8_t* row = h_later + static_cast<size_t>(j) * len;
                        if (erased_parent[coord] == 0u) {
                            if (coord < M) {
                                load_and_scale_shard_slice(row, shards[K + coord], off, len,
                                                           blk0_lam[j]);
                            } else if (has_spillover && (coord - M) < spill) {
                                load_and_scale_shard_slice(row, shards[bulk_k + (coord - M)], off,
                                                           len, blk0_lam[j]);
                            } else {
                                std::memset(row, 0, len);
                            }
                        } else {
                            std::memset(row, 0, len);
                        }
                    }
                    if (ts > 1u && !barrier_sync_r1(bar)) return false;
                }

                // Step 3: Reduced-degree polynomial recovery z_coeffs[0..q-1] = IFFT(q, shift=v).
                if (q_active_lim > 0u) {
                    if (!ifft_slab(h_later, q, v, len, q_active_lim, lt, ts, bar)) return false;
                } else {
                    for (uint32_t j = lt; j < q; j += ts) {
                        std::memset(h_later + static_cast<size_t>(j) * len, 0, len);
                    }
                    if (ts > 1u && !barrier_sync_r1(bar)) return false;
                }
                }  // end !can_fuse_s23

                // Step 4a: Evaluate Z_0 (deg < q) ONLY on dirty bulk subcosets (Carbon #1887 Bonus!).
                const bool have_b0_eval = (blk0_inside_cnt > 0u || blk0_outside_cnt > 0u);
                for (uint32_t blk = 1u; blk <= last_erased_blk; ++blk) {
                    const auto& bm = blocks[blk];
                    if (bm.erased_out_lim == 0u) continue;
                    const ErasedItem* items = erased_items + bm.item_begin;
                    if (q == 1u) {
                        for (uint32_t idx = lt; idx < bm.item_count; idx += ts) {
                            scale_and_store_shard_slice(shards[items[idx].slot], h_later, off, len,
                                                        items[idx].scale, eff_nt);
                        }
                        if (ts > 1u && !barrier_sync_r1(bar)) return false;
                        continue;
                    }
                    if (q == T) {
                        const bool can_clobber = !have_b0_eval && (blk == last_erased_blk);
                        const bool prefer_r8_scale_egress =
                            can_r8_leaf_fuse &&
                            (eff_skip_t16_ifft ||
                             (T <= 16u && bm.item_count >= 2u) ||
                             (T >= 32u && !use_sparse_block_fft(bm.item_count, T, ts, bar)));
                        if (prefer_r8_scale_egress) {
                            const uint16_t* dslots = step4_slot + bm.off;
                            const uint8_t* dscales = step4_scales + bm.off;
                            const uint32_t lmask = step4_leaf_mask[blk];
                            if (T == 8u) {
                                if (lt == 0u) {
                                    uint8_t* dp8[8];
                                    for (uint32_t k = 0u; k < 8u; ++k) {
                                        dp8[k] = (dslots[k] != 0xFFFFu) ? shards[dslots[k]] : nullptr;
                                    }
                                    const uint8_t tw7[7] = {
                                        stage_tw[2][bm.off >> 3],
                                        stage_tw[1][bm.off >> 2],
                                        stage_tw[1][(bm.off + 4u) >> 2],
                                        stage_tw[0][bm.off >> 1],
                                        stage_tw[0][(bm.off + 2u) >> 1],
                                        stage_tw[0][(bm.off + 4u) >> 1],
                                        stage_tw[0][(bm.off + 6u) >> 1],
                                    };
                                    gf256_r8_fwd_scale_to_ptrs_gfni(
                                        dp8, off, dscales, h_later, len, tw7, len, eff_nt);
                                }
                                if (ts > 1u && !barrier_sync_r1(bar)) return false;
                                continue;
                            }
                            if (T == 16u) {
                                const uint8_t tw0 = stage_tw[3][bm.off >> 4];
                                for (uint32_t g = lt; g < 2u; g += ts) {
                                    if (((lmask >> g) & 1u) == 0u) continue;
                                    const uint32_t g_off = g << 3;
                                    const uint32_t g_shift = bm.off + g_off;
                                    uint8_t* dp8[8];
                                    for (uint32_t k = 0u; k < 8u; ++k) {
                                        const uint16_t sl = dslots[g_off + k];
                                        dp8[k] = (sl != 0xFFFFu) ? shards[sl] : nullptr;
                                    }
                                    const uint8_t tw_use = (g == 0u) ? tw0 : static_cast<uint8_t>(tw0 ^ 1u);
                                    const uint8_t tw7[7] = {
                                        stage_tw[2][g_shift >> 3],
                                        stage_tw[1][g_shift >> 2],
                                        stage_tw[1][(g_shift + 4u) >> 2],
                                        stage_tw[0][g_shift >> 1],
                                        stage_tw[0][(g_shift + 2u) >> 1],
                                        stage_tw[0][(g_shift + 4u) >> 1],
                                        stage_tw[0][(g_shift + 6u) >> 1],
                                    };
                                    gf256_r8_fwd_scale_to_ptrs_from_t16_gfni(
                                        dp8, off, dscales + g_off,
                                        h_later, h_later + size_t{8u} * len, len,
                                        tw_use, tw7, len, eff_nt, eff_skip_t16_ifft);
                                }
                                if (ts > 1u && !barrier_sync_r1(bar)) return false;
                                continue;
                            }
                            uint8_t* eval_buf = can_clobber ? h_later : tmp;
                            if (can_clobber) {
                                if (!fft_top_stages(h_later, T, bm.off, 3u, len, lt, ts, bar)) return false;
                            } else if (ts <= 1u || !bar) {
                                if (block_dim == 4u) {
                                    exec_top_fft_step_oop(tmp, h_later, 4u, bm.off, len, 1u);
                                } else if (block_dim == 5u) {
                                    exec_top_fft_step_oop(tmp, h_later, 5u, bm.off, len, 2u);
                                } else if (block_dim == 6u) {
                                    exec_top_fft_step_oop(tmp, h_later, 6u, bm.off, len, 3u);
                                } else {
                                    exec_top_fft_step_oop(tmp, h_later, 7u, bm.off, len, 1u);
                                    if (!fft_top_stages(tmp, 64u, bm.off, 3u, len, 0u, 1u, nullptr)) return false;
                                    if (!fft_top_stages(tmp + size_t{64u} * len, 64u, bm.off + 64u, 3u,
                                                   len, 0u, 1u, nullptr)) return false;
                                }
                            } else {
                                for (uint32_t i = lt; i < T; i += ts) {
                                    copy_mem_avx2(tmp + static_cast<size_t>(i) * len,
                                                  h_later + static_cast<size_t>(i) * len, len);
                                }
                                if (!barrier_sync_r1(bar)) return false;
                                if (!fft_top_stages(tmp, T, bm.off, 3u, len, lt, ts, bar)) return false;
                            }
                            const uint32_t ng = T >> 3;
                            for (uint32_t g = lt; g < ng; g += ts) {
                                if (((lmask >> g) & 1u) == 0u) continue;
                                const uint32_t g_off = g << 3;
                                const uint32_t g_shift = bm.off + g_off;
                                const uint8_t tw7[7] = {
                                    stage_tw[2][g_shift >> 3],
                                    stage_tw[1][g_shift >> 2],
                                    stage_tw[1][(g_shift + 4u) >> 2],
                                    stage_tw[0][g_shift >> 1],
                                    stage_tw[0][(g_shift + 2u) >> 1],
                                    stage_tw[0][(g_shift + 4u) >> 1],
                                    stage_tw[0][(g_shift + 6u) >> 1],
                                };
                                uint8_t* dp8[8];
                                for (uint32_t k = 0u; k < 8u; ++k) {
                                    const uint16_t sl = dslots[g_off + k];
                                    dp8[k] = (sl != 0xFFFFu) ? shards[sl] : nullptr;
                                }
                                gf256_r8_fwd_scale_to_ptrs_gfni(
                                    dp8, off, dscales + g_off,
                                    eval_buf + static_cast<size_t>(g_off) * len, len, tw7, len,
                                    eff_nt);
                            }
                            if (ts > 1u && !barrier_sync_r1(bar)) return false;
                            continue;
                        }
                        if (use_sparse_block_fft(bm.item_count, T, ts, bar)) {
                            struct BulkLeafFull {
                                const Impl* self;
                                uint8_t* const* shards;
                                const ErasedItem* items;
                                size_t off;
                                size_t len;
                                bool eff_nt;
                                void operator()(uint32_t tb, uint8_t* row_ptr) const noexcept {
                                    self->scale_and_store_shard_slice(
                                        shards[items[tb].slot], row_ptr, off, len, items[tb].scale,
                                        eff_nt);
                                }
                            };
                            const BulkLeafFull bulk_leaf{this, shards, items, off, len, eff_nt};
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
                                if (!fft_slab(h_later, T, bm.off, len, bm.erased_out_lim, lt, ts, bar)) return false;
                            } else {
                                if (!fft_slab_from_src(tmp, h_later, T, bm.off, len, bm.erased_out_lim,
                                                  lt, ts, bar)) return false;
                            }
                            for (uint32_t idx = lt; idx < bm.item_count; idx += ts) {
                                scale_and_store_shard_slice(
                                    shards[items[idx].slot],
                                    eval_buf + static_cast<size_t>(items[idx].index) * len, off,
                                    len, items[idx].scale, eff_nt);
                            }
                            if (ts > 1u && !barrier_sync_r1(bar)) return false;
                        }
                    } else {
                        // Reduced size-q subcoset evaluation (zero wasted work on T - q zero coeffs!).
                        uint32_t p = 0u;
                        while (p < bm.item_count) {
                            const uint32_t sub = static_cast<uint32_t>(items[p].index) >> q_dim;
                            const uint32_t sub_base = sub << q_dim;
                            uint32_t pe = p + 1u;
                            while (pe < bm.item_count &&
                                   (static_cast<uint32_t>(items[pe].index) >> q_dim) == sub) {
                                ++pe;
                            }
                            const uint32_t sub_cnt = pe - p;
                            const uint32_t sub_shift = bm.off + sub_base;
                            const uint32_t sub_out_lim = (items[pe - 1u].index - sub_base) + 1u;
                            const bool can_clobber =
                                !have_b0_eval && (blk == last_erased_blk) && (pe == bm.item_count);
                            if (use_sparse_block_fft(sub_cnt, q, ts, bar)) {
                                struct BulkLeafSub {
                                    const Impl* self;
                                    uint8_t* const* shards;
                                    const ErasedItem* items;
                                    size_t off;
                                    size_t len;
                                    bool eff_nt;
                                    void operator()(uint32_t tb, uint8_t* row_ptr) const noexcept {
                                        self->scale_and_store_shard_slice(
                                            shards[items[tb].slot], row_ptr, off, len,
                                            items[tb].scale, eff_nt);
                                    }
                                };
                                const BulkLeafSub bulk_leaf{this, shards, items + p, off, len, eff_nt};
                                if (can_clobber) {
                                    fft_sparse_rec(h_later, q_dim, sub_shift, len, sub_base,
                                                   items + p, 0u, sub_cnt, bulk_leaf);
                                } else {
                                    fft_sparse_from_src_at(tmp, h_later, q_dim, sub_shift, len,
                                                           sub_base, items + p, sub_cnt, bulk_leaf);
                                }
                            } else {
                                uint8_t* eval_buf = can_clobber ? h_later : tmp;
                                if (can_clobber) {
                                    if (!fft_slab(h_later, q, sub_shift, len, sub_out_lim, lt, ts, bar)) return false;
                                } else {
                                    if (!fft_slab_from_src(tmp, h_later, q, sub_shift, len, sub_out_lim,
                                                      lt, ts, bar)) return false;
                                }
                                for (uint32_t idx = p + lt; idx < pe; idx += ts) {
                                    scale_and_store_shard_slice(
                                        shards[items[idx].slot],
                                        eval_buf +
                                            static_cast<size_t>(items[idx].index - sub_base) * len,
                                        off, len, items[idx].scale, eff_nt);
                                }
                                if (ts > 1u && !barrier_sync_r1(bar)) return false;
                            }
                            p = pe;
                        }
                    }
                }

                // Step 4b-1: Outside Block-0 targets (!can_crop_bulk, i not in [v, v+q)):
                // Evaluate Z_0(omega_i) / Lambda(omega_i) BEFORE formal_deriv clobbers h_later!
                if (blk0_outside_cnt > 0u) {
                    auto emit_out_row = [&](const ErasedItem& it, const uint8_t* ev_row) noexcept {
                        if (!acc_init) {
                            scale_and_store_shard_slice(shards[it.slot], ev_row, off, len, it.scale,
                                                        eff_nt);
                        } else {
                            gf256_scale_xor_mem_gfni(shards[it.slot] + off, ev_row, it.scale, len);
                        }
                    };
                    if (q == 1u) {
                        for (uint32_t idx = lt; idx < blk0_outside_cnt; idx += ts) {
                            emit_out_row(blk0_outside[idx], h_later);
                        }
                        if (ts > 1u && !barrier_sync_r1(bar)) return false;
                    } else {
                        uint32_t p = 0u;
                        while (p < blk0_outside_cnt) {
                            const uint32_t sub =
                                static_cast<uint32_t>(blk0_outside[p].index) >> q_dim;
                            const uint32_t sub_base = sub << q_dim;
                            uint32_t pe = p + 1u;
                            while (pe < blk0_outside_cnt &&
                                   (static_cast<uint32_t>(blk0_outside[pe].index) >> q_dim) ==
                                       sub) {
                                ++pe;
                            }
                            const uint32_t sub_cnt = pe - p;
                            const uint32_t sub_out_lim =
                                (blk0_outside[pe - 1u].index - sub_base) + 1u;
                            const bool can_clobber =
                                (blk0_inside_cnt == 0u) && (pe == blk0_outside_cnt);
                            if (use_sparse_block_fft(sub_cnt, q, ts, bar)) {
                                auto out_leaf = [&](uint32_t tb, uint8_t* row_ptr) noexcept {
                                    emit_out_row(blk0_outside[p + tb], row_ptr);
                                };
                                if (can_clobber) {
                                    fft_sparse_rec(h_later, q_dim, sub_base, len, sub_base,
                                                   blk0_outside + p, 0u, sub_cnt, out_leaf);
                                } else {
                                    fft_sparse_from_src_at(tmp, h_later, q_dim, sub_base, len,
                                                           sub_base, blk0_outside + p, sub_cnt,
                                                           out_leaf);
                                }
                            } else {
                                uint8_t* eval_buf = can_clobber ? h_later : tmp;
                                if (can_clobber) {
                                    if (!fft_slab(h_later, q, sub_base, len, sub_out_lim, lt, ts, bar)) return false;
                                } else {
                                    if (!fft_slab_from_src(tmp, h_later, q, sub_base, len, sub_out_lim,
                                                      lt, ts, bar)) return false;
                                }
                                for (uint32_t idx = p + lt; idx < pe; idx += ts) {
                                    emit_out_row(
                                        blk0_outside[idx],
                                        eval_buf +
                                            static_cast<size_t>(blk0_outside[idx].index - sub_base) *
                                                len);
                                }
                                if (ts > 1u && !barrier_sync_r1(bar)) return false;
                            }
                            p = pe;
                        }
                    }
                }

                // Step 4b-2: Inside Block-0 targets (i in [v, v+q)): formal_deriv(q) + FFT(q, v).
                if (blk0_inside_cnt > 0u) {
                    if (!formal_deriv_parallel_r1(h_later, q, len, all_unit_deriv, deriv_scale.data(),
                                             lt, ts, bar)) return false;
                    auto emit_b0_row = [&](uint32_t idx, uint8_t* ev_row) noexcept {
                        const uint32_t slot = blk0_inside[idx].slot;
                        const uint8_t scale = blk0_inside[idx].scale;
                        if (!acc_init) {
                            scale_and_store_shard_slice(shards[slot], ev_row, off, len, scale,
                                                        eff_nt);
                        } else if (!has_gl8_conj) {
                            gf256_scale_xor_mem_gfni(shards[slot] + off, ev_row, scale, len);
                        } else {
                            uint8_t* scratch = tmp + static_cast<size_t>(blk0_inside[idx].index) * len;
                            load_shard_slice(scratch, shards[slot], off, len);
                            gf256_scale_xor_mem_gfni(scratch, ev_row, scale, len);
                            store_shard_slice(shards[slot], scratch, off, len, eff_nt);
                        }
                    };
                    if (q == 1u) {
                        for (uint32_t idx = lt; idx < blk0_inside_cnt; idx += ts) {
                            emit_b0_row(idx, h_later);
                        }
                        if (ts > 1u && !barrier_sync_r1(bar)) return false;
                    } else if (use_sparse_block_fft(blk0_inside_cnt, q, ts, bar)) {
                        fft_sparse_rec(h_later, q_dim, v, len, v, blk0_inside, 0u, blk0_inside_cnt,
                                       emit_b0_row);
                    } else {
                        const uint32_t rel_out_lim =
                            (blk0_inside_out_lim > v) ? (blk0_inside_out_lim - v) : 0u;
                        if (!fft_slab(h_later, q, v, len, rel_out_lim, lt, ts, bar)) return false;
                        for (uint32_t idx = lt; idx < blk0_inside_cnt; idx += ts) {
                            emit_b0_row(
                                idx,
                                h_later + static_cast<size_t>(blk0_inside[idx].index - v) * len);
                        }
                        if (ts > 1u && !barrier_sync_r1(bar)) return false;
                    }
                }
        }
            return true;
}

    CHEETAH_NOINLINE CodecStatus setup_high_alg5_ws_r1(const uint8_t* erased_mask,
                                                       CodecWorkspace& workspace,
                                                       DecodeMode mode,
                                                       R1HighAlg5Params& out_prm,
                                                       uint32_t* out_par_idx_buf) const noexcept {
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

        // ALGO-02 + ALGO-03: Select minimal reduced Block-0 subcoset [v, v+q) (!has_gl8_conj).
        const ReducedSubcoset sub = select_reduced_subcoset(erased_mask, rec_all);
        const uint32_t q = sub.q;
        const uint32_t q_dim = sub.q_dim;
        const uint32_t v = sub.v;
        const bool can_crop_bulk = sub.can_crop_bulk;

        // Reduced Quotient Locator (ALGO-03): mark ONLY bulk erasures X_B and unavailable
        // slots J inside [v, v+q); omit unused punctures [M, T) and outside targets!
        std::memset(erased_parent, 0, n_par);
        uint32_t e_tot = 0u;
        for (uint32_t j = 0u; j < q; ++j) {
            const uint32_t i = v + j;
            if (i < M) {
                if (erased_mask[K + i] != 0u) {
                    erased_parent[i] = 1u;
                    ++e_tot;
                }
            } else if (!has_spillover) {
                erased_parent[i] = 1u;
                ++e_tot;
            } else if ((i - M) < spill) {
                if (erased_mask[bulk_k + (i - M)] != 0u) {
                    erased_parent[i] = 1u;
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

        uint32_t q_active_lim = 0u;
        uint32_t blk0_inside_cnt = 0u;
        uint32_t blk0_inside_out_lim = 0u;
        for (uint32_t j = 0u; j < q; ++j) {
            const uint32_t i = v + j;
            if (erased_parent[i] == 0u) {
                blk0_lam[j] = kGF256Tables.exp_table[loc_logs[i]];
                q_active_lim = j + 1u;
            } else {
                blk0_lam[j] = 0u;
                if (i < M) {
                    if (rec_all) {
                        const uint8_t inv_ld = kGF256Tables.exp_table[kModulus8 - loc_logs[i]];
                        blk0_items[blk0_inside_cnt++] = ErasedItem{
                            static_cast<uint16_t>(i), static_cast<uint16_t>(K + i), inv_ld,
                            {0, 0, 0}};
                        blk0_inside_out_lim = i + 1u;
                    }
                } else if (has_spillover && (i - M) < spill) {
                    const uint8_t inv_ld = kGF256Tables.exp_table[kModulus8 - loc_logs[i]];
                    blk0_items[blk0_inside_cnt++] = ErasedItem{
                        static_cast<uint16_t>(i), static_cast<uint16_t>(bulk_k + (i - M)), inv_ld,
                        {0, 0, 0}};
                    blk0_inside_out_lim = i + 1u;
                }
            }
        }

        // Collect outside Block-0 targets (coord not in [v, v+q)):
        //   - Under can_crop_bulk: record up to 4 outside erased parities for barycentric regen.
        //   - Under !can_crop_bulk: append to blk0_outside (uses Z_0(omega_i) / Lambda(omega_i)).
        ErasedItem* blk0_outside = blk0_items + blk0_inside_cnt;
        uint32_t blk0_outside_cnt = 0u;
        uint32_t blk0_outside_out_lim = 0u;
        uint32_t out_par_idx[4] = {};
        uint32_t ep_out_bary = 0u;
        if (q < T) {
            for (uint32_t i = 0u; i < T; ++i) {
                if (i >= v && i < v + q) continue;
                if (i < M) {
                    if (rec_all && erased_mask[K + i] != 0u) {
                        if (can_crop_bulk) {
                            out_par_idx[ep_out_bary++] = i;
                        } else {
                            const uint8_t inv_lam = kGF256Tables.exp_table[kModulus8 - loc_logs[i]];
                            blk0_outside[blk0_outside_cnt++] = ErasedItem{
                                static_cast<uint16_t>(i), static_cast<uint16_t>(K + i), inv_lam,
                                {0, 0, 0}};
                            blk0_outside_out_lim = i + 1u;
                        }
                    }
                } else if (has_spillover && (i - M) < spill) {
                    if (erased_mask[bulk_k + (i - M)] != 0u) {
                        const uint8_t inv_lam = kGF256Tables.exp_table[kModulus8 - loc_logs[i]];
                        blk0_outside[blk0_outside_cnt++] = ErasedItem{
                            static_cast<uint16_t>(i), static_cast<uint16_t>(bulk_k + (i - M)),
                            inv_lam, {0, 0, 0}};
                        blk0_outside_out_lim = i + 1u;
                    }
                }
            }
        }

        // Precomputed exact block factor: c_T / S_T(subspace_pt[bm.off]) (exact for gamma != 0!).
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
                const uint8_t blk_factor = high_blk_factor[blk];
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

        for (uint32_t i = 0u; i < 4u; ++i) out_par_idx_buf[i] = out_par_idx[i];
        out_prm = R1HighAlg5Params{
            erased_parent, blk0_lam, blocks, erased_items, blk0_items, blk0_outside, out_par_idx_buf,
            q, q_dim, v, q_active_lim, last_erased_blk,
            blk0_inside_cnt, blk0_inside_out_lim, blk0_outside_cnt, blk0_outside_out_lim,
            ep_out_bary, can_crop_bulk
        };
        return CodecStatus::Ok;
    }

    CHEETAH_NOINLINE CodecStatus decode_high_alg5(uint8_t* const* shards,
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
        uint32_t out_par_idx_buf[4]{};
        R1HighAlg5Params prm{};
        if (const CodecStatus sst =
                setup_high_alg5_ws_r1(erased_mask, workspace, mode, prm, out_par_idx_buf);
            sst != CodecStatus::Ok) {
            return sst;
        }
        return exec_high_alg5_params(shards, prm, shard_bytes, workspace, pool);
    }

    struct R1LowAlg4TileCtx {
        uint8_t* const* shards;
        const uint8_t* ws_base;
        uint32_t n_erased_data;
        uint32_t n_erased_b0_extra;
        uint32_t last_dirty_par_blk;
        uint32_t blk0_in_lim;
        uint32_t b0_out_lim;
        bool rec_all_par;
        bool eff_nt;
    };

    CHEETAH_NOINLINE void setup_low_alg4_ws_r1(uint8_t* const* shards,
                                               const uint8_t* erased_mask,
                                               uint8_t* ws_base,
                                               uint32_t flags,
                                               R1LowAlg4TileCtx& out_ltc) const noexcept {
        const bool rec_all_par = (flags & 1u) != 0u;
        const bool eff_nt = (flags & 2u) != 0u;
        const uint32_t P = block;
        const uint32_t num_blocks = n_par / P;
        const uint32_t mapped_bulk = has_spillover ? bulk_r : M;

        uint8_t* cur = ws_base;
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
        out_ltc = R1LowAlg4TileCtx{
            shards, ws_base, n_erased_data, n_erased_b0_extra,
            last_dirty_par_blk, blk0_in_lim, b0_out_lim, rec_all_par, eff_nt
        };
    }

    CHEETAH_NOINLINE CodecStatus decode_low_alg4(uint8_t* const* shards,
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
        const bool rec_all_par = (mode == DecodeMode::RecoverAllErased) && (erased_par_cnt > 0u);
        const bool eff_nt = effective_nt_for(shard_bytes, pool);
        R1LowAlg4TileCtx ltc{};
        setup_low_alg4_ws_r1(shards, erased_mask, workspace.data(),
                             (rec_all_par ? 1u : 0u) | (eff_nt ? 2u : 0u), ltc);
        return dispatch_tiles(
            shard_bytes, workspace, pool,
            [&ltc, this](uint8_t* slab, size_t off, size_t len, uint32_t lt, uint32_t ts,
                         SpinBarrier* bar) noexcept -> bool {
                if (!this->run_low_alg4_tile_body_r1(ltc, slab, off, len, lt, ts, bar)) return false;
                            return true;
},
            eff_nt);
    }

    [[nodiscard]] CHEETAH_NOINLINE bool run_low_alg4_tile_body_r1(const R1LowAlg4TileCtx& ltc,
                                                    uint8_t* slab,
                                                    size_t off,
                                                    size_t len,
                                                    uint32_t lt,
                                                    uint32_t ts,
                                                    SpinBarrier* bar) const noexcept {
        const uint32_t P = block;
        const uint32_t num_blocks = n_par / P;
        uint8_t* const* shards = ltc.shards;
        const uint8_t* cur = ltc.ws_base;
        const uint8_t* erased_parent = cur;
        cur += 2u * align64(static_cast<size_t>(n_par) * sizeof(uint8_t));
        const uint8_t* surv_lam = cur;
        cur += align64(static_cast<size_t>(n_par) * sizeof(uint8_t));
        const auto* erased_data_items = reinterpret_cast<const ErasedItem*>(cur);
        cur += align64(static_cast<size_t>(K) * sizeof(ErasedItem));
        const auto* erased_b0_extra_items = reinterpret_cast<const ErasedItem*>(cur);
        cur += align64(static_cast<size_t>(P) * sizeof(ErasedItem));
        const auto* pblks = reinterpret_cast<const LowParBlockMeta*>(cur);
        cur += align64(static_cast<size_t>(num_blocks) * sizeof(LowParBlockMeta));
        const auto* erased_par_items = reinterpret_cast<const ErasedItem*>(cur);
        const uint32_t n_erased_data = ltc.n_erased_data;
        const uint32_t n_erased_b0_extra = ltc.n_erased_b0_extra;
        const uint32_t last_dirty_par_blk = ltc.last_dirty_par_blk;
        const uint32_t blk0_in_lim = ltc.blk0_in_lim;
        const uint32_t b0_out_lim = ltc.b0_out_lim;
        const bool rec_all_par = ltc.rec_all_par;
        const bool eff_nt = ltc.eff_nt;
        {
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
                    if (ts > 1u && !barrier_sync_r1(bar)) return false;
                    if (!ifft_slab(g, P, 0u, len, blk0_in_lim, lt, ts, bar)) return false;
                    if (!formal_deriv_parallel_r1(g, P, len, all_unit_deriv, deriv_scale.data(), lt, ts,
                                             bar)) return false;
                } else {
                    for (uint32_t i = lt; i < P; i += ts) {
                        std::memset(g + static_cast<size_t>(i) * len, 0, len);
                    }
                    if (ts > 1u && !barrier_sync_r1(bar)) return false;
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
                    if (ts > 1u && !barrier_sync_r1(bar)) return false;
                    if (!ifft_slab(tmp, P, pb.off, len, pb.in_lim, lt, ts, bar)) return false;
                    for (uint32_t i = lt; i < P; i += ts) {
                        gf256_scale_xor_mem_gfni(g + static_cast<size_t>(i) * len,
                                                 tmp + static_cast<size_t>(i) * len, pb.factor,
                                                 len);
                    }
                    if (ts > 1u && !barrier_sync_r1(bar)) return false;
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
                    return true;
                }
                if (!fft_slab(g, P, 0u, len, b0_out_lim, lt, ts, bar)) return false;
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
                    if (ts > 1u && !barrier_sync_r1(bar)) return false;

                    // Step 4: Direct Zero-Cauchy / Zero-MiniLCH dirty bulk parity recovery!
                    if (!ifft_slab(tmp, P, 0u, len, has_spillover ? P : K, lt, ts, bar)) return false;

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
                            uint8_t* blk_dst[128] = {};
                            for (uint32_t idx = 0u; idx < pb.item_count; ++idx) {
                                blk_dst[pitems[idx].index] = shards[pitems[idx].slot];
                            }
                            if (is_last) {
                                if (!fft_slab_to_ptrs(blk_dst, off, tmp, P, pb.off, len,
                                                 pb.erased_out_lim, eff_nt, lt, ts, bar)) return false;
                            } else {
                                if (!fft_slab_from_src_to_ptrs(blk_dst, off, g, tmp, P, pb.off, len,
                                                          pb.erased_out_lim, eff_nt, lt, ts,
                                                          bar)) return false;
                            }
                        } else {
                            uint8_t* ev_buf = is_last ? tmp : g;
                            if (is_last) {
                                if (!fft_slab(tmp, P, pb.off, len, pb.erased_out_lim, lt, ts, bar)) return false;
                            } else {
                                if (!fft_slab_from_src(g, tmp, P, pb.off, len, pb.erased_out_lim, lt,
                                                  ts, bar)) return false;
                            }
                            for (uint32_t idx = lt; idx < pb.item_count; idx += ts) {
                                store_shard_slice(
                                    shards[pitems[idx].slot],
                                    ev_buf + static_cast<size_t>(pitems[idx].index) * len, off,
                                    len, eff_nt);
                            }
                            if (ts > 1u && !barrier_sync_r1(bar)) return false;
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
                    if (ts > 1u && !barrier_sync_r1(bar)) return false;
                }
        }
            return true;
}

    CHEETAH_NOINLINE CodecStatus decode_mid_generic(uint8_t* const* shards,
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
                SpinBarrier* bar) noexcept -> bool {
                for (uint32_t i = lt; i < n_par; i += ts) {
                    if (i < in_lim && erased_parent[i] == 0) {
                        load_and_scale_shard_slice(slab + static_cast<size_t>(i) * len,
                                                   shards[i], off, len, surv_lam[i]);
                    } else {
                        std::memset(slab + static_cast<size_t>(i) * len, 0, len);
                    }
                }
                if (ts > 1u && !barrier_sync_r1(bar)) return false;
                if (!ifft_slab(slab, n_par, 0u, len, in_lim, lt, ts, bar)) return false;
                if (!formal_deriv_parallel_r1(slab, n_par, len, all_unit_deriv, deriv_scale.data(),
                                         lt, ts, bar)) return false;
                if (!fft_slab(slab, n_par, 0u, len, out_lim, lt, ts, bar)) return false;
                for (uint32_t idx = lt; idx < n_rec; idx += ts) {
                    const uint32_t shard_i = recover_items[idx].index;
                    scale_and_store_shard_slice(shards[shard_i],
                                                slab + static_cast<size_t>(shard_i) * len, off,
                                                len, recover_items[idx].scale, eff_nt);
                }
                if (ts > 1u && !barrier_sync_r1(bar)) return false;
                            return true;
},
            eff_nt);
    }

    // ========================================================================
    // Regime1GF256LCH Prepared Repair Plan Vtable (ALGO-01/02/03 / POLISH-05)
    // ========================================================================

    enum class RepairExecKind : uint8_t {
        ZeroLoss = 0,
        SingleXor = 1,
        PreparedBary = 2,
        PreparedHighAlg5 = 3,
        FallbackDecode = 4
    };

    struct PreparedRepairPayload final : IPreparedRepairPayload {
        RepairExecKind kind = RepairExecKind::FallbackDecode;
        uint32_t raid5_target = 0u;

        // PreparedBary: precomputed GF(2^8) barycentric coefficients:
        //   - For ed >= 8: group 0 packs 8 outputs [0..7] at stride 8 (`s * 8 + m`),
        //     followed (if ed > 8) by group 1 packing outputs [8..ed-1] at stride 4 (`K * 8 + s * 4 + (m - 8)`).
        //   - For ed < 8: group 0 packs [0..min(4,ed)-1] at stride 4, followed (if ed > 4)
        //     by group 1 packing [4..ed-1] at stride 4 (`K * 4 + s * 4 + (m - 4)`).
        std::vector<uint8_t> bary_group_coeffs;

        // PreparedHighAlg5 (ALGO-02 + ALGO-03):
        uint32_t q = 0u;
        uint32_t q_dim = 0u;
        uint32_t v = 0u;
        bool can_crop_bulk = false;
        uint32_t q_active_lim = 0u;
        uint32_t last_erased_blk = 0u;
        uint32_t blk0_inside_out_lim = 0u;
        uint32_t blk0_outside_out_lim = 0u;
        uint32_t out_par_idx[4] = {};
        uint32_t ep_out_bary = 0u;
        std::vector<uint8_t> erased_parent;
        std::vector<uint8_t> blk0_lam;
        std::vector<HighBlockMeta> high_blocks;
        std::vector<ErasedItem> erased_items;
        std::vector<ErasedItem> blk0_inside;
        std::vector<ErasedItem> blk0_outside;
    };

    static size_t repair_workspace_bytes(const IErasureCodec* /*codec*/,
                                         const void* ctx,
                                         const PreparedRepairPlan& plan,
                                         size_t shard_bytes) noexcept {
        const auto* im = static_cast<const Impl*>(ctx);
        const auto* pay = plan.payload_as<PreparedRepairPayload>();
        if (!im || !pay || shard_bytes == 0u) return 0u;
        if (pay->kind == RepairExecKind::ZeroLoss || pay->kind == RepairExecKind::SingleXor) {
            return 0u;
        }
        if (pay->kind == RepairExecKind::PreparedBary &&
            (plan.desc.decode_mode == DecodeMode::RecoverDataOnly ||
             plan.desc.erased_parity_count == 0u)) {
            return 0u;
        }
        return im->required_workspace_bytes(shard_bytes);
    }

    static CodecStatus repair_prepare(const IErasureCodec* codec,
                                      const void* ctx,
                                      const uint8_t* erased_mask,
                                      DecodeMode mode,
                                      PreparedRepairPlan& out_plan) {
        const auto* im = static_cast<const Impl*>(ctx);
        if (!im) return CodecStatus::InternalError;
        const CodecStatus st = build_repair_descriptor(
            im->K, im->M, 8u, 64u, false, erased_mask, mode, out_plan.desc);
        if (st != CodecStatus::Ok) return st;

        out_plan.owner_codec = static_cast<const void*>(codec);
        out_plan.codec_tag = static_cast<uint64_t>(codec->family());

        auto pay = std::make_shared<PreparedRepairPayload>();
        auto fill_r1_pay = [](const Impl* im_p, DecodeMode mode_p,
                              PreparedRepairPlan& plan_p, PreparedRepairPayload* pay_p)
                               CHEETAH_NOINLINE -> CodecStatus {
            const Impl* im = im_p;
            const DecodeMode mode = mode_p;
            PreparedRepairPlan& out_plan = plan_p;
            PreparedRepairPayload* pay = pay_p;
            const uint32_t ed = out_plan.desc.erased_data_count;
        const uint32_t ep = out_plan.desc.erased_parity_count;
        const uint32_t total_e = out_plan.desc.total_erased_count;
        const bool rec_all = (mode == DecodeMode::RecoverAllErased);

        if (total_e == 0u || (!rec_all && ed == 0u)) {
            pay->kind = RepairExecKind::ZeroLoss;
            out_plan.desc.strategy = RepairStrategy::ZeroLoss;
            out_plan.desc.coeff_bytes = 0u;
            return CodecStatus::Ok;
        }

        if ((im->profile == Regime1Profile::HighRate && im->M == 1u) ||
            (total_e == 1u && im->has_zero_punctured())) {
            pay->kind = RepairExecKind::SingleXor;
            pay->raid5_target = (ed == 1u) ? out_plan.desc.erased_data_indices[0]
                                           : (im->K + out_plan.desc.erased_parity_indices[0]);
            out_plan.desc.strategy = RepairStrategy::SingleXor;
            out_plan.desc.coeff_bytes = 0u;
            return CodecStatus::Ok;
        }

        if (ed == 0u) {
            pay->kind = RepairExecKind::FallbackDecode;
            out_plan.desc.strategy = RepairStrategy::FallbackDecode;
            out_plan.desc.coeff_bytes = 0u;
            return CodecStatus::Ok;
        }

        // Wider Zero-FWHT Barycentric precomputed plan (!has_gl8_conj, 1 <= ed <= kMaxBaryE).
        if (!im->has_gl8_conj && im->should_use_direct_bary(ed, true)) {
            pay->kind = RepairExecKind::PreparedBary;
            uint32_t c_erased[kMaxBaryE] = {};
            uint32_t c_psurv[kMaxBaryE] = {};
            uint8_t log_N[kMaxBaryE] = {};
            const uint32_t sd = im->K - ed;
            for (uint32_t m = 0u; m < ed; ++m) {
                c_erased[m] = im->coord_of_shard(out_plan.desc.erased_data_indices[m]);
                c_psurv[m] = im->coord_of_shard(out_plan.desc.selected_survivor_indices[sd + m]);
            }
            im->compute_bary_numerators(c_erased, c_psurv, ed, log_N);
            const auto bp = Impl::make_bary84_plan(ed);
            const size_t total_cbytes = static_cast<size_t>(im->K) * bp.total_stride;
            pay->bary_group_coeffs.assign(total_cbytes, 0u);
            for (uint32_t s = 0u; s < im->K; ++s) {
                const uint32_t slot = out_plan.desc.selected_survivor_indices[s];
                const uint32_t cs = im->coord_of_shard(slot);
                const bool is_par = (slot >= im->K);
                const uint8_t ld =
                    im->compute_bary_log_D_for_surv(cs, is_par, c_erased, c_psurv, ed);
                for (uint32_t gi = 0u; gi < bp.num_grps; ++gi) {
                    im->compute_bary_group_coeffs(
                        cs, ld, c_erased, log_N, bp.goff[gi], bp.goff[gi] + bp.gn[gi],
                        pay->bary_group_coeffs.data() +
                            static_cast<size_t>(im->K) * bp.cbyte_off[gi] +
                            static_cast<size_t>(s) * bp.gstride[gi]);
                }
            }
            out_plan.desc.strategy = RepairStrategy::ScaledCauchy;
            out_plan.desc.coeff_bytes = pay->bary_group_coeffs.size();
            return CodecStatus::Ok;
        }

        // Prepared HighRate Alg-5 (ALGO-02 + ALGO-03): precompute locator & block metadata ONCE!
        uint32_t single_blk = 0u;
        uint32_t single_out_lim = 0u;
        if (im->profile == Regime1Profile::HighRate && !im->has_gl8_conj &&
            !im->find_single_erased_data_block(out_plan.desc.erased_mask.data(), ep, single_blk,
                                               single_out_lim)) {
            const uint32_t T = im->block;
            const uint32_t num_blocks = im->n_par / T;
            const uint32_t mapped_k = im->has_spillover ? im->bulk_k : im->K;
            const uint8_t* mask = out_plan.desc.erased_mask.data();

            const auto sub = im->select_reduced_subcoset(mask, rec_all);
            pay->kind = RepairExecKind::PreparedHighAlg5;
            pay->q = sub.q;
            pay->q_dim = sub.q_dim;
            pay->v = sub.v;
            pay->can_crop_bulk = sub.can_crop_bulk;

            pay->erased_parent.assign(im->n_par, 0u);
            for (uint32_t j = 0u; j < sub.q; ++j) {
                const uint32_t i = sub.v + j;
                if (i < im->M) {
                    if (mask[im->K + i] != 0u) pay->erased_parent[i] = 1u;
                } else if (!im->has_spillover) {
                    pay->erased_parent[i] = 1u;
                } else if ((i - im->M) < im->spill) {
                    if (mask[im->bulk_k + (i - im->M)] != 0u) pay->erased_parent[i] = 1u;
                }
            }
            for (uint32_t j = 0u; j < mapped_k; ++j) {
                if (mask[j] != 0u) pay->erased_parent[T + j] = 1u;
            }
            uint8_t loc_logs[256] = {};
            im->eval_locator_logs(pay->erased_parent.data(), loc_logs);

            pay->blk0_lam.assign(sub.q, 0u);
            pay->q_active_lim = 0u;
            pay->blk0_inside_out_lim = 0u;
            for (uint32_t j = 0u; j < sub.q; ++j) {
                const uint32_t i = sub.v + j;
                if (pay->erased_parent[i] == 0u) {
                    pay->blk0_lam[j] = kGF256Tables.exp_table[loc_logs[i]];
                    pay->q_active_lim = j + 1u;
                } else if (i < im->M) {
                    if (rec_all) {
                        const uint8_t inv_ld = kGF256Tables.exp_table[kModulus8 - loc_logs[i]];
                        pay->blk0_inside.push_back(ErasedItem{
                            static_cast<uint16_t>(i), static_cast<uint16_t>(im->K + i), inv_ld,
                            {0, 0, 0}});
                        pay->blk0_inside_out_lim = i + 1u;
                    }
                } else if (im->has_spillover && (i - im->M) < im->spill) {
                    const uint8_t inv_ld = kGF256Tables.exp_table[kModulus8 - loc_logs[i]];
                    pay->blk0_inside.push_back(ErasedItem{
                        static_cast<uint16_t>(i), static_cast<uint16_t>(im->bulk_k + (i - im->M)),
                        inv_ld, {0, 0, 0}});
                    pay->blk0_inside_out_lim = i + 1u;
                }
            }
            pay->blk0_outside_out_lim = 0u;
            pay->ep_out_bary = 0u;
            if (sub.q < T) {
                for (uint32_t i = 0u; i < T; ++i) {
                    if (i >= sub.v && i < sub.v + sub.q) continue;
                    if (i < im->M) {
                        if (rec_all && mask[im->K + i] != 0u) {
                            if (sub.can_crop_bulk) {
                                pay->out_par_idx[pay->ep_out_bary++] = i;
                            } else {
                                const uint8_t inv_lam =
                                    kGF256Tables.exp_table[kModulus8 - loc_logs[i]];
                                pay->blk0_outside.push_back(ErasedItem{
                                    static_cast<uint16_t>(i), static_cast<uint16_t>(im->K + i),
                                    inv_lam, {0, 0, 0}});
                                pay->blk0_outside_out_lim = i + 1u;
                            }
                        }
                    } else if (im->has_spillover && (i - im->M) < im->spill) {
                        if (mask[im->bulk_k + (i - im->M)] != 0u) {
                            const uint8_t inv_lam =
                                kGF256Tables.exp_table[kModulus8 - loc_logs[i]];
                            pay->blk0_outside.push_back(ErasedItem{
                                static_cast<uint16_t>(i),
                                static_cast<uint16_t>(im->bulk_k + (i - im->M)), inv_lam,
                                {0, 0, 0}});
                            pay->blk0_outside_out_lim = i + 1u;
                        }
                    }
                }
            }

            const uint8_t c_t = im->c[im->block_dim];
            pay->high_blocks.resize(num_blocks);
            pay->high_blocks[0] = HighBlockMeta{0u, 0u, 0u, 0u, 0u};
            pay->last_erased_blk = 0u;
            for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                auto& bm = pay->high_blocks[blk];
                bm = HighBlockMeta{blk * T, 0u, 0u,
                                   static_cast<uint32_t>(pay->erased_items.size()), 0u};
                if (bm.off >= T + mapped_k) continue;
                const uint32_t take = std::min(T, (T + mapped_k) - bm.off);
                for (uint32_t i = 0u; i < take; ++i) {
                    const uint32_t coord = bm.off + i;
                    if (pay->erased_parent[coord] == 0u) bm.surv_in_lim = i + 1u;
                    if (mask[coord - T] != 0u) bm.erased_out_lim = i + 1u;
                }
                if (bm.erased_out_lim > 0u) {
                    pay->last_erased_blk = blk;
                    const uint8_t s_t_shift = im->eval_s(im->block_dim, im->subspace_pt[bm.off]);
                    const uint8_t blk_factor = gf256_div(c_t, s_t_shift);
                    for (uint32_t i = 0u; i < take; ++i) {
                        const uint32_t coord = bm.off + i;
                        const uint32_t data_j = coord - T;
                        if (mask[data_j] != 0u) {
                            const uint8_t inv_ld =
                                kGF256Tables.exp_table[kModulus8 - loc_logs[coord]];
                            const uint8_t reveal = gf256_mul(blk_factor, inv_ld);
                            pay->erased_items.push_back(ErasedItem{
                                static_cast<uint16_t>(i), static_cast<uint16_t>(data_j), reveal,
                                {0, 0, 0}});
                            ++bm.item_count;
                        }
                    }
                }
            }
            out_plan.desc.strategy =
                sub.can_crop_bulk ? RepairStrategy::CroppedLch
                                  : ((sub.q < T) ? RepairStrategy::ReducedQuotientLch
                                                 : RepairStrategy::FullLch);
            out_plan.desc.coeff_bytes =
                pay->erased_parent.size() + pay->blk0_lam.size() +
                pay->high_blocks.size() * sizeof(HighBlockMeta) +
                (pay->erased_items.size() + pay->blk0_inside.size() + pay->blk0_outside.size()) *
                    sizeof(ErasedItem);
            return CodecStatus::Ok;
        }

        pay->kind = RepairExecKind::FallbackDecode;
        out_plan.desc.strategy = RepairStrategy::FallbackDecode;
        out_plan.desc.coeff_bytes = 0u;
        return CodecStatus::Ok;
        };
        const CodecStatus fst = fill_r1_pay(im, mode, out_plan, pay.get());
        if (fst != CodecStatus::Ok) return fst;
        out_plan.payload = std::move(pay);
        return CodecStatus::Ok;
    }

    static CodecStatus repair_execute(const IErasureCodec* /*codec*/,
                                      const void* ctx,
                                      const PreparedRepairPlan& plan,
                                      uint8_t* const* shards,
                                      size_t shard_bytes,
                                      CodecWorkspace& workspace,
                                      PinnedThreadPool* pool) {
        const auto* im = static_cast<const Impl*>(ctx);
        const auto* pay = plan.payload_as<PreparedRepairPayload>();
        if (!im || !pay || !shards ||
            plan.desc.erased_mask.size() != im->N) {
            return CodecStatus::InvalidArguments;
        }
        const DecodeMode mode = plan.desc.decode_mode;
        for (uint32_t i = 0u; i < im->N; ++i) {
            const bool need = (plan.desc.erased_mask[i] == 0u) ||
                              (mode == DecodeMode::RecoverAllErased) || (i < im->K);
            if (need) {
                if (!shards[i]) return CodecStatus::InvalidArguments;
            }
        }
        if (shard_bytes == 0u || pay->kind == RepairExecKind::ZeroLoss) {
            return CodecStatus::Ok;
        }
        if (pay->kind == RepairExecKind::SingleXor) {
            return im->exec_raid5_decode(shards, pay->raid5_target, shard_bytes, pool);
        }
        if (pay->kind == RepairExecKind::PreparedBary) {
            return im->repair_execute_bary_r1(plan, *pay, shards, shard_bytes, workspace, pool, mode);
        }
        if (pay->kind == RepairExecKind::PreparedHighAlg5) {
            const size_t tail = shard_bytes & size_t{63u};
            const size_t req_ws = (tail == 0u)
                                      ? (im->metadata_scratch_bytes() + im->slab_bytes_for_tile(64u))
                                      : im->min_tail_workspace_bytes();
            if (req_ws == kWorkspaceOverflow || workspace.capacity_bytes() < req_ws) {
                return CodecStatus::WorkspaceTooSmall;
            }
            if (!workspace.data() || !is_aligned64_ptr(workspace.data())) {
                return CodecStatus::UnalignedBuffer;
            }
            const size_t bulk = shard_bytes & ~size_t{63u};
            if (bulk > 0u) {
                const R1HighAlg5Params prm{
                    pay->erased_parent.data(),
                    pay->blk0_lam.data(),
                    pay->high_blocks.data(),
                    pay->erased_items.empty() ? nullptr : pay->erased_items.data(),
                    pay->blk0_inside.empty() ? nullptr : pay->blk0_inside.data(),
                    pay->blk0_outside.empty() ? nullptr : pay->blk0_outside.data(),
                    pay->out_par_idx,
                    pay->q, pay->q_dim, pay->v, pay->q_active_lim, pay->last_erased_blk,
                    static_cast<uint32_t>(pay->blk0_inside.size()), pay->blk0_inside_out_lim,
                    static_cast<uint32_t>(pay->blk0_outside.size()), pay->blk0_outside_out_lim,
                    pay->ep_out_bary, pay->can_crop_bulk
                };
                const CodecStatus bst = im->exec_high_alg5_params(shards, prm, bulk, workspace, pool);
                if (bst != CodecStatus::Ok) return bst;
            }
            if (tail > 0u) {
                return im->repair_alg5_tail_64B(plan, *pay, shards, bulk, tail, workspace, mode);
            }
            return CodecStatus::Ok;
        }
        return im->decode_internal(shards, plan.desc.erased_mask.data(), shard_bytes, workspace,
                                   pool, mode);
    }

    static CHEETAH_NOINLINE void run_repair_bary_range_r1(const PreparedRepairPlan& plan,
                                                          const PreparedRepairPayload& pay,
                                                          uint8_t* const* shards,
                                                          uint32_t K,
                                                          uint32_t ed,
                                                          size_t eff_strip,
                                                          bool eff_nt,
                                                          size_t off,
                                                          size_t len) {
        const auto& surv_idx = plan.desc.selected_survivor_indices;
        const Bary84Plan bp = make_bary84_plan(ed);
        const uint32_t sb_step = (K <= 16u) ? 16u : 8u;
        uint8_t* dsts[kMaxBaryE];
        for (uint32_t m = 0u; m < ed; ++m) dsts[m] = shards[plan.desc.erased_data_indices[m]];
        const uint8_t* b_srcs[16];
        if (bp.num_grps == 1u && K <= sb_step) [[likely]] {
            for (uint32_t u = 0u; u < K; ++u) b_srcs[u] = shards[surv_idx[u]];
            dispatch_bary_group_gf8(dsts, bp.gn[0], b_srcs, pay.bary_group_coeffs.data(),
                                    K, off, len, true, eff_nt);
            if (eff_nt) sfence_x86();
            return;
        }
        for (size_t sub = 0u; sub < len; sub += eff_strip) {
            const size_t slen = std::min(eff_strip, len - sub);
            for (uint32_t sb = 0u; sb < K; sb += sb_step) {
                const uint32_t bcnt = std::min<uint32_t>(sb_step, K - sb);
                for (uint32_t u = 0u; u < bcnt; ++u) b_srcs[u] = shards[surv_idx[sb + u]];
                const bool first = (sb == 0u);
                const bool last = (sb + bcnt == K);
                for (uint32_t gi = 0u; gi < bp.num_grps; ++gi) {
                    dispatch_bary_group_gf8(
                        dsts + bp.goff[gi], bp.gn[gi], b_srcs,
                        pay.bary_group_coeffs.data() +
                            static_cast<size_t>(K) * bp.cbyte_off[gi] +
                            static_cast<size_t>(sb) * bp.gstride[gi],
                        bcnt, off + sub, slen, first, last && eff_nt);
                }
            }
        }
        if (eff_nt) sfence_x86();
    }

    CHEETAH_NOINLINE CodecStatus repair_execute_bary_r1(const PreparedRepairPlan& plan,
                                                        const PreparedRepairPayload& pay,
                                                        uint8_t* const* shards,
                                                        size_t shard_bytes,
                                                        CodecWorkspace& workspace,
                                                        PinnedThreadPool* pool,
                                                        DecodeMode mode) const {
        const uint32_t ed = plan.desc.erased_data_count;
        const uint32_t ep = plan.desc.erased_parity_count;
        const bool need_par = (mode == DecodeMode::RecoverAllErased && ep > 0u);
        if (need_par) {
            const size_t req_ws = ((shard_bytes & size_t{63u}) == 0u)
                                      ? (metadata_scratch_bytes() + slab_bytes_for_tile(64u))
                                      : min_tail_workspace_bytes();
            if (req_ws == kWorkspaceOverflow || workspace.capacity_bytes() < req_ws) {
                return CodecStatus::WorkspaceTooSmall;
            }
            if (!workspace.data() || !is_aligned64_ptr(workspace.data())) {
                return CodecStatus::UnalignedBuffer;
            }
        }
        const size_t strip_cap = (ed <= 4u) ? size_t{4096u} : size_t{2048u};
        const size_t eff_strip =
            std::max<size_t>(64u, std::min(shard_bytes, strip_cap) & ~size_t(63u));
        const bool eff_nt = need_par ? false : effective_nt_for(shard_bytes, pool);
        const size_t num_stripes = shard_bytes / 64u;
        if (!pool || pool->num_threads() <= 1u || num_stripes <= 1u ||
            strategy == ParallelStrategy::SingleThread) {
            run_repair_bary_range_r1(plan, pay, shards, K, ed, eff_strip, eff_nt, 0u, shard_bytes);
        } else {
            if (!r1_pool_dispatch_chunks(
                    pool, num_stripes, [&](const ThreadContext&, size_t sb, size_t se) noexcept {
                        if (sb < se) {
                            run_repair_bary_range_r1(plan, pay, shards, K, ed, eff_strip, eff_nt,
                                                     sb * 64u, (se - sb) * 64u);
                        }
                    })) {
                return CodecStatus::InternalError;
            }
            if (const size_t tail = shard_bytes & size_t{63u}; tail > 0u) {
                run_repair_bary_range_r1(plan, pay, shards, K, ed, eff_strip, eff_nt,
                                         num_stripes * 64u, tail);
            }
        }
        if (need_par) {
            return encode_internal(shards, shards + K, plan.desc.erased_mask.data() + K,
                                   shard_bytes, workspace, pool);
        }
        return CodecStatus::Ok;
    }

    CHEETAH_NOINLINE CodecStatus repair_alg5_tail_64B(const PreparedRepairPlan& plan,
                                                      const PreparedRepairPayload& pay,
                                                      uint8_t* const* shards,
                                                      size_t bulk,
                                                      size_t tail,
                                                      CodecWorkspace& workspace,
                                                      DecodeMode mode) const {
        const size_t sub_cap = metadata_scratch_bytes() + slab_bytes_for_tile(64u);
        uint8_t* pkt_base = workspace.data() + sub_cap;
        auto** pkt_shards = reinterpret_cast<uint8_t**>(
            pkt_base + align64(static_cast<size_t>(N) * size_t{64u}));
        for (uint32_t i = 0u; i < N; ++i) {
            const bool is_erased = (plan.desc.erased_mask[i] != 0u);
            const bool need = !is_erased || (mode == DecodeMode::RecoverAllErased) || (i < K);
            if (!need) {
                pkt_shards[i] = nullptr;
            } else {
                uint8_t* p = pkt_base + static_cast<size_t>(i) * 64u;
                std::memset(p, 0, 64u);
                if (!is_erased) std::memcpy(p, shards[i] + bulk, tail);
                pkt_shards[i] = p;
            }
        }
        R1SubWorkspaceView sub_view(workspace.data(), sub_cap);
        const R1HighAlg5Params prm{
            pay.erased_parent.data(),
            pay.blk0_lam.data(),
            pay.high_blocks.data(),
            pay.erased_items.empty() ? nullptr : pay.erased_items.data(),
            pay.blk0_inside.empty() ? nullptr : pay.blk0_inside.data(),
            pay.blk0_outside.empty() ? nullptr : pay.blk0_outside.data(),
            pay.out_par_idx,
            pay.q, pay.q_dim, pay.v, pay.q_active_lim, pay.last_erased_blk,
            static_cast<uint32_t>(pay.blk0_inside.size()), pay.blk0_inside_out_lim,
            static_cast<uint32_t>(pay.blk0_outside.size()), pay.blk0_outside_out_lim,
            pay.ep_out_bary, pay.can_crop_bulk
        };
        const CodecStatus tst = exec_high_alg5_params(pkt_shards, prm, 64u, sub_view.ws, nullptr);
        if (tst != CodecStatus::Ok) return tst;
        for (uint32_t i = 0u; i < N; ++i) {
            if (plan.desc.erased_mask[i] != 0u &&
                (mode == DecodeMode::RecoverAllErased || i < K)) {
                std::memcpy(shards[i] + bulk, pkt_shards[i], tail);
            }
        }
        return CodecStatus::Ok;
    }

    static constexpr RepairPlanVtable kRepairVtable = {
        &Impl::repair_workspace_bytes,
        &Impl::repair_prepare,
        &Impl::repair_execute,
    };

    CHEETAH_NOINLINE bool try_exec_quotient_oneshot(
    uint8_t* const* shards,
    const uint8_t* erased_mask,
    uint32_t erased_data_cnt,
    uint32_t erased_par_cnt,
    size_t shard_bytes,
    CodecWorkspace& workspace,
    PinnedThreadPool* pool,
    DecodeMode mode,
    CodecStatus& out_status) const {
    if (profile != Regime1Profile::HighRate || has_spillover || has_gl8_conj ||
        M < 32u || K < 96u || block < 32u ||
        erased_data_cnt == 0u || erased_data_cnt > quotient_repair::kMaxQuotientTargets) {
        return false;
    }
    const bool allow_mixed = (mode == DecodeMode::RecoverAllErased && erased_par_cnt > 0u &&
                              (erased_data_cnt + erased_par_cnt) <= quotient_repair::kMaxQuotientTargets);
    if (!(K >= 192u && erased_data_cnt >= 2u) && !allow_mixed) {
        return false;
    }
    quotient_repair::QuotientScratchBuffers qbuf{};
    quotient_repair::QuotientScheduleView qv{};
    if (!quotient_repair::carve_quotient_workspace(
            workspace.data(), workspace.capacity_bytes(), K, 8u, /*need_tw16=*/false, qbuf) ||
        !quotient_repair::build_quotient_schedule_gf8(
            K, M, block, n_par, n_dim, block_dim, erased_mask, erased_data_cnt, erased_par_cnt,
            mode == DecodeMode::RecoverAllErased, subspace_pt.data(), qbuf, qv)) {
        return false;
    }
    auto run_r1_q_range = [&](size_t roff, size_t rlen) noexcept {
        uint8_t* dsts[4] = {
            shards[qv.target_slots[0]],
            (qv.e_target > 1u) ? shards[qv.target_slots[1]] : nullptr,
            (qv.e_target > 2u) ? shards[qv.target_slots[2]] : nullptr,
            (qv.e_target > 3u) ? shards[qv.target_slots[3]] : nullptr,
        };
        const uint8_t* const* s_ro = shards;
        constexpr size_t kQStrip = 4096u;
        for (size_t sub = 0u; sub < rlen; sub += kQStrip) {
            const size_t slen = std::min<size_t>(kQStrip, rlen - sub);
            quotient_strip_gf8_gfni(dsts, qv.e_target, s_ro, qv.dirty_slots, qv.dirty_off,
                                    qv.dirty_cnt, qv.clean_slots, qv.batch_off, qv.batch_cnt,
                                    qv.q_byte_col4, qv.num_batches, roff + sub, slen);
        }
    };
    const size_t num_stripes = shard_bytes / 64u;
    if (!pool || pool->num_threads() <= 1u || num_stripes <= 1u ||
        strategy == ParallelStrategy::SingleThread) {
        run_r1_q_range(0u, shard_bytes);
    } else {
        if (!r1_pool_dispatch_chunks(
                pool, num_stripes,
                [&](const ThreadContext&, size_t sb, size_t se) noexcept {
                    if (sb < se) run_r1_q_range(sb * 64u, (se - sb) * 64u);
                })) {
            out_status = CodecStatus::InternalError;
            return true;
        }
        if (const size_t rtail = shard_bytes & size_t{63u}; rtail > 0u) {
            run_r1_q_range(num_stripes * 64u, rtail);
        }
    }
    if (mode == DecodeMode::RecoverAllErased && erased_par_cnt > 0u && qv.needs_parity_reencode) {
        out_status = encode_internal(shards, shards + K, erased_mask + K, shard_bytes, workspace, pool);
        return true;
    }
    out_status = CodecStatus::Ok;
    return true;
}
};

// ============================================================================
// Public Regime1GF256LCH Wrapper & Factory
// ============================================================================

Regime1GF256LCH::Regime1GF256LCH(const ScheduleConfig& config,
                                 bool use_nt_stores,
                                 Regime1Profile force_profile)
    : cfg_(config), impl_(new (std::nothrow) Impl()) {
    if (!impl_) {
        oom_ = true;
        return;
    }
    if (config.N == 0 || config.K == 0 || config.K > config.N || config.N > kOrder8) {
        impl_.reset();
        return;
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
    // (e.g. basis_vectors[0] == 0 with dim > 0, or dim > 8) fail closed (!init_valid()).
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

    if (!impl_->init(cfg_, use_nt_stores, force_profile)) {
        if (impl_->init_oom) {
            oom_ = true;
        }
        impl_.reset();
        return;
    }
    set_repair_plan_vtable(&Impl::kRepairVtable, impl_.get());
}

bool Regime1GF256LCH::init_valid() const noexcept {
    return impl_ != nullptr;
}

bool Regime1GF256LCH::query_aligned_spillover_u(uint32_t& out_u, bool avx512_only) const noexcept {
#if defined(CHEETAH_INSTANTIATE_AVX512_GFNI)
    if (!avx512_only) return false;
#else
    if (avx512_only) return false;
#endif
    if (!impl_) return false;
    out_u = aligned_spillover_u();
    return true;
}

Regime1GF256LCH::~Regime1GF256LCH() = default;

size_t Regime1GF256LCH::workspace_bytes(size_t shard_bytes) const noexcept {
    if (!impl_) return kWorkspaceOverflow;
    return impl_->required_workspace_bytes(shard_bytes);
}

size_t Regime1GF256LCH::verify_workspace_bytes(size_t shard_bytes) const noexcept {
    if (!impl_) return kWorkspaceOverflow;
    if (cfg_.M == 0u || shard_bytes == 0u) return 0u;
    if (impl_->profile == Regime1Profile::HighRate && cfg_.M == 1u) return 0u;
    const size_t v_tile_cap = compute_verify_tile_cap(
        static_cast<size_t>(cfg_.M), size_t{64u}, static_cast<size_t>(impl_->block));
    const size_t v_tile = std::min(r1_phys_bytes64(shard_bytes), v_tile_cap);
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
    if (!impl_) return CodecStatus::InvalidArguments;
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

CodecStatus Regime1GF256LCH::encode_prevalidated(const uint8_t* const* data_u8,
                                                 const void* const* data_vp,
                                                 uint8_t* const* par_u8,
                                                 void* const* par_vp,
                                                 size_t shard_bytes,
                                                 CodecWorkspace& workspace,
                                                 PinnedThreadPool* pool) const {
    if (!impl_) return CodecStatus::InvalidArguments;
    (void)data_vp;
    (void)par_vp;
    if (cfg_.M == 0u || shard_bytes == 0u) return CodecStatus::Ok;
    if (!data_u8 || !par_u8) return CodecStatus::UnsupportedConfig;
    return impl_->encode_internal(data_u8, par_u8, nullptr, shard_bytes, workspace, pool);
}

CodecStatus Regime1GF256LCH::decode(uint8_t* const* shards,
                                    const uint8_t* erased_mask,
                                    size_t shard_bytes,
                                    CodecWorkspace& workspace,
                                    PinnedThreadPool* pool,
                                    DecodeMode mode) const {
    if (!impl_) return CodecStatus::InvalidArguments;
    if (!shards || !erased_mask) {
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
        }
    }
    return impl_->decode_internal(shards, erased_mask, shard_bytes, workspace, pool, mode);
}

ShardECWireDescriptor Regime1GF256LCH::describe_shard_ec() const noexcept {
    ShardECWireDescriptor d{};
    d.family = ShardECFamily::Regime1GF8LCH;
    if (!impl_) return d;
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
        if (impl_->basis_v[j] != kCantor8[j]) is_std = false;
    }
    d.use_standard_cantor = is_std;
    d.gamma = impl_->gamma;
    d.has_gl8_conj = impl_->has_gl8_conj;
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
    if (!impl_) return CodecStatus::InvalidArguments;
    if (!original_data || !recovery_data) {
        return CodecStatus::InvalidArguments;
    }
    if (cfg_.M == 0u) return CodecStatus::UnsupportedConfig;
    if (shard_bytes == 0u) {
        out_match = true;
        return CodecStatus::Ok;
    }
    if (!prevalidated) {
        for (uint32_t j = 0u; j < cfg_.K; ++j) {
            if (!original_data[j]) return CodecStatus::InvalidArguments;
        }
        for (uint32_t r = 0u; r < cfg_.M; ++r) {
            if (!recovery_data[r]) return CodecStatus::InvalidArguments;
        }
    }
    return impl_->verify_fused_internal(original_data, recovery_data, shard_bytes, workspace, out_match, pool);
}

CodecStatus Regime1GF256LCH::encode_slice_zero_null(const void* const* data_shards,
                                                    size_t byte_offset,
                                                    uint8_t* const* parity_out,
                                                    size_t slice_bytes,
                                                    CodecWorkspace& workspace,
                                                    PinnedThreadPool* pool) const {
    if (!impl_) return CodecStatus::InvalidArguments;
    size_t slice_end = 0u;
    if ((byte_offset & 63u) != 0u || !data_shards || !parity_out ||
        !checked_add_sz(byte_offset, slice_bytes, slice_end)) {
        return CodecStatus::InvalidArguments;
    }
    if (cfg_.M == 0u || slice_bytes == 0u) return CodecStatus::Ok;
    for (uint32_t r = 0u; r < cfg_.M; ++r) {
        if (!parity_out[r]) return CodecStatus::InvalidArguments;
    }
    if (impl_->profile == Regime1Profile::HighRate && cfg_.M == 1u) {
        return impl_->encode_raid5_slice_null_r1(
            data_shards, parity_out[0], slice_bytes, pool, byte_offset, /*allow_nt=*/false);
    }
    const size_t need_ws = ((slice_bytes & size_t{63u}) == 0u)
                               ? (impl_->metadata_scratch_bytes() + impl_->slab_bytes_for_tile(64u))
                               : impl_->min_tail_workspace_bytes();
    if (need_ws == kWorkspaceOverflow || workspace.capacity_bytes() < need_ws) {
        return CodecStatus::WorkspaceTooSmall;
    }
    if (!workspace.data() || !is_aligned64_ptr(workspace.data())) {
        return CodecStatus::UnalignedBuffer;
    }
    CheckedWorkspaceLayout meta_lay(workspace.data(), impl_->metadata_scratch_bytes());
    const uint8_t** data_u8 = meta_lay.alloc_array<const uint8_t*>(cfg_.K);
    if (meta_lay.overflow || (cfg_.K > 0u && !data_u8)) {
        return CodecStatus::WorkspaceTooSmall;
    }
    for (uint32_t j = 0u; j < cfg_.K; ++j) {
        data_u8[j] = static_cast<const uint8_t*>(data_shards[j]);
    }
    return impl_->encode_internal(
        data_u8, parity_out, nullptr, slice_bytes, workspace, pool,
        byte_offset, /*allow_null_data=*/true, /*allow_nt=*/false);
}

bool Regime1GF256LCH::lch_block_fft(uint8_t* slab,
                                    uint32_t block_idx,
                                    size_t stride,
                                    bool inverse,
                                    PinnedThreadPool* pool) const noexcept {
    if (!impl_) return false;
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
        return inverse ? impl_->ifft_slab(slab, T, shift, stride, T, 0u, 1u, nullptr)
                       : impl_->fft_slab(slab, T, shift, stride, T, 0u, 1u, nullptr);
    }
    return pool->dispatch_butterfly_parallel([&](const ThreadContext& ctx) noexcept {
        if (inverse) {
            (void)impl_->ifft_slab(slab, T, shift, stride, T, ctx.global_tid, ctx.num_threads,
                                   ctx.global_barrier);
        } else {
            (void)impl_->fft_slab(slab, T, shift, stride, T, ctx.global_tid, ctx.num_threads,
                                  ctx.global_barrier);
        }
    });
}

bool Regime1GF256LCH::lch_subblock_fft(uint8_t* slab,
                                       uint32_t sub_size,
                                       uint32_t shift,
                                       size_t stride,
                                       bool inverse) const noexcept {
    if (!impl_) return false;
    if (!slab || (stride & 63u) != 0u || stride == 0u || impl_->M == 0u ||
        impl_->profile == Regime1Profile::MidRateFull || impl_->has_gl8_conj) {
        return false;
    }
    const uint32_t T = impl_->block;
    if (sub_size == 0u || (sub_size & (sub_size - 1u)) != 0u || sub_size > T ||
        (shift & (sub_size - 1u)) != 0u ||
        static_cast<uint64_t>(shift) + static_cast<uint64_t>(sub_size) > impl_->n_par) {
        return false;
    }
    if (sub_size <= 1u) return true;
    return inverse ? impl_->ifft_slab(slab, sub_size, shift, stride, sub_size, 0u, 1u, nullptr)
                   : impl_->fft_slab(slab, sub_size, shift, stride, sub_size, 0u, 1u, nullptr);
}

bool Regime1GF256LCH::lch_block_scaled_ifft(uint8_t* dst_slab,
                                            const uint8_t* syn_buf,
                                            size_t syn_row_stride,
                                            uint32_t R,
                                            const uint8_t* lam_par,
                                            size_t dst_stride) const noexcept {
    if (!impl_) return false;
#if defined(CHEETAH_INSTANTIATE_AVX512_GFNI)
    if (!dst_slab || !syn_buf || !lam_par || (dst_stride & 63u) != 0u || dst_stride == 0u ||
        impl_->M == 0u || impl_->profile == Regime1Profile::MidRateFull || impl_->has_gl8_conj ||
        impl_->block != 64u || R > 64u) {
        return false;
    }
    uint8_t top_tw7[7];
    uint8_t leaf_tw7[8u * 7u];
    top_tw7[0] = impl_->stage_tw[5][0];
    top_tw7[1] = impl_->stage_tw[4][0];
    top_tw7[2] = impl_->stage_tw[4][1];
    top_tw7[3] = impl_->stage_tw[3][0];
    top_tw7[4] = impl_->stage_tw[3][1];
    top_tw7[5] = impl_->stage_tw[3][2];
    top_tw7[6] = impl_->stage_tw[3][3];
    for (uint32_t g = 0u; g < 8u; ++g) {
        const uint32_t ss = g * 8u;
        uint8_t* lt = leaf_tw7 + g * 7u;
        lt[0] = impl_->stage_tw[2][ss >> 3u];
        lt[1] = impl_->stage_tw[1][ss >> 2u];
        lt[2] = impl_->stage_tw[1][(ss + 4u) >> 2u];
        lt[3] = impl_->stage_tw[0][ss >> 1u];
        lt[4] = impl_->stage_tw[0][(ss + 2u) >> 1u];
        lt[5] = impl_->stage_tw[0][(ss + 4u) >> 1u];
        lt[6] = impl_->stage_tw[0][(ss + 6u) >> 1u];
    }
    r1_avx512_gfni::gf256_t64_scaled_inv_gfni(
        dst_slab, syn_buf, syn_row_stride, R, lam_par, leaf_tw7, top_tw7, dst_stride, dst_stride);
    return true;
#else
    (void)dst_slab; (void)syn_buf; (void)syn_row_stride; (void)R; (void)lam_par; (void)dst_stride;
    return false;
#endif
}

bool Regime1GF256LCH::lch_block_fft_emit(const uint8_t* src_slab,
                                         uint32_t src_rows,
                                         uint32_t block_idx,
                                         size_t stride,
                                         uint8_t* const* dst_ptrs,
                                         const uint8_t* dst_scales,
                                         uint64_t xor_mask) const noexcept {
    if (!impl_) return false;
#if defined(CHEETAH_INSTANTIATE_AVX512_GFNI)
    if (!src_slab || !dst_ptrs || !dst_scales || (stride & 63u) != 0u || stride == 0u ||
        impl_->M == 0u || impl_->profile == Regime1Profile::MidRateFull || impl_->has_gl8_conj ||
        impl_->block != 64u || static_cast<uint64_t>(block_idx) * 64u >= impl_->n_par) {
        return false;
    }
    const uint32_t shift = block_idx * 64u;
    uint8_t top_tw7[7];
    uint8_t leaf_tw7[8u * 7u];
    top_tw7[0] = impl_->stage_tw[5][shift >> 6u];
    top_tw7[1] = impl_->stage_tw[4][shift >> 5u];
    top_tw7[2] = impl_->stage_tw[4][(shift + 32u) >> 5u];
    top_tw7[3] = impl_->stage_tw[3][shift >> 4u];
    top_tw7[4] = impl_->stage_tw[3][(shift + 16u) >> 4u];
    top_tw7[5] = impl_->stage_tw[3][(shift + 32u) >> 4u];
    top_tw7[6] = impl_->stage_tw[3][(shift + 48u) >> 4u];
    for (uint32_t g = 0u; g < 8u; ++g) {
        const uint32_t ss = shift + g * 8u;
        uint8_t* lt = leaf_tw7 + g * 7u;
        lt[0] = impl_->stage_tw[2][ss >> 3u];
        lt[1] = impl_->stage_tw[1][ss >> 2u];
        lt[2] = impl_->stage_tw[1][(ss + 4u) >> 2u];
        lt[3] = impl_->stage_tw[0][ss >> 1u];
        lt[4] = impl_->stage_tw[0][(ss + 2u) >> 1u];
        lt[5] = impl_->stage_tw[0][(ss + 4u) >> 1u];
        lt[6] = impl_->stage_tw[0][(ss + 6u) >> 1u];
    }
    r1_avx512_gfni::gf256_t64_fwd_emit_gfni(
        src_slab, src_rows, top_tw7, leaf_tw7, stride, stride, dst_ptrs, dst_scales, xor_mask);
    return true;
#else
    (void)src_slab; (void)src_rows; (void)block_idx; (void)stride;
    (void)dst_ptrs; (void)dst_scales; (void)xor_mask;
    return false;
#endif
}

bool Regime1GF256LCH::lch_formal_deriv(uint8_t* slab,
                                       size_t stride,
                                       PinnedThreadPool* pool) const noexcept {
    if (!impl_) return false;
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
        return formal_deriv_parallel_r1(slab, T, stride, impl_->all_unit_deriv,
                                        impl_->deriv_scale.data(), 0u, 1u, nullptr);
    }
    return pool->dispatch_butterfly_parallel([&](const ThreadContext& ctx) noexcept {
        (void)formal_deriv_parallel_r1(slab, T, stride, impl_->all_unit_deriv,
                                       impl_->deriv_scale.data(), ctx.global_tid, ctx.num_threads,
                                       ctx.global_barrier);
    });
}

std::vector<uint8_t> Regime1GF256LCH::systematic_eval_points() const {
    std::vector<uint8_t> pts;
    if (!impl_) return pts;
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

Regime1Profile Regime1GF256LCH::profile() const noexcept { return impl_ ? impl_->profile : Regime1Profile::HighRate; }

bool Regime1GF256LCH::is_unshortened() const noexcept {
    if (!impl_) return false;
    if (cfg_.M == 0 || impl_->profile == Regime1Profile::MidRateFull) return true;
    if (impl_->profile == Regime1Profile::HighRate) {
        return impl_->has_spillover ? (cfg_.N == impl_->n_par)
                                    : ((impl_->block + cfg_.K) == impl_->n_par);
    }
    return impl_->has_spillover ? true : (cfg_.K == impl_->block);
}

uint32_t Regime1GF256LCH::parent_size() const noexcept { return impl_ ? impl_->n_par : 0u; }
uint32_t Regime1GF256LCH::block_size() const noexcept { return impl_ ? impl_->block : 0u; }
uint32_t Regime1GF256LCH::f4_pair_mask() const noexcept { return impl_ ? impl_->f4_mask : 0u; }
bool Regime1GF256LCH::use_nt_stores() const noexcept { return impl_ ? impl_->use_nt_stores : false; }
uint32_t Regime1GF256LCH::aligned_spillover_u() const noexcept { return impl_ ? impl_->aligned_spill_u : 0u; }

bool Regime1GF256LCH::set_aligned_spillover_u(uint32_t u) noexcept {
    if (!impl_) return false;
    if (impl_->profile != Regime1Profile::HighRate || !impl_->has_spillover || impl_->has_gl8_conj) {
        return false;
    }
    const uint32_t T = impl_->block;
    const uint32_t M = impl_->M;
    uint32_t chosen = u;
    if (chosen == 0u) {
        chosen = find_aligned_spillover_u(T, M);
        if (chosen < 2u) {
            impl_->aligned_spill_u = 0u;
            impl_->aligned_spill_a = 0u;
            impl_->aligned_spill_h = 0u;
            impl_->aligned_spill_k = 0u;
            impl_->aligned_spill_b = 0u;
            return false;
        }
    } else {
        if (T < 4u || M >= T || chosen < 2u || chosen > (T >> 1) || (chosen & (chosen - 1u)) != 0u) {
            return false;
        }
        const uint32_t h = T - chosen;
        if (M < h) return false;
        const uint32_t k = M - h;
        if (k != 0u && (k >= chosen || (k & (k - 1u)) != 0u)) return false;
    }
    impl_->aligned_spill_u = chosen;
    impl_->aligned_spill_a = log2_pow2_u32(chosen);
    impl_->aligned_spill_h = T - chosen;
    impl_->aligned_spill_k = M - impl_->aligned_spill_h;
    impl_->aligned_spill_b = (impl_->aligned_spill_k > 0u) ? log2_pow2_u32(impl_->aligned_spill_k) : 0u;
    return true;
}

void Regime1GF256LCH::set_force_cauchy_spillover(bool force_cauchy) noexcept {
    if (!impl_) return;
    if (force_cauchy) {
        impl_->aligned_spill_u = 0u;
        impl_->aligned_spill_a = 0u;
        impl_->aligned_spill_h = 0u;
        impl_->aligned_spill_k = 0u;
        impl_->aligned_spill_b = 0u;
    } else {
        (void)set_aligned_spillover_u(0u);
    }
}

#if defined(CHEETAH_INSTANTIATE_AVX512_GFNI)
}  // namespace avx512_backend

std::unique_ptr<IErasureCodec> make_regime1_codec_avx512(const ScheduleConfig& config, bool* out_oom) {
    if (out_oom) *out_oom = false;
    std::unique_ptr<avx512_backend::Regime1GF256LCH> codec(
        new (std::nothrow) avx512_backend::Regime1GF256LCH(config));
    if (!codec) {
        if (out_oom) *out_oom = true;
        return nullptr;
    }
    if (!codec->init_valid()) {
        if (out_oom && codec->init_oom()) *out_oom = true;
        return nullptr;
    }
    return codec;
}

std::unique_ptr<IErasureCodec> make_regime1_codec_avx512_with_spill(
    const ScheduleConfig& config,
    bool force_cauchy_spillover,
    uint32_t aligned_u_override) {
    std::unique_ptr<avx512_backend::Regime1GF256LCH> codec(
        new (std::nothrow) avx512_backend::Regime1GF256LCH(config));
    if (!codec || !codec->init_valid()) return nullptr;
    if (force_cauchy_spillover) {
        codec->set_force_cauchy_spillover(true);
    } else if (aligned_u_override != 0u) {
        if (!codec->set_aligned_spillover_u(aligned_u_override)) return nullptr;
    }
    return codec;
}

bool query_regime1_avx512_aligned_spillover_u(const IErasureCodec* codec,
                                              uint32_t& out_u) noexcept {
    return codec != nullptr && codec->query_aligned_spillover_u(out_u, /*avx512_only=*/true);
}
#else
std::unique_ptr<IErasureCodec> make_regime1_codec(const ScheduleConfig& config, bool* out_oom) {
    if (out_oom) *out_oom = false;
    std::unique_ptr<Regime1GF256LCH> codec(new (std::nothrow) Regime1GF256LCH(config));
    if (!codec) {
        if (out_oom) *out_oom = true;
        return nullptr;
    }
    if (!codec->init_valid()) {
        if (out_oom && codec->init_oom()) *out_oom = true;
        return nullptr;
    }
    return codec;
}

std::unique_ptr<IErasureCodec> make_regime1_codec_with_spill(
    const ScheduleConfig& config,
    bool force_cauchy_spillover,
    uint32_t aligned_u_override) {
    std::unique_ptr<Regime1GF256LCH> codec(new (std::nothrow) Regime1GF256LCH(config));
    if (!codec || !codec->init_valid()) return nullptr;
    if (force_cauchy_spillover) {
        codec->set_force_cauchy_spillover(true);
    } else if (aligned_u_override != 0u) {
        if (!codec->set_aligned_spillover_u(aligned_u_override)) return nullptr;
    }
    return codec;
}

bool query_regime1_aligned_spillover_u(const IErasureCodec* codec, uint32_t& out_u) noexcept {
    return codec != nullptr && codec->query_aligned_spillover_u(out_u, /*avx512_only=*/false);
}
#endif

}  // namespace cheetah_core

#endif  // defined(__x86_64__) || defined(_M_X64)
