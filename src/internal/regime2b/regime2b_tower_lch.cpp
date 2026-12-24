#if defined(__x86_64__) || defined(_M_X64)

#include "core/regime2b_tower_lch.hpp"
#include "core/nothrow_vec.hpp"
#include "core/shard_layout.hpp"
#include "core/quotient_repair.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstring>
#if defined(_MSC_VER) && !defined(__clang__)
# include <xmmintrin.h>
#endif
#include "regime0/regime0_kernels_gfni.hpp"
#include "regime2b_kernels_gfni.hpp"
#include "shard_ec/shard_ec_kernels.hpp"
#include <mutex>
#include <stdexcept>
#include <vector>

namespace cheetah_core {

#if defined(CHEETAH_INSTANTIATE_AVX512_GFNI)
namespace r2b_avx512_detail {
using namespace cheetah_core::r2b_avx512_gfni;
#else
namespace {
using namespace cheetah_core::r2b_gfni;
#endif

struct R2bDirectByteCmpSec {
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
inline constexpr R2bDirectByteCmpSec kR2bDirectByteCmpSec{};
#define CHEETAH_R2B_SEC_KERNELS() kR2bDirectByteCmpSec

template <typename Fn>
CHEETAH_NOINLINE void r2b_invoke_1t_range(const Fn& fn, size_t off, size_t len) {
    fn(off, len);
}

template <typename TileFn>
CHEETAH_NOINLINE void r2b_invoke_1t_tiles(const TileFn& tile_fn,
                                          uint8_t* slab_base,
                                          size_t bulk_bytes,
                                          size_t tile,
                                          size_t num_tiles) noexcept {
    for (size_t t = 0u; t < num_tiles; ++t) {
        const size_t off = t * tile;
        const size_t len = std::min(tile, bulk_bytes - off);
        (void)tile_fn(slab_base, off, len, 0u, 1u, nullptr,
                      static_cast<const ShardTailLayout*>(nullptr));
    }
}

template <typename TileFn>
[[nodiscard]] CHEETAH_NOINLINE bool r2b_invoke_tail_tile(
    const TileFn& tile_fn,
    uint8_t* slab_base,
    size_t bulk_bytes,
    size_t tail_bytes,
    bool use_planar,
    PinnedThreadPool* pool = nullptr,
    ParallelStrategy strategy = ParallelStrategy::SingleThread,
    size_t rows_for_mt = 0u) noexcept {
    if (tail_bytes > 0u) {
        const ShardTailLayout tl = make_shard_tail_layout(tail_bytes, uint8_t{2u}, uint8_t{64u}, use_planar);
        if (pool != nullptr && pool->num_threads() > 1u &&
            strategy != ParallelStrategy::SingleThread && rows_for_mt >= size_t{128u}) {
            return pool->dispatch_butterfly_parallel([&](const ThreadContext& ctx) noexcept {
                (void)tile_fn(slab_base, bulk_bytes, size_t{64u},
                              ctx.global_tid, ctx.num_threads, ctx.global_barrier, &tl);
            });
        }
        return tile_fn(slab_base, bulk_bytes, size_t{64u}, 0u, 1u, nullptr, &tl);
    }
    return true;
}

template <typename Fn>
[[nodiscard]] CHEETAH_NOINLINE bool r2b_pool_dispatch_chunks(PinnedThreadPool* pool,
                                                             size_t num_chunks,
                                                             const Fn& fn) noexcept {
    return pool->dispatch_shard_chunk_parallel(
        num_chunks, [&fn](const ThreadContext& ctx, size_t sb, size_t se) noexcept {
            fn(ctx, sb, se);
        });
}

template <typename Fn>
[[nodiscard]] CHEETAH_NOINLINE bool r2b_pool_dispatch_butterfly(PinnedThreadPool* pool,
                                                                const Fn& fn) noexcept {
    return pool->dispatch_butterfly_parallel([&fn](const ThreadContext& ctx) noexcept {
        fn(ctx);
    });
}

template <typename Fn>
[[nodiscard]] CHEETAH_NOINLINE bool r2b_pool_dispatch_2d(PinnedThreadPool* pool,
                                                         size_t num_tiles,
                                                         const Fn& fn) noexcept {
    return pool->dispatch_2d_ccd_hybrid(
        num_tiles, [&fn](const ThreadContext& ctx, size_t tb, size_t te) noexcept {
            fn(ctx, tb, te);
        });
}

inline bool r2b16_is_aligned64(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & uintptr_t{63u}) == 0u;
}

inline bool r2b16_all_dsts_aligned64(uint8_t* const* dsts,
                                     uint32_t count,
                                     size_t off,
                                     uint8_t wmask = 0xFFu) noexcept {
    for (uint32_t i = 0u; i < count; ++i) {
        if (((wmask >> i) & 1u) == 0u) continue;
        if (dsts[i] != nullptr && !r2b16_is_aligned64(dsts[i] + off)) {
            return false;
        }
    }
    return true;
}

inline size_t r2b16_phys_bytes64(size_t shard_bytes) noexcept {
    if (shard_bytes == 0u) return 0u;
    return (shard_bytes <= (std::numeric_limits<size_t>::max() - size_t{63u}))
               ? std::max<size_t>(size_t{64u}, (shard_bytes + size_t{63u}) & ~size_t{63u})
               : (shard_bytes & ~size_t{63u});
}

CHEETAH_NOINLINE_NOVEC void r2b16_raid5_xor_batch_tail(uint8_t* dst,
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
    if (!first_batch) std::memcpy(dst_pkt, dst + tail_off, tail);
    for (uint32_t jb = 0u; jb < cnt; jb += 8u) {
        const uint32_t jcnt = std::min<uint32_t>(8u, cnt - jb);
        for (uint32_t u = 0u; u < jcnt; ++u) {
            std::memcpy(src_pkts[u], srcs[jb + u] + tail_off, tail);
        }
        raid5_xor_batch_avx2(dst_pkt, sp, jcnt, 0u, 64u, first_batch && (jb == 0u), false);
    }
    std::memcpy(dst + tail_off, dst_pkt, tail);
}

inline void r2b16_raid5_xor_batch(uint8_t* dst,
                                  const uint8_t* const* srcs,
                                  uint32_t cnt,
                                  size_t off,
                                  size_t len,
                                  bool first_batch,
                                  bool nt_store) noexcept {
    const size_t bulk = len & ~size_t{63u};
    if (bulk > 0u) [[likely]] {
        const bool eff_nt = nt_store && r2b16_is_aligned64(dst + off);
        raid5_xor_batch_avx2(dst, srcs, cnt, off, bulk, first_batch, eff_nt);
    }
    if (const size_t tail = len & size_t{63u}; tail > 0u) [[unlikely]] {
        r2b16_raid5_xor_batch_tail(dst, srcs, cnt, off + bulk, tail, first_batch);
    }
}

struct R2bPtrSlice {
    const uint8_t* const* u8 = nullptr;
    const void* const* vp = nullptr;
    uint32_t offset = 0u;

    inline const uint8_t* get(uint32_t idx) const noexcept {
        return u8 ? u8[offset + idx] : static_cast<const uint8_t*>(vp[offset + idx]);
    }
    inline R2bPtrSlice sub(uint32_t delta) const noexcept {
        return R2bPtrSlice{u8, vp, offset + delta};
    }
};

constexpr size_t kMinTileBytes = 64;
constexpr size_t kDefaultChunkBytes = 4096;
constexpr uint32_t kOrder16 = 65536;
constexpr uint32_t kModulus16 = 65535;
constexpr uint32_t kMaxBaryE = 16u;
constexpr uint32_t kSpilloverCauchyMaxD = 32u;
constexpr uint64_t kSpilloverCauchyMaxEntries = 131072ull;
using cheetah_core::kCantor8;

enum class SpilloverMode : uint8_t {
    None = 0,
    Cauchy = 1,
    MiniLCH = 2,
};

inline uint32_t next_pow2_u32(uint32_t x) noexcept {
    if (x <= 1u) return 1u;
    return uint32_t{1} << (32u - static_cast<uint32_t>(std::countl_zero(x - 1u)));
}

inline uint32_t log2_pow2_u32(uint32_t x) noexcept {
    // Use countl_zero (bsr 0f bd) rather than countr_zero so -mtune=znver5 never emits tzcnt (f3 0f bc).
    return (x <= 1u) ? 0u : (31u - static_cast<uint32_t>(std::countl_zero(x)));
}

inline size_t align64(size_t x) noexcept {
    return (x + 63u) & ~size_t(63u);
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

inline void fwht_mod_65535(uint16_t* data, uint32_t n) noexcept {
    if (n <= 1u) return;
    fwht_mod_65535_avx2(data, n);
}


const TowerLogExpTables* get_tower_log_exp_tables(uint8_t alpha) {
    return get_shared_tower_log_exp_tables(alpha);
}

[[nodiscard]] CHEETAH_NOINLINE bool barrier_sync_r2b(SpinBarrier* bar) noexcept {
    return (bar == nullptr) || bar->try_arrive_and_wait();
}

// ============================================================================

[[nodiscard]] bool formal_deriv_parallel_r2b(uint8_t* slab,
                               uint32_t n,
                               size_t stride,
                               bool all_unit_deriv,
                               const TowerTwiddle* deriv_tw,
                               uint32_t lt,
                               uint32_t ts,
                               SpinBarrier* bar) noexcept {
    if (n == 0u) return true;
    if (n == 1u) {
        if (lt == 0u) std::memset(slab, 0, stride);
        if (ts > 1u && !barrier_sync_r2b(bar)) return false;
        return true;
    }
    if (ts <= 1u || !bar) {
        if (all_unit_deriv) {
            formal_deriv_cantor_range_avx2(slab, n, stride, 0, stride);
        } else {
            for (uint32_t r = 0; r < n; ++r) {
                formal_deriv_general_row_gfni(slab, r, n, stride, 0, stride, deriv_tw);
            }
        }
        return true;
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
        if (!barrier_sync_r2b(bar)) return false;
        return true;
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
        if (!barrier_sync_r2b(bar)) return false;
    }
    if (lt == 0) {
        std::memset(slab + static_cast<size_t>(n - 1u) * stride, 0, stride);
    }
    if (!barrier_sync_r2b(bar)) return false;
    return true;
}

// ============================================================================
// Basis Helpers & Canonical PhiLCH16 Config Builder
// ============================================================================

inline LCHProfile choose_profile_auto(uint32_t K, uint32_t R, uint32_t /*capacity*/) noexcept {
    // Stage-3 #1: 100% Zero-MidRateFull! HighRate (R <= K) or Dual LowRate (K < R),
    // with Spillover Block-0 Interpolation whenever next_pow2(T + bulk) > capacity.
    return (R <= K) ? LCHProfile::HighRate : LCHProfile::LowRate;
}

}  // namespace

#if defined(CHEETAH_INSTANTIATE_AVX512_GFNI)
using namespace r2b_avx512_detail;
#endif

#if !defined(CHEETAH_INSTANTIATE_AVX512_GFNI)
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
#endif  // !defined(CHEETAH_INSTANTIATE_AVX512_GFNI)

#if defined(CHEETAH_INSTANTIATE_AVX512_GFNI)
namespace avx512_backend {
#endif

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
    uint8_t nt_policy = 0u;
    bool has_gl8_conj = false;
    uint64_t gl8_fwd = kGF256AffineIdentity;
    uint64_t gl8_inv = kGF256AffineIdentity;

    uint32_t n_par = 1;
    uint32_t n_dim = 0;
    uint32_t block = 1;
    uint32_t block_dim = 0;
    LCHProfile profile = LCHProfile::HighRate;

    // Stage-3 #1: Spillover Block-0 Interpolation state (HighRate & Dual LowRate)
    bool has_spillover = false;
    SpilloverMode spill_mode = SpilloverMode::None;
    uint32_t bulk_k = 0;
    uint32_t bulk_r = 0;
    uint32_t spill = 0;
    uint32_t spill_d = 0;
    NothrowVec<TowerTwiddle> spill_cauchy_tw;
    NothrowVec<TowerTwiddle> spill_mini_lam_surv_tw;
    NothrowVec<TowerTwiddle> spill_mini_inv_lam_d_tw;

    uint32_t chunk_bytes = 4096;
    uint32_t num_threads_hint = 1;
    uint32_t hw_num_ccds = 1;
    size_t hw_l2_bytes = size_t{1024u} * 1024u;
    size_t hw_l3_bytes_per_ccd = size_t{32u} * 1024u * 1024u;
    ParallelStrategy strategy = ParallelStrategy::ShardChunkParallel;
    uint8_t unroll = 2;
    size_t pf_bytes = 0;
    std::array<StageRadix, 16> stage_radices{};

    bool oom = false;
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
    std::array<uint16_t, 16> s_gamma{};
    std::array<std::array<uint16_t, 16>, 16> s_basis{};
    std::array<uint8_t, 15> f4_omega{};
    std::array<uint8_t, 256> alpha_mul_tbl{};

    // Per-stage pre-folded twiddles indexed by (shift + blk) >> (st + 1).
    std::array<NothrowVec<TowerTwiddle>, 16> stage_tw;
    std::array<NothrowVec<uint16_t>, 16> stage_tw_raw;
    uint32_t full_subfield_stages = 0;
    uint16_t subfield_stage_mask = 0;
    bool pure_gf8_lo256 = false;
    bool pure_gf8_st2_lo1024 = false;

    // Evaluation points & active-parent / coset FWHT locator kernels (100% immutable after init!).
    NothrowVec<uint16_t> omega_pt;
    NothrowVec<uint16_t> subspace_pt;
    NothrowVec<uint16_t> subspace_log;
    NothrowVec<uint16_t> active_walsh_kernel;
    // Cached size-2^tau FWHT kernels at offset 2^tau for tau = 4..n_dim-1 (incl. block0 kernel!).
    NothrowVec<uint16_t> sub_walsh_kernels;
    // Precomputed size-32 full-coset closed-form log kernel & its FWHT (<= 2048 entries = 4 KiB).
    NothrowVec<uint16_t> coset32_phi_log;
    NothrowVec<uint16_t> coset32_phi_walsh;
    // Precomputed barycentric log weights for O(e*K) direct 1..16-loss repair (zero FWHT!).
    NothrowVec<uint16_t> bary_w_logs;

    // Cached encode locator for MidRateFull (zero FWHT on encode!).
    NothrowVec<TowerTwiddle> mid_enc_lam_tw;
    NothrowVec<TowerTwiddle> mid_enc_inv_lamd_tw;

    inline TowerTwiddle make_tower_twiddle_fast(uint16_t w) const noexcept {
        const uint8_t w0 = tower_lo(w);
        const uint8_t w1 = tower_hi(w);
        const uint8_t k1 = alpha_mul_tbl[w1];
        const uint8_t k2 = static_cast<uint8_t>(w0 ^ w1);
        if (w0 > 1u && w1 != 0u && k1 != 1u && k2 > 1u) {
            return TowerTwiddle{w0, k1, k2, TwiddleKind::General};
        }
        return TowerTwiddle{w0, k1, k2, classify_tower_twiddle(w0, w1, k1)};
    }

    inline uint32_t coord_of_shard(uint32_t s) const noexcept {
        if (profile == LCHProfile::HighRate) {
            if (s < K) {
                return (!has_spillover || s < bulk_k) ? (block + s) : (M + (s - bulk_k));
            }
            return s - K;
        }
        if (profile == LCHProfile::LowRate) {
            if (s < K) return s;
            const uint32_t r = s - K;
            return (!has_spillover || r < bulk_r) ? (block + r) : (K + (r - bulk_r));
        }
        return s;
    }

    inline bool has_zero_punctured() const noexcept {
        if (M == 0u) return false;
        if (profile == LCHProfile::HighRate) {
            return has_spillover || (M == block);
        }
        if (profile == LCHProfile::LowRate) {
            return has_spillover ? (N == n_par) : ((block + M) == n_par);
        }
        return (N == n_par) && (M >= 2u);
    }

    inline bool single_bulk_no_tmp() const noexcept {
        return profile == LCHProfile::HighRate && !has_spillover && K <= block &&
               use_planar && !has_gl8_conj;
    }

    inline bool should_use_direct_bary(uint32_t e_d) const noexcept {
        if (!use_planar || has_gl8_conj || bary_w_logs.empty()) return false;
        if (e_d == 0u || e_d > kMaxBaryE || K < 2u || M < 2u) return false;
        const uint32_t T_eff = block;
        const uint32_t nb = std::max<uint32_t>(1u, n_par / T_eff);
        const uint32_t t_bits = std::max<uint32_t>(1u, log2_pow2_u32(T_eff));
        return static_cast<uint64_t>(e_d) * static_cast<uint64_t>(K) <=
               static_cast<uint64_t>(nb) * static_cast<uint64_t>(T_eff) * static_cast<uint64_t>(t_bits);
    }

    // One-shot decode crossover:
    //  1. HighRate zero-spillover CroppedLch scales as O(K * log2(q)) in 1 pass vs ceil(e_d / 4) passes
    //     of O(e_d * K) direct barycentric (eliminating the e = 8..16 cliff on one-shot decode while
    //     keeping PreparedRepairPlan's 0 B workspace contract intact in should_use_direct_bary!).
    //  2. When bytes-per-thread < 256 (small shards or high thread count on small/medium shards),
    //     single-threaded O(e_d * K) barycentric twiddle setup loses to Alg 5 + Coset-Partitioned FWHT.
    inline bool should_use_direct_bary_oneshot(uint32_t e_d,
                                               uint32_t e_p,
                                               size_t shard_bytes,
                                               PinnedThreadPool* pool) const noexcept {
        if (!should_use_direct_bary(e_d)) return false;
        const uint32_t T_eff = block;
        const uint32_t nb = std::max<uint32_t>(1u, n_par / T_eff);
        if (profile == LCHProfile::HighRate && !has_spillover && gamma == 0u &&
            e_d > 4u && T_eff >= 16u && next_pow2_u32(e_d + e_p) < T_eff) {
            const uint32_t q_bits = std::max<uint32_t>(1u, log2_pow2_u32(next_pow2_u32(e_d)));
            if (static_cast<uint64_t>(e_d) * static_cast<uint64_t>(K) >
                static_cast<uint64_t>(nb) * static_cast<uint64_t>(T_eff) * static_cast<uint64_t>(q_bits)) {
                return false;
            }
        }
        const uint32_t nt = (pool && pool->num_threads() > 1u &&
                             strategy != ParallelStrategy::SingleThread)
            ? static_cast<uint32_t>(pool->num_threads()) : 1u;
        const size_t max_tiles = std::max<size_t>(1u, shard_bytes / 64u);
        const size_t eff_t = std::min<size_t>(static_cast<size_t>(nt), max_tiles);
        const size_t bpt = shard_bytes / eff_t;
        if (bpt >= 256u) return true;
        const uint32_t t_bits = std::max<uint32_t>(1u, log2_pow2_u32(T_eff));
        return static_cast<uint64_t>(e_d) * static_cast<uint64_t>(K) * 4ull <=
               static_cast<uint64_t>(nb) * static_cast<uint64_t>(T_eff) *
               static_cast<uint64_t>(t_bits) * (1ull + static_cast<uint64_t>(bpt >> 6u));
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

    CHEETAH_NOINLINE_NOVEC bool init(
        const ScheduleConfig& cfg, bool nt_stores, LCHProfile force_profile) {
        N = cfg.N;
        K = cfg.K;
        M = cfg.N - cfg.K;
        alpha = cfg.basis.tower_alpha;
        if (!gf65536_is_valid_alpha(alpha)) {
            return false;
        }
        if (cfg.basis.affine_shift > 0xFFFFu) {
            return false;
        }
        gamma = static_cast<uint16_t>(cfg.basis.affine_shift);
        use_planar = cfg.use_planar_layout;
        use_nt_stores = nt_stores;
        nt_policy = cfg.nt_policy;
        chunk_bytes = static_cast<uint32_t>(clamp_tile_bytes(cfg.chunk_bytes));
        num_threads_hint = std::max<uint32_t>(1u, cfg.num_threads);
        strategy = cfg.parallel_strategy;
        // Capture hardware topology once at plan creation (ZERO lazy allocs in hot/noexcept paths!).
        {
            const auto topo = discover_topology();
            hw_num_ccds = std::max<uint32_t>(1u, static_cast<uint32_t>(topo.num_ccds));
            hw_l2_bytes = (topo.caches.l2_bytes >= (256ULL << 10)) ? topo.caches.l2_bytes
                                                                   : (1024ULL << 10);
            hw_l3_bytes_per_ccd = (topo.caches.l3_bytes_per_ccd >= (1ULL << 20))
                                      ? topo.caches.l3_bytes_per_ccd
                                      : (32ULL << 20);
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
            return false;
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
                    return false;
                }
                const uint16_t v16 = static_cast<uint16_t>(raw_v);
                if (!try_insert(v16)) {
                    return false;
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
                return false;
            }
            b[j] = bj;
            b_inv[j] = tower_inv(bj, alpha);
            c[j] = c_cur;
            deriv_scale[j] = tower_mul(c_cur, b_inv[j], alpha);
            deriv_tw[j] = make_tower_twiddle(deriv_scale[j], alpha);
            c_cur = tower_mul(c_cur, bj, alpha);
        }
        c[16] = c_cur;

        for (uint32_t x = 0; x < 256u; ++x) {
            alpha_mul_tbl[x] = gf256_mul(alpha, static_cast<uint8_t>(x));
        }
        for (uint32_t j = 0; j < 16; ++j) {
            sbar_gamma[j] = eval_s_bar(j, gamma);
            s_gamma[j] = eval_s(j, gamma);
            for (uint32_t k = 0; k < 16; ++k) {
                sbar_basis[j][k] = eval_s_bar(j, basis_v[k]);
                s_basis[j][k] = eval_s(j, basis_v[k]);
            }
        }
        for (uint32_t j = 0; j < 15; ++j) {
            const uint16_t om = sbar_basis[j][j + 1];
            f4_omega[j] = (om == kF4_W || om == kF4_W2) ? static_cast<uint8_t>(om) : uint8_t{0};
        }

        // Select Zero-MidRateFull layout (HighRate / Dual LowRate + Spillover Block-0),
        // while keeping explicit legacy force_profile == MidRateFull intact.
        has_spillover = false;
        spill_mode = SpilloverMode::None;
        bulk_k = K;
        bulk_r = M;
        spill = 0;
        spill_d = 0;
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
                if (block > kOrder16 / 2u) {
                    return false;
                }
                const uint64_t need = static_cast<uint64_t>(block) + static_cast<uint64_t>(K);
                n_par = (need <= kOrder16) ? next_pow2_u32(static_cast<uint32_t>(need)) : kOrder16;
                bulk_k = std::min<uint32_t>(K, n_par - block);
                spill = K - bulk_k;
                spill_d = block - M;
                has_spillover = (spill > 0u);
            } else if (profile == LCHProfile::LowRate) {
                block = next_pow2_u32(K);
                if (block > kOrder16 / 2u) {
                    return false;
                }
                const uint64_t need = static_cast<uint64_t>(block) + static_cast<uint64_t>(M);
                n_par = (need <= kOrder16) ? next_pow2_u32(static_cast<uint32_t>(need)) : kOrder16;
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
        if (!subspace_pt.try_assign(n_par, 0) || !omega_pt.try_assign(n_par, gamma)) {
            oom = true;
            return false;
        }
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
        subfield_stage_mask = 0;
        for (uint32_t st = 0; st < n_dim; ++st) {
            const uint32_t num_cosets = n_par >> (st + 1u);
            if (!stage_tw[st].try_resize(num_cosets) || !stage_tw_raw[st].try_resize(num_cosets)) {
                oom = true;
                return false;
            }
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
                stage_tw[st][i] = make_tower_twiddle_fast(raw);
            }
            if (all_sub) {
                ++full_subfield_stages;
                subfield_stage_mask |= static_cast<uint16_t>(uint16_t{1u} << st);
            }
        }
        {
            bool ok_gf8 = (gamma == 0u && all_unit_deriv);
            const uint32_t lim_st = std::min<uint32_t>(n_dim, 8u);
            const uint32_t lim_pts = std::min<uint32_t>(n_par, 256u);
            for (uint32_t st = 0u; st < lim_st && ok_gf8; ++st) {
                const uint32_t lim_c = lim_pts >> (st + 1u);
                for (uint32_t i = 0u; i < lim_c; ++i) {
                    if (tower_hi(stage_tw_raw[st][i]) != 0u) {
                        ok_gf8 = false;
                        break;
                    }
                }
            }
            pure_gf8_lo256 = ok_gf8;
            bool ok_gf8_1024 = (gamma == 0u && all_unit_deriv && n_dim >= 7u);
            const uint32_t lim_st2 = std::min<uint32_t>(n_dim, 10u);
            const uint32_t lim_pts2 = std::min<uint32_t>(n_par, 1024u);
            for (uint32_t st = 2u; st < lim_st2 && ok_gf8_1024; ++st) {
                const uint32_t lim_c = lim_pts2 >> (st + 1u);
                for (uint32_t i = 0u; i < lim_c; ++i) {
                    if (tower_hi(stage_tw_raw[st][i]) != 0u) {
                        ok_gf8_1024 = false;
                        break;
                    }
                }
            }
            pure_gf8_st2_lo1024 = ok_gf8_1024;
        }

        // Cache lock-free pointer to per-alpha log/exp tables & build active-parent + coset FWHT kernels.
        log_exp = get_tower_log_exp_tables(alpha);
        if (!log_exp) {
            oom = true;
            return false;
        }
        if (M > 0 && !(profile == LCHProfile::HighRate && M == 1u)) {
            if (!subspace_log.try_resize(n_par) || !active_walsh_kernel.try_resize(n_par)) {
                oom = true;
                return false;
            }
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

            // Precompute immutable sub-domain FWHT kernels (incl. block0_walsh_kernel at offset `block`!).
            if (n_par >= 32u) {
                if (!sub_walsh_kernels.try_assign(n_par, 0)) {
                    oom = true;
                    return false;
                }
                for (uint32_t sz = 16u; sz < n_par; sz <<= 1) {
                    uint16_t* ker = sub_walsh_kernels.data() + sz;
                    ker[0] = 0;
                    for (uint32_t i = 1u; i < sz; ++i) ker[i] = subspace_log[i];
                    fwht_mod_65535(ker, sz);
                    const uint16_t inv_sz = static_cast<uint16_t>((kOrder16 / sz) % kModulus16);
                    for (uint32_t i = 0u; i < sz; ++i) ker[i] = mul_mod_65535(ker[i], inv_sz);
                }
            }

            // Precompute size-32 full-coset closed-form log table & FWHT kernel (<= 2048 entries = 4 KiB).
            // Exact derivative at d=0: phi_5(0) = log(c_5) = log(s_5'(0));
            // for d>0: phi_5(d) = log(s_5(subspace_pt[d * 32])).
            if (n_par >= 64u) {
                const uint32_t c32 = n_par >> 5u;
                const uint32_t c32_dim = n_dim - 5u;
                NothrowVec<uint16_t> s5_vals;
                if (!s5_vals.try_assign(c32, 0) ||
                    !coset32_phi_log.try_resize(c32) ||
                    !coset32_phi_walsh.try_resize(c32)) {
                    oom = true;
                    return false;
                }
                for (uint32_t bit = 0; bit < c32_dim; ++bit) {
                    const uint32_t w = uint32_t{1} << bit;
                    const uint16_t delta = s_basis[5][5u + bit];
                    for (uint32_t i = 0; i < w; ++i) {
                        s5_vals[i + w] = static_cast<uint16_t>(s5_vals[i] ^ delta);
                    }
                }
                coset32_phi_log[0] = log_exp->log_tbl[c[5]];
                coset32_phi_walsh[0] = coset32_phi_log[0];
                for (uint32_t d = 1u; d < c32; ++d) {
                    const uint16_t lg = log_exp->log_tbl[s5_vals[d]];
                    coset32_phi_log[d] = lg;
                    coset32_phi_walsh[d] = lg;
                }
                fwht_mod_65535(coset32_phi_walsh.data(), c32);
                const uint16_t inv_c = static_cast<uint16_t>((kOrder16 / c32) % kModulus16);
                for (uint32_t i = 0u; i < c32; ++i) {
                    coset32_phi_walsh[i] = mul_mod_65535(coset32_phi_walsh[i], inv_c);
                }
            }

            // Precompute exact generalized-RS barycentric weights W'(data) / W(parity) once!
            // W(X) = prod_{c in D_full} (X - x_c) across all 4 profiles (incl. Spillover!).
            NothrowVec<uint8_t> bmask;
            if (!bary_w_logs.try_assign(n_par, 0) || !bmask.try_assign(n_par, 0)) {
                oom = true;
                return false;
            }
            if (profile == LCHProfile::HighRate) {
                const uint32_t start = has_spillover ? M : block;
                for (uint32_t i = start; i < n_par; ++i) bmask[i] = 1;
            } else if (profile == LCHProfile::LowRate) {
                const uint32_t end = has_spillover ? K : block;
                for (uint32_t i = 0; i < end; ++i) bmask[i] = 1;
            } else {
                for (uint32_t i = 0; i < K; ++i) bmask[i] = 1;
            }
            eval_locator_logs(bmask.data(), bary_w_logs.data());
        }

        // Precompute static Spillover Block-0 Interpolation tables (Cauchy or Mini-LCH).
        if (M > 0 && has_spillover) {
            if (!init_spillover_static()) return false;
        }

        // Precompute fixed MidRateFull encode locator once (zero FWHT per encode()!).
        if (M > 0 && profile == LCHProfile::MidRateFull) {
            NothrowVec<uint8_t> enc_erased;
            NothrowVec<uint16_t> loc_logs;
            if (!enc_erased.try_assign(n_par, 0) ||
                !loc_logs.try_assign(n_par, 0) ||
                !mid_enc_lam_tw.try_resize(K) ||
                !mid_enc_inv_lamd_tw.try_resize(M)) {
                oom = true;
                return false;
            }
            for (uint32_t i = K; i < n_par; ++i) enc_erased[i] = 1;
            eval_locator_logs(enc_erased.data(), loc_logs.data());
            for (uint32_t i = 0; i < K; ++i) {
                mid_enc_lam_tw[i] = make_tower_twiddle(log_exp->exp_tbl[loc_logs[i]], alpha);
            }
            for (uint32_t r = 0; r < M; ++r) {
                const uint32_t lg = loc_logs[K + r];
                const uint16_t inv_ld = log_exp->exp_tbl[kModulus16 - lg];
                mid_enc_inv_lamd_tw[r] = make_tower_twiddle(inv_ld, alpha);
            }
        }
            return true;
    }

    // Tang-Han-Chen (arXiv:2611.39008) O(2^m log 2^tau) Coset-Partitioned Polynomial Bridge:
    //   1. Compute Lambda(omega_u) on Coset 0 (size B = 2^tau >= |E|, B <= 512) via vectorized XOR-log sum.
    //   2. Interpolate hat_Lambda(X) = Lambda(X) ^ lead_s * s_tau(X ^ gamma) (deg < B) via size-B LCH-IFFT.
    //   3. Compute formal derivative Lambda'(X) in novel basis (+ c[tau] if lead_s).
    //   4. Evaluate Lambda on required cosets (Block 0 only in HighRate, or all C cosets) & Lambda' on dirty
    //      cosets via 32-coset-wide VEX GFNI LCH-FFT (0 hot-path heap allocs, < 7 KiB stack frame!).
    CHEETAH_NOINLINE_NOVEC void eval_locator_logs_poly_bridge(
        const uint8_t* erased_parent,
        uint32_t total_e,
        uint16_t* locator_logs,
        bool highrate_sparse_out,
        uint8_t* poly_scratch,
        size_t poly_scratch_bytes) const noexcept {
        uint32_t er_idx[512];
        uint32_t er_k = 0u;
        for (uint32_t i = 0u; i < n_par && er_k < total_e; ++i) {
            if (erased_parent[i] != 0u) er_idx[er_k++] = i;
        }
        const uint32_t B = std::max<uint32_t>(16u, next_pow2_u32(total_e));
        const uint32_t tau = log2_pow2_u32(B);
        const uint32_t C = n_par >> tau;
        const bool lead_s = (total_e == B);
        const uint16_t* exp_tbl = log_exp->exp_tbl.data();
        const uint16_t* log_tbl = log_exp->log_tbl.data();

        // Step 1: Evaluate log Lambda (and log Lambda' at erased u) on Coset 0 [0..B-1].
        // Reuse `poly[512]` in place for log0 -> poly to keep the stack frame lean.
        uint16_t poly[512];
        if (er_idx[total_e - 1u] < B && total_e > 16u) {
            // All erasures lie inside Coset 0: tiny L1d size-B FWHT!
            const uint16_t* ker = (B < n_par) ? (sub_walsh_kernels.data() + B)
                                              : active_walsh_kernel.data();
            fwht_mod_65535_from_u8_avx2(erased_parent, poly, B);
            mul_mod_65535_array_avx2(poly, ker, B);
            fwht_mod_65535_avx2(poly, B);
        } else {
            add_subspace_log_xor_avx2(poly, subspace_log.data(), B, er_idx, total_e, true);
        }
        std::memcpy(locator_logs, poly, static_cast<size_t>(B) * sizeof(uint16_t));

        for (uint32_t u = 0; u < B; ++u) {
            poly[u] = (erased_parent[u] != 0u) ? uint16_t{0} : exp_tbl[poly[u]];
        }

        // Step 2: Inverse LCH-FFT on Coset 0 (shift = 0, dim = tau) -> Novel-Basis coefficients of hat_Lambda(X).
        for (uint32_t st = 0; st < tau; ++st) {
            const uint32_t half = uint32_t{1} << st;
            const uint32_t step = half << 1;
            const uint16_t* tw_row = stage_tw_raw[st].data();
            for (uint32_t r = 0; r < B; r += step) {
                const uint16_t w = tw_row[r >> (st + 1u)];
                if (w == 0u) {
                    for (uint32_t off = 0; off < half; ++off) {
                        poly[r + off + half] ^= poly[r + off];
                    }
                } else if (w == 1u) {
                    for (uint32_t off = 0; off < half; ++off) {
                        const uint16_t y = static_cast<uint16_t>(poly[r + off] ^ poly[r + off + half]);
                        poly[r + off + half] = y;
                        poly[r + off] ^= y;
                    }
                } else {
                    const uint32_t log_w = log_tbl[w];
                    for (uint32_t off = 0; off < half; ++off) {
                        const uint16_t y = static_cast<uint16_t>(poly[r + off] ^ poly[r + off + half]);
                        poly[r + off + half] = y;
                        if (y != 0u) {
                            poly[r + off] ^= exp_tbl[add_mod_65535(log_tbl[y], log_w)];
                        }
                    }
                }
            }
        }

        // Step 3: Exact Novel-Basis Formal Derivative dpoly[0..B-1] (+ c[tau] when lead_s).
        uint16_t dpoly[512];
        if (all_unit_deriv) {
            for (uint32_t r = 0; r < B; ++r) {
                uint16_t acc = 0u;
                for (uint32_t j = 0; j < tau; ++j) {
                    const uint32_t bit = uint32_t{1} << j;
                    if ((r & bit) == 0u) acc ^= poly[r | bit];
                }
                dpoly[r] = acc;
            }
        } else {
            uint32_t dscale_log[10];
            for (uint32_t j = 0; j < tau; ++j) dscale_log[j] = log_tbl[deriv_scale[j]];
            for (uint32_t r = 0; r < B; ++r) {
                uint16_t acc = 0u;
                for (uint32_t j = 0; j < tau; ++j) {
                    const uint32_t bit = uint32_t{1} << j;
                    if ((r & bit) == 0u) {
                        const uint16_t v = poly[r | bit];
                        if (v != 0u) {
                            acc ^= exp_tbl[add_mod_65535(log_tbl[v], dscale_log[j])];
                        }
                    }
                }
                dpoly[r] = acc;
            }
        }
        if (lead_s) {
            dpoly[0] ^= c[tau];
        }

        const uint16_t* tw_ptrs[10];
        for (uint32_t st = 0; st < tau; ++st) tw_ptrs[st] = stage_tw_raw[st].data();

        // Pack planar [B][32] lo/hi buffers tightly: use caller scratch when available, or 4 KiB
        // stack buffer when B <= 64 (caller strictly gates B > 64 on avail_scratch_bytes >= B * 64).
        alignas(64) uint8_t wc_buf64[64] = {};
        alignas(64) uint8_t stack_buf[16u * 64u];
        const size_t plane_bytes = static_cast<size_t>(B) * 32u;
        uint8_t* const buf_lo =
            (poly_scratch != nullptr && poly_scratch_bytes >= plane_bytes * 2u)
                ? poly_scratch
                : stack_buf;
        uint8_t* const buf_hi = buf_lo + plane_bytes;
        const uint32_t c_dim = n_dim - tau;

        // Step 4: Evaluate Lambda(omega_i) on needed cosets j = 1 .. eval_cosets - 1 (32 cosets/batch!).
        const uint32_t eval_cosets = highrate_sparse_out
            ? std::max<uint32_t>(1u, block >> tau)
            : C;
        for (uint32_t j_start = 1u; j_start < eval_cosets; j_start += 32u) {
            const uint32_t cnt = std::min<uint32_t>(32u, eval_cosets - j_start);
            uint32_t j_ids[32];
            uint16_t lead_vals[32];
            for (uint32_t l = 0; l < cnt; ++l) {
                const uint32_t j = j_start + l;
                j_ids[l] = j;
                if (lead_s) {
                    uint16_t sv = 0u;
                    for (uint32_t bit = 0; bit < c_dim; ++bit) {
                        if (((j >> bit) & 1u) != 0u) {
                            sv = static_cast<uint16_t>(sv ^ s_basis[tau][tau + bit]);
                        }
                    }
                    lead_vals[l] = sv;
                }
            }
            lch_eval_cosets32_gfni(poly, tau, j_ids, cnt, tw_ptrs, sbar_gamma.data(),
                                   lead_s ? lead_vals : nullptr, subfield_stage_mask, alpha,
                                   wc_buf64, buf_lo, buf_hi);
            transpose_cosets32_to_u16_avx2(buf_lo, buf_hi, B, cnt, j_ids, locator_logs);
            const uint32_t off_begin = j_start << tau;
            const uint32_t off_end = (j_start + cnt) << tau;
            for (uint32_t idx = off_begin; idx < off_end; ++idx) {
                locator_logs[idx] = log_tbl[locator_logs[idx]];
            }
        }

        // Step 5: Evaluate Lambda'(omega_e) ONLY on dirty cosets j >= 1 (streamed in 32-coset batches!).
        uint32_t first_bulk = 0u;
        while (first_bulk < total_e && er_idx[first_bulk] < B) ++first_bulk;
        if (first_bulk < total_e) {
            const uint32_t u_mask = B - 1u;
            uint32_t pos = first_bulk;
            while (pos < total_e) {
                uint32_t dirty_cosets[32];
                uint32_t dirty_beg[32];
                uint32_t dirty_end[32];
                uint32_t cnt = 0u;
                while (pos < total_e && cnt < 32u) {
                    const uint32_t cj = er_idx[pos] >> tau;
                    dirty_cosets[cnt] = cj;
                    dirty_beg[cnt] = pos;
                    ++pos;
                    while (pos < total_e && (er_idx[pos] >> tau) == cj) ++pos;
                    dirty_end[cnt] = pos;
                    ++cnt;
                }
                lch_eval_cosets32_gfni(dpoly, tau, dirty_cosets, cnt, tw_ptrs,
                                       sbar_gamma.data(), nullptr, subfield_stage_mask, alpha,
                                       wc_buf64, buf_lo, buf_hi);
                for (uint32_t l = 0; l < cnt; ++l) {
                    const uint32_t beg = dirty_beg[l];
                    const uint32_t end = dirty_end[l];
                    for (uint32_t p = beg; p < end; ++p) {
                        const uint32_t e = er_idx[p];
                        const uint32_t u = e & u_mask;
                        const uint16_t dval = tower_pack(buf_lo[u * 32u + l], buf_hi[u * 32u + l]);
                        locator_logs[e] = log_tbl[dval];
                    }
                }
            }
        }
    }

    // Branch A helper (out-of-line so its stack frame never stacks with eval_locator_logs_poly_bridge!).
    // Full-Coset Closed-Form (s_5 / c_5) + Small Signed Residual (<= 32 residual points).
    static inline uint32_t count_coset32_erased(const uint8_t* p) noexcept {
        uint32_t c = 0u;
        for (uint32_t u = 0u; u < 32u; ++u) c += (p[u] != 0u) ? 1u : 0u;
        return c;
    }

    struct Coset32ScanSummary {
        uint32_t total_e;
        uint32_t full32_cnt;
        uint32_t res_tot;
        uint32_t dirty_bulk_c32;
    };

    CHEETAH_NOINLINE_NOVEC Coset32ScanSummary summarize_erased_cosets32(
        const uint8_t* erased_parent,
        uint32_t blk0_c32) const noexcept {
        const uint32_t c32 = n_par >> 5u;
        uint8_t c32_cnt[2048];
        Coset32ScanSummary s{};
        s.total_e = scan_erased_cosets32_avx2(erased_parent, n_par, c32_cnt);
        if (s.total_e == 0u) return s;
        for (uint32_t coset_idx = 0u; coset_idx < c32; ++coset_idx) {
            const uint32_t cnt = c32_cnt[coset_idx];
            if (cnt == 0u) continue;
            if (coset_idx >= blk0_c32) ++s.dirty_bulk_c32;
            if (cnt == 32u) {
                ++s.full32_cnt;
            } else if (cnt <= 16u) {
                s.res_tot += cnt;
            } else {
                ++s.full32_cnt;
                s.res_tot += (32u - cnt);
            }
        }
        return s;
    }

    // ------------------------------------------------------------------------
    // How & Why `Branch-A` (`coset32_phi_walsh` + Signed Hole Residuals) Beats
    // General Multi-Level Signed-Dyadic Additive-FFT Block DP (`L_t(b)`):
    //   Every 32-element coset `C_k` of GF(2^16) (`c32 = 2,048` cosets total)
    //   with `> 16` erasures is represented as `[full 32-element coset] - [<= 15 holes]`,
    //   while cosets with `<= 16` erasures emit `[<= 16 positive points]`.
    //   1. When `full32_cnt <= 8`, direct XOR-indexed accumulation over the L1d-resident
    //      `coset32_phi_log[2048]` table (`4 KiB`) evaluates all full cosets in O(c32).
    //   2. When `full32_cnt > 8`, one 2,048-point mod-65535 Walsh convolution against
    //      precomputed `coset32_phi_walsh[2048]` (`4 KiB`, 100% L1d-resident) folds ALL
    //      aligned 32-element blocks in one flat pass (~13-17 us on Zen 5 / Neoverse-V2),
    //      avoiding 16-level per-basis recursive signed-DP table traffic (1.12x-5.02x
    //      faster across aligned, shifted, punctured-coset, and random erasure regimes).
    // ------------------------------------------------------------------------
    CHEETAH_NOINLINE_NOVEC void eval_locator_logs_branch_a(
        const uint8_t* erased_parent,
        uint32_t c32,
        uint32_t blk0_c32,
        uint32_t full32_cnt,
        uint32_t res_tot,
        uint16_t* locator_logs,
        bool highrate_sparse_out) const noexcept {
        uint16_t coset_const[2048];
        if (full32_cnt <= 8u) {
            std::memset(coset_const, 0, static_cast<size_t>(c32) * sizeof(uint16_t));
            const uint16_t* phi = coset32_phi_log.data();
            for (uint32_t k = 0; k < c32; ++k) {
                if (count_coset32_erased(erased_parent + (k << 5u)) <= 16u) continue;
                for (uint32_t j = 0; j < c32; ++j) {
                    coset_const[j] = static_cast<uint16_t>(add_mod_65535(coset_const[j], phi[j ^ k]));
                }
            }
        } else {
            for (uint32_t k = 0; k < c32; ++k) {
                coset_const[k] = (count_coset32_erased(erased_parent + (k << 5u)) > 16u)
                                     ? uint16_t{1}
                                     : uint16_t{0};
            }
            fwht_mod_65535_avx2(coset_const, c32);
            mul_mod_65535_array_avx2(coset_const, coset32_phi_walsh.data(), c32);
            fwht_mod_65535_avx2(coset_const, c32);
        }

        uint32_t pos_e[32];
        uint32_t neg_e[32];
        uint32_t n_pos = 0u;
        uint32_t n_neg = 0u;
        if (res_tot > 0u) {
            for (uint32_t coset_idx = 0; coset_idx < c32; ++coset_idx) {
                const uint32_t base = coset_idx << 5u;
                const uint32_t cnt = count_coset32_erased(erased_parent + base);
                if (cnt == 0u || cnt == 32u) continue;
                if (cnt <= 16u) {
                    for (uint32_t u = 0; u < 32u; ++u) {
                        if (erased_parent[base + u] != 0u) pos_e[n_pos++] = base + u;
                    }
                } else {
                    for (uint32_t u = 0; u < 32u; ++u) {
                        if (erased_parent[base + u] == 0u) neg_e[n_neg++] = base + u;
                    }
                }
            }
        }

        if (!highrate_sparse_out) {
            splat_coset_consts_avx2(locator_logs, coset_const, c32, 32u, false);
            if (res_tot > 0u) {
                add_subspace_log_signed_xor_avx2(
                    locator_logs, subspace_log.data(), 0u, n_par, pos_e, n_pos, neg_e, n_neg, false);
            }
        } else {
            splat_coset_consts_avx2(locator_logs, coset_const, blk0_c32, 32u, false);
            if (res_tot > 0u) {
                add_subspace_log_signed_xor_avx2(
                    locator_logs, subspace_log.data(), 0u, blk0_c32 << 5u, pos_e, n_pos, neg_e, n_neg, false);
            }
            for (uint32_t coset_idx = blk0_c32; coset_idx < c32; ++coset_idx) {
                const uint32_t base = coset_idx << 5u;
                const uint32_t cnt = count_coset32_erased(erased_parent + base);
                if (cnt == 0u) continue;
                if (res_tot == 0u) {
                    splat_coset_consts_avx2(locator_logs + base, coset_const + coset_idx, 1u, 32u, false);
                } else if (cnt <= 4u) {
                    const uint16_t cc = coset_const[coset_idx];
                    for (uint32_t u = 0; u < 32u; ++u) {
                        if (erased_parent[base + u] == 0u) continue;
                        uint32_t acc = cc;
                        const uint32_t idx = base + u;
                        for (uint32_t m = 0; m < n_pos; ++m) acc = add_mod_65535(acc, subspace_log[idx ^ pos_e[m]]);
                        for (uint32_t m = 0; m < n_neg; ++m) acc = sub_mod_65535(acc, subspace_log[idx ^ neg_e[m]]);
                        locator_logs[idx] = static_cast<uint16_t>(acc);
                    }
                } else {
                    splat_coset_consts_avx2(locator_logs + base, coset_const + coset_idx, 1u, 32u, false);
                    add_subspace_log_signed_xor_avx2(
                        locator_logs + base, subspace_log.data(), base, 32u, pos_e, n_pos, neg_e, n_neg, false);
                }
            }
        }
    }

    // Unified Coset-Partitioned FWHT + Full-Coset Closed-Form + Vectorized FWHT Locator.
    // When `highrate_sparse_out == true`, computes exact `locator_logs` on [0..block-1] and every
    // erased index `e >= block` (skipping all surviving bulk cosets unused by HighRate Alg 5!).
    CHEETAH_NOINLINE_NOVEC void eval_locator_logs_impl(
        const uint8_t* erased_parent,
        uint16_t* locator_logs,
        bool highrate_sparse_out,
        uint8_t* poly_scratch = nullptr,
        size_t poly_scratch_bytes = 0u) const noexcept {
        if (n_par < 64u) {
            uint32_t er_idx[64];
            uint32_t count = 0u;
            for (uint32_t i = 0; i < n_par; ++i) {
                if (erased_parent[i] != 0u) er_idx[count++] = i;
            }
            if (count == 0u) {
                std::memset(locator_logs, 0, static_cast<size_t>(n_par) * sizeof(uint16_t));
                return;
            }
            if (count <= 16u || n_par <= 16u) {
                add_subspace_log_xor_avx2(locator_logs, subspace_log.data(), n_par, er_idx, count, true);
                return;
            }
            fwht_mod_65535_from_u8_avx2(erased_parent, locator_logs, n_par);
            mul_mod_65535_array_avx2(locator_logs, active_walsh_kernel.data(), n_par);
            fwht_mod_65535_avx2(locator_logs, n_par);
            return;
        }

        const uint32_t c32 = n_par >> 5u;
        const uint32_t blk0_c32 = std::max<uint32_t>(1u, block >> 5u);
        const Coset32ScanSummary csum = summarize_erased_cosets32(erased_parent, blk0_c32);
        const uint32_t total_e = csum.total_e;
        if (total_e == 0u) {
            const uint32_t zlen = highrate_sparse_out ? block : n_par;
            std::memset(locator_logs, 0, static_cast<size_t>(zlen) * sizeof(uint16_t));
            return;
        }
        const uint32_t full32_cnt = csum.full32_cnt;
        const uint32_t res_tot = csum.res_tot;
        const uint32_t dirty_bulk_c32 = csum.dirty_bulk_c32;

        const uint32_t touched_c32 = highrate_sparse_out ? (blk0_c32 + dirty_bulk_c32) : c32;
        const uint64_t branch_a_work = static_cast<uint64_t>(touched_c32) * static_cast<uint64_t>(res_tot);
        const uint64_t fwht_budget = static_cast<uint64_t>(c32) * static_cast<uint64_t>(std::max<uint32_t>(8u, n_dim));
        if (full32_cnt > 0u && res_tot <= 32u && (res_tot == 0u || branch_a_work <= fwht_budget)) {
            eval_locator_logs_branch_a(erased_parent, c32, blk0_c32, full32_cnt,
                                       res_tot, locator_logs, highrate_sparse_out);
            return;
        }

        const uint32_t direct_lim = highrate_sparse_out
            ? ((block <= 1024u) ? 24u : 16u)
            : ((n_par <= 4096u) ? 16u : 12u);
        if (total_e <= direct_lim) {
            uint32_t er_idx[32];
            uint32_t k = 0u;
            for (uint32_t i = 0u; i < n_par && k < total_e; ++i) {
                if (erased_parent[i] != 0u) er_idx[k++] = i;
            }
            if (!highrate_sparse_out) {
                add_subspace_log_xor_avx2(locator_logs, subspace_log.data(), n_par, er_idx, total_e, true);
            } else {
                add_subspace_log_xor_avx2(locator_logs, subspace_log.data(), block, er_idx, total_e, true);
                for (uint32_t m = 0; m < total_e; ++m) {
                    const uint32_t e = er_idx[m];
                    if (e < block) continue;
                    uint32_t acc = 0u;
                    for (uint32_t q = 0; q < total_e; ++q) {
                        acc = add_mod_65535(acc, subspace_log[e ^ er_idx[q]]);
                    }
                    locator_logs[e] = static_cast<uint16_t>(acc);
                }
            }
            return;
        }

        const uint32_t B_poly = std::max<uint32_t>(16u, next_pow2_u32(total_e));
        const uint32_t max_b_poly = std::min<uint32_t>(512u, n_par >> 6u);
        const size_t need_poly_scratch = static_cast<size_t>(B_poly) * 64u;
        const bool has_poly_scratch =
            (B_poly <= 16u) || (poly_scratch != nullptr && poly_scratch_bytes >= need_poly_scratch);
        if (total_e <= 512u && B_poly <= max_b_poly && B_poly < n_par && has_poly_scratch) {
            eval_locator_logs_poly_bridge(erased_parent, total_e, locator_logs,
                                          highrate_sparse_out, poly_scratch, poly_scratch_bytes);
            return;
        }

        // Branch D: Vectorized + L1-Blocked Full n_par-point FWHT (fused dist=1..16 + empty-tile pruning!).
        fwht_mod_65535_from_u8_avx2(erased_parent, locator_logs, n_par);
        mul_mod_65535_array_avx2(locator_logs, active_walsh_kernel.data(), n_par);
        fwht_mod_65535_avx2(locator_logs, n_par);
    }

    CHEETAH_NOINLINE_NOVEC void eval_locator_logs(
        const uint8_t* erased_parent,
        uint16_t* locator_logs,
        uint8_t* poly_scratch = nullptr,
        size_t poly_scratch_bytes = 0u) const noexcept {
        eval_locator_logs_impl(erased_parent, locator_logs, false, poly_scratch, poly_scratch_bytes);
    }

    CHEETAH_NOINLINE_NOVEC void eval_locator_logs_highrate(
        const uint8_t* erased_parent,
        uint16_t* locator_logs,
        uint8_t* poly_scratch = nullptr,
        size_t poly_scratch_bytes = 0u) const noexcept {
        eval_locator_logs_impl(erased_parent, locator_logs, true, poly_scratch, poly_scratch_bytes);
    }

    // Zero-allocation Block-0 locator using immutable precomputed sub_walsh_kernels!
    CHEETAH_NOINLINE_NOVEC void eval_block0_locator_logs(
        const uint8_t* erased_b0, uint16_t* out_logs) const noexcept {
        const uint32_t T = block;
        if (T <= 1u) {
            if (T == 1u) out_logs[0] = 0u;
            return;
        }
        if (T < 16u) {
            std::memset(out_logs, 0, static_cast<size_t>(T) * sizeof(uint16_t));
            for (uint32_t e = 0u; e < T; ++e) {
                if (erased_b0[e] == 0u) continue;
                for (uint32_t i = 0u; i < T; ++i) {
                    if (i != e) {
                        out_logs[i] = static_cast<uint16_t>(
                            add_mod_65535(out_logs[i], subspace_log[i ^ e]));
                    }
                }
            }
            return;
        }
        const uint16_t* ker = (T < n_par) ? (sub_walsh_kernels.data() + T)
                                          : active_walsh_kernel.data();
        fwht_mod_65535_from_u8_avx2(erased_b0, out_logs, T);
        mul_mod_65535_array_avx2(out_logs, ker, T);
        fwht_mod_65535_avx2(out_logs, T);
    }

    [[nodiscard]] CHEETAH_NOINLINE_NOVEC bool init_spillover_static() noexcept {
        const uint32_t T = block;
        const uint32_t d = spill_d;
        if (profile == LCHProfile::HighRate) {
            if (d <= kSpilloverCauchyMaxD &&
                static_cast<uint64_t>(M) * static_cast<uint64_t>(d) <= kSpilloverCauchyMaxEntries) {
                spill_mode = SpilloverMode::Cauchy;
                NothrowVec<uint16_t> inv_ws_der;
                if (!inv_ws_der.try_assign(d, 0) ||
                    !spill_cauchy_tw.try_resize(static_cast<size_t>(M) * d)) {
                    oom = true;
                    return false;
                }
                for (uint32_t j = 0u; j < d; ++j) {
                    const uint16_t sj = omega_pt[M + j];
                    uint16_t p = 1u;
                    for (uint32_t l = 0u; l < d; ++l) {
                        if (l != j) p = tower_mul(p, static_cast<uint16_t>(sj ^ omega_pt[M + l]), alpha);
                    }
                    inv_ws_der[j] = tower_inv(p, alpha);
                }
                for (uint32_t i = 0u; i < M; ++i) {
                    const uint16_t ui = omega_pt[i];
                    uint16_t wu = 1u;
                    for (uint32_t j = 0u; j < d; ++j) {
                        wu = tower_mul(wu, static_cast<uint16_t>(ui ^ omega_pt[M + j]), alpha);
                    }
                    for (uint32_t j = 0u; j < d; ++j) {
                        const uint16_t diff = static_cast<uint16_t>(ui ^ omega_pt[M + j]);
                        const uint16_t val =
                            tower_div(tower_mul(wu, inv_ws_der[j], alpha), diff, alpha);
                        spill_cauchy_tw[static_cast<size_t>(i) * d + j] =
                            make_tower_twiddle(val, alpha);
                    }
                }
            } else {
                spill_mode = SpilloverMode::MiniLCH;
                NothrowVec<uint8_t> er_b0;
                NothrowVec<uint16_t> logs;
                if (!er_b0.try_assign(T, 0) ||
                    !logs.try_assign(T, 0) ||
                    !spill_mini_lam_surv_tw.try_resize(d) ||
                    !spill_mini_inv_lam_d_tw.try_resize(M)) {
                    oom = true;
                    return false;
                }
                for (uint32_t i = 0u; i < M; ++i) er_b0[i] = 1u;
                eval_block0_locator_logs(er_b0.data(), logs.data());
                for (uint32_t j = 0u; j < d; ++j) {
                    spill_mini_lam_surv_tw[j] =
                        make_tower_twiddle(log_exp->exp_tbl[logs[M + j]], alpha);
                }
                for (uint32_t i = 0u; i < M; ++i) {
                    spill_mini_inv_lam_d_tw[i] =
                        make_tower_twiddle(log_exp->exp_tbl[kModulus16 - logs[i]], alpha);
                }
            }
        } else {
            if (d <= kSpilloverCauchyMaxD &&
                static_cast<uint64_t>(K) * static_cast<uint64_t>(d) <= kSpilloverCauchyMaxEntries) {
                spill_mode = SpilloverMode::Cauchy;
                NothrowVec<uint16_t> inv_wu_der;
                NothrowVec<uint16_t> wu_s;
                if (!inv_wu_der.try_assign(d, 0) ||
                    !wu_s.try_assign(K, 0) ||
                    !spill_cauchy_tw.try_resize(static_cast<size_t>(d) * K)) {
                    oom = true;
                    return false;
                }
                for (uint32_t j = 0u; j < d; ++j) {
                    const uint16_t uj = omega_pt[K + j];
                    uint16_t p = 1u;
                    for (uint32_t l = 0u; l < d; ++l) {
                        if (l != j) p = tower_mul(p, static_cast<uint16_t>(uj ^ omega_pt[K + l]), alpha);
                    }
                    inv_wu_der[j] = tower_inv(p, alpha);
                }
                for (uint32_t i = 0u; i < K; ++i) {
                    const uint16_t si = omega_pt[i];
                    uint16_t p = 1u;
                    for (uint32_t j = 0u; j < d; ++j) {
                        p = tower_mul(p, static_cast<uint16_t>(si ^ omega_pt[K + j]), alpha);
                    }
                    wu_s[i] = p;
                }
                for (uint32_t j = 0u; j < d; ++j) {
                    const uint16_t uj = omega_pt[K + j];
                    for (uint32_t i = 0u; i < K; ++i) {
                        const uint16_t diff = static_cast<uint16_t>(uj ^ omega_pt[i]);
                        const uint16_t val =
                            tower_div(tower_mul(wu_s[i], inv_wu_der[j], alpha), diff, alpha);
                        spill_cauchy_tw[static_cast<size_t>(j) * K + i] =
                            make_tower_twiddle(val, alpha);
                    }
                }
            } else {
                spill_mode = SpilloverMode::MiniLCH;
                NothrowVec<uint8_t> er_b0;
                NothrowVec<uint16_t> logs;
                if (!er_b0.try_assign(T, 0) ||
                    !logs.try_assign(T, 0) ||
                    !spill_mini_lam_surv_tw.try_resize(K) ||
                    !spill_mini_inv_lam_d_tw.try_resize(d)) {
                    oom = true;
                    return false;
                }
                for (uint32_t i = K; i < T; ++i) er_b0[i] = 1u;
                eval_block0_locator_logs(er_b0.data(), logs.data());
                for (uint32_t i = 0u; i < K; ++i) {
                    spill_mini_lam_surv_tw[i] =
                        make_tower_twiddle(log_exp->exp_tbl[logs[i]], alpha);
                }
                for (uint32_t j = 0u; j < d; ++j) {
                    spill_mini_inv_lam_d_tw[j] =
                        make_tower_twiddle(log_exp->exp_tbl[kModulus16 - logs[K + j]], alpha);
                }
            }
        }
        return true;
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

    CHEETAH_NOINLINE_NOVEC void load_shard_slice_tail(uint8_t* dst_planar,
                                                      const uint8_t* src_tail,
                                                      const ShardTailLayout& tl) const noexcept {
        if (!use_planar) {
            alignas(64) uint8_t tmp_pkt[64];
            stage_tail_in(tmp_pkt, src_tail, tl);
            copy_deinterleave_64B(dst_planar, tmp_pkt, size_t{64u});
        } else {
            stage_tail_in(dst_planar, src_tail, tl);
        }
        if (has_gl8_conj) {
            apply_gl8_affine_inplace(dst_planar, gl8_fwd, size_t{64u});
        }
    }

    // Ingress a single shard slice [off .. off + len) into 64B ALTMAP planar workspace.
    inline void load_shard_slice(uint8_t* dst_planar,
                                 const uint8_t* src_shard,
                                 size_t off,
                                 size_t len,
                                 const ShardTailLayout* tail_tl = nullptr) const noexcept {
        if (tail_tl != nullptr) [[unlikely]] {
            load_shard_slice_tail(dst_planar, src_shard + off, *tail_tl);
            return;
        }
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
                                           const TowerTwiddle& tw,
                                           const ShardTailLayout* tail_tl = nullptr) const noexcept {
        if (tw.kind == TwiddleKind::Zero) {
            std::memset(dst_planar, 0, len);
            return;
        }
        if (tail_tl == nullptr && use_planar && !has_gl8_conj) {
            tower_scale_mem_gfni(dst_planar, src_shard + off, tw, len);
            return;
        }
        load_shard_slice(dst_planar, src_shard, off, len, tail_tl);
        if (tw.kind != TwiddleKind::One) {
            tower_scale_mem_gfni(dst_planar, dst_planar, tw, len);
        }
    }

    // Dynamic DRAM-threshold NT activation: activate streaming NT egress when explicitly requested
    // OR when the full stripe (N * shard_bytes) strictly exceeds active CCD L3 capacity
    // (keeps exact-L3 stripes like 3072+1024 @ 64 KiB = 256 MiB warm in L3).
    inline bool effective_nt_for(size_t shard_bytes, PinnedThreadPool* pool) const noexcept {
        if (nt_policy == 1u) return false;
        if (use_nt_stores || nt_policy == 2u) return true;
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
        return static_cast<uint64_t>(shard_bytes) > (l3_total / static_cast<uint64_t>(N));
    }

    // Select leaf pointer-ingress mode for Radix-8 IFFT leaves:
    //   0 = zero-copy 8-way *_inv_from_ptrs (optimal when stripe + per-CCD workspace fits in local CCD L3)
    //   1 = sequential 1-shard copy into L1d + in-place R8 (avoids 64..512 concurrent 8-way
    //       cold-DRAM/STLB page-walk streams on MT stripes exceeding per-CCD L3)
    //   2 = zero-copy 8-way *_inv_from_ptrs + next-8-shard prefetch (hides cold DRAM latency on 1T)
    inline uint8_t ptr_load_mode_for(size_t shard_bytes, PinnedThreadPool* pool) const noexcept {
        if (N == 0u || shard_bytes == 0u || hw_l3_bytes_per_ccd == 0u) return 0u;
        const uint64_t l3_ccd = static_cast<uint64_t>(hw_l3_bytes_per_ccd);
        const uint64_t n64 = static_cast<uint64_t>(N);
        const uint64_t s64 = static_cast<uint64_t>(shard_bytes);
        const bool is_mt = (pool != nullptr && pool->num_threads() > 1u &&
                            strategy != ParallelStrategy::SingleThread);
        bool cold_ccd = (s64 > l3_ccd / n64);
        if (!cold_ccd) {
            const uint64_t stripe_bytes = n64 * s64;
            const size_t req_ws = required_workspace_bytes(shard_bytes);
            const uint32_t eff_ccds = is_mt ? std::max<uint32_t>(1u, pool->num_active_ccds()) : 1u;
            const uint64_t ws_per_ccd =
                (req_ws != kWorkspaceOverflow) ? (static_cast<uint64_t>(req_ws) / eff_ccds)
                                               : l3_ccd;
            cold_ccd = (ws_per_ccd > l3_ccd - stripe_bytes);
        }
        if (!cold_ccd) return 0u;
        return is_mt ? uint8_t{1u} : uint8_t{2u};
    }

    CHEETAH_NOINLINE_NOVEC void store_shard_slice_tail(uint8_t* dst_tail,
                                                       uint8_t* src_planar,
                                                       const ShardTailLayout& tl) const noexcept {
        if (has_gl8_conj) {
            apply_gl8_affine_inplace(src_planar, gl8_inv, size_t{64u});
        }
        if (!use_planar) {
            alignas(64) uint8_t il_pkt[64];
            copy_interleave_64B(il_pkt, src_planar, size_t{64u}, false);
            commit_tail_out(dst_tail, il_pkt, tl);
        } else {
            commit_tail_out(dst_tail, src_planar, tl);
        }
    }

    // Egress a single 64B ALTMAP planar workspace slice out to user shard buffer [off .. off + len).
    inline void store_shard_slice(uint8_t* dst_shard,
                                  uint8_t* src_planar,
                                  size_t off,
                                  size_t len,
                                  bool nt_store,
                                  const ShardTailLayout* tail_tl = nullptr) const noexcept {
        if (tail_tl != nullptr) [[unlikely]] {
            store_shard_slice_tail(dst_shard + off, src_planar, *tail_tl);
            return;
        }
        const bool eff_nt = nt_store && r2b16_is_aligned64(dst_shard + off);
        if (has_gl8_conj) {
            apply_gl8_affine_inplace(src_planar, gl8_inv, len);
        }
        if (use_planar) {
            if (eff_nt) store_mem_nt_avx2(dst_shard + off, src_planar, len);
            else copy_mem_avx2(dst_shard + off, src_planar, len);
        } else {
            copy_interleave_64B(dst_shard + off, src_planar, len, eff_nt);
        }
    }

    // Scale planar workspace slice by `tw` then store to user shard buffer [off .. off + len).
    // Fused 1-pass direct scale+store on the planar non-GL8 hot path (zero scratch re-read!).
    inline void scale_and_store_shard_slice(uint8_t* dst_shard,
                                            uint8_t* src_planar,
                                            size_t off,
                                            size_t len,
                                            const TowerTwiddle& tw,
                                            bool nt_store,
                                            const ShardTailLayout* tail_tl = nullptr) const noexcept {
        if (tw.kind == TwiddleKind::Zero) {
            std::memset(dst_shard + off, 0, tail_tl ? tail_tl->tail_bytes : len);
            return;
        }
        if (tail_tl == nullptr && use_planar && !has_gl8_conj) {
            const bool eff_nt = nt_store && r2b16_is_aligned64(dst_shard + off);
            tower_scale_store_gfni(dst_shard + off, src_planar, tw, len, eff_nt);
            return;
        }
        if (tw.kind != TwiddleKind::One) {
            tower_scale_mem_gfni(src_planar, src_planar, tw, len);
        }
        store_shard_slice(dst_shard, src_planar, off, len, nt_store, tail_tl);
    }

    CHEETAH_NOINLINE_NOVEC void scale_and_store_shard_slice_ro_slow(
        uint8_t* dst_shard,
        const uint8_t* src_planar,
        size_t off,
        size_t len,
        const TowerTwiddle& tw,
        bool nt_store,
        const ShardTailLayout* tail_tl) const noexcept {
        alignas(64) uint8_t buf[256];
        for (size_t c = 0u; c < len; c += sizeof(buf)) {
            const size_t ch = std::min(sizeof(buf), len - c);
            if (tw.kind == TwiddleKind::One) {
                copy_mem_avx2(buf, src_planar + c, ch);
            } else {
                tower_scale_mem_gfni(buf, src_planar + c, tw, ch);
            }
            store_shard_slice(dst_shard, buf, off + c, ch, nt_store, tail_tl);
        }
    }

    inline void scale_and_store_shard_slice_ro(uint8_t* dst_shard,
                                               const uint8_t* src_planar,
                                               size_t off,
                                               size_t len,
                                               const TowerTwiddle& tw,
                                               bool nt_store,
                                               const ShardTailLayout* tail_tl = nullptr) const noexcept {
        if (tw.kind == TwiddleKind::Zero) {
            std::memset(dst_shard + off, 0, tail_tl ? tail_tl->tail_bytes : len);
            return;
        }
        if (tail_tl == nullptr && use_planar && !has_gl8_conj) [[likely]] {
            const bool eff_nt = nt_store && r2b16_is_aligned64(dst_shard + off);
            tower_scale_store_gfni(dst_shard + off, src_planar, tw, len, eff_nt);
            return;
        }
        scale_and_store_shard_slice_ro_slow(dst_shard, src_planar, off, len, tw, nt_store, tail_tl);
    }

    CHEETAH_NOINLINE_NOVEC void scale_xor_shard_slice_ro_slow(
        uint8_t* dst_shard,
        const uint8_t* src_planar,
        size_t off,
        size_t len,
        const TowerTwiddle& tw,
        bool nt_store,
        const ShardTailLayout* tail_tl) const noexcept {
        alignas(64) uint8_t buf[256];
        for (size_t c = 0u; c < len; c += sizeof(buf)) {
            const size_t ch = std::min(sizeof(buf), len - c);
            load_shard_slice(buf, dst_shard, off + c, ch, tail_tl);
            tower_scale_xor_mem_gfni(buf, src_planar + c, tw, ch);
            store_shard_slice(dst_shard, buf, off + c, ch, nt_store, tail_tl);
        }
    }

    inline void scale_xor_shard_slice_ro(uint8_t* dst_shard,
                                         const uint8_t* src_planar,
                                         size_t off,
                                         size_t len,
                                         const TowerTwiddle& tw,
                                         bool nt_store,
                                         const ShardTailLayout* tail_tl = nullptr) const noexcept {
        if (tw.kind == TwiddleKind::Zero) return;
        if (tail_tl == nullptr && use_planar && !has_gl8_conj) [[likely]] {
            tower_scale_xor_mem_gfni(dst_shard + off, src_planar, tw, len);
            return;
        }
        scale_xor_shard_slice_ro_slow(dst_shard, src_planar, off, len, tw, nt_store, tail_tl);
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
            const size_t row_step = static_cast<size_t>(eighth) * stride;
            if (all_sub) {
                const uint8_t tw7[7] = {
                    stage_tw[st_hi][shift >> (st_hi + 1u)].k0,
                    stage_tw[st_mid][shift >> (st_mid + 1u)].k0,
                    stage_tw[st_mid][(shift + 4u * eighth) >> (st_mid + 1u)].k0,
                    stage_tw[st_lo][shift >> (st_lo + 1u)].k0,
                    stage_tw[st_lo][(shift + 2u * eighth) >> (st_lo + 1u)].k0,
                    stage_tw[st_lo][(shift + 4u * eighth) >> (st_lo + 1u)].k0,
                    stage_tw[st_lo][(shift + 6u * eighth) >> (st_lo + 1u)].k0,
                };
                for (uint32_t i = 0; i < eighth; ++i) {
                    sub_r8_fwd_gfni(slab + static_cast<size_t>(i) * stride, row_step, tw7, stride);
                }
                return;
            }
#if defined(CHEETAH_INSTANTIATE_AVX512_GFNI)
            const TowerTwiddle tw7[7] = {
                stage_tw[st_hi][shift >> (st_hi + 1u)],
                stage_tw[st_mid][shift >> (st_mid + 1u)],
                stage_tw[st_mid][(shift + 4u * eighth) >> (st_mid + 1u)],
                stage_tw[st_lo][shift >> (st_lo + 1u)],
                stage_tw[st_lo][(shift + 2u * eighth) >> (st_lo + 1u)],
                stage_tw[st_lo][(shift + 4u * eighth) >> (st_lo + 1u)],
                stage_tw[st_lo][(shift + 6u * eighth) >> (st_lo + 1u)],
            };
            for (uint32_t i = 0; i < eighth; ++i) {
                tower_r8_fwd_gfni(slab + static_cast<size_t>(i) * stride, row_step, tw7, stride);
            }
#endif
            return;
        }
        if (step == 2u) {
            if (q < 2u) return;
            const uint32_t quarter = size >> 2;
            const uint32_t st_hi = q - 1u;
            const uint32_t st_lo = q - 2u;
            const uint16_t mu0 = stage_tw_raw[st_lo][shift >> (st_lo + 1u)];
            const bool f4_fast = use_f4 && (f4_omega[st_lo] != 0u) &&
                                 (mu0 == 0u || tower_hi(mu0) == 0u);
            if (f4_fast) {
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
            const size_t row_step = static_cast<size_t>(eighth) * stride;
            if (all_sub) {
                const uint8_t tw7[7] = {
                    stage_tw[st_hi][shift >> (st_hi + 1u)].k0,
                    stage_tw[st_mid][shift >> (st_mid + 1u)].k0,
                    stage_tw[st_mid][(shift + 4u * eighth) >> (st_mid + 1u)].k0,
                    stage_tw[st_lo][shift >> (st_lo + 1u)].k0,
                    stage_tw[st_lo][(shift + 2u * eighth) >> (st_lo + 1u)].k0,
                    stage_tw[st_lo][(shift + 4u * eighth) >> (st_lo + 1u)].k0,
                    stage_tw[st_lo][(shift + 6u * eighth) >> (st_lo + 1u)].k0,
                };
                for (uint32_t i = 0; i < eighth; ++i) {
                    sub_r8_inv_gfni(slab + static_cast<size_t>(i) * stride, row_step, tw7, stride);
                }
                return;
            }
#if defined(CHEETAH_INSTANTIATE_AVX512_GFNI)
            const TowerTwiddle tw7[7] = {
                stage_tw[st_hi][shift >> (st_hi + 1u)],
                stage_tw[st_mid][shift >> (st_mid + 1u)],
                stage_tw[st_mid][(shift + 4u * eighth) >> (st_mid + 1u)],
                stage_tw[st_lo][shift >> (st_lo + 1u)],
                stage_tw[st_lo][(shift + 2u * eighth) >> (st_lo + 1u)],
                stage_tw[st_lo][(shift + 4u * eighth) >> (st_lo + 1u)],
                stage_tw[st_lo][(shift + 6u * eighth) >> (st_lo + 1u)],
            };
            for (uint32_t i = 0; i < eighth; ++i) {
                tower_r8_inv_gfni(slab + static_cast<size_t>(i) * stride, row_step, tw7, stride);
            }
#endif
            return;
        }
        if (step == 2u) {
            if (q < 2u) return;
            const uint32_t quarter = size >> 2;
            const uint32_t st_hi = q - 1u;
            const uint32_t st_lo = q - 2u;
            const uint16_t mu0 = stage_tw_raw[st_lo][shift >> (st_lo + 1u)];
            const bool f4_fast = use_f4 && (f4_omega[st_lo] != 0u) &&
                                 (mu0 == 0u || tower_hi(mu0) == 0u);
            if (f4_fast) {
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

#if defined(CHEETAH_INSTANTIATE_AVX512_GFNI)
        if (q >= 3u && sr == StageRadix::Radix8) {
            const bool is_all_sub =
                is_subfield_stage_in_block(q - 1u, shift, q) &&
                is_subfield_stage_in_block(q - 2u, shift, q) &&
                is_subfield_stage_in_block(q - 3u, shift, q);
            if (is_all_sub || (q % 3u) == 0u) {
                out_step = 3u;
                out_sub = is_all_sub;
                return;
            }
        }
#else
        if (q >= 3u && sr == StageRadix::Radix8 &&
            is_subfield_stage_in_block(q - 1u, shift, q) &&
            is_subfield_stage_in_block(q - 2u, shift, q) &&
            is_subfield_stage_in_block(q - 3u, shift, q)) {
            out_step = 3u;
            out_sub = true;
            return;
        }
#endif
        if (q >= 2u && (sr == StageRadix::Radix4_Cantor || sr == StageRadix::Radix4_DecoupledF4 ||
                        sr == StageRadix::Radix8)) {
            out_step = 2u;
            out_sub = is_subfield_stage_in_block(q - 1u, shift, q) &&
                      is_subfield_stage_in_block(q - 2u, shift, q);
            // Stage-3 #2D: Only allow DecoupledF4 when non-subfield and mu0 == 0 or subfield.
            if (!out_sub && f4_omega[q - 2u] != 0u) {
                const uint16_t mu0 = stage_tw_raw[q - 2u][shift >> (q - 1u)];
                out_f4 = (mu0 == 0u || tower_hi(mu0) == 0u);
            }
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
    [[nodiscard]] bool par_stage_r2_fft(uint8_t* slab,
                          uint32_t size,
                          uint32_t shift,
                          uint32_t st,
                          size_t stride,
                          uint32_t out_lim,
                          uint32_t lt,
                          uint32_t ts,
                          SpinBarrier* bar) const noexcept {
        if (st >= 16u) return true;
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
        if (!barrier_sync_r2b(bar)) return false;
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
        if (st >= 16u) return true;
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
        if (!barrier_sync_r2b(bar)) return false;
        return true;
    }

    // Cooperative Radix-8 stage triple (st_lo, st_lo+1, st_lo+2) on full unpruned `size` (all Subfield!).
    [[nodiscard]] bool par_stage_sub_r8(uint8_t* slab,
                          uint32_t size,
                          uint32_t shift,
                          uint32_t st_lo,
                          size_t stride,
                          bool forward,
                          uint32_t lt,
                          uint32_t ts,
                          SpinBarrier* bar) const noexcept {
        if (st_lo >= 14u) return true;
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
        if (!barrier_sync_r2b(bar)) return false;
        return true;
    }

#if defined(CHEETAH_INSTANTIATE_AVX512_GFNI)
    [[nodiscard]] bool par_stage_tower_r8(uint8_t* slab,
                            uint32_t size,
                            uint32_t shift,
                            uint32_t st_lo,
                            size_t stride,
                            bool forward,
                            uint32_t lt,
                            uint32_t ts,
                            SpinBarrier* bar) const noexcept {
        if (st_lo >= 14u) return true;
        const uint32_t eighth = uint32_t{1} << st_lo;
        const uint32_t total_g = size >> 3;
        const uint32_t gb = (total_g * lt) / ts;
        const uint32_t ge = (total_g * (lt + 1u)) / ts;
        const size_t row_step = static_cast<size_t>(eighth) * stride;
        for (uint32_t g = gb; g < ge; ++g) {
            const uint32_t grp = g >> st_lo;
            const uint32_t off = g & (eighth - 1u);
            const uint32_t r = grp << (st_lo + 3u);
            const uint32_t base_s = shift + r;
            const TowerTwiddle tw7[7] = {
                stage_tw[st_lo + 2u][base_s >> (st_lo + 3u)],
                stage_tw[st_lo + 1u][base_s >> (st_lo + 2u)],
                stage_tw[st_lo + 1u][(base_s + 4u * eighth) >> (st_lo + 2u)],
                stage_tw[st_lo][base_s >> (st_lo + 1u)],
                stage_tw[st_lo][(base_s + 2u * eighth) >> (st_lo + 1u)],
                stage_tw[st_lo][(base_s + 4u * eighth) >> (st_lo + 1u)],
                stage_tw[st_lo][(base_s + 6u * eighth) >> (st_lo + 1u)],
            };
            uint8_t* base = slab + static_cast<size_t>(r + off) * stride;
            if (forward) tower_r8_fwd_gfni(base, row_step, tw7, stride);
            else tower_r8_inv_gfni(base, row_step, tw7, stride);
        }
        if (!barrier_sync_r2b(bar)) return false;
        return true;
    }
#endif

    // Cooperative Radix-4 stage pair (st_lo, st_lo+1) on full unpruned `size`.
    [[nodiscard]] bool par_stage_r4(uint8_t* slab,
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
        if (st_lo >= 15u) return true;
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
            if (use_f4 && om != 0u) {
                const uint16_t mu0 = stage_tw_raw[st_lo][base_s >> (st_lo + 1u)];
                if (mu0 == 0u || tower_hi(mu0) == 0u) {
                    if (grp != last_grp) {
                        f4_prep = prepare_decoupled_f4(mu0, om, alpha);
                        last_grp = grp;
                    }
                    if (forward) tower_r4_decoupled_f4_fwd_prepared(p0, p1, p2, p3, f4_prep, stride);
                    else tower_r4_decoupled_f4_inv_prepared(p0, p1, p2, p3, f4_prep, stride);
                    continue;
                }
            }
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
        if (!barrier_sync_r2b(bar)) return false;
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

        // Low-barrier power-of-2 team split: run top `p = log2(ts)` stages cooperatively,
        // then EVERY thread owns 1 independent sub-block of size `size / ts` with ZERO barriers!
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
                    const bool sub3 = (rem >= 3u && sr == StageRadix::Radix8) &&
                                      is_subfield_stage_in_block(cur_q - 1u, shift, q) &&
                                      is_subfield_stage_in_block(cur_q - 2u, shift, q) &&
                                      is_subfield_stage_in_block(cur_q - 3u, shift, q);
#if defined(CHEETAH_INSTANTIATE_AVX512_GFNI)
                    if (sub3 || (rem >= 3u && sr == StageRadix::Radix8 && (rem % 3u) == 0u)) {
                        if (sub3) {
                            if (!par_stage_sub_r8(slab, size, shift, cur_q - 3u, stride, true, lt, ts, bar)) return false;
                        } else {
                            if (!par_stage_tower_r8(slab, size, shift, cur_q - 3u, stride, true, lt, ts, bar)) return false;
                        }
                        cur_q -= 3u;
                    } else if (rem >= 2u &&
#else
                    if (sub3) {
                        if (!par_stage_sub_r8(slab, size, shift, cur_q - 3u, stride, true, lt, ts, bar)) return false;
                        cur_q -= 3u;
                    } else if (rem >= 2u &&
#endif
                               (sr == StageRadix::Radix4_Cantor || sr == StageRadix::Radix8 ||
                                sr == StageRadix::Radix4_DecoupledF4)) {
                        const bool sub = is_subfield_stage_in_block(cur_q - 1u, shift, q) &&
                                         is_subfield_stage_in_block(cur_q - 2u, shift, q);
                        const bool allow_f4 = (f4_omega[cur_q - 2u] != 0u);
                        if (!par_stage_r4(slab, size, shift, cur_q - 2u, stride, true, allow_f4, sub, lt, ts, bar)) return false;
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
            if (!barrier_sync_r2b(bar)) return false;
            return true;
        }

        // General team size (e.g., 96T or size < ts): cooperative stage-by-stage pass.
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
            if (!barrier_sync_r2b(bar)) return false;

            if (in_lim < size) {
                for (uint32_t st = sub_q; st < q; ++st) {
                    if (!par_stage_r2_ifft(slab, size, shift, st, stride, in_lim, lt, ts, bar)) return false;
                }
            } else {
                uint32_t st = sub_q;
                while (st < q) {
                    const uint32_t rem = q - st;
                    const StageRadix sr = stage_radices[st];
                    const bool sub3 = (rem >= 3u && sr == StageRadix::Radix8) &&
                                      is_subfield_stage_in_block(st, shift, q) &&
                                      is_subfield_stage_in_block(st + 1u, shift, q) &&
                                      is_subfield_stage_in_block(st + 2u, shift, q);
#if defined(CHEETAH_INSTANTIATE_AVX512_GFNI)
                    if (sub3 || (rem >= 3u && sr == StageRadix::Radix8 && (rem % 3u) == 0u)) {
                        if (sub3) {
                            if (!par_stage_sub_r8(slab, size, shift, st, stride, false, lt, ts, bar)) return false;
                        } else {
                            if (!par_stage_tower_r8(slab, size, shift, st, stride, false, lt, ts, bar)) return false;
                        }
                        st += 3u;
                    } else if (rem >= 2u &&
#else
                    if (sub3) {
                        if (!par_stage_sub_r8(slab, size, shift, st, stride, false, lt, ts, bar)) return false;
                        st += 3u;
                    } else if (rem >= 2u &&
#endif
                               (sr == StageRadix::Radix4_Cantor || sr == StageRadix::Radix8 ||
                                sr == StageRadix::Radix4_DecoupledF4)) {
                        const bool sub = is_subfield_stage_in_block(st, shift, q) &&
                                         is_subfield_stage_in_block(st + 1u, shift, q);
                        const bool allow_f4 = (f4_omega[st] != 0u);
                        if (!par_stage_r4(slab, size, shift, st, stride, false, allow_f4, sub, lt, ts, bar)) return false;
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

    // ========================================================================
    // Zero-Copy Fused Transform Drivers ([OPT-3]: Leaf Ingress, Top XOR-Acc,
    // Out-of-Place Forward Top Stage, and Leaf Egress)
    // ========================================================================

    CHEETAH_NOINLINE_NOVEC static uint8_t resolve_src_ptrs(
        R2bPtrSlice base_ptrs,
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
                const uint8_t* p = base_ptrs.get(idx);
                if (p != nullptr) {
                    out_ptrs[k] = p + byte_off;
                    mask |= static_cast<uint8_t>(1u << k);
                    continue;
                }
            }
            out_ptrs[k] = nullptr;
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
            const size_t row_step = static_cast<size_t>(eighth) * stride;
            if (all_sub) {
                const uint8_t tw7[7] = {
                    stage_tw[st_hi][shift >> (st_hi + 1u)].k0,
                    stage_tw[st_mid][shift >> (st_mid + 1u)].k0,
                    stage_tw[st_mid][(shift + 4u * eighth) >> (st_mid + 1u)].k0,
                    stage_tw[st_lo][shift >> (st_lo + 1u)].k0,
                    stage_tw[st_lo][(shift + 2u * eighth) >> (st_lo + 1u)].k0,
                    stage_tw[st_lo][(shift + 4u * eighth) >> (st_lo + 1u)].k0,
                    stage_tw[st_lo][(shift + 6u * eighth) >> (st_lo + 1u)].k0,
                };
                for (uint32_t i = 0; i < eighth; ++i) {
                    sub_r8_inv_xor_acc_gfni(acc + static_cast<size_t>(i) * stride,
                                            tmp + static_cast<size_t>(i) * stride,
                                            row_step, tw7, stride);
                }
                return true;
            }
#if defined(CHEETAH_INSTANTIATE_AVX512_GFNI)
            const TowerTwiddle tw7[7] = {
                stage_tw[st_hi][shift >> (st_hi + 1u)],
                stage_tw[st_mid][shift >> (st_mid + 1u)],
                stage_tw[st_mid][(shift + 4u * eighth) >> (st_mid + 1u)],
                stage_tw[st_lo][shift >> (st_lo + 1u)],
                stage_tw[st_lo][(shift + 2u * eighth) >> (st_lo + 1u)],
                stage_tw[st_lo][(shift + 4u * eighth) >> (st_lo + 1u)],
                stage_tw[st_lo][(shift + 6u * eighth) >> (st_lo + 1u)],
            };
            for (uint32_t i = 0; i < eighth; ++i) {
                tower_r8_inv_xor_acc_gfni(acc + static_cast<size_t>(i) * stride,
                                          tmp + static_cast<size_t>(i) * stride,
                                          row_step, tw7, stride);
            }
            return true;
#else
            return false;
#endif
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

    CHEETAH_NOINLINE void ifft_leaf_from_ptrs(uint8_t* dst,
                                              R2bPtrSlice base_ptrs,
                                              const uint8_t* skip_mask,
                                              uint32_t valid_count,
                                              uint32_t local_off,
                                              size_t byte_off,
                                              uint32_t q,
                                              uint32_t shift,
                                              size_t stride,
                                              uint32_t step,
                                              bool use_f4,
                                              bool all_sub,
                                              uint8_t ptr_load_mode) const noexcept {
        if (q == 0u) {
            const uint8_t* p = (local_off < valid_count && (!skip_mask || skip_mask[local_off] == 0u))
                                   ? base_ptrs.get(local_off)
                                   : nullptr;
            if (p != nullptr) {
                copy_mem_avx2(dst, p + byte_off, stride);
            } else {
                std::memset(dst, 0, stride);
            }
            return;
        }
        const uint32_t size = uint32_t{1} << q;
        if (q == 3u && ptr_load_mode == 2u) {
            const uint32_t next_off = local_off + 8u;
            if (next_off < valid_count) {
                const uint32_t pf_n = std::min<uint32_t>(8u, valid_count - next_off);
                const size_t pf_lim = std::min<size_t>(stride, 256u);
                for (uint32_t k = 0u; k < pf_n; ++k) {
                    const uint32_t idx = next_off + k;
                    if (skip_mask && skip_mask[idx] != 0u) continue;
                    const uint8_t* p = base_ptrs.get(idx);
                    if (!p) continue;
                    const uint8_t* pb = p + byte_off;
                    for (size_t o = 0u; o < pf_lim; o += 64u) {
#if defined(__GNUC__) || defined(__clang__)
                        __builtin_prefetch(pb + o, 0, 1);
#elif defined(_MSC_VER)
                        _mm_prefetch(reinterpret_cast<const char*>(pb + o), _MM_HINT_T2);
#endif
                    }
                }
            }
        }
        if (q == 3u && all_sub && ptr_load_mode != 1u) {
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
#if defined(CHEETAH_INSTANTIATE_AVX512_GFNI)
        if (q == 3u && ptr_load_mode != 1u) {
            const uint8_t* s8[8];
            const uint8_t pmask =
                resolve_src_ptrs(base_ptrs, skip_mask, valid_count, local_off, byte_off, 8u, s8);
            const TowerTwiddle tw7[7] = {
                stage_tw[2][shift >> 3],
                stage_tw[1][shift >> 2],
                stage_tw[1][(shift + 4u) >> 2],
                stage_tw[0][shift >> 1],
                stage_tw[0][(shift + 2u) >> 1],
                stage_tw[0][(shift + 4u) >> 1],
                stage_tw[0][(shift + 6u) >> 1],
            };
            tower_r8_inv_from_ptrs_gfni(dst, stride, s8, pmask, tw7, stride);
            return;
        }
#endif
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
        // Small / cold-MT leaf: copy leaf rows sequentially into L1d then run top step in-place.
        for (uint32_t k = 0; k < size; ++k) {
            const uint32_t idx = local_off + k;
            const uint8_t* p = (idx < valid_count && (!skip_mask || skip_mask[idx] == 0u))
                                   ? base_ptrs.get(idx)
                                   : nullptr;
            if (p != nullptr) {
                copy_mem_avx2(dst + static_cast<size_t>(k) * stride,
                              p + byte_off, stride);
            } else {
                std::memset(dst + static_cast<size_t>(k) * stride, 0, stride);
            }
        }
        exec_top_ifft_step(dst, q, shift, stride, step, use_f4, all_sub);
    }

    // Iterative cache-oblivious zero-copy IFFT reading caller shard pointers directly at leaves
    // (0 recursion frames, bounded 18-slot explicit stack for q <= 16).
    void ifft_serial_rec_from_ptrs(uint8_t* dst,
                                   R2bPtrSlice base_ptrs,
                                   const uint8_t* skip_mask,
                                   uint32_t valid_count,
                                   uint32_t local_off,
                                   size_t byte_off,
                                   uint32_t q,
                                   uint32_t shift,
                                   size_t stride,
                                   uint32_t in_lim,
                                   uint8_t ptr_load_mode = 0u) const noexcept {
        if (in_lim == 0u || q > 16u) return;
        if (q == 0u) {
            ifft_leaf_from_ptrs(dst, base_ptrs, skip_mask, valid_count, local_off,
                                byte_off, 0u, shift, stride, 0u, false, false, ptr_load_mode);
            return;
        }
        if (q <= 6u && in_lim >= (uint32_t{1} << q)) [[likely]] {
            uint32_t step0 = 1u;
            bool f4_0 = false, sub_0 = false;
            choose_step(q, shift, step0, f4_0, sub_0);
            if (q == step0) {
                ifft_leaf_from_ptrs(dst, base_ptrs, skip_mask, valid_count, local_off,
                                    byte_off, q, shift, stride, step0, f4_0, sub_0, ptr_load_mode);
                return;
            }
            const uint32_t q1 = q - step0;
            const uint32_t sz1 = uint32_t{1} << q1;
            const uint32_t n1 = uint32_t{1} << step0;
            for (uint32_t s1 = 0u; s1 < n1; ++s1) {
                uint8_t* d1 = dst + static_cast<size_t>(s1 * sz1) * stride;
                const uint32_t lo1 = local_off + s1 * sz1;
                const uint32_t sh1 = shift + s1 * sz1;
                uint32_t step1 = 1u;
                bool f4_1 = false, sub_1 = false;
                choose_step(q1, sh1, step1, f4_1, sub_1);
                if (q1 == step1) {
                    ifft_leaf_from_ptrs(d1, base_ptrs, skip_mask, valid_count, lo1,
                                        byte_off, q1, sh1, stride, step1, f4_1, sub_1, ptr_load_mode);
                } else {
                    const uint32_t q2 = q1 - step1;
                    const uint32_t sz2 = uint32_t{1} << q2;
                    const uint32_t n2 = uint32_t{1} << step1;
                    for (uint32_t s2 = 0u; s2 < n2; ++s2) {
                        uint8_t* d2 = d1 + static_cast<size_t>(s2 * sz2) * stride;
                        const uint32_t lo2 = lo1 + s2 * sz2;
                        const uint32_t sh2 = sh1 + s2 * sz2;
                        uint32_t step2 = 1u;
                        bool f4_2 = false, sub_2 = false;
                        choose_step(q2, sh2, step2, f4_2, sub_2);
                        if (q2 == step2) {
                            ifft_leaf_from_ptrs(d2, base_ptrs, skip_mask, valid_count, lo2,
                                                byte_off, q2, sh2, stride, step2, f4_2, sub_2,
                                                ptr_load_mode);
                        } else {
                            const uint32_t q3 = q2 - step2;
                            const uint32_t sz3 = uint32_t{1} << q3;
                            const uint32_t n3 = uint32_t{1} << step2;
                            for (uint32_t s3 = 0u; s3 < n3; ++s3) {
                                uint8_t* d3 = d2 + static_cast<size_t>(s3 * sz3) * stride;
                                const uint32_t lo3 = lo2 + s3 * sz3;
                                const uint32_t sh3 = sh2 + s3 * sz3;
                                uint32_t step3 = 1u;
                                bool f4_3 = false, sub_3 = false;
                                choose_step(q3, sh3, step3, f4_3, sub_3);
                                ifft_leaf_from_ptrs(d3, base_ptrs, skip_mask, valid_count, lo3,
                                                    byte_off, q3, sh3, stride, step3, f4_3, sub_3,
                                                    ptr_load_mode);
                            }
                            exec_top_ifft_step(d2, q2, sh2, stride, step2, f4_2, sub_2);
                        }
                    }
                    exec_top_ifft_step(d1, q1, sh1, stride, step1, f4_1, sub_1);
                }
            }
            exec_top_ifft_step(dst, q, shift, stride, step0, f4_0, sub_0);
            return;
        }
        struct Frame {
            uint8_t* dst;
            uint32_t local_off;
            uint32_t q;
            uint32_t shift;
            uint32_t in_lim;
            uint8_t  step;
            uint8_t  child_idx;
            uint8_t  mode;
            uint8_t  flags;
        };
        Frame frames[18];
        uint32_t sp = 0u;
        frames[sp++] = {dst, local_off, q, shift, in_lim, 0u, 0u, 0u, 0u};
        while (sp > 0u) {
            Frame& fr = frames[sp - 1u];
            if (fr.mode == 0u) {
                if (fr.q == 0u) {
                    ifft_leaf_from_ptrs(fr.dst, base_ptrs, skip_mask, valid_count, fr.local_off,
                                        byte_off, 0u, fr.shift, stride, 0u, false, false,
                                        ptr_load_mode);
                    --sp;
                    continue;
                }
                const uint32_t size = uint32_t{1} << fr.q;
                if (fr.in_lim < size) {
                    const uint32_t half = size >> 1;
                    if (fr.in_lim <= half) {
                        fr.mode = 1u;
                        frames[sp++] = {fr.dst, fr.local_off, fr.q - 1u, fr.shift, fr.in_lim,
                                        0u, 0u, 0u, 0u};
                    } else {
                        fr.mode = 2u;
                        fr.child_idx = 1u;
                        frames[sp++] = {fr.dst, fr.local_off, fr.q - 1u, fr.shift, half,
                                        0u, 0u, 0u, 0u};
                    }
                    continue;
                }
                uint32_t step = 1u;
                bool use_f4 = false;
                bool all_sub = false;
                choose_step(fr.q, fr.shift, step, use_f4, all_sub);
                if (fr.q == step) {
                    ifft_leaf_from_ptrs(fr.dst, base_ptrs, skip_mask, valid_count, fr.local_off,
                                        byte_off, fr.q, fr.shift, stride, step, use_f4, all_sub,
                                        ptr_load_mode);
                    --sp;
                    continue;
                }
                fr.mode = 3u;
                fr.step = static_cast<uint8_t>(step);
                fr.flags = static_cast<uint8_t>((use_f4 ? 1u : 0u) | (all_sub ? 2u : 0u));
                fr.child_idx = 1u;
                const uint32_t sub_q = fr.q - step;
                const uint32_t sub_sz = uint32_t{1} << sub_q;
                frames[sp++] = {fr.dst, fr.local_off, sub_q, fr.shift, sub_sz, 0u, 0u, 0u, 0u};
                continue;
            }
            if (fr.mode == 1u) {
                const uint32_t st = fr.q - 1u;
                const uint32_t half = uint32_t{1} << st;
                const TowerTwiddle& tw = stage_tw[st][fr.shift >> (st + 1u)];
                for (uint32_t i = 0; i < half; ++i) {
                    tower_r2_inv_zero_hi_gfni(fr.dst + static_cast<size_t>(i) * stride,
                                              fr.dst + static_cast<size_t>(i + half) * stride,
                                              tw, alpha, stride);
                }
                --sp;
                continue;
            }
            if (fr.mode == 2u) {
                const uint32_t st = fr.q - 1u;
                const uint32_t half = uint32_t{1} << st;
                if (fr.child_idx == 1u) {
                    fr.child_idx = 2u;
                    frames[sp++] = {fr.dst + static_cast<size_t>(half) * stride,
                                    fr.local_off + half, fr.q - 1u, fr.shift + half,
                                    fr.in_lim - half, 0u, 0u, 0u, 0u};
                    continue;
                }
                const TowerTwiddle& tw = stage_tw[st][fr.shift >> (st + 1u)];
                for (uint32_t i = 0; i < half; ++i) {
                    tower_r2_inv_gfni(fr.dst + static_cast<size_t>(i) * stride,
                                      fr.dst + static_cast<size_t>(i + half) * stride,
                                      tw, stride, pf_bytes, unroll);
                }
                --sp;
                continue;
            }
            const uint32_t step = fr.step;
            const uint32_t num_sub = uint32_t{1} << step;
            if (fr.child_idx < num_sub) {
                const uint32_t s = fr.child_idx++;
                const uint32_t sub_q = fr.q - step;
                const uint32_t sub_sz = uint32_t{1} << sub_q;
                frames[sp++] = {fr.dst + static_cast<size_t>(s * sub_sz) * stride,
                                fr.local_off + s * sub_sz, sub_q, fr.shift + s * sub_sz,
                                sub_sz, 0u, 0u, 0u, 0u};
                continue;
            }
            exec_top_ifft_step(fr.dst, fr.q, fr.shift, stride, step,
                               (fr.flags & 1u) != 0u, (fr.flags & 2u) != 0u);
            --sp;
        }
    }

    // Cooperative final-stage XOR-acc variants for Hybrid2DCCD / ButterflyParallel.
    [[nodiscard]] bool par_stage_r2_ifft_xor_acc(uint8_t* acc,
                                   const uint8_t* tmp,
                                   uint32_t size,
                                   uint32_t shift,
                                   uint32_t st,
                                   size_t stride,
                                   uint32_t in_lim,
                                   uint32_t lt,
                                   uint32_t ts,
                                   SpinBarrier* bar) const noexcept {
        if (st >= 16u) return true;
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
        if (!barrier_sync_r2b(bar)) return false;
        return true;
    }

    [[nodiscard]] bool par_stage_sub_r8_inv_xor_acc(uint8_t* acc,
                                      const uint8_t* tmp,
                                      uint32_t size,
                                      uint32_t shift,
                                      uint32_t st_lo,
                                      size_t stride,
                                      uint32_t lt,
                                      uint32_t ts,
                                      SpinBarrier* bar) const noexcept {
        if (st_lo >= 14u) return true;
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
        if (!barrier_sync_r2b(bar)) return false;
        return true;
    }

#if defined(CHEETAH_INSTANTIATE_AVX512_GFNI)
    [[nodiscard]] bool par_stage_tower_r8_inv_xor_acc(uint8_t* acc,
                                        const uint8_t* tmp,
                                        uint32_t size,
                                        uint32_t shift,
                                        uint32_t st_lo,
                                        size_t stride,
                                        uint32_t lt,
                                        uint32_t ts,
                                        SpinBarrier* bar) const noexcept {
        if (st_lo >= 14u) return true;
        const uint32_t eighth = uint32_t{1} << st_lo;
        const uint32_t total_g = size >> 3;
        const uint32_t gb = (total_g * lt) / ts;
        const uint32_t ge = (total_g * (lt + 1u)) / ts;
        const size_t row_step = static_cast<size_t>(eighth) * stride;
        for (uint32_t g = gb; g < ge; ++g) {
            const uint32_t grp = g >> st_lo;
            const uint32_t off = g & (eighth - 1u);
            const uint32_t r = grp << (st_lo + 3u);
            const uint32_t base_s = shift + r;
            const TowerTwiddle tw7[7] = {
                stage_tw[st_lo + 2u][base_s >> (st_lo + 3u)],
                stage_tw[st_lo + 1u][base_s >> (st_lo + 2u)],
                stage_tw[st_lo + 1u][(base_s + 4u * eighth) >> (st_lo + 2u)],
                stage_tw[st_lo][base_s >> (st_lo + 1u)],
                stage_tw[st_lo][(base_s + 2u * eighth) >> (st_lo + 1u)],
                stage_tw[st_lo][(base_s + 4u * eighth) >> (st_lo + 1u)],
                stage_tw[st_lo][(base_s + 6u * eighth) >> (st_lo + 1u)],
            };
            tower_r8_inv_xor_acc_gfni(acc + static_cast<size_t>(r + off) * stride,
                                      tmp + static_cast<size_t>(r + off) * stride,
                                      row_step, tw7, stride);
        }
        if (!barrier_sync_r2b(bar)) return false;
        return true;
    }
#endif

    [[nodiscard]] bool par_stage_r4_inv_xor_acc(uint8_t* acc,
                                  const uint8_t* tmp,
                                  uint32_t size,
                                  uint32_t shift,
                                  uint32_t st_lo,
                                  size_t stride,
                                  bool all_sub,
                                  uint32_t lt,
                                  uint32_t ts,
                                  SpinBarrier* bar) const noexcept {
        if (st_lo >= 15u) return true;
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
        if (!barrier_sync_r2b(bar)) return false;
        return true;
    }

    [[nodiscard]] bool ifft_slab_from_ptrs(uint8_t* dst,
                             R2bPtrSlice base_ptrs,
                             const uint8_t* skip_mask,
                             uint32_t valid_count,
                             size_t byte_off,
                             uint32_t size,
                             uint32_t shift,
                             size_t stride,
                             uint32_t in_lim,
                             uint32_t lt,
                             uint32_t ts,
                             SpinBarrier* bar,
                             uint8_t ptr_load_mode = 0u) const noexcept {
        if (in_lim == 0) return true;
        const uint32_t q = log2_pow2_u32(size);
        if (ts <= 1u || !bar) {
            ifft_serial_rec_from_ptrs(dst, base_ptrs, skip_mask, valid_count, 0u, byte_off, q,
                                      shift, stride, in_lim, ptr_load_mode);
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
                ifft_serial_rec_from_ptrs(dst + static_cast<size_t>(my_off) * stride, base_ptrs,
                                          skip_mask, valid_count, my_off, byte_off, sub_q,
                                          shift + my_off, stride, my_lim, ptr_load_mode);
            }
            if (!barrier_sync_r2b(bar)) return false;

            if (in_lim < size) {
                for (uint32_t st = sub_q; st < q; ++st) {
                    if (!par_stage_r2_ifft(dst, size, shift, st, stride, in_lim, lt, ts, bar)) return false;
                }
            } else {
                uint32_t st = sub_q;
                while (st < q) {
                    const uint32_t rem = q - st;
                    const StageRadix sr = stage_radices[st];
                    const bool sub3 = (rem >= 3u && sr == StageRadix::Radix8) &&
                                      is_subfield_stage_in_block(st, shift, q) &&
                                      is_subfield_stage_in_block(st + 1u, shift, q) &&
                                      is_subfield_stage_in_block(st + 2u, shift, q);
#if defined(CHEETAH_INSTANTIATE_AVX512_GFNI)
                    if (sub3 || (rem >= 3u && sr == StageRadix::Radix8 && (rem % 3u) == 0u)) {
                        if (sub3) {
                            if (!par_stage_sub_r8(dst, size, shift, st, stride, false, lt, ts, bar)) return false;
                        } else {
                            if (!par_stage_tower_r8(dst, size, shift, st, stride, false, lt, ts, bar)) return false;
                        }
                        st += 3u;
                    } else if (rem >= 2u &&
#else
                    if (sub3) {
                        if (!par_stage_sub_r8(dst, size, shift, st, stride, false, lt, ts, bar)) return false;
                        st += 3u;
                    } else if (rem >= 2u &&
#endif
                               (sr == StageRadix::Radix4_Cantor || sr == StageRadix::Radix8 ||
                                sr == StageRadix::Radix4_DecoupledF4)) {
                        const bool sub = is_subfield_stage_in_block(st, shift, q) &&
                                         is_subfield_stage_in_block(st + 1u, shift, q);
                        const bool allow_f4 = (f4_omega[st] != 0u);
                        if (!par_stage_r4(dst, size, shift, st, stride, false, allow_f4, sub, lt, ts, bar)) return false;
                        st += 2u;
                    } else {
                        if (!par_stage_r2_ifft(dst, size, shift, st, stride, size, lt, ts, bar)) return false;
                        st += 1u;
                    }
                }
            }
            return true;
        }

        // General non-pow2 team: load only [0..in_lim) (ZERO dead memset on [in_lim..size)!).
        for (uint32_t i = lt; i < in_lim; i += ts) {
            const uint8_t* p = (i < valid_count && (!skip_mask || skip_mask[i] == 0u))
                                   ? base_ptrs.get(i)
                                   : nullptr;
            if (p != nullptr) {
                copy_mem_avx2(dst + static_cast<size_t>(i) * stride, p + byte_off, stride);
            } else {
                std::memset(dst + static_cast<size_t>(i) * stride, 0, stride);
            }
        }
        if (!barrier_sync_r2b(bar)) return false;
        if (!ifft_slab(dst, size, shift, stride, in_lim, lt, ts, bar)) return false;
        return true;
    }

    [[nodiscard]] inline bool ifft_slab_from_ptrs(uint8_t* dst,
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
                                    SpinBarrier* bar,
                                    uint8_t ptr_load_mode = 0u) const noexcept {
        if (!ifft_slab_from_ptrs(dst, R2bPtrSlice{base_ptrs, nullptr, 0u}, skip_mask, valid_count,
                            byte_off, size, shift, stride, in_lim, lt, ts, bar, ptr_load_mode)) return false;
        return true;
    }

    // Zero-copy IFFT from caller pointers WITH top stage fused directly into `acc ^= IFFT(...)`!
    [[nodiscard]] bool ifft_slab_from_ptrs_xor_acc(uint8_t* acc,
                                     uint8_t* tmp,
                                     R2bPtrSlice base_ptrs,
                                     const uint8_t* skip_mask,
                                     uint32_t valid_count,
                                     size_t byte_off,
                                     uint32_t size,
                                     uint32_t shift,
                                     size_t stride,
                                     uint32_t in_lim,
                                     uint32_t lt,
                                     uint32_t ts,
                                     SpinBarrier* bar,
                                     uint8_t ptr_load_mode = 0u) const noexcept {
        if (in_lim == 0) return true;
        const uint32_t q = log2_pow2_u32(size);
        if (ts <= 1u || !bar) {
            if (size == 1u) {
                const uint8_t* p = (valid_count > 0 && (!skip_mask || skip_mask[0] == 0u))
                                       ? base_ptrs.get(0u)
                                       : nullptr;
                if (p != nullptr) {
                    xor_mem_avx2(acc, p + byte_off, stride);
                }
                return true;
            }
            if (in_lim < size) {
                const uint32_t half = size >> 1;
                const uint32_t st = q - 1u;
                const TowerTwiddle& tw = stage_tw[st][shift >> (st + 1u)];
                if (in_lim <= half) {
                    ifft_serial_rec_from_ptrs(tmp, base_ptrs, skip_mask, valid_count, 0u, byte_off,
                                              q - 1u, shift, stride, in_lim, ptr_load_mode);
                    for (uint32_t i = 0; i < half; ++i) {
                        tower_r2_inv_zero_hi_xor_acc_gfni(
                            acc + static_cast<size_t>(i) * stride,
                            acc + static_cast<size_t>(i + half) * stride,
                            tmp + static_cast<size_t>(i) * stride, tw, alpha, stride);
                    }
                } else {
                    ifft_serial_rec_from_ptrs(tmp, base_ptrs, skip_mask, valid_count, 0u, byte_off,
                                              q - 1u, shift, stride, half, ptr_load_mode);
                    ifft_serial_rec_from_ptrs(tmp + static_cast<size_t>(half) * stride, base_ptrs,
                                              skip_mask, valid_count, half, byte_off, q - 1u,
                                              shift + half, stride, in_lim - half, ptr_load_mode);
                    for (uint32_t i = 0; i < half; ++i) {
                        tower_r2_inv_xor_acc_gfni(
                            acc + static_cast<size_t>(i) * stride,
                            acc + static_cast<size_t>(i + half) * stride,
                            tmp + static_cast<size_t>(i) * stride,
                            tmp + static_cast<size_t>(i + half) * stride, tw, stride);
                    }
                }
                return true;
            }
            uint32_t step = 1u;
            bool use_f4 = false;
            bool all_sub = false;
            choose_step(q, shift, step, use_f4, all_sub);
            if (q == step) {
                ifft_serial_rec_from_ptrs(tmp, base_ptrs, skip_mask, valid_count, 0u, byte_off, q,
                                          shift, stride, size, ptr_load_mode);
                xor_mem_avx2(acc, tmp, static_cast<size_t>(size) * stride);
                return true;
            }
            const uint32_t sub_q = q - step;
            const uint32_t sub_sz = uint32_t{1} << sub_q;
            const uint32_t num_sub = uint32_t{1} << step;
            for (uint32_t s = 0; s < num_sub; ++s) {
                ifft_serial_rec_from_ptrs(tmp + static_cast<size_t>(s * sub_sz) * stride, base_ptrs,
                                          skip_mask, valid_count, s * sub_sz, byte_off, sub_q,
                                          shift + s * sub_sz, stride, sub_sz, ptr_load_mode);
            }
            if (!exec_top_ifft_step_xor_acc(acc, tmp, q, shift, stride, step, use_f4, all_sub)) {
                exec_top_ifft_step(tmp, q, shift, stride, step, use_f4, all_sub);
                xor_mem_avx2(acc, tmp, static_cast<size_t>(size) * stride);
            }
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
                ifft_serial_rec_from_ptrs(tmp + static_cast<size_t>(my_off) * stride, base_ptrs,
                                          skip_mask, valid_count, my_off, byte_off, sub_q,
                                          shift + my_off, stride, my_lim, ptr_load_mode);
            }
            if (!barrier_sync_r2b(bar)) return false;

            if (in_lim < size) {
                for (uint32_t st = sub_q; st + 1u < q; ++st) {
                    if (!par_stage_r2_ifft(tmp, size, shift, st, stride, in_lim, lt, ts, bar)) return false;
                }
                if (!par_stage_r2_ifft_xor_acc(acc, tmp, size, shift, q - 1u, stride, in_lim, lt, ts, bar)) return false;
                return true;
            }
            uint32_t st = sub_q;
            while (st < q) {
                const uint32_t rem = q - st;
                const StageRadix sr = stage_radices[st];
                const bool sub3 = (rem >= 3u && sr == StageRadix::Radix8) &&
                                  is_subfield_stage_in_block(st, shift, q) &&
                                  is_subfield_stage_in_block(st + 1u, shift, q) &&
                                  is_subfield_stage_in_block(st + 2u, shift, q);
#if defined(CHEETAH_INSTANTIATE_AVX512_GFNI)
                if (sub3 || (rem >= 3u && sr == StageRadix::Radix8 && (rem % 3u) == 0u)) {
                    if (rem == 3u) {
                        if (sub3) {
                            if (!par_stage_sub_r8_inv_xor_acc(acc, tmp, size, shift, st, stride, lt, ts, bar)) return false;
                        } else {
                            if (!par_stage_tower_r8_inv_xor_acc(acc, tmp, size, shift, st, stride, lt, ts, bar)) return false;
                        }
                    } else {
                        if (sub3) {
                            if (!par_stage_sub_r8(tmp, size, shift, st, stride, false, lt, ts, bar)) return false;
                        } else {
                            if (!par_stage_tower_r8(tmp, size, shift, st, stride, false, lt, ts, bar)) return false;
                        }
                    }
                    st += 3u;
                } else if (rem >= 2u &&
#else
                if (sub3) {
                    if (rem == 3u) {
                        if (!par_stage_sub_r8_inv_xor_acc(acc, tmp, size, shift, st, stride, lt, ts, bar)) return false;
                    } else {
                        if (!par_stage_sub_r8(tmp, size, shift, st, stride, false, lt, ts, bar)) return false;
                    }
                    st += 3u;
                } else if (rem >= 2u &&
#endif
                           (sr == StageRadix::Radix4_Cantor || sr == StageRadix::Radix8 ||
                            sr == StageRadix::Radix4_DecoupledF4)) {
                    const bool sub = is_subfield_stage_in_block(st, shift, q) &&
                                     is_subfield_stage_in_block(st + 1u, shift, q);
                    if (rem == 2u) {
                        // Top stage ALWAYS uses fused Cantor XOR-acc (0 extra barrier & XOR pass!).
                        if (!par_stage_r4_inv_xor_acc(acc, tmp, size, shift, st, stride, sub, lt, ts, bar)) return false;
                    } else {
                        const bool allow_f4 = (f4_omega[st] != 0u);
                        if (!par_stage_r4(tmp, size, shift, st, stride, false, allow_f4, sub, lt, ts, bar)) return false;
                    }
                    st += 2u;
                } else {
                    if (rem == 1u) {
                        if (!par_stage_r2_ifft_xor_acc(acc, tmp, size, shift, st, stride, size, lt, ts, bar)) return false;
                    } else {
                        if (!par_stage_r2_ifft(tmp, size, shift, st, stride, size, lt, ts, bar)) return false;
                    }
                    st += 1u;
                }
            }
            return true;
        }

        if (!ifft_slab_from_ptrs(tmp, base_ptrs, skip_mask, valid_count, byte_off, size, shift, stride,
                            in_lim, lt, ts, bar, ptr_load_mode)) return false;
        for (uint32_t i = lt; i < size; i += ts) {
            xor_mem_avx2(acc + static_cast<size_t>(i) * stride,
                         tmp + static_cast<size_t>(i) * stride, stride);
        }
        if (!barrier_sync_r2b(bar)) return false;
        return true;
    }

    [[nodiscard]] inline bool ifft_slab_from_ptrs_xor_acc(uint8_t* acc,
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
                                            SpinBarrier* bar,
                                            uint8_t ptr_load_mode = 0u) const noexcept {
        if (!ifft_slab_from_ptrs_xor_acc(acc, tmp, R2bPtrSlice{base_ptrs, nullptr, 0u}, skip_mask,
                                    valid_count, byte_off, size, shift, stride, in_lim, lt, ts,
                                    bar, ptr_load_mode)) return false;
        return true;
    }

    // Out-of-place forward FFT leaving `src` (h_later / coeffs) immutable with ZERO copy_mem_avx2!
    [[nodiscard]] bool par_stage_r2_fft_oop(uint8_t* dst,
                              const uint8_t* src,
                              uint32_t size,
                              uint32_t shift,
                              uint32_t st,
                              size_t stride,
                              uint32_t out_lim,
                              uint32_t lt,
                              uint32_t ts,
                              SpinBarrier* bar) const noexcept {
        if (st >= 16u) return true;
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
        if (!barrier_sync_r2b(bar)) return false;
        return true;
    }

    [[nodiscard]] bool par_stage_sub_r8_fwd_oop(uint8_t* dst,
                                  const uint8_t* src,
                                  uint32_t size,
                                  uint32_t shift,
                                  uint32_t st_lo,
                                  size_t stride,
                                  uint32_t lt,
                                  uint32_t ts,
                                  SpinBarrier* bar) const noexcept {
        if (st_lo >= 14u) return true;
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
        if (!barrier_sync_r2b(bar)) return false;
        return true;
    }

#if defined(CHEETAH_INSTANTIATE_AVX512_GFNI)
    [[nodiscard]] bool par_stage_tower_r8_fwd_oop(uint8_t* dst,
                                    const uint8_t* src,
                                    uint32_t size,
                                    uint32_t shift,
                                    uint32_t st_lo,
                                    size_t stride,
                                    uint32_t lt,
                                    uint32_t ts,
                                    SpinBarrier* bar) const noexcept {
        if (st_lo >= 14u) return true;
        const uint32_t eighth = uint32_t{1} << st_lo;
        const uint32_t total_g = size >> 3;
        const uint32_t gb = (total_g * lt) / ts;
        const uint32_t ge = (total_g * (lt + 1u)) / ts;
        const size_t row_step = static_cast<size_t>(eighth) * stride;
        for (uint32_t g = gb; g < ge; ++g) {
            const uint32_t grp = g >> st_lo;
            const uint32_t off = g & (eighth - 1u);
            const uint32_t r = grp << (st_lo + 3u);
            const uint32_t base_s = shift + r;
            const TowerTwiddle tw7[7] = {
                stage_tw[st_lo + 2u][base_s >> (st_lo + 3u)],
                stage_tw[st_lo + 1u][base_s >> (st_lo + 2u)],
                stage_tw[st_lo + 1u][(base_s + 4u * eighth) >> (st_lo + 2u)],
                stage_tw[st_lo][base_s >> (st_lo + 1u)],
                stage_tw[st_lo][(base_s + 2u * eighth) >> (st_lo + 1u)],
                stage_tw[st_lo][(base_s + 4u * eighth) >> (st_lo + 1u)],
                stage_tw[st_lo][(base_s + 6u * eighth) >> (st_lo + 1u)],
            };
            tower_r8_fwd_oop_gfni(dst + static_cast<size_t>(r + off) * stride,
                                  src + static_cast<size_t>(r + off) * stride,
                                  row_step, tw7, stride);
        }
        if (!barrier_sync_r2b(bar)) return false;
        return true;
    }
#endif

    [[nodiscard]] bool fft_slab_from_src(uint8_t* dst,
                           const uint8_t* src,
                           uint32_t size,
                           uint32_t shift,
                           size_t stride,
                           uint32_t out_lim,
                           uint32_t lt,
                           uint32_t ts,
                           SpinBarrier* bar) const noexcept {
        if (out_lim == 0) return true;
        if (size <= 1u) {
            if (lt == 0) copy_mem_avx2(dst, src, stride);
            if (ts > 1u && !barrier_sync_r2b(bar)) return false;
            return true;
        }
        const uint32_t q = log2_pow2_u32(size);
        if (ts <= 1u || !bar) {
            if (out_lim == size && q >= 3u && stage_radices[q - 1u] == StageRadix::Radix8) {
                const bool sub3 = is_subfield_stage_in_block(q - 1u, shift, q) &&
                                  is_subfield_stage_in_block(q - 2u, shift, q) &&
                                  is_subfield_stage_in_block(q - 3u, shift, q);
                if (sub3) {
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
                    return true;
                }
#if defined(CHEETAH_INSTANTIATE_AVX512_GFNI)
                const uint32_t eighth = size >> 3;
                const TowerTwiddle tw7[7] = {
                    stage_tw[q - 1u][shift >> q],
                    stage_tw[q - 2u][shift >> (q - 1u)],
                    stage_tw[q - 2u][(shift + 4u * eighth) >> (q - 1u)],
                    stage_tw[q - 3u][shift >> (q - 2u)],
                    stage_tw[q - 3u][(shift + 2u * eighth) >> (q - 2u)],
                    stage_tw[q - 3u][(shift + 4u * eighth) >> (q - 2u)],
                    stage_tw[q - 3u][(shift + 6u * eighth) >> (q - 2u)],
                };
                const size_t row_step = static_cast<size_t>(eighth) * stride;
                for (uint32_t i = 0; i < eighth; ++i) {
                    tower_r8_fwd_oop_gfni(dst + static_cast<size_t>(i) * stride,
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
                return true;
#endif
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
            return true;
        }

        const bool pow2_ts = (ts & (ts - 1u)) == 0;
        if (pow2_ts && size >= ts) {
            const uint32_t p = log2_pow2_u32(ts);
            const uint32_t sub_q = q - p;
            const uint32_t sub_sz = size >> p;
            if (out_lim < size) {
                if (!par_stage_r2_fft_oop(dst, src, size, shift, q - 1u, stride, out_lim, lt, ts, bar)) return false;
                for (uint32_t s = 1u; s < p; ++s) {
                    if (!par_stage_r2_fft(dst, size, shift, q - 1u - s, stride, out_lim, lt, ts, bar)) return false;
                }
            } else {
                uint32_t cur_q = q;
                const bool top_sub3 = (p >= 3u && stage_radices[cur_q - 1u] == StageRadix::Radix8) &&
                                      is_subfield_stage_in_block(cur_q - 1u, shift, q) &&
                                      is_subfield_stage_in_block(cur_q - 2u, shift, q) &&
                                      is_subfield_stage_in_block(cur_q - 3u, shift, q);
#if defined(CHEETAH_INSTANTIATE_AVX512_GFNI)
                if (p >= 3u && stage_radices[cur_q - 1u] == StageRadix::Radix8) {
                    if (top_sub3) {
                        if (!par_stage_sub_r8_fwd_oop(dst, src, size, shift, cur_q - 3u, stride, lt, ts, bar)) return false;
                    } else {
                        if (!par_stage_tower_r8_fwd_oop(dst, src, size, shift, cur_q - 3u, stride, lt, ts, bar)) return false;
                    }
                    cur_q -= 3u;
                } else {
                    if (!par_stage_r2_fft_oop(dst, src, size, shift, cur_q - 1u, stride, size, lt, ts, bar)) return false;
                    cur_q -= 1u;
                }
#else
                if (top_sub3) {
                    if (!par_stage_sub_r8_fwd_oop(dst, src, size, shift, cur_q - 3u, stride, lt, ts, bar)) return false;
                    cur_q -= 3u;
                } else {
                    if (!par_stage_r2_fft_oop(dst, src, size, shift, cur_q - 1u, stride, size, lt, ts, bar)) return false;
                    cur_q -= 1u;
                }
#endif
                while (cur_q > sub_q) {
                    const uint32_t rem = cur_q - sub_q;
                    const StageRadix sr = stage_radices[cur_q - 1u];
                    const bool sub3 = (rem >= 3u && sr == StageRadix::Radix8) &&
                                      is_subfield_stage_in_block(cur_q - 1u, shift, q) &&
                                      is_subfield_stage_in_block(cur_q - 2u, shift, q) &&
                                      is_subfield_stage_in_block(cur_q - 3u, shift, q);
#if defined(CHEETAH_INSTANTIATE_AVX512_GFNI)
                    if (sub3 || (rem >= 3u && sr == StageRadix::Radix8 && (rem % 3u) == 0u)) {
                        if (sub3) {
                            if (!par_stage_sub_r8(dst, size, shift, cur_q - 3u, stride, true, lt, ts, bar)) return false;
                        } else {
                            if (!par_stage_tower_r8(dst, size, shift, cur_q - 3u, stride, true, lt, ts, bar)) return false;
                        }
                        cur_q -= 3u;
                    } else if (rem >= 2u &&
#else
                    if (sub3) {
                        if (!par_stage_sub_r8(dst, size, shift, cur_q - 3u, stride, true, lt, ts, bar)) return false;
                        cur_q -= 3u;
                    } else if (rem >= 2u &&
#endif
                               (sr == StageRadix::Radix4_Cantor || sr == StageRadix::Radix8 ||
                                sr == StageRadix::Radix4_DecoupledF4)) {
                        const bool sub = is_subfield_stage_in_block(cur_q - 1u, shift, q) &&
                                         is_subfield_stage_in_block(cur_q - 2u, shift, q);
                        const bool allow_f4 = (f4_omega[cur_q - 2u] != 0u);
                        if (!par_stage_r4(dst, size, shift, cur_q - 2u, stride, true, allow_f4, sub, lt, ts, bar)) return false;
                        cur_q -= 2u;
                    } else {
                        if (!par_stage_r2_fft(dst, size, shift, cur_q - 1u, stride, size, lt, ts, bar)) return false;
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
            if (!barrier_sync_r2b(bar)) return false;
            return true;
        }

        if (!par_stage_r2_fft_oop(dst, src, size, shift, q - 1u, stride, out_lim, lt, ts, bar)) return false;
        for (uint32_t s = 1u; s < q; ++s) {
            if (!par_stage_r2_fft(dst, size, shift, q - 1u - s, stride, out_lim, lt, ts, bar)) return false;
        }
        return true;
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
                                uint32_t out_lim,
                                bool nt_store,
                                bool seq_nt = false) const noexcept {
        if (out_lim == 0) return;
        if (q == 0) {
            if (local_off < valid_count && (!write_mask || write_mask[local_off] != 0u)) {
                store_shard_slice(dst_ptrs[local_off], slab, byte_off, stride, nt_store);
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
                                       q - 1u, shift, stride, out_lim, nt_store, seq_nt);
            } else {
                for (uint32_t i = 0; i < half; ++i) {
                    tower_r2_fwd_gfni(slab + static_cast<size_t>(i) * stride,
                                      slab + static_cast<size_t>(i + half) * stride,
                                      tw, stride, pf_bytes, unroll);
                }
                fft_serial_rec_to_ptrs(slab, dst_ptrs, write_mask, valid_count, local_off, byte_off,
                                       q - 1u, shift, stride, half, nt_store, seq_nt);
                fft_serial_rec_to_ptrs(slab + static_cast<size_t>(half) * stride, dst_ptrs,
                                       write_mask, valid_count, local_off + half, byte_off,
                                       q - 1u, shift + half, stride, out_lim - half, nt_store,
                                       seq_nt);
            }
            return;
        }

        uint32_t step = 1u;
        bool use_f4 = false;
        bool all_sub = false;
        choose_step(q, shift, step, use_f4, all_sub);
        if (q == step) {
            if (!nt_store || !seq_nt) {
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
                    const bool eff_nt8 = nt_store && r2b16_all_dsts_aligned64(d8, 8u, 0u, wmask);
                    sub_r8_fwd_to_ptrs_gfni(slab, stride, d8, wmask, tw7, stride, eff_nt8);
                    return;
                }
#if defined(CHEETAH_INSTANTIATE_AVX512_GFNI)
                if (q == 3u) {
                    uint8_t* d8[8];
                    const uint8_t wmask =
                        resolve_dst_ptrs(dst_ptrs, write_mask, valid_count, local_off, byte_off, 8u, d8);
                    const TowerTwiddle tw7[7] = {
                        stage_tw[2][shift >> 3],
                        stage_tw[1][shift >> 2],
                        stage_tw[1][(shift + 4u) >> 2],
                        stage_tw[0][shift >> 1],
                        stage_tw[0][(shift + 2u) >> 1],
                        stage_tw[0][(shift + 4u) >> 1],
                        stage_tw[0][(shift + 6u) >> 1],
                    };
                    const bool eff_nt8 = nt_store && r2b16_all_dsts_aligned64(d8, 8u, 0u, wmask);
                    tower_r8_fwd_to_ptrs_gfni(slab, stride, d8, wmask, tw7, stride, eff_nt8);
                    return;
                }
#endif
                if (q == 2u && all_sub && !use_f4) {
                    uint8_t* d4[4];
                    const uint8_t wmask =
                        resolve_dst_ptrs(dst_ptrs, write_mask, valid_count, local_off, byte_off, 4u, d4);
                    const uint8_t m02 = stage_tw[1][shift >> 2].k0;
                    const uint8_t m01 = stage_tw[0][shift >> 1].k0;
                    const uint8_t m23 = stage_tw[0][(shift + 2u) >> 1].k0;
                    const bool eff_nt4 = nt_store && r2b16_all_dsts_aligned64(d4, 4u, 0u, wmask);
                    sub_r4_cantor_fwd_to_ptrs_gfni(slab, stride, d4, wmask, m02, m01, m23, stride,
                                                   eff_nt4);
                    return;
                }
            }
            exec_top_fft_step(slab, q, shift, stride, step, use_f4, all_sub);
            for (uint32_t k = 0; k < size; ++k) {
                const uint32_t idx = local_off + k;
                if (idx < valid_count && (!write_mask || write_mask[idx] != 0u)) {
                    store_shard_slice(dst_ptrs[idx], slab + static_cast<size_t>(k) * stride,
                                      byte_off, stride, nt_store);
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
                                   sub_q, shift + s * sub_sz, stride, sub_sz, nt_store, seq_nt);
        }
    }

    [[nodiscard]] bool fft_slab_to_ptrs(uint8_t* slab,
                          uint8_t* const* dst_ptrs,
                          const uint8_t* write_mask,
                          uint32_t valid_count,
                          size_t byte_off,
                          uint32_t size,
                          uint32_t shift,
                          size_t stride,
                          uint32_t out_lim,
                          bool nt_store,
                          uint32_t lt,
                          uint32_t ts,
                          SpinBarrier* bar,
                          bool seq_nt = false) const noexcept {
        if (out_lim == 0) return true;
        const uint32_t q = log2_pow2_u32(size);
        if (ts <= 1u || !bar) {
            fft_serial_rec_to_ptrs(slab, dst_ptrs, write_mask, valid_count, 0u, byte_off, q,
                                   shift, stride, out_lim, nt_store, seq_nt);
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
                    const bool sub3 = (rem >= 3u && sr == StageRadix::Radix8) &&
                                      is_subfield_stage_in_block(cur_q - 1u, shift, q) &&
                                      is_subfield_stage_in_block(cur_q - 2u, shift, q) &&
                                      is_subfield_stage_in_block(cur_q - 3u, shift, q);
#if defined(CHEETAH_INSTANTIATE_AVX512_GFNI)
                    if (sub3 || (rem >= 3u && sr == StageRadix::Radix8 && (rem % 3u) == 0u)) {
                        if (sub3) {
                            if (!par_stage_sub_r8(slab, size, shift, cur_q - 3u, stride, true, lt, ts, bar)) return false;
                        } else {
                            if (!par_stage_tower_r8(slab, size, shift, cur_q - 3u, stride, true, lt, ts, bar)) return false;
                        }
                        cur_q -= 3u;
                    } else if (rem >= 2u &&
#else
                    if (sub3) {
                        if (!par_stage_sub_r8(slab, size, shift, cur_q - 3u, stride, true, lt, ts, bar)) return false;
                        cur_q -= 3u;
                    } else if (rem >= 2u &&
#endif
                               (sr == StageRadix::Radix4_Cantor || sr == StageRadix::Radix8 ||
                                sr == StageRadix::Radix4_DecoupledF4)) {
                        const bool sub = is_subfield_stage_in_block(cur_q - 1u, shift, q) &&
                                         is_subfield_stage_in_block(cur_q - 2u, shift, q);
                        const bool allow_f4 = (f4_omega[cur_q - 2u] != 0u);
                        if (!par_stage_r4(slab, size, shift, cur_q - 2u, stride, true, allow_f4, sub, lt, ts, bar)) return false;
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
                fft_serial_rec_to_ptrs(slab + static_cast<size_t>(my_off) * stride, dst_ptrs,
                                       write_mask, valid_count, my_off, byte_off, sub_q,
                                       shift + my_off, stride, my_lim, nt_store, seq_nt);
            }
            if (!barrier_sync_r2b(bar)) return false;
            return true;
        }

        if (!fft_slab(slab, size, shift, stride, out_lim, lt, ts, bar)) return false;
        for (uint32_t r = lt; r < out_lim; r += ts) {
            if (r < valid_count && (!write_mask || write_mask[r] != 0u)) {
                store_shard_slice(dst_ptrs[r], slab + static_cast<size_t>(r) * stride, byte_off,
                                  stride, nt_store);
            }
        }
        if (!barrier_sync_r2b(bar)) return false;
        return true;
    }

    // ========================================================================
    // Zero-Allocation Decode Metadata Prefix & Adaptive 4-Strategy Dispatcher
    // ========================================================================

    struct ErasedItem {
        uint32_t index;  // local row index within block [0..T)
        uint32_t slot;   // user shard index [0..N), or UINT32_MAX for punctured Block-0 slot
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
        uint32_t erased_out_lim;
        uint32_t item_begin;
        uint32_t item_count;
        TowerTwiddle factor_tw;
    };

    // Stage-3 #6B: Mask-Guided Recursive Subtree-Skipping FFT with tw^1 right-only pruning.
    // Compacting recursion writes right-only half-butterflies into buf[0..half-1] and invokes
    // `leaf_fn(tb, buf)` directly at cq == 0 (NEVER indexes eval_buf[local_i]!).
    template <typename LeafFn>
    void fft_sparse_rec(uint8_t* buf,
                        uint32_t cq,
                        uint32_t cshift,
                        size_t stride,
                        uint32_t local_base,
                        const ErasedItem* targets,
                        uint32_t tb,
                        uint32_t te,
                        LeafFn&& leaf_fn) const noexcept {
        if (tb >= te) return;
        if (cq == 0u) {
            leaf_fn(tb, buf);
            return;
        }
        if (cq > 16u) return;
        const uint32_t half = uint32_t{1} << (cq - 1u);
        const uint32_t mid_idx = local_base + half;
        uint32_t tm = tb;
        while (tm < te && targets[tm].index < mid_idx) ++tm;
        const bool has_lo = (tm > tb);
        const bool has_hi = (tm < te);
        const uint32_t st = cq - 1u;
        if (has_lo && !has_hi) {
            const TowerTwiddle& tw = stage_tw[st][cshift >> cq];
            for (uint32_t i = 0u; i < half; ++i) {
                tower_r2_fwd_lo_only_gfni(buf + static_cast<size_t>(i) * stride,
                                          buf + static_cast<size_t>(i + half) * stride,
                                          tw, stride);
            }
            fft_sparse_rec(buf, cq - 1u, cshift, stride, local_base, targets, tb, tm, leaf_fn);
        } else if (has_hi && !has_lo) {
            // Apply ^ 1 to raw field twiddle BEFORE make_tower_twiddle!
            const uint16_t raw_tw1 = static_cast<uint16_t>(stage_tw_raw[st][cshift >> cq] ^ 1u);
            const TowerTwiddle tw1 = make_tower_twiddle(raw_tw1, alpha);
            for (uint32_t i = 0u; i < half; ++i) {
                tower_r2_fwd_lo_only_gfni(buf + static_cast<size_t>(i) * stride,
                                          buf + static_cast<size_t>(i + half) * stride,
                                          tw1, stride);
            }
            fft_sparse_rec(buf, cq - 1u, cshift + half, stride, local_base + half,
                           targets, tm, te, leaf_fn);
        } else {
            // Dense-subtree handoff: once target density >= 1/4, drop into fused R8/R4 FFT!
            const uint32_t size = uint32_t{1} << cq;
            if ((te - tb) * 4u >= size) {
                const uint32_t lim =
                    static_cast<uint32_t>(targets[te - 1u].index - local_base) + 1u;
                fft_serial_rec(buf, cq, cshift, stride, lim);
                for (uint32_t idx = tb; idx < te; ++idx) {
                    const uint32_t phys = static_cast<uint32_t>(targets[idx].index - local_base);
                    leaf_fn(idx, buf + static_cast<size_t>(phys) * stride);
                }
                return;
            }
            const TowerTwiddle& tw = stage_tw[st][cshift >> cq];
            for (uint32_t i = 0u; i < half; ++i) {
                tower_r2_fwd_gfni(buf + static_cast<size_t>(i) * stride,
                                  buf + static_cast<size_t>(i + half) * stride,
                                  tw, stride, pf_bytes, unroll);
            }
            fft_sparse_rec(buf, cq - 1u, cshift, stride, local_base, targets, tb, tm, leaf_fn);
            fft_sparse_rec(buf + static_cast<size_t>(half) * stride, cq - 1u, cshift + half,
                           stride, local_base + half, targets, tm, te, leaf_fn);
        }
    }

    template <typename LeafFn>
    void fft_sparse_from_src_at(uint8_t* dst,
                                const uint8_t* src,
                                uint32_t cq,
                                uint32_t cshift,
                                size_t stride,
                                uint32_t local_base,
                                const ErasedItem* targets,
                                uint32_t count,
                                LeafFn&& leaf_fn) const noexcept {
        if (count == 0u) return;
        if (cq == 0u) {
            copy_mem_avx2(dst, src, stride);
            leaf_fn(0u, dst);
            return;
        }
        if (cq > 16u) return;
        const uint32_t half = uint32_t{1} << (cq - 1u);
        const uint32_t mid_idx = local_base + half;
        uint32_t tm = 0u;
        while (tm < count && targets[tm].index < mid_idx) ++tm;
        const bool has_lo = (tm > 0u);
        const bool has_hi = (tm < count);
        const uint32_t st = cq - 1u;
        if (has_lo && !has_hi) {
            const TowerTwiddle& tw = stage_tw[st][cshift >> cq];
            for (uint32_t i = 0u; i < half; ++i) {
                tower_r2_fwd_lo_only_oop_gfni(dst + static_cast<size_t>(i) * stride,
                                              src + static_cast<size_t>(i) * stride,
                                              src + static_cast<size_t>(i + half) * stride,
                                              tw, stride);
            }
            fft_sparse_rec(dst, cq - 1u, cshift, stride, local_base, targets, 0u, tm, leaf_fn);
        } else if (has_hi && !has_lo) {
            const uint16_t raw_tw1 = static_cast<uint16_t>(stage_tw_raw[st][cshift >> cq] ^ 1u);
            const TowerTwiddle tw1 = make_tower_twiddle_fast(raw_tw1);
            for (uint32_t i = 0u; i < half; ++i) {
                tower_r2_fwd_lo_only_oop_gfni(dst + static_cast<size_t>(i) * stride,
                                              src + static_cast<size_t>(i) * stride,
                                              src + static_cast<size_t>(i + half) * stride,
                                              tw1, stride);
            }
            fft_sparse_rec(dst, cq - 1u, cshift + half, stride, mid_idx, targets, tm, count, leaf_fn);
        } else {
            const TowerTwiddle& tw = stage_tw[st][cshift >> cq];
            for (uint32_t i = 0u; i < half; ++i) {
                tower_r2_fwd_oop_gfni(dst + static_cast<size_t>(i) * stride,
                                      dst + static_cast<size_t>(i + half) * stride,
                                      src + static_cast<size_t>(i) * stride,
                                      src + static_cast<size_t>(i + half) * stride,
                                      tw, stride);
            }
            fft_sparse_rec(dst, cq - 1u, cshift, stride, local_base, targets, 0u, tm, leaf_fn);
            fft_sparse_rec(dst + static_cast<size_t>(half) * stride, cq - 1u, cshift + half,
                           stride, mid_idx, targets, tm, count, leaf_fn);
        }
    }

    template <typename LeafFn>
    void fft_sparse_from_src(uint8_t* dst,
                             const uint8_t* src,
                             uint32_t cq,
                             uint32_t cshift,
                             size_t stride,
                             const ErasedItem* targets,
                             uint32_t count,
                             LeafFn&& leaf_fn) const noexcept {
        fft_sparse_from_src_at(dst, src, cq, cshift, stride, 0u, targets, count,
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
        const uint8_t* erased_mask, bool rec_all_b0) const noexcept {
        const uint32_t T = block;
        ReducedSubcoset full{T, block_dim, 0u, 0u, false};
        if (has_gl8_conj || T <= 1u) return full;

        const uint32_t mapped_k = has_spillover ? bulk_k : K;
        const uint32_t b = count_nonzero_u8_avx2(erased_mask, mapped_k, nullptr);
        const uint32_t g = has_spillover ? spill_d : 0u;
        const uint32_t need_avail = b + g;
        const uint32_t total_ep = count_nonzero_u8_avx2(erased_mask + K, M, nullptr);

        const uint32_t min_q = next_pow2_u32(std::max<uint32_t>(1u, need_avail));
        const bool crop_eligible =
            (use_planar && !has_gl8_conj && !has_spillover && gamma == 0u);
        for (uint32_t q = min_q; q < T; q <<= 1u) {
            bool found = false;
            uint32_t best_v = 0u;
            uint32_t best_ep_out = total_ep;
            uint32_t best_avail = 0u;
            uint32_t best_bucket = 3u;
            for (uint32_t v = 0u; v < T; v += q) {
                const uint32_t v_end = v + q;
                uint32_t ep_in = 0u;
                uint32_t avail_par = 0u;
                if (v < M) {
                    const uint32_t p1 = std::min(v_end, M);
                    ep_in = count_nonzero_u8_avx2(erased_mask + K + v, p1 - v, nullptr);
                    avail_par = (p1 - v) - ep_in;
                }
                uint32_t avail_tail = 0u;
                if (has_spillover && v_end > M) {
                    const uint32_t s0 = std::max(v, M);
                    const uint32_t sp_end = M + spill;
                    if (s0 < sp_end) {
                        const uint32_t sp1 = std::min(v_end, sp_end);
                        const uint32_t e_sp = count_nonzero_u8_avx2(
                            erased_mask + bulk_k + (s0 - M), sp1 - s0, nullptr);
                        avail_tail += (sp1 - s0) - e_sp;
                    }
                    if (v_end > sp_end) {
                        const uint32_t z0 = std::max(s0, sp_end);
                        avail_tail += (v_end - z0);
                    }
                }
                const uint32_t av = avail_par + avail_tail;
                if (av < need_avail) continue;
                const uint32_t ep_out = total_ep - ep_in;
                uint32_t bucket = 0u;
                if (rec_all_b0 && crop_eligible) {
                    bucket = (ep_out == 0u) ? 0u : ((ep_out <= 4u) ? 1u : 2u);
                }
                bool better = !found;
                if (!better) {
                    if (bucket != best_bucket) {
                        better = (bucket < best_bucket);
                    } else if (rec_all_b0 && ep_out != best_ep_out) {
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
                res.can_crop_bulk = (crop_eligible &&
                                     (!rec_all_b0 || (best_ep_out <= 4u && !bary_w_logs.empty())));
                return res;
            }
        }
        return full;
    }

    // Cropped bulk inverse transform I(T, q) with Carbon #1887 P0 shift fix (gamma == 0, planar):
    //   - Starts with cur_shift = (blk * T) ^ v, cur_q = block_dim, target q_dim < block_dim.
    //   - Exact twiddle at crop stage st: raw_w = stage_tw_raw[st][cur_shift >> (st+1)] ^ ((cur_shift >> st) & 1).
    //   - Right child uses cur_shift ^ half (XOR, NEVER +!).
    //   - Scratch requirement: (cur_q - q_dim) * q <= T / 2 rows ALWAYS (0 workspace growth,
    //     even under single_bulk_no_tmp() half-slab!).
    void ifft_cropped_serial_from_ptrs(uint8_t* dst,
                                       uint8_t* scratch,
                                       R2bPtrSlice base_ptrs,
                                       const uint8_t* skip_mask,
                                       uint32_t valid_count,
                                       uint32_t local_off,
                                       size_t byte_off,
                                       uint32_t cur_q,
                                       uint32_t q_dim,
                                       uint32_t cur_shift,
                                       size_t stride,
                                       uint32_t in_lim) const noexcept {
        if (cur_q > 16u || q_dim > cur_q) return;
        const uint32_t q_sz = uint32_t{1} << q_dim;
        const size_t q_bytes = static_cast<size_t>(q_sz) * stride;
        struct CroppedFrame {
            uint8_t* dst;
            uint8_t* scratch;
            uint32_t local_off;
            uint32_t cur_q;
            uint32_t cur_shift;
            uint32_t in_lim;
            uint16_t raw_w;
            uint8_t  stage;
        };
        CroppedFrame st_frames[18];
        uint32_t sp = 0u;
        st_frames[sp++] = {dst, scratch, local_off, cur_q, cur_shift, in_lim, 0u, 0u};
        while (sp > 0u) {
            CroppedFrame& fr = st_frames[sp - 1u];
            if (fr.stage == 0u) {
                if (fr.in_lim == 0u) {
                    std::memset(fr.dst, 0, q_bytes);
                    --sp;
                    continue;
                }
                if (fr.cur_q == q_dim) {
                    ifft_serial_rec_from_ptrs(fr.dst, base_ptrs, skip_mask, valid_count,
                                              fr.local_off, byte_off, q_dim, fr.cur_shift,
                                              stride, fr.in_lim);
                    --sp;
                    continue;
                }
                const uint32_t st = fr.cur_q - 1u;
                const uint32_t half = uint32_t{1} << st;
                const uint16_t raw_w = static_cast<uint16_t>(
                    stage_tw_raw[st][fr.cur_shift >> (st + 1u)] ^
                    static_cast<uint16_t>((fr.cur_shift >> st) & 1u));
                if (fr.in_lim <= half) {
                    if (raw_w == 1u) {
                        std::memset(fr.dst, 0, q_bytes);
                        --sp;
                        continue;
                    }
                    if (raw_w == 0u) {
                        fr.cur_q -= 1u;
                        continue;
                    }
                    fr.raw_w = raw_w;
                    fr.stage = 1u;
                    st_frames[sp++] = {fr.dst, fr.scratch, fr.local_off, fr.cur_q - 1u,
                                       fr.cur_shift, fr.in_lim, 0u, 0u};
                    continue;
                }
                if (raw_w == 0u) {
                    fr.cur_q -= 1u;
                    fr.in_lim = half;
                    continue;
                }
                if (raw_w == 1u) {
                    fr.local_off += half;
                    fr.cur_q -= 1u;
                    fr.cur_shift ^= half;
                    fr.in_lim -= half;
                    continue;
                }
                fr.raw_w = raw_w;
                fr.stage = 2u;
                st_frames[sp++] = {fr.dst, fr.scratch + q_bytes, fr.local_off, fr.cur_q - 1u,
                                   fr.cur_shift, half, 0u, 0u};
                continue;
            }
            if (fr.stage == 1u) {
                const TowerTwiddle tw_1m =
                    make_tower_twiddle_fast(static_cast<uint16_t>(fr.raw_w ^ 1u));
                for (uint32_t i = 0u; i < q_sz; ++i) {
                    uint8_t* row = fr.dst + static_cast<size_t>(i) * stride;
                    tower_scale_mem_gfni(row, row, tw_1m, stride);
                }
                --sp;
                continue;
            }
            if (fr.stage == 2u) {
                const uint32_t st = fr.cur_q - 1u;
                const uint32_t half = uint32_t{1} << st;
                fr.stage = 3u;
                st_frames[sp++] = {fr.scratch, fr.scratch + q_bytes, fr.local_off + half,
                                   fr.cur_q - 1u, fr.cur_shift ^ half, fr.in_lim - half, 0u, 0u};
                continue;
            }
            const TowerTwiddle tw = make_tower_twiddle_fast(fr.raw_w);
            for (uint32_t i = 0u; i < q_sz; ++i) {
                tower_r2_inv_lo_only_gfni(fr.dst + static_cast<size_t>(i) * stride,
                                          fr.scratch + static_cast<size_t>(i) * stride,
                                          tw, stride);
            }
            --sp;
        }
    }

    // ========================================================================
    // NW-2 / NW-7a: 256-Shard Pure-GF(2^8) Deferred-Shear Leaf Engine (GF16!)
    //   Zero-copy sub_r4_cantor_inv_from_ptrs_gfni / sub_r8_inv_from_ptrs_gfni
    //   for Stages 0..q_dim-1 (q = 4..64) at local shift lo < 256, amortizing
    //   GF(2^16) coset shears U_0..U_{q_dim-1}(hi) ONCE per 256 shards!
    // ========================================================================

    static inline size_t choose_conflict_free_sub64(size_t len, uint32_t rows, size_t budget_bytes) noexcept {
        size_t max_sub = (budget_bytes / static_cast<size_t>(rows)) & ~size_t(63u);
        if (max_sub < 64u) max_sub = 64u;
        if (max_sub >= len) return len;
        const size_t n_strips = size_t{1u} + (len - size_t{1u}) / max_sub;
        size_t sub_step = ((len / n_strips) + 63u) & ~size_t(63u);
        if (sub_step < 64u) sub_step = 64u;
        if (sub_step > max_sub) sub_step = max_sub;
        if (n_strips > 1u && (sub_step & size_t(4095u)) == 0u) {
            if (sub_step + 64u <= max_sub) {
                sub_step += 64u;
            } else if (sub_step >= 128u && (size_t{1u} + (len - size_t{1u}) / (sub_step - 64u)) == n_strips) {
                sub_step -= 64u;
            }
        }
        return sub_step;
    }

    void apply_leaf_gf8_from_ptrs(uint8_t* leaf_buf,
                                  uint32_t l,
                                  uint32_t lo,
                                  R2bPtrSlice base_ptrs,
                                  const uint8_t* skip_mask,
                                  uint32_t valid_count,
                                  uint32_t local_off,
                                  size_t byte_off,
                                  size_t slen) const noexcept {
        if (l == 2u) {
            const uint8_t* s4[4];
            const uint8_t pmask =
                resolve_src_ptrs(base_ptrs, skip_mask, valid_count, local_off, byte_off, 4u, s4);
            if (pmask == 0u) {
                std::memset(leaf_buf, 0, size_t{4u} * slen);
                return;
            }
            sub_r4_cantor_inv_from_ptrs_gfni(leaf_buf, slen, s4, pmask,
                                             stage_tw[1][lo >> 2u].k0,
                                             stage_tw[0][lo >> 1u].k0,
                                             stage_tw[0][(lo + 2u) >> 1u].k0, slen);
            return;
        }
        if (l == 3u) {
            const uint8_t* s8[8];
            const uint8_t pmask =
                resolve_src_ptrs(base_ptrs, skip_mask, valid_count, local_off, byte_off, 8u, s8);
            if (pmask == 0u) {
                std::memset(leaf_buf, 0, size_t{8u} * slen);
                return;
            }
            const uint8_t tw7[7] = {
                stage_tw[2][lo >> 3u].k0,
                stage_tw[1][lo >> 2u].k0,
                stage_tw[1][(lo + 4u) >> 2u].k0,
                stage_tw[0][lo >> 1u].k0,
                stage_tw[0][(lo + 2u) >> 1u].k0,
                stage_tw[0][(lo + 4u) >> 1u].k0,
                stage_tw[0][(lo + 6u) >> 1u].k0,
            };
            sub_r8_inv_from_ptrs_gfni(leaf_buf, slen, s8, pmask, tw7, slen);
            return;
        }
        if (l == 4u) {
            for (uint32_t g = 0u; g < 16u; g += 4u) {
                const uint8_t* s4[4];
                const uint8_t pmask = resolve_src_ptrs(
                    base_ptrs, skip_mask, valid_count, local_off + g, byte_off, 4u, s4);
                uint8_t* dst = leaf_buf + static_cast<size_t>(g) * slen;
                if (pmask == 0u) {
                    std::memset(dst, 0, size_t{4u} * slen);
                } else {
                    const uint32_t gs = lo + g;
                    sub_r4_cantor_inv_from_ptrs_gfni(dst, slen, s4, pmask,
                                                     stage_tw[1][gs >> 2u].k0,
                                                     stage_tw[0][gs >> 1u].k0,
                                                     stage_tw[0][(gs + 2u) >> 1u].k0, slen);
                }
            }
            const uint8_t m02 = stage_tw[3][lo >> 4u].k0;
            const uint8_t m01 = stage_tw[2][lo >> 3u].k0;
            const uint8_t m23 = stage_tw[2][(lo + 8u) >> 3u].k0;
            for (uint32_t i = 0u; i < 4u; ++i) {
                const size_t ioff = static_cast<size_t>(i) * slen;
                sub_r4_cantor_inv_gfni(leaf_buf + ioff,
                                       leaf_buf + ioff + size_t{4u} * slen,
                                       leaf_buf + ioff + size_t{8u} * slen,
                                       leaf_buf + ioff + size_t{12u} * slen,
                                       m02, m01, m23, slen);
            }
            return;
        }
        if (l == 5u) {
            for (uint32_t g = 0u; g < 32u; g += 4u) {
                const uint8_t* s4[4];
                const uint8_t pmask = resolve_src_ptrs(
                    base_ptrs, skip_mask, valid_count, local_off + g, byte_off, 4u, s4);
                uint8_t* dst = leaf_buf + static_cast<size_t>(g) * slen;
                if (pmask == 0u) {
                    std::memset(dst, 0, size_t{4u} * slen);
                } else {
                    const uint32_t gs = lo + g;
                    sub_r4_cantor_inv_from_ptrs_gfni(dst, slen, s4, pmask,
                                                     stage_tw[1][gs >> 2u].k0,
                                                     stage_tw[0][gs >> 1u].k0,
                                                     stage_tw[0][(gs + 2u) >> 1u].k0, slen);
                }
            }
            const uint8_t tw7[7] = {
                stage_tw[4][lo >> 5u].k0,
                stage_tw[3][lo >> 4u].k0,
                stage_tw[3][(lo + 16u) >> 4u].k0,
                stage_tw[2][lo >> 3u].k0,
                stage_tw[2][(lo + 8u) >> 3u].k0,
                stage_tw[2][(lo + 16u) >> 3u].k0,
                stage_tw[2][(lo + 24u) >> 3u].k0,
            };
            const size_t step4 = size_t{4u} * slen;
            for (uint32_t i = 0u; i < 4u; ++i) {
                sub_r8_inv_gfni(leaf_buf + static_cast<size_t>(i) * slen, step4, tw7, slen);
            }
            return;
        }
        // l == 6 (q = 64)
        for (uint32_t g = 0u; g < 64u; g += 8u) {
            const uint8_t* s8[8];
            const uint8_t pmask = resolve_src_ptrs(
                base_ptrs, skip_mask, valid_count, local_off + g, byte_off, 8u, s8);
            uint8_t* dst = leaf_buf + static_cast<size_t>(g) * slen;
            if (pmask == 0u) {
                std::memset(dst, 0, size_t{8u} * slen);
            } else {
                const uint32_t gs = lo + g;
                const uint8_t tw7_lo[7] = {
                    stage_tw[2][gs >> 3u].k0,
                    stage_tw[1][gs >> 2u].k0,
                    stage_tw[1][(gs + 4u) >> 2u].k0,
                    stage_tw[0][gs >> 1u].k0,
                    stage_tw[0][(gs + 2u) >> 1u].k0,
                    stage_tw[0][(gs + 4u) >> 1u].k0,
                    stage_tw[0][(gs + 6u) >> 1u].k0,
                };
                sub_r8_inv_from_ptrs_gfni(dst, slen, s8, pmask, tw7_lo, slen);
            }
        }
        const uint8_t tw7_hi[7] = {
            stage_tw[5][lo >> 6u].k0,
            stage_tw[4][lo >> 5u].k0,
            stage_tw[4][(lo + 32u) >> 5u].k0,
            stage_tw[3][lo >> 4u].k0,
            stage_tw[3][(lo + 16u) >> 4u].k0,
            stage_tw[3][(lo + 32u) >> 4u].k0,
            stage_tw[3][(lo + 48u) >> 4u].k0,
        };
        const size_t step8 = size_t{8u} * slen;
        for (uint32_t i = 0u; i < 8u; ++i) {
            sub_r8_inv_gfni(leaf_buf + static_cast<size_t>(i) * slen, step8, tw7_hi, slen);
        }
    }

    // Bounded generalized deferred-shear leaf for l == 7 (q = 128, st_begin = 2, grp_bits = 10):
    // runs exact GF(2^16) stages 0..1 at full leaf_shift, then pure-GF(2^8) stages 2..6 at lo < 1024!
    void apply_leaf_gf8_from_ptrs_st2_128(uint8_t* leaf_buf,
                                          uint32_t lo,
                                          uint32_t leaf_shift,
                                          R2bPtrSlice base_ptrs,
                                          const uint8_t* skip_mask,
                                          uint32_t valid_count,
                                          uint32_t local_off,
                                          size_t byte_off,
                                          size_t slen) const noexcept {
        for (uint32_t g = 0u; g < 128u; g += 4u) {
            const uint8_t* s4[4];
            const uint8_t pmask = resolve_src_ptrs(
                base_ptrs, skip_mask, valid_count, local_off + g, byte_off, 4u, s4);
            uint8_t* dst = leaf_buf + static_cast<size_t>(g) * slen;
            if (pmask == 0u) {
                std::memset(dst, 0, size_t{4u} * slen);
                continue;
            }
            const uint32_t gs = leaf_shift + g;
            const TowerTwiddle& tw02 = stage_tw[1][gs >> 2u];
            const TowerTwiddle& tw01 = stage_tw[0][gs >> 1u];
            const TowerTwiddle& tw23 = stage_tw[0][(gs + 2u) >> 1u];
            if (tw02.k1 == 0u && tw01.k1 == 0u && tw23.k1 == 0u) {
                sub_r4_cantor_inv_from_ptrs_gfni(dst, slen, s4, pmask,
                                                 tw02.k0, tw01.k0, tw23.k0, slen);
            } else {
                for (uint32_t k = 0u; k < 4u; ++k) {
                    uint8_t* rk = dst + static_cast<size_t>(k) * slen;
                    if (((pmask >> k) & 1u) != 0u) {
                        copy_mem_avx2(rk, s4[k], slen);
                    } else {
                        std::memset(rk, 0, slen);
                    }
                }
                tower_r4_cantor_inv_gfni(dst, dst + slen, dst + size_t{2u} * slen,
                                         dst + size_t{3u} * slen, tw02, tw01, tw23, slen);
            }
        }
        // Pure-GF(2^8) stages 2..4 (radix-8) at local shift lo < 1024
        const size_t step4 = size_t{4u} * slen;
        for (uint32_t g = 0u; g < 128u; g += 32u) {
            const uint32_t gs = lo + g;
            const uint8_t tw7_mid[7] = {
                stage_tw[4][gs >> 5u].k0,
                stage_tw[3][gs >> 4u].k0,
                stage_tw[3][(gs + 16u) >> 4u].k0,
                stage_tw[2][gs >> 3u].k0,
                stage_tw[2][(gs + 8u) >> 3u].k0,
                stage_tw[2][(gs + 16u) >> 3u].k0,
                stage_tw[2][(gs + 24u) >> 3u].k0,
            };
            for (uint32_t i = 0u; i < 4u; ++i) {
                sub_r8_inv_gfni(leaf_buf + static_cast<size_t>(g + i) * slen, step4, tw7_mid, slen);
            }
        }
        // Pure-GF(2^8) stages 5..6 (radix-4) at local shift lo < 1024
        const uint8_t m02 = stage_tw[6][lo >> 7u].k0;
        const uint8_t m01 = stage_tw[5][lo >> 6u].k0;
        const uint8_t m23 = stage_tw[5][(lo + 64u) >> 6u].k0;
        for (uint32_t i = 0u; i < 32u; ++i) {
            const size_t ioff = static_cast<size_t>(i) * slen;
            sub_r4_cantor_inv_gfni(leaf_buf + ioff,
                                   leaf_buf + ioff + size_t{32u} * slen,
                                   leaf_buf + ioff + size_t{64u} * slen,
                                   leaf_buf + ioff + size_t{96u} * slen,
                                   m02, m01, m23, slen);
        }
    }

    void apply_deferred_shear_gf16(uint8_t* hi_buf,
                                   uint32_t st_begin,
                                   uint32_t l,
                                   uint32_t hi_shift,
                                   size_t slen) const noexcept {
        if (hi_shift == 0u) return;
        const uint32_t q = uint32_t{1} << l;
        for (uint32_t st = st_begin; st < l; ++st) {
            const TowerTwiddle& tw = stage_tw[st][hi_shift >> (st + 1u)];
            if (tw.kind == TwiddleKind::Zero) continue;
            const uint32_t half = uint32_t{1} << st;
            const uint32_t step = half << 1u;
            const size_t half_bytes = static_cast<size_t>(half) * slen;
            if (tw.kind == TwiddleKind::One) {
                for (uint32_t g = 0u; g < q; g += step) {
                    xor_mem_avx2(hi_buf + static_cast<size_t>(g) * slen,
                                 hi_buf + static_cast<size_t>(g + half) * slen, half_bytes);
                }
            } else {
                for (uint32_t g = 0u; g < q; g += step) {
                    tower_r2_fwd_lo_only_gfni(hi_buf + static_cast<size_t>(g) * slen,
                                              hi_buf + static_cast<size_t>(g + half) * slen,
                                              tw, half_bytes);
                }
            }
        }
    }

    // Collapsed scalar-weight 256/1024-shard deferred-shear cropped bulk IFFT I(T, q) for GF(2^16)
    // (bounded strictly to q <= 128: q_dim in [2..6] uses st_begin=0/grp_bits=8; q_dim == 7 uses st_begin=2/grp_bits=10).
    void ifft_cropped_deferred_st(uint8_t* acc_q,
                                  uint8_t* scratch,
                                  size_t scratch_bytes,
                                  R2bPtrSlice base_ptrs,
                                  const uint8_t* skip_mask,
                                  uint32_t valid_count,
                                  size_t byte_off,
                                  uint32_t q_dim,
                                  uint32_t eff_shift,
                                  size_t stride,
                                  uint32_t in_lim,
                                  bool& acc_init) const noexcept {
        const uint32_t q = uint32_t{1} << q_dim;
        const uint32_t n_leaves = block >> q_dim;  // <= 16384; typically <= 256
        if (in_lim == 0u || n_leaves > 1024u) return;

        uint16_t alphas[1024];
        alphas[0] = 1u;
        const uint32_t depth = block_dim - q_dim;
        for (uint32_t d = 0u; d < depth; ++d) {
            const uint32_t st = block_dim - 1u - d;
            const uint32_t stride_l = n_leaves >> (d + 1u);
            const uint32_t step_l = stride_l << 1u;
            const uint32_t nodes = uint32_t{1} << d;
            for (uint32_t ni = 0u; ni < nodes; ++ni) {
                const uint32_t li = ni * step_l;
                const uint16_t a_par = alphas[li];
                if (a_par == 0u) {
                    alphas[li + stride_l] = 0u;
                    continue;
                }
                const uint32_t nshift = eff_shift ^ (li << q_dim);
                const uint16_t w = static_cast<uint16_t>(
                    stage_tw_raw[st][nshift >> (st + 1u)] ^
                    static_cast<uint16_t>((nshift >> st) & 1u));
                if (w == 0u) {
                    alphas[li + stride_l] = 0u;
                } else if (w == 1u) {
                    alphas[li] = 0u;
                    alphas[li + stride_l] = a_par;
                } else {
                    const uint16_t aw = tower_mul(a_par, w, alpha);
                    alphas[li] = static_cast<uint16_t>(a_par ^ aw);
                    alphas[li + stride_l] = aw;
                }
            }
        }

        const uint32_t st_begin = (q_dim == 7u) ? 2u : 0u;
        const uint32_t grp_bits = (q_dim == 7u) ? 10u : 8u;
        const uint32_t lo_mask = (uint32_t{1} << grp_bits) - 1u;
        const size_t half_scratch = std::min<size_t>(scratch_bytes >> 1u, size_t{368640u});
        const size_t sub_step = choose_conflict_free_sub64(stride, q, half_scratch);

        uint32_t g_beg = 0u;
        while (g_beg < n_leaves) {
            const uint32_t lb0 = g_beg << q_dim;
            if (lb0 >= in_lim) break;
            const uint32_t cur_hi = (eff_shift ^ lb0) >> grp_bits;
            uint32_t g_end = g_beg + 1u;
            while (g_end < n_leaves) {
                const uint32_t lb = g_end << q_dim;
                if (lb >= in_lim) break;
                if (((eff_shift ^ lb) >> grp_bits) != cur_hi) break;
                ++g_end;
            }
            bool any_active = false;
            for (uint32_t m = g_beg; m < g_end; ++m) {
                if (alphas[m] != 0u) {
                    any_active = true;
                    break;
                }
            }
            if (any_active) {
                for (size_t sub = 0u; sub < stride; sub += sub_step) {
                    const size_t slen = std::min<size_t>(sub_step, stride - sub);
                    const size_t q_slen = static_cast<size_t>(q) * slen;
                    uint8_t* leaf_buf = scratch;
                    uint8_t* hi_buf = scratch + q_slen;
                    bool hi_init = false;
                    for (uint32_t m = g_beg; m < g_end; ++m) {
                        const uint16_t am = alphas[m];
                        if (am == 0u) continue;
                        const uint32_t lbase = m << q_dim;
                        const uint32_t leaf_shift = eff_shift ^ lbase;
                        const uint32_t lo = leaf_shift & lo_mask;
                        if (q_dim == 7u) {
                            apply_leaf_gf8_from_ptrs_st2_128(leaf_buf, lo, leaf_shift, base_ptrs, skip_mask,
                                                             valid_count, lbase, byte_off + sub, slen);
                        } else {
                            apply_leaf_gf8_from_ptrs(leaf_buf, q_dim, lo, base_ptrs, skip_mask,
                                                     valid_count, lbase, byte_off + sub, slen);
                        }
                        if (!hi_init) {
                            if (am == 1u) {
                                copy_mem_avx2(hi_buf, leaf_buf, q_slen);
                            } else {
                                tower_scale_mem_gfni(hi_buf, leaf_buf, make_tower_twiddle_fast(am), q_slen);
                            }
                            hi_init = true;
                        } else {
                            if (am == 1u) {
                                xor_mem_avx2(hi_buf, leaf_buf, q_slen);
                            } else {
                                tower_scale_xor_mem_gfni(hi_buf, leaf_buf, make_tower_twiddle_fast(am), q_slen);
                            }
                        }
                    }
                    if (hi_init) {
                        apply_deferred_shear_gf16(hi_buf, st_begin, q_dim, cur_hi << grp_bits, slen);
                        if (slen == stride) {
                            if (!acc_init) copy_mem_avx2(acc_q, hi_buf, q_slen);
                            else xor_mem_avx2(acc_q, hi_buf, q_slen);
                        } else {
                            for (uint32_t r = 0u; r < q; ++r) {
                                uint8_t* dst_r = acc_q + static_cast<size_t>(r) * stride + sub;
                                const uint8_t* src_r = hi_buf + static_cast<size_t>(r) * slen;
                                if (!acc_init) copy_mem_avx2(dst_r, src_r, slen);
                                else xor_mem_avx2(dst_r, src_r, slen);
                            }
                        }
                    }
                }
                acc_init = true;
            }
            g_beg = g_end;
        }
    }

    // Cooperative & serial wrapper accumulating cropped IFFT(T, q) into `acc[0..q-1]`.
    [[nodiscard]] bool ifft_cropped_slab_from_ptrs(uint8_t* acc,
                                     uint8_t* tmp,
                                     R2bPtrSlice base_ptrs,
                                     const uint8_t* skip_mask,
                                     uint32_t valid_count,
                                     size_t byte_off,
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
                if (ts > 1u && !barrier_sync_r2b(bar)) return false;
            }
            return true;
        }
        if (ts <= 1u || !bar) {
            if (!xor_acc) {
                uint8_t* scratch = (tmp != nullptr) ? tmp : (acc + static_cast<size_t>(q_sz) * stride);
                ifft_cropped_serial_from_ptrs(acc, scratch, base_ptrs, skip_mask, valid_count, 0u,
                                              byte_off, block_dim, q_dim, eff_shift, stride, in_lim);
            } else {
                ifft_cropped_serial_from_ptrs(tmp, tmp + static_cast<size_t>(q_sz) * stride,
                                              base_ptrs, skip_mask, valid_count, 0u, byte_off,
                                              block_dim, q_dim, eff_shift, stride, in_lim);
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
                ifft_serial_rec_from_ptrs(work + static_cast<size_t>(base_i) * stride, base_ptrs,
                                          skip_mask, valid_count, base_i, byte_off, q_dim,
                                          eff_shift ^ base_i, stride, sub_lim);
            }
            if (!barrier_sync_r2b(bar)) return false;
        } else {
            for (uint32_t sub = 0u; sub < num_sub; ++sub) {
                const uint32_t base_i = sub << q_dim;
                if (base_i >= in_lim) break;
                const uint32_t sub_lim = std::min(q_sz, in_lim - base_i);
                const uint32_t rem_valid = (base_i < valid_count) ? (valid_count - base_i) : 0u;
                if (!ifft_slab_from_ptrs(work + static_cast<size_t>(base_i) * stride,
                                    base_ptrs.sub(base_i),
                                    skip_mask ? (skip_mask + base_i) : nullptr, rem_valid, byte_off,
                                    q_sz, eff_shift ^ base_i, stride, sub_lim, lt, ts, bar)) return false;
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
                const uint16_t raw_w = static_cast<uint16_t>(
                    stage_tw_raw[st][pair_shift >> (st + 1u)] ^
                    static_cast<uint16_t>((pair_shift >> st) & 1u));
                uint8_t* lo_row = work + static_cast<size_t>(lo_base + r) * stride;
                if (hi_base >= in_lim) {
                    if (raw_w == 1u) {
                        std::memset(lo_row, 0, stride);
                    } else if (raw_w != 0u) {
                        const TowerTwiddle tw_1m =
                            make_tower_twiddle_fast(static_cast<uint16_t>(raw_w ^ 1u));
                        tower_scale_mem_gfni(lo_row, lo_row, tw_1m, stride);
                    }
                } else if (raw_w != 0u) {
                    const uint8_t* hi_row = work + static_cast<size_t>(hi_base + r) * stride;
                    if (raw_w == 1u) {
                        copy_mem_avx2(lo_row, hi_row, stride);
                    } else {
                        const TowerTwiddle tw = make_tower_twiddle_fast(raw_w);
                        tower_r2_inv_lo_only_gfni(lo_row, hi_row, tw, stride);
                    }
                }
            }
            if (!barrier_sync_r2b(bar)) return false;
        }

        if (xor_acc) {
            for (uint32_t i = lt; i < q_sz; i += ts) {
                xor_mem_avx2(acc + static_cast<size_t>(i) * stride,
                             tmp + static_cast<size_t>(i) * stride, stride);
            }
            if (!barrier_sync_r2b(bar)) return false;
        }
        return true;
    }

    // Regenerate 1..4 scattered outside erased parities via single-stream barycentric pass
    // (HighRate, !has_spillover, planar, !has_gl8_conj, after all K data shards are intact!).
    CHEETAH_NOINLINE CodecStatus regen_highrate_outside_parities_bary(uint8_t* const* shards,
                                                     const uint32_t* out_par_idx,
                                                     uint32_t ep_out,
                                                     size_t shard_bytes,
                                                     PinnedThreadPool* pool) const {
        if (ep_out == 0u || shard_bytes == 0u) return CodecStatus::Ok;
        const uint32_t T = block;
        uint8_t* dsts[4] = {};
        for (uint32_t m = 0u; m < ep_out; ++m) dsts[m] = shards[K + out_par_idx[m]];

        const uint16_t* exp_tbl = log_exp->exp_tbl.data();
        const size_t strip_cap = std::min<size_t>(shard_bytes, size_t{4096u}) & ~size_t(63u);
        const size_t eff_strip = std::max<size_t>(64u, strip_cap);
        const bool eff_nt = effective_nt_for(shard_bytes, pool);

        auto run_range = [&](size_t range_off, size_t range_len) {
            constexpr uint32_t kBatch = 8u;
            const uint8_t* b_srcs[kBatch];
            TowerTwiddle tw_buf[4][kBatch];
            bool did_nt = false;
            for (size_t sub = 0u; sub < range_len; sub += eff_strip) {
                const size_t slen = std::min(eff_strip, range_len - sub);
                for (uint32_t jb = 0u; jb < K; jb += kBatch) {
                    const uint32_t cnt = std::min<uint32_t>(kBatch, K - jb);
                    for (uint32_t bi = 0u; bi < cnt; ++bi) {
                        const uint32_t j = jb + bi;
                        b_srcs[bi] = shards[j];
                        const uint32_t cj = T + j;
                        const uint32_t wd = bary_w_logs[cj];
                        for (uint32_t m = 0u; m < ep_out; ++m) {
                            const uint32_t rm = out_par_idx[m];
                            const uint32_t lg = sub_mod_65535(
                                sub_mod_65535(bary_w_logs[rm], wd), subspace_log[rm ^ cj]);
                            tw_buf[m][bi] = make_tower_twiddle_fast(exp_tbl[lg]);
                        }
                    }
                    const bool first = (jb == 0u);
                    const bool last = (jb + cnt == K);
                    did_nt |= dispatch_bary_batch_stripe(
                        dsts, b_srcs, tw_buf[0],
                        (ep_out > 1u) ? tw_buf[1] : nullptr,
                        (ep_out > 2u) ? tw_buf[2] : nullptr,
                        (ep_out > 3u) ? tw_buf[3] : nullptr,
                        ep_out, cnt, range_off + sub, slen, first, last, eff_nt);
                }
            }
            if (did_nt) sfence_x86();
        };

        const size_t num_stripes = shard_bytes / 64u;
        if (!pool || pool->num_threads() <= 1u || num_stripes <= 1u ||
            strategy == ParallelStrategy::SingleThread) {
            run_range(0u, shard_bytes);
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

    inline bool use_sparse_block_fft(uint32_t item_count, uint32_t T, uint32_t ts, SpinBarrier* bar) const noexcept {
        return (ts <= 1u || !bar) && T >= 2u && item_count > 0u &&
               item_count <= std::max<uint32_t>(1u, T >> 2u);
    }

    size_t metadata_scratch_bytes() const noexcept {
        if (M == 0 || (profile == LCHProfile::HighRate && M == 1u)) return 0;
        const size_t bary_meta =
            align64(static_cast<size_t>(K) * sizeof(uint16_t)) +
            align64(static_cast<size_t>(K) * sizeof(uint32_t)) +
            align64(static_cast<size_t>(kMaxBaryE) * sizeof(uint16_t));
        const size_t b_mask = align64(static_cast<size_t>(n_par) * sizeof(uint8_t));
        const size_t b_logs = align64(static_cast<size_t>(n_par) * sizeof(uint16_t));
        if (profile == LCHProfile::HighRate) {
            const uint32_t T = block;
            const uint32_t num_blocks = n_par / T;
            const size_t hi_meta =
                b_mask + b_logs +
                align64(static_cast<size_t>(T) * sizeof(TowerTwiddle)) +
                align64(static_cast<size_t>(num_blocks) * sizeof(HighBlockMeta)) +
                align64(static_cast<size_t>(M) * sizeof(ErasedItem)) +
                align64(static_cast<size_t>(T) * sizeof(ErasedItem));
            return std::max(hi_meta, bary_meta);
        }
        if (profile == LCHProfile::LowRate) {
            const uint32_t P = block;
            const uint32_t num_blocks = n_par / P;
            const size_t lo_meta =
                b_mask + b_logs +
                align64(static_cast<size_t>(n_par) * sizeof(TowerTwiddle)) +
                align64(static_cast<size_t>(K) * sizeof(ErasedItem)) +
                align64(static_cast<size_t>(P) * sizeof(ErasedItem)) +
                align64(static_cast<size_t>(num_blocks) * sizeof(LowParBlockMeta)) +
                align64(static_cast<size_t>(M) * sizeof(ErasedItem));
            return std::max(lo_meta, bary_meta);
        }
        // MidRateFull
        const size_t mid_meta =
            b_mask + b_logs +
            align64(static_cast<size_t>(N) * sizeof(TowerTwiddle)) +
            align64(static_cast<size_t>(M) * sizeof(ErasedItem));
        return std::max(mid_meta, bary_meta);
    }

    size_t slab_rows() const noexcept {
        if (M == 0 || (profile == LCHProfile::HighRate && M == 1u)) return 0;
        if (profile == LCHProfile::MidRateFull) return static_cast<size_t>(n_par);
        // Stage-3 #2B: half-slab T rows when single bulk block needs no tmp!
        if (single_bulk_no_tmp()) return static_cast<size_t>(block);
        return static_cast<size_t>(2u * block);
    }

    size_t slab_bytes_for_tile(size_t tile) const noexcept {
        return slab_rows() * tile;
    }

    // Stage-3 #2A + #3A: Private-L2 Live-Set Tiling (5/8 L2) when tiles stay >= 512B (SingleThread)
    // or >= 256B (ShardChunkParallel), seamlessly falling back to per-CCD L3 budget at high row counts
    // (N = 4K..64K) to avoid 64B-tile TLB/streaming thrashing.
    size_t effective_tile_bytes_for(size_t shard_bytes,
                                    ParallelStrategy strat,
                                    uint32_t nt,
                                    uint32_t ccds) const noexcept {
        if (shard_bytes == 0) return 0;
        const size_t rows = slab_rows();
        const size_t l2_core = hw_l2_bytes;
        const size_t l3_ccd = hw_l3_bytes_per_ccd;
        size_t base = std::min(shard_bytes, static_cast<size_t>(chunk_bytes));
        if (rows > 0) {
            const size_t l2_target = (l2_core * 5u) / 8u;  // 640 KiB per 1 MiB private L2
            const size_t l2_cap = (l2_target / rows) & ~size_t(63u);
            if (strat == ParallelStrategy::SingleThread || nt <= 1u) {
                if (l2_cap >= 512u) {
                    base = std::min(base, l2_cap);
                } else {
                    const size_t l3_budget = l3_ccd / 2u;  // 16 MiB per 32 MiB CCD L3
                    const size_t l3_cap = (l3_budget / rows) & ~size_t(63u);
                    base = std::min(base, std::max<size_t>(512u, l3_cap));
                }
                return std::min(shard_bytes, std::max<size_t>(64u, base));
            }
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
        const size_t ws_ceil = std::max<size_t>(
            size_t{65536u}, static_cast<size_t>(std::max<uint32_t>(1u, num_threads_hint)) * size_t{64u});
        const size_t s_phys = std::min<size_t>(r2b16_phys_bytes64(shard_bytes), ws_ceil);
        const uint32_t hw_ccds = hw_num_ccds;
        const size_t meta = metadata_scratch_bytes();
        const size_t tile = effective_tile_bytes_for(s_phys, strategy, num_threads_hint, hw_ccds);
        size_t sb = 0u;
        if (!checked_mul_sz(slab_rows(), tile, sb)) return kWorkspaceOverflow;
        const size_t num_tiles = ceil_div_sz(s_phys, tile);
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
        if (profile == LCHProfile::HighRate && !has_spillover && use_planar && !has_gl8_conj &&
            M == block) {
            const bool enc_defer_256 = (pure_gf8_lo256 && block_dim >= 2u && block_dim <= 6u);
            const bool enc_defer_1024 = (pure_gf8_st2_lo1024 && block_dim == 7u);
            const size_t bulk_phys = s_phys & ~size_t{63u};
            if ((enc_defer_256 || enc_defer_1024) && bulk_phys >= size_t{64u}) {
                const uint32_t grp_bits = enc_defer_1024 ? 10u : 8u;
                const uint32_t blks_per_grp = uint32_t{1} << (grp_bits - block_dim);
                const bool need_third_buf =
                    (blks_per_grp >= 2u) && (K > (uint32_t{1u} << grp_bits));
                const size_t num_bufs = need_third_buf ? size_t{3u} : size_t{2u};
                const size_t num_pkts64 = bulk_phys >> 6u;
                size_t defer_slabs = 0u;
                if (strategy != ParallelStrategy::SingleThread && num_threads_hint > 1u &&
                    need_third_buf && num_pkts64 >= 2u) {
                    const uint64_t total_work =
                        static_cast<uint64_t>(K + M) * static_cast<uint64_t>(bulk_phys);
                    const size_t max_work_workers = std::max<size_t>(
                        size_t{1u}, static_cast<size_t>(total_work / uint64_t{65536u}));
                    const size_t want_workers = std::min<size_t>(
                        {static_cast<size_t>(num_threads_hint), num_pkts64, max_work_workers});
                    if (want_workers >= 2u) {
                        size_t per_w = 0u;
                        if (!checked_mul_sz(num_bufs * static_cast<size_t>(block), size_t{256u}, per_w) ||
                            !checked_mul_sz(want_workers, per_w, defer_slabs)) {
                            return kWorkspaceOverflow;
                        }
                    }
                }
                if (defer_slabs == 0u) {
                    if (!checked_mul_sz(num_bufs * static_cast<size_t>(block), size_t{64u}, defer_slabs)) {
                        return kWorkspaceOverflow;
                    }
                }
                size_t defer_total = 0u;
                if (!checked_add_sz(meta, defer_slabs, defer_total)) {
                    return kWorkspaceOverflow;
                }
                if (defer_total > total) {
                    total = defer_total;
                }
            }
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
    CHEETAH_NOINLINE CodecStatus dispatch_tiles(size_t shard_bytes,
                                                CodecWorkspace& workspace,
                                                PinnedThreadPool* pool,
                                                TileFn&& tile_fn,
                                                bool eff_nt = false) const {
        const size_t meta = metadata_scratch_bytes();
        const size_t min_sb = slab_bytes_for_tile(64u);
        if (workspace.capacity_bytes() < meta + min_sb) {
            return CodecStatus::WorkspaceTooSmall;
        }
        if (workspace.data() == nullptr ||
            (reinterpret_cast<uintptr_t>(workspace.data()) & size_t{63u}) != 0u) {
            return CodecStatus::UnalignedBuffer;
        }
        const size_t req = required_workspace_bytes(shard_bytes);
        const size_t effective_cap =
            (req >= meta + min_sb && req < workspace.capacity_bytes())
                ? req
                : workspace.capacity_bytes();
        uint8_t* slab_base = workspace.data() + meta;
        const size_t avail = effective_cap - meta;
        const size_t bulk_bytes = shard_bytes & ~size_t{63u};
        const size_t tail_bytes = shard_bytes & size_t{63u};

        auto finish_nt = [&]() noexcept {
            if (eff_nt) sfence_x86();
        };

        const size_t tail_rows = slab_rows();
        if (bulk_bytes == 0u) {
            if (!r2b_invoke_tail_tile(tile_fn, slab_base, bulk_bytes, tail_bytes, use_planar,
                                      pool, strategy, tail_rows)) {
                return CodecStatus::InternalError;
            }
            return CodecStatus::Ok;
        }

        const size_t max_slabs_64 = avail / min_sb;  // >= 1
        const size_t num_tiles_64 = ceil_div_sz(bulk_bytes, 64u);

        if (!pool || pool->num_threads() <= 1u || strategy == ParallelStrategy::SingleThread) {
            const size_t desired =
                effective_tile_bytes_for(bulk_bytes, ParallelStrategy::SingleThread, 1u, 1u);
            const size_t tile = fit_tile_to_budget(bulk_bytes, desired, 1u, avail);
            const size_t num_tiles = ceil_div_sz(bulk_bytes, tile);
            r2b_invoke_1t_tiles(tile_fn, slab_base, bulk_bytes, tile, num_tiles);
            finish_nt();
            (void)r2b_invoke_tail_tile(tile_fn, slab_base, bulk_bytes, tail_bytes, use_planar);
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
            const size_t desired = effective_tile_bytes_for(bulk_bytes, eff_strat, nt, pool_ccds);
            const size_t tile = fit_tile_to_budget(bulk_bytes, desired, nt, avail);
            const size_t sb = slab_bytes_for_tile(tile);
            const size_t num_tiles = ceil_div_sz(bulk_bytes, tile);
            if (!r2b_pool_dispatch_chunks(
                    pool, num_tiles, [&](const ThreadContext& ctx, size_t tb, size_t te) noexcept {
                        if (tb >= te) return;
                        uint8_t* slab = slab_base + static_cast<size_t>(ctx.global_tid) * sb;
                        for (size_t t = tb; t < te; ++t) {
                            const size_t off = t * tile;
                            const size_t len = std::min(tile, bulk_bytes - off);
                            (void)tile_fn(slab, off, len, 0u, 1u, nullptr,
                                          static_cast<const ShardTailLayout*>(nullptr));
                        }
                        finish_nt();
                    }) ||
                !r2b_invoke_tail_tile(tile_fn, slab_base, bulk_bytes, tail_bytes, use_planar,
                                      pool, strategy, tail_rows)) {
                return CodecStatus::InternalError;
            }
            return CodecStatus::Ok;
        }

        if (eff_strat == ParallelStrategy::ButterflyParallel) {
            const size_t desired =
                effective_tile_bytes_for(bulk_bytes, eff_strat, nt, pool_ccds);
            const size_t tile = fit_tile_to_budget(bulk_bytes, desired, 1u, avail);
            const size_t num_tiles = ceil_div_sz(bulk_bytes, tile);
            if (!r2b_pool_dispatch_butterfly(pool, [&](const ThreadContext& ctx) noexcept {
                    const uint32_t lt = ctx.global_tid;
                    const uint32_t ts = ctx.num_threads;
                    for (size_t t = 0; t < num_tiles; ++t) {
                        const size_t off = t * tile;
                        const size_t len = std::min(tile, bulk_bytes - off);
                        if (!tile_fn(slab_base, off, len, lt, ts, ctx.global_barrier,
                                     static_cast<const ShardTailLayout*>(nullptr))) {
                            break;
                        }
                    }
                    finish_nt();
                }) ||
                !r2b_invoke_tail_tile(tile_fn, slab_base, bulk_bytes, tail_bytes, use_planar,
                                      pool, strategy, tail_rows)) {
                return CodecStatus::InternalError;
            }
            return CodecStatus::Ok;
        }

        // Hybrid2DCCD: each active CCD owns an independent slab and cooperates via intra-CCD barrier!
        const size_t desired = effective_tile_bytes_for(bulk_bytes, eff_strat, nt, pool_ccds);
        const size_t tile = fit_tile_to_budget(bulk_bytes, desired, pool_ccds, avail);
        const size_t sb = slab_bytes_for_tile(tile);
        const size_t num_tiles = ceil_div_sz(bulk_bytes, tile);
        if (!r2b_pool_dispatch_2d(
                pool, num_tiles, [&](const ThreadContext& ctx, size_t tb, size_t te) noexcept {
                    if (tb >= te) return;
                    const size_t slot =
                        (num_tiles < pool_ccds) ? tb : static_cast<size_t>(ctx.ccd_index);
                    uint8_t* slab = slab_base + slot * sb;
                    const uint32_t lt = ctx.local_tid;
                    const uint32_t ts = ctx.ccd_team_size;
                    for (size_t t = tb; t < te; ++t) {
                        const size_t off = t * tile;
                        const size_t len = std::min(tile, bulk_bytes - off);
                        if (!tile_fn(slab, off, len, lt, ts, ctx.ccd_barrier,
                                     static_cast<const ShardTailLayout*>(nullptr))) {
                            break;
                        }
                    }
                    finish_nt();
                }) ||
            !r2b_invoke_tail_tile(tile_fn, slab_base, bulk_bytes, tail_bytes, use_planar,
                                  pool, strategy, tail_rows)) {
            return CodecStatus::InternalError;
        }
        return CodecStatus::Ok;
    }

    // ========================================================================
    // Core Encode Implementations (R==1 RAID-5, HighRate, LowRate, MidRateFull)
    // ========================================================================

    CodecStatus encode_raid5_fastpath(R2bPtrSlice data_shards,
                                      size_t data_base_off,
                                      uint8_t* dst_parity,
                                      size_t shard_bytes,
                                      PinnedThreadPool* pool,
                                      bool allow_nt = true) const {
        const size_t num_stripes = shard_bytes / 64u;
        const size_t cb = chunk_bytes;
        const bool eff_nt = allow_nt && effective_nt_for(shard_bytes, pool) &&
                            r2b16_is_aligned64(dst_parity);
        const bool fast_dense_u8 = (data_shards.u8 != nullptr && data_base_off == 0u);
        auto run_range = [&](size_t off, size_t len) noexcept {
            if (fast_dense_u8) {
                for (size_t sub = 0; sub < len; sub += cb) {
                    const size_t slen = std::min(cb, len - sub);
                    for (uint32_t jb = 0; jb < K; jb += 32u) {
                        const uint32_t jcnt = std::min<uint32_t>(32u, K - jb);
                        const bool last = (jb + jcnt == K);
                        r2b16_raid5_xor_batch(dst_parity, data_shards.u8 + data_shards.offset + jb,
                                              jcnt, off + sub, slen, jb == 0, last && eff_nt);
                    }
                }
                if (eff_nt) sfence_x86();
                return;
            }
            const uint8_t* bsrcs[32];
            for (size_t sub = 0; sub < len; sub += cb) {
                const size_t slen = std::min(cb, len - sub);
                const size_t src_off = data_base_off + off + sub;
                uint8_t* dst_ptr = dst_parity + off + sub;
                bool dst_init = false;
                uint32_t bcnt = 0u;
                for (uint32_t j = 0u; j < K; ++j) {
                    const uint8_t* p = data_shards.get(j);
                    if (!p) continue;
                    if (bcnt == 32u) {
                        r2b16_raid5_xor_batch(dst_ptr, bsrcs, bcnt, 0u, slen, !dst_init, false);
                        dst_init = true;
                        bcnt = 0u;
                    }
                    bsrcs[bcnt++] = p + src_off;
                }
                if (bcnt > 0u) {
                    r2b16_raid5_xor_batch(dst_ptr, bsrcs, bcnt, 0u, slen, !dst_init, eff_nt);
                    dst_init = true;
                } else if (!dst_init) {
                    std::memset(dst_ptr, 0, slen);
                }
            }
            if (eff_nt) sfence_x86();
        };
        if (!pool || pool->num_threads() <= 1u || num_stripes <= 1u ||
            strategy == ParallelStrategy::SingleThread) {
            r2b_invoke_1t_range(run_range, 0u, shard_bytes);
        } else {
            if (!r2b_pool_dispatch_chunks(
                    pool, num_stripes, [&](const ThreadContext&, size_t sb, size_t se) noexcept {
                        if (sb < se) run_range(sb * 64u, (se - sb) * 64u);
                    })) {
                return CodecStatus::InternalError;
            }
            if (const size_t tail = shard_bytes & size_t{63u}; tail > 0u) {
                r2b_invoke_1t_range(run_range, num_stripes * 64u, tail);
            }
        }
        return CodecStatus::Ok;
    }

    struct NW7aDeferCtx {
        R2bPtrSlice data_shards;
        size_t data_base_off = 0u;
        uint8_t* const* parity_shards = nullptr;
        size_t worker_ws_stride = 0u;
        uint8_t ptr_mode = 0u;
        bool eff_nt = false;
        bool enc_defer_gf16_1024 = false;
        bool need_third_buf = false;
    };

    CHEETAH_NOINLINE void run_nw7a_defer_strip(const NW7aDeferCtx& dctx,
                                               uint8_t* w_base,
                                               size_t strip_off,
                                               size_t strip_len) const noexcept {
        if (strip_len == 0u) return;
        const uint32_t T = block;
        const uint32_t mapped_k = has_spillover ? bulk_k : K;
        const uint32_t st_begin = dctx.enc_defer_gf16_1024 ? 2u : 0u;
        const uint32_t grp_bits = dctx.enc_defer_gf16_1024 ? 10u : 8u;
        const uint32_t lo_mask = (uint32_t{1} << grp_bits) - 1u;
        const uint32_t blks_per_grp = uint32_t{1} << (grp_bits - block_dim);
        const uint32_t num_blks = n_par >> block_dim;
        const size_t num_bufs = dctx.need_third_buf ? size_t{3u} : size_t{2u};
        const size_t each_ws = (dctx.worker_ws_stride / num_bufs) & ~size_t{63u};
        uint8_t* acc_buf = w_base;
        uint8_t* leaf_buf = w_base + each_ws;
        uint8_t* hi_buf = dctx.need_third_buf ? (w_base + 2u * each_ws) : leaf_buf;
        const size_t l2_each_cap = dctx.need_third_buf ? size_t{212992u} : size_t{327680u};
        const size_t buf_cap = std::min<size_t>(each_ws, l2_each_cap);
        const size_t sub_step = choose_conflict_free_sub64(strip_len, T, buf_cap);

        for (size_t rel = 0u; rel < strip_len; rel += sub_step) {
            const size_t slen = std::min<size_t>(sub_step, strip_len - rel);
            const size_t sub = strip_off + rel;
            const size_t t_slen = static_cast<size_t>(T) * slen;
            bool acc_init = false;
            uint32_t blk = 1u;
            while (blk < num_blks) {
                const uint32_t pos0 = (blk - 1u) * T;
                if (pos0 >= mapped_k) break;
                const uint32_t cur_hi = (blk * T) >> grp_bits;
                uint32_t blk_end = blk + 1u;
                while (blk_end < num_blks && (blk_end - blk) < blks_per_grp) {
                    const uint32_t pb = (blk_end - 1u) * T;
                    if (pb >= mapped_k) break;
                    if (((blk_end * T) >> grp_bits) != cur_hi) break;
                    ++blk_end;
                }
                uint8_t* target_grp = !acc_init ? acc_buf : ((blk_end - blk == 1u) ? leaf_buf : hi_buf);
                for (uint32_t b_idx = blk; b_idx < blk_end; ++b_idx) {
                    const uint32_t pos = (b_idx - 1u) * T;
                    const uint32_t take = std::min<uint32_t>(T, mapped_k - pos);
                    const uint32_t blk_shift = b_idx * T;
                    const uint32_t lo = blk_shift & lo_mask;
                    uint8_t* dst_b = (b_idx == blk) ? target_grp : leaf_buf;
                    if (dctx.enc_defer_gf16_1024) {
                        apply_leaf_gf8_from_ptrs_st2_128(dst_b, lo, blk_shift,
                                                         dctx.data_shards.sub(pos), nullptr, take,
                                                         0u, dctx.data_base_off + sub, slen);
                    } else {
                        apply_leaf_gf8_from_ptrs(dst_b, block_dim, lo, dctx.data_shards.sub(pos),
                                                 nullptr, take, 0u, dctx.data_base_off + sub, slen);
                    }
                    if (b_idx > blk) {
                        xor_mem_avx2(target_grp, leaf_buf, t_slen);
                    }
                }
                apply_deferred_shear_gf16(target_grp, st_begin, block_dim,
                                          cur_hi << grp_bits, slen);
                if (!acc_init) {
                    acc_init = true;
                } else {
                    xor_mem_avx2(acc_buf, target_grp, t_slen);
                }
                blk = blk_end;
            }
            if (!acc_init) {
                for (uint32_t r = 0u; r < M; ++r) {
                    std::memset(dctx.parity_shards[r] + sub, 0, slen);
                }
            } else {
                (void)fft_slab_to_ptrs(acc_buf, dctx.parity_shards, nullptr, M, sub, T, 0u,
                                       slen, M, dctx.eff_nt, 0u, 1u, nullptr, dctx.ptr_mode == 1u);
            }
        }
        if (dctx.eff_nt) sfence_x86();
    }

    CHEETAH_NOINLINE int try_encode_nw7a_1t_r2b(R2bPtrSlice data_shards,
                                                size_t data_base_off,
                                                uint8_t* const* parity_shards,
                                                const uint8_t* parity_write_mask,
                                                size_t shard_bytes,
                                                CodecWorkspace& workspace,
                                                PinnedThreadPool* pool,
                                                bool eff_nt,
                                                size_t reserved_ws_prefix = 0u) const {
        const uint32_t T = block;
        const bool zero_copy_planar = (use_planar && !has_gl8_conj);
        const uint32_t mapped_k = has_spillover ? bulk_k : K;
        const bool enc_defer_gf16_256 = (pure_gf8_lo256 && block_dim >= 2u && block_dim <= 6u);
        const bool enc_defer_gf16_1024 = (pure_gf8_st2_lo1024 && block_dim == 7u);
        const size_t bulk_bytes = shard_bytes & ~size_t{63u};
        if (!(!has_spillover && zero_copy_planar && (enc_defer_gf16_256 || enc_defer_gf16_1024) &&
              M == T && parity_write_mask == nullptr && bulk_bytes >= 64u)) {
            return -1;
        }
        const size_t meta = metadata_scratch_bytes();
        const size_t min_sb = slab_bytes_for_tile(64u);
        if (workspace.capacity_bytes() < meta + min_sb) {
            return static_cast<int>(CodecStatus::WorkspaceTooSmall);
        }
        if (workspace.data() == nullptr ||
            (reinterpret_cast<uintptr_t>(workspace.data()) & size_t{63u}) != 0u) {
            return static_cast<int>(CodecStatus::UnalignedBuffer);
        }
        bool par_distinct = true;
        for (uint32_t i = 0u; i < T && par_distinct; ++i) {
            const uintptr_t ai = reinterpret_cast<uintptr_t>(parity_shards[i]);
            for (uint32_t j = i + 1u; j < T; ++j) {
                const uintptr_t aj = reinterpret_cast<uintptr_t>(parity_shards[j]);
                const uintptr_t diff = (ai >= aj) ? (ai - aj) : (aj - ai);
                if (diff < shard_bytes) {
                    par_distinct = false;
                    break;
                }
            }
        }
        const size_t res_prefix = std::max(meta, align64(reserved_ws_prefix));
        const size_t req = required_workspace_bytes(shard_bytes);
        const size_t raw_cap =
            (req >= meta + min_sb && req < workspace.capacity_bytes())
                ? req
                : workspace.capacity_bytes();
        if (raw_cap <= res_prefix) {
            return -1;
        }
        const size_t eff_cap = (raw_cap - res_prefix) & ~size_t{63u};
        uint8_t* const ws_slab_base = workspace.data() + res_prefix;
        const uint32_t grp_bits = enc_defer_gf16_1024 ? 10u : 8u;
        const uint32_t blks_per_grp = uint32_t{1} << (grp_bits - block_dim);
        const bool need_third_buf = (blks_per_grp >= 2u) && (mapped_k > (uint32_t{1u} << grp_bits));
        const size_t num_bufs = need_third_buf ? size_t{3u} : size_t{2u};
        const size_t min_worker_ws_1t = num_bufs * static_cast<size_t>(T) * size_t{64u};
        const size_t min_worker_ws_mt = num_bufs * static_cast<size_t>(T) * size_t{256u};
        if (!par_distinct || eff_cap < min_worker_ws_1t) {
            return -1;
        }

        const size_t num_pkts64 = bulk_bytes >> 6u;
        const bool want_mt =
            (pool != nullptr && pool->num_threads() > 1u &&
             strategy != ParallelStrategy::SingleThread && num_pkts64 >= 2u &&
             need_third_buf && eff_cap >= min_worker_ws_mt * 2u);
        if (pool != nullptr && pool->num_threads() > 1u &&
            strategy != ParallelStrategy::SingleThread && !want_mt) {
            return -1;
        }
        uint32_t defer_nt = 1u;
        if (want_mt) {
            const size_t max_ws_workers = eff_cap / min_worker_ws_mt;
            const uint64_t total_work = static_cast<uint64_t>(K + M) * static_cast<uint64_t>(bulk_bytes);
            const size_t max_work_workers =
                std::max<size_t>(size_t{1u}, static_cast<size_t>(total_work / uint64_t{65536u}));
            defer_nt = static_cast<uint32_t>(std::min<size_t>(
                {static_cast<size_t>(pool->num_threads()), max_ws_workers, num_pkts64, max_work_workers}));
            if (defer_nt == 0u) defer_nt = 1u;
        }

        const size_t per_worker_ws = ((eff_cap / defer_nt) & ~size_t{63u});
        if (per_worker_ws < min_worker_ws_1t) {
            return -1;
        }
        NW7aDeferCtx dctx{};
        dctx.data_shards = data_shards;
        dctx.data_base_off = data_base_off;
        dctx.parity_shards = parity_shards;
        dctx.worker_ws_stride = (defer_nt > 1u) ? per_worker_ws : eff_cap;
        dctx.ptr_mode = ptr_load_mode_for(shard_bytes, pool);
        dctx.eff_nt = eff_nt;
        dctx.enc_defer_gf16_1024 = enc_defer_gf16_1024;
        dctx.need_third_buf = need_third_buf;

        if (defer_nt > 1u) {
            if (!pool->dispatch_subset_chunks(
                    num_pkts64, defer_nt, [&](uint32_t tid, size_t pb, size_t pe) noexcept {
                        if (pb < pe) {
                            uint8_t* w_base =
                                ws_slab_base + static_cast<size_t>(tid) * dctx.worker_ws_stride;
                            run_nw7a_defer_strip(dctx, w_base, pb * 64u, (pe - pb) * 64u);
                        }
                    })) {
                return static_cast<int>(CodecStatus::InternalError);
            }
        } else {
            run_nw7a_defer_strip(dctx, ws_slab_base, 0u, bulk_bytes);
        }
        // Return 100 when a non-64B tail still needs to be encoded by encode_internal; 0 when complete!
        return ((shard_bytes & size_t{63u}) != 0u) ? 100 : static_cast<int>(CodecStatus::Ok);
    }

    // Shared helper to encode parity (optionally writing ONLY erased parity indices if mask != nullptr,
    // and supporting NULL data shards + `data_base_off` for Shard-EC `encode_slice_zero_null`).
    CHEETAH_NOINLINE CodecStatus encode_internal(R2bPtrSlice data_shards,
                                                 size_t data_base_off,
                                                 uint8_t* const* parity_shards,
                                                 const uint8_t* parity_write_mask,
                                                 size_t shard_bytes,
                                                 CodecWorkspace& workspace,
                                                 PinnedThreadPool* pool,
                                                 bool allow_nt = true,
                                                 size_t reserved_ws_prefix = 0u) const {
        if (M == 0 || shard_bytes == 0) return CodecStatus::Ok;

        if (profile == LCHProfile::HighRate && M == 1u) {
            if (parity_write_mask && parity_write_mask[0] == 0) return CodecStatus::Ok;
            return encode_raid5_fastpath(data_shards, data_base_off, parity_shards[0], shard_bytes,
                                         pool, allow_nt);
        }

        if (profile == LCHProfile::HighRate) {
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
            bool defer_bulk_done = false;
            if (const int nw7a_rc = try_encode_nw7a_1t_r2b(
                    data_shards, data_base_off, parity_shards, parity_write_mask,
                    shard_bytes, workspace, pool, eff_nt, reserved_ws_prefix);
                nw7a_rc >= 0) {
                if (nw7a_rc != 100) {
                    return static_cast<CodecStatus>(nw7a_rc);
                }
                defer_bulk_done = true;
            }
            const uint8_t ptr_mode = ptr_load_mode_for(shard_bytes, pool);
            const size_t tail_only_off = defer_bulk_done ? (shard_bytes & ~size_t{63u}) : 0u;
            const size_t rem_bytes = shard_bytes - tail_only_off;
            return dispatch_tiles(
                rem_bytes, workspace, pool,
                [&](uint8_t* slab, size_t raw_off, size_t len, uint32_t lt, uint32_t ts,
                    SpinBarrier* bar, const ShardTailLayout* tail_tl) noexcept -> bool {
                    const size_t off = tail_only_off + raw_off;
                    const bool zero_copy_planar = (tail_tl == nullptr) && use_planar && !has_gl8_conj;
                    const size_t d_off = data_base_off + off;
                    uint8_t* acc = slab;
                    uint8_t* tmp = single_bulk_no_tmp() ? nullptr : (slab + static_cast<size_t>(T) * len);
                    bool acc_init = false;
                    uint32_t pos = 0;
                    uint32_t shift = T;
                    while (pos < mapped_k) {
                        const uint32_t take = std::min(T, mapped_k - pos);
                        if (zero_copy_planar) {
                            if (!acc_init) {
                                if (!ifft_slab_from_ptrs(acc, data_shards.sub(pos), nullptr, take, d_off,
                                                    T, shift, len, take, lt, ts, bar, ptr_mode)) return false;
                                acc_init = true;
                            } else {
                                if (!ifft_slab_from_ptrs_xor_acc(acc, tmp, data_shards.sub(pos), nullptr,
                                                            take, d_off, T, shift, len, take, lt,
                                                            ts, bar, ptr_mode)) return false;
                            }
                        } else {
                            uint8_t* dst_blk = acc_init ? tmp : acc;
                            for (uint32_t i = lt; i < take; i += ts) {
                                const uint8_t* p = data_shards.get(pos + i);
                                if (p != nullptr) {
                                    load_shard_slice(dst_blk + static_cast<size_t>(i) * len,
                                                     p, d_off, len, tail_tl);
                                } else {
                                    std::memset(dst_blk + static_cast<size_t>(i) * len, 0, len);
                                }
                            }
                            if (ts > 1u && !barrier_sync_r2b(bar)) return false;
                            if (!ifft_slab(dst_blk, T, shift, len, take, lt, ts, bar)) return false;
                            if (acc_init) {
                                for (uint32_t i = lt; i < T; i += ts) {
                                    xor_mem_avx2(acc + static_cast<size_t>(i) * len,
                                                 tmp + static_cast<size_t>(i) * len, len);
                                }
                                if (ts > 1u && !barrier_sync_r2b(bar)) return false;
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
                        if (ts > 1u && !barrier_sync_r2b(bar)) return false;
                    }
                    if (!has_spillover) {
                        if (zero_copy_planar) {
                            if (!fft_slab_to_ptrs(acc, parity_shards, parity_write_mask, M, off, T, 0u,
                                             len, max_out, eff_nt, lt, ts, bar, ptr_mode == 1u)) return false;
                        } else {
                            if (!fft_slab(acc, T, 0u, len, max_out, lt, ts, bar)) return false;
                            for (uint32_t r = lt; r < max_out; r += ts) {
                                if (!parity_write_mask || parity_write_mask[r] != 0) {
                                    store_shard_slice(parity_shards[r],
                                                      acc + static_cast<size_t>(r) * len, off, len,
                                                      eff_nt, tail_tl);
                                }
                            }
                            if (ts > 1u && !barrier_sync_r2b(bar)) return false;
                        }
                        return true;
                    }
                    // Spillover HighRate Block-0 Interpolation:
                    //   h0 = FFT_0(acc, T), delta[j] = h0[M+j] ^ (data[bulk_k+j] if j < spill else 0)
                    if (!fft_slab(acc, T, 0u, len, T, lt, ts, bar)) return false;
                    for (uint32_t j = lt; j < spill; j += ts) {
                        const uint8_t* p = data_shards.get(bulk_k + j);
                        if (!p) continue;
                        uint8_t* dst_d = acc + static_cast<size_t>(M + j) * len;
                        if (zero_copy_planar) {
                            xor_mem_avx2(dst_d, p + d_off, len);
                        } else {
                            uint8_t* scratch_row = tmp + static_cast<size_t>(M + j) * len;
                            load_shard_slice(scratch_row, p, d_off, len, tail_tl);
                            xor_mem_avx2(dst_d, scratch_row, len);
                        }
                    }
                    if (ts > 1u && !barrier_sync_r2b(bar)) return false;
                    if (spill_mode == SpilloverMode::Cauchy) {
                        const uint32_t d = spill_d;
                        for (uint32_t i = lt; i < max_out; i += ts) {
                            if (parity_write_mask && parity_write_mask[i] == 0) continue;
                            uint8_t* row = acc + static_cast<size_t>(i) * len;
                            const TowerTwiddle* crow = spill_cauchy_tw.data() + static_cast<size_t>(i) * d;
                            for (uint32_t j = 0u; j < d; ++j) {
                                tower_scale_xor_mem_gfni(
                                    row, acc + static_cast<size_t>(M + j) * len, crow[j], len);
                            }
                            store_shard_slice(parity_shards[i], row, off, len, eff_nt, tail_tl);
                        }
                        if (ts > 1u && !barrier_sync_r2b(bar)) return false;
                    } else {
                        // Mini-LCH static-locator Block-0 interpolation
                        for (uint32_t i = lt; i < M; i += ts) {
                            std::memset(tmp + static_cast<size_t>(i) * len, 0, len);
                        }
                        for (uint32_t j = lt; j < spill_d; j += ts) {
                            tower_scale_mem_gfni(tmp + static_cast<size_t>(M + j) * len,
                                                 acc + static_cast<size_t>(M + j) * len,
                                                 spill_mini_lam_surv_tw[j], len);
                        }
                        if (ts > 1u && !barrier_sync_r2b(bar)) return false;
                        if (!ifft_slab(tmp, T, 0u, len, T, lt, ts, bar)) return false;
                        if (!formal_deriv_parallel_r2b(tmp, T, len, all_unit_deriv, deriv_tw.data(),
                                                  lt, ts, bar)) return false;
                        if (!fft_slab(tmp, T, 0u, len, max_out, lt, ts, bar)) return false;
                        for (uint32_t i = lt; i < max_out; i += ts) {
                            if (parity_write_mask && parity_write_mask[i] == 0) continue;
                            uint8_t* row = acc + static_cast<size_t>(i) * len;
                            tower_scale_xor_mem_gfni(row, tmp + static_cast<size_t>(i) * len,
                                                     spill_mini_inv_lam_d_tw[i], len);
                            store_shard_slice(parity_shards[i], row, off, len, eff_nt, tail_tl);
                        }
                        if (ts > 1u && !barrier_sync_r2b(bar)) return false;
                    }
                    return true;
                },
                eff_nt);
        }

        if (profile == LCHProfile::LowRate) {
            const bool eff_nt = allow_nt && effective_nt_for(shard_bytes, pool);
            const uint32_t P = block;
            const uint32_t mapped_r = has_spillover ? bulk_r : M;
            uint32_t last_active_p_done = UINT32_MAX;
            for (uint32_t pd = 0; pd < mapped_r; pd += P) {
                const uint32_t take = std::min(P, mapped_r - pd);
                uint32_t blk_out = take;
                if (parity_write_mask) {
                    blk_out = 0;
                    for (uint32_t i = 0; i < take; ++i) {
                        if (parity_write_mask[pd + i] != 0) blk_out = i + 1u;
                    }
                }
                if (blk_out > 0) last_active_p_done = pd;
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

            const uint8_t ptr_mode = ptr_load_mode_for(shard_bytes, pool);
            return dispatch_tiles(
                shard_bytes, workspace, pool,
                [&](uint8_t* slab, size_t off, size_t len, uint32_t lt, uint32_t ts,
                    SpinBarrier* bar, const ShardTailLayout* tail_tl) noexcept -> bool {
                    const bool zero_copy_planar = (tail_tl == nullptr) && use_planar && !has_gl8_conj;
                    const size_t d_off = data_base_off + off;
                    uint8_t* coeffs = slab;
                    uint8_t* ev = slab + static_cast<size_t>(P) * len;
                    if (!has_spillover) {
                        if (zero_copy_planar) {
                            if (!ifft_slab_from_ptrs(coeffs, data_shards, nullptr, K, d_off, P, 0u, len,
                                                K, lt, ts, bar, ptr_mode)) return false;
                        } else {
                            for (uint32_t i = lt; i < K; i += ts) {
                                const uint8_t* p = data_shards.get(i);
                                if (p != nullptr) {
                                    load_shard_slice(coeffs + static_cast<size_t>(i) * len,
                                                     p, d_off, len, tail_tl);
                                } else {
                                    std::memset(coeffs + static_cast<size_t>(i) * len, 0, len);
                                }
                            }
                            if (ts > 1u && !barrier_sync_r2b(bar)) return false;
                            if (!ifft_slab(coeffs, P, 0u, len, K, lt, ts, bar)) return false;
                        }
                    } else {
                        // Spillover LowRate: interpolate b0[K..P-1] from data[0..K-1] via Cauchy/MiniLCH!
                        for (uint32_t i = lt; i < K; i += ts) {
                            const uint8_t* p = data_shards.get(i);
                            if (p != nullptr) {
                                load_shard_slice(coeffs + static_cast<size_t>(i) * len,
                                                 p, d_off, len, tail_tl);
                            } else {
                                std::memset(coeffs + static_cast<size_t>(i) * len, 0, len);
                            }
                        }
                        if (ts > 1u && !barrier_sync_r2b(bar)) return false;
                        if (spill_mode == SpilloverMode::Cauchy) {
                            for (uint32_t j = lt; j < spill_d; j += ts) {
                                uint8_t* dst_row = coeffs + static_cast<size_t>(K + j) * len;
                                std::memset(dst_row, 0, len);
                                const TowerTwiddle* crow =
                                    spill_cauchy_tw.data() + static_cast<size_t>(j) * K;
                                for (uint32_t i = 0u; i < K; ++i) {
                                    tower_scale_xor_mem_gfni(
                                        dst_row, coeffs + static_cast<size_t>(i) * len, crow[i], len);
                                }
                                if (j < spill && (!parity_write_mask || parity_write_mask[bulk_r + j] != 0)) {
                                    // Preserve coeffs[K+j] intact for IFFT_0 below!
                                    if (zero_copy_planar) {
                                        if (eff_nt && r2b16_is_aligned64(parity_shards[bulk_r + j] + off)) {
                                            store_mem_nt_avx2(parity_shards[bulk_r + j] + off, dst_row, len);
                                        } else {
                                            copy_mem_avx2(parity_shards[bulk_r + j] + off, dst_row, len);
                                        }
                                    } else {
                                        uint8_t* tmp_row = ev + static_cast<size_t>(K + j) * len;
                                        copy_mem_avx2(tmp_row, dst_row, len);
                                        store_shard_slice(parity_shards[bulk_r + j], tmp_row, off, len, eff_nt, tail_tl);
                                    }
                                }
                            }
                            if (ts > 1u && !barrier_sync_r2b(bar)) return false;
                        } else {
                            for (uint32_t i = lt; i < K; i += ts) {
                                tower_scale_mem_gfni(ev + static_cast<size_t>(i) * len,
                                                     coeffs + static_cast<size_t>(i) * len,
                                                     spill_mini_lam_surv_tw[i], len);
                            }
                            if (ts > 1u && !barrier_sync_r2b(bar)) return false;
                            if (!ifft_slab(ev, P, 0u, len, K, lt, ts, bar)) return false;
                            if (!formal_deriv_parallel_r2b(ev, P, len, all_unit_deriv, deriv_tw.data(),
                                                      lt, ts, bar)) return false;
                            if (!fft_slab(ev, P, 0u, len, P, lt, ts, bar)) return false;
                            for (uint32_t j = lt; j < spill_d; j += ts) {
                                uint8_t* dst_row = coeffs + static_cast<size_t>(K + j) * len;
                                tower_scale_mem_gfni(dst_row, ev + static_cast<size_t>(K + j) * len,
                                                     spill_mini_inv_lam_d_tw[j], len);
                                if (j < spill && (!parity_write_mask || parity_write_mask[bulk_r + j] != 0)) {
                                    if (zero_copy_planar) {
                                        if (eff_nt && r2b16_is_aligned64(parity_shards[bulk_r + j] + off)) {
                                            store_mem_nt_avx2(parity_shards[bulk_r + j] + off, dst_row, len);
                                        } else {
                                            copy_mem_avx2(parity_shards[bulk_r + j] + off, dst_row, len);
                                        }
                                    } else {
                                        uint8_t* tmp_row = ev + static_cast<size_t>(K + j) * len;
                                        copy_mem_avx2(tmp_row, dst_row, len);
                                        store_shard_slice(parity_shards[bulk_r + j], tmp_row, off, len, eff_nt, tail_tl);
                                    }
                                }
                            }
                            if (ts > 1u && !barrier_sync_r2b(bar)) return false;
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
                            const uint8_t* wmask =
                                parity_write_mask ? (parity_write_mask + p_done) : nullptr;
                            if (p_done == last_active_p_done) {
                                if (zero_copy_planar) {
                                    if (!fft_slab_to_ptrs(coeffs, parity_shards + p_done, wmask, take,
                                                     off, P, shift, len, blk_out, eff_nt, lt, ts,
                                                     bar, eff_nt && (ptr_mode == 1u))) return false;
                                } else {
                                    if (!fft_slab(coeffs, P, shift, len, blk_out, lt, ts, bar)) return false;
                                    for (uint32_t i = lt; i < blk_out; i += ts) {
                                        if (!wmask || wmask[i] != 0) {
                                            store_shard_slice(parity_shards[p_done + i],
                                                              coeffs + static_cast<size_t>(i) * len,
                                                              off, len, eff_nt, tail_tl);
                                        }
                                    }
                                    if (ts > 1u && !barrier_sync_r2b(bar)) return false;
                                }
                            } else {
                                if (!fft_slab_from_src(ev, coeffs, P, shift, len, blk_out, lt, ts, bar)) return false;
                                for (uint32_t i = lt; i < blk_out; i += ts) {
                                    if (!wmask || wmask[i] != 0) {
                                        store_shard_slice(parity_shards[p_done + i],
                                                          ev + static_cast<size_t>(i) * len, off,
                                                          len, eff_nt, tail_tl);
                                    }
                                }
                                if (ts > 1u && !barrier_sync_r2b(bar)) return false;
                            }
                        }
                        p_done += take;
                        shift += P;
                    }
                    return true;
                },
                eff_nt);
        }

        // MidRateFull: cached encode locator -> input-pruned IFFT -> formal deriv -> output-pruned FFT!
        const bool eff_nt = allow_nt && effective_nt_for(shard_bytes, pool);
        return dispatch_tiles(
            shard_bytes, workspace, pool,
            [&](uint8_t* slab, size_t off, size_t len, uint32_t lt, uint32_t ts,
                SpinBarrier* bar, const ShardTailLayout* tail_tl) noexcept -> bool {
                const size_t d_off = data_base_off + off;
                // Only populate [0..K): ifft_slab(..., K) overwrites [K..n_par) via zero_hi!
                for (uint32_t i = lt; i < K; i += ts) {
                    const uint8_t* p = data_shards.get(i);
                    if (p != nullptr) {
                        load_and_scale_shard_slice(slab + static_cast<size_t>(i) * len,
                                                   p, d_off, len, mid_enc_lam_tw[i], tail_tl);
                    } else {
                        std::memset(slab + static_cast<size_t>(i) * len, 0, len);
                    }
                }
                if (ts > 1u && !barrier_sync_r2b(bar)) return false;
                if (!ifft_slab(slab, n_par, 0u, len, K, lt, ts, bar)) return false;
                if (!formal_deriv_parallel_r2b(slab, n_par, len, all_unit_deriv, deriv_tw.data(),
                                          lt, ts, bar)) return false;
                if (!fft_slab(slab, n_par, 0u, len, N, lt, ts, bar)) return false;
                for (uint32_t r = lt; r < M; r += ts) {
                    if (!parity_write_mask || parity_write_mask[r] != 0) {
                        scale_and_store_shard_slice(parity_shards[r],
                                                    slab + static_cast<size_t>(K + r) * len, off,
                                                    len, mid_enc_inv_lamd_tw[r], eff_nt, tail_tl);
                    }
                }
                if (ts > 1u && !barrier_sync_r2b(bar)) return false;
                return true;
            },
            eff_nt);
    }

    inline CodecStatus encode_internal(const uint8_t* const* data_shards,
                                       uint8_t* const* parity_shards,
                                       const uint8_t* parity_write_mask,
                                       size_t shard_bytes,
                                       CodecWorkspace& workspace,
                                       PinnedThreadPool* pool) const {
        return encode_internal(R2bPtrSlice{data_shards, nullptr, 0u}, 0u, parity_shards,
                               parity_write_mask, shard_bytes, workspace, pool);
    }

    CodecStatus verify_fused_internal(const void* const* original_data,
                                      const void* const* recovery_data,
                                      size_t shard_bytes,
                                      CodecWorkspace& workspace,
                                      bool& out_match,
                                      PinnedThreadPool* pool) const {
        if (M == 0u || shard_bytes == 0u) {
            out_match = true;
            return CodecStatus::Ok;
        }
        const auto& sec = CHEETAH_R2B_SEC_KERNELS();
        const R2bPtrSlice data_ptrs{nullptr, original_data, 0u};
        const R2bPtrSlice rec_ptrs{nullptr, recovery_data, 0u};
        std::atomic<uint32_t> mismatch{0u};

        // 0B-workspace RAID-5 verify fastpath (R == 1).
        if (profile == LCHProfile::HighRate && M == 1u) {
            const uint8_t* p_rec = rec_ptrs.get(0u);
            const size_t num_stripes = shard_bytes / 64u;
            constexpr size_t kSub = 128u;
            auto run_r = [&](size_t off, size_t len) noexcept {
                if (K == 1u) {
                    const uint8_t* d0 = data_ptrs.get(0u);
                    for (size_t sub = 0u; sub < len; ) {
                        if (mismatch.load(std::memory_order_relaxed) != 0u) return;
                        const size_t slen = std::min(kSub, len - sub);
                        if (sec.xor_cmp_or_reduce(d0 + off + sub, p_rec + off + sub, slen) != 0u) {
                            mismatch.store(1u, std::memory_order_relaxed);
                            return;
                        }
                        sub += slen;
                    }
                    return;
                }
                alignas(64) uint8_t tmp[kSub];
                const uint8_t* bsrcs[32];
                for (size_t sub = 0u; sub < len; ) {
                    if (mismatch.load(std::memory_order_relaxed) != 0u) return;
                    const size_t slen = std::min(kSub, len - sub);
                    const size_t cur = off + sub;
                    for (uint32_t jb = 0u; jb < K; jb += 32u) {
                        const uint32_t jcnt = std::min<uint32_t>(32u, K - jb);
                        for (uint32_t u = 0u; u < jcnt; ++u) bsrcs[u] = data_ptrs.get(jb + u) + cur;
                        r2b16_raid5_xor_batch(tmp, bsrcs, jcnt, 0u, slen, jb == 0u, false);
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
                r2b_invoke_1t_range(run_r, 0u, shard_bytes);
            } else {
                if (!r2b_pool_dispatch_chunks(
                        pool, num_stripes, [&](const ThreadContext&, size_t sb, size_t se) noexcept {
                            if (sb < se) run_r(sb * 64u, (se - sb) * 64u);
                        })) {
                    out_match = false;
                    return CodecStatus::InternalError;
                }
                if (const size_t tail = shard_bytes & size_t{63u}; tail > 0u) {
                    r2b_invoke_1t_range(run_r, num_stripes * 64u, tail);
                }
            }
            out_match = (mismatch.load(std::memory_order_acquire) == 0u);
            return CodecStatus::Ok;
        }

        const size_t v_tile_cap = compute_verify_tile_cap(
            static_cast<size_t>(M), size_t{64u}, static_cast<size_t>(block));
        const size_t v_tile = std::min(r2b16_phys_bytes64(shard_bytes), v_tile_cap);
        const size_t enc_ws = required_workspace_bytes(v_tile);
        size_t req_ws = 0u;
        if (enc_ws == kWorkspaceOverflow || !checked_align64_sz(enc_ws, req_ws) ||
            workspace.capacity_bytes() < req_ws) {
            return CodecStatus::WorkspaceTooSmall;
        }
        if (req_ws > 0u &&
            (!workspace.data() ||
             (reinterpret_cast<uintptr_t>(workspace.data()) & size_t{63u}) != 0u)) {
            return CodecStatus::UnalignedBuffer;
        }

        auto cmp_row = [&](const uint8_t* slab_row, const uint8_t* rec_shard, size_t abs_off,
                           size_t len, const ShardTailLayout* tail_tl = nullptr) noexcept {
            if (tail_tl != nullptr) [[unlikely]] {
                alignas(64) uint8_t pkt[64];
                alignas(64) uint8_t wire_tail[64];
                copy_mem_avx2(pkt, slab_row, size_t{64u});
                if (has_gl8_conj) {
                    apply_gl8_affine_inplace(pkt, gl8_inv, size_t{64u});
                }
                if (!use_planar) {
                    alignas(64) uint8_t il_pkt[64];
                    copy_interleave_64B(il_pkt, pkt, size_t{64u}, false);
                    commit_tail_out(wire_tail, il_pkt, *tail_tl);
                } else {
                    commit_tail_out(wire_tail, pkt, *tail_tl);
                }
                if (sec.xor_cmp_or_reduce(wire_tail, rec_shard + abs_off, tail_tl->tail_bytes) != 0u) {
                    mismatch.store(1u, std::memory_order_relaxed);
                }
                return;
            }
            if (use_planar && !has_gl8_conj) {
                if (sec.xor_cmp_or_reduce(slab_row, rec_shard + abs_off, len) != 0u) {
                    mismatch.store(1u, std::memory_order_relaxed);
                }
                return;
            }
            constexpr size_t kTmp = 64u;
            alignas(64) uint8_t tmp_a[kTmp];
            alignas(64) uint8_t tmp_b[kTmp];
            for (size_t sub = 0u; sub < len; ) {
                const size_t slen = std::min(kTmp, len - sub);
                const uint8_t* src_cur = slab_row + sub;
                if (has_gl8_conj) {
                    copy_mem_avx2(tmp_a, src_cur, slen);
                    apply_gl8_affine_inplace(tmp_a, gl8_inv, slen);
                    src_cur = tmp_a;
                }
                const uint8_t* cmp_ptr = src_cur;
                if (!use_planar) {
                    copy_interleave_64B(tmp_b, src_cur, slen, false);
                    cmp_ptr = tmp_b;
                }
                if (sec.xor_cmp_or_reduce(cmp_ptr, rec_shard + abs_off + sub, slen) != 0u) {
                    mismatch.store(1u, std::memory_order_relaxed);
                    return;
                }
                sub += slen;
            }
        };

        for (size_t base = 0u; base < shard_bytes; ) {
            if (mismatch.load(std::memory_order_acquire) != 0u) break;
            const size_t cur_slice = std::min(v_tile_cap, shard_bytes - base);
            CodecStatus st = CodecStatus::Ok;

            if (profile == LCHProfile::HighRate) {
                const uint32_t T = block;
                const uint32_t mapped_k = has_spillover ? bulk_k : K;
                st = dispatch_tiles(
                    cur_slice, workspace, pool,
                    [&](uint8_t* slab, size_t off, size_t len, uint32_t lt, uint32_t ts,
                        SpinBarrier* bar, const ShardTailLayout* tail_tl) noexcept -> bool {
                        if (ts == 1u && mismatch.load(std::memory_order_relaxed) != 0u) return true;
                        const bool zero_copy_planar = (tail_tl == nullptr) && use_planar && !has_gl8_conj;
                        const size_t abs_off = base + off;
                        uint8_t* acc = slab;
                        uint8_t* tmp =
                            single_bulk_no_tmp() ? nullptr : (slab + static_cast<size_t>(T) * len);
                        bool acc_init = false;
                        uint32_t pos = 0u;
                        uint32_t shift = T;
                        while (pos < mapped_k) {
                            const uint32_t take = std::min(T, mapped_k - pos);
                            if (zero_copy_planar) {
                                if (!acc_init) {
                                    if (!ifft_slab_from_ptrs(acc, data_ptrs.sub(pos), nullptr, take,
                                                        abs_off, T, shift, len, take, lt, ts, bar)) return false;
                                    acc_init = true;
                                } else {
                                    if (!ifft_slab_from_ptrs_xor_acc(acc, tmp, data_ptrs.sub(pos),
                                                                nullptr, take, abs_off, T, shift,
                                                                len, take, lt, ts, bar)) return false;
                                }
                            } else {
                                uint8_t* dst_blk = acc_init ? tmp : acc;
                                for (uint32_t i = lt; i < take; i += ts) {
                                    load_shard_slice(dst_blk + static_cast<size_t>(i) * len,
                                                     data_ptrs.get(pos + i), abs_off, len, tail_tl);
                                }
                                if (ts > 1u && !barrier_sync_r2b(bar)) return false;
                                if (!ifft_slab(dst_blk, T, shift, len, take, lt, ts, bar)) return false;
                                if (acc_init) {
                                    for (uint32_t i = lt; i < T; i += ts) {
                                        xor_mem_avx2(acc + static_cast<size_t>(i) * len,
                                                     tmp + static_cast<size_t>(i) * len, len);
                                    }
                                    if (ts > 1u && !barrier_sync_r2b(bar)) return false;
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
                            if (ts > 1u && !barrier_sync_r2b(bar)) return false;
                        }
                        if (!has_spillover) {
                            if (!fft_slab(acc, T, 0u, len, M, lt, ts, bar)) return false;
                            for (uint32_t r = lt; r < M; r += ts) {
                                cmp_row(acc + static_cast<size_t>(r) * len, rec_ptrs.get(r),
                                        abs_off, len, tail_tl);
                            }
                            if (ts > 1u && !barrier_sync_r2b(bar)) return false;
                            return true;
                        }
                        if (!fft_slab(acc, T, 0u, len, T, lt, ts, bar)) return false;
                        for (uint32_t j = lt; j < spill; j += ts) {
                            uint8_t* dst_d = acc + static_cast<size_t>(M + j) * len;
                            if (zero_copy_planar) {
                                xor_mem_avx2(dst_d, data_ptrs.get(bulk_k + j) + abs_off, len);
                            } else {
                                uint8_t* scratch_row = tmp + static_cast<size_t>(M + j) * len;
                                load_shard_slice(scratch_row, data_ptrs.get(bulk_k + j), abs_off,
                                                 len, tail_tl);
                                xor_mem_avx2(dst_d, scratch_row, len);
                            }
                        }
                        if (ts > 1u && !barrier_sync_r2b(bar)) return false;
                        if (spill_mode == SpilloverMode::Cauchy) {
                            const uint32_t d = spill_d;
                            for (uint32_t i = lt; i < M; i += ts) {
                                uint8_t* row = acc + static_cast<size_t>(i) * len;
                                const TowerTwiddle* crow =
                                    spill_cauchy_tw.data() + static_cast<size_t>(i) * d;
                                for (uint32_t j = 0u; j < d; ++j) {
                                    tower_scale_xor_mem_gfni(
                                        row, acc + static_cast<size_t>(M + j) * len, crow[j], len);
                                }
                                cmp_row(row, rec_ptrs.get(i), abs_off, len, tail_tl);
                            }
                            if (ts > 1u && !barrier_sync_r2b(bar)) return false;
                        } else {
                            for (uint32_t i = lt; i < M; i += ts) {
                                std::memset(tmp + static_cast<size_t>(i) * len, 0, len);
                            }
                            for (uint32_t j = lt; j < spill_d; j += ts) {
                                tower_scale_mem_gfni(tmp + static_cast<size_t>(M + j) * len,
                                                     acc + static_cast<size_t>(M + j) * len,
                                                     spill_mini_lam_surv_tw[j], len);
                            }
                            if (ts > 1u && !barrier_sync_r2b(bar)) return false;
                            if (!ifft_slab(tmp, T, 0u, len, T, lt, ts, bar)) return false;
                            if (!formal_deriv_parallel_r2b(tmp, T, len, all_unit_deriv, deriv_tw.data(),
                                                      lt, ts, bar)) return false;
                            if (!fft_slab(tmp, T, 0u, len, M, lt, ts, bar)) return false;
                            for (uint32_t i = lt; i < M; i += ts) {
                                uint8_t* row = acc + static_cast<size_t>(i) * len;
                                tower_scale_xor_mem_gfni(row, tmp + static_cast<size_t>(i) * len,
                                                         spill_mini_inv_lam_d_tw[i], len);
                                cmp_row(row, rec_ptrs.get(i), abs_off, len, tail_tl);
                            }
                            if (ts > 1u && !barrier_sync_r2b(bar)) return false;
                        }
                        return true;
                    });
            } else if (profile == LCHProfile::LowRate) {
                const uint32_t P = block;
                const uint32_t mapped_r = has_spillover ? bulk_r : M;
                st = dispatch_tiles(
                    cur_slice, workspace, pool,
                    [&](uint8_t* slab, size_t off, size_t len, uint32_t lt, uint32_t ts,
                        SpinBarrier* bar, const ShardTailLayout* tail_tl) noexcept -> bool {
                        if (ts == 1u && mismatch.load(std::memory_order_relaxed) != 0u) return true;
                        const bool zero_copy_planar = (tail_tl == nullptr) && use_planar && !has_gl8_conj;
                        const size_t abs_off = base + off;
                        uint8_t* coeffs = slab;
                        uint8_t* ev = slab + static_cast<size_t>(P) * len;
                        if (!has_spillover) {
                            if (zero_copy_planar) {
                                if (!ifft_slab_from_ptrs(coeffs, data_ptrs, nullptr, K, abs_off, P, 0u,
                                                    len, K, lt, ts, bar)) return false;
                            } else {
                                for (uint32_t i = lt; i < K; i += ts) {
                                    load_shard_slice(coeffs + static_cast<size_t>(i) * len,
                                                     data_ptrs.get(i), abs_off, len, tail_tl);
                                }
                                if (ts > 1u && !barrier_sync_r2b(bar)) return false;
                                if (!ifft_slab(coeffs, P, 0u, len, K, lt, ts, bar)) return false;
                            }
                        } else {
                            for (uint32_t i = lt; i < K; i += ts) {
                                load_shard_slice(coeffs + static_cast<size_t>(i) * len,
                                                 data_ptrs.get(i), abs_off, len, tail_tl);
                            }
                            if (ts > 1u && !barrier_sync_r2b(bar)) return false;
                            if (spill_mode == SpilloverMode::Cauchy) {
                                for (uint32_t j = lt; j < spill_d; j += ts) {
                                    uint8_t* dst_row = coeffs + static_cast<size_t>(K + j) * len;
                                    std::memset(dst_row, 0, len);
                                    const TowerTwiddle* crow =
                                        spill_cauchy_tw.data() + static_cast<size_t>(j) * K;
                                    for (uint32_t i = 0u; i < K; ++i) {
                                        tower_scale_xor_mem_gfni(
                                            dst_row, coeffs + static_cast<size_t>(i) * len, crow[i],
                                            len);
                                    }
                                    if (j < spill) {
                                        cmp_row(dst_row, rec_ptrs.get(bulk_r + j), abs_off, len, tail_tl);
                                    }
                                }
                                if (ts > 1u && !barrier_sync_r2b(bar)) return false;
                            } else {
                                for (uint32_t i = lt; i < K; i += ts) {
                                    tower_scale_mem_gfni(ev + static_cast<size_t>(i) * len,
                                                         coeffs + static_cast<size_t>(i) * len,
                                                         spill_mini_lam_surv_tw[i], len);
                                }
                                if (ts > 1u && !barrier_sync_r2b(bar)) return false;
                                if (!ifft_slab(ev, P, 0u, len, K, lt, ts, bar)) return false;
                                if (!formal_deriv_parallel_r2b(ev, P, len, all_unit_deriv,
                                                          deriv_tw.data(), lt, ts, bar)) return false;
                                if (!fft_slab(ev, P, 0u, len, P, lt, ts, bar)) return false;
                                for (uint32_t j = lt; j < spill_d; j += ts) {
                                    uint8_t* dst_row = coeffs + static_cast<size_t>(K + j) * len;
                                    tower_scale_mem_gfni(dst_row,
                                                         ev + static_cast<size_t>(K + j) * len,
                                                         spill_mini_inv_lam_d_tw[j], len);
                                    if (j < spill) {
                                        cmp_row(dst_row, rec_ptrs.get(bulk_r + j), abs_off, len, tail_tl);
                                    }
                                }
                                if (ts > 1u && !barrier_sync_r2b(bar)) return false;
                            }
                            if (mapped_r == 0u) return true;
                            if (!ifft_slab(coeffs, P, 0u, len, P, lt, ts, bar)) return false;
                        }
                        uint32_t p_done = 0u;
                        uint32_t shift = P;
                        while (p_done < mapped_r) {
                            const uint32_t take = std::min(P, mapped_r - p_done);
                            if (p_done + take >= mapped_r) {
                                if (!fft_slab(coeffs, P, shift, len, take, lt, ts, bar)) return false;
                                for (uint32_t i = lt; i < take; i += ts) {
                                    cmp_row(coeffs + static_cast<size_t>(i) * len,
                                            rec_ptrs.get(p_done + i), abs_off, len, tail_tl);
                                }
                                if (ts > 1u && !barrier_sync_r2b(bar)) return false;
                            } else {
                                if (!fft_slab_from_src(ev, coeffs, P, shift, len, take, lt, ts, bar)) return false;
                                for (uint32_t i = lt; i < take; i += ts) {
                                    cmp_row(ev + static_cast<size_t>(i) * len,
                                            rec_ptrs.get(p_done + i), abs_off, len, tail_tl);
                                }
                                if (ts > 1u && !barrier_sync_r2b(bar)) return false;
                            }
                            p_done += take;
                            shift += P;
                        }
                        return true;
                    });
            } else {
                // MidRateFull
                st = dispatch_tiles(
                    cur_slice, workspace, pool,
                    [&](uint8_t* slab, size_t off, size_t len, uint32_t lt, uint32_t ts,
                        SpinBarrier* bar, const ShardTailLayout* tail_tl) noexcept -> bool {
                        if (ts == 1u && mismatch.load(std::memory_order_relaxed) != 0u) return true;
                        const size_t abs_off = base + off;
                        for (uint32_t i = lt; i < K; i += ts) {
                            load_and_scale_shard_slice(slab + static_cast<size_t>(i) * len,
                                                       data_ptrs.get(i), abs_off, len,
                                                       mid_enc_lam_tw[i], tail_tl);
                        }
                        if (ts > 1u && !barrier_sync_r2b(bar)) return false;
                        if (!ifft_slab(slab, n_par, 0u, len, K, lt, ts, bar)) return false;
                        if (!formal_deriv_parallel_r2b(slab, n_par, len, all_unit_deriv, deriv_tw.data(),
                                                  lt, ts, bar)) return false;
                        if (!fft_slab(slab, n_par, 0u, len, N, lt, ts, bar)) return false;
                        for (uint32_t r = lt; r < M; r += ts) {
                            uint8_t* row = slab + static_cast<size_t>(K + r) * len;
                            tower_scale_mem_gfni(row, row, mid_enc_inv_lamd_tw[r], len);
                            cmp_row(row, rec_ptrs.get(r), abs_off, len, tail_tl);
                        }
                        if (ts > 1u && !barrier_sync_r2b(bar)) return false;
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
    // Stage-3 #6A: Wider Zero-FWHT Barycentric Streaming (1 <= E_data <= 16)
    // Exact generalized-RS Lagrange interpolation across ALL 4 profiles (incl.
    // Spillover!), computing log_N and log_D[0..K-1] ONCE outside strip/thread loops!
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

    CHEETAH_NOINLINE_NOVEC uint16_t compute_bary_log_D_for_surv(
        uint32_t cs,
        bool is_parity,
        const uint32_t* c_erased,
        const uint32_t* c_psurv,
        uint32_t e_d) const noexcept {
        uint32_t log_D = bary_w_logs[cs];
        for (uint32_t u = 0; u < e_d; ++u) {
            if (!is_parity || c_psurv[u] != cs) {
                log_D = add_mod_65535(log_D, subspace_log[cs ^ c_psurv[u]]);
            }
        }
        for (uint32_t d = 0; d < e_d; ++d) {
            log_D = sub_mod_65535(log_D, subspace_log[cs ^ c_erased[d]]);
        }
        return static_cast<uint16_t>(log_D);
    }

    // Build twiddles strictly for output group [g_start, g_end) (<= 8 outputs per SIMD group!).
    CHEETAH_NOINLINE_NOVEC void compute_bary_group_tw(
        uint32_t cs,
        uint32_t log_D,
        const uint32_t* c_erased,
        const uint32_t* log_N,
        uint32_t g_start,
        uint32_t g_end,
        TowerTwiddle* out_tw_group) const noexcept {
        for (uint32_t m = g_start; m < g_end; ++m) {
            const uint32_t diff_log = subspace_log[c_erased[m] ^ cs];
            const uint32_t lg = sub_mod_65535(sub_mod_65535(log_N[m], log_D), diff_log);
            out_tw_group[m - g_start] = make_tower_twiddle_fast(log_exp->exp_tbl[lg]);
        }
    }

    bool dispatch_bary_batch_stripe(uint8_t* const* dsts,
                                    const uint8_t* const* srcs,
                                    const TowerTwiddle* tw0,
                                    const TowerTwiddle* tw1,
                                    const TowerTwiddle* tw2,
                                    const TowerTwiddle* tw3,
                                    uint32_t grp_e,
                                    uint32_t count,
                                    size_t off,
                                    size_t len,
                                    bool first_batch,
                                    bool last_batch,
                                    bool eff_nt) const noexcept {
        auto run_aligned = [&](uint8_t* const* d_ptrs, const uint8_t* const* s_ptrs, size_t a_off,
                               size_t a_len, bool allow_nt_aligned) noexcept -> bool {
            const bool nt = first_batch && last_batch && allow_nt_aligned &&
                            r2b16_all_dsts_aligned64(d_ptrs, grp_e, a_off);
            if (grp_e == 1u) {
                if (a_len >= 1024u) {
                    uint8_t* d0 = d_ptrs[0] + a_off;
                    for (uint32_t j = 0; j < count; ++j) {
                        if (first_batch && j == 0u) {
                            tower_scale_mem_gfni(d0, s_ptrs[0] + a_off, tw0[0], a_len);
                        } else {
                            tower_scale_xor_mem_gfni(d0, s_ptrs[j] + a_off, tw0[j], a_len);
                        }
                    }
                    return false;
                }
                bary_accum_1_gfni(d_ptrs[0], s_ptrs, tw0, count, a_off, a_len, first_batch, nt);
                return nt;
            }
            if (grp_e == 2u) {
                bary_accum_2_gfni(d_ptrs[0], d_ptrs[1], s_ptrs, tw0, tw1, count, a_off, a_len,
                                  first_batch, nt);
            } else if (grp_e == 3u) {
                bary_accum_3_gfni(d_ptrs, s_ptrs, tw0, tw1, tw2, count, a_off, a_len, first_batch,
                                  nt);
            } else {
                bary_accum_4_gfni(d_ptrs, s_ptrs, tw0, tw1, tw2, tw3, count, a_off, a_len,
                                  first_batch, nt);
            }
            return nt;
        };
        const size_t bulk = len & ~size_t{63u};
        bool did_nt = false;
        if (bulk > 0u) [[likely]] {
            did_nt = run_aligned(dsts, srcs, off, bulk, eff_nt);
        }
        if (const size_t tail = len & size_t{63u}; tail > 0u) [[unlikely]] {
            dispatch_bary_batch_stripe_tail(dsts, srcs, tw0, tw1, tw2, tw3, grp_e, count,
                                            off + bulk, tail, first_batch);
        }
        return did_nt;
    }

    CHEETAH_NOINLINE_NOVEC void dispatch_bary_batch_stripe_tail(
        uint8_t* const* dsts,
        const uint8_t* const* srcs,
        const TowerTwiddle* tw0,
        const TowerTwiddle* tw1,
        const TowerTwiddle* tw2,
        const TowerTwiddle* tw3,
        uint32_t grp_e,
        uint32_t count,
        size_t tail_off,
        size_t tail,
        bool first_batch) const noexcept {
        if (grp_e == 0u || grp_e > 4u) return;
        const ShardTailLayout tl = make_shard_tail_layout(tail, uint8_t{2u}, uint8_t{64u}, use_planar);
        alignas(64) uint8_t dst_pkts[4][64]{};
        alignas(64) uint8_t src_pkts[8][64];
        uint8_t* dp[4];
        const uint8_t* sp[8];
        for (uint32_t u = 0u; u < 8u; ++u) sp[u] = src_pkts[u];
        for (uint32_t m = 0u; m < grp_e; ++m) {
            dp[m] = dst_pkts[m];
            if (!first_batch) stage_tail_in(dst_pkts[m], dsts[m] + tail_off, tl);
        }
        for (uint32_t jb = 0u; jb < count; jb += 8u) {
            const uint32_t jcnt = std::min<uint32_t>(8u, count - jb);
            for (uint32_t u = 0u; u < jcnt; ++u) {
                stage_tail_in(src_pkts[u], srcs[jb + u] + tail_off, tl);
            }
            const bool fb = first_batch && (jb == 0u);
            if (grp_e == 1u) {
                bary_accum_1_gfni(dp[0], sp, tw0 + jb, jcnt, 0u, 64u, fb, false);
            } else if (grp_e == 2u) {
                bary_accum_2_gfni(dp[0], dp[1], sp, tw0 + jb, tw1 + jb, jcnt, 0u, 64u, fb, false);
            } else if (grp_e == 3u) {
                bary_accum_3_gfni(dp, sp, tw0 + jb, tw1 + jb, tw2 + jb, jcnt, 0u, 64u, fb, false);
            } else {
                bary_accum_4_gfni(dp, sp, tw0 + jb, tw1 + jb, tw2 + jb, tw3 + jb, jcnt, 0u, 64u, fb, false);
            }
        }
        for (uint32_t m = 0u; m < grp_e; ++m) {
            commit_tail_out(dsts[m] + tail_off, dst_pkts[m], tl);
        }
    }

    struct R2bBaryOneshotWs {
        uint32_t c_erased[kMaxBaryE];
        uint32_t log_N[kMaxBaryE];
        uint8_t* dsts[kMaxBaryE];
    };

    CHEETAH_NOINLINE CodecStatus setup_direct_bary_oneshot_ws(uint8_t* const* shards,
                                                              const uint8_t* erased_mask,
                                                              uint32_t e_d,
                                                              uint16_t* surv_log_D,
                                                              uint32_t* surv_slots,
                                                              R2bBaryOneshotWs& bws) const noexcept {
        uint32_t p_surv[kMaxBaryE] = {};
        uint32_t c_psurv[kMaxBaryE] = {};
        uint32_t di = 0u;
        for (uint32_t j = 0u; j < K && di < e_d; ++j) {
            if (erased_mask[j] != 0u) {
                bws.c_erased[di] = coord_of_shard(j);
                bws.dsts[di] = shards[j];
                ++di;
            }
        }
        uint32_t pi = 0u;
        for (uint32_t r = 0u; r < M && pi < e_d; ++r) {
            if (erased_mask[K + r] == 0u) {
                p_surv[pi] = K + r;
                c_psurv[pi] = coord_of_shard(K + r);
                ++pi;
            }
        }
        if (di != e_d || pi != e_d) return CodecStatus::TooManyErasures;
        compute_bary_numerators(bws.c_erased, c_psurv, e_d, bws.log_N);
        uint32_t s_pos = 0u;
        for (uint32_t j = 0u; j < K; ++j) {
            if (erased_mask[j] != 0u) continue;
            surv_slots[s_pos] = j;
            surv_log_D[s_pos] = compute_bary_log_D_for_surv(
                coord_of_shard(j), false, bws.c_erased, c_psurv, e_d);
            ++s_pos;
        }
        for (uint32_t u = 0u; u < e_d; ++u) {
            surv_slots[s_pos] = p_surv[u];
            surv_log_D[s_pos] = compute_bary_log_D_for_surv(
                c_psurv[u], true, bws.c_erased, c_psurv, e_d);
            ++s_pos;
        }
        return CodecStatus::Ok;
    }

    CHEETAH_NOINLINE void run_direct_bary_oneshot_range(uint8_t* const* shards,
                                                        const uint16_t* surv_log_D,
                                                        const uint32_t* surv_slots,
                                                        const R2bBaryOneshotWs& bws,
                                                        uint32_t e_d,
                                                        size_t strip_cap,
                                                        bool eff_nt,
                                                        size_t range_off,
                                                        size_t range_len) const {
        constexpr uint32_t kBatch = 8u;
        const uint8_t* b_srcs[kBatch];
        TowerTwiddle b_tw[8][kBatch];
        TowerTwiddle tmp_tw[8];
        bool did_nt = false;
        for (size_t sub = 0; sub < range_len; sub += strip_cap) {
            const size_t slen = std::min(strip_cap, range_len - sub);
            for (uint32_t pos = 0u; pos < K; pos += kBatch) {
                const uint32_t cnt = std::min<uint32_t>(kBatch, K - pos);
                for (uint32_t bi = 0u; bi < cnt; ++bi) {
                    b_srcs[bi] = shards[surv_slots[pos + bi]];
                }
                const bool first = (pos == 0u);
                const bool last = ((pos + cnt) == K);
                uint32_t g = 0u;
#if defined(CHEETAH_INSTANTIATE_AVX512_GFNI)
                for (; !(eff_nt && K <= kBatch) && g + 8u <= e_d; g += 8u) {
                    for (uint32_t bi = 0u; bi < cnt; ++bi) {
                        const uint32_t slot = surv_slots[pos + bi];
                        compute_bary_group_tw(coord_of_shard(slot), surv_log_D[pos + bi],
                                              bws.c_erased, bws.log_N, g, g + 8u, tmp_tw);
                        for (uint32_t m = 0u; m < 8u; ++m) b_tw[m][bi] = tmp_tw[m];
                    }
                    const TowerTwiddle* tw8_ptrs[8] = {
                        b_tw[0], b_tw[1], b_tw[2], b_tw[3], b_tw[4], b_tw[5], b_tw[6], b_tw[7]
                    };
                    const size_t bulk = slen & ~size_t{63u};
                    if (bulk > 0u) [[likely]] {
                        bary_accum_8_gfni(bws.dsts + g, b_srcs, tw8_ptrs, cnt,
                                          range_off + sub, bulk, first);
                    }
                    if (const size_t tail = slen & size_t{63u}; tail > 0u) [[unlikely]] {
                        dispatch_bary_batch_stripe_tail(
                            bws.dsts + g, b_srcs, b_tw[0], b_tw[1], b_tw[2], b_tw[3], 4u, cnt,
                            range_off + sub + bulk, tail, first);
                        dispatch_bary_batch_stripe_tail(
                            bws.dsts + g + 4u, b_srcs, b_tw[4], b_tw[5], b_tw[6], b_tw[7], 4u, cnt,
                            range_off + sub + bulk, tail, first);
                    }
                }
#endif
                for (; g < e_d; g += 4u) {
                    const uint32_t g_end = std::min<uint32_t>(e_d, g + 4u);
                    const uint32_t gn = g_end - g;
                    for (uint32_t bi = 0u; bi < cnt; ++bi) {
                        const uint32_t slot = surv_slots[pos + bi];
                        compute_bary_group_tw(coord_of_shard(slot), surv_log_D[pos + bi],
                                              bws.c_erased, bws.log_N, g, g_end, tmp_tw);
                        for (uint32_t m = 0u; m < gn; ++m) b_tw[m][bi] = tmp_tw[m];
                    }
                    did_nt |= dispatch_bary_batch_stripe(
                        bws.dsts + g, b_srcs, b_tw[0], b_tw[1], b_tw[2], b_tw[3], gn, cnt,
                        range_off + sub, slen, first, last, eff_nt);
                }
            }
        }
        if (did_nt) sfence_x86();
    }

    inline bool should_try_quotient_repair(uint32_t e_d) const noexcept {
        return profile == LCHProfile::HighRate && !has_spillover && !has_gl8_conj &&
               use_planar && log_exp != nullptr && !subspace_pt.empty() &&
               e_d >= 1u && e_d <= quotient_repair::kMaxQuotientTargets &&
               M >= 32u && K >= 96u && block >= 32u;
    }

    static constexpr uint32_t quotient_max_batch_ptrs() noexcept {
        return 16u;
    }

    CHEETAH_NOINLINE_NOVEC void run_quotient_schedule_tail(
        uint8_t* const* shards,
        const quotient_repair::QuotientScheduleView& qv,
        size_t tail_off,
        size_t tail_bytes) const noexcept {
        if (tail_bytes == 0u || qv.e_target == 0u || qv.e_target > 4u) return;
        const ShardTailLayout tl = make_shard_tail_layout(tail_bytes, uint8_t{2u}, uint8_t{64u}, use_planar);
        alignas(64) uint8_t dst_pkts[4][64]{};
        alignas(64) uint8_t raw_tail[64];
        alignas(64) uint8_t f_pkt[64];

        for (uint32_t ei = 0u; ei < qv.e_target; ++ei) {
            const uint32_t dcnt = qv.dirty_cnt[ei];
            if (dcnt == 0u) continue;
            const uint32_t base_d = qv.dirty_off[ei];
            std::memcpy(raw_tail, shards[qv.dirty_slots[base_d]] + tail_off, tail_bytes);
            for (uint32_t k = 1u; k < dcnt; ++k) {
                const uint8_t* sp = shards[qv.dirty_slots[base_d + k]] + tail_off;
                for (size_t j = 0u; j < tail_bytes; ++j) raw_tail[j] ^= sp[j];
            }
            stage_tail_in(dst_pkts[ei], raw_tail, tl);
        }

        for (uint32_t b = 0u; b < qv.num_batches; ++b) {
            const uint32_t cnt = qv.batch_cnt[b];
            if (cnt == 0u) continue;
            const uint32_t boff = qv.batch_off[b];
            std::memcpy(raw_tail, shards[qv.clean_slots[boff]] + tail_off, tail_bytes);
            for (uint32_t k = 1u; k < cnt; ++k) {
                const uint8_t* sp = shards[qv.clean_slots[boff + k]] + tail_off;
                for (size_t j = 0u; j < tail_bytes; ++j) raw_tail[j] ^= sp[j];
            }
            stage_tail_in(f_pkt, raw_tail, tl);
            if (qv.all_byte) {
                const uint8_t* qb = qv.q_byte_col4 + static_cast<size_t>(b) * 4u;
                for (uint32_t ei = 0u; ei < qv.e_target; ++ei) {
                    const TowerTwiddle btw = make_tower_twiddle_fast(qb[ei]);
                    tower_scale_xor_mem_gfni(dst_pkts[ei], f_pkt, btw, size_t{64u});
                }
            } else {
                const TowerTwiddle* tw = qv.q_tw_col4 + static_cast<size_t>(b) * 4u;
                for (uint32_t ei = 0u; ei < qv.e_target; ++ei) {
                    tower_scale_xor_mem_gfni(dst_pkts[ei], f_pkt, tw[ei], size_t{64u});
                }
            }
        }

        for (uint32_t ei = 0u; ei < qv.e_target; ++ei) {
            commit_tail_out(shards[qv.target_slots[ei]] + tail_off, dst_pkts[ei], tl);
        }
    }

    CHEETAH_NOINLINE void run_quotient_schedule_range(
        uint8_t* const* shards,
        const quotient_repair::QuotientScheduleView& qv,
        size_t range_off,
        size_t range_len) const noexcept {
        uint8_t* dsts[4] = {
            shards[qv.target_slots[0]],
            (qv.e_target > 1u) ? shards[qv.target_slots[1]] : nullptr,
            (qv.e_target > 2u) ? shards[qv.target_slots[2]] : nullptr,
            (qv.e_target > 3u) ? shards[qv.target_slots[3]] : nullptr,
        };
        const uint8_t* const* s_ro = shards;
        const size_t bulk = range_len & ~size_t{63u};
        constexpr size_t kQuotStrip = 4096u;
        for (size_t sub = 0u; sub < bulk; sub += kQuotStrip) {
            const size_t slen = std::min<size_t>(kQuotStrip, bulk - sub);
            if (qv.all_byte) {
                quotient_strip_byte_gfni(dsts, qv.e_target, s_ro, qv.dirty_slots, qv.dirty_off,
                                         qv.dirty_cnt, qv.clean_slots, qv.batch_off, qv.batch_cnt,
                                         qv.q_byte_col4, qv.num_batches, range_off + sub, slen);
            } else {
                quotient_strip_tower_gfni(dsts, qv.e_target, s_ro, qv.dirty_slots, qv.dirty_off,
                                          qv.dirty_cnt, qv.clean_slots, qv.batch_off, qv.batch_cnt,
                                          qv.q_tw_col4, qv.num_batches, range_off + sub, slen);
            }
        }
        if (const size_t tail = range_len & size_t{63u}; tail > 0u) [[unlikely]] {
            run_quotient_schedule_tail(shards, qv, range_off + bulk, tail);
        }
    }

    CHEETAH_NOINLINE CodecStatus exec_quotient_schedule(
        uint8_t* const* shards,
        const uint8_t* erased_mask,
        const quotient_repair::QuotientScheduleView& qv,
        uint32_t erased_par_cnt,
        size_t shard_bytes,
        CodecWorkspace& workspace,
        PinnedThreadPool* pool,
        DecodeMode mode) const {
        const size_t num_stripes = shard_bytes / 64u;
        if (!pool || pool->num_threads() <= 1u || num_stripes <= 1u ||
            strategy == ParallelStrategy::SingleThread) {
            run_quotient_schedule_range(shards, qv, 0u, shard_bytes);
        } else {
            if (!r2b_pool_dispatch_chunks(
                    pool, num_stripes, [&](const ThreadContext&, size_t sb, size_t se) noexcept {
                        if (sb < se) {
                            run_quotient_schedule_range(shards, qv, sb * 64u, (se - sb) * 64u);
                        }
                    })) {
                return CodecStatus::InternalError;
            }
            if (const size_t tail = shard_bytes & size_t{63u}; tail > 0u) {
                run_quotient_schedule_tail(shards, qv, num_stripes * 64u, tail);
            }
        }
        if (mode == DecodeMode::RecoverAllErased && erased_par_cnt > 0u && qv.needs_parity_reencode) {
            return encode_internal(shards, shards + K, erased_mask + K, shard_bytes, workspace, pool);
        }
        return CodecStatus::Ok;
    }

    CHEETAH_NOINLINE bool try_exec_quotient_oneshot(uint8_t* const* shards,
                                                    const uint8_t* erased_mask,
                                                    uint32_t e_d,
                                                    uint32_t erased_par_cnt,
                                                    size_t shard_bytes,
                                                    CodecWorkspace& workspace,
                                                    PinnedThreadPool* pool,
                                                    DecodeMode mode,
                                                    CodecStatus& out_status) const {
        if (!should_try_quotient_repair(e_d)) return false;
        if (e_d <= 2u && (mode == DecodeMode::RecoverDataOnly || erased_par_cnt == 0u) &&
            K >= 384u && static_cast<uint64_t>(K) * shard_bytes < (2ULL << 20)) {
            return false;
        }
        const uint32_t max_e = (mode == DecodeMode::RecoverAllErased &&
                                (e_d + erased_par_cnt) <= quotient_repair::kMaxQuotientTargets)
                                   ? (e_d + erased_par_cnt)
                                   : e_d;
        const uint32_t d = quotient_repair::choose_quotient_fiber_dim(K, M, block, n_dim, max_e);
        if (d < 3u) return false;
        const uint32_t max_g = 1u << d;

        quotient_repair::QuotientScratchBuffers qbuf{};
        if (!quotient_repair::carve_quotient_workspace(
                workspace.data(), workspace.capacity_bytes(), K, max_g, /*need_tw16=*/true, qbuf)) {
            return false;
        }
        quotient_repair::QuotientScheduleView qv{};
        if (!quotient_repair::build_quotient_schedule_gf16(
                K, M, block, n_par, n_dim, block_dim, erased_mask, e_d, erased_par_cnt,
                mode == DecodeMode::RecoverAllErased, quotient_max_batch_ptrs(),
                subspace_pt.data(), log_exp->log_tbl.data(), log_exp->exp_tbl.data(), alpha, qbuf,
                qv)) {
            return false;
        }
        out_status = exec_quotient_schedule(shards, erased_mask, qv, erased_par_cnt, shard_bytes,
                                            workspace, pool, mode);
        return true;
    }

    CHEETAH_NOINLINE CodecStatus exec_direct_bary_oneshot(uint8_t* const* shards,
                                                          const uint8_t* erased_mask,
                                                          uint32_t e_d,
                                                          uint32_t erased_par_cnt,
                                                          size_t shard_bytes,
                                                          CodecWorkspace& workspace,
                                                          PinnedThreadPool* pool,
                                                          DecodeMode mode) const {
        if (e_d == 0u || e_d > kMaxBaryE) return CodecStatus::InvalidArguments;
        uint8_t* cur = workspace.data();
        uint16_t* surv_log_D = reinterpret_cast<uint16_t*>(cur);
        cur += align64(static_cast<size_t>(K) * sizeof(uint16_t));
        uint32_t* surv_slots = reinterpret_cast<uint32_t*>(cur);
        cur += align64(static_cast<size_t>(K) * sizeof(uint32_t));
        static_assert(sizeof(R2bBaryOneshotWs) <= size_t{256u}, "Fits in >=256B min slab_bytes_for_tile(64)");
        auto* bws = new (static_cast<void*>(cur)) R2bBaryOneshotWs{};
        if (const CodecStatus sst = setup_direct_bary_oneshot_ws(
                shards, erased_mask, e_d, surv_log_D, surv_slots, *bws);
            sst != CodecStatus::Ok) {
            return sst;
        }
        const size_t num_stripes = shard_bytes / 64u;
        const bool eff_nt = (mode == DecodeMode::RecoverAllErased && erased_par_cnt > 0u)
                                ? false
                                : effective_nt_for(shard_bytes, pool);
        const size_t strip_cap = std::min<size_t>(
            r2b16_phys_bytes64(shard_bytes),
            (e_d == 1u) ? size_t{8192u} : ((e_d <= 4u) ? size_t{4096u} : size_t{2048u}));
        if (!pool || pool->num_threads() <= 1u || num_stripes <= 1u ||
            strategy == ParallelStrategy::SingleThread) {
            run_direct_bary_oneshot_range(shards, surv_log_D, surv_slots, *bws, e_d, strip_cap, eff_nt, 0u, shard_bytes);
        } else {
            if (!r2b_pool_dispatch_chunks(
                    pool, num_stripes, [&](const ThreadContext&, size_t sb, size_t se) noexcept {
                        if (sb < se) {
                            run_direct_bary_oneshot_range(shards, surv_log_D, surv_slots, *bws, e_d,
                                                          strip_cap, eff_nt, sb * 64u, (se - sb) * 64u);
                        }
                    })) {
                return CodecStatus::InternalError;
            }
            if (const size_t tail = shard_bytes & size_t{63u}; tail > 0u) {
                run_direct_bary_oneshot_range(shards, surv_log_D, surv_slots, *bws, e_d, strip_cap,
                                              eff_nt, num_stripes * 64u, tail);
            }
        }
        if (mode == DecodeMode::RecoverAllErased && erased_par_cnt > 0u) {
            return encode_internal(shards, shards + K, erased_mask + K, shard_bytes, workspace, pool);
        }
        return CodecStatus::Ok;
    }

    CHEETAH_NOINLINE void run_direct_bary_planned_range(uint8_t* const* shards,
                                                        const uint32_t* d_erased,
                                                        const uint32_t* surv_shard_idx,
                                                        const std::vector<TowerTwiddle>* bary_tw_vecs,
                                                        uint32_t e_d,
                                                        size_t strip_cap,
                                                        bool eff_nt,
                                                        size_t range_off,
                                                        size_t range_len) const noexcept {
        uint8_t* dsts[kMaxBaryE] = {};
        for (uint32_t m = 0u; m < e_d; ++m) dsts[m] = shards[d_erased[m]];
        constexpr uint32_t kBatch = 8u;
        const uint8_t* b_srcs[kBatch];
        bool did_nt = false;
        for (size_t sub = 0; sub < range_len; sub += strip_cap) {
            const size_t slen = std::min(strip_cap, range_len - sub);
            for (uint32_t pos = 0u; pos < K; pos += kBatch) {
                const uint32_t cnt = std::min<uint32_t>(kBatch, K - pos);
                for (uint32_t bi = 0u; bi < cnt; ++bi) {
                    b_srcs[bi] = shards[surv_shard_idx[pos + bi]];
                }
                const bool first = (pos == 0u);
                const bool last = (pos + cnt == K);
                uint32_t g = 0u;
#if defined(CHEETAH_INSTANTIATE_AVX512_GFNI)
                for (; !(eff_nt && K <= kBatch) && g + 8u <= e_d; g += 8u) {
                    const TowerTwiddle* tw8_ptrs[8] = {
                        bary_tw_vecs[g].data() + pos,      bary_tw_vecs[g + 1u].data() + pos,
                        bary_tw_vecs[g + 2u].data() + pos, bary_tw_vecs[g + 3u].data() + pos,
                        bary_tw_vecs[g + 4u].data() + pos, bary_tw_vecs[g + 5u].data() + pos,
                        bary_tw_vecs[g + 6u].data() + pos, bary_tw_vecs[g + 7u].data() + pos
                    };
                    const size_t bulk = slen & ~size_t{63u};
                    if (bulk > 0u) [[likely]] {
                        bary_accum_8_gfni(dsts + g, b_srcs, tw8_ptrs, cnt,
                                          range_off + sub, bulk, first);
                    }
                    if (const size_t tail = slen & size_t{63u}; tail > 0u) [[unlikely]] {
                        dispatch_bary_batch_stripe_tail(
                            dsts + g, b_srcs, tw8_ptrs[0], tw8_ptrs[1], tw8_ptrs[2], tw8_ptrs[3],
                            4u, cnt, range_off + sub + bulk, tail, first);
                        dispatch_bary_batch_stripe_tail(
                            dsts + g + 4u, b_srcs, tw8_ptrs[4], tw8_ptrs[5], tw8_ptrs[6], tw8_ptrs[7],
                            4u, cnt, range_off + sub + bulk, tail, first);
                    }
                }
#endif
                for (; g < e_d; g += 4u) {
                    const uint32_t gn = std::min<uint32_t>(4u, e_d - g);
                    did_nt |= dispatch_bary_batch_stripe(
                        dsts + g, b_srcs,
                        bary_tw_vecs[g].data() + pos,
                        (gn > 1u) ? (bary_tw_vecs[g + 1u].data() + pos) : nullptr,
                        (gn > 2u) ? (bary_tw_vecs[g + 2u].data() + pos) : nullptr,
                        (gn > 3u) ? (bary_tw_vecs[g + 3u].data() + pos) : nullptr,
                        gn, cnt, range_off + sub, slen, first, last, eff_nt);
                }
            }
        }
        if (did_nt) sfence_x86();
    }

    [[nodiscard]] CHEETAH_NOINLINE bool dispatch_bary_planned_mt_r2b(
        uint8_t* const* shards,
        const uint32_t* d_erased,
        const uint32_t* surv_shard_idx,
        const std::vector<TowerTwiddle>* bary_tw_vecs,
        uint32_t e_d,
        size_t strip_cap,
        bool eff_nt,
        size_t num_stripes,
        PinnedThreadPool* pool) const noexcept {
        return r2b_pool_dispatch_chunks(
            pool, num_stripes, [&](const ThreadContext&, size_t sb, size_t se) noexcept {
                if (sb < se) {
                    run_direct_bary_planned_range(shards, d_erased, surv_shard_idx, bary_tw_vecs,
                                                  e_d, strip_cap, eff_nt, sb * 64u, (se - sb) * 64u);
                }
            });
    }

    CHEETAH_NOINLINE CodecStatus exec_direct_bary_planned(uint8_t* const* shards,
                                                          const uint8_t* erased_mask,
                                                          const uint32_t* d_erased,
                                                          const uint32_t* surv_shard_idx,
                                                          const std::vector<TowerTwiddle>* bary_tw_vecs,
                                                          uint32_t e_d,
                                                          uint32_t erased_par_cnt,
                                                          size_t shard_bytes,
                                                          CodecWorkspace& workspace,
                                                          PinnedThreadPool* pool,
                                                          DecodeMode mode) const {
        const size_t num_stripes = shard_bytes / 64u;
        const bool eff_nt = (mode == DecodeMode::RecoverAllErased && erased_par_cnt > 0u)
                                ? false
                                : effective_nt_for(shard_bytes, pool);
        const size_t strip_cap = std::min<size_t>(
            r2b16_phys_bytes64(shard_bytes),
            (e_d == 1u) ? size_t{8192u} : ((e_d <= 4u) ? size_t{4096u} : size_t{2048u}));
        if (!pool || pool->num_threads() <= 1u || num_stripes <= 1u ||
            strategy == ParallelStrategy::SingleThread) {
            run_direct_bary_planned_range(shards, d_erased, surv_shard_idx, bary_tw_vecs,
                                          e_d, strip_cap, eff_nt, 0u, shard_bytes);
        } else {
            if (!dispatch_bary_planned_mt_r2b(shards, d_erased, surv_shard_idx, bary_tw_vecs,
                                              e_d, strip_cap, eff_nt, num_stripes, pool)) {
                return CodecStatus::InternalError;
            }
            if (const size_t tail = shard_bytes & size_t{63u}; tail > 0u) {
                run_direct_bary_planned_range(shards, d_erased, surv_shard_idx, bary_tw_vecs,
                                              e_d, strip_cap, eff_nt, num_stripes * 64u, tail);
            }
        }
        if (mode == DecodeMode::RecoverAllErased && erased_par_cnt > 0u) {
            return encode_internal(shards, shards + K, erased_mask + K, shard_bytes, workspace, pool);
        }
        return CodecStatus::Ok;
    }

    // ========================================================================
    // Shared Core Decode Executors (Used by BOTH decode() & decode_with_plan())
    // ========================================================================

    // Pure-XOR 1-erasure recovery over ALL N - 1 surviving shards (exact whenever has_zero_punctured()).
    CodecStatus exec_raid5_decode(uint8_t* const* shards,
                                  uint32_t target,
                                  size_t shard_bytes,
                                  PinnedThreadPool* pool) const {
        const uint32_t n_surv = N - 1u;
        const size_t num_stripes = shard_bytes / 64u;
        const size_t cb = chunk_bytes;
        const bool eff_nt = effective_nt_for(shard_bytes, pool) &&
                            r2b16_is_aligned64(shards[target]);
        auto run_range = [&](size_t off, size_t len) noexcept {
            const uint8_t* batch[32];
            for (size_t sub = 0; sub < len; sub += cb) {
                const size_t slen = std::min(cb, len - sub);
                uint32_t bcnt = 0;
                uint32_t emitted = 0;
                for (uint32_t i = 0; i < N; ++i) {
                    if (i == target) continue;
                    batch[bcnt++] = shards[i];
                    if (bcnt == 32u || (emitted + bcnt) == n_surv) {
                        const bool first = (emitted == 0u);
                        const bool last = ((emitted + bcnt) == n_surv);
                        r2b16_raid5_xor_batch(shards[target], batch, bcnt, off + sub, slen,
                                              first, last && eff_nt);
                        emitted += bcnt;
                        bcnt = 0;
                    }
                }
            }
            if (eff_nt) sfence_x86();
        };
        if (!pool || pool->num_threads() <= 1u || num_stripes <= 1u ||
            strategy == ParallelStrategy::SingleThread) {
            r2b_invoke_1t_range(run_range, 0u, shard_bytes);
        } else {
            if (!r2b_pool_dispatch_chunks(
                    pool, num_stripes, [&](const ThreadContext&, size_t sb, size_t se) noexcept {
                        if (sb < se) run_range(sb * 64u, (se - sb) * 64u);
                    })) {
                return CodecStatus::InternalError;
            }
            if (const size_t tail = shard_bytes & size_t{63u}; tail > 0u) {
                r2b_invoke_1t_range(run_range, num_stripes * 64u, tail);
            }
        }
        return CodecStatus::Ok;
    }

    // Exact Single-Block Coset Parity Recovery (HighRate, !has_spillover, M == T, 0 erased parities).
    bool find_single_erased_data_block(const uint8_t* erased_mask,
                                       uint32_t erased_par_cnt,
                                       uint32_t& out_blk,
                                       uint32_t& out_lim) const noexcept {
        if (profile != LCHProfile::HighRate || has_spillover || M != block || M < 2u ||
            erased_par_cnt != 0u) {
            return false;
        }
        const uint32_t T = block;
        uint32_t found_blk = 0u;
        uint32_t lim = 0u;
        for (uint32_t off = 0u, block_idx = 1u; off < K; off += T, ++block_idx) {
            const uint32_t take = std::min<uint32_t>(T, K - off);
            uint32_t last_local = 0u;
            const uint32_t cnt = count_nonzero_u8_avx2(erased_mask + off, take, &last_local);
            if (cnt != 0u) {
                if (found_blk != 0u) return false;
                found_blk = block_idx;
                lim = last_local + 1u;
            }
        }
        if (found_blk == 0u || lim == 0u) return false;
        out_blk = found_blk;
        out_lim = lim;
        return true;
    }

    [[nodiscard]] CHEETAH_NOINLINE bool run_high_single_block_tile(uint8_t* const* shards,
                                                     const uint8_t* erased_mask,
                                                     uint32_t erased_blk,
                                                     uint32_t erased_out_lim,
                                                     bool eff_nt,
                                                     uint8_t ptr_mode,
                                                     uint8_t* slab,
                                                     size_t off,
                                                     size_t len,
                                                     uint32_t lt,
                                                     uint32_t ts,
                                                     SpinBarrier* bar,
                                                     const ShardTailLayout* tail_tl) const noexcept {
        const uint32_t T = block;
        const uint32_t num_blocks = n_par / T;
        const uint32_t erased_pos = (erased_blk - 1u) * T;
        const uint32_t erased_take = std::min(T, K - erased_pos);
        const uint32_t erased_shift = erased_blk * T;
        {
                const bool zero_copy_planar = (tail_tl == nullptr) && use_planar && !has_gl8_conj;
                uint8_t* acc = slab;
                uint8_t* tmp = slab + static_cast<size_t>(T) * len;

                // Block 0 (all T parity shards P_0) -> acc via IFFT_0.
                if (zero_copy_planar) {
                    if (!ifft_slab_from_ptrs(acc, shards + K, nullptr, T, off, T, 0u, len, T, lt, ts,
                                        bar, ptr_mode)) return false;
                } else {
                    for (uint32_t i = lt; i < T; i += ts) {
                        load_shard_slice(acc + static_cast<size_t>(i) * len, shards[K + i], off,
                                         len, tail_tl);
                    }
                    if (ts > 1u && !barrier_sync_r2b(bar)) return false;
                    if (!ifft_slab(acc, T, 0u, len, T, lt, ts, bar)) return false;
                }

                // Accumulate all surviving data blocks blk != erased_blk into acc.
                for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                    if (blk == erased_blk) continue;
                    const uint32_t pos = (blk - 1u) * T;
                    if (pos >= K) break;
                    const uint32_t take = std::min(T, K - pos);
                    const uint32_t shift = blk * T;
                    if (zero_copy_planar) {
                        if (!ifft_slab_from_ptrs_xor_acc(acc, tmp, shards + pos, nullptr, take, off, T,
                                                    shift, len, take, lt, ts, bar, ptr_mode)) return false;
                    } else {
                        for (uint32_t i = lt; i < take; i += ts) {
                            load_shard_slice(tmp + static_cast<size_t>(i) * len, shards[pos + i],
                                             off, len, tail_tl);
                        }
                        if (ts > 1u && !barrier_sync_r2b(bar)) return false;
                        if (!ifft_slab(tmp, T, shift, len, take, lt, ts, bar)) return false;
                        for (uint32_t i = lt; i < T; i += ts) {
                            xor_mem_avx2(acc + static_cast<size_t>(i) * len,
                                         tmp + static_cast<size_t>(i) * len, len);
                        }
                        if (ts > 1u && !barrier_sync_r2b(bar)) return false;
                    }
                }

                // Output-pruned forward FFT on erased_blk directly into erased data shards.
                const uint8_t* wmask = erased_mask + erased_pos;
                if (zero_copy_planar) {
                    if (!fft_slab_to_ptrs(acc, shards + erased_pos, wmask, erased_take, off, T,
                                     erased_shift, len, erased_out_lim, eff_nt, lt, ts, bar,
                                     ptr_mode == 1u)) return false;
                } else {
                    if (!fft_slab(acc, T, erased_shift, len, erased_out_lim, lt, ts, bar)) return false;
                    for (uint32_t i = lt; i < erased_out_lim; i += ts) {
                        if (wmask[i] != 0u) {
                            store_shard_slice(shards[erased_pos + i],
                                              acc + static_cast<size_t>(i) * len, off, len, eff_nt, tail_tl);
                        }
                    }
                    if (ts > 1u && !barrier_sync_r2b(bar)) return false;
                }
        }
        return true;
    }

    CHEETAH_NOINLINE CodecStatus exec_high_single_block(uint8_t* const* shards,
                                                        const uint8_t* erased_mask,
                                                        uint32_t erased_blk,
                                                        uint32_t erased_out_lim,
                                                        size_t shard_bytes,
                                                        CodecWorkspace& workspace,
                                                        PinnedThreadPool* pool) const {
        const bool eff_nt = effective_nt_for(shard_bytes, pool);
        const uint8_t ptr_mode = ptr_load_mode_for(shard_bytes, pool);
        return dispatch_tiles(
            shard_bytes, workspace, pool,
            [&](uint8_t* slab, size_t off, size_t len, uint32_t lt, uint32_t ts,
                SpinBarrier* bar, const ShardTailLayout* tail_tl) noexcept -> bool {
                if (!run_high_single_block_tile(shards, erased_mask, erased_blk, erased_out_lim,
                                           eff_nt, ptr_mode, slab, off, len, lt, ts, bar, tail_tl)) return false;
                return true;
            },
            eff_nt);
    }

    // Stage-3 #1: LowRate Clean-Block Fastpath (0 FWHT, 0 scaling, 0 Cauchy/MiniLCH!).
    // If any full bulk parity block blk >= 1 has 0 erasures, recover coeffs = IFFT_blk(P_blk),
    // then evaluate Block 0 (data + spillover parities) and any dirty bulk parity blocks directly!
    uint32_t find_clean_low_parity_block(const uint8_t* erased_mask) const noexcept {
        if (profile != LCHProfile::LowRate) return 0u;
        const uint32_t P = block;
        const uint32_t num_blocks = n_par / P;
        const uint32_t mapped_bulk = has_spillover ? bulk_r : M;
        for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
            const uint32_t pb = (blk - 1u) * P;
            if (pb + P > mapped_bulk) break;
            if (count_nonzero_u8_avx2(erased_mask + K + pb, P, nullptr) == 0u) {
                return blk;
            }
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
        const uint32_t P = block;
        const uint32_t num_blocks = n_par / P;
        const uint32_t mapped_bulk = has_spillover ? bulk_r : M;
        const bool rec_all = (mode == DecodeMode::RecoverAllErased);

        uint32_t b0_lim = 0u;
        for (uint32_t i = 0u; i < K; ++i) {
            if (erased_mask[i] != 0u) b0_lim = i + 1u;
        }
        if (rec_all && has_spillover) {
            for (uint32_t j = 0u; j < spill; ++j) {
                if (erased_mask[K + bulk_r + j] != 0u) b0_lim = K + j + 1u;
            }
        }
        uint32_t last_dirty_blk = 0u;
        if (rec_all) {
            for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                if (blk == clean_blk) continue;
                const uint32_t pb = (blk - 1u) * P;
                if (pb >= mapped_bulk) break;
                const uint32_t take = std::min(P, mapped_bulk - pb);
                for (uint32_t i = 0u; i < take; ++i) {
                    if (erased_mask[K + pb + i] != 0u) {
                        last_dirty_blk = blk;
                        break;
                    }
                }
            }
        }

        const bool eff_nt = effective_nt_for(shard_bytes, pool);
        const uint8_t ptr_mode = ptr_load_mode_for(shard_bytes, pool);
        return dispatch_tiles(
            shard_bytes, workspace, pool,
            [&](uint8_t* slab, size_t off, size_t len, uint32_t lt, uint32_t ts,
                SpinBarrier* bar, const ShardTailLayout* tail_tl) noexcept -> bool {
                if (!run_low_clean_block_tile(shards, erased_mask, clean_blk, b0_lim, last_dirty_blk,
                                         rec_all, eff_nt, ptr_mode, slab, off, len, lt, ts, bar, tail_tl)) return false;
                return true;
            },
            eff_nt);
    }

    [[nodiscard]] CHEETAH_NOINLINE bool run_low_clean_block_tile(uint8_t* const* shards,
                                                   const uint8_t* erased_mask,
                                                   uint32_t clean_blk,
                                                   uint32_t b0_lim,
                                                   uint32_t last_dirty_blk,
                                                   bool rec_all,
                                                   bool eff_nt,
                                                   uint8_t ptr_mode,
                                                   uint8_t* slab,
                                                   size_t off,
                                                   size_t len,
                                                   uint32_t lt,
                                                   uint32_t ts,
                                                   SpinBarrier* bar,
                                                   const ShardTailLayout* tail_tl) const noexcept {
        const uint32_t P = block;
        const uint32_t mapped_bulk = has_spillover ? bulk_r : M;
        const uint32_t clean_pb = (clean_blk - 1u) * P;
        {
                const bool zero_copy_planar = (tail_tl == nullptr) && use_planar && !has_gl8_conj;
                uint8_t* coeffs = slab;
                uint8_t* ev = slab + static_cast<size_t>(P) * len;

                // 1. Recover polynomial coefficients from the clean parity block.
                if (zero_copy_planar) {
                    if (!ifft_slab_from_ptrs(coeffs, shards + K + clean_pb, nullptr, P, off, P,
                                        clean_blk * P, len, P, lt, ts, bar, ptr_mode)) return false;
                } else {
                    for (uint32_t i = lt; i < P; i += ts) {
                        load_shard_slice(coeffs + static_cast<size_t>(i) * len,
                                         shards[K + clean_pb + i], off, len, tail_tl);
                    }
                    if (ts > 1u && !barrier_sync_r2b(bar)) return false;
                    if (!ifft_slab(coeffs, P, clean_blk * P, len, P, lt, ts, bar)) return false;
                }

                // 2. Evaluate Block 0 (erased data + optional erased spillover parities).
                if (b0_lim > 0u) {
                    uint8_t* b0_buf = (last_dirty_blk == 0u) ? coeffs : ev;
                    if (last_dirty_blk == 0u) {
                        if (!fft_slab(coeffs, P, 0u, len, b0_lim, lt, ts, bar)) return false;
                    } else {
                        if (!fft_slab_from_src(ev, coeffs, P, 0u, len, b0_lim, lt, ts, bar)) return false;
                    }
                    for (uint32_t i = lt; i < std::min(K, b0_lim); i += ts) {
                        if (erased_mask[i] != 0u) {
                            store_shard_slice(shards[i], b0_buf + static_cast<size_t>(i) * len, off,
                                              len, eff_nt, tail_tl);
                        }
                    }
                    if (rec_all && has_spillover && b0_lim > K) {
                        const uint32_t s_end = std::min(spill, b0_lim - K);
                        for (uint32_t j = lt; j < s_end; j += ts) {
                            const uint32_t slot = K + bulk_r + j;
                            if (erased_mask[slot] != 0u) {
                                store_shard_slice(shards[slot],
                                                  b0_buf + static_cast<size_t>(K + j) * len, off,
                                                  len, eff_nt, tail_tl);
                            }
                        }
                    }
                    if (ts > 1u && !barrier_sync_r2b(bar)) return false;
                }

                // 3. Evaluate any dirty bulk parity blocks directly from coeffs (0 re-encode!).
                for (uint32_t blk = 1u; blk <= last_dirty_blk; ++blk) {
                    if (blk == clean_blk) continue;
                    const uint32_t pb = (blk - 1u) * P;
                    if (pb >= mapped_bulk) break;
                    const uint32_t take = std::min(P, mapped_bulk - pb);
                    uint32_t out_lim = 0u;
                    for (uint32_t i = 0u; i < take; ++i) {
                        if (erased_mask[K + pb + i] != 0u) out_lim = i + 1u;
                    }
                    if (out_lim == 0u) continue;
                    const uint8_t* wmask = erased_mask + K + pb;
                    if (blk == last_dirty_blk) {
                        if (zero_copy_planar) {
                            if (!fft_slab_to_ptrs(coeffs, shards + K + pb, wmask, take, off, P, blk * P,
                                             len, out_lim, eff_nt, lt, ts, bar,
                                             eff_nt && (ptr_mode == 1u))) return false;
                        } else {
                            if (!fft_slab(coeffs, P, blk * P, len, out_lim, lt, ts, bar)) return false;
                            for (uint32_t i = lt; i < out_lim; i += ts) {
                                if (wmask[i] != 0u) {
                                    store_shard_slice(shards[K + pb + i],
                                                      coeffs + static_cast<size_t>(i) * len, off,
                                                      len, eff_nt, tail_tl);
                                }
                            }
                            if (ts > 1u && !barrier_sync_r2b(bar)) return false;
                        }
                    } else {
                        if (!fft_slab_from_src(ev, coeffs, P, blk * P, len, out_lim, lt, ts, bar)) return false;
                        for (uint32_t i = lt; i < out_lim; i += ts) {
                            if (wmask[i] != 0u) {
                                store_shard_slice(shards[K + pb + i],
                                                  ev + static_cast<size_t>(i) * len, off, len,
                                                  eff_nt, tail_tl);
                            }
                        }
                        if (ts > 1u && !barrier_sync_r2b(bar)) return false;
                    }
                }
        }
        return true;
    }

    // Unified ALGO-02 + ALGO-03 HighRate Alg 5 (supports Zero-Spillover & Spillover,
    // Cropped Bulk IFFT with Carbon #1887 P0 shift fix, Reduced Quotient Locator,
    // !acc_init Zero-Skip (#2C), single_bulk_no_tmp half-slab (#2B), and Sparse tw^1 subcoset FFT!).
    struct R2bHighAlg5Setup {
        const uint8_t* erased_parent;
        const TowerTwiddle* blk0_lam_tw;
        const HighBlockMeta* blocks;
        const ErasedItem* erased_items;
        const ErasedItem* blk0_items;
        const ErasedItem* blk0_outside;
        uint32_t q;
        uint32_t q_dim;
        uint32_t v;
        uint32_t q_active_lim;
        uint32_t last_erased_blk;
        uint32_t blk0_inside_cnt;
        uint32_t blk0_inside_out_lim;
        uint32_t blk0_outside_cnt;
        uint32_t blk0_outside_out_lim;
        uint32_t out_par_idx[4];
        uint32_t ep_out_bary;
        bool can_crop_bulk;
    };

    struct R2bLowAlg4Setup {
        const uint8_t* erased_parent;
        const TowerTwiddle* surv_lam_tw;
        const ErasedItem* erased_data_items;
        const ErasedItem* erased_b0_extra_items;
        const LowParBlockMeta* pblks;
        const ErasedItem* erased_par_items;
        uint32_t n_erased_data;
        uint32_t n_erased_b0_extra;
        uint32_t last_dirty_par_blk;
        uint32_t blk0_in_lim;
        uint32_t blk0_data_out_lim;
    };

    struct R2bHighAlg5TileCtx {
        uint8_t* const* shards;
        const R2bHighAlg5Setup* s;
        uint32_t eff_in_cnt;
        uint32_t eff_in_out_lim;
        uint32_t eff_out_cnt;
        uint32_t eff_out_out_lim;
        bool half_slab;
        bool eff_nt;
        bool use_defer_crop_st;
        uint8_t ptr_mode;
    };

    [[nodiscard]] CHEETAH_NOINLINE bool run_high_alg5_tile_body(const R2bHighAlg5TileCtx& tc,
                                                  uint8_t* slab,
                                                  size_t off,
                                                  size_t len,
                                                  uint32_t lt,
                                                  uint32_t ts,
                                                  SpinBarrier* bar,
                                                  size_t custom_sub_bytes,
                                                  const ShardTailLayout* tail_tl = nullptr) const noexcept {
        const uint32_t T = block;
        const uint32_t num_blocks = n_par / T;
        uint8_t* const* shards = tc.shards;
        const uint8_t* erased_parent = tc.s->erased_parent;
        const TowerTwiddle* blk0_lam_tw = tc.s->blk0_lam_tw;
        const uint32_t q = tc.s->q;
        const uint32_t q_dim = tc.s->q_dim;
        const uint32_t v = tc.s->v;
        const bool can_crop_bulk = tc.s->can_crop_bulk;
        const uint32_t q_active_lim = tc.s->q_active_lim;
        const HighBlockMeta* blocks = tc.s->blocks;
        const ErasedItem* erased_items = tc.s->erased_items;
        const uint32_t last_erased_blk = tc.s->last_erased_blk;
        const ErasedItem* blk0_inside = tc.s->blk0_items;
        const ErasedItem* blk0_outside = tc.s->blk0_outside;
        const uint32_t eff_in_cnt = tc.eff_in_cnt;
        const uint32_t eff_in_out_lim = tc.eff_in_out_lim;
        const uint32_t eff_out_cnt = tc.eff_out_cnt;
        const uint32_t eff_out_out_lim = tc.eff_out_out_lim;
        const bool half_slab = tc.half_slab;
        const bool eff_nt = tc.eff_nt;
        const bool use_defer_crop_st = tc.use_defer_crop_st;
        const uint8_t ptr_mode = tc.ptr_mode;
        {
                const bool zero_copy_planar = (tail_tl == nullptr) && use_planar && !has_gl8_conj;
                const bool eff_crop_bulk = can_crop_bulk && (tail_tl == nullptr);
                uint8_t* h_later = slab;
                uint8_t* tmp =
                    (custom_sub_bytes > 0u)
                        ? (slab + static_cast<size_t>(q) * len)
                        : (half_slab ? nullptr : (slab + static_cast<size_t>(T) * len));
                uint8_t* sub_tmp =
                    (custom_sub_bytes > 0u)
                        ? tmp
                        : ((half_slab && q < T) ? (h_later + static_cast<size_t>(q) * len) : tmp);
                const size_t crop_scratch_bytes =
                    (custom_sub_bytes > 0u)
                        ? custom_sub_bytes
                        : (half_slab ? (static_cast<size_t>(T - q) * len)
                                     : (static_cast<size_t>(T) * len));

                // Step 1: Accumulate bulk blocks (cropped I(T, q) with shift (blk*T)^v when ALGO-02!).
                bool acc_init = false;
                for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                    const auto& bm = blocks[blk];
                    if (bm.surv_in_lim == 0u) continue;
                    if (eff_crop_bulk) {
                        const uint8_t* const* blk_ptrs = shards + (bm.off - T);
                        const uint8_t* skip_m = erased_parent + bm.off;
                        if (use_defer_crop_st && (ts <= 1u || !bar) &&
                            crop_scratch_bytes >= static_cast<size_t>(2u) * static_cast<size_t>(q) * size_t{64u}) {
                            ifft_cropped_deferred_st(h_later, sub_tmp, crop_scratch_bytes,
                                                     R2bPtrSlice{blk_ptrs, nullptr, 0u}, skip_m,
                                                     bm.surv_in_lim, off, q_dim, bm.off ^ v, len,
                                                     bm.surv_in_lim, acc_init);
                        } else {
                            if (!ifft_cropped_slab_from_ptrs(h_later, tmp,
                                                        R2bPtrSlice{blk_ptrs, nullptr, 0u}, skip_m,
                                                        bm.surv_in_lim, off, q_dim, bm.off ^ v, len,
                                                        bm.surv_in_lim, acc_init, lt, ts, bar)) return false;
                            acc_init = true;
                        }
                    } else if (zero_copy_planar) {
                        const uint8_t* const* blk_ptrs = shards + (bm.off - T);
                        const uint8_t* skip_m = erased_parent + bm.off;
                        if (!acc_init) {
                            if (!ifft_slab_from_ptrs(h_later, blk_ptrs, skip_m, bm.surv_in_lim, off,
                                                T, bm.off, len, bm.surv_in_lim, lt, ts, bar,
                                                ptr_mode)) return false;
                            acc_init = true;
                        } else {
                            if (!ifft_slab_from_ptrs_xor_acc(h_later, tmp, blk_ptrs, skip_m,
                                                        bm.surv_in_lim, off, T, bm.off, len,
                                                        bm.surv_in_lim, lt, ts, bar, ptr_mode)) return false;
                        }
                    } else {
                        uint8_t* dst_blk = acc_init ? tmp : h_later;
                        for (uint32_t i = lt; i < bm.surv_in_lim; i += ts) {
                            const uint32_t coord = bm.off + i;
                            if (erased_parent[coord] == 0u) {
                                load_shard_slice(dst_blk + static_cast<size_t>(i) * len,
                                                 shards[coord - T], off, len, tail_tl);
                            } else {
                                std::memset(dst_blk + static_cast<size_t>(i) * len, 0, len);
                            }
                        }
                        if (ts > 1u && !barrier_sync_r2b(bar)) return false;
                        if (!ifft_slab(dst_blk, T, bm.off, len, bm.surv_in_lim, lt, ts, bar)) return false;
                        if (acc_init) {
                            for (uint32_t i = lt; i < T; i += ts) {
                                xor_mem_avx2(h_later + static_cast<size_t>(i) * len,
                                             tmp + static_cast<size_t>(i) * len, len);
                            }
                            if (ts > 1u && !barrier_sync_r2b(bar)) return false;
                        } else {
                            acc_init = true;
                        }
                    }
                }

                // Step 2: Evaluate H_0 on Block-0 subcoset [v, v+q) (or full [0, T)), pre-seed targets,
                // and form z_eval[0..q-1] = (H_0(omega_{v+j}) ^ f_0(omega_{v+j})) * Lambda(omega_{v+j}).
                if (acc_init) {
                    if (eff_crop_bulk) {
                        const uint32_t b0_rel_lim =
                            (eff_in_out_lim > v) ? (eff_in_out_lim - v) : 0u;
                        const uint32_t h_fft_lim_q = std::max(q_active_lim, b0_rel_lim);
                        // Carbon #1887 P0 fix: cropped IFFT used shift (blk*T)^v -> final FFT_q uses shift 0!
                        if (!fft_slab(h_later, q, 0u, len, h_fft_lim_q, lt, ts, bar)) return false;
                        if (eff_in_cnt > 0u) {
                            for (uint32_t idx = lt; idx < eff_in_cnt; idx += ts) {
                                const uint32_t rel = blk0_inside[idx].index - v;
                                const uint32_t slot = blk0_inside[idx].slot;
                                copy_mem_avx2(shards[slot] + off,
                                              h_later + static_cast<size_t>(rel) * len, len);
                            }
                            if (ts > 1u && !barrier_sync_r2b(bar)) return false;
                        }
                        for (uint32_t j = lt; j < q_active_lim; j += ts) {
                            const uint32_t coord = v + j;
                            uint8_t* row = h_later + static_cast<size_t>(j) * len;
                            if (erased_parent[coord] == 0u) {
                                tower_xor_scale_inplace_gfni(row, shards[K + coord] + off,
                                                             blk0_lam_tw[j], len);
                            } else {
                                std::memset(row, 0, len);
                            }
                        }
                        if (ts > 1u && !barrier_sync_r2b(bar)) return false;
                    } else {
                        const uint32_t h_fft_lim = std::max(
                            v + q_active_lim, std::max(eff_in_out_lim, eff_out_out_lim));
                        if (!fft_slab(h_later, T, 0u, len, h_fft_lim, lt, ts, bar)) return false;
                        if (eff_in_cnt > 0u) {
                            for (uint32_t idx = lt; idx < eff_in_cnt; idx += ts) {
                                const uint32_t coord = blk0_inside[idx].index;
                                const uint32_t slot = blk0_inside[idx].slot;
                                uint8_t* src_row = h_later + static_cast<size_t>(coord) * len;
                                if (zero_copy_planar) {
                                    copy_mem_avx2(shards[slot] + off, src_row, len);
                                } else {
                                    store_shard_slice(shards[slot], src_row, off, len, false, tail_tl);
                                }
                            }
                        }
                        if (eff_out_cnt > 0u) {
                            for (uint32_t idx = lt; idx < eff_out_cnt; idx += ts) {
                                const uint32_t coord = blk0_outside[idx].index;
                                const uint32_t slot = blk0_outside[idx].slot;
                                uint8_t* src_row = h_later + static_cast<size_t>(coord) * len;
                                if (zero_copy_planar) {
                                    copy_mem_avx2(shards[slot] + off, src_row, len);
                                } else if (has_gl8_conj) {
                                    alignas(64) uint8_t row_copy[64];
                                    for (size_t c = 0u; c < len; c += 64u) {
                                        copy_mem_avx2(row_copy, src_row + c, 64u);
                                        store_shard_slice(shards[slot], row_copy, off + c, 64u,
                                                          false, tail_tl);
                                    }
                                } else {
                                    store_shard_slice(shards[slot], src_row, off, len, false, tail_tl);
                                }
                            }
                        }
                        if ((eff_in_cnt > 0u || eff_out_cnt > 0u) && ts > 1u) {
                            if (!barrier_sync_r2b(bar)) return false;
                        }
                        // v is q-aligned -> [0, q) and [v, v+q) are identical (v==0) or disjoint (v>=q)!
                        for (uint32_t j = lt; j < q_active_lim; j += ts) {
                            const uint32_t coord = v + j;
                            uint8_t* dst_row = h_later + static_cast<size_t>(j) * len;
                            const uint8_t* src_row = h_later + static_cast<size_t>(coord) * len;
                            if (erased_parent[coord] == 0u) {
                                if (coord < M) {
                                    if (zero_copy_planar) {
                                        if (v > 0u) copy_mem_avx2(dst_row, src_row, len);
                                        tower_xor_scale_inplace_gfni(dst_row, shards[K + coord] + off,
                                                                     blk0_lam_tw[j], len);
                                    } else {
                                        alignas(64) uint8_t stack_p_tmp[64];
                                        uint8_t* p_tmp = (tmp != nullptr)
                                                             ? (tmp + static_cast<size_t>(j) * len)
                                                             : stack_p_tmp;
                                        load_shard_slice(p_tmp, shards[K + coord], off, len, tail_tl);
                                        if (v > 0u) copy_mem_avx2(dst_row, src_row, len);
                                        xor_mem_avx2(dst_row, p_tmp, len);
                                        tower_scale_mem_gfni(dst_row, dst_row, blk0_lam_tw[j], len);
                                    }
                                } else if (has_spillover && (coord - M) < spill) {
                                    const uint32_t sp_slot = bulk_k + (coord - M);
                                    if (zero_copy_planar) {
                                        if (v > 0u) copy_mem_avx2(dst_row, src_row, len);
                                        tower_xor_scale_inplace_gfni(dst_row, shards[sp_slot] + off,
                                                                     blk0_lam_tw[j], len);
                                    } else {
                                        alignas(64) uint8_t stack_p_tmp[64];
                                        uint8_t* p_tmp = (tmp != nullptr)
                                                             ? (tmp + static_cast<size_t>(j) * len)
                                                             : stack_p_tmp;
                                        load_shard_slice(p_tmp, shards[sp_slot], off, len, tail_tl);
                                        if (v > 0u) copy_mem_avx2(dst_row, src_row, len);
                                        xor_mem_avx2(dst_row, p_tmp, len);
                                        tower_scale_mem_gfni(dst_row, dst_row, blk0_lam_tw[j], len);
                                    }
                                } else {
                                    tower_scale_mem_gfni(dst_row, src_row, blk0_lam_tw[j], len);
                                }
                            } else {
                                std::memset(dst_row, 0, len);
                            }
                        }
                        if (ts > 1u && !barrier_sync_r2b(bar)) return false;
                    }
                } else {
                    for (uint32_t j = lt; j < q_active_lim; j += ts) {
                        const uint32_t coord = v + j;
                        uint8_t* row = h_later + static_cast<size_t>(j) * len;
                        if (erased_parent[coord] == 0u) {
                            if (coord < M) {
                                load_and_scale_shard_slice(row, shards[K + coord], off, len,
                                                           blk0_lam_tw[j], tail_tl);
                            } else if (has_spillover && (coord - M) < spill) {
                                load_and_scale_shard_slice(row, shards[bulk_k + (coord - M)], off,
                                                           len, blk0_lam_tw[j], tail_tl);
                            } else {
                                std::memset(row, 0, len);
                            }
                        } else {
                            std::memset(row, 0, len);
                        }
                    }
                    if (ts > 1u && !barrier_sync_r2b(bar)) return false;
                }

                // Step 3: Reduced-degree polynomial recovery z_coeffs[0..q-1] = IFFT(q, shift=v).
                if (q_active_lim > 0u) {
                    if (!ifft_slab(h_later, q, v, len, q_active_lim, lt, ts, bar)) return false;
                } else {
                    for (uint32_t j = lt; j < q; j += ts) {
                        std::memset(h_later + static_cast<size_t>(j) * len, 0, len);
                    }
                    if (ts > 1u && !barrier_sync_r2b(bar)) return false;
                }

                // Step 4a: Evaluate Z_0 (deg < q) ONLY on dirty bulk subcosets (Carbon #1887 Bonus!).
                const bool have_b0_eval = (eff_in_cnt > 0u || eff_out_cnt > 0u);
                for (uint32_t blk = 1u; blk <= last_erased_blk; ++blk) {
                    const auto& bm = blocks[blk];
                    if (bm.erased_out_lim == 0u) continue;
                    const ErasedItem* items = erased_items + bm.item_begin;
                    if (q == 1u) {
                        for (uint32_t idx = lt; idx < bm.item_count; idx += ts) {
                            scale_and_store_shard_slice_ro(shards[items[idx].slot], h_later, off,
                                                           len, items[idx].tw, eff_nt, tail_tl);
                        }
                        if (ts > 1u && !barrier_sync_r2b(bar)) return false;
                        continue;
                    }
                    if (q == T) {
                        const bool can_clobber = !have_b0_eval && (blk == last_erased_blk);
                        if (use_sparse_block_fft(bm.item_count, T, ts, bar)) {
                            auto bulk_leaf = [&](uint32_t tb, uint8_t* row_ptr) noexcept {
                                scale_and_store_shard_slice(shards[items[tb].slot], row_ptr, off,
                                                            len, items[tb].tw, eff_nt, tail_tl);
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
                                if (!fft_slab(h_later, T, bm.off, len, bm.erased_out_lim, lt, ts, bar)) return false;
                            } else {
                                if (!fft_slab_from_src(tmp, h_later, T, bm.off, len, bm.erased_out_lim,
                                                  lt, ts, bar)) return false;
                            }
                            for (uint32_t idx = lt; idx < bm.item_count; idx += ts) {
                                scale_and_store_shard_slice(
                                    shards[items[idx].slot],
                                    eval_buf + static_cast<size_t>(items[idx].index) * len, off,
                                    len, items[idx].tw, eff_nt, tail_tl);
                            }
                            if (ts > 1u && !barrier_sync_r2b(bar)) return false;
                        }
                    } else {
                        // Reduced size-q subcoset evaluation (zero wasted work on T - q zero coeffs!).
                        uint32_t p = 0u;
                        while (p < bm.item_count) {
                            const uint32_t sub = items[p].index >> q_dim;
                            const uint32_t sub_base = sub << q_dim;
                            uint32_t pe = p + 1u;
                            while (pe < bm.item_count && (items[pe].index >> q_dim) == sub) ++pe;
                            const uint32_t sub_cnt = pe - p;
                            const uint32_t sub_shift = bm.off + sub_base;
                            const uint32_t sub_out_lim = (items[pe - 1u].index - sub_base) + 1u;
                            const bool can_clobber =
                                !have_b0_eval && (blk == last_erased_blk) && (pe == bm.item_count);
                            if (use_sparse_block_fft(sub_cnt, q, ts, bar)) {
                                auto bulk_leaf = [&](uint32_t tb, uint8_t* row_ptr) noexcept {
                                    scale_and_store_shard_slice(shards[items[p + tb].slot], row_ptr,
                                                                off, len, items[p + tb].tw, eff_nt, tail_tl);
                                };
                                if (can_clobber) {
                                    fft_sparse_rec(h_later, q_dim, sub_shift, len, sub_base,
                                                   items + p, 0u, sub_cnt, bulk_leaf);
                                } else {
                                    fft_sparse_from_src_at(sub_tmp, h_later, q_dim, sub_shift, len,
                                                           sub_base, items + p, sub_cnt, bulk_leaf);
                                }
                            } else {
                                uint8_t* eval_buf = can_clobber ? h_later : sub_tmp;
                                if (can_clobber) {
                                    if (!fft_slab(h_later, q, sub_shift, len, sub_out_lim, lt, ts, bar)) return false;
                                } else {
                                    if (!fft_slab_from_src(sub_tmp, h_later, q, sub_shift, len,
                                                      sub_out_lim, lt, ts, bar)) return false;
                                }
                                for (uint32_t idx = p + lt; idx < pe; idx += ts) {
                                    scale_and_store_shard_slice(
                                        shards[items[idx].slot],
                                        eval_buf +
                                            static_cast<size_t>(items[idx].index - sub_base) * len,
                                        off, len, items[idx].tw, eff_nt, tail_tl);
                                }
                                if (ts > 1u && !barrier_sync_r2b(bar)) return false;
                            }
                            p = pe;
                        }
                    }
                }

                // Step 4b-1: Outside Block-0 targets (!can_crop_bulk, i not in [v, v+q)):
                // Evaluate Z_0(omega_i) / Lambda(omega_i) BEFORE formal_deriv clobbers h_later!
                if (eff_out_cnt > 0u) {
                    auto emit_out_row = [&](const ErasedItem& it,
                                            const uint8_t* ev_row) noexcept {
                        if (!acc_init) {
                            scale_and_store_shard_slice_ro(shards[it.slot], ev_row, off, len, it.tw,
                                                           eff_nt, tail_tl);
                        } else {
                            scale_xor_shard_slice_ro(shards[it.slot], ev_row, off, len, it.tw,
                                                     eff_nt, tail_tl);
                        }
                    };
                    if (q == 1u) {
                        for (uint32_t idx = lt; idx < eff_out_cnt; idx += ts) {
                            emit_out_row(blk0_outside[idx], h_later);
                        }
                        if (ts > 1u && !barrier_sync_r2b(bar)) return false;
                    } else {
                        uint32_t p = 0u;
                        while (p < eff_out_cnt) {
                            const uint32_t sub = blk0_outside[p].index >> q_dim;
                            const uint32_t sub_base = sub << q_dim;
                            uint32_t pe = p + 1u;
                            while (pe < eff_out_cnt && (blk0_outside[pe].index >> q_dim) == sub) {
                                ++pe;
                            }
                            const uint32_t sub_cnt = pe - p;
                            const uint32_t sub_out_lim =
                                (blk0_outside[pe - 1u].index - sub_base) + 1u;
                            const bool can_clobber = (eff_in_cnt == 0u) && (pe == eff_out_cnt);
                            if (use_sparse_block_fft(sub_cnt, q, ts, bar)) {
                                auto out_leaf = [&](uint32_t tb, uint8_t* row_ptr) noexcept {
                                    emit_out_row(blk0_outside[p + tb], row_ptr);
                                };
                                if (can_clobber) {
                                    fft_sparse_rec(h_later, q_dim, sub_base, len, sub_base,
                                                   blk0_outside + p, 0u, sub_cnt, out_leaf);
                                } else {
                                    fft_sparse_from_src_at(sub_tmp, h_later, q_dim, sub_base, len,
                                                           sub_base, blk0_outside + p, sub_cnt,
                                                           out_leaf);
                                }
                            } else {
                                uint8_t* eval_buf = can_clobber ? h_later : sub_tmp;
                                if (can_clobber) {
                                    if (!fft_slab(h_later, q, sub_base, len, sub_out_lim, lt, ts, bar)) return false;
                                } else {
                                    if (!fft_slab_from_src(sub_tmp, h_later, q, sub_base, len,
                                                      sub_out_lim, lt, ts, bar)) return false;
                                }
                                for (uint32_t idx = p + lt; idx < pe; idx += ts) {
                                    const uint32_t rel = blk0_outside[idx].index - sub_base;
                                    emit_out_row(blk0_outside[idx],
                                                 eval_buf + static_cast<size_t>(rel) * len);
                                }
                                if (ts > 1u && !barrier_sync_r2b(bar)) return false;
                            }
                            p = pe;
                        }
                    }
                }

                // Step 4b-2: Inside Block-0 targets (i in [v, v+q)): formal_deriv(q) + FFT(q, v).
                if (eff_in_cnt > 0u) {
                    if (!formal_deriv_parallel_r2b(h_later, q, len, all_unit_deriv, deriv_tw.data(), lt,
                                              ts, bar)) return false;
                    auto emit_b0_row = [&](uint32_t idx, const uint8_t* ev_row) noexcept {
                        const uint32_t slot = blk0_inside[idx].slot;
                        const TowerTwiddle& tw = blk0_inside[idx].tw;
                        if (!acc_init) {
                            scale_and_store_shard_slice_ro(shards[slot], ev_row, off, len, tw,
                                                           eff_nt, tail_tl);
                        } else {
                            scale_xor_shard_slice_ro(shards[slot], ev_row, off, len, tw, eff_nt, tail_tl);
                        }
                    };
                    if (q == 1u) {
                        for (uint32_t idx = lt; idx < eff_in_cnt; idx += ts) {
                            emit_b0_row(idx, h_later);
                        }
                        if (ts > 1u && !barrier_sync_r2b(bar)) return false;
                    } else if (use_sparse_block_fft(eff_in_cnt, q, ts, bar)) {
                        fft_sparse_rec(h_later, q_dim, v, len, v, blk0_inside, 0u, eff_in_cnt,
                                       emit_b0_row);
                    } else {
                        const uint32_t rel_out_lim =
                            (eff_in_out_lim > v) ? (eff_in_out_lim - v) : 0u;
                        if (!fft_slab(h_later, q, v, len, rel_out_lim, lt, ts, bar)) return false;
                        for (uint32_t idx = lt; idx < eff_in_cnt; idx += ts) {
                            emit_b0_row(
                                idx,
                                h_later + static_cast<size_t>(blk0_inside[idx].index - v) * len);
                        }
                        if (ts > 1u && !barrier_sync_r2b(bar)) return false;
                    }
                }
        }
        return true;
    }

    CHEETAH_NOINLINE int try_high_alg5_defer_crop_1t(const R2bHighAlg5TileCtx& tc,
                                                     size_t shard_bytes,
                                                     CodecWorkspace& workspace,
                                                     PinnedThreadPool* pool) const {
        if (!(tc.use_defer_crop_st && !tc.half_slab &&
              (!pool || pool->num_threads() <= 1u || strategy == ParallelStrategy::SingleThread))) {
            return -1;
        }
        const uint32_t q = tc.s->q;
        const size_t meta = metadata_scratch_bytes();
        const size_t min_sb = slab_bytes_for_tile(64u);
        if (workspace.capacity_bytes() < meta + min_sb) {
            return static_cast<int>(CodecStatus::WorkspaceTooSmall);
        }
        if (workspace.data() == nullptr ||
            (reinterpret_cast<uintptr_t>(workspace.data()) & size_t{63u}) != 0u) {
            return static_cast<int>(CodecStatus::UnalignedBuffer);
        }
        const size_t req = required_workspace_bytes(shard_bytes);
        const size_t effective_cap =
            (req >= meta + min_sb && req < workspace.capacity_bytes())
                ? req
                : workspace.capacity_bytes();
        uint8_t* slab_base = workspace.data() + meta;
        const size_t avail = effective_cap - meta;
        const size_t bulk_bytes = shard_bytes & ~size_t{63u};
        const size_t tail_bytes = shard_bytes & size_t{63u};
        const size_t max_tile = (avail / (static_cast<size_t>(2u) * static_cast<size_t>(q))) & ~size_t(63u);
        const size_t tile = (bulk_bytes > 0u)
                                ? std::min<size_t>(bulk_bytes, std::max<size_t>(size_t{64u}, max_tile))
                                : size_t{64u};
        if (tile < size_t{64u} ||
            static_cast<size_t>(2u) * static_cast<size_t>(q) * tile > avail) {
            return -1;
        }
        if (bulk_bytes > 0u) {
            const size_t num_tiles = ceil_div_sz(bulk_bytes, tile);
            for (size_t t = 0u; t < num_tiles; ++t) {
                const size_t off = t * tile;
                const size_t len = std::min(tile, bulk_bytes - off);
                const size_t sub_bytes = avail - static_cast<size_t>(q) * len;
                if (!run_high_alg5_tile_body(tc, slab_base, off, len, 0u, 1u, nullptr, sub_bytes, nullptr)) {
                    if (tc.eff_nt) sfence_x86();
                    return static_cast<int>(CodecStatus::InternalError);
                }
            }
            if (tc.eff_nt) sfence_x86();
        }
        if (tail_bytes > 0u) [[unlikely]] {
            const ShardTailLayout tl = make_shard_tail_layout(tail_bytes, uint8_t{2u}, uint8_t{64u}, use_planar);
            if (!run_high_alg5_tile_body(tc, slab_base, bulk_bytes, size_t{64u}, 0u, 1u, nullptr, 0u, &tl)) {
                return static_cast<int>(CodecStatus::InternalError);
            }
        }
        return static_cast<int>(CodecStatus::Ok);
    }

    CHEETAH_NOINLINE CodecStatus dispatch_high_alg5_tiles_r2b(const R2bHighAlg5TileCtx& tc,
                                                              size_t shard_bytes,
                                                              CodecWorkspace& workspace,
                                                              PinnedThreadPool* pool,
                                                              bool eff_nt) const {
        return dispatch_tiles(
            shard_bytes, workspace, pool,
            [&tc, this](uint8_t* slab, size_t off, size_t len, uint32_t lt, uint32_t ts,
                        SpinBarrier* bar, const ShardTailLayout* tail_tl) noexcept -> bool {
                if (!this->run_high_alg5_tile_body(tc, slab, off, len, lt, ts, bar, 0u, tail_tl)) return false;
                return true;
            },
            eff_nt);
    }

    CHEETAH_NOINLINE CodecStatus exec_high_alg5(uint8_t* const* shards,
                                                const uint8_t* erased_mask,
                                                const R2bHighAlg5Setup& s,
                                                uint32_t erased_par_cnt,
                                                size_t shard_bytes,
                                                CodecWorkspace& workspace,
                                                PinnedThreadPool* pool,
                                                DecodeMode mode) const {
        const bool half_slab = single_bulk_no_tmp();
        const bool defer_par_reencode =
            half_slab && (mode == DecodeMode::RecoverAllErased) && (erased_par_cnt > 0u);
        const uint32_t eff_in_cnt = defer_par_reencode ? 0u : s.blk0_inside_cnt;
        const uint32_t eff_in_out_lim = defer_par_reencode ? 0u : s.blk0_inside_out_lim;
        const uint32_t eff_out_cnt = defer_par_reencode ? 0u : s.blk0_outside_cnt;
        const uint32_t eff_out_out_lim = defer_par_reencode ? 0u : s.blk0_outside_out_lim;
        const uint32_t eff_ep_out_bary =
            (defer_par_reencode || mode == DecodeMode::RecoverDataOnly) ? 0u : s.ep_out_bary;
        const bool eff_nt =
            (defer_par_reencode || eff_ep_out_bary > 0u) ? false : effective_nt_for(shard_bytes, pool);
        const bool use_defer_crop_st =
            s.can_crop_bulk && block_dim > s.q_dim && (block >> s.q_dim) <= 1024u &&
            ((pure_gf8_lo256 && s.q_dim >= 2u && s.q_dim <= 6u) ||
             (pure_gf8_st2_lo1024 && s.q_dim == 7u));
        const uint8_t ptr_mode = ptr_load_mode_for(shard_bytes, pool);
        const R2bHighAlg5TileCtx tc{
            shards, &s, eff_in_cnt, eff_in_out_lim, eff_out_cnt, eff_out_out_lim,
            half_slab, eff_nt, use_defer_crop_st, ptr_mode
        };
        CodecStatus st = CodecStatus::Ok;
        if (const int dc_rc = try_high_alg5_defer_crop_1t(tc, shard_bytes, workspace, pool);
            dc_rc >= 0) {
            st = static_cast<CodecStatus>(dc_rc);
        } else {
            st = dispatch_high_alg5_tiles_r2b(tc, shard_bytes, workspace, pool, eff_nt);
        }
        if (st != CodecStatus::Ok) return st;

        if (defer_par_reencode) {
            return encode_internal(shards, shards + K, erased_mask + K, shard_bytes, workspace, pool);
        }
        if (eff_ep_out_bary > 0u) {
            return regen_highrate_outside_parities_bary(shards, s.out_par_idx, eff_ep_out_bary,
                                                        shard_bytes, pool);
        }
        return CodecStatus::Ok;
    }

    // Unified LowRate Alg 4 (supports Zero-Spillover & Spillover, plus direct Zero-Cauchy /
    // Zero-MiniLCH RecoverAllErased parity recovery with Sparse tw^1 dirty bulk FFTs!).
    [[nodiscard]] CHEETAH_NOINLINE bool run_low_alg4_tile_body(uint8_t* const* shards,
                                                 const R2bLowAlg4Setup& s,
                                                 bool rec_all_par,
                                                 uint32_t b0_out_lim,
                                                 bool eff_nt,
                                                 uint8_t* slab,
                                                 size_t off,
                                                 size_t len,
                                                 uint32_t lt,
                                                 uint32_t ts,
                                                 SpinBarrier* bar,
                                                 const ShardTailLayout* tail_tl) const noexcept {
        const uint32_t P = block;
        const uint32_t num_blocks = n_par / P;
        const uint8_t* erased_parent = s.erased_parent;
        const TowerTwiddle* surv_lam_tw = s.surv_lam_tw;
        const ErasedItem* erased_data_items = s.erased_data_items;
        const uint32_t n_erased_data = s.n_erased_data;
        const ErasedItem* erased_b0_extra_items = s.erased_b0_extra_items;
        const uint32_t n_erased_b0_extra = s.n_erased_b0_extra;
        const LowParBlockMeta* pblks = s.pblks;
        const ErasedItem* erased_par_items = s.erased_par_items;
        const uint32_t last_dirty_par_blk = s.last_dirty_par_blk;
        const uint32_t blk0_in_lim = s.blk0_in_lim;
        {
                uint8_t* g = slab;
                uint8_t* tmp = slab + static_cast<size_t>(P) * len;

                // Step 1: Block 0 survivors (data + surviving spillover parities) -> IFFT + FormalDeriv.
                if (blk0_in_lim > 0u) {
                    for (uint32_t i = lt; i < blk0_in_lim; i += ts) {
                        if (erased_parent[i] == 0u) {
                            const uint32_t slot = (i < K) ? i : (K + bulk_r + (i - K));
                            load_and_scale_shard_slice(g + static_cast<size_t>(i) * len,
                                                       shards[slot], off, len, surv_lam_tw[i], tail_tl);
                        } else {
                            std::memset(g + static_cast<size_t>(i) * len, 0, len);
                        }
                    }
                    if (ts > 1u && !barrier_sync_r2b(bar)) return false;
                    if (!ifft_slab(g, P, 0u, len, blk0_in_lim, lt, ts, bar)) return false;
                    if (!formal_deriv_parallel_r2b(g, P, len, all_unit_deriv, deriv_tw.data(), lt, ts,
                                              bar)) return false;
                } else {
                    for (uint32_t i = lt; i < P; i += ts) {
                        std::memset(g + static_cast<size_t>(i) * len, 0, len);
                    }
                    if (ts > 1u && !barrier_sync_r2b(bar)) return false;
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
                                                       surv_lam_tw[coord], tail_tl);
                        } else {
                            std::memset(tmp + static_cast<size_t>(i) * len, 0, len);
                        }
                    }
                    if (ts > 1u && !barrier_sync_r2b(bar)) return false;
                    if (!ifft_slab(tmp, P, pb.off, len, pb.in_lim, lt, ts, bar)) return false;
                    for (uint32_t i = lt; i < P; i += ts) {
                        tower_scale_xor_mem_gfni(g + static_cast<size_t>(i) * len,
                                                 tmp + static_cast<size_t>(i) * len,
                                                 pb.factor_tw, len);
                    }
                    if (ts > 1u && !barrier_sync_r2b(bar)) return false;
                }

                // Step 3: Evaluate Block 0 -> recover erased data (+ spillover/punctured if rec_all_par!).
                if (!rec_all_par && use_sparse_block_fft(n_erased_data, P, ts, bar)) {
                    fft_sparse_rec(g, block_dim, 0u, len, 0u, erased_data_items, 0u, n_erased_data,
                                   [&](uint32_t tb, uint8_t* row_ptr) noexcept {
                                       scale_and_store_shard_slice(shards[erased_data_items[tb].slot],
                                                                   row_ptr, off, len,
                                                                   erased_data_items[tb].tw,
                                                                   eff_nt, tail_tl);
                                   });
                    return true;
                }
                if (!fft_slab(g, P, 0u, len, b0_out_lim, lt, ts, bar)) return false;
                if (rec_all_par && last_dirty_par_blk > 0u) {
                    // Populate tmp[0..b0_fill-1] directly in internal planar+GL8-fwd space while
                    // egressing recovered shards -> zero NT-store readback hazard & zero DRAM re-read!
                    const uint32_t b0_surv_lim = has_spillover ? (K + spill) : K;
                    for (uint32_t i = lt; i < b0_surv_lim; i += ts) {
                        if (erased_parent[i] == 0u) {
                            const uint32_t slot = (i < K) ? i : (K + bulk_r + (i - K));
                            load_shard_slice(tmp + static_cast<size_t>(i) * len, shards[slot], off,
                                             len, tail_tl);
                        }
                    }
                    for (uint32_t idx = lt; idx < n_erased_data; idx += ts) {
                        const uint32_t j = erased_data_items[idx].index;
                        uint8_t* dst_tmp = tmp + static_cast<size_t>(j) * len;
                        uint8_t* src_g = g + static_cast<size_t>(j) * len;
                        tower_scale_mem_gfni(dst_tmp, src_g, erased_data_items[idx].tw, len);
                        if (has_gl8_conj) {
                            copy_mem_avx2(src_g, dst_tmp, len);
                            store_shard_slice(shards[j], src_g, off, len, eff_nt, tail_tl);
                        } else {
                            store_shard_slice(shards[j], dst_tmp, off, len, eff_nt, tail_tl);
                        }
                    }
                    if (has_spillover) {
                        for (uint32_t idx = lt; idx < n_erased_b0_extra; idx += ts) {
                            const auto& it = erased_b0_extra_items[idx];
                            uint8_t* dst_tmp = tmp + static_cast<size_t>(it.index) * len;
                            uint8_t* src_g = g + static_cast<size_t>(it.index) * len;
                            tower_scale_mem_gfni(dst_tmp, src_g, it.tw, len);
                            if (it.slot != UINT32_MAX) {
                                if (has_gl8_conj) {
                                    copy_mem_avx2(src_g, dst_tmp, len);
                                    store_shard_slice(shards[it.slot], src_g, off, len, eff_nt, tail_tl);
                                } else {
                                    store_shard_slice(shards[it.slot], dst_tmp, off, len, eff_nt, tail_tl);
                                }
                            }
                        }
                    }
                    if (ts > 1u && !barrier_sync_r2b(bar)) return false;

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
                                                  eff_nt, tail_tl);
                            };
                            if (is_last) {
                                fft_sparse_rec(tmp, block_dim, pb.off, len, 0u, pitems, 0u,
                                               pb.item_count, par_leaf);
                            } else {
                                fft_sparse_from_src(g, tmp, block_dim, pb.off, len, pitems,
                                                    pb.item_count, par_leaf);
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
                                    len, eff_nt, tail_tl);
                            }
                            if (ts > 1u && !barrier_sync_r2b(bar)) return false;
                        }
                    }
                } else {
                    for (uint32_t idx = lt; idx < n_erased_data; idx += ts) {
                        const uint32_t j = erased_data_items[idx].index;
                        scale_and_store_shard_slice(shards[j], g + static_cast<size_t>(j) * len,
                                                    off, len, erased_data_items[idx].tw, eff_nt, tail_tl);
                    }
                    if (rec_all_par && has_spillover) {
                        for (uint32_t idx = lt; idx < n_erased_b0_extra; idx += ts) {
                            const auto& it = erased_b0_extra_items[idx];
                            if (it.slot != UINT32_MAX) {
                                scale_and_store_shard_slice(shards[it.slot],
                                                            g + static_cast<size_t>(it.index) * len,
                                                            off, len, it.tw, eff_nt, tail_tl);
                            }
                        }
                    }
                    if (ts > 1u && !barrier_sync_r2b(bar)) return false;
                }
        }
        return true;
    }

    CHEETAH_NOINLINE CodecStatus exec_low_alg4(uint8_t* const* shards,
                                               const R2bLowAlg4Setup& s,
                                               uint32_t erased_par_cnt,
                                               size_t shard_bytes,
                                               CodecWorkspace& workspace,
                                               PinnedThreadPool* pool,
                                               DecodeMode mode) const {
        const uint32_t P = block;
        const bool rec_all_par = (mode == DecodeMode::RecoverAllErased) && (erased_par_cnt > 0u);
        const uint32_t b0_out_lim = (rec_all_par && has_spillover) ? P : s.blk0_data_out_lim;
        const bool eff_nt = effective_nt_for(shard_bytes, pool);
        return dispatch_tiles(
            shard_bytes, workspace, pool,
            [&](uint8_t* slab, size_t off, size_t len, uint32_t lt, uint32_t ts,
                SpinBarrier* bar, const ShardTailLayout* tail_tl) noexcept -> bool {
                if (!run_low_alg4_tile_body(shards, s, rec_all_par, b0_out_lim, eff_nt,
                                       slab, off, len, lt, ts, bar, tail_tl)) return false;
                return true;
            },
            eff_nt);
    }

    CHEETAH_NOINLINE CodecStatus exec_mid_generic(uint8_t* const* shards,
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
        const bool eff_nt = effective_nt_for(shard_bytes, pool);
        return dispatch_tiles(
            shard_bytes, workspace, pool,
            [&](uint8_t* slab, size_t off, size_t len, uint32_t lt, uint32_t ts,
                SpinBarrier* bar, const ShardTailLayout* tail_tl) noexcept -> bool {
                for (uint32_t i = lt; i < in_lim; i += ts) {
                    if (erased_parent[i] == 0) {
                        load_and_scale_shard_slice(slab + static_cast<size_t>(i) * len,
                                                   shards[i], off, len, surv_lam_tw[i], tail_tl);
                    } else {
                        std::memset(slab + static_cast<size_t>(i) * len, 0, len);
                    }
                }
                if (ts > 1u && !barrier_sync_r2b(bar)) return false;
                if (!ifft_slab(slab, n_par, 0u, len, in_lim, lt, ts, bar)) return false;
                if (!formal_deriv_parallel_r2b(slab, n_par, len, all_unit_deriv, deriv_tw.data(),
                                          lt, ts, bar)) return false;
                if (!fft_slab(slab, n_par, 0u, len, out_lim, lt, ts, bar)) return false;
                for (uint32_t idx = lt; idx < n_rec; idx += ts) {
                    const uint32_t shard_i = recover_items[idx].index;
                    scale_and_store_shard_slice(shards[shard_i],
                                                slab + static_cast<size_t>(shard_i) * len, off,
                                                len, recover_items[idx].tw, eff_nt, tail_tl);
                }
                if (ts > 1u && !barrier_sync_r2b(bar)) return false;
                return true;
            },
            eff_nt);
    }

    // ========================================================================
    // Core Decode Dispatch (1-Loss XOR, Wider Barycentric, Single/Clean-Block,
    // Unified Zero-Virtual-Padding Alg 5 / Alg 4, Legacy MidRateFull)
    // ========================================================================

    CodecStatus decode_internal(uint8_t* const* shards,
                                const uint8_t* erased_mask,
                                size_t shard_bytes,
                                CodecWorkspace& workspace,
                                PinnedThreadPool* pool,
                                DecodeMode mode) const {
        uint32_t last_d = 0u;
        uint32_t last_p = 0u;
        const uint32_t erased_data_cnt = count_nonzero_u8_avx2(erased_mask, K, &last_d);
        const uint32_t erased_par_cnt = count_nonzero_u8_avx2(erased_mask + K, M, &last_p);
        const uint32_t erased_count = erased_data_cnt + erased_par_cnt;
        const uint32_t single_erased_idx = (erased_par_cnt != 0u) ? (K + last_p) : last_d;
        if (erased_count > M) return CodecStatus::TooManyErasures;
        if (erased_count == 0 || shard_bytes == 0) return CodecStatus::Ok;

        // RecoverDataOnly with pure parity erasures: guaranteed 0-cost no-op (never touch erased parity ptrs!).
        if (erased_data_cnt == 0 && mode == DecodeMode::RecoverDataOnly) {
            return CodecStatus::Ok;
        }

        // Fastpath R == 1 (HighRate T == 1): zero-workspace RAID-5 XOR recovery!
        if (profile == LCHProfile::HighRate && M == 1u) {
            return exec_raid5_decode(shards, single_erased_idx, shard_bytes, pool);
        }

        // Preserve strict workspace contract check across all non-R1 profiles.
        const size_t meta_bytes = metadata_scratch_bytes();
        if (workspace.capacity_bytes() < meta_bytes + slab_bytes_for_tile(64u)) {
            return CodecStatus::WorkspaceTooSmall;
        }
        if (workspace.data() == nullptr ||
            (reinterpret_cast<uintptr_t>(workspace.data()) & size_t{63u}) != 0u) {
            return CodecStatus::UnalignedBuffer;
        }

        // 1-Loss Pure-XOR Fastpath (valid whenever zero punctured coordinates exist — incl.
        // 1 parity erasure in RecoverAllErased, skipping full parity re-encode!).
        if (erased_count == 1u && has_zero_punctured()) {
            return exec_raid5_decode(shards, single_erased_idx, shard_bytes, pool);
        }

        // Pure multi-parity erasures in RecoverAllErased: masked parity re-encode!
        if (erased_data_cnt == 0) {
            return encode_internal(shards, shards + K, erased_mask + K, shard_bytes, workspace, pool);
        }

        // CH-ALG-R4-01: Erasure-Adaptive Quotient Decoding (1..4 targets, 1-pass mixed D+P).
        {
            CodecStatus qst = CodecStatus::Ok;
            if (try_exec_quotient_oneshot(shards, erased_mask, erased_data_cnt, erased_par_cnt,
                                          shard_bytes, workspace, pool, mode, qst)) {
                return qst;
            }
        }

        // Stage-3 #6A: Wider Zero-FWHT Barycentric Streaming (1 <= E_d <= 16, amortized for S/nt!).
        if (should_use_direct_bary_oneshot(erased_data_cnt, erased_par_cnt, shard_bytes, pool)) {
            return exec_direct_bary_oneshot(shards, erased_mask, erased_data_cnt, erased_par_cnt,
                                            shard_bytes, workspace, pool, mode);
        }

        // Exact Single-Block Coset Parity fastpath (HighRate, !has_spillover, M==T, 0 erased parities).
        uint32_t single_blk = 0u;
        uint32_t single_out_lim = 0u;
        if (find_single_erased_data_block(erased_mask, erased_par_cnt, single_blk, single_out_lim)) {
            return exec_high_single_block(shards, erased_mask, single_blk, single_out_lim,
                                          shard_bytes, workspace, pool);
        }

        // Stage-3 #1: LowRate Clean-Block Fastpath (0 FWHT, 0 scaling, 0 Cauchy/MiniLCH!).
        if (profile == LCHProfile::LowRate) {
            const uint32_t clean_blk = find_clean_low_parity_block(erased_mask);
            if (clean_blk != 0u) {
                return exec_low_clean_block(shards, erased_mask, clean_blk, shard_bytes, workspace,
                                            pool, mode);
            }
            return decode_low_alg4(shards, erased_mask, erased_par_cnt, shard_bytes, workspace,
                                   pool, mode);
        }

        if (profile == LCHProfile::HighRate) {
            return decode_high_alg5(shards, erased_mask, erased_par_cnt, shard_bytes, workspace,
                                    pool, mode);
        }
        return decode_mid_generic(shards, erased_mask, shard_bytes, workspace, pool, mode);
    }

    CHEETAH_NOINLINE void setup_decode_high_alg5_ws(const uint8_t* erased_mask,
                                                    CodecWorkspace& workspace,
                                                    DecodeMode mode,
                                                    R2bHighAlg5Setup& out_s) const noexcept {
        const uint32_t T = block;
        const uint32_t num_blocks = n_par / T;
        const uint32_t mapped_k = has_spillover ? bulk_k : K;
        const bool rec_all = (mode == DecodeMode::RecoverAllErased);

        // Carve 64B-aligned POD metadata from CodecWorkspace prefix (ZERO heap allocations!).
        uint8_t* cur = workspace.data();
        uint8_t* erased_parent = cur;
        cur += align64(static_cast<size_t>(n_par) * sizeof(uint8_t));
        uint16_t* loc_logs = reinterpret_cast<uint16_t*>(cur);
        cur += align64(static_cast<size_t>(n_par) * sizeof(uint16_t));
        uint8_t* const poly_scratch = cur;
        const size_t poly_scratch_bytes =
            workspace.capacity_bytes() - static_cast<size_t>(cur - workspace.data());
        TowerTwiddle* blk0_lam_tw = reinterpret_cast<TowerTwiddle*>(cur);
        cur += align64(static_cast<size_t>(T) * sizeof(TowerTwiddle));
        HighBlockMeta* blocks = reinterpret_cast<HighBlockMeta*>(cur);
        cur += align64(static_cast<size_t>(num_blocks) * sizeof(HighBlockMeta));
        ErasedItem* erased_items = reinterpret_cast<ErasedItem*>(cur);
        cur += align64(static_cast<size_t>(M) * sizeof(ErasedItem));
        ErasedItem* blk0_items = reinterpret_cast<ErasedItem*>(cur);

        // ALGO-02 + ALGO-03: Select minimal reduced Block-0 subcoset [v, v+q) (!has_gl8_conj).
        const bool rec_all_b0 = rec_all && !single_bulk_no_tmp();
        const ReducedSubcoset sub = select_reduced_subcoset(erased_mask, rec_all_b0);
        const uint32_t q = sub.q;
        const uint32_t q_dim = sub.q_dim;
        const uint32_t v = sub.v;
        const bool can_crop_bulk = sub.can_crop_bulk;

        // Reduced Quotient Locator (ALGO-03): mark ONLY bulk erasures X_B and unavailable
        // slots J inside [v, v+q); omit unused punctures [M, T) and outside targets!
        std::memset(erased_parent, 0, T);
        for (uint32_t j = 0u; j < q; ++j) {
            const uint32_t i = v + j;
            if (i < M) {
                if (erased_mask[K + i] != 0u) erased_parent[i] = 1u;
            } else if (!has_spillover) {
                erased_parent[i] = 1u;
            } else if ((i - M) < spill) {
                if (erased_mask[bulk_k + (i - M)] != 0u) erased_parent[i] = 1u;
            }
        }
        if (mapped_k > 0u) std::memcpy(erased_parent + T, erased_mask, mapped_k);
        if (T + mapped_k < n_par) {
            std::memset(erased_parent + T + mapped_k, 0, n_par - (T + mapped_k));
        }

        eval_locator_logs_highrate(erased_parent, loc_logs, poly_scratch, poly_scratch_bytes);

        const uint16_t* exp_tbl = log_exp->exp_tbl.data();
        const uint16_t* log_tbl = log_exp->log_tbl.data();
        uint32_t q_active_lim = 0u;
        uint32_t blk0_inside_cnt = 0u;
        uint32_t blk0_inside_out_lim = 0u;
        for (uint32_t j = 0u; j < q; ++j) {
            const uint32_t i = v + j;
            if (erased_parent[i] == 0u) {
                blk0_lam_tw[j] = make_tower_twiddle_fast(exp_tbl[loc_logs[i]]);
                q_active_lim = j + 1u;
            } else {
                blk0_lam_tw[j] = TowerTwiddle{0, 0, 0, TwiddleKind::Zero};
                if (i < M) {
                    if (rec_all_b0) {
                        const uint16_t inv_ld = exp_tbl[kModulus16 - loc_logs[i]];
                        blk0_items[blk0_inside_cnt++] =
                            ErasedItem{i, K + i, make_tower_twiddle_fast(inv_ld)};
                        blk0_inside_out_lim = i + 1u;
                    }
                } else if (has_spillover && (i - M) < spill) {
                    const uint16_t inv_ld = exp_tbl[kModulus16 - loc_logs[i]];
                    blk0_items[blk0_inside_cnt++] =
                        ErasedItem{i, bulk_k + (i - M), make_tower_twiddle_fast(inv_ld)};
                    blk0_inside_out_lim = i + 1u;
                }
            }
        }

        ErasedItem* blk0_outside = blk0_items + blk0_inside_cnt;
        uint32_t blk0_outside_cnt = 0u;
        uint32_t blk0_outside_out_lim = 0u;
        uint32_t out_par_idx[4] = {};
        uint32_t ep_out_bary = 0u;
        if (q < T) {
            for (uint32_t i = 0u; i < T; ++i) {
                if (i >= v && i < v + q) continue;
                if (i < M) {
                    if (rec_all_b0 && erased_mask[K + i] != 0u) {
                        if (can_crop_bulk) {
                            out_par_idx[ep_out_bary++] = i;
                        } else {
                            const uint16_t inv_lam = exp_tbl[kModulus16 - loc_logs[i]];
                            blk0_outside[blk0_outside_cnt++] =
                                ErasedItem{i, K + i, make_tower_twiddle_fast(inv_lam)};
                            blk0_outside_out_lim = i + 1u;
                        }
                    }
                } else if (has_spillover && (i - M) < spill) {
                    if (erased_mask[bulk_k + (i - M)] != 0u) {
                        const uint16_t inv_lam = exp_tbl[kModulus16 - loc_logs[i]];
                        blk0_outside[blk0_outside_cnt++] =
                            ErasedItem{i, bulk_k + (i - M), make_tower_twiddle_fast(inv_lam)};
                        blk0_outside_out_lim = i + 1u;
                    }
                }
            }
        }

        // Exact block factor: c_T / S_T(subspace_pt[bm.off]) (exact for gamma != 0!).
        // Branch-free AVX2 chunked extraction + backward surv_in_lim scan (1 pass, 0 mispredicts!).
        const uint16_t c_t = c[block_dim];
        uint32_t total_erased_items = 0u;
        uint32_t last_erased_blk = 0u;
        uint32_t chunk_idx[256];
        blocks[0] = HighBlockMeta{0u, 0u, 0u, 0u, 0u};
        for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
            auto& bm = blocks[blk];
            bm = HighBlockMeta{blk * T, 0u, 0u, total_erased_items, 0u};
            if (bm.off >= T + mapped_k) continue;
            const uint32_t take = std::min(T, (T + mapped_k) - bm.off);
            const uint32_t data_base = bm.off - T;
            const uint8_t* blk_mask = erased_mask + data_base;
            uint32_t sl = take;
            while (sl > 0u && blk_mask[sl - 1u] != 0u) --sl;
            bm.surv_in_lim = sl;

            bool has_factor = false;
            uint32_t blk_factor_log = 0u;
            for (uint32_t pos = 0u; pos < take; pos += 256u) {
                const uint32_t ch = std::min<uint32_t>(256u, take - pos);
                const uint32_t n_er = extract_erased_u32_avx2(blk_mask + pos, ch, chunk_idx);
                if (n_er == 0u) continue;
                if (!has_factor) {
                    has_factor = true;
                    last_erased_blk = blk;
                    const uint16_t s_t_shift = eval_s(block_dim, subspace_pt[bm.off]);
                    const uint16_t blk_factor = tower_div(c_t, s_t_shift, alpha);
                    blk_factor_log = log_tbl[blk_factor];
                }
                for (uint32_t m = 0u; m < n_er; ++m) {
                    const uint32_t local_i = pos + chunk_idx[m];
                    const uint32_t coord = bm.off + local_i;
                    const uint16_t reveal = exp_tbl[sub_mod_65535(blk_factor_log, loc_logs[coord])];
                    erased_items[total_erased_items++] =
                        ErasedItem{local_i, data_base + local_i, make_tower_twiddle_fast(reveal)};
                }
                bm.item_count += n_er;
                bm.erased_out_lim = pos + chunk_idx[n_er - 1u] + 1u;
            }
        }

        out_s.erased_parent = erased_parent;
        out_s.blk0_lam_tw = blk0_lam_tw;
        out_s.blocks = blocks;
        out_s.erased_items = erased_items;
        out_s.blk0_items = blk0_items;
        out_s.blk0_outside = blk0_outside;
        out_s.q = q;
        out_s.q_dim = q_dim;
        out_s.v = v;
        out_s.q_active_lim = q_active_lim;
        out_s.last_erased_blk = last_erased_blk;
        out_s.blk0_inside_cnt = blk0_inside_cnt;
        out_s.blk0_inside_out_lim = blk0_inside_out_lim;
        out_s.blk0_outside_cnt = blk0_outside_cnt;
        out_s.blk0_outside_out_lim = blk0_outside_out_lim;
        for (uint32_t k = 0u; k < 4u; ++k) out_s.out_par_idx[k] = out_par_idx[k];
        out_s.ep_out_bary = ep_out_bary;
        out_s.can_crop_bulk = can_crop_bulk;
    }

    CHEETAH_NOINLINE CodecStatus decode_high_alg5(uint8_t* const* shards,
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
        if (workspace.data() == nullptr ||
            (reinterpret_cast<uintptr_t>(workspace.data()) & size_t{63u}) != 0u) {
            return CodecStatus::UnalignedBuffer;
        }
        auto* sp = reinterpret_cast<R2bHighAlg5Setup*>(workspace.data() + meta_bytes);
        setup_decode_high_alg5_ws(erased_mask, workspace, mode, *sp);
        const R2bHighAlg5Setup s = *sp;
        return exec_high_alg5(shards, erased_mask, s, erased_par_cnt, shard_bytes, workspace, pool, mode);
    }

    CHEETAH_NOINLINE void setup_decode_low_alg4_ws(const uint8_t* erased_mask,
                                                   CodecWorkspace& workspace,
                                                   R2bLowAlg4Setup& out_s) const noexcept {
        const uint32_t P = block;
        const uint32_t num_blocks = n_par / P;
        const uint32_t mapped_bulk = has_spillover ? bulk_r : M;

        uint8_t* cur = workspace.data();
        uint8_t* erased_parent = cur;
        cur += align64(static_cast<size_t>(n_par) * sizeof(uint8_t));
        uint16_t* loc_logs = reinterpret_cast<uint16_t*>(cur);
        cur += align64(static_cast<size_t>(n_par) * sizeof(uint16_t));
        uint8_t* const poly_scratch = cur;
        const size_t poly_scratch_bytes =
            workspace.capacity_bytes() - static_cast<size_t>(cur - workspace.data());
        TowerTwiddle* surv_lam_tw = reinterpret_cast<TowerTwiddle*>(cur);
        cur += align64(static_cast<size_t>(n_par) * sizeof(TowerTwiddle));
        ErasedItem* erased_data_items = reinterpret_cast<ErasedItem*>(cur);
        cur += align64(static_cast<size_t>(K) * sizeof(ErasedItem));
        ErasedItem* erased_b0_extra_items = reinterpret_cast<ErasedItem*>(cur);
        cur += align64(static_cast<size_t>(P) * sizeof(ErasedItem));
        LowParBlockMeta* pblks = reinterpret_cast<LowParBlockMeta*>(cur);
        cur += align64(static_cast<size_t>(num_blocks) * sizeof(LowParBlockMeta));
        ErasedItem* erased_par_items = reinterpret_cast<ErasedItem*>(cur);

        if (K > 0u) std::memcpy(erased_parent, erased_mask, K);
        if (has_spillover) {
            if (spill > 0u) std::memcpy(erased_parent + K, erased_mask + K + bulk_r, spill);
            if (K + spill < P) std::memset(erased_parent + K + spill, 1, P - (K + spill));
            if (bulk_r > 0u) std::memcpy(erased_parent + P, erased_mask + K, bulk_r);
            if (P + bulk_r < n_par) std::memset(erased_parent + P + bulk_r, 0, n_par - (P + bulk_r));
        } else {
            if (K < P) std::memset(erased_parent + K, 0, P - K);
            if (M > 0u) std::memcpy(erased_parent + P, erased_mask + K, M);
            if (P + M < n_par) std::memset(erased_parent + P + M, 1, n_par - (P + M));
        }

        eval_locator_logs(erased_parent, loc_logs, poly_scratch, poly_scratch_bytes);

        uint32_t blk0_in_lim = 0u;
        uint32_t blk0_data_out_lim = 0u;
        uint32_t n_erased_data = 0u;
        uint32_t n_erased_b0_extra = 0u;
        for (uint32_t j = 0u; j < K; ++j) {
            if (erased_parent[j] == 0u) {
                surv_lam_tw[j] = make_tower_twiddle_fast(log_exp->exp_tbl[loc_logs[j]]);
                blk0_in_lim = j + 1u;
            } else {
                blk0_data_out_lim = j + 1u;
                const uint16_t inv_ld = log_exp->exp_tbl[kModulus16 - loc_logs[j]];
                erased_data_items[n_erased_data++] =
                    ErasedItem{j, j, make_tower_twiddle_fast(inv_ld)};
            }
        }
        if (has_spillover) {
            for (uint32_t j = 0u; j < spill; ++j) {
                const uint32_t coord = K + j;
                if (erased_parent[coord] == 0u) {
                    surv_lam_tw[coord] = make_tower_twiddle_fast(log_exp->exp_tbl[loc_logs[coord]]);
                    blk0_in_lim = coord + 1u;
                } else {
                    const uint16_t inv_ld = log_exp->exp_tbl[kModulus16 - loc_logs[coord]];
                    erased_b0_extra_items[n_erased_b0_extra++] =
                        ErasedItem{coord, K + bulk_r + j, make_tower_twiddle_fast(inv_ld)};
                }
            }
            for (uint32_t i = K + spill; i < P; ++i) {
                const uint16_t inv_ld = log_exp->exp_tbl[kModulus16 - loc_logs[i]];
                erased_b0_extra_items[n_erased_b0_extra++] =
                    ErasedItem{i, UINT32_MAX, make_tower_twiddle_fast(inv_ld)};
            }
        }

        const uint16_t c_k = c[block_dim];
        uint32_t total_erased_par = 0u;
        uint32_t last_dirty_par_blk = 0u;
        pblks[0] = LowParBlockMeta{0u, 0u, 0u, 0u, 0u, TowerTwiddle{}};
        for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
            auto& pb = pblks[blk];
            pb = LowParBlockMeta{blk * P, 0u, 0u, total_erased_par, 0u, TowerTwiddle{}};
            if (pb.off >= P + mapped_bulk) continue;
            const uint32_t take = std::min(P, (P + mapped_bulk) - pb.off);
            for (uint32_t i = 0u; i < take; ++i) {
                const uint32_t coord = pb.off + i;
                if (erased_parent[coord] == 0u) {
                    surv_lam_tw[coord] =
                        make_tower_twiddle_fast(log_exp->exp_tbl[loc_logs[coord]]);
                    pb.in_lim = i + 1u;
                } else {
                    pb.erased_out_lim = i + 1u;
                    erased_par_items[total_erased_par++] =
                        ErasedItem{i, K + (coord - P), TowerTwiddle{1, 0, 1, TwiddleKind::One}};
                    ++pb.item_count;
                }
            }
            if (pb.erased_out_lim > 0u) last_dirty_par_blk = blk;
            if (pb.in_lim > 0u) {
                const uint16_t s_shift = eval_s(block_dim, subspace_pt[pb.off]);
                const uint16_t factor = tower_div(c_k, s_shift, alpha);
                pb.factor_tw = make_tower_twiddle_fast(factor);
            }
        }

        out_s.erased_parent = erased_parent;
        out_s.surv_lam_tw = surv_lam_tw;
        out_s.erased_data_items = erased_data_items;
        out_s.erased_b0_extra_items = erased_b0_extra_items;
        out_s.pblks = pblks;
        out_s.erased_par_items = erased_par_items;
        out_s.n_erased_data = n_erased_data;
        out_s.n_erased_b0_extra = n_erased_b0_extra;
        out_s.last_dirty_par_blk = last_dirty_par_blk;
        out_s.blk0_in_lim = blk0_in_lim;
        out_s.blk0_data_out_lim = blk0_data_out_lim;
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
        if (workspace.data() == nullptr ||
            (reinterpret_cast<uintptr_t>(workspace.data()) & size_t{63u}) != 0u) {
            return CodecStatus::UnalignedBuffer;
        }
        auto* sp = reinterpret_cast<R2bLowAlg4Setup*>(workspace.data() + meta_bytes);
        setup_decode_low_alg4_ws(erased_mask, workspace, *sp);
        const R2bLowAlg4Setup s = *sp;
        return exec_low_alg4(shards, s, erased_par_cnt, shard_bytes, workspace, pool, mode);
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
        if (workspace.data() == nullptr ||
            (reinterpret_cast<uintptr_t>(workspace.data()) & size_t{63u}) != 0u) {
            return CodecStatus::UnalignedBuffer;
        }

        uint8_t* cur = workspace.data();
        uint8_t* erased_parent = cur;
        cur += align64(static_cast<size_t>(n_par) * sizeof(uint8_t));
        uint16_t* loc_logs = reinterpret_cast<uint16_t*>(cur);
        cur += align64(static_cast<size_t>(n_par) * sizeof(uint16_t));
        uint8_t* const poly_scratch = cur;
        const size_t poly_scratch_bytes =
            workspace.capacity_bytes() - static_cast<size_t>(cur - workspace.data());
        TowerTwiddle* surv_lam_tw = reinterpret_cast<TowerTwiddle*>(cur);
        cur += align64(static_cast<size_t>(N) * sizeof(TowerTwiddle));
        ErasedItem* recover_items = reinterpret_cast<ErasedItem*>(cur);

        if (N > 0u) std::memcpy(erased_parent, erased_mask, N);
        if (N < n_par) std::memset(erased_parent + N, 1, n_par - N);

        eval_locator_logs(erased_parent, loc_logs, poly_scratch, poly_scratch_bytes);

        const uint32_t recover_cap = (mode == DecodeMode::RecoverDataOnly) ? K : N;
        uint32_t in_lim = 0;
        uint32_t out_lim = 0;
        uint32_t n_rec = 0;
        for (uint32_t i = 0; i < N; ++i) {
            if (erased_parent[i] == 0) {
                surv_lam_tw[i] = make_tower_twiddle_fast(log_exp->exp_tbl[loc_logs[i]]);
                in_lim = i + 1u;
            } else if (i < recover_cap) {
                out_lim = i + 1u;
                const uint16_t inv_ld = log_exp->exp_tbl[kModulus16 - loc_logs[i]];
                recover_items[n_rec++] = ErasedItem{i, i, make_tower_twiddle_fast(inv_ld)};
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
    bool use_single_xor = false;
    uint32_t raid5_target = 0;
    bool use_quotient_bary = false;
    quotient_repair::QuotientScheduleView quot_view{};
    std::vector<uint32_t> quot_dirty_slots;
    std::vector<uint32_t> quot_clean_slots;
    std::vector<uint32_t> quot_batch_off;
    std::vector<uint8_t> quot_batch_cnt;
    std::vector<uint8_t> quot_byte_col4;
    std::vector<TowerTwiddle> quot_tw_col4;
    bool use_direct_bary = false;
    uint32_t single_erased_blk = 0;
    uint32_t single_erased_out_lim = 0;
    uint32_t clean_low_blk = 0;

    // Wider 1..16-loss barycentric precomputed plan:
    std::array<uint32_t, kMaxBaryE> bary_d_erased{};
    std::vector<uint32_t> bary_surv_idx;
    std::array<std::vector<TowerTwiddle>, kMaxBaryE> bary_tw;

    // HighRate Unified Alg 5 (ALGO-02 + ALGO-03) precomputed plan:
    uint32_t high_q = 0;
    uint32_t high_q_dim = 0;
    uint32_t high_v = 0;
    bool high_can_crop_bulk = false;
    uint32_t ep_out_bary = 0;
    uint32_t out_par_idx[4] = {};
    std::vector<uint8_t> erased_parent;
    std::vector<TowerTwiddle> blk0_lam_tw;
    uint32_t blk0_active_lim = 0;
    std::vector<Regime2BTowerLCH::Impl::HighBlockMeta> high_blocks;
    std::vector<Regime2BTowerLCH::Impl::ErasedItem> high_erased_items;
    uint32_t last_erased_blk = 0;
    std::vector<Regime2BTowerLCH::Impl::ErasedItem> blk0_items_data;
    std::vector<Regime2BTowerLCH::Impl::ErasedItem> blk0_items_all;
    uint32_t blk0_out_lim_data = 0;
    uint32_t blk0_out_lim_all = 0;
    std::vector<Regime2BTowerLCH::Impl::ErasedItem> blk0_outside_data;
    std::vector<Regime2BTowerLCH::Impl::ErasedItem> blk0_outside_all;
    uint32_t blk0_outside_out_lim_data = 0;
    uint32_t blk0_outside_out_lim_all = 0;

    // LowRate Unified Alg 4 precomputed plan:
    std::vector<TowerTwiddle> surv_lam_tw;
    std::vector<Regime2BTowerLCH::Impl::ErasedItem> low_erased_data_items;
    std::vector<Regime2BTowerLCH::Impl::ErasedItem> low_erased_b0_extra_items;
    std::vector<Regime2BTowerLCH::Impl::LowParBlockMeta> low_pblks;
    std::vector<Regime2BTowerLCH::Impl::ErasedItem> low_erased_par_items;
    uint32_t last_dirty_par_blk = 0;
    uint32_t blk0_in_lim = 0;
    uint32_t blk0_data_out_lim = 0;

    // MidRateFull precomputed plan (supports both RecoverDataOnly and RecoverAllErased):
    std::vector<Regime2BTowerLCH::Impl::ErasedItem> mid_items_data;
    std::vector<Regime2BTowerLCH::Impl::ErasedItem> mid_items_all;
    uint32_t mid_in_lim = 0;
    uint32_t mid_out_lim_data = 0;
    uint32_t mid_out_lim_all = 0;

    static CHEETAH_NOINLINE_NOVEC CodecStatus validate_decode_ptrs(
        uint8_t* const* shards,
        const uint8_t* erased_mask,
        uint32_t N,
        uint32_t K,
        size_t shard_bytes,
        DecodeMode mode) noexcept {
        if (!shards || !erased_mask) return CodecStatus::InvalidArguments;
        if (mode != DecodeMode::RecoverAllErased && mode != DecodeMode::RecoverDataOnly) {
            return CodecStatus::InvalidArguments;
        }
        if (K < N && (shard_bytes & size_t{1u}) != 0u) {
            return CodecStatus::InvalidArguments;
        }
        for (uint32_t i = 0; i < N; ++i) {
            const bool needed =
                (erased_mask[i] == 0u) || (mode == DecodeMode::RecoverAllErased) || (i < K);
            if (needed) {
                if (!shards[i]) return CodecStatus::InvalidArguments;
            }
        }
        return CodecStatus::Ok;
    }

    static CHEETAH_NOINLINE_NOVEC bool mask_matches(
        const uint8_t* erased_mask,
        const uint8_t* expected_erased,
        uint32_t N) noexcept {
        for (uint32_t i = 0; i < N; ++i) {
            const uint8_t v = (erased_mask[i] != 0u) ? 1u : 0u;
            if (v != expected_erased[i]) return false;
        }
        return true;
    }

    static Regime2BTowerLCH::DecodePlanHandle build_decode_plan(
        const Regime2BTowerLCH::Impl& im,
        const uint8_t* erased_mask,
        bool rec_all_hint,
        bool allow_mixed_par_targets = false) {
        uint32_t last_d = 0u;
        uint32_t last_p = 0u;
        const uint32_t e_d = count_nonzero_u8_avx2(erased_mask, im.K, &last_d);
        const uint32_t e_p = count_nonzero_u8_avx2(erased_mask + im.K, im.M, &last_p);
        const uint32_t single_erased_idx = (e_p != 0u) ? (im.K + last_p) : last_d;
        if (e_d + e_p > im.M) {
            return Regime2BTowerLCH::DecodePlanHandle{};
        }

        Regime2BTowerLCH::DecodePlanHandle handle;
        handle.impl = std::make_unique<Regime2BTowerLCH::DecodePlanHandle::Impl>();
        auto& p = *handle.impl;
        p.owner = &im;
        p.erased_data_cnt = e_d;
        p.erased_par_cnt = e_p;
        p.expected_erased.resize(im.N);
        for (uint32_t i = 0; i < im.N; ++i) {
            p.expected_erased[i] = (erased_mask[i] != 0u) ? 1u : 0u;
        }

        if (e_d + e_p == 0u) return handle;

        if (e_d + e_p == 1u && im.has_zero_punctured()) {
            p.use_single_xor = true;
            p.raid5_target = single_erased_idx;
            return handle;
        }
        if (e_d == 0u) return handle;

        if (im.should_try_quotient_repair(e_d)) {
            const uint32_t max_e =
                (allow_mixed_par_targets && (e_d + e_p) <= quotient_repair::kMaxQuotientTargets)
                    ? (e_d + e_p)
                    : e_d;
            const uint32_t d =
                quotient_repair::choose_quotient_fiber_dim(im.K, im.M, im.block, im.n_dim, max_e);
            if (d >= 3u) {
                const uint32_t max_g = 1u << d;
                const uint32_t max_dirty = quotient_repair::kMaxQuotientTargets * (max_g - 1u);
                const uint32_t max_clean = im.K + quotient_repair::kMaxQuotientTargets * max_g;
                const uint32_t max_batches =
                    (max_g <= 8u)
                        ? ((im.K / 8u) + 16u)
                        : ((((im.K + max_g - 1u) / max_g) + 8u) * ((max_g + 15u) / 16u));
                p.quot_dirty_slots.resize(max_dirty);
                p.quot_clean_slots.resize(max_clean);
                p.quot_batch_off.resize(max_batches);
                p.quot_batch_cnt.resize(max_batches);
                p.quot_byte_col4.resize(static_cast<size_t>(max_batches) * 4u);
                p.quot_tw_col4.resize(static_cast<size_t>(max_batches) * 4u);

                quotient_repair::QuotientScratchBuffers qbuf{
                    p.quot_dirty_slots.data(), max_dirty,
                    p.quot_clean_slots.data(), max_clean,
                    p.quot_batch_off.data(),
                    p.quot_batch_cnt.data(),
                    p.quot_byte_col4.data(),
                    p.quot_tw_col4.data(),
                    max_batches,
                };
                if (quotient_repair::build_quotient_schedule_gf16(
                        im.K, im.M, im.block, im.n_par, im.n_dim, im.block_dim, erased_mask,
                        e_d, e_p, allow_mixed_par_targets, im.quotient_max_batch_ptrs(),
                        im.subspace_pt.data(), im.log_exp->log_tbl.data(),
                        im.log_exp->exp_tbl.data(), im.alpha, qbuf, p.quot_view)) {
                    uint32_t used_dirty = 0u;
                    for (uint32_t i = 0u; i < p.quot_view.e_target; ++i) {
                        used_dirty = std::max<uint32_t>(
                            used_dirty, static_cast<uint32_t>(p.quot_view.dirty_off[i]) +
                                            static_cast<uint32_t>(p.quot_view.dirty_cnt[i]));
                    }
                    uint32_t used_clean = 0u;
                    if (p.quot_view.num_batches > 0u) {
                        const uint32_t lb = p.quot_view.num_batches - 1u;
                        used_clean = p.quot_batch_off[lb] + p.quot_batch_cnt[lb];
                    }
                    p.quot_dirty_slots.resize(used_dirty);
                    p.quot_clean_slots.resize(used_clean);
                    p.quot_batch_off.resize(p.quot_view.num_batches);
                    p.quot_batch_cnt.resize(p.quot_view.num_batches);
                    p.quot_byte_col4.resize(static_cast<size_t>(p.quot_view.num_batches) * 4u);
                    if (p.quot_view.all_byte) {
                        p.quot_tw_col4.clear();
                        p.quot_tw_col4.shrink_to_fit();
                    } else {
                        p.quot_tw_col4.resize(static_cast<size_t>(p.quot_view.num_batches) * 4u);
                    }
                    p.quot_view.dirty_slots = p.quot_dirty_slots.data();
                    p.quot_view.clean_slots = p.quot_clean_slots.data();
                    p.quot_view.batch_off = p.quot_batch_off.data();
                    p.quot_view.batch_cnt = p.quot_batch_cnt.data();
                    p.quot_view.q_byte_col4 = p.quot_byte_col4.data();
                    p.quot_view.q_tw_col4 = p.quot_view.all_byte ? nullptr : p.quot_tw_col4.data();
                    p.use_quotient_bary = true;
                    return handle;
                }
                p.quot_dirty_slots.clear();
                p.quot_clean_slots.clear();
                p.quot_batch_off.clear();
                p.quot_batch_cnt.clear();
                p.quot_byte_col4.clear();
                p.quot_tw_col4.clear();
            }
        }

        if (im.should_use_direct_bary(e_d)) {
            p.use_direct_bary = true;
            uint32_t c_erased[kMaxBaryE] = {};
            uint32_t p_surv[kMaxBaryE] = {};
            uint32_t c_psurv[kMaxBaryE] = {};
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
            uint32_t log_N[kMaxBaryE] = {};
            im.compute_bary_numerators(c_erased, c_psurv, e_d, log_N);
            p.bary_surv_idx.resize(im.K);
            for (uint32_t m = 0; m < e_d; ++m) p.bary_tw[m].resize(im.K);
            uint32_t s_pos = 0;
            TowerTwiddle tmp_tw[4];
            for (uint32_t j = 0; j < im.K; ++j) {
                if (erased_mask[j] != 0u) continue;
                p.bary_surv_idx[s_pos] = j;
                const uint32_t cs = im.coord_of_shard(j);
                const uint16_t ld =
                    im.compute_bary_log_D_for_surv(cs, false, c_erased, c_psurv, e_d);
                for (uint32_t g = 0u; g < e_d; g += 4u) {
                    const uint32_t g_end = std::min<uint32_t>(e_d, g + 4u);
                    im.compute_bary_group_tw(cs, ld, c_erased, log_N, g, g_end, tmp_tw);
                    for (uint32_t m = g; m < g_end; ++m) p.bary_tw[m][s_pos] = tmp_tw[m - g];
                }
                ++s_pos;
            }
            for (uint32_t u = 0; u < e_d; ++u) {
                p.bary_surv_idx[s_pos] = p_surv[u];
                const uint32_t cs = c_psurv[u];
                const uint16_t ld =
                    im.compute_bary_log_D_for_surv(cs, true, c_erased, c_psurv, e_d);
                for (uint32_t g = 0u; g < e_d; g += 4u) {
                    const uint32_t g_end = std::min<uint32_t>(e_d, g + 4u);
                    im.compute_bary_group_tw(cs, ld, c_erased, log_N, g, g_end, tmp_tw);
                    for (uint32_t m = g; m < g_end; ++m) p.bary_tw[m][s_pos] = tmp_tw[m - g];
                }
                ++s_pos;
            }
            return handle;
        }

        if (im.find_single_erased_data_block(erased_mask, e_p, p.single_erased_blk,
                                             p.single_erased_out_lim)) {
            return handle;
        }

        if (im.profile == LCHProfile::LowRate) {
            p.clean_low_blk = im.find_clean_low_parity_block(erased_mask);
            if (p.clean_low_blk != 0u) {
                return handle;
            }
        }

        std::vector<uint16_t> loc_logs(im.n_par, 0);
        const size_t plan_poly_scratch_bytes =
            (im.n_par >= 8192u)
                ? std::min<size_t>(size_t{32768u}, static_cast<size_t>(im.n_par >> 6u) * 64u)
                : size_t{0u};
        std::vector<uint8_t> plan_poly_scratch(plan_poly_scratch_bytes);

        if (im.profile == LCHProfile::HighRate) {
            const uint32_t T = im.block;
            const uint32_t num_blocks = im.n_par / T;
            const uint32_t mapped_k = im.has_spillover ? im.bulk_k : im.K;
            const bool rec_all_b0 = rec_all_hint && !im.single_bulk_no_tmp();

            const auto sub = im.select_reduced_subcoset(erased_mask, rec_all_b0);
            p.high_q = sub.q;
            p.high_q_dim = sub.q_dim;
            p.high_v = sub.v;
            p.high_can_crop_bulk = sub.can_crop_bulk;
            p.ep_out_bary = 0u;

            p.erased_parent.assign(im.n_par, 0u);
            for (uint32_t j = 0u; j < sub.q; ++j) {
                const uint32_t i = sub.v + j;
                if (i < im.M) {
                    if (erased_mask[im.K + i] != 0u) p.erased_parent[i] = 1u;
                } else if (!im.has_spillover) {
                    p.erased_parent[i] = 1u;
                } else if ((i - im.M) < im.spill) {
                    if (erased_mask[im.bulk_k + (i - im.M)] != 0u) p.erased_parent[i] = 1u;
                }
            }
            if (mapped_k > 0u) std::memcpy(p.erased_parent.data() + T, erased_mask, mapped_k);
            im.eval_locator_logs_highrate(p.erased_parent.data(), loc_logs.data(),
                                          plan_poly_scratch.data(), plan_poly_scratch.size());

            const uint16_t* exp_tbl = im.log_exp->exp_tbl.data();
            const uint16_t* log_tbl = im.log_exp->log_tbl.data();
            p.blk0_lam_tw.assign(sub.q, TowerTwiddle{0, 0, 0, TwiddleKind::Zero});
            p.blk0_active_lim = 0;
            p.blk0_out_lim_data = 0;
            p.blk0_out_lim_all = 0;
            for (uint32_t j = 0u; j < sub.q; ++j) {
                const uint32_t i = sub.v + j;
                if (p.erased_parent[i] == 0u) {
                    p.blk0_lam_tw[j] = im.make_tower_twiddle_fast(exp_tbl[loc_logs[i]]);
                    p.blk0_active_lim = j + 1u;
                } else if (i < im.M) {
                    if (!im.single_bulk_no_tmp()) {
                        const uint16_t inv_ld = exp_tbl[kModulus16 - loc_logs[i]];
                        p.blk0_items_all.push_back(Regime2BTowerLCH::Impl::ErasedItem{
                            i, im.K + i, im.make_tower_twiddle_fast(inv_ld)});
                        p.blk0_out_lim_all = i + 1u;
                    }
                } else if (im.has_spillover && (i - im.M) < im.spill) {
                    const uint16_t inv_ld = exp_tbl[kModulus16 - loc_logs[i]];
                    const Regime2BTowerLCH::Impl::ErasedItem it{
                        i, im.bulk_k + (i - im.M), im.make_tower_twiddle_fast(inv_ld)};
                    p.blk0_items_data.push_back(it);
                    p.blk0_items_all.push_back(it);
                    p.blk0_out_lim_data = i + 1u;
                    p.blk0_out_lim_all = i + 1u;
                }
            }

            p.blk0_outside_out_lim_data = 0u;
            p.blk0_outside_out_lim_all = 0u;
            if (sub.q < T) {
                for (uint32_t i = 0u; i < T; ++i) {
                    if (i >= sub.v && i < sub.v + sub.q) continue;
                    if (i < im.M) {
                        if (rec_all_b0 && erased_mask[im.K + i] != 0u) {
                            if (sub.can_crop_bulk) {
                                p.out_par_idx[p.ep_out_bary++] = i;
                            } else {
                                const uint16_t inv_lam = exp_tbl[kModulus16 - loc_logs[i]];
                                p.blk0_outside_all.push_back(Regime2BTowerLCH::Impl::ErasedItem{
                                    i, im.K + i, im.make_tower_twiddle_fast(inv_lam)});
                                p.blk0_outside_out_lim_all = i + 1u;
                            }
                        }
                    } else if (im.has_spillover && (i - im.M) < im.spill) {
                        if (erased_mask[im.bulk_k + (i - im.M)] != 0u) {
                            const uint16_t inv_lam = exp_tbl[kModulus16 - loc_logs[i]];
                            const Regime2BTowerLCH::Impl::ErasedItem it{
                                i, im.bulk_k + (i - im.M), im.make_tower_twiddle_fast(inv_lam)};
                            p.blk0_outside_data.push_back(it);
                            p.blk0_outside_all.push_back(it);
                            p.blk0_outside_out_lim_data = i + 1u;
                            p.blk0_outside_out_lim_all = i + 1u;
                        }
                    }
                }
            }

            const uint16_t c_t = im.c[im.block_dim];
            p.high_blocks.resize(num_blocks);
            p.high_blocks[0] = Regime2BTowerLCH::Impl::HighBlockMeta{0u, 0u, 0u, 0u, 0u};
            p.high_erased_items.reserve(e_d);
            p.last_erased_blk = 0;
            uint32_t chunk_idx[256];
            for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                auto& bm = p.high_blocks[blk];
                bm = Regime2BTowerLCH::Impl::HighBlockMeta{
                    blk * T, 0u, 0u, static_cast<uint32_t>(p.high_erased_items.size()), 0u};
                if (bm.off >= T + mapped_k) continue;
                const uint32_t take = std::min(T, (T + mapped_k) - bm.off);
                const uint32_t data_base = bm.off - T;
                const uint8_t* blk_mask = erased_mask + data_base;
                uint32_t sl = take;
                while (sl > 0u && blk_mask[sl - 1u] != 0u) --sl;
                bm.surv_in_lim = sl;

                bool has_factor = false;
                uint32_t blk_factor_log = 0u;
                for (uint32_t pos = 0u; pos < take; pos += 256u) {
                    const uint32_t ch = std::min<uint32_t>(256u, take - pos);
                    const uint32_t n_er = extract_erased_u32_avx2(blk_mask + pos, ch, chunk_idx);
                    if (n_er == 0u) continue;
                    if (!has_factor) {
                        has_factor = true;
                        p.last_erased_blk = blk;
                        const uint16_t s_t_shift =
                            im.eval_s(im.block_dim, im.subspace_pt[bm.off]);
                        const uint16_t blk_factor = tower_div(c_t, s_t_shift, im.alpha);
                        blk_factor_log = log_tbl[blk_factor];
                    }
                    for (uint32_t m = 0u; m < n_er; ++m) {
                        const uint32_t local_i = pos + chunk_idx[m];
                        const uint32_t coord = bm.off + local_i;
                        const uint16_t reveal =
                            exp_tbl[sub_mod_65535(blk_factor_log, loc_logs[coord])];
                        p.high_erased_items.push_back(Regime2BTowerLCH::Impl::ErasedItem{
                            local_i, data_base + local_i, im.make_tower_twiddle_fast(reveal)});
                    }
                    bm.item_count += n_er;
                    bm.erased_out_lim = pos + chunk_idx[n_er - 1u] + 1u;
                }
            }
            return handle;
        }

        if (im.profile == LCHProfile::LowRate) {
            const uint32_t P = im.block;
            const uint32_t num_blocks = im.n_par / P;
            const uint32_t mapped_bulk = im.has_spillover ? im.bulk_r : im.M;
            p.erased_parent.assign(im.n_par, 0);
            for (uint32_t j = 0u; j < im.K; ++j) if (erased_mask[j] != 0u) p.erased_parent[j] = 1u;
            if (im.has_spillover) {
                for (uint32_t j = 0u; j < im.spill; ++j) {
                    if (erased_mask[im.K + im.bulk_r + j] != 0u) p.erased_parent[im.K + j] = 1u;
                }
                for (uint32_t i = im.K + im.spill; i < P; ++i) p.erased_parent[i] = 1u;
                for (uint32_t r = 0u; r < im.bulk_r; ++r) {
                    if (erased_mask[im.K + r] != 0u) p.erased_parent[P + r] = 1u;
                }
            } else {
                for (uint32_t r = 0u; r < im.M; ++r) {
                    if (erased_mask[im.K + r] != 0u) p.erased_parent[P + r] = 1u;
                }
                for (uint32_t i = P + im.M; i < im.n_par; ++i) p.erased_parent[i] = 1u;
            }
            im.eval_locator_logs(p.erased_parent.data(), loc_logs.data(),
                                 plan_poly_scratch.data(), plan_poly_scratch.size());

            p.surv_lam_tw.resize(im.n_par);
            p.blk0_in_lim = 0;
            p.blk0_data_out_lim = 0;
            p.low_erased_data_items.reserve(e_d);
            for (uint32_t j = 0u; j < im.K; ++j) {
                if (p.erased_parent[j] == 0u) {
                    p.surv_lam_tw[j] =
                        im.make_tower_twiddle_fast(im.log_exp->exp_tbl[loc_logs[j]]);
                    p.blk0_in_lim = j + 1u;
                } else {
                    p.blk0_data_out_lim = j + 1u;
                    const uint16_t inv_ld = im.log_exp->exp_tbl[kModulus16 - loc_logs[j]];
                    p.low_erased_data_items.push_back(Regime2BTowerLCH::Impl::ErasedItem{
                        j, j, im.make_tower_twiddle_fast(inv_ld)});
                }
            }
            if (im.has_spillover) {
                for (uint32_t j = 0u; j < im.spill; ++j) {
                    const uint32_t coord = im.K + j;
                    if (p.erased_parent[coord] == 0u) {
                        p.surv_lam_tw[coord] =
                            im.make_tower_twiddle_fast(im.log_exp->exp_tbl[loc_logs[coord]]);
                        p.blk0_in_lim = coord + 1u;
                    } else {
                        const uint16_t inv_ld = im.log_exp->exp_tbl[kModulus16 - loc_logs[coord]];
                        p.low_erased_b0_extra_items.push_back(Regime2BTowerLCH::Impl::ErasedItem{
                            coord, im.K + im.bulk_r + j, im.make_tower_twiddle_fast(inv_ld)});
                    }
                }
                for (uint32_t i = im.K + im.spill; i < P; ++i) {
                    const uint16_t inv_ld = im.log_exp->exp_tbl[kModulus16 - loc_logs[i]];
                    p.low_erased_b0_extra_items.push_back(Regime2BTowerLCH::Impl::ErasedItem{
                        i, UINT32_MAX, im.make_tower_twiddle_fast(inv_ld)});
                }
            }
            const uint16_t c_k = im.c[im.block_dim];
            p.low_pblks.resize(num_blocks);
            p.low_pblks[0] =
                Regime2BTowerLCH::Impl::LowParBlockMeta{0u, 0u, 0u, 0u, 0u, TowerTwiddle{}};
            p.last_dirty_par_blk = 0u;
            for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                auto& pb = p.low_pblks[blk];
                pb = Regime2BTowerLCH::Impl::LowParBlockMeta{
                    blk * P, 0u, 0u, static_cast<uint32_t>(p.low_erased_par_items.size()), 0u,
                    TowerTwiddle{}};
                if (pb.off >= P + mapped_bulk) continue;
                const uint32_t take = std::min(P, (P + mapped_bulk) - pb.off);
                for (uint32_t i = 0u; i < take; ++i) {
                    const uint32_t coord = pb.off + i;
                    if (p.erased_parent[coord] == 0u) {
                        p.surv_lam_tw[coord] =
                            im.make_tower_twiddle_fast(im.log_exp->exp_tbl[loc_logs[coord]]);
                        pb.in_lim = i + 1u;
                    } else {
                        pb.erased_out_lim = i + 1u;
                        p.low_erased_par_items.push_back(Regime2BTowerLCH::Impl::ErasedItem{
                            i, im.K + (coord - P), TowerTwiddle{1, 0, 1, TwiddleKind::One}});
                        ++pb.item_count;
                    }
                }
                if (pb.erased_out_lim > 0u) p.last_dirty_par_blk = blk;
                if (pb.in_lim > 0u) {
                    const uint16_t s_shift = im.eval_s(im.block_dim, im.subspace_pt[pb.off]);
                    const uint16_t factor = tower_div(c_k, s_shift, im.alpha);
                    pb.factor_tw = im.make_tower_twiddle_fast(factor);
                }
            }
            return handle;
        }

        // MidRateFull
        p.erased_parent.assign(im.n_par, 0);
        for (uint32_t i = 0; i < im.N; ++i) if (erased_mask[i] != 0u) p.erased_parent[i] = 1;
        for (uint32_t i = im.N; i < im.n_par; ++i) p.erased_parent[i] = 1;
        im.eval_locator_logs(p.erased_parent.data(), loc_logs.data(),
                             plan_poly_scratch.data(), plan_poly_scratch.size());

        p.surv_lam_tw.resize(im.N);
        p.mid_in_lim = 0;
        p.mid_out_lim_data = 0;
        p.mid_out_lim_all = 0;
        p.mid_items_data.reserve(e_d);
        p.mid_items_all.reserve(e_d + e_p);
        for (uint32_t i = 0; i < im.N; ++i) {
            if (p.erased_parent[i] == 0) {
                p.surv_lam_tw[i] = im.make_tower_twiddle_fast(im.log_exp->exp_tbl[loc_logs[i]]);
                p.mid_in_lim = i + 1u;
            } else {
                const uint16_t inv_ld = im.log_exp->exp_tbl[kModulus16 - loc_logs[i]];
                const Regime2BTowerLCH::Impl::ErasedItem item{
                    i, i, im.make_tower_twiddle_fast(inv_ld)};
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

    // ========================================================================
    // Regime2BTowerLCH Prepared Repair Plan Vtable (POLISH-05 / 7.5a / ALGO)
    // ========================================================================

    struct PreparedRepairPayload final : IPreparedRepairPayload {
        Regime2BTowerLCH::DecodePlanHandle handle;
    };

    static size_t repair_workspace_bytes(const IErasureCodec* /*codec*/,
                                         const void* ctx,
                                         const PreparedRepairPlan& plan,
                                         size_t shard_bytes) noexcept {
        const auto* im = static_cast<const Regime2BTowerLCH::Impl*>(ctx);
        const auto* pay = plan.payload_as<PreparedRepairPayload>();
        if (im && im->M > 0u && (shard_bytes & size_t{1u}) != 0u) return kWorkspaceOverflow;
        if (!im || !pay || !pay->handle.impl || shard_bytes == 0u) return 0u;
        const auto& p = *pay->handle.impl;
        const DecodeMode mode = plan.desc.decode_mode;
        if (p.erased_data_cnt + p.erased_par_cnt == 0u) return 0u;
        if (p.erased_data_cnt == 0u && mode == DecodeMode::RecoverDataOnly) return 0u;
        if (p.use_single_xor || (im->profile == LCHProfile::HighRate && im->M == 1u)) return 0u;
        if (p.use_quotient_bary &&
            (mode == DecodeMode::RecoverDataOnly || p.erased_par_cnt == 0u ||
             !p.quot_view.needs_parity_reencode)) {
            return 0u;
        }
        if (p.use_direct_bary && (mode == DecodeMode::RecoverDataOnly || p.erased_par_cnt == 0u)) {
            return 0u;
        }
        return im->required_workspace_bytes(shard_bytes);
    }

    static CodecStatus repair_prepare(const IErasureCodec* codec,
                                      const void* ctx,
                                      const uint8_t* erased_mask,
                                      DecodeMode mode,
                                      PreparedRepairPlan& out_plan) {
        const auto* im = static_cast<const Regime2BTowerLCH::Impl*>(ctx);
        if (!im) return CodecStatus::InternalError;
        const CodecStatus st = build_repair_descriptor(
            im->K, im->M, 16u, 64u, im->use_planar, erased_mask, mode, out_plan.desc);
        if (st != CodecStatus::Ok) return st;

        out_plan.owner_codec = static_cast<const void*>(codec);
        out_plan.codec_tag = static_cast<uint64_t>(codec->family());

        const bool rec_all = (mode == DecodeMode::RecoverAllErased);
        auto pay = std::make_shared<PreparedRepairPayload>();
        pay->handle = build_decode_plan(*im, out_plan.desc.erased_mask.data(), rec_all, rec_all);
        const auto& p = *pay->handle.impl;

        if (p.use_quotient_bary) {
            out_plan.desc.selected_survivor_indices.clear();
            out_plan.desc.selected_survivor_indices.reserve(
                p.quot_dirty_slots.size() + p.quot_clean_slots.size());
            out_plan.desc.selected_survivor_indices.insert(
                out_plan.desc.selected_survivor_indices.end(),
                p.quot_dirty_slots.begin(), p.quot_dirty_slots.end());
            out_plan.desc.selected_survivor_indices.insert(
                out_plan.desc.selected_survivor_indices.end(),
                p.quot_clean_slots.begin(), p.quot_clean_slots.end());
            std::sort(out_plan.desc.selected_survivor_indices.begin(),
                      out_plan.desc.selected_survivor_indices.end());
            out_plan.desc.selected_survivor_indices.erase(
                std::unique(out_plan.desc.selected_survivor_indices.begin(),
                            out_plan.desc.selected_survivor_indices.end()),
                out_plan.desc.selected_survivor_indices.end());
            out_plan.desc.survivor_count =
                static_cast<uint32_t>(out_plan.desc.selected_survivor_indices.size());
        }

        const uint32_t ed = out_plan.desc.erased_data_count;
        const uint32_t total_e = out_plan.desc.total_erased_count;
        if (total_e == 0u || (!rec_all && ed == 0u)) {
            out_plan.desc.strategy = RepairStrategy::ZeroLoss;
        } else if (p.use_single_xor || (im->profile == LCHProfile::HighRate && im->M == 1u)) {
            out_plan.desc.strategy = RepairStrategy::SingleXor;
        } else if (p.use_quotient_bary || p.use_direct_bary) {
            out_plan.desc.strategy = RepairStrategy::ScaledCauchy;
        } else if (ed > 0u && im->profile == LCHProfile::HighRate && p.single_erased_blk == 0u) {
            if (p.high_can_crop_bulk) {
                out_plan.desc.strategy = RepairStrategy::CroppedLch;
            } else if (p.high_q > 0u && p.high_q < im->block) {
                out_plan.desc.strategy = RepairStrategy::ReducedQuotientLch;
            } else {
                out_plan.desc.strategy = RepairStrategy::FullLch;
            }
        } else {
            out_plan.desc.strategy = RepairStrategy::FullLch;
        }

        size_t cbytes = 0u;
        if (p.use_quotient_bary) {
            cbytes = p.quot_byte_col4.size() + p.quot_tw_col4.size() * sizeof(TowerTwiddle);
        } else if (p.use_direct_bary) {
            for (uint32_t m = 0u; m < p.erased_data_cnt; ++m) {
                cbytes += p.bary_tw[m].size() * sizeof(TowerTwiddle);
            }
        } else {
            cbytes += p.erased_parent.size();
            cbytes += p.blk0_lam_tw.size() * sizeof(TowerTwiddle);
            cbytes += p.surv_lam_tw.size() * sizeof(TowerTwiddle);
            cbytes += p.high_blocks.size() * sizeof(Regime2BTowerLCH::Impl::HighBlockMeta);
            cbytes += (p.high_erased_items.size() + p.blk0_items_all.size() +
                       p.blk0_outside_all.size() + p.low_erased_data_items.size() +
                       p.low_erased_b0_extra_items.size() + p.low_erased_par_items.size() +
                       p.mid_items_all.size()) *
                      sizeof(Regime2BTowerLCH::Impl::ErasedItem);
            cbytes += p.low_pblks.size() * sizeof(Regime2BTowerLCH::Impl::LowParBlockMeta);
        }
        out_plan.desc.coeff_bytes = cbytes;
        out_plan.payload = std::move(pay);
        return CodecStatus::Ok;
    }

    static CodecStatus repair_execute(const IErasureCodec* codec,
                                      const void* ctx,
                                      const PreparedRepairPlan& plan,
                                      uint8_t* const* shards,
                                      size_t shard_bytes,
                                      CodecWorkspace& workspace,
                                      PinnedThreadPool* pool) {
        const auto* self = static_cast<const Regime2BTowerLCH*>(codec);
        const auto* im = static_cast<const Regime2BTowerLCH::Impl*>(ctx);
        const auto* pay = plan.payload_as<PreparedRepairPayload>();
        if (!self || !im || !pay || !pay->handle.impl || !shards || (shard_bytes & 1u) != 0u ||
            plan.desc.erased_mask.size() != im->N) {
            return CodecStatus::InvalidArguments;
        }
        const DecodeMode mode = plan.desc.decode_mode;
        const CodecStatus ptr_st = validate_decode_ptrs(
            shards, plan.desc.erased_mask.data(), im->N, im->K, shard_bytes, mode);
        if (ptr_st != CodecStatus::Ok) return ptr_st;

        const auto& p = *pay->handle.impl;
        if (p.erased_data_cnt + p.erased_par_cnt == 0u || shard_bytes == 0u) return CodecStatus::Ok;
        if (p.erased_data_cnt == 0u && mode == DecodeMode::RecoverDataOnly) return CodecStatus::Ok;
        if (p.use_single_xor || (im->profile == LCHProfile::HighRate && im->M == 1u)) {
            return im->exec_raid5_decode(shards, p.raid5_target, shard_bytes, pool);
        }
        if (p.use_quotient_bary &&
            (mode == DecodeMode::RecoverDataOnly || p.erased_par_cnt == 0u ||
             !p.quot_view.needs_parity_reencode)) {
            return im->exec_quotient_schedule(
                shards, plan.desc.erased_mask.data(), p.quot_view, p.erased_par_cnt, shard_bytes,
                workspace, pool, mode);
        }
        if (p.use_direct_bary && (mode == DecodeMode::RecoverDataOnly || p.erased_par_cnt == 0u)) {
            return im->exec_direct_bary_planned(
                shards, plan.desc.erased_mask.data(), p.bary_d_erased.data(),
                p.bary_surv_idx.data(), p.bary_tw.data(), p.erased_data_cnt, p.erased_par_cnt, shard_bytes,
                workspace, pool, mode);
        }
        return self->decode_with_plan(pay->handle, shards, plan.desc.erased_mask.data(),
                                      shard_bytes, workspace, pool, mode);
    }

    static constexpr RepairPlanVtable kRepairVtable = {
        &DecodePlanHandle::Impl::repair_workspace_bytes,
        &DecodePlanHandle::Impl::repair_prepare,
        &DecodePlanHandle::Impl::repair_execute,
    };
};

Regime2BTowerLCH::DecodePlanHandle::DecodePlanHandle() = default;
Regime2BTowerLCH::DecodePlanHandle::~DecodePlanHandle() = default;
Regime2BTowerLCH::DecodePlanHandle::DecodePlanHandle(DecodePlanHandle&&) noexcept = default;
Regime2BTowerLCH::DecodePlanHandle& Regime2BTowerLCH::DecodePlanHandle::operator=(
    DecodePlanHandle&&) noexcept = default;

// ============================================================================
// Public Regime2BTowerLCH Wrapper & Factory
// ============================================================================

Regime2BTowerLCH::Regime2BTowerLCH(const ScheduleConfig& config,
                                   bool use_nt_stores,
                                   LCHProfile force_profile)
    : cfg_(config), impl_(new (std::nothrow) Impl()) {
    if (!impl_) {
        oom_ = true;
        return;
    }
    if (config.N == 0 || config.K == 0 || config.K > config.N || config.N > kOrder16) {
        impl_.reset();
        return;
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
    // with dim > 0) flow into impl_->init() and fail closed (!init_valid()).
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

    if (!impl_->init(cfg_, use_nt_stores, force_profile)) {
        oom_ = impl_->oom;
        impl_.reset();
        return;
    }
    set_repair_plan_vtable(&DecodePlanHandle::Impl::kRepairVtable, impl_.get());
}

bool Regime2BTowerLCH::init_valid() const noexcept {
    return impl_ != nullptr;
}

Regime2BTowerLCH::~Regime2BTowerLCH() = default;

size_t Regime2BTowerLCH::workspace_bytes(size_t shard_bytes) const noexcept {
    if (!impl_) return kWorkspaceOverflow;
    return impl_->required_workspace_bytes(shard_bytes);
}

size_t Regime2BTowerLCH::verify_workspace_bytes(size_t shard_bytes) const noexcept {
    if (!impl_) return kWorkspaceOverflow;
    if (cfg_.M == 0u || shard_bytes == 0u) return 0u;
    if (impl_->profile == LCHProfile::HighRate && cfg_.M == 1u) return 0u;
    const size_t v_tile_cap = compute_verify_tile_cap(
        static_cast<size_t>(cfg_.M), size_t{64u}, static_cast<size_t>(impl_->block));
    const size_t v_tile = std::min(r2b16_phys_bytes64(shard_bytes), v_tile_cap);
    const size_t enc_ws = impl_->required_workspace_bytes(v_tile);
    if (enc_ws == kWorkspaceOverflow) return kWorkspaceOverflow;
    size_t aligned = 0u;
    if (!checked_align64_sz(enc_ws, aligned)) return kWorkspaceOverflow;
    return aligned;
}

CodecStatus Regime2BTowerLCH::encode(const uint8_t* const* data_shards,
                                     uint8_t* const* parity_shards,
                                     size_t shard_bytes,
                                     CodecWorkspace& workspace,
                                     PinnedThreadPool* pool) const {
    if (!impl_) return CodecStatus::InvalidArguments;
    if ((shard_bytes & 1u) != 0u) return CodecStatus::InvalidArguments;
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

CodecStatus Regime2BTowerLCH::encode_prevalidated(const uint8_t* const* data_u8,
                                                  const void* const* data_vp,
                                                  uint8_t* const* par_u8,
                                                  void* const* par_vp,
                                                  size_t shard_bytes,
                                                  CodecWorkspace& workspace,
                                                  PinnedThreadPool* pool) const {
    if (!impl_) return CodecStatus::InvalidArguments;
    if ((shard_bytes & 1u) != 0u) return CodecStatus::InvalidArguments;
    if (cfg_.M == 0u || shard_bytes == 0u) return CodecStatus::Ok;
    if ((!data_u8 && !data_vp) || (!par_u8 && !par_vp)) return CodecStatus::UnsupportedConfig;
    uint8_t* stack_par[16];
    uint8_t* const* p_ptrs = par_u8;
    size_t reserved_ws_prefix = 0u;
    if (!p_ptrs) {
        if (cfg_.M > 64u) return CodecStatus::UnsupportedConfig;
        if (cfg_.M <= 16u) {
            for (uint32_t r = 0u; r < cfg_.M; ++r) stack_par[r] = static_cast<uint8_t*>(par_vp[r]);
            p_ptrs = stack_par;
        } else {
            const size_t min_ws = impl_->metadata_scratch_bytes() + impl_->slab_rows() * size_t{64u};
            if (workspace.capacity_bytes() < min_ws) return CodecStatus::WorkspaceTooSmall;
            if (!workspace.data() || ((reinterpret_cast<uintptr_t>(workspace.data()) & uintptr_t{63u}) != 0u)) return CodecStatus::UnalignedBuffer;
            CheckedWorkspaceLayout mlay(workspace.data(), impl_->metadata_scratch_bytes());
            uint8_t** ws_par = mlay.alloc_array<uint8_t*>(cfg_.M);
            if (mlay.overflow || !ws_par) return CodecStatus::WorkspaceTooSmall;
            for (uint32_t r = 0u; r < cfg_.M; ++r) ws_par[r] = static_cast<uint8_t*>(par_vp[r]);
            p_ptrs = ws_par;
            reserved_ws_prefix = mlay.offset;
        }
    }
    const R2bPtrSlice d_slice{data_u8, data_u8 ? nullptr : data_vp};
    return impl_->encode_internal(d_slice, 0u, p_ptrs, nullptr, shard_bytes, workspace, pool,
                                  /*allow_nt=*/true, reserved_ws_prefix);
}

CodecStatus Regime2BTowerLCH::decode(uint8_t* const* shards,
                                     const uint8_t* erased_mask,
                                     size_t shard_bytes,
                                     CodecWorkspace& workspace,
                                     PinnedThreadPool* pool,
                                     DecodeMode mode) const {
    if (!impl_) return CodecStatus::InvalidArguments;
    if ((shard_bytes & 1u) != 0u || !shards || !erased_mask) {
        return CodecStatus::InvalidArguments;
    }
    const CodecStatus ptr_st =
        DecodePlanHandle::Impl::validate_decode_ptrs(shards, erased_mask, cfg_.N, cfg_.K, shard_bytes, mode);
    if (ptr_st != CodecStatus::Ok) {
        return ptr_st;
    }
    return impl_->decode_internal(shards, erased_mask, shard_bytes, workspace, pool, mode);
}

ShardECWireDescriptor Regime2BTowerLCH::describe_shard_ec() const noexcept {
    ShardECWireDescriptor d{};
    d.family = ShardECFamily::PhiLCH16;
    if (!impl_) return d;
    d.supports_verify = (cfg_.M > 0u);
    d.supports_correct = (cfg_.M > 0u);
    d.field_bits = 16u;
    d.sym_bytes = 2u;
    d.packet_bytes = 64u;
    d.planar_altmap = impl_->use_planar;
    d.tower_alpha = impl_->alpha;
    d.K = cfg_.K;
    d.R = cfg_.M;
    d.N = cfg_.N;
    d.T = impl_->block;
    d.n_par = impl_->n_par;
    d.eff_cap = kOrder16;
    d.bulk_k = impl_->bulk_k;
    d.bulk_r = impl_->bulk_r;
    d.spill_count = impl_->spill;
    d.is_highrate = (impl_->profile == LCHProfile::HighRate);
    d.is_midrate_full = (impl_->profile == LCHProfile::MidRateFull);
    d.has_spillover = impl_->has_spillover;
    d.has_zero_punctured = impl_->has_zero_punctured();
    d.use_minilch = (impl_->spill_mode == SpilloverMode::MiniLCH);
    d.is_raid5 = (impl_->profile == LCHProfile::HighRate && cfg_.M == 1u);

    bool is_std = (impl_->gamma == 0u);
    for (uint32_t j = 0u; j < 8u; ++j) {
        if (impl_->basis_v[j] != kCantor8[j] ||
            impl_->basis_v[8u + j] != (static_cast<uint16_t>(kCantor8[j]) << 8u)) {
            is_std = false;
            break;
        }
    }
    d.use_standard_cantor = is_std;
    d.gamma = impl_->gamma;
    d.has_gl8_conj = impl_->has_gl8_conj;
    d.max_threads = impl_->num_threads_hint;
    d.hw_ccds = impl_->hw_num_ccds;
    d.spill_mini_lam_surv_16_tw =
        impl_->spill_mini_lam_surv_tw.empty() ? nullptr : impl_->spill_mini_lam_surv_tw.data();
    d.spill_mini_inv_lam_d_16_tw =
        impl_->spill_mini_inv_lam_d_tw.empty() ? nullptr : impl_->spill_mini_inv_lam_d_tw.data();
    return d;
}

CodecStatus Regime2BTowerLCH::verify_fused(const void* const* original_data,
                                           const void* const* recovery_data,
                                           size_t shard_bytes,
                                           CodecWorkspace& workspace,
                                           bool& out_match,
                                           PinnedThreadPool* pool,
                                           bool prevalidated) const {
    out_match = false;
    if (!impl_) return CodecStatus::InvalidArguments;
    if ((shard_bytes & 1u) != 0u || !original_data || !recovery_data) {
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
    return impl_->verify_fused_internal(original_data, recovery_data, shard_bytes, workspace,
                                        out_match, pool);
}

CodecStatus Regime2BTowerLCH::encode_slice_zero_null(const void* const* data_shards,
                                                     size_t byte_offset,
                                                     uint8_t* const* parity_out,
                                                     size_t slice_bytes,
                                                     CodecWorkspace& workspace,
                                                     PinnedThreadPool* pool) const {
    if (!impl_) return CodecStatus::InvalidArguments;
    size_t slice_end = 0u;
    if ((byte_offset & 63u) != 0u || (slice_bytes & 1u) != 0u ||
        !checked_add_sz(byte_offset, slice_bytes, slice_end)) {
        return CodecStatus::InvalidArguments;
    }
    if (cfg_.M == 0u || slice_bytes == 0u) return CodecStatus::Ok;
    if (!data_shards || !parity_out) return CodecStatus::InvalidArguments;
    for (uint32_t r = 0u; r < cfg_.M; ++r) {
        if (!parity_out[r]) return CodecStatus::InvalidArguments;
    }
    return impl_->encode_internal(R2bPtrSlice{nullptr, data_shards, 0u}, byte_offset, parity_out,
                                  nullptr, slice_bytes, workspace, pool, /*allow_nt=*/false);
}

bool Regime2BTowerLCH::lch_block_fft(uint8_t* slab,
                                     uint32_t block_idx,
                                     size_t stride,
                                     bool inverse,
                                     PinnedThreadPool* pool) const noexcept {
    if (!impl_) return false;
    if (!slab || (stride & 63u) != 0u || !impl_->use_planar || impl_->has_gl8_conj) return false;
    const uint32_t T = impl_->block;
    if (static_cast<uint64_t>(block_idx) * static_cast<uint64_t>(T) >= impl_->n_par) return false;
    if (T <= 1u || stride == 0u) return true;
    const uint32_t shift = block_idx * T;
    const uint64_t slab_bytes = static_cast<uint64_t>(T) * static_cast<uint64_t>(stride);
    const uint64_t min_par =
        pool ? std::max<uint64_t>(uint64_t{512u} * 1024u,
                                  uint64_t{16u} * 1024u * static_cast<uint64_t>(pool->num_threads()))
             : uint64_t{0u};
    if (!pool || pool->num_threads() <= 1u || impl_->strategy == ParallelStrategy::SingleThread ||
        T < 16u || slab_bytes < min_par) {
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

bool Regime2BTowerLCH::lch_subblock_fft(uint8_t* slab,
                                        uint32_t sub_size,
                                        uint32_t shift,
                                        size_t stride,
                                        bool inverse) const noexcept {
    if (!impl_) return false;
    if (!slab || (stride & 63u) != 0u || !impl_->use_planar || impl_->has_gl8_conj) return false;
    const uint32_t T = impl_->block;
    if (sub_size == 0u || (sub_size & (sub_size - 1u)) != 0u || sub_size > T ||
        (shift & (sub_size - 1u)) != 0u ||
        static_cast<uint64_t>(shift) + static_cast<uint64_t>(sub_size) > impl_->n_par) {
        return false;
    }
    if (sub_size <= 1u || stride == 0u) return true;
    return inverse ? impl_->ifft_slab(slab, sub_size, shift, stride, sub_size, 0u, 1u, nullptr)
                   : impl_->fft_slab(slab, sub_size, shift, stride, sub_size, 0u, 1u, nullptr);
}

bool Regime2BTowerLCH::lch_formal_deriv(uint8_t* slab,
                                        size_t stride,
                                        PinnedThreadPool* pool) const noexcept {
    if (!impl_) return false;
    if (!slab || (stride & 63u) != 0u || !impl_->use_planar || impl_->has_gl8_conj) return false;
    const uint32_t T = impl_->block;
    if (stride == 0u) return true;
    if (T <= 1u) {
        std::memset(slab, 0, stride);
        return true;
    }
    const uint64_t slab_bytes = static_cast<uint64_t>(T) * static_cast<uint64_t>(stride);
    const uint64_t min_par =
        pool ? std::max<uint64_t>(uint64_t{512u} * 1024u,
                                  uint64_t{16u} * 1024u * static_cast<uint64_t>(pool->num_threads()))
             : uint64_t{0u};
    if (!pool || pool->num_threads() <= 1u || impl_->strategy == ParallelStrategy::SingleThread ||
        T < 16u || slab_bytes < min_par) {
        return formal_deriv_parallel_r2b(slab, T, stride, impl_->all_unit_deriv,
                                         impl_->deriv_tw.data(), 0u, 1u, nullptr);
    }
    return pool->dispatch_butterfly_parallel([&](const ThreadContext& ctx) noexcept {
        (void)formal_deriv_parallel_r2b(slab, T, stride, impl_->all_unit_deriv,
                                        impl_->deriv_tw.data(), ctx.global_tid, ctx.num_threads,
                                        ctx.global_barrier);
    });
}

Regime2BTowerLCH::DecodePlanHandle Regime2BTowerLCH::create_decode_plan(
    const uint8_t* erased_mask) const {
    if (!impl_ || !erased_mask) {
        return DecodePlanHandle{};
    }
    return DecodePlanHandle::Impl::build_decode_plan(*impl_, erased_mask, /*rec_all_hint=*/true);
}

namespace {

template <typename ImplT, typename PlanT>
CHEETAH_NOINLINE CodecStatus r2b_decode_plan_highrate(const ImplT* im,
                                                      const PlanT& p,
                                                      uint8_t* const* shards,
                                                      const uint8_t* erased_mask,
                                                      size_t shard_bytes,
                                                      CodecWorkspace& workspace,
                                                      PinnedThreadPool* pool,
                                                      DecodeMode mode) {
    const auto& b0_in =
        (mode == DecodeMode::RecoverDataOnly) ? p.blk0_items_data : p.blk0_items_all;
    const uint32_t b0_in_lim =
        (mode == DecodeMode::RecoverDataOnly) ? p.blk0_out_lim_data : p.blk0_out_lim_all;
    const auto& b0_out =
        (mode == DecodeMode::RecoverDataOnly) ? p.blk0_outside_data : p.blk0_outside_all;
    const uint32_t b0_out_lim = (mode == DecodeMode::RecoverDataOnly)
                                    ? p.blk0_outside_out_lim_data
                                    : p.blk0_outside_out_lim_all;
    typename ImplT::R2bHighAlg5Setup s{
        p.erased_parent.data(),
        p.blk0_lam_tw.data(),
        p.high_blocks.data(),
        p.high_erased_items.empty() ? nullptr : p.high_erased_items.data(),
        b0_in.empty() ? nullptr : b0_in.data(),
        b0_out.empty() ? nullptr : b0_out.data(),
        p.high_q,
        p.high_q_dim,
        p.high_v,
        p.blk0_active_lim,
        p.last_erased_blk,
        static_cast<uint32_t>(b0_in.size()),
        b0_in_lim,
        static_cast<uint32_t>(b0_out.size()),
        b0_out_lim,
        {p.out_par_idx[0], p.out_par_idx[1], p.out_par_idx[2], p.out_par_idx[3]},
        p.ep_out_bary,
        p.high_can_crop_bulk
    };
    return im->exec_high_alg5(shards, erased_mask, s, p.erased_par_cnt, shard_bytes, workspace,
                              pool, mode);
}

template <typename ImplT, typename PlanT>
CHEETAH_NOINLINE CodecStatus r2b_decode_plan_lowrate(const ImplT* im,
                                                     const PlanT& p,
                                                     uint8_t* const* shards,
                                                     size_t shard_bytes,
                                                     CodecWorkspace& workspace,
                                                     PinnedThreadPool* pool,
                                                     DecodeMode mode) {
    const typename ImplT::R2bLowAlg4Setup s{
        p.erased_parent.data(),
        p.surv_lam_tw.data(),
        p.low_erased_data_items.data(),
        p.low_erased_b0_extra_items.data(),
        p.low_pblks.data(),
        p.low_erased_par_items.data(),
        static_cast<uint32_t>(p.low_erased_data_items.size()),
        static_cast<uint32_t>(p.low_erased_b0_extra_items.size()),
        p.last_dirty_par_blk,
        p.blk0_in_lim,
        p.blk0_data_out_lim
    };
    return im->exec_low_alg4(shards, s, p.erased_par_cnt, shard_bytes, workspace, pool, mode);
}

template <class ImplT, class PlanImplT>
static CHEETAH_NOINLINE CodecStatus preflight_r2b_decode_plan(
    const ImplT* impl,
    const ScheduleConfig& cfg,
    const PlanImplT* p_ptr,
    uint8_t* const* shards,
    const uint8_t* erased_mask,
    size_t shard_bytes,
    const CodecWorkspace& workspace,
    DecodeMode mode,
    bool& out_done) noexcept {
    out_done = false;
    if ((shard_bytes & 1u) != 0u || !shards || !erased_mask || !p_ptr) {
        return CodecStatus::InvalidArguments;
    }
    const CodecStatus ptr_st =
        PlanImplT::validate_decode_ptrs(shards, erased_mask, cfg.N, cfg.K, shard_bytes, mode);
    if (ptr_st != CodecStatus::Ok) return ptr_st;
    const auto& p = *p_ptr;
    if (p.owner != impl || p.expected_erased.size() != cfg.N ||
        !PlanImplT::mask_matches(erased_mask, p.expected_erased.data(), cfg.N)) {
        return CodecStatus::InvalidArguments;
    }
    if (p.erased_data_cnt + p.erased_par_cnt > cfg.M) return CodecStatus::TooManyErasures;
    if (p.erased_data_cnt + p.erased_par_cnt == 0u || shard_bytes == 0u ||
        (p.erased_data_cnt == 0u && mode == DecodeMode::RecoverDataOnly)) {
        out_done = true;
        return CodecStatus::Ok;
    }
    if (impl->profile == LCHProfile::HighRate && impl->M == 1u) {
        return CodecStatus::Ok;
    }
    const size_t meta_bytes = impl->metadata_scratch_bytes();
    if (workspace.capacity_bytes() < meta_bytes + impl->slab_bytes_for_tile(64u)) {
        return CodecStatus::WorkspaceTooSmall;
    }
    if (workspace.data() == nullptr ||
        (reinterpret_cast<uintptr_t>(workspace.data()) & size_t{63u}) != 0u) {
        return CodecStatus::UnalignedBuffer;
    }
    return CodecStatus::Ok;
}

}  // namespace

CodecStatus Regime2BTowerLCH::decode_with_plan(const DecodePlanHandle& plan,
                                               uint8_t* const* shards,
                                               const uint8_t* erased_mask,
                                               size_t shard_bytes,
                                               CodecWorkspace& workspace,
                                               PinnedThreadPool* pool,
                                               DecodeMode mode) const {
    if (!impl_) return CodecStatus::InvalidArguments;
    bool done_early = false;
    if (const CodecStatus pst = preflight_r2b_decode_plan(
            impl_.get(), cfg_, plan.impl.get(), shards, erased_mask, shard_bytes, workspace, mode, done_early);
        pst != CodecStatus::Ok || done_early) {
        return pst;
    }
    const auto& p = *plan.impl;
    if (impl_->profile == LCHProfile::HighRate && impl_->M == 1u) {
        return impl_->exec_raid5_decode(shards, p.raid5_target, shard_bytes, pool);
    }
    if (p.use_single_xor) {
        return impl_->exec_raid5_decode(shards, p.raid5_target, shard_bytes, pool);
    }
    if (p.erased_data_cnt == 0u) {
        return impl_->encode_internal(shards, shards + cfg_.K, erased_mask + cfg_.K, shard_bytes,
                                      workspace, pool);
    }

    if (p.use_quotient_bary) {
        return impl_->exec_quotient_schedule(
            shards, erased_mask, p.quot_view, p.erased_par_cnt, shard_bytes, workspace, pool, mode);
    }
    if (p.use_direct_bary) {
        return impl_->exec_direct_bary_planned(
            shards, erased_mask, p.bary_d_erased.data(), p.bary_surv_idx.data(), p.bary_tw.data(),
            p.erased_data_cnt, p.erased_par_cnt, shard_bytes, workspace, pool, mode);
    }
    if (p.single_erased_blk != 0u) {
        return impl_->exec_high_single_block(shards, erased_mask, p.single_erased_blk,
                                             p.single_erased_out_lim, shard_bytes, workspace, pool);
    }
    if (p.clean_low_blk != 0u) {
        return impl_->exec_low_clean_block(shards, erased_mask, p.clean_low_blk, shard_bytes,
                                           workspace, pool, mode);
    }
    if (impl_->profile == LCHProfile::HighRate) {
        return r2b_decode_plan_highrate(impl_.get(), p, shards, erased_mask, shard_bytes, workspace,
                                        pool, mode);
    }
    if (impl_->profile == LCHProfile::LowRate) {
        return r2b_decode_plan_lowrate(impl_.get(), p, shards, shard_bytes, workspace, pool, mode);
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
    if (!impl_) return pts;
    pts.reserve(cfg_.N);
    if (cfg_.M == 0 || impl_->profile == LCHProfile::MidRateFull) {
        for (uint32_t i = 0; i < cfg_.N; ++i) pts.push_back(impl_->omega_pt[i]);
    } else {
        for (uint32_t s = 0; s < cfg_.N; ++s) {
            pts.push_back(impl_->omega_pt[impl_->coord_of_shard(s)]);
        }
    }
    return pts;
}

LCHProfile Regime2BTowerLCH::profile() const noexcept { return impl_ ? impl_->profile : LCHProfile::HighRate; }

bool Regime2BTowerLCH::is_unshortened() const noexcept {
    if (!impl_) return false;
    if (cfg_.M == 0 || impl_->profile == LCHProfile::MidRateFull) return true;
    if (impl_->profile == LCHProfile::HighRate) {
        return impl_->has_spillover ? (cfg_.N == impl_->n_par)
                                    : ((impl_->block + cfg_.K) == impl_->n_par);
    }
    return impl_->has_spillover ? true : (cfg_.K == impl_->block);
}

uint32_t Regime2BTowerLCH::parent_size() const noexcept { return impl_ ? impl_->n_par : 0u; }
uint32_t Regime2BTowerLCH::block_size() const noexcept { return impl_ ? impl_->block : 0u; }
uint32_t Regime2BTowerLCH::subfield_stage_count() const noexcept {
    return impl_ ? impl_->full_subfield_stages : 0u;
}
bool Regime2BTowerLCH::use_nt_stores() const noexcept { return impl_ ? impl_->use_nt_stores : false; }

#if defined(CHEETAH_INSTANTIATE_AVX512_GFNI)
}  // namespace avx512_backend

std::unique_ptr<IErasureCodec> make_regime2b_codec_avx512(const ScheduleConfig& config, bool* out_oom) {
    if (out_oom) *out_oom = false;
    std::unique_ptr<avx512_backend::Regime2BTowerLCH> c(
        new (std::nothrow) avx512_backend::Regime2BTowerLCH(config));
    if (!c) {
        if (out_oom) *out_oom = true;
        return nullptr;
    }
    if (!c->init_valid()) {
        if (out_oom && c->init_oom()) *out_oom = true;
        return nullptr;
    }
    return c;
}
#else
std::unique_ptr<IErasureCodec> make_regime2b_codec(const ScheduleConfig& config, bool* out_oom) {
    if (out_oom) *out_oom = false;
    std::unique_ptr<Regime2BTowerLCH> c(new (std::nothrow) Regime2BTowerLCH(config));
    if (!c) {
        if (out_oom) *out_oom = true;
        return nullptr;
    }
    if (!c->init_valid()) {
        if (out_oom && c->init_oom()) *out_oom = true;
        return nullptr;
    }
    return c;
}
#endif

}  // namespace cheetah_core

#endif  // defined(__x86_64__) || defined(_M_X64)
