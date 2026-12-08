#if defined(__x86_64__) || defined(_M_X64)

#include "core/regime0_direct.hpp"
#include "regime0_kernels_gfni.hpp"
#include "shard_ec/shard_ec_kernels.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace cheetah_core {

#if defined(CHEETAH_INSTANTIATE_AVX512_GFNI)
namespace r0_kns = cheetah_core::r0_avx512_gfni;
# define CHEETAH_R0_SEC_KERNELS() cheetah_core::shard_ec::get_shard_ec_kernels_avx512_gfni()
#else
namespace r0_kns = cheetah_core::r0_gfni;
# define CHEETAH_R0_SEC_KERNELS() cheetah_core::shard_ec::get_shard_ec_kernels_gfni()
#endif

using r0_kns::copy_shard_avx2;
using r0_kns::gf256_matmul_dispatch_range;
using r0_kns::gf65536_matmul_dispatch_range;
using r0_kns::raid5_xor_stripe;
using r0_kns::raid6_pq_stripe;
using r0_kns::raid6_solve_two_data_inplace_gfni;

namespace {

// Zero-allocation Gauss-Jordan inversion over GF(2^8).
// Overwrites `mat` in place; writes inverse into `inv`.
CHEETAH_NOINLINE_NOVEC bool gf256_invert_matrix_ws(
    uint8_t* mat,
    uint8_t* inv,
    uint32_t dim) noexcept {
    std::memset(inv, 0, static_cast<size_t>(dim) * dim);
    for (uint32_t i = 0; i < dim; ++i) {
        inv[static_cast<size_t>(i) * dim + i] = 1u;
    }
    for (uint32_t col = 0; col < dim; ++col) {
        uint32_t pivot = col;
        while (pivot < dim && mat[static_cast<size_t>(pivot) * dim + col] == 0u) {
            ++pivot;
        }
        if (pivot == dim) return false;
        if (pivot != col) {
            uint8_t* r_col = mat + static_cast<size_t>(col) * dim;
            uint8_t* r_piv = mat + static_cast<size_t>(pivot) * dim;
            uint8_t* i_col = inv + static_cast<size_t>(col) * dim;
            uint8_t* i_piv = inv + static_cast<size_t>(pivot) * dim;
            for (uint32_t j = 0; j < dim; ++j) {
                std::swap(r_col[j], r_piv[j]);
                std::swap(i_col[j], i_piv[j]);
            }
        }
        const uint8_t inv_piv = gf256_inv(mat[static_cast<size_t>(col) * dim + col]);
        uint8_t* r_col = mat + static_cast<size_t>(col) * dim;
        uint8_t* i_col = inv + static_cast<size_t>(col) * dim;
        for (uint32_t j = 0; j < dim; ++j) {
            r_col[j] = gf256_mul(r_col[j], inv_piv);
            i_col[j] = gf256_mul(i_col[j], inv_piv);
        }
        for (uint32_t row = 0; row < dim; ++row) {
            if (row == col) continue;
            uint8_t* r_row = mat + static_cast<size_t>(row) * dim;
            const uint8_t factor = r_row[col];
            if (factor == 0u) continue;
            uint8_t* i_row = inv + static_cast<size_t>(row) * dim;
            for (uint32_t j = 0; j < dim; ++j) {
                r_row[j] ^= gf256_mul(factor, r_col[j]);
                i_row[j] ^= gf256_mul(factor, i_col[j]);
            }
        }
    }
    return true;
}

// Zero-allocation Gauss-Jordan inversion over GF(2^16) quadratic tower.
// Overwrites `mat` in place; writes inverse into `inv`.
CHEETAH_NOINLINE_NOVEC bool gf65536_invert_matrix_ws(
    uint16_t* mat,
    uint16_t* inv,
    uint32_t dim,
    uint8_t alpha) noexcept {
    std::memset(inv, 0, static_cast<size_t>(dim) * dim * sizeof(uint16_t));
    for (uint32_t i = 0; i < dim; ++i) {
        inv[static_cast<size_t>(i) * dim + i] = 1u;
    }
    for (uint32_t col = 0; col < dim; ++col) {
        uint32_t pivot = col;
        while (pivot < dim && mat[static_cast<size_t>(pivot) * dim + col] == 0u) {
            ++pivot;
        }
        if (pivot == dim) return false;
        if (pivot != col) {
            uint16_t* r_col = mat + static_cast<size_t>(col) * dim;
            uint16_t* r_piv = mat + static_cast<size_t>(pivot) * dim;
            uint16_t* i_col = inv + static_cast<size_t>(col) * dim;
            uint16_t* i_piv = inv + static_cast<size_t>(pivot) * dim;
            for (uint32_t j = 0; j < dim; ++j) {
                std::swap(r_col[j], r_piv[j]);
                std::swap(i_col[j], i_piv[j]);
            }
        }
        const uint16_t inv_piv = tower_inv(mat[static_cast<size_t>(col) * dim + col], alpha);
        uint16_t* r_col = mat + static_cast<size_t>(col) * dim;
        uint16_t* i_col = inv + static_cast<size_t>(col) * dim;
        for (uint32_t j = 0; j < dim; ++j) {
            r_col[j] = tower_mul(r_col[j], inv_piv, alpha);
            i_col[j] = tower_mul(i_col[j], inv_piv, alpha);
        }
        for (uint32_t row = 0; row < dim; ++row) {
            if (row == col) continue;
            uint16_t* r_row = mat + static_cast<size_t>(row) * dim;
            const uint16_t factor = r_row[col];
            if (factor == 0u) continue;
            uint16_t* i_row = inv + static_cast<size_t>(row) * dim;
            for (uint32_t j = 0; j < dim; ++j) {
                r_row[j] ^= tower_mul(factor, r_col[j], alpha);
                i_row[j] ^= tower_mul(factor, i_col[j], alpha);
            }
        }
    }
    return true;
}

constexpr size_t kDefaultChunkBytes = 4096;
constexpr uint32_t kSourceBatch = 32;

struct alignas(64) CacheLine64 {
    uint8_t bytes[64];
};

inline bool is_aligned64_ptr(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & size_t{63u}) == 0u;
}

inline size_t clamp_chunk_bytes(size_t req) noexcept {
    size_t c = (req == 0) ? kDefaultChunkBytes : req;
    c = (c + 63u) & ~size_t(63u);
    return std::max<size_t>(64u, c);
}

constexpr uint32_t kDirectGF16VerifyStackMaxK = 1024u;

// Compute active Direct worker count strictly in uint64_t (>= 128 KiB work/thread,
// accounting for recovery-row passes `num_dst` so high-M shapes like K=64, M=128, S=2048
// never stall at 1T; capped to one CCD when work < 2 MiB; never wraps).
inline uint32_t compute_direct_active_threads(uint32_t K,
                                              size_t shard_bytes,
                                              PinnedThreadPool* pool,
                                              uint32_t num_dst = 1u) noexcept {
    if (!pool || pool->num_threads() <= 1u) return 1u;
    const uint32_t pool_t = pool->num_threads();
    const uint64_t k_sz = std::max<uint64_t>(uint64_t{1u}, static_cast<uint64_t>(K));
    const uint64_t m_sz = std::max<uint64_t>(uint64_t{1u}, static_cast<uint64_t>(num_dst));
    const uint64_t row_passes = (m_sz <= 4ull) ? 1ull : ((m_sz + 3ull) / 4ull);
    const uint64_t s64 = static_cast<uint64_t>(shard_bytes);
    auto sat_mul = [](uint64_t a, uint64_t b) noexcept -> uint64_t {
        return (a != 0ull && b > std::numeric_limits<uint64_t>::max() / a)
                   ? std::numeric_limits<uint64_t>::max()
                   : (a * b);
    };
    const uint64_t total_work_bytes =
        std::max<uint64_t>(sat_mul(sat_mul(k_sz, s64), row_passes), sat_mul(k_sz + m_sz, s64));
    uint64_t max_useful = std::max<uint64_t>(uint64_t{1u}, total_work_bytes / (uint64_t{128u} * 1024u));
    const uint32_t ccd0_team = pool->thread_context(0u).ccd_team_size;
    if (total_work_bytes < (uint64_t{2u} * 1024u * 1024u) && ccd0_team > 0u &&
        max_useful > static_cast<uint64_t>(ccd0_team)) {
        max_useful = static_cast<uint64_t>(ccd0_team);
    }
    return static_cast<uint32_t>(std::min<uint64_t>(static_cast<uint64_t>(pool_t), max_useful));
}

template <typename Fn>
void dispatch_subset_chunks(PinnedThreadPool* pool,
                            uint32_t active_t,
                            size_t total_chunks,
                            Fn&& fn) {
    if (total_chunks == 0u) return;
    if (!pool || active_t <= 1u || total_chunks <= 1u) {
        fn(size_t{0}, total_chunks);
        return;
    }
    // True CCD-aware subset dispatch: notifies and joins ONLY participating workers!
    pool->dispatch_subset_chunks(total_chunks, active_t, [&](uint32_t, size_t sb, size_t se) {
        if (sb < se) fn(sb, se);
    });
}

template <typename Fn>
void run_stripe_parallel_active(uint32_t active_t, size_t shard_bytes, PinnedThreadPool* pool, Fn&& fn) {
    if (shard_bytes == 0) {
        return;
    }
    const size_t num_stripes = shard_bytes / 64u;
    if (!pool || active_t <= 1u || num_stripes <= 1u) {
        fn(size_t{0}, shard_bytes);
        return;
    }
    dispatch_subset_chunks(pool, active_t, num_stripes, [&](size_t sb, size_t se) {
        fn(sb * 64u, (se - sb) * 64u);
    });
}

template <typename Fn>
void run_stripe_parallel(uint32_t K, size_t shard_bytes, PinnedThreadPool* pool, Fn&& fn) {
    const uint32_t active_t = compute_direct_active_threads(K, shard_bytes, pool);
    run_stripe_parallel_active(active_t, shard_bytes, pool, std::forward<Fn>(fn));
}

// Decouples thread partitioning (64B cache-line stripes, plus 2D row-tile x 64B-stripe
// splitting when num_stripes < active_t && num_dst > 1) from inner L1d source tiling `cb`.
// Every task owns strictly distinct (dst_row, 64B_stripe) cache lines -> zero false sharing!
template <typename Fn>
void run_matmul_2d_parallel_active(uint32_t active_t,
                                   uint32_t num_dst,
                                   size_t tile_bytes,
                                   PinnedThreadPool* pool,
                                   Fn&& fn) {
    if (num_dst == 0 || tile_bytes == 0) {
        return;
    }
    const size_t num_stripes = tile_bytes / 64u;
    if (!pool || active_t <= 1u || (num_stripes <= 1u && num_dst <= 1u)) {
        fn(uint32_t{0}, num_dst, size_t{0}, tile_bytes);
        return;
    }
    const size_t nt = static_cast<size_t>(std::min<uint32_t>(active_t, pool->num_threads()));
    if (nt <= 1u) {
        fn(uint32_t{0}, num_dst, size_t{0}, tile_bytes);
        return;
    }
    if (num_stripes >= nt || num_dst == 1u) {
        dispatch_subset_chunks(pool, static_cast<uint32_t>(nt), num_stripes,
                               [&](size_t sb, size_t se) {
            fn(uint32_t{0}, num_dst, sb * 64u, (se - sb) * 64u);
        });
        return;
    }
    const uint32_t want_row_tiles =
        std::min<uint32_t>(num_dst, static_cast<uint32_t>((nt + num_stripes - 1u) / num_stripes));
    const size_t total_tasks = static_cast<size_t>(want_row_tiles) * num_stripes;
    dispatch_subset_chunks(pool, static_cast<uint32_t>(nt), total_tasks,
                           [&](size_t tb, size_t te) {
        size_t cur = tb;
        while (cur < te) {
            const uint32_t rt = static_cast<uint32_t>(cur / num_stripes);
            const size_t s0 = cur % num_stripes;
            const size_t row_end_task = std::min(te, static_cast<size_t>(rt + 1u) * num_stripes);
            const size_t s1 = s0 + (row_end_task - cur);
            const uint32_t r0 = (num_dst * rt) / want_row_tiles;
            const uint32_t r1 = (num_dst * (rt + 1u)) / want_row_tiles;
            if (r0 < r1 && s0 < s1) {
                fn(r0, r1 - r0, s0 * 64u, (s1 - s0) * 64u);
            }
            cur = row_end_task;
        }
    });
}

template <typename Fn>
void run_matmul_2d_parallel(uint32_t K,
                            uint32_t num_dst,
                            size_t shard_bytes,
                            PinnedThreadPool* pool,
                            Fn&& fn) {
    const uint32_t active_t = compute_direct_active_threads(K, shard_bytes, pool, num_dst);
    run_matmul_2d_parallel_active(active_t, num_dst, shard_bytes, pool, std::forward<Fn>(fn));
}

struct DirectGF256Scratch {
    uint32_t* erased_data = nullptr;
    uint32_t* surv_data = nullptr;
    uint32_t* erased_parity = nullptr;
    uint32_t* surv_parity = nullptr;
    const uint8_t** srcs_buf = nullptr;
    uint8_t* coefs_buf = nullptr;
    uint8_t* b_mat = nullptr;
    uint8_t* b_inv = nullptr;
    uint8_t* syn_mat = nullptr;
    uint8_t** dst_ptrs = nullptr;
    uint8_t** syn_wptrs = nullptr;
    const uint8_t** syn_rptrs = nullptr;
    const uint8_t** shifted_srcs = nullptr;
    uint8_t** shifted_dsts = nullptr;
    uint8_t* syn_buf = nullptr;
    size_t syn_tile = 0u;
    bool has_syn_buf = false;
};

DirectGF256Scratch layout_direct_gf256_ws(CheckedWorkspaceLayout& lay,
                                          size_t K,
                                          size_t M,
                                          size_t chunk_bytes,
                                          size_t shard_bytes) noexcept {
    DirectGF256Scratch s{};
    if (M == 0u) return s;
    const size_t max_ed = std::min(K, M);
    s.erased_data = lay.alloc_array<uint32_t>(max_ed);
    s.surv_data = lay.alloc_array<uint32_t>(K);
    s.erased_parity = lay.alloc_array<uint32_t>(M);
    s.surv_parity = lay.alloc_array<uint32_t>(M);
    s.srcs_buf = lay.alloc_array<const uint8_t*>(K);
    s.coefs_buf = lay.alloc_array<uint8_t>(K);
    if (M >= 3u) {
        s.b_mat = lay.alloc_matrix<uint8_t>(max_ed, max_ed);
        s.b_inv = lay.alloc_matrix<uint8_t>(max_ed, max_ed);
        s.syn_mat = lay.alloc_matrix<uint8_t>(M, K);
        s.dst_ptrs = lay.alloc_array<uint8_t*>(M);
        s.syn_wptrs = lay.alloc_array<uint8_t*>(max_ed);
        s.syn_rptrs = lay.alloc_array<const uint8_t*>(max_ed);
        s.shifted_srcs = lay.alloc_array<const uint8_t*>(K);
        s.shifted_dsts = lay.alloc_array<uint8_t*>(max_ed);
        // Monotone high-water reservation: separate reservation from runtime two-phase use
        // so workspace_bytes(S1) <= workspace_bytes(S2) for all S1 <= S2 (plateaus at base_tile).
        s.has_syn_buf = (shard_bytes > 0u);
        if (s.has_syn_buf) {
            const size_t base_tile = std::max<size_t>(chunk_bytes, size_t{4096u});
            s.syn_tile = std::min<size_t>(shard_bytes, base_tile);
            s.syn_buf = lay.alloc_matrix<uint8_t>(max_ed, s.syn_tile);
        }
    }
    return s;
}

struct DirectGF65536Scratch {
    uint32_t* erased_data = nullptr;
    uint32_t* surv_data = nullptr;
    uint32_t* erased_parity = nullptr;
    uint32_t* surv_parity = nullptr;
    const uint8_t** srcs_buf = nullptr;
    uint16_t* b_mat = nullptr;
    uint16_t* b_inv = nullptr;
    uint16_t* syn_mat = nullptr;
    uint8_t** dst_ptrs = nullptr;
    uint8_t** syn_wptrs = nullptr;
    const uint8_t** syn_rptrs = nullptr;
    const uint8_t** shifted_srcs = nullptr;
    uint8_t** shifted_dsts = nullptr;
    uint8_t* syn_buf = nullptr;
    size_t syn_tile = 0u;
    bool has_syn_buf = false;
};

DirectGF65536Scratch layout_direct_gf65536_ws(CheckedWorkspaceLayout& lay,
                                              size_t K,
                                              size_t M,
                                              size_t chunk_bytes,
                                              size_t shard_bytes) noexcept {
    DirectGF65536Scratch s{};
    if (M == 0u) return s;
    const size_t max_ed = std::min(K, M);
    s.erased_data = lay.alloc_array<uint32_t>(max_ed);
    s.surv_data = lay.alloc_array<uint32_t>(K);
    s.erased_parity = lay.alloc_array<uint32_t>(M);
    s.surv_parity = lay.alloc_array<uint32_t>(M);
    s.srcs_buf = lay.alloc_array<const uint8_t*>(K);
    if (M >= 2u) {
        s.b_mat = lay.alloc_matrix<uint16_t>(max_ed, max_ed);
        s.b_inv = lay.alloc_matrix<uint16_t>(max_ed, max_ed);
        s.syn_mat = lay.alloc_matrix<uint16_t>(M, K);
        s.dst_ptrs = lay.alloc_array<uint8_t*>(M);
        s.syn_wptrs = lay.alloc_array<uint8_t*>(max_ed);
        s.syn_rptrs = lay.alloc_array<const uint8_t*>(max_ed);
        s.shifted_srcs = lay.alloc_array<const uint8_t*>(K);
        s.shifted_dsts = lay.alloc_array<uint8_t*>(max_ed);
        // Monotone high-water reservation: separate reservation from runtime two-phase use
        // so workspace_bytes(S1) <= workspace_bytes(S2) for all S1 <= S2 (plateaus at base_tile).
        s.has_syn_buf = (shard_bytes > 0u);
        if (s.has_syn_buf) {
            const size_t base_tile = std::max<size_t>(chunk_bytes, size_t{4096u});
            s.syn_tile = std::min<size_t>(shard_bytes, base_tile);
            s.syn_buf = lay.alloc_matrix<uint8_t>(max_ed, s.syn_tile);
        }
    }
    return s;
}

}  // namespace

// ============================================================================
// Public Kernel Functions
// ============================================================================

#if !defined(CHEETAH_INSTANTIATE_AVX512_GFNI)
void regime0_copy_shard_avx2(uint8_t* dst, const uint8_t* src, size_t bytes) noexcept {
    copy_shard_avx2(dst, src, bytes);
}

void regime0_raid5_xor_avx2(uint8_t* dst,
                            const uint8_t* const* srcs,
                            uint32_t num_src,
                            size_t bytes) noexcept {
    if (bytes == 0) {
        return;
    }
    if (num_src == 0) {
        std::memset(dst, 0, bytes);
        return;
    }
    if (num_src == 1) {
        regime0_copy_shard_avx2(dst, srcs[0], bytes);
        return;
    }
    for (size_t off = 0; off < bytes; off += kDefaultChunkBytes) {
        const size_t len = std::min(kDefaultChunkBytes, bytes - off);
        for (uint32_t jb = 0; jb < num_src; jb += kSourceBatch) {
            const uint32_t jcnt = std::min(kSourceBatch, num_src - jb);
            raid5_xor_stripe(dst, srcs + jb, jcnt, off, len, jb == 0);
        }
    }
}

void regime0_raid6_pq_gfni(uint8_t* dst_p,
                           uint8_t* dst_q,
                           const uint8_t* const* srcs,
                           const uint8_t* coefs_q,
                           uint32_t num_src,
                           size_t bytes) noexcept {
    if (bytes == 0) {
        return;
    }
    for (size_t off = 0; off < bytes; off += kDefaultChunkBytes) {
        const size_t len = std::min(kDefaultChunkBytes, bytes - off);
        for (uint32_t jb = 0; jb < num_src; jb += kSourceBatch) {
            const uint32_t jcnt = std::min(kSourceBatch, num_src - jb);
            raid6_pq_stripe(dst_p, dst_q, srcs + jb, coefs_q + jb, jcnt, off, len, jb == 0);
        }
    }
}

void regime0_matmul_gf256_gfni(uint8_t* const* dsts,
                               uint32_t num_dst,
                               const uint8_t* const* srcs,
                               uint32_t num_src,
                               const uint8_t* row_major_mat,
                               size_t bytes,
                               size_t chunk_bytes) noexcept {
    gf256_matmul_dispatch_range(dsts, num_dst, srcs, num_src, row_major_mat, 0, bytes,
                                clamp_chunk_bytes(chunk_bytes));
}

void regime0_matmul_gf65536_gfni(uint8_t* const* dsts,
                                 uint32_t num_dst,
                                 const uint8_t* const* srcs,
                                 uint32_t num_src,
                                 const uint16_t* row_major_mat,
                                 uint8_t alpha,
                                 size_t bytes,
                                 bool planar_altmap,
                                 size_t chunk_bytes) noexcept {
    gf65536_matmul_dispatch_range(dsts, num_dst, srcs, num_src, row_major_mat, alpha, 0, bytes,
                                  planar_altmap, clamp_chunk_bytes(chunk_bytes));
}
#endif  // !defined(CHEETAH_INSTANTIATE_AVX512_GFNI)

#if defined(CHEETAH_INSTANTIATE_AVX512_GFNI)
namespace avx512_backend {
#endif

// ============================================================================
// Regime0DirectGF256 Implementation
// ============================================================================

Regime0DirectGF256::Regime0DirectGF256(uint32_t N,
                                       uint32_t K,
                                       uint32_t chunk_bytes,
                                       std::vector<uint8_t> custom_eval_points) {
    if (N == 0 || K == 0 || K > N || N > 256) {
        throw std::invalid_argument("Regime0DirectGF256 requires 1 <= K <= N <= 256");
    }
    const uint32_t M = N - K;
    cfg_.family = CodecFamily::Regime0_AffineGFNI;
    cfg_.N = N;
    cfg_.K = K;
    cfg_.M = M;
    cfg_.symbol_bits = 8;
    cfg_.stage_radices[0] = StageRadix::DirectMatrix;
    cfg_.num_stages = 1;
    cfg_.chunk_bytes = static_cast<uint32_t>(clamp_chunk_bytes(chunk_bytes));
    cfg_.use_planar_layout = false;
    cfg_.basis.field_bits = 8;

    if (!custom_eval_points.empty() && custom_eval_points.size() != N) {
        throw std::invalid_argument("Regime0DirectGF256: custom_eval_points.size() != N");
    }

    parity_mat_.assign(static_cast<size_t>(M) * K, 0);
    if (M == 0) {
        return;
    }

    if (!custom_eval_points.empty()) {
        throw std::invalid_argument("Regime0DirectGF256: custom_eval_points not supported in standalone build");
    }

    if (M == 1) {
        is_raid5_fastpath_ = true;
        std::fill(parity_mat_.begin(), parity_mat_.end(), uint8_t{1});
        return;
    }

    if (M == 2) {
        // RAID-6: P = XOR_j D_j, Q = XOR_j g^j * D_j (g = 0x03 has order 255 >= K <= 254).
        is_raid6_fastpath_ = true;
        raid6_q_coefs_.resize(K);
        for (uint32_t j = 0; j < K; ++j) {
            const uint8_t gj = kGF256Tables.exp_table[j];
            raid6_q_coefs_[j] = gj;
            parity_mat_[j] = 1;
            parity_mat_[K + j] = gj;
        }
        return;
    }

    // Row-0 & Col-0 All-Ones Normalized Cauchy matrix:
    //   C'[r, j] = ((K + r) / K) * (K ^ j) / ((K + r) ^ j)
    // Exact MDS (diagonal scaling of Cauchy) with C'[0, j] == 1 and C'[r, 0] == 1.
    // Filled via a tiny no-vectorize helper so setup never spills YMM registers.
    auto fill_cauchy = [&]() CHEETAH_NOINLINE_NOVEC {
        const uint8_t k8 = static_cast<uint8_t>(K);
        const uint8_t inv_k8 = gf256_inv(k8);
        for (uint32_t r = 0; r < M; ++r) {
            const uint8_t xr = static_cast<uint8_t>(K + r);
            const uint8_t row_scale = gf256_mul(xr, inv_k8);
            for (uint32_t j = 0; j < K; ++j) {
                const uint8_t yj = static_cast<uint8_t>(j);
                const uint8_t num = gf256_mul(row_scale, static_cast<uint8_t>(k8 ^ yj));
                const uint8_t inv_den = gf256_inv(static_cast<uint8_t>(xr ^ yj));
                parity_mat_[static_cast<size_t>(r) * K + j] = gf256_mul(num, inv_den);
            }
        }
    };
    fill_cauchy();
}

size_t Regime0DirectGF256::workspace_bytes(size_t shard_bytes) const noexcept {
    if (cfg_.M == 0u || shard_bytes == 0u) return 0u;
    CheckedWorkspaceLayout lay;
    (void)layout_direct_gf256_ws(lay, cfg_.K, cfg_.M, cfg_.chunk_bytes, shard_bytes);
    return lay.total_bytes();
}

size_t Regime0DirectGF256::verify_workspace_bytes(size_t /*shard_bytes*/) const noexcept {
    // 100% stack-resident across all M (K <= 256): 0B external workspace!
    return 0u;
}

CodecStatus Regime0DirectGF256::encode(const uint8_t* const* data_shards,
                                       uint8_t* const* parity_shards,
                                       size_t shard_bytes,
                                       CodecWorkspace& /*workspace*/,
                                       PinnedThreadPool* pool) const {
    if ((shard_bytes & 63u) != 0) {
        return CodecStatus::InvalidArguments;
    }
    if (cfg_.M == 0 || shard_bytes == 0) {
        return CodecStatus::Ok;
    }
    if (!data_shards || !parity_shards) {
        return CodecStatus::InvalidArguments;
    }
    for (uint32_t j = 0; j < cfg_.K; ++j) {
        if (!data_shards[j]) return CodecStatus::InvalidArguments;
        if (!is_aligned64_ptr(data_shards[j])) return CodecStatus::UnalignedBuffer;
    }
    for (uint32_t r = 0; r < cfg_.M; ++r) {
        if (!parity_shards[r]) return CodecStatus::InvalidArguments;
        if (!is_aligned64_ptr(parity_shards[r])) return CodecStatus::UnalignedBuffer;
    }

    const size_t cb = cfg_.chunk_bytes;
    if (is_raid5_fastpath_) {
        run_stripe_parallel(cfg_.K, shard_bytes, pool, [&](size_t off, size_t len) {
            for (size_t sub = 0; sub < len; sub += cb) {
                const size_t slen = std::min(cb, len - sub);
                for (uint32_t jb = 0; jb < cfg_.K; jb += kSourceBatch) {
                    const uint32_t jcnt = std::min(kSourceBatch, cfg_.K - jb);
                    raid5_xor_stripe(parity_shards[0], data_shards + jb, jcnt, off + sub, slen,
                                     jb == 0);
                }
            }
        });
        return CodecStatus::Ok;
    }

    if (is_raid6_fastpath_) {
        run_stripe_parallel(cfg_.K, shard_bytes, pool, [&](size_t off, size_t len) {
            for (size_t sub = 0; sub < len; sub += cb) {
                const size_t slen = std::min(cb, len - sub);
                for (uint32_t jb = 0; jb < cfg_.K; jb += kSourceBatch) {
                    const uint32_t jcnt = std::min(kSourceBatch, cfg_.K - jb);
                    raid6_pq_stripe(parity_shards[0], parity_shards[1], data_shards + jb,
                                    raid6_q_coefs_.data() + jb, jcnt, off + sub, slen, jb == 0);
                }
            }
        });
        return CodecStatus::Ok;
    }

    run_matmul_2d_parallel(cfg_.K, cfg_.M, shard_bytes, pool,
                           [&](uint32_t r0, uint32_t rcnt, size_t off, size_t len) {
                               gf256_matmul_dispatch_range(
                                   parity_shards + r0, rcnt, data_shards, cfg_.K,
                                   parity_mat_.data() + static_cast<size_t>(r0) * cfg_.K, off, len,
                                   cb, /*row0_is_ones=*/(r0 == 0u), /*col0_is_ones=*/true);
                           });
    return CodecStatus::Ok;
}

CodecStatus Regime0DirectGF256::decode(uint8_t* const* shards,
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

    uint32_t erased_count = 0;
    uint32_t ed_cnt = 0;
    for (uint32_t i = 0; i < cfg_.N; ++i) {
        if (erased_mask[i] != 0) {
            ++erased_count;
            if (i < cfg_.K) ++ed_cnt;
        }
    }
    if (erased_count > cfg_.M) {
        return CodecStatus::TooManyErasures;
    }
    if (erased_count == 0 || shard_bytes == 0) {
        return CodecStatus::Ok;
    }
    if (mode == DecodeMode::RecoverDataOnly && ed_cnt == 0) {
        return CodecStatus::Ok;
    }

    const size_t req_ws = workspace_bytes(shard_bytes);
    if (req_ws == kWorkspaceOverflow || workspace.capacity_bytes() < req_ws) {
        return CodecStatus::WorkspaceTooSmall;
    }
    if (req_ws > 0u && (!workspace.data() || !is_aligned64_ptr(workspace.data()))) {
        return CodecStatus::UnalignedBuffer;
    }

    CheckedWorkspaceLayout lay(workspace.data(), workspace.capacity_bytes());
    const DirectGF256Scratch ws_s =
        layout_direct_gf256_ws(lay, cfg_.K, cfg_.M, cfg_.chunk_bytes, shard_bytes);
    if (lay.overflow) {
        return CodecStatus::WorkspaceTooSmall;
    }

    uint32_t* erased_data = ws_s.erased_data;
    uint32_t* surv_data = ws_s.surv_data;
    uint32_t* erased_parity = ws_s.erased_parity;
    uint32_t* surv_parity = ws_s.surv_parity;
    const uint8_t** srcs_buf = ws_s.srcs_buf;
    uint8_t* coefs_buf = ws_s.coefs_buf;

    uint32_t ed = 0, sd = 0, ep = 0, sp = 0;
    for (uint32_t i = 0; i < cfg_.N; ++i) {
        if (erased_mask[i] != 0) {
            if (i < cfg_.K) erased_data[ed++] = i;
            else erased_parity[ep++] = i - cfg_.K;
        } else {
            if (i < cfg_.K) surv_data[sd++] = i;
            else surv_parity[sp++] = i - cfg_.K;
        }
    }

    const size_t cb = cfg_.chunk_bytes;

    // Fastpath R == 1 (pure RAID-5 XOR).
    if (is_raid5_fastpath_) {
        const uint32_t target = (ed > 0) ? erased_data[0] : cfg_.K;
        if (target == cfg_.K && mode == DecodeMode::RecoverDataOnly) {
            return CodecStatus::Ok;
        }
        uint32_t scnt = 0;
        for (uint32_t i = 0; i < cfg_.N; ++i) {
            if (i != target) srcs_buf[scnt++] = shards[i];
        }
        run_stripe_parallel(cfg_.K, shard_bytes, pool, [&](size_t off, size_t len) {
            for (size_t sub = 0; sub < len; sub += cb) {
                const size_t slen = std::min(cb, len - sub);
                for (uint32_t jb = 0; jb < scnt; jb += kSourceBatch) {
                    const uint32_t jcnt = std::min(kSourceBatch, scnt - jb);
                    raid5_xor_stripe(shards[target], srcs_buf + jb, jcnt, off + sub, slen,
                                     jb == 0);
                }
            }
        });
        return CodecStatus::Ok;
    }

    // Fastpath R == 2 (fused RAID-6).
    if (is_raid6_fastpath_) {
        const bool p_erased = (erased_mask[cfg_.K] != 0);
        const bool q_erased = (erased_mask[cfg_.K + 1] != 0);
        if (ed == 0) {
            if (mode == DecodeMode::RecoverDataOnly) return CodecStatus::Ok;
            if (p_erased && q_erased) {
                return encode(shards, shards + cfg_.K, shard_bytes, workspace, pool);
            }
            if (p_erased) {
                run_stripe_parallel(cfg_.K, shard_bytes, pool, [&](size_t off, size_t len) {
                    for (size_t sub = 0; sub < len; sub += cb) {
                        const size_t slen = std::min(cb, len - sub);
                        for (uint32_t jb = 0; jb < cfg_.K; jb += kSourceBatch) {
                            const uint32_t jcnt = std::min(kSourceBatch, cfg_.K - jb);
                            raid5_xor_stripe(shards[cfg_.K], shards + jb, jcnt, off + sub, slen,
                                             jb == 0);
                        }
                    }
                });
                return CodecStatus::Ok;
            }
            uint8_t* dst_q[1] = {shards[cfg_.K + 1]};
            run_stripe_parallel(cfg_.K, shard_bytes, pool, [&](size_t off, size_t len) {
                gf256_matmul_dispatch_range(dst_q, 1, shards, cfg_.K, raid6_q_coefs_.data(), off,
                                            len, cb);
            });
            return CodecStatus::Ok;
        }

        if (ed == 1) {
            const uint32_t ea = erased_data[0];
            if (!p_erased) {
                uint32_t scnt = 0;
                for (uint32_t j = 0; j < cfg_.K; ++j) {
                    if (j != ea) srcs_buf[scnt++] = shards[j];
                }
                srcs_buf[scnt++] = shards[cfg_.K];
                run_stripe_parallel(cfg_.K, shard_bytes, pool, [&](size_t off, size_t len) {
                    for (size_t sub = 0; sub < len; sub += cb) {
                        const size_t slen = std::min(cb, len - sub);
                        for (uint32_t jb = 0; jb < scnt; jb += kSourceBatch) {
                            const uint32_t jcnt = std::min(kSourceBatch, scnt - jb);
                            raid5_xor_stripe(shards[ea], srcs_buf + jb, jcnt, off + sub, slen,
                                             jb == 0);
                        }
                    }
                });
                if (q_erased && mode == DecodeMode::RecoverAllErased) {
                    uint8_t* dst_q[1] = {shards[cfg_.K + 1]};
                    run_stripe_parallel(cfg_.K, shard_bytes, pool, [&](size_t off, size_t len) {
                        gf256_matmul_dispatch_range(dst_q, 1, shards, cfg_.K, raid6_q_coefs_.data(),
                                                    off, len, cb);
                    });
                }
                return CodecStatus::Ok;
            } else {
                uint32_t scnt = 0;
                const uint8_t inv_ga = gf256_inv(raid6_q_coefs_[ea]);
                for (uint32_t j = 0; j < cfg_.K; ++j) {
                    if (j == ea) continue;
                    srcs_buf[scnt] = shards[j];
                    coefs_buf[scnt] = gf256_mul(raid6_q_coefs_[j], inv_ga);
                    ++scnt;
                }
                srcs_buf[scnt] = shards[cfg_.K + 1];
                coefs_buf[scnt] = inv_ga;
                ++scnt;
                uint8_t* dst_a[1] = {shards[ea]};
                run_stripe_parallel(cfg_.K, shard_bytes, pool, [&](size_t off, size_t len) {
                    gf256_matmul_dispatch_range(dst_a, 1, srcs_buf, scnt, coefs_buf, off, len, cb);
                });
                if (mode == DecodeMode::RecoverAllErased) {
                    run_stripe_parallel(cfg_.K, shard_bytes, pool, [&](size_t off, size_t len) {
                        for (size_t sub = 0; sub < len; sub += cb) {
                            const size_t slen = std::min(cb, len - sub);
                            for (uint32_t jb = 0; jb < cfg_.K; jb += kSourceBatch) {
                                const uint32_t jcnt = std::min(kSourceBatch, cfg_.K - jb);
                                raid5_xor_stripe(shards[cfg_.K], shards + jb, jcnt, off + sub, slen,
                                                 jb == 0);
                            }
                        }
                    });
                }
                return CodecStatus::Ok;
            }
        }

        // Two data shards erased (ea, eb); both P and Q present!
        const uint32_t ea = erased_data[0];
        const uint32_t eb = erased_data[1];
        uint32_t rem_k = 0;
        for (uint32_t j = 0; j < cfg_.K; ++j) {
            if (j == ea || j == eb) continue;
            srcs_buf[rem_k] = shards[j];
            coefs_buf[rem_k] = raid6_q_coefs_[j];
            ++rem_k;
        }
        const uint8_t ga = raid6_q_coefs_[ea];
        const uint8_t gb = raid6_q_coefs_[eb];
        const uint8_t inv_diff = gf256_inv(static_cast<uint8_t>(ga ^ gb));

        run_stripe_parallel(cfg_.K, shard_bytes, pool, [&](size_t off, size_t len) {
            for (size_t sub = 0; sub < len; sub += cb) {
                const size_t slen = std::min(cb, len - sub);
                if (rem_k == 0) {
                    copy_shard_avx2(shards[ea] + off + sub, shards[cfg_.K] + off + sub, slen);
                    copy_shard_avx2(shards[eb] + off + sub, shards[cfg_.K + 1] + off + sub,
                                    slen);
                } else {
                    for (uint32_t jb = 0; jb < rem_k; jb += kSourceBatch) {
                        const uint32_t jcnt = std::min(kSourceBatch, rem_k - jb);
                        raid6_pq_stripe(shards[ea], shards[eb], srcs_buf + jb,
                                        coefs_buf + jb, jcnt, off + sub, slen, jb == 0);
                    }
                    const uint8_t* p_only[1] = {shards[cfg_.K]};
                    const uint8_t* q_only[1] = {shards[cfg_.K + 1]};
                    raid5_xor_stripe(shards[ea], p_only, 1, off + sub, slen, false);
                    raid5_xor_stripe(shards[eb], q_only, 1, off + sub, slen, false);
                }
                raid6_solve_two_data_inplace_gfni(shards[ea], shards[eb], ga, inv_diff, off + sub,
                                                  slen);
            }
        });
        return CodecStatus::Ok;
    }

    // General decode via O(E_D^3) Systematic Schur Complement (100% zero heap allocations!).
    uint8_t* b_mat = ws_s.b_mat;
    uint8_t* b_inv = ws_s.b_inv;
    uint8_t* syn_mat = ws_s.syn_mat;
    uint8_t** dst_ptrs = ws_s.dst_ptrs;
    uint8_t** syn_wptrs = ws_s.syn_wptrs;
    const uint8_t** syn_rptrs = ws_s.syn_rptrs;
    const uint8_t** shifted_srcs = ws_s.shifted_srcs;
    uint8_t** shifted_dsts = ws_s.shifted_dsts;
    const bool has_syn_buf = ws_s.has_syn_buf;
    uint8_t* syn_buf = ws_s.syn_buf;
    const size_t syn_tile = ws_s.syn_tile;

    if (ed > 0) {
        if (sp < ed) {
            return CodecStatus::TooManyErasures;
        }
        for (uint32_t a = 0; a < ed; ++a) {
            const uint8_t* prow = parity_mat_.data() + static_cast<size_t>(surv_parity[a]) * cfg_.K;
            for (uint32_t b = 0; b < ed; ++b) {
                b_mat[static_cast<size_t>(a) * ed + b] = prow[erased_data[b]];
            }
        }
        if (!gf256_invert_matrix_ws(b_mat, b_inv, ed)) {
            return CodecStatus::InternalError;
        }
        for (uint32_t a = 0; a < ed; ++a) {
            dst_ptrs[a] = shards[erased_data[a]];
        }

        if (sd == 0) {
            for (uint32_t a = 0; a < ed; ++a) {
                syn_rptrs[a] = shards[cfg_.K + surv_parity[a]];
            }
            run_matmul_2d_parallel(cfg_.K, ed, shard_bytes, pool,
                                   [&](uint32_t r0, uint32_t rcnt, size_t off, size_t len) {
                                       gf256_matmul_dispatch_range(
                                           dst_ptrs + r0, rcnt, syn_rptrs, ed,
                                           b_inv + static_cast<size_t>(r0) * ed, off, len, cb);
                                   });
        } else {
            for (uint32_t c = 0; c < sd; ++c) {
                srcs_buf[c] = shards[surv_data[c]];
            }
            for (uint32_t a = 0; a < ed; ++a) {
                const uint8_t* prow =
                    parity_mat_.data() + static_cast<size_t>(surv_parity[a]) * cfg_.K;
                uint8_t* srow = syn_mat + static_cast<size_t>(a) * sd;
                for (uint32_t c = 0; c < sd; ++c) {
                    srow[c] = prow[surv_data[c]];
                }
            }

            const uint32_t active_t = compute_direct_active_threads(cfg_.K, shard_bytes, pool, ed);
            const bool use_two_phase =
                has_syn_buf &&
                (ed > 32u ||
                 (active_t > 1u && (shard_bytes / 64u) < active_t && ed > 1u));
            if (!use_two_phase) {
                // 1D fused L1d-local syndrome + B^{-1} solve (ed <= 32, stack-only, zero allocs!).
                run_stripe_parallel_active(active_t, shard_bytes, pool, [&](size_t off, size_t len) {
                    constexpr size_t kSub = 256;
                    alignas(64) uint8_t stack_syn[32u * kSub];
                    uint8_t* dst_sub_ptrs[32];
                    const uint8_t* syn_ptrs[32];

                    for (size_t outer = 0; outer < len; outer += cb) {
                        const size_t olen = std::min(cb, len - outer);
                        gf256_matmul_dispatch_range(dst_ptrs, ed, srcs_buf, sd,
                                                    syn_mat, off + outer, olen, olen);
                        for (uint32_t a = 0; a < ed; ++a) {
                            const uint8_t* p_one[1] = {shards[cfg_.K + surv_parity[a]]};
                            raid5_xor_stripe(dst_ptrs[a], p_one, 1, off + outer, olen, false);
                        }
                        for (size_t sub = 0; sub < olen; sub += kSub) {
                            const size_t slen = std::min(kSub, olen - sub);
                            const size_t cur = off + outer + sub;
                            for (uint32_t a = 0; a < ed; ++a) {
                                uint8_t* buf = stack_syn + static_cast<size_t>(a) * slen;
                                copy_shard_avx2(buf, dst_ptrs[a] + cur, slen);
                                syn_ptrs[a] = buf;
                                dst_sub_ptrs[a] = dst_ptrs[a] + cur;
                            }
                            gf256_matmul_dispatch_range(dst_sub_ptrs, ed, syn_ptrs, ed,
                                                        b_inv, 0, slen, slen);
                        }
                    }
                });
            } else {
                for (uint32_t a = 0; a < ed; ++a) {
                    syn_wptrs[a] = syn_buf + static_cast<size_t>(a) * syn_tile;
                    syn_rptrs[a] = syn_wptrs[a];
                }
                for (size_t s_off = 0u; s_off < shard_bytes; s_off += syn_tile) {
                    const size_t cur_len = std::min(syn_tile, shard_bytes - s_off);
                    for (uint32_t c = 0; c < sd; ++c) {
                        shifted_srcs[c] = srcs_buf[c] + s_off;
                    }
                    for (uint32_t a = 0; a < ed; ++a) {
                        shifted_dsts[a] = dst_ptrs[a] + s_off;
                    }
                    run_matmul_2d_parallel_active(
                        active_t, ed, cur_len, pool, [&](uint32_t r0, uint32_t rcnt, size_t off, size_t len) {
                            gf256_matmul_dispatch_range(syn_wptrs + r0, rcnt, shifted_srcs, sd,
                                                        syn_mat + static_cast<size_t>(r0) * sd,
                                                        off, len, cb);
                            for (uint32_t r = 0; r < rcnt; ++r) {
                                const uint8_t* p_one[1] = {shards[cfg_.K + surv_parity[r0 + r]] + s_off};
                                raid5_xor_stripe(syn_wptrs[r0 + r], p_one, 1, off, len, false);
                            }
                        });
                    run_matmul_2d_parallel_active(
                        active_t, ed, cur_len, pool, [&](uint32_t r0, uint32_t rcnt, size_t off, size_t len) {
                            gf256_matmul_dispatch_range(shifted_dsts + r0, rcnt, syn_rptrs, ed,
                                                        b_inv + static_cast<size_t>(r0) * ed, off,
                                                        len, cb);
                        });
                }
            }
        }
    }

    if (mode == DecodeMode::RecoverAllErased && ep > 0) {
        for (uint32_t r = 0; r < ep; ++r) {
            const uint32_t pidx = erased_parity[r];
            dst_ptrs[r] = shards[cfg_.K + pidx];
            std::memcpy(syn_mat + static_cast<size_t>(r) * cfg_.K,
                        parity_mat_.data() + static_cast<size_t>(pidx) * cfg_.K, cfg_.K);
        }
        run_matmul_2d_parallel(
            cfg_.K, ep, shard_bytes, pool, [&](uint32_t r0, uint32_t rcnt, size_t off, size_t len) {
                gf256_matmul_dispatch_range(dst_ptrs + r0, rcnt, shards, cfg_.K,
                                            syn_mat + static_cast<size_t>(r0) * cfg_.K, off,
                                            len, cb,
                                            /*row0_is_ones=*/(erased_parity[r0] == 0u),
                                            /*col0_is_ones=*/true);
            });
    }

    return CodecStatus::Ok;
}

ShardECWireDescriptor Regime0DirectGF256::describe_shard_ec() const noexcept {
    ShardECWireDescriptor d{};
    d.family = ShardECFamily::DirectGF8;
    d.supports_verify = (cfg_.M > 0u);
    d.supports_correct = (cfg_.M > 0u);
    d.field_bits = 8u;
    d.sym_bytes = 1u;
    d.packet_bytes = 64u;
    d.planar_altmap = false;
    d.K = cfg_.K;
    d.R = cfg_.M;
    d.N = cfg_.N;
    d.eff_cap = 256u;
    d.is_highrate = (cfg_.M <= cfg_.K);
    d.is_raid5 = is_raid5_fastpath_;
    d.is_raid6 = is_raid6_fastpath_;
    d.direct_parity_mat_8 = parity_mat_.empty() ? nullptr : parity_mat_.data();
    d.raid6_q_coefs_8 = raid6_q_coefs_.empty() ? nullptr : raid6_q_coefs_.data();
    return d;
}

CodecStatus Regime0DirectGF256::verify_fused(const void* const* original_data,
                                             const void* const* recovery_data,
                                             size_t shard_bytes,
                                             CodecWorkspace& /*workspace*/,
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
    if (!prevalidated) {
        for (uint32_t j = 0u; j < cfg_.K; ++j) {
            if (!original_data[j]) return CodecStatus::InvalidArguments;
            if (!is_aligned64_ptr(original_data[j])) return CodecStatus::UnalignedBuffer;
        }
        for (uint32_t r = 0u; r < cfg_.M; ++r) {
            if (!recovery_data[r]) return CodecStatus::InvalidArguments;
            if (!is_aligned64_ptr(recovery_data[r])) return CodecStatus::UnalignedBuffer;
        }
    }

    const auto& sec = CHEETAH_R0_SEC_KERNELS();
    std::atomic<uint32_t> mismatch{0u};

    if (is_raid5_fastpath_) {
        const auto* p_rec = static_cast<const uint8_t*>(recovery_data[0]);
        if (cfg_.K == 1u) {
            const auto* d0 = static_cast<const uint8_t*>(original_data[0]);
            run_stripe_parallel(cfg_.K, shard_bytes, pool, [&](size_t off, size_t len) {
                constexpr size_t kSub = 4096u;
                for (size_t sub = 0u; sub < len; ) {
                    if (mismatch.load(std::memory_order_relaxed) != 0u) return;
                    const size_t slen = std::min(kSub, len - sub);
                    if (sec.xor_cmp_or_reduce(d0 + off + sub, p_rec + off + sub, slen) != 0u) {
                        mismatch.store(1u, std::memory_order_relaxed);
                        return;
                    }
                    sub += slen;
                }
            });
            out_match = (mismatch.load(std::memory_order_acquire) == 0u);
            return CodecStatus::Ok;
        }
        run_stripe_parallel(cfg_.K, shard_bytes, pool, [&](size_t off, size_t len) {
            constexpr size_t kSub = 4096u;
            alignas(64) uint8_t tmp[kSub];
            const uint8_t* bsrcs[kSourceBatch];
            for (size_t sub = 0u; sub < len; ) {
                if (mismatch.load(std::memory_order_relaxed) != 0u) return;
                const size_t slen = std::min(kSub, len - sub);
                const size_t cur = off + sub;
                for (uint32_t jb = 0u; jb < cfg_.K; jb += kSourceBatch) {
                    const uint32_t jcnt = std::min(kSourceBatch, cfg_.K - jb);
                    for (uint32_t u = 0u; u < jcnt; ++u) {
                        bsrcs[u] = static_cast<const uint8_t*>(original_data[jb + u]) + cur;
                    }
                    raid5_xor_stripe(tmp, bsrcs, jcnt, 0u, slen, jb == 0u);
                }
                if (sec.xor_cmp_or_reduce(tmp, p_rec + cur, slen) != 0u) {
                    mismatch.store(1u, std::memory_order_relaxed);
                    return;
                }
                sub += slen;
            }
        });
        out_match = (mismatch.load(std::memory_order_acquire) == 0u);
        return CodecStatus::Ok;
    }

    if (is_raid6_fastpath_) {
        const auto* p_rec = static_cast<const uint8_t*>(recovery_data[0]);
        const auto* q_rec = static_cast<const uint8_t*>(recovery_data[1]);
        run_stripe_parallel(cfg_.K, shard_bytes, pool, [&](size_t off, size_t len) {
            constexpr size_t kSub = 4096u;
            alignas(64) uint8_t tmp_p[kSub];
            alignas(64) uint8_t tmp_q[kSub];
            const uint8_t* bsrcs[kSourceBatch];
            for (size_t sub = 0u; sub < len; ) {
                if (mismatch.load(std::memory_order_relaxed) != 0u) return;
                const size_t slen = std::min(kSub, len - sub);
                const size_t cur = off + sub;
                for (uint32_t jb = 0u; jb < cfg_.K; jb += kSourceBatch) {
                    const uint32_t jcnt = std::min(kSourceBatch, cfg_.K - jb);
                    for (uint32_t u = 0u; u < jcnt; ++u) {
                        bsrcs[u] = static_cast<const uint8_t*>(original_data[jb + u]) + cur;
                    }
                    raid6_pq_stripe(tmp_p, tmp_q, bsrcs, raid6_q_coefs_.data() + jb, jcnt,
                                    0u, slen, jb == 0u);
                }
                if (sec.xor_cmp_or_reduce(tmp_p, p_rec + cur, slen) != 0u ||
                    sec.xor_cmp_or_reduce(tmp_q, q_rec + cur, slen) != 0u) {
                    mismatch.store(1u, std::memory_order_relaxed);
                    return;
                }
                sub += slen;
            }
        });
        out_match = (mismatch.load(std::memory_order_acquire) == 0u);
        return CodecStatus::Ok;
    }

    // Single parallel dispatch over full shard_bytes (OPT-1): 100% stack-resident (0B WS!).
    run_matmul_2d_parallel(
        cfg_.K, cfg_.M, shard_bytes, pool, [&](uint32_t r0, uint32_t rcnt, size_t off, size_t len) {
            constexpr uint32_t kMaxRows = 12u;
            const size_t sub_bytes = (rcnt <= 4u) ? size_t{4096u} : size_t{2048u};
            const uint32_t n_slots = std::min<uint32_t>(kMaxRows, rcnt);
            alignas(64) uint8_t tmp[kMaxRows * size_t{2048u}];
            uint8_t* dsts[kMaxRows];
            for (uint32_t u = 0u; u < n_slots; ++u) dsts[u] = tmp + u * sub_bytes;
            const uint8_t* wsrcs[256];
            for (size_t sub = 0u; sub < len; ) {
                if (mismatch.load(std::memory_order_relaxed) != 0u) return;
                const size_t slen = std::min(sub_bytes, len - sub);
                const size_t cur = off + sub;
                for (uint32_t j = 0u; j < cfg_.K; ++j) {
                    wsrcs[j] = static_cast<const uint8_t*>(original_data[j]) + cur;
                }
                for (uint32_t dr = 0u; dr < rcnt; dr += kMaxRows) {
                    if (mismatch.load(std::memory_order_relaxed) != 0u) return;
                    const uint32_t rows = std::min<uint32_t>(kMaxRows, rcnt - dr);
                    const uint32_t r_abs = r0 + dr;
                    gf256_matmul_dispatch_range(
                        dsts, rows, wsrcs, cfg_.K,
                        parity_mat_.data() + static_cast<size_t>(r_abs) * cfg_.K, 0u, slen,
                        sub_bytes, /*row0_is_ones=*/(r_abs == 0u), /*col0_is_ones=*/true);
                    for (uint32_t u = 0u; u < rows; ++u) {
                        const auto* rec_u =
                            static_cast<const uint8_t*>(recovery_data[r_abs + u]) + cur;
                        if (sec.xor_cmp_or_reduce(dsts[u], rec_u, slen) != 0u) {
                            mismatch.store(1u, std::memory_order_relaxed);
                            return;
                        }
                    }
                }
                sub += slen;
            }
        });
    out_match = (mismatch.load(std::memory_order_acquire) == 0u);
    return CodecStatus::Ok;
}

CodecStatus Regime0DirectGF256::encode_slice_zero_null(const void* const* data_shards,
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
    for (uint32_t j = 0u; j < cfg_.K; ++j) {
        if (data_shards[j] != nullptr && !is_aligned64_ptr(data_shards[j])) {
            return CodecStatus::UnalignedBuffer;
        }
    }
    for (uint32_t r = 0u; r < cfg_.M; ++r) {
        if (!parity_out[r]) return CodecStatus::InvalidArguments;
        if (!is_aligned64_ptr(parity_out[r])) return CodecStatus::UnalignedBuffer;
    }

    const size_t req_ws = workspace_bytes(slice_bytes);
    if (req_ws == kWorkspaceOverflow || workspace.capacity_bytes() < req_ws) {
        return CodecStatus::WorkspaceTooSmall;
    }
    if (req_ws > 0u && (!workspace.data() || !is_aligned64_ptr(workspace.data()))) {
        return CodecStatus::UnalignedBuffer;
    }
    CheckedWorkspaceLayout lay(workspace.data(), workspace.capacity_bytes());
    const DirectGF256Scratch ws_s =
        layout_direct_gf256_ws(lay, cfg_.K, cfg_.M, cfg_.chunk_bytes, slice_bytes);
    if (lay.overflow) return CodecStatus::WorkspaceTooSmall;

    uint32_t sd = 0u;
    for (uint32_t j = 0u; j < cfg_.K; ++j) {
        if (data_shards[j] != nullptr) {
            ws_s.srcs_buf[sd] = static_cast<const uint8_t*>(data_shards[j]) + byte_offset;
            ws_s.surv_data[sd] = j;
            ++sd;
        }
    }
    if (sd == 0u) {
        for (uint32_t r = 0u; r < cfg_.M; ++r) std::memset(parity_out[r], 0, slice_bytes);
        return CodecStatus::Ok;
    }

    const size_t cb = cfg_.chunk_bytes;
    if (is_raid5_fastpath_) {
        run_stripe_parallel(sd, slice_bytes, pool, [&](size_t off, size_t len) {
            for (size_t sub = 0u; sub < len; sub += cb) {
                const size_t slen = std::min(cb, len - sub);
                for (uint32_t jb = 0u; jb < sd; jb += kSourceBatch) {
                    const uint32_t jcnt = std::min(kSourceBatch, sd - jb);
                    raid5_xor_stripe(parity_out[0], ws_s.srcs_buf + jb, jcnt, off + sub, slen,
                                     jb == 0u);
                }
            }
        });
        return CodecStatus::Ok;
    }

    if (is_raid6_fastpath_) {
        for (uint32_t c = 0u; c < sd; ++c) {
            ws_s.coefs_buf[c] = raid6_q_coefs_[ws_s.surv_data[c]];
        }
        run_stripe_parallel(sd, slice_bytes, pool, [&](size_t off, size_t len) {
            for (size_t sub = 0u; sub < len; sub += cb) {
                const size_t slen = std::min(cb, len - sub);
                for (uint32_t jb = 0u; jb < sd; jb += kSourceBatch) {
                    const uint32_t jcnt = std::min(kSourceBatch, sd - jb);
                    raid6_pq_stripe(parity_out[0], parity_out[1], ws_s.srcs_buf + jb,
                                    ws_s.coefs_buf + jb, jcnt, off + sub, slen, jb == 0u);
                }
            }
        });
        return CodecStatus::Ok;
    }

    const uint8_t* mat_ptr = parity_mat_.data();
    const bool col0_ones = (data_shards[0] != nullptr);
    if (sd < cfg_.K) {
        for (uint32_t r = 0u; r < cfg_.M; ++r) {
            const uint8_t* prow = parity_mat_.data() + static_cast<size_t>(r) * cfg_.K;
            uint8_t* drow = ws_s.syn_mat + static_cast<size_t>(r) * sd;
            for (uint32_t c = 0u; c < sd; ++c) drow[c] = prow[ws_s.surv_data[c]];
        }
        mat_ptr = ws_s.syn_mat;
    }
    run_matmul_2d_parallel(sd, cfg_.M, slice_bytes, pool,
                           [&](uint32_t r0, uint32_t rcnt, size_t off, size_t len) {
                               gf256_matmul_dispatch_range(
                                   parity_out + r0, rcnt, ws_s.srcs_buf, sd,
                                   mat_ptr + static_cast<size_t>(r0) * sd, off, len, cb,
                                   /*row0_is_ones=*/(r0 == 0u), /*col0_is_ones=*/col0_ones);
                           });
    return CodecStatus::Ok;
}

// ============================================================================
// Regime0DirectGF65536 Implementation
// ============================================================================

Regime0DirectGF65536::Regime0DirectGF65536(uint32_t N,
                                           uint32_t K,
                                           uint8_t alpha,
                                           bool planar_altmap,
                                           uint32_t chunk_bytes,
                                           std::vector<uint16_t> custom_eval_points)
    : alpha_(alpha), planar_altmap_(planar_altmap) {
    if (N == 0 || K == 0 || K > N || N > 65536) {
        throw std::invalid_argument("Regime0DirectGF65536 requires 1 <= K <= N <= 65536");
    }
    if (!gf65536_is_valid_alpha(alpha)) {
        throw std::invalid_argument("Regime0DirectGF65536: alpha must satisfy Tr(alpha) == 1");
    }
    const uint32_t M = N - K;
    cfg_.family = CodecFamily::Regime0_AffineGFNI;
    cfg_.N = N;
    cfg_.K = K;
    cfg_.M = M;
    cfg_.symbol_bits = 16;
    cfg_.stage_radices[0] = StageRadix::DirectMatrix;
    cfg_.num_stages = 1;
    cfg_.chunk_bytes = static_cast<uint32_t>(clamp_chunk_bytes(chunk_bytes));
    cfg_.use_planar_layout = planar_altmap;
    cfg_.basis.field_bits = 16;
    cfg_.basis.tower_alpha = alpha;

    if (!custom_eval_points.empty() && custom_eval_points.size() != N) {
        throw std::invalid_argument("Regime0DirectGF65536: custom_eval_points.size() != N");
    }

    parity_mat_.assign(static_cast<size_t>(M) * K, 0);
    if (M == 0) {
        return;
    }

    if (!custom_eval_points.empty()) {
        throw std::invalid_argument("Regime0DirectGF65536: custom_eval_points not supported in standalone build");
    }

    if (M == 1) {
        is_raid5_fastpath_ = true;
        std::fill(parity_mat_.begin(), parity_mat_.end(), uint16_t{1});
        return;
    }

    // Row-0 & Col-0 All-Ones Normalized Cauchy matrix over GF(2^16) (M >= 2):
    //   C'[r, j] = ((K + r) / K) * (K ^ j) / ((K + r) ^ j)
    const uint16_t k16 = static_cast<uint16_t>(K);
    const uint16_t inv_k16 = tower_inv(k16, alpha_);
    for (uint32_t r = 0; r < M; ++r) {
        const uint16_t xr = static_cast<uint16_t>(K + r);
        const uint16_t row_scale = tower_mul(xr, inv_k16, alpha_);
        for (uint32_t j = 0; j < K; ++j) {
            const uint16_t yj = static_cast<uint16_t>(j);
            const uint16_t num = tower_mul(row_scale, static_cast<uint16_t>(k16 ^ yj), alpha_);
            const uint16_t inv_den = tower_inv(static_cast<uint16_t>(xr ^ yj), alpha_);
            parity_mat_[static_cast<size_t>(r) * K + j] = tower_mul(num, inv_den, alpha_);
        }
    }
}

size_t Regime0DirectGF65536::workspace_bytes(size_t shard_bytes) const noexcept {
    if (cfg_.M == 0u || shard_bytes == 0u) return 0u;
    CheckedWorkspaceLayout lay;
    (void)layout_direct_gf65536_ws(lay, cfg_.K, cfg_.M, cfg_.chunk_bytes, shard_bytes);
    return lay.total_bytes();
}

size_t Regime0DirectGF65536::verify_workspace_bytes(size_t shard_bytes) const noexcept {
    if (cfg_.M <= 1u || shard_bytes == 0u || cfg_.K <= kDirectGF16VerifyStackMaxK) return 0u;
    // Large K > 1024 only needs the K-entry shifted source pointer table!
    CheckedWorkspaceLayout lay;
    (void)lay.alloc_array<const uint8_t*>(cfg_.K);
    return lay.total_bytes();
}

CodecStatus Regime0DirectGF65536::encode(const uint8_t* const* data_shards,
                                         uint8_t* const* parity_shards,
                                         size_t shard_bytes,
                                         CodecWorkspace& /*workspace*/,
                                         PinnedThreadPool* pool) const {
    if ((shard_bytes & 63u) != 0) {
        return CodecStatus::InvalidArguments;
    }
    if (cfg_.M == 0 || shard_bytes == 0) {
        return CodecStatus::Ok;
    }
    if (!data_shards || !parity_shards) {
        return CodecStatus::InvalidArguments;
    }
    for (uint32_t j = 0; j < cfg_.K; ++j) {
        if (!data_shards[j]) return CodecStatus::InvalidArguments;
        if (!is_aligned64_ptr(data_shards[j])) return CodecStatus::UnalignedBuffer;
    }
    for (uint32_t r = 0; r < cfg_.M; ++r) {
        if (!parity_shards[r]) return CodecStatus::InvalidArguments;
        if (!is_aligned64_ptr(parity_shards[r])) return CodecStatus::UnalignedBuffer;
    }

    const size_t cb = cfg_.chunk_bytes;
    if (is_raid5_fastpath_) {
        run_stripe_parallel(cfg_.K, shard_bytes, pool, [&](size_t off, size_t len) {
            for (size_t sub = 0; sub < len; sub += cb) {
                const size_t slen = std::min(cb, len - sub);
                for (uint32_t jb = 0; jb < cfg_.K; jb += kSourceBatch) {
                    const uint32_t jcnt = std::min(kSourceBatch, cfg_.K - jb);
                    raid5_xor_stripe(parity_shards[0], data_shards + jb, jcnt, off + sub, slen,
                                     jb == 0);
                }
            }
        });
        return CodecStatus::Ok;
    }

    run_matmul_2d_parallel(cfg_.K, cfg_.M, shard_bytes, pool,
                           [&](uint32_t r0, uint32_t rcnt, size_t off, size_t len) {
                               gf65536_matmul_dispatch_range(
                                   parity_shards + r0, rcnt, data_shards, cfg_.K,
                                   parity_mat_.data() + static_cast<size_t>(r0) * cfg_.K, alpha_,
                                   off, len, planar_altmap_, cb,
                                   /*row0_is_ones=*/(r0 == 0u), /*col0_is_ones=*/true);
                           });
    return CodecStatus::Ok;
}

CodecStatus Regime0DirectGF65536::decode(uint8_t* const* shards,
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

    uint32_t erased_count = 0;
    uint32_t ed_cnt = 0;
    for (uint32_t i = 0; i < cfg_.N; ++i) {
        if (erased_mask[i] != 0) {
            ++erased_count;
            if (i < cfg_.K) ++ed_cnt;
        }
    }
    if (erased_count > cfg_.M) {
        return CodecStatus::TooManyErasures;
    }
    if (erased_count == 0 || shard_bytes == 0) {
        return CodecStatus::Ok;
    }
    if (mode == DecodeMode::RecoverDataOnly && ed_cnt == 0) {
        return CodecStatus::Ok;
    }

    const size_t req_ws = workspace_bytes(shard_bytes);
    if (req_ws == kWorkspaceOverflow || workspace.capacity_bytes() < req_ws) {
        return CodecStatus::WorkspaceTooSmall;
    }
    if (req_ws > 0u && (!workspace.data() || !is_aligned64_ptr(workspace.data()))) {
        return CodecStatus::UnalignedBuffer;
    }

    CheckedWorkspaceLayout lay(workspace.data(), workspace.capacity_bytes());
    const DirectGF65536Scratch ws_s =
        layout_direct_gf65536_ws(lay, cfg_.K, cfg_.M, cfg_.chunk_bytes, shard_bytes);
    if (lay.overflow) {
        return CodecStatus::WorkspaceTooSmall;
    }

    uint32_t* erased_data = ws_s.erased_data;
    uint32_t* surv_data = ws_s.surv_data;
    uint32_t* erased_parity = ws_s.erased_parity;
    uint32_t* surv_parity = ws_s.surv_parity;
    const uint8_t** srcs_buf = ws_s.srcs_buf;

    uint32_t ed = 0, sd = 0, ep = 0, sp = 0;
    for (uint32_t i = 0; i < cfg_.N; ++i) {
        if (erased_mask[i] != 0) {
            if (i < cfg_.K) erased_data[ed++] = i;
            else erased_parity[ep++] = i - cfg_.K;
        } else {
            if (i < cfg_.K) surv_data[sd++] = i;
            else surv_parity[sp++] = i - cfg_.K;
        }
    }

    const size_t cb = cfg_.chunk_bytes;
    if (is_raid5_fastpath_) {
        const uint32_t target = (ed > 0) ? erased_data[0] : cfg_.K;
        if (target == cfg_.K && mode == DecodeMode::RecoverDataOnly) {
            return CodecStatus::Ok;
        }
        uint32_t scnt = 0;
        for (uint32_t i = 0; i < cfg_.N; ++i) {
            if (i != target) srcs_buf[scnt++] = shards[i];
        }
        run_stripe_parallel(cfg_.K, shard_bytes, pool, [&](size_t off, size_t len) {
            for (size_t sub = 0; sub < len; sub += cb) {
                const size_t slen = std::min(cb, len - sub);
                for (uint32_t jb = 0; jb < scnt; jb += kSourceBatch) {
                    const uint32_t jcnt = std::min(kSourceBatch, scnt - jb);
                    raid5_xor_stripe(shards[target], srcs_buf + jb, jcnt, off + sub, slen,
                                     jb == 0);
                }
            }
        });
        return CodecStatus::Ok;
    }

    uint16_t* b_mat = ws_s.b_mat;
    uint16_t* b_inv = ws_s.b_inv;
    uint16_t* syn_mat = ws_s.syn_mat;
    uint8_t** dst_ptrs = ws_s.dst_ptrs;
    uint8_t** syn_wptrs = ws_s.syn_wptrs;
    const uint8_t** syn_rptrs = ws_s.syn_rptrs;
    const uint8_t** shifted_srcs = ws_s.shifted_srcs;
    uint8_t** shifted_dsts = ws_s.shifted_dsts;
    const bool has_syn_buf = ws_s.has_syn_buf;
    uint8_t* syn_buf = ws_s.syn_buf;
    const size_t syn_tile = ws_s.syn_tile;

    // Systematic Schur Complement decode in O(E_D^3) (100% zero heap allocations!).
    if (ed > 0) {
        if (sp < ed) {
            return CodecStatus::TooManyErasures;
        }
        for (uint32_t a = 0; a < ed; ++a) {
            const uint16_t* prow = parity_mat_.data() + static_cast<size_t>(surv_parity[a]) * cfg_.K;
            for (uint32_t b = 0; b < ed; ++b) {
                b_mat[static_cast<size_t>(a) * ed + b] = prow[erased_data[b]];
            }
        }
        if (!gf65536_invert_matrix_ws(b_mat, b_inv, ed, alpha_)) {
            return CodecStatus::InternalError;
        }
        for (uint32_t a = 0; a < ed; ++a) {
            dst_ptrs[a] = shards[erased_data[a]];
        }

        if (sd == 0) {
            for (uint32_t a = 0; a < ed; ++a) {
                syn_rptrs[a] = shards[cfg_.K + surv_parity[a]];
            }
            run_matmul_2d_parallel(cfg_.K, ed, shard_bytes, pool,
                                   [&](uint32_t r0, uint32_t rcnt, size_t off, size_t len) {
                                       gf65536_matmul_dispatch_range(
                                           dst_ptrs + r0, rcnt, syn_rptrs, ed,
                                           b_inv + static_cast<size_t>(r0) * ed, alpha_, off,
                                           len, planar_altmap_, cb);
                                   });
        } else {
            for (uint32_t c = 0; c < sd; ++c) {
                srcs_buf[c] = shards[surv_data[c]];
            }
            for (uint32_t a = 0; a < ed; ++a) {
                const uint16_t* prow =
                    parity_mat_.data() + static_cast<size_t>(surv_parity[a]) * cfg_.K;
                uint16_t* srow = syn_mat + static_cast<size_t>(a) * sd;
                for (uint32_t c = 0; c < sd; ++c) {
                    srow[c] = prow[surv_data[c]];
                }
            }

            const uint32_t active_t = compute_direct_active_threads(cfg_.K, shard_bytes, pool, ed);
            const bool use_two_phase =
                has_syn_buf &&
                (ed > 32u ||
                 (active_t > 1u && (shard_bytes / 64u) < active_t && ed > 1u));
            if (!use_two_phase) {
                run_stripe_parallel_active(active_t, shard_bytes, pool, [&](size_t off, size_t len) {
                    constexpr size_t kSub = 256;
                    alignas(64) uint8_t stack_syn[32u * kSub];
                    uint8_t* dst_sub_ptrs[32];
                    const uint8_t* syn_ptrs[32];

                    for (size_t outer = 0; outer < len; outer += cb) {
                        const size_t olen = std::min(cb, len - outer);
                        gf65536_matmul_dispatch_range(dst_ptrs, ed, srcs_buf, sd,
                                                      syn_mat, alpha_, off + outer, olen,
                                                      planar_altmap_, olen);
                        for (uint32_t a = 0; a < ed; ++a) {
                            const uint8_t* p_one[1] = {shards[cfg_.K + surv_parity[a]]};
                            raid5_xor_stripe(dst_ptrs[a], p_one, 1, off + outer, olen, false);
                        }
                        for (size_t sub = 0; sub < olen; sub += kSub) {
                            const size_t slen = std::min(kSub, olen - sub);
                            const size_t cur = off + outer + sub;
                            for (uint32_t a = 0; a < ed; ++a) {
                                uint8_t* buf = stack_syn + static_cast<size_t>(a) * slen;
                                copy_shard_avx2(buf, dst_ptrs[a] + cur, slen);
                                syn_ptrs[a] = buf;
                                dst_sub_ptrs[a] = dst_ptrs[a] + cur;
                            }
                            gf65536_matmul_dispatch_range(dst_sub_ptrs, ed, syn_ptrs,
                                                          ed, b_inv, alpha_, 0, slen,
                                                          planar_altmap_, slen);
                        }
                    }
                });
            } else {
                for (uint32_t a = 0; a < ed; ++a) {
                    syn_wptrs[a] = syn_buf + static_cast<size_t>(a) * syn_tile;
                    syn_rptrs[a] = syn_wptrs[a];
                }
                for (size_t s_off = 0u; s_off < shard_bytes; s_off += syn_tile) {
                    const size_t cur_len = std::min(syn_tile, shard_bytes - s_off);
                    for (uint32_t c = 0; c < sd; ++c) {
                        shifted_srcs[c] = srcs_buf[c] + s_off;
                    }
                    for (uint32_t a = 0; a < ed; ++a) {
                        shifted_dsts[a] = dst_ptrs[a] + s_off;
                    }
                    run_matmul_2d_parallel_active(
                        active_t, ed, cur_len, pool, [&](uint32_t r0, uint32_t rcnt, size_t off, size_t len) {
                            gf65536_matmul_dispatch_range(syn_wptrs + r0, rcnt, shifted_srcs, sd,
                                                          syn_mat + static_cast<size_t>(r0) * sd,
                                                          alpha_, off, len, planar_altmap_, cb);
                            for (uint32_t r = 0; r < rcnt; ++r) {
                                const uint8_t* p_one[1] = {shards[cfg_.K + surv_parity[r0 + r]] + s_off};
                                raid5_xor_stripe(syn_wptrs[r0 + r], p_one, 1, off, len, false);
                            }
                        });
                    run_matmul_2d_parallel_active(
                        active_t, ed, cur_len, pool, [&](uint32_t r0, uint32_t rcnt, size_t off, size_t len) {
                            gf65536_matmul_dispatch_range(shifted_dsts + r0, rcnt, syn_rptrs, ed,
                                                          b_inv + static_cast<size_t>(r0) * ed,
                                                          alpha_, off, len, planar_altmap_, cb);
                        });
                }
            }
        }
    }

    if (mode == DecodeMode::RecoverAllErased && ep > 0) {
        for (uint32_t r = 0; r < ep; ++r) {
            const uint32_t pidx = erased_parity[r];
            dst_ptrs[r] = shards[cfg_.K + pidx];
            std::memcpy(syn_mat + static_cast<size_t>(r) * cfg_.K,
                        parity_mat_.data() + static_cast<size_t>(pidx) * cfg_.K,
                        cfg_.K * sizeof(uint16_t));
        }
        run_matmul_2d_parallel(
            cfg_.K, ep, shard_bytes, pool, [&](uint32_t r0, uint32_t rcnt, size_t off, size_t len) {
                gf65536_matmul_dispatch_range(dst_ptrs + r0, rcnt, shards, cfg_.K,
                                              syn_mat + static_cast<size_t>(r0) * cfg_.K,
                                              alpha_, off, len, planar_altmap_, cb,
                                              /*row0_is_ones=*/(erased_parity[r0] == 0u),
                                              /*col0_is_ones=*/true);
            });
    }

    return CodecStatus::Ok;
}

ShardECWireDescriptor Regime0DirectGF65536::describe_shard_ec() const noexcept {
    ShardECWireDescriptor d{};
    d.family = ShardECFamily::DirectGF16;
    d.supports_verify = (cfg_.M > 0u);
    d.supports_correct = (cfg_.M > 0u);
    d.field_bits = 16u;
    d.sym_bytes = 2u;
    d.packet_bytes = 64u;
    d.planar_altmap = planar_altmap_;
    d.tower_alpha = alpha_;
    d.K = cfg_.K;
    d.R = cfg_.M;
    d.N = cfg_.N;
    d.eff_cap = 65536u;
    d.is_highrate = (cfg_.M <= cfg_.K);
    d.is_raid5 = is_raid5_fastpath_;
    d.direct_parity_mat_16 = parity_mat_.empty() ? nullptr : parity_mat_.data();
    return d;
}

CodecStatus Regime0DirectGF65536::verify_fused(const void* const* original_data,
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
    if (!prevalidated) {
        for (uint32_t j = 0u; j < cfg_.K; ++j) {
            if (!original_data[j]) return CodecStatus::InvalidArguments;
            if (!is_aligned64_ptr(original_data[j])) return CodecStatus::UnalignedBuffer;
        }
        for (uint32_t r = 0u; r < cfg_.M; ++r) {
            if (!recovery_data[r]) return CodecStatus::InvalidArguments;
            if (!is_aligned64_ptr(recovery_data[r])) return CodecStatus::UnalignedBuffer;
        }
    }

    const auto& sec = CHEETAH_R0_SEC_KERNELS();
    std::atomic<uint32_t> mismatch{0u};

    if (is_raid5_fastpath_) {
        const auto* p_rec = static_cast<const uint8_t*>(recovery_data[0]);
        if (cfg_.K == 1u) {
            const auto* d0 = static_cast<const uint8_t*>(original_data[0]);
            run_stripe_parallel(cfg_.K, shard_bytes, pool, [&](size_t off, size_t len) {
                constexpr size_t kSub = 4096u;
                for (size_t sub = 0u; sub < len; ) {
                    if (mismatch.load(std::memory_order_relaxed) != 0u) return;
                    const size_t slen = std::min(kSub, len - sub);
                    if (sec.xor_cmp_or_reduce(d0 + off + sub, p_rec + off + sub, slen) != 0u) {
                        mismatch.store(1u, std::memory_order_relaxed);
                        return;
                    }
                    sub += slen;
                }
            });
            out_match = (mismatch.load(std::memory_order_acquire) == 0u);
            return CodecStatus::Ok;
        }
        run_stripe_parallel(cfg_.K, shard_bytes, pool, [&](size_t off, size_t len) {
            constexpr size_t kSub = 4096u;
            alignas(64) uint8_t tmp[kSub];
            const uint8_t* bsrcs[kSourceBatch];
            for (size_t sub = 0u; sub < len; ) {
                if (mismatch.load(std::memory_order_relaxed) != 0u) return;
                const size_t slen = std::min(kSub, len - sub);
                const size_t cur = off + sub;
                for (uint32_t jb = 0u; jb < cfg_.K; jb += kSourceBatch) {
                    const uint32_t jcnt = std::min(kSourceBatch, cfg_.K - jb);
                    for (uint32_t u = 0u; u < jcnt; ++u) {
                        bsrcs[u] = static_cast<const uint8_t*>(original_data[jb + u]) + cur;
                    }
                    raid5_xor_stripe(tmp, bsrcs, jcnt, 0u, slen, jb == 0u);
                }
                if (sec.xor_cmp_or_reduce(tmp, p_rec + cur, slen) != 0u) {
                    mismatch.store(1u, std::memory_order_relaxed);
                    return;
                }
                sub += slen;
            }
        });
        out_match = (mismatch.load(std::memory_order_acquire) == 0u);
        return CodecStatus::Ok;
    }

    if (cfg_.K <= kDirectGF16VerifyStackMaxK) {
        // Single parallel dispatch over full shard_bytes (OPT-1) with 5-row GF16 tiles (0B WS!).
        run_matmul_2d_parallel(
            cfg_.K, cfg_.M, shard_bytes, pool,
            [&](uint32_t r0, uint32_t rcnt, size_t off, size_t len) {
                constexpr uint32_t kMaxRows = 5u;
                constexpr size_t kSub = 4096u;
                alignas(64) uint8_t tmp[kMaxRows * kSub];
                uint8_t* dst5[kMaxRows];
                for (uint32_t u = 0u; u < kMaxRows; ++u) dst5[u] = tmp + u * kSub;
                const uint8_t* wsrcs[kDirectGF16VerifyStackMaxK];
                for (size_t sub = 0u; sub < len; ) {
                    if (mismatch.load(std::memory_order_relaxed) != 0u) return;
                    const size_t slen = std::min(kSub, len - sub);
                    const size_t cur = off + sub;
                    for (uint32_t j = 0u; j < cfg_.K; ++j) {
                        wsrcs[j] = static_cast<const uint8_t*>(original_data[j]) + cur;
                    }
                    for (uint32_t dr = 0u; dr < rcnt; dr += kMaxRows) {
                        if (mismatch.load(std::memory_order_relaxed) != 0u) return;
                        const uint32_t rows = std::min<uint32_t>(kMaxRows, rcnt - dr);
                        const uint32_t r_abs = r0 + dr;
                        gf65536_matmul_dispatch_range(
                            dst5, rows, wsrcs, cfg_.K,
                            parity_mat_.data() + static_cast<size_t>(r_abs) * cfg_.K, alpha_, 0u,
                            slen, planar_altmap_, kSub, /*row0_is_ones=*/(r_abs == 0u),
                            /*col0_is_ones=*/true);
                        for (uint32_t u = 0u; u < rows; ++u) {
                            const auto* rec_u =
                                static_cast<const uint8_t*>(recovery_data[r_abs + u]) + cur;
                            if (sec.xor_cmp_or_reduce(dst5[u], rec_u, slen) != 0u) {
                                mismatch.store(1u, std::memory_order_relaxed);
                                return;
                            }
                        }
                    }
                    sub += slen;
                }
            });
        out_match = (mismatch.load(std::memory_order_acquire) == 0u);
        return CodecStatus::Ok;
    }

    // Large K > 1024 fallback: external scratch holds ONLY the K-entry pointer table!
    const size_t req_ws = verify_workspace_bytes(shard_bytes);
    if (req_ws == kWorkspaceOverflow || workspace.capacity_bytes() < req_ws) {
        return CodecStatus::WorkspaceTooSmall;
    }
    if (req_ws > 0u && (!workspace.data() || !is_aligned64_ptr(workspace.data()))) {
        return CodecStatus::UnalignedBuffer;
    }
    CheckedWorkspaceLayout lay(workspace.data(), workspace.capacity_bytes());
    const uint8_t** srcs_buf = lay.alloc_array<const uint8_t*>(cfg_.K);
    if (lay.overflow || !srcs_buf) return CodecStatus::WorkspaceTooSmall;

    constexpr size_t kBigTile = 8192u;
    for (size_t base = 0u; base < shard_bytes; ) {
        if (mismatch.load(std::memory_order_acquire) != 0u) break;
        const size_t cur_len = std::min(kBigTile, shard_bytes - base);
        for (uint32_t j = 0u; j < cfg_.K; ++j) {
            srcs_buf[j] = static_cast<const uint8_t*>(original_data[j]) + base;
        }
        run_matmul_2d_parallel(
            cfg_.K, cfg_.M, cur_len, pool, [&](uint32_t r0, uint32_t rcnt, size_t off, size_t len) {
                alignas(64) uint8_t tmp[2u * kBigTile];
                uint8_t* dst2[2] = {tmp, tmp + kBigTile};
                for (uint32_t dr = 0u; dr < rcnt; dr += 2u) {
                    if (mismatch.load(std::memory_order_relaxed) != 0u) return;
                    const uint32_t rows = std::min<uint32_t>(2u, rcnt - dr);
                    const uint32_t r_abs = r0 + dr;
                    gf65536_matmul_dispatch_range(
                        dst2, rows, srcs_buf, cfg_.K,
                        parity_mat_.data() + static_cast<size_t>(r_abs) * cfg_.K, alpha_, off, len,
                        planar_altmap_, kBigTile, /*row0_is_ones=*/(r_abs == 0u),
                        /*col0_is_ones=*/true);
                    for (uint32_t u = 0u; u < rows; ++u) {
                        const auto* rec_u =
                            static_cast<const uint8_t*>(recovery_data[r_abs + u]) + base + off;
                        if (sec.xor_cmp_or_reduce(dst2[u] + off, rec_u, len) != 0u) {
                            mismatch.store(1u, std::memory_order_relaxed);
                            return;
                        }
                    }
                }
            });
        base += cur_len;
    }
    out_match = (mismatch.load(std::memory_order_acquire) == 0u);
    return CodecStatus::Ok;
}

CodecStatus Regime0DirectGF65536::encode_slice_zero_null(const void* const* data_shards,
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
    for (uint32_t j = 0u; j < cfg_.K; ++j) {
        if (data_shards[j] != nullptr && !is_aligned64_ptr(data_shards[j])) {
            return CodecStatus::UnalignedBuffer;
        }
    }
    for (uint32_t r = 0u; r < cfg_.M; ++r) {
        if (!parity_out[r]) return CodecStatus::InvalidArguments;
        if (!is_aligned64_ptr(parity_out[r])) return CodecStatus::UnalignedBuffer;
    }

    const size_t req_ws = workspace_bytes(slice_bytes);
    if (req_ws == kWorkspaceOverflow || workspace.capacity_bytes() < req_ws) {
        return CodecStatus::WorkspaceTooSmall;
    }
    if (req_ws > 0u && (!workspace.data() || !is_aligned64_ptr(workspace.data()))) {
        return CodecStatus::UnalignedBuffer;
    }
    CheckedWorkspaceLayout lay(workspace.data(), workspace.capacity_bytes());
    const DirectGF65536Scratch ws_s =
        layout_direct_gf65536_ws(lay, cfg_.K, cfg_.M, cfg_.chunk_bytes, slice_bytes);
    if (lay.overflow) return CodecStatus::WorkspaceTooSmall;

    uint32_t sd = 0u;
    for (uint32_t j = 0u; j < cfg_.K; ++j) {
        if (data_shards[j] != nullptr) {
            ws_s.srcs_buf[sd] = static_cast<const uint8_t*>(data_shards[j]) + byte_offset;
            ws_s.surv_data[sd] = j;
            ++sd;
        }
    }
    if (sd == 0u) {
        for (uint32_t r = 0u; r < cfg_.M; ++r) std::memset(parity_out[r], 0, slice_bytes);
        return CodecStatus::Ok;
    }

    const size_t cb = cfg_.chunk_bytes;
    if (is_raid5_fastpath_) {
        run_stripe_parallel(sd, slice_bytes, pool, [&](size_t off, size_t len) {
            for (size_t sub = 0u; sub < len; sub += cb) {
                const size_t slen = std::min(cb, len - sub);
                for (uint32_t jb = 0u; jb < sd; jb += kSourceBatch) {
                    const uint32_t jcnt = std::min(kSourceBatch, sd - jb);
                    raid5_xor_stripe(parity_out[0], ws_s.srcs_buf + jb, jcnt, off + sub, slen,
                                     jb == 0u);
                }
            }
        });
        return CodecStatus::Ok;
    }

    const uint16_t* mat_ptr = parity_mat_.data();
    const bool col0_ones = (data_shards[0] != nullptr);
    if (sd < cfg_.K) {
        for (uint32_t r = 0u; r < cfg_.M; ++r) {
            const uint16_t* prow = parity_mat_.data() + static_cast<size_t>(r) * cfg_.K;
            uint16_t* drow = ws_s.syn_mat + static_cast<size_t>(r) * sd;
            for (uint32_t c = 0u; c < sd; ++c) drow[c] = prow[ws_s.surv_data[c]];
        }
        mat_ptr = ws_s.syn_mat;
    }
    run_matmul_2d_parallel(sd, cfg_.M, slice_bytes, pool,
                           [&](uint32_t r0, uint32_t rcnt, size_t off, size_t len) {
                               gf65536_matmul_dispatch_range(
                                   parity_out + r0, rcnt, ws_s.srcs_buf, sd,
                                   mat_ptr + static_cast<size_t>(r0) * sd, alpha_, off, len,
                                   planar_altmap_, cb, /*row0_is_ones=*/(r0 == 0u),
                                   /*col0_is_ones=*/col0_ones);
                           });
    return CodecStatus::Ok;
}

#if defined(CHEETAH_INSTANTIATE_AVX512_GFNI)
}  // namespace avx512_backend

std::unique_ptr<IErasureCodec> make_regime0_direct_gf256_avx512(
    uint32_t N,
    uint32_t K,
    uint32_t chunk_bytes) {
    return std::make_unique<avx512_backend::Regime0DirectGF256>(N, K, chunk_bytes);
}

std::unique_ptr<IErasureCodec> make_regime0_direct_gf65536_avx512(
    uint32_t N,
    uint32_t K,
    uint8_t alpha,
    bool planar_altmap,
    uint32_t chunk_bytes) {
    return std::make_unique<avx512_backend::Regime0DirectGF65536>(
        N, K, alpha, planar_altmap, chunk_bytes);
}
#endif

}  // namespace cheetah_core

#endif  // defined(__x86_64__) || defined(_M_X64)
