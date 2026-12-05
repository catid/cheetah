#include "fafft/regime0_direct.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <immintrin.h>
#include <stdexcept>

namespace fafft {

namespace {

inline constexpr size_t align64(size_t n) noexcept {
    return (n + 63u) & ~size_t(63u);
}

// Zero-allocation Gauss-Jordan inversion over GF(2^8).
// Overwrites `mat` in place; writes inverse into `inv`.
__attribute__((noinline, optimize("no-tree-vectorize"))) bool gf256_invert_matrix_ws(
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
__attribute__((noinline, optimize("no-tree-vectorize"))) bool gf65536_invert_matrix_ws(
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

inline size_t clamp_chunk_bytes(size_t req) noexcept {
    size_t c = (req == 0) ? kDefaultChunkBytes : req;
    c = (c + 63u) & ~size_t(63u);
    return std::max<size_t>(64u, c);
}

// ============================================================================
// Pure AVX2 Copy & RAID-5 Multi-Stream XOR Kernels (zero spills)
// ============================================================================

__attribute__((noinline)) void raid5_xor_stripe(uint8_t* __restrict dst,
                                                const uint8_t* const* __restrict srcs,
                                                uint32_t num_src,
                                                size_t offset,
                                                size_t len,
                                                bool first_batch) noexcept {
    if (num_src == 0 || len == 0) {
        if (first_batch && len > 0) {
            std::memset(dst + offset, 0, len);
        }
        return;
    }

    size_t pos = 0;
    // 128B (4 YMM) unrolled inner loop: keeps 4 accumulators live while streaming srcs once.
    for (; pos + 128 <= len; pos += 128) {
        const size_t cur = offset + pos;
        __m256i v0, v1, v2, v3;
        uint32_t j_start = 0;
        if (first_batch) {
            const uint8_t* s0 = srcs[0] + cur;
            v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0));
            v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + 32));
            v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + 64));
            v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + 96));
            j_start = 1;
        } else {
            uint8_t* d = dst + cur;
            v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d));
            v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d + 32));
            v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d + 64));
            v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d + 96));
        }
        for (uint32_t j = j_start; j < num_src; ++j) {
            const uint8_t* sj = srcs[j] + cur;
            v0 = _mm256_xor_si256(v0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sj)));
            v1 = _mm256_xor_si256(v1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sj + 32)));
            v2 = _mm256_xor_si256(v2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sj + 64)));
            v3 = _mm256_xor_si256(v3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sj + 96)));
        }
        uint8_t* d = dst + cur;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d), v0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + 32), v1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + 64), v2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + 96), v3);
    }

    // 32B tail.
    for (; pos + 32 <= len; pos += 32) {
        const size_t cur = offset + pos;
        __m256i v = first_batch
                        ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[0] + cur))
                        : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + cur));
        for (uint32_t j = first_batch ? 1u : 0u; j < num_src; ++j) {
            v = _mm256_xor_si256(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[j] + cur)));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + cur), v);
    }
    for (; pos < len; ++pos) {
        const size_t cur = offset + pos;
        uint8_t acc = first_batch ? srcs[0][cur] : dst[cur];
        for (uint32_t j = first_batch ? 1u : 0u; j < num_src; ++j) {
            acc ^= srcs[j][cur];
        }
        dst[cur] = acc;
    }
}

// ============================================================================
// Fused Single-Stream RAID-6 (P, Q) Kernel (11 YMM live, zero spills)
// ============================================================================

__attribute__((noinline)) void raid6_pq_stripe(uint8_t* __restrict dst_p,
                                               uint8_t* __restrict dst_q,
                                               const uint8_t* const* __restrict srcs,
                                               const uint8_t* __restrict coefs_q,
                                               uint32_t num_src,
                                               size_t offset,
                                               size_t len,
                                               bool first_batch) noexcept {
    if (num_src == 0 || len == 0) {
        if (first_batch && len > 0) {
            std::memset(dst_p + offset, 0, len);
            std::memset(dst_q + offset, 0, len);
        }
        return;
    }

    size_t pos = 0;
    // 128B (4 YMM P + 4 YMM Q + 3 temps = 11 YMM regs): reads each source shard ONCE!
    for (; pos + 128 <= len; pos += 128) {
        const size_t cur = offset + pos;
        __m256i p0, p1, p2, p3;
        __m256i q0, q1, q2, q3;
        if (first_batch) {
            p0 = p1 = p2 = p3 = _mm256_setzero_si256();
            q0 = q1 = q2 = q3 = _mm256_setzero_si256();
        } else {
            p0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_p + cur));
            p1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_p + cur + 32));
            p2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_p + cur + 64));
            p3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_p + cur + 96));
            q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_q + cur));
            q1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_q + cur + 32));
            q2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_q + cur + 64));
            q3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_q + cur + 96));
        }

        for (uint32_t j = 0; j < num_src; ++j) {
            const uint8_t* sj = srcs[j] + cur;
            const __m256i vc = _mm256_set1_epi8(static_cast<char>(coefs_q[j]));
            const __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sj));
            p0 = _mm256_xor_si256(p0, d0);
            q0 = _mm256_xor_si256(q0, _mm256_gf2p8mul_epi8(d0, vc));

            const __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sj + 32));
            p1 = _mm256_xor_si256(p1, d1);
            q1 = _mm256_xor_si256(q1, _mm256_gf2p8mul_epi8(d1, vc));

            const __m256i d2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sj + 64));
            p2 = _mm256_xor_si256(p2, d2);
            q2 = _mm256_xor_si256(q2, _mm256_gf2p8mul_epi8(d2, vc));

            const __m256i d3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sj + 96));
            p3 = _mm256_xor_si256(p3, d3);
            q3 = _mm256_xor_si256(q3, _mm256_gf2p8mul_epi8(d3, vc));
        }

        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_p + cur), p0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_p + cur + 32), p1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_p + cur + 64), p2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_p + cur + 96), p3);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_q + cur), q0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_q + cur + 32), q1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_q + cur + 64), q2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_q + cur + 96), q3);
    }

    // 32B tail.
    for (; pos + 32 <= len; pos += 32) {
        const size_t cur = offset + pos;
        __m256i p = first_batch ? _mm256_setzero_si256()
                                : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_p + cur));
        __m256i q = first_batch ? _mm256_setzero_si256()
                                : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_q + cur));
        for (uint32_t j = 0; j < num_src; ++j) {
            const __m256i d = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[j] + cur));
            const __m256i vc = _mm256_set1_epi8(static_cast<char>(coefs_q[j]));
            p = _mm256_xor_si256(p, d);
            q = _mm256_xor_si256(q, _mm256_gf2p8mul_epi8(d, vc));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_p + cur), p);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_q + cur), q);
    }
    for (; pos < len; ++pos) {
        const size_t cur = offset + pos;
        uint8_t p = first_batch ? 0u : dst_p[cur];
        uint8_t q = first_batch ? 0u : dst_q[cur];
        for (uint32_t j = 0; j < num_src; ++j) {
            const uint8_t d = srcs[j][cur];
            p ^= d;
            q ^= gf256_mul(coefs_q[j], d);
        }
        dst_p[cur] = p;
        dst_q[cur] = q;
    }
}

// Recover 2 data shards in-place from RAID-6 syndromes stored in (buf_a = S_P, buf_b = S_Q):
//   D_b = inv_diff * (ga * S_P ^ S_Q),  D_a = S_P ^ D_b.
__attribute__((noinline)) void raid6_solve_two_data_inplace_gfni(uint8_t* __restrict buf_a,
                                                                 uint8_t* __restrict buf_b,
                                                                 uint8_t coef_a_sp,
                                                                 uint8_t coef_inv_diff,
                                                                 size_t offset,
                                                                 size_t len) noexcept {
    const __m256i v_ga_inv = _mm256_set1_epi8(static_cast<char>(gf256_mul(coef_a_sp, coef_inv_diff)));
    const __m256i v_inv = _mm256_set1_epi8(static_cast<char>(coef_inv_diff));
    size_t pos = 0;
    for (; pos + 64 <= len; pos += 64) {
        const size_t cur = offset + pos;
        const __m256i sp0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf_a + cur));
        const __m256i sq0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf_b + cur));
        const __m256i sp1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf_a + cur + 32));
        const __m256i sq1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf_b + cur + 32));

        const __m256i db0 = _mm256_xor_si256(_mm256_gf2p8mul_epi8(sp0, v_ga_inv),
                                             _mm256_gf2p8mul_epi8(sq0, v_inv));
        const __m256i da0 = _mm256_xor_si256(sp0, db0);
        const __m256i db1 = _mm256_xor_si256(_mm256_gf2p8mul_epi8(sp1, v_ga_inv),
                                             _mm256_gf2p8mul_epi8(sq1, v_inv));
        const __m256i da1 = _mm256_xor_si256(sp1, db1);

        _mm256_storeu_si256(reinterpret_cast<__m256i*>(buf_a + cur), da0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(buf_b + cur), db0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(buf_a + cur + 32), da1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(buf_b + cur + 32), db1);
    }
    for (; pos < len; ++pos) {
        const size_t cur = offset + pos;
        const uint8_t p = buf_a[cur];
        const uint8_t q = buf_b[cur];
        const uint8_t db = gf256_mul(coef_inv_diff, gf256_add(gf256_mul(coef_a_sp, p), q));
        buf_b[cur] = db;
        buf_a[cur] = static_cast<uint8_t>(p ^ db);
    }
}

// ============================================================================
// Register-Blocked 8-bit GFNI Direct MatMul Kernels (zero inner-loop spills)
// ============================================================================

// Keeps `Rows` YMM accumulators live across the entire source stream j=0..num_src-1.
// col_mat layout: col_mat[j * Rows + r] = mat[row_r, j] (contiguous in L1d).
template <int Rows>
__attribute__((noinline)) void gf256_matmul_tile_32B(uint8_t* const* __restrict dsts,
                                                     const uint8_t* const* __restrict srcs,
                                                     const uint8_t* __restrict col_mat,
                                                     uint32_t num_src,
                                                     size_t offset,
                                                     size_t len,
                                                     bool first_batch) noexcept {
    static_assert(Rows >= 1 && Rows <= 12, "Keep <= 12 YMM accumulators for zero spills");
    for (size_t pos = 0; pos + 32 <= len; pos += 32) {
        const size_t cur = offset + pos;
        __m256i acc[Rows];
        for (int r = 0; r < Rows; ++r) {
            acc[r] = first_batch
                         ? _mm256_setzero_si256()
                         : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dsts[r] + cur));
        }
        const uint8_t* cm = col_mat;
        for (uint32_t j = 0; j < num_src; ++j, cm += Rows) {
            const __m256i sv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[j] + cur));
            for (int r = 0; r < Rows; ++r) {
                const __m256i vc = _mm256_set1_epi8(static_cast<char>(cm[r]));
                acc[r] = _mm256_xor_si256(acc[r], _mm256_gf2p8mul_epi8(sv, vc));
            }
        }
        for (int r = 0; r < Rows; ++r) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dsts[r] + cur), acc[r]);
        }
    }
}

// Wide unrolled variant for small residual row counts (Rows in {1, 2, 4}, Vecs in {2, 4}):
// keeps Rows * Vecs (4..8) YMM accumulators live per inner step.
template <int Rows, int Vecs>
__attribute__((noinline)) void gf256_matmul_tile_wide(uint8_t* const* __restrict dsts,
                                                      const uint8_t* const* __restrict srcs,
                                                      const uint8_t* __restrict col_mat,
                                                      uint32_t num_src,
                                                      size_t offset,
                                                      size_t len,
                                                      bool first_batch) noexcept {
    static_assert(Rows * Vecs <= 10);
    constexpr size_t kStep = static_cast<size_t>(Vecs) * 32u;
    size_t pos = 0;
    for (; pos + kStep <= len; pos += kStep) {
        const size_t cur = offset + pos;
        __m256i acc[Rows][Vecs];
        for (int r = 0; r < Rows; ++r) {
            for (int v = 0; v < Vecs; ++v) {
                acc[r][v] = first_batch
                                ? _mm256_setzero_si256()
                                : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
                                      dsts[r] + cur + static_cast<size_t>(v) * 32u));
            }
        }
        const uint8_t* cm = col_mat;
        for (uint32_t j = 0; j < num_src; ++j, cm += Rows) {
            const uint8_t* sj = srcs[j] + cur;
            for (int v = 0; v < Vecs; ++v) {
                const __m256i sv = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(sj + static_cast<size_t>(v) * 32u));
                for (int r = 0; r < Rows; ++r) {
                    const __m256i vc = _mm256_set1_epi8(static_cast<char>(cm[r]));
                    acc[r][v] = _mm256_xor_si256(acc[r][v], _mm256_gf2p8mul_epi8(sv, vc));
                }
            }
        }
        for (int r = 0; r < Rows; ++r) {
            for (int v = 0; v < Vecs; ++v) {
                _mm256_storeu_si256(
                    reinterpret_cast<__m256i*>(dsts[r] + cur + static_cast<size_t>(v) * 32u),
                    acc[r][v]);
            }
        }
    }
    if (pos < len) {
        gf256_matmul_tile_32B<Rows>(dsts, srcs, col_mat, num_src, offset + pos, len - pos, first_batch);
    }
}

void gf256_matmul_dispatch_range(uint8_t* const* dsts,
                                 uint32_t num_dst,
                                 const uint8_t* const* srcs,
                                 uint32_t num_src,
                                 const uint8_t* row_major_mat,
                                 size_t offset,
                                 size_t len,
                                 size_t chunk_bytes) noexcept {
    if (num_dst == 0 || len == 0) {
        return;
    }
    if (num_src == 0) {
        for (uint32_t r = 0; r < num_dst; ++r) {
            std::memset(dsts[r] + offset, 0, len);
        }
        return;
    }

    // Stack-allocated transposed tile coefficients (max 12 * 32 = 384 bytes, zero heap allocs).
    std::array<uint8_t, 12u * kSourceBatch> col_buf{};

    auto run_row_block = [&](uint32_t r0, uint32_t rcnt) {
        for (size_t c_off = 0; c_off < len; c_off += chunk_bytes) {
            const size_t c_len = std::min(chunk_bytes, len - c_off);
            const size_t vec_len = c_len & ~size_t(31u);
            for (uint32_t jb = 0; jb < num_src; jb += kSourceBatch) {
                const uint32_t jcnt = std::min(kSourceBatch, num_src - jb);
                for (uint32_t j = 0; j < jcnt; ++j) {
                    for (uint32_t r = 0; r < rcnt; ++r) {
                        col_buf[j * rcnt + r] =
                            row_major_mat[static_cast<size_t>(r0 + r) * num_src + (jb + j)];
                    }
                }
                const bool first = (jb == 0);
                if (vec_len > 0) {
                    uint8_t* const* d_ptr = dsts + r0;
                    const uint8_t* const* s_ptr = srcs + jb;
                    switch (rcnt) {
                        case 12:
                            gf256_matmul_tile_32B<12>(d_ptr, s_ptr, col_buf.data(), jcnt,
                                                      offset + c_off, vec_len, first);
                            break;
                        case 10:
                            gf256_matmul_tile_32B<10>(d_ptr, s_ptr, col_buf.data(), jcnt,
                                                      offset + c_off, vec_len, first);
                            break;
                        case 8:
                            gf256_matmul_tile_32B<8>(d_ptr, s_ptr, col_buf.data(), jcnt,
                                                     offset + c_off, vec_len, first);
                            break;
                        case 4:
                            gf256_matmul_tile_wide<4, 2>(d_ptr, s_ptr, col_buf.data(), jcnt,
                                                         offset + c_off, vec_len, first);
                            break;
                        case 2:
                            gf256_matmul_tile_wide<2, 4>(d_ptr, s_ptr, col_buf.data(), jcnt,
                                                         offset + c_off, vec_len, first);
                            break;
                        case 1:
                            gf256_matmul_tile_wide<1, 4>(d_ptr, s_ptr, col_buf.data(), jcnt,
                                                         offset + c_off, vec_len, first);
                            break;
                        default:
                            break;
                    }
                }
                // Scalar tail if c_len not multiple of 32.
                for (size_t pos = vec_len; pos < c_len; ++pos) {
                    const size_t cur = offset + c_off + pos;
                    for (uint32_t r = 0; r < rcnt; ++r) {
                        uint8_t acc = first ? 0u : dsts[r0 + r][cur];
                        for (uint32_t j = 0; j < jcnt; ++j) {
                            acc ^= gf256_mul(col_buf[j * rcnt + r], srcs[jb + j][cur]);
                        }
                        dsts[r0 + r][cur] = acc;
                    }
                }
            }
        }
    };

    uint32_t r = 0;
    while (r + 12u <= num_dst) { run_row_block(r, 12u); r += 12u; }
    while (r + 10u <= num_dst) { run_row_block(r, 10u); r += 10u; }
    while (r + 8u <= num_dst)  { run_row_block(r, 8u);  r += 8u;  }
    while (r + 4u <= num_dst)  { run_row_block(r, 4u);  r += 4u;  }
    while (r + 2u <= num_dst)  { run_row_block(r, 2u);  r += 2u;  }
    while (r + 1u <= num_dst)  { run_row_block(r, 1u);  r += 1u;  }
}

// ============================================================================
// Register-Blocked 16-bit Planar Tower GFNI Direct MatMul Kernels (zero spills)
// ============================================================================

struct PackedTowerCoef {
    uint8_t k0;
    uint8_t k1;
    uint8_t k2;
    uint8_t pad;
};

// Keeps 2*Rows (up to 10) planar YMM accumulators live across j = 0..num_src-1!
// Pre-folded 3-vgf2p8mulb (k0, k1, k2) with s_xor = s_lo ^ s_hi shared across all Rows.
template <int Rows, bool PlanarAltmap>
__attribute__((noinline)) void gf65536_matmul_tile_64B(uint8_t* const* __restrict dsts,
                                                       const uint8_t* const* __restrict srcs,
                                                       const PackedTowerCoef* __restrict col_mat,
                                                       uint32_t num_src,
                                                       size_t offset,
                                                       size_t len,
                                                       bool first_batch) noexcept {
    static_assert(Rows >= 1 && Rows <= 5, "Keep <= 10 planar YMM accumulators for zero spills");
    for (size_t pos = 0; pos + 64 <= len; pos += 64) {
        const size_t cur = offset + pos;
        __m256i acc_lo[Rows];
        __m256i acc_hi[Rows];
        for (int r = 0; r < Rows; ++r) {
            if (first_batch) {
                acc_lo[r] = _mm256_setzero_si256();
                acc_hi[r] = _mm256_setzero_si256();
            } else {
                const auto* dp = reinterpret_cast<const __m256i*>(dsts[r] + cur);
                if constexpr (PlanarAltmap) {
                    acc_lo[r] = _mm256_loadu_si256(dp);
                    acc_hi[r] = _mm256_loadu_si256(dp + 1);
                } else {
                    const PlanarVec32 p = tower_deinterleave_inlane_64B(
                        _mm256_loadu_si256(dp), _mm256_loadu_si256(dp + 1));
                    acc_lo[r] = p.lo;
                    acc_hi[r] = p.hi;
                }
            }
        }

        const PackedTowerCoef* cm = col_mat;
        for (uint32_t j = 0; j < num_src; ++j, cm += Rows) {
            const auto* sp = reinterpret_cast<const __m256i*>(srcs[j] + cur);
            __m256i s_lo, s_hi;
            if constexpr (PlanarAltmap) {
                s_lo = _mm256_loadu_si256(sp);
                s_hi = _mm256_loadu_si256(sp + 1);
            } else {
                const PlanarVec32 p = tower_deinterleave_inlane_64B(
                    _mm256_loadu_si256(sp), _mm256_loadu_si256(sp + 1));
                s_lo = p.lo;
                s_hi = p.hi;
            }
            const __m256i s_xor = _mm256_xor_si256(s_lo, s_hi);

            for (int r = 0; r < Rows; ++r) {
                const __m256i p0 = _mm256_gf2p8mul_epi8(
                    s_lo, _mm256_set1_epi8(static_cast<char>(cm[r].k0)));
                acc_lo[r] = _mm256_xor_si256(acc_lo[r], p0);
                acc_hi[r] = _mm256_xor_si256(acc_hi[r], p0);

                const __m256i p1 = _mm256_gf2p8mul_epi8(
                    s_hi, _mm256_set1_epi8(static_cast<char>(cm[r].k1)));
                acc_lo[r] = _mm256_xor_si256(acc_lo[r], p1);

                const __m256i p2 = _mm256_gf2p8mul_epi8(
                    s_xor, _mm256_set1_epi8(static_cast<char>(cm[r].k2)));
                acc_hi[r] = _mm256_xor_si256(acc_hi[r], p2);
            }
        }

        for (int r = 0; r < Rows; ++r) {
            auto* dp = reinterpret_cast<__m256i*>(dsts[r] + cur);
            if constexpr (PlanarAltmap) {
                _mm256_storeu_si256(dp, acc_lo[r]);
                _mm256_storeu_si256(dp + 1, acc_hi[r]);
            } else {
                __m256i out0, out1;
                tower_interleave_inlane_64B(PlanarVec32{acc_lo[r], acc_hi[r]}, out0, out1);
                _mm256_storeu_si256(dp, out0);
                _mm256_storeu_si256(dp + 1, out1);
            }
        }
    }
}

void gf65536_matmul_dispatch_range(uint8_t* const* dsts,
                                   uint32_t num_dst,
                                   const uint8_t* const* srcs,
                                   uint32_t num_src,
                                   const uint16_t* row_major_mat,
                                   uint8_t alpha,
                                   size_t offset,
                                   size_t len,
                                   bool planar_altmap,
                                   size_t chunk_bytes) noexcept {
    if (num_dst == 0 || len == 0) {
        return;
    }
    if (num_src == 0) {
        for (uint32_t r = 0; r < num_dst; ++r) {
            std::memset(dsts[r] + offset, 0, len);
        }
        return;
    }

    // Batch size kSourceBatch = 32 -> max 4 * 32 * 4B = 512 bytes on stack.
    std::array<PackedTowerCoef, 5u * kSourceBatch> col_buf{};

    auto run_row_block = [&](uint32_t r0, uint32_t rcnt) {
        for (size_t c_off = 0; c_off < len; c_off += chunk_bytes) {
            const size_t c_len = std::min(chunk_bytes, len - c_off);
            for (uint32_t jb = 0; jb < num_src; jb += kSourceBatch) {
                const uint32_t jcnt = std::min(kSourceBatch, num_src - jb);
                for (uint32_t j = 0; j < jcnt; ++j) {
                    for (uint32_t r = 0; r < rcnt; ++r) {
                        const uint16_t w =
                            row_major_mat[static_cast<size_t>(r0 + r) * num_src + (jb + j)];
                        const TowerTwiddle tw = make_tower_twiddle(w, alpha);
                        col_buf[j * rcnt + r] = PackedTowerCoef{tw.k0, tw.k1, tw.k2, 0};
                    }
                }
                const bool first = (jb == 0);
                uint8_t* const* d_ptr = dsts + r0;
                const uint8_t* const* s_ptr = srcs + jb;
                if (planar_altmap) {
                    switch (rcnt) {
                        case 5:
                            gf65536_matmul_tile_64B<5, true>(d_ptr, s_ptr, col_buf.data(), jcnt,
                                                             offset + c_off, c_len, first);
                            break;
                        case 4:
                            gf65536_matmul_tile_64B<4, true>(d_ptr, s_ptr, col_buf.data(), jcnt,
                                                             offset + c_off, c_len, first);
                            break;
                        case 2:
                            gf65536_matmul_tile_64B<2, true>(d_ptr, s_ptr, col_buf.data(), jcnt,
                                                             offset + c_off, c_len, first);
                            break;
                        case 1:
                            gf65536_matmul_tile_64B<1, true>(d_ptr, s_ptr, col_buf.data(), jcnt,
                                                             offset + c_off, c_len, first);
                            break;
                        default:
                            break;
                    }
                } else {
                    switch (rcnt) {
                        case 4:
                            gf65536_matmul_tile_64B<4, false>(d_ptr, s_ptr, col_buf.data(), jcnt,
                                                              offset + c_off, c_len, first);
                            break;
                        case 2:
                            gf65536_matmul_tile_64B<2, false>(d_ptr, s_ptr, col_buf.data(), jcnt,
                                                              offset + c_off, c_len, first);
                            break;
                        case 1:
                            gf65536_matmul_tile_64B<1, false>(d_ptr, s_ptr, col_buf.data(), jcnt,
                                                              offset + c_off, c_len, first);
                            break;
                        default:
                            break;
                    }
                }
            }
        }
    };

    // Planar ALTMAP keeps 5 planar rows (= 10 live YMM accumulators + 3 source + 2 scratch = 15 YMMs);
    // interleaved mode uses 4 planar rows (= 8 live YMM accumulators + shuffle mask) for zero spills.
    uint32_t r = 0;
    if (planar_altmap) {
        while (r + 5u <= num_dst) { run_row_block(r, 5u); r += 5u; }
    }
    while (r + 4u <= num_dst) { run_row_block(r, 4u); r += 4u; }
    while (r + 2u <= num_dst) { run_row_block(r, 2u); r += 2u; }
    while (r + 1u <= num_dst) { run_row_block(r, 1u); r += 1u; }
}

template <typename Fn>
void run_stripe_parallel(size_t shard_bytes, PinnedThreadPool* pool, Fn&& fn) {
    if (shard_bytes == 0) {
        return;
    }
    const size_t num_stripes = shard_bytes / 64u;
    if (!pool || pool->num_threads() <= 1u || num_stripes <= 1u) {
        fn(size_t{0}, shard_bytes);
        return;
    }
    pool->dispatch_shard_chunk_parallel(num_stripes, [&](const ThreadContext&, size_t sb, size_t se) {
        if (sb < se) {
            fn(sb * 64u, (se - sb) * 64u);
        }
    });
}

// Decouples thread partitioning (64B cache-line stripes, plus 2D row-tile x 64B-stripe
// splitting when num_stripes < num_threads && num_dst > 1) from inner L1d source tiling `cb`.
// Every task owns strictly distinct (dst_row, 64B_stripe) cache lines -> zero false sharing!
template <typename Fn>
void run_matmul_2d_parallel(uint32_t num_dst,
                            size_t shard_bytes,
                            PinnedThreadPool* pool,
                            Fn&& fn) {
    if (num_dst == 0 || shard_bytes == 0) {
        return;
    }
    const size_t num_stripes = shard_bytes / 64u;
    if (!pool || pool->num_threads() <= 1u || (num_stripes <= 1u && num_dst <= 1u)) {
        fn(uint32_t{0}, num_dst, size_t{0}, shard_bytes);
        return;
    }
    const size_t nt = pool->num_threads();
    if (num_stripes >= nt || num_dst == 1u) {
        pool->dispatch_shard_chunk_parallel(
            num_stripes, [&](const ThreadContext&, size_t sb, size_t se) {
                if (sb < se) {
                    fn(uint32_t{0}, num_dst, sb * 64u, (se - sb) * 64u);
                }
            });
        return;
    }
    const uint32_t want_row_tiles =
        std::min<uint32_t>(num_dst, static_cast<uint32_t>((nt + num_stripes - 1u) / num_stripes));
    const size_t total_tasks = static_cast<size_t>(want_row_tiles) * num_stripes;
    pool->dispatch_shard_chunk_parallel(total_tasks, [&](const ThreadContext&, size_t tb, size_t te) {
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

}  // namespace

// ============================================================================
// Public Kernel Functions
// ============================================================================

void regime0_copy_shard_avx2(uint8_t* dst, const uint8_t* src, size_t bytes) noexcept {
    if (dst == src || bytes == 0) {
        return;
    }
    size_t pos = 0;
    for (; pos + 128 <= bytes; pos += 128) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos + 32));
        const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos + 64));
        const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos + 96));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos), v0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos + 32), v1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos + 64), v2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos + 96), v3);
    }
    if (pos < bytes) {
        std::memcpy(dst + pos, src + pos, bytes - pos);
    }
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

    // Systematic Cauchy matrix C[r, j] = 1 / ((K + r) ^ j): every square submatrix is invertible!
    // Filled via a tiny no-vectorize helper so setup never spills YMM registers.
    auto fill_cauchy = [&]() __attribute__((noinline, optimize("no-tree-vectorize"))) {
        for (uint32_t r = 0; r < M; ++r) {
            const uint8_t xr = static_cast<uint8_t>(K + r);
            for (uint32_t j = 0; j < K; ++j) {
                const uint8_t yj = static_cast<uint8_t>(j);
                parity_mat_[static_cast<size_t>(r) * K + j] =
                    gf256_inv(static_cast<uint8_t>(xr ^ yj));
            }
        }
    };
    fill_cauchy();
}

size_t Regime0DirectGF256::workspace_bytes(size_t shard_bytes) const noexcept {
    const size_t K = cfg_.K;
    const size_t M = cfg_.M;
    if (M == 0u) return 0u;
    size_t total = 0u;
    total += align64(M * sizeof(uint32_t));            // erased_data
    total += align64(K * sizeof(uint32_t));            // surv_data
    total += align64(M * sizeof(uint32_t));            // erased_parity
    total += align64(M * sizeof(uint32_t));            // surv_parity
    total += align64(K * sizeof(const uint8_t*));      // srcs / sd_srcs
    total += align64(K * sizeof(uint8_t));             // raid6 coefs
    if (M >= 3u) {
        total += align64(M * M * sizeof(uint8_t));     // b_mat
        total += align64(M * M * sizeof(uint8_t));     // b_inv
        total += align64(M * K * sizeof(uint8_t));     // syn_mat / p_submat
        total += align64(M * sizeof(uint8_t*));        // dst_ptrs
        total += align64(M * sizeof(uint8_t*));        // syn_wptrs
        total += align64(M * sizeof(const uint8_t*));  // syn_rptrs
        if (M > 32u || shard_bytes < 8192u) {
            total += align64(M * shard_bytes);         // syn_buf
        }
    }
    return total;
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
    }
    for (uint32_t r = 0; r < cfg_.M; ++r) {
        if (!parity_shards[r]) return CodecStatus::InvalidArguments;
    }

    const size_t cb = cfg_.chunk_bytes;
    if (is_raid5_fastpath_) {
        run_stripe_parallel(shard_bytes, pool, [&](size_t off, size_t len) {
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
        run_stripe_parallel(shard_bytes, pool, [&](size_t off, size_t len) {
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

    run_matmul_2d_parallel(cfg_.M, shard_bytes, pool,
                           [&](uint32_t r0, uint32_t rcnt, size_t off, size_t len) {
                               gf256_matmul_dispatch_range(
                                   parity_shards + r0, rcnt, data_shards, cfg_.K,
                                   parity_mat_.data() + static_cast<size_t>(r0) * cfg_.K, off, len,
                                   cb);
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
    for (uint32_t i = 0; i < cfg_.N; ++i) {
        const bool need =
            (erased_mask[i] == 0) || (mode == DecodeMode::RecoverAllErased) || (i < cfg_.K);
        if (need && !shards[i]) return CodecStatus::InvalidArguments;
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
    if (req_ws > 0 && (!workspace.data() || workspace.capacity_bytes() < req_ws)) {
        return CodecStatus::WorkspaceTooSmall;
    }

    uint8_t* ws_cur = workspace.data();
    auto alloc_ws = [&](size_t bytes) noexcept -> uint8_t* {
        uint8_t* p = ws_cur;
        ws_cur += align64(bytes);
        return p;
    };

    uint32_t* erased_data = reinterpret_cast<uint32_t*>(alloc_ws(static_cast<size_t>(cfg_.M) * sizeof(uint32_t)));
    uint32_t* surv_data = reinterpret_cast<uint32_t*>(alloc_ws(static_cast<size_t>(cfg_.K) * sizeof(uint32_t)));
    uint32_t* erased_parity = reinterpret_cast<uint32_t*>(alloc_ws(static_cast<size_t>(cfg_.M) * sizeof(uint32_t)));
    uint32_t* surv_parity = reinterpret_cast<uint32_t*>(alloc_ws(static_cast<size_t>(cfg_.M) * sizeof(uint32_t)));
    const uint8_t** srcs_buf =
        reinterpret_cast<const uint8_t**>(alloc_ws(static_cast<size_t>(cfg_.K) * sizeof(const uint8_t*)));
    uint8_t* coefs_buf = alloc_ws(static_cast<size_t>(cfg_.K) * sizeof(uint8_t));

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
        run_stripe_parallel(shard_bytes, pool, [&](size_t off, size_t len) {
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
                run_stripe_parallel(shard_bytes, pool, [&](size_t off, size_t len) {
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
            run_stripe_parallel(shard_bytes, pool, [&](size_t off, size_t len) {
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
                run_stripe_parallel(shard_bytes, pool, [&](size_t off, size_t len) {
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
                    run_stripe_parallel(shard_bytes, pool, [&](size_t off, size_t len) {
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
                run_stripe_parallel(shard_bytes, pool, [&](size_t off, size_t len) {
                    gf256_matmul_dispatch_range(dst_a, 1, srcs_buf, scnt, coefs_buf, off, len, cb);
                });
                if (mode == DecodeMode::RecoverAllErased) {
                    run_stripe_parallel(shard_bytes, pool, [&](size_t off, size_t len) {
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

        run_stripe_parallel(shard_bytes, pool, [&](size_t off, size_t len) {
            for (size_t sub = 0; sub < len; sub += cb) {
                const size_t slen = std::min(cb, len - sub);
                if (rem_k == 0) {
                    regime0_copy_shard_avx2(shards[ea] + off + sub, shards[cfg_.K] + off + sub, slen);
                    regime0_copy_shard_avx2(shards[eb] + off + sub, shards[cfg_.K + 1] + off + sub,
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
    uint8_t* b_mat = alloc_ws(static_cast<size_t>(cfg_.M) * cfg_.M * sizeof(uint8_t));
    uint8_t* b_inv = alloc_ws(static_cast<size_t>(cfg_.M) * cfg_.M * sizeof(uint8_t));
    uint8_t* syn_mat = alloc_ws(static_cast<size_t>(cfg_.M) * cfg_.K * sizeof(uint8_t));
    uint8_t** dst_ptrs =
        reinterpret_cast<uint8_t**>(alloc_ws(static_cast<size_t>(cfg_.M) * sizeof(uint8_t*)));
    uint8_t** syn_wptrs =
        reinterpret_cast<uint8_t**>(alloc_ws(static_cast<size_t>(cfg_.M) * sizeof(uint8_t*)));
    const uint8_t** syn_rptrs =
        reinterpret_cast<const uint8_t**>(alloc_ws(static_cast<size_t>(cfg_.M) * sizeof(const uint8_t*)));
    const bool has_syn_buf = (cfg_.M > 32u || shard_bytes < 8192u);
    uint8_t* syn_buf = has_syn_buf ? alloc_ws(static_cast<size_t>(cfg_.M) * shard_bytes) : nullptr;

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
            run_matmul_2d_parallel(ed, shard_bytes, pool,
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

            const bool use_two_phase =
                has_syn_buf &&
                (ed > 32u ||
                 (pool != nullptr && pool->num_threads() > 1u &&
                  (shard_bytes / 64u) < pool->num_threads() && ed > 1u));
            if (!use_two_phase) {
                // 1D fused L1d-local syndrome + B^{-1} solve (ed <= 32, stack-only, zero allocs!).
                run_stripe_parallel(shard_bytes, pool, [&](size_t off, size_t len) {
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
                                regime0_copy_shard_avx2(buf, dst_ptrs[a] + cur, slen);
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
                    syn_wptrs[a] = syn_buf + static_cast<size_t>(a) * shard_bytes;
                    syn_rptrs[a] = syn_wptrs[a];
                }
                run_matmul_2d_parallel(
                    ed, shard_bytes, pool, [&](uint32_t r0, uint32_t rcnt, size_t off, size_t len) {
                        gf256_matmul_dispatch_range(syn_wptrs + r0, rcnt, srcs_buf, sd,
                                                    syn_mat + static_cast<size_t>(r0) * sd,
                                                    off, len, cb);
                        for (uint32_t r = 0; r < rcnt; ++r) {
                            const uint8_t* p_one[1] = {shards[cfg_.K + surv_parity[r0 + r]]};
                            raid5_xor_stripe(syn_wptrs[r0 + r], p_one, 1, off, len, false);
                        }
                    });
                run_matmul_2d_parallel(
                    ed, shard_bytes, pool, [&](uint32_t r0, uint32_t rcnt, size_t off, size_t len) {
                        gf256_matmul_dispatch_range(dst_ptrs + r0, rcnt, syn_rptrs, ed,
                                                    b_inv + static_cast<size_t>(r0) * ed, off,
                                                    len, cb);
                    });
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
            ep, shard_bytes, pool, [&](uint32_t r0, uint32_t rcnt, size_t off, size_t len) {
                gf256_matmul_dispatch_range(dst_ptrs + r0, rcnt, shards, cfg_.K,
                                            syn_mat + static_cast<size_t>(r0) * cfg_.K, off,
                                            len, cb);
            });
    }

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

    // Systematic Cauchy matrix C[r, j] = 1 / ((K + r) ^ j) over GF(2^16).
    for (uint32_t r = 0; r < M; ++r) {
        const uint16_t xr = static_cast<uint16_t>(K + r);
        for (uint32_t j = 0; j < K; ++j) {
            const uint16_t yj = static_cast<uint16_t>(j);
            parity_mat_[static_cast<size_t>(r) * K + j] =
                tower_inv(static_cast<uint16_t>(xr ^ yj), alpha_);
        }
    }
}

size_t Regime0DirectGF65536::workspace_bytes(size_t shard_bytes) const noexcept {
    const size_t K = cfg_.K;
    const size_t M = cfg_.M;
    if (M == 0u) return 0u;
    size_t total = 0u;
    total += align64(M * sizeof(uint32_t));            // erased_data
    total += align64(K * sizeof(uint32_t));            // surv_data
    total += align64(M * sizeof(uint32_t));            // erased_parity
    total += align64(M * sizeof(uint32_t));            // surv_parity
    total += align64(K * sizeof(const uint8_t*));      // srcs / sd_srcs
    if (M >= 2u) {
        total += align64(M * M * sizeof(uint16_t));    // b_mat
        total += align64(M * M * sizeof(uint16_t));    // b_inv
        total += align64(M * K * sizeof(uint16_t));    // syn_mat / p_submat
        total += align64(M * sizeof(uint8_t*));        // dst_ptrs
        total += align64(M * sizeof(uint8_t*));        // syn_wptrs
        total += align64(M * sizeof(const uint8_t*));  // syn_rptrs
        if (M > 32u || shard_bytes < 8192u) {
            total += align64(M * shard_bytes);         // syn_buf
        }
    }
    return total;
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
    }
    for (uint32_t r = 0; r < cfg_.M; ++r) {
        if (!parity_shards[r]) return CodecStatus::InvalidArguments;
    }

    const size_t cb = cfg_.chunk_bytes;
    if (is_raid5_fastpath_) {
        run_stripe_parallel(shard_bytes, pool, [&](size_t off, size_t len) {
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

    run_matmul_2d_parallel(cfg_.M, shard_bytes, pool,
                           [&](uint32_t r0, uint32_t rcnt, size_t off, size_t len) {
                               gf65536_matmul_dispatch_range(
                                   parity_shards + r0, rcnt, data_shards, cfg_.K,
                                   parity_mat_.data() + static_cast<size_t>(r0) * cfg_.K, alpha_,
                                   off, len, planar_altmap_, cb);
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
    for (uint32_t i = 0; i < cfg_.N; ++i) {
        const bool need =
            (erased_mask[i] == 0) || (mode == DecodeMode::RecoverAllErased) || (i < cfg_.K);
        if (need && !shards[i]) return CodecStatus::InvalidArguments;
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
    if (req_ws > 0 && (!workspace.data() || workspace.capacity_bytes() < req_ws)) {
        return CodecStatus::WorkspaceTooSmall;
    }

    uint8_t* ws_cur = workspace.data();
    auto alloc_ws = [&](size_t bytes) noexcept -> uint8_t* {
        uint8_t* p = ws_cur;
        ws_cur += align64(bytes);
        return p;
    };

    uint32_t* erased_data = reinterpret_cast<uint32_t*>(alloc_ws(static_cast<size_t>(cfg_.M) * sizeof(uint32_t)));
    uint32_t* surv_data = reinterpret_cast<uint32_t*>(alloc_ws(static_cast<size_t>(cfg_.K) * sizeof(uint32_t)));
    uint32_t* erased_parity = reinterpret_cast<uint32_t*>(alloc_ws(static_cast<size_t>(cfg_.M) * sizeof(uint32_t)));
    uint32_t* surv_parity = reinterpret_cast<uint32_t*>(alloc_ws(static_cast<size_t>(cfg_.M) * sizeof(uint32_t)));
    const uint8_t** srcs_buf =
        reinterpret_cast<const uint8_t**>(alloc_ws(static_cast<size_t>(cfg_.K) * sizeof(const uint8_t*)));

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
        run_stripe_parallel(shard_bytes, pool, [&](size_t off, size_t len) {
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

    uint16_t* b_mat =
        reinterpret_cast<uint16_t*>(alloc_ws(static_cast<size_t>(cfg_.M) * cfg_.M * sizeof(uint16_t)));
    uint16_t* b_inv =
        reinterpret_cast<uint16_t*>(alloc_ws(static_cast<size_t>(cfg_.M) * cfg_.M * sizeof(uint16_t)));
    uint16_t* syn_mat =
        reinterpret_cast<uint16_t*>(alloc_ws(static_cast<size_t>(cfg_.M) * cfg_.K * sizeof(uint16_t)));
    uint8_t** dst_ptrs =
        reinterpret_cast<uint8_t**>(alloc_ws(static_cast<size_t>(cfg_.M) * sizeof(uint8_t*)));
    uint8_t** syn_wptrs =
        reinterpret_cast<uint8_t**>(alloc_ws(static_cast<size_t>(cfg_.M) * sizeof(uint8_t*)));
    const uint8_t** syn_rptrs =
        reinterpret_cast<const uint8_t**>(alloc_ws(static_cast<size_t>(cfg_.M) * sizeof(const uint8_t*)));
    const bool has_syn_buf = (cfg_.M > 32u || shard_bytes < 8192u);
    uint8_t* syn_buf = has_syn_buf ? alloc_ws(static_cast<size_t>(cfg_.M) * shard_bytes) : nullptr;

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
            run_matmul_2d_parallel(ed, shard_bytes, pool,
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

            const bool use_two_phase =
                has_syn_buf &&
                (ed > 32u ||
                 (pool != nullptr && pool->num_threads() > 1u &&
                  (shard_bytes / 64u) < pool->num_threads() && ed > 1u));
            if (!use_two_phase) {
                run_stripe_parallel(shard_bytes, pool, [&](size_t off, size_t len) {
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
                                regime0_copy_shard_avx2(buf, dst_ptrs[a] + cur, slen);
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
                    syn_wptrs[a] = syn_buf + static_cast<size_t>(a) * shard_bytes;
                    syn_rptrs[a] = syn_wptrs[a];
                }
                run_matmul_2d_parallel(
                    ed, shard_bytes, pool, [&](uint32_t r0, uint32_t rcnt, size_t off, size_t len) {
                        gf65536_matmul_dispatch_range(syn_wptrs + r0, rcnt, srcs_buf, sd,
                                                      syn_mat + static_cast<size_t>(r0) * sd,
                                                      alpha_, off, len, planar_altmap_, cb);
                        for (uint32_t r = 0; r < rcnt; ++r) {
                            const uint8_t* p_one[1] = {shards[cfg_.K + surv_parity[r0 + r]]};
                            raid5_xor_stripe(syn_wptrs[r0 + r], p_one, 1, off, len, false);
                        }
                    });
                run_matmul_2d_parallel(
                    ed, shard_bytes, pool, [&](uint32_t r0, uint32_t rcnt, size_t off, size_t len) {
                        gf65536_matmul_dispatch_range(dst_ptrs + r0, rcnt, syn_rptrs, ed,
                                                      b_inv + static_cast<size_t>(r0) * ed,
                                                      alpha_, off, len, planar_altmap_, cb);
                    });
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
            ep, shard_bytes, pool, [&](uint32_t r0, uint32_t rcnt, size_t off, size_t len) {
                gf65536_matmul_dispatch_range(dst_ptrs + r0, rcnt, shards, cfg_.K,
                                              syn_mat + static_cast<size_t>(r0) * cfg_.K,
                                              alpha_, off, len, planar_altmap_, cb);
            });
    }

    return CodecStatus::Ok;
}

}  // namespace fafft
