#include "fafft/regime2b_tower_lch.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <immintrin.h>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace fafft {

namespace {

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

// Scalar FWHT modulo 65535 (isolated from auto-vectorization so setup/locator never spills YMMs).
__attribute__((noinline, optimize("no-tree-vectorize"))) void fwht_mod_65535(
    uint16_t* data, uint32_t n) noexcept {
    for (uint32_t dist = 1u; dist < n; dist <<= 1) {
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

__attribute__((noinline, optimize("no-tree-vectorize"))) uint16_t find_primitive_tower_element(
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

    __attribute__((noinline, optimize("no-tree-vectorize"))) explicit TowerLogExpTables(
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

__attribute__((noinline)) void barrier_sync_r2b(SpinBarrier* bar) noexcept {
    if (bar != nullptr) {
        bar->arrive_and_wait();
    }
}

// ============================================================================
// Ingress / Egress Shards: Zero-Shuffle 64B ALTMAP, Interleaved, GL_8, NT-Store
// ============================================================================

__attribute__((noinline)) void copy_mem_avx2(uint8_t* __restrict dst,
                                             const uint8_t* __restrict src,
                                             size_t bytes) noexcept {
    if (dst == src || bytes == 0) return;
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
    for (; pos + 32 <= bytes; pos += 32) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos), v);
    }
}

__attribute__((noinline)) void store_mem_nt_avx2(uint8_t* __restrict dst,
                                                 const uint8_t* __restrict src,
                                                 size_t bytes) noexcept {
    if ((reinterpret_cast<uintptr_t>(dst) & 31u) != 0) {
        copy_mem_avx2(dst, src, bytes);
        return;
    }
    size_t pos = 0;
    for (; pos + 128 <= bytes; pos += 128) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos + 32));
        const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos + 64));
        const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos + 96));
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + pos), v0);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + pos + 32), v1);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + pos + 64), v2);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + pos + 96), v3);
    }
    for (; pos + 32 <= bytes; pos += 32) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + pos), v);
    }
}

__attribute__((noinline)) void copy_deinterleave_64B(uint8_t* __restrict dst_planar,
                                                     const uint8_t* __restrict src_interleaved,
                                                     size_t bytes) noexcept {
    for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
        const auto* sp = reinterpret_cast<const __m256i*>(src_interleaved + pos);
        auto* dp = reinterpret_cast<__m256i*>(dst_planar + pos);
        const PlanarVec32 p =
            tower_deinterleave_inlane_64B(_mm256_loadu_si256(sp), _mm256_loadu_si256(sp + 1));
        _mm256_storeu_si256(dp, p.lo);
        _mm256_storeu_si256(dp + 1, p.hi);
    }
}

__attribute__((noinline)) void copy_interleave_64B(uint8_t* __restrict dst_interleaved,
                                                   const uint8_t* __restrict src_planar,
                                                   size_t bytes,
                                                   bool nt_store) noexcept {
    const bool use_nt = nt_store && ((reinterpret_cast<uintptr_t>(dst_interleaved) & 31u) == 0);
    if (use_nt) {
        for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
            const auto* sp = reinterpret_cast<const __m256i*>(src_planar + pos);
            auto* dp = reinterpret_cast<__m256i*>(dst_interleaved + pos);
            __m256i o0, o1;
            tower_interleave_inlane_64B(
                PlanarVec32{_mm256_loadu_si256(sp), _mm256_loadu_si256(sp + 1)}, o0, o1);
            _mm256_stream_si256(dp, o0);
            _mm256_stream_si256(dp + 1, o1);
        }
    } else {
        for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
            const auto* sp = reinterpret_cast<const __m256i*>(src_planar + pos);
            auto* dp = reinterpret_cast<__m256i*>(dst_interleaved + pos);
            __m256i o0, o1;
            tower_interleave_inlane_64B(
                PlanarVec32{_mm256_loadu_si256(sp), _mm256_loadu_si256(sp + 1)}, o0, o1);
            _mm256_storeu_si256(dp, o0);
            _mm256_storeu_si256(dp + 1, o1);
        }
    }
}

__attribute__((noinline)) void apply_gl8_affine_inplace(uint8_t* __restrict buf,
                                                        uint64_t mat,
                                                        size_t bytes) noexcept {
    const __m256i vm = gf256_affine_broadcast(mat);
    size_t pos = 0;
    for (; pos + 128 <= bytes; pos += 128) {
        auto* p = reinterpret_cast<__m256i*>(buf + pos);
        const __m256i v0 = gf256_linear_vec(_mm256_loadu_si256(p), vm);
        const __m256i v1 = gf256_linear_vec(_mm256_loadu_si256(p + 1), vm);
        const __m256i v2 = gf256_linear_vec(_mm256_loadu_si256(p + 2), vm);
        const __m256i v3 = gf256_linear_vec(_mm256_loadu_si256(p + 3), vm);
        _mm256_storeu_si256(p, v0);
        _mm256_storeu_si256(p + 1, v1);
        _mm256_storeu_si256(p + 2, v2);
        _mm256_storeu_si256(p + 3, v3);
    }
    for (; pos + 32 <= bytes; pos += 32) {
        auto* p = reinterpret_cast<__m256i*>(buf + pos);
        _mm256_storeu_si256(p, gf256_linear_vec(_mm256_loadu_si256(p), vm));
    }
}

__attribute__((noinline)) void xor_mem_avx2(uint8_t* __restrict dst,
                                            const uint8_t* __restrict src,
                                            size_t bytes) noexcept {
    size_t pos = 0;
    for (; pos + 128 <= bytes; pos += 128) {
        auto* dp = reinterpret_cast<__m256i*>(dst + pos);
        const auto* sp = reinterpret_cast<const __m256i*>(src + pos);
        const __m256i d0 = _mm256_xor_si256(_mm256_loadu_si256(dp), _mm256_loadu_si256(sp));
        const __m256i d1 = _mm256_xor_si256(_mm256_loadu_si256(dp + 1), _mm256_loadu_si256(sp + 1));
        const __m256i d2 = _mm256_xor_si256(_mm256_loadu_si256(dp + 2), _mm256_loadu_si256(sp + 2));
        const __m256i d3 = _mm256_xor_si256(_mm256_loadu_si256(dp + 3), _mm256_loadu_si256(sp + 3));
        _mm256_storeu_si256(dp, d0);
        _mm256_storeu_si256(dp + 1, d1);
        _mm256_storeu_si256(dp + 2, d2);
        _mm256_storeu_si256(dp + 3, d3);
    }
    for (; pos + 32 <= bytes; pos += 32) {
        auto* dp = reinterpret_cast<__m256i*>(dst + pos);
        const auto* sp = reinterpret_cast<const __m256i*>(src + pos);
        _mm256_storeu_si256(dp, _mm256_xor_si256(_mm256_loadu_si256(dp), _mm256_loadu_si256(sp)));
    }
}

__attribute__((noinline)) void unit_bfly_fwd_avx2(uint8_t* __restrict x,
                                                  uint8_t* __restrict y,
                                                  size_t bytes) noexcept {
    // x' = x ^ y, y' = x (0 muls, 1 XOR + swap!)
    size_t pos = 0;
    for (; pos + 128 <= bytes; pos += 128) {
        auto* xp = reinterpret_cast<__m256i*>(x + pos);
        auto* yp = reinterpret_cast<__m256i*>(y + pos);
        const __m256i x0 = _mm256_loadu_si256(xp);
        const __m256i y0 = _mm256_loadu_si256(yp);
        const __m256i x1 = _mm256_loadu_si256(xp + 1);
        const __m256i y1 = _mm256_loadu_si256(yp + 1);
        const __m256i x2 = _mm256_loadu_si256(xp + 2);
        const __m256i y2 = _mm256_loadu_si256(yp + 2);
        const __m256i x3 = _mm256_loadu_si256(xp + 3);
        const __m256i y3 = _mm256_loadu_si256(yp + 3);
        _mm256_storeu_si256(xp, _mm256_xor_si256(x0, y0));
        _mm256_storeu_si256(yp, x0);
        _mm256_storeu_si256(xp + 1, _mm256_xor_si256(x1, y1));
        _mm256_storeu_si256(yp + 1, x1);
        _mm256_storeu_si256(xp + 2, _mm256_xor_si256(x2, y2));
        _mm256_storeu_si256(yp + 2, x2);
        _mm256_storeu_si256(xp + 3, _mm256_xor_si256(x3, y3));
        _mm256_storeu_si256(yp + 3, x3);
    }
    for (; pos + 32 <= bytes; pos += 32) {
        auto* xp = reinterpret_cast<__m256i*>(x + pos);
        auto* yp = reinterpret_cast<__m256i*>(y + pos);
        const __m256i vx = _mm256_loadu_si256(xp);
        const __m256i vy = _mm256_loadu_si256(yp);
        _mm256_storeu_si256(xp, _mm256_xor_si256(vx, vy));
        _mm256_storeu_si256(yp, vx);
    }
}

__attribute__((noinline)) void unit_bfly_inv_avx2(uint8_t* __restrict x,
                                                  uint8_t* __restrict y,
                                                  size_t bytes) noexcept {
    // y' = x ^ y, x' = old_y (0 muls, 1 XOR + swap!)
    size_t pos = 0;
    for (; pos + 128 <= bytes; pos += 128) {
        auto* xp = reinterpret_cast<__m256i*>(x + pos);
        auto* yp = reinterpret_cast<__m256i*>(y + pos);
        const __m256i x0 = _mm256_loadu_si256(xp);
        const __m256i y0 = _mm256_loadu_si256(yp);
        const __m256i x1 = _mm256_loadu_si256(xp + 1);
        const __m256i y1 = _mm256_loadu_si256(yp + 1);
        const __m256i x2 = _mm256_loadu_si256(xp + 2);
        const __m256i y2 = _mm256_loadu_si256(yp + 2);
        const __m256i x3 = _mm256_loadu_si256(xp + 3);
        const __m256i y3 = _mm256_loadu_si256(yp + 3);
        _mm256_storeu_si256(xp, y0);
        _mm256_storeu_si256(yp, _mm256_xor_si256(x0, y0));
        _mm256_storeu_si256(xp + 1, y1);
        _mm256_storeu_si256(yp + 1, _mm256_xor_si256(x1, y1));
        _mm256_storeu_si256(xp + 2, y2);
        _mm256_storeu_si256(yp + 2, _mm256_xor_si256(x2, y2));
        _mm256_storeu_si256(xp + 3, y3);
        _mm256_storeu_si256(yp + 3, _mm256_xor_si256(x3, y3));
    }
    for (; pos + 32 <= bytes; pos += 32) {
        auto* xp = reinterpret_cast<__m256i*>(x + pos);
        auto* yp = reinterpret_cast<__m256i*>(y + pos);
        const __m256i vx = _mm256_loadu_si256(xp);
        const __m256i vy = _mm256_loadu_si256(yp);
        _mm256_storeu_si256(xp, vy);
        _mm256_storeu_si256(yp, _mm256_xor_si256(vx, vy));
    }
}

__attribute__((noinline)) void raid5_xor_batch_avx2(uint8_t* __restrict dst,
                                                    const uint8_t* const* __restrict srcs,
                                                    uint32_t num_src,
                                                    size_t offset,
                                                    size_t len,
                                                    bool first_batch,
                                                    bool nt_store) noexcept {
    if (num_src == 0 || len == 0) {
        if (first_batch && len > 0) std::memset(dst + offset, 0, len);
        return;
    }
    const bool use_nt = nt_store && ((reinterpret_cast<uintptr_t>(dst + offset) & 31u) == 0);
    size_t pos = 0;
    for (; pos + 128 <= len; pos += 128) {
        const size_t cur = offset + pos;
        __m256i v0, v1, v2, v3;
        uint32_t j_start = 0;
        if (first_batch) {
            const auto* s0 = reinterpret_cast<const __m256i*>(srcs[0] + cur);
            v0 = _mm256_loadu_si256(s0);
            v1 = _mm256_loadu_si256(s0 + 1);
            v2 = _mm256_loadu_si256(s0 + 2);
            v3 = _mm256_loadu_si256(s0 + 3);
            j_start = 1;
        } else {
            const auto* d0 = reinterpret_cast<const __m256i*>(dst + cur);
            v0 = _mm256_loadu_si256(d0);
            v1 = _mm256_loadu_si256(d0 + 1);
            v2 = _mm256_loadu_si256(d0 + 2);
            v3 = _mm256_loadu_si256(d0 + 3);
        }
        for (uint32_t j = j_start; j < num_src; ++j) {
            const auto* sj = reinterpret_cast<const __m256i*>(srcs[j] + cur);
            v0 = _mm256_xor_si256(v0, _mm256_loadu_si256(sj));
            v1 = _mm256_xor_si256(v1, _mm256_loadu_si256(sj + 1));
            v2 = _mm256_xor_si256(v2, _mm256_loadu_si256(sj + 2));
            v3 = _mm256_xor_si256(v3, _mm256_loadu_si256(sj + 3));
        }
        auto* dp = reinterpret_cast<__m256i*>(dst + cur);
        if (use_nt) {
            _mm256_stream_si256(dp, v0);
            _mm256_stream_si256(dp + 1, v1);
            _mm256_stream_si256(dp + 2, v2);
            _mm256_stream_si256(dp + 3, v3);
        } else {
            _mm256_storeu_si256(dp, v0);
            _mm256_storeu_si256(dp + 1, v1);
            _mm256_storeu_si256(dp + 2, v2);
            _mm256_storeu_si256(dp + 3, v3);
        }
    }
    for (; pos + 32 <= len; pos += 32) {
        const size_t cur = offset + pos;
        __m256i v = first_batch
                        ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[0] + cur))
                        : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + cur));
        for (uint32_t j = first_batch ? 1u : 0u; j < num_src; ++j) {
            v = _mm256_xor_si256(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[j] + cur)));
        }
        auto* dp = reinterpret_cast<__m256i*>(dst + cur);
        if (use_nt) _mm256_stream_si256(dp, v);
        else _mm256_storeu_si256(dp, v);
    }
}

// ============================================================================
// Pure-GF(2^8) Subfield Butterflies (Plane-Decoupled on 64B ALTMAP, 0 Spills)
// ============================================================================

template <bool DoPrefetch>
__attribute__((noinline)) void sub_r2_fwd_gfni_impl(uint8_t* __restrict x,
                                                    uint8_t* __restrict y,
                                                    uint8_t w8,
                                                    size_t bytes,
                                                    size_t pf_bytes,
                                                    uint8_t unroll) noexcept {
    const __m256i vw = gf256_broadcast_u8(w8);
    size_t pos = 0;
    if (unroll >= 2u) {
        for (; pos + 128 <= bytes; pos += 128) {
            if constexpr (DoPrefetch) {
                _mm_prefetch(reinterpret_cast<const char*>(x + pos + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(y + pos + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(x + pos + 64 + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(y + pos + 64 + pf_bytes), _MM_HINT_T0);
            }
            auto* xp = reinterpret_cast<__m256i*>(x + pos);
            auto* yp = reinterpret_cast<__m256i*>(y + pos);
            const __m256i y0 = _mm256_loadu_si256(yp);
            const __m256i y1 = _mm256_loadu_si256(yp + 1);
            const __m256i y2 = _mm256_loadu_si256(yp + 2);
            const __m256i y3 = _mm256_loadu_si256(yp + 3);
            const __m256i x0 = _mm256_xor_si256(_mm256_loadu_si256(xp), _mm256_gf2p8mul_epi8(y0, vw));
            const __m256i x1 = _mm256_xor_si256(_mm256_loadu_si256(xp + 1), _mm256_gf2p8mul_epi8(y1, vw));
            const __m256i x2 = _mm256_xor_si256(_mm256_loadu_si256(xp + 2), _mm256_gf2p8mul_epi8(y2, vw));
            const __m256i x3 = _mm256_xor_si256(_mm256_loadu_si256(xp + 3), _mm256_gf2p8mul_epi8(y3, vw));
            _mm256_storeu_si256(xp, x0);
            _mm256_storeu_si256(xp + 1, x1);
            _mm256_storeu_si256(xp + 2, x2);
            _mm256_storeu_si256(xp + 3, x3);
            _mm256_storeu_si256(yp, _mm256_xor_si256(x0, y0));
            _mm256_storeu_si256(yp + 1, _mm256_xor_si256(x1, y1));
            _mm256_storeu_si256(yp + 2, _mm256_xor_si256(x2, y2));
            _mm256_storeu_si256(yp + 3, _mm256_xor_si256(x3, y3));
        }
    }
    for (; pos + 64 <= bytes; pos += 64) {
        if constexpr (DoPrefetch) {
            _mm_prefetch(reinterpret_cast<const char*>(x + pos + pf_bytes), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(y + pos + pf_bytes), _MM_HINT_T0);
        }
        auto* xp = reinterpret_cast<__m256i*>(x + pos);
        auto* yp = reinterpret_cast<__m256i*>(y + pos);
        const __m256i y0 = _mm256_loadu_si256(yp);
        const __m256i y1 = _mm256_loadu_si256(yp + 1);
        const __m256i x0 = _mm256_xor_si256(_mm256_loadu_si256(xp), _mm256_gf2p8mul_epi8(y0, vw));
        const __m256i x1 = _mm256_xor_si256(_mm256_loadu_si256(xp + 1), _mm256_gf2p8mul_epi8(y1, vw));
        _mm256_storeu_si256(xp, x0);
        _mm256_storeu_si256(xp + 1, x1);
        _mm256_storeu_si256(yp, _mm256_xor_si256(x0, y0));
        _mm256_storeu_si256(yp + 1, _mm256_xor_si256(x1, y1));
    }
}

template <bool DoPrefetch>
__attribute__((noinline)) void sub_r2_inv_gfni_impl(uint8_t* __restrict x,
                                                    uint8_t* __restrict y,
                                                    uint8_t w8,
                                                    size_t bytes,
                                                    size_t pf_bytes,
                                                    uint8_t unroll) noexcept {
    const __m256i vw = gf256_broadcast_u8(w8);
    size_t pos = 0;
    if (unroll >= 2u) {
        for (; pos + 128 <= bytes; pos += 128) {
            if constexpr (DoPrefetch) {
                _mm_prefetch(reinterpret_cast<const char*>(x + pos + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(y + pos + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(x + pos + 64 + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(y + pos + 64 + pf_bytes), _MM_HINT_T0);
            }
            auto* xp = reinterpret_cast<__m256i*>(x + pos);
            auto* yp = reinterpret_cast<__m256i*>(y + pos);
            const __m256i x0 = _mm256_loadu_si256(xp);
            const __m256i x1 = _mm256_loadu_si256(xp + 1);
            const __m256i x2 = _mm256_loadu_si256(xp + 2);
            const __m256i x3 = _mm256_loadu_si256(xp + 3);
            const __m256i y0 = _mm256_xor_si256(x0, _mm256_loadu_si256(yp));
            const __m256i y1 = _mm256_xor_si256(x1, _mm256_loadu_si256(yp + 1));
            const __m256i y2 = _mm256_xor_si256(x2, _mm256_loadu_si256(yp + 2));
            const __m256i y3 = _mm256_xor_si256(x3, _mm256_loadu_si256(yp + 3));
            _mm256_storeu_si256(yp, y0);
            _mm256_storeu_si256(yp + 1, y1);
            _mm256_storeu_si256(yp + 2, y2);
            _mm256_storeu_si256(yp + 3, y3);
            _mm256_storeu_si256(xp, _mm256_xor_si256(x0, _mm256_gf2p8mul_epi8(y0, vw)));
            _mm256_storeu_si256(xp + 1, _mm256_xor_si256(x1, _mm256_gf2p8mul_epi8(y1, vw)));
            _mm256_storeu_si256(xp + 2, _mm256_xor_si256(x2, _mm256_gf2p8mul_epi8(y2, vw)));
            _mm256_storeu_si256(xp + 3, _mm256_xor_si256(x3, _mm256_gf2p8mul_epi8(y3, vw)));
        }
    }
    for (; pos + 64 <= bytes; pos += 64) {
        if constexpr (DoPrefetch) {
            _mm_prefetch(reinterpret_cast<const char*>(x + pos + pf_bytes), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(y + pos + pf_bytes), _MM_HINT_T0);
        }
        auto* xp = reinterpret_cast<__m256i*>(x + pos);
        auto* yp = reinterpret_cast<__m256i*>(y + pos);
        const __m256i x0 = _mm256_loadu_si256(xp);
        const __m256i x1 = _mm256_loadu_si256(xp + 1);
        const __m256i y0 = _mm256_xor_si256(x0, _mm256_loadu_si256(yp));
        const __m256i y1 = _mm256_xor_si256(x1, _mm256_loadu_si256(yp + 1));
        _mm256_storeu_si256(yp, y0);
        _mm256_storeu_si256(yp + 1, y1);
        _mm256_storeu_si256(xp, _mm256_xor_si256(x0, _mm256_gf2p8mul_epi8(y0, vw)));
        _mm256_storeu_si256(xp + 1, _mm256_xor_si256(x1, _mm256_gf2p8mul_epi8(y1, vw)));
    }
}

inline void sub_r2_fwd_gfni(uint8_t* x,
                            uint8_t* y,
                            uint8_t w8,
                            size_t bytes,
                            size_t pf_bytes,
                            uint8_t unroll) noexcept {
    if (w8 == 0) {
        xor_mem_avx2(y, x, bytes);
    } else if (w8 == 1) {
        unit_bfly_fwd_avx2(x, y, bytes);
    } else if (pf_bytes > 0) {
        sub_r2_fwd_gfni_impl<true>(x, y, w8, bytes, pf_bytes, unroll);
    } else {
        sub_r2_fwd_gfni_impl<false>(x, y, w8, bytes, 0, unroll);
    }
}

inline void sub_r2_inv_gfni(uint8_t* x,
                            uint8_t* y,
                            uint8_t w8,
                            size_t bytes,
                            size_t pf_bytes,
                            uint8_t unroll) noexcept {
    if (w8 == 0) {
        xor_mem_avx2(y, x, bytes);
    } else if (w8 == 1) {
        unit_bfly_inv_avx2(x, y, bytes);
    } else if (pf_bytes > 0) {
        sub_r2_inv_gfni_impl<true>(x, y, w8, bytes, pf_bytes, unroll);
    } else {
        sub_r2_inv_gfni_impl<false>(x, y, w8, bytes, 0, unroll);
    }
}

__attribute__((noinline)) void sub_r2_fwd_lo_only_gfni(uint8_t* __restrict x,
                                                       const uint8_t* __restrict y,
                                                       uint8_t w8,
                                                       size_t bytes) noexcept {
    if (w8 == 0) return;
    if (w8 == 1) {
        xor_mem_avx2(x, y, bytes);
        return;
    }
    const __m256i vw = gf256_broadcast_u8(w8);
    size_t pos = 0;
    for (; pos + 128 <= bytes; pos += 128) {
        auto* xp = reinterpret_cast<__m256i*>(x + pos);
        const auto* yp = reinterpret_cast<const __m256i*>(y + pos);
        _mm256_storeu_si256(xp, _mm256_xor_si256(_mm256_loadu_si256(xp),
                                                 _mm256_gf2p8mul_epi8(_mm256_loadu_si256(yp), vw)));
        _mm256_storeu_si256(xp + 1, _mm256_xor_si256(_mm256_loadu_si256(xp + 1),
                                                     _mm256_gf2p8mul_epi8(_mm256_loadu_si256(yp + 1), vw)));
        _mm256_storeu_si256(xp + 2, _mm256_xor_si256(_mm256_loadu_si256(xp + 2),
                                                     _mm256_gf2p8mul_epi8(_mm256_loadu_si256(yp + 2), vw)));
        _mm256_storeu_si256(xp + 3, _mm256_xor_si256(_mm256_loadu_si256(xp + 3),
                                                     _mm256_gf2p8mul_epi8(_mm256_loadu_si256(yp + 3), vw)));
    }
    for (; pos + 32 <= bytes; pos += 32) {
        auto* xp = reinterpret_cast<__m256i*>(x + pos);
        const auto* yp = reinterpret_cast<const __m256i*>(y + pos);
        _mm256_storeu_si256(xp, _mm256_xor_si256(_mm256_loadu_si256(xp),
                                                 _mm256_gf2p8mul_epi8(_mm256_loadu_si256(yp), vw)));
    }
}

__attribute__((noinline)) void sub_r2_inv_zero_hi_gfni(uint8_t* __restrict x,
                                                       uint8_t* __restrict y,
                                                       uint8_t w8,
                                                       size_t bytes) noexcept {
    // Input is (x, 0) -> y = x, x' = x ^ (w8 * x) = (1 ^ w8) * x.
    if (w8 == 0) {
        copy_mem_avx2(y, x, bytes);
        return;
    }
    if (w8 == 1) {
        copy_mem_avx2(y, x, bytes);
        std::memset(x, 0, bytes);
        return;
    }
    const __m256i vw = gf256_broadcast_u8(static_cast<uint8_t>(1u ^ w8));
    size_t pos = 0;
    for (; pos + 128 <= bytes; pos += 128) {
        auto* xp = reinterpret_cast<__m256i*>(x + pos);
        auto* yp = reinterpret_cast<__m256i*>(y + pos);
        const __m256i v0 = _mm256_loadu_si256(xp);
        const __m256i v1 = _mm256_loadu_si256(xp + 1);
        const __m256i v2 = _mm256_loadu_si256(xp + 2);
        const __m256i v3 = _mm256_loadu_si256(xp + 3);
        _mm256_storeu_si256(yp, v0);
        _mm256_storeu_si256(yp + 1, v1);
        _mm256_storeu_si256(yp + 2, v2);
        _mm256_storeu_si256(yp + 3, v3);
        _mm256_storeu_si256(xp, _mm256_gf2p8mul_epi8(v0, vw));
        _mm256_storeu_si256(xp + 1, _mm256_gf2p8mul_epi8(v1, vw));
        _mm256_storeu_si256(xp + 2, _mm256_gf2p8mul_epi8(v2, vw));
        _mm256_storeu_si256(xp + 3, _mm256_gf2p8mul_epi8(v3, vw));
    }
    for (; pos + 32 <= bytes; pos += 32) {
        auto* xp = reinterpret_cast<__m256i*>(x + pos);
        auto* yp = reinterpret_cast<__m256i*>(y + pos);
        const __m256i v0 = _mm256_loadu_si256(xp);
        _mm256_storeu_si256(yp, v0);
        _mm256_storeu_si256(xp, _mm256_gf2p8mul_epi8(v0, vw));
    }
}

// Simultaneous 2-plane (64B = lo + hi) Pure-GF(2^8) Cantor Radix-4 (13 YMMs, 0 spills!).
template <bool Z02, bool Z01, bool Z23>
__attribute__((noinline)) void sub_r4_cantor_fwd_gfni_t(uint8_t* __restrict p0,
                                                        uint8_t* __restrict p1,
                                                        uint8_t* __restrict p2,
                                                        uint8_t* __restrict p3,
                                                        uint8_t m02,
                                                        uint8_t m01,
                                                        uint8_t m23,
                                                        size_t bytes) noexcept {
    const __m256i v02 = gf256_broadcast_u8(m02);
    const __m256i v01 = gf256_broadcast_u8(m01);
    const __m256i v23 = gf256_broadcast_u8(m23);
    for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
        auto* q0 = reinterpret_cast<__m256i*>(p0 + pos);
        auto* q1 = reinterpret_cast<__m256i*>(p1 + pos);
        auto* q2 = reinterpret_cast<__m256i*>(p2 + pos);
        auto* q3 = reinterpret_cast<__m256i*>(p3 + pos);

        __m256i a0 = _mm256_loadu_si256(q0);
        __m256i a1 = _mm256_loadu_si256(q1);
        __m256i a2 = _mm256_loadu_si256(q2);
        __m256i a3 = _mm256_loadu_si256(q3);
        __m256i b0 = _mm256_loadu_si256(q0 + 1);
        __m256i b1 = _mm256_loadu_si256(q1 + 1);
        __m256i b2 = _mm256_loadu_si256(q2 + 1);
        __m256i b3 = _mm256_loadu_si256(q3 + 1);

        // Stage hi (m02): (0,2), (1,3)
        if constexpr (!Z02) {
            a0 = _mm256_xor_si256(a0, _mm256_gf2p8mul_epi8(a2, v02));
            b0 = _mm256_xor_si256(b0, _mm256_gf2p8mul_epi8(b2, v02));
            a1 = _mm256_xor_si256(a1, _mm256_gf2p8mul_epi8(a3, v02));
            b1 = _mm256_xor_si256(b1, _mm256_gf2p8mul_epi8(b3, v02));
        }
        a2 = _mm256_xor_si256(a2, a0);
        b2 = _mm256_xor_si256(b2, b0);
        a3 = _mm256_xor_si256(a3, a1);
        b3 = _mm256_xor_si256(b3, b1);

        // Stage lo (m01, m23): (0,1), (2,3)
        if constexpr (!Z01) {
            a0 = _mm256_xor_si256(a0, _mm256_gf2p8mul_epi8(a1, v01));
            b0 = _mm256_xor_si256(b0, _mm256_gf2p8mul_epi8(b1, v01));
        }
        a1 = _mm256_xor_si256(a1, a0);
        b1 = _mm256_xor_si256(b1, b0);

        if constexpr (!Z23) {
            a2 = _mm256_xor_si256(a2, _mm256_gf2p8mul_epi8(a3, v23));
            b2 = _mm256_xor_si256(b2, _mm256_gf2p8mul_epi8(b3, v23));
        }
        a3 = _mm256_xor_si256(a3, a2);
        b3 = _mm256_xor_si256(b3, b2);

        _mm256_storeu_si256(q0, a0);
        _mm256_storeu_si256(q1, a1);
        _mm256_storeu_si256(q2, a2);
        _mm256_storeu_si256(q3, a3);
        _mm256_storeu_si256(q0 + 1, b0);
        _mm256_storeu_si256(q1 + 1, b1);
        _mm256_storeu_si256(q2 + 1, b2);
        _mm256_storeu_si256(q3 + 1, b3);
    }
}

template <bool Z02, bool Z01, bool Z23>
__attribute__((noinline)) void sub_r4_cantor_inv_gfni_t(uint8_t* __restrict p0,
                                                        uint8_t* __restrict p1,
                                                        uint8_t* __restrict p2,
                                                        uint8_t* __restrict p3,
                                                        uint8_t m02,
                                                        uint8_t m01,
                                                        uint8_t m23,
                                                        size_t bytes) noexcept {
    const __m256i v02 = gf256_broadcast_u8(m02);
    const __m256i v01 = gf256_broadcast_u8(m01);
    const __m256i v23 = gf256_broadcast_u8(m23);
    for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
        auto* q0 = reinterpret_cast<__m256i*>(p0 + pos);
        auto* q1 = reinterpret_cast<__m256i*>(p1 + pos);
        auto* q2 = reinterpret_cast<__m256i*>(p2 + pos);
        auto* q3 = reinterpret_cast<__m256i*>(p3 + pos);

        __m256i a0 = _mm256_loadu_si256(q0);
        __m256i a1 = _mm256_loadu_si256(q1);
        __m256i a2 = _mm256_loadu_si256(q2);
        __m256i a3 = _mm256_loadu_si256(q3);
        __m256i b0 = _mm256_loadu_si256(q0 + 1);
        __m256i b1 = _mm256_loadu_si256(q1 + 1);
        __m256i b2 = _mm256_loadu_si256(q2 + 1);
        __m256i b3 = _mm256_loadu_si256(q3 + 1);

        // Stage lo inverse: y' = x ^ y, x' = x ^ m * y'
        a1 = _mm256_xor_si256(a1, a0);
        b1 = _mm256_xor_si256(b1, b0);
        if constexpr (!Z01) {
            a0 = _mm256_xor_si256(a0, _mm256_gf2p8mul_epi8(a1, v01));
            b0 = _mm256_xor_si256(b0, _mm256_gf2p8mul_epi8(b1, v01));
        }

        a3 = _mm256_xor_si256(a3, a2);
        b3 = _mm256_xor_si256(b3, b2);
        if constexpr (!Z23) {
            a2 = _mm256_xor_si256(a2, _mm256_gf2p8mul_epi8(a3, v23));
            b2 = _mm256_xor_si256(b2, _mm256_gf2p8mul_epi8(b3, v23));
        }

        // Stage hi inverse
        a2 = _mm256_xor_si256(a2, a0);
        b2 = _mm256_xor_si256(b2, b0);
        a3 = _mm256_xor_si256(a3, a1);
        b3 = _mm256_xor_si256(b3, b1);
        if constexpr (!Z02) {
            a0 = _mm256_xor_si256(a0, _mm256_gf2p8mul_epi8(a2, v02));
            b0 = _mm256_xor_si256(b0, _mm256_gf2p8mul_epi8(b2, v02));
            a1 = _mm256_xor_si256(a1, _mm256_gf2p8mul_epi8(a3, v02));
            b1 = _mm256_xor_si256(b1, _mm256_gf2p8mul_epi8(b3, v02));
        }

        _mm256_storeu_si256(q0, a0);
        _mm256_storeu_si256(q1, a1);
        _mm256_storeu_si256(q2, a2);
        _mm256_storeu_si256(q3, a3);
        _mm256_storeu_si256(q0 + 1, b0);
        _mm256_storeu_si256(q1 + 1, b1);
        _mm256_storeu_si256(q2 + 1, b2);
        _mm256_storeu_si256(q3 + 1, b3);
    }
}

inline void sub_r4_cantor_fwd_gfni(uint8_t* p0,
                                   uint8_t* p1,
                                   uint8_t* p2,
                                   uint8_t* p3,
                                   uint8_t m02,
                                   uint8_t m01,
                                   uint8_t m23,
                                   size_t bytes) noexcept {
    const uint32_t mask = (m02 == 0 ? 4u : 0u) | (m01 == 0 ? 2u : 0u) | (m23 == 0 ? 1u : 0u);
    switch (mask) {
        case 0u: sub_r4_cantor_fwd_gfni_t<false, false, false>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
        case 1u: sub_r4_cantor_fwd_gfni_t<false, false, true>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
        case 2u: sub_r4_cantor_fwd_gfni_t<false, true, false>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
        case 3u: sub_r4_cantor_fwd_gfni_t<false, true, true>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
        case 4u: sub_r4_cantor_fwd_gfni_t<true, false, false>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
        case 5u: sub_r4_cantor_fwd_gfni_t<true, false, true>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
        case 6u: sub_r4_cantor_fwd_gfni_t<true, true, false>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
        default: sub_r4_cantor_fwd_gfni_t<true, true, true>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
    }
}

inline void sub_r4_cantor_inv_gfni(uint8_t* p0,
                                   uint8_t* p1,
                                   uint8_t* p2,
                                   uint8_t* p3,
                                   uint8_t m02,
                                   uint8_t m01,
                                   uint8_t m23,
                                   size_t bytes) noexcept {
    const uint32_t mask = (m02 == 0 ? 4u : 0u) | (m01 == 0 ? 2u : 0u) | (m23 == 0 ? 1u : 0u);
    switch (mask) {
        case 0u: sub_r4_cantor_inv_gfni_t<false, false, false>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
        case 1u: sub_r4_cantor_inv_gfni_t<false, false, true>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
        case 2u: sub_r4_cantor_inv_gfni_t<false, true, false>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
        case 3u: sub_r4_cantor_inv_gfni_t<false, true, true>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
        case 4u: sub_r4_cantor_inv_gfni_t<true, false, false>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
        case 5u: sub_r4_cantor_inv_gfni_t<true, false, true>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
        case 6u: sub_r4_cantor_inv_gfni_t<true, true, false>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
        default: sub_r4_cantor_inv_gfni_t<true, true, true>(p0, p1, p2, p3, m02, m01, m23, bytes); break;
    }
}

// Pure-GF(2^8) Stage-Decoupled Depth-1 F_4 Radix-4 (mu0 == 0 fastpath: 1 omega mul/32B, 11 YMMs!).
__attribute__((noinline)) void sub_r4_f4_zero_fwd_gfni(uint8_t* __restrict p0,
                                                       uint8_t* __restrict p1,
                                                       uint8_t* __restrict p2,
                                                       uint8_t* __restrict p3,
                                                       uint8_t omega,
                                                       size_t bytes) noexcept {
    const __m256i vom = gf256_broadcast_u8(omega);
    for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
        auto* q0 = reinterpret_cast<__m256i*>(p0 + pos);
        auto* q1 = reinterpret_cast<__m256i*>(p1 + pos);
        auto* q2 = reinterpret_cast<__m256i*>(p2 + pos);
        auto* q3 = reinterpret_cast<__m256i*>(p3 + pos);

        const __m256i a0 = _mm256_loadu_si256(q0);
        const __m256i a1 = _mm256_loadu_si256(q1);
        const __m256i a2 = _mm256_loadu_si256(q2);
        const __m256i a3 = _mm256_loadu_si256(q3);
        const __m256i b0 = _mm256_loadu_si256(q0 + 1);
        const __m256i b1 = _mm256_loadu_si256(q1 + 1);
        const __m256i b2 = _mm256_loadu_si256(q2 + 1);
        const __m256i b3 = _mm256_loadu_si256(q3 + 1);

        const __m256i sa = _mm256_xor_si256(a1, a3);
        const __m256i sb = _mm256_xor_si256(b1, b3);
        const __m256i wsa = _mm256_gf2p8mul_epi8(sa, vom);
        const __m256i wsb = _mm256_gf2p8mul_epi8(sb, vom);
        const __m256i y2a = _mm256_xor_si256(_mm256_xor_si256(a0, a2), wsa);
        const __m256i y2b = _mm256_xor_si256(_mm256_xor_si256(b0, b2), wsb);

        _mm256_storeu_si256(q1, _mm256_xor_si256(a0, a1));
        _mm256_storeu_si256(q2, y2a);
        _mm256_storeu_si256(q3, _mm256_xor_si256(y2a, sa));
        _mm256_storeu_si256(q1 + 1, _mm256_xor_si256(b0, b1));
        _mm256_storeu_si256(q2 + 1, y2b);
        _mm256_storeu_si256(q3 + 1, _mm256_xor_si256(y2b, sb));
    }
}

__attribute__((noinline)) void sub_r4_f4_zero_inv_gfni(uint8_t* __restrict p0,
                                                       uint8_t* __restrict p1,
                                                       uint8_t* __restrict p2,
                                                       uint8_t* __restrict p3,
                                                       uint8_t omega,
                                                       size_t bytes) noexcept {
    const __m256i vom = gf256_broadcast_u8(omega);
    for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
        auto* q0 = reinterpret_cast<__m256i*>(p0 + pos);
        auto* q1 = reinterpret_cast<__m256i*>(p1 + pos);
        auto* q2 = reinterpret_cast<__m256i*>(p2 + pos);
        auto* q3 = reinterpret_cast<__m256i*>(p3 + pos);

        const __m256i y0a = _mm256_loadu_si256(q0);
        const __m256i y1a = _mm256_loadu_si256(q1);
        const __m256i y2a = _mm256_loadu_si256(q2);
        const __m256i y3a = _mm256_loadu_si256(q3);
        const __m256i y0b = _mm256_loadu_si256(q0 + 1);
        const __m256i y1b = _mm256_loadu_si256(q1 + 1);
        const __m256i y2b = _mm256_loadu_si256(q2 + 1);
        const __m256i y3b = _mm256_loadu_si256(q3 + 1);

        const __m256i u1a = _mm256_xor_si256(y0a, y1a);
        const __m256i u1b = _mm256_xor_si256(y0b, y1b);
        const __m256i sa = _mm256_xor_si256(y2a, y3a);
        const __m256i sb = _mm256_xor_si256(y2b, y3b);
        const __m256i wsa = _mm256_gf2p8mul_epi8(sa, vom);
        const __m256i wsb = _mm256_gf2p8mul_epi8(sb, vom);

        _mm256_storeu_si256(q1, u1a);
        _mm256_storeu_si256(q2, _mm256_xor_si256(_mm256_xor_si256(y0a, y2a), wsa));
        _mm256_storeu_si256(q3, _mm256_xor_si256(u1a, sa));
        _mm256_storeu_si256(q1 + 1, u1b);
        _mm256_storeu_si256(q2 + 1, _mm256_xor_si256(_mm256_xor_si256(y0b, y2b), wsb));
        _mm256_storeu_si256(q3 + 1, _mm256_xor_si256(u1b, sb));
    }
}

// General mu0 != 0 Pure-GF(2^8) Depth-1 F_4 Radix-4 (12 YMMs live, 0 spills!).
__attribute__((noinline)) void sub_r4_f4_gen_fwd_gfni(uint8_t* __restrict p0,
                                                      uint8_t* __restrict p1,
                                                      uint8_t* __restrict p2,
                                                      uint8_t* __restrict p3,
                                                      uint8_t mu0,
                                                      uint8_t omega,
                                                      size_t bytes) noexcept {
    const uint8_t k2 = static_cast<uint8_t>(gf256_mul(mu0, mu0) ^ mu0);
    const uint8_t k3 = gf256_mul(mu0, k2);
    const __m256i vmu = gf256_broadcast_u8(mu0);
    const __m256i vk2 = gf256_broadcast_u8(k2);
    const __m256i vk3 = gf256_broadcast_u8(k3);
    const __m256i vom = gf256_broadcast_u8(omega);

    for (size_t pos = 0; pos + 32 <= bytes; pos += 32) {
        auto* q0 = reinterpret_cast<__m256i*>(p0 + pos);
        auto* q1 = reinterpret_cast<__m256i*>(p1 + pos);
        auto* q2 = reinterpret_cast<__m256i*>(p2 + pos);
        auto* q3 = reinterpret_cast<__m256i*>(p3 + pos);

        const __m256i a0 = _mm256_loadu_si256(q0);
        const __m256i a1 = _mm256_loadu_si256(q1);
        const __m256i a2 = _mm256_loadu_si256(q2);
        const __m256i a3 = _mm256_loadu_si256(q3);

        // Depth-1 parallel shift S(mu0): all 5 muls independent!
        const __m256i m1 = _mm256_gf2p8mul_epi8(a1, vmu);
        const __m256i m2 = _mm256_gf2p8mul_epi8(a2, vk2);
        const __m256i m3 = _mm256_gf2p8mul_epi8(a3, vk2);
        const __m256i m4 = _mm256_gf2p8mul_epi8(a3, vk3);
        const __m256i m5 = _mm256_gf2p8mul_epi8(a3, vmu);

        const __m256i u0 = _mm256_xor_si256(_mm256_xor_si256(a0, m1), _mm256_xor_si256(m2, m4));
        const __m256i u1 = _mm256_xor_si256(a1, m3);
        const __m256i u2 = _mm256_xor_si256(a2, m5);

        // Fixed F_4-DFT
        const __m256i s = _mm256_xor_si256(u1, a3);
        const __m256i ws = _mm256_gf2p8mul_epi8(s, vom);
        const __m256i y2 = _mm256_xor_si256(_mm256_xor_si256(u0, u2), ws);

        _mm256_storeu_si256(q0, u0);
        _mm256_storeu_si256(q1, _mm256_xor_si256(u0, u1));
        _mm256_storeu_si256(q2, y2);
        _mm256_storeu_si256(q3, _mm256_xor_si256(y2, s));
    }
}

__attribute__((noinline)) void sub_r4_f4_gen_inv_gfni(uint8_t* __restrict p0,
                                                      uint8_t* __restrict p1,
                                                      uint8_t* __restrict p2,
                                                      uint8_t* __restrict p3,
                                                      uint8_t mu0,
                                                      uint8_t omega,
                                                      size_t bytes) noexcept {
    const uint8_t k2 = static_cast<uint8_t>(gf256_mul(mu0, mu0) ^ mu0);
    const uint8_t k3 = gf256_mul(mu0, k2);
    const __m256i vmu = gf256_broadcast_u8(mu0);
    const __m256i vk2 = gf256_broadcast_u8(k2);
    const __m256i vk3 = gf256_broadcast_u8(k3);
    const __m256i vom = gf256_broadcast_u8(omega);

    for (size_t pos = 0; pos + 32 <= bytes; pos += 32) {
        auto* q0 = reinterpret_cast<__m256i*>(p0 + pos);
        auto* q1 = reinterpret_cast<__m256i*>(p1 + pos);
        auto* q2 = reinterpret_cast<__m256i*>(p2 + pos);
        auto* q3 = reinterpret_cast<__m256i*>(p3 + pos);

        const __m256i y0 = _mm256_loadu_si256(q0);
        const __m256i y1 = _mm256_loadu_si256(q1);
        const __m256i y2 = _mm256_loadu_si256(q2);
        const __m256i y3 = _mm256_loadu_si256(q3);

        // Fixed inverse F_4-DFT
        const __m256i u1 = _mm256_xor_si256(y0, y1);
        const __m256i s = _mm256_xor_si256(y2, y3);
        const __m256i ws = _mm256_gf2p8mul_epi8(s, vom);
        const __m256i u2 = _mm256_xor_si256(_mm256_xor_si256(y0, y2), ws);
        const __m256i u3 = _mm256_xor_si256(u1, s);

        // Exact involution S(mu0)^(-1) = S(mu0)
        const __m256i m1 = _mm256_gf2p8mul_epi8(u1, vmu);
        const __m256i m2 = _mm256_gf2p8mul_epi8(u2, vk2);
        const __m256i m3 = _mm256_gf2p8mul_epi8(u3, vk2);
        const __m256i m4 = _mm256_gf2p8mul_epi8(u3, vk3);
        const __m256i m5 = _mm256_gf2p8mul_epi8(u3, vmu);

        _mm256_storeu_si256(q0, _mm256_xor_si256(_mm256_xor_si256(y0, m1), _mm256_xor_si256(m2, m4)));
        _mm256_storeu_si256(q1, _mm256_xor_si256(u1, m3));
        _mm256_storeu_si256(q2, _mm256_xor_si256(u2, m5));
        _mm256_storeu_si256(q3, u3);
    }
}

inline void sub_r4_decoupled_f4_fwd_gfni(uint8_t* p0,
                                         uint8_t* p1,
                                         uint8_t* p2,
                                         uint8_t* p3,
                                         uint8_t mu0,
                                         uint8_t omega,
                                         size_t bytes) noexcept {
    if (mu0 == 0) sub_r4_f4_zero_fwd_gfni(p0, p1, p2, p3, omega, bytes);
    else sub_r4_f4_gen_fwd_gfni(p0, p1, p2, p3, mu0, omega, bytes);
}

inline void sub_r4_decoupled_f4_inv_gfni(uint8_t* p0,
                                         uint8_t* p1,
                                         uint8_t* p2,
                                         uint8_t* p3,
                                         uint8_t mu0,
                                         uint8_t omega,
                                         size_t bytes) noexcept {
    if (mu0 == 0) sub_r4_f4_zero_inv_gfni(p0, p1, p2, p3, omega, bytes);
    else sub_r4_f4_gen_inv_gfni(p0, p1, p2, p3, mu0, omega, bytes);
}

// Pure-GF(2^8) 3-stage Fused Radix-8 (3 stages in 1 memory pass, <= 13 YMMs live, 0 spills!).
// Takes contiguous `base` + `row_step` (avoids 8-pointer stack array vectorization in callers!).
// tw7 layout: {m_hi, m_mid0, m_mid1, m_lo0, m_lo1, m_lo2, m_lo3}.
template <bool ZHi>
__attribute__((noinline)) void sub_r8_fwd_gfni_t(uint8_t* __restrict base,
                                                 size_t row_step,
                                                 const uint8_t* __restrict tw7,
                                                 size_t bytes) noexcept {
    uint8_t* p0 = base;
    uint8_t* p1 = p0 + row_step;
    uint8_t* p2 = p1 + row_step;
    uint8_t* p3 = p2 + row_step;
    uint8_t* p4 = p3 + row_step;
    uint8_t* p5 = p4 + row_step;
    uint8_t* p6 = p5 + row_step;
    uint8_t* p7 = p6 + row_step;
    for (size_t pos = 0; pos + 32 <= bytes; pos += 32) {
        const uint8_t* tw = tw7;
        asm("" : "+r"(tw));  // Prevent LICM from hoisting all 7 YMM broadcasts simultaneously.

        __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + pos));
        __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + pos));
        __m256i d2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + pos));
        __m256i d3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + pos));
        __m256i d4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p4 + pos));
        __m256i d5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p5 + pos));
        __m256i d6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p6 + pos));
        __m256i d7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p7 + pos));

        // Stage +2 (stride 4): m_hi = tw[0]
        if constexpr (!ZHi) {
            const __m256i vhi = gf256_broadcast_u8(tw[0]);
            d0 = _mm256_xor_si256(d0, _mm256_gf2p8mul_epi8(d4, vhi));
            d1 = _mm256_xor_si256(d1, _mm256_gf2p8mul_epi8(d5, vhi));
            d2 = _mm256_xor_si256(d2, _mm256_gf2p8mul_epi8(d6, vhi));
            d3 = _mm256_xor_si256(d3, _mm256_gf2p8mul_epi8(d7, vhi));
        }
        d4 = _mm256_xor_si256(d4, d0);
        d5 = _mm256_xor_si256(d5, d1);
        d6 = _mm256_xor_si256(d6, d2);
        d7 = _mm256_xor_si256(d7, d3);

        // Stage +1 (stride 2): m_mid0 = tw[1], m_mid1 = tw[2]
        {
            const __m256i vm0 = gf256_broadcast_u8(tw[1]);
            const __m256i vm1 = gf256_broadcast_u8(tw[2]);
            d0 = _mm256_xor_si256(d0, _mm256_gf2p8mul_epi8(d2, vm0));
            d1 = _mm256_xor_si256(d1, _mm256_gf2p8mul_epi8(d3, vm0));
            d4 = _mm256_xor_si256(d4, _mm256_gf2p8mul_epi8(d6, vm1));
            d5 = _mm256_xor_si256(d5, _mm256_gf2p8mul_epi8(d7, vm1));
            d2 = _mm256_xor_si256(d2, d0);
            d3 = _mm256_xor_si256(d3, d1);
            d6 = _mm256_xor_si256(d6, d4);
            d7 = _mm256_xor_si256(d7, d5);
        }

        // Stage +0 (stride 1): m_lo0..m_lo3 = tw[3..6] (2 pairs at a time -> <= 12 YMMs!)
        {
            const __m256i vl0 = gf256_broadcast_u8(tw[3]);
            const __m256i vl1 = gf256_broadcast_u8(tw[4]);
            d0 = _mm256_xor_si256(d0, _mm256_gf2p8mul_epi8(d1, vl0));
            d2 = _mm256_xor_si256(d2, _mm256_gf2p8mul_epi8(d3, vl1));
            d1 = _mm256_xor_si256(d1, d0);
            d3 = _mm256_xor_si256(d3, d2);
        }
        {
            const __m256i vl2 = gf256_broadcast_u8(tw[5]);
            const __m256i vl3 = gf256_broadcast_u8(tw[6]);
            d4 = _mm256_xor_si256(d4, _mm256_gf2p8mul_epi8(d5, vl2));
            d6 = _mm256_xor_si256(d6, _mm256_gf2p8mul_epi8(d7, vl3));
            d5 = _mm256_xor_si256(d5, d4);
            d7 = _mm256_xor_si256(d7, d6);
        }

        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + pos), d0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + pos), d1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + pos), d2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p3 + pos), d3);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p4 + pos), d4);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p5 + pos), d5);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p6 + pos), d6);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p7 + pos), d7);
    }
}

template <bool ZHi>
__attribute__((noinline)) void sub_r8_inv_gfni_t(uint8_t* __restrict base,
                                                 size_t row_step,
                                                 const uint8_t* __restrict tw7,
                                                 size_t bytes) noexcept {
    uint8_t* p0 = base;
    uint8_t* p1 = p0 + row_step;
    uint8_t* p2 = p1 + row_step;
    uint8_t* p3 = p2 + row_step;
    uint8_t* p4 = p3 + row_step;
    uint8_t* p5 = p4 + row_step;
    uint8_t* p6 = p5 + row_step;
    uint8_t* p7 = p6 + row_step;
    for (size_t pos = 0; pos + 32 <= bytes; pos += 32) {
        const uint8_t* tw = tw7;
        asm("" : "+r"(tw));

        __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + pos));
        __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + pos));
        __m256i d2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + pos));
        __m256i d3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + pos));
        __m256i d4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p4 + pos));
        __m256i d5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p5 + pos));
        __m256i d6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p6 + pos));
        __m256i d7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p7 + pos));

        // Stage +0 inverse
        {
            const __m256i vl0 = gf256_broadcast_u8(tw[3]);
            const __m256i vl1 = gf256_broadcast_u8(tw[4]);
            d1 = _mm256_xor_si256(d1, d0);
            d3 = _mm256_xor_si256(d3, d2);
            d0 = _mm256_xor_si256(d0, _mm256_gf2p8mul_epi8(d1, vl0));
            d2 = _mm256_xor_si256(d2, _mm256_gf2p8mul_epi8(d3, vl1));
        }
        {
            const __m256i vl2 = gf256_broadcast_u8(tw[5]);
            const __m256i vl3 = gf256_broadcast_u8(tw[6]);
            d5 = _mm256_xor_si256(d5, d4);
            d7 = _mm256_xor_si256(d7, d6);
            d4 = _mm256_xor_si256(d4, _mm256_gf2p8mul_epi8(d5, vl2));
            d6 = _mm256_xor_si256(d6, _mm256_gf2p8mul_epi8(d7, vl3));
        }

        // Stage +1 inverse
        {
            const __m256i vm0 = gf256_broadcast_u8(tw[1]);
            const __m256i vm1 = gf256_broadcast_u8(tw[2]);
            d2 = _mm256_xor_si256(d2, d0);
            d3 = _mm256_xor_si256(d3, d1);
            d6 = _mm256_xor_si256(d6, d4);
            d7 = _mm256_xor_si256(d7, d5);
            d0 = _mm256_xor_si256(d0, _mm256_gf2p8mul_epi8(d2, vm0));
            d1 = _mm256_xor_si256(d1, _mm256_gf2p8mul_epi8(d3, vm0));
            d4 = _mm256_xor_si256(d4, _mm256_gf2p8mul_epi8(d6, vm1));
            d5 = _mm256_xor_si256(d5, _mm256_gf2p8mul_epi8(d7, vm1));
        }

        // Stage +2 inverse
        d4 = _mm256_xor_si256(d4, d0);
        d5 = _mm256_xor_si256(d5, d1);
        d6 = _mm256_xor_si256(d6, d2);
        d7 = _mm256_xor_si256(d7, d3);
        if constexpr (!ZHi) {
            const __m256i vhi = gf256_broadcast_u8(tw[0]);
            d0 = _mm256_xor_si256(d0, _mm256_gf2p8mul_epi8(d4, vhi));
            d1 = _mm256_xor_si256(d1, _mm256_gf2p8mul_epi8(d5, vhi));
            d2 = _mm256_xor_si256(d2, _mm256_gf2p8mul_epi8(d6, vhi));
            d3 = _mm256_xor_si256(d3, _mm256_gf2p8mul_epi8(d7, vhi));
        }

        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + pos), d0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + pos), d1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + pos), d2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p3 + pos), d3);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p4 + pos), d4);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p5 + pos), d5);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p6 + pos), d6);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p7 + pos), d7);
    }
}

inline void sub_r8_fwd_gfni(uint8_t* base,
                            size_t row_step,
                            const uint8_t* tw7,
                            size_t bytes) noexcept {
    if (tw7[0] == 0) sub_r8_fwd_gfni_t<true>(base, row_step, tw7, bytes);
    else sub_r8_fwd_gfni_t<false>(base, row_step, tw7, bytes);
}

inline void sub_r8_inv_gfni(uint8_t* base,
                            size_t row_step,
                            const uint8_t* tw7,
                            size_t bytes) noexcept {
    if (tw7[0] == 0) sub_r8_inv_gfni_t<true>(base, row_step, tw7, bytes);
    else sub_r8_inv_gfni_t<false>(base, row_step, tw7, bytes);
}

// ============================================================================
// Full GF(2^16) Planar Tower Kernels (All 15 TwiddleKind Loci, 0 Spills!)
// ============================================================================

template <TwiddleKind Kind>
__attribute__((noinline)) void tower_scale_mem_k(uint8_t* dst,
                                                 const uint8_t* src,
                                                 TowerTwiddle tw,
                                                 size_t bytes) noexcept {
    const __m256i vk0 = gf256_broadcast_u8(tw.k0);
    const __m256i vk1 = gf256_broadcast_u8(tw.k1);
    const __m256i vk2 = gf256_broadcast_u8(tw.k2);
    for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
        const auto* sp = reinterpret_cast<const __m256i*>(src + pos);
        auto* dp = reinterpret_cast<__m256i*>(dst + pos);
        const PlanarVec32 in{_mm256_loadu_si256(sp), _mm256_loadu_si256(sp + 1)};
        const PlanarVec32 out = tower_mul_twiddle_vec<Kind>(in, vk0, vk1, vk2);
        _mm256_storeu_si256(dp, out.lo);
        _mm256_storeu_si256(dp + 1, out.hi);
    }
}

template <TwiddleKind Kind>
__attribute__((noinline)) void tower_scale_xor_mem_k(uint8_t* __restrict dst,
                                                     const uint8_t* __restrict src,
                                                     TowerTwiddle tw,
                                                     size_t bytes) noexcept {
    const __m256i vk0 = gf256_broadcast_u8(tw.k0);
    const __m256i vk1 = gf256_broadcast_u8(tw.k1);
    const __m256i vk2 = gf256_broadcast_u8(tw.k2);
    for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
        const auto* sp = reinterpret_cast<const __m256i*>(src + pos);
        auto* dp = reinterpret_cast<__m256i*>(dst + pos);
        const PlanarVec32 in{_mm256_loadu_si256(sp), _mm256_loadu_si256(sp + 1)};
        const PlanarVec32 prod = tower_mul_twiddle_vec<Kind>(in, vk0, vk1, vk2);
        _mm256_storeu_si256(dp, _mm256_xor_si256(_mm256_loadu_si256(dp), prod.lo));
        _mm256_storeu_si256(dp + 1, _mm256_xor_si256(_mm256_loadu_si256(dp + 1), prod.hi));
    }
}

void tower_scale_mem_gfni(uint8_t* dst,
                          const uint8_t* src,
                          const TowerTwiddle& tw,
                          size_t bytes) noexcept {
    switch (tw.kind) {
        case TwiddleKind::Zero: std::memset(dst, 0, bytes); return;
        case TwiddleKind::One: copy_mem_avx2(dst, src, bytes); return;
        case TwiddleKind::Subfield: tower_scale_mem_k<TwiddleKind::Subfield>(dst, src, tw, bytes); return;
        case TwiddleKind::ImaginaryUnitW1: tower_scale_mem_k<TwiddleKind::ImaginaryUnitW1>(dst, src, tw, bytes); return;
        case TwiddleKind::ImaginaryUnitK1: tower_scale_mem_k<TwiddleKind::ImaginaryUnitK1>(dst, src, tw, bytes); return;
        case TwiddleKind::Imaginary: tower_scale_mem_k<TwiddleKind::Imaginary>(dst, src, tw, bytes); return;
        case TwiddleKind::DiagonalUnit: tower_scale_mem_k<TwiddleKind::DiagonalUnit>(dst, src, tw, bytes); return;
        case TwiddleKind::DiagonalUnitK1: tower_scale_mem_k<TwiddleKind::DiagonalUnitK1>(dst, src, tw, bytes); return;
        case TwiddleKind::Diagonal: tower_scale_mem_k<TwiddleKind::Diagonal>(dst, src, tw, bytes); return;
        case TwiddleKind::UnitK0K1: tower_scale_mem_k<TwiddleKind::UnitK0K1>(dst, src, tw, bytes); return;
        case TwiddleKind::UnitK1K2: tower_scale_mem_k<TwiddleKind::UnitK1K2>(dst, src, tw, bytes); return;
        case TwiddleKind::UnitK0: tower_scale_mem_k<TwiddleKind::UnitK0>(dst, src, tw, bytes); return;
        case TwiddleKind::UnitK1: tower_scale_mem_k<TwiddleKind::UnitK1>(dst, src, tw, bytes); return;
        case TwiddleKind::UnitK2: tower_scale_mem_k<TwiddleKind::UnitK2>(dst, src, tw, bytes); return;
        case TwiddleKind::General:
        default: tower_scale_mem_k<TwiddleKind::General>(dst, src, tw, bytes); return;
    }
}

void tower_scale_xor_mem_gfni(uint8_t* dst,
                              const uint8_t* src,
                              const TowerTwiddle& tw,
                              size_t bytes) noexcept {
    switch (tw.kind) {
        case TwiddleKind::Zero: return;
        case TwiddleKind::One: xor_mem_avx2(dst, src, bytes); return;
        case TwiddleKind::Subfield: tower_scale_xor_mem_k<TwiddleKind::Subfield>(dst, src, tw, bytes); return;
        case TwiddleKind::ImaginaryUnitW1: tower_scale_xor_mem_k<TwiddleKind::ImaginaryUnitW1>(dst, src, tw, bytes); return;
        case TwiddleKind::ImaginaryUnitK1: tower_scale_xor_mem_k<TwiddleKind::ImaginaryUnitK1>(dst, src, tw, bytes); return;
        case TwiddleKind::Imaginary: tower_scale_xor_mem_k<TwiddleKind::Imaginary>(dst, src, tw, bytes); return;
        case TwiddleKind::DiagonalUnit: tower_scale_xor_mem_k<TwiddleKind::DiagonalUnit>(dst, src, tw, bytes); return;
        case TwiddleKind::DiagonalUnitK1: tower_scale_xor_mem_k<TwiddleKind::DiagonalUnitK1>(dst, src, tw, bytes); return;
        case TwiddleKind::Diagonal: tower_scale_xor_mem_k<TwiddleKind::Diagonal>(dst, src, tw, bytes); return;
        case TwiddleKind::UnitK0K1: tower_scale_xor_mem_k<TwiddleKind::UnitK0K1>(dst, src, tw, bytes); return;
        case TwiddleKind::UnitK1K2: tower_scale_xor_mem_k<TwiddleKind::UnitK1K2>(dst, src, tw, bytes); return;
        case TwiddleKind::UnitK0: tower_scale_xor_mem_k<TwiddleKind::UnitK0>(dst, src, tw, bytes); return;
        case TwiddleKind::UnitK1: tower_scale_xor_mem_k<TwiddleKind::UnitK1>(dst, src, tw, bytes); return;
        case TwiddleKind::UnitK2: tower_scale_xor_mem_k<TwiddleKind::UnitK2>(dst, src, tw, bytes); return;
        case TwiddleKind::General:
        default: tower_scale_xor_mem_k<TwiddleKind::General>(dst, src, tw, bytes); return;
    }
}

// All-15 TwiddleKind Planar Radix-2 Butterflies (11 YMMs live, 0 spills!).
template <TwiddleKind Kind>
__attribute__((noinline)) void tower_r2_fwd_k(uint8_t* __restrict x,
                                              uint8_t* __restrict y,
                                              TowerTwiddle tw,
                                              size_t bytes) noexcept {
    const __m256i vk0 = gf256_broadcast_u8(tw.k0);
    const __m256i vk1 = gf256_broadcast_u8(tw.k1);
    const __m256i vk2 = gf256_broadcast_u8(tw.k2);
    for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
        auto* xp = reinterpret_cast<__m256i*>(x + pos);
        auto* yp = reinterpret_cast<__m256i*>(y + pos);
        PlanarVec32 vx{_mm256_loadu_si256(xp), _mm256_loadu_si256(xp + 1)};
        PlanarVec32 vy{_mm256_loadu_si256(yp), _mm256_loadu_si256(yp + 1)};
        tower_butterfly_fwd_vec<Kind>(vx, vy, vk0, vk1, vk2);
        _mm256_storeu_si256(xp, vx.lo);
        _mm256_storeu_si256(xp + 1, vx.hi);
        _mm256_storeu_si256(yp, vy.lo);
        _mm256_storeu_si256(yp + 1, vy.hi);
    }
}

template <TwiddleKind Kind>
__attribute__((noinline)) void tower_r2_inv_k(uint8_t* __restrict x,
                                              uint8_t* __restrict y,
                                              TowerTwiddle tw,
                                              size_t bytes) noexcept {
    const __m256i vk0 = gf256_broadcast_u8(tw.k0);
    const __m256i vk1 = gf256_broadcast_u8(tw.k1);
    const __m256i vk2 = gf256_broadcast_u8(tw.k2);
    for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
        auto* xp = reinterpret_cast<__m256i*>(x + pos);
        auto* yp = reinterpret_cast<__m256i*>(y + pos);
        PlanarVec32 vx{_mm256_loadu_si256(xp), _mm256_loadu_si256(xp + 1)};
        PlanarVec32 vy{_mm256_loadu_si256(yp), _mm256_loadu_si256(yp + 1)};
        tower_butterfly_inv_vec<Kind>(vx, vy, vk0, vk1, vk2);
        _mm256_storeu_si256(xp, vx.lo);
        _mm256_storeu_si256(xp + 1, vx.hi);
        _mm256_storeu_si256(yp, vy.lo);
        _mm256_storeu_si256(yp + 1, vy.hi);
    }
}

// 2x-unrolled General Planar Radix-2 (14-15 YMMs live, hides 3-cy GFNI latency!).
template <bool DoPrefetch>
__attribute__((noinline)) void tower_r2_fwd_general_u2(uint8_t* __restrict x,
                                                       uint8_t* __restrict y,
                                                       TowerTwiddle tw,
                                                       size_t bytes,
                                                       size_t pf_bytes) noexcept {
    const __m256i vk0 = gf256_broadcast_u8(tw.k0);
    const __m256i vk1 = gf256_broadcast_u8(tw.k1);
    const __m256i vk2 = gf256_broadcast_u8(tw.k2);
    size_t pos = 0;
    for (; pos + 128 <= bytes; pos += 128) {
        if constexpr (DoPrefetch) {
            _mm_prefetch(reinterpret_cast<const char*>(x + pos + pf_bytes), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(y + pos + pf_bytes), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(x + pos + 64 + pf_bytes), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(y + pos + 64 + pf_bytes), _MM_HINT_T0);
        }
        auto* xp = reinterpret_cast<__m256i*>(x + pos);
        auto* yp = reinterpret_cast<__m256i*>(y + pos);
        PlanarVec32 vx0{_mm256_loadu_si256(xp), _mm256_loadu_si256(xp + 1)};
        PlanarVec32 vy0{_mm256_loadu_si256(yp), _mm256_loadu_si256(yp + 1)};
        PlanarVec32 vx1{_mm256_loadu_si256(xp + 2), _mm256_loadu_si256(xp + 3)};
        PlanarVec32 vy1{_mm256_loadu_si256(yp + 2), _mm256_loadu_si256(yp + 3)};
        tower_butterfly_fwd_vec<TwiddleKind::General>(vx0, vy0, vk0, vk1, vk2);
        tower_butterfly_fwd_vec<TwiddleKind::General>(vx1, vy1, vk0, vk1, vk2);
        _mm256_storeu_si256(xp, vx0.lo);
        _mm256_storeu_si256(xp + 1, vx0.hi);
        _mm256_storeu_si256(yp, vy0.lo);
        _mm256_storeu_si256(yp + 1, vy0.hi);
        _mm256_storeu_si256(xp + 2, vx1.lo);
        _mm256_storeu_si256(xp + 3, vx1.hi);
        _mm256_storeu_si256(yp + 2, vy1.lo);
        _mm256_storeu_si256(yp + 3, vy1.hi);
    }
    for (; pos + 64 <= bytes; pos += 64) {
        auto* xp = reinterpret_cast<__m256i*>(x + pos);
        auto* yp = reinterpret_cast<__m256i*>(y + pos);
        PlanarVec32 vx{_mm256_loadu_si256(xp), _mm256_loadu_si256(xp + 1)};
        PlanarVec32 vy{_mm256_loadu_si256(yp), _mm256_loadu_si256(yp + 1)};
        tower_butterfly_fwd_vec<TwiddleKind::General>(vx, vy, vk0, vk1, vk2);
        _mm256_storeu_si256(xp, vx.lo);
        _mm256_storeu_si256(xp + 1, vx.hi);
        _mm256_storeu_si256(yp, vy.lo);
        _mm256_storeu_si256(yp + 1, vy.hi);
    }
}

template <bool DoPrefetch>
__attribute__((noinline)) void tower_r2_inv_general_u2(uint8_t* __restrict x,
                                                       uint8_t* __restrict y,
                                                       TowerTwiddle tw,
                                                       size_t bytes,
                                                       size_t pf_bytes) noexcept {
    const __m256i vk0 = gf256_broadcast_u8(tw.k0);
    const __m256i vk1 = gf256_broadcast_u8(tw.k1);
    const __m256i vk2 = gf256_broadcast_u8(tw.k2);
    size_t pos = 0;
    for (; pos + 128 <= bytes; pos += 128) {
        if constexpr (DoPrefetch) {
            _mm_prefetch(reinterpret_cast<const char*>(x + pos + pf_bytes), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(y + pos + pf_bytes), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(x + pos + 64 + pf_bytes), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(y + pos + 64 + pf_bytes), _MM_HINT_T0);
        }
        auto* xp = reinterpret_cast<__m256i*>(x + pos);
        auto* yp = reinterpret_cast<__m256i*>(y + pos);
        PlanarVec32 vx0{_mm256_loadu_si256(xp), _mm256_loadu_si256(xp + 1)};
        PlanarVec32 vy0{_mm256_loadu_si256(yp), _mm256_loadu_si256(yp + 1)};
        PlanarVec32 vx1{_mm256_loadu_si256(xp + 2), _mm256_loadu_si256(xp + 3)};
        PlanarVec32 vy1{_mm256_loadu_si256(yp + 2), _mm256_loadu_si256(yp + 3)};
        tower_butterfly_inv_vec<TwiddleKind::General>(vx0, vy0, vk0, vk1, vk2);
        tower_butterfly_inv_vec<TwiddleKind::General>(vx1, vy1, vk0, vk1, vk2);
        _mm256_storeu_si256(xp, vx0.lo);
        _mm256_storeu_si256(xp + 1, vx0.hi);
        _mm256_storeu_si256(yp, vy0.lo);
        _mm256_storeu_si256(yp + 1, vy0.hi);
        _mm256_storeu_si256(xp + 2, vx1.lo);
        _mm256_storeu_si256(xp + 3, vx1.hi);
        _mm256_storeu_si256(yp + 2, vy1.lo);
        _mm256_storeu_si256(yp + 3, vy1.hi);
    }
    for (; pos + 64 <= bytes; pos += 64) {
        auto* xp = reinterpret_cast<__m256i*>(x + pos);
        auto* yp = reinterpret_cast<__m256i*>(y + pos);
        PlanarVec32 vx{_mm256_loadu_si256(xp), _mm256_loadu_si256(xp + 1)};
        PlanarVec32 vy{_mm256_loadu_si256(yp), _mm256_loadu_si256(yp + 1)};
        tower_butterfly_inv_vec<TwiddleKind::General>(vx, vy, vk0, vk1, vk2);
        _mm256_storeu_si256(xp, vx.lo);
        _mm256_storeu_si256(xp + 1, vx.hi);
        _mm256_storeu_si256(yp, vy.lo);
        _mm256_storeu_si256(yp + 1, vy.hi);
    }
}

void tower_r2_fwd_gfni(uint8_t* x,
                       uint8_t* y,
                       const TowerTwiddle& tw,
                       size_t bytes,
                       size_t pf_bytes,
                       uint8_t unroll) noexcept {
    switch (tw.kind) {
        case TwiddleKind::Zero: xor_mem_avx2(y, x, bytes); return;
        case TwiddleKind::One: unit_bfly_fwd_avx2(x, y, bytes); return;
        case TwiddleKind::Subfield: sub_r2_fwd_gfni(x, y, tw.k0, bytes, pf_bytes, unroll); return;
        case TwiddleKind::ImaginaryUnitW1: tower_r2_fwd_k<TwiddleKind::ImaginaryUnitW1>(x, y, tw, bytes); return;
        case TwiddleKind::ImaginaryUnitK1: tower_r2_fwd_k<TwiddleKind::ImaginaryUnitK1>(x, y, tw, bytes); return;
        case TwiddleKind::Imaginary: tower_r2_fwd_k<TwiddleKind::Imaginary>(x, y, tw, bytes); return;
        case TwiddleKind::DiagonalUnit: tower_r2_fwd_k<TwiddleKind::DiagonalUnit>(x, y, tw, bytes); return;
        case TwiddleKind::DiagonalUnitK1: tower_r2_fwd_k<TwiddleKind::DiagonalUnitK1>(x, y, tw, bytes); return;
        case TwiddleKind::Diagonal: tower_r2_fwd_k<TwiddleKind::Diagonal>(x, y, tw, bytes); return;
        case TwiddleKind::UnitK0K1: tower_r2_fwd_k<TwiddleKind::UnitK0K1>(x, y, tw, bytes); return;
        case TwiddleKind::UnitK1K2: tower_r2_fwd_k<TwiddleKind::UnitK1K2>(x, y, tw, bytes); return;
        case TwiddleKind::UnitK0: tower_r2_fwd_k<TwiddleKind::UnitK0>(x, y, tw, bytes); return;
        case TwiddleKind::UnitK1: tower_r2_fwd_k<TwiddleKind::UnitK1>(x, y, tw, bytes); return;
        case TwiddleKind::UnitK2: tower_r2_fwd_k<TwiddleKind::UnitK2>(x, y, tw, bytes); return;
        case TwiddleKind::General:
        default:
            if (unroll >= 2u && bytes >= 128u) {
                if (pf_bytes > 0) tower_r2_fwd_general_u2<true>(x, y, tw, bytes, pf_bytes);
                else tower_r2_fwd_general_u2<false>(x, y, tw, bytes, 0);
            } else {
                tower_r2_fwd_k<TwiddleKind::General>(x, y, tw, bytes);
            }
            return;
    }
}

void tower_r2_inv_gfni(uint8_t* x,
                       uint8_t* y,
                       const TowerTwiddle& tw,
                       size_t bytes,
                       size_t pf_bytes,
                       uint8_t unroll) noexcept {
    switch (tw.kind) {
        case TwiddleKind::Zero: xor_mem_avx2(y, x, bytes); return;
        case TwiddleKind::One: unit_bfly_inv_avx2(x, y, bytes); return;
        case TwiddleKind::Subfield: sub_r2_inv_gfni(x, y, tw.k0, bytes, pf_bytes, unroll); return;
        case TwiddleKind::ImaginaryUnitW1: tower_r2_inv_k<TwiddleKind::ImaginaryUnitW1>(x, y, tw, bytes); return;
        case TwiddleKind::ImaginaryUnitK1: tower_r2_inv_k<TwiddleKind::ImaginaryUnitK1>(x, y, tw, bytes); return;
        case TwiddleKind::Imaginary: tower_r2_inv_k<TwiddleKind::Imaginary>(x, y, tw, bytes); return;
        case TwiddleKind::DiagonalUnit: tower_r2_inv_k<TwiddleKind::DiagonalUnit>(x, y, tw, bytes); return;
        case TwiddleKind::DiagonalUnitK1: tower_r2_inv_k<TwiddleKind::DiagonalUnitK1>(x, y, tw, bytes); return;
        case TwiddleKind::Diagonal: tower_r2_inv_k<TwiddleKind::Diagonal>(x, y, tw, bytes); return;
        case TwiddleKind::UnitK0K1: tower_r2_inv_k<TwiddleKind::UnitK0K1>(x, y, tw, bytes); return;
        case TwiddleKind::UnitK1K2: tower_r2_inv_k<TwiddleKind::UnitK1K2>(x, y, tw, bytes); return;
        case TwiddleKind::UnitK0: tower_r2_inv_k<TwiddleKind::UnitK0>(x, y, tw, bytes); return;
        case TwiddleKind::UnitK1: tower_r2_inv_k<TwiddleKind::UnitK1>(x, y, tw, bytes); return;
        case TwiddleKind::UnitK2: tower_r2_inv_k<TwiddleKind::UnitK2>(x, y, tw, bytes); return;
        case TwiddleKind::General:
        default:
            if (unroll >= 2u && bytes >= 128u) {
                if (pf_bytes > 0) tower_r2_inv_general_u2<true>(x, y, tw, bytes, pf_bytes);
                else tower_r2_inv_general_u2<false>(x, y, tw, bytes, 0);
            } else {
                tower_r2_inv_k<TwiddleKind::General>(x, y, tw, bytes);
            }
            return;
    }
}

inline void tower_r2_fwd_lo_only_gfni(uint8_t* x,
                                      const uint8_t* y,
                                      const TowerTwiddle& tw,
                                      size_t bytes) noexcept {
    if (tw.kind == TwiddleKind::Subfield) {
        sub_r2_fwd_lo_only_gfni(x, y, tw.k0, bytes);
    } else {
        tower_scale_xor_mem_gfni(x, y, tw, bytes);
    }
}

inline void tower_r2_inv_zero_hi_gfni(uint8_t* x,
                                      uint8_t* y,
                                      const TowerTwiddle& tw,
                                      uint8_t alpha,
                                      size_t bytes) noexcept {
    // Input is (x, 0) -> y = x, x' = x ^ (tw * x) = (1 ^ tw) * x!
    if (tw.kind == TwiddleKind::Zero) {
        copy_mem_avx2(y, x, bytes);
        return;
    }
    if (tw.kind == TwiddleKind::One) {
        copy_mem_avx2(y, x, bytes);
        std::memset(x, 0, bytes);
        return;
    }
    if (tw.kind == TwiddleKind::Subfield) {
        sub_r2_inv_zero_hi_gfni(x, y, tw.k0, bytes);
        return;
    }
    copy_mem_avx2(y, x, bytes);
    // Recover w0 = k0, w1 = k0 ^ k2, so (1 ^ w) has w0' = 1 ^ k0, w1' = w1.
    const uint8_t w0 = static_cast<uint8_t>(tw.k0 ^ 1u);
    const uint8_t w1 = static_cast<uint8_t>(tw.k0 ^ tw.k2);
    const TowerTwiddle tw_1m = make_tower_twiddle(w0, w1, alpha);
    tower_scale_mem_gfni(x, y, tw_1m, bytes);
}

// Planar GF(2^16) 2-stage Fused Cantor Radix-4 (8 data + 3 tw + 4 scratch = 15 YMMs, 0 spills!).
// tw3[0] = m02 (stage hi), tw3[1] = m01 (stage lo half 0), tw3[2] = m23 (stage lo half 1).
template <bool Z02, bool Sub02>
__attribute__((noinline)) void tower_r4_cantor_fwd_gfni_t(uint8_t* __restrict p0,
                                                          uint8_t* __restrict p1,
                                                          uint8_t* __restrict p2,
                                                          uint8_t* __restrict p3,
                                                          const TowerTwiddle* __restrict tw3,
                                                          size_t bytes) noexcept {
    for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
        const TowerTwiddle* tw = tw3;
        asm("" : "+r"(tw));  // Keep 8 data regs live without LICM hoisting all 9 twiddle vectors!

        auto* q0 = reinterpret_cast<__m256i*>(p0 + pos);
        auto* q1 = reinterpret_cast<__m256i*>(p1 + pos);
        auto* q2 = reinterpret_cast<__m256i*>(p2 + pos);
        auto* q3 = reinterpret_cast<__m256i*>(p3 + pos);

        PlanarVec32 a0{_mm256_loadu_si256(q0), _mm256_loadu_si256(q0 + 1)};
        PlanarVec32 a1{_mm256_loadu_si256(q1), _mm256_loadu_si256(q1 + 1)};
        PlanarVec32 a2{_mm256_loadu_si256(q2), _mm256_loadu_si256(q2 + 1)};
        PlanarVec32 a3{_mm256_loadu_si256(q3), _mm256_loadu_si256(q3 + 1)};

        // Stage hi (tw[0]): (a0, a2), (a1, a3)
        if constexpr (Z02) {
            a2 = tower_xor_vec(a2, a0);
            a3 = tower_xor_vec(a3, a1);
        } else if constexpr (Sub02) {
            const __m256i vk0 = gf256_broadcast_u8(tw[0].k0);
            a0.lo = _mm256_xor_si256(a0.lo, _mm256_gf2p8mul_epi8(a2.lo, vk0));
            a0.hi = _mm256_xor_si256(a0.hi, _mm256_gf2p8mul_epi8(a2.hi, vk0));
            a2 = tower_xor_vec(a2, a0);
            a1.lo = _mm256_xor_si256(a1.lo, _mm256_gf2p8mul_epi8(a3.lo, vk0));
            a1.hi = _mm256_xor_si256(a1.hi, _mm256_gf2p8mul_epi8(a3.hi, vk0));
            a3 = tower_xor_vec(a3, a1);
        } else {
            const __m256i vk0 = gf256_broadcast_u8(tw[0].k0);
            const __m256i vk1 = gf256_broadcast_u8(tw[0].k1);
            const __m256i vk2 = gf256_broadcast_u8(tw[0].k2);
            tower_butterfly_fwd_vec<TwiddleKind::General>(a0, a2, vk0, vk1, vk2);
            tower_butterfly_fwd_vec<TwiddleKind::General>(a1, a3, vk0, vk1, vk2);
        }

        // Stage lo half 0 (tw[1]): (a0, a1)
        {
            const __m256i vk0 = gf256_broadcast_u8(tw[1].k0);
            const __m256i vk1 = gf256_broadcast_u8(tw[1].k1);
            const __m256i vk2 = gf256_broadcast_u8(tw[1].k2);
            tower_butterfly_fwd_vec<TwiddleKind::General>(a0, a1, vk0, vk1, vk2);
        }

        // Stage lo half 1 (tw[2]): (a2, a3)
        {
            const __m256i vk0 = gf256_broadcast_u8(tw[2].k0);
            const __m256i vk1 = gf256_broadcast_u8(tw[2].k1);
            const __m256i vk2 = gf256_broadcast_u8(tw[2].k2);
            tower_butterfly_fwd_vec<TwiddleKind::General>(a2, a3, vk0, vk1, vk2);
        }

        _mm256_storeu_si256(q0, a0.lo);
        _mm256_storeu_si256(q0 + 1, a0.hi);
        _mm256_storeu_si256(q1, a1.lo);
        _mm256_storeu_si256(q1 + 1, a1.hi);
        _mm256_storeu_si256(q2, a2.lo);
        _mm256_storeu_si256(q2 + 1, a2.hi);
        _mm256_storeu_si256(q3, a3.lo);
        _mm256_storeu_si256(q3 + 1, a3.hi);
    }
}

template <bool Z02, bool Sub02>
__attribute__((noinline)) void tower_r4_cantor_inv_gfni_t(uint8_t* __restrict p0,
                                                          uint8_t* __restrict p1,
                                                          uint8_t* __restrict p2,
                                                          uint8_t* __restrict p3,
                                                          const TowerTwiddle* __restrict tw3,
                                                          size_t bytes) noexcept {
    for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
        const TowerTwiddle* tw = tw3;
        asm("" : "+r"(tw));

        auto* q0 = reinterpret_cast<__m256i*>(p0 + pos);
        auto* q1 = reinterpret_cast<__m256i*>(p1 + pos);
        auto* q2 = reinterpret_cast<__m256i*>(p2 + pos);
        auto* q3 = reinterpret_cast<__m256i*>(p3 + pos);

        PlanarVec32 a0{_mm256_loadu_si256(q0), _mm256_loadu_si256(q0 + 1)};
        PlanarVec32 a1{_mm256_loadu_si256(q1), _mm256_loadu_si256(q1 + 1)};
        PlanarVec32 a2{_mm256_loadu_si256(q2), _mm256_loadu_si256(q2 + 1)};
        PlanarVec32 a3{_mm256_loadu_si256(q3), _mm256_loadu_si256(q3 + 1)};

        // Stage lo inverse: (a0, a1), (a2, a3)
        {
            const __m256i vk0 = gf256_broadcast_u8(tw[1].k0);
            const __m256i vk1 = gf256_broadcast_u8(tw[1].k1);
            const __m256i vk2 = gf256_broadcast_u8(tw[1].k2);
            tower_butterfly_inv_vec<TwiddleKind::General>(a0, a1, vk0, vk1, vk2);
        }
        {
            const __m256i vk0 = gf256_broadcast_u8(tw[2].k0);
            const __m256i vk1 = gf256_broadcast_u8(tw[2].k1);
            const __m256i vk2 = gf256_broadcast_u8(tw[2].k2);
            tower_butterfly_inv_vec<TwiddleKind::General>(a2, a3, vk0, vk1, vk2);
        }

        // Stage hi inverse: (a0, a2), (a1, a3)
        if constexpr (Z02) {
            a2 = tower_xor_vec(a2, a0);
            a3 = tower_xor_vec(a3, a1);
        } else if constexpr (Sub02) {
            const __m256i vk0 = gf256_broadcast_u8(tw[0].k0);
            a2 = tower_xor_vec(a2, a0);
            a0.lo = _mm256_xor_si256(a0.lo, _mm256_gf2p8mul_epi8(a2.lo, vk0));
            a0.hi = _mm256_xor_si256(a0.hi, _mm256_gf2p8mul_epi8(a2.hi, vk0));
            a3 = tower_xor_vec(a3, a1);
            a1.lo = _mm256_xor_si256(a1.lo, _mm256_gf2p8mul_epi8(a3.lo, vk0));
            a1.hi = _mm256_xor_si256(a1.hi, _mm256_gf2p8mul_epi8(a3.hi, vk0));
        } else {
            const __m256i vk0 = gf256_broadcast_u8(tw[0].k0);
            const __m256i vk1 = gf256_broadcast_u8(tw[0].k1);
            const __m256i vk2 = gf256_broadcast_u8(tw[0].k2);
            tower_butterfly_inv_vec<TwiddleKind::General>(a0, a2, vk0, vk1, vk2);
            tower_butterfly_inv_vec<TwiddleKind::General>(a1, a3, vk0, vk1, vk2);
        }

        _mm256_storeu_si256(q0, a0.lo);
        _mm256_storeu_si256(q0 + 1, a0.hi);
        _mm256_storeu_si256(q1, a1.lo);
        _mm256_storeu_si256(q1 + 1, a1.hi);
        _mm256_storeu_si256(q2, a2.lo);
        _mm256_storeu_si256(q2 + 1, a2.hi);
        _mm256_storeu_si256(q3, a3.lo);
        _mm256_storeu_si256(q3 + 1, a3.hi);
    }
}

inline void tower_r4_cantor_fwd_gfni(uint8_t* p0,
                                     uint8_t* p1,
                                     uint8_t* p2,
                                     uint8_t* p3,
                                     const TowerTwiddle& tw02,
                                     const TowerTwiddle& tw01,
                                     const TowerTwiddle& tw23,
                                     size_t bytes) noexcept {
    const TowerTwiddle tw3[3] = {tw02, tw01, tw23};
    if (tw02.kind == TwiddleKind::Zero) {
        tower_r4_cantor_fwd_gfni_t<true, false>(p0, p1, p2, p3, tw3, bytes);
    } else if (tw02.kind == TwiddleKind::Subfield || tw02.kind == TwiddleKind::One) {
        tower_r4_cantor_fwd_gfni_t<false, true>(p0, p1, p2, p3, tw3, bytes);
    } else {
        tower_r4_cantor_fwd_gfni_t<false, false>(p0, p1, p2, p3, tw3, bytes);
    }
}

inline void tower_r4_cantor_inv_gfni(uint8_t* p0,
                                     uint8_t* p1,
                                     uint8_t* p2,
                                     uint8_t* p3,
                                     const TowerTwiddle& tw02,
                                     const TowerTwiddle& tw01,
                                     const TowerTwiddle& tw23,
                                     size_t bytes) noexcept {
    const TowerTwiddle tw3[3] = {tw02, tw01, tw23};
    if (tw02.kind == TwiddleKind::Zero) {
        tower_r4_cantor_inv_gfni_t<true, false>(p0, p1, p2, p3, tw3, bytes);
    } else if (tw02.kind == TwiddleKind::Subfield || tw02.kind == TwiddleKind::One) {
        tower_r4_cantor_inv_gfni_t<false, true>(p0, p1, p2, p3, tw3, bytes);
    } else {
        tower_r4_cantor_inv_gfni_t<false, false>(p0, p1, p2, p3, tw3, bytes);
    }
}

// Accumulate acc ^= x * tw using <= 3 scratch YMMs (1 broadcast at a time -> 0 spills!).
__attribute__((always_inline)) inline void tower_mul_xor_lowreg(PlanarVec32& acc,
                                                                PlanarVec32 x,
                                                                const TowerTwiddle* tw) noexcept {
    const __m256i p0 = _mm256_gf2p8mul_epi8(x.lo, gf256_broadcast_u8(tw->k0));
    acc.lo = _mm256_xor_si256(acc.lo, p0);
    acc.hi = _mm256_xor_si256(acc.hi, p0);
    const __m256i p1 = _mm256_gf2p8mul_epi8(x.hi, gf256_broadcast_u8(tw->k1));
    acc.lo = _mm256_xor_si256(acc.lo, p1);
    const __m256i s = _mm256_xor_si256(x.lo, x.hi);
    const __m256i p2 = _mm256_gf2p8mul_epi8(s, gf256_broadcast_u8(tw->k2));
    acc.hi = _mm256_xor_si256(acc.hi, p2);
}

// Planar GF(2^16) Stage-Decoupled Depth-1 F_4 Radix-4 (mu0 == 0 uses sub_r4_f4_zero_*!
// General mu0 != 0 uses <= 12 YMMs live, true Depth-1 S(mu0) + fixed F_4-DFT, 0 spills!).
// tw3 layout: {tw_mu0, tw_k2, tw_k3}.
__attribute__((noinline)) void tower_r4_f4_gen_fwd_gfni(uint8_t* __restrict p0,
                                                        uint8_t* __restrict p1,
                                                        uint8_t* __restrict p2,
                                                        uint8_t* __restrict p3,
                                                        const TowerTwiddle* __restrict tw3,
                                                        uint8_t omega,
                                                        size_t bytes) noexcept {
    for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
        const TowerTwiddle* tw = tw3;
        auto* q0 = reinterpret_cast<__m256i*>(p0 + pos);
        auto* q1 = reinterpret_cast<__m256i*>(p1 + pos);
        auto* q2 = reinterpret_cast<__m256i*>(p2 + pos);
        auto* q3 = reinterpret_cast<__m256i*>(p3 + pos);

        PlanarVec32 a0{_mm256_loadu_si256(q0), _mm256_loadu_si256(q0 + 1)};
        PlanarVec32 a1{_mm256_loadu_si256(q1), _mm256_loadu_si256(q1 + 1)};
        PlanarVec32 a2{_mm256_loadu_si256(q2), _mm256_loadu_si256(q2 + 1)};
        const PlanarVec32 a3{_mm256_loadu_si256(q3), _mm256_loadu_si256(q3 + 1)};

        // Exact Depth-1 S(mu0): every mul reads original (a1, a2, a3), max 11 YMMs live!
        asm("" : "+r"(tw));
        tower_mul_xor_lowreg(a0, a1, &tw[0]);
        asm("" : "+r"(tw));
        tower_mul_xor_lowreg(a0, a2, &tw[1]);
        tower_mul_xor_lowreg(a1, a3, &tw[1]);
        asm("" : "+r"(tw));
        tower_mul_xor_lowreg(a0, a3, &tw[2]);
        asm("" : "+r"(tw));
        tower_mul_xor_lowreg(a2, a3, &tw[0]);

        // Store y0 = u0 and y1 = u0 ^ u1 early to keep peak live YMMs <= 12!
        _mm256_storeu_si256(q0, a0.lo);
        _mm256_storeu_si256(q0 + 1, a0.hi);
        _mm256_storeu_si256(q1, _mm256_xor_si256(a0.lo, a1.lo));
        _mm256_storeu_si256(q1 + 1, _mm256_xor_si256(a0.hi, a1.hi));

        // Fixed F_4-DFT: s = u1 ^ u3, ws = omega * s (subfield 2 muls!)
        a1.lo = _mm256_xor_si256(a1.lo, a3.lo);
        a1.hi = _mm256_xor_si256(a1.hi, a3.hi);
        const __m256i vom = gf256_broadcast_u8(omega);
        a2.lo = _mm256_xor_si256(_mm256_xor_si256(a0.lo, a2.lo), _mm256_gf2p8mul_epi8(a1.lo, vom));
        a2.hi = _mm256_xor_si256(_mm256_xor_si256(a0.hi, a2.hi), _mm256_gf2p8mul_epi8(a1.hi, vom));
        _mm256_storeu_si256(q2, a2.lo);
        _mm256_storeu_si256(q2 + 1, a2.hi);
        _mm256_storeu_si256(q3, _mm256_xor_si256(a2.lo, a1.lo));
        _mm256_storeu_si256(q3 + 1, _mm256_xor_si256(a2.hi, a1.hi));
    }
}

__attribute__((noinline)) void tower_r4_f4_gen_inv_gfni(uint8_t* __restrict p0,
                                                        uint8_t* __restrict p1,
                                                        uint8_t* __restrict p2,
                                                        uint8_t* __restrict p3,
                                                        const TowerTwiddle* __restrict tw3,
                                                        uint8_t omega,
                                                        size_t bytes) noexcept {
    for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
        const TowerTwiddle* tw = tw3;
        auto* q0 = reinterpret_cast<__m256i*>(p0 + pos);
        auto* q1 = reinterpret_cast<__m256i*>(p1 + pos);
        auto* q2 = reinterpret_cast<__m256i*>(p2 + pos);
        auto* q3 = reinterpret_cast<__m256i*>(p3 + pos);

        PlanarVec32 a0{_mm256_loadu_si256(q0), _mm256_loadu_si256(q0 + 1)};
        PlanarVec32 a1{_mm256_loadu_si256(q1), _mm256_loadu_si256(q1 + 1)};
        PlanarVec32 a2{_mm256_loadu_si256(q2), _mm256_loadu_si256(q2 + 1)};
        PlanarVec32 a3{_mm256_loadu_si256(q3), _mm256_loadu_si256(q3 + 1)};

        // In-place inverse F_4-DFT -> (a0=u0, a1=u1, a2=u2, a3=u3) using <= 11 YMMs!
        a1 = tower_xor_vec(a0, a1);
        a3 = tower_xor_vec(a2, a3);  // s = y2 ^ y3
        uint8_t om = omega;
        asm("" : "+r"(om));
        const __m256i vom = gf256_broadcast_u8(om);
        a2.lo = _mm256_xor_si256(_mm256_xor_si256(a0.lo, a2.lo), _mm256_gf2p8mul_epi8(a3.lo, vom));
        a2.hi = _mm256_xor_si256(_mm256_xor_si256(a0.hi, a2.hi), _mm256_gf2p8mul_epi8(a3.hi, vom));
        a3 = tower_xor_vec(a1, a3);  // u3 = u1 ^ s (unchanged by S(mu0), store immediately!)
        _mm256_storeu_si256(q3, a3.lo);
        _mm256_storeu_si256(q3 + 1, a3.hi);

        // Exact involution S(mu0)^(-1) = S(mu0): serialize schedule with 0-cycle barriers
        // so GCC pre-RA scheduler never hoists all 15 products live simultaneously (<= 12 YMMs!).
        asm("" : "+r"(tw), "+x"(a0.lo), "+x"(a0.hi), "+x"(a1.lo), "+x"(a1.hi), "+x"(a2.lo), "+x"(a2.hi));
        tower_mul_xor_lowreg(a0, a1, &tw[0]);
        asm("" : "+r"(tw), "+x"(a0.lo), "+x"(a0.hi));
        tower_mul_xor_lowreg(a0, a2, &tw[1]);
        asm("" : "+r"(tw), "+x"(a0.lo), "+x"(a0.hi));
        tower_mul_xor_lowreg(a1, a3, &tw[1]);
        _mm256_storeu_si256(q1, a1.lo);
        _mm256_storeu_si256(q1 + 1, a1.hi);
        asm("" : "+r"(tw), "+x"(a0.lo), "+x"(a0.hi));
        tower_mul_xor_lowreg(a0, a3, &tw[2]);
        _mm256_storeu_si256(q0, a0.lo);
        _mm256_storeu_si256(q0 + 1, a0.hi);
        asm("" : "+r"(tw), "+x"(a2.lo), "+x"(a2.hi));
        tower_mul_xor_lowreg(a2, a3, &tw[0]);
        _mm256_storeu_si256(q2, a2.lo);
        _mm256_storeu_si256(q2 + 1, a2.hi);
    }
}

// Pre-folded Stage-Decoupled F_4 twiddle bundle hoisted outside butterfly loops.
struct DecoupledF4Prepared {
    uint16_t mu0 = 0;
    uint8_t omega = 0;
    uint8_t is_zero = 0;
    uint8_t is_subfield = 0;
    TowerTwiddle tw3[3]{};
};

inline DecoupledF4Prepared prepare_decoupled_f4(uint16_t mu0,
                                                uint8_t omega,
                                                uint8_t alpha) noexcept {
    DecoupledF4Prepared p{};
    p.mu0 = mu0;
    p.omega = omega;
    if (mu0 == 0) {
        p.is_zero = 1;
        return p;
    }
    if (tower_hi(mu0) == 0) {
        p.is_subfield = 1;
        return p;
    }
    const uint16_t k2 = static_cast<uint16_t>(tower_square(mu0, alpha) ^ mu0);
    const uint16_t k3 = tower_mul(mu0, k2, alpha);
    p.tw3[0] = make_tower_twiddle(mu0, alpha);
    p.tw3[1] = make_tower_twiddle(k2, alpha);
    p.tw3[2] = make_tower_twiddle(k3, alpha);
    return p;
}

inline void tower_r4_decoupled_f4_fwd_prepared(uint8_t* p0,
                                               uint8_t* p1,
                                               uint8_t* p2,
                                               uint8_t* p3,
                                               const DecoupledF4Prepared& prep,
                                               size_t bytes) noexcept {
    if (prep.is_zero) {
        sub_r4_f4_zero_fwd_gfni(p0, p1, p2, p3, prep.omega, bytes);
    } else if (prep.is_subfield) {
        sub_r4_f4_gen_fwd_gfni(p0, p1, p2, p3, tower_lo(prep.mu0), prep.omega, bytes);
    } else {
        tower_r4_f4_gen_fwd_gfni(p0, p1, p2, p3, prep.tw3, prep.omega, bytes);
    }
}

inline void tower_r4_decoupled_f4_inv_prepared(uint8_t* p0,
                                               uint8_t* p1,
                                               uint8_t* p2,
                                               uint8_t* p3,
                                               const DecoupledF4Prepared& prep,
                                               size_t bytes) noexcept {
    if (prep.is_zero) {
        sub_r4_f4_zero_inv_gfni(p0, p1, p2, p3, prep.omega, bytes);
    } else if (prep.is_subfield) {
        sub_r4_f4_gen_inv_gfni(p0, p1, p2, p3, tower_lo(prep.mu0), prep.omega, bytes);
    } else {
        tower_r4_f4_gen_inv_gfni(p0, p1, p2, p3, prep.tw3, prep.omega, bytes);
    }
}

// ============================================================================
// Exact General-Basis Formal Derivative (Cantor 0-mul & Arbitrary Non-Cantor!)
//   d[r] = XOR_{bit_j(r) == 0} (c_j / b_j) * c[r | 2^j],   d[n-1] = 0.
// ============================================================================

__attribute__((noinline)) void formal_deriv_cantor_range_avx2(uint8_t* slab,
                                                              uint32_t n,
                                                              size_t stride,
                                                              size_t col_begin,
                                                              size_t col_end) noexcept {
    if (n <= 1u || col_begin >= col_end) return;
    for (uint32_t r = 0; r < n; ++r) {
        uint8_t* dst = slab + static_cast<size_t>(r) * stride;
        for (size_t off = col_begin; off + 32 <= col_end; off += 32) {
            __m256i acc = _mm256_setzero_si256();
            for (uint32_t bit = 1u; bit < n; bit <<= 1) {
                if ((r & bit) == 0) {
                    const uint8_t* src = slab + static_cast<size_t>(r | bit) * stride + off;
                    acc = _mm256_xor_si256(acc, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src)));
                }
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), acc);
        }
    }
}

__attribute__((noinline)) void formal_deriv_general_row_gfni(uint8_t* slab,
                                                             uint32_t r,
                                                             uint32_t n,
                                                             size_t stride,
                                                             size_t col_begin,
                                                             size_t col_end,
                                                             const TowerTwiddle* deriv_tw) noexcept {
    uint8_t* dst = slab + static_cast<size_t>(r) * stride + col_begin;
    const size_t len = col_end - col_begin;
    std::memset(dst, 0, len);
    const uint32_t log_n = log2_pow2_u32(n);
    for (uint32_t j = 0; j < log_n; ++j) {
        const uint32_t bit = uint32_t{1} << j;
        if ((r & bit) == 0) {
            const uint8_t* src = slab + static_cast<size_t>(r | bit) * stride + col_begin;
            tower_scale_xor_mem_gfni(dst, src, deriv_tw[j], len);
        }
    }
}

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
                uint8_t* dst = slab + static_cast<size_t>(r) * stride;
                for (size_t off = 0; off + 32 <= stride; off += 32) {
                    __m256i acc = _mm256_setzero_si256();
                    for (uint32_t bit = 1u; bit < n; bit <<= 1) {
                        if ((r & bit) == 0) {
                            const uint8_t* src = slab + static_cast<size_t>(r | bit) * stride + off;
                            acc = _mm256_xor_si256(
                                acc, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src)));
                        }
                    }
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), acc);
                }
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

    // Cached encode locator for MidRateFull (zero FWHT on encode!).
    std::vector<TowerTwiddle> mid_enc_lam_tw;
    std::vector<TowerTwiddle> mid_enc_inv_lamd_tw;

    __attribute__((noinline, optimize("no-tree-vectorize"))) uint16_t eval_s(
        uint32_t j, uint16_t x) const noexcept {
        uint16_t val = x;
        for (uint32_t k = 0; k < j; ++k) {
            val = tower_mul(val, static_cast<uint16_t>(val ^ b[k]), alpha);
        }
        return val;
    }

    __attribute__((noinline, optimize("no-tree-vectorize"))) uint16_t eval_s_bar(
        uint32_t j, uint16_t x) const noexcept {
        return tower_mul(eval_s(j, x), b_inv[j], alpha);
    }

    __attribute__((noinline, optimize("no-tree-vectorize"))) uint16_t normalizer_p(
        uint32_t idx) const noexcept {
        uint16_t res = 1;
        for (uint32_t j = 0; j < 16 && idx != 0; ++j, idx >>= 1) {
            if (idx & 1u) res = tower_mul(res, b[j], alpha);
        }
        return res;
    }

    __attribute__((noinline, optimize("no-tree-vectorize"))) void init(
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
    __attribute__((noinline, optimize("no-tree-vectorize"))) void eval_locator_logs(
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
        for (uint32_t i = 0; i < n_par; ++i) {
            locator_logs[i] = mul_mod_65535(locator_logs[i], active_walsh_kernel[i]);
        }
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
    inline void scale_and_store_shard_slice(uint8_t* dst_shard,
                                            uint8_t* src_planar,
                                            size_t off,
                                            size_t len,
                                            const TowerTwiddle& tw) const noexcept {
        if (tw.kind == TwiddleKind::Zero) {
            std::memset(dst_shard + off, 0, len);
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
        const uint32_t size = uint32_t{1} << q;
        if (step == 3u) {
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
        const uint32_t size = uint32_t{1} << q;
        if (step == 3u) {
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

    size_t effective_tile_bytes_for(size_t shard_bytes,
                                    ParallelStrategy strat,
                                    uint32_t nt,
                                    uint32_t ccds) const noexcept {
        if (shard_bytes == 0) return 0;
        const size_t base = std::min(shard_bytes, static_cast<size_t>(chunk_bytes));
        if (strat == ParallelStrategy::ShardChunkParallel && nt > 1u) {
            const size_t per_t = (shard_bytes / nt) & ~size_t(63u);
            return std::min(shard_bytes, std::min(base, std::max<size_t>(64u, per_t)));
        }
        if (strat == ParallelStrategy::Hybrid2DCCD && nt > 1u) {
            const uint32_t eff_ccds = std::max<uint32_t>(1u, std::min<uint32_t>(nt, ccds));
            const size_t per_ccd = (shard_bytes / eff_ccds) & ~size_t(63u);
            return std::min(shard_bytes, std::min(base, std::max<size_t>(64u, per_ccd)));
        }
        return clamp_tile_bytes(base);
    }

    size_t required_workspace_bytes(size_t shard_bytes) const noexcept {
        if (M == 0 || shard_bytes == 0) return 0;
        if (profile == LCHProfile::HighRate && M == 1u) return 0;
        const uint32_t hw_ccds = cached_hw_num_ccds();
        const size_t meta = metadata_scratch_bytes();
        const size_t tile = effective_tile_bytes_for(shard_bytes, strategy, num_threads_hint, hw_ccds);
        const size_t sb = slab_bytes_for_tile(tile);
        const size_t num_tiles = (shard_bytes + tile - 1u) / tile;
        size_t slabs = 1;
        if (strategy == ParallelStrategy::ShardChunkParallel) {
            slabs = std::min<size_t>(num_tiles, num_threads_hint);
        } else if (strategy == ParallelStrategy::Hybrid2DCCD) {
            const uint32_t ccds = std::max<uint32_t>(1u, std::min<uint32_t>(num_threads_hint, hw_ccds));
            slabs = (num_tiles <= 1u) ? 1u : std::min<size_t>(num_tiles, ccds);
        }
        return meta + slabs * sb;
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
        const size_t nt_cap = (shard_bytes + cap - 1u) / cap;
        if (std::min(nt_cap, max_slabs) * cap <= max_total_tile_bytes) {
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
        const size_t num_tiles_64 = (shard_bytes + 63u) / 64u;

        auto finish_nt = [&]() {
            if (use_nt_stores) _mm_sfence();
        };

        if (!pool || pool->num_threads() <= 1u || strategy == ParallelStrategy::SingleThread) {
            const size_t desired = std::min(shard_bytes, static_cast<size_t>(chunk_bytes));
            const size_t tile = fit_tile_to_budget(shard_bytes, desired, 1u, avail);
            const size_t num_tiles = (shard_bytes + tile - 1u) / tile;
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
            const size_t num_tiles = (shard_bytes + tile - 1u) / tile;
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
            const size_t num_tiles = (shard_bytes + tile - 1u) / tile;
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
        const size_t num_tiles = (shard_bytes + tile - 1u) / tile;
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
            if (use_nt_stores) _mm_sfence();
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
                        uint8_t* dst_blk = acc_init ? tmp : acc;
                        for (uint32_t i = lt; i < T; i += ts) {
                            if (i < take) {
                                load_shard_slice(dst_blk + static_cast<size_t>(i) * len,
                                                 data_shards[pos + i], off, len);
                            } else {
                                std::memset(dst_blk + static_cast<size_t>(i) * len, 0, len);
                            }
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
                        pos += take;
                        shift += T;
                    }
                    fft_slab(acc, T, 0u, len, max_out, lt, ts, bar);
                    for (uint32_t r = lt; r < max_out; r += ts) {
                        if (!parity_write_mask || parity_write_mask[r] != 0) {
                            store_shard_slice(parity_shards[r],
                                              acc + static_cast<size_t>(r) * len, off, len);
                        }
                    }
                    if (ts > 1u) barrier_sync_r2b(bar);
                });
        }

        if (profile == LCHProfile::LowRate) {
            const uint32_t P = block;
            return dispatch_tiles(
                shard_bytes, workspace, pool,
                [&](uint8_t* slab, size_t off, size_t len, uint32_t lt, uint32_t ts,
                    SpinBarrier* bar) {
                    uint8_t* coeffs = slab;
                    uint8_t* ev = slab + static_cast<size_t>(P) * len;
                    for (uint32_t i = lt; i < P; i += ts) {
                        if (i < K) {
                            load_shard_slice(coeffs + static_cast<size_t>(i) * len,
                                             data_shards[i], off, len);
                        } else {
                            std::memset(coeffs + static_cast<size_t>(i) * len, 0, len);
                        }
                    }
                    if (ts > 1u) barrier_sync_r2b(bar);
                    ifft_slab(coeffs, P, 0u, len, K, lt, ts, bar);

                    uint32_t p_done = 0;
                    uint32_t shift = P;
                    while (p_done < M) {
                        const uint32_t take = std::min(P, M - p_done);
                        uint32_t blk_out = take;
                        if (parity_write_mask) {
                            blk_out = 0;
                            for (uint32_t i = 0; i < take; ++i) {
                                if (parity_write_mask[p_done + i] != 0) blk_out = i + 1u;
                            }
                        }
                        if (blk_out > 0) {
                            for (uint32_t i = lt; i < P; i += ts) {
                                copy_mem_avx2(ev + static_cast<size_t>(i) * len,
                                              coeffs + static_cast<size_t>(i) * len, len);
                            }
                            if (ts > 1u) barrier_sync_r2b(bar);
                            fft_slab(ev, P, shift, len, blk_out, lt, ts, bar);
                            for (uint32_t i = lt; i < blk_out; i += ts) {
                                if (!parity_write_mask || parity_write_mask[p_done + i] != 0) {
                                    store_shard_slice(parity_shards[p_done + i],
                                                      ev + static_cast<size_t>(i) * len, off, len);
                                }
                            }
                            if (ts > 1u) barrier_sync_r2b(bar);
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
                for (uint32_t i = lt; i < n_par; i += ts) {
                    if (i < K) {
                        load_and_scale_shard_slice(slab + static_cast<size_t>(i) * len,
                                                   data_shards[i], off, len, mid_enc_lam_tw[i]);
                    } else {
                        std::memset(slab + static_cast<size_t>(i) * len, 0, len);
                    }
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
    // Core Decode Implementations (R==1, Alg 5 HighRate, Alg 4 LowRate, MidRate)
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
                if (use_nt_stores) _mm_sfence();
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

        // Parity at [0..M-1], punctured at [M..T-1], data at [T..T+K-1], shortened at [T+K..n_par-1].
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

        // Pad to EXACTLY T erasures (prefer surviving parity first, then trailing surviving data).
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
                    uint8_t* dst_blk = acc_init ? tmp : h_later;
                    for (uint32_t i = lt; i < T; i += ts) {
                        const uint32_t coord = bm.off + i;
                        if (i < bm.surv_in_lim && virt_erased[coord] == 0) {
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
                if (!acc_init) {
                    for (uint32_t i = lt; i < T; i += ts) {
                        std::memset(h_later + static_cast<size_t>(i) * len, 0, len);
                    }
                    if (ts > 1u) barrier_sync_r2b(bar);
                }

                // Step 2: h_on_vt = FFT_0(h_later) ^ ftilde_0; z_eval0 = h_on_vt * Lambda_0.
                fft_slab(h_later, T, 0u, len, blk0_active_lim, lt, ts, bar);
                for (uint32_t i = lt; i < T; i += ts) {
                    uint8_t* row = h_later + static_cast<size_t>(i) * len;
                    if (i < blk0_active_lim && virt_erased[i] == 0) {
                        uint8_t* p_tmp = tmp + static_cast<size_t>(i) * len;
                        load_shard_slice(p_tmp, shards[K + i], off, len);
                        xor_mem_avx2(row, p_tmp, len);
                        tower_scale_mem_gfni(row, row, blk0_lam_tw[i], len);
                    } else {
                        std::memset(row, 0, len);
                    }
                }
                if (ts > 1u) barrier_sync_r2b(bar);

                // Step 3: z_coeffs = IFFT_0(z_eval0).
                ifft_slab(h_later, T, 0u, len, blk0_active_lim, lt, ts, bar);

                // Step 4: Evaluate FFT_blk(z_coeffs) ONLY on data blocks with real erased data!
                for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                    const auto& bm = blocks[blk];
                    if (bm.erased_out_lim == 0) continue;
                    for (uint32_t i = lt; i < T; i += ts) {
                        copy_mem_avx2(tmp + static_cast<size_t>(i) * len,
                                      h_later + static_cast<size_t>(i) * len, len);
                    }
                    if (ts > 1u) barrier_sync_r2b(bar);
                    fft_slab(tmp, T, bm.off, len, bm.erased_out_lim, lt, ts, bar);
                    const ErasedItem* items = erased_items + bm.item_begin;
                    for (uint32_t idx = lt; idx < bm.item_count; idx += ts) {
                        const uint32_t local_i = items[idx].index;
                        const uint32_t data_j = (bm.off + local_i) - T;
                        scale_and_store_shard_slice(shards[data_j],
                                                    tmp + static_cast<size_t>(local_i) * len, off,
                                                    len, items[idx].tw);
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

        // Carve 64B-aligned POD metadata from CodecWorkspace prefix (ZERO heap allocations!).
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
        // Data at [0..K-1], shortened at [K..P-1], parity at [P..P+M-1], punctured at [P+M..n_par-1].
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

        const CodecStatus st = dispatch_tiles(
            shard_bytes, workspace, pool,
            [&](uint8_t* slab, size_t off, size_t len, uint32_t lt, uint32_t ts,
                SpinBarrier* bar) {
                uint8_t* g = slab;
                uint8_t* tmp = slab + static_cast<size_t>(P) * len;

                // Step 1: Block 0 IFFT + formal derivative (skip if Block 0 is completely zero!).
                if (blk0_in_lim > 0) {
                    for (uint32_t i = lt; i < P; i += ts) {
                        if (i < blk0_in_lim && erased_parent[i] == 0) {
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
                    for (uint32_t i = lt; i < P; i += ts) {
                        const uint32_t coord = pb.off + i;
                        if (i < pb.in_lim && erased_parent[coord] == 0) {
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

        // Carve 64B-aligned POD metadata from CodecWorkspace prefix (ZERO heap allocations!).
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
        if (n_rec == 0) return CodecStatus::Ok;

        return dispatch_tiles(
            shard_bytes, workspace, pool,
            [&](uint8_t* slab, size_t off, size_t len, uint32_t lt, uint32_t ts,
                SpinBarrier* bar) {
                for (uint32_t i = lt; i < n_par; i += ts) {
                    if (i < in_lim && erased_parent[i] == 0) {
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
};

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
    for (uint32_t i = 0; i < cfg_.N; ++i) {
        const bool need =
            (erased_mask[i] == 0) || (mode == DecodeMode::RecoverAllErased) || (i < cfg_.K);
        if (need && !shards[i]) return CodecStatus::InvalidArguments;
    }
    return impl_->decode_internal(shards, erased_mask, shard_bytes, workspace, pool, mode);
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
