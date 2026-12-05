#include "fafft/regime1_gf256_lch.hpp"

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

#include "fafft/topology.hpp"

#if !defined(__AVX2__) || !defined(__GFNI__)
#error "regime1_gf256_lch.cpp requires strict AVX2 + GFNI (-mavx2 -mgfni)"
#endif
#if defined(__AVX512F__) || defined(__AVX512VL__) || defined(__AVX512BW__) || \
    defined(__AVX512DQ__) || defined(__AVX512CD__)
#error "regime1_gf256_lch.cpp forbids AVX-512 / EVEX instructions"
#endif

namespace fafft {
namespace {

inline constexpr uint32_t kOrder8 = 256u;
inline constexpr uint32_t kModulus8 = 255u;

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

// One-time cached hardware CCD count (zero sysfs I/O on workspace_bytes()/encode()/decode()).
inline uint32_t cached_hw_num_ccds() noexcept {
    static const uint32_t kCcds = []() {
        const auto topo = discover_topology();
        return std::max<uint32_t>(1u, static_cast<uint32_t>(topo.num_ccds));
    }();
    return kCcds;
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

// ============================================================================
// Pure AVX2 + VEX GFNI Memory, Scale, GL_8 Conjugation & RAID-5 Kernels
// (Strictly ymm0..ymm15, 0 EVEX, 0 inner-loop YMM spills!)
// ============================================================================

__attribute__((noinline)) void copy_mem_avx2(uint8_t* __restrict dst,
                                             const uint8_t* __restrict src,
                                             size_t bytes) noexcept {
    size_t pos = 0;
    for (; pos + 64 <= bytes; pos += 64) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos + 32));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos), v0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos + 32), v1);
    }
    for (; pos + 32 <= bytes; pos += 32) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos), v0);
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
    for (; pos + 64 <= bytes; pos += 64) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos + 32));
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + pos), v0);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + pos + 32), v1);
    }
    for (; pos + 32 <= bytes; pos += 32) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + pos), v0);
    }
}

__attribute__((noinline)) void xor_mem_avx2(uint8_t* __restrict dst,
                                            const uint8_t* __restrict src,
                                            size_t bytes) noexcept {
    size_t pos = 0;
    for (; pos + 64 <= bytes; pos += 64) {
        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + pos));
        const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + pos + 32));
        const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
        const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos + 32));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos), _mm256_xor_si256(a0, b0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos + 32), _mm256_xor_si256(a1, b1));
    }
    for (; pos + 32 <= bytes; pos += 32) {
        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + pos));
        const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos), _mm256_xor_si256(a0, b0));
    }
}

// Note: NO __restrict on dst/src because decode_high_alg5 calls this in-place (dst == src)!
__attribute__((noinline)) void gf256_scale_mem_gfni(uint8_t* dst,
                                                    const uint8_t* src,
                                                    uint8_t c,
                                                    size_t bytes) noexcept {
    if (c == 0) {
        std::memset(dst, 0, bytes);
        return;
    }
    if (c == 1) {
        if (dst != src) copy_mem_avx2(dst, src, bytes);
        return;
    }
    const __m256i vc = gf256_broadcast_u8(c);
    size_t pos = 0;
    for (; pos + 64 <= bytes; pos += 64) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos + 32));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos), _mm256_gf2p8mul_epi8(v0, vc));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos + 32), _mm256_gf2p8mul_epi8(v1, vc));
    }
    for (; pos + 32 <= bytes; pos += 32) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos), _mm256_gf2p8mul_epi8(v0, vc));
    }
}

__attribute__((noinline)) void gf256_scale_store_nt_gfni(uint8_t* __restrict dst,
                                                         const uint8_t* __restrict src,
                                                         uint8_t c,
                                                         size_t bytes) noexcept {
    if ((reinterpret_cast<uintptr_t>(dst) & 31u) != 0) {
        gf256_scale_mem_gfni(dst, src, c, bytes);
        return;
    }
    if (c == 0) {
        const __m256i z = _mm256_setzero_si256();
        for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + pos), z);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + pos + 32), z);
        }
        return;
    }
    if (c == 1) {
        store_mem_nt_avx2(dst, src, bytes);
        return;
    }
    const __m256i vc = gf256_broadcast_u8(c);
    for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos + 32));
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + pos), _mm256_gf2p8mul_epi8(v0, vc));
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + pos + 32), _mm256_gf2p8mul_epi8(v1, vc));
    }
}

__attribute__((noinline)) void gf256_scale_xor_mem_gfni(uint8_t* __restrict dst,
                                                        const uint8_t* __restrict src,
                                                        uint8_t c,
                                                        size_t bytes) noexcept {
    if (c == 0) return;
    if (c == 1) {
        xor_mem_avx2(dst, src, bytes);
        return;
    }
    const __m256i vc = gf256_broadcast_u8(c);
    size_t pos = 0;
    for (; pos + 64 <= bytes; pos += 64) {
        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + pos));
        const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + pos + 32));
        const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
        const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos + 32));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos),
                            _mm256_xor_si256(a0, _mm256_gf2p8mul_epi8(b0, vc)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos + 32),
                            _mm256_xor_si256(a1, _mm256_gf2p8mul_epi8(b1, vc)));
    }
    for (; pos + 32 <= bytes; pos += 32) {
        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + pos));
        const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos),
                            _mm256_xor_si256(a0, _mm256_gf2p8mul_epi8(b0, vc)));
    }
}

// Fused GL_8(F_2) ingress: dst = c * T_fwd(src) (1 memory pass, 3 YMMs!).
__attribute__((noinline)) void gf256_gl8_load_scale_gfni(uint8_t* __restrict dst,
                                                         const uint8_t* __restrict src,
                                                         uint64_t mat,
                                                         uint8_t c,
                                                         size_t bytes) noexcept {
    if (c == 0) {
        std::memset(dst, 0, bytes);
        return;
    }
    const __m256i vmat = _mm256_set1_epi64x(static_cast<long long>(mat));
    if (c == 1) {
        for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
            const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
            const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos + 32));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos),
                                _mm256_gf2p8affine_epi64_epi8(v0, vmat, 0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos + 32),
                                _mm256_gf2p8affine_epi64_epi8(v1, vmat, 0));
        }
        return;
    }
    const __m256i vc = gf256_broadcast_u8(c);
    for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos + 32));
        const __m256i t0 = _mm256_gf2p8affine_epi64_epi8(v0, vmat, 0);
        const __m256i t1 = _mm256_gf2p8affine_epi64_epi8(v1, vmat, 0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos), _mm256_gf2p8mul_epi8(t0, vc));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos + 32), _mm256_gf2p8mul_epi8(t1, vc));
    }
}

// Fused GL_8(F_2) egress: dst = T_inv(c * src) with optional NT store (1 memory pass, 3 YMMs!).
__attribute__((noinline)) void gf256_scale_gl8_store_gfni(uint8_t* __restrict dst,
                                                          const uint8_t* __restrict src,
                                                          uint8_t c,
                                                          uint64_t mat_inv,
                                                          size_t bytes,
                                                          bool nt_store) noexcept {
    const bool do_nt = nt_store && ((reinterpret_cast<uintptr_t>(dst) & 31u) == 0);
    if (c == 0) {
        if (do_nt) {
            const __m256i z = _mm256_setzero_si256();
            for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
                _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + pos), z);
                _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + pos + 32), z);
            }
        } else {
            std::memset(dst, 0, bytes);
        }
        return;
    }
    const __m256i vmat = _mm256_set1_epi64x(static_cast<long long>(mat_inv));
    if (c == 1) {
        if (do_nt) {
            for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
                const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
                const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos + 32));
                _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + pos),
                                    _mm256_gf2p8affine_epi64_epi8(v0, vmat, 0));
                _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + pos + 32),
                                    _mm256_gf2p8affine_epi64_epi8(v1, vmat, 0));
            }
        } else {
            for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
                const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
                const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos + 32));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos),
                                    _mm256_gf2p8affine_epi64_epi8(v0, vmat, 0));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos + 32),
                                    _mm256_gf2p8affine_epi64_epi8(v1, vmat, 0));
            }
        }
        return;
    }
    const __m256i vc = gf256_broadcast_u8(c);
    if (do_nt) {
        for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
            const __m256i v0 = _mm256_gf2p8mul_epi8(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos)), vc);
            const __m256i v1 = _mm256_gf2p8mul_epi8(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos + 32)), vc);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + pos),
                                _mm256_gf2p8affine_epi64_epi8(v0, vmat, 0));
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + pos + 32),
                                _mm256_gf2p8affine_epi64_epi8(v1, vmat, 0));
        }
    } else {
        for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
            const __m256i v0 = _mm256_gf2p8mul_epi8(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos)), vc);
            const __m256i v1 = _mm256_gf2p8mul_epi8(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos + 32)), vc);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos),
                                _mm256_gf2p8affine_epi64_epi8(v0, vmat, 0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos + 32),
                                _mm256_gf2p8affine_epi64_epi8(v1, vmat, 0));
        }
    }
}

// Pure AVX2 RAID-5 XOR batch kernel (M == 1 exact RS fastpath, invariant under GL_8 conjugation!).
__attribute__((noinline)) void raid5_xor_batch_avx2(uint8_t* __restrict dst,
                                                    const uint8_t* const* srcs,
                                                    uint32_t count,
                                                    size_t off,
                                                    size_t len,
                                                    bool first_batch,
                                                    bool nt_store) noexcept {
    if (count == 0 || len == 0) return;
    const bool do_nt = nt_store && ((reinterpret_cast<uintptr_t>(dst + off) & 31u) == 0);
    for (size_t pos = 0; pos + 64 <= len; pos += 64) {
        const size_t idx = off + pos;
        __m256i a0 = first_batch
                         ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[0] + idx))
                         : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + idx));
        __m256i a1 = first_batch
                         ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[0] + idx + 32))
                         : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + idx + 32));
        for (uint32_t j = first_batch ? 1u : 0u; j < count; ++j) {
            a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[j] + idx)));
            a1 = _mm256_xor_si256(a1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[j] + idx + 32)));
        }
        if (do_nt) {
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + idx), a0);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + idx + 32), a1);
        } else {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + idx), a0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + idx + 32), a1);
        }
    }
}

// ============================================================================
// Pure-GF(2^8) LCH-AFFT Butterflies:
//   - Radix-2 (tw==0, tw==1, general; unroll 1/2/4 + prefetch; pruned variants)
//   - 2-stage fused Cantor Radix-4 (specialized tw02==0 vs general)
//   - Stage-Decoupled Depth-1 F_4 Radix-4 (hoisted twiddles, mu0==0 & general)
//   - 3-stage fused spill-free Radix-8 (specialized tw0==0 vs general)
// ============================================================================

__attribute__((noinline)) void gf256_r2_fwd_unit_avx2(uint8_t* __restrict px,
                                                      uint8_t* __restrict py,
                                                      size_t bytes) noexcept {
    // x' = x ^ y, y' = x' ^ y = x
    for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos));
        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos + 32));
        const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos));
        const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos + 32));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(px + pos), _mm256_xor_si256(x0, y0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(px + pos + 32), _mm256_xor_si256(x1, y1));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(py + pos), x0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(py + pos + 32), x1);
    }
}

__attribute__((noinline)) void gf256_r2_inv_unit_avx2(uint8_t* __restrict px,
                                                      uint8_t* __restrict py,
                                                      size_t bytes) noexcept {
    // y' = y ^ x, x' = x ^ y' = y
    for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos));
        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos + 32));
        const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos));
        const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos + 32));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(py + pos), _mm256_xor_si256(x0, y0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(py + pos + 32), _mm256_xor_si256(x1, y1));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(px + pos), y0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(px + pos + 32), y1);
    }
}

template <uint8_t Unroll, bool UsePrefetch>
__attribute__((noinline)) void gf256_r2_fwd_gen_t(uint8_t* __restrict px,
                                                  uint8_t* __restrict py,
                                                  uint8_t tw,
                                                  size_t bytes,
                                                  size_t pf_bytes) noexcept {
    const __m256i vw = gf256_broadcast_u8(tw);
    size_t pos = 0;
    if constexpr (Unroll == 4) {
        for (; pos + 128 <= bytes; pos += 128) {
            if constexpr (UsePrefetch) {
                _mm_prefetch(reinterpret_cast<const char*>(px + pos + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(py + pos + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(px + pos + 64 + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(py + pos + 64 + pf_bytes), _MM_HINT_T0);
            }
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos));
            const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos));
            const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos + 32));
            const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos + 32));
            const __m256i x2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos + 64));
            const __m256i y2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos + 64));
            const __m256i x3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos + 96));
            const __m256i y3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos + 96));
            const __m256i nx0 = _mm256_xor_si256(x0, _mm256_gf2p8mul_epi8(y0, vw));
            const __m256i nx1 = _mm256_xor_si256(x1, _mm256_gf2p8mul_epi8(y1, vw));
            const __m256i nx2 = _mm256_xor_si256(x2, _mm256_gf2p8mul_epi8(y2, vw));
            const __m256i nx3 = _mm256_xor_si256(x3, _mm256_gf2p8mul_epi8(y3, vw));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(px + pos), nx0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(py + pos), _mm256_xor_si256(y0, nx0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(px + pos + 32), nx1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(py + pos + 32), _mm256_xor_si256(y1, nx1));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(px + pos + 64), nx2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(py + pos + 64), _mm256_xor_si256(y2, nx2));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(px + pos + 96), nx3);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(py + pos + 96), _mm256_xor_si256(y3, nx3));
        }
    } else if constexpr (Unroll == 2) {
        for (; pos + 64 <= bytes; pos += 64) {
            if constexpr (UsePrefetch) {
                _mm_prefetch(reinterpret_cast<const char*>(px + pos + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(py + pos + pf_bytes), _MM_HINT_T0);
            }
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos));
            const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos));
            const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos + 32));
            const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos + 32));
            const __m256i nx0 = _mm256_xor_si256(x0, _mm256_gf2p8mul_epi8(y0, vw));
            const __m256i nx1 = _mm256_xor_si256(x1, _mm256_gf2p8mul_epi8(y1, vw));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(px + pos), nx0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(py + pos), _mm256_xor_si256(y0, nx0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(px + pos + 32), nx1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(py + pos + 32), _mm256_xor_si256(y1, nx1));
        }
    }
    for (; pos + 32 <= bytes; pos += 32) {
        if constexpr (UsePrefetch) {
            if ((pos & 63u) == 0) {
                _mm_prefetch(reinterpret_cast<const char*>(px + pos + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(py + pos + pf_bytes), _MM_HINT_T0);
            }
        }
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos));
        const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos));
        const __m256i nx0 = _mm256_xor_si256(x0, _mm256_gf2p8mul_epi8(y0, vw));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(px + pos), nx0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(py + pos), _mm256_xor_si256(y0, nx0));
    }
}

template <uint8_t Unroll, bool UsePrefetch>
__attribute__((noinline)) void gf256_r2_inv_gen_t(uint8_t* __restrict px,
                                                  uint8_t* __restrict py,
                                                  uint8_t tw,
                                                  size_t bytes,
                                                  size_t pf_bytes) noexcept {
    const __m256i vw = gf256_broadcast_u8(tw);
    size_t pos = 0;
    if constexpr (Unroll == 4) {
        for (; pos + 128 <= bytes; pos += 128) {
            if constexpr (UsePrefetch) {
                _mm_prefetch(reinterpret_cast<const char*>(px + pos + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(py + pos + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(px + pos + 64 + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(py + pos + 64 + pf_bytes), _MM_HINT_T0);
            }
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos));
            const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos));
            const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos + 32));
            const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos + 32));
            const __m256i x2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos + 64));
            const __m256i y2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos + 64));
            const __m256i x3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos + 96));
            const __m256i y3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos + 96));
            const __m256i ny0 = _mm256_xor_si256(y0, x0);
            const __m256i ny1 = _mm256_xor_si256(y1, x1);
            const __m256i ny2 = _mm256_xor_si256(y2, x2);
            const __m256i ny3 = _mm256_xor_si256(y3, x3);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(py + pos), ny0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(px + pos),
                                _mm256_xor_si256(x0, _mm256_gf2p8mul_epi8(ny0, vw)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(py + pos + 32), ny1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(px + pos + 32),
                                _mm256_xor_si256(x1, _mm256_gf2p8mul_epi8(ny1, vw)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(py + pos + 64), ny2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(px + pos + 64),
                                _mm256_xor_si256(x2, _mm256_gf2p8mul_epi8(ny2, vw)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(py + pos + 96), ny3);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(px + pos + 96),
                                _mm256_xor_si256(x3, _mm256_gf2p8mul_epi8(ny3, vw)));
        }
    } else if constexpr (Unroll == 2) {
        for (; pos + 64 <= bytes; pos += 64) {
            if constexpr (UsePrefetch) {
                _mm_prefetch(reinterpret_cast<const char*>(px + pos + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(py + pos + pf_bytes), _MM_HINT_T0);
            }
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos));
            const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos));
            const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos + 32));
            const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos + 32));
            const __m256i ny0 = _mm256_xor_si256(y0, x0);
            const __m256i ny1 = _mm256_xor_si256(y1, x1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(py + pos), ny0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(px + pos),
                                _mm256_xor_si256(x0, _mm256_gf2p8mul_epi8(ny0, vw)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(py + pos + 32), ny1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(px + pos + 32),
                                _mm256_xor_si256(x1, _mm256_gf2p8mul_epi8(ny1, vw)));
        }
    }
    for (; pos + 32 <= bytes; pos += 32) {
        if constexpr (UsePrefetch) {
            if ((pos & 63u) == 0) {
                _mm_prefetch(reinterpret_cast<const char*>(px + pos + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(py + pos + pf_bytes), _MM_HINT_T0);
            }
        }
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos));
        const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(py + pos));
        const __m256i ny0 = _mm256_xor_si256(y0, x0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(py + pos), ny0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(px + pos),
                            _mm256_xor_si256(x0, _mm256_gf2p8mul_epi8(ny0, vw)));
    }
}

inline void gf256_r2_fwd_gfni(uint8_t* px,
                              uint8_t* py,
                              uint8_t tw,
                              size_t bytes,
                              size_t pf_bytes,
                              uint8_t unroll) noexcept {
    if (tw == 0) {
        xor_mem_avx2(py, px, bytes);
        return;
    }
    if (tw == 1) {
        gf256_r2_fwd_unit_avx2(px, py, bytes);
        return;
    }
    if (pf_bytes > 0) {
        if (unroll >= 4) gf256_r2_fwd_gen_t<4, true>(px, py, tw, bytes, pf_bytes);
        else if (unroll >= 2) gf256_r2_fwd_gen_t<2, true>(px, py, tw, bytes, pf_bytes);
        else gf256_r2_fwd_gen_t<1, true>(px, py, tw, bytes, pf_bytes);
    } else {
        if (unroll >= 4) gf256_r2_fwd_gen_t<4, false>(px, py, tw, bytes, 0);
        else if (unroll >= 2) gf256_r2_fwd_gen_t<2, false>(px, py, tw, bytes, 0);
        else gf256_r2_fwd_gen_t<1, false>(px, py, tw, bytes, 0);
    }
}

inline void gf256_r2_inv_gfni(uint8_t* px,
                              uint8_t* py,
                              uint8_t tw,
                              size_t bytes,
                              size_t pf_bytes,
                              uint8_t unroll) noexcept {
    if (tw == 0) {
        xor_mem_avx2(py, px, bytes);
        return;
    }
    if (tw == 1) {
        gf256_r2_inv_unit_avx2(px, py, bytes);
        return;
    }
    if (pf_bytes > 0) {
        if (unroll >= 4) gf256_r2_inv_gen_t<4, true>(px, py, tw, bytes, pf_bytes);
        else if (unroll >= 2) gf256_r2_inv_gen_t<2, true>(px, py, tw, bytes, pf_bytes);
        else gf256_r2_inv_gen_t<1, true>(px, py, tw, bytes, pf_bytes);
    } else {
        if (unroll >= 4) gf256_r2_inv_gen_t<4, false>(px, py, tw, bytes, 0);
        else if (unroll >= 2) gf256_r2_inv_gen_t<2, false>(px, py, tw, bytes, 0);
        else gf256_r2_inv_gen_t<1, false>(px, py, tw, bytes, 0);
    }
}

// Pruned Radix-2 Forward (only writes low half x' = x ^ tw * y).
inline void gf256_r2_fwd_lo_only_gfni(uint8_t* px,
                                      const uint8_t* py,
                                      uint8_t tw,
                                      size_t bytes) noexcept {
    gf256_scale_xor_mem_gfni(px, py, tw, bytes);
}

// Pruned Radix-2 Inverse when high half y == 0 initially: y' = x, x' = (1 ^ tw) * x.
__attribute__((noinline)) void gf256_r2_inv_zero_hi_gfni(uint8_t* __restrict px,
                                                         uint8_t* __restrict py,
                                                         uint8_t tw,
                                                         size_t bytes) noexcept {
    if (tw == 0) {
        copy_mem_avx2(py, px, bytes);
        return;
    }
    if (tw == 1) {
        copy_mem_avx2(py, px, bytes);
        std::memset(px, 0, bytes);
        return;
    }
    const __m256i vscale = gf256_broadcast_u8(static_cast<uint8_t>(1u ^ tw));
    for (size_t pos = 0; pos + 64 <= bytes; pos += 64) {
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos));
        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px + pos + 32));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(py + pos), x0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(py + pos + 32), x1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(px + pos), _mm256_gf2p8mul_epi8(x0, vscale));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(px + pos + 32), _mm256_gf2p8mul_epi8(x1, vscale));
    }
}

// 2-Stage Fused Cantor Radix-4 (8 YMMs peak, 0 spills!).
template <bool ZHi>
__attribute__((noinline)) void gf256_r4_cantor_fwd_t(uint8_t* __restrict p0,
                                                     uint8_t* __restrict p1,
                                                     uint8_t* __restrict p2,
                                                     uint8_t* __restrict p3,
                                                     uint8_t tw02,
                                                     uint8_t tw01,
                                                     uint8_t tw23,
                                                     size_t bytes) noexcept {
    const __m256i v02 = gf256_broadcast_u8(tw02);
    const __m256i v01 = gf256_broadcast_u8(tw01);
    const __m256i v23 = gf256_broadcast_u8(tw23);
    for (size_t pos = 0; pos + 32 <= bytes; pos += 32) {
        __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + pos));
        __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + pos));
        __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + pos));
        __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + pos));

        if constexpr (!ZHi) {
            a0 = _mm256_xor_si256(a0, _mm256_gf2p8mul_epi8(a2, v02));
            a1 = _mm256_xor_si256(a1, _mm256_gf2p8mul_epi8(a3, v02));
        }
        a2 = _mm256_xor_si256(a2, a0);
        a3 = _mm256_xor_si256(a3, a1);

        a0 = _mm256_xor_si256(a0, _mm256_gf2p8mul_epi8(a1, v01));
        a1 = _mm256_xor_si256(a1, a0);
        a2 = _mm256_xor_si256(a2, _mm256_gf2p8mul_epi8(a3, v23));
        a3 = _mm256_xor_si256(a3, a2);

        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + pos), a0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + pos), a1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + pos), a2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p3 + pos), a3);
    }
}

template <bool ZHi>
__attribute__((noinline)) void gf256_r4_cantor_inv_t(uint8_t* __restrict p0,
                                                     uint8_t* __restrict p1,
                                                     uint8_t* __restrict p2,
                                                     uint8_t* __restrict p3,
                                                     uint8_t tw02,
                                                     uint8_t tw01,
                                                     uint8_t tw23,
                                                     size_t bytes) noexcept {
    const __m256i v02 = gf256_broadcast_u8(tw02);
    const __m256i v01 = gf256_broadcast_u8(tw01);
    const __m256i v23 = gf256_broadcast_u8(tw23);
    for (size_t pos = 0; pos + 32 <= bytes; pos += 32) {
        __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + pos));
        __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + pos));
        __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + pos));
        __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + pos));

        a1 = _mm256_xor_si256(a1, a0);
        a0 = _mm256_xor_si256(a0, _mm256_gf2p8mul_epi8(a1, v01));
        a3 = _mm256_xor_si256(a3, a2);
        a2 = _mm256_xor_si256(a2, _mm256_gf2p8mul_epi8(a3, v23));

        a2 = _mm256_xor_si256(a2, a0);
        a3 = _mm256_xor_si256(a3, a1);
        if constexpr (!ZHi) {
            a0 = _mm256_xor_si256(a0, _mm256_gf2p8mul_epi8(a2, v02));
            a1 = _mm256_xor_si256(a1, _mm256_gf2p8mul_epi8(a3, v02));
        }

        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + pos), a0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + pos), a1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + pos), a2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p3 + pos), a3);
    }
}

inline void gf256_r4_cantor_fwd_gfni(uint8_t* p0,
                                     uint8_t* p1,
                                     uint8_t* p2,
                                     uint8_t* p3,
                                     uint8_t tw02,
                                     uint8_t tw01,
                                     uint8_t tw23,
                                     size_t bytes) noexcept {
    if (tw02 == 0) gf256_r4_cantor_fwd_t<true>(p0, p1, p2, p3, 0, tw01, tw23, bytes);
    else gf256_r4_cantor_fwd_t<false>(p0, p1, p2, p3, tw02, tw01, tw23, bytes);
}

inline void gf256_r4_cantor_inv_gfni(uint8_t* p0,
                                     uint8_t* p1,
                                     uint8_t* p2,
                                     uint8_t* p3,
                                     uint8_t tw02,
                                     uint8_t tw01,
                                     uint8_t tw23,
                                     size_t bytes) noexcept {
    if (tw02 == 0) gf256_r4_cantor_inv_t<true>(p0, p1, p2, p3, 0, tw01, tw23, bytes);
    else gf256_r4_cantor_inv_t<false>(p0, p1, p2, p3, tw02, tw01, tw23, bytes);
}

// Stage-Decoupled Depth-1 F_4 Radix-4 (hoisted twiddles, 0 spills!).
struct GF256DecoupledF4Prepared {
    uint8_t mu0 = 0;
    uint8_t k2 = 0;
    uint8_t k3 = 0;
    uint8_t omega = 0;
};

inline GF256DecoupledF4Prepared prepare_gf256_decoupled_f4(uint8_t mu0, uint8_t omega) noexcept {
    if (mu0 == 0) return GF256DecoupledF4Prepared{0, 0, 0, omega};
    const uint8_t k2 = static_cast<uint8_t>(gf256_square(mu0) ^ mu0);
    const uint8_t k3 = gf256_mul(mu0, k2);
    return GF256DecoupledF4Prepared{mu0, k2, k3, omega};
}

__attribute__((noinline)) void gf256_r4_f4_zero_fwd_gfni(uint8_t* __restrict p0,
                                                         uint8_t* __restrict p1,
                                                         uint8_t* __restrict p2,
                                                         uint8_t* __restrict p3,
                                                         uint8_t omega,
                                                         size_t bytes) noexcept {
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
        const __m256i s = _mm256_xor_si256(a1, a3);
        const __m256i ws = _mm256_gf2p8mul_epi8(s, vom);
        const __m256i y2 = _mm256_xor_si256(_mm256_xor_si256(a0, a2), ws);
        _mm256_storeu_si256(q0, a0);
        _mm256_storeu_si256(q1, _mm256_xor_si256(a0, a1));
        _mm256_storeu_si256(q2, y2);
        _mm256_storeu_si256(q3, _mm256_xor_si256(y2, s));
    }
}

__attribute__((noinline)) void gf256_r4_f4_zero_inv_gfni(uint8_t* __restrict p0,
                                                         uint8_t* __restrict p1,
                                                         uint8_t* __restrict p2,
                                                         uint8_t* __restrict p3,
                                                         uint8_t omega,
                                                         size_t bytes) noexcept {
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
        const __m256i u1 = _mm256_xor_si256(y0, y1);
        const __m256i s = _mm256_xor_si256(y2, y3);
        const __m256i ws = _mm256_gf2p8mul_epi8(s, vom);
        const __m256i u2 = _mm256_xor_si256(_mm256_xor_si256(y0, y2), ws);
        _mm256_storeu_si256(q0, y0);
        _mm256_storeu_si256(q1, u1);
        _mm256_storeu_si256(q2, u2);
        _mm256_storeu_si256(q3, _mm256_xor_si256(u1, s));
    }
}

__attribute__((noinline)) void gf256_r4_f4_gen_fwd_gfni(uint8_t* __restrict p0,
                                                        uint8_t* __restrict p1,
                                                        uint8_t* __restrict p2,
                                                        uint8_t* __restrict p3,
                                                        GF256DecoupledF4Prepared prep,
                                                        size_t bytes) noexcept {
    const __m256i vmu = gf256_broadcast_u8(prep.mu0);
    const __m256i vk2 = gf256_broadcast_u8(prep.k2);
    const __m256i vk3 = gf256_broadcast_u8(prep.k3);
    const __m256i vom = gf256_broadcast_u8(prep.omega);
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

        const __m256i s = _mm256_xor_si256(u1, a3);
        const __m256i ws = _mm256_gf2p8mul_epi8(s, vom);
        const __m256i y2 = _mm256_xor_si256(_mm256_xor_si256(u0, u2), ws);

        _mm256_storeu_si256(q0, u0);
        _mm256_storeu_si256(q1, _mm256_xor_si256(u0, u1));
        _mm256_storeu_si256(q2, y2);
        _mm256_storeu_si256(q3, _mm256_xor_si256(y2, s));
    }
}

__attribute__((noinline)) void gf256_r4_f4_gen_inv_gfni(uint8_t* __restrict p0,
                                                        uint8_t* __restrict p1,
                                                        uint8_t* __restrict p2,
                                                        uint8_t* __restrict p3,
                                                        GF256DecoupledF4Prepared prep,
                                                        size_t bytes) noexcept {
    const __m256i vmu = gf256_broadcast_u8(prep.mu0);
    const __m256i vk2 = gf256_broadcast_u8(prep.k2);
    const __m256i vk3 = gf256_broadcast_u8(prep.k3);
    const __m256i vom = gf256_broadcast_u8(prep.omega);
    for (size_t pos = 0; pos + 32 <= bytes; pos += 32) {
        auto* q0 = reinterpret_cast<__m256i*>(p0 + pos);
        auto* q1 = reinterpret_cast<__m256i*>(p1 + pos);
        auto* q2 = reinterpret_cast<__m256i*>(p2 + pos);
        auto* q3 = reinterpret_cast<__m256i*>(p3 + pos);
        const __m256i y0 = _mm256_loadu_si256(q0);
        const __m256i y1 = _mm256_loadu_si256(q1);
        const __m256i y2 = _mm256_loadu_si256(q2);
        const __m256i y3 = _mm256_loadu_si256(q3);

        const __m256i u1 = _mm256_xor_si256(y0, y1);
        const __m256i s = _mm256_xor_si256(y2, y3);
        const __m256i ws = _mm256_gf2p8mul_epi8(s, vom);
        const __m256i u2 = _mm256_xor_si256(_mm256_xor_si256(y0, y2), ws);
        const __m256i u3 = _mm256_xor_si256(u1, s);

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

inline void gf256_r4_decoupled_f4_fwd_prepared(uint8_t* p0,
                                               uint8_t* p1,
                                               uint8_t* p2,
                                               uint8_t* p3,
                                               const GF256DecoupledF4Prepared& prep,
                                               size_t bytes) noexcept {
    if (prep.mu0 == 0) gf256_r4_f4_zero_fwd_gfni(p0, p1, p2, p3, prep.omega, bytes);
    else gf256_r4_f4_gen_fwd_gfni(p0, p1, p2, p3, prep, bytes);
}

inline void gf256_r4_decoupled_f4_inv_prepared(uint8_t* p0,
                                               uint8_t* p1,
                                               uint8_t* p2,
                                               uint8_t* p3,
                                               const GF256DecoupledF4Prepared& prep,
                                               size_t bytes) noexcept {
    if (prep.mu0 == 0) gf256_r4_f4_zero_inv_gfni(p0, p1, p2, p3, prep.omega, bytes);
    else gf256_r4_f4_gen_inv_gfni(p0, p1, p2, p3, prep, bytes);
}

// 3-stage Fused Spill-Free GF(2^8) Radix-8 (<= 12 YMMs live, 0 spills!).
// Takes contiguous `base` + `row_step` to prevent pointer-array stack spills in callers.
// tw7 layout: {m_hi, m_mid0, m_mid1, m_lo0, m_lo1, m_lo2, m_lo3}.
template <bool ZHi>
__attribute__((noinline)) void gf256_r8_fwd_t(uint8_t* __restrict base,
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

        // Stage +0 (stride 1): m_lo0..m_lo3 = tw[3..6] (2 broadcasts at a time -> <= 12 YMMs)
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
__attribute__((noinline)) void gf256_r8_inv_t(uint8_t* __restrict base,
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

inline void gf256_r8_fwd_gfni(uint8_t* base,
                              size_t row_step,
                              const uint8_t* tw7,
                              size_t bytes) noexcept {
    if (tw7[0] == 0) gf256_r8_fwd_t<true>(base, row_step, tw7, bytes);
    else gf256_r8_fwd_t<false>(base, row_step, tw7, bytes);
}

inline void gf256_r8_inv_gfni(uint8_t* base,
                              size_t row_step,
                              const uint8_t* tw7,
                              size_t bytes) noexcept {
    if (tw7[0] == 0) gf256_r8_inv_t<true>(base, row_step, tw7, bytes);
    else gf256_r8_inv_t<false>(base, row_step, tw7, bytes);
}

// ============================================================================
// General-Basis & Cantor Formal Derivative in Novel Basis X_i(x):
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
                    acc = _mm256_xor_si256(
                        acc, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src)));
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
                                                             const uint8_t* deriv_scale) noexcept {
    uint8_t* dst = slab + static_cast<size_t>(r) * stride + col_begin;
    const size_t len = col_end - col_begin;
    std::memset(dst, 0, len);
    const uint32_t log_n = log2_pow2_u32(n);
    for (uint32_t j = 0; j < log_n; ++j) {
        const uint32_t bit = uint32_t{1} << j;
        if ((r & bit) == 0) {
            const uint8_t* src = slab + static_cast<size_t>(r | bit) * stride + col_begin;
            gf256_scale_xor_mem_gfni(dst, src, deriv_scale[j], len);
        }
    }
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
    const uint32_t t_hi = next_pow2_u32(R);
    const uint32_t p_lo = next_pow2_u32(K);
    const bool high_fits = (t_hi + K) <= kOrder8;
    const bool low_fits = (p_lo + R) <= kOrder8;
    if (R <= K) {
        if (high_fits) return Regime1Profile::HighRate;
        if (low_fits) return Regime1Profile::LowRate;
        return Regime1Profile::MidRateFull;
    } else {
        if (low_fits) return Regime1Profile::LowRate;
        if (high_fits) return Regime1Profile::HighRate;
        return Regime1Profile::MidRateFull;
    }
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
    Regime1Profile profile = Regime1Profile::HighRate;

    uint32_t chunk_bytes = 4096;
    uint32_t num_threads_hint = 1;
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
    std::array<int64_t, 256> fwht_log_g{};

    // Precomputed MidRateFull systematic encode multipliers (zero FWHT at encode time!).
    std::array<uint8_t, 256> mid_enc_surv_lam{};
    std::array<uint8_t, 256> mid_enc_inv_ld{};

    __attribute__((noinline, optimize("no-tree-vectorize"))) uint8_t eval_s(
        uint32_t j, uint8_t x) const noexcept {
        uint8_t y = x;
        for (uint32_t r = 0; r < j; ++r) {
            y = static_cast<uint8_t>(gf256_square(y) ^ gf256_mul(b[r], y));
        }
        return y;
    }

    __attribute__((noinline, optimize("no-tree-vectorize"))) uint8_t eval_s_bar(
        uint32_t j, uint8_t x) const noexcept {
        return gf256_mul(eval_s(j, x), b_inv[j]);
    }

    __attribute__((noinline, optimize("no-tree-vectorize"))) uint8_t normalizer_p(
        uint32_t idx) const noexcept {
        uint8_t res = 1;
        for (uint32_t j = 0; j < 8 && idx != 0; ++j, idx >>= 1) {
            if (idx & 1u) res = gf256_mul(res, b[j]);
        }
        return res;
    }

    // Active-parent O(n_par log n_par) FWHT locator over stack buffer (ZERO heap allocations!).
    __attribute__((noinline, optimize("no-tree-vectorize"))) void eval_locator_logs(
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

    __attribute__((noinline, optimize("no-tree-vectorize"))) void init(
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

        // Select 3-profile layout (HighRate -> LowRate -> MidRateFull).
        if (M == 0) {
            profile = Regime1Profile::HighRate;
            block = 1;
            n_par = next_pow2_u32(std::max<uint32_t>(1u, N));
        } else {
            profile = (force_profile == Regime1Profile::Auto) ? choose_profile_auto(K, M)
                                                              : force_profile;
            if (profile == Regime1Profile::HighRate) {
                block = next_pow2_u32(M);
                if (block + K > kOrder8) {
                    throw std::invalid_argument("Regime1GF256LCH: HighRate exceeds 256");
                }
                n_par = next_pow2_u32(block + K);
            } else if (profile == Regime1Profile::LowRate) {
                block = next_pow2_u32(K);
                if (block + M > kOrder8) {
                    throw std::invalid_argument("Regime1GF256LCH: LowRate exceeds 256");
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
        fwht_log_g.fill(0);
        for (uint32_t j = 1; j < n_par; ++j) {
            fwht_log_g[j] = static_cast<int64_t>(kGF256Tables.log_table[subspace_pt[j]]);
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

    inline void store_shard_slice(uint8_t* dst_shard,
                                  const uint8_t* src,
                                  size_t off,
                                  size_t len) const noexcept {
        if (has_gl8_conj) {
            gf256_scale_gl8_store_gfni(dst_shard + off, src, 1u, gl8_inv, len, use_nt_stores);
        } else if (use_nt_stores) {
            store_mem_nt_avx2(dst_shard + off, src, len);
        } else {
            copy_mem_avx2(dst_shard + off, src, len);
        }
    }

    inline void scale_and_store_shard_slice(uint8_t* dst_shard,
                                            const uint8_t* src,
                                            size_t off,
                                            size_t len,
                                            uint8_t scale) const noexcept {
        if (has_gl8_conj) {
            gf256_scale_gl8_store_gfni(dst_shard + off, src, scale, gl8_inv, len, use_nt_stores);
        } else if (use_nt_stores) {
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
        const uint32_t size = uint32_t{1} << q;
        if (step == 3u) {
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
        const uint32_t size = uint32_t{1} << q;
        if (step == 3u) {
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

    // ========================================================================
    // Zero-Allocation Decode Metadata Prefix & Adaptive 4-Strategy Dispatcher
    // ========================================================================

    struct ErasedItem {
        uint16_t index;
        uint8_t scale;
        uint8_t pad;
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
        uint8_t factor;
        uint8_t pad[3];
    };

    size_t metadata_scratch_bytes() const noexcept {
        if (M == 0 || (profile == Regime1Profile::HighRate && M == 1u)) return 0;
        const size_t b_mask = align64(static_cast<size_t>(n_par) * sizeof(uint8_t));
        const size_t b_logs = align64(static_cast<size_t>(n_par) * sizeof(uint8_t));
        if (profile == Regime1Profile::HighRate) {
            const uint32_t T = block;
            const uint32_t num_blocks = n_par / T;
            return b_mask + b_logs +
                   align64(static_cast<size_t>(T) * sizeof(uint8_t)) +
                   align64(static_cast<size_t>(num_blocks) * sizeof(HighBlockMeta)) +
                   align64(static_cast<size_t>(M) * sizeof(ErasedItem));
        }
        if (profile == Regime1Profile::LowRate) {
            const uint32_t P = block;
            const uint32_t num_blocks = n_par / P;
            return b_mask + b_logs +
                   align64(static_cast<size_t>(n_par) * sizeof(uint8_t)) +
                   align64(static_cast<size_t>(K) * sizeof(ErasedItem)) +
                   align64(static_cast<size_t>(num_blocks) * sizeof(LowParBlockMeta));
        }
        // MidRateFull
        return b_mask + b_logs +
               align64(static_cast<size_t>(N) * sizeof(uint8_t)) +
               align64(static_cast<size_t>(M) * sizeof(ErasedItem));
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
        if (profile == Regime1Profile::HighRate && M == 1u) return 0;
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

    size_t fit_tile_to_budget(size_t shard_bytes,
                              size_t desired_tile,
                              size_t max_slabs,
                              size_t avail) const noexcept {
        const size_t rows = slab_rows();
        const size_t max_total_tile_bytes = avail / rows;  // >= 64
        const size_t cap = std::min(shard_bytes, desired_tile);
        const size_t nt_cap = (shard_bytes + cap - 1u) / cap;
        if (std::min(nt_cap, max_slabs) * cap <= max_total_tile_bytes) {
            return cap;
        }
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
    // Core Encode Implementations (M==1 RAID-5, HighRate, LowRate, MidRateFull)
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

    CodecStatus encode_internal(const uint8_t* const* data_shards,
                                uint8_t* const* parity_shards,
                                const uint8_t* parity_write_mask,
                                size_t shard_bytes,
                                CodecWorkspace& workspace,
                                PinnedThreadPool* pool) const {
        if (M == 0 || shard_bytes == 0) return CodecStatus::Ok;

        if (profile == Regime1Profile::HighRate && M == 1u) {
            if (parity_write_mask && parity_write_mask[0] == 0) return CodecStatus::Ok;
            return encode_raid5_fastpath(data_shards, parity_shards[0], shard_bytes, pool);
        }

        if (profile == Regime1Profile::HighRate) {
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
                    if (ts > 1u) barrier_sync_r1(bar);
                });
        }

        if (profile == Regime1Profile::LowRate) {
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
                    if (ts > 1u) barrier_sync_r1(bar);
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
                            if (ts > 1u) barrier_sync_r1(bar);
                            fft_slab(ev, P, shift, len, blk_out, lt, ts, bar);
                            for (uint32_t i = lt; i < blk_out; i += ts) {
                                if (!parity_write_mask || parity_write_mask[p_done + i] != 0) {
                                    store_shard_slice(parity_shards[p_done + i],
                                                      ev + static_cast<size_t>(i) * len, off, len);
                                }
                            }
                            if (ts > 1u) barrier_sync_r1(bar);
                        }
                        p_done += take;
                        shift += P;
                    }
                });
        }

        // MidRateFull systematic encode using precomputed mid_enc_surv_lam / mid_enc_inv_ld!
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
                for (uint32_t i = lt; i < n_par; i += ts) {
                    if (i < K) {
                        load_and_scale_shard_slice(slab + static_cast<size_t>(i) * len,
                                                   data_shards[i], off, len, mid_enc_surv_lam[i]);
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
                                                    len, mid_enc_inv_ld[r]);
                    }
                }
                if (ts > 1u) barrier_sync_r1(bar);
            });
    }

    // ========================================================================
    // Core Decode Implementations (Zero-Allocation, All 3 Profiles + RAID-5)
    // ========================================================================

    __attribute__((noinline, optimize("no-tree-vectorize"))) void decode_raid5_range(
        uint8_t* const* shards,
        uint32_t erased_idx,
        size_t off,
        size_t len) const noexcept {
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
                                     !more && use_nt_stores);
                first = false;
            }
        }
        if (use_nt_stores) _mm_sfence();
    }

    __attribute__((noinline)) CodecStatus decode_internal(uint8_t* const* shards,
                                const uint8_t* erased_mask,
                                size_t shard_bytes,
                                CodecWorkspace& workspace,
                                PinnedThreadPool* pool,
                                DecodeMode mode) const {
        uint32_t erased_data_cnt = 0;
        uint32_t erased_par_cnt = 0;
        for (uint32_t i = 0; i < K; ++i) {
            if (erased_mask[i] != 0) ++erased_data_cnt;
        }
        for (uint32_t r = 0; r < M; ++r) {
            if (erased_mask[K + r] != 0) ++erased_par_cnt;
        }
        const uint32_t total_erased = erased_data_cnt + erased_par_cnt;
        if (total_erased > M) return CodecStatus::TooManyErasures;
        if (total_erased == 0 || shard_bytes == 0) return CodecStatus::Ok;
        if (mode == DecodeMode::RecoverDataOnly && erased_data_cnt == 0) return CodecStatus::Ok;

        // Erasures purely in parity: directly re-encode erased parities (zero FWHT!).
        if (erased_data_cnt == 0) {
            return encode_internal(shards, shards + K, erased_mask + K, shard_bytes, workspace, pool);
        }

        // M == 1 RAID-5 fastpath decode (stack-batched 32 pointers -> ZERO heap allocations!).
        if (profile == Regime1Profile::HighRate && M == 1u) {
            uint32_t erased_idx = 0;
            for (uint32_t i = 0; i < N; ++i) {
                if (erased_mask[i] != 0) {
                    erased_idx = i;
                    break;
                }
            }
            const size_t num_stripes = shard_bytes / 64u;
            if (!pool || pool->num_threads() <= 1u || num_stripes <= 1u ||
                strategy == ParallelStrategy::SingleThread) {
                decode_raid5_range(shards, erased_idx, 0, shard_bytes);
            } else {
                pool->dispatch_shard_chunk_parallel(
                    num_stripes, [&](const ThreadContext&, size_t sb, size_t se) {
                        if (sb < se) {
                            decode_raid5_range(shards, erased_idx, sb * 64u, (se - sb) * 64u);
                        }
                    });
            }
            return CodecStatus::Ok;
        }

        if (profile == Regime1Profile::HighRate) {
            return decode_high_alg5(shards, erased_mask, erased_par_cnt, shard_bytes, workspace,
                                    pool, mode);
        }
        if (profile == Regime1Profile::LowRate) {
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

        uint8_t* cur = workspace.data();
        uint8_t* virt_erased = cur;
        cur += align64(static_cast<size_t>(n_par) * sizeof(uint8_t));
        uint8_t* loc_logs = cur;
        cur += align64(static_cast<size_t>(n_par) * sizeof(uint8_t));
        uint8_t* blk0_lam = cur;
        cur += align64(static_cast<size_t>(T) * sizeof(uint8_t));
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
                blk0_lam[i] = kGF256Tables.exp_table[loc_logs[i]];
                blk0_active_lim = i + 1u;
            } else {
                blk0_lam[i] = 0;
            }
        }

        const uint8_t c_n = c[n_dim];
        const uint8_t p_nt = normalizer_p(n_par - T);
        uint32_t total_erased_items = 0;

        blocks[0] = HighBlockMeta{0u, 0u, 0u, 0u, 0u};
        for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
            auto& bm = blocks[blk];
            bm = HighBlockMeta{blk * T, 0u, 0u, total_erased_items, 0u};
            if (bm.off >= T + K) continue;
            const uint32_t take = std::min(T, (T + K) - bm.off);
            for (uint32_t i = 0; i < take; ++i) {
                const uint32_t coord = bm.off + i;
                if (virt_erased[coord] == 0) bm.surv_in_lim = i + 1u;
                if (erased_mask[coord - T] != 0) bm.erased_out_lim = i + 1u;
            }
            if (bm.erased_out_lim > 0) {
                const uint8_t s_t_shift = eval_s(block_dim, subspace_pt[bm.off]);
                const uint8_t blk_factor = gf256_div(c_n, gf256_mul(p_nt, s_t_shift));
                for (uint32_t i = 0; i < take; ++i) {
                    const uint32_t coord = bm.off + i;
                    if (erased_mask[coord - T] != 0) {
                        const uint8_t inv_ld = kGF256Tables.exp_table[kModulus8 - loc_logs[coord]];
                        const uint8_t reveal = gf256_mul(blk_factor, inv_ld);
                        erased_items[total_erased_items++] =
                            ErasedItem{static_cast<uint16_t>(i), reveal, 0u};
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

                // Step 1: h_later = XOR_{blk>=1} IFFT_blk(ftilde_blk).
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
                if (!acc_init) {
                    for (uint32_t i = lt; i < T; i += ts) {
                        std::memset(h_later + static_cast<size_t>(i) * len, 0, len);
                    }
                    if (ts > 1u) barrier_sync_r1(bar);
                }

                // Step 2: h_on_vt = FFT_0(h_later) ^ ftilde_0; z_eval0 = h_on_vt * Lambda_0.
                fft_slab(h_later, T, 0u, len, blk0_active_lim, lt, ts, bar);
                for (uint32_t i = lt; i < T; i += ts) {
                    uint8_t* row = h_later + static_cast<size_t>(i) * len;
                    if (i < blk0_active_lim && virt_erased[i] == 0) {
                        uint8_t* p_tmp = tmp + static_cast<size_t>(i) * len;
                        load_shard_slice(p_tmp, shards[K + i], off, len);
                        xor_mem_avx2(row, p_tmp, len);
                        gf256_scale_mem_gfni(row, row, blk0_lam[i], len);
                    } else {
                        std::memset(row, 0, len);
                    }
                }
                if (ts > 1u) barrier_sync_r1(bar);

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
                    if (ts > 1u) barrier_sync_r1(bar);
                    fft_slab(tmp, T, bm.off, len, bm.erased_out_lim, lt, ts, bar);
                    for (uint32_t idx = lt; idx < bm.item_count; idx += ts) {
                        const auto& item = erased_items[bm.item_begin + idx];
                        const uint32_t data_j = (bm.off - T) + item.index;
                        scale_and_store_shard_slice(
                            shards[data_j], tmp + static_cast<size_t>(item.index) * len,
                            off, len, item.scale);
                    }
                    if (ts > 1u) barrier_sync_r1(bar);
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

        uint8_t* cur = workspace.data();
        uint8_t* erased_parent = cur;
        cur += align64(static_cast<size_t>(n_par) * sizeof(uint8_t));
        uint8_t* loc_logs = cur;
        cur += align64(static_cast<size_t>(n_par) * sizeof(uint8_t));
        uint8_t* surv_lam = cur;
        cur += align64(static_cast<size_t>(n_par) * sizeof(uint8_t));
        ErasedItem* erased_data_items = reinterpret_cast<ErasedItem*>(cur);
        cur += align64(static_cast<size_t>(K) * sizeof(ErasedItem));
        LowParBlockMeta* pblks = reinterpret_cast<LowParBlockMeta*>(cur);

        std::memset(erased_parent, 0, n_par);
        // Data [0..K-1], shortened known-zero [K..P-1] (MUST stay 0 in erased_parent so
        // deg(P*Lambda) < n_par!), parity [P..P+M-1], punctured [P+M..n_par-1].
        for (uint32_t j = 0; j < K; ++j) {
            if (erased_mask[j] != 0) erased_parent[j] = 1;
        }
        for (uint32_t r = 0; r < M; ++r) {
            if (erased_mask[K + r] != 0) erased_parent[P + r] = 1;
        }
        for (uint32_t i = P + M; i < n_par; ++i) erased_parent[i] = 1;

        eval_locator_logs(erased_parent, loc_logs);

        uint32_t blk0_in_lim = 0;
        uint32_t blk0_out_lim = 0;
        uint32_t n_erased_data = 0;
        for (uint32_t j = 0; j < K; ++j) {
            if (erased_parent[j] == 0) {
                surv_lam[j] = kGF256Tables.exp_table[loc_logs[j]];
                blk0_in_lim = j + 1u;
            } else {
                blk0_out_lim = j + 1u;
                const uint8_t inv_ld = kGF256Tables.exp_table[kModulus8 - loc_logs[j]];
                erased_data_items[n_erased_data++] =
                    ErasedItem{static_cast<uint16_t>(j), inv_ld, 0u};
            }
        }

        const uint8_t c_k = c[block_dim];
        pblks[0] = LowParBlockMeta{0u, 0u, 0u, {0, 0, 0}};
        for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
            auto& pb = pblks[blk];
            pb = LowParBlockMeta{blk * P, 0u, 0u, {0, 0, 0}};
            if (pb.off >= P + M) continue;
            const uint32_t take = std::min(P, (P + M) - pb.off);
            for (uint32_t i = 0; i < take; ++i) {
                const uint32_t coord = pb.off + i;
                if (erased_parent[coord] == 0) {
                    surv_lam[coord] = kGF256Tables.exp_table[loc_logs[coord]];
                    pb.in_lim = i + 1u;
                }
            }
            if (pb.in_lim > 0) {
                const uint8_t s_shift = eval_s(block_dim, subspace_pt[pb.off]);
                pb.factor = gf256_div(c_k, s_shift);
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
                                                       shards[i], off, len, surv_lam[i]);
                        } else {
                            std::memset(g + static_cast<size_t>(i) * len, 0, len);
                        }
                    }
                    if (ts > 1u) barrier_sync_r1(bar);
                    ifft_slab(g, P, 0u, len, blk0_in_lim, lt, ts, bar);
                    formal_deriv_parallel_r1(g, P, len, all_unit_deriv, deriv_scale.data(),
                                             lt, ts, bar);
                } else {
                    for (uint32_t i = lt; i < P; i += ts) {
                        std::memset(g + static_cast<size_t>(i) * len, 0, len);
                    }
                    if (ts > 1u) barrier_sync_r1(bar);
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
                                                       surv_lam[coord]);
                        } else {
                            std::memset(tmp + static_cast<size_t>(i) * len, 0, len);
                        }
                    }
                    if (ts > 1u) barrier_sync_r1(bar);
                    ifft_slab(tmp, P, pb.off, len, pb.in_lim, lt, ts, bar);
                    for (uint32_t i = lt; i < P; i += ts) {
                        gf256_scale_xor_mem_gfni(g + static_cast<size_t>(i) * len,
                                                 tmp + static_cast<size_t>(i) * len,
                                                 pb.factor, len);
                    }
                    if (ts > 1u) barrier_sync_r1(bar);
                }

                // Step 3: Output-pruned FFT_0(g) -> recover erased data!
                fft_slab(g, P, 0u, len, blk0_out_lim, lt, ts, bar);
                for (uint32_t idx = lt; idx < n_erased_data; idx += ts) {
                    const uint32_t j = erased_data_items[idx].index;
                    scale_and_store_shard_slice(shards[j], g + static_cast<size_t>(j) * len,
                                                off, len, erased_data_items[idx].scale);
                }
                if (ts > 1u) barrier_sync_r1(bar);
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
                recover_items[n_rec++] = ErasedItem{static_cast<uint16_t>(i), inv_ld, 0u};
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
                                                len, recover_items[idx].scale);
                }
                if (ts > 1u) barrier_sync_r1(bar);
            });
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
    }
    for (uint32_t r = 0; r < cfg_.M; ++r) {
        if (!parity_shards[r]) return CodecStatus::InvalidArguments;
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
    for (uint32_t i = 0; i < cfg_.N; ++i) {
        const bool need =
            (erased_mask[i] == 0) || (mode == DecodeMode::RecoverAllErased) || (i < cfg_.K);
        if (need && !shards[i]) return CodecStatus::InvalidArguments;
    }
    return impl_->decode_internal(shards, erased_mask, shard_bytes, workspace, pool, mode);
}

std::vector<uint8_t> Regime1GF256LCH::systematic_eval_points() const {
    std::vector<uint8_t> pts;
    pts.reserve(cfg_.N);
    if (cfg_.M == 0 || impl_->profile == Regime1Profile::MidRateFull) {
        for (uint32_t i = 0; i < cfg_.N; ++i) pts.push_back(impl_->omega_pt[i]);
    } else if (impl_->profile == Regime1Profile::HighRate) {
        for (uint32_t j = 0; j < cfg_.K; ++j) pts.push_back(impl_->omega_pt[impl_->block + j]);
        for (uint32_t r = 0; r < cfg_.M; ++r) pts.push_back(impl_->omega_pt[r]);
    } else {
        for (uint32_t j = 0; j < cfg_.K; ++j) pts.push_back(impl_->omega_pt[j]);
        for (uint32_t r = 0; r < cfg_.M; ++r) pts.push_back(impl_->omega_pt[impl_->block + r]);
    }
    return pts;
}

Regime1Profile Regime1GF256LCH::profile() const noexcept { return impl_->profile; }

bool Regime1GF256LCH::is_unshortened() const noexcept {
    if (cfg_.M == 0 || impl_->profile == Regime1Profile::MidRateFull) return true;
    if (impl_->profile == Regime1Profile::HighRate) return (impl_->block + cfg_.K) == impl_->n_par;
    return cfg_.K == impl_->block;
}

uint32_t Regime1GF256LCH::parent_size() const noexcept { return impl_->n_par; }
uint32_t Regime1GF256LCH::block_size() const noexcept { return impl_->block; }
uint32_t Regime1GF256LCH::f4_pair_mask() const noexcept { return impl_->f4_mask; }
bool Regime1GF256LCH::use_nt_stores() const noexcept { return impl_->use_nt_stores; }

std::unique_ptr<IErasureCodec> make_regime1_codec(const ScheduleConfig& config) {
    return std::make_unique<Regime1GF256LCH>(config);
}

}  // namespace fafft
