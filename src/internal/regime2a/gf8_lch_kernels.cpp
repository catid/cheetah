// Strictly pure-POD AVX2 + VEX GFNI leaf kernels for Regime 2A (FAFFT Variants 3A/3B/4B).
// ZERO STL containers/templates -> ZERO COMDAT symbol poisoning across baseline TUs!

#if defined(__x86_64__) || defined(_M_X64)

#include "r2a_kernel_table.hpp"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

#include "fafft/gf256.hpp"
#include "fafft/gf65536_tower.hpp"

namespace fafft::r2a {

namespace {

inline uint32_t min_u32(uint32_t a, uint32_t b) noexcept { return (a < b) ? a : b; }
inline uint32_t ctz_u32(uint32_t x) noexcept {
    uint32_t k = 0;
    if (x == 0u) return 32u;
    while ((x & 1u) == 0u) { x >>= 1u; ++k; }
    return k;
}
constexpr uint16_t gf32_lo(uint32_t x) noexcept { return static_cast<uint16_t>(x & 0xFFFFu); }
constexpr uint16_t gf32_hi(uint32_t x) noexcept { return static_cast<uint16_t>(x >> 16); }

void sfence_avx2_gfni() noexcept {
    _mm_sfence();
}

void gf8_xor_avx2(uint8_t* __restrict dst, const uint8_t* __restrict src, size_t nbytes) noexcept;
void gf8_xor_scale_acc_avx2(uint8_t* __restrict dst, const uint8_t* __restrict src,
                            size_t nbytes, uint8_t c) noexcept;

// Spill-Free Pure-GF(2^8) AVX2+GFNI Butterfly Primitives
// Every hot loop uses CHEETAH_NOINLINE + strict <= 16 YMM registers!
// ============================================================================

namespace {

template <bool NtStore>
CHEETAH_FORCE_INLINE void store_256(uint8_t* ptr, __m256i v) noexcept {
    if constexpr (NtStore) {
        if ((reinterpret_cast<uintptr_t>(ptr) & 31u) == 0u) {
            _mm256_stream_si256(reinterpret_cast<__m256i*>(ptr), v);
            return;
        }
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr), v);
}

template <bool NtStore>
CHEETAH_NOINLINE void gf8_r2_fwd_w0(uint8_t* __restrict lo, uint8_t* __restrict hi,
                                     size_t nbytes, size_t pf_bytes) noexcept {
    size_t off = 0;
    for (; off + 128u <= nbytes; off += 128u) {
        if (pf_bytes != 0u && off + pf_bytes < nbytes) {
            _mm_prefetch(reinterpret_cast<const char*>(lo + off + pf_bytes), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(hi + off + pf_bytes), _MM_HINT_T0);
        }
        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + off));
        const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + off + 32));
        const __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + off + 64));
        const __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + off + 96));
        const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + off));
        const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + off + 32));
        const __m256i b2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + off + 64));
        const __m256i b3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + off + 96));
        store_256<NtStore>(hi + off, _mm256_xor_si256(a0, b0));
        store_256<NtStore>(hi + off + 32, _mm256_xor_si256(a1, b1));
        store_256<NtStore>(hi + off + 64, _mm256_xor_si256(a2, b2));
        store_256<NtStore>(hi + off + 96, _mm256_xor_si256(a3, b3));
    }
    for (; off + 32u <= nbytes; off += 32u) {
        const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + off));
        const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + off));
        store_256<NtStore>(hi + off, _mm256_xor_si256(a, b));
    }
}

template <bool NtStore>
CHEETAH_NOINLINE void gf8_r2_fwd_w1(uint8_t* __restrict lo, uint8_t* __restrict hi,
                                     size_t nbytes, size_t pf_bytes) noexcept {
    size_t off = 0;
    for (; off + 128u <= nbytes; off += 128u) {
        if (pf_bytes != 0u && off + pf_bytes < nbytes) {
            _mm_prefetch(reinterpret_cast<const char*>(lo + off + pf_bytes), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(hi + off + pf_bytes), _MM_HINT_T0);
        }
        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + off));
        const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + off + 32));
        const __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + off + 64));
        const __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + off + 96));
        const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + off));
        const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + off + 32));
        const __m256i b2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + off + 64));
        const __m256i b3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + off + 96));
        store_256<NtStore>(lo + off, _mm256_xor_si256(a0, b0));
        store_256<NtStore>(lo + off + 32, _mm256_xor_si256(a1, b1));
        store_256<NtStore>(lo + off + 64, _mm256_xor_si256(a2, b2));
        store_256<NtStore>(lo + off + 96, _mm256_xor_si256(a3, b3));
        store_256<NtStore>(hi + off, a0);
        store_256<NtStore>(hi + off + 32, a1);
        store_256<NtStore>(hi + off + 64, a2);
        store_256<NtStore>(hi + off + 96, a3);
    }
    for (; off + 32u <= nbytes; off += 32u) {
        const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + off));
        const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + off));
        store_256<NtStore>(lo + off, _mm256_xor_si256(a, b));
        store_256<NtStore>(hi + off, a);
    }
}

template <bool NtStore>
CHEETAH_NOINLINE void gf8_r2_inv_w1(uint8_t* __restrict lo, uint8_t* __restrict hi,
                                     size_t nbytes, size_t pf_bytes) noexcept {
    size_t off = 0;
    for (; off + 128u <= nbytes; off += 128u) {
        if (pf_bytes != 0u && off + pf_bytes < nbytes) {
            _mm_prefetch(reinterpret_cast<const char*>(lo + off + pf_bytes), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(hi + off + pf_bytes), _MM_HINT_T0);
        }
        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + off));
        const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + off + 32));
        const __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + off + 64));
        const __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + off + 96));
        const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + off));
        const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + off + 32));
        const __m256i b2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + off + 64));
        const __m256i b3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + off + 96));
        store_256<NtStore>(lo + off, b0);
        store_256<NtStore>(lo + off + 32, b1);
        store_256<NtStore>(lo + off + 64, b2);
        store_256<NtStore>(lo + off + 96, b3);
        store_256<NtStore>(hi + off, _mm256_xor_si256(a0, b0));
        store_256<NtStore>(hi + off + 32, _mm256_xor_si256(a1, b1));
        store_256<NtStore>(hi + off + 64, _mm256_xor_si256(a2, b2));
        store_256<NtStore>(hi + off + 96, _mm256_xor_si256(a3, b3));
    }
    for (; off + 32u <= nbytes; off += 32u) {
        const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + off));
        const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + off));
        store_256<NtStore>(lo + off, b);
        store_256<NtStore>(hi + off, _mm256_xor_si256(a, b));
    }
}

template <int Unroll, bool NtStore>
CHEETAH_NOINLINE void gf8_r2_fwd_gen(uint8_t* __restrict lo, uint8_t* __restrict hi,
                                      size_t nbytes, uint8_t tw, size_t pf_bytes) noexcept {
    const __m256i vw = gf256_broadcast_u8(tw);
    size_t off = 0;
    if constexpr (Unroll >= 4) {
        // 4x unrolled: 4 a + 4 b + 4 p + 1 vw = 13 YMM (3 spare, 0 spills!)
        for (; off + 128u <= nbytes; off += 128u) {
            if (pf_bytes != 0u && off + pf_bytes < nbytes) {
                _mm_prefetch(reinterpret_cast<const char*>(lo + off + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(hi + off + pf_bytes), _MM_HINT_T0);
            }
            const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + off));
            const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + off + 32));
            const __m256i b2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + off + 64));
            const __m256i b3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + off + 96));
            const __m256i p0 = _mm256_gf2p8mul_epi8(b0, vw);
            const __m256i p1 = _mm256_gf2p8mul_epi8(b1, vw);
            const __m256i p2 = _mm256_gf2p8mul_epi8(b2, vw);
            const __m256i p3 = _mm256_gf2p8mul_epi8(b3, vw);
            const __m256i l0 = _mm256_xor_si256(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + off)), p0);
            const __m256i l1 = _mm256_xor_si256(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + off + 32)), p1);
            const __m256i l2 = _mm256_xor_si256(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + off + 64)), p2);
            const __m256i l3 = _mm256_xor_si256(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + off + 96)), p3);
            store_256<NtStore>(lo + off, l0);
            store_256<NtStore>(lo + off + 32, l1);
            store_256<NtStore>(lo + off + 64, l2);
            store_256<NtStore>(lo + off + 96, l3);
            store_256<NtStore>(hi + off, _mm256_xor_si256(l0, b0));
            store_256<NtStore>(hi + off + 32, _mm256_xor_si256(l1, b1));
            store_256<NtStore>(hi + off + 64, _mm256_xor_si256(l2, b2));
            store_256<NtStore>(hi + off + 96, _mm256_xor_si256(l3, b3));
        }
    } else if constexpr (Unroll == 2) {
        for (; off + 64u <= nbytes; off += 64u) {
            if (pf_bytes != 0u && off + pf_bytes < nbytes) {
                _mm_prefetch(reinterpret_cast<const char*>(lo + off + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(hi + off + pf_bytes), _MM_HINT_T0);
            }
            const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + off));
            const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + off + 32));
            const __m256i p0 = _mm256_gf2p8mul_epi8(b0, vw);
            const __m256i p1 = _mm256_gf2p8mul_epi8(b1, vw);
            const __m256i l0 = _mm256_xor_si256(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + off)), p0);
            const __m256i l1 = _mm256_xor_si256(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + off + 32)), p1);
            store_256<NtStore>(lo + off, l0);
            store_256<NtStore>(lo + off + 32, l1);
            store_256<NtStore>(hi + off, _mm256_xor_si256(l0, b0));
            store_256<NtStore>(hi + off + 32, _mm256_xor_si256(l1, b1));
        }
    }
    for (; off + 32u <= nbytes; off += 32u) {
        const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + off));
        const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + off));
        const __m256i l = _mm256_xor_si256(a, _mm256_gf2p8mul_epi8(b, vw));
        store_256<NtStore>(lo + off, l);
        store_256<NtStore>(hi + off, _mm256_xor_si256(l, b));
    }
}

template <int Unroll, bool NtStore>
CHEETAH_NOINLINE void gf8_r2_inv_gen(uint8_t* __restrict lo, uint8_t* __restrict hi,
                                      size_t nbytes, uint8_t tw, size_t pf_bytes) noexcept {
    const __m256i vw = gf256_broadcast_u8(tw);
    size_t off = 0;
    if constexpr (Unroll >= 4) {
        for (; off + 128u <= nbytes; off += 128u) {
            if (pf_bytes != 0u && off + pf_bytes < nbytes) {
                _mm_prefetch(reinterpret_cast<const char*>(lo + off + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(hi + off + pf_bytes), _MM_HINT_T0);
            }
            const __m256i l0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + off));
            const __m256i l1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + off + 32));
            const __m256i l2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + off + 64));
            const __m256i l3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + off + 96));
            const __m256i b0 = _mm256_xor_si256(
                l0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + off)));
            const __m256i b1 = _mm256_xor_si256(
                l1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + off + 32)));
            const __m256i b2 = _mm256_xor_si256(
                l2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + off + 64)));
            const __m256i b3 = _mm256_xor_si256(
                l3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + off + 96)));
            store_256<NtStore>(hi + off, b0);
            store_256<NtStore>(hi + off + 32, b1);
            store_256<NtStore>(hi + off + 64, b2);
            store_256<NtStore>(hi + off + 96, b3);
            store_256<NtStore>(lo + off, _mm256_xor_si256(l0, _mm256_gf2p8mul_epi8(b0, vw)));
            store_256<NtStore>(lo + off + 32, _mm256_xor_si256(l1, _mm256_gf2p8mul_epi8(b1, vw)));
            store_256<NtStore>(lo + off + 64, _mm256_xor_si256(l2, _mm256_gf2p8mul_epi8(b2, vw)));
            store_256<NtStore>(lo + off + 96, _mm256_xor_si256(l3, _mm256_gf2p8mul_epi8(b3, vw)));
        }
    } else if constexpr (Unroll == 2) {
        for (; off + 64u <= nbytes; off += 64u) {
            if (pf_bytes != 0u && off + pf_bytes < nbytes) {
                _mm_prefetch(reinterpret_cast<const char*>(lo + off + pf_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(hi + off + pf_bytes), _MM_HINT_T0);
            }
            const __m256i l0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + off));
            const __m256i l1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + off + 32));
            const __m256i b0 = _mm256_xor_si256(
                l0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + off)));
            const __m256i b1 = _mm256_xor_si256(
                l1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + off + 32)));
            store_256<NtStore>(hi + off, b0);
            store_256<NtStore>(hi + off + 32, b1);
            store_256<NtStore>(lo + off, _mm256_xor_si256(l0, _mm256_gf2p8mul_epi8(b0, vw)));
            store_256<NtStore>(lo + off + 32, _mm256_xor_si256(l1, _mm256_gf2p8mul_epi8(b1, vw)));
        }
    }
    for (; off + 32u <= nbytes; off += 32u) {
        const __m256i l = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + off));
        const __m256i r = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + off));
        const __m256i b = _mm256_xor_si256(l, r);
        store_256<NtStore>(hi + off, b);
        store_256<NtStore>(lo + off, _mm256_xor_si256(l, _mm256_gf2p8mul_epi8(b, vw)));
    }
}

CHEETAH_FORCE_INLINE void gf8_bfly_fwd_reg(__m256i& a, __m256i& b,
                                                            __m256i vw) noexcept {
    a = _mm256_xor_si256(a, _mm256_gf2p8mul_epi8(b, vw));
    b = _mm256_xor_si256(a, b);
}

CHEETAH_FORCE_INLINE void gf8_bfly_inv_reg(__m256i& a, __m256i& b,
                                                            __m256i vw) noexcept {
    b = _mm256_xor_si256(a, b);
    a = _mm256_xor_si256(a, _mm256_gf2p8mul_epi8(b, vw));
}

}  // namespace

void gf8_r2_fwd_loop(uint8_t* __restrict lo, uint8_t* __restrict hi, size_t nbytes,
                     uint8_t tw, uint8_t unroll, uint8_t prefetch_dist,
                     bool nt_store) noexcept {
    const size_t pf = static_cast<size_t>(prefetch_dist) * 64u;
    if (tw == 0u) {
        if (nt_store) gf8_r2_fwd_w0<true>(lo, hi, nbytes, pf);
        else gf8_r2_fwd_w0<false>(lo, hi, nbytes, pf);
        return;
    }
    if (tw == 1u) {
        if (nt_store) gf8_r2_fwd_w1<true>(lo, hi, nbytes, pf);
        else gf8_r2_fwd_w1<false>(lo, hi, nbytes, pf);
        return;
    }
    if (nt_store) {
        if (unroll >= 4u) gf8_r2_fwd_gen<4, true>(lo, hi, nbytes, tw, pf);
        else if (unroll == 2u) gf8_r2_fwd_gen<2, true>(lo, hi, nbytes, tw, pf);
        else gf8_r2_fwd_gen<1, true>(lo, hi, nbytes, tw, pf);
    } else {
        if (unroll >= 4u) gf8_r2_fwd_gen<4, false>(lo, hi, nbytes, tw, pf);
        else if (unroll == 2u) gf8_r2_fwd_gen<2, false>(lo, hi, nbytes, tw, pf);
        else gf8_r2_fwd_gen<1, false>(lo, hi, nbytes, tw, pf);
    }
}

void gf8_r2_inv_loop(uint8_t* __restrict lo, uint8_t* __restrict hi, size_t nbytes,
                     uint8_t tw, uint8_t unroll, uint8_t prefetch_dist,
                     bool nt_store) noexcept {
    const size_t pf = static_cast<size_t>(prefetch_dist) * 64u;
    if (tw == 0u) {
        if (nt_store) gf8_r2_fwd_w0<true>(lo, hi, nbytes, pf);
        else gf8_r2_fwd_w0<false>(lo, hi, nbytes, pf);
        return;
    }
    if (tw == 1u) {
        if (nt_store) gf8_r2_inv_w1<true>(lo, hi, nbytes, pf);
        else gf8_r2_inv_w1<false>(lo, hi, nbytes, pf);
        return;
    }
    if (nt_store) {
        if (unroll >= 4u) gf8_r2_inv_gen<4, true>(lo, hi, nbytes, tw, pf);
        else if (unroll == 2u) gf8_r2_inv_gen<2, true>(lo, hi, nbytes, tw, pf);
        else gf8_r2_inv_gen<1, true>(lo, hi, nbytes, tw, pf);
    } else {
        if (unroll >= 4u) gf8_r2_inv_gen<4, false>(lo, hi, nbytes, tw, pf);
        else if (unroll == 2u) gf8_r2_inv_gen<2, false>(lo, hi, nbytes, tw, pf);
        else gf8_r2_inv_gen<1, false>(lo, hi, nbytes, tw, pf);
    }
}

// 2x-unrolled Standard Cantor Radix-4: 8 data + 3 twiddles + 2 temps = 13 YMM (0 spills!)
CHEETAH_NOINLINE void gf8_r4_cantor_fwd_loop(uint8_t* base, size_t stride, size_t nbytes,
                                              uint8_t w_hi, uint8_t w0, uint8_t w1,
                                              uint8_t prefetch_dist) noexcept {
    uint8_t* p0 = base;
    uint8_t* p1 = base + stride;
    uint8_t* p2 = base + 2u * stride;
    uint8_t* p3 = base + 3u * stride;
    const __m256i vwh = gf256_broadcast_u8(w_hi);
    const __m256i vw0 = gf256_broadcast_u8(w0);
    const __m256i vw1 = gf256_broadcast_u8(w1);
    const size_t pf = static_cast<size_t>(prefetch_dist) * 64u;

    size_t off = 0;
    for (; off + 64u <= nbytes; off += 64u) {
        if (pf != 0u && off + pf < nbytes) {
            _mm_prefetch(reinterpret_cast<const char*>(p0 + off + pf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p1 + off + pf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p2 + off + pf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p3 + off + pf), _MM_HINT_T0);
        }
        __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + off));
        __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + off));
        __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + off));
        __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + off));
        __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + off + 32));
        __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + off + 32));
        __m256i b2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + off + 32));
        __m256i b3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + off + 32));

        // High stage (w_hi)
        gf8_bfly_fwd_reg(a0, a2, vwh);
        gf8_bfly_fwd_reg(b0, b2, vwh);
        gf8_bfly_fwd_reg(a1, a3, vwh);
        gf8_bfly_fwd_reg(b1, b3, vwh);
        // Low stage (w0, w1)
        gf8_bfly_fwd_reg(a0, a1, vw0);
        gf8_bfly_fwd_reg(b0, b1, vw0);
        gf8_bfly_fwd_reg(a2, a3, vw1);
        gf8_bfly_fwd_reg(b2, b3, vw1);

        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + off), a0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + off), a1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + off), a2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p3 + off), a3);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + off + 32), b0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + off + 32), b1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + off + 32), b2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p3 + off + 32), b3);
    }
    for (; off + 32u <= nbytes; off += 32u) {
        __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + off));
        __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + off));
        __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + off));
        __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + off));
        gf8_bfly_fwd_reg(a0, a2, vwh);
        gf8_bfly_fwd_reg(a1, a3, vwh);
        gf8_bfly_fwd_reg(a0, a1, vw0);
        gf8_bfly_fwd_reg(a2, a3, vw1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + off), a0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + off), a1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + off), a2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p3 + off), a3);
    }
}

CHEETAH_NOINLINE void gf8_r4_cantor_inv_loop(uint8_t* base, size_t stride, size_t nbytes,
                                              uint8_t w_hi, uint8_t w0, uint8_t w1,
                                              uint8_t prefetch_dist) noexcept {
    uint8_t* p0 = base;
    uint8_t* p1 = base + stride;
    uint8_t* p2 = base + 2u * stride;
    uint8_t* p3 = base + 3u * stride;
    const __m256i vwh = gf256_broadcast_u8(w_hi);
    const __m256i vw0 = gf256_broadcast_u8(w0);
    const __m256i vw1 = gf256_broadcast_u8(w1);
    const size_t pf = static_cast<size_t>(prefetch_dist) * 64u;

    size_t off = 0;
    for (; off + 64u <= nbytes; off += 64u) {
        if (pf != 0u && off + pf < nbytes) {
            _mm_prefetch(reinterpret_cast<const char*>(p0 + off + pf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p1 + off + pf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p2 + off + pf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p3 + off + pf), _MM_HINT_T0);
        }
        __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + off));
        __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + off));
        __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + off));
        __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + off));
        __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + off + 32));
        __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + off + 32));
        __m256i b2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + off + 32));
        __m256i b3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + off + 32));

        gf8_bfly_inv_reg(a0, a1, vw0);
        gf8_bfly_inv_reg(b0, b1, vw0);
        gf8_bfly_inv_reg(a2, a3, vw1);
        gf8_bfly_inv_reg(b2, b3, vw1);
        gf8_bfly_inv_reg(a0, a2, vwh);
        gf8_bfly_inv_reg(b0, b2, vwh);
        gf8_bfly_inv_reg(a1, a3, vwh);
        gf8_bfly_inv_reg(b1, b3, vwh);

        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + off), a0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + off), a1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + off), a2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p3 + off), a3);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + off + 32), b0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + off + 32), b1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + off + 32), b2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p3 + off + 32), b3);
    }
    for (; off + 32u <= nbytes; off += 32u) {
        __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + off));
        __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + off));
        __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + off));
        __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + off));
        gf8_bfly_inv_reg(a0, a1, vw0);
        gf8_bfly_inv_reg(a2, a3, vw1);
        gf8_bfly_inv_reg(a0, a2, vwh);
        gf8_bfly_inv_reg(a1, a3, vwh);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + off), a0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + off), a1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + off), a2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p3 + off), a3);
    }
}

// Stage-Decoupled Depth-1 F_4-Endomorphism Radix-4 (exact match to 2-stage Radix-2!)
namespace {

template <int MuMode>  // 0: mu0==0 (1 mul), 1: mu0==1 (1 mul), 2: general
CHEETAH_NOINLINE void gf8_r4_f4_fwd_impl(uint8_t* base, size_t stride, size_t nbytes,
                                          uint8_t mu0, uint8_t omega,
                                          size_t pf) noexcept {
    uint8_t* p0 = base;
    uint8_t* p1 = base + stride;
    uint8_t* p2 = base + 2u * stride;
    uint8_t* p3 = base + 3u * stride;
    const __m256i vom = gf256_broadcast_u8(omega);

    if constexpr (MuMode == 0 || MuMode == 1) {
        size_t off = 0;
        for (; off + 64u <= nbytes; off += 64u) {
            if (pf != 0u && off + pf < nbytes) {
                _mm_prefetch(reinterpret_cast<const char*>(p0 + off + pf), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(p2 + off + pf), _MM_HINT_T0);
            }
            __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + off));
            __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + off));
            __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + off));
            __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + off));
            __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + off + 32));
            __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + off + 32));
            __m256i b2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + off + 32));
            __m256i b3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + off + 32));
            if constexpr (MuMode == 1) {
                a0 = _mm256_xor_si256(a0, a1);
                a2 = _mm256_xor_si256(a2, a3);
                b0 = _mm256_xor_si256(b0, b1);
                b2 = _mm256_xor_si256(b2, b3);
            }
            const __m256i sa = _mm256_xor_si256(a1, a3);
            const __m256i sb = _mm256_xor_si256(b1, b3);
            const __m256i wsa = _mm256_gf2p8mul_epi8(sa, vom);
            const __m256i wsb = _mm256_gf2p8mul_epi8(sb, vom);
            const __m256i ya1 = _mm256_xor_si256(a0, a1);
            const __m256i yb1 = _mm256_xor_si256(b0, b1);
            const __m256i ya2 = _mm256_xor_si256(_mm256_xor_si256(a0, a2), wsa);
            const __m256i yb2 = _mm256_xor_si256(_mm256_xor_si256(b0, b2), wsb);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + off), a0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + off), ya1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + off), ya2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p3 + off), _mm256_xor_si256(ya2, sa));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + off + 32), b0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + off + 32), yb1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + off + 32), yb2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p3 + off + 32), _mm256_xor_si256(yb2, sb));
        }
        for (; off + 32u <= nbytes; off += 32u) {
            __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + off));
            __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + off));
            __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + off));
            __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + off));
            if constexpr (MuMode == 1) {
                a0 = _mm256_xor_si256(a0, a1);
                a2 = _mm256_xor_si256(a2, a3);
            }
            const __m256i s = _mm256_xor_si256(a1, a3);
            const __m256i ws = _mm256_gf2p8mul_epi8(s, vom);
            const __m256i y1 = _mm256_xor_si256(a0, a1);
            const __m256i y2 = _mm256_xor_si256(_mm256_xor_si256(a0, a2), ws);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + off), a0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + off), y1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + off), y2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p3 + off), _mm256_xor_si256(y2, s));
        }
    } else {
        const uint8_t k2 = static_cast<uint8_t>(gf256_square(mu0) ^ mu0);
        const uint8_t k3 = gf256_mul(mu0, k2);
        const __m256i vmu = gf256_broadcast_u8(mu0);
        const __m256i vk2 = gf256_broadcast_u8(k2);
        const __m256i vk3 = gf256_broadcast_u8(k3);
        for (size_t off = 0; off + 32u <= nbytes; off += 32u) {
            if (pf != 0u && off + pf < nbytes) {
                _mm_prefetch(reinterpret_cast<const char*>(p0 + off + pf), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(p2 + off + pf), _MM_HINT_T0);
            }
            const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + off));
            const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + off));
            const __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + off));
            const __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + off));
            const __m256i q1 = _mm256_gf2p8mul_epi8(a1, vmu);
            const __m256i q2 = _mm256_gf2p8mul_epi8(a2, vk2);
            const __m256i q3 = _mm256_gf2p8mul_epi8(a3, vk2);
            const __m256i q4 = _mm256_gf2p8mul_epi8(a3, vk3);
            const __m256i q5 = _mm256_gf2p8mul_epi8(a3, vmu);
            const __m256i u0 = _mm256_xor_si256(_mm256_xor_si256(a0, q1), _mm256_xor_si256(q2, q4));
            const __m256i u1 = _mm256_xor_si256(a1, q3);
            const __m256i u2 = _mm256_xor_si256(a2, q5);
            const __m256i s = _mm256_xor_si256(u1, a3);
            const __m256i ws = _mm256_gf2p8mul_epi8(s, vom);
            const __m256i y1 = _mm256_xor_si256(u0, u1);
            const __m256i y2 = _mm256_xor_si256(_mm256_xor_si256(u0, u2), ws);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + off), u0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + off), y1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + off), y2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p3 + off), _mm256_xor_si256(y2, s));
        }
    }
}

template <int MuMode>
CHEETAH_NOINLINE void gf8_r4_f4_inv_impl(uint8_t* base, size_t stride, size_t nbytes,
                                          uint8_t mu0, uint8_t omega,
                                          size_t pf) noexcept {
    uint8_t* p0 = base;
    uint8_t* p1 = base + stride;
    uint8_t* p2 = base + 2u * stride;
    uint8_t* p3 = base + 3u * stride;
    const __m256i vom = gf256_broadcast_u8(omega);

    if constexpr (MuMode == 0 || MuMode == 1) {
        size_t off = 0;
        for (; off + 64u <= nbytes; off += 64u) {
            if (pf != 0u && off + pf < nbytes) {
                _mm_prefetch(reinterpret_cast<const char*>(p0 + off + pf), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(p2 + off + pf), _MM_HINT_T0);
            }
            const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + off));
            const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + off));
            const __m256i y2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + off));
            const __m256i y3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + off));
            const __m256i z0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + off + 32));
            const __m256i z1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + off + 32));
            const __m256i z2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + off + 32));
            const __m256i z3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + off + 32));

            __m256i u0 = y0;
            const __m256i u1 = _mm256_xor_si256(y0, y1);
            const __m256i sy = _mm256_xor_si256(y2, y3);
            __m256i u2 = _mm256_xor_si256(_mm256_xor_si256(y0, y2), _mm256_gf2p8mul_epi8(sy, vom));
            const __m256i u3 = _mm256_xor_si256(u1, sy);

            __m256i v0 = z0;
            const __m256i v1 = _mm256_xor_si256(z0, z1);
            const __m256i sz = _mm256_xor_si256(z2, z3);
            __m256i v2 = _mm256_xor_si256(_mm256_xor_si256(z0, z2), _mm256_gf2p8mul_epi8(sz, vom));
            const __m256i v3 = _mm256_xor_si256(v1, sz);

            if constexpr (MuMode == 1) {
                u0 = _mm256_xor_si256(u0, u1);
                u2 = _mm256_xor_si256(u2, u3);
                v0 = _mm256_xor_si256(v0, v1);
                v2 = _mm256_xor_si256(v2, v3);
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + off), u0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + off), u1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + off), u2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p3 + off), u3);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + off + 32), v0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + off + 32), v1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + off + 32), v2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p3 + off + 32), v3);
        }
        for (; off + 32u <= nbytes; off += 32u) {
            const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + off));
            const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + off));
            const __m256i y2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + off));
            const __m256i y3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + off));
            __m256i u0 = y0;
            const __m256i u1 = _mm256_xor_si256(y0, y1);
            const __m256i sy = _mm256_xor_si256(y2, y3);
            __m256i u2 = _mm256_xor_si256(_mm256_xor_si256(y0, y2), _mm256_gf2p8mul_epi8(sy, vom));
            const __m256i u3 = _mm256_xor_si256(u1, sy);
            if constexpr (MuMode == 1) {
                u0 = _mm256_xor_si256(u0, u1);
                u2 = _mm256_xor_si256(u2, u3);
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + off), u0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + off), u1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + off), u2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p3 + off), u3);
        }
    } else {
        const uint8_t k2 = static_cast<uint8_t>(gf256_square(mu0) ^ mu0);
        const uint8_t k3 = gf256_mul(mu0, k2);
        const __m256i vmu = gf256_broadcast_u8(mu0);
        const __m256i vk2 = gf256_broadcast_u8(k2);
        const __m256i vk3 = gf256_broadcast_u8(k3);
        for (size_t off = 0; off + 32u <= nbytes; off += 32u) {
            if (pf != 0u && off + pf < nbytes) {
                _mm_prefetch(reinterpret_cast<const char*>(p0 + off + pf), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(p2 + off + pf), _MM_HINT_T0);
            }
            const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + off));
            const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + off));
            const __m256i y2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + off));
            const __m256i y3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + off));
            const __m256i u1 = _mm256_xor_si256(y0, y1);
            const __m256i sy = _mm256_xor_si256(y2, y3);
            const __m256i u2 = _mm256_xor_si256(_mm256_xor_si256(y0, y2), _mm256_gf2p8mul_epi8(sy, vom));
            const __m256i u3 = _mm256_xor_si256(u1, sy);
            const __m256i q1 = _mm256_gf2p8mul_epi8(u1, vmu);
            const __m256i q2 = _mm256_gf2p8mul_epi8(u2, vk2);
            const __m256i q3 = _mm256_gf2p8mul_epi8(u3, vk2);
            const __m256i q4 = _mm256_gf2p8mul_epi8(u3, vk3);
            const __m256i q5 = _mm256_gf2p8mul_epi8(u3, vmu);
            const __m256i a0 = _mm256_xor_si256(_mm256_xor_si256(y0, q1), _mm256_xor_si256(q2, q4));
            const __m256i a1 = _mm256_xor_si256(u1, q3);
            const __m256i a2 = _mm256_xor_si256(u2, q5);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + off), a0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + off), a1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + off), a2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p3 + off), u3);
        }
    }
}

}  // namespace

void gf8_r4_decoupled_f4_fwd_loop(uint8_t* base, size_t stride, size_t nbytes,
                                  uint8_t mu0, uint8_t omega,
                                  uint8_t prefetch_dist) noexcept {
    const size_t pf = static_cast<size_t>(prefetch_dist) * 64u;
    if (mu0 == 0u) gf8_r4_f4_fwd_impl<0>(base, stride, nbytes, mu0, omega, pf);
    else if (mu0 == 1u) gf8_r4_f4_fwd_impl<1>(base, stride, nbytes, mu0, omega, pf);
    else gf8_r4_f4_fwd_impl<2>(base, stride, nbytes, mu0, omega, pf);
}

void gf8_r4_decoupled_f4_inv_loop(uint8_t* base, size_t stride, size_t nbytes,
                                  uint8_t mu0, uint8_t omega,
                                  uint8_t prefetch_dist) noexcept {
    const size_t pf = static_cast<size_t>(prefetch_dist) * 64u;
    if (mu0 == 0u) gf8_r4_f4_inv_impl<0>(base, stride, nbytes, mu0, omega, pf);
    else if (mu0 == 1u) gf8_r4_f4_inv_impl<1>(base, stride, nbytes, mu0, omega, pf);
    else gf8_r4_f4_inv_impl<2>(base, stride, nbytes, mu0, omega, pf);
}

// Spill-Free Pure-GF(2^8) Radix-8 (Option B: peak 12 YMM, 4 spare regs, 0 spills!)
CHEETAH_NOINLINE void gf8_r8_fwd_loop(uint8_t* base, size_t stride, size_t nbytes,
                                       uint8_t w2, uint8_t w1_0, uint8_t w1_1,
                                       uint8_t w0_0, uint8_t w0_1, uint8_t w0_2,
                                       uint8_t w0_3) noexcept {
    uint8_t* p0 = base;
    uint8_t* p1 = base + stride;
    uint8_t* p2 = base + 2u * stride;
    uint8_t* p3 = base + 3u * stride;
    uint8_t* p4 = base + 4u * stride;
    uint8_t* p5 = base + 5u * stride;
    uint8_t* p6 = base + 6u * stride;
    uint8_t* p7 = base + 7u * stride;

    // Keep Stage-0 twiddles non-hoistable so GCC emits 1-cycle vpbroadcastb right before Stage 0
    // instead of holding all 7 twiddle YMMs + 8 data YMMs simultaneously and spilling to stack!
    const volatile uint8_t kw0[4] = {w0_0, w0_1, w0_2, w0_3};

    for (size_t off = 0; off + 32u <= nbytes; off += 32u) {
        __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + off));
        __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + off));
        __m256i d2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + off));
        __m256i d3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + off));
        __m256i d4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p4 + off));
        __m256i d5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p5 + off));
        __m256i d6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p6 + off));
        __m256i d7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p7 + off));

        // Stage 2 (distance 4): twiddle w2
        {
            const __m256i vw = gf256_broadcast_u8(w2);
            gf8_bfly_fwd_reg(d0, d4, vw);
            gf8_bfly_fwd_reg(d1, d5, vw);
            gf8_bfly_fwd_reg(d2, d6, vw);
            gf8_bfly_fwd_reg(d3, d7, vw);
        }
        // Stage 1 (distance 2): twiddles w1_0, w1_1
        {
            const __m256i vw0 = gf256_broadcast_u8(w1_0);
            const __m256i vw1 = gf256_broadcast_u8(w1_1);
            gf8_bfly_fwd_reg(d0, d2, vw0);
            gf8_bfly_fwd_reg(d1, d3, vw0);
            gf8_bfly_fwd_reg(d4, d6, vw1);
            gf8_bfly_fwd_reg(d5, d7, vw1);
        }
        // Stage 0 (distance 1): twiddles w0_0..w0_3 in two 2-twiddle pairs (peak 12 YMM!)
        {
            const __m256i v0 = gf256_broadcast_u8(kw0[0]);
            const __m256i v1 = gf256_broadcast_u8(kw0[1]);
            gf8_bfly_fwd_reg(d0, d1, v0);
            gf8_bfly_fwd_reg(d2, d3, v1);
        }
        {
            const __m256i v2 = gf256_broadcast_u8(kw0[2]);
            const __m256i v3 = gf256_broadcast_u8(kw0[3]);
            gf8_bfly_fwd_reg(d4, d5, v2);
            gf8_bfly_fwd_reg(d6, d7, v3);
        }

        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + off), d0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + off), d1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + off), d2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p3 + off), d3);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p4 + off), d4);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p5 + off), d5);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p6 + off), d6);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p7 + off), d7);
    }
}

CHEETAH_NOINLINE void gf8_r8_inv_loop(uint8_t* base, size_t stride, size_t nbytes,
                                       uint8_t w2, uint8_t w1_0, uint8_t w1_1,
                                       uint8_t w0_0, uint8_t w0_1, uint8_t w0_2,
                                       uint8_t w0_3) noexcept {
    uint8_t* p0 = base;
    uint8_t* p1 = base + stride;
    uint8_t* p2 = base + 2u * stride;
    uint8_t* p3 = base + 3u * stride;
    uint8_t* p4 = base + 4u * stride;
    uint8_t* p5 = base + 5u * stride;
    uint8_t* p6 = base + 6u * stride;
    uint8_t* p7 = base + 7u * stride;

    const volatile uint8_t kw0[4] = {w0_0, w0_1, w0_2, w0_3};

    for (size_t off = 0; off + 32u <= nbytes; off += 32u) {
        __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + off));
        __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + off));
        __m256i d2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + off));
        __m256i d3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + off));
        __m256i d4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p4 + off));
        __m256i d5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p5 + off));
        __m256i d6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p6 + off));
        __m256i d7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p7 + off));

        {
            const __m256i v0 = gf256_broadcast_u8(kw0[0]);
            const __m256i v1 = gf256_broadcast_u8(kw0[1]);
            gf8_bfly_inv_reg(d0, d1, v0);
            gf8_bfly_inv_reg(d2, d3, v1);
        }
        {
            const __m256i v2 = gf256_broadcast_u8(kw0[2]);
            const __m256i v3 = gf256_broadcast_u8(kw0[3]);
            gf8_bfly_inv_reg(d4, d5, v2);
            gf8_bfly_inv_reg(d6, d7, v3);
        }
        {
            const __m256i vw0 = gf256_broadcast_u8(w1_0);
            const __m256i vw1 = gf256_broadcast_u8(w1_1);
            gf8_bfly_inv_reg(d0, d2, vw0);
            gf8_bfly_inv_reg(d1, d3, vw0);
            gf8_bfly_inv_reg(d4, d6, vw1);
            gf8_bfly_inv_reg(d5, d7, vw1);
        }
        {
            const __m256i vw = gf256_broadcast_u8(w2);
            gf8_bfly_inv_reg(d0, d4, vw);
            gf8_bfly_inv_reg(d1, d5, vw);
            gf8_bfly_inv_reg(d2, d6, vw);
            gf8_bfly_inv_reg(d3, d7, vw);
        }

        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + off), d0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + off), d1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + off), d2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p3 + off), d3);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p4 + off), d4);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p5 + off), d5);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p6 + off), d6);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p7 + off), d7);
    }
}

// ============================================================================
// Recursive L1d/L2-Fused Pure-GF(2^8) LCH FFT & IFFT
// ============================================================================

namespace {

void gf8_lch_fft_rec(const LchGF8Context& ctx, uint8_t* slab, size_t stride, size_t nbytes,
                     uint32_t shift, int log_size, const LchKernelOpts& opts,
                     uint32_t input_limit, uint32_t output_limit) noexcept {
    if (log_size <= 0 || log_size > 8) return;
    const uint32_t size = 1u << log_size;
    if (output_limit == 0u || output_limit > size) output_limit = size;
    if (input_limit == 0u || input_limit > size) input_limit = size;

    const bool contig = (stride == nbytes && (nbytes & 31u) == 0u);

    // Pruned Radix-2 single stage helper:
    // Entering stage `s` (half = 1<<s, step = 2*half), every active block [blk..blk+step)
    // has nonzero inputs strictly within local offsets [0..min(step, input_limit)).
    // Any upper half with blk + half >= output_limit is never read by any stage < s.
    auto run_stage_r2 = [&](int stage) noexcept {
        const uint32_t half = 1u << stage;
        const uint32_t step = half << 1;
        const uint32_t active_i = min_u32(half, input_limit);
        for (uint32_t blk = 0; blk < output_limit; blk += step) {
            const uint8_t tw = ctx.tw[static_cast<size_t>(stage)][(shift + blk) >> (stage + 1)];
            const bool need_hi = (blk + half < output_limit);
            if (contig && active_i > 1u) {
                uint8_t* lo_p = slab + static_cast<size_t>(blk) * nbytes;
                uint8_t* hi_p = slab + static_cast<size_t>(blk + half) * nbytes;
                const uint32_t both_n = (input_limit > half) ? min_u32(active_i, input_limit - half) : 0u;
                if (both_n > 0u) {
                    const size_t nb = static_cast<size_t>(both_n) * nbytes;
                    if (need_hi) {
                        gf8_r2_fwd_loop(lo_p, hi_p, nb, tw, opts.unroll_factor, opts.prefetch_distance, false);
                    } else {
                        gf8_xor_scale_acc_avx2(lo_p, hi_p, nb, tw);
                    }
                }
                if (need_hi && both_n < active_i) {
                    const size_t off_b = static_cast<size_t>(both_n) * nbytes;
                    std::memcpy(hi_p + off_b, lo_p + off_b, static_cast<size_t>(active_i - both_n) * nbytes);
                }
                continue;
            }
            for (uint32_t i = 0; i < active_i; ++i) {
                uint8_t* lo_p = slab + static_cast<size_t>(blk + i) * stride;
                uint8_t* hi_p = slab + static_cast<size_t>(blk + half + i) * stride;
                if (i + half < input_limit) {
                    if (need_hi) {
                        gf8_r2_fwd_loop(lo_p, hi_p, nbytes, tw, opts.unroll_factor,
                                        opts.prefetch_distance, false);
                    } else {
                        // Only lo' = lo ^ tw * hi is needed; hi is beyond output_limit!
                        gf8_xor_scale_acc_avx2(lo_p, hi_p, nbytes, tw);
                    }
                } else {
                    // hi is strictly zero: lo' = lo, hi' = lo
                    if (need_hi) {
                        std::memcpy(hi_p, lo_p, nbytes);
                    }
                }
            }
        }
    };

    // Unpruned full sub-block: fuse Radix-8 / Radix-4 / Decoupled-F4 + L1d recursive split!
    const bool is_unpruned = (input_limit >= size && output_limit >= size);
    if (!is_unpruned) {
        // Peel top pruned stage, then recurse so unpruned subtrees unlock fused Radix-8 / Radix-4!
        run_stage_r2(log_size - 1);
        const uint32_t half = size >> 1;
        const uint32_t child_in = min_u32(input_limit, half);
        const uint32_t out_lo = min_u32(output_limit, half);
        if (out_lo > 0u) {
            gf8_lch_fft_rec(ctx, slab, stride, nbytes, shift, log_size - 1, opts, child_in, out_lo);
        }
        if (output_limit > half) {
            gf8_lch_fft_rec(ctx, slab + static_cast<size_t>(half) * stride, stride, nbytes,
                            shift + half, log_size - 1, opts, child_in, output_limit - half);
        }
        return;
    }

    // L1d/L2 recursive multi-stage splitting when slab exceeds L1d target (or fusion_depth)
    if (log_size > static_cast<int>(opts.fusion_depth) &&
        static_cast<size_t>(size) * stride > 32768u) {
        // Peel top 1, 2, or 3 stages cleanly, then recurse on sub-blocks!
        const uint8_t rad = desired_radix_u8(opts, log_size - 1, log_size);
        if (rad == kR2ARadix8 && log_size >= 3) {
            const int s0 = log_size - 3;
            const uint32_t sub = 1u << s0;
            const uint8_t w2 = ctx.tw[static_cast<size_t>(s0 + 2)][shift >> (s0 + 3)];
            const uint8_t w1_0 = ctx.tw[static_cast<size_t>(s0 + 1)][shift >> (s0 + 2)];
            const uint8_t w1_1 = ctx.tw[static_cast<size_t>(s0 + 1)][(shift + (4u << s0)) >> (s0 + 2)];
            const uint8_t w0_0 = ctx.tw[static_cast<size_t>(s0)][shift >> (s0 + 1)];
            const uint8_t w0_1 = ctx.tw[static_cast<size_t>(s0)][(shift + (2u << s0)) >> (s0 + 1)];
            const uint8_t w0_2 = ctx.tw[static_cast<size_t>(s0)][(shift + (4u << s0)) >> (s0 + 1)];
            const uint8_t w0_3 = ctx.tw[static_cast<size_t>(s0)][(shift + (6u << s0)) >> (s0 + 1)];
            const size_t sub_stride = static_cast<size_t>(sub) * stride;
            if (contig && sub > 1u) {
                gf8_r8_fwd_loop(slab, sub_stride, static_cast<size_t>(sub) * nbytes,
                                w2, w1_0, w1_1, w0_0, w0_1, w0_2, w0_3);
            } else {
                for (uint32_t i = 0; i < sub; ++i) {
                    gf8_r8_fwd_loop(slab + static_cast<size_t>(i) * stride, sub_stride, nbytes,
                                    w2, w1_0, w1_1, w0_0, w0_1, w0_2, w0_3);
                }
            }
            for (uint32_t q = 0; q < 8u; ++q) {
                gf8_lch_fft_rec(ctx, slab + static_cast<size_t>(q) * sub_stride, stride, nbytes,
                                shift + q * sub, s0, opts, sub, sub);
            }
            return;
        }
        if ((rad == kR2ARadix4_Cantor || rad == kR2ARadix4_DecoupledF4) &&
            log_size >= 2 && !should_peel_r2_for_f4_u8(ctx, rad, log_size - 1)) {
            const int s0 = log_size - 2;
            const uint32_t sub = 1u << s0;
            const size_t sub_stride = static_cast<size_t>(sub) * stride;
            const uint8_t w_hi = ctx.tw[static_cast<size_t>(s0 + 1)][shift >> (s0 + 2)];
            const uint8_t w0 = ctx.tw[static_cast<size_t>(s0)][shift >> (s0 + 1)];
            const uint8_t w1 = ctx.tw[static_cast<size_t>(s0)][(shift + (2u << s0)) >> (s0 + 1)];
            const uint8_t om = ctx.f4_omega[static_cast<size_t>(s0)];
            if (contig && sub > 1u) {
                if (rad == kR2ARadix4_DecoupledF4 && om != 0u) {
                    gf8_r4_decoupled_f4_fwd_loop(slab, sub_stride, static_cast<size_t>(sub) * nbytes,
                                                 w0, om, opts.prefetch_distance);
                } else {
                    gf8_r4_cantor_fwd_loop(slab, sub_stride, static_cast<size_t>(sub) * nbytes,
                                           w_hi, w0, w1, opts.prefetch_distance);
                }
            } else {
                for (uint32_t i = 0; i < sub; ++i) {
                    if (rad == kR2ARadix4_DecoupledF4 && om != 0u) {
                        gf8_r4_decoupled_f4_fwd_loop(slab + static_cast<size_t>(i) * stride, sub_stride,
                                                     nbytes, w0, om, opts.prefetch_distance);
                    } else {
                        gf8_r4_cantor_fwd_loop(slab + static_cast<size_t>(i) * stride, sub_stride,
                                               nbytes, w_hi, w0, w1, opts.prefetch_distance);
                    }
                }
            }
            for (uint32_t q = 0; q < 4u; ++q) {
                gf8_lch_fft_rec(ctx, slab + static_cast<size_t>(q) * sub_stride, stride, nbytes,
                                shift + q * sub, s0, opts, sub, sub);
            }
            return;
        }
        run_stage_r2(log_size - 1);
        const uint32_t half = size >> 1;
        gf8_lch_fft_rec(ctx, slab, stride, nbytes, shift, log_size - 1, opts, half, half);
        gf8_lch_fft_rec(ctx, slab + static_cast<size_t>(half) * stride, stride, nbytes,
                        shift + half, log_size - 1, opts, half, half);
        return;
    }

    // L1d-resident bottom stages: bottom-align Radix-8 so stage 0 fuses inside R8
    // (1+3+3 for size=128 -> 19 calls instead of 73; 2+3+3 for size=256 -> 37 calls instead of 73!)
    int s = log_size - 1;
    while (s >= 0 && s < 8) {
        const uint8_t rad = desired_radix_u8(opts, s, s + 1);
        const int rem = s + 1;
        if (rad == kR2ARadix8 && rem >= 4 && (rem % 3) == 1) {
            run_stage_r2(s);
            s -= 1;
        } else if (rad == kR2ARadix8 && rem >= 5 && (rem % 3) == 2) {
            const int s0 = s - 1;
            const uint32_t sub = 1u << s0;
            const uint32_t step = sub << 2;
            const size_t sub_stride = static_cast<size_t>(sub) * stride;
            for (uint32_t blk = 0; blk < size; blk += step) {
                const uint32_t bsh = shift + blk;
                const uint8_t w_hi = ctx.tw[static_cast<size_t>(s0 + 1)][bsh >> (s0 + 2)];
                const uint8_t w0 = ctx.tw[static_cast<size_t>(s0)][bsh >> (s0 + 1)];
                const uint8_t w1 = ctx.tw[static_cast<size_t>(s0)][(bsh + (2u << s0)) >> (s0 + 1)];
                if (contig && sub > 1u) {
                    gf8_r4_cantor_fwd_loop(slab + static_cast<size_t>(blk) * nbytes,
                                           sub_stride, static_cast<size_t>(sub) * nbytes,
                                           w_hi, w0, w1, opts.prefetch_distance);
                } else {
                    for (uint32_t i = 0; i < sub; ++i) {
                        gf8_r4_cantor_fwd_loop(slab + static_cast<size_t>(blk + i) * stride,
                                               sub_stride, nbytes, w_hi, w0, w1, opts.prefetch_distance);
                    }
                }
            }
            s -= 2;
        } else if (rad == kR2ARadix8 && s >= 2) {
            const int s0 = s - 2;
            if (s0 < 0 || s0 > 5) break;
            const uint32_t sub = 1u << s0;
            const uint32_t step = sub << 3;
            const size_t sub_stride = static_cast<size_t>(sub) * stride;
            for (uint32_t blk = 0; blk < size; blk += step) {
                const uint32_t bsh = shift + blk;
                const uint8_t w2 = ctx.tw[static_cast<size_t>(s0 + 2)][bsh >> (s0 + 3)];
                const uint8_t w1_0 = ctx.tw[static_cast<size_t>(s0 + 1)][bsh >> (s0 + 2)];
                const uint8_t w1_1 = ctx.tw[static_cast<size_t>(s0 + 1)][(bsh + (4u << s0)) >> (s0 + 2)];
                const uint8_t w0_0 = ctx.tw[static_cast<size_t>(s0)][bsh >> (s0 + 1)];
                const uint8_t w0_1 = ctx.tw[static_cast<size_t>(s0)][(bsh + (2u << s0)) >> (s0 + 1)];
                const uint8_t w0_2 = ctx.tw[static_cast<size_t>(s0)][(bsh + (4u << s0)) >> (s0 + 1)];
                const uint8_t w0_3 = ctx.tw[static_cast<size_t>(s0)][(bsh + (6u << s0)) >> (s0 + 1)];
                if (contig && sub > 1u) {
                    gf8_r8_fwd_loop(slab + static_cast<size_t>(blk) * nbytes, sub_stride,
                                    static_cast<size_t>(sub) * nbytes,
                                    w2, w1_0, w1_1, w0_0, w0_1, w0_2, w0_3);
                } else {
                    for (uint32_t i = 0; i < sub; ++i) {
                        gf8_r8_fwd_loop(slab + static_cast<size_t>(blk + i) * stride, sub_stride,
                                        nbytes, w2, w1_0, w1_1, w0_0, w0_1, w0_2, w0_3);
                    }
                }
            }
            s -= 3;
        } else if ((rad == kR2ARadix4_Cantor || rad == kR2ARadix4_DecoupledF4) &&
                   s >= 1 && !should_peel_r2_for_f4_u8(ctx, rad, s)) {
            const int s0 = s - 1;
            if (s0 < 0 || s0 > 6) break;
            const uint32_t sub = 1u << s0;
            const uint32_t step = sub << 2;
            const size_t sub_stride = static_cast<size_t>(sub) * stride;
            const uint8_t om = ctx.f4_omega[static_cast<size_t>(s0)];
            for (uint32_t blk = 0; blk < size; blk += step) {
                const uint32_t bsh = shift + blk;
                const uint8_t w_hi = ctx.tw[static_cast<size_t>(s0 + 1)][bsh >> (s0 + 2)];
                const uint8_t w0 = ctx.tw[static_cast<size_t>(s0)][bsh >> (s0 + 1)];
                const uint8_t w1 = ctx.tw[static_cast<size_t>(s0)][(bsh + (2u << s0)) >> (s0 + 1)];
                if (contig && sub > 1u) {
                    if (rad == kR2ARadix4_DecoupledF4 && om != 0u) {
                        gf8_r4_decoupled_f4_fwd_loop(slab + static_cast<size_t>(blk) * nbytes,
                                                     sub_stride, static_cast<size_t>(sub) * nbytes,
                                                     w0, om, opts.prefetch_distance);
                    } else {
                        gf8_r4_cantor_fwd_loop(slab + static_cast<size_t>(blk) * nbytes,
                                               sub_stride, static_cast<size_t>(sub) * nbytes,
                                               w_hi, w0, w1, opts.prefetch_distance);
                    }
                } else {
                    for (uint32_t i = 0; i < sub; ++i) {
                        if (rad == kR2ARadix4_DecoupledF4 && om != 0u) {
                            gf8_r4_decoupled_f4_fwd_loop(slab + static_cast<size_t>(blk + i) * stride,
                                                         sub_stride, nbytes, w0, om, opts.prefetch_distance);
                        } else {
                            gf8_r4_cantor_fwd_loop(slab + static_cast<size_t>(blk + i) * stride,
                                                   sub_stride, nbytes, w_hi, w0, w1, opts.prefetch_distance);
                        }
                    }
                }
            }
            s -= 2;
        } else {
            run_stage_r2(s);
            s -= 1;
        }
    }
}

// Zero-hi inverse stage: given hi_in == 0, hi_out = lo_in, lo_out = (1 ^ tw) * lo_in.
CHEETAH_NOINLINE void gf8_r2_inv_zero_hi_loop(uint8_t* __restrict lo,
                                               uint8_t* __restrict hi,
                                               size_t nbytes,
                                               uint8_t tw) noexcept {
    if (tw == 0u) {
        std::memcpy(hi, lo, nbytes);
        return;
    }
    if (tw == 1u) {
        std::memcpy(hi, lo, nbytes);
        std::memset(lo, 0, nbytes);
        return;
    }
    const __m256i vsc = gf256_broadcast_u8(static_cast<uint8_t>(tw ^ 1u));
    size_t off = 0;
    for (; off + 64u <= nbytes; off += 64u) {
        const __m256i l0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + off));
        const __m256i l1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + off + 32));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(hi + off), l0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(hi + off + 32), l1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(lo + off), _mm256_gf2p8mul_epi8(l0, vsc));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(lo + off + 32), _mm256_gf2p8mul_epi8(l1, vsc));
    }
    for (; off + 32u <= nbytes; off += 32u) {
        const __m256i l0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + off));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(hi + off), l0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(lo + off), _mm256_gf2p8mul_epi8(l0, vsc));
    }
}

void gf8_lch_ifft_rec(const LchGF8Context& ctx, uint8_t* slab, size_t stride, size_t nbytes,
                      uint32_t shift, int log_size, const LchKernelOpts& opts,
                      uint32_t input_limit) noexcept {
    if (log_size <= 0 || log_size > 8) return;
    const uint32_t size = 1u << log_size;
    if (input_limit == 0u || input_limit > size) input_limit = size;

    const bool contig = (stride == nbytes && (nbytes & 31u) == 0u);

    auto run_stage_r2_inv = [&](int stage) noexcept {
        const uint32_t half = 1u << stage;
        const uint32_t step = half << 1;
        for (uint32_t blk = 0; blk < size; blk += step) {
            const uint8_t tw = ctx.tw[static_cast<size_t>(stage)][(shift + blk) >> (stage + 1)];
            if (contig && half > 1u) {
                gf8_r2_inv_loop(slab + static_cast<size_t>(blk) * nbytes,
                                slab + static_cast<size_t>(blk + half) * nbytes,
                                static_cast<size_t>(half) * nbytes, tw,
                                opts.unroll_factor, opts.prefetch_distance, false);
            } else {
                for (uint32_t i = 0; i < half; ++i) {
                    gf8_r2_inv_loop(slab + static_cast<size_t>(blk + i) * stride,
                                    slab + static_cast<size_t>(blk + half + i) * stride,
                                    nbytes, tw, opts.unroll_factor, opts.prefetch_distance, false);
                }
            }
        }
    };

    if (input_limit < size) {
        const uint32_t half = size >> 1;
        if (input_limit <= half) {
            gf8_lch_ifft_rec(ctx, slab, stride, nbytes, shift, log_size - 1, opts, input_limit);
            const uint8_t tw = ctx.tw[static_cast<size_t>(log_size - 1)][shift >> log_size];
            if (contig && half > 1u) {
                gf8_r2_inv_zero_hi_loop(slab, slab + static_cast<size_t>(half) * nbytes,
                                        static_cast<size_t>(half) * nbytes, tw);
            } else {
                for (uint32_t i = 0; i < half; ++i) {
                    gf8_r2_inv_zero_hi_loop(slab + static_cast<size_t>(i) * stride,
                                            slab + static_cast<size_t>(half + i) * stride,
                                            nbytes, tw);
                }
            }
        } else {
            gf8_lch_ifft_rec(ctx, slab, stride, nbytes, shift, log_size - 1, opts, half);
            gf8_lch_ifft_rec(ctx, slab + static_cast<size_t>(half) * stride, stride, nbytes,
                             shift + half, log_size - 1, opts, input_limit - half);
            run_stage_r2_inv(log_size - 1);
        }
        return;
    }

    if (log_size > static_cast<int>(opts.fusion_depth) &&
        static_cast<size_t>(size) * stride > 32768u) {
        const uint8_t rad = desired_radix_u8(opts, log_size - 1, log_size);
        if (rad == kR2ARadix8 && log_size >= 3) {
            const int s0 = log_size - 3;
            const uint32_t sub = 1u << s0;
            const size_t sub_stride = static_cast<size_t>(sub) * stride;
            for (uint32_t q = 0; q < 8u; ++q) {
                gf8_lch_ifft_rec(ctx, slab + static_cast<size_t>(q) * sub_stride, stride, nbytes,
                                 shift + q * sub, s0, opts, sub);
            }
            const uint8_t w2 = ctx.tw[static_cast<size_t>(s0 + 2)][shift >> (s0 + 3)];
            const uint8_t w1_0 = ctx.tw[static_cast<size_t>(s0 + 1)][shift >> (s0 + 2)];
            const uint8_t w1_1 = ctx.tw[static_cast<size_t>(s0 + 1)][(shift + (4u << s0)) >> (s0 + 2)];
            const uint8_t w0_0 = ctx.tw[static_cast<size_t>(s0)][shift >> (s0 + 1)];
            const uint8_t w0_1 = ctx.tw[static_cast<size_t>(s0)][(shift + (2u << s0)) >> (s0 + 1)];
            const uint8_t w0_2 = ctx.tw[static_cast<size_t>(s0)][(shift + (4u << s0)) >> (s0 + 1)];
            const uint8_t w0_3 = ctx.tw[static_cast<size_t>(s0)][(shift + (6u << s0)) >> (s0 + 1)];
            if (contig && sub > 1u) {
                gf8_r8_inv_loop(slab, sub_stride, static_cast<size_t>(sub) * nbytes,
                                w2, w1_0, w1_1, w0_0, w0_1, w0_2, w0_3);
            } else {
                for (uint32_t i = 0; i < sub; ++i) {
                    gf8_r8_inv_loop(slab + static_cast<size_t>(i) * stride, sub_stride, nbytes,
                                    w2, w1_0, w1_1, w0_0, w0_1, w0_2, w0_3);
                }
            }
            return;
        }
        if ((rad == kR2ARadix4_Cantor || rad == kR2ARadix4_DecoupledF4) &&
            log_size >= 2 && !should_peel_r2_for_f4_u8(ctx, rad, log_size - 1)) {
            const int s0 = log_size - 2;
            const uint32_t sub = 1u << s0;
            const size_t sub_stride = static_cast<size_t>(sub) * stride;
            for (uint32_t q = 0; q < 4u; ++q) {
                gf8_lch_ifft_rec(ctx, slab + static_cast<size_t>(q) * sub_stride, stride, nbytes,
                                 shift + q * sub, s0, opts, sub);
            }
            const uint8_t w_hi = ctx.tw[static_cast<size_t>(s0 + 1)][shift >> (s0 + 2)];
            const uint8_t w0 = ctx.tw[static_cast<size_t>(s0)][shift >> (s0 + 1)];
            const uint8_t w1 = ctx.tw[static_cast<size_t>(s0)][(shift + (2u << s0)) >> (s0 + 1)];
            const uint8_t om = ctx.f4_omega[static_cast<size_t>(s0)];
            if (contig && sub > 1u) {
                if (rad == kR2ARadix4_DecoupledF4 && om != 0u) {
                    gf8_r4_decoupled_f4_inv_loop(slab, sub_stride, static_cast<size_t>(sub) * nbytes,
                                                 w0, om, opts.prefetch_distance);
                } else {
                    gf8_r4_cantor_inv_loop(slab, sub_stride, static_cast<size_t>(sub) * nbytes,
                                           w_hi, w0, w1, opts.prefetch_distance);
                }
            } else {
                for (uint32_t i = 0; i < sub; ++i) {
                    if (rad == kR2ARadix4_DecoupledF4 && om != 0u) {
                        gf8_r4_decoupled_f4_inv_loop(slab + static_cast<size_t>(i) * stride, sub_stride,
                                                     nbytes, w0, om, opts.prefetch_distance);
                    } else {
                        gf8_r4_cantor_inv_loop(slab + static_cast<size_t>(i) * stride, sub_stride,
                                               nbytes, w_hi, w0, w1, opts.prefetch_distance);
                    }
                }
            }
            return;
        }
        const uint32_t half = size >> 1;
        gf8_lch_ifft_rec(ctx, slab, stride, nbytes, shift, log_size - 1, opts, half);
        gf8_lch_ifft_rec(ctx, slab + static_cast<size_t>(half) * stride, stride, nbytes,
                         shift + half, log_size - 1, opts, half);
        run_stage_r2_inv(log_size - 1);
        return;
    }

    // Bottom-up inverse stages: mirror exact bottom-aligned R8 schedule in reverse!
    struct Group { int s0; int width; uint8_t rad; };
    Group groups[8];
    int ng = 0;
    int s = log_size - 1;
    while (s >= 0) {
        const uint8_t rad = desired_radix_u8(opts, s, s + 1);
        const int rem = s + 1;
        if (rad == kR2ARadix8 && rem >= 4 && (rem % 3) == 1) {
            groups[ng++] = {s, 1, kR2ARadix2};
            s -= 1;
        } else if (rad == kR2ARadix8 && rem >= 5 && (rem % 3) == 2) {
            groups[ng++] = {s - 1, 2, kR2ARadix4_Cantor};
            s -= 2;
        } else if (rad == kR2ARadix8 && s >= 2) {
            groups[ng++] = {s - 2, 3, kR2ARadix8};
            s -= 3;
        } else if ((rad == kR2ARadix4_Cantor || rad == kR2ARadix4_DecoupledF4) &&
                   s >= 1 && !should_peel_r2_for_f4_u8(ctx, rad, s)) {
            groups[ng++] = {s - 1, 2, rad};
            s -= 2;
        } else {
            groups[ng++] = {s, 1, kR2ARadix2};
            s -= 1;
        }
    }
    for (int g = ng - 1; g >= 0; --g) {
        const int s0 = groups[g].s0;
        const uint8_t rad = groups[g].rad;
        if (groups[g].width == 3) {
            if (s0 < 0 || s0 > 5) break;
            const uint32_t sub = 1u << s0;
            const uint32_t step = sub << 3;
            const size_t sub_stride = static_cast<size_t>(sub) * stride;
            for (uint32_t blk = 0; blk < size; blk += step) {
                const uint32_t bsh = shift + blk;
                const uint8_t w2 = ctx.tw[static_cast<size_t>(s0 + 2)][bsh >> (s0 + 3)];
                const uint8_t w1_0 = ctx.tw[static_cast<size_t>(s0 + 1)][bsh >> (s0 + 2)];
                const uint8_t w1_1 = ctx.tw[static_cast<size_t>(s0 + 1)][(bsh + (4u << s0)) >> (s0 + 2)];
                const uint8_t w0_0 = ctx.tw[static_cast<size_t>(s0)][bsh >> (s0 + 1)];
                const uint8_t w0_1 = ctx.tw[static_cast<size_t>(s0)][(bsh + (2u << s0)) >> (s0 + 1)];
                const uint8_t w0_2 = ctx.tw[static_cast<size_t>(s0)][(bsh + (4u << s0)) >> (s0 + 1)];
                const uint8_t w0_3 = ctx.tw[static_cast<size_t>(s0)][(bsh + (6u << s0)) >> (s0 + 1)];
                if (contig && sub > 1u) {
                    gf8_r8_inv_loop(slab + static_cast<size_t>(blk) * nbytes, sub_stride,
                                    static_cast<size_t>(sub) * nbytes,
                                    w2, w1_0, w1_1, w0_0, w0_1, w0_2, w0_3);
                } else {
                    for (uint32_t i = 0; i < sub; ++i) {
                        gf8_r8_inv_loop(slab + static_cast<size_t>(blk + i) * stride, sub_stride,
                                        nbytes, w2, w1_0, w1_1, w0_0, w0_1, w0_2, w0_3);
                    }
                }
            }
        } else if (groups[g].width == 2) {
            if (s0 < 0 || s0 > 6) break;
            const uint32_t sub = 1u << s0;
            const uint32_t step = sub << 2;
            const size_t sub_stride = static_cast<size_t>(sub) * stride;
            const uint8_t om = ctx.f4_omega[static_cast<size_t>(s0)];
            for (uint32_t blk = 0; blk < size; blk += step) {
                const uint32_t bsh = shift + blk;
                const uint8_t w_hi = ctx.tw[static_cast<size_t>(s0 + 1)][bsh >> (s0 + 2)];
                const uint8_t w0 = ctx.tw[static_cast<size_t>(s0)][bsh >> (s0 + 1)];
                const uint8_t w1 = ctx.tw[static_cast<size_t>(s0)][(bsh + (2u << s0)) >> (s0 + 1)];
                if (contig && sub > 1u) {
                    if (rad == kR2ARadix4_DecoupledF4 && om != 0u) {
                        gf8_r4_decoupled_f4_inv_loop(slab + static_cast<size_t>(blk) * nbytes,
                                                     sub_stride, static_cast<size_t>(sub) * nbytes,
                                                     w0, om, opts.prefetch_distance);
                    } else {
                        gf8_r4_cantor_inv_loop(slab + static_cast<size_t>(blk) * nbytes,
                                               sub_stride, static_cast<size_t>(sub) * nbytes,
                                               w_hi, w0, w1, opts.prefetch_distance);
                    }
                } else {
                    for (uint32_t i = 0; i < sub; ++i) {
                        if (rad == kR2ARadix4_DecoupledF4 && om != 0u) {
                            gf8_r4_decoupled_f4_inv_loop(slab + static_cast<size_t>(blk + i) * stride,
                                                         sub_stride, nbytes, w0, om, opts.prefetch_distance);
                        } else {
                            gf8_r4_cantor_inv_loop(slab + static_cast<size_t>(blk + i) * stride,
                                                   sub_stride, nbytes, w_hi, w0, w1, opts.prefetch_distance);
                        }
                    }
                }
            }
        } else {
            run_stage_r2_inv(s0);
        }
    }
}

}  // namespace

void gf8_lch_fft_slab(const LchGF8Context& ctx, uint8_t* slab, size_t stride, size_t nbytes,
                      uint32_t shift, uint32_t size, const LchKernelOpts& opts,
                      uint32_t input_limit, uint32_t output_limit) noexcept {
    if (size <= 1u || nbytes == 0u) return;
    const int log_size = static_cast<int>(ctz_u32(size));
    gf8_lch_fft_rec(ctx, slab, stride, nbytes, shift, log_size, opts, input_limit, output_limit);
}

void gf8_lch_ifft_slab(const LchGF8Context& ctx, uint8_t* slab, size_t stride, size_t nbytes,
                       uint32_t shift, uint32_t size, const LchKernelOpts& opts,
                       uint32_t input_limit) noexcept {
    if (size <= 1u || nbytes == 0u) return;
    const int log_size = static_cast<int>(ctz_u32(size));
    gf8_lch_ifft_rec(ctx, slab, stride, nbytes, shift, log_size, opts, input_limit);
}

namespace {

CHEETAH_NOINLINE void gf8_xor_multi_row_avx2(uint8_t* __restrict dst,
                                              const uint8_t* const* __restrict srcs,
                                              uint32_t cnt,
                                              size_t nbytes) noexcept {
    size_t off = 0;
    for (; off + 64u <= nbytes; off += 64u) {
        __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[0] + off));
        __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[0] + off + 32));
        for (uint32_t m = 1u; m < cnt; ++m) {
            a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[m] + off)));
            a1 = _mm256_xor_si256(a1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[m] + off + 32)));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), a0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 32), a1);
    }
    for (; off + 32u <= nbytes; off += 32u) {
        __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[0] + off));
        for (uint32_t m = 1u; m < cnt; ++m) {
            a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[m] + off)));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), a0);
    }
}

CHEETAH_NOINLINE void gf8_mac_multi_row_avx2(uint8_t* __restrict dst,
                                              const uint8_t* const* __restrict srcs,
                                              const uint8_t* __restrict coefs,
                                              uint32_t cnt,
                                              size_t nbytes) noexcept {
    size_t off = 0;
    for (; off + 64u <= nbytes; off += 64u) {
        __m256i a0 = _mm256_setzero_si256();
        __m256i a1 = _mm256_setzero_si256();
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t m = 0u; m < cnt; ++m) {
            const uint8_t c = coefs[m];
            const __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[m] + off));
            const __m256i s1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[m] + off + 32));
            if (c == 1u) {
                a0 = _mm256_xor_si256(a0, s0);
                a1 = _mm256_xor_si256(a1, s1);
            } else {
                const __m256i vc = gf256_broadcast_u8(c);
                a0 = _mm256_xor_si256(a0, _mm256_gf2p8mul_epi8(s0, vc));
                a1 = _mm256_xor_si256(a1, _mm256_gf2p8mul_epi8(s1, vc));
            }
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), a0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 32), a1);
    }
    for (; off + 32u <= nbytes; off += 32u) {
        __m256i a0 = _mm256_setzero_si256();
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t m = 0u; m < cnt; ++m) {
            const uint8_t c = coefs[m];
            const __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[m] + off));
            if (c == 1u) {
                a0 = _mm256_xor_si256(a0, s0);
            } else {
                a0 = _mm256_xor_si256(a0, _mm256_gf2p8mul_epi8(s0, gf256_broadcast_u8(c)));
            }
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), a0);
    }
}

}  // namespace

void gf8_lch_formal_deriv_slab(const LchGF8Context& ctx, uint8_t* __restrict dst,
                               const uint8_t* __restrict src, size_t stride, size_t nbytes,
                               uint32_t size, const uint8_t* __restrict extra_xor_src) noexcept {
    if (size == 0u || nbytes == 0u) return;
    const int log_size = static_cast<int>(ctz_u32(size));
    bool all_unit = true;
    for (int j = 0; j < log_size; ++j) {
        const uint8_t cb = ctx.c_bar[static_cast<size_t>(j)];
        if (cb != 0u && cb != 1u) { all_unit = false; break; }
    }
    const uint8_t* srcs[10];
    uint8_t coefs[10];
    for (uint32_t ip = 0; ip < size; ++ip) {
        uint32_t cnt = 0;
        for (int j = 0; j < log_size; ++j) {
            const uint32_t bit = 1u << j;
            if ((ip & bit) == 0u) {
                const uint8_t cb = ctx.c_bar[static_cast<size_t>(j)];
                if (cb != 0u) {
                    srcs[cnt] = src + static_cast<size_t>(ip | bit) * stride;
                    coefs[cnt] = cb;
                    ++cnt;
                }
            }
        }
        if (extra_xor_src != nullptr) {
            srcs[cnt] = extra_xor_src + static_cast<size_t>(ip) * stride;
            coefs[cnt] = 1u;
            ++cnt;
        }
        uint8_t* drow = dst + static_cast<size_t>(ip) * stride;
        if (cnt == 0u) {
            std::memset(drow, 0, nbytes);
        } else if (all_unit) {
            gf8_xor_multi_row_avx2(drow, srcs, cnt, nbytes);
        } else {
            gf8_mac_multi_row_avx2(drow, srcs, coefs, cnt, nbytes);
        }
    }
}

// ============================================================================
// Zero-Mul AVX2 Binomial Taylor & Monomial <-> Cantor Conversions
// ============================================================================

namespace {

// Out-of-line sub-32B scalar XOR tail (prevents auto-vectorization bloat in hot AVX2 callers)
CHEETAH_NOINLINE_NOVEC void gf8_xor_tail_scalar(uint8_t* __restrict dst,
                                                const uint8_t* __restrict src,
                                                size_t nbytes) noexcept {
    for (size_t off = 0u; off < nbytes; ++off) {
        dst[off] = static_cast<uint8_t>(dst[off] ^ src[off]);
    }
}

// Tail-safe inline AVX2 XOR (handles 128B -> 32B hot path + out-of-line sub-32B scalar tail!)
CHEETAH_FORCE_INLINE void gf8_xor_inline_avx2(uint8_t* __restrict dst,
                                              const uint8_t* __restrict src,
                                              size_t nbytes) noexcept {
    size_t off = 0;
    for (; off + 128u <= nbytes; off += 128u) {
        __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off));
        __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off + 32));
        __m256i d2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off + 64));
        __m256i d3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off + 96));
        d0 = _mm256_xor_si256(d0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off)));
        d1 = _mm256_xor_si256(d1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off + 32)));
        d2 = _mm256_xor_si256(d2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off + 64)));
        d3 = _mm256_xor_si256(d3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off + 96)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), d0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 32), d1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 64), d2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 96), d3);
    }
    for (; off + 32u <= nbytes; off += 32u) {
        const __m256i d = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off));
        const __m256i s = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), _mm256_xor_si256(d, s));
    }
    if (off < nbytes) [[unlikely]] {
        gf8_xor_tail_scalar(dst + off, src + off, nbytes - off);
    }
}

// Contiguous 2-block binomial Taylor expand (ONLY called when stride == nbytes && shift_deg >= 2!)
CHEETAH_NOINLINE void taylor_expand_contig_avx2(uint8_t* slab, size_t nbytes,
                                                size_t n, size_t shift_deg) noexcept {
    if (n <= shift_deg) return;
    const size_t half = n >> 1;
    const size_t step = half / shift_deg;
    gf8_xor_avx2(slab + half * nbytes, slab + (n - step) * nbytes, step * nbytes);
    gf8_xor_avx2(slab + step * nbytes, slab + half * nbytes, (half - step) * nbytes);
    taylor_expand_contig_avx2(slab, nbytes, half, shift_deg);
    taylor_expand_contig_avx2(slab + half * nbytes, nbytes, half, shift_deg);
}

CHEETAH_NOINLINE void taylor_unexpand_contig_avx2(uint8_t* slab, size_t nbytes,
                                                  size_t n, size_t shift_deg) noexcept {
    if (n <= shift_deg) return;
    const size_t half = n >> 1;
    const size_t step = half / shift_deg;
    taylor_unexpand_contig_avx2(slab, nbytes, half, shift_deg);
    taylor_unexpand_contig_avx2(slab + half * nbytes, nbytes, half, shift_deg);
    gf8_xor_avx2(slab + step * nbytes, slab + half * nbytes, (half - step) * nbytes);
    gf8_xor_avx2(slab + half * nbytes, slab + (n - step) * nbytes, step * nbytes);
}

}  // namespace

void taylor_expand_binomial_avx2(uint8_t* slab, size_t stride, size_t nbytes,
                                 size_t n, size_t shift_deg) noexcept {
    if (n <= shift_deg || nbytes == 0u) return;
    if (stride == nbytes && shift_deg >= 2u && (n & (n - 1u)) == 0u && ((n >> 1) % shift_deg) == 0u) {
        taylor_expand_contig_avx2(slab, nbytes, n, shift_deg);
        return;
    }
    const size_t half = n >> 1;
    const size_t step = half / shift_deg;
    for (size_t k = n; k > half; --k) {
        const size_t idx = k - 1u;
        gf8_xor_avx2(slab + (idx - half + step) * stride, slab + idx * stride, nbytes);
    }
    taylor_expand_binomial_avx2(slab, stride, nbytes, half, shift_deg);
    taylor_expand_binomial_avx2(slab + half * stride, stride, nbytes, half, shift_deg);
}

void taylor_unexpand_binomial_avx2(uint8_t* slab, size_t stride, size_t nbytes,
                                   size_t n, size_t shift_deg) noexcept {
    if (n <= shift_deg || nbytes == 0u) return;
    if (stride == nbytes && shift_deg >= 2u && (n & (n - 1u)) == 0u && ((n >> 1) % shift_deg) == 0u) {
        taylor_unexpand_contig_avx2(slab, nbytes, n, shift_deg);
        return;
    }
    const size_t half = n >> 1;
    const size_t step = half / shift_deg;
    taylor_unexpand_binomial_avx2(slab, stride, nbytes, half, shift_deg);
    taylor_unexpand_binomial_avx2(slab + half * stride, stride, nbytes, half, shift_deg);
    for (size_t k = half; k < n; ++k) {
        gf8_xor_avx2(slab + (k - half + step) * stride, slab + k * stride, nbytes);
    }
}

namespace {

// Out-of-line sub-32B scalar tails for m2c/c2m batches (keeps hot AVX2 loops compact & spill-free!)
CHEETAH_NOINLINE_NOVEC void m2c_16_tail_scalar(uint8_t* slab, size_t elem_stride,
                                               size_t start_off, size_t nbytes,
                                               size_t count, size_t group_stride) noexcept {
    for (size_t gi = 0u; gi < count; ++gi) {
        uint8_t* base = slab + gi * group_stride;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
        for (size_t off = start_off; off < nbytes; ++off) {
            uint8_t b[16];
            for (size_t i = 0u; i < 16u; ++i) b[i] = base[i * elem_stride + off];
            b[9]  ^= b[15]; b[8]  ^= b[14]; b[7]  ^= b[13]; b[6]  ^= b[12];
            b[5]  ^= b[11]; b[4]  ^= b[10]; b[3]  ^= b[9];  b[2]  ^= b[8];
            b[4]  ^= b[7];  b[3]  ^= b[6];  b[2]  ^= b[5];  b[1]  ^= b[4];
            b[12] ^= b[15]; b[11] ^= b[14]; b[10] ^= b[13]; b[9]  ^= b[12];
            b[2]  ^= b[3];  b[1]  ^= b[2];  b[6]  ^= b[7];  b[5]  ^= b[6];
            b[10] ^= b[11]; b[9]  ^= b[10]; b[14] ^= b[15]; b[13] ^= b[14];
            b[8]  ^= b[12]; b[4]  ^= b[8];  b[9]  ^= b[13]; b[5]  ^= b[9];
            b[10] ^= b[14]; b[6]  ^= b[10]; b[11] ^= b[15]; b[7]  ^= b[11];
            for (size_t i = 0u; i < 16u; ++i) base[i * elem_stride + off] = b[i];
        }
    }
}

CHEETAH_NOINLINE_NOVEC void c2m_16_tail_scalar(uint8_t* slab, size_t elem_stride,
                                               size_t start_off, size_t nbytes,
                                               size_t count, size_t group_stride) noexcept {
    for (size_t gi = 0u; gi < count; ++gi) {
        uint8_t* base = slab + gi * group_stride;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
        for (size_t off = start_off; off < nbytes; ++off) {
            uint8_t b[16];
            for (size_t i = 0u; i < 16u; ++i) b[i] = base[i * elem_stride + off];
            b[4]  ^= b[8];  b[8]  ^= b[12]; b[5]  ^= b[9];  b[9]  ^= b[13];
            b[6]  ^= b[10]; b[10] ^= b[14]; b[7]  ^= b[11]; b[11] ^= b[15];
            b[1]  ^= b[2];  b[2]  ^= b[3];  b[5]  ^= b[6];  b[6]  ^= b[7];
            b[9]  ^= b[10]; b[10] ^= b[11]; b[13] ^= b[14]; b[14] ^= b[15];
            b[1]  ^= b[4];  b[2]  ^= b[5];  b[3]  ^= b[6];  b[4]  ^= b[7];
            b[9]  ^= b[12]; b[10] ^= b[13]; b[11] ^= b[14]; b[12] ^= b[15];
            b[2]  ^= b[8];  b[3]  ^= b[9];  b[4]  ^= b[10]; b[5]  ^= b[11];
            b[6]  ^= b[12]; b[7]  ^= b[13]; b[8]  ^= b[14]; b[9]  ^= b[15];
            for (size_t i = 0u; i < 16u; ++i) base[i * elem_stride + off] = b[i];
        }
    }
}

CHEETAH_NOINLINE_NOVEC void m2c_8_tail_scalar(uint8_t* slab, size_t elem_stride,
                                              size_t start_off, size_t nbytes,
                                              size_t count, size_t group_stride) noexcept {
    for (size_t gi = 0u; gi < count; ++gi) {
        uint8_t* base = slab + gi * group_stride;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
        for (size_t off = start_off; off < nbytes; ++off) {
            uint8_t b[8];
            for (size_t i = 0u; i < 8u; ++i) b[i] = base[i * elem_stride + off];
            b[4] ^= b[7]; b[3] ^= b[6]; b[2] ^= b[5]; b[1] ^= b[4];
            b[2] ^= b[3]; b[1] ^= b[2]; b[6] ^= b[7]; b[5] ^= b[6];
            for (size_t i = 0u; i < 8u; ++i) base[i * elem_stride + off] = b[i];
        }
    }
}

CHEETAH_NOINLINE_NOVEC void c2m_8_tail_scalar(uint8_t* slab, size_t elem_stride,
                                              size_t start_off, size_t nbytes,
                                              size_t count, size_t group_stride) noexcept {
    for (size_t gi = 0u; gi < count; ++gi) {
        uint8_t* base = slab + gi * group_stride;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
        for (size_t off = start_off; off < nbytes; ++off) {
            uint8_t b[8];
            for (size_t i = 0u; i < 8u; ++i) b[i] = base[i * elem_stride + off];
            b[1] ^= b[2]; b[2] ^= b[3]; b[5] ^= b[6]; b[6] ^= b[7];
            b[1] ^= b[4]; b[2] ^= b[5]; b[3] ^= b[6]; b[4] ^= b[7];
            for (size_t i = 0u; i < 8u; ++i) base[i * elem_stride + off] = b[i];
        }
    }
}

CHEETAH_NOINLINE_NOVEC void m2c_4_tail_scalar(uint8_t* slab, size_t elem_stride,
                                              size_t start_off, size_t nbytes,
                                              size_t count, size_t group_stride) noexcept {
    for (size_t gi = 0u; gi < count; ++gi) {
        uint8_t* base = slab + gi * group_stride;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
        for (size_t off = start_off; off < nbytes; ++off) {
            uint8_t r1 = base[1u * elem_stride + off];
            uint8_t r2 = base[2u * elem_stride + off];
            const uint8_t r3 = base[3u * elem_stride + off];
            r2 ^= r3; r1 ^= r2;
            base[1u * elem_stride + off] = r1;
            base[2u * elem_stride + off] = r2;
        }
    }
}

CHEETAH_NOINLINE_NOVEC void c2m_4_tail_scalar(uint8_t* slab, size_t elem_stride,
                                              size_t start_off, size_t nbytes,
                                              size_t count, size_t group_stride) noexcept {
    for (size_t gi = 0u; gi < count; ++gi) {
        uint8_t* base = slab + gi * group_stride;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
        for (size_t off = start_off; off < nbytes; ++off) {
            uint8_t r1 = base[1u * elem_stride + off];
            uint8_t r2 = base[2u * elem_stride + off];
            const uint8_t r3 = base[3u * elem_stride + off];
            r1 ^= r2; r2 ^= r3;
            base[1u * elem_stride + off] = r1;
            base[2u * elem_stride + off] = r2;
        }
    }
}

// Batched register-resident 16-entry Monomial -> Cantor (ALL 16 rows in ymm0..ymm15, 32 vpxor, 0 spills!)
// Replaces 16 separate NOINLINE calls with 1 tight batched call!
CHEETAH_NOINLINE void m2c_16_batch_avx2(uint8_t* slab, size_t elem_stride, size_t nbytes,
                                        size_t count, size_t group_stride) noexcept {
#if defined(__clang__)
    alignas(32) volatile uint8_t fp_anchor = 0u;
    (void)fp_anchor;
#endif
    for (size_t gi = 0u; gi < count; ++gi) {
        uint8_t* base = slab + gi * group_stride;
        for (size_t off = 0; off + 32u <= nbytes; off += 32u) {
            __m256i r0  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 0u  * elem_stride + off));
            __m256i r1  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 1u  * elem_stride + off));
            __m256i r2  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 2u  * elem_stride + off));
            __m256i r3  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 3u  * elem_stride + off));
            __m256i r4  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 4u  * elem_stride + off));
            __m256i r5  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 5u  * elem_stride + off));
            __m256i r6  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 6u  * elem_stride + off));
            __m256i r7  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 7u  * elem_stride + off));
            __m256i r8  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 8u  * elem_stride + off));
            __m256i r9  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 9u  * elem_stride + off));
            __m256i r10 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 10u * elem_stride + off));
            __m256i r11 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 11u * elem_stride + off));
            __m256i r12 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 12u * elem_stride + off));
            __m256i r13 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 13u * elem_stride + off));
            __m256i r14 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 14u * elem_stride + off));
            __m256i r15 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 15u * elem_stride + off));

            // 1. taylor_expand_binomial(16, 4)
            r9  = _mm256_xor_si256(r9,  r15);
            r8  = _mm256_xor_si256(r8,  r14);
            r7  = _mm256_xor_si256(r7,  r13);
            r6  = _mm256_xor_si256(r6,  r12);
            r5  = _mm256_xor_si256(r5,  r11);
            r4  = _mm256_xor_si256(r4,  r10);
            r3  = _mm256_xor_si256(r3,  r9);
            r2  = _mm256_xor_si256(r2,  r8);
            r4  = _mm256_xor_si256(r4,  r7);
            r3  = _mm256_xor_si256(r3,  r6);
            r2  = _mm256_xor_si256(r2,  r5);
            r1  = _mm256_xor_si256(r1,  r4);
            r12 = _mm256_xor_si256(r12, r15);
            r11 = _mm256_xor_si256(r11, r14);
            r10 = _mm256_xor_si256(r10, r13);
            r9  = _mm256_xor_si256(r9,  r12);

            // 2. 4 rows of m2c(4)
            r2  = _mm256_xor_si256(r2,  r3);  r1  = _mm256_xor_si256(r1,  r2);
            r6  = _mm256_xor_si256(r6,  r7);  r5  = _mm256_xor_si256(r5,  r6);
            r10 = _mm256_xor_si256(r10, r11); r9  = _mm256_xor_si256(r9,  r10);
            r14 = _mm256_xor_si256(r14, r15); r13 = _mm256_xor_si256(r13, r14);

            // 3. 4 columns of m2c(4)
            r8  = _mm256_xor_si256(r8,  r12); r4  = _mm256_xor_si256(r4,  r8);
            r9  = _mm256_xor_si256(r9,  r13); r5  = _mm256_xor_si256(r5,  r9);
            r10 = _mm256_xor_si256(r10, r14); r6  = _mm256_xor_si256(r6,  r10);
            r11 = _mm256_xor_si256(r11, r15); r7  = _mm256_xor_si256(r7,  r11);

            _mm256_storeu_si256(reinterpret_cast<__m256i*>(base + 0u  * elem_stride + off), r0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(base + 1u  * elem_stride + off), r1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(base + 2u  * elem_stride + off), r2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(base + 3u  * elem_stride + off), r3);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(base + 4u  * elem_stride + off), r4);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(base + 5u  * elem_stride + off), r5);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(base + 6u  * elem_stride + off), r6);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(base + 7u  * elem_stride + off), r7);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(base + 8u  * elem_stride + off), r8);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(base + 9u  * elem_stride + off), r9);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(base + 10u * elem_stride + off), r10);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(base + 11u * elem_stride + off), r11);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(base + 12u * elem_stride + off), r12);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(base + 13u * elem_stride + off), r13);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(base + 14u * elem_stride + off), r14);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(base + 15u * elem_stride + off), r15);
        }
    }
}

CHEETAH_NOINLINE void c2m_16_batch_avx2(uint8_t* slab, size_t elem_stride, size_t nbytes,
                                        size_t count, size_t group_stride) noexcept {
#if defined(__clang__)
    alignas(32) volatile uint8_t fp_anchor = 0u;
    (void)fp_anchor;
#endif
    for (size_t gi = 0u; gi < count; ++gi) {
        uint8_t* base = slab + gi * group_stride;
        for (size_t off = 0; off + 32u <= nbytes; off += 32u) {
            __m256i r0  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 0u  * elem_stride + off));
            __m256i r1  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 1u  * elem_stride + off));
            __m256i r2  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 2u  * elem_stride + off));
            __m256i r3  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 3u  * elem_stride + off));
            __m256i r4  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 4u  * elem_stride + off));
            __m256i r5  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 5u  * elem_stride + off));
            __m256i r6  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 6u  * elem_stride + off));
            __m256i r7  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 7u  * elem_stride + off));
            __m256i r8  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 8u  * elem_stride + off));
            __m256i r9  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 9u  * elem_stride + off));
            __m256i r10 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 10u * elem_stride + off));
            __m256i r11 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 11u * elem_stride + off));
            __m256i r12 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 12u * elem_stride + off));
            __m256i r13 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 13u * elem_stride + off));
            __m256i r14 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 14u * elem_stride + off));
            __m256i r15 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 15u * elem_stride + off));

            // 1. 4 columns of c2m(4)
            r4  = _mm256_xor_si256(r4,  r8);  r8  = _mm256_xor_si256(r8,  r12);
            r5  = _mm256_xor_si256(r5,  r9);  r9  = _mm256_xor_si256(r9,  r13);
            r6  = _mm256_xor_si256(r6,  r10); r10 = _mm256_xor_si256(r10, r14);
            r7  = _mm256_xor_si256(r7,  r11); r11 = _mm256_xor_si256(r11, r15);

            // 2. 4 rows of c2m(4)
            r1  = _mm256_xor_si256(r1,  r2);  r2  = _mm256_xor_si256(r2,  r3);
            r5  = _mm256_xor_si256(r5,  r6);  r6  = _mm256_xor_si256(r6,  r7);
            r9  = _mm256_xor_si256(r9,  r10); r10 = _mm256_xor_si256(r10, r11);
            r13 = _mm256_xor_si256(r13, r14); r14 = _mm256_xor_si256(r14, r15);

            // 3. taylor_unexpand_binomial(16, 4)
            r1  = _mm256_xor_si256(r1,  r4);
            r2  = _mm256_xor_si256(r2,  r5);
            r3  = _mm256_xor_si256(r3,  r6);
            r4  = _mm256_xor_si256(r4,  r7);
            r9  = _mm256_xor_si256(r9,  r12);
            r10 = _mm256_xor_si256(r10, r13);
            r11 = _mm256_xor_si256(r11, r14);
            r12 = _mm256_xor_si256(r12, r15);
            r2  = _mm256_xor_si256(r2,  r8);
            r3  = _mm256_xor_si256(r3,  r9);
            r4  = _mm256_xor_si256(r4,  r10);
            r5  = _mm256_xor_si256(r5,  r11);
            r6  = _mm256_xor_si256(r6,  r12);
            r7  = _mm256_xor_si256(r7,  r13);
            r8  = _mm256_xor_si256(r8,  r14);
            r9  = _mm256_xor_si256(r9,  r15);

            _mm256_storeu_si256(reinterpret_cast<__m256i*>(base + 0u  * elem_stride + off), r0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(base + 1u  * elem_stride + off), r1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(base + 2u  * elem_stride + off), r2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(base + 3u  * elem_stride + off), r3);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(base + 4u  * elem_stride + off), r4);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(base + 5u  * elem_stride + off), r5);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(base + 6u  * elem_stride + off), r6);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(base + 7u  * elem_stride + off), r7);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(base + 8u  * elem_stride + off), r8);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(base + 9u  * elem_stride + off), r9);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(base + 10u * elem_stride + off), r10);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(base + 11u * elem_stride + off), r11);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(base + 12u * elem_stride + off), r12);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(base + 13u * elem_stride + off), r13);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(base + 14u * elem_stride + off), r14);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(base + 15u * elem_stride + off), r15);
        }
    }
}

CHEETAH_NOINLINE void m2c_8_batch_avx2(uint8_t* slab, size_t elem_stride, size_t nbytes,
                                       size_t count, size_t group_stride) noexcept {
#if defined(__clang__)
    alignas(32) volatile uint8_t fp_anchor = 0u;
    (void)fp_anchor;
#endif
    for (size_t gi = 0u; gi < count; ++gi) {
        uint8_t* base = slab + gi * group_stride;
        for (size_t off = 0; off + 32u <= nbytes; off += 32u) {
            __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 0u * elem_stride + off));
            __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 1u * elem_stride + off));
            __m256i r2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 2u * elem_stride + off));
            __m256i r3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 3u * elem_stride + off));
            __m256i r4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 4u * elem_stride + off));
            __m256i r5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 5u * elem_stride + off));
            __m256i r6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 6u * elem_stride + off));
            __m256i r7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 7u * elem_stride + off));
            r4 = _mm256_xor_si256(r4, r7);
            r3 = _mm256_xor_si256(r3, r6);
            r2 = _mm256_xor_si256(r2, r5);
            r1 = _mm256_xor_si256(r1, r4);
            r2 = _mm256_xor_si256(r2, r3); r1 = _mm256_xor_si256(r1, r2);
            r6 = _mm256_xor_si256(r6, r7); r5 = _mm256_xor_si256(r5, r6);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(base + 0u * elem_stride + off), r0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(base + 1u * elem_stride + off), r1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(base + 2u * elem_stride + off), r2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(base + 3u * elem_stride + off), r3);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(base + 4u * elem_stride + off), r4);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(base + 5u * elem_stride + off), r5);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(base + 6u * elem_stride + off), r6);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(base + 7u * elem_stride + off), r7);
        }
    }
}

CHEETAH_NOINLINE void c2m_8_batch_avx2(uint8_t* slab, size_t elem_stride, size_t nbytes,
                                       size_t count, size_t group_stride) noexcept {
#if defined(__clang__)
    alignas(32) volatile uint8_t fp_anchor = 0u;
    (void)fp_anchor;
#endif
    for (size_t gi = 0u; gi < count; ++gi) {
        uint8_t* base = slab + gi * group_stride;
        for (size_t off = 0; off + 32u <= nbytes; off += 32u) {
            __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 0u * elem_stride + off));
            __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 1u * elem_stride + off));
            __m256i r2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 2u * elem_stride + off));
            __m256i r3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 3u * elem_stride + off));
            __m256i r4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 4u * elem_stride + off));
            __m256i r5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 5u * elem_stride + off));
            __m256i r6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 6u * elem_stride + off));
            __m256i r7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 7u * elem_stride + off));
            r1 = _mm256_xor_si256(r1, r2); r2 = _mm256_xor_si256(r2, r3);
            r5 = _mm256_xor_si256(r5, r6); r6 = _mm256_xor_si256(r6, r7);
            r1 = _mm256_xor_si256(r1, r4);
            r2 = _mm256_xor_si256(r2, r5);
            r3 = _mm256_xor_si256(r3, r6);
            r4 = _mm256_xor_si256(r4, r7);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(base + 0u * elem_stride + off), r0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(base + 1u * elem_stride + off), r1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(base + 2u * elem_stride + off), r2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(base + 3u * elem_stride + off), r3);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(base + 4u * elem_stride + off), r4);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(base + 5u * elem_stride + off), r5);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(base + 6u * elem_stride + off), r6);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(base + 7u * elem_stride + off), r7);
        }
    }
}

CHEETAH_NOINLINE void m2c_4_batch_avx2(uint8_t* slab, size_t elem_stride, size_t nbytes,
                                       size_t count, size_t group_stride) noexcept {
#if defined(__clang__)
    alignas(32) volatile uint8_t fp_anchor = 0u;
    (void)fp_anchor;
#endif
    for (size_t gi = 0u; gi < count; ++gi) {
        uint8_t* base = slab + gi * group_stride;
        for (size_t off = 0; off + 32u <= nbytes; off += 32u) {
            __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 1u * elem_stride + off));
            __m256i r2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 2u * elem_stride + off));
            const __m256i r3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 3u * elem_stride + off));
            r2 = _mm256_xor_si256(r2, r3);
            r1 = _mm256_xor_si256(r1, r2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(base + 1u * elem_stride + off), r1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(base + 2u * elem_stride + off), r2);
        }
    }
}

CHEETAH_NOINLINE void c2m_4_batch_avx2(uint8_t* slab, size_t elem_stride, size_t nbytes,
                                       size_t count, size_t group_stride) noexcept {
#if defined(__clang__)
    alignas(32) volatile uint8_t fp_anchor = 0u;
    (void)fp_anchor;
#endif
    for (size_t gi = 0u; gi < count; ++gi) {
        uint8_t* base = slab + gi * group_stride;
        for (size_t off = 0; off + 32u <= nbytes; off += 32u) {
            __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 1u * elem_stride + off));
            __m256i r2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 2u * elem_stride + off));
            const __m256i r3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 3u * elem_stride + off));
            r1 = _mm256_xor_si256(r1, r2);
            r2 = _mm256_xor_si256(r2, r3);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(base + 1u * elem_stride + off), r1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(base + 2u * elem_stride + off), r2);
        }
    }
}

}  // namespace

void monomial_to_cantor_gf256_avx2(uint8_t* slab, size_t stride, size_t nbytes, size_t n) noexcept {
    if (n <= 2u || nbytes == 0u) return;
    const size_t n32 = nbytes & ~size_t(31u);
    const bool has_tail = (n32 < nbytes);
    if (n == 4u) {
        if (n32 > 0u) m2c_4_batch_avx2(slab, stride, n32, 1u, 0u);
        if (has_tail) [[unlikely]] m2c_4_tail_scalar(slab, stride, n32, nbytes, 1u, 0u);
        return;
    }
    if (n == 8u) {
        if (n32 > 0u) m2c_8_batch_avx2(slab, stride, n32, 1u, 0u);
        if (has_tail) [[unlikely]] m2c_8_tail_scalar(slab, stride, n32, nbytes, 1u, 0u);
        return;
    }
    if (n == 16u) {
        if (n32 > 0u) m2c_16_batch_avx2(slab, stride, n32, 1u, 0u);
        if (has_tail) [[unlikely]] m2c_16_tail_scalar(slab, stride, n32, nbytes, 1u, 0u);
        return;
    }
    assert(n == 32u || n == 64u || n == 128u || n == 256u);
    const size_t M = n / 16u;
    const size_t col_stride = 16u * stride;
    taylor_expand_binomial_avx2(slab, stride, nbytes, n, 16u);
    if (n32 > 0u) {
        m2c_16_batch_avx2(slab, stride, n32, M, col_stride);
        if (M == 16u) m2c_16_batch_avx2(slab, col_stride, n32, 16u, stride);
        else if (M == 8u) m2c_8_batch_avx2(slab, col_stride, n32, 16u, stride);
        else if (M == 4u) m2c_4_batch_avx2(slab, col_stride, n32, 16u, stride);
    }
    if (has_tail) [[unlikely]] {
        m2c_16_tail_scalar(slab, stride, n32, nbytes, M, col_stride);
        if (M == 16u) m2c_16_tail_scalar(slab, col_stride, n32, nbytes, 16u, stride);
        else if (M == 8u) m2c_8_tail_scalar(slab, col_stride, n32, nbytes, 16u, stride);
        else if (M == 4u) m2c_4_tail_scalar(slab, col_stride, n32, nbytes, 16u, stride);
    }
}

void cantor_to_monomial_gf256_avx2(uint8_t* slab, size_t stride, size_t nbytes, size_t n) noexcept {
    if (n <= 2u || nbytes == 0u) return;
    const size_t n32 = nbytes & ~size_t(31u);
    const bool has_tail = (n32 < nbytes);
    if (n == 4u) {
        if (n32 > 0u) c2m_4_batch_avx2(slab, stride, n32, 1u, 0u);
        if (has_tail) [[unlikely]] c2m_4_tail_scalar(slab, stride, n32, nbytes, 1u, 0u);
        return;
    }
    if (n == 8u) {
        if (n32 > 0u) c2m_8_batch_avx2(slab, stride, n32, 1u, 0u);
        if (has_tail) [[unlikely]] c2m_8_tail_scalar(slab, stride, n32, nbytes, 1u, 0u);
        return;
    }
    if (n == 16u) {
        if (n32 > 0u) c2m_16_batch_avx2(slab, stride, n32, 1u, 0u);
        if (has_tail) [[unlikely]] c2m_16_tail_scalar(slab, stride, n32, nbytes, 1u, 0u);
        return;
    }
    assert(n == 32u || n == 64u || n == 128u || n == 256u);
    const size_t M = n / 16u;
    const size_t col_stride = 16u * stride;
    if (n32 > 0u) {
        if (M == 16u) c2m_16_batch_avx2(slab, col_stride, n32, 16u, stride);
        else if (M == 8u) c2m_8_batch_avx2(slab, col_stride, n32, 16u, stride);
        else if (M == 4u) c2m_4_batch_avx2(slab, col_stride, n32, 16u, stride);
        c2m_16_batch_avx2(slab, stride, n32, M, col_stride);
    }
    if (has_tail) [[unlikely]] {
        if (M == 16u) c2m_16_tail_scalar(slab, col_stride, n32, nbytes, 16u, stride);
        else if (M == 8u) c2m_8_tail_scalar(slab, col_stride, n32, nbytes, 16u, stride);
        else if (M == 4u) c2m_4_tail_scalar(slab, col_stride, n32, nbytes, 16u, stride);
        c2m_16_tail_scalar(slab, stride, n32, nbytes, M, col_stride);
    }
    taylor_unexpand_binomial_avx2(slab, stride, nbytes, n, 16u);
}

void m2c_16x16_grid_256_avx2(uint8_t* slab, size_t stride, size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    const size_t n32 = nbytes & ~size_t(31u);
    const size_t col_stride = 16u * stride;
    if (n32 > 0u) {
        m2c_16_batch_avx2(slab, stride, n32, 16u, col_stride);
        m2c_16_batch_avx2(slab, col_stride, n32, 16u, stride);
    }
    if (n32 < nbytes) [[unlikely]] {
        m2c_16_tail_scalar(slab, stride, n32, nbytes, 16u, col_stride);
        m2c_16_tail_scalar(slab, col_stride, n32, nbytes, 16u, stride);
    }
}

void c2m_16x16_grid_256_avx2(uint8_t* slab, size_t stride, size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    const size_t n32 = nbytes & ~size_t(31u);
    const size_t col_stride = 16u * stride;
    if (n32 > 0u) {
        c2m_16_batch_avx2(slab, col_stride, n32, 16u, stride);
        c2m_16_batch_avx2(slab, stride, n32, 16u, col_stride);
    }
    if (n32 < nbytes) [[unlikely]] {
        c2m_16_tail_scalar(slab, col_stride, n32, nbytes, 16u, stride);
        c2m_16_tail_scalar(slab, stride, n32, nbytes, 16u, col_stride);
    }
}

// ============================================================================
// Vector Scaling, XOR, Rem<->Point, Fold/Unfold, Planar GF(2^16) & GF(2^32) Ops
// ============================================================================

CHEETAH_NOINLINE void gf8_xor_avx2(uint8_t* __restrict dst, const uint8_t* __restrict src,
                                    size_t nbytes) noexcept {
    gf8_xor_inline_avx2(dst, src, nbytes);
}

CHEETAH_NOINLINE void gf8_scale_avx2(uint8_t* dst, const uint8_t* src,
                                      size_t nbytes, uint8_t c) noexcept {
    if (c == 0u) { std::memset(dst, 0, nbytes); return; }
    if (c == 1u) { if (dst != src) std::memcpy(dst, src, nbytes); return; }
    const __m256i vc = gf256_broadcast_u8(c);
    size_t off = 0;
    for (; off + 128u <= nbytes; off += 128u) {
        const __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off));
        const __m256i s1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off + 32));
        const __m256i s2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off + 64));
        const __m256i s3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off + 96));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), _mm256_gf2p8mul_epi8(s0, vc));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 32), _mm256_gf2p8mul_epi8(s1, vc));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 64), _mm256_gf2p8mul_epi8(s2, vc));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 96), _mm256_gf2p8mul_epi8(s3, vc));
    }
    for (; off + 32u <= nbytes; off += 32u) {
        const __m256i s = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), _mm256_gf2p8mul_epi8(s, vc));
    }
}

CHEETAH_NOINLINE void gf8_xor_scale_acc_avx2(uint8_t* __restrict dst, const uint8_t* __restrict src,
                                              size_t nbytes, uint8_t c) noexcept {
    if (c == 0u) return;
    if (c == 1u) { gf8_xor_avx2(dst, src, nbytes); return; }
    const __m256i vc = gf256_broadcast_u8(c);
    size_t off = 0;
    for (; off + 128u <= nbytes; off += 128u) {
        const __m256i s0 = _mm256_gf2p8mul_epi8(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off)), vc);
        const __m256i s1 = _mm256_gf2p8mul_epi8(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off + 32)), vc);
        const __m256i s2 = _mm256_gf2p8mul_epi8(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off + 64)), vc);
        const __m256i s3 = _mm256_gf2p8mul_epi8(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off + 96)), vc);
        const __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off));
        const __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off + 32));
        const __m256i d2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off + 64));
        const __m256i d3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off + 96));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), _mm256_xor_si256(d0, s0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 32), _mm256_xor_si256(d1, s1));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 64), _mm256_xor_si256(d2, s2));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 96), _mm256_xor_si256(d3, s3));
    }
    for (; off + 32u <= nbytes; off += 32u) {
        const __m256i p = _mm256_gf2p8mul_epi8(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off)), vc);
        const __m256i d = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), _mm256_xor_si256(d, p));
    }
}

void v3b_rem_point_toggle_avx2(uint8_t* __restrict lo, const uint8_t* __restrict hi,
                               size_t nbytes, uint8_t a0_tilde) noexcept {
    gf8_xor_scale_acc_avx2(lo, hi, nbytes, a0_tilde);
}

// 4x-unrolled 1-mul Frobenius fold/unfold (13 YMM, 0 spills!)
CHEETAH_NOINLINE void frob_fold_1mul_avx2(uint8_t* __restrict out_lo, uint8_t* __restrict out_hi,
                                           const uint8_t* __restrict in_a,
                                           const uint8_t* __restrict in_b,
                                           size_t nbytes, uint8_t m0) noexcept {
    if (m0 == 0u) {
        if (out_lo != in_a) std::memcpy(out_lo, in_a, nbytes);
        if (out_hi != in_b) std::memcpy(out_hi, in_b, nbytes);
        return;
    }
    if (m0 == 1u) {
        size_t off = 0;
        for (; off + 128u <= nbytes; off += 128u) {
            const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_a + off));
            const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_a + off + 32));
            const __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_a + off + 64));
            const __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_a + off + 96));
            const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_b + off));
            const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_b + off + 32));
            const __m256i b2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_b + off + 64));
            const __m256i b3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_b + off + 96));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_lo + off), _mm256_xor_si256(a0, b0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_lo + off + 32), _mm256_xor_si256(a1, b1));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_lo + off + 64), _mm256_xor_si256(a2, b2));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_lo + off + 96), _mm256_xor_si256(a3, b3));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_hi + off), b0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_hi + off + 32), b1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_hi + off + 64), b2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_hi + off + 96), b3);
        }
        for (; off + 32u <= nbytes; off += 32u) {
            const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_a + off));
            const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_b + off));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_lo + off), _mm256_xor_si256(a, b));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_hi + off), b);
        }
        return;
    }
    const __m256i vm = gf256_broadcast_u8(m0);
    size_t off = 0;
    for (; off + 128u <= nbytes; off += 128u) {
        const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_b + off));
        const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_b + off + 32));
        const __m256i b2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_b + off + 64));
        const __m256i b3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_b + off + 96));
        const __m256i p0 = _mm256_gf2p8mul_epi8(b0, vm);
        const __m256i p1 = _mm256_gf2p8mul_epi8(b1, vm);
        const __m256i p2 = _mm256_gf2p8mul_epi8(b2, vm);
        const __m256i p3 = _mm256_gf2p8mul_epi8(b3, vm);
        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_a + off));
        const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_a + off + 32));
        const __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_a + off + 64));
        const __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_a + off + 96));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_lo + off), _mm256_xor_si256(a0, p0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_lo + off + 32), _mm256_xor_si256(a1, p1));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_lo + off + 64), _mm256_xor_si256(a2, p2));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_lo + off + 96), _mm256_xor_si256(a3, p3));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_hi + off), b0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_hi + off + 32), b1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_hi + off + 64), b2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_hi + off + 96), b3);
    }
    for (; off + 32u <= nbytes; off += 32u) {
        const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_a + off));
        const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_b + off));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_lo + off),
                            _mm256_xor_si256(a, _mm256_gf2p8mul_epi8(b, vm)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_hi + off), b);
    }
}

void frob_unfold_1mul_avx2(uint8_t* __restrict out_a, uint8_t* __restrict out_b,
                           const uint8_t* __restrict in_lo, const uint8_t* __restrict in_hi,
                           size_t nbytes, uint8_t m0) noexcept {
    // Exact involution in characteristic 2!
    frob_fold_1mul_avx2(out_a, out_b, in_lo, in_hi, nbytes, m0);
}

// ============================================================================
// Planar GF(2^16) Constant Multiply & Butterflies (All 15 TwiddleKinds, 0 Spills)
// ============================================================================

namespace {

template <TwiddleKind Kind>
CHEETAH_NOINLINE void tower_mul_planar_kind(uint8_t* dst_lo, uint8_t* dst_hi,
                                             const uint8_t* src_lo,
                                             const uint8_t* src_hi,
                                             size_t nbytes, const TowerTwiddle& tw) noexcept {
    const __m256i vk0 = gf256_broadcast_u8(tw.k0);
    const __m256i vk1 = gf256_broadcast_u8(tw.k1);
    const __m256i vk2 = gf256_broadcast_u8(tw.k2);
    for (size_t off = 0; off + 32u <= nbytes; off += 32u) {
        const PlanarVec32 a{
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_lo + off)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_hi + off))
        };
        const PlanarVec32 r = tower_mul_twiddle_vec<Kind>(a, vk0, vk1, vk2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_lo + off), r.lo);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_hi + off), r.hi);
    }
}

template <TwiddleKind Kind>
CHEETAH_NOINLINE void tower_bfly_fwd_kind(uint8_t* __restrict x_lo, uint8_t* __restrict x_hi,
                                           uint8_t* __restrict y_lo, uint8_t* __restrict y_hi,
                                           size_t nbytes, const TowerTwiddle& tw) noexcept {
    const __m256i vk0 = gf256_broadcast_u8(tw.k0);
    const __m256i vk1 = gf256_broadcast_u8(tw.k1);
    const __m256i vk2 = gf256_broadcast_u8(tw.k2);
    for (size_t off = 0; off + 32u <= nbytes; off += 32u) {
        PlanarVec32 x{
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_lo + off)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_hi + off))
        };
        PlanarVec32 y{
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y_lo + off)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y_hi + off))
        };
        tower_butterfly_fwd_vec<Kind>(x, y, vk0, vk1, vk2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(x_lo + off), x.lo);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(x_hi + off), x.hi);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(y_lo + off), y.lo);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(y_hi + off), y.hi);
    }
}

template <TwiddleKind Kind>
CHEETAH_NOINLINE void tower_bfly_inv_kind(uint8_t* __restrict x_lo, uint8_t* __restrict x_hi,
                                           uint8_t* __restrict y_lo, uint8_t* __restrict y_hi,
                                           size_t nbytes, const TowerTwiddle& tw) noexcept {
    const __m256i vk0 = gf256_broadcast_u8(tw.k0);
    const __m256i vk1 = gf256_broadcast_u8(tw.k1);
    const __m256i vk2 = gf256_broadcast_u8(tw.k2);
    for (size_t off = 0; off + 32u <= nbytes; off += 32u) {
        PlanarVec32 x{
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_lo + off)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_hi + off))
        };
        PlanarVec32 y{
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y_lo + off)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y_hi + off))
        };
        tower_butterfly_inv_vec<Kind>(x, y, vk0, vk1, vk2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(x_lo + off), x.lo);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(x_hi + off), x.hi);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(y_lo + off), y.lo);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(y_hi + off), y.hi);
    }
}

}  // namespace

void tower_mul_planar_const_avx2(uint8_t* dst_lo, uint8_t* dst_hi,
                                 const uint8_t* src_lo, const uint8_t* src_hi,
                                 size_t nbytes, const TowerTwiddle& tw) noexcept {
    switch (tw.kind) {
        case TwiddleKind::Zero:
            std::memset(dst_lo, 0, nbytes);
            std::memset(dst_hi, 0, nbytes);
            return;
        case TwiddleKind::One:
            if (dst_lo != src_lo) std::memcpy(dst_lo, src_lo, nbytes);
            if (dst_hi != src_hi) std::memcpy(dst_hi, src_hi, nbytes);
            return;
        case TwiddleKind::Subfield:
            gf8_scale_avx2(dst_lo, src_lo, nbytes, tw.k0);
            gf8_scale_avx2(dst_hi, src_hi, nbytes, tw.k0);
            return;
        case TwiddleKind::ImaginaryUnitW1:
            tower_mul_planar_kind<TwiddleKind::ImaginaryUnitW1>(dst_lo, dst_hi, src_lo, src_hi, nbytes, tw); return;
        case TwiddleKind::ImaginaryUnitK1:
            tower_mul_planar_kind<TwiddleKind::ImaginaryUnitK1>(dst_lo, dst_hi, src_lo, src_hi, nbytes, tw); return;
        case TwiddleKind::Imaginary:
            tower_mul_planar_kind<TwiddleKind::Imaginary>(dst_lo, dst_hi, src_lo, src_hi, nbytes, tw); return;
        case TwiddleKind::DiagonalUnit:
            tower_mul_planar_kind<TwiddleKind::DiagonalUnit>(dst_lo, dst_hi, src_lo, src_hi, nbytes, tw); return;
        case TwiddleKind::DiagonalUnitK1:
            tower_mul_planar_kind<TwiddleKind::DiagonalUnitK1>(dst_lo, dst_hi, src_lo, src_hi, nbytes, tw); return;
        case TwiddleKind::Diagonal:
            tower_mul_planar_kind<TwiddleKind::Diagonal>(dst_lo, dst_hi, src_lo, src_hi, nbytes, tw); return;
        case TwiddleKind::UnitK0K1:
            tower_mul_planar_kind<TwiddleKind::UnitK0K1>(dst_lo, dst_hi, src_lo, src_hi, nbytes, tw); return;
        case TwiddleKind::UnitK1K2:
            tower_mul_planar_kind<TwiddleKind::UnitK1K2>(dst_lo, dst_hi, src_lo, src_hi, nbytes, tw); return;
        case TwiddleKind::UnitK0:
            tower_mul_planar_kind<TwiddleKind::UnitK0>(dst_lo, dst_hi, src_lo, src_hi, nbytes, tw); return;
        case TwiddleKind::UnitK1:
            tower_mul_planar_kind<TwiddleKind::UnitK1>(dst_lo, dst_hi, src_lo, src_hi, nbytes, tw); return;
        case TwiddleKind::UnitK2:
            tower_mul_planar_kind<TwiddleKind::UnitK2>(dst_lo, dst_hi, src_lo, src_hi, nbytes, tw); return;
        case TwiddleKind::General:
        default:
            tower_mul_planar_kind<TwiddleKind::General>(dst_lo, dst_hi, src_lo, src_hi, nbytes, tw); return;
    }
}

void tower_butterfly_fwd_planar_avx2(uint8_t* __restrict x_lo, uint8_t* __restrict x_hi,
                                     uint8_t* __restrict y_lo, uint8_t* __restrict y_hi,
                                     size_t nbytes, const TowerTwiddle& tw) noexcept {
    switch (tw.kind) {
        case TwiddleKind::Zero:
            gf8_xor_avx2(y_lo, x_lo, nbytes);
            gf8_xor_avx2(y_hi, x_hi, nbytes);
            return;
        case TwiddleKind::One:
            gf8_r2_fwd_w1<false>(x_lo, y_lo, nbytes, 0);
            gf8_r2_fwd_w1<false>(x_hi, y_hi, nbytes, 0);
            return;
        case TwiddleKind::Subfield:
            gf8_r2_fwd_loop(x_lo, y_lo, nbytes, tw.k0, 2, 0, false);
            gf8_r2_fwd_loop(x_hi, y_hi, nbytes, tw.k0, 2, 0, false);
            return;
        case TwiddleKind::ImaginaryUnitW1:
            tower_bfly_fwd_kind<TwiddleKind::ImaginaryUnitW1>(x_lo, x_hi, y_lo, y_hi, nbytes, tw); return;
        case TwiddleKind::ImaginaryUnitK1:
            tower_bfly_fwd_kind<TwiddleKind::ImaginaryUnitK1>(x_lo, x_hi, y_lo, y_hi, nbytes, tw); return;
        case TwiddleKind::Imaginary:
            tower_bfly_fwd_kind<TwiddleKind::Imaginary>(x_lo, x_hi, y_lo, y_hi, nbytes, tw); return;
        case TwiddleKind::DiagonalUnit:
            tower_bfly_fwd_kind<TwiddleKind::DiagonalUnit>(x_lo, x_hi, y_lo, y_hi, nbytes, tw); return;
        case TwiddleKind::DiagonalUnitK1:
            tower_bfly_fwd_kind<TwiddleKind::DiagonalUnitK1>(x_lo, x_hi, y_lo, y_hi, nbytes, tw); return;
        case TwiddleKind::Diagonal:
            tower_bfly_fwd_kind<TwiddleKind::Diagonal>(x_lo, x_hi, y_lo, y_hi, nbytes, tw); return;
        case TwiddleKind::UnitK0K1:
            tower_bfly_fwd_kind<TwiddleKind::UnitK0K1>(x_lo, x_hi, y_lo, y_hi, nbytes, tw); return;
        case TwiddleKind::UnitK1K2:
            tower_bfly_fwd_kind<TwiddleKind::UnitK1K2>(x_lo, x_hi, y_lo, y_hi, nbytes, tw); return;
        case TwiddleKind::UnitK0:
            tower_bfly_fwd_kind<TwiddleKind::UnitK0>(x_lo, x_hi, y_lo, y_hi, nbytes, tw); return;
        case TwiddleKind::UnitK1:
            tower_bfly_fwd_kind<TwiddleKind::UnitK1>(x_lo, x_hi, y_lo, y_hi, nbytes, tw); return;
        case TwiddleKind::UnitK2:
            tower_bfly_fwd_kind<TwiddleKind::UnitK2>(x_lo, x_hi, y_lo, y_hi, nbytes, tw); return;
        case TwiddleKind::General:
        default:
            tower_bfly_fwd_kind<TwiddleKind::General>(x_lo, x_hi, y_lo, y_hi, nbytes, tw); return;
    }
}

void tower_butterfly_inv_planar_avx2(uint8_t* __restrict x_lo, uint8_t* __restrict x_hi,
                                     uint8_t* __restrict y_lo, uint8_t* __restrict y_hi,
                                     size_t nbytes, const TowerTwiddle& tw) noexcept {
    switch (tw.kind) {
        case TwiddleKind::Zero:
            gf8_xor_avx2(y_lo, x_lo, nbytes);
            gf8_xor_avx2(y_hi, x_hi, nbytes);
            return;
        case TwiddleKind::One:
            gf8_r2_inv_w1<false>(x_lo, y_lo, nbytes, 0);
            gf8_r2_inv_w1<false>(x_hi, y_hi, nbytes, 0);
            return;
        case TwiddleKind::Subfield:
            gf8_r2_inv_loop(x_lo, y_lo, nbytes, tw.k0, 2, 0, false);
            gf8_r2_inv_loop(x_hi, y_hi, nbytes, tw.k0, 2, 0, false);
            return;
        case TwiddleKind::ImaginaryUnitW1:
            tower_bfly_inv_kind<TwiddleKind::ImaginaryUnitW1>(x_lo, x_hi, y_lo, y_hi, nbytes, tw); return;
        case TwiddleKind::ImaginaryUnitK1:
            tower_bfly_inv_kind<TwiddleKind::ImaginaryUnitK1>(x_lo, x_hi, y_lo, y_hi, nbytes, tw); return;
        case TwiddleKind::Imaginary:
            tower_bfly_inv_kind<TwiddleKind::Imaginary>(x_lo, x_hi, y_lo, y_hi, nbytes, tw); return;
        case TwiddleKind::DiagonalUnit:
            tower_bfly_inv_kind<TwiddleKind::DiagonalUnit>(x_lo, x_hi, y_lo, y_hi, nbytes, tw); return;
        case TwiddleKind::DiagonalUnitK1:
            tower_bfly_inv_kind<TwiddleKind::DiagonalUnitK1>(x_lo, x_hi, y_lo, y_hi, nbytes, tw); return;
        case TwiddleKind::Diagonal:
            tower_bfly_inv_kind<TwiddleKind::Diagonal>(x_lo, x_hi, y_lo, y_hi, nbytes, tw); return;
        case TwiddleKind::UnitK0K1:
            tower_bfly_inv_kind<TwiddleKind::UnitK0K1>(x_lo, x_hi, y_lo, y_hi, nbytes, tw); return;
        case TwiddleKind::UnitK1K2:
            tower_bfly_inv_kind<TwiddleKind::UnitK1K2>(x_lo, x_hi, y_lo, y_hi, nbytes, tw); return;
        case TwiddleKind::UnitK0:
            tower_bfly_inv_kind<TwiddleKind::UnitK0>(x_lo, x_hi, y_lo, y_hi, nbytes, tw); return;
        case TwiddleKind::UnitK1:
            tower_bfly_inv_kind<TwiddleKind::UnitK1>(x_lo, x_hi, y_lo, y_hi, nbytes, tw); return;
        case TwiddleKind::UnitK2:
            tower_bfly_inv_kind<TwiddleKind::UnitK2>(x_lo, x_hi, y_lo, y_hi, nbytes, tw); return;
        case TwiddleKind::General:
        default:
            tower_bfly_inv_kind<TwiddleKind::General>(x_lo, x_hi, y_lo, y_hi, nbytes, tw); return;
    }
}

// ============================================================================
// Planar <-> Interleaved Wire Conversions (GF(2^16) 64B & GF(2^32) 128B/64B)
// ============================================================================

CHEETAH_NOINLINE void load_shard_gf16_planar_avx2(uint8_t* __restrict dst_lo,
                                                   uint8_t* __restrict dst_hi,
                                                   const uint8_t* __restrict src,
                                                   size_t nbytes_plane,
                                                   bool wire_is_planar) noexcept {
    if (wire_is_planar) {
        // 64B ALTMAP [32B lo | 32B hi] -> ZERO shuffles!
        for (size_t off = 0; off + 32u <= nbytes_plane; off += 32u) {
            const __m256i lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 2u * off));
            const __m256i hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 2u * off + 32u));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_lo + off), lo);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_hi + off), hi);
        }
        return;
    }
    for (size_t off = 0; off + 32u <= nbytes_plane; off += 32u) {
        const __m256i in0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 2u * off));
        const __m256i in1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 2u * off + 32u));
        const PlanarVec32 p = tower_deinterleave_64B(in0, in1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_lo + off), p.lo);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_hi + off), p.hi);
    }
}

namespace {

template <bool NtStore>
CHEETAH_NOINLINE void store_shard_gf16_impl(uint8_t* __restrict dst,
                                             const uint8_t* __restrict src_lo,
                                             const uint8_t* __restrict src_hi,
                                             size_t nbytes_plane,
                                             bool wire_is_planar) noexcept {
    if (wire_is_planar) {
        for (size_t off = 0; off + 32u <= nbytes_plane; off += 32u) {
            const __m256i lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_lo + off));
            const __m256i hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_hi + off));
            store_256<NtStore>(dst + 2u * off, lo);
            store_256<NtStore>(dst + 2u * off + 32u, hi);
        }
        return;
    }
    for (size_t off = 0; off + 32u <= nbytes_plane; off += 32u) {
        const PlanarVec32 p{
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_lo + off)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_hi + off))
        };
        __m256i out0, out1;
        tower_interleave_64B(p, out0, out1);
        store_256<NtStore>(dst + 2u * off, out0);
        store_256<NtStore>(dst + 2u * off + 32u, out1);
    }
}

CHEETAH_NOINLINE void load_gf32_interleaved_128B_loop(uint8_t* __restrict p0,
                                                       uint8_t* __restrict p1,
                                                       uint8_t* __restrict p2,
                                                       uint8_t* __restrict p3,
                                                       const uint8_t* __restrict src,
                                                       size_t n128) noexcept {
    const __m256i shuf4 = _mm256_setr_epi8(
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    for (size_t blk = 0; blk < n128; ++blk) {
        const uint8_t* s = src + blk * 128u;
        const size_t off = blk * 32u;
        const __m256i t0 = _mm256_shuffle_epi8(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s)), shuf4);
        const __m256i t1 = _mm256_shuffle_epi8(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 32)), shuf4);
        const __m256i t2 = _mm256_shuffle_epi8(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 64)), shuf4);
        const __m256i t3 = _mm256_shuffle_epi8(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 96)), shuf4);
        const __m256i a0 = _mm256_permute2x128_si256(t0, t2, 0x20);
        const __m256i a1 = _mm256_permute2x128_si256(t0, t2, 0x31);
        const __m256i a2 = _mm256_permute2x128_si256(t1, t3, 0x20);
        const __m256i a3 = _mm256_permute2x128_si256(t1, t3, 0x31);
        const __m256i w0 = _mm256_unpacklo_epi32(a0, a1);
        const __m256i w1 = _mm256_unpackhi_epi32(a0, a1);
        const __m256i w2 = _mm256_unpacklo_epi32(a2, a3);
        const __m256i w3 = _mm256_unpackhi_epi32(a2, a3);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + off), _mm256_unpacklo_epi64(w0, w2));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + off), _mm256_unpackhi_epi64(w0, w2));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + off), _mm256_unpacklo_epi64(w1, w3));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p3 + off), _mm256_unpackhi_epi64(w1, w3));
    }
}

template <bool NtStore>
CHEETAH_NOINLINE void store_gf32_interleaved_128B_loop(uint8_t* __restrict dst,
                                                        const uint8_t* __restrict p0,
                                                        const uint8_t* __restrict p1,
                                                        const uint8_t* __restrict p2,
                                                        const uint8_t* __restrict p3,
                                                        size_t n128) noexcept {
    for (size_t blk = 0; blk < n128; ++blk) {
        uint8_t* d = dst + blk * 128u;
        const size_t off = blk * 32u;
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + off));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + off));
        const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + off));
        const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + off));
        const __m256i u0 = _mm256_unpacklo_epi8(v0, v1);
        const __m256i u1 = _mm256_unpackhi_epi8(v0, v1);
        const __m256i u2 = _mm256_unpacklo_epi8(v2, v3);
        const __m256i u3 = _mm256_unpackhi_epi8(v2, v3);
        const __m256i q0 = _mm256_unpacklo_epi16(u0, u2);
        const __m256i q1 = _mm256_unpackhi_epi16(u0, u2);
        const __m256i q2 = _mm256_unpacklo_epi16(u1, u3);
        const __m256i q3 = _mm256_unpackhi_epi16(u1, u3);
        store_256<NtStore>(d,      _mm256_permute2x128_si256(q0, q1, 0x20));
        store_256<NtStore>(d + 32, _mm256_permute2x128_si256(q2, q3, 0x20));
        store_256<NtStore>(d + 64, _mm256_permute2x128_si256(q0, q1, 0x31));
        store_256<NtStore>(d + 96, _mm256_permute2x128_si256(q2, q3, 0x31));
    }
}

CHEETAH_NOINLINE void load_gf32_planar_128B_loop(uint8_t* __restrict p0,
                                                  uint8_t* __restrict p1,
                                                  uint8_t* __restrict p2,
                                                  uint8_t* __restrict p3,
                                                  const uint8_t* __restrict src,
                                                  size_t n128) noexcept {
    for (size_t blk = 0; blk < n128; ++blk) {
        const uint8_t* s = src + blk * 128u;
        const size_t off = blk * 32u;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + off),
                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + off),
                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 32)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + off),
                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 64)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p3 + off),
                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 96)));
    }
}

template <bool NtStore>
CHEETAH_NOINLINE void store_gf32_planar_128B_loop(uint8_t* __restrict dst,
                                                   const uint8_t* __restrict p0,
                                                   const uint8_t* __restrict p1,
                                                   const uint8_t* __restrict p2,
                                                   const uint8_t* __restrict p3,
                                                   size_t n128) noexcept {
    for (size_t blk = 0; blk < n128; ++blk) {
        uint8_t* d = dst + blk * 128u;
        const size_t off = blk * 32u;
        store_256<NtStore>(d,      _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + off)));
        store_256<NtStore>(d + 32, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + off)));
        store_256<NtStore>(d + 64, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + off)));
        store_256<NtStore>(d + 96, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + off)));
    }
}

}  // namespace

void store_shard_gf16_planar_avx2(uint8_t* __restrict dst, const uint8_t* __restrict src_lo,
                                  const uint8_t* __restrict src_hi, size_t nbytes_plane,
                                  bool wire_is_planar, bool use_nt_stores) noexcept {
    if (use_nt_stores) store_shard_gf16_impl<true>(dst, src_lo, src_hi, nbytes_plane, wire_is_planar);
    else store_shard_gf16_impl<false>(dst, src_lo, src_hi, nbytes_plane, wire_is_planar);
}

void load_shard_gf32_planar_avx2(uint8_t* __restrict p0, uint8_t* __restrict p1,
                                 uint8_t* __restrict p2, uint8_t* __restrict p3,
                                 const uint8_t* __restrict src, size_t shard_slice_bytes,
                                 bool wire_is_planar) noexcept {
    const size_t n128 = shard_slice_bytes / 128u;
    if (n128 > 0u) {
        if (wire_is_planar) load_gf32_planar_128B_loop(p0, p1, p2, p3, src, n128);
        else load_gf32_interleaved_128B_loop(p0, p1, p2, p3, src, n128);
    }
    const size_t rem = shard_slice_bytes - n128 * 128u;
    if (rem > 0u) {
        // 64B tail (16 x 4-byte symbols -> zero-pad upper 16 bytes of 32B plane)
        const size_t off = n128 * 32u;
        const size_t syms = rem / 4u;
        std::memset(p0 + off, 0, 32u);
        std::memset(p1 + off, 0, 32u);
        std::memset(p2 + off, 0, 32u);
        std::memset(p3 + off, 0, 32u);
        const uint8_t* s = src + n128 * 128u;
        if (wire_is_planar) {
            std::memcpy(p0 + off, s, syms);
            std::memcpy(p1 + off, s + syms, syms);
            std::memcpy(p2 + off, s + 2u * syms, syms);
            std::memcpy(p3 + off, s + 3u * syms, syms);
        } else {
            for (size_t i = 0; i < syms; ++i) {
                p0[off + i] = s[4u * i + 0u];
                p1[off + i] = s[4u * i + 1u];
                p2[off + i] = s[4u * i + 2u];
                p3[off + i] = s[4u * i + 3u];
            }
        }
    }
}

void store_shard_gf32_planar_avx2(uint8_t* __restrict dst,
                                  const uint8_t* __restrict p0, const uint8_t* __restrict p1,
                                  const uint8_t* __restrict p2, const uint8_t* __restrict p3,
                                  size_t shard_slice_bytes, bool wire_is_planar,
                                  bool use_nt_stores) noexcept {
    const size_t n128 = shard_slice_bytes / 128u;
    if (n128 > 0u) {
        if (wire_is_planar) {
            if (use_nt_stores) store_gf32_planar_128B_loop<true>(dst, p0, p1, p2, p3, n128);
            else store_gf32_planar_128B_loop<false>(dst, p0, p1, p2, p3, n128);
        } else {
            if (use_nt_stores) store_gf32_interleaved_128B_loop<true>(dst, p0, p1, p2, p3, n128);
            else store_gf32_interleaved_128B_loop<false>(dst, p0, p1, p2, p3, n128);
        }
    }
    const size_t rem = shard_slice_bytes - n128 * 128u;
    if (rem > 0u) {
        const size_t off = n128 * 32u;
        const size_t syms = rem / 4u;
        uint8_t* d = dst + n128 * 128u;
        if (wire_is_planar) {
            std::memcpy(d, p0 + off, syms);
            std::memcpy(d + syms, p1 + off, syms);
            std::memcpy(d + 2u * syms, p2 + off, syms);
            std::memcpy(d + 3u * syms, p3 + off, syms);
        } else {
            for (size_t i = 0; i < syms; ++i) {
                d[4u * i + 0u] = p0[off + i];
                d[4u * i + 1u] = p1[off + i];
                d[4u * i + 2u] = p2[off + i];
                d[4u * i + 3u] = p3[off + i];
            }
        }
    }
}

// ============================================================================
// Planar GF(2^32) Constant Multiply & Variant 4B Leaf Conversion (0 Spills!)
// ============================================================================

CHEETAH_NOINLINE void gf32_mul_planar_const_avx2(uint8_t* d0, uint8_t* d1,
                                                  uint8_t* d2, uint8_t* d3,
                                                  const uint8_t* s0,
                                                  const uint8_t* s1,
                                                  const uint8_t* s2,
                                                  const uint8_t* s3,
                                                  size_t nbytes_plane, uint32_t w,
                                                  uint8_t alpha, uint16_t beta) noexcept {
    if (w == 0u) {
        std::memset(d0, 0, nbytes_plane);
        std::memset(d1, 0, nbytes_plane);
        std::memset(d2, 0, nbytes_plane);
        std::memset(d3, 0, nbytes_plane);
        return;
    }
    if (w == 1u) {
        if (d0 != s0) std::memcpy(d0, s0, nbytes_plane);
        if (d1 != s1) std::memcpy(d1, s1, nbytes_plane);
        if (d2 != s2) std::memcpy(d2, s2, nbytes_plane);
        if (d3 != s3) std::memcpy(d3, s3, nbytes_plane);
        return;
    }
    const uint16_t wlo = gf32_lo(w);
    const uint16_t whi = gf32_hi(w);
    if (whi == 0u) {
        // Subfield GF(2^16) fastpath (used for ALL M_2 == 1 Variant 4B locators!)
        const TowerTwiddle tw = make_tower_twiddle(wlo, alpha);
        tower_mul_planar_const_avx2(d0, d1, s0, s1, nbytes_plane, tw);
        tower_mul_planar_const_avx2(d2, d3, s2, s3, nbytes_plane, tw);
        return;
    }
    const TowerTwiddle tw0 = make_tower_twiddle(wlo, alpha);
    const TowerTwiddle tw1 = make_tower_twiddle(tower_mul(beta, whi, alpha), alpha);
    const TowerTwiddle tw2 = make_tower_twiddle(static_cast<uint16_t>(wlo ^ whi), alpha);
    // Keep twiddle bytes in a non-hoistable alignas(32) array so GCC emits 1-cycle vpbroadcastb
    // without YMM spills and Clang preserves %rbp as frame pointer (never allocating a data ptr to %rbp).
    alignas(32) const volatile uint8_t kv[9] = {
        tw0.k0, tw0.k1, tw0.k2,
        tw1.k0, tw1.k1, tw1.k2,
        tw2.k0, tw2.k1, tw2.k2
    };
    for (size_t off = 0; off + 32u <= nbytes_plane; off += 32u) {
        const PlanarVec32 a0{
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + off)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + off))
        };
        const PlanarVec32 a1{
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s2 + off)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s3 + off))
        };
        const PlanarVec32 sum = tower_xor_vec(a0, a1);
        const PlanarVec32 p0 = tower_mul_general_vec(
            a0, gf256_broadcast_u8(kv[0]), gf256_broadcast_u8(kv[1]), gf256_broadcast_u8(kv[2]));
        const PlanarVec32 p1 = tower_mul_general_vec(
            a1, gf256_broadcast_u8(kv[3]), gf256_broadcast_u8(kv[4]), gf256_broadcast_u8(kv[5]));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + off), _mm256_xor_si256(p0.lo, p1.lo));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + off), _mm256_xor_si256(p0.hi, p1.hi));
        const PlanarVec32 p2 = tower_mul_general_vec(
            sum, gf256_broadcast_u8(kv[6]), gf256_broadcast_u8(kv[7]), gf256_broadcast_u8(kv[8]));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d2 + off), _mm256_xor_si256(p0.lo, p2.lo));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d3 + off), _mm256_xor_si256(p0.hi, p2.hi));
    }
}

CHEETAH_NOINLINE void v4b_rem_to_point_avx2(uint8_t* __restrict p0, uint8_t* __restrict p1,
                                             uint8_t* __restrict p2, uint8_t* __restrict p3,
                                             size_t nbytes_plane, uint8_t y0_star,
                                             const TowerTwiddle& tw_a01) noexcept {
    // 1. A_pt = (A0 ^ y0_star * A1) + A1 * u,  B_pt = (B0 ^ y0_star * B1) + B1 * u
    // 2. L0 = A_pt ^ a01 * B_pt,  L1 = B_pt
    const __m256i vy0 = gf256_broadcast_u8(y0_star);
    const __m256i vk0 = gf256_broadcast_u8(tw_a01.k0);
    const __m256i vk1 = gf256_broadcast_u8(tw_a01.k1);
    const __m256i vk2 = gf256_broadcast_u8(tw_a01.k2);
    for (size_t off = 0; off + 32u <= nbytes_plane; off += 32u) {
        __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + off));
        const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + off));
        __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + off));
        const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + off));
        a0 = _mm256_xor_si256(a0, _mm256_gf2p8mul_epi8(a1, vy0));
        b0 = _mm256_xor_si256(b0, _mm256_gf2p8mul_epi8(b1, vy0));
        const PlanarVec32 prod = tower_mul_general_vec(PlanarVec32{b0, b1}, vk0, vk1, vk2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + off), _mm256_xor_si256(a0, prod.lo));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + off), _mm256_xor_si256(a1, prod.hi));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + off), b0);
        // p3 (b1) unchanged!
    }
}

CHEETAH_NOINLINE void v4b_point_to_rem_avx2(uint8_t* __restrict p0, uint8_t* __restrict p1,
                                             uint8_t* __restrict p2, uint8_t* __restrict p3,
                                             size_t nbytes_plane, uint8_t y0_star,
                                             const TowerTwiddle& tw_a01) noexcept {
    // Exact inverse:
    // 1. A_pt = L0 ^ a01 * L1,  B_pt = L1
    // 2. A0 = A_pt.lo ^ y0_star * A_pt.hi,  B0 = B_pt.lo ^ y0_star * B_pt.hi
    const __m256i vy0 = gf256_broadcast_u8(y0_star);
    const __m256i vk0 = gf256_broadcast_u8(tw_a01.k0);
    const __m256i vk1 = gf256_broadcast_u8(tw_a01.k1);
    const __m256i vk2 = gf256_broadcast_u8(tw_a01.k2);
    for (size_t off = 0; off + 32u <= nbytes_plane; off += 32u) {
        const __m256i l0_lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + off));
        const __m256i l0_hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + off));
        const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + off));
        const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + off));
        const PlanarVec32 prod = tower_mul_general_vec(PlanarVec32{b0, b1}, vk0, vk1, vk2);
        const __m256i a_lo = _mm256_xor_si256(l0_lo, prod.lo);
        const __m256i a_hi = _mm256_xor_si256(l0_hi, prod.hi);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + off),
                            _mm256_xor_si256(a_lo, _mm256_gf2p8mul_epi8(a_hi, vy0)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + off), a_hi);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + off),
                            _mm256_xor_si256(b0, _mm256_gf2p8mul_epi8(b1, vy0)));
    }
}

// ============================================================================
// Variant 3B Batched Gather/Scatter & Fused 1-Pass Orbit Ingress/Egress
// ============================================================================

CHEETAH_NOINLINE void v3b_gather_scale_256_avx2(uint8_t* __restrict c_buf,
                                                 const uint8_t* __restrict col_base,
                                                 size_t row_stride,
                                                 size_t plane_bytes,
                                                 const uint8_t* __restrict pow_tab_a1) noexcept {
    if (plane_bytes == 32u) {
        const size_t s2 = 2u * row_stride;
        const size_t s3 = 3u * row_stride;
        if (pow_tab_a1[1] == 1u) {
            for (uint32_t k = 0u; k < 256u; k += 4u) {
                const uint8_t* sp = col_base + static_cast<size_t>(k) * row_stride;
                uint8_t* dp = c_buf + static_cast<size_t>(k) * 32u;
                const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp));
                const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + row_stride));
                const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + s2));
                const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + s3));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), v0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + 32u), v1);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + 64u), v2);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + 96u), v3);
            }
        } else {
            for (uint32_t k = 0u; k < 256u; k += 4u) {
                const uint8_t* sp = col_base + static_cast<size_t>(k) * row_stride;
                uint8_t* dp = c_buf + static_cast<size_t>(k) * 32u;
                const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp));
                const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + row_stride));
                const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + s2));
                const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + s3));
                const __m256i c0 = gf256_broadcast_u8(pow_tab_a1[k]);
                const __m256i c1 = gf256_broadcast_u8(pow_tab_a1[k + 1u]);
                const __m256i c2 = gf256_broadcast_u8(pow_tab_a1[k + 2u]);
                const __m256i c3 = gf256_broadcast_u8(pow_tab_a1[k + 3u]);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp),       _mm256_gf2p8mul_epi8(v0, c0));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + 32u), _mm256_gf2p8mul_epi8(v1, c1));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + 64u), _mm256_gf2p8mul_epi8(v2, c2));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + 96u), _mm256_gf2p8mul_epi8(v3, c3));
            }
        }
        return;
    }
    // k = 0 always has a_1^0 == 1 -> direct copy!
    {
        size_t off = 0;
        for (; off + 64u <= plane_bytes; off += 64u) {
            const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(col_base + off));
            const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(col_base + off + 32));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(c_buf + off), v0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(c_buf + off + 32), v1);
        }
        for (; off + 32u <= plane_bytes; off += 32u) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(c_buf + off),
                                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(col_base + off)));
        }
    }
    for (uint32_t k = 1u; k < 256u; ++k) {
        const uint8_t c = pow_tab_a1[k];
        const uint8_t* src = col_base + static_cast<size_t>(k) * row_stride;
        uint8_t* dst = c_buf + static_cast<size_t>(k) * plane_bytes;
        if (c == 1u) {
            size_t off = 0;
            for (; off + 64u <= plane_bytes; off += 64u) {
                const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off));
                const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off + 32));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), v0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 32), v1);
            }
            for (; off + 32u <= plane_bytes; off += 32u) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off),
                                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off)));
            }
        } else {
            const __m256i vc = gf256_broadcast_u8(c);
            size_t off = 0;
            for (; off + 64u <= plane_bytes; off += 64u) {
                const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off));
                const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off + 32));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), _mm256_gf2p8mul_epi8(v0, vc));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 32), _mm256_gf2p8mul_epi8(v1, vc));
            }
            for (; off + 32u <= plane_bytes; off += 32u) {
                const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), _mm256_gf2p8mul_epi8(v0, vc));
            }
        }
    }
}

CHEETAH_NOINLINE void v3b_scatter_unscale_256_avx2(uint8_t* __restrict col_base,
                                                    const uint8_t* __restrict c_buf,
                                                    size_t row_stride,
                                                    size_t plane_bytes,
                                                    const uint8_t* __restrict inv_pow_tab_a1,
                                                    uint8_t* __restrict opt_q1_acc,
                                                    uint8_t a1_inv) noexcept {
    if (opt_q1_acc == nullptr) {
        if (plane_bytes == 32u) {
            const size_t s2 = 2u * row_stride;
            const size_t s3 = 3u * row_stride;
            if (inv_pow_tab_a1[1] == 1u) {
                for (uint32_t k = 0u; k < 256u; k += 4u) {
                    const uint8_t* sp = c_buf + static_cast<size_t>(k) * 32u;
                    uint8_t* dp = col_base + static_cast<size_t>(k) * row_stride;
                    const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp));
                    const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 32u));
                    const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 64u));
                    const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 96u));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), v0);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + row_stride), v1);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + s2), v2);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + s3), v3);
                }
            } else {
                for (uint32_t k = 0u; k < 256u; k += 4u) {
                    const uint8_t* sp = c_buf + static_cast<size_t>(k) * 32u;
                    uint8_t* dp = col_base + static_cast<size_t>(k) * row_stride;
                    const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp));
                    const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 32u));
                    const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 64u));
                    const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 96u));
                    const __m256i c0 = gf256_broadcast_u8(inv_pow_tab_a1[k]);
                    const __m256i c1 = gf256_broadcast_u8(inv_pow_tab_a1[k + 1u]);
                    const __m256i c2 = gf256_broadcast_u8(inv_pow_tab_a1[k + 2u]);
                    const __m256i c3 = gf256_broadcast_u8(inv_pow_tab_a1[k + 3u]);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp),              _mm256_gf2p8mul_epi8(v0, c0));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + row_stride), _mm256_gf2p8mul_epi8(v1, c1));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + s2),         _mm256_gf2p8mul_epi8(v2, c2));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + s3),         _mm256_gf2p8mul_epi8(v3, c3));
                }
            }
            return;
        }
        for (uint32_t k = 0u; k < 256u; ++k) {
            const uint8_t c = inv_pow_tab_a1[k];
            const uint8_t* src = c_buf + static_cast<size_t>(k) * plane_bytes;
            uint8_t* dst = col_base + static_cast<size_t>(k) * row_stride;
            if (c == 1u) {
                size_t off = 0;
                for (; off + 64u <= plane_bytes; off += 64u) {
                    const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off));
                    const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off + 32));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), v0);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 32), v1);
                }
                for (; off + 32u <= plane_bytes; off += 32u) {
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off),
                                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off)));
                }
            } else {
                const __m256i vc = gf256_broadcast_u8(c);
                size_t off = 0;
                for (; off + 64u <= plane_bytes; off += 64u) {
                    const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off));
                    const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off + 32));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), _mm256_gf2p8mul_epi8(v0, vc));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 32), _mm256_gf2p8mul_epi8(v1, vc));
                }
                for (; off + 32u <= plane_bytes; off += 32u) {
                    const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), _mm256_gf2p8mul_epi8(v0, vc));
                }
            }
        }
        return;
    }

    // Fused scatter + Q_1 accumulator in registers (avoids re-loading col_base[k]!)
    const __m256i va = gf256_broadcast_u8(a1_inv);
    for (uint32_t k = 0u; k < 256u; ++k) {
        const uint8_t c = inv_pow_tab_a1[k];
        const __m256i vc = gf256_broadcast_u8(c);
        const uint8_t* src = c_buf + static_cast<size_t>(k) * plane_bytes;
        uint8_t* dst = col_base + static_cast<size_t>(k) * row_stride;
        uint8_t* q1 = opt_q1_acc + static_cast<size_t>(k) * plane_bytes;
        size_t off = 0;
        for (; off + 64u <= plane_bytes; off += 64u) {
            const __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off));
            const __m256i s1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off + 32));
            const __m256i d0 = (c == 1u) ? s0 : _mm256_gf2p8mul_epi8(s0, vc);
            const __m256i d1 = (c == 1u) ? s1 : _mm256_gf2p8mul_epi8(s1, vc);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), d0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 32), d1);
            const __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q1 + off));
            const __m256i q1v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q1 + off + 32));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(q1 + off),
                                _mm256_xor_si256(q0, _mm256_gf2p8mul_epi8(d0, va)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(q1 + off + 32),
                                _mm256_xor_si256(q1v, _mm256_gf2p8mul_epi8(d1, va)));
        }
        for (; off + 32u <= plane_bytes; off += 32u) {
            const __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off));
            const __m256i d0 = (c == 1u) ? s0 : _mm256_gf2p8mul_epi8(s0, vc);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), d0);
            const __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q1 + off));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(q1 + off),
                                _mm256_xor_si256(q0, _mm256_gf2p8mul_epi8(d0, va)));
        }
    }
}

// ============================================================================
// Stage-3 #4: Variant 3B 2-Half Mod-15 Register-Fused Gather+Scale+Taylor_16
//             & Dual Inverse Taylor_16_Unexpand+Scatter+Unscale (+ F_4*/F_16*
//             scaling elision, <= 12 live YMMs, 0 inner-loop spills!)
// ============================================================================

namespace {

enum class V3bScaleMode : uint8_t { Unit = 0u, ConstChain = 1u, General = 2u };

CHEETAH_FORCE_INLINE void taylor16_half8_fwd(__m256i& x0, __m256i& x1, __m256i& x2, __m256i& x3,
                                             __m256i& x4, __m256i& x5, __m256i& x6, __m256i& x7) noexcept {
    x3 = _mm256_xor_si256(x3, x7);
    x2 = _mm256_xor_si256(x2, x6);
    x1 = _mm256_xor_si256(x1, x5);
    x0 = _mm256_xor_si256(x0, x4);
    x1 = _mm256_xor_si256(x1, x3);
    x0 = _mm256_xor_si256(x0, x2);
    x0 = _mm256_xor_si256(x0, x1);
    x2 = _mm256_xor_si256(x2, x3);
    x5 = _mm256_xor_si256(x5, x7);
    x4 = _mm256_xor_si256(x4, x6);
    x4 = _mm256_xor_si256(x4, x5);
    x6 = _mm256_xor_si256(x6, x7);
}

CHEETAH_FORCE_INLINE void taylor16_half8_inv(__m256i& x0, __m256i& x1, __m256i& x2, __m256i& x3,
                                             __m256i& x4, __m256i& x5, __m256i& x6, __m256i& x7) noexcept {
    x6 = _mm256_xor_si256(x6, x7);
    x4 = _mm256_xor_si256(x4, x5);
    x4 = _mm256_xor_si256(x4, x6);
    x5 = _mm256_xor_si256(x5, x7);
    x2 = _mm256_xor_si256(x2, x3);
    x0 = _mm256_xor_si256(x0, x1);
    x0 = _mm256_xor_si256(x0, x2);
    x1 = _mm256_xor_si256(x1, x3);
    x0 = _mm256_xor_si256(x0, x4);
    x1 = _mm256_xor_si256(x1, x5);
    x2 = _mm256_xor_si256(x2, x6);
    x3 = _mm256_xor_si256(x3, x7);
}

CHEETAH_FORCE_INLINE void taylor16_half9_fwd(uint32_t r,
                                             __m256i& x0, __m256i& x1, __m256i& x2, __m256i& x3,
                                             __m256i& x4, __m256i& x5, __m256i& x6, __m256i& x7,
                                             __m256i& x8) noexcept {
    x4 = _mm256_xor_si256(x4, x8);
    x3 = _mm256_xor_si256(x3, x7);
    x2 = _mm256_xor_si256(x2, x6);
    x1 = _mm256_xor_si256(x1, x5);
    if (r < 4u) {
        x2 = _mm256_xor_si256(x2, x4);
        x1 = _mm256_xor_si256(x1, x3);
        if (r <= 1u) {
            x1 = _mm256_xor_si256(x1, x2);
            if (r == 1u) x0 = _mm256_xor_si256(x0, x1);
        } else {
            x0 = _mm256_xor_si256(x0, x2);
            x0 = _mm256_xor_si256(x0, x1);
        }
        x3 = _mm256_xor_si256(x3, x4);
        if (r == 3u) x2 = _mm256_xor_si256(x2, x3);
        x6 = _mm256_xor_si256(x6, x8);
        x5 = _mm256_xor_si256(x5, x7);
        x5 = _mm256_xor_si256(x5, x6);
        x7 = _mm256_xor_si256(x7, x8);
    } else {
        x0 = _mm256_xor_si256(x0, x4);
        x1 = _mm256_xor_si256(x1, x3);
        x0 = _mm256_xor_si256(x0, x2);
        x0 = _mm256_xor_si256(x0, x1);
        x2 = _mm256_xor_si256(x2, x3);
        x6 = _mm256_xor_si256(x6, x8);
        x5 = _mm256_xor_si256(x5, x7);
        if (r <= 5u) {
            x5 = _mm256_xor_si256(x5, x6);
            if (r == 5u) x4 = _mm256_xor_si256(x4, x5);
            x7 = _mm256_xor_si256(x7, x8);
        } else {
            x4 = _mm256_xor_si256(x4, x6);
            x4 = _mm256_xor_si256(x4, x5);
            x7 = _mm256_xor_si256(x7, x8);
            if (r == 7u) x6 = _mm256_xor_si256(x6, x7);
        }
    }
}

CHEETAH_FORCE_INLINE void taylor16_half9_inv(uint32_t r,
                                             __m256i& x0, __m256i& x1, __m256i& x2, __m256i& x3,
                                             __m256i& x4, __m256i& x5, __m256i& x6, __m256i& x7,
                                             __m256i& x8) noexcept {
    if (r < 4u) {
        x7 = _mm256_xor_si256(x7, x8);
        x5 = _mm256_xor_si256(x5, x6);
        x5 = _mm256_xor_si256(x5, x7);
        x6 = _mm256_xor_si256(x6, x8);
        if (r == 3u) x2 = _mm256_xor_si256(x2, x3);
        x3 = _mm256_xor_si256(x3, x4);
        if (r <= 1u) {
            if (r == 1u) x0 = _mm256_xor_si256(x0, x1);
            x1 = _mm256_xor_si256(x1, x2);
        } else {
            x0 = _mm256_xor_si256(x0, x1);
            x0 = _mm256_xor_si256(x0, x2);
        }
        x1 = _mm256_xor_si256(x1, x3);
        x2 = _mm256_xor_si256(x2, x4);
    } else {
        if (r <= 5u) {
            x7 = _mm256_xor_si256(x7, x8);
            if (r == 5u) x4 = _mm256_xor_si256(x4, x5);
            x5 = _mm256_xor_si256(x5, x6);
        } else {
            if (r == 7u) x6 = _mm256_xor_si256(x6, x7);
            x7 = _mm256_xor_si256(x7, x8);
            x4 = _mm256_xor_si256(x4, x5);
            x4 = _mm256_xor_si256(x4, x6);
        }
        x5 = _mm256_xor_si256(x5, x7);
        x6 = _mm256_xor_si256(x6, x8);
        x2 = _mm256_xor_si256(x2, x3);
        x0 = _mm256_xor_si256(x0, x1);
        x0 = _mm256_xor_si256(x0, x2);
        x1 = _mm256_xor_si256(x1, x3);
        x0 = _mm256_xor_si256(x0, x4);
    }
    x1 = _mm256_xor_si256(x1, x5);
    x2 = _mm256_xor_si256(x2, x6);
    x3 = _mm256_xor_si256(x3, x7);
    x4 = _mm256_xor_si256(x4, x8);
}

enum class V3bInnerScale : uint8_t {
    Unit = 0,
    ConstMul = 1,
    General = 2,
};

template <V3bInnerScale InnerMode>
CHEETAH_FORCE_INLINE __m256i v3b_load_opt_scale(const uint8_t* ptr,
                                                const volatile uint8_t* tp,
                                                size_t t_off) noexcept {
    (void)tp;
    (void)t_off;
    if constexpr (InnerMode == V3bInnerScale::General) {
        const __m256i c = gf256_broadcast_u8(tp[t_off]);
        return _mm256_gf2p8mul_epi8(c, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr)));
    } else {
        return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr));
    }
}

template <V3bInnerScale InnerMode>
CHEETAH_FORCE_INLINE void v3b_fwd_store_one(uint8_t* dp, __m256i v, __m256i vsc) noexcept {
    if constexpr (InnerMode == V3bInnerScale::ConstMul) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), _mm256_gf2p8mul_epi8(v, vsc));
    } else {
        (void)vsc;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), v);
    }
}

template <V3bInnerScale InnerMode>
CHEETAH_FORCE_INLINE void v3b_fwd_g1_hi9_inner(uint8_t* __restrict c_buf,
                                               const uint8_t* __restrict col_base,
                                               size_t row_stride,
                                               size_t plane_bytes,
                                               size_t off0,
                                               size_t off1,
                                               uint32_t r,
                                               const volatile uint8_t* tp,
                                               __m256i vsc) noexcept {
    const uint32_t hi0 = 128u + r;
    const uint32_t lo0 = 8u + r;
    const size_t step_src = 15u * row_stride;
    const size_t step_dst = 15u * plane_bytes;
    const uint8_t* sp_base = col_base + static_cast<size_t>(hi0) * row_stride;
    uint8_t* stp_base = c_buf + static_cast<size_t>(lo0) * plane_bytes;
    uint8_t* dp_base = c_buf + static_cast<size_t>(hi0) * plane_bytes;

    for (size_t off = off0; off < off1; off += 32u) {
        const uint8_t* sp = sp_base + off;
        __m256i h0 = v3b_load_opt_scale<InnerMode>(sp, tp, 0u);   sp += step_src;
        __m256i h1 = v3b_load_opt_scale<InnerMode>(sp, tp, 15u);  sp += step_src;
        __m256i h2 = v3b_load_opt_scale<InnerMode>(sp, tp, 30u);  sp += step_src;
        __m256i h3 = v3b_load_opt_scale<InnerMode>(sp, tp, 45u);  sp += step_src;
        __m256i h4 = v3b_load_opt_scale<InnerMode>(sp, tp, 60u);  sp += step_src;
        __m256i h5 = v3b_load_opt_scale<InnerMode>(sp, tp, 75u);  sp += step_src;
        __m256i h6 = v3b_load_opt_scale<InnerMode>(sp, tp, 90u);  sp += step_src;
        __m256i h7 = v3b_load_opt_scale<InnerMode>(sp, tp, 105u); sp += step_src;
        __m256i h8 = v3b_load_opt_scale<InnerMode>(sp, tp, 120u);

        h0 = _mm256_xor_si256(h0, h8);

        uint8_t* stp = stp_base + off;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(stp), h0); stp += step_dst;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(stp), h1); stp += step_dst;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(stp), h2); stp += step_dst;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(stp), h3); stp += step_dst;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(stp), h4); stp += step_dst;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(stp), h5); stp += step_dst;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(stp), h6); stp += step_dst;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(stp), h7);

        taylor16_half9_fwd(r, h0, h1, h2, h3, h4, h5, h6, h7, h8);

        uint8_t* dp = dp_base + off;
        v3b_fwd_store_one<InnerMode>(dp, h0, vsc); dp += step_dst;
        v3b_fwd_store_one<InnerMode>(dp, h1, vsc); dp += step_dst;
        v3b_fwd_store_one<InnerMode>(dp, h2, vsc); dp += step_dst;
        v3b_fwd_store_one<InnerMode>(dp, h3, vsc); dp += step_dst;
        v3b_fwd_store_one<InnerMode>(dp, h4, vsc); dp += step_dst;
        v3b_fwd_store_one<InnerMode>(dp, h5, vsc); dp += step_dst;
        v3b_fwd_store_one<InnerMode>(dp, h6, vsc); dp += step_dst;
        v3b_fwd_store_one<InnerMode>(dp, h7, vsc); dp += step_dst;
        v3b_fwd_store_one<InnerMode>(dp, h8, vsc);
    }
}

template <V3bScaleMode Mode>
CHEETAH_NOINLINE void v3b_fwd_g1_hi9_avx2(uint8_t* __restrict c_buf,
                                          const uint8_t* __restrict col_base,
                                          size_t row_stride,
                                          size_t plane_bytes,
                                          size_t off0,
                                          size_t off1,
                                          const uint8_t* __restrict pow_tab_a1) noexcept {
#if defined(__clang__)
    alignas(32) volatile uint8_t fp_anchor = 0u;
    (void)fp_anchor;
#endif
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t r = 0u; r < 8u; ++r) {
        const uint32_t hi0 = 128u + r;
        const uint32_t lo0 = 8u + r;
        const volatile uint8_t* tp = pow_tab_a1 + hi0;
        if constexpr (Mode == V3bScaleMode::ConstChain) {
            const uint8_t sc = pow_tab_a1[lo0];
            if (sc == 1u) {
                v3b_fwd_g1_hi9_inner<V3bInnerScale::Unit>(c_buf, col_base, row_stride, plane_bytes,
                                                          off0, off1, r, tp, _mm256_setzero_si256());
            } else {
                const __m256i vsc = gf256_broadcast_u8(sc);
                v3b_fwd_g1_hi9_inner<V3bInnerScale::ConstMul>(c_buf, col_base, row_stride, plane_bytes,
                                                              off0, off1, r, tp, vsc);
            }
        } else if constexpr (Mode == V3bScaleMode::General) {
            v3b_fwd_g1_hi9_inner<V3bInnerScale::General>(c_buf, col_base, row_stride, plane_bytes,
                                                         off0, off1, r, tp, _mm256_setzero_si256());
        } else {
            v3b_fwd_g1_hi9_inner<V3bInnerScale::Unit>(c_buf, col_base, row_stride, plane_bytes,
                                                      off0, off1, r, tp, _mm256_setzero_si256());
        }
    }
}

template <V3bInnerScale InnerMode>
CHEETAH_FORCE_INLINE void v3b_fwd_g1_lo8_inner(uint8_t* __restrict c_buf,
                                               const uint8_t* __restrict col_base,
                                               size_t row_stride,
                                               size_t plane_bytes,
                                               size_t off0,
                                               size_t off1,
                                               uint32_t r,
                                               const volatile uint8_t* tp,
                                               __m256i vsc) noexcept {
    const uint32_t lo0 = 8u + r;
    const size_t step_src = 15u * row_stride;
    const size_t step_dst = 15u * plane_bytes;
    const uint8_t* sp_base = col_base + static_cast<size_t>(lo0) * row_stride;
    uint8_t* dp_base = c_buf + static_cast<size_t>(lo0) * plane_bytes;

    for (size_t off = off0; off < off1; off += 32u) {
        const uint8_t* sp = sp_base + off;
        __m256i l0 = v3b_load_opt_scale<InnerMode>(sp, tp, 0u);   sp += step_src;
        __m256i l1 = v3b_load_opt_scale<InnerMode>(sp, tp, 15u);  sp += step_src;
        __m256i l2 = v3b_load_opt_scale<InnerMode>(sp, tp, 30u);  sp += step_src;
        __m256i l3 = v3b_load_opt_scale<InnerMode>(sp, tp, 45u);  sp += step_src;
        __m256i l4 = v3b_load_opt_scale<InnerMode>(sp, tp, 60u);  sp += step_src;
        __m256i l5 = v3b_load_opt_scale<InnerMode>(sp, tp, 75u);  sp += step_src;
        __m256i l6 = v3b_load_opt_scale<InnerMode>(sp, tp, 90u);  sp += step_src;
        __m256i l7 = v3b_load_opt_scale<InnerMode>(sp, tp, 105u);

        uint8_t* dp = dp_base + off;
        l0 = _mm256_xor_si256(l0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp))); dp += step_dst;
        l1 = _mm256_xor_si256(l1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp))); dp += step_dst;
        l2 = _mm256_xor_si256(l2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp))); dp += step_dst;
        l3 = _mm256_xor_si256(l3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp))); dp += step_dst;
        l4 = _mm256_xor_si256(l4, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp))); dp += step_dst;
        l5 = _mm256_xor_si256(l5, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp))); dp += step_dst;
        l6 = _mm256_xor_si256(l6, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp))); dp += step_dst;
        l7 = _mm256_xor_si256(l7, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp)));

        taylor16_half8_fwd(l0, l1, l2, l3, l4, l5, l6, l7);

        dp = dp_base + off;
        v3b_fwd_store_one<InnerMode>(dp, l0, vsc); dp += step_dst;
        v3b_fwd_store_one<InnerMode>(dp, l1, vsc); dp += step_dst;
        v3b_fwd_store_one<InnerMode>(dp, l2, vsc); dp += step_dst;
        v3b_fwd_store_one<InnerMode>(dp, l3, vsc); dp += step_dst;
        v3b_fwd_store_one<InnerMode>(dp, l4, vsc); dp += step_dst;
        v3b_fwd_store_one<InnerMode>(dp, l5, vsc); dp += step_dst;
        v3b_fwd_store_one<InnerMode>(dp, l6, vsc); dp += step_dst;
        v3b_fwd_store_one<InnerMode>(dp, l7, vsc);
    }
}

template <V3bScaleMode Mode>
CHEETAH_NOINLINE void v3b_fwd_g1_lo8_avx2(uint8_t* __restrict c_buf,
                                          const uint8_t* __restrict col_base,
                                          size_t row_stride,
                                          size_t plane_bytes,
                                          size_t off0,
                                          size_t off1,
                                          const uint8_t* __restrict pow_tab_a1) noexcept {
#if defined(__clang__)
    alignas(32) volatile uint8_t fp_anchor = 0u;
    (void)fp_anchor;
#endif
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t r = 0u; r < 8u; ++r) {
        const uint32_t lo0 = 8u + r;
        const volatile uint8_t* tp = pow_tab_a1 + lo0;
        if constexpr (Mode == V3bScaleMode::ConstChain) {
            const uint8_t sc = pow_tab_a1[lo0];
            if (sc == 1u) {
                v3b_fwd_g1_lo8_inner<V3bInnerScale::Unit>(c_buf, col_base, row_stride, plane_bytes,
                                                          off0, off1, r, tp, _mm256_setzero_si256());
            } else {
                const __m256i vsc = gf256_broadcast_u8(sc);
                v3b_fwd_g1_lo8_inner<V3bInnerScale::ConstMul>(c_buf, col_base, row_stride, plane_bytes,
                                                              off0, off1, r, tp, vsc);
            }
        } else if constexpr (Mode == V3bScaleMode::General) {
            v3b_fwd_g1_lo8_inner<V3bInnerScale::General>(c_buf, col_base, row_stride, plane_bytes,
                                                         off0, off1, r, tp, _mm256_setzero_si256());
        } else {
            v3b_fwd_g1_lo8_inner<V3bInnerScale::Unit>(c_buf, col_base, row_stride, plane_bytes,
                                                      off0, off1, r, tp, _mm256_setzero_si256());
        }
    }
}

template <V3bInnerScale InnerMode>
CHEETAH_FORCE_INLINE void v3b_fwd_g2_hi8_inner(uint8_t* __restrict c_buf,
                                               const uint8_t* __restrict col_base,
                                               size_t row_stride,
                                               size_t plane_bytes,
                                               size_t off0,
                                               size_t off1,
                                               uint32_t r,
                                               const volatile uint8_t* tp,
                                               __m256i vsc) noexcept {
    const uint32_t hi0 = 135u + r;
    const uint32_t lo0 = r;
    const size_t step_src = 15u * row_stride;
    const size_t step_dst = 15u * plane_bytes;
    const uint8_t* sp_base = col_base + static_cast<size_t>(hi0) * row_stride;
    uint8_t* stp_base = c_buf + static_cast<size_t>(lo0 + 15u) * plane_bytes;
    uint8_t* dp_base = c_buf + static_cast<size_t>(hi0) * plane_bytes;

    for (size_t off = off0; off < off1; off += 32u) {
        const uint8_t* sp = sp_base + off;
        __m256i h0 = v3b_load_opt_scale<InnerMode>(sp, tp, 0u);   sp += step_src;
        __m256i h1 = v3b_load_opt_scale<InnerMode>(sp, tp, 15u);  sp += step_src;
        __m256i h2 = v3b_load_opt_scale<InnerMode>(sp, tp, 30u);  sp += step_src;
        __m256i h3 = v3b_load_opt_scale<InnerMode>(sp, tp, 45u);  sp += step_src;
        __m256i h4 = v3b_load_opt_scale<InnerMode>(sp, tp, 60u);  sp += step_src;
        __m256i h5 = v3b_load_opt_scale<InnerMode>(sp, tp, 75u);  sp += step_src;
        __m256i h6 = v3b_load_opt_scale<InnerMode>(sp, tp, 90u);  sp += step_src;
        __m256i h7 = v3b_load_opt_scale<InnerMode>(sp, tp, 105u);

        uint8_t* stp = stp_base + off;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(stp), h0); stp += step_dst;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(stp), h1); stp += step_dst;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(stp), h2); stp += step_dst;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(stp), h3); stp += step_dst;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(stp), h4); stp += step_dst;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(stp), h5); stp += step_dst;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(stp), h6); stp += step_dst;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(stp), h7);

        taylor16_half8_fwd(h0, h1, h2, h3, h4, h5, h6, h7);

        uint8_t* dp = dp_base + off;
        v3b_fwd_store_one<InnerMode>(dp, h0, vsc); dp += step_dst;
        v3b_fwd_store_one<InnerMode>(dp, h1, vsc); dp += step_dst;
        v3b_fwd_store_one<InnerMode>(dp, h2, vsc); dp += step_dst;
        v3b_fwd_store_one<InnerMode>(dp, h3, vsc); dp += step_dst;
        v3b_fwd_store_one<InnerMode>(dp, h4, vsc); dp += step_dst;
        v3b_fwd_store_one<InnerMode>(dp, h5, vsc); dp += step_dst;
        v3b_fwd_store_one<InnerMode>(dp, h6, vsc); dp += step_dst;
        v3b_fwd_store_one<InnerMode>(dp, h7, vsc);
    }
}

template <V3bScaleMode Mode>
CHEETAH_NOINLINE void v3b_fwd_g2_hi8_avx2(uint8_t* __restrict c_buf,
                                          const uint8_t* __restrict col_base,
                                          size_t row_stride,
                                          size_t plane_bytes,
                                          size_t off0,
                                          size_t off1,
                                          const uint8_t* __restrict pow_tab_a1) noexcept {
#if defined(__clang__)
    alignas(32) volatile uint8_t fp_anchor = 0u;
    (void)fp_anchor;
#endif
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t r = 1u; r < 8u; ++r) {
        const uint32_t hi0 = 135u + r;
        const uint32_t lo0 = r;
        const volatile uint8_t* tp = pow_tab_a1 + hi0;
        if constexpr (Mode == V3bScaleMode::ConstChain) {
            const uint8_t sc = pow_tab_a1[lo0];
            if (sc == 1u) {
                v3b_fwd_g2_hi8_inner<V3bInnerScale::Unit>(c_buf, col_base, row_stride, plane_bytes,
                                                          off0, off1, r, tp, _mm256_setzero_si256());
            } else {
                const __m256i vsc = gf256_broadcast_u8(sc);
                v3b_fwd_g2_hi8_inner<V3bInnerScale::ConstMul>(c_buf, col_base, row_stride, plane_bytes,
                                                              off0, off1, r, tp, vsc);
            }
        } else if constexpr (Mode == V3bScaleMode::General) {
            v3b_fwd_g2_hi8_inner<V3bInnerScale::General>(c_buf, col_base, row_stride, plane_bytes,
                                                         off0, off1, r, tp, _mm256_setzero_si256());
        } else {
            v3b_fwd_g2_hi8_inner<V3bInnerScale::Unit>(c_buf, col_base, row_stride, plane_bytes,
                                                      off0, off1, r, tp, _mm256_setzero_si256());
        }
    }
}

template <V3bInnerScale InnerMode>
CHEETAH_FORCE_INLINE void v3b_fwd_g2_lo9_inner(uint8_t* __restrict c_buf,
                                               const uint8_t* __restrict col_base,
                                               size_t row_stride,
                                               size_t plane_bytes,
                                               size_t off0,
                                               size_t off1,
                                               uint32_t r,
                                               const volatile uint8_t* tp,
                                               __m256i vsc) noexcept {
    const uint32_t lo0 = r;
    const size_t step_src = 15u * row_stride;
    const size_t step_dst = 15u * plane_bytes;
    const uint8_t* sp_base = col_base + static_cast<size_t>(lo0) * row_stride + off0;
    uint8_t* dp_base = c_buf + static_cast<size_t>(lo0) * plane_bytes + off0;
    const size_t len = off1 - off0;

    for (size_t off = 0u; off < len; off += 32u) {
        const uint8_t* sp = sp_base + off;
        uint8_t* dp = dp_base + off;
        __m256i l5 = _mm256_xor_si256(v3b_load_opt_scale<InnerMode>(sp + 5u * step_src, tp, 75u),
                                      _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp + 5u * step_dst)));
        __m256i l6 = _mm256_xor_si256(v3b_load_opt_scale<InnerMode>(sp + 6u * step_src, tp, 90u),
                                      _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp + 6u * step_dst)));
        __m256i l7 = _mm256_xor_si256(v3b_load_opt_scale<InnerMode>(sp + 7u * step_src, tp, 105u),
                                      _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp + 7u * step_dst)));
        __m256i l8 = _mm256_xor_si256(v3b_load_opt_scale<InnerMode>(sp + 8u * step_src, tp, 120u),
                                      _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp + 8u * step_dst)));
        __m256i l1 = _mm256_xor_si256(v3b_load_opt_scale<InnerMode>(sp + 1u * step_src, tp, 15u),
                                      _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp + 1u * step_dst)));
        __m256i l2 = _mm256_xor_si256(v3b_load_opt_scale<InnerMode>(sp + 2u * step_src, tp, 30u),
                                      _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp + 2u * step_dst)));
        __m256i l3 = _mm256_xor_si256(v3b_load_opt_scale<InnerMode>(sp + 3u * step_src, tp, 45u),
                                      _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp + 3u * step_dst)));
        __m256i l4 = _mm256_xor_si256(v3b_load_opt_scale<InnerMode>(sp + 4u * step_src, tp, 60u),
                                      _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp + 4u * step_dst)));
        __m256i l0 = v3b_load_opt_scale<InnerMode>(sp, tp, 0u);

        taylor16_half9_fwd(r, l0, l1, l2, l3, l4, l5, l6, l7, l8);

        v3b_fwd_store_one<InnerMode>(dp + 0u * step_dst, l0, vsc);
        v3b_fwd_store_one<InnerMode>(dp + 1u * step_dst, l1, vsc);
        v3b_fwd_store_one<InnerMode>(dp + 2u * step_dst, l2, vsc);
        v3b_fwd_store_one<InnerMode>(dp + 3u * step_dst, l3, vsc);
        v3b_fwd_store_one<InnerMode>(dp + 4u * step_dst, l4, vsc);
        v3b_fwd_store_one<InnerMode>(dp + 5u * step_dst, l5, vsc);
        v3b_fwd_store_one<InnerMode>(dp + 6u * step_dst, l6, vsc);
        v3b_fwd_store_one<InnerMode>(dp + 7u * step_dst, l7, vsc);
        v3b_fwd_store_one<InnerMode>(dp + 8u * step_dst, l8, vsc);
    }
}

template <V3bScaleMode Mode>
CHEETAH_NOINLINE void v3b_fwd_g2_lo9_avx2(uint8_t* __restrict c_buf,
                                          const uint8_t* __restrict col_base,
                                          size_t row_stride,
                                          size_t plane_bytes,
                                          size_t off0,
                                          size_t off1,
                                          const uint8_t* __restrict pow_tab_a1) noexcept {
#if defined(__clang__)
    alignas(32) volatile uint8_t fp_anchor = 0u;
    (void)fp_anchor;
#endif
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t r = 1u; r < 8u; ++r) {
        const uint32_t lo0 = r;
        const volatile uint8_t* tp = pow_tab_a1 + lo0;
        if constexpr (Mode == V3bScaleMode::ConstChain) {
            const uint8_t sc = pow_tab_a1[lo0];
            if (sc == 1u) {
                v3b_fwd_g2_lo9_inner<V3bInnerScale::Unit>(c_buf, col_base, row_stride, plane_bytes,
                                                          off0, off1, r, tp, _mm256_setzero_si256());
            } else {
                const __m256i vsc = gf256_broadcast_u8(sc);
                v3b_fwd_g2_lo9_inner<V3bInnerScale::ConstMul>(c_buf, col_base, row_stride, plane_bytes,
                                                              off0, off1, r, tp, vsc);
            }
        } else if constexpr (Mode == V3bScaleMode::General) {
            v3b_fwd_g2_lo9_inner<V3bInnerScale::General>(c_buf, col_base, row_stride, plane_bytes,
                                                         off0, off1, r, tp, _mm256_setzero_si256());
        } else {
            v3b_fwd_g2_lo9_inner<V3bInnerScale::Unit>(c_buf, col_base, row_stride, plane_bytes,
                                                      off0, off1, r, tp, _mm256_setzero_si256());
        }
    }
}

template <V3bScaleMode Mode>
CHEETAH_FORCE_INLINE void v3b_gather_scale_taylor16_strip_avx2(uint8_t* __restrict c_buf,
                                                               const uint8_t* __restrict col_base,
                                                               size_t row_stride,
                                                               size_t plane_bytes,
                                                               size_t n32,
                                                               const uint8_t* __restrict pow_tab_a1) noexcept {
    // k = 0: scale is a_1^0 == 1, untouched by Taylor_16
    std::memcpy(c_buf, col_base, n32);
    // Tile in 128B chunks (8 KiB stashed working set between Pass A and Pass B) across 4 spill-free passes
    for (size_t off0 = 0u; off0 < n32; off0 += 128u) {
        const size_t off1 = (off0 + 128u <= n32) ? (off0 + 128u) : n32;
        v3b_fwd_g1_hi9_avx2<Mode>(c_buf, col_base, row_stride, plane_bytes, off0, off1, pow_tab_a1);
        v3b_fwd_g1_lo8_avx2<Mode>(c_buf, col_base, row_stride, plane_bytes, off0, off1, pow_tab_a1);
        v3b_fwd_g2_hi8_avx2<Mode>(c_buf, col_base, row_stride, plane_bytes, off0, off1, pow_tab_a1);
        v3b_fwd_g2_lo9_avx2<Mode>(c_buf, col_base, row_stride, plane_bytes, off0, off1, pow_tab_a1);
    }
}

template <bool HasQ1>
CHEETAH_FORCE_INLINE void v3b_store_and_q1(uint8_t* dp, uint8_t* qp, __m256i val,
                                           __m256i va1_inv) noexcept {
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), val);
    if constexpr (HasQ1) {
        const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(qp),
                            _mm256_xor_si256(q, _mm256_gf2p8mul_epi8(val, va1_inv)));
    } else {
        (void)qp;
        (void)va1_inv;
    }
}

template <V3bInnerScale InnerMode, bool HasQ1>
CHEETAH_FORCE_INLINE void v3b_unscale_store_one(uint8_t* dp, uint8_t* qp, __m256i val,
                                                const volatile uint8_t* tp, size_t t_off,
                                                __m256i vsc,
                                                __m256i va1_inv) noexcept {
    (void)tp;
    (void)t_off;
    (void)vsc;
    __m256i out = val;
    if constexpr (InnerMode == V3bInnerScale::ConstMul) {
        out = _mm256_gf2p8mul_epi8(val, vsc);
    } else if constexpr (InnerMode == V3bInnerScale::General) {
        out = _mm256_gf2p8mul_epi8(val, gf256_broadcast_u8(tp[t_off]));
    }
    v3b_store_and_q1<HasQ1>(dp, qp, out, va1_inv);
}

template <V3bInnerScale InnerMode, bool HasQ1>
CHEETAH_FORCE_INLINE void v3b_inv_g1_hi9_inner(uint8_t* __restrict col_base,
                                               uint8_t* __restrict c_buf,
                                               size_t row_stride,
                                               size_t plane_bytes,
                                               size_t off0,
                                               size_t off1,
                                               uint32_t r,
                                               const volatile uint8_t* tp,
                                               __m256i vsc,
                                               uint8_t* __restrict opt_q1_acc,
                                               __m256i va1_inv) noexcept {
    const uint32_t hi0 = 128u + r;
    const size_t step_dst = 15u * row_stride;
    const size_t step_src = 15u * plane_bytes;
    uint8_t* sp_base = c_buf + static_cast<size_t>(hi0) * plane_bytes;
    uint8_t* dp_base = col_base + static_cast<size_t>(hi0) * row_stride;
    uint8_t* qp_base = HasQ1 ? (opt_q1_acc + static_cast<size_t>(hi0) * plane_bytes) : nullptr;

    for (size_t off = off0; off < off1; off += 32u) {
        uint8_t* sp = sp_base + off;
        __m256i h0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += step_src;
        __m256i h1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += step_src;
        __m256i h2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += step_src;
        __m256i h3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += step_src;
        __m256i h4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += step_src;
        __m256i h5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += step_src;
        __m256i h6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += step_src;
        __m256i h7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += step_src;
        __m256i h8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp));

        taylor16_half9_inv(r, h0, h1, h2, h3, h4, h5, h6, h7, h8);

        // CRITICAL: Stash PRE-cross-op h[0..7] into c_buf[hi[0..7]] BEFORE h0 ^= h8!
        uint8_t* stp = sp_base + off;
        uint8_t* dp = dp_base + off;
        uint8_t* qp = HasQ1 ? (qp_base + off) : nullptr;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(stp), h0); stp += step_src;
        h0 = _mm256_xor_si256(h0, h8);
        v3b_unscale_store_one<InnerMode, HasQ1>(dp, qp, h0, tp, 0u,   vsc, va1_inv); dp += step_dst; if constexpr (HasQ1) qp += step_src;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(stp), h1); stp += step_src;
        v3b_unscale_store_one<InnerMode, HasQ1>(dp, qp, h1, tp, 15u,  vsc, va1_inv); dp += step_dst; if constexpr (HasQ1) qp += step_src;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(stp), h2); stp += step_src;
        v3b_unscale_store_one<InnerMode, HasQ1>(dp, qp, h2, tp, 30u,  vsc, va1_inv); dp += step_dst; if constexpr (HasQ1) qp += step_src;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(stp), h3); stp += step_src;
        v3b_unscale_store_one<InnerMode, HasQ1>(dp, qp, h3, tp, 45u,  vsc, va1_inv); dp += step_dst; if constexpr (HasQ1) qp += step_src;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(stp), h4); stp += step_src;
        v3b_unscale_store_one<InnerMode, HasQ1>(dp, qp, h4, tp, 60u,  vsc, va1_inv); dp += step_dst; if constexpr (HasQ1) qp += step_src;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(stp), h5); stp += step_src;
        v3b_unscale_store_one<InnerMode, HasQ1>(dp, qp, h5, tp, 75u,  vsc, va1_inv); dp += step_dst; if constexpr (HasQ1) qp += step_src;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(stp), h6); stp += step_src;
        v3b_unscale_store_one<InnerMode, HasQ1>(dp, qp, h6, tp, 90u,  vsc, va1_inv); dp += step_dst; if constexpr (HasQ1) qp += step_src;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(stp), h7);
        v3b_unscale_store_one<InnerMode, HasQ1>(dp, qp, h7, tp, 105u, vsc, va1_inv); dp += step_dst; if constexpr (HasQ1) qp += step_src;
        v3b_unscale_store_one<InnerMode, HasQ1>(dp, qp, h8, tp, 120u, vsc, va1_inv);
    }
}

template <V3bScaleMode Mode, bool HasQ1>
CHEETAH_NOINLINE void v3b_inv_g1_hi9_avx2(uint8_t* __restrict col_base,
                                          uint8_t* __restrict c_buf,
                                          size_t row_stride,
                                          size_t plane_bytes,
                                          size_t off0,
                                          size_t off1,
                                          const uint8_t* __restrict inv_pow_tab_a1,
                                          uint8_t* __restrict opt_q1_acc,
                                          uint8_t a1_inv) noexcept {
#if defined(__clang__)
    alignas(32) volatile uint8_t fp_anchor = 0u;
    (void)fp_anchor;
#endif
    const __m256i va1_inv = HasQ1 ? gf256_broadcast_u8(a1_inv) : _mm256_setzero_si256();

#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t r = 0u; r < 8u; ++r) {
        const uint32_t hi0 = 128u + r;
        const uint32_t lo0 = 8u + r;
        const volatile uint8_t* tp = inv_pow_tab_a1 + hi0;
        if constexpr (Mode == V3bScaleMode::ConstChain) {
            const uint8_t sc = inv_pow_tab_a1[lo0];
            if (sc == 1u) {
                v3b_inv_g1_hi9_inner<V3bInnerScale::Unit, HasQ1>(
                    col_base, c_buf, row_stride, plane_bytes, off0, off1, r, tp,
                    _mm256_setzero_si256(), opt_q1_acc, va1_inv);
            } else {
                const __m256i vsc = gf256_broadcast_u8(sc);
                v3b_inv_g1_hi9_inner<V3bInnerScale::ConstMul, HasQ1>(
                    col_base, c_buf, row_stride, plane_bytes, off0, off1, r, tp,
                    vsc, opt_q1_acc, va1_inv);
            }
        } else if constexpr (Mode == V3bScaleMode::General) {
            v3b_inv_g1_hi9_inner<V3bInnerScale::General, HasQ1>(
                col_base, c_buf, row_stride, plane_bytes, off0, off1, r, tp,
                _mm256_setzero_si256(), opt_q1_acc, va1_inv);
        } else {
            v3b_inv_g1_hi9_inner<V3bInnerScale::Unit, HasQ1>(
                col_base, c_buf, row_stride, plane_bytes, off0, off1, r, tp,
                _mm256_setzero_si256(), opt_q1_acc, va1_inv);
        }
    }
}

template <V3bInnerScale InnerMode, bool HasQ1>
CHEETAH_FORCE_INLINE void v3b_inv_g1_lo8_inner(uint8_t* __restrict col_base,
                                               uint8_t* __restrict c_buf,
                                               size_t row_stride,
                                               size_t plane_bytes,
                                               size_t off0,
                                               size_t off1,
                                               uint32_t r,
                                               const volatile uint8_t* tp,
                                               __m256i vsc,
                                               uint8_t* __restrict opt_q1_acc,
                                               __m256i va1_inv) noexcept {
    const uint32_t hi0 = 128u + r;
    const uint32_t lo0 = 8u + r;
    const size_t step_dst = 15u * row_stride;
    const size_t step_src = 15u * plane_bytes;
    uint8_t* sp_base = c_buf + static_cast<size_t>(lo0) * plane_bytes;
    const uint8_t* hstp_base = c_buf + static_cast<size_t>(hi0) * plane_bytes;
    uint8_t* dp_base = col_base + static_cast<size_t>(lo0) * row_stride;
    uint8_t* qp_base = HasQ1 ? (opt_q1_acc + static_cast<size_t>(lo0) * plane_bytes) : nullptr;

    for (size_t off = off0; off < off1; off += 32u) {
        uint8_t* sp = sp_base + off;
        __m256i l0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 0u * step_src));
        __m256i l1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 1u * step_src));
        __m256i l2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 2u * step_src));
        __m256i l3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 3u * step_src));
        l2 = _mm256_xor_si256(l2, l3);
        l0 = _mm256_xor_si256(l0, l1);
        l0 = _mm256_xor_si256(l0, l2);
        l1 = _mm256_xor_si256(l1, l3);

        __m256i l4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 4u * step_src));
        __m256i l5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 5u * step_src));
        __m256i l6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 6u * step_src));
        __m256i l7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 7u * step_src));
        l6 = _mm256_xor_si256(l6, l7);
        l4 = _mm256_xor_si256(l4, l5);
        l4 = _mm256_xor_si256(l4, l6);
        l5 = _mm256_xor_si256(l5, l7);

        const uint8_t* hstp = hstp_base + off;
        uint8_t* dp = dp_base + off;
        uint8_t* qp = HasQ1 ? (qp_base + off) : nullptr;
        l0 = _mm256_xor_si256(_mm256_xor_si256(l0, l4), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hstp + 0u * step_src)));
        v3b_unscale_store_one<InnerMode, HasQ1>(dp + 0u * step_dst, HasQ1 ? (qp + 0u * step_src) : nullptr, l0, tp, 0u,   vsc, va1_inv);
        l4 = _mm256_xor_si256(l4, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hstp + 4u * step_src)));
        v3b_unscale_store_one<InnerMode, HasQ1>(dp + 4u * step_dst, HasQ1 ? (qp + 4u * step_src) : nullptr, l4, tp, 60u,  vsc, va1_inv);
        l1 = _mm256_xor_si256(_mm256_xor_si256(l1, l5), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hstp + 1u * step_src)));
        v3b_unscale_store_one<InnerMode, HasQ1>(dp + 1u * step_dst, HasQ1 ? (qp + 1u * step_src) : nullptr, l1, tp, 15u,  vsc, va1_inv);
        l5 = _mm256_xor_si256(l5, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hstp + 5u * step_src)));
        v3b_unscale_store_one<InnerMode, HasQ1>(dp + 5u * step_dst, HasQ1 ? (qp + 5u * step_src) : nullptr, l5, tp, 75u,  vsc, va1_inv);
        l2 = _mm256_xor_si256(_mm256_xor_si256(l2, l6), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hstp + 2u * step_src)));
        v3b_unscale_store_one<InnerMode, HasQ1>(dp + 2u * step_dst, HasQ1 ? (qp + 2u * step_src) : nullptr, l2, tp, 30u,  vsc, va1_inv);
        l6 = _mm256_xor_si256(l6, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hstp + 6u * step_src)));
        v3b_unscale_store_one<InnerMode, HasQ1>(dp + 6u * step_dst, HasQ1 ? (qp + 6u * step_src) : nullptr, l6, tp, 90u,  vsc, va1_inv);
        l3 = _mm256_xor_si256(_mm256_xor_si256(l3, l7), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hstp + 3u * step_src)));
        v3b_unscale_store_one<InnerMode, HasQ1>(dp + 3u * step_dst, HasQ1 ? (qp + 3u * step_src) : nullptr, l3, tp, 45u,  vsc, va1_inv);
        l7 = _mm256_xor_si256(l7, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hstp + 7u * step_src)));
        v3b_unscale_store_one<InnerMode, HasQ1>(dp + 7u * step_dst, HasQ1 ? (qp + 7u * step_src) : nullptr, l7, tp, 105u, vsc, va1_inv);
    }
}

template <V3bScaleMode Mode, bool HasQ1>
CHEETAH_NOINLINE void v3b_inv_g1_lo8_avx2(uint8_t* __restrict col_base,
                                          uint8_t* __restrict c_buf,
                                          size_t row_stride,
                                          size_t plane_bytes,
                                          size_t off0,
                                          size_t off1,
                                          const uint8_t* __restrict inv_pow_tab_a1,
                                          uint8_t* __restrict opt_q1_acc,
                                          uint8_t a1_inv) noexcept {
#if defined(__clang__)
    alignas(32) volatile uint8_t fp_anchor = 0u;
    (void)fp_anchor;
#endif
    const __m256i va1_inv = HasQ1 ? gf256_broadcast_u8(a1_inv) : _mm256_setzero_si256();

#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t r = 0u; r < 8u; ++r) {
        const uint32_t lo0 = 8u + r;
        const volatile uint8_t* tp = inv_pow_tab_a1 + lo0;
        if constexpr (Mode == V3bScaleMode::ConstChain) {
            const uint8_t sc = inv_pow_tab_a1[lo0];
            if (sc == 1u) {
                v3b_inv_g1_lo8_inner<V3bInnerScale::Unit, HasQ1>(
                    col_base, c_buf, row_stride, plane_bytes, off0, off1, r, tp,
                    _mm256_setzero_si256(), opt_q1_acc, va1_inv);
            } else {
                const __m256i vsc = gf256_broadcast_u8(sc);
                v3b_inv_g1_lo8_inner<V3bInnerScale::ConstMul, HasQ1>(
                    col_base, c_buf, row_stride, plane_bytes, off0, off1, r, tp,
                    vsc, opt_q1_acc, va1_inv);
            }
        } else if constexpr (Mode == V3bScaleMode::General) {
            v3b_inv_g1_lo8_inner<V3bInnerScale::General, HasQ1>(
                col_base, c_buf, row_stride, plane_bytes, off0, off1, r, tp,
                _mm256_setzero_si256(), opt_q1_acc, va1_inv);
        } else {
            v3b_inv_g1_lo8_inner<V3bInnerScale::Unit, HasQ1>(
                col_base, c_buf, row_stride, plane_bytes, off0, off1, r, tp,
                _mm256_setzero_si256(), opt_q1_acc, va1_inv);
        }
    }
}

template <V3bInnerScale InnerMode, bool HasQ1>
CHEETAH_FORCE_INLINE void v3b_inv_g2_hi8_inner(uint8_t* __restrict col_base,
                                               uint8_t* __restrict c_buf,
                                               size_t row_stride,
                                               size_t plane_bytes,
                                               size_t off0,
                                               size_t off1,
                                               uint32_t r,
                                               const volatile uint8_t* tp,
                                               __m256i vsc,
                                               uint8_t* __restrict opt_q1_acc,
                                               __m256i va1_inv) noexcept {
    const uint32_t hi0 = 135u + r;
    const size_t step_dst = 15u * row_stride;
    const size_t step_src = 15u * plane_bytes;
    uint8_t* sp_base = c_buf + static_cast<size_t>(hi0) * plane_bytes;
    uint8_t* dp_base = col_base + static_cast<size_t>(hi0) * row_stride;
    uint8_t* qp_base = HasQ1 ? (opt_q1_acc + static_cast<size_t>(hi0) * plane_bytes) : nullptr;

    for (size_t off = off0; off < off1; off += 32u) {
        uint8_t* sp = sp_base + off;
        __m256i h0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += step_src;
        __m256i h1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += step_src;
        __m256i h2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += step_src;
        __m256i h3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += step_src;
        __m256i h4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += step_src;
        __m256i h5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += step_src;
        __m256i h6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += step_src;
        __m256i h7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp));

        taylor16_half8_inv(h0, h1, h2, h3, h4, h5, h6, h7);

        uint8_t* stp = sp_base + off;
        uint8_t* dp = dp_base + off;
        uint8_t* qp = HasQ1 ? (qp_base + off) : nullptr;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(stp), h0); stp += step_src;
        v3b_unscale_store_one<InnerMode, HasQ1>(dp, qp, h0, tp, 0u,   vsc, va1_inv); dp += step_dst; if constexpr (HasQ1) qp += step_src;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(stp), h1); stp += step_src;
        v3b_unscale_store_one<InnerMode, HasQ1>(dp, qp, h1, tp, 15u,  vsc, va1_inv); dp += step_dst; if constexpr (HasQ1) qp += step_src;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(stp), h2); stp += step_src;
        v3b_unscale_store_one<InnerMode, HasQ1>(dp, qp, h2, tp, 30u,  vsc, va1_inv); dp += step_dst; if constexpr (HasQ1) qp += step_src;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(stp), h3); stp += step_src;
        v3b_unscale_store_one<InnerMode, HasQ1>(dp, qp, h3, tp, 45u,  vsc, va1_inv); dp += step_dst; if constexpr (HasQ1) qp += step_src;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(stp), h4); stp += step_src;
        v3b_unscale_store_one<InnerMode, HasQ1>(dp, qp, h4, tp, 60u,  vsc, va1_inv); dp += step_dst; if constexpr (HasQ1) qp += step_src;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(stp), h5); stp += step_src;
        v3b_unscale_store_one<InnerMode, HasQ1>(dp, qp, h5, tp, 75u,  vsc, va1_inv); dp += step_dst; if constexpr (HasQ1) qp += step_src;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(stp), h6); stp += step_src;
        v3b_unscale_store_one<InnerMode, HasQ1>(dp, qp, h6, tp, 90u,  vsc, va1_inv); dp += step_dst; if constexpr (HasQ1) qp += step_src;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(stp), h7);
        v3b_unscale_store_one<InnerMode, HasQ1>(dp, qp, h7, tp, 105u, vsc, va1_inv);
    }
}

template <V3bScaleMode Mode, bool HasQ1>
CHEETAH_NOINLINE void v3b_inv_g2_hi8_avx2(uint8_t* __restrict col_base,
                                          uint8_t* __restrict c_buf,
                                          size_t row_stride,
                                          size_t plane_bytes,
                                          size_t off0,
                                          size_t off1,
                                          const uint8_t* __restrict inv_pow_tab_a1,
                                          uint8_t* __restrict opt_q1_acc,
                                          uint8_t a1_inv) noexcept {
#if defined(__clang__)
    alignas(32) volatile uint8_t fp_anchor = 0u;
    (void)fp_anchor;
#endif
    const __m256i va1_inv = HasQ1 ? gf256_broadcast_u8(a1_inv) : _mm256_setzero_si256();

#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t r = 1u; r < 8u; ++r) {
        const uint32_t hi0 = 135u + r;
        const uint32_t lo0 = r;
        const volatile uint8_t* tp = inv_pow_tab_a1 + hi0;
        if constexpr (Mode == V3bScaleMode::ConstChain) {
            const uint8_t sc = inv_pow_tab_a1[lo0];
            if (sc == 1u) {
                v3b_inv_g2_hi8_inner<V3bInnerScale::Unit, HasQ1>(
                    col_base, c_buf, row_stride, plane_bytes, off0, off1, r, tp,
                    _mm256_setzero_si256(), opt_q1_acc, va1_inv);
            } else {
                const __m256i vsc = gf256_broadcast_u8(sc);
                v3b_inv_g2_hi8_inner<V3bInnerScale::ConstMul, HasQ1>(
                    col_base, c_buf, row_stride, plane_bytes, off0, off1, r, tp,
                    vsc, opt_q1_acc, va1_inv);
            }
        } else if constexpr (Mode == V3bScaleMode::General) {
            v3b_inv_g2_hi8_inner<V3bInnerScale::General, HasQ1>(
                col_base, c_buf, row_stride, plane_bytes, off0, off1, r, tp,
                _mm256_setzero_si256(), opt_q1_acc, va1_inv);
        } else {
            v3b_inv_g2_hi8_inner<V3bInnerScale::Unit, HasQ1>(
                col_base, c_buf, row_stride, plane_bytes, off0, off1, r, tp,
                _mm256_setzero_si256(), opt_q1_acc, va1_inv);
        }
    }
}

template <V3bInnerScale InnerMode, bool HasQ1>
CHEETAH_FORCE_INLINE void v3b_inv_g2_lo9_inner(uint8_t* __restrict col_base,
                                               uint8_t* __restrict c_buf,
                                               size_t row_stride,
                                               size_t plane_bytes,
                                               size_t off0,
                                               size_t off1,
                                               uint32_t r,
                                               const volatile uint8_t* tp,
                                               __m256i vsc,
                                               uint8_t* __restrict opt_q1_acc,
                                               __m256i va1_inv) noexcept {
    const uint32_t hi0 = 135u + r;
    const uint32_t lo0 = r;
    const size_t step_dst = 15u * row_stride;
    const size_t step_src = 15u * plane_bytes;
    uint8_t* sp_base = c_buf + static_cast<size_t>(lo0) * plane_bytes;
    const uint8_t* hstp_base = c_buf + static_cast<size_t>(hi0) * plane_bytes;
    uint8_t* dp_base = col_base + static_cast<size_t>(lo0) * row_stride;
    uint8_t* qp_base = HasQ1 ? (opt_q1_acc + static_cast<size_t>(lo0) * plane_bytes) : nullptr;

    for (size_t off = off0; off < off1; off += 32u) {
        uint8_t* sp = sp_base + off;
        __m256i l0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += step_src;
        __m256i l1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += step_src;
        __m256i l2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += step_src;
        __m256i l3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += step_src;
        __m256i l4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += step_src;
        __m256i l5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += step_src;
        __m256i l6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += step_src;
        __m256i l7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)); sp += step_src;
        __m256i l8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp));

        taylor16_half9_inv(r, l0, l1, l2, l3, l4, l5, l6, l7, l8);

        const uint8_t* hstp = hstp_base + off;
        uint8_t* dp = dp_base + off;
        uint8_t* qp = HasQ1 ? (qp_base + off) : nullptr;
        v3b_unscale_store_one<InnerMode, HasQ1>(dp, qp, l0, tp, 0u,   vsc, va1_inv); dp += step_dst; if constexpr (HasQ1) qp += step_src;
        l1 = _mm256_xor_si256(l1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hstp))); hstp += step_src;
        v3b_unscale_store_one<InnerMode, HasQ1>(dp, qp, l1, tp, 15u,  vsc, va1_inv); dp += step_dst; if constexpr (HasQ1) qp += step_src;
        l2 = _mm256_xor_si256(l2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hstp))); hstp += step_src;
        v3b_unscale_store_one<InnerMode, HasQ1>(dp, qp, l2, tp, 30u,  vsc, va1_inv); dp += step_dst; if constexpr (HasQ1) qp += step_src;
        l3 = _mm256_xor_si256(l3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hstp))); hstp += step_src;
        v3b_unscale_store_one<InnerMode, HasQ1>(dp, qp, l3, tp, 45u,  vsc, va1_inv); dp += step_dst; if constexpr (HasQ1) qp += step_src;
        l4 = _mm256_xor_si256(l4, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hstp))); hstp += step_src;
        v3b_unscale_store_one<InnerMode, HasQ1>(dp, qp, l4, tp, 60u,  vsc, va1_inv); dp += step_dst; if constexpr (HasQ1) qp += step_src;
        l5 = _mm256_xor_si256(l5, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hstp))); hstp += step_src;
        v3b_unscale_store_one<InnerMode, HasQ1>(dp, qp, l5, tp, 75u,  vsc, va1_inv); dp += step_dst; if constexpr (HasQ1) qp += step_src;
        l6 = _mm256_xor_si256(l6, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hstp))); hstp += step_src;
        v3b_unscale_store_one<InnerMode, HasQ1>(dp, qp, l6, tp, 90u,  vsc, va1_inv); dp += step_dst; if constexpr (HasQ1) qp += step_src;
        l7 = _mm256_xor_si256(l7, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hstp))); hstp += step_src;
        v3b_unscale_store_one<InnerMode, HasQ1>(dp, qp, l7, tp, 105u, vsc, va1_inv); dp += step_dst; if constexpr (HasQ1) qp += step_src;
        l8 = _mm256_xor_si256(l8, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hstp)));
        v3b_unscale_store_one<InnerMode, HasQ1>(dp, qp, l8, tp, 120u, vsc, va1_inv);
    }
}

template <V3bScaleMode Mode, bool HasQ1>
CHEETAH_NOINLINE void v3b_inv_g2_lo9_avx2(uint8_t* __restrict col_base,
                                          uint8_t* __restrict c_buf,
                                          size_t row_stride,
                                          size_t plane_bytes,
                                          size_t off0,
                                          size_t off1,
                                          const uint8_t* __restrict inv_pow_tab_a1,
                                          uint8_t* __restrict opt_q1_acc,
                                          uint8_t a1_inv) noexcept {
#if defined(__clang__)
    alignas(32) volatile uint8_t fp_anchor = 0u;
    (void)fp_anchor;
#endif
    const __m256i va1_inv = HasQ1 ? gf256_broadcast_u8(a1_inv) : _mm256_setzero_si256();

#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t r = 1u; r < 8u; ++r) {
        const uint32_t lo0 = r;
        const volatile uint8_t* tp = inv_pow_tab_a1 + lo0;
        if constexpr (Mode == V3bScaleMode::ConstChain) {
            const uint8_t sc = inv_pow_tab_a1[lo0];
            if (sc == 1u) {
                v3b_inv_g2_lo9_inner<V3bInnerScale::Unit, HasQ1>(
                    col_base, c_buf, row_stride, plane_bytes, off0, off1, r, tp,
                    _mm256_setzero_si256(), opt_q1_acc, va1_inv);
            } else {
                const __m256i vsc = gf256_broadcast_u8(sc);
                v3b_inv_g2_lo9_inner<V3bInnerScale::ConstMul, HasQ1>(
                    col_base, c_buf, row_stride, plane_bytes, off0, off1, r, tp,
                    vsc, opt_q1_acc, va1_inv);
            }
        } else if constexpr (Mode == V3bScaleMode::General) {
            v3b_inv_g2_lo9_inner<V3bInnerScale::General, HasQ1>(
                col_base, c_buf, row_stride, plane_bytes, off0, off1, r, tp,
                _mm256_setzero_si256(), opt_q1_acc, va1_inv);
        } else {
            v3b_inv_g2_lo9_inner<V3bInnerScale::Unit, HasQ1>(
                col_base, c_buf, row_stride, plane_bytes, off0, off1, r, tp,
                _mm256_setzero_si256(), opt_q1_acc, va1_inv);
        }
    }
}

template <V3bScaleMode Mode, bool HasQ1>
CHEETAH_FORCE_INLINE void v3b_taylor16_unexpand_scatter_unscale_strip_avx2(uint8_t* __restrict col_base,
                                                                           uint8_t* __restrict c_buf,
                                                                           size_t row_stride,
                                                                           size_t plane_bytes,
                                                                           size_t n32,
                                                                           const uint8_t* __restrict inv_pow_tab_a1,
                                                                           uint8_t* __restrict opt_q1_acc,
                                                                           uint8_t a1_inv) noexcept {
    // k = 0: scale is inv_pow_tab_a1[0] == 1, untouched by Taylor_16
    std::memcpy(col_base, c_buf, n32);
    if constexpr (HasQ1) {
        gf8_xor_scale_acc_avx2(opt_q1_acc, c_buf, n32, a1_inv);
    }
    // Tile in 128B chunks (256 * 128B = 32 KiB <= L1d!) across 4 spill-free passes
    for (size_t off0 = 0u; off0 < n32; off0 += 128u) {
        const size_t off1 = (off0 + 128u <= n32) ? (off0 + 128u) : n32;
        v3b_inv_g1_hi9_avx2<Mode, HasQ1>(col_base, c_buf, row_stride, plane_bytes, off0, off1,
                                         inv_pow_tab_a1, opt_q1_acc, a1_inv);
        v3b_inv_g1_lo8_avx2<Mode, HasQ1>(col_base, c_buf, row_stride, plane_bytes, off0, off1,
                                         inv_pow_tab_a1, opt_q1_acc, a1_inv);
        v3b_inv_g2_hi8_avx2<Mode, HasQ1>(col_base, c_buf, row_stride, plane_bytes, off0, off1,
                                         inv_pow_tab_a1, opt_q1_acc, a1_inv);
        v3b_inv_g2_lo9_avx2<Mode, HasQ1>(col_base, c_buf, row_stride, plane_bytes, off0, off1,
                                         inv_pow_tab_a1, opt_q1_acc, a1_inv);
    }
}

CHEETAH_NOINLINE_NOVEC void v3b_gather_scale_taylor16_tail_scalar(uint8_t* __restrict c_buf,
                                                                   const uint8_t* __restrict col_base,
                                                                   size_t row_stride,
                                                                   size_t start_off,
                                                                   size_t plane_bytes,
                                                                   const uint8_t* __restrict pow_tab_a1) noexcept {
    for (size_t off = start_off; off < plane_bytes; ++off) {
        uint8_t b[256];
        b[0] = col_base[off];
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
        for (uint32_t k = 1u; k < 256u; ++k) {
            b[k] = gf256_mul(col_base[static_cast<size_t>(k) * row_stride + off], pow_tab_a1[k]);
        }
        for (uint32_t m = 256u; m >= 32u; m >>= 1u) {
            const uint32_t half = m >> 1u;
            const uint32_t step = half >> 4u;
            for (uint32_t start = 0u; start < 256u; start += m) {
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
                for (uint32_t k = m; k > half; --k) {
                    const uint32_t idx = k - 1u;
                    b[start + idx - half + step] ^= b[start + idx];
                }
            }
        }
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
        for (uint32_t k = 0u; k < 256u; ++k) {
            c_buf[static_cast<size_t>(k) * plane_bytes + off] = b[k];
        }
    }
}

CHEETAH_NOINLINE_NOVEC void v3b_taylor16_unexpand_scatter_unscale_tail_scalar(uint8_t* __restrict col_base,
                                                                               uint8_t* __restrict c_buf,
                                                                               size_t row_stride,
                                                                               size_t start_off,
                                                                               size_t plane_bytes,
                                                                               const uint8_t* __restrict inv_pow_tab_a1,
                                                                               uint8_t* __restrict opt_q1_acc,
                                                                               uint8_t a1_inv) noexcept {
    for (size_t off = start_off; off < plane_bytes; ++off) {
        uint8_t b[256];
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
        for (uint32_t k = 0u; k < 256u; ++k) {
            b[k] = c_buf[static_cast<size_t>(k) * plane_bytes + off];
        }
        for (uint32_t m = 32u; m <= 256u; m <<= 1u) {
            const uint32_t half = m >> 1u;
            const uint32_t step = half >> 4u;
            for (uint32_t start = 0u; start < 256u; start += m) {
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
                for (uint32_t k = half; k < m; ++k) {
                    b[start + k - half + step] ^= b[start + k];
                }
            }
        }
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
        for (uint32_t k = 0u; k < 256u; ++k) {
            const uint8_t d = gf256_mul(b[k], inv_pow_tab_a1[k]);
            col_base[static_cast<size_t>(k) * row_stride + off] = d;
            if (opt_q1_acc != nullptr) {
                opt_q1_acc[static_cast<size_t>(k) * plane_bytes + off] ^= gf256_mul(d, a1_inv);
            }
        }
    }
}

}  // namespace

void v3b_gather_scale_taylor16_256_avx2(uint8_t* __restrict c_buf,
                                        const uint8_t* __restrict col_base,
                                        size_t row_stride,
                                        size_t plane_bytes,
                                        const uint8_t* __restrict pow_tab_a1) noexcept {
    if (plane_bytes == 0u) return;
    const size_t n32 = plane_bytes & ~size_t(31u);
    if (n32 > 0u) {
        if (pow_tab_a1[1] == 1u) {
            v3b_gather_scale_taylor16_strip_avx2<V3bScaleMode::Unit>(
                c_buf, col_base, row_stride, plane_bytes, n32, pow_tab_a1);
        } else if (pow_tab_a1[15] == 1u) {
            v3b_gather_scale_taylor16_strip_avx2<V3bScaleMode::ConstChain>(
                c_buf, col_base, row_stride, plane_bytes, n32, pow_tab_a1);
        } else {
            v3b_gather_scale_taylor16_strip_avx2<V3bScaleMode::General>(
                c_buf, col_base, row_stride, plane_bytes, n32, pow_tab_a1);
        }
    }
    if (n32 < plane_bytes) [[unlikely]] {
        v3b_gather_scale_taylor16_tail_scalar(
            c_buf, col_base, row_stride, n32, plane_bytes, pow_tab_a1);
    }
}

void v3b_taylor16_unexpand_scatter_unscale_256_avx2(uint8_t* __restrict col_base,
                                                    uint8_t* __restrict c_buf,
                                                    size_t row_stride,
                                                    size_t plane_bytes,
                                                    const uint8_t* __restrict inv_pow_tab_a1,
                                                    uint8_t* __restrict opt_q1_acc,
                                                    uint8_t a1_inv) noexcept {
    if (plane_bytes == 0u) return;
    const size_t n32 = plane_bytes & ~size_t(31u);
    if (n32 > 0u) {
        if (opt_q1_acc == nullptr) {
            if (inv_pow_tab_a1[1] == 1u) {
                v3b_taylor16_unexpand_scatter_unscale_strip_avx2<V3bScaleMode::Unit, false>(
                    col_base, c_buf, row_stride, plane_bytes, n32, inv_pow_tab_a1, nullptr, 0u);
            } else if (inv_pow_tab_a1[15] == 1u) {
                v3b_taylor16_unexpand_scatter_unscale_strip_avx2<V3bScaleMode::ConstChain, false>(
                    col_base, c_buf, row_stride, plane_bytes, n32, inv_pow_tab_a1, nullptr, 0u);
            } else {
                v3b_taylor16_unexpand_scatter_unscale_strip_avx2<V3bScaleMode::General, false>(
                    col_base, c_buf, row_stride, plane_bytes, n32, inv_pow_tab_a1, nullptr, 0u);
            }
        } else {
            if (inv_pow_tab_a1[1] == 1u) {
                v3b_taylor16_unexpand_scatter_unscale_strip_avx2<V3bScaleMode::Unit, true>(
                    col_base, c_buf, row_stride, plane_bytes, n32, inv_pow_tab_a1, opt_q1_acc, a1_inv);
            } else if (inv_pow_tab_a1[15] == 1u) {
                v3b_taylor16_unexpand_scatter_unscale_strip_avx2<V3bScaleMode::ConstChain, true>(
                    col_base, c_buf, row_stride, plane_bytes, n32, inv_pow_tab_a1, opt_q1_acc, a1_inv);
            } else {
                v3b_taylor16_unexpand_scatter_unscale_strip_avx2<V3bScaleMode::General, true>(
                    col_base, c_buf, row_stride, plane_bytes, n32, inv_pow_tab_a1, opt_q1_acc, a1_inv);
            }
        }
    }
    if (n32 < plane_bytes) [[unlikely]] {
        v3b_taylor16_unexpand_scatter_unscale_tail_scalar(
            col_base, c_buf, row_stride, n32, plane_bytes, inv_pow_tab_a1, opt_q1_acc, a1_inv);
    }
}

CHEETAH_NOINLINE void v3b_load_orbit_gf16_avx2(uint8_t* __restrict dst_lo,
                                                uint8_t* __restrict dst_hi,
                                                const uint8_t* __restrict src,
                                                size_t nbytes_plane,
                                                bool wire_is_planar,
                                                uint8_t toggle_a0) noexcept {
    if (toggle_a0 == 0u) {
        load_shard_gf16_planar_avx2(dst_lo, dst_hi, src, nbytes_plane, wire_is_planar);
        return;
    }
    const __m256i va = gf256_broadcast_u8(toggle_a0);
    if (wire_is_planar) {
        size_t off = 0;
        for (; off + 64u <= nbytes_plane; off += 64u) {
            const __m256i lo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 2u * off));
            const __m256i hi0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 2u * off + 32u));
            const __m256i lo1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 2u * off + 64u));
            const __m256i hi1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 2u * off + 96u));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_lo + off),
                                _mm256_xor_si256(lo0, _mm256_gf2p8mul_epi8(hi0, va)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_hi + off), hi0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_lo + off + 32u),
                                _mm256_xor_si256(lo1, _mm256_gf2p8mul_epi8(hi1, va)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_hi + off + 32u), hi1);
        }
        for (; off + 32u <= nbytes_plane; off += 32u) {
            const __m256i lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 2u * off));
            const __m256i hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 2u * off + 32u));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_lo + off),
                                _mm256_xor_si256(lo, _mm256_gf2p8mul_epi8(hi, va)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_hi + off), hi);
        }
        return;
    }
    for (size_t off = 0; off + 32u <= nbytes_plane; off += 32u) {
        const __m256i in0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 2u * off));
        const __m256i in1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 2u * off + 32u));
        const PlanarVec32 p = tower_deinterleave_64B(in0, in1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_lo + off),
                            _mm256_xor_si256(p.lo, _mm256_gf2p8mul_epi8(p.hi, va)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_hi + off), p.hi);
    }
}

namespace {

template <bool NtStore>
CHEETAH_NOINLINE void v3b_store_orbit_gf16_impl(uint8_t* __restrict dst,
                                                 const uint8_t* __restrict src_lo,
                                                 const uint8_t* __restrict src_hi,
                                                 size_t nbytes_plane,
                                                 bool wire_is_planar,
                                                 uint8_t toggle_a0) noexcept {
    const __m256i va = gf256_broadcast_u8(toggle_a0);
    if (wire_is_planar) {
        size_t off = 0;
        for (; off + 64u <= nbytes_plane; off += 64u) {
            const __m256i lo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_lo + off));
            const __m256i hi0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_hi + off));
            const __m256i lo1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_lo + off + 32u));
            const __m256i hi1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_hi + off + 32u));
            store_256<NtStore>(dst + 2u * off, _mm256_xor_si256(lo0, _mm256_gf2p8mul_epi8(hi0, va)));
            store_256<NtStore>(dst + 2u * off + 32u, hi0);
            store_256<NtStore>(dst + 2u * off + 64u, _mm256_xor_si256(lo1, _mm256_gf2p8mul_epi8(hi1, va)));
            store_256<NtStore>(dst + 2u * off + 96u, hi1);
        }
        for (; off + 32u <= nbytes_plane; off += 32u) {
            const __m256i lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_lo + off));
            const __m256i hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_hi + off));
            store_256<NtStore>(dst + 2u * off, _mm256_xor_si256(lo, _mm256_gf2p8mul_epi8(hi, va)));
            store_256<NtStore>(dst + 2u * off + 32u, hi);
        }
        return;
    }
    for (size_t off = 0; off + 32u <= nbytes_plane; off += 32u) {
        const __m256i lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_lo + off));
        const __m256i hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_hi + off));
        const PlanarVec32 p{_mm256_xor_si256(lo, _mm256_gf2p8mul_epi8(hi, va)), hi};
        __m256i out0, out1;
        tower_interleave_64B(p, out0, out1);
        store_256<NtStore>(dst + 2u * off, out0);
        store_256<NtStore>(dst + 2u * off + 32u, out1);
    }
}

template <bool NtStore>
CHEETAH_NOINLINE void v3b_reveal_store_orbit_impl(uint8_t* __restrict dst,
                                                   const uint8_t* __restrict src_lo,
                                                   const uint8_t* __restrict src_hi,
                                                   size_t nbytes_plane,
                                                   bool wire_is_planar,
                                                   const TowerTwiddle& tw,
                                                   uint8_t toggle_a0) noexcept {
    const volatile uint8_t kv[4] = {tw.k0, tw.k1, tw.k2, toggle_a0};
    for (size_t off = 0; off + 32u <= nbytes_plane; off += 32u) {
        const PlanarVec32 in{
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_lo + off)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_hi + off))
        };
        PlanarVec32 p = tower_mul_general_vec(
            in, gf256_broadcast_u8(kv[0]), gf256_broadcast_u8(kv[1]), gf256_broadcast_u8(kv[2]));
        if (toggle_a0 != 0u) {
            p.lo = _mm256_xor_si256(p.lo, _mm256_gf2p8mul_epi8(p.hi, gf256_broadcast_u8(kv[3])));
        }
        if (wire_is_planar) {
            store_256<NtStore>(dst + 2u * off, p.lo);
            store_256<NtStore>(dst + 2u * off + 32u, p.hi);
        } else {
            __m256i out0, out1;
            tower_interleave_64B(p, out0, out1);
            store_256<NtStore>(dst + 2u * off, out0);
            store_256<NtStore>(dst + 2u * off + 32u, out1);
        }
    }
}

}  // namespace

void v3b_store_orbit_gf16_avx2(uint8_t* __restrict dst,
                               const uint8_t* __restrict src_lo,
                               const uint8_t* __restrict src_hi,
                               size_t nbytes_plane,
                               bool wire_is_planar,
                               uint8_t toggle_a0,
                               bool use_nt_stores) noexcept {
    if (toggle_a0 == 0u) {
        store_shard_gf16_planar_avx2(dst, src_lo, src_hi, nbytes_plane, wire_is_planar, use_nt_stores);
        return;
    }
    if (use_nt_stores) v3b_store_orbit_gf16_impl<true>(dst, src_lo, src_hi, nbytes_plane, wire_is_planar, toggle_a0);
    else v3b_store_orbit_gf16_impl<false>(dst, src_lo, src_hi, nbytes_plane, wire_is_planar, toggle_a0);
}

CHEETAH_NOINLINE void v3b_load_orbit_weighted_gf16_avx2(uint8_t* __restrict dst_lo,
                                                         uint8_t* __restrict dst_hi,
                                                         const uint8_t* __restrict src,
                                                         size_t nbytes_plane,
                                                         bool wire_is_planar,
                                                         uint8_t toggle_a0,
                                                         const TowerTwiddle& tw) noexcept {
    const volatile uint8_t kv[4] = {tw.k0, tw.k1, tw.k2, toggle_a0};
    for (size_t off = 0; off + 32u <= nbytes_plane; off += 32u) {
        PlanarVec32 p;
        if (wire_is_planar) {
            p.lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 2u * off));
            p.hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 2u * off + 32u));
        } else {
            const __m256i in0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 2u * off));
            const __m256i in1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 2u * off + 32u));
            p = tower_deinterleave_64B(in0, in1);
        }
        if (toggle_a0 != 0u) {
            p.lo = _mm256_xor_si256(p.lo, _mm256_gf2p8mul_epi8(p.hi, gf256_broadcast_u8(kv[3])));
        }
        const PlanarVec32 out = tower_mul_general_vec(
            p, gf256_broadcast_u8(kv[0]), gf256_broadcast_u8(kv[1]), gf256_broadcast_u8(kv[2]));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_lo + off), out.lo);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_hi + off), out.hi);
    }
}

void v3b_reveal_store_orbit_gf16_avx2(uint8_t* __restrict dst,
                                      const uint8_t* __restrict src_lo,
                                      const uint8_t* __restrict src_hi,
                                      size_t nbytes_plane,
                                      bool wire_is_planar,
                                      const TowerTwiddle& tw,
                                      uint8_t toggle_a0,
                                      bool use_nt_stores) noexcept {
    if (use_nt_stores) v3b_reveal_store_orbit_impl<true>(dst, src_lo, src_hi, nbytes_plane, wire_is_planar, tw, toggle_a0);
    else v3b_reveal_store_orbit_impl<false>(dst, src_lo, src_hi, nbytes_plane, wire_is_planar, tw, toggle_a0);
}

// Fused 2-stage planar GF(2^16) Tower Radix-4 butterflies (14 YMM live, 0 spills!)
CHEETAH_NOINLINE void tower_r4_fwd_planar_avx2(uint8_t* lo0, uint8_t* hi0,
                                                uint8_t* lo1, uint8_t* hi1,
                                                uint8_t* lo2, uint8_t* hi2,
                                                uint8_t* lo3, uint8_t* hi3,
                                                size_t nbytes,
                                                const TowerTwiddle& tw_hi,
                                                const TowerTwiddle& tw_0,
                                                const TowerTwiddle& tw_1) noexcept {
    const volatile uint8_t kv[9] = {
        tw_hi.k0, tw_hi.k1, tw_hi.k2,
        tw_0.k0,  tw_0.k1,  tw_0.k2,
        tw_1.k0,  tw_1.k1,  tw_1.k2
    };
    for (size_t off = 0; off + 32u <= nbytes; off += 32u) {
        PlanarVec32 x0{
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo0 + off)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi0 + off))
        };
        PlanarVec32 x1{
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo1 + off)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi1 + off))
        };
        PlanarVec32 x2{
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo2 + off)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi2 + off))
        };
        PlanarVec32 x3{
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo3 + off)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi3 + off))
        };
        // Stage s+1 (top): (x0, x2) and (x1, x3) with tw_hi
        {
            const __m256i k0 = gf256_broadcast_u8(kv[0]);
            const __m256i k1 = gf256_broadcast_u8(kv[1]);
            const __m256i k2 = gf256_broadcast_u8(kv[2]);
            const PlanarVec32 p2 = tower_mul_general_vec(x2, k0, k1, k2);
            x0 = tower_xor_vec(x0, p2);
            x2 = tower_xor_vec(x2, x0);
            const PlanarVec32 p3 = tower_mul_general_vec(x3, k0, k1, k2);
            x1 = tower_xor_vec(x1, p3);
            x3 = tower_xor_vec(x3, x1);
        }
        // Stage s (bottom): (x0, x1) with tw_0, (x2, x3) with tw_1
        {
            const PlanarVec32 p1 = tower_mul_general_vec(
                x1, gf256_broadcast_u8(kv[3]), gf256_broadcast_u8(kv[4]), gf256_broadcast_u8(kv[5]));
            x0 = tower_xor_vec(x0, p1);
            x1 = tower_xor_vec(x1, x0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(lo0 + off), x0.lo);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(hi0 + off), x0.hi);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(lo1 + off), x1.lo);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(hi1 + off), x1.hi);
        }
        {
            const PlanarVec32 p3 = tower_mul_general_vec(
                x3, gf256_broadcast_u8(kv[6]), gf256_broadcast_u8(kv[7]), gf256_broadcast_u8(kv[8]));
            x2 = tower_xor_vec(x2, p3);
            x3 = tower_xor_vec(x3, x2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(lo2 + off), x2.lo);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(hi2 + off), x2.hi);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(lo3 + off), x3.lo);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(hi3 + off), x3.hi);
        }
    }
}

CHEETAH_NOINLINE void tower_r4_inv_planar_avx2(uint8_t* lo0, uint8_t* hi0,
                                                uint8_t* lo1, uint8_t* hi1,
                                                uint8_t* lo2, uint8_t* hi2,
                                                uint8_t* lo3, uint8_t* hi3,
                                                size_t nbytes,
                                                const TowerTwiddle& tw_hi,
                                                const TowerTwiddle& tw_0,
                                                const TowerTwiddle& tw_1) noexcept {
    const volatile uint8_t kv[9] = {
        tw_hi.k0, tw_hi.k1, tw_hi.k2,
        tw_0.k0,  tw_0.k1,  tw_0.k2,
        tw_1.k0,  tw_1.k1,  tw_1.k2
    };
    for (size_t off = 0; off + 32u <= nbytes; off += 32u) {
        PlanarVec32 x0{
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo0 + off)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi0 + off))
        };
        PlanarVec32 x1{
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo1 + off)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi1 + off))
        };
        PlanarVec32 x2{
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo2 + off)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi2 + off))
        };
        PlanarVec32 x3{
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo3 + off)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi3 + off))
        };
        // Inverse Stage s (bottom): (x0, x1) with tw_0, (x2, x3) with tw_1
        {
            x1 = tower_xor_vec(x1, x0);
            const PlanarVec32 p1 = tower_mul_general_vec(
                x1, gf256_broadcast_u8(kv[3]), gf256_broadcast_u8(kv[4]), gf256_broadcast_u8(kv[5]));
            x0 = tower_xor_vec(x0, p1);
        }
        {
            x3 = tower_xor_vec(x3, x2);
            const PlanarVec32 p3 = tower_mul_general_vec(
                x3, gf256_broadcast_u8(kv[6]), gf256_broadcast_u8(kv[7]), gf256_broadcast_u8(kv[8]));
            x2 = tower_xor_vec(x2, p3);
        }
        // Inverse Stage s+1 (top): (x0, x2) and (x1, x3) with tw_hi
        {
            const __m256i k0 = gf256_broadcast_u8(kv[0]);
            const __m256i k1 = gf256_broadcast_u8(kv[1]);
            const __m256i k2 = gf256_broadcast_u8(kv[2]);
            x2 = tower_xor_vec(x2, x0);
            const PlanarVec32 p2 = tower_mul_general_vec(x2, k0, k1, k2);
            x0 = tower_xor_vec(x0, p2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(lo0 + off), x0.lo);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(hi0 + off), x0.hi);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(lo2 + off), x2.lo);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(hi2 + off), x2.hi);
            x3 = tower_xor_vec(x3, x1);
            const PlanarVec32 p3 = tower_mul_general_vec(x3, k0, k1, k2);
            x1 = tower_xor_vec(x1, p3);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(lo1 + off), x1.lo);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(hi1 + off), x1.hi);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(lo3 + off), x3.lo);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(hi3 + off), x3.hi);
        }
    }
}

// ============================================================================
// 32-Lane VEX GFNI Hasse Log-Derivative & Variant 3B Quadratic-Factor Locator
// ============================================================================

CHEETAH_NOINLINE void hasse_log_deriv_gfni(const uint8_t* __restrict beta_256,
                                            const uint8_t* __restrict beta2_256,
                                            const uint8_t* __restrict t_e,
                                            const uint8_t* __restrict n_e,
                                            size_t n_e_orb,
                                            uint8_t* __restrict out_log_der_256) noexcept {
    if (n_e_orb == 0u) {
        std::memset(out_log_der_256, 0, 256u);
        return;
    }
    const __m256i v_ident = _mm256_set1_epi64x(static_cast<long long>(kGF256AffineIdentity));
    // Process 64 beta points (2 YMMs) per outer pass -> 11 YMMs live, 0 spills!
    for (uint32_t blk = 0u; blk < 256u; blk += 64u) {
        const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(beta_256 + blk));
        const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(beta_256 + blk + 32u));
        const __m256i b2_0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(beta2_256 + blk));
        const __m256i b2_1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(beta2_256 + blk + 32u));
        __m256i acc0 = _mm256_setzero_si256();
        __m256i acc1 = _mm256_setzero_si256();
        for (size_t i = 0; i < n_e_orb; ++i) {
            const __m256i vt = gf256_broadcast_u8(t_e[i]);
            const __m256i vn = gf256_broadcast_u8(n_e[i]);
            const __m256i d0 = _mm256_xor_si256(_mm256_xor_si256(b2_0, vn), _mm256_gf2p8mul_epi8(b0, vt));
            const __m256i d1 = _mm256_xor_si256(_mm256_xor_si256(b2_1, vn), _mm256_gf2p8mul_epi8(b1, vt));
            const __m256i inv0 = _mm256_gf2p8affineinv_epi64_epi8(d0, v_ident, 0);
            const __m256i inv1 = _mm256_gf2p8affineinv_epi64_epi8(d1, v_ident, 0);
            acc0 = _mm256_xor_si256(acc0, _mm256_gf2p8mul_epi8(vt, inv0));
            acc1 = _mm256_xor_si256(acc1, _mm256_gf2p8mul_epi8(vt, inv1));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_log_der_256 + blk), acc0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_log_der_256 + blk + 32u), acc1);
    }
}

namespace {

CHEETAH_NOINLINE void v3b_quad_prod32_gfni(const uint8_t* __restrict xlo_p,
                                            const uint8_t* __restrict xhi_p,
                                            const uint8_t* __restrict x2lo_p,
                                            const uint8_t* __restrict x2hi_p,
                                            const uint8_t* __restrict t_e,
                                            const uint8_t* __restrict n_e,
                                            size_t n_e_orb,
                                            uint8_t alpha,
                                            uint16_t* __restrict scratch_lam32) noexcept {
    const __m256i xlo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xlo_p));
    const __m256i xhi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xhi_p));
    const __m256i x2lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x2lo_p));
    const __m256i x2hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x2hi_p));
    const __m256i valpha = gf256_broadcast_u8(alpha);
    const __m256i vone = _mm256_set1_epi8(1);
    const __m256i vzero = _mm256_setzero_si256();
    __m256i acc_lo = vone;
    __m256i acc_hi = vzero;
    for (size_t e = 0; e < n_e_orb; ++e) {
        const __m256i vt = gf256_broadcast_u8(t_e[e]);
        const __m256i vn = gf256_broadcast_u8(n_e[e]);
        __m256i qlo = _mm256_xor_si256(_mm256_xor_si256(x2lo, vn), _mm256_gf2p8mul_epi8(xlo, vt));
        const __m256i qhi = _mm256_xor_si256(x2hi, _mm256_gf2p8mul_epi8(xhi, vt));
        // Replace unique self-term q_e(x_e) == 0 with 1 = (1, 0) for exact Lambda'(x_e)!
        const __m256i zmask = _mm256_cmpeq_epi8(_mm256_or_si256(qlo, qhi), vzero);
        qlo = _mm256_xor_si256(qlo, _mm256_and_si256(zmask, vone));
        const __m256i p0 = _mm256_gf2p8mul_epi8(acc_lo, qlo);
        const __m256i p1 = _mm256_gf2p8mul_epi8(acc_hi, qhi);
        const __m256i p2 = _mm256_gf2p8mul_epi8(_mm256_xor_si256(acc_lo, acc_hi),
                                                _mm256_xor_si256(qlo, qhi));
        acc_lo = _mm256_xor_si256(p0, _mm256_gf2p8mul_epi8(p1, valpha));
        acc_hi = _mm256_xor_si256(p0, p2);
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(scratch_lam32), acc_lo);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(scratch_lam32 + 16u), acc_hi);
}

CHEETAH_NOINLINE void v3b_quad_finalize32_gfni(const uint8_t* __restrict a1_32,
                                                const uint8_t* __restrict erased_32,
                                                bool has_punctured_zero_coset,
                                                uint8_t alpha,
                                                uint16_t* __restrict inout_lam32,
                                                uint16_t* __restrict out_inv32) noexcept {
    const __m256i vzero = _mm256_setzero_si256();
    const __m256i va1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a1_32));
    const __m256i valpha = gf256_broadcast_u8(alpha);
    const __m256i v_ident = _mm256_set1_epi64x(static_cast<long long>(kGF256AffineIdentity));
    __m256i alo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(inout_lam32));
    __m256i ahi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(inout_lam32 + 16u));

    if (has_punctured_zero_coset) {
        alo = _mm256_gf2p8mul_epi8(alo, va1);
        ahi = _mm256_gf2p8mul_epi8(ahi, va1);
    }
    // Zero out any zero-coset (a1 == 0) slots cleanly.
    const __m256i nz_a1 = _mm256_andnot_si256(_mm256_cmpeq_epi8(va1, vzero), _mm256_set1_epi8(-1));
    alo = _mm256_and_si256(alo, nz_a1);
    ahi = _mm256_and_si256(ahi, nz_a1);

    // Erased slots: derivative includes self-term q_p'(x_p) = a1, then invert in GF(2^16)!
    const __m256i dlo = _mm256_gf2p8mul_epi8(alo, va1);
    const __m256i dhi = _mm256_gf2p8mul_epi8(ahi, va1);
    const __m256i dsum = _mm256_xor_si256(dlo, dhi);
    const __m256i norm = _mm256_xor_si256(
        _mm256_gf2p8mul_epi8(dlo, dsum),
        _mm256_gf2p8mul_epi8(_mm256_gf2p8mul_epi8(dhi, dhi), valpha));
    const __m256i inv_norm = _mm256_gf2p8affineinv_epi64_epi8(norm, v_ident, 0);
    const __m256i inv_lo = _mm256_gf2p8mul_epi8(dsum, inv_norm);
    const __m256i inv_hi = _mm256_gf2p8mul_epi8(dhi, inv_norm);

    const __m256i er_bytes = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(erased_32));
    const __m256i is_surv = _mm256_cmpeq_epi8(er_bytes, vzero);
    const __m256i lam_lo = _mm256_and_si256(alo, is_surv);
    const __m256i lam_hi = _mm256_and_si256(ahi, is_surv);
    const __m256i rec_lo = _mm256_andnot_si256(is_surv, inv_lo);
    const __m256i rec_hi = _mm256_andnot_si256(is_surv, inv_hi);

    __m256i l0, l1, r0, r1;
    tower_interleave_64B(PlanarVec32{lam_lo, lam_hi}, l0, l1);
    tower_interleave_64B(PlanarVec32{rec_lo, rec_hi}, r0, r1);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(inout_lam32), l0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(inout_lam32 + 16u), l1);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_inv32), r0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_inv32 + 16u), r1);
}

}  // namespace

void v3b_quadratic_locator_gfni(const uint8_t* __restrict orb_xlo,
                                const uint8_t* __restrict orb_xhi,
                                const uint8_t* __restrict orb_x2lo,
                                const uint8_t* __restrict orb_x2hi,
                                const uint8_t* __restrict orb_a1,
                                uint32_t n_orbits,
                                const uint8_t* __restrict t_e,
                                const uint8_t* __restrict n_e,
                                size_t n_e_orb,
                                const uint8_t* __restrict active_erased,
                                bool has_punctured_zero_coset,
                                uint8_t alpha,
                                uint16_t* __restrict out_lam,
                                uint16_t* __restrict out_lam_d_inv) noexcept {
    for (uint32_t pos = 0u; pos + 32u <= n_orbits; pos += 32u) {
        v3b_quad_prod32_gfni(orb_xlo + pos, orb_xhi + pos, orb_x2lo + pos, orb_x2hi + pos,
                             t_e, n_e, n_e_orb, alpha, out_lam + pos);
        v3b_quad_finalize32_gfni(orb_a1 + pos, active_erased + pos,
                                 has_punctured_zero_coset, alpha,
                                 out_lam + pos, out_lam_d_inv + pos);
    }
}

// ============================================================================
// Active-Parent & Full-Field FWHT Locator Evaluator over GF(2^16) (mod 65535)
// 16-lane spill-free VEX AVX2 uint16_t implementation (0 divisions, L1d-blocked!)
// ============================================================================

namespace {

CHEETAH_NOINLINE_NOVEC
void fwht_u16_small_scalar(uint16_t* arr, uint32_t blk_n) noexcept {
    constexpr uint32_t kMod = 65535u;
    for (uint32_t h = 1u; h < blk_n && h < 16u; h <<= 1) {
        const uint32_t step = h << 1;
        for (uint32_t i = 0u; i < blk_n; i += step) {
            for (uint32_t j = i; j < i + h; ++j) {
                const uint32_t a = arr[j];
                const uint32_t b = arr[j + h];
                uint32_t s = a + b;
                if (s >= kMod) s -= kMod;
                const uint32_t d = (a >= b) ? (a - b) : (a + kMod - b);
                arr[j] = static_cast<uint16_t>(s);
                arr[j + h] = static_cast<uint16_t>(d);
            }
        }
    }
}

// 16-lane register-resident AVX2 butterflies for stages h = 1, 2, 4, 8 mod 65535 (10 YMMs, 0 spills!)
CHEETAH_NOINLINE void fwht_u16_small_avx2(uint16_t* arr, uint32_t blk_n) noexcept {
    if (blk_n < 16u) {
        fwht_u16_small_scalar(arr, blk_n);
        return;
    }
    const __m256i all_ones = _mm256_set1_epi16(-1);
    const __m256i one = _mm256_set1_epi16(1);
    auto bfly = [&](__m256i v, __m256i w, __m256i& out_s, __m256i& out_d) noexcept {
        const __m256i s_raw = _mm256_add_epi16(v, w);
        const __m256i s_cmp = _mm256_cmpeq_epi16(_mm256_adds_epu16(v, w), all_ones);
        out_s = _mm256_sub_epi16(s_raw, s_cmp);
        const __m256i d_raw = _mm256_sub_epi16(w, v);
        const __m256i bor = _mm256_min_epu16(_mm256_subs_epu16(v, w), one);
        out_d = _mm256_sub_epi16(d_raw, bor);
    };
    for (uint32_t i = 0u; i < blk_n; i += 16u) {
        __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(arr + i));
        __m256i s, d;
        // Stage h = 1: swap adjacent u16 pairs
        bfly(v, _mm256_shufflehi_epi16(_mm256_shufflelo_epi16(v, 0xB1), 0xB1), s, d);
        v = _mm256_blend_epi16(s, d, 0xAA);
        // Stage h = 2: swap adjacent u32 pairs
        bfly(v, _mm256_shuffle_epi32(v, 0xB1), s, d);
        v = _mm256_blend_epi16(s, d, 0xCC);
        // Stage h = 4: swap 64-bit halves
        bfly(v, _mm256_shuffle_epi32(v, 0x4E), s, d);
        v = _mm256_blend_epi16(s, d, 0xF0);
        // Stage h = 8: swap 128-bit lanes
        bfly(v, _mm256_permute2x128_si256(v, v, 0x01), s, d);
        v = _mm256_permute2x128_si256(s, d, 0x30);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(arr + i), v);
    }
}

CHEETAH_NOINLINE void fwht_stage_u16_avx2(uint16_t* __restrict lo,
                                           uint16_t* __restrict hi,
                                           uint32_t count) noexcept {
    const __m256i all_ones = _mm256_set1_epi16(-1);
    const __m256i one = _mm256_set1_epi16(1);
    for (uint32_t j = 0u; j < count; j += 16u) {
        const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + j));
        const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + j));
        const __m256i s_raw = _mm256_add_epi16(a, b);
        const __m256i s_cmp = _mm256_cmpeq_epi16(_mm256_adds_epu16(a, b), all_ones);
        const __m256i s = _mm256_sub_epi16(s_raw, s_cmp);
        const __m256i d_raw = _mm256_sub_epi16(a, b);
        const __m256i bor = _mm256_min_epu16(_mm256_subs_epu16(b, a), one);
        const __m256i d = _mm256_sub_epi16(d_raw, bor);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(lo + j), s);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(hi + j), d);
    }
}

CHEETAH_NOINLINE void fwht_mul_mod65535_u16_avx2(uint16_t* __restrict dst,
                                                  const uint16_t* __restrict ker,
                                                  uint32_t n) noexcept {
    const __m256i all_ones = _mm256_set1_epi16(-1);
    uint32_t i = 0u;
    for (; i + 16u <= n; i += 16u) {
        const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
        const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ker + i));
        const __m256i lo = _mm256_mullo_epi16(a, b);
        const __m256i hi = _mm256_mulhi_epu16(a, b);
        const __m256i lo_red = _mm256_andnot_si256(_mm256_cmpeq_epi16(lo, all_ones), lo);
        const __m256i s_raw = _mm256_add_epi16(lo_red, hi);
        const __m256i s_cmp = _mm256_cmpeq_epi16(_mm256_adds_epu16(lo_red, hi), all_ones);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_sub_epi16(s_raw, s_cmp));
    }
    for (; i < n; ++i) {
        const uint32_t p = static_cast<uint32_t>(dst[i]) * static_cast<uint32_t>(ker[i]);
        uint32_t r = (p & 65535u) + (p >> 16);
        r = (r & 65535u) + (r >> 16);
        if (r >= 65535u) r -= 65535u;
        dst[i] = static_cast<uint16_t>(r);
    }
}

void fwht_mod65535_u16(uint16_t* arr, uint32_t n) noexcept {
    // L1d-cache-blocked bottom stages (4096 uint16_t = 8 KiB per block!)
    const uint32_t blk_n = min_u32(n, 4096u);
    for (uint32_t base = 0u; base < n; base += blk_n) {
        uint16_t* bptr = arr + base;
        fwht_u16_small_avx2(bptr, blk_n);
        for (uint32_t h = 16u; h < blk_n; h <<= 1) {
            const uint32_t step = h << 1;
            for (uint32_t i = 0u; i < blk_n; i += step) {
                fwht_stage_u16_avx2(bptr + i, bptr + i + h, h);
            }
        }
    }
    // Top stages above L1d block
    for (uint32_t h = blk_n; h < n; h <<= 1) {
        const uint32_t step = h << 1;
        for (uint32_t i = 0u; i < n; i += step) {
            fwht_stage_u16_avx2(arr + i, arr + i + h, h);
        }
    }
}

}  // namespace

void fwht_mod65535(uint32_t* arr, uint32_t n, uint16_t* tmp_u16) noexcept {
    // Fast 16-lane AVX2 implementation using caller-supplied uint16_t scratch (zero large stack arrays).
    if (tmp_u16 != nullptr && n <= 65536u) {
        for (uint32_t i = 0u; i < n; ++i) tmp_u16[i] = static_cast<uint16_t>(arr[i]);
        fwht_mod65535_u16(tmp_u16, n);
        for (uint32_t i = 0u; i < n; ++i) arr[i] = tmp_u16[i];
        return;
    }
    constexpr uint32_t kMod = 65535u;
    for (uint32_t h = 1u; h < n; h <<= 1) {
        const uint32_t step = h << 1;
        for (uint32_t i = 0u; i < n; i += step) {
            for (uint32_t j = i; j < i + h; ++j) {
                const uint32_t a = arr[j];
                const uint32_t b = arr[j + h];
                uint32_t s = a + b;
                if (s >= kMod) s -= kMod;
                const uint32_t d = (a >= b) ? (a - b) : (a + kMod - b);
                arr[j] = s;
                arr[j + h] = d;
            }
        }
    }
}


void fwht_locator_logs_all_gf16(const FwhtGF16Table& tab,
                                const uint16_t* erased_pts, size_t num_erased,
                                uint16_t* out_log_u16) noexcept {
    std::memset(out_log_u16, 0, 65536u * sizeof(uint16_t));
    if (num_erased == 0u) return;
    for (size_t i = 0; i < num_erased; ++i) {
        out_log_u16[erased_pts[i]] += 1u;
    }
    fwht_mod65535_u16(out_log_u16, 65536u);
    fwht_mul_mod65535_u16_avx2(out_log_u16, tab.fwht_kernel, 65536u);
    fwht_mod65535_u16(out_log_u16, 65536u);
}

void fwht_locator_all_values_gf16(const FwhtGF16Table& tab,
                                  const uint16_t* erased_pts, size_t num_erased,
                                  uint32_t* scratch_u32, uint16_t* out_u16) noexcept {
    if (num_erased == 0u) {
        for (uint32_t i = 0u; i < 65536u; ++i) out_u16[i] = 1u;
        return;
    }
    uint16_t* buf = reinterpret_cast<uint16_t*>(scratch_u32);
    fwht_locator_logs_all_gf16(tab, erased_pts, num_erased, buf);
    const uint16_t* exp_tbl = tab.exp_val;
    for (uint32_t i = 0u; i < 65536u; ++i) {
        out_u16[i] = exp_tbl[buf[i]];
    }
}

void fwht_locator_active_parent_gf16(const FwhtGF16Table& tab,
                                     const uint16_t* log_by_idx,
                                     const uint16_t* kernel_scaled,
                                     uint32_t n_pts,
                                     const uint32_t* erased_idx, size_t num_erased,
                                     uint32_t* scratch_u32, uint16_t* out_u16) noexcept {
    if (num_erased == 0u) {
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
        for (uint32_t i = 0u; i < n_pts; ++i) out_u16[i] = 1u;
        return;
    }
    uint16_t* buf = reinterpret_cast<uint16_t*>(scratch_u32);
    if (num_erased <= 12u) {
        std::memset(buf, 0, static_cast<size_t>(n_pts) * sizeof(uint16_t));
        for (size_t k = 0; k < num_erased; ++k) {
            const uint32_t e = erased_idx[k];
            for (uint32_t i = 0u; i < n_pts; ++i) {
                uint32_t s = static_cast<uint32_t>(buf[i]) + static_cast<uint32_t>(log_by_idx[i ^ e]);
                if (s >= 65535u) s -= 65535u;
                buf[i] = static_cast<uint16_t>(s);
            }
        }
        const uint16_t* exp_tbl = tab.exp_val;
        for (uint32_t i = 0u; i < n_pts; ++i) {
            out_u16[i] = exp_tbl[buf[i]];
        }
        return;
    }
    std::memset(buf, 0, static_cast<size_t>(n_pts) * sizeof(uint16_t));
    for (size_t k = 0; k < num_erased; ++k) {
        buf[erased_idx[k]] = 1u;
    }
    fwht_mod65535_u16(buf, n_pts);
    fwht_mul_mod65535_u16_avx2(buf, kernel_scaled, n_pts);
    fwht_mod65535_u16(buf, n_pts);
    const uint16_t* exp_tbl = tab.exp_val;
    for (uint32_t i = 0u; i < n_pts; ++i) {
        out_u16[i] = exp_tbl[buf[i]];
    }
}



}  // namespace

const R2AKernelTable& r2a_kernels_avx2_gfni() noexcept {
    static constexpr R2AKernelTable kTable = {
        "AVX2+GFNI",
        &gf8_r2_fwd_loop,
        &gf8_r2_inv_loop,
        &gf8_r4_cantor_fwd_loop,
        &gf8_r4_cantor_inv_loop,
        &gf8_r4_decoupled_f4_fwd_loop,
        &gf8_r4_decoupled_f4_inv_loop,
        &gf8_r8_fwd_loop,
        &gf8_r8_inv_loop,
        &gf8_lch_fft_slab,
        &gf8_lch_ifft_slab,
        &gf8_lch_formal_deriv_slab,
        &taylor_expand_binomial_avx2,
        &taylor_unexpand_binomial_avx2,
        &monomial_to_cantor_gf256_avx2,
        &cantor_to_monomial_gf256_avx2,
        &gf8_xor_avx2,
        &gf8_scale_avx2,
        &gf8_xor_scale_acc_avx2,
        &v3b_rem_point_toggle_avx2,
        &v3b_gather_scale_256_avx2,
        &v3b_scatter_unscale_256_avx2,
        &v3b_load_orbit_gf16_avx2,
        &v3b_store_orbit_gf16_avx2,
        &v3b_load_orbit_weighted_gf16_avx2,
        &v3b_reveal_store_orbit_gf16_avx2,
        &tower_r4_fwd_planar_avx2,
        &tower_r4_inv_planar_avx2,
        &hasse_log_deriv_gfni,
        &v3b_quadratic_locator_gfni,
        &frob_fold_1mul_avx2,
        &frob_unfold_1mul_avx2,
        &tower_mul_planar_const_avx2,
        &tower_butterfly_fwd_planar_avx2,
        &tower_butterfly_inv_planar_avx2,
        &load_shard_gf16_planar_avx2,
        &store_shard_gf16_planar_avx2,
        &load_shard_gf32_planar_avx2,
        &store_shard_gf32_planar_avx2,
        &gf32_mul_planar_const_avx2,
        &v4b_rem_to_point_avx2,
        &v4b_point_to_rem_avx2,
        &fwht_mod65535,
        &fwht_locator_all_values_gf16,
        &fwht_locator_logs_all_gf16,
        &fwht_locator_active_parent_gf16,
        &sfence_avx2_gfni,
        &v3b_gather_scale_taylor16_256_avx2,
        &v3b_taylor16_unexpand_scatter_unscale_256_avx2,
        &m2c_16x16_grid_256_avx2,
        &c2m_16x16_grid_256_avx2,
    };
    return kTable;
}

}  // namespace fafft::r2a

#endif  // defined(__x86_64__) || defined(_M_X64)
