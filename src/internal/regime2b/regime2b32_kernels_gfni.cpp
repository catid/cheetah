// Strictly pure-POD VEX AVX2 + VEX GFNI leaf kernels for PhiLCH32 (GF(2^32)).
// ZERO STL headers, ZERO COMDATs (-fno-exceptions), ZERO EVEX, ZERO YMM spills!

#if defined(__x86_64__) || defined(_M_X64)

#include "regime2b32_kernels_gfni.hpp"
#include "regime2b_kernels_gfni.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

#include "cheetah_compiler.hpp"
#include "fafft/gf256.hpp"
#include "fafft/gf65536_tower.hpp"

namespace fafft::r2b32 {

namespace {

// Broadcast one byte from memory on demand (1 uop vpbroadcastb ymm, [mem]).
static CHEETAH_FORCE_INLINE __m256i bc_u8_mem(const uint8_t* p) noexcept {
    return _mm256_set1_epi8(static_cast<char>(*p));
}

// 3-mul GF(2^16) Karatsuba multiply loading twiddle bytes directly from memory
// so peak YMM pressure stays <= 10 registers across all GF(2^32) loops.
static CHEETAH_FORCE_INLINE PlanarVec32 mul16_mem_gfni(
    __m256i lo, __m256i hi, const TowerTwiddle* m) noexcept {
    const __m256i s = _mm256_xor_si256(lo, hi);
    const __m256i p0 = _mm256_gf2p8mul_epi8(lo, bc_u8_mem(&m->k0));
    const __m256i p1 = _mm256_gf2p8mul_epi8(hi, bc_u8_mem(&m->k1));
    const __m256i p2 = _mm256_gf2p8mul_epi8(s, bc_u8_mem(&m->k2));
    return PlanarVec32{_mm256_xor_si256(p0, p1), _mm256_xor_si256(p0, p2)};
}

// Prevent compiler from hoisting all 9 twiddle broadcasts out of 128B loops
// (which would occupy 9 of 16 YMMs and cause stack spills).
static CHEETAH_FORCE_INLINE const Tower32Twiddle* pin_tw_ptr(
    const Tower32Twiddle* p) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    asm volatile("" : "+r"(p));
#endif
    return p;
}

// Compute C = A * W on one 128B packet (a0, a1, a2, a3) for ImaginaryV / DiagonalV / General32.
// Peak live YMMs: 8 (ImaginaryV / DiagonalV), 10 (General32).
template <Twiddle32Kind Kind>
static CHEETAH_FORCE_INLINE void mul32_packet_gfni(__m256i a0,
                                                   __m256i a1,
                                                   __m256i a2,
                                                   __m256i a3,
                                                   const Tower32Twiddle* twp,
                                                   __m256i& c0,
                                                   __m256i& c1,
                                                   __m256i& c2,
                                                   __m256i& c3) noexcept {
    twp = pin_tw_ptr(twp);
    if constexpr (Kind == Twiddle32Kind::ImaginaryV) {
        const __m256i s0 = _mm256_xor_si256(a0, a2);
        const __m256i s1 = _mm256_xor_si256(a1, a3);
        const PlanarVec32 p1 = mul16_mem_gfni(a2, a3, &twp->m1);
        const PlanarVec32 p2 = mul16_mem_gfni(s0, s1, &twp->m2);
        c0 = p1.lo;
        c1 = p1.hi;
        c2 = p2.lo;
        c3 = p2.hi;
    } else if constexpr (Kind == Twiddle32Kind::DiagonalV) {
        const PlanarVec32 p0 = mul16_mem_gfni(a0, a1, &twp->m0);
        const PlanarVec32 p1 = mul16_mem_gfni(a2, a3, &twp->m1);
        c0 = _mm256_xor_si256(p0.lo, p1.lo);
        c1 = _mm256_xor_si256(p0.hi, p1.hi);
        c2 = p0.lo;
        c3 = p0.hi;
    } else {
        const PlanarVec32 p0 = mul16_mem_gfni(a0, a1, &twp->m0);
        const __m256i s0 = _mm256_xor_si256(a0, a2);
        const __m256i s1 = _mm256_xor_si256(a1, a3);
        const PlanarVec32 p1 = mul16_mem_gfni(a2, a3, &twp->m1);
        c0 = _mm256_xor_si256(p0.lo, p1.lo);
        c1 = _mm256_xor_si256(p0.hi, p1.hi);
        const PlanarVec32 p2 = mul16_mem_gfni(s0, s1, &twp->m2);
        c2 = _mm256_xor_si256(p0.lo, p2.lo);
        c3 = _mm256_xor_si256(p0.hi, p2.hi);
    }
}

// ============================================================================
// Forwarding Thunks to Certified Zero-Spill r2b_gfni Kernels (GF8 & GF16)
// ============================================================================

void gfni_tower16_r4_f4_fwd(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3,
                            const R2B32DecoupledF4& prep, size_t bytes) noexcept {
    r2b_gfni::DecoupledF4Prepared dp{};
    dp.mu0 = prep.mu0;
    dp.omega = prep.omega;
    dp.is_zero = prep.is_zero;
    dp.is_subfield = prep.is_subfield;
    dp.tw3[0] = prep.tw3[0];
    dp.tw3[1] = prep.tw3[1];
    dp.tw3[2] = prep.tw3[2];
    r2b_gfni::tower_r4_decoupled_f4_fwd_prepared(p0, p1, p2, p3, dp, bytes);
}

void gfni_tower16_r4_f4_inv(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3,
                            const R2B32DecoupledF4& prep, size_t bytes) noexcept {
    r2b_gfni::DecoupledF4Prepared dp{};
    dp.mu0 = prep.mu0;
    dp.omega = prep.omega;
    dp.is_zero = prep.is_zero;
    dp.is_subfield = prep.is_subfield;
    dp.tw3[0] = prep.tw3[0];
    dp.tw3[1] = prep.tw3[1];
    dp.tw3[2] = prep.tw3[2];
    r2b_gfni::tower_r4_decoupled_f4_inv_prepared(p0, p1, p2, p3, dp, bytes);
}

void gfni_tower16_r2_fwd(uint8_t* x, uint8_t* y, const TowerTwiddle& tw, size_t bytes) noexcept {
    r2b_gfni::tower_r2_fwd_gfni(x, y, tw, bytes, 0u, 2u);
}

void gfni_tower16_r2_inv(uint8_t* x, uint8_t* y, const TowerTwiddle& tw, size_t bytes) noexcept {
    r2b_gfni::tower_r2_inv_gfni(x, y, tw, bytes, 0u, 2u);
}

// ============================================================================
// Tier 2: Spill-Free GF(2^32) 128B Packet-Strided Kernels (<= 10 YMMs!)
// ============================================================================

template <Twiddle32Kind Kind>
CHEETAH_NOINLINE void tower32_scale_loop(uint8_t* dst,
                                         const uint8_t* src,
                                         const Tower32Twiddle& tw,
                                         size_t bytes) noexcept {
    const Tower32Twiddle* twp = &tw;
    for (size_t pos = 0; pos + 128u <= bytes; pos += 128u) {
        const auto* sp = reinterpret_cast<const __m256i*>(src + pos);
        auto* dp = reinterpret_cast<__m256i*>(dst + pos);
        const __m256i a0 = _mm256_loadu_si256(sp);
        const __m256i a1 = _mm256_loadu_si256(sp + 1);
        const __m256i a2 = _mm256_loadu_si256(sp + 2);
        const __m256i a3 = _mm256_loadu_si256(sp + 3);
        __m256i c0, c1, c2, c3;
        mul32_packet_gfni<Kind>(a0, a1, a2, a3, twp, c0, c1, c2, c3);
        _mm256_storeu_si256(dp, c0);
        _mm256_storeu_si256(dp + 1, c1);
        _mm256_storeu_si256(dp + 2, c2);
        _mm256_storeu_si256(dp + 3, c3);
    }
}

void gfni_tower32_scale(uint8_t* dst,
                        const uint8_t* src,
                        const Tower32Twiddle& tw,
                        size_t bytes) noexcept {
    switch (tw.kind) {
        case Twiddle32Kind::Zero:
            std::memset(dst, 0, bytes);
            return;
        case Twiddle32Kind::One:
            if (dst != src) r2b_gfni::copy_mem_avx2(dst, src, bytes);
            return;
        case Twiddle32Kind::GF256:
        case Twiddle32Kind::GF65536:
            r2b_gfni::tower_scale_mem_gfni(dst, src, tw.m0, bytes);
            return;
        case Twiddle32Kind::ImaginaryV:
            tower32_scale_loop<Twiddle32Kind::ImaginaryV>(dst, src, tw, bytes);
            return;
        case Twiddle32Kind::DiagonalV:
            tower32_scale_loop<Twiddle32Kind::DiagonalV>(dst, src, tw, bytes);
            return;
        case Twiddle32Kind::General32:
            tower32_scale_loop<Twiddle32Kind::General32>(dst, src, tw, bytes);
            return;
    }
}

template <Twiddle32Kind Kind>
CHEETAH_NOINLINE void tower32_scale_xor_loop(uint8_t* __restrict dst,
                                             const uint8_t* __restrict src,
                                             const Tower32Twiddle& tw,
                                             size_t bytes) noexcept {
    const Tower32Twiddle* twp = &tw;
    for (size_t pos = 0; pos + 128u <= bytes; pos += 128u) {
        const auto* sp = reinterpret_cast<const __m256i*>(src + pos);
        auto* dp = reinterpret_cast<__m256i*>(dst + pos);
        const __m256i a0 = _mm256_loadu_si256(sp);
        const __m256i a1 = _mm256_loadu_si256(sp + 1);
        const __m256i a2 = _mm256_loadu_si256(sp + 2);
        const __m256i a3 = _mm256_loadu_si256(sp + 3);
        __m256i c0, c1, c2, c3;
        mul32_packet_gfni<Kind>(a0, a1, a2, a3, twp, c0, c1, c2, c3);
        _mm256_storeu_si256(dp, _mm256_xor_si256(_mm256_loadu_si256(dp), c0));
        _mm256_storeu_si256(dp + 1, _mm256_xor_si256(_mm256_loadu_si256(dp + 1), c1));
        _mm256_storeu_si256(dp + 2, _mm256_xor_si256(_mm256_loadu_si256(dp + 2), c2));
        _mm256_storeu_si256(dp + 3, _mm256_xor_si256(_mm256_loadu_si256(dp + 3), c3));
    }
}

void gfni_tower32_scale_xor(uint8_t* __restrict dst,
                            const uint8_t* __restrict src,
                            const Tower32Twiddle& tw,
                            size_t bytes) noexcept {
    switch (tw.kind) {
        case Twiddle32Kind::Zero:
            return;
        case Twiddle32Kind::One:
            r2b_gfni::xor_mem_avx2(dst, src, bytes);
            return;
        case Twiddle32Kind::GF256:
        case Twiddle32Kind::GF65536:
            r2b_gfni::tower_scale_xor_mem_gfni(dst, src, tw.m0, bytes);
            return;
        case Twiddle32Kind::ImaginaryV:
            tower32_scale_xor_loop<Twiddle32Kind::ImaginaryV>(dst, src, tw, bytes);
            return;
        case Twiddle32Kind::DiagonalV:
            tower32_scale_xor_loop<Twiddle32Kind::DiagonalV>(dst, src, tw, bytes);
            return;
        case Twiddle32Kind::General32:
            tower32_scale_xor_loop<Twiddle32Kind::General32>(dst, src, tw, bytes);
            return;
    }
}

template <Twiddle32Kind Kind>
CHEETAH_NOINLINE void tower32_xor_scale_inplace_loop(uint8_t* __restrict dst,
                                                     const uint8_t* __restrict xor_src,
                                                     const Tower32Twiddle& tw,
                                                     size_t bytes) noexcept {
    const Tower32Twiddle* twp = &tw;
    for (size_t pos = 0; pos + 128u <= bytes; pos += 128u) {
        const auto* xp = reinterpret_cast<const __m256i*>(xor_src + pos);
        auto* dp = reinterpret_cast<__m256i*>(dst + pos);
        const __m256i a0 = _mm256_xor_si256(_mm256_loadu_si256(dp), _mm256_loadu_si256(xp));
        const __m256i a1 = _mm256_xor_si256(_mm256_loadu_si256(dp + 1), _mm256_loadu_si256(xp + 1));
        const __m256i a2 = _mm256_xor_si256(_mm256_loadu_si256(dp + 2), _mm256_loadu_si256(xp + 2));
        const __m256i a3 = _mm256_xor_si256(_mm256_loadu_si256(dp + 3), _mm256_loadu_si256(xp + 3));
        __m256i c0, c1, c2, c3;
        mul32_packet_gfni<Kind>(a0, a1, a2, a3, twp, c0, c1, c2, c3);
        _mm256_storeu_si256(dp, c0);
        _mm256_storeu_si256(dp + 1, c1);
        _mm256_storeu_si256(dp + 2, c2);
        _mm256_storeu_si256(dp + 3, c3);
    }
}

void gfni_tower32_xor_scale_inplace(uint8_t* __restrict dst,
                                    const uint8_t* __restrict xor_src,
                                    const Tower32Twiddle& tw,
                                    size_t bytes) noexcept {
    switch (tw.kind) {
        case Twiddle32Kind::Zero:
            std::memset(dst, 0, bytes);
            return;
        case Twiddle32Kind::One:
            r2b_gfni::xor_mem_avx2(dst, xor_src, bytes);
            return;
        case Twiddle32Kind::GF256:
        case Twiddle32Kind::GF65536:
            r2b_gfni::tower_xor_scale_inplace_gfni(dst, xor_src, tw.m0, bytes);
            return;
        case Twiddle32Kind::ImaginaryV:
            tower32_xor_scale_inplace_loop<Twiddle32Kind::ImaginaryV>(dst, xor_src, tw, bytes);
            return;
        case Twiddle32Kind::DiagonalV:
            tower32_xor_scale_inplace_loop<Twiddle32Kind::DiagonalV>(dst, xor_src, tw, bytes);
            return;
        case Twiddle32Kind::General32:
            tower32_xor_scale_inplace_loop<Twiddle32Kind::General32>(dst, xor_src, tw, bytes);
            return;
    }
}

template <Twiddle32Kind Kind>
CHEETAH_NOINLINE void tower32_r2_fwd_loop(uint8_t* __restrict x,
                                          uint8_t* __restrict y,
                                          const Tower32Twiddle& tw,
                                          size_t bytes) noexcept {
    const Tower32Twiddle* twp = &tw;
    for (size_t pos = 0; pos + 128u <= bytes; pos += 128u) {
        auto* xp = reinterpret_cast<__m256i*>(x + pos);
        auto* yp = reinterpret_cast<__m256i*>(y + pos);
        const __m256i y0 = _mm256_loadu_si256(yp);
        const __m256i y1 = _mm256_loadu_si256(yp + 1);
        const __m256i y2 = _mm256_loadu_si256(yp + 2);
        const __m256i y3 = _mm256_loadu_si256(yp + 3);
        __m256i c0, c1, c2, c3;
        mul32_packet_gfni<Kind>(y0, y1, y2, y3, twp, c0, c1, c2, c3);

        const __m256i nx0 = _mm256_xor_si256(_mm256_loadu_si256(xp), c0);
        _mm256_storeu_si256(xp, nx0);
        _mm256_storeu_si256(yp, _mm256_xor_si256(nx0, _mm256_loadu_si256(yp)));

        const __m256i nx1 = _mm256_xor_si256(_mm256_loadu_si256(xp + 1), c1);
        _mm256_storeu_si256(xp + 1, nx1);
        _mm256_storeu_si256(yp + 1, _mm256_xor_si256(nx1, _mm256_loadu_si256(yp + 1)));

        const __m256i nx2 = _mm256_xor_si256(_mm256_loadu_si256(xp + 2), c2);
        _mm256_storeu_si256(xp + 2, nx2);
        _mm256_storeu_si256(yp + 2, _mm256_xor_si256(nx2, _mm256_loadu_si256(yp + 2)));

        const __m256i nx3 = _mm256_xor_si256(_mm256_loadu_si256(xp + 3), c3);
        _mm256_storeu_si256(xp + 3, nx3);
        _mm256_storeu_si256(yp + 3, _mm256_xor_si256(nx3, _mm256_loadu_si256(yp + 3)));
    }
}

void gfni_tower32_r2_fwd(uint8_t* __restrict x,
                         uint8_t* __restrict y,
                         const Tower32Twiddle& tw,
                         size_t bytes) noexcept {
    switch (tw.kind) {
        case Twiddle32Kind::Zero:
        case Twiddle32Kind::One:
        case Twiddle32Kind::GF256:
        case Twiddle32Kind::GF65536:
            r2b_gfni::tower_r2_fwd_gfni(x, y, tw.m0, bytes, 0u, 2u);
            return;
        case Twiddle32Kind::ImaginaryV:
            tower32_r2_fwd_loop<Twiddle32Kind::ImaginaryV>(x, y, tw, bytes);
            return;
        case Twiddle32Kind::DiagonalV:
            tower32_r2_fwd_loop<Twiddle32Kind::DiagonalV>(x, y, tw, bytes);
            return;
        case Twiddle32Kind::General32:
            tower32_r2_fwd_loop<Twiddle32Kind::General32>(x, y, tw, bytes);
            return;
    }
}

template <Twiddle32Kind Kind>
CHEETAH_NOINLINE void tower32_r2_inv_loop(uint8_t* __restrict x,
                                          uint8_t* __restrict y,
                                          const Tower32Twiddle& tw,
                                          size_t bytes) noexcept {
    const Tower32Twiddle* twp = &tw;
    for (size_t pos = 0; pos + 128u <= bytes; pos += 128u) {
        auto* xp = reinterpret_cast<__m256i*>(x + pos);
        auto* yp = reinterpret_cast<__m256i*>(y + pos);
        const __m256i ny0 = _mm256_xor_si256(_mm256_loadu_si256(xp), _mm256_loadu_si256(yp));
        const __m256i ny1 = _mm256_xor_si256(_mm256_loadu_si256(xp + 1), _mm256_loadu_si256(yp + 1));
        const __m256i ny2 = _mm256_xor_si256(_mm256_loadu_si256(xp + 2), _mm256_loadu_si256(yp + 2));
        const __m256i ny3 = _mm256_xor_si256(_mm256_loadu_si256(xp + 3), _mm256_loadu_si256(yp + 3));
        _mm256_storeu_si256(yp, ny0);
        _mm256_storeu_si256(yp + 1, ny1);
        _mm256_storeu_si256(yp + 2, ny2);
        _mm256_storeu_si256(yp + 3, ny3);

        __m256i c0, c1, c2, c3;
        mul32_packet_gfni<Kind>(ny0, ny1, ny2, ny3, twp, c0, c1, c2, c3);
        _mm256_storeu_si256(xp, _mm256_xor_si256(_mm256_loadu_si256(xp), c0));
        _mm256_storeu_si256(xp + 1, _mm256_xor_si256(_mm256_loadu_si256(xp + 1), c1));
        _mm256_storeu_si256(xp + 2, _mm256_xor_si256(_mm256_loadu_si256(xp + 2), c2));
        _mm256_storeu_si256(xp + 3, _mm256_xor_si256(_mm256_loadu_si256(xp + 3), c3));
    }
}

void gfni_tower32_r2_inv(uint8_t* __restrict x,
                         uint8_t* __restrict y,
                         const Tower32Twiddle& tw,
                         size_t bytes) noexcept {
    switch (tw.kind) {
        case Twiddle32Kind::Zero:
        case Twiddle32Kind::One:
        case Twiddle32Kind::GF256:
        case Twiddle32Kind::GF65536:
            r2b_gfni::tower_r2_inv_gfni(x, y, tw.m0, bytes, 0u, 2u);
            return;
        case Twiddle32Kind::ImaginaryV:
            tower32_r2_inv_loop<Twiddle32Kind::ImaginaryV>(x, y, tw, bytes);
            return;
        case Twiddle32Kind::DiagonalV:
            tower32_r2_inv_loop<Twiddle32Kind::DiagonalV>(x, y, tw, bytes);
            return;
        case Twiddle32Kind::General32:
            tower32_r2_inv_loop<Twiddle32Kind::General32>(x, y, tw, bytes);
            return;
    }
}

void gfni_tower32_r2_fwd_lo_only(uint8_t* __restrict x,
                                 const uint8_t* __restrict y,
                                 const Tower32Twiddle& tw,
                                 size_t bytes) noexcept {
    gfni_tower32_scale_xor(x, y, tw, bytes);
}

void gfni_tower32_r2_inv_zero_hi(uint8_t* __restrict x,
                                 uint8_t* __restrict y,
                                 const Tower32Twiddle& tw_1xor,
                                 size_t bytes) noexcept {
    r2b_gfni::copy_mem_avx2(y, x, bytes);
    gfni_tower32_scale(x, x, tw_1xor, bytes);
}

template <Twiddle32Kind Kind>
CHEETAH_NOINLINE void tower32_r2_fwd_oop_loop(uint8_t* __restrict dx,
                                              uint8_t* __restrict dy,
                                              const uint8_t* __restrict sx,
                                              const uint8_t* __restrict sy,
                                              const Tower32Twiddle& tw,
                                              size_t bytes) noexcept {
    const Tower32Twiddle* twp = &tw;
    for (size_t pos = 0; pos + 128u <= bytes; pos += 128u) {
        const auto* sxp = reinterpret_cast<const __m256i*>(sx + pos);
        const auto* syp = reinterpret_cast<const __m256i*>(sy + pos);
        auto* dxp = reinterpret_cast<__m256i*>(dx + pos);
        auto* dyp = reinterpret_cast<__m256i*>(dy + pos);
        const __m256i y0 = _mm256_loadu_si256(syp);
        const __m256i y1 = _mm256_loadu_si256(syp + 1);
        const __m256i y2 = _mm256_loadu_si256(syp + 2);
        const __m256i y3 = _mm256_loadu_si256(syp + 3);
        __m256i c0, c1, c2, c3;
        mul32_packet_gfni<Kind>(y0, y1, y2, y3, twp, c0, c1, c2, c3);

        const __m256i nx0 = _mm256_xor_si256(_mm256_loadu_si256(sxp), c0);
        _mm256_storeu_si256(dxp, nx0);
        _mm256_storeu_si256(dyp, _mm256_xor_si256(nx0, _mm256_loadu_si256(syp)));

        const __m256i nx1 = _mm256_xor_si256(_mm256_loadu_si256(sxp + 1), c1);
        _mm256_storeu_si256(dxp + 1, nx1);
        _mm256_storeu_si256(dyp + 1, _mm256_xor_si256(nx1, _mm256_loadu_si256(syp + 1)));

        const __m256i nx2 = _mm256_xor_si256(_mm256_loadu_si256(sxp + 2), c2);
        _mm256_storeu_si256(dxp + 2, nx2);
        _mm256_storeu_si256(dyp + 2, _mm256_xor_si256(nx2, _mm256_loadu_si256(syp + 2)));

        const __m256i nx3 = _mm256_xor_si256(_mm256_loadu_si256(sxp + 3), c3);
        _mm256_storeu_si256(dxp + 3, nx3);
        _mm256_storeu_si256(dyp + 3, _mm256_xor_si256(nx3, _mm256_loadu_si256(syp + 3)));
    }
}

void gfni_tower32_r2_fwd_oop(uint8_t* __restrict dx,
                             uint8_t* __restrict dy,
                             const uint8_t* __restrict sx,
                             const uint8_t* __restrict sy,
                             const Tower32Twiddle& tw,
                             size_t bytes) noexcept {
    switch (tw.kind) {
        case Twiddle32Kind::Zero:
        case Twiddle32Kind::One:
        case Twiddle32Kind::GF256:
        case Twiddle32Kind::GF65536:
            r2b_gfni::tower_r2_fwd_oop_gfni(dx, dy, sx, sy, tw.m0, bytes);
            return;
        case Twiddle32Kind::ImaginaryV:
            tower32_r2_fwd_oop_loop<Twiddle32Kind::ImaginaryV>(dx, dy, sx, sy, tw, bytes);
            return;
        case Twiddle32Kind::DiagonalV:
            tower32_r2_fwd_oop_loop<Twiddle32Kind::DiagonalV>(dx, dy, sx, sy, tw, bytes);
            return;
        case Twiddle32Kind::General32:
            tower32_r2_fwd_oop_loop<Twiddle32Kind::General32>(dx, dy, sx, sy, tw, bytes);
            return;
    }
}

template <Twiddle32Kind Kind>
CHEETAH_NOINLINE void tower32_r2_inv_xor_acc_loop(uint8_t* __restrict ax,
                                                  uint8_t* __restrict ay,
                                                  const uint8_t* __restrict tx,
                                                  const uint8_t* __restrict ty,
                                                  const Tower32Twiddle& tw,
                                                  size_t bytes) noexcept {
    const Tower32Twiddle* twp = &tw;
    for (size_t pos = 0; pos + 128u <= bytes; pos += 128u) {
        auto* axp = reinterpret_cast<__m256i*>(ax + pos);
        auto* ayp = reinterpret_cast<__m256i*>(ay + pos);
        const auto* txp = reinterpret_cast<const __m256i*>(tx + pos);
        const auto* typ = reinterpret_cast<const __m256i*>(ty + pos);
        const __m256i ny0 = _mm256_xor_si256(_mm256_loadu_si256(txp), _mm256_loadu_si256(typ));
        const __m256i ny1 = _mm256_xor_si256(_mm256_loadu_si256(txp + 1), _mm256_loadu_si256(typ + 1));
        const __m256i ny2 = _mm256_xor_si256(_mm256_loadu_si256(txp + 2), _mm256_loadu_si256(typ + 2));
        const __m256i ny3 = _mm256_xor_si256(_mm256_loadu_si256(txp + 3), _mm256_loadu_si256(typ + 3));
        _mm256_storeu_si256(ayp, _mm256_xor_si256(_mm256_loadu_si256(ayp), ny0));
        _mm256_storeu_si256(ayp + 1, _mm256_xor_si256(_mm256_loadu_si256(ayp + 1), ny1));
        _mm256_storeu_si256(ayp + 2, _mm256_xor_si256(_mm256_loadu_si256(ayp + 2), ny2));
        _mm256_storeu_si256(ayp + 3, _mm256_xor_si256(_mm256_loadu_si256(ayp + 3), ny3));

        __m256i c0, c1, c2, c3;
        mul32_packet_gfni<Kind>(ny0, ny1, ny2, ny3, twp, c0, c1, c2, c3);
        _mm256_storeu_si256(axp, _mm256_xor_si256(_mm256_loadu_si256(axp),
                                                  _mm256_xor_si256(_mm256_loadu_si256(txp), c0)));
        _mm256_storeu_si256(axp + 1, _mm256_xor_si256(_mm256_loadu_si256(axp + 1),
                                                      _mm256_xor_si256(_mm256_loadu_si256(txp + 1), c1)));
        _mm256_storeu_si256(axp + 2, _mm256_xor_si256(_mm256_loadu_si256(axp + 2),
                                                      _mm256_xor_si256(_mm256_loadu_si256(txp + 2), c2)));
        _mm256_storeu_si256(axp + 3, _mm256_xor_si256(_mm256_loadu_si256(axp + 3),
                                                      _mm256_xor_si256(_mm256_loadu_si256(txp + 3), c3)));
    }
}

void gfni_tower32_r2_inv_xor_acc(uint8_t* __restrict ax,
                                 uint8_t* __restrict ay,
                                 const uint8_t* __restrict tx,
                                 const uint8_t* __restrict ty,
                                 const Tower32Twiddle& tw,
                                 size_t bytes) noexcept {
    switch (tw.kind) {
        case Twiddle32Kind::Zero:
        case Twiddle32Kind::One:
        case Twiddle32Kind::GF256:
        case Twiddle32Kind::GF65536:
            r2b_gfni::tower_r2_inv_xor_acc_gfni(ax, ay, tx, ty, tw.m0, bytes);
            return;
        case Twiddle32Kind::ImaginaryV:
            tower32_r2_inv_xor_acc_loop<Twiddle32Kind::ImaginaryV>(ax, ay, tx, ty, tw, bytes);
            return;
        case Twiddle32Kind::DiagonalV:
            tower32_r2_inv_xor_acc_loop<Twiddle32Kind::DiagonalV>(ax, ay, tx, ty, tw, bytes);
            return;
        case Twiddle32Kind::General32:
            tower32_r2_inv_xor_acc_loop<Twiddle32Kind::General32>(ax, ay, tx, ty, tw, bytes);
            return;
    }
}

// ============================================================================
// Streaming 1..4-Output Barycentric MAC (handles full 128B packets + 64B tail)
// ============================================================================

static CHEETAH_FORCE_INLINE void pad_64B_to_128B(uint8_t* dst128, const uint8_t* src64) noexcept {
    const __m128i z = _mm_setzero_si128();
    const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src64));
    const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src64 + 16));
    const __m128i b2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src64 + 32));
    const __m128i b3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src64 + 48));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst128), b0);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst128 + 16), z);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst128 + 32), b1);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst128 + 48), z);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst128 + 64), b2);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst128 + 80), z);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst128 + 96), b3);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst128 + 112), z);
}

static CHEETAH_FORCE_INLINE void unpad_128B_to_64B(uint8_t* dst64, const uint8_t* src128) noexcept {
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst64),
                     _mm_loadu_si128(reinterpret_cast<const __m128i*>(src128)));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst64 + 16),
                     _mm_loadu_si128(reinterpret_cast<const __m128i*>(src128 + 32)));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst64 + 32),
                     _mm_loadu_si128(reinterpret_cast<const __m128i*>(src128 + 64)));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst64 + 48),
                     _mm_loadu_si128(reinterpret_cast<const __m128i*>(src128 + 96)));
}

void gfni_bary32_accum_k(uint32_t k_out,
                         uint8_t* const* __restrict dsts,
                         const uint8_t* const* __restrict srcs,
                         const Tower32Twiddle* const* __restrict tws,
                         uint32_t count,
                         size_t off,
                         size_t len,
                         bool first_batch,
                         bool /*nt_store*/) noexcept {
    const size_t full128 = len & ~size_t(127u);
    if (full128 > 0u) {
        for (uint32_t j = 0u; j < count; ++j) {
            const uint8_t* sp = srcs[j] + off;
            if (first_batch && j == 0u) {
                for (uint32_t d = 0u; d < k_out; ++d) {
                    gfni_tower32_scale(dsts[d] + off, sp, tws[d][j], full128);
                }
            } else {
                for (uint32_t d = 0u; d < k_out; ++d) {
                    gfni_tower32_scale_xor(dsts[d] + off, sp, tws[d][j], full128);
                }
            }
        }
    }
    if ((len & size_t(64u)) != 0u) {
        const size_t tail_off = off + full128;
        alignas(64) uint8_t s128[128];
        alignas(64) uint8_t acc128[4][128];
        if (first_batch) {
            for (uint32_t d = 0u; d < k_out; ++d) std::memset(acc128[d], 0, 128u);
        } else {
            for (uint32_t d = 0u; d < k_out; ++d) pad_64B_to_128B(acc128[d], dsts[d] + tail_off);
        }
        for (uint32_t j = 0u; j < count; ++j) {
            pad_64B_to_128B(s128, srcs[j] + tail_off);
            for (uint32_t d = 0u; d < k_out; ++d) {
                gfni_tower32_scale_xor(acc128[d], s128, tws[d][j], 128u);
            }
        }
        for (uint32_t d = 0u; d < k_out; ++d) {
            unpad_128B_to_64B(dsts[d] + tail_off, acc128[d]);
        }
    }
}

void gfni_bary32_accum_1(uint8_t* __restrict dst0,
                         const uint8_t* const* __restrict srcs,
                         const Tower32Twiddle* __restrict tw0,
                         uint32_t count, size_t off, size_t len,
                         bool first_batch, bool nt_store) noexcept {
    uint8_t* ds[1] = {dst0};
    const Tower32Twiddle* ts[1] = {tw0};
    gfni_bary32_accum_k(1u, ds, srcs, ts, count, off, len, first_batch, nt_store);
}

void gfni_bary32_accum_2(uint8_t* __restrict dst0, uint8_t* __restrict dst1,
                         const uint8_t* const* __restrict srcs,
                         const Tower32Twiddle* __restrict tw0,
                         const Tower32Twiddle* __restrict tw1,
                         uint32_t count, size_t off, size_t len,
                         bool first_batch, bool nt_store) noexcept {
    uint8_t* ds[2] = {dst0, dst1};
    const Tower32Twiddle* ts[2] = {tw0, tw1};
    gfni_bary32_accum_k(2u, ds, srcs, ts, count, off, len, first_batch, nt_store);
}

void gfni_bary32_accum_3(uint8_t* const* __restrict dsts,
                         const uint8_t* const* __restrict srcs,
                         const Tower32Twiddle* __restrict tw0,
                         const Tower32Twiddle* __restrict tw1,
                         const Tower32Twiddle* __restrict tw2,
                         uint32_t count, size_t off, size_t len,
                         bool first_batch, bool nt_store) noexcept {
    const Tower32Twiddle* ts[3] = {tw0, tw1, tw2};
    gfni_bary32_accum_k(3u, dsts, srcs, ts, count, off, len, first_batch, nt_store);
}

void gfni_bary32_accum_4(uint8_t* const* __restrict dsts,
                         const uint8_t* const* __restrict srcs,
                         const Tower32Twiddle* __restrict tw0,
                         const Tower32Twiddle* __restrict tw1,
                         const Tower32Twiddle* __restrict tw2,
                         const Tower32Twiddle* __restrict tw3,
                         uint32_t count, size_t off, size_t len,
                         bool first_batch, bool nt_store) noexcept {
    const Tower32Twiddle* ts[4] = {tw0, tw1, tw2, tw3};
    gfni_bary32_accum_k(4u, dsts, srcs, ts, count, off, len, first_batch, nt_store);
}

constexpr R2B32KernelTable kR2B32GfniTable = {
    "AVX2_GFNI",
    &r2b_gfni::copy_mem_avx2,
    &r2b_gfni::store_mem_nt_avx2,
    &r2b_gfni::xor_mem_avx2,
    &r2b_gfni::sfence_x86,
    &r2b_gfni::sub_r8_fwd_gfni,
    &r2b_gfni::sub_r8_inv_gfni,
    &r2b_gfni::sub_r8_fwd_oop_gfni,
    &r2b_gfni::sub_r8_inv_xor_acc_gfni,
    &r2b_gfni::sub_r4_cantor_fwd_gfni,
    &r2b_gfni::sub_r4_cantor_inv_gfni,
    &r2b_gfni::sub_r4_cantor_inv_xor_acc_gfni,
    &r2b_gfni::tower_r4_cantor_fwd_gfni,
    &r2b_gfni::tower_r4_cantor_inv_gfni,
    &r2b_gfni::tower_r4_cantor_inv_xor_acc_gfni,
    &gfni_tower16_r4_f4_fwd,
    &gfni_tower16_r4_f4_inv,
    &gfni_tower16_r2_fwd,
    &gfni_tower16_r2_inv,
    &r2b_gfni::tower_r2_fwd_lo_only_gfni,
    &r2b_gfni::tower_r2_inv_zero_hi_gfni,
    &r2b_gfni::tower_r2_fwd_oop_gfni,
    &r2b_gfni::tower_r2_inv_xor_acc_gfni,
    &gfni_tower32_scale,
    &gfni_tower32_scale_xor,
    &gfni_tower32_xor_scale_inplace,
    &gfni_tower32_r2_fwd,
    &gfni_tower32_r2_inv,
    &gfni_tower32_r2_fwd_lo_only,
    &gfni_tower32_r2_inv_zero_hi,
    &gfni_tower32_r2_fwd_oop,
    &gfni_tower32_r2_inv_xor_acc,
    &gfni_bary32_accum_1,
    &gfni_bary32_accum_2,
    &gfni_bary32_accum_3,
    &gfni_bary32_accum_4,
    &r2b_gfni::formal_deriv_cantor_range_avx2,
    &r2b_gfni::formal_deriv_cantor_row_avx2,
};

}  // namespace

const R2B32KernelTable& r2b32_kernels_avx2_gfni() noexcept {
    return kR2B32GfniTable;
}

}  // namespace fafft::r2b32

#endif  // defined(__x86_64__) || defined(_M_X64)
