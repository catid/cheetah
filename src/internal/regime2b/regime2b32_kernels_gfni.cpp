// Strictly pure-POD VEX AVX2 + VEX GFNI leaf kernels for PhiLCH32 (GF(2^32)).
// ZERO STL headers, ZERO COMDATs (-fno-exceptions), ZERO EVEX, ZERO YMM spills!

#if defined(__x86_64__) || defined(_M_X64)

#include "regime2b32_kernels_gfni.hpp"
#include "regime2b_kernels_gfni.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#if defined(_MSC_VER)
# include <intrin.h>
#endif

#include "cheetah_compiler.hpp"
#include "core/gf256.hpp"
#include "core/gf65536_tower.hpp"

namespace cheetah_core::r2b32 {

namespace {

// Broadcast one byte from memory on demand (1 uop vpbroadcastb ymm, [mem]).
static CHEETAH_FORCE_INLINE __m256i bc_u8_mem(const uint8_t* p) noexcept {
    return gf256_mulmat_256(*p);
}

// 3-mul GF(2^16) Karatsuba multiply loading twiddle bytes directly from memory
// so peak YMM pressure stays <= 10 registers across all GF(2^32) loops.
static CHEETAH_FORCE_INLINE PlanarVec32 mul16_mem_gfni(
    __m256i lo, __m256i hi, const TowerTwiddle* m) noexcept {
    const __m256i s = _mm256_xor_si256(lo, hi);
    const __m256i p0 = gf256_mul_m256(lo, bc_u8_mem(&m->k0));
    const __m256i p1 = gf256_mul_m256(hi, bc_u8_mem(&m->k1));
    const __m256i p2 = gf256_mul_m256(s, bc_u8_mem(&m->k2));
    return PlanarVec32{_mm256_xor_si256(p0, p1), _mm256_xor_si256(p0, p2)};
}

// Prevent compiler from hoisting all 9 twiddle broadcasts out of 128B loops
// (which would occupy 9 of 16 YMMs and cause stack spills).
template <typename T>
static CHEETAH_FORCE_INLINE const T* pin_ptr(const T* p) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    asm volatile("" : "+r"(p));
#endif
    return p;
}

static CHEETAH_FORCE_INLINE void compiler_mem_barrier() noexcept {
#if defined(__GNUC__) || defined(__clang__)
    asm volatile("" ::: "memory");
#elif defined(_MSC_VER)
    _ReadWriteBarrier();
#endif
}

static CHEETAH_FORCE_INLINE void fence_ymm8(__m256i& v0, __m256i& v1, __m256i& v2, __m256i& v3,
                                            __m256i& v4, __m256i& v5, __m256i& v6, __m256i& v7) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    asm volatile("" : "+x"(v0), "+x"(v1), "+x"(v2), "+x"(v3),
                      "+x"(v4), "+x"(v5), "+x"(v6), "+x"(v7));
#else
    (void)v0; (void)v1; (void)v2; (void)v3; (void)v4; (void)v5; (void)v6; (void)v7;
#endif
}

static CHEETAH_FORCE_INLINE uint32_t ctz32(uint32_t x) noexcept {
#if defined(_MSC_VER)
    unsigned long idx = 0;
    _BitScanForward(&idx, x);
    return static_cast<uint32_t>(idx);
#else
    return static_cast<uint32_t>(__builtin_ctz(x));
#endif
}

static CHEETAH_FORCE_INLINE const Tower32Twiddle* pin_tw_ptr(
    const Tower32Twiddle* p) noexcept {
    return pin_ptr(p);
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
    if (count == 0u) {
        if (first_batch && len > 0u) {
            for (uint32_t d = 0u; d < k_out; ++d) std::memset(dsts[d] + off, 0, len);
        }
        return;
    }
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

// ============================================================================
// 32-Wide Planar AVX2+GFNI Locator SIMD Ops (Zero EVEX, Zero YMM Spills!)
// ============================================================================

static CHEETAH_FORCE_INLINE void pack_32_u32_ordered_regs(const uint32_t* src,
                                                          __m256i shuf,
                                                          __m256i perm,
                                                          __m256i& b0,
                                                          __m256i& b1,
                                                          __m256i& b2,
                                                          __m256i& b3) noexcept {
    const auto* sp = reinterpret_cast<const __m256i*>(src);
    const __m256i v0 = _mm256_shuffle_epi8(_mm256_loadu_si256(sp), shuf);
    const __m256i v1 = _mm256_shuffle_epi8(_mm256_loadu_si256(sp + 1), shuf);
    const __m256i v2 = _mm256_shuffle_epi8(_mm256_loadu_si256(sp + 2), shuf);
    const __m256i v3 = _mm256_shuffle_epi8(_mm256_loadu_si256(sp + 3), shuf);
    const __m256i t0 = _mm256_unpacklo_epi32(v0, v1);
    const __m256i t1 = _mm256_unpackhi_epi32(v0, v1);
    const __m256i t2 = _mm256_unpacklo_epi32(v2, v3);
    const __m256i t3 = _mm256_unpackhi_epi32(v2, v3);
    b0 = _mm256_permutevar8x32_epi32(_mm256_unpacklo_epi64(t0, t2), perm);
    b1 = _mm256_permutevar8x32_epi32(_mm256_unpackhi_epi64(t0, t2), perm);
    b2 = _mm256_permutevar8x32_epi32(_mm256_unpacklo_epi64(t1, t3), perm);
    b3 = _mm256_permutevar8x32_epi32(_mm256_unpackhi_epi64(t1, t3), perm);
}

static CHEETAH_FORCE_INLINE void unpack_32_u32_ordered_regs(__m256i b0,
                                                            __m256i b1,
                                                            __m256i b2,
                                                            __m256i b3,
                                                            __m256i perm_inv,
                                                            uint32_t* dst) noexcept {
    const __m256i p0 = _mm256_permutevar8x32_epi32(b0, perm_inv);
    const __m256i p1 = _mm256_permutevar8x32_epi32(b1, perm_inv);
    const __m256i p2 = _mm256_permutevar8x32_epi32(b2, perm_inv);
    const __m256i p3 = _mm256_permutevar8x32_epi32(b3, perm_inv);
    const __m256i t0 = _mm256_unpacklo_epi8(p0, p1);
    const __m256i t1 = _mm256_unpackhi_epi8(p0, p1);
    const __m256i t2 = _mm256_unpacklo_epi8(p2, p3);
    const __m256i t3 = _mm256_unpackhi_epi8(p2, p3);
    auto* dp = reinterpret_cast<__m256i*>(dst);
    _mm256_storeu_si256(dp, _mm256_unpacklo_epi16(t0, t2));
    _mm256_storeu_si256(dp + 1, _mm256_unpackhi_epi16(t0, t2));
    _mm256_storeu_si256(dp + 2, _mm256_unpacklo_epi16(t1, t3));
    _mm256_storeu_si256(dp + 3, _mm256_unpackhi_epi16(t1, t3));
}

alignas(32) static constexpr uint8_t kPackShuf[32] = {
    0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
    0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
};

static CHEETAH_FORCE_INLINE __m256i load_pack_shuf() noexcept {
    return _mm256_load_si256(reinterpret_cast<const __m256i*>(pin_ptr(kPackShuf)));
}

static CHEETAH_FORCE_INLINE void pack_32_u32_fast(uint8_t* dst,
                                                  const uint32_t* src) noexcept {
    const __m256i shuf = load_pack_shuf();
    const auto* sp = reinterpret_cast<const __m256i*>(src);
    const __m256i v0 = _mm256_shuffle_epi8(_mm256_loadu_si256(sp), shuf);
    const __m256i v1 = _mm256_shuffle_epi8(_mm256_loadu_si256(sp + 1), shuf);
    const __m256i v2 = _mm256_shuffle_epi8(_mm256_loadu_si256(sp + 2), shuf);
    const __m256i v3 = _mm256_shuffle_epi8(_mm256_loadu_si256(sp + 3), shuf);
    const __m256i t0 = _mm256_unpacklo_epi32(v0, v1);
    const __m256i t1 = _mm256_unpackhi_epi32(v0, v1);
    const __m256i t2 = _mm256_unpacklo_epi32(v2, v3);
    const __m256i t3 = _mm256_unpackhi_epi32(v2, v3);
    auto* dp = reinterpret_cast<__m256i*>(dst);
    _mm256_storeu_si256(dp, _mm256_unpacklo_epi64(t0, t2));
    _mm256_storeu_si256(dp + 1, _mm256_unpackhi_epi64(t0, t2));
    _mm256_storeu_si256(dp + 2, _mm256_unpacklo_epi64(t1, t3));
    _mm256_storeu_si256(dp + 3, _mm256_unpackhi_epi64(t1, t3));
}

static CHEETAH_FORCE_INLINE void unpack_32_u32_fast(uint32_t* dst, const uint8_t* src) noexcept {
    const auto* sp = reinterpret_cast<const __m256i*>(src);
    const __m256i p0 = _mm256_loadu_si256(sp);
    const __m256i p1 = _mm256_loadu_si256(sp + 1);
    const __m256i p2 = _mm256_loadu_si256(sp + 2);
    const __m256i p3 = _mm256_loadu_si256(sp + 3);
    const __m256i t0 = _mm256_unpacklo_epi8(p0, p1);
    const __m256i t1 = _mm256_unpackhi_epi8(p0, p1);
    const __m256i t2 = _mm256_unpacklo_epi8(p2, p3);
    const __m256i t3 = _mm256_unpackhi_epi8(p2, p3);
    auto* dp = reinterpret_cast<__m256i*>(dst);
    _mm256_storeu_si256(dp, _mm256_unpacklo_epi16(t0, t2));
    _mm256_storeu_si256(dp + 1, _mm256_unpackhi_epi16(t0, t2));
    _mm256_storeu_si256(dp + 2, _mm256_unpacklo_epi16(t1, t3));
    _mm256_storeu_si256(dp + 3, _mm256_unpackhi_epi16(t1, t3));
}

CHEETAH_NOINLINE void gfni_pack_u32_to_planar(uint8_t* dst_planar,
                                              const uint32_t* src_u32,
                                              uint32_t n) noexcept {
    const __m256i shuf = _mm256_setr_epi8(
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for (uint32_t i = 0u; i + 32u <= n; i += 32u) {
        __m256i b0, b1, b2, b3;
        pack_32_u32_ordered_regs(src_u32 + i, shuf, perm, b0, b1, b2, b3);
        auto* dp = reinterpret_cast<__m256i*>(dst_planar + static_cast<size_t>(i) * 4u);
        _mm256_storeu_si256(dp, b0);
        _mm256_storeu_si256(dp + 1, b1);
        _mm256_storeu_si256(dp + 2, b2);
        _mm256_storeu_si256(dp + 3, b3);
    }
}

CHEETAH_NOINLINE void gfni_unpack_planar_to_u32(uint32_t* dst_u32,
                                                const uint8_t* src_planar,
                                                uint32_t n) noexcept {
    const __m256i perm_inv = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
    for (uint32_t i = 0u; i + 32u <= n; i += 32u) {
        const auto* sp = reinterpret_cast<const __m256i*>(src_planar + static_cast<size_t>(i) * 4u);
        const __m256i b0 = _mm256_loadu_si256(sp);
        const __m256i b1 = _mm256_loadu_si256(sp + 1);
        const __m256i b2 = _mm256_loadu_si256(sp + 2);
        const __m256i b3 = _mm256_loadu_si256(sp + 3);
        unpack_32_u32_ordered_regs(b0, b1, b2, b3, perm_inv, dst_u32 + i);
    }
}

// Dynamic 32-wide GF(2^32) Karatsuba multiply on one 128B planar block: *dst_a = (*src_a) * (*src_b).
// Peak live YMMs <= 11 (0 spills on GCC 13 & Clang 20). Safe when dst_a == src_a (not == src_b).
static CHEETAH_FORCE_INLINE void gf32_mul_planar_1block(uint8_t* dst_a,
                                                        const uint8_t* src_a,
                                                        const uint8_t* src_b,
                                                        const uint8_t* alphap,
                                                        const TowerTwiddle* betap) noexcept {
    alphap = pin_ptr(alphap);
    betap = pin_ptr(betap);
    const auto* pa = reinterpret_cast<const __m256i*>(src_a);
    const auto* pb = reinterpret_cast<const __m256i*>(src_b);
    auto* pd = reinterpret_cast<__m256i*>(dst_a);
    const PlanarVec32 a01{_mm256_loadu_si256(pa), _mm256_loadu_si256(pa + 1)};
    const PlanarVec32 b01{_mm256_loadu_si256(pb), _mm256_loadu_si256(pb + 1)};
    const PlanarVec32 p0 = tower_mul_dynamic_vec(a01, b01, bc_u8_mem(alphap));

    const PlanarVec32 a23{_mm256_loadu_si256(pa + 2), _mm256_loadu_si256(pa + 3)};
    const PlanarVec32 b23{_mm256_loadu_si256(pb + 2), _mm256_loadu_si256(pb + 3)};
    const PlanarVec32 a1b1 = tower_mul_dynamic_vec(a23, b23, bc_u8_mem(alphap));
    const PlanarVec32 p1 = mul16_mem_gfni(a1b1.lo, a1b1.hi, betap);

    const __m256i c0 = _mm256_xor_si256(p0.lo, p1.lo);
    const __m256i c1 = _mm256_xor_si256(p0.hi, p1.hi);
    const PlanarVec32 sa{_mm256_xor_si256(_mm256_loadu_si256(pa), a23.lo),
                         _mm256_xor_si256(_mm256_loadu_si256(pa + 1), a23.hi)};
    const PlanarVec32 sb{_mm256_xor_si256(_mm256_loadu_si256(pb), b23.lo),
                         _mm256_xor_si256(_mm256_loadu_si256(pb + 1), b23.hi)};
    _mm256_storeu_si256(pd, c0);
    _mm256_storeu_si256(pd + 1, c1);
    const PlanarVec32 p2 = tower_mul_dynamic_vec(sa, sb, bc_u8_mem(alphap));
    _mm256_storeu_si256(pd + 2, _mm256_xor_si256(p0.lo, p2.lo));
    _mm256_storeu_si256(pd + 3, _mm256_xor_si256(p0.hi, p2.hi));
}

CHEETAH_NOINLINE void gfni_gf32_mul_planar(uint8_t* __restrict dst_a,
                                           const uint8_t* __restrict src_b,
                                           size_t bytes,
                                           uint8_t alpha,
                                           const TowerTwiddle& tw_beta) noexcept {
    const uint8_t* alphap = &alpha;
    const TowerTwiddle* betap = &tw_beta;
    for (size_t pos = 0u; pos + 128u <= bytes; pos += 128u) {
        gf32_mul_planar_1block(dst_a + pos, dst_a + pos, src_b + pos, alphap, betap);
    }
}

CHEETAH_NOINLINE void gfni_gf32_mul_u32(uint32_t* __restrict dst_a,
                                        const uint32_t* __restrict src_b,
                                        uint32_t n,
                                        uint8_t alpha,
                                        const TowerTwiddle& tw_beta) noexcept {
    const uint8_t* alphap = &alpha;
    const TowerTwiddle* betap = &tw_beta;
    for (uint32_t i = 0u; i + 32u <= n; i += 32u) {
        auto* pa = reinterpret_cast<uint8_t*>(dst_a + i);
        pack_32_u32_fast(pa, dst_a + i);
        const __m256i shuf = load_pack_shuf();
        const auto* sb_p = reinterpret_cast<const __m256i*>(src_b + i);
        const __m256i bv0 = _mm256_shuffle_epi8(_mm256_loadu_si256(sb_p), shuf);
        const __m256i bv1 = _mm256_shuffle_epi8(_mm256_loadu_si256(sb_p + 1), shuf);
        const __m256i bv2 = _mm256_shuffle_epi8(_mm256_loadu_si256(sb_p + 2), shuf);
        const __m256i bv3 = _mm256_shuffle_epi8(_mm256_loadu_si256(sb_p + 3), shuf);
        const __m256i bt0 = _mm256_unpacklo_epi32(bv0, bv1);
        const __m256i bt1 = _mm256_unpackhi_epi32(bv0, bv1);
        const __m256i bt2 = _mm256_unpacklo_epi32(bv2, bv3);
        const __m256i bt3 = _mm256_unpackhi_epi32(bv2, bv3);
        const __m256i b0 = _mm256_unpacklo_epi64(bt0, bt2);
        const __m256i b1 = _mm256_unpackhi_epi64(bt0, bt2);
        const __m256i b2 = _mm256_unpacklo_epi64(bt1, bt3);
        const __m256i b3 = _mm256_unpackhi_epi64(bt1, bt3);

        alphap = pin_ptr(alphap);
        betap = pin_ptr(betap);
        auto* ap = reinterpret_cast<__m256i*>(pa);
        const PlanarVec32 p0 = tower_mul_dynamic_vec(
            PlanarVec32{_mm256_loadu_si256(ap), _mm256_loadu_si256(ap + 1)},
            PlanarVec32{b0, b1}, bc_u8_mem(alphap));
        const PlanarVec32 a23{_mm256_loadu_si256(ap + 2), _mm256_loadu_si256(ap + 3)};
        const PlanarVec32 a1b1 = tower_mul_dynamic_vec(a23, PlanarVec32{b2, b3}, bc_u8_mem(alphap));
        const PlanarVec32 p1 = mul16_mem_gfni(a1b1.lo, a1b1.hi, betap);
        const PlanarVec32 sa{_mm256_xor_si256(_mm256_loadu_si256(ap), a23.lo),
                             _mm256_xor_si256(_mm256_loadu_si256(ap + 1), a23.hi)};
        const PlanarVec32 sb{_mm256_xor_si256(b0, b2), _mm256_xor_si256(b1, b3)};
        _mm256_storeu_si256(ap, _mm256_xor_si256(p0.lo, p1.lo));
        _mm256_storeu_si256(ap + 1, _mm256_xor_si256(p0.hi, p1.hi));
        const PlanarVec32 p2 = tower_mul_dynamic_vec(sa, sb, bc_u8_mem(alphap));
        _mm256_storeu_si256(ap + 2, _mm256_xor_si256(p0.lo, p2.lo));
        _mm256_storeu_si256(ap + 3, _mm256_xor_si256(p0.hi, p2.hi));
        unpack_32_u32_fast(dst_a + i, pa);
    }
}

// Multiply 128B planar vector (a0..a3) by unconditional 9-byte LinTw32 loaded on-demand.
static CHEETAH_FORCE_INLINE void mul32_lin_scalar_gfni(__m256i a0,
                                                       __m256i a1,
                                                       __m256i a2,
                                                       __m256i a3,
                                                       const LinTw32* twp,
                                                       __m256i& c0,
                                                       __m256i& c1,
                                                       __m256i& c2,
                                                       __m256i& c3) noexcept {
    twp = pin_ptr(twp);
    auto mul16_lin = [](__m256i lo, __m256i hi, const uint8_t* kp) noexcept -> PlanarVec32 {
        const __m256i s = _mm256_xor_si256(lo, hi);
        const __m256i p0 = gf256_mul_m256(lo, bc_u8_mem(kp));
        const __m256i p1 = gf256_mul_m256(hi, bc_u8_mem(kp + 1));
        const __m256i p2 = gf256_mul_m256(s, bc_u8_mem(kp + 2));
        return PlanarVec32{_mm256_xor_si256(p0, p1), _mm256_xor_si256(p0, p2)};
    };
    const PlanarVec32 p0 = mul16_lin(a0, a1, &twp->k[0]);
    const __m256i s0 = _mm256_xor_si256(a0, a2);
    const __m256i s1 = _mm256_xor_si256(a1, a3);
    const PlanarVec32 p1 = mul16_lin(a2, a3, &twp->k[3]);
    c0 = _mm256_xor_si256(p0.lo, p1.lo);
    c1 = _mm256_xor_si256(p0.hi, p1.hi);
    const PlanarVec32 p2 = mul16_lin(s0, s1, &twp->k[6]);
    c2 = _mm256_xor_si256(p0.lo, p2.lo);
    c3 = _mm256_xor_si256(p0.hi, p2.hi);
}

// Multiply 32-lane paired blocks (lo128=block r, hi128=block r+1) by L(base_r/p) ^ rel_tw[st].
template <int St>
static CHEETAH_FORCE_INLINE void mul32_lin_rel_gfni(__m256i a0,
                                                    __m256i a1,
                                                    __m256i a2,
                                                    __m256i a3,
                                                    const LinTw32* lr,
                                                    const LinTw32* lp,
                                                    const uint8_t (*rel)[16],
                                                    __m256i& c0,
                                                    __m256i& c1,
                                                    __m256i& c2,
                                                    __m256i& c3) noexcept {
    if constexpr (St == 4) {
        auto tw_mat = [&](int b) noexcept -> __m256i {
            const LinTw32* lr_p = pin_ptr(lr);
            const LinTw32* lp_p = pin_ptr(lp);
            const __m128i m_lo = gf256_mulmat_128(lr_p->k[b]);
            const __m128i m_hi = gf256_mulmat_128(lp_p->k[b]);
            return _mm256_inserti128_si256(_mm256_castsi128_si256(m_lo), m_hi, 1);
        };
        auto mul16_rel = [&](__m256i lo, __m256i hi, int base_b) noexcept -> PlanarVec32 {
            const __m256i s = _mm256_xor_si256(lo, hi);
            const __m256i p0 = gf256_mul_m256(lo, tw_mat(base_b));
            const __m256i p1 = gf256_mul_m256(hi, tw_mat(base_b + 1));
            const __m256i p2 = gf256_mul_m256(s, tw_mat(base_b + 2));
            return PlanarVec32{_mm256_xor_si256(p0, p1), _mm256_xor_si256(p0, p2)};
        };
        const PlanarVec32 p0 = mul16_rel(a0, a1, 0);
        const __m256i s0 = _mm256_xor_si256(a0, a2);
        const __m256i s1 = _mm256_xor_si256(a1, a3);
        const PlanarVec32 p1 = mul16_rel(a2, a3, 3);
        c0 = _mm256_xor_si256(p0.lo, p1.lo);
        c1 = _mm256_xor_si256(p0.hi, p1.hi);
        const PlanarVec32 p2 = mul16_rel(s0, s1, 6);
        c2 = _mm256_xor_si256(p0.lo, p2.lo);
        c3 = _mm256_xor_si256(p0.hi, p2.hi);
    } else {
        const __m256i viso = _mm256_set1_epi64x(static_cast<long long>(kPascalIso11B11D));
        const __m256i t0 = _mm256_gf2p8affine_epi64_epi8(a0, viso, 0);
        const __m256i t1 = _mm256_gf2p8affine_epi64_epi8(a1, viso, 0);
        const __m256i t2 = _mm256_gf2p8affine_epi64_epi8(a2, viso, 0);
        const __m256i t3 = _mm256_gf2p8affine_epi64_epi8(a3, viso, 0);
        auto tw_vec_11b = [&](int b) noexcept -> __m256i {
            const LinTw32* lr_p = pin_ptr(lr);
            const LinTw32* lp_p = pin_ptr(lp);
            const __m128i v_lo = _mm_set1_epi8(static_cast<char>(lr_p->k[b]));
            const __m128i v_hi = _mm_set1_epi8(static_cast<char>(lp_p->k[b]));
            const __m256i v_base = _mm256_inserti128_si256(_mm256_castsi128_si256(v_lo), v_hi, 1);
            const uint8_t* rp = pin_ptr(rel[b]);
            const __m128i v_rel = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rp));
            const __m256i v = _mm256_xor_si256(v_base, _mm256_broadcastsi128_si256(v_rel));
            return _mm256_gf2p8affine_epi64_epi8(v, viso, 0);
        };
        auto mul16_rel = [&](__m256i lo, __m256i hi, int base_b) noexcept -> PlanarVec32 {
            const __m256i s = _mm256_xor_si256(lo, hi);
            const __m256i p0 = _mm256_gf2p8mul_epi8(lo, tw_vec_11b(base_b));
            const __m256i p1 = _mm256_gf2p8mul_epi8(hi, tw_vec_11b(base_b + 1));
            const __m256i p2 = _mm256_gf2p8mul_epi8(s, tw_vec_11b(base_b + 2));
            return PlanarVec32{_mm256_xor_si256(p0, p1), _mm256_xor_si256(p0, p2)};
        };
        const PlanarVec32 p0 = mul16_rel(t0, t1, 0);
        const __m256i s0 = _mm256_xor_si256(t0, t2);
        const __m256i s1 = _mm256_xor_si256(t1, t3);
        const PlanarVec32 p1 = mul16_rel(t2, t3, 3);
        c0 = _mm256_gf2p8affine_epi64_epi8(_mm256_xor_si256(p0.lo, p1.lo), viso, 0);
        c1 = _mm256_gf2p8affine_epi64_epi8(_mm256_xor_si256(p0.hi, p1.hi), viso, 0);
        const PlanarVec32 p2 = mul16_rel(s0, s1, 6);
        c2 = _mm256_gf2p8affine_epi64_epi8(_mm256_xor_si256(p0.lo, p2.lo), viso, 0);
        c3 = _mm256_gf2p8affine_epi64_epi8(_mm256_xor_si256(p0.hi, p2.hi), viso, 0);
    }
}

alignas(32) static constexpr uint8_t kLeafShufFwd[3][32] = {
    {0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
     0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15},
    {0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15,
     0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15},
    {0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7, 12, 13, 14, 15,
     0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7, 12, 13, 14, 15},
};

alignas(32) static constexpr uint8_t kLeafShufInv[3][32] = {
    {0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15,
     0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15},
    {0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15,
     0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15},
    {0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7, 12, 13, 14, 15,
     0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7, 12, 13, 14, 15},
};

static CHEETAH_FORCE_INLINE __m256i leaf_shuf_fwd(int st) noexcept {
    return _mm256_load_si256(reinterpret_cast<const __m256i*>(kLeafShufFwd[st]));
}

static CHEETAH_FORCE_INLINE __m256i leaf_shuf_inv(int st) noexcept {
    return _mm256_load_si256(reinterpret_cast<const __m256i*>(kLeafShufInv[st]));
}

template <int St>
static CHEETAH_FORCE_INLINE void leaf_pack_xy(__m256i v0,
                                              __m256i v1,
                                              __m256i& x,
                                              __m256i& y) noexcept {
    if constexpr (St == 4) {
        x = _mm256_permute2x128_si256(v0, v1, 0x20);
        y = _mm256_permute2x128_si256(v0, v1, 0x31);
    } else if constexpr (St == 3) {
        const __m256i t0 = _mm256_permute4x64_epi64(v0, 0xD8);
        const __m256i t1 = _mm256_permute4x64_epi64(v1, 0xD8);
        x = _mm256_permute2x128_si256(t0, t1, 0x20);
        y = _mm256_permute2x128_si256(t0, t1, 0x31);
    } else {
        const __m256i sh = leaf_shuf_fwd(St);
        const __m256i t0 = _mm256_permute4x64_epi64(_mm256_shuffle_epi8(v0, sh), 0xD8);
        const __m256i t1 = _mm256_permute4x64_epi64(_mm256_shuffle_epi8(v1, sh), 0xD8);
        x = _mm256_permute2x128_si256(t0, t1, 0x20);
        y = _mm256_permute2x128_si256(t0, t1, 0x31);
    }
}

template <int St>
static CHEETAH_FORCE_INLINE void leaf_unpack_xy(__m256i x,
                                                __m256i y,
                                                __m256i& v0,
                                                __m256i& v1) noexcept {
    if constexpr (St == 4) {
        v0 = _mm256_permute2x128_si256(x, y, 0x20);
        v1 = _mm256_permute2x128_si256(x, y, 0x31);
    } else if constexpr (St == 3) {
        const __m256i t0 = _mm256_permute2x128_si256(x, y, 0x20);
        const __m256i t1 = _mm256_permute2x128_si256(x, y, 0x31);
        v0 = _mm256_permute4x64_epi64(t0, 0xD8);
        v1 = _mm256_permute4x64_epi64(t1, 0xD8);
    } else {
        const __m256i sh = leaf_shuf_inv(St);
        const __m256i t0 = _mm256_permute4x64_epi64(_mm256_permute2x128_si256(x, y, 0x20), 0xD8);
        const __m256i t1 = _mm256_permute4x64_epi64(_mm256_permute2x128_si256(x, y, 0x31), 0xD8);
        v0 = _mm256_shuffle_epi8(t0, sh);
        v1 = _mm256_shuffle_epi8(t1, sh);
    }
}

static CHEETAH_FORCE_INLINE void xor_lin_tw32(LinTw32& dst, const LinTw32& diff) noexcept {
    const __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst.k));
    const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(diff.k));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst.k), _mm_xor_si128(a, b));
}

template <int St, bool Forward>
CHEETAH_NOINLINE void leaf_stage_pass_gfni(uint8_t* planar,
                                           uint32_t r_begin,
                                           uint32_t r_end,
                                           LinTw32* tw_cur,
                                           const LinTw32* blk_diff_st,
                                           const uint8_t (*rel_st)[16]) noexcept {
    LinTw32 tw_r{};
    LinTw32 tw_p{};
    for (uint32_t r = r_begin; r < r_end; r += 2u) {
        if (r > 0u) {
            const uint32_t tz = ctz32(r);
            xor_lin_tw32(*tw_cur, blk_diff_st[tz]);
        }
        tw_r = *tw_cur;
        xor_lin_tw32(*tw_cur, blk_diff_st[0]);
        tw_p = *tw_cur;

        auto* p0 = reinterpret_cast<__m256i*>(planar + static_cast<size_t>(r) * 128u);
        auto* p1 = p0 + 4;
        if constexpr (Forward) {
            __m256i x_tmp, y0, y1, y2, y3;
            leaf_pack_xy<St>(_mm256_loadu_si256(p0), _mm256_loadu_si256(p1), x_tmp, y0);
            leaf_pack_xy<St>(_mm256_loadu_si256(p0 + 1), _mm256_loadu_si256(p1 + 1), x_tmp, y1);
            leaf_pack_xy<St>(_mm256_loadu_si256(p0 + 2), _mm256_loadu_si256(p1 + 2), x_tmp, y2);
            leaf_pack_xy<St>(_mm256_loadu_si256(p0 + 3), _mm256_loadu_si256(p1 + 3), x_tmp, y3);
            __m256i c0, c1, c2, c3;
            compiler_mem_barrier();
            mul32_lin_rel_gfni<St>(y0, y1, y2, y3, &tw_r, &tw_p, rel_st, c0, c1, c2, c3);
            compiler_mem_barrier();

            __m256i xi, yi, nv0, nv1;
            leaf_pack_xy<St>(_mm256_loadu_si256(p0), _mm256_loadu_si256(p1), xi, yi);
            xi = _mm256_xor_si256(xi, c0);
            leaf_unpack_xy<St>(xi, _mm256_xor_si256(xi, yi), nv0, nv1);
            _mm256_storeu_si256(p0, nv0);
            _mm256_storeu_si256(p1, nv1);

            leaf_pack_xy<St>(_mm256_loadu_si256(p0 + 1), _mm256_loadu_si256(p1 + 1), xi, yi);
            xi = _mm256_xor_si256(xi, c1);
            leaf_unpack_xy<St>(xi, _mm256_xor_si256(xi, yi), nv0, nv1);
            _mm256_storeu_si256(p0 + 1, nv0);
            _mm256_storeu_si256(p1 + 1, nv1);

            leaf_pack_xy<St>(_mm256_loadu_si256(p0 + 2), _mm256_loadu_si256(p1 + 2), xi, yi);
            xi = _mm256_xor_si256(xi, c2);
            leaf_unpack_xy<St>(xi, _mm256_xor_si256(xi, yi), nv0, nv1);
            _mm256_storeu_si256(p0 + 2, nv0);
            _mm256_storeu_si256(p1 + 2, nv1);

            leaf_pack_xy<St>(_mm256_loadu_si256(p0 + 3), _mm256_loadu_si256(p1 + 3), xi, yi);
            xi = _mm256_xor_si256(xi, c3);
            leaf_unpack_xy<St>(xi, _mm256_xor_si256(xi, yi), nv0, nv1);
            _mm256_storeu_si256(p0 + 3, nv0);
            _mm256_storeu_si256(p1 + 3, nv1);
        } else {
            __m256i xi, yi, ny0, ny1, ny2, ny3, nv0, nv1;
            leaf_pack_xy<St>(_mm256_loadu_si256(p0), _mm256_loadu_si256(p1), xi, yi);
            ny0 = _mm256_xor_si256(xi, yi);
            leaf_unpack_xy<St>(xi, ny0, nv0, nv1);
            _mm256_storeu_si256(p0, nv0);
            _mm256_storeu_si256(p1, nv1);

            leaf_pack_xy<St>(_mm256_loadu_si256(p0 + 1), _mm256_loadu_si256(p1 + 1), xi, yi);
            ny1 = _mm256_xor_si256(xi, yi);
            leaf_unpack_xy<St>(xi, ny1, nv0, nv1);
            _mm256_storeu_si256(p0 + 1, nv0);
            _mm256_storeu_si256(p1 + 1, nv1);

            leaf_pack_xy<St>(_mm256_loadu_si256(p0 + 2), _mm256_loadu_si256(p1 + 2), xi, yi);
            ny2 = _mm256_xor_si256(xi, yi);
            leaf_unpack_xy<St>(xi, ny2, nv0, nv1);
            _mm256_storeu_si256(p0 + 2, nv0);
            _mm256_storeu_si256(p1 + 2, nv1);

            leaf_pack_xy<St>(_mm256_loadu_si256(p0 + 3), _mm256_loadu_si256(p1 + 3), xi, yi);
            ny3 = _mm256_xor_si256(xi, yi);
            leaf_unpack_xy<St>(xi, ny3, nv0, nv1);
            _mm256_storeu_si256(p0 + 3, nv0);
            _mm256_storeu_si256(p1 + 3, nv1);

            __m256i c0, c1, c2, c3;
            compiler_mem_barrier();
            mul32_lin_rel_gfni<St>(ny0, ny1, ny2, ny3, &tw_r, &tw_p, rel_st, c0, c1, c2, c3);
            compiler_mem_barrier();

            leaf_pack_xy<St>(_mm256_loadu_si256(p0), _mm256_loadu_si256(p1), xi, yi);
            leaf_unpack_xy<St>(_mm256_xor_si256(xi, c0), yi, nv0, nv1);
            _mm256_storeu_si256(p0, nv0);
            _mm256_storeu_si256(p1, nv1);

            leaf_pack_xy<St>(_mm256_loadu_si256(p0 + 1), _mm256_loadu_si256(p1 + 1), xi, yi);
            leaf_unpack_xy<St>(_mm256_xor_si256(xi, c1), yi, nv0, nv1);
            _mm256_storeu_si256(p0 + 1, nv0);
            _mm256_storeu_si256(p1 + 1, nv1);

            leaf_pack_xy<St>(_mm256_loadu_si256(p0 + 2), _mm256_loadu_si256(p1 + 2), xi, yi);
            leaf_unpack_xy<St>(_mm256_xor_si256(xi, c2), yi, nv0, nv1);
            _mm256_storeu_si256(p0 + 2, nv0);
            _mm256_storeu_si256(p1 + 2, nv1);

            leaf_pack_xy<St>(_mm256_loadu_si256(p0 + 3), _mm256_loadu_si256(p1 + 3), xi, yi);
            leaf_unpack_xy<St>(_mm256_xor_si256(xi, c3), yi, nv0, nv1);
            _mm256_storeu_si256(p0 + 3, nv0);
            _mm256_storeu_si256(p1 + 3, nv1);
        }
    }
}

void gfni_lch_leaf5_planar(uint8_t* planar,
                           uint32_t n_blocks,
                           const LinTw32* base_tw5,
                           const LinTw32 (*blk_diff)[26],
                           const uint8_t (*rel_tw)[9][16],
                           bool forward) noexcept {
    LinTw32 cur[5];
    for (int s = 0; s < 5; ++s) cur[s] = base_tw5[s];
    constexpr uint32_t kTileBlks = 64u;  // 8 KiB L1d tile
    for (uint32_t r0 = 0u; r0 < n_blocks; r0 += kTileBlks) {
        const uint32_t r1 = (r0 + kTileBlks < n_blocks) ? (r0 + kTileBlks) : n_blocks;
        if (forward) {
            leaf_stage_pass_gfni<4, true>(planar, r0, r1, &cur[4], blk_diff[4], rel_tw[4]);
            leaf_stage_pass_gfni<3, true>(planar, r0, r1, &cur[3], blk_diff[3], rel_tw[3]);
            leaf_stage_pass_gfni<2, true>(planar, r0, r1, &cur[2], blk_diff[2], rel_tw[2]);
            leaf_stage_pass_gfni<1, true>(planar, r0, r1, &cur[1], blk_diff[1], rel_tw[1]);
            leaf_stage_pass_gfni<0, true>(planar, r0, r1, &cur[0], blk_diff[0], rel_tw[0]);
        } else {
            leaf_stage_pass_gfni<0, false>(planar, r0, r1, &cur[0], blk_diff[0], rel_tw[0]);
            leaf_stage_pass_gfni<1, false>(planar, r0, r1, &cur[1], blk_diff[1], rel_tw[1]);
            leaf_stage_pass_gfni<2, false>(planar, r0, r1, &cur[2], blk_diff[2], rel_tw[2]);
            leaf_stage_pass_gfni<3, false>(planar, r0, r1, &cur[3], blk_diff[3], rel_tw[3]);
            leaf_stage_pass_gfni<4, false>(planar, r0, r1, &cur[4], blk_diff[4], rel_tw[4]);
        }
    }
}

// 128B-row planar FFT/IFFT for 32-lane batched subproduct tree (S in {4, 8, 16, 32}).
CHEETAH_NOINLINE void batch32_fft_planar(uint8_t* buf,
                                         uint32_t S,
                                         uint32_t q,
                                         const LinTw32 (*tw_s)[16],
                                         bool forward) noexcept {
    if (forward) {
        for (int s = static_cast<int>(q) - 1; s >= 0; --s) {
            const uint32_t st = static_cast<uint32_t>(s);
            const uint32_t half = uint32_t{1} << st;
            const uint32_t step = half << 1u;
            const uint32_t num_g = S >> (st + 1u);
            for (uint32_t g = 0u; g < num_g; ++g) {
                const LinTw32* twp = &tw_s[st][g];
                const uint32_t base = g * step;
                for (uint32_t i = 0u; i < half; ++i) {
                    auto* xp = reinterpret_cast<__m256i*>(buf + static_cast<size_t>(base + i) * 128u);
                    auto* yp = reinterpret_cast<__m256i*>(buf + static_cast<size_t>(base + i + half) * 128u);
                    const __m256i y0 = _mm256_loadu_si256(yp);
                    const __m256i y1 = _mm256_loadu_si256(yp + 1);
                    const __m256i y2 = _mm256_loadu_si256(yp + 2);
                    const __m256i y3 = _mm256_loadu_si256(yp + 3);
                    __m256i c0, c1, c2, c3;
                    mul32_lin_scalar_gfni(y0, y1, y2, y3, twp, c0, c1, c2, c3);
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
        }
    } else {
        for (uint32_t st = 0u; st < q; ++st) {
            const uint32_t half = uint32_t{1} << st;
            const uint32_t step = half << 1u;
            const uint32_t num_g = S >> (st + 1u);
            for (uint32_t g = 0u; g < num_g; ++g) {
                const LinTw32* twp = &tw_s[st][g];
                const uint32_t base = g * step;
                for (uint32_t i = 0u; i < half; ++i) {
                    auto* xp = reinterpret_cast<__m256i*>(buf + static_cast<size_t>(base + i) * 128u);
                    auto* yp = reinterpret_cast<__m256i*>(buf + static_cast<size_t>(base + i + half) * 128u);
                    const __m256i ny0 = _mm256_xor_si256(_mm256_loadu_si256(xp), _mm256_loadu_si256(yp));
                    const __m256i ny1 = _mm256_xor_si256(_mm256_loadu_si256(xp + 1), _mm256_loadu_si256(yp + 1));
                    const __m256i ny2 = _mm256_xor_si256(_mm256_loadu_si256(xp + 2), _mm256_loadu_si256(yp + 2));
                    const __m256i ny3 = _mm256_xor_si256(_mm256_loadu_si256(xp + 3), _mm256_loadu_si256(yp + 3));
                    _mm256_storeu_si256(yp, ny0);
                    _mm256_storeu_si256(yp + 1, ny1);
                    _mm256_storeu_si256(yp + 2, ny2);
                    _mm256_storeu_si256(yp + 3, ny3);
                    __m256i c0, c1, c2, c3;
                    mul32_lin_scalar_gfni(ny0, ny1, ny2, ny3, twp, c0, c1, c2, c3);
                    _mm256_storeu_si256(xp, _mm256_xor_si256(_mm256_loadu_si256(xp), c0));
                    _mm256_storeu_si256(xp + 1, _mm256_xor_si256(_mm256_loadu_si256(xp + 1), c1));
                    _mm256_storeu_si256(xp + 2, _mm256_xor_si256(_mm256_loadu_si256(xp + 2), c2));
                    _mm256_storeu_si256(xp + 3, _mm256_xor_si256(_mm256_loadu_si256(xp + 3), c3));
                }
            }
        }
    }
}

CHEETAH_NOINLINE void batch32_apply_wrap(uint8_t* dst_poly,
                                         uint32_t S,
                                         uint32_t s_gam,
                                         uint32_t b_q,
                                         const uint8_t* mask32) noexcept {
    const __m256i vm = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(mask32));
    auto* p0 = reinterpret_cast<__m256i*>(dst_poly);
    auto* pS = reinterpret_cast<__m256i*>(dst_poly + static_cast<size_t>(S) * 128u);
    for (int pl = 0; pl < 4; ++pl) {
        const __m256i vg = _mm256_set1_epi8(static_cast<char>((s_gam >> (8 * pl)) & 0xFFu));
        const __m256i vb = _mm256_set1_epi8(static_cast<char>((b_q >> (8 * pl)) & 0xFFu));
        _mm256_storeu_si256(p0 + pl, _mm256_xor_si256(_mm256_loadu_si256(p0 + pl), _mm256_and_si256(vg, vm)));
        _mm256_storeu_si256(pS + pl, _mm256_and_si256(vb, vm));
    }
}

CHEETAH_NOINLINE void fill_ge_mask32(uint8_t* mask_row,
                                     const uint8_t* degs32,
                                     uint32_t need) noexcept {
    // 0-loop 1-op SIMD compare: degs32[b] in [0..32], need in [4..32] -> both fit in signed int8!
    const __m256i vd = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(degs32));
    const __m256i vt = _mm256_set1_epi8(static_cast<char>(need - 1u));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(mask_row), _mm256_cmpgt_epi8(vd, vt));
}

CHEETAH_NOINLINE void scale_128_lin_inplace(uint8_t* p, const LinTw32& tw) noexcept {
    auto* vp = reinterpret_cast<__m256i*>(p);
    __m256i c0, c1, c2, c3;
    mul32_lin_scalar_gfni(_mm256_loadu_si256(vp), _mm256_loadu_si256(vp + 1),
                          _mm256_loadu_si256(vp + 2), _mm256_loadu_si256(vp + 3),
                          &tw, c0, c1, c2, c3);
    _mm256_storeu_si256(vp, c0);
    _mm256_storeu_si256(vp + 1, c1);
    _mm256_storeu_si256(vp + 2, c2);
    _mm256_storeu_si256(vp + 3, c3);
}

void gfni_subproduct_batch32(const uint32_t* roots,
                             const uint32_t* starts32,
                             const uint8_t* degs32,
                             uint32_t* out_polys,
                             uint8_t* work16k,
                             const LinTw32 (*tw_s)[16],
                             const uint32_t* s_gamma6,
                             const uint32_t* b6,
                             const LinTw32& tw_b0,
                             uint8_t alpha,
                             const TowerTwiddle& tw_beta) noexcept {
    auto row_p = [&](uint32_t idx) noexcept -> uint8_t* {
        return work16k + static_cast<size_t>(idx) * 128u;
    };
    auto* u32_tmp0 = reinterpret_cast<uint32_t*>(row_p(120u));
    auto* u32_tmp1 = reinterpret_cast<uint32_t*>(row_p(121u));
    auto* u32_tmp2 = reinterpret_cast<uint32_t*>(row_p(122u));
    uint8_t* pl_tmp = row_p(123u);
    uint8_t* mask_row = row_p(124u);

    const uint32_t b0 = b6[0];
    const uint32_t b1 = b6[1];
    const bool unit_b0 = (b0 == 1u);

    // Level S = 2: 16 degree-<=2 polynomials into rows[0..47] (3 rows each)
    for (uint32_t j = 0u; j < 16u; ++j) {
        const uint32_t s0 = 2u * j;
        const uint32_t s1 = s0 + 1u;
        for (uint32_t b = 0u; b < 32u; ++b) {
            const uint32_t d = degs32[b];
            const uint32_t st = starts32[b];
            if (s1 < d) {
                const uint32_t r0 = roots[st + s0];
                const uint32_t r1 = roots[st + s1];
                u32_tmp0[b] = r0;
                u32_tmp1[b] = r1;
                u32_tmp2[b] = r0 ^ r1 ^ b0;
                reinterpret_cast<uint32_t*>(mask_row)[b] = b1;
            } else if (s0 < d) {
                u32_tmp0[b] = roots[st + s0];
                u32_tmp1[b] = 1u;
                u32_tmp2[b] = 1u;  // scaled by b0 below (1 * b0 == b0!)
                reinterpret_cast<uint32_t*>(mask_row)[b] = 0u;
            } else {
                u32_tmp0[b] = 1u;
                u32_tmp1[b] = 1u;
                u32_tmp2[b] = 0u;
                reinterpret_cast<uint32_t*>(mask_row)[b] = 0u;
            }
        }
        uint8_t* dst = row_p(3u * j);
        gfni_pack_u32_to_planar(dst, u32_tmp0, 32u);
        gfni_pack_u32_to_planar(pl_tmp, u32_tmp1, 32u);
        gfni_gf32_mul_planar(dst, pl_tmp, 128u, alpha, tw_beta);
        gfni_pack_u32_to_planar(dst + 128u, u32_tmp2, 32u);
        if (!unit_b0) {
            scale_128_lin_inplace(dst + 128u, tw_b0);
        }
        gfni_pack_u32_to_planar(dst + 256u, reinterpret_cast<const uint32_t*>(mask_row), 32u);
    }

    // Levels S = 4, 8, 16, 32 (q = 2, 3, 4, 5)
    struct LvlCfg { uint32_t q, S, pairs, in_row, out_row, ba_row, bb_row; };
    const LvlCfg lvls[4] = {
        {2u,  4u, 8u,  0u, 48u, 88u, 92u},
        {3u,  8u, 4u, 48u,  0u, 88u, 96u},
        {4u, 16u, 2u,  0u, 36u, 70u, 86u},
        {5u, 32u, 1u, 36u, 36u, 70u,  0u},
    };
    for (uint32_t li = 0u; li < 4u; ++li) {
        const LvlCfg& lc = lvls[li];
        const uint32_t half_rows = (lc.S >> 1u) + 1u;
        const uint32_t out_stride_rows = lc.S + 1u;
        uint8_t* ba = row_p(lc.ba_row);
        uint8_t* bb = row_p(lc.bb_row);
        for (uint32_t j = 0u; j < lc.pairs; ++j) {
            const uint8_t* pa = row_p(lc.in_row + (2u * j) * half_rows);
            const uint8_t* pb = row_p(lc.in_row + (2u * j + 1u) * half_rows);
            std::memcpy(ba, pa, static_cast<size_t>(half_rows) * 128u);
            std::memset(ba + static_cast<size_t>(half_rows) * 128u, 0,
                        static_cast<size_t>(lc.S - half_rows) * 128u);
            std::memcpy(bb, pb, static_cast<size_t>(half_rows) * 128u);
            std::memset(bb + static_cast<size_t>(half_rows) * 128u, 0,
                        static_cast<size_t>(lc.S - half_rows) * 128u);

            batch32_fft_planar(ba, lc.S, lc.q, tw_s, true);
            batch32_fft_planar(bb, lc.S, lc.q, tw_s, true);
            gfni_gf32_mul_planar(ba, bb, static_cast<size_t>(lc.S) * 128u, alpha, tw_beta);
            batch32_fft_planar(ba, lc.S, lc.q, tw_s, false);

            uint8_t* dst = row_p(lc.out_row + j * out_stride_rows);
            std::memcpy(dst, ba, static_cast<size_t>(lc.S) * 128u);
            const uint32_t need = (j + 1u) * lc.S;
            fill_ge_mask32(mask_row, degs32, need);
            batch32_apply_wrap(dst, lc.S, s_gamma6[lc.q], b6[lc.q], mask_row);
        }
    }

    // Unpack 33 planar rows at rows[36..68] -> out_polys[b * 33 + k]
    for (uint32_t k = 0u; k < 33u; ++k) {
        gfni_unpack_planar_to_u32(u32_tmp0, row_p(36u + k), 32u);
        for (uint32_t b = 0u; b < 32u; ++b) {
            out_polys[b * 33u + k] = u32_tmp0[b];
        }
    }
}

CHEETAH_NOINLINE void gfni_mont_fwd_pass(const uint32_t* __restrict vals,
                                         uint32_t* __restrict out,
                                         uint32_t n_blocks,
                                         uint32_t* __restrict final32_out,
                                         uint8_t alpha,
                                         const TowerTwiddle& tw_beta) noexcept {
    const uint8_t* alphap = &alpha;
    const TowerTwiddle* betap = &tw_beta;
    auto* out_b = reinterpret_cast<uint8_t*>(out);
    pack_32_u32_fast(out_b, vals);
    for (uint32_t i = 1u; i < n_blocks; ++i) {
        uint8_t* cur = out_b + static_cast<size_t>(i) * 128u;
        pack_32_u32_fast(cur, vals + static_cast<size_t>(i) * 32u);
        compiler_mem_barrier();
        gf32_mul_planar_1block(cur, cur, cur - 128u, alphap, betap);
    }
    unpack_32_u32_fast(final32_out, out_b + static_cast<size_t>(n_blocks - 1u) * 128u);
}

CHEETAH_NOINLINE void mont_bwd_mul_unpack_1block(uint32_t* dst_u32,
                                                 const uint8_t* inv_acc,
                                                 const uint8_t* prev_pref,
                                                 const uint8_t* alphap,
                                                 const TowerTwiddle* betap) noexcept {
    auto* tmp_p = reinterpret_cast<uint8_t*>(dst_u32);
    gf32_mul_planar_1block(tmp_p, inv_acc, prev_pref, alphap, betap);
    compiler_mem_barrier();
    unpack_32_u32_fast(dst_u32, tmp_p);
}

CHEETAH_NOINLINE void mont_bwd_pack_mul_1block(uint8_t* inv_acc,
                                               uint8_t* val_tmp,
                                               const uint32_t* vals_u32,
                                               const uint8_t* alphap,
                                               const TowerTwiddle* betap) noexcept {
    pack_32_u32_fast(val_tmp, vals_u32);
    compiler_mem_barrier();
    gf32_mul_planar_1block(inv_acc, inv_acc, val_tmp, alphap, betap);
}

CHEETAH_NOINLINE void gfni_mont_bwd_pass(const uint32_t* __restrict vals,
                                         uint32_t* __restrict out,
                                         uint32_t n_blocks,
                                         const uint32_t* __restrict inv32_in,
                                         uint8_t* __restrict scratch256,
                                         uint8_t alpha,
                                         const TowerTwiddle& tw_beta) noexcept {
    const uint8_t* alphap = &alpha;
    const TowerTwiddle* betap = &tw_beta;
    uint8_t* inv_acc_128 = scratch256;
    uint8_t* val_tmp_128 = scratch256 + 128u;
    pack_32_u32_fast(inv_acc_128, inv32_in);
    auto* out_b = reinterpret_cast<uint8_t*>(out);
    for (uint32_t i = n_blocks - 1u; i > 0u; --i) {
        const uint8_t* prev = out_b + static_cast<size_t>(i - 1u) * 128u;
        mont_bwd_mul_unpack_1block(out + static_cast<size_t>(i) * 32u, inv_acc_128, prev, alphap, betap);
        mont_bwd_pack_mul_1block(inv_acc_128, val_tmp_128, vals + static_cast<size_t>(i) * 32u, alphap, betap);
    }
    unpack_32_u32_fast(out, inv_acc_128);
}

static CHEETAH_FORCE_INLINE void store_128_opt(uint8_t* dst,
                                               __m256i v0, __m256i v1, __m256i v2, __m256i v3,
                                               bool nt_store) noexcept {
    auto* dp = reinterpret_cast<__m256i*>(dst);
    if (nt_store && (reinterpret_cast<uintptr_t>(dst) & uintptr_t(31u)) == 0u) {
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

// Zero-reload dual-output single-pass Karatsuba (8 acc + 4 single-pass src + 3 temp = 15/16 YMMs, 0 spills!).
// Eliminates all 4x Phase-3 reloads of sp[0..3]!
static CHEETAH_FORCE_INLINE void acc_lin32_2(__m256i& a0_0, __m256i& a0_1, __m256i& a0_2, __m256i& a0_3,
                                             __m256i& a1_0, __m256i& a1_1, __m256i& a1_2, __m256i& a1_3,
                                             const __m256i* sp,
                                             const LinTw32* tw0p,
                                             const LinTw32* tw1p) noexcept {
    sp = pin_ptr(sp);
    tw0p = pin_ptr(tw0p);
    tw1p = pin_ptr(tw1p);
    __m256i s0 = _mm256_loadu_si256(sp);
    __m256i s1 = _mm256_loadu_si256(sp + 1);
    const __m256i s2 = _mm256_loadu_si256(sp + 2);
    const __m256i s3 = _mm256_loadu_si256(sp + 3);
    // Block m0: (s0, s1)
    {
        {
            const __m256i t0 = gf256_mul_m256(s0, bc_u8_mem(&tw0p->k[0]));
            {
                const __m256i p0l = _mm256_xor_si256(t0, gf256_mul_m256(s1, bc_u8_mem(&tw0p->k[1])));
                a0_0 = _mm256_xor_si256(a0_0, p0l);
                a0_2 = _mm256_xor_si256(a0_2, p0l);
            }
            {
                const __m256i p0h = _mm256_xor_si256(t0, gf256_mul_m256(_mm256_xor_si256(s0, s1), bc_u8_mem(&tw0p->k[2])));
                a0_1 = _mm256_xor_si256(a0_1, p0h);
                a0_3 = _mm256_xor_si256(a0_3, p0h);
            }
        }
        {
            const __m256i t0 = gf256_mul_m256(s0, bc_u8_mem(&tw1p->k[0]));
            {
                const __m256i p0l = _mm256_xor_si256(t0, gf256_mul_m256(s1, bc_u8_mem(&tw1p->k[1])));
                a1_0 = _mm256_xor_si256(a1_0, p0l);
                a1_2 = _mm256_xor_si256(a1_2, p0l);
            }
            {
                const __m256i p0h = _mm256_xor_si256(t0, gf256_mul_m256(_mm256_xor_si256(s0, s1), bc_u8_mem(&tw1p->k[2])));
                a1_1 = _mm256_xor_si256(a1_1, p0h);
                a1_3 = _mm256_xor_si256(a1_3, p0h);
            }
        }
        fence_ymm8(a0_0, a0_1, a0_2, a0_3, a1_0, a1_1, a1_2, a1_3);
    }
    // Block m1: (s2, s3)
    {
        {
            const __m256i t0 = gf256_mul_m256(s2, bc_u8_mem(&tw0p->k[3]));
            a0_0 = _mm256_xor_si256(a0_0, _mm256_xor_si256(t0, gf256_mul_m256(s3, bc_u8_mem(&tw0p->k[4]))));
            a0_1 = _mm256_xor_si256(a0_1, _mm256_xor_si256(t0, gf256_mul_m256(_mm256_xor_si256(s2, s3), bc_u8_mem(&tw0p->k[5]))));
        }
        {
            const __m256i t0 = gf256_mul_m256(s2, bc_u8_mem(&tw1p->k[3]));
            a1_0 = _mm256_xor_si256(a1_0, _mm256_xor_si256(t0, gf256_mul_m256(s3, bc_u8_mem(&tw1p->k[4]))));
            a1_1 = _mm256_xor_si256(a1_1, _mm256_xor_si256(t0, gf256_mul_m256(_mm256_xor_si256(s2, s3), bc_u8_mem(&tw1p->k[5]))));
        }
    }
    // Block m2: (s0 ^ s2, s1 ^ s3) -- s2, s3 die here!
    {
        s0 = _mm256_xor_si256(s0, s2);
        s1 = _mm256_xor_si256(s1, s3);
        {
            const __m256i t0 = gf256_mul_m256(s0, bc_u8_mem(&tw0p->k[6]));
            a0_2 = _mm256_xor_si256(a0_2, _mm256_xor_si256(t0, gf256_mul_m256(s1, bc_u8_mem(&tw0p->k[7]))));
            a0_3 = _mm256_xor_si256(a0_3, _mm256_xor_si256(t0, gf256_mul_m256(_mm256_xor_si256(s0, s1), bc_u8_mem(&tw0p->k[8]))));
        }
        {
            const __m256i t0 = gf256_mul_m256(s0, bc_u8_mem(&tw1p->k[6]));
            a1_2 = _mm256_xor_si256(a1_2, _mm256_xor_si256(t0, gf256_mul_m256(s1, bc_u8_mem(&tw1p->k[7]))));
            a1_3 = _mm256_xor_si256(a1_3, _mm256_xor_si256(t0, gf256_mul_m256(_mm256_xor_si256(s0, s1), bc_u8_mem(&tw1p->k[8]))));
        }
    }
}

CHEETAH_NOINLINE void gfni_bary32_xor_accum(uint8_t* __restrict dst0,
                                            const uint8_t* const* __restrict srcs,
                                            uint32_t count, size_t len,
                                            bool first_batch, bool nt_store) noexcept {
    if (count == 0u) {
        if (first_batch && len > 0u) std::memset(dst0, 0, len);
        return;
    }
    const size_t full128 = len & ~size_t(127u);
    if (full128 > 8192u && !nt_store) {
        const __m256i z = _mm256_setzero_si256();
        uint32_t jb = 0u;
        for (; jb + 4u <= count; jb += 4u) {
            const bool fb = first_batch && (jb == 0u);
            const uint8_t* s0 = srcs[jb];
            const uint8_t* s1 = srcs[jb + 1u];
            const uint8_t* s2 = srcs[jb + 2u];
            const uint8_t* s3 = srcs[jb + 3u];
            for (size_t pos = 0u; pos + 64u <= full128; pos += 64u) {
                auto* dp = reinterpret_cast<__m256i*>(dst0 + pos);
                __m256i a0 = fb ? z : _mm256_loadu_si256(dp);
                __m256i a1 = fb ? z : _mm256_loadu_si256(dp + 1);
                const auto* p0 = reinterpret_cast<const __m256i*>(s0 + pos);
                const auto* p1 = reinterpret_cast<const __m256i*>(s1 + pos);
                const auto* p2 = reinterpret_cast<const __m256i*>(s2 + pos);
                const auto* p3 = reinterpret_cast<const __m256i*>(s3 + pos);
                a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(p0));
                a1 = _mm256_xor_si256(a1, _mm256_loadu_si256(p0 + 1));
                a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(p1));
                a1 = _mm256_xor_si256(a1, _mm256_loadu_si256(p1 + 1));
                a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(p2));
                a1 = _mm256_xor_si256(a1, _mm256_loadu_si256(p2 + 1));
                a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(p3));
                a1 = _mm256_xor_si256(a1, _mm256_loadu_si256(p3 + 1));
                _mm256_storeu_si256(dp, a0);
                _mm256_storeu_si256(dp + 1, a1);
            }
        }
        if (jb < count) {
            const bool fb = first_batch && (jb == 0u);
            for (size_t pos = 0u; pos + 64u <= full128; pos += 64u) {
                auto* dp = reinterpret_cast<__m256i*>(dst0 + pos);
                __m256i a0 = fb ? z : _mm256_loadu_si256(dp);
                __m256i a1 = fb ? z : _mm256_loadu_si256(dp + 1);
                for (uint32_t j = jb; j < count; ++j) {
                    const auto* sp = reinterpret_cast<const __m256i*>(srcs[j] + pos);
                    a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(sp));
                    a1 = _mm256_xor_si256(a1, _mm256_loadu_si256(sp + 1));
                }
                _mm256_storeu_si256(dp, a0);
                _mm256_storeu_si256(dp + 1, a1);
            }
        }
        if ((len & size_t(64u)) != 0u) {
            auto* dp = reinterpret_cast<__m256i*>(dst0 + full128);
            __m256i a0 = first_batch ? z : _mm256_loadu_si256(dp);
            __m256i a1 = first_batch ? z : _mm256_loadu_si256(dp + 1);
            for (uint32_t j = 0u; j < count; ++j) {
                const auto* sp = reinterpret_cast<const __m256i*>(srcs[j] + full128);
                a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(sp));
                a1 = _mm256_xor_si256(a1, _mm256_loadu_si256(sp + 1));
            }
            _mm256_storeu_si256(dp, a0);
            _mm256_storeu_si256(dp + 1, a1);
        }
        return;
    }
    if (full128 >= 1024u && !nt_store) {
        constexpr uint32_t kJBlock = 4u;
        constexpr size_t kXorTile = 16384u;
        for (uint32_t jb = 0u; jb < count; jb += kJBlock) {
            const uint32_t j_end = (jb + kJBlock < count) ? (jb + kJBlock) : count;
            const bool fb = first_batch && (jb == 0u);
            for (size_t base = 0u; base < full128; base += kXorTile) {
                const size_t tile_end = (base + kXorTile < full128) ? (base + kXorTile) : full128;
                uint32_t j = jb;
                if (fb) {
                    std::memcpy(dst0 + base, srcs[jb] + base, tile_end - base);
                    j = jb + 1u;
                }
                for (; j < j_end; ++j) {
                    const uint8_t* s = srcs[j];
                    for (size_t pos = base; pos + 128u <= tile_end; pos += 128u) {
                        auto* dp = reinterpret_cast<__m256i*>(dst0 + pos);
                        const auto* sp = reinterpret_cast<const __m256i*>(s + pos);
                        _mm256_storeu_si256(dp, _mm256_xor_si256(_mm256_loadu_si256(dp), _mm256_loadu_si256(sp)));
                        _mm256_storeu_si256(dp + 1, _mm256_xor_si256(_mm256_loadu_si256(dp + 1), _mm256_loadu_si256(sp + 1)));
                        _mm256_storeu_si256(dp + 2, _mm256_xor_si256(_mm256_loadu_si256(dp + 2), _mm256_loadu_si256(sp + 2)));
                        _mm256_storeu_si256(dp + 3, _mm256_xor_si256(_mm256_loadu_si256(dp + 3), _mm256_loadu_si256(sp + 3)));
                    }
                }
            }
        }
        if ((len & size_t(64u)) != 0u) {
            auto* dp = reinterpret_cast<__m256i*>(dst0 + full128);
            __m256i a0 = first_batch ? _mm256_setzero_si256() : _mm256_loadu_si256(dp);
            __m256i a1 = first_batch ? _mm256_setzero_si256() : _mm256_loadu_si256(dp + 1);
            for (uint32_t j = 0u; j < count; ++j) {
                const auto* sp = reinterpret_cast<const __m256i*>(srcs[j] + full128);
                a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(sp));
                a1 = _mm256_xor_si256(a1, _mm256_loadu_si256(sp + 1));
            }
            _mm256_storeu_si256(dp, a0);
            _mm256_storeu_si256(dp + 1, a1);
        }
        return;
    }
    for (size_t pos = 0u; pos + 128u <= full128; pos += 128u) {
        const auto* dp = reinterpret_cast<const __m256i*>(dst0 + pos);
        __m256i a0 = first_batch ? _mm256_setzero_si256() : _mm256_loadu_si256(dp);
        __m256i a1 = first_batch ? _mm256_setzero_si256() : _mm256_loadu_si256(dp + 1);
        __m256i a2 = first_batch ? _mm256_setzero_si256() : _mm256_loadu_si256(dp + 2);
        __m256i a3 = first_batch ? _mm256_setzero_si256() : _mm256_loadu_si256(dp + 3);
        for (uint32_t j = 0u; j < count; ++j) {
            const auto* sp = reinterpret_cast<const __m256i*>(srcs[j] + pos);
            a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(sp));
            a1 = _mm256_xor_si256(a1, _mm256_loadu_si256(sp + 1));
            a2 = _mm256_xor_si256(a2, _mm256_loadu_si256(sp + 2));
            a3 = _mm256_xor_si256(a3, _mm256_loadu_si256(sp + 3));
        }
        store_128_opt(dst0 + pos, a0, a1, a2, a3, nt_store);
    }
    if ((len & size_t(64u)) != 0u) {
        auto* dp = reinterpret_cast<__m256i*>(dst0 + full128);
        __m256i a0 = first_batch ? _mm256_setzero_si256() : _mm256_loadu_si256(dp);
        __m256i a1 = first_batch ? _mm256_setzero_si256() : _mm256_loadu_si256(dp + 1);
        for (uint32_t j = 0u; j < count; ++j) {
            const auto* sp = reinterpret_cast<const __m256i*>(srcs[j] + full128);
            a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(sp));
            a1 = _mm256_xor_si256(a1, _mm256_loadu_si256(sp + 1));
        }
        _mm256_storeu_si256(dp, a0);
        _mm256_storeu_si256(dp + 1, a1);
    }
}

// XFER-03/04: Delayed 3-product Karatsuba NR=1 (6 acc + 4 single-pass src + 3 temp = 13/16 YMMs, 0 spills!).
CHEETAH_NOINLINE void gfni_bary32_accum_1_dk_lin_main(uint8_t* __restrict dst0,
                                                      const uint8_t* const* __restrict srcs,
                                                      const LinTw32* __restrict tw0,
                                                      uint32_t count, size_t full128,
                                                      bool first_batch, bool nt_store) noexcept {
    constexpr uint32_t kJBlock = 16u;
    for (uint32_t jb = 0u; jb < count; jb += kJBlock) {
        const uint32_t j_end = (jb + kJBlock < count) ? (jb + kJBlock) : count;
        const bool fb = first_batch && (jb == 0u);
        const bool nt = nt_store && (j_end == count);
    for (size_t pos = 0u; pos + 128u <= full128; pos += 128u) {
        __m256i p0l = _mm256_setzero_si256();
        __m256i p0h = _mm256_setzero_si256();
        __m256i p1l = _mm256_setzero_si256();
        __m256i p1h = _mm256_setzero_si256();
        __m256i p2l = _mm256_setzero_si256();
        __m256i p2h = _mm256_setzero_si256();
        for (uint32_t j = jb; j < j_end; ++j) {
            const auto* sp = reinterpret_cast<const __m256i*>(srcs[j] + pos);
            const LinTw32* twp = pin_ptr(&tw0[j]);
            __m256i s0 = _mm256_loadu_si256(sp);
            __m256i s1 = _mm256_loadu_si256(sp + 1);
            const __m256i s2 = _mm256_loadu_si256(sp + 2);
            const __m256i s3 = _mm256_loadu_si256(sp + 3);
            {
                const __m256i t0 = gf256_mul_m256(s0, bc_u8_mem(&twp->k[0]));
                p0l = _mm256_xor_si256(p0l, _mm256_xor_si256(t0, gf256_mul_m256(s1, bc_u8_mem(&twp->k[1]))));
                p0h = _mm256_xor_si256(p0h, _mm256_xor_si256(t0, gf256_mul_m256(_mm256_xor_si256(s0, s1), bc_u8_mem(&twp->k[2]))));
            }
            {
                const __m256i t0 = gf256_mul_m256(s2, bc_u8_mem(&twp->k[3]));
                p1l = _mm256_xor_si256(p1l, _mm256_xor_si256(t0, gf256_mul_m256(s3, bc_u8_mem(&twp->k[4]))));
                p1h = _mm256_xor_si256(p1h, _mm256_xor_si256(t0, gf256_mul_m256(_mm256_xor_si256(s2, s3), bc_u8_mem(&twp->k[5]))));
            }
            {
                s0 = _mm256_xor_si256(s0, s2);
                s1 = _mm256_xor_si256(s1, s3);
                const __m256i t0 = gf256_mul_m256(s0, bc_u8_mem(&twp->k[6]));
                p2l = _mm256_xor_si256(p2l, _mm256_xor_si256(t0, gf256_mul_m256(s1, bc_u8_mem(&twp->k[7]))));
                p2h = _mm256_xor_si256(p2h, _mm256_xor_si256(t0, gf256_mul_m256(_mm256_xor_si256(s0, s1), bc_u8_mem(&twp->k[8]))));
            }
        }
        __m256i acc0 = _mm256_xor_si256(p0l, p1l);
        __m256i acc1 = _mm256_xor_si256(p0h, p1h);
        __m256i acc2 = _mm256_xor_si256(p0l, p2l);
        __m256i acc3 = _mm256_xor_si256(p0h, p2h);
        if (!fb) {
            const auto* dp = reinterpret_cast<const __m256i*>(dst0 + pos);
            acc0 = _mm256_xor_si256(acc0, _mm256_loadu_si256(dp));
            acc1 = _mm256_xor_si256(acc1, _mm256_loadu_si256(dp + 1));
            acc2 = _mm256_xor_si256(acc2, _mm256_loadu_si256(dp + 2));
            acc3 = _mm256_xor_si256(acc3, _mm256_loadu_si256(dp + 3));
        }
        store_128_opt(dst0 + pos, acc0, acc1, acc2, acc3, nt);
    }
    }
}

CHEETAH_NOINLINE void gfni_bary32_accum_1_lin_tail(uint8_t* __restrict dst0,
                                                   const uint8_t* const* __restrict srcs,
                                                   const LinTw32* __restrict tw0,
                                                   uint32_t count, size_t tail_off,
                                                   bool first_batch) noexcept {
    __m128i acc0 = first_batch ? _mm_setzero_si128() : _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst0 + tail_off));
    __m128i acc1 = first_batch ? _mm_setzero_si128() : _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst0 + tail_off + 16));
    __m128i acc2 = first_batch ? _mm_setzero_si128() : _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst0 + tail_off + 32));
    __m128i acc3 = first_batch ? _mm_setzero_si128() : _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst0 + tail_off + 48));
    for (uint32_t j = 0u; j < count; ++j) {
        const auto* sp = reinterpret_cast<const __m128i*>(srcs[j] + tail_off);
        const LinTw32* twp = pin_ptr(&tw0[j]);
        const __m128i a0 = _mm_loadu_si128(sp);
        const __m128i a1 = _mm_loadu_si128(sp + 1);
        __m128i t = gf256_mul_m128(a0, gf256_mulmat_128(twp->k[0]));
        acc0 = _mm_xor_si128(acc0, t); acc1 = _mm_xor_si128(acc1, t);
        acc2 = _mm_xor_si128(acc2, t); acc3 = _mm_xor_si128(acc3, t);
        t = gf256_mul_m128(a1, gf256_mulmat_128(twp->k[1]));
        acc0 = _mm_xor_si128(acc0, t); acc2 = _mm_xor_si128(acc2, t);
        t = gf256_mul_m128(_mm_xor_si128(a0, a1), gf256_mulmat_128(twp->k[2]));
        acc1 = _mm_xor_si128(acc1, t); acc3 = _mm_xor_si128(acc3, t);

        const __m128i a2 = _mm_loadu_si128(sp + 2);
        const __m128i a3 = _mm_loadu_si128(sp + 3);
        t = gf256_mul_m128(a2, gf256_mulmat_128(twp->k[3]));
        acc0 = _mm_xor_si128(acc0, t); acc1 = _mm_xor_si128(acc1, t);
        t = gf256_mul_m128(a3, gf256_mulmat_128(twp->k[4]));
        acc0 = _mm_xor_si128(acc0, t);
        t = gf256_mul_m128(_mm_xor_si128(a2, a3), gf256_mulmat_128(twp->k[5]));
        acc1 = _mm_xor_si128(acc1, t);

        const __m128i s0 = _mm_xor_si128(a0, a2);
        const __m128i s1 = _mm_xor_si128(a1, a3);
        t = gf256_mul_m128(s0, gf256_mulmat_128(twp->k[6]));
        acc2 = _mm_xor_si128(acc2, t); acc3 = _mm_xor_si128(acc3, t);
        t = gf256_mul_m128(s1, gf256_mulmat_128(twp->k[7]));
        acc2 = _mm_xor_si128(acc2, t);
        t = gf256_mul_m128(_mm_xor_si128(s0, s1), gf256_mulmat_128(twp->k[8]));
        acc3 = _mm_xor_si128(acc3, t);
    }
    auto* dp = reinterpret_cast<__m128i*>(dst0 + tail_off);
    _mm_storeu_si128(dp, acc0);
    _mm_storeu_si128(dp + 1, acc1);
    _mm_storeu_si128(dp + 2, acc2);
    _mm_storeu_si128(dp + 3, acc3);
}

void gfni_bary32_accum_1_lin(uint8_t* __restrict dst0,
                             const uint8_t* const* __restrict srcs,
                             const LinTw32* __restrict tw0,
                             uint32_t count, size_t len,
                             bool first_batch, bool nt_store) noexcept {
    if (count == 0u) {
        if (first_batch && len > 0u) std::memset(dst0, 0, len);
        return;
    }
    const size_t full128 = len & ~size_t(127u);
    if (full128 > 0u) {
        gfni_bary32_accum_1_dk_lin_main(dst0, srcs, tw0, count, full128, first_batch, nt_store);
    }
    if ((len & size_t(64u)) != 0u) gfni_bary32_accum_1_lin_tail(dst0, srcs, tw0, count, full128, first_batch);
}

CHEETAH_NOINLINE void gfni_bary32_accum_2_lin_main(uint8_t* __restrict dst0,
                                                   uint8_t* __restrict dst1,
                                                   const uint8_t* const* __restrict srcs,
                                                   const LinTw32* __restrict tw0,
                                                   const LinTw32* __restrict tw1,
                                                   uint32_t count, size_t full128,
                                                   bool first_batch, bool nt_store) noexcept {
    constexpr uint32_t kJBlock = 16u;
    for (uint32_t jb = 0u; jb < count; jb += kJBlock) {
        const uint32_t j_end = (jb + kJBlock < count) ? (jb + kJBlock) : count;
        const bool fb = first_batch && (jb == 0u);
        const bool nt = nt_store && (j_end == count);
    for (size_t pos = 0u; pos + 128u <= full128; pos += 128u) {
        const auto* d0p = reinterpret_cast<const __m256i*>(dst0 + pos);
        const auto* d1p = reinterpret_cast<const __m256i*>(dst1 + pos);
        __m256i a0_0 = fb ? _mm256_setzero_si256() : _mm256_loadu_si256(d0p);
        __m256i a0_1 = fb ? _mm256_setzero_si256() : _mm256_loadu_si256(d0p + 1);
        __m256i a0_2 = fb ? _mm256_setzero_si256() : _mm256_loadu_si256(d0p + 2);
        __m256i a0_3 = fb ? _mm256_setzero_si256() : _mm256_loadu_si256(d0p + 3);
        __m256i a1_0 = fb ? _mm256_setzero_si256() : _mm256_loadu_si256(d1p);
        __m256i a1_1 = fb ? _mm256_setzero_si256() : _mm256_loadu_si256(d1p + 1);
        __m256i a1_2 = fb ? _mm256_setzero_si256() : _mm256_loadu_si256(d1p + 2);
        __m256i a1_3 = fb ? _mm256_setzero_si256() : _mm256_loadu_si256(d1p + 3);
        for (uint32_t j = jb; j < j_end; ++j) {
            const auto* sp = reinterpret_cast<const __m256i*>(srcs[j] + pos);
            acc_lin32_2(a0_0, a0_1, a0_2, a0_3, a1_0, a1_1, a1_2, a1_3, sp, &tw0[j], &tw1[j]);
        }
        store_128_opt(dst0 + pos, a0_0, a0_1, a0_2, a0_3, nt);
        store_128_opt(dst1 + pos, a1_0, a1_1, a1_2, a1_3, nt);
    }
    }
}

void gfni_bary32_accum_2_lin(uint8_t* __restrict dst0,
                             uint8_t* __restrict dst1,
                             const uint8_t* const* __restrict srcs,
                             const LinTw32* __restrict tw0,
                             const LinTw32* __restrict tw1,
                             uint32_t count, size_t len,
                             bool first_batch, bool nt_store) noexcept {
    if (count == 0u) {
        if (first_batch && len > 0u) {
            std::memset(dst0, 0, len);
            std::memset(dst1, 0, len);
        }
        return;
    }
    const size_t full128 = len & ~size_t(127u);
    if (full128 > 0u) {
        gfni_bary32_accum_2_lin_main(dst0, dst1, srcs, tw0, tw1, count, full128, first_batch, nt_store);
    }
    if ((len & size_t(64u)) != 0u) {
        gfni_bary32_accum_1_lin_tail(dst0, srcs, tw0, count, full128, first_batch);
        gfni_bary32_accum_1_lin_tail(dst1, srcs, tw1, count, full128, first_batch);
    }
}

CHEETAH_NOINLINE void gfni_bary32_accum_1_xor_lin_main(uint8_t* __restrict dst_w0,
                                                       uint8_t* __restrict dst_xor,
                                                       const uint8_t* const* __restrict srcs,
                                                       const LinTw32* __restrict tw0,
                                                       uint32_t count, size_t full128,
                                                       bool first_batch, bool nt_store) noexcept {
    constexpr uint32_t kJBlock = 16u;
    for (uint32_t jb = 0u; jb < count; jb += kJBlock) {
        const uint32_t j_end = (jb + kJBlock < count) ? (jb + kJBlock) : count;
        const bool fb = first_batch && (jb == 0u);
        const bool nt = nt_store && (j_end == count);
    for (size_t pos = 0u; pos + 128u <= full128; pos += 128u) {
        const auto* dwp = reinterpret_cast<const __m256i*>(dst_w0 + pos);
        const auto* dxp = reinterpret_cast<const __m256i*>(dst_xor + pos);
        __m256i aw0 = fb ? _mm256_setzero_si256() : _mm256_loadu_si256(dwp);
        __m256i aw1 = fb ? _mm256_setzero_si256() : _mm256_loadu_si256(dwp + 1);
        __m256i aw2 = fb ? _mm256_setzero_si256() : _mm256_loadu_si256(dwp + 2);
        __m256i aw3 = fb ? _mm256_setzero_si256() : _mm256_loadu_si256(dwp + 3);
        __m256i ax0 = fb ? _mm256_setzero_si256() : _mm256_loadu_si256(dxp);
        __m256i ax1 = fb ? _mm256_setzero_si256() : _mm256_loadu_si256(dxp + 1);
        __m256i ax2 = fb ? _mm256_setzero_si256() : _mm256_loadu_si256(dxp + 2);
        __m256i ax3 = fb ? _mm256_setzero_si256() : _mm256_loadu_si256(dxp + 3);
        for (uint32_t j = jb; j < j_end; ++j) {
            const auto* sp = pin_ptr(reinterpret_cast<const __m256i*>(srcs[j] + pos));
            const LinTw32* twp = pin_ptr(&tw0[j]);
            __m256i s0 = _mm256_loadu_si256(sp);
            __m256i s1 = _mm256_loadu_si256(sp + 1);
            const __m256i s2 = _mm256_loadu_si256(sp + 2);
            const __m256i s3 = _mm256_loadu_si256(sp + 3);
            ax0 = _mm256_xor_si256(ax0, s0);
            ax1 = _mm256_xor_si256(ax1, s1);
            ax2 = _mm256_xor_si256(ax2, s2);
            ax3 = _mm256_xor_si256(ax3, s3);
            {
                const __m256i t0 = gf256_mul_m256(s0, bc_u8_mem(&twp->k[0]));
                {
                    const __m256i p0l = _mm256_xor_si256(t0, gf256_mul_m256(s1, bc_u8_mem(&twp->k[1])));
                    aw0 = _mm256_xor_si256(aw0, p0l);
                    aw2 = _mm256_xor_si256(aw2, p0l);
                }
                {
                    const __m256i p0h = _mm256_xor_si256(t0, gf256_mul_m256(_mm256_xor_si256(s0, s1), bc_u8_mem(&twp->k[2])));
                    aw1 = _mm256_xor_si256(aw1, p0h);
                    aw3 = _mm256_xor_si256(aw3, p0h);
                }
                fence_ymm8(aw0, aw1, aw2, aw3, ax0, ax1, ax2, ax3);
            }
            {
                const __m256i t0 = gf256_mul_m256(s2, bc_u8_mem(&twp->k[3]));
                aw0 = _mm256_xor_si256(aw0, _mm256_xor_si256(t0, gf256_mul_m256(s3, bc_u8_mem(&twp->k[4]))));
                aw1 = _mm256_xor_si256(aw1, _mm256_xor_si256(t0, gf256_mul_m256(_mm256_xor_si256(s2, s3), bc_u8_mem(&twp->k[5]))));
            }
            {
                s0 = _mm256_xor_si256(s0, s2);
                s1 = _mm256_xor_si256(s1, s3);
                const __m256i t0 = gf256_mul_m256(s0, bc_u8_mem(&twp->k[6]));
                aw2 = _mm256_xor_si256(aw2, _mm256_xor_si256(t0, gf256_mul_m256(s1, bc_u8_mem(&twp->k[7]))));
                aw3 = _mm256_xor_si256(aw3, _mm256_xor_si256(t0, gf256_mul_m256(_mm256_xor_si256(s0, s1), bc_u8_mem(&twp->k[8]))));
            }
        }
        store_128_opt(dst_w0 + pos, aw0, aw1, aw2, aw3, nt);
        store_128_opt(dst_xor + pos, ax0, ax1, ax2, ax3, nt);
    }
    }
}

void gfni_bary32_accum_1_xor_lin(uint8_t* __restrict dst_w0,
                                 uint8_t* __restrict dst_xor,
                                 const uint8_t* const* __restrict srcs,
                                 const LinTw32* __restrict tw0,
                                 uint32_t count, size_t len,
                                 bool first_batch, bool nt_store) noexcept {
    if (count == 0u) {
        if (first_batch && len > 0u) {
            std::memset(dst_w0, 0, len);
            std::memset(dst_xor, 0, len);
        }
        return;
    }
    const size_t full128 = len & ~size_t(127u);
    if (full128 > 0u) {
        gfni_bary32_accum_1_xor_lin_main(dst_w0, dst_xor, srcs, tw0, count, full128, first_batch, nt_store);
    }
    if ((len & size_t(64u)) != 0u) {
        gfni_bary32_accum_1_lin_tail(dst_w0, srcs, tw0, count, full128, first_batch);
        auto* dp = reinterpret_cast<__m256i*>(dst_xor + full128);
        __m256i x0 = first_batch ? _mm256_setzero_si256() : _mm256_loadu_si256(dp);
        __m256i x1 = first_batch ? _mm256_setzero_si256() : _mm256_loadu_si256(dp + 1);
        for (uint32_t j = 0u; j < count; ++j) {
            const auto* sp = reinterpret_cast<const __m256i*>(srcs[j] + full128);
            x0 = _mm256_xor_si256(x0, _mm256_loadu_si256(sp));
            x1 = _mm256_xor_si256(x1, _mm256_loadu_si256(sp + 1));
        }
        _mm256_storeu_si256(dp, x0);
        _mm256_storeu_si256(dp + 1, x1);
    }
}

// ============================================================================
// ALGO-08: AVX2+GFNI GF(2^16)-Subfield-Factored GF(2^32) Accumulators (NR=1..4)
//   - Full 128B packets [32B b0|32B b1|32B b2|32B b3]: 2x 64B [32B lo|32B hi] pairs
//     (0 shuffles! 2*NR acc + 3 src + 2 temp <= 13/16 YMMs -> 0 spills for NR=1..4!).
//   - Terminal 64B tail [16B b0|16B b1|16B b2|16B b3]: MANDATORY P0 split via
//     permute2x128 ([16B b0|16B b2] & [16B b1|16B b3]), NEVER [32B lo|32B hi]!
// ============================================================================

static CHEETAH_FORCE_INLINE void gf16sub256_step(
    __m256i& al, __m256i& ah, __m256i lo, __m256i hi, __m256i sum,
    const TowerTwiddle* twp) noexcept {
    twp = pin_ptr(twp);
    const __m256i m0 = gf256_mul_m256(lo, bc_u8_mem(&twp->k0));
    al = _mm256_xor_si256(al, _mm256_xor_si256(m0, gf256_mul_m256(hi, bc_u8_mem(&twp->k1))));
    ah = _mm256_xor_si256(ah, _mm256_xor_si256(m0, gf256_mul_m256(sum, bc_u8_mem(&twp->k2))));
}

static CHEETAH_FORCE_INLINE void store_64_opt_gfni(
    uint8_t* dst, __m256i lo, __m256i hi, bool nt_store) noexcept {
    auto* dp = reinterpret_cast<__m256i*>(dst);
    if (nt_store && (reinterpret_cast<uintptr_t>(dst) & uintptr_t(31u)) == 0u) {
        _mm256_stream_si256(dp, lo);
        _mm256_stream_si256(dp + 1, hi);
    } else {
        _mm256_storeu_si256(dp, lo);
        _mm256_storeu_si256(dp + 1, hi);
    }
}

template <uint32_t NR, bool Row0Xor>
CHEETAH_NOINLINE void gfni_gf16sub_jouter_block(
    uint8_t* __restrict dst0, uint8_t* __restrict dst1,
    uint8_t* __restrict dst2, uint8_t* __restrict dst3,
    const uint8_t* const* __restrict srcs,
    const TowerTwiddle* __restrict tw0, const TowerTwiddle* __restrict tw1,
    const TowerTwiddle* __restrict tw2, const TowerTwiddle* __restrict tw3,
    uint32_t jb, uint32_t j_end, size_t base, size_t tile_end) noexcept {
    const __m256i z = _mm256_setzero_si256();
    for (uint32_t j = jb; j < j_end; ++j) {
        const uint8_t* s = srcs[j];
        __m256i k0_0 = z, k1_0 = z, k2_0 = z;
        __m256i k0_1 = z, k1_1 = z, k2_1 = z;
        __m256i k0_2 = z, k1_2 = z, k2_2 = z;
        __m256i k0_3 = z, k1_3 = z, k2_3 = z;
        if constexpr (!Row0Xor) {
            k0_0 = bc_u8_mem(&tw0[j].k0); k1_0 = bc_u8_mem(&tw0[j].k1); k2_0 = bc_u8_mem(&tw0[j].k2);
        }
        if constexpr (NR >= 2u) {
            k0_1 = bc_u8_mem(&tw1[j].k0); k1_1 = bc_u8_mem(&tw1[j].k1); k2_1 = bc_u8_mem(&tw1[j].k2);
        }
        if constexpr (NR >= 3u) {
            k0_2 = bc_u8_mem(&tw2[j].k0); k1_2 = bc_u8_mem(&tw2[j].k1); k2_2 = bc_u8_mem(&tw2[j].k2);
        }
        if constexpr (NR >= 4u && Row0Xor) {
            k0_3 = bc_u8_mem(&tw3[j].k0); k1_3 = bc_u8_mem(&tw3[j].k1); k2_3 = bc_u8_mem(&tw3[j].k2);
        }
        const TowerTwiddle* tw3p = (NR >= 4u && !Row0Xor) ? &tw3[j] : nullptr;
        for (size_t pos = base; pos + 64u <= tile_end; pos += 64u) {
            const auto* sp = reinterpret_cast<const __m256i*>(s + pos);
            const __m256i lo = _mm256_loadu_si256(sp);
            const __m256i hi = _mm256_loadu_si256(sp + 1);
            const __m256i sum = _mm256_xor_si256(lo, hi);
            {
                auto* d0 = reinterpret_cast<__m256i*>(dst0 + pos);
                if constexpr (Row0Xor) {
                    _mm256_storeu_si256(d0, _mm256_xor_si256(_mm256_loadu_si256(d0), lo));
                    _mm256_storeu_si256(d0 + 1, _mm256_xor_si256(_mm256_loadu_si256(d0 + 1), hi));
                } else {
                    const __m256i m0 = gf256_mul_m256(lo, k0_0);
                    _mm256_storeu_si256(d0, _mm256_xor_si256(_mm256_loadu_si256(d0), _mm256_xor_si256(m0, gf256_mul_m256(hi, k1_0))));
                    _mm256_storeu_si256(d0 + 1, _mm256_xor_si256(_mm256_loadu_si256(d0 + 1), _mm256_xor_si256(m0, gf256_mul_m256(sum, k2_0))));
                }
            }
            if constexpr (NR >= 2u) {
                auto* d1 = reinterpret_cast<__m256i*>(dst1 + pos);
                const __m256i m0 = gf256_mul_m256(lo, k0_1);
                _mm256_storeu_si256(d1, _mm256_xor_si256(_mm256_loadu_si256(d1), _mm256_xor_si256(m0, gf256_mul_m256(hi, k1_1))));
                _mm256_storeu_si256(d1 + 1, _mm256_xor_si256(_mm256_loadu_si256(d1 + 1), _mm256_xor_si256(m0, gf256_mul_m256(sum, k2_1))));
            }
            if constexpr (NR >= 3u) {
                auto* d2 = reinterpret_cast<__m256i*>(dst2 + pos);
                const __m256i m0 = gf256_mul_m256(lo, k0_2);
                _mm256_storeu_si256(d2, _mm256_xor_si256(_mm256_loadu_si256(d2), _mm256_xor_si256(m0, gf256_mul_m256(hi, k1_2))));
                _mm256_storeu_si256(d2 + 1, _mm256_xor_si256(_mm256_loadu_si256(d2 + 1), _mm256_xor_si256(m0, gf256_mul_m256(sum, k2_2))));
            }
            if constexpr (NR >= 4u) {
                auto* d3 = reinterpret_cast<__m256i*>(dst3 + pos);
                if constexpr (Row0Xor) {
                    const __m256i m0 = gf256_mul_m256(lo, k0_3);
                    _mm256_storeu_si256(d3, _mm256_xor_si256(_mm256_loadu_si256(d3), _mm256_xor_si256(m0, gf256_mul_m256(hi, k1_3))));
                    _mm256_storeu_si256(d3 + 1, _mm256_xor_si256(_mm256_loadu_si256(d3 + 1), _mm256_xor_si256(m0, gf256_mul_m256(sum, k2_3))));
                } else {
                    const TowerTwiddle* tp = pin_ptr(tw3p);
                    const __m256i m0 = gf256_mul_m256(lo, bc_u8_mem(&tp->k0));
                    _mm256_storeu_si256(d3, _mm256_xor_si256(_mm256_loadu_si256(d3), _mm256_xor_si256(m0, gf256_mul_m256(hi, bc_u8_mem(&tp->k1)))));
                    _mm256_storeu_si256(d3 + 1, _mm256_xor_si256(_mm256_loadu_si256(d3 + 1), _mm256_xor_si256(m0, gf256_mul_m256(sum, bc_u8_mem(&tp->k2)))));
                }
            }
        }
    }
}

template <typename T>
static CHEETAH_FORCE_INLINE const T* pin_ptr_dep(const T* p, __m256i dep) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    asm volatile("" : "+r"(p) : "x"(dep));
#else
    (void)dep;
#endif
    return p;
}

static CHEETAH_FORCE_INLINE void fence_ymm2_gfni(__m256i& a, __m256i& b) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    asm volatile("" : "+x"(a), "+x"(b));
#else
    (void)a; (void)b;
#endif
}

// 4-way unrolled VEX-YMM pos64 streaming for full128 > 8192 && !nt_store:
//   - 4 shard streams (4/8 L1d ways, <=256 KiB L2), 0 shuffles, 0 EVEX, 0 YMM spills on GCC & Clang!
template <uint32_t NR, bool Row0Xor>
CHEETAH_NOINLINE void gfni_gf16sub_u4_pos64(
    uint8_t* __restrict dst0, uint8_t* __restrict dst1,
    uint8_t* __restrict dst2, uint8_t* __restrict dst3,
    const uint8_t* const* __restrict srcs,
    const TowerTwiddle* __restrict tw0, const TowerTwiddle* __restrict tw1,
    const TowerTwiddle* __restrict tw2, const TowerTwiddle* __restrict tw3,
    uint32_t count_4, size_t full128, bool first_batch) noexcept {
    const __m256i z = _mm256_setzero_si256();
    for (uint32_t jb = 0u; jb < count_4; jb += 4u) {
        const bool fb = first_batch && (jb == 0u);
        const uint8_t* s0 = srcs[jb];
        const uint8_t* s1 = srcs[jb + 1u];
        const uint8_t* s2 = srcs[jb + 2u];
        const uint8_t* s3 = srcs[jb + 3u];
        const TowerTwiddle* bt0 = (!Row0Xor) ? (tw0 + jb) : nullptr;
        const TowerTwiddle* bt1 = (NR >= 2u) ? (tw1 + jb) : nullptr;
        const TowerTwiddle* bt2 = (NR >= 3u) ? (tw2 + jb) : nullptr;
        const TowerTwiddle* bt3 = (NR >= 4u) ? (tw3 + jb) : nullptr;
        for (size_t pos = 0u; pos + 64u <= full128; pos += 64u) {
            __m256i l0 = fb ? z : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst0 + pos));
            __m256i h0 = fb ? z : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst0 + pos + 32u));
            __m256i l1 = (NR >= 2u && !fb) ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst1 + pos)) : z;
            __m256i h1 = (NR >= 2u && !fb) ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst1 + pos + 32u)) : z;
            __m256i l2 = (NR >= 3u && !fb) ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst2 + pos)) : z;
            __m256i h2 = (NR >= 3u && !fb) ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst2 + pos + 32u)) : z;
            __m256i l3 = (NR >= 4u && !fb) ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst3 + pos)) : z;
            __m256i h3 = (NR >= 4u && !fb) ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst3 + pos + 32u)) : z;
            auto step = [&](const uint8_t* s, uint32_t o) noexcept {
                const auto* sp = reinterpret_cast<const __m256i*>(s + pos);
                const __m256i lo = _mm256_loadu_si256(sp);
                const __m256i hi = _mm256_loadu_si256(sp + 1);
                const __m256i sum = _mm256_xor_si256(lo, hi);
                auto row_mac = [&](__m256i& rl, __m256i& rh, const TowerTwiddle* tp) noexcept {
                    tp = pin_ptr_dep(tp, lo);
                    const __m256i m = gf256_mul_m256(lo, bc_u8_mem(&tp->k0));
                    rl = _mm256_xor_si256(rl, _mm256_xor_si256(m, gf256_mul_m256(hi, bc_u8_mem(&tp->k1))));
                    rh = _mm256_xor_si256(rh, _mm256_xor_si256(m, gf256_mul_m256(sum, bc_u8_mem(&tp->k2))));
                    fence_ymm2_gfni(rl, rh);
                };
                if constexpr (Row0Xor) {
                    l0 = _mm256_xor_si256(l0, lo);
                    h0 = _mm256_xor_si256(h0, hi);
                    fence_ymm2_gfni(l0, h0);
                } else {
                    row_mac(l0, h0, bt0 + o);
                }
                if constexpr (NR >= 2u) row_mac(l1, h1, bt1 + o);
                if constexpr (NR >= 3u) row_mac(l2, h2, bt2 + o);
                if constexpr (NR >= 4u) row_mac(l3, h3, bt3 + o);
            };
            step(s0, 0u);
            step(s1, 1u);
            step(s2, 2u);
            step(s3, 3u);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst0 + pos), l0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst0 + pos + 32u), h0);
            if constexpr (NR >= 2u) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst1 + pos), l1);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst1 + pos + 32u), h1);
            }
            if constexpr (NR >= 3u) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst2 + pos), l2);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst2 + pos + 32u), h2);
            }
            if constexpr (NR >= 4u) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst3 + pos), l3);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst3 + pos + 32u), h3);
            }
        }
    }
}

template <uint32_t NR>
CHEETAH_NOINLINE void gfni_bary32_accum_nr_gf16sub_main(
    uint8_t* __restrict dst0, uint8_t* __restrict dst1,
    uint8_t* __restrict dst2, uint8_t* __restrict dst3,
    const uint8_t* const* __restrict srcs,
    const TowerTwiddle* __restrict tw0, const TowerTwiddle* __restrict tw1,
    const TowerTwiddle* __restrict tw2, const TowerTwiddle* __restrict tw3,
    uint32_t count, size_t full128,
    bool first_batch, bool nt_store) noexcept {
    static_assert(NR >= 1u && NR <= 4u);
    if (full128 > 8192u && !nt_store) {
        bool row0_xor = false;
        if constexpr (NR >= 2u) {
            row0_xor = true;
            for (uint32_t j = 0u; j < count; ++j) {
                if (tw0[j].k0 != 1u || tw0[j].k1 != 0u || tw0[j].k2 != 1u) {
                    row0_xor = false;
                    break;
                }
            }
        }
        const uint32_t count_4 = count & ~uint32_t(3u);
        if (count_4 > 0u) {
            if (row0_xor) {
                gfni_gf16sub_u4_pos64<NR, true>(
                    dst0, dst1, dst2, dst3, srcs, tw0, tw1, tw2, tw3, count_4, full128, first_batch);
            } else {
                gfni_gf16sub_u4_pos64<NR, false>(
                    dst0, dst1, dst2, dst3, srcs, tw0, tw1, tw2, tw3, count_4, full128, first_batch);
            }
        }
        if (count_4 < count) {
            const bool fb = first_batch && (count_4 == 0u);
            if (fb) {
                std::memset(dst0, 0, full128);
                if constexpr (NR >= 2u) std::memset(dst1, 0, full128);
                if constexpr (NR >= 3u) std::memset(dst2, 0, full128);
                if constexpr (NR >= 4u) std::memset(dst3, 0, full128);
            }
            if (row0_xor) {
                gfni_gf16sub_jouter_block<NR, true>(
                    dst0, dst1, dst2, dst3, srcs, tw0, tw1, tw2, tw3, count_4, count, 0u, full128);
            } else {
                gfni_gf16sub_jouter_block<NR, false>(
                    dst0, dst1, dst2, dst3, srcs, tw0, tw1, tw2, tw3, count_4, count, 0u, full128);
            }
        }
        return;
    }
    // 2-level JB=4 x L1-tiled VEX-YMM j-outer streaming for full128 in [1024..8192] && !nt_store:
    if (full128 >= 1024u && !nt_store) {
        constexpr uint32_t kJBlock = 4u;
        constexpr size_t kL1Tile = (NR == 1u) ? size_t{16384u} : ((NR == 2u) ? size_t{8192u} : size_t{4096u});
        for (uint32_t jb = 0u; jb < count; jb += kJBlock) {
            const uint32_t j_end = (jb + kJBlock < count) ? (jb + kJBlock) : count;
            const bool fb = first_batch && (jb == 0u);
            bool row0_xor = false;
            if constexpr (NR >= 2u) {
                row0_xor = true;
                for (uint32_t j = jb; j < j_end; ++j) {
                    if (tw0[j].k0 != 1u || tw0[j].k1 != 0u || tw0[j].k2 != 1u) {
                        row0_xor = false;
                        break;
                    }
                }
            }
            for (size_t base = 0u; base < full128; base += kL1Tile) {
                const size_t tile_end = (base + kL1Tile < full128) ? (base + kL1Tile) : full128;
                if (fb) {
                    std::memset(dst0 + base, 0, tile_end - base);
                    if constexpr (NR >= 2u) std::memset(dst1 + base, 0, tile_end - base);
                    if constexpr (NR >= 3u) std::memset(dst2 + base, 0, tile_end - base);
                    if constexpr (NR >= 4u) std::memset(dst3 + base, 0, tile_end - base);
                }
                if (row0_xor) {
                    gfni_gf16sub_jouter_block<NR, true>(
                        dst0, dst1, dst2, dst3, srcs, tw0, tw1, tw2, tw3, jb, j_end, base, tile_end);
                } else {
                    gfni_gf16sub_jouter_block<NR, false>(
                        dst0, dst1, dst2, dst3, srcs, tw0, tw1, tw2, tw3, jb, j_end, base, tile_end);
                }
            }
        }
        return;
    }
    constexpr uint32_t kJBlock = 16u;
    for (uint32_t jb = 0u; jb < count; jb += kJBlock) {
        const uint32_t j_end = (jb + kJBlock < count) ? (jb + kJBlock) : count;
        const bool fb = first_batch && (jb == 0u);
        const bool nt = nt_store && (j_end == count);
    for (size_t pos = 0u; pos + 64u <= full128; pos += 64u) {
        const __m256i z = _mm256_setzero_si256();
        __m256i al0 = z, ah0 = z, al1 = z, ah1 = z, al2 = z, ah2 = z, al3 = z, ah3 = z;
        if (!fb) {
            const auto* d0 = reinterpret_cast<const __m256i*>(dst0 + pos);
            al0 = _mm256_loadu_si256(d0); ah0 = _mm256_loadu_si256(d0 + 1);
            if constexpr (NR >= 2u) {
                const auto* d1 = reinterpret_cast<const __m256i*>(dst1 + pos);
                al1 = _mm256_loadu_si256(d1); ah1 = _mm256_loadu_si256(d1 + 1);
            }
            if constexpr (NR >= 3u) {
                const auto* d2 = reinterpret_cast<const __m256i*>(dst2 + pos);
                al2 = _mm256_loadu_si256(d2); ah2 = _mm256_loadu_si256(d2 + 1);
            }
            if constexpr (NR >= 4u) {
                const auto* d3 = reinterpret_cast<const __m256i*>(dst3 + pos);
                al3 = _mm256_loadu_si256(d3); ah3 = _mm256_loadu_si256(d3 + 1);
            }
        }
        for (uint32_t j = jb; j < j_end; ++j) {
            const auto* sp = reinterpret_cast<const __m256i*>(srcs[j] + pos);
            const __m256i lo = _mm256_loadu_si256(sp);
            const __m256i hi = _mm256_loadu_si256(sp + 1);
            const __m256i sum = _mm256_xor_si256(lo, hi);
            gf16sub256_step(al0, ah0, lo, hi, sum, &tw0[j]);
            if constexpr (NR >= 2u) gf16sub256_step(al1, ah1, lo, hi, sum, &tw1[j]);
            if constexpr (NR >= 3u) gf16sub256_step(al2, ah2, lo, hi, sum, &tw2[j]);
            if constexpr (NR >= 4u) gf16sub256_step(al3, ah3, lo, hi, sum, &tw3[j]);
        }
        store_64_opt_gfni(dst0 + pos, al0, ah0, nt);
        if constexpr (NR >= 2u) store_64_opt_gfni(dst1 + pos, al1, ah1, nt);
        if constexpr (NR >= 3u) store_64_opt_gfni(dst2 + pos, al2, ah2, nt);
        if constexpr (NR >= 4u) store_64_opt_gfni(dst3 + pos, al3, ah3, nt);
    }
    }
}

template <uint32_t NR>
CHEETAH_NOINLINE void gfni_bary32_accum_nr_gf16sub_tail64(
    uint8_t* __restrict dst0, uint8_t* __restrict dst1,
    uint8_t* __restrict dst2, uint8_t* __restrict dst3,
    const uint8_t* const* __restrict srcs,
    const TowerTwiddle* __restrict tw0, const TowerTwiddle* __restrict tw1,
    const TowerTwiddle* __restrict tw2, const TowerTwiddle* __restrict tw3,
    uint32_t count, size_t tail_off, bool first_batch) noexcept {
    static_assert(NR >= 1u && NR <= 4u);
    const __m256i z = _mm256_setzero_si256();
    __m256i al0 = z, ah0 = z, al1 = z, ah1 = z, al2 = z, ah2 = z, al3 = z, ah3 = z;
    auto load_tail = [&](const uint8_t* dst, __m256i& al, __m256i& ah) noexcept {
        const auto* dp = reinterpret_cast<const __m256i*>(dst + tail_off);
        const __m256i p0 = _mm256_loadu_si256(dp);      // [16B b0 | 16B b1]
        const __m256i p1 = _mm256_loadu_si256(dp + 1);  // [16B b2 | 16B b3]
        al = _mm256_permute2x128_si256(p0, p1, 0x20);   // [16B b0 | 16B b2]
        ah = _mm256_permute2x128_si256(p0, p1, 0x31);   // [16B b1 | 16B b3]
    };
    auto store_tail = [&](uint8_t* dst, __m256i al, __m256i ah) noexcept {
        auto* dp = reinterpret_cast<__m256i*>(dst + tail_off);
        _mm256_storeu_si256(dp, _mm256_permute2x128_si256(al, ah, 0x20));      // [16B c0 | 16B c1]
        _mm256_storeu_si256(dp + 1, _mm256_permute2x128_si256(al, ah, 0x31));  // [16B c2 | 16B c3]
    };
    if (!first_batch) {
        load_tail(dst0, al0, ah0);
        if constexpr (NR >= 2u) load_tail(dst1, al1, ah1);
        if constexpr (NR >= 3u) load_tail(dst2, al2, ah2);
        if constexpr (NR >= 4u) load_tail(dst3, al3, ah3);
    }
    for (uint32_t j = 0u; j < count; ++j) {
        const auto* sp = reinterpret_cast<const __m256i*>(srcs[j] + tail_off);
        const __m256i p0 = _mm256_loadu_si256(sp);      // [16B b0 | 16B b1]
        const __m256i p1 = _mm256_loadu_si256(sp + 1);  // [16B b2 | 16B b3]
        const __m256i lo = _mm256_permute2x128_si256(p0, p1, 0x20);  // [16B b0 | 16B b2]
        const __m256i hi = _mm256_permute2x128_si256(p0, p1, 0x31);  // [16B b1 | 16B b3]
        const __m256i sum = _mm256_xor_si256(lo, hi);
        gf16sub256_step(al0, ah0, lo, hi, sum, &tw0[j]);
        if constexpr (NR >= 2u) gf16sub256_step(al1, ah1, lo, hi, sum, &tw1[j]);
        if constexpr (NR >= 3u) gf16sub256_step(al2, ah2, lo, hi, sum, &tw2[j]);
        if constexpr (NR >= 4u) gf16sub256_step(al3, ah3, lo, hi, sum, &tw3[j]);
    }
    store_tail(dst0, al0, ah0);
    if constexpr (NR >= 2u) store_tail(dst1, al1, ah1);
    if constexpr (NR >= 3u) store_tail(dst2, al2, ah2);
    if constexpr (NR >= 4u) store_tail(dst3, al3, ah3);
}

void gfni_bary32_accum_1_gf16sub(uint8_t* __restrict dst0,
                                 const uint8_t* const* __restrict srcs,
                                 const TowerTwiddle* __restrict tw0,
                                 uint32_t count, size_t len,
                                 bool first_batch, bool nt_store) noexcept {
    if (count == 0u) {
        if (first_batch && len > 0u) std::memset(dst0, 0, len);
        return;
    }
    const size_t full128 = len & ~size_t(127u);
    if (full128 > 0u) {
        gfni_bary32_accum_nr_gf16sub_main<1u>(
            dst0, nullptr, nullptr, nullptr, srcs, tw0, nullptr, nullptr, nullptr,
            count, full128, first_batch, nt_store);
    }
    if ((len & size_t(64u)) != 0u) {
        gfni_bary32_accum_nr_gf16sub_tail64<1u>(
            dst0, nullptr, nullptr, nullptr, srcs, tw0, nullptr, nullptr, nullptr,
            count, full128, first_batch);
    }
}

void gfni_bary32_accum_2_gf16sub(uint8_t* __restrict dst0,
                                 uint8_t* __restrict dst1,
                                 const uint8_t* const* __restrict srcs,
                                 const TowerTwiddle* __restrict tw0,
                                 const TowerTwiddle* __restrict tw1,
                                 uint32_t count, size_t len,
                                 bool first_batch, bool nt_store) noexcept {
    if (count == 0u) {
        if (first_batch && len > 0u) {
            std::memset(dst0, 0, len);
            std::memset(dst1, 0, len);
        }
        return;
    }
    const size_t full128 = len & ~size_t(127u);
    if (full128 > 0u) {
        gfni_bary32_accum_nr_gf16sub_main<2u>(
            dst0, dst1, nullptr, nullptr, srcs, tw0, tw1, nullptr, nullptr,
            count, full128, first_batch, nt_store);
    }
    if ((len & size_t(64u)) != 0u) {
        gfni_bary32_accum_nr_gf16sub_tail64<2u>(
            dst0, dst1, nullptr, nullptr, srcs, tw0, tw1, nullptr, nullptr,
            count, full128, first_batch);
    }
}

void gfni_bary32_accum_3_gf16sub(uint8_t* const* __restrict dsts,
                                 const uint8_t* const* __restrict srcs,
                                 const TowerTwiddle* __restrict tw0,
                                 const TowerTwiddle* __restrict tw1,
                                 const TowerTwiddle* __restrict tw2,
                                 uint32_t count, size_t len,
                                 bool first_batch, bool nt_store) noexcept {
    if (count == 0u) {
        if (first_batch && len > 0u) {
            for (uint32_t r = 0u; r < 3u; ++r) std::memset(dsts[r], 0, len);
        }
        return;
    }
    const size_t full128 = len & ~size_t(127u);
    if (full128 > 0u) {
        gfni_bary32_accum_nr_gf16sub_main<3u>(
            dsts[0], dsts[1], dsts[2], nullptr, srcs, tw0, tw1, tw2, nullptr,
            count, full128, first_batch, nt_store);
    }
    if ((len & size_t(64u)) != 0u) {
        gfni_bary32_accum_nr_gf16sub_tail64<3u>(
            dsts[0], dsts[1], dsts[2], nullptr, srcs, tw0, tw1, tw2, nullptr,
            count, full128, first_batch);
    }
}

void gfni_bary32_accum_4_gf16sub(uint8_t* const* __restrict dsts,
                                 const uint8_t* const* __restrict srcs,
                                 const TowerTwiddle* __restrict tw0,
                                 const TowerTwiddle* __restrict tw1,
                                 const TowerTwiddle* __restrict tw2,
                                 const TowerTwiddle* __restrict tw3,
                                 uint32_t count, size_t len,
                                 bool first_batch, bool nt_store) noexcept {
    if (count == 0u) {
        if (first_batch && len > 0u) {
            for (uint32_t r = 0u; r < 4u; ++r) std::memset(dsts[r], 0, len);
        }
        return;
    }
    const size_t full128 = len & ~size_t(127u);
    if (full128 > 0u) {
        gfni_bary32_accum_nr_gf16sub_main<4u>(
            dsts[0], dsts[1], dsts[2], dsts[3], srcs, tw0, tw1, tw2, tw3,
            count, full128, first_batch, nt_store);
    }
    if ((len & size_t(64u)) != 0u) {
        gfni_bary32_accum_nr_gf16sub_tail64<4u>(
            dsts[0], dsts[1], dsts[2], dsts[3], srcs, tw0, tw1, tw2, tw3,
            count, full128, first_batch);
    }
}

// ============================================================================
// Step 6B: Fused L1d GF(2^32) LinTw32 Leaf + St0 Ingress/Egress + Batched Rows
//   ZERO per-row indirect calls, ZERO make_tower32_twiddle, ZERO YMM spills!
// ============================================================================

template <bool Forward>
CHEETAH_NOINLINE void tower32_leaf_lin_loop(uint8_t* slab,
                                            uint32_t size,
                                            size_t stride,
                                            uint32_t st_lo,
                                            uint32_t st_hi,
                                            const LinTw32* base_tw,
                                            const LinTw32 (*tw_diff_lin)[26]) noexcept {
    if constexpr (Forward) {
        for (int s = static_cast<int>(st_hi); s >= static_cast<int>(st_lo); --s) {
            const uint32_t st = static_cast<uint32_t>(s);
            const uint32_t half = uint32_t{1} << st;
            const uint32_t step = half << 1u;
            const uint32_t num_g = size >> (st + 1u);
            LinTw32 tw = base_tw[st];
            const LinTw32* diff_st = tw_diff_lin[st];
            for (uint32_t g = 0u; g < num_g; ++g) {
                if (g > 0u) {
                    xor_lin_tw32(tw, diff_st[ctz32(g)]);
                }
                uint8_t* gx = slab + static_cast<size_t>(g * step) * stride;
                uint8_t* gy = gx + static_cast<size_t>(half) * stride;
                for (uint32_t i = 0u; i < half; ++i) {
                    uint8_t* rx = gx + static_cast<size_t>(i) * stride;
                    uint8_t* ry = gy + static_cast<size_t>(i) * stride;
                    for (size_t pos = 0u; pos + 128u <= stride; pos += 128u) {
                        auto* xp = reinterpret_cast<__m256i*>(rx + pos);
                        auto* yp = reinterpret_cast<__m256i*>(ry + pos);
                        __m256i c0, c1, c2, c3;
                        mul32_lin_scalar_gfni(_mm256_loadu_si256(yp), _mm256_loadu_si256(yp + 1),
                                              _mm256_loadu_si256(yp + 2), _mm256_loadu_si256(yp + 3),
                                              &tw, c0, c1, c2, c3);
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
            }
        }
    } else {
        for (uint32_t st = st_lo; st <= st_hi; ++st) {
            const uint32_t half = uint32_t{1} << st;
            const uint32_t step = half << 1u;
            const uint32_t num_g = size >> (st + 1u);
            LinTw32 tw = base_tw[st];
            const LinTw32* diff_st = tw_diff_lin[st];
            for (uint32_t g = 0u; g < num_g; ++g) {
                if (g > 0u) {
                    xor_lin_tw32(tw, diff_st[ctz32(g)]);
                }
                uint8_t* gx = slab + static_cast<size_t>(g * step) * stride;
                uint8_t* gy = gx + static_cast<size_t>(half) * stride;
                for (uint32_t i = 0u; i < half; ++i) {
                    uint8_t* rx = gx + static_cast<size_t>(i) * stride;
                    uint8_t* ry = gy + static_cast<size_t>(i) * stride;
                    for (size_t pos = 0u; pos + 128u <= stride; pos += 128u) {
                        auto* xp = reinterpret_cast<__m256i*>(rx + pos);
                        auto* yp = reinterpret_cast<__m256i*>(ry + pos);
                        const __m256i ny0 = _mm256_xor_si256(_mm256_loadu_si256(xp), _mm256_loadu_si256(yp));
                        const __m256i ny1 = _mm256_xor_si256(_mm256_loadu_si256(xp + 1), _mm256_loadu_si256(yp + 1));
                        const __m256i ny2 = _mm256_xor_si256(_mm256_loadu_si256(xp + 2), _mm256_loadu_si256(yp + 2));
                        const __m256i ny3 = _mm256_xor_si256(_mm256_loadu_si256(xp + 3), _mm256_loadu_si256(yp + 3));
                        _mm256_storeu_si256(yp, ny0);
                        _mm256_storeu_si256(yp + 1, ny1);
                        _mm256_storeu_si256(yp + 2, ny2);
                        _mm256_storeu_si256(yp + 3, ny3);
                        __m256i c0, c1, c2, c3;
                        mul32_lin_scalar_gfni(ny0, ny1, ny2, ny3, &tw, c0, c1, c2, c3);
                        _mm256_storeu_si256(xp, _mm256_xor_si256(_mm256_loadu_si256(xp), c0));
                        _mm256_storeu_si256(xp + 1, _mm256_xor_si256(_mm256_loadu_si256(xp + 1), c1));
                        _mm256_storeu_si256(xp + 2, _mm256_xor_si256(_mm256_loadu_si256(xp + 2), c2));
                        _mm256_storeu_si256(xp + 3, _mm256_xor_si256(_mm256_loadu_si256(xp + 3), c3));
                    }
                }
            }
        }
    }
}

void gfni_tower32_leaf_lin(uint8_t* slab,
                           uint32_t size,
                           size_t stride,
                           uint32_t st_lo,
                           uint32_t st_hi,
                           const LinTw32* base_tw,
                           const LinTw32 (*tw_diff_lin)[26],
                           bool forward) noexcept {
    if (forward) {
        tower32_leaf_lin_loop<true>(slab, size, stride, st_lo, st_hi, base_tw, tw_diff_lin);
    } else {
        tower32_leaf_lin_loop<false>(slab, size, stride, st_lo, st_hi, base_tw, tw_diff_lin);
    }
}

CHEETAH_NOINLINE void gfni_tower32_st0_inv_from_ptrs(uint8_t* slab,
                                                     uint32_t size,
                                                     size_t stride,
                                                     const uint8_t* const* src_shards,
                                                     size_t src_off,
                                                     const LinTw32& base_tw0,
                                                     const LinTw32* tw_diff_lin0) noexcept {
    LinTw32 tw = base_tw0;
    const uint32_t num_g = size >> 1u;
    for (uint32_t g = 0u; g < num_g; ++g) {
        if (g > 0u) xor_lin_tw32(tw, tw_diff_lin0[ctz32(g)]);
        const uint8_t* sx = src_shards[2u * g] + src_off;
        const uint8_t* sy = src_shards[2u * g + 1u] + src_off;
        uint8_t* dx = slab + static_cast<size_t>(2u * g) * stride;
        uint8_t* dy = dx + stride;
        if ((tw.k[3] | tw.k[4] | tw.k[5]) == 0u) {
            if ((tw.k[0] | tw.k[1] | tw.k[2]) == 0u) {
                for (size_t pos = 0u; pos + 64u <= stride; pos += 64u) {
                    const auto* sxp = reinterpret_cast<const __m256i*>(sx + pos);
                    const auto* syp = reinterpret_cast<const __m256i*>(sy + pos);
                    auto* dxp = reinterpret_cast<__m256i*>(dx + pos);
                    auto* dyp = reinterpret_cast<__m256i*>(dy + pos);
                    const __m256i x0 = _mm256_loadu_si256(sxp), x1 = _mm256_loadu_si256(sxp + 1);
                    _mm256_storeu_si256(dxp, x0);
                    _mm256_storeu_si256(dxp + 1, x1);
                    _mm256_storeu_si256(dyp, _mm256_xor_si256(x0, _mm256_loadu_si256(syp)));
                    _mm256_storeu_si256(dyp + 1, _mm256_xor_si256(x1, _mm256_loadu_si256(syp + 1)));
                }
                continue;
            }
            if (tw.k[1] == 0u && tw.k[0] == tw.k[2]) {
                const __m256i vw = bc_u8_mem(&tw.k[0]);
                for (size_t pos = 0u; pos + 64u <= stride; pos += 64u) {
                    const auto* sxp = reinterpret_cast<const __m256i*>(sx + pos);
                    const auto* syp = reinterpret_cast<const __m256i*>(sy + pos);
                    auto* dxp = reinterpret_cast<__m256i*>(dx + pos);
                    auto* dyp = reinterpret_cast<__m256i*>(dy + pos);
                    const __m256i x0 = _mm256_loadu_si256(sxp), x1 = _mm256_loadu_si256(sxp + 1);
                    const __m256i ny0 = _mm256_xor_si256(x0, _mm256_loadu_si256(syp));
                    const __m256i ny1 = _mm256_xor_si256(x1, _mm256_loadu_si256(syp + 1));
                    _mm256_storeu_si256(dyp, ny0);
                    _mm256_storeu_si256(dyp + 1, ny1);
                    _mm256_storeu_si256(dxp, _mm256_xor_si256(x0, gf256_mul_m256(ny0, vw)));
                    _mm256_storeu_si256(dxp + 1, _mm256_xor_si256(x1, gf256_mul_m256(ny1, vw)));
                }
                continue;
            }
            const __m256i vk0 = bc_u8_mem(&tw.k[0]);
            const __m256i vk1 = bc_u8_mem(&tw.k[1]);
            const __m256i vk2 = bc_u8_mem(&tw.k[2]);
            for (size_t pos = 0u; pos + 64u <= stride; pos += 64u) {
                const auto* sxp = reinterpret_cast<const __m256i*>(sx + pos);
                const auto* syp = reinterpret_cast<const __m256i*>(sy + pos);
                auto* dxp = reinterpret_cast<__m256i*>(dx + pos);
                auto* dyp = reinterpret_cast<__m256i*>(dy + pos);
                const __m256i x0 = _mm256_loadu_si256(sxp), x1 = _mm256_loadu_si256(sxp + 1);
                const __m256i ny0 = _mm256_xor_si256(x0, _mm256_loadu_si256(syp));
                const __m256i ny1 = _mm256_xor_si256(x1, _mm256_loadu_si256(syp + 1));
                _mm256_storeu_si256(dyp, ny0);
                _mm256_storeu_si256(dyp + 1, ny1);
                const __m256i m0 = gf256_mul_m256(ny0, vk0);
                const __m256i c0 = _mm256_xor_si256(m0, gf256_mul_m256(ny1, vk1));
                const __m256i c1 = _mm256_xor_si256(m0, gf256_mul_m256(_mm256_xor_si256(ny0, ny1), vk2));
                _mm256_storeu_si256(dxp, _mm256_xor_si256(x0, c0));
                _mm256_storeu_si256(dxp + 1, _mm256_xor_si256(x1, c1));
            }
            continue;
        }
        for (size_t pos = 0u; pos + 128u <= stride; pos += 128u) {
            const auto* sxp = reinterpret_cast<const __m256i*>(sx + pos);
            const auto* syp = reinterpret_cast<const __m256i*>(sy + pos);
            auto* dxp = reinterpret_cast<__m256i*>(dx + pos);
            auto* dyp = reinterpret_cast<__m256i*>(dy + pos);
            const __m256i ny0 = _mm256_xor_si256(_mm256_loadu_si256(sxp), _mm256_loadu_si256(syp));
            const __m256i ny1 = _mm256_xor_si256(_mm256_loadu_si256(sxp + 1), _mm256_loadu_si256(syp + 1));
            const __m256i ny2 = _mm256_xor_si256(_mm256_loadu_si256(sxp + 2), _mm256_loadu_si256(syp + 2));
            const __m256i ny3 = _mm256_xor_si256(_mm256_loadu_si256(sxp + 3), _mm256_loadu_si256(syp + 3));
            _mm256_storeu_si256(dyp, ny0);
            _mm256_storeu_si256(dyp + 1, ny1);
            _mm256_storeu_si256(dyp + 2, ny2);
            _mm256_storeu_si256(dyp + 3, ny3);
            __m256i c0, c1, c2, c3;
            mul32_lin_scalar_gfni(ny0, ny1, ny2, ny3, &tw, c0, c1, c2, c3);
            _mm256_storeu_si256(dxp, _mm256_xor_si256(_mm256_loadu_si256(sxp), c0));
            _mm256_storeu_si256(dxp + 1, _mm256_xor_si256(_mm256_loadu_si256(sxp + 1), c1));
            _mm256_storeu_si256(dxp + 2, _mm256_xor_si256(_mm256_loadu_si256(sxp + 2), c2));
            _mm256_storeu_si256(dxp + 3, _mm256_xor_si256(_mm256_loadu_si256(sxp + 3), c3));
        }
    }
}

CHEETAH_NOINLINE void gfni_tower32_st0_fwd_to_ptrs(const uint8_t* slab,
                                                   uint32_t size,
                                                   size_t stride,
                                                   uint8_t* const* dst_shards,
                                                   size_t dst_off,
                                                   uint32_t out_lim,
                                                   const LinTw32& base_tw0,
                                                   const LinTw32* tw_diff_lin0,
                                                   bool nt_store) noexcept {
    LinTw32 tw = base_tw0;
    const uint32_t num_g = size >> 1u;
    for (uint32_t g = 0u; g < num_g; ++g) {
        if (g > 0u) xor_lin_tw32(tw, tw_diff_lin0[ctz32(g)]);
        const uint32_t r0 = 2u * g;
        if (r0 >= out_lim) break;
        const bool write_r1 = (r0 + 1u < out_lim);
        const uint8_t* sx = slab + static_cast<size_t>(r0) * stride;
        const uint8_t* sy = sx + stride;
        uint8_t* dx = dst_shards[r0] + dst_off;
        uint8_t* dy = write_r1 ? (dst_shards[r0 + 1u] + dst_off) : nullptr;
        for (size_t pos = 0u; pos + 128u <= stride; pos += 128u) {
            const auto* sxp = reinterpret_cast<const __m256i*>(sx + pos);
            const auto* syp = reinterpret_cast<const __m256i*>(sy + pos);
            __m256i c0, c1, c2, c3;
            mul32_lin_scalar_gfni(_mm256_loadu_si256(syp), _mm256_loadu_si256(syp + 1),
                                  _mm256_loadu_si256(syp + 2), _mm256_loadu_si256(syp + 3),
                                  &tw, c0, c1, c2, c3);
            const __m256i nx0 = _mm256_xor_si256(_mm256_loadu_si256(sxp), c0);
            const __m256i nx1 = _mm256_xor_si256(_mm256_loadu_si256(sxp + 1), c1);
            const __m256i nx2 = _mm256_xor_si256(_mm256_loadu_si256(sxp + 2), c2);
            const __m256i nx3 = _mm256_xor_si256(_mm256_loadu_si256(sxp + 3), c3);
            store_128_opt(dx + pos, nx0, nx1, nx2, nx3, nt_store);
            if (write_r1) {
                store_128_opt(dy + pos,
                              _mm256_xor_si256(nx0, _mm256_loadu_si256(syp)),
                              _mm256_xor_si256(nx1, _mm256_loadu_si256(syp + 1)),
                              _mm256_xor_si256(nx2, _mm256_loadu_si256(syp + 2)),
                              _mm256_xor_si256(nx3, _mm256_loadu_si256(syp + 3)), nt_store);
            }
        }
    }
}

template <bool Forward>
CHEETAH_NOINLINE void tower32_r2_rows_lin_loop(uint8_t* x_base,
                                               uint8_t* y_base,
                                               uint32_t nrows,
                                               size_t stride,
                                               const LinTw32& tw) noexcept {
    const LinTw32* twp = &tw;
    for (uint32_t i = 0u; i < nrows; ++i) {
        uint8_t* rx = x_base + static_cast<size_t>(i) * stride;
        uint8_t* ry = y_base + static_cast<size_t>(i) * stride;
        for (size_t pos = 0u; pos + 128u <= stride; pos += 128u) {
            auto* xp = reinterpret_cast<__m256i*>(rx + pos);
            auto* yp = reinterpret_cast<__m256i*>(ry + pos);
            if constexpr (Forward) {
                __m256i c0, c1, c2, c3;
                mul32_lin_scalar_gfni(_mm256_loadu_si256(yp), _mm256_loadu_si256(yp + 1),
                                      _mm256_loadu_si256(yp + 2), _mm256_loadu_si256(yp + 3),
                                      twp, c0, c1, c2, c3);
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
            } else {
                const __m256i ny0 = _mm256_xor_si256(_mm256_loadu_si256(xp), _mm256_loadu_si256(yp));
                const __m256i ny1 = _mm256_xor_si256(_mm256_loadu_si256(xp + 1), _mm256_loadu_si256(yp + 1));
                const __m256i ny2 = _mm256_xor_si256(_mm256_loadu_si256(xp + 2), _mm256_loadu_si256(yp + 2));
                const __m256i ny3 = _mm256_xor_si256(_mm256_loadu_si256(xp + 3), _mm256_loadu_si256(yp + 3));
                _mm256_storeu_si256(yp, ny0);
                _mm256_storeu_si256(yp + 1, ny1);
                _mm256_storeu_si256(yp + 2, ny2);
                _mm256_storeu_si256(yp + 3, ny3);
                __m256i c0, c1, c2, c3;
                mul32_lin_scalar_gfni(ny0, ny1, ny2, ny3, twp, c0, c1, c2, c3);
                _mm256_storeu_si256(xp, _mm256_xor_si256(_mm256_loadu_si256(xp), c0));
                _mm256_storeu_si256(xp + 1, _mm256_xor_si256(_mm256_loadu_si256(xp + 1), c1));
                _mm256_storeu_si256(xp + 2, _mm256_xor_si256(_mm256_loadu_si256(xp + 2), c2));
                _mm256_storeu_si256(xp + 3, _mm256_xor_si256(_mm256_loadu_si256(xp + 3), c3));
            }
        }
    }
}

void gfni_tower32_r2_rows_lin(uint8_t* x_base,
                              uint8_t* y_base,
                              uint32_t nrows,
                              size_t stride,
                              const LinTw32& tw,
                              bool forward) noexcept {
    if (forward) tower32_r2_rows_lin_loop<true>(x_base, y_base, nrows, stride, tw);
    else tower32_r2_rows_lin_loop<false>(x_base, y_base, nrows, stride, tw);
}

template <bool Forward>
CHEETAH_NOINLINE void tower16_r4_rows_loop(uint8_t* p0_base,
                                           uint8_t* p1_base,
                                           uint8_t* p2_base,
                                           uint8_t* p3_base,
                                           uint32_t nrows,
                                           size_t stride,
                                           const TowerTwiddle& tw02,
                                           const TowerTwiddle& tw01,
                                           const TowerTwiddle& tw23) noexcept {
    const TowerTwiddle* t02 = &tw02;
    const TowerTwiddle* t01 = &tw01;
    const TowerTwiddle* t23 = &tw23;
    auto bfly16_fwd = [](PlanarVec32& x, PlanarVec32& y, const TowerTwiddle* tp) noexcept {
        tp = pin_ptr(tp);
        const PlanarVec32 yw = mul16_mem_gfni(y.lo, y.hi, tp);
        x.lo = _mm256_xor_si256(x.lo, yw.lo);
        x.hi = _mm256_xor_si256(x.hi, yw.hi);
        y.lo = _mm256_xor_si256(y.lo, x.lo);
        y.hi = _mm256_xor_si256(y.hi, x.hi);
    };
    auto bfly16_inv = [](PlanarVec32& x, PlanarVec32& y, const TowerTwiddle* tp) noexcept {
        tp = pin_ptr(tp);
        y.lo = _mm256_xor_si256(y.lo, x.lo);
        y.hi = _mm256_xor_si256(y.hi, x.hi);
        const PlanarVec32 yw = mul16_mem_gfni(y.lo, y.hi, tp);
        x.lo = _mm256_xor_si256(x.lo, yw.lo);
        x.hi = _mm256_xor_si256(x.hi, yw.hi);
    };
    for (uint32_t i = 0u; i < nrows; ++i) {
        const size_t roff = static_cast<size_t>(i) * stride;
        for (size_t pos = 0u; pos + 64u <= stride; pos += 64u) {
            auto* q0 = reinterpret_cast<__m256i*>(p0_base + roff + pos);
            auto* q1 = reinterpret_cast<__m256i*>(p1_base + roff + pos);
            auto* q2 = reinterpret_cast<__m256i*>(p2_base + roff + pos);
            auto* q3 = reinterpret_cast<__m256i*>(p3_base + roff + pos);
            PlanarVec32 v0{_mm256_loadu_si256(q0), _mm256_loadu_si256(q0 + 1)};
            PlanarVec32 v1{_mm256_loadu_si256(q1), _mm256_loadu_si256(q1 + 1)};
            PlanarVec32 v2{_mm256_loadu_si256(q2), _mm256_loadu_si256(q2 + 1)};
            PlanarVec32 v3{_mm256_loadu_si256(q3), _mm256_loadu_si256(q3 + 1)};
            if constexpr (Forward) {
                bfly16_fwd(v0, v2, t02);
                bfly16_fwd(v1, v3, t02);
                bfly16_fwd(v0, v1, t01);
                bfly16_fwd(v2, v3, t23);
            } else {
                bfly16_inv(v0, v1, t01);
                bfly16_inv(v2, v3, t23);
                bfly16_inv(v0, v2, t02);
                bfly16_inv(v1, v3, t02);
            }
            _mm256_storeu_si256(q0, v0.lo); _mm256_storeu_si256(q0 + 1, v0.hi);
            _mm256_storeu_si256(q1, v1.lo); _mm256_storeu_si256(q1 + 1, v1.hi);
            _mm256_storeu_si256(q2, v2.lo); _mm256_storeu_si256(q2 + 1, v2.hi);
            _mm256_storeu_si256(q3, v3.lo); _mm256_storeu_si256(q3 + 1, v3.hi);
        }
    }
}

void gfni_tower16_r4_rows(uint8_t* p0_base,
                          uint8_t* p1_base,
                          uint8_t* p2_base,
                          uint8_t* p3_base,
                          uint32_t nrows,
                          size_t stride,
                          const TowerTwiddle& tw02,
                          const TowerTwiddle& tw01,
                          const TowerTwiddle& tw23,
                          bool forward) noexcept {
    if (forward) tower16_r4_rows_loop<true>(p0_base, p1_base, p2_base, p3_base, nrows, stride, tw02, tw01, tw23);
    else tower16_r4_rows_loop<false>(p0_base, p1_base, p2_base, p3_base, nrows, stride, tw02, tw01, tw23);
}

template <bool Forward>
CHEETAH_NOINLINE void sub_r8_rows_loop(uint8_t* base,
                                       size_t row_step,
                                       uint32_t nrows,
                                       size_t stride,
                                       const uint8_t* tw7) noexcept {
    const uint8_t* twp = tw7;
    auto b8_fwd = [](__m256i& x, __m256i& y, __m256i w) noexcept {
        x = _mm256_xor_si256(x, gf256_mul_m256(y, w));
        y = _mm256_xor_si256(y, x);
    };
    auto b8_inv = [](__m256i& x, __m256i& y, __m256i w) noexcept {
        y = _mm256_xor_si256(y, x);
        x = _mm256_xor_si256(x, gf256_mul_m256(y, w));
    };
    for (uint32_t i = 0u; i < nrows; ++i) {
        uint8_t* r0p = base + static_cast<size_t>(i) * stride;
        for (size_t pos = 0u; pos + 32u <= stride; pos += 32u) {
            twp = pin_ptr(twp);
            uint8_t* p = r0p + pos;
            __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
            __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + row_step));
            __m256i r2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 2u * row_step));
            __m256i r3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 3u * row_step));
            __m256i r4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 4u * row_step));
            __m256i r5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 5u * row_step));
            __m256i r6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 6u * row_step));
            __m256i r7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 7u * row_step));
            if constexpr (Forward) {
                const __m256i w0 = bc_u8_mem(twp + 0);
                b8_fwd(r0, r4, w0); b8_fwd(r1, r5, w0); b8_fwd(r2, r6, w0); b8_fwd(r3, r7, w0);
                const __m256i w1 = bc_u8_mem(twp + 1);
                b8_fwd(r0, r2, w1); b8_fwd(r1, r3, w1);
                const __m256i w2 = bc_u8_mem(twp + 2);
                b8_fwd(r4, r6, w2); b8_fwd(r5, r7, w2);
                b8_fwd(r0, r1, bc_u8_mem(twp + 3));
                b8_fwd(r2, r3, bc_u8_mem(twp + 4));
                b8_fwd(r4, r5, bc_u8_mem(twp + 5));
                b8_fwd(r6, r7, bc_u8_mem(twp + 6));
            } else {
                b8_inv(r0, r1, bc_u8_mem(twp + 3));
                b8_inv(r2, r3, bc_u8_mem(twp + 4));
                b8_inv(r4, r5, bc_u8_mem(twp + 5));
                b8_inv(r6, r7, bc_u8_mem(twp + 6));
                const __m256i w1 = bc_u8_mem(twp + 1);
                b8_inv(r0, r2, w1); b8_inv(r1, r3, w1);
                const __m256i w2 = bc_u8_mem(twp + 2);
                b8_inv(r4, r6, w2); b8_inv(r5, r7, w2);
                const __m256i w0 = bc_u8_mem(twp + 0);
                b8_inv(r0, r4, w0); b8_inv(r1, r5, w0); b8_inv(r2, r6, w0); b8_inv(r3, r7, w0);
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), r0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + row_step), r1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 2u * row_step), r2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 3u * row_step), r3);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 4u * row_step), r4);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 5u * row_step), r5);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 6u * row_step), r6);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 7u * row_step), r7);
        }
    }
}

void gfni_sub_r8_rows(uint8_t* base,
                      size_t row_step,
                      uint32_t nrows,
                      size_t stride,
                      const uint8_t* tw7,
                      bool forward) noexcept {
    if (forward) sub_r8_rows_loop<true>(base, row_step, nrows, stride, tw7);
    else sub_r8_rows_loop<false>(base, row_step, nrows, stride, tw7);
}

// ============================================================================
// C-3d Workstream 2: VEX AVX2 + GFNI Hoisted Precomp Toom-2.5 & 3-Plane Sub16
// (ZERO EVEX, ZERO per-call twiddle decode, ZERO YMM spills!)
// ============================================================================

static constexpr uint32_t kAvx2GfniPrecompJB = 12u;

static CHEETAH_FORCE_INLINE __m256i bc_u8_256_imm(uint8_t v) noexcept {
    return gf256_mulmat_256(v);
}

template <uint32_t NR>
static CHEETAH_NOINLINE void avx2_gfni_precomp_accum_plane256(
    __m256i* __restrict dst_p,
    const __m256i* __restrict ev_p,
    const uint8_t (*__restrict wp)[8],
    uint32_t jb, bool zero_init) noexcept {
    const __m256i z = _mm256_setzero_si256();
    __m256i a0 = zero_init ? z : dst_p[0], a1 = z, a2 = z, a3 = z;
    __m256i a4 = z, a5 = z, a6 = z, a7 = z;
    if constexpr (NR >= 2u) { if (!zero_init) a1 = dst_p[1]; }
    if constexpr (NR >= 3u) { if (!zero_init) a2 = dst_p[2]; }
    if constexpr (NR >= 4u) { if (!zero_init) a3 = dst_p[3]; }
    if constexpr (NR >= 5u) { if (!zero_init) a4 = dst_p[4]; }
    if constexpr (NR >= 6u) { if (!zero_init) a5 = dst_p[5]; }
    if constexpr (NR >= 7u) { if (!zero_init) a6 = dst_p[6]; }
    if constexpr (NR >= 8u) { if (!zero_init) a7 = dst_p[7]; }
    for (uint32_t j = 0u; j < jb; ++j) {
        const __m256i s = ev_p[j];
        const uint8_t* w = pin_ptr(wp[j]);
        a0 = _mm256_xor_si256(a0, gf256_mul_m256(s, bc_u8_mem(w + 0)));
        if constexpr (NR >= 2u) a1 = _mm256_xor_si256(a1, gf256_mul_m256(s, bc_u8_mem(w + 1)));
        if constexpr (NR >= 3u) a2 = _mm256_xor_si256(a2, gf256_mul_m256(s, bc_u8_mem(w + 2)));
        if constexpr (NR >= 4u) a3 = _mm256_xor_si256(a3, gf256_mul_m256(s, bc_u8_mem(w + 3)));
        if constexpr (NR >= 5u) a4 = _mm256_xor_si256(a4, gf256_mul_m256(s, bc_u8_mem(w + 4)));
        if constexpr (NR >= 6u) a5 = _mm256_xor_si256(a5, gf256_mul_m256(s, bc_u8_mem(w + 5)));
        if constexpr (NR >= 7u) a6 = _mm256_xor_si256(a6, gf256_mul_m256(s, bc_u8_mem(w + 6)));
        if constexpr (NR >= 8u) a7 = _mm256_xor_si256(a7, gf256_mul_m256(s, bc_u8_mem(w + 7)));
    }
    dst_p[0] = a0;
    if constexpr (NR >= 2u) dst_p[1] = a1;
    if constexpr (NR >= 3u) dst_p[2] = a2;
    if constexpr (NR >= 4u) dst_p[3] = a3;
    if constexpr (NR >= 5u) dst_p[4] = a4;
    if constexpr (NR >= 6u) dst_p[5] = a5;
    if constexpr (NR >= 7u) dst_p[6] = a6;
    if constexpr (NR >= 8u) dst_p[7] = a7;
}

template <uint32_t NR>
static CHEETAH_NOINLINE void avx2_gfni_precomp_accum_plane128(
    __m128i* __restrict dst_p,
    const __m128i* __restrict ev_p,
    const uint8_t (*__restrict wp)[8],
    uint32_t jb, bool zero_init) noexcept {
    const __m128i z = _mm_setzero_si128();
    __m128i a0 = zero_init ? z : dst_p[0], a1 = z, a2 = z, a3 = z;
    __m128i a4 = z, a5 = z, a6 = z, a7 = z;
    if constexpr (NR >= 2u) { if (!zero_init) a1 = dst_p[1]; }
    if constexpr (NR >= 3u) { if (!zero_init) a2 = dst_p[2]; }
    if constexpr (NR >= 4u) { if (!zero_init) a3 = dst_p[3]; }
    if constexpr (NR >= 5u) { if (!zero_init) a4 = dst_p[4]; }
    if constexpr (NR >= 6u) { if (!zero_init) a5 = dst_p[5]; }
    if constexpr (NR >= 7u) { if (!zero_init) a6 = dst_p[6]; }
    if constexpr (NR >= 8u) { if (!zero_init) a7 = dst_p[7]; }
    auto m1 = [](__m128i& x, __m128i s, uint8_t c) noexcept {
        x = _mm_xor_si128(x, gf256_mul_m128(s, gf256_mulmat_128(c)));
    };
    for (uint32_t j = 0u; j < jb; ++j) {
        const __m128i s = ev_p[j];
        const uint8_t* w = pin_ptr(wp[j]);
        m1(a0, s, w[0]);
        if constexpr (NR >= 2u) m1(a1, s, w[1]);
        if constexpr (NR >= 3u) m1(a2, s, w[2]);
        if constexpr (NR >= 4u) m1(a3, s, w[3]);
        if constexpr (NR >= 5u) m1(a4, s, w[4]);
        if constexpr (NR >= 6u) m1(a5, s, w[5]);
        if constexpr (NR >= 7u) m1(a6, s, w[6]);
        if constexpr (NR >= 8u) m1(a7, s, w[7]);
    }
    dst_p[0] = a0;
    if constexpr (NR >= 2u) dst_p[1] = a1;
    if constexpr (NR >= 3u) dst_p[2] = a2;
    if constexpr (NR >= 4u) dst_p[3] = a3;
    if constexpr (NR >= 5u) dst_p[4] = a4;
    if constexpr (NR >= 6u) dst_p[5] = a5;
    if constexpr (NR >= 7u) dst_p[6] = a6;
    if constexpr (NR >= 8u) dst_p[7] = a7;
}

static CHEETAH_NOINLINE void avx2_gfni_toom7_eval_strip128(
    __m256i (*__restrict ev)[kAvx2GfniPrecompJB],
    const uint8_t* const* __restrict srcs,
    uint32_t jb, size_t off_pos) noexcept {
    const __m256i v_invA  = bc_u8_256_imm(0x6Cu);
    const __m256i v_zeta  = bc_u8_256_imm(0xD7u);
    const __m256i v_gamma = bc_u8_256_imm(0x2Eu);
    for (uint32_t j = 0u; j < jb; ++j) {
        const auto* sp = reinterpret_cast<const __m256i*>(srcs[j] + off_pos);
        const __m256i a0 = _mm256_loadu_si256(sp);
        const __m256i a1 = _mm256_loadu_si256(sp + 1);
        const __m256i a2 = _mm256_loadu_si256(sp + 2);
        const __m256i a3 = _mm256_loadu_si256(sp + 3);
        const __m256i m1  = gf256_mul_m256(a1, v_invA);
        const __m256i m3  = gf256_mul_m256(a3, v_invA);
        const __m256i bz  = _mm256_xor_si256(a2, m3);
        const __m256i mz  = gf256_mul_m256(bz, v_zeta);
        const __m256i s23 = _mm256_xor_si256(a2, a3);
        const __m256i mg1 = gf256_mul_m256(_mm256_xor_si256(m1, s23), v_gamma);
        const __m256i mg2 = gf256_mul_m256(m3, v_gamma);
        const __m256i e3  = _mm256_xor_si256(_mm256_xor_si256(a0, m1), mz);
        const __m256i e5  = _mm256_xor_si256(_mm256_xor_si256(_mm256_xor_si256(a0, a1), a3), mg1);
        ev[0][j] = a0;
        ev[1][j] = _mm256_xor_si256(a0, a2);
        ev[2][j] = a3;
        ev[3][j] = e3;
        ev[4][j] = _mm256_xor_si256(e3, bz);
        ev[5][j] = e5;
        ev[6][j] = _mm256_xor_si256(_mm256_xor_si256(e5, s23), mg2);
    }
}

static CHEETAH_NOINLINE void avx2_gfni_toom7_eval_tail64(
    __m128i (*__restrict ev)[kAvx2GfniPrecompJB],
    const uint8_t* const* __restrict srcs,
    uint32_t jb, size_t off_pos) noexcept {
    const __m128i v_invA  = gf256_mulmat_128(0x6Cu);
    const __m128i v_zeta  = gf256_mulmat_128(0xD7u);
    const __m128i v_gamma = gf256_mulmat_128(0x2Eu);
    for (uint32_t j = 0u; j < jb; ++j) {
        const auto* sp = reinterpret_cast<const __m128i*>(srcs[j] + off_pos);
        const __m128i a0 = _mm_loadu_si128(sp);
        const __m128i a1 = _mm_loadu_si128(sp + 1);
        const __m128i a2 = _mm_loadu_si128(sp + 2);
        const __m128i a3 = _mm_loadu_si128(sp + 3);
        const __m128i m1  = gf256_mul_m128(a1, v_invA);
        const __m128i m3  = gf256_mul_m128(a3, v_invA);
        const __m128i bz  = _mm_xor_si128(a2, m3);
        const __m128i mz  = gf256_mul_m128(bz, v_zeta);
        const __m128i s23 = _mm_xor_si128(a2, a3);
        const __m128i mg1 = gf256_mul_m128(_mm_xor_si128(m1, s23), v_gamma);
        const __m128i mg2 = gf256_mul_m128(m3, v_gamma);
        const __m128i e3  = _mm_xor_si128(_mm_xor_si128(a0, m1), mz);
        const __m128i e5  = _mm_xor_si128(_mm_xor_si128(_mm_xor_si128(a0, a1), a3), mg1);
        ev[0][j] = a0;
        ev[1][j] = _mm_xor_si128(a0, a2);
        ev[2][j] = a3;
        ev[3][j] = e3;
        ev[4][j] = _mm_xor_si128(e3, bz);
        ev[5][j] = e5;
        ev[6][j] = _mm_xor_si128(_mm_xor_si128(e5, s23), mg2);
    }
}

static CHEETAH_NOINLINE void avx2_gfni_toom7_reconstruct_row128(
    uint8_t* __restrict dp,
    const __m256i (*__restrict acc)[8], uint32_t r,
    bool first_batch, bool nt_store) noexcept {
    const __m256i p0 = acc[0][r], p1 = acc[1][r], p2 = acc[2][r];
    const __m256i p3 = acc[3][r], p4 = acc[4][r], p5 = acc[5][r], p6 = acc[6][r];
    const __m256i p01 = _mm256_xor_si256(p0, p1);
    const __m256i p34 = _mm256_xor_si256(p3, p4);
    const __m256i p56 = _mm256_xor_si256(p5, p6);
    auto m = [](__m256i v, uint8_t c) noexcept {
        return gf256_mul_m256(v, bc_u8_256_imm(c));
    };
    __m256i c0 = _mm256_xor_si256(_mm256_xor_si256(m(p0, 0xBDu), m(p2, 0x89u)), m(p3, 0x03u));
    c0 = _mm256_xor_si256(_mm256_xor_si256(c0, m(p4, 0x67u)), _mm256_xor_si256(m(p5, 0xBEu), m(p6, 0x66u)));
    __m256i c1 = _mm256_xor_si256(_mm256_xor_si256(m(p0, 0x2Eu), m(p2, 0x69u)), m(p3, 0x4Du));
    c1 = _mm256_xor_si256(_mm256_xor_si256(c1, m(p4, 0xF4u)),
                          _mm256_xor_si256(m(p5, 0x19u), m(p6, 0x8Eu)));
    __m256i c2 = _mm256_xor_si256(_mm256_xor_si256(m(p01, 0xBDu), m(p34, 0x64u)), m(p56, 0xD8u));
    __m256i c3 = _mm256_xor_si256(_mm256_xor_si256(m(p01, 0x2Eu), m(p34, 0xB9u)), m(p56, 0x97u));
    auto* d = reinterpret_cast<__m256i*>(dp);
    if (!first_batch) {
        _mm256_storeu_si256(d + 0, _mm256_xor_si256(_mm256_loadu_si256(d + 0), c0));
        _mm256_storeu_si256(d + 1, _mm256_xor_si256(_mm256_loadu_si256(d + 1), c1));
        _mm256_storeu_si256(d + 2, _mm256_xor_si256(_mm256_loadu_si256(d + 2), c2));
        _mm256_storeu_si256(d + 3, _mm256_xor_si256(_mm256_loadu_si256(d + 3), c3));
    } else if (nt_store && ((reinterpret_cast<uintptr_t>(dp) & 31u) == 0u)) {
        _mm256_stream_si256(d + 0, c0);
        _mm256_stream_si256(d + 1, c1);
        _mm256_stream_si256(d + 2, c2);
        _mm256_stream_si256(d + 3, c3);
    } else {
        _mm256_storeu_si256(d + 0, c0);
        _mm256_storeu_si256(d + 1, c1);
        _mm256_storeu_si256(d + 2, c2);
        _mm256_storeu_si256(d + 3, c3);
    }
}

static CHEETAH_NOINLINE void avx2_gfni_toom7_reconstruct_row64(
    uint8_t* __restrict dp,
    const __m128i (*__restrict acc)[8], uint32_t r, bool first_batch) noexcept {
    const __m128i p0 = acc[0][r], p1 = acc[1][r], p2 = acc[2][r];
    const __m128i p3 = acc[3][r], p4 = acc[4][r], p5 = acc[5][r], p6 = acc[6][r];
    const __m128i p01 = _mm_xor_si128(p0, p1);
    const __m128i p34 = _mm_xor_si128(p3, p4);
    const __m128i p56 = _mm_xor_si128(p5, p6);
    auto m = [](__m128i v, uint8_t c) noexcept {
        return gf256_mul_m128(v, gf256_mulmat_128(c));
    };
    __m128i c0 = _mm_xor_si128(_mm_xor_si128(m(p0, 0xBDu), m(p2, 0x89u)), m(p3, 0x03u));
    c0 = _mm_xor_si128(_mm_xor_si128(c0, m(p4, 0x67u)), _mm_xor_si128(m(p5, 0xBEu), m(p6, 0x66u)));
    __m128i c1 = _mm_xor_si128(_mm_xor_si128(m(p0, 0x2Eu), m(p2, 0x69u)), m(p3, 0x4Du));
    c1 = _mm_xor_si128(_mm_xor_si128(c1, m(p4, 0xF4u)),
                       _mm_xor_si128(m(p5, 0x19u), m(p6, 0x8Eu)));
    __m128i c2 = _mm_xor_si128(_mm_xor_si128(m(p01, 0xBDu), m(p34, 0x64u)), m(p56, 0xD8u));
    __m128i c3 = _mm_xor_si128(_mm_xor_si128(m(p01, 0x2Eu), m(p34, 0xB9u)), m(p56, 0x97u));
    auto* d = reinterpret_cast<__m128i*>(dp);
    if (!first_batch) {
        c0 = _mm_xor_si128(_mm_loadu_si128(d + 0), c0);
        c1 = _mm_xor_si128(_mm_loadu_si128(d + 1), c1);
        c2 = _mm_xor_si128(_mm_loadu_si128(d + 2), c2);
        c3 = _mm_xor_si128(_mm_loadu_si128(d + 3), c3);
    }
    _mm_storeu_si128(d + 0, c0);
    _mm_storeu_si128(d + 1, c1);
    _mm_storeu_si128(d + 2, c2);
    _mm_storeu_si128(d + 3, c3);
}

template <uint32_t NR>
static CHEETAH_NOINLINE void avx2_gfni_toom7_precomp_exec_tail64(
    uint8_t* const* __restrict dsts,
    const uint8_t* const* __restrict srcs,
    const uint8_t* const w7_planes[7],
    uint32_t count, size_t off_pos,
    bool first_batch) noexcept {
    alignas(16) __m128i ev[7][kAvx2GfniPrecompJB];
    alignas(16) __m128i acc[7][8];
    for (uint32_t j0 = 0u; j0 < count; ) {
        const uint32_t rem_j = count - j0;
        const uint32_t jb = (rem_j < kAvx2GfniPrecompJB) ? rem_j : kAvx2GfniPrecompJB;
        avx2_gfni_toom7_eval_tail64(ev, srcs + j0, jb, off_pos);
        const bool zi = (j0 == 0u);
        for (uint32_t p = 0u; p < 7u; ++p) {
            const auto* wp = reinterpret_cast<const uint8_t (*)[8]>(w7_planes[p]) + j0;
            avx2_gfni_precomp_accum_plane128<NR>(acc[p], ev[p], wp, jb, zi);
        }
        j0 += jb;
    }
    for (uint32_t r = 0u; r < NR; ++r) {
        avx2_gfni_toom7_reconstruct_row64(dsts[r] + off_pos, acc, r, first_batch);
    }
}

template <uint32_t NR>
static CHEETAH_NOINLINE void avx2_gfni_toom7_precomp_exec_128s(
    uint8_t* const* __restrict dsts,
    const uint8_t* const* __restrict srcs,
    const uint8_t* const w7_planes[7],
    uint32_t count, size_t off, size_t full128,
    bool first_batch, bool nt_store) noexcept {
    alignas(32) __m256i ev[7][kAvx2GfniPrecompJB];
    alignas(32) __m256i acc[7][8];
    for (size_t pos = 0u; full128 - pos >= 128u; pos += 128u) {
        for (uint32_t j0 = 0u; j0 < count; ) {
            const uint32_t rem_j = count - j0;
            const uint32_t jb = (rem_j < kAvx2GfniPrecompJB) ? rem_j : kAvx2GfniPrecompJB;
            avx2_gfni_toom7_eval_strip128(ev, srcs + j0, jb, off + pos);
            const bool zi = (j0 == 0u);
            for (uint32_t p = 0u; p < 7u; ++p) {
                const auto* wp = reinterpret_cast<const uint8_t (*)[8]>(w7_planes[p]) + j0;
                avx2_gfni_precomp_accum_plane256<NR>(acc[p], ev[p], wp, jb, zi);
            }
            j0 += jb;
        }
        for (uint32_t r = 0u; r < NR; ++r) {
            avx2_gfni_toom7_reconstruct_row128(dsts[r] + off + pos, acc, r, first_batch, nt_store);
        }
    }
}

template <uint32_t NR>
static CHEETAH_NOINLINE void avx2_gfni_toom7_precomp_exec(
    uint8_t* const* __restrict dsts,
    const uint8_t* const* __restrict srcs,
    const uint8_t* const w7_planes[7],
    uint32_t count, size_t off, size_t len,
    bool first_batch, bool nt_store) noexcept {
    const size_t full128 = len & ~size_t(127u);
    if (full128 > 0u) {
        avx2_gfni_toom7_precomp_exec_128s<NR>(dsts, srcs, w7_planes, count, off, full128, first_batch, nt_store);
    }
    if ((len & size_t(64u)) != 0u) {
        avx2_gfni_toom7_precomp_exec_tail64<NR>(dsts, srcs, w7_planes, count, off + full128, first_batch);
    }
}

void gfni_bary32_accum_toom7_precomp(uint32_t nr,
                                     uint8_t* const* __restrict dsts,
                                     const uint8_t* const* __restrict srcs,
                                     const uint8_t* const w7_planes[7],
                                     uint32_t count, size_t off, size_t len,
                                     bool first_batch, bool nt_store) noexcept {
    if (nr == 0u || nr > 8u || len == 0u) return;
    if (count == 0u) {
        if (first_batch) {
            for (uint32_t r = 0u; r < nr; ++r) std::memset(dsts[r] + off, 0, len);
        }
        return;
    }
    switch (nr) {
        case 8u: avx2_gfni_toom7_precomp_exec<8u>(dsts, srcs, w7_planes, count, off, len, first_batch, nt_store); break;
        case 7u: avx2_gfni_toom7_precomp_exec<7u>(dsts, srcs, w7_planes, count, off, len, first_batch, nt_store); break;
        case 6u: avx2_gfni_toom7_precomp_exec<6u>(dsts, srcs, w7_planes, count, off, len, first_batch, nt_store); break;
        case 5u: avx2_gfni_toom7_precomp_exec<5u>(dsts, srcs, w7_planes, count, off, len, first_batch, nt_store); break;
        case 4u: avx2_gfni_toom7_precomp_exec<4u>(dsts, srcs, w7_planes, count, off, len, first_batch, nt_store); break;
        case 3u: avx2_gfni_toom7_precomp_exec<3u>(dsts, srcs, w7_planes, count, off, len, first_batch, nt_store); break;
        case 2u: avx2_gfni_toom7_precomp_exec<2u>(dsts, srcs, w7_planes, count, off, len, first_batch, nt_store); break;
        default: avx2_gfni_toom7_precomp_exec<1u>(dsts, srcs, w7_planes, count, off, len, first_batch, nt_store); break;
    }
}

template <uint32_t NR>
static CHEETAH_NOINLINE void avx2_gfni_sub16_precomp_exec(
    uint8_t* const* __restrict dsts,
    const uint8_t* const* __restrict srcs,
    const uint8_t* const w3_planes[3],
    uint32_t count, size_t off, size_t len,
    bool first_batch, bool nt_store) noexcept {
    alignas(32) __m256i ev[3][kAvx2GfniPrecompJB];
    alignas(32) __m256i acc[3][8];
    const size_t full128 = len & ~size_t(127u);
    // Each 128B packet is two consecutive 64B [32B lo | 32B hi] GF(2^16) halves -> ZERO shuffles!
    for (size_t pos = 0u; full128 - pos >= 64u; pos += 64u) {
        const size_t p_off = off + pos;
        for (uint32_t j0 = 0u; j0 < count; ) {
            const uint32_t rem_j = count - j0;
            const uint32_t jb = (rem_j < kAvx2GfniPrecompJB) ? rem_j : kAvx2GfniPrecompJB;
            for (uint32_t j = 0u; j < jb; ++j) {
                const auto* sp = reinterpret_cast<const __m256i*>(srcs[j0 + j] + p_off);
                const __m256i e0 = _mm256_loadu_si256(sp);
                const __m256i e1 = _mm256_loadu_si256(sp + 1);
                ev[0][j] = e0;
                ev[1][j] = e1;
                ev[2][j] = _mm256_xor_si256(e0, e1);
            }
            const bool zi = (j0 == 0u);
            for (uint32_t p = 0u; p < 3u; ++p) {
                const auto* wp = reinterpret_cast<const uint8_t (*)[8]>(w3_planes[p]) + j0;
                avx2_gfni_precomp_accum_plane256<NR>(acc[p], ev[p], wp, jb, zi);
            }
            j0 += jb;
        }
        for (uint32_t r = 0u; r < NR; ++r) {
            uint8_t* dp = dsts[r] + p_off;
            auto* d = reinterpret_cast<__m256i*>(dp);
            __m256i lo = _mm256_xor_si256(acc[0][r], acc[1][r]);
            __m256i hi = _mm256_xor_si256(acc[2][r], acc[0][r]);
            if (!first_batch) {
                _mm256_storeu_si256(d + 0, _mm256_xor_si256(_mm256_loadu_si256(d + 0), lo));
                _mm256_storeu_si256(d + 1, _mm256_xor_si256(_mm256_loadu_si256(d + 1), hi));
            } else if (nt_store && ((reinterpret_cast<uintptr_t>(dp) & 31u) == 0u)) {
                _mm256_stream_si256(d + 0, lo);
                _mm256_stream_si256(d + 1, hi);
            } else {
                _mm256_storeu_si256(d + 0, lo);
                _mm256_storeu_si256(d + 1, hi);
            }
        }
    }
    if ((len & size_t(64u)) != 0u) {
        const size_t p_off = off + full128;
        for (uint32_t j0 = 0u; j0 < count; ) {
            const uint32_t rem_j = count - j0;
            const uint32_t jb = (rem_j < kAvx2GfniPrecompJB) ? rem_j : kAvx2GfniPrecompJB;
            for (uint32_t j = 0u; j < jb; ++j) {
                const auto* sp = reinterpret_cast<const __m256i*>(srcs[j0 + j] + p_off);
                const __m256i v0 = _mm256_loadu_si256(sp);
                const __m256i v1 = _mm256_loadu_si256(sp + 1);
                const __m256i e0 = _mm256_permute2x128_si256(v0, v1, 0x20);
                const __m256i e1 = _mm256_permute2x128_si256(v0, v1, 0x31);
                ev[0][j] = e0;
                ev[1][j] = e1;
                ev[2][j] = _mm256_xor_si256(e0, e1);
            }
            const bool zi = (j0 == 0u);
            for (uint32_t p = 0u; p < 3u; ++p) {
                const auto* wp = reinterpret_cast<const uint8_t (*)[8]>(w3_planes[p]) + j0;
                avx2_gfni_precomp_accum_plane256<NR>(acc[p], ev[p], wp, jb, zi);
            }
            j0 += jb;
        }
        for (uint32_t r = 0u; r < NR; ++r) {
            auto* d = reinterpret_cast<__m256i*>(dsts[r] + p_off);
            const __m256i lo = _mm256_xor_si256(acc[0][r], acc[1][r]);
            const __m256i hi = _mm256_xor_si256(acc[2][r], acc[0][r]);
            __m256i o0 = _mm256_permute2x128_si256(lo, hi, 0x20);
            __m256i o1 = _mm256_permute2x128_si256(lo, hi, 0x31);
            if (!first_batch) {
                o0 = _mm256_xor_si256(_mm256_loadu_si256(d + 0), o0);
                o1 = _mm256_xor_si256(_mm256_loadu_si256(d + 1), o1);
            }
            _mm256_storeu_si256(d + 0, o0);
            _mm256_storeu_si256(d + 1, o1);
        }
    }
}

void gfni_bary32_accum_sub16_precomp(uint32_t nr,
                                     uint8_t* const* __restrict dsts,
                                     const uint8_t* const* __restrict srcs,
                                     const uint8_t* const w3_planes[3],
                                     uint32_t count, size_t off, size_t len,
                                     bool first_batch, bool nt_store) noexcept {
    if (nr == 0u || nr > 8u || len == 0u) return;
    if (count == 0u) {
        if (first_batch) {
            for (uint32_t r = 0u; r < nr; ++r) std::memset(dsts[r] + off, 0, len);
        }
        return;
    }
    switch (nr) {
        case 8u: avx2_gfni_sub16_precomp_exec<8u>(dsts, srcs, w3_planes, count, off, len, first_batch, nt_store); break;
        case 7u: avx2_gfni_sub16_precomp_exec<7u>(dsts, srcs, w3_planes, count, off, len, first_batch, nt_store); break;
        case 6u: avx2_gfni_sub16_precomp_exec<6u>(dsts, srcs, w3_planes, count, off, len, first_batch, nt_store); break;
        case 5u: avx2_gfni_sub16_precomp_exec<5u>(dsts, srcs, w3_planes, count, off, len, first_batch, nt_store); break;
        case 4u: avx2_gfni_sub16_precomp_exec<4u>(dsts, srcs, w3_planes, count, off, len, first_batch, nt_store); break;
        case 3u: avx2_gfni_sub16_precomp_exec<3u>(dsts, srcs, w3_planes, count, off, len, first_batch, nt_store); break;
        case 2u: avx2_gfni_sub16_precomp_exec<2u>(dsts, srcs, w3_planes, count, off, len, first_batch, nt_store); break;
        default: avx2_gfni_sub16_precomp_exec<1u>(dsts, srcs, w3_planes, count, off, len, first_batch, nt_store); break;
    }
}

constexpr R2B32LocatorOps kR2B32LocatorOpsGfni = {
    &gfni_pack_u32_to_planar,
    &gfni_unpack_planar_to_u32,
    &gfni_gf32_mul_planar,
    &gfni_gf32_mul_u32,
    &gfni_lch_leaf5_planar,
    &gfni_subproduct_batch32,
    &gfni_mont_fwd_pass,
    &gfni_mont_bwd_pass,
    &gfni_bary32_xor_accum,
    &gfni_bary32_accum_1_lin,
    &gfni_bary32_accum_2_lin,
    &gfni_bary32_accum_1_xor_lin,
    &gfni_tower32_leaf_lin,
    &gfni_tower32_st0_inv_from_ptrs,
    &gfni_tower32_st0_fwd_to_ptrs,
    &gfni_tower32_r2_rows_lin,
    &gfni_tower16_r4_rows,
    &gfni_sub_r8_rows,
    &r2b_gfni::gather_strided_avx2,
    &r2b_gfni::scatter_strided_avx2,
    &r2b_gfni::scatter_xor_strided_avx2,
    &gfni_bary32_accum_1_lin,
    &gfni_bary32_accum_2_lin,
    nullptr,
    nullptr,
    nullptr,
};

// ============================================================================
// M-CH-3: Native Packed-64B Quarter-Lane S=64 Deferred-Shear Range Encoder (AVX2+GFNI)
//   - Strictly 256-bit VEX AVX2 + VEX GFNI (0 EVEX, <= 12/16 YMMs => 0 spills!)
//   - Two-level 256 -> 65,536 deferred GF(2^16) / GF(2^32) shear
// ============================================================================

static CHEETAH_FORCE_INLINE uint32_t s64_ctz32(uint32_t x) noexcept {
#if defined(_MSC_VER)
    unsigned long idx = 0;
    _BitScanForward(&idx, x);
    return static_cast<uint32_t>(idx);
#else
    return static_cast<uint32_t>(_tzcnt_u32(x));
#endif
}

static CHEETAH_FORCE_INLINE void b8_inv_ymm(__m256i& x, __m256i& y, __m256i w) noexcept {
    y = _mm256_xor_si256(y, x);
    x = _mm256_xor_si256(x, gf256_mul_m256(y, w));
}

// Multiply packed [16B lo | 16B hi] in YMM by w16 (TowerTwiddle) using pure AVX2+GFNI.
static CHEETAH_FORCE_INLINE __m256i mul16_packed32_avx2(
    __m256i y, __m256i vk0, __m256i vk12, __m256i mask_hi) noexcept {
    const __m256i ye = _mm256_permute2x128_si256(y, y, 0x00);
    const __m256i yo = _mm256_permute2x128_si256(y, y, 0x11);
    const __m256i ym = _mm256_xor_si256(yo, _mm256_and_si256(ye, mask_hi));
    return _mm256_xor_si256(gf256_mul_m256(ye, vk0),
                            gf256_mul_m256(ym, vk12));
}

static CHEETAH_FORCE_INLINE __m256i pack_k12_256(uint8_t k1, uint8_t k2) noexcept {
    const __m128i lo = gf256_mulmat_128(k1);
    const __m128i hi = gf256_mulmat_128(k2);
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

static CHEETAH_NOINLINE void apply_shear16_packed64_avx2(
    uint8_t* __restrict slab64,
    uint32_t t_dim,
    uint32_t hi16,
    const R2B32S64DeferredTables* __restrict tbl) noexcept {
    const uint32_t q = uint32_t{1u} << t_dim;
    const __m256i mask_hi = _mm256_setr_epi64x(0, 0, -1, -1);
    for (uint32_t st = 0u; st < t_dim; ++st) {
        uint16_t w16 = 0u;
        uint32_t bits = hi16;
        while (bits != 0u) {
            const uint32_t b = s64_ctz32(bits);
            w16 ^= tbl->sbar_hi16[st][b];
            bits &= bits - 1u;
        }
        if (w16 == 0u) continue;
        const uint32_t half = uint32_t{1u} << st;
        const uint32_t step = half << 1u;
        if (w16 == 1u) {
            for (uint32_t g = 0u; g < q; g += step) {
                for (uint32_t i = 0u; i < half; ++i) {
                    auto* xp = reinterpret_cast<__m256i*>(slab64 + static_cast<size_t>(g + i) * 64u);
                    const auto* yp = reinterpret_cast<const __m256i*>(slab64 + static_cast<size_t>(g + half + i) * 64u);
                    _mm256_store_si256(xp, _mm256_xor_si256(_mm256_load_si256(xp), _mm256_load_si256(yp)));
                    _mm256_store_si256(xp + 1, _mm256_xor_si256(_mm256_load_si256(xp + 1), _mm256_load_si256(yp + 1)));
                }
            }
        } else if ((w16 >> 8u) == 0u) {
            const __m256i vk = gf256_mulmat_256(static_cast<uint8_t>(w16));
            for (uint32_t g = 0u; g < q; g += step) {
                for (uint32_t i = 0u; i < half; ++i) {
                    auto* xp = reinterpret_cast<__m256i*>(slab64 + static_cast<size_t>(g + i) * 64u);
                    const auto* yp = reinterpret_cast<const __m256i*>(slab64 + static_cast<size_t>(g + half + i) * 64u);
                    _mm256_store_si256(xp, _mm256_xor_si256(_mm256_load_si256(xp), gf256_mul_m256(_mm256_load_si256(yp), vk)));
                    _mm256_store_si256(xp + 1, _mm256_xor_si256(_mm256_load_si256(xp + 1), gf256_mul_m256(_mm256_load_si256(yp + 1), vk)));
                }
            }
        } else {
            const TowerTwiddle tw = make_tower_twiddle(w16, tbl->alpha);
            const __m256i vk0 = gf256_mulmat_256(tw.k0);
            const __m256i vk12 = pack_k12_256(tw.k1, tw.k2);
            for (uint32_t g = 0u; g < q; g += step) {
                for (uint32_t i = 0u; i < half; ++i) {
                    auto* xp = reinterpret_cast<__m256i*>(slab64 + static_cast<size_t>(g + i) * 64u);
                    const auto* yp = reinterpret_cast<const __m256i*>(slab64 + static_cast<size_t>(g + half + i) * 64u);
                    const __m256i p0 = mul16_packed32_avx2(_mm256_load_si256(yp), vk0, vk12, mask_hi);
                    const __m256i p1 = mul16_packed32_avx2(_mm256_load_si256(yp + 1), vk0, vk12, mask_hi);
                    _mm256_store_si256(xp, _mm256_xor_si256(_mm256_load_si256(xp), p0));
                    _mm256_store_si256(xp + 1, _mm256_xor_si256(_mm256_load_si256(xp + 1), p1));
                }
            }
        }
    }
}

static CHEETAH_NOINLINE void apply_shear32_packed64_avx2(
    uint8_t* __restrict slab64,
    uint32_t t_dim,
    uint32_t hi32,
    const R2B32S64DeferredTables* __restrict tbl) noexcept {
    const uint32_t q = uint32_t{1u} << t_dim;
    const __m256i mask_hi = _mm256_setr_epi64x(0, 0, -1, -1);
    for (uint32_t st = 0u; st < t_dim; ++st) {
        uint32_t w32 = 0u;
        uint32_t bits = hi32;
        while (bits != 0u) {
            const uint32_t b = s64_ctz32(bits);
            w32 ^= tbl->sbar_hi32[st][b];
            bits &= bits - 1u;
        }
        if (w32 == 0u) continue;
        const uint32_t half = uint32_t{1u} << st;
        const uint32_t step = half << 1u;
        if (w32 == 1u) {
            for (uint32_t g = 0u; g < q; g += step) {
                for (uint32_t i = 0u; i < half; ++i) {
                    auto* xp = reinterpret_cast<__m256i*>(slab64 + static_cast<size_t>(g + i) * 64u);
                    const auto* yp = reinterpret_cast<const __m256i*>(slab64 + static_cast<size_t>(g + half + i) * 64u);
                    _mm256_store_si256(xp, _mm256_xor_si256(_mm256_load_si256(xp), _mm256_load_si256(yp)));
                    _mm256_store_si256(xp + 1, _mm256_xor_si256(_mm256_load_si256(xp + 1), _mm256_load_si256(yp + 1)));
                }
            }
        } else if ((w32 >> 16u) == 0u) {
            const TowerTwiddle tw = make_tower_twiddle(static_cast<uint16_t>(w32), tbl->alpha);
            const __m256i vk0 = gf256_mulmat_256(tw.k0);
            const __m256i vk12 = pack_k12_256(tw.k1, tw.k2);
            for (uint32_t g = 0u; g < q; g += step) {
                for (uint32_t i = 0u; i < half; ++i) {
                    auto* xp = reinterpret_cast<__m256i*>(slab64 + static_cast<size_t>(g + i) * 64u);
                    const auto* yp = reinterpret_cast<const __m256i*>(slab64 + static_cast<size_t>(g + half + i) * 64u);
                    const __m256i p0 = mul16_packed32_avx2(_mm256_load_si256(yp), vk0, vk12, mask_hi);
                    const __m256i p1 = mul16_packed32_avx2(_mm256_load_si256(yp + 1), vk0, vk12, mask_hi);
                    _mm256_store_si256(xp, _mm256_xor_si256(_mm256_load_si256(xp), p0));
                    _mm256_store_si256(xp + 1, _mm256_xor_si256(_mm256_load_si256(xp + 1), p1));
                }
            }
        } else {
            const LinTw32 ltw = make_lin_tw32(w32, tbl->alpha, tbl->beta);
            const __m256i m0_k0 = gf256_mulmat_256(ltw.k[0]);
            const __m256i m0_k12 = pack_k12_256(ltw.k[1], ltw.k[2]);
            const __m256i m1_k0 = gf256_mulmat_256(ltw.k[3]);
            const __m256i m1_k12 = pack_k12_256(ltw.k[4], ltw.k[5]);
            const __m256i m2_k0 = gf256_mulmat_256(ltw.k[6]);
            const __m256i m2_k12 = pack_k12_256(ltw.k[7], ltw.k[8]);
            for (uint32_t g = 0u; g < q; g += step) {
                for (uint32_t i = 0u; i < half; ++i) {
                    auto* xp = reinterpret_cast<__m256i*>(slab64 + static_cast<size_t>(g + i) * 64u);
                    const auto* yp = reinterpret_cast<const __m256i*>(slab64 + static_cast<size_t>(g + half + i) * 64u);
                    const __m256i y_lo = _mm256_load_si256(yp);
                    const __m256i y_hi = _mm256_load_si256(yp + 1);
                    const __m256i p0 = mul16_packed32_avx2(y_lo, m0_k0, m0_k12, mask_hi);
                    const __m256i p1 = mul16_packed32_avx2(y_hi, m1_k0, m1_k12, mask_hi);
                    const __m256i p2 = mul16_packed32_avx2(_mm256_xor_si256(y_lo, y_hi), m2_k0, m2_k12, mask_hi);
                    const __m256i x_lo = _mm256_load_si256(xp);
                    const __m256i x_hi = _mm256_load_si256(xp + 1);
                    _mm256_store_si256(xp, _mm256_xor_si256(x_lo, _mm256_xor_si256(p0, p1)));
                    _mm256_store_si256(xp + 1, _mm256_xor_si256(x_hi, _mm256_xor_si256(p0, p2)));
                }
            }
        }
    }
}

static CHEETAH_NOINLINE void apply_gf8_s64_avx2(
    uint8_t* __restrict leaf64,
    uint32_t t_dim,
    uint32_t lo,
    const R2B32S64DeferredTables* __restrict tbl) noexcept {
    const uint32_t q = uint32_t{1u} << t_dim;
    uint32_t st = 0u;
    while (st < t_dim) {
        const uint32_t rem = t_dim - st;
        if (rem == 1u) {
            const uint32_t half = uint32_t{1u} << st;
            const uint32_t step = half << 1u;
            for (uint32_t g = 0u; g < q; g += step) {
                const __m256i w = gf256_mulmat_256(tbl->lo_tw8[st][(lo + g) >> (st + 1u)]);
                for (uint32_t i = 0u; i < half; ++i) {
                    auto* xp = reinterpret_cast<__m256i*>(leaf64 + static_cast<size_t>(g + i) * 64u);
                    auto* yp = reinterpret_cast<__m256i*>(leaf64 + static_cast<size_t>(g + half + i) * 64u);
                    __m256i x0 = _mm256_load_si256(xp), y0 = _mm256_load_si256(yp);
                    __m256i x1 = _mm256_load_si256(xp + 1), y1 = _mm256_load_si256(yp + 1);
                    b8_inv_ymm(x0, y0, w);
                    b8_inv_ymm(x1, y1, w);
                    _mm256_store_si256(xp, x0); _mm256_store_si256(yp, y0);
                    _mm256_store_si256(xp + 1, x1); _mm256_store_si256(yp + 1, y1);
                }
            }
            st += 1u;
        } else {
            const uint32_t quarter = uint32_t{1u} << st;
            const uint32_t grp_sz = quarter << 2u;
            const size_t rstep = static_cast<size_t>(quarter) * size_t{64u};
            for (uint32_t g = 0u; g < q; g += grp_sz) {
                const uint32_t gs = lo + g;
                const __m256i w02 = gf256_mulmat_256(tbl->lo_tw8[st + 1u][gs >> (st + 2u)]);
                const __m256i w01 = gf256_mulmat_256(tbl->lo_tw8[st][gs >> (st + 1u)]);
                const __m256i w23 = gf256_mulmat_256(tbl->lo_tw8[st][(gs + 2u * quarter) >> (st + 1u)]);
                for (uint32_t i = 0u; i < quarter; ++i) {
                    uint8_t* p = leaf64 + static_cast<size_t>(g + i) * 64u;
                    for (size_t half_off = 0u; half_off < 64u; half_off += 32u) {
                        __m256i a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(p + 0u * rstep + half_off));
                        __m256i a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(p + 1u * rstep + half_off));
                        __m256i a2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(p + 2u * rstep + half_off));
                        __m256i a3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(p + 3u * rstep + half_off));
                        b8_inv_ymm(a0, a1, w01);
                        b8_inv_ymm(a2, a3, w23);
                        b8_inv_ymm(a0, a2, w02);
                        b8_inv_ymm(a1, a3, w02);
                        _mm256_store_si256(reinterpret_cast<__m256i*>(p + 0u * rstep + half_off), a0);
                        _mm256_store_si256(reinterpret_cast<__m256i*>(p + 1u * rstep + half_off), a1);
                        _mm256_store_si256(reinterpret_cast<__m256i*>(p + 2u * rstep + half_off), a2);
                        _mm256_store_si256(reinterpret_cast<__m256i*>(p + 3u * rstep + half_off), a3);
                    }
                }
            }
            st += 2u;
        }
    }
}

template <bool UseVp>
CHEETAH_NOINLINE void gfni_encode_s64_range_impl(
    const uint8_t* const* u8_ptrs,
    const void* const* vp_ptrs,
    size_t data_base_off,
    uint32_t bulk_k,
    size_t bi_begin,
    size_t bi_end,
    uint8_t* __restrict acc64_out,
    uint8_t* __restrict scratch_8k,
    const R2B32S64DeferredTables* __restrict tbl,
    uint32_t pf_dist) noexcept {
    const uint32_t t_dim = tbl->t_dim;
    const uint32_t T = tbl->T;
    const size_t slab64 = static_cast<size_t>(T) * size_t{64u};
    alignas(64) uint8_t leaf64[64u * 64u];
    uint8_t* const hi64 = scratch_8k;
    uint8_t* const acc_coset16 = scratch_8k + slab64;

    auto load_ptr = [&](size_t idx) noexcept -> const uint8_t* {
        if constexpr (UseVp) {
            return static_cast<const uint8_t*>(vp_ptrs[idx]) + data_base_off;
        } else {
            return u8_ptrs[idx] + data_base_off;
        }
    };

    const size_t end_shards = bi_end * static_cast<size_t>(T);
    const size_t k_limit = (end_shards < static_cast<size_t>(bulk_k))
                               ? end_shards
                               : static_cast<size_t>(bulk_k);
    bool acc_init = false;

    for (size_t bi32 = bi_begin; bi32 < bi_end; ) {
        const uint32_t cur_hi32 = static_cast<uint32_t>(((bi32 + size_t{1u}) * T) >> 16u);
        size_t bi32_end = bi32 + size_t{1u};
        while (bi32_end < bi_end &&
               static_cast<uint32_t>(((bi32_end + size_t{1u}) * T) >> 16u) == cur_hi32) {
            ++bi32_end;
        }

        bool coset16_init = false;
        for (size_t bi16 = bi32; bi16 < bi32_end; ) {
            const uint32_t cur_hi = static_cast<uint32_t>(((bi16 + size_t{1u}) * T) >> 8u);
            const uint32_t cur_hi16 = cur_hi & 0xFFu;
            size_t bi16_end = bi16 + size_t{1u};
            while (bi16_end < bi32_end &&
                   static_cast<uint32_t>(((bi16_end + size_t{1u}) * T) >> 8u) == cur_hi) {
                ++bi16_end;
            }

            bool hi_init = false;
            for (size_t b = bi16; b < bi16_end; ++b) {
                const size_t pos = b * static_cast<size_t>(T);
                const uint32_t rem_k = (pos < static_cast<size_t>(bulk_k))
                                           ? static_cast<uint32_t>(static_cast<size_t>(bulk_k) - pos)
                                           : 0u;
                const uint32_t take = (rem_k < T) ? rem_k : T;
                const uint32_t lo = static_cast<uint32_t>((b + size_t{1u}) * T) & 0xFFu;

                for (uint32_t i = 0u; i < take; ++i) {
                    if (pf_dist > 0u && pos + static_cast<size_t>(i) + static_cast<size_t>(pf_dist) < k_limit) {
                        _mm_prefetch(reinterpret_cast<const char*>(
                                         load_ptr(pos + static_cast<size_t>(i) + static_cast<size_t>(pf_dist))),
                                     _MM_HINT_T0);
                    }
                    const auto* sp = reinterpret_cast<const __m256i*>(load_ptr(pos + static_cast<size_t>(i)));
                    auto* dp = reinterpret_cast<__m256i*>(leaf64 + static_cast<size_t>(i) * 64u);
                    _mm256_store_si256(dp, _mm256_loadu_si256(sp));
                    _mm256_store_si256(dp + 1, _mm256_loadu_si256(sp + 1));
                }
                if (take < T) {
                    const __m256i z = _mm256_setzero_si256();
                    for (uint32_t i = take; i < T; ++i) {
                        auto* dp = reinterpret_cast<__m256i*>(leaf64 + static_cast<size_t>(i) * 64u);
                        _mm256_store_si256(dp, z);
                        _mm256_store_si256(dp + 1, z);
                    }
                }
                apply_gf8_s64_avx2(leaf64, t_dim, lo, tbl);
                if (!hi_init) {
                    for (size_t off = 0u; off < slab64; off += 32u) {
                        _mm256_store_si256(reinterpret_cast<__m256i*>(hi64 + off),
                                           _mm256_load_si256(reinterpret_cast<const __m256i*>(leaf64 + off)));
                    }
                    hi_init = true;
                } else {
                    for (size_t off = 0u; off < slab64; off += 32u) {
                        auto* hp = reinterpret_cast<__m256i*>(hi64 + off);
                        const auto* lp = reinterpret_cast<const __m256i*>(leaf64 + off);
                        _mm256_store_si256(hp, _mm256_xor_si256(_mm256_load_si256(hp), _mm256_load_si256(lp)));
                    }
                }
            }

            if (hi_init) {
                if (cur_hi16 != 0u) {
                    apply_shear16_packed64_avx2(hi64, t_dim, cur_hi16, tbl);
                }
                if (!coset16_init) {
                    for (size_t off = 0u; off < slab64; off += 32u) {
                        _mm256_store_si256(reinterpret_cast<__m256i*>(acc_coset16 + off),
                                           _mm256_load_si256(reinterpret_cast<const __m256i*>(hi64 + off)));
                    }
                    coset16_init = true;
                } else {
                    for (size_t off = 0u; off < slab64; off += 32u) {
                        auto* ap = reinterpret_cast<__m256i*>(acc_coset16 + off);
                        const auto* hp = reinterpret_cast<const __m256i*>(hi64 + off);
                        _mm256_store_si256(ap, _mm256_xor_si256(_mm256_load_si256(ap), _mm256_load_si256(hp)));
                    }
                }
            }
            bi16 = bi16_end;
        }

        if (coset16_init) {
            if (cur_hi32 != 0u) {
                apply_shear32_packed64_avx2(acc_coset16, t_dim, cur_hi32, tbl);
            }
            if (!acc_init) {
                for (size_t off = 0u; off < slab64; off += 32u) {
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc64_out + off),
                                        _mm256_load_si256(reinterpret_cast<const __m256i*>(acc_coset16 + off)));
                }
                acc_init = true;
            } else {
                for (size_t off = 0u; off < slab64; off += 32u) {
                    auto* ap = reinterpret_cast<__m256i*>(acc64_out + off);
                    const auto* cp = reinterpret_cast<const __m256i*>(acc_coset16 + off);
                    _mm256_storeu_si256(ap, _mm256_xor_si256(_mm256_loadu_si256(ap), _mm256_load_si256(cp)));
                }
            }
        }
        bi32 = bi32_end;
    }

    if (!acc_init) {
        std::memset(acc64_out, 0, slab64);
    }
}

void gfni_encode_s64_range(const uint8_t* const* u8_ptrs,
                           const void* const* vp_ptrs,
                           size_t data_base_off,
                           uint32_t bulk_k,
                           size_t bi_begin,
                           size_t bi_end,
                           uint8_t* __restrict acc64_out,
                           uint8_t* __restrict scratch_8k, const R2B32S64DeferredTables* __restrict tbl,
                           uint32_t pf_dist) noexcept {
    if (u8_ptrs != nullptr) {
        gfni_encode_s64_range_impl<false>(
            u8_ptrs, nullptr, data_base_off, bulk_k, bi_begin, bi_end, acc64_out, scratch_8k, tbl, pf_dist);
    } else {
        gfni_encode_s64_range_impl<true>(
            nullptr, vp_ptrs, data_base_off, bulk_k, bi_begin, bi_end, acc64_out, scratch_8k, tbl, pf_dist);
    }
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
    &kR2B32LocatorOpsGfni,
    true,
    &gfni_bary32_accum_1_gf16sub,
    &gfni_bary32_accum_2_gf16sub,
    &gfni_bary32_accum_3_gf16sub,
    &gfni_bary32_accum_4_gf16sub,
    nullptr,
    nullptr,
    &gfni_bary32_accum_toom7_precomp,
    &gfni_bary32_accum_sub16_precomp,
    nullptr,
    nullptr,
    &gfni_encode_s64_range,
};

}  // namespace

const R2B32KernelTable& r2b32_kernels_avx2_gfni() noexcept {
    return kR2B32GfniTable;
}

}  // namespace cheetah_core::r2b32

#endif  // defined(__x86_64__) || defined(_M_X64)
