#pragma once

// Pure WebAssembly SIMD128 VecOps (16B i8x16.swizzle split-nibble LUT + 1-insn u8x16.shr_u over 0x11D).
// Compiled strictly with -msimd128 in per-TU isolation. Zero float ops, zero STL, zero COMDAT.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <wasm_simd128.h>

#include "cheetah_compiler.hpp"
#include "core/gf65536_tower.hpp"
#include "split_nibble_tables.hpp"

namespace {

CHEETAH_FORCE_INLINE v128_t wasm_simd128_swizzle(v128_t tbl, v128_t idx) noexcept {
#if defined(CHEETAH_WASM_RELAXED_SIMD) && defined(__wasm_relaxed_simd__)
    return wasm_i8x16_relaxed_swizzle(tbl, idx);
#else
    return wasm_i8x16_swizzle(tbl, idx);
#endif
}

CHEETAH_FORCE_INLINE v128_t wasm_simd128_mulhi_epu16(v128_t a, v128_t b) noexcept {
    const v128_t p_lo = wasm_u32x4_extmul_low_u16x8(a, b);
    const v128_t p_hi = wasm_u32x4_extmul_high_u16x8(a, b);
    return wasm_i16x8_shuffle(p_lo, p_hi, 1, 3, 5, 7, 9, 11, 13, 15);
}

template <typename T>
CHEETAH_FORCE_INLINE const T* wasm_simd128_pin_ptr(const T* p) noexcept {
((void)0);
    return p;
}

CHEETAH_FORCE_INLINE v128_t wasm_simd128_gf_mul_vec(
    v128_t x, v128_t lo_tbl, v128_t hi_tbl, v128_t mask_0f) noexcept {
    const v128_t lo_nib = wasm_v128_and(x, mask_0f);
    const v128_t hi_nib = wasm_u8x16_shr(x, 4);
    return wasm_v128_xor(wasm_simd128_swizzle(lo_tbl, lo_nib),
                         wasm_simd128_swizzle(hi_tbl, hi_nib));
}

CHEETAH_FORCE_INLINE v128_t wasm_simd128_gf_mul_byte(
    v128_t x, uint8_t c, v128_t mask_0f) noexcept {
    const NibblePair& np = kNibblePairTbl.entry[c];
    const v128_t lo_tbl = wasm_v128_load(static_cast<const void*>(np.lo));
    const v128_t hi_tbl = wasm_v128_load(static_cast<const void*>(np.hi));
    return wasm_simd128_gf_mul_vec(x, lo_tbl, hi_tbl, mask_0f);
}

CHEETAH_FORCE_INLINE v128_t wasm_simd128_gf_mul_nibbles(
    v128_t lo_nib, v128_t hi_nib, uint8_t c) noexcept {
    const NibblePair& np = kNibblePairTbl.entry[c];
    const v128_t lo_tbl = wasm_v128_load(static_cast<const void*>(np.lo));
    const v128_t hi_tbl = wasm_v128_load(static_cast<const void*>(np.hi));
    return wasm_v128_xor(wasm_simd128_swizzle(lo_tbl, lo_nib),
                         wasm_simd128_swizzle(hi_tbl, hi_nib));
}

// Pure-SSE2/SSSE3 mod-65535 arithmetic (ZERO SSE4.1 pmaxuw/pminuw!).
// Exact for all a in [0, 65535], b in [0, 65534] (and a, b in [0, 65534]).
CHEETAH_FORCE_INLINE v128_t wasm_simd128_canon_mod65535(v128_t x, v128_t all_ones) noexcept {
    const v128_t is_ffff = wasm_i16x8_eq(x, all_ones);
    return wasm_v128_andnot(x, is_ffff);
}

CHEETAH_FORCE_INLINE v128_t wasm_simd128_add_mod65535(v128_t a, v128_t b, v128_t all_ones) noexcept {
    const v128_t sum = wasm_i16x8_add(a, b);
    const v128_t sat = wasm_u16x8_add_sat(a, b);
    const v128_t ge_65535 = wasm_i16x8_eq(sat, all_ones);
    return wasm_i16x8_sub(sum, ge_65535);
}

CHEETAH_FORCE_INLINE void wasm_simd128_fwht_bfly(v128_t& a, v128_t& b, v128_t all_ones) noexcept {
    // Since a, b in [0, 65534], (65535 - b) = ~b in [1, 65535] and a <= 65534,
    // so add_mod65535(a, ~b) == (a - b) mod 65535 in [0, 65534] for ALL inputs!
    const v128_t nb = wasm_v128_xor(b, all_ones);
    const v128_t s = wasm_simd128_add_mod65535(a, b, all_ones);
    const v128_t d = wasm_simd128_add_mod65535(a, nb, all_ones);
    a = s;
    b = d;
}

alignas(16) static constexpr int8_t kWasmSimd128DeinterleaveShuf[16] = {
    0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15};
alignas(16) static constexpr int8_t kWasmSimd128InterleaveShuf[16] = {
    0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15};
alignas(16) static constexpr int8_t kWasmSimd128FwhtShuf16[16] = {
    0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15};

CHEETAH_FORCE_INLINE void wasm_simd128_gf16_acc_one(
    v128_t v0, v128_t v1, const cheetah_core::TowerTwiddle& m,
    v128_t mask_0f, v128_t& d0, v128_t& d1) noexcept {
    if (m.k0 != 0u) {
        const v128_t p0 = wasm_simd128_gf_mul_byte(v0, m.k0, mask_0f);
        d0 = wasm_v128_xor(d0, p0);
        d1 = wasm_v128_xor(d1, p0);
    }
    if (m.k1 != 0u) {
        d0 = wasm_v128_xor(d0, wasm_simd128_gf_mul_byte(v1, m.k1, mask_0f));
    }
    if (m.k2 != 0u) {
        d1 = wasm_v128_xor(d1, wasm_simd128_gf_mul_byte(wasm_v128_xor(v0, v1), m.k2, mask_0f));
    }
}

CHEETAH_FORCE_INLINE void wasm_simd128_gf16_acc_both(
    v128_t v0, v128_t v1, const cheetah_core::TowerTwiddle& m,
    v128_t mask_0f, v128_t& a0, v128_t& a1, v128_t& a2, v128_t& a3) noexcept {
    if (m.k0 != 0u) {
        const v128_t p0 = wasm_simd128_gf_mul_byte(v0, m.k0, mask_0f);
        a0 = wasm_v128_xor(a0, p0);
        a1 = wasm_v128_xor(a1, p0);
        a2 = wasm_v128_xor(a2, p0);
        a3 = wasm_v128_xor(a3, p0);
    }
    if (m.k1 != 0u) {
        const v128_t p1 = wasm_simd128_gf_mul_byte(v1, m.k1, mask_0f);
        a0 = wasm_v128_xor(a0, p1);
        a2 = wasm_v128_xor(a2, p1);
    }
    if (m.k2 != 0u) {
        const v128_t p2 = wasm_simd128_gf_mul_byte(wasm_v128_xor(v0, v1), m.k2, mask_0f);
        a1 = wasm_v128_xor(a1, p2);
        a3 = wasm_v128_xor(a3, p2);
    }
}

struct WasmSimd128Ops {
    static constexpr const char* kName = "WASM_SIMD128";
    static constexpr bool kHasSimdProjectDot = true;
    static constexpr bool kHasSimdEvalPolyGf8 = true;
    static constexpr bool kHasSimdBary32 = true;
    static constexpr bool kHasSimdDeinterleave = true;
    static constexpr bool kHasSimdGf16Matmul = true;
    static constexpr bool kHasSimdFwht65535 = true;
    static constexpr bool kHasSimdEvalLocatorGf8 = true;
    static constexpr bool kHasSimdGf8R8 = true;
    static constexpr bool kHasSimdTower32Fused = true;

    CHEETAH_NOINLINE static void deinterleave_64B(uint8_t* __restrict dst_planar,
                                                  const uint8_t* __restrict src_interleaved,
                                                  size_t bytes) noexcept {
        const v128_t shuf = wasm_v128_load(static_cast<const void*>(kWasmSimd128DeinterleaveShuf));
        for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
            const uint8_t* s = src_interleaved + off;
            uint8_t* d = dst_planar + off;
            const v128_t t0 = wasm_simd128_swizzle(
                wasm_v128_load(static_cast<const void*>(s)), shuf);
            const v128_t t1 = wasm_simd128_swizzle(
                wasm_v128_load(static_cast<const void*>(s + 16u)), shuf);
            const v128_t t2 = wasm_simd128_swizzle(
                wasm_v128_load(static_cast<const void*>(s + 32u)), shuf);
            const v128_t t3 = wasm_simd128_swizzle(
                wasm_v128_load(static_cast<const void*>(s + 48u)), shuf);
            wasm_v128_store(static_cast<void*>(d), wasm_i64x2_shuffle(t0, t1, 0, 2));
            wasm_v128_store(static_cast<void*>(d + 16u), wasm_i64x2_shuffle(t2, t3, 0, 2));
            wasm_v128_store(static_cast<void*>(d + 32u), wasm_i64x2_shuffle(t0, t1, 1, 3));
            wasm_v128_store(static_cast<void*>(d + 48u), wasm_i64x2_shuffle(t2, t3, 1, 3));
        }
    }

    CHEETAH_NOINLINE static void interleave_64B(uint8_t* __restrict dst_interleaved,
                                                const uint8_t* __restrict src_planar,
                                                size_t bytes) noexcept {
        const v128_t shuf = wasm_v128_load(static_cast<const void*>(kWasmSimd128InterleaveShuf));
        for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
            const uint8_t* s = src_planar + off;
            uint8_t* d = dst_interleaved + off;
            const v128_t lo0 = wasm_v128_load(static_cast<const void*>(s));
            const v128_t lo1 = wasm_v128_load(static_cast<const void*>(s + 16u));
            const v128_t hi0 = wasm_v128_load(static_cast<const void*>(s + 32u));
            const v128_t hi1 = wasm_v128_load(static_cast<const void*>(s + 48u));
            wasm_v128_store(static_cast<void*>(d),
                             wasm_simd128_swizzle(wasm_i64x2_shuffle(lo0, hi0, 0, 2), shuf));
            wasm_v128_store(static_cast<void*>(d + 16u),
                             wasm_simd128_swizzle(wasm_i64x2_shuffle(lo0, hi0, 1, 3), shuf));
            wasm_v128_store(static_cast<void*>(d + 32u),
                             wasm_simd128_swizzle(wasm_i64x2_shuffle(lo1, hi1, 0, 2), shuf));
            wasm_v128_store(static_cast<void*>(d + 48u),
                             wasm_simd128_swizzle(wasm_i64x2_shuffle(lo1, hi1, 1, 3), shuf));
        }
    }

    static void sfence() noexcept {
        ((void)0);
    }

    CHEETAH_NOINLINE static void xor_buf(uint8_t* __restrict dst,
                                          const uint8_t* __restrict src,
                                          size_t nbytes) noexcept {
        size_t i = 0;
        for (; i + 64u <= nbytes; i += 64u) {
            const v128_t s0 = wasm_v128_load(static_cast<const void*>(src + i));
            const v128_t s1 = wasm_v128_load(static_cast<const void*>(src + i + 16));
            const v128_t s2 = wasm_v128_load(static_cast<const void*>(src + i + 32));
            const v128_t s3 = wasm_v128_load(static_cast<const void*>(src + i + 48));
            const v128_t d0 = wasm_v128_load(static_cast<const void*>(dst + i));
            const v128_t d1 = wasm_v128_load(static_cast<const void*>(dst + i + 16));
            const v128_t d2 = wasm_v128_load(static_cast<const void*>(dst + i + 32));
            const v128_t d3 = wasm_v128_load(static_cast<const void*>(dst + i + 48));
            wasm_v128_store(static_cast<void*>(dst + i), wasm_v128_xor(d0, s0));
            wasm_v128_store(static_cast<void*>(dst + i + 16), wasm_v128_xor(d1, s1));
            wasm_v128_store(static_cast<void*>(dst + i + 32), wasm_v128_xor(d2, s2));
            wasm_v128_store(static_cast<void*>(dst + i + 48), wasm_v128_xor(d3, s3));
        }
        for (; i + 16u <= nbytes; i += 16u) {
            const v128_t s = wasm_v128_load(static_cast<const void*>(src + i));
            const v128_t d = wasm_v128_load(static_cast<const void*>(dst + i));
            wasm_v128_store(static_cast<void*>(dst + i), wasm_v128_xor(d, s));
        }
        for (; i < nbytes; ++i) {
            dst[i] = static_cast<uint8_t>(dst[i] ^ src[i]);
        }
    }

    CHEETAH_NOINLINE static void scale_buf(uint8_t* dst,
                                            const uint8_t* src,
                                            size_t nbytes,
                                            uint8_t c) noexcept {
        if (nbytes == 0u) return;
        if (c == 0u) {
            std::memset(dst, 0, nbytes);
            return;
        }
        if (c == 1u) {
            if (dst != src) std::memcpy(dst, src, nbytes);
            return;
        }
        const v128_t lo_tbl = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[c].lo));
        const v128_t hi_tbl = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[c].hi));
        [[maybe_unused]] const v128_t mask_0f = wasm_i8x16_splat(0x0F);
        size_t i = 0;
        for (; i + 32u <= nbytes; i += 32u) {
            const v128_t v0 = wasm_v128_load(static_cast<const void*>(src + i));
            const v128_t v1 = wasm_v128_load(static_cast<const void*>(src + i + 16));
            wasm_v128_store(static_cast<void*>(dst + i),
                             wasm_simd128_gf_mul_vec(v0, lo_tbl, hi_tbl, mask_0f));
            wasm_v128_store(static_cast<void*>(dst + i + 16),
                             wasm_simd128_gf_mul_vec(v1, lo_tbl, hi_tbl, mask_0f));
        }
        for (; i + 16u <= nbytes; i += 16u) {
            const v128_t v0 = wasm_v128_load(static_cast<const void*>(src + i));
            wasm_v128_store(static_cast<void*>(dst + i),
                             wasm_simd128_gf_mul_vec(v0, lo_tbl, hi_tbl, mask_0f));
        }
        for (; i < nbytes; ++i) {
            const uint8_t x = src[i];
            dst[i] = static_cast<uint8_t>(kNibblePairTbl.entry[c].lo[x & 0x0F] ^ kNibblePairTbl.entry[c].hi[x >> 4]);
        }
    }

    CHEETAH_NOINLINE static void scale_xor_buf(uint8_t* __restrict dst,
                                                const uint8_t* __restrict src,
                                                size_t nbytes,
                                                uint8_t c) noexcept {
        if (c == 0u) return;
        if (c == 1u) {
            xor_buf(dst, src, nbytes);
            return;
        }
        const v128_t lo_tbl = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[c].lo));
        const v128_t hi_tbl = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[c].hi));
        [[maybe_unused]] const v128_t mask_0f = wasm_i8x16_splat(0x0F);
        size_t i = 0;
        for (; i + 32u <= nbytes; i += 32u) {
            const v128_t s0 = wasm_v128_load(static_cast<const void*>(src + i));
            const v128_t s1 = wasm_v128_load(static_cast<const void*>(src + i + 16));
            const v128_t d0 = wasm_v128_load(static_cast<const void*>(dst + i));
            const v128_t d1 = wasm_v128_load(static_cast<const void*>(dst + i + 16));
            wasm_v128_store(static_cast<void*>(dst + i),
                             wasm_v128_xor(d0, wasm_simd128_gf_mul_vec(s0, lo_tbl, hi_tbl, mask_0f)));
            wasm_v128_store(static_cast<void*>(dst + i + 16),
                             wasm_v128_xor(d1, wasm_simd128_gf_mul_vec(s1, lo_tbl, hi_tbl, mask_0f)));
        }
        for (; i + 16u <= nbytes; i += 16u) {
            const v128_t s0 = wasm_v128_load(static_cast<const void*>(src + i));
            const v128_t d0 = wasm_v128_load(static_cast<const void*>(dst + i));
            wasm_v128_store(static_cast<void*>(dst + i),
                             wasm_v128_xor(d0, wasm_simd128_gf_mul_vec(s0, lo_tbl, hi_tbl, mask_0f)));
        }
        for (; i < nbytes; ++i) {
            const uint8_t x = src[i];
            dst[i] = static_cast<uint8_t>(
                dst[i] ^ kNibblePairTbl.entry[c].lo[x & 0x0F] ^ kNibblePairTbl.entry[c].hi[x >> 4]);
        }
    }

    CHEETAH_NOINLINE static void affine_inplace(uint8_t* __restrict buf,
                                                 uint64_t mat,
                                                 size_t nbytes) noexcept {
        if (mat == 0x0102040810204080ULL) return;
        alignas(16) uint8_t lo[16], hi[16];
        build_affine_nibble_tables(mat, lo, hi);
        const v128_t lo_tbl = wasm_v128_load(static_cast<const void*>(lo));
        const v128_t hi_tbl = wasm_v128_load(static_cast<const void*>(hi));
        [[maybe_unused]] const v128_t mask_0f = wasm_i8x16_splat(0x0F);
        size_t i = 0;
        for (; i + 32u <= nbytes; i += 32u) {
            const v128_t v0 = wasm_v128_load(static_cast<const void*>(buf + i));
            const v128_t v1 = wasm_v128_load(static_cast<const void*>(buf + i + 16));
            wasm_v128_store(static_cast<void*>(buf + i),
                             wasm_simd128_gf_mul_vec(v0, lo_tbl, hi_tbl, mask_0f));
            wasm_v128_store(static_cast<void*>(buf + i + 16),
                             wasm_simd128_gf_mul_vec(v1, lo_tbl, hi_tbl, mask_0f));
        }
        for (; i + 16u <= nbytes; i += 16u) {
            const v128_t v0 = wasm_v128_load(static_cast<const void*>(buf + i));
            wasm_v128_store(static_cast<void*>(buf + i),
                             wasm_simd128_gf_mul_vec(v0, lo_tbl, hi_tbl, mask_0f));
        }
        for (; i < nbytes; ++i) {
            const uint8_t x = buf[i];
            buf[i] = static_cast<uint8_t>(lo[x & 0x0F] ^ hi[x >> 4]);
        }
    }

    CHEETAH_NOINLINE static void gf8_r2_fwd(uint8_t* __restrict x,
                                             uint8_t* __restrict y,
                                             size_t nbytes,
                                             uint8_t w) noexcept {
        if (w == 0u) {
            xor_buf(y, x, nbytes);
            return;
        }
        if (w == 1u) {
            size_t i = 0;
            for (; i + 32u <= nbytes; i += 32u) {
                const v128_t a0 = wasm_v128_load(static_cast<const void*>(x + i));
                const v128_t b0 = wasm_v128_load(static_cast<const void*>(y + i));
                const v128_t a1 = wasm_v128_load(static_cast<const void*>(x + i + 16));
                const v128_t b1 = wasm_v128_load(static_cast<const void*>(y + i + 16));
                wasm_v128_store(static_cast<void*>(x + i), wasm_v128_xor(a0, b0));
                wasm_v128_store(static_cast<void*>(y + i), a0);
                wasm_v128_store(static_cast<void*>(x + i + 16), wasm_v128_xor(a1, b1));
                wasm_v128_store(static_cast<void*>(y + i + 16), a1);
            }
            for (; i + 16u <= nbytes; i += 16u) {
                const v128_t a0 = wasm_v128_load(static_cast<const void*>(x + i));
                const v128_t b0 = wasm_v128_load(static_cast<const void*>(y + i));
                wasm_v128_store(static_cast<void*>(x + i), wasm_v128_xor(a0, b0));
                wasm_v128_store(static_cast<void*>(y + i), a0);
            }
            for (; i < nbytes; ++i) {
                const uint8_t a = x[i];
                x[i] = static_cast<uint8_t>(a ^ y[i]);
                y[i] = a;
            }
            return;
        }
        const v128_t lo_tbl = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[w].lo));
        const v128_t hi_tbl = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[w].hi));
        [[maybe_unused]] const v128_t mask_0f = wasm_i8x16_splat(0x0F);
        size_t i = 0;
        for (; i + 32u <= nbytes; i += 32u) {
            const v128_t a0 = wasm_v128_load(static_cast<const void*>(x + i));
            const v128_t b0 = wasm_v128_load(static_cast<const void*>(y + i));
            const v128_t a1 = wasm_v128_load(static_cast<const void*>(x + i + 16));
            const v128_t b1 = wasm_v128_load(static_cast<const void*>(y + i + 16));
            const v128_t nx0 = wasm_v128_xor(a0, wasm_simd128_gf_mul_vec(b0, lo_tbl, hi_tbl, mask_0f));
            const v128_t nx1 = wasm_v128_xor(a1, wasm_simd128_gf_mul_vec(b1, lo_tbl, hi_tbl, mask_0f));
            wasm_v128_store(static_cast<void*>(x + i), nx0);
            wasm_v128_store(static_cast<void*>(y + i), wasm_v128_xor(nx0, b0));
            wasm_v128_store(static_cast<void*>(x + i + 16), nx1);
            wasm_v128_store(static_cast<void*>(y + i + 16), wasm_v128_xor(nx1, b1));
        }
        for (; i + 16u <= nbytes; i += 16u) {
            const v128_t a0 = wasm_v128_load(static_cast<const void*>(x + i));
            const v128_t b0 = wasm_v128_load(static_cast<const void*>(y + i));
            const v128_t nx0 = wasm_v128_xor(a0, wasm_simd128_gf_mul_vec(b0, lo_tbl, hi_tbl, mask_0f));
            wasm_v128_store(static_cast<void*>(x + i), nx0);
            wasm_v128_store(static_cast<void*>(y + i), wasm_v128_xor(nx0, b0));
        }
        for (; i < nbytes; ++i) {
            const uint8_t a = x[i];
            const uint8_t b = y[i];
            const uint8_t nx = static_cast<uint8_t>(
                a ^ kNibblePairTbl.entry[w].lo[b & 0x0F] ^ kNibblePairTbl.entry[w].hi[b >> 4]);
            x[i] = nx;
            y[i] = static_cast<uint8_t>(nx ^ b);
        }
    }

    CHEETAH_NOINLINE static void gf8_r2_inv(uint8_t* __restrict x,
                                             uint8_t* __restrict y,
                                             size_t nbytes,
                                             uint8_t w) noexcept {
        if (w == 0u) {
            xor_buf(y, x, nbytes);
            return;
        }
        if (w == 1u) {
            size_t i = 0;
            for (; i + 32u <= nbytes; i += 32u) {
                const v128_t a0 = wasm_v128_load(static_cast<const void*>(x + i));
                const v128_t b0 = wasm_v128_load(static_cast<const void*>(y + i));
                const v128_t a1 = wasm_v128_load(static_cast<const void*>(x + i + 16));
                const v128_t b1 = wasm_v128_load(static_cast<const void*>(y + i + 16));
                wasm_v128_store(static_cast<void*>(x + i), b0);
                wasm_v128_store(static_cast<void*>(y + i), wasm_v128_xor(a0, b0));
                wasm_v128_store(static_cast<void*>(x + i + 16), b1);
                wasm_v128_store(static_cast<void*>(y + i + 16), wasm_v128_xor(a1, b1));
            }
            for (; i + 16u <= nbytes; i += 16u) {
                const v128_t a0 = wasm_v128_load(static_cast<const void*>(x + i));
                const v128_t b0 = wasm_v128_load(static_cast<const void*>(y + i));
                wasm_v128_store(static_cast<void*>(x + i), b0);
                wasm_v128_store(static_cast<void*>(y + i), wasm_v128_xor(a0, b0));
            }
            for (; i < nbytes; ++i) {
                const uint8_t a = x[i];
                const uint8_t b = y[i];
                x[i] = b;
                y[i] = static_cast<uint8_t>(a ^ b);
            }
            return;
        }
        const v128_t lo_tbl = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[w].lo));
        const v128_t hi_tbl = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[w].hi));
        [[maybe_unused]] const v128_t mask_0f = wasm_i8x16_splat(0x0F);
        size_t i = 0;
        for (; i + 32u <= nbytes; i += 32u) {
            const v128_t a0 = wasm_v128_load(static_cast<const void*>(x + i));
            const v128_t b0 = wasm_v128_load(static_cast<const void*>(y + i));
            const v128_t a1 = wasm_v128_load(static_cast<const void*>(x + i + 16));
            const v128_t b1 = wasm_v128_load(static_cast<const void*>(y + i + 16));
            const v128_t ny0 = wasm_v128_xor(a0, b0);
            const v128_t ny1 = wasm_v128_xor(a1, b1);
            wasm_v128_store(static_cast<void*>(y + i), ny0);
            wasm_v128_store(static_cast<void*>(x + i),
                             wasm_v128_xor(a0, wasm_simd128_gf_mul_vec(ny0, lo_tbl, hi_tbl, mask_0f)));
            wasm_v128_store(static_cast<void*>(y + i + 16), ny1);
            wasm_v128_store(static_cast<void*>(x + i + 16),
                             wasm_v128_xor(a1, wasm_simd128_gf_mul_vec(ny1, lo_tbl, hi_tbl, mask_0f)));
        }
        for (; i + 16u <= nbytes; i += 16u) {
            const v128_t a0 = wasm_v128_load(static_cast<const void*>(x + i));
            const v128_t b0 = wasm_v128_load(static_cast<const void*>(y + i));
            const v128_t ny0 = wasm_v128_xor(a0, b0);
            wasm_v128_store(static_cast<void*>(y + i), ny0);
            wasm_v128_store(static_cast<void*>(x + i),
                             wasm_v128_xor(a0, wasm_simd128_gf_mul_vec(ny0, lo_tbl, hi_tbl, mask_0f)));
        }
        for (; i < nbytes; ++i) {
            const uint8_t a = x[i];
            const uint8_t ny = static_cast<uint8_t>(a ^ y[i]);
            y[i] = ny;
            x[i] = static_cast<uint8_t>(
                a ^ kNibblePairTbl.entry[w].lo[ny & 0x0F] ^ kNibblePairTbl.entry[w].hi[ny >> 4]);
        }
    }

    CHEETAH_NOINLINE_NOVEC static void gf8_r4_fwd_tail(
        uint8_t* __restrict p0, uint8_t* __restrict p1,
        uint8_t* __restrict p2, uint8_t* __restrict p3,
        size_t i, size_t nbytes,
        uint8_t tw02, uint8_t tw01, uint8_t tw23) noexcept {
        const uint8_t* lo02 = kNibblePairTbl.entry[tw02].lo;
        const uint8_t* hi02 = kNibblePairTbl.entry[tw02].hi;
        const uint8_t* lo01 = kNibblePairTbl.entry[tw01].lo;
        const uint8_t* hi01 = kNibblePairTbl.entry[tw01].hi;
        const uint8_t* lo23 = kNibblePairTbl.entry[tw23].lo;
        const uint8_t* hi23 = kNibblePairTbl.entry[tw23].hi;
#if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
        for (; i < nbytes; ++i) {
            uint8_t a0 = p0[i], a1 = p1[i], a2 = p2[i], a3 = p3[i];
            if (tw02 != 0u) {
                a0 = static_cast<uint8_t>(a0 ^ lo02[a2 & 0x0F] ^ hi02[a2 >> 4]);
                a1 = static_cast<uint8_t>(a1 ^ lo02[a3 & 0x0F] ^ hi02[a3 >> 4]);
            }
            a2 = static_cast<uint8_t>(a2 ^ a0);
            a3 = static_cast<uint8_t>(a3 ^ a1);
            if (tw01 != 0u) a0 = static_cast<uint8_t>(a0 ^ lo01[a1 & 0x0F] ^ hi01[a1 >> 4]);
            a1 = static_cast<uint8_t>(a1 ^ a0);
            if (tw23 != 0u) a2 = static_cast<uint8_t>(a2 ^ lo23[a3 & 0x0F] ^ hi23[a3 >> 4]);
            a3 = static_cast<uint8_t>(a3 ^ a2);
            p0[i] = a0; p1[i] = a1; p2[i] = a2; p3[i] = a3;
        }
    }

    CHEETAH_NOINLINE_NOVEC static void gf8_r4_inv_tail(
        uint8_t* __restrict p0, uint8_t* __restrict p1,
        uint8_t* __restrict p2, uint8_t* __restrict p3,
        size_t i, size_t nbytes,
        uint8_t tw02, uint8_t tw01, uint8_t tw23) noexcept {
        const uint8_t* lo02 = kNibblePairTbl.entry[tw02].lo;
        const uint8_t* hi02 = kNibblePairTbl.entry[tw02].hi;
        const uint8_t* lo01 = kNibblePairTbl.entry[tw01].lo;
        const uint8_t* hi01 = kNibblePairTbl.entry[tw01].hi;
        const uint8_t* lo23 = kNibblePairTbl.entry[tw23].lo;
        const uint8_t* hi23 = kNibblePairTbl.entry[tw23].hi;
#if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
        for (; i < nbytes; ++i) {
            uint8_t a0 = p0[i], a1 = p1[i], a2 = p2[i], a3 = p3[i];
            a1 = static_cast<uint8_t>(a1 ^ a0);
            if (tw01 != 0u) a0 = static_cast<uint8_t>(a0 ^ lo01[a1 & 0x0F] ^ hi01[a1 >> 4]);
            a3 = static_cast<uint8_t>(a3 ^ a2);
            if (tw23 != 0u) a2 = static_cast<uint8_t>(a2 ^ lo23[a3 & 0x0F] ^ hi23[a3 >> 4]);
            a2 = static_cast<uint8_t>(a2 ^ a0);
            a3 = static_cast<uint8_t>(a3 ^ a1);
            if (tw02 != 0u) {
                a0 = static_cast<uint8_t>(a0 ^ lo02[a2 & 0x0F] ^ hi02[a2 >> 4]);
                a1 = static_cast<uint8_t>(a1 ^ lo02[a3 & 0x0F] ^ hi02[a3 >> 4]);
            }
            p0[i] = a0; p1[i] = a1; p2[i] = a2; p3[i] = a3;
        }
    }

    template <bool Z02, bool Z01>
    CHEETAH_NOINLINE static void gf8_r4_fwd_t(uint8_t* __restrict p0,
                                              uint8_t* __restrict p1,
                                              uint8_t* __restrict p2,
                                              uint8_t* __restrict p3,
                                              size_t nbytes,
                                              uint8_t tw02,
                                              uint8_t tw01,
                                              uint8_t tw23) noexcept {
        [[maybe_unused]] const v128_t lo02 = Z02 ? wasm_i8x16_splat(0) : wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[tw02].lo));
        [[maybe_unused]] const v128_t hi02 = Z02 ? wasm_i8x16_splat(0) : wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[tw02].hi));
        [[maybe_unused]] const v128_t lo01 = Z01 ? wasm_i8x16_splat(0) : wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[tw01].lo));
        [[maybe_unused]] const v128_t hi01 = Z01 ? wasm_i8x16_splat(0) : wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[tw01].hi));
        const v128_t lo23 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[tw23].lo));
        const v128_t hi23 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[tw23].hi));
        const v128_t mask_0f = wasm_i8x16_splat(0x0F);
        size_t i = 0u;
        for (; i + 16u <= nbytes; i += 16u) {
            v128_t a0 = wasm_v128_load(static_cast<const void*>(p0 + i));
            v128_t a1 = wasm_v128_load(static_cast<const void*>(p1 + i));
            v128_t a2 = wasm_v128_load(static_cast<const void*>(p2 + i));
            v128_t a3 = wasm_v128_load(static_cast<const void*>(p3 + i));
            if constexpr (!Z02) {
                a0 = wasm_v128_xor(a0, wasm_simd128_gf_mul_vec(a2, lo02, hi02, mask_0f));
                a1 = wasm_v128_xor(a1, wasm_simd128_gf_mul_vec(a3, lo02, hi02, mask_0f));
            }
            a2 = wasm_v128_xor(a2, a0);
            a3 = wasm_v128_xor(a3, a1);
            if constexpr (!Z01) {
                a0 = wasm_v128_xor(a0, wasm_simd128_gf_mul_vec(a1, lo01, hi01, mask_0f));
            }
            a1 = wasm_v128_xor(a1, a0);
            a2 = wasm_v128_xor(a2, wasm_simd128_gf_mul_vec(a3, lo23, hi23, mask_0f));
            a3 = wasm_v128_xor(a3, a2);
            wasm_v128_store(static_cast<void*>(p0 + i), a0);
            wasm_v128_store(static_cast<void*>(p1 + i), a1);
            wasm_v128_store(static_cast<void*>(p2 + i), a2);
            wasm_v128_store(static_cast<void*>(p3 + i), a3);
        }
        if (i < nbytes) gf8_r4_fwd_tail(p0, p1, p2, p3, i, nbytes, tw02, tw01, tw23);
    }

    template <bool Z02, bool Z01>
    CHEETAH_NOINLINE static void gf8_r4_inv_t(uint8_t* __restrict p0,
                                              uint8_t* __restrict p1,
                                              uint8_t* __restrict p2,
                                              uint8_t* __restrict p3,
                                              size_t nbytes,
                                              uint8_t tw02,
                                              uint8_t tw01,
                                              uint8_t tw23) noexcept {
        [[maybe_unused]] const v128_t lo02 = Z02 ? wasm_i8x16_splat(0) : wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[tw02].lo));
        [[maybe_unused]] const v128_t hi02 = Z02 ? wasm_i8x16_splat(0) : wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[tw02].hi));
        [[maybe_unused]] const v128_t lo01 = Z01 ? wasm_i8x16_splat(0) : wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[tw01].lo));
        [[maybe_unused]] const v128_t hi01 = Z01 ? wasm_i8x16_splat(0) : wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[tw01].hi));
        const v128_t lo23 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[tw23].lo));
        const v128_t hi23 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[tw23].hi));
        const v128_t mask_0f = wasm_i8x16_splat(0x0F);
        size_t i = 0u;
        for (; i + 16u <= nbytes; i += 16u) {
            v128_t a0 = wasm_v128_load(static_cast<const void*>(p0 + i));
            v128_t a1 = wasm_v128_load(static_cast<const void*>(p1 + i));
            v128_t a2 = wasm_v128_load(static_cast<const void*>(p2 + i));
            v128_t a3 = wasm_v128_load(static_cast<const void*>(p3 + i));
            a1 = wasm_v128_xor(a1, a0);
            if constexpr (!Z01) {
                a0 = wasm_v128_xor(a0, wasm_simd128_gf_mul_vec(a1, lo01, hi01, mask_0f));
            }
            a3 = wasm_v128_xor(a3, a2);
            a2 = wasm_v128_xor(a2, wasm_simd128_gf_mul_vec(a3, lo23, hi23, mask_0f));
            a2 = wasm_v128_xor(a2, a0);
            a3 = wasm_v128_xor(a3, a1);
            if constexpr (!Z02) {
                a0 = wasm_v128_xor(a0, wasm_simd128_gf_mul_vec(a2, lo02, hi02, mask_0f));
                a1 = wasm_v128_xor(a1, wasm_simd128_gf_mul_vec(a3, lo02, hi02, mask_0f));
            }
            wasm_v128_store(static_cast<void*>(p0 + i), a0);
            wasm_v128_store(static_cast<void*>(p1 + i), a1);
            wasm_v128_store(static_cast<void*>(p2 + i), a2);
            wasm_v128_store(static_cast<void*>(p3 + i), a3);
        }
        if (i < nbytes) gf8_r4_inv_tail(p0, p1, p2, p3, i, nbytes, tw02, tw01, tw23);
    }

    static void gf8_r4_fwd(uint8_t* __restrict p0,
                           uint8_t* __restrict p1,
                           uint8_t* __restrict p2,
                           uint8_t* __restrict p3,
                           size_t nbytes,
                           uint8_t tw02,
                           uint8_t tw01,
                           uint8_t tw23) noexcept {
        if (tw02 == 0u) {
            if (tw01 == 0u) gf8_r4_fwd_t<true, true>(p0, p1, p2, p3, nbytes, 0u, 0u, tw23);
            else gf8_r4_fwd_t<true, false>(p0, p1, p2, p3, nbytes, 0u, tw01, tw23);
        } else {
            if (tw01 == 0u) gf8_r4_fwd_t<false, true>(p0, p1, p2, p3, nbytes, tw02, 0u, tw23);
            else gf8_r4_fwd_t<false, false>(p0, p1, p2, p3, nbytes, tw02, tw01, tw23);
        }
    }

    static void gf8_r4_inv(uint8_t* __restrict p0,
                           uint8_t* __restrict p1,
                           uint8_t* __restrict p2,
                           uint8_t* __restrict p3,
                           size_t nbytes,
                           uint8_t tw02,
                           uint8_t tw01,
                           uint8_t tw23) noexcept {
        if (tw02 == 0u) {
            if (tw01 == 0u) gf8_r4_inv_t<true, true>(p0, p1, p2, p3, nbytes, 0u, 0u, tw23);
            else gf8_r4_inv_t<true, false>(p0, p1, p2, p3, nbytes, 0u, tw01, tw23);
        } else {
            if (tw01 == 0u) gf8_r4_inv_t<false, true>(p0, p1, p2, p3, nbytes, tw02, 0u, tw23);
            else gf8_r4_inv_t<false, false>(p0, p1, p2, p3, nbytes, tw02, tw01, tw23);
        }
    }

    template <bool Z02, bool Z01>
    CHEETAH_NOINLINE static void gf8_r4_fwd_batch_t(uint8_t* base, uint32_t quarter,
                                                    size_t row_stride, size_t nbytes,
                                                    uint8_t tw02, uint8_t tw01, uint8_t tw23) noexcept {
        [[maybe_unused]] const v128_t lo02 = Z02 ? wasm_i8x16_splat(0) : wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[tw02].lo));
        [[maybe_unused]] const v128_t hi02 = Z02 ? wasm_i8x16_splat(0) : wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[tw02].hi));
        [[maybe_unused]] const v128_t lo01 = Z01 ? wasm_i8x16_splat(0) : wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[tw01].lo));
        [[maybe_unused]] const v128_t hi01 = Z01 ? wasm_i8x16_splat(0) : wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[tw01].hi));
        const v128_t lo23 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[tw23].lo));
        const v128_t hi23 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[tw23].hi));
        const v128_t mask_0f = wasm_i8x16_splat(0x0F);
        const size_t q_step = static_cast<size_t>(quarter) * row_stride;
        const size_t vec_end = nbytes & ~size_t{15u};
        if (vec_end > 0u) {
            for (uint32_t r = 0u; r < quarter; ++r) {
                uint8_t* row_base = base + static_cast<size_t>(r) * row_stride;
                uint8_t* p0 = row_base;
                uint8_t* p1 = row_base + q_step;
                uint8_t* p2 = row_base + 2u * q_step;
                uint8_t* p3 = row_base + 3u * q_step;
                for (size_t i = 0u; i < vec_end; i += 16u) {
                    v128_t a0 = wasm_v128_load(static_cast<const void*>(p0 + i));
                    v128_t a1 = wasm_v128_load(static_cast<const void*>(p1 + i));
                    v128_t a2 = wasm_v128_load(static_cast<const void*>(p2 + i));
                    v128_t a3 = wasm_v128_load(static_cast<const void*>(p3 + i));
                    if constexpr (!Z02) {
                        a0 = wasm_v128_xor(a0, wasm_simd128_gf_mul_vec(a2, lo02, hi02, mask_0f));
                        a1 = wasm_v128_xor(a1, wasm_simd128_gf_mul_vec(a3, lo02, hi02, mask_0f));
                    }
                    a2 = wasm_v128_xor(a2, a0);
                    a3 = wasm_v128_xor(a3, a1);
                    if constexpr (!Z01) {
                        a0 = wasm_v128_xor(a0, wasm_simd128_gf_mul_vec(a1, lo01, hi01, mask_0f));
                    }
                    a1 = wasm_v128_xor(a1, a0);
                    a2 = wasm_v128_xor(a2, wasm_simd128_gf_mul_vec(a3, lo23, hi23, mask_0f));
                    a3 = wasm_v128_xor(a3, a2);
                    wasm_v128_store(static_cast<void*>(p0 + i), a0);
                    wasm_v128_store(static_cast<void*>(p1 + i), a1);
                    wasm_v128_store(static_cast<void*>(p2 + i), a2);
                    wasm_v128_store(static_cast<void*>(p3 + i), a3);
                }
            }
        }
        if (vec_end < nbytes) {
            for (uint32_t r = 0u; r < quarter; ++r) {
                uint8_t* row_base = base + static_cast<size_t>(r) * row_stride;
                gf8_r4_fwd_tail(row_base, row_base + q_step,
                                row_base + 2u * q_step, row_base + 3u * q_step,
                                vec_end, nbytes, tw02, tw01, tw23);
            }
        }
    }

    template <bool Z02, bool Z01>
    CHEETAH_NOINLINE static void gf8_r4_inv_batch_t(uint8_t* base, uint32_t quarter,
                                                    size_t row_stride, size_t nbytes,
                                                    uint8_t tw02, uint8_t tw01, uint8_t tw23) noexcept {
        [[maybe_unused]] const v128_t lo02 = Z02 ? wasm_i8x16_splat(0) : wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[tw02].lo));
        [[maybe_unused]] const v128_t hi02 = Z02 ? wasm_i8x16_splat(0) : wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[tw02].hi));
        [[maybe_unused]] const v128_t lo01 = Z01 ? wasm_i8x16_splat(0) : wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[tw01].lo));
        [[maybe_unused]] const v128_t hi01 = Z01 ? wasm_i8x16_splat(0) : wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[tw01].hi));
        const v128_t lo23 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[tw23].lo));
        const v128_t hi23 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[tw23].hi));
        const v128_t mask_0f = wasm_i8x16_splat(0x0F);
        const size_t q_step = static_cast<size_t>(quarter) * row_stride;
        const size_t vec_end = nbytes & ~size_t{15u};
        if (vec_end > 0u) {
            for (uint32_t r = 0u; r < quarter; ++r) {
                uint8_t* row_base = base + static_cast<size_t>(r) * row_stride;
                uint8_t* p0 = row_base;
                uint8_t* p1 = row_base + q_step;
                uint8_t* p2 = row_base + 2u * q_step;
                uint8_t* p3 = row_base + 3u * q_step;
                for (size_t i = 0u; i < vec_end; i += 16u) {
                    v128_t a0 = wasm_v128_load(static_cast<const void*>(p0 + i));
                    v128_t a1 = wasm_v128_load(static_cast<const void*>(p1 + i));
                    v128_t a2 = wasm_v128_load(static_cast<const void*>(p2 + i));
                    v128_t a3 = wasm_v128_load(static_cast<const void*>(p3 + i));
                    a1 = wasm_v128_xor(a1, a0);
                    if constexpr (!Z01) {
                        a0 = wasm_v128_xor(a0, wasm_simd128_gf_mul_vec(a1, lo01, hi01, mask_0f));
                    }
                    a3 = wasm_v128_xor(a3, a2);
                    a2 = wasm_v128_xor(a2, wasm_simd128_gf_mul_vec(a3, lo23, hi23, mask_0f));
                    a2 = wasm_v128_xor(a2, a0);
                    a3 = wasm_v128_xor(a3, a1);
                    if constexpr (!Z02) {
                        a0 = wasm_v128_xor(a0, wasm_simd128_gf_mul_vec(a2, lo02, hi02, mask_0f));
                        a1 = wasm_v128_xor(a1, wasm_simd128_gf_mul_vec(a3, lo02, hi02, mask_0f));
                    }
                    wasm_v128_store(static_cast<void*>(p0 + i), a0);
                    wasm_v128_store(static_cast<void*>(p1 + i), a1);
                    wasm_v128_store(static_cast<void*>(p2 + i), a2);
                    wasm_v128_store(static_cast<void*>(p3 + i), a3);
                }
            }
        }
        if (vec_end < nbytes) {
            for (uint32_t r = 0u; r < quarter; ++r) {
                uint8_t* row_base = base + static_cast<size_t>(r) * row_stride;
                gf8_r4_inv_tail(row_base, row_base + q_step,
                                row_base + 2u * q_step, row_base + 3u * q_step,
                                vec_end, nbytes, tw02, tw01, tw23);
            }
        }
    }

    static void gf8_r4_fwd_batch(uint8_t* base, uint32_t quarter,
                                 size_t row_stride, size_t nbytes,
                                 uint8_t tw02, uint8_t tw01, uint8_t tw23) noexcept {
        if (tw02 == 0u) {
            if (tw01 == 0u) gf8_r4_fwd_batch_t<true, true>(base, quarter, row_stride, nbytes, 0u, 0u, tw23);
            else gf8_r4_fwd_batch_t<true, false>(base, quarter, row_stride, nbytes, 0u, tw01, tw23);
        } else {
            if (tw01 == 0u) gf8_r4_fwd_batch_t<false, true>(base, quarter, row_stride, nbytes, tw02, 0u, tw23);
            else gf8_r4_fwd_batch_t<false, false>(base, quarter, row_stride, nbytes, tw02, tw01, tw23);
        }
    }

    static void gf8_r4_inv_batch(uint8_t* base, uint32_t quarter,
                                 size_t row_stride, size_t nbytes,
                                 uint8_t tw02, uint8_t tw01, uint8_t tw23) noexcept {
        if (tw02 == 0u) {
            if (tw01 == 0u) gf8_r4_inv_batch_t<true, true>(base, quarter, row_stride, nbytes, 0u, 0u, tw23);
            else gf8_r4_inv_batch_t<true, false>(base, quarter, row_stride, nbytes, 0u, tw01, tw23);
        } else {
            if (tw01 == 0u) gf8_r4_inv_batch_t<false, true>(base, quarter, row_stride, nbytes, tw02, 0u, tw23);
            else gf8_r4_inv_batch_t<false, false>(base, quarter, row_stride, nbytes, tw02, tw01, tw23);
        }
    }

    template <int Rows, bool Row0Ones>
    CHEETAH_NOINLINE static void gf8_matmul_4out_t(uint8_t* const* __restrict dsts,
                                                   const uint8_t* const* __restrict srcs,
                                                   uint32_t num_src,
                                                   const uint8_t* __restrict row_major_mat,
                                                   bool col0_is_ones,
                                                   size_t offset,
                                                   size_t len) noexcept {
        [[maybe_unused]] const v128_t mask_0f = wasm_i8x16_splat(0x0F);
        const uint32_t j_start = col0_is_ones ? 1u : 0u;
        size_t pos = 0;
        for (; pos + 16u <= len; pos += 16u) {
            const size_t cur = offset + pos;
            v128_t acc[Rows];
            if (col0_is_ones) {
                const v128_t s0 = wasm_v128_load(static_cast<const void*>(srcs[0] + cur));
                for (int r = 0; r < Rows; ++r) acc[r] = s0;
            } else {
                for (int r = 0; r < Rows; ++r) acc[r] = wasm_i8x16_splat(0);
            }
            for (uint32_t j = j_start; j < num_src; ++j) {
                const v128_t x = wasm_v128_load(static_cast<const void*>(srcs[j] + cur));
                if constexpr (Row0Ones) {
                    acc[0] = wasm_v128_xor(acc[0], x);
                }
                if constexpr (!Row0Ones || Rows > 1) {
                    const v128_t lo_nib = wasm_v128_and(x, mask_0f);
                    const v128_t hi_nib = wasm_u8x16_shr(x, 4);
                    for (int r = (Row0Ones ? 1 : 0); r < Rows; ++r) {
                        const uint8_t c = row_major_mat[static_cast<size_t>(r) * num_src + j];
                        const v128_t lo_tbl = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[c].lo));
                        const v128_t hi_tbl = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[c].hi));
                        const v128_t prod = wasm_v128_xor(
                            wasm_simd128_swizzle(lo_tbl, lo_nib),
                            wasm_simd128_swizzle(hi_tbl, hi_nib));
                        acc[r] = wasm_v128_xor(acc[r], prod);
                    }
                }
            }
            for (int r = 0; r < Rows; ++r) {
                wasm_v128_store(static_cast<void*>(dsts[r] + cur), acc[r]);
            }
        }
        for (; pos < len; ++pos) {
            const size_t cur = offset + pos;
            uint8_t acc[Rows];
            const uint8_t init_v = col0_is_ones ? srcs[0][cur] : uint8_t{0};
            for (int r = 0; r < Rows; ++r) acc[r] = init_v;
            for (uint32_t j = j_start; j < num_src; ++j) {
                const uint8_t x = srcs[j][cur];
                if constexpr (Row0Ones) acc[0] = static_cast<uint8_t>(acc[0] ^ x);
                if constexpr (!Row0Ones || Rows > 1) {
                    const uint8_t lo_n = static_cast<uint8_t>(x & 0x0F);
                    const uint8_t hi_n = static_cast<uint8_t>(x >> 4);
                    for (int r = (Row0Ones ? 1 : 0); r < Rows; ++r) {
                        const uint8_t c = row_major_mat[static_cast<size_t>(r) * num_src + j];
                        acc[r] = static_cast<uint8_t>(
                            acc[r] ^ kNibblePairTbl.entry[c].lo[lo_n] ^ kNibblePairTbl.entry[c].hi[hi_n]);
                    }
                }
            }
            for (int r = 0; r < Rows; ++r) dsts[r][cur] = acc[r];
        }
        (void)row_major_mat;
    }

    static void gf8_matmul_4out(uint8_t* const* __restrict dsts,
                                uint32_t num_dst,
                                const uint8_t* const* __restrict srcs,
                                uint32_t num_src,
                                const uint8_t* __restrict row_major_mat,
                                bool row0_is_ones,
                                bool col0_is_ones,
                                size_t offset,
                                size_t len) noexcept {
        if (num_dst == 0u || len == 0u) return;
        if (num_src == 0u) {
            for (uint32_t r = 0; r < num_dst; ++r) std::memset(dsts[r] + offset, 0, len);
            return;
        }
        for (uint32_t r0 = 0; r0 < num_dst; r0 += 4u) {
            const uint32_t rcnt = (num_dst - r0 >= 4u) ? 4u : (num_dst - r0);
            const bool blk_row0 = row0_is_ones && (r0 == 0u);
            uint8_t* const* d = dsts + r0;
            const uint8_t* m = row_major_mat + static_cast<size_t>(r0) * num_src;
            if (blk_row0) {
                switch (rcnt) {
                    case 4: gf8_matmul_4out_t<4, true>(d, srcs, num_src, m, col0_is_ones, offset, len); break;
                    case 3: gf8_matmul_4out_t<3, true>(d, srcs, num_src, m, col0_is_ones, offset, len); break;
                    case 2: gf8_matmul_4out_t<2, true>(d, srcs, num_src, m, col0_is_ones, offset, len); break;
                    case 1: gf8_matmul_4out_t<1, true>(d, srcs, num_src, m, col0_is_ones, offset, len); break;
                    default: break;
                }
            } else {
                switch (rcnt) {
                    case 4: gf8_matmul_4out_t<4, false>(d, srcs, num_src, m, col0_is_ones, offset, len); break;
                    case 3: gf8_matmul_4out_t<3, false>(d, srcs, num_src, m, col0_is_ones, offset, len); break;
                    case 2: gf8_matmul_4out_t<2, false>(d, srcs, num_src, m, col0_is_ones, offset, len); break;
                    case 1: gf8_matmul_4out_t<1, false>(d, srcs, num_src, m, col0_is_ones, offset, len); break;
                    default: break;
                }
            }
        }
    }

    CHEETAH_NOINLINE static void tower_scale_planar_general(uint8_t* dst, const uint8_t* src,
                                                             uint8_t k0, uint8_t k1, uint8_t k2,
                                                             size_t bytes) noexcept {
        const v128_t lo0 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k0].lo));
        const v128_t hi0 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k0].hi));
        const v128_t lo1 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k1].lo));
        const v128_t hi1 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k1].hi));
        const v128_t lo2 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k2].lo));
        const v128_t hi2 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k2].hi));
        [[maybe_unused]] const v128_t mask_0f = wasm_i8x16_splat(0x0F);
        for (size_t off = 0; off + 64u <= bytes; off += 64u) {
            for (size_t lane = 0; lane < 32u; lane += 16u) {
                const v128_t a0 = wasm_v128_load(static_cast<const void*>(src + off + lane));
                const v128_t lo_a = wasm_v128_and(a0, mask_0f);
                const v128_t hi_a = wasm_u8x16_shr(a0, 4);
                const v128_t p0 = wasm_v128_xor(wasm_simd128_swizzle(lo0, lo_a),
                                                 wasm_simd128_swizzle(hi0, hi_a));
                const v128_t a1 = wasm_v128_load(static_cast<const void*>(src + off + 32u + lane));
                const v128_t lo_b = wasm_v128_and(a1, mask_0f);
                const v128_t hi_b = wasm_u8x16_shr(a1, 4);
                const v128_t p1 = wasm_v128_xor(wasm_simd128_swizzle(lo1, lo_b),
                                                 wasm_simd128_swizzle(hi1, hi_b));
                wasm_v128_store(static_cast<void*>(dst + off + lane), wasm_v128_xor(p0, p1));
                const v128_t lo_s = wasm_v128_xor(lo_a, lo_b);
                const v128_t hi_s = wasm_v128_xor(hi_a, hi_b);
                const v128_t p2 = wasm_v128_xor(wasm_simd128_swizzle(lo2, lo_s),
                                                 wasm_simd128_swizzle(hi2, hi_s));
                wasm_v128_store(static_cast<void*>(dst + off + 32u + lane), wasm_v128_xor(p0, p2));
            }
        }
    }

    CHEETAH_NOINLINE static void tower_scale_xor_planar_general(uint8_t* __restrict dst,
                                                                 const uint8_t* __restrict src,
                                                                 uint8_t k0, uint8_t k1, uint8_t k2,
                                                                 size_t bytes) noexcept {
        const v128_t lo0 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k0].lo));
        const v128_t hi0 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k0].hi));
        const v128_t lo1 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k1].lo));
        const v128_t hi1 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k1].hi));
        const v128_t lo2 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k2].lo));
        const v128_t hi2 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k2].hi));
        [[maybe_unused]] const v128_t mask_0f = wasm_i8x16_splat(0x0F);
        for (size_t off = 0; off + 64u <= bytes; off += 64u) {
            for (size_t lane = 0; lane < 32u; lane += 16u) {
                const v128_t a0 = wasm_v128_load(static_cast<const void*>(src + off + lane));
                const v128_t lo_a = wasm_v128_and(a0, mask_0f);
                const v128_t hi_a = wasm_u8x16_shr(a0, 4);
                const v128_t p0 = wasm_v128_xor(wasm_simd128_swizzle(lo0, lo_a),
                                                 wasm_simd128_swizzle(hi0, hi_a));
                const v128_t a1 = wasm_v128_load(static_cast<const void*>(src + off + 32u + lane));
                const v128_t lo_b = wasm_v128_and(a1, mask_0f);
                const v128_t hi_b = wasm_u8x16_shr(a1, 4);
                const v128_t p1 = wasm_v128_xor(wasm_simd128_swizzle(lo1, lo_b),
                                                 wasm_simd128_swizzle(hi1, hi_b));
                const v128_t d0 = wasm_v128_load(static_cast<const void*>(dst + off + lane));
                wasm_v128_store(static_cast<void*>(dst + off + lane),
                                 wasm_v128_xor(d0, wasm_v128_xor(p0, p1)));
                const v128_t lo_s = wasm_v128_xor(lo_a, lo_b);
                const v128_t hi_s = wasm_v128_xor(hi_a, hi_b);
                const v128_t p2 = wasm_v128_xor(wasm_simd128_swizzle(lo2, lo_s),
                                                 wasm_simd128_swizzle(hi2, hi_s));
                const v128_t d1 = wasm_v128_load(static_cast<const void*>(dst + off + 32u + lane));
                wasm_v128_store(static_cast<void*>(dst + off + 32u + lane),
                                 wasm_v128_xor(d1, wasm_v128_xor(p0, p2)));
            }
        }
    }

    static CHEETAH_FORCE_INLINE void wasm_simd128_tower_r2_fwd_step16(
        uint8_t* __restrict x, uint8_t* __restrict y, size_t off, size_t lane,
        v128_t lo0, v128_t hi0, v128_t lo1, v128_t hi1,
        v128_t lo2, v128_t hi2, v128_t mask_0f) noexcept {
        const v128_t y0 = wasm_v128_load(static_cast<const void*>(y + off + lane));
        const v128_t lo_a = wasm_v128_and(y0, mask_0f);
        const v128_t hi_a = wasm_u8x16_shr(y0, 4);
        const v128_t p0 = wasm_v128_xor(wasm_simd128_swizzle(lo0, lo_a),
                                         wasm_simd128_swizzle(hi0, hi_a));
        const v128_t y1 = wasm_v128_load(static_cast<const void*>(y + off + 32u + lane));
        const v128_t lo_b = wasm_v128_and(y1, mask_0f);
        const v128_t p1_lo = wasm_simd128_swizzle(lo1, lo_b);
        const v128_t lo_s = wasm_v128_xor(lo_a, lo_b);
        const v128_t hi_b = wasm_u8x16_shr(y1, 4);
        const v128_t p1 = wasm_v128_xor(p1_lo, wasm_simd128_swizzle(hi1, hi_b));
        const v128_t hi_s = wasm_v128_xor(hi_a, hi_b);
        const v128_t x0 = wasm_v128_load(static_cast<const void*>(x + off + lane));
        const v128_t nx0 = wasm_v128_xor(x0, wasm_v128_xor(p0, p1));
        wasm_v128_store(static_cast<void*>(x + off + lane), nx0);
        wasm_v128_store(static_cast<void*>(y + off + lane), wasm_v128_xor(nx0, y0));
        const v128_t p2 = wasm_v128_xor(wasm_simd128_swizzle(lo2, lo_s),
                                         wasm_simd128_swizzle(hi2, hi_s));
        const v128_t x1 = wasm_v128_load(static_cast<const void*>(x + off + 32u + lane));
        const v128_t nx1 = wasm_v128_xor(x1, wasm_v128_xor(p0, p2));
        wasm_v128_store(static_cast<void*>(x + off + 32u + lane), nx1);
        wasm_v128_store(static_cast<void*>(y + off + 32u + lane), wasm_v128_xor(nx1, y1));
    }

    static CHEETAH_FORCE_INLINE void wasm_simd128_tower_r2_inv_step16(
        uint8_t* __restrict x, uint8_t* __restrict y, size_t off, size_t lane,
        v128_t lo0, v128_t hi0, v128_t lo1, v128_t hi1,
        v128_t lo2, v128_t hi2, v128_t mask_0f) noexcept {
        const v128_t x0 = wasm_v128_load(static_cast<const void*>(x + off + lane));
        const v128_t ny0 = wasm_v128_xor(
            x0, wasm_v128_load(static_cast<const void*>(y + off + lane)));
        wasm_v128_store(static_cast<void*>(y + off + lane), ny0);
        const v128_t lo_a = wasm_v128_and(ny0, mask_0f);
        const v128_t hi_a = wasm_u8x16_shr(ny0, 4);
        const v128_t p0 = wasm_v128_xor(wasm_simd128_swizzle(lo0, lo_a),
                                         wasm_simd128_swizzle(hi0, hi_a));
        const v128_t x1 = wasm_v128_load(static_cast<const void*>(x + off + 32u + lane));
        const v128_t ny1 = wasm_v128_xor(
            x1, wasm_v128_load(static_cast<const void*>(y + off + 32u + lane)));
        wasm_v128_store(static_cast<void*>(y + off + 32u + lane), ny1);
        const v128_t lo_b = wasm_v128_and(ny1, mask_0f);
        const v128_t p1_lo = wasm_simd128_swizzle(lo1, lo_b);
        const v128_t lo_s = wasm_v128_xor(lo_a, lo_b);
        const v128_t hi_b = wasm_u8x16_shr(ny1, 4);
        const v128_t p1 = wasm_v128_xor(p1_lo, wasm_simd128_swizzle(hi1, hi_b));
        const v128_t hi_s = wasm_v128_xor(hi_a, hi_b);
        wasm_v128_store(static_cast<void*>(x + off + lane),
                         wasm_v128_xor(x0, wasm_v128_xor(p0, p1)));
        const v128_t p2 = wasm_v128_xor(wasm_simd128_swizzle(lo2, lo_s),
                                         wasm_simd128_swizzle(hi2, hi_s));
        wasm_v128_store(static_cast<void*>(x + off + 32u + lane),
                         wasm_v128_xor(x1, wasm_v128_xor(p0, p2)));
    }

    CHEETAH_NOINLINE static void tower_r2_fwd_planar_general(uint8_t* __restrict x,
                                                             uint8_t* __restrict y,
                                                             uint8_t k0, uint8_t k1, uint8_t k2,
                                                             size_t bytes) noexcept {
        const v128_t lo0 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k0].lo));
        const v128_t hi0 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k0].hi));
        const v128_t lo1 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k1].lo));
        const v128_t hi1 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k1].hi));
        const v128_t lo2 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k2].lo));
        const v128_t hi2 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k2].hi));
        const v128_t mask_0f = wasm_i8x16_splat(0x0F);
        for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
            for (size_t lane = 0u; lane < 32u; lane += 16u) {
                wasm_simd128_tower_r2_fwd_step16(x, y, off, lane, lo0, hi0, lo1, hi1, lo2, hi2, mask_0f);
            }
        }
    }

    CHEETAH_NOINLINE static void tower_r2_inv_planar_general(uint8_t* __restrict x,
                                                             uint8_t* __restrict y,
                                                             uint8_t k0, uint8_t k1, uint8_t k2,
                                                             size_t bytes) noexcept {
        const v128_t lo0 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k0].lo));
        const v128_t hi0 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k0].hi));
        const v128_t lo1 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k1].lo));
        const v128_t hi1 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k1].hi));
        const v128_t lo2 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k2].lo));
        const v128_t hi2 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k2].hi));
        const v128_t mask_0f = wasm_i8x16_splat(0x0F);
        for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
            for (size_t lane = 0u; lane < 32u; lane += 16u) {
                wasm_simd128_tower_r2_inv_step16(x, y, off, lane, lo0, hi0, lo1, hi1, lo2, hi2, mask_0f);
            }
        }
    }

    CHEETAH_NOINLINE static void tower_r2_fwd_2pair_planar_general(
        uint8_t* __restrict x0, uint8_t* __restrict y0,
        uint8_t* __restrict x1, uint8_t* __restrict y1,
        uint8_t k0, uint8_t k1, uint8_t k2, size_t bytes) noexcept {
        const v128_t lo0 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k0].lo));
        const v128_t hi0 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k0].hi));
        const v128_t lo1 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k1].lo));
        const v128_t hi1 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k1].hi));
        const v128_t lo2 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k2].lo));
        const v128_t hi2 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k2].hi));
        const v128_t mask_0f = wasm_i8x16_splat(0x0F);
        for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
            for (size_t lane = 0u; lane < 32u; lane += 16u) {
                wasm_simd128_tower_r2_fwd_step16(x0, y0, off, lane, lo0, hi0, lo1, hi1, lo2, hi2, mask_0f);
            }
        }
        for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
            for (size_t lane = 0u; lane < 32u; lane += 16u) {
                wasm_simd128_tower_r2_fwd_step16(x1, y1, off, lane, lo0, hi0, lo1, hi1, lo2, hi2, mask_0f);
            }
        }
    }

    CHEETAH_NOINLINE static void tower_r2_inv_2pair_planar_general(
        uint8_t* __restrict x0, uint8_t* __restrict y0,
        uint8_t* __restrict x1, uint8_t* __restrict y1,
        uint8_t k0, uint8_t k1, uint8_t k2, size_t bytes) noexcept {
        const v128_t lo0 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k0].lo));
        const v128_t hi0 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k0].hi));
        const v128_t lo1 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k1].lo));
        const v128_t hi1 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k1].hi));
        const v128_t lo2 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k2].lo));
        const v128_t hi2 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k2].hi));
        const v128_t mask_0f = wasm_i8x16_splat(0x0F);
        for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
            for (size_t lane = 0u; lane < 32u; lane += 16u) {
                wasm_simd128_tower_r2_inv_step16(x0, y0, off, lane, lo0, hi0, lo1, hi1, lo2, hi2, mask_0f);
            }
        }
        for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
            for (size_t lane = 0u; lane < 32u; lane += 16u) {
                wasm_simd128_tower_r2_inv_step16(x1, y1, off, lane, lo0, hi0, lo1, hi1, lo2, hi2, mask_0f);
            }
        }
    }

    CHEETAH_NOINLINE static void tower_r2_fwd_planar_general_batch(
        uint8_t* base, uint32_t count, size_t row_stride, size_t pair_step,
        uint8_t k0, uint8_t k1, uint8_t k2, size_t bytes) noexcept {
        const v128_t lo0 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k0].lo));
        const v128_t hi0 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k0].hi));
        const v128_t lo1 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k1].lo));
        const v128_t hi1 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k1].hi));
        const v128_t lo2 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k2].lo));
        const v128_t hi2 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k2].hi));
        const v128_t mask_0f = wasm_i8x16_splat(0x0F);
        for (uint32_t r = 0u; r < count; ++r) {
            uint8_t* row_base = base + static_cast<size_t>(r) * row_stride;
            uint8_t* x = row_base;
            uint8_t* y = row_base + pair_step;
            for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
                for (size_t lane = 0u; lane < 32u; lane += 16u) {
                    wasm_simd128_tower_r2_fwd_step16(x, y, off, lane, lo0, hi0, lo1, hi1, lo2, hi2, mask_0f);
                }
            }
        }
    }

    CHEETAH_NOINLINE static void tower_r2_inv_planar_general_batch(
        uint8_t* base, uint32_t count, size_t row_stride, size_t pair_step,
        uint8_t k0, uint8_t k1, uint8_t k2, size_t bytes) noexcept {
        const v128_t lo0 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k0].lo));
        const v128_t hi0 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k0].hi));
        const v128_t lo1 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k1].lo));
        const v128_t hi1 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k1].hi));
        const v128_t lo2 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k2].lo));
        const v128_t hi2 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k2].hi));
        const v128_t mask_0f = wasm_i8x16_splat(0x0F);
        for (uint32_t r = 0u; r < count; ++r) {
            uint8_t* row_base = base + static_cast<size_t>(r) * row_stride;
            uint8_t* x = row_base;
            uint8_t* y = row_base + pair_step;
            for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
                for (size_t lane = 0u; lane < 32u; lane += 16u) {
                    wasm_simd128_tower_r2_inv_step16(x, y, off, lane, lo0, hi0, lo1, hi1, lo2, hi2, mask_0f);
                }
            }
        }
    }

    CHEETAH_NOINLINE static void tower_r2_fwd_2batch_planar_general(
        uint8_t* base0, uint8_t* base1, uint32_t count, size_t row_stride, size_t pair_step,
        uint8_t k0, uint8_t k1, uint8_t k2, size_t bytes) noexcept {
        const v128_t lo0 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k0].lo));
        const v128_t hi0 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k0].hi));
        const v128_t lo1 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k1].lo));
        const v128_t hi1 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k1].hi));
        const v128_t lo2 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k2].lo));
        const v128_t hi2 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k2].hi));
        const v128_t mask_0f = wasm_i8x16_splat(0x0F);
        for (uint32_t r = 0u; r < count; ++r) {
            uint8_t* row_base = base0 + static_cast<size_t>(r) * row_stride;
            uint8_t* x = row_base;
            uint8_t* y = row_base + pair_step;
            for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
                for (size_t lane = 0u; lane < 32u; lane += 16u) {
                    wasm_simd128_tower_r2_fwd_step16(x, y, off, lane, lo0, hi0, lo1, hi1, lo2, hi2, mask_0f);
                }
            }
        }
        for (uint32_t r = 0u; r < count; ++r) {
            uint8_t* row_base = base1 + static_cast<size_t>(r) * row_stride;
            uint8_t* x = row_base;
            uint8_t* y = row_base + pair_step;
            for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
                for (size_t lane = 0u; lane < 32u; lane += 16u) {
                    wasm_simd128_tower_r2_fwd_step16(x, y, off, lane, lo0, hi0, lo1, hi1, lo2, hi2, mask_0f);
                }
            }
        }
    }

    CHEETAH_NOINLINE static void tower_r2_inv_2batch_planar_general(
        uint8_t* base0, uint8_t* base1, uint32_t count, size_t row_stride, size_t pair_step,
        uint8_t k0, uint8_t k1, uint8_t k2, size_t bytes) noexcept {
        const v128_t lo0 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k0].lo));
        const v128_t hi0 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k0].hi));
        const v128_t lo1 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k1].lo));
        const v128_t hi1 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k1].hi));
        const v128_t lo2 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k2].lo));
        const v128_t hi2 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[k2].hi));
        const v128_t mask_0f = wasm_i8x16_splat(0x0F);
        for (uint32_t r = 0u; r < count; ++r) {
            uint8_t* row_base = base0 + static_cast<size_t>(r) * row_stride;
            uint8_t* x = row_base;
            uint8_t* y = row_base + pair_step;
            for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
                for (size_t lane = 0u; lane < 32u; lane += 16u) {
                    wasm_simd128_tower_r2_inv_step16(x, y, off, lane, lo0, hi0, lo1, hi1, lo2, hi2, mask_0f);
                }
            }
        }
        for (uint32_t r = 0u; r < count; ++r) {
            uint8_t* row_base = base1 + static_cast<size_t>(r) * row_stride;
            uint8_t* x = row_base;
            uint8_t* y = row_base + pair_step;
            for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
                for (size_t lane = 0u; lane < 32u; lane += 16u) {
                    wasm_simd128_tower_r2_inv_step16(x, y, off, lane, lo0, hi0, lo1, hi1, lo2, hi2, mask_0f);
                }
            }
        }
    }

    static CHEETAH_FORCE_INLINE uint8_t wasm_simd128_h_or_u8(v128_t x) noexcept {
        x = wasm_v128_or(x, wasm_i64x2_shuffle(x, wasm_i8x16_splat(0), 1, 2));
        uint64_t w = static_cast<uint64_t>(wasm_i64x2_extract_lane(x, 0));
        w |= (w >> 32u);
        w |= (w >> 16u);
        w |= (w >> 8u);
        return static_cast<uint8_t>(w & 0xFFu);
    }

    CHEETAH_NOINLINE static uint8_t or_reduce(const uint8_t* __restrict buf, size_t nbytes) noexcept {
        v128_t a0 = wasm_i8x16_splat(0);
        v128_t a1 = wasm_i8x16_splat(0);
        size_t i = 0u;
        for (; i + 64u <= nbytes; i += 64u) {
            const v128_t v0 = wasm_v128_load(static_cast<const void*>(buf + i));
            const v128_t v1 = wasm_v128_load(static_cast<const void*>(buf + i + 16u));
            const v128_t v2 = wasm_v128_load(static_cast<const void*>(buf + i + 32u));
            const v128_t v3 = wasm_v128_load(static_cast<const void*>(buf + i + 48u));
            a0 = wasm_v128_or(a0, wasm_v128_or(v0, v2));
            a1 = wasm_v128_or(a1, wasm_v128_or(v1, v3));
        }
        for (; i + 16u <= nbytes; i += 16u) {
            a0 = wasm_v128_or(a0, wasm_v128_load(static_cast<const void*>(buf + i)));
        }
        uint8_t out = wasm_simd128_h_or_u8(wasm_v128_or(a0, a1));
        for (; i < nbytes; ++i) out = static_cast<uint8_t>(out | buf[i]);
        return out;
    }

    CHEETAH_NOINLINE static uint8_t xor_and_or_reduce(uint8_t* __restrict dst,
                                                      const uint8_t* __restrict src,
                                                      size_t nbytes) noexcept {
        if (src == nullptr) return or_reduce(dst, nbytes);
        v128_t a0 = wasm_i8x16_splat(0);
        v128_t a1 = wasm_i8x16_splat(0);
        size_t i = 0u;
        for (; i + 32u <= nbytes; i += 32u) {
            const v128_t r0 = wasm_v128_xor(
                wasm_v128_load(static_cast<const void*>(dst + i)),
                wasm_v128_load(static_cast<const void*>(src + i)));
            const v128_t r1 = wasm_v128_xor(
                wasm_v128_load(static_cast<const void*>(dst + i + 16u)),
                wasm_v128_load(static_cast<const void*>(src + i + 16u)));
            wasm_v128_store(static_cast<void*>(dst + i), r0);
            wasm_v128_store(static_cast<void*>(dst + i + 16u), r1);
            a0 = wasm_v128_or(a0, r0);
            a1 = wasm_v128_or(a1, r1);
        }
        for (; i + 16u <= nbytes; i += 16u) {
            const v128_t r0 = wasm_v128_xor(
                wasm_v128_load(static_cast<const void*>(dst + i)),
                wasm_v128_load(static_cast<const void*>(src + i)));
            wasm_v128_store(static_cast<void*>(dst + i), r0);
            a0 = wasm_v128_or(a0, r0);
        }
        uint8_t out = wasm_simd128_h_or_u8(wasm_v128_or(a0, a1));
        for (; i < nbytes; ++i) {
            const uint8_t r = static_cast<uint8_t>(dst[i] ^ src[i]);
            dst[i] = r;
            out = static_cast<uint8_t>(out | r);
        }
        return out;
    }

    CHEETAH_NOINLINE static uint8_t xor_cmp_or_reduce(const uint8_t* __restrict a,
                                                      const uint8_t* __restrict b,
                                                      size_t nbytes) noexcept {
        v128_t a0 = wasm_i8x16_splat(0);
        v128_t a1 = wasm_i8x16_splat(0);
        size_t i = 0u;
        for (; i + 32u <= nbytes; i += 32u) {
            const v128_t x0 = wasm_v128_xor(
                wasm_v128_load(static_cast<const void*>(a + i)),
                wasm_v128_load(static_cast<const void*>(b + i)));
            const v128_t x1 = wasm_v128_xor(
                wasm_v128_load(static_cast<const void*>(a + i + 16u)),
                wasm_v128_load(static_cast<const void*>(b + i + 16u)));
            a0 = wasm_v128_or(a0, x0);
            a1 = wasm_v128_or(a1, x1);
        }
        for (; i + 16u <= nbytes; i += 16u) {
            a0 = wasm_v128_or(a0, wasm_v128_xor(
                wasm_v128_load(static_cast<const void*>(a + i)),
                wasm_v128_load(static_cast<const void*>(b + i))));
        }
        uint8_t out = wasm_simd128_h_or_u8(wasm_v128_or(a0, a1));
        for (; i < nbytes; ++i) out = static_cast<uint8_t>(out | static_cast<uint8_t>(a[i] ^ b[i]));
        return out;
    }

    CHEETAH_NOINLINE static uint32_t scale_xor_cmp_gf8(const uint8_t* src,
                                                       const uint8_t* cmp,
                                                       size_t nbytes,
                                                       uint8_t c) noexcept {
        if (nbytes == 0u) return 0u;
        if (c == 0u) return or_reduce(cmp, nbytes);
        if (c == 1u) return xor_cmp_or_reduce(src, cmp, nbytes);
        const v128_t lo_tbl = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[c].lo));
        const v128_t hi_tbl = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[c].hi));
        const v128_t mask_0f = wasm_i8x16_splat(0x0F);
        v128_t a0 = wasm_i8x16_splat(0);
        v128_t a1 = wasm_i8x16_splat(0);
        size_t i = 0u;
        for (; i + 32u <= nbytes; i += 32u) {
            const v128_t m0 = wasm_simd128_gf_mul_vec(
                wasm_v128_load(static_cast<const void*>(src + i)), lo_tbl, hi_tbl, mask_0f);
            const v128_t m1 = wasm_simd128_gf_mul_vec(
                wasm_v128_load(static_cast<const void*>(src + i + 16u)), lo_tbl, hi_tbl, mask_0f);
            a0 = wasm_v128_or(a0, wasm_v128_xor(
                m0, wasm_v128_load(static_cast<const void*>(cmp + i))));
            a1 = wasm_v128_or(a1, wasm_v128_xor(
                m1, wasm_v128_load(static_cast<const void*>(cmp + i + 16u))));
        }
        for (; i + 16u <= nbytes; i += 16u) {
            const v128_t m0 = wasm_simd128_gf_mul_vec(
                wasm_v128_load(static_cast<const void*>(src + i)), lo_tbl, hi_tbl, mask_0f);
            a0 = wasm_v128_or(a0, wasm_v128_xor(
                m0, wasm_v128_load(static_cast<const void*>(cmp + i))));
        }
        uint8_t out = wasm_simd128_h_or_u8(wasm_v128_or(a0, a1));
        const uint8_t* lo_p = kNibblePairTbl.entry[c].lo;
        const uint8_t* hi_p = kNibblePairTbl.entry[c].hi;
        for (; i < nbytes; ++i) {
            const uint8_t prod = static_cast<uint8_t>(lo_p[src[i] & 0x0Fu] ^ hi_p[src[i] >> 4u]);
            out = static_cast<uint8_t>(out | static_cast<uint8_t>(prod ^ cmp[i]));
        }
        return out;
    }

    CHEETAH_NOINLINE static void xor3_buf(uint8_t* __restrict dst,
                                          const uint8_t* __restrict a,
                                          const uint8_t* __restrict b,
                                          size_t nbytes) noexcept {
        size_t i = 0u;
        for (; i + 64u <= nbytes; i += 64u) {
            const v128_t a0 = wasm_v128_load(static_cast<const void*>(a + i));
            const v128_t a1 = wasm_v128_load(static_cast<const void*>(a + i + 16u));
            const v128_t a2 = wasm_v128_load(static_cast<const void*>(a + i + 32u));
            const v128_t a3 = wasm_v128_load(static_cast<const void*>(a + i + 48u));
            const v128_t b0 = wasm_v128_load(static_cast<const void*>(b + i));
            const v128_t b1 = wasm_v128_load(static_cast<const void*>(b + i + 16u));
            const v128_t b2 = wasm_v128_load(static_cast<const void*>(b + i + 32u));
            const v128_t b3 = wasm_v128_load(static_cast<const void*>(b + i + 48u));
            wasm_v128_store(static_cast<void*>(dst + i), wasm_v128_xor(a0, b0));
            wasm_v128_store(static_cast<void*>(dst + i + 16u), wasm_v128_xor(a1, b1));
            wasm_v128_store(static_cast<void*>(dst + i + 32u), wasm_v128_xor(a2, b2));
            wasm_v128_store(static_cast<void*>(dst + i + 48u), wasm_v128_xor(a3, b3));
        }
        for (; i + 16u <= nbytes; i += 16u) {
            wasm_v128_store(
                static_cast<void*>(dst + i),
                wasm_v128_xor(wasm_v128_load(static_cast<const void*>(a + i)),
                              wasm_v128_load(static_cast<const void*>(b + i))));
        }
        for (; i < nbytes; ++i) dst[i] = static_cast<uint8_t>(a[i] ^ b[i]);
    }

    CHEETAH_NOINLINE static void xor_accum_multi(uint8_t* __restrict dst,
                                                 const uint8_t* const* __restrict srcs,
                                                 uint32_t count,
                                                 size_t nbytes,
                                                 bool first_batch) noexcept {
        if (nbytes == 0u) return;
        if (count == 0u) {
            if (first_batch) std::memset(dst, 0, nbytes);
            return;
        }
        if (nbytes == 64u) {
            v128_t a0 = first_batch ? wasm_i8x16_splat(0) : wasm_v128_load(static_cast<const void*>(dst));
            v128_t a1 = first_batch ? wasm_i8x16_splat(0) : wasm_v128_load(static_cast<const void*>(dst + 16u));
            v128_t a2 = first_batch ? wasm_i8x16_splat(0) : wasm_v128_load(static_cast<const void*>(dst + 32u));
            v128_t a3 = first_batch ? wasm_i8x16_splat(0) : wasm_v128_load(static_cast<const void*>(dst + 48u));
            for (uint32_t j = 0u; j < count; ++j) {
                const uint8_t* sp = srcs[j];
                a0 = wasm_v128_xor(a0, wasm_v128_load(static_cast<const void*>(sp)));
                a1 = wasm_v128_xor(a1, wasm_v128_load(static_cast<const void*>(sp + 16u)));
                a2 = wasm_v128_xor(a2, wasm_v128_load(static_cast<const void*>(sp + 32u)));
                a3 = wasm_v128_xor(a3, wasm_v128_load(static_cast<const void*>(sp + 48u)));
            }
            wasm_v128_store(static_cast<void*>(dst), a0);
            wasm_v128_store(static_cast<void*>(dst + 16u), a1);
            wasm_v128_store(static_cast<void*>(dst + 32u), a2);
            wasm_v128_store(static_cast<void*>(dst + 48u), a3);
            return;
        }
        uint32_t jb = 0u;
        for (; count - jb >= 4u; jb += 4u) {
            const bool fb = first_batch && (jb == 0u);
            const uint8_t* s0 = srcs[jb];
            const uint8_t* s1 = srcs[jb + 1u];
            const uint8_t* s2 = srcs[jb + 2u];
            const uint8_t* s3 = srcs[jb + 3u];
            size_t pos = 0u;
            for (; nbytes - pos >= 64u; pos += 64u) {
                v128_t a0 = fb ? wasm_v128_load(static_cast<const void*>(s0 + pos))
                                : wasm_v128_xor(wasm_v128_load(static_cast<const void*>(dst + pos)),
                                                wasm_v128_load(static_cast<const void*>(s0 + pos)));
                v128_t a1 = fb ? wasm_v128_load(static_cast<const void*>(s0 + pos + 16u))
                                : wasm_v128_xor(wasm_v128_load(static_cast<const void*>(dst + pos + 16u)),
                                                wasm_v128_load(static_cast<const void*>(s0 + pos + 16u)));
                v128_t a2 = fb ? wasm_v128_load(static_cast<const void*>(s0 + pos + 32u))
                                : wasm_v128_xor(wasm_v128_load(static_cast<const void*>(dst + pos + 32u)),
                                                wasm_v128_load(static_cast<const void*>(s0 + pos + 32u)));
                v128_t a3 = fb ? wasm_v128_load(static_cast<const void*>(s0 + pos + 48u))
                                : wasm_v128_xor(wasm_v128_load(static_cast<const void*>(dst + pos + 48u)),
                                                wasm_v128_load(static_cast<const void*>(s0 + pos + 48u)));
                a0 = wasm_v128_xor(a0, wasm_v128_load(static_cast<const void*>(s1 + pos)));
                a1 = wasm_v128_xor(a1, wasm_v128_load(static_cast<const void*>(s1 + pos + 16u)));
                a2 = wasm_v128_xor(a2, wasm_v128_load(static_cast<const void*>(s1 + pos + 32u)));
                a3 = wasm_v128_xor(a3, wasm_v128_load(static_cast<const void*>(s1 + pos + 48u)));
                a0 = wasm_v128_xor(a0, wasm_v128_load(static_cast<const void*>(s2 + pos)));
                a1 = wasm_v128_xor(a1, wasm_v128_load(static_cast<const void*>(s2 + pos + 16u)));
                a2 = wasm_v128_xor(a2, wasm_v128_load(static_cast<const void*>(s2 + pos + 32u)));
                a3 = wasm_v128_xor(a3, wasm_v128_load(static_cast<const void*>(s2 + pos + 48u)));
                wasm_v128_store(static_cast<void*>(dst + pos),
                                 wasm_v128_xor(a0, wasm_v128_load(static_cast<const void*>(s3 + pos))));
                wasm_v128_store(static_cast<void*>(dst + pos + 16u),
                                 wasm_v128_xor(a1, wasm_v128_load(static_cast<const void*>(s3 + pos + 16u))));
                wasm_v128_store(static_cast<void*>(dst + pos + 32u),
                                 wasm_v128_xor(a2, wasm_v128_load(static_cast<const void*>(s3 + pos + 32u))));
                wasm_v128_store(static_cast<void*>(dst + pos + 48u),
                                 wasm_v128_xor(a3, wasm_v128_load(static_cast<const void*>(s3 + pos + 48u))));
            }
            for (; nbytes - pos >= 16u; pos += 16u) {
                v128_t a0 = fb ? wasm_i8x16_splat(0) : wasm_v128_load(static_cast<const void*>(dst + pos));
                a0 = wasm_v128_xor(a0, wasm_v128_load(static_cast<const void*>(s0 + pos)));
                a0 = wasm_v128_xor(a0, wasm_v128_load(static_cast<const void*>(s1 + pos)));
                a0 = wasm_v128_xor(a0, wasm_v128_load(static_cast<const void*>(s2 + pos)));
                a0 = wasm_v128_xor(a0, wasm_v128_load(static_cast<const void*>(s3 + pos)));
                wasm_v128_store(static_cast<void*>(dst + pos), a0);
            }
            for (; pos < nbytes; ++pos) {
                const uint8_t b = fb ? uint8_t{0u} : dst[pos];
                dst[pos] = static_cast<uint8_t>(b ^ s0[pos] ^ s1[pos] ^ s2[pos] ^ s3[pos]);
            }
        }
        if (jb < count) {
            const bool fb = first_batch && (jb == 0u);
            size_t pos = 0u;
            for (; nbytes - pos >= 16u; pos += 16u) {
                v128_t a0 = fb ? wasm_i8x16_splat(0) : wasm_v128_load(static_cast<const void*>(dst + pos));
                for (uint32_t j = jb; j < count; ++j) {
                    a0 = wasm_v128_xor(a0, wasm_v128_load(static_cast<const void*>(srcs[j] + pos)));
                }
                wasm_v128_store(static_cast<void*>(dst + pos), a0);
            }
            for (; pos < nbytes; ++pos) {
                uint8_t acc = fb ? uint8_t{0u} : dst[pos];
                for (uint32_t j = jb; j < count; ++j) acc ^= srcs[j][pos];
                dst[pos] = acc;
            }
        }
    }

    // ========================================================================
    // Multi-Row GF(2^16) Matmul (XFER-02: M*K -> K hoisted deinterleave, <=11 XMMs)
    // ========================================================================

    struct Ssse3Tw16Bytes {
        uint8_t k0;
        uint8_t k1;
        uint8_t k2;
    };

    template <uint32_t NR>
    CHEETAH_NOINLINE static void gf16_matmul_tile_xmm(uint8_t* const (&dp)[NR],
                                                      const uint8_t* const* sp,
                                                      uint32_t jb,
                                                      const Ssse3Tw16Bytes (*mt)[NR],
                                                      size_t tlen,
                                                      bool load_dst,
                                                      bool load_interleaved,
                                                      bool store_interleaved) noexcept {
        const v128_t mask_0f = wasm_i8x16_splat(0x0F);
        alignas(16) uint8_t dtmp[NR][64];
        for (size_t off = 0u; off + 64u <= tlen; off += 64u) {
            if (load_dst && load_interleaved) {
                for (uint32_t r = 0u; r < NR; ++r) {
                    deinterleave_64B(dtmp[r], dp[r] + off, 64u);
                }
            }
            for (size_t lane = 0u; lane < 32u; lane += 16u) {
                v128_t a0[NR], a1[NR];
                if (load_dst) {
                    for (uint32_t r = 0u; r < NR; ++r) {
                        const uint8_t* src_d = load_interleaved ? dtmp[r] : (dp[r] + off);
                        a0[r] = wasm_v128_load(static_cast<const void*>(src_d + lane));
                        a1[r] = wasm_v128_load(static_cast<const void*>(src_d + 32u + lane));
                    }
                } else {
                    const v128_t z = wasm_i8x16_splat(0);
                    for (uint32_t r = 0u; r < NR; ++r) {
                        a0[r] = z;
                        a1[r] = z;
                    }
                }
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
                for (uint32_t j = 0u; j < jb; ++j) {
                    const v128_t v0 = wasm_v128_load(
                        static_cast<const void*>(sp[j] + off + lane));
                    const v128_t v1 = wasm_v128_load(
                        static_cast<const void*>(sp[j] + off + 32u + lane));
                    // Pass 0: v0 * k0 -> a0[r], a1[r]
                    {
                        const v128_t lo_n = wasm_v128_and(v0, mask_0f);
                        const v128_t hi_n = wasm_u8x16_shr(v0, 4);
                        for (uint32_t r = 0u; r < NR; ++r) {
                            const v128_t p0 = wasm_simd128_gf_mul_nibbles(lo_n, hi_n, mt[j][r].k0);
                            a0[r] = wasm_v128_xor(a0[r], p0);
                            a1[r] = wasm_v128_xor(a1[r], p0);
                        }
                    }
                    // Pass 1: v1 * k1 -> a0[r]
                    {
                        const v128_t lo_n = wasm_v128_and(v1, mask_0f);
                        const v128_t hi_n = wasm_u8x16_shr(v1, 4);
                        for (uint32_t r = 0u; r < NR; ++r) {
                            a0[r] = wasm_v128_xor(
                                a0[r], wasm_simd128_gf_mul_nibbles(lo_n, hi_n, mt[j][r].k1));
                        }
                    }
                    // Pass 2: (v0 ^ v1) * k2 -> a1[r]
                    {
                        const v128_t vs = wasm_v128_xor(v0, v1);
                        const v128_t lo_n = wasm_v128_and(vs, mask_0f);
                        const v128_t hi_n = wasm_u8x16_shr(vs, 4);
                        for (uint32_t r = 0u; r < NR; ++r) {
                            a1[r] = wasm_v128_xor(
                                a1[r], wasm_simd128_gf_mul_nibbles(lo_n, hi_n, mt[j][r].k2));
                        }
                    }
                }
                for (uint32_t r = 0u; r < NR; ++r) {
                    uint8_t* out_d = store_interleaved ? dtmp[r] : (dp[r] + off);
                    wasm_v128_store(static_cast<void*>(out_d + lane), a0[r]);
                    wasm_v128_store(static_cast<void*>(out_d + 32u + lane), a1[r]);
                }
            }
            if (store_interleaved) {
                for (uint32_t r = 0u; r < NR; ++r) {
                    interleave_64B(dp[r] + off, dtmp[r], 64u);
                }
            }
        }
    }

    CHEETAH_NOINLINE static void gf16_matmul(uint8_t* const* __restrict dsts,
                                             uint32_t num_dst,
                                             size_t dst_offset,
                                             const uint8_t* const* __restrict srcs,
                                             uint32_t num_src,
                                             size_t src_offset,
                                             const cheetah_core::TowerTwiddle* __restrict row_major_tw,
                                             size_t len,
                                             bool src_planar,
                                             bool dst_planar,
                                             bool xor_acc) noexcept {
        if (num_dst == 0u || len == 0u) return;
        if (num_src == 0u) {
            if (!xor_acc) {
                for (uint32_t r = 0u; r < num_dst; ++r) std::memset(dsts[r] + dst_offset, 0, len);
            }
            return;
        }
        constexpr uint32_t kSrcBatch = 8u;
        constexpr size_t kTileBytes = 256u;
        alignas(16) uint8_t src_pack[kSrcBatch][kTileBytes];
        const uint8_t* s_ptrs[kSrcBatch];

        for (size_t pos = 0u; pos < len; pos += kTileBytes) {
            const size_t tlen = ((len - pos) < kTileBytes) ? (len - pos) : kTileBytes;
            for (uint32_t cb = 0u; cb < num_src;) {
                const uint32_t jb = ((num_src - cb) < kSrcBatch) ? (num_src - cb) : kSrcBatch;
                const bool is_first_cb = (cb == 0u);
                const bool is_last_cb = (cb + jb == num_src);
                const bool load_dst = xor_acc || !is_first_cb;
                const bool load_interleaved = load_dst && is_first_cb && !dst_planar;
                const bool store_interleaved = is_last_cb && !dst_planar;

                if (!src_planar) {
                    for (uint32_t j = 0u; j < jb; ++j) {
                        deinterleave_64B(src_pack[j], srcs[cb + j] + src_offset + pos, tlen);
                        s_ptrs[j] = src_pack[j];
                    }
                } else {
                    for (uint32_t j = 0u; j < jb; ++j) {
                        s_ptrs[j] = srcs[cb + j] + src_offset + pos;
                    }
                }

                uint32_t r0 = 0u;
                for (; num_dst - r0 >= 2u; r0 += 2u) {
                    uint8_t* dp[2] = {dsts[r0] + dst_offset + pos,
                                      dsts[r0 + 1u] + dst_offset + pos};
                    Ssse3Tw16Bytes mt[kSrcBatch][2];
                    for (uint32_t r = 0u; r < 2u; ++r) {
                        const cheetah_core::TowerTwiddle* trow =
                            row_major_tw + static_cast<size_t>(r0 + r) * num_src + cb;
                        for (uint32_t j = 0u; j < jb; ++j) {
                            mt[j][r] = Ssse3Tw16Bytes{trow[j].k0, trow[j].k1, trow[j].k2};
                        }
                    }
                    gf16_matmul_tile_xmm<2u>(dp, s_ptrs, jb, mt, tlen,
                                             load_dst, load_interleaved, store_interleaved);
                }
                if (r0 < num_dst) {
                    uint8_t* dp[1] = {dsts[r0] + dst_offset + pos};
                    Ssse3Tw16Bytes mt[kSrcBatch][1];
                    const cheetah_core::TowerTwiddle* trow =
                        row_major_tw + static_cast<size_t>(r0) * num_src + cb;
                    for (uint32_t j = 0u; j < jb; ++j) {
                        mt[j][0] = Ssse3Tw16Bytes{trow[j].k0, trow[j].k1, trow[j].k2};
                    }
                    gf16_matmul_tile_xmm<1u>(dp, s_ptrs, jb, mt, tlen,
                                             load_dst, load_interleaved, store_interleaved);
                }
                cb += jb;
            }
        }
    }

    // ========================================================================
    // Register-Resident GF(2^32) Barycentric Row (XFER-08: 11/16 XMMs, 0 spills,
    // native 64B [16B x 4] tail!)
    // ========================================================================

    CHEETAH_NOINLINE static void bary_accum_gf32_16_row(
        uint8_t* __restrict dst,
        const uint8_t* const* __restrict srcs,
        const cheetah_core::Tower32Twiddle* __restrict tw_row,
        uint32_t count,
        size_t cur,
        size_t plane_step,
        bool first_batch) noexcept {
        using cheetah_core::Twiddle32Kind;
        const v128_t mask_0f = wasm_i8x16_splat(0x0F);
        v128_t a0, a1, a2, a3;
        if (first_batch) {
            a0 = wasm_i8x16_splat(0);
            a1 = wasm_i8x16_splat(0);
            a2 = wasm_i8x16_splat(0);
            a3 = wasm_i8x16_splat(0);
        } else {
            const uint8_t* dp = dst + cur;
            a0 = wasm_v128_load(static_cast<const void*>(dp));
            a1 = wasm_v128_load(static_cast<const void*>(dp + plane_step));
            a2 = wasm_v128_load(static_cast<const void*>(dp + 2u * plane_step));
            a3 = wasm_v128_load(static_cast<const void*>(dp + 3u * plane_step));
        }

#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t j = 0u; j < count; ++j) {
            const cheetah_core::Tower32Twiddle& tw = tw_row[j];
            if (tw.kind == Twiddle32Kind::Zero) continue;
            const uint8_t* s = srcs[j] + cur;
            if (tw.kind == Twiddle32Kind::One) {
                a0 = wasm_v128_xor(a0, wasm_v128_load(static_cast<const void*>(s)));
                a1 = wasm_v128_xor(a1, wasm_v128_load(static_cast<const void*>(s + plane_step)));
                a2 = wasm_v128_xor(a2, wasm_v128_load(static_cast<const void*>(s + 2u * plane_step)));
                a3 = wasm_v128_xor(a3, wasm_v128_load(static_cast<const void*>(s + 3u * plane_step)));
                continue;
            }
            if (tw.kind == Twiddle32Kind::GF256) {
                const NibblePair& np = kNibblePairTbl.entry[tw.m0.k0];
                const v128_t lo_t = wasm_v128_load(static_cast<const void*>(np.lo));
                const v128_t hi_t = wasm_v128_load(static_cast<const void*>(np.hi));
                a0 = wasm_v128_xor(a0, wasm_simd128_gf_mul_vec(
                    wasm_v128_load(static_cast<const void*>(s)), lo_t, hi_t, mask_0f));
                a1 = wasm_v128_xor(a1, wasm_simd128_gf_mul_vec(
                    wasm_v128_load(static_cast<const void*>(s + plane_step)), lo_t, hi_t, mask_0f));
                a2 = wasm_v128_xor(a2, wasm_simd128_gf_mul_vec(
                    wasm_v128_load(static_cast<const void*>(s + 2u * plane_step)), lo_t, hi_t, mask_0f));
                a3 = wasm_v128_xor(a3, wasm_simd128_gf_mul_vec(
                    wasm_v128_load(static_cast<const void*>(s + 3u * plane_step)), lo_t, hi_t, mask_0f));
                continue;
            }
            if (tw.kind == Twiddle32Kind::GF65536) {
                {
                    const v128_t v0 = wasm_v128_load(static_cast<const void*>(s));
                    const v128_t v1 = wasm_v128_load(static_cast<const void*>(s + plane_step));
                    wasm_simd128_gf16_acc_one(v0, v1, tw.m0, mask_0f, a0, a1);
                }
                {
                    const v128_t v2 = wasm_v128_load(static_cast<const void*>(s + 2u * plane_step));
                    const v128_t v3 = wasm_v128_load(static_cast<const void*>(s + 3u * plane_step));
                    wasm_simd128_gf16_acc_one(v2, v3, tw.m0, mask_0f, a2, a3);
                }
                continue;
            }
            if (tw.kind == Twiddle32Kind::ImaginaryV) {
                {
                    const v128_t v2 = wasm_v128_load(static_cast<const void*>(s + 2u * plane_step));
                    const v128_t v3 = wasm_v128_load(static_cast<const void*>(s + 3u * plane_step));
                    wasm_simd128_gf16_acc_one(v2, v3, tw.m1, mask_0f, a0, a1);
                }
                {
                    const v128_t s0 = wasm_v128_xor(
                        wasm_v128_load(static_cast<const void*>(s)),
                        wasm_v128_load(static_cast<const void*>(s + 2u * plane_step)));
                    const v128_t s1 = wasm_v128_xor(
                        wasm_v128_load(static_cast<const void*>(s + plane_step)),
                        wasm_v128_load(static_cast<const void*>(s + 3u * plane_step)));
                    wasm_simd128_gf16_acc_one(s0, s1, tw.m2, mask_0f, a2, a3);
                }
                continue;
            }
            // DiagonalV or General32: 3 sequential Karatsuba phases (<=11/16 XMMs, 0 spills).
            {
                const v128_t v0 = wasm_v128_load(static_cast<const void*>(s));
                const v128_t v1 = wasm_v128_load(static_cast<const void*>(s + plane_step));
                wasm_simd128_gf16_acc_both(v0, v1, tw.m0, mask_0f, a0, a1, a2, a3);
            }
            {
                const v128_t v2 = wasm_v128_load(static_cast<const void*>(s + 2u * plane_step));
                const v128_t v3 = wasm_v128_load(static_cast<const void*>(s + 3u * plane_step));
                wasm_simd128_gf16_acc_one(v2, v3, tw.m1, mask_0f, a0, a1);
            }
            if (tw.kind == Twiddle32Kind::General32) {
                const v128_t s0 = wasm_v128_xor(
                    wasm_v128_load(static_cast<const void*>(s)),
                    wasm_v128_load(static_cast<const void*>(s + 2u * plane_step)));
                const v128_t s1 = wasm_v128_xor(
                    wasm_v128_load(static_cast<const void*>(s + plane_step)),
                    wasm_v128_load(static_cast<const void*>(s + 3u * plane_step)));
                wasm_simd128_gf16_acc_one(s0, s1, tw.m2, mask_0f, a2, a3);
            }
        }

        uint8_t* dp = dst + cur;
        wasm_v128_store(static_cast<void*>(dp), a0);
        wasm_v128_store(static_cast<void*>(dp + plane_step), a1);
        wasm_v128_store(static_cast<void*>(dp + 2u * plane_step), a2);
        wasm_v128_store(static_cast<void*>(dp + 3u * plane_step), a3);
    }

    CHEETAH_NOINLINE static void bary_accum_gf32(
        uint32_t k_out,
        uint8_t* const* __restrict dsts,
        const uint8_t* const* __restrict srcs,
        const cheetah_core::Tower32Twiddle* const* __restrict tws,
        uint32_t count,
        size_t off,
        size_t len,
        bool first_batch) noexcept {
        if (k_out == 0u || len == 0u) return;
        if (count == 0u) {
            if (first_batch) {
                for (uint32_t d = 0u; d < k_out; ++d) std::memset(dsts[d] + off, 0, len);
            }
            return;
        }
        const size_t full128 = len & ~size_t{127u};
        constexpr uint32_t kSrcBatch = 32u;
        for (uint32_t cb = 0u; cb < count; cb += kSrcBatch) {
            const uint32_t jb = ((count - cb) < kSrcBatch) ? (count - cb) : kSrcBatch;
            const bool fb = first_batch && (cb == 0u);
            for (uint32_t d = 0u; d < k_out; ++d) {
                for (size_t pos = 0u; pos < full128; pos += 128u) {
                    bary_accum_gf32_16_row(dsts[d], srcs + cb, tws[d] + cb, jb,
                                           off + pos, 32u, fb);
                    bary_accum_gf32_16_row(dsts[d], srcs + cb, tws[d] + cb, jb,
                                           off + pos + 16u, 32u, fb);
                }
                if ((len & size_t{64u}) != 0u) {
                    bary_accum_gf32_16_row(dsts[d], srcs + cb, tws[d] + cb, jb,
                                           off + full128, 16u, fb);
                }
            }
        }
    }

    // ========================================================================
    // Pure-SSE2/SSSE3 FWHT mod 65535 (XFER-14, ZERO SSE4.1!)
    // ========================================================================

    CHEETAH_NOINLINE static void fwht_stages_from_16(uint16_t* data, uint32_t n,
                                                     uint32_t start_dist,
                                                     v128_t all_ones) noexcept {
        for (uint32_t dist = start_dist; dist < n; dist <<= 1u) {
            const uint32_t step = dist << 1u;
            for (uint32_t base = 0u; base < n; base += step) {
                uint16_t* pa = data + base;
                uint16_t* pb = pa + dist;
                for (uint32_t j = 0u; j < dist; j += 16u) {
                    v128_t a0 = wasm_v128_load(static_cast<const void*>(pa + j));
                    v128_t b0 = wasm_v128_load(static_cast<const void*>(pb + j));
                    v128_t a1 = wasm_v128_load(static_cast<const void*>(pa + j + 8u));
                    v128_t b1 = wasm_v128_load(static_cast<const void*>(pb + j + 8u));
                    wasm_simd128_fwht_bfly(a0, b0, all_ones);
                    wasm_simd128_fwht_bfly(a1, b1, all_ones);
                    wasm_v128_store(static_cast<void*>(pa + j), a0);
                    wasm_v128_store(static_cast<void*>(pb + j), b0);
                    wasm_v128_store(static_cast<void*>(pa + j + 8u), a1);
                    wasm_v128_store(static_cast<void*>(pb + j + 8u), b1);
                }
            }
        }
    }

    CHEETAH_NOINLINE static void fwht_mod65535_u16(uint16_t* data, uint32_t n) noexcept {
        if (n == 0u || (n & (n - 1u)) != 0u) return;
        if (n < 16u) {
            for (uint32_t i = 0u; i < n; ++i) {
                if (data[i] == 65535u) data[i] = 0u;
            }
            const auto stage_small = [data, n](uint32_t dist) noexcept {
                const uint32_t step = dist << 1u;
                for (uint32_t base = 0u; base < n; base += step) {
                    for (uint32_t j = 0u; j < dist; ++j) {
                        const uint32_t a = data[base + j];
                        const uint32_t b = data[base + j + dist];
                        uint32_t s = a + b;
                        if (s >= 65535u) s -= 65535u;
                        const uint32_t d = (a >= b) ? (a - b) : (a + 65535u - b);
                        data[base + j] = static_cast<uint16_t>(s);
                        data[base + j + dist] = static_cast<uint16_t>(d);
                    }
                }
            };
            if (n >= 2u) stage_small(1u);
            if (n >= 4u) stage_small(2u);
            if (n >= 8u) stage_small(4u);
            return;
        }
        const v128_t all_ones = wasm_i16x8_splat(-1);
        const v128_t shuf = wasm_v128_load(static_cast<const void*>(kWasmSimd128FwhtShuf16));
        const uint32_t tile_n = (n < 4096u) ? n : 4096u;
        for (uint32_t t_base = 0u; t_base < n; t_base += tile_n) {
            uint16_t* tile = data + t_base;
            for (uint32_t base = 0u; base < tile_n; base += 16u) {
                v128_t v0 = wasm_simd128_canon_mod65535(
                    wasm_v128_load(static_cast<const void*>(tile + base)), all_ones);
                v128_t v1 = wasm_simd128_canon_mod65535(
                    wasm_v128_load(static_cast<const void*>(tile + base + 8u)), all_ones);
                v128_t p0 = wasm_simd128_swizzle(v0, shuf);
                v128_t p1 = wasm_simd128_swizzle(v1, shuf);
                v128_t a = wasm_i64x2_shuffle(p0, p1, 0, 2);
                v128_t b = wasm_i64x2_shuffle(p0, p1, 1, 3);
                wasm_simd128_fwht_bfly(a, b, all_ones);
                p0 = wasm_simd128_swizzle(a, shuf);
                p1 = wasm_simd128_swizzle(b, shuf);
                a = wasm_i64x2_shuffle(p0, p1, 0, 2);
                b = wasm_i64x2_shuffle(p0, p1, 1, 3);
                wasm_simd128_fwht_bfly(a, b, all_ones);
                p0 = wasm_simd128_swizzle(a, shuf);
                p1 = wasm_simd128_swizzle(b, shuf);
                a = wasm_i64x2_shuffle(p0, p1, 0, 2);
                b = wasm_i64x2_shuffle(p0, p1, 1, 3);
                wasm_simd128_fwht_bfly(a, b, all_ones);
                p0 = wasm_simd128_swizzle(a, shuf);
                p1 = wasm_simd128_swizzle(b, shuf);
                v0 = wasm_i64x2_shuffle(p0, p1, 0, 2);
                v1 = wasm_i64x2_shuffle(p0, p1, 1, 3);
                wasm_simd128_fwht_bfly(v0, v1, all_ones);
                wasm_v128_store(static_cast<void*>(tile + base), v0);
                wasm_v128_store(static_cast<void*>(tile + base + 8u), v1);
            }
            if (tile_n > 16u) {
                fwht_stages_from_16(tile, tile_n, 16u, all_ones);
            }
        }
        if (n > tile_n) {
            fwht_stages_from_16(data, n, tile_n, all_ones);
        }
    }

    CHEETAH_NOINLINE static void fwht_mul_mod65535_u16(uint16_t* __restrict dst,
                                                       const uint16_t* __restrict ker,
                                                       uint32_t n) noexcept {
        const v128_t all_ones = wasm_i16x8_splat(-1);
        uint32_t i = 0u;
        for (; n - i >= 16u; i += 16u) {
            const v128_t a0 = wasm_v128_load(static_cast<const void*>(dst + i));
            const v128_t b0 = wasm_v128_load(static_cast<const void*>(ker + i));
            const v128_t a1 = wasm_v128_load(static_cast<const void*>(dst + i + 8u));
            const v128_t b1 = wasm_v128_load(static_cast<const void*>(ker + i + 8u));
            const v128_t lo0 = wasm_i16x8_mul(a0, b0);
            const v128_t hi0 = wasm_simd128_mulhi_epu16(a0, b0);
            const v128_t lo1 = wasm_i16x8_mul(a1, b1);
            const v128_t hi1 = wasm_simd128_mulhi_epu16(a1, b1);
            wasm_v128_store(static_cast<void*>(dst + i),
                             wasm_simd128_add_mod65535(lo0, hi0, all_ones));
            wasm_v128_store(static_cast<void*>(dst + i + 8u),
                             wasm_simd128_add_mod65535(lo1, hi1, all_ones));
        }
        for (; n - i >= 8u; i += 8u) {
            const v128_t a0 = wasm_v128_load(static_cast<const void*>(dst + i));
            const v128_t b0 = wasm_v128_load(static_cast<const void*>(ker + i));
            wasm_v128_store(static_cast<void*>(dst + i),
                             wasm_simd128_add_mod65535(wasm_i16x8_mul(a0, b0),
                                                wasm_simd128_mulhi_epu16(a0, b0), all_ones));
        }
        for (; i < n; ++i) {
            const uint32_t p = static_cast<uint32_t>(dst[i]) * static_cast<uint32_t>(ker[i]);
            uint32_t r = (p & 65535u) + (p >> 16u);
            r = (r & 65535u) + (r >> 16u);
            if (r >= 65535u) r -= 65535u;
            dst[i] = static_cast<uint16_t>(r);
        }
    }

    // ========================================================================
    // 1-Pass Register-Resident GF(2^8) Radix-8 & Pointer-Fused Radix-4 (0 spills)
    // ========================================================================

    CHEETAH_NOINLINE static void wasm_simd128_gf8_r2_inv_oop(
        uint8_t* __restrict dx, uint8_t* __restrict dy,
        const uint8_t* __restrict sx, const uint8_t* __restrict sy,
        size_t nbytes, uint8_t w) noexcept {
        if (w == 0u) {
            size_t i = 0u;
            for (; i + 16u <= nbytes; i += 16u) {
                const v128_t a = wasm_v128_load(static_cast<const void*>(sx + i));
                const v128_t b = wasm_v128_load(static_cast<const void*>(sy + i));
                wasm_v128_store(static_cast<void*>(dx + i), a);
                wasm_v128_store(static_cast<void*>(dy + i), wasm_v128_xor(a, b));
            }
            for (; i < nbytes; ++i) { dx[i] = sx[i]; dy[i] = static_cast<uint8_t>(sx[i] ^ sy[i]); }
            return;
        }
        const v128_t lo = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[w].lo));
        const v128_t hi = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[w].hi));
        const v128_t mask_0f = wasm_i8x16_splat(0x0F);
        size_t i = 0u;
        for (; i + 16u <= nbytes; i += 16u) {
            const v128_t a = wasm_v128_load(static_cast<const void*>(sx + i));
            const v128_t ny = wasm_v128_xor(a, wasm_v128_load(static_cast<const void*>(sy + i)));
            wasm_v128_store(static_cast<void*>(dy + i), ny);
            wasm_v128_store(static_cast<void*>(dx + i),
                             wasm_v128_xor(a, wasm_simd128_gf_mul_vec(ny, lo, hi, mask_0f)));
        }
        for (; i < nbytes; ++i) {
            const uint8_t ny = static_cast<uint8_t>(sx[i] ^ sy[i]);
            dy[i] = ny;
            dx[i] = static_cast<uint8_t>(sx[i] ^ kNibblePairTbl.entry[w].lo[ny & 0x0Fu] ^
                                         kNibblePairTbl.entry[w].hi[ny >> 4u]);
        }
    }

    CHEETAH_NOINLINE static void wasm_simd128_gf8_r2_fwd_oop(
        uint8_t* __restrict dx, uint8_t* __restrict dy,
        const uint8_t* __restrict sx, const uint8_t* __restrict sy,
        size_t nbytes, uint8_t w) noexcept {
        if (w == 0u) {
            size_t i = 0u;
            for (; i + 16u <= nbytes; i += 16u) {
                const v128_t a = wasm_v128_load(static_cast<const void*>(sx + i));
                const v128_t b = wasm_v128_load(static_cast<const void*>(sy + i));
                wasm_v128_store(static_cast<void*>(dx + i), a);
                wasm_v128_store(static_cast<void*>(dy + i), wasm_v128_xor(a, b));
            }
            for (; i < nbytes; ++i) { dx[i] = sx[i]; dy[i] = static_cast<uint8_t>(sx[i] ^ sy[i]); }
            return;
        }
        const v128_t lo = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[w].lo));
        const v128_t hi = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[w].hi));
        const v128_t mask_0f = wasm_i8x16_splat(0x0F);
        size_t i = 0u;
        for (; i + 16u <= nbytes; i += 16u) {
            const v128_t a = wasm_v128_load(static_cast<const void*>(sx + i));
            const v128_t b = wasm_v128_load(static_cast<const void*>(sy + i));
            const v128_t nx = wasm_v128_xor(a, wasm_simd128_gf_mul_vec(b, lo, hi, mask_0f));
            wasm_v128_store(static_cast<void*>(dx + i), nx);
            wasm_v128_store(static_cast<void*>(dy + i), wasm_v128_xor(nx, b));
        }
        for (; i < nbytes; ++i) {
            const uint8_t b = sy[i];
            const uint8_t nx = static_cast<uint8_t>(sx[i] ^ kNibblePairTbl.entry[w].lo[b & 0x0Fu] ^
                                                    kNibblePairTbl.entry[w].hi[b >> 4u]);
            dx[i] = nx;
            dy[i] = static_cast<uint8_t>(nx ^ b);
        }
    }

    static void gf8_r8_fwd(uint8_t* base, size_t row_step, const uint8_t* tw7, size_t bytes) noexcept {
        uint8_t* p[8];
        for (size_t i = 0u; i < 8u; ++i) p[i] = base + i * row_step;
        constexpr size_t kStrip = 512u;
        for (size_t off = 0u; off < bytes; off += kStrip) {
            const size_t chunk = (bytes - off < kStrip) ? (bytes - off) : kStrip;
            gf8_r4_fwd(p[0] + off, p[2] + off, p[4] + off, p[6] + off, chunk, tw7[0], tw7[1], tw7[2]);
            gf8_r4_fwd(p[1] + off, p[3] + off, p[5] + off, p[7] + off, chunk, tw7[0], tw7[1], tw7[2]);
            gf8_r2_fwd(p[0] + off, p[1] + off, chunk, tw7[3]);
            gf8_r2_fwd(p[2] + off, p[3] + off, chunk, tw7[4]);
            gf8_r2_fwd(p[4] + off, p[5] + off, chunk, tw7[5]);
            gf8_r2_fwd(p[6] + off, p[7] + off, chunk, tw7[6]);
        }
    }

    static void gf8_r8_inv(uint8_t* base, size_t row_step, const uint8_t* tw7, size_t bytes) noexcept {
        uint8_t* p[8];
        for (size_t i = 0u; i < 8u; ++i) p[i] = base + i * row_step;
        constexpr size_t kStrip = 512u;
        for (size_t off = 0u; off < bytes; off += kStrip) {
            const size_t chunk = (bytes - off < kStrip) ? (bytes - off) : kStrip;
            gf8_r2_inv(p[0] + off, p[1] + off, chunk, tw7[3]);
            gf8_r2_inv(p[2] + off, p[3] + off, chunk, tw7[4]);
            gf8_r2_inv(p[4] + off, p[5] + off, chunk, tw7[5]);
            gf8_r2_inv(p[6] + off, p[7] + off, chunk, tw7[6]);
            gf8_r4_inv(p[0] + off, p[2] + off, p[4] + off, p[6] + off, chunk, tw7[0], tw7[1], tw7[2]);
            gf8_r4_inv(p[1] + off, p[3] + off, p[5] + off, p[7] + off, chunk, tw7[0], tw7[1], tw7[2]);
        }
    }

    static void gf8_r8_fwd_oop(uint8_t* dst_base, const uint8_t* src_base, size_t row_step,
                               const uint8_t* tw7, size_t bytes) noexcept {
        constexpr size_t kStrip = 256u;
        alignas(64) uint8_t buf[8u * kStrip];
        for (size_t off = 0u; off < bytes; off += kStrip) {
            const size_t chunk = (bytes - off < kStrip) ? (bytes - off) : kStrip;
            for (size_t r = 0u; r < 8u; ++r) {
                std::memcpy(buf + r * kStrip, src_base + r * row_step + off, chunk);
            }
            gf8_r4_fwd(buf + 0u * kStrip, buf + 2u * kStrip, buf + 4u * kStrip, buf + 6u * kStrip, chunk, tw7[0], tw7[1], tw7[2]);
            gf8_r4_fwd(buf + 1u * kStrip, buf + 3u * kStrip, buf + 5u * kStrip, buf + 7u * kStrip, chunk, tw7[0], tw7[1], tw7[2]);
            wasm_simd128_gf8_r2_fwd_oop(dst_base + 0u * row_step + off, dst_base + 1u * row_step + off, buf + 0u * kStrip, buf + 1u * kStrip, chunk, tw7[3]);
            wasm_simd128_gf8_r2_fwd_oop(dst_base + 2u * row_step + off, dst_base + 3u * row_step + off, buf + 2u * kStrip, buf + 3u * kStrip, chunk, tw7[4]);
            wasm_simd128_gf8_r2_fwd_oop(dst_base + 4u * row_step + off, dst_base + 5u * row_step + off, buf + 4u * kStrip, buf + 5u * kStrip, chunk, tw7[5]);
            wasm_simd128_gf8_r2_fwd_oop(dst_base + 6u * row_step + off, dst_base + 7u * row_step + off, buf + 6u * kStrip, buf + 7u * kStrip, chunk, tw7[6]);
        }
    }

    static void gf8_r8_inv_xor_acc(uint8_t* acc_base, const uint8_t* tmp_base, size_t row_step,
                                   const uint8_t* tw7, size_t bytes) noexcept {
        constexpr size_t kStrip = 256u;
        alignas(64) uint8_t buf[8u * kStrip];
        for (size_t off = 0u; off < bytes; off += kStrip) {
            const size_t chunk = (bytes - off < kStrip) ? (bytes - off) : kStrip;
            wasm_simd128_gf8_r2_inv_oop(buf + 0u * kStrip, buf + 1u * kStrip, tmp_base + 0u * row_step + off, tmp_base + 1u * row_step + off, chunk, tw7[3]);
            wasm_simd128_gf8_r2_inv_oop(buf + 2u * kStrip, buf + 3u * kStrip, tmp_base + 2u * row_step + off, tmp_base + 3u * row_step + off, chunk, tw7[4]);
            wasm_simd128_gf8_r2_inv_oop(buf + 4u * kStrip, buf + 5u * kStrip, tmp_base + 4u * row_step + off, tmp_base + 5u * row_step + off, chunk, tw7[5]);
            wasm_simd128_gf8_r2_inv_oop(buf + 6u * kStrip, buf + 7u * kStrip, tmp_base + 6u * row_step + off, tmp_base + 7u * row_step + off, chunk, tw7[6]);
            gf8_r4_inv_xor_acc_strided(acc_base + 0u * row_step + off, 2u * row_step,
                                       buf + 0u * kStrip, 2u * kStrip, tw7[0], tw7[1], tw7[2], chunk);
            gf8_r4_inv_xor_acc_strided(acc_base + 1u * row_step + off, 2u * row_step,
                                       buf + 1u * kStrip, 2u * kStrip, tw7[0], tw7[1], tw7[2], chunk);
        }
    }

    template <bool Z02, bool Z01>
    CHEETAH_NOINLINE static void wasm_simd128_gf8_r4_inv_xor_acc_strided_t(
        uint8_t* __restrict acc_base, size_t acc_step,
        const uint8_t* __restrict tmp_base, size_t tmp_step,
        size_t bytes, uint8_t tw02, uint8_t tw01, uint8_t tw23) noexcept {
        [[maybe_unused]] const v128_t lo02 = Z02 ? wasm_i8x16_splat(0) : wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[tw02].lo));
        [[maybe_unused]] const v128_t hi02 = Z02 ? wasm_i8x16_splat(0) : wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[tw02].hi));
        [[maybe_unused]] const v128_t lo01 = Z01 ? wasm_i8x16_splat(0) : wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[tw01].lo));
        [[maybe_unused]] const v128_t hi01 = Z01 ? wasm_i8x16_splat(0) : wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[tw01].hi));
        const v128_t lo23 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[tw23].lo));
        const v128_t hi23 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[tw23].hi));
        const v128_t mask_0f = wasm_i8x16_splat(0x0F);
        const uint8_t* s0 = tmp_base;
        const uint8_t* s1 = tmp_base + tmp_step;
        const uint8_t* s2 = tmp_base + 2u * tmp_step;
        const uint8_t* s3 = tmp_base + 3u * tmp_step;
        uint8_t* d0 = acc_base;
        uint8_t* d1 = acc_base + acc_step;
        uint8_t* d2 = acc_base + 2u * acc_step;
        uint8_t* d3 = acc_base + 3u * acc_step;
        size_t i = 0u;
        for (; i + 16u <= bytes; i += 16u) {
            v128_t a0 = wasm_v128_load(static_cast<const void*>(s0 + i));
            v128_t a1 = wasm_v128_load(static_cast<const void*>(s1 + i));
            v128_t a2 = wasm_v128_load(static_cast<const void*>(s2 + i));
            v128_t a3 = wasm_v128_load(static_cast<const void*>(s3 + i));
            a1 = wasm_v128_xor(a1, a0);
            if constexpr (!Z01) a0 = wasm_v128_xor(a0, wasm_simd128_gf_mul_vec(a1, lo01, hi01, mask_0f));
            a3 = wasm_v128_xor(a3, a2);
            a2 = wasm_v128_xor(a2, wasm_simd128_gf_mul_vec(a3, lo23, hi23, mask_0f));
            a2 = wasm_v128_xor(a2, a0);
            a3 = wasm_v128_xor(a3, a1);
            if constexpr (!Z02) {
                a0 = wasm_v128_xor(a0, wasm_simd128_gf_mul_vec(a2, lo02, hi02, mask_0f));
                a1 = wasm_v128_xor(a1, wasm_simd128_gf_mul_vec(a3, lo02, hi02, mask_0f));
            }
            wasm_v128_store(static_cast<void*>(d0 + i), wasm_v128_xor(wasm_v128_load(static_cast<const void*>(d0 + i)), a0));
            wasm_v128_store(static_cast<void*>(d1 + i), wasm_v128_xor(wasm_v128_load(static_cast<const void*>(d1 + i)), a1));
            wasm_v128_store(static_cast<void*>(d2 + i), wasm_v128_xor(wasm_v128_load(static_cast<const void*>(d2 + i)), a2));
            wasm_v128_store(static_cast<void*>(d3 + i), wasm_v128_xor(wasm_v128_load(static_cast<const void*>(d3 + i)), a3));
        }
        if (i < bytes) {
            const NibblePair& e02 = kNibblePairTbl.entry[tw02];
            const NibblePair& e01 = kNibblePairTbl.entry[tw01];
            const NibblePair& e23 = kNibblePairTbl.entry[tw23];
            for (; i < bytes; ++i) {
                uint8_t a0 = s0[i], a1 = s1[i], a2 = s2[i], a3 = s3[i];
                a1 ^= a0;
                if constexpr (!Z01) a0 = static_cast<uint8_t>(a0 ^ e01.lo[a1 & 0x0Fu] ^ e01.hi[a1 >> 4u]);
                a3 ^= a2;
                a2 = static_cast<uint8_t>(a2 ^ e23.lo[a3 & 0x0Fu] ^ e23.hi[a3 >> 4u]);
                a2 ^= a0; a3 ^= a1;
                if constexpr (!Z02) {
                    a0 = static_cast<uint8_t>(a0 ^ e02.lo[a2 & 0x0Fu] ^ e02.hi[a2 >> 4u]);
                    a1 = static_cast<uint8_t>(a1 ^ e02.lo[a3 & 0x0Fu] ^ e02.hi[a3 >> 4u]);
                }
                d0[i] ^= a0; d1[i] ^= a1; d2[i] ^= a2; d3[i] ^= a3;
            }
        }
    }

    static void gf8_r4_inv_xor_acc_strided(uint8_t* __restrict acc_base, size_t acc_step,
                                           const uint8_t* __restrict tmp_base, size_t tmp_step,
                                           uint8_t tw02, uint8_t tw01, uint8_t tw23,
                                           size_t bytes) noexcept {
        if (tw02 == 0u) {
            if (tw01 == 0u) wasm_simd128_gf8_r4_inv_xor_acc_strided_t<true, true>(acc_base, acc_step, tmp_base, tmp_step, bytes, 0u, 0u, tw23);
            else wasm_simd128_gf8_r4_inv_xor_acc_strided_t<true, false>(acc_base, acc_step, tmp_base, tmp_step, bytes, 0u, tw01, tw23);
        } else {
            if (tw01 == 0u) wasm_simd128_gf8_r4_inv_xor_acc_strided_t<false, true>(acc_base, acc_step, tmp_base, tmp_step, bytes, tw02, 0u, tw23);
            else wasm_simd128_gf8_r4_inv_xor_acc_strided_t<false, false>(acc_base, acc_step, tmp_base, tmp_step, bytes, tw02, tw01, tw23);
        }
    }

    static void gf8_r4_inv_xor_acc(uint8_t* __restrict acc_base, const uint8_t* __restrict tmp_base,
                                   size_t row_step, uint8_t tw02, uint8_t tw01, uint8_t tw23,
                                   size_t bytes) noexcept {
        gf8_r4_inv_xor_acc_strided(acc_base, row_step, tmp_base, row_step, tw02, tw01, tw23, bytes);
    }

    template <bool Z02, bool Z01>
    CHEETAH_NOINLINE static void wasm_simd128_gf8_r4_inv_from_ptrs_t(
        uint8_t* __restrict dst_base, size_t dst_row_step,
        const uint8_t* const s[4], size_t src_off, size_t bytes,
        uint8_t tw02, uint8_t tw01, uint8_t tw23) noexcept {
        [[maybe_unused]] const v128_t lo02 = Z02 ? wasm_i8x16_splat(0) : wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[tw02].lo));
        [[maybe_unused]] const v128_t hi02 = Z02 ? wasm_i8x16_splat(0) : wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[tw02].hi));
        [[maybe_unused]] const v128_t lo01 = Z01 ? wasm_i8x16_splat(0) : wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[tw01].lo));
        [[maybe_unused]] const v128_t hi01 = Z01 ? wasm_i8x16_splat(0) : wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[tw01].hi));
        const v128_t lo23 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[tw23].lo));
        const v128_t hi23 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[tw23].hi));
        const v128_t mask_0f = wasm_i8x16_splat(0x0F);
        const uint8_t* s0 = s[0] ? (s[0] + src_off) : nullptr;
        const uint8_t* s1 = s[1] ? (s[1] + src_off) : nullptr;
        const uint8_t* s2 = s[2] ? (s[2] + src_off) : nullptr;
        const uint8_t* s3 = s[3] ? (s[3] + src_off) : nullptr;
        uint8_t* p0 = dst_base;
        uint8_t* p1 = dst_base + dst_row_step;
        uint8_t* p2 = dst_base + 2u * dst_row_step;
        uint8_t* p3 = dst_base + 3u * dst_row_step;
        size_t i = 0u;
        if (s0 && s1 && s2 && s3) {
            for (; i + 16u <= bytes; i += 16u) {
                v128_t a0 = wasm_v128_load(static_cast<const void*>(s0 + i));
                v128_t a1 = wasm_v128_load(static_cast<const void*>(s1 + i));
                v128_t a2 = wasm_v128_load(static_cast<const void*>(s2 + i));
                v128_t a3 = wasm_v128_load(static_cast<const void*>(s3 + i));
                a1 = wasm_v128_xor(a1, a0);
                if constexpr (!Z01) a0 = wasm_v128_xor(a0, wasm_simd128_gf_mul_vec(a1, lo01, hi01, mask_0f));
                a3 = wasm_v128_xor(a3, a2);
                a2 = wasm_v128_xor(a2, wasm_simd128_gf_mul_vec(a3, lo23, hi23, mask_0f));
                a2 = wasm_v128_xor(a2, a0);
                a3 = wasm_v128_xor(a3, a1);
                if constexpr (!Z02) {
                    a0 = wasm_v128_xor(a0, wasm_simd128_gf_mul_vec(a2, lo02, hi02, mask_0f));
                    a1 = wasm_v128_xor(a1, wasm_simd128_gf_mul_vec(a3, lo02, hi02, mask_0f));
                }
                wasm_v128_store(static_cast<void*>(p0 + i), a0);
                wasm_v128_store(static_cast<void*>(p1 + i), a1);
                wasm_v128_store(static_cast<void*>(p2 + i), a2);
                wasm_v128_store(static_cast<void*>(p3 + i), a3);
            }
        } else {
            const v128_t z = wasm_i8x16_splat(0);
            for (; i + 16u <= bytes; i += 16u) {
                v128_t a0 = s0 ? wasm_v128_load(static_cast<const void*>(s0 + i)) : z;
                v128_t a1 = s1 ? wasm_v128_load(static_cast<const void*>(s1 + i)) : z;
                v128_t a2 = s2 ? wasm_v128_load(static_cast<const void*>(s2 + i)) : z;
                v128_t a3 = s3 ? wasm_v128_load(static_cast<const void*>(s3 + i)) : z;
                a1 = wasm_v128_xor(a1, a0);
                if constexpr (!Z01) a0 = wasm_v128_xor(a0, wasm_simd128_gf_mul_vec(a1, lo01, hi01, mask_0f));
                a3 = wasm_v128_xor(a3, a2);
                a2 = wasm_v128_xor(a2, wasm_simd128_gf_mul_vec(a3, lo23, hi23, mask_0f));
                a2 = wasm_v128_xor(a2, a0);
                a3 = wasm_v128_xor(a3, a1);
                if constexpr (!Z02) {
                    a0 = wasm_v128_xor(a0, wasm_simd128_gf_mul_vec(a2, lo02, hi02, mask_0f));
                    a1 = wasm_v128_xor(a1, wasm_simd128_gf_mul_vec(a3, lo02, hi02, mask_0f));
                }
                wasm_v128_store(static_cast<void*>(p0 + i), a0);
                wasm_v128_store(static_cast<void*>(p1 + i), a1);
                wasm_v128_store(static_cast<void*>(p2 + i), a2);
                wasm_v128_store(static_cast<void*>(p3 + i), a3);
            }
        }
        if (i < bytes) {
            const NibblePair& e02 = kNibblePairTbl.entry[tw02];
            const NibblePair& e01 = kNibblePairTbl.entry[tw01];
            const NibblePair& e23 = kNibblePairTbl.entry[tw23];
            for (; i < bytes; ++i) {
                uint8_t a0 = s0 ? s0[i] : 0u;
                uint8_t a1 = s1 ? s1[i] : 0u;
                uint8_t a2 = s2 ? s2[i] : 0u;
                uint8_t a3 = s3 ? s3[i] : 0u;
                a1 ^= a0;
                if constexpr (!Z01) a0 = static_cast<uint8_t>(a0 ^ e01.lo[a1 & 0x0Fu] ^ e01.hi[a1 >> 4u]);
                a3 ^= a2;
                a2 = static_cast<uint8_t>(a2 ^ e23.lo[a3 & 0x0Fu] ^ e23.hi[a3 >> 4u]);
                a2 ^= a0; a3 ^= a1;
                if constexpr (!Z02) {
                    a0 = static_cast<uint8_t>(a0 ^ e02.lo[a2 & 0x0Fu] ^ e02.hi[a2 >> 4u]);
                    a1 = static_cast<uint8_t>(a1 ^ e02.lo[a3 & 0x0Fu] ^ e02.hi[a3 >> 4u]);
                }
                p0[i] = a0; p1[i] = a1; p2[i] = a2; p3[i] = a3;
            }
        }
    }

    static void gf8_r4_inv_from_ptrs(uint8_t* __restrict dst_base, size_t dst_row_step,
                                     const uint8_t* const s[4], size_t src_off, size_t bytes,
                                     uint8_t tw02, uint8_t tw01, uint8_t tw23) noexcept {
        if (tw02 == 0u) {
            if (tw01 == 0u) wasm_simd128_gf8_r4_inv_from_ptrs_t<true, true>(dst_base, dst_row_step, s, src_off, bytes, 0u, 0u, tw23);
            else wasm_simd128_gf8_r4_inv_from_ptrs_t<true, false>(dst_base, dst_row_step, s, src_off, bytes, 0u, tw01, tw23);
        } else {
            if (tw01 == 0u) wasm_simd128_gf8_r4_inv_from_ptrs_t<false, true>(dst_base, dst_row_step, s, src_off, bytes, tw02, 0u, tw23);
            else wasm_simd128_gf8_r4_inv_from_ptrs_t<false, false>(dst_base, dst_row_step, s, src_off, bytes, tw02, tw01, tw23);
        }
    }

    template <bool Z02, bool Z01>
    CHEETAH_NOINLINE static void wasm_simd128_gf8_r4_fwd_to_ptrs_t(
        uint8_t* const d[4], size_t dst_off,
        const uint8_t* __restrict src_base, size_t src_row_step, size_t bytes,
        uint8_t tw02, uint8_t tw01, uint8_t tw23) noexcept {
        [[maybe_unused]] const v128_t lo02 = Z02 ? wasm_i8x16_splat(0) : wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[tw02].lo));
        [[maybe_unused]] const v128_t hi02 = Z02 ? wasm_i8x16_splat(0) : wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[tw02].hi));
        [[maybe_unused]] const v128_t lo01 = Z01 ? wasm_i8x16_splat(0) : wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[tw01].lo));
        [[maybe_unused]] const v128_t hi01 = Z01 ? wasm_i8x16_splat(0) : wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[tw01].hi));
        const v128_t lo23 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[tw23].lo));
        const v128_t hi23 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[tw23].hi));
        const v128_t mask_0f = wasm_i8x16_splat(0x0F);
        const uint8_t* p0 = src_base;
        const uint8_t* p1 = src_base + src_row_step;
        const uint8_t* p2 = src_base + 2u * src_row_step;
        const uint8_t* p3 = src_base + 3u * src_row_step;
        uint8_t* d0 = d[0] ? (d[0] + dst_off) : nullptr;
        uint8_t* d1 = d[1] ? (d[1] + dst_off) : nullptr;
        uint8_t* d2 = d[2] ? (d[2] + dst_off) : nullptr;
        uint8_t* d3 = d[3] ? (d[3] + dst_off) : nullptr;
        size_t i = 0u;
        if (d0 && d1 && d2 && d3) {
            for (; i + 16u <= bytes; i += 16u) {
                v128_t a0 = wasm_v128_load(static_cast<const void*>(p0 + i));
                v128_t a1 = wasm_v128_load(static_cast<const void*>(p1 + i));
                v128_t a2 = wasm_v128_load(static_cast<const void*>(p2 + i));
                v128_t a3 = wasm_v128_load(static_cast<const void*>(p3 + i));
                if constexpr (!Z02) {
                    a0 = wasm_v128_xor(a0, wasm_simd128_gf_mul_vec(a2, lo02, hi02, mask_0f));
                    a1 = wasm_v128_xor(a1, wasm_simd128_gf_mul_vec(a3, lo02, hi02, mask_0f));
                }
                a2 = wasm_v128_xor(a2, a0);
                a3 = wasm_v128_xor(a3, a1);
                if constexpr (!Z01) a0 = wasm_v128_xor(a0, wasm_simd128_gf_mul_vec(a1, lo01, hi01, mask_0f));
                a1 = wasm_v128_xor(a1, a0);
                a2 = wasm_v128_xor(a2, wasm_simd128_gf_mul_vec(a3, lo23, hi23, mask_0f));
                a3 = wasm_v128_xor(a3, a2);
                wasm_v128_store(static_cast<void*>(d0 + i), a0);
                wasm_v128_store(static_cast<void*>(d1 + i), a1);
                wasm_v128_store(static_cast<void*>(d2 + i), a2);
                wasm_v128_store(static_cast<void*>(d3 + i), a3);
            }
        } else {
            for (; i + 16u <= bytes; i += 16u) {
                v128_t a0 = wasm_v128_load(static_cast<const void*>(p0 + i));
                v128_t a1 = wasm_v128_load(static_cast<const void*>(p1 + i));
                v128_t a2 = wasm_v128_load(static_cast<const void*>(p2 + i));
                v128_t a3 = wasm_v128_load(static_cast<const void*>(p3 + i));
                if constexpr (!Z02) {
                    a0 = wasm_v128_xor(a0, wasm_simd128_gf_mul_vec(a2, lo02, hi02, mask_0f));
                    a1 = wasm_v128_xor(a1, wasm_simd128_gf_mul_vec(a3, lo02, hi02, mask_0f));
                }
                a2 = wasm_v128_xor(a2, a0);
                a3 = wasm_v128_xor(a3, a1);
                if constexpr (!Z01) a0 = wasm_v128_xor(a0, wasm_simd128_gf_mul_vec(a1, lo01, hi01, mask_0f));
                a1 = wasm_v128_xor(a1, a0);
                a2 = wasm_v128_xor(a2, wasm_simd128_gf_mul_vec(a3, lo23, hi23, mask_0f));
                a3 = wasm_v128_xor(a3, a2);
                if (d0) wasm_v128_store(static_cast<void*>(d0 + i), a0);
                if (d1) wasm_v128_store(static_cast<void*>(d1 + i), a1);
                if (d2) wasm_v128_store(static_cast<void*>(d2 + i), a2);
                if (d3) wasm_v128_store(static_cast<void*>(d3 + i), a3);
            }
        }
        if (i < bytes) {
            const NibblePair& e02 = kNibblePairTbl.entry[tw02];
            const NibblePair& e01 = kNibblePairTbl.entry[tw01];
            const NibblePair& e23 = kNibblePairTbl.entry[tw23];
            for (; i < bytes; ++i) {
                uint8_t a0 = p0[i], a1 = p1[i], a2 = p2[i], a3 = p3[i];
                if constexpr (!Z02) {
                    a0 = static_cast<uint8_t>(a0 ^ e02.lo[a2 & 0x0Fu] ^ e02.hi[a2 >> 4u]);
                    a1 = static_cast<uint8_t>(a1 ^ e02.lo[a3 & 0x0Fu] ^ e02.hi[a3 >> 4u]);
                }
                a2 ^= a0; a3 ^= a1;
                if constexpr (!Z01) a0 = static_cast<uint8_t>(a0 ^ e01.lo[a1 & 0x0Fu] ^ e01.hi[a1 >> 4u]);
                a1 ^= a0;
                a2 = static_cast<uint8_t>(a2 ^ e23.lo[a3 & 0x0Fu] ^ e23.hi[a3 >> 4u]);
                a3 ^= a2;
                if (d0) d0[i] = a0;
                if (d1) d1[i] = a1;
                if (d2) d2[i] = a2;
                if (d3) d3[i] = a3;
            }
        }
    }

    static void gf8_r4_fwd_to_ptrs(uint8_t* const d[4], size_t dst_off,
                                   const uint8_t* __restrict src_base, size_t src_row_step,
                                   size_t bytes, uint8_t tw02, uint8_t tw01, uint8_t tw23) noexcept {
        if (tw02 == 0u) {
            if (tw01 == 0u) wasm_simd128_gf8_r4_fwd_to_ptrs_t<true, true>(d, dst_off, src_base, src_row_step, bytes, 0u, 0u, tw23);
            else wasm_simd128_gf8_r4_fwd_to_ptrs_t<true, false>(d, dst_off, src_base, src_row_step, bytes, 0u, tw01, tw23);
        } else {
            if (tw01 == 0u) wasm_simd128_gf8_r4_fwd_to_ptrs_t<false, true>(d, dst_off, src_base, src_row_step, bytes, tw02, 0u, tw23);
            else wasm_simd128_gf8_r4_fwd_to_ptrs_t<false, false>(d, dst_off, src_base, src_row_step, bytes, tw02, tw01, tw23);
        }
    }

    // ========================================================================
    // 1-Pass Zero-Spill GF(2^32) / GF(2^16) Tower Butterflies & Scale Kernels
    // ========================================================================

    static CHEETAH_FORCE_INLINE void wasm_simd128_gf16_mul_128_onthefly(
        v128_t a0, v128_t a1, const NibblePair* tbl,
        const cheetah_core::TowerTwiddle& m, v128_t mask_0f,
        v128_t& out0, v128_t& out1) noexcept {
        const v128_t lo_a = wasm_v128_and(a0, mask_0f);
        const v128_t hi_a = wasm_u8x16_shr(a0, 4);
        const v128_t p0 = wasm_v128_xor(
            wasm_simd128_swizzle(wasm_v128_load(static_cast<const void*>(tbl[m.k0].lo)), lo_a),
            wasm_simd128_swizzle(wasm_v128_load(static_cast<const void*>(tbl[m.k0].hi)), hi_a));
        const v128_t lo_b = wasm_v128_and(a1, mask_0f);
        const v128_t hi_b = wasm_u8x16_shr(a1, 4);
        const v128_t p1 = wasm_v128_xor(
            wasm_simd128_swizzle(wasm_v128_load(static_cast<const void*>(tbl[m.k1].lo)), lo_b),
            wasm_simd128_swizzle(wasm_v128_load(static_cast<const void*>(tbl[m.k1].hi)), hi_b));
        out0 = wasm_v128_xor(p0, p1);
        const v128_t lo_s = wasm_v128_xor(lo_a, lo_b);
        const v128_t hi_s = wasm_v128_xor(hi_a, hi_b);
        const v128_t p2 = wasm_v128_xor(
            wasm_simd128_swizzle(wasm_v128_load(static_cast<const void*>(tbl[m.k2].lo)), lo_s),
            wasm_simd128_swizzle(wasm_v128_load(static_cast<const void*>(tbl[m.k2].hi)), hi_s));
        out1 = wasm_v128_xor(p0, p2);
    }

    static CHEETAH_FORCE_INLINE void wasm_simd128_tw32_mul_128(
        v128_t a0, v128_t a1, v128_t a2, v128_t a3,
        const NibblePair* tbl, const cheetah_core::Tower32Twiddle& tw, v128_t mask_0f,
        v128_t& c0, v128_t& c1, v128_t& c2, v128_t& c3) noexcept {
        tbl = wasm_simd128_pin_ptr(tbl);
        if (tw.kind == cheetah_core::Twiddle32Kind::ImaginaryV) {
            const v128_t s0 = wasm_v128_xor(a0, a2);
            const v128_t s1 = wasm_v128_xor(a1, a3);
            wasm_simd128_gf16_mul_128_onthefly(a2, a3, tbl, tw.m1, mask_0f, c0, c1);
            wasm_simd128_gf16_mul_128_onthefly(s0, s1, tbl, tw.m2, mask_0f, c2, c3);
            return;
        }
        v128_t p0_lo, p0_hi;
        wasm_simd128_gf16_mul_128_onthefly(a0, a1, tbl, tw.m0, mask_0f, p0_lo, p0_hi);
        a0 = wasm_v128_xor(a0, a2);
        a1 = wasm_v128_xor(a1, a3);
        v128_t p1_lo, p1_hi;
        wasm_simd128_gf16_mul_128_onthefly(a2, a3, tbl, tw.m1, mask_0f, p1_lo, p1_hi);
        c0 = wasm_v128_xor(p0_lo, p1_lo);
        c1 = wasm_v128_xor(p0_hi, p1_hi);
        if (tw.kind == cheetah_core::Twiddle32Kind::DiagonalV) {
            c2 = p0_lo;
            c3 = p0_hi;
            return;
        }
        v128_t p2_lo, p2_hi;
        wasm_simd128_gf16_mul_128_onthefly(a0, a1, tbl, tw.m2, mask_0f, p2_lo, p2_hi);
        c2 = wasm_v128_xor(p0_lo, p2_lo);
        c3 = wasm_v128_xor(p0_hi, p2_hi);
    }

    CHEETAH_NOINLINE static void tower32_scale(uint8_t* dst, const uint8_t* src,
                                               const cheetah_core::Tower32Twiddle& tw,
                                               size_t bytes) noexcept {
        using cheetah_core::Twiddle32Kind;
        if (tw.kind == Twiddle32Kind::Zero) { std::memset(dst, 0, bytes); return; }
        if (tw.kind == Twiddle32Kind::One) { if (dst != src) std::memcpy(dst, src, bytes); return; }
        if (tw.kind == Twiddle32Kind::GF256) { scale_buf(dst, src, bytes, tw.m0.k0); return; }
        if (tw.kind == Twiddle32Kind::GF65536) {
            tower_scale_planar_general(dst, src, tw.m0.k0, tw.m0.k1, tw.m0.k2, bytes);
            return;
        }
        const NibblePair* tbl = kNibblePairTbl.entry;
        const v128_t mask_0f = wasm_i8x16_splat(0x0F);
        for (size_t off = 0u; off + 128u <= bytes; off += 128u) {
            for (size_t lane = 0u; lane < 32u; lane += 16u) {
                const uint8_t* sp = src + off + lane;
                uint8_t* dp = dst + off + lane;
                v128_t c0, c1, c2, c3;
                wasm_simd128_tw32_mul_128(
                    wasm_v128_load(static_cast<const void*>(sp)),
                    wasm_v128_load(static_cast<const void*>(sp + 32u)),
                    wasm_v128_load(static_cast<const void*>(sp + 64u)),
                    wasm_v128_load(static_cast<const void*>(sp + 96u)),
                    tbl, tw, mask_0f, c0, c1, c2, c3);
                wasm_v128_store(static_cast<void*>(dp), c0);
                wasm_v128_store(static_cast<void*>(dp + 32u), c1);
                wasm_v128_store(static_cast<void*>(dp + 64u), c2);
                wasm_v128_store(static_cast<void*>(dp + 96u), c3);
            }
        }
    }

    CHEETAH_NOINLINE static void tower32_scale_xor(uint8_t* __restrict dst,
                                                   const uint8_t* __restrict src,
                                                   const cheetah_core::Tower32Twiddle& tw,
                                                   size_t bytes) noexcept {
        using cheetah_core::Twiddle32Kind;
        if (tw.kind == Twiddle32Kind::Zero) return;
        if (tw.kind == Twiddle32Kind::One) { xor_buf(dst, src, bytes); return; }
        if (tw.kind == Twiddle32Kind::GF256) { scale_xor_buf(dst, src, bytes, tw.m0.k0); return; }
        if (tw.kind == Twiddle32Kind::GF65536) {
            tower_scale_xor_planar_general(dst, src, tw.m0.k0, tw.m0.k1, tw.m0.k2, bytes);
            return;
        }
        const NibblePair* tbl = kNibblePairTbl.entry;
        const v128_t mask_0f = wasm_i8x16_splat(0x0F);
        for (size_t off = 0u; off + 128u <= bytes; off += 128u) {
            for (size_t lane = 0u; lane < 32u; lane += 16u) {
                const uint8_t* sp = src + off + lane;
                uint8_t* dp = dst + off + lane;
                v128_t c0, c1, c2, c3;
                wasm_simd128_tw32_mul_128(
                    wasm_v128_load(static_cast<const void*>(sp)),
                    wasm_v128_load(static_cast<const void*>(sp + 32u)),
                    wasm_v128_load(static_cast<const void*>(sp + 64u)),
                    wasm_v128_load(static_cast<const void*>(sp + 96u)),
                    tbl, tw, mask_0f, c0, c1, c2, c3);
                wasm_v128_store(static_cast<void*>(dp), wasm_v128_xor(wasm_v128_load(static_cast<const void*>(dp)), c0));
                wasm_v128_store(static_cast<void*>(dp + 32u), wasm_v128_xor(wasm_v128_load(static_cast<const void*>(dp + 32u)), c1));
                wasm_v128_store(static_cast<void*>(dp + 64u), wasm_v128_xor(wasm_v128_load(static_cast<const void*>(dp + 64u)), c2));
                wasm_v128_store(static_cast<void*>(dp + 96u), wasm_v128_xor(wasm_v128_load(static_cast<const void*>(dp + 96u)), c3));
            }
        }
    }

    CHEETAH_NOINLINE static void tower32_r2_fwd(uint8_t* __restrict x, uint8_t* __restrict y,
                                                const cheetah_core::Tower32Twiddle& tw,
                                                size_t bytes) noexcept {
        using cheetah_core::Twiddle32Kind;
        if (tw.kind == Twiddle32Kind::Zero) { xor_buf(y, x, bytes); return; }
        if (tw.kind == Twiddle32Kind::One) { gf8_r2_fwd(x, y, bytes, 1u); return; }
        if (tw.kind == Twiddle32Kind::GF256) { gf8_r2_fwd(x, y, bytes, tw.m0.k0); return; }
        if (tw.kind == Twiddle32Kind::GF65536) {
            tower_r2_fwd_planar_general(x, y, tw.m0.k0, tw.m0.k1, tw.m0.k2, bytes);
            return;
        }
        const NibblePair* tbl = kNibblePairTbl.entry;
        const v128_t mask_0f = wasm_i8x16_splat(0x0F);
        for (size_t off = 0u; off + 128u <= bytes; off += 128u) {
            for (size_t lane = 0u; lane < 32u; lane += 16u) {
                uint8_t* xp = x + off + lane;
                uint8_t* yp = y + off + lane;
                v128_t c0, c1, c2, c3;
                wasm_simd128_tw32_mul_128(
                    wasm_v128_load(static_cast<const void*>(yp)),
                    wasm_v128_load(static_cast<const void*>(yp + 32u)),
                    wasm_v128_load(static_cast<const void*>(yp + 64u)),
                    wasm_v128_load(static_cast<const void*>(yp + 96u)),
                    tbl, tw, mask_0f, c0, c1, c2, c3);
                const v128_t nx0 = wasm_v128_xor(wasm_v128_load(static_cast<const void*>(xp)), c0);
                wasm_v128_store(static_cast<void*>(xp), nx0);
                wasm_v128_store(static_cast<void*>(yp), wasm_v128_xor(nx0, wasm_v128_load(static_cast<const void*>(yp))));
                const v128_t nx1 = wasm_v128_xor(wasm_v128_load(static_cast<const void*>(xp + 32u)), c1);
                wasm_v128_store(static_cast<void*>(xp + 32u), nx1);
                wasm_v128_store(static_cast<void*>(yp + 32u), wasm_v128_xor(nx1, wasm_v128_load(static_cast<const void*>(yp + 32u))));
                const v128_t nx2 = wasm_v128_xor(wasm_v128_load(static_cast<const void*>(xp + 64u)), c2);
                wasm_v128_store(static_cast<void*>(xp + 64u), nx2);
                wasm_v128_store(static_cast<void*>(yp + 64u), wasm_v128_xor(nx2, wasm_v128_load(static_cast<const void*>(yp + 64u))));
                const v128_t nx3 = wasm_v128_xor(wasm_v128_load(static_cast<const void*>(xp + 96u)), c3);
                wasm_v128_store(static_cast<void*>(xp + 96u), nx3);
                wasm_v128_store(static_cast<void*>(yp + 96u), wasm_v128_xor(nx3, wasm_v128_load(static_cast<const void*>(yp + 96u))));
            }
        }
    }

    CHEETAH_NOINLINE static void tower32_r2_inv(uint8_t* __restrict x, uint8_t* __restrict y,
                                                const cheetah_core::Tower32Twiddle& tw,
                                                size_t bytes) noexcept {
        using cheetah_core::Twiddle32Kind;
        if (tw.kind == Twiddle32Kind::Zero) { xor_buf(y, x, bytes); return; }
        if (tw.kind == Twiddle32Kind::One) { gf8_r2_inv(x, y, bytes, 1u); return; }
        if (tw.kind == Twiddle32Kind::GF256) { gf8_r2_inv(x, y, bytes, tw.m0.k0); return; }
        if (tw.kind == Twiddle32Kind::GF65536) {
            tower_r2_inv_planar_general(x, y, tw.m0.k0, tw.m0.k1, tw.m0.k2, bytes);
            return;
        }
        const NibblePair* tbl = kNibblePairTbl.entry;
        const v128_t mask_0f = wasm_i8x16_splat(0x0F);
        for (size_t off = 0u; off + 128u <= bytes; off += 128u) {
            for (size_t lane = 0u; lane < 32u; lane += 16u) {
                uint8_t* xp = x + off + lane;
                uint8_t* yp = y + off + lane;
                const v128_t ny0 = wasm_v128_xor(wasm_v128_load(static_cast<const void*>(xp)), wasm_v128_load(static_cast<const void*>(yp)));
                const v128_t ny1 = wasm_v128_xor(wasm_v128_load(static_cast<const void*>(xp + 32u)), wasm_v128_load(static_cast<const void*>(yp + 32u)));
                const v128_t ny2 = wasm_v128_xor(wasm_v128_load(static_cast<const void*>(xp + 64u)), wasm_v128_load(static_cast<const void*>(yp + 64u)));
                const v128_t ny3 = wasm_v128_xor(wasm_v128_load(static_cast<const void*>(xp + 96u)), wasm_v128_load(static_cast<const void*>(yp + 96u)));
                wasm_v128_store(static_cast<void*>(yp), ny0);
                wasm_v128_store(static_cast<void*>(yp + 32u), ny1);
                wasm_v128_store(static_cast<void*>(yp + 64u), ny2);
                wasm_v128_store(static_cast<void*>(yp + 96u), ny3);
                v128_t c0, c1, c2, c3;
                wasm_simd128_tw32_mul_128(ny0, ny1, ny2, ny3, tbl, tw, mask_0f, c0, c1, c2, c3);
                wasm_v128_store(static_cast<void*>(xp), wasm_v128_xor(wasm_v128_load(static_cast<const void*>(xp)), c0));
                wasm_v128_store(static_cast<void*>(xp + 32u), wasm_v128_xor(wasm_v128_load(static_cast<const void*>(xp + 32u)), c1));
                wasm_v128_store(static_cast<void*>(xp + 64u), wasm_v128_xor(wasm_v128_load(static_cast<const void*>(xp + 64u)), c2));
                wasm_v128_store(static_cast<void*>(xp + 96u), wasm_v128_xor(wasm_v128_load(static_cast<const void*>(xp + 96u)), c3));
            }
        }
    }

    CHEETAH_NOINLINE static void tower32_st0_inv_pair(uint8_t* __restrict dx, uint8_t* __restrict dy,
                                                      const uint8_t* __restrict sx, const uint8_t* __restrict sy,
                                                      const cheetah_core::Tower32Twiddle& tw,
                                                      size_t bytes) noexcept {
        using cheetah_core::Twiddle32Kind;
        if (tw.kind == Twiddle32Kind::Zero) {
            for (size_t off = 0u; off + 32u <= bytes; off += 32u) {
                const v128_t a0 = wasm_v128_load(static_cast<const void*>(sx + off));
                const v128_t a1 = wasm_v128_load(static_cast<const void*>(sx + off + 16u));
                const v128_t b0 = wasm_v128_load(static_cast<const void*>(sy + off));
                const v128_t b1 = wasm_v128_load(static_cast<const void*>(sy + off + 16u));
                wasm_v128_store(static_cast<void*>(dx + off), a0);
                wasm_v128_store(static_cast<void*>(dy + off), wasm_v128_xor(a0, b0));
                wasm_v128_store(static_cast<void*>(dx + off + 16u), a1);
                wasm_v128_store(static_cast<void*>(dy + off + 16u), wasm_v128_xor(a1, b1));
            }
            return;
        }
        if (tw.kind == Twiddle32Kind::One) {
            for (size_t off = 0u; off + 32u <= bytes; off += 32u) {
                const v128_t a0 = wasm_v128_load(static_cast<const void*>(sx + off));
                const v128_t a1 = wasm_v128_load(static_cast<const void*>(sx + off + 16u));
                const v128_t b0 = wasm_v128_load(static_cast<const void*>(sy + off));
                const v128_t b1 = wasm_v128_load(static_cast<const void*>(sy + off + 16u));
                wasm_v128_store(static_cast<void*>(dx + off), b0);
                wasm_v128_store(static_cast<void*>(dy + off), wasm_v128_xor(a0, b0));
                wasm_v128_store(static_cast<void*>(dx + off + 16u), b1);
                wasm_v128_store(static_cast<void*>(dy + off + 16u), wasm_v128_xor(a1, b1));
            }
            return;
        }
        const v128_t mask_0f = wasm_i8x16_splat(0x0F);
        if (tw.kind == Twiddle32Kind::GF256) {
            const v128_t lo = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[tw.m0.k0].lo));
            const v128_t hi = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[tw.m0.k0].hi));
            for (size_t off = 0u; off + 32u <= bytes; off += 32u) {
                const v128_t a0 = wasm_v128_load(static_cast<const void*>(sx + off));
                const v128_t a1 = wasm_v128_load(static_cast<const void*>(sx + off + 16u));
                const v128_t ny0 = wasm_v128_xor(a0, wasm_v128_load(static_cast<const void*>(sy + off)));
                const v128_t ny1 = wasm_v128_xor(a1, wasm_v128_load(static_cast<const void*>(sy + off + 16u)));
                wasm_v128_store(static_cast<void*>(dy + off), ny0);
                wasm_v128_store(static_cast<void*>(dx + off), wasm_v128_xor(a0, wasm_simd128_gf_mul_vec(ny0, lo, hi, mask_0f)));
                wasm_v128_store(static_cast<void*>(dy + off + 16u), ny1);
                wasm_v128_store(static_cast<void*>(dx + off + 16u), wasm_v128_xor(a1, wasm_simd128_gf_mul_vec(ny1, lo, hi, mask_0f)));
            }
            return;
        }
        if (tw.kind == Twiddle32Kind::GF65536) {
            const v128_t lo0 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[tw.m0.k0].lo));
            const v128_t hi0 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[tw.m0.k0].hi));
            const v128_t lo1 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[tw.m0.k1].lo));
            const v128_t hi1 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[tw.m0.k1].hi));
            const v128_t lo2 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[tw.m0.k2].lo));
            const v128_t hi2 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[tw.m0.k2].hi));
            for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
                for (size_t lane = 0u; lane < 32u; lane += 16u) {
                    const v128_t x0 = wasm_v128_load(static_cast<const void*>(sx + off + lane));
                    const v128_t ny0 = wasm_v128_xor(x0, wasm_v128_load(static_cast<const void*>(sy + off + lane)));
                    wasm_v128_store(static_cast<void*>(dy + off + lane), ny0);
                    const v128_t lo_a = wasm_v128_and(ny0, mask_0f);
                    const v128_t hi_a = wasm_u8x16_shr(ny0, 4);
                    const v128_t p0 = wasm_v128_xor(wasm_simd128_swizzle(lo0, lo_a), wasm_simd128_swizzle(hi0, hi_a));
                    const v128_t x1 = wasm_v128_load(static_cast<const void*>(sx + off + 32u + lane));
                    const v128_t ny1 = wasm_v128_xor(x1, wasm_v128_load(static_cast<const void*>(sy + off + 32u + lane)));
                    wasm_v128_store(static_cast<void*>(dy + off + 32u + lane), ny1);
                    const v128_t lo_b = wasm_v128_and(ny1, mask_0f);
                    const v128_t p1_lo = wasm_simd128_swizzle(lo1, lo_b);
                    const v128_t lo_s = wasm_v128_xor(lo_a, lo_b);
                    const v128_t hi_b = wasm_u8x16_shr(ny1, 4);
                    const v128_t p1 = wasm_v128_xor(p1_lo, wasm_simd128_swizzle(hi1, hi_b));
                    const v128_t hi_s = wasm_v128_xor(hi_a, hi_b);
                    wasm_v128_store(static_cast<void*>(dx + off + lane), wasm_v128_xor(x0, wasm_v128_xor(p0, p1)));
                    const v128_t p2 = wasm_v128_xor(wasm_simd128_swizzle(lo2, lo_s), wasm_simd128_swizzle(hi2, hi_s));
                    wasm_v128_store(static_cast<void*>(dx + off + 32u + lane), wasm_v128_xor(x1, wasm_v128_xor(p0, p2)));
                }
            }
            return;
        }
        const NibblePair* tbl = kNibblePairTbl.entry;
        for (size_t off = 0u; off + 128u <= bytes; off += 128u) {
            for (size_t lane = 0u; lane < 32u; lane += 16u) {
                const uint8_t* sxp = sx + off + lane;
                const uint8_t* syp = sy + off + lane;
                uint8_t* dxp = dx + off + lane;
                uint8_t* dyp = dy + off + lane;
                const v128_t ny0 = wasm_v128_xor(wasm_v128_load(static_cast<const void*>(sxp)), wasm_v128_load(static_cast<const void*>(syp)));
                const v128_t ny1 = wasm_v128_xor(wasm_v128_load(static_cast<const void*>(sxp + 32u)), wasm_v128_load(static_cast<const void*>(syp + 32u)));
                const v128_t ny2 = wasm_v128_xor(wasm_v128_load(static_cast<const void*>(sxp + 64u)), wasm_v128_load(static_cast<const void*>(syp + 64u)));
                const v128_t ny3 = wasm_v128_xor(wasm_v128_load(static_cast<const void*>(sxp + 96u)), wasm_v128_load(static_cast<const void*>(syp + 96u)));
                wasm_v128_store(static_cast<void*>(dyp), ny0);
                wasm_v128_store(static_cast<void*>(dyp + 32u), ny1);
                wasm_v128_store(static_cast<void*>(dyp + 64u), ny2);
                wasm_v128_store(static_cast<void*>(dyp + 96u), ny3);
                v128_t c0, c1, c2, c3;
                wasm_simd128_tw32_mul_128(ny0, ny1, ny2, ny3, tbl, tw, mask_0f, c0, c1, c2, c3);
                wasm_v128_store(static_cast<void*>(dxp), wasm_v128_xor(wasm_v128_load(static_cast<const void*>(sxp)), c0));
                wasm_v128_store(static_cast<void*>(dxp + 32u), wasm_v128_xor(wasm_v128_load(static_cast<const void*>(sxp + 32u)), c1));
                wasm_v128_store(static_cast<void*>(dxp + 64u), wasm_v128_xor(wasm_v128_load(static_cast<const void*>(sxp + 64u)), c2));
                wasm_v128_store(static_cast<void*>(dxp + 96u), wasm_v128_xor(wasm_v128_load(static_cast<const void*>(sxp + 96u)), c3));
            }
        }
    }

    CHEETAH_NOINLINE static void tower32_st0_fwd_pair(uint8_t* __restrict dx, uint8_t* __restrict dy,
                                                      const uint8_t* __restrict sx, const uint8_t* __restrict sy,
                                                      const cheetah_core::Tower32Twiddle& tw,
                                                      size_t bytes) noexcept {
        using cheetah_core::Twiddle32Kind;
        if (tw.kind == Twiddle32Kind::Zero) {
            if (!dy) { std::memcpy(dx, sx, bytes); return; }
            for (size_t off = 0u; off + 32u <= bytes; off += 32u) {
                const v128_t a0 = wasm_v128_load(static_cast<const void*>(sx + off));
                const v128_t a1 = wasm_v128_load(static_cast<const void*>(sx + off + 16u));
                const v128_t b0 = wasm_v128_load(static_cast<const void*>(sy + off));
                const v128_t b1 = wasm_v128_load(static_cast<const void*>(sy + off + 16u));
                wasm_v128_store(static_cast<void*>(dx + off), a0);
                wasm_v128_store(static_cast<void*>(dy + off), wasm_v128_xor(a0, b0));
                wasm_v128_store(static_cast<void*>(dx + off + 16u), a1);
                wasm_v128_store(static_cast<void*>(dy + off + 16u), wasm_v128_xor(a1, b1));
            }
            return;
        }
        if (tw.kind == Twiddle32Kind::One) {
            for (size_t off = 0u; off + 32u <= bytes; off += 32u) {
                const v128_t a0 = wasm_v128_load(static_cast<const void*>(sx + off));
                const v128_t a1 = wasm_v128_load(static_cast<const void*>(sx + off + 16u));
                const v128_t b0 = wasm_v128_load(static_cast<const void*>(sy + off));
                const v128_t b1 = wasm_v128_load(static_cast<const void*>(sy + off + 16u));
                wasm_v128_store(static_cast<void*>(dx + off), wasm_v128_xor(a0, b0));
                wasm_v128_store(static_cast<void*>(dx + off + 16u), wasm_v128_xor(a1, b1));
                if (dy) {
                    wasm_v128_store(static_cast<void*>(dy + off), a0);
                    wasm_v128_store(static_cast<void*>(dy + off + 16u), a1);
                }
            }
            return;
        }
        const v128_t mask_0f = wasm_i8x16_splat(0x0F);
        if (tw.kind == Twiddle32Kind::GF256) {
            const v128_t lo = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[tw.m0.k0].lo));
            const v128_t hi = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[tw.m0.k0].hi));
            for (size_t off = 0u; off + 32u <= bytes; off += 32u) {
                const v128_t a0 = wasm_v128_load(static_cast<const void*>(sx + off));
                const v128_t a1 = wasm_v128_load(static_cast<const void*>(sx + off + 16u));
                const v128_t b0 = wasm_v128_load(static_cast<const void*>(sy + off));
                const v128_t b1 = wasm_v128_load(static_cast<const void*>(sy + off + 16u));
                const v128_t nx0 = wasm_v128_xor(a0, wasm_simd128_gf_mul_vec(b0, lo, hi, mask_0f));
                const v128_t nx1 = wasm_v128_xor(a1, wasm_simd128_gf_mul_vec(b1, lo, hi, mask_0f));
                wasm_v128_store(static_cast<void*>(dx + off), nx0);
                wasm_v128_store(static_cast<void*>(dx + off + 16u), nx1);
                if (dy) {
                    wasm_v128_store(static_cast<void*>(dy + off), wasm_v128_xor(nx0, b0));
                    wasm_v128_store(static_cast<void*>(dy + off + 16u), wasm_v128_xor(nx1, b1));
                }
            }
            return;
        }
        if (tw.kind == Twiddle32Kind::GF65536) {
            const v128_t lo0 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[tw.m0.k0].lo));
            const v128_t hi0 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[tw.m0.k0].hi));
            const v128_t lo1 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[tw.m0.k1].lo));
            const v128_t hi1 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[tw.m0.k1].hi));
            const v128_t lo2 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[tw.m0.k2].lo));
            const v128_t hi2 = wasm_v128_load(static_cast<const void*>(kNibblePairTbl.entry[tw.m0.k2].hi));
            for (size_t off = 0u; off + 64u <= bytes; off += 64u) {
                for (size_t lane = 0u; lane < 32u; lane += 16u) {
                    const v128_t y0 = wasm_v128_load(static_cast<const void*>(sy + off + lane));
                    const v128_t lo_a = wasm_v128_and(y0, mask_0f);
                    const v128_t hi_a = wasm_u8x16_shr(y0, 4);
                    const v128_t p0 = wasm_v128_xor(wasm_simd128_swizzle(lo0, lo_a), wasm_simd128_swizzle(hi0, hi_a));
                    const v128_t y1 = wasm_v128_load(static_cast<const void*>(sy + off + 32u + lane));
                    const v128_t lo_b = wasm_v128_and(y1, mask_0f);
                    const v128_t p1_lo = wasm_simd128_swizzle(lo1, lo_b);
                    const v128_t lo_s = wasm_v128_xor(lo_a, lo_b);
                    const v128_t hi_b = wasm_u8x16_shr(y1, 4);
                    const v128_t p1 = wasm_v128_xor(p1_lo, wasm_simd128_swizzle(hi1, hi_b));
                    const v128_t hi_s = wasm_v128_xor(hi_a, hi_b);
                    const v128_t nx0 = wasm_v128_xor(wasm_v128_load(static_cast<const void*>(sx + off + lane)), wasm_v128_xor(p0, p1));
                    wasm_v128_store(static_cast<void*>(dx + off + lane), nx0);
                    if (dy) wasm_v128_store(static_cast<void*>(dy + off + lane), wasm_v128_xor(nx0, y0));
                    const v128_t p2 = wasm_v128_xor(wasm_simd128_swizzle(lo2, lo_s), wasm_simd128_swizzle(hi2, hi_s));
                    const v128_t nx1 = wasm_v128_xor(wasm_v128_load(static_cast<const void*>(sx + off + 32u + lane)), wasm_v128_xor(p0, p2));
                    wasm_v128_store(static_cast<void*>(dx + off + 32u + lane), nx1);
                    if (dy) wasm_v128_store(static_cast<void*>(dy + off + 32u + lane), wasm_v128_xor(nx1, y1));
                }
            }
            return;
        }
        const NibblePair* tbl = kNibblePairTbl.entry;
        for (size_t off = 0u; off + 128u <= bytes; off += 128u) {
            for (size_t lane = 0u; lane < 32u; lane += 16u) {
                const uint8_t* sxp = sx + off + lane;
                const uint8_t* syp = sy + off + lane;
                uint8_t* dxp = dx + off + lane;
                v128_t c0, c1, c2, c3;
                wasm_simd128_tw32_mul_128(
                    wasm_v128_load(static_cast<const void*>(syp)),
                    wasm_v128_load(static_cast<const void*>(syp + 32u)),
                    wasm_v128_load(static_cast<const void*>(syp + 64u)),
                    wasm_v128_load(static_cast<const void*>(syp + 96u)),
                    tbl, tw, mask_0f, c0, c1, c2, c3);
                const v128_t nx0 = wasm_v128_xor(wasm_v128_load(static_cast<const void*>(sxp)), c0);
                wasm_v128_store(static_cast<void*>(dxp), nx0);
                if (dy) wasm_v128_store(static_cast<void*>(dy + off + lane), wasm_v128_xor(nx0, wasm_v128_load(static_cast<const void*>(syp))));
                const v128_t nx1 = wasm_v128_xor(wasm_v128_load(static_cast<const void*>(sxp + 32u)), c1);
                wasm_v128_store(static_cast<void*>(dxp + 32u), nx1);
                if (dy) wasm_v128_store(static_cast<void*>(dy + off + 32u + lane), wasm_v128_xor(nx1, wasm_v128_load(static_cast<const void*>(syp + 32u))));
                const v128_t nx2 = wasm_v128_xor(wasm_v128_load(static_cast<const void*>(sxp + 64u)), c2);
                wasm_v128_store(static_cast<void*>(dxp + 64u), nx2);
                if (dy) wasm_v128_store(static_cast<void*>(dy + off + 64u + lane), wasm_v128_xor(nx2, wasm_v128_load(static_cast<const void*>(syp + 64u))));
                const v128_t nx3 = wasm_v128_xor(wasm_v128_load(static_cast<const void*>(sxp + 96u)), c3);
                wasm_v128_store(static_cast<void*>(dxp + 96u), nx3);
                if (dy) wasm_v128_store(static_cast<void*>(dy + off + 96u + lane), wasm_v128_xor(nx3, wasm_v128_load(static_cast<const void*>(syp + 96u))));
            }
        }
    }

    static CHEETAH_FORCE_INLINE uint8_t wasm_s_gf8_mul(uint8_t a, uint8_t b) noexcept {
        return static_cast<uint8_t>(
            kNibblePairTbl.entry[a].lo[b & 0x0Fu] ^ kNibblePairTbl.entry[a].hi[b >> 4u]);
    }

    static CHEETAH_FORCE_INLINE uint16_t wasm_s_gf16_mul(uint16_t a, uint16_t b, uint8_t alpha) noexcept {
        const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu), a1 = static_cast<uint8_t>(a >> 8u);
        const uint8_t b0 = static_cast<uint8_t>(b & 0xFFu), b1 = static_cast<uint8_t>(b >> 8u);
        const uint8_t p0 = wasm_s_gf8_mul(a0, b0);
        const uint8_t p1 = wasm_s_gf8_mul(a1, b1);
        const uint8_t p2 = wasm_s_gf8_mul(static_cast<uint8_t>(a0 ^ a1), static_cast<uint8_t>(b0 ^ b1));
        return static_cast<uint16_t>(
            static_cast<uint8_t>(p0 ^ wasm_s_gf8_mul(alpha, p1)) |
            (static_cast<uint16_t>(static_cast<uint8_t>(p0 ^ p2)) << 8u));
    }

    static CHEETAH_FORCE_INLINE uint8_t wasm_h_xor_u8(v128_t v) noexcept {
        uint64_t x = static_cast<uint64_t>(
            wasm_i64x2_extract_lane(v, 0) ^ wasm_i64x2_extract_lane(v, 1));
        x ^= (x >> 32u);
        x ^= (x >> 16u);
        x ^= (x >> 8u);
        return static_cast<uint8_t>(x);
    }

    static CHEETAH_FORCE_INLINE void wasm_bs_accum(v128_t s, v128_t w, v128_t zero,
                                                   v128_t& a7, v128_t& a6, v128_t& a5, v128_t& a4,
                                                   v128_t& a3, v128_t& a2, v128_t& a1, v128_t& a0) noexcept {
        a7 = wasm_v128_xor(a7, wasm_v128_and(s, wasm_i8x16_gt(zero, w))); w = wasm_i8x16_add(w, w);
        a6 = wasm_v128_xor(a6, wasm_v128_and(s, wasm_i8x16_gt(zero, w))); w = wasm_i8x16_add(w, w);
        a5 = wasm_v128_xor(a5, wasm_v128_and(s, wasm_i8x16_gt(zero, w))); w = wasm_i8x16_add(w, w);
        a4 = wasm_v128_xor(a4, wasm_v128_and(s, wasm_i8x16_gt(zero, w))); w = wasm_i8x16_add(w, w);
        a3 = wasm_v128_xor(a3, wasm_v128_and(s, wasm_i8x16_gt(zero, w))); w = wasm_i8x16_add(w, w);
        a2 = wasm_v128_xor(a2, wasm_v128_and(s, wasm_i8x16_gt(zero, w))); w = wasm_i8x16_add(w, w);
        a1 = wasm_v128_xor(a1, wasm_v128_and(s, wasm_i8x16_gt(zero, w))); w = wasm_i8x16_add(w, w);
        a0 = wasm_v128_xor(a0, wasm_v128_and(s, wasm_i8x16_gt(zero, w)));
    }

    static CHEETAH_FORCE_INLINE uint8_t wasm_bs_reduce8(v128_t a7, v128_t a6, v128_t a5, v128_t a4,
                                                        v128_t a3, v128_t a2, v128_t a1, v128_t a0) noexcept {
        auto xt = [](uint8_t x) noexcept -> uint8_t {
            return static_cast<uint8_t>((x << 1u) ^ ((x & 0x80u) ? 0x1Du : 0u));
        };
        uint8_t r = wasm_h_xor_u8(a7);
        r = static_cast<uint8_t>(xt(r) ^ wasm_h_xor_u8(a6));
        r = static_cast<uint8_t>(xt(r) ^ wasm_h_xor_u8(a5));
        r = static_cast<uint8_t>(xt(r) ^ wasm_h_xor_u8(a4));
        r = static_cast<uint8_t>(xt(r) ^ wasm_h_xor_u8(a3));
        r = static_cast<uint8_t>(xt(r) ^ wasm_h_xor_u8(a2));
        r = static_cast<uint8_t>(xt(r) ^ wasm_h_xor_u8(a1));
        r = static_cast<uint8_t>(xt(r) ^ wasm_h_xor_u8(a0));
        return r;
    }

    // 16B-slice bit-sliced dot product over strided chunks (2x16B per 32B plane in GF16/GF32).
    template <int Mode>
    static CHEETAH_NOINLINE uint8_t wasm_bs_dot_plane32(const uint8_t* __restrict syn,
                                                        const uint8_t* __restrict wc,
                                                        size_t len,
                                                        size_t stride,
                                                        size_t off0,
                                                        size_t off1) noexcept {
        const v128_t zero = wasm_i8x16_splat(0);
        v128_t a7 = zero, a6 = zero, a5 = zero, a4 = zero;
        v128_t a3 = zero, a2 = zero, a1 = zero, a0 = zero;
        for (size_t i = 0u; i + stride <= len; i += stride) {
            for (size_t h = 0u; h < 32u; h += 16u) {
                v128_t s, w;
                if constexpr (Mode == 0) {
                    s = wasm_v128_load(syn + i + off0 + h);
                    w = wasm_v128_load(wc + i + off0 + h);
                } else if constexpr (Mode == 1) {
                    s = wasm_v128_xor(wasm_v128_load(syn + i + off0 + h),
                                      wasm_v128_load(syn + i + off1 + h));
                    w = wasm_v128_xor(wasm_v128_load(wc + i + off0 + h),
                                      wasm_v128_load(wc + i + off1 + h));
                } else {
                    const v128_t s0 = wasm_v128_xor(wasm_v128_load(syn + i + h),
                                                    wasm_v128_load(syn + i + 32u + h));
                    const v128_t s1 = wasm_v128_xor(wasm_v128_load(syn + i + 64u + h),
                                                    wasm_v128_load(syn + i + 96u + h));
                    const v128_t w0 = wasm_v128_xor(wasm_v128_load(wc + i + h),
                                                    wasm_v128_load(wc + i + 32u + h));
                    const v128_t w1 = wasm_v128_xor(wasm_v128_load(wc + i + 64u + h),
                                                    wasm_v128_load(wc + i + 96u + h));
                    s = wasm_v128_xor(s0, s1);
                    w = wasm_v128_xor(w0, w1);
                }
                wasm_bs_accum(s, w, zero, a7, a6, a5, a4, a3, a2, a1, a0);
            }
        }
        return wasm_bs_reduce8(a7, a6, a5, a4, a3, a2, a1, a0);
    }

    CHEETAH_NOINLINE static void project_dot_gf8(const uint8_t* __restrict syn_row,
                                                 const uint8_t* const* __restrict weight_cols,
                                                 uint32_t num_cols,
                                                 size_t len,
                                                 uint8_t* __restrict acc_out) noexcept {
        const size_t vec_len = len & ~size_t{15u};
        const v128_t zero = wasm_i8x16_splat(0);
        for (uint32_t c = 0u; c < num_cols; ++c) {
            const uint8_t* __restrict wc = weight_cols[c];
            v128_t a7 = zero, a6 = zero, a5 = zero, a4 = zero;
            v128_t a3 = zero, a2 = zero, a1 = zero, a0 = zero;
            for (size_t i = 0u; i < vec_len; i += 16u) {
                wasm_bs_accum(wasm_v128_load(syn_row + i), wasm_v128_load(wc + i),
                              zero, a7, a6, a5, a4, a3, a2, a1, a0);
            }
            uint8_t r = (vec_len > 0u) ? wasm_bs_reduce8(a7, a6, a5, a4, a3, a2, a1, a0) : 0u;
            for (size_t i = vec_len; i < len; ++i) r = static_cast<uint8_t>(r ^ wasm_s_gf8_mul(syn_row[i], wc[i]));
            acc_out[c] ^= r;
        }
    }

    CHEETAH_NOINLINE static void project_dot_gf16(const uint8_t* __restrict syn_row,
                                                  const uint8_t* const* __restrict weight_cols,
                                                  uint32_t num_cols,
                                                  size_t len,
                                                  uint8_t alpha,
                                                  bool planar_altmap,
                                                  uint16_t* __restrict acc_out) noexcept {
        const v128_t shuf = wasm_v128_load(static_cast<const void*>(kWasmSimd128DeinterleaveShuf));
        const v128_t zero = wasm_i8x16_splat(0);
        for (uint32_t c = 0u; c < num_cols; ++c) {
            const uint8_t* __restrict wc = weight_cols[c];
            uint8_t r0 = 0u, r1 = 0u, r2 = 0u;
            if (planar_altmap) {
                r0 = wasm_bs_dot_plane32<0>(syn_row, wc, len, 64u, 0u, 0u);
                r1 = wasm_bs_dot_plane32<0>(syn_row, wc, len, 64u, 32u, 0u);
                r2 = wasm_bs_dot_plane32<1>(syn_row, wc, len, 64u, 0u, 32u);
            } else {
                v128_t p0_7 = zero, p0_6 = zero, p0_5 = zero, p0_4 = zero, p0_3 = zero, p0_2 = zero, p0_1 = zero, p0_0 = zero;
                v128_t p1_7 = zero, p1_6 = zero, p1_5 = zero, p1_4 = zero, p1_3 = zero, p1_2 = zero, p1_1 = zero, p1_0 = zero;
                v128_t p2_7 = zero, p2_6 = zero, p2_5 = zero, p2_4 = zero, p2_3 = zero, p2_2 = zero, p2_1 = zero, p2_0 = zero;
                size_t i = 0u;
                for (; i + 32u <= len; i += 32u) {
                    const v128_t st0 = wasm_simd128_swizzle(wasm_v128_load(syn_row + i), shuf);
                    const v128_t st1 = wasm_simd128_swizzle(wasm_v128_load(syn_row + i + 16u), shuf);
                    const v128_t wt0 = wasm_simd128_swizzle(wasm_v128_load(wc + i), shuf);
                    const v128_t wt1 = wasm_simd128_swizzle(wasm_v128_load(wc + i + 16u), shuf);
                    const v128_t s0 = wasm_i64x2_shuffle(st0, st1, 0, 2);
                    const v128_t s1 = wasm_i64x2_shuffle(st0, st1, 1, 3);
                    const v128_t w0 = wasm_i64x2_shuffle(wt0, wt1, 0, 2);
                    const v128_t w1 = wasm_i64x2_shuffle(wt0, wt1, 1, 3);
                    wasm_bs_accum(s0, w0, zero, p0_7, p0_6, p0_5, p0_4, p0_3, p0_2, p0_1, p0_0);
                    wasm_bs_accum(s1, w1, zero, p1_7, p1_6, p1_5, p1_4, p1_3, p1_2, p1_1, p1_0);
                    wasm_bs_accum(wasm_v128_xor(s0, s1), wasm_v128_xor(w0, w1), zero,
                                  p2_7, p2_6, p2_5, p2_4, p2_3, p2_2, p2_1, p2_0);
                }
                if (i > 0u) {
                    r0 = wasm_bs_reduce8(p0_7, p0_6, p0_5, p0_4, p0_3, p0_2, p0_1, p0_0);
                    r1 = wasm_bs_reduce8(p1_7, p1_6, p1_5, p1_4, p1_3, p1_2, p1_1, p1_0);
                    r2 = wasm_bs_reduce8(p2_7, p2_6, p2_5, p2_4, p2_3, p2_2, p2_1, p2_0);
                }
                for (; i + 2u <= len; i += 2u) {
                    const uint8_t a0 = syn_row[i], a1 = syn_row[i + 1u];
                    const uint8_t b0 = wc[i], b1 = wc[i + 1u];
                    r0 ^= wasm_s_gf8_mul(a0, b0);
                    r1 ^= wasm_s_gf8_mul(a1, b1);
                    r2 ^= wasm_s_gf8_mul(static_cast<uint8_t>(a0 ^ a1), static_cast<uint8_t>(b0 ^ b1));
                }
            }
            acc_out[c] ^= static_cast<uint16_t>(
                static_cast<uint8_t>(r0 ^ wasm_s_gf8_mul(alpha, r1)) |
                (static_cast<uint16_t>(static_cast<uint8_t>(r0 ^ r2)) << 8u));
        }
    }

    CHEETAH_NOINLINE static void project_dot_gf32(const uint8_t* __restrict syn_row,
                                                  const uint8_t* const* __restrict weight_cols,
                                                  uint32_t num_cols,
                                                  size_t len,
                                                  uint8_t alpha,
                                                  uint16_t beta,
                                                  uint32_t* __restrict acc_out) noexcept {
        const size_t full_len = len & ~size_t{127u};
        const v128_t zero = wasm_i8x16_splat(0);
        for (uint32_t c = 0u; c < num_cols; ++c) {
            const uint8_t* __restrict wc = weight_cols[c];
            uint8_t s00 = wasm_bs_dot_plane32<0>(syn_row, wc, full_len, 128u, 0u, 0u);
            uint8_t s01 = wasm_bs_dot_plane32<0>(syn_row, wc, full_len, 128u, 32u, 0u);
            uint8_t s02 = wasm_bs_dot_plane32<1>(syn_row, wc, full_len, 128u, 0u, 32u);
            uint8_t s10 = wasm_bs_dot_plane32<0>(syn_row, wc, full_len, 128u, 64u, 0u);
            uint8_t s11 = wasm_bs_dot_plane32<0>(syn_row, wc, full_len, 128u, 96u, 0u);
            uint8_t s12 = wasm_bs_dot_plane32<1>(syn_row, wc, full_len, 128u, 64u, 96u);
            uint8_t s20 = wasm_bs_dot_plane32<1>(syn_row, wc, full_len, 128u, 0u, 64u);
            uint8_t s21 = wasm_bs_dot_plane32<1>(syn_row, wc, full_len, 128u, 32u, 96u);
            uint8_t s22 = wasm_bs_dot_plane32<2>(syn_row, wc, full_len, 128u, 0u, 0u);
            if (full_len + 64u <= len) {
                const uint8_t* sp = syn_row + full_len;
                const uint8_t* wp = wc + full_len;
                const v128_t a0 = wasm_v128_load(sp),       a1 = wasm_v128_load(sp + 16u);
                const v128_t a2 = wasm_v128_load(sp + 32u), a3 = wasm_v128_load(sp + 48u);
                const v128_t b0 = wasm_v128_load(wp),       b1 = wasm_v128_load(wp + 16u);
                const v128_t b2 = wasm_v128_load(wp + 32u), b3 = wasm_v128_load(wp + 48u);
                const v128_t u0 = wasm_v128_xor(a0, a2), u1 = wasm_v128_xor(a1, a3);
                const v128_t v0 = wasm_v128_xor(b0, b2), v1 = wasm_v128_xor(b1, b3);
                auto dot16 = [&](v128_t xs, v128_t xw) noexcept -> uint8_t {
                    v128_t d7 = zero, d6 = zero, d5 = zero, d4 = zero, d3 = zero, d2 = zero, d1 = zero, d0 = zero;
                    wasm_bs_accum(xs, xw, zero, d7, d6, d5, d4, d3, d2, d1, d0);
                    return wasm_bs_reduce8(d7, d6, d5, d4, d3, d2, d1, d0);
                };
                s00 ^= dot16(a0, b0); s01 ^= dot16(a1, b1); s02 ^= dot16(wasm_v128_xor(a0, a1), wasm_v128_xor(b0, b1));
                s10 ^= dot16(a2, b2); s11 ^= dot16(a3, b3); s12 ^= dot16(wasm_v128_xor(a2, a3), wasm_v128_xor(b2, b3));
                s20 ^= dot16(u0, v0); s21 ^= dot16(u1, v1); s22 ^= dot16(wasm_v128_xor(u0, u1), wasm_v128_xor(v0, v1));
            }
            const auto fold16 = [alpha](uint8_t r0, uint8_t r1, uint8_t r2) noexcept -> uint16_t {
                return static_cast<uint16_t>(
                    static_cast<uint8_t>(r0 ^ wasm_s_gf8_mul(alpha, r1)) |
                    (static_cast<uint16_t>(static_cast<uint8_t>(r0 ^ r2)) << 8u));
            };
            const uint16_t q_lo = fold16(s00, s01, s02);
            const uint16_t q_hi = fold16(s10, s11, s12);
            const uint16_t q_sm = fold16(s20, s21, s22);
            acc_out[c] ^= static_cast<uint32_t>(
                              static_cast<uint16_t>(q_lo ^ wasm_s_gf16_mul(beta, q_hi, alpha))) |
                          (static_cast<uint32_t>(static_cast<uint16_t>(q_lo ^ q_sm)) << 16u);
        }
    }

    static CHEETAH_FORCE_INLINE v128_t wasm_fwht4_i32(v128_t v) noexcept {
        // 4-point int32 Walsh-Hadamard transform in 1 register:
        // Stage 1: [v0+v1, v0-v1, v2+v3, v2-v3]
        const v128_t ev1 = wasm_i32x4_shuffle(v, v, 0, 0, 2, 2);
        const v128_t od1 = wasm_i32x4_shuffle(v, v, 1, 1, 3, 3);
        const v128_t s1  = wasm_i32x4_shuffle(wasm_i32x4_add(ev1, od1), wasm_i32x4_sub(ev1, od1), 0, 5, 2, 7);
        // Stage 2: [s0+s2, s1+s3, s0-s2, s1-s3]
        const v128_t lo2 = wasm_i32x4_shuffle(s1, s1, 0, 1, 0, 1);
        const v128_t hi2 = wasm_i32x4_shuffle(s1, s1, 2, 3, 2, 3);
        return wasm_i32x4_shuffle(wasm_i32x4_add(lo2, hi2), wasm_i32x4_sub(lo2, hi2), 0, 1, 6, 7);
    }

    CHEETAH_NOINLINE static void eval_locator_logs_gf8(const uint8_t* __restrict erased_parent,
                                                       const int32_t* __restrict fwht_log_g32,
                                                       uint32_t n_par,
                                                       uint32_t n_dim,
                                                       uint8_t* __restrict out_logs) noexcept {
        if (n_par == 0u || n_par > 256u || (n_par & (n_par - 1u)) != 0u) return;
        if (n_par < 4u) {
            int32_t f[4];
            for (uint32_t i = 0u; i < n_par; ++i) f[i] = (erased_parent[i] != 0u) ? 1 : 0;
            for (uint32_t len = 1u; len < n_par; len <<= 1u) {
                for (uint32_t i = 0u; i < n_par; i += (len << 1u)) {
                    for (uint32_t j = 0u; j < len; ++j) {
                        const int32_t u = f[i + j], v = f[i + j + len];
                        f[i + j] = u + v;
                        f[i + j + len] = u - v;
                    }
                }
            }
            for (uint32_t i = 0u; i < n_par; ++i) f[i] *= fwht_log_g32[i];
            for (uint32_t len = 1u; len < n_par; len <<= 1u) {
                for (uint32_t i = 0u; i < n_par; i += (len << 1u)) {
                    for (uint32_t j = 0u; j < len; ++j) {
                        const int32_t u = f[i + j], v = f[i + j + len];
                        f[i + j] = u + v;
                        f[i + j + len] = u - v;
                    }
                }
            }
            for (uint32_t i = 0u; i < n_par; ++i) {
                uint32_t x = static_cast<uint32_t>(f[i] >> n_dim);
                x = (x & 255u) + (x >> 8u);
                x = (x & 255u) + (x >> 8u);
                if (x == 255u) x = 0u;
                out_logs[i] = static_cast<uint8_t>(x);
            }
            return;
        }
        alignas(16) int32_t f[256];
        for (uint32_t i = 0u; i < n_par; i += 4u) {
            const v128_t v = wasm_i32x4_make(
                erased_parent[i] != 0u ? 1 : 0,
                erased_parent[i + 1u] != 0u ? 1 : 0,
                erased_parent[i + 2u] != 0u ? 1 : 0,
                erased_parent[i + 3u] != 0u ? 1 : 0);
            wasm_v128_store(f + i, wasm_fwht4_i32(v));
        }
        for (uint32_t len = 4u; len < n_par; len <<= 1u) {
            const uint32_t step = len << 1u;
            for (uint32_t i = 0u; i < n_par; i += step) {
                for (uint32_t j = 0u; j < len; j += 4u) {
                    const v128_t u = wasm_v128_load(f + i + j);
                    const v128_t w = wasm_v128_load(f + i + j + len);
                    wasm_v128_store(f + i + j, wasm_i32x4_add(u, w));
                    wasm_v128_store(f + i + j + len, wasm_i32x4_sub(u, w));
                }
            }
        }
        for (uint32_t i = 0u; i < n_par; i += 4u) {
            const v128_t u = wasm_v128_load(f + i);
            const v128_t g = wasm_v128_load(fwht_log_g32 + i);
            wasm_v128_store(f + i, wasm_fwht4_i32(wasm_i32x4_mul(u, g)));
        }
        for (uint32_t len = 4u; len < n_par; len <<= 1u) {
            const uint32_t step = len << 1u;
            for (uint32_t i = 0u; i < n_par; i += step) {
                for (uint32_t j = 0u; j < len; j += 4u) {
                    const v128_t u = wasm_v128_load(f + i + j);
                    const v128_t w = wasm_v128_load(f + i + j + len);
                    wasm_v128_store(f + i + j, wasm_i32x4_add(u, w));
                    wasm_v128_store(f + i + j + len, wasm_i32x4_sub(u, w));
                }
            }
        }
        const v128_t v255 = wasm_i32x4_splat(255);
        for (uint32_t i = 0u; i < n_par; i += 4u) {
            v128_t v = wasm_u32x4_shr(wasm_v128_load(f + i), n_dim);
            v = wasm_i32x4_add(wasm_v128_and(v, v255), wasm_u32x4_shr(v, 8));
            v = wasm_i32x4_add(wasm_v128_and(v, v255), wasm_u32x4_shr(v, 8));
            v = wasm_v128_andnot(v, wasm_i32x4_eq(v, v255));
            const v128_t p8 = wasm_i8x16_shuffle(v, v, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12);
            const uint32_t packed = static_cast<uint32_t>(wasm_i32x4_extract_lane(p8, 0));
            std::memcpy(out_logs + i, &packed, 4u);
        }
    }

    static CHEETAH_FORCE_INLINE v128_t wasm_gf8_mul_dyn(v128_t a, v128_t b, v128_t zero, v128_t poly) noexcept {
        v128_t res = zero;
        for (int bit = 0; bit < 8; ++bit) {
            const v128_t m_res = wasm_i8x16_gt(zero, res);
            res = wasm_v128_xor(wasm_i8x16_add(res, res), wasm_v128_and(m_res, poly));
            res = wasm_v128_xor(res, wasm_v128_and(a, wasm_i8x16_gt(zero, b)));
            b = wasm_i8x16_add(b, b);
        }
        return res;
    }

    CHEETAH_NOINLINE static void eval_poly_gf8_256(const uint8_t* coeffs,
                                                   size_t len,
                                                   uint64_t root_bits[4]) noexcept {
        if (len == 0u) {
            root_bits[0] = root_bits[1] = root_bits[2] = root_bits[3] = ~uint64_t{0u};
            return;
        }
        alignas(16) static constexpr uint8_t kIota16[16] = {
            0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 11u, 12u, 13u, 14u, 15u
        };
        const v128_t iota = wasm_v128_load(kIota16);
        const v128_t zero = wasm_i8x16_splat(0);
        const v128_t poly = wasm_i8x16_splat(0x1D);
        const v128_t c_top = wasm_i8x16_splat(static_cast<int8_t>(coeffs[len - 1u]));
        for (uint32_t q = 0u; q < 4u; ++q) {
            const uint8_t base = static_cast<uint8_t>(q * 64u);
            const v128_t x0 = wasm_v128_xor(iota, wasm_i8x16_splat(static_cast<int8_t>(base)));
            const v128_t x1 = wasm_v128_xor(iota, wasm_i8x16_splat(static_cast<int8_t>(base + 16u)));
            const v128_t x2 = wasm_v128_xor(iota, wasm_i8x16_splat(static_cast<int8_t>(base + 32u)));
            const v128_t x3 = wasm_v128_xor(iota, wasm_i8x16_splat(static_cast<int8_t>(base + 48u)));
            v128_t a0 = c_top, a1 = c_top, a2 = c_top, a3 = c_top;
            for (size_t j = len - 1u; j-- > 0u;) {
                const v128_t c = wasm_i8x16_splat(static_cast<int8_t>(coeffs[j]));
                a0 = wasm_v128_xor(wasm_gf8_mul_dyn(a0, x0, zero, poly), c);
                a1 = wasm_v128_xor(wasm_gf8_mul_dyn(a1, x1, zero, poly), c);
                a2 = wasm_v128_xor(wasm_gf8_mul_dyn(a2, x2, zero, poly), c);
                a3 = wasm_v128_xor(wasm_gf8_mul_dyn(a3, x3, zero, poly), c);
            }
            const uint64_t m0 = static_cast<uint16_t>(wasm_i8x16_bitmask(wasm_i8x16_eq(a0, zero)));
            const uint64_t m1 = static_cast<uint16_t>(wasm_i8x16_bitmask(wasm_i8x16_eq(a1, zero)));
            const uint64_t m2 = static_cast<uint16_t>(wasm_i8x16_bitmask(wasm_i8x16_eq(a2, zero)));
            const uint64_t m3 = static_cast<uint16_t>(wasm_i8x16_bitmask(wasm_i8x16_eq(a3, zero)));
            root_bits[q] = m0 | (m1 << 16u) | (m2 << 32u) | (m3 << 48u);
        }
    }
};

}  // namespace
