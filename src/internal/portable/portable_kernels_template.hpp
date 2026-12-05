#pragma once

// Zero-STL, zero-COMDAT template instantiating BOTH PortableKernelTable AND
// fafft::r2a::R2AKernelTable over any pure-POD VecOps (ScalarOps, Ssse3Ops,
// Avx2LutOps, NeonOps).
//
// Everything lives inside an anonymous namespace so every leaf ISA TU gets
// strictly internal linkage and emits ZERO COMDAT groups!

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "portable_kernels.hpp"
#include "split_nibble_tables.hpp"

namespace {

using fafft::TowerTwiddle;
using fafft::TwiddleKind;
using fafft::portable::PortableKernelTable;
using fafft::r2a::FwhtGF16Table;
using fafft::r2a::LchGF8Context;
using fafft::r2a::LchKernelOpts;
using fafft::r2a::R2AKernelTable;

// Strictly private GF(2^8) & GF(2^16) scalar arithmetic (zero external COMDAT calls!).
inline uint8_t pk_gf256_mul(uint8_t a, uint8_t b) noexcept {
    return static_cast<uint8_t>(
        kSplitNibbleTbl.lo[a][b & 0x0F] ^ kSplitNibbleTbl.hi[a][(b >> 4) & 0x0F]);
}

inline uint8_t pk_gf256_sq(uint8_t a) noexcept {
    return pk_gf256_mul(a, a);
}

inline uint8_t pk_gf256_inv(uint8_t a) noexcept {
    if (a == 0u) return 0u;
    // a^254 via exact addition chain (11 muls, zero tables, zero branches)
    const uint8_t a2 = pk_gf256_sq(a);
    const uint8_t a3 = pk_gf256_mul(a2, a);
    const uint8_t a6 = pk_gf256_sq(a3);
    const uint8_t a12 = pk_gf256_sq(a6);
    const uint8_t a15 = pk_gf256_mul(a12, a3);
    const uint8_t a30 = pk_gf256_sq(a15);
    const uint8_t a60 = pk_gf256_sq(a30);
    const uint8_t a120 = pk_gf256_sq(a60);
    const uint8_t a240 = pk_gf256_sq(a120);
    const uint8_t a252 = pk_gf256_mul(a240, a12);
    return pk_gf256_mul(a252, a2);
}

inline uint16_t pk_tower_mul(uint16_t a, uint16_t b, uint8_t alpha) noexcept {
    const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>(a >> 8);
    const uint8_t b0 = static_cast<uint8_t>(b & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>(b >> 8);
    const uint8_t p0 = pk_gf256_mul(a0, b0);
    const uint8_t p1 = pk_gf256_mul(alpha, pk_gf256_mul(a1, b1));
    const uint8_t p2 = pk_gf256_mul(static_cast<uint8_t>(a0 ^ a1),
                                    static_cast<uint8_t>(b0 ^ b1));
    return static_cast<uint16_t>(static_cast<uint8_t>(p0 ^ p1) |
                                 (static_cast<uint16_t>(static_cast<uint8_t>(p0 ^ p2)) << 8));
}

inline uint16_t pk_tower_inv(uint16_t a, uint8_t alpha) noexcept {
    if (a == 0u) return 0u;
    const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>(a >> 8);
    const uint8_t s = static_cast<uint8_t>(a0 ^ a1);
    const uint8_t norm = static_cast<uint8_t>(
        pk_gf256_mul(a0, s) ^ pk_gf256_mul(alpha, pk_gf256_sq(a1)));
    const uint8_t inv_n = pk_gf256_inv(norm);
    return static_cast<uint16_t>(pk_gf256_mul(s, inv_n) |
                                 (static_cast<uint16_t>(pk_gf256_mul(a1, inv_n)) << 8));
}

inline TowerTwiddle pk_make_twiddle(uint16_t w, uint8_t alpha) noexcept {
    const uint8_t w0 = static_cast<uint8_t>(w & 0xFFu);
    const uint8_t w1 = static_cast<uint8_t>(w >> 8);
    const uint8_t k0 = w0;
    const uint8_t k1 = pk_gf256_mul(alpha, w1);
    const uint8_t k2 = static_cast<uint8_t>(w0 ^ w1);
    TwiddleKind kind = TwiddleKind::General;
    if (w1 == 0u) {
        kind = (w0 == 0u) ? TwiddleKind::Zero : ((w0 == 1u) ? TwiddleKind::One : TwiddleKind::Subfield);
    }
    return TowerTwiddle{k0, k1, k2, kind};
}

inline uint32_t pk_min_u32(uint32_t a, uint32_t b) noexcept { return (a < b) ? a : b; }
inline size_t pk_min_sz(size_t a, size_t b) noexcept { return (a < b) ? a : b; }
inline uint32_t pk_ctz_u32(uint32_t x) noexcept {
    uint32_t k = 0;
    if (x == 0u) return 32u;
    while ((x & 1u) == 0u) { x >>= 1u; ++k; }
    return k;
}

inline void pk_fwht_mod65535_u16(uint16_t* arr, uint32_t n) noexcept {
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
                arr[j] = static_cast<uint16_t>(s);
                arr[j + h] = static_cast<uint16_t>(d);
            }
        }
    }
}

inline void pk_fwht_mul_mod65535_u16(uint16_t* __restrict dst,
                                     const uint16_t* __restrict ker,
                                     uint32_t n) noexcept {
    for (uint32_t i = 0u; i < n; ++i) {
        const uint32_t p = static_cast<uint32_t>(dst[i]) * static_cast<uint32_t>(ker[i]);
        uint32_t r = (p & 65535u) + (p >> 16);
        r = (r & 65535u) + (r >> 16);
        if (r >= 65535u) r -= 65535u;
        dst[i] = static_cast<uint16_t>(r);
    }
}

template <typename Ops>
struct PortableKernelImpl {
    // ========================================================================
    // Part 1: PortableKernelTable primitives (Direct, LCH_GF256, Tower_LCH)
    // ========================================================================

    static void gf8_r2_inv_zero_hi(uint8_t* __restrict x, uint8_t* __restrict y,
                                   size_t nbytes, uint8_t w) noexcept {
        // Input (x, 0) -> y = x, x' = (1 ^ w) * x
        std::memcpy(y, x, nbytes);
        Ops::scale_buf(x, x, nbytes, static_cast<uint8_t>(w ^ 1u));
    }

    static void deinterleave_64B(uint8_t* __restrict dst_planar,
                                 const uint8_t* __restrict src_interleaved,
                                 size_t bytes) noexcept {
        for (size_t off = 0; off + 64u <= bytes; off += 64u) {
            const uint8_t* s = src_interleaved + off;
            uint8_t* dlo = dst_planar + off;
            uint8_t* dhi = dst_planar + off + 32u;
            for (size_t j = 0; j < 32u; ++j) {
                dlo[j] = s[2u * j];
                dhi[j] = s[2u * j + 1u];
            }
        }
    }

    static void interleave_64B(uint8_t* __restrict dst_interleaved,
                               const uint8_t* __restrict src_planar,
                               size_t bytes) noexcept {
        for (size_t off = 0; off + 64u <= bytes; off += 64u) {
            const uint8_t* slo = src_planar + off;
            const uint8_t* shi = src_planar + off + 32u;
            uint8_t* d = dst_interleaved + off;
            for (size_t j = 0; j < 32u; ++j) {
                d[2u * j] = slo[j];
                d[2u * j + 1u] = shi[j];
            }
        }
    }

    // 64B ALTMAP [32B lo | 32B hi] GF(2^16) Tower ops
    static void tower_scale_planar(uint8_t* dst, const uint8_t* src,
                                   const TowerTwiddle& tw, size_t bytes) noexcept {
        if (tw.kind == TwiddleKind::Zero) {
            std::memset(dst, 0, bytes);
            return;
        }
        if (tw.kind == TwiddleKind::One) {
            if (dst != src) std::memcpy(dst, src, bytes);
            return;
        }
        if (tw.kind == TwiddleKind::Subfield) {
            Ops::scale_buf(dst, src, bytes, tw.k0);
            return;
        }
        Ops::tower_scale_planar_general(dst, src, tw.k0, tw.k1, tw.k2, bytes);
    }

    static void tower_scale_xor_planar(uint8_t* __restrict dst, const uint8_t* __restrict src,
                                       const TowerTwiddle& tw, size_t bytes) noexcept {
        if (tw.kind == TwiddleKind::Zero) return;
        if (tw.kind == TwiddleKind::One) {
            Ops::xor_buf(dst, src, bytes);
            return;
        }
        if (tw.kind == TwiddleKind::Subfield) {
            Ops::scale_xor_buf(dst, src, bytes, tw.k0);
            return;
        }
        Ops::tower_scale_xor_planar_general(dst, src, tw.k0, tw.k1, tw.k2, bytes);
    }

    static void tower_r2_fwd_planar(uint8_t* __restrict x, uint8_t* __restrict y,
                                    const TowerTwiddle& tw, size_t bytes) noexcept {
        if (tw.kind == TwiddleKind::Zero) {
            Ops::xor_buf(y, x, bytes);
            return;
        }
        if (tw.kind == TwiddleKind::One) {
            Ops::gf8_r2_fwd(x, y, bytes, 1u);
            return;
        }
        if (tw.kind == TwiddleKind::Subfield) {
            Ops::gf8_r2_fwd(x, y, bytes, tw.k0);
            return;
        }
        tower_scale_xor_planar(x, y, tw, bytes);
        Ops::xor_buf(y, x, bytes);
    }

    static void tower_r2_inv_planar(uint8_t* __restrict x, uint8_t* __restrict y,
                                    const TowerTwiddle& tw, size_t bytes) noexcept {
        if (tw.kind == TwiddleKind::Zero) {
            Ops::xor_buf(y, x, bytes);
            return;
        }
        if (tw.kind == TwiddleKind::One) {
            Ops::gf8_r2_inv(x, y, bytes, 1u);
            return;
        }
        if (tw.kind == TwiddleKind::Subfield) {
            Ops::gf8_r2_inv(x, y, bytes, tw.k0);
            return;
        }
        Ops::xor_buf(y, x, bytes);
        tower_scale_xor_planar(x, y, tw, bytes);
    }

    static void tower_r2_inv_zero_hi_planar(uint8_t* __restrict x, uint8_t* __restrict y,
                                            const TowerTwiddle& tw, size_t bytes) noexcept {
        std::memcpy(y, x, bytes);
        if (tw.kind == TwiddleKind::Zero) return;
        if (tw.kind == TwiddleKind::One) {
            std::memset(x, 0, bytes);
            return;
        }
        if (tw.kind == TwiddleKind::Subfield) {
            Ops::scale_buf(x, x, bytes, static_cast<uint8_t>(tw.k0 ^ 1u));
            return;
        }
        const TowerTwiddle tw_1m{
            static_cast<uint8_t>(tw.k0 ^ 1u), tw.k1,
            static_cast<uint8_t>(tw.k2 ^ 1u), TwiddleKind::General
        };
        tower_scale_planar(x, x, tw_1m, bytes);
    }

    // ========================================================================
    // Part 2: Complete Regime 2A (FAFFT Variants 3A / 3B / 4B) R2AKernelTable
    // ========================================================================

    static void r2a_gf8_r2_fwd(uint8_t* __restrict lo, uint8_t* __restrict hi, size_t nbytes,
                               uint8_t tw, uint8_t, uint8_t, bool) noexcept {
        Ops::gf8_r2_fwd(lo, hi, nbytes, tw);
    }

    static void r2a_gf8_r2_inv(uint8_t* __restrict lo, uint8_t* __restrict hi, size_t nbytes,
                               uint8_t tw, uint8_t, uint8_t, bool) noexcept {
        Ops::gf8_r2_inv(lo, hi, nbytes, tw);
    }

    static void r2a_gf8_r4_cantor_fwd(uint8_t* base, size_t stride, size_t nbytes,
                                      uint8_t w_hi, uint8_t w0, uint8_t w1, uint8_t) noexcept {
        uint8_t* p0 = base;
        uint8_t* p1 = base + stride;
        uint8_t* p2 = base + 2u * stride;
        uint8_t* p3 = base + 3u * stride;
        Ops::gf8_r2_fwd(p0, p2, nbytes, w_hi);
        Ops::gf8_r2_fwd(p1, p3, nbytes, w_hi);
        Ops::gf8_r2_fwd(p0, p1, nbytes, w0);
        Ops::gf8_r2_fwd(p2, p3, nbytes, w1);
    }

    static void r2a_gf8_r4_cantor_inv(uint8_t* base, size_t stride, size_t nbytes,
                                      uint8_t w_hi, uint8_t w0, uint8_t w1, uint8_t) noexcept {
        uint8_t* p0 = base;
        uint8_t* p1 = base + stride;
        uint8_t* p2 = base + 2u * stride;
        uint8_t* p3 = base + 3u * stride;
        Ops::gf8_r2_inv(p0, p1, nbytes, w0);
        Ops::gf8_r2_inv(p2, p3, nbytes, w1);
        Ops::gf8_r2_inv(p0, p2, nbytes, w_hi);
        Ops::gf8_r2_inv(p1, p3, nbytes, w_hi);
    }

    static void r2a_apply_s_mu0(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3,
                                size_t nbytes, uint8_t mu0) noexcept {
        if (mu0 == 0u) return;
        if (mu0 == 1u) {
            Ops::xor_buf(p0, p1, nbytes);
            Ops::xor_buf(p2, p3, nbytes);
            return;
        }
        const uint8_t k2 = static_cast<uint8_t>(pk_gf256_sq(mu0) ^ mu0);
        const uint8_t k3 = pk_gf256_mul(mu0, k2);
        // Exact involution S(mu0):
        //   u0 = a0 ^ mu0*a1 ^ k2*a2 ^ k3*a3
        //   u1 = a1 ^ k2*a3
        //   u2 = a2 ^ mu0*a3
        //   u3 = a3
        Ops::scale_xor_buf(p0, p1, nbytes, mu0);
        Ops::scale_xor_buf(p0, p2, nbytes, k2);
        Ops::scale_xor_buf(p0, p3, nbytes, k3);
        Ops::scale_xor_buf(p1, p3, nbytes, k2);
        Ops::scale_xor_buf(p2, p3, nbytes, mu0);
    }

    static void r2a_gf8_r4_f4_fwd(uint8_t* base, size_t stride, size_t nbytes,
                                  uint8_t mu0, uint8_t omega, uint8_t) noexcept {
        uint8_t* p0 = base;
        uint8_t* p1 = base + stride;
        uint8_t* p2 = base + 2u * stride;
        uint8_t* p3 = base + 3u * stride;
        r2a_apply_s_mu0(p0, p1, p2, p3, nbytes, mu0);
        // F_4-DFT: s = u1 ^ u3; y0 = u0; y1 = u0 ^ u1; y2 = u0 ^ u2 ^ omega*s; y3 = y2 ^ s
        // Compute in chunks of 1024B on stack to keep `s` in L1d!
        alignas(32) uint8_t s_buf[1024];
        for (size_t off = 0; off < nbytes; off += sizeof(s_buf)) {
            const size_t len = pk_min_sz(sizeof(s_buf), nbytes - off);
            std::memcpy(s_buf, p1 + off, len);
            Ops::xor_buf(s_buf, p3 + off, len);           // s = u1 ^ u3
            Ops::xor_buf(p1 + off, p0 + off, len);        // y1 = u0 ^ u1
            Ops::xor_buf(p2 + off, p0 + off, len);        // u0 ^ u2
            Ops::scale_xor_buf(p2 + off, s_buf, len, omega);  // y2 = u0 ^ u2 ^ omega*s
            std::memcpy(p3 + off, p2 + off, len);
            Ops::xor_buf(p3 + off, s_buf, len);           // y3 = y2 ^ s
        }
    }

    static void r2a_gf8_r4_f4_inv(uint8_t* base, size_t stride, size_t nbytes,
                                  uint8_t mu0, uint8_t omega, uint8_t) noexcept {
        uint8_t* p0 = base;
        uint8_t* p1 = base + stride;
        uint8_t* p2 = base + 2u * stride;
        uint8_t* p3 = base + 3u * stride;
        // Inverse F_4-DFT: u0 = y0; u1 = y0 ^ y1; s = y2 ^ y3; u2 = y0 ^ y2 ^ omega*s; u3 = u1 ^ s
        alignas(32) uint8_t s_buf[1024];
        for (size_t off = 0; off < nbytes; off += sizeof(s_buf)) {
            const size_t len = pk_min_sz(sizeof(s_buf), nbytes - off);
            std::memcpy(s_buf, p2 + off, len);
            Ops::xor_buf(s_buf, p3 + off, len);           // s = y2 ^ y3
            Ops::xor_buf(p1 + off, p0 + off, len);        // u1 = y0 ^ y1
            Ops::xor_buf(p2 + off, p0 + off, len);        // y0 ^ y2
            Ops::scale_xor_buf(p2 + off, s_buf, len, omega);  // u2 = y0 ^ y2 ^ omega*s
            std::memcpy(p3 + off, p1 + off, len);
            Ops::xor_buf(p3 + off, s_buf, len);           // u3 = u1 ^ s
        }
        r2a_apply_s_mu0(p0, p1, p2, p3, nbytes, mu0);
    }

    static void r2a_gf8_r8_fwd(uint8_t* base, size_t stride, size_t nbytes,
                               uint8_t w2, uint8_t w1_0, uint8_t w1_1,
                               uint8_t w0_0, uint8_t w0_1, uint8_t w0_2, uint8_t w0_3) noexcept {
        uint8_t* p[8];
        for (int i = 0; i < 8; ++i) p[i] = base + static_cast<size_t>(i) * stride;
        for (int i = 0; i < 4; ++i) Ops::gf8_r2_fwd(p[i], p[i + 4], nbytes, w2);
        Ops::gf8_r2_fwd(p[0], p[2], nbytes, w1_0);
        Ops::gf8_r2_fwd(p[1], p[3], nbytes, w1_0);
        Ops::gf8_r2_fwd(p[4], p[6], nbytes, w1_1);
        Ops::gf8_r2_fwd(p[5], p[7], nbytes, w1_1);
        Ops::gf8_r2_fwd(p[0], p[1], nbytes, w0_0);
        Ops::gf8_r2_fwd(p[2], p[3], nbytes, w0_1);
        Ops::gf8_r2_fwd(p[4], p[5], nbytes, w0_2);
        Ops::gf8_r2_fwd(p[6], p[7], nbytes, w0_3);
    }

    static void r2a_gf8_r8_inv(uint8_t* base, size_t stride, size_t nbytes,
                               uint8_t w2, uint8_t w1_0, uint8_t w1_1,
                               uint8_t w0_0, uint8_t w0_1, uint8_t w0_2, uint8_t w0_3) noexcept {
        uint8_t* p[8];
        for (int i = 0; i < 8; ++i) p[i] = base + static_cast<size_t>(i) * stride;
        Ops::gf8_r2_inv(p[0], p[1], nbytes, w0_0);
        Ops::gf8_r2_inv(p[2], p[3], nbytes, w0_1);
        Ops::gf8_r2_inv(p[4], p[5], nbytes, w0_2);
        Ops::gf8_r2_inv(p[6], p[7], nbytes, w0_3);
        Ops::gf8_r2_inv(p[0], p[2], nbytes, w1_0);
        Ops::gf8_r2_inv(p[1], p[3], nbytes, w1_0);
        Ops::gf8_r2_inv(p[4], p[6], nbytes, w1_1);
        Ops::gf8_r2_inv(p[5], p[7], nbytes, w1_1);
        for (int i = 0; i < 4; ++i) Ops::gf8_r2_inv(p[i], p[i + 4], nbytes, w2);
    }

    static void r2a_gf8_lch_fft_rec(const LchGF8Context& ctx, uint8_t* slab, size_t stride,
                                    size_t nbytes, uint32_t shift, int log_size,
                                    uint32_t input_limit, uint32_t output_limit) noexcept {
        if (log_size <= 0) return;
        const uint32_t size = 1u << log_size;
        if (output_limit == 0u || output_limit > size) output_limit = size;
        if (input_limit == 0u || input_limit > size) input_limit = size;

        if (input_limit >= size && output_limit >= size) {
            for (int stage = log_size - 1; stage >= 0; --stage) {
                const uint32_t half = 1u << stage;
                const uint32_t step = half << 1;
                for (uint32_t blk = 0; blk < size; blk += step) {
                    const uint8_t tw = ctx.tw[stage][(shift + blk) >> (stage + 1)];
                    for (uint32_t i = 0; i < half; ++i) {
                        Ops::gf8_r2_fwd(slab + static_cast<size_t>(blk + i) * stride,
                                        slab + static_cast<size_t>(blk + half + i) * stride,
                                        nbytes, tw);
                    }
                }
            }
            return;
        }

        const int top_stage = log_size - 1;
        const uint32_t half = 1u << top_stage;
        const uint8_t tw = ctx.tw[top_stage][shift >> log_size];
        const bool need_hi = (half < output_limit);
        const uint32_t active_i = pk_min_u32(half, input_limit);
        for (uint32_t i = 0; i < active_i; ++i) {
            uint8_t* lo_p = slab + static_cast<size_t>(i) * stride;
            uint8_t* hi_p = slab + static_cast<size_t>(half + i) * stride;
            if (i + half < input_limit) {
                if (need_hi) {
                    Ops::gf8_r2_fwd(lo_p, hi_p, nbytes, tw);
                } else {
                    Ops::scale_xor_buf(lo_p, hi_p, nbytes, tw);
                }
            } else if (need_hi) {
                std::memcpy(hi_p, lo_p, nbytes);
            }
        }
        const uint32_t child_in = pk_min_u32(input_limit, half);
        const uint32_t out_lo = pk_min_u32(output_limit, half);
        if (out_lo > 0u) {
            r2a_gf8_lch_fft_rec(ctx, slab, stride, nbytes, shift, top_stage, child_in, out_lo);
        }
        if (output_limit > half) {
            r2a_gf8_lch_fft_rec(ctx, slab + static_cast<size_t>(half) * stride, stride, nbytes,
                                shift + half, top_stage, child_in, output_limit - half);
        }
    }

    static void r2a_gf8_lch_fft_slab(const LchGF8Context& ctx, uint8_t* slab, size_t stride,
                                     size_t nbytes, uint32_t shift, uint32_t size,
                                     const LchKernelOpts&, uint32_t input_limit,
                                     uint32_t output_limit) noexcept {
        if (size <= 1u) return;
        const int log_size = static_cast<int>(pk_ctz_u32(size));
        r2a_gf8_lch_fft_rec(ctx, slab, stride, nbytes, shift, log_size, input_limit, output_limit);
    }

    static void r2a_gf8_lch_ifft_rec(const LchGF8Context& ctx, uint8_t* slab, size_t stride,
                                     size_t nbytes, uint32_t shift, int log_size,
                                     uint32_t input_limit) noexcept {
        if (log_size <= 0) return;
        const uint32_t size = 1u << log_size;
        if (input_limit == 0u || input_limit > size) input_limit = size;

        if (input_limit >= size) {
            for (int stage = 0; stage < log_size; ++stage) {
                const uint32_t half = 1u << stage;
                const uint32_t step = half << 1;
                for (uint32_t blk = 0; blk < size; blk += step) {
                    const uint8_t tw = ctx.tw[stage][(shift + blk) >> (stage + 1)];
                    for (uint32_t i = 0; i < half; ++i) {
                        Ops::gf8_r2_inv(slab + static_cast<size_t>(blk + i) * stride,
                                        slab + static_cast<size_t>(blk + half + i) * stride,
                                        nbytes, tw);
                    }
                }
            }
            return;
        }

        const int top_stage = log_size - 1;
        const uint32_t half = 1u << top_stage;
        if (input_limit <= half) {
            r2a_gf8_lch_ifft_rec(ctx, slab, stride, nbytes, shift, top_stage, input_limit);
            const uint8_t tw = ctx.tw[top_stage][shift >> log_size];
            for (uint32_t i = 0; i < half; ++i) {
                gf8_r2_inv_zero_hi(slab + static_cast<size_t>(i) * stride,
                                   slab + static_cast<size_t>(half + i) * stride,
                                   nbytes, tw);
            }
        } else {
            r2a_gf8_lch_ifft_rec(ctx, slab, stride, nbytes, shift, top_stage, half);
            r2a_gf8_lch_ifft_rec(ctx, slab + static_cast<size_t>(half) * stride, stride, nbytes,
                                 shift + half, top_stage, input_limit - half);
            const uint8_t tw = ctx.tw[top_stage][shift >> log_size];
            for (uint32_t i = 0; i < half; ++i) {
                Ops::gf8_r2_inv(slab + static_cast<size_t>(i) * stride,
                                slab + static_cast<size_t>(half + i) * stride,
                                nbytes, tw);
            }
        }
    }

    static void r2a_gf8_lch_ifft_slab(const LchGF8Context& ctx, uint8_t* slab, size_t stride,
                                      size_t nbytes, uint32_t shift, uint32_t size,
                                      const LchKernelOpts&, uint32_t input_limit) noexcept {
        if (size <= 1u) return;
        const int log_size = static_cast<int>(pk_ctz_u32(size));
        r2a_gf8_lch_ifft_rec(ctx, slab, stride, nbytes, shift, log_size, input_limit);
    }

    static void r2a_gf8_lch_formal_deriv_slab(const LchGF8Context& ctx, uint8_t* __restrict dst,
                                              const uint8_t* __restrict src, size_t stride,
                                              size_t nbytes, uint32_t size,
                                              const uint8_t* __restrict extra_xor_src) noexcept {
        if (size == 0u) return;
        const int log_size = static_cast<int>(pk_ctz_u32(size));
        for (uint32_t ip = 0; ip < size; ++ip) {
            uint8_t* drow = dst + static_cast<size_t>(ip) * stride;
            if (extra_xor_src != nullptr) {
                const uint8_t* esrc = extra_xor_src + static_cast<size_t>(ip) * stride;
                if (drow != esrc) std::memcpy(drow, esrc, nbytes);
            } else {
                std::memset(drow, 0, nbytes);
            }
            for (int j = 0; j < log_size; ++j) {
                const uint32_t bit = 1u << j;
                if ((ip & bit) == 0u) {
                    const uint8_t cb = ctx.c_bar[j];
                    if (cb != 0u) {
                        Ops::scale_xor_buf(drow, src + static_cast<size_t>(ip | bit) * stride, nbytes, cb);
                    }
                }
            }
        }
    }

    static void r2a_taylor_expand(uint8_t* slab, size_t stride, size_t nbytes,
                                  size_t n, size_t shift_deg) noexcept {
        if (n <= shift_deg) return;
        const size_t half = n >> 1;
        const size_t step = half / shift_deg;
        for (size_t k = n; k > half; --k) {
            const size_t idx = k - 1u;
            Ops::xor_buf(slab + (idx - half + step) * stride, slab + idx * stride, nbytes);
        }
        r2a_taylor_expand(slab, stride, nbytes, half, shift_deg);
        r2a_taylor_expand(slab + half * stride, stride, nbytes, half, shift_deg);
    }

    static void r2a_taylor_unexpand(uint8_t* slab, size_t stride, size_t nbytes,
                                    size_t n, size_t shift_deg) noexcept {
        if (n <= shift_deg) return;
        const size_t half = n >> 1;
        const size_t step = half / shift_deg;
        r2a_taylor_unexpand(slab, stride, nbytes, half, shift_deg);
        r2a_taylor_unexpand(slab + half * stride, stride, nbytes, half, shift_deg);
        for (size_t k = half; k < n; ++k) {
            Ops::xor_buf(slab + (k - half + step) * stride, slab + k * stride, nbytes);
        }
    }

    static void r2a_m2c_strided(uint8_t* base, size_t elem_stride, size_t nbytes, size_t n) noexcept {
        if (n <= 2u) return;
        if (n == 4u) {
            Ops::xor_buf(base + 2u * elem_stride, base + 3u * elem_stride, nbytes);
            Ops::xor_buf(base + 1u * elem_stride, base + 2u * elem_stride, nbytes);
            return;
        }
        if (n == 8u) {
            r2a_taylor_expand(base, elem_stride, nbytes, 8u, 4u);
            r2a_m2c_strided(base, elem_stride, nbytes, 4u);
            r2a_m2c_strided(base + 4u * elem_stride, elem_stride, nbytes, 4u);
            return;
        }
        if (n == 16u) {
            r2a_taylor_expand(base, elem_stride, nbytes, 16u, 4u);
            for (size_t j = 0; j < 4u; ++j) {
                r2a_m2c_strided(base + 4u * j * elem_stride, elem_stride, nbytes, 4u);
            }
            for (size_t k = 0; k < 4u; ++k) {
                r2a_m2c_strided(base + k * elem_stride, 4u * elem_stride, nbytes, 4u);
            }
            return;
        }
        const size_t M = n / 16u;
        r2a_taylor_expand(base, elem_stride, nbytes, n, 16u);
        for (size_t j = 0; j < M; ++j) {
            r2a_m2c_strided(base + 16u * j * elem_stride, elem_stride, nbytes, 16u);
        }
        for (size_t k = 0; k < 16u; ++k) {
            r2a_m2c_strided(base + k * elem_stride, 16u * elem_stride, nbytes, M);
        }
    }

    static void r2a_c2m_strided(uint8_t* base, size_t elem_stride, size_t nbytes, size_t n) noexcept {
        if (n <= 2u) return;
        if (n == 4u) {
            Ops::xor_buf(base + 1u * elem_stride, base + 2u * elem_stride, nbytes);
            Ops::xor_buf(base + 2u * elem_stride, base + 3u * elem_stride, nbytes);
            return;
        }
        if (n == 8u) {
            r2a_c2m_strided(base, elem_stride, nbytes, 4u);
            r2a_c2m_strided(base + 4u * elem_stride, elem_stride, nbytes, 4u);
            r2a_taylor_unexpand(base, elem_stride, nbytes, 8u, 4u);
            return;
        }
        if (n == 16u) {
            for (size_t k = 0; k < 4u; ++k) {
                r2a_c2m_strided(base + k * elem_stride, 4u * elem_stride, nbytes, 4u);
            }
            for (size_t j = 0; j < 4u; ++j) {
                r2a_c2m_strided(base + 4u * j * elem_stride, elem_stride, nbytes, 4u);
            }
            r2a_taylor_unexpand(base, elem_stride, nbytes, 16u, 4u);
            return;
        }
        const size_t M = n / 16u;
        for (size_t k = 0; k < 16u; ++k) {
            r2a_c2m_strided(base + k * elem_stride, 16u * elem_stride, nbytes, M);
        }
        for (size_t j = 0; j < M; ++j) {
            r2a_c2m_strided(base + 16u * j * elem_stride, elem_stride, nbytes, 16u);
        }
        r2a_taylor_unexpand(base, elem_stride, nbytes, n, 16u);
    }

    static void r2a_v3b_toggle(uint8_t* __restrict lo, const uint8_t* __restrict hi,
                               size_t nbytes, uint8_t a0_tilde) noexcept {
        Ops::scale_xor_buf(lo, hi, nbytes, a0_tilde);
    }

    static void r2a_v3b_gather_scale_256(uint8_t* __restrict c_buf,
                                         const uint8_t* __restrict col_base,
                                         size_t row_stride, size_t plane_bytes,
                                         const uint8_t* __restrict pow_tab_a1) noexcept {
        for (uint32_t k = 0u; k < 256u; ++k) {
            Ops::scale_buf(c_buf + static_cast<size_t>(k) * plane_bytes,
                           col_base + static_cast<size_t>(k) * row_stride,
                           plane_bytes, pow_tab_a1[k]);
        }
    }

    static void r2a_v3b_scatter_unscale_256(uint8_t* __restrict col_base,
                                            const uint8_t* __restrict c_buf,
                                            size_t row_stride, size_t plane_bytes,
                                            const uint8_t* __restrict inv_pow_tab_a1,
                                            uint8_t* __restrict opt_q1_acc,
                                            uint8_t a1_inv) noexcept {
        for (uint32_t k = 0u; k < 256u; ++k) {
            uint8_t* dst = col_base + static_cast<size_t>(k) * row_stride;
            Ops::scale_buf(dst, c_buf + static_cast<size_t>(k) * plane_bytes,
                           plane_bytes, inv_pow_tab_a1[k]);
            if (opt_q1_acc != nullptr) {
                Ops::scale_xor_buf(opt_q1_acc + static_cast<size_t>(k) * plane_bytes,
                                   dst, plane_bytes, a1_inv);
            }
        }
    }

    static void r2a_load_shard_gf16(uint8_t* __restrict dst_lo, uint8_t* __restrict dst_hi,
                                    const uint8_t* __restrict src, size_t nbytes_plane,
                                    bool wire_is_planar) noexcept {
        if (wire_is_planar) {
            for (size_t off = 0; off + 32u <= nbytes_plane; off += 32u) {
                std::memcpy(dst_lo + off, src + 2u * off, 32u);
                std::memcpy(dst_hi + off, src + 2u * off + 32u, 32u);
            }
            return;
        }
        for (size_t j = 0; j < nbytes_plane; ++j) {
            dst_lo[j] = src[2u * j];
            dst_hi[j] = src[2u * j + 1u];
        }
    }

    static void r2a_store_shard_gf16(uint8_t* __restrict dst,
                                     const uint8_t* __restrict src_lo,
                                     const uint8_t* __restrict src_hi,
                                     size_t nbytes_plane, bool wire_is_planar, bool) noexcept {
        if (wire_is_planar) {
            for (size_t off = 0; off + 32u <= nbytes_plane; off += 32u) {
                std::memcpy(dst + 2u * off, src_lo + off, 32u);
                std::memcpy(dst + 2u * off + 32u, src_hi + off, 32u);
            }
            return;
        }
        for (size_t j = 0; j < nbytes_plane; ++j) {
            dst[2u * j] = src_lo[j];
            dst[2u * j + 1u] = src_hi[j];
        }
    }

    // Separate-plane GF(2^16) constant multiply (safe in-place: dst_lo == src_lo, dst_hi == src_hi)
    static void r2a_tower_mul_planar_const(uint8_t* dst_lo, uint8_t* dst_hi,
                                           const uint8_t* src_lo, const uint8_t* src_hi,
                                           size_t nbytes, const TowerTwiddle& tw) noexcept {
        if (tw.kind == TwiddleKind::Zero) {
            std::memset(dst_lo, 0, nbytes);
            std::memset(dst_hi, 0, nbytes);
            return;
        }
        if (tw.kind == TwiddleKind::One) {
            if (dst_lo != src_lo) std::memcpy(dst_lo, src_lo, nbytes);
            if (dst_hi != src_hi) std::memcpy(dst_hi, src_hi, nbytes);
            return;
        }
        if (tw.kind == TwiddleKind::Subfield) {
            Ops::scale_buf(dst_lo, src_lo, nbytes, tw.k0);
            Ops::scale_buf(dst_hi, src_hi, nbytes, tw.k0);
            return;
        }
        alignas(32) uint8_t s_buf[1024];
        alignas(32) uint8_t p0_buf[1024];
        for (size_t off = 0; off < nbytes; off += sizeof(s_buf)) {
            const size_t len = pk_min_sz(sizeof(s_buf), nbytes - off);
            std::memcpy(s_buf, src_lo + off, len);
            Ops::xor_buf(s_buf, src_hi + off, len);
            Ops::scale_buf(p0_buf, src_lo + off, len, tw.k0);
            Ops::scale_buf(dst_lo + off, src_hi + off, len, tw.k1);
            Ops::xor_buf(dst_lo + off, p0_buf, len);
            Ops::scale_buf(dst_hi + off, s_buf, len, tw.k2);
            Ops::xor_buf(dst_hi + off, p0_buf, len);
        }
    }

    static void r2a_tower_bfly_fwd(uint8_t* __restrict x_lo, uint8_t* __restrict x_hi,
                                   uint8_t* __restrict y_lo, uint8_t* __restrict y_hi,
                                   size_t nbytes, const TowerTwiddle& tw) noexcept {
        if (tw.kind == TwiddleKind::Zero) {
            Ops::xor_buf(y_lo, x_lo, nbytes);
            Ops::xor_buf(y_hi, x_hi, nbytes);
            return;
        }
        if (tw.kind == TwiddleKind::One) {
            Ops::gf8_r2_fwd(x_lo, y_lo, nbytes, 1u);
            Ops::gf8_r2_fwd(x_hi, y_hi, nbytes, 1u);
            return;
        }
        if (tw.kind == TwiddleKind::Subfield) {
            Ops::gf8_r2_fwd(x_lo, y_lo, nbytes, tw.k0);
            Ops::gf8_r2_fwd(x_hi, y_hi, nbytes, tw.k0);
            return;
        }
        alignas(32) uint8_t s_buf[1024];
        alignas(32) uint8_t p0_buf[1024];
        for (size_t off = 0; off < nbytes; off += sizeof(s_buf)) {
            const size_t len = pk_min_sz(sizeof(s_buf), nbytes - off);
            std::memcpy(s_buf, y_lo + off, len);
            Ops::xor_buf(s_buf, y_hi + off, len);
            Ops::scale_buf(p0_buf, y_lo + off, len, tw.k0);
            Ops::xor_buf(x_lo + off, p0_buf, len);
            Ops::scale_xor_buf(x_lo + off, y_hi + off, len, tw.k1);
            Ops::xor_buf(x_hi + off, p0_buf, len);
            Ops::scale_xor_buf(x_hi + off, s_buf, len, tw.k2);
            Ops::xor_buf(y_lo + off, x_lo + off, len);
            Ops::xor_buf(y_hi + off, x_hi + off, len);
        }
    }

    static void r2a_tower_bfly_inv(uint8_t* __restrict x_lo, uint8_t* __restrict x_hi,
                                   uint8_t* __restrict y_lo, uint8_t* __restrict y_hi,
                                   size_t nbytes, const TowerTwiddle& tw) noexcept {
        if (tw.kind == TwiddleKind::Zero) {
            Ops::xor_buf(y_lo, x_lo, nbytes);
            Ops::xor_buf(y_hi, x_hi, nbytes);
            return;
        }
        if (tw.kind == TwiddleKind::One) {
            Ops::gf8_r2_inv(x_lo, y_lo, nbytes, 1u);
            Ops::gf8_r2_inv(x_hi, y_hi, nbytes, 1u);
            return;
        }
        if (tw.kind == TwiddleKind::Subfield) {
            Ops::gf8_r2_inv(x_lo, y_lo, nbytes, tw.k0);
            Ops::gf8_r2_inv(x_hi, y_hi, nbytes, tw.k0);
            return;
        }
        Ops::xor_buf(y_lo, x_lo, nbytes);
        Ops::xor_buf(y_hi, x_hi, nbytes);
        alignas(32) uint8_t s_buf[1024];
        alignas(32) uint8_t p0_buf[1024];
        for (size_t off = 0; off < nbytes; off += sizeof(s_buf)) {
            const size_t len = pk_min_sz(sizeof(s_buf), nbytes - off);
            std::memcpy(s_buf, y_lo + off, len);
            Ops::xor_buf(s_buf, y_hi + off, len);
            Ops::scale_buf(p0_buf, y_lo + off, len, tw.k0);
            Ops::xor_buf(x_lo + off, p0_buf, len);
            Ops::scale_xor_buf(x_lo + off, y_hi + off, len, tw.k1);
            Ops::xor_buf(x_hi + off, p0_buf, len);
            Ops::scale_xor_buf(x_hi + off, s_buf, len, tw.k2);
        }
    }

    static void r2a_tower_r4_fwd(uint8_t* lo0, uint8_t* hi0,
                                 uint8_t* lo1, uint8_t* hi1,
                                 uint8_t* lo2, uint8_t* hi2,
                                 uint8_t* lo3, uint8_t* hi3,
                                 size_t nbytes,
                                 const TowerTwiddle& tw_hi,
                                 const TowerTwiddle& tw_0,
                                 const TowerTwiddle& tw_1) noexcept {
        r2a_tower_bfly_fwd(lo0, hi0, lo2, hi2, nbytes, tw_hi);
        r2a_tower_bfly_fwd(lo1, hi1, lo3, hi3, nbytes, tw_hi);
        r2a_tower_bfly_fwd(lo0, hi0, lo1, hi1, nbytes, tw_0);
        r2a_tower_bfly_fwd(lo2, hi2, lo3, hi3, nbytes, tw_1);
    }

    static void r2a_tower_r4_inv(uint8_t* lo0, uint8_t* hi0,
                                 uint8_t* lo1, uint8_t* hi1,
                                 uint8_t* lo2, uint8_t* hi2,
                                 uint8_t* lo3, uint8_t* hi3,
                                 size_t nbytes,
                                 const TowerTwiddle& tw_hi,
                                 const TowerTwiddle& tw_0,
                                 const TowerTwiddle& tw_1) noexcept {
        r2a_tower_bfly_inv(lo0, hi0, lo1, hi1, nbytes, tw_0);
        r2a_tower_bfly_inv(lo2, hi2, lo3, hi3, nbytes, tw_1);
        r2a_tower_bfly_inv(lo0, hi0, lo2, hi2, nbytes, tw_hi);
        r2a_tower_bfly_inv(lo1, hi1, lo3, hi3, nbytes, tw_hi);
    }

    static void r2a_v3b_load_orbit(uint8_t* __restrict dst_lo, uint8_t* __restrict dst_hi,
                                   const uint8_t* __restrict src, size_t nbytes_plane,
                                   bool wire_is_planar, uint8_t toggle_a0) noexcept {
        r2a_load_shard_gf16(dst_lo, dst_hi, src, nbytes_plane, wire_is_planar);
        if (toggle_a0 != 0u) Ops::scale_xor_buf(dst_lo, dst_hi, nbytes_plane, toggle_a0);
    }

    static void r2a_v3b_store_orbit(uint8_t* __restrict dst,
                                    const uint8_t* __restrict src_lo,
                                    const uint8_t* __restrict src_hi,
                                    size_t nbytes_plane, bool wire_is_planar,
                                    uint8_t toggle_a0, bool use_nt_stores) noexcept {
        if (toggle_a0 == 0u) {
            r2a_store_shard_gf16(dst, src_lo, src_hi, nbytes_plane, wire_is_planar, use_nt_stores);
            return;
        }
        alignas(32) uint8_t tmp_lo[1024];
        for (size_t off = 0; off < nbytes_plane; off += sizeof(tmp_lo)) {
            const size_t len = pk_min_sz(sizeof(tmp_lo), nbytes_plane - off);
            std::memcpy(tmp_lo, src_lo + off, len);
            Ops::scale_xor_buf(tmp_lo, src_hi + off, len, toggle_a0);
            r2a_store_shard_gf16(dst + 2u * off, tmp_lo, src_hi + off, len, wire_is_planar, use_nt_stores);
        }
    }

    static void r2a_v3b_load_orbit_weighted(uint8_t* __restrict dst_lo, uint8_t* __restrict dst_hi,
                                            const uint8_t* __restrict src, size_t nbytes_plane,
                                            bool wire_is_planar, uint8_t toggle_a0,
                                            const TowerTwiddle& tw) noexcept {
        r2a_load_shard_gf16(dst_lo, dst_hi, src, nbytes_plane, wire_is_planar);
        if (toggle_a0 != 0u) Ops::scale_xor_buf(dst_lo, dst_hi, nbytes_plane, toggle_a0);
        r2a_tower_mul_planar_const(dst_lo, dst_hi, dst_lo, dst_hi, nbytes_plane, tw);
    }

    static void r2a_v3b_reveal_store_orbit(uint8_t* __restrict dst,
                                           const uint8_t* __restrict src_lo,
                                           const uint8_t* __restrict src_hi,
                                           size_t nbytes_plane, bool wire_is_planar,
                                           const TowerTwiddle& tw, uint8_t toggle_a0,
                                           bool use_nt_stores) noexcept {
        alignas(32) uint8_t tmp_lo[1024];
        alignas(32) uint8_t tmp_hi[1024];
        for (size_t off = 0; off < nbytes_plane; off += sizeof(tmp_lo)) {
            const size_t len = pk_min_sz(sizeof(tmp_lo), nbytes_plane - off);
            r2a_tower_mul_planar_const(tmp_lo, tmp_hi, src_lo + off, src_hi + off, len, tw);
            if (toggle_a0 != 0u) Ops::scale_xor_buf(tmp_lo, tmp_hi, len, toggle_a0);
            r2a_store_shard_gf16(dst + 2u * off, tmp_lo, tmp_hi, len, wire_is_planar, use_nt_stores);
        }
    }

    static void r2a_frob_fold(uint8_t* __restrict out_lo, uint8_t* __restrict out_hi,
                              const uint8_t* __restrict in_a, const uint8_t* __restrict in_b,
                              size_t nbytes, uint8_t m0) noexcept {
        if (out_lo != in_a) std::memcpy(out_lo, in_a, nbytes);
        if (m0 != 0u) Ops::scale_xor_buf(out_lo, in_b, nbytes, m0);
        if (out_hi != in_b) std::memcpy(out_hi, in_b, nbytes);
    }

    static void r2a_frob_unfold(uint8_t* __restrict out_a, uint8_t* __restrict out_b,
                                const uint8_t* __restrict in_lo, const uint8_t* __restrict in_hi,
                                size_t nbytes, uint8_t m0) noexcept {
        if (out_a != in_lo) std::memcpy(out_a, in_lo, nbytes);
        if (m0 != 0u) Ops::scale_xor_buf(out_a, in_hi, nbytes, m0);
        if (out_b != in_hi) std::memcpy(out_b, in_hi, nbytes);
    }

    static void r2a_load_shard_gf32(uint8_t* __restrict p0, uint8_t* __restrict p1,
                                    uint8_t* __restrict p2, uint8_t* __restrict p3,
                                    const uint8_t* __restrict src, size_t shard_slice_bytes,
                                    bool wire_is_planar) noexcept {
        const size_t n128 = shard_slice_bytes / 128u;
        for (size_t blk = 0; blk < n128; ++blk) {
            const uint8_t* s = src + blk * 128u;
            const size_t off = blk * 32u;
            if (wire_is_planar) {
                std::memcpy(p0 + off, s, 32u);
                std::memcpy(p1 + off, s + 32u, 32u);
                std::memcpy(p2 + off, s + 64u, 32u);
                std::memcpy(p3 + off, s + 96u, 32u);
            } else {
                for (size_t i = 0; i < 32u; ++i) {
                    p0[off + i] = s[4u * i + 0u];
                    p1[off + i] = s[4u * i + 1u];
                    p2[off + i] = s[4u * i + 2u];
                    p3[off + i] = s[4u * i + 3u];
                }
            }
        }
        const size_t rem = shard_slice_bytes - n128 * 128u;
        if (rem > 0u) {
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

    static void r2a_store_shard_gf32(uint8_t* __restrict dst,
                                     const uint8_t* __restrict p0, const uint8_t* __restrict p1,
                                     const uint8_t* __restrict p2, const uint8_t* __restrict p3,
                                     size_t shard_slice_bytes, bool wire_is_planar, bool) noexcept {
        const size_t n128 = shard_slice_bytes / 128u;
        for (size_t blk = 0; blk < n128; ++blk) {
            uint8_t* d = dst + blk * 128u;
            const size_t off = blk * 32u;
            if (wire_is_planar) {
                std::memcpy(d, p0 + off, 32u);
                std::memcpy(d + 32u, p1 + off, 32u);
                std::memcpy(d + 64u, p2 + off, 32u);
                std::memcpy(d + 96u, p3 + off, 32u);
            } else {
                for (size_t i = 0; i < 32u; ++i) {
                    d[4u * i + 0u] = p0[off + i];
                    d[4u * i + 1u] = p1[off + i];
                    d[4u * i + 2u] = p2[off + i];
                    d[4u * i + 3u] = p3[off + i];
                }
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

    static void r2a_gf32_mul_planar_const(uint8_t* d0, uint8_t* d1, uint8_t* d2, uint8_t* d3,
                                          const uint8_t* s0, const uint8_t* s1,
                                          const uint8_t* s2, const uint8_t* s3,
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
        const uint16_t wlo = static_cast<uint16_t>(w & 0xFFFFu);
        const uint16_t whi = static_cast<uint16_t>(w >> 16);
        if (whi == 0u) {
            const TowerTwiddle tw = pk_make_twiddle(wlo, alpha);
            r2a_tower_mul_planar_const(d0, d1, s0, s1, nbytes_plane, tw);
            r2a_tower_mul_planar_const(d2, d3, s2, s3, nbytes_plane, tw);
            return;
        }
        const TowerTwiddle tw0 = pk_make_twiddle(wlo, alpha);
        const TowerTwiddle tw1 = pk_make_twiddle(pk_tower_mul(beta, whi, alpha), alpha);
        const TowerTwiddle tw2 = pk_make_twiddle(static_cast<uint16_t>(wlo ^ whi), alpha);
        alignas(32) uint8_t sum_lo[512], sum_hi[512];
        alignas(32) uint8_t p0_lo[512], p0_hi[512];
        alignas(32) uint8_t p1_lo[512], p1_hi[512];
        alignas(32) uint8_t p2_lo[512], p2_hi[512];
        for (size_t off = 0; off < nbytes_plane; off += sizeof(sum_lo)) {
            const size_t len = pk_min_sz(sizeof(sum_lo), nbytes_plane - off);
            std::memcpy(sum_lo, s0 + off, len);
            std::memcpy(sum_hi, s1 + off, len);
            Ops::xor_buf(sum_lo, s2 + off, len);
            Ops::xor_buf(sum_hi, s3 + off, len);
            r2a_tower_mul_planar_const(p0_lo, p0_hi, s0 + off, s1 + off, len, tw0);
            r2a_tower_mul_planar_const(p1_lo, p1_hi, s2 + off, s3 + off, len, tw1);
            r2a_tower_mul_planar_const(p2_lo, p2_hi, sum_lo, sum_hi, len, tw2);
            std::memcpy(d0 + off, p0_lo, len);
            std::memcpy(d1 + off, p0_hi, len);
            Ops::xor_buf(d0 + off, p1_lo, len);
            Ops::xor_buf(d1 + off, p1_hi, len);
            std::memcpy(d2 + off, p0_lo, len);
            std::memcpy(d3 + off, p0_hi, len);
            Ops::xor_buf(d2 + off, p2_lo, len);
            Ops::xor_buf(d3 + off, p2_hi, len);
        }
    }

    static void r2a_v4b_rem_to_point(uint8_t* __restrict p0, uint8_t* __restrict p1,
                                     uint8_t* __restrict p2, uint8_t* __restrict p3,
                                     size_t nbytes_plane, uint8_t y0_star,
                                     const TowerTwiddle& tw_a01) noexcept {
        if (y0_star != 0u) {
            Ops::scale_xor_buf(p0, p1, nbytes_plane, y0_star);
            Ops::scale_xor_buf(p2, p3, nbytes_plane, y0_star);
        }
        alignas(32) uint8_t prod_lo[1024];
        alignas(32) uint8_t prod_hi[1024];
        for (size_t off = 0; off < nbytes_plane; off += sizeof(prod_lo)) {
            const size_t len = pk_min_sz(sizeof(prod_lo), nbytes_plane - off);
            r2a_tower_mul_planar_const(prod_lo, prod_hi, p2 + off, p3 + off, len, tw_a01);
            Ops::xor_buf(p0 + off, prod_lo, len);
            Ops::xor_buf(p1 + off, prod_hi, len);
        }
    }

    static void r2a_v4b_point_to_rem(uint8_t* __restrict p0, uint8_t* __restrict p1,
                                     uint8_t* __restrict p2, uint8_t* __restrict p3,
                                     size_t nbytes_plane, uint8_t y0_star,
                                     const TowerTwiddle& tw_a01) noexcept {
        alignas(32) uint8_t prod_lo[1024];
        alignas(32) uint8_t prod_hi[1024];
        for (size_t off = 0; off < nbytes_plane; off += sizeof(prod_lo)) {
            const size_t len = pk_min_sz(sizeof(prod_lo), nbytes_plane - off);
            r2a_tower_mul_planar_const(prod_lo, prod_hi, p2 + off, p3 + off, len, tw_a01);
            Ops::xor_buf(p0 + off, prod_lo, len);
            Ops::xor_buf(p1 + off, prod_hi, len);
        }
        if (y0_star != 0u) {
            Ops::scale_xor_buf(p0, p1, nbytes_plane, y0_star);
            Ops::scale_xor_buf(p2, p3, nbytes_plane, y0_star);
        }
    }

    static void r2a_hasse_log_deriv(const uint8_t* __restrict beta_256,
                                    const uint8_t* __restrict beta2_256,
                                    const uint8_t* __restrict t_e,
                                    const uint8_t* __restrict n_e,
                                    size_t n_e_orb,
                                    uint8_t* __restrict out_log_der_256) noexcept {
        if (n_e_orb == 0u) {
            std::memset(out_log_der_256, 0, 256u);
            return;
        }
        for (uint32_t r = 0u; r < 256u; ++r) {
            const uint8_t b = beta_256[r];
            const uint8_t b2 = beta2_256[r];
            uint8_t acc = 0u;
            for (size_t i = 0; i < n_e_orb; ++i) {
                const uint8_t d = static_cast<uint8_t>(b2 ^ n_e[i] ^ pk_gf256_mul(b, t_e[i]));
                acc = static_cast<uint8_t>(acc ^ pk_gf256_mul(t_e[i], pk_gf256_inv(d)));
            }
            out_log_der_256[r] = acc;
        }
    }

    static void r2a_v3b_quadratic_locator(const uint8_t* __restrict orb_xlo,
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
        for (uint32_t p = 0u; p < n_orbits; ++p) {
            const uint8_t a1 = orb_a1[p];
            if (a1 == 0u) {
                out_lam[p] = 0u;
                out_lam_d_inv[p] = 0u;
                continue;
            }
            const uint8_t xlo = orb_xlo[p];
            const uint8_t xhi = orb_xhi[p];
            const uint8_t x2lo = orb_x2lo[p];
            const uint8_t x2hi = orb_x2hi[p];
            uint16_t acc = 1u;
            for (size_t e = 0; e < n_e_orb; ++e) {
                uint8_t qlo = static_cast<uint8_t>(x2lo ^ n_e[e] ^ pk_gf256_mul(xlo, t_e[e]));
                const uint8_t qhi = static_cast<uint8_t>(x2hi ^ pk_gf256_mul(xhi, t_e[e]));
                if ((qlo | qhi) == 0u) qlo = 1u;
                const uint16_t q = static_cast<uint16_t>(qlo | (static_cast<uint16_t>(qhi) << 8));
                acc = pk_tower_mul(acc, q, alpha);
            }
            if (has_punctured_zero_coset) {
                const uint8_t alo = pk_gf256_mul(static_cast<uint8_t>(acc & 0xFFu), a1);
                const uint8_t ahi = pk_gf256_mul(static_cast<uint8_t>(acc >> 8), a1);
                acc = static_cast<uint16_t>(alo | (static_cast<uint16_t>(ahi) << 8));
            }
            if (active_erased[p] == 0u) {
                out_lam[p] = acc;
                out_lam_d_inv[p] = 0u;
            } else {
                const uint8_t dlo = pk_gf256_mul(static_cast<uint8_t>(acc & 0xFFu), a1);
                const uint8_t dhi = pk_gf256_mul(static_cast<uint8_t>(acc >> 8), a1);
                const uint16_t d = static_cast<uint16_t>(dlo | (static_cast<uint16_t>(dhi) << 8));
                out_lam[p] = 0u;
                out_lam_d_inv[p] = pk_tower_inv(d, alpha);
            }
        }
    }

    static void r2a_fwht_mod65535(uint32_t* arr, uint32_t n, uint16_t* /*tmp_u16*/) noexcept {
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

    static void r2a_fwht_locator_logs_all(const FwhtGF16Table& tab,
                                          const uint16_t* erased_pts, size_t num_erased,
                                          uint16_t* out_log_u16) noexcept {
        std::memset(out_log_u16, 0, 65536u * sizeof(uint16_t));
        if (num_erased == 0u) return;
        for (size_t i = 0; i < num_erased; ++i) {
            out_log_u16[erased_pts[i]] = 1u;
        }
        pk_fwht_mod65535_u16(out_log_u16, 65536u);
        pk_fwht_mul_mod65535_u16(out_log_u16, tab.fwht_kernel, 65536u);
        pk_fwht_mod65535_u16(out_log_u16, 65536u);
    }

    static void r2a_fwht_locator_all_values(const FwhtGF16Table& tab,
                                            const uint16_t* erased_pts, size_t num_erased,
                                            uint32_t* scratch_u32, uint16_t* out_u16) noexcept {
        if (num_erased == 0u) {
            for (uint32_t i = 0u; i < 65536u; ++i) out_u16[i] = 1u;
            return;
        }
        uint16_t* buf = reinterpret_cast<uint16_t*>(scratch_u32);
        r2a_fwht_locator_logs_all(tab, erased_pts, num_erased, buf);
        for (uint32_t i = 0u; i < 65536u; ++i) {
            out_u16[i] = tab.exp_val[buf[i]];
        }
    }

    static void r2a_fwht_locator_active_parent(const FwhtGF16Table& tab,
                                               const uint16_t* log_by_idx,
                                               const uint16_t* kernel_scaled,
                                               uint32_t n_pts,
                                               const uint32_t* erased_idx, size_t num_erased,
                                               uint32_t* scratch_u32, uint16_t* out_u16) noexcept {
        if (num_erased == 0u) {
            for (uint32_t i = 0u; i < n_pts; ++i) out_u16[i] = 1u;
            return;
        }
        uint16_t* buf = reinterpret_cast<uint16_t*>(scratch_u32);
        std::memset(buf, 0, static_cast<size_t>(n_pts) * sizeof(uint16_t));
        if (num_erased <= 12u) {
            for (size_t k = 0; k < num_erased; ++k) {
                const uint32_t e = erased_idx[k];
                for (uint32_t i = 0u; i < n_pts; ++i) {
                    uint32_t s = static_cast<uint32_t>(buf[i]) +
                                 static_cast<uint32_t>(log_by_idx[i ^ e]);
                    if (s >= 65535u) s -= 65535u;
                    buf[i] = static_cast<uint16_t>(s);
                }
            }
            for (uint32_t i = 0u; i < n_pts; ++i) out_u16[i] = tab.exp_val[buf[i]];
            return;
        }
        for (size_t k = 0; k < num_erased; ++k) buf[erased_idx[k]] = 1u;
        pk_fwht_mod65535_u16(buf, n_pts);
        pk_fwht_mul_mod65535_u16(buf, kernel_scaled, n_pts);
        pk_fwht_mod65535_u16(buf, n_pts);
        for (uint32_t i = 0u; i < n_pts; ++i) out_u16[i] = tab.exp_val[buf[i]];
    }

    static constexpr R2AKernelTable kR2A = {
        Ops::kName,
        &r2a_gf8_r2_fwd,
        &r2a_gf8_r2_inv,
        &r2a_gf8_r4_cantor_fwd,
        &r2a_gf8_r4_cantor_inv,
        &r2a_gf8_r4_f4_fwd,
        &r2a_gf8_r4_f4_inv,
        &r2a_gf8_r8_fwd,
        &r2a_gf8_r8_inv,
        &r2a_gf8_lch_fft_slab,
        &r2a_gf8_lch_ifft_slab,
        &r2a_gf8_lch_formal_deriv_slab,
        &r2a_taylor_expand,
        &r2a_taylor_unexpand,
        &r2a_m2c_strided,
        &r2a_c2m_strided,
        &Ops::xor_buf,
        &Ops::scale_buf,
        &Ops::scale_xor_buf,
        &r2a_v3b_toggle,
        &r2a_v3b_gather_scale_256,
        &r2a_v3b_scatter_unscale_256,
        &r2a_v3b_load_orbit,
        &r2a_v3b_store_orbit,
        &r2a_v3b_load_orbit_weighted,
        &r2a_v3b_reveal_store_orbit,
        &r2a_tower_r4_fwd,
        &r2a_tower_r4_inv,
        &r2a_hasse_log_deriv,
        &r2a_v3b_quadratic_locator,
        &r2a_frob_fold,
        &r2a_frob_unfold,
        &r2a_tower_mul_planar_const,
        &r2a_tower_bfly_fwd,
        &r2a_tower_bfly_inv,
        &r2a_load_shard_gf16,
        &r2a_store_shard_gf16,
        &r2a_load_shard_gf32,
        &r2a_store_shard_gf32,
        &r2a_gf32_mul_planar_const,
        &r2a_v4b_rem_to_point,
        &r2a_v4b_point_to_rem,
        &r2a_fwht_mod65535,
        &r2a_fwht_locator_all_values,
        &r2a_fwht_locator_logs_all,
        &r2a_fwht_locator_active_parent,
        &Ops::sfence,
    };

    static constexpr PortableKernelTable kTable = {
        Ops::kName,
        &Ops::xor_buf,
        &Ops::scale_buf,
        &Ops::scale_xor_buf,
        &Ops::affine_inplace,
        &Ops::gf8_r2_fwd,
        &Ops::gf8_r2_inv,
        &gf8_r2_inv_zero_hi,
        &deinterleave_64B,
        &interleave_64B,
        &tower_scale_planar,
        &tower_scale_xor_planar,
        &tower_r2_fwd_planar,
        &tower_r2_inv_planar,
        &tower_r2_inv_zero_hi_planar,
        &kR2A,
    };

    static const PortableKernelTable& portable_table() noexcept {
        return kTable;
    }
};

}  // namespace
