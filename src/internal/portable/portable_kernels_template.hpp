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
#include "shard_ec/shard_ec_kernels.hpp"
#include "split_nibble_tables.hpp"

namespace {

using fafft::TowerTwiddle;
using fafft::Tower32Twiddle;
using fafft::TwiddleKind;
using fafft::Twiddle32Kind;
using fafft::portable::PortableKernelTable;
using fafft::r2a::FwhtGF16Table;
using fafft::r2a::LchGF8Context;
using fafft::r2a::LchKernelOpts;
using fafft::r2a::R2AKernelTable;
using fafft::r2b32::R2B32DecoupledF4;
using fafft::r2b32::R2B32KernelTable;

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

inline bool pk_twiddle_is_subfield(const TowerTwiddle& tw) noexcept {
    return tw.kind == TwiddleKind::Zero ||
           tw.kind == TwiddleKind::One ||
           tw.kind == TwiddleKind::Subfield;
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
        Ops::tower_r2_fwd_planar_general(x, y, tw.k0, tw.k1, tw.k2, bytes);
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
        Ops::tower_r2_inv_planar_general(x, y, tw.k0, tw.k1, tw.k2, bytes);
    }

    static void tower_r2_fwd_2pair_planar(uint8_t* __restrict x0, uint8_t* __restrict y0,
                                          uint8_t* __restrict x1, uint8_t* __restrict y1,
                                          const TowerTwiddle& tw, size_t bytes) noexcept {
        if (tw.kind == TwiddleKind::Zero) {
            Ops::xor_buf(y0, x0, bytes);
            Ops::xor_buf(y1, x1, bytes);
            return;
        }
        if (tw.kind == TwiddleKind::One) {
            Ops::gf8_r2_fwd(x0, y0, bytes, 1u);
            Ops::gf8_r2_fwd(x1, y1, bytes, 1u);
            return;
        }
        if (tw.kind == TwiddleKind::Subfield) {
            Ops::gf8_r2_fwd(x0, y0, bytes, tw.k0);
            Ops::gf8_r2_fwd(x1, y1, bytes, tw.k0);
            return;
        }
        Ops::tower_r2_fwd_2pair_planar_general(x0, y0, x1, y1, tw.k0, tw.k1, tw.k2, bytes);
    }

    static void tower_r2_inv_2pair_planar(uint8_t* __restrict x0, uint8_t* __restrict y0,
                                          uint8_t* __restrict x1, uint8_t* __restrict y1,
                                          const TowerTwiddle& tw, size_t bytes) noexcept {
        if (tw.kind == TwiddleKind::Zero) {
            Ops::xor_buf(y0, x0, bytes);
            Ops::xor_buf(y1, x1, bytes);
            return;
        }
        if (tw.kind == TwiddleKind::One) {
            Ops::gf8_r2_inv(x0, y0, bytes, 1u);
            Ops::gf8_r2_inv(x1, y1, bytes, 1u);
            return;
        }
        if (tw.kind == TwiddleKind::Subfield) {
            Ops::gf8_r2_inv(x0, y0, bytes, tw.k0);
            Ops::gf8_r2_inv(x1, y1, bytes, tw.k0);
            return;
        }
        Ops::tower_r2_inv_2pair_planar_general(x0, y0, x1, y1, tw.k0, tw.k1, tw.k2, bytes);
    }

    static void tower_r4_fwd_planar(uint8_t* __restrict p0, uint8_t* __restrict p1,
                                    uint8_t* __restrict p2, uint8_t* __restrict p3,
                                    const TowerTwiddle& tw02,
                                    const TowerTwiddle& tw01,
                                    const TowerTwiddle& tw23,
                                    size_t bytes) noexcept {
        if (pk_twiddle_is_subfield(tw02) &&
            pk_twiddle_is_subfield(tw01) &&
            pk_twiddle_is_subfield(tw23)) {
            Ops::gf8_r4_fwd(p0, p1, p2, p3, bytes, tw02.k0, tw01.k0, tw23.k0);
            return;
        }
        constexpr size_t kStrip = 512u;
        for (size_t off = 0u; off < bytes; off += kStrip) {
            const size_t chunk = pk_min_sz(kStrip, bytes - off);
            tower_r2_fwd_2pair_planar(p0 + off, p2 + off, p1 + off, p3 + off, tw02, chunk);
            tower_r2_fwd_planar(p0 + off, p1 + off, tw01, chunk);
            tower_r2_fwd_planar(p2 + off, p3 + off, tw23, chunk);
        }
    }

    static void tower_r4_inv_planar(uint8_t* __restrict p0, uint8_t* __restrict p1,
                                    uint8_t* __restrict p2, uint8_t* __restrict p3,
                                    const TowerTwiddle& tw02,
                                    const TowerTwiddle& tw01,
                                    const TowerTwiddle& tw23,
                                    size_t bytes) noexcept {
        if (pk_twiddle_is_subfield(tw02) &&
            pk_twiddle_is_subfield(tw01) &&
            pk_twiddle_is_subfield(tw23)) {
            Ops::gf8_r4_inv(p0, p1, p2, p3, bytes, tw02.k0, tw01.k0, tw23.k0);
            return;
        }
        constexpr size_t kStrip = 512u;
        for (size_t off = 0u; off < bytes; off += kStrip) {
            const size_t chunk = pk_min_sz(kStrip, bytes - off);
            tower_r2_inv_planar(p0 + off, p1 + off, tw01, chunk);
            tower_r2_inv_planar(p2 + off, p3 + off, tw23, chunk);
            tower_r2_inv_2pair_planar(p0 + off, p2 + off, p1 + off, p3 + off, tw02, chunk);
        }
    }

    static void tower_r2_fwd_planar_batch(uint8_t* base, uint32_t count,
                                          size_t row_stride, size_t pair_step,
                                          const TowerTwiddle& tw, size_t bytes) noexcept {
        if (tw.kind == TwiddleKind::Zero) {
            for (uint32_t r = 0u; r < count; ++r) {
                uint8_t* x = base + static_cast<size_t>(r) * row_stride;
                Ops::xor_buf(x + pair_step, x, bytes);
            }
            return;
        }
        if (tw.kind == TwiddleKind::One) {
            for (uint32_t r = 0u; r < count; ++r) {
                uint8_t* x = base + static_cast<size_t>(r) * row_stride;
                Ops::gf8_r2_fwd(x, x + pair_step, bytes, 1u);
            }
            return;
        }
        if (tw.kind == TwiddleKind::Subfield) {
            for (uint32_t r = 0u; r < count; ++r) {
                uint8_t* x = base + static_cast<size_t>(r) * row_stride;
                Ops::gf8_r2_fwd(x, x + pair_step, bytes, tw.k0);
            }
            return;
        }
        Ops::tower_r2_fwd_planar_general_batch(
            base, count, row_stride, pair_step, tw.k0, tw.k1, tw.k2, bytes);
    }

    static void tower_r2_inv_planar_batch(uint8_t* base, uint32_t count,
                                          size_t row_stride, size_t pair_step,
                                          const TowerTwiddle& tw, size_t bytes) noexcept {
        if (tw.kind == TwiddleKind::Zero) {
            for (uint32_t r = 0u; r < count; ++r) {
                uint8_t* x = base + static_cast<size_t>(r) * row_stride;
                Ops::xor_buf(x + pair_step, x, bytes);
            }
            return;
        }
        if (tw.kind == TwiddleKind::One) {
            for (uint32_t r = 0u; r < count; ++r) {
                uint8_t* x = base + static_cast<size_t>(r) * row_stride;
                Ops::gf8_r2_inv(x, x + pair_step, bytes, 1u);
            }
            return;
        }
        if (tw.kind == TwiddleKind::Subfield) {
            for (uint32_t r = 0u; r < count; ++r) {
                uint8_t* x = base + static_cast<size_t>(r) * row_stride;
                Ops::gf8_r2_inv(x, x + pair_step, bytes, tw.k0);
            }
            return;
        }
        Ops::tower_r2_inv_planar_general_batch(
            base, count, row_stride, pair_step, tw.k0, tw.k1, tw.k2, bytes);
    }

    static void tower_r2_fwd_2batch_planar(uint8_t* base0, uint8_t* base1, uint32_t count,
                                           size_t row_stride, size_t pair_step,
                                           const TowerTwiddle& tw, size_t bytes) noexcept {
        if (tw.kind == TwiddleKind::Zero) {
            for (uint32_t r = 0u; r < count; ++r) {
                uint8_t* x0 = base0 + static_cast<size_t>(r) * row_stride;
                uint8_t* x1 = base1 + static_cast<size_t>(r) * row_stride;
                Ops::xor_buf(x0 + pair_step, x0, bytes);
                Ops::xor_buf(x1 + pair_step, x1, bytes);
            }
            return;
        }
        if (tw.kind == TwiddleKind::One) {
            for (uint32_t r = 0u; r < count; ++r) {
                uint8_t* x0 = base0 + static_cast<size_t>(r) * row_stride;
                uint8_t* x1 = base1 + static_cast<size_t>(r) * row_stride;
                Ops::gf8_r2_fwd(x0, x0 + pair_step, bytes, 1u);
                Ops::gf8_r2_fwd(x1, x1 + pair_step, bytes, 1u);
            }
            return;
        }
        if (tw.kind == TwiddleKind::Subfield) {
            for (uint32_t r = 0u; r < count; ++r) {
                uint8_t* x0 = base0 + static_cast<size_t>(r) * row_stride;
                uint8_t* x1 = base1 + static_cast<size_t>(r) * row_stride;
                Ops::gf8_r2_fwd(x0, x0 + pair_step, bytes, tw.k0);
                Ops::gf8_r2_fwd(x1, x1 + pair_step, bytes, tw.k0);
            }
            return;
        }
        Ops::tower_r2_fwd_2batch_planar_general(
            base0, base1, count, row_stride, pair_step, tw.k0, tw.k1, tw.k2, bytes);
    }

    static void tower_r2_inv_2batch_planar(uint8_t* base0, uint8_t* base1, uint32_t count,
                                           size_t row_stride, size_t pair_step,
                                           const TowerTwiddle& tw, size_t bytes) noexcept {
        if (tw.kind == TwiddleKind::Zero) {
            for (uint32_t r = 0u; r < count; ++r) {
                uint8_t* x0 = base0 + static_cast<size_t>(r) * row_stride;
                uint8_t* x1 = base1 + static_cast<size_t>(r) * row_stride;
                Ops::xor_buf(x0 + pair_step, x0, bytes);
                Ops::xor_buf(x1 + pair_step, x1, bytes);
            }
            return;
        }
        if (tw.kind == TwiddleKind::One) {
            for (uint32_t r = 0u; r < count; ++r) {
                uint8_t* x0 = base0 + static_cast<size_t>(r) * row_stride;
                uint8_t* x1 = base1 + static_cast<size_t>(r) * row_stride;
                Ops::gf8_r2_inv(x0, x0 + pair_step, bytes, 1u);
                Ops::gf8_r2_inv(x1, x1 + pair_step, bytes, 1u);
            }
            return;
        }
        if (tw.kind == TwiddleKind::Subfield) {
            for (uint32_t r = 0u; r < count; ++r) {
                uint8_t* x0 = base0 + static_cast<size_t>(r) * row_stride;
                uint8_t* x1 = base1 + static_cast<size_t>(r) * row_stride;
                Ops::gf8_r2_inv(x0, x0 + pair_step, bytes, tw.k0);
                Ops::gf8_r2_inv(x1, x1 + pair_step, bytes, tw.k0);
            }
            return;
        }
        Ops::tower_r2_inv_2batch_planar_general(
            base0, base1, count, row_stride, pair_step, tw.k0, tw.k1, tw.k2, bytes);
    }

    static void tower_r4_fwd_planar_batch(uint8_t* base, uint32_t quarter,
                                          size_t row_stride, size_t bytes,
                                          const TowerTwiddle& tw02,
                                          const TowerTwiddle& tw01,
                                          const TowerTwiddle& tw23) noexcept {
        if (quarter == 0u || bytes == 0u) return;
        if (pk_twiddle_is_subfield(tw02) &&
            pk_twiddle_is_subfield(tw01) &&
            pk_twiddle_is_subfield(tw23)) {
            Ops::gf8_r4_fwd_batch(base, quarter, row_stride, bytes, tw02.k0, tw01.k0, tw23.k0);
            return;
        }
        constexpr size_t kStrip = 512u;
        const size_t strip_cap = pk_min_sz(kStrip, bytes);
        const uint32_t b_rows = (strip_cap <= 4096u)
                                    ? static_cast<uint32_t>(4096u / strip_cap)
                                    : 1u;
        const size_t q_step = static_cast<size_t>(quarter) * row_stride;
        const size_t h_step = q_step << 1u;
        for (uint32_t i0 = 0u; i0 < quarter; i0 += b_rows) {
            const uint32_t cnt = pk_min_u32(b_rows, quarter - i0);
            uint8_t* row_base = base + static_cast<size_t>(i0) * row_stride;
            for (size_t off = 0u; off < bytes; off += kStrip) {
                const size_t chunk = pk_min_sz(kStrip, bytes - off);
                uint8_t* p0 = row_base + off;
                uint8_t* p1 = p0 + q_step;
                uint8_t* p2 = p0 + h_step;
                tower_r2_fwd_2batch_planar(p0, p1, cnt, row_stride, h_step, tw02, chunk);
                tower_r2_fwd_planar_batch(p0, cnt, row_stride, q_step, tw01, chunk);
                tower_r2_fwd_planar_batch(p2, cnt, row_stride, q_step, tw23, chunk);
            }
        }
    }

    static void tower_r4_inv_planar_batch(uint8_t* base, uint32_t quarter,
                                          size_t row_stride, size_t bytes,
                                          const TowerTwiddle& tw02,
                                          const TowerTwiddle& tw01,
                                          const TowerTwiddle& tw23) noexcept {
        if (quarter == 0u || bytes == 0u) return;
        if (pk_twiddle_is_subfield(tw02) &&
            pk_twiddle_is_subfield(tw01) &&
            pk_twiddle_is_subfield(tw23)) {
            Ops::gf8_r4_inv_batch(base, quarter, row_stride, bytes, tw02.k0, tw01.k0, tw23.k0);
            return;
        }
        constexpr size_t kStrip = 512u;
        const size_t strip_cap = pk_min_sz(kStrip, bytes);
        const uint32_t b_rows = (strip_cap <= 4096u)
                                    ? static_cast<uint32_t>(4096u / strip_cap)
                                    : 1u;
        const size_t q_step = static_cast<size_t>(quarter) * row_stride;
        const size_t h_step = q_step << 1u;
        for (uint32_t i0 = 0u; i0 < quarter; i0 += b_rows) {
            const uint32_t cnt = pk_min_u32(b_rows, quarter - i0);
            uint8_t* row_base = base + static_cast<size_t>(i0) * row_stride;
            for (size_t off = 0u; off < bytes; off += kStrip) {
                const size_t chunk = pk_min_sz(kStrip, bytes - off);
                uint8_t* p0 = row_base + off;
                uint8_t* p1 = p0 + q_step;
                uint8_t* p2 = p0 + h_step;
                tower_r2_inv_planar_batch(p0, cnt, row_stride, q_step, tw01, chunk);
                tower_r2_inv_planar_batch(p2, cnt, row_stride, q_step, tw23, chunk);
                tower_r2_inv_2batch_planar(p0, p1, cnt, row_stride, h_step, tw02, chunk);
            }
        }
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
        Ops::gf8_r4_fwd(p0, p1, p2, p3, nbytes, w_hi, w0, w1);
    }

    static void r2a_gf8_r4_cantor_inv(uint8_t* base, size_t stride, size_t nbytes,
                                      uint8_t w_hi, uint8_t w0, uint8_t w1, uint8_t) noexcept {
        uint8_t* p0 = base;
        uint8_t* p1 = base + stride;
        uint8_t* p2 = base + 2u * stride;
        uint8_t* p3 = base + 3u * stride;
        Ops::gf8_r4_inv(p0, p1, p2, p3, nbytes, w_hi, w0, w1);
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
        if (log_size <= 0 || log_size > 8) return;
        const uint32_t size = 1u << log_size;
        if (output_limit == 0u || output_limit > size) output_limit = size;
        if (input_limit == 0u || input_limit > size) input_limit = size;

        if (input_limit >= size && output_limit >= size) {
            int stage = log_size - 1;
            while (stage >= 1) {
                const uint32_t quarter = 1u << (stage - 1);
                const uint32_t step = quarter << 2;
                for (uint32_t blk = 0; blk < size; blk += step) {
                    const uint8_t tw02 = ctx.tw[stage][(shift + blk) >> (stage + 1)];
                    const uint8_t tw01 = ctx.tw[stage - 1][(shift + blk) >> stage];
                    const uint8_t tw23 = ctx.tw[stage - 1][(shift + blk + 2u * quarter) >> stage];
                    Ops::gf8_r4_fwd_batch(
                        slab + static_cast<size_t>(blk) * stride,
                        quarter, stride, nbytes, tw02, tw01, tw23);
                }
                stage -= 2;
            }
            if (stage == 0) {
                for (uint32_t blk = 0; blk < size; blk += 2u) {
                    const uint8_t tw = ctx.tw[0][(shift + blk) >> 1];
                    Ops::gf8_r2_fwd(slab + static_cast<size_t>(blk) * stride,
                                    slab + static_cast<size_t>(blk + 1u) * stride,
                                    nbytes, tw);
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
        if (log_size <= 0 || log_size > 8) return;
        const uint32_t size = 1u << log_size;
        if (input_limit == 0u || input_limit > size) input_limit = size;

        if (input_limit >= size) {
            int stage = 0;
            while (stage + 1 < log_size) {
                const uint32_t quarter = 1u << stage;
                const uint32_t step = quarter << 2;
                for (uint32_t blk = 0; blk < size; blk += step) {
                    const uint8_t tw02 = ctx.tw[stage + 1][(shift + blk) >> (stage + 2)];
                    const uint8_t tw01 = ctx.tw[stage][(shift + blk) >> (stage + 1)];
                    const uint8_t tw23 = ctx.tw[stage][(shift + blk + 2u * quarter) >> (stage + 1)];
                    Ops::gf8_r4_inv_batch(
                        slab + static_cast<size_t>(blk) * stride,
                        quarter, stride, nbytes, tw02, tw01, tw23);
                }
                stage += 2;
            }
            if (stage < log_size) {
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
            out_log_u16[erased_pts[i]] += 1u;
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

    // ========================================================================
    // Part 3: Complete PhiLCH32 (Regime 2B GF(2^32)) R2B32KernelTable
    // ========================================================================

    static void r2b32_copy_mem(uint8_t* __restrict dst,
                               const uint8_t* __restrict src,
                               size_t bytes) noexcept {
        if (dst != src && bytes > 0u) std::memcpy(dst, src, bytes);
    }

    static void r2b32_sub_r8_fwd(uint8_t* base, size_t row_step,
                                 const uint8_t* tw7, size_t bytes) noexcept {
        uint8_t* p[8];
        for (int i = 0; i < 8; ++i) p[i] = base + static_cast<size_t>(i) * row_step;
        constexpr size_t kStrip = 512u;
        for (size_t off = 0u; off < bytes; off += kStrip) {
            const size_t chunk = pk_min_sz(kStrip, bytes - off);
            Ops::gf8_r4_fwd(p[0] + off, p[2] + off, p[4] + off, p[6] + off,
                            chunk, tw7[0], tw7[1], tw7[2]);
            Ops::gf8_r4_fwd(p[1] + off, p[3] + off, p[5] + off, p[7] + off,
                            chunk, tw7[0], tw7[1], tw7[2]);
            Ops::gf8_r2_fwd(p[0] + off, p[1] + off, chunk, tw7[3]);
            Ops::gf8_r2_fwd(p[2] + off, p[3] + off, chunk, tw7[4]);
            Ops::gf8_r2_fwd(p[4] + off, p[5] + off, chunk, tw7[5]);
            Ops::gf8_r2_fwd(p[6] + off, p[7] + off, chunk, tw7[6]);
        }
    }

    static void r2b32_sub_r8_inv(uint8_t* base, size_t row_step,
                                 const uint8_t* tw7, size_t bytes) noexcept {
        uint8_t* p[8];
        for (int i = 0; i < 8; ++i) p[i] = base + static_cast<size_t>(i) * row_step;
        constexpr size_t kStrip = 512u;
        for (size_t off = 0u; off < bytes; off += kStrip) {
            const size_t chunk = pk_min_sz(kStrip, bytes - off);
            Ops::gf8_r2_inv(p[0] + off, p[1] + off, chunk, tw7[3]);
            Ops::gf8_r2_inv(p[2] + off, p[3] + off, chunk, tw7[4]);
            Ops::gf8_r2_inv(p[4] + off, p[5] + off, chunk, tw7[5]);
            Ops::gf8_r2_inv(p[6] + off, p[7] + off, chunk, tw7[6]);
            Ops::gf8_r4_inv(p[0] + off, p[2] + off, p[4] + off, p[6] + off,
                            chunk, tw7[0], tw7[1], tw7[2]);
            Ops::gf8_r4_inv(p[1] + off, p[3] + off, p[5] + off, p[7] + off,
                            chunk, tw7[0], tw7[1], tw7[2]);
        }
    }

    static void r2b32_sub_r8_fwd_oop(uint8_t* dst_base, const uint8_t* src_base,
                                     size_t row_step, const uint8_t* tw7, size_t bytes) noexcept {
        for (size_t i = 0; i < 8u; ++i) {
            std::memcpy(dst_base + i * row_step, src_base + i * row_step, bytes);
        }
        r2b32_sub_r8_fwd(dst_base, row_step, tw7, bytes);
    }

    CHEETAH_NOINLINE static void r2b32_sub_r8_inv_xor_acc_128(
        uint8_t* acc_base, const uint8_t* tmp_base,
        size_t row_step, size_t pos, const uint8_t* tw7) noexcept {
        alignas(64) uint8_t buf[8 * 128];
        for (size_t i = 0; i < 8u; ++i) {
            std::memcpy(buf + i * 128u, tmp_base + i * row_step + pos, 128u);
        }
        r2b32_sub_r8_inv(buf, 128u, tw7, 128u);
        for (size_t i = 0; i < 8u; ++i) {
            Ops::xor_buf(acc_base + i * row_step + pos, buf + i * 128u, 128u);
        }
    }

    static void r2b32_sub_r8_inv_xor_acc(uint8_t* acc_base, const uint8_t* tmp_base,
                                         size_t row_step, const uint8_t* tw7, size_t bytes) noexcept {
        for (size_t pos = 0; pos + 128u <= bytes; pos += 128u) {
            r2b32_sub_r8_inv_xor_acc_128(acc_base, tmp_base, row_step, pos, tw7);
        }
    }

    static void r2b32_sub_r4_fwd(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3,
                                 uint8_t m02, uint8_t m01, uint8_t m23, size_t bytes) noexcept {
        Ops::gf8_r4_fwd(p0, p1, p2, p3, bytes, m02, m01, m23);
    }

    static void r2b32_sub_r4_inv(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3,
                                 uint8_t m02, uint8_t m01, uint8_t m23, size_t bytes) noexcept {
        Ops::gf8_r4_inv(p0, p1, p2, p3, bytes, m02, m01, m23);
    }

    CHEETAH_NOINLINE static void r2b32_sub_r4_inv_xor_acc_128(
        uint8_t* acc_base, const uint8_t* tmp_base, size_t row_step, size_t pos,
        uint8_t m02, uint8_t m01, uint8_t m23) noexcept {
        alignas(64) uint8_t buf[4 * 128];
        for (size_t i = 0; i < 4u; ++i) {
            std::memcpy(buf + i * 128u, tmp_base + i * row_step + pos, 128u);
        }
        r2b32_sub_r4_inv(buf, buf + 128u, buf + 256u, buf + 384u, m02, m01, m23, 128u);
        for (size_t i = 0; i < 4u; ++i) {
            Ops::xor_buf(acc_base + i * row_step + pos, buf + i * 128u, 128u);
        }
    }

    static void r2b32_sub_r4_inv_xor_acc(uint8_t* acc_base, const uint8_t* tmp_base,
                                         size_t row_step, uint8_t m02, uint8_t m01,
                                         uint8_t m23, size_t bytes) noexcept {
        for (size_t pos = 0; pos + 128u <= bytes; pos += 128u) {
            r2b32_sub_r4_inv_xor_acc_128(acc_base, tmp_base, row_step, pos, m02, m01, m23);
        }
    }

    static void r2b32_tower16_r4_fwd(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3,
                                     const TowerTwiddle& tw02, const TowerTwiddle& tw01,
                                     const TowerTwiddle& tw23, size_t bytes) noexcept {
        tower_r4_fwd_planar(p0, p1, p2, p3, tw02, tw01, tw23, bytes);
    }

    static void r2b32_tower16_r4_inv(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3,
                                     const TowerTwiddle& tw02, const TowerTwiddle& tw01,
                                     const TowerTwiddle& tw23, size_t bytes) noexcept {
        tower_r4_inv_planar(p0, p1, p2, p3, tw02, tw01, tw23, bytes);
    }

    CHEETAH_NOINLINE static void r2b32_tower16_r4_inv_xor_acc_128(
        uint8_t* acc_base, const uint8_t* tmp_base, size_t row_step, size_t pos,
        const TowerTwiddle& tw02, const TowerTwiddle& tw01, const TowerTwiddle& tw23) noexcept {
        alignas(64) uint8_t buf[4 * 128];
        for (size_t i = 0; i < 4u; ++i) {
            std::memcpy(buf + i * 128u, tmp_base + i * row_step + pos, 128u);
        }
        r2b32_tower16_r4_inv(buf, buf + 128u, buf + 256u, buf + 384u, tw02, tw01, tw23, 128u);
        for (size_t i = 0; i < 4u; ++i) {
            Ops::xor_buf(acc_base + i * row_step + pos, buf + i * 128u, 128u);
        }
    }

    static void r2b32_tower16_r4_inv_xor_acc(uint8_t* acc_base, const uint8_t* tmp_base,
                                             size_t row_step, const TowerTwiddle& tw02,
                                             const TowerTwiddle& tw01, const TowerTwiddle& tw23,
                                             size_t bytes) noexcept {
        for (size_t pos = 0; pos + 128u <= bytes; pos += 128u) {
            r2b32_tower16_r4_inv_xor_acc_128(acc_base, tmp_base, row_step, pos, tw02, tw01, tw23);
        }
    }

    static void r2b32_tower16_r4_f4_fwd(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3,
                                        const R2B32DecoupledF4& prep, size_t bytes) noexcept {
        if (prep.is_zero) {
            r2b32_sub_r4_fwd(p0, p1, p2, p3, 0u, 0u, prep.omega, bytes);
            return;
        }
        if (prep.is_subfield) {
            const uint8_t m01 = static_cast<uint8_t>(prep.mu0);
            const uint8_t m23 = static_cast<uint8_t>(m01 ^ prep.omega);
            const uint8_t m02 = static_cast<uint8_t>(pk_gf256_sq(m01) ^ m01);
            r2b32_sub_r4_fwd(p0, p1, p2, p3, m02, m01, m23, bytes);
            return;
        }
        const TowerTwiddle tw01 = prep.tw3[0];
        const TowerTwiddle tw02 = prep.tw3[1];
        const TowerTwiddle tw23{
            static_cast<uint8_t>(tw01.k0 ^ prep.omega),
            tw01.k1,
            static_cast<uint8_t>(tw01.k2 ^ prep.omega),
            TwiddleKind::General
        };
        r2b32_tower16_r4_fwd(p0, p1, p2, p3, tw02, tw01, tw23, bytes);
    }

    static void r2b32_tower16_r4_f4_inv(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3,
                                        const R2B32DecoupledF4& prep, size_t bytes) noexcept {
        if (prep.is_zero) {
            r2b32_sub_r4_inv(p0, p1, p2, p3, 0u, 0u, prep.omega, bytes);
            return;
        }
        if (prep.is_subfield) {
            const uint8_t m01 = static_cast<uint8_t>(prep.mu0);
            const uint8_t m23 = static_cast<uint8_t>(m01 ^ prep.omega);
            const uint8_t m02 = static_cast<uint8_t>(pk_gf256_sq(m01) ^ m01);
            r2b32_sub_r4_inv(p0, p1, p2, p3, m02, m01, m23, bytes);
            return;
        }
        const TowerTwiddle tw01 = prep.tw3[0];
        const TowerTwiddle tw02 = prep.tw3[1];
        const TowerTwiddle tw23{
            static_cast<uint8_t>(tw01.k0 ^ prep.omega),
            tw01.k1,
            static_cast<uint8_t>(tw01.k2 ^ prep.omega),
            TwiddleKind::General
        };
        r2b32_tower16_r4_inv(p0, p1, p2, p3, tw02, tw01, tw23, bytes);
    }

    static void r2b32_tower16_r2_fwd_lo_only(uint8_t* x, const uint8_t* y,
                                             const TowerTwiddle& tw, size_t bytes) noexcept {
        tower_scale_xor_planar(x, y, tw, bytes);
    }

    static void r2b32_tower16_r2_inv_zero_hi(uint8_t* x, uint8_t* y,
                                             const TowerTwiddle& tw, uint8_t /*alpha*/,
                                             size_t bytes) noexcept {
        tower_r2_inv_zero_hi_planar(x, y, tw, bytes);
    }

    static void r2b32_tower16_r2_fwd_oop(uint8_t* dx, uint8_t* dy,
                                         const uint8_t* sx, const uint8_t* sy,
                                         const TowerTwiddle& tw, size_t bytes) noexcept {
        std::memcpy(dx, sx, bytes);
        std::memcpy(dy, sy, bytes);
        tower_r2_fwd_planar(dx, dy, tw, bytes);
    }

    CHEETAH_NOINLINE static void r2b32_tower16_r2_inv_xor_acc_128(
        uint8_t* ax, uint8_t* ay, const uint8_t* tx, const uint8_t* ty,
        const TowerTwiddle& tw) noexcept {
        alignas(64) uint8_t bx[128];
        alignas(64) uint8_t by[128];
        std::memcpy(bx, tx, 128u);
        std::memcpy(by, ty, 128u);
        tower_r2_inv_planar(bx, by, tw, 128u);
        Ops::xor_buf(ax, bx, 128u);
        Ops::xor_buf(ay, by, 128u);
    }

    static void r2b32_tower16_r2_inv_xor_acc(uint8_t* ax, uint8_t* ay,
                                             const uint8_t* tx, const uint8_t* ty,
                                             const TowerTwiddle& tw, size_t bytes) noexcept {
        for (size_t pos = 0; pos + 128u <= bytes; pos += 128u) {
            r2b32_tower16_r2_inv_xor_acc_128(ax + pos, ay + pos, tx + pos, ty + pos, tw);
        }
    }

    // Core 128B packet multiply C = A * W over GF(2^32) using Ops' SIMD GF(2^16) engine.
    // Marked NOINLINE (zero internal loops) so AVX2 outer loops emit zero stack YMM spills!
    CHEETAH_NOINLINE static void r2b32_mul_packet_scale(uint8_t* dst128,
                                                        const uint8_t* in128,
                                                        const Tower32Twiddle& tw) noexcept {
        const uint8_t* a0 = in128;
        const uint8_t* a1 = in128 + 64u;
        alignas(64) uint8_t out[128];
        uint8_t* c0 = out;
        uint8_t* c1 = out + 64u;
        if (tw.kind == Twiddle32Kind::ImaginaryV) {
            alignas(64) uint8_t s[64];
            std::memcpy(s, a0, 64u);
            Ops::xor_buf(s, a1, 64u);
            tower_scale_planar(c0, a1, tw.m1, 64u);
            tower_scale_planar(c1, s, tw.m2, 64u);
            std::memcpy(dst128, out, 128u);
            return;
        }
        if (tw.kind == Twiddle32Kind::DiagonalV) {
            alignas(64) uint8_t p0[64];
            tower_scale_planar(p0, a0, tw.m0, 64u);
            std::memcpy(c1, p0, 64u);
            std::memcpy(c0, p0, 64u);
            tower_scale_xor_planar(c0, a1, tw.m1, 64u);
            std::memcpy(dst128, out, 128u);
            return;
        }
        alignas(64) uint8_t p0[64];
        alignas(64) uint8_t s[64];
        std::memcpy(s, a0, 64u);
        Ops::xor_buf(s, a1, 64u);
        tower_scale_planar(p0, a0, tw.m0, 64u);
        std::memcpy(c0, p0, 64u);
        tower_scale_xor_planar(c0, a1, tw.m1, 64u);
        std::memcpy(c1, p0, 64u);
        tower_scale_xor_planar(c1, s, tw.m2, 64u);
        std::memcpy(dst128, out, 128u);
    }

    CHEETAH_NOINLINE static void r2b32_mul_packet_scale_xor(uint8_t* __restrict dst128,
                                                            const uint8_t* __restrict in128,
                                                            const Tower32Twiddle& tw) noexcept {
        alignas(64) uint8_t out[128];
        r2b32_mul_packet_scale(out, in128, tw);
        Ops::xor_buf(dst128, out, 128u);
    }

    CHEETAH_NOINLINE static void r2b32_tower32_scale(uint8_t* dst, const uint8_t* src,
                                                     const Tower32Twiddle& tw, size_t bytes) noexcept {
        if (tw.kind == Twiddle32Kind::Zero) {
            std::memset(dst, 0, bytes);
            return;
        }
        if (tw.kind == Twiddle32Kind::One) {
            if (dst != src) std::memcpy(dst, src, bytes);
            return;
        }
        if (tw.kind == Twiddle32Kind::GF256 || tw.kind == Twiddle32Kind::GF65536) {
            tower_scale_planar(dst, src, tw.m0, bytes);
            return;
        }
        for (size_t pos = 0; pos + 128u <= bytes; pos += 128u) {
            r2b32_mul_packet_scale(dst + pos, src + pos, tw);
        }
    }

    CHEETAH_NOINLINE static void r2b32_tower32_scale_xor(uint8_t* __restrict dst,
                                                         const uint8_t* __restrict src,
                                                         const Tower32Twiddle& tw, size_t bytes) noexcept {
        if (tw.kind == Twiddle32Kind::Zero) return;
        if (tw.kind == Twiddle32Kind::One) {
            Ops::xor_buf(dst, src, bytes);
            return;
        }
        if (tw.kind == Twiddle32Kind::GF256 || tw.kind == Twiddle32Kind::GF65536) {
            tower_scale_xor_planar(dst, src, tw.m0, bytes);
            return;
        }
        for (size_t pos = 0; pos + 128u <= bytes; pos += 128u) {
            r2b32_mul_packet_scale_xor(dst + pos, src + pos, tw);
        }
    }

    static void r2b32_tower32_xor_scale_inplace(uint8_t* __restrict dst,
                                                const uint8_t* __restrict xor_src,
                                                const Tower32Twiddle& tw, size_t bytes) noexcept {
        if (tw.kind == Twiddle32Kind::Zero) {
            std::memset(dst, 0, bytes);
            return;
        }
        Ops::xor_buf(dst, xor_src, bytes);
        if (tw.kind == Twiddle32Kind::One) return;
        r2b32_tower32_scale(dst, dst, tw, bytes);
    }

    static void r2b32_tower32_r2_fwd(uint8_t* __restrict x, uint8_t* __restrict y,
                                     const Tower32Twiddle& tw, size_t bytes) noexcept {
        if (tw.kind == Twiddle32Kind::Zero || tw.kind == Twiddle32Kind::One ||
            tw.kind == Twiddle32Kind::GF256 || tw.kind == Twiddle32Kind::GF65536) {
            tower_r2_fwd_planar(x, y, tw.m0, bytes);
            return;
        }
        r2b32_tower32_scale_xor(x, y, tw, bytes);
        Ops::xor_buf(y, x, bytes);
    }

    static void r2b32_tower32_r2_inv(uint8_t* __restrict x, uint8_t* __restrict y,
                                     const Tower32Twiddle& tw, size_t bytes) noexcept {
        if (tw.kind == Twiddle32Kind::Zero || tw.kind == Twiddle32Kind::One ||
            tw.kind == Twiddle32Kind::GF256 || tw.kind == Twiddle32Kind::GF65536) {
            tower_r2_inv_planar(x, y, tw.m0, bytes);
            return;
        }
        Ops::xor_buf(y, x, bytes);
        r2b32_tower32_scale_xor(x, y, tw, bytes);
    }

    static void r2b32_tower32_r2_fwd_lo_only(uint8_t* __restrict x, const uint8_t* __restrict y,
                                             const Tower32Twiddle& tw, size_t bytes) noexcept {
        r2b32_tower32_scale_xor(x, y, tw, bytes);
    }

    static void r2b32_tower32_r2_inv_zero_hi(uint8_t* __restrict x, uint8_t* __restrict y,
                                             const Tower32Twiddle& tw_1xor, size_t bytes) noexcept {
        std::memcpy(y, x, bytes);
        r2b32_tower32_scale(x, x, tw_1xor, bytes);
    }

    static void r2b32_tower32_r2_fwd_oop(uint8_t* __restrict dx, uint8_t* __restrict dy,
                                         const uint8_t* __restrict sx, const uint8_t* __restrict sy,
                                         const Tower32Twiddle& tw, size_t bytes) noexcept {
        std::memcpy(dx, sx, bytes);
        std::memcpy(dy, sy, bytes);
        r2b32_tower32_r2_fwd(dx, dy, tw, bytes);
    }

    CHEETAH_NOINLINE static void r2b32_tower32_r2_inv_xor_acc_128(
        uint8_t* __restrict ax, uint8_t* __restrict ay,
        const uint8_t* __restrict tx, const uint8_t* __restrict ty,
        const Tower32Twiddle& tw) noexcept {
        alignas(64) uint8_t bx[128];
        alignas(64) uint8_t by[128];
        std::memcpy(bx, tx, 128u);
        std::memcpy(by, ty, 128u);
        r2b32_tower32_r2_inv(bx, by, tw, 128u);
        Ops::xor_buf(ax, bx, 128u);
        Ops::xor_buf(ay, by, 128u);
    }

    static void r2b32_tower32_r2_inv_xor_acc(uint8_t* __restrict ax, uint8_t* __restrict ay,
                                             const uint8_t* __restrict tx,
                                             const uint8_t* __restrict ty,
                                             const Tower32Twiddle& tw, size_t bytes) noexcept {
        for (size_t pos = 0; pos + 128u <= bytes; pos += 128u) {
            r2b32_tower32_r2_inv_xor_acc_128(ax + pos, ay + pos, tx + pos, ty + pos, tw);
        }
    }

    CHEETAH_NOINLINE static void r2b32_pad64(uint8_t* dst128, const uint8_t* src64) noexcept {
        std::memset(dst128, 0, 128u);
        std::memcpy(dst128 + 0u, src64 + 0u, 16u);
        std::memcpy(dst128 + 32u, src64 + 16u, 16u);
        std::memcpy(dst128 + 64u, src64 + 32u, 16u);
        std::memcpy(dst128 + 96u, src64 + 48u, 16u);
    }

    CHEETAH_NOINLINE static void r2b32_unpad64(uint8_t* dst64, const uint8_t* src128) noexcept {
        std::memcpy(dst64 + 0u, src128 + 0u, 16u);
        std::memcpy(dst64 + 16u, src128 + 32u, 16u);
        std::memcpy(dst64 + 32u, src128 + 64u, 16u);
        std::memcpy(dst64 + 48u, src128 + 96u, 16u);
    }

    static void r2b32_bary_accum_k(uint32_t k_out,
                                   uint8_t* const* __restrict dsts,
                                   const uint8_t* const* __restrict srcs,
                                   const Tower32Twiddle* const* __restrict tws,
                                   uint32_t count, size_t off, size_t len,
                                   bool first_batch) noexcept {
        if constexpr (Ops::kHasSimdBary32) {
            Ops::bary_accum_gf32(k_out, dsts, srcs, tws, count, off, len, first_batch);
            return;
        }
        if (count == 0u) {
            if (first_batch && len > 0u) {
                for (uint32_t d = 0u; d < k_out; ++d) {
                    std::memset(dsts[d] + off, 0, len);
                }
            }
            return;
        }
        const size_t full128 = len & ~size_t(127u);
        if (full128 > 0u) {
            for (uint32_t j = 0u; j < count; ++j) {
                const uint8_t* sp = srcs[j] + off;
                if (first_batch && j == 0u) {
                    for (uint32_t d = 0u; d < k_out; ++d) {
                        r2b32_tower32_scale(dsts[d] + off, sp, tws[d][j], full128);
                    }
                } else {
                    for (uint32_t d = 0u; d < k_out; ++d) {
                        r2b32_tower32_scale_xor(dsts[d] + off, sp, tws[d][j], full128);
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
                for (uint32_t d = 0u; d < k_out; ++d) r2b32_pad64(acc128[d], dsts[d] + tail_off);
            }
            for (uint32_t j = 0u; j < count; ++j) {
                r2b32_pad64(s128, srcs[j] + tail_off);
                for (uint32_t d = 0u; d < k_out; ++d) {
                    r2b32_tower32_scale_xor(acc128[d], s128, tws[d][j], 128u);
                }
            }
            for (uint32_t d = 0u; d < k_out; ++d) {
                r2b32_unpad64(dsts[d] + tail_off, acc128[d]);
            }
        }
    }

    static void r2b32_bary_accum_1(uint8_t* __restrict dst0,
                                   const uint8_t* const* __restrict srcs,
                                   const Tower32Twiddle* __restrict tw0,
                                   uint32_t count, size_t off, size_t len,
                                   bool first_batch, bool /*nt_store*/) noexcept {
        uint8_t* ds[1] = {dst0};
        const Tower32Twiddle* ts[1] = {tw0};
        r2b32_bary_accum_k(1u, ds, srcs, ts, count, off, len, first_batch);
    }

    static void r2b32_bary_accum_2(uint8_t* __restrict dst0, uint8_t* __restrict dst1,
                                   const uint8_t* const* __restrict srcs,
                                   const Tower32Twiddle* __restrict tw0,
                                   const Tower32Twiddle* __restrict tw1,
                                   uint32_t count, size_t off, size_t len,
                                   bool first_batch, bool /*nt_store*/) noexcept {
        uint8_t* ds[2] = {dst0, dst1};
        const Tower32Twiddle* ts[2] = {tw0, tw1};
        r2b32_bary_accum_k(2u, ds, srcs, ts, count, off, len, first_batch);
    }

    static void r2b32_bary_accum_3(uint8_t* const* __restrict dsts,
                                   const uint8_t* const* __restrict srcs,
                                   const Tower32Twiddle* __restrict tw0,
                                   const Tower32Twiddle* __restrict tw1,
                                   const Tower32Twiddle* __restrict tw2,
                                   uint32_t count, size_t off, size_t len,
                                   bool first_batch, bool /*nt_store*/) noexcept {
        const Tower32Twiddle* ts[3] = {tw0, tw1, tw2};
        r2b32_bary_accum_k(3u, dsts, srcs, ts, count, off, len, first_batch);
    }

    static void r2b32_bary_accum_4(uint8_t* const* __restrict dsts,
                                   const uint8_t* const* __restrict srcs,
                                   const Tower32Twiddle* __restrict tw0,
                                   const Tower32Twiddle* __restrict tw1,
                                   const Tower32Twiddle* __restrict tw2,
                                   const Tower32Twiddle* __restrict tw3,
                                   uint32_t count, size_t off, size_t len,
                                   bool first_batch, bool /*nt_store*/) noexcept {
        const Tower32Twiddle* ts[4] = {tw0, tw1, tw2, tw3};
        r2b32_bary_accum_k(4u, dsts, srcs, ts, count, off, len, first_batch);
    }

    static void r2b32_formal_deriv_cantor_range(uint8_t* slab, uint32_t n, size_t stride,
                                                size_t col_begin, size_t col_end) noexcept {
        if (n <= 1u || col_begin >= col_end) return;
        const size_t len = col_end - col_begin;
        for (uint32_t r = 0u; r < n; ++r) {
            uint8_t* dst = slab + static_cast<size_t>(r) * stride + col_begin;
            std::memset(dst, 0, len);
            for (uint32_t bit = 1u; bit < n; bit <<= 1u) {
                if ((r & bit) == 0u) {
                    const uint8_t* src = slab + static_cast<size_t>(r | bit) * stride + col_begin;
                    Ops::xor_buf(dst, src, len);
                }
            }
        }
    }

    static void r2b32_formal_deriv_cantor_row(uint8_t* slab, uint32_t r,
                                              uint32_t n, size_t stride) noexcept {
        uint8_t* dst = slab + static_cast<size_t>(r) * stride;
        std::memset(dst, 0, stride);
        for (uint32_t bit = 1u; bit < n; bit <<= 1u) {
            if ((r & bit) == 0u) {
                const uint8_t* src = slab + static_cast<size_t>(r | bit) * stride;
                Ops::xor_buf(dst, src, stride);
            }
        }
    }

    static constexpr R2B32KernelTable kR2B32 = {
        Ops::kName,
        &r2b32_copy_mem,
        &r2b32_copy_mem,
        &Ops::xor_buf,
        &Ops::sfence,
        &r2b32_sub_r8_fwd,
        &r2b32_sub_r8_inv,
        &r2b32_sub_r8_fwd_oop,
        &r2b32_sub_r8_inv_xor_acc,
        &r2b32_sub_r4_fwd,
        &r2b32_sub_r4_inv,
        &r2b32_sub_r4_inv_xor_acc,
        &r2b32_tower16_r4_fwd,
        &r2b32_tower16_r4_inv,
        &r2b32_tower16_r4_inv_xor_acc,
        &r2b32_tower16_r4_f4_fwd,
        &r2b32_tower16_r4_f4_inv,
        &tower_r2_fwd_planar,
        &tower_r2_inv_planar,
        &r2b32_tower16_r2_fwd_lo_only,
        &r2b32_tower16_r2_inv_zero_hi,
        &r2b32_tower16_r2_fwd_oop,
        &r2b32_tower16_r2_inv_xor_acc,
        &r2b32_tower32_scale,
        &r2b32_tower32_scale_xor,
        &r2b32_tower32_xor_scale_inplace,
        &r2b32_tower32_r2_fwd,
        &r2b32_tower32_r2_inv,
        &r2b32_tower32_r2_fwd_lo_only,
        &r2b32_tower32_r2_inv_zero_hi,
        &r2b32_tower32_r2_fwd_oop,
        &r2b32_tower32_r2_inv_xor_acc,
        &r2b32_bary_accum_1,
        &r2b32_bary_accum_2,
        &r2b32_bary_accum_3,
        &r2b32_bary_accum_4,
        &r2b32_formal_deriv_cantor_range,
        &r2b32_formal_deriv_cantor_row,
    };

    static constexpr PortableKernelTable kTable = {
        Ops::kName,
        &Ops::xor_buf,
        &Ops::scale_buf,
        &Ops::scale_xor_buf,
        &Ops::affine_inplace,
        &Ops::gf8_matmul_4out,
        &Ops::gf8_r2_fwd,
        &Ops::gf8_r2_inv,
        &gf8_r2_inv_zero_hi,
        &Ops::gf8_r4_fwd,
        &Ops::gf8_r4_inv,
        &Ops::gf8_r4_fwd_batch,
        &Ops::gf8_r4_inv_batch,
        &deinterleave_64B,
        &interleave_64B,
        &tower_scale_planar,
        &tower_scale_xor_planar,
        &tower_r2_fwd_planar,
        &tower_r2_inv_planar,
        &tower_r2_inv_zero_hi_planar,
        &tower_r4_fwd_planar,
        &tower_r4_inv_planar,
        &tower_r4_fwd_planar_batch,
        &tower_r4_inv_planar_batch,
        &kR2A,
        &kR2B32,
    };

    static const PortableKernelTable& portable_table() noexcept {
        return kTable;
    }

    // ========================================================================
    // Part 4: Shard-EC Kernel Table (Exact 5-ISA Bit-For-Bit Parity)
    // ========================================================================

    static uint32_t pk_tower32_mul(uint32_t a, uint32_t b, uint8_t alpha, uint16_t beta) noexcept {
        const uint16_t a0 = static_cast<uint16_t>(a & 0xFFFFu);
        const uint16_t a1 = static_cast<uint16_t>(a >> 16u);
        const uint16_t b0 = static_cast<uint16_t>(b & 0xFFFFu);
        const uint16_t b1 = static_cast<uint16_t>(b >> 16u);
        const uint16_t p0 = pk_tower_mul(a0, b0, alpha);
        const uint16_t p1 = pk_tower_mul(beta, pk_tower_mul(a1, b1, alpha), alpha);
        const uint16_t p2 = pk_tower_mul(static_cast<uint16_t>(a0 ^ a1),
                                         static_cast<uint16_t>(b0 ^ b1), alpha);
        return static_cast<uint32_t>(static_cast<uint16_t>(p0 ^ p1)) |
               (static_cast<uint32_t>(static_cast<uint16_t>(p0 ^ p2)) << 16u);
    }

    static Tower32Twiddle pk_make_twiddle32(uint32_t w, uint8_t alpha, uint16_t beta) noexcept {
        Tower32Twiddle tw{};
        const uint16_t w0 = static_cast<uint16_t>(w & 0xFFFFu);
        const uint16_t w1 = static_cast<uint16_t>(w >> 16u);
        tw.m0 = pk_make_twiddle(w0, alpha);
        tw.m1 = pk_make_twiddle(pk_tower_mul(beta, w1, alpha), alpha);
        tw.m2 = pk_make_twiddle(static_cast<uint16_t>(w0 ^ w1), alpha);
        if (w1 == 0u) {
            if (w0 == 0u) tw.kind = Twiddle32Kind::Zero;
            else if (w0 == 1u) tw.kind = Twiddle32Kind::One;
            else if ((w0 >> 8u) == 0u) tw.kind = Twiddle32Kind::GF256;
            else tw.kind = Twiddle32Kind::GF65536;
        } else if (w0 == 0u) {
            tw.kind = Twiddle32Kind::ImaginaryV;
        } else if (w0 == w1) {
            tw.kind = Twiddle32Kind::DiagonalV;
        } else {
            tw.kind = Twiddle32Kind::General32;
        }
        return tw;
    }

    static size_t sec_first_nonzero_lane_gf8(const uint8_t* buf, size_t len) noexcept {
        size_t i = 0u;
        for (; i + 8u <= len; i += 8u) {
            uint64_t w;
            std::memcpy(&w, buf + i, 8u);
            if (w != 0u) {
                for (size_t k = 0u; k < 8u; ++k) {
                    if (buf[i + k] != 0u) return i + k;
                }
            }
        }
        for (; i < len; ++i) {
            if (buf[i] != 0u) return i;
        }
        return ~size_t{0u};
    }

    static size_t sec_first_diff_lane_gf8(
        const uint8_t* a, const uint8_t* b, size_t len) noexcept {
        size_t i = 0u;
        for (; i + 8u <= len; i += 8u) {
            uint64_t va, vb;
            std::memcpy(&va, a + i, 8u);
            std::memcpy(&vb, b + i, 8u);
            if (va != vb) {
                for (size_t k = 0u; k < 8u; ++k) {
                    if (a[i + k] != b[i + k]) return i + k;
                }
            }
        }
        for (; i < len; ++i) {
            if (a[i] != b[i]) return i;
        }
        return ~size_t{0u};
    }

    static size_t sec_first_nonzero_lane_gf16(
        const uint8_t* buf, size_t len, bool planar_altmap) noexcept {
        if (planar_altmap) {
            for (size_t i = 0u; i + 64u <= len; i += 64u) {
                for (size_t j = 0u; j < 32u; j += 8u) {
                    uint64_t w0, w1;
                    std::memcpy(&w0, buf + i + j, 8u);
                    std::memcpy(&w1, buf + i + 32u + j, 8u);
                    if ((w0 | w1) != 0u) {
                        for (size_t k = 0u; k < 8u; ++k) {
                            if ((buf[i + j + k] | buf[i + 32u + j + k]) != 0u) {
                                return (i >> 1u) + j + k;
                            }
                        }
                    }
                }
            }
            return ~size_t{0u};
        }
        const size_t pos = sec_first_nonzero_lane_gf8(buf, len);
        return (pos == ~size_t{0u}) ? pos : (pos >> 1u);
    }

    static size_t sec_first_diff_lane_gf16(
        const uint8_t* a, const uint8_t* b, size_t len, bool planar_altmap) noexcept {
        if (planar_altmap) {
            for (size_t i = 0u; i + 64u <= len; i += 64u) {
                for (size_t j = 0u; j < 32u; j += 8u) {
                    uint64_t a0, b0, a1, b1;
                    std::memcpy(&a0, a + i + j, 8u);
                    std::memcpy(&b0, b + i + j, 8u);
                    std::memcpy(&a1, a + i + 32u + j, 8u);
                    std::memcpy(&b1, b + i + 32u + j, 8u);
                    if (((a0 ^ b0) | (a1 ^ b1)) != 0u) {
                        for (size_t k = 0u; k < 8u; ++k) {
                            if (((a[i + j + k] ^ b[i + j + k]) |
                                 (a[i + 32u + j + k] ^ b[i + 32u + j + k])) != 0u) {
                                return (i >> 1u) + j + k;
                            }
                        }
                    }
                }
            }
            return ~size_t{0u};
        }
        const size_t pos = sec_first_diff_lane_gf8(a, b, len);
        return (pos == ~size_t{0u}) ? pos : (pos >> 1u);
    }

    static size_t sec_first_nonzero_lane_gf32(const uint8_t* buf, size_t len) noexcept {
        size_t i = 0u;
        for (; i + 128u <= len; i += 128u) {
            for (size_t j = 0u; j < 32u; j += 8u) {
                uint64_t w0, w1, w2, w3;
                std::memcpy(&w0, buf + i + j, 8u);
                std::memcpy(&w1, buf + i + 32u + j, 8u);
                std::memcpy(&w2, buf + i + 64u + j, 8u);
                std::memcpy(&w3, buf + i + 96u + j, 8u);
                if ((w0 | w1 | w2 | w3) != 0u) {
                    for (size_t k = 0u; k < 8u; ++k) {
                        if ((buf[i + j + k] | buf[i + 32u + j + k] |
                             buf[i + 64u + j + k] | buf[i + 96u + j + k]) != 0u) {
                            return (i >> 2u) + j + k;
                        }
                    }
                }
            }
        }
        if (i + 64u <= len) {
            for (size_t k = 0u; k < 16u; ++k) {
                if ((buf[i + k] | buf[i + 16u + k] |
                     buf[i + 32u + k] | buf[i + 48u + k]) != 0u) {
                    return (i >> 2u) + k;
                }
            }
        }
        return ~size_t{0u};
    }

    static size_t sec_first_diff_lane_gf32(
        const uint8_t* a, const uint8_t* b, size_t len) noexcept {
        size_t i = 0u;
        for (; i + 128u <= len; i += 128u) {
            for (size_t j = 0u; j < 32u; j += 8u) {
                uint64_t a0, b0, a1, b1, a2, b2, a3, b3;
                std::memcpy(&a0, a + i + j, 8u);
                std::memcpy(&b0, b + i + j, 8u);
                std::memcpy(&a1, a + i + 32u + j, 8u);
                std::memcpy(&b1, b + i + 32u + j, 8u);
                std::memcpy(&a2, a + i + 64u + j, 8u);
                std::memcpy(&b2, b + i + 64u + j, 8u);
                std::memcpy(&a3, a + i + 96u + j, 8u);
                std::memcpy(&b3, b + i + 96u + j, 8u);
                if (((a0 ^ b0) | (a1 ^ b1) | (a2 ^ b2) | (a3 ^ b3)) != 0u) {
                    for (size_t k = 0u; k < 8u; ++k) {
                        if (((a[i + j + k] ^ b[i + j + k]) |
                             (a[i + 32u + j + k] ^ b[i + 32u + j + k]) |
                             (a[i + 64u + j + k] ^ b[i + 64u + j + k]) |
                             (a[i + 96u + j + k] ^ b[i + 96u + j + k])) != 0u) {
                            return (i >> 2u) + j + k;
                        }
                    }
                }
            }
        }
        if (i + 64u <= len) {
            for (size_t k = 0u; k < 16u; ++k) {
                if (((a[i + k] ^ b[i + k]) |
                     (a[i + 16u + k] ^ b[i + 16u + k]) |
                     (a[i + 32u + k] ^ b[i + 32u + k]) |
                     (a[i + 48u + k] ^ b[i + 48u + k])) != 0u) {
                    return (i >> 2u) + k;
                }
            }
        }
        return ~size_t{0u};
    }

    static void sec_project_dot_gf8(const uint8_t* __restrict syn_row,
                                    const uint8_t* const* __restrict weight_cols,
                                    uint32_t num_cols,
                                    size_t len,
                                    uint8_t* __restrict acc_out) noexcept {
        if constexpr (Ops::kHasSimdProjectDot) {
            Ops::project_dot_gf8(syn_row, weight_cols, num_cols, len, acc_out);
            return;
        }
        for (uint32_t c = 0u; c < num_cols; ++c) {
            const uint8_t* __restrict wc = weight_cols[c];
            uint8_t r = 0u;
            for (size_t i = 0u; i < len; ++i) {
                r ^= pk_gf256_mul(syn_row[i], wc[i]);
            }
            acc_out[c] ^= r;
        }
    }

    static void sec_project_dot_gf16(const uint8_t* __restrict syn_row,
                                     const uint8_t* const* __restrict weight_cols,
                                     uint32_t num_cols,
                                     size_t len,
                                     uint8_t alpha,
                                     bool planar_altmap,
                                     uint16_t* __restrict acc_out) noexcept {
        if constexpr (Ops::kHasSimdProjectDot) {
            Ops::project_dot_gf16(syn_row, weight_cols, num_cols, len, alpha, planar_altmap, acc_out);
            return;
        }
        for (uint32_t c = 0u; c < num_cols; ++c) {
            const uint8_t* __restrict wc = weight_cols[c];
            uint8_t p0 = 0u, p1 = 0u, p2 = 0u;
            if (planar_altmap) {
                for (size_t i = 0u; i + 64u <= len; i += 64u) {
                    for (size_t k = 0u; k < 32u; ++k) {
                        const uint8_t a0 = syn_row[i + k];
                        const uint8_t a1 = syn_row[i + 32u + k];
                        const uint8_t b0 = wc[i + k];
                        const uint8_t b1 = wc[i + 32u + k];
                        p0 ^= pk_gf256_mul(a0, b0);
                        p1 ^= pk_gf256_mul(a1, b1);
                        p2 ^= pk_gf256_mul(static_cast<uint8_t>(a0 ^ a1),
                                           static_cast<uint8_t>(b0 ^ b1));
                    }
                }
            } else {
                for (size_t i = 0u; i + 2u <= len; i += 2u) {
                    const uint8_t a0 = syn_row[i];
                    const uint8_t a1 = syn_row[i + 1u];
                    const uint8_t b0 = wc[i];
                    const uint8_t b1 = wc[i + 1u];
                    p0 ^= pk_gf256_mul(a0, b0);
                    p1 ^= pk_gf256_mul(a1, b1);
                    p2 ^= pk_gf256_mul(static_cast<uint8_t>(a0 ^ a1),
                                       static_cast<uint8_t>(b0 ^ b1));
                }
            }
            acc_out[c] ^= static_cast<uint16_t>(
                static_cast<uint8_t>(p0 ^ pk_gf256_mul(alpha, p1)) |
                (static_cast<uint16_t>(static_cast<uint8_t>(p0 ^ p2)) << 8u));
        }
    }

    static void sec_project_dot_gf32(const uint8_t* __restrict syn_row,
                                     const uint8_t* const* __restrict weight_cols,
                                     uint32_t num_cols,
                                     size_t len,
                                     uint8_t alpha,
                                     uint16_t beta,
                                     uint32_t* __restrict acc_out) noexcept {
        if constexpr (Ops::kHasSimdProjectDot) {
            Ops::project_dot_gf32(syn_row, weight_cols, num_cols, len, alpha, beta, acc_out);
            return;
        }
        const size_t full_len = len & ~size_t{127u};
        for (uint32_t c = 0u; c < num_cols; ++c) {
            const uint8_t* __restrict wc = weight_cols[c];
            uint32_t acc = 0u;
            for (size_t i = 0u; i < full_len; i += 128u) {
                for (size_t k = 0u; k < 32u; ++k) {
                    const uint32_t a = static_cast<uint32_t>(syn_row[i + k]) |
                                       (static_cast<uint32_t>(syn_row[i + 32u + k]) << 8u) |
                                       (static_cast<uint32_t>(syn_row[i + 64u + k]) << 16u) |
                                       (static_cast<uint32_t>(syn_row[i + 96u + k]) << 24u);
                    const uint32_t b = static_cast<uint32_t>(wc[i + k]) |
                                       (static_cast<uint32_t>(wc[i + 32u + k]) << 8u) |
                                       (static_cast<uint32_t>(wc[i + 64u + k]) << 16u) |
                                       (static_cast<uint32_t>(wc[i + 96u + k]) << 24u);
                    acc ^= pk_tower32_mul(a, b, alpha, beta);
                }
            }
            if (full_len + 64u <= len) {
                const uint8_t* sp = syn_row + full_len;
                const uint8_t* wp = wc + full_len;
                for (size_t k = 0u; k < 16u; ++k) {
                    const uint32_t a = static_cast<uint32_t>(sp[k]) |
                                       (static_cast<uint32_t>(sp[16u + k]) << 8u) |
                                       (static_cast<uint32_t>(sp[32u + k]) << 16u) |
                                       (static_cast<uint32_t>(sp[48u + k]) << 24u);
                    const uint32_t b = static_cast<uint32_t>(wp[k]) |
                                       (static_cast<uint32_t>(wp[16u + k]) << 8u) |
                                       (static_cast<uint32_t>(wp[32u + k]) << 16u) |
                                       (static_cast<uint32_t>(wp[48u + k]) << 24u);
                    acc ^= pk_tower32_mul(a, b, alpha, beta);
                }
            }
            acc_out[c] ^= acc;
        }
    }

    static void sec_scale_gf8(uint8_t* dst, const uint8_t* src,
                              size_t len, uint8_t c, bool xor_acc) noexcept {
        if (xor_acc) Ops::scale_xor_buf(dst, src, len, c);
        else Ops::scale_buf(dst, src, len, c);
    }

    static void sec_scale_gf16(uint8_t* dst, const uint8_t* src, size_t len,
                               uint16_t c, uint8_t alpha,
                               bool planar_altmap, bool xor_acc) noexcept {
        if (c == 0u) {
            if (!xor_acc) std::memset(dst, 0, len);
            return;
        }
        if (c == 1u) {
            if (xor_acc) Ops::xor_buf(dst, src, len);
            else if (dst != src) std::memcpy(dst, src, len);
            return;
        }
        const TowerTwiddle tw = pk_make_twiddle(c, alpha);
        if (tw.kind == TwiddleKind::Subfield) {
            sec_scale_gf8(dst, src, len, tw.k0, xor_acc);
            return;
        }
        if (planar_altmap) {
            if (xor_acc) tower_scale_xor_planar(dst, src, tw, len);
            else tower_scale_planar(dst, src, tw, len);
            return;
        }
        alignas(64) uint8_t tmp_pl[64];
        alignas(64) uint8_t tmp_il[64];
        for (size_t i = 0u; i + 64u <= len; i += 64u) {
            deinterleave_64B(tmp_pl, src + i, 64u);
            tower_scale_planar(tmp_pl, tmp_pl, tw, 64u);
            if (xor_acc) {
                interleave_64B(tmp_il, tmp_pl, 64u);
                Ops::xor_buf(dst + i, tmp_il, 64u);
            } else {
                interleave_64B(dst + i, tmp_pl, 64u);
            }
        }
    }

    static void sec_scale_gf32(uint8_t* dst, const uint8_t* src, size_t len,
                               uint32_t c, uint8_t alpha, uint16_t beta,
                               bool xor_acc) noexcept {
        if (c == 0u) {
            if (!xor_acc) std::memset(dst, 0, len);
            return;
        }
        if (c == 1u) {
            if (xor_acc) Ops::xor_buf(dst, src, len);
            else if (dst != src) std::memcpy(dst, src, len);
            return;
        }
        const Tower32Twiddle tw = pk_make_twiddle32(c, alpha, beta);
        if (tw.kind == Twiddle32Kind::GF256) {
            sec_scale_gf8(dst, src, len, tw.m0.k0, xor_acc);
            return;
        }
        const size_t full_len = len & ~size_t{127u};
        if (full_len > 0u) {
            if (xor_acc) r2b32_tower32_scale_xor(dst, src, tw, full_len);
            else r2b32_tower32_scale(dst, src, tw, full_len);
        }
        if (full_len + 64u <= len) {
            const uint8_t* sp = src + full_len;
            uint8_t* dp = dst + full_len;
            for (size_t k = 0u; k < 16u; ++k) {
                const uint32_t a = static_cast<uint32_t>(sp[k]) |
                                   (static_cast<uint32_t>(sp[16u + k]) << 8u) |
                                   (static_cast<uint32_t>(sp[32u + k]) << 16u) |
                                   (static_cast<uint32_t>(sp[48u + k]) << 24u);
                const uint32_t r = pk_tower32_mul(a, c, alpha, beta);
                if (xor_acc) {
                    dp[k] ^= static_cast<uint8_t>(r & 0xFFu);
                    dp[16u + k] ^= static_cast<uint8_t>((r >> 8u) & 0xFFu);
                    dp[32u + k] ^= static_cast<uint8_t>((r >> 16u) & 0xFFu);
                    dp[48u + k] ^= static_cast<uint8_t>((r >> 24u) & 0xFFu);
                } else {
                    dp[k] = static_cast<uint8_t>(r & 0xFFu);
                    dp[16u + k] = static_cast<uint8_t>((r >> 8u) & 0xFFu);
                    dp[32u + k] = static_cast<uint8_t>((r >> 16u) & 0xFFu);
                    dp[48u + k] = static_cast<uint8_t>((r >> 24u) & 0xFFu);
                }
            }
        }
    }

    static void sec_scale_gf32_interleaved(uint8_t* dst, const uint8_t* src, size_t len,
                                           uint32_t c, uint8_t alpha, uint16_t beta,
                                           bool xor_acc) noexcept {
        if (c == 0u) {
            if (!xor_acc) std::memset(dst, 0, len);
            return;
        }
        if (c == 1u) {
            if (xor_acc) Ops::xor_buf(dst, src, len);
            else if (dst != src) std::memcpy(dst, src, len);
            return;
        }
        const Tower32Twiddle tw = pk_make_twiddle32(c, alpha, beta);
        if (tw.kind == Twiddle32Kind::GF256) {
            sec_scale_gf8(dst, src, len, tw.m0.k0, xor_acc);
            return;
        }
        const size_t full_len = len & ~size_t{127u};
        alignas(64) uint8_t tmp_pl[128];
        for (size_t i = 0u; i < full_len; i += 128u) {
            const uint8_t* sp = src + i;
            for (size_t k = 0u; k < 32u; ++k) {
                tmp_pl[k] = sp[4u * k + 0u];
                tmp_pl[32u + k] = sp[4u * k + 1u];
                tmp_pl[64u + k] = sp[4u * k + 2u];
                tmp_pl[96u + k] = sp[4u * k + 3u];
            }
            r2b32_tower32_scale(tmp_pl, tmp_pl, tw, 128u);
            uint8_t* dp = dst + i;
            if (xor_acc) {
                for (size_t k = 0u; k < 32u; ++k) {
                    dp[4u * k + 0u] ^= tmp_pl[k];
                    dp[4u * k + 1u] ^= tmp_pl[32u + k];
                    dp[4u * k + 2u] ^= tmp_pl[64u + k];
                    dp[4u * k + 3u] ^= tmp_pl[96u + k];
                }
            } else {
                for (size_t k = 0u; k < 32u; ++k) {
                    dp[4u * k + 0u] = tmp_pl[k];
                    dp[4u * k + 1u] = tmp_pl[32u + k];
                    dp[4u * k + 2u] = tmp_pl[64u + k];
                    dp[4u * k + 3u] = tmp_pl[96u + k];
                }
            }
        }
        if (full_len + 64u <= len) {
            const uint8_t* sp = src + full_len;
            uint8_t* dp = dst + full_len;
            for (size_t k = 0u; k < 16u; ++k) {
                const uint32_t a = static_cast<uint32_t>(sp[4u * k + 0u]) |
                                   (static_cast<uint32_t>(sp[4u * k + 1u]) << 8u) |
                                   (static_cast<uint32_t>(sp[4u * k + 2u]) << 16u) |
                                   (static_cast<uint32_t>(sp[4u * k + 3u]) << 24u);
                const uint32_t r = pk_tower32_mul(a, c, alpha, beta);
                if (xor_acc) {
                    dp[4u * k + 0u] ^= static_cast<uint8_t>(r & 0xFFu);
                    dp[4u * k + 1u] ^= static_cast<uint8_t>((r >> 8u) & 0xFFu);
                    dp[4u * k + 2u] ^= static_cast<uint8_t>((r >> 16u) & 0xFFu);
                    dp[4u * k + 3u] ^= static_cast<uint8_t>((r >> 24u) & 0xFFu);
                } else {
                    dp[4u * k + 0u] = static_cast<uint8_t>(r & 0xFFu);
                    dp[4u * k + 1u] = static_cast<uint8_t>((r >> 8u) & 0xFFu);
                    dp[4u * k + 2u] = static_cast<uint8_t>((r >> 16u) & 0xFFu);
                    dp[4u * k + 3u] = static_cast<uint8_t>((r >> 24u) & 0xFFu);
                }
            }
        }
    }

#if defined(CHEETAH_PK_IMPL_AVX2)
    template <typename T>
    static CHEETAH_FORCE_INLINE const T* pk_pin_ptr(const T* p) noexcept {
#if defined(__GNUC__) || defined(__clang__)
        asm volatile("" : "+r"(p));
#endif
        return p;
    }

    static CHEETAH_FORCE_INLINE __m256i pk_avx2_gf8_mul_dyn(__m256i a, __m256i b) noexcept {
        static constexpr uint8_t kPoly1B = 0x1Bu;
        const __m256i zero = _mm256_setzero_si256();
        const __m256i poly = _mm256_set1_epi8(static_cast<char>(*pk_pin_ptr(&kPoly1B)));
        __m256i p = _mm256_and_si256(_mm256_cmpgt_epi8(zero, b), a);
        for (int bit = 6; bit >= 0; --bit) {
            b = _mm256_add_epi8(b, b);
            const __m256i hi_p = _mm256_cmpgt_epi8(zero, p);
            p = _mm256_xor_si256(_mm256_add_epi8(p, p), _mm256_and_si256(hi_p, poly));
            p = _mm256_xor_si256(p, _mm256_and_si256(_mm256_cmpgt_epi8(zero, b), a));
        }
        return p;
    }

    static CHEETAH_FORCE_INLINE void pk_avx2_mul16_dyn(
        __m256i a0, __m256i a1, __m256i b0, __m256i b1,
        const uint8_t* alpha_lo, const uint8_t* alpha_hi,
        __m256i& o0, __m256i& o1) noexcept {
        static constexpr uint8_t kMask0F = 0x0Fu;
        const __m256i p0 = pk_avx2_gf8_mul_dyn(a0, b0);
        const __m256i sa = _mm256_xor_si256(a0, a1);
        const __m256i sb = _mm256_xor_si256(b0, b1);
        const __m256i ab1 = pk_avx2_gf8_mul_dyn(a1, b1);
        const __m256i p1 = avx2_gf_mul_vec(
            ab1, avx2_broadcast_16B(pk_pin_ptr(alpha_lo)),
            avx2_broadcast_16B(pk_pin_ptr(alpha_hi)),
            _mm256_set1_epi8(static_cast<char>(*pk_pin_ptr(&kMask0F))));
        o0 = _mm256_xor_si256(p0, p1);
        o1 = _mm256_xor_si256(p0, pk_avx2_gf8_mul_dyn(sa, sb));
    }

    static CHEETAH_FORCE_INLINE void pk_avx2_mul16_const(
        __m256i lo, __m256i hi,
        const uint8_t* lo0, const uint8_t* hi0,
        const uint8_t* lo1, const uint8_t* hi1,
        const uint8_t* lo2, const uint8_t* hi2,
        __m256i& o0, __m256i& o1) noexcept {
        static constexpr uint8_t kMask0F = 0x0Fu;
        const __m256i m0f = _mm256_set1_epi8(static_cast<char>(*pk_pin_ptr(&kMask0F)));
        const __m256i s = _mm256_xor_si256(lo, hi);
        const __m256i p0 = avx2_gf_mul_vec(
            lo, avx2_broadcast_16B(pk_pin_ptr(lo0)), avx2_broadcast_16B(pk_pin_ptr(hi0)), m0f);
        const __m256i p1 = avx2_gf_mul_vec(
            hi, avx2_broadcast_16B(pk_pin_ptr(lo1)), avx2_broadcast_16B(pk_pin_ptr(hi1)), m0f);
        const __m256i p2 = avx2_gf_mul_vec(
            s, avx2_broadcast_16B(pk_pin_ptr(lo2)), avx2_broadcast_16B(pk_pin_ptr(hi2)), m0f);
        o0 = _mm256_xor_si256(p0, p1);
        o1 = _mm256_xor_si256(p0, p2);
    }

    static CHEETAH_FORCE_INLINE void pk_avx2_transpose4x4(
        __m256i& v0, __m256i& v1, __m256i& v2, __m256i& v3) noexcept {
        alignas(32) static constexpr int8_t kShuf4x4[32] = {
            0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
            0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15};
        const __m256i shuf = _mm256_load_si256(
            reinterpret_cast<const __m256i*>(pk_pin_ptr(kShuf4x4)));
        const __m256i s0 = _mm256_shuffle_epi8(v0, shuf);
        const __m256i s1 = _mm256_shuffle_epi8(v1, shuf);
        const __m256i s2 = _mm256_shuffle_epi8(v2, shuf);
        const __m256i s3 = _mm256_shuffle_epi8(v3, shuf);
        const __m256i t0 = _mm256_unpacklo_epi32(s0, s1);
        const __m256i t1 = _mm256_unpackhi_epi32(s0, s1);
        const __m256i t2 = _mm256_unpacklo_epi32(s2, s3);
        const __m256i t3 = _mm256_unpackhi_epi32(s2, s3);
        v0 = _mm256_unpacklo_epi64(t0, t2);
        v1 = _mm256_unpackhi_epi64(t0, t2);
        v2 = _mm256_unpacklo_epi64(t1, t3);
        v3 = _mm256_unpackhi_epi64(t1, t3);
    }

    static CHEETAH_FORCE_INLINE void pk_avx2_untranspose4x4(
        __m256i r0, __m256i r1, __m256i r2, __m256i r3,
        __m256i& o0, __m256i& o1, __m256i& o2, __m256i& o3) noexcept {
        alignas(32) static constexpr int8_t kShuf4x4[32] = {
            0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
            0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15};
        const __m256i shuf = _mm256_load_si256(
            reinterpret_cast<const __m256i*>(pk_pin_ptr(kShuf4x4)));
        const __m256i q0 = _mm256_unpacklo_epi32(r0, r1);
        const __m256i q1 = _mm256_unpackhi_epi32(r0, r1);
        const __m256i q2 = _mm256_unpacklo_epi32(r2, r3);
        const __m256i q3 = _mm256_unpackhi_epi32(r2, r3);
        o0 = _mm256_shuffle_epi8(_mm256_unpacklo_epi64(q0, q2), shuf);
        o1 = _mm256_shuffle_epi8(_mm256_unpackhi_epi64(q0, q2), shuf);
        o2 = _mm256_shuffle_epi8(_mm256_unpacklo_epi64(q1, q3), shuf);
        o3 = _mm256_shuffle_epi8(_mm256_unpackhi_epi64(q1, q3), shuf);
    }

    static CHEETAH_NOINLINE_NOVEC void pk_pw_gf8_tail(
        uint8_t* __restrict dst, const uint8_t* __restrict src, size_t i, size_t count) noexcept {
        for (; i < count; ++i) dst[i] = pk_gf256_mul(dst[i], src[i]);
    }

    static CHEETAH_NOINLINE_NOVEC void pk_pw_gf16_tail(
        uint16_t* __restrict dst, const uint16_t* __restrict src,
        size_t i, size_t count, uint8_t alpha) noexcept {
        for (; i < count; ++i) dst[i] = pk_tower_mul(dst[i], src[i], alpha);
    }

    static CHEETAH_NOINLINE_NOVEC void pk_pw_gf32_tail(
        uint32_t* __restrict dst, const uint32_t* __restrict src,
        size_t i, size_t count, uint8_t alpha, uint16_t beta) noexcept {
        for (; i < count; ++i) dst[i] = pk_tower32_mul(dst[i], src[i], alpha, beta);
    }

    static CHEETAH_NOINLINE void sec_pointwise_mul_gf8(uint8_t* __restrict dst,
                                                       const uint8_t* __restrict src,
                                                       size_t count) noexcept {
        size_t i = 0u;
        for (; i + 32u <= count; i += 32u) {
            const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
            const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), pk_avx2_gf8_mul_dyn(a, b));
        }
        if (i < count) pk_pw_gf8_tail(dst, src, i, count);
    }

    static CHEETAH_NOINLINE void sec_pointwise_mul_gf16(uint16_t* __restrict dst,
                                                        const uint16_t* __restrict src,
                                                        size_t count,
                                                        uint8_t alpha) noexcept {
        alignas(32) static constexpr int8_t kShufDe[32] = {
            0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
            0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15};
        alignas(32) static constexpr int8_t kShufRe[32] = {
            0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15,
            0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15};
        const uint8_t* alo = kSplitNibbleTbl.lo[alpha];
        const uint8_t* ahi = kSplitNibbleTbl.hi[alpha];
        size_t i = 0u;
        for (; i + 32u <= count; i += 32u) {
            auto* dp = reinterpret_cast<__m256i*>(dst + i);
            const auto* sp = reinterpret_cast<const __m256i*>(src + i);
            const __m256i shuf_de = _mm256_load_si256(
                reinterpret_cast<const __m256i*>(pk_pin_ptr(kShufDe)));
            const __m256i ta0 = _mm256_shuffle_epi8(_mm256_loadu_si256(dp), shuf_de);
            const __m256i ta1 = _mm256_shuffle_epi8(_mm256_loadu_si256(dp + 1), shuf_de);
            const __m256i a0 = _mm256_unpacklo_epi64(ta0, ta1);
            const __m256i a1 = _mm256_unpackhi_epi64(ta0, ta1);
            const __m256i tb0 = _mm256_shuffle_epi8(_mm256_loadu_si256(sp), shuf_de);
            const __m256i tb1 = _mm256_shuffle_epi8(_mm256_loadu_si256(sp + 1), shuf_de);
            const __m256i b0 = _mm256_unpacklo_epi64(tb0, tb1);
            const __m256i b1 = _mm256_unpackhi_epi64(tb0, tb1);
            __m256i r0, r1;
            pk_avx2_mul16_dyn(a0, a1, b0, b1, alo, ahi, r0, r1);
            const __m256i shuf_re = _mm256_load_si256(
                reinterpret_cast<const __m256i*>(pk_pin_ptr(kShufRe)));
            _mm256_storeu_si256(dp, _mm256_shuffle_epi8(_mm256_unpacklo_epi64(r0, r1), shuf_re));
            _mm256_storeu_si256(dp + 1, _mm256_shuffle_epi8(_mm256_unpackhi_epi64(r0, r1), shuf_re));
        }
        if (i < count) pk_pw_gf16_tail(dst, src, i, count, alpha);
    }

    static CHEETAH_NOINLINE void sec_pointwise_mul_gf32(uint32_t* __restrict dst,
                                                        const uint32_t* __restrict src,
                                                        size_t count,
                                                        uint8_t alpha,
                                                        uint16_t beta) noexcept {
        const uint8_t bk0 = static_cast<uint8_t>(beta & 0xFFu);
        const uint8_t b1_byte = static_cast<uint8_t>(beta >> 8u);
        const uint8_t bk1 = pk_gf256_mul(alpha, b1_byte);
        const uint8_t bk2 = static_cast<uint8_t>(bk0 ^ b1_byte);
        const uint8_t* alo = kSplitNibbleTbl.lo[alpha];
        const uint8_t* ahi = kSplitNibbleTbl.hi[alpha];
        const uint8_t* b0lo = kSplitNibbleTbl.lo[bk0];
        const uint8_t* b0hi = kSplitNibbleTbl.hi[bk0];
        const uint8_t* b1lo = kSplitNibbleTbl.lo[bk1];
        const uint8_t* b1hi = kSplitNibbleTbl.hi[bk1];
        const uint8_t* b2lo = kSplitNibbleTbl.lo[bk2];
        const uint8_t* b2hi = kSplitNibbleTbl.hi[bk2];

        // 256-element (1 KiB) L1d-resident staged passes: <= 9 YMMs per inner loop -> 0 spills!
        alignas(32) uint8_t a_pl[4][256];
        alignas(32) uint8_t b_pl[4][256];
        alignas(32) uint8_t p0_buf[2][256];

        size_t i = 0u;
        while (i + 32u <= count) {
            const size_t nvec = ((count - i) >= 256u) ? size_t{8u} : ((count - i) >> 5u);
            auto* pa_base = reinterpret_cast<__m256i*>(dst + i);
            const auto* pb_base = reinterpret_cast<const __m256i*>(src + i);

            // Pass 1: In-lane 4x4 byte-plane transpose into L1d staging arrays
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
            for (size_t k = 0u; k < nvec; ++k) {
                const size_t off = k * 32u;
                __m256i a0 = _mm256_loadu_si256(pa_base + k * 4u);
                __m256i a1 = _mm256_loadu_si256(pa_base + k * 4u + 1u);
                __m256i a2 = _mm256_loadu_si256(pa_base + k * 4u + 2u);
                __m256i a3 = _mm256_loadu_si256(pa_base + k * 4u + 3u);
                pk_avx2_transpose4x4(a0, a1, a2, a3);
                _mm256_store_si256(reinterpret_cast<__m256i*>(a_pl[0] + off), a0);
                _mm256_store_si256(reinterpret_cast<__m256i*>(a_pl[1] + off), a1);
                _mm256_store_si256(reinterpret_cast<__m256i*>(a_pl[2] + off), a2);
                _mm256_store_si256(reinterpret_cast<__m256i*>(a_pl[3] + off), a3);

                __m256i b0 = _mm256_loadu_si256(pb_base + k * 4u);
                __m256i b1 = _mm256_loadu_si256(pb_base + k * 4u + 1u);
                __m256i b2 = _mm256_loadu_si256(pb_base + k * 4u + 2u);
                __m256i b3 = _mm256_loadu_si256(pb_base + k * 4u + 3u);
                pk_avx2_transpose4x4(b0, b1, b2, b3);
                _mm256_store_si256(reinterpret_cast<__m256i*>(b_pl[0] + off), b0);
                _mm256_store_si256(reinterpret_cast<__m256i*>(b_pl[1] + off), b1);
                _mm256_store_si256(reinterpret_cast<__m256i*>(b_pl[2] + off), b2);
                _mm256_store_si256(reinterpret_cast<__m256i*>(b_pl[3] + off), b3);
            }

            // Pass 2: p0 = (a0, a1) * (b0, b1)
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
            for (size_t k = 0u; k < nvec; ++k) {
                const size_t off = k * 32u;
                __m256i p0_lo, p0_hi;
                pk_avx2_mul16_dyn(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(a_pl[0] + off)),
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(a_pl[1] + off)),
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(b_pl[0] + off)),
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(b_pl[1] + off)),
                    alo, ahi, p0_lo, p0_hi);
                _mm256_store_si256(reinterpret_cast<__m256i*>(p0_buf[0] + off), p0_lo);
                _mm256_store_si256(reinterpret_cast<__m256i*>(p0_buf[1] + off), p0_hi);
            }

            // Pass 3: p2 = (a0^a2, a1^a3) * (b0^b2, b1^b3), store r2 = p0_lo^p2_lo, r3 = p0_hi^p2_hi into a_pl[0..1]
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
            for (size_t k = 0u; k < nvec; ++k) {
                const size_t off = k * 32u;
                const __m256i sa0 = _mm256_xor_si256(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(a_pl[0] + off)),
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(a_pl[2] + off)));
                const __m256i sa1 = _mm256_xor_si256(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(a_pl[1] + off)),
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(a_pl[3] + off)));
                const __m256i sb0 = _mm256_xor_si256(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(b_pl[0] + off)),
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(b_pl[2] + off)));
                const __m256i sb1 = _mm256_xor_si256(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(b_pl[1] + off)),
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(b_pl[3] + off)));
                __m256i p2_lo, p2_hi;
                pk_avx2_mul16_dyn(sa0, sa1, sb0, sb1, alo, ahi, p2_lo, p2_hi);
                _mm256_store_si256(
                    reinterpret_cast<__m256i*>(a_pl[0] + off),
                    _mm256_xor_si256(
                        _mm256_load_si256(reinterpret_cast<const __m256i*>(p0_buf[0] + off)),
                        p2_lo));
                _mm256_store_si256(
                    reinterpret_cast<__m256i*>(a_pl[1] + off),
                    _mm256_xor_si256(
                        _mm256_load_si256(reinterpret_cast<const __m256i*>(p0_buf[1] + off)),
                        p2_hi));
            }

            // Pass 4: p1 = beta * ((a2, a3) * (b2, b3)), combine r0..r3, untranspose -> dst!
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
            for (size_t k = 0u; k < nvec; ++k) {
                const size_t off = k * 32u;
                __m256i t_lo, t_hi, p1_lo, p1_hi;
                pk_avx2_mul16_dyn(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(a_pl[2] + off)),
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(a_pl[3] + off)),
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(b_pl[2] + off)),
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(b_pl[3] + off)),
                    alo, ahi, t_lo, t_hi);
                pk_avx2_mul16_const(t_lo, t_hi, b0lo, b0hi, b1lo, b1hi, b2lo, b2hi, p1_lo, p1_hi);
                const __m256i r0 = _mm256_xor_si256(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(p0_buf[0] + off)), p1_lo);
                const __m256i r1 = _mm256_xor_si256(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(p0_buf[1] + off)), p1_hi);
                const __m256i r2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(a_pl[0] + off));
                const __m256i r3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(a_pl[1] + off));
                __m256i o0, o1, o2, o3;
                pk_avx2_untranspose4x4(r0, r1, r2, r3, o0, o1, o2, o3);
                _mm256_storeu_si256(pa_base + k * 4u, o0);
                _mm256_storeu_si256(pa_base + k * 4u + 1u, o1);
                _mm256_storeu_si256(pa_base + k * 4u + 2u, o2);
                _mm256_storeu_si256(pa_base + k * 4u + 3u, o3);
            }
            i += nvec * 32u;
        }
        if (i < count) pk_pw_gf32_tail(dst, src, i, count, alpha, beta);
    }
#elif defined(CHEETAH_PK_IMPL_SSSE3)
    static CHEETAH_FORCE_INLINE __m128i pk_ssse3_gf8_mul_dyn(__m128i a, __m128i b) noexcept {
        const __m128i zero = _mm_setzero_si128();
        const __m128i poly = _mm_set1_epi8(0x1B);
        __m128i p = _mm_and_si128(_mm_cmpgt_epi8(zero, b), a);
        for (int bit = 6; bit >= 0; --bit) {
            b = _mm_add_epi8(b, b);
            const __m128i hi_p = _mm_cmpgt_epi8(zero, p);
            p = _mm_xor_si128(_mm_add_epi8(p, p), _mm_and_si128(hi_p, poly));
            p = _mm_xor_si128(p, _mm_and_si128(_mm_cmpgt_epi8(zero, b), a));
        }
        return p;
    }

    static CHEETAH_FORCE_INLINE void pk_ssse3_mul16_dyn(
        __m128i a0, __m128i a1, __m128i b0, __m128i b1, uint8_t alpha,
        __m128i& o0, __m128i& o1) noexcept {
        const __m128i p0 = pk_ssse3_gf8_mul_dyn(a0, b0);
        const __m128i ab1 = pk_ssse3_gf8_mul_dyn(a1, b1);
        const __m128i p1 = ssse3_gf_mul_vec(
            ab1,
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[alpha])),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[alpha])),
            _mm_set1_epi8(0x0F));
        const __m128i p2 = pk_ssse3_gf8_mul_dyn(_mm_xor_si128(a0, a1), _mm_xor_si128(b0, b1));
        o0 = _mm_xor_si128(p0, p1);
        o1 = _mm_xor_si128(p0, p2);
    }

    static CHEETAH_FORCE_INLINE void pk_ssse3_mul16_const(
        __m128i lo, __m128i hi, uint8_t k0, uint8_t k1, uint8_t k2,
        __m128i& o0, __m128i& o1) noexcept {
        const __m128i m0f = _mm_set1_epi8(0x0F);
        const __m128i s = _mm_xor_si128(lo, hi);
        const __m128i p0 = ssse3_gf_mul_vec(
            lo,
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[k0])),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[k0])), m0f);
        const __m128i p1 = ssse3_gf_mul_vec(
            hi,
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[k1])),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[k1])), m0f);
        const __m128i p2 = ssse3_gf_mul_vec(
            s,
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.lo[k2])),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitNibbleTbl.hi[k2])), m0f);
        o0 = _mm_xor_si128(p0, p1);
        o1 = _mm_xor_si128(p0, p2);
    }

    static CHEETAH_NOINLINE void sec_pointwise_mul_gf8(uint8_t* __restrict dst,
                                                       const uint8_t* __restrict src,
                                                       size_t count) noexcept {
        size_t i = 0u;
        for (; i + 16u <= count; i += 16u) {
            const __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i));
            const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), pk_ssse3_gf8_mul_dyn(a, b));
        }
        for (; i < count; ++i) dst[i] = pk_gf256_mul(dst[i], src[i]);
    }

    static CHEETAH_NOINLINE void sec_pointwise_mul_gf16(uint16_t* __restrict dst,
                                                        const uint16_t* __restrict src,
                                                        size_t count,
                                                        uint8_t alpha) noexcept {
        const __m128i shuf_de = _mm_setr_epi8(
            0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
        const __m128i shuf_re = _mm_setr_epi8(
            0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15);
        size_t i = 0u;
        for (; i + 16u <= count; i += 16u) {
            auto* dp = reinterpret_cast<__m128i*>(dst + i);
            const auto* sp = reinterpret_cast<const __m128i*>(src + i);
            const __m128i ta0 = _mm_shuffle_epi8(_mm_loadu_si128(dp), shuf_de);
            const __m128i ta1 = _mm_shuffle_epi8(_mm_loadu_si128(dp + 1), shuf_de);
            const __m128i a0 = _mm_unpacklo_epi64(ta0, ta1);
            const __m128i a1 = _mm_unpackhi_epi64(ta0, ta1);
            const __m128i tb0 = _mm_shuffle_epi8(_mm_loadu_si128(sp), shuf_de);
            const __m128i tb1 = _mm_shuffle_epi8(_mm_loadu_si128(sp + 1), shuf_de);
            const __m128i b0 = _mm_unpacklo_epi64(tb0, tb1);
            const __m128i b1 = _mm_unpackhi_epi64(tb0, tb1);
            __m128i r0, r1;
            pk_ssse3_mul16_dyn(a0, a1, b0, b1, alpha, r0, r1);
            _mm_storeu_si128(dp, _mm_shuffle_epi8(_mm_unpacklo_epi64(r0, r1), shuf_re));
            _mm_storeu_si128(dp + 1, _mm_shuffle_epi8(_mm_unpackhi_epi64(r0, r1), shuf_re));
        }
        for (; i < count; ++i) dst[i] = pk_tower_mul(dst[i], src[i], alpha);
    }

    static CHEETAH_NOINLINE void sec_pointwise_mul_gf32(uint32_t* __restrict dst,
                                                        const uint32_t* __restrict src,
                                                        size_t count,
                                                        uint8_t alpha,
                                                        uint16_t beta) noexcept {
        const uint8_t bk0 = static_cast<uint8_t>(beta & 0xFFu);
        const uint8_t b1_byte = static_cast<uint8_t>(beta >> 8u);
        const uint8_t bk1 = pk_gf256_mul(alpha, b1_byte);
        const uint8_t bk2 = static_cast<uint8_t>(bk0 ^ b1_byte);
        const __m128i shuf = _mm_setr_epi8(
            0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
        size_t i = 0u;
        for (; i + 16u <= count; i += 16u) {
            auto* pa = reinterpret_cast<__m128i*>(dst + i);
            const auto* pb = reinterpret_cast<const __m128i*>(src + i);
            const __m128i as0 = _mm_shuffle_epi8(_mm_loadu_si128(pa), shuf);
            const __m128i as1 = _mm_shuffle_epi8(_mm_loadu_si128(pa + 1), shuf);
            const __m128i as2 = _mm_shuffle_epi8(_mm_loadu_si128(pa + 2), shuf);
            const __m128i as3 = _mm_shuffle_epi8(_mm_loadu_si128(pa + 3), shuf);
            const __m128i at0 = _mm_unpacklo_epi32(as0, as1);
            const __m128i at1 = _mm_unpackhi_epi32(as0, as1);
            const __m128i at2 = _mm_unpacklo_epi32(as2, as3);
            const __m128i at3 = _mm_unpackhi_epi32(as2, as3);
            _mm_storeu_si128(pa, _mm_unpacklo_epi64(at0, at2));
            _mm_storeu_si128(pa + 1, _mm_unpackhi_epi64(at0, at2));
            _mm_storeu_si128(pa + 2, _mm_unpacklo_epi64(at1, at3));
            _mm_storeu_si128(pa + 3, _mm_unpackhi_epi64(at1, at3));

            const __m128i bs0 = _mm_shuffle_epi8(_mm_loadu_si128(pb), shuf);
            const __m128i bs1 = _mm_shuffle_epi8(_mm_loadu_si128(pb + 1), shuf);
            const __m128i bs2 = _mm_shuffle_epi8(_mm_loadu_si128(pb + 2), shuf);
            const __m128i bs3 = _mm_shuffle_epi8(_mm_loadu_si128(pb + 3), shuf);
            const __m128i bt0 = _mm_unpacklo_epi32(bs0, bs1);
            const __m128i bt1 = _mm_unpackhi_epi32(bs0, bs1);
            const __m128i bt2 = _mm_unpacklo_epi32(bs2, bs3);
            const __m128i bt3 = _mm_unpackhi_epi32(bs2, bs3);
            const __m128i b0 = _mm_unpacklo_epi64(bt0, bt2);
            const __m128i b1 = _mm_unpackhi_epi64(bt0, bt2);
            const __m128i b2 = _mm_unpacklo_epi64(bt1, bt3);
            const __m128i b3 = _mm_unpackhi_epi64(bt1, bt3);

            __m128i p0_lo, p0_hi;
            pk_ssse3_mul16_dyn(_mm_loadu_si128(pa), _mm_loadu_si128(pa + 1),
                               b0, b1, alpha, p0_lo, p0_hi);
            const __m128i hi_a0 = _mm_loadu_si128(pa + 2);
            const __m128i hi_a1 = _mm_loadu_si128(pa + 3);
            __m128i t_lo, t_hi, p1_lo, p1_hi;
            pk_ssse3_mul16_dyn(hi_a0, hi_a1, b2, b3, alpha, t_lo, t_hi);
            pk_ssse3_mul16_const(t_lo, t_hi, bk0, bk1, bk2, p1_lo, p1_hi);
            const __m128i sa0 = _mm_xor_si128(_mm_loadu_si128(pa), hi_a0);
            const __m128i sa1 = _mm_xor_si128(_mm_loadu_si128(pa + 1), hi_a1);
            const __m128i sb0 = _mm_xor_si128(b0, b2);
            const __m128i sb1 = _mm_xor_si128(b1, b3);
            _mm_storeu_si128(pa, _mm_xor_si128(p0_lo, p1_lo));
            _mm_storeu_si128(pa + 1, _mm_xor_si128(p0_hi, p1_hi));

            __m128i p2_lo, p2_hi;
            pk_ssse3_mul16_dyn(sa0, sa1, sb0, sb1, alpha, p2_lo, p2_hi);
            const __m128i r0 = _mm_loadu_si128(pa);
            const __m128i r1 = _mm_loadu_si128(pa + 1);
            const __m128i r2 = _mm_xor_si128(p0_lo, p2_lo);
            const __m128i r3 = _mm_xor_si128(p0_hi, p2_hi);
            const __m128i q0 = _mm_unpacklo_epi32(r0, r1);
            const __m128i q1 = _mm_unpackhi_epi32(r0, r1);
            const __m128i q2 = _mm_unpacklo_epi32(r2, r3);
            const __m128i q3 = _mm_unpackhi_epi32(r2, r3);
            _mm_storeu_si128(pa, _mm_shuffle_epi8(_mm_unpacklo_epi64(q0, q2), shuf));
            _mm_storeu_si128(pa + 1, _mm_shuffle_epi8(_mm_unpackhi_epi64(q0, q2), shuf));
            _mm_storeu_si128(pa + 2, _mm_shuffle_epi8(_mm_unpacklo_epi64(q1, q3), shuf));
            _mm_storeu_si128(pa + 3, _mm_shuffle_epi8(_mm_unpackhi_epi64(q1, q3), shuf));
        }
        for (; i < count; ++i) dst[i] = pk_tower32_mul(dst[i], src[i], alpha, beta);
    }
#elif defined(CHEETAH_PK_IMPL_NEON)
#if (defined(__aarch64__) || defined(_M_ARM64)) && !defined(__AARCH64EB__)
    static CHEETAH_NOINLINE void sec_pointwise_mul_gf8(uint8_t* __restrict dst,
                                                       const uint8_t* __restrict src,
                                                       size_t count) noexcept {
        Ops::pointwise_mul_gf8(dst, dst, src, count);
    }

    static CHEETAH_NOINLINE void sec_pointwise_mul_gf16(uint16_t* __restrict dst,
                                                        const uint16_t* __restrict src,
                                                        size_t count,
                                                        uint8_t alpha) noexcept {
        Ops::pointwise_mul_gf16(dst, dst, src, count, alpha);
    }

    static CHEETAH_NOINLINE void sec_pointwise_mul_gf32(uint32_t* __restrict dst,
                                                        const uint32_t* __restrict src,
                                                        size_t count,
                                                        uint8_t alpha,
                                                        uint16_t beta) noexcept {
        Ops::pointwise_mul_gf32(dst, dst, src, count, alpha, beta);
    }
#else
    static CHEETAH_FORCE_INLINE uint8x16_t pk_neon_gf8_mul_dyn(uint8x16_t a, uint8x16_t b) noexcept {
        const uint8x16_t poly = vdupq_n_u8(0x1Bu);
        uint8x16_t p = vandq_u8(
            vreinterpretq_u8_s8(vshrq_n_s8(vreinterpretq_s8_u8(b), 7)), a);
        for (int bit = 6; bit >= 0; --bit) {
            b = vaddq_u8(b, b);
            const uint8x16_t hi_p = vreinterpretq_u8_s8(vshrq_n_s8(vreinterpretq_s8_u8(p), 7));
            p = veorq_u8(vaddq_u8(p, p), vandq_u8(hi_p, poly));
            const uint8x16_t b_m = vreinterpretq_u8_s8(vshrq_n_s8(vreinterpretq_s8_u8(b), 7));
            p = veorq_u8(p, vandq_u8(b_m, a));
        }
        return p;
    }

    static CHEETAH_FORCE_INLINE void pk_neon_mul16_dyn(
        uint8x16_t a0, uint8x16_t a1, uint8x16_t b0, uint8x16_t b1,
        const NeonTbl& alpha_tbl, uint8x16_t mask_0f,
        uint8x16_t& o0, uint8x16_t& o1) noexcept {
        const uint8x16_t p0 = pk_neon_gf8_mul_dyn(a0, b0);
        const uint8x16_t p1 = neon_gf_mul_vec(pk_neon_gf8_mul_dyn(a1, b1), alpha_tbl, mask_0f);
        const uint8x16_t p2 = pk_neon_gf8_mul_dyn(veorq_u8(a0, a1), veorq_u8(b0, b1));
        o0 = veorq_u8(p0, p1);
        o1 = veorq_u8(p0, p2);
    }

    static CHEETAH_NOINLINE void sec_pointwise_mul_gf8(uint8_t* __restrict dst,
                                                       const uint8_t* __restrict src,
                                                       size_t count) noexcept {
        size_t i = 0u;
        for (; i + 16u <= count; i += 16u) {
            const uint8x16_t a = vld1q_u8(dst + i);
            const uint8x16_t b = vld1q_u8(src + i);
            vst1q_u8(dst + i, pk_neon_gf8_mul_dyn(a, b));
        }
        for (; i < count; ++i) dst[i] = pk_gf256_mul(dst[i], src[i]);
    }

    static CHEETAH_NOINLINE void sec_pointwise_mul_gf16(uint16_t* __restrict dst,
                                                        const uint16_t* __restrict src,
                                                        size_t count,
                                                        uint8_t alpha) noexcept {
        size_t i = 0u;
#if !(defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)) && \
    !defined(__ARMEB__) && !defined(__AARCH64EB__)
        const NeonTbl alpha_tbl = neon_load_tbl(kSplitNibbleTbl.lo[alpha], kSplitNibbleTbl.hi[alpha]);
        const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
        for (; i + 16u <= count; i += 16u) {
            auto* dp = reinterpret_cast<uint8_t*>(dst + i);
            const auto* sp = reinterpret_cast<const uint8_t*>(src + i);
            const uint8x16x2_t av = vld2q_u8(dp);
            const uint8x16x2_t bv = vld2q_u8(sp);
            uint8x16x2_t rv;
            pk_neon_mul16_dyn(av.val[0], av.val[1], bv.val[0], bv.val[1],
                              alpha_tbl, mask_0f, rv.val[0], rv.val[1]);
            vst2q_u8(dp, rv);
        }
#endif
        for (; i < count; ++i) dst[i] = pk_tower_mul(dst[i], src[i], alpha);
    }

    static CHEETAH_NOINLINE void sec_pointwise_mul_gf32(uint32_t* __restrict dst,
                                                        const uint32_t* __restrict src,
                                                        size_t count,
                                                        uint8_t alpha,
                                                        uint16_t beta) noexcept {
        size_t i = 0u;
#if !(defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)) && \
    !defined(__ARMEB__) && !defined(__AARCH64EB__)
        const NeonTbl alpha_tbl = neon_load_tbl(kSplitNibbleTbl.lo[alpha], kSplitNibbleTbl.hi[alpha]);
        const uint8_t bk0 = static_cast<uint8_t>(beta & 0xFFu);
        const uint8_t b1_byte = static_cast<uint8_t>(beta >> 8u);
        const uint8_t bk1 = pk_gf256_mul(alpha, b1_byte);
        const uint8_t bk2 = static_cast<uint8_t>(bk0 ^ b1_byte);
        const NeonTbl tk0 = neon_load_tbl(kSplitNibbleTbl.lo[bk0], kSplitNibbleTbl.hi[bk0]);
        const NeonTbl tk1 = neon_load_tbl(kSplitNibbleTbl.lo[bk1], kSplitNibbleTbl.hi[bk1]);
        const NeonTbl tk2 = neon_load_tbl(kSplitNibbleTbl.lo[bk2], kSplitNibbleTbl.hi[bk2]);
        const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
        for (; i + 16u <= count; i += 16u) {
            auto* dp = reinterpret_cast<uint8_t*>(dst + i);
            const auto* sp = reinterpret_cast<const uint8_t*>(src + i);
            const uint8x16x4_t av = vld4q_u8(dp);
            const uint8x16x4_t bv = vld4q_u8(sp);
            uint8x16_t p0_lo, p0_hi, t_lo, t_hi, p2_lo, p2_hi;
            pk_neon_mul16_dyn(av.val[0], av.val[1], bv.val[0], bv.val[1],
                              alpha_tbl, mask_0f, p0_lo, p0_hi);
            pk_neon_mul16_dyn(av.val[2], av.val[3], bv.val[2], bv.val[3],
                              alpha_tbl, mask_0f, t_lo, t_hi);
            const uint8x16_t bp0 = neon_gf_mul_vec(t_lo, tk0, mask_0f);
            const uint8x16_t bp1 = neon_gf_mul_vec(t_hi, tk1, mask_0f);
            const uint8x16_t bp2 = neon_gf_mul_vec(veorq_u8(t_lo, t_hi), tk2, mask_0f);
            const uint8x16_t p1_lo = veorq_u8(bp0, bp1);
            const uint8x16_t p1_hi = veorq_u8(bp0, bp2);
            pk_neon_mul16_dyn(veorq_u8(av.val[0], av.val[2]), veorq_u8(av.val[1], av.val[3]),
                              veorq_u8(bv.val[0], bv.val[2]), veorq_u8(bv.val[1], bv.val[3]),
                              alpha_tbl, mask_0f, p2_lo, p2_hi);
            uint8x16x4_t rv;
            rv.val[0] = veorq_u8(p0_lo, p1_lo);
            rv.val[1] = veorq_u8(p0_hi, p1_hi);
            rv.val[2] = veorq_u8(p0_lo, p2_lo);
            rv.val[3] = veorq_u8(p0_hi, p2_hi);
            vst4q_u8(dp, rv);
        }
#endif
        for (; i < count; ++i) dst[i] = pk_tower32_mul(dst[i], src[i], alpha, beta);
    }
#endif
#else
    static void sec_pointwise_mul_gf8(uint8_t* __restrict dst,
                                      const uint8_t* __restrict src,
                                      size_t count) noexcept {
        for (size_t i = 0u; i < count; ++i) {
            dst[i] = pk_gf256_mul(dst[i], src[i]);
        }
    }

    static void sec_pointwise_mul_gf16(uint16_t* __restrict dst,
                                       const uint16_t* __restrict src,
                                       size_t count,
                                       uint8_t alpha) noexcept {
        for (size_t i = 0u; i < count; ++i) {
            dst[i] = pk_tower_mul(dst[i], src[i], alpha);
        }
    }

    static void sec_pointwise_mul_gf32(uint32_t* __restrict dst,
                                       const uint32_t* __restrict src,
                                       size_t count,
                                       uint8_t alpha,
                                       uint16_t beta) noexcept {
        for (size_t i = 0u; i < count; ++i) {
            dst[i] = pk_tower32_mul(dst[i], src[i], alpha, beta);
        }
    }
#endif

    static constexpr fafft::shard_ec::ShardECKernelTable kShardECTable = {
        Ops::kName,
        &Ops::xor_and_or_reduce,
        &Ops::xor_cmp_or_reduce,
        &Ops::or_reduce,
        &Ops::xor_buf,
        &Ops::xor3_buf,
        &sec_first_nonzero_lane_gf8,
        &sec_first_nonzero_lane_gf16,
        &sec_first_nonzero_lane_gf32,
        &sec_first_diff_lane_gf8,
        &sec_first_diff_lane_gf16,
        &sec_first_diff_lane_gf32,
        &sec_project_dot_gf8,
        &sec_project_dot_gf16,
        &sec_project_dot_gf32,
        &sec_scale_gf8,
        &sec_scale_gf16,
        &sec_scale_gf32,
        &sec_scale_gf32_interleaved,
        &sec_pointwise_mul_gf8,
        &sec_pointwise_mul_gf16,
        &sec_pointwise_mul_gf32,
    };

    static const fafft::shard_ec::ShardECKernelTable& shard_ec_table() noexcept {
        return kShardECTable;
    }
};

}  // namespace
