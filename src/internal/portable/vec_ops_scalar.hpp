#pragma once

// Portable C++20 Scalar VecOps (zero SIMD, zero STL, zero COMDAT).
// Runs on any C++20 CPU (RISC-V, PowerPC, s390x, LoongArch, WASM, non-NEON ARM, x86).

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "cheetah_compiler.hpp"
#include "split_nibble_tables.hpp"

namespace {

struct ScalarMulTable256 {
    uint8_t tab[256][256];
};

constexpr ScalarMulTable256 build_scalar_mul256() noexcept {
    ScalarMulTable256 t{};
    for (int c = 0; c < 256; ++c) {
        for (int x = 0; x < 256; ++x) {
            t.tab[c][x] = static_cast<uint8_t>(
                kSplitNibbleTbl.lo[c][x & 0x0F] ^ kSplitNibbleTbl.hi[c][(x >> 4) & 0x0F]);
        }
    }
    return t;
}

static constexpr ScalarMulTable256 kScalarMul = build_scalar_mul256();

struct ScalarOps {
    static constexpr const char* kName = "Scalar";
    static constexpr bool kHasSimdProjectDot = false;
    static constexpr bool kHasSimdEvalPolyGf8 = false;
    static constexpr bool kHasSimdBary32 = false;
    static constexpr bool kHasSimdDeinterleave = false;
    static constexpr bool kHasSimdGf16Matmul = false;
    static constexpr bool kHasSimdFwht65535 = false;
    static constexpr bool kHasSimdEvalLocatorGf8 = false;
    static constexpr bool kHasSimdGf8R8 = false;
    static constexpr bool kHasSimdTower32Fused = false;

    static void sfence() noexcept {}

    static void xor_buf(uint8_t* __restrict dst,
                        const uint8_t* __restrict src,
                        size_t nbytes) noexcept {
        size_t i = 0;
        for (; i + 8u <= nbytes; i += 8u) {
            uint64_t a, b;
            std::memcpy(&a, dst + i, 8u);
            std::memcpy(&b, src + i, 8u);
            a ^= b;
            std::memcpy(dst + i, &a, 8u);
        }
        for (; i < nbytes; ++i) {
            dst[i] = static_cast<uint8_t>(dst[i] ^ src[i]);
        }
    }

    static void scale_buf(uint8_t* dst,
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
        const uint8_t* tbl = kScalarMul.tab[c];
        for (size_t i = 0; i < nbytes; ++i) {
            dst[i] = tbl[src[i]];
        }
    }

    static void scale_xor_buf(uint8_t* __restrict dst,
                              const uint8_t* __restrict src,
                              size_t nbytes,
                              uint8_t c) noexcept {
        if (c == 0u) return;
        if (c == 1u) {
            xor_buf(dst, src, nbytes);
            return;
        }
        const uint8_t* tbl = kScalarMul.tab[c];
        for (size_t i = 0; i < nbytes; ++i) {
            dst[i] = static_cast<uint8_t>(dst[i] ^ tbl[src[i]]);
        }
    }

    static void affine_inplace(uint8_t* __restrict buf,
                               uint64_t mat,
                               size_t nbytes) noexcept {
        if (mat == 0x0102040810204080ULL) return;
        uint8_t lo[16], hi[16];
        build_affine_nibble_tables(mat, lo, hi);
        uint8_t full[256];
        for (int x = 0; x < 256; ++x) {
            full[x] = static_cast<uint8_t>(lo[x & 0x0F] ^ hi[(x >> 4) & 0x0F]);
        }
        for (size_t i = 0; i < nbytes; ++i) {
            buf[i] = full[buf[i]];
        }
    }

    static void gf8_r2_fwd(uint8_t* __restrict x,
                           uint8_t* __restrict y,
                           size_t nbytes,
                           uint8_t w) noexcept {
        if (w == 0u) {
            xor_buf(y, x, nbytes);
            return;
        }
        if (w == 1u) {
            size_t i = 0;
            for (; i + 8u <= nbytes; i += 8u) {
                uint64_t a, b;
                std::memcpy(&a, x + i, 8u);
                std::memcpy(&b, y + i, 8u);
                const uint64_t nx = a ^ b;
                std::memcpy(x + i, &nx, 8u);
                std::memcpy(y + i, &a, 8u);
            }
            for (; i < nbytes; ++i) {
                const uint8_t a = x[i];
                x[i] = static_cast<uint8_t>(a ^ y[i]);
                y[i] = a;
            }
            return;
        }
        const uint8_t* tbl = kScalarMul.tab[w];
        for (size_t i = 0; i < nbytes; ++i) {
            const uint8_t a = x[i];
            const uint8_t b = y[i];
            const uint8_t nx = static_cast<uint8_t>(a ^ tbl[b]);
            x[i] = nx;
            y[i] = static_cast<uint8_t>(nx ^ b);
        }
    }

    static void gf8_r2_inv(uint8_t* __restrict x,
                           uint8_t* __restrict y,
                           size_t nbytes,
                           uint8_t w) noexcept {
        if (w == 0u) {
            xor_buf(y, x, nbytes);
            return;
        }
        if (w == 1u) {
            size_t i = 0;
            for (; i + 8u <= nbytes; i += 8u) {
                uint64_t a, b;
                std::memcpy(&a, x + i, 8u);
                std::memcpy(&b, y + i, 8u);
                const uint64_t ny = a ^ b;
                std::memcpy(x + i, &b, 8u);
                std::memcpy(y + i, &ny, 8u);
            }
            for (; i < nbytes; ++i) {
                const uint8_t a = x[i];
                const uint8_t b = y[i];
                x[i] = b;
                y[i] = static_cast<uint8_t>(a ^ b);
            }
            return;
        }
        const uint8_t* tbl = kScalarMul.tab[w];
        for (size_t i = 0; i < nbytes; ++i) {
            const uint8_t a = x[i];
            const uint8_t ny = static_cast<uint8_t>(a ^ y[i]);
            y[i] = ny;
            x[i] = static_cast<uint8_t>(a ^ tbl[ny]);
        }
    }

    CHEETAH_NOINLINE_NOVEC static void gf8_r4_fwd(uint8_t* __restrict p0,
                           uint8_t* __restrict p1,
                           uint8_t* __restrict p2,
                           uint8_t* __restrict p3,
                           size_t nbytes,
                           uint8_t tw02,
                           uint8_t tw01,
                           uint8_t tw23) noexcept {
        const uint8_t* t02 = kScalarMul.tab[tw02];
        const uint8_t* t01 = kScalarMul.tab[tw01];
        const uint8_t* t23 = kScalarMul.tab[tw23];
        for (size_t i = 0; i < nbytes; ++i) {
            uint8_t a0 = p0[i];
            uint8_t a1 = p1[i];
            uint8_t a2 = p2[i];
            uint8_t a3 = p3[i];
            if (tw02 != 0u) {
                a0 = static_cast<uint8_t>(a0 ^ t02[a2]);
                a1 = static_cast<uint8_t>(a1 ^ t02[a3]);
            }
            a2 = static_cast<uint8_t>(a2 ^ a0);
            a3 = static_cast<uint8_t>(a3 ^ a1);
            if (tw01 != 0u) a0 = static_cast<uint8_t>(a0 ^ t01[a1]);
            a1 = static_cast<uint8_t>(a1 ^ a0);
            if (tw23 != 0u) a2 = static_cast<uint8_t>(a2 ^ t23[a3]);
            a3 = static_cast<uint8_t>(a3 ^ a2);
            p0[i] = a0;
            p1[i] = a1;
            p2[i] = a2;
            p3[i] = a3;
        }
    }

    CHEETAH_NOINLINE_NOVEC static void gf8_r4_inv(uint8_t* __restrict p0,
                           uint8_t* __restrict p1,
                           uint8_t* __restrict p2,
                           uint8_t* __restrict p3,
                           size_t nbytes,
                           uint8_t tw02,
                           uint8_t tw01,
                           uint8_t tw23) noexcept {
        const uint8_t* t02 = kScalarMul.tab[tw02];
        const uint8_t* t01 = kScalarMul.tab[tw01];
        const uint8_t* t23 = kScalarMul.tab[tw23];
        for (size_t i = 0; i < nbytes; ++i) {
            uint8_t a0 = p0[i];
            uint8_t a1 = p1[i];
            uint8_t a2 = p2[i];
            uint8_t a3 = p3[i];
            a1 = static_cast<uint8_t>(a1 ^ a0);
            if (tw01 != 0u) a0 = static_cast<uint8_t>(a0 ^ t01[a1]);
            a3 = static_cast<uint8_t>(a3 ^ a2);
            if (tw23 != 0u) a2 = static_cast<uint8_t>(a2 ^ t23[a3]);
            a2 = static_cast<uint8_t>(a2 ^ a0);
            a3 = static_cast<uint8_t>(a3 ^ a1);
            if (tw02 != 0u) {
                a0 = static_cast<uint8_t>(a0 ^ t02[a2]);
                a1 = static_cast<uint8_t>(a1 ^ t02[a3]);
            }
            p0[i] = a0;
            p1[i] = a1;
            p2[i] = a2;
            p3[i] = a3;
        }
    }

    static void gf8_r4_fwd_batch(uint8_t* base, uint32_t quarter,
                                 size_t row_stride, size_t nbytes,
                                 uint8_t tw02, uint8_t tw01, uint8_t tw23) noexcept {
        const size_t q_step = static_cast<size_t>(quarter) * row_stride;
        for (uint32_t r = 0u; r < quarter; ++r) {
            uint8_t* p0 = base + static_cast<size_t>(r) * row_stride;
            gf8_r4_fwd(p0, p0 + q_step, p0 + 2u * q_step, p0 + 3u * q_step,
                       nbytes, tw02, tw01, tw23);
        }
    }

    static void gf8_r4_inv_batch(uint8_t* base, uint32_t quarter,
                                 size_t row_stride, size_t nbytes,
                                 uint8_t tw02, uint8_t tw01, uint8_t tw23) noexcept {
        const size_t q_step = static_cast<size_t>(quarter) * row_stride;
        for (uint32_t r = 0u; r < quarter; ++r) {
            uint8_t* p0 = base + static_cast<size_t>(r) * row_stride;
            gf8_r4_inv(p0, p0 + q_step, p0 + 2u * q_step, p0 + 3u * q_step,
                       nbytes, tw02, tw01, tw23);
        }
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
        const uint32_t j_start = col0_is_ones ? 1u : 0u;
        for (uint32_t r = 0; r < num_dst; ++r) {
            uint8_t* dst = dsts[r] + offset;
            const uint8_t* mrow = row_major_mat + static_cast<size_t>(r) * num_src;
            if (col0_is_ones) {
                std::memcpy(dst, srcs[0] + offset, len);
            } else {
                std::memset(dst, 0, len);
            }
            if (row0_is_ones && r == 0u) {
                for (uint32_t j = j_start; j < num_src; ++j) {
                    xor_buf(dst, srcs[j] + offset, len);
                }
            } else {
                for (uint32_t j = j_start; j < num_src; ++j) {
                    scale_xor_buf(dst, srcs[j] + offset, len, mrow[j]);
                }
            }
        }
    }

    CHEETAH_NOINLINE_NOVEC static void tower_scale_planar_general(uint8_t* dst, const uint8_t* src,
                                                                  uint8_t k0, uint8_t k1, uint8_t k2,
                                                                  size_t bytes) noexcept {
        const uint8_t* t0 = kScalarMul.tab[k0];
        const uint8_t* t1 = kScalarMul.tab[k1];
        const uint8_t* t2 = kScalarMul.tab[k2];
        for (size_t off = 0; off + 64u <= bytes; off += 64u) {
            const uint8_t* a0 = src + off;
            const uint8_t* a1 = src + off + 32u;
            uint8_t* d0 = dst + off;
            uint8_t* d1 = dst + off + 32u;
            for (size_t j = 0; j < 32u; ++j) {
                const uint8_t x0 = a0[j];
                const uint8_t x1 = a1[j];
                const uint8_t p0 = t0[x0];
                d0[j] = static_cast<uint8_t>(p0 ^ t1[x1]);
                d1[j] = static_cast<uint8_t>(p0 ^ t2[static_cast<uint8_t>(x0 ^ x1)]);
            }
        }
    }

    CHEETAH_NOINLINE_NOVEC static void tower_scale_xor_planar_general(uint8_t* __restrict dst,
                                                                      const uint8_t* __restrict src,
                                                                      uint8_t k0, uint8_t k1, uint8_t k2,
                                                                      size_t bytes) noexcept {
        const uint8_t* t0 = kScalarMul.tab[k0];
        const uint8_t* t1 = kScalarMul.tab[k1];
        const uint8_t* t2 = kScalarMul.tab[k2];
        for (size_t off = 0; off + 64u <= bytes; off += 64u) {
            const uint8_t* a0 = src + off;
            const uint8_t* a1 = src + off + 32u;
            uint8_t* d0 = dst + off;
            uint8_t* d1 = dst + off + 32u;
            for (size_t j = 0; j < 32u; ++j) {
                const uint8_t x0 = a0[j];
                const uint8_t x1 = a1[j];
                const uint8_t p0 = t0[x0];
                d0[j] = static_cast<uint8_t>(d0[j] ^ p0 ^ t1[x1]);
                d1[j] = static_cast<uint8_t>(d1[j] ^ p0 ^ t2[static_cast<uint8_t>(x0 ^ x1)]);
            }
        }
    }

    CHEETAH_NOINLINE_NOVEC static void tower_r2_fwd_planar_general(uint8_t* __restrict x,
                                            uint8_t* __restrict y,
                                            uint8_t k0, uint8_t k1, uint8_t k2,
                                            size_t bytes) noexcept {
        const uint8_t* t0 = kScalarMul.tab[k0];
        const uint8_t* t1 = kScalarMul.tab[k1];
        const uint8_t* t2 = kScalarMul.tab[k2];
        for (size_t off = 0; off + 64u <= bytes; off += 64u) {
            uint8_t* x0 = x + off;
            uint8_t* x1 = x + off + 32u;
            uint8_t* y0 = y + off;
            uint8_t* y1 = y + off + 32u;
            for (size_t j = 0; j < 32u; ++j) {
                const uint8_t b0 = y0[j];
                const uint8_t b1 = y1[j];
                const uint8_t p0 = t0[b0];
                const uint8_t nx0 = static_cast<uint8_t>(x0[j] ^ p0 ^ t1[b1]);
                const uint8_t nx1 = static_cast<uint8_t>(x1[j] ^ p0 ^ t2[static_cast<uint8_t>(b0 ^ b1)]);
                x0[j] = nx0;
                x1[j] = nx1;
                y0[j] = static_cast<uint8_t>(nx0 ^ b0);
                y1[j] = static_cast<uint8_t>(nx1 ^ b1);
            }
        }
    }

    CHEETAH_NOINLINE_NOVEC static void tower_r2_inv_planar_general(uint8_t* __restrict x,
                                            uint8_t* __restrict y,
                                            uint8_t k0, uint8_t k1, uint8_t k2,
                                            size_t bytes) noexcept {
        const uint8_t* t0 = kScalarMul.tab[k0];
        const uint8_t* t1 = kScalarMul.tab[k1];
        const uint8_t* t2 = kScalarMul.tab[k2];
        for (size_t off = 0; off + 64u <= bytes; off += 64u) {
            uint8_t* x0 = x + off;
            uint8_t* x1 = x + off + 32u;
            uint8_t* y0 = y + off;
            uint8_t* y1 = y + off + 32u;
            for (size_t j = 0; j < 32u; ++j) {
                const uint8_t a0 = x0[j];
                const uint8_t a1 = x1[j];
                const uint8_t ny0 = static_cast<uint8_t>(a0 ^ y0[j]);
                const uint8_t ny1 = static_cast<uint8_t>(a1 ^ y1[j]);
                y0[j] = ny0;
                y1[j] = ny1;
                const uint8_t p0 = t0[ny0];
                x0[j] = static_cast<uint8_t>(a0 ^ p0 ^ t1[ny1]);
                x1[j] = static_cast<uint8_t>(a1 ^ p0 ^ t2[static_cast<uint8_t>(ny0 ^ ny1)]);
            }
        }
    }

    static void tower_r2_fwd_2pair_planar_general(uint8_t* __restrict x0,
                                                  uint8_t* __restrict y0,
                                                  uint8_t* __restrict x1,
                                                  uint8_t* __restrict y1,
                                                  uint8_t k0, uint8_t k1, uint8_t k2,
                                                  size_t bytes) noexcept {
        tower_r2_fwd_planar_general(x0, y0, k0, k1, k2, bytes);
        tower_r2_fwd_planar_general(x1, y1, k0, k1, k2, bytes);
    }

    static void tower_r2_inv_2pair_planar_general(uint8_t* __restrict x0,
                                                  uint8_t* __restrict y0,
                                                  uint8_t* __restrict x1,
                                                  uint8_t* __restrict y1,
                                                  uint8_t k0, uint8_t k1, uint8_t k2,
                                                  size_t bytes) noexcept {
        tower_r2_inv_planar_general(x0, y0, k0, k1, k2, bytes);
        tower_r2_inv_planar_general(x1, y1, k0, k1, k2, bytes);
    }

    static void tower_r2_fwd_planar_general_batch(uint8_t* base, uint32_t count,
                                                  size_t row_stride, size_t pair_step,
                                                  uint8_t k0, uint8_t k1, uint8_t k2,
                                                  size_t bytes) noexcept {
        for (uint32_t r = 0u; r < count; ++r) {
            uint8_t* x = base + static_cast<size_t>(r) * row_stride;
            tower_r2_fwd_planar_general(x, x + pair_step, k0, k1, k2, bytes);
        }
    }

    static void tower_r2_inv_planar_general_batch(uint8_t* base, uint32_t count,
                                                  size_t row_stride, size_t pair_step,
                                                  uint8_t k0, uint8_t k1, uint8_t k2,
                                                  size_t bytes) noexcept {
        for (uint32_t r = 0u; r < count; ++r) {
            uint8_t* x = base + static_cast<size_t>(r) * row_stride;
            tower_r2_inv_planar_general(x, x + pair_step, k0, k1, k2, bytes);
        }
    }

    static void tower_r2_fwd_2batch_planar_general(uint8_t* base0, uint8_t* base1,
                                                   uint32_t count, size_t row_stride,
                                                   size_t pair_step,
                                                   uint8_t k0, uint8_t k1, uint8_t k2,
                                                   size_t bytes) noexcept {
        tower_r2_fwd_planar_general_batch(base0, count, row_stride, pair_step, k0, k1, k2, bytes);
        tower_r2_fwd_planar_general_batch(base1, count, row_stride, pair_step, k0, k1, k2, bytes);
    }

    static void tower_r2_inv_2batch_planar_general(uint8_t* base0, uint8_t* base1,
                                                   uint32_t count, size_t row_stride,
                                                   size_t pair_step,
                                                   uint8_t k0, uint8_t k1, uint8_t k2,
                                                   size_t bytes) noexcept {
        tower_r2_inv_planar_general_batch(base0, count, row_stride, pair_step, k0, k1, k2, bytes);
        tower_r2_inv_planar_general_batch(base1, count, row_stride, pair_step, k0, k1, k2, bytes);
    }

    static uint8_t or_reduce(const uint8_t* __restrict buf, size_t nbytes) noexcept {
        uint64_t acc = 0u;
        size_t i = 0u;
        for (; i + 8u <= nbytes; i += 8u) {
            uint64_t v;
            std::memcpy(&v, buf + i, 8u);
            acc |= v;
        }
        acc |= (acc >> 32u);
        acc |= (acc >> 16u);
        acc |= (acc >> 8u);
        uint8_t out = static_cast<uint8_t>(acc & 0xFFu);
        for (; i < nbytes; ++i) out = static_cast<uint8_t>(out | buf[i]);
        return out;
    }

    static uint8_t xor_and_or_reduce(uint8_t* __restrict dst,
                                     const uint8_t* __restrict src,
                                     size_t nbytes) noexcept {
        if (src == nullptr) return or_reduce(dst, nbytes);
        uint64_t acc = 0u;
        size_t i = 0u;
        for (; i + 8u <= nbytes; i += 8u) {
            uint64_t a, b;
            std::memcpy(&a, dst + i, 8u);
            std::memcpy(&b, src + i, 8u);
            a ^= b;
            std::memcpy(dst + i, &a, 8u);
            acc |= a;
        }
        acc |= (acc >> 32u);
        acc |= (acc >> 16u);
        acc |= (acc >> 8u);
        uint8_t out = static_cast<uint8_t>(acc & 0xFFu);
        for (; i < nbytes; ++i) {
            const uint8_t r = static_cast<uint8_t>(dst[i] ^ src[i]);
            dst[i] = r;
            out = static_cast<uint8_t>(out | r);
        }
        return out;
    }

    static uint8_t xor_cmp_or_reduce(const uint8_t* __restrict a,
                                     const uint8_t* __restrict b,
                                     size_t nbytes) noexcept {
        uint64_t acc = 0u;
        size_t i = 0u;
        for (; i + 8u <= nbytes; i += 8u) {
            uint64_t va, vb;
            std::memcpy(&va, a + i, 8u);
            std::memcpy(&vb, b + i, 8u);
            acc |= (va ^ vb);
        }
        acc |= (acc >> 32u);
        acc |= (acc >> 16u);
        acc |= (acc >> 8u);
        uint8_t out = static_cast<uint8_t>(acc & 0xFFu);
        for (; i < nbytes; ++i) out = static_cast<uint8_t>(out | static_cast<uint8_t>(a[i] ^ b[i]));
        return out;
    }

    static uint32_t scale_xor_cmp_gf8(const uint8_t* src,
                                      const uint8_t* cmp,
                                      size_t nbytes,
                                      uint8_t c) noexcept {
        if (nbytes == 0u) return 0u;
        if (c == 0u) return or_reduce(cmp, nbytes);
        if (c == 1u) return xor_cmp_or_reduce(src, cmp, nbytes);
        const uint8_t* tbl = kScalarMul.tab[c];
        uint8_t out = 0u;
        for (size_t i = 0u; i < nbytes; ++i) {
            out = static_cast<uint8_t>(out | static_cast<uint8_t>(tbl[src[i]] ^ cmp[i]));
        }
        return out;
    }

    static void xor3_buf(uint8_t* __restrict dst,
                         const uint8_t* __restrict a,
                         const uint8_t* __restrict b,
                         size_t nbytes) noexcept {
        size_t i = 0u;
        for (; i + 8u <= nbytes; i += 8u) {
            uint64_t va, vb;
            std::memcpy(&va, a + i, 8u);
            std::memcpy(&vb, b + i, 8u);
            const uint64_t vr = va ^ vb;
            std::memcpy(dst + i, &vr, 8u);
        }
        for (; i < nbytes; ++i) dst[i] = static_cast<uint8_t>(a[i] ^ b[i]);
    }

    static void xor_accum_multi(uint8_t* __restrict dst,
                                const uint8_t* const* __restrict srcs,
                                uint32_t count,
                                size_t nbytes,
                                bool first_batch) noexcept {
        if (nbytes == 0u) return;
        if (count == 0u) {
            if (first_batch) std::memset(dst, 0, nbytes);
            return;
        }
        for (uint32_t j = 0u; j < count; ++j) {
            if (first_batch && j == 0u) std::memcpy(dst, srcs[0], nbytes);
            else xor_buf(dst, srcs[j], nbytes);
        }
    }
};

}  // namespace
