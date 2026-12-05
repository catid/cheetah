#pragma once

// Portable C++20 Scalar VecOps (zero SIMD, zero STL, zero COMDAT).
// Runs on any C++20 CPU (RISC-V, PowerPC, s390x, LoongArch, WASM, non-NEON ARM, x86).

#include <cstddef>
#include <cstdint>
#include <cstring>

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

    static void tower_scale_planar_general(uint8_t* dst, const uint8_t* src,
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

    static void tower_scale_xor_planar_general(uint8_t* __restrict dst,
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
};

}  // namespace
