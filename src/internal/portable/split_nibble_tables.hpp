#pragma once

// Zero-STL, zero-COMDAT compile-time split-nibble GF(2^8) tables over AES 0x11B.
// Placed inside an anonymous namespace so every leaf ISA TU gets private .rodata
// with ZERO weak/COMDAT symbols.

#include <cstdint>

namespace {

constexpr uint8_t sn_gf256_mul_slow(uint8_t a, uint8_t b) noexcept {
    uint8_t acc = 0;
    uint8_t cur = a;
    for (int i = 0; i < 8; ++i) {
        if ((b >> i) & 1u) acc = static_cast<uint8_t>(acc ^ cur);
        const bool hi = (cur & 0x80u) != 0u;
        cur = static_cast<uint8_t>(cur << 1);
        if (hi) cur = static_cast<uint8_t>(cur ^ 0x1Bu);
    }
    return acc;
}

struct SplitNibbleTables {
    alignas(32) uint8_t lo[256][16];
    alignas(32) uint8_t hi[256][16];
};

constexpr SplitNibbleTables build_split_nibble_tables() noexcept {
    SplitNibbleTables t{};
    for (int c = 0; c < 256; ++c) {
        for (int n = 0; n < 16; ++n) {
            t.lo[c][n] = sn_gf256_mul_slow(static_cast<uint8_t>(c), static_cast<uint8_t>(n));
            t.hi[c][n] = sn_gf256_mul_slow(static_cast<uint8_t>(c), static_cast<uint8_t>(n << 4));
        }
    }
    return t;
}

static constexpr SplitNibbleTables kSplitNibbleTbl = build_split_nibble_tables();

// Exact scalar evaluation of VGF2P8AFFINEQB(x, mat, 0) for split-nibble LUT setup.
inline uint8_t sn_affine_eval_byte(uint8_t x, uint64_t mat) noexcept {
    uint8_t out = 0;
    for (int out_bit = 0; out_bit < 8; ++out_bit) {
        const uint8_t row = static_cast<uint8_t>((mat >> (8 * (7 - out_bit))) & 0xFFu);
        uint8_t v = static_cast<uint8_t>(row & x);
        v ^= static_cast<uint8_t>(v >> 4);
        v ^= static_cast<uint8_t>(v >> 2);
        v ^= static_cast<uint8_t>(v >> 1);
        if (v & 1u) out = static_cast<uint8_t>(out | (1u << out_bit));
    }
    return out;
}

inline void build_affine_nibble_tables(uint64_t mat,
                                       uint8_t lo_out[16],
                                       uint8_t hi_out[16]) noexcept {
    for (int n = 0; n < 16; ++n) {
        lo_out[n] = sn_affine_eval_byte(static_cast<uint8_t>(n), mat);
        hi_out[n] = sn_affine_eval_byte(static_cast<uint8_t>(n << 4), mat);
    }
}

}  // namespace
