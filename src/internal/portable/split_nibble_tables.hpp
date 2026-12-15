#pragma once

// Zero-STL, zero-COMDAT compile-time split-nibble GF(2^8) tables over RS 0x11D.
// Placed inside an anonymous namespace so every leaf ISA TU gets private .rodata
// with ZERO weak/COMDAT symbols.

#include <cstdint>

namespace {

constexpr uint8_t sn_gf256_xtime(uint8_t x) noexcept {
    const uint8_t s = static_cast<uint8_t>(x << 1u);
    return (x & 0x80u) ? static_cast<uint8_t>(s ^ 0x1Du) : s;
}

struct SplitNibbleTables {
    alignas(64) uint8_t lo[256][16];
    alignas(64) uint8_t hi[256][16];
};

// Build split-nibble GF(2^8) tables in ~10k constexpr evaluation steps (10x under
// MSVC's default /constexpr:steps 100,000 limit) via 8 xtime shifts + 4-bit XORs.
constexpr SplitNibbleTables build_split_nibble_tables() noexcept {
    SplitNibbleTables t{};
    for (int c = 0; c < 256; ++c) {
        const uint8_t b0 = static_cast<uint8_t>(c);
        const uint8_t b1 = sn_gf256_xtime(b0);
        const uint8_t b2 = sn_gf256_xtime(b1);
        const uint8_t b3 = sn_gf256_xtime(b2);
        const uint8_t b4 = sn_gf256_xtime(b3);
        const uint8_t b5 = sn_gf256_xtime(b4);
        const uint8_t b6 = sn_gf256_xtime(b5);
        const uint8_t b7 = sn_gf256_xtime(b6);
        uint8_t* lo = t.lo[c];
        lo[0]  = 0u;
        lo[1]  = b0;
        lo[2]  = b1;
        lo[3]  = static_cast<uint8_t>(b0 ^ b1);
        lo[4]  = b2;
        lo[5]  = static_cast<uint8_t>(b2 ^ b0);
        lo[6]  = static_cast<uint8_t>(b2 ^ b1);
        lo[7]  = static_cast<uint8_t>(lo[6] ^ b0);
        lo[8]  = b3;
        lo[9]  = static_cast<uint8_t>(b3 ^ b0);
        lo[10] = static_cast<uint8_t>(b3 ^ b1);
        lo[11] = static_cast<uint8_t>(b3 ^ lo[3]);
        lo[12] = static_cast<uint8_t>(b3 ^ b2);
        lo[13] = static_cast<uint8_t>(b3 ^ lo[5]);
        lo[14] = static_cast<uint8_t>(b3 ^ lo[6]);
        lo[15] = static_cast<uint8_t>(b3 ^ lo[7]);

        uint8_t* hi = t.hi[c];
        hi[0]  = 0u;
        hi[1]  = b4;
        hi[2]  = b5;
        hi[3]  = static_cast<uint8_t>(b4 ^ b5);
        hi[4]  = b6;
        hi[5]  = static_cast<uint8_t>(b6 ^ b4);
        hi[6]  = static_cast<uint8_t>(b6 ^ b5);
        hi[7]  = static_cast<uint8_t>(hi[6] ^ b4);
        hi[8]  = b7;
        hi[9]  = static_cast<uint8_t>(b7 ^ b4);
        hi[10] = static_cast<uint8_t>(b7 ^ b5);
        hi[11] = static_cast<uint8_t>(b7 ^ hi[3]);
        hi[12] = static_cast<uint8_t>(b7 ^ b6);
        hi[13] = static_cast<uint8_t>(b7 ^ hi[5]);
        hi[14] = static_cast<uint8_t>(b7 ^ hi[6]);
        hi[15] = static_cast<uint8_t>(b7 ^ hi[7]);
    }
    return t;
}

static constexpr SplitNibbleTables kSplitNibbleTbl = build_split_nibble_tables();

// Interleaved 32B-aligned (lo[16], hi[16]) pairs: both nibble LUTs for any
// coefficient `c` always reside in the SAME single 64B cache line (zero 4 KiB
// L1d set conflict between lo[c] and hi[c], single base pointer for streaming).
struct alignas(32) NibblePair {
    uint8_t lo[16];
    uint8_t hi[16];
};

struct alignas(64) NibblePairTable {
    NibblePair entry[256];
};

constexpr NibblePairTable build_nibble_pair_table(const SplitNibbleTables& src) noexcept {
    NibblePairTable t{};
    for (int c = 0; c < 256; ++c) {
        for (int n = 0; n < 16; ++n) {
            t.entry[c].lo[n] = src.lo[c][n];
            t.entry[c].hi[n] = src.hi[c][n];
        }
    }
    return t;
}

static constexpr NibblePairTable kNibblePairTbl = build_nibble_pair_table(kSplitNibbleTbl);

static_assert((kSplitNibbleTbl.lo[0x57][0x3] ^ kSplitNibbleTbl.hi[0x57][0x8]) == 0x31u);
static_assert((kNibblePairTbl.entry[0x57].lo[0x3] ^ kNibblePairTbl.entry[0x57].hi[0x8]) == 0x31u);
static_assert((kSplitNibbleTbl.lo[0x53][0xCu] ^ kSplitNibbleTbl.hi[0x53][0x8u]) == 0x01u);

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
