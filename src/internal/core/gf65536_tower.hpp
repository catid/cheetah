#pragma once

#include <array>
#include <cassert>
#include <cstdint>
#include <vector>
#include "core/gf256.hpp"

#if defined(CHEETAH_HAS_AVX2_GFNI_INTRINSICS)
#include <immintrin.h>
#endif

namespace cheetah_core {

// ============================================================================
// Quadratic Tower GF(2^16) = GF(2^8)[u] / (u^2 + u + alpha)
// where GF(2^8) = F_2[x]/(x^8 + x^4 + x^3 + x^2 + 1) (0x11D) and
// Tr_{GF(2^8)/F_2}(alpha) = 1 (128 valid choices of alpha).
//
// Packed uint16_t layout: a = a0 + a1*u  <->  uint16_t(a0) | (uint16_t(a1) << 8).
// Base subfield GF(2^8) embeds as a1 == 0 (values 0x0000 .. 0x00FF).
// ============================================================================

inline constexpr uint8_t kDefaultTowerAlpha = 0x20;  // x^5: unique power-of-2 alpha with Tr(alpha) == 1 in 0x11D

static inline constexpr bool gf65536_is_valid_alpha(uint8_t alpha) noexcept {
    return gf256_trace(alpha) == 1u;
}

constexpr std::array<uint8_t, 128> gf65536_valid_alphas() noexcept {
    std::array<uint8_t, 128> out{};
    size_t idx = 0;
    for (uint16_t a = 0; a < 256; ++a) {
        if (gf256_trace(static_cast<uint8_t>(a)) == 1u) {
            out[idx++] = static_cast<uint8_t>(a);
        }
    }
    return out;
}

inline constexpr std::array<uint8_t, 128> kValidTowerAlphas = gf65536_valid_alphas();
static_assert(gf65536_is_valid_alpha(kDefaultTowerAlpha));
static_assert(kValidTowerAlphas[0] != 0 && kValidTowerAlphas[127] != 0);

static inline constexpr uint16_t tower_pack(uint8_t a0, uint8_t a1) noexcept {
    return static_cast<uint16_t>(a0) | (static_cast<uint16_t>(a1) << 8);
}

static inline constexpr uint8_t tower_lo(uint16_t a) noexcept {
    return static_cast<uint8_t>(a & 0xFFu);
}

static inline constexpr uint8_t tower_hi(uint16_t a) noexcept {
    return static_cast<uint8_t>(a >> 8);
}

static inline constexpr uint16_t tower_add(uint16_t a, uint16_t b) noexcept {
    return static_cast<uint16_t>(a ^ b);
}

static inline constexpr uint16_t tower_sub(uint16_t a, uint16_t b) noexcept {
    return static_cast<uint16_t>(a ^ b);
}

// 1-XOR Frobenius endomorphism phi_8(a) = a^{2^8}.
// Since u^{2^8} = u + Tr_{GF(2^8)/F_2}(alpha) = u + 1 for EVERY valid alpha:
//   phi_8(a0 + a1*u) = (a0 ^ a1) + a1*u.
static inline constexpr uint16_t tower_frobenius(uint16_t a) noexcept {
    const uint8_t a0 = tower_lo(a);
    const uint8_t a1 = tower_hi(a);
    return tower_pack(static_cast<uint8_t>(a0 ^ a1), a1);
}

static inline constexpr bool tower_is_subfield(uint16_t a) noexcept {
    return tower_hi(a) == 0;
}

static inline constexpr bool tower_is_conjugate_pair(uint16_t a, uint16_t b) noexcept {
    return a != b && tower_frobenius(a) == b;
}

// Canonical representative of the Frobenius orbit {a, phi_8(a)}.
static inline constexpr uint16_t tower_canonical_orbit_rep(uint16_t a) noexcept {
    const uint16_t c = tower_frobenius(a);
    return (a < c) ? a : c;
}

// Relative trace Tr_{GF(2^16)/GF(2^8)}(a) = a + phi_8(a) = a1.
static inline constexpr uint8_t tower_trace_rel(uint16_t a) noexcept {
    return tower_hi(a);
}

// Absolute trace Tr_{GF(2^16)/F_2}(a) = Tr_{GF(2^8)/F_2}(a1).
static inline constexpr uint8_t tower_trace_abs(uint16_t a) noexcept {
    return gf256_trace(tower_hi(a));
}

// Relative norm N_{GF(2^16)/GF(2^8)}(a) = a * phi_8(a) = a0*(a0^a1) ^ alpha*a1^2 in GF(2^8).
static inline constexpr uint8_t tower_norm(uint16_t a, uint8_t alpha) noexcept {
    const uint8_t a0 = tower_lo(a);
    const uint8_t a1 = tower_hi(a);
    const uint8_t t0 = gf256_mul(a0, static_cast<uint8_t>(a0 ^ a1));
    const uint8_t t1 = gf256_mul(alpha, gf256_square(a1));
    return static_cast<uint8_t>(t0 ^ t1);
}

// Exact scalar multiplication modulo u^2 + u + alpha:
//   (a0 + a1*u)(b0 + b1*u) = (a0*b0 ^ alpha*a1*b1) + (a0*b1 ^ a1*b0 ^ a1*b1)*u.
static inline constexpr uint16_t tower_mul(uint16_t a, uint16_t b, uint8_t alpha) noexcept {
    const uint8_t a0 = tower_lo(a);
    const uint8_t a1 = tower_hi(a);
    const uint8_t b0 = tower_lo(b);
    const uint8_t b1 = tower_hi(b);
    const uint8_t p0 = gf256_mul(a0, b0);
    const uint8_t a1b1 = gf256_mul(a1, b1);
    const uint8_t p1 = gf256_mul(alpha, a1b1);
    const uint8_t p2 = gf256_mul(static_cast<uint8_t>(a0 ^ a1), static_cast<uint8_t>(b0 ^ b1));
    return tower_pack(static_cast<uint8_t>(p0 ^ p1), static_cast<uint8_t>(p0 ^ p2));
}

static inline constexpr uint16_t tower_square(uint16_t a, uint8_t alpha) noexcept {
    const uint8_t a0 = tower_lo(a);
    const uint8_t a1 = tower_hi(a);
    const uint8_t a0_sq = gf256_square(a0);
    const uint8_t a1_sq = gf256_square(a1);
    return tower_pack(static_cast<uint8_t>(a0_sq ^ gf256_mul(alpha, a1_sq)), a1_sq);
}

// Exact inverse: a^{-1} = phi_8(a) / N(a). Returns 0 if a == 0.
static inline constexpr uint16_t tower_inv(uint16_t a, uint8_t alpha) noexcept {
    if (a == 0) {
        return 0;
    }
    const uint8_t n = tower_norm(a, alpha);
    const uint8_t inv_n = gf256_inv(n);
    const uint8_t a0 = tower_lo(a);
    const uint8_t a1 = tower_hi(a);
    return tower_pack(gf256_mul(static_cast<uint8_t>(a0 ^ a1), inv_n),
                      gf256_mul(a1, inv_n));
}

static inline constexpr uint16_t tower_div(uint16_t a, uint16_t b, uint8_t alpha) noexcept {
    assert(b != 0 && "GF(2^16) division by zero");
    if (a == 0 || b == 0) {
        return 0;
    }
    return tower_mul(a, tower_inv(b, alpha), alpha);
}

static inline constexpr uint16_t tower_pow(uint16_t base, uint32_t exp, uint8_t alpha) noexcept {
    if (exp == 0) {
        return 1;
    }
    if (base == 0) {
        return 0;
    }
    exp %= 65535u;
    uint16_t result = 1;
    uint16_t cur = base;
    while (exp > 0) {
        if (exp & 1u) {
            result = tower_mul(result, cur, alpha);
        }
        cur = tower_square(cur, alpha);
        exp >>= 1;
    }
    return result;
}

// ============================================================================
// Pre-folded 3-vgf2p8mulb constant twiddle & sparse loci classification.
//
// For constant twiddle w = w0 + w1*u and tower parameter alpha (Tr(alpha)=1):
//   k0 = w0
//   k1 = gf256_mul(alpha, w1)
//   k2 = w0 ^ w1
// Then for any a = a0 + a1*u:
//   p0 = a0 * k0
//   p1 = a1 * k1
//   p2 = (a0 ^ a1) * k2
//   c0 = p0 ^ p1
//   c1 = p0 ^ p2
//
// Because Tr(alpha) = 1 implies alpha not in {0, 1}, we have alpha^{-1} != 1,
// so w1 == 1 and k1 == 1 are mutually exclusive. We cover all 12 core kinds
// plus the 3 single-element double-unit corners (DiagonalUnitK1, UnitK0K1,
// UnitK1K2) where two of {k0, k1, k2} collapse to 0 or 1, saving an extra mul.
// ============================================================================

enum class TwiddleKind : uint8_t {
    Zero = 0,          // w0 == 0, w1 == 0                       -> 0 mul, 0 xor
    One,               // w0 == 1, w1 == 0                       -> 0 mul, 0 xor
    Subfield,          // w1 == 0, w0 not in {0,1}               -> 2 mul, 0 xor
    ImaginaryUnitW1,   // w0 == 0, w1 == 1 (k2 == 1)             -> 1 mul, 1 xor
    ImaginaryUnitK1,   // w0 == 0, k1 == 1 (w1 == alpha^-1)      -> 1 mul, 1 xor
    Imaginary,         // w0 == 0, general w1                    -> 2 mul, 1 xor
    DiagonalUnit,      // w0 == w1 == 1 (k2 == 0, k0 == 1)       -> 1 mul, 1 xor
    DiagonalUnitK1,    // w0 == w1 == alpha^-1 (k2 == 0, k1 ==1) -> 1 mul, 1 xor
    Diagonal,          // w0 == w1, general (k2 == 0)            -> 2 mul, 1 xor
    UnitK0K1,          // k0 == 1, k1 == 1                       -> 1 mul, 2 xor
    UnitK1K2,          // k1 == 1, k2 == 1                       -> 1 mul, 2 xor
    UnitK0,            // k0 == 1 (general)                      -> 2 mul, 3 xor
    UnitK1,            // k1 == 1 (general)                      -> 2 mul, 3 xor
    UnitK2,            // k2 == 1 (general)                      -> 2 mul, 3 xor
    General            // all other w                            -> 3 mul, 3 xor
};

struct TowerTwiddle {
    uint8_t k0 = 0;
    uint8_t k1 = 0;
    uint8_t k2 = 0;
    TwiddleKind kind = TwiddleKind::Zero;
};

static inline constexpr TwiddleKind classify_tower_twiddle(uint8_t w0, uint8_t w1, uint8_t k1) noexcept {
    const uint8_t k0 = w0;
    const uint8_t k2 = static_cast<uint8_t>(w0 ^ w1);
    if (w1 == 0) {
        if (w0 == 0) return TwiddleKind::Zero;
        if (w0 == 1) return TwiddleKind::One;
        return TwiddleKind::Subfield;
    }
    if (w0 == 0) {
        if (w1 == 1) return TwiddleKind::ImaginaryUnitW1;
        if (k1 == 1) return TwiddleKind::ImaginaryUnitK1;
        return TwiddleKind::Imaginary;
    }
    if (k2 == 0) {  // w0 == w1 != 0
        if (k0 == 1) return TwiddleKind::DiagonalUnit;
        if (k1 == 1) return TwiddleKind::DiagonalUnitK1;
        return TwiddleKind::Diagonal;
    }
    if (k1 == 1) {
        if (k0 == 1) return TwiddleKind::UnitK0K1;
        if (k2 == 1) return TwiddleKind::UnitK1K2;
        return TwiddleKind::UnitK1;
    }
    if (k0 == 1) return TwiddleKind::UnitK0;
    if (k2 == 1) return TwiddleKind::UnitK2;
    return TwiddleKind::General;
}

static inline constexpr TowerTwiddle make_tower_twiddle(uint8_t w0, uint8_t w1, uint8_t alpha) noexcept {
    assert(gf65536_is_valid_alpha(alpha) && "Tower alpha must satisfy Tr(alpha) == 1");
    const uint8_t k0 = w0;
    const uint8_t k1 = gf256_mul(alpha, w1);
    const uint8_t k2 = static_cast<uint8_t>(w0 ^ w1);
    return TowerTwiddle{k0, k1, k2, classify_tower_twiddle(w0, w1, k1)};
}

static inline constexpr TowerTwiddle make_tower_twiddle(uint16_t w, uint8_t alpha) noexcept {
    return make_tower_twiddle(tower_lo(w), tower_hi(w), alpha);
}

constexpr uint8_t twiddle_mul_cost(TwiddleKind kind) noexcept {
    switch (kind) {
        case TwiddleKind::Zero:
        case TwiddleKind::One:
            return 0;
        case TwiddleKind::ImaginaryUnitW1:
        case TwiddleKind::ImaginaryUnitK1:
        case TwiddleKind::DiagonalUnit:
        case TwiddleKind::DiagonalUnitK1:
        case TwiddleKind::UnitK0K1:
        case TwiddleKind::UnitK1K2:
            return 1;
        case TwiddleKind::Subfield:
        case TwiddleKind::Imaginary:
        case TwiddleKind::Diagonal:
        case TwiddleKind::UnitK0:
        case TwiddleKind::UnitK1:
        case TwiddleKind::UnitK2:
            return 2;
        case TwiddleKind::General:
            return 3;
    }
    return 3;
}

constexpr uint8_t twiddle_xor_cost(TwiddleKind kind) noexcept {
    switch (kind) {
        case TwiddleKind::Zero:
        case TwiddleKind::One:
        case TwiddleKind::Subfield:
            return 0;
        case TwiddleKind::ImaginaryUnitW1:
        case TwiddleKind::ImaginaryUnitK1:
        case TwiddleKind::Imaginary:
        case TwiddleKind::DiagonalUnit:
        case TwiddleKind::DiagonalUnitK1:
        case TwiddleKind::Diagonal:
            return 1;
        case TwiddleKind::UnitK0K1:
        case TwiddleKind::UnitK1K2:
            return 2;
        case TwiddleKind::UnitK0:
        case TwiddleKind::UnitK1:
        case TwiddleKind::UnitK2:
        case TwiddleKind::General:
            return 3;
    }
    return 3;
}

// Exact scalar evaluation of a pre-folded TowerTwiddle via its specialized path.
static inline constexpr uint16_t tower_mul_twiddle_scalar(uint16_t a, const TowerTwiddle& tw) noexcept {
    const uint8_t a0 = tower_lo(a);
    const uint8_t a1 = tower_hi(a);
    switch (tw.kind) {
        case TwiddleKind::Zero:
            return 0;
        case TwiddleKind::One:
            return a;
        case TwiddleKind::Subfield:
            return tower_pack(gf256_mul(a0, tw.k0), gf256_mul(a1, tw.k0));
        case TwiddleKind::ImaginaryUnitW1:
            return tower_pack(gf256_mul(a1, tw.k1), static_cast<uint8_t>(a0 ^ a1));
        case TwiddleKind::ImaginaryUnitK1:
            return tower_pack(a1, gf256_mul(static_cast<uint8_t>(a0 ^ a1), tw.k2));
        case TwiddleKind::Imaginary:
            return tower_pack(gf256_mul(a1, tw.k1),
                              gf256_mul(static_cast<uint8_t>(a0 ^ a1), tw.k2));
        case TwiddleKind::DiagonalUnit:
            return tower_pack(static_cast<uint8_t>(a0 ^ gf256_mul(a1, tw.k1)), a0);
        case TwiddleKind::DiagonalUnitK1: {
            const uint8_t p0 = gf256_mul(a0, tw.k0);
            return tower_pack(static_cast<uint8_t>(p0 ^ a1), p0);
        }
        case TwiddleKind::Diagonal: {
            const uint8_t p0 = gf256_mul(a0, tw.k0);
            return tower_pack(static_cast<uint8_t>(p0 ^ gf256_mul(a1, tw.k1)), p0);
        }
        case TwiddleKind::UnitK0K1: {
            const uint8_t s = static_cast<uint8_t>(a0 ^ a1);
            return tower_pack(s, static_cast<uint8_t>(a0 ^ gf256_mul(s, tw.k2)));
        }
        case TwiddleKind::UnitK1K2: {
            const uint8_t p0 = gf256_mul(a0, tw.k0);
            const uint8_t c0 = static_cast<uint8_t>(p0 ^ a1);
            return tower_pack(c0, static_cast<uint8_t>(c0 ^ a0));
        }
        case TwiddleKind::UnitK0: {
            const uint8_t s = static_cast<uint8_t>(a0 ^ a1);
            return tower_pack(static_cast<uint8_t>(a0 ^ gf256_mul(a1, tw.k1)),
                              static_cast<uint8_t>(a0 ^ gf256_mul(s, tw.k2)));
        }
        case TwiddleKind::UnitK1: {
            const uint8_t s = static_cast<uint8_t>(a0 ^ a1);
            const uint8_t p0 = gf256_mul(a0, tw.k0);
            return tower_pack(static_cast<uint8_t>(p0 ^ a1),
                              static_cast<uint8_t>(p0 ^ gf256_mul(s, tw.k2)));
        }
        case TwiddleKind::UnitK2: {
            const uint8_t s = static_cast<uint8_t>(a0 ^ a1);
            const uint8_t p0 = gf256_mul(a0, tw.k0);
            return tower_pack(static_cast<uint8_t>(p0 ^ gf256_mul(a1, tw.k1)),
                              static_cast<uint8_t>(p0 ^ s));
        }
        case TwiddleKind::General: {
            const uint8_t s = static_cast<uint8_t>(a0 ^ a1);
            const uint8_t p0 = gf256_mul(a0, tw.k0);
            const uint8_t p1 = gf256_mul(a1, tw.k1);
            const uint8_t p2 = gf256_mul(s, tw.k2);
            return tower_pack(static_cast<uint8_t>(p0 ^ p1), static_cast<uint8_t>(p0 ^ p2));
        }
    }
    return 0;
}

// ============================================================================
// Iterated Quadratic Tower GF(2^32) = GF(2^16)[v] / (v^2 + v + beta)
// over GF(2^16) = GF(2^8)[u] / (u^2 + u + alpha), with default:
//   alpha = 0x20 (Tr_8(alpha) = 1), beta = alpha * u = 0x2000 (Tr_{16/2}(beta) = 1).
//
// Packed uint32_t layout:
//   a = a0 + a1*u + a2*v + a3*uv = A0 + A1*v
//   where A0 = uint16_t(a & 0xFFFF), A1 = uint16_t(a >> 16).
// ============================================================================

inline constexpr uint16_t kDefaultTower32Beta = 0x2000u;  // alpha * u for alpha = 0x20

static inline constexpr uint32_t tower32_pack(uint16_t a0, uint16_t a1) noexcept {
    return static_cast<uint32_t>(a0) | (static_cast<uint32_t>(a1) << 16);
}

static inline constexpr uint32_t tower32_pack4(uint8_t a0, uint8_t a1, uint8_t a2, uint8_t a3) noexcept {
    return static_cast<uint32_t>(a0) |
           (static_cast<uint32_t>(a1) << 8) |
           (static_cast<uint32_t>(a2) << 16) |
           (static_cast<uint32_t>(a3) << 24);
}

static inline constexpr uint16_t tower32_lo16(uint32_t a) noexcept {
    return static_cast<uint16_t>(a & 0xFFFFu);
}

static inline constexpr uint16_t tower32_hi16(uint32_t a) noexcept {
    return static_cast<uint16_t>(a >> 16);
}

static inline constexpr uint32_t tower32_frobenius16(uint32_t a) noexcept {
    const uint16_t a0 = tower32_lo16(a);
    const uint16_t a1 = tower32_hi16(a);
    return tower32_pack(static_cast<uint16_t>(a0 ^ a1), a1);
}

static inline constexpr uint32_t tower32_mul(uint32_t a,
                                             uint32_t b,
                                             uint8_t alpha = kDefaultTowerAlpha,
                                             uint16_t beta = kDefaultTower32Beta) noexcept {
    const uint16_t a0 = tower32_lo16(a);
    const uint16_t a1 = tower32_hi16(a);
    const uint16_t b0 = tower32_lo16(b);
    const uint16_t b1 = tower32_hi16(b);
    const uint16_t p0 = tower_mul(a0, b0, alpha);
    const uint16_t a1b1 = tower_mul(a1, b1, alpha);
    const uint16_t p1 = tower_mul(beta, a1b1, alpha);
    const uint16_t p2 = tower_mul(static_cast<uint16_t>(a0 ^ a1),
                                  static_cast<uint16_t>(b0 ^ b1), alpha);
    return tower32_pack(static_cast<uint16_t>(p0 ^ p1), static_cast<uint16_t>(p0 ^ p2));
}

static inline constexpr uint32_t tower32_square(uint32_t a,
                                                uint8_t alpha = kDefaultTowerAlpha,
                                                uint16_t beta = kDefaultTower32Beta) noexcept {
    const uint16_t a0 = tower32_lo16(a);
    const uint16_t a1 = tower32_hi16(a);
    const uint16_t a0_sq = tower_square(a0, alpha);
    const uint16_t a1_sq = tower_square(a1, alpha);
    return tower32_pack(static_cast<uint16_t>(a0_sq ^ tower_mul(beta, a1_sq, alpha)), a1_sq);
}

[[maybe_unused]] static inline consteval bool verify_default_tower32_artin_schreier() noexcept {
    // 1. delta(0x2000) = sum_{r=0}^7 (0x2000)^{2^r} = 0x0101 = u + 1 over GF(2^8)/0x11D.
    uint16_t cur = kDefaultTower32Beta;
    uint16_t delta = 0u;
    for (int r = 0; r < 8; ++r) {
        delta = static_cast<uint16_t>(delta ^ cur);
        cur = tower_square(cur, kDefaultTowerAlpha);
    }
    if (delta != 0x0101u) return false;

    // 2. Tr_{16/2}(0x2000) = sum_{r=0}^{15} (0x2000)^{2^r} = 1 => v^2 + v + 0x2000 is irreducible.
    uint16_t tr16 = delta;
    for (int r = 8; r < 16; ++r) {
        tr16 = static_cast<uint16_t>(tr16 ^ cur);
        cur = tower_square(cur, kDefaultTowerAlpha);
    }
    if (tr16 != 0x0001u) return false;

    // 3. v^{256} = v + u + 1 = 0x00010101 and v^{65536} = v + 1 = 0x00010001.
    uint32_t v_pow = 0x00010000u;
    for (int r = 0; r < 8; ++r) v_pow = tower32_square(v_pow);
    if (v_pow != 0x00010101u) return false;
    for (int r = 8; r < 16; ++r) v_pow = tower32_square(v_pow);
    if (v_pow != 0x00010001u) return false;

    // 4. Exact 4-tuple Frobenius automorphism phi_8(z) = z^{256} across all 32 F_2 basis elements:
    //    phi_8(a0, a1, a2, a3) = (a0 ^ a1 ^ a2 ^ ((1 ^ alpha) * a3), a1 ^ a2 ^ a3, a2 ^ a3, a3).
    for (int bit = 0; bit < 32; ++bit) {
        const uint32_t z = uint32_t{1u} << bit;
        uint32_t z256 = z;
        for (int r = 0; r < 8; ++r) z256 = tower32_square(z256);
        const uint32_t phi = z256;
        const uint8_t a0 = static_cast<uint8_t>(z & 0xFFu);
        const uint8_t a1 = static_cast<uint8_t>((z >> 8) & 0xFFu);
        const uint8_t a2 = static_cast<uint8_t>((z >> 16) & 0xFFu);
        const uint8_t a3 = static_cast<uint8_t>((z >> 24) & 0xFFu);
        const uint8_t c0 = static_cast<uint8_t>(
            a0 ^ a1 ^ a2 ^ gf256_mul(static_cast<uint8_t>(1u ^ kDefaultTowerAlpha), a3));
        const uint8_t c1 = static_cast<uint8_t>(a1 ^ a2 ^ a3);
        const uint8_t c2 = static_cast<uint8_t>(a2 ^ a3);
        const uint8_t c3 = a3;
        if (phi != tower32_pack4(c0, c1, c2, c3)) return false;
    }
    return true;
}
static_assert(verify_default_tower32_artin_schreier(),
              "kDefaultTower32Beta=0x2000 must satisfy delta=u+1, Tr_{16/2}=1, v^256=v+u+1, and exact 4-tuple phi_8");

// Shared immortal lock-free per-alpha GF(2^16) multiplicative log/exp tables (F3/O7).
struct TowerLogExpTables {
    uint8_t alpha = kDefaultTowerAlpha;
    std::array<uint16_t, 65536> exp_tbl{};  // size 65536 (exp_tbl[65535] == exp_tbl[0] == 1)
    std::array<uint16_t, 65536> log_tbl{};  // size 65536 (log_tbl[0] == 0)

    CHEETAH_NOINLINE_NOVEC explicit TowerLogExpTables(uint8_t alpha_in) noexcept;
};

const TowerLogExpTables* get_shared_tower_log_exp_tables(uint8_t alpha);

static inline constexpr uint16_t tower32_norm16(uint32_t a,
                                                uint8_t alpha = kDefaultTowerAlpha,
                                                uint16_t beta = kDefaultTower32Beta) noexcept {
    const uint16_t a0 = tower32_lo16(a);
    const uint16_t a1 = tower32_hi16(a);
    const uint16_t t0 = tower_mul(a0, static_cast<uint16_t>(a0 ^ a1), alpha);
    const uint16_t t1 = tower_mul(beta, tower_square(a1, alpha), alpha);
    return static_cast<uint16_t>(t0 ^ t1);
}

static inline constexpr uint32_t tower32_inv(uint32_t a,
                                             uint8_t alpha = kDefaultTowerAlpha,
                                             uint16_t beta = kDefaultTower32Beta) noexcept {
    if (a == 0u) return 0u;
    const uint16_t n16 = tower32_norm16(a, alpha, beta);
    const uint16_t inv_n = tower_inv(n16, alpha);
    const uint16_t a0 = tower32_lo16(a);
    const uint16_t a1 = tower32_hi16(a);
    return tower32_pack(tower_mul(static_cast<uint16_t>(a0 ^ a1), inv_n, alpha),
                        tower_mul(a1, inv_n, alpha));
}

static inline constexpr uint32_t tower32_div(uint32_t a,
                                             uint32_t b,
                                             uint8_t alpha = kDefaultTowerAlpha,
                                             uint16_t beta = kDefaultTower32Beta) noexcept {
    assert(b != 0u && "GF(2^32) division by zero");
    if (a == 0u || b == 0u) return 0u;
    return tower32_mul(a, tower32_inv(b, alpha, beta), alpha, beta);
}

// 2-level pre-folded Karatsuba constant twiddle over GF(2^32) = GF(2^16)[v]/(v^2+v+beta).
// For W = W0 + W1*v:
//   m0 = make_tower_twiddle(W0, alpha)
//   m1 = make_tower_twiddle(beta * W1, alpha)
//   m2 = make_tower_twiddle(W0 ^ W1, alpha)
// For A = A0 + A1*v:
//   P0 = A0 * m0, P1 = A1 * m1, P2 = (A0 ^ A1) * m2
//   C0 = P0 ^ P1, C1 = P0 ^ P2.
enum class Twiddle32Kind : uint8_t {
    Zero = 0,       // W == 0
    One,            // W == 1
    GF256,          // W1 == 0, W0 in [2..255]
    GF65536,        // W1 == 0, W0 >= 256
    ImaginaryV,     // W0 == 0, W1 != 0  -> C0 = A1*m1, C1 = (A0^A1)*m2
    DiagonalV,      // W0 == W1 != 0     -> P0 = A0*m0, C0 = P0 ^ (A1*m1), C1 = P0
    General32       // General W0 != 0, W1 != 0, W0 != W1
};

struct Tower32Twiddle {
    TowerTwiddle m0{};
    TowerTwiddle m1{};
    TowerTwiddle m2{};
    Twiddle32Kind kind = Twiddle32Kind::Zero;
    uint8_t pad[3]{};
};

static inline constexpr Twiddle32Kind classify_tower32_twiddle(uint16_t w0, uint16_t w1) noexcept {
    if (w1 == 0u) {
        if (w0 == 0u) return Twiddle32Kind::Zero;
        if (w0 == 1u) return Twiddle32Kind::One;
        if ((w0 >> 8) == 0u) return Twiddle32Kind::GF256;
        return Twiddle32Kind::GF65536;
    }
    if (w0 == 0u) return Twiddle32Kind::ImaginaryV;
    if (w0 == w1) return Twiddle32Kind::DiagonalV;
    return Twiddle32Kind::General32;
}

static inline constexpr Tower32Twiddle make_tower32_twiddle(
    uint32_t w,
    uint8_t alpha = kDefaultTowerAlpha,
    uint16_t beta = kDefaultTower32Beta) noexcept {
    const uint16_t w0 = tower32_lo16(w);
    const uint16_t w1 = tower32_hi16(w);
    const Twiddle32Kind kind = classify_tower32_twiddle(w0, w1);
    const TowerTwiddle m0 = make_tower_twiddle(w0, alpha);
    const TowerTwiddle m1 = (w1 == 0u) ? TowerTwiddle{}
                                       : make_tower_twiddle(tower_mul(beta, w1, alpha), alpha);
    const TowerTwiddle m2 = (w1 == 0u || w0 == w1)
                                ? TowerTwiddle{}
                                : make_tower_twiddle(static_cast<uint16_t>(w0 ^ w1), alpha);
    return Tower32Twiddle{m0, m1, m2, kind, {0u, 0u, 0u}};
}

static inline constexpr uint32_t gf32_mul_const(uint32_t a, const Tower32Twiddle& tw) noexcept {
    const uint16_t a0 = tower32_lo16(a);
    const uint16_t a1 = tower32_hi16(a);
    switch (tw.kind) {
        case Twiddle32Kind::Zero:
            return 0u;
        case Twiddle32Kind::One:
            return a;
        case Twiddle32Kind::GF256:
            return tower32_pack(
                tower_pack(gf256_mul(tower_lo(a0), tw.m0.k0), gf256_mul(tower_hi(a0), tw.m0.k0)),
                tower_pack(gf256_mul(tower_lo(a1), tw.m0.k0), gf256_mul(tower_hi(a1), tw.m0.k0)));
        case Twiddle32Kind::GF65536:
            return tower32_pack(tower_mul_twiddle_scalar(a0, tw.m0),
                                tower_mul_twiddle_scalar(a1, tw.m0));
        case Twiddle32Kind::ImaginaryV: {
            const uint16_t s = static_cast<uint16_t>(a0 ^ a1);
            return tower32_pack(tower_mul_twiddle_scalar(a1, tw.m1),
                                tower_mul_twiddle_scalar(s, tw.m2));
        }
        case Twiddle32Kind::DiagonalV: {
            const uint16_t p0 = tower_mul_twiddle_scalar(a0, tw.m0);
            const uint16_t p1 = tower_mul_twiddle_scalar(a1, tw.m1);
            return tower32_pack(static_cast<uint16_t>(p0 ^ p1), p0);
        }
        case Twiddle32Kind::General32: {
            const uint16_t s = static_cast<uint16_t>(a0 ^ a1);
            const uint16_t p0 = tower_mul_twiddle_scalar(a0, tw.m0);
            const uint16_t p1 = tower_mul_twiddle_scalar(a1, tw.m1);
            const uint16_t p2 = tower_mul_twiddle_scalar(s, tw.m2);
            return tower32_pack(static_cast<uint16_t>(p0 ^ p1), static_cast<uint16_t>(p0 ^ p2));
        }
    }
    return 0u;
}

// ============================================================================
// Planar AVX2 + VEX GFNI 32-symbol (64-byte) helpers
// ============================================================================
#if defined(CHEETAH_HAS_AVX2_GFNI_INTRINSICS)

struct PlanarVec32 {
    __m256i lo;  // 32 low bytes  a0[0..31]
    __m256i hi;  // 32 high bytes a1[0..31]
};

struct TowerTwiddleVec {
    __m256i k0;
    __m256i k1;
    __m256i k2;
    TwiddleKind kind;
};

static CHEETAH_FORCE_INLINE TowerTwiddleVec tower_broadcast_twiddle(
    const TowerTwiddle& tw) noexcept {
    return TowerTwiddleVec{
        gf256_mulmat_256(tw.k0),
        gf256_mulmat_256(tw.k1),
        gf256_mulmat_256(tw.k2),
        tw.kind,
    };
}

static CHEETAH_FORCE_INLINE PlanarVec32 tower_xor_vec(PlanarVec32 a,
                                                                PlanarVec32 b) noexcept {
    return PlanarVec32{_mm256_xor_si256(a.lo, b.lo), _mm256_xor_si256(a.hi, b.hi)};
}

// 1-XOR SIMD Frobenius endomorphism phi_8(a0 + a1*u) = (a0 ^ a1) + a1*u.
static CHEETAH_FORCE_INLINE PlanarVec32 tower_frobenius_vec(PlanarVec32 a) noexcept {
    return PlanarVec32{_mm256_xor_si256(a.lo, a.hi), a.hi};
}

// General 3-vgf2p8affineqb constant twiddle multiply over 0x11D (3 muls, 3 XORs).
static CHEETAH_FORCE_INLINE PlanarVec32 tower_mul_general_vec(
    PlanarVec32 a, __m256i vk0, __m256i vk1, __m256i vk2) noexcept {
    const __m256i s = _mm256_xor_si256(a.lo, a.hi);
    const __m256i p0 = gf256_mul_m256(a.lo, vk0);
    const __m256i p1 = gf256_mul_m256(a.hi, vk1);
    const __m256i p2 = gf256_mul_m256(s, vk2);
    return PlanarVec32{_mm256_xor_si256(p0, p1), _mm256_xor_si256(p0, p2)};
}

// Dynamic planar multiplication of two arbitrary GF(2^16) vectors over 0x11D.
// valpha_mat MUST be gf256_mulmat_256(alpha).
static CHEETAH_FORCE_INLINE PlanarVec32 tower_mul_dynamic_vec(
    PlanarVec32 a, PlanarVec32 b, __m256i valpha_mat) noexcept {
    const __m256i iso = _mm256_set1_epi64x(static_cast<long long>(kPascalIso11B11D));
    const __m256i ta0 = _mm256_gf2p8affine_epi64_epi8(a.lo, iso, 0);
    const __m256i ta1 = _mm256_gf2p8affine_epi64_epi8(a.hi, iso, 0);
    const __m256i tb0 = _mm256_gf2p8affine_epi64_epi8(b.lo, iso, 0);
    const __m256i tb1 = _mm256_gf2p8affine_epi64_epi8(b.hi, iso, 0);
    const __m256i p0 = _mm256_gf2p8affine_epi64_epi8(_mm256_gf2p8mul_epi8(ta0, tb0), iso, 0);
    const __m256i a1b1 = _mm256_gf2p8affine_epi64_epi8(_mm256_gf2p8mul_epi8(ta1, tb1), iso, 0);
    const __m256i p1 = gf256_mul_m256(a1b1, valpha_mat);
    const __m256i p2 = _mm256_gf2p8affine_epi64_epi8(
        _mm256_gf2p8mul_epi8(_mm256_xor_si256(ta0, ta1), _mm256_xor_si256(tb0, tb1)), iso, 0);
    return PlanarVec32{_mm256_xor_si256(p0, p1), _mm256_xor_si256(p0, p2)};
}

// Compile-time specialized planar twiddle multiply for every TwiddleKind (0x11D).
template <TwiddleKind Kind>
static CHEETAH_FORCE_INLINE PlanarVec32 tower_mul_twiddle_vec(
    PlanarVec32 a, __m256i vk0, __m256i vk1, __m256i vk2) noexcept {
    if constexpr (Kind == TwiddleKind::Zero) {
        const __m256i z = _mm256_setzero_si256();
        return PlanarVec32{z, z};
    } else if constexpr (Kind == TwiddleKind::One) {
        return a;
    } else if constexpr (Kind == TwiddleKind::Subfield) {
        return PlanarVec32{gf256_mul_m256(a.lo, vk0), gf256_mul_m256(a.hi, vk0)};
    } else if constexpr (Kind == TwiddleKind::ImaginaryUnitW1) {
        return PlanarVec32{gf256_mul_m256(a.hi, vk1), _mm256_xor_si256(a.lo, a.hi)};
    } else if constexpr (Kind == TwiddleKind::ImaginaryUnitK1) {
        const __m256i s = _mm256_xor_si256(a.lo, a.hi);
        return PlanarVec32{a.hi, gf256_mul_m256(s, vk2)};
    } else if constexpr (Kind == TwiddleKind::Imaginary) {
        const __m256i s = _mm256_xor_si256(a.lo, a.hi);
        return PlanarVec32{gf256_mul_m256(a.hi, vk1), gf256_mul_m256(s, vk2)};
    } else if constexpr (Kind == TwiddleKind::DiagonalUnit) {
        const __m256i p1 = gf256_mul_m256(a.hi, vk1);
        return PlanarVec32{_mm256_xor_si256(a.lo, p1), a.lo};
    } else if constexpr (Kind == TwiddleKind::DiagonalUnitK1) {
        const __m256i p0 = gf256_mul_m256(a.lo, vk0);
        return PlanarVec32{_mm256_xor_si256(p0, a.hi), p0};
    } else if constexpr (Kind == TwiddleKind::Diagonal) {
        const __m256i p0 = gf256_mul_m256(a.lo, vk0);
        const __m256i p1 = gf256_mul_m256(a.hi, vk1);
        return PlanarVec32{_mm256_xor_si256(p0, p1), p0};
    } else if constexpr (Kind == TwiddleKind::UnitK0K1) {
        const __m256i s = _mm256_xor_si256(a.lo, a.hi);
        const __m256i p2 = gf256_mul_m256(s, vk2);
        return PlanarVec32{s, _mm256_xor_si256(a.lo, p2)};
    } else if constexpr (Kind == TwiddleKind::UnitK1K2) {
        const __m256i p0 = gf256_mul_m256(a.lo, vk0);
        const __m256i c0 = _mm256_xor_si256(p0, a.hi);
        return PlanarVec32{c0, _mm256_xor_si256(c0, a.lo)};
    } else if constexpr (Kind == TwiddleKind::UnitK0) {
        const __m256i s = _mm256_xor_si256(a.lo, a.hi);
        const __m256i p1 = gf256_mul_m256(a.hi, vk1);
        const __m256i p2 = gf256_mul_m256(s, vk2);
        return PlanarVec32{_mm256_xor_si256(a.lo, p1), _mm256_xor_si256(a.lo, p2)};
    } else if constexpr (Kind == TwiddleKind::UnitK1) {
        const __m256i s = _mm256_xor_si256(a.lo, a.hi);
        const __m256i p0 = gf256_mul_m256(a.lo, vk0);
        const __m256i p2 = gf256_mul_m256(s, vk2);
        return PlanarVec32{_mm256_xor_si256(p0, a.hi), _mm256_xor_si256(p0, p2)};
    } else if constexpr (Kind == TwiddleKind::UnitK2) {
        const __m256i s = _mm256_xor_si256(a.lo, a.hi);
        const __m256i p0 = gf256_mul_m256(a.lo, vk0);
        const __m256i p1 = gf256_mul_m256(a.hi, vk1);
        return PlanarVec32{_mm256_xor_si256(p0, p1), _mm256_xor_si256(p0, s)};
    } else {
        return tower_mul_general_vec(a, vk0, vk1, vk2);
    }
}

static CHEETAH_FORCE_INLINE PlanarVec32 tower_mul_twiddle_vec(
    PlanarVec32 a, const TowerTwiddleVec& tw) noexcept {
    switch (tw.kind) {
        case TwiddleKind::Zero:
            return tower_mul_twiddle_vec<TwiddleKind::Zero>(a, tw.k0, tw.k1, tw.k2);
        case TwiddleKind::One:
            return tower_mul_twiddle_vec<TwiddleKind::One>(a, tw.k0, tw.k1, tw.k2);
        case TwiddleKind::Subfield:
            return tower_mul_twiddle_vec<TwiddleKind::Subfield>(a, tw.k0, tw.k1, tw.k2);
        case TwiddleKind::ImaginaryUnitW1:
            return tower_mul_twiddle_vec<TwiddleKind::ImaginaryUnitW1>(a, tw.k0, tw.k1, tw.k2);
        case TwiddleKind::ImaginaryUnitK1:
            return tower_mul_twiddle_vec<TwiddleKind::ImaginaryUnitK1>(a, tw.k0, tw.k1, tw.k2);
        case TwiddleKind::Imaginary:
            return tower_mul_twiddle_vec<TwiddleKind::Imaginary>(a, tw.k0, tw.k1, tw.k2);
        case TwiddleKind::DiagonalUnit:
            return tower_mul_twiddle_vec<TwiddleKind::DiagonalUnit>(a, tw.k0, tw.k1, tw.k2);
        case TwiddleKind::DiagonalUnitK1:
            return tower_mul_twiddle_vec<TwiddleKind::DiagonalUnitK1>(a, tw.k0, tw.k1, tw.k2);
        case TwiddleKind::Diagonal:
            return tower_mul_twiddle_vec<TwiddleKind::Diagonal>(a, tw.k0, tw.k1, tw.k2);
        case TwiddleKind::UnitK0K1:
            return tower_mul_twiddle_vec<TwiddleKind::UnitK0K1>(a, tw.k0, tw.k1, tw.k2);
        case TwiddleKind::UnitK1K2:
            return tower_mul_twiddle_vec<TwiddleKind::UnitK1K2>(a, tw.k0, tw.k1, tw.k2);
        case TwiddleKind::UnitK0:
            return tower_mul_twiddle_vec<TwiddleKind::UnitK0>(a, tw.k0, tw.k1, tw.k2);
        case TwiddleKind::UnitK1:
            return tower_mul_twiddle_vec<TwiddleKind::UnitK1>(a, tw.k0, tw.k1, tw.k2);
        case TwiddleKind::UnitK2:
            return tower_mul_twiddle_vec<TwiddleKind::UnitK2>(a, tw.k0, tw.k1, tw.k2);
        case TwiddleKind::General:
        default:
            return tower_mul_twiddle_vec<TwiddleKind::General>(a, tw.k0, tw.k1, tw.k2);
    }
}

// LCH Forward butterfly:  x' = x ^ (y * w),  y' = x' ^ y.
template <TwiddleKind Kind>
static CHEETAH_FORCE_INLINE void tower_butterfly_fwd_vec(
    PlanarVec32& x, PlanarVec32& y, __m256i vk0, __m256i vk1, __m256i vk2) noexcept {
    if constexpr (Kind == TwiddleKind::Zero) {
        y = tower_xor_vec(x, y);
    } else if constexpr (Kind == TwiddleKind::One) {
        const PlanarVec32 old_x = x;
        x = tower_xor_vec(x, y);
        y = old_x;
    } else {
        const PlanarVec32 yw = tower_mul_twiddle_vec<Kind>(y, vk0, vk1, vk2);
        x = tower_xor_vec(x, yw);
        y = tower_xor_vec(x, y);
    }
}

// LCH Inverse butterfly:  y' = x ^ y,  x' = x ^ (y' * w).
template <TwiddleKind Kind>
static CHEETAH_FORCE_INLINE void tower_butterfly_inv_vec(
    PlanarVec32& x, PlanarVec32& y, __m256i vk0, __m256i vk1, __m256i vk2) noexcept {
    if constexpr (Kind == TwiddleKind::Zero) {
        y = tower_xor_vec(x, y);
    } else if constexpr (Kind == TwiddleKind::One) {
        const PlanarVec32 old_x = x;
        x = y;
        y = tower_xor_vec(old_x, y);
    } else {
        y = tower_xor_vec(x, y);
        const PlanarVec32 yw = tower_mul_twiddle_vec<Kind>(y, vk0, vk1, vk2);
        x = tower_xor_vec(x, yw);
    }
}

static CHEETAH_FORCE_INLINE void tower_butterfly_fwd_vec(
    PlanarVec32& x, PlanarVec32& y, const TowerTwiddleVec& tw) noexcept {
    if (tw.kind == TwiddleKind::Zero) {
        tower_butterfly_fwd_vec<TwiddleKind::Zero>(x, y, tw.k0, tw.k1, tw.k2);
    } else if (tw.kind == TwiddleKind::One) {
        tower_butterfly_fwd_vec<TwiddleKind::One>(x, y, tw.k0, tw.k1, tw.k2);
    } else {
        const PlanarVec32 yw = tower_mul_twiddle_vec(y, tw);
        x = tower_xor_vec(x, yw);
        y = tower_xor_vec(x, y);
    }
}

static CHEETAH_FORCE_INLINE void tower_butterfly_inv_vec(
    PlanarVec32& x, PlanarVec32& y, const TowerTwiddleVec& tw) noexcept {
    if (tw.kind == TwiddleKind::Zero) {
        tower_butterfly_inv_vec<TwiddleKind::Zero>(x, y, tw.k0, tw.k1, tw.k2);
    } else if (tw.kind == TwiddleKind::One) {
        tower_butterfly_inv_vec<TwiddleKind::One>(x, y, tw.k0, tw.k1, tw.k2);
    } else {
        y = tower_xor_vec(x, y);
        const PlanarVec32 yw = tower_mul_twiddle_vec(y, tw);
        x = tower_xor_vec(x, yw);
    }
}

// ============================================================================
// Fast AVX2 Planar Pack / Unpack (interleaved 32 x uint16_t <-> planar 32x2 B)
// ============================================================================

static CHEETAH_FORCE_INLINE __m256i tower_deinterleave_shuffle_mask() noexcept {
    return _mm256_setr_epi8(
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
}

// Exact-order deinterleave (6 instructions):
//   lo_in = syms[0..15] interleaved, hi_in = syms[16..31] interleaved
//   -> PlanarVec32 { lo = a0[0..31], hi = a1[0..31] } in exact symbol order.
static CHEETAH_FORCE_INLINE PlanarVec32 tower_deinterleave_64B(
    __m256i lo_in, __m256i hi_in) noexcept {
    const __m256i shuf = tower_deinterleave_shuffle_mask();
    const __m256i t0 = _mm256_shuffle_epi8(lo_in, shuf);
    const __m256i t1 = _mm256_shuffle_epi8(hi_in, shuf);
    const __m256i u0 = _mm256_unpacklo_epi64(t0, t1);
    const __m256i u1 = _mm256_unpackhi_epi64(t0, t1);
    return PlanarVec32{
        _mm256_permute4x64_epi64(u0, 0xD8),
        _mm256_permute4x64_epi64(u1, 0xD8),
    };
}

// Exact-order interleave (4 instructions, zero constants):
//   PlanarVec32 { lo = a0[0..31], hi = a1[0..31] }
//   -> lo_out = syms[0..15] interleaved, hi_out = syms[16..31] interleaved.
static CHEETAH_FORCE_INLINE void tower_interleave_64B(
    PlanarVec32 p, __m256i& lo_out, __m256i& hi_out) noexcept {
    const __m256i q0 = _mm256_permute4x64_epi64(p.lo, 0xD8);
    const __m256i q1 = _mm256_permute4x64_epi64(p.hi, 0xD8);
    lo_out = _mm256_unpacklo_epi8(q0, q1);
    hi_out = _mm256_unpackhi_epi8(q0, q1);
}

// Zero-cross-lane deinterleave (4 instructions) & matching interleave (2 instructions).
// Preserves exact (a0[j], a1[j]) byte pairing in every lane for lane-independent
// SIMD butterflies while omitting both cross-lane vpermq instructions.
static CHEETAH_FORCE_INLINE PlanarVec32 tower_deinterleave_inlane_64B(
    __m256i lo_in, __m256i hi_in) noexcept {
    const __m256i shuf = tower_deinterleave_shuffle_mask();
    const __m256i t0 = _mm256_shuffle_epi8(lo_in, shuf);
    const __m256i t1 = _mm256_shuffle_epi8(hi_in, shuf);
    return PlanarVec32{
        _mm256_unpacklo_epi64(t0, t1),
        _mm256_unpackhi_epi64(t0, t1),
    };
}

static CHEETAH_FORCE_INLINE void tower_interleave_inlane_64B(
    PlanarVec32 p, __m256i& lo_out, __m256i& hi_out) noexcept {
    lo_out = _mm256_unpacklo_epi8(p.lo, p.hi);
    hi_out = _mm256_unpackhi_epi8(p.lo, p.hi);
}

static CHEETAH_FORCE_INLINE PlanarVec32 tower_load_planar_64B(
    const void* ptr) noexcept {
    const auto* p = reinterpret_cast<const __m256i*>(ptr);
    return tower_deinterleave_64B(_mm256_loadu_si256(p), _mm256_loadu_si256(p + 1));
}

static CHEETAH_FORCE_INLINE void tower_store_planar_64B(
    void* ptr, PlanarVec32 v) noexcept {
    auto* p = reinterpret_cast<__m256i*>(ptr);
    __m256i lo_out, hi_out;
    tower_interleave_64B(v, lo_out, hi_out);
    _mm256_storeu_si256(p, lo_out);
    _mm256_storeu_si256(p + 1, hi_out);
}

#endif  // defined(CHEETAH_HAS_AVX2_GFNI_INTRINSICS)

}  // namespace cheetah_core
