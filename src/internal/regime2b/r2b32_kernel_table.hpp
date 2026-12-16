#pragma once

// Strictly pure-POD, zero-STL kernel table for PhiLCH32 (Regime 2B GF(2^32)
// Double-Subfield-Collapsed Tower-LCH, N <= 16,777,216).
//
// Packet-strided 128-byte planar slab contract:
//   Every slab row holds (bytes / 128) independent 128B packets of 32 GF(2^32)
//   symbols arranged as [32B b0 | 32B b1 | 32B b2 | 32B b3] (bytes % 128 == 0):
//     - GF(2^8) collapsed stages:  every byte lane is independent -> sub_r8 / sub_r4.
//     - GF(2^16) collapsed stages: every 128B packet is 2 consecutive 64B GF(2^16)
//       pairs [32B b0|32B b1] and [32B b2|32B b3] -> tower16_r4 / tower16_r2.
//     - GF(2^32) bottom stages:    2-level pre-folded Karatsuba -> tower32_*.
//
// Implemented on AVX2+GFNI in regime2b32_kernels_gfni.cpp and across all 4
// portable backends (AVX2, SSSE3, NEON, Scalar) in portable_kernels_template.hpp.

#include <cstddef>
#include <cstdint>

#include "core/gf65536_tower.hpp"

namespace cheetah_core::r2b32 {

struct R2B32DecoupledF4 {
    uint16_t mu0 = 0;
    uint8_t omega = 0;
    uint8_t is_zero = 0;
    uint8_t is_subfield = 0;
    uint8_t pad[3]{};
    TowerTwiddle tw3[3]{};
};

static inline R2B32DecoupledF4 prepare_r2b32_decoupled_f4(uint16_t mu0,
                                                          uint8_t omega,
                                                          uint8_t alpha) noexcept {
    R2B32DecoupledF4 p{};
    p.mu0 = mu0;
    p.omega = omega;
    if (mu0 == 0u) {
        p.is_zero = 1u;
        return p;
    }
    if (tower_hi(mu0) == 0u) {
        p.is_subfield = 1u;
        return p;
    }
    const uint16_t k2 = static_cast<uint16_t>(tower_square(mu0, alpha) ^ mu0);
    const uint16_t k3 = tower_mul(mu0, k2, alpha);
    p.tw3[0] = make_tower_twiddle(mu0, alpha);
    p.tw3[1] = make_tower_twiddle(k2, alpha);
    p.tw3[2] = make_tower_twiddle(k3, alpha);
    return p;
}

// Unconditional 16-byte F2-linear pre-folded GF(2^32) twiddle:
//   L(W0 + W1*v) = (F(W0), F(beta*W1), F(W0^W1)) with NO kind-based zeroing.
//   Satisfies L(A ^ B) == L(A) ^ L(B) for ALL A, B in GF(2^32) without exception.
struct LinTw32 {
    uint8_t k[16];  // [0..2]=m0, [3..5]=m1, [6..8]=m2, [9..15]=0
};

// Compact pure-POD tables for native packed-64B quarter-lane S=64 deferred-shear range encoding
// (M-CH-3: direct ZMM/YMM pointer ingress + two-level 256 -> 65,536 deferred GF(2^16)/GF(2^32) shear).
struct R2B32S64DeferredTables {
    uint32_t t_dim = 0u;          // 2..6 (T = 4..64)
    uint32_t T = 0u;
    uint8_t alpha = 0u;
    uint8_t pad0 = 0u;
    uint16_t beta = 0u;
    uint8_t lo_tw8[6][128]{};     // lo_tw8[st][(lo + g) >> (st + 1)] for (lo + g) < 256
    uint16_t sbar_hi16[6][8]{};   // sbar_basis[st][8 + bit] (< 65536)
    uint32_t sbar_hi32[6][16]{};  // sbar_basis[st][16 + bit] (full GF(2^32))
};

static inline constexpr LinTw32 make_lin_tw32(uint32_t w,
                                              uint8_t alpha = kDefaultTowerAlpha,
                                              uint16_t beta = kDefaultTower32Beta) noexcept {
    const uint16_t w0 = tower32_lo16(w);
    const uint16_t w1 = tower32_hi16(w);
    const TowerTwiddle m0 = make_tower_twiddle(w0, alpha);
    const TowerTwiddle m1 = make_tower_twiddle(tower_mul(beta, w1, alpha), alpha);
    const TowerTwiddle m2 = make_tower_twiddle(static_cast<uint16_t>(w0 ^ w1), alpha);
    return LinTw32{{m0.k0, m0.k1, m0.k2,
                    m1.k0, m1.k1, m1.k2,
                    m2.k0, m2.k1, m2.k2,
                    0u, 0u, 0u, 0u, 0u, 0u, 0u}};
}

// ============================================================================
// NW-5 (EXP-3 / S2): Tower-Native 5-Const-Mul 7-Pt Toom-2.5 Helpers (0x11D)
// Standard tower: alpha = 0x20 (alpha^2 = 0x74, invA = 0x6C, gamma = sqrt(alpha) = 0x2E),
// beta = 0x2000, zeta = kF4_W = 0xD7 (zeta^2 = 0xD6).
// ============================================================================
// Evaluates the bivariate tower polynomial
//   P_a(t) = a0 + a1*U(t) + t*(a2 + a3*U(t)),  where U(t) = 0x6C*(t^2 + t),
// at the 7 tower-aligned points t in {0, 1, inf, 0xD7, 0xD6, 0x2E, 0x2F}
// (equivalently U(t) in {0, 0, inf, 0x6C, 0x6C, 0x32, 0x32}) using ONLY 5 constant
// GF(2^8) multiplications over 3 constants {0x6C, 0xD7, 0x2E}; inverse +
// tower-reduction uses the exact 4x7 linear map kToom7Mrec (18 non-trivial const muls).
// Strictly internal-linkage static inline constexpr (ZERO COMDATs, ZERO .init_array).

static constexpr uint8_t kToom7Alpha    = 0x20u;
static constexpr uint8_t kToom7AlphaSq  = 0x74u;
static constexpr uint8_t kToom7InvAlpha = 0x6Cu;
static constexpr uint8_t kToom7Zeta     = 0xD7u;
static constexpr uint8_t kToom7ZetaSq   = 0xD6u;
static constexpr uint8_t kToom7Gamma    = 0x2Eu;

// Exact 4x7 Toom-2.5 reconstruction matrix over GF(2^8) mod 0x11D:
//   c0 = 0xBD*p0 ^ 0x89*p2 ^ 0x03*p3 ^ 0x67*p4 ^ 0xBE*p5 ^ 0x66*p6
//   c1 = 0x2E*p0 ^ 0x69*p2 ^ 0x4D*p3 ^ 0xF4*p4 ^ 0x19*p5 ^ 0x8E*p6
//   c2 = 0xBD*(p0^p1) ^ 0x64*(p3^p4) ^ 0xD8*(p5^p6)
//   c3 = 0x2E*(p0^p1) ^ 0xB9*(p3^p4) ^ 0x97*(p5^p6)
static constexpr uint8_t kToom7Mrec[4][7] = {
    {0xBDu, 0x00u, 0x89u, 0x03u, 0x67u, 0xBEu, 0x66u},
    {0x2Eu, 0x00u, 0x69u, 0x4Du, 0xF4u, 0x19u, 0x8Eu},
    {0xBDu, 0xBDu, 0x00u, 0x64u, 0x64u, 0xD8u, 0xD8u},
    {0x2Eu, 0x2Eu, 0x00u, 0xB9u, 0xB9u, 0x97u, 0x97u},
};

static inline constexpr uint8_t toom7_gf8_mul_c(uint8_t a, uint8_t b) noexcept {
    uint8_t r = 0u;
    for (int i = 0; i < 8; ++i) {
        if ((b & 1u) != 0u) r ^= a;
        const bool hi = (a & 0x80u) != 0u;
        a = static_cast<uint8_t>(a << 1u);
        if (hi) a ^= 0x1Du;
        b >>= 1u;
    }
    return r;
}

// Compile-time 1,280 B constant-multiply LUTs for the 5 fixed Toom-2.5 & tower-guard
// multipliers {alpha=0x20, alpha^2=0x74, invA=0x6C, zeta=0xD7, gamma=0x2E} (pure .rodata).
struct Toom7ConstLuts {
    uint8_t m_alpha[256];
    uint8_t m_alpha_sq[256];
    uint8_t m_inv_alpha[256];
    uint8_t m_zeta[256];
    uint8_t m_gamma[256];
};

static consteval Toom7ConstLuts make_toom7_const_luts() noexcept {
    Toom7ConstLuts t{};
    for (uint32_t x = 0u; x < 256u; ++x) {
        const uint8_t b = static_cast<uint8_t>(x);
        t.m_alpha[x]     = toom7_gf8_mul_c(kToom7Alpha, b);
        t.m_alpha_sq[x]  = toom7_gf8_mul_c(kToom7AlphaSq, b);
        t.m_inv_alpha[x] = toom7_gf8_mul_c(kToom7InvAlpha, b);
        t.m_zeta[x]      = toom7_gf8_mul_c(kToom7Zeta, b);
        t.m_gamma[x]     = toom7_gf8_mul_c(kToom7Gamma, b);
    }
    return t;
}

static constexpr Toom7ConstLuts kToom7Luts = make_toom7_const_luts();

static inline constexpr void toom7_eval_u32_bytes(
    uint8_t a0, uint8_t a1, uint8_t a2, uint8_t a3, uint8_t out7[7]) noexcept {
    const uint8_t m1  = kToom7Luts.m_inv_alpha[a1];
    const uint8_t m3  = kToom7Luts.m_inv_alpha[a3];
    const uint8_t bz  = static_cast<uint8_t>(a2 ^ m3);
    const uint8_t mz  = kToom7Luts.m_zeta[bz];
    const uint8_t s123 = static_cast<uint8_t>(m1 ^ a2 ^ a3);
    const uint8_t mg1 = kToom7Luts.m_gamma[s123];
    const uint8_t mg2 = kToom7Luts.m_gamma[m3];
    const uint8_t e3  = static_cast<uint8_t>(a0 ^ m1 ^ mz);
    const uint8_t e5  = static_cast<uint8_t>(a0 ^ a1 ^ a3 ^ mg1);
    out7[0] = a0;
    out7[1] = static_cast<uint8_t>(a0 ^ a2);
    out7[2] = a3;
    out7[3] = e3;
    out7[4] = static_cast<uint8_t>(e3 ^ bz);
    out7[5] = e5;
    out7[6] = static_cast<uint8_t>(e5 ^ a2 ^ a3 ^ mg2);
}

static inline constexpr bool toom7_verify_self_test() noexcept {
    constexpr uint32_t a = 0x5A3C91E7u;
    constexpr uint32_t b = 0xB471D20Fu;
    uint8_t ea[7]{}, eb[7]{}, p[7]{}, c[4]{};
    toom7_eval_u32_bytes(static_cast<uint8_t>(a), static_cast<uint8_t>(a >> 8u),
                         static_cast<uint8_t>(a >> 16u), static_cast<uint8_t>(a >> 24u), ea);
    toom7_eval_u32_bytes(static_cast<uint8_t>(b), static_cast<uint8_t>(b >> 8u),
                         static_cast<uint8_t>(b >> 16u), static_cast<uint8_t>(b >> 24u), eb);
    for (int k = 0; k < 7; ++k) p[k] = toom7_gf8_mul_c(ea[k], eb[k]);
    for (int oi = 0; oi < 4; ++oi) {
        uint8_t acc = 0u;
        for (int k = 0; k < 7; ++k) acc ^= toom7_gf8_mul_c(kToom7Mrec[oi][k], p[k]);
        c[oi] = acc;
    }
    const uint32_t got = static_cast<uint32_t>(c[0]) | (static_cast<uint32_t>(c[1]) << 8u) |
                         (static_cast<uint32_t>(c[2]) << 16u) | (static_cast<uint32_t>(c[3]) << 24u);
    return got == tower32_mul(a, b, kDefaultTowerAlpha, kDefaultTower32Beta);
}
static_assert(toom7_verify_self_test(), "Toom-2.5 0x11D evaluation/reconstruction mismatch");

// Recover exact raw bytes (w0,w1,w2,w3) from a Tower32Twiddle AND verify that its
// active 9-byte GF(2^8)-linear operator matches Cheetah's default GF(2^32) tower
// (alpha = 0x20, beta = 0x2000) multiplication map for that weight.
// Returns false whenever the operator differs from the default-tower map, enabling
// bit-exact per-(r_block, c_chunk) fallback to the general Tower32Twiddle path.
static inline constexpr bool toom7_decode_default_tw32(
    const Tower32Twiddle& tw,
    uint8_t& w0, uint8_t& w1, uint8_t& w2, uint8_t& w3) noexcept {
    switch (tw.kind) {
        case Twiddle32Kind::Zero:
            w0 = 0u; w1 = 0u; w2 = 0u; w3 = 0u;
            return true;
        case Twiddle32Kind::One:
            w0 = 1u; w1 = 0u; w2 = 0u; w3 = 0u;
            return true;
        case Twiddle32Kind::GF256:
            w0 = tw.m0.k0; w1 = 0u; w2 = 0u; w3 = 0u;
            return true;
        case Twiddle32Kind::GF65536:
            w0 = tw.m0.k0;
            w1 = static_cast<uint8_t>(tw.m0.k0 ^ tw.m0.k2);
            w2 = 0u; w3 = 0u;
            return tw.m0.k1 == kToom7Luts.m_alpha[w1];
        case Twiddle32Kind::ImaginaryV: {
            w0 = 0u; w1 = 0u;
            w2 = tw.m2.k0;
            w3 = static_cast<uint8_t>(tw.m2.k0 ^ tw.m2.k2);
            const uint8_t w23 = static_cast<uint8_t>(w2 ^ w3);
            const uint8_t a_w23 = kToom7Luts.m_alpha[w23];
            const uint8_t a2_w3 = kToom7Luts.m_alpha_sq[w3];
            return tw.m2.k1 == kToom7Luts.m_alpha[w3] &&
                   tw.m1.k0 == a2_w3 &&
                   tw.m1.k1 == kToom7Luts.m_alpha_sq[w23] &&
                   tw.m1.k2 == static_cast<uint8_t>(a2_w3 ^ a_w23);
        }
        case Twiddle32Kind::DiagonalV: {
            w0 = tw.m0.k0;
            w1 = static_cast<uint8_t>(tw.m0.k0 ^ tw.m0.k2);
            w2 = w0; w3 = w1;
            const uint8_t w23 = static_cast<uint8_t>(w2 ^ w3);
            const uint8_t a_w23 = kToom7Luts.m_alpha[w23];
            const uint8_t a2_w3 = kToom7Luts.m_alpha_sq[w3];
            return tw.m0.k1 == kToom7Luts.m_alpha[w1] &&
                   tw.m1.k0 == a2_w3 &&
                   tw.m1.k1 == kToom7Luts.m_alpha_sq[w23] &&
                   tw.m1.k2 == static_cast<uint8_t>(a2_w3 ^ a_w23);
        }
        case Twiddle32Kind::General32: {
            w0 = tw.m0.k0;
            w1 = static_cast<uint8_t>(tw.m0.k0 ^ tw.m0.k2);
            w2 = static_cast<uint8_t>(tw.m0.k0 ^ tw.m2.k0);
            const uint8_t w13 = static_cast<uint8_t>(tw.m2.k0 ^ tw.m2.k2);
            w3 = static_cast<uint8_t>(w1 ^ w13);
            const uint8_t w23 = static_cast<uint8_t>(w2 ^ w3);
            const uint8_t a_w23 = kToom7Luts.m_alpha[w23];
            const uint8_t a2_w3 = kToom7Luts.m_alpha_sq[w3];
            return tw.m0.k1 == kToom7Luts.m_alpha[w1] &&
                   tw.m2.k1 == kToom7Luts.m_alpha[w13] &&
                   tw.m1.k0 == a2_w3 &&
                   tw.m1.k1 == kToom7Luts.m_alpha_sq[w23] &&
                   tw.m1.k2 == static_cast<uint8_t>(a2_w3 ^ a_w23);
        }
        default:
            return false;
    }
}

static inline constexpr bool toom7_decode_default_lin_tw32(
    const LinTw32& tw,
    uint8_t& w0, uint8_t& w1, uint8_t& w2, uint8_t& w3) noexcept {
    w0 = tw.k[0];
    w1 = static_cast<uint8_t>(tw.k[0] ^ tw.k[2]);
    w2 = static_cast<uint8_t>(tw.k[0] ^ tw.k[6]);
    const uint8_t w13 = static_cast<uint8_t>(tw.k[6] ^ tw.k[8]);
    w3 = static_cast<uint8_t>(w1 ^ w13);
    const uint8_t w23 = static_cast<uint8_t>(w2 ^ w3);
    const uint8_t a_w23 = kToom7Luts.m_alpha[w23];
    const uint8_t a2_w3 = kToom7Luts.m_alpha_sq[w3];
    return tw.k[1] == kToom7Luts.m_alpha[w1] &&
           tw.k[7] == kToom7Luts.m_alpha[w13] &&
           tw.k[3] == a2_w3 &&
           tw.k[4] == kToom7Luts.m_alpha_sq[w23] &&
           tw.k[5] == static_cast<uint8_t>(a2_w3 ^ a_w23);
}

// Optional SIMD locator & utility ops (nullptr on portable backends -> 100% bit-exact scalar fallback).
struct R2B32LocatorOps {
    // Pack/unpack n uint32_t words (n % 32 == 0) <-> n/32 128B planar packets (aliasing dst==src SAFE).
    void (*pack_u32_to_planar)(uint8_t* dst_planar, const uint32_t* src_u32, uint32_t n) noexcept;
    void (*unpack_planar_to_u32)(uint32_t* dst_u32, const uint8_t* src_planar, uint32_t n) noexcept;

    // Dynamic 32-wide GF(2^32) pointwise multiply: dst_a[i] = gf_mul(dst_a[i], src_b[i]).
    void (*gf32_mul_planar)(uint8_t* __restrict dst_a,
                            const uint8_t* __restrict src_b,
                            size_t bytes,
                            uint8_t alpha,
                            const TowerTwiddle& tw_beta) noexcept;
    void (*gf32_mul_u32)(uint32_t* __restrict dst_a,
                         const uint32_t* __restrict src_b,
                         uint32_t n,
                         uint8_t alpha,
                         const TowerTwiddle& tw_beta) noexcept;

    // Within-32-element stages st=0..4 on n_blocks (>= 2, even) 128B planar packets.
    void (*lch_leaf5_planar)(uint8_t* planar,
                             uint32_t n_blocks,
                             const LinTw32* base_tw5,
                             const LinTw32 (*blk_diff)[26],
                             const uint8_t (*rel_tw)[9][16],
                             bool forward) noexcept;

    // 32-lane batched monic subproduct tree for 32 leaves of degrees degs32[0..31] <= 32.
    // `work16k` must be 64B-aligned with capacity >= 16384 bytes.
    void (*subproduct_batch32)(const uint32_t* roots,
                               const uint32_t* starts32,
                               const uint8_t* degs32,
                               uint32_t* out_polys,
                               uint8_t* work16k,
                               const LinTw32 (*tw_s)[16],
                               const uint32_t* s_gamma6,
                               const uint32_t* b6,
                               const LinTw32& tw_b0,
                               uint8_t alpha,
                               const TowerTwiddle& tw_beta) noexcept;

    // 32-lane SIMD Montgomery batch inversion (2-phase: fwd -> baseline 32 scalar inv -> bwd).
    // `n_blocks = n / 32 >= 2`, `out` must not alias `vals`.
    void (*mont_fwd_pass)(const uint32_t* __restrict vals,
                          uint32_t* __restrict out,
                          uint32_t n_blocks,
                          uint32_t* __restrict final32_out,
                          uint8_t alpha,
                          const TowerTwiddle& tw_beta) noexcept;
    void (*mont_bwd_pass)(const uint32_t* __restrict vals,
                          uint32_t* __restrict out,
                          uint32_t n_blocks,
                          const uint32_t* __restrict inv32_in,
                          uint8_t* __restrict scratch256,
                          uint8_t alpha,
                          const TowerTwiddle& tw_beta) noexcept;

    // Register-resident branchless LinTw32 few-loss / barycentric accumulators (len > 0, len % 64 == 0).
    // Note: `srcs[j]` already points to the tile offset; writes to `dst[0 .. len)`.
    void (*bary32_xor_accum)(uint8_t* __restrict dst0,
                             const uint8_t* const* __restrict srcs,
                             uint32_t count, size_t len,
                             bool first_batch, bool nt_store) noexcept;
    void (*bary32_accum_1_lin)(uint8_t* __restrict dst0,
                               const uint8_t* const* __restrict srcs,
                               const LinTw32* __restrict tw0,
                               uint32_t count, size_t len,
                               bool first_batch, bool nt_store) noexcept;
    void (*bary32_accum_2_lin)(uint8_t* __restrict dst0,
                               uint8_t* __restrict dst1,
                               const uint8_t* const* __restrict srcs,
                               const LinTw32* __restrict tw0,
                               const LinTw32* __restrict tw1,
                               uint32_t count, size_t len,
                               bool first_batch, bool nt_store) noexcept;
    void (*bary32_accum_1_xor_lin)(uint8_t* __restrict dst_w0,
                                   uint8_t* __restrict dst_xor,
                                   const uint8_t* const* __restrict srcs,
                                   const LinTw32* __restrict tw0,
                                   uint32_t count, size_t len,
                                   bool first_batch, bool nt_store) noexcept;

    // Step 6B: Fused L1d GF(2^32) LinTw32 leaf, zero-copy St0 ingress/egress, and batched row stages.
    void (*tower32_leaf_lin)(uint8_t* slab,
                             uint32_t size,
                             size_t stride,
                             uint32_t st_lo,
                             uint32_t st_hi,
                             const LinTw32* base_tw,
                             const LinTw32 (*tw_diff_lin)[26],
                             bool forward) noexcept;
    void (*tower32_st0_inv_from_ptrs)(uint8_t* slab,
                                      uint32_t size,
                                      size_t stride,
                                      const uint8_t* const* src_shards,
                                      size_t src_off,
                                      const LinTw32& base_tw0,
                                      const LinTw32* tw_diff_lin0) noexcept;
    void (*tower32_st0_fwd_to_ptrs)(const uint8_t* slab,
                                    uint32_t size,
                                    size_t stride,
                                    uint8_t* const* dst_shards,
                                    size_t dst_off,
                                    uint32_t out_lim,
                                    const LinTw32& base_tw0,
                                    const LinTw32* tw_diff_lin0,
                                    bool nt_store) noexcept;
    void (*tower32_r2_rows_lin)(uint8_t* x_base,
                                uint8_t* y_base,
                                uint32_t nrows,
                                size_t stride,
                                const LinTw32& tw,
                                bool forward) noexcept;
    void (*tower16_r4_rows)(uint8_t* p0_base,
                            uint8_t* p1_base,
                            uint8_t* p2_base,
                            uint8_t* p3_base,
                            uint32_t nrows,
                            size_t stride,
                            const TowerTwiddle& tw02,
                            const TowerTwiddle& tw01,
                            const TowerTwiddle& tw23,
                            bool forward) noexcept;
    void (*sub_r8_rows)(uint8_t* base,
                        size_t row_step,
                        uint32_t nrows,
                        size_t stride,
                        const uint8_t* tw7,
                        bool forward) noexcept;
    void (*gather_strided)(uint8_t* __restrict dst,
                           const uint8_t* __restrict src,
                           uint32_t num_runs,
                           size_t run_bytes,
                           size_t run_stride) noexcept;
    void (*scatter_strided)(uint8_t* __restrict dst,
                            const uint8_t* __restrict src,
                            uint32_t num_runs,
                            size_t run_bytes,
                            size_t run_stride,
                            bool nt_store) noexcept;
    void (*scatter_xor_strided)(uint8_t* __restrict acc,
                                const uint8_t* __restrict src,
                                uint32_t num_runs,
                                size_t run_bytes,
                                size_t run_stride) noexcept;

    // Optional multi-output LinTw32 / delayed 3-product Karatsuba accumulators (XFER-03/04).
    // All default to nullptr so Track 3 & Track 4 remain 100% decoupled; orchestrator falls
    // back to bary32_accum_{1,2}_lin / Tower32Twiddle when nullptr.
    // Preserves full 128B [32B x 4] planar packets + optional 64B [16B x 4] quarter-lane tail.
    void (*bary32_accum_3_lin)(uint8_t* const* __restrict dsts,
                               const uint8_t* const* __restrict srcs,
                               const LinTw32* __restrict tw0,
                               const LinTw32* __restrict tw1,
                               const LinTw32* __restrict tw2,
                               uint32_t count, size_t len,
                               bool first_batch, bool nt_store) noexcept = nullptr;
    void (*bary32_accum_4_lin)(uint8_t* const* __restrict dsts,
                               const uint8_t* const* __restrict srcs,
                               const LinTw32* __restrict tw0,
                               const LinTw32* __restrict tw1,
                               const LinTw32* __restrict tw2,
                               const LinTw32* __restrict tw3,
                               uint32_t count, size_t len,
                               bool first_batch, bool nt_store) noexcept = nullptr;
    void (*bary32_accum_1_dk_lin)(uint8_t* __restrict dst0,
                                  const uint8_t* const* __restrict srcs,
                                  const LinTw32* __restrict tw0,
                                  uint32_t count, size_t len,
                                  bool first_batch, bool nt_store) noexcept = nullptr;
    void (*bary32_accum_2_dk_lin)(uint8_t* __restrict dst0,
                                  uint8_t* __restrict dst1,
                                  const uint8_t* const* __restrict srcs,
                                  const LinTw32* __restrict tw0,
                                  const LinTw32* __restrict tw1,
                                  uint32_t count, size_t len,
                                  bool first_batch, bool nt_store) noexcept = nullptr;
    void (*bary32_accum_3_dk_lin)(uint8_t* const* __restrict dsts,
                                  const uint8_t* const* __restrict srcs,
                                  const LinTw32* __restrict tw0,
                                  const LinTw32* __restrict tw1,
                                  const LinTw32* __restrict tw2,
                                  uint32_t count, size_t len,
                                  bool first_batch, bool nt_store) noexcept = nullptr;
    void (*bary32_accum_4_dk_lin)(uint8_t* const* __restrict dsts,
                                  const uint8_t* const* __restrict srcs,
                                  const LinTw32* __restrict tw0,
                                  const LinTw32* __restrict tw1,
                                  const LinTw32* __restrict tw2,
                                  const LinTw32* __restrict tw3,
                                  uint32_t count, size_t len,
                                  bool first_batch, bool nt_store) noexcept = nullptr;

    // Optional genuine-GF(2^32) fused 2-stage Radix-4 row butterfly (XFER-19; nullptr => R2 fallback).
    void (*tower32_r4_rows_lin)(uint8_t* p0_base,
                                uint8_t* p1_base,
                                uint8_t* p2_base,
                                uint8_t* p3_base,
                                uint32_t nrows,
                                size_t stride,
                                const LinTw32& tw02,
                                const LinTw32& tw01,
                                const LinTw32& tw23,
                                bool forward) noexcept = nullptr;

    // Optional multi-output LinTw32 7-point Toom-2.5 (sqrt(alpha)=0x2E, 5-const-mul) MAC
    // (NW-5 / EXP-3 / S2). Computes dsts[r][0..len) ^= sum_{j<count} tws[r][j] * srcs[j][0..len)
    // for arbitrary k_out >= 1 (optimal at k_out >= 8, len >= 4096 on AVX512_GFNI).
    // Preconditions: len % 64 == 0; dsts[0..k_out) mutually disjoint and disjoint from srcs[0..count).
    // Handles 128B [32B x 4] planar packets + optional 64B [16B x 4] quarter-lane tail,
    // and falls back cleanly if any twiddle's linear operator differs from the default tower.
    void (*bary32_accum_many_lin)(uint32_t k_out,
                                  uint8_t* const* __restrict dsts,
                                  const uint8_t* const* __restrict srcs,
                                  const LinTw32* const* __restrict tws,
                                  uint32_t count, size_t len,
                                  bool first_batch, bool nt_store) noexcept = nullptr;
};

struct R2B32KernelTable {
    const char* isa_name;

    // Basic aligned/unaligned memory & XOR helpers
    void (*copy_mem)(uint8_t* __restrict dst, const uint8_t* __restrict src, size_t bytes) noexcept;
    void (*store_mem_nt)(uint8_t* __restrict dst, const uint8_t* __restrict src, size_t bytes) noexcept;
    void (*xor_mem)(uint8_t* __restrict dst, const uint8_t* __restrict src, size_t bytes) noexcept;
    void (*sfence)() noexcept;

    // Tier 0: Pure-GF(2^8) collapsed stages (bytes % 128 == 0)
    void (*sub_r8_fwd)(uint8_t* base, size_t row_step, const uint8_t* tw7, size_t bytes) noexcept;
    void (*sub_r8_inv)(uint8_t* base, size_t row_step, const uint8_t* tw7, size_t bytes) noexcept;
    void (*sub_r8_fwd_oop)(uint8_t* dst_base, const uint8_t* src_base,
                           size_t row_step, const uint8_t* tw7, size_t bytes) noexcept;
    void (*sub_r8_inv_xor_acc)(uint8_t* acc_base, const uint8_t* tmp_base,
                               size_t row_step, const uint8_t* tw7, size_t bytes) noexcept;
    void (*sub_r4_fwd)(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3,
                       uint8_t m02, uint8_t m01, uint8_t m23, size_t bytes) noexcept;
    void (*sub_r4_inv)(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3,
                       uint8_t m02, uint8_t m01, uint8_t m23, size_t bytes) noexcept;
    void (*sub_r4_inv_xor_acc)(uint8_t* acc_base, const uint8_t* tmp_base,
                               size_t row_step, uint8_t m02, uint8_t m01, uint8_t m23,
                               size_t bytes) noexcept;

    // Tier 1: Pure-GF(2^16) collapsed stages (bytes % 128 == 0)
    void (*tower16_r4_fwd)(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3,
                           const TowerTwiddle& tw02, const TowerTwiddle& tw01,
                           const TowerTwiddle& tw23, size_t bytes) noexcept;
    void (*tower16_r4_inv)(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3,
                           const TowerTwiddle& tw02, const TowerTwiddle& tw01,
                           const TowerTwiddle& tw23, size_t bytes) noexcept;
    void (*tower16_r4_inv_xor_acc)(uint8_t* acc_base, const uint8_t* tmp_base,
                                   size_t row_step, const TowerTwiddle& tw02,
                                   const TowerTwiddle& tw01, const TowerTwiddle& tw23,
                                   size_t bytes) noexcept;
    void (*tower16_r4_f4_fwd)(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3,
                              const R2B32DecoupledF4& prep, size_t bytes) noexcept;
    void (*tower16_r4_f4_inv)(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3,
                              const R2B32DecoupledF4& prep, size_t bytes) noexcept;
    void (*tower16_r2_fwd)(uint8_t* x, uint8_t* y, const TowerTwiddle& tw, size_t bytes) noexcept;
    void (*tower16_r2_inv)(uint8_t* x, uint8_t* y, const TowerTwiddle& tw, size_t bytes) noexcept;
    void (*tower16_r2_fwd_lo_only)(uint8_t* x, const uint8_t* y,
                                   const TowerTwiddle& tw, size_t bytes) noexcept;
    void (*tower16_r2_inv_zero_hi)(uint8_t* x, uint8_t* y,
                                   const TowerTwiddle& tw, uint8_t alpha, size_t bytes) noexcept;
    void (*tower16_r2_fwd_oop)(uint8_t* dx, uint8_t* dy, const uint8_t* sx, const uint8_t* sy,
                               const TowerTwiddle& tw, size_t bytes) noexcept;
    void (*tower16_r2_inv_xor_acc)(uint8_t* ax, uint8_t* ay, const uint8_t* tx, const uint8_t* ty,
                                   const TowerTwiddle& tw, size_t bytes) noexcept;

    // Tier 2: Full GF(2^32) 128B packet-strided primitives (bytes % 128 == 0)
    void (*tower32_scale)(uint8_t* dst, const uint8_t* src,
                          const Tower32Twiddle& tw, size_t bytes) noexcept;
    void (*tower32_scale_xor)(uint8_t* __restrict dst, const uint8_t* __restrict src,
                              const Tower32Twiddle& tw, size_t bytes) noexcept;
    void (*tower32_xor_scale_inplace)(uint8_t* __restrict dst, const uint8_t* __restrict xor_src,
                                      const Tower32Twiddle& tw, size_t bytes) noexcept;
    void (*tower32_r2_fwd)(uint8_t* __restrict x, uint8_t* __restrict y,
                           const Tower32Twiddle& tw, size_t bytes) noexcept;
    void (*tower32_r2_inv)(uint8_t* __restrict x, uint8_t* __restrict y,
                           const Tower32Twiddle& tw, size_t bytes) noexcept;
    void (*tower32_r2_fwd_lo_only)(uint8_t* __restrict x, const uint8_t* __restrict y,
                                   const Tower32Twiddle& tw, size_t bytes) noexcept;
    // Note: tw_1xor = make_tower32_twiddle(w ^ 1u, alpha, beta).
    void (*tower32_r2_inv_zero_hi)(uint8_t* __restrict x, uint8_t* __restrict y,
                                   const Tower32Twiddle& tw_1xor, size_t bytes) noexcept;
    void (*tower32_r2_fwd_oop)(uint8_t* __restrict dx, uint8_t* __restrict dy,
                               const uint8_t* __restrict sx, const uint8_t* __restrict sy,
                               const Tower32Twiddle& tw, size_t bytes) noexcept;
    void (*tower32_r2_inv_xor_acc)(uint8_t* __restrict ax, uint8_t* __restrict ay,
                                   const uint8_t* __restrict tx, const uint8_t* __restrict ty,
                                   const Tower32Twiddle& tw, size_t bytes) noexcept;

    // Streaming 1..4-output Barycentric MAC (len > 0, len % 64 == 0; handles 128B + optional 64B tail)
    void (*bary32_accum_1)(uint8_t* __restrict dst0,
                           const uint8_t* const* __restrict srcs,
                           const Tower32Twiddle* __restrict tw0,
                           uint32_t count, size_t off, size_t len,
                           bool first_batch, bool nt_store) noexcept;
    void (*bary32_accum_2)(uint8_t* __restrict dst0, uint8_t* __restrict dst1,
                           const uint8_t* const* __restrict srcs,
                           const Tower32Twiddle* __restrict tw0,
                           const Tower32Twiddle* __restrict tw1,
                           uint32_t count, size_t off, size_t len,
                           bool first_batch, bool nt_store) noexcept;
    void (*bary32_accum_3)(uint8_t* const* __restrict dsts,
                           const uint8_t* const* __restrict srcs,
                           const Tower32Twiddle* __restrict tw0,
                           const Tower32Twiddle* __restrict tw1,
                           const Tower32Twiddle* __restrict tw2,
                           uint32_t count, size_t off, size_t len,
                           bool first_batch, bool nt_store) noexcept;
    void (*bary32_accum_4)(uint8_t* const* __restrict dsts,
                           const uint8_t* const* __restrict srcs,
                           const Tower32Twiddle* __restrict tw0,
                           const Tower32Twiddle* __restrict tw1,
                           const Tower32Twiddle* __restrict tw2,
                           const Tower32Twiddle* __restrict tw3,
                           uint32_t count, size_t off, size_t len,
                           bool first_batch, bool nt_store) noexcept;

    // Pure-XOR Cantor formal derivative on slab (col_begin, col_end multiples of 64B)
    void (*formal_deriv_cantor_range)(uint8_t* slab, uint32_t n, size_t stride,
                                      size_t col_begin, size_t col_end) noexcept;
    void (*formal_deriv_cantor_row)(uint8_t* slab, uint32_t r, uint32_t n, size_t stride) noexcept;

    // Optional accelerated SIMD locator ops (defaults to nullptr on portable backends!)
    const R2B32LocatorOps* loc_ops = nullptr;

    // Explicit streaming non-temporal store capability (requires distinct store_mem_nt + sfence).
    bool has_nt_stores = false;

    // Optional GF(2^16)-subfield-factored GF(2^32) residual accumulators (ALGO-08 / XFER-09).
    // All weights in `tw*` lie in GF(2^16) < GF(2^32) (6 byte muls / 4B symbol vs 9).
    // Mandatory P0 wire-layout split:
    //   - `len & ~127`: full 128B GF(2^32) packets [32B b0 | 32B b1 | 32B b2 | 32B b3]
    //     processed as two independent 64B GF(2^16) pairs (b0,b1) and (b2,b3).
    //   - `len & 64`: terminal 64B quarter-lane tail [16B b0 | 16B b1 | 16B b2 | 16B b3]
    //     MUST be processed as two 16B-plane GF(2^16) pairs (b0,b1) and (b2,b3), NEVER
    //     as a 32B-plane GF(2^16) ALTMAP packet!
    // Default to nullptr; orchestrator falls back cleanly to LinTw32 / Tower32Twiddle.
    void (*bary32_accum_1_gf16sub)(uint8_t* __restrict dst0,
                                   const uint8_t* const* __restrict srcs,
                                   const TowerTwiddle* __restrict tw0,
                                   uint32_t count, size_t len,
                                   bool first_batch, bool nt_store) noexcept = nullptr;
    void (*bary32_accum_2_gf16sub)(uint8_t* __restrict dst0,
                                   uint8_t* __restrict dst1,
                                   const uint8_t* const* __restrict srcs,
                                   const TowerTwiddle* __restrict tw0,
                                   const TowerTwiddle* __restrict tw1,
                                   uint32_t count, size_t len,
                                   bool first_batch, bool nt_store) noexcept = nullptr;
    void (*bary32_accum_3_gf16sub)(uint8_t* const* __restrict dsts,
                                   const uint8_t* const* __restrict srcs,
                                   const TowerTwiddle* __restrict tw0,
                                   const TowerTwiddle* __restrict tw1,
                                   const TowerTwiddle* __restrict tw2,
                                   uint32_t count, size_t len,
                                   bool first_batch, bool nt_store) noexcept = nullptr;
    void (*bary32_accum_4_gf16sub)(uint8_t* const* __restrict dsts,
                                   const uint8_t* const* __restrict srcs,
                                   const TowerTwiddle* __restrict tw0,
                                   const TowerTwiddle* __restrict tw1,
                                   const TowerTwiddle* __restrict tw2,
                                   const TowerTwiddle* __restrict tw3,
                                   uint32_t count, size_t len,
                                   bool first_batch, bool nt_store) noexcept = nullptr;

    // Optional multi-output Tower32Twiddle 7-point Toom-2.5 (sqrt(alpha)=0x2E, 5-const-mul) MAC
    // (NW-5 / EXP-3 / S2). Computes dsts[r][off..off+len) ^= sum_{j<count} tws[r][j] * srcs[j][off..off+len)
    // for arbitrary k_out >= 1 (optimal at k_out >= 8 on AVX512_GFNI, k_out >= 4 on AVX512, k_out >= 3 on AVX2).
    // Preconditions: len % 64 == 0, off <= SIZE_MAX - len; dsts[0..k_out) mutually disjoint and
    // disjoint from srcs[0..count) over [off, off + len).
    // Handles full 128B [32B x 4] planar packets + optional 64B [16B x 4] quarter-lane tail,
    // and automatically falls back cleanly if any twiddle uses a non-default (alpha, beta) tower.
    void (*bary32_accum_many)(uint32_t k_out,
                              uint8_t* const* __restrict dsts,
                              const uint8_t* const* __restrict srcs,
                              const Tower32Twiddle* const* __restrict tws,
                              uint32_t count, size_t off, size_t len,
                              bool first_batch, bool nt_store) noexcept = nullptr;

    // Optional deferred-shear / zero-copy egress subset ops for non-GFNI SIMD backends
    // (C-3c; defaults to nullptr -> falls back to `loc_ops` on GFNI tiers). When non-null,
    // MUST populate all 5 callbacks used by deferred-shear & shared egress paths:
    //   tower32_r2_rows_lin, tower32_leaf_lin, tower32_st0_fwd_to_ptrs,
    //   sub_r8_rows, tower32_st0_inv_from_ptrs.
    const R2B32LocatorOps* deferred_shear_ops = nullptr;

    // Optional pre-evaluated 7-point Toom-2.5 GF(2^32) multi-output MAC (default tower only, C-3d W2).
    // `w7_planes[0..6]` point to 7 contiguous [count][8] row-block arrays for `nr in [1..8]` outputs:
    //   w7_planes[p][j * 8 + r] = Toom-2.5 evaluation point p of row r, source j.
    // Preconditions: 1 <= nr <= 8, len % 64 == 0; dsts[0..nr) mutually disjoint and disjoint from srcs.
    void (*bary32_accum_toom7_precomp)(uint32_t nr,
                                       uint8_t* const* __restrict dsts,
                                       const uint8_t* const* __restrict srcs,
                                       const uint8_t* const w7_planes[7],
                                       uint32_t count, size_t off, size_t len,
                                       bool first_batch, bool nt_store) noexcept = nullptr;

    // Optional pre-packed 3-plane GF(2^16)-subfield GF(2^32) multi-output MAC (ALL valid alpha, C-3d W2).
    // `w3_planes[0..2]` point to 3 contiguous [count][8] row-block arrays for `nr in [1..8]` outputs:
    //   w3_planes[0][j * 8 + r] = k0 (w0),
    //   w3_planes[1][j * 8 + r] = k1 (alpha * w1),
    //   w3_planes[2][j * 8 + r] = k2 (w0 ^ w1).
    // Handles full 128B [32B x 4] planar packets + optional 64B [16B x 4] quarter-lane tail.
    // Preconditions: 1 <= nr <= 8, len % 64 == 0; dsts[0..nr) mutually disjoint and disjoint from srcs.
    void (*bary32_accum_sub16_precomp)(uint32_t nr,
                                       uint8_t* const* __restrict dsts,
                                       const uint8_t* const* __restrict srcs,
                                       const uint8_t* const w3_planes[3],
                                       uint32_t count, size_t off, size_t len,
                                       bool first_batch, bool nt_store) noexcept = nullptr;

    // Optional null-safe pointer-fused GF(2^8) radix-4 ingress/egress (C-3c non-GFNI 256-shard DS).
    // Reads s[0..3] (treating nullptr as zero) at src_off, writes 4 dst rows at dst_row_step.
    // Preconditions: dst_base[0..3] (stride dst_row_step >= bytes) mutually disjoint and disjoint
    // from non-null s[0..3] at src_off; non-null d[0..3] (at dst_off) mutually disjoint and
    // disjoint from src_base[0..3] (stride src_row_step >= bytes).
    void (*sub_r4_inv_from_ptrs)(uint8_t* __restrict dst_base, size_t dst_row_step,
                                 const uint8_t* const s[4], size_t src_off, size_t bytes,
                                 uint8_t tw02, uint8_t tw01, uint8_t tw23) noexcept = nullptr;
    void (*sub_r4_fwd_to_ptrs)(uint8_t* const d[4], size_t dst_off,
                               const uint8_t* __restrict src_base, size_t src_row_step, size_t bytes,
                               uint8_t tw02, uint8_t tw01, uint8_t tw23) noexcept = nullptr;

    // Optional fused 2-row-block (9..16 outputs) pre-packed 3-plane GF(2^16)-subfield MAC:
    // computes `ev[3][jb][2]` ONCE per strip and reuses it across block 0 (8 outputs) and
    // block 1 (`nr1 in [1..8]` outputs) with zero extra stack and zero acc reload!
    void (*bary32_accum_sub16_precomp_dual)(uint32_t nr1,
                                            uint8_t* const* __restrict dsts,
                                            const uint8_t* const* __restrict srcs,
                                            const uint8_t* const w3_blk0[3],
                                            const uint8_t* const w3_blk1[3],
                                            uint32_t count, size_t off, size_t len,
                                            bool first_batch, bool nt_store) noexcept = nullptr;

    // Optional native packed-64B quarter-lane S=64 deferred-shear range encoder (M-CH-3).
    // Reads `u8_ptrs` (if non-null) or `vp_ptrs` at `data_base_off` for blocks `[bi_begin, bi_end)`,
    // executes local GF(2^8) stages 0..t_dim-1 + two-level 256 -> 65,536 deferred shears natively
    // in packed-64B [16B b0 | 16B b1 | 16B b2 | 16B b3] layout, and writes T * 64 B into `acc64_out`.
    void (*encode_s64_range)(const uint8_t* const* u8_ptrs,
                             const void* const* vp_ptrs,
                             size_t data_base_off,
                             uint32_t bulk_k,
                             size_t bi_begin,
                             size_t bi_end,
                             uint8_t* __restrict acc64_out,
                             uint8_t* __restrict scratch_8k,
                             const R2B32S64DeferredTables* __restrict tbl,
                             uint32_t pf_dist) noexcept = nullptr;
};

#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
const R2B32KernelTable& r2b32_kernels_avx2_gfni() noexcept;
# if defined(CHEETAH_HAS_AVX512_GFNI)
const R2B32KernelTable& r2b32_kernels_avx512_gfni() noexcept;
# endif
#endif

}  // namespace cheetah_core::r2b32
