#pragma once

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>

#include "../cheetah_compiler.hpp"

#if defined(CHEETAH_HAS_AVX2_GFNI_INTRINSICS)
#include <immintrin.h>
#if !defined(CHEETAH_ALLOW_AVX512_LEAF) && \
    (defined(__AVX512F__) || defined(__AVX512VL__) || defined(__AVX512BW__) || \
     defined(__AVX512DQ__) || defined(__AVX512CD__))
#error "core/gf256.hpp forbids AVX-512 / EVEX instructions (-mno-avx512f ...)"
#endif
#endif

namespace cheetah_core {

namespace detail_gf256 {
static inline constexpr uint8_t parity8_swar(uint8_t v) noexcept {
    v ^= static_cast<uint8_t>(v >> 4u);
    return static_cast<uint8_t>((0x6996u >> (v & 0x0Fu)) & 1u);
}
}  // namespace detail_gf256


// ============================================================================
// GF(2^8) = F_2[x] / (x^8 + x^4 + x^3 + x^2 + 1)  (standard RS poly 0x11D)
// Primitive monomial generator 0x02 (ord(0x02) = 255), deg(r) = 4 minimal
// 2-step ARM64 PMULL.P8 reduction, Tr_{0x11D}(0x20) == 1.
// ============================================================================

inline constexpr uint16_t kGF256Poly = 0x11D;
inline constexpr uint8_t kGF256Generator = 0x02;  // Primitive element (order 255)

static inline constexpr uint8_t gf256_add(uint8_t a, uint8_t b) noexcept {
    return static_cast<uint8_t>(a ^ b);
}

static inline constexpr uint8_t gf256_sub(uint8_t a, uint8_t b) noexcept {
    return static_cast<uint8_t>(a ^ b);
}

// Reference bit-by-bit multiplication modulo x^8 + x^4 + x^3 + x^2 + 1 (0x11D).
static inline constexpr uint8_t gf256_mul_slow(uint8_t a, uint8_t b) noexcept {
    uint8_t acc = 0;
    uint8_t cur = a;
    for (int i = 0; i < 8; ++i) {
        if ((b >> i) & 1u) {
            acc = static_cast<uint8_t>(acc ^ cur);
        }
        const bool hi = (cur & 0x80u) != 0;
        cur = static_cast<uint8_t>(cur << 1);
        if (hi) {
            cur = static_cast<uint8_t>(cur ^ 0x1Du);
        }
    }
    return acc;
}

static inline constexpr uint8_t gf256_pow_slow(uint8_t base, uint32_t exp) noexcept {
    if (exp == 0) {
        return 1;
    }
    if (base == 0) {
        return 0;
    }
    exp %= 255u;
    uint8_t result = 1;
    uint8_t b = base;
    while (exp > 0) {
        if (exp & 1u) {
            result = gf256_mul_slow(result, b);
        }
        b = gf256_mul_slow(b, b);
        exp >>= 1;
    }
    return result;
}

static inline constexpr uint8_t gf256_inv_slow(uint8_t a) noexcept {
    return (a == 0) ? 0 : gf256_pow_slow(a, 254u);
}

// Absolute trace Tr_{GF(2^8)/F_2}(a) = sum_{i=0..7} a^{2^i} in {0, 1}.
static inline constexpr uint8_t gf256_trace_slow(uint8_t a) noexcept {
    uint8_t acc = a;
    uint8_t cur = a;
    for (int i = 1; i < 8; ++i) {
        cur = gf256_mul_slow(cur, cur);
        acc = static_cast<uint8_t>(acc ^ cur);
    }
    return acc;
}

struct GF256Tables {
    uint8_t exp_table[512]{};
    uint8_t log_table[256]{};
    uint8_t inv_table[256]{};
    uint8_t trace_table[256]{};
    uint8_t trace_mask = 0;
};

static inline constexpr GF256Tables make_gf256_tables() noexcept {
    GF256Tables t{};
    uint8_t cur = 1;
    for (uint16_t i = 0; i < 255; ++i) {
        t.exp_table[i] = cur;
        t.exp_table[i + 255] = cur;
        t.log_table[cur] = static_cast<uint8_t>(i);
        cur = gf256_mul_slow(cur, kGF256Generator);
    }
    // Pad tail slots [510, 511] cleanly.
    t.exp_table[510] = t.exp_table[0];
    t.exp_table[511] = t.exp_table[1];
    t.log_table[0] = 0;

    t.inv_table[0] = 0;
    for (uint16_t a = 1; a < 256; ++a) {
        const uint8_t lg = t.log_table[a];
        t.inv_table[a] = t.exp_table[255u - lg];
    }

    uint8_t mask = 0;
    for (int bit = 0; bit < 8; ++bit) {
        if (gf256_trace_slow(static_cast<uint8_t>(1u << bit)) != 0) {
            mask = static_cast<uint8_t>(mask | (1u << bit));
        }
    }
    t.trace_mask = mask;
    for (uint16_t a = 0; a < 256; ++a) {
        t.trace_table[a] = detail_gf256::parity8_swar(static_cast<uint8_t>(a & mask));
    }
    return t;
}

inline constexpr GF256Tables kGF256Tables = make_gf256_tables();
inline constexpr uint8_t kGF256TraceMask = kGF256Tables.trace_mask;

static inline constexpr uint8_t gf256_mul(uint8_t a, uint8_t b) noexcept {
    if (a == 0 || b == 0) {
        return 0;
    }
    const uint16_t sum =
        static_cast<uint16_t>(kGF256Tables.log_table[a]) +
        static_cast<uint16_t>(kGF256Tables.log_table[b]);
    return kGF256Tables.exp_table[sum];
}

static inline constexpr uint8_t gf256_square(uint8_t a) noexcept {
    if (a == 0) {
        return 0;
    }
    const uint16_t dbl = static_cast<uint16_t>(kGF256Tables.log_table[a]) * 2u;
    return kGF256Tables.exp_table[dbl];
}

static inline constexpr uint8_t gf256_inv(uint8_t a) noexcept {
    return kGF256Tables.inv_table[a];
}

static inline constexpr uint8_t gf256_div(uint8_t a, uint8_t b) noexcept {
    assert(b != 0 && "GF(2^8) division by zero");
    if (a == 0 || b == 0) {
        return 0;
    }
    const uint16_t idx =
        static_cast<uint16_t>(kGF256Tables.log_table[a]) + 255u -
        static_cast<uint16_t>(kGF256Tables.log_table[b]);
    return kGF256Tables.exp_table[idx];
}

static inline constexpr uint8_t gf256_pow(uint8_t a, uint32_t exp) noexcept {
    if (exp == 0) {
        return 1;
    }
    if (a == 0) {
        return 0;
    }
    const uint32_t lg = kGF256Tables.log_table[a];
    const uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(lg) * exp) % 255ULL);
    return kGF256Tables.exp_table[e];
}

static inline constexpr uint8_t gf256_trace(uint8_t a) noexcept {
    return kGF256Tables.trace_table[a];
}

// ============================================================================
// Subfield F_4 = {0, 1, w, w^2} inside GF(2^8) (w^2 + w + 1 = 0, w^3 = 1).
// ============================================================================

inline constexpr uint8_t kF4_0 = 0x00;
inline constexpr uint8_t kF4_1 = 0x01;
inline constexpr uint8_t kF4_W = gf256_pow(kGF256Generator, 170u);   // 0xD7 (Pascal shift image of 0xBC)
inline constexpr uint8_t kF4_W2 = gf256_pow(kGF256Generator, 85u);   // 0xD6

static_assert(kF4_W == 0xD7u);
static_assert(kF4_W2 == 0xD6u);
static_assert((kF4_W ^ kF4_W2) == 1);
static_assert(gf256_mul(kF4_W, kF4_W) == kF4_W2);
static_assert(gf256_mul(kF4_W2, kF4_W2) == kF4_W);
static_assert(gf256_mul(kF4_W, kF4_W2) == 1);

// Canonical Cantor-8 basis in GF(2^8)/0x11D:
//   v_0 = 1, v_i^2 ^ v_i = v_{i-1}, s_j(v_j) == 1, s_j(v_{j+1}) == kF4_W, Tr(v_7) == 1.
inline constexpr std::array<uint8_t, 8> kCantor8 = {
    0x01u, 0xD7u, 0x4Eu, 0x0Au, 0xC5u, 0x48u, 0x09u, 0xFAu};

static_assert(kCantor8[0] == 1u && gf256_trace(kCantor8[7]) == 1u);
static_assert((gf256_square(kCantor8[1]) ^ kCantor8[1]) == kCantor8[0]);
static_assert((gf256_square(kCantor8[2]) ^ kCantor8[2]) == kCantor8[1]);
static_assert((gf256_square(kCantor8[3]) ^ kCantor8[3]) == kCantor8[2]);
static_assert((gf256_square(kCantor8[4]) ^ kCantor8[4]) == kCantor8[3]);
static_assert((gf256_square(kCantor8[5]) ^ kCantor8[5]) == kCantor8[4]);
static_assert((gf256_square(kCantor8[6]) ^ kCantor8[6]) == kCantor8[5]);
static_assert((gf256_square(kCantor8[7]) ^ kCantor8[7]) == kCantor8[6]);

static inline constexpr bool gf256_is_f4(uint8_t a) noexcept {
    return a == kF4_0 || a == kF4_1 || a == kF4_W || a == kF4_W2;
}

static inline constexpr bool gf256_is_f4_primitive(uint8_t a) noexcept {
    return a == kF4_W || a == kF4_W2;
}

// ============================================================================
// GL_8(F_2) 8x8 linear matrix <-> VGF2P8AFFINEQB 64-bit matrix encoding.
//
// Intel/AMD SDM specification of _mm256_gf2p8affine_epi64_epi8(x, M, imm8):
//   For each output bit i in 0..7 (0 = LSB, 7 = MSB):
//     out.bit[i] = parity( M.byte[7 - i] & x ) ^ imm8.bit[i]
//   where M.byte[k] = (M >> (8 * k)) & 0xFF.
// ============================================================================

inline constexpr uint64_t kGF256AffineIdentity = 0x0102040810204080ULL;

// Pack row masks rows[0..7] (rows[i] drives output bit i, 0=LSB..7=MSB) into
// the 64-bit VGF2P8AFFINEQB qword format.
[[maybe_unused]] static inline constexpr uint64_t gf256_rows_to_affine_mat(const std::array<uint8_t, 8>& rows) noexcept {
    uint64_t mat = 0;
    for (int out_bit = 0; out_bit < 8; ++out_bit) {
        const int byte_idx = 7 - out_bit;
        mat |= static_cast<uint64_t>(rows[static_cast<std::size_t>(out_bit)]) << (8 * byte_idx);
    }
    return mat;
}

[[maybe_unused]] static inline constexpr std::array<uint8_t, 8> gf256_affine_mat_to_rows(uint64_t mat) noexcept {
    std::array<uint8_t, 8> rows{};
    for (int out_bit = 0; out_bit < 8; ++out_bit) {
        const int byte_idx = 7 - out_bit;
        rows[static_cast<std::size_t>(out_bit)] = static_cast<uint8_t>((mat >> (8 * byte_idx)) & 0xFFu);
    }
    return rows;
}

// Pack column images cols[k] = T(1 << k) (k = 0..7) of an F_2-linear map T
// into the 64-bit VGF2P8AFFINEQB qword format.
[[maybe_unused]] static inline constexpr uint64_t gf256_cols_to_affine_mat(const std::array<uint8_t, 8>& cols) noexcept {
    std::array<uint8_t, 8> rows{};
    for (int out_bit = 0; out_bit < 8; ++out_bit) {
        uint8_t row = 0;
        for (int in_bit = 0; in_bit < 8; ++in_bit) {
            if ((cols[static_cast<std::size_t>(in_bit)] >> out_bit) & 1u) {
                row = static_cast<uint8_t>(row | (1u << in_bit));
            }
        }
        rows[static_cast<std::size_t>(out_bit)] = row;
    }
    return gf256_rows_to_affine_mat(rows);
}

// Exact scalar evaluator matching _mm256_gf2p8affine_epi64_epi8(x, mat, imm8).
[[maybe_unused]] static inline constexpr uint8_t gf256_affine_eval_scalar(uint8_t x, uint64_t mat, uint8_t imm8 = 0) noexcept {
    uint8_t out = 0;
    for (int out_bit = 0; out_bit < 8; ++out_bit) {
        const int byte_idx = 7 - out_bit;
        const uint8_t row = static_cast<uint8_t>((mat >> (8 * byte_idx)) & 0xFFu);
        const unsigned p = static_cast<unsigned>(detail_gf256::parity8_swar(static_cast<uint8_t>(row & x)));
        const unsigned c = static_cast<unsigned>((imm8 >> out_bit) & 1u);
        out = static_cast<uint8_t>(out | ((p ^ c) << out_bit));
    }
    return out;
}

[[maybe_unused]] static inline constexpr std::array<uint8_t, 8> gf256_affine_mat_to_cols(uint64_t mat) noexcept {
    std::array<uint8_t, 8> cols{};
    for (int in_bit = 0; in_bit < 8; ++in_bit) {
        cols[static_cast<std::size_t>(in_bit)] =
            gf256_affine_eval_scalar(static_cast<uint8_t>(1u << in_bit), mat, 0);
    }
    return cols;
}

// Convert any F_2-linear callable fn(uint8_t) -> uint8_t to VGF2P8AFFINEQB mat.
template <typename Fn>
[[maybe_unused]] static inline constexpr uint64_t gf256_linear_fn_to_affine_mat(Fn&& fn) noexcept {
    std::array<uint8_t, 8> cols{};
    for (int k = 0; k < 8; ++k) {
        cols[static_cast<std::size_t>(k)] = fn(static_cast<uint8_t>(1u << k));
    }
    return gf256_cols_to_affine_mat(cols);
}

// Build the VGF2P8AFFINEQB matrix representing x -> gf256_mul(c, x).
[[maybe_unused]] static inline constexpr uint64_t gf256_mul_const_to_affine_mat(uint8_t c) noexcept {
    std::array<uint8_t, 8> cols{};
    for (int k = 0; k < 8; ++k) {
        cols[static_cast<std::size_t>(k)] = gf256_mul(c, static_cast<uint8_t>(1u << k));
    }
    return gf256_cols_to_affine_mat(cols);
}

// Compose two linear maps: result(x) = outer_mat(inner_mat(x)).
[[maybe_unused]] static inline constexpr uint64_t gf256_affine_compose(uint64_t outer_mat, uint64_t inner_mat) noexcept {
    std::array<uint8_t, 8> cols{};
    for (int k = 0; k < 8; ++k) {
        const uint8_t mid = gf256_affine_eval_scalar(static_cast<uint8_t>(1u << k), inner_mat, 0);
        cols[static_cast<std::size_t>(k)] = gf256_affine_eval_scalar(mid, outer_mat, 0);
    }
    return gf256_cols_to_affine_mat(cols);
}

// Exact F_2 rank (0..8) of an 8x8 linear matrix.
[[maybe_unused]] static inline constexpr int gf256_affine_rank(uint64_t mat) noexcept {
    auto rows = gf256_affine_mat_to_rows(mat);
    int rank = 0;
    for (int col = 0; col < 8 && rank < 8; ++col) {
        int pivot = -1;
        for (int r = rank; r < 8; ++r) {
            if ((rows[static_cast<std::size_t>(r)] >> col) & 1u) {
                pivot = r;
                break;
            }
        }
        if (pivot < 0) {
            continue;
        }
        const uint8_t tmp = rows[static_cast<std::size_t>(rank)];
        rows[static_cast<std::size_t>(rank)] = rows[static_cast<std::size_t>(pivot)];
        rows[static_cast<std::size_t>(pivot)] = tmp;
        for (int r = 0; r < 8; ++r) {
            if (r != rank && ((rows[static_cast<std::size_t>(r)] >> col) & 1u)) {
                rows[static_cast<std::size_t>(r)] = static_cast<uint8_t>(
                    rows[static_cast<std::size_t>(r)] ^ rows[static_cast<std::size_t>(rank)]);
            }
        }
        ++rank;
    }
    return rank;
}

// Invert a GL_8(F_2) linear matrix. Returns true iff invertible.
[[maybe_unused]] static inline constexpr bool gf256_affine_invert(uint64_t mat, uint64_t& inv_out) noexcept {
    auto a = gf256_affine_mat_to_rows(mat);
    std::array<uint8_t, 8> inv{};
    for (int i = 0; i < 8; ++i) {
        inv[static_cast<std::size_t>(i)] = static_cast<uint8_t>(1u << i);
    }

    for (int col = 0; col < 8; ++col) {
        int pivot = -1;
        for (int r = col; r < 8; ++r) {
            if ((a[static_cast<std::size_t>(r)] >> col) & 1u) {
                pivot = r;
                break;
            }
        }
        if (pivot < 0) {
            return false;
        }
        if (pivot != col) {
            const uint8_t ta = a[static_cast<std::size_t>(col)];
            a[static_cast<std::size_t>(col)] = a[static_cast<std::size_t>(pivot)];
            a[static_cast<std::size_t>(pivot)] = ta;
            const uint8_t ti = inv[static_cast<std::size_t>(col)];
            inv[static_cast<std::size_t>(col)] = inv[static_cast<std::size_t>(pivot)];
            inv[static_cast<std::size_t>(pivot)] = ti;
        }
        for (int r = 0; r < 8; ++r) {
            if (r != col && ((a[static_cast<std::size_t>(r)] >> col) & 1u)) {
                a[static_cast<std::size_t>(r)] = static_cast<uint8_t>(
                    a[static_cast<std::size_t>(r)] ^ a[static_cast<std::size_t>(col)]);
                inv[static_cast<std::size_t>(r)] = static_cast<uint8_t>(
                    inv[static_cast<std::size_t>(r)] ^ inv[static_cast<std::size_t>(col)]);
            }
        }
    }

    inv_out = gf256_rows_to_affine_mat(inv);
    return true;
}

static_assert(gf256_rows_to_affine_mat({0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80}) ==
              kGF256AffineIdentity);
static_assert(gf256_cols_to_affine_mat({0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80}) ==
              kGF256AffineIdentity);
static_assert(gf256_affine_rank(kGF256AffineIdentity) == 8);

// Self-inverse Pascal shift ring isomorphism T == T^{-1}: GF(2^8)/0x11D <-> GF(2^8)/0x11B
// (Y -> X + 1 satisfies P_11D(X + 1) == P_11B(X), so T^2 = I).
inline constexpr uint64_t kPascalIso11B11D = 0xFFAACC88F0A0C080ULL;

struct GF256MulMat11DTable {
    uint64_t elems[256];
    constexpr CHEETAH_FORCE_INLINE uint64_t operator[](std::size_t idx) const noexcept {
        return elems[idx];
    }
};

[[maybe_unused]] static inline constexpr GF256MulMat11DTable make_gf256_mul_mat_11d() noexcept {
    GF256MulMat11DTable mats{};
    for (uint32_t c = 0u; c < 256u; ++c) {
        mats.elems[c] = gf256_mul_const_to_affine_mat(static_cast<uint8_t>(c));
    }
    return mats;
}

// 2 KiB compile-time .rodata table of VGF2P8AFFINEQB 64-bit multiplication matrices
// for GF(2^8) mod 0x11D (zero .init_array, zero -O0 std::array::operator[] COMDAT).
inline constexpr GF256MulMat11DTable kGF256MulMat11D = make_gf256_mul_mat_11d();

static_assert(kGF256MulMat11D[0x00u] == 0ULL);
static_assert(kGF256MulMat11D[0x01u] == kGF256AffineIdentity);
static_assert(gf256_affine_compose(kPascalIso11B11D, kPascalIso11B11D) == kGF256AffineIdentity);
static_assert(gf256_mul(0x53u, 0x8Cu) == 1u);
static_assert(gf256_affine_eval_scalar(0x53u, kGF256MulMat11D[0x8Cu], 0u) == 1u);

[[maybe_unused]] static inline consteval bool verify_pascal_iso_homomorphism() noexcept {
    auto mul_gfni_poly = [](uint8_t a, uint8_t b) constexpr noexcept -> uint8_t {
        uint8_t p = 0u;
        for (int bit = 0; bit < 8; ++bit) {
            if ((b & 1u) != 0u) p = static_cast<uint8_t>(p ^ a);
            const uint8_t hi = static_cast<uint8_t>(a & 0x80u);
            a = static_cast<uint8_t>(a << 1u);
            if (hi != 0u) a = static_cast<uint8_t>(a ^ 0x1Bu);
            b = static_cast<uint8_t>(b >> 1u);
        }
        return p;
    };
    if (gf256_affine_rank(kPascalIso11B11D) != 8) return false;
    if (gf256_affine_eval_scalar(0x01u, kPascalIso11B11D, 0u) != 0x01u) return false;
    for (int i = 0; i < 8; ++i) {
        const uint8_t bi = static_cast<uint8_t>(1u << i);
        const uint8_t ti = gf256_affine_eval_scalar(bi, kPascalIso11B11D, 0u);
        if (gf256_affine_eval_scalar(ti, kPascalIso11B11D, 0u) != bi) return false;
        for (int j = 0; j < 8; ++j) {
            const uint8_t bj = static_cast<uint8_t>(1u << j);
            const uint8_t tj = gf256_affine_eval_scalar(bj, kPascalIso11B11D, 0u);
            if (gf256_affine_eval_scalar(static_cast<uint8_t>(bi ^ bj), kPascalIso11B11D, 0u) !=
                static_cast<uint8_t>(ti ^ tj)) {
                return false;
            }
            if (gf256_affine_eval_scalar(gf256_mul(bi, bj), kPascalIso11B11D, 0u) !=
                mul_gfni_poly(ti, tj)) {
                return false;
            }
            if (gf256_affine_eval_scalar(mul_gfni_poly(bi, bj), kPascalIso11B11D, 0u) !=
                gf256_mul(ti, tj)) {
                return false;
            }
        }
    }
    return true;
}
static_assert(verify_pascal_iso_homomorphism(),
              "kPascalIso11B11D must be a self-inverse GF(2^8) field isomorphism across all 8x8 basis pairs");

// ============================================================================
// Strict AVX2 + VEX GFNI SIMD primitives (128/256-bit) over GF(2^8) mod 0x11D
// ============================================================================
#if defined(CHEETAH_HAS_AVX2_GFNI_INTRINSICS)

static CHEETAH_FORCE_INLINE __m256i gf256_broadcast_u8(uint8_t c) noexcept {
    return _mm256_set1_epi8(static_cast<char>(c));
}

static CHEETAH_FORCE_INLINE __m256i gf256_affine_broadcast(uint64_t mat) noexcept {
    return _mm256_set1_epi64x(static_cast<long long>(mat));
}

static CHEETAH_FORCE_INLINE __m128i gf256_mulmat_128(uint8_t c) noexcept {
    return _mm_set1_epi64x(static_cast<long long>(kGF256MulMat11D[c]));
}

static CHEETAH_FORCE_INLINE __m256i gf256_mulmat_256(uint8_t c) noexcept {
    return _mm256_set1_epi64x(static_cast<long long>(kGF256MulMat11D[c]));
}

static CHEETAH_FORCE_INLINE __m128i gf256_mul_m128(__m128i v, __m128i mat) noexcept {
    return _mm_gf2p8affine_epi64_epi8(v, mat, 0);
}

static CHEETAH_FORCE_INLINE __m256i gf256_mul_m256(__m256i v, __m256i mat) noexcept {
    return _mm256_gf2p8affine_epi64_epi8(v, mat, 0);
}

static CHEETAH_FORCE_INLINE __m128i gf256_mul_c128(__m128i v, uint8_t c) noexcept {
    return _mm_gf2p8affine_epi64_epi8(v, gf256_mulmat_128(c), 0);
}

static CHEETAH_FORCE_INLINE __m256i gf256_mul_c256(__m256i v, uint8_t c) noexcept {
    return _mm256_gf2p8affine_epi64_epi8(v, gf256_mulmat_256(c), 0);
}

static CHEETAH_FORCE_INLINE __m128i gf256_mul_dyn_128(__m128i a, __m128i b) noexcept {
    const __m128i iso = _mm_set1_epi64x(static_cast<long long>(kPascalIso11B11D));
    return _mm_gf2p8affine_epi64_epi8(
        _mm_gf2p8mul_epi8(_mm_gf2p8affine_epi64_epi8(a, iso, 0),
                          _mm_gf2p8affine_epi64_epi8(b, iso, 0)),
        iso, 0);
}

static CHEETAH_FORCE_INLINE __m256i gf256_mul_dyn_256(__m256i a, __m256i b) noexcept {
    const __m256i iso = _mm256_set1_epi64x(static_cast<long long>(kPascalIso11B11D));
    return _mm256_gf2p8affine_epi64_epi8(
        _mm256_gf2p8mul_epi8(_mm256_gf2p8affine_epi64_epi8(a, iso, 0),
                             _mm256_gf2p8affine_epi64_epi8(b, iso, 0)),
        iso, 0);
}

static CHEETAH_FORCE_INLINE __m128i gf256_inv_dyn_128(__m128i a) noexcept {
    const __m128i iso = _mm_set1_epi64x(static_cast<long long>(kPascalIso11B11D));
    return _mm_gf2p8affineinv_epi64_epi8(_mm_gf2p8affine_epi64_epi8(a, iso, 0), iso, 0);
}

static CHEETAH_FORCE_INLINE __m256i gf256_mul_vec(__m256i a, __m256i b) noexcept {
    return gf256_mul_dyn_256(a, b);
}

static CHEETAH_FORCE_INLINE __m256i gf256_mul_const_vec(__m256i a, uint8_t c) noexcept {
    return gf256_mul_c256(a, c);
}

#if defined(CHEETAH_ALLOW_AVX512_LEAF) && defined(CHEETAH_HAS_AVX512_GFNI_INTRINSICS)
static CHEETAH_FORCE_INLINE __m512i gf256_mulmat_512(uint8_t c) noexcept {
    return _mm512_set1_epi64(static_cast<long long>(kGF256MulMat11D[c]));
}

static CHEETAH_FORCE_INLINE __m512i gf256_mul_m512(__m512i v, __m512i mat) noexcept {
    return _mm512_gf2p8affine_epi64_epi8(v, mat, 0);
}

static CHEETAH_FORCE_INLINE __m512i gf256_mul_c512(__m512i v, uint8_t c) noexcept {
    return _mm512_gf2p8affine_epi64_epi8(v, gf256_mulmat_512(c), 0);
}

static CHEETAH_FORCE_INLINE __m512i gf256_mul_dyn_512(__m512i a, __m512i b) noexcept {
    const __m512i iso = _mm512_set1_epi64(static_cast<long long>(kPascalIso11B11D));
    return _mm512_gf2p8affine_epi64_epi8(
        _mm512_gf2p8mul_epi8(_mm512_gf2p8affine_epi64_epi8(a, iso, 0),
                             _mm512_gf2p8affine_epi64_epi8(b, iso, 0)),
        iso, 0);
}
#endif  // defined(CHEETAH_ALLOW_AVX512_LEAF) && defined(CHEETAH_HAS_AVX512_GFNI_INTRINSICS)

template <int Imm8 = 0>
static CHEETAH_FORCE_INLINE __m256i gf256_affine_vec(__m256i x,
                                                     __m256i mat_vec) noexcept {
    static_assert(Imm8 >= 0 && Imm8 <= 255, "VGF2P8AFFINEQB imm8 must be in [0, 255]");
    return _mm256_gf2p8affine_epi64_epi8(x, mat_vec, Imm8);
}

static CHEETAH_FORCE_INLINE __m256i gf256_linear_vec(__m256i x,
                                                     __m256i mat_vec) noexcept {
    return _mm256_gf2p8affine_epi64_epi8(x, mat_vec, 0);
}

static CHEETAH_FORCE_INLINE __m256i gf256_affine_runtime_vec(
    __m256i x, __m256i mat_vec, __m256i imm_vec) noexcept {
    return _mm256_xor_si256(_mm256_gf2p8affine_epi64_epi8(x, mat_vec, 0), imm_vec);
}

#endif  // defined(CHEETAH_HAS_AVX2_GFNI_INTRINSICS)

}  // namespace cheetah_core
