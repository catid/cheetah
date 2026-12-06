#pragma once

// Strictly pure-POD, zero-STL kernel table for PhiLCH32 (Regime 2B GF(2^32)
// Double-Subfield-Collapsed Tower-LCH, N <= 4,194,304).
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

#include "fafft/gf65536_tower.hpp"

namespace fafft::r2b32 {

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
};

#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
const R2B32KernelTable& r2b32_kernels_avx2_gfni() noexcept;
#endif

}  // namespace fafft::r2b32
