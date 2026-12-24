/*
    Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
    BSD-3-Clause License — see License.md.

    Isolated ARM64 FEAT_AES Sub-Block Witness Leaf TU (`neon_aes` tier).
      - Uses strictly `AESE` + `AESMC` + `VEOR` (`veorq_u8(vaesmcq_u8(vaeseq_u8(s, zero)), rk)`),
        which is bit-for-bit identical to Intel `AESENC` and portable Scalar AESENC.
      - 2-block (8-accumulator, <= 21 Q-registers, 0 spills) interleaved main loop saturating
        Apple Silicon / Neoverse dual-quad AES pipelines, with 1-block tail.
      - Zero `PMULL64` (.1q), zero SVE, zero SHA3 (`eor3`), zero LSE, zero Q-register spills.
*/

#include "scrub/scrub_kernels.hpp"

#if defined(__aarch64__) || defined(_M_ARM64)
#if defined(_MSC_VER) && !defined(__clang__) && defined(_M_ARM64)
# include <arm64_neon.h>
#else
# include <arm_neon.h>
#endif

#if defined(CHEETAH_SWIFTPM_BUILD) && defined(__clang__) && !defined(__ARM_FEATURE_AES) && !defined(__ARM_FEATURE_CRYPTO)
# pragma clang attribute push(__attribute__((target("aes"))), apply_to=function)
# define CHEETAH_SWIFTPM_POP_ARM_AES 1
# define __ARM_FEATURE_AES 1
#endif

#if !defined(CHEETAH_SWIFTPM_BUILD) && (defined(__ARM_FEATURE_SHA3) || defined(__ARM_FEATURE_SVE) || defined(__ARM_FEATURE_SVE2))
# error "scrub_kernels_arm64_aes.cpp must be compiled with +nosha3+nosve so SHA3/SVE never leak into neon_aes tier"
#endif

namespace {

#if defined(__GNUC__) || defined(__clang__)
# define SCRUB_ARM_AES_INLINE __attribute__((always_inline)) inline
#else
# define SCRUB_ARM_AES_INLINE __forceinline
#endif

SCRUB_ARM_AES_INLINE uint8x16_t aesenc_arm64(uint8x16_t state,
                                             uint8x16_t rk,
                                             uint8x16_t zero) noexcept {
    return veorq_u8(vaesmcq_u8(vaeseq_u8(state, zero)), rk);
}

SCRUB_ARM_AES_INLINE uint8x16_t pack_u64x2_arm64(uint64_t lo, uint64_t hi) noexcept {
    uint8_t buf[16];
    for (unsigned k = 0u; k < 8u; ++k) {
        buf[k]      = static_cast<uint8_t>(lo >> (k * 8u));
        buf[8u + k] = static_cast<uint8_t>(hi >> (k * 8u));
    }
    return vld1q_u8(buf);
}

SCRUB_ARM_AES_INLINE void init_block_lanes_arm64(uint64_t stripe_id,
                                                 size_t block_idx,
                                                 uint32_t shard_idx,
                                                 size_t block_bytes,
                                                 uint8x16_t rk0,
                                                 uint8x16_t rk1,
                                                 uint8x16_t zero,
                                                 uint8x16_t& a0,
                                                 uint8x16_t& a1,
                                                 uint8x16_t& a2,
                                                 uint8x16_t& a3) noexcept {
    using cheetah_internal::scrub::witness_domain_words;
    uint64_t lo0, hi0, lo1, hi1, lo2, hi2, lo3, hi3;
    witness_domain_words(stripe_id, block_idx, shard_idx, block_bytes, 0u, lo0, hi0);
    witness_domain_words(stripe_id, block_idx, shard_idx, block_bytes, 1u, lo1, hi1);
    witness_domain_words(stripe_id, block_idx, shard_idx, block_bytes, 2u, lo2, hi2);
    witness_domain_words(stripe_id, block_idx, shard_idx, block_bytes, 3u, lo3, hi3);
    a0 = aesenc_arm64(aesenc_arm64(pack_u64x2_arm64(lo0, hi0), rk0, zero), rk1, zero);
    a1 = aesenc_arm64(aesenc_arm64(pack_u64x2_arm64(lo1, hi1), rk0, zero), rk1, zero);
    a2 = aesenc_arm64(aesenc_arm64(pack_u64x2_arm64(lo2, hi2), rk0, zero), rk1, zero);
    a3 = aesenc_arm64(aesenc_arm64(pack_u64x2_arm64(lo3, hi3), rk0, zero), rk1, zero);
}

SCRUB_ARM_AES_INLINE void fold_lanes_to_tag_arm64(uint8x16_t a0,
                                                  uint8x16_t a1,
                                                  uint8x16_t a2,
                                                  uint8x16_t a3,
                                                  uint8x16_t rk0,
                                                  uint8x16_t rk1,
                                                  uint8x16_t rk2,
                                                  uint8x16_t rk3,
                                                  uint8x16_t zero,
                                                  uint8_t* dst16) noexcept {
    const uint8x16_t f01 = veorq_u8(aesenc_arm64(a0, rk2, zero), aesenc_arm64(a1, rk3, zero));
    const uint8x16_t f23 = veorq_u8(aesenc_arm64(a2, rk3, zero), aesenc_arm64(a3, rk0, zero));
    const uint8x16_t tag = veorq_u8(
        aesenc_arm64(veorq_u8(aesenc_arm64(f01, rk1, zero), f23), rk2, zero),
        veorq_u8(f01, f23));
    vst1q_u8(dst16, tag);
}

}  // namespace

extern "C" void cheetah_scrub_witness_blocks_arm64_aes(uint64_t stripe_id,
                                                       uint32_t shard_idx,
                                                       const uint8_t* data_base,
                                                       size_t block_lo,
                                                       size_t block_count,
                                                       size_t block_bytes,
                                                       CheetahWitness128* out_tags) noexcept {
    using cheetah_internal::scrub::kWitnessRk;
    const uint8x16_t zero = vdupq_n_u8(0u);
    const uint8x16_t rk0 = vld1q_u8(kWitnessRk[0]);
    const uint8x16_t rk1 = vld1q_u8(kWitnessRk[1]);
    const uint8x16_t rk2 = vld1q_u8(kWitnessRk[2]);
    const uint8x16_t rk3 = vld1q_u8(kWitnessRk[3]);

    size_t i = 0u;
    for (; i + 2u <= block_count; i += 2u) {
        const size_t bA = block_lo + i;
        const uint8_t* pA = data_base + i * block_bytes;
        const uint8_t* pB = pA + block_bytes;

        uint8x16_t a0, a1, a2, a3, b0, b1, b2, b3;
        init_block_lanes_arm64(stripe_id, bA + 0u, shard_idx, block_bytes, rk0, rk1, zero, a0, a1, a2, a3);
        init_block_lanes_arm64(stripe_id, bA + 1u, shard_idx, block_bytes, rk0, rk1, zero, b0, b1, b2, b3);

        for (size_t off = 0u; off < block_bytes; off += 64u) {
            const uint8x16_t mA0 = vld1q_u8(pA + off + 0u);
            const uint8x16_t mA1 = vld1q_u8(pA + off + 16u);
            const uint8x16_t mA2 = vld1q_u8(pA + off + 32u);
            const uint8x16_t mA3 = vld1q_u8(pA + off + 48u);
            const uint8x16_t mB0 = vld1q_u8(pB + off + 0u);
            const uint8x16_t mB1 = vld1q_u8(pB + off + 16u);
            const uint8x16_t mB2 = vld1q_u8(pB + off + 32u);
            const uint8x16_t mB3 = vld1q_u8(pB + off + 48u);

            a0 = aesenc_arm64(veorq_u8(a0, mA0), rk1, zero);
            a1 = aesenc_arm64(veorq_u8(a1, mA1), rk1, zero);
            a2 = aesenc_arm64(veorq_u8(a2, mA2), rk1, zero);
            a3 = aesenc_arm64(veorq_u8(a3, mA3), rk1, zero);
            b0 = aesenc_arm64(veorq_u8(b0, mB0), rk1, zero);
            b1 = aesenc_arm64(veorq_u8(b1, mB1), rk1, zero);
            b2 = aesenc_arm64(veorq_u8(b2, mB2), rk1, zero);
            b3 = aesenc_arm64(veorq_u8(b3, mB3), rk1, zero);

            a0 = veorq_u8(aesenc_arm64(a0, rk2, zero), mA0);
            a1 = veorq_u8(aesenc_arm64(a1, rk2, zero), mA1);
            a2 = veorq_u8(aesenc_arm64(a2, rk2, zero), mA2);
            a3 = veorq_u8(aesenc_arm64(a3, rk2, zero), mA3);
            b0 = veorq_u8(aesenc_arm64(b0, rk2, zero), mB0);
            b1 = veorq_u8(aesenc_arm64(b1, rk2, zero), mB1);
            b2 = veorq_u8(aesenc_arm64(b2, rk2, zero), mB2);
            b3 = veorq_u8(aesenc_arm64(b3, rk2, zero), mB3);
        }

        fold_lanes_to_tag_arm64(a0, a1, a2, a3, rk0, rk1, rk2, rk3, zero, out_tags[i + 0u].bytes);
        fold_lanes_to_tag_arm64(b0, b1, b2, b3, rk0, rk1, rk2, rk3, zero, out_tags[i + 1u].bytes);
    }

    for (; i < block_count; ++i) {
        const size_t b = block_lo + i;
        const uint8_t* ptr = data_base + i * block_bytes;

        uint8x16_t a0, a1, a2, a3;
        init_block_lanes_arm64(stripe_id, b, shard_idx, block_bytes, rk0, rk1, zero, a0, a1, a2, a3);

        for (size_t off = 0u; off < block_bytes; off += 64u) {
            const uint8x16_t m0 = vld1q_u8(ptr + off + 0u);
            const uint8x16_t m1 = vld1q_u8(ptr + off + 16u);
            const uint8x16_t m2 = vld1q_u8(ptr + off + 32u);
            const uint8x16_t m3 = vld1q_u8(ptr + off + 48u);

            a0 = veorq_u8(aesenc_arm64(aesenc_arm64(veorq_u8(a0, m0), rk1, zero), rk2, zero), m0);
            a1 = veorq_u8(aesenc_arm64(aesenc_arm64(veorq_u8(a1, m1), rk1, zero), rk2, zero), m1);
            a2 = veorq_u8(aesenc_arm64(aesenc_arm64(veorq_u8(a2, m2), rk1, zero), rk2, zero), m2);
            a3 = veorq_u8(aesenc_arm64(aesenc_arm64(veorq_u8(a3, m3), rk1, zero), rk2, zero), m3);
        }

        fold_lanes_to_tag_arm64(a0, a1, a2, a3, rk0, rk1, rk2, rk3, zero, out_tags[i].bytes);
    }
}

#if defined(CHEETAH_SWIFTPM_POP_ARM_AES)
# undef __ARM_FEATURE_AES
# undef CHEETAH_SWIFTPM_POP_ARM_AES
# pragma clang attribute pop
#endif

#endif
