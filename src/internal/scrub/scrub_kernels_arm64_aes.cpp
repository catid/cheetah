/*
    Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
    BSD-3-Clause License — see License.md.

    Isolated ARM64 FEAT_AES Sub-Block Witness Leaf TU (`neon_aes` tier).
      - Uses strictly `AESE` + `AESMC` + `VEOR` (`veorq_u8(vaesmcq_u8(vaeseq_u8(s, zero)), rk)`),
        which is bit-for-bit identical to Intel `AESENC` and portable Scalar AESENC.
      - Zero `PMULL64` (.1q), zero SVE, zero SHA3 (`eor3`), zero LSE, zero Q-register spills.
*/

#include "scrub/scrub_kernels.hpp"

#if defined(__aarch64__) || defined(_M_ARM64)
# include <arm_neon.h>
# include <cstring>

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

SCRUB_ARM_AES_INLINE void domain_words_arm64(uint64_t stripe_id,
                                             size_t block_idx,
                                             uint32_t shard_idx,
                                             size_t block_bytes,
                                             uint32_t lane,
                                             uint64_t& out_lo,
                                             uint64_t& out_hi) noexcept {
    out_lo = stripe_id ^
             (static_cast<uint64_t>(shard_idx) * 0x9E3779B97F4A7C15ULL) ^
             (static_cast<uint64_t>(lane) * 0xD1B54A32D192ED03ULL);
    out_hi = static_cast<uint64_t>(block_idx) ^
             (static_cast<uint64_t>(block_bytes) << 32u) ^
             (static_cast<uint64_t>(lane ^ 5u) * 0x94D049BB133111EBULL);
}

}  // namespace

extern "C" void cheetah_scrub_witness_blocks_arm64_aes(uint64_t stripe_id,
                                                       uint32_t shard_idx,
                                                       const uint8_t* shard_base,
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

    for (size_t i = 0u; i < block_count; ++i) {
        const size_t b = block_lo + i;
        const uint8_t* ptr = shard_base + b * block_bytes;

        uint64_t lo0, hi0, lo1, hi1, lo2, hi2, lo3, hi3;
        domain_words_arm64(stripe_id, b, shard_idx, block_bytes, 0u, lo0, hi0);
        domain_words_arm64(stripe_id, b, shard_idx, block_bytes, 1u, lo1, hi1);
        domain_words_arm64(stripe_id, b, shard_idx, block_bytes, 2u, lo2, hi2);
        domain_words_arm64(stripe_id, b, shard_idx, block_bytes, 3u, lo3, hi3);

        uint8x16_t a0 = aesenc_arm64(aesenc_arm64(pack_u64x2_arm64(lo0, hi0), rk0, zero), rk1, zero);
        uint8x16_t a1 = aesenc_arm64(aesenc_arm64(pack_u64x2_arm64(lo1, hi1), rk0, zero), rk1, zero);
        uint8x16_t a2 = aesenc_arm64(aesenc_arm64(pack_u64x2_arm64(lo2, hi2), rk0, zero), rk1, zero);
        uint8x16_t a3 = aesenc_arm64(aesenc_arm64(pack_u64x2_arm64(lo3, hi3), rk0, zero), rk1, zero);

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

        const uint8x16_t f01 = veorq_u8(aesenc_arm64(a0, rk2, zero), aesenc_arm64(a1, rk3, zero));
        const uint8x16_t f23 = veorq_u8(aesenc_arm64(a2, rk3, zero), aesenc_arm64(a3, rk0, zero));
        const uint8x16_t tag = veorq_u8(
            aesenc_arm64(veorq_u8(aesenc_arm64(f01, rk1, zero), f23), rk2, zero),
            veorq_u8(f01, f23));

        vst1q_u8(out_tags[i].bytes, tag);
    }
}
#endif
