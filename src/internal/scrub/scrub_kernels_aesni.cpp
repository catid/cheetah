/*
    Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
    BSD-3-Clause License — see License.md.

    Isolated x86-64 SSE2 + AES-NI Sub-Block Witness Leaf TU (`aesni` tier).
      - Compiled strictly with `-march=x86-64 -msse2 -maes` (zero VEX/AVX/EVEX/GFNI/BMI/POPCNT/FMA).
      - 2-block (8-accumulator, <= 14 XMM registers, 0 spills) interleaved main loop breaking the
        8-cycle AESENC round dependency chain across dual AES pipes, with 1-block tail.
      - Single exported non-weak symbol `cheetah_scrub_witness_blocks_aesni`.
*/

#include "scrub/scrub_kernels.hpp"

#if defined(__x86_64__) || defined(_M_X64)

#if !defined(CHEETAH_SWIFTPM_BUILD) && \
    (defined(__AVX__) || defined(__AVX2__) || defined(__AVX512F__) || defined(__SSSE3__) || \
     defined(__SSE4_1__) || defined(__GFNI__) || defined(__PCLMUL__))
# error "scrub_kernels_aesni.cpp must be compiled strictly at SSE2 + AES-NI without AVX/SSE4/GFNI"
#endif

#if defined(CHEETAH_SWIFTPM_BUILD) && defined(__clang__) && !defined(__AES__)
# pragma clang attribute push(__attribute__((target("aes"))), apply_to=function)
# define CHEETAH_SWIFTPM_POP_AESNI 1
# define __AES__ 1
#endif

#include <emmintrin.h>
#include <wmmintrin.h>

namespace {

#if defined(__GNUC__) || defined(__clang__)
# define SCRUB_AESNI_INLINE __attribute__((always_inline)) inline
#else
# define SCRUB_AESNI_INLINE __forceinline
#endif

SCRUB_AESNI_INLINE __m128i pack_u64x2_aesni(uint64_t lo, uint64_t hi) noexcept {
    return _mm_set_epi64x(static_cast<long long>(hi), static_cast<long long>(lo));
}

SCRUB_AESNI_INLINE void init_block_lanes_aesni(uint64_t stripe_id,
                                               size_t block_idx,
                                               uint32_t shard_idx,
                                               size_t block_bytes,
                                               __m128i rk0,
                                               __m128i rk1,
                                               __m128i& a0,
                                               __m128i& a1,
                                               __m128i& a2,
                                               __m128i& a3) noexcept {
    using cheetah_internal::scrub::witness_domain_words;
    uint64_t lo0, hi0, lo1, hi1, lo2, hi2, lo3, hi3;
    witness_domain_words(stripe_id, block_idx, shard_idx, block_bytes, 0u, lo0, hi0);
    witness_domain_words(stripe_id, block_idx, shard_idx, block_bytes, 1u, lo1, hi1);
    witness_domain_words(stripe_id, block_idx, shard_idx, block_bytes, 2u, lo2, hi2);
    witness_domain_words(stripe_id, block_idx, shard_idx, block_bytes, 3u, lo3, hi3);
    a0 = _mm_aesenc_si128(_mm_aesenc_si128(pack_u64x2_aesni(lo0, hi0), rk0), rk1);
    a1 = _mm_aesenc_si128(_mm_aesenc_si128(pack_u64x2_aesni(lo1, hi1), rk0), rk1);
    a2 = _mm_aesenc_si128(_mm_aesenc_si128(pack_u64x2_aesni(lo2, hi2), rk0), rk1);
    a3 = _mm_aesenc_si128(_mm_aesenc_si128(pack_u64x2_aesni(lo3, hi3), rk0), rk1);
}

SCRUB_AESNI_INLINE void fold_lanes_to_tag_aesni(__m128i a0,
                                                __m128i a1,
                                                __m128i a2,
                                                __m128i a3,
                                                __m128i rk0,
                                                __m128i rk1,
                                                __m128i rk2,
                                                __m128i rk3,
                                                uint8_t* dst16) noexcept {
    const __m128i f01 = _mm_xor_si128(_mm_aesenc_si128(a0, rk2), _mm_aesenc_si128(a1, rk3));
    const __m128i f23 = _mm_xor_si128(_mm_aesenc_si128(a2, rk3), _mm_aesenc_si128(a3, rk0));
    const __m128i tag = _mm_xor_si128(
        _mm_aesenc_si128(_mm_xor_si128(_mm_aesenc_si128(f01, rk1), f23), rk2),
        _mm_xor_si128(f01, f23));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst16), tag);
}

}  // namespace

extern "C" void cheetah_scrub_witness_blocks_aesni(uint64_t stripe_id,
                                                   uint32_t shard_idx,
                                                   const uint8_t* data_base,
                                                   size_t block_lo,
                                                   size_t block_count,
                                                   size_t block_bytes,
                                                   CheetahWitness128* out_tags) noexcept {
    using cheetah_internal::scrub::kWitnessRk;
    const __m128i rk0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kWitnessRk[0]));
    const __m128i rk1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kWitnessRk[1]));
    const __m128i rk2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kWitnessRk[2]));
    const __m128i rk3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kWitnessRk[3]));

    size_t i = 0u;
    for (; i + 2u <= block_count; i += 2u) {
        const size_t bA = block_lo + i;
        const uint8_t* pA = data_base + i * block_bytes;
        const uint8_t* pB = pA + block_bytes;

        __m128i a0, a1, a2, a3, b0, b1, b2, b3;
        init_block_lanes_aesni(stripe_id, bA + 0u, shard_idx, block_bytes, rk0, rk1, a0, a1, a2, a3);
        init_block_lanes_aesni(stripe_id, bA + 1u, shard_idx, block_bytes, rk0, rk1, b0, b1, b2, b3);

        for (size_t off = 0u; off < block_bytes; off += 64u) {
            const __m128i mA0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pA + off + 0u));
            const __m128i mA1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pA + off + 16u));
            const __m128i mB0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pB + off + 0u));
            const __m128i mB1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pB + off + 16u));

            a0 = _mm_aesenc_si128(_mm_xor_si128(a0, mA0), rk1);
            a1 = _mm_aesenc_si128(_mm_xor_si128(a1, mA1), rk1);
            b0 = _mm_aesenc_si128(_mm_xor_si128(b0, mB0), rk1);
            b1 = _mm_aesenc_si128(_mm_xor_si128(b1, mB1), rk1);
            a0 = _mm_xor_si128(_mm_aesenc_si128(a0, rk2), mA0);
            a1 = _mm_xor_si128(_mm_aesenc_si128(a1, rk2), mA1);
            b0 = _mm_xor_si128(_mm_aesenc_si128(b0, rk2), mB0);
            b1 = _mm_xor_si128(_mm_aesenc_si128(b1, rk2), mB1);

            const __m128i mA2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pA + off + 32u));
            const __m128i mA3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pA + off + 48u));
            const __m128i mB2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pB + off + 32u));
            const __m128i mB3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pB + off + 48u));

            a2 = _mm_aesenc_si128(_mm_xor_si128(a2, mA2), rk1);
            a3 = _mm_aesenc_si128(_mm_xor_si128(a3, mA3), rk1);
            b2 = _mm_aesenc_si128(_mm_xor_si128(b2, mB2), rk1);
            b3 = _mm_aesenc_si128(_mm_xor_si128(b3, mB3), rk1);
            a2 = _mm_xor_si128(_mm_aesenc_si128(a2, rk2), mA2);
            a3 = _mm_xor_si128(_mm_aesenc_si128(a3, rk2), mA3);
            b2 = _mm_xor_si128(_mm_aesenc_si128(b2, rk2), mB2);
            b3 = _mm_xor_si128(_mm_aesenc_si128(b3, rk2), mB3);
        }

        fold_lanes_to_tag_aesni(a0, a1, a2, a3, rk0, rk1, rk2, rk3, out_tags[i + 0u].bytes);
        fold_lanes_to_tag_aesni(b0, b1, b2, b3, rk0, rk1, rk2, rk3, out_tags[i + 1u].bytes);
    }

    for (; i < block_count; ++i) {
        const size_t b = block_lo + i;
        const uint8_t* ptr = data_base + i * block_bytes;

        __m128i a0, a1, a2, a3;
        init_block_lanes_aesni(stripe_id, b, shard_idx, block_bytes, rk0, rk1, a0, a1, a2, a3);

        for (size_t off = 0u; off < block_bytes; off += 64u) {
            const __m128i m0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr + off + 0u));
            const __m128i m1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr + off + 16u));
            const __m128i m2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr + off + 32u));
            const __m128i m3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr + off + 48u));

            a0 = _mm_xor_si128(_mm_aesenc_si128(_mm_aesenc_si128(_mm_xor_si128(a0, m0), rk1), rk2), m0);
            a1 = _mm_xor_si128(_mm_aesenc_si128(_mm_aesenc_si128(_mm_xor_si128(a1, m1), rk1), rk2), m1);
            a2 = _mm_xor_si128(_mm_aesenc_si128(_mm_aesenc_si128(_mm_xor_si128(a2, m2), rk1), rk2), m2);
            a3 = _mm_xor_si128(_mm_aesenc_si128(_mm_aesenc_si128(_mm_xor_si128(a3, m3), rk1), rk2), m3);
        }

        fold_lanes_to_tag_aesni(a0, a1, a2, a3, rk0, rk1, rk2, rk3, out_tags[i].bytes);
    }
}

#if defined(CHEETAH_SWIFTPM_POP_AESNI)
# undef __AES__
# undef CHEETAH_SWIFTPM_POP_AESNI
# pragma clang attribute pop
#endif

#endif  // defined(__x86_64__) || defined(_M_X64)
