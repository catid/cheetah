/*
    Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
    BSD-3-Clause License — see License.md.

    Isolated x86-64 SSE2 + AES-NI Sub-Block Witness Leaf TU (`aesni` tier).
      - Compiled strictly with `-march=x86-64 -msse2 -maes` (zero VEX/AVX/EVEX/GFNI/BMI/POPCNT/FMA).
      - Single exported non-weak symbol `cheetah_scrub_witness_blocks_aesni`.
*/

#if defined(__AVX__) || defined(__AVX2__) || defined(__AVX512F__) || defined(__SSSE3__) || \
    defined(__SSE4_1__) || defined(__GFNI__) || defined(__PCLMUL__)
# error "scrub_kernels_aesni.cpp must be compiled strictly at SSE2 + AES-NI without AVX/SSE4/GFNI"
#endif

#include "scrub/scrub_kernels.hpp"

#include <wmmintrin.h>
#include <emmintrin.h>

namespace {

#if defined(__GNUC__) || defined(__clang__)
# define SCRUB_AESNI_INLINE __attribute__((always_inline)) inline
#else
# define SCRUB_AESNI_INLINE __forceinline
#endif

SCRUB_AESNI_INLINE __m128i pack_u64x2_aesni(uint64_t lo, uint64_t hi) noexcept {
    return _mm_set_epi64x(static_cast<long long>(hi), static_cast<long long>(lo));
}

SCRUB_AESNI_INLINE void domain_words_aesni(uint64_t stripe_id,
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

extern "C" void cheetah_scrub_witness_blocks_aesni(uint64_t stripe_id,
                                                   uint32_t shard_idx,
                                                   const uint8_t* shard_base,
                                                   size_t block_lo,
                                                   size_t block_count,
                                                   size_t block_bytes,
                                                   CheetahWitness128* out_tags) noexcept {
    using cheetah_internal::scrub::kWitnessRk;
    const __m128i rk0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kWitnessRk[0]));
    const __m128i rk1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kWitnessRk[1]));
    const __m128i rk2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kWitnessRk[2]));
    const __m128i rk3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kWitnessRk[3]));

    for (size_t i = 0u; i < block_count; ++i) {
        const size_t b = block_lo + i;
        const uint8_t* ptr = shard_base + b * block_bytes;

        uint64_t lo0, hi0, lo1, hi1, lo2, hi2, lo3, hi3;
        domain_words_aesni(stripe_id, b, shard_idx, block_bytes, 0u, lo0, hi0);
        domain_words_aesni(stripe_id, b, shard_idx, block_bytes, 1u, lo1, hi1);
        domain_words_aesni(stripe_id, b, shard_idx, block_bytes, 2u, lo2, hi2);
        domain_words_aesni(stripe_id, b, shard_idx, block_bytes, 3u, lo3, hi3);

        __m128i a0 = _mm_aesenc_si128(_mm_aesenc_si128(pack_u64x2_aesni(lo0, hi0), rk0), rk1);
        __m128i a1 = _mm_aesenc_si128(_mm_aesenc_si128(pack_u64x2_aesni(lo1, hi1), rk0), rk1);
        __m128i a2 = _mm_aesenc_si128(_mm_aesenc_si128(pack_u64x2_aesni(lo2, hi2), rk0), rk1);
        __m128i a3 = _mm_aesenc_si128(_mm_aesenc_si128(pack_u64x2_aesni(lo3, hi3), rk0), rk1);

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

        const __m128i f01 = _mm_xor_si128(_mm_aesenc_si128(a0, rk2), _mm_aesenc_si128(a1, rk3));
        const __m128i f23 = _mm_xor_si128(_mm_aesenc_si128(a2, rk3), _mm_aesenc_si128(a3, rk0));
        const __m128i tag = _mm_xor_si128(
            _mm_aesenc_si128(_mm_xor_si128(_mm_aesenc_si128(f01, rk1), f23), rk2),
            _mm_xor_si128(f01, f23));

        _mm_storeu_si128(reinterpret_cast<__m128i*>(out_tags[i].bytes), tag);
    }
}
