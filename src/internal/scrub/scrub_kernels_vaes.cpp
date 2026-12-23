/*
    Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
    BSD-3-Clause License — see License.md.

    Isolated x86-64 AVX-512F/BW/VL + VAES Sub-Block Witness Leaf TU (`avx512_vaes` tier).
      - Processes 4 sub-blocks simultaneously across 4 ZMM accumulators (16 parallel 128-bit
        AES-MMO lanes per iteration, 0 ZMM stack spills, 100% bit-exact with AES-NI & Scalar).
      - Uses `_mm512_extracti32x4_epi32` (AVX512F) so `-mno-avx512dq` compiles cleanly.
*/

#if !defined(CHEETAH_ALLOW_AVX512_LEAF)
# error "scrub_kernels_vaes.cpp must only be compiled as an isolated AVX-512+VAES leaf TU"
#endif

#include "scrub/scrub_kernels.hpp"

#include <immintrin.h>

namespace {

#if defined(__GNUC__) || defined(__clang__)
# define SCRUB_VAES_INLINE __attribute__((always_inline)) inline
#else
# define SCRUB_VAES_INLINE __forceinline
#endif

SCRUB_VAES_INLINE void domain_words_vaes(uint64_t stripe_id,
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

SCRUB_VAES_INLINE __m512i make_domain_zmm(uint64_t stripe_id,
                                          size_t block_idx,
                                          uint32_t shard_idx,
                                          size_t block_bytes,
                                          __m512i rk0_512,
                                          __m512i rk1_512) noexcept {
    uint64_t lo0, hi0, lo1, hi1, lo2, hi2, lo3, hi3;
    domain_words_vaes(stripe_id, block_idx, shard_idx, block_bytes, 0u, lo0, hi0);
    domain_words_vaes(stripe_id, block_idx, shard_idx, block_bytes, 1u, lo1, hi1);
    domain_words_vaes(stripe_id, block_idx, shard_idx, block_bytes, 2u, lo2, hi2);
    domain_words_vaes(stripe_id, block_idx, shard_idx, block_bytes, 3u, lo3, hi3);
    const __m512i dom = _mm512_set_epi64(
        static_cast<long long>(hi3), static_cast<long long>(lo3),
        static_cast<long long>(hi2), static_cast<long long>(lo2),
        static_cast<long long>(hi1), static_cast<long long>(lo1),
        static_cast<long long>(hi0), static_cast<long long>(lo0));
    return _mm512_aesenc_epi128(_mm512_aesenc_epi128(dom, rk0_512), rk1_512);
}

SCRUB_VAES_INLINE void fold_zmm_to_tag(__m512i z,
                                       __m128i rk0,
                                       __m128i rk1,
                                       __m128i rk2,
                                       __m128i rk3,
                                       uint8_t* dst16) noexcept {
    const __m128i a0 = _mm512_castsi512_si128(z);
    const __m128i a1 = _mm512_extracti32x4_epi32(z, 1);
    const __m128i a2 = _mm512_extracti32x4_epi32(z, 2);
    const __m128i a3 = _mm512_extracti32x4_epi32(z, 3);
    const __m128i f01 = _mm_xor_si128(_mm_aesenc_si128(a0, rk2), _mm_aesenc_si128(a1, rk3));
    const __m128i f23 = _mm_xor_si128(_mm_aesenc_si128(a2, rk3), _mm_aesenc_si128(a3, rk0));
    const __m128i tag = _mm_xor_si128(
        _mm_aesenc_si128(_mm_xor_si128(_mm_aesenc_si128(f01, rk1), f23), rk2),
        _mm_xor_si128(f01, f23));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst16), tag);
}

}  // namespace

extern "C" void cheetah_scrub_witness_blocks_vaes(uint64_t stripe_id,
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

    const __m512i rk0_512 = _mm512_broadcast_i32x4(rk0);
    const __m512i rk1_512 = _mm512_broadcast_i32x4(rk1);
    const __m512i rk2_512 = _mm512_broadcast_i32x4(rk2);

    size_t i = 0u;
    for (; i + 4u <= block_count; i += 4u) {
        const size_t b0 = block_lo + i;
        const uint8_t* p0 = shard_base + (b0 + 0u) * block_bytes;
        const uint8_t* p1 = shard_base + (b0 + 1u) * block_bytes;
        const uint8_t* p2 = shard_base + (b0 + 2u) * block_bytes;
        const uint8_t* p3 = shard_base + (b0 + 3u) * block_bytes;

        __m512i z0 = make_domain_zmm(stripe_id, b0 + 0u, shard_idx, block_bytes, rk0_512, rk1_512);
        __m512i z1 = make_domain_zmm(stripe_id, b0 + 1u, shard_idx, block_bytes, rk0_512, rk1_512);
        __m512i z2 = make_domain_zmm(stripe_id, b0 + 2u, shard_idx, block_bytes, rk0_512, rk1_512);
        __m512i z3 = make_domain_zmm(stripe_id, b0 + 3u, shard_idx, block_bytes, rk0_512, rk1_512);

        for (size_t off = 0u; off < block_bytes; off += 64u) {
            const __m512i m0 = _mm512_loadu_si512(p0 + off);
            const __m512i m1 = _mm512_loadu_si512(p1 + off);
            const __m512i m2 = _mm512_loadu_si512(p2 + off);
            const __m512i m3 = _mm512_loadu_si512(p3 + off);

            z0 = _mm512_xor_si512(_mm512_aesenc_epi128(_mm512_aesenc_epi128(_mm512_xor_si512(z0, m0), rk1_512), rk2_512), m0);
            z1 = _mm512_xor_si512(_mm512_aesenc_epi128(_mm512_aesenc_epi128(_mm512_xor_si512(z1, m1), rk1_512), rk2_512), m1);
            z2 = _mm512_xor_si512(_mm512_aesenc_epi128(_mm512_aesenc_epi128(_mm512_xor_si512(z2, m2), rk1_512), rk2_512), m2);
            z3 = _mm512_xor_si512(_mm512_aesenc_epi128(_mm512_aesenc_epi128(_mm512_xor_si512(z3, m3), rk1_512), rk2_512), m3);
        }

        fold_zmm_to_tag(z0, rk0, rk1, rk2, rk3, out_tags[i + 0u].bytes);
        fold_zmm_to_tag(z1, rk0, rk1, rk2, rk3, out_tags[i + 1u].bytes);
        fold_zmm_to_tag(z2, rk0, rk1, rk2, rk3, out_tags[i + 2u].bytes);
        fold_zmm_to_tag(z3, rk0, rk1, rk2, rk3, out_tags[i + 3u].bytes);
    }

    for (; i < block_count; ++i) {
        const size_t b = block_lo + i;
        const uint8_t* p = shard_base + b * block_bytes;
        __m512i z = make_domain_zmm(stripe_id, b, shard_idx, block_bytes, rk0_512, rk1_512);
        for (size_t off = 0u; off < block_bytes; off += 64u) {
            const __m512i m = _mm512_loadu_si512(p + off);
            z = _mm512_xor_si512(_mm512_aesenc_epi128(_mm512_aesenc_epi128(_mm512_xor_si512(z, m), rk1_512), rk2_512), m);
        }
        fold_zmm_to_tag(z, rk0, rk1, rk2, rk3, out_tags[i].bytes);
    }
}
