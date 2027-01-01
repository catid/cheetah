#include "kv.hpp"

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#elif defined(__aarch64__) && defined(__ARM_NEON) && defined(__AARCH64EL__)
#include <arm_neon.h>
#endif

namespace cheetah_soft_rs {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
// GFNI affine rows are stored high byte first. Build them from the same
// polynomial (0x11d) as the scalar field, including the tower coefficient 32.
static constexpr auto matrices = [] {
    std::array<uint64_t,256> result{};
    for (unsigned c = 0; c < 256; ++c)
        for (unsigned bit = 0; bit < 8; ++bit) {
            F column = byte_mul(c,1u << bit);
            for (unsigned row = 0; row < 8; ++row)
                result[c] |= uint64_t((column >> row) & 1) << (8*(7-row)+bit);
        }
    return result;
}();

__attribute__((target("avx512f,avx512bw,gfni")))
static size_t affine(F *dst, const F *src, F scale, size_t n) {
    const F a = scale & 255, b = scale >> 8;
    const auto ma = _mm512_set1_epi64(matrices[a]);
    const auto mb = _mm512_set1_epi64(matrices[b]);
    const auto mc = _mm512_set1_epi64(matrices[byte_mul(b,32)]);
    const auto md = _mm512_set1_epi64(matrices[a^b]);
    size_t i = 0;
    for (; i+32 <= n; i += 32) {
        auto x = _mm512_loadu_si512(src+i);
        auto lo = _mm512_gf2p8affine_epi64_epi8(x,ma,0) ^
                  _mm512_gf2p8affine_epi64_epi8(_mm512_srli_epi16(x,8),mc,0);
        auto hi = _mm512_gf2p8affine_epi64_epi8(x,md,0) ^
                  _mm512_gf2p8affine_epi64_epi8(_mm512_slli_epi16(x,8),mb,0);
        auto v = _mm512_mask_blend_epi8(0xaaaaaaaaaaaaaaaaULL,lo,hi);
        _mm512_storeu_si512(dst+i,_mm512_loadu_si512(dst+i)^v);
    }
    return i;
}
#endif

// Return the number of complete vector elements. GF::axpy handles the tail.
size_t axpy16(const GF &gf, F *dst, const F *src, F scale, size_t n) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    (void)gf;
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("gfni"))
        return affine(dst,src,scale,n);
#elif defined(__aarch64__) && defined(__ARM_NEON) && defined(__AARCH64EL__)
    const F a = scale & 255, b = scale >> 8;
    auto multiply = [&](uint8x16_t x, F c) {
        const auto *lut = gf.tab[c].data();
        return vqtbl1q_u8(vld1q_u8(lut),x & vdupq_n_u8(15)) ^
               vqtbl1q_u8(vld1q_u8(lut+16),vshrq_n_u8(x,4));
    };
    size_t i = 0;
    for (; i+16 <= n; i += 16) {
        auto x = vld2q_u8(reinterpret_cast<const uint8_t *>(src+i));
        auto y = vld2q_u8(reinterpret_cast<const uint8_t *>(dst+i));
        y.val[0] ^= multiply(x.val[0],a) ^ multiply(x.val[1],byte_mul(b,32));
        y.val[1] ^= multiply(x.val[0],b) ^ multiply(x.val[1],a^b);
        vst2q_u8(reinterpret_cast<uint8_t *>(dst+i),y);
    }
    return i;
#else
    (void)gf; (void)dst; (void)src; (void)scale; (void)n;
#endif
    return 0;
}
}
