// Strict baseline x86-64 SSE2 orchestration instantiation for Regime 1 (AVX512_GFNI leaf calls).
#if defined(CHEETAH_HAS_AVX512_GFNI) && (defined(__x86_64__) || defined(_M_X64))
#define CHEETAH_INSTANTIATE_AVX512_GFNI 1
#include "regime1_gf256_lch.cpp"
#endif
