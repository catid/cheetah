// Strict baseline x86-64 SSE2 orchestration instantiation for Regime 0 (AVX512_GFNI leaf calls).
#if defined(CHEETAH_HAS_AVX512_GFNI) && (defined(__x86_64__) || defined(_M_X64))
#define CHEETAH_INSTANTIATE_AVX512_GFNI 1
#if (defined(__GNUC__) || defined(__clang__)) && defined(__ELF__)
#if !defined(_MSC_VER)
__asm__(".pushsection .text\n\t.balign 4096\n\t.popsection");
#endif
#endif
#include "regime0_direct.cpp"
#endif
