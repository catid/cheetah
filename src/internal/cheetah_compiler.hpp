#pragma once

// Zero-dependency, zero-STL, zero-symbol compiler portability macros shared
// across baseline orchestration TUs and per-file SIMD leaf kernels.

#if !defined(CHEETAH_NOINLINE)
# if defined(_MSC_VER)
#  define CHEETAH_NOINLINE __declspec(noinline)
# elif defined(__GNUC__) || defined(__clang__)
#  define CHEETAH_NOINLINE __attribute__((noinline))
# else
#  define CHEETAH_NOINLINE
# endif
#endif

#if !defined(CHEETAH_FORCE_INLINE)
# if defined(_MSC_VER)
#  define CHEETAH_FORCE_INLINE __forceinline
# elif defined(__GNUC__) || defined(__clang__)
#  define CHEETAH_FORCE_INLINE __attribute__((always_inline)) inline
# else
#  define CHEETAH_FORCE_INLINE inline
# endif
#endif

#if !defined(CHEETAH_NOINLINE_NOVEC)
# if defined(__GNUC__) && !defined(__clang__)
#  define CHEETAH_NOINLINE_NOVEC __attribute__((noinline, optimize("no-tree-vectorize")))
# elif defined(__clang__)
#  define CHEETAH_NOINLINE_NOVEC __attribute__((noinline))
# elif defined(_MSC_VER)
#  define CHEETAH_NOINLINE_NOVEC __declspec(noinline)
# else
#  define CHEETAH_NOINLINE_NOVEC
# endif
#endif

#if !defined(CHEETAH_NOINLINE_COLD)
# if defined(__GNUC__) && !defined(__clang__)
#  define CHEETAH_NOINLINE_COLD __attribute__((noinline, cold, optimize("no-tree-vectorize")))
# elif defined(__clang__)
#  define CHEETAH_NOINLINE_COLD __attribute__((noinline, cold))
# elif defined(_MSC_VER)
#  define CHEETAH_NOINLINE_COLD __declspec(noinline)
# else
#  define CHEETAH_NOINLINE_COLD
# endif
#endif

// Register-pressure / LICM scheduling barrier for GCC/Clang AVX2+GFNI inner loops.
// 64-bit MSVC forbids inline asm; no-op there.
#if !defined(CHEETAH_ASM_KEEP)
# if defined(_MSC_VER)
#  define CHEETAH_ASM_KEEP(...) ((void)0)
# else
#  define CHEETAH_ASM_KEEP(...) asm("" : __VA_ARGS__)
# endif
#endif

// Enabled strictly inside x86 AVX2+GFNI leaf TUs:
//   - GCC/Clang: -mavx2 -mgfni defines both __AVX2__ and __GFNI__
//   - MSVC:      /arch:AVX2 defines __AVX2__, and CMake adds per-file CHEETAH_ENABLE_GFNI=1
//                ONLY on the 5 GFNI leaf sources (never on kernels_avx2.cpp or baseline TUs).
#if defined(__AVX2__) && (defined(__GFNI__) || defined(CHEETAH_ENABLE_GFNI))
# define CHEETAH_HAS_AVX2_GFNI_INTRINSICS 1
#endif

// Enabled strictly inside x86 plain AVX-512F/BW/VL leaf TUs (no GFNI required):
//   - GCC/Clang: -mavx512f -mavx512bw -mavx512vl defines __AVX512F__, __AVX512BW__, __AVX512VL__
//   - MSVC:      /arch:AVX512 defines __AVX512F__, __AVX512BW__, __AVX512VL__
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
# define CHEETAH_HAS_AVX512_BWVL_INTRINSICS 1
#endif

// Enabled strictly inside x86 AVX-512F/BW/VL + GFNI leaf TUs:
#if defined(CHEETAH_HAS_AVX512_BWVL_INTRINSICS) && \
    (defined(__GFNI__) || defined(CHEETAH_ENABLE_AVX512_GFNI))
# define CHEETAH_HAS_AVX512_GFNI_INTRINSICS 1
#endif
