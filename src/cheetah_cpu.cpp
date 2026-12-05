/*
    Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
    BSD-3-Clause License — see License.md.

    Strictly scalar CPUID + XGETBV detection and non-SIMD helpers
    (compiled with -mno-avx -mno-avx2 -mno-gfni -mno-bmi -mno-bmi2) so
    cheetah_init(), cheetah_is_supported(), and string/allocator helpers never
    execute AVX2/GFNI instructions on pre-AVX2/pre-GFNI CPUs.
*/

#include "cheetah.h"

#include <atomic>
#include <cstdint>
#include <cstdlib>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <cpuid.h>
#endif

namespace cheetah_internal {

bool probe_cpu_avx2_gfni() noexcept {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    unsigned int eax = 0u, ebx = 0u, ecx = 0u, edx = 0u;

    // Leaf 0: maximum basic leaf.
    if (!__get_cpuid(0u, &eax, &ebx, &ecx, &edx) || eax < 7u) {
        return false;
    }

    // Leaf 1: verify POPCNT (ECX bit 23), OSXSAVE (ECX bit 27), and AVX (ECX bit 28).
    if (!__get_cpuid(1u, &eax, &ebx, &ecx, &edx)) {
        return false;
    }
    const bool has_popcnt  = ((ecx >> 23u) & 1u) != 0u;
    const bool has_osxsave = ((ecx >> 27u) & 1u) != 0u;
    const bool has_avx     = ((ecx >> 28u) & 1u) != 0u;
    if (!has_popcnt || !has_osxsave || !has_avx) {
        return false;
    }

    // Check XCR0 via XGETBV to confirm OS saves XMM (bit 1) + YMM (bit 2) state.
    uint32_t xcr0_lo = 0u;
    uint32_t xcr0_hi = 0u;
    __asm__ __volatile__("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0u));
    (void)xcr0_hi;
    if ((xcr0_lo & 0x6u) != 0x6u) {
        return false;
    }

    // Leaf 7 subleaf 0: verify BMI1 (EBX bit 3), AVX2 (EBX bit 5), BMI2 (EBX bit 8),
    // and GFNI (ECX bit 8).
    if (!__get_cpuid_count(7u, 0u, &eax, &ebx, &ecx, &edx)) {
        return false;
    }
    const bool has_bmi1 = ((ebx >> 3u) & 1u) != 0u;
    const bool has_avx2 = ((ebx >> 5u) & 1u) != 0u;
    const bool has_bmi2 = ((ebx >> 8u) & 1u) != 0u;
    const bool has_gfni = ((ecx >> 8u) & 1u) != 0u;
    return has_bmi1 && has_avx2 && has_bmi2 && has_gfni;
#else
    return false;
#endif
}

// 0 = uninitialized, 1 = initialized & supported, -1 = unsupported.
std::atomic<int> g_init_state{0};

bool is_initialized_ok() noexcept {
    return g_init_state.load(std::memory_order_acquire) == 1;
}

}  // namespace cheetah_internal

extern "C" {

CHEETAH_EXPORT int cheetah_is_supported(void) {
    const int st = cheetah_internal::g_init_state.load(std::memory_order_acquire);
    if (st != 0) {
        return (st == 1) ? 1 : 0;
    }
    return cheetah_internal::probe_cpu_avx2_gfni() ? 1 : 0;
}

CHEETAH_EXPORT CheetahResult cheetah_init(void) {
    const int st = cheetah_internal::g_init_state.load(std::memory_order_acquire);
    if (st == 1) {
        return CHEETAH_SUCCESS;
    }
    if (st == -1) {
        return CHEETAH_PLATFORM_UNSUPPORTED;
    }
    const bool ok = cheetah_internal::probe_cpu_avx2_gfni();
    cheetah_internal::g_init_state.store(ok ? 1 : -1, std::memory_order_release);
    return ok ? CHEETAH_SUCCESS : CHEETAH_PLATFORM_UNSUPPORTED;
}

CHEETAH_EXPORT CheetahOptions cheetah_options_default(void) {
    CheetahOptions opts;
    opts.struct_size = static_cast<uint32_t>(sizeof(CheetahOptions));
    opts.engine = CHEETAH_ENGINE_AUTO;
    opts.num_threads = 1u;
    opts.flags = 0u;
    return opts;
}

CHEETAH_EXPORT const char* cheetah_result_string(CheetahResult result) {
    switch (result) {
        case CHEETAH_SUCCESS:              return "CHEETAH_SUCCESS";
        case CHEETAH_NEED_MORE_DATA:       return "CHEETAH_NEED_MORE_DATA";
        case CHEETAH_INVALID_ARGUMENT:     return "CHEETAH_INVALID_ARGUMENT";
        case CHEETAH_INVALID_COUNTS:       return "CHEETAH_INVALID_COUNTS";
        case CHEETAH_INVALID_SIZE:         return "CHEETAH_INVALID_SIZE";
        case CHEETAH_BAD_ALIGNMENT:        return "CHEETAH_BAD_ALIGNMENT";
        case CHEETAH_WORKSPACE_TOO_SMALL:  return "CHEETAH_WORKSPACE_TOO_SMALL";
        case CHEETAH_UNSUPPORTED:          return "CHEETAH_UNSUPPORTED";
        case CHEETAH_PLATFORM_UNSUPPORTED: return "CHEETAH_PLATFORM_UNSUPPORTED";
        case CHEETAH_NOT_INITIALIZED:      return "CHEETAH_NOT_INITIALIZED";
        case CHEETAH_OUT_OF_MEMORY:        return "CHEETAH_OUT_OF_MEMORY";
        case CHEETAH_INTERNAL_ERROR:       return "CHEETAH_INTERNAL_ERROR";
    }
    return "CHEETAH_UNKNOWN_RESULT";
}

CHEETAH_EXPORT const char* cheetah_engine_name(CheetahEngine engine) {
    switch (engine) {
        case CHEETAH_ENGINE_AUTO:         return "AUTO";
        case CHEETAH_ENGINE_DIRECT:       return "DIRECT_GFNI";
        case CHEETAH_ENGINE_GF256_LCH:    return "GF256_LCH";
        case CHEETAH_ENGINE_TOWER_LCH:    return "TOWER_LCH_GF65536";
        case CHEETAH_ENGINE_FAFFT:        return "FAFFT_LCH";
        case CHEETAH_ENGINE_FAFFT_DIRECT: return "FAFFT_DIRECT_3A";
        case CHEETAH_ENGINE_FAFFT_DEG4:   return "FAFFT_DEG4_4B";
    }
    return "UNKNOWN_ENGINE";
}

CHEETAH_EXPORT size_t cheetah_alignment(void) {
    return CHEETAH_ALIGNMENT;
}

CHEETAH_EXPORT size_t cheetah_granularity(void) {
    return CHEETAH_GRANULARITY;
}

CHEETAH_EXPORT void* cheetah_alloc_aligned(size_t bytes) {
    if (bytes == 0u) {
        return nullptr;
    }
    // Round size up to a multiple of 64 for strict C11 aligned_alloc compatibility
    // while using posix_memalign on POSIX hosts.
    const size_t rounded = (bytes + (CHEETAH_ALIGNMENT - 1u)) & ~size_t(CHEETAH_ALIGNMENT - 1u);
    if (rounded < bytes) {
        return nullptr;  // Overflow
    }
#if defined(_WIN32)
    return _aligned_malloc(rounded, CHEETAH_ALIGNMENT);
#else
    void* ptr = nullptr;
    if (posix_memalign(&ptr, CHEETAH_ALIGNMENT, rounded) != 0) {
        return nullptr;
    }
    return ptr;
#endif
}

CHEETAH_EXPORT void cheetah_free_aligned(void* ptr) {
    if (!ptr) {
        return;
    }
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

}  // extern "C"
