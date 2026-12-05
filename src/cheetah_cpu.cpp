/*
    Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
    BSD-3-Clause License — see License.md.

    Strictly baseline-ISA runtime CPU feature detection and non-SIMD helpers
    (compiled with ZERO AVX/AVX2/GFNI/SSSE3/BMI/POPCNT flags on x86-64 and
    plain baseline flags on ARM/RISC-V/PowerPC/etc.) so cheetah_init(),
    cheetah_detected_isa(), and all public helpers never execute unsupported
    SIMD instructions on any CPU.
*/

#include "cheetah.h"

#include <atomic>
#include <cstdint>
#include <cstdlib>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
# if defined(_MSC_VER)
#  include <intrin.h>
# else
#  include <cpuid.h>
# endif
#elif (defined(__aarch64__) || defined(__arm__)) && defined(__linux__)
# include <sys/auxv.h>
# if __has_include(<asm/hwcap.h>)
#  include <asm/hwcap.h>
# endif
#endif

#if defined(_WIN32)
# include <malloc.h>
#endif

namespace cheetah_internal {

namespace {

constexpr uint32_t kCapScalar   = 1u << 0u;
constexpr uint32_t kCapSsse3    = 1u << 1u;
constexpr uint32_t kCapAvx2     = 1u << 2u;
constexpr uint32_t kCapAvx2Gfni = 1u << 3u;
constexpr uint32_t kCapNeon     = 1u << 4u;

uint32_t probe_host_isa_caps() noexcept {
    uint32_t caps = kCapScalar;

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
# if defined(CHEETAH_HAS_X86_SIMD)
    uint32_t eax = 0u, ebx = 0u, ecx = 0u, edx = 0u;
    auto do_cpuid = [&](uint32_t leaf, uint32_t subleaf) noexcept -> bool {
#  if defined(_MSC_VER)
        int regs[4] = {0, 0, 0, 0};
        __cpuidex(regs, static_cast<int>(leaf), static_cast<int>(subleaf));
        eax = static_cast<uint32_t>(regs[0]);
        ebx = static_cast<uint32_t>(regs[1]);
        ecx = static_cast<uint32_t>(regs[2]);
        edx = static_cast<uint32_t>(regs[3]);
        return true;
#  else
        unsigned int a = 0u, b = 0u, c = 0u, d = 0u;
        if (!__get_cpuid_count(leaf, subleaf, &a, &b, &c, &d)) {
            return false;
        }
        eax = a;
        ebx = b;
        ecx = c;
        edx = d;
        return true;
#  endif
    };

    if (!do_cpuid(0u, 0u)) {
        return caps;
    }
    const uint32_t max_leaf = eax;
    if (max_leaf < 1u) {
        return caps;
    }

    if (!do_cpuid(1u, 0u)) {
        return caps;
    }
    const bool has_ssse3   = ((ecx >> 9u)  & 1u) != 0u;
    const bool has_popcnt  = ((ecx >> 23u) & 1u) != 0u;
    const bool has_osxsave = ((ecx >> 27u) & 1u) != 0u;
    const bool has_avx     = ((ecx >> 28u) & 1u) != 0u;

    if (has_ssse3) {
        caps |= kCapSsse3;
    }

    if (max_leaf >= 7u && has_osxsave && has_avx) {
        uint64_t xcr0 = 0u;
#  if defined(_MSC_VER)
        xcr0 = _xgetbv(0u);
#  else
        uint32_t xcr0_lo = 0u;
        uint32_t xcr0_hi = 0u;
        __asm__ __volatile__("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0u));
        xcr0 = (static_cast<uint64_t>(xcr0_hi) << 32u) | static_cast<uint64_t>(xcr0_lo);
#  endif
        // Confirm OS saves both XMM (bit 1) and YMM (bit 2) register state.
        if ((xcr0 & 0x6u) == 0x6u && do_cpuid(7u, 0u)) {
            const bool has_bmi1 = ((ebx >> 3u) & 1u) != 0u;
            const bool has_avx2 = ((ebx >> 5u) & 1u) != 0u;
            const bool has_bmi2 = ((ebx >> 8u) & 1u) != 0u;
            const bool has_gfni = ((ecx >> 8u) & 1u) != 0u;

            if (has_avx2) {
                caps |= kCapAvx2;
                if (has_gfni && has_bmi1 && has_bmi2 && has_popcnt) {
                    caps |= kCapAvx2Gfni;
                }
            }
        }
    }
# endif  // CHEETAH_HAS_X86_SIMD

#elif defined(__aarch64__) || defined(_M_ARM64)
# if defined(CHEETAH_HAS_NEON)
#  if defined(__linux__)
    constexpr unsigned long kAsimdBit =
#   ifdef HWCAP_ASIMD
        static_cast<unsigned long>(HWCAP_ASIMD);
#   else
        (1UL << 1u);
#   endif
    if ((getauxval(AT_HWCAP) & kAsimdBit) != 0UL) {
        caps |= kCapNeon;
    }
#  else
    // AArch64 on macOS (Apple Silicon), Windows ARM64, BSD, etc. guarantees ASIMD/NEON.
    caps |= kCapNeon;
#  endif
# endif  // CHEETAH_HAS_NEON

#elif defined(__arm__) || defined(_M_ARM)
# if defined(CHEETAH_HAS_NEON)
#  if defined(__linux__)
    constexpr unsigned long kNeonBit =
#   ifdef HWCAP_NEON
        static_cast<unsigned long>(HWCAP_NEON);
#   else
        (1UL << 12u);
#   endif
    if ((getauxval(AT_HWCAP) & kNeonBit) != 0UL) {
        caps |= kCapNeon;
    }
#  elif defined(__ARM_NEON)
    caps |= kCapNeon;
#  endif
# endif  // CHEETAH_HAS_NEON
#endif

    return caps;
}

std::atomic<uint32_t> g_caps_cache{0u};
std::atomic<int> g_init_state{0};

uint32_t cached_host_caps() noexcept {
    uint32_t c = g_caps_cache.load(std::memory_order_acquire);
    if (c != 0u) {
        return c;
    }
    c = probe_host_isa_caps();
    g_caps_cache.store(c, std::memory_order_release);
    return c;
}

}  // namespace

bool is_initialized_ok() noexcept {
    return g_init_state.load(std::memory_order_acquire) == 1;
}

bool isa_is_available(CheetahCpuIsa isa) noexcept {
    const uint32_t caps = cached_host_caps();
    switch (isa) {
        case CHEETAH_ISA_AUTO:      return true;
        case CHEETAH_ISA_SCALAR:    return (caps & kCapScalar) != 0u;
        case CHEETAH_ISA_SSSE3:     return (caps & kCapSsse3) != 0u;
        case CHEETAH_ISA_AVX2:      return (caps & kCapAvx2) != 0u;
        case CHEETAH_ISA_AVX2_GFNI: return (caps & kCapAvx2Gfni) != 0u;
        case CHEETAH_ISA_NEON:      return (caps & kCapNeon) != 0u;
    }
    return false;
}

CheetahCpuIsa resolve_isa(CheetahCpuIsa requested) noexcept {
    if (requested != CHEETAH_ISA_AUTO) {
        return requested;
    }
    const uint32_t caps = cached_host_caps();
    if (caps & kCapAvx2Gfni) return CHEETAH_ISA_AVX2_GFNI;
    if (caps & kCapAvx2)     return CHEETAH_ISA_AVX2;
    if (caps & kCapNeon)     return CHEETAH_ISA_NEON;
    if (caps & kCapSsse3)    return CHEETAH_ISA_SSSE3;
    return CHEETAH_ISA_SCALAR;
}

}  // namespace cheetah_internal

extern "C" {

CHEETAH_EXPORT int cheetah_is_supported(void) {
    (void)cheetah_internal::cached_host_caps();
    return 1;
}

CHEETAH_EXPORT CheetahCpuIsa cheetah_detected_isa(void) {
    return cheetah_internal::resolve_isa(CHEETAH_ISA_AUTO);
}

CHEETAH_EXPORT CheetahResult cheetah_init(void) {
    if (cheetah_internal::g_init_state.load(std::memory_order_acquire) == 1) {
        return CHEETAH_SUCCESS;
    }
    (void)cheetah_internal::cached_host_caps();
    cheetah_internal::g_init_state.store(1, std::memory_order_release);
    return CHEETAH_SUCCESS;
}

CHEETAH_EXPORT CheetahOptions cheetah_options_default(void) {
    CheetahOptions opts;
    opts.struct_size = static_cast<uint32_t>(sizeof(CheetahOptions));
    opts.engine = CHEETAH_ENGINE_AUTO;
    opts.num_threads = 1u;
    opts.flags = 0u;
    opts.cpu_isa = CHEETAH_ISA_AUTO;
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
        case CHEETAH_ENGINE_DIRECT:       return "DIRECT";
        case CHEETAH_ENGINE_GF256_LCH:    return "GF256_LCH";
        case CHEETAH_ENGINE_TOWER_LCH:    return "TOWER_LCH_GF65536";
        case CHEETAH_ENGINE_FAFFT:        return "FAFFT_LCH";
        case CHEETAH_ENGINE_FAFFT_DIRECT: return "FAFFT_DIRECT_3A";
        case CHEETAH_ENGINE_FAFFT_DEG4:   return "FAFFT_DEG4_4B";
    }
    return "UNKNOWN_ENGINE";
}

CHEETAH_EXPORT const char* cheetah_isa_name(CheetahCpuIsa isa) {
    switch (isa) {
        case CHEETAH_ISA_AUTO:      return "AUTO";
        case CHEETAH_ISA_SCALAR:    return "SCALAR";
        case CHEETAH_ISA_SSSE3:     return "SSSE3";
        case CHEETAH_ISA_AVX2:      return "AVX2";
        case CHEETAH_ISA_AVX2_GFNI: return "AVX2_GFNI";
        case CHEETAH_ISA_NEON:      return "NEON";
    }
    return "UNKNOWN_ISA";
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
