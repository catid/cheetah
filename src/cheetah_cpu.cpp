/*
    Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
    BSD-3-Clause License — see License.md.

    Strictly baseline-ISA runtime CPU feature detection and non-SIMD helpers
    (compiled with ZERO AVX/AVX2/GFNI/SSSE3/BMI/POPCNT flags on x86-64 and
    plain baseline flags on ARM/RISC-V/PowerPC/etc.) so cheetah_init(),
    cheetah_detected_isa(), and all public helpers never execute unsupported
    SIMD instructions on any CPU.
*/

#if !defined(_M_ARM64EC) && \
    (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86))
# if defined(_MSC_VER) && !defined(__clang__)
#  if defined(__AVX__) || defined(__AVX2__) || defined(__AVX512F__) || defined(__SSE4_2__)
#   error "src/cheetah_cpu.cpp must be compiled at baseline x86-64 SSE2 without /arch:SSE4.2/AVX* to prevent SIGILL"
#  endif
# else
#  if defined(__SSE3__) || defined(__SSSE3__) || defined(__SSE4_1__) || defined(__SSE4_2__) || \
      defined(__SSE4A__) || defined(__AVX__) || defined(__AVX2__) || defined(__AVX512F__) || \
      defined(__GFNI__) || defined(__BMI__) || defined(__BMI2__) || defined(__POPCNT__) || \
      defined(__LZCNT__) || defined(__FMA__) || defined(__F16C__) || defined(__AES__) || \
      defined(__PCLMUL__) || defined(__ADX__) || defined(__MOVBE__)
#   error "src/cheetah_cpu.cpp must be compiled at strict baseline x86-64 SSE2 to prevent SIGILL"
#  endif
# endif
#endif

#include "cheetah.h"

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>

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
#elif (defined(__aarch64__) || defined(_M_ARM64)) && defined(__APPLE__)
# include <sys/sysctl.h>
#endif

#if defined(_WIN32)
# include <malloc.h>
#endif

namespace cheetah_internal {

constexpr uint32_t kCapScalar     = 1u << 0u;
constexpr uint32_t kCapSsse3      = 1u << 1u;
constexpr uint32_t kCapAvx2       = 1u << 2u;
constexpr uint32_t kCapAvx2Gfni   = 1u << 3u;
constexpr uint32_t kCapNeon       = 1u << 4u;
constexpr uint32_t kCapAvx512Gfni = 1u << 5u;
constexpr uint32_t kCapAvx512     = 1u << 6u;
constexpr uint32_t kCapArm64Sha3  = 1u << 7u;
constexpr uint32_t kCapArm64Sve2  = 1u << 8u;

struct Arm64HwcapFeatures {
    bool has_asimd = false;
    bool has_sha3 = false;
    bool has_sve = false;
    bool has_sve2 = false;
};

// Pure ARM64 HWCAP/sysctl -> capability-bitmask evaluator.
// Separated from live OS probes so synthetic capability matrices can be verified
// deterministically across x86-64 and ARM64 hosts.
uint32_t evaluate_arm64_isa_caps(const Arm64HwcapFeatures& f,
                                 bool compiled_neon,
                                 bool compiled_arm64_sha3,
                                 bool compiled_arm64_sve2) noexcept {
    uint32_t caps = kCapScalar;
    if (!compiled_neon || !f.has_asimd) {
        return caps;
    }
    caps |= kCapNeon;
    if (compiled_arm64_sha3 && f.has_sha3) {
        caps |= kCapArm64Sha3;
    }
    // kernels_sve2.cpp compiles with -march=armv8-a+sve2+sha3, requiring ASIMD+SHA3+SVE+SVE2.
    if (compiled_arm64_sve2 && f.has_sha3 && f.has_sve && f.has_sve2) {
        caps |= kCapArm64Sve2;
    }
    return caps;
}

struct X86CpuidFeatures {
    bool has_ssse3 = false;
    bool has_fma = false;
    bool has_popcnt = false;
    bool has_osxsave = false;
    bool has_avx = false;
    bool has_f16c = false;
    uint64_t xcr0 = 0u;
    bool has_leaf7 = false;
    bool has_bmi1 = false;
    bool has_avx2 = false;
    bool has_bmi2 = false;
    bool has_gfni = false;
    bool has_avx512f = false;
    bool has_avx512dq = false;
    bool has_avx512cd = false;
    bool has_avx512bw = false;
    bool has_avx512vl = false;
};

// Pure x86-64 CPUID -> capability-bitmask evaluator (BUG-13 + XFER-05).
// Separated from live CPUID instructions so synthetic capability matrices can be
// verified deterministically without hardware emulation.
uint32_t evaluate_x86_isa_caps(const X86CpuidFeatures& f,
                               bool msvc_abi_gates,
                               bool compiled_x86_simd,
                               bool compiled_avx512_portable,
                               bool compiled_avx512_gfni) noexcept {
    uint32_t caps = kCapScalar;
    if (!compiled_x86_simd) {
        return caps;
    }
    if (f.has_ssse3) {
        caps |= kCapSsse3;
    }
    // Confirm OS saves both XMM (bit 1) and YMM (bit 2) register state.
    if (f.has_leaf7 && f.has_osxsave && f.has_avx && ((f.xcr0 & 0x6u) == 0x6u)) {
        // BUG-13: Native MSVC /arch:AVX2 permits FMA + BMI1 + BMI2 codegen, whereas
        // GCC/Clang pure-AVX2 leaves explicitly pass -mno-fma -mno-f16c -mno-bmi -mno-bmi2.
        const bool valid_avx2 = msvc_abi_gates
                                    ? (f.has_avx2 && f.has_fma && f.has_bmi1 && f.has_bmi2)
                                    : f.has_avx2;
        if (valid_avx2) {
            caps |= kCapAvx2;

            const bool has_gfni_suite = f.has_gfni && f.has_bmi1 && f.has_bmi2 && f.has_popcnt;
            if (has_gfni_suite) {
                caps |= kCapAvx2Gfni;
            }

            // Confirm OS saves XMM (1), YMM (2), opmask k0-k7 (5), ZMM_Hi256 (6), and Hi16_ZMM (7).
            // Gate uniformly on AVX512F + AVX512DQ + AVX512BW + AVX512VL across GCC, Clang, and
            // MSVC (aligned with tests/audit_isa.py; GCC 13.x can emit EVEX.256 vextracti64x2
            // even under -mno-avx512dq, and every real AVX512F+BW+VL CPU implements AVX512DQ).
            const bool os_avx512 = (f.xcr0 & 0xE6u) == 0xE6u;
            const bool base_avx512 = os_avx512 && f.has_avx512f && f.has_avx512dq &&
                                     f.has_avx512bw && f.has_avx512vl;
            // Native MSVC /arch:AVX512 additionally enables CD, F16C, and POPCNT.
            const bool extra_avx512 =
                msvc_abi_gates ? (f.has_avx512cd && f.has_f16c && f.has_popcnt) : true;

            // XFER-05: Plain AVX-512F/DQ/BW/VL (does NOT require GFNI!).
            if (compiled_avx512_portable && base_avx512 && extra_avx512) {
                caps |= kCapAvx512;
            }
            if (compiled_avx512_gfni && has_gfni_suite && base_avx512 && extra_avx512) {
                caps |= kCapAvx512Gfni;
            }
        }
    }
    return caps;
}

CheetahCpuIsa resolve_isa_from_caps(CheetahCpuIsa requested, uint32_t caps) noexcept {
    using IsaInt = std::underlying_type_t<CheetahCpuIsa>;
    IsaInt raw = 0;
    std::memcpy(&raw, &requested, sizeof(raw));
    if (raw != static_cast<IsaInt>(CHEETAH_ISA_AUTO)) {
        return requested;
    }
    // Priority order (XFER-05):
    //   AVX512_GFNI > AVX2_GFNI > AVX512 > AVX2 > NEON > SSSE3 > SCALAR
    if (caps & kCapAvx512Gfni) return CHEETAH_ISA_AVX512_GFNI;
    if (caps & kCapAvx2Gfni)   return CHEETAH_ISA_AVX2_GFNI;
    if (caps & kCapAvx512)     return CHEETAH_ISA_AVX512;
    if (caps & kCapAvx2)       return CHEETAH_ISA_AVX2;
    if (caps & kCapNeon)       return CHEETAH_ISA_NEON;
    if (caps & kCapSsse3)      return CHEETAH_ISA_SSSE3;
    return CHEETAH_ISA_SCALAR;
}

namespace {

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
    // BUG-13: Capture FMA & F16C from leaf 1 BEFORE leaf 7 overwrites ecx.
    X86CpuidFeatures feat{};
    feat.has_ssse3   = ((ecx >> 9u)  & 1u) != 0u;
    feat.has_fma     = ((ecx >> 12u) & 1u) != 0u;
    feat.has_popcnt  = ((ecx >> 23u) & 1u) != 0u;
    feat.has_osxsave = ((ecx >> 27u) & 1u) != 0u;
    feat.has_avx     = ((ecx >> 28u) & 1u) != 0u;
    feat.has_f16c    = ((ecx >> 29u) & 1u) != 0u;

    if (max_leaf >= 7u && feat.has_osxsave && feat.has_avx) {
#  if defined(_MSC_VER)
        feat.xcr0 = _xgetbv(0u);
#  else
        uint32_t xcr0_lo = 0u;
        uint32_t xcr0_hi = 0u;
        __asm__ __volatile__("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0u));
        feat.xcr0 = (static_cast<uint64_t>(xcr0_hi) << 32u) | static_cast<uint64_t>(xcr0_lo);
#  endif
        if ((feat.xcr0 & 0x6u) == 0x6u && do_cpuid(7u, 0u)) {
            feat.has_leaf7    = true;
            feat.has_bmi1     = ((ebx >> 3u)  & 1u) != 0u;
            feat.has_avx2     = ((ebx >> 5u)  & 1u) != 0u;
            feat.has_bmi2     = ((ebx >> 8u)  & 1u) != 0u;
            feat.has_avx512f  = ((ebx >> 16u) & 1u) != 0u;
            feat.has_avx512dq = ((ebx >> 17u) & 1u) != 0u;
            feat.has_avx512cd = ((ebx >> 28u) & 1u) != 0u;
            feat.has_avx512bw = ((ebx >> 30u) & 1u) != 0u;
            feat.has_avx512vl = ((ebx >> 31u) & 1u) != 0u;
            feat.has_gfni     = ((ecx >> 8u)  & 1u) != 0u;
        }
    }

#  if defined(_MSC_VER) && !defined(__clang__)
    constexpr bool kMsvcAbiGates = true;
#  else
    constexpr bool kMsvcAbiGates = false;
#  endif
#  if defined(CHEETAH_HAS_AVX512_PORTABLE)
    constexpr bool kCompiledAvx512Portable = true;
#  else
    constexpr bool kCompiledAvx512Portable = false;
#  endif
#  if defined(CHEETAH_HAS_AVX512_GFNI)
    constexpr bool kCompiledAvx512Gfni = true;
#  else
    constexpr bool kCompiledAvx512Gfni = false;
#  endif
    caps = evaluate_x86_isa_caps(feat,
                                 kMsvcAbiGates,
                                 /*compiled_x86_simd=*/true,
                                 kCompiledAvx512Portable,
                                 kCompiledAvx512Gfni);
# endif  // CHEETAH_HAS_X86_SIMD

#elif defined(__aarch64__) || defined(_M_ARM64)
# if defined(CHEETAH_HAS_NEON)
    Arm64HwcapFeatures feat{};
#  if defined(__linux__)
    constexpr unsigned long kAsimdBit =
#   ifdef HWCAP_ASIMD
        static_cast<unsigned long>(HWCAP_ASIMD);
#   else
        (1UL << 1u);
#   endif
    constexpr unsigned long kSha3Bit =
#   ifdef HWCAP_SHA3
        static_cast<unsigned long>(HWCAP_SHA3);
#   else
        (1UL << 17u);
#   endif
    constexpr unsigned long kSveBit =
#   ifdef HWCAP_SVE
        static_cast<unsigned long>(HWCAP_SVE);
#   else
        (1UL << 22u);
#   endif
    constexpr unsigned long kSve2Bit =
#   ifdef HWCAP2_SVE2
        static_cast<unsigned long>(HWCAP2_SVE2);
#   else
        (1UL << 1u);
#   endif
    const unsigned long hwcap = getauxval(AT_HWCAP);
#   ifdef AT_HWCAP2
    const unsigned long hwcap2 = getauxval(AT_HWCAP2);
#   else
    const unsigned long hwcap2 = 0UL;
#   endif
    feat.has_asimd = (hwcap & kAsimdBit) != 0UL;
    feat.has_sha3  = (hwcap & kSha3Bit) != 0UL;
    feat.has_sve   = (hwcap & kSveBit) != 0UL;
    feat.has_sve2  = (hwcap2 & kSve2Bit) != 0UL;
#  elif defined(__APPLE__)
    feat.has_asimd = true;
    int sha3_val = 0;
    size_t sha3_len = sizeof(sha3_val);
    if (sysctlbyname("hw.optional.arm.FEAT_SHA3", &sha3_val, &sha3_len, nullptr, 0) == 0 && sha3_val != 0) {
        feat.has_sha3 = true;
    } else {
        sha3_val = 0;
        sha3_len = sizeof(sha3_val);
        if (sysctlbyname("hw.optional.armv8_2_sha3", &sha3_val, &sha3_len, nullptr, 0) == 0 && sha3_val != 0) {
            feat.has_sha3 = true;
        }
    }
#  else
    // AArch64 on Windows ARM64, BSD, etc. guarantees ASIMD/NEON.
    feat.has_asimd = true;
#  endif
#  if defined(CHEETAH_HAS_ARM64_SHA3) || defined(CHEETAH_HAS_NEON_SHA3)
    constexpr bool kCompiledArm64Sha3 = true;
#  else
    constexpr bool kCompiledArm64Sha3 = false;
#  endif
#  if defined(CHEETAH_HAS_ARM64_SVE2)
    constexpr bool kCompiledArm64Sve2 = true;
#  else
    constexpr bool kCompiledArm64Sve2 = false;
#  endif
    caps = evaluate_arm64_isa_caps(feat, /*compiled_neon=*/true, kCompiledArm64Sha3, kCompiledArm64Sve2);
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
    using IsaInt = std::underlying_type_t<CheetahCpuIsa>;
    IsaInt raw = 0;
    std::memcpy(&raw, &isa, sizeof(raw));
    const uint32_t caps = cached_host_caps();
    switch (raw) {
        case static_cast<IsaInt>(CHEETAH_ISA_AUTO):      return true;
        case static_cast<IsaInt>(CHEETAH_ISA_SCALAR):    return (caps & kCapScalar) != 0u;
        case static_cast<IsaInt>(CHEETAH_ISA_SSSE3):     return (caps & kCapSsse3) != 0u;
        case static_cast<IsaInt>(CHEETAH_ISA_AVX2):      return (caps & kCapAvx2) != 0u;
        case static_cast<IsaInt>(CHEETAH_ISA_AVX2_GFNI):   return (caps & kCapAvx2Gfni) != 0u;
        case static_cast<IsaInt>(CHEETAH_ISA_NEON):        return (caps & kCapNeon) != 0u;
        case static_cast<IsaInt>(CHEETAH_ISA_AVX512_GFNI): return (caps & kCapAvx512Gfni) != 0u;
        case static_cast<IsaInt>(CHEETAH_ISA_AVX512):      return (caps & kCapAvx512) != 0u;
        default:                                           return false;
    }
}

CheetahCpuIsa resolve_isa(CheetahCpuIsa requested) noexcept {
    return resolve_isa_from_caps(requested, cached_host_caps());
}

bool arm64_has_sha3() noexcept {
    return (cached_host_caps() & kCapArm64Sha3) != 0u;
}

bool has_neon_sha3() noexcept {
    return arm64_has_sha3();
}

bool arm64_has_sve2() noexcept {
    return (cached_host_caps() & kCapArm64Sve2) != 0u;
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
    using ResInt = std::underlying_type_t<CheetahResult>;
    ResInt raw = 0;
    std::memcpy(&raw, &result, sizeof(raw));
    switch (raw) {
        case static_cast<ResInt>(CHEETAH_SUCCESS):              return "CHEETAH_SUCCESS";
        case static_cast<ResInt>(CHEETAH_NEED_MORE_DATA):       return "CHEETAH_NEED_MORE_DATA";
        case static_cast<ResInt>(CHEETAH_INVALID_ARGUMENT):     return "CHEETAH_INVALID_ARGUMENT";
        case static_cast<ResInt>(CHEETAH_INVALID_COUNTS):       return "CHEETAH_INVALID_COUNTS";
        case static_cast<ResInt>(CHEETAH_INVALID_SIZE):         return "CHEETAH_INVALID_SIZE";
        case static_cast<ResInt>(CHEETAH_BAD_ALIGNMENT):        return "CHEETAH_BAD_ALIGNMENT";
        case static_cast<ResInt>(CHEETAH_WORKSPACE_TOO_SMALL):  return "CHEETAH_WORKSPACE_TOO_SMALL";
        case static_cast<ResInt>(CHEETAH_UNSUPPORTED):          return "CHEETAH_UNSUPPORTED";
        case static_cast<ResInt>(CHEETAH_PLATFORM_UNSUPPORTED): return "CHEETAH_PLATFORM_UNSUPPORTED";
        case static_cast<ResInt>(CHEETAH_NOT_INITIALIZED):      return "CHEETAH_NOT_INITIALIZED";
        case static_cast<ResInt>(CHEETAH_OUT_OF_MEMORY):        return "CHEETAH_OUT_OF_MEMORY";
        case static_cast<ResInt>(CHEETAH_INTERNAL_ERROR):       return "CHEETAH_INTERNAL_ERROR";
        case static_cast<ResInt>(CHEETAH_DATA_CORRUPTED):       return "CHEETAH_DATA_CORRUPTED";
        case static_cast<ResInt>(CHEETAH_UNCORRECTABLE):        return "CHEETAH_UNCORRECTABLE";
        default:                                                return "CHEETAH_UNKNOWN_RESULT";
    }
}

CHEETAH_EXPORT const char* cheetah_engine_name(CheetahEngine engine) {
    using EngInt = std::underlying_type_t<CheetahEngine>;
    EngInt raw = 0;
    std::memcpy(&raw, &engine, sizeof(raw));
    switch (raw) {
        case static_cast<EngInt>(CHEETAH_ENGINE_AUTO):      return "AUTO";
        case static_cast<EngInt>(CHEETAH_ENGINE_DIRECT):    return "DIRECT";
        case static_cast<EngInt>(CHEETAH_ENGINE_GF256_LCH): return "GF256_LCH";
        case static_cast<EngInt>(CHEETAH_ENGINE_TOWER_LCH): return "TOWER_LCH_GF65536";
        default:                                            return "UNKNOWN_ENGINE";
    }
}

CHEETAH_EXPORT const char* cheetah_isa_name(CheetahCpuIsa isa) {
    using IsaInt = std::underlying_type_t<CheetahCpuIsa>;
    IsaInt raw = 0;
    std::memcpy(&raw, &isa, sizeof(raw));
    switch (raw) {
        case static_cast<IsaInt>(CHEETAH_ISA_AUTO):      return "AUTO";
        case static_cast<IsaInt>(CHEETAH_ISA_SCALAR):    return "SCALAR";
        case static_cast<IsaInt>(CHEETAH_ISA_SSSE3):     return "SSSE3";
        case static_cast<IsaInt>(CHEETAH_ISA_AVX2):      return "AVX2";
        case static_cast<IsaInt>(CHEETAH_ISA_AVX2_GFNI):   return "AVX2_GFNI";
        case static_cast<IsaInt>(CHEETAH_ISA_NEON):        return "NEON";
        case static_cast<IsaInt>(CHEETAH_ISA_AVX512_GFNI): return "AVX512_GFNI";
        case static_cast<IsaInt>(CHEETAH_ISA_AVX512):      return "AVX512";
        default:                                           return "UNKNOWN_ISA";
    }
}

CHEETAH_EXPORT size_t cheetah_alignment(void) {
    return CHEETAH_ALIGNMENT;
}

CHEETAH_EXPORT size_t cheetah_granularity(void) {
    return CHEETAH_GRANULARITY;
}

CHEETAH_EXPORT void* cheetah_alloc_aligned(size_t bytes) {
    if (bytes == 0u || bytes > (std::numeric_limits<size_t>::max() - (CHEETAH_ALIGNMENT - 1u))) {
        return nullptr;
    }
    const size_t rounded = (bytes + (CHEETAH_ALIGNMENT - 1u)) & ~size_t(CHEETAH_ALIGNMENT - 1u);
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
