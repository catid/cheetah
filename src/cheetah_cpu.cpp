/*
    Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
    BSD-3-Clause License — see License.md.

    Strictly baseline-ISA runtime CPU feature detection and non-SIMD helpers
    (compiled with ZERO AVX/AVX2/GFNI/SSSE3/BMI/POPCNT flags on x86-64 and
    plain baseline flags on ARM/RISC-V/PowerPC/etc.) so cheetah_detected_isa()
    and all public helpers never execute unsupported SIMD instructions on any CPU.
*/

#if !defined(CHEETAH_SWIFTPM_BUILD) && !defined(_M_ARM64EC) && \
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
#include "core/cpu_caps.hpp"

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
#elif defined(__APPLE__) && (defined(__aarch64__) || defined(_M_ARM64))
# include <sys/sysctl.h>
#elif (defined(__linux__) || defined(__ANDROID__) || defined(__FreeBSD__) || defined(__OpenBSD__)) && \
      (defined(__aarch64__) || defined(__arm__))
# include <sys/auxv.h>
# if __has_include(<asm/hwcap.h>)
#  include <asm/hwcap.h>
# endif
# if defined(__aarch64__)
// Standard ELF AArch64 AT_HWCAP / AT_HWCAP2 bit positions across Linux, Android, FreeBSD, and OpenBSD.
#  ifndef AT_HWCAP
#   define AT_HWCAP 25
#  endif
#  ifndef AT_HWCAP2
#   define AT_HWCAP2 26
#  endif
#  ifndef HWCAP_ASIMD
#   define HWCAP_ASIMD (1UL << 1u)
#  endif
#  ifndef HWCAP_AES
#   define HWCAP_AES (1UL << 3u)
#  endif
#  ifndef HWCAP_PMULL
#   define HWCAP_PMULL (1UL << 4u)
#  endif
#  ifndef HWCAP_SHA3
#   define HWCAP_SHA3 (1UL << 17u)
#  endif
#  ifndef HWCAP_ASIMDDP
#   define HWCAP_ASIMDDP (1UL << 20u)
#  endif
#  ifndef HWCAP_SVE
#   define HWCAP_SVE (1UL << 22u)
#  endif
#  ifndef HWCAP2_SVE2
#   define HWCAP2_SVE2 (1UL << 1u)
#  endif
#  ifndef HWCAP2_I8MM
#   define HWCAP2_I8MM (1UL << 13u)
#  endif
# endif
#endif

#if defined(_WIN32)
# include <malloc.h>
# if defined(__aarch64__) || defined(_M_ARM64)
#  ifndef WIN32_LEAN_AND_MEAN
#   define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#   define NOMINMAX
#  endif
#  include <windows.h>
#  ifndef PF_ARM_V8_CRYPTO_INSTRUCTIONS_AVAILABLE
#   define PF_ARM_V8_CRYPTO_INSTRUCTIONS_AVAILABLE 30
#  endif
#  ifndef PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE
#   define PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE 43
#  endif
#  ifndef PF_ARM_SVE_INSTRUCTIONS_AVAILABLE
#   define PF_ARM_SVE_INSTRUCTIONS_AVAILABLE 46
#  endif
#  ifndef PF_ARM_SVE2_INSTRUCTIONS_AVAILABLE
#   define PF_ARM_SVE2_INSTRUCTIONS_AVAILABLE 47
#  endif
#  ifndef PF_ARM_SHA3_INSTRUCTIONS_AVAILABLE
#   define PF_ARM_SHA3_INSTRUCTIONS_AVAILABLE 64
#  endif
#  ifndef PF_ARM_V82_I8MM_INSTRUCTIONS_AVAILABLE
#   define PF_ARM_V82_I8MM_INSTRUCTIONS_AVAILABLE 66
#  endif
# endif
#endif

namespace cheetah_internal {

// Pure ARM64 HWCAP/sysctl -> capability-bitmask evaluator.
// Separated from live OS probes so synthetic capability matrices can be verified
// deterministically across x86-64 and ARM64 hosts.
uint32_t evaluate_arm64_isa_caps(const Arm64HwcapFeatures& f,
                                 bool compiled_neon,
                                 bool compiled_arm64_sha3,
                                 bool compiled_arm64_sve2,
                                 bool compiled_arm64_pmull) noexcept {
    uint32_t caps = kCapScalar;
    if (!compiled_neon || !f.has_asimd) {
        return caps;
    }
    caps |= kCapNeon;
    if (compiled_arm64_pmull && f.has_pmull) caps |= kCapArm64Pmull;
    if (f.has_aes)     caps |= kCapArm64Aes;
    if (f.has_dotprod) caps |= kCapArm64DotProd;
    if (f.has_i8mm)    caps |= kCapArm64I8mm;
    if (compiled_arm64_sha3 && f.has_sha3) {
        caps |= kCapArm64Sha3;
    }
    // kernels_sve2.cpp compiles with -march=armv8-a+sve2+sha3, requiring ASIMD+SHA3+SVE+SVE2.
    if (compiled_arm64_sve2 && f.has_sha3 && f.has_sve && f.has_sve2) {
        caps |= kCapArm64Sve2;
    }
    return caps;
}

uint32_t evaluate_arm64_isa_caps(const Arm64HwcapFeatures& f,
                                 bool compiled_neon,
                                 bool compiled_arm64_sha3,
                                 bool compiled_arm64_sve2) noexcept {
    return evaluate_arm64_isa_caps(
        f, compiled_neon, compiled_arm64_sha3, compiled_arm64_sve2, /*compiled_arm64_pmull=*/true);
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
    if (caps & kCapArm64Sve2)  return CHEETAH_ISA_SVE2;
    if (caps & kCapArm64Sha3)  return CHEETAH_ISA_NEON_SHA3;
    if (caps & kCapNeon)       return CHEETAH_ISA_NEON;
    if (caps & kCapSsse3)        return CHEETAH_ISA_SSSE3;
    if (caps & kCapWasmSimd128)  return CHEETAH_ISA_WASM_SIMD128;
    return CHEETAH_ISA_SCALAR;
}

namespace {

uint32_t probe_cached_host_caps() noexcept {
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
    const bool has_x86_aesni = ((ecx >> 25u) & 1u) != 0u;
    bool has_x86_vaes = false;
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
            has_x86_vaes      = ((ecx >> 9u)  & 1u) != 0u;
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
    (void)has_x86_aesni;
    (void)has_x86_vaes;
#  if defined(CHEETAH_HAS_X86_AESNI)
    if (has_x86_aesni) {
        caps |= kCapX86Aesni;
    }
#  endif
#  if defined(CHEETAH_HAS_X86_VAES)
    if (has_x86_aesni && has_x86_vaes && ((caps & (kCapAvx512 | kCapAvx512Gfni)) != 0u)) {
        caps |= kCapX86Vaes;
    }
#  endif
# endif  // CHEETAH_HAS_X86_SIMD

#elif defined(__aarch64__) || defined(_M_ARM64)
# if defined(CHEETAH_HAS_NEON) || defined(CHEETAH_SWIFTPM_BUILD)
    Arm64HwcapFeatures feat{};
#  if defined(__APPLE__)
    feat.has_asimd = true;
    const auto apple_feat = [](const char* primary, const char* legacy, bool default_present) noexcept -> bool {
        int value = 0;
        size_t len = sizeof(value);
        if (::sysctlbyname(primary, &value, &len, nullptr, 0) == 0 && len == sizeof(value)) {
            return value != 0;
        }
        if (legacy != nullptr) {
            value = 0;
            len = sizeof(value);
            if (::sysctlbyname(legacy, &value, &len, nullptr, 0) == 0 && len == sizeof(value)) {
                return value != 0;
            }
        }
        return default_present;
    };
    // Every 64-bit Apple ARM64 SoC since A7 implements FEAT_PMULL and FEAT_AES; pre-iOS-15
    // kernels omit hw.optional.arm.FEAT_{PMULL,AES} (ENOENT), so default-present=true there.
    feat.has_pmull   = apple_feat("hw.optional.arm.FEAT_PMULL", "hw.optional.armv8_pmull", true);
    feat.has_aes     = apple_feat("hw.optional.arm.FEAT_AES", "hw.optional.armv8_aes", true);
    feat.has_dotprod = apple_feat("hw.optional.arm.FEAT_DotProd", "hw.optional.armv8_2_dp", false) ||
                       apple_feat("hw.optional.armv8_2_dotprod", nullptr, false);
    feat.has_i8mm    = apple_feat("hw.optional.arm.FEAT_I8MM", nullptr, false);
    feat.has_sha3    = apple_feat("hw.optional.arm.FEAT_SHA3", "hw.optional.armv8_2_sha3", false);
#  elif defined(__linux__) || defined(__ANDROID__)
    const unsigned long hwcap = ::getauxval(AT_HWCAP);
    const unsigned long hwcap2 = ::getauxval(AT_HWCAP2);
    feat.has_asimd   = (hwcap & HWCAP_ASIMD) != 0UL;
    feat.has_pmull   = (hwcap & HWCAP_PMULL) != 0UL;
    feat.has_aes     = (hwcap & HWCAP_AES) != 0UL;
    feat.has_dotprod = (hwcap & HWCAP_ASIMDDP) != 0UL;
    feat.has_i8mm    = (hwcap2 & HWCAP2_I8MM) != 0UL;
    feat.has_sha3    = (hwcap & HWCAP_SHA3) != 0UL;
    feat.has_sve     = (hwcap & HWCAP_SVE) != 0UL;
    feat.has_sve2    = (hwcap2 & HWCAP2_SVE2) != 0UL;
#  elif defined(__FreeBSD__) || defined(__OpenBSD__)
    unsigned long hwcap = 0UL;
    unsigned long hwcap2 = 0UL;
    (void)::elf_aux_info(AT_HWCAP, &hwcap, sizeof(hwcap));
    (void)::elf_aux_info(AT_HWCAP2, &hwcap2, sizeof(hwcap2));
    feat.has_asimd   = (hwcap == 0UL) ? true : ((hwcap & HWCAP_ASIMD) != 0UL);
    feat.has_pmull   = (hwcap & HWCAP_PMULL) != 0UL;
    feat.has_aes     = (hwcap & HWCAP_AES) != 0UL;
    feat.has_dotprod = (hwcap & HWCAP_ASIMDDP) != 0UL;
    feat.has_i8mm    = (hwcap2 & HWCAP2_I8MM) != 0UL;
    feat.has_sha3    = (hwcap & HWCAP_SHA3) != 0UL;
    feat.has_sve     = (hwcap & HWCAP_SVE) != 0UL;
    feat.has_sve2    = (hwcap2 & HWCAP2_SVE2) != 0UL;
#  elif defined(_WIN32)
    feat.has_asimd = true;
    const bool win_crypto = (::IsProcessorFeaturePresent(PF_ARM_V8_CRYPTO_INSTRUCTIONS_AVAILABLE) != 0);
    feat.has_pmull   = win_crypto;
    feat.has_aes     = win_crypto;
    feat.has_dotprod = (::IsProcessorFeaturePresent(PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE) != 0);
    feat.has_i8mm    = (::IsProcessorFeaturePresent(PF_ARM_V82_I8MM_INSTRUCTIONS_AVAILABLE) != 0);
    feat.has_sha3    = (::IsProcessorFeaturePresent(PF_ARM_SHA3_INSTRUCTIONS_AVAILABLE) != 0);
    feat.has_sve     = (::IsProcessorFeaturePresent(PF_ARM_SVE_INSTRUCTIONS_AVAILABLE) != 0);
    feat.has_sve2    = (::IsProcessorFeaturePresent(PF_ARM_SVE2_INSTRUCTIONS_AVAILABLE) != 0);
#  else
    // Other AArch64 targets (e.g. NetBSD) guarantee ASIMD/NEON.
    feat.has_asimd = true;
#  endif
#  if defined(CHEETAH_HAS_ARM64_PMULL) || defined(CHEETAH_HAS_NEON_PMULL) || defined(CHEETAH_SWIFTPM_BUILD)
    constexpr bool kCompiledArm64Pmull = true;
#  else
    constexpr bool kCompiledArm64Pmull = false;
#  endif
#  if defined(CHEETAH_HAS_ARM64_SHA3) || defined(CHEETAH_HAS_NEON_SHA3) || defined(CHEETAH_SWIFTPM_BUILD)
    constexpr bool kCompiledArm64Sha3 = true;
#  else
    constexpr bool kCompiledArm64Sha3 = false;
#  endif
#  if defined(CHEETAH_HAS_ARM64_SVE2)
    constexpr bool kCompiledArm64Sve2 = true;
#  else
    constexpr bool kCompiledArm64Sve2 = false;
#  endif
    caps = evaluate_arm64_isa_caps(
        feat, /*compiled_neon=*/true, kCompiledArm64Sha3, kCompiledArm64Sve2, kCompiledArm64Pmull);
# endif  // CHEETAH_HAS_NEON || CHEETAH_SWIFTPM_BUILD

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
#elif defined(__wasm__) && (defined(CHEETAH_HAS_WASM_SIMD128) || defined(__wasm_simd128__))
    caps |= kCapWasmSimd128;
#endif

    return caps;
}

std::atomic<uint32_t> g_caps_cache{0u};

uint32_t cached_host_caps() noexcept {
    uint32_t c = g_caps_cache.load(std::memory_order_acquire);
    if (c != 0u) {
        return c;
    }
    c = probe_cached_host_caps();
    g_caps_cache.store(c, std::memory_order_release);
    return c;
}

}  // namespace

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
        case static_cast<IsaInt>(CHEETAH_ISA_NEON_SHA3):   return (caps & kCapArm64Sha3) != 0u;
        case static_cast<IsaInt>(CHEETAH_ISA_SVE2):         return (caps & kCapArm64Sve2) != 0u;
        case static_cast<IsaInt>(CHEETAH_ISA_WASM_SIMD128): return (caps & kCapWasmSimd128) != 0u;
        default:                                           return false;
    }
}

CheetahCpuIsa resolve_isa(CheetahCpuIsa requested) noexcept {
    return resolve_isa_from_caps(requested, cached_host_caps());
}

uint32_t arm64_capabilities() noexcept {
    return cached_host_caps() & (kCapNeon | kCapArm64Pmull | kCapArm64Aes | kCapArm64DotProd |
                                 kCapArm64I8mm | kCapArm64Sha3 | kCapArm64Sve2);
}

bool arm64_has_pmull() noexcept {
    return (arm64_capabilities() & kCapArm64Pmull) != 0u;
}

bool x86_has_aesni() noexcept {
    return (cached_host_caps() & kCapX86Aesni) != 0u;
}

bool x86_has_vaes() noexcept {
    return (cached_host_caps() & kCapX86Vaes) != 0u;
}

bool arm64_has_aes() noexcept {
    return (arm64_capabilities() & kCapArm64Aes) != 0u;
}

bool arm64_has_dotprod() noexcept {
    return (arm64_capabilities() & kCapArm64DotProd) != 0u;
}

bool arm64_has_i8mm() noexcept {
    return (arm64_capabilities() & kCapArm64I8mm) != 0u;
}

bool arm64_has_sha3() noexcept {
    return (arm64_capabilities() & kCapArm64Sha3) != 0u;
}

bool has_neon_sha3() noexcept {
    return arm64_has_sha3();
}

bool arm64_has_sve2() noexcept {
    return (arm64_capabilities() & kCapArm64Sve2) != 0u;
}

}  // namespace cheetah_internal

extern "C" {

CHEETAH_EXPORT CheetahCpuIsa cheetah_detected_isa(void) {
    return cheetah_internal::resolve_isa(CHEETAH_ISA_AUTO);
}

CHEETAH_EXPORT CheetahOptions cheetah_options_default(void) {
    CheetahOptions opts;
    opts.engine = CHEETAH_ENGINE_AUTO;
    opts.cpu_isa = CHEETAH_ISA_AUTO;
    opts.num_threads = 1u;
    opts.spin_hold_us = 0u;
    opts.nt_policy = CHEETAH_NT_AUTO;
    opts.hint_shard_bytes = 0u;
    opts.pool = nullptr;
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
        case static_cast<ResInt>(CHEETAH_OUT_OF_MEMORY):        return "CHEETAH_OUT_OF_MEMORY";
        case static_cast<ResInt>(CHEETAH_INTERNAL_ERROR):       return "CHEETAH_INTERNAL_ERROR";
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
        case static_cast<EngInt>(CHEETAH_ENGINE_PHILCH16):  return "PHILCH16";
        case static_cast<EngInt>(CHEETAH_ENGINE_PHILCH32):  return "PHILCH32";
        default:                                            return "UNKNOWN_ENGINE";
    }
}

CHEETAH_EXPORT const char* cheetah_isa_name(CheetahCpuIsa isa) {
    using IsaInt = std::underlying_type_t<CheetahCpuIsa>;
    IsaInt raw = 0;
    std::memcpy(&raw, &isa, sizeof(raw));
    switch (raw) {
        case static_cast<IsaInt>(CHEETAH_ISA_AUTO):        return "AUTO";
        case static_cast<IsaInt>(CHEETAH_ISA_SCALAR):      return "SCALAR";
        case static_cast<IsaInt>(CHEETAH_ISA_SSSE3):       return "SSSE3";
        case static_cast<IsaInt>(CHEETAH_ISA_AVX2):        return "AVX2";
        case static_cast<IsaInt>(CHEETAH_ISA_AVX2_GFNI):   return "AVX2_GFNI";
        case static_cast<IsaInt>(CHEETAH_ISA_NEON):        return "NEON";
        case static_cast<IsaInt>(CHEETAH_ISA_AVX512_GFNI): return "AVX512_GFNI";
        case static_cast<IsaInt>(CHEETAH_ISA_AVX512):      return "AVX512";
        case static_cast<IsaInt>(CHEETAH_ISA_NEON_SHA3):   return "NEON_SHA3";
        case static_cast<IsaInt>(CHEETAH_ISA_SVE2):         return "SVE2";
        case static_cast<IsaInt>(CHEETAH_ISA_WASM_SIMD128): return "WASM_SIMD128";
        default:                                           return "UNKNOWN_ISA";
    }
}

CHEETAH_EXPORT size_t cheetah_alignment(void) {
    return CHEETAH_ALIGNMENT;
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
