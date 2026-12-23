#pragma once

#include <cstdint>

namespace cheetah_internal {

inline constexpr uint32_t kCapScalar     = 1u << 0u;
inline constexpr uint32_t kCapSsse3      = 1u << 1u;
inline constexpr uint32_t kCapAvx2       = 1u << 2u;
inline constexpr uint32_t kCapAvx2Gfni   = 1u << 3u;
inline constexpr uint32_t kCapNeon       = 1u << 4u;
inline constexpr uint32_t kCapAvx512Gfni = 1u << 5u;
inline constexpr uint32_t kCapAvx512     = 1u << 6u;
inline constexpr uint32_t kCapArm64Sha3  = 1u << 7u;
inline constexpr uint32_t kCapArm64Sve2  = 1u << 8u;

// Independent hardware capabilities, never public ISA selectors.
inline constexpr uint32_t kCapArm64Pmull   = 1u << 9u;
inline constexpr uint32_t kCapArm64Aes     = 1u << 10u;
inline constexpr uint32_t kCapArm64DotProd = 1u << 11u;
inline constexpr uint32_t kCapArm64I8mm    = 1u << 12u;
inline constexpr uint32_t kCapWasmSimd128  = 1u << 13u;
inline constexpr uint32_t kCapX86Aesni     = 1u << 14u;
inline constexpr uint32_t kCapX86Vaes      = 1u << 15u;

struct Arm64HwcapFeatures {
    bool has_asimd = false;
    bool has_sha3 = false;
    bool has_sve = false;
    bool has_sve2 = false;
    bool has_pmull = false;
    bool has_aes = false;
    bool has_dotprod = false;
    bool has_i8mm = false;
};

uint32_t arm64_capabilities() noexcept;
uint32_t evaluate_arm64_isa_caps(const Arm64HwcapFeatures& f,
                                 bool compiled_neon,
                                 bool compiled_arm64_sha3,
                                 bool compiled_arm64_sve2,
                                 bool compiled_arm64_pmull) noexcept;
uint32_t evaluate_arm64_isa_caps(const Arm64HwcapFeatures& f,
                                 bool compiled_neon,
                                 bool compiled_arm64_sha3,
                                 bool compiled_arm64_sve2) noexcept;
bool arm64_has_pmull() noexcept;
bool arm64_has_aes() noexcept;
bool arm64_has_dotprod() noexcept;
bool arm64_has_i8mm() noexcept;
bool arm64_has_sha3() noexcept;
bool arm64_has_sve2() noexcept;
bool x86_has_aesni() noexcept;
bool x86_has_vaes() noexcept;

}  // namespace cheetah_internal
