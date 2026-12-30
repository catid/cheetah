// swift-tools-version: 5.9
// Zero-unsafe compiler flags SwiftPM package for Cheetah (iOS / macOS / tvOS / visionOS).
// Dispatches NEON_V80 -> NEON_PMULL -> NEON_SHA3 (EOR3) at runtime on Apple Silicon & iPhone,
// and portable Scalar on legacy x86_64 Simulator.

import PackageDescription

let package = Package(
    name: "Cheetah",
    platforms: [
        .iOS(.v15),
        .macOS(.v12),
        .tvOS(.v15),
        .visionOS(.v1),
    ],
    products: [
        .library(name: "CCheetah", targets: ["CCheetah"]),
    ],
    targets: [
        .target(
            name: "CCheetah",
            path: ".",
            sources: [
                "src/cheetah_cpu.cpp",
                "src/cheetah.cpp",
                "src/cheetah_scrub.cpp",
                "src/internal/core/topology.cpp",
                "src/internal/regime2b/regime2b_tower_lch32.cpp",
                "src/internal/portable/portable_codecs.cpp",
                "src/internal/portable/kernels_scalar.cpp",
                "src/internal/shard_ec/shard_ec.cpp",
                "src/internal/shard_ec/parity_update.cpp",
                "src/internal/shard_ec/parity_update_cantor_gf16.cpp",
                "src/internal/portable/kernels_neon.cpp",
                "src/internal/portable/kernels_neon_pmull.cpp",
                "src/internal/portable/kernels_neon_sha3.cpp",
                "src/internal/scrub/scrub_kernels_arm64_aes.cpp",
                "src/internal/scrub/scrub_kernels_aesni.cpp",
            ],
            publicHeadersPath: "include",
            cxxSettings: [
                .headerSearchPath("src"),
                .headerSearchPath("src/internal"),
                .define("CHEETAH_SWIFTPM_BUILD", to: "1"),
                .define("CHEETAH_BASELINE_ARMV80_ONLY", to: "1"),
                .define("CHEETAH_HAS_ARM64_AES", to: "1"),
                .define("CHEETAH_HAS_X86_AESNI", to: "1"),
            ]
        ),
    ],
    cxxLanguageStandard: .cxx20
)
