# Changelog

All notable changes to Cheetah-RS are documented in this file.

## [Unreleased]

## [3.1.0] - 2026-12-24

### Added
- **Sub-Block `AES128-MMO` Witness Scrubbing & Beyond-`floor(R/2)` Bit-Rot Healing (`include/cheetah/scrub.h`, `CHEETAH_2.1` ABI Extension):** Adds `cheetah_plan_scrub_scratch_bytes`, `cheetah_plan_witness_generate`, and `cheetah_plan_scrub_extents` (`3` versioned `CHEETAH_2.1` exports alongside the `27` `CHEETAH_2.0` exports; `30` total exports in `libcheetah.so.3`). Attaching `16 B` hardware-accelerated (`AVX-512+VAES`, `AES-NI`, `ARMv8-AES`, portable scalar) witness tags per `4 KiB` sector (`0.3906%`, matching native NVMe `4096+16 B` metadata) heals up to **`e_data + e_tag <= R` (`2x floor(R/2)`)** silently corrupted drives per LBA with `0 B` shard data rewrite on tag-only bit-rot, fail-closed refusal at `>= R + 1` mismatches, and a `0%`-tag Mode B Cross-LBA suspect-to-erasure promotion fallback.
- **6 New Zero-Mathlib Lean 4 Sub-Block Witness Theorems (`proofs/subblock_witness_bounds/`):** Machine-checks beyond-half-distance unique recovery (`e_data + e_tag <= R`), tag-only zero-rewrite safety, and the `R + 1` Singleton converse, bringing Cheetah's formal verification suite to **`44` machine-checked Lean 4 theorems** (`38` in `proofs/tower_lch_shard_ec/` + `6` in `proofs/subblock_witness_bounds/`).
- **Unified `purrfec-cheetah` (`3.1.0`) Cross-Language & Edge Packaging:** Aligns PyPI (`pip install purrfec-cheetah`, `import cheetah_rs`), crates.io (`purrfec-cheetah` + `purrfec-cheetah-sys` `3.1.0`), Go (`bindings/go/`), freestanding zero-import WebAssembly `SIMD128` (`bindings/wasm/`), Apple SwiftPM (`Package.swift` + XCFramework), and Android 15+ `16 KiB`-page NDK builds.

## [3.0.0] - 2026-12-21

### Breaking Wire & ABI Changes
- **Primitive `0x11D` `GF(2^8)` Base Polynomial & `Cantor-8` Basis Migration:** Unified the base field from `0x11B` (`x^8 + x^4 + x^3 + x + 1`) to primitive **`0x11D` (`x^8 + x^4 + x^3 + x^2 + 1`, generator `alpha = 0x02`)** with the explicit **`Cantor-8` Artin–Schreier basis** across all engines (`DIRECT`, `GF256_LCH`, `PhiLCH16`, `PhiLCH32`), incremental parity updates, and `Shard-EC`. This intentionally **breaks wire-format compatibility with `v2.0.0` and `v2.1.0`**; the `0x11D` Tower-LCH wire format is frozen from **`v3.0.0` onward** and locked across C11, C++20, Rust, Go, and Python via [`tests/wire_vectors.json`](tests/wire_vectors.json).
- **Clean-Slate `CHEETAH_2.0` (`libcheetah.so.3`) 27-Symbol C11 ABI & Zero-Exception C++20 `<cheetah.hpp>`:** Streamlined the shared-library surface to **27 versioned `CHEETAH_2.0` exports** (`CHEETAH_API_VERSION == 2`, `SOVERSION 3`), compiled strictly with `-fno-exceptions -fno-rtti -fno-lto`, `0` hot-path heap allocations, caller-owned workspaces, and bounded worker-thread stacks (`<= 12,288 B`), with dual `v2_exc` / `v2_noexc` C++20 inline namespaces supporting mixed `-fexceptions` and `-fno-exceptions` consumer translation units in a single binary without ODR collisions.

### Performance
- **Single-Pass `R = 1, 2, 5, 7` Direct `AVX-512+GFNI` & Non-GFNI `AVX-512` Kernels:** 256-byte (`4×ZMM`) `VPTERNLOGQ` XOR for `R = 1` with branchless single-source RMW fastpath, pretransposed `Col0Ones` 1-pass `R = 2` (256 B) and `R = 5, 7` (128 B, warm + cold-DRAM non-temporal streaming) GFNI kernels, paired-ZMM `<5..7, 2>` non-GFNI `AVX-512` dispatch, and 2 KiB L1D syndrome staging in `Regime0DirectGF256::decode` for `K > 64`.
- **Zero-Spill 2-Vec / 4-Vec `AVX2` `VPSHUFB` Kernels:** Register-resident 128-byte (4-Vec) and 64-byte (2-Vec) inner loops with 512-byte `j`-outer L1D cache tiling (`0` hot-loop YMM spills across GCC-13 & Clang-20 `-O2`/`-O3`), lifting `AVX2` direct encoding and incremental parity updates across warm cache and cold DRAM.
- **Register-Hoisted Incremental Parity Updates & Guarded Cantor `GF(2^16)` Batch Coalescing:** Hoists GFNI bit-matrices across `1..4` updates per fused pass, adds zero-stack in-place `AVX-512`/`AVX2` read-modify-write MAC kernels, fuses wide `GF(2^16)`/`GF(2^32)` tail rows, and adds guarded Cantor-basis `GF(2^16)` sub-linear batch parity updates.
- **Compiler Codegen & Zero-Spill Hardening:** Scoped 64-byte function alignment to Regime 0 `AVX-512` TUs and enforced compile-time row/vector unrolling so `-O2` and `-O3` builds sustain `0` `%zmm`, `Q`, or `SVE` `Z`/`P` hot-loop stack spills across GCC-13, Clang-18, and Clang-20 on x86-64 and ARMv9.

### Added
- **10 Concrete ISA Backends (`+ AUTO`):** Added `ARMv9` `SVE2` (`CHEETAH_ISA_SVE2`), `ARMv8.2-A` `NEON+PMULL+SHA3` (`CHEETAH_ISA_NEON_SHA3`), plain 512-bit `AVX-512F/BW/VL` (`CHEETAH_ISA_AVX512`), and freestanding WebAssembly `SIMD128` (`CHEETAH_ISA_WASM_SIMD128`) alongside `AVX512_GFNI`, `AVX2_GFNI`, `AVX2`, `SSSE3`, baseline `ARMv8.0-A` `NEON`, and `SCALAR`.
- **Guarded Cantor `Compact-64` / `Rational-32` `PhiLCH16` Batch Updates, Unpadded Field-Granular Shard Lengths & Collaborative Multi-Tile `Shard-EC` (`CHEETAH_CORRECT_COLLABORATIVE_IRS`):** Supports unpadded shard lengths `0 < S <= SIZE_MAX / 4` divisible by `cheetah_plan_granularity(plan)` (`1 B` when `R == 0` across all engines; for `R > 0`, `CHEETAH_ENGINE_AUTO` uses `1 B` at `N <= 256`, `2 B` at `257 <= N <= 65,536`, and `4 B` at `65,537 <= N <= 16,777,216`, while explicit `GF(2^8)` plans use `1 B`, explicit `PhiLCH16` uses `2 B` across `1 <= N <= 65,536` [including `N <= 256`], and explicit `PhiLCH32` uses `4 B` across `1 <= N <= 16,777,216`), accelerates `AVX-512+GFNI` HighRate `PhiLCH16` batch parity updates via `Compact-64` and `Rational-32` degree-32 Cantor interpolation, and adds opt-in multi-tile collaborative Interleaved Reed–Solomon locator recovery across independent sub-stripes.
- **Unified Reduced Quotient Locator, Pure-`GF(2^8)` Deferred-Shear Cropped Bulk IFFT, Transposed Product-Tree Inverse Cauchy & 7-Point Toom-2.5 `GF(2^32)` Barycentric Kernels:** Reduces HighRate bulk decode complexity to `O(K(1 + log q))`, factors upper-shift `GF(2^16)`/`GF(2^32)` butterflies into once-per-coset deferred shears, evaluates scattered HighRate erasures and Path B Forney magnitudes via symmetric shift-interpolation product trees, and accelerates multi-output `GF(2^32)` accumulation with `0` vector spills.
- **Shard-EC Tier 0.5 Single-Error Ratio Inversion, Tier 0.75 Narrow-Prefix `u_B <= 4` Discovery & Closed-Form `L = 3, 4` / Coordinate-Bit Subspace-GCD Root Finders:** Delivers `O(1)` intact single-error identification, streaming narrow-prefix multi-row discovery for up to `4` prefix-active unknown corruptions alongside `s_D <= 8` data erasures, and deterministic zero-allocation root finding across all domains.
- **Self-Contained Out-of-Tree Language Bindings & Fuzz Suite:** Relocated and hardened `bindings/rust/` (`cheetah-sys` + `cheetah-ec`), `bindings/go/` (`cheetah`), and `bindings/python/` (`cheetah-rs`), plus `libFuzzer` harnesses (`fuzz/`) and 38 machine-checked Lean 4 theorems (`proofs/tower_lch_shard_ec/`).

### Fixed & Hardened
- **Strict All-or-Nothing Shard-EC Commit Atomicity & Disjointness Validation:** Pre-commit writable overlap validation (`validate_writable_commit_disjoint`) and non-failing Mode-2 Pass-2 slice replay prevent partial modification of caller shard or destination buffers on failure.
- **Fail-Closed Thread-Pool, Fork & Stack-Budget Verification:** Non-throwing initialization across codecs and worker topology, PID-guarded fork safety across Go and Python bindings, and static ELF + `.su` call-graph verification (`scripts/verify_worker_stack.py`, `<= 12,288 B`).

### Compatibility
- **Breaking wire-format & ABI upgrade from `v2.x`:** Not wire-compatible with `v2.0.0` or `v2.1.0` due to the `0x11B -> 0x11D` `GF(2^8)` base-field and `Cantor-8` basis unification; `0x11D` wire vectors in [`tests/wire_vectors.json`](tests/wire_vectors.json) are frozen from **`v3.0.0` onward** across all 10 concrete ISA backends (`+ AUTO`).
- Shared library SONAME is `libcheetah.so.3` (`VERSION 3.0.0`, symbol version `CHEETAH_2.0`, 27 C11 exports, `CHEETAH_API_VERSION == 2`).

## [2.1.0] - 2026-12-08

### Added
- **512-bit AVX-512F/BW/VL + GFNI backend (`CHEETAH_ISA_AVX512_GFNI = 6`)** across all four Reed-Solomon engines (`DIRECT`, `GF256_LCH`, `PhiLCH16`, `PhiLCH32`) and Shard-EC (`verify`, `locate`, `correct`), exploiting 32 ZMM registers, `VPTERNLOGD`, and 64-byte `VMOVNTDQ` non-temporal stores with zero inner-loop ZMM spills.
- **Zero-regression isolation for 128-bit and 256-bit backends:** all existing `SSSE3`, `AVX2`, and 256-bit VEX `AVX2_GFNI` leaf kernel translation units remain untouched (`-mno-avx512*`, 0 EVEX), and orchestration uses zero-overhead direct-call instantiation so `AVX2_GFNI`, `AVX2`, and `SSSE3` retain identical performance to `v2.0.0`.
- **PyPI-ready Python package (`cheetah-rs` / `import cheetah_rs`)** with a pure-C11 CPython extension (`python/cheetah_rs/_cheetah_rs.c`), PEP 3118 zero-copy `AlignedBuffer`, NumPy/`mmap` interop, GIL release, `O(M log M)` write-overlap checks, PEP 561 `.pyi` typing stubs, and automated `cibuildwheel` workflow.
- **Self-contained language examples** localized under `examples/python/`, `examples/rust/`, and `examples/go/` with zero external third-party dependencies.
- **Frozen cross-language golden wire vectors** ([tests/wire_vectors.json](tests/wire_vectors.json)) pinned to the `v2.0.0` wire format and verified across C++, Python, Rust, and Go.
- **Consumer packaging polish:** `pkg-config` (`cheetah.pc`) installation alongside `find_package(cheetah CONFIG)`, plus `CHANGELOG.md` and `SECURITY.md`.

### Compatibility
- 100% backward wire-format compatible with `v2.0.0` across all `(K, R)` shapes and all 6 CPU ISAs (`AVX512_GFNI`, `AVX2_GFNI`, `AVX2`, `SSSE3`, `NEON`, `SCALAR`).
- C11 ABI remains `CHEETAH_API_VERSION == 2` (`CHEETAH_ISA_AVX512_GFNI = 6` appended to `CheetahCpuIsa`).

## [2.0.0] - 2026-12-07

### Added
- **Pure-`(K, R)` wire-invariant auto engine dispatch** across all CPUs, ISAs, thread counts, and shard sizes up to `N = 16,777,216` (`PhiLCH32`).
- **Full `R == 0` and 100% Shard-EC support** (`verify`, `locate`, `correct`) across every engine up to `N = 16,777,216`.
- **Throughput optimizations:** multi-output `GF(2^8)`/`GF(2^16)` barycentric accumulators, single-pass fused `R == 1`/`R == 2`/Cauchy verification, spill-free Radix-8/Radix-4 fused ingress/egress LCH passes, and topology-aware multi-threading.
- **Cross-platform release packaging:** static Linux x86-64/ARM64 CLI binaries (`glibc <= 2.35`), strict ELF zero-EVEX / zero-COMDAT isolation audits, and C11/C++20 API tests.

### Changed
- Streamlined `CheetahEngine` to 4 canonical engines (`AUTO`, `DIRECT`, `GF256_LCH`, `TOWER_LCH`) and bumped `CHEETAH_API_VERSION` to `2`.

## [1.1.0] - 2026-12-05

### Added
- **Shard-level integrity verification and atomic errors-and-erasures correction (`Shard-EC`)**: `cheetah_plan_verify`, `cheetah_plan_locate`, `cheetah_plan_correct` (`2*e + s <= R` with atomic Verify-Then-Commit semantics).
- Standalone `cheetah` CLI tool (`encode`, `decode`, `verify`, `locate`, `correct`, `bench`, `selftest`, `info`).

## [1.0.0] - 2026-12-05

### Added
- Initial standalone C11/C++20 release of Cheetah-RS with Direct Cauchy/RAID-5/RAID-6, native `GF(2^8)` LCH, quadratic tower `PhiLCH16`, and double-subfield-collapsed `PhiLCH32` across `AVX2+GFNI`, `AVX2`, `SSSE3`, `NEON`, and `SCALAR`.
