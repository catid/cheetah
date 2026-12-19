# Changelog

All notable changes to Cheetah-RS are documented in this file.

## [Unreleased]

## [1.2.0] - 2026-12-19

### Performance
- **Single-Pass `R = 1, 2, 5, 7` Direct `AVX-512+GFNI` & Non-GFNI `AVX-512` Kernels (`0` wire/ABI changes):** 256-byte (`4×ZMM`) `VPTERNLOGQ` XOR for `R = 1` with branchless single-source RMW fastpath, pretransposed `Col0Ones` 1-pass `R = 2` (256 B) and `R = 5, 7` (128 B, warm + cold-DRAM non-temporal streaming) GFNI kernels, paired-ZMM `<5..7, 2>` non-GFNI `AVX-512` dispatch, and 2 KiB L1D syndrome staging in `Regime0DirectGF256::decode` for `K > 64`.
- **Zero-Spill 2-Vec / 4-Vec `AVX2` `VPSHUFB` Kernels:** Register-resident 128-byte (4-Vec) and 64-byte (2-Vec) inner loops with 512-byte `j`-outer L1D cache tiling (`0` hot-loop YMM spills across GCC-13 & Clang-20 `-O2`/`-O3`), lifting `AVX2` direct encoding and incremental parity updates across warm cache and cold DRAM.
- **Register-Hoisted Incremental Parity Updates (`0 B` workspace):** Hoists GFNI bit-matrices across `1..4` updates per fused pass, adds zero-stack in-place `AVX-512`/`AVX2` read-modify-write MAC kernels, and fuses wide `GF(2^16)`/`GF(2^32)` tail rows (`update_parity*` up to **`+49%..+80%`** on `10+6`, `16+4`, and `32+32` odd-`S`, reaching **`1.67 TB/s`** on `10+6 1 MiB 8T`).
- **Compiler Codegen Hardening:** Scoped 64-byte function alignment to Regime 0 `AVX-512` TUs and enforced compile-time row/vector unrolling so genuine `-O2` builds sustain `0` ZMM/YMM hot-loop spills across GCC-13 and Clang-20. *(Attribution: Correspondence with Jeff Reid `<jeffareid@jeffareid.net>`.)*

### Added
- **Plain 512-bit AVX-512F/BW/VL portable backend (`CHEETAH_ISA_AVX512 = 7`)** without GFNI/VBMI requirements (expanding Cheetah-RS to **7 CPU ISAs**: `AVX512_GFNI`, `AVX2_GFNI`, `AVX512`, `AVX2`, `SSSE3`, `NEON`, `SCALAR`), using split-nibble ZMM lookup tables (`split_nibble_tables.hpp`, `vec_ops_avx512.hpp`, `kernels_avx512.cpp`) across all engines and Shard-EC.
- **Unified Reduced Quotient Locator & Cropped Shifted Bulk Inverse Transform** across `GF256_LCH`, `PhiLCH16`, and `PhiLCH32`, reducing HighRate Alg-5 bulk decode transform complexity from `O(K log T)` to `O(K(1 + log q))` with exact displaced-subcoset shift handling and outside-parity recovery.
- **Pure-GF(2<sup>8</sup>) Deferred-Shear Cropped Bulk IFFT & High-Rate Encode (`PhiLCH16`, `PhiLCH32`):** Factors upper-shift `GF(2^{16})`/`GF(2^{32})` butterflies outside 256- and 512-shard coset groups into a once-per-group deferred shear with L2 sub-tiling (avoiding 4 KiB set-aliasing where feasible), 1-STLB-pass widened tiles, L3-aware HighRate dispatch, and a tightened one-shot `PhiLCH16` barycentric crossover (`should_use_direct_bary_oneshot`) preserving `PreparedRepairPlan`'s `0 B` workspace contract (`+0 B` workspace, `0` wire/ABI changes).
- **High-Rate Transposed Product-Tree Inverse Cauchy (`PhiLCH32`) & Transposed Spectral `U^T` Forney Evaluation (`Shard-EC`):** Evaluates scattered HighRate erasure and Path B Forney data magnitudes in `O(q log q + b log^2 b)` via symmetric shift-interpolation binary product trees and 1-column characteristic-2 derivative normalization (eliminating bulk derivative FFTs, with bounded call-chain stack `~25.9 KiB` typical / `< 34 KiB` extreme `T = 2^23` via on-the-fly `g <= 128` subtree recomputation in `PhiLCH32`, `+0 B` workspace).
- **Shard-EC Tier 0.75 Narrow-Prefix Multi-Row `e <= 4` Discovery:** Discovers up to `e <= 4` unknown shard corruptions alongside `s_D <= 8` known data erasures from the first `2h + s_D < R` surviving parity rows via packet-0-first streaming RCEF column basis, partial-fraction annihilated moments, stacked Hankel recurrence feeding closed-form `L = 1..4` solvers, and deterministic full-`R` verification with outside-prefix parity capture (`+0 B` workspace).
- **Tower-Native 5-Const-Mul 7-Point Toom-2.5 GF(2<sup>32</sup>) Barycentric Kernels & `PreparedRepairPlan` Multi-Output Wiring:** Accelerates multi-output `GF(2^{32})` accumulation across `AVX-512+GFNI`, plain `AVX-512`, and `AVX2` (`7` pointwise `GF(2^8)` multiplies per input–output pair vs. `9` for nested Karatsuba, with `5`-mul shared evaluation, amortized reconstruction, and `0` vector spills across all three tiers), wired end-to-end into `PhiLCH32` `PreparedRepairPlan` (`SubfieldBarycentric`, `DenseLinear`, `DualVandermonde`) and matrix-tile apply for `e >= 5` with 9-byte custom-tower operator-equivalence fallback (`+0 B` workspace, `0` ABI break).
- **Subfield-Factored GF(2<sup>32</sup>) Residual Recovery (`PhiLCH32`)** collapsing bulk shard weights on `p < 65,536` into decoupled GF(2<sup>16</sup>) arithmetic (`6` vs. `9` byte multiplies per 4 bytes, zero GF(2<sup>32</sup>) inversions on subfield shards) with 0-shuffle 128 B main-prefix kernels and quarter-lane-unpacked 64 B tail kernels.
- **Unit-Row-0 Low-Erasure Direct Fastpaths, `O(e^2)` Schechter–Cauchy Inversion, `O(e · K)` Merged Repair & Internal Prepared Multi-Stripe Repair Plans (`repair_contract.hpp`):** Internal `SharedDecodePlan` execution across Direct, `GF256_LCH`, `PhiLCH16`, and `PhiLCH32` (not part of the public C/C++ ABI), paired with in-place 2-erasure post-residual solvers (`2` muls + `2` XORs/lane after `1`-MAC+`1`-XOR per-survivor accumulation) and `12 KiB` L1d-resident aliased matmul panels.
- **Shard-EC Tier 0.5 Unified Scaled-Cauchy Single-Error Ratio Inversion:** `O(1)` candidate identification and deterministic full-`R`-row verification for intact `s = 0, R >= 3` single-shard corruptions across all non-RAID-6 systematic families, plus fused 2-column `AVX-512+GFNI` and `AVX2+GFNI` projection kernels.
- **Shard-EC Closed-Form Degree-3/4 Solvers & Deterministic Coordinate-Bit Subspace-GCD / GF(2<sup>32</sup>) Subfield-GCD Root Finders:** Replaced generic Cantor–Zassenhaus root finding across `L = 3, 4` (all `N`, via characteristic-2 cubic depression + zero-*casus-irreducibilis* 3-point DFT and characteristic-2 Ferrari quartic with 4-element Montgomery batch inversion) and `5 <= L <= 64` (`L <= 128` on `PhiLCH32` domains `> 65,536`) via Cantor/Direct vanishing-polynomial coordinate-bit bisection and GF(2<sup>32</sup>)/GF(2<sup>16</sup>) subfield-GCD with Frobenius conjugate-pair separation (`+0 B` workspace, `0` wire/ABI changes).
- **Portable SIMD upgrades:** Hoisted-nibble `gf16_matmul`, native `SSSE3`/`AVX2` `bary_accum_gf32`, ARM64 `PMULL.8H` `gf16_matmul_tile_pmull` + `bary_accum_gf32_16_block_dk1`, canonical vectorized mod-65535 FWHT, and Montgomery batch inversion in `portable_codecs.cpp`.
- **Opt-in `libFuzzer` suite (`CHEETAH_BUILD_FUZZERS`, `cmake/fuzz.cmake`, `fuzz/`)** covering C API, codec engines, and Shard-EC, plus Go native fuzz targets (`FuzzCheetahRoundTrip`, `FuzzCheetahCorrect`) and manifest-driven ELF ISA auditing (`tests/audit_isa.py`).

### Fixed & Hardened
- **Strict All-or-Nothing Shard-EC Commit Atomicity:** Added pre-commit writable overlap validation (`validate_writable_commit_disjoint`) and preflighted non-failing Mode-2 Pass-2 slice replay (`preflight_encode_slice_zero_null` / `encode_slice_zero_null_noexcept` / `replay_syn_slice_noexcept`), preventing any partial modification of caller shard or `recovered_*` destination buffers on failure (under the disjointness contract, while preserving `include/cheetah.h`'s untouched-`out_report` guarantee on preflight rejections).
- **C99/C11/C++20 ABI & Lifetime Safety:** Fixed-width 32-bit public enums immune to `-fshort-enums` (`sizeof(CheetahOptions) == 20 B`), `start_lifetime_array<T>` workspace materialization, and hardened baseline SSE2 / `clang-cl` / `-mno-sse4a` / `-mno-sse2avx` isolation across CMake and Python wheel builds (`setup.py`).
- **Affinity-Decoupled Topology & Dispatch Hygiene:** Dynamic live `sched_getaffinity` filtering over cached online host topology (`> 1024` CPU `ReusableCpuSet` support), CCD-local sub-team dispatch, uniform `AVX512DQ` runtime gating, and saturating `clamp_chunk_64` / `analytic_fallback` arithmetic.
- **Multi-Language Parity (`C++20`, `Python`, `Rust`, `Go`):** Exposed `CHEETAH_ISA_AVX512 = 7` across all language bindings, adding a reusable Rust `cheetah_rs` crate (`examples/rust/src/lib.rs`), Go `examples/go/cheetah` package, and Python `K + R <= 64` thread-safe stack bookkeeping alongside hardened buffer-lifetime, alignment, and overlap checks.

### Compatibility
- 100% backward wire-format compatible with `v2.0.0` and `v2.1.0` across all `(K, R)` shapes and all 7 CPU ISAs (frozen `tests/wire_vectors.json` verified).
- C11 ABI remains `CHEETAH_API_VERSION == 2` with all 33 `CHEETAH_EXPORT` symbols preserved (`CHEETAH_ISA_AVX512 = 7` appended to `CheetahCpuIsa`).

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
