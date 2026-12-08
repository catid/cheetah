# Changelog

All notable changes to Cheetah-RS are documented in this file.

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
