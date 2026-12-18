# Cheetah — Apple Silicon (`arm/macbook`) Verification, Benchmarks & Optimization Roadmap

Branch `arm/macbook` (branched from `main` @ `7e05e42`, Commit 1: `663da49`) records the dual-machine Apple Silicon M5 Max and M4 Max audit, fixes, kernel/topology optimizations, full locked before/after benchmark matrix, pitfalls avoided, and prioritized roadmap for the next swarm.

---

## 1. Hardware, OS, Toolchain & Verified Runtime ISA Dispatch

| Machine | SoC & Core Topology | Memory & Cache Hierarchy | OS & Toolchain | Active Runtime ISA Path |
| :--- | :--- | :--- | :--- | :--- |
| **Local (`MacBook`)** | **Apple M5 Max** (`18` physical/logical cores = `6` Super + `12` Performance, `0` Efficiency) | `128 GB` unified RAM; `128 B` cache line; `128 KiB` L1I, `64 KiB` L1D, `32 MiB` aggregate fast-cluster L2 (`l3_bytes_per_ccd`) | macOS (`Darwin 26.x`, `arm64`), AppleClang `21.0.0`, CMake + Ninja `Release` (`-DCHEETAH_WARNINGS_AS_ERRORS=ON`) | `CHEETAH_ISA_NEON` (`mask = 0x21`) -> runtime `FEAT_SHA3` (`kCapNeonSha3 = 1`) -> **`NeonSha3Ops`** (`eor3.16b`, `tbl.16b`, `ld1r`, `pmull.8h`/`pmull2.8h`) |
| **Remote (`scenefit`)** | **Apple M4 Max** (Mac Studio, `16` physical/logical cores = `12` Performance + `4` Efficiency) | `64 GB` unified RAM; `128 B` cache line; `128 KiB` L1D / `192 KiB` L1I (P-core), `32 MiB` P-cluster L2 (`16 MiB` per 6-core cluster) | macOS (`Darwin 25.x`, `arm64`), AppleClang `17+`, CMake + Ninja `Release` (`-DCHEETAH_WARNINGS_AS_ERRORS=ON`) | `CHEETAH_ISA_NEON` (`mask = 0x21`) -> runtime `FEAT_SHA3` (`kCapNeonSha3 = 1`) -> **`NeonSha3Ops`** (`eor3.16b`, `tbl.16b`, `ld1r`, `pmull.8h`/`pmull2.8h`) |

### Verified Runtime SIMD / ISA Details
- **Public C11 ABI (`38/38` symbols preserved):** `cheetah_active_isa(nullptr)` returns `CHEETAH_ISA_NEON` (`cheetah_cpu_isa_mask() == 0x21` = `SCALAR | NEON`) with zero public enum or symbol additions.
- **Internal Runtime `FEAT_SHA3` (`EOR3`) Dispatch ([src/cheetah_cpu.cpp](src/cheetah_cpu.cpp), [src/internal/portable/kernels_neon_sha3.cpp](src/internal/portable/kernels_neon_sha3.cpp)):**
  - Probes `sysctlbyname("hw.optional.arm.FEAT_SHA3", ...)` (with `"hw.optional.armv8_2_sha3"` fallback) on Darwin and `getauxval(AT_HWCAP) & HWCAP_SHA3` (`1UL << 17`) on Linux AArch64 (`= 1` on both M5 Max and M4 Max).
  - Transparently upgrades `get_portable_kernels_neon()`, `get_shard_ec_kernels_neon()`, and `gf8_mac_rmw_4out_neon()` to `NeonSha3Ops` compiled in the isolated leaf TU `src/internal/portable/kernels_neon_sha3.cpp` while retaining the strict `ARMv8.0-A` `get_portable_kernels_neon_armv80()` fallback (`0` `eor3` / `0` LSE / `0` `PMULL64` in `kernels_neon.cpp.o` and all `8` baseline TUs).
  - [tests/test_portable.cpp](tests/test_portable.cpp) differentially verifies **both** `get_portable_kernels_neon_armv80()` (`ARMv8.0-A`) and `get_portable_kernels_neon()` (`ARMv8.0-A + FEAT_SHA3`) bit-exact against `SCALAR`.
- **Zero Unintended Scalar Fallbacks:** Enabled `kHasSimdGf8R8 = true` on AArch64 ([src/internal/portable/vec_ops_neon.hpp](src/internal/portable/vec_ops_neon.hpp)), replacing all 7 generic radix-2/scalar fallback decompositions (`gf8_r8_fwd`, `gf8_r8_inv`, `gf8_r8_fwd_oop`, `gf8_r8_inv_xor_acc`, `gf8_r4_inv_xor_acc`, `gf8_r4_inv_from_ptrs`, `gf8_r4_fwd_to_ptrs`) with native `32 B`/iter 2x-unrolled NEON/SHA3 kernels (`0` Q-register spills).
- **`scenefit` Connectivity Note:** Full `10/10` CTest, `audit_isa.py`, `verify_simd_spills.py`, `verify_perf_gates.py`, and all `39`-row locked `bench_ab` + `bench_10plus6_isal` benchmarks were executed and verified on `scenefit` M4 Max at working-tree state `0adda0d6...`. A subsequent 4-file cross-platform build-flag & `x86_64` Mach-O `audit_isa.py` portability touchup (`0adda0d6...` -> `4be8d135...`, touching zero C++ kernel/runtime code) was verified locally on M5 Max after `utun4` VPN DNS took `scenefit.lan` offline (`::`).

---

## 2. Summary of Commit 1 (`663da49`) Fixes, Optimizations & Verification Matrix

### Code, Build & Kernel Changes (`19 files changed, +2169 / -426`)
1. **Strict `ARMv8.0-A` Baseline Isolation & Cross-Platform Flag Hygiene ([CMakeLists.txt](CMakeLists.txt), [bindings/rust/cheetah-sys/build.rs](bindings/rust/cheetah-sys/build.rs), [bindings/python/setup.py](bindings/python/setup.py)):**
   - AppleClang `-arch arm64` defaults to `-target-cpu apple-m1` (`ARMv8.5-A`), which previously leaked `104` `ARMv8.1-A` LSE atomic instructions (`ldaddal`, `casal`) across 5 baseline TUs. Passing `-mcpu=generic+nosve+nocrypto+nosha3` alone on `APPLE` (and `-march=armv8-a+simd+nosve+nocrypto+nosha3 -mtune=generic` without `-mcpu=` on non-Apple Linux ARM64 to avoid GCC's `-Werror` `-march`/`-mcpu` conflict) eliminates `100%` of post-`ARMv8.0-A` instructions across all baseline/neon TUs and linked executables.
   - Added `-mno-sahf` to `x86_64` baseline flags in `CMakeLists.txt`, `build.rs`, and `setup.py` to prevent AppleClang `-arch x86_64` from emitting non-baseline `sahf` (`0x9e`).
2. **AArch64 SIMD Kernel & Codec Upgrades ([src/internal/portable/vec_ops_neon.hpp](src/internal/portable/vec_ops_neon.hpp), [src/internal/portable/portable_kernels_template.hpp](src/internal/portable/portable_kernels_template.hpp), [src/internal/portable/portable_codecs.cpp](src/internal/portable/portable_codecs.cpp)):**
   - **Single-pass `Rows = 1..8` `gf8_matmul_4out` & direct RMW `gf8_mac_rmw_4out`:** Accumulates up to `8` parity/erasure outputs (`16` live Q-accumulators, `32 B`/iter) in a single source pass using `vqtbl1q_u8` + `eor3.16b` (`64 B`/iter 2-source `eor3.16b` when `Rows == 1 && Row0Ones`), with `#pragma clang loop unroll(disable)` + `+w` scheduling barrier ensuring `0` Q-register stack spills.
   - **Fused 1-pass `PortableDirectGF256::decode` ($`E \gt 1`$):** Precomputes $`M_{\text{dec}} = [B^{-1} A \mid B^{-1}]`$ (`+0 B` workspace) and reconstructs all $`E`$ erased data shards directly in 1 streaming pass over $`K`$ surviving shards when $`E \cdot S_{\text{data}} \le 4 S`$, eliminating the 2-pass `syn_buf` round-trip and `128 B` sub-chunking (**`+113%..+134%`** `DIRECT decode E=6`).
   - **8-Row `PortableDirectGF256::RecoverAllErased` ($`K \le 32`$) & `verify_fused` (`+0 B` stack delta):** Doubles single-pass output rows from 4 to 8 (**`+48%..+54%`** `DIRECT verify`).
   - **Fused In-Register `tower_r4_{fwd,inv}_planar_general{,_batch}` & Full `kHasSimdGf8R8`:** Eliminates intermediate planar L1D round-trips (`3x` less L1D load/store traffic -> **`+37%..+59%`** `1T TOWER_LCH_GF65536`).
   - **32B-Paired `kNibblePairTbl` (`ldp q, q`) & `vld1q_dup_u8` (`ld1r`):** Replaces 4 KiB-separated `kNibbleLoTbl`/`kNibbleHiTbl` loads (avoiding L1D set aliasing) and `vdupq_n_p8` GP->SIMD transfers; widens `scale_buf`, `scale_xor_buf`, `affine_inplace`, `gf8_r2_{fwd,inv}`, and `sec_mem_xor_acc2` to `64 B`/iter.
3. **Apple Silicon `128 B` Cache-Line Isolation, Topology Discovery & Spin-Starvation Fix ([src/internal/core/topology.hpp](src/internal/core/topology.hpp), [src/internal/core/topology.cpp](src/internal/core/topology.cpp)):**
   - Sets `kCacheLineBytes = 128u` on `__APPLE__ && __aarch64__`, isolating `WorkerSlot`, `SpinBarrier` (`arrived_` vs `generation_`, keeping `sizeof(SpinBarrier) == 256`), `vacant_cpu_`, and `stop_`.
   - Discovers `hw.cachelinesize` and `hw.perflevel*` (`num_fast_cores = 18` on M5 Max, `12` on M4 Max; per-core L1D/L1I/L2 and `32 MiB` fast-cluster L2) via `sysctlbyname`, and sets `QOS_CLASS_USER_INITIATED` on Darwin worker threads.
   - Replaces unbounded `1.5 ms` unpinned full-machine busy-spinning with elapsed-nanosecond spin/yield thresholds gated on `nt >= online_cpus_` (leaving Linux pinned pools `100%` unchanged): eliminates the `1.03–1.51 ms` macOS full-machine dispatch cliff (`pool_all 16T` `1510.3 us` -> **`2.32 us`**, **`651.6x` faster**; `test_runtime` `185.96 s` -> **`2.13 s`**, **`87.3x` faster** on M4 Max).
4. **Mach-O (`arm64` & `x86_64`) ISA Auditor, `-Werror` Hygiene & ARM64 Shootout Harness ([tests/audit_isa.py](tests/audit_isa.py), [tests/bench_10plus6_isal.cpp](tests/bench_10plus6_isal.cpp), [src/internal/regime2b/regime2b_tower_lch32.cpp](src/internal/regime2b/regime2b_tower_lch32.cpp), [tests/cheetah_internal_tests.cpp](tests/cheetah_internal_tests.cpp), [tests/cheetah_tests.cpp](tests/cheetah_tests.cpp)):**
   - Added native `arm64` and `x86_64` Mach-O (`.o`, `.a`, `.dylib`, linked executables, `objdump --macho -d` `LC_DATA_IN_CODE` `@ KIND_JUMP_TABLE32` handling) + `"neon_sha3"` tier auditing in `tests/audit_isa.py`.
   - Guarded 3 Linux-only unused symbols under `#if defined(__linux__)` (`0` warnings under `-Werror`), and wired `CHEETAH_ISA_NEON` + non-Linux `hardware_concurrency()` fallback in `tests/bench_10plus6_isal.cpp`.

### Verification Matrix

| Gate / Suite | Local Apple M5 Max | Remote `scenefit` Apple M4 Max |
| :--- | :--- | :--- |
| `cmake --build build -j4` (`-DCHEETAH_WARNINGS_AS_ERRORS=ON`) | **PASS** (`41/41` targets, `0` warnings) | **PASS** (`41/41` targets, `0` warnings) |
| `ctest --test-dir build --output-on-failure -j4` | **10/10 PASS** (`33.5–51.5 s`, down from `147.36 s`, **`2.86x–4.40x` faster**) | **10/10 PASS** (`63.47 s`, down from `287.82 s`, **`4.53x` faster**; `test_runtime` `185.96 s` -> **`2.13 s`**) |
| `tests/audit_isa.py --self-test` | **PASS** (`21` pos + `93` neg ELF/Mach-O fixtures) | **PASS** (`21` pos + `93` neg ELF/Mach-O fixtures) |
| `tests/audit_isa.py build --check-linked-elfs --hooks-off` | **PASS** (`tiers[baseline=8, neon=1, neon_sha3=1]`, `0` leaks/spills, `38/38` exports, `6` Mach-Os, `412,401` insns) | **PASS** (`tiers[baseline=8, neon=1, neon_sha3=1]`, `0` leaks/spills, `38/38` exports, `6` Mach-Os, `412,401` insns) |
| `tests/audit_isa.py --require-shared` (`arm64` & `x86_64` Mach-O) | **PASS** (`arm64` & `x86_64` `libcheetah.dylib=38/38 exports`, `1,342,611` `x86_64` insns) | **PASS** (`38/38` header/CMake exports) |
| `scripts/verify_simd_spills.py build` | **PASS** (`0` ZMM / `0` ARM64 Q spills across 3 SIMD TUs) | **PASS** (`0` ZMM / `0` ARM64 Q spills across 3 SIMD TUs) |
| `scripts/verify_perf_gates.py` (`--self-test`, `--check-source .`, `--results-dir results`) | **PASS** (`16/16` self-tests, `62` C/C++ files, `5,230` cells) | **PASS** (`62` C/C++ files) |
| Language Bindings (`Go`, `Rust`, `Python`) | **ALL PASS** (`go test` PASS; `cargo test --release` **12/12 PASS** + `--object-map` `413,304` insns; Python `build_ext` + **29/29 PASS**) | Verified via shared C11 ABI & CTest |

---

## 3. Locked Before vs. After Benchmarks (`/tmp/purrfec_bench.lock`)

All runs serialized under `/tmp/purrfec_bench.lock`. Goodput is decimal `GB/s` ($`K \cdot S / t_{p50}`$) with `--verify` enabled on every codec row.

### 3.1 `bench_ab` — Before (`7e05e42`) vs. After (`663da49`)

| Workload (`K+R`, `S`, `T`, Engine/ISA, Op) | Local M5 Max (`18c`) Before | Local M5 Max (`18c`) After | M5 Delta | `scenefit` M4 Max (`16c`) Before | `scenefit` M4 Max (`16c`) After | M4 Delta |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `10+6`, `64 KiB`, `1T`, `GF256_LCH` (`SCALAR`), `encode` | `1.6359 GB/s` | `1.6355 GB/s` | `0.0%` | `0.4810 GB/s` | `1.6370 GB/s` | P-core warm |
| `10+6`, `64 KiB`, `1T`, `AUTO=GF256_LCH` (`NEON`), `encode` | `9.1446 GB/s` | **`9.2787 GB/s`** | `+1.5%` | `8.4859 GB/s` | **`9.6473 GB/s`** | **`+13.7%`** |
| `10+6`, `64 KiB`, `1T`, `AUTO=GF256_LCH` (`NEON`), `decode E=1` | `6.3585 GB/s` | **`6.5325 GB/s`** | `+2.7%` | `5.7988 GB/s` | **`6.4448 GB/s`** | **`+11.1%`** |
| `10+6`, `64 KiB`, `1T`, `AUTO=GF256_LCH` (`NEON`), `decode E=6` | `4.9605 GB/s` | **`5.2023 GB/s`** | `+4.9%` | `4.4766 GB/s` | **`5.0840 GB/s`** | **`+13.6%`** |
| `10+6`, `64 KiB`, `1T`, `AUTO=GF256_LCH` (`NEON`), `verify` | `9.7068 GB/s` | **`10.0446 GB/s`** | `+3.5%` | `8.7606 GB/s` | **`9.9761 GB/s`** | **`+13.9%`** |
| `10+6`, `64 KiB`, `1T`, `AUTO=GF256_LCH` (`NEON`), `correct E=3` | `4.9181 GB/s` | **`5.0199 GB/s`** | `+2.1%` | `4.5306 GB/s` | **`5.1219 GB/s`** | **`+13.1%`** |
| `10+6`, `64 KiB`, `1T`, `DIRECT` (`NEON`), `encode` | `10.4146 GB/s` | **`15.8915 GB/s`** | **`+52.6%`** | `9.5666 GB/s` | **`14.6092 GB/s`** | **`+52.7%`** |
| `10+6`, `64 KiB`, `1T`, `DIRECT` (`NEON`), `decode E=1` | `75.8464 GB/s` | **`77.3389 GB/s`** | `+2.0%` | `72.3156 GB/s` | **`80.4024 GB/s`** | **`+11.2%`** |
| `10+6`, `64 KiB`, `1T`, `DIRECT` (`NEON`), `decode E=6` | `6.1153 GB/s` | **`13.0393 GB/s`** | **`+113.2%`** | `5.6247 GB/s` | **`12.4917 GB/s`** | **`+122.1%`** |
| `10+6`, `64 KiB`, `1T`, `DIRECT` (`NEON`), `verify` (`0 B` ws) | `9.3186 GB/s` | **`13.8289 GB/s`** | **`+48.4%`** | `8.4625 GB/s` | **`13.0406 GB/s`** | **`+54.1%`** |
| `10+6`, `1 MiB`, `1T`, `AUTO=GF256_LCH` (`NEON`), `encode` | `8.4380 GB/s` | **`8.7175 GB/s`** | `+3.3%` | `8.1581 GB/s` | **`9.3155 GB/s`** | **`+14.2%`** |
| `10+6`, `1 MiB`, `1T`, `AUTO=GF256_LCH` (`NEON`), `decode E=6` | `4.5416 GB/s` | **`4.8277 GB/s`** | `+6.3%` | `4.3269 GB/s` | **`4.9632 GB/s`** | **`+14.7%`** |
| `10+6`, `1 MiB`, `8T`, `AUTO=GF256_LCH` (`NEON`), `encode` | `41.6429 GB/s` | **`41.5638 GB/s`** | `-0.2%` | `40.1017 GB/s` | **`59.0712 GB/s`** | **`+47.3%`** |
| `10+6`, `1 MiB`, `8T`, `AUTO=GF256_LCH` (`NEON`), `decode E=6` | `23.6649 GB/s` | **`24.4163 GB/s`** | `+3.2%` | `28.4762 GB/s` | **`32.7009 GB/s`** | **`+14.8%`** |
| `10+6`, `1 MiB`, `8T`, `AUTO=GF256_LCH` (`NEON`), `verify` | `38.7435 GB/s` | **`39.8714 GB/s`** | `+2.9%` | `56.8141 GB/s` | **`61.0932 GB/s`** | **`+7.5%`** |
| `10+6`, `1 MiB`, `8T`, `DIRECT` (`NEON`), `encode` | `43.7914 GB/s` | **`69.8565 GB/s`** | **`+59.5%`** | `71.8614 GB/s` | **`90.6877 GB/s`** | **`+26.2%`** |
| `10+6`, `1 MiB`, `8T`, `DIRECT` (`NEON`), `decode E=6` | `28.6986 GB/s` | **`62.3882 GB/s`** | **`+117.4%`** | `34.3163 GB/s` | **`80.1906 GB/s`** | **`+133.7%`** |
| `16+4`, `64 KiB`, `1T`, `AUTO=DIRECT` (`NEON`), `encode` | `16.1087 GB/s` | **`19.4462 GB/s`** | **`+20.7%`** | `15.1294 GB/s` | **`19.3602 GB/s`** | **`+28.0%`** |
| `16+4`, `64 KiB`, `1T`, `AUTO=DIRECT` (`NEON`), `decode E=4` | `9.9010 GB/s` | **`15.6092 GB/s`** | **`+57.7%`** | `9.0443 GB/s` | **`16.7772 GB/s`** | **`+85.5%`** |
| `16+4`, `64 KiB`, `1T`, `AUTO=DIRECT` (`NEON`), `verify` (`0 B` ws) | `15.4855 GB/s` | **`18.5606 GB/s`** | **`+19.9%`** | `13.9307 GB/s` | **`18.7298 GB/s`** | **`+34.4%`** |
| `32+32`, `1024 B`, `1T`, `AUTO=GF256_LCH` (`NEON`), `encode` | `7.4456 GB/s` | **`7.7816 GB/s`** | `+4.5%` | `6.7037 GB/s` | **`7.8643 GB/s`** | **`+17.3%`** |
| `32+32`, `1024 B`, `1T`, `AUTO=GF256_LCH` (`NEON`), `decode E=32` | `6.6191 GB/s` | **`6.8311 GB/s`** | `+3.2%` | `5.9465 GB/s` | **`6.9634 GB/s`** | **`+17.1%`** |
| `128+32`, `64 KiB`, `1T`, `AUTO=GF256_LCH` (`NEON`), `encode` | `7.7753 GB/s` | **`8.1027 GB/s`** | `+4.2%` | `8.0293 GB/s` | **`8.9528 GB/s`** | **`+11.5%`** |
| `128+32`, `64 KiB`, `1T`, `AUTO=GF256_LCH` (`NEON`), `decode E=32` | `4.1165 GB/s` | **`4.3149 GB/s`** | `+4.8%` | `4.2115 GB/s` | **`4.9210 GB/s`** | **`+16.8%`** |
| `128+32`, `64 KiB`, `8T`, `AUTO=GF256_LCH` (`NEON`), `encode` | `44.4675 GB/s` | **`46.8829 GB/s`** | `+5.4%` | `63.5100 GB/s` | **`61.1053 GB/s`** | `-3.8%` |
| `128+32`, `64 KiB`, `8T`, `AUTO=GF256_LCH` (`NEON`), `decode E=32` | `24.2482 GB/s` | **`25.7607 GB/s`** | `+6.2%` | `33.0233 GB/s` | **`34.5729 GB/s`** | `+4.7%` |
| `384+128`, `64 KiB`, `1T`, `TOWER_LCH_GF65536` (`NEON`), `encode` | `3.9414 GB/s` | **`5.3978 GB/s`** | **`+37.0%`** | `4.3461 GB/s` | **`6.9080 GB/s`** | **`+58.9%`** |
| `384+128`, `64 KiB`, `1T`, `TOWER_LCH_GF65536` (`NEON`), `decode E=128` | `2.5113 GB/s` | **`2.9154 GB/s`** | **`+16.1%`** | `2.4676 GB/s` | **`3.4483 GB/s`** | **`+39.7%`** |
| `384+128`, `64 KiB`, `8T`, `TOWER_LCH_GF65536` (`NEON`), `encode` | `24.9059 GB/s` | **`30.5326 GB/s`** | **`+22.6%`** | `34.7905 GB/s` | **`41.3119 GB/s`** | **`+18.7%`** |
| `384+128`, `64 KiB`, `8T`, `TOWER_LCH_GF65536` (`NEON`), `decode E=128` | `15.7819 GB/s` | **`17.4988 GB/s`** | **`+10.9%`** | `20.3015 GB/s` | **`23.1734 GB/s`** | **`+14.1%`** |
| `1024+256`, `64 KiB`, `18T` (M5) / `12T` (M4), `TOWER_LCH`, `encode` | `21.2443 GB/s` | **`35.9873 GB/s`** | **`+69.4%`** | `20.4603 GB/s` | **`40.2693 GB/s`** | **`+96.8%`** |
| `1024+256`, `64 KiB`, `18T` (M5) / `12T` (M4), `TOWER_LCH`, `decode E=256` | `17.3212 GB/s` | **`24.8609 GB/s`** | **`+43.5%`** | `17.6029 GB/s` | **`24.2610 GB/s`** | **`+37.8%`** |
| `1024+256`, `64 KiB`, `16T` (M4 full-machine), `TOWER_LCH`, `encode` | — | — | — | `17.5479 GB/s` | **`33.2751 GB/s`** | **`+89.6%`** |
| `1024+256`, `64 KiB`, `16T` (M4 full-machine), `TOWER_LCH`, `decode E=256` | — | — | — | `12.6066 GB/s` | **`21.6629 GB/s`** | **`+71.8%`** |
| `65536+64`, `4 KiB`, `18T` (M5) / `12T` (M4), `PhiLCH32`, `encode` | `33.8194 GB/s` | **`59.5410 GB/s`** | **`+76.1%`** | `54.5337 GB/s` | **`68.7224 GB/s`** | **`+26.0%`** |
| `65536+64`, `4 KiB`, `18T` (M5) / `12T` (M4), `PhiLCH32`, `decode E=64` | `23.1481 GB/s` | **`37.6428 GB/s`** | **`+62.6%`** | `38.1264 GB/s` | **`50.0832 GB/s`** | **`+31.4%`** |
| `pool_all`, `8T` (`chunks=16`) | `0.887 us` | `1.270 us` | sub-`2 us` | `0.870 us` | `1.154 us` | sub-`1.2 us` |
| `pool_all`, `12T` (`chunks=24`, M4 P-cores) | — | — | — | `1.100 us` | `1.631 us` | sub-`1.7 us` |
| `pool_all`, `18T` (M5) / `16T` (M4) (full-machine `hw.ncpu`) | `1033.168 us` | **`41.480 us`** | **`24.9x` faster** | `1510.340 us` | **`2.318 us`** | **`651.6x` faster** |

### 3.2 `bench_10plus6_isal` (`10+6` Warm Storage Shootout — `NEON`)

*(Prior to `663da49`, `bench_10plus6_isal` emitted `0` ARM64 Cheetah rows and detected `1` CPU on macOS.)*

| Mode & Shard Size | Operation | M5 Max `cheetah_direct` | M5 Max `cheetah_auto` | M4 Max `cheetah_direct` | M4 Max `cheetah_auto` |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `1T`, `64 KiB` | `encode` | `15.0712 GB/s` (`43.5 us`) | `8.8631 GB/s` (`73.9 us`) | `15.7424 GB/s` (`41.6 us`) | `9.4930 GB/s` (`69.0 us`) |
| `1T`, `64 KiB` | `repair_1loss` | `74.7211 GB/s` (`8.77 us`) | `6.1915 GB/s` (`105.8 us`) | `80.7118 GB/s` (`8.12 us`) | `6.3560 GB/s` (`103.1 us`) |
| `1T`, `64 KiB` | `decode_6loss` | `12.3000 GB/s` (`53.3 us`) | `5.5075 GB/s` (`119.0 us`) | `12.3531 GB/s` (`53.1 us`) | `5.7522 GB/s` (`113.9 us`) |
| `1T`, `64 KiB` | `decode_random` | `17.9397 GB/s` (`36.5 us`) | `5.5860 GB/s` (`117.3 us`) | `17.9397 GB/s` (`36.5 us`) | `5.8002 GB/s` (`113.0 us`) |
| `1T`, `64 KiB` | `update_parity` | `52.0173 GB/s` (`12.6 us`) | `49.2868 GB/s` (`13.3 us`) | `46.8985 GB/s` (`14.0 us`) | `46.6382 GB/s` (`14.1 us`) |
| `1T`, `64 KiB` | `update_parity_delta` | `56.4509 GB/s` (`11.6 us`) | `53.4306 GB/s` (`12.3 us`) | `52.9135 GB/s` (`12.4 us`) | `50.3320 GB/s` (`13.0 us`) |
| `8T`, `64 KiB` | `encode` | `67.5055 GB/s` (`9.71 us`) | `40.7081 GB/s` (`16.1 us`) | `60.2346 GB/s` (`10.9 us`) | `52.7585 GB/s` (`12.4 us`) |
| `8T`, `64 KiB` | `repair_1loss` | `209.7152 GB/s` (`3.13 us`) | `25.7687 GB/s` (`25.4 us`) | `263.7927 GB/s` (`2.48 us`) | `38.7523 GB/s` (`16.9 us`) |
| `8T`, `64 KiB` | `decode_6loss` | `56.5014 GB/s` (`11.6 us`) | `21.1017 GB/s` (`31.1 us`) | `72.9861 GB/s` (`8.98 us`) | `35.7266 GB/s` (`18.3 us`) |
| `8T`, `64 KiB` | `update_parity_delta` | `80.5556 GB/s` (`8.14 us`) | `123.0001 GB/s` (`5.33 us`) | `201.3317 GB/s` (`3.26 us`) | `188.9326 GB/s` (`3.47 us`) |
| `8T`, `1 MiB` | `encode` | `48.1458 GB/s` (`217.8 us`) | `42.4740 GB/s` (`246.9 us`) | `94.0081 GB/s` (`111.5 us`) | `57.9990 GB/s` (`180.8 us`) |
| `8T`, `1 MiB` | `repair_1loss` | `334.2075 GB/s` (`31.4 us`) | `24.4827 GB/s` (`428.3 us`) | `362.1024 GB/s` (`29.0 us`) | `40.0602 GB/s` (`261.8 us`) |
| `8T`, `1 MiB` | `decode_6loss` | `43.3819 GB/s` (`241.7 us`) | `25.0580 GB/s` (`418.5 us`) | `80.5822 GB/s` (`130.1 us`) | `37.2883 GB/s` (`281.2 us`) |
| `8T`, `1 MiB` | `decode_random` | `67.6134 GB/s` (`155.1 us`) | `24.3879 GB/s` (`430.0 us`) | `113.3093 GB/s` (`92.5 us`) | `38.1415 GB/s` (`274.9 us`) |
| `8T`, `1 MiB` | `update_parity` | `285.6455 GB/s` (`36.7 us`) | `261.0541 GB/s` (`40.2 us`) | `335.5443 GB/s` (`31.3 us`) | `318.9585 GB/s` (`32.9 us`) |
| `8T`, `1 MiB` | `update_parity_delta` | `301.0208 GB/s` (`34.8 us`) | `280.8636 GB/s` (`37.3 us`) | `352.9608 GB/s` (`29.7 us`) | `336.4379 GB/s` (`31.2 us`) |

---

## 4. Tested Pitfalls & Refined Approaches (Dead Ends to Avoid)

1. **Combining `-march=` and `-mcpu=` on ARM64 Breaks Linux GCC `-Werror`:**
   - AppleClang `-arch arm64` requires `-mcpu=generic+nosve+nocrypto+{nosha3,sha3}` to override its implicit `-target-cpu apple-m1` (`ARMv8.5-A` LSE). However, passing *both* `-march=armv8-a+...` and `-mcpu=generic+...` triggers GCC's `warning: switch '-mcpu=...' conflicts with '-march=...'` on Linux ARM64 under `-Werror`. Always branch on `APPLE` (`-mcpu=generic+...` alone) vs non-Apple Linux ARM64 (`-march=armv8-a+... -mtune=generic` without `-mcpu=`).
2. **Clang `+nocrypto` vs `+sha3` Feature-Modifier Ordering:**
   - On AppleClang/LLVM, `-mcpu=generic+sha3+nosve+nocrypto` silently *disables* `__ARM_FEATURE_SHA3` because `+nocrypto` appears after `+sha3`. Always place `+sha3` *after* `+nocrypto` (`-mcpu=generic+nosve+nocrypto+sha3`) and keep `#if !defined(__ARM_FEATURE_SHA3) #error` in `kernels_neon_sha3.cpp`.
3. **Chunk-Counted Spin-Yielding (`yield_after_chunks = 4..16`) Degrades Hybrid M5/M4 Multi-Threading:**
   - An initial iteration called `std::this_thread::yield()` (`swtch_pri` Mach trap) after `4..16` chunks of `128 * cpu_relax()` (`~0.2..0.8 us` at `4.5 GHz`) whenever `num_threads >= num_fast_cores`. That degraded M4 Max `pool_all 12T` (`1.10 us` -> `6.49 us`) and M5 Max `8T GF256_LCH` (`41.6` -> `35.1 GB/s`, because M5 Max's `6` Super cores finish slices `~20–30 us` ahead of its `12` Performance cores and fell into kernel traps mid-barrier). Switching to **elapsed-nanosecond** spin/yield deadlines gated strictly on `nt >= online_cpus_` (`150 us` user-space barrier/join spin + `300 us` worker hold with `0` `yield()` calls whenever `nt < online_cpus_`; `35 us` user-space spin before `yield()` at `nt == online_cpus_`; `3–6 us` when strictly oversubscribed `nt > online_cpus_`) recovered full `8T`/`12T` throughput AND cut M4 Max `pool_all 16T` to `2.32 us`.
4. **Clang Loop-Unroll Q-Register Spills in `gf8_matmul_4out_t<6..8>`:**
   - With `16` live Q-accumulators (`8` outputs x `32 B`), Clang's default 2x inner-`j` unroller hoisted two source columns' `ldp q, q` nibble tables simultaneously (`16 + 4 + 4 + 3 > 32` Q-registers), spilling `4–8` Q-registers to the stack and failing `verify_simd_spills.py`. Adding `#pragma clang loop unroll(disable)` on the inner `j` loop plus `__asm__ volatile("" : "+w"(a0), "+w"(a1))` eliminated `100%` of spills across all `Rows = 1..8` instantiations.
5. **Mach-O `x86_64` Inline `LC_DATA_IN_CODE` Jump Tables & `-mno-sahf`:**
   - Plain `/usr/bin/objdump -d` on Darwin `x86_64` Mach-O decodes inline `.data_region jt32` jump-table offsets inside `__TEXT,__text` as instructions (`0x9e` -> `sahf`) and loses instruction-boundary sync at the end of jump tables (`0x1f` -> `<unknown>`). Always disassemble Darwin `x86_64` Mach-O with `/usr/bin/objdump --macho -d` (which natively emits `@ KIND_JUMP_TABLE32` directives and re-syncs cleanly) and keep `-mno-sahf` in `x86_64` baseline flags.
6. **Hard Invariants Guarded by Static Assertions & CTest:**
   - `regime2b_tower_lch32.cpp:12049` enforces `static_assert(sizeof(SpinBarrier) <= 256u)`; keep `arrived_` on `128 B` line 0 and `generation_` + cold `waiters_` + read-only `expected_` on `128 B` line 1 (`sizeof == 256`).
   - `cheetah_tests.cpp:575` asserts `cheetah_plan_num_threads(opts.num_threads=0) == min(hw_cpus, 64)`; keep `topo.num_logical_cpus = hw_cpus` and `num_ccds = 1` on Darwin.

---

## 5. Prioritized Apple Silicon & Algorithmic Roadmap (`P1..P5`)

1. **`P1` — Apple M4/M5 `FEAT_SME2` Multi-Vector `LUTI4` & `ZA` Outer-Product Engine (`+2x..3x` on `S >= 64 KiB`):**
   - Both M4 Max and M5 Max support `FEAT_SME2` (`hw.optional.arm.FEAT_SME2 = 1`, `512`-bit streaming SVE vector length). In streaming mode (`__arm_streaming`), multi-vector `luti4` (4-bit table lookup producing `2` or `4` `512`-bit Z-vectors per instruction) + `eor` in `ZA` array tiles can compute `16..32` simultaneous parity outputs per pass for `DIRECT` ($`R \ge 8`$) and `Regime2B` sub-shard evaluations, bypassing 128-bit AdvSIMD `vqtbl1q_u8` register-file limits (`32` x `128`-bit Q-regs). Isolate in a new `kernels_arm64_sme2.cpp` leaf TU gated by `sysctlbyname("hw.optional.arm.FEAT_SME2")`.
2. **`P2` — Dynamic Work-Stealing Tile Queue for Hybrid Super / Performance / Efficiency Cores (`+15%..30%` All-Core MT):**
   - Codec stripe partitioners currently split shard bytes into `nt` equal static slices. On heterogeneous SoCs — M4 Max (`12P + 4E`, where `1024+256` peaks at `40.27 GB/s` on `12T` P-cores vs `33.28 GB/s` on `16T` `12P+4E`) and M5 Max (`6 Super + 12 Performance`) — static slices stall at LCH phase barriers waiting for slower cores. Partitioning stripes into `16–32 KiB` L1D-sized tiles claimed via an atomic work-stealing cursor (`std::atomic<uint32_t>::fetch_add`) or weighting initial slice sizes by `perflevel` capacity eliminates straggler stalls across all cores.
3. **`P3` — 4-Register `vqtbl4q_u8` (`TBL` 64-Byte Table) / Fused Radix-16 LCH Butterfly (`+15%..25%` at `K = 256..1024`):**
   - Fusing pairs of radix-4 LCH stages in `GF256_LCH` (`K >= 128`) and `TOWER_LCH_GF65536` (`K = 384..1024`) into a single radix-16 in-register pass (or using `vqtbl4q_u8` 64-byte multi-register lookups where beneficial) cuts intermediate L2/SLC workspace read/write traffic in half when working sets exceed `8–16 MiB`.
4. **`P4` — Isolated `FEAT_PMULL` (`vmull_p64`) Leaf TU for `Regime2B_PhiLCH32_GF2p32` & Quotient32 (`+20%..35%` GF($`2^{32}`$) Ops):**
   - `audit_isa.py` strictly forbids 64-bit `pmull.1q` (`FEAT_PMULL` / `+aes`) in baseline `ARMv8.0-A` TUs, so `Regime2B_PhiLCH32` and `shard_ec` GF($`2^{32}`$) kernels currently cascade 8-bit `vmull_p8` Karatsuba products. Adding an isolated `kernels_neon_pmull_sha3.cpp` leaf TU (`-mcpu=generic+nosve+aes+sha3` on Apple, `-march=armv8-a+simd+nosve+aes+sha3` on Linux, probed via `hw.optional.arm.FEAT_PMULL` / `HWCAP_PMULL`) enables 1-cycle `64x64 -> 128` carryless `vmull_p64` + `eor3.16b` Barrett/Montgomery reduction for `bary32_accum_many`, `bm_dot_gf32`, and `scale2_xor_cmp_gf32`.
5. **`P5` — Non-Temporal `stnp` Parity Streaming Above `l3_bytes_per_ccd` (`32 MiB`):**
   - When total stripe footprint $`(K + R) \cdot S`$ exceeds `topo.caches.l3_bytes_per_ccd` (`32 MiB` on M4 Max / M5 Max, e.g., `1024+256` at `64 KiB` = `80 MiB`), emitting final parity/reconstructed shards with ARMv8.0-A non-temporal `stnp q, q` + trailing `dmb ishst` avoids evicting hot LCH workspace buffers from SLC/L2.

---

## 6. Intel / `x86_64` Port Follow-Up Items (From Cross-Repo Audit)

1. **Default `-mtune=generic` Instead of Hardcoded AMD `-mtune=znver5` ([CMakeLists.txt](CMakeLists.txt), [bindings/rust/cheetah-sys/build.rs](bindings/rust/cheetah-sys/build.rs)):**
   - Both build scripts currently probe `foreach(_tune znver5 znver4 znver3 generic)`, applying Zen 5 instruction cost models to all Intel `x86_64` builds. Switch default to `-mtune=generic` with an opt-in `-DCHEETAH_X86_TUNE=` override.
2. **Fill the 3 Missing `AVX2_GFNI` Fastpath Slots for Intel 12th–15th Gen Client CPUs:**
   - Alder/Raptor/Arrow/Lunar Lake ship VEX 256-bit `AVX2 + GFNI` without AVX-512, but three fastpath slots implemented in `AVX512_GFNI` are still `nullptr` in `AVX2_GFNI`:
     - `src/internal/regime2b/regime2b32_kernels_gfni.cpp:3783`: `bary32_accum_many` (`nullptr`, vs implemented in `regime2b32_kernels_avx512_gfni.cpp:7548`).
     - `src/internal/shard_ec/shard_ec_kernels_gfni.cpp:2737,2739`: `scale2_xor_cmp_gf32` and `bm_dot_gf32` (`nullptr`, vs implemented in `shard_ec_kernels_avx512_gfni.cpp:3948,3950`).
3. **Unify `FMA` / `F16C` CPUID Gating Across Compilers ([src/cheetah_cpu.cpp](src/cheetah_cpu.cpp)):**
   - `CMakeLists.txt:500` omits `-mno-fma -mno-f16c` on AVX-512 TUs (required by Clang 20), while `cheetah_cpu.cpp:122-135` currently checks `FMA` and `F16C` CPUID bits only when `msvc_abi_gates` is true. Gate AVX-512 dispatch uniformly on `FMA && F16C` across all compilers (already satisfied by every real Intel/AMD AVX-512 CPU).
4. **Intel Hybrid P+E Core Topology Discovery ([src/internal/core/topology.cpp](src/internal/core/topology.cpp)):**
   - Extend `num_fast_cores` discovery beyond Apple `hw.perflevel*` to Linux Intel hybrid sysfs (`/sys/devices/cpu_core/cpus`, `/sys/devices/cpu_atom/cpus`, or `CPUID` leaf `0x1A`) and Windows `GetLogicalProcessorInformationEx` (`EfficiencyClass`) so `P2`'s dynamic work-stealing / P-core preference benefits Intel Alder/Raptor/Arrow Lake too.
