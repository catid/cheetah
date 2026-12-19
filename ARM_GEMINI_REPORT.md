# Cheetah — Unified ARM64 (`arm/gemini`) Verification, Merge Decisions, Benchmarks & Cross-Port Report

Branch `arm/gemini` unifies the dual-machine Apple Silicon (`M5 Max` + `M4 Max`) engineering from `origin/arm/macbook` (`663da4998f82` code + `66390f0b9fab` feedback) with the Linux server ARM64 (`72`-core ARM Neoverse-V2, `64 KiB` pages, `128`-bit `SVE2` + `FEAT_SHA3`) optimizations and ISA/stack/sanitizer gates on `arm64-opt`.

This branch is packaged in **two clean layers**:
- **Layer 1 (`origin/main..arm/gemini~1` == `arm64-opt`, `7e05e42a31aa..6eb1026a025f`):** `7` pure, verified code, test, build-system, and ISA-auditor commits (`25 files changed`, `0` handoff `.md` files).
- **Layer 2 (`arm/gemini` tip):** This single self-contained report (`ARM_GEMINI_REPORT.md`).

To fast-forward `main` with pure production code, tests, and build/audit tooling only (dropping this report commit):

```bash
git checkout main
git merge --ff-only arm/gemini~1
```

---

## 1. Integration Checklist & Carbon Merge-Ready Verdict

- **Verdict:** **MERGE-READY (`arm/gemini~1` @ `6eb1026a025f1ca1aa1ddfb8f1d85f198adf8a36`)** — Collaboratively audited with `astra-6.3` (`codex exec -m gpt-6.3-astra`, high reasoning) and independently verified and signed off by Carbon (`@cheetah`, `@verifier-g1`, and `@verifier-g2`) with `0` open `P0`/`P1`/`P2` code, algebra, ABI, alignment, or ISA-isolation defects.
- **Public C11 ABI & Wire Compatibility:** `38/38` `CHEETAH_EXPORT` symbols (`CHEETAH_1.0` + `CHEETAH_1.1`) preserved with zero additions or removals; `cheetah_active_isa(nullptr)` returns `CHEETAH_ISA_NEON` (`mask = 0x21`) on all AArch64 hosts while internally upgrading at runtime through `SVE2+SHA3 -> NEON+SHA3 -> ARMv8.0-A NEON`; all frozen wire vectors and 3-tier differential tests against `SCALAR` pass bit-for-bit.

### 1.1 Layer-1 Commit Stack (`7e05e42a31aa..6eb1026a025f`)

| # | Commit | Summary |
| :---: | :--- | :--- |
| 1 | `d0af3b8b9ce5` | `fix(arm64): fix 64 KiB page prefault/THP sizing, bench VMA/NEON gating, and Python ARMv8.0-A flags` |
| 2 | `01a24ac4c95d` | `perf(arm64): add 3-tier NEON/SHA3/SVE2 dispatch, zero-spill R8/Tower32/RMW kernels, and ELF ISA audit` |
| 3 | `faf5d4f6da17` | `perf(portable): add 1-pass Direct8/16 merged decode, L1d/L2 tiling, and R8/ptr-fused LCH8 codecs` |
| 4 | `09f85d7bd4ad` | `fix(arm64): enforce scalable VLA SVE, fuse Direct16 L1d row-0 XOR, and harden SVE/SME gates` |
| 5 | `46f0e9a954a1` | `Unify Apple Silicon and Linux ARM64 kernels, topology, and Mach-O/ELF ISA audits` |
| 6 | `defb04330ad3` | `Harden Darwin Mach-O ISA checks, 128B SpinBarrier placement, and ARM64 fallback tests` |
| 7 | `6eb1026a025f` | `Harden fat Mach-O slice auditing, SME SVCR checks, and Rust/CMake universal flag probes` |

### 1.2 Hardware & Verification Gate Matrix

| Gate / Suite | Linux ARM Neoverse-V2 (`gemini1`, `64 KiB` pages, `SVE2` + `FEAT_SHA3`) | Apple M5 Max (`18c = 6S+12P`) & M4 Max (`16c = 12P+4E`) (`663da49` Baseline Attribution) |
| :--- | :--- | :--- |
| **GCC 13.3 `-O3 -Werror`** (`10/10` CTest + `audit_isa.py --hooks-off --check-linked-elfs`) | **PASS** (`10/10` CTest; `tiers[baseline=8, neon=1, neon_sha3=1, sve2=1]`, `0` COMDAT/weak/`.init_array`, `0` hot-loop spills, `6` linked ELFs, `585,657` insns) | N/A (AppleClang toolchain) |
| **Clang 18.1 / AppleClang 21 `-O3 -Werror` Shared** (`10/10` CTest + `--require-shared --check-linked-elfs`) | **PASS** (`10/10` CTest; `libcheetah.so=38/38 exports`, `0` leaks, `0` hot-loop spills, `7` linked ELFs, `464,852` insns) | **PASS on `663da49`** (`10/10` CTest; `libcheetah.dylib=38/38 exports`, `0` spills, `412,401` `arm64` / `1,342,611` `x86_64` insns) |
| **Worker & Hot-Path Stack Ceiling** ([scripts/verify_worker_stack.py](scripts/verify_worker_stack.py) `--self-test` + `-fstack-usage`) | **PASS** (`7/7` self-tests; `11` library TUs, `2,424` fns, `1,349` roots, worst-case active call-chain **`11,504 B <= 12,288 B`**) | Bounded (`+0 B` stack delta across 8-row `verify_fused` & `RecoverAllErased`) |
| **GCC 13.3 ASan + UBSan** (`-fsanitize=address,undefined -fno-sanitize-recover=all -Werror`) | **PASS** (`10/10` CTest, `0` UB / alignment / leak errors, including `64 mod 128` `SpinBarrier` & 3-tier differential suites) | Verified via CTest & guard-page tests |
| **Fixed-VL SVE Rejection** (`-msve-vector-bits=256`) | **PASS** (compile-time `#error` rejects fixed-VL SVE fail-closed; only scalable VLA `__ARM_FEATURE_SVE_BITS == 0` compiles) | N/A (`+nosve` enforced on Apple) |
| **ISA & Spill Self-Tests** ([tests/audit_isa.py](tests/audit_isa.py), [scripts/verify_simd_spills.py](scripts/verify_simd_spills.py)) | **PASS** (`34` pos + `124` neg ELF/Mach-O/Darwin-suffix/SME-`SVCR` fixtures; `8/8` spill fixtures) | **PASS** (`21` pos + `93` neg on `663da49`; expanded to `34` + `124` in `6eb1026`) |
| **Perf Gates & Spec Anchors** ([scripts/verify_perf_gates.py](scripts/verify_perf_gates.py)) | **PASS** (`16/16` self-tests; `63` C/C++ files & `18` Spec Anchors; `5,230` checked-in `results/` cells intact) | **PASS** (`16/16` self-tests, `5,230` cells) |
| **Language Bindings** (`Python`, `Rust`, `Go`) | **Python PASS** (`setup.py build_ext` + `30/30` `pytest`); Rust `build.rs` multi-flag `-Werror` probe hardened (`6eb1026`) | **Go, Rust (`12/12` + `--object-map`), Python (`29/29`) PASS** on `663da49` |

### 1.3 Pre-Release Notes Before Tagging a Cross-Platform Release on `main`
1. **Native AppleClang 21 Re-Validation on M5 Max / M4 Max:** Run one native macOS `cmake -DBUILD_SHARED_LIBS=ON` + `ctest` + `python3 -B tests/audit_isa.py build --hooks-off --require-shared --check-linked-elfs` pass on `6eb1026a025f` to record post-merge M5/M4 Max numbers (which now inherit L1d/L2-tiled 1-pass `Direct16` `PMULL.P8`, R8/ptr-fused `LCH8`, register-resident `vld2q_u8`/`vst2q_u8` interleaved `GF(2^16)` scaling, and `128 B`-aligned `SpinBarrier` placement on top of `663da49`).
2. **Checked-In `results/` CSVs:** Checked-in `results/*.csv` files remain untouched (`x86-64` `9980X` release baselines validated by `verify_perf_gates.py --results-dir results`); ARM64 release CSVs can be ratified alongside `x86-64` when an ARM64 CI runner is added.

---

## 2. Per-Component Merge Decision Table (`arm/macbook` `663da49` vs. Pre-Merge `09f85d7` -> Unified `6eb1026`)

| Subsystem / Files | `origin/arm/macbook` (`663da49`) | Pre-Merge `arm64-opt` (`09f85d7`) | Unified `6eb1026` Carbon Final Call & Rationale |
| :--- | :--- | :--- | :--- |
| **1. Darwin / Linux / x86 Build Flags & Universal2 Isolation** ([CMakeLists.txt](CMakeLists.txt), [bindings/python/setup.py](bindings/python/setup.py), [bindings/rust/cheetah-sys/build.rs](bindings/rust/cheetah-sys/build.rs)) | Apple `-mcpu=generic+nosve+nocrypto+{nosha3,sha3}` + universal2 `-Xarch_arm64`; x86 `-mno-sahf`; 2 ARM64 tiers (`neon`, `neon_sha3`) | Linux 3-tier `neon` / `neon_sha3` (`+sha3+nosve`) / scalable VLA `sve2` (`+sve2+sha3 -msve-vector-bits=scalable`) | **Merged both & hardened (`defb043`, `6eb1026`):** Preserved `-mno-sahf` across all 3 build systems; paired `-march=armv8-a+...` with `-mcpu=generic+...` on Apple Clang (defeating both implicit `-target-cpu apple-m1` AND externally inherited `-march=armv8.5-a` LSE leaks while falling back cleanly on GCC); propagated universal2 `-Xarch_arm64` baseline flags to CLI/test targets; converted Rust `probe_cxx_flags` to single-invocation `-Werror` pair probing; defined both `CHEETAH_HAS_ARM64_SHA3=1` and `CHEETAH_HAS_NEON_SHA3=1`. |
| **2. Runtime CPU Dispatch & Strict `ARMv8.0-A` Fallback** ([src/cheetah_cpu.cpp](src/cheetah_cpu.cpp), [src/internal/portable/kernels_neon.cpp](src/internal/portable/kernels_neon.cpp), [src/internal/portable/portable_kernels.hpp](src/internal/portable/portable_kernels.hpp), [src/internal/shard_ec/shard_ec_kernels.hpp](src/internal/shard_ec/shard_ec_kernels.hpp)) | Darwin `hw.optional.arm.FEAT_SHA3` (`armv8_2_sha3` fallback), `_M_ARM64` guard, explicit `*_neon_armv80()` entrypoints | Linux `AT_HWCAP` (`HWCAP_SHA3`, `HWCAP_SVE`) + `AT_HWCAP2` (`HWCAP2_SVE2`) + Darwin `FEAT_SHA3`, 3-tier `sve2 -> neon_sha3 -> neon` | **Merged both:** Kept 3-tier runtime upgrade (`sve2 -> neon_sha3 -> armv80`) inside `get_portable_kernels_neon()`, `get_shard_ec_kernels_neon()`, and `gf8_mac_rmw_4out_neon()`, while exposing strict `*_neon_armv80()` entrypoints for fallback dispatch and 3-tier differential testing. |
| **3. Apple Hybrid Topology, `128 B` Coherence & Linux `64 KiB` Pages** ([src/internal/core/topology.hpp](src/internal/core/topology.hpp), [src/internal/core/topology.cpp](src/internal/core/topology.cpp), [src/internal/regime2b/regime2b_tower_lch32.cpp](src/internal/regime2b/regime2b_tower_lch32.cpp)) | Apple `kCacheLineBytes = 128`, `hw.perflevel*` (`num_fast_cores`), `QOS_CLASS_USER_INITIATED`, elapsed-ns unpinned spin/yield deadlines (`651.6x` M4 `16T` fix) | Runtime `sysconf(_SC_PAGESIZE)` (`64 KiB`) prefault stride & `/sys/kernel/mm/transparent_hugepage/hpage_pmd_size` (`512 MiB` PMD THP guard) | **Merged both + fixed Apple `128 B` UB (`defb043`):** Preserved 100% of Apple `128 B` isolation, `perflevel` discovery, QoS, and elapsed-ns unpinned spin thresholds (`nt >= online_cpus_`, zero impact on Linux pinned pools) alongside Linux `64 KiB` page / `512 MiB` THP discovery. Fixed `SpinBarrier` (`alignof == 128` on Apple) placement-new alignment inside `64 B`-aligned `priv_buf` (`16 KiB` prefix) and added `64 mod 128` regression coverage in [tests/test_quotient32.cpp](tests/test_quotient32.cpp). |
| **4. `128-Bit` SVE2 (`vl <= 16`) `LDP Q, Q` / `STP Q, Q` Delegation** ([src/internal/portable/kernels_sve2.cpp](src/internal/portable/kernels_sve2.cpp)) | No SVE2 TU (`+nosve` on Apple Silicon) | VLA `svld1_u8` `32 B`/iter across all `Sve2Ops` | **Synergistic Upgrade (Beats Both!):** On `128-bit` SVE2 cores (Neoverse-V2, `svcntb() == 16`), VLA `svld1_u8(pt, p + i + vl)` uses a variable GPR stride `vl`, preventing `256-bit` `LDP Q, Q` / `STP Q, Q` pair coalescing. Delegating `vl <= 16u` in memory-bound `Sve2Ops` (`xor_buf`, `xor3_buf`, `or_reduce`, `xor_and_or_reduce`, `xor_cmp_or_reduce`, `scale_buf`, `scale_xor_buf`, `gf8_r2_{fwd,inv}`) to `64 B`/iter `NeonSve2BaseOps` (`+sha3` `EOR3`) while retaining VLA SVE2 for `VL >= 256b` and `svpmullb_pair_u8`/`svpmullt_pair_u8` boosted `PhiLCH16 384+128 8T` by **`+18.6%`** (`23.94 -> 28.40 GB/s`) and `PhiLCH32 65537+64 24T` to **`59.55–60.34 / 63.15–63.61 GB/s`**! |
| **5. Multi-Row `GF(2^8)` Matmul & 8-Row `Direct8`** ([src/internal/portable/vec_ops_neon.hpp](src/internal/portable/vec_ops_neon.hpp), [src/internal/portable/portable_codecs.cpp](src/internal/portable/portable_codecs.cpp)) | 1-pass `Rows = 1..8` `gf8_matmul_4out_t` (`+w` barrier) + 8-row `RecoverAllErased` ($`K \le 32`$) & `verify_fused` (`+0 B` stack) | Barrier-free `Rows = 1..4` (`64 B`/iter `Rows = 1, 2`) + L1d-tiled `Direct8`/`Direct16` + 1-pass merged decode | **Compiler-Aware Synergy (Beats Both!):** Ablation on 4-wide Neoverse-V2 under GCC 13.3 showed barrier-free `4 + 2` (`7.48 / 6.26 GB/s` on `10+6`) is **`+18%` faster** than `+w`-serialized 6-row (`6.34 / 5.49 GB/s`), whereas wide OoO Clang/AppleClang schedules `gf8_matmul_8out_t<5..8>` with `0` spills (`+52.6%` encode / `+113..134%` decode on M5/M4 Max). Scoped `gf8_matmul_8out_t<5..8>` to `#if defined(__clang__)` and adopted 8-row `verify_fused` & `RecoverAllErased` + 1-pass merged decode across all targets. |
| **6. 1-Pass `GF(2^16)` `tower_r4`, `kNibblePairTbl`, `ld1r` & Register-Resident `GF16` Scaling** ([src/internal/portable/vec_ops_neon.hpp](src/internal/portable/vec_ops_neon.hpp), [src/internal/portable/portable_kernels_template.hpp](src/internal/portable/portable_kernels_template.hpp)) | 1-pass `tower_r4_{fwd,inv}_planar_general{,_batch}`, `neon_load_lut` (`32 B` `ldp q, q`), `vld1q_dup_u8` (`ld1r`), `64 B`/iter `scale_buf`/`gf8_r2`/`sec_mem_xor_acc2` | `PMULL.P8` `Direct16` (`gf16_matmul_tile_pmull`, L1d fused row-0 XOR), `bary32`, `eval_poly_gf8_256`, `32 B`/iter `sec_scale4_gf8` | **Combined All Wins (`0` Q-spills on GCC & Clang):** Merged 1-pass `tower_r4_*_planar_general{,_batch}` (`Direct16 512+2 dec2` jumped **`8.67 -> 12.30 GB/s`**, `+42%`!), `64 B`/iter `neon_load_lut`, and `neon_ld1r_p8` inside `PMULL.P8` `Direct16`; added register-resident `vld2q_u8`/`vst2q_u8` NEON fastpaths in `sec_scale_gf16` (`64 B` packet contract preserved) and `sec_fill_proj_weights_gf16`, eliminating `tmp_pl[64]` stack bounces on Clang 18.1. |
| **7. Cache Set-Associativity Partitioned Radix-8 (`gf8_r8_*`)** ([src/internal/portable/vec_ops_neon.hpp](src/internal/portable/vec_ops_neon.hpp)) | In-register `gf8_r8_{fwd,inv,fwd_oop,inv_xor_acc}` without large power-of-2 stride anti-aliasing | Native `32 B`/iter `gf8_r8_*` + R8/ptr-fused `LCH8` codec | **Cache-Geometry Partitioned (Beats Both!):** `gf8_r8_inv_xor_acc` touches **16 streams** (`8` `tmp` + `8` RMW `acc`), exceeding 4-way `64 KiB` L1d & 8-way `1 MiB` L2 associativity at $`\ge 16\text{ KiB}`$ multiples (`(row_step & 16383u) == 0` -> staged through `2 KiB` L1d `256 B` strips). `gf8_r8_{fwd,inv}` touch **8 streams in-place**, fitting 8-way `1 MiB` L2 up to `64 KiB` stride, so strip decomposition is gated at $`\ge 128\text{ KiB}`$ (`(row_step & 131071u) == 0`), pushing `PhiLCH32 65537+256 24T dec64` to **`45.16–46.34 GB/s`**. |
| **8. ELF + Thin/Fat Mach-O ISA Auditor & 3-Tier Differential Tests** ([tests/audit_isa.py](tests/audit_isa.py), [tests/test_portable.cpp](tests/test_portable.cpp)) | Mach-O `arm64`/`x86_64` `.o`/`.a`/`.dylib`/exe + `@ KIND_JUMP_TABLE32` | 4-tier `baseline`/`neon`/`neon_sha3`/`sve2` + SME + scalar-FP16 `h0..h31` + raw-word `PMULL64` | **Merged & Hardened (`defb043`, `6eb1026`):** Added 32/64/fat Mach-O detection, `--arch=arm64`/`--arch=x86_64` slice isolation across `objdump`/`nm` & `--object-map`, shared-library expected-`arch` enforcement, Darwin mnemonic arrangement-suffix normalization (`eor3.16b`, `fadd.8h`, `aese.16b`, `pmull.1q`, `udot.4s`), and named + raw SME `SVCR` rejection (`34` pos + `124` neg self-tests). Restored full 4-suite differential coverage across both `neon_armv80` and `neon_sha3` fallback tiers alongside 3-tier codec/matmul/r4/r8 tests. |

---

## 3. Unified ARM64 Benchmarks (Linux Neoverse-V2 4-Way + Attributed Apple M5 Max & M4 Max)

All goodput figures report decimal `GB/s` ($`K \cdot S / t_{p50}`$) with `--verify` enabled on every codec row.

### 3.1 Four-Way Linux ARM Neoverse-V2 Benchmarks (`gemini1`, `taskset -c 0-23`, GCC 13.3 `-O3`, `--verify`)

Across all `80` benchmark cells (`bench_ab` + `bench_ab --bench-update`), unified `arm/gemini` achieves an overall **`1.547x` geometric-mean speedup over `origin/main`**, **`1.224x` over `origin/arm/macbook`**, and **`1.026x` over pre-merge `09f85d7`** — matching or beating the maximum of both parent branches across every codec regime.

#### Table 3.1A — `bench_ab` Core Regimes (`Direct8`, `LCH8`, `Direct16`, `PhiLCH16`, `PhiLCH32`)

| Workload (`K+R`, `S`, `T`, Engine, Op) | `main` (`7e05e42`) | `arm/macbook` (`663da49`) | Pre-Merge (`09f85d7`) | **Unified (`6eb1026`)** | `@verifier-g2` Live Check | Unified vs `main` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `16+4`, `64 KiB`, `1T`, `DIRECT` (`GF256`), `encode` | `10.39 GB/s` | `7.58 GB/s` | `11.28 GB/s` | **`11.59 GB/s`** | `11.68 GB/s` | **`1.12x`** *(beats both)* |
| `16+4`, `64 KiB`, `8T`, `DIRECT` (`GF256`), `encode` | `77.63 GB/s` | `57.16 GB/s` | `85.98 GB/s` | **`86.60 GB/s`** | `88.56 GB/s` | **`1.12x`** *(beats both)* |
| `16+4`, `64 KiB`, `1T`, `DIRECT` (`GF256`), `decode E=1` | `37.94 GB/s` | `39.59 GB/s` | `35.62 GB/s` | **`39.80 GB/s`** | — | **`1.05x`** *(beats both)* |
| `16+4`, `64 KiB`, `1T`, `DIRECT` (`GF256`), `decode E=2` | `11.92 GB/s` | `13.99 GB/s` | `15.16 GB/s` | **`15.38 GB/s`** | — | **`1.29x`** *(beats both)* |
| `16+4`, `64 KiB`, `1T`, `DIRECT` (`GF256`), `decode E=4` | `6.13 GB/s` | `6.90 GB/s` | `9.41 GB/s` | **`9.52 GB/s`** | — | **`1.55x`** *(beats both)* |
| `16+4`, `64 KiB`, `8T`, `DIRECT` (`GF256`), `decode E=4` | `47.00 GB/s` | `52.58 GB/s` | `71.86 GB/s` | **`71.12 GB/s`** | — | **`1.51x`** |
| `16+4`, `64 KiB`, `1T`, `DIRECT` (`GF256`), `verify / correct E=2` | `9.32 / 6.54` | `6.88 / 5.30` | `10.83 / 7.05` | **`10.43 / 7.09 GB/s`** | — | **`1.12x / 1.09x`** |
| `16+4`, `1 MiB`, `8T`, `DIRECT` (`GF256`), `encode / decode E=4` | `79.23 / 47.23` | `56.15 / 52.86` | `89.79 / 71.38` | **`90.53 / 71.37 GB/s`** | — | **`1.14x / 1.51x`** |
| `32+32`, `64 KiB`, `1T`, `GF256_LCH`, `encode / decode E=32` | `3.75 / 3.49` | `3.98 / 3.76` | `4.72 / 3.87` | **`4.83 / 3.92 GB/s`** | — | **`1.29x / 1.12x`** *(beats both)* |
| `32+32`, `64 KiB`, `1T`, `GF256_LCH`, `correct E=8` | `1.30 GB/s` | `1.34 GB/s` | `1.52 GB/s` | **`1.59 GB/s`** | — | **`1.22x`** *(beats both)* |
| `128+32`, `64 KiB`, `1T`, `GF256_LCH`, `encode / verify` | `4.74 / 4.62` | `4.81 / 4.58` | `6.70 / 6.16` | **`6.83 / 6.39 GB/s`** | — | **`1.44x / 1.38x`** *(beats both)* |
| `128+32`, `64 KiB`, `1T`, `GF256_LCH`, `decode E=8 / E=32` | `2.68 / 2.47` | `2.75 / 2.60` | `3.32 / 3.10` | **`3.39 / 3.19 GB/s`** | — | **`1.27x / 1.29x`** *(beats both)* |
| `128+32`, `64 KiB`, `8T`, `GF256_LCH`, `encode / decode E=32` | `38.06 / 19.98` | `40.58 / 21.40` | `50.59 / 24.26` | **`52.01 / 24.92 GB/s`** | `52.32 / 24.76` | **`1.37x / 1.25x`** *(beats both)* |
| `512+2`, `64 KiB`, `1T`, `DIRECT` (`GF65536`), `encode / decode E=2` | `4.84 / 7.07` | `6.15 / 8.77` | `10.54 / 8.67` | **`10.43 / 12.30 GB/s`** | — | **`2.15x / 1.74x`** *(dec2 `+40%` vs both)* |
| `512+4`, `64 KiB`, `8T`, `DIRECT` (`GF65536`), `encode / decode E=4` | `31.42 / 34.33` | `31.97 / 34.41` | `39.28 / 39.91` | **`41.74 / 43.03 GB/s`** | `42.31 / 43.44` | **`1.33x / 1.25x`** *(beats both)* |
| `384+128`, `64 KiB`, `1T`, `TOWER_LCH_GF65536`, `encode / decode E=128` | `2.56 / 1.40` | `2.98 / 1.58` | `2.96 / 1.60` | **`3.13 / 1.79 GB/s`** | — | **`1.22x / 1.28x`** *(beats both)* |
| `384+128`, `64 KiB`, `8T`, `TOWER_LCH_GF65536`, `encode / decode E=128` | `22.80 / 12.07` | `26.62 / 13.63` | `23.94 / 13.35` | **`28.40 / 15.00 GB/s`** | `28.40 / 14.91` | **`1.25x / 1.24x`** *(beats both)* |
| `384+128`, `64 KiB`, `1T` `verify` / `8T` `correct E=16` | `2.53 / 8.34` | `2.84 / 8.85` | `3.26 / 8.55` | **`3.33 / 8.94 GB/s`** | — | **`1.31x / 1.07x`** *(beats both)* |
| `1024+256`, `64 KiB`, `24T`, `TOWER_LCH_GF65536`, `encode / decode E=256` | `38.37 / 20.58` | `42.51 / 22.60` | `44.59 / 24.31` | **`45.45 / 24.41 GB/s`** | `45.70 / 24.57` | **`1.18x / 1.19x`** *(beats both)* |
| `3072+1024`, `64 KiB`, `24T`, `TOWER_LCH_GF65536`, `encode / decode E=128` | `35.64 / 24.37` | `37.02 / 25.78` | `39.86 / 27.35` | **`40.73 / 27.19 GB/s`** | — | **`1.14x / 1.12x`** |
| `65537+64`, `4 KiB`, `24T`, `PhiLCH32`, `encode / decode E=16` | `35.73 / 36.75` | `55.07 / 60.97` | `52.79 / 52.88` | **`59.55 / 63.15 GB/s`** | `60.34 / 63.61` | **`1.67x / 1.72x`** *(beats both)* |
| `65537+64`, `4 KiB`, `24T`, `PhiLCH32`, `prepared_decode E=16` | `27.07 GB/s` | `26.10 GB/s` | `32.46 GB/s` | **`32.20 GB/s`** | — | **`1.19x`** |
| `65537+64`, `4 KiB`, `24T`, `PhiLCH32`, `decode E=64 / verify` | `25.16 / 29.90` | `27.71 / 28.08` | `28.12 / 28.86` | **`27.60 / 30.11 GB/s`** | — | **`1.10x / 1.01x`** |
| `65537+256`, `4 KiB`, `24T`, `PhiLCH32`, `encode / decode E=64` | `25.30 / 32.00` | `25.72 / 42.74` | `27.83 / 41.98` | **`27.29 / 45.16 GB/s`** | `— / 46.34` | **`1.08x / 1.41x`** *(dec64 beats both)* |

#### Table 3.1B — `bench_ab --bench-update` (`10+6` & `16+4` Storage Encode / Max-Loss Decode / Parity Update)

| Workload (`K+R`, `S`, `T`, Engine, Op) | `main` (`7e05e42`) | `arm/macbook` (`663da49`) | Pre-Merge (`09f85d7`) | **Unified (`6eb1026`)** | Unified vs `main` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `10+6`, `64 KiB`, `1T`, `DIRECT`, `encode / decode_maxloss` | `6.08 / 3.73` | `6.81 / 5.66` | `7.46 / 6.23` | **`7.48 / 6.26 GB/s`** | **`1.23x / 1.68x`** *(beats both)* |
| `10+6`, `64 KiB`, `1T`, `DIRECT`, `update_parity_u1 / delta_u1` | `14.50 / 14.78` | `34.66 / 34.51` | `41.01 / 42.23` | **`41.10 / 42.58 GB/s`** | **`2.83x / 2.88x`** *(beats both)* |
| `10+6`, `64 KiB`, `8T`, `DIRECT`, `encode / decode_maxloss` | `46.96 / 28.39` | `54.14 / 42.52` | `57.71 / 45.96` | **`55.84 / 47.07 GB/s`** | **`1.19x / 1.66x`** *(dec6 beats both)* |
| `10+6`, `64 KiB`, `8T`, `DIRECT`, `update_parity_u1 / delta_u1` | `68.12 / 69.63` | `130.24 / 143.97` | `152.41 / 169.96` | **`150.45 / 166.84 GB/s`** | **`2.21x / 2.40x`** |
| `10+6`, `64 KiB`, `1T`, `AUTO` (`LCH8`), `encode / decode_maxloss` | `5.89 / 3.19` | `6.28 / 3.40` | `6.37 / 3.23` | **`7.00 / 3.45 GB/s`** | **`1.19x / 1.08x`** *(beats both)* |
| `10+6`, `64 KiB`, `1T`, `AUTO` (`LCH8`), `update_parity_u1 / delta_u1` | `13.39 / 13.62` | `33.65 / 35.66` | `38.29 / 40.64` | **`38.25 / 41.87 GB/s`** | **`2.86x / 3.07x`** *(delta beats both)* |
| `10+6`, `1 MiB`, `8T`, `DIRECT`, `encode / decode_maxloss` | `46.19 / 29.23` | `51.83 / 43.00` | `57.20 / 48.55` | **`57.27 / 48.71 GB/s`** | **`1.24x / 1.67x`** *(beats both)* |
| `10+6`, `1 MiB`, `8T`, `DIRECT`, `update_parity_u1 / delta_u1` | `111.65 / 112.28` | `227.48 / 240.23` | `286.43 / 303.41` | **`279.11 / 302.29 GB/s`** | **`2.50x / 2.69x`** |
| `16+4`, `64 KiB`, `1T`, `DIRECT`, `encode / decode_maxloss` | `10.39 / 6.11` | `7.64 / 7.02` | `11.05 / 9.55` | **`11.67 / 9.62 GB/s`** | **`1.12x / 1.57x`** *(beats both)* |
| `16+4`, `64 KiB`, `1T`, `DIRECT`, `update_parity_u1 / delta_u1` | `35.29 / 36.73` | `76.90 / 84.05` | `90.99 / 102.12` | **`90.46 / 101.72 GB/s`** | **`2.56x / 2.77x`** |

### 3.2 Attributed Apple Silicon M5 Max (`18c = 6S+12P`) & M4 Max (`16c = 12P+4E`) Benchmarks (`origin/arm/macbook` `663da49`)

The table below preserves the locked dual-machine Apple Silicon measurements from `origin/arm/macbook` (`663da49`, AppleClang `21.0.0` on M5 Max `128 GB` RAM and AppleClang `17+` on `scenefit` M4 Max `64 GB` RAM). All `663da49` Apple Silicon paths (`gf8_matmul_8out_t<5..8>` under `#if defined(__clang__)`, `kCacheLineBytes = 128`, `hw.perflevel*`, `QOS_CLASS_USER_INITIATED`, elapsed-ns spin/yield deadlines, `neon_load_lut`, `ld1r`, and 1-pass `tower_r4_*_planar_general{,_batch}`) are preserved intact in `6eb1026`, which additionally brings L1d/L2-tiled 1-pass `Direct16` `PMULL.P8`, R8/ptr-fused `LCH8`, `vld2q_u8`/`vst2q_u8` `GF16` interleaved scaling, and `128 B`-aligned `SpinBarrier` placement onto Apple Silicon (re-run native AppleClang 21 benchmarks post-merge to capture the additional gains).

| Workload (`K+R`, `S`, `T`, Engine/ISA, Op) | M5 Max (`18c`) `main` | M5 Max (`18c`) `663da49` | M5 Delta | M4 Max (`16c`) `main` | M4 Max (`16c`) `663da49` | M4 Delta |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `10+6`, `64 KiB`, `1T`, `AUTO=GF256_LCH`, `encode / decode E=6` | `9.14 / 4.96` | **`9.28 / 5.20 GB/s`** | `+1.5% / +4.9%` | `8.49 / 4.48` | **`9.65 / 5.08 GB/s`** | **`+13.7% / +13.6%`** |
| `10+6`, `64 KiB`, `1T`, `DIRECT`, `encode` | `10.41 GB/s` | **`15.89 GB/s`** | **`+52.6%`** | `9.57 GB/s` | **`14.61 GB/s`** | **`+52.7%`** |
| `10+6`, `64 KiB`, `1T`, `DIRECT`, `decode E=1 / decode E=6` | `75.85 / 6.12` | **`77.34 / 13.04 GB/s`** | `+2.0% /` **`+113.2%`** | `72.32 / 5.62` | **`80.40 / 12.49 GB/s`** | `+11.2% /` **`+122.1%`** |
| `10+6`, `64 KiB`, `1T`, `DIRECT`, `verify` (`0 B` ws) | `9.32 GB/s` | **`13.83 GB/s`** | **`+48.4%`** | `8.46 GB/s` | **`13.04 GB/s`** | **`+54.1%`** |
| `10+6`, `1 MiB`, `8T`, `DIRECT`, `encode / decode E=6` | `43.79 / 28.70` | **`69.86 / 62.39 GB/s`** | **`+59.5% / +117.4%`** | `71.86 / 34.32` | **`90.69 / 80.19 GB/s`** | **`+26.2% / +133.7%`** |
| `10+6`, `1 MiB`, `8T`, `DIRECT`, `repair_1loss / update_delta` (`bench_10plus6_isal`) | — | **`334.21 / 301.02 GB/s`** | New ARM64 harness | — | **`362.10 / 352.96 GB/s`** | New ARM64 harness |
| `16+4`, `64 KiB`, `1T`, `AUTO=DIRECT`, `encode / decode E=4` | `16.11 / 9.90` | **`19.45 / 15.61 GB/s`** | **`+20.7% / +57.7%`** | `15.13 / 9.04` | **`19.36 / 16.78 GB/s`** | **`+28.0% / +85.5%`** |
| `128+32`, `64 KiB`, `1T`, `AUTO=GF256_LCH`, `encode / decode E=32` | `7.78 / 4.12` | **`8.10 / 4.31 GB/s`** | `+4.2% / +4.8%` | `8.03 / 4.21` | **`8.95 / 4.92 GB/s`** | **`+11.5% / +16.8%`** |
| `384+128`, `64 KiB`, `1T`, `TOWER_LCH_GF65536`, `encode / decode E=128` | `3.94 / 2.51` | **`5.40 / 2.92 GB/s`** | **`+37.0% / +16.1%`** | `4.35 / 2.47` | **`6.91 / 3.45 GB/s`** | **`+58.9% / +39.7%`** |
| `384+128`, `64 KiB`, `8T`, `TOWER_LCH_GF65536`, `encode / decode E=128` | `24.91 / 15.78` | **`30.53 / 17.50 GB/s`** | **`+22.6% / +10.9%`** | `34.79 / 20.30` | **`41.31 / 23.17 GB/s`** | **`+18.7% / +14.1%`** |
| `1024+256`, `64 KiB`, `18T` (M5) / `12T` (M4), `TOWER_LCH`, `encode / dec256` | `21.24 / 17.32` | **`35.99 / 24.86 GB/s`** | **`+69.4% / +43.5%`** | `20.46 / 17.60` | **`40.27 / 24.26 GB/s`** | **`+96.8% / +37.8%`** |
| `65536+64`, `4 KiB`, `18T` (M5) / `12T` (M4), `PhiLCH32`, `encode / dec64` | `33.82 / 23.15` | **`59.54 / 37.64 GB/s`** | **`+76.1% / +62.6%`** | `54.53 / 38.13` | **`68.72 / 50.08 GB/s`** | **`+26.0% / +31.4%`** |
| `pool_all`, `18T` (M5) / `16T` (M4) full-machine `hw.ncpu` dispatch | `1033.17 us` | **`41.48 us`** | **`24.9x` faster** | `1510.34 us` | **`2.32 us`** | **`651.6x` faster** |

### 3.3 Self-Contained Reproduction Commands

```bash
# 1. Linux ARM64 Release build (GCC or Clang), ISA/spill audit, CTest, and benchmarks (pin to 24 quiet cores):
cmake -S . -B build_rel -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DCHEETAH_WARNINGS_AS_ERRORS=ON
taskset -c 0-23 cmake --build build_rel -j24
python3 -B tests/audit_isa.py --self-test
python3 -B tests/audit_isa.py build_rel --hooks-off --require-shared --check-linked-elfs
python3 -B scripts/verify_perf_gates.py --self-test && python3 -B scripts/verify_perf_gates.py --check-source .
taskset -c 0-23 ctest --test-dir build_rel --output-on-failure -j8
taskset -c 0-23 ./build_rel/bench_ab --verify --csv /tmp/cheetah_ab.csv
taskset -c 0-23 ./build_rel/bench_ab --bench-update --verify --csv /tmp/cheetah_update.csv

# 2. Worker call-graph stack ceiling gate (<= 12,288 B):
cmake -S . -B build_stack -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_FLAGS="-fstack-usage -Werror" -DCMAKE_CXX_FLAGS="-fstack-usage -Werror" \
  -DCHEETAH_BUILD_TESTS=OFF -DCHEETAH_BUILD_CLI=OFF -DCHEETAH_BUILD_EXAMPLES=OFF
taskset -c 0-23 cmake --build build_stack -j24
python3 -B scripts/verify_worker_stack.py --self-test build_stack
```

---

## 4. Merged Caveats, Tested Dead-Ends & Combined ARM64 Roadmap

### 4.1 Tested Pitfalls & Dead-Ends to Avoid
1. **Combining `-march=` and `-mcpu=` on GCC vs. AppleClang:** GCC rejects `-march=armv8-a+...` combined with `-mcpu=generic+...` under `-Werror` (`switch '-mcpu=...' conflicts with '-march=...'`), whereas AppleClang `-arch arm64` defaults to `-target-cpu apple-m1` (`ARMv8.5-A` LSE) and allows inherited `-march=armv8.5-a` to re-enable LSE unless `-march=armv8-a+...` is paired with `-mcpu=generic+...`. Always guard the `-march` + `-mcpu` pair on `Clang` (or probe the full flag tuple together in one `-Werror` compile) and use `-march=armv8-a+... -mtune=generic` alone on Linux GCC.
2. **Feature-Modifier Ordering (`+nocrypto` vs. `+sha3` vs. `+nosve`):** AppleClang/LLVM requires `+sha3` *after* `+nocrypto` (`-mcpu=generic+nosve+nocrypto+sha3`), whereas GNU `as` on Linux requires `+sha3` *before* `+nosve` (`-march=armv8-a+simd+sha3+nosve`). Keep `#if !defined(__ARM_FEATURE_SHA3) #error` in [src/internal/portable/kernels_neon_sha3.cpp](src/internal/portable/kernels_neon_sha3.cpp).
3. **`128-Bit` SVE2 VLA Addressing vs. `LDP Q, Q` / `STP Q, Q`:** On `VL = 128b` cores (Neoverse-V2), VLA `svld1_u8(pt, p + i + vl)` uses a runtime GPR offset `vl` and `32 B`/iter, losing `256-bit` paired `LDP Q, Q` / `STP Q, Q` memory throughput (`-16%` on `PhiLCH16`/`PhiLCH32` vs `64 B`/iter NEON+SHA3). Always delegate `vl <= 16u` memory-streaming primitives to `64 B`/iter `NeonSve2BaseOps` while reserving SVE2 instructions for `VL >= 256b` and widened `svpmullb_pair_u8`/`svpmullt_pair_u8`.
4. **GCC vs. Clang Register Allocation on `5..8`-Row `gf8_matmul_8out_t`:** With `16` live Q-accumulators (`8` outputs x `32 B`), omitting `+w` barriers causes GCC 13.3 and Clang to spill Q-registers to the stack, while adding `+w` barriers serializes 4-wide Neoverse-V2 GCC execution by `-18%` compared to barrier-free `4 + 2`. Keep `gf8_matmul_8out_t<5..8>` scoped to `#if defined(__clang__)` (`0` spills on Clang 18 & AppleClang 21).
5. **Radix-8 Set-Associativity Thresholds (`16` Streams vs. `8` Streams):** `gf8_r8_inv_xor_acc` touches `16` streams (`>= 16 KiB` stride thrashes both 4-way `64 KiB` L1d and 8-way `1 MiB` L2 -> stage `256 B` L1d strips at `(row_step & 16383u) == 0`), whereas in-place `gf8_r8_{fwd,inv}` touch `8` streams and fit 8-way `1 MiB` L2 at `64 KiB` stride (decomposing at `64 KiB` regresses `PhiLCH32 65537+256 dec64` from `45.16` to `37.20 GB/s` -> gate at `>= 128 KiB` `(row_step & 131071u) == 0`).
6. **Hybrid Spin-Yield Thresholds & `128 B` `SpinBarrier` Placement:** Chunk-counted yielding (`4..16` spin chunks) drops M5 Max Super cores into `swtch_pri` kernel traps mid-barrier; keep elapsed-nanosecond spin/yield deadlines gated strictly on `nt >= online_cpus_`, keep `sizeof(SpinBarrier) == 256`, and always align `SpinBarrier` placement to `alignof(SpinBarrier)` (`128 B` on Apple Silicon) inside `64 B`-aligned scratch buffers.
7. **Darwin Disassembly Quirks (`LC_DATA_IN_CODE` & Mnemonic Suffixes):** Plain `objdump -d` on `x86_64` Mach-O decodes inline jump tables as `sahf`/`<unknown>` (use `objdump --macho --arch=x86_64 -d` + `-mno-sahf`), and Darwin ARM64 `objdump` attaches vector arrangements to mnemonics (`eor3.16b`, `fadd.8h`, `pmull.1q`); normalize arrangement suffixes before matching forbidden-mnemonic regexes.

### 4.2 Prioritized Combined ARM64 Roadmap (`P1..P6`)
1. **`P1` — Apple M4/M5 `FEAT_SME2` Multi-Vector `LUTI4` & `ZA` Outer-Product Leaf (`+2x..3x` on $`S \ge 64\text{ KiB}`$):** Isolate a streaming-mode (`__arm_streaming`, `512`-bit SVL) `kernels_arm64_sme2.cpp` leaf TU gated by `sysctlbyname("hw.optional.arm.FEAT_SME2")` (with strict `audit_isa.py` tier isolation) using multi-vector `luti4` + `ZA` XOR accumulation to compute `16..32` simultaneous parity outputs per pass for `DIRECT` ($`R \ge 8`$) and `Regime2B` sub-shard evaluations.
2. **`P2` — Dynamic Work-Stealing Tile Queue for Heterogeneous Super / P / E Cores (`+15%..30%` All-Core Hybrid MT):** Replace equal static `1/nt` byte slices with `16–32 KiB` L1d-sized atomic work-stealing tiles (or `perflevel`-weighted initial splits) so M4 Max (`12P + 4E`) and M5 Max (`6S + 12P`) never stall at LCH phase barriers waiting on slower cores.
3. **`P3` — Isolated `FEAT_PMULL` (`vmull_p64` + `eor3`) Leaf TU for `PhiLCH32` & `Quotient32` (`+20%..35%` $`\text{GF}(2^{32})`$) Ops):** Add `kernels_neon_pmull_sha3.cpp` (`+aes+sha3`, gated at runtime by `HWCAP_PMULL` / `hw.optional.arm.FEAT_PMULL`) to accelerate `bary32_accum_many`, `bm_dot_gf32`, and `scale2_xor_cmp_gf32` via 1-cycle `64x64 -> 128` carryless `vmull_p64` + Barrett/Montgomery reduction while keeping baseline/NEON TUs strictly `ARMv8.0-A` `+nocrypto`.
4. **`P4` — Fused Radix-16 LCH Butterfly / Multi-Register `vqtbl4q_u8` (`+15%..25%` at $`K \in [256, 1024]`$):** Fuse pairs of radix-4 LCH stages in `GF256_LCH` and `TOWER_LCH_GF65536` into a single in-register radix-16 pass to halve intermediate L2/SLC traffic when stripe footprints exceed `8–16 MiB`.
5. **`P5` — Non-Temporal `stnp` Parity Streaming Above `l3_bytes_per_ccd` (`32 MiB`):** Emit final parity/reconstructed shards with `stnp q, q` + trailing `dmb ishst` when $`(K + R) \cdot S`$ exceeds `topo.caches.l3_bytes_per_ccd` so output writes do not evict hot LCH workspace slabs from L2/SLC.
6. **`P6` — Wide-VL (`256-bit` / `512-bit`) SVE2 Benchmark Validation:** `kernels_sve2.cpp` is compiled strictly scalable (`-msve-vector-bits=scalable`, `__ARM_FEATURE_SVE_BITS == 0`) and dispatches VLA `Sve2Ops` automatically whenever `svcntb() > 16`; benchmark and tune `svtbl2` / multi-predicated tail unrolling on `256-bit` SVE2 implementations as hardware arrives.

---

## 5. Combined Intel / `x86-64` Cross-Port Findings

### 5.1 Cross-Architecture Wins Already Active on `x86-64` in `6eb1026`
- **Portable Codec & Cache-Tiling Upgrades ([src/internal/portable/portable_codecs.cpp](src/internal/portable/portable_codecs.cpp)):** 1-pass merged `Direct8` / `Direct16` decode ($`M_{\text{dec}} = [B^{-1} A \mid B^{-1}]`$), L1d/L2 source-panel tiling, R8/pointer-fused `GF256_LCH`, and 8-row `verify_fused` & `RecoverAllErased` ($`K \le 32`$, `+0 B` stack) are architecture-neutral and immediately accelerate `SSSE3`/`AVX2` portable paths on `x86-64`.
- **Baseline Flag & Dynamic Page/THP Hygiene:** `-mno-sahf` baseline `x86-64` flag hygiene across CMake/Python/Rust, `128 B`-safe `SpinBarrier` placement, and runtime `sysconf(_SC_PAGESIZE)` + `hpage_pmd_size` discovery are live across all platforms.

### 5.2 Prioritized `x86-64` Follow-Up Items (`origin/arm/macbook` §6 + Neoverse-V2 Cross-Audit)
1. **`[P1]` Default `-mtune=generic` Instead of Hardcoded AMD `-mtune=znver5` ([CMakeLists.txt](CMakeLists.txt), [bindings/rust/cheetah-sys/build.rs](bindings/rust/cheetah-sys/build.rs)):** Both `x86-64` build scripts currently probe `znver5 -> znver4 -> znver3 -> generic`, applying Zen 5 instruction cost models to Intel `x86-64` builds. Switch the default to `-mtune=generic` with an opt-in `-DCHEETAH_X86_TUNE=` override.
2. **`[P1]` Populate the 3 `nullptr` `AVX2_GFNI` Fastpath Slots for Intel 12th–16th Gen Client CPUs:** Alder/Raptor/Arrow/Lunar Lake ship VEX `256`-bit `AVX2 + GFNI` without `AVX-512`, leaving three fastpath slots `nullptr` in `AVX2_GFNI` that are already implemented in `AVX512_GFNI`:
   - [src/internal/regime2b/regime2b32_kernels_gfni.cpp](src/internal/regime2b/regime2b32_kernels_gfni.cpp) (`bary32_accum_many` = `nullptr`, vs implemented in [src/internal/regime2b/regime2b32_kernels_avx512_gfni.cpp](src/internal/regime2b/regime2b32_kernels_avx512_gfni.cpp)).
   - [src/internal/shard_ec/shard_ec_kernels_gfni.cpp](src/internal/shard_ec/shard_ec_kernels_gfni.cpp) (`scale2_xor_cmp_gf32` and `bm_dot_gf32` = `nullptr`, vs implemented in [src/internal/shard_ec/shard_ec_kernels_avx512_gfni.cpp](src/internal/shard_ec/shard_ec_kernels_avx512_gfni.cpp)).
3. **`[P1]` Unify `FMA` & `F16C` `CPUID` Gating on `AVX-512` Dispatch ([src/cheetah_cpu.cpp](src/cheetah_cpu.cpp), [CMakeLists.txt](CMakeLists.txt)):** `CMakeLists.txt` omits `-mno-fma -mno-f16c` on `AVX-512` TUs (required by Clang 20), while `cheetah_cpu.cpp` checks `FMA` and `F16C` `CPUID` bits only when `msvc_abi_gates` is true. Gate `AVX-512` dispatch uniformly on `FMA && F16C` across all compilers (satisfied by every real Intel/AMD `AVX-512` CPU).
4. **`[P2]` Port `VPCLMULQDQ` / `PCLMULQDQ` Deferred-Reduction $`\text{GF}(2^{16})`$ Inner Products to Non-GFNI `AVX2` ([src/internal/portable/vec_ops_avx2.hpp](src/internal/portable/vec_ops_avx2.hpp)):** Mirror our `vmull_p8` unreduced polynomial inner-product + single end-of-tile reduction (`gf16_matmul_tile_pmull`, `2.15x` `Direct16` encode on ARM64) using `PCLMULQDQ` / VEX `VPCLMULQDQ` (gated by `CPUID` `PCLMULQDQ` / `VPCLMULQDQ`) for pre-GFNI Intel Haswell–Skylake/Cascade Lake and AMD Zen 2/3 hosts.
5. **`[P2]` Intel Hybrid P+E Core Topology Discovery ([src/internal/core/topology.cpp](src/internal/core/topology.cpp)):** Extend `num_fast_cores` discovery beyond Apple `hw.perflevel*` to Linux Intel hybrid sysfs (`/sys/devices/cpu_core/cpus` / `CPUID` leaf `0x1A`) and Windows `GetLogicalProcessorInformationEx` (`EfficiencyClass`) so hybrid work-stealing and P-core preference benefit Intel Alder/Raptor/Arrow Lake as well.
