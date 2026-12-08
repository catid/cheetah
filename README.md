# Cheetah-RS

**High-throughput, zero-dependency Reed–Solomon erasure coding & shard-level self-healing (`v2.1.0`) for C11, C++20, and Python (`cheetah-rs`).**

Cheetah encodes, decodes, verifies, locates, and atomically self-heals stripes up to **16,777,216 (`2^24`) total shards** (`1 <= K`, `K + R <= 16,777,216`) with exact Maximum Distance Separable (MDS) fault tolerance: any `K` surviving shards out of `K + R` reconstruct all lost data bit-for-bit, and any combination of `e` unknown corrupted shards plus `s` known erasures satisfying **`2e + s <= R`** is located and repaired bit-for-bit using the **exact same canonical wire format (`0` extra parity bytes)**. Built around **Subfield-Collapsed Tower-LCH** (`PhiLCH16` over `GF(2^16)` up to `65,536` shards and **Double-Subfield-Collapsed `PhiLCH32`** over `GF(2^32)` up to `16,777,216` shards), Cheetah collapses the upper stages of large-field transforms into cache-resident `GF(2^8)` and `GF(2^16)` arithmetic and dispatches automatically at runtime across **`AVX-512+GFNI` (512-bit ZMM)**, **`AVX2+GFNI` (256-bit VEX)**, **`AVX2`**, **`SSSE3`**, **`ARM64 NEON`** (`PMULL.P8` + `+sha3`-guarded `EOR3`), and portable **`Scalar`** C++20 — with **100% pure-`(K, R)` bit-exact wire compatibility across every CPU architecture, ISA, thread count, language binding, and shard size** (certified against frozen `v2.0.0` golden wire vectors in [`tests/wire_vectors.json`](tests/wire_vectors.json)).

```bash
pip install cheetah-rs   # Python 3.9–3.13 (zero external dependencies; see Python Quickstart below)
```

> **Deep dive:** For first-principles finite-field derivations, additive FFT theorems, and error-correction proofs (including Sections 5–6 on Shard-Level Errors-and-Erasures), see **[math.md](math.md)**. For 6-ISA SIMD kernel engineering, planar wire layouts, cache/NT heuristics, Shard-EC workspace overlays, and the complete Code-to-Math source map, see **[code_details.md](code_details.md)**.

---

## Features

- **Full `N = 1 .. 16,777,216 (2^24)` exact MDS coverage**: spans small packet/QUIC FEC, distributed object storage, multi-gigabyte archival stripes, and ultra-wide `131K..16.7M` stripes — exceeding the traditional 16-bit Reed–Solomon `65,536`-shard ceiling by **256×** behind one unified API.
- **Shard-level error detection & atomic self-healing (`0` wire-format changes)**: `cheetah_plan_verify`, `cheetah_plan_locate`, and `cheetah_plan_correct` detect silent bit-rot and heal `e` corrupted + `s` erased shards (`2e + s <= R`) across **every Cheetah engine (`AUTO`, `DIRECT`, `GF256_LCH`, `TOWER_LCH`) up to `16.7M` shards** on all 6 CPU ISAs (`0 B` verify workspace on Direct `GF(2^8)`, Direct `GF(2^16)` with `K <= 1024`, `PortableDirect*`, & RAID-5; Adaptive Prefix-BM + Tier 1.75 Prefix-HGCD + unit-constant `(1+zA)(1+zB)` gamma tree; atomic Verify-Then-Commit with 0 shard/recovery bytes mutated on failure).
- **CPU-agnostic fast algorithms**: combines Direct Cauchy / RAID-5 / RAID-6 fastpaths (`N <= 65,536`), Native `GF(2^8)` Pruned LCH-FFT (`N <= 256`, with fused ingress/egress kernels, 64 B NT bursts at `N * S >= L3`, and 1-pass streaming barycentric repair for up to `12` losses), Subfield-Collapsed Quadratic Tower-LCH (`PhiLCH16`, `N <= 65,536`, with 4-branch coset-partitioned locator including the Tang–Han–Chen polynomial bridge, strict-L3 64 B NT bursts, 1-pass streaming barycentric repair for up to `16` losses, and spillover-aware Block-0 high-rate encoding), and Double-Subfield-Collapsed Quartic Tower-LCH (`PhiLCH32`, `N <= 16,777,216`, with cooperative multi-stage strided L2 staging tiles and direct 128 B / staged NT egress). See [math.md](math.md) and [code_details.md](code_details.md).
- **Runs on every CPU with runtime ISA dispatch & zero 128b/256b regression (`v2.1.0`)**: x86-64 (**`AVX-512+GFNI`** 512-bit ZMM with 32 ZMMs, `VPTERNLOGD`, and 64 B `VMOVNTDQ` in 5 isolated leaf TUs; untouched **`AVX2+GFNI`** 256-bit VEX with 0 EVEX; register-fused Radix-4 **`AVX2`** without GFNI; **`SSSE3`**), ARM64 (`NEON` with baseline ARMv8-A `PMULL.P8` deferred `0x11B` reduction + guarded ARMv8.2-SHA3 `EOR3` on Apple Silicon, Neoverse, Raspberry Pi, AWS Graviton), ARM32 (`NEON` `vtbl2_u8` LUT path), and portable `Scalar` C++20 (RISC-V, PowerPC, s390x, LoongArch, WebAssembly, or any C++20 target).
- **100% pure-`(K, R)` bit-exact cross-ISA wire format**: every engine policy — **including `CHEETAH_ENGINE_AUTO`** and every explicit engine (`DIRECT`, `GF256_LCH`, `TOWER_LCH`) — selects a frozen canonical wire descriptor strictly from `(K, R)` and the selected `CheetahEngine` alone. Any two peers using the same `CheetahEngine` policy decode bit-for-bit identically across all 6 ISAs (`AVX-512+GFNI`, `AVX2+GFNI`, `AVX2`, `SSSE3`, `NEON`, `Scalar`), thread counts (`1T`, `MT`, or `num_threads=0`), and buffer sizes — verified by 11 frozen `v2.0.0` golden wire vectors ([`tests/wire_vectors.json`](tests/wire_vectors.json)) across C++, Python, Rust, and Go.
- **Zero dynamic heap allocations on hot paths**: reusable `CheetahPlan` + caller-owned 64-byte aligned workspace.
- **Thread-safe & topology-aware**: concurrent calls on a shared `const CheetahPlan*` (lock-free at `1T`) plus optional CCD-aware multi-threading (`num_threads > 1` or `0` for hardware auto-tuning).
- **Clean C11, C++20, Python (`cheetah-rs`), plus Rust & Go examples**: Leopard-style one-shot C functions (`cheetah_encode` / `cheetah_decode`), reusable Plan API (`cheetah_plan_*`), header-only RAII C++20 wrapper (`include/cheetah.hpp`), zero-dependency C11 Python package (`import cheetah_rs` with GIL release, `AlignedBuffer` PEP 3118 zero-copy / NumPy / `mmap` interop), self-contained Rust & Go FFI examples under [`examples/`](examples/), and relocatable `find_package(cheetah CONFIG)` + `pkg-config` (`cheetah.pc`) consumer packaging.
- **Permissive BSD-3-Clause license** with zero external library dependencies.

---

## How Cheetah Works

Cheetah's performance comes from **architecture-agnostic finite-field algebra and cache-hierarchy blocking**, reducing large-field (`GF(2^16)` and `GF(2^32)`) Reed–Solomon transforms into `GF(2^8)` arithmetic and cache-resident sub-transforms:

- **Double-Subfield-Collapsed `PhiLCH32` (`N = 65,537 .. 16,777,216`):** Representing `GF(2^32)` as a quartic Artin–Schreier tower `GF(2^8)[u][v]` with a unit-normalized Frobenius-aligned tower basis (built from the byte Cantor chain) collapses **`16` upper stages** (top `8` pure 1-byte `GF(2^8)` stages + middle `8` pure 2-byte `GF(2^16)` stages, leaving `n - 16 <= 8` cache-local bottom `GF(2^32)` stages), pairing cooperative multi-stage strided L2 staging tiles, direct 128 B / staged non-temporal egress, a zero-log-table subproduct-tree general erasure locator, HighRate dual-Lagrange few-loss repair (`1 <= E_total <= min(4, R)`), and zero-spillover barycentric data-loss repair (`1 <= E_d <= 4`) all the way to **`16.7M` (`2^24`) shards**.
- **Subfield-Collapsed Quadratic Tower-LCH (`PhiLCH16`, `N = 257 .. 65,536`):** Representing `GF(2^16)` as an Artin–Schreier quadratic tower over `GF(2^8)` collapses **the top 8 of `n` transform stages (`8` of `16` at `65,536` shards)** into plane-decoupled `GF(2^8)` butterflies (fused up to Radix-8), paired with `O(N log R)` / `O(N log K)` block transforms, spillover-aware Block-0 encoding without full-codeword fallback, a 4-branch coset-partitioned locator (featuring the Tang–Han–Chen `O(N_par log B)` polynomial bridge for `E <= 512` and vectorized `O(N_par log N_par)` FWHT fallback), strict-L3 (`N * S > L3`) 64 B NT egress (direct ZMM on `AVX-512+GFNI`, L1-staged YMM on `AVX2+GFNI`), 1-pass streaming barycentric repair (`E_d <= 16` losses), and single-block coset recovery.
- **Small-Codeword Engines (`N <= 256`):** Dispatches to Direct Cauchy Matrix / RAID-5 / RAID-6 fastpaths for low parity (`R <= 4` or `K <= 4`), and Native `GF(2^8)` Pruned LCH-FFT (with 64 B NT egress at `N * S >= L3` and `E_d <= 12` streaming barycentric repair) otherwise.

![Cheetah v2.1.0 Architecture: Pure-(K, R) Wire-Invariant Dispatch up to 16.7M Shards & Subfield-Collapsed Pipelines](docs/charts/cheetah_architecture.png)

### Why Cheetah Is Faster Than Leopard's LCH-FFT (in Simple Terms)

1. **The bottleneck in Leopard's `GF(2^16)` LCH-FFT (`FF16`):** Classic 16-bit LCH-FFT hits a hard algebraic ceiling at `N = 65,536 (2^16)` shards, and above `256` shards its butterflies perform general 16-bit finite-field multiplies (~4× the work of an 8-bit multiply). On large `1–4 GiB` stripes—especially during multi-pass erasure decoding or large-`m` blocks—the active working set exceeds CPU L3 cache and causes heavy DRAM traffic across 64 cores.
2. **How Subfield-Collapsed Tower-LCH (`PhiLCH16` & `PhiLCH32`) beats it:** Cheetah represents `GF(2^16)` as a 2-byte quadratic tower (`PhiLCH16`) and `GF(2^32)` as a 4-byte quartic tower (`PhiLCH32`) over `GF(2^8)` using a unit-normalized Frobenius-aligned tower basis (built from the byte Cantor chain): **`PhiLCH16` collapses the top 8 of `n` stages (`8` of `16` at `65,536` shards) into pure 8-bit `GF(2^8)` multiplies**, while **`PhiLCH32` collapses 16 upper stages into subfields (top `8` pure `GF(2^8)` + middle `8` pure `GF(2^16)`, leaving at most `8` bottom `GF(2^32)` stages)**. On `1–4 GiB` archival DRAM stripes (`S = 64 KiB`, 64T, `AVX-512+GFNI`), `PhiLCH16` pairs L2/L3 live-set tiling, its 4-branch coset-partitioned locator (with Tang–Han–Chen polynomial bridge), 1-pass streaming barycentric repair (`E_d <= 16` losses), and single-block coset repair to deliver **`4.63×–7.50×` faster encode** and **`4.31×–9.70×` faster max-data decode** than Leopard 2 GFNI across the `r = 0.75` archival workloads (up to **`20.75×`** faster decode vs Leopard v1 on `24,672+8,224`, and **`10.69×` encode** / **`34.64×` decode vs Leopard v1** on `50%`-rate `16,448+16,448`) — while `PhiLCH32` (with subproduct-tree general locator, HighRate dual-Lagrange few-loss repair, and zero-spillover `E_d <= 4` barycentric repair) scales cleanly 256× past the `2^16` ceiling to **`16.7M` (`2^24`) shards**.
3. **How Cache-Hierarchy Blocking, 512-bit ZMM Leaves & Portable SIMD Beat Classic LCH Across Every CPU (`v2.1.0`):** On DRAM-bound stripes, native `PhiLCH16` (strictly above active L3, `N * S > L3`) and `Regime 1` (`N * S >= L3`) flush **64 B `VMOVNTDQ` non-temporal egress bursts** (direct 64 B ZMM stores on `AVX-512+GFNI` and L1-staged paired 32 B YMM bursts on `AVX2+GFNI`, eliminating RFO traffic), while `PhiLCH32` combines direct 128 B non-temporal egress with **cooperative multi-stage strided L2 staging tiles**. On AVX-512+GFNI hosts (Zen 4/5, Intel Ice Lake / Tiger Lake / Sapphire Rapids+), 5 isolated pure-POD 512-bit leaf TUs use 32 ZMM registers, `VPTERNLOGD`, and 2-packet `vshufi64x2` planar transposes (speeding up `Direct` by up to `+123%`, `GF8-LCH` by `+24%–32%`, `PhiLCH16` by `+20%–46%`, and `PhiLCH32` by `+23%–47%` over 256-bit `AVX2+GFNI`), while direct-call dual instantiation keeps all 7 existing `SSSE3`, `AVX2`, and VEX `AVX2+GFNI` leaves 100% untouched (**0.0% regression**). Across ARM64/portable CPUs, register-fused 4-row Radix-4 butterflies and **ARM64 baseline `PMULL.P8` deferred `0x11B` reduction + `+sha3`-guarded `EOR3`** deliver high throughput with zero vector register spills.

For complete first-principles derivations, proofs, and butterfly diagrams, read **[math.md](math.md)**; for 6-ISA SIMD details, cache-blocking thresholds, workspace overlays, and the full Code-to-Math map, read **[code_details.md](code_details.md)**.

---

## Full-Range Scaling: `N = 16 (2^4)` to `16,777,216 (2^24)` Shards

> Measured on an idle **AMD Ryzen Threadripper 9980X (64C/128T, 8 CCDs × 32 MiB L3 = 256 MiB Agg-L3)** using `CHEETAH_ENGINE_AUTO` with **`AVX-512+GFNI` (512-bit ZMM)** isolated leaf kernels, `CLOCK_MONOTONIC_RAW` median of 7 runs (5 if `>= 150 ms`, 3 if `>= 800 ms`) after warmup, and bit-exact MDS verification on burst, seeded random, and 4-loss erasure masks. All values report **Goodput** (`K·S / t_median`, SI decimal GB/s); in the plotted `r = 0.75` sweep (`S = 64 KiB` / `4 KiB` / `1 KiB` / `512 B` / `256 B`), multi-core runs request 64 threads and auto-tune down to `6/8/16T` on `N = 16/32/64` (`64T` for all `N >= 128`). Full 68-row verified dataset in [results/full_range_16m.csv](results/full_range_16m.csv).

![Cheetah Full-Range Scaling from 16 to 16.7M Shards (64T and 1T)](docs/charts/cheetah_full_range_16m.png)

### Beyond the `2^16` Ceiling — `131K` to `16.7M (2^24)` Highlights (`PhiLCH32`, `AVX-512+GFNI`)

| Scale (`N`) | Configuration (`K + R`, `S`, Stripe) | `1T` Enc / Burst / Rand / 4-Loss (GB/s) | `64T` Enc / Burst / Rand / 4-Loss (GB/s) | `64T` WS |
| :--- | :--- | :---: | :---: | ---: |
| **131K (`2^17`)** | `98,304 + 32,768` (`r=0.75`, `4 KiB`, `512 MiB`) | 6.19 / 6.17 / 2.46 / 14.36 | **59.74 / 51.30** / 25.98 / **85.17** | 130.2 MiB |
| **131K (`2^17`)** | `125,829 + 5,243` (`r=0.96`, `4 KiB`, `512 MiB`) | 8.21 / 7.44 / 4.55 / 16.45 | **94.27 / 72.44** / 52.42 / **132.15** | 129.4 MiB |
| **1M (`2^20`)** | `786,432 + 262,144` (`r=0.75`, `4 KiB`, `4.0 GiB`) | 4.11 / 4.18 / 1.02 / 14.26 | **29.93 / 29.66** / 5.72 / **94.20** | 274.0 MiB |
| **1M (`2^20`)** | `1,006,632 + 41,944` (`r=0.96`, `4 KiB`, `4.0 GiB`) | 6.28 / 4.86 / 2.05 / 16.33 | **78.39 / 54.11** / 28.40 / **125.04** | 139.2 MiB |
| **4M (`2^22`)** | `3,145,728 + 1,048,576` (`r=0.75`, `1 KiB`, `4.0 GiB`) | 3.77 / 3.71 / 0.82 / 9.01 | **22.88 / 21.37** / 4.74 / **69.36** | 344.0 MiB |
| **4M (`2^22`)** | `4,026,531 + 167,773` (`r=0.96`, `512 B`, `2.0 GiB`) | 4.25 / 3.44 / 1.57 / 7.99 | **22.75 / 17.90** / 10.32 / **63.61** | 301.0 MiB |
| **8M (`2^23`)** | `6,291,456 + 2,097,152` (`r=0.75`, `512 B`, `4.0 GiB`) | 3.45 / 3.40 / 0.77 / 6.32 | **18.13 / 16.04** / 4.12 / **54.79** | 688.0 MiB |
| **16.7M (`2^24`)** | `12,582,912 + 4,194,304` (`r=0.75`, `256 B`, `4.0 GiB`) | 3.18 / 3.12 / 0.75 / 4.02 | **15.80 / 13.58** / 3.21 / **37.54** | 1,344.0 MiB |
| **16.7M (`2^24`)** | `16,106,127 + 671,089` (`r=0.96`, `256 B`, `4.0 GiB`) | 3.55 / 3.31 / 1.33 / 5.10 | **15.81 / 14.32** / 5.32 / **47.03** | 452.0 MiB |
| **16.7M (`2^24`)** | `16,777,152 + 64` (low-`R`, `64 B`, `1.0 GiB`) | 3.60 / 3.53 / 3.45 / 1.49 | **2.49 / 2.40** / 1.01 / **13.83** | 145.3 MiB |

See [docs/benchmark_tables.md](docs/benchmark_tables.md) for the complete power-of-2 sweep (`N = 2^4 .. 2^24`) and the non-GFNI `AVX2` portability spot-check ([results/stage3_avx2_nogfni.csv](results/stage3_avx2_nogfni.csv)) up to `16.7M` (`9.19` enc / `8.48` burst dec / `23.00 GB/s` 4-loss dec at `2^24` on `64T`).

---

## Shard-Level Error Detection & Self-Healing (`verify`, `locate`, `correct`)

In real storage clusters, cold archives, and noisy networks, shards don't always disappear cleanly (`NULL` erasures) — drives and links also deliver **silently corrupted shards** (bit-rot) with unknown locations. Cheetah detects silent corruption and heals corrupted + erased shards **directly over its existing canonical wire format (`0` extra parity bytes, `N = 2 .. 16,777,216`, all 6 CPU ISAs)** with zero hot-path heap allocations:

- **`verify` (`cheetah_plan_verify` / `Codec::verify`):** Fused, single-pass codeword-membership scrub across **every** Cheetah engine (`AUTO`, `DIRECT`, `GF256_LCH`, and `TOWER_LCH`), comparing computed parity against `recovery_data[]` with **zero** external syndrome matrix (via L1-resident stack parity tiles on native and portable `DIRECT` `GF(2^8)` / `GF(2^16)`, and directly against the in-place transform workspace slab or small stack post-transform tile on LCH paths, reduced in SIMD registers on GFNI/AVX2/NEON or scalar XOR on Scalar) with early-exit on first mismatch and **`0 B` C-API verify workspace** on all `DIRECT` `GF(2^8)` codecs, `DIRECT` `GF(2^16)` (`K <= 1024`), `PortableDirect*`, and every `R = 1` RAID-5 configuration across all 6 ISAs (native `DIRECT` `GF(2^16)` with `K > 1024` and `R > 1` requires `K` pointer slots in workspace — e.g., `16 KiB` at `2048+2` on 64-bit targets; C++20 typed-range factories separately reserve pointer-staging storage).
- **`locate` (`cheetah_plan_locate` / `Codec::locate`):** Pure read-only (`const void* const*`) error-and-erasure locator returning exact sorted corrupted shard indices in `[0, K + R)` without modifying any caller shard buffer (safe on `PROT_READ` / `mmap` shard buffers; writes only to caller-supplied workspace and the optional `CheetahErrorReport` / `error_indices[]`).
- **`correct` (`cheetah_plan_correct` / `Codec::correct`):** Atomic **Verify-Then-Commit** self-healer that locates and repairs unknown corrupted shards in-place (and recovers known `NULL` erasures into `recovered_*`) in one call across **every Cheetah engine** (`AUTO`, `DIRECT`, `GF256_LCH`, `TOWER_LCH` `PhiLCH16` & `PhiLCH32` up to `N = 16,777,216`).

### Honest Bounded-Distance MDS Contract

- **Exact deterministic recovery inside radius (`2e + s <= R`):** Because every Cheetah code is exact MDS (`d_min = R + 1`), any combination of `e` unknown corrupted shards and `s` known `NULL` erasures satisfying **`2e + s <= R`** lies in a unique Hamming ball and is located and repaired bit-for-bit across all `S` bytes — even against seed-aware adversarial bit-flips (certified by full-stripe residual verification + deterministic first-nonzero-lane fallback).
- **Outside-radius behavior (`2e + s > R`):** When `s > R` known shards are erased, `locate` and `correct` immediately return `CHEETAH_NEED_MORE_DATA` before decoding. When `s <= R` and `2e + s > R`, bounded-distance decoding either detects no codeword within radius `floor((R - s) / 2)` and returns `CHEETAH_UNCORRECTABLE`, or converges to a different valid codeword if one happens to lie within radius `floor((R - s) / 2)` (see the explicit `1 + 2` counterexample in [math.md §5.1](math.md#51-bounded-distance-mds-decoding-contract-d_min--r--1)).
- **Strict Verify-Then-Commit atomicity:** Provided caller inputs remain stable and all writable shard/recovery buffers, `out_report`, `error_indices`, and `workspace` are mutually non-overlapping and disjoint from every readable shard buffer (including read-only parity under `DATA_ONLY`), pointer array, and `CheetahPlan` (`include/cheetah.h`), on `CHEETAH_UNCORRECTABLE`, `CHEETAH_NEED_MORE_DATA`, or any argument/alignment/workspace error — and whenever the `CHEETAH_CORRECT_LOCATE_ONLY` input flag is passed — **zero bytes** of any caller shard or recovery-destination buffer are modified (the optional `CheetahErrorReport` still records `(num_errors = 0, num_erasures = s, flags_out = 0)` on `CHEETAH_NEED_MORE_DATA` / `CHEETAH_UNCORRECTABLE`, or up to `max_locations` sorted error indices on successful locate). Under `CHEETAH_CORRECT_DATA_ONLY`, surviving parity buffers are strictly read-only.
- **Universal engine scope:** `encode` and `decode` (including `R = 0`) work uniformly across **all** Cheetah engines (`AUTO`, `DIRECT`, `GF256_LCH`, `TOWER_LCH`); `verify`, `locate`, and `correct` cover every engine for `R >= 1` (`N = 2 .. 16,777,216`), while `R = 0` returns `CHEETAH_UNSUPPORTED` on `verify` or intact `locate`/`correct` (and `CHEETAH_NEED_MORE_DATA` on `locate`/`correct` when any original shard is `NULL`).

![Cheetah Shard-Level Error Detection & Self-Healing Throughput & Overhead](docs/charts/cheetah_shard_ec.png)

### Verified Idle-Host Shard-EC Performance (`N = 14 .. 16,777,216`, `AVX-512+GFNI`, GB/s)

> Measured on an idle **AMD Ryzen Threadripper 9980X (64C/128T)** (GCC 13.3 `-O3`, 512-bit `AVX-512+GFNI` ZMM leaves, `CLOCK_MONOTONIC_RAW` median of 3–31 runs, every call verified bit-exact). Complete 490-row dataset (including all `1T`, `64T`, and non-GFNI `AVX2` spot-checks) in [results/shard_ec_benchmarks.csv](results/shard_ec_benchmarks.csv) and [docs/benchmark_tables.md](docs/benchmark_tables.md).

| Shape (`K + R`, `S`, Orig. Data) | Engine | `1T` Enc / Ver / `1e` Cor (GB/s) | `64T` Enc / Ver / `0e` Cor (GB/s) | `64T` `1e` / Mix (`e=3,s=2` unless noted) / Large-`e` Cor (GB/s) | `64T` Ver / Cor WS |
| :--- | :--- | :---: | :---: | :---: | ---: |
| `10+4` (`1 MiB`, `10 MiB`) | `DIRECT` | 69.72 / **57.58** / 19.52 | 1297.42 / **1107.96** / **1159.42** | **201.19** / **215.43** (`e=1,s=2`) / — | **0 B** / 4.0 MiB |
| `60+4` (`64 KiB`, `3.8 MiB`) | `DIRECT` | 88.83 / **87.56** / 57.79 | 693.62 / **799.54** / **672.28** | 85.21 / **97.14** (`e=1,s=2`) / — | **0 B** / 274.6 KiB |
| `192+64` (`64 KiB`, `12 MiB`) | `GF8_LCH` | 31.53 / **30.37** / 19.58 | 198.61 / **359.79** / **363.44** | 32.60 / 34.60 / 7.65 (`e=20`) | 8.0 MiB / 12.0 MiB |
| `200+50` (`64 KiB`, `12.5 MiB`) | `GF8_LCH` | 20.26 / **20.51** / 14.14 | 234.17 / **318.20** / **338.97** | 32.95 / 41.10 / 23.06 (`e=16`) | 8.0 MiB / 11.1 MiB |
| `12,288+4,096` (`4 KiB`, `48 MiB`) | `TOWER_LCH` | 7.75 / **7.96** / 5.99 | 97.82 / **115.65** / 70.68 | **54.68** / 45.61 / 13.20 (`e=100`), 9.54 (`e=300`) | 32.2 MiB / 48.3 MiB |
| `43,690+21,846` (`4 KiB`, `171 MiB`) | `TOWER_LCH` | 2.15 / **2.20** / 1.06 | 21.45 / **23.53** / **25.38** | 5.87 / 7.68 / 3.17 (`e=100`), 3.02 (`e=300`) | 256.9 MiB / 256.9 MiB |
| `98,304+32,768` (`4 KiB`, `384 MiB`) | `TOWER_LCH` | 5.99 / **5.48** / 3.00 | 62.00 / **64.15** / **61.83** | 15.01 / 20.61 / 8.28 (`e=100`), 7.69 (`e=300`) | 129.1 MiB / 194.6 MiB |
| `524,288+524,288` (`4 KiB`, `2 GiB`) | `TOWER_LCH` | 2.64 / **1.54** / 1.43 | 25.03 / **18.03** / **15.83** | 10.07 / 4.36 / **9.17** (`e=100`) | 274.0 MiB / 274.0 MiB |
| `4,194,248+56` (`4 KiB`, `16 GiB`) | `TOWER_LCH` | 13.25 / **13.26** / 12.96 | 49.60 / **51.66** / **48.71** | **73.16** / 67.27 / **64.26** (`e=16`) | 4.3 MiB / 4.8 MiB |
| `16,777,152+64` (`4 KiB`, `64 GiB`) | `TOWER_LCH` | 12.91 / **12.73** / 12.48 | 46.34 / **47.21** / **71.03** | **70.44** (`0.66× enc time`) / 67.76 / **62.38** (`e=16`) | 5.3 MiB / 6.5 MiB |

### Quickstart: Verify, Locate & Self-Heal (C++20 & C11)

**C++20 (`include/cheetah.hpp`):**

```cpp
#include "cheetah.hpp"
#include <vector>

int main() {
    const uint32_t K = 16, R = 6;
    const size_t S = 4096;

    cheetah::Codec codec(K, R, S);
    cheetah::Workspace enc_ws = codec.make_workspace(S);
    cheetah::Workspace ver_ws = codec.make_verify_workspace(S);
    cheetah::Workspace cor_ws = codec.make_correct_workspace(S);

    cheetah::AlignedBuffer orig_slab(size_t(K) * S);
    cheetah::AlignedBuffer rec_slab(size_t(R) * S);
    cheetah::AlignedBuffer out_orig_slab(size_t(K) * S);
    cheetah::AlignedBuffer out_rec_slab(size_t(R) * S);

    for (size_t i = 0; i < orig_slab.size(); ++i) {
        orig_slab.data()[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
    }

    std::vector<uint8_t*> orig(K), rec(R), out_orig(K), out_rec(R);
    for (uint32_t i = 0; i < K; ++i) {
        orig[i] = orig_slab.data() + size_t(i) * S;
        out_orig[i] = out_orig_slab.data() + size_t(i) * S;
    }
    for (uint32_t r = 0; r < R; ++r) {
        rec[r] = rec_slab.data() + size_t(r) * S;
        out_rec[r] = out_rec_slab.data() + size_t(r) * S;
    }

    // 1. Encode & fast-scrub intact stripe
    if (codec.encode(S, orig, rec, enc_ws) != CHEETAH_SUCCESS) return 1;
    if (codec.verify(S, orig, rec, ver_ws) != CHEETAH_SUCCESS) return 1;

    // 2. Simulate 2 silent corruptions + 2 known erasures (2*2 + 2 = 6 <= R)
    orig[3][42] ^= 0xA5u;
    rec[4][128] ^= 0x3Cu;
    orig[1] = nullptr;  // known data erasure
    rec[0]  = nullptr;  // known parity erasure

    // 3. Read-only locate (zero shard mutations)
    std::vector<uint32_t> bad(R);
    cheetah::ErrorReport rep = cheetah::make_error_report(bad.data(), R);
    if (codec.locate(S, orig, rec, &rep, cor_ws) != CHEETAH_SUCCESS) return 1;
    if (rep.num_errors != 2u || rep.num_erasures != 2u) return 1;

    // 4. Atomic self-heal (repairs corrupted shards in-place + recovers NULL erasures)
    if (codec.correct(S, orig, rec, out_orig, out_rec,
                      CHEETAH_CORRECT_ALL, &rep, cor_ws) != CHEETAH_SUCCESS) return 1;
    return 0;
}
```

**C11 Plan API (`include/cheetah.h`):**

```c
#include "cheetah.h"
#include <stdio.h>

/* After cheetah_init() and cheetah_plan_create(K, R, S, NULL, &plan): */
size_t ver_wsb = cheetah_plan_verify_workspace_bytes(plan, S);
size_t cor_wsb = cheetah_plan_correct_workspace_bytes(plan, S);
void* ver_ws = cheetah_alloc_aligned(ver_wsb); /* NULL ok when ver_wsb == 0 (e.g., Direct GF(2^8), RAID-5) */
void* cor_ws = cheetah_alloc_aligned(cor_wsb);

/* 1. Fast intact-stripe parity scrub (CHEETAH_SUCCESS or CHEETAH_DATA_CORRUPTED) */
CheetahResult vr = cheetah_plan_verify(plan, S, orig_const, rec_const, ver_ws, ver_wsb);
if (vr != CHEETAH_SUCCESS && vr != CHEETAH_DATA_CORRUPTED) {
    fprintf(stderr, "verify error: %d\n", (int)vr);
}

/* 2. Atomic errors-and-erasures self-healing (2*e + s <= R) */
uint32_t bad_indices[64];
CheetahErrorReport rep = { sizeof(CheetahErrorReport), 64u, bad_indices, 0u, 0u, 0u };
CheetahResult cr = cheetah_plan_correct(plan, S, orig_mut, rec_mut,
                                        recovered_orig, recovered_rec,
                                        CHEETAH_CORRECT_ALL, &rep, cor_ws, cor_wsb);
if (cr != CHEETAH_SUCCESS) {
    fprintf(stderr, "correct failed: %d\n", (int)cr);
}

cheetah_free_aligned(cor_ws);
cheetah_free_aligned(ver_ws);
```

> **Mathematical derivations & implementation:** For complete proofs of Syndrome-Only Equivalence ($`H_P\,\mathrm{Syn} = H\,E`$), exact GRS dual descriptors, zero-multiply Cantor-to-Monomial conversion, Adaptive Prefix-BM / Prefix-HGCD / Half-GCD key-equation solvers, unit-constant `(1+zA)(1+zB)` gamma trees, basis-escape Cantor–Zassenhaus root finding, and the High-Rate Zero-Tail Degree Theorem, read **[math.md §5](math.md#5-shard-level-errors-and-erasures-grs-duals-syndrome-only-equivalence--fast-syndrome-extraction)** and **[math.md §6](math.md#6-native-packet-projection-adaptive-key-equation-solvers--2-phase-syndrome-domain-repair)**; for workspace overlays, tiling, and repair-path implementation details, see **[code_details.md §5](code_details.md#5-shard-ec-execution-engine-workspace-overlays--repair-paths)**.

---

## Benchmarks vs Upstream Leopard (v1 & v2) and Intel ISA-L (`N <= 65,536`)

> Measured apples-to-apples on an idle **AMD Ryzen Threadripper 9980X (64C/128T, 8 CCDs × 32 MiB L3 = 256 MiB Agg-L3)** using identical 64B-aligned buffers, `CLOCK_MONOTONIC_RAW` median of 3–9 runs (`>= 15` repeats for short unbatched calls) after warmup, and mandatory 5-pattern exact MDS verification before accepting every measurement. Primary timed decode measures shuffled max-data-erasure (`E_d = M`); secondary timed decode measures a seeded uniform random mask. All values report **Goodput** (`K·S / t_median`, SI decimal GB/s). Cheetah `AUTO` runs **512-bit `AVX-512+GFNI` (32 ZMMs)** in isolated leaf TUs (while 128-bit `SSSE3` and 256-bit `AVX2` / `AVX2+GFNI` leaves remain untouched at `-mno-avx512*` with 0 EVEX); full 1,206-row verified dataset in [results/vs_actual_leopard.csv](results/vs_actual_leopard.csv) and full tables in [docs/benchmark_tables.md](docs/benchmark_tables.md).

*(Click any chart to open the full-resolution, near-square 300-DPI PNG.)*

### Multi-Core (`64T`, `S = 64 KiB`, `N = 512..65,536`, L3 → 1–4 GiB DRAM)

| Part A — Encode & Max-Data Erasure Decode | Part B — Seeded Uniform Random Decode |
| :---: | :---: |
| ![64-Core Large-Code Encode & Max-Data Erasure Decode](docs/charts/headline_large_mt_a_enc_dec.png) | ![64-Core Large-Code Seeded Random Erasure Decode](docs/charts/headline_large_mt_b_random_dec.png) |

### Single-Core (`1T`, `N = 512..65,536`, Rate 0.75)

| Part A — `S = 4 KiB` Shards | Part B — `S = 64 KiB` Shards |
| :---: | :---: |
| ![Single-Core Large-Code Scaling S=4 KiB](docs/charts/headline_large_1t_a_4k.png) | ![Single-Core Large-Code Scaling S=64 KiB](docs/charts/headline_large_1t_b_64k.png) |

### Large Production Workloads (`256 < N <= 65,536`, 64 Cores)

| Part A — Cold-DRAM Object Storage (`Ceph` / `S3`) | Part B — 1–4 GiB Archival & AI Checkpoints |
| :---: | :---: |
| ![Large Object Storage Cold-DRAM Workloads](docs/charts/headline_large_workloads_a_storage.png) | ![Huge 1-4 GiB Archival & AI Checkpoints](docs/charts/headline_large_workloads_b_archival.png) |

### Highlights — Multi-Core (64C/128T) Scaling & 1–4 GiB True DRAM (`S = 64 KiB`, Rate `K/N = 0.75`, `Enc / Dec` GB/s)

| `N` | `K` | Tier | Cheetah AUTO (`AVX-512+GFNI`) | Leopard v1 (AVX2) | Leopard 2 (AVX2) | Leopard 2 (256b GFNI) | Leopard 2 (AVX-512VL) | Cheetah vs Leo2-GFNI |
| ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 512 | 384 | L3-CCD | **162.67 / 63.24** | 49.90 / 17.45 | 32.47 / 63.61 | 51.48 / 77.51 | 32.09 / 67.44 | **3.16x / 0.82x** |
| 1,024 | 768 | L3-Agg | **121.68 / 53.06** | 25.81 / 15.74 | 26.90 / 61.10 | 68.16 / 79.11 | 23.01 / 67.10 | **1.79x / 0.67x** |
| 2,048 | 1,536 | L3-Agg | **196.65 / 106.63** | 25.84 / 18.72 | 25.76 / 52.74 | 32.11 / 72.23 | 25.98 / 57.56 | **6.12x / 1.48x** |
| 4,096 | 3,072 | L3-Agg | **151.06 / 81.28** | 29.33 / 10.77 | 27.68 / 37.47 | 34.00 / 43.55 | 24.97 / 38.31 | **4.44x / 1.87x** |
| 8,192 | 6,144 | DRAM | **87.59 / 64.20** | 23.84 / 4.52 | 26.13 / 12.36 | 31.01 / 25.85 | 24.66 / 21.78 | **2.82x / 2.48x** |
| 16,384 | 12,288 | 1 GiB DRAM | **76.41 / 50.46** | 14.26 / 2.77 | 13.93 / 10.86 | 16.52 / 11.72 | 12.03 / 10.61 | **4.63x / 4.31x** |
| 32,640 | 24,480 | 2 GiB DRAM | **56.36 / 37.24** | 7.44 / 2.35 | 7.39 / 5.60 | 8.65 / 5.46 | 6.97 / 5.48 | **6.52x / 6.82x** |
| 32,768 | 24,576 | 2 GiB DRAM | **47.20 / 45.10** | 7.15 / 2.37 | 7.46 / 5.58 | 8.69 / 6.02 | 7.44 / 5.71 | **5.43x / 7.50x** |
| 32,896 | 24,672 | 2 GiB DRAM | **45.49 / 30.71** | 5.00 / 1.48 | 4.76 / 2.92 | 6.28 / 3.17 | 5.84 / 3.20 | **7.24x / 9.70x** |
| 49,152 | 36,864 | 3 GiB DRAM | **41.52 / 29.93** | 5.02 / 1.85 | 5.12 / 3.65 | 6.33 / 3.92 | 5.66 / 3.83 | **6.56x / 7.64x** |
| 65,536 | 49,152 | 4 GiB DRAM | **50.40 / 36.24** | 5.42 / 2.15 | 5.42 / 4.36 | 6.72 / 4.70 | 6.17 / 4.67 | **7.50x / 7.70x** |

See [docs/benchmark_tables.md](docs/benchmark_tables.md) for the complete single-core (`1T` `4 KiB` & `64 KiB`), Packet/QUIC FEC, Distributed Object Storage (`Ceph`/`S3`), 50%-rate archival, and `16..16.7M` full-range tables.

---

## Small-Codeword Benchmarks (`N <= 256`) & Where Leopard 2 Is Faster

Cheetah's primary engineering focus is large-codeword (`N > 256` up to `16.7M`), multi-core, and DRAM-resident Reed–Solomon erasure coding. For complete transparency, the small-codeword (`N <= 256`) benchmarks against upstream Leopard v1/v2 and Intel ISA-L v2.31 are separated below:

![Single-Core Small-Codeword Scaling vs Leopard & ISA-L (N <= 256)](docs/charts/small_1t_vs_leopard.png)
![Small Realistic Workloads vs Leopard & ISA-L (Packet/QUIC FEC & Small Object Storage)](docs/charts/small_workloads_vs_leopard.png)

### Where Leopard 2 Is Faster

With the 512-bit `AVX-512+GFNI` backend, Cheetah now sweeps **all** measured `1T` `S = 64 KiB` scaling-sweep encode & decode points across `N = 16..65,536`, **all** measured `1T` `S = 4 KiB` scaling-sweep encode & decode points for `N = 128..65,536`, **all** measured `1T` decode points across `N = 16..65,536`, and **all** `256+64`..`4096+1024` cold-DRAM storage workloads. Upstream **Leopard 2** still outperforms Cheetah in a few isolated regimes (exact verified numbers from [results/vs_actual_leopard.csv](results/vs_actual_leopard.csv)):

1. **Select small-codeword `GF(2^8)` points (`N <= 256`):**
   - `48+16` (`S=4 KiB`, warm, 1T): Cheetah `38.03 / 21.34` vs Leo2-GFNI `42.26 / 12.29 GB/s` (Cheetah wins decode `1.74×`)
   - `192+64` (`S=4 KiB`, packet-FEC, 1T): Cheetah `27.10 / 15.74` vs Leo2-GFNI `28.27 / 9.14 GB/s` (Cheetah wins decode `1.72×`)
   - `16+4` (`S=64 KiB`, cold, 1T): Cheetah `14.44 / 17.36` vs Leo2-GFNI `17.28 / 8.95 GB/s` (Cheetah wins decode `1.94×`)
   - `10+4` (`S=64 KiB`, cold, MT): Cheetah `37.58 / 30.69` vs Leo2-GFNI `55.98 / 33.52 GB/s`
   - `16+4` (`S=64 KiB`, cold, MT): Cheetah `24.16 / 26.71` vs Leo2-GFNI `52.30 / 34.94 GB/s`
2. **Isolated `N > 256` multi-core cells where a Leopard 2 backend leads:**
   - `1000+250` (`S=1408 B`, warm, MT): Cheetah `29.55 / 13.29` vs Leo2-GFNI `32.31 / 7.22 GB/s` (Cheetah wins decode `1.84×`)
   - `384+128` (`S=4 KiB`, warm, MT): Cheetah `40.70 / 21.07` vs Leo2-GFNI `33.08 / 16.36 GB/s` (Leo2-AVX2 `45.14 / 15.60 GB/s`)
   - `384+128` (`S=64 KiB`, warm, MT): Cheetah `162.67 / 63.24` vs Leo2-GFNI `51.48 / 77.51 GB/s` (Cheetah wins encode `3.16×` and random decode `48.64` vs `38.80 GB/s`)
   - `768+256` (`S=64 KiB`, warm, MT): Cheetah `121.68 / 53.06` vs Leo2-GFNI `68.16 / 79.11 GB/s` (Cheetah wins encode `1.79×`)

---

## Supported CPUs & Runtime Dispatch

Cheetah probes CPU capabilities safely at runtime inside `cheetah_init()` (via baseline `CPUID` + `OSXSAVE` + `XGETBV` on x86-64, `getauxval(AT_HWCAP)` on Linux ARM, and platform defaults on macOS/Windows ARM64) and automatically selects the fastest safe backend:

| ISA Backend | `CheetahCpuIsa` | Arithmetic Kernel | Target Hardware |
| :--- | :--- | :--- | :--- |
| **AVX-512 + GFNI** | `CHEETAH_ISA_AVX512_GFNI` | 512-bit ZMM `vgf2p8mulb` / `vgf2p8affineqb`, `VPTERNLOGD`, 64 B `VMOVNTDQ` (5 isolated leaves) | AMD Zen 4/5, Intel Ice Lake / Tiger Lake / Rocket Lake / Sapphire Rapids+ |
| **AVX2 + GFNI** | `CHEETAH_ISA_AVX2_GFNI` | 256-bit VEX `vgf2p8mulb` / `vgf2p8affineqb` (`-mno-avx512*`, 0 EVEX, untouched) | Intel Alder Lake / Raptor Lake (no AVX-512), VMs without AVX-512, Zen 4/5 |
| **AVX2 (No GFNI)** | `CHEETAH_ISA_AVX2` | 256-bit `vpshufb` register-fused Radix-4 split-nibble LUT over `0x11B` | Intel Haswell / Broadwell / Skylake / Coffee Lake, AMD Zen 1/2/3 |
| **SSSE3** | `CHEETAH_ISA_SSSE3` | 128-bit `pshufb` register-fused Radix-4 split-nibble LUT over `0x11B` | Intel Core 2 / Nehalem / Sandy Bridge / Ivy Bridge, older x86-64 |
| **ARM NEON** | `CHEETAH_ISA_NEON` | ARM64 baseline `PMULL.P8` deferred `0x11B` + guarded `EOR3` (`0` `+crypto` flags) & `vqtbl1q_u8` / ARMv7 `vtbl2_u8` | Apple Silicon (M1–M4), AWS Graviton / Neoverse, Raspberry Pi 3/4/5, Snapdragon ARM64 |
| **Scalar C++20** | `CHEETAH_ISA_SCALAR` | 64-bit XOR + `0x11B` byte-table lookup | RISC-V, PowerPC, s390x, LoongArch, WebAssembly, any C++20 CPU |

- **Zero 128-bit / 256-bit regression & zero-`SIGILL` compilation discipline**: all high-level C++ orchestration and STL translation units compile strictly at the platform's baseline ISA (on x86-64: `-mno-avx -mno-avx2 -mno-avx512* -mno-gfni -mno-ssse3 -mno-bmi -mno-bmi2 -mno-popcnt`). All 7 existing lower-tier x86 SIMD leaf files (`SSSE3`, `AVX2`, and 5 VEX `AVX2+GFNI` leaves) produce byte-identical executable sections vs `v2.0.0` with 0 EVEX and direct-call dispatch (zero measured regression in pinned 1T ABBA comparisons), while the 5 new `AVX-512+GFNI` leaves are strictly isolated behind runtime `XCR0 & 0xE6 == 0xE6` + CPUID gating and audited in CI for 0 `.text` COMDATs, 0 weak functions, and 0 `.init_array`.
- **High throughput even without GFNI**: on non-GFNI `AVX2` (`CHEETAH_ISA_AVX2`), register-fused Radix-4 butterflies and subset-chunk dispatch sustain `69.66 / 62.66 GB/s` on `16+4 (64 KiB, resolved 8T)`, `82.14 / 66.36 GB/s` on `3,072+1,024 (4 KiB, 64T)`, `45.51 / 35.06 GB/s` on `49,152+16,384 (4 KiB, 64T)`, `33.93 / 33.50 / 56.53 GB/s` (enc / burst / 4-loss, `64T`) at `131K`, `15.85 / 15.24 / 58.95 GB/s` (`64T`) at `1M`, **`9.19 / 8.48 / 23.00 GB/s` (`64T`) at `16.7M (2^24)`**, and `100.72 GB/s` fused Shard-EC verify (`89.10 GB/s` encode, `32.52 GB/s` `1e` correct) on `12,288+4,096 (4 KiB, 64T)` (see [results/stage3_avx2_nogfni.csv](results/stage3_avx2_nogfni.csv), [results/shard_ec_benchmarks.csv](results/shard_ec_benchmarks.csv), and [docs/benchmark_tables.md](docs/benchmark_tables.md)).
- **Explicit ISA selection for testing/benchmarking**: set `opts.cpu_isa` (default `CHEETAH_ISA_AUTO`) and inspect the active backend with `cheetah_detected_isa()` / `cheetah_plan_isa(plan)` / `cheetah_isa_name(isa)`.

---

## Build & Integration

### Requirements

- CMake >= 3.20 and a C++20 compiler (GCC 11+, Clang 15+, Apple Clang 15+, or MSVC 2022)
- Any supported CPU architecture (x86-64, ARM64, ARM32, RISC-V, PowerPC, etc.)

### Build, Test, and Run Examples

```bash
cmake -S . -B build_cheetah -DCMAKE_BUILD_TYPE=Release
cmake --build build_cheetah -j
ctest --test-dir build_cheetah --output-on-failure

./build_cheetah/cheetah_basic_c_api
./build_cheetah/cheetah_cpp_example
./build_cheetah/cheetah_multithreaded_example
```

### Integrating via CMake or `pkg-config`

```cmake
# Subdirectory or installed package (find_package(cheetah CONFIG REQUIRED)):
add_subdirectory(cheetah)
target_link_libraries(your_target PRIVATE cheetah::cheetah)
```

Installing via `cmake --install build --prefix /your/prefix` installs a relocatable `cheetahConfig.cmake` (`find_package(cheetah CONFIG REQUIRED)`) and a relocatable `pkg-config` manifest (`cheetah.pc`):

```bash
cc app.c $(pkg-config --cflags --libs --static cheetah) -o app
```

Downstream targets only include `cheetah.h` or `cheetah.hpp` and do **not** require special CPU architecture or SIMD compiler flags.

---

## Python Package (`cheetah-rs`) & Cross-Language Examples

### Python (`pip install cheetah-rs`)

Cheetah ships a zero-dependency C11 CPython extension (`python/cheetah_rs/`) that releases the GIL around every C codec call, provides 64-byte aligned PEP 3118 buffers (`AlignedBuffer`) for zero-copy interop with `memoryview`, `mmap`, and NumPy (with transparent staging fallback for unaligned buffers and `O(M log M)` write-overlap validation), and exposes the full `encode`/`decode`/`verify`/`locate`/`correct` API:

```python
import cheetah_rs as cheetah

codec = cheetah.Codec(k=16, r=6, shard_bytes=4096)
data, orig_len = cheetah.split_bytes(b"hello world " * 4000, k=16)
parity = codec.encode(data)
assert codec.verify(data, parity)

# Corrupt 2 shards + erase 2 shards (2*2 + 2 = 6 <= R) and atomically self-heal
bad_data, bad_par = list(data), list(parity)
bad_data[0] = None
bad_par[0] = None
bad_data[3] = bytes([bad_data[3][0] ^ 0xFF]) + bad_data[3][1:]
bad_par[2]  = bytes([bad_par[2][0]  ^ 0x5A]) + bad_par[2][1:]

healed_data, healed_par, report = codec.correct(bad_data, bad_par, correct_parity=True)
assert report.error_indices == (3, 18) and report.num_erasures == 2
assert cheetah.join_bytes(healed_data, orig_len) == b"hello world " * 4000
```

Build from source locally with `pip install .` (requires CMake >= 3.20 and a C++20 compiler) and run tests with `pytest python/tests`.

### Self-Contained Examples & Frozen Golden Wire Vectors

All cross-language example dependencies are optional and localized inside [`examples/`](examples/):

- **Python:** [`examples/python/file_protect.py`](examples/python/file_protect.py) ([README](examples/python/README.md)) — end-to-end demo (incl. zero-copy `AlignedBuffer` throughput snippet) and atomic file `encode`/`verify`/`heal` CLI.
- **Rust (zero external crates):** [`examples/rust/`](examples/rust/README.md) — safe FFI wrapper around `include/cheetah.h` (`cargo run --release`, `cargo test --release` verifying all 11 frozen golden wire vectors).
- **Go (zero external modules, `cgocheck=2` safe):** [`examples/go/`](examples/go/README.md) — cgo wrapper with C-heap pointer arrays (`go run .`, `go test ./...` verifying frozen golden wire vectors).
- **C11 / C++20:** [`examples/basic_c_api.cpp`](examples/basic_c_api.cpp), [`examples/cpp_example.cpp`](examples/cpp_example.cpp), and [`examples/multithreaded_example.cpp`](examples/multithreaded_example.cpp).
- **Frozen `v2.0.0` Golden Wire Vectors:** [`tests/wire_vectors.json`](tests/wire_vectors.json) pins 11 canonical `(K, R, S)` test vectors spanning Direct `GF(2^8)`/`GF(2^16)`, `GF256_LCH`, `PhiLCH16`, `AUTO`, and `PhiLCH32` (`65,537+4`), cross-verified across C++, Python, Rust, Go, and every supported host ISA.

---

## Quickstart

### C++20 (`include/cheetah.hpp`)

```cpp
#include "cheetah.hpp"
#include <cstring>
#include <vector>

int main() {
    const uint32_t K = 1024, R = 256;
    const size_t S = 4096;  // Multiple of 64 bytes

    cheetah::Codec codec(K, R, S);
    cheetah::Workspace ws = codec.make_workspace(S);

    cheetah::AlignedBuffer orig_slab(size_t(K) * S);
    cheetah::AlignedBuffer rec_slab(size_t(R) * S);
    cheetah::AlignedBuffer out_slab(size_t(K) * S);

    for (size_t i = 0; i < orig_slab.size(); ++i) {
        orig_slab.data()[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
    }

    std::vector<const uint8_t*> orig(K), dec_orig(K), dec_rec(R);
    std::vector<uint8_t*> rec(R), out(K);
    for (uint32_t i = 0; i < K; ++i) {
        orig[i] = dec_orig[i] = orig_slab.data() + size_t(i) * S;
        out[i]  = out_slab.data() + size_t(i) * S;
    }
    for (uint32_t r = 0; r < R; ++r) {
        rec[r] = rec_slab.data() + size_t(r) * S;
        dec_rec[r] = rec[r];
    }

    // 1. Encode (zero heap allocations)
    codec.encode(S, orig, rec, ws);

    // 2. Drop up to R shards (mark lost slots as nullptr)
    for (uint32_t i = 0; i < 200; ++i) dec_orig[i * 5] = nullptr;
    for (uint32_t r = 0; r < 56;  ++r) dec_rec[r * 4]  = nullptr;

    // 3. Recover all lost original shards (zero heap allocations)
    codec.decode(S, dec_orig, dec_rec, out, ws);
}
```

### C11 One-Shot API (`include/cheetah.h`)

```c
#include "cheetah.h"

cheetah_init();

size_t ws_bytes = cheetah_workspace_bytes(K, R, S, NULL);
void* workspace = cheetah_alloc_aligned(ws_bytes);

/* Encode K original shards into R recovery shards (all pointers 64B-aligned, S % 64 == 0). */
cheetah_encode(S, K, R, orig_ptrs, rec_ptrs, workspace, ws_bytes);

/* Mark lost shards as NULL; supply writable 64B-aligned buffers in recovered_ptrs for lost originals. */
cheetah_decode(S, K, R, dec_orig_ptrs, dec_rec_ptrs, recovered_ptrs, workspace, ws_bytes);

cheetah_free_aligned(workspace);
```

### API Summary (`v2.1.0`)

| Operation | C11 Plan API (`include/cheetah.h`) | C++20 RAII API (`include/cheetah.hpp`) | Workspace Sizer |
| :--- | :--- | :--- | :--- |
| **Systematic Encode** | `cheetah_plan_encode` / `cheetah_encode` | `Codec::encode` | `cheetah_plan_workspace_bytes` / `make_workspace` |
| **Erasure Decode** | `cheetah_plan_decode` / `cheetah_plan_decode_ex` / `cheetah_decode` | `Codec::decode` / `Codec::decode_all` | `cheetah_plan_workspace_bytes` / `make_workspace` |
| **Fused Parity Scrub** | `cheetah_plan_verify` | `Codec::verify` | `cheetah_plan_verify_workspace_bytes` / `make_verify_workspace` |
| **Read-Only Error Locate** | `cheetah_plan_locate` | `Codec::locate` | `cheetah_plan_correct_workspace_bytes` / `make_correct_workspace` |
| **Atomic Self-Heal (`2e+s <= R`)** | `cheetah_plan_correct` | `Codec::correct` | `cheetah_plan_correct_workspace_bytes` / `make_correct_workspace` |

**API Contract & Edge Cases:**
- **Global & Engine Domain Errors:** `K == 0` or `K + R > 16,777,216` returns `CHEETAH_INVALID_COUNTS`. Requesting an explicit engine outside its algebraic domain (`CHEETAH_ENGINE_GF256_LCH` at `N > 256` or `CHEETAH_ENGINE_DIRECT` at `N > 65,536`) returns `CHEETAH_UNSUPPORTED`.
- **Zero-Parity (`R = 0`):** Every engine (`AUTO`, `DIRECT`, `GF256_LCH`, `TOWER_LCH`) accepts `R = 0` within its count domain on encode/decode with zero workspace and zero parity computation, while still validating all `K` original shard pointers (returning `CHEETAH_NEED_MORE_DATA` on decode if any original is `NULL`); `verify` requires `R >= 1` (`CHEETAH_UNSUPPORTED` when `R = 0`), while `locate`/`correct` on `R = 0` validate all `K` original pointers and return `CHEETAH_NEED_MORE_DATA` if any original is `NULL` (`s > R = 0`) and `CHEETAH_UNSUPPORTED` on intact `R = 0` stripes.

See [examples/basic_c_api.cpp](examples/basic_c_api.cpp), [examples/cpp_example.cpp](examples/cpp_example.cpp), and [examples/multithreaded_example.cpp](examples/multithreaded_example.cpp) for complete runnable programs.

---

## Command-Line Tool & Linux Releases

Cheetah ships a standalone reference and research command-line utility (`cheetah`, built by default with `-DCHEETAH_BUILD_CLI=ON` and installed to `bin/cheetah`). Prebuilt portable Linux binaries (statically linked against `libgcc`/`libstdc++`, compiled at baseline ISA with runtime SIMD dispatch, requiring only `glibc >= 2.35`) are published for both **`linux-x86_64`** and **`linux-arm64`** on [GitHub Releases](https://github.com/catid/cheetah/releases):

```bash
# Download and verify a Linux release tarball (replace TAG and ARCH with e.g. v2.1.0 and x86_64/arm64)
curl -fsSLO "https://github.com/catid/cheetah/releases/download/${TAG}/cheetah-${TAG}-linux-${ARCH}.tar.gz"
curl -fsSLO "https://github.com/catid/cheetah/releases/download/${TAG}/SHA256SUMS.txt"
sha256sum -c --ignore-missing SHA256SUMS.txt
tar -xzf "cheetah-${TAG}-linux-${ARCH}.tar.gz"
./cheetah-${TAG}-linux-${ARCH}/bin/cheetah --version
```

### Quick CLI Examples

```bash
# 1. Inspect host CPU ISA support and resolved plan/workspace geometry
cheetah info -k 1000 -r 256 -s 4096

# 2. Run built-in cross-ISA wire-parity & Shard-EC self-certification
cheetah selftest            # adds PhiLCH32 70000+16 with --full

# 3. Reproducible benchmark across encode, decode, verify, locate, and correct
cheetah bench -k 192 -r 64 -s 65536 -t 4 -e 8 --iters 11 --json

# 4. Encode a file, scrub, locate corruption/erasures, self-heal, and reassemble
cheetah encode -k 10 -r 4 input.bin -o stripe_dir
cheetah verify stripe_dir                            # exit: 0=valid, 2=corrupted, 1=error
cheetah locate stripe_dir --json                     # exit: 0=clean, 2=located, 3=uncorrectable
cheetah correct stripe_dir -o healed.bin             # verify-before-write staged heal + FNV-1a64 + zero-tail check
cheetah decode stripe_dir -o recovered.bin           # erasure decode + FNV-1a64 check
```

---

## Credits & References

Cheetah builds directly on decades of foundational research in binary-field additive FFTs, Artin–Schreier towers, and fast Reed–Solomon erasure decoding. We gratefully credit the authors of these algorithms:

- **LCH-FFT Novel Basis & Fast Erasure Decoding:**
  - Sian-Jheng Lin, Wei-Ho Chung, and Yunghsiang S. Han, *"Novel Polynomial Basis and Its Application to Reed–Solomon Erasure Codes,"* FOCS 2014, pp. 316–325 ([arXiv:1404.3458](https://arxiv.org/abs/1404.3458)).
  - Sian-Jheng Lin, Tareq Y. Al-Naffouri, Yunghsiang S. Han, and Wei-Ho Chung, *"Novel Polynomial Basis With Fast Fourier Transform and Its Application to Reed–Solomon Erasure Codes,"* IEEE Trans. Information Theory, vol. 62, no. 11, pp. 6284–6299, 2016 ([DOI: 10.1109/TIT.2016.2608892](https://doi.org/10.1109/TIT.2016.2608892)).
  - Chao Chen, Sian-Jheng Lin, Nianqi Tang, Yunghsiang S. Han, Suihua Cai, Leilei Yu, Zhongwei Li, Baoming Bai, and Bo Bai, *"Two Fast Erasure Decoding Algorithms for Reed–Solomon Codes Based on LCH-FFT,"* IEEE Trans. Information Theory, vol. 72, no. 6, pp. 3784–3798, 2026 ([DOI: 10.1109/TIT.2026.3685291](https://doi.org/10.1109/TIT.2026.3685291)).
- **Additive FFT Foundations:**
  - David G. Cantor, *"On Arithmetical Algorithms over Finite Fields,"* J. Combinatorial Theory, Series A, vol. 50, no. 2, pp. 285–300, 1989 ([DOI: 10.1016/0097-3165(89)90020-4](https://doi.org/10.1016/0097-3165(89)90020-4)).
  - Shuhong Gao and Todd Mateer, *"Additive Fast Fourier Transforms Over Finite Fields,"* IEEE Trans. Information Theory, vol. 56, no. 12, pp. 6265–6272, 2010 ([DOI: 10.1109/TIT.2010.2079016](https://doi.org/10.1109/TIT.2010.2079016)).
- **Reed–Solomon Codes, Bounded-Distance Errors-and-Erasures & Fast Key-Equation Solvers:**
  - Irving S. Reed and Gustave Solomon, *"Polynomial Codes over Certain Finite Fields,"* J. SIAM, vol. 8, no. 2, pp. 300–304, 1960 ([DOI: 10.1137/0108018](https://doi.org/10.1137/0108018)).
  - G. David Forney, Jr., *"On Decoding BCH Codes,"* IEEE Trans. Information Theory, vol. 11, no. 4, pp. 549–557, 1965 ([DOI: 10.1109/TIT.1965.1053825](https://doi.org/10.1109/TIT.1965.1053825)).
  - Elwyn R. Berlekamp, *Algebraic Coding Theory*, McGraw-Hill, 1968; James L. Massey, *"Shift-Register Synthesis and BCH Decoding,"* IEEE Trans. Information Theory, vol. 15, no. 1, pp. 122–127, 1969 ([DOI: 10.1109/TIT.1969.1054260](https://doi.org/10.1109/TIT.1969.1054260)).
  - David G. Cantor and Hans Zassenhaus, *"A New Algorithm for Factoring Polynomials over Finite Fields,"* Math. Comp., vol. 36, no. 154, pp. 587–592, 1981 ([DOI: 10.1090/S0025-5718-1981-0606517-5](https://doi.org/10.1090/S0025-5718-1981-0606517-5)).
  - Joachim von zur Gathen and Jürgen Gerhard, *Modern Computer Algebra* (3rd ed.), Chapter 11 (Fast Euclidean / Half-GCD), Cambridge University Press, 2013 ([DOI: 10.1017/CBO9781139856065](https://doi.org/10.1017/CBO9781139856065)).
- **Leopard-RS (API Heritage & Reference Benchmarks):**
  - Christopher A. Taylor (`catid`), [github.com/catid/leopard](https://github.com/catid/leopard).

---

## License

BSD-3-Clause — see [License.md](License.md).
