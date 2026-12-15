# Cheetah-RS — Architecture, Benchmarks & Full Evidence (`v2.1+ (Unreleased)`)

> **Navigation:** [Overview](../README.md) · [Curated Benchmark Tables](benchmark_tables.md) · [Math in 5 Minutes](../math.md) · [Full Proofs](../math_details.md) · [Implementation & 7-ISA SIMD Details](../code_details.md) · [Changelog](../CHANGELOG.md)

Cheetah encodes, decodes, verifies, locates, and atomically self-heals stripes up to **16,777,216 (`2^24`) total shards** (`1 <= K`, `K + R <= 16,777,216`) with exact Maximum Distance Separable (MDS) fault tolerance: any `K` surviving shards out of `K + R` reconstruct all lost data bit-for-bit, and any combination of `e` unknown corrupted shards plus `s` known erasures satisfying **`2e + s <= R`** is located and repaired bit-for-bit using the **exact same canonical wire format (`0` extra parity bytes)**. Built around **Subfield-Collapsed Tower-LCH** (`PhiLCH16` over `GF(2^16)` up to `65,536` shards and **Double-Subfield-Collapsed `PhiLCH32`** over `GF(2^32)` up to `16,777,216` shards), Cheetah collapses the upper stages of large-field transforms into cache-resident `GF(2^8)` and `GF(2^16)` arithmetic and dispatches automatically at runtime across **7 CPU ISAs** — **`AVX-512+GFNI` (512-bit ZMM)**, **`AVX2+GFNI` (256-bit VEX)**, **`AVX-512` (512-bit ZMM, non-GFNI)**, **`AVX2`**, **`SSSE3`**, **`ARM64/ARM32 NEON`** (`PMULL.P8` + `+sha3`-guarded `EOR3`), and portable **`Scalar`** C++20 — sustaining up to **`1,589.19 GB/s` (`1.59 TB/s`)** 1-erasure repair (`decode_1e`, `s=1`) and **`1,311.34 GB/s` (`1.31 TB/s`)** clean codeword scrub (`1,168.46 GB/s` `0e` self-heal) on `10+4` (`1 MiB`, `64T`, `shard_ec_benchmarks.csv`), **`516.43 GB/s`** multi-core encode (`256+64`, `64 KiB`, `64T`, `vs_actual_leopard.csv`; `492.21 GB/s` encode and `424.43 GB/s` 4-erasure decode on `60+4`, `64 KiB`, `64T` in `shard_ec_benchmarks.csv`), **`798.62 GB/s`** 4-loss decode in the `full_range_16m` sweep (`192+64`, `64 KiB`, `64T`), **`130.41 GB/s`** single-core encode on `full_range_16m` `continuity_s4k` (`12+4`, `4 KiB`, `1T`; `121.61 GB/s` on `64 KiB` `sweep_r75`; **`120.75 / 118.19 GB/s`** on `12+4`, `64 KiB`, `1T` and **`120.02 GB/s`** on `16+4`, `1408 B`, `1T` in `vs_actual_leopard.csv`), and **`50.02 GB/s`** 4-loss decode (`144.34 GB/s` 1-loss repair and `105.96 GB/s` encode on `16,777,152+64` `4 KiB`) at **`16.7M` shards**, with **100% pure-`(K, R)` bit-exact wire compatibility across every CPU architecture, ISA, thread count, language binding, and shard size** (certified against frozen `v2.0.0` golden wire vectors in [`tests/wire_vectors.json`](../tests/wire_vectors.json)).

### Contents

- [How Cheetah Works](#how-cheetah-works)
- [Full-Range Scaling: `N = 16 (2^4)` to `16,777,216 (2^24)` Shards](#full-range-scaling-n--16-24-to-16777216-224-shards)
  - [High-Rate Small-Loss Recovery Highlights](#high-rate-small-loss-recovery-highlights-avx-512gfni-resultscheetah_phase3_r2_highlightsjson)
  - [Deferred-Shear High-Rate & Subfield-Factored Repair Highlights](#deferred-shear-high-rate--subfield-factored-repair-highlights)
- [Shard-Level Error Detection & Self-Healing (`verify`, `locate`, `correct`)](#shard-level-error-detection--self-healing-verify-locate-correct)
- [Benchmarks vs Upstream Leopard (v1 & v2) and Intel ISA-L (`N <= 65,536`)](#benchmarks-vs-upstream-leopard-v1--v2-and-intel-isa-l-n--65536)
- [Small-Codeword Benchmarks (`N <= 256`) & Where Leopard 2 or ISA-L Is Faster](#small-codeword-benchmarks-n--256--where-leopard-2-or-isa-l-is-faster)
  - [Where Leopard 2 or Intel ISA-L Is Faster](#where-leopard-2-or-intel-isa-l-is-faster)
- [Supported CPUs & Runtime Dispatch](#supported-cpus--runtime-dispatch)
- [Credits & References](#credits--references)

---

## How Cheetah Works

Cheetah's performance comes from **architecture-agnostic finite-field algebra and cache-hierarchy blocking**, reducing large-field (`GF(2^16)` and `GF(2^32)`) Reed–Solomon transforms into `GF(2^8)` arithmetic and cache-resident sub-transforms:

- **Double-Subfield-Collapsed `PhiLCH32` (`N = 65,537 .. 16,777,216`):** Representing `GF(2^32)` as a quartic Artin–Schreier tower `GF(2^8)[u][v]` with a unit-normalized Frobenius-aligned tower basis (built from the byte Cantor chain) collapses **`16` upper stages** (top `8` pure 1-byte `GF(2^8)` stages + middle `8` pure 2-byte `GF(2^16)` stages, leaving `n - 16 <= 8` cache-local bottom `GF(2^32)` stages), pairing subfield-factored `GF(2^32)` residual recovery (collapsing `p < 65,536` weights into decoupled `GF(2^16)` arithmetic at `6` vs `9` byte multiplies per 4 bytes), cooperative multi-stage strided L2 staging tiles, direct 128 B / staged non-temporal egress, a zero-log-table subproduct-tree general erasure locator, unified reduced-quotient High-Rate few-loss repair, and zero-spillover barycentric data-loss repair all the way to **`16.7M` (`2^24`) shards**.
- **Subfield-Collapsed Quadratic Tower-LCH (`PhiLCH16`, `N = 257 .. 65,536`):** Representing `GF(2^16)` as an Artin–Schreier quadratic tower over `GF(2^8)` collapses **the top 8 of `n` transform stages (`8` of `16` at `65,536` shards)** into plane-decoupled `GF(2^8)` butterflies (fused up to Radix-8), paired with `O(N log R)` / `O(N log K)` block transforms, unified reduced-quotient & cropped shifted bulk inverse transforms (`O(K(1 + log q))` small-loss recovery), spillover-aware Block-0 encoding without full-codeword fallback, a 4-branch coset-partitioned locator (featuring the Tang–Han–Chen `O(N_par log B)` polynomial bridge for `E <= 512` and vectorized `O(N_par log N_par)` FWHT fallback), strict-L3 (`N * S > L3`) 64 B NT egress (direct ZMM on `AVX-512+GFNI`, L1-staged YMM on `AVX2+GFNI`), 1-pass streaming barycentric repair (`E_d <= 16` losses), and single-block coset recovery.
- **Small-Codeword Engines (`N <= 256`):** Dispatches to Direct Cauchy Matrix / RAID-5 / RAID-6 fastpaths for low parity (`R <= 4` or `K <= 4`), and Native `GF(2^8)` Pruned LCH-FFT (with 64 B NT egress at `N * S >= L3` and `E_d <= 12` streaming barycentric repair) otherwise.

![Cheetah v2.1+ (Unreleased) Architecture: Pure-(K, R) Wire-Invariant Dispatch up to 16.7M Shards & Subfield-Collapsed Pipelines](charts/cheetah_architecture.png)

### Why Cheetah Is Faster Than Leopard's LCH-FFT (in Simple Terms)

1. **The bottleneck in Leopard's `GF(2^16)` LCH-FFT (`FF16`):** Classic 16-bit LCH-FFT hits a hard algebraic ceiling at `N = 65,536 (2^16)` shards, and above `256` shards its butterflies perform general 16-bit finite-field multiplies (~4× the work of an 8-bit multiply). On large `1–4 GiB` stripes—especially during multi-pass erasure decoding or large-`m` blocks—the active working set exceeds CPU L3 cache and causes heavy DRAM traffic across 64 cores.
2. **How Subfield-Collapsed Tower-LCH (`PhiLCH16` & `PhiLCH32`) beats it:** Cheetah represents `GF(2^16)` as a 2-byte quadratic tower (`PhiLCH16`) and `GF(2^32)` as a 4-byte quartic tower (`PhiLCH32`) over `GF(2^8)` using a unit-normalized Frobenius-aligned tower basis (built from the byte Cantor chain): **`PhiLCH16` collapses the top 8 of `n` stages (`8` of `16` at `65,536` shards) into pure 8-bit `GF(2^8)` multiplies**, while **`PhiLCH32` collapses 16 upper stages into subfields (top `8` pure `GF(2^8)` + middle `8` pure `GF(2^16)`, leaving at most `8` bottom `GF(2^32)` stages)**. On `1–4 GiB` archival DRAM stripes (`S = 64 KiB`, `64T`, `AVX-512+GFNI`), `PhiLCH16` pairs L2/L3 live-set tiling, its 4-branch coset-partitioned locator (with Tang–Han–Chen polynomial bridge), unified reduced-quotient cropped transforms, 1-pass streaming barycentric repair (`E_d <= 16` losses), and single-block coset repair to deliver **`6.12×–9.98×` faster encode** and **`6.50×–13.40×` faster max-data decode** than Leopard 2 GFNI across the `r = 0.75` archival workloads (up to **`28.67×`** faster decode vs Leopard v1 on `24,672+8,224` archival and **`14.64×`** vs Leo2-GFNI / **`31.32×`** vs Leo1 on `scaling_a` `24,672+8,224`, plus **`13.71×` encode** / **`6.20×` decode vs Leopard 2 GFNI** — **`18.24× / 39.64×` vs Leopard v1** — on `50%`-rate `16,448+16,448`), while `PhiLCH32` scales cleanly 256× past the `2^16` ceiling to **`16.7M` (`2^24`) shards**.
3. **How Cache-Hierarchy Blocking, 512-bit ZMM Leaves & 7-ISA Portable SIMD Beat Classic LCH Across Every CPU:** On DRAM-bound stripes, native `PhiLCH16` (strictly above active L3, `N * S > L3`) and `Regime 1` (`N * S >= L3`) flush **64 B `VMOVNTDQ` non-temporal egress bursts** (direct 64 B ZMM stores on `AVX-512+GFNI` and L1-staged paired 32 B YMM bursts on `AVX2+GFNI`, eliminating RFO traffic), while `PhiLCH32` combines direct 128 B non-temporal egress with **cooperative multi-stage strided L2 staging tiles**. On `AVX-512+GFNI` hosts (Zen 4/5, Intel Ice Lake / Tiger Lake / Sapphire Rapids+), 5 isolated pure-POD 512-bit leaf TUs use 32 ZMM registers, `VPTERNLOGD`, and 2-packet `vshufi64x2` planar transposes (in the `1T` `results/cheetah_isa_sweep.csv` sweep, beating 256-bit `AVX2+GFNI` by `+79%` on `10+4 1408 B` and `+96%` on `16+4 64 KiB` Direct encode, `+45%` on `192+64 4 KiB` `GF8-LCH` encode, `+15%` on `3,072+1,024 4 KiB` `PhiLCH16` `1e` repair, and `+34%` on `98,304+32,768 4 KiB` `PhiLCH32` encode & `1e` repair), while direct-call dual instantiation keeps all 7 lower-tier `SSSE3`, `AVX2`, and VEX `AVX2+GFNI` leaves untouched. On `AVX-512` CPUs without GFNI, the plain **`CHEETAH_ISA_AVX512 = 7`** split-nibble ZMM backend delivers **`1.17×–2.26×`** higher encode throughput (`1.17×–1.86×` on `1e` Shard-EC) over `AVX2` across the `1T` `results/cheetah_isa_sweep.csv` sweep. Across ARM64/portable CPUs, register-fused 4-row Radix-4 butterflies and **ARM64 baseline `PMULL.P8` deferred `0x11B` reduction + `+sha3`-guarded `EOR3`** deliver high throughput with zero vector register spills.

For a 5-minute mathematical overview, read **[math.md](../math.md)** (complete step-by-step proofs in **[math_details.md](../math_details.md)**); for 7-ISA SIMD details, cache-blocking thresholds, workspace overlays, and the full Code-to-Math map, read **[code_details.md](../code_details.md)**.

---

## Full-Range Scaling: `N = 16 (2^4)` to `16,777,216 (2^24)` Shards

> Measured on an idle **AMD Ryzen Threadripper 9980X (64C/128T, 8 CCDs × 32 MiB L3 = 256 MiB Agg-L3)** using `CHEETAH_ENGINE_AUTO` with **`AVX-512+GFNI` (512-bit ZMM)** isolated leaf kernels, `CLOCK_MONOTONIC_RAW` median of 7 runs (5 if `>= 150 ms`, 3 if `>= 800 ms`) after warmup, and bit-exact MDS verification on burst, seeded random, and 4-loss erasure masks. All values report **Goodput** (`K·S / t_median`, SI decimal GB/s); in the plotted `r = 0.75` sweep (`S = 64 KiB` / `4 KiB` / `1 KiB` / `512 B` / `256 B`), multi-core runs execute at `64T` across all `N = 16 .. 16,777,216`. Peak verified highlights across the locked idle-host suite: **`1,589.19 GB/s` (`1.59 TB/s`)** 1-erasure decode (`decode_1e`, `s=1`) and **`1,311.34 GB/s` (`1.31 TB/s`)** clean codeword verify (`1,168.46 GB/s` `0e` self-heal) on `10+4` (`1 MiB`, `64T`, `shard_ec_benchmarks.csv`), **`516.43 GB/s`** encode on `256+64` (`64 KiB`, `64T`, `vs_actual_leopard.csv`) and **`492.21 GB/s`** encode (`762.00 GB/s` verify, `424.43 GB/s` 4-loss decode) on `60+4` (`64 KiB`, `64T`, `shard_ec_benchmarks.csv`), **`798.62 GB/s`** 4-loss decode (`192+64`, `64 KiB`, `64T`), **`361.30 GB/s`** encode / **`367.69 GB/s`** burst decode (`384+128`, `64 KiB`, `64T`), and **`571.29 GB/s`** 4-loss decode (`768+256`, `64 KiB`, `64T`) in `full_range_16m`, **`130.41 GB/s`** single-core encode on `full_range_16m` `continuity_s4k` (`12+4`, `4 KiB`, `1T`; `121.61 GB/s` on `64 KiB` `sweep_r75`; **`120.75 / 118.19 GB/s`** on `12+4`, `64 KiB`, `1T` and **`120.02 GB/s`** on `16+4`, `1408 B`, `1T` in `vs_actual_leopard.csv`), **`149.30 GB/s`** 4-loss decode on `131K` (`r = 0.96`, `4 KiB`, `64T`), and **`50.02 GB/s`** 4-loss decode at `16.7M` (`r = 0.96`, `256 B`, `64T`; `144.34 GB/s` 1-loss repair and `105.96 GB/s` encode on `16,777,152+64` `4 KiB`). Full 68-row verified dataset in [results/full_range_16m.csv](../results/full_range_16m.csv).

![Cheetah Full-Range Scaling from 16 to 16.7M Shards (64T and 1T)](charts/cheetah_full_range_16m.png)

### Beyond the `2^16` Ceiling — `131K` to `16.7M (2^24)` Highlights (`PhiLCH32`, `AVX-512+GFNI`)

| Scale (`N`) | Configuration (`K + R`, `S`, Stripe) | `1T` Enc / Burst / Rand / 4-Loss (GB/s) | `64T` Enc / Burst / Rand / 4-Loss (GB/s) | `64T` WS |
| :--- | :--- | :---: | :---: | ---: |
| **131K (`2^17`)** | `98,304 + 32,768` (`r=0.75`, `4 KiB`, `512 MiB`) | 6.26 / 6.19 / 2.57 / 20.64 | **71.72 / 64.43** / 33.94 / **114.39** | 130.2 MiB |
| **131K (`2^17`)** | `125,829 + 5,243` (`r=0.96`, `4 KiB`, `512 MiB`) | 8.52 / 7.49 / 4.77 / 19.71 | **98.96 / 70.01** / 51.94 / **149.30** | 129.4 MiB |
| **1M (`2^20`)** | `786,432 + 262,144` (`r=0.75`, `4 KiB`, `4.0 GiB`) | 3.99 / 3.92 / 0.99 / 17.23 | **31.19 / 28.65** / 6.10 / **98.58** | 274.0 MiB |
| **1M (`2^20`)** | `1,006,632 + 41,944` (`r=0.96`, `4 KiB`, `4.0 GiB`) | 5.78 / 4.54 / 2.08 / 14.49 | **77.78 / 61.06** / 33.79 / **125.60** | 139.2 MiB |
| **4M (`2^22`)** | `3,145,728 + 1,048,576` (`r=0.75`, `1 KiB`, `4.0 GiB`) | 3.65 / 3.60 / 0.82 / 11.09 | **28.12 / 24.06** / 4.97 / **77.37** | 344.0 MiB |
| **4M (`2^22`)** | `4,026,531 + 167,773` (`r=0.96`, `512 B`, `2.0 GiB`) | 4.16 / 3.32 / 1.56 / 11.29 | **21.62 / 17.49** / 9.87 / **68.11** | 301.0 MiB |
| **8M (`2^23`)** | `6,291,456 + 2,097,152` (`r=0.75`, `512 B`, `4.0 GiB`) | 3.42 / 3.38 / 0.75 / 8.86 | **18.88 / 16.90** / 4.28 / **59.91** | 688.0 MiB |
| **16.7M (`2^24`)** | `12,582,912 + 4,194,304` (`r=0.75`, `256 B`, `4.0 GiB`) | 3.16 / 3.09 / 0.72 / 5.64 | **17.44 / 13.98** / 3.43 / **40.83** | 1,344.0 MiB |
| **16.7M (`2^24`)** | `16,106,127 + 671,089` (`r=0.96`, `256 B`, `4.0 GiB`) | 3.52 / 3.25 / 1.31 / 7.12 | **18.14 / 15.63** / 5.41 / **50.02** | 452.0 MiB |
| **16.7M (`2^24`)** | `16,777,152 + 64` (low-`R`, `64 B`, `1.0 GiB`) | 8.03 / 4.21 / 4.13 / 2.12 | **27.11 / 1.82** / 1.81 / **14.76** | 145.3 MiB |

### High-Rate Small-Loss Recovery Highlights (`AVX-512+GFNI`, `results/cheetah_phase3_r2_highlights.json`)

Combining the unified reduced-quotient locator, cropped shifted bulk inverse transform (`O(K(1 + log q))`), and subfield-factored `GF(2^32)` residual recovery keeps single- and few-shard erasure rebuilds near memory speed even on ultra-wide `10K..66K` stripes:

| Shape (`K + R`, `S`, Threads) | `E_d = 1` (GB/s) | `E_d = 4` (GB/s) | `E_d = 8` (GB/s) | `E_d = 16` (GB/s) | `E_d = 32` (GB/s) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `10,000 + 1,000` (`4 KiB`, `1T`) | **40.95** | **15.71** | 10.91 | 7.64 | 14.11 |
| `65,537 + 1,000` (`4 KiB`, `1T`) | **39.36** | **27.40** | 18.62 | 16.07 | 17.32 |
| `65,537 + 1,000` (`4 KiB`, `8T`) | **227.65** | **159.19** | 71.78 | 69.45 | — |

### Deferred-Shear High-Rate & Subfield-Factored Repair Highlights

Sourced verbatim from `results/cheetah_next_wave_highlights.csv` and `results/cheetah_next_wave_highlights.json` (`148/148` verified, GCC 13.3 `-O3 -DNDEBUG`, Hooks-OFF, `1T = CPU 8`, `8T = CCD1 CPUs 8..15`; `+0 B` workspace, `0` wire/ABI changes). Deferred-shear encode runs on **`1T` `AVX-512+GFNI`** (`SingleThread`, `M == T`, `T in {4..64}`: `10,000+4`, `65,537+16`), while `8T` columns use multi-threaded HighRate encode, `1T` `AVX-512` / `AVX2` columns are non-deferred portable/fallback comparison baselines, and `10,000+1,000` / `65,537+1,000` (`T = 1,024`, `M != T`) are standard HighRate control rows. Deferred-shear cropped IFFT runs on **GFNI** (`1T`/`8T` `AVX-512+GFNI`) for `q in {4..64}` (`e in {16, 64}`), while `e = 256` (`q = 256`) and non-GFNI `1T` `AVX-512` / `AVX2` columns are non-deferred cropped IFFT baselines:

| Mechanism & Path | Shape (`K+R`, `S`) | `1T` `AVX-512+GFNI` (GB/s) | `8T` `AVX-512+GFNI` (GB/s) | `1T` `AVX-512` / `AVX2` (GB/s) | Key Result |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Deferred-Shear Encode** (`GF16`, `1T` GFNI) | `10,000+4` (`4 KiB` / `64 KiB`) | **24.38** / **22.35** | **68.39** / **49.41** *(MT HighRate)* | 20.81 / 18.28 (`4 KiB`, non-deferred) | HighRate control `10K+1K` (`4 KiB`, `T=1,024`): **11.22** (`1T`) / **42.87** (`8T`) |
| **Deferred-Shear Encode** (`GF32`, `1T` GFNI) | `65,537+16` (`4 KiB` / `64 KiB`) | **21.35** / **20.84** | **44.77** / **51.70** *(MT HighRate)* | 11.21 / 10.69 (`4 KiB`, non-deferred) | HighRate control `65K+1K` (`4 KiB`, `T=1,024`): **12.50** (`1T`) / **36.40** (`8T`) |
| **Deferred-Shear Cropped IFFT** (`GF16`, GFNI) | `10,000+1,000` (`e=16`, `4 KiB` / `64 KiB`) | **19.17** / **19.78** | **67.53** / **42.31** | 5.42 / 4.04 (`4 KiB`, non-deferred) | `2.14 ms` (`1T`) / `0.607 ms` (`8T`); `PreparedRepairPlan` (`0 B` WS): **8.81 / 50.27** |
| **Deferred-Shear Cropped IFFT** (`GF32`, GFNI) | `65,537+1,000` (`e=16`, `4 KiB`) | **19.59** (`13.71 ms`) | **45.45** (`5.91 ms`) | 12.76 / 10.68 *(non-deferred)* | `e=64`: **17.08** (`1T`) / **46.53** (`8T`) |
| **Shard-EC Tier 0.75** (`e=2/3/4` cor) | `192+64` (`4 KiB`) | **20.30 / 19.02 / 17.93** | **46.25 / 39.86 / 34.62** | 14.79..13.21 / 10.25..8.98 | `64 KiB 8T`: **51.54 / 45.19 / 41.27**; mix `e=2,s=2` **18.62**, `e=3,s=2` **17.65** (`1T`) |
| **Toom-2.5 `PreparedRepairPlan`** (`SubfieldBary`) | `65,537+1,000` (`4 KiB`, `e=8 / 16`) | **11.79** / **7.78** | **46.32** / **39.61** | 6.34..4.23 / 4.87..3.00 | `0 B` `1T` WS; `70K+1K`: **12.11** (`e=8`) / **7.74** (`e=16`) |
| **Toom-2.5 `PreparedRepairPlan`** (`Dense` / `Dual`) | `4,096+48` / `4,096+64` (`4 KiB`, `e=8`) | **22.80** / **21.84** | **152.49** / **148.74** | 9.11 / 6.47..6.67 | `0 B` `1T` WS (`0.110 ms` `Dense` / `0.113 ms` `Dual` `8T`); `e=16`: **11.64 / 87.45** (`Dense`), **11.32 / 80.76** (`Dual`) |
| **Transposed Product-Tree `U^T`** (`lch32`) | `65,537+1,000` (`4 KiB`, `e=512 / 1,000`) | **11.81** / **10.47** | **35.27** / **27.04** | 6.89..6.24 / 5.90..5.34 | Eliminates bulk derivative FFTs (`+0 B` WS) |
| **Transposed `U^T` Forney** (`shard_ec`, `Loc/Cor`) | `65,537+1,000` (`4 KiB`, `e=64 / 256 / 500`) | **11.98/11.54**, **10.80/10.02**, **9.74/8.55** | **31.74/28.88**, **25.59/22.60**, **21.72/17.64** | — | Exact `e = R/2 = 500` self-healing at **17.64 GB/s** (`8T`) |

See [benchmark_tables.md](benchmark_tables.md) for curated summary tables covering deferred-shear & subfield-factored repair, the power-of-2 sweep (`N = 2^4 .. 2^24`), additional `64 B` / `192 B` / `64 KiB` small-loss rows, and the non-GFNI `AVX2` portability spot-check ([results/stage3_avx2_nogfni.csv](../results/stage3_avx2_nogfni.csv)) up to `16.7M` (`10.25` enc / `9.17` burst dec / `35.55 GB/s` 4-loss dec at `2^24` on `64T`, `82.07 / 72.45 / 76.65 GB/s` on `16+4 64 KiB 64T`, and `4.84 GB/s` `1T` 4-loss on `3.1M+1M 1 KiB`); complete raw datasets live in `results/*.{csv,json}`.

---

## Shard-Level Error Detection & Self-Healing (`verify`, `locate`, `correct`)

In real storage clusters, cold archives, and noisy networks, shards don't always disappear cleanly (`NULL` erasures) — drives and links also deliver **silently corrupted shards** (bit-rot) with unknown locations. Cheetah detects silent corruption and heals corrupted + erased shards **directly over its existing canonical wire format (`0` extra parity bytes, `N = 2 .. 16,777,216`, all 7 CPU ISAs)** with zero hot-path heap allocations:

- **`verify` (`cheetah_plan_verify` / `Codec::verify`):** Fused, single-pass codeword-membership scrub across **every** Cheetah engine (`AUTO`, `DIRECT`, `GF256_LCH`, and `TOWER_LCH`), comparing computed parity against `recovery_data[]` with **zero** external syndrome matrix (via L1-resident stack parity tiles on native and portable `DIRECT` `GF(2^8)` / `GF(2^16)`, and directly against the in-place transform workspace slab or small stack post-transform tile on LCH paths, reduced in SIMD registers on GFNI/AVX-512/AVX2/NEON or scalar XOR on Scalar) with early-exit on first mismatch and **`0 B` C-API verify workspace** on all `DIRECT` `GF(2^8)` codecs, `DIRECT` `GF(2^16)` (`K <= 1024`), `PortableDirect*`, and every `R = 1` RAID-5 configuration across all 7 ISAs (native `DIRECT` `GF(2^16)` with `K > 1024` and `R > 1` requires `K` pointer slots in workspace — e.g., `16 KiB` at `2048+2` on 64-bit targets; C++20 typed-range factories separately reserve pointer-staging storage).
- **`locate` (`cheetah_plan_locate` / `Codec::locate`):** Pure read-only (`const void* const*`) error-and-erasure locator returning exact sorted corrupted shard indices in `[0, K + R)` without modifying any caller shard buffer (safe on `PROT_READ` / `mmap` shard buffers; writes only to caller-supplied workspace and the optional `CheetahErrorReport` / `error_indices[]`).
- **`correct` (`cheetah_plan_correct` / `Codec::correct`):** Atomic **Verify-Then-Commit** self-healer that locates and repairs unknown corrupted shards in-place (and recovers known `NULL` erasures into `recovered_*`) in one call across **every Cheetah engine** (`AUTO`, `DIRECT`, `GF256_LCH`, `TOWER_LCH` `PhiLCH16` & `PhiLCH32` up to `N = 16,777,216`).

### Honest Bounded-Distance MDS Contract

- **Exact deterministic recovery inside radius (`2e + s <= R`):** Because every Cheetah code is exact MDS (`d_min = R + 1`), any combination of `e` unknown corrupted shards and `s` known `NULL` erasures satisfying **`2e + s <= R`** lies in a unique Hamming ball and is located and repaired bit-for-bit across all `S` bytes — even against seed-aware adversarial bit-flips (certified by full-stripe residual verification + deterministic first-nonzero-lane fallback).
- **Outside-radius behavior (`2e + s > R`):** When `s > R` known shards are erased, `locate` and `correct` immediately return `CHEETAH_NEED_MORE_DATA` before decoding. When `s <= R` and `2e + s > R`, bounded-distance decoding either detects no codeword within radius `floor((R - s) / 2)` and returns `CHEETAH_UNCORRECTABLE`, or converges to a different valid codeword if one happens to lie within radius `floor((R - s) / 2)` (see the explicit `1 + 2` counterexample in [math_details.md §5.1](math/06-shard-ec-syndromes.md#51-bounded-distance-mds-decoding-contract-d_min--r--1)).
- **Strict Verify-Then-Commit atomicity:** Provided caller inputs remain stable and all writable shard/recovery buffers, `out_report`, `error_indices`, and `workspace` are mutually non-overlapping and disjoint from every readable shard buffer (including read-only parity under `DATA_ONLY`), pointer array, and `CheetahPlan` (`include/cheetah.h`), Cheetah enforces pre-commit writable overlap validation and preflights Mode-2 replay so that on `CHEETAH_UNCORRECTABLE`, `CHEETAH_NEED_MORE_DATA`, or any argument/alignment/workspace error — and whenever the `CHEETAH_CORRECT_LOCATE_ONLY` input flag is passed — **zero bytes** of any caller shard or recovery-destination buffer are modified (the optional `CheetahErrorReport` still records `(num_errors = 0, num_erasures = s, flags_out = 0)` on `CHEETAH_NEED_MORE_DATA` / `CHEETAH_UNCORRECTABLE`, or up to `max_locations` sorted error indices on successful locate). Under `CHEETAH_CORRECT_DATA_ONLY`, surviving parity buffers are strictly read-only.
- **Universal engine scope:** `encode` and `decode` (including `R = 0`) work uniformly across **all** Cheetah engines (`AUTO`, `DIRECT`, `GF256_LCH`, `TOWER_LCH`); `verify`, `locate`, and `correct` cover every engine for `R >= 1` (`N = 2 .. 16,777,216`), while `R = 0` returns `CHEETAH_UNSUPPORTED` on `verify` or intact `locate`/`correct` (and `CHEETAH_NEED_MORE_DATA` on `locate`/`correct` when any original shard is `NULL`).

![Cheetah Shard-Level Error Detection & Self-Healing Throughput & Overhead](charts/cheetah_shard_ec.png)

### Verified Idle-Host Shard-EC Performance (`N = 14 .. 16,777,216`, `AVX-512+GFNI`, GB/s)

> Measured on an idle **AMD Ryzen Threadripper 9980X (64C/128T)** (GCC 13.3 `-O3`, 512-bit `AVX-512+GFNI` ZMM leaves, `CLOCK_MONOTONIC_RAW` median of 3–31 runs, every call verified bit-exact). Complete 490-row dataset (including `decode_1e`, `decode_re`, `verify_fail`, and non-GFNI `AVX2` spot-checks) in [results/shard_ec_benchmarks.csv](../results/shard_ec_benchmarks.csv), with curated summary tables in [benchmark_tables.md](benchmark_tables.md).

| Shape (`K + R`, `S`, Orig. Data) | Engine | `1T` Enc / Ver / `1e` Cor (GB/s) | `64T` Enc / Ver / `0e` Cor (GB/s) | `64T` `1e` / Mix (`e=3,s=2` unless noted) / Large-`e` Cor (GB/s) | `64T` Ver / Cor WS |
| :--- | :--- | :---: | :---: | :---: | ---: |
| `10+4` (`64 KiB`, `640 KiB`) | `DIRECT` | 47.60 / **61.08** / 42.00 | 117.31 / **345.74** / **232.81** | **57.76** (`190.94` loc) / 69.53 (`e=1,s=2`) / — | **0 B** / 273.5 KiB |
| `10+4` (`1 MiB`, `10 MiB`) | `DIRECT` | 43.48 / **62.77** / 34.14 | 222.81 / **1,311.34** / **1,168.46** | 43.91 (`59.04` loc; **`1,589.19`** `1e` dec) / 44.20 (`e=1,s=2`) / — | **0 B** / 4.0 MiB |
| `60+4` (`64 KiB`, `3.8 MiB`) | `DIRECT` | 78.21 / **75.78** / 77.27 | **492.21** / **762.00** / **698.68** | **132.51** (`174.01` loc) / **115.89** (`e=1,s=2`) / — | **0 B** / 274.6 KiB |
| `192+64` (`64 KiB`, `12 MiB`) | `GF256_LCH` | 25.29 / **28.53** / 23.38 | 257.46 / **534.00** / **511.98** | 41.25 / 23.08 / 7.77 (`e=20`) | 8.0 MiB / 12.0 MiB |
| `200+50` (`64 KiB`, `12.5 MiB`) | `GF256_LCH` | 30.24 / **28.86** / 23.80 | **402.42** / **550.95** / **531.58** | **60.14** (`110.85` loc) / 29.79 / **26.02** (`e=16`) | 8.0 MiB / 11.1 MiB |
| `12,288+4,096` (`4 KiB`, `48 MiB`) | `TOWER_LCH` | 9.92 / **9.08** / 7.30 | **219.55** / **240.23** / **103.55** | **94.60** (`99.24` loc) / **85.22** / 28.62 (`e=100`), 16.92 (`e=300`) | 32.2 MiB / 48.3 MiB |
| `43,690+21,846` (`4 KiB`, `171 MiB`) | `TOWER_LCH` | 2.99 / **2.52** / 1.40 | 24.31 / **26.94** / **25.29** | 6.54 / 8.97 / 3.75 (`e=100`), 3.53 (`e=300`) | 256.9 MiB / 256.9 MiB |
| `98,304+32,768` (`4 KiB`, `384 MiB`) | `TOWER_LCH` | 6.30 / **5.82** / 3.42 | 65.29 / **67.18** / **66.25** | 18.99 / 25.29 / 13.93 (`e=100`), 12.40 (`e=300`) | 129.1 MiB / 194.6 MiB |
| `524,288+524,288` (`4 KiB`, `2 GiB`) | `TOWER_LCH` | 2.75 / **1.64** / 1.56 | 28.96 / **22.22** / **19.18** | 11.01 / 4.17 / 10.11 (`e=100`) | 274.0 MiB / 274.0 MiB |
| `4,194,248+56` (`4 KiB`, `16 GiB`) | `TOWER_LCH` | 15.79 / **15.45** / 15.31 | 79.67 / **80.00** / **78.09** | **76.59** / **73.01** / **67.86** (`e=16`) | 4.3 MiB / 4.8 MiB |
| `16,777,152+64` (`4 KiB`, `64 GiB`) | `TOWER_LCH` | 20.07 / **15.20** / 15.07 | **105.96** / **74.19** / **72.57** | **71.90** (`144.34` `1e` dec) / **69.67** / **63.04** (`e=16`) | 5.3 MiB / 6.5 MiB |

### Multi-Error Root-Finding Scaling (`e = 1 .. 128`, `results/cheetah_phase3_r2_highlights.json`)

Multi-core Tier-0.5 `e = 1` healing lifts `10+4` (`64 KiB`, `64T`) to **`190.94 GB/s` locate / `57.76 GB/s` correct** in [results/shard_ec_benchmarks.csv](../results/shard_ec_benchmarks.csv) (`103.06 / 116.24 GB/s` in `results/cheetah_phase3_r2_highlights.json`), while the closed-form characteristic-2 degree-3/4 solvers and deterministic Coordinate-Bit Subspace-GCD + `GF(2^32)/GF(2^16)` Subfield-GCD root finders (`+0 B` workspace) sustain high locate and self-heal throughput all the way to `e = 128` (`Locate / Correct` Goodput GB/s):

| Shape (`K + R`, `S`, Threads) | `e = 1` (GB/s) | `e = 3` (GB/s) | `e = 4` (GB/s) | `e = 16` (GB/s) | `e = 64` (GB/s) | `e = 128` (GB/s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `10,000+1,000` (`4 KiB`, `1T`) | **11.48 / 11.56** | 11.30 / 11.32 | 11.16 / 11.06 | 9.56 / 8.88 | 10.24 / 6.94 | **9.91 / 6.80** |
| `65,537+1,000` (`256 B`, `1T`) | **11.64 / 10.88** | 9.95 / 9.43 | 9.73 / 9.18 | 6.75 / 6.45 | 7.43 / 5.53 | **5.11 / 3.81** |
| `65,537+1,000` (`4 KiB`, `64T`) | **112.74 / 105.68** | 105.56 / 98.46 | 104.43 / 96.85 | 91.13 / 85.59 | 63.98 / 26.88 | **51.30 / 19.92** |

> **Mathematical derivations & implementation:** For complete proofs of Syndrome-Only Equivalence (`H_P * Syn = H * E`), exact GRS dual descriptors, zero-multiply Cantor-to-Monomial conversion, Adaptive Prefix-BM / Prefix-HGCD / Half-GCD key-equation solvers, unit-constant `(1+zA)(1+zB)` gamma trees, closed-form characteristic-2 degree-3/4 solvers, deterministic Coordinate-Bit Subspace-GCD & `GF(2^32)/GF(2^16)` Subfield-GCD root finders, basis-escape Cantor–Zassenhaus fallback, and the High-Rate Zero-Tail Degree Theorem, read **[math_details.md §5](math/06-shard-ec-syndromes.md#5-shard-level-errors-and-erasures-grs-duals-syndrome-only-equivalence--fast-syndrome-extraction)** and **[math_details.md §6](math/07-shard-ec-solvers-and-repair.md#6-native-packet-projection-adaptive-key-equation-solvers--2-phase-syndrome-domain-repair)**; for workspace overlays, tiling, and repair-path implementation details, see **[code_details.md §5](../code_details.md#5-shard-ec-execution-engine-workspace-overlays--repair-paths)**.

---

## Benchmarks vs Upstream Leopard (v1 & v2) and Intel ISA-L (`N <= 65,536`)

> Measured apples-to-apples on an idle **AMD Ryzen Threadripper 9980X (64C/128T, 8 CCDs × 32 MiB L3 = 256 MiB Agg-L3)** using identical 64B-aligned buffers, `CLOCK_MONOTONIC_RAW` median of 3–9 runs (`>= 15` repeats for short unbatched calls) after warmup, and mandatory 5-pattern exact MDS verification before accepting every measurement. Primary timed decode measures shuffled max-data-erasure (`E_d = M`); secondary timed decode measures a seeded uniform random mask. All values report **Goodput** (`K·S / t_median`, SI decimal GB/s). Cheetah `AUTO` runs **512-bit `AVX-512+GFNI` (32 ZMMs)** in isolated leaf TUs (while 128-bit `SSSE3` and 256-bit `AVX2` / `AVX2+GFNI` leaves remain untouched at `-mno-avx512*` with 0 EVEX). In [results/vs_actual_leopard.csv](../results/vs_actual_leopard.csv) (1,206 rows), 100% (`282/282`) of `cheetah_auto` and `cheetah_tower` rows were refreshed on the idle 9980X alongside preserved verified `leopard*`/`isal*` reference rows; curated summary tables are in [benchmark_tables.md](benchmark_tables.md).

*(Click any chart to open the full-resolution, near-square 300-DPI PNG.)*

### Multi-Core (`64T`, `S = 64 KiB`, `N = 512..65,536`, L3 → 1–4 GiB DRAM)

| Part A — Encode & Max-Data Erasure Decode | Part B — Seeded Uniform Random Decode |
| :---: | :---: |
| ![64-Core Large-Code Encode & Max-Data Erasure Decode](charts/headline_large_mt_a_enc_dec.png) | ![64-Core Large-Code Seeded Random Erasure Decode](charts/headline_large_mt_b_random_dec.png) |

### Single-Core (`1T`, `N = 512..65,536`, Rate 0.75)

| Part A — `S = 4 KiB` Shards | Part B — `S = 64 KiB` Shards |
| :---: | :---: |
| ![Single-Core Large-Code Scaling S=4 KiB](charts/headline_large_1t_a_4k.png) | ![Single-Core Large-Code Scaling S=64 KiB](charts/headline_large_1t_b_64k.png) |

### Large Production Workloads (`256 < N <= 65,536`, 64 Cores)

| Part A — Cold-DRAM Object Storage (`Ceph` / `S3`) | Part B — 1–4 GiB Archival & AI Checkpoints |
| :---: | :---: |
| ![Large Object Storage Cold-DRAM Workloads](charts/headline_large_workloads_a_storage.png) | ![Huge 1-4 GiB Archival & AI Checkpoints](charts/headline_large_workloads_b_archival.png) |

### Highlights — Multi-Core (64C/128T) Scaling (`S = 64 KiB`, Rate `K/N = 0.75`, `Enc / Dec` GB/s)

| `N` | `K` | Tier | Cheetah AUTO (`AVX-512+GFNI`) | Leopard v1 (AVX2) | Leopard 2 (AVX2) | Leopard 2 (256b GFNI) | Leopard 2 (AVX-512VL) | Cheetah vs Leo2-GFNI |
| ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 512 | 384 | L3-CCD | **269.04 / 145.10** | 49.90 / 17.45 | 32.47 / 63.61 | 51.48 / 77.51 | 32.09 / 67.44 | **5.23x / 1.87x** |
| 1,024 | 768 | L3-Agg | **284.08 / 128.42** | 25.81 / 15.74 | 26.90 / 61.10 | 68.16 / 79.11 | 23.01 / 67.10 | **4.17x / 1.62x** |
| 2,048 | 1,536 | L3-Agg | **330.54 / 189.32** | 25.84 / 18.72 | 25.76 / 52.74 | 32.11 / 72.23 | 25.98 / 57.56 | **10.29x / 2.62x** |
| 4,096 | 3,072 | L3-Agg | **264.35 / 119.02** | 29.33 / 10.77 | 27.68 / 37.47 | 34.00 / 43.55 | 24.97 / 38.31 | **7.78x / 2.73x** |
| 8,192 | 6,144 | DRAM | **112.53 / 61.60** | 23.84 / 4.52 | 26.13 / 12.36 | 31.01 / 25.85 | 24.66 / 21.78 | **3.63x / 2.38x** |
| 16,384 | 12,288 | 1 GiB DRAM | **101.06 / 76.55** | 14.26 / 2.77 | 13.93 / 10.86 | 16.52 / 11.72 | 12.03 / 10.61 | **6.12x / 6.53x** |
| 32,640 | 24,480 | 2 GiB DRAM | **74.67 / 52.57** | 7.44 / 2.35 | 7.39 / 5.60 | 8.65 / 5.46 | 6.97 / 5.48 | **8.63x / 9.63x** |
| 32,768 | 24,576 | 2 GiB DRAM | **72.66 / 62.82** | 7.15 / 2.37 | 7.46 / 5.58 | 8.69 / 6.02 | 7.44 / 5.71 | **8.36x / 10.44x** |
| 32,896 | 24,672 | 2 GiB DRAM | **65.28 / 46.36** | 5.00 / 1.48 | 4.76 / 2.92 | 6.28 / 3.17 | 5.84 / 3.20 | **10.39x / 14.64x** |
| 49,152 | 36,864 | 3 GiB DRAM | **59.97 / 38.69** | 5.02 / 1.85 | 5.12 / 3.65 | 6.33 / 3.92 | 5.66 / 3.83 | **9.48x / 9.87x** |
| 65,536 | 49,152 | 4 GiB DRAM | **58.78 / 41.18** | 5.42 / 2.15 | 5.42 / 4.36 | 6.72 / 4.70 | 6.17 / 4.67 | **8.75x / 8.75x** |

On the dedicated `1–4 GiB` Archival / AI Checkpoint workload suite (`64T`, `S = 64 KiB`), Cheetah sustains **`101.18 / 76.13 GB/s`** at 1 GiB (`6.12× / 6.50×` vs Leo2-GFNI), **`62.68 / 42.43 GB/s`** on `24,672+8,224` (`9.98× / 13.40×` vs Leo2-GFNI; **`28.67×`** decode vs Leo1), and **`42.50 / 38.85 GB/s`** on `50%`-rate `16,448+16,448` (`13.71× / 6.20×` vs Leo2-GFNI; **`18.24× / 39.64×`** vs Leo1). On the Cold-DRAM Multi-Core Distributed Object Storage suite (`10+4` through `4,096+1,024`, `64 KiB`–`1 MiB`, `>= 512 MiB` rotating slab), Cheetah sweeps **all 11/11** workloads (`87.27–146.13 GB/s` encode, `1.56×–3.04×` vs Leo2-GFNI; `78.68–196.90 GB/s` decode, `1.61×–3.72×` vs Leo2-GFNI). See [benchmark_tables.md](benchmark_tables.md) for curated summary tables covering single-core (`1T` `4 KiB` & `64 KiB`), Packet/QUIC FEC, Distributed Object Storage (`Ceph`/`S3`), 50%-rate archival, 6-ISA x86-64 portability, deferred-shear & subfield-factored repair highlights, and `16..16.7M` full-range scaling (complete datasets live in `results/*.{csv,json}`).

---

## Small-Codeword Benchmarks (`N <= 256`) & Where Leopard 2 or ISA-L Is Faster

Cheetah's primary engineering focus is large-codeword (`N > 256` up to `16.7M`), multi-core, and DRAM-resident Reed–Solomon erasure coding. For complete transparency, the small-codeword (`N <= 256`) benchmarks against upstream Leopard v1/v2 and Intel ISA-L v2.31 are separated below:

![Single-Core Small-Codeword Scaling vs Leopard & ISA-L (N <= 256)](charts/small_1t_vs_leopard.png)
![Small Realistic Workloads vs Leopard & ISA-L (Packet/QUIC FEC & Small Object Storage)](charts/small_workloads_vs_leopard.png)

### Where Leopard 2 or Intel ISA-L Is Faster

With the 512-bit `AVX-512+GFNI` backend, Cheetah sweeps **all 11/11** `r = 0.75` multi-core `S = 64 KiB` large-codeword scaling points (`N = 512..65,536`, `scaling_a`) across encode (`3.63×–10.39×`), max-data decode (`1.62×–14.64×`), and seeded random decode (`3.38×–18.43×`) vs Leopard 2 GFNI — and **all 20/20** across both `r = 0.75` and `r = 0.50` (`3.63×–13.68×` enc / `1.62×–14.64×` dec / `3.38×–22.69×` rand) — plus **all 11/11** cold-DRAM multi-core Distributed Object Storage points (`1.56×–3.04×` enc / `1.61×–3.72×` dec), **all 10/10** `1T` Packet/QUIC FEC points (`1.12×–2.54×` enc / `1.73×–3.97×` dec), **all 16/16** warm `1T` `S = 4 KiB` `r = 0.75` points (`N = 16..65,536`), **all 16/16** warm `1T` `S = 64 KiB` `r = 0.75` decode points (`15/16` encode), **all** `1–4 GiB` archival workloads, and **100%** of seeded random decode cells across the entire 1,206-row [results/vs_actual_leopard.csv](../results/vs_actual_leopard.csv) suite. Across all `1,206` rows in `results/vs_actual_leopard.csv`, upstream **Leopard (v1/v2)** or **Intel ISA-L** leads in only the following **8** cells (`Enc / Shuffled Max-Data Dec` GB/s):

1. **Two single-core (`1T`) encode ties within `1%–2%` (Cheetah wins decode on both):**
   - `16+4` (`S = 1 MiB`, cold-DRAM `object_storage`, `1T`): Leo2-GFNI edges encode `24.69` vs Cheetah `24.40 GB/s` (`1.01×`), while Cheetah leads shuffled max-data decode (`19.36` vs Leo2-GFNI `9.77` and ISA-L GFNI `18.08 GB/s`) and random decode (`21.72` vs `8.05` / `11.17 GB/s`).
   - `384+128` (`N = 512`, `S = 64 KiB`, warm `scaling_a`, `1T`): Leo2-GFNI edges encode `10.82` vs Cheetah `10.56 GB/s` (`1.02×`), while Cheetah wins decode `8.86` vs `4.60 GB/s` (`1.93×`) and random decode `9.07` vs `3.32 GB/s` (`2.73×`).
2. **Six warm multi-core (`MT`) small-codeword cells (`N <= 256`):**
   - `12+4` (`S = 64 KiB`, warm `scaling_a`, `MT`): Leo2-GFNI leads encode `263.06` vs Cheetah `191.61 GB/s`, while Cheetah wins decode `157.26` vs `105.41 GB/s` (`1.49×`) and random decode `175.95` vs `80.78 GB/s` (`2.18×`).
   - `16+4` (`S = 64 KiB`, warm `object_storage`, `MT`): Leo2-GFNI leads encode `313.48` vs Cheetah `235.59 GB/s`, while Cheetah wins decode `174.23` vs `122.47` (ISA-L GFNI `123.17 GB/s`) and random decode `179.46` vs `96.50` / `99.72 GB/s`.
   - `16+16` (`S = 4 KiB`, warm `scaling_a`, `MT`): ISA-L GFNI leads encode `26.77` vs Cheetah `23.89 GB/s`, while Cheetah wins decode `19.80` vs ISA-L `3.94` (`5.03×`; Leo2-AVX2 `11.95 GB/s`) and random decode `31.42` vs `7.22 GB/s`.
   - `32+8` (`S = 1408 B`, warm `packet_fec`, `MT`): Leopard v1 leads encode `63.64` vs Cheetah `57.21 GB/s` (Cheetah beats Leo2-GFNI `45.09` and ISA-L `22.80 GB/s`), while Cheetah wins decode `42.96` vs Leo2-GFNI `19.41` (`2.21×`) and random decode `45.57` vs Leo1 `11.81 GB/s`.
   - `192+64` (`S = 4 KiB`, warm `packet_fec` & `scaling_a`, `MT`): on `packet_fec`, Leo2-GFNI edges shuffled max-data decode `39.20` vs Cheetah `38.05 GB/s` (`1.03×`, while Cheetah wins encode `67.76` vs `40.83` / ISA-L `54.56 GB/s` and random decode `38.78` vs `16.48 GB/s`); on `scaling_a`, Leo2-AVX2 leads shuffled max-data decode `54.95` vs Cheetah `45.26 GB/s` (Leo2-GFNI `47.55`), while Cheetah wins encode `88.44` vs Leo2 `23.08` (`3.83×`) / ISA-L `64.50 GB/s` and random decode `43.44` vs `17.81 GB/s` (`2.44×`).

---

## Supported CPUs & Runtime Dispatch

Cheetah probes CPU capabilities safely at runtime inside `cheetah_init()` (via baseline `CPUID` + `OSXSAVE` + `XGETBV` on x86-64, `getauxval(AT_HWCAP)` on Linux ARM, and platform defaults on macOS/Windows ARM64) and automatically selects the fastest safe backend across **7 CPU ISAs**:

| ISA Backend | `CheetahCpuIsa` | Arithmetic Kernel | Target Hardware |
| :--- | :--- | :--- | :--- |
| **AVX-512 + GFNI** | `CHEETAH_ISA_AVX512_GFNI` (`6`) | 512-bit ZMM `vgf2p8mulb` / `vgf2p8affineqb`, `VPTERNLOGD`, 64 B `VMOVNTDQ` (5 isolated leaves) | AMD Zen 4/5, Intel Ice Lake / Tiger Lake / Rocket Lake / Sapphire Rapids+ |
| **AVX2 + GFNI** | `CHEETAH_ISA_AVX2_GFNI` (`4`) | 256-bit VEX `vgf2p8mulb` / `vgf2p8affineqb` (`-mno-avx512*`, 0 EVEX, untouched) | Intel Alder Lake / Raptor Lake (no AVX-512), VMs without AVX-512, Zen 4/5 |
| **AVX-512 (No GFNI)** | `CHEETAH_ISA_AVX512` (`7`) | 512-bit ZMM `vpshufb` split-nibble LUT over `0x11B`, 32 ZMMs (`AVX512F+DQ+BW+VL`) | Intel Skylake-X / Cascade Lake / Cooper Lake, AVX-512 hosts without GFNI |
| **AVX2 (No GFNI)** | `CHEETAH_ISA_AVX2` (`3`) | 256-bit `vpshufb` register-fused Radix-4 split-nibble LUT over `0x11B` | Intel Haswell / Broadwell / Skylake / Coffee Lake, AMD Zen 1/2/3 |
| **SSSE3** | `CHEETAH_ISA_SSSE3` (`2`) | 128-bit `pshufb` register-fused Radix-4 split-nibble LUT over `0x11B` | Intel Core 2 / Nehalem / Sandy Bridge / Ivy Bridge, older x86-64 |
| **ARM NEON** | `CHEETAH_ISA_NEON` (`5`) | ARM64 baseline `PMULL.P8` deferred `0x11B` + guarded `EOR3` + `PMULL.8H` `GF(2^16)` (`0` `+crypto` flags) / ARMv7 `vtbl2_u8` | Apple Silicon (M1–M4), AWS Graviton / Neoverse, Raspberry Pi 3/4/5, Snapdragon ARM64 |
| **Scalar C++20** | `CHEETAH_ISA_SCALAR` (`1`) | 64-bit XOR + `0x11B` byte-table lookup | RISC-V, PowerPC, s390x, LoongArch, WebAssembly, any C++20 CPU |

- **Zero 128-bit / 256-bit regression & zero-`SIGILL` compilation discipline**: all high-level C++ orchestration and STL translation units compile strictly at the platform's baseline ISA (on x86-64: baseline SSE2 via `-march=x86-64 -mno-avx -mno-avx2 -mno-avx512* -mno-gfni -mno-ssse3 -mno-sse4a -mno-bmi -mno-bmi2 -mno-popcnt`, rejecting `-msse2avx`). Both 512-bit backends (`CHEETAH_ISA_AVX512_GFNI` and `CHEETAH_ISA_AVX512`) are strictly isolated behind runtime `AVX512F+DQ+BW+VL` + `XCR0 & 0xE6 == 0xE6` gating and audited in CI by `tests/audit_isa.py` against `cheetah_isa_manifest.json` for baseline SSE2 purity (`0` post-SSE2/VEX/EVEX/BMI/GFNI instructions in baseline objects), `0` `.text` COMDATs and `0` weak functions in every SIMD leaf object, `0` `.init_array` static constructors across all library objects, exact `33/33` exported C ABI symbols, and `0` diagnostic/test-hook symbol leaks when built hooks-OFF.
- **High throughput even without GFNI**:
  - **Plain 512-bit `AVX-512` (`CHEETAH_ISA_AVX512 = 7`, no GFNI):** outperforms non-GFNI `AVX2` by **`1.17×–2.26×`** on encode (`1.17×–1.86×` on `1e` Shard-EC) across the `1T` `results/cheetah_isa_sweep.csv` sweep (`16+4 64 KiB 1T`: **`44.87`** vs `19.84 GB/s` **`2.26×`** encode, **`30.83`** vs `16.60 GB/s` **`1.86×`** `1e` Shard-EC; `192+64 4 KiB 1T`: **`21.72`** vs `12.53 GB/s` **`1.73×`**; `10+4 1408 B 1T`: **`42.37`** vs `29.40 GB/s` **`1.44×`**; `3,072+1,024 4 KiB 1T`: **`10.40`** vs `7.25 GB/s` **`1.43×`**), and in `results/cheetah_phase3_r2_highlights.json` reaches **`134.29`** vs `96.84 GB/s` (**`1.39×`**) on `3,072+1,024 4 KiB 64T` (`53.73` vs `53.19 GB/s`, `1.01×`, on `65,537+1,000 4 KiB 64T` — `1.01×–2.26×` overall; see [benchmark_tables.md](benchmark_tables.md)).
  - **Non-GFNI `AVX2` (`CHEETAH_ISA_AVX2 = 3`):** register-fused Radix-4 butterflies and subset-chunk dispatch sustain `82.07 / 72.45 / 76.65 GB/s` (enc / burst / 4-loss, `64T`) on `16+4 (64 KiB)`, `77.33 / 74.70 / 96.22 GB/s` on `3,072+1,024 (4 KiB, 64T)`, `49.06 / 38.60 / 55.73 GB/s` on `49,152+16,384 (4 KiB, 64T)`, `36.57 / 36.73 / 79.15 GB/s` (`64T`) at `131K`, `19.65 / 20.65 / 85.59 GB/s` (`64T`) at `1M`, `17.43 / 16.19 / 71.82 GB/s` (`64T`, `1T` 4-loss `4.84 GB/s`) at `4M (1 KiB)`, **`10.25 / 9.17 / 35.55 GB/s` (`64T`) at `16.7M (2^24)`**, and `145.29 GB/s` fused Shard-EC verify (`124.25 GB/s` encode, `71.66 GB/s` `1e` correct) on `12,288+4,096 (4 KiB, 64T)` (see [results/stage3_avx2_nogfni.csv](../results/stage3_avx2_nogfni.csv), [results/shard_ec_benchmarks.csv](../results/shard_ec_benchmarks.csv), and [benchmark_tables.md](benchmark_tables.md)).
- **Explicit ISA selection for testing/benchmarking**: set `opts.cpu_isa` (default `CHEETAH_ISA_AUTO`) and inspect the active backend with `cheetah_detected_isa()` / `cheetah_plan_isa(plan)` / `cheetah_isa_name(isa)`.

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

BSD-3-Clause — see [License.md](../License.md).
