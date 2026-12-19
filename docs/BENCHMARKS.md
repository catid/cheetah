# Cheetah-RS v1.2 — Architecture, Benchmarks & Full Evidence

> **Navigation:** [Overview](../README.md) · [Curated Benchmark Tables](benchmark_tables.md) · [Math in 5 Minutes](../math.md) · [Full Proofs](../math_details.md) · [Implementation & 7-ISA SIMD Details](../code_details.md) · [Changelog](../CHANGELOG.md)

Cheetah encodes, decodes, verifies, locates, and atomically self-heals stripes up to **16,777,216 (`2^24`) total shards** (`1 <= K`, `K + R <= 16,777,216`) with exact Maximum Distance Separable (MDS) fault tolerance over the standard primitive Reed–Solomon base field **`GF(2^8)` (`0x11D`, $`x^8 + x^4 + x^3 + x^2 + 1`$, generator `0x02`)**: any `K` surviving shards out of `K + R` reconstruct all lost data bit-for-bit, and any combination of `e` unknown corrupted shards plus `s` known erasures satisfying **`2e + s <= R`** is located and repaired bit-for-bit using the **exact same canonical wire format (`0` extra parity bytes)**. Built around **Subfield-Collapsed Tower-LCH** (`PhiLCH16` over `GF(2^16)` up to `65,536` shards and **Double-Subfield-Collapsed `PhiLCH32`** over `GF(2^32)` up to `16,777,216` shards), Cheetah collapses the upper stages of large-field transforms into cache-resident `GF(2^8)` and `GF(2^16)` arithmetic and dispatches automatically at runtime across **7 CPU ISAs** — **`AVX-512+GFNI` (512-bit ZMM)**, **`AVX2+GFNI` (256-bit VEX)**, **`AVX-512` (512-bit ZMM, non-GFNI)**, **`AVX2`**, **`SSSE3`**, **`ARM64/ARM32 NEON`** (`0x1D` deferred `PMULL.P8` + `+sha3`-guarded `EOR3`, validated across `ARMv8.0-A`, NVIDIA GB300 `neoverse-v2`, and Apple Silicon `apple-m3`), and portable **`Scalar`** C++20 — sustaining up to **`1,883.61 GB/s` (`1.88 TB/s`)** 1-erasure repair (`decode_1e`, `s=1`) and **`1,360.14 GB/s` (`1.36 TB/s`)** clean codeword scrub (`1,320.29 GB/s` `0e` self-heal) on `10+4` (`1 MiB`, `64T`, `shard_ec_benchmarks.csv`), **`553.60 GB/s`** multi-core encode (`256+64`, `64 KiB`, `64T`, `vs_actual_leopard.csv`; `524.92 GB/s` encode, `808.07 GB/s` verify, and `479.90 GB/s` 4-erasure decode on `60+4`, `64 KiB`, `64T` in `shard_ec_benchmarks.csv`), **`637.68 GB/s`** 4-loss decode (`192+64`, `64 KiB`, `64T`) and **`380.57 GB/s`** encode (`24+8`, `64 KiB`, `64T`) in the `full_range_16m` sweep, **`157.47 GB/s`** single-core encode on `16+4` (`1408 B`, `1T`, `vs_actual_leopard.csv`; `147.40 GB/s` on `12+4`, `1408 B`, `1T`; **`130.81 GB/s`** on `12+4`, `4 KiB`, `1T` `continuity_s4k` and `125.69 GB/s` on `12+4`, `64 KiB`, `1T` in `full_range_16m.csv`), **`89.48 GB/s`** wide `PhiLCH32` recovery on `94,208+4,096` (`64 KiB`, `63T`, `e = 1,056`; **`85.47 GB/s`** at `e = 2,048`), and **`155.00 GB/s`** encode (`16,777,152+64`, `64 B`, `64T`) plus **`52.13 GB/s`** 4-loss decode (`r = 0.96`, `256 B`, `64T`; `149.28 GB/s` 1-loss repair and `108.70 GB/s` encode on `16,777,152+64`, `4 KiB`) at **`16.7M` shards**, with **100% pure-`(K, R)` bit-exact wire compatibility across every CPU architecture, ISA, thread count, language binding, and shard size** (certified against the canonical `0x11D` golden wire vectors in [`tests/wire_vectors.json`](../tests/wire_vectors.json)).

### Contents

- [RS(10+6) Shootout vs 512-Bit Intel ISA-L (`32 KiB .. 4 MiB`)](#rs106-shootout-vs-512-bit-intel-isa-l-32-kib--4-mib)
- [Incremental Parity Updates & Arbitrary Odd-`S` Support](#incremental-parity-updates--arbitrary-odd-s-support)
- [How Cheetah Works](#how-cheetah-works)
- [Full-Range Scaling: `N = 16 (2^4)` to `16,777,216 (2^24)` Shards](#full-range-scaling-n--16-24-to-16777216-224-shards)
  - [High-Rate Small-Loss Recovery Highlights](#high-rate-small-loss-recovery-highlights-avx-512gfni-resultscheetah_phase3_r2_highlightsjson)
  - [Deferred-Shear High-Rate & Subfield-Factored Repair Highlights](#deferred-shear-high-rate--subfield-factored-repair-highlights)
  - [Small-Stripe, Prepared-Repair, Wide-`q=2048` & Residual Shard-EC Highlights](#small-stripe-prepared-repair-wide-q2048--residual-shard-ec-highlights)
- [Shard-Level Error Detection & Self-Healing (`verify`, `locate`, `correct`)](#shard-level-error-detection--self-healing-verify-locate-correct)
- [Benchmarks vs Upstream Leopard (v1 & v2) and Intel ISA-L (`N <= 65,536`)](#benchmarks-vs-upstream-leopard-v1--v2-and-intel-isa-l-n--65536)
- [Small-Codeword Benchmarks (`N <= 256`) & Where Leopard 2 or ISA-L Is Faster](#small-codeword-benchmarks-n--256--where-leopard-2-or-isa-l-is-faster)
  - [Where Leopard 2 or Intel ISA-L Is Faster](#where-leopard-2-or-intel-isa-l-is-faster)
- [Supported CPUs & Runtime Dispatch](#supported-cpus--runtime-dispatch)
- [Credits & References](#credits--references)

---

## RS(10+6) Shootout vs 512-Bit Intel ISA-L (`32 KiB .. 4 MiB`)

Measured apples-to-apples on an idle pinned **AMD Ryzen Threadripper 9980X** (`GCC 13.3 -O3`, `AVX-512+GFNI`, verified `ec_encode_data_avx512_gfni` 512-bit ISA-L dispatch) across `1,320` certified rows in [results/cheetah_10plus6_shootout_9980x.csv](../results/cheetah_10plus6_shootout_9980x.csv). For every cell, Intel ISA-L is credited with `max(isal_unchunked, isal_best_chunked)` across chunk sizes `4 KiB..32 KiB`, and both libraries perform dynamic per-call erasure-matrix inversion and table setup symmetrically inside the timed decode window (`cheetah_plan_decode` vs `gf_invert_matrix` + `ec_init_tables` + `ec_encode_data`). *"Warm"* measures repeated iterations over a single allocated stripe (note that at `S = 4 MiB`, `(10 + 6) * 4 MiB = 64 MiB` exceeds a single CCD's `32 MiB` L3 slice and spills into cross-CCD L3/DRAM), whereas *"Cold"* rotates across disjoint stripes exceeding aggregate LLC.

![Cheetah v1.2 vs 512-Bit Intel ISA-L RS(10+6) Shootout](charts/cheetah_10plus6_vs_isal.png)

### `RS(10+6)` `AVX-512+GFNI` Summary (`Cheetah DIRECT` vs Best 512-Bit Intel ISA-L, GB/s)

| Mode & Threads | Operation | `32 KiB` | `64 KiB` | `256 KiB` | `1 MiB` | `4 MiB` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Warm `1T`** | Encode | **62.2** / 46.6 (`1.34×`) | **72.6** / 43.9 (`1.65×`) | **70.3** / 38.3 (`1.84×`) | **68.2** / 38.4 (`1.78×`) | **44.1** / 16.8 (`2.63×`) |
| **Warm `1T`** | 6-Loss Decode | **66.9** / 31.1 (`2.15×`) | **69.1** / 32.9 (`2.10×`) | **71.0** / 33.1 (`2.14×`) | **58.1** / 26.2 (`2.22×`) | **43.9** / 15.1 (`2.91×`) |
| **Warm `8T`** | Encode | 240.8 / **280.5** (`0.86×`) | **428.7** / 254.4 (`1.69×`) | **519.9** / 379.5 (`1.37×`) | **393.2** / 301.2 (`1.31×`) | **58.8** / 41.2 (`1.43×`) |
| **Warm `8T`** | 6-Loss Decode | **274.1** / 91.6 (`2.99×`) | **350.9** / 140.8 (`2.49×`) | **408.4** / 283.0 (`1.44×`) | 267.8 / **301.2** (`0.89×`) | **58.4** / 42.4 (`1.38×`) |
| **Cold `1T`** | Encode | **14.2** / 13.7 (`1.03×`) | **22.2** / 13.0 (`1.72×`) | **22.0** / 14.0 (`1.57×`) | **20.2** / 12.0 (`1.68×`) | **32.3** / 11.8 (`2.75×`) |
| **Cold `1T`** | 6-Loss Decode | **13.2** / 12.6 (`1.04×`) | **16.8** / 12.1 (`1.39×`) | **18.0** / 12.3 (`1.47×`) | **15.9** / 11.6 (`1.36×`) | **33.2** / 11.4 (`2.91×`) |
| **Cold `8T`** | Encode | 24.5 / **24.7** (`0.99×`) | **24.5** / 24.5 (`1.00×`) | **24.5** / 24.3 (`1.01×`) | 24.3 / **24.3** (`1.00×`) | **37.1** / 23.9 (`1.55×`) |
| **Cold `8T`** | 6-Loss Decode | **23.3** / 21.6 (`1.08×`) | **24.6** / 24.3 (`1.01×`) | **23.7** / 23.5 (`1.01×`) | 23.6 / **23.7** (`1.00×`) | **37.4** / 23.5 (`1.59×`) |

- **1-Loss Repair, Random Decode & `AVX2` (`10+6`):** Cheetah reaches **`1,029.4 GB/s` (`1.03 TB/s`)** warm `8T` 1-loss repair (`256 KiB` `cheetah_auto`, `1.84×` vs ISA-L `559.0 GB/s`), **`964.1 GB/s`** warm `8T` 1-loss repair (`1 MiB` `cheetah_direct`, `1.60×`), and **`609.5 GB/s`** warm `8T` random decode (`256 KiB`, `1.58×` vs ISA-L `384.7 GB/s`); on `32 KiB 8T` warm, `cheetah_auto` reaches **`249.3 GB/s`** encode and **`549.8 GB/s`** (`4.46×`) 1-loss repair. On non-GFNI **`AVX2`**, v1.2's zero-spill 2-Vec/4-Vec `VPSHUFB` kernels lead ISA-L `AVX2` encode by **`1.50×–1.58×`** warm `1T` (`22.2–22.8` vs `14.2–14.8 GB/s`, `32 KiB..1 MiB`), **`1.43×–1.53×`** warm `8T` (`158.7–171.7` vs `107.0–119.8 GB/s`, `64 KiB..1 MiB`), and **`1.07×–1.22×`** cold `8T` (`23.2–24.6` vs `19.0–23.0 GB/s`, `64 KiB..4 MiB`).
- **Transparency on ISA-L `10+6` leads:** Intel ISA-L's hand-tuned 512-bit `ec_encode_data_update` assembly kernel leads single-shard `10+6` `update_parity_delta` in warm cache (`333.2` vs Cheetah v1.2 `272.5 GB/s` at `64 KiB 1T`, `1,927.9` vs `1,669.7 GB/s` at `1 MiB 8T` — narrowed sharply by v1.2's register-hoisted GFNI RMW updates, with Cheetah edging `4 MiB 1T` warm at `121.3` vs `114.7 GB/s`) and edges warm `32 KiB 8T` encode (`280.5` vs `249.3 GB/s`) and `1 MiB 8T` warm 6-loss decode (`301.2` vs `267.8 GB/s`), while Cheetah leads cold-DRAM `64 KiB 8T` `update_parity_delta` (`56.4` vs `47.7 GB/s`, `1.18×`) and supports fused multi-shard `update_parity_batch` (`U = 2..4`, `0 B` workspace) across all three fields up to `16.7M` shards.

---

## Incremental Parity Updates & Arbitrary Odd-`S` Support

Sourced verbatim from [results/cheetah_v11_odd_s_update.csv](../results/cheetah_v11_odd_s_update.csv) (`80/80` certified rows on idle pinned 9980X, `AVX-512+GFNI`, `verified = 1`, `hot_alloc = 0`). Every incremental update row below executes with **`0 B` caller workspace** and reports effective stripe goodput `K * S / t` for apples-to-apples speedup ratios against full `K * S` re-encoding (physical parity write bandwidth is `(R / K) * (K * S / t)`, e.g., `91.1 GB/s` of parity updated at `1,422.7 GB/s` effective stripe goodput on `1,000+64 4 KiB 1T`).

![Cheetah v1.2 Incremental Parity Updates & Arbitrary Odd-S Support](charts/cheetah_v11_update_odd_s.png)

### Incremental Parity Updates (`0 B` Workspace, Effective Stripe Goodput GB/s & Speedup vs Full Encode)

| Shape (`K+R`, `S`, Threads) | Engine | `update_parity` (`U=1`) | `update_parity_delta` (`U=1`) | `update_parity_batch` (`U=2`) | `update_parity_batch` (`U=4`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `16+4` (`64 KiB`, `1T`) | `DIRECT` | **539.7** (`8.02×`) | **670.1** (`9.90×`) | **373.6** (`5.43×`) | **147.4** (`2.19×`) |
| `16+4` (`923 B`, `1T`) | `DIRECT` | **163.8** (`2.05×`) | **176.1** (`2.22×`) | **149.3** (`1.87×`) | **103.0** (`1.31×`) |
| `10+6` (`64 KiB`, `1T`) | `GF256_LCH` | **257.1** (`5.27×`) | **285.8** (`5.88×`) | **165.8** (`3.32×`) | **73.2** (`1.48×`) |
| `10+6` (`1 MiB`, `1T`) | `GF256_LCH` | **146.4** (`4.01×`) | **196.3** (`6.00×`) | **117.9** (`3.49×`) | **64.7** (`2.08×`) |
| `10+6` (`1 MiB`, `8T`) | `GF256_LCH` | **1,208.3** (`4.14×`) | **1,526.2** (`7.77×`) | **908.8** (`2.92×`) | **473.2** (`1.46×`) |
| `32+32` (`923 B`, `1T`) | `GF256_LCH` | **97.6** (`4.38×`) | **106.9** (`4.80×`) | **87.6** (`3.93×`) | **54.4** (`2.44×`) |
| `32+32` (`1,228 B`, `1T`) | `GF256_LCH` | **112.6** (`4.92×`) | **121.2** (`5.28×`) | **97.1** (`4.24×`) | **50.7** (`2.21×`) |
| `300+40` (`4 KiB`, `1T`) | `TOWER_LCH` | **611.2** (`18.33×`) | **657.9** (`20.19×`) | **329.6** (`10.29×`) | **154.0** (`4.77×`) |
| `1,000+64` (`4 KiB`, `1T`) | `TOWER_LCH` | **1,323.6** (`54.94×`) | **1,422.7** (`59.22×`) | **705.8** (`29.05×`) | **331.3** (`13.57×`) |

### Arbitrary Odd-`S` Zero-Padding Support (`1T`, `AVX-512+GFNI`, GB/s)

| Profile & Shape | Granularity | Encode | Decode (Burst) | Verify (Clean) | Correct (`1e`) |
| :--- | :---: | ---: | ---: | ---: | ---: |
| Solana Agave `32+32` (`923 B` unpadded) | `1 B` | **22.39** | **20.20** | **17.41** | **7.97** |
| Solana Agave `32+32` (`960 B` padded-64) | `1 B` | 27.73 | 25.42 | 25.56 | 10.44 |
| Solana Agave `32+32` (`987 B` unpadded) | `1 B` | **22.27** | **20.26** | **17.90** | **8.29** |
| Solana Agave `32+32` (`1,024 B` padded-64) | `1 B` | 27.50 | 25.33 | 25.56 | 10.75 |
| Solana Agave `32+32` (`1,228 B` unpadded) | `1 B` | **23.04** | **21.26** | **20.15** | **9.31** |
| Solana Agave `32+32` (`1,280 B` padded-64) | `1 B` | 27.47 | 25.89 | 26.26 | 11.92 |
| Direct `16+4` (`923 B` unpadded) | `1 B` | **79.71** | **36.87** | **65.45** | **10.43** |
| Tower `300+40` (`1,228 B` unpadded) | `2 B` | **24.63** | **18.51** | **24.49** | **19.09** |

### v1.2 Direct Kernel, Zero-Spill AVX2 & Wide-`K` Decode Upgrades (Paired `dlmopen` ABBA vs v1.1.1, `0` Wire/ABI Changes)

- **Single-Pass `R = 1, 2, 5, 7` Direct `AVX-512+GFNI`:** 256-byte `VPTERNLOGQ` XOR (`R = 1`: `10+1 4 KiB` **`+9.7%`**, `16+1 256 KiB cold` **`+21.1%`**), pretransposed `Col0Ones` 256-byte `R = 2` (`+10.8%..+13.4%`), and 128-byte 1-pass `R = 5, 7` warm + non-temporal cold (`16+5` **`+20.1%..+52.0%`**, `16+7` **`+37.9%..+57.0%`**, `8T cold 1 MiB` **`+13.9%..+18.2%`**).
- **Plain `AVX-512` (No GFNI) & Zero-Spill `AVX2`:** Single-pass paired-ZMM `<5..7, 2>` lifts `AVX-512` `16+5 64 KiB` encode **`+27.4%`** and `16+4` updates **`+37.1%..+63.1%`**; register-resident 2-Vec/4-Vec `VPSHUFB` + 512-byte `j`-outer cache tiling (`0` hot-loop YMM spills across GCC-13 & Clang-20 `-O2`/`-O3`) lifts `AVX2` warm encode **`+6.1%..+86.3%`**, warm updates **`+47.7%..+102.8%`**, and cold DRAM `16+4`/`10+6` `1T` & `8T` **`+0.5%..+10.7%`**.
- **L1D Syndrome-Staged Direct Decode (`K > 64`):** Fusing surviving-parity XOR into a 2 KiB L1D stack tile lifts `65+4`, `100+4`, and `200+5` max-loss direct decode **`+9.0%..+34.3%`** across `1,228 B..64 KiB` (`+0 B` caller workspace).

---

## How Cheetah Works

Cheetah's performance comes from **architecture-agnostic finite-field algebra and cache-hierarchy blocking**, reducing large-field (`GF(2^16)` and `GF(2^32)`) Reed–Solomon transforms into `GF(2^8)` arithmetic and cache-resident sub-transforms:

- **Double-Subfield-Collapsed `PhiLCH32` (`N = 65,537 .. 16,777,216`):** Representing `GF(2^32)` as a quartic Artin–Schreier tower `GF(2^8)[u][v]` over `0x11D` (`alpha = 0x20`, `beta = 0x2000`) with a unit-normalized Frobenius-aligned tower basis (built from the byte Cantor chain) collapses **`16` upper stages** (top `8` pure 1-byte `GF(2^8)` stages + middle `8` pure 2-byte `GF(2^16)` stages, leaving `n - 16 <= 8` cache-local bottom `GF(2^32)` stages), pairing subfield-factored `GF(2^32)` residual recovery (collapsing `p < 65,536` weights into decoupled `GF(2^16)` arithmetic at `6` vs `9` byte multiplies per 4 bytes), L2-tiled `q = 2,048` wide-erasure recovery (8-byte packed `Nw6Node` subproduct trees + `512 KiB` L2 sweep tiling + `ShardChunk` cropped sub-block dispatch, sustaining **`89.48 GB/s`** on `94,208+4,096`, `64 KiB`, `63T`, `e = 1,056` and **`85.47 GB/s`** at `e = 2,048`), native packed-64B quarter-lane two-level `256 -> 65,536` deferred `GF(2^32)` shear (lifting `16.7M+64` `64 B` encode to **`155.00 GB/s`**), `StackLchDeferred` 256/512-shard L1D-stack strip-mined deferred-shear LCH (`+0 B` WS) for `PreparedRepairPlan`, cooperative multi-stage strided L2 staging tiles, direct 128 B / staged non-temporal egress, a zero-log-table subproduct-tree general erasure locator, unified reduced-quotient High-Rate few-loss repair, and zero-spillover barycentric data-loss repair all the way to **`16.7M` (`2^24`) shards**.
- **Subfield-Collapsed Quadratic Tower-LCH (`PhiLCH16`, `N = 257 .. 65,536`):** Representing `GF(2^16)` as an Artin–Schreier quadratic tower over `GF(2^8)` collapses **the top 8 of `n` transform stages (`8` of `16` at `65,536` shards)** into plane-decoupled `GF(2^8)` butterflies (fused up to Radix-8), paired with `O(N log R)` / `O(N log K)` block transforms, unified reduced-quotient & cropped shifted bulk inverse transforms (`O(K(1 + log q))` small-loss recovery), spillover-aware Block-0 encoding without full-codeword fallback, a 4-branch coset-partitioned locator (featuring the Tang–Han–Chen `O(N_par log B)` polynomial bridge for `E <= 512` and vectorized `O(N_par log N_par)` FWHT fallback), strict-L3 (`N * S > L3`) 64 B NT egress (direct ZMM on `AVX-512+GFNI`, L1-staged YMM on `AVX2+GFNI`), 1-pass streaming barycentric repair (`E_d <= 16` losses), and single-block coset recovery.
- **Small-Codeword Engines (`N <= 256`):** Dispatches to Direct Cauchy Matrix / RAID-5 / RAID-6 fastpaths for low parity (`R <= 4` or `K <= 4`) — including a single-thread prepacked 1-pass direct kernel (`R <= 8`, `K <= 32`) plus register-tiled portable `AVX2`/`AVX-512`/`NEON` direct kernels — and Native `GF(2^8)` Pruned LCH-FFT (with single-pass `T=16`/`T=64` GFNI `dec_shuf` decode, direct GFNI & SIMD `int32_t` FWHT locators, 64 B NT egress at `N * S >= L3`, and `E_d <= 12` streaming barycentric repair) otherwise.

![Cheetah v1.1 Architecture: Pure-(K, R) Wire-Invariant Dispatch up to 16.7M Shards & Subfield-Collapsed Pipelines](charts/cheetah_architecture.png)

### Why Cheetah Is Faster Than Leopard's LCH-FFT (in Simple Terms)

1. **The bottleneck in Leopard's `GF(2^16)` LCH-FFT (`FF16`):** Classic 16-bit LCH-FFT hits a hard algebraic ceiling at `N = 65,536 (2^16)` shards, and above `256` shards its butterflies perform general 16-bit finite-field multiplies (~4× the work of an 8-bit multiply). On large `1–4 GiB` stripes—especially during multi-pass erasure decoding or large-`m` blocks—the active working set exceeds CPU L3 cache and causes heavy DRAM traffic across 64 cores.
2. **How Subfield-Collapsed Tower-LCH (`PhiLCH16` & `PhiLCH32`) beats it:** Cheetah represents `GF(2^16)` as a 2-byte quadratic tower (`PhiLCH16`) and `GF(2^32)` as a 4-byte quartic tower (`PhiLCH32`) over `GF(2^8)` (`0x11D`) using a unit-normalized Frobenius-aligned tower basis (built from the byte Cantor chain): **`PhiLCH16` collapses the top 8 of `n` stages (`8` of `16` at `65,536` shards) into pure 8-bit `GF(2^8)` multiplies**, while **`PhiLCH32` collapses 16 upper stages into subfields (top `8` pure `GF(2^8)` + middle `8` pure `GF(2^16)`, leaving at most `8` bottom `GF(2^32)` stages)**. On `1–4 GiB` archival DRAM stripes (`S = 64 KiB`, `64T`, `AVX-512+GFNI`), `PhiLCH16` pairs L2/L3 live-set tiling, its 4-branch coset-partitioned locator (with Tang–Han–Chen polynomial bridge), unified reduced-quotient cropped transforms, 1-pass streaming barycentric repair (`E_d <= 16` losses), and single-block coset repair to deliver **`6.05×–9.64×` faster encode** and **`6.55×–14.72×` faster max-data decode** than Leopard 2 GFNI across the `r = 0.75` archival workloads (up to **`31.53×`** faster decode vs Leopard v1 on `24,672+8,224` archival and **`14.79×`** vs Leo2-GFNI / **`31.66×`** vs Leo1 on `scaling_a` `24,672+8,224`, plus **`13.40×` encode** / **`6.19×` decode vs Leopard 2 GFNI** — **`17.84× / 39.42×` vs Leopard v1** — on `50%`-rate `16,448+16,448`), while `PhiLCH32` scales cleanly 256× past the `2^16` ceiling to **`16.7M` (`2^24`) shards**.
3. **How Cache-Hierarchy Blocking, 512-bit ZMM Leaves & 7-ISA Portable SIMD Beat Classic LCH Across Every CPU:** On DRAM-bound stripes, native `PhiLCH16` (strictly above active L3, `N * S > L3`) and `Regime 1` (`N * S >= L3`) flush **64 B `VMOVNTDQ` non-temporal egress bursts** (direct 64 B ZMM stores on `AVX-512+GFNI` and L1-staged paired 32 B YMM bursts on `AVX2+GFNI`, eliminating RFO traffic), while `PhiLCH32` combines direct 128 B non-temporal egress with **cooperative multi-stage strided L2 staging tiles**. On `AVX-512+GFNI` hosts (Zen 4/5, Intel Ice Lake / Tiger Lake / Sapphire Rapids+), 5 isolated pure-POD 512-bit leaf TUs use 32 ZMM registers, `VGF2P8AFFINEQB` planar `0x11D` multiplies (and self-inverse Pascal-involution `T = 0xFFAACC88F0A0C080ULL` dynamic multiplies), `VPTERNLOGD`, and 2-packet `vshufi64x2` planar transposes (in the `1T` `results/cheetah_isa_sweep.csv` sweep, beating 256-bit `AVX2+GFNI` by `+118%` on `10+4 1408 B` Direct encode, `+83%` on `16+4 64 KiB` Direct encode and `+47%` on `1e` repair, `+61%` on `192+64 4 KiB` `GF8-LCH` encode, `+25%` on `3,072+1,024 4 KiB` `PhiLCH16` encode, and `+37%` on `98,304+32,768 4 KiB` `PhiLCH32` encode & `1e` repair), while direct-call dual instantiation keeps all 7 lower-tier `SSSE3`, `AVX2`, and VEX `AVX2+GFNI` leaves untouched. On `AVX-512` CPUs without GFNI, the plain **`CHEETAH_ISA_AVX512 = 7`** split-nibble ZMM backend delivers **`1.17×–2.10×`** higher encode throughput (`1.16×–1.56×` on `1e` Shard-EC) over `AVX2` across the `1T` `results/cheetah_isa_sweep.csv` sweep. Across ARM64/portable CPUs, register-fused 4-row Radix-4 butterflies and **ARM64 baseline `PMULL.P8` deferred `0x1D` (`0x11D`) reduction + `+sha3`-guarded `EOR3`** (validated across `ARMv8.0-A`, NVIDIA GB300 `neoverse-v2`, and Apple Silicon `apple-m3`) deliver high throughput with zero vector register spills.

For a 5-minute mathematical overview, read **[math.md](../math.md)** (complete step-by-step proofs in **[math_details.md](../math_details.md)**); for 7-ISA SIMD details, cache-blocking thresholds, workspace overlays, and the full Code-to-Math map, read **[code_details.md](../code_details.md)**.

---

## Full-Range Scaling: `N = 16 (2^4)` to `16,777,216 (2^24)` Shards

> Measured on an idle **AMD Ryzen Threadripper 9980X (64C/128T, 8 CCDs × 32 MiB L3 = 256 MiB Agg-L3)** using `CHEETAH_ENGINE_AUTO` with **`AVX-512+GFNI` (512-bit ZMM)** isolated leaf kernels, `CLOCK_MONOTONIC_RAW` median of 7 runs (5 if `>= 150 ms`, 3 if `>= 800 ms`) after warmup, and bit-exact MDS verification on burst, seeded random, and 4-loss erasure masks. All values report **Goodput** (`K·S / t_median`, SI decimal GB/s); in the plotted `r = 0.75` sweep (`S = 64 KiB` / `4 KiB` / `1 KiB` / `512 B` / `256 B`), multi-core runs execute at `64T` across all `N = 16 .. 16,777,216`. Peak verified highlights across the locked idle-host suite: **`1,883.61 GB/s` (`1.88 TB/s`)** 1-erasure decode (`decode_1e`, `s=1`) and **`1,360.14 GB/s` (`1.36 TB/s`)** clean codeword verify (`1,320.29 GB/s` `0e` self-heal) on `10+4` (`1 MiB`, `64T`, `shard_ec_benchmarks.csv`), **`553.60 GB/s`** encode on `256+64` (`64 KiB`, `64T`, `vs_actual_leopard.csv`) and **`524.92 GB/s`** encode (`808.07 GB/s` verify, `479.90 GB/s` 4-loss decode) on `60+4` (`64 KiB`, `64T`, `shard_ec_benchmarks.csv`), **`637.68 GB/s`** 4-loss decode (`192+64`, `64 KiB`, `64T`), **`380.57 GB/s`** encode / **`371.92 GB/s`** burst decode (`24+8`, `64 KiB`, `64T`), **`337.34 GB/s`** encode / **`329.53 GB/s`** burst decode (`768+256`, `64 KiB`, `64T`), **`315.52 GB/s`** encode / **`310.31 GB/s`** burst decode (`1,536+512`, `64 KiB`, `64T`), and **`512.73 GB/s`** 4-loss decode (`3,072+1,024`, `64 KiB`, `64T`) in `full_range_16m`, **`157.47 GB/s`** single-core encode on `16+4` (`1408 B`, `1T`, `vs_actual_leopard.csv`; `147.40 GB/s` on `12+4`, `1408 B`, `1T`; **`130.81 GB/s`** on `12+4`, `4 KiB`, `1T` `continuity_s4k` and `125.69 GB/s` on `12+4`, `64 KiB`, `1T` in `full_range_16m`), **`165.15 GB/s`** 4-loss decode on `131K` (`r = 0.96`, `4 KiB`, `64T`), and **`155.00 GB/s`** encode (`16,777,152+64`, `64 B`, `64T`) plus **`52.13 GB/s`** 4-loss decode (`r = 0.96`, `256 B`, `64T`; `149.28 GB/s` 1-loss repair and `108.70 GB/s` encode on `16,777,152+64`, `4 KiB`) at `16.7M`. Full 68-row verified dataset in [results/full_range_16m.csv](../results/full_range_16m.csv).

![Cheetah Full-Range Scaling from 16 to 16.7M Shards (64T and 1T)](charts/cheetah_full_range_16m.png)

### Beyond the `2^16` Ceiling — `131K` to `16.7M (2^24)` Highlights (`PhiLCH32`, `AVX-512+GFNI`)

| Scale (`N`) | Configuration (`K + R`, `S`, Stripe) | `1T` Enc / Burst / Rand / 4-Loss (GB/s) | `64T` Enc / Burst / Rand / 4-Loss (GB/s) | `64T` WS |
| :--- | :--- | :---: | :---: | ---: |
| **131K (`2^17`)** | `98,304 + 32,768` (`r=0.75`, `4 KiB`, `512 MiB`) | 6.04 / 5.90 / 2.56 / 18.45 | **74.03 / 66.65** / 35.64 / **116.84** | 130.2 MiB |
| **131K (`2^17`)** | `125,829 + 5,243` (`r=0.96`, `4 KiB`, `512 MiB`) | 8.28 / 7.28 / 4.72 / 18.20 | **85.85 / 61.83** / 42.91 / **165.15** | 129.4 MiB |
| **1M (`2^20`)** | `786,432 + 262,144` (`r=0.75`, `4 KiB`, `4.0 GiB`) | 3.91 / 3.88 / 0.97 / 16.56 | **34.12 / 31.38** / 6.42 / **106.56** | 274.0 MiB |
| **1M (`2^20`)** | `1,006,632 + 41,944` (`r=0.96`, `4 KiB`, `4.0 GiB`) | 5.76 / 4.54 / 2.05 / 12.99 | **82.50 / 66.37** / 37.21 / **136.45** | 139.2 MiB |
| **4M (`2^22`)** | `3,145,728 + 1,048,576` (`r=0.75`, `1 KiB`, `4.0 GiB`) | 3.60 / 3.53 / 0.81 / 10.79 | **29.53 / 24.64** / 5.09 / **78.76** | 344.0 MiB |
| **4M (`2^22`)** | `4,026,531 + 167,773` (`r=0.96`, `512 B`, `2.0 GiB`) | 4.17 / 3.19 / 1.51 / 11.15 | **22.35 / 17.13** / 9.91 / **73.29** | 301.0 MiB |
| **8M (`2^23`)** | `6,291,456 + 2,097,152` (`r=0.75`, `512 B`, `4.0 GiB`) | 3.37 / 3.32 / 0.76 / 8.75 | **20.80 / 17.68** / 4.51 / **63.11** | 688.0 MiB |
| **16.7M (`2^24`)** | `12,582,912 + 4,194,304` (`r=0.75`, `256 B`, `4.0 GiB`) | 3.17 / 3.08 / 0.72 / 5.42 | **18.82 / 14.68** / 3.72 / **44.18** | 1,344.0 MiB |
| **16.7M (`2^24`)** | `16,106,127 + 671,089` (`r=0.96`, `256 B`, `4.0 GiB`) | 3.47 / 3.01 / 1.28 / 7.16 | **22.11 / 15.61** / 5.81 / **52.13** | 452.0 MiB |
| **16.7M (`2^24`)** | `16,777,152 + 64` (low-`R`, `64 B`, `1.0 GiB`) | **17.38** / 3.96 / 3.85 / 2.12 | **155.00** / 2.37 / 2.29 / **16.41** | 145.3 MiB |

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

### Small-Stripe, Prepared-Repair, Wide-`q=2048` & Residual Shard-EC Highlights

Sourced verbatim from [results/cheetah_wave3_highlights.csv](../results/cheetah_wave3_highlights.csv) (idle 9980X, GCC 13.3 `-O3 -DNDEBUG`, `PGO=OFF`, `0x11D`, `+0 B` workspace overhead, `0` wire/ABI changes), spotlighting the prepacked `1T` `R0` direct kernel, single-pass `T=64` GFNI `GF(2^8)` LCH decode (`dec_shuf`), native GFNI `StackLchDeferred` `PreparedRepairPlan`, L2-tiled `q=2048` wide `PhiLCH32` recovery, native packed-64B two-level `256 -> 65,536` deferred `GF(2^32)` shear, incremental residual/verified-prefix Shard-EC, and non-GFNI `AVX2` bit-sliced Shard-EC:

| Mechanism & Path | Shape (`K + R`, `S`, Threads) | Active ISA | Goodput (GB/s) | Notes |
| :--- | :--- | :--- | ---: | :--- |
| **Prepacked `1T` Direct `R0`** | `12+4` (`1408 B`, `1T`) | `AVX-512+GFNI` / `AVX2` | **157.91** / **36.38** | 4-loss decode: **64.57 GB/s** (`AVX-512+GFNI`); `64+16 1408 B 63T`: **96.11** enc / **60.72** dec |
| **Single-Pass `T=64` `GF8-LCH`** | `192+64` (`4 KiB`, `8T` / `1T`) | `AVX-512+GFNI` | **146.81** enc / **107.26** dec (`8T`) | 64-loss decode (`1T`: **28.09 GB/s**); `8T` `verify`/`1e`: **196.44 / 85.47 GB/s** |
| **`StackLchDeferred` `PreparedRepairPlan`** | `65,537+16` (`4 KiB`, `1T`, `e=16`) | `AVX-512+GFNI` / `AVX2+GFNI` / `AVX2` | **15.61** / **17.20** / **18.06** | `<= 12 KiB` L1D stack strip-mining, **`0 B` extra WS** |
| **Wide `PhiLCH32` (`q=2048`, L2-Tiled)** | `94,208+4,096` (`64 KiB`, `63T`) | `AVX-512+GFNI` | **89.80** (`e=1,056`) / **95.27** (`e=2,048`) | `8 KiB 8T`: **42.65** (`e=1,056`) / **41.61 GB/s** (`e=2,048`); `12K+4K 1T e=1,024`: **6.22 GB/s** |
| **Packed-64B Two-Level Deferred Shear** | `1M+64` (`64 B`, `16T`) | `AVX-512+GFNI` | **324.78** | `65,536+64` (`64 B`, `1T`): **26.29** (`AVX-512+GFNI`) / **15.61** (`AVX2+GFNI`) |
| **Packed-64B Two-Level Deferred Shear** | `16.7M+64` (`64 B` / `192 B`, `63T`) | `AVX-512+GFNI` | **155.29** / **108.19** | `16.7M+64` (`64 B`, `64T` in `full_range_16m.csv`): **155.00 GB/s** |
| **Incremental Residual Shard-EC** | `1,024+512` (`64 KiB`, `63T` / `1T`, `256e`) | `AVX-512+GFNI` | **38.68** (`63T`) / **7.22** (`1T`) | Live Path-B `lam_par` extension + verified-prefix retention (`+0 B` WS) |
| **Bit-Sliced Non-GFNI `AVX2` Shard-EC** | `10+4` (`64 KiB`, `1T`) | `AVX2` (No GFNI) | **33.54** ver / **27.87** `1e` | `0 B` verify WS; bit-sliced `project_dot` & `eval_poly_gf8_256` |

See [benchmark_tables.md](benchmark_tables.md) for curated summary tables covering deferred-shear & subfield-factored repair, the power-of-2 sweep (`N = 2^4 .. 2^24`), additional `64 B` / `192 B` / `64 KiB` small-loss rows, and the non-GFNI `AVX2` portability spot-check ([results/stage3_avx2_nogfni.csv](../results/stage3_avx2_nogfni.csv)) up to `16.7M` (`11.47` enc / `9.89` burst dec / `36.28 GB/s` 4-loss dec at `2^24` on `64T`, **`212.87 / 151.16 / 150.78 GB/s`** on `16+4 64 KiB 64T`, and `4.88 GB/s` `1T` 4-loss on `3.1M+1M 1 KiB`); complete raw datasets live in `results/*.{csv,json}`.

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
| `10+4` (`64 KiB`, `640 KiB`) | `DIRECT` | 54.55 / **69.92** / 43.71 | 119.03 / **297.35** / **270.36** | **59.76** (`193.01` loc) / **97.96** (`e=1,s=2`) / — | **0 B** / 273.5 KiB |
| `10+4` (`1 MiB`, `10 MiB`) | `DIRECT` | 42.71 / **56.40** / 30.04 | 213.46 / **1,360.14** / **1,320.29** | 43.60 (`58.74` loc; **`1,883.61`** `1e` dec) / 44.72 (`e=1,s=2`) / — | **0 B** / 4.0 MiB |
| `60+4` (`64 KiB`, `3.8 MiB`) | `DIRECT` | 71.01 / **69.21** / 76.92 | **524.92** / **808.07** / **652.21** | **133.14** (`173.69` loc) / **124.53** (`e=1,s=2`) / — | **0 B** / 274.6 KiB |
| `192+64` (`4 KiB`, `768 KiB`) | `GF256_LCH` | 38.22 / **34.93** / 27.92 | 173.33 / **215.29** / **94.39** | **79.80** (`86.69` loc) / 34.19 / **38.95** (`e=20`; `49.20` loc) | 513.7 KiB / 772.3 KiB |
| `192+64` (`64 KiB`, `12 MiB`) | `GF256_LCH` | 25.49 / **28.59** / 22.31 | 235.46 / **492.87** / **549.62** | 45.60 (`66.92` loc; `1,224.81` `1e` dec) / 23.90 / **28.62** (`e=20`; `38.21` loc) | 8.0 MiB / 12.0 MiB |
| `200+50` (`64 KiB`, `12.5 MiB`) | `GF256_LCH` | 29.15 / **27.92** / 22.78 | **246.42** / **237.95** / **594.62** | **60.99** (`123.30` loc; `1,335.78` `1e` dec) / 29.04 / **28.92** (`e=16`; `62.11` loc) | 8.0 MiB / 11.1 MiB |
| `12,288+4,096` (`4 KiB`, `48 MiB`) | `TOWER_LCH` | 9.56 / **8.84** / 7.43 | **226.27** / **236.00** / **106.57** | **99.94** (`104.20` loc) / **86.81** / **32.31** (`e=100`), **23.74** (`e=300`) | 32.2 MiB / 48.3 MiB |
| `43,690+21,846` (`4 KiB`, `171 MiB`) | `TOWER_LCH` | 2.88 / **2.47** / 1.26 | 24.40 / **26.32** / **26.09** | 6.45 / 8.59 / 3.62 (`e=100`), 3.64 (`e=300`) | 256.9 MiB / 256.9 MiB |
| `98,304+32,768` (`4 KiB`, `384 MiB`) | `TOWER_LCH` | 6.14 / **5.63** / 3.31 | 74.62 / **74.72** / **72.64** | 20.46 / 27.61 / **15.53** (`e=100`), **14.74** (`e=300`) | 129.1 MiB / 194.6 MiB |
| `524,288+524,288` (`4 KiB`, `2 GiB`) | `TOWER_LCH` | 2.73 / **1.62** / 1.55 | 29.29 / **22.19** / **22.01** | 12.57 / 4.76 / 9.85 (`e=100`) | 274.0 MiB / 274.0 MiB |
| `4,194,248+56` (`4 KiB`, `16 GiB`) | `TOWER_LCH` | 14.53 / **14.62** / 14.94 | 78.91 / **77.92** / **75.08** | **73.99** / **71.51** / **73.49** (`e=16`) | 4.3 MiB / 4.8 MiB |
| `16,777,152+64` (`4 KiB`, `64 GiB`) | `TOWER_LCH` | 20.21 / **14.31** / 14.28 | **108.70** / **77.75** / **75.15** | **73.11** (**`149.28`** `1e` dec) / **71.50** / **73.02** (`e=16`) | 5.3 MiB / 6.5 MiB |

### Multi-Error Root-Finding Scaling (`e = 1 .. 128`, `results/cheetah_phase3_r2_highlights.json`)

Multi-core Tier-0.5 `e = 1` healing lifts `10+4` (`64 KiB`, `64T`) to **`193.01 GB/s` locate / `59.76 GB/s` correct** in [results/shard_ec_benchmarks.csv](../results/shard_ec_benchmarks.csv) (`103.06 / 116.24 GB/s` in `results/cheetah_phase3_r2_highlights.json`), while fused `T=64` GFNI L1d kernels, strip-major single-barrier Path B, and SIMD BM push `192+64` (`4 KiB`, `64T`, `e = 20`) to **`38.95 GB/s` correct / `49.20 GB/s` locate**. Across wider stripes, the closed-form characteristic-2 degree-3/4 solvers and deterministic Coordinate-Bit Subspace-GCD + `GF(2^32)/GF(2^16)` Subfield-GCD root finders (`+0 B` workspace) sustain high locate and self-heal throughput all the way to `e = 128` (`Locate / Correct` Goodput GB/s):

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
| 512 | 384 | L3-CCD | **254.33 / 138.81** | 49.90 / 17.45 | 32.47 / 63.61 | 51.48 / 77.51 | 32.09 / 67.44 | **4.94x / 1.79x** |
| 1,024 | 768 | L3-Agg | **308.79 / 134.77** | 25.81 / 15.74 | 26.90 / 61.10 | 68.16 / 79.11 | 23.01 / 67.10 | **4.53x / 1.70x** |
| 2,048 | 1,536 | L3-Agg | **378.99 / 193.76** | 25.84 / 18.72 | 25.76 / 52.74 | 32.11 / 72.23 | 25.98 / 57.56 | **11.80x / 2.68x** |
| 4,096 | 3,072 | L3-Agg | **269.35 / 113.96** | 29.33 / 10.77 | 27.68 / 37.47 | 34.00 / 43.55 | 24.97 / 38.31 | **7.92x / 2.62x** |
| 8,192 | 6,144 | DRAM | **115.32 / 88.08** | 23.84 / 4.52 | 26.13 / 12.36 | 31.01 / 25.85 | 24.66 / 21.78 | **3.72x / 3.41x** |
| 16,384 | 12,288 | 1 GiB DRAM | **100.01 / 72.50** | 14.26 / 2.77 | 13.93 / 10.86 | 16.52 / 11.72 | 12.03 / 10.61 | **6.05x / 6.19x** |
| 32,640 | 24,480 | 2 GiB DRAM | **77.75 / 57.69** | 7.44 / 2.35 | 7.39 / 5.60 | 8.65 / 5.46 | 6.97 / 5.48 | **8.99x / 10.56x** |
| 32,768 | 24,576 | 2 GiB DRAM | **77.88 / 61.53** | 7.15 / 2.37 | 7.46 / 5.58 | 8.69 / 6.02 | 7.44 / 5.71 | **8.96x / 10.23x** |
| 32,896 | 24,672 | 2 GiB DRAM | **62.22 / 46.83** | 5.00 / 1.48 | 4.76 / 2.92 | 6.28 / 3.17 | 5.84 / 3.20 | **9.90x / 14.79x** |
| 49,152 | 36,864 | 3 GiB DRAM | **57.62 / 40.50** | 5.02 / 1.85 | 5.12 / 3.65 | 6.33 / 3.92 | 5.66 / 3.83 | **9.11x / 10.33x** |
| 65,536 | 49,152 | 4 GiB DRAM | **57.12 / 41.96** | 5.42 / 2.15 | 5.42 / 4.36 | 6.72 / 4.70 | 6.17 / 4.67 | **8.50x / 8.92x** |

On the dedicated `1–4 GiB` Archival / AI Checkpoint workload suite (`64T`, `S = 64 KiB`), Cheetah sustains **`99.94 / 76.71 GB/s`** at 1 GiB (`6.05× / 6.55×` vs Leo2-GFNI), **`60.56 / 46.63 GB/s`** on `24,672+8,224` (`9.64× / 14.72×` vs Leo2-GFNI; **`31.53×`** decode vs Leo1), and **`41.54 / 38.77 GB/s`** on `50%`-rate `16,448+16,448` (`13.40× / 6.19×` vs Leo2-GFNI; **`17.84× / 39.42×`** vs Leo1). On the Cold-DRAM Multi-Core Distributed Object Storage suite (`10+4` through `4,096+1,024`, `64 KiB`–`1 MiB`, `>= 512 MiB` rotating slab), Cheetah sweeps **all 11/11** workloads (`86.62–148.06 GB/s` encode, `1.55×–3.07×` vs Leo2-GFNI; `84.14–191.71 GB/s` decode, `1.58×–3.62×` vs Leo2-GFNI). See [benchmark_tables.md](benchmark_tables.md) for curated summary tables covering single-core (`1T` `4 KiB` & `64 KiB`), Packet/QUIC FEC, Distributed Object Storage (`Ceph`/`S3`), 50%-rate archival, 6-ISA x86-64 portability, deferred-shear & subfield-factored repair highlights, and `16..16.7M` full-range scaling (complete datasets live in `results/*.{csv,json}`).

---

## Small-Codeword Benchmarks (`N <= 256`) & Where Leopard 2 or ISA-L Is Faster

Cheetah's primary engineering focus is large-codeword (`N > 256` up to `16.7M`), multi-core, and DRAM-resident Reed–Solomon erasure coding. For complete transparency, the small-codeword (`N <= 256`) benchmarks against upstream Leopard v1/v2 and Intel ISA-L v2.31 are separated below:

![Single-Core Small-Codeword Scaling vs Leopard & ISA-L (N <= 256)](charts/small_1t_vs_leopard.png)
![Small Realistic Workloads vs Leopard & ISA-L (Packet/QUIC FEC & Small Object Storage)](charts/small_workloads_vs_leopard.png)

### Where Leopard 2 or Intel ISA-L Is Faster

With the 512-bit `AVX-512+GFNI` backend, Cheetah sweeps **all 11/11** `r = 0.75` multi-core `S = 64 KiB` large-codeword scaling points (`N = 512..65,536`, `scaling_a`) across encode (`3.72×–11.80×`), max-data decode (`1.70×–14.79×`), and seeded random decode (`3.64×–22.43×`) vs Leopard 2 GFNI — and **all 20/20** across both `r = 0.75` and `r = 0.50` (`3.72×–12.98×` enc / `1.70×–14.79×` dec / `3.64×–22.43×` rand) — plus **all 11/11** cold-DRAM multi-core Distributed Object Storage points (`1.55×–3.07×` enc / `1.58×–3.62×` dec), **all 10/10** `1T` Packet/QUIC FEC points (`1.05×–3.33×` enc / `2.26×–6.47×` dec), **all 16/16** warm `1T` `S = 4 KiB` `r = 0.75` points (`N = 16..65,536`), **all 16/16** warm `1T` `S = 64 KiB` `r = 0.75` encode and decode points, **all** `1–4 GiB` archival workloads, **100%** of shuffled max-data decode cells, and **100%** of seeded random decode cells across the entire 1,206-row [results/vs_actual_leopard.csv](../results/vs_actual_leopard.csv) suite. Across all `1,206` rows in `results/vs_actual_leopard.csv`, upstream **Leopard (v1/v2)** or **Intel ISA-L** leads in only the following **4 encode-only cells** (`0` decode leads, `0` random-decode leads; Cheetah wins both decode modes on all 4):

1. **One single-core (`1T`) cold-DRAM `object_storage` encode cell within `3%` (Cheetah wins both decode modes):**
   - `16+4` (`S = 1 MiB`, cold-DRAM `object_storage`, `1T`): Leo2-GFNI edges encode `24.69` vs Cheetah `23.97 GB/s` (`1.03×`), while Cheetah leads shuffled max-data decode (`19.32` vs Leo2-GFNI `9.77` and ISA-L GFNI `18.08 GB/s`) and random decode (`21.46` vs `8.05` / `11.17 GB/s`).
2. **Three warm multi-core (`MT`) encode cells (Cheetah wins both decode and random decode on all three):**
   - `12+4` (`S = 64 KiB`, warm `scaling_a`, `MT`): Leo2-GFNI leads encode `263.06` vs Cheetah `204.97 GB/s`, while Cheetah wins decode `187.07` vs `105.41 GB/s` (`1.77×`) and random decode `216.82` vs `80.78 GB/s` (`2.68×`).
   - `16+4` (`S = 64 KiB`, warm `object_storage`, `MT`): Leo2-GFNI leads encode `313.48` vs Cheetah `272.42 GB/s` (ISA-L AVX2 `280.94 GB/s`), while Cheetah wins decode `209.69` vs `122.47` (ISA-L GFNI `123.17 GB/s`) and random decode `206.51` vs `96.50` / `99.72 GB/s`.
   - `1,000+250` (`S = 1408 B`, warm `packet_fec`, `MT`): Leo2-GFNI leads encode `32.31` vs Cheetah `12.71 GB/s`, while Cheetah wins decode `13.87` vs `7.22 GB/s` (`1.92×`) and random decode `17.68` vs `6.04 GB/s` (`2.93×`).

---

## Supported CPUs & Runtime Dispatch

Cheetah probes CPU capabilities safely at runtime inside `cheetah_init()` (via baseline `CPUID` + `OSXSAVE` + `XGETBV` on x86-64, `getauxval(AT_HWCAP)` on Linux ARM, and platform defaults on macOS/Windows ARM64) and automatically selects the fastest safe backend across **7 CPU ISAs**:

| ISA Backend | `CheetahCpuIsa` | Arithmetic Kernel | Target Hardware |
| :--- | :--- | :--- | :--- |
| **AVX-512 + GFNI** | `CHEETAH_ISA_AVX512_GFNI` (`6`) | 512-bit ZMM `vgf2p8affineqb` (`0x11D`) / Pascal-conjugated `vgf2p8mulb`, `VPTERNLOGD`, 64 B `VMOVNTDQ` (5 isolated leaves) | AMD Zen 4/5, Intel Ice Lake / Tiger Lake / Rocket Lake / Sapphire Rapids+ |
| **AVX2 + GFNI** | `CHEETAH_ISA_AVX2_GFNI` (`4`) | 256-bit VEX `vgf2p8affineqb` (`0x11D`) / Pascal-conjugated `vgf2p8mulb` (`-mno-avx512*`, 0 EVEX, untouched) | Intel Alder Lake / Raptor Lake (no AVX-512), VMs without AVX-512, Zen 4/5 |
| **AVX-512 (No GFNI)** | `CHEETAH_ISA_AVX512` (`7`) | 512-bit ZMM `vpshufb` split-nibble LUT over `0x11D`, 32 ZMMs (`AVX512F+BW+VL`) | Intel Skylake-X / Cascade Lake / Cooper Lake, AVX-512 hosts without GFNI |
| **AVX2 (No GFNI)** | `CHEETAH_ISA_AVX2` (`3`) | 256-bit `vpshufb` register-fused Radix-4 split-nibble LUT over `0x11D` | Intel Haswell / Broadwell / Skylake / Coffee Lake, AMD Zen 1/2/3 |
| **SSSE3** | `CHEETAH_ISA_SSSE3` (`2`) | 128-bit `pshufb` register-fused Radix-4 split-nibble LUT over `0x11D` | Intel Core 2 / Nehalem / Sandy Bridge / Ivy Bridge, older x86-64 |
| **ARM NEON** | `CHEETAH_ISA_NEON` (`5`) | ARM64 baseline `PMULL.P8` deferred `0x1D` (`0x11D`) + guarded `EOR3` + `PMULL.8H` `GF(2^16)` (`0` `+crypto` flags) / ARMv7 `vtbl2_u8` | Apple Silicon (`apple-m3`, M1–M4), NVIDIA GB300 (`neoverse-v2`), AWS Graviton / Neoverse, Raspberry Pi 3/4/5, Snapdragon ARM64 |
| **Scalar C++20** | `CHEETAH_ISA_SCALAR` (`1`) | 64-bit XOR + `0x11D` byte-table lookup | RISC-V, PowerPC, s390x, LoongArch, WebAssembly, any C++20 CPU |

- **Zero 128-bit / 256-bit regression & zero-`SIGILL` compilation discipline**: all high-level C++ orchestration and STL translation units compile strictly at the platform's baseline ISA (on x86-64: baseline SSE2 via `-march=x86-64 -mno-avx -mno-avx2 -mno-avx512* -mno-gfni -mno-ssse3 -mno-sse4a -mno-bmi -mno-bmi2 -mno-popcnt`, rejecting `-msse2avx`). Both 512-bit backends (`CHEETAH_ISA_AVX512_GFNI` and `CHEETAH_ISA_AVX512`) are strictly isolated behind runtime `AVX512F+BW+VL` + `XCR0 & 0xE6 == 0xE6` gating and audited in CI by `tests/audit_isa.py` against `cheetah_isa_manifest.json` for baseline SSE2 purity (`0` post-SSE2/VEX/EVEX/BMI/GFNI instructions in baseline objects), `0` `.text` COMDATs and `0` weak functions in every SIMD leaf object, `0` `.init_array` static constructors across all library objects, exact `38/38` exported C ABI symbols (`33` `CHEETAH_1.0` + `5` `CHEETAH_1.1`), and `0` diagnostic/test-hook symbol leaks when built hooks-OFF.
- **High throughput even without GFNI**:
  - **Plain 512-bit `AVX-512` (`CHEETAH_ISA_AVX512 = 7`, no GFNI):** outperforms non-GFNI `AVX2` by **`1.17×–2.10×`** on encode (`1.16×–1.56×` on `1e` Shard-EC) across the `1T` `results/cheetah_isa_sweep.csv` sweep (`10+4 1408 B 1T`: **`63.02`** vs `29.98 GB/s` **`2.10×`** encode, **`12.55`** vs `8.68 GB/s` **`1.45×`** `1e` Shard-EC; `16+4 64 KiB 1T`: **`60.01`** vs `33.45 GB/s` **`1.79×`** encode, **`41.86`** vs `26.81 GB/s` **`1.56×`** `1e` Shard-EC; `192+64 4 KiB 1T`: **`21.56`** vs `14.00 GB/s` **`1.54×`**; `3,072+1,024 4 KiB 1T`: **`10.18`** vs `7.21 GB/s` **`1.41×`**; `65,537+1,000 4 KiB 1T`: **`9.09`** vs `7.51 GB/s` **`1.21×`**), and in `results/cheetah_phase3_r2_highlights.json` reaches **`134.29`** vs `96.84 GB/s` (**`1.39×`**) on `3,072+1,024 4 KiB 64T` (`53.73` vs `53.19 GB/s`, `1.01×`, on `65,537+1,000 4 KiB 64T` — `1.01×–2.10×` overall; see [benchmark_tables.md](benchmark_tables.md)).
  - **Non-GFNI `AVX2` (`CHEETAH_ISA_AVX2 = 3`):** register-fused Radix-4 butterflies, tiled portable `R0` kernels, bit-sliced Shard-EC projection/evaluation, and subset-chunk dispatch sustain **`212.87 / 151.16 / 150.78 GB/s`** (enc / burst / 4-loss; `197.47` rand, `64T`; `1T` `35.48` enc) on `16+4 (64 KiB)`, `73.35 / 67.33 / 98.93 GB/s` on `3,072+1,024 (4 KiB, 64T)`, `51.02 / 41.68 / 55.11 GB/s` on `49,152+16,384 (4 KiB, 64T)`, `39.29 / 38.14 / 110.75 GB/s` (`64T`) at `131K`, `21.76 / 21.23 / 89.30 GB/s` (`64T`) at `1M`, `20.50 / 18.69 / 74.94 GB/s` (`64T`, `1T` 4-loss `4.88 GB/s`) at `4M (1 KiB)`, **`11.47 / 9.89 / 36.28 GB/s` (`64T`) at `16.7M (2^24)`**, **`102.11 GB/s`** verify / `98.87` enc / `116.22` `0e` / `36.99` `1e` / `27.30 GB/s` mix on `10+4 (64 KiB, 64T)` (`29.97` enc / `28.11` ver / `22.47` `1e` / `10.84` mix at `1T`), and **`158.11 GB/s`** fused Shard-EC verify (`129.85 GB/s` encode, `71.80 GB/s` `1e` correct) on `12,288+4,096 (4 KiB, 64T)` (see [results/stage3_avx2_nogfni.csv](../results/stage3_avx2_nogfni.csv), [results/shard_ec_benchmarks.csv](../results/shard_ec_benchmarks.csv), and [benchmark_tables.md](benchmark_tables.md)).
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
- **Direct `GF(2^8)` SIMD & Parity-Update Optimization Insights:**
  - Correspondence with Jeff Reid (`<jeffareid@jeffareid.net>`).
- **Leopard-RS (API Heritage & Reference Benchmarks):**
  - Christopher A. Taylor (`catid`), [github.com/catid/leopard](https://github.com/catid/leopard).

---

## License

BSD-3-Clause — see [License.md](../License.md).
