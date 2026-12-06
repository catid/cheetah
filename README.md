# Cheetah-RS

**High-throughput, zero-dependency Reed–Solomon erasure coding for C11 and C++20.**

Cheetah recovers up to **16,777,216 (`2^24`) total shards** (`1 <= K`, `K + R <= 16,777,216`) with exact Maximum Distance Separable (MDS) fault tolerance: any `K` surviving shards out of `K + R` reconstruct all lost data bit-for-bit. Built around **Subfield-Collapsed Tower-LCH** (`PhiLCH16` over `GF(2^16)` up to `65,536` shards and **Double-Subfield-Collapsed `PhiLCH32`** over `GF(2^32)` up to `16,777,216` shards) and **Frobenius-Folded Additive FFT (`FAFFT + LCH`)**, Cheetah reduces large-field erasure coding into cache-blocking `GF(2^8)` arithmetic and dispatches automatically at runtime across `AVX2+GFNI`, `AVX2`, `SSSE3`, `ARM NEON`, and portable `Scalar` C++20 — with **100% pure-`(K, R)` bit-exact wire compatibility across every CPU architecture, ISA, thread count, and shard size**.

> **Deep dive:** For a self-contained, first-principles mathematical guide with full derivations, equations, diagrams, and code-to-math mapping, see **[math.md](math.md)**.

---

## Features

- **Full `N = 1 .. 16,777,216 (2^24)` exact MDS coverage**: spans small packet/QUIC FEC, distributed object storage, multi-gigabyte archival stripes, and ultra-wide `131K..16.7M` stripes — exceeding the traditional 16-bit Reed–Solomon `65,536`-shard ceiling by **256×** behind one unified API.
- **CPU-agnostic fast algorithms**: combines Direct Cauchy / RAID-5 / RAID-6 fastpaths (`N <= 65,536`), Native `GF(2^8)` Pruned LCH-FFT (`N <= 256`, with 1-pass streaming barycentric repair for up to `12` losses), Subfield-Collapsed Quadratic Tower-LCH (`PhiLCH16`, `N <= 65,536`, with 1-pass streaming barycentric repair for up to `16` losses and zero-overhead high-rate/spillover encoding), Double-Subfield-Collapsed Quartic Tower-LCH (`PhiLCH32`, `N <= 16,777,216`), and Pure-`GF(2^8)` Frobenius-Folded Additive FFT (`FAFFT + LCH`, Deg-2 Hasse up to `N = 32,896`, Deg-4 Variant 4B up to `65,536` and Variant 4C up to `4,194,304`). See [math.md](math.md).
- **Runs on every CPU with runtime ISA dispatch**: x86-64 (`AVX2+GFNI`, `AVX2` without GFNI, `SSSE3`), ARM64 / ARM32 (`NEON` on Apple Silicon, Raspberry Pi, AWS Graviton), and portable `Scalar` C++20 (RISC-V, PowerPC, s390x, LoongArch, WebAssembly, or any C++20 target).
- **100% pure-`(K, R)` bit-exact cross-ISA wire format**: every engine policy — **including `CHEETAH_ENGINE_AUTO`** and every explicit engine (`DIRECT` .. `FAFFT_DEG4`) — selects a frozen canonical wire descriptor strictly from `(K, R)` and the selected `CheetahEngine` alone. Any two peers using the same `CheetahEngine` policy (e.g., both `CHEETAH_ENGINE_AUTO`, both `CHEETAH_ENGINE_TOWER_LCH`, or both `CHEETAH_ENGINE_FAFFT`) decode bit-for-bit identically across all CPUs, ISAs (`AVX2+GFNI`, `AVX2`, `SSSE3`, `NEON`, `Scalar`), thread counts (`1T`, `MT`, or `num_threads=0`), and buffer sizes.
- **Zero dynamic heap allocations on hot paths**: reusable `CheetahPlan` + caller-owned 64-byte aligned workspace.
- **Thread-safe & topology-aware**: concurrent calls on a shared `const CheetahPlan*` (lock-free at `1T`) plus optional CCD-aware multi-threading (`num_threads > 1` or `0` for hardware auto-tuning).
- **Clean C11 & C++20 APIs**: Leopard-style one-shot C functions (`cheetah_encode` / `cheetah_decode`), reusable Plan API (`cheetah_plan_*`), and ergonomic header-only RAII C++20 wrapper (`include/cheetah.hpp`).
- **Permissive BSD-3-Clause license** with zero external library dependencies.

---

## How Cheetah Works

Cheetah's performance comes from **architecture-agnostic finite-field algebra and cache-hierarchy blocking**, reducing large-field (`GF(2^16)` and `GF(2^32)`) Reed–Solomon transforms into `GF(2^8)` arithmetic and cache-resident sub-transforms:

- **Double-Subfield-Collapsed `PhiLCH32` (`N = 65,537 .. 16,777,216`):** Representing `GF(2^32)` as a quartic Artin–Schreier tower `GF(2^8)[u][v]` with a Frobenius-aligned Cantor basis collapses **`16` subfield-collapsed stages** (`8` pure 1-byte `GF(2^8)` stages + `8` pure 2-byte `GF(2^16)` stages, leaving `m - 16 <= 8` `GF(2^32)` stages), pairing a zero-log-table subproduct-tree general erasure locator with dual-Lagrange + conditional barycentric low-loss repair (`E_d <= 4`) all the way to **`16.7M` (`2^24`) shards**.
- **Subfield-Collapsed Quadratic Tower-LCH (`PhiLCH16`, `N = 257 .. 65,536`):** Representing `GF(2^16)` as an Artin–Schreier quadratic tower over `GF(2^8)` collapses **8 of 16 transform stages** into plane-decoupled `GF(2^8)` butterflies (fused up to Radix-8), paired with `O(N log R)` / `O(N log K)` block transforms, spillover-aware encoding without full-codeword fallback, an `O(N log N)` FWHT erasure locator, 1-pass streaming barycentric repair (`E_d <= 16` losses), and single-block coset recovery.
- **Frobenius-Folded Additive FFT (`FAFFT + LCH`, `N = 257 .. 4,194,304`):** Representing `K` symbols as a polynomial with subfield `GF(2^8)` coefficients exploits Frobenius conjugate symmetry to factor 16-bit (`N <= 32,640` ordinary orbits, extended via Multiplicity-2 Hasse derivatives to `N = 32,896`) and Degree-4 32-bit (`4B <= 65,536`, `4C <= 4,194,304`) transforms into **100% pure-`GF(2^8)` butterfly stages** and cache-friendly `2×128`-point lower sub-transforms per nonzero coset.
- **Small-Codeword Engines (`N <= 256`):** Dispatches to Direct Cauchy Matrix / RAID-5 / RAID-6 fastpaths for low parity (`R <= 4` or `K <= 4`), and Native `GF(2^8)` Pruned LCH-FFT (with `E_d <= 12` streaming barycentric repair) otherwise.

![Cheetah Architecture: Pure-(K, R) Wire-Invariant Dispatch up to 16.7M Shards & Subfield-Collapsed Pipelines](docs/charts/fafft_architecture.png)

### Why Cheetah Is Faster Than Leopard's LCH-FFT (in Simple Terms)

1. **The bottleneck in Leopard's `GF(2^16)` LCH-FFT (`FF16`):** Classic 16-bit LCH-FFT hits a hard algebraic ceiling at `N = 65,536 (2^16)` shards, and above `256` shards its butterflies perform general 16-bit finite-field multiplies (~4× the work of an 8-bit multiply). On large `1–4 GiB` stripes—especially during multi-pass erasure decoding or large-`m` blocks—the active working set exceeds CPU L3 cache and causes heavy DRAM traffic across 64 cores.
2. **How Subfield-Collapsed Tower-LCH (`PhiLCH16` & `PhiLCH32`) beats it:** Cheetah represents `GF(2^16)` as a 2-byte quadratic tower (`PhiLCH16`) and `GF(2^32)` as a 4-byte quartic tower (`PhiLCH32`) over `GF(2^8)` using a Frobenius-aligned Cantor basis: **`PhiLCH16` collapses 8 of 16 stages into pure 8-bit `GF(2^8)` multiplies**, while **`PhiLCH32` collapses 16 stages into subfields (`8` pure `GF(2^8)` + `8` pure `GF(2^16)`, leaving at most `8` `GF(2^32)` stages)**. On `1–4 GiB` stripes (`S = 64 KiB`, 64T), `PhiLCH16` pairs L2/L3 live-set tiling, an `O(N log N)` FWHT erasure locator, 1-pass streaming barycentric repair (`E_d <= 16` losses), and single-block coset repair to deliver **`3.81×–5.88×` faster encode** and **`3.77×–8.88×` faster max-data decode** than Leopard 2 GFNI across the `r = 0.75` scaling sweep (up to **`19.0×`** faster decode vs Leopard v1), and up to **`6.50×` encode** (and **`25.00×` decode vs Leopard v1**) including the `50%`-rate `2 GiB` archival workload (`16,448+16,448`) — while `PhiLCH32` (with subproduct-tree general locator and `E_d <= 4` dual-Lagrange + conditional barycentric repair) scales cleanly 256× past the `2^16` ceiling to **`16.7M` (`2^24`) shards**.
3. **How Frobenius-Folded Additive FFT + LCH (`FAFFT + LCH`) beats it:** Cheetah's `FAFFT` engine **still uses LCH-FFT on the inside**, wrapped in Frobenius folding on the outside. Frobenius folding mathematically factors the transform into **255 nonzero cosets—each running two independent 128-point pure-`GF(2^8)` lower LCH-FFTs—plus separate zero-coset Hasse handling when needed**, connected by a zero-multiply XOR twist. Every butterfly is **100% 8-bit `GF(2^8)` arithmetic** (zero 16-bit multiplies), and each coset's working set stays inside a single CCD's L2/L3 cache—achieving **`13.1×` faster measured throughput than Leopard 2 GFNI (`23.8×` vs Leopard v1)** on seeded uniform random-loss decode over 2 GiB (`24,672+8,224`: `27.7` vs `2.11` / `1.16 GB/s`).

For complete first-principles derivations, equations, butterfly diagrams, cache-blocking calculations, and a full code-to-math map, read **[math.md](math.md)**.

---

## Full-Range Scaling: `N = 16 (2^4)` to `16,777,216 (2^24)` Shards

> Measured on an idle **AMD Ryzen Threadripper 9980X (64C/128T, 8 CCDs × 32 MiB L3 = 256 MiB Agg-L3)** using `CHEETAH_ENGINE_AUTO` compiled strictly **256-bit VEX AVX2 + VEX GFNI (`-mno-avx512*`)**, `CLOCK_MONOTONIC_RAW` median of 7 runs (5 if `>= 150 ms`, 3 if `>= 800 ms`) after warmup, and bit-exact MDS verification on burst, seeded random, and 4-loss erasure masks. All values report **Goodput** (`K·S / t_median`, SI decimal GB/s); in the plotted `r = 0.75` sweep (`S = 64 KiB` / `4 KiB` / `1 KiB` / `512 B` / `256 B`), multi-core runs request 64 threads and auto-tune down to `6/8/16T` on `N = 16/32/64` (`64T` for all `N >= 128`; the additional `4 KiB` continuity probes at `N = 16` and `N = 64` in the linked CSV auto-tune to `1T`). Full 68-row verified dataset in [results/full_range_16m.csv](results/full_range_16m.csv).

![Cheetah Full-Range Scaling from 16 to 16.7M Shards (64T and 1T)](docs/charts/cheetah_full_range_16m.png)

### Beyond the `2^16` Ceiling — `131K` to `16.7M (2^24)` Highlights (`PhiLCH32`, `AVX2+GFNI`)

| Scale (`N`) | Configuration (`K + R`, `S`, Stripe) | `1T` Enc / Burst / Rand / 4-Loss (GB/s) | `64T` Enc / Burst / Rand / 4-Loss (GB/s) | `64T` WS |
| :--- | :--- | :---: | :---: | ---: |
| **131K (`2^17`)** | `98,304 + 32,768` (`r=0.75`, `4 KiB`, `512 MiB`) | 4.93 / 4.98 / 2.03 / 12.54 | **51.25 / 48.87** / 32.41 / **108.11** | 130.2 MiB |
| **131K (`2^17`)** | `125,829 + 5,243` (`r=0.96`, `4 KiB`, `512 MiB`) | 6.94 / 6.10 / 3.85 / 13.85 | **94.84 / 72.04** / 55.58 / **136.47** | 129.4 MiB |
| **1M (`2^20`)** | `786,432 + 262,144` (`r=0.75`, `4 KiB`, `4.0 GiB`) | 3.80 / 3.80 / 1.33 / 12.64 | **26.80 / 25.94** / 6.07 / **106.86** | 274.0 MiB |
| **1M (`2^20`)** | `1,006,632 + 41,944` (`r=0.96`, `4 KiB`, `4.0 GiB`) | 5.65 / 4.83 / 2.46 / 13.87 | **73.05 / 53.68** / 44.39 / **137.86** | 139.2 MiB |
| **4M (`2^22`)** | `3,145,728 + 1,048,576` (`r=0.75`, `1 KiB`, `4.0 GiB`) | 3.41 / 3.37 / 1.00 / 8.18 | **15.22 / 14.87** / 4.82 / **84.55** | 328.0 MiB |
| **4M (`2^22`)** | `4,026,531 + 167,773` (`r=0.96`, `512 B`, `2.0 GiB`) | 4.03 / 3.88 / 1.81 / 6.95 | **23.19 / 20.20** / 11.94 / **81.22** | 301.0 MiB |
| **8M (`2^23`)** | `6,291,456 + 2,097,152` (`r=0.75`, `512 B`, `4.0 GiB`) | 3.13 / 3.11 / 0.91 / 5.52 | **13.31 / 12.56** / 4.24 / **64.72** | 656.0 MiB |
| **16.7M (`2^24`)** | `12,582,912 + 4,194,304` (`r=0.75`, `256 B`, `4.0 GiB`) | 2.92 / 2.88 / 0.81 / 3.62 | **10.34 / 9.77** / 3.28 / **56.67** | 1,312.0 MiB |
| **16.7M (`2^24`)** | `16,106,127 + 671,089` (`r=0.96`, `256 B`, `4.0 GiB`) | 3.37 / 3.29 / 1.41 / 4.66 | **12.42 / 12.00** / 5.52 / **69.43** | 436.0 MiB |
| **16.7M (`2^24`)** | `16,777,152 + 64` (low-`R`, `64 B`, `1.0 GiB`) | 3.85 / 3.63 / 3.63 / 1.50 | **2.51 / 2.37** / 2.47 / **20.57** | 145.3 MiB |

See [docs/benchmark_tables.md](docs/benchmark_tables.md) for the complete power-of-2 sweep (`N = 2^4 .. 2^24`) and the non-GFNI `AVX2` portability spot-check ([results/stage3_avx2_nogfni.csv](results/stage3_avx2_nogfni.csv)) up to `16.7M` (`7.20 / 7.04 / 28.02 GB/s` 4-loss at `2^24` on `64T`).

---

## Benchmarks vs Upstream Leopard (v1 & v2) and Intel ISA-L (`N <= 65,536`)

> Measured apples-to-apples on an idle **AMD Ryzen Threadripper 9980X (64C/128T, 8 CCDs × 32 MiB L3 = 256 MiB Agg-L3)** using identical 64B-aligned buffers, `CLOCK_MONOTONIC_RAW` median of 3–9 runs (`>= 15` repeats for short unbatched calls) after warmup, and mandatory 5-pattern exact MDS verification before accepting every measurement. Primary timed decode measures shuffled max-data-erasure (`E_d = M`); secondary timed decode measures a seeded uniform random mask. All values report **Goodput** (`K·S / t_median`, SI decimal GB/s). Cheetah is compiled strictly **256-bit VEX AVX2 + VEX GFNI (`-mno-avx512*`)** on the benchmark host; full 1,304-row verified dataset in [results/vs_actual_leopard.csv](results/vs_actual_leopard.csv) and full tables in [docs/benchmark_tables.md](docs/benchmark_tables.md).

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

| `N` | `K` | Tier | Cheetah AUTO | Leopard v1 (AVX2) | Leopard 2 (AVX2) | Leopard 2 (256b GFNI) | Leopard 2 (AVX-512VL) | Cheetah vs Leo2-GFNI |
| ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 512 | 384 | L3-CCD | **115.01 / 76.54** | 49.90 / 17.45 | 32.47 / 63.61 | 51.48 / 77.51 | 32.09 / 67.44 | **2.23x / 0.99x** |
| 1,024 | 768 | L3-Agg | **143.75 / 74.89** | 25.81 / 15.74 | 26.90 / 61.10 | 68.16 / 79.11 | 23.01 / 67.10 | **2.11x / 0.95x** |
| 2,048 | 1,536 | L3-Agg | **148.60 / 80.39** | 25.84 / 18.72 | 25.76 / 52.74 | 32.11 / 72.23 | 25.98 / 57.56 | **4.63x / 1.11x** |
| 4,096 | 3,072 | L3-Agg | **100.95 / 58.28** | 29.33 / 10.77 | 27.68 / 37.47 | 34.00 / 43.55 | 24.97 / 38.31 | **2.97x / 1.34x** |
| 8,192 | 6,144 | DRAM | **67.95 / 44.25** | 23.84 / 4.52 | 26.13 / 12.36 | 31.01 / 25.85 | 24.66 / 21.78 | **2.19x / 1.71x** |
| 16,384 | 12,288 | 1 GiB DRAM | **62.99 / 44.18** | 14.26 / 2.77 | 13.93 / 10.86 | 16.52 / 11.72 | 12.03 / 10.61 | **3.81x / 3.77x** |
| 32,640 | 24,480 | 2 GiB DRAM | **47.33 / 36.08** | 7.44 / 2.35 | 7.39 / 5.60 | 8.65 / 5.46 | 6.97 / 5.48 | **5.47x / 6.61x** |
| 32,768 | 24,576 | 2 GiB DRAM | **51.06 / 34.19** | 7.15 / 2.37 | 7.46 / 5.58 | 8.69 / 6.02 | 7.44 / 5.71 | **5.88x / 5.68x** |
| 32,896 | 24,672 | 2 GiB DRAM | **34.58 / 28.11** | 5.00 / 1.48 | 4.76 / 2.92 | 6.28 / 3.17 | 5.84 / 3.20 | **5.50x / 8.88x** |
| 49,152 | 36,864 | 3 GiB DRAM | **30.13 / 25.08** | 5.02 / 1.85 | 5.12 / 3.65 | 6.33 / 3.92 | 5.66 / 3.83 | **4.76x / 6.40x** |
| 65,536 | 49,152 | 4 GiB DRAM | **31.17 / 27.55** | 5.42 / 2.15 | 5.42 / 4.36 | 6.72 / 4.70 | 6.17 / 4.67 | **4.64x / 5.86x** |

See [docs/benchmark_tables.md](docs/benchmark_tables.md) for the complete single-core (`1T` `4 KiB` & `64 KiB`), Packet/QUIC FEC, Distributed Object Storage (`Ceph`/`S3`), 50%-rate archival, and `16..16.7M` full-range tables.

---

## Small-Codeword Benchmarks (`N <= 256`) & Where Leopard 2 Is Faster

Cheetah's primary engineering focus is large-codeword (`N > 256` up to `16.7M`), multi-core, and DRAM-resident Reed–Solomon erasure coding. For complete transparency, the small-codeword (`N <= 256`) benchmarks against upstream Leopard v1/v2 and Intel ISA-L v2.31 are separated below:

![Single-Core Small-Codeword Scaling vs Leopard & ISA-L (N <= 256)](docs/charts/small_1t_vs_leopard.png)
![Small Realistic Workloads vs Leopard & ISA-L (Packet/QUIC FEC & Small Object Storage)](docs/charts/small_workloads_vs_leopard.png)

### Where Leopard 2 Is Faster

Across our apples-to-apples benchmark suite, upstream **Leopard 2** (particularly its hand-specialized 256-bit `GFNI` backend) outperforms Cheetah in the following regimes (exact verified numbers from [results/vs_actual_leopard.csv](results/vs_actual_leopard.csv)):

1. **Small-codeword `GF(2^8)` regime (`N <= 256`):** While Cheetah leads `10+4`..`16+4` packet FEC (`1.4 KiB`: `58.41–63.47` enc / `23.43–28.08` dec vs Leo2-GFNI `42.96–47.34` / `9.81–10.41 GB/s`) and beats Leopard on `1T` decode across `N = 16..256`, Leopard 2's hand-specialized `GF(2^8)` butterfly kernels (`T2/T8/T16/T32`) outperform Cheetah by `1.1x–3.3x` on many small-`N` `1T` encode and cold-DRAM small-stripe storage sizes:
   - `12+4` (`S=64 KiB`, warm, 1T): Cheetah `36.82 / 32.94` vs Leo2-GFNI `67.87 / 24.03 GB/s`
   - `64+16` (`S=1408 B`, warm, 1T): Cheetah `25.61 / 13.76` vs Leo2-GFNI `36.80 / 11.38 GB/s`
   - `200+50` (`S=1408 B`, warm, 1T): Cheetah `13.99 / 8.59` vs Leo2-GFNI `15.55 / 4.23 GB/s`
   - `10+4` (`S=64 KiB`, cold, MT): Cheetah `17.03 / 17.12` vs Leo2-GFNI `55.98 / 33.52 GB/s`
   - `16+4` (`S=64 KiB`, cold, MT): Cheetah `18.73 / 20.42` vs Leo2-GFNI `52.30 / 34.94 GB/s`
   - `64+16` (`S=64 KiB`, cold, MT): Cheetah `55.92 / 55.40` vs Leo2-GFNI `44.18 / 63.45 GB/s`
2. **Select mid-size `S = 64 KiB` single-core (`1T`) encode cells (`N = 512..2,048`):** Cheetah sweeps all `S = 4 KiB` `1T` cells across `N = 512..65,536` and all `1T` decode cells across `N = 512..65,536`, while Leopard 2 (`leopard2_gfni`) narrowly edges out Cheetah on `1T` encode by `1.09x–1.12x` on three `S = 64 KiB` points:
   - `384+128` (`S=64 KiB`, warm, 1T): Leo2-GFNI enc `10.82` vs Cheetah `9.77 GB/s` (**1.11x**; Cheetah wins decode `6.39` vs `4.60 GB/s`)
   - `1536+512` (`S=64 KiB`, warm, 1T): Leo2-GFNI enc `7.05` vs Cheetah `6.32 GB/s` (**1.12x**; Cheetah wins decode `4.41` vs `3.73 GB/s`)
   - `256+256` (`S=64 KiB`, warm, 1T): Leo2-GFNI enc `7.48` vs Cheetah `6.87 GB/s` (**1.09x**; Cheetah wins decode `7.02` vs `4.99 GB/s`)
3. **Isolated `N > 256` multi-core cells where a Leopard 2 backend leads:**
   - `1000+250` (`S=1408 B`, warm, MT): Cheetah `27.92 / 13.13` vs Leo2-GFNI `32.31 / 7.22 GB/s` (Leo2-AVX2 `25.29 / 7.83 GB/s`)
   - `256+256` (`S=4 KiB`, warm, MT): Cheetah `28.98 / 21.91` vs Leo2-GFNI `29.04 / 5.89 GB/s` (Leo2-AVX2 `30.69 / 6.05 GB/s`)
   - `3072+1024` (`S=4 KiB`, warm, MT): Cheetah `50.01 / 30.01` vs Leo2-GFNI `51.13 / 14.18 GB/s`
   - `768+256` (`S=64 KiB`, warm, MT): Cheetah `143.75 / 74.89` vs Leo2-GFNI `68.16 / 79.11 GB/s` (Cheetah wins encode `2.11x` and seeded random decode `59.23` vs `36.04 GB/s`)

---

## Supported CPUs & Runtime Dispatch

Cheetah probes CPU capabilities safely at runtime inside `cheetah_init()` (via baseline `CPUID` + `OSXSAVE` + `XGETBV` on x86-64, `getauxval(AT_HWCAP)` on Linux ARM, and platform defaults on macOS/Windows ARM64) and automatically selects the fastest safe backend:

| ISA Backend | `CheetahCpuIsa` | Arithmetic Kernel | Target Hardware |
| :--- | :--- | :--- | :--- |
| **AVX2 + GFNI** | `CHEETAH_ISA_AVX2_GFNI` | 256-bit VEX `vgf2p8mulb` / `vgf2p8affineqb` (`-mno-avx512*`) | AMD Zen 4/5, Intel Ice Lake / Alder Lake / Raptor Lake / Sapphire Rapids+ |
| **AVX2 (No GFNI)** | `CHEETAH_ISA_AVX2` | 256-bit `vpshufb` split-nibble LUT over `0x11B` | Intel Haswell / Broadwell / Skylake / Coffee Lake, AMD Zen 1/2/3 |
| **SSSE3** | `CHEETAH_ISA_SSSE3` | 128-bit `pshufb` split-nibble LUT over `0x11B` | Intel Core 2 / Nehalem / Sandy Bridge / Ivy Bridge, older x86-64 |
| **ARM NEON** | `CHEETAH_ISA_NEON` | 128-bit `vqtbl1q_u8` (AArch64) / `vtbl2_u8` (ARMv7) split-nibble LUT | Apple Silicon (M1–M4), Raspberry Pi 3/4/5, AWS Graviton, Snapdragon ARM64 |
| **Scalar C++20** | `CHEETAH_ISA_SCALAR` | 64-bit XOR + `0x11B` byte-table lookup | RISC-V, PowerPC, s390x, LoongArch, WebAssembly, any C++20 CPU |

- **High throughput even without GFNI**: on non-GFNI `AVX2` (`CHEETAH_ISA_AVX2`), Cheetah sustains `104.49 / 88.36 GB/s` on `16+4 (64 KiB, resolved 8T)`, `31.21 / 33.17 / 61.33 GB/s` (enc / burst / 4-loss, `64T`) at `131K`, `13.99 / 14.79 / 60.95 GB/s` (`64T`) at `1M`, and **`7.20 / 7.04 / 28.02 GB/s` (`64T`) at `16.7M (2^24)`** (see [results/stage3_avx2_nogfni.csv](results/stage3_avx2_nogfni.csv) and [docs/benchmark_tables.md](docs/benchmark_tables.md)).
- **Zero-`SIGILL` compilation discipline**: all high-level C++ orchestration and STL translation units compile strictly at the platform's baseline ISA (on x86-64: `-mno-avx -mno-avx2 -mno-gfni -mno-ssse3 -mno-bmi -mno-bmi2 -mno-popcnt`). Only isolated, pure-POD, zero-STL leaf kernel files receive per-file SIMD flags, guaranteeing zero COMDAT symbol poisoning on older CPUs.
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

### Integrating via CMake

```cmake
add_subdirectory(cheetah)
target_link_libraries(your_target PRIVATE cheetah::cheetah)
```

Downstream targets only include `cheetah.h` or `cheetah.hpp` and do **not** require special CPU architecture or SIMD compiler flags.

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

**API Contract & Edge Cases:**
- **Global & Engine Domain Errors:** `K == 0` or `K + R > 16,777,216` returns `CHEETAH_INVALID_COUNTS`. Requesting an explicit engine outside its algebraic domain (e.g., `CHEETAH_ENGINE_GF256_LCH` at `N > 256`, `CHEETAH_ENGINE_FAFFT_DIRECT` at `N > 32,896`, `CHEETAH_ENGINE_DIRECT` at `N > 65,536`, or `CHEETAH_ENGINE_FAFFT` / `CHEETAH_ENGINE_FAFFT_DEG4` at `N > 4,194,304`) returns `CHEETAH_UNSUPPORTED`.
- **Zero-Parity (`R = 0`):** `CHEETAH_ENGINE_AUTO` and non-FAFFT engines accept `R = 0` with zero workspace and zero parity computation, while still validating all `K` original shard pointers (returning `CHEETAH_NEED_MORE_DATA` on decode if any original is `NULL`); explicit `FAFFT*` engines reject `R = 0` with `CHEETAH_UNSUPPORTED`.

See [examples/basic_c_api.cpp](examples/basic_c_api.cpp), [examples/cpp_example.cpp](examples/cpp_example.cpp), and [examples/multithreaded_example.cpp](examples/multithreaded_example.cpp) for complete runnable programs.

---

## Credits & References

Cheetah builds directly on decades of foundational research in binary-field additive FFTs, Frobenius folding, and fast Reed–Solomon erasure decoding. We gratefully credit the authors of these algorithms:

- **Frobenius Additive FFT (FAFFT):**
  - Wen-Ding Li, Ming-Shing Chen, Po-Chun Kuo, Chen-Mou Cheng, and Bo-Yin Yang, *"Frobenius Additive Fast Fourier Transform,"* ISSAC '18, pp. 263–270, 2018 ([arXiv:1802.03932](https://arxiv.org/abs/1802.03932), [DOI: 10.1145/3208976.3208998](https://doi.org/10.1145/3208976.3208998)), generalizing:
  - Joris van der Hoeven and Robin Larrieu, *"The Frobenius FFT,"* ISSAC '17, pp. 437–444, 2017 ([authors' page](https://www.texmacs.org/joris/ffft/ffft.html), [DOI: 10.1145/3087604.3087633](https://doi.org/10.1145/3087604.3087633)).
- **LCH-FFT Novel Basis & Fast Erasure Decoding:**
  - Sian-Jheng Lin, Wei-Ho Chung, and Yunghsiang S. Han, *"Novel Polynomial Basis and Its Application to Reed–Solomon Erasure Codes,"* FOCS 2014, pp. 316–325 ([arXiv:1404.3458](https://arxiv.org/abs/1404.3458)).
  - Sian-Jheng Lin, Tareq Y. Al-Naffouri, Yunghsiang S. Han, and Wei-Ho Chung, *"Novel Polynomial Basis With Fast Fourier Transform and Its Application to Reed–Solomon Erasure Codes,"* IEEE Trans. Information Theory, vol. 62, no. 11, pp. 6284–6299, 2016 ([DOI: 10.1109/TIT.2016.2608892](https://doi.org/10.1109/TIT.2016.2608892)).
  - Chao Chen, Sian-Jheng Lin, Nianqi Tang, Yunghsiang S. Han, Suihua Cai, Leilei Yu, Zhongwei Li, Baoming Bai, and Bo Bai, *"Two Fast Erasure Decoding Algorithms for Reed–Solomon Codes Based on LCH-FFT,"* IEEE Trans. Information Theory, vol. 72, no. 6, pp. 3784–3798, 2026 ([DOI: 10.1109/TIT.2026.3685291](https://doi.org/10.1109/TIT.2026.3685291)).
- **Additive FFT Foundations:**
  - David G. Cantor, *"On Arithmetical Algorithms over Finite Fields,"* J. Combinatorial Theory, Series A, vol. 50, no. 2, pp. 285–300, 1989 ([DOI: 10.1016/0097-3165(89)90020-4](https://doi.org/10.1016/0097-3165(89)90020-4)).
  - Shuhong Gao and Todd Mateer, *"Additive Fast Fourier Transforms Over Finite Fields,"* IEEE Trans. Information Theory, vol. 56, no. 12, pp. 6265–6272, 2010 ([DOI: 10.1109/TIT.2010.2079016](https://doi.org/10.1109/TIT.2010.2079016)).
- **Reed–Solomon Codes & Hasse Derivatives:**
  - Irving S. Reed and Gustave Solomon, *"Polynomial Codes over Certain Finite Fields,"* J. SIAM, vol. 8, no. 2, pp. 300–304, 1960 ([DOI: 10.1137/0108018](https://doi.org/10.1137/0108018)).
  - Helmut Hasse, *"Theorie der höheren Differentiale in einem algebraischen Funktionenkörper mit vollkommenem Konstantenkörper bei beliebiger Charakteristik,"* Crelle's Journal, vol. 175, pp. 50–54, 1936 ([DOI: 10.1515/crll.1936.175.50](https://doi.org/10.1515/crll.1936.175.50)).
- **Leopard-RS (API Heritage & Reference Benchmarks):**
  - Christopher A. Taylor (`catid`), [github.com/catid/leopard](https://github.com/catid/leopard).

---

## License

BSD-3-Clause — see [License.md](License.md).
