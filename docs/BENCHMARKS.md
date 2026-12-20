# Cheetah — Architecture, Benchmarks & Full Evidence

> **Navigation:** [Overview](../README.md) · [Curated Benchmark Tables](benchmark_tables.md) · [Math in 5 Minutes](../math.md) · [Full Proofs](../math_details.md) · [Implementation & SIMD Details](../code_details.md) · [Changelog](../CHANGELOG.md)

Cheetah encodes, decodes, verifies, locates, and atomically self-heals stripes up to **16,777,216 (`2^24`) total shards** (`1 <= K`, `K + R <= 16,777,216`) with exact Maximum Distance Separable (MDS) fault tolerance over the standard primitive Reed–Solomon base field **`GF(2^8)` (`0x11D`, $`x^8 + x^4 + x^3 + x^2 + 1`$, generator `0x02`)**: any `K` surviving shards out of `K + R` reconstruct all lost data bit-for-bit, and any combination of `e` unknown corrupted shards plus `s` known erasures satisfying **`2e + s <= R`** is located and repaired bit-for-bit using the **exact same canonical wire format (`0` extra parity bytes)**. Built around **Subfield-Collapsed Tower-LCH** (`PhiLCH16` over `GF(2^16)` up to `65,536` shards and **Double-Subfield-Collapsed `PhiLCH32`** over `GF(2^32)` up to `16,777,216` shards), Cheetah collapses the upper stages of large-field transforms into cache-resident `GF(2^8)` and `GF(2^16)` arithmetic and dispatches automatically at runtime across **7 CPU ISAs** — **`AVX-512+GFNI` (512-bit)**, **`AVX2+GFNI` (256-bit)**, **`AVX-512` (512-bit, non-GFNI)**, **`AVX2`**, **`SSSE3`**, **`ARM64/ARM32 NEON`** (baseline `ARMv8.0-A` polynomial multiplies plus runtime-upgraded `SHA3` 3-way XOR and scalable `SVE2`, validated across `ARMv8.0-A`, Linux `Neoverse-V2`, and Apple Silicon `M4 Max` / `M5 Max`), and portable **`Scalar`** C++20.

Across the certified idle **AMD Ryzen Threadripper 9980X** benchmark suite, Cheetah sustains:
- **`535.3 GB/s`** 8-core warm encode (**`1.41×`** vs 512-bit Intel ISA-L; **`437.3 GB/s`**, **`1.72×`** at `64 KiB`) and **`1,204.8 GB/s`** (`1.20 TB/s`, **`2.16×`**) 8-core warm 1-loss repair on `RS(10+6)` (`256 KiB` shards, `DIRECT`, [results/cheetah_10plus6_shootout_9980x.csv](../results/cheetah_10plus6_shootout_9980x.csv));
- **`1,637.2 GB/s`** (`8.24×` vs full re-encoding, `10+6` `1 MiB` `8T`) and **`1,420.0 GB/s`** (`63.0×`, `1,000+64` `4 KiB` `1T`) on `0 B`-workspace delta parity updates ([results/cheetah_v11_odd_s_update.csv](../results/cheetah_v11_odd_s_update.csv)), plus **`1,820.55 GB/s`** (`8,192+64`, `1,408 B`, `U = 61`, `1T`) and **`150.70 GB/s`** (`8,192+1,024`, `64 KiB`, `U = 32`, `1T`) on specialized Cantor `GF(2^16)` batch updates;
- **`1,883.61 GB/s` (`1.88 TB/s`)** 1-erasure repair (`decode_1e`, `s = 1`) and **`1,360.14 GB/s` (`1.36 TB/s`)** `0 B`-workspace clean codeword scrub (`1,320.29 GB/s` `0e` self-heal) on `10+4` (`1 MiB`, `64T`, [results/shard_ec_benchmarks.csv](../results/shard_ec_benchmarks.csv));
- **`553.60 GB/s`** multi-core encode (`256+64`, `64 KiB`, `64T`, [results/vs_actual_leopard.csv](../results/vs_actual_leopard.csv)), **`637.68 GB/s`** 4-loss decode (`192+64`, `64 KiB`, `64T`, [results/full_range_16m.csv](../results/full_range_16m.csv)), and **`156.08 GB/s`** single-core encode on `12+4` (`1,408 B`, `1T`, [results/cheetah_wave3_highlights.csv](../results/cheetah_wave3_highlights.csv); `157.47 GB/s` on `16+4`, `1,408 B`, `1T` in `vs_actual_leopard.csv`);
- **`332.99 GB/s`** encode on `1,048,512+64` (`64 B`, `16T`), **`158.04 GB/s`** encode on `16,777,152+64` (`64 B`, `63T`; `155.00 GB/s` at `64T` in `full_range_16m.csv`), and **`98.24 GB/s`** (`e = 1,056`) / **`93.79 GB/s`** (`e = 2,048`) wide `PhiLCH32` recovery on `94,208+4,096` (`64 KiB`, `63T`) in [results/cheetah_wave3_highlights.csv](../results/cheetah_wave3_highlights.csv). `CHEETAH_ENGINE_AUTO` selects an engine deterministically from `(K, R)` alone, and each engine produces bit-identical parity across all 7 CPU ISAs and any thread count (certified against [`tests/wire_vectors.json`](../tests/wire_vectors.json); callers forcing a non-default engine such as `CHEETAH_ENGINE_DIRECT` on `10+6` must retain that same engine when decoding persisted parity).

### Contents

- [RS(10+6) Shootout vs 512-Bit Intel ISA-L (`32 KiB .. 4 MiB`)](#rs106-shootout-vs-512-bit-intel-isa-l-32-kib--4-mib)
- [Incremental Parity Updates, Guarded Cantor Batches & Unpadded Shard Lengths (`1 / 2 / 4 B`)](#incremental-parity-updates-guarded-cantor-batches--unpadded-shard-lengths-1--2--4-b)
- [How Cheetah Works](#how-cheetah-works)
- [Full-Range Scaling: `N = 16 (2^4)` to `16,777,216 (2^24)` Shards](#full-range-scaling-n--16-24-to-16777216-224-shards)
  - [High-Rate Small-Loss Recovery Highlights](#high-rate-small-loss-recovery-highlights)
  - [Deferred-Shear High-Rate & Subfield-Factored Repair Highlights](#deferred-shear-high-rate--subfield-factored-repair-highlights)
  - [Small-Stripe, Prepared-Repair, Wide-`q=2048` & Residual Shard-EC Highlights](#small-stripe-prepared-repair-wide-q2048--residual-shard-ec-highlights)
- [Shard-Level Error Detection & Self-Healing (`verify`, `locate`, `correct`)](#shard-level-error-detection--self-healing-verify-locate-correct)
- [Benchmarks vs Upstream Leopard (v1 & v2) and Intel ISA-L (`N <= 65,536`)](#benchmarks-vs-upstream-leopard-v1--v2-and-intel-isa-l-n--65536)
- [Small-Codeword Benchmarks (`N <= 256`) & Where Leopard 2 or ISA-L Is Faster](#small-codeword-benchmarks-n--256--where-leopard-2-or-isa-l-is-faster)
  - [Where Leopard 2 or Intel ISA-L Is Faster](#where-leopard-2-or-intel-isa-l-is-faster)
- [Verified ARM64 Performance (Linux Neoverse-V2 & Apple Silicon M5 Max / M4 Max)](#verified-arm64-performance-linux-neoverse-v2--apple-silicon-m5-max--m4-max)
- [Supported CPUs & Runtime Dispatch](#supported-cpus--runtime-dispatch)
- [Credits & References](#credits--references)

---

## RS(10+6) Shootout vs 512-Bit Intel ISA-L (`32 KiB .. 4 MiB`)

Measured on an idle pinned **AMD Ryzen Threadripper 9980X** (`GCC 13.3 -O3`, `PGO=OFF`, `LTO=OFF`, verified `ec_encode_data_avx512_gfni` 512-bit ISA-L dispatch) across `1,320` certified rows in [results/cheetah_10plus6_shootout_9980x.csv](../results/cheetah_10plus6_shootout_9980x.csv): `600` Cheetah rows from complete full-5-size (`32 KiB..4 MiB`) invocations for `1T` (`CPU 2`, `--reps 21`, `360` rows) and `8T` (`CCD0 CPUs 0–7`, `--reps 31`, `240` rows) paired against `720` retained Intel ISA-L Cauchy (`gf_gen_cauchy1_matrix`) reference rows measured on the same 9980X host. Note that `CHEETAH_ENGINE_AUTO` selects `GF256_LCH` on `10+6`, whereas the summary table below benchmarks forced `CHEETAH_ENGINE_DIRECT` (`cheetah_direct`; both `cheetah_direct` and `cheetah_auto` rows appear in the CSV). For every cell, Intel ISA-L is credited with `max(isal_unchunked, isal_best_chunked)` across chunk sizes `4 KiB..32 KiB`, and both libraries' complete per-stripe decode operations are timed end-to-end (`cheetah_plan_decode` vs `gf_invert_matrix` + `ec_init_tables` + `ec_encode_data`), including whatever matrix preparation or direct XOR recovery each implementation requires. *"Warm"* measures repeated iterations over a single allocated stripe (at `S = 4 MiB`, `(10 + 6) * 4 MiB = 64 MiB` exceeds a single CCD's `32 MiB` L3 slice and spills into cross-CCD L3/DRAM), whereas *"Cold"* rotates across disjoint stripes exceeding aggregate LLC.

![Cheetah vs 512-Bit Intel ISA-L RS(10+6) Shootout](charts/cheetah_10plus6_vs_isal.png)

### `RS(10+6)` `AVX-512+GFNI` Summary (`Cheetah DIRECT` vs Best 512-Bit Intel ISA-L, GB/s)

| Mode & Threads | Operation | `32 KiB` | `64 KiB` | `256 KiB` | `1 MiB` | `4 MiB` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Warm `1T`** | Encode | **62.5** / 46.6 (`1.34×`) | **70.3** / 43.9 (`1.60×`) | **71.2** / 38.3 (`1.86×`) | **71.7** / 38.4 (`1.87×`) | **44.3** / 16.8 (`2.64×`) |
| **Warm `1T`** | 6-Loss Decode | **64.4** / 31.1 (`2.07×`) | **70.4** / 32.9 (`2.14×`) | **71.2** / 33.1 (`2.15×`) | **58.7** / 26.2 (`2.24×`) | **44.4** / 15.1 (`2.93×`) |
| **Warm `8T`** | Encode | 229.0 / **280.5** (`0.82×`) | **437.3** / 254.4 (`1.72×`) | **535.3** / 379.5 (`1.41×`) | **408.7** / 301.2 (`1.36×`) | **58.3** / 41.2 (`1.42×`) |
| **Warm `8T`** | 6-Loss Decode | **267.7** / 91.6 (`2.92×`) | **374.5** / 140.8 (`2.66×`) | **412.5** / 283.0 (`1.46×`) | 281.5 / **301.2** (`0.93×`) | **58.7** / 42.4 (`1.39×`) |
| **Cold `1T`** | Encode | **14.3** / 13.7 (`1.04×`) | **22.5** / 13.0 (`1.74×`) | **22.2** / 14.0 (`1.59×`) | **19.9** / 12.0 (`1.66×`) | **32.3** / 11.8 (`2.75×`) |
| **Cold `1T`** | 6-Loss Decode | **13.4** / 12.6 (`1.06×`) | **16.9** / 12.1 (`1.40×`) | **20.2** / 12.3 (`1.65×`) | **16.4** / 11.6 (`1.41×`) | **33.1** / 11.4 (`2.90×`) |
| **Cold `8T`** | Encode | 24.1 / **24.7** (`0.98×`) | 24.4 / **24.5** (`1.00×`) | **24.6** / 24.3 (`1.01×`) | **24.5** / 24.3 (`1.01×`) | **37.9** / 23.9 (`1.58×`) |
| **Cold `8T`** | 6-Loss Decode | **23.5** / 21.6 (`1.09×`) | **25.5** / 24.3 (`1.05×`) | **23.7** / 23.5 (`1.01×`) | **23.8** / 23.7 (`1.01×`) | **37.6** / 23.5 (`1.60×`) |

- **1-Loss Repair, Random Decode & Non-GFNI `AVX2` (`10+6`):** Cheetah reaches **`1,204.8 GB/s` (`1.20 TB/s`)** warm `8T` 1-loss repair (`256 KiB` `cheetah_direct`, `2.16×` vs ISA-L `559.0 GB/s`; `1,054.4 GB/s` `cheetah_auto`), **`978.5 GB/s`** warm `8T` 1-loss repair (`1 MiB` `cheetah_direct`, `1.62×` vs `603.8 GB/s`), **`528.8 GB/s`** warm `8T` 1-loss repair at `32 KiB` (`cheetah_auto`, `4.29×` vs `123.2 GB/s`; `312.0 GB/s` `cheetah_direct`), and **`637.3 GB/s`** warm `8T` random decode (`256 KiB` `cheetah_direct`, `1.66×` vs ISA-L `384.7 GB/s`). On non-GFNI **`AVX2`**, Cheetah's zero-spill 256-bit cache-tiled kernels lead ISA-L `AVX2` encode by **`1.48×–1.62×`** warm `1T` (`cheetah_direct` `22.0–23.1` vs `14.2–14.8 GB/s`, `32 KiB..1 MiB`; `cheetah_auto` `23.3–24.4 GB/s`, **`1.58×–1.71×`**), **`1.40×–1.56×`** warm `8T` (`cheetah_direct` `167.2–168.3` vs `107.0–119.8 GB/s`, `64 KiB..1 MiB`; `cheetah_auto` up to `171.4 GB/s`), and **`1.07×–1.47×`** cold `8T` (`cheetah_auto` `24.4–28.0` vs `19.0–23.0 GB/s`, `32 KiB..4 MiB`; cold `8T` 6-loss decode `cheetah_auto` `23.4–25.8` vs `17.3–19.6 GB/s`, **`1.28×–1.38×`**, and `cheetah_direct` `21.9–25.3 GB/s`, **`1.25×–1.32×`**). On cold-DRAM wide-`K` (`K >= 12`, `R = 4`) `AVX2` direct 4-loss decode, single-pass `4,608 B` (`512 B` L1D) tiling sustains **`12.02–12.96 GB/s`** (`1T` on `12+4` `256 KiB` at `12.02 GB/s`, `16+4` `64 KiB` at `12.66 GB/s`, and `16+4` `256 KiB` at `12.96 GB/s`) and **`30.11 GB/s`** (`8T` on `16+4` `256 KiB`), while the `10+6` `256 KiB` `1T` 6-loss direct `AVX2` control sustains **`8.33 GB/s`**.
- **Transparency on ISA-L `10+6` leads:** Intel ISA-L's hand-tuned 512-bit `ec_encode_data_update` assembly kernel leads 6/10 warm `10+6` `DIRECT` single-shard `update_parity_delta` cells (such as `333.2` vs Cheetah `AUTO` `308.3` and `DIRECT` `284.2 GB/s` at `64 KiB 1T`, and `1,927.9` vs `DIRECT` `1,739.2` and `AUTO` `1,736.3 GB/s` at `1 MiB 8T`), while Cheetah `DIRECT` leads warm `1T` at `256 KiB` (`204.5` vs `198.2 GB/s`), `1 MiB` (`214.3` vs `212.1 GB/s`), and `4 MiB` (`134.5` vs `114.7 GB/s`, `1.17×`), warm `4 MiB 8T` (`940.9` vs `922.7 GB/s`, `1.02×`), cold `64 KiB 8T` (`54.8` vs `47.7 GB/s`, `1.15×`), and warm `1 MiB 8T` `update_parity` (`1,694.0` vs `1,468.6 GB/s`, `1.15×`). ISA-L also leads warm `32 KiB 8T` encode (`280.5` vs `DIRECT` `229.0` and `AUTO` `250.0 GB/s`), warm `1 MiB 8T` 6-loss decode (`301.2` vs `DIRECT` `281.5 GB/s`), and warm `4 MiB 8T` 1-loss repair vs `DIRECT` (`151.7` vs `137.1 GB/s`, whereas `AUTO` leads at `180.5 GB/s`, `1.19×`), while Cheetah supports fused multi-shard `update_parity_batch` (`U = 2..4` with `0 B` workspace for `R <= 64`, plus specialized `K = 8,192` Cantor `GF(2^16)` schedules) across all three finite fields up to `16.7M` shards.

---

## Incremental Parity Updates, Guarded Cantor Batches & Unpadded Shard Lengths (`1 / 2 / 4 B`)

Sourced verbatim from [results/cheetah_v11_odd_s_update.csv](../results/cheetah_v11_odd_s_update.csv) (`80/80` certified rows on idle pinned 9980X, `AVX-512+GFNI`, `verified = 1`). Every row in the `U = 1..4` table below executes with **`0 B` caller workspace** and reports effective stripe goodput `K * S / t` for direct speedup ratios against full `K * S` re-encoding (`2.49×–62.99×` for `U = 1`, `1.42×–62.99×` across `U = 1, 2, 4`; physical parity write bandwidth is `(R / K) * (K * S / t)`, e.g., `90.9 GB/s` of parity updated at `1,420.0 GB/s` effective stripe goodput on `1,000+64 4 KiB 1T`). Byte-field (`GF(2^8)`) codecs accept any positive byte length (`1 B` granularity), while `GF(2^16)` and `GF(2^32)` codecs require only `2 B` or `4 B` shard-length alignment respectively (eliminating 64-byte wire padding).

![Cheetah Incremental Parity Updates & Unpadded Shard-Length Support](charts/cheetah_v11_update_odd_s.png)

### Incremental Parity Updates (`0 B` Workspace, Effective Stripe Goodput GB/s & Speedup vs Full Encode)

| Shape (`K+R`, `S`, Threads) | Engine | `update_parity` (`U=1`) | `update_parity_delta` (`U=1`) | `update_parity_batch` (`U=2`) | `update_parity_batch` (`U=4`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `16+4` (`64 KiB`, `1T`) | `DIRECT` | **621.8** (`9.87×`) | **697.4** (`11.15×`) | **451.0** (`6.91×`) | **230.6** (`3.46×`) |
| `16+4` (`923 B`, `1T`) | `DIRECT` | **214.4** (`2.75×`) | **200.8** (`2.49×`) | **195.0** (`2.41×`) | **143.5** (`1.80×`) |
| `10+6` (`64 KiB`, `1T`) | `GF256_LCH` | **275.8** (`5.49×`) | **309.8** (`6.16×`) | **222.7** (`4.60×`) | **108.5** (`2.27×`) |
| `10+6` (`1 MiB`, `1T`) | `GF256_LCH` | **181.1** (`5.18×`) | **202.9** (`5.63×`) | **118.1** (`3.73×`) | **63.0** (`2.07×`) |
| `10+6` (`1 MiB`, `8T`) | `GF256_LCH` | **1,457.3** (`5.84×`) | **1,637.2** (`8.24×`) | **912.0** (`2.99×`) | **460.0** (`1.42×`) |
| `32+32` (`923 B`, `1T`) | `GF256_LCH` | **127.2** (`5.61×`) | **134.4** (`5.91×`) | **110.5** (`4.93×`) | **65.4** (`2.87×`) |
| `32+32` (`987 B`, `1T`) | `GF256_LCH` | **129.7** (`5.73×`) | **137.1** (`6.05×`) | **112.0** (`4.91×`) | **65.2** (`2.85×`) |
| `32+32` (`1,228 B`, `1T`) | `GF256_LCH` | **145.2** (`6.23×`) | **151.1** (`6.55×`) | **115.2** (`4.88×`) | **69.1** (`2.97×`) |
| `300+40` (`4 KiB`, `1T`) | `TOWER_LCH` | **615.8** (`20.37×`) | **676.5** (`21.88×`) | **329.1** (`10.78×`) | **154.9** (`4.93×`) |
| `300+40` (`1,228 B`, `1T`) | `TOWER_LCH` | **235.6** (`9.47×`) | **240.2** (`9.69×`) | **133.0** (`5.38×`) | **64.5** (`2.61×`) |
| `1,000+64` (`4 KiB`, `1T`) | `TOWER_LCH` | **1,325.8** (`57.72×`) | **1,420.0** (`62.99×`) | **702.8** (`30.35×`) | **330.5** (`14.35×`) |

### Wide-Stripe Specialized Cantor `GF(2^16)` Batch Updates (`K = 8,192`, Caller Workspace, Certified 9980X)

For two high-rate `PhiLCH16` `K = 8,192` schedules (`U = 61` replacements on `8,192+64` at `1,408 B`, and `U = 32` replacements on `8,192+1,024` at `64 KiB`, `alpha = 0x20`), Cheetah dispatches ISA-isolated `1T` 512-bit Cantor-basis batch replacement kernels inside the existing caller update workspace (`+0 B` extra workspace overhead, zero heap allocations), falling back automatically to the general panel stepper on `8T`, non-GFNI ISAs, or other `(K, R, S, U)` combinations:

| Fastpath / Schedule | Shape (`K + R`, `S`) | Batch Size (`U`) | Threads & Active ISA | Median Latency | Effective Stripe Goodput (`K * S / t`) |
| :--- | :--- | :---: | :--- | ---: | ---: |
| **Cantor Coset Compact-64** | `8,192 + 64` (`1,408 B`) | `U = 61` (aligned 64-coset) | `1T` `AVX-512+GFNI` | `6.336 µs` | **1,820.55 GB/s** |
| **Cantor Rational-32** | `8,192 + 1,024` (`64 KiB`) | `U = 32` (scattered) | `1T` `AVX-512+GFNI` | `3,562.548 µs` | **150.70 GB/s** |
| **Panel-Stepper Batch (`8T`)** | `8,192 + 64` (`1,408 B`) | `U = 61` | `8T` `AVX-512+GFNI` | `74.010 µs` | **155.85 GB/s** |
| **Panel-Stepper Batch (`8T`)** | `8,192 + 1,024` (`64 KiB`) | `U = 32` | `8T` `AVX-512+GFNI` | `4,149.769 µs` | **129.37 GB/s** |

### Unpadded & Odd-Byte Shard Lengths (`1 / 2 / 4 B` Field Granularity, `1T`, `AVX-512+GFNI`, GB/s)

| Profile & Shape | Granularity | Encode | Decode (Burst) | Verify (Clean) | Correct (`1e`) |
| :--- | :---: | ---: | ---: | ---: | ---: |
| Packet Shred `32+32` (`923 B` odd, unpadded) | `1 B` | **22.91** | **19.64** | **17.60** | **7.97** |
| Packet Shred `32+32` (`960 B` padded-64) | `1 B` | 27.86 | 25.19 | 25.03 | 10.32 |
| Packet Shred `32+32` (`987 B` odd, unpadded) | `1 B` | **23.05** | **20.00** | **17.93** | **8.27** |
| Packet Shred `32+32` (`1,024 B` padded-64) | `1 B` | 27.79 | 25.22 | 25.10 | 10.66 |
| Packet Shred `32+32` (`1,228 B` unpadded) | `1 B` | **23.54** | **20.68** | **20.15** | **9.34** |
| Packet Shred `32+32` (`1,280 B` padded-64) | `1 B` | 27.78 | 25.72 | 25.61 | 11.85 |
| Direct `16+4` (`923 B` odd, unpadded) | `1 B` | **79.84** | **36.61** | **65.54** | **10.59** |
| Direct `10+4` (`1,408 B` MTU) | `1 B` | **141.02** | **52.74** | **110.54** | **13.51** |
| Tower `300+40` (`1,228 B` unpadded, `2 B`-aligned) | `2 B` | **24.69** | **18.36** | **24.19** | **18.77** |

---

## How Cheetah Works

Cheetah's performance comes from **architecture-agnostic finite-field algebra and cache-hierarchy blocking**, reducing large-field (`GF(2^16)` and `GF(2^32)`) Reed–Solomon transforms into `GF(2^8)` arithmetic and cache-resident sub-transforms:

- **Double-Subfield-Collapsed `PhiLCH32` (`N = 65,537 .. 16,777,216`):** Representing `GF(2^32)` as a quartic Artin–Schreier tower `GF(2^8)[u][v]` over `0x11D` (`alpha = 0x20`, `beta = 0x2000`) with a unit-normalized Frobenius-aligned tower basis collapses **`16` upper stages** (top `8` pure 1-byte `GF(2^8)` stages + middle `8` pure 2-byte `GF(2^16)` stages, leaving `n - 16 <= 8` cache-local bottom `GF(2^32)` stages), pairing subfield-factored `GF(2^32)` residual recovery (`6` vs `9` byte multiplies per 4 bytes for `p < 65,536` weights), L2-tiled `q = 2,048` wide-erasure recovery (8-byte packed subproduct trees + `512 KiB` L2 sweep tiling + cropped sub-block dispatch, sustaining **`98.24 GB/s`** at `e = 1,056` and **`93.79 GB/s`** at `e = 2,048` on `94,208+4,096`, `64 KiB`, `63T`), native packed-64B quarter-lane two-level `256 -> 65,536` deferred `GF(2^32)` shear (**`332.99 GB/s`** at `1,048,512+64`, `64 B`, `16T` and **`158.04 GB/s`** at `16,777,152+64`, `64 B`, `63T`), 256/512-shard L1D-stack strip-mined deferred-shear LCH (`+0 B` extra workspace) for `PreparedRepairPlan`, cooperative multi-stage strided L2 staging tiles, 128-byte non-temporal DRAM streaming, and zero-spillover barycentric data-loss repair up to **`16.7M` (`2^24`) shards**.
- **Subfield-Collapsed Quadratic Tower-LCH (`PhiLCH16`, `N = 257 .. 65,536`):** Representing `GF(2^16)` as an Artin–Schreier quadratic tower over `GF(2^8)` collapses **the top 8 of `n` transform stages (`8` of `16` at `65,536` shards)** into plane-decoupled `GF(2^8)` butterflies (fused up to Radix-8), paired with `O(N log R)` / `O(N log K)` block transforms, unified reduced-quotient & cropped shifted bulk inverse transforms (`O(K(1 + log q))` small-loss recovery), spillover-aware Block-0 encoding without full-codeword fallback, a 4-branch coset-partitioned locator (featuring the Tang–Han–Chen `O(N_par log B)` polynomial bridge for `E <= 512` and vectorized `O(N_par log N_par)` FWHT fallback), strict-L3 (`N * S > L3`) 64-byte non-temporal DRAM egress, 1-pass streaming barycentric repair (`E_d <= 16` losses), and single-block coset recovery.
- **Small-Codeword Engines (`N <= 256`):** Dispatches to Direct Cauchy Matrix / RAID-5 / RAID-6 fastpaths for low parity (`R <= 4` or `K <= 4`) — including a single-thread prepacked 1-pass direct kernel (`R <= 8`, `K <= 32`), L1D syndrome-staged direct decode (`K > 64`), and register-tiled portable `SIMD` direct kernels — and Native `GF(2^8)` Pruned LCH-FFT (with single-pass `T = 16` / `T = 64` hardware affine decode, vectorized FWHT locators, 64-byte non-temporal egress at `N * S >= L3`, and `E_d <= 12` streaming barycentric repair) otherwise.

![Cheetah Architecture: Deterministic AUTO (K, R) Dispatch up to 16.7M Shards & Subfield-Collapsed Pipelines](charts/cheetah_architecture.png)

### Why Cheetah Outperforms Leopard's LCH-FFT

1. **The bottleneck in Leopard's `GF(2^16)` LCH-FFT (`FF16`):** Classic 16-bit LCH-FFT hits a hard algebraic ceiling at `N = 65,536 (2^16)` shards, and above `256` shards its butterflies perform general 16-bit finite-field multiplies (~4× the work of an 8-bit multiply). On large `1–4 GiB` stripes — especially during multi-pass erasure decoding — the active working set exceeds CPU L3 cache and causes heavy DRAM traffic across 64 cores.
2. **How Subfield-Collapsed Tower-LCH (`PhiLCH16` & `PhiLCH32`) solves it:** Cheetah represents `GF(2^16)` as a 2-byte quadratic tower (`PhiLCH16`) and `GF(2^32)` as a 4-byte quartic tower (`PhiLCH32`) over `GF(2^8)` (`0x11D`) using a unit-normalized Frobenius-aligned tower basis: **`PhiLCH16` collapses the top 8 of `n` stages (`8` of `16` at `65,536` shards) into pure 8-bit `GF(2^8)` multiplies**, while **`PhiLCH32` collapses 16 upper stages into subfields (top `8` pure `GF(2^8)` + middle `8` pure `GF(2^16)`, leaving at most `8` bottom `GF(2^32)` stages)**. On `1–4 GiB` archival DRAM stripes (`S = 64 KiB`, `64T`, `AVX-512+GFNI`), `PhiLCH16` delivers **`6.05×–9.64×` faster encode** and **`6.55×–14.72×` faster max-data decode** than Leopard 2 GFNI across `r = 0.75` archival workloads (up to **`31.53×`** faster decode vs Leopard v1 on `24,672+8,224` archival and **`14.79×`** vs Leo2-GFNI / **`31.66×`** vs Leo1 on `scaling_a` `24,672+8,224`, plus **`13.40×` encode** / **`6.19×` decode vs Leopard 2 GFNI** — **`17.84× / 39.42×` vs Leopard v1** — on `50%`-rate `16,448+16,448`), while `PhiLCH32` scales cleanly `256×` past the `2^16` ceiling to **`16.7M` (`2^24`) shards**.
3. **Cache-hierarchy blocking & multi-architecture `SIMD` isolation:** Above L3 capacity, Cheetah streams parity and reconstructed shards via cache-bypassing non-temporal stores (eliminating read-for-ownership DRAM traffic) and stages multi-stage butterflies inside L2 tiles. Five isolated 512-bit hardware Galois-field leaf TUs exploit 32 vector registers without leaking wide instructions into baseline or 256-bit TUs; on non-GFNI 512-bit CPUs, the `CHEETAH_ISA_AVX512` split-nibble backend delivers **`1.17×–2.10×`** higher `1T` encode throughput (`1.16×–1.56×` on `1e` Shard-EC) than `AVX2` across [results/cheetah_isa_sweep.csv](../results/cheetah_isa_sweep.csv), while `ARM64` register-fused Radix-4/Radix-8 kernels sustain high throughput with zero vector register spills.

For a 5-minute mathematical overview, read **[math.md](../math.md)** (complete step-by-step proofs in **[math_details.md](../math_details.md)**); for per-ISA `SIMD` kernels, cache-blocking thresholds, workspace overlays, and the Code-to-Math map, read **[code_details.md](../code_details.md)**.

---

## Full-Range Scaling: `N = 16 (2^4)` to `16,777,216 (2^24)` Shards

> Measured on an idle **AMD Ryzen Threadripper 9980X (64C/128T, 8 CCDs × 32 MiB L3 = 256 MiB Agg-L3)** using `CHEETAH_ENGINE_AUTO` (`AVX-512+GFNI`), `CLOCK_MONOTONIC_RAW` median of 7 runs (5 if `>= 150 ms`, 3 if `>= 800 ms`) after warmup, and bit-exact MDS verification on burst, seeded random, and 4-loss erasure masks. All values report **Goodput** (`K * S / t_median`, decimal GB/s); in the plotted `r = 0.75` sweep (`S = 64 KiB` / `4 KiB` / `1 KiB` / `512 B` / `256 B`), multi-core runs execute at `64T` across all `N = 16 .. 16,777,216`. Full 68-row verified dataset in [results/full_range_16m.csv](../results/full_range_16m.csv).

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

### High-Rate Small-Loss Recovery Highlights

Combining the unified reduced-quotient locator, cropped shifted bulk inverse transform (`O(K(1 + log q))`), and subfield-factored `GF(2^32)` residual recovery keeps single- and few-shard erasure rebuilds near memory speed on wide `10K..66K` stripes ([results/cheetah_phase3_r2_highlights.json](../results/cheetah_phase3_r2_highlights.json), `AVX-512+GFNI`):

| Shape (`K + R`, `S`, Threads) | `E_d = 1` (GB/s) | `E_d = 4` (GB/s) | `E_d = 8` (GB/s) | `E_d = 16` (GB/s) | `E_d = 32` (GB/s) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `10,000 + 1,000` (`4 KiB`, `1T`) | **40.95** | **15.71** | 10.91 | 7.64 | 14.11 |
| `65,537 + 1,000` (`4 KiB`, `1T`) | **39.36** | **27.40** | 18.62 | 16.07 | 17.32 |
| `65,537 + 1,000` (`4 KiB`, `8T`) | **227.65** | **159.19** | 71.78 | 69.45 | — |

### Deferred-Shear High-Rate & Subfield-Factored Repair Highlights

Sourced verbatim from [results/cheetah_next_wave_highlights.csv](../results/cheetah_next_wave_highlights.csv) and [results/cheetah_next_wave_highlights.json](../results/cheetah_next_wave_highlights.json) (`148/148` verified, GCC 13.3 `-O3 -DNDEBUG`, Hooks-OFF, `1T = CPU 8`, `8T = CCD1 CPUs 8..15`; `+0 B` workspace, `0` wire/ABI changes). Deferred-shear encode runs on `1T` `AVX-512+GFNI` (`M == T`, `T in {4..64}`: `10,000+4`, `65,537+16`), while `8T` columns use multi-threaded HighRate encode, `1T` `AVX-512` / `AVX2` columns are non-deferred portable comparison baselines, and `10,000+1,000` / `65,537+1,000` (`T = 1,024`, `M != T`) are standard HighRate control rows:

| Mechanism & Path | Shape (`K+R`, `S`) | `1T` `AVX-512+GFNI` (GB/s) | `8T` `AVX-512+GFNI` (GB/s) | `1T` `AVX-512` / `AVX2` (GB/s) | Key Result |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Deferred-Shear Encode** (`GF16`, `1T` GFNI) | `10,000+4` (`4 KiB` / `64 KiB`) | **24.38** / **22.35** | **68.39** / **49.41** *(MT HighRate)* | 20.81 / 18.28 (`4 KiB`, non-deferred) | HighRate control `10K+1K` (`4 KiB`, `T=1,024`): **11.22** (`1T`) / **42.87** (`8T`) |
| **Deferred-Shear Encode** (`GF32`, `1T` GFNI) | `65,537+16` (`4 KiB` / `64 KiB`) | **21.35** / **20.84** | **44.77** / **51.70** *(MT HighRate)* | 11.21 / 10.69 (`4 KiB`, non-deferred) | HighRate control `65K+1K` (`4 KiB`, `T=1,024`): **12.50** (`1T`) / **36.40** (`8T`) |
| **Deferred-Shear Cropped IFFT** (`GF16`, GFNI) | `10,000+1,000` (`e=16`, `4 KiB` / `64 KiB`) | **19.17** / **19.78** | **67.53** / **42.31** | 5.42 / 4.04 (`4 KiB`, non-deferred) | `2.14 ms` (`1T`) / `0.607 ms` (`8T`); `PreparedRepairPlan` (`0 B` WS): **8.81 / 50.27** |
| **Deferred-Shear Cropped IFFT** (`GF32`, GFNI) | `65,537+1,000` (`e=16`, `4 KiB`) | **19.59** (`13.71 ms`) | **45.45** (`5.91 ms`) | 12.76 / 10.68 *(non-deferred)* | `e=64`: **17.08** (`1T`) / **46.53** (`8T`) |
| **Shard-EC Multi-Error** (`e=2/3/4` cor) | `192+64` (`4 KiB`) | **20.30 / 19.02 / 17.93** | **46.25 / 39.86 / 34.62** | 14.79..13.21 / 10.25..8.98 | `64 KiB 8T`: **51.54 / 45.19 / 41.27**; mix `e=2,s=2` **18.62**, `e=3,s=2` **17.65** (`1T`) |
| **Toom-2.5 `PreparedRepairPlan`** (`SubfieldBary`) | `65,537+1,000` (`4 KiB`, `e=8 / 16`) | **11.79** / **7.78** | **46.32** / **39.61** | 6.34..4.23 / 4.87..3.00 | `0 B` `1T` WS; `70K+1K`: **12.11** (`e=8`) / **7.74** (`e=16`) |
| **Toom-2.5 `PreparedRepairPlan`** (`Dense` / `Dual`) | `4,096+48` / `4,096+64` (`4 KiB`, `e=8`) | **22.80** / **21.84** | **152.49** / **148.74** | 9.11 / 6.47..6.67 | `0 B` `1T` WS (`0.110 ms` `Dense` / `0.113 ms` `Dual` `8T`); `e=16`: **11.64 / 87.45** (`Dense`), **11.32 / 80.76** (`Dual`) |
| **Transposed Product-Tree `U^T`** (`lch32`) | `65,537+1,000` (`4 KiB`, `e=512 / 1,000`) | **11.81** / **10.47** | **35.27** / **27.04** | 6.89..6.24 / 5.90..5.34 | Eliminates bulk derivative FFTs (`+0 B` WS) |
| **Transposed `U^T` Forney** (`shard_ec`, `Loc/Cor`) | `65,537+1,000` (`4 KiB`, `e=64 / 256 / 500`) | **11.98/11.54**, **10.80/10.02**, **9.74/8.55** | **31.74/28.88**, **25.59/22.60**, **21.72/17.64** | — | Exact `e = R/2 = 500` self-healing at **17.64 GB/s** (`8T`) |

### Small-Stripe, Prepared-Repair, Wide-`q=2048` & Residual Shard-EC Highlights

Sourced verbatim from [results/cheetah_wave3_highlights.csv](../results/cheetah_wave3_highlights.csv) (`27/27` certified cells on idle 9980X, GCC 13.3 `-O3 -DNDEBUG`, `PGO=OFF`, `0x11D`, `+0 B` workspace overhead, `0` wire/ABI changes), covering the prepacked `1T` direct kernel, single-pass `T = 64` `GF(2^8)` LCH decode, L1D-stack strip-mined `PreparedRepairPlan`, L2-tiled `q = 2,048` wide `PhiLCH32` recovery, packed-64B two-level `256 -> 65,536` deferred `GF(2^32)` shear, incremental residual Shard-EC, and non-GFNI `AVX2` bit-sliced Shard-EC:

| Mechanism & Path | Shape (`K + R`, `S`, Threads) | Active ISA | Goodput (GB/s) | Notes |
| :--- | :--- | :--- | ---: | :--- |
| **Prepacked `1T` Direct (`DIRECT`)** | `12+4` (`1,408 B`, `1T`) | `AVX-512+GFNI` / `AVX2` | **156.08** / **36.98** | 4-loss `DIRECT` decode (`1T`, `AVX-512+GFNI`): **62.93 GB/s** |
| **Multi-Core `GF256_LCH` (`T=16`)** | `64+16` (`1,408 B`, `63T`) | `AVX-512+GFNI` | **94.71** enc / **60.69** dec | 16-loss `GF256_LCH` decode (`48,832 B` workspace) |
| **Single-Pass `T=64` `GF256_LCH`** | `192+64` (`4 KiB`, `8T` / `1T`) | `AVX-512+GFNI` | **144.15** enc / **120.00** dec (`8T`) | 64-loss decode (`1T`: **27.58 GB/s**); `8T` `verify` / `1e`: **221.91 / 86.94 GB/s** |
| **L1D-Stack `PreparedRepairPlan`** | `65,537+16` (`4 KiB`, `1T`, `e=16`) | `AVX-512+GFNI` / `AVX2+GFNI` / `AVX2` | **16.03** / **17.04** / **17.94** | `<= 12 KiB` L1D stack strip-mining, **`0 B` extra WS** |
| **Wide `PhiLCH32` (`q=2048`, L2-Tiled)** | `94,208+4,096` (`64 KiB`, `63T`) | `AVX-512+GFNI` | **98.24** (`e=1,056`) / **93.79** (`e=2,048`) | `8 KiB 8T`: **44.34** (`e=1,056`) / **42.07 GB/s** (`e=2,048`) |
| **Wide `PhiLCH16` (`GF(2^16)`, `q=1024`)** | `12,288+4,096` (`64 KiB`, `1T`, `e=1,024`) | `AVX-512+GFNI` | **6.22** | Single-core `PhiLCH16` `1,024`-erasure recovery control |
| **Packed-64B Two-Level Deferred Shear** | `1,048,512+64` (`64 B`, `16T`) | `AVX-512+GFNI` | **332.99** | `65,536+64` (`64 B`, `1T`, `PhiLCH32`): **27.83** (`AVX-512+GFNI`) / **16.35** (`AVX2+GFNI`) |
| **Packed-64B Two-Level Deferred Shear** | `16,777,152+64` (`64 B` / `192 B`, `63T`) | `AVX-512+GFNI` | **158.04** / **107.99** | `16,777,152+64` (`64 B`, `64T` in `full_range_16m.csv`): **155.00 GB/s** |
| **Incremental Residual Shard-EC** | `1,024+512` (`64 KiB`, `63T` / `1T`, `256e`) | `AVX-512+GFNI` | **39.39** (`63T`) / **7.36** (`1T`) | Live parity-locator extension + verified-prefix retention (`+0 B` WS) |
| **Bit-Sliced Non-GFNI `AVX2` Shard-EC** | `10+4` (`64 KiB`, `1T`) | `AVX2` (No GFNI) | **32.60** ver / **28.17** `1e` | `0 B` verify WS; bit-sliced projection & polynomial evaluation |

See [benchmark_tables.md](benchmark_tables.md) for curated summary tables covering deferred-shear & subfield-factored repair, the power-of-2 sweep (`N = 2^4 .. 2^24`), additional `64 B` / `192 B` / `64 KiB` small-loss rows, and the non-GFNI `AVX2` portability spot-check ([results/stage3_avx2_nogfni.csv](../results/stage3_avx2_nogfni.csv)) up to `16.7M` (`11.47` enc / `9.89` burst dec / `36.28 GB/s` 4-loss dec at `2^24` on `64T`, **`212.87 / 151.16 / 150.78 GB/s`** on `16+4 64 KiB 64T`, and `4.88 GB/s` `1T` 4-loss on `3.1M+1M 1 KiB`); complete raw datasets live in `results/*.{csv,json}`.

---

## Shard-Level Error Detection & Self-Healing (`verify`, `locate`, `correct`)

In real storage clusters, cold archives, and noisy networks, shards do not always disappear cleanly (`NULL` erasures) — drives and links also deliver **silently corrupted shards** (bit-rot) at unknown locations. Cheetah detects silent corruption and heals corrupted + erased shards **directly over its existing canonical wire format (`0` extra parity bytes, `N = 2 .. 16,777,216`, all 7 CPU ISAs)** with zero hot-path heap allocations:

- **`verify` (`cheetah_plan_verify` / `Codec::verify`):** Fused, single-pass codeword-membership scrub across **every** Cheetah engine (`AUTO`, `DIRECT`, `GF256_LCH`, and `TOWER_LCH`), comparing computed parity against `recovery_data[]` with **zero** external syndrome matrix (via L1-resident stack parity tiles on `DIRECT` `GF(2^8)` / `GF(2^16)`, and directly against the in-place transform workspace slab or small stack post-transform tile on LCH paths) with early-exit on first mismatch and **`0 B` C-API verify workspace** on all `DIRECT` `GF(2^8)` codecs, `DIRECT` `GF(2^16)` (`K <= 1024`), portable direct paths, and every `R = 1` RAID-5 configuration across all 7 ISAs (`DIRECT` `GF(2^16)` with `K > 1024` and `R > 1` uses `K` pointer slots in workspace — e.g., `16 KiB` at `2048+2` on 64-bit targets).
- **`locate` (`cheetah_plan_locate` / `Codec::locate`):** Pure read-only (`const void* const*`) error-and-erasure locator returning exact sorted corrupted shard indices in `[0, K + R)` without modifying any caller shard buffer (safe on `PROT_READ` / `mmap` shard buffers; writes only to caller-supplied workspace and the optional `CheetahErrorReport` / `error_indices[]`).
- **`correct` (`cheetah_plan_correct` / `Codec::correct`):** Atomic **Verify-Then-Commit** self-healer that locates and repairs unknown corrupted shards in-place (and recovers known `NULL` erasures into `recovered_*`) in one call across **every Cheetah engine** (`AUTO`, `DIRECT`, `GF256_LCH`, `TOWER_LCH` `PhiLCH16` & `PhiLCH32` up to `N = 16,777,216`).

### Honest Bounded-Distance MDS Contract

- **Exact deterministic recovery inside radius (`2e + s <= R`):** Because every Cheetah code is exact MDS (`d_min = R + 1`), any combination of `e` unknown corrupted shards and `s` known `NULL` erasures satisfying **`2e + s <= R`** lies in a unique Hamming ball and is located and repaired bit-for-bit across all `S` bytes — even against seed-aware adversarial bit-flips (certified by full-stripe residual verification + deterministic first-nonzero-lane fallback).
- **Outside-radius behavior (`2e + s > R`):** When `s > R` known shards are erased, `locate` and `correct` immediately return `CHEETAH_NEED_MORE_DATA` before decoding. When `s <= R` and `2e + s > R`, bounded-distance decoding either detects no codeword within radius `floor((R - s) / 2)` and returns `CHEETAH_UNCORRECTABLE`, or converges to a different valid codeword if one happens to lie within radius `floor((R - s) / 2)` (see the explicit `1 + 2` counterexample in [math_details.md §5.1](math/06-shard-ec-syndromes.md#51-bounded-distance-mds-decoding-contract-d_min--r--1)).
- **Strict Verify-Then-Commit atomicity:** Provided caller inputs remain stable and all writable shard/recovery buffers, `out_report`, `error_indices`, and `workspace` are mutually non-overlapping and disjoint from every readable shard buffer (including read-only parity under `DATA_ONLY`), pointer array, and `CheetahPlan` (`include/cheetah.h`), Cheetah enforces pre-commit writable overlap validation and preflights replay so that on `CHEETAH_UNCORRECTABLE`, `CHEETAH_NEED_MORE_DATA`, or any argument/alignment/workspace error — and whenever `CHEETAH_CORRECT_LOCATE_ONLY` is passed — **zero bytes** of any caller shard or recovery-destination buffer are modified. Under `CHEETAH_CORRECT_DATA_ONLY`, surviving parity buffers are strictly read-only.
- **Universal engine scope:** `encode` and `decode` (including `R = 0`) work uniformly across **all** Cheetah engines (`AUTO`, `DIRECT`, `GF256_LCH`, `TOWER_LCH`); `verify`, `locate`, and `correct` cover every engine for `R >= 1` (`N = 2 .. 16,777,216`), while `R = 0` returns `CHEETAH_UNSUPPORTED` on `verify` or intact `locate`/`correct`.

![Cheetah Shard-Level Error Detection & Self-Healing Throughput & Overhead](charts/cheetah_shard_ec.png)

### Verified Idle-Host Shard-EC Performance (`N = 14 .. 16,777,216`, `AVX-512+GFNI`, GB/s)

> Measured on an idle **AMD Ryzen Threadripper 9980X (64C/128T)** (GCC 13.3 `-O3`, 512-bit `AVX-512+GFNI`, `CLOCK_MONOTONIC_RAW` median of 3–31 runs, every call verified bit-exact). Complete 490-row dataset in [results/shard_ec_benchmarks.csv](../results/shard_ec_benchmarks.csv), with curated summary tables in [benchmark_tables.md](benchmark_tables.md).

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

### Multi-Error Root-Finding Scaling (`e = 1 .. 128`)

Closed-form characteristic-2 degree-3/4 solvers and deterministic Coordinate-Bit Subspace-GCD + `GF(2^32)/GF(2^16)` Subfield-GCD root finders (`+0 B` workspace) sustain high locate and self-heal throughput up to `e = 128` ([results/cheetah_phase3_r2_highlights.json](../results/cheetah_phase3_r2_highlights.json), `Locate / Correct` Goodput GB/s):

| Shape (`K + R`, `S`, Threads) | `e = 1` (GB/s) | `e = 3` (GB/s) | `e = 4` (GB/s) | `e = 16` (GB/s) | `e = 64` (GB/s) | `e = 128` (GB/s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `10,000+1,000` (`4 KiB`, `1T`) | **11.48 / 11.56** | 11.30 / 11.32 | 11.16 / 11.06 | 9.56 / 8.88 | 10.24 / 6.94 | **9.91 / 6.80** |
| `65,537+1,000` (`256 B`, `1T`) | **11.64 / 10.88** | 9.95 / 9.43 | 9.73 / 9.18 | 6.75 / 6.45 | 7.43 / 5.53 | **5.11 / 3.81** |
| `65,537+1,000` (`4 KiB`, `64T`) | **112.74 / 105.68** | 105.56 / 98.46 | 104.43 / 96.85 | 91.13 / 85.59 | 63.98 / 26.88 | **51.30 / 19.92** |

> **Mathematical derivations & implementation:** For complete proofs of Syndrome-Only Equivalence (`H_P * Syn = H * E`), exact GRS dual descriptors, zero-multiply Cantor-to-Monomial conversion, Adaptive Prefix-BM / Prefix-HGCD / Half-GCD key-equation solvers, closed-form characteristic-2 degree-3/4 solvers, deterministic Coordinate-Bit Subspace-GCD & `GF(2^32)/GF(2^16)` Subfield-GCD root finders, basis-escape Cantor–Zassenhaus fallback, and the High-Rate Zero-Tail Degree Theorem, read **[math_details.md §5](math/06-shard-ec-syndromes.md#5-shard-level-errors-and-erasures-grs-duals-syndrome-only-equivalence--fast-syndrome-extraction)** and **[math_details.md §6](math/07-shard-ec-solvers-and-repair.md#6-native-packet-projection-adaptive-key-equation-solvers--2-phase-syndrome-domain-repair)**; for workspace overlays, tiling, and repair-path implementation details, see **[code_details.md §5](../code_details.md#5-shard-ec-execution-engine-workspace-overlays--repair-paths)**.

---

## Benchmarks vs Upstream Leopard (v1 & v2) and Intel ISA-L (`N <= 65,536`)

> Measured apples-to-apples on an idle **AMD Ryzen Threadripper 9980X (64C/128T, 8 CCDs × 32 MiB L3 = 256 MiB Agg-L3)** using identical 64B-aligned buffers, `CLOCK_MONOTONIC_RAW` median of 3–9 runs (`>= 15` repeats for short unbatched calls) after warmup, and mandatory 5-pattern exact MDS verification before accepting every measurement. Primary timed decode measures shuffled max-data-erasure (`E_d = M`); secondary timed decode measures a seeded uniform random mask. All values report **Goodput** (`K * S / t_median`, decimal GB/s) across all `1,206` rows in [results/vs_actual_leopard.csv](../results/vs_actual_leopard.csv); curated summary tables live in [benchmark_tables.md](benchmark_tables.md).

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

On the dedicated `1–4 GiB` Archival / AI Checkpoint workload suite (`64T`, `S = 64 KiB`), Cheetah sustains **`99.94 / 76.71 GB/s`** at 1 GiB (`6.05× / 6.55×` vs Leo2-GFNI), **`60.56 / 46.63 GB/s`** on `24,672+8,224` (`9.64× / 14.72×` vs Leo2-GFNI; **`31.53×`** decode vs Leo1), and **`41.54 / 38.77 GB/s`** on `50%`-rate `16,448+16,448` (`13.40× / 6.19×` vs Leo2-GFNI; **`17.84× / 39.42×`** vs Leo1). On the Cold-DRAM Multi-Core Distributed Object Storage suite (`10+4` through `4,096+1,024`, `64 KiB`–`1 MiB`, `>= 512 MiB` rotating slab), Cheetah sweeps **all 11/11** workloads (`86.62–148.06 GB/s` encode, `1.55×–3.07×` vs Leo2-GFNI; `84.14–191.71 GB/s` decode, `1.58×–3.62×` vs Leo2-GFNI).

---

## Small-Codeword Benchmarks (`N <= 256`) & Where Leopard 2 or ISA-L Is Faster

![Single-Core Small-Codeword Scaling vs Leopard & ISA-L (N <= 256)](charts/small_1t_vs_leopard.png)
![Small Realistic Workloads vs Leopard & ISA-L (Packet/QUIC FEC & Small Object Storage)](charts/small_workloads_vs_leopard.png)

### Where Leopard 2 or Intel ISA-L Is Faster

Across all `1,206` rows in [results/vs_actual_leopard.csv](../results/vs_actual_leopard.csv), Cheetah wins **all 20/20** `N = 512..65,536` `64T` scaling points at `64 KiB` across `r = 0.75` and `r = 0.50` (and **all 21/21** at `4 KiB`), **all 11/11** cold-DRAM multi-core Distributed Object Storage points, **all 10/10** `1T` Packet/QUIC FEC points, **all 16/16** warm `1T` `r = 0.75` points at each payload size (`4 KiB` and `64 KiB`; `32/32` combined), **100%** of shuffled max-data decode cells, and **100%** of seeded random decode cells. Upstream **Leopard (v1/v2)** or **Intel ISA-L** leads in only the following **4 encode-only cells** (`0` decode leads, `0` random-decode leads; Cheetah wins both decode modes on all 4):

1. **One single-core (`1T`) cold-DRAM `object_storage` encode cell within `3%`:**
   - `16+4` (`S = 1 MiB`, cold-DRAM `object_storage`, `1T`): Leo2-GFNI edges encode `24.69` vs Cheetah `23.97 GB/s` (`1.03×`), while Cheetah leads shuffled max-data decode (`19.32` vs Leo2-GFNI `9.77` and ISA-L GFNI `18.08 GB/s`) and random decode (`21.46` vs `8.05` / `11.17 GB/s`).
2. **Three warm multi-core (`MT`) encode cells (Cheetah wins both decode modes on all three):**
   - `12+4` (`S = 64 KiB`, warm `scaling_a`, `MT`): Leo2-GFNI leads encode `263.06` vs Cheetah `204.97 GB/s`, while Cheetah wins decode `187.07` vs `105.41 GB/s` (`1.77×`) and random decode `216.82` vs `80.78 GB/s` (`2.68×`).
   - `16+4` (`S = 64 KiB`, warm `object_storage`, `MT`): Leo2-GFNI leads encode `313.48` vs Cheetah `272.42 GB/s` (ISA-L AVX2 `280.94 GB/s`), while Cheetah wins decode `209.69` vs `122.47` (ISA-L GFNI `123.17 GB/s`) and random decode `206.51` vs `96.50` / `99.72 GB/s`.
   - `1,000+250` (`S = 1,408 B`, warm `packet_fec`, `MT`): Leo2-GFNI leads encode `32.31` vs Cheetah `12.71 GB/s`, while Cheetah wins decode `13.87` vs `7.22 GB/s` (`1.92×`) and random decode `17.68` vs `6.04 GB/s` (`2.93×`).

---

## Verified ARM64 Performance (Linux Neoverse-V2 & Apple Silicon M5 Max / M4 Max)

On `AArch64`, `CHEETAH_ISA_NEON` compiles its baseline library and orchestration units strictly for **`ARMv8.0-A` NEON** (`0` `FEAT_PMULL` 64-bit carry-less or `SVE` leaks in baseline TUs, worst-case active worker call-chain **`<= 12,288 B`** (`11,504 B` on Linux `ARM64` `GCC 13 -O3 -fstack-usage`, `12,280 B` on `x86-64` `GCC 13 -O3 -fstack-usage`) certified by `scripts/verify_worker_stack.py`) while upgrading internally at runtime through `ARMv8.0-A NEON` -> `NEON + FEAT_SHA3` -> scalable `SVE2 + FEAT_SHA3`. All measurements below report verified goodput (`K * S / t_p50`, decimal GB/s, `--verify` enabled on every row):

### Linux Server ARM64 — `72`-Core ARM Neoverse-V2 (`64 KiB` Pages, `GCC 13.3 -O3`)

| Workload (`K + R`, `S`, Threads) | Engine | Encode (GB/s) | Max-Loss / Target Decode (GB/s) | Additional Verified Operations (GB/s) |
| :--- | :--- | ---: | ---: | :--- |
| `10+6` (`64 KiB`, `1T` / `8T`) | `DIRECT` | **7.48** / **55.84** | **6.26** / **47.07** (`E=6`) | `0 B`-WS `update_parity_delta`: **42.58** (`1T`) / **166.84** (`8T`) |
| `10+6` (`1 MiB`, `8T`) | `DIRECT` | **57.27** | **48.71** (`E=6`) | `0 B`-WS `update_parity` / `delta`: **279.11** / **302.29** |
| `16+4` (`64 KiB`, `1T` / `8T`) | `DIRECT` | **11.59** / **86.60** | **9.52** / **71.12** (`E=4`) | `1T` `E=1`: **39.80**, `verify`: **10.43**, `delta`: **101.72** |
| `16+4` (`1 MiB`, `8T`) | `DIRECT` | **90.53** | **71.37** (`E=4`) | L1D/L2-tiled 1-pass merged direct recovery |
| `128+32` (`64 KiB`, `1T` / `8T`) | `GF256_LCH` | **6.83** / **52.01** | **3.19** / **24.92** (`E=32`) | `1T` `verify`: **6.39**, `E=8` decode: **3.39** |
| `512+2` (`64 KiB`, `1T`) / `512+4` (`8T`) | `DIRECT` (`GF16`) | **10.43** / **41.74** | **12.30** (`E=2`) / **43.03** (`E=4`) | 1-pass planar `GF(2^16)` direct recovery |
| `384+128` (`64 KiB`, `1T` / `8T`) | `TOWER_LCH` (`PhiLCH16`) | **3.13** / **28.40** | **1.79** / **15.00** (`E=128`) | `1T` `verify`: **3.33**; `8T` `correct` (`E=16`): **8.94** |
| `1,024+256` (`64 KiB`, `24T`) | `TOWER_LCH` (`PhiLCH16`) | **45.45** | **24.41** (`E=256`) | `3,072+1,024` (`64 KiB`, `24T`, `E=128`): **40.73 / 27.19** |
| `65,537+64` (`4 KiB`, `24T`) | `TOWER_LCH` (`PhiLCH32`) | **59.55** | **63.15** (`E=16`) | `E=64` dec: **27.60**, `prepared_decode`: **32.20**, `verify`: **30.11** |
| `65,537+256` (`4 KiB`, `24T`) | `TOWER_LCH` (`PhiLCH32`) | **27.29** | **45.16** (`E=64`) | Cache-associativity partitioned Radix-8 transform |

### Apple Silicon — M5 Max (`18c`, `AppleClang 21`) & M4 Max (`16c`, `AppleClang 17+`)

| Workload (`K + R`, `S`, Threads) | Engine | Apple M5 Max (GB/s) | Apple M4 Max (GB/s) | Operation |
| :--- | :--- | ---: | ---: | :--- |
| `10+6` (`64 KiB`, `1T`) | `DIRECT` | **15.89** / **13.04** | **14.61** / **12.49** | Encode / 6-loss decode (`1T` `E=1`: **77.34** M5 / **80.40** M4; `verify`: **13.83** / **13.04**) |
| `10+6` (`1 MiB`, `8T`) | `DIRECT` | **69.86** / **62.39** | **90.69** / **80.19** | Encode / 6-loss decode (`1-loss` / `delta`: **334.21 / 301.02** M5, **362.10 / 352.96** M4) |
| `16+4` (`64 KiB`, `1T`) | `DIRECT` | **19.45** / **15.61** | **19.36** / **16.78** | Encode / 4-loss decode |
| `384+128` (`64 KiB`, `1T` / `8T`) | `TOWER_LCH` (`PhiLCH16`) | **5.40 / 2.92** (`1T`) · **30.53 / 17.50** (`8T`) | **6.91 / 3.45** (`1T`) · **41.31 / 23.17** (`8T`) | Encode / 128-loss decode |
| `1,024+256` (`64 KiB`, `18T` M5 / `12T` M4) | `TOWER_LCH` (`PhiLCH16`) | **35.99** / **24.86** | **40.27** / **24.26** | Encode / 256-loss decode |
| `65,536+64` (`4 KiB`, `18T` M5 / `12T` M4) | `TOWER_LCH` (`PhiLCH32`) | **59.54** / **37.64** | **68.72** / **50.08** | Encode / 64-loss decode |

---

## Supported CPUs & Runtime Dispatch

Cheetah probes CPU capabilities safely at runtime inside `cheetah_init()` (via baseline `CPUID` + `OSXSAVE` + `XGETBV` on x86-64, `getauxval(AT_HWCAP)` / `AT_HWCAP2` on Linux ARM, and `sysctlbyname` on macOS ARM64) and automatically selects the fastest safe backend across **7 CPU ISAs**:

| ISA Backend | `CheetahCpuIsa` | Arithmetic Kernel Architecture | Target Hardware |
| :--- | :--- | :--- | :--- |
| **AVX-512 + GFNI** | `CHEETAH_ISA_AVX512_GFNI` (`6`) | 512-bit hardware Galois-field affine transforms (`0x11D`), 3-way bitwise logic, 64 B non-temporal stores (5 isolated leaves) | AMD Zen 4/5, Intel Ice Lake / Tiger Lake / Rocket Lake / Sapphire Rapids+ |
| **AVX2 + GFNI** | `CHEETAH_ISA_AVX2_GFNI` (`4`) | 256-bit hardware Galois-field affine transforms (`0x11D`, zero 512-bit instructions) | Intel Alder Lake / Raptor Lake / Arrow Lake, VMs without AVX-512, Zen 4/5 |
| **AVX-512 (No GFNI)** | `CHEETAH_ISA_AVX512` (`7`) | 512-bit split-nibble SIMD lookup tables over `0x11D` (`AVX512F+DQ+BW+VL`) | Intel Skylake-X / Cascade Lake / Cooper Lake, AVX-512 hosts without GFNI |
| **AVX2 (No GFNI)** | `CHEETAH_ISA_AVX2` (`3`) | 256-bit register-fused Radix-4 split-nibble SIMD lookup tables over `0x11D` | Intel Haswell / Broadwell / Skylake / Coffee Lake, AMD Zen 1/2/3 |
| **SSSE3** | `CHEETAH_ISA_SSSE3` (`2`) | 128-bit register-fused Radix-4 split-nibble SIMD lookup tables over `0x11D` | Intel Core 2 / Nehalem / Sandy Bridge / Ivy Bridge, older x86-64 |
| **ARM NEON** | `CHEETAH_ISA_NEON` (`5`) | Baseline `ARMv8.0-A` 8-bit polynomial products (`0x11D` deferred reduction) + runtime-guarded `SHA3` 3-way XOR & scalable `SVE2` | Apple Silicon (`M1`–`M5 Max`), AWS Graviton / ARM `Neoverse-V2`, Raspberry Pi 3/4/5, Snapdragon ARM64 |
| **Scalar C++20** | `CHEETAH_ISA_SCALAR` (`1`) | 64-bit XOR + `0x11D` byte-table lookup | RISC-V, PowerPC, s390x, LoongArch, WebAssembly, any C++20 CPU |

- **Strict per-TU `SIMD` isolation & zero-`SIGILL` discipline:** All high-level C++ orchestration and STL translation units compile strictly at the platform's baseline ISA (baseline SSE2 on x86-64, baseline `ARMv8.0-A` on AArch64) and are audited in CI by `tests/audit_isa.py` against `cheetah_isa_manifest.json` for `0` baseline `SIMD` leaks, `0` `.text` COMDATs or weak functions in `SIMD` leaf objects, `0` `.init_array` static constructors, `0` hot-loop vector register spills (`scripts/verify_simd_spills.py`), exact `38/38` exported C ABI symbols (`33` `CHEETAH_1.0` + `5` `CHEETAH_1.1`), and `0` diagnostic/test-hook symbol leaks when built hooks-OFF.
- **High throughput without GFNI:**
  - **Plain 512-bit `AVX-512` (`CHEETAH_ISA_AVX512 = 7`, no GFNI):** outperforms non-GFNI `AVX2` by **`1.17×–2.10×`** on encode (`1.16×–1.56×` on `1e` Shard-EC) across the `1T` [results/cheetah_isa_sweep.csv](../results/cheetah_isa_sweep.csv) sweep (`10+4 1,408 B 1T`: **`63.02`** vs `29.98 GB/s` **`2.10×`** encode, **`12.55`** vs `8.68 GB/s` **`1.45×`** `1e` Shard-EC; `16+4 64 KiB 1T`: **`60.01`** vs `33.45 GB/s` **`1.79×`** encode, **`41.86`** vs `26.81 GB/s` **`1.56×`** `1e` Shard-EC; `192+64 4 KiB 1T`: **`21.56`** vs `14.00 GB/s` **`1.54×`**; `3,072+1,024 4 KiB 1T`: **`10.18`** vs `7.21 GB/s` **`1.41×`**; `65,537+1,000 4 KiB 1T`: **`9.09`** vs `7.51 GB/s` **`1.21×`**), and reaches **`134.29`** vs `96.84 GB/s` (**`1.39×`**) on `3,072+1,024 4 KiB 64T` in [results/cheetah_phase3_r2_highlights.json](../results/cheetah_phase3_r2_highlights.json).
  - **Non-GFNI `AVX2` (`CHEETAH_ISA_AVX2 = 3`):** register-fused Radix-4 butterflies, tiled portable direct kernels, and bit-sliced Shard-EC projection/evaluation sustain **`212.87 / 151.16 / 150.78 GB/s`** (enc / burst / 4-loss; `197.47` rand, `64T`; `1T` `35.48` enc) on `16+4 (64 KiB)`, `73.35 / 67.33 / 98.93 GB/s` on `3,072+1,024 (4 KiB, 64T)`, `51.02 / 41.68 / 55.11 GB/s` on `49,152+16,384 (4 KiB, 64T)`, `39.29 / 38.14 / 110.75 GB/s` (`64T`) at `131K`, `21.76 / 21.23 / 89.30 GB/s` (`64T`) at `1M`, `20.50 / 18.69 / 74.94 GB/s` (`64T`, `1T` 4-loss `4.88 GB/s`) at `4M (1 KiB)`, **`11.47 / 9.89 / 36.28 GB/s` (`64T`) at `16.7M (2^24)`**, and **`158.11 GB/s`** fused Shard-EC verify (`129.85 GB/s` encode, `71.80 GB/s` `1e` correct) on `12,288+4,096 (4 KiB, 64T)` ([results/stage3_avx2_nogfni.csv](../results/stage3_avx2_nogfni.csv), [results/shard_ec_benchmarks.csv](../results/shard_ec_benchmarks.csv), and [benchmark_tables.md](benchmark_tables.md)).
- **Explicit ISA selection for testing/benchmarking:** set `opts.cpu_isa` (default `CHEETAH_ISA_AUTO`) and inspect the active backend with `cheetah_detected_isa()` / `cheetah_plan_isa(plan)` / `cheetah_isa_name(isa)`.

---

## Credits & References

Cheetah builds directly on decades of foundational research in binary-field additive FFTs, Artin–Schreier towers, and fast Reed–Solomon erasure and error decoding. We gratefully credit the authors of these algorithms:

- **LCH-FFT Novel Basis, Fast Erasure Decoding & FWHT Vanishing Polynomials:**
  - Sian-Jheng Lin, Wei-Ho Chung, and Yunghsiang S. Han, *"Novel Polynomial Basis and Its Application to Reed–Solomon Erasure Codes,"* FOCS 2014, pp. 316–325 ([arXiv:1404.3458](https://arxiv.org/abs/1404.3458)).
  - Sian-Jheng Lin, Tareq Y. Al-Naffouri, Yunghsiang S. Han, and Wei-Ho Chung, *"Novel Polynomial Basis With Fast Fourier Transform and Its Application to Reed–Solomon Erasure Codes,"* IEEE Trans. Information Theory, vol. 62, no. 11, pp. 6284–6299, 2016 ([DOI: 10.1109/TIT.2016.2608892](https://doi.org/10.1109/TIT.2016.2608892)).
  - Chao Chen, Sian-Jheng Lin, Nianqi Tang, Yunghsiang S. Han, Suihua Cai, Leilei Yu, Zhongwei Li, Baoming Bai, and Bo Bai, *"Two Fast Erasure Decoding Algorithms for Reed–Solomon Codes Based on LCH-FFT,"* IEEE Trans. Information Theory, vol. 72, no. 6, pp. 3784–3798, 2026 ([DOI: 10.1109/TIT.2026.3685291](https://doi.org/10.1109/TIT.2026.3685291)).
  - Nianqi Tang, Yunghsiang S. Han, and Chao Chen, *"Computing Vanishing Polynomials with Fast Walsh-Hadamard Transforms,"* 2026 ([arXiv:2611.39008](https://arxiv.org/abs/2611.39008)).
  - Ming-Shing Chen, Tun-You Chien, Chun-Ming Chiu, Cesare Huang, Han-Hsuan Lin, Chun-Tao Peng, and Bo-Yin Yang, *"Strided Frobenius Additive FFT and its Application to HQC,"* IACR Cryptology ePrint Archive, Paper 2026/1588, 2026 ([ePrint 2026/1588](https://eprint.iacr.org/2026/1588)).
- **Artin–Schreier Towers & Additive FFT Foundations:**
  - Emil Artin and Otto Schreier, *"Eine Kennzeichnung der reell abgeschlossenen Körper,"* Abh. Math. Sem. Univ. Hamburg, vol. 5, pp. 225–231, 1927 ([DOI: 10.1007/BF02952522](https://doi.org/10.1007/BF02952522)).
  - David G. Cantor, *"On Arithmetical Algorithms over Finite Fields,"* J. Combinatorial Theory, Series A, vol. 50, no. 2, pp. 285–300, 1989 ([DOI: 10.1016/0097-3165(89)90020-4](https://doi.org/10.1016/0097-3165(89)90020-4)).
  - Shuhong Gao and Todd Mateer, *"Additive Fast Fourier Transforms Over Finite Fields,"* IEEE Trans. Information Theory, vol. 56, no. 12, pp. 6265–6272, 2010 ([DOI: 10.1109/TIT.2010.2079016](https://doi.org/10.1109/TIT.2010.2079016)).
- **Reed–Solomon Codes, Cauchy Inversion, Bounded-Distance Errors-and-Erasures & Fast Solvers:**
  - Samuel Schechter, *"On the Inversion of Certain Matrices,"* Mathematics of Computation, vol. 13, no. 66, pp. 73–77, 1959 ([DOI: 10.1090/S0025-5718-1959-0105798-2](https://doi.org/10.1090/S0025-5718-1959-0105798-2)).
  - Irving S. Reed and Gustave Solomon, *"Polynomial Codes over Certain Finite Fields,"* J. SIAM, vol. 8, no. 2, pp. 300–304, 1960 ([DOI: 10.1137/0108018](https://doi.org/10.1137/0108018)).
  - G. David Forney, Jr., *"On Decoding BCH Codes,"* IEEE Trans. Information Theory, vol. 11, no. 4, pp. 549–557, 1965 ([DOI: 10.1109/TIT.1965.1053825](https://doi.org/10.1109/TIT.1965.1053825)).
  - Elwyn R. Berlekamp, *Algebraic Coding Theory*, McGraw-Hill, 1968; James L. Massey, *"Shift-Register Synthesis and BCH Decoding,"* IEEE Trans. Information Theory, vol. 15, no. 1, pp. 122–127, 1969 ([DOI: 10.1109/TIT.1969.1054260](https://doi.org/10.1109/TIT.1969.1054260)).
  - David G. Cantor and Hans Zassenhaus, *"A New Algorithm for Factoring Polynomials over Finite Fields,"* Math. Comp., vol. 36, no. 154, pp. 587–592, 1981 ([DOI: 10.1090/S0025-5718-1981-0606517-5](https://doi.org/10.1090/S0025-5718-1981-0606517-5)).
  - Lloyd R. Welch and Elwyn R. Berlekamp, *"Error Correction for Algebraic Block Codes,"* U.S. Patent 4,633,470, December 1986.
  - Peter L. Montgomery, *"Speeding the Pollard and Elliptic Curve Methods of Factorization,"* Math. Comp., vol. 48, no. 177, pp. 243–264, 1987 ([DOI: 10.1090/S0025-5718-1987-0866113-7](https://doi.org/10.1090/S0025-5718-1987-0866113-7)).
  - Joachim von zur Gathen and Jürgen Gerhard, *Modern Computer Algebra* (3rd ed.), Chapter 11 (Fast Euclidean / Half-GCD), Cambridge University Press, 2013 ([DOI: 10.1017/CBO9781139856065](https://doi.org/10.1017/CBO9781139856065)).
- **Direct `GF(2^8)` SIMD, Cache-Tiling & Guarded Cantor `GF(2^16)` Parity-Update Insights:**
  - Correspondence with Jeff Reid <jeffareid@jeffareid.net> (`R = 1, 2, 5, 7` single-pass GFNI, zero-spill AVX2 tiling, hoisted read-modify-write parity updates, and guarded Cantor `GF(2^16)` parity updates).
- **Reference Benchmark Baselines & API Heritage:**
  - Christopher A. Taylor (`catid`), [Leopard-RS (`github.com/catid/leopard`)](https://github.com/catid/leopard) — API heritage and `N <= 65,536` additive-FFT reference benchmarks.
  - Intel Corporation, [Intel Intelligent Storage Acceleration Library (`github.com/intel/isa-l`)](https://github.com/intel/isa-l) — 512-bit and 256-bit Cauchy Reed–Solomon benchmark baseline.

---

## License

BSD-3-Clause — see [License.md](../License.md).
