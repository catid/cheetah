# Cheetah — Benchmarks & Architecture

> **Navigation:** [Overview](../README.md) · [Detailed Tables](benchmark_tables.md) · [Usage & API](USAGE.md) · [Math in 5 Minutes](../math.md) · [Full Proofs](../math_details.md) · [Implementation & SIMD Details](../code_details.md)

Cheetah is a zero-allocation Reed–Solomon library scaling up to **16,777,216 (`2^24`) shards** over primitive **`GF(2^8)` (`0x11D`, $`x^8 + x^4 + x^3 + x^2 + 1`$)**. Any `K` surviving shards reconstruct lost data bit-for-bit, any `e` silent corruptions plus `s` erasures within **`2e + s <= R`** heal with **zero extra parity bytes**, and one binary dispatches across **9 bit-exact CPU ISAs (`+ AUTO`)**.

### Key Verified Numbers

- **Storage Stripes (`10+6`, `256 KiB`, `8T`):** **`524.6 GB/s`** warm encode (**`1.38×`** vs. 512-bit Intel ISA-L; **`441.4 GB/s`**, **`1.74×`** at `64 KiB`) and **`1,199.3 GB/s`** (`1.20 TB/s`, **`2.15×`**) 1-loss repair ([cheetah_10plus6_shootout_9980x.csv](../results/cheetah_10plus6_shootout_9980x.csv)).
- **Delta Parity Updates (`0 B` workspace for `U <= 4, R <= 64`) & Wide-Stripe Cantor Batch Schedules (caller workspace):** **`1,854.7 GB/s`** (`5.71×` vs. full encode, `10+6` `1 MiB` `8T`, `0 B` workspace) and **`1,543.3 GB/s`** (`57.22×`, `1,000+64` `4 KiB` `1T`, `0 B` workspace) in [results/](../results/); standalone idle-pinned 9980X `AVX-512+GFNI` HighRate `PhiLCH16` Cantor microbenchmarks (`T == R`, power-of-two `R >= 64`) reach **`1,820.55 GB/s`** `1T` (`8,192+64`, `U = 61`, `1,408 B`, `204,800 B` workspace) and **`150.70 GB/s`** `1T` (`8,192+1,024`, `U = 32`, `64 KiB`, `2,187,264 B` workspace).
- **Silent-Corruption Scrub & Repair (`10+4`, `1 MiB`, `64T`):** **`1,883.61 GB/s`** 1-erasure repair, **`1,360.14 GB/s`** `0 B`-workspace clean scrub, and **`1,320.29 GB/s`** `0e` self-heal ([shard_ec_benchmarks.csv](../results/shard_ec_benchmarks.csv)).
- **Large & Ultra-Wide Scaling (`64T` / `63T`):** **`553.60 GB/s`** encode (`256+64`, `64 KiB`), **`637.68 GB/s`** 4-loss decode (`192+64`, `64 KiB`), **`419.24 GB/s`** encode (`1M+64`, `64 B`, `16T`), **`158.15 GB/s`** encode at `16.7M` (`64 B`, `63T`; `155.00` at `64T`), and **`98.86 / 94.47 GB/s`** wide `PhiLCH32` repair (`94,208+4,096`, `e = 1,056 / 2,048`).
- **Small Stripes & ARM64:** **`158.83 GB/s`** `1T` encode (`12+4`, `1,408 B`; `157.47 GB/s` on `16+4`), **`90.53 / 71.37 GB/s`** `8T` encode / 4-loss decode on Linux `ARM Neoverse-V2` (`16+4`, `1 MiB`), and **`90.69 / 80.19 GB/s`** on Apple `M4 Max` (`10+6`, `1 MiB`, `8T`).

### Measurement Methodology

- **Hosts & Builds:** Idle pinned **AMD Ryzen Threadripper 9980X** (`64C/128T`, `8 × 32 MiB = 256 MiB` L3, `GCC 13.3 -O3`, `PGO=OFF`, `LTO=OFF`), Linux `72`-core `ARM Neoverse-V2` (`GCC 13.3 -O3`), and Apple `M4 Max` / `M5 Max` (`AppleClang`).
- **Metric (`GB/s` = `10^9 B/s`):** Original payload throughput (`K * S / t_p50`) using `CLOCK_MONOTONIC_RAW` medians (`std::chrono::steady_clock` in the cross-platform `RS(10+6)` ISA-L harness `bench_10plus6_isal.cpp`) after warmup. Every measurement verifies exact bit-for-bit reconstruction.
- **Warm vs. Cold Cache:** *Warm* repeats on one stripe (at `4 MiB`, `10+6 = 64 MiB` spills beyond one `32 MiB` CCD L3); *Cold* rotates across disjoint stripes larger than aggregate LLC to measure DRAM speed. Full raw CSV/JSON datasets live in [results/](../results/).

### Contents

- [RS(10+6) Shootout vs. 512-Bit Intel ISA-L](#rs106-shootout-vs-512-bit-intel-isa-l)
- [Incremental Parity Updates & Unpadded Shard Lengths (`1 / 2 / 4 B`)](#incremental-parity-updates--unpadded-shard-lengths-1--2--4-b)
- [How Cheetah Works](#how-cheetah-works)
- [Full-Range Scaling (`N = 16` to `16,777,216` Shards)](#full-range-scaling-n--16-to-16777216-shards)
- [Silent-Corruption Detection & Self-Healing (`verify`, `locate`, `correct`)](#silent-corruption-detection--self-healing-verify-locate-correct)
- [Benchmarks vs. Leopard and Intel ISA-L (`N <= 65,536`)](#benchmarks-vs-leopard-and-intel-isa-l-n--65536)
- [Small-Codeword Benchmarks (`N <= 256`) & Where Competitors Lead](#small-codeword-benchmarks-n--256--where-competitors-lead)
- [Verified ARM64 Performance (Linux Neoverse-V2 & Apple Silicon)](#verified-arm64-performance-linux-neoverse-v2--apple-silicon)
- [Supported CPUs & Runtime Dispatch](#supported-cpus--runtime-dispatch)
- [Credits & References](#credits--references)

---

## RS(10+6) Shootout vs. 512-Bit Intel ISA-L

Idle pinned 9980X shootout (`1T = CPU 2`, `8T = CCD0`, `1,320` rows in [cheetah_10plus6_shootout_9980x.csv](../results/cheetah_10plus6_shootout_9980x.csv)). Each ISA-L cell credits `max(unchunked, best_chunked)` across `4 KiB..32 KiB`, timing full per-stripe recovery end-to-end (`cheetah_plan_recover` vs. `gf_invert_matrix` + `ec_init_tables` + `ec_encode_data`; historical CSV `op` labels retain `decode_*` / `update_parity_*`). Below compares `CHEETAH_ENGINE_DIRECT` against 512-bit ISA-L (`CHEETAH_ENGINE_AUTO` uses `GF256_LCH` on `10+6`, evaluating its precomputed `60 B` `10×6` LCH matrix via `Direct`'s 1-pass pretransposed GFNI kernel on cache-temporal `AVX-512+GFNI` and `AVX2+GFNI` calls while preserving exact `GF256_LCH` wire parity; both engines are in the CSV). In `v3.0.0`, `tests/bench_10plus6_isal.cpp` resets the cold-ring `slot_cursor` to `0` after the pre-op stripe-restore pass so cold-DRAM operations (`cold 1T 256 KiB 6-loss decode`, etc.) never overlap L3-warm slots left behind by the restore loop.

![Cheetah vs 512-Bit Intel ISA-L RS(10+6) Shootout](charts/cheetah_10plus6_vs_isal.png)

### `RS(10+6)` `AVX-512+GFNI` Summary (`Cheetah DIRECT` vs. Best 512-Bit Intel ISA-L, GB/s)

| Mode & Threads | Operation | `32 KiB` | `64 KiB` | `256 KiB` | `1 MiB` | `4 MiB` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Warm `1T`** | Encode | **61.4** / 46.6 (`1.32×`) | **70.7** / 43.9 (`1.61×`) | **70.4** / 38.3 (`1.84×`) | **70.0** / 38.4 (`1.83×`) | **44.2** / 16.8 (`2.63×`) |
| **Warm `1T`** | 6-Loss Decode | **67.5** / 31.1 (`2.17×`) | **69.4** / 32.9 (`2.11×`) | **70.6** / 33.1 (`2.13×`) | **70.9** / 26.2 (`2.71×`) | **44.9** / 15.1 (`2.97×`) |
| **Warm `8T`** | Encode | 229.2 / **280.5** (`0.82×`) | **441.4** / 254.4 (`1.74×`) | **524.6** / 379.5 (`1.38×`) | **433.0** / 301.2 (`1.44×`) | **58.9** / 41.2 (`1.43×`) |
| **Warm `8T`** | 6-Loss Decode | **270.4** / 91.6 (`2.95×`) | **374.5** / 140.8 (`2.66×`) | **399.3** / 283.0 (`1.41×`) | **323.0** / 301.2 (`1.07×`) | **58.9** / 42.4 (`1.39×`) |
| **Cold `1T`** | Encode | **14.1** / 13.7 (`1.03×`) | **22.0** / 13.0 (`1.70×`) | **21.9** / 14.0 (`1.56×`) | **20.2** / 12.0 (`1.68×`) | **33.0** / 11.8 (`2.81×`) |
| **Cold `1T`** | 6-Loss Decode | **14.8** / 12.6 (`1.17×`) | **16.8** / 12.1 (`1.39×`) | **17.0** / 12.3 (`1.39×`) | **16.5** / 11.6 (`1.42×`) | **31.1** / 11.4 (`2.72×`) |
| **Cold `8T`** | Encode | 24.5 / **24.7** (`0.99×`) | **24.6** / 24.5 (`1.01×`) | **24.8** / 24.3 (`1.02×`) | **24.5** / 24.3 (`1.01×`) | **37.4** / 23.9 (`1.56×`) |
| **Cold `8T`** | 6-Loss Decode | **23.8** / 21.6 (`1.11×`) | **25.6** / 24.3 (`1.05×`) | **24.8** / 23.5 (`1.06×`) | **24.6** / 23.7 (`1.04×`) | **37.5** / 23.5 (`1.60×`) |

- **1-Loss Repair & Random Decode (`8T` warm):** Cheetah reaches **`1,199.3 GB/s`** (`2.15×` vs. ISA-L `559.0`) on `256 KiB` 1-loss repair (`1,078.2` `AUTO`), **`989.6 GB/s`** (`1.64×` vs. `603.8`) at `1 MiB`, **`621.8 GB/s`** (`5.05×` vs. `123.2`, `AUTO`; `322.7` `DIRECT`) at `32 KiB`, and **`677.7 GB/s`** (`1.76×` vs. `384.7`) on `256 KiB` random decode.
- **Non-GFNI `AVX2` (`10+6` & Wide-`K`):** Cheetah beats ISA-L `AVX2` encode by **`1.51×–1.59×`** warm `1T` across `32 KiB–1 MiB` (`DIRECT` `22.4–22.7`, `AUTO` `22.6–24.4` vs. `14.2–14.8 GB/s`), up to **`1.56×`** warm `8T` (`DIRECT` `169.7`, `AUTO` `173.3` vs. `107.0–119.8`), and **`1.27×–1.34×`** cold `8T` 6-loss decode across `32 KiB–1 MiB`. Cold-DRAM wide-`K` `AVX2` 4-loss decode sustains **`12.02–12.96 GB/s`** `1T` (`12+4`/`16+4`) and **`30.11 GB/s`** `8T` (`16+4` `256 KiB`), with `10+6` `1T` 6-loss at **`8.33 GB/s`**.
- **Where ISA-L Leads (Plotted `8T` Points):** Warm `32 KiB 8T` encode against `DIRECT` (`280.5` vs. `229.2` `DIRECT`, where `AUTO` leads at **`344.4 GB/s`**) and cold `32 KiB 8T` encode by `0.8%` (`24.7` vs. `24.5`). Cheetah `DIRECT` beats ISA-L on all `5/5` warm `8T` 6-loss decode cells (including **`323.0`** vs. `301.2` at `1 MiB`) and all `5/5` warm `8T` 1-loss repair cells (including **`164.6`** `DIRECT` / **`191.5`** `AUTO` vs. `151.7` at `4 MiB`).
- **Where ISA-L Leads (Single-Shard Delta Updates):** ISA-L's `ec_encode_data_update` leads 7/10 warm `10+6` `DIRECT` `update_parity_delta` cells (e.g., `333.2` vs. `325.4` `AUTO` / `299.6` `DIRECT` at `64 KiB 1T`; `1,927.9` vs. `1,739.2` at `1 MiB 8T`). Cheetah `DIRECT` leads warm `1T` at `1 MiB`–`4 MiB` (`216.2`, `137.2` vs. `212.1`, `114.7`; `AUTO` leads `256 KiB 1T` at `204.4` vs. `198.2` and `64 KiB 8T` at `863.9` vs. `849.9`), cold `32–64 KiB 8T` (`55.5`, `54.3` vs. `50.0`, `47.7`), and warm `64 KiB–4 MiB 8T` `update_parity` (`852.6`, `1,555.8`, `1,675.3`, `584.1` vs. `766.5`, `1,352.7`, `1,468.6`, `493.1`).

---

## Incremental Parity Updates & Unpadded Shard Lengths (`1 / 2 / 4 B`)

All `U = 1..4` rows below run with **`0 B` caller workspace** (`AVX-512+GFNI`, [results/](../results/); historical CSV operation columns `update_parity` [`old_data != NULL`], `update_parity_delta` [`old_data == NULL`], and `update_parity_batch` all route through unified `cheetah_plan_update_parity` across each row's engine (`CHEETAH_ENGINE_DIRECT`, `CHEETAH_ENGINE_GF256_LCH`, `CHEETAH_ENGINE_PHILCH16`, or `CHEETAH_ENGINE_PHILCH32`), while historical `TOWER_LCH` maps by `(K, R)` regime to `CHEETAH_ENGINE_PHILCH16` for `257 <= K + R <= 65,536` [such as `300+40` and `1,000+64` below] and `CHEETAH_ENGINE_PHILCH32` for `K + R >= 65,537` in `CHEETAH_2.0`), showing effective stripe goodput `K * S / t` and speedup over full encode (`2.91×–57.22×` for `U = 1`). Byte-field (`GF(2^8)`) codecs accept any length down to `1 B`, while `GF(2^16)` and `GF(2^32)` require only `2 B` and `4 B` alignment—eliminating 64-byte padding.

![Cheetah Incremental Parity Updates & Unpadded Shard-Length Support](charts/cheetah_v11_update_odd_s.png)

### Incremental Parity Updates (`0 B` Workspace, Effective Goodput GB/s & Speedup vs. Full Encode)

| Shape (`K+R`, `S`, Threads) | Engine | `update_parity` (`U=1`) | `update_parity_delta` (`U=1`) | `update_parity_batch` (`U=2`) | `update_parity_batch` (`U=4`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `16+4` (`64 KiB`, `1T`) | `DIRECT` | **654.4** (`10.12×`) | **724.6** (`11.08×`) | **490.4** (`7.27×`) | **310.2** (`4.57×`) |
| `16+4` (`923 B`, `1T`) | `DIRECT` | **269.6** (`3.26×`) | **248.5** (`3.00×`) | **233.6** (`2.82×`) | **174.1** (`2.10×`) |
| `10+6` (`64 KiB`, `1T`) | `GF256_LCH` | **296.9** (`4.25×`) | **324.4** (`8.35×`) | **244.4** (`5.85×`) | **115.7** (`2.92×`) |
| `10+6` (`1 MiB`, `1T`) | `GF256_LCH` | **173.9** (`2.91×`) | **218.6** (`7.05×`) | **125.2** (`4.02×`) | **69.9** (`2.27×`) |
| `10+6` (`1 MiB`, `8T`) | `GF256_LCH` | **1,587.5** (`5.05×`) | **1,854.7** (`5.71×`) | **946.7** (`2.94×`) | **499.8** (`1.50×`) |
| `32+32` (`923 B`, `1T`) | `GF256_LCH` | **149.8** (`6.18×`) | **154.5** (`6.37×`) | **124.7** (`5.21×`) | **67.2** (`2.82×`) |
| `32+32` (`987 B`, `1T`) | `GF256_LCH` | **155.7** (`6.50×`) | **159.7** (`6.64×`) | **119.6** (`4.98×`) | **68.8** (`2.86×`) |
| `32+32` (`1,228 B`, `1T`) | `GF256_LCH` | **164.5** (`6.69×`) | **170.1** (`6.89×`) | **117.7** (`4.77×`) | **73.4** (`2.98×`) |
| `300+40` (`4 KiB`, `1T`) | `TOWER_LCH` | **683.1** (`20.36×`) | **723.4** (`21.80×`) | **373.8** (`11.21×`) | **171.4** (`5.09×`) |
| `300+40` (`1,228 B`, `1T`) | `TOWER_LCH` | **284.1** (`10.81×`) | **296.3** (`11.31×`) | **158.0** (`6.03×`) | **73.8** (`2.82×`) |
| `1,000+64` (`4 KiB`, `1T`) | `TOWER_LCH` | **1,460.8** (`54.19×`) | **1,543.3** (`57.22×`) | **864.6** (`32.08×`) | **413.5** (`15.29×`) |

### Wide-Stripe Cantor `GF(2^16)` Batch Updates (`K = 8,192`, Caller Workspace)

While `cheetah_plan_update_parity` supports all `0 <= U <= K` and any shard length `0 < S <= SIZE_MAX / 4` divisible by field granularity (`2 B` on `PhiLCH16`), internal heuristic dispatch on **`AVX-512+GFNI` canonical HighRate Zero-Spillover `PhiLCH16` (`T == R`, power-of-two `R >= 64`)** splits `S` into its `64 B`-aligned bulk prefix `bulk_bytes = (S / 64) * 64` and `S % 64` tail, running two specialized 512-bit Cantor-basis batch schedules over `bulk_bytes >= 64` in caller workspace across `REPLACE` & `DELTA` updates and multi-threaded slice execution (`Cantor Coset Compact-64` at `R == 64`, auto-selected when active density is `>= 6` updates per touched 64-coset across `1..64`-update coset runs; and `Cantor Rational-32` across power-of-two `R >= 64`, auto-selected at `>= 16` updates for `R == 64` or `>= 5` for `R >= 128`, multiplying both numerator and denominator of each `1 <= u <= 32`-pole chunk by $`(X \oplus y_{\mathrm{dummy}})^{32 - u}`$ ($`y_{\mathrm{dummy}}`$ outside the active evaluation set) to preserve $`H/D`$ with a **monic degree-32** $`D(X)`$ so $`\deg \tilde{D} = \deg(D \oplus s_5) \lt 32`$ and $`\deg H \lt 32`$ evaluate $`H(x_r)/(\tilde{D}(x_r) \oplus s_5(\omega_{r_0}))`$ via 32-point LCH transforms, while any `S % 64` tail and `PhiLCH32` / other shapes run the general panel stepper). The standalone idle-pinned 9980X microbenchmark rows below (`204,800 B` and `2,187,264 B` caller workspace, measured prior to multi-threaded Cantor slice partitioning; separate from `results/*.csv`) compare `1T` Cantor schedules against the `8T` panel stepper:

| Schedule | Shape (`K + R`, `S`) | Batch Size (`U`) | Threads & Active ISA | Median Latency | Effective Goodput (`K * S / t`) |
| :--- | :--- | :---: | :--- | ---: | ---: |
| **Cantor Coset Compact-64** | `8,192 + 64` (`1,408 B`) | `U = 61` (aligned 64-coset) | `1T` `AVX-512+GFNI` | `6.336 µs` | **1,820.55 GB/s** |
| **Cantor Rational-32** | `8,192 + 1,024` (`64 KiB`) | `U = 32` (scattered) | `1T` `AVX-512+GFNI` | `3,562.548 µs` | **150.70 GB/s** |
| **Panel-Stepper Batch (`8T`)** | `8,192 + 64` (`1,408 B`) | `U = 61` | `8T` `AVX-512+GFNI` | `74.010 µs` | **155.85 GB/s** |
| **Panel-Stepper Batch (`8T`)** | `8,192 + 1,024` (`64 KiB`) | `U = 32` | `8T` `AVX-512+GFNI` | `4,149.769 µs` | **129.37 GB/s** |

### Unpadded & Odd-Byte Shard Lengths (`1 / 2 / 4 B` Field Granularity, `1T`, `AVX-512+GFNI`, GB/s)

| Profile & Shape | Granularity | Encode | Decode (Burst) | Verify (Clean) | Correct (`1e`) |
| :--- | :---: | ---: | ---: | ---: | ---: |
| Packet Shred `32+32` (`923 B` odd, unpadded) | `1 B` | **24.07** | **21.71** | **19.10** | **8.33** |
| Packet Shred `32+32` (`960 B` padded-64) | `1 B` | 29.53 | 26.98 | 27.52 | 10.72 |
| Packet Shred `32+32` (`987 B` odd, unpadded) | `1 B` | **23.85** | **21.81** | **19.29** | **8.57** |
| Packet Shred `32+32` (`1,024 B` padded-64) | `1 B` | 29.59 | 27.17 | 27.34 | 11.07 |
| Packet Shred `32+32` (`1,228 B` unpadded) | `1 B` | **24.59** | **22.51** | **21.54** | **9.67** |
| Packet Shred `32+32` (`1,280 B` padded-64) | `1 B` | 29.18 | 27.76 | 27.65 | 12.30 |
| Direct `16+4` (`923 B` odd, unpadded) | `1 B` | **82.06** | **50.47** | **70.32** | **11.39** |
| Direct `10+4` (`1,408 B` MTU) | `1 B` | **147.00** | **69.96** | **112.19** | **13.71** |
| Tower `300+40` (`1,228 B` unpadded, `2 B`-aligned) | `2 B` | **26.37** | **19.77** | **25.70** | **20.09** |

---

## How Cheetah Works

![Cheetah Architecture: Automatic Engine Selection up to 16.7M Shards & Subfield-Collapsed Pipelines](charts/cheetah_architecture.png)

`CHEETAH_ENGINE_AUTO` picks one of four bit-exact engines strictly from `(K, R)`:

- **Direct Cauchy (`N <= 256` with `K <= 4` or `R <= 4`, and `N <= 65,536` with `R <= 2`):** Single-pass cache-tiled Cauchy matrix kernels plus RAID-5/RAID-6 XOR fastpaths, prepacked `1T` direct encoding, and `0 B` verify workspace (`K <= 1,024` or `R = 1`).
- **`GF(2^8)` Pruned LCH (`N <= 256`, `K >= 5` and `R >= 5`):** Native 1-byte Radix-8 additive FFT with single-pass hardware affine decode, unpadded shard lengths down to `1 B`, and fast streaming barycentric repair for up to `12` erasures on one-shot recovery (`24` on internal precomputed `K <= 64` codec repair hooks; `16` on `PhiLCH16`).
- **`PhiLCH16` (`257 <= N <= 65,536`, `R >= 3`):** Quadratic `GF(2^16)` tower over `GF(2^8)` (`0x11D`) collapsing the top `8` stages into byte-width `GF(2^8)` butterflies, paired with coset FWHT locators, cropped small-loss transforms, and `2 B`-aligned shards.
- **`PhiLCH32` (`65,537 <= N <= 16,777,216`):** Quartic `GF(2^32)` tower collapsing `16` upper stages (`8` in `GF(2^8)` + `8` in `GF(2^16)`), leaving at most `8` cache-local `GF(2^32)` stages and scaling `256×` past the traditional `2^16` Reed–Solomon ceiling.

### Why Tower-LCH Outperforms Classic 16-Bit FFTs

- **Subfield collapse cuts wide multiplies:** Classic `GF(2^16)` LCH-FFT stops at `65,536` shards and pays ~4× the byte work of `GF(2^8)` on every stage. Collapsing upper stages into `GF(2^8)` and `GF(2^16)` sustains **`6.05×–13.40×` faster encode** and **`6.19×–14.72×` faster decode** than Leopard 2 GFNI on `1–4 GiB` stripes (`64T`, `64 KiB`).
- **Cache blocking & non-temporal DRAM streaming:** Above L3 capacity, non-temporal stores eliminate DRAM read-for-ownership traffic while L2 butterfly staging keeps huge transforms cache-resident.

For full derivations and kernel internals, see **[math.md](../math.md)**, **[math_details.md](../math_details.md)**, and **[code_details.md](../code_details.md)**.

---

## Full-Range Scaling (`N = 16` to `16,777,216` Shards)

Measured on the idle 9980X (`CHEETAH_ENGINE_AUTO`, `AVX-512+GFNI`, rate `0.75`, verified across burst, seeded random, and 4-loss masks; full 68-row dataset in [full_range_16m.csv](../results/full_range_16m.csv)).

![Cheetah Full-Range Scaling from 16 to 16.7M Shards (64T and 1T)](charts/cheetah_full_range_16m.png)

### Beyond the `2^16` Ceiling — `131K` to `16.7M (2^24)` Highlights (`PhiLCH32`)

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

### High-Rate Small-Loss Recovery (`10K..66K` Stripes, `AVX-512+GFNI`)

Reduced-quotient locators, cropped bulk inverse transforms, and subfield-factored `GF(2^32)` residual recovery keep small-loss rebuilds near memory bandwidth ([results/](../results/)):

| Shape (`K + R`, `S`, Threads) | `E_d = 1` (GB/s) | `E_d = 4` (GB/s) | `E_d = 8` (GB/s) | `E_d = 16` (GB/s) | `E_d = 32` (GB/s) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `10,000 + 1,000` (`4 KiB`, `1T`) | **40.95** | **15.71** | 10.91 | 7.64 | 14.11 |
| `65,537 + 1,000` (`4 KiB`, `1T`) | **39.36** | **27.40** | 18.62 | 16.07 | 17.32 |
| `65,537 + 1,000` (`4 KiB`, `8T`) | **227.65** | **159.19** | 71.78 | 69.45 | — |

### Deferred-Shear, Toom-2.5 & Transposed Product-Tree Highlights

Idle pinned 9980X (`1T = CPU 8`, `8T = CCD1 CPUs 8..15`; full tables in [benchmark_tables.md](benchmark_tables.md) and raw records in [results/](../results/)):

| Mechanism & Path | Shape (`K+R`, `S`) | `1T` `AVX-512+GFNI` (GB/s) | `8T` `AVX-512+GFNI` (GB/s) | `1T` `AVX-512` / `AVX2` (GB/s) | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Deferred-Shear Encode** (`GF16`) | `10,000+4` (`4 KiB` / `64 KiB`) | **24.38** / **22.35** | **68.39** / **49.41** *(MT HighRate)* | 20.81 / 18.28 (`4 KiB`) | Control `10K+1K` (`4 KiB`): **11.22** (`1T`) / **42.87** (`8T`) |
| **Deferred-Shear Encode** (`GF32`) | `65,537+16` (`4 KiB` / `64 KiB`) | **21.35** / **20.84** | **44.77** / **51.70** *(MT HighRate)* | 11.21 / 10.69 (`4 KiB`) | Control `65K+1K` (`4 KiB`): **12.50** (`1T`) / **36.40** (`8T`) |
| **Deferred-Shear Cropped IFFT** (`GF16`) | `10,000+1,000` (`e=16`, `4 / 64 KiB`) | **19.17** / **19.78** | **67.53** / **42.31** | 5.42 / 4.04 (`4 KiB`) | `PreparedRepairPlan` (`0 B` WS): **8.81** (`1T`) / **50.27** (`8T`) |
| **Deferred-Shear Cropped IFFT** (`GF32`) | `65,537+1,000` (`e=16`, `4 KiB`) | **19.59** (`13.71 ms`) | **45.45** (`5.91 ms`) | 12.76 / 10.68 | `e=64`: **17.08** (`1T`) / **46.53** (`8T`) |
| **Shard-EC Multi-Error** (`e=2/3/4` cor) | `192+64` (`4 KiB`) | **20.30 / 19.02 / 17.93** | **46.25 / 39.86 / 34.62** | 14.79..13.21 / 10.25..8.98 | `64 KiB 8T`: **51.54 / 45.19 / 41.27**; mix `e=2,s=2`: **18.62** (`1T`) |
| **Toom-2.5 `PreparedRepairPlan`** (`SubfieldBary`) | `65,537+1,000` (`4 KiB`, `e=8 / 16`) | **11.79** / **7.78** | **46.32** / **39.61** | 6.34..4.23 / 4.87..3.00 | `0 B` `1T` WS; `70K+1K`: **12.11** (`e=8`) / **7.74** (`e=16`) |
| **Toom-2.5 `PreparedRepairPlan`** (`Dense` / `Dual`) | `4,096+48` / `4,096+64` (`4 KiB`, `e=8`) | **22.80** / **21.84** | **152.49** / **148.74** | 9.11 / 6.47..6.67 | `0 B` `1T` WS; `e=16`: **11.64 / 87.45** (`Dense`), **11.32 / 80.76** (`Dual`) |
| **Transposed Product-Tree `U^T`** (`lch32`) | `65,537+1,000` (`4 KiB`, `e=512 / 1,000`) | **11.81** / **10.47** | **35.27** / **27.04** | 6.89..6.24 / 5.90..5.34 | Eliminates bulk derivative FFTs |
| **Transposed `U^T` Forney** (`Loc/Cor`) | `65,537+1,000` (`4 KiB`, `e=64 / 256 / 500`) | **11.98/11.54**, **10.80/10.02**, **9.74/8.55** | **31.74/28.88**, **25.59/22.60**, **21.72/17.64** | — | Full-radius `e = R/2 = 500` self-healing at **17.64 GB/s** (`8T`) |

### Small-Stripe, Wide-`q=2048` & Residual Highlights

Additional certified 9980X highlights ([results/](../results/)):

| Mechanism & Path | Shape (`K + R`, `S`, Threads) | Active ISA | Goodput (GB/s) | Notes |
| :--- | :--- | :--- | ---: | :--- |
| **Prepacked `1T` Direct (`DIRECT`)** | `12+4` (`1,408 B`, `1T`) | `AVX-512+GFNI` / `AVX2` | **158.83** / **38.02** | 4-loss `DIRECT` decode (`1T`, `AVX-512+GFNI`): **74.37 GB/s** |
| **Multi-Core `GF256_LCH` (`T=16`)** | `64+16` (`1,408 B`, `63T`) | `AVX-512+GFNI` | **107.36** enc / **69.72** dec | 16-loss `GF256_LCH` decode (`48,320 B` workspace) |
| **Single-Pass `T=64` `GF256_LCH`** | `192+64` (`4 KiB`, `8T` / `1T`) | `AVX-512+GFNI` | **154.01** enc / **119.80** dec (`8T`) | 64-loss decode (`1T`: **27.38 GB/s**); `8T` `verify` / `1e`: **191.99 / 85.49 GB/s** |
| **L1D-Stack `PreparedRepairPlan`** *(internal codec hook)* | `65,537+16` (`4 KiB`, `1T`, `e=16`) | `AVX-512+GFNI` / `AVX2+GFNI` / `AVX2` | **16.21** / **17.28** / **18.16** | Internal `IErasureCodec` multi-stripe hook (`<= 12 KiB` stack, `0 B` WS; public C11 uses `cheetah_plan_recover`) |
| **Wide `PhiLCH32` (`q=2048`, L2-Tiled)** | `94,208+4,096` (`64 KiB`, `63T`) | `AVX-512+GFNI` | **98.86** (`e=1,056`) / **94.47** (`e=2,048`) | `8 KiB 8T`: **46.15** (`e=1,056`) / **43.09 GB/s** (`e=2,048`) |
| **Wide `PhiLCH16` (`q=1024`)** | `12,288+4,096` (`64 KiB`, `1T`, `e=1,024`) | `AVX-512+GFNI` | **6.21** | Single-core `PhiLCH16` `1,024`-erasure recovery |
| **Packed-64B Deferred Shear** | `1,048,512+64` (`64 B`, `16T`) | `AVX-512+GFNI` | **419.24** | `65,536+64` (`64 B`, `1T`): **34.95** (`AVX-512+GFNI`) / **18.18** (`AVX2+GFNI`) |
| **Packed-64B Deferred Shear** | `16,777,152+64` (`64 B` / `192 B`, `63T`) | `AVX-512+GFNI` | **158.15** / **107.28** | `16,777,152+64` (`64 B`, `64T` in `full_range_16m.csv`): **155.00 GB/s** |
| **Incremental Residual Shard-EC** | `1,024+512` (`64 KiB`, `63T` / `1T`, `256e`) | `AVX-512+GFNI` | **38.05** (`63T`) / **7.37** (`1T`) | Live parity-locator extension + verified-prefix retention |
| **Bit-Sliced Non-GFNI `AVX2` Shard-EC** | `10+4` (`64 KiB`, `1T`) | `AVX2` (No GFNI) | **32.52** ver / **28.31** `1e` | `0 B` verify WS; bit-sliced projection & evaluation |

---

## Silent-Corruption Detection & Self-Healing (`verify`, `locate`, `correct`)

Cheetah detects silent bit-rot and heals corrupted plus erased shards directly over its standard Reed–Solomon parity (**`0` extra wire bytes**, `N = 2 .. 16,777,216`, all **10 concrete ISA backends (`+ AUTO`)**, zero hot-path allocations):

- **`verify` (`cheetah_plan_verify`):** Fused single-pass scrub across every engine with early-exit on mismatch and **`0 B` workspace** on all `DIRECT` `GF(2^8)` stripes, `DIRECT` `GF(2^16)` (`K <= 1,024`), portable direct paths, and `R = 1` stripes.
- **`locate` (`cheetah_plan_locate`):** Strictly read-only (`const void* const*`, safe on `PROT_READ` / `mmap`) locator accepting `erased[0..K+R-1]` (surviving slots non-`NULL`, erased slots ignored) and writing up to `max_locations` (`min(num_errors, max_locations)`) sorted corrupted shard indices in `[0, K + R)` into `out_report->error_indices` (`NULL` permitted when `max_locations == 0`), while `out_report->num_errors` always reports total located errors (`out_report->num_erasures` reports `s`) and `out_report->flags_out` sets `CHEETAH_REPORT_TRUNCATED` iff `num_errors > max_locations`.
- **`correct` (`cheetah_plan_correct`):** Atomic **Verify-Then-Commit** self-healer over unified `shards[0..K+R-1]` + `erased[0..K+R-1]` that repairs `e` unknown corruptions in place and reconstructs `s` erased shards into writable `shards[i]` destination buffers in one call across all four engines (under `CHEETAH_CORRECT_DATA_ONLY`, erased parity slots `[K..K+R-1]` are not reconstructed and may be `NULL`).

**Bounded-Distance MDS Contract:**
- **Inside radius (`2e + s <= R`):** Unique deterministic bit-exact recovery across all `S` bytes, even under adversarial bit-flips.
- **Outside radius (`2e + s > R`):** Returns `CHEETAH_NEED_MORE_DATA` when `s > R`; when `s <= R` and `2e + s > R`, bounded-distance decoding either returns `CHEETAH_UNCORRECTABLE` or converges to another valid codeword within radius `floor((R - s) / 2)` (see [math_details.md §5.1](math/06-shard-ec-syndromes.md#51-bounded-distance-mds-decoding-contract-d_min--r--1)).
- **Atomicity:** Under the disjoint-buffer contract (`include/cheetah.h`), failed calls and read-only `cheetah_plan_locate` leave **zero bytes** modified in disjoint caller shard buffers (`workspace` is scratch and `out_report` may record failure diagnostics); `CHEETAH_CORRECT_DATA_ONLY` keeps surviving parity read-only.

![Cheetah Shard-Level Error Detection & Self-Healing Throughput & Overhead](charts/cheetah_shard_ec.png)

### Verified Shard-EC Performance (`N = 14 .. 16,777,216`, `AVX-512+GFNI`, GB/s)

Complete 490-row idle 9980X dataset in [shard_ec_benchmarks.csv](../results/shard_ec_benchmarks.csv) (detailed breakdowns in [benchmark_tables.md](benchmark_tables.md)):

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

### Multi-Error Root-Finding Scaling (`e = 1 .. 128`, `Locate / Correct` GB/s)

Closed-form degree-3/4 solvers and deterministic Subspace-GCD / Subfield-GCD root finders sustain fast locate and self-heal throughput up to `e = 128` ([results/](../results/)):

| Shape (`K + R`, `S`, Threads) | `e = 1` (GB/s) | `e = 3` (GB/s) | `e = 4` (GB/s) | `e = 16` (GB/s) | `e = 64` (GB/s) | `e = 128` (GB/s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `10,000+1,000` (`4 KiB`, `1T`) | **11.48 / 11.56** | 11.30 / 11.32 | 11.16 / 11.06 | 9.56 / 8.88 | 10.24 / 6.94 | **9.91 / 6.80** |
| `65,537+1,000` (`256 B`, `1T`) | **11.64 / 10.88** | 9.95 / 9.43 | 9.73 / 9.18 | 6.75 / 6.45 | 7.43 / 5.53 | **5.11 / 3.81** |
| `65,537+1,000` (`4 KiB`, `64T`) | **112.74 / 105.68** | 105.56 / 98.46 | 104.43 / 96.85 | 91.13 / 85.59 | 63.98 / 26.88 | **51.30 / 19.92** |

For derivations and repair-engine internals, see [math_details.md §5](math/06-shard-ec-syndromes.md#5-shard-level-errors-and-erasures-grs-duals-syndrome-only-equivalence--fast-syndrome-extraction), [§6](math/07-shard-ec-solvers-and-repair.md#6-native-packet-projection-adaptive-key-equation-solvers--2-phase-syndrome-domain-repair), and [code_details.md §3.3](../code_details.md#33-silent-bit-rot-whole-shard-shard-ec-2e--s--r-vs-4-kib-witness-grid-e--r).

---

## Benchmarks vs. Leopard and Intel ISA-L (`N <= 65,536`)

Measured apples-to-apples on the idle 9980X (`1,206` verified rows in [vs_actual_leopard.csv](../results/vs_actual_leopard.csv); full tables in [benchmark_tables.md](benchmark_tables.md)). Primary decode measures shuffled max-data erasure (`E_d = R`); Part B shows seeded uniform random erasures.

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

### Multi-Core (`64T`) Scaling (`S = 64 KiB`, Rate `0.75`, `Enc / Dec` GB/s)

| `N` | `K` | Tier | Cheetah AUTO (`AVX-512+GFNI`) | Leopard 1 (AVX2) | Leopard 2 (AVX2) | Leopard 2 (256b GFNI) | Leopard 2 (AVX-512VL) | Cheetah vs. Leo2-GFNI |
| ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 512 | 384 | L3-CCD | **254.33 / 138.81** | 49.90 / 17.45 | 32.47 / 63.61 | 51.48 / 77.51 | 32.09 / 67.44 | **4.94× / 1.79×** |
| 1,024 | 768 | L3-Agg | **308.79 / 134.77** | 25.81 / 15.74 | 26.90 / 61.10 | 68.16 / 79.11 | 23.01 / 67.10 | **4.53× / 1.70×** |
| 2,048 | 1,536 | L3-Agg | **378.99 / 193.76** | 25.84 / 18.72 | 25.76 / 52.74 | 32.11 / 72.23 | 25.98 / 57.56 | **11.80× / 2.68×** |
| 4,096 | 3,072 | L3-Agg | **269.35 / 113.96** | 29.33 / 10.77 | 27.68 / 37.47 | 34.00 / 43.55 | 24.97 / 38.31 | **7.92× / 2.62×** |
| 8,192 | 6,144 | DRAM | **115.32 / 88.08** | 23.84 / 4.52 | 26.13 / 12.36 | 31.01 / 25.85 | 24.66 / 21.78 | **3.72× / 3.41×** |
| 16,384 | 12,288 | 1 GiB DRAM | **100.01 / 72.50** | 14.26 / 2.77 | 13.93 / 10.86 | 16.52 / 11.72 | 12.03 / 10.61 | **6.05× / 6.19×** |
| 32,640 | 24,480 | 2 GiB DRAM | **77.75 / 57.69** | 7.44 / 2.35 | 7.39 / 5.60 | 8.65 / 5.46 | 6.97 / 5.48 | **8.99× / 10.56×** |
| 32,768 | 24,576 | 2 GiB DRAM | **77.88 / 61.53** | 7.15 / 2.37 | 7.46 / 5.58 | 8.69 / 6.02 | 7.44 / 5.71 | **8.96× / 10.23×** |
| 32,896 | 24,672 | 2 GiB DRAM | **62.22 / 46.83** | 5.00 / 1.48 | 4.76 / 2.92 | 6.28 / 3.17 | 5.84 / 3.20 | **9.90× / 14.79×** |
| 49,152 | 36,864 | 3 GiB DRAM | **57.62 / 40.50** | 5.02 / 1.85 | 5.12 / 3.65 | 6.33 / 3.92 | 5.66 / 3.83 | **9.11× / 10.33×** |
| 65,536 | 49,152 | 4 GiB DRAM | **57.12 / 41.96** | 5.42 / 2.15 | 5.42 / 4.36 | 6.72 / 4.70 | 6.17 / 4.67 | **8.50× / 8.92×** |

- **1–4 GiB Archival & AI Checkpoints (`64T`, `64 KiB`):** Cheetah sustains **`99.94 / 76.71 GB/s`** at 1 GiB (`6.05× / 6.55×` vs. Leo2-GFNI), **`60.56 / 46.63 GB/s`** on `24,672+8,224` (`9.64× / 14.72×` vs. Leo2-GFNI; **`31.53×`** decode vs. Leopard 1), and **`41.54 / 38.77 GB/s`** on `50%`-rate `16,448+16,448` (`13.40× / 6.19×` vs. Leo2-GFNI; **`17.84× / 39.42×`** vs. Leopard 1).
- **Cold-DRAM Object Storage (`64T`, `>= 512 MiB` rotating slab):** Sweeps **all 11/11** workloads from `10+4` to `4,096+1,024` (`86.62–148.06 GB/s` encode, `1.55×–3.07×` vs. Leo2-GFNI; `84.14–191.71 GB/s` decode, `1.58×–3.62×` vs. Leo2-GFNI).

---

## Small-Codeword Benchmarks (`N <= 256`) & Where Competitors Lead

![Single-Core Small-Codeword Scaling vs Leopard & ISA-L (N <= 256)](charts/small_1t_vs_leopard.png)
![Small Realistic Workloads vs Leopard & ISA-L (Packet/QUIC FEC & Small Object Storage)](charts/small_workloads_vs_leopard.png)

Across all `1,206` rows in [vs_actual_leopard.csv](../results/vs_actual_leopard.csv), Cheetah wins **100%** of max-data and random decode cells, all `20/20` `64T` large-code points (`21/21` at `4 KiB`), all `11/11` cold-DRAM storage points, and all `10/10` `1T` Packet/QUIC points. Competitors lead only **4 encode-only cells** (Cheetah wins both decode modes on all four):

| Workload (`K + R`, `S`, Mode) | Competitor Encode Lead (GB/s) | Cheetah Encode (GB/s) | Cheetah vs. Leo2-GFNI Decode (GB/s) | Cheetah vs. Leo2-GFNI Random Decode (GB/s) |
| :--- | :--- | ---: | :---: | :---: |
| `16+4` (`1 MiB`, Cold `1T` storage) | Leo2-GFNI **24.69** (`1.03×`) | 23.97 | **19.32** vs. 9.77 (ISA-L 18.08) | **21.46** vs. 8.05 (ISA-L 11.17) |
| `12+4` (`64 KiB`, Warm `MT` scaling) | Leo2-GFNI **263.06** | 204.97 | **187.07** vs. 105.41 (`1.77×`) | **216.82** vs. 80.78 (`2.68×`) |
| `16+4` (`64 KiB`, Warm `MT` storage) | Leo2-GFNI **313.48** (ISA-L AVX2 280.94) | 272.42 | **209.69** vs. 122.47 (ISA-L 123.17) | **206.51** vs. 96.50 (ISA-L 99.72) |
| `1,000+250` (`1,408 B`, Warm `MT` packet) | Leo2-GFNI **32.31** | 12.71 | **13.87** vs. 7.22 (`1.92×`) | **17.68** vs. 6.04 (`2.93×`) |

---

## Verified ARM64 Performance (Linux Neoverse-V2 & Apple Silicon)

On `AArch64`, Cheetah compiles baseline units strictly for **`ARMv8.0-A` NEON** (worst-case worker call stack mechanically gated at **`<= 12.0 KiB` [`12,288 B`]** by `scripts/verify_worker_stack.py` across GCC and Clang on Linux `ARM64` and `x86-64`) and upgrades automatically at runtime to **`SHA3`** and scalable **`SVE2`**. All numbers report verified goodput (`K * S / t_p50`).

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

Plan creation probes CPU features lazily and lock-free at runtime (`CPUID`/`XGETBV` on x86-64, `getauxval` on Linux ARM, `sysctlbyname` on macOS ARM64) and selects the fastest safe backend automatically across **9 bit-exact CPU ISAs** (`opts.cpu_isa` allows explicit overrides, with `CHEETAH_ISA_AUTO = 0`):

| ISA Backend | `CheetahCpuIsa` | Arithmetic Kernel Architecture | Target Hardware |
| :--- | :--- | :--- | :--- |
| **x86-64 AVX-512 + GFNI** | `CHEETAH_ISA_AVX512_GFNI` (`6`) | 512-bit ZMM `VGF2P8AFFINEQB` / `VGF2P8MULB` + `VPTERNLOGD` | AMD Zen 4 / Zen 5, Intel Ice Lake / Sapphire Rapids / Emerald Rapids+ |
| **x86-64 AVX2 + GFNI** | `CHEETAH_ISA_AVX2_GFNI` (`4`) | 256-bit VEX `VGF2P8AFFINEQB` / `VGF2P8MULB` (`0` EVEX) | Intel Alder Lake / Raptor Lake / Sierra Forest, VEX-preferred hosts |
| **x86-64 Plain AVX-512** | `CHEETAH_ISA_AVX512` (`7`) | 512-bit ZMM `VPSHUFB` split-nibble + `VPTERNLOGD` (`0` GFNI) | Intel Skylake-SP / Cascade Lake / Cooper Lake |
| **x86-64 AVX2** | `CHEETAH_ISA_AVX2` (`3`) | 256-bit YMM `VPSHUFB` split-nibble (`0` GFNI) | Intel Haswell–Coffee Lake, AMD Zen 1–Zen 3 |
| **x86-64 SSSE3** | `CHEETAH_ISA_SSSE3` (`2`) | 128-bit XMM `PSHUFB` split-nibble | Legacy x86-64 (`Core 2` / `Nehalem` / virtualized x86-64-v2) |
| **ARMv9 SVE2 + SHA3** | `CHEETAH_ISA_SVE2` (`9`) | `128..2048`-bit VLA `SVTBL2` + `SVBCAX`/`EOR3` + predicated `SVWHILELT` tails | AWS Graviton 4, NVIDIA Grace (`Neoverse-V2`), Cortex-X4 / Neoverse-V3+ |
| **ARMv8.2-A NEON + SHA3** | `CHEETAH_ISA_NEON_SHA3` (`8`) | 128-bit NEON `TBL` / `PMULL.8H` + 3-way `EOR3` (`FEAT_SHA3`) | Apple M1–M4+, AWS Graviton 3 (`Neoverse-V1`), AmpereOne |
| **ARMv8.0-A / ARM32 NEON** | `CHEETAH_ISA_NEON` (`5`) | 128-bit baseline NEON `TBL` + deferred-reduction `PMULL.8H` (`0` `+crypto`/`+sha3`) | AWS Graviton 2 (`Neoverse-N1`), Cortex-A53/A72/A76, all AArch64 |
| **Portable Scalar C++20** | `CHEETAH_ISA_SCALAR` (`1`) | Pure C++20 log/antilog & `consteval` table lookup | RISC-V, PowerPC, s390x, LoongArch, WebAssembly, any C++20 CPU |

- **Plain 512-Bit `AVX-512` (No GFNI):** Beats non-GFNI `AVX2` by **`1.17×–2.10×`** on `1T` encode and **`1.16×–1.56×`** on `1e` Shard-EC across [cheetah_isa_sweep.csv](../results/cheetah_isa_sweep.csv) (e.g., **`63.02`** vs. `29.98 GB/s` on `10+4 1,408 B`, **`60.01`** vs. `33.45 GB/s` on `16+4 64 KiB`), and reaches **`134.29`** vs. `96.84 GB/s` (`1.39×`) on `3,072+1,024 4 KiB 64T`.
- **Non-GFNI `AVX2` Portability:** Sustains **`212.87 / 151.16 / 150.78 GB/s`** (enc / burst / 4-loss, `64T`) on `16+4` (`64 KiB`), **`11.47 / 9.89 / 36.28 GB/s`** (`64T`) at `16.7M` (`2^24`), and **`158.11 GB/s`** fused Shard-EC verify (`129.85` enc, `71.80` `1e` correct) on `12,288+4,096` (`4 KiB`, `64T`). Full tables live in [benchmark_tables.md](benchmark_tables.md).

---

## Credits & References

Cheetah builds on foundational research in binary-field additive FFTs, Artin–Schreier towers, and algebraic coding theory:

- **LCH-FFT, Fast Erasure Decoding & FWHT Vanishing Polynomials:** Lin, Chung & Han (`FOCS 2014`, [arXiv:1404.3458](https://arxiv.org/abs/1404.3458)); Lin, Al-Naffouri, Han & Chung (`IEEE TIT 2016`, [DOI: 10.1109/TIT.2016.2608892](https://doi.org/10.1109/TIT.2016.2608892)); Chen, Lin, Tang, Han, Cai, Yu, Li, Bai & Bai (`IEEE TIT 2026`, [DOI: 10.1109/TIT.2026.3685291](https://doi.org/10.1109/TIT.2026.3685291)); Tang, Han & Chen (`arXiv:2611.39008`, [arXiv:2611.39008](https://arxiv.org/abs/2611.39008)); Chen, Chien, Chiu, Huang, Lin, Peng & Yang ([ePrint 2026/1588](https://eprint.iacr.org/2026/1588)).
- **Towers & Algebraic Solvers:** Artin & Schreier (`1927`), Cantor (`1989`), Gao & Mateer (`2010`), Schechter (`1959`), Reed & Solomon (`1960`), Forney (`1965`), Berlekamp & Massey (`1968–1969`), Cantor & Zassenhaus (`1981`), Welch & Berlekamp (`1986`), Montgomery (`1987`), and von zur Gathen & Gerhard (`2013`). Complete citations and DOIs live in [docs/math/08-references.md](math/08-references.md).
- **Kernel Insights & Reference Baselines:** Jeff Reid (direct `GF(2^8)` SIMD, cache tiling, parity updates, and Cantor `GF(2^16)` batch updates); Christopher A. Taylor ([Leopard-RS](https://github.com/catid/leopard)); Intel Corporation ([Intel ISA-L](https://github.com/intel/isa-l)).

## License

BSD-3-Clause — see [License.md](../License.md).
