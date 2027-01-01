# How fast is Cheetah?

A `10+6` stripe with 256 KiB shards holds **2.5 MiB of original data**. On eight threads, encoding it took 4.850 µs when the benchmark reused the same buffers. Repairing one missing data shard took 2.376 µs.

The benchmark divides 2,621,440 bytes by the elapsed time before rounding the result. It recorded **540.5 GB/s** for encode and **1,103.2 GB/s** for repair. Both rates count all ten data shards even though the repair writes just one.

Rotating through a large set of buffers brought the rates down to **24.55 and 42.15 GB/s**.

[All tables](benchmark_tables.md) · [10+6 and ISA-L](#how-does-106-compare-with-isa-l) · [Updates](#what-if-only-one-shard-changes) · [Large stripes](#how-far-does-the-code-scale) · [Corruption](#what-does-a-parity-check-tell-me) · [Leopard](#how-does-cheetah-compare-with-leopard) · [Raw data](../results/)

## Which measurement fits my application?

| If you need to… | Start with | Check before comparing |
| --- | --- | --- |
| Protect a batch of packets | [Packet tests](benchmark_tables.md#packets-and-video) | Exact shard length and single-call latency |
| Update a block after a write | [Delta and replacement](benchmark_tables.md#how-much-does-an-overwrite-cost) | Whether the caller already has the XOR delta |
| Rebuild a drive | [Known erasures](benchmark_tables.md#known-data-erasures) | Loss count, parity availability and buffer reuse |
| Scan for corruption | [Verification and correction](benchmark_tables.md#what-does-it-cost-to-find-a-bad-shard) | Clean scan, location or repair |
| Protect large objects | [Cold storage](benchmark_tables.md#object-storage) and [archives](benchmark_tables.md#archives-and-checkpoints) | Stripe size, thread count and loss pattern |
| Choose a processor backend | [Forced instruction sets](benchmark_tables.md#what-changes-with-the-instruction-set) | Same workload on the same machine |

**Goodput** counts original payload, `K × S`, per unit of time. `K` is the data count, `R` the parity count, `N = K + R` and `S` the byte length of each shard. GB/s uses decimal billions of bytes. KiB, MiB and GiB use powers of two.

**Warm** means one stripe is reused. **Cold** means the harness rotates among disjoint stripes. A warm 4 GiB stripe still goes to memory on this machine. Neither timing includes disk or network I/O.

<details>
<summary>How were the measurements collected?</summary>

The host was an AMD Ryzen Threadripper 9980X with 64 physical Zen 5 cores, 128 hardware threads and eight chiplets with 32 MiB of L3 each. The build used GCC 13.3 with `-O3`. Placement varied by run. For example, the [focused measurements](benchmark_tables.md#folding-blocks-during-encoding) used CPU 8 for one thread and CPUs 8–15 on one chiplet for eight threads.

The comparison harness used 64-byte-aligned buffers, warmup and median times from `CLOCK_MONOTONIC_RAW`. It took 3–9 samples, with at least 15 for short unbatched calls. All 1,206 rows in the [Leopard dataset](../results/vs_actual_leopard.csv) have `verified_all_5_patterns = 1`. The 282 Cheetah rows and the reference rows are separate runs.

The [size sweep](../results/full_range_16m.csv) used seven samples, five for calls of at least 150 ms and three from 800 ms. The [AVX2 sweep](../results/stage3_avx2_nogfni.csv) used five or three. Both include burst, seeded random and four-loss checks.

The [10+6 harness](../tests/bench_10plus6_isal.cpp) uses `std::chrono::steady_clock`. Its default cold ring spans at least 512 MiB of complete stripes. Some operations touch only a subset of the buffers. The [individual timings](benchmark_tables.md#individual-operation-timings) use the median for goodput and also show the 95th percentile.

Thread counts in the CSVs describe the measured configurations. A plan can use fewer workers for a small job. The [hardware guide](../simd_details.md) explains dispatch and how to select a backend. These numbers describe the 9980X. The checked-in runs do not establish rates for Arm or WebAssembly.

</details>

## How does 10+6 compare with ISA-L?

This [comparison](../results/cheetah_10plus6_shootout_9980x.csv) forces `DIRECT` on AVX-512+GFNI. Each ISA-L result takes the faster of the unchunked implementation and its best 4, 8, 16 or 32 KiB chunk size. Six-loss recovery includes setting up the decode matrix.

| Cache and threads | S | Encode | ISA-L encode | Six losses | ISA-L six losses | One loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Warm 1T | 64 KiB | 69.94 | 43.91 | 60.85 | 32.88 | 193.89 |
| Warm 8T | 32 KiB | 223.16 | 280.55 | 264.93 | 91.65 | 449.72 |
| Warm 8T | 256 KiB | **540.53** | 379.49 | **419.30** | 282.98 | **1,103.18** |
| Warm 8T | 1 MiB | 299.06 | 301.21 | 284.51 | 301.21 | 882.79 |
| Cold 8T | 256 KiB | 24.55 | 24.29 | 24.68 | 23.47 | 42.15 |
| Cold 8T | 4 MiB | 37.76 | 23.94 | 37.55 | 23.47 | 47.61 |

With 256 KiB shards on eight threads, the warm encode ratio is `1.42×` and the cold ratio is `1.01×`. ISA-L leads warm encode at 32 KiB and both warm encode and six-loss recovery at 1 MiB on eight threads. [Compare all 20 cases](benchmark_tables.md#how-fast-is-a-106-stripe).

**Engine choice matters.** The default `10+6` plan uses `GF256_LCH`. In the same warm 256 KiB, eight-thread test, its encode rate was 425.96 GB/s. Switching a stored stripe between engines requires regenerating its parity.

![Warm and cold encode and six-erasure recovery for 10+6 against Intel ISA-L](charts/cheetah_10plus6_vs_isal.png)

## What if only one shard changes?

The encoder can update parity using `old XOR new` and the changed shard's weights. For `1,000+64` it can skip reading 999 unchanged data shards. That explains how **effective goodput** for an overwrite can exceed memory bandwidth.

| K+R | S | Threads | Engine | One delta | One replacement | Four changes | Delta vs encode |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| `16+4` | 923 B | 1 | `DIRECT` | 273.6 | 263.3 | 179.8 | 3.2× |
| `10+6` | 1 MiB | 8 | `GF256_LCH` | 1,782.6 | 1,555.1 | 463.3 | 3.8× |
| `300+40` | 1,228 B | 1 | `PHILCH16` | 298.2 | 291.6 | 75.5 | 11.3× |
| `1,000+64` | 4 KiB | 1 | `PHILCH16` | 1,601.8 | 1,511.3 | 409.8 | 60.4× |

All 44 [update rows](../results/cheetah_v11_odd_s_update.csv) used 0 B of caller workspace. The guarantee covers up to four updates and at most 64 parity shards. For a larger batch [query scratch space](USAGE.md#how-much-memory-do-i-need) and compare with a full encode.

### Is padding worth it?

For the Solana Agave lengths below, `32+32` accepts each payload directly. The one-thread AVX-512+GFNI runs also measure the cost of encoding a longer, rounded payload. Rounding changes the number of bytes in the numerator, so compare elapsed time as well as GB/s.

| S | Encode | Burst recovery | Clean verify | Correct one | Rounded S | Rounded encode |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 923 B | 24.27 | 21.77 | 17.01 | 8.23 | 960 B | 30.00 |
| 987 B | 24.48 | 21.94 | 19.78 | 8.55 | 1,024 B | 30.25 |
| 1,228 B | 25.08 | 23.12 | 22.07 | 9.67 | 1,280 B | 29.87 |

The [length tables](benchmark_tables.md#what-if-a-packet-ends-between-cache-lines) also cover `DIRECT` and `PHILCH16`. The tower engines require whole field elements. A length of 1,228 B is even and divisible by four.

The chart derives the full encode rate from each XOR delta measurement and its paired speedup. For the 923 B case that gives 24.36 GB/s. The separate length test measured 24.27 GB/s.

![Parity updates and the cost of unpadded and rounded shard lengths](charts/cheetah_parity_updates.png)

## How far does the code scale?

The [codec guide](../codec_details.md) walks through the four engines. The diagram shows automatic selection with parity. In the measurements, `256+64` reached **426.5 GB/s** on warm 64 KiB shards with 64 threads in the [object storage suite](../results/vs_actual_leopard.csv). The cold result was **130.43 GB/s**.

![Engine selection, field widths and parity operations](charts/cheetah_architecture.png)

The [power-of-two sweep](../results/full_range_16m.csv) keeps three data shards per parity shard. At `1,536+512`, four losses touch only a small fraction of the stripe. They take a different recovery path from a large burst.

| K+R | S | Threads | Encode | Burst | Random | Four losses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `192+64` | 64 KiB | 64 | 572.65 | 544.49 | 344.74 | **686.18** |
| `1,536+512` | 64 KiB | 64 | 365.18 | 380.37 | 249.93 | **1,283.51** |
| `49,152+16,384` | 4 KiB | 64 | 74.24 | 85.91 | 49.78 | 367.11 |
| `98,304+32,768` | 4 KiB | 64 | 78.19 | 88.47 | 39.64 | 130.91 |
| `12,582,912+4,194,304` | 256 B | 1 | 3.17 | 3.22 | 0.79 | 5.35 |
| `12,582,912+4,194,304` | 256 B | 64 | **18.74** | **16.79** | **4.07** | **63.29** |

The last stripe holds 3 GiB of data plus 1 GiB of parity. The same total count with **16,777,152 data shards and 64 parity shards** behaves quite differently. With 64 B shards, encode reached **156.7 GB/s** in the [63-thread timing](../results/cheetah_wave3_highlights.csv) and **144.74 GB/s** in the [64-thread sweep](benchmark_tables.md#wide-stripes-with-different-parity-budgets).

![One-thread and 64-thread scaling to 16,777,216 shards](charts/cheetah_full_range_16m.png)

<details>
<summary>How much does the erasure pattern matter?</summary>

For `65,537+1,000` with 4 KiB shards, [one-thread recovery](benchmark_tables.md#known-data-erasures) ran at 39.36 GB/s for one known loss, 27.40 for four, 16.07 for sixteen and 17.32 for thirty-two. The decoder can switch between a weighted sum and a transform. More losses do not always mean more time.

The [algorithm tables](benchmark_tables.md#which-repair-algorithms-were-measured) separate one-shot recovery from reusing an internal `PreparedRepairPlan`. They also cover cropped inverse transforms, deferred shear, Toom multiplication and the transposed product tree. The public C entry point is `cheetah_plan_recover`.

</details>

## What does a parity check tell me?

A check reports whether all parity agrees. If a check fails and the bad indices are unknown, use `locate` for a read-only diagnosis or `correct` for repair. The guarantee is `2e + s ≤ R` for `e` unknown corruptions and `s` known erasures.

| K+R | S | Encode | Verify clean | Correct clean | Locate one | Correct one |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `10+4` | 1 MiB | 294.81 | 1,375.00 | 1,099.19 | 54.58 | 37.97 |
| `192+64` | 64 KiB | 572.65 | 568.26 | 523.07 | 63.89 | 50.90 |
| `12,288+4,096` | 4 KiB | 258.58 | 274.67 | 87.71 | 82.01 | 78.32 |
| `16,777,152+64` | 64 B | 138.93 | 2.34 | 3.57 | 3.66 | 3.36 |
| `16,777,152+64` | 4 KiB | 123.48 | 80.09 | 75.16 | 74.96 | 73.05 |

All rows above use 64 threads and AVX-512+GFNI. The last row also measured **72.87 GB/s** correcting 16 unknown errors. With 64 B shards, the clean check took **59.44×** the encode time. Measure the operation your application actually calls.

On a `4,032+64` `PHILCH16` stripe with 4 KiB shards, locating and repairing 32 unknown errors (`2e = R`) ran at **23.15 and 21.52 GB/s** on [one thread](../results/shard_ec_benchmarks.csv). Location took 1.10× the encode time and correction took 1.18×. On [eight threads](benchmark_tables.md#unknown-corruptions) the rates were **127.68 and 100.69 GB/s**, respectively. With 64 B shards on one thread, locating 32 unknown errors took **17.6 µs** on `960+64` and **37.0 µs** on `4,032+64`.

These results cover whole-shard correction. The [sub-block scrubber](USAGE.md#how-do-i-scrub-part-of-a-shard) has its own workspace and optional witness tags.

![Clean verification and correction compared with encoding and repair](charts/cheetah_shard_ec.png)

## How does Cheetah compare with Leopard?

The [comparison suite](../results/vs_actual_leopard.csv) holds the workload fixed across codecs. Decode here means `R` **data** shards erased at shuffled indices. Seeded random losses can also hit parity. At `49,152+16,384` with 64 KiB shards and 64 threads, these two recoveries measured **44.39** and **28.33 GB/s** in the scaling run.

| 64 KiB shards with 64 threads | Random losses |
| :---: | :---: |
| ![Large stripes, encoding and maximum data loss](charts/headline_large_mt_a_enc_dec.png) | ![Random erasures on large stripes](charts/headline_large_mt_b_random_dec.png) |

| One thread with 4 KiB shards | One thread with 64 KiB shards |
| :---: | :---: |
| ![Single-thread scaling with 4 KiB shards](charts/headline_large_1t_a_4k.png) | ![Single-thread scaling with 64 KiB shards](charts/headline_large_1t_b_64k.png) |

### What happens in storage workloads?

The [11 cold storage cases](benchmark_tables.md#object-storage) measured **90.13–142.26 GB/s** encode and **76.99–132.41 GB/s** recovery. Each pair below is encode / recovery. The ratios use the 256-bit GFNI build of Leopard 2.

| Workload | K+R | S | Cheetah | Leopard 2 GFNI | Ratio |
| --- | --- | ---: | ---: | ---: | ---: |
| Cold, 14 threads for Cheetah | `10+4` | 64 KiB | 90.13 / 76.99 | 55.98 / 33.52 | 1.61× / 2.30× |
| Cold, 64 threads for Cheetah | `64+16` | 64 KiB | 142.26 / 132.41 | 44.18 / 63.45 | 3.22× / 2.09× |
| Archive, 1 GiB | `12,288+4,096` | 64 KiB | 69.65 / 72.99 | 16.52 / 11.72 | 4.22× / 6.23× |
| Archive, about 2 GiB | `24,672+8,224` | 64 KiB | 48.07 / 43.36 | 6.28 / 3.17 | 7.65× / 13.69× |
| Archive, 4 GiB | `49,152+16,384` | 64 KiB | 45.04 / 46.44 | 6.72 / 4.70 | 6.70× / 9.87× |

The [archive rows](benchmark_tables.md#archives-and-checkpoints) use 64 threads for Cheetah. The same stripe shapes also occur in the size and scaling sweeps. Keep the suite name when quoting a result.

| Cold storage | Archives and checkpoints |
| :---: | :---: |
| ![Object storage with rotating buffers](charts/headline_large_workloads_a_storage.png) | ![Archival stripes of 1 to 4 GiB](charts/headline_large_workloads_b_archival.png) |

### When is another codec faster?

Here are the five workloads in `vs_actual_leopard.csv` where a Leopard or ISA-L configuration recorded a higher encode rate than `cheetah_auto`. Each row compares the fastest such reference in the same suite, cache and thread mode. Multithreaded configurations can select different worker counts.

| K+R | S | Mode | Cheetah | Fastest reference | Reference |
| --- | ---: | --- | ---: | --- | ---: |
| `32+8` | 1,408 B | Warm MT packets | 58.38 | Leopard 1 AVX2 | 63.64 |
| `16+4` | 1 MiB | Cold 1T storage | 23.78 | Leopard 2 GFNI | 24.69 |
| `16+4` | 1 MiB | Cold MT storage | 101.76 | Leopard 2 AVX-512VL | 104.25 |
| `16+4` | 64 KiB | Warm MT storage | 225.89 | Leopard 2 GFNI | 313.48 |
| `12+4` | 64 KiB | Warm MT scaling | 191.82 | Leopard 2 GFNI | 263.06 |

![Single-thread encoding and decoding for up to 256 shards](charts/small_1t_vs_leopard.png)

![Packet and small storage workloads by library](charts/small_workloads_vs_leopard.png)

### Does a wider vector always help?

In the [six-backend sweep](../results/cheetah_isa_sweep.csv), plain AVX-512 encoded at 1.15×–2.07× the rate of plain AVX2. Correcting one error ranged from 0.92× to 1.71×. For `3,072+1,024` at 4 KiB, correction was faster on AVX2 at 6.77 GB/s versus 6.24 GB/s.

See the [per-backend table](benchmark_tables.md#what-changes-with-the-instruction-set) and [implementation notes](../simd_details.md) for the difference between vector width and GFNI.

## How can I check the results?

Run these commands from the repository root. The first checks the stored measurements and source. With the checked-in CSVs, the second generates **13 charts** and a draft table file under `build/report/`. It requires Python with Matplotlib and NumPy.

```bash
python3 -B scripts/verify_perf_gates.py --self-test --check-source . --results-dir results --require-v11-rows
python3 -B scripts/plot_benchmarks.py --csv results/vs_actual_leopard.csv --out-charts build/report/charts --out-tables build/report/tables.md
```

Keep `--out-tables` pointed at the build directory. Compare the generated values with the CSVs before editing this guide and [the curated tables](benchmark_tables.md). The plotter's default table destination is `docs/benchmark_tables.md`.

For local measurements, use the [command-line benchmark](USAGE.md#how-can-i-try-the-command-line-tool). Record the resolved engine, ISA, thread count, shard size and loss pattern alongside the result.

[All tables](benchmark_tables.md) · [Cheetah](../README.md) · [Math and references](../math_details.md)
