# <img src="docs/logo.svg" alt="" width="56" height="56" align="absmiddle"> Cheetah

*Part of the [PurrFEC](https://purrfec.com) collection of public-domain coding theory releases.*

**Cheetah is a Reed–Solomon library for recovering missing or damaged data.** Split an object into `K` equal pieces called *shards*, then add `R` parity shards. Any `K` intact shards recover the object. The originals stay readable as they are.

Suppose you send four one-byte shards and two parity shards. The second byte disappears. Here are the bytes that arrived, in hexadecimal.

| Data 0 | Data 1 | Data 2 | Data 3 | Parity 0 | Parity 1 |
| --- | --- | --- | --- | --- | --- |
| `11` | **?** | `33` | `44` | `44` | `83` |

In this `4+2` code the first parity byte is the XOR of the four data bytes. XOR the three you have with that parity byte to get `44 ⊕ 11 ⊕ 33 ⊕ 44 = 22`. The second parity uses different weights, so you can [recover two losses by hand](codec_details.md#1-recover-two-bytes-by-hand).

[Quick start](#quick-start) · [Usage](docs/USAGE.md) · [How the codec works](codec_details.md) · [SIMD and hardware](simd_details.md) · [Benchmarks](docs/BENCHMARKS.md) · [Math](math.md)

![A five-data, three-parity stripe recovers a missing shard and repairs a damaged one](docs/charts/cheetah_rs_demo.gif)

## What if a shard arrives with the wrong bytes?

When a shard goes missing, you know its position. This is called an *erasure*. A silent error costs two parity shards because the decoder must find its position as well as recover its contents.

With six parity shards you can recover six erasures, three unknown errors, or two of each.

| What you know | What to call |
| --- | --- |
| Which shards are missing | `recover` rebuilds the missing data and optionally the parity. |
| All shards arrived, but you suspect damage | `verify` checks parity. `locate` reports corrupt indices without writing the shards. |
| Some shards are missing and others may be wrong | `correct` repairs both when `2 × errors + erasures ≤ R`. |
| You changed a few data shards | `update_parity` applies the changes without reading the other data shards. |

Beyond the correction bound, a damaged stripe can look like a different valid one. Keep an independent integrity check when you need to verify the original content.

For storage, [sub-block scrubbing](docs/USAGE.md#how-do-i-scrub-part-of-a-shard) checks matching offsets across drives. Optional 16-byte witness tags per 4 KiB block help turn silent damage into known erasures. A damaged tag alone can be repaired without rewriting the data.

## Quick start

From the repository root, build with CMake 3.20 or newer, a C11 compiler and a C++20 compiler.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
./build/cheetah_cpp_example
```

Here is the opening example with **both middle bytes missing**. Save it as `recover.cpp`.

```cpp
#include <cheetah.hpp>
#include <array>
#include <cstdint>
#include <cstdio>
#include <span>

int main() {
    cheetah::Plan plan(4, 2);
    auto scratch = plan.make_scratch(1, CHEETAH_OP_ENCODE | CHEETAH_OP_RECOVER);
    std::array<std::array<uint8_t, 1>, 6> shards{{
        {0x11}, {0x22}, {0x33}, {0x44}, {0}, {0}
    }};
    auto stripe = std::span{shards};
    if (plan.encode(1, stripe.first(4), stripe.last(2), scratch) != CHEETAH_SUCCESS)
        return 1;

    shards[1][0] = shards[2][0] = 0;
    std::array<uint8_t, 6> erased{0, 1, 1, 0, 0, 0};
    if (plan.recover(1, shards, erased, scratch) != CHEETAH_SUCCESS)
        return 1;

    for (auto shard : shards)
        std::printf("%02x ", static_cast<unsigned>(shard[0]));
    std::puts("");
}
```

On Linux with the default static build, compile and run it from the repository root.

```bash
c++ -std=c++20 -Iinclude recover.cpp build/libcheetah.a -pthread -o recover
./recover
```

The program prints `11 22 33 44 44 83`. Reuse the plan across stripes, with separate scratch and output buffers for concurrent calls. The native coding operations allocate no heap memory after setup.

## How does one codec handle packets and large datasets?

For a handful of parity shards, Cheetah can multiply the data by a small matrix directly. For wider codes, an additive fast Fourier transform shares work across many parity equations. Two larger fields extend the same idea to **16,777,216 total shards**.

| With parity and automatic selection | Shard length | Example |
| --- | --- | --- |
| Up to 256 total shards | Any positive [supported length](docs/USAGE.md#how-much-memory-do-i-need) | `32+32` packets of 923 B |
| 257–65,536 | Multiple of 2 B | `1,000+64` storage stripe |
| 65,537–16,777,216 | Multiple of 4 B | `16,777,152+64` with 64 B shards |

Save the resolved engine, counts, shard length and order with the data. The engine determines the parity bytes. Changing CPU or thread count preserves them.

[The codec guide](codec_details.md) explains `DIRECT`, `GF256_LCH`, `PHILCH16` and `PHILCH32`. [The hardware guide](simd_details.md) follows the same calculation through the x86, Arm, WebAssembly and scalar backends.

## How fast is it?

These measurements on an AMD Ryzen Threadripper 9980X count original data protected per second. A one-shard repair or update gets credit for the full payload. Cache reuse matters.

| Stripe | Shard size | Threads | Operation | GB/s |
| --- | ---: | ---: | --- | ---: |
| `10+6` | 256 KiB | 8 | Warm `DIRECT` encode / repair one | **540.5 / 1,103.2** |
| `10+6` | 256 KiB | 8 | Cold `DIRECT` encode / repair one | 24.55 / 42.15 |
| `192+64` | 64 KiB | 64 | Encode / burst recovery / repair four | 572.65 / 544.49 / 686.18 |
| `256+64` | 64 KiB | 64 | Warm / cold encode | 426.5 / 130.43 |
| `1,536+512` | 64 KiB | 64 | Repair four | 1,283.5 |
| `4,032+64` | 4 KiB | 8 | Locate / correct 32 unknown errors | 127.68 / 100.69 |
| `16,777,152+64` | 64 B | 63 | Encode | 156.7 |

A single XOR delta on `1,000+64` with 4 KiB shards measured **60.4×** the rate of a full encode on one thread. Up to four updates with `R ≤ 64` need **0 B of caller scratch**. [See the measurements](docs/benchmark_tables.md#how-much-does-an-overwrite-cost).

### Cheetah vs. Leopard across stripe sizes

The table compares **encode / recovery** rates in GB/s with 64 KiB shards. Recovery rebuilds `R` data shards erased at shuffled positions.

| K+R | Workload | Threads | Cheetah | Leopard 2 GFNI | Speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| `10+4` | Cold storage | 14 vs. 16 | 90.13 / 76.99 | 55.98 / 33.52 | 1.61× / 2.30× |
| `64+16` | Cold storage | 64 | 142.26 / 132.41 | 44.18 / 63.45 | 3.22× / 2.09× |
| `192+64` | Warm scaling | 1 | 24.97 / 25.14 | 19.36 / 8.04 | 1.29× / 3.13× |
| `1,536+512` | Warm scaling | 64 | 163.55 / 159.76 | 32.11 / 72.23 | 5.09× / 2.21× |
| `12,288+4,096` | Long-term storage | 64 | 69.65 / 72.99 | 16.52 / 11.72 | 4.22× / 6.23× |
| `24,672+8,224` | Long-term storage | 64 | 48.07 / 43.36 | 6.28 / 3.17 | 7.65× / 13.69× |
| `49,152+16,384` | Long-term storage | 64 | 45.04 / 46.44 | 6.72 / 4.70 | **6.70× / 9.87×** |

Speedups use the [unrounded rates](results/vs_actual_leopard.csv). On `10+4`, Cheetah used 14 threads and Leopard used 16.

The charts show [scaling runs](docs/BENCHMARKS.md#how-does-cheetah-compare-with-leopard) with three data shards per parity shard. Follow the orange circles for Cheetah and the green crosses for Leopard 2 GFNI.

| 16–256 total shards · 4 KiB and 64 KiB · 1 thread |
| :---: |
| ![Cheetah vs. Leopard encode and recovery on one thread with up to 256 total shards](docs/charts/small_1t_vs_leopard.png) |

| 512–65,536 total shards · 64 KiB · 1 thread | 512–65,536 total shards · 64 KiB · 64 threads |
| :---: | :---: |
| ![Cheetah vs. Leopard encode and recovery on one thread, from 512 to 65,536 total shards](docs/charts/headline_large_1t_b_64k.png) | ![Cheetah vs. Leopard encode and recovery on 64 threads, from 512 to 65,536 total shards](docs/charts/headline_large_mt_a_enc_dec.png) |

### Storage workloads and Intel ISA-L

The first two charts cover rotating buffers and large datasets. The `10+6` comparison forces `DIRECT`. The default `10+6` plan uses `GF256_LCH`.

| Cold object storage | Long-term storage and checkpoints |
| :---: | :---: |
| ![Cold storage throughput](docs/charts/headline_large_workloads_a_storage.png) | ![Archival throughput for 1–4 GiB stripes](docs/charts/headline_large_workloads_b_archival.png) |

![10+6 encode and recovery against Intel ISA-L](docs/charts/cheetah_10plus6_vs_isal.png)


[All 13 charts and methodology](docs/BENCHMARKS.md) · [Detailed tables](docs/benchmark_tables.md) · [Where another codec leads](docs/BENCHMARKS.md#when-is-another-codec-faster)

## Where can I start?

- **Integrate Cheetah** using [C11](include/cheetah.h), [C++20](include/cheetah.hpp), the [CLI and build guide](docs/USAGE.md) or the [examples](examples/).
- **Use a GPU or soft information** with the [CUDA and Koetter–Vardy companions](docs/CUDA_AND_COMPANIONS.md). Both build options default to off.
- **Use a binding** for [Python](bindings/python/README.md) (`pip install purrfec-cheetah`, `import cheetah_rs`), [Rust](bindings/rust/README.md), [Go](bindings/go/README.md) or [WebAssembly](bindings/wasm/cheetah.mjs). See [SwiftPM, iOS and Android](docs/USAGE.md#which-platforms-and-bindings-can-i-use).
- **Check the reasoning** in the [five-minute overview](math.md) and [detailed derivations](math_details.md). The Lean 4 projects cover 44 theorem statements, [38 about coding and recovery](proofs/tower_lch_shard_ec/README.md) and [six about sub-block witnesses](proofs/subblock_witness_bounds/README.md).

## Credits and license

Christopher A. Taylor created Cheetah. Jeff Reid contributed insights on direct byte kernels and Cantor-basis updates. AI tools assisted with algorithm exploration, proof search and benchmarking. See the [references](docs/math/08-references.md), [technical paper](docs/papers/01_block_tower_storage_fec.pdf) ([source](docs/papers/01_block_tower_storage_fec.tex), [TDCommons](https://www.tdcommons.org/dpubs_series/14269), [Zenodo](https://doi.org/10.5281/zenodo.25497474)), and [December 2026 addendum](https://doi.org/10.5281/zenodo.25765389) ([TDCommons #14576](https://www.tdcommons.org/dpubs_series/14576)).

**S.-J. Lin** and his coauthors laid the foundation for Cheetah's fast Reed–Solomon decoding. Their work on the novel polynomial basis and additive FFTs underpins `GF256_LCH`, `PHILCH16` and `PHILCH32`.

- **Lin, Chung and Han (2014)** · [Novel Polynomial Basis and Its Application to Reed–Solomon Erasure Codes](https://doi.org/10.1109/FOCS.2014.41) · [arXiv:1404.3458](https://arxiv.org/abs/1404.3458)
- **Lin, Al-Naffouri and Han (2016)** · [FFT Algorithm for Binary Extension Finite Fields and Its Application to Reed–Solomon Codes](https://doi.org/10.1109/TIT.2016.2600417) · [arXiv:1503.05761](https://arxiv.org/abs/1503.05761)
- **Lin, Al-Naffouri, Han and Chung (2016)** · [Novel Polynomial Basis With Fast Fourier Transform and Its Application to Reed–Solomon Erasure Codes](https://doi.org/10.1109/TIT.2016.2608892)
- **Chen et al. (2026)** · [Two Fast Erasure Decoding Algorithms for Reed–Solomon Codes Based on LCH-FFT](https://doi.org/10.1109/TIT.2026.3685291)

The codec uses the [BSD-3-Clause license](License.md). The Lean proof projects use the [Apache-2.0 license](proofs/tower_lch_shard_ec/LICENSE).

[Patent grant](PATENTS.md) · [Security policy](SECURITY.md)
