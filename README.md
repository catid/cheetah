# <img src="docs/logo.svg" alt="Cheetah logo" width="64" height="64" align="absmiddle">&nbsp; Cheetah — Fast Reed–Solomon Error Correction

Traditional `GF(256)` Reed–Solomon libraries cap stripes at `255` shards, slow down quadratically (`O(K·R)`) as block counts grow, force `64`-byte padding onto odd packet payloads, and rely on external checksums to catch silent bit-rot.

**Cheetah** reconstructs any `(K + R)`-shard stripe bit-for-bit from *any* `K` surviving shards across **`2` to `16,777,216` (`2²⁴`) shards**. It handles unpadded shard sizes (`1`-, `2`-, or `4`-byte granularity), updates parity in place from deltas, and detects plus self-heals silent data corruption with zero extra parity bytes — written in zero-allocation C99/C++20 (`SIMD`-accelerated across `10` x86-64, ARM64, and WebAssembly SIMD128 backends — including iOS/SwiftPM, Android NDK, and Raspberry Pi) with Rust, Go, Python (`pip install purrfec-cheetah`, `import cheetah_rs`), WebAssembly (`bindings/wasm/`), and CLI support.

![Cheetah Reed-Solomon animation: 5+3 stripe suffers an erased shard D2 and silent bit-rot on D5, then single-pass verify and parity P1-P3 rebuild and heal both](docs/charts/cheetah_rs_demo.gif)

## How the Core Trick Works

- **Dual-regime Cauchy + Tower FFT (`O(N log N)`):** Small storage stripes (`K + R ≤ 256`, plus direct stripes up to `65,536` shards) run through single-pass cache-striped `SIMD` Cauchy and pruned byte-field transforms. Large stripes up to **`16,777,216` (`2²⁴`) shards** switch automatically to an additive **Lin–Chung–Han (`LCH`) Tower FFT** over `GF(2⁸) → GF(2¹⁶) → GF(2³²)` (`0x11D`), cutting scaling from `O(K·R)` to `O(N log N)` while collapsing upper butterfly stages into fast byte and 16-bit `SIMD` arithmetic.
- **Zero-workspace delta updates & unpadded shards:** Modifying `1`–`4` shards (`R ≤ 64`) updates parity directly from `old XOR new` deltas with **`0 B` scratch workspace** (auto-sorting and coalescing duplicate shard indices, with `PhiLCH16` batch transforms accelerating larger update waves). Shards need no `64`-byte wire padding — only `1 B` granularity up to `256` shards (`2 B` up to `65,536`; `4 B` up to `16.7M`), so odd packet sizes like `923 B` or `1,228 B` encode directly.
- **Built-in silent-corruption self-healing (`2e + s ≤ R`, or `e ≤ R` with `4 KiB` sub-block witnesses):** Over the exact same Reed–Solomon parity (`0` extra wire bytes), `verify`, `locate`, and atomic `correct` heal `e` unknown corrupted shards alongside `s` known erasures. For storage scrubbing (`include/cheetah/scrub.h`), `16 B` hardware-AES witness tags per `4 KiB` sector (`0.39%`, matching native NVMe `4096+16 B` metadata) expand silent bit-rot healing beyond `floor(R/2)` all the way to **`e_data + e_tag ≤ R`** with `0 B` data rewrite on tag-only rot and a `0%`-tag cross-LBA fallback.

## Performance at a Glance

Measured on an `AMD Ryzen Threadripper 9980X` (`ARM64` scaling measured on `Neoverse-V2` and Apple Silicon):

| Workload | Geometry & Shard Size | Measured Throughput | Highlights |
| :--- | :--- | :--- | :--- |
| **Storage Encode & Rebuild** | `10+6` (`32 KiB`–`4 MiB`) | **`524.6 GB/s`** `8T` encode · **`1,199.3 GB/s`** `1`-loss repair | **`1.32×–2.97×` faster** than 512-bit Intel ISA-L across `1T` warm encode & `6`-loss decode |
| **In-Place Delta Parity Update** | `10+6` (`1 MiB`) · `1000+64` (`4 KiB`) | **`1,854.7 GB/s`** (`8T`) · **`1,543.3 GB/s`** (`1T`) | **`5.7×`–`57.2×` faster** than full re-encoding (`0 B` workspace for `1`–`4` updates) |
| **Unpadded Shreds & Wide DA** | `32+32` (`923–1,228 B`) · `16M+64` (`64 B`) | **`23.9–24.6 GB/s`** (`1T`) · **`158.1 GB/s`** (`63T` at `16M`) | Zero `64`-byte wire padding; scales cleanly to **`16,777,216`** shards |
| **Cold-DRAM Object Storage (`Ceph` / `S3`)** | `10+4` to `4,096+1,024` (`64T`, `≥ 512 MiB` slab) | **`86.6–148.1 GB/s`** encode · **`84.1–191.7 GB/s`** decode | **`1.55×–3.62×` faster** than Leopard 2 GFNI across all `11` storage stripes |
| **1–4 GiB Archival & AI Checkpoints** | `12,288+4,096` to `49,152+16,384` (`64T`, `64 KiB`) | **`100.0 / 72.5 GB/s`** (`1 GiB`) · **`62.2 / 46.8 GB/s`** (`2 GiB`) · **`57.1 / 42.0 GB/s`** (`4 GiB`) | **`9.9× / 14.8×`** at `2 GiB` & **`8.5× / 8.9×`** at `4 GiB` vs. Leopard 2 GFNI |
| **Silent Bit-Rot Scrub & Heal** | `10+4` (`1 MiB`) · `16.7M+64` (`4 KiB`) | **`1,360.1 GB/s`** scrub · **`73.0 GB/s`** `16`-error heal (`64T`) | `0 B` verify workspace on Direct `GF(2⁸)` / RAID-5; atomic Verify-Then-Commit |
| **ARM64 & Edge / WASM** | `16+4` (`1 MiB`, `Neoverse-V2` `8T`) | **`90.5 GB/s`** encode · **`71.4 GB/s`** `4`-loss decode | `10` `x86-64`/`ARM64`/`WASM SIMD128` tiers (iOS, Android `16 KiB` pages, RPi; `≤ 12 KiB` stacks) |

| Part A — Cold-DRAM Object Storage (`Ceph` / `S3`) | Part B — 1–4 GiB Archival & AI Checkpoints |
| :---: | :---: |
| ![Large Object Storage Cold-DRAM Workloads](docs/charts/headline_large_workloads_a_storage.png) | ![1-4 GiB Archival & AI Checkpoints](docs/charts/headline_large_workloads_b_archival.png) |

![Cheetah vs 512-Bit Intel ISA-L RS(10+6) Shootout](docs/charts/cheetah_10plus6_vs_isal.png)

Measured on an idle AMD Ryzen Threadripper 9980X against 512-bit Intel ISA-L and Leopard 2 GFNI; see **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** for full methodology, warm vs. cold cache definitions, and `13` benchmark charts.

## Where Cheetah Fits

- **Distributed object & block storage (`10+6`, `16+4`):** Rebuild failed drives and scrub petabyte pools at multi-hundred-GB/s throughput without burning foreground CPU budgets.
- **Log-structured & mutable storage engines:** Apply small in-place block overwrites via `0 B`-workspace XOR delta updates instead of re-reading peer shards.
- **Blockchain data availability & validator shreds:** Encode exact odd-byte UDP packet payloads (`923 B`, `987 B`, `1,228 B`) with zero padding, or scale data-availability sampling up to `16.7M` cells.
- **Cold archives & untrusted relays:** Catch and heal silent bit-flips in place over standard MDS parity without adding per-shard checksum headers.

## Quick Start

Build and run the test suite with CMake 3.20+ and a C++20 compiler:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j && ctest --test-dir build --output-on-failure
```

Encode an unpadded `16+6` stripe (`923 B` shards) and heal an erased shard plus a silently corrupted shard in place (`include/cheetah.hpp`; see **[docs/USAGE.md](docs/USAGE.md)** for full C11 manual-workspace and delta-update examples):

```cpp
#include <cheetah.hpp>
#include <array>
#include <cstdio>
#include <cstring>

int main() {
  constexpr uint32_t K = 16, R = 6, N = K + R;
  constexpr size_t S = 923; // Unpadded 923 B shards (1-byte alignment)
  cheetah::Plan plan(K, R);
  cheetah::Scratch scratch = plan.make_scratch(S, CHEETAH_OP_ALL);
  cheetah::AlignedBuffer slab(size_t(N) * S);

  std::array<const void*, K> orig{}; std::array<void*, R> rec{}; std::array<void*, N> shards{};
  for (uint32_t i = 0; i < N; ++i) {
    uint8_t* p = slab.data() + size_t(i) * S;
    if (i < K) { for (size_t b = 0; b < S; ++b) p[b] = static_cast<uint8_t>(i * 37u + b); orig[i] = p; }
    else rec[i - K] = p;
    shards[i] = p;
  }
  if (plan.encode(S, orig.data(), rec.data(), scratch) != CHEETAH_SUCCESS) return 1;

  std::array<uint8_t, N> erased{}; erased[1] = 1u; std::memset(shards[1], 0, S); // s = 1 erasure
  static_cast<uint8_t*>(shards[5])[42] ^= 0xA5u;                                 // e = 1 bit-rot
  uint32_t bad[R]{}; CheetahErrorReport rep = cheetah::make_error_report(bad, R);
  if (plan.correct(S, shards.data(), erased.data(), CHEETAH_CORRECT_ALL, &rep, scratch) != CHEETAH_SUCCESS ||
      rep.num_errors != 1u || bad[0] != 5u) return 1;

  std::printf("Healed %u+%u x %zu B stripe via %s\n", K, R, S, cheetah_isa_name(plan.isa()));
  return 0;
}
```

- **Reuse plans and workspaces:** Build one immutable `CheetahPlan` and share it lock-free across threads, giving each worker thread its own reusable `64`-byte-aligned scratch workspace so hot paths never allocate.
- **Stick to `CHEETAH_ENGINE_AUTO`:** It picks the fastest regime automatically from `(K, R)` and produces bit-identical parity across all `10` CPU and WebAssembly backends and thread counts.

## Documentation, Proofs & Whitepaper

- **[docs/USAGE.md](docs/USAGE.md)** & **[examples/](examples/)** — C99/C11, C++20 (`include/cheetah.hpp`), **[Rust](bindings/rust/README.md)**, **[Go](bindings/go/README.md)**, **[Python](bindings/python/README.md)** (`pip install purrfec-cheetah`, `import cheetah_rs`), **[WebAssembly SIMD128](bindings/wasm/cheetah.mjs)**, SwiftPM/iOS ([`Package.swift`](Package.swift)), Android NDK, CMake/`pkg-config`, and CLI.
- **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** & **[docs/benchmark_tables.md](docs/benchmark_tables.md)** — `13`-chart suite, `RS(10+6)` ISA-L shootout, parity updates, unpadded shard lengths, Leopard comparisons, `16.7M` scaling, and `ARM64`.
- **[code_details.md](code_details.md)** — Visual matrix walkthrough with shaded text diagrams covering Direct Cauchy, `LCH` butterfly folding, delta parity updates, and `4 KiB` witness scrubbing.
- **[math.md](math.md)**, **[math_details.md](math_details.md)** & **[proofs/](proofs/tower_lch_shard_ec/README.md)** — 5-minute math overview, [`docs/math/`](docs/math/01-reed-solomon-and-towers.md) derivations, and `44` machine-checked Lean 4 theorems ([`tower_lch_shard_ec`](proofs/tower_lch_shard_ec/README.md) + [`subblock_witness_bounds`](proofs/subblock_witness_bounds/README.md)).
- **[Whitepaper / Defensive Prior Art](docs/papers/01_block_tower_storage_fec.pdf)** ([TDCommons #14269](https://www.tdcommons.org/dpubs_series/14269), [Zenodo DOI 10.5281/zenodo.25497474](https://doi.org/10.5281/zenodo.25497474), [LaTeX](docs/papers/01_block_tower_storage_fec.tex)) — Block fountain, tower-FFT, and distributed storage erasure-coding technical whitepaper and defensive publication.

## Credits

Created and maintained by **Christopher A. Taylor** (`catid/cheetah`, `<mrcatid@gmail.com>`, author of [Leopard-RS](https://github.com/catid/leopard)), with Direct `GF(2⁸)` and guarded Cantor `GF(2¹⁶)` kernel insights from correspondence with **Jeff Reid**. Full academic acknowledgments, DOIs, and prior-art citations live in **[math_details.md](math_details.md)** and **[docs/math/08-references.md](docs/math/08-references.md)**.

*Note: AI research tools (including Google Gemini and OpenAI models) assisted with algorithm exploration, proof search, and benchmarking; all formal theorems are machine-checked in Lean 4 and all implementations are independently tested and verified.*

## License

BSD-3-Clause — see **[License.md](License.md)** and **[PATENTS.md](PATENTS.md)** (irrevocable patent grant & non-assertion pledge).
