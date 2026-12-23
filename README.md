# <img src="docs/logo.svg" alt="Cheetah logo" width="64" height="64" align="absmiddle">&nbsp; Cheetah — Fast Reed–Solomon Error Correction

Traditional `GF(256)` Reed–Solomon libraries cap stripes at `255` shards, slow down quadratically (`O(K·R)`) as block counts grow, force `64`-byte padding onto odd packet payloads, and rely on external checksums to catch silent bit-rot.

**Cheetah** reconstructs any `(K + R)`-shard stripe bit-for-bit from *any* `K` surviving shards across **`2` to `16,777,216` (`2²⁴`) shards**. It handles unpadded shard sizes (`1`-, `2`-, or `4`-byte granularity), updates parity in place from deltas, and detects plus self-heals silent data corruption with zero extra parity bytes — written in zero-allocation C99/C++20 (`SIMD`-accelerated across `10` x86-64, ARM64, and WebAssembly SIMD128 backends — including iOS/SwiftPM, Android NDK, and Raspberry Pi) with Rust, Go, Python (`pip install cheetah-rs`), WebAssembly (`bindings/wasm/`), and CLI support.

![Cheetah Reed-Solomon animation: 5+3 stripe suffers an erased shard D2 and silent bit-rot on D5, then single-pass verify and parity P1-P3 rebuild and heal both](docs/charts/cheetah_rs_demo.gif)

## How the Core Trick Works

- **Dual-regime Cauchy + Tower FFT (`O(N log N)`):** Small storage stripes (`K + R ≤ 256`, plus direct stripes up to `65,536` shards) run through single-pass cache-striped `SIMD` Cauchy and pruned byte-field transforms. Massive blocks up to **`16,777,216` (`2²⁴`) shards** switch automatically to an additive **Lin–Chung–Han (`LCH`) Tower FFT** over `GF(2⁸) → GF(2¹⁶) → GF(2³²)` (`0x11D`), cutting scaling from `O(K·R)` to `O(N log N)` while collapsing upper butterfly stages into fast byte and 16-bit `SIMD` arithmetic.
- **Zero-workspace delta updates & unpadded shards:** Modifying `1`–`4` shards (`R ≤ 64`) updates parity directly from `old XOR new` deltas with **`0 B` scratch workspace** (auto-sorting and coalescing duplicate shard indices, with `PhiLCH16` batch transforms accelerating larger update waves). Shards need no `64`-byte wire padding — only `1 B` granularity up to `256` shards (`2 B` up to `65,536`; `4 B` up to `16.7M`), so odd packet sizes like `923 B` or `1,228 B` encode directly.
- **Built-in silent-corruption self-healing (`2e + s ≤ R`, or `e ≤ R` with `4 KiB` sub-block witnesses):** Over the exact same Reed–Solomon parity (`0` extra wire bytes), `verify`, `locate`, and atomic `correct` heal `e` unknown corrupted shards alongside `s` known erasures. For storage scrubbing (`include/cheetah/scrub.h`), `16 B` hardware-AES witness tags per `4 KiB` sector (`0.39%`, matching native NVMe `4096+16 B` metadata) double silent bit-rot healing all the way to **`e ≤ R` (`2× floor(R/2)`)** with `0 B` data rewrite on tag-only rot and a `0%`-tag cross-LBA fallback.

## Performance at a Glance

Measured on an `AMD Ryzen Threadripper 9980X` (`ARM64` scaling measured on `Neoverse-V2` and Apple Silicon):

| Workload | Geometry & Shard Size | Measured Throughput | Highlights |
| :--- | :--- | :--- | :--- |
| **Storage Encode & Rebuild** | `10+6` (`32 KiB`–`4 MiB`) | **`524.6 GB/s`** `8T` encode · **`1,199.3 GB/s`** `1`-loss repair | **`1.32×–2.97×` faster** than 512-bit Intel ISA-L across `1T` warm encode & `6`-loss decode |
| **In-Place Delta Parity Update** | `10+6` (`1 MiB`) · `1000+64` (`4 KiB`) | **`1,854.7 GB/s`** (`8T`) · **`1,543.3 GB/s`** (`1T`) | **`5.7×`–`57.2×` faster** than full re-encoding (`0 B` workspace for `1`–`4` updates) |
| **Unpadded Shreds & Wide DA** | `32+32` (`923–1,228 B`) · `16M+64` (`64 B`) | **`23.9–24.6 GB/s`** (`1T`) · **`158.1 GB/s`** (`63T` at `16M`) | Zero `64`-byte wire padding; scales cleanly to **`16,777,216`** shards |
| **Cold-DRAM Object Storage (`Ceph` / `S3`)** | `10+4` to `4,096+1,024` (`64T`, `≥ 512 MiB` slab) | **`86.6–148.1 GB/s`** encode · **`84.1–191.7 GB/s`** decode | Sweeps all `11/11` storage workloads (**`1.55×–3.62×`** vs. Leopard 2 GFNI) |
| **1–4 GiB Archival & AI Checkpoints** | `12,288+4,096` to `49,152+16,384` (`64T`, `64 KiB`) | **`100.0 / 72.5 GB/s`** (`1 GiB`) · **`62.2 / 46.8 GB/s`** (`2 GiB`) · **`57.1 / 42.0 GB/s`** (`4 GiB`) | **`9.9× / 14.8×`** at `2 GiB` & **`8.5× / 8.9×`** at `4 GiB` vs. Leopard 2 GFNI |
| **Silent Bit-Rot Scrub & Heal** | `10+4` (`1 MiB`) · `16.7M+64` (`4 KiB`) | **`1,360.1 GB/s`** scrub · **`73.0 GB/s`** `16`-error heal (`64T`) | `0 B` verify workspace on Direct `GF(2⁸)` / RAID-5; atomic Verify-Then-Commit |
| **ARM64 & Edge / WASM** | `16+4` (`1 MiB`, `Neoverse-V2` `8T`) | **`90.5 GB/s`** encode · **`71.4 GB/s`** `4`-loss decode | `10` `x86-64`/`ARM64`/`WASM SIMD128` tiers (iOS, Android `16 KiB` pages, RPi; `≤ 12 KiB` stacks) |

| Part A — Cold-DRAM Object Storage (`Ceph` / `S3`) | Part B — 1–4 GiB Archival & AI Checkpoints |
| :---: | :---: |
| ![Large Object Storage Cold-DRAM Workloads](docs/charts/headline_large_workloads_a_storage.png) | ![1-4 GiB Archival & AI Checkpoints](docs/charts/headline_large_workloads_b_archival.png) |

![Cheetah vs 512-Bit Intel ISA-L RS(10+6) Shootout](docs/charts/cheetah_10plus6_vs_isal.png)

Across `RS(10+6)` (`32 KiB`–`4 MiB`, crediting 512-bit Intel ISA-L with its faster chunked or unchunked speed per cell and timing complete end-to-end decode calls), Cheetah `DIRECT` wins every single-core warm and cold encode and `6`-loss decode cell (`20/20`) and `9/10` warm `8T` cells, while ISA-L leads warm `8T` `32 KiB` encode against `DIRECT` (where `CHEETAH_ENGINE_AUTO` leads at `344.4 GB/s`) and small-shard warm single-delta cells. Full methodology, warm vs. cold cache definitions, and `13` benchmark charts live in **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**.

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

Encode an unpadded `16+6` stripe (`923 B` shards), update parity in place (`0 B` workspace), and heal an erased shard plus a silently corrupted shard (`include/cheetah.h`):

```c
#include <cheetah.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

int main(void) {
  enum { K = 16, R = 6, N = K + R, S = 923 }; /* unpadded 923 B shards (1-byte shard alignment) */
  uint8_t *slab = (uint8_t *)cheetah_alloc_aligned((size_t)(N + 2) * S);
  const void *c_orig[K], *c_rec[R];
  void *shards[N], *m_rec[R], *ws = NULL;
  uint8_t erased[N], valid = 0u;
  CheetahPlan *plan = NULL;
  uint32_t bad[R];
  CheetahErrorReport rep = { bad, R, 0u, 0u, 0u };
  size_t ws_b = 0u, b;
  int rc = 1, i;

  memset(erased, 0, sizeof(erased));
  if (!slab || cheetah_plan_create(K, R, NULL, &plan) != CHEETAH_SUCCESS ||
      cheetah_plan_scratch_bytes(plan, S, CHEETAH_OP_ALL, 1u, &ws_b) != CHEETAH_SUCCESS ||
      (ws_b && !(ws = cheetah_alloc_aligned(ws_b)))) goto done;
  for (i = 0; i < K; ++i) {
    uint8_t *p = slab + (size_t)i * S;
    for (b = 0u; b < S; ++b) p[b] = (uint8_t)(i * 37u + b);
    c_orig[i] = shards[i] = p;
  }
  for (i = 0; i < R; ++i) c_rec[i] = m_rec[i] = shards[K + i] = slab + (size_t)(K + i) * S;

  if (cheetah_plan_encode(plan, S, c_orig, m_rec, ws, ws_b) != CHEETAH_SUCCESS) goto done;
  memcpy(slab + (size_t)N * S, c_orig[3], S);
  ((uint8_t *)shards[3])[0] ^= 0x5Au; /* 0 B-workspace incremental parity update */
  {
    CheetahParityUpdate upd = { slab + (size_t)N * S, c_orig[3], 3u };
    if (cheetah_plan_update_parity(plan, S, &upd, 1u, m_rec, NULL, 0u) != CHEETAH_SUCCESS ||
        cheetah_plan_verify(plan, S, c_orig, c_rec, &valid, ws, ws_b) != CHEETAH_SUCCESS ||
        !valid) goto done;
  }

  erased[1] = 1u; shards[1] = slab + (size_t)(N + 1) * S; /* s = 1 erased destination */
  ((uint8_t *)shards[5])[42] ^= 0xA5u;                    /* e = 1 silent corruption  */
  if (cheetah_plan_correct(plan, S, shards, erased, CHEETAH_CORRECT_ALL, &rep, ws, ws_b) == CHEETAH_SUCCESS &&
      rep.num_errors == 1u && bad[0] == 5u && memcmp(shards[1], c_orig[1], S) == 0) {
    c_orig[1] = shards[1]; /* verify healed stripe including reconstructed slot 1 */
    if (cheetah_plan_verify(plan, S, c_orig, c_rec, &valid, ws, ws_b) == CHEETAH_SUCCESS && valid) {
      printf("Healed %d+%d x %d B stripe (corrupted shard %u) via %s\n",
             K, R, S, bad[0], cheetah_isa_name(cheetah_plan_isa(plan)));
      rc = 0;
    }
  }
done:
  cheetah_plan_destroy(plan);
  cheetah_free_aligned(ws); cheetah_free_aligned(slab);
  return rc;
}
```

- **Reuse plans and workspaces:** Build one immutable `CheetahPlan` and share it lock-free across threads, giving each worker thread its own reusable `64`-byte-aligned scratch workspace so hot paths never allocate.
- **Stick to `CHEETAH_ENGINE_AUTO`:** It picks the fastest regime automatically from `(K, R)` and produces bit-identical parity across all `10` CPU and WebAssembly backends and thread counts.

## Documentation, Proofs & Whitepaper

- **[docs/USAGE.md](docs/USAGE.md)** & **[examples/](examples/)** — C99/C11, C++20 (`include/cheetah.hpp`), **[Rust](bindings/rust/README.md)**, **[Go](bindings/go/README.md)**, **[Python](bindings/python/README.md)** (`pip install cheetah-rs`), **[WebAssembly SIMD128](bindings/wasm/cheetah.mjs)**, SwiftPM/iOS ([`Package.swift`](Package.swift)), Android NDK, CMake/`pkg-config`, and CLI.
- **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** & **[docs/benchmark_tables.md](docs/benchmark_tables.md)** — `13`-chart suite, `RS(10+6)` ISA-L shootout, parity updates, unpadded shard lengths, Leopard comparisons, `16.7M` scaling, and `ARM64`.
- **[math.md](math.md)**, **[math_details.md](math_details.md)**, **[code_details.md](code_details.md)** & **[proofs/](proofs/tower_lch_shard_ec/README.md)** — 5-minute overview, [`docs/math/`](docs/math/01-reed-solomon-and-towers.md) derivations, `SIMD` internals, and `44` machine-checked Lean 4 theorems ([`tower_lch_shard_ec`](proofs/tower_lch_shard_ec/README.md) + [`subblock_witness_bounds`](proofs/subblock_witness_bounds/README.md)).
- **[Whitepaper / Defensive Prior Art](docs/papers/01_block_tower_storage_fec.pdf)** ([TDCommons #14269](https://www.tdcommons.org/dpubs_series/14269), [Zenodo DOI 10.5281/zenodo.25497474](https://doi.org/10.5281/zenodo.25497474), [LaTeX](docs/papers/01_block_tower_storage_fec.tex)) — Block fountain, tower-FFT, and distributed storage erasure-coding technical whitepaper and defensive publication.

## Credits

Created and maintained by **Christopher A. Taylor** (`catid/cheetah`, `<mrcatid@gmail.com>`), building on foundational work in binary-field additive FFTs and algebraic coding theory:

- **Lin, Chung, Han, Al-Naffouri, Chen, Tang, Cai, Yu, Li, Bai, et al.** — Novel polynomial basis LCH-FFT, fast erasure decoding, and FWHT vanishing polynomials (`FOCS 2014`, `IEEE TIT 2016`, `IEEE TIT 2026`, `arXiv:2611.39008`), plus **Chen, Chien, Chiu, Huang, Lin, Peng & Yang** (`IACR ePrint 2026/1588`).
- **Artin & Schreier** (`1927`), **Cantor** (`1989`), and **Gao & Mateer** (`2010`) — Artin–Schreier towers and additive FFTs over binary extension fields.
- **Schechter** (`1959`), **Reed & Solomon** (`1960`), **Forney** (`1965`), **Berlekamp & Massey** (`1968–1969`), **Cantor & Zassenhaus** (`1981`), **Welch & Berlekamp** (`1986`), **Montgomery** (`1987`), and **von zur Gathen & Gerhard** (`2013`) — Cauchy inversion, bounded-distance errors-and-erasures decoding, batch inversion, and fast Half-GCD solvers.
- **Jeff Reid** (`Correspondence with Jeff Reid, 2026`) — Direct `GF(2⁸)` kernel optimization insights (`R = 1, 2, 5, 7` single-pass GFNI, zero-spill AVX2 tiling, and hoisted read-modify-write parity updates) and guarded Cantor `GF(2¹⁶)` parity updates.
- **Christopher A. Taylor (`catid`)** — [Leopard-RS](https://github.com/catid/leopard) API heritage and reference benchmarks; **Intel Corporation** — [Intel ISA-L](https://github.com/intel/isa-l) Cauchy Reed–Solomon benchmark baseline.

Full bibliographic citations and DOIs live in **[docs/math/08-references.md](docs/math/08-references.md)** (chapter index in **[math_details.md](math_details.md)**) and **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**.

*Note: AI research tools (including Google Gemini and OpenAI models) assisted with algorithm exploration, proof search, and benchmarking; all formal theorems are machine-checked in Lean 4 and all implementations are independently tested and verified.*

## License

BSD-3-Clause — see **[License.md](License.md)** and **[PATENTS.md](PATENTS.md)** (irrevocable patent grant & non-assertion pledge).
