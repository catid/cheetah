# <img src="docs/logo.svg" alt="Cheetah logo" width="64" height="64" align="absmiddle">&nbsp; Cheetah — High-Speed Reed–Solomon Erasure Coding & Self-Healing

**Cheetah is a zero-allocation C99/C++20 Reed–Solomon erasure-coding and error-correction library (with Rust, Go, and Python bindings) that reconstructs the original data bit-for-bit from any `K` surviving shards of a `(K + R)`-shard stripe.** It scales from classic `10+6` storage stripes (`535.3 GB/s` across 8 cores on `DIRECT`, `1.34×–2.93×` faster than 512-bit Intel ISA-L across 1-core warm encode and 6-loss decode, with `AUTO` evaluating its canonical `10×6` LCH matrix through the same 1-pass pretransposed GFNI kernel on cache-temporal `AVX-512+GFNI` and `AVX2+GFNI` calls) up to `16,777,216`-shard data-availability blocks, unpadded shard lengths (`1`-, `2`-, or `4`-byte field granularity), `0 B`-workspace delta parity updates, and built-in silent-corruption repair.

![Cheetah Reed-Solomon animation: 5+3 stripe suffers an erased shard D2 and silent bit-rot on D5, then single-pass verify and parity P1-P3 rebuild and heal both](docs/charts/cheetah_rs_demo.gif)

## How It Works

**Dual-regime Reed–Solomon architecture.** Low-redundancy stripes (`K + R <= 256`, plus direct stripes up to `65,536` shards) run through single-pass L1/L2 cache-striped `SIMD` Cauchy matrix kernels or pruned byte-field LCH transforms. Massive blocks up to `16,777,216` (`2^24`) shards switch automatically to an **additive Tower FFT** (Lin–Chung–Han over a Cantor basis), cutting scaling from quadratic `O(K * R)` to `O(N log N)` and collapsing the upper `8` to `16` stages into byte and 16-bit finite-field arithmetic over `GF(2^8)` (`0x11D`).

**Delta parity updates & unpadded shard lengths.** Every operation (including `update_parity` across `0 <= U <= K`) supports any shard length `0 < S <= SIZE_MAX / 4` divisible by the plan's field granularity `cheetah_plan_granularity(plan)` (`1 B` when `R == 0` or for `K + R <= 256`, `2 B` for `257..65,536`, and `4 B` for `65,537..16,777,216` under `CHEETAH_ENGINE_AUTO`, such as `923 B`, `988 B`, and `1,228 B`—zero 64-byte wire padding; explicit `R > 0` engine overrides use that engine's field granularity: `1 B` on `GF(2^8)`, `2 B` on `GF(2^16)` / `PhiLCH16`, `4 B` on `PhiLCH32`). Modifying `1`–`4` shards (`R <= 64`) updates parity from `old XOR new` deltas with **`0 B` workspace** (auto-sorting and wave-coalescing duplicate indices), while internal heuristic dispatch on `AVX-512+GFNI` HighRate Zero-Spillover `PhiLCH16` (power-of-two `R >= 64`, over the `64 B`-aligned bulk prefix in caller workspace with any `S % 64` tail handled by the panel stepper) accelerates dense `Compact-64` coset runs (`R = 64`, auto-selected at `>= 6` updates per touched 64-coset across `1..64`-update runs) and `Rational-32` batches (`R >= 64`, auto-selected at `>= 16` updates for `R = 64` or `>= 5` for `R >= 128` across monic degree-32-padded `1..32`-update chunks).

**Built-in silent-corruption repair.** Over the same MDS parity (`0` extra wire bytes), `verify` scrubs stripes, `locate` finds corrupted indices read-only, and atomic `correct` heals `e` unknown corrupted shards plus `s` erasures within bounded-distance radius (`2e + s <= R`), leaving disjoint caller shard buffers untouched whenever correction reports failure. See **[math.md](math.md)**, **[math_details.md](math_details.md)** ([`docs/math/`](docs/math/01-reed-solomon-and-towers.md)), **[code_details.md](code_details.md)**, and **[proofs/](proofs/tower_lch_shard_ec/README.md)** (`35` Lean 4 theorems).

## Where It's Useful

Certified `AMD Ryzen Threadripper 9980X` (`ARM64`: `Neoverse-V2` & Apple Silicon) benchmarks from **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**:
- **Effective Throughput (`GB/s` = `10^9 B/s`):** Original stripe bytes (`K * S`) processed per second (`p50` median; decode timings cover the complete per-stripe call, including whatever matrix preparation or direct XOR recovery each library requires).
- **Warm vs. Cold Cache:** *Warm* iterates on one stripe in L1/L2/L3 cache; *Cold* rotates disjoint stripes larger than L3 to measure DRAM throughput.
- **Delta Update Ratio (`×` vs. full re-encode):** Speedup of updating parity from shard deltas (`K * S / t_update`) over full re-encoding (`K * S / t_encode`).

**Distributed object & block storage**

Scale-out storage (`10+6` and `16+4` stripes) burns CPU and DRAM bandwidth rebuilding failed drives. Across `RS(10+6)` (`32 KiB–4 MiB`), Cheetah `DIRECT` beats 512-bit Intel ISA-L by **1.34×–2.64×** on 1T warm encode (**535.3 GB/s**, **1.41×** 8T), **2.07×–2.93×** 1T warm 6-loss decode, **1.04×–2.75×** 1T cold encode, and **1.58×–1.60×** 8T cold 4 MiB.

**In-place parity updates & log-structured storage**

Small overwrites normally force storage engines to re-read peer shards. Zero-workspace delta updates reach **1,637.2 GB/s** (**8.24×** vs. full re-encoding on `10+6` 1 MiB 8T) and **1,420.0 GB/s** (**63.0×** on `1000+64` 4 KiB 1T), while 1T `AVX-512+GFNI` HighRate `PhiLCH16` Cantor microbenchmarks reach **1,820.6 GB/s** (`8192+64`, `U=61`) and **150.7 GB/s** (`8192+1024`, `U=32`).

**Blockchain data availability & validator shreds**

Validator shreds benefit from coding exact packet-sized payloads without 64-byte padding, while data-availability blocks scale across millions of small cells. Unpadded `32+32` (`923/987/1,228 B`, 1T) reaches **22.9–23.5 GB/s** encode, **19.6–20.7 GB/s** burst decode, **17.6–20.1 GB/s** verify, and **8.0–9.3 GB/s** 1-error heal; `64 B` DA hits **333.0 GB/s** (`1M+64`, 16T) and **158.0 GB/s** (`16M+64`, 63T).

**Silent-corruption detection & in-place error correction**

Cold archives, NVMe tiers, and P2P relays hit silent bit flips without external checksums. Over existing Reed–Solomon parity (`0` extra wire bytes), Cheetah scrubs `10+4` (`1 MiB`, 64T) stripes at **1,360.1 GB/s** (`0 B` workspace) and heals 16 unknown corrupted shards across `16,777,152+64` (`4 KiB`, 64T) at **73.0 GB/s**.

**Multi-architecture production servers (`x86-64` & `ARM64`)**

Intel, AMD, Graviton, and Apple Silicon fleets need bit-identical shards per engine without tuning. One binary dispatches `x86-64` and `ARM64` `SIMD` (including baseline `ARMv8.0-A` NEON) within `<= 12.0 KiB` (`12,288 B`) worker stacks, reaching **90.5 / 71.4 GB/s** 8T encode / 4-loss decode on `Neoverse-V2` (`16+4`, 1 MiB) across C99, C++20, Rust, Go, and Python.

## Cheetah vs. 512-Bit Intel ISA-L

![Cheetah vs 512-Bit Intel ISA-L RS(10+6) Shootout](docs/charts/cheetah_10plus6_vs_isal.png)

Across `RS(10+6)` (`32 KiB`–`4 MiB`, crediting 512-bit Intel ISA-L with best chunked or unchunked speed per cell and timing each library's complete per-stripe decode call end-to-end), Cheetah `DIRECT` wins every 1-core warm and cold encode and 6-loss decode cell (`20/20`) and peaks at **535.3 GB/s** 8T warm encode (**1,204.8 GB/s** 1-loss repair), while ISA-L leads two 8T warm plotted points (`32 KiB` encode, `1 MiB` 6-loss decode), 8T warm `4 MiB` `DIRECT` 1-loss repair (where Cheetah `AUTO` leads at **180.5** vs **151.7 GB/s**), and 6/10 warm `10+6` `DIRECT` single-shard delta-update cells (while Cheetah `DIRECT` leads at `256 KiB`, `1 MiB`, and `4 MiB` on 1T and `4 MiB` on 8T). [Full benchmarks →](docs/BENCHMARKS.md)

## Quick Start

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j && ctest --test-dir build --output-on-failure
```

Encode an odd-byte `16+6` stripe (`923 B`), update parity in place (`0 B` workspace), and heal an erasure plus a silent error (`include/cheetah.h`):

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

> **Production tips:**
> - **Reuse plans and workspaces:** Build one `CheetahPlan` and share it across threads, giving each worker thread its own reusable scratch workspace so encoding and decoding never allocate.
> - **Stick to `CHEETAH_ENGINE_AUTO`:** It picks the right algorithm automatically from `(K, R)` and guarantees bit-identical parity across CPUs and thread counts (only match engines manually if you explicitly override it). See [`cheetah.h`](include/cheetah.h) and [`cheetah.hpp`](include/cheetah.hpp).

- **[docs/USAGE.md](docs/USAGE.md)** & **[examples/](examples/)** — C99/C11, C++20, **[Rust](bindings/rust/README.md)**, **[Go](bindings/go/README.md)**, **[Python](bindings/python/README.md)** (`pip install cheetah-rs`), CMake/`pkg-config`, and CLI.
- **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** & **[docs/benchmark_tables.md](docs/benchmark_tables.md)** — 13-chart suite, `RS(10+6)` ISA-L shootout, parity updates, unpadded shard lengths, Leopard comparisons, `16.7M` scaling, and `ARM64`.
- **[math.md](math.md)**, **[math_details.md](math_details.md)**, **[code_details.md](code_details.md)** & **[proofs/](proofs/tower_lch_shard_ec/README.md)** — 5-minute overview, [`docs/math/`](docs/math/01-reed-solomon-and-towers.md) proofs, `SIMD` internals, and `35` Lean 4 theorems.
- **[Whitepaper / Defensive Prior Art](docs/papers/01_block_tower_storage_fec.pdf)** ([Zenodo DOI 10.5281/zenodo.25497474](https://doi.org/10.5281/zenodo.25497474), [Markdown](docs/papers/01_block_tower_storage_fec.md), [LaTeX](docs/papers/01_block_tower_storage_fec.tex)) — `38`-page block fountain, tower-FFT, and distributed storage erasure-coding technical whitepaper and open defensive publication (`INV-W1..W3`, `INV-C1..C3`, `INV-L1..L3`).

## Credits

Created and maintained by **Christopher A. Taylor** (`catid/cheetah`, <mrcatid@gmail.com>), building on foundational work in binary-field additive FFTs and algebraic coding theory:
- **Lin, Chung, Han, Al-Naffouri, Chen, Tang, Cai, Yu, Li, Bai, et al.** — Novel polynomial basis LCH-FFT, fast erasure decoding, and FWHT vanishing polynomials (`FOCS 2014`, `IEEE TIT 2016`, `IEEE TIT 2026`, `arXiv:2611.39008`), plus **Chen, Chien, Chiu, Huang, Lin, Peng & Yang** (`IACR ePrint 2026/1588`).
- **Artin & Schreier** (`1927`), **Cantor** (`1989`), and **Gao & Mateer** (`2010`) — Artin–Schreier towers and additive FFTs over binary extension fields.
- **Schechter** (`1959`), **Reed & Solomon** (`1960`), **Forney** (`1965`), **Berlekamp & Massey** (`1968–1969`), **Cantor & Zassenhaus** (`1981`), **Welch & Berlekamp** (`1986`), **Montgomery** (`1987`), and **von zur Gathen & Gerhard** (`2013`) — Cauchy inversion, bounded-distance errors-and-erasures decoding, batch inversion, and fast Half-GCD solvers.
- **Jeff Reid** (`Correspondence with Jeff Reid, 2026`) — Direct `GF(2^8)` kernel optimization insights (`R = 1, 2, 5, 7` single-pass GFNI, zero-spill AVX2 tiling, and hoisted read-modify-write parity updates) and guarded Cantor `GF(2^16)` parity updates.
- **Christopher A. Taylor (`catid`)** — [Leopard-RS](https://github.com/catid/leopard) API heritage and reference benchmarks; **Intel Corporation** — [Intel ISA-L](https://github.com/intel/isa-l) Cauchy Reed–Solomon benchmark baseline.

Full bibliographic citations and DOIs live in **[docs/math/08-references.md](docs/math/08-references.md)** (chapter index in **[math_details.md](math_details.md)**) and **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**.

## License

BSD-3-Clause — see **[License.md](License.md)**.
