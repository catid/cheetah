# <img src="docs/logo.svg" alt="Cheetah logo" width="64" height="64" align="absmiddle">&nbsp; Cheetah — High-Speed Reed–Solomon Erasure Coding & Self-Healing

**Cheetah is a zero-allocation C99/C++20 Reed–Solomon erasure-coding and error-correction library (with Rust, Go, and Python bindings) that reconstructs any $`K`$ of $`K + R`$ shards bit-for-bit.** It scales from classic `10+6` storage stripes (`540.0 GB/s` across 8 cores, `1.34×–2.88×` faster than 512-bit Intel ISA-L on 1-core warm encode and 6-loss decode) up to `16,777,216`-shard data-availability blocks with native odd-byte shard lengths, `0 B`-workspace delta parity updates, and built-in silent-corruption repair.

## How It Works

**Dual-regime Reed–Solomon architecture.** Low-redundancy stripes (`K + R <= 256`, plus direct stripes up to `65,536` shards) run through single-pass L1/L2 cache-striped `SIMD` Cauchy matrix kernels or byte-field transforms that beat hand-tuned Vandermonde encoders. Massive blocks up to `16,777,216` ($`2^{24}`$) shards switch automatically to an **additive Tower FFT** (Lin–Chung–Han over a Cantor basis), cutting scaling from quadratic $`O(K R)`$ to $`O(N \log N)`$ and collapsing the upper `8` to `16` stages into byte and 16-bit finite-field arithmetic over $`\mathbb{F}_{2^8}`$ (`0x11D`).

**Delta parity updates & unpadded tails.** Modifying `1`–`4` shards ($`R \le 64`$) updates parity from `old XOR new` deltas with **`0 B` workspace**; guarded Cantor batches update `32`–`61` shards on `8,192`-shard stripes in caller workspace. Odd shard lengths down to `1 / 2 / 4 B` (like Solana's `923`, `987`, and `1,228 B` packets) encode and decode natively with **`0` padding bytes**.

**Built-in silent-corruption repair.** Over the same MDS parity (`0` extra wire bytes), `verify` scrubs stripes, `locate` finds corrupted indices read-only, and atomic `correct` heals $`e`$ unknown corrupted shards plus $`s`$ erasures ($`2e + s \le R`$) without mutating uncorrectable inputs. See **[math.md](math.md)**, **[math_details.md](math_details.md)** ([`docs/math/`](docs/math/01-reed-solomon-and-towers.md)), **[code_details.md](code_details.md)**, and **[proofs/](proofs/tower_lch_shard_ec/README.md)** (`35` Lean 4 theorems).

## Where It's Useful

Certified `AMD Ryzen Threadripper 9980X` (`ARM64`: `Neoverse-V2` & Apple Silicon) benchmarks from **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**:
- **Effective Throughput (`GB/s` = $`10^9`$ `B/s`):** Original stripe bytes ($`K \cdot S`$) processed per second (`p50` median, including decode matrix inversion).
- **Warm vs. Cold Cache:** *Warm* iterates on one stripe in L1/L2/L3 cache; *Cold* rotates disjoint stripes larger than L3 to measure DRAM throughput.
- **Delta Update Ratio (`×` vs. full re-encode):** Speedup of updating parity from shard deltas (`K * S / t_update`) over full re-encoding (`K * S / t_encode`).

**Distributed object & block storage**

Scale-out storage (`10+6` and `16+4` stripes) burns CPU and DRAM bandwidth rebuilding failed drives. Across `RS(10+6)` (`32 KiB–4 MiB`), Cheetah `DIRECT` beats 512-bit Intel ISA-L by **1.34×–2.63×** on 1T warm encode (`540.0 GB/s`, **1.42×** 8T), **1.98×–2.88×** 1T warm 6-loss decode, **1.05×–2.76×** 1T cold encode, and **1.59×–1.60×** 8T cold 4 MiB.

**In-place parity updates & log-structured storage**

Small overwrites normally force storage engines to re-read peer shards. Zero-workspace delta updates reach **1,633.4 GB/s** (**5.25×** vs. full re-encoding on `10+6` 1 MiB 8T) and **1,424.9 GB/s** (**60.1×** on `1000+64` 4 KiB 1T), while 1T guarded Cantor `GF(2^16)` batches hit **1,818.7 GB/s** (`8192+64`, U=61) and **148.7 GB/s** (`8192+1024`, U=32).

**Blockchain data availability & validator shreds**

Solana Agave and Ethereum PeerDAS waste bandwidth on 64-byte padding or 65,536-shard caps. Unpadded `32+32` (`923/987/1,228 B`, 1T) hits **22.3–23.0 GB/s** encode, **20.1–21.1 GB/s** burst decode, **17.4–19.9 GB/s** verify, and **7.9–9.2 GB/s** 1-error heal; `64 B` DA hits **331.0 GB/s** (`1M+64`, 16T) and **158.7 GB/s** (`16M+64`, 63T).

**Silent-corruption detection & in-place error correction**

Cold archives, NVMe tiers, and P2P relays hit silent bit flips without external checksums. Over existing Reed–Solomon parity (`0` extra wire bytes), Cheetah scrubs `10+4` (`1 MiB`, 64T) stripes at **1,360.1 GB/s** (`0 B` workspace) and heals 16 unknown corrupted shards across `16,777,152+64` (`4 KiB`, 64T) at **73.0 GB/s**.

**Multi-architecture production servers (`x86-64` & `ARM64`)**

Intel, AMD, Graviton, and Apple Silicon fleets need bit-identical shards without tuning. One binary dispatches `x86-64` and `ARM64` `SIMD` (including baseline `ARMv8.0-A` NEON) within 12 KiB worker stacks, reaching **90.5 / 71.4 GB/s** 8T encode / 4-loss decode on `Neoverse-V2` (`16+4`, 1 MiB) across C99, C++20, Rust, Go, and Python.

## Cheetah vs. 512-Bit Intel ISA-L

![Cheetah vs 512-Bit Intel ISA-L RS(10+6) Shootout](docs/charts/cheetah_10plus6_vs_isal.png)

Across `RS(10+6)` (`32 KiB`–`4 MiB`, crediting 512-bit Intel ISA-L with best chunked or unchunked speed per cell and timing matrix inversion inside decode), Cheetah `DIRECT` wins every 1-core warm and cold cell and peaks at **540.0 GB/s** 8T warm encode (**1,098.7 GB/s** 1-loss repair), while ISA-L leads two 8T warm points (`32 KiB` encode, `1 MiB` 6-loss decode) and warm `10+6` single-shard delta updates. [Full benchmarks →](docs/BENCHMARKS.md)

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
  enum { K = 16, R = 6, S = 923, STRIDE = 960 }; /* 923 B odd shards (64 B slots) */
  uint8_t *slab = (uint8_t *)cheetah_alloc_aligned((size_t)(K + R + 2) * STRIDE);
  const void *c_orig[K], *c_rec[R];
  void *m_orig[K], *m_rec[R], *r_orig[K], *r_rec[R], *ws = NULL, *cor_ws = NULL;
  CheetahPlan *plan = NULL;
  uint32_t bad[R];
  CheetahErrorReport rep = { (uint32_t)sizeof(rep), R, bad, 0u, 0u, 0u };
  size_t ws_b = 0u, ver_b = 0u, cor_b = 0u, b;
  int rc = 1, i;

  memset(r_orig, 0, sizeof(r_orig)); memset(r_rec, 0, sizeof(r_rec));
  if (!slab || cheetah_init() != CHEETAH_SUCCESS ||
      cheetah_plan_create(K, R, S, NULL, &plan) != CHEETAH_SUCCESS) goto done;
  ws_b = cheetah_plan_workspace_bytes(plan, S);
  if ((ver_b = cheetah_plan_verify_workspace_bytes(plan, S)) > ws_b) ws_b = ver_b;
  cor_b = cheetah_plan_correct_workspace_bytes(plan, S);
  if ((ws_b && !(ws = cheetah_alloc_aligned(ws_b))) ||
      (cor_b && !(cor_ws = cheetah_alloc_aligned(cor_b)))) goto done;
  for (i = 0; i < K; ++i) {
    uint8_t *p = slab + (size_t)i * STRIDE;
    for (b = 0u; b < S; ++b) p[b] = (uint8_t)(i * 37u + b);
    c_orig[i] = m_orig[i] = p;
  }
  for (i = 0; i < R; ++i) c_rec[i] = m_rec[i] = slab + (size_t)(K + i) * STRIDE;

  if (cheetah_plan_encode(plan, S, c_orig, m_rec, ws, ws_b) != CHEETAH_SUCCESS) goto done;
  memcpy(slab + (size_t)(K + R) * STRIDE, c_orig[3], S);
  ((uint8_t *)m_orig[3])[0] ^= 0x5Au; /* 0 B-workspace delta parity update */
  if (cheetah_plan_update_parity(plan, S, 3u, slab + (size_t)(K + R) * STRIDE,
                                 c_orig[3], m_rec, NULL, 0u) != CHEETAH_SUCCESS ||
      cheetah_plan_verify(plan, S, c_orig, c_rec, ws, ws_b) != CHEETAH_SUCCESS) goto done;

  m_orig[1] = NULL; r_orig[1] = slab + (size_t)(K + R + 1) * STRIDE; /* s = 1 */
  ((uint8_t *)m_orig[5])[42] ^= 0xA5u;                               /* e = 1 */
  if (cheetah_plan_correct(plan, S, m_orig, m_rec, r_orig, r_rec,
                           CHEETAH_CORRECT_ALL, &rep, cor_ws, cor_b) == CHEETAH_SUCCESS &&
      rep.num_errors == 1u && bad[0] == 5u && memcmp(r_orig[1], c_orig[1], S) == 0 &&
      cheetah_plan_verify(plan, S, c_orig, c_rec, ws, ws_b) == CHEETAH_SUCCESS) {
    printf("Healed %d+%d x %d B stripe (corrupted shard %u) via %s\n",
           K, R, S, bad[0], cheetah_isa_name(cheetah_plan_isa(plan)));
    rc = 0;
  }
done:
  cheetah_plan_destroy(plan);
  cheetah_free_aligned(cor_ws); cheetah_free_aligned(ws); cheetah_free_aligned(slab);
  return rc;
}
```

> **For production:** Reuse one `CheetahPlan` across threads with one `64`-byte-aligned workspace per worker (`0` hot-path allocations; wire parity certified by [`tests/wire_vectors.json`](tests/wire_vectors.json)). See [`include/cheetah.h`](include/cheetah.h) and C++20 [`include/cheetah.hpp`](include/cheetah.hpp).

- **[docs/USAGE.md](docs/USAGE.md)** & **[examples/](examples/)** — C99/C11, C++20, **[Rust](bindings/rust/README.md)**, **[Go](bindings/go/README.md)**, **[Python](bindings/python/README.md)** (`pip install cheetah-rs`), CMake/`pkg-config`, and CLI.
- **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** & **[docs/benchmark_tables.md](docs/benchmark_tables.md)** — 13-chart suite, `RS(10+6)` ISA-L shootout, parity updates, odd-`S`, Leopard v1/v2, `16.7M` scaling, and `ARM64`.
- **[math.md](math.md)**, **[math_details.md](math_details.md)**, **[code_details.md](code_details.md)** & **[proofs/](proofs/tower_lch_shard_ec/README.md)** — 5-minute overview, [`docs/math/`](docs/math/01-reed-solomon-and-towers.md) proofs, `SIMD` internals, and `35` Lean 4 theorems.

## Credits

Created and maintained by **Christopher A. Taylor** (`catid/cheetah`, <mrcatid@gmail.com>), building on foundational work in binary-field additive FFTs and algebraic coding theory:
- **Lin, Chung, Han, Al-Naffouri, Chen, Tang, Cai, Yu, Li, Bai, et al.** — Novel polynomial basis LCH-FFT, fast erasure decoding, and FWHT vanishing polynomials (`FOCS 2014`, `IEEE TIT 2016`, `IEEE TIT 2026`, `arXiv:2611.39008`), plus **Chen, Chien, Chiu, Huang, Lin, Peng & Yang** (`IACR ePrint 2026/1588`).
- **Artin & Schreier** (`1927`), **Cantor** (`1989`), and **Gao & Mateer** (`2010`) — Artin–Schreier towers and additive FFTs over binary extension fields.
- **Schechter** (`1959`), **Reed & Solomon** (`1960`), **Forney** (`1965`), **Berlekamp & Massey** (`1968–1969`), **Cantor & Zassenhaus** (`1981`), **Welch & Berlekamp** (`1986`), **Montgomery** (`1987`), and **von zur Gathen & Gerhard** (`2013`) — Cauchy inversion, bounded-distance errors-and-erasures decoding, batch inversion, and fast Half-GCD solvers.
- **Jeff Reid** — Correspondence with Jeff Reid <jeffareid@jeffareid.net> (direct `GF(2^8)` `R = 1, 2, 5, 7` matrix schedules, zero-spill 256-bit cache tiling, hoisted read-modify-write parity updates, and guarded Cantor `GF(2^16)` parity updates).
- **Christopher A. Taylor (`catid`)** — [Leopard-RS](https://github.com/catid/leopard) API heritage and reference benchmarks.

Full bibliographic citations and DOIs live in **[docs/math/08-references.md](docs/math/08-references.md)** (chapter index in **[math_details.md](math_details.md)**) and **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**.

## License

BSD-3-Clause — see **[License.md](License.md)**.
