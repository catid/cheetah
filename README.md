# <img src="docs/logo.svg" alt="Cheetah logo" width="64" height="64" align="absmiddle">&nbsp; Cheetah-RS

**High-throughput Reed–Solomon erasure coding, incremental parity updates, and silent bit-rot self-healing from 2 to 16.7M shards — up to 1.88 TB/s repair, 1.67 TB/s incremental update, 1.36 TB/s scrub, and 554 GB/s encode.**

Cheetah reconstructs any `K` of `K + R` shards bit-for-bit, updates parity in place when individual shards change (`0 B` workspace), handles arbitrary shard sizes down to 1-byte granularity with **zero padding**, and atomically locates + heals unknown corrupted shards (`2e + s <= R`) over the **exact same wire format (`0` extra parity bytes)**. Powered by Subfield-Collapsed Tower-LCH FFTs (`PhiLCH16` & `PhiLCH32`) over the standard primitive Reed–Solomon field $`\mathbb{F}_{2^8}`$ (`0x11D`), it auto-dispatches across **7 CPU ISAs** (`AVX-512+GFNI`, `AVX2+GFNI`, `AVX-512`, `AVX2`, `SSSE3`, `ARM NEON`, `Scalar`) with **zero external dependencies**, **zero hot-path allocations**, and **bit-exact cross-platform parity** across C11 (`38` exports), C++20, Python, Rust, and Go.

```bash
pip install cheetah-rs
```

---

## Core Operations — When to Use Each Call

Every Cheetah codec shares one canonical wire format across all 5 core operations. Pick the call that matches what changed in your stripe:

| Operation (C11 / C++20 / Python) | When to Use It | Complexity & Workspace |
| :--- | :--- | :--- |
| **Full Encode**<br>`cheetah_plan_encode` / `encode` | Writing a new stripe of `K` data shards to generate all `R` parity shards. Accepts any shard size `S > 0` divisible by field granularity `g` (`1 B` for `N <= 256`, `2 B` for `N <= 65,536`, `4 B` for `N <= 16.7M`) — no forced 64-byte padding. | `O(K * R * S)` direct or `O(N log N * S)` LCH; caller-reused workspace. |
| **Incremental Parity Update**<br>`cheetah_plan_update_parity`<br>`cheetah_plan_update_parity_delta`<br>`cheetah_plan_update_parity_batch` | Mutating `1..U` data shards in an existing stripe (block storage overwrites, database pages, small-write log compaction). Pass `(old, new)`, a precomputed `old ^ new` delta, or a strictly ascending batch of `U` updates in one fused parity pass. | **`O(U * R * S)`** (**`2.05×–59.2×`** faster than full re-encode for `U = 1`; **`1.31×–59.2×`** across `U = 1, 2, 4`); **`0 B` workspace** for `R <= 64, U <= 4`. |
| **Erasure Decode**<br>`cheetah_plan_decode` / `decode` | Reconstructing up to `R` missing shards whose positions are **known** (`NULL` / `None` in your shard array), such as dropped UDP/QUIC packets or offline disks. | Fast-path 1-loss and small-loss repair; caller-reused workspace. |
| **Silent Corruption Scrub**<br>`cheetah_plan_verify` / `verify` | Background storage scrubbing or receive-side integrity check across all `K + R` shards when you want a fast boolean answer on whether the stripe is clean. | Single-pass parity check with early exit; **`0 B` workspace** on small direct stripes. |
| **Locate & Atomic Self-Heal**<br>`cheetah_plan_locate` / `locate`<br>`cheetah_plan_correct` / `correct` | When `verify` fails or drives/links may return silently corrupted shards at **unknown** indices alongside known erasures (`2e + s <= R`). `locate` is strictly read-only; `correct` atomically verifies before mutating any caller shard (`0` bytes modified if uncorrectable). | Exact bounded-distance MDS recovery over the **same `R` parity shards (`0` extra parity bytes)**. |

**Quick rule of thumb:** Use `encode` for new stripes, `update_parity*` when updating a few shards in place, `decode` when missing indices are known, `verify` to scrub intact stripes at memory speed, and `correct` whenever silent corruption must be located and healed automatically.

---

## Benchmarks at a Glance

Measured on an idle **64-core AMD Ryzen Threadripper 9980X** (`AVX-512+GFNI`; all cells report effective stripe goodput `K * S / t` so incremental updates compare directly against full `K * S` stripe re-encodes):

| Workload | Certified Goodput (`K * S / t`) | Highlight |
| :--- | :--- | :--- |
| **`RS(10+6)` `DIRECT` vs 512-Bit Intel ISA-L (`32 KiB..4 MiB`)** | **1T Warm:** `44.1–72.6 GB/s` enc · `43.9–71.0 GB/s` 6-loss<br>**8T Warm:** `58.8–519.9 GB/s` enc · `58.4–408.4 GB/s` 6-loss | **`1.34×–2.63×`** warm `1T` enc & **`2.10×–2.91×`** `1T` 6-loss dec (`8T` warm enc `0.86×` at `32 KiB`, **`1.31×–1.69×`** at `64 KiB..4 MiB`; cold enc `0.99×–2.75×`, cold 6-loss dec **`1.00×–2.91×`**) |
| **Incremental Parity Updates (`0 B` Workspace)** | **`1,670 GB/s`** (`10+6 1 MiB 8T` shootout; `1,526 GB/s` LCH)<br>**`1,423 GB/s`** (`1000+64 4 KiB 1T`) · **`670 GB/s`** (`16+4 64 KiB 1T`) | **`2.05×–59.2×`** faster than full re-encode for `U = 1` (**`1.31×–59.2×`** across `U = 1, 2, 4` in `update_parity`, `update_parity_delta`, and fused `update_parity_batch`) |
| **Zero-Padding Arbitrary Odd-`S` (`32+32` Solana Agave)** | **`22.3–23.0 GB/s`** enc · **`20.2–21.3 GB/s`** dec (`923–1,228 B`, `1T`) | Native 1-byte granularity (`0` wire padding); `update_parity_delta` hits **`106.9–121.2 GB/s`** (`4.8×–5.3×`), `16+4 923 B` encodes at **`79.7 GB/s`** |
| **Object Storage & Scrub (`10+4` .. `256+64`, `MT`/`64T`)** | **`554 GB/s`** enc · **`1,884 GB/s`** repair · **`1,360 GB/s`** scrub | **`1.88 TB/s`** 1-loss repair & **`1.36 TB/s`** `0`-WS scrub (`10+4 1 MiB`); **`11/11`** `14T`/`20T`/`64T` cold-DRAM storage sweep vs Leopard 2 & ISA-L |
| **Wide Storage & Archival (`384+128` .. `16,448+16,448`, `64T`)** | **`379 GB/s`** enc · **`330 GB/s`** dec (`64 KiB`)<br>**`56–100 GB/s`** enc · **`36–77 GB/s`** dec (`1–4 GiB`, rate `0.75`) | **`3.7×–13.4×`** faster encode & **`1.7×–14.8×`** faster max-loss decode vs Leopard 2 GFNI (`41.5 GB/s` enc at rate `0.50`; up to **`39.4×`** vs Leopard v1) |
| **Ultra-Wide MDS & Bit-Rot Heal (`131K → 16.7M` Shards)** | **`155 GB/s`** enc (`16.7M+64 64 B`)<br>**`109 GB/s`** enc · **`78 GB/s`** scrub · **`73 GB/s`** heal (`64 GiB`) | **`256×`** past the `65,536` 16-bit RS ceiling (`149 GB/s` 1-loss repair on `16.7M+64 4 KiB`; **`0`** extra parity bytes for bit-rot heal) |

![Cheetah v1.2 vs 512-Bit Intel ISA-L RS(10+6) Shootout](docs/charts/cheetah_10plus6_vs_isal.png)

![Cheetah v1.2 Incremental Parity Updates & Arbitrary Odd-S Support](docs/charts/cheetah_v11_update_odd_s.png)

| 64-Core Large-Stripe Scaling vs Leopard 2 | Full-Range Scaling (`16` to `16.7M` Shards) |
| :---: | :---: |
| ![64-Core Large-Code Encode & Max-Data Erasure Decode](docs/charts/headline_large_mt_a_enc_dec.png) | ![Cheetah Full-Range Scaling from 16 to 16.7M Shards](docs/charts/cheetah_full_range_16m.png) |

![Cheetah Shard-Level Error Detection & Self-Healing Throughput](docs/charts/cheetah_shard_ec.png)

Full 13-chart suite, methodology, portability sweeps, and regimes where Intel ISA-L or Leopard 2 leads: **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** · **[docs/benchmark_tables.md](docs/benchmark_tables.md)**.

---

## Why Cheetah Is Fast

- **Standard Primitive `0x11D` Field & Tower Algebra:** Uses the standard primitive Reed–Solomon base polynomial **`0x11D`** ($`x^8 + x^4 + x^3 + x^2 + 1`$, primitive generator `0x02`) with Artin–Schreier Cantor tower constants $`\alpha = \texttt{0x20}`$ and $`\beta = \texttt{0x2000}`$, executing single-instruction `VGF2P8AFFINEQB` planar GFNI multiplies on x86-64 and 2-step `0x1D` deferred `PMULL.P8` reduction on ARM64 NEON.
- **Subfield-Collapsed Tower-LCH (`PhiLCH16` & `PhiLCH32`):** Collapses the top `8` stages of `GF(2^16)` and top `16` stages of `GF(2^32)` additive FFTs into cache-resident 1-byte `GF(2^8)` and 2-byte `GF(2^16)` butterflies, pairing wide-erasure recovery (`94,208+4,096`, `e = 1,056..2,048` up to **`95.3 GB/s`**) with **`256×` headroom past `65,536` to `16,777,216` (`2^24`) shards**.
- **Single-Pass Direct Kernels, Hoisted Updates & Native Odd-`S`:** Combines single-pass `R = 1, 2, 5, 7` GFNI & non-GFNI AVX-512 direct encoders, zero-spill 2-Vec/4-Vec AVX2 `VPSHUFB` tiles, and register-hoisted read-modify-write parity updates (`0 B` workspace for `R <= 64, U <= 4`), while handling arbitrary non-64B-multiple shard sizes down to field granularity (`1 / 2 / 4 B`) with zero wire padding.
- **Built-In Silent Bit-Rot Self-Healing (`2e + s <= R`):** Single-pass `verify`, read-only `locate`, and atomic Verify-Then-Commit `correct` heal `e` corrupted + `s` erased shards with **`0` extra parity bytes** and **`0` caller bytes mutated** on uncorrectable inputs.
- **Cache-Blocked 7-ISA Runtime Dispatch:** Auto-selects `AVX-512+GFNI`, `AVX2+GFNI`, `AVX-512`, `AVX2`, `SSSE3`, `ARM64/32 NEON`, or portable `Scalar` C++20 at runtime (`0` `SIGILL` risk, `0` hot-path heap allocations, 64 B non-temporal DRAM streaming, and canonical wire parity certified by [`tests/wire_vectors.json`](tests/wire_vectors.json)).

First-principles math & 7-ISA kernel internals: **[math.md](math.md)** · **[math_details.md](math_details.md)** · **[code_details.md](code_details.md)**.

---

## Quick Start

### Python (`pip install cheetah-rs`)

```python
import cheetah_rs as cheetah

# Native 1-byte granularity: arbitrary odd shard size (e.g., 923 B, zero padding)
codec = cheetah.Codec(k=16, r=6, shard_bytes=923)
assert codec.shard_granularity == 1

data = [bytearray((i * 37 + j) & 0xFF for j in range(923)) for i in range(16)]
parity = [bytearray(p) for p in codec.encode(data)]
assert codec.verify(data, parity)

# Incremental in-place parity update when shard 3 changes (O(R*S), 0 B workspace)
old_shard3 = bytes(data[3])
data[3][0] ^= 0x5A
codec.update_parity(3, old_shard3, data[3], parity)
assert codec.verify(data, parity)

# Corrupt 2 unknown shards + erase 2 known shards (2*2 + 2 = 6 <= R) and self-heal
bad_data, bad_par = [bytes(d) for d in data], [bytes(p) for p in parity]
bad_data[0], bad_par[0] = None, None
bad_data[5] = bytes([bad_data[5][0] ^ 0xFF]) + bad_data[5][1:]
bad_par[2]  = bytes([bad_par[2][0]  ^ 0x3C]) + bad_par[2][1:]

healed_data, healed_par, report = codec.correct(bad_data, bad_par, correct_parity=True)
assert healed_data == [bytes(d) for d in data]
```

### C++20 & CMake (`include/cheetah.hpp`)

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
ctest --test-dir build --output-on-failure
```

```cpp
#include "cheetah.hpp"

cheetah::Codec codec(/*K=*/16, /*R=*/6, /*S=*/923); // odd-S supported natively (granularity() == 1)
auto enc_ws = codec.make_workspace(923);
auto cor_ws = codec.make_correct_workspace(923);

codec.encode(923, orig, rec, enc_ws);                      // initial parity (0 heap allocations)
codec.update_parity(923, /*idx=*/3, old3, new3, rec);      // O(R*S) incremental update (0 B ws!)
orig[3] = new3;

orig[1] = nullptr;                                         // known erasure (s = 1)
orig[5][42] ^= 0xA5u;                                      // silent bit-rot (e = 1, 2e + s <= 6)

uint32_t bad[6];
auto rep = cheetah::make_error_report(bad, 6);
codec.correct(923, orig, rec, out_orig, out_rec, CHEETAH_CORRECT_ALL, &rep, cor_ws);
```

Zero-malloc **C11 ABI** (`include/cheetah.h`, `38` exports), `pkg-config` / `find_package(cheetah)`, **Rust**, **Go**, and **`cheetah` CLI**: **[docs/USAGE.md](docs/USAGE.md)** · **[examples/](examples/)**.

---

## Documentation

- **[docs/USAGE.md](docs/USAGE.md)** — C11, C++20, Python, Rust, Go, CMake/`pkg-config`, and CLI reference.
- **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** & **[docs/benchmark_tables.md](docs/benchmark_tables.md)** — Full 13-chart suite, `10+6` ISA-L shootout, incremental update & odd-`S` sweeps, and competitor comparisons.
- **[math.md](math.md)** & **[math_details.md](math_details.md)** — 5-minute mathematical overview plus full Subfield-Collapsed Tower-LCH and `2e + s <= R` proofs.
- **[code_details.md](code_details.md)** — 7-ISA SIMD kernels, cache/NT blocking, workspace layouts, and Code-to-Math map.
- **[proofs/tower_lch_shard_ec/](proofs/tower_lch_shard_ec/)** — Machine-checked 22-theorem Lean 4 + Mathlib formalization of Tower-LCH and Shard-EC (`Lean` + `nanoda` + `con-ron`).

## Credits

Cheetah builds on foundational work in binary-field additive FFTs and algebraic coding theory:
- **Lin, Chung, Han, Al-Naffouri, Chen, Tang, et al.** — Novel polynomial basis LCH-FFT and fast erasure decoding (`FOCS 2014`, `IEEE TIT 2016`, `IEEE TIT 2026`).
- **Cantor** (`1989`) and **Gao & Mateer** (`2010`) — Additive FFTs over binary extension fields.
- **Reed & Solomon** (`1960`), **Forney** (`1965`), **Berlekamp & Massey** (`1968–1969`), **Cantor & Zassenhaus** (`1981`), and **von zur Gathen & Gerhard** (`2013`) — Bounded-distance errors-and-erasures decoding and fast Half-GCD solvers.
- **Jeff Reid** (`Correspondence with Jeff Reid <jeffareid@jeffareid.net>`) — Direct `GF(2^8)` kernel optimization insights (`R = 1, 2, 5, 7` single-pass GFNI, zero-spill AVX2 tiling, and hoisted read-modify-write parity updates).
- **Christopher A. Taylor (`catid`)** — [Leopard-RS](https://github.com/catid/leopard) API heritage and reference benchmarks.

Full bibliographic citations and DOIs live in **[docs/math/08-references.md](docs/math/08-references.md)** (chapter index in **[math_details.md](math_details.md)**) and **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**.

## License

BSD-3-Clause — see **[License.md](License.md)**.
