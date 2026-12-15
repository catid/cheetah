# Cheetah-RS

**Reed–Solomon erasure coding & silent bit-rot self-healing from 2 to 16.7M shards — up to 1.80 TB/s repair, 1.41 TB/s scrub, and 539 GB/s encode.**

Cheetah reconstructs any `K` of `K + R` shards bit-for-bit and atomically locates + heals unknown corrupted shards (`2e + s <= R`) over the **exact same wire format (`0` extra parity bytes)**. Powered by Subfield-Collapsed Tower-LCH FFTs (`PhiLCH16` & `PhiLCH32`), it auto-dispatches across **7 CPU ISAs** (`AVX-512+GFNI`, `AVX2+GFNI`, `AVX-512`, `AVX2`, `SSSE3`, `ARM NEON`, `Scalar`) with **zero external dependencies**, **zero hot-path allocations**, and **bit-exact cross-platform parity** for C11, C++20, Python, Rust, and Go.

```bash
pip install cheetah-rs
```

---

## Benchmarks at a Glance

Measured on an idle **64-core AMD Ryzen Threadripper 9980X** (`AVX-512+GFNI`, verified goodput `K * S / t`):

| Workload | Cheetah (`64T`) | Headline |
| :--- | :--- | :--- |
| **Object Storage & Scrub (`10+4` .. `256+64`)** | **`539 GB/s` enc · `1,802 GB/s` repair** | **`1.80 TB/s`** 1-loss repair & **`1.41 TB/s`** (`1,410 GB/s`) `0`-WS scrub (`10+4 1 MiB`); **`11/11` cold-DRAM storage sweep** (`167 GB/s` peak `1T` on `16+4 1.4 KiB`, `137 GB/s` on `12+4 4 KiB`) |
| **Wide Storage (`384+128` .. `1,536+512`, `64 KiB`)** | **`340 GB/s` enc · `339 GB/s` dec** | **`3.8x–10.4x` faster encode** & **`1.7x–15.1x` faster max-loss decode** across `512–65,536` vs Leopard 2 GFNI (`693 GB/s` peak 4-loss on `192+64`) |
| **Archival & AI Checkpoints (`1–4 GiB`)** | **`55–101 GB/s` enc · `41–77 GB/s` dec** | **`6.1x–11.0x` faster encode** & **`6.0x–14.7x` faster decode** vs Leopard 2 GFNI (up to **`38.0x`** vs Leopard v1) |
| **Ultra-Wide MDS (`131K → 16.7M` shards)** | **`178 → 53 GB/s` 4-loss repair** | **`256x` past the `65,536` 16-bit RS ceiling** (`115 → 22 GB/s` `r=0.96` encode; **`156 GB/s`** on `16.7M+64`, `64 B`) |
| **Silent Bit-Rot Heal (`16.7M`, `64 GiB`)** | **`110 GB/s` enc · `78 GB/s` scrub · `74 GB/s` heal** | Locates & repairs silent shard corruption in-place (**`149 GB/s`** 1-loss repair) with **`0` extra parity bytes** |

| 64-Core Large-Stripe Scaling vs Leopard 2 | Full-Range Scaling (`16` to `16.7M` Shards) |
| :---: | :---: |
| ![64-Core Large-Code Encode & Max-Data Erasure Decode](docs/charts/headline_large_mt_a_enc_dec.png) | ![Cheetah Full-Range Scaling from 16 to 16.7M Shards](docs/charts/cheetah_full_range_16m.png) |

![Cheetah Shard-Level Error Detection & Self-Healing Throughput](docs/charts/cheetah_shard_ec.png)

Full 11-chart suite, methodology, single-core & non-GFNI portability tables, and small-stripe regimes where Leopard 2 or Intel ISA-L leads: **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** · **[docs/benchmark_tables.md](docs/benchmark_tables.md)**.

---

## Why Cheetah Is Fast

- **Subfield-Collapsed Tower-LCH (`PhiLCH16` & `PhiLCH32`):** Collapses the top `8` stages of `GF(2^16)` and top `16` stages of `GF(2^32)` additive FFTs into cache-resident 1-byte `GF(2^8)` and 2-byte `GF(2^16)` butterflies — slashing `1–4 GiB` DRAM traffic and scaling **`256x` past `65,536` to `16,777,216` (`2^24`) shards**.
- **Built-In Silent Bit-Rot Self-Healing (`2e + s <= R`):** Single-pass `verify`, read-only `locate`, and atomic Verify-Then-Commit `correct` heal `e` corrupted + `s` erased shards with **`0` extra parity bytes** and **`0` caller bytes mutated** on uncorrectable inputs.
- **Cache-Blocked 7-ISA Runtime Dispatch:** Auto-selects `AVX-512+GFNI` (512-bit ZMM), `AVX2+GFNI`, `AVX-512`, `AVX2`, `SSSE3`, `ARM64/32 NEON`, or portable `Scalar` C++20 at runtime (`0` `SIGILL` risk, `0` hot-path heap allocations, 64 B non-temporal DRAM streaming).
- **Frozen Pure-`(K, R)` Wire Format:** Bit-for-bit identical output across every CPU architecture, ISA, thread count, and language binding, certified against [`tests/wire_vectors.json`](tests/wire_vectors.json).

First-principles math & 7-ISA kernel internals: **[math.md](math.md)** · **[math_details.md](math_details.md)** · **[code_details.md](code_details.md)**.

---

## Quick Start

### Python (`pip install cheetah-rs`)

```python
import cheetah_rs as cheetah

codec = cheetah.Codec(k=16, r=6, shard_bytes=4096)
data, orig_len = cheetah.split_bytes(b"hello world " * 4000, k=16)
parity = codec.encode(data)
assert codec.verify(data, parity)

# Corrupt 2 shards + erase 2 shards (2*2 + 2 = 6 <= R) and atomically self-heal
bad_data, bad_par = list(data), list(parity)
bad_data[0], bad_par[0] = None, None
bad_data[3] = bytes([bad_data[3][0] ^ 0xFF]) + bad_data[3][1:]
bad_par[2]  = bytes([bad_par[2][0]  ^ 0x5A]) + bad_par[2][1:]

healed_data, healed_par, report = codec.correct(bad_data, bad_par, correct_parity=True)
assert cheetah.join_bytes(healed_data, orig_len) == b"hello world " * 4000
```

### C++20 & CMake (`include/cheetah.hpp`)

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
ctest --test-dir build --output-on-failure
```

```cpp
#include "cheetah.hpp"

cheetah::Codec codec(/*K=*/16, /*R=*/6, /*S=*/4096);
auto enc_ws = codec.make_workspace(4096);
auto cor_ws = codec.make_correct_workspace(4096);

codec.encode(4096, orig, rec, enc_ws);              // 0 heap allocations
orig[1] = nullptr;                                  // known erasure (s = 1)
orig[3][42] ^= 0xA5u;                               // silent bit-rot (e = 1, 2e + s <= 6)

uint32_t bad[6];
auto rep = cheetah::make_error_report(bad, 6);
codec.correct(4096, orig, rec, out_orig, out_rec, CHEETAH_CORRECT_ALL, &rep, cor_ws);
```

Zero-malloc **C11 ABI** (`include/cheetah.h`, `33` exports), `pkg-config` / `find_package(cheetah)`, **Rust**, **Go**, and **`cheetah` CLI**: **[docs/USAGE.md](docs/USAGE.md)** · **[examples/](examples/)**.

---

## Documentation

- **[docs/USAGE.md](docs/USAGE.md)** — C11, C++20, Python, Rust, Go, CMake/`pkg-config`, and CLI reference.
- **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** & **[docs/benchmark_tables.md](docs/benchmark_tables.md)** — Full 11-chart suite, methodology, portability sweeps, and competitor comparisons.
- **[math.md](math.md)** & **[math_details.md](math_details.md)** — 5-minute mathematical overview plus full Subfield-Collapsed Tower-LCH and `2e + s <= R` proofs.
- **[code_details.md](code_details.md)** — 7-ISA SIMD kernels, cache/NT blocking, workspace layouts, and Code-to-Math map.
- **[proofs/tower_lch_shard_ec/](proofs/tower_lch_shard_ec/)** — Machine-checked 21-theorem Lean 4 + Mathlib formalization of Tower-LCH and Shard-EC (`Lean` + `nanoda` + `con-ron`), also published at root on orphan branch [`palomar/tower-lch-shard-ec`](https://github.com/catid/cheetah/tree/palomar/tower-lch-shard-ec) for Palomar Registry submission.

## Credits

Cheetah builds on foundational work in binary-field additive FFTs and algebraic coding theory:
- **Lin, Chung, Han, Al-Naffouri, Chen, Tang, et al.** — Novel polynomial basis LCH-FFT and fast erasure decoding (`FOCS 2014`, `IEEE TIT 2016`, `IEEE TIT 2026`).
- **Cantor** (`1989`) and **Gao & Mateer** (`2010`) — Additive FFTs over binary extension fields.
- **Reed & Solomon** (`1960`), **Forney** (`1965`), **Berlekamp & Massey** (`1968–1969`), **Cantor & Zassenhaus** (`1981`), and **von zur Gathen & Gerhard** (`2013`) — Bounded-distance errors-and-erasures decoding and fast Half-GCD solvers.
- **Christopher A. Taylor (`catid`)** — [Leopard-RS](https://github.com/catid/leopard) API heritage and reference benchmarks.

Full bibliographic citations and DOIs live in **[docs/math/08-references.md](docs/math/08-references.md)** (chapter index in **[math_details.md](math_details.md)**) and **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**.

## License

BSD-3-Clause — see **[License.md](License.md)**.
