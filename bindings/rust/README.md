# `purrfec-cheetah` & `purrfec-cheetah-sys` — Safe Rust Bindings for Cheetah-RS (`CHEETAH_2.0`)

Safe, zero-copy Rust bindings (`v3.1.0`, `CHEETAH_2.0` / `CHEETAH_2.1` ABI) for [Cheetah-RS](https://github.com/catid/cheetah) MDS Reed-Solomon erasure coding, shard-level error correction (`Shard-EC`), and incremental `O(R * S)` parity updates.

## Quick Start

```toml
[dependencies]
purrfec-cheetah = "3.1"
```

```rust,no_run
use purrfec_cheetah::{Plan, Scratch};
```

## Highlights

- **Self-contained zero-CMake build:** Compiles bundled C++20 sources with strict per-TU SIMD isolation (`SSSE3`, `AVX2`, `AVX2+GFNI`, `AVX-512`, `AVX-512+GFNI`, `NEON`, `NEON+PMULL`, `NEON+SHA3`, `SVE2`, `WASM SIMD128`).
- **Immutable, Lock-Free `Plan` (`Send + Sync`)** with optional shared `ThreadPool` (`Arc<ThreadPool>`) across concurrent callers.
- **Arbitrary 1-byte aligned slices** and arbitrary `shard_bytes > 0` divisible by `plan.granularity()` (`1` for `GF(2^8)`, `2` for `GF(2^16)`, `4` for `GF(2^32)`).
- **Zero hot-path heap allocations** via reusable `Scratch`, including borrowed `&[u32]` `Plan::locate` / `Plan::correct` reports and auto-sorting `Plan::update_parity`.
