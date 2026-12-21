# `cheetah-ec` & `cheetah-sys` — Safe Rust Bindings for Cheetah-RS (`CHEETAH_2.0`)

Safe, zero-copy Rust bindings (`v3.0.0`, `27`-symbol `CHEETAH_2.0` ABI) for Cheetah-RS MDS Reed-Solomon erasure coding, shard-level error correction (`Shard-EC`), and incremental `O(R * S)` parity updates.

## Highlights

- **Immutable, Lock-Free `Plan` (`Send + Sync`)** with optional shared [`ThreadPool`] (`Arc<ThreadPool>`) across many plans and concurrent callers.
- **Arbitrary 1-byte aligned slices** and arbitrary `shard_bytes > 0` divisible by `plan.granularity()` (`1` for `GF(2^8)`, `2` for `GF(2^16)`, `4` for `GF(2^32)`).
- **Zero hot-path heap allocations** via reusable [`Scratch`], including borrowed `&[u32]` `Plan::locate` / `Plan::correct` reports and `Plan::locate_into`.
- **Unified `(shards, erased: &[bool])` surface** across `recover`, `locate`, `locate_into`, and `correct`, plus `Plan::verify -> Result<bool, Error>` and auto-sorting / duplicate-coalescing `Plan::update_parity`.

## Testing

```bash
cd bindings/rust
cargo test
cargo run --example codec
```
