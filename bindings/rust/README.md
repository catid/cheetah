# Cheetah-RS Rust Bindings (`cheetah-sys` & `cheetah-ec`)

Self-contained Rust workspace wrapping Cheetah:

- **`cheetah-sys`**: Zero-CMake `cc` build compiling all C++20 translation units across strictly ISA-isolated groups (`-O3`, `-fno-lto`). Enable `--features system-cheetah` to link an externally built `libcheetah` instead.
- **`cheetah-ec`**: Safe, zero-copy Rust API (`Plan`, `Scratch`, `AlignedBuf`, `ParityUpdate`) with arbitrary 1-byte shard alignment, odd shard sizes (`S % plan.granularity() == 0`), `Shard-EC` error correction, incremental `O(R * S)` parity updates, and drop-in `cheetah_ec::compat::ShredCoder`.

## Build, Test & Run Demo

```bash
cd bindings/rust
cargo test --workspace --release
cargo run --release --example codec
```
