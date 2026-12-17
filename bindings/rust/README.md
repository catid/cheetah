# Cheetah-RS Rust Bindings (`cheetah-sys` & `cheetah-ec`)

Self-contained Rust workspace wrapping Cheetah-RS (`CHEETAH_1.0` + `CHEETAH_1.1`, 38 C11 ABI symbols):

- **`cheetah-sys`**: Zero-CMake `cc` build compiling all 28 C++20 translation units across 9 strictly ISA-isolated groups (`-O3`, `-fno-lto`, emitting `OUT_DIR/cheetah_objects.tsv` for `tests/audit_isa.py --object-map`). Enable `--features system-cheetah` to link an externally built `libcheetah` instead.
- **`cheetah-ec`**: Safe, zero-copy Rust API (`Plan`, `Scratch`, `AlignedBuf`, `ParityUpdate`) with arbitrary 1-byte shard alignment, odd shard sizes (`S % plan.granularity() == 0`), `Shard-EC` error correction, incremental `O(R * S)` parity updates, and drop-in `cheetah_ec::compat::ShredCoder`.

## Build, Test & Run Demo

```bash
cd bindings/rust
cargo test --workspace --release
cargo run --release --example codec
```

## Audit Per-TU ISA Isolation

```bash
TSV="$(find target/release/build -name cheetah_objects.tsv | head -n 1)"
python3 ../../tests/audit_isa.py --object-map "${TSV}" -v
```
