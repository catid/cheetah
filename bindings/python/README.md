# Cheetah-RS Python Bindings (`cheetah-rs` 3.0.0 — `CHEETAH_2.0`)

Self-contained Python C11 PEP 3118 bindings for **Cheetah** MDS Reed-Solomon erasure coding,
shard-level error correction (`Shard-EC`), and auto-sorting/coalescing incremental parity updates
(zero runtime third-party dependencies).

## Features

- **Direct zero-copy PEP 3118 buffers** (`bytes`, `bytearray`, `memoryview`, `mmap`, `AlignedBuffer`, `Scratch`, NumPy `ndarray`) at arbitrary 1-byte shard alignment and any shard size `S > 0` divisible by `plan.granularity` (`1` for `GF(2^8)`, `2` for `GF(2^16)`, `4` for `GF(2^32)`).
- **Immutable, lock-free `Plan` + shared `ThreadPool`**: share a single `Plan` across concurrent Python threads with GIL-released SIMD execution (`AVX-512+GFNI`, `AVX2+GFNI`, `AVX-512`, `AVX2`, `SSSE3`, `ARMv9 SVE2`, `ARMv8.2-A NEON+SHA3`, `ARMv8.0-A NEON`, `WebAssembly SIMD128`, `Scalar`) and share one `ThreadPool` across many geometries.
- **Unified `(shards, erased)` recovery & error correction**: `plan.recover`, `plan.recover_into`, `plan.locate`, `plan.correct`, `plan.correct_into` (including opt-in `CorrectFlags.COLLABORATIVE_IRS`), and unified `plan.update_parity`.
- **Self-contained sdist**: `setup.py` automatically stages `CMakeLists.txt`, `cmake/`, `include/`, and `src/` into `_csrc/` during sdist creation.

## Build, Test & Run Demos

```bash
cd bindings/python
pip install .
pytest -v
python3 examples/codec.py
python3 examples/file_protect.py demo
```
