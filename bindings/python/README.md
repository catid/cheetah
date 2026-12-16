# Cheetah-RS Python Bindings (`cheetah-rs`)

Self-contained Python C11 PEP 3118 bindings for **Cheetah-RS** MDS Reed-Solomon erasure coding,
shard-level error correction (`Shard-EC`), and incremental `O(R * S)` parity updates
(`CHEETAH_1.0` + `CHEETAH_1.1`, zero runtime third-party dependencies).

## Features

- **Direct zero-copy PEP 3118 buffers** (`bytes`, `bytearray`, `memoryview`, `mmap`, `AlignedBuffer`, NumPy `ndarray`) at arbitrary 1-byte alignment and any shard size `S > 0` divisible by `codec.shard_granularity` (`1` for `GF(2^8)`, `2` for `GF(2^16)`, `4` for `GF(2^32)`).
- **GIL-released native SIMD execution** across AVX-512+GFNI, AVX2+GFNI, AVX-512, AVX2, SSSE3, ARMv8.0-A NEON, and Scalar backends with bit-exact wire output.
- **Incremental `O(R * S)` parity updates**: `Codec.update_parity`, `Codec.update_parity_delta`, and fused `Codec.update_parity_batch`.
- **Self-contained sdist**: `setup.py` automatically stages `CMakeLists.txt`, `cmake/`, `include/`, and `src/` into `_csrc/` during sdist creation so source installs work cleanly outside a git checkout.

## Build, Test & Run Demos

```bash
cd bindings/python
pip install .
pytest -v
python3 examples/codec.py
python3 examples/file_protect.py demo
```
