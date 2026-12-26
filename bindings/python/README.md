# PurrFEC Cheetah Python Bindings (`purrfec-cheetah` 3.1.0)

Self-contained Python C11 PEP 3118 bindings (`cheetah_rs`) for **Cheetah** (`CHEETAH_2.0` / `CHEETAH_2.1`) MDS Reed-Solomon erasure coding, shard-level error correction (`Shard-EC`), and `O(R * S)` incremental parity updates with zero runtime third-party dependencies.

## Install

```bash
pip install purrfec-cheetah
```

## Quick Start

```python
import cheetah_rs

plan = cheetah_rs.Plan(k=4, r=2)
data = [bytes([i + 1]) * 1024 for i in range(4)]
parity = plan.encode(data)

erased = [False, True, False, True, False, False]
shards = [data[0], None, data[2], None, parity[0], parity[1]]
recovered = plan.recover(shards, erased, recover_all=True)
assert recovered[:4] == data and recovered[4:] == list(parity)
```

## Features

- **Direct zero-copy PEP 3118 buffers** (`bytes`, `bytearray`, `memoryview`, `mmap`, `AlignedBuffer`, `Scratch`, NumPy `ndarray`) at arbitrary 1-byte shard alignment and any shard size `S > 0` divisible by `plan.granularity` (`1` for `GF(2^8)`, `2` for `GF(2^16)`, `4` for `GF(2^32)`).
- **Immutable, lock-free `Plan` + shared `ThreadPool`**: share a single `Plan` across concurrent Python threads with GIL-released SIMD execution (`AVX-512+GFNI`, `AVX2+GFNI`, `AVX-512`, `AVX2`, `SSSE3`, `ARMv9 SVE2`, `ARMv8.2-A NEON+SHA3`, `ARMv8.0-A NEON`, `WebAssembly SIMD128`, `Scalar`) and share one `ThreadPool` across many geometries.
- **Unified `(shards, erased)` recovery and error correction**: `plan.recover`, `plan.recover_into`, `plan.locate`, `plan.correct`, `plan.correct_into` (including opt-in `CorrectFlags.COLLABORATIVE_IRS`), and unified `plan.update_parity`.
- **Self-contained sdist**: `setup.py` automatically bundles `CMakeLists.txt`, `cmake/`, `include/`, and `src/` into `_csrc/` and compiles `libcheetah` with per-TU SIMD ISA isolation during `pip install`.

See the [Cheetah repository](https://github.com/catid/cheetah) and [PurrFEC suite overview](https://purrfec.com) for benchmarks, wire specifications, and mathematical documentation.
