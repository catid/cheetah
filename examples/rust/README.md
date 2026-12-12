# Cheetah-RS Rust Bindings & Example (`cheetah_rs`)

Safe, zero-dependency Rust crate (`src/lib.rs`) and demo binary (`src/main.rs`) wrapping
the Cheetah-RS C11 ABI (`include/cheetah.h`). Requires Rust `1.75.0+` (MSRV) and zero
external Cargo crates.

## Crate Layout

- `src/lib.rs`: Reusable safe library crate (`cheetah_rs`) exposing `Plan` (`Send + Sync`),
  `AlignedBuf`, `Options`, `Engine`, `CpuIsa` (including `CpuIsa::Avx512 = 7`),
  `CorrectMode`, `ErrorReport`, and `Error`, plus unit tests and doc-tests.
- `src/main.rs`: End-to-end demo binary exercising encode, verify, decode, locate, and
  atomic errors-and-erasures correction.
- `build.rs`: Links `libcheetah` via `CHEETAH_LIB_DIR` or an automatic CMake Release
  build with cross-target toolchain/runtime validation (`HOST` vs `TARGET`, `CARGO_CFG_TARGET_OS`,
  and `CARGO_CFG_TARGET_ENV`).

## Build & Test

```bash
cd examples/rust
cargo run --release
cargo test --release
```

To reuse an existing CMake build directory instead of building inside Cargo's `OUT_DIR`:

```bash
CHEETAH_LIB_DIR=/path/to/cheetah/build cargo test --release
```

When cross-compiling (`HOST != TARGET`), provide either a prebuilt target archive via
`CHEETAH_LIB_DIR` or a target toolchain file via `CMAKE_TOOLCHAIN_FILE`.
