# Cheetah-RS Rust FFI Example

Self-contained Rust example calling the Cheetah-RS C11 API (`include/cheetah.h`)
with **zero external crate dependencies**. All build files (`Cargo.toml`, `build.rs`)
are localized inside `examples/rust/` and are completely optional for C/C++ builds.

## Build & Run

```bash
cd examples/rust
cargo run --release
cargo test --release
```

By default, `build.rs` invokes CMake to build `libcheetah.a` into Cargo's `OUT_DIR`.
To reuse an existing CMake build directory instead:

```bash
CHEETAH_LIB_DIR=/path/to/cheetah/build cargo run --release
```
