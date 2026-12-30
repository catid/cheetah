# Cheetah for Rust

A `4+2` stripe has four data shards and two parity shards. You can keep the six buffers in an ordinary array, split it at index four for encoding and pass the whole array back for recovery. The [runnable Rust example](cheetah-ec/README.md) does this with six bytes.

## Which crate should I use?

| Cargo package | Use it for | Source |
|---|---|---|
| [`purrfec-cheetah`](cheetah-ec/README.md) | Safe slice operations, owned plans, reusable scratch and error reports | [`cheetah-ec`](cheetah-ec/src/lib.rs) |
| [`purrfec-cheetah-sys`](cheetah-sys/README.md) | Raw declarations for all 30 functions in the C ABI | [`cheetah-sys`](cheetah-sys/src/lib.rs) |

For an application, run `cargo add purrfec-cheetah` and import `purrfec_cheetah`. The safe crate depends on the raw one. Its [`compat::ShredCoder`](cheetah-ec/src/compat.rs) adapter also accepts a single slice containing data and parity, with methods for reconstructing missing `Option<Vec<u8>>` entries.

## How do I run the checkout?

From the repository root, use Cargo and a C++20 compiler. The default build uses the `cc` crate to compile the native library, with separate compiler flags for each group of SIMD kernels. It needs no CMake installation.

```sh
cd bindings/rust
cargo test --workspace
cargo run --example codec
```

The [demo](cheetah-ec/examples/codec.rs) encodes and recovers `32+32` shards of 923 bytes each, a Solana Agave payload size. It also changes parity on a `16+6` stripe, finds two corrupt shards and exercises the larger fields at `300+20` and `65,537+4`. Matching payload sizes alone does not establish wire compatibility. Check the [engine and layout](../../codec_details.md).

## How do I link a library I already built?

Enable `system-cheetah` to skip bundled compilation. The [search order](cheetah-sys/build_env_guard.rs) is `CHEETAH_LIB_DIR`, an existing library in the native source tree's `build/`, `pkg-config` for `cheetah`, then the system linker paths. Supply a directory containing the library itself. Make sure a shared library is also visible to the runtime loader.

For example, with an installation under `/opt/cheetah` on Linux, run these commands in `bindings/rust`.

```sh
export CHEETAH_LIB_DIR=/opt/cheetah/lib
cargo test --workspace --features system-cheetah
cargo run --features system-cheetah --example codec
```

<details>
<summary>Where do the native sources come from?</summary>

The [build script](cheetah-sys/build.rs) looks first under `cheetah-sys/_csrc`. In a checkout it can also use the repository's `include/` and `src/` directories. A standalone source package needs the bundled copy.

When preparing a package, [`stage_csrc.sh`](stage_csrc.sh) refreshes `_csrc` and copies the license into both crates. A staged copy takes priority, so refresh it after changing native code.

</details>

[Core API](../../docs/USAGE.md) · [Scalar algorithms](../../codec_details.md) · [SIMD and thread selection](../../simd_details.md)
