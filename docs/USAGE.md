# Cheetah-RS — Build, API, Language Bindings & CLI Guide (`v2.1+ (Unreleased)`)

> **Navigation:** [Overview](../README.md) · [Curated Benchmark Tables](benchmark_tables.md) · [Math in 5 Minutes](../math.md) · [Full Proofs](../math_details.md) · [Implementation & 7-ISA SIMD Details](../code_details.md) · [Security](../SECURITY.md) · [Changelog](../CHANGELOG.md)

Complete build, C11/C++20 API, Python (`cheetah-rs`), Rust, Go, CLI, and wire-format/fuzzing verification reference for Cheetah-RS.

### Contents

- [Capabilities & Feature Summary](#capabilities--feature-summary)
- [Build & Integration](#build--integration)
- [Python Package (`cheetah-rs`) & Cross-Language Examples](#python-package-cheetah-rs--cross-language-examples)
- [Quickstart: Encode & Decode (C++20 & C11)](#quickstart-encode--decode-c20--c11)
- [Quickstart: Verify, Locate & Self-Heal (C++20 & C11)](#quickstart-verify-locate--self-heal-c20--c11)
- [API Summary & Contract (`v2.1+ (Unreleased)`)](#api-summary--contract-v21-unreleased)
- [Command-Line Tool & Linux Releases](#command-line-tool--linux-releases)
- [Verification, Fuzzing & Wire-Format Certification](#verification-fuzzing--wire-format-certification)

---

## Capabilities & Feature Summary

- **Full `N = 1 .. 16,777,216 (2^24)` exact MDS coverage**: spans small packet/QUIC FEC, distributed object storage, multi-gigabyte archival stripes, and ultra-wide `131K..16.7M` stripes — exceeding the traditional 16-bit Reed–Solomon `65,536`-shard ceiling by **256×** behind one unified API.
- **Shard-level error detection & atomic self-healing (`0` wire-format changes)**: `cheetah_plan_verify`, `cheetah_plan_locate`, and `cheetah_plan_correct` detect silent bit-rot and heal `e` corrupted + `s` erased shards (`2e + s <= R`) across **every Cheetah engine (`AUTO`, `DIRECT`, `GF256_LCH`, `TOWER_LCH`) up to `16.7M` shards** on all **7 CPU ISAs** (`0 B` verify workspace on Direct `GF(2^8)`, Direct `GF(2^16)` with `K <= 1024`, `PortableDirect*`, & RAID-5; Tier-0.5 scaled-Cauchy `e = 1` ratio inversion; Tier-0.75 narrow-prefix multi-row `e <= 4` discovery; Adaptive Prefix-BM + Tier 1.75 Prefix-HGCD + unit-constant `(1+zA)(1+zB)` gamma tree; incremental residual discovery & monotonic verified-prefix retention across retries; **closed-form characteristic-2 degree-3/4 solvers, deterministic Coordinate-Bit Subspace-GCD / `GF(2^32)/GF(2^16)` Subfield-GCD root finders, & transposed spectral `U^T` Forney evaluation** at `+0 B` workspace sustaining **`204.0 GB/s`** verify / **`70.8 GB/s`** 1-error correct on `192+64 @ 4 KiB (8T)`, **`43.1 GB/s`** at exact full-radius `e = R/2 = 256` on `1,024+512 @ 64 KiB (63T)`, and **`22.3 GB/s`** `1T` non-GFNI `AVX2` correct on `10+4 @ 64 KiB`; and strict preflighted Verify-Then-Commit atomicity with pre-commit writable overlap validation and `0` shard/recovery bytes mutated on failure).
- **CPU-agnostic fast algorithms**: combines Direct Cauchy / RAID-5 / RAID-6 fastpaths (`N <= 65,536`, over standard primitive RS `GF(2^8)` `0x11D` with generator `0x02`, unit-row-0 low-erasure fastpaths, and `O(e^2)` Schechter–Cauchy inversion), Native `GF(2^8)` Pruned LCH-FFT (`N <= 256`, with fused ingress/egress kernels, 64 B NT bursts at `N * S >= L3`, and 1-pass streaming barycentric repair for up to `12` losses), Subfield-Collapsed Quadratic Tower-LCH (`PhiLCH16`, `N <= 65,536`, with unified reduced-quotient locator, pure-`GF(2^8)` deferred-shear high-rate encode & cropped shifted bulk IFFT cutting High-Rate small-loss recovery to `O(K(1 + log q))`, 4-branch coset-partitioned locator with Tang–Han–Chen polynomial bridge, strict-L3 64 B NT bursts, 1-pass streaming barycentric repair for up to `16` losses, and spillover-aware Block-0 high-rate encoding), and Double-Subfield-Collapsed Quartic Tower-LCH (`PhiLCH32`, `N <= 16,777,216`, with pure-`GF(2^8)` deferred-shear encode/cropped IFFT, tower-native 7-point Toom-2.5 `GF(2^32)` `PreparedRepairPlan` kernels, wide `q = 2048` transposed product-tree `U^T` inverse Cauchy sustaining up to **`91.0 GB/s`** on `94,208+4,096` `e = 1,056..2,048`, subfield-factored `GF(2^32)` residual recovery using `6` vs `9` byte multiplies/4B on `p < 65,536`, cooperative multi-stage strided L2 staging tiles, and direct 128 B / staged NT egress). See [math.md](../math.md), [math_details.md](../math_details.md), and [code_details.md](../code_details.md).
- **Runs on every CPU with 7-ISA runtime dispatch & zero 128b/256b regression**: x86-64 (**`AVX-512+GFNI`** 512-bit ZMM using `VGF2P8AFFINEQB` planar `0x11D` multiplies, self-inverse Pascal involution `0xFFAACC88F0A0C080` for dynamic GFNI operations, 32 ZMMs, `VPTERNLOGD`, and 64 B `VMOVNTDQ` in 5 isolated leaf TUs; untouched **`AVX2+GFNI`** 256-bit VEX with 0 EVEX; **plain 512-bit `AVX-512` (`CHEETAH_ISA_AVX512 = 7`, non-GFNI)** split-nibble ZMM leaves delivering up to **`2.10×`** over `AVX2` across the `1T` ISA sweep; register-fused Radix-4 **`AVX2`** without GFNI; **`SSSE3`**), ARM64 (`NEON` with baseline ARMv8.0-A `PMULL.P8` deferred `0x1D` (`0x11D`) reduction + guarded ARMv8.2-SHA3 `EOR3` + `PMULL.8H` `GF(2^16)` matmul validated across `ARMv8.0-A`, `neoverse-v2`, and `apple-m3`), ARM32 (`NEON` `vtbl2_u8` LUT path), and portable `Scalar` C++20 (RISC-V, PowerPC, s390x, LoongArch, WebAssembly, or any C++20 target).
- **100% pure-`(K, R)` bit-exact cross-ISA wire format**: every engine policy — **including `CHEETAH_ENGINE_AUTO`** and every explicit engine (`DIRECT`, `GF256_LCH`, `TOWER_LCH`) — selects a frozen canonical `0x11D` wire descriptor strictly from `(K, R)` and the selected `CheetahEngine` alone. Any two peers using the same `CheetahEngine` policy decode bit-for-bit identically across all **7 ISAs** (`AVX-512+GFNI`, `AVX2+GFNI`, `AVX-512`, `AVX2`, `SSSE3`, `NEON`, `Scalar`), thread counts (`1T`, `MT`, or `num_threads=0`), and buffer sizes — verified by 11 frozen canonical `0x11D` golden wire vectors ([`tests/wire_vectors.json`](../tests/wire_vectors.json)) across C++, Python, Rust, and Go.
- **Zero dynamic heap allocations on hot paths**: reusable `CheetahPlan` + caller-owned 64-byte aligned workspace.
- **Thread-safe & affinity-aware**: concurrent calls on a shared `const CheetahPlan*` (lock-free at `1T`) plus live `sched_getaffinity`-filtered, CCD-aware multi-threading (`num_threads > 1` or `0` for hardware auto-tuning).
- **Clean C11, C++20, Python (`cheetah-rs`), plus Rust & Go bindings/examples**: Leopard-style one-shot C functions (`cheetah_encode` / `cheetah_decode`), reusable Plan API (`cheetah_plan_*`, **`38/38`** `CHEETAH_EXPORT` symbols, fixed-width 32-bit `-fshort-enums`-safe enums with `sizeof(CheetahOptions) == 20 B`), header-only RAII C++20 wrapper (`include/cheetah.hpp`), zero-dependency C11 Python package (`import cheetah_rs` with GIL release, `AlignedBuffer` PEP 3118 zero-copy / NumPy / `mmap` interop), self-contained Rust (`cheetah_rs` crate) & Go (`examples/go/cheetah`) FFI packages under [`examples/`](../examples/), and relocatable `find_package(cheetah CONFIG)` + `pkg-config` (`cheetah.pc`) consumer packaging.
- **Permissive BSD-3-Clause license** with zero external library dependencies.

---

## Build & Integration

### Requirements

- CMake >= 3.20 and a C++20 compiler (GCC 11+, Clang 15+, Apple Clang 15+, or MSVC 2022)
- Any supported CPU architecture (x86-64, ARM64, ARM32, RISC-V, PowerPC, etc.)

### Build, Test, and Run Examples

```bash
cmake -S . -B build_cheetah -DCMAKE_BUILD_TYPE=Release
cmake --build build_cheetah -j
ctest --test-dir build_cheetah --output-on-failure

./build_cheetah/cheetah_basic_c_api
./build_cheetah/cheetah_cpp_example
./build_cheetah/cheetah_multithreaded_example
```

### Integrating via CMake or `pkg-config`

```cmake
# Subdirectory or installed package (find_package(cheetah CONFIG REQUIRED)):
add_subdirectory(cheetah)
target_link_libraries(your_target PRIVATE cheetah::cheetah)
```

Installing via `cmake --install build_cheetah --prefix /your/prefix` installs a relocatable `cheetahConfig.cmake` (`find_package(cheetah CONFIG REQUIRED)`) and a relocatable `pkg-config` manifest (`cheetah.pc`):

```bash
cc app.c $(pkg-config --cflags --libs --static cheetah) -o app
```

Downstream targets only include `cheetah.h` or `cheetah.hpp` and do **not** require special CPU architecture or SIMD compiler flags.

---

## Python Package (`cheetah-rs`) & Cross-Language Examples

### Python (`pip install cheetah-rs`)

```bash
pip install cheetah-rs   # Python 3.9–3.13 (zero external dependencies)
```

Cheetah ships a zero-dependency C11 CPython extension (`python/cheetah_rs/`) that releases the GIL around every C codec call, provides 64-byte aligned PEP 3118 buffers (`AlignedBuffer`) for zero-copy interop with `memoryview`, `mmap`, and NumPy (with transparent staging fallback for unaligned buffers and `O(M log M)` write-overlap validation), and exposes the full `encode`/`decode`/`verify`/`locate`/`correct` API:

```python
import cheetah_rs as cheetah

codec = cheetah.Codec(k=16, r=6, shard_bytes=4096)
data, orig_len = cheetah.split_bytes(b"hello world " * 4000, k=16)
parity = codec.encode(data)
assert codec.verify(data, parity)

# Corrupt 2 shards + erase 2 shards (2*2 + 2 = 6 <= R) and atomically self-heal
bad_data, bad_par = list(data), list(parity)
bad_data[0] = None
bad_par[0] = None
bad_data[3] = bytes([bad_data[3][0] ^ 0xFF]) + bad_data[3][1:]
bad_par[2]  = bytes([bad_par[2][0]  ^ 0x5A]) + bad_par[2][1:]

healed_data, healed_par, report = codec.correct(bad_data, bad_par, correct_parity=True)
assert report.error_indices == (3, 18) and report.num_erasures == 2
assert cheetah.join_bytes(healed_data, orig_len) == b"hello world " * 4000
```

Build from source locally with `pip install ./bindings/python` (requires CMake >= 3.20 and a C++20 compiler) and run tests with `pytest bindings/python/tests`.

### Self-Contained Examples & Frozen Golden Wire Vectors

All cross-language bindings and examples are optional and localized inside [`bindings/`](../bindings/) and [`examples/`](../examples/):

- **Python:** [`bindings/python/examples/file_protect.py`](../bindings/python/examples/file_protect.py) ([README](../bindings/python/README.md)) — end-to-end demo (incl. zero-copy `AlignedBuffer` throughput snippet) and atomic file `encode`/`verify`/`heal` CLI, certified across Python `3.9`, `3.12`, and `3.13`.
- **Rust (zero external crates):** [`bindings/rust/`](../bindings/rust/README.md) — reusable `cheetah-ec` / `cheetah-sys` safe FFI workspace + demo binary around `include/cheetah.h` (`cargo run --release`, `cargo test --release` verifying all 11 frozen golden wire vectors and all 7 ISAs incl. `CHEETAH_ISA_AVX512 = 7`).
- **Go (zero external modules, `cgocheck=2` safe):** [`bindings/go/`](../bindings/go/README.md) — reusable `bindings/go/cheetah` cgo package with C-heap pointer arrays, native Go fuzz targets (`FuzzCheetahRoundTrip`, `FuzzCheetahCorrect`), and full frozen golden wire vector tests (`go run .`, `go test ./...`).
- **C11 / C++20:** [`examples/basic_c_api.cpp`](../examples/basic_c_api.cpp), [`examples/cpp_example.cpp`](../examples/cpp_example.cpp), and [`examples/multithreaded_example.cpp`](../examples/multithreaded_example.cpp).
- **Frozen Canonical `0x11D` Golden Wire Vectors:** [`tests/wire_vectors.json`](../tests/wire_vectors.json) pins 11 canonical `(K, R, S)` test vectors spanning Direct `GF(2^8)`/`GF(2^16)`, `GF256_LCH`, `PhiLCH16`, `AUTO`, and `PhiLCH32` (`65,537+4`), cross-verified across C++, Python, Rust, Go, CLI, and all 7 CPU ISAs.

---

## Quickstart: Encode & Decode (C++20 & C11)

### C++20 (`include/cheetah.hpp`)

```cpp
#include "cheetah.hpp"
#include <cstring>
#include <vector>

int main() {
    const uint32_t K = 1024, R = 256;
    const size_t S = 4096;  // Multiple of 64 bytes

    cheetah::Codec codec(K, R, S);
    cheetah::Workspace ws = codec.make_workspace(S);

    cheetah::AlignedBuffer orig_slab(size_t(K) * S);
    cheetah::AlignedBuffer rec_slab(size_t(R) * S);
    cheetah::AlignedBuffer out_slab(size_t(K) * S);

    for (size_t i = 0; i < orig_slab.size(); ++i) {
        orig_slab.data()[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
    }

    std::vector<const uint8_t*> orig(K), dec_orig(K), dec_rec(R);
    std::vector<uint8_t*> rec(R), out(K);
    for (uint32_t i = 0; i < K; ++i) {
        orig[i] = dec_orig[i] = orig_slab.data() + size_t(i) * S;
        out[i]  = out_slab.data() + size_t(i) * S;
    }
    for (uint32_t r = 0; r < R; ++r) {
        rec[r] = rec_slab.data() + size_t(r) * S;
        dec_rec[r] = rec[r];
    }

    // 1. Encode (zero heap allocations)
    codec.encode(S, orig, rec, ws);

    // 2. Drop up to R shards (mark lost slots as nullptr)
    for (uint32_t i = 0; i < 200; ++i) dec_orig[i * 5] = nullptr;
    for (uint32_t r = 0; r < 56;  ++r) dec_rec[r * 4]  = nullptr;

    // 3. Recover all lost original shards (zero heap allocations)
    codec.decode(S, dec_orig, dec_rec, out, ws);
}
```

### C11 One-Shot API (`include/cheetah.h`)

```c
#include "cheetah.h"

cheetah_init();

size_t ws_bytes = cheetah_workspace_bytes(K, R, S, NULL);
void* workspace = cheetah_alloc_aligned(ws_bytes);

/* Encode K original shards into R recovery shards (all pointers 64B-aligned, S % 64 == 0). */
cheetah_encode(S, K, R, orig_ptrs, rec_ptrs, workspace, ws_bytes);

/* Mark lost shards as NULL; supply writable 64B-aligned buffers in recovered_ptrs for lost originals. */
cheetah_decode(S, K, R, dec_orig_ptrs, dec_rec_ptrs, recovered_ptrs, workspace, ws_bytes);

cheetah_free_aligned(workspace);
```

---

## Quickstart: Verify, Locate & Self-Heal (C++20 & C11)

### C++20 Shard-EC (`include/cheetah.hpp`)

```cpp
#include "cheetah.hpp"
#include <vector>

int main() {
    const uint32_t K = 16, R = 6;
    const size_t S = 4096;

    cheetah::Codec codec(K, R, S);
    cheetah::Workspace enc_ws = codec.make_workspace(S);
    cheetah::Workspace ver_ws = codec.make_verify_workspace(S);
    cheetah::Workspace cor_ws = codec.make_correct_workspace(S);

    cheetah::AlignedBuffer orig_slab(size_t(K) * S);
    cheetah::AlignedBuffer rec_slab(size_t(R) * S);
    cheetah::AlignedBuffer out_orig_slab(size_t(K) * S);
    cheetah::AlignedBuffer out_rec_slab(size_t(R) * S);

    for (size_t i = 0; i < orig_slab.size(); ++i) {
        orig_slab.data()[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
    }

    std::vector<uint8_t*> orig(K), rec(R), out_orig(K), out_rec(R);
    for (uint32_t i = 0; i < K; ++i) {
        orig[i] = orig_slab.data() + size_t(i) * S;
        out_orig[i] = out_orig_slab.data() + size_t(i) * S;
    }
    for (uint32_t r = 0; r < R; ++r) {
        rec[r] = rec_slab.data() + size_t(r) * S;
        out_rec[r] = out_rec_slab.data() + size_t(r) * S;
    }

    // 1. Encode & fast-scrub intact stripe
    if (codec.encode(S, orig, rec, enc_ws) != CHEETAH_SUCCESS) return 1;
    if (codec.verify(S, orig, rec, ver_ws) != CHEETAH_SUCCESS) return 1;

    // 2. Simulate 2 silent corruptions + 2 known erasures (2*2 + 2 = 6 <= R)
    orig[3][42] ^= 0xA5u;
    rec[4][128] ^= 0x3Cu;
    orig[1] = nullptr;  // known data erasure
    rec[0]  = nullptr;  // known parity erasure

    // 3. Read-only locate (zero shard mutations)
    std::vector<uint32_t> bad(R);
    cheetah::ErrorReport rep = cheetah::make_error_report(bad.data(), R);
    if (codec.locate(S, orig, rec, &rep, cor_ws) != CHEETAH_SUCCESS) return 1;
    if (rep.num_errors != 2u || rep.num_erasures != 2u) return 1;

    // 4. Atomic self-heal (repairs corrupted shards in-place + recovers NULL erasures)
    if (codec.correct(S, orig, rec, out_orig, out_rec,
                      CHEETAH_CORRECT_ALL, &rep, cor_ws) != CHEETAH_SUCCESS) return 1;
    return 0;
}
```

### C11 Shard-EC Plan API (`include/cheetah.h`)

```c
#include "cheetah.h"
#include <stdio.h>

/* After cheetah_init() and cheetah_plan_create(K, R, S, NULL, &plan): */
size_t ver_wsb = cheetah_plan_verify_workspace_bytes(plan, S);
size_t cor_wsb = cheetah_plan_correct_workspace_bytes(plan, S);
void* ver_ws = cheetah_alloc_aligned(ver_wsb); /* NULL ok when ver_wsb == 0 (e.g., Direct GF(2^8), RAID-5) */
void* cor_ws = cheetah_alloc_aligned(cor_wsb);

/* 1. Fast intact-stripe parity scrub (CHEETAH_SUCCESS or CHEETAH_DATA_CORRUPTED) */
CheetahResult vr = cheetah_plan_verify(plan, S, orig_const, rec_const, ver_ws, ver_wsb);
if (vr != CHEETAH_SUCCESS && vr != CHEETAH_DATA_CORRUPTED) {
    fprintf(stderr, "verify error: %d\n", (int)vr);
}

/* 2. Atomic errors-and-erasures self-healing (2*e + s <= R) */
uint32_t bad_indices[64];
CheetahErrorReport rep = { sizeof(CheetahErrorReport), 64u, bad_indices, 0u, 0u, 0u };
CheetahResult cr = cheetah_plan_correct(plan, S, orig_mut, rec_mut,
                                        recovered_orig, recovered_rec,
                                        CHEETAH_CORRECT_ALL, &rep, cor_ws, cor_wsb);
if (cr != CHEETAH_SUCCESS) {
    fprintf(stderr, "correct failed: %d\n", (int)cr);
}

cheetah_free_aligned(cor_ws);
cheetah_free_aligned(ver_ws);
```

> **Mathematical derivations & implementation:** For complete proofs of Syndrome-Only Equivalence (`H_P * Syn = H * E`), exact GRS dual descriptors, zero-multiply Cantor-to-Monomial conversion, Adaptive Prefix-BM / Prefix-HGCD / Half-GCD key-equation solvers, unit-constant `(1+zA)(1+zB)` gamma trees, closed-form characteristic-2 degree-3/4 solvers, deterministic Coordinate-Bit Subspace-GCD & `GF(2^32)/GF(2^16)` Subfield-GCD root finders, basis-escape Cantor–Zassenhaus fallback, and the High-Rate Zero-Tail Degree Theorem, read **[math_details.md §5](math/06-shard-ec-syndromes.md#5-shard-level-errors-and-erasures-grs-duals-syndrome-only-equivalence--fast-syndrome-extraction)** and **[math_details.md §6](math/07-shard-ec-solvers-and-repair.md#6-native-packet-projection-adaptive-key-equation-solvers--2-phase-syndrome-domain-repair)**; for workspace overlays, tiling, and repair-path implementation details, see **[code_details.md §5](../code_details.md#5-shard-ec-execution-engine-workspace-overlays--repair-paths)**.

---

## API Summary & Contract (`v2.1+ (Unreleased)`)

| Operation | C11 Plan API (`include/cheetah.h`) | C++20 RAII API (`include/cheetah.hpp`) | Workspace Sizer |
| :--- | :--- | :--- | :--- |
| **Systematic Encode** | `cheetah_plan_encode` / `cheetah_encode` | `Codec::encode` | `cheetah_plan_workspace_bytes` / `make_workspace` |
| **Erasure Decode** | `cheetah_plan_decode` / `cheetah_plan_decode_ex` / `cheetah_decode` | `Codec::decode` / `Codec::decode_all` | `cheetah_plan_workspace_bytes` / `make_workspace` |
| **Fused Parity Scrub** | `cheetah_plan_verify` | `Codec::verify` | `cheetah_plan_verify_workspace_bytes` / `make_verify_workspace` |
| **Read-Only Error Locate** | `cheetah_plan_locate` | `Codec::locate` | `cheetah_plan_correct_workspace_bytes` / `make_correct_workspace` |
| **Atomic Self-Heal (`2e+s <= R`)** | `cheetah_plan_correct` | `Codec::correct` | `cheetah_plan_correct_workspace_bytes` / `make_correct_workspace` |

### API Contract & Edge Cases

- **Global & Engine Domain Errors:** `K == 0` or `K + R > 16,777,216` returns `CHEETAH_INVALID_COUNTS`. Requesting an explicit engine outside its algebraic domain (`CHEETAH_ENGINE_GF256_LCH` at `N > 256` or `CHEETAH_ENGINE_DIRECT` at `N > 65,536`) returns `CHEETAH_UNSUPPORTED`.
- **Zero-Parity (`R = 0`):** Every engine (`AUTO`, `DIRECT`, `GF256_LCH`, `TOWER_LCH`) accepts `R = 0` within its count domain on encode/decode with zero workspace and zero parity computation, while still validating all `K` original shard pointers (returning `CHEETAH_NEED_MORE_DATA` on decode if any original is `NULL`); `verify` requires `R >= 1` (`CHEETAH_UNSUPPORTED` when `R = 0`), while `locate`/`correct` on `R = 0` validate all `K` original pointers and return `CHEETAH_NEED_MORE_DATA` if any original is `NULL` (`s > R = 0`) and `CHEETAH_UNSUPPORTED` on intact `R = 0` stripes.
- **Bounded-Distance MDS & Verify-Then-Commit Atomicity:** Any combination of `e` unknown corrupted shards and `s` known `NULL` erasures with `2e + s <= R` is recovered deterministically across all `S` bytes; when `s > R`, `locate` and `correct` return `CHEETAH_NEED_MORE_DATA` before decoding, and when `s <= R` with `2e + s > R`, bounded-distance decoding either returns `CHEETAH_UNCORRECTABLE` or converges to another valid codeword within radius `floor((R - s) / 2)` (see [math_details.md §5.1](math/06-shard-ec-syndromes.md#51-bounded-distance-mds-decoding-contract-d_min--r--1)). Provided caller buffers satisfy the non-overlap contract in `include/cheetah.h`, pre-commit writable overlap validation and Mode-2 replay preflight ensure **zero bytes** of any caller shard or recovery-destination buffer are mutated on failure or under `CHEETAH_CORRECT_LOCATE_ONLY`, and surviving parity buffers are strictly read-only under `CHEETAH_CORRECT_DATA_ONLY`.
- **Explicit ISA Selection:** Set `opts.cpu_isa` (default `CHEETAH_ISA_AUTO`) and inspect the active backend with `cheetah_detected_isa()` / `cheetah_plan_isa(plan)` / `cheetah_isa_name(isa)`.

See [examples/basic_c_api.cpp](../examples/basic_c_api.cpp), [examples/cpp_example.cpp](../examples/cpp_example.cpp), and [examples/multithreaded_example.cpp](../examples/multithreaded_example.cpp) for complete runnable programs.

---

## Command-Line Tool & Linux Releases

Cheetah ships a standalone reference and research command-line utility (`cheetah`, built by default with `-DCHEETAH_BUILD_CLI=ON` and installed to `bin/cheetah`). Prebuilt portable Linux binaries (statically linked against `libgcc`/`libstdc++`, compiled at baseline ISA with runtime SIMD dispatch, requiring only `glibc >= 2.35`) are published for both **`linux-x86_64`** and **`linux-arm64`** on [GitHub Releases](https://github.com/catid/cheetah/releases):

```bash
# Download and verify a Linux release tarball (replace TAG and ARCH with e.g. v2.1.0 and x86_64/arm64)
curl -fsSLO "https://github.com/catid/cheetah/releases/download/${TAG}/cheetah-${TAG}-linux-${ARCH}.tar.gz"
curl -fsSLO "https://github.com/catid/cheetah/releases/download/${TAG}/SHA256SUMS.txt"
sha256sum -c --ignore-missing SHA256SUMS.txt
tar -xzf "cheetah-${TAG}-linux-${ARCH}.tar.gz"
./cheetah-${TAG}-linux-${ARCH}/bin/cheetah --version
```

### Quick CLI Examples

```bash
# 1. Inspect host CPU ISA support and resolved plan/workspace geometry
cheetah info -k 1000 -r 256 -s 4096

# 2. Run built-in cross-ISA wire-parity & Shard-EC self-certification
cheetah selftest            # adds PhiLCH32 70000+16 with --full

# 3. Reproducible benchmark across encode, decode, verify, locate, and correct
cheetah bench -k 192 -r 64 -s 65536 -t 4 -e 8 --iters 11 --json

# 4. Encode a file, scrub, locate corruption/erasures, self-heal, and reassemble
cheetah encode -k 10 -r 4 input.bin -o stripe_dir
cheetah verify stripe_dir                            # exit: 0=valid, 2=corrupted, 1=error
cheetah locate stripe_dir --json                     # exit: 0=clean, 2=located, 3=uncorrectable
cheetah correct stripe_dir -o healed.bin             # verify-before-write staged heal + FNV-1a64 + zero-tail check
cheetah decode stripe_dir -o recovered.bin           # erasure decode + FNV-1a64 check
```

---

## Verification, Fuzzing & Wire-Format Certification

- **Immutable Wire-Format Compatibility:** Certified bit-for-bit against frozen canonical `0x11D` golden vectors in [`tests/wire_vectors.json`](../tests/wire_vectors.json) (`SHA-256: 335d62e454b8b0619cd4313c53e86b2a2af9798addec90d68a9b8272f7748713`) across C11/C++20, Python (`3.9`, `3.12`, `3.13`), Rust, Go, the `cheetah` CLI, and all **7 CPU ISAs** (`AVX-512+GFNI`, `AVX2+GFNI`, `AVX-512`, `AVX2`, `SSSE3`, `NEON`, `Scalar`).
- **Stable C11 ABI & Cross-Compiler Safety:** All **`38/38`** `CHEETAH_EXPORT` symbols preserved under `CHEETAH_API_VERSION == 2`, with fixed-width 32-bit `-fshort-enums`-safe enums (`sizeof(CheetahOptions) == 20 B`) and manifest-driven zero-`SIGILL` ELF ISA verification (`tests/audit_isa.py`).
- **Continuous & Opt-In Fuzzing (`CHEETAH_BUILD_FUZZERS=ON`):** Three OSS-Fuzz-ready Clang `libFuzzer` targets (`fuzz_cheetah_c_api`, `fuzz_cheetah_codec`, `fuzz_shard_ec`; see `fuzz/README.md`) plus native Go fuzzers (`FuzzCheetahRoundTrip`, `FuzzCheetahCorrect`) certified across **`1.90M`** Clang-20 `libFuzzer` executions (ASan + UBSan + LSan), **`14,563`** ThreadSanitizer corpus replays, and **`1.66M`** Go fuzz executions with **`0` crashes, `0` data races, `0` memory leaks, and `0` undefined behavior**.
- **Security Policy & Release History:** See [SECURITY.md](../SECURITY.md) and [CHANGELOG.md](../CHANGELOG.md).

---

## License

BSD-3-Clause — see [License.md](../License.md).
