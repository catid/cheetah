# Cheetah — Build, API, Language Bindings & CLI Guide

> **Navigation:** [Overview](../README.md) · [Benchmarks](BENCHMARKS.md) · [Detailed Tables](benchmark_tables.md) · [Math in 5 Minutes](../math.md) · [Full Proofs](../math_details.md) · [Implementation & 10-ISA SIMD Details](../code_details.md) · [Security](../SECURITY.md)

Complete build, C11/C++20 API (`CHEETAH_2.0`), Edge ARM64 (iOS/SwiftPM, Android NDK, Raspberry Pi), WebAssembly SIMD128, Python (`cheetah-rs`), Rust, Go, CLI, and fuzzing reference for Cheetah (`v3.0.0`).

### Contents

- [Capabilities & Feature Summary](#capabilities--feature-summary)
- [Build & Integration](#build--integration)
- [Python Package (`cheetah-rs`) & Cross-Language Examples](#python-package-cheetah-rs--cross-language-examples)
- [Quickstart: Encode, Recover & Update Parity (C++20 & C11)](#quickstart-encode-recover--update-parity-c20--c11)
- [Quickstart: Verify, Locate & Self-Heal (C++20 & C11)](#quickstart-verify-locate--self-heal-c20--c11)
- [API Summary & Contract](#api-summary--contract)
- [Command-Line Tool & Linux Releases](#command-line-tool--linux-releases)
- [Verification & Fuzzing](#verification--fuzzing)

---

## Capabilities & Feature Summary

- **Full `N = 1 .. 16,777,216 (2^24)` exact MDS coverage**: spans small packet/QUIC FEC, distributed object storage, multi-gigabyte archival stripes, and ultra-wide `131K..16.7M` stripes — exceeding the traditional 16-bit Reed–Solomon `65,536`-shard ceiling by **256×** behind one unified `CHEETAH_2.0` API (`27` C11 exports).
- **Arbitrary `1 B` shard pointer alignment & `1 / 2 / 4 B` field-granular shard lengths:** Caller data, parity, and delta shard pointers accept arbitrary **1-byte alignment** (64-byte alignment recommended for large-slab non-temporal streaming stores), and `0 < shard_bytes <= SIZE_MAX / 4` requires only divisibility by `cheetah_plan_granularity(plan)` (`1` when `R == 0` across all engines; for `R > 0`, `CHEETAH_ENGINE_AUTO` selects `1` for `N = K + R <= 256`, `2` for `257 <= N <= 65,536`, and `4` for `65,537 <= N <= 16,777,216`, whereas explicit `GF(2^8)` plans use `1`, explicit `PHILCH16` requires `2` across `1 <= N <= 65,536` [including `N <= 256`], and explicit `PHILCH32` requires `4` across `1 <= N <= 16,777,216`). Only non-`NULL` `workspace` scratch buffers require `CHEETAH_ALIGNMENT` (`64 B`) alignment.
- **Shard-level error detection & atomic self-healing (`0` extra parity bytes):** `cheetah_plan_verify` (returning `CHEETAH_SUCCESS` with `*out_valid = 1` or `0`), `cheetah_plan_locate`, and `cheetah_plan_correct` detect silent bit-rot and heal `e` corrupted + `s` erased shards (`2e + s <= R`; opt-in `CHEETAH_CORRECT_COLLABORATIVE_IRS` retains up to `m <= 15` [`R - s <= 16`] or `m <= 8` [`R - s > 16`] nonzero lane sequences for independent uniform nonzero random multi-lane scrubbing beyond `floor((R - s) / 2)` when `m(R - s - e) >= e`, `e <= R - s - 1`, and global full column rank holds at combined degree `e_tot <= R - s - 1`) across **every Cheetah engine (`AUTO`, `DIRECT`, `GF256_LCH`, `PHILCH16`, `PHILCH32`) up to `16.7M` shards** on all **10 concrete ISA backends** (`0 B` verify workspace on Direct `GF(2^8)`, Direct `GF(2^16)` with `K <= 1,024`, portable direct paths, and RAID-5; strict Verify-Then-Commit atomicity leaving disjoint caller shard buffers untouched on failure).
- **10-ISA lock-free lazy runtime dispatch (`+ AUTO`):** Automatically selects `AVX-512+GFNI`, `AVX2+GFNI`, `AVX-512` (no GFNI), `AVX2`, `SSSE3`, `ARMv9 SVE2` (`128..2048`-bit VLA + `FEAT_SHA3`), `ARMv8.2-A NEON+SHA3` (`EOR3`), baseline `ARMv8.0-A / ARM32 NEON`, WebAssembly `WASM_SIMD128` (`i8x16.swizzle`), or portable `Scalar` C++20 at runtime with **zero global initialization call** (`cheetah_detected_isa()`).
- **Deterministic cross-ISA wire format:** For fixed `(K, R, resolved_engine, shard_bytes)`, every engine policy (`CHEETAH_ENGINE_AUTO`, `DIRECT`, `GF256_LCH`, `PHILCH16`, `PHILCH32`) produces bit-identical parity across all **10 ISAs**, thread counts, and language bindings. *(Note: at `R == 1`, all systematic MDS engines share RAID-5 XOR equivalence; for `GF(2^16)` and `GF(2^32)` planar layouts, packet-tail plane packing depends on `shard_bytes % packet_bytes`, so cooperating peers must agree on `shard_bytes`. For `R >= 3`, and `R == 2` with `K >= 2` [only `R == 1` and degenerate `K == 1, R == 2` coincide], explicit engines use distinct generator matrices and are not wire-interchangeable.)*
- **Immutable lock-free `CheetahPlan` & shared `CheetahThreadPool`:** Concurrent threads call `const CheetahPlan*` with zero internal mutex serialization using per-caller scratch workspaces (`cheetah_plan_scratch_bytes`), and many plans can share a single topology-aware `CheetahThreadPool*`.
- **Auto-sorting & duplicate-coalescing incremental parity updates:** A single `cheetah_plan_update_parity` entry point accepts compact `CheetahParityUpdate` descriptors (`24 B` on LP64/LLP64, `12 B` on ILP32; `old_data == NULL` for precomputed XOR deltas, `old_data != NULL` for `old XOR new` replacements), auto-sorting unsorted `original_index` batches, coalescing duplicate indices across waves, and requiring `0 B` scratch workspace for `U <= 4` when `R <= 64`. On `AVX-512+GFNI` HighRate Zero-Spillover `PhiLCH16` plans (power-of-two `R >= 64`, operating over the `64 B`-aligned bulk prefix in caller workspace with any `S % 64` tail handled by the panel stepper), heuristic batch dispatch automatically accelerates dense `Compact-64` coset runs (`R = 64`, selected at `>= 6` updates per touched `64`-coset across `1..64`-update runs) and `Rational-32` batches (`R >= 64`, selected at `>= 16` updates for `R = 64` or `>= 5` updates for `R >= 128` across monic degree-32-padded `1..32`-update chunks whenever `S >= 4,096 B`, uncached `col_cache == NULL`, aggregate `active_cnt >= 6 * coset_runs`, and caller delta-slab capacity `U_eff * S >= 371,264 B` — e.g., `S >= 128 KiB` at `U = 5` or `U >= 91` at `S = 4 KiB`, falling back automatically to per-panel evaluation on smaller slabs).
- **Clean C99/C11, C++20, Python (`cheetah-rs`), Rust & Go bindings:** Fixed-width 32-bit enums (`sizeof(CheetahOptions) == 32 B` on LP64/LLP64 / `28 B` on ILP32; `sizeof(CheetahErrorReport) == 24 B` on LP64/LLP64 / `20 B` on ILP32; `sizeof(CheetahParityUpdate) == 24 B` on LP64/LLP64 / `12 B` on ILP32), header-only RAII C++20 wrapper (`include/cheetah.hpp` with pure 2-word `AlignedBuffer` [`16 B` on 64-bit, `8 B` on 32-bit], `Scratch`, `ThreadPool`, and `Plan`), zero-dependency Python package (`bindings/python/`), Rust workspace (`bindings/rust/`), Go package (`bindings/go/cheetah/`), and CMake/`pkg-config` packaging.

---

## Build & Integration

### Requirements

- CMake >= 3.20 and a C++20 compiler (GCC 11+, Clang 15+, Apple Clang 15+, or MSVC 2022)
- Any supported CPU architecture (x86-64, ARM64 — server, Apple Silicon/iOS, Android NDK, Raspberry Pi — ARM32, WebAssembly `wasm32` SIMD128/Scalar, RISC-V, PowerPC, etc.)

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

### Edge ARM64 (iOS / SwiftPM, Android NDK `16 KiB` Pages, Raspberry Pi)

On `ARM64`, a single binary automatically dispatches across 4 isolated tiers (`ARMv8.0-A` NEON, NEON+`PMULL`, NEON+`FEAT_SHA3`, and `SVE2`) while querying runtime page sizes (`4 KiB`, `16 KiB`, `64 KiB`) and big.LITTLE topology cleanly:

- **iOS / macOS (SwiftPM & XCFramework):** Add the repository directly via [`Package.swift`](../Package.swift) (imports C module [`include/module.modulemap`](../include/module.modulemap), iOS 15+ / macOS 12+ / tvOS 15+ / visionOS 1+), or build a universal Apple XCFramework with [`scripts/build_ios_xcframework.sh`](../scripts/build_ios_xcframework.sh) and [`cmake/ios.toolchain.cmake`](../cmake/ios.toolchain.cmake).
- **Android NDK (`arm64-v8a` / `armeabi-v7a`, Android 15+ `16 KiB` page alignment):** Run [`scripts/build_android.sh`](../scripts/build_android.sh) (enables `-DCHEETAH_ANDROID_16K_PAGES=ON` and links `c++_shared` by default for shared libraries).
- **Raspberry Pi & Linux `ARM64`:** Build with standard CMake (`cmake -S . -B build -DCMAKE_BUILD_TYPE=Release`); baseline `ARMv8.0-A` NEON runs out of the box on Cortex-A72 (RPi 4) and automatically engages NEON+`PMULL` on Cortex-A76 (RPi 5) and NEON+`SHA3`/`SVE2` on newer cores.

### WebAssembly SIMD128 (Zero-Import ESM / TypeScript)

[`bindings/wasm/`](../bindings/wasm/) ships zero-copy ESM + TypeScript bindings ([`cheetah.mjs`](../bindings/wasm/cheetah.mjs), [`cheetah.d.ts`](../bindings/wasm/cheetah.d.ts)) backed by freestanding, **0-import** `wasm32` reactor modules (`cheetah_simd128.wasm` with `i8x16.swizzle` SIMD128 kernels and `cheetah_scalar.wasm` fallback, hardened with `--stack-first` `256 KiB` stack guard):

```bash
WASI_SYSROOT=/path/to/wasi-sysroot ./scripts/build_wasm.sh
node bindings/wasm/test_node.mjs
```

---

## Python Package (`cheetah-rs`) & Cross-Language Examples

### Python (`pip install cheetah-rs`)

```bash
pip install cheetah-rs   # Python 3.9–3.13 (zero external dependencies)
```

Cheetah ships a zero-dependency C11 CPython extension (`bindings/python/cheetah_rs/`) that pins arbitrary 1-byte-aligned PEP 3118 buffers (`bytes`, `bytearray`, `memoryview`, `mmap`, `AlignedBuffer`, `Scratch`, NumPy `ndarray`) zero-copy without alignment staging, delegates write-overlap validation directly to C `cheetah_plan_*`, releases the GIL around every native call, and exposes `Plan`, `ThreadPool`, `Scratch`, and `AlignedBuffer`:

```python
import cheetah_rs as cheetah

with cheetah.ThreadPool(4) as pool:
    plan = cheetah.Plan(k=16, r=6, pool=pool)
    data, orig_len = cheetah.split_bytes(b"hello world " * 4000, k=16, granularity=plan.granularity)
    parity = plan.encode(data)
    assert plan.verify(data, parity) is True

    # Corrupt 2 shards + erase 2 shards (2*2 + 2 = 6 <= R) in unified shards[0..K+R]
    shards = [*data, *parity]
    shards[0] = None
    shards[16] = None
    shards[3] = bytes([shards[3][0] ^ 0xFF]) + shards[3][1:]
    shards[18] = bytes([shards[18][0] ^ 0x5A]) + shards[18][1:]

    healed_all, report = plan.correct(shards, flags=cheetah.CorrectFlags.ALL)
    assert report.error_indices == (3, 18) and report.num_erasures == 2
    assert cheetah.join_bytes(healed_all[:16], orig_len) == b"hello world " * 4000
```

Build from source locally with `pip install ./bindings/python` (requires CMake >= 3.20 and a C++20 compiler) and run tests with `pytest bindings/python/tests`.

### Self-Contained Examples & Cross-Language Bindings

All cross-language bindings and examples are optional and localized inside [`bindings/`](../bindings/) and [`examples/`](../examples/):

- **Python:** [`bindings/python/examples/codec.py`](../bindings/python/examples/codec.py) & [`bindings/python/examples/file_protect.py`](../bindings/python/examples/file_protect.py) ([README](../bindings/python/README.md)).
- **Rust (zero external crates):** [`bindings/rust/`](../bindings/rust/README.md) — `cheetah-ec` / `cheetah-sys` safe FFI workspace with `Arc<ThreadPool>`, reusable `Scratch`, and zero-allocation `locate_into` (`cargo test --workspace`, `cargo run --example codec`).
- **Go (zero external modules, `GOEXPERIMENT=cgocheck2` & `0 allocs/op`):** [`bindings/go/`](../bindings/go/README.md) — `bindings/go/cheetah` cgo package with reusable C-allocated `Scratch`, `AlignedBuf`, `ThreadPool`, and GC finalizer safety nets (`go test -race ./...`, `go run ./cmd/demo`).
- **WebAssembly SIMD128 (zero-import ESM/TS):** [`bindings/wasm/cheetah.mjs`](../bindings/wasm/cheetah.mjs), [`bindings/wasm/cheetah.d.ts`](../bindings/wasm/cheetah.d.ts), and [`bindings/wasm/test_node.mjs`](../bindings/wasm/test_node.mjs).
- **C11 / C++20:** [`examples/basic_c_api.cpp`](../examples/basic_c_api.cpp), [`examples/cpp_example.cpp`](../examples/cpp_example.cpp), and [`examples/multithreaded_example.cpp`](../examples/multithreaded_example.cpp).

---

## Quickstart: Encode, Recover & Update Parity (C++20 & C11)

### C++20 (`include/cheetah.hpp`)

```cpp
#include "cheetah.hpp"
#include <cstdint>
#include <cstring>
#include <vector>

int main() {
    const uint32_t K = 1024, R = 256, N = K + R;
    const size_t S = 1228; // Any positive multiple of plan.granularity() (2 B for PhiLCH16)

    cheetah::ThreadPool pool(4);
    cheetah::Options opts{};
    opts.pool = pool.handle();

    cheetah::Plan plan(K, R, opts);
    cheetah::Scratch scratch = plan.make_scratch(S, CHEETAH_OP_ALL, /*max_updates=*/4);

    cheetah::AlignedBuffer slab(size_t(N + 2) * S);
    uint8_t* base = slab.data();
    for (size_t i = 0; i < size_t(K) * S; ++i) {
        base[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
    }

    std::vector<const void*> orig(K), c_rec(R);
    std::vector<void*> rec(R), shards(N);
    for (uint32_t i = 0; i < K; ++i) {
        uint8_t* p = base + size_t(i) * S;
        orig[i] = p;
        shards[i] = p;
    }
    for (uint32_t r = 0; r < R; ++r) {
        uint8_t* p = base + size_t(K + r) * S;
        c_rec[r] = p;
        rec[r] = p;
        shards[K + r] = p;
    }

    // 1. Encode & in-place incremental parity update (0 hot-path heap allocations)
    if (plan.encode(S, orig.data(), rec.data(), scratch) != CHEETAH_SUCCESS) return 1;
    uint8_t* old_d0 = base + size_t(N) * S;
    std::memcpy(old_d0, base, S);
    base[0] ^= 0x5Au;
    const CheetahParityUpdate upd = cheetah::make_replace_update(0u, old_d0, orig[0]);
    if (plan.update_parity(S, &upd, 1u, rec.data(), scratch) != CHEETAH_SUCCESS) return 1;

    // 2. Drop 256 mixed data & parity shards (zeroing lost slots) and recover in-place
    uint8_t* expect_d0 = base + size_t(N + 1) * S;
    std::memcpy(expect_d0, base, S);
    std::vector<uint8_t> erased(N, 0u);
    for (uint32_t i = 0; i < 200; ++i) {
        erased[i * 5] = 1u;
        std::memset(base + size_t(i * 5) * S, 0, S);
    }
    for (uint32_t r = 0; r < 56; ++r) {
        erased[K + r * 4] = 1u;
        std::memset(base + size_t(K + r * 4) * S, 0, S);
    }
    if (plan.recover(S, shards.data(), erased.data(), scratch, CHEETAH_RECOVER_ALL) != CHEETAH_SUCCESS) {
        return 1;
    }
    bool valid = false;
    if (std::memcmp(base, expect_d0, S) != 0 ||
        plan.verify(S, orig.data(), c_rec.data(), valid, scratch) != CHEETAH_SUCCESS || !valid) {
        return 1;
    }
    return 0;
}
```

### C11 Plan API (`include/cheetah.h`)

```c
#include "cheetah.h"
#include <stdint.h>
#include <string.h>

int main(void) {
    enum { K = 10, R = 4, N = K + R, S = 923 };
    /* CPU ISA discovery is lazy and lock-free on first plan creation. */
    uint8_t* slab = (uint8_t*)cheetah_alloc_aligned((size_t)(N + 1) * S);
    const void* orig_ptrs[K];
    void* rec_ptrs[R];
    void* shards[N];
    uint8_t erased[N];
    CheetahPlan* plan = NULL;
    void* ws = NULL;
    size_t ws_bytes = 0u;
    int status = 1;

    memset(erased, 0, sizeof(erased));
    if (!slab || cheetah_plan_create(K, R, NULL, &plan) != CHEETAH_SUCCESS) goto cleanup;
    if (cheetah_plan_scratch_bytes(plan, S, CHEETAH_OP_ENCODE | CHEETAH_OP_RECOVER, 0u, &ws_bytes) != CHEETAH_SUCCESS) {
        goto cleanup;
    }
    if (ws_bytes > 0u && !(ws = cheetah_alloc_aligned(ws_bytes))) goto cleanup;

    for (size_t i = 0u; i < (size_t)K * S; ++i) {
        slab[i] = (uint8_t)((i * 131u + 17u) & 0xFFu);
    }
    for (uint32_t i = 0u; i < K; ++i) {
        orig_ptrs[i] = slab + (size_t)i * S;
        shards[i] = slab + (size_t)i * S;
    }
    for (uint32_t r = 0u; r < R; ++r) {
        rec_ptrs[r] = slab + (size_t)(K + r) * S;
        shards[K + r] = rec_ptrs[r];
    }

    /* Shard pointers accept 1-byte alignment; S > 0 divisible by cheetah_plan_granularity(plan). */
    if (cheetah_plan_encode(plan, S, orig_ptrs, rec_ptrs, ws, ws_bytes) != CHEETAH_SUCCESS) goto cleanup;

    /* Save a backup copy of data shard 0, zero its slot, and reconstruct in place into shards[0]. */
    memcpy(slab + (size_t)N * S, slab, S);
    memset(slab, 0, S);
    erased[0] = 1u;
    if (cheetah_plan_recover(plan, S, shards, erased, CHEETAH_RECOVER_DATA_ONLY, ws, ws_bytes) != CHEETAH_SUCCESS) {
        goto cleanup;
    }
    if (memcmp(slab, slab + (size_t)N * S, S) != 0) goto cleanup;
    status = 0;

cleanup:
    cheetah_plan_destroy(plan);
    cheetah_free_aligned(ws);
    cheetah_free_aligned(slab);
    return status;
}
```

---

## Quickstart: Verify, Locate & Self-Heal (C++20 & C11)

### C++20 Shard-EC (`include/cheetah.hpp`)

```cpp
#include "cheetah.hpp"
#include <cstdint>
#include <cstring>
#include <vector>

int main() {
    const uint32_t K = 16, R = 6, N = K + R;
    const size_t S = 987; // Odd 1-byte-granular shard size on GF(2^8)

    cheetah::Plan plan(K, R);
    cheetah::Scratch scratch = plan.make_scratch(S, CHEETAH_OP_ALL);
    cheetah::AlignedBuffer slab(size_t(N) * S);
    uint8_t* base = slab.data();

    for (size_t i = 0; i < size_t(K) * S; ++i) {
        base[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
    }

    std::vector<const void*> c_orig(K), c_rec(R), c_shards(N);
    std::vector<void*> rec(R), shards(N);
    for (uint32_t i = 0; i < K; ++i) {
        uint8_t* p = base + size_t(i) * S;
        c_orig[i] = p;
        c_shards[i] = p;
        shards[i] = p;
    }
    for (uint32_t r = 0; r < R; ++r) {
        uint8_t* p = base + size_t(K + r) * S;
        c_rec[r] = p;
        c_shards[K + r] = p;
        rec[r] = p;
        shards[K + r] = p;
    }

    // 1. Encode & intact-stripe parity scrub (valid == true when clean, false on bit-rot)
    if (plan.encode(S, c_orig.data(), rec.data(), scratch) != CHEETAH_SUCCESS) return 1;
    bool valid = false;
    if (plan.verify(S, c_orig.data(), c_rec.data(), valid, scratch) != CHEETAH_SUCCESS || !valid) return 1;

    // 2. Simulate 2 silent corruptions + 2 known erasures (2*2 + 2 = 6 <= R)
    base[size_t(3) * S + 42] ^= 0xA5u;
    base[size_t(K + 4) * S + 128] ^= 0x3Cu;
    std::memset(base + size_t(1) * S, 0, S);
    std::memset(base + size_t(K) * S, 0, S);
    std::vector<uint8_t> erased(N, 0u);
    erased[1] = 1u;
    erased[K] = 1u;

    // 3. Read-only locate (zero shard mutations)
    uint32_t bad[R]{};
    CheetahErrorReport rep = cheetah::make_error_report(bad, R);
    if (plan.locate(S, c_shards.data(), erased.data(), rep, scratch) != CHEETAH_SUCCESS) return 1;
    if (rep.num_errors != 2u || rep.num_erasures != 2u) return 1;

    // 4. Atomic Verify-Then-Commit self-heal (repairs corrupted + reconstructs erased shards in-place)
    if (plan.correct(S, shards.data(), erased.data(), CHEETAH_CORRECT_ALL, &rep, scratch) != CHEETAH_SUCCESS) {
        return 1;
    }
    if (plan.verify(S, c_orig.data(), c_rec.data(), valid, scratch) != CHEETAH_SUCCESS || !valid) return 1;
    return 0;
}
```

### C11 Shard-EC & Parity Update API (`include/cheetah.h`)

```c
#include "cheetah.h"
#include <stdint.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    enum { K = 10, R = 6, N = K + R, S = 512 };
    uint8_t* slab = (uint8_t*)cheetah_alloc_aligned((size_t)(N + 2) * S);
    const void* orig_const[K];
    const void* rec_const[R];
    void* rec_mut[R];
    void* shards_mut[N];
    uint8_t erased[N];
    CheetahPlan* plan = NULL;
    void* ws = NULL;
    size_t wsb = 0u;
    int status = 1;

    memset(erased, 0, sizeof(erased));
    if (!slab || cheetah_plan_create(K, R, NULL, &plan) != CHEETAH_SUCCESS) goto cleanup;
    if (cheetah_plan_scratch_bytes(plan, S,
            CHEETAH_OP_ENCODE | CHEETAH_OP_VERIFY | CHEETAH_OP_CORRECT | CHEETAH_OP_UPDATE,
            4u, &wsb) != CHEETAH_SUCCESS) {
        goto cleanup;
    }
    if (wsb > 0u && !(ws = cheetah_alloc_aligned(wsb))) goto cleanup;

    for (size_t i = 0u; i < (size_t)K * S; ++i) {
        slab[i] = (uint8_t)((i * 73u + 19u) & 0xFFu);
    }
    for (uint32_t i = 0u; i < K; ++i) {
        orig_const[i] = slab + (size_t)i * S;
        shards_mut[i] = slab + (size_t)i * S;
    }
    for (uint32_t r = 0u; r < R; ++r) {
        rec_mut[r] = slab + (size_t)(K + r) * S;
        rec_const[r] = rec_mut[r];
        shards_mut[K + r] = rec_mut[r];
    }
    if (cheetah_plan_encode(plan, S, orig_const, rec_mut, ws, wsb) != CHEETAH_SUCCESS) goto cleanup;

    /* 1. Intact-stripe parity scrub: check BOTH API status AND valid != 0 */
    uint8_t valid = 0u;
    CheetahResult vr = cheetah_plan_verify(plan, S, orig_const, rec_const, &valid, ws, wsb);
    if (vr != CHEETAH_SUCCESS || valid == 0u) {
        fprintf(stderr, "verify failed: rc=%d valid=%u\n", (int)vr, (unsigned)valid);
        goto cleanup;
    }

    /* 2. Synchronize data mutations with incremental parity update (old_data == NULL => XOR delta) */
    uint8_t* old_d7 = slab + (size_t)N * S;
    uint8_t* delta_d2 = slab + (size_t)(N + 1) * S;
    memcpy(old_d7, slab + 7u * S, S);
    slab[7u * S] ^= 0x33u;               /* replacement mutation on data shard 7 */
    memset(delta_d2, 0, S);
    delta_d2[5] = 0x77u;
    slab[2u * S + 5u] ^= delta_d2[5];    /* matching XOR delta applied to data shard 2 */
    {
        CheetahParityUpdate upds[2] = {
            { old_d7, slab + 7u * S, 7u },
            { NULL, delta_d2, 2u }
        };
        if (cheetah_plan_update_parity(plan, S, upds, 2u, rec_mut, ws, wsb) != CHEETAH_SUCCESS) goto cleanup;
    }
    if (cheetah_plan_verify(plan, S, orig_const, rec_const, &valid, ws, wsb) != CHEETAH_SUCCESS || valid == 0u) {
        goto cleanup;
    }

    /* 3. Atomic errors-and-erasures self-healing (2*e + s <= R): corrupt shard 4 (verify -> valid == 0) + erase shard 1 */
    slab[4u * S + 19u] ^= 0xA5u;
    if (cheetah_plan_verify(plan, S, orig_const, rec_const, &valid, ws, wsb) != CHEETAH_SUCCESS || valid != 0u) {
        goto cleanup;
    }
    memset(slab + 1u * S, 0, S);
    erased[1] = 1u;
    {
        uint32_t bad_indices[R];
        CheetahErrorReport rep = { bad_indices, R, 0u, 0u, 0u };
        CheetahResult cr = cheetah_plan_correct(plan, S, shards_mut, erased,
                                                CHEETAH_CORRECT_ALL, &rep, ws, wsb);
        if (cr != CHEETAH_SUCCESS || rep.num_errors != 1u || bad_indices[0] != 4u) {
            fprintf(stderr, "correct failed: %d\n", (int)cr);
            goto cleanup;
        }
    }
    if (cheetah_plan_verify(plan, S, orig_const, rec_const, &valid, ws, wsb) != CHEETAH_SUCCESS || valid == 0u) {
        goto cleanup;
    }
    status = 0;

cleanup:
    cheetah_plan_destroy(plan);
    cheetah_free_aligned(ws);
    cheetah_free_aligned(slab);
    return status;
}
```

> **Mathematical derivations & implementation:** For complete proofs of Syndrome-Only Equivalence (`H_P * Syn = H * E`), exact GRS dual descriptors, zero-multiply Cantor-to-Monomial conversion, Narrow-Prefix Vandermonde/Hankel, Adaptive Prefix-BM / Collaborative IRS / Half-GCD solvers, closed-form degree-3/4 solvers, Coordinate-Bit Subspace-GCD & `GF(2^32)/GF(2^16)` Subfield-GCD root finders, and the High-Rate Zero-Tail Degree Theorem, read **[math_details.md §5](math/06-shard-ec-syndromes.md#5-shard-level-errors-and-erasures-grs-duals-syndrome-only-equivalence--fast-syndrome-extraction)** and **[math_details.md §6](math/07-shard-ec-solvers-and-repair.md#6-native-packet-projection-adaptive-key-equation-solvers--2-phase-syndrome-domain-repair)**; for workspace overlays, tiling, and repair-path implementation details, see **[code_details.md §5](../code_details.md#5-shard-ec-execution-engine-workspace-overlays--repair-paths)**.

---

## API Summary & Contract

| Operation | C11 Plan API (`include/cheetah.h`) | C++20 RAII API (`include/cheetah.hpp`) | `cheetah_plan_scratch_bytes` Bit |
| :--- | :--- | :--- | :--- |
| **Shared Worker Pool** | `cheetah_thread_pool_create` / `_destroy` | `cheetah::ThreadPool` | — |
| **Plan Lifecycle** | `cheetah_plan_create` / `_destroy` | `cheetah::Plan` (`cheetah::Codec` alias) | `CHEETAH_OP_ALL` (`0x3F`) |
| **Systematic Encode** | `cheetah_plan_encode` | `Plan::encode` | `CHEETAH_OP_ENCODE` |
| **Unified Erasure Recover** | `cheetah_plan_recover` | `Plan::recover` | `CHEETAH_OP_RECOVER` |
| **Fused Parity Scrub (`*out_valid`)** | `cheetah_plan_verify` | `Plan::verify` | `CHEETAH_OP_VERIFY` |
| **Read-Only Error Locate** | `cheetah_plan_locate` | `Plan::locate` | `CHEETAH_OP_LOCATE` |
| **Atomic Self-Heal (`2e+s <= R`)** | `cheetah_plan_correct` | `Plan::correct` | `CHEETAH_OP_CORRECT` |
| **Incremental Parity Update** | `cheetah_plan_update_parity` | `Plan::update_parity` | `CHEETAH_OP_UPDATE` (`max_updates <= K`) |

### API Contract & Edge Cases

- **Global & Engine Domain Errors:** `K == 0` or `K + R > 16,777,216` returns `CHEETAH_INVALID_COUNTS`. Requesting an explicit engine outside its algebraic domain (`CHEETAH_ENGINE_GF256_LCH` at `N > 256`, or `CHEETAH_ENGINE_DIRECT` / `CHEETAH_ENGINE_PHILCH16` at `N > 65,536`; `CHEETAH_ENGINE_PHILCH32` supports all `1 <= N <= 16,777,216`) returns `CHEETAH_UNSUPPORTED`.
- **Zero-Parity (`R = 0`):** Every engine accepts `R = 0` within its count domain on `encode`/`recover` with `0 B` scratch and zero parity computation, while still validating all `K` original shard pointers (returning `CHEETAH_NEED_MORE_DATA` on `recover` if any original is erased); `verify` requires `R >= 1` (`CHEETAH_UNSUPPORTED` when `R = 0`), while `locate`/`correct` on `R = 0` return `CHEETAH_NEED_MORE_DATA` if any shard is erased (`s > R = 0`) and `CHEETAH_UNSUPPORTED` on intact `R = 0` stripes.
- **Bounded-Distance MDS, Report Truncation & Verify-Then-Commit Atomicity:** Any combination of `e` unknown corrupted shards and `s` known erasures with `2e + s <= R` is recovered deterministically across all `S` bytes. On `cheetah_plan_locate` and `cheetah_plan_correct`, `out_report->error_indices` receives `min(num_errors, max_locations)` sorted corrupted shard indices (`NULL` permitted when `max_locations == 0`), while `out_report->num_errors` always reports the full located error count and `out_report->flags_out` sets `CHEETAH_REPORT_TRUNCATED` iff `num_errors > max_locations`. When callers opt into `CHEETAH_CORRECT_COLLABORATIVE_IRS`, multi-column collaborative Berlekamp–Massey probes up to `64` strided symbol lanes and retains up to `m <= 15` (`R - s <= 16`) or `m <= 8` (`R - s > 16`) nonzero syndrome sequences (further bounded by `R - s - 1`, lane count, and arena capacity), solving beyond `floor((R - s) / 2)` up to search ceiling `e <= R - s - 1` only when generic equation count `m(R - s - e) >= e` (e.g., `e <= 21` on `40+24` with `s = 0, m = 8`) **and** full column rank of the simultaneous key-equation system hold (including a global full-column-rank uniqueness certificate at combined degree `e_tot` across retained/replayed tile syndrome evidence whenever `e_tot > floor((R - s) / 2)`); the classical Schmidt–Sidorenko–Bossert high-probability failure bound `O(q_F^{-(m(R - s - e) - e + 1)})` (implying the weaker bound `<= O(q_F^{-(R - s - e)})` whenever `(m - 1)(R - s - e) >= e - 1`) strictly assumes **independent uniform nonzero random error** entries across the corrupted support, so correlated or low-rank multi-lane corruptions can return `CHEETAH_UNCORRECTABLE`, and inputs beyond `floor((R - s) / 2)` carry the usual MDS beyond-half-distance codeword-collision caveat. When `s > R`, `recover`, `locate`, and `correct` return `CHEETAH_NEED_MORE_DATA` before decoding (on `locate` and `correct`, when `out_report` is non-`NULL`, `out_report->num_erasures` records `s`; `cheetah_plan_recover` takes no `CheetahErrorReport*` parameter); when `s <= R` with `2e + s > R`, standard bounded-distance decoding either returns `CHEETAH_UNCORRECTABLE` or converges to another valid codeword within radius `floor((R - s) / 2)` (see [math_details.md §5.1](math/06-shard-ec-syndromes.md#51-bounded-distance-mds-decoding-contract-d_min--r--1)). Under the disjointness contract, pre-commit writable overlap validation and Mode-2 replay preflight ensure **zero bytes** of any disjoint caller shard buffer are mutated on failure (`workspace` is scratch and `out_report` may record failure diagnostics), and surviving parity buffers are strictly read-only under `CHEETAH_CORRECT_DATA_ONLY`.
- **Explicit ISA & Non-Temporal Store Policy:** Set `opts.cpu_isa` (default `CHEETAH_ISA_AUTO`), `opts.nt_policy` (`CHEETAH_NT_AUTO`, `CHEETAH_NT_OFF`, `CHEETAH_NT_ALWAYS`), `opts.spin_hold_us` (`0` = default `1,500 us`, `CHEETAH_SPIN_HOLD_OFF` = `0 us`), and inspect the active backend with `cheetah_detected_isa()` / `cheetah_plan_isa(plan)` / `cheetah_isa_name(isa)`.

See [examples/basic_c_api.cpp](../examples/basic_c_api.cpp), [examples/cpp_example.cpp](../examples/cpp_example.cpp), and [examples/multithreaded_example.cpp](../examples/multithreaded_example.cpp) for complete runnable programs.

---

## Sub-Block Witness Scrubbing & Beyond-`floor(R/2)` Bit-Rot Healing (`include/cheetah/scrub.h`)

Whole-shard `cheetah_plan_correct` heals up to `floor(R / 2)` unknown corrupted shards with `0` metadata bytes. When scrubbing SSD/NVMe storage extents partitioned into `4 KiB` sub-blocks (`CHEETAH_SCRUB_DEFAULT_BLOCK_BYTES = 4096`), `#include <cheetah/scrub.h>` (`CHEETAH_2.1` ABI extension) adds three zero-allocation functions:

- `cheetah_plan_scrub_scratch_bytes(plan, shard_bytes, block_bytes, scrub_flags, &ws_bytes)` — queries the `64`-byte-aligned scratch buffer size (`block_bytes = 0` selects `4096 B`).
- `cheetah_plan_witness_generate(plan, stripe_id, shard_bytes, block_bytes, shards, out_tags, NULL, 0)` — computes domain-separated `16 B` (`CheetahWitness128`) `AES128-MMO` tags across all `N = K + R` shards using `AVX-512+VAES`, `AES-NI`, `ARMv8-AES`, or portable scalar (`100%` bit-identical across all ISAs; `16 B / 4096 B = 0.3906%`, matching native NVMe `4096+16 B` metadata sectors).
- `cheetah_plan_scrub_extents(plan, stripe_id, shard_bytes, block_bytes, shards_inout, tags_inout, scrub_flags, &report, ws, ws_bytes)` — scrubs and heals corrupted sub-blocks in place:
  - **Mode A (`tags_inout != NULL`):** Heals up to **`e_data + e_tag <= R` (`2x floor(R/2)`)** silently corrupted drives per `4 KiB` LBA (`4` in `10+4`, `6` in `10+6`, `8` in `32+8`, `16` in `64+16`), short-circuits tag-only bit-rot with **`0 B` shard data rewrite**, and refuses `>= R + 1` mismatches (`CHEETAH_UNCORRECTABLE`) with `0` false writes.
  - **Mode B (`tags_inout == NULL`, `0.000%` tag overhead):** Runs Pass-1 per-LBA localization (`<= floor(R/2)`) and Pass-2 Cross-LBA Suspect-to-Erasure Promotion (`<= R` scattered drives across the stripe, parity-verified across all `R` rows).
  - Pass `CHEETAH_SCRUB_VERIFY_ONLY` for read-only auditing (`0 B` mutated) or `CHEETAH_SCRUB_DATA_ONLY` to skip parity shard/tag rewrites.

```c
#include <cheetah.h>
#include <cheetah/scrub.h>

/* After encoding N = K + R shards (each shard_bytes = M * 4096 B): */
size_t scrub_ws_bytes = 0;
cheetah_plan_scrub_scratch_bytes(plan, shard_bytes, 4096, CHEETAH_SCRUB_DEFAULT, &scrub_ws_bytes);
void* scrub_ws = cheetah_alloc_aligned(scrub_ws_bytes);

/* Generate N * M 16-byte witness tags (0 B workspace needed): */
cheetah_plan_witness_generate(plan, stripe_id, shard_bytes, 4096,
                              (const void* const*)shards, tags, NULL, 0);

/* Later during background scrub: heals up to e_data + e_tag <= R drives per 4 KiB LBA! */
CheetahScrubReport rep;
CheetahResult rc = cheetah_plan_scrub_extents(plan, stripe_id, shard_bytes, 4096,
                                              shards, tags, CHEETAH_SCRUB_DEFAULT,
                                              &rep, scrub_ws, scrub_ws_bytes);
```

---

## Command-Line Tool & Linux Releases

Cheetah ships a standalone reference and research command-line utility (`cheetah`, built by default with `-DCHEETAH_BUILD_CLI=ON` and installed to `bin/cheetah`). Prebuilt portable Linux binaries (statically linked against `libgcc`/`libstdc++`, compiled at baseline ISA with runtime SIMD dispatch, requiring only `glibc >= 2.35`) are published for both **`linux-x86_64`** and **`linux-arm64`** on [GitHub Releases](https://github.com/catid/cheetah/releases):

```bash
# Download and verify a Linux release tarball (set TAG to the release tag and ARCH to x86_64 or arm64)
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

## Verification & Fuzzing

- **Cross-ISA Wire Compatibility:** Bit-identical parity verified across C11/C++20, Python, Rust, Go, WebAssembly ESM, the `cheetah` CLI, and all **10 concrete ISA backends** (`AVX-512+GFNI`, `AVX2+GFNI`, `AVX-512`, `AVX2`, `SSSE3`, `ARMv9 SVE2`, `ARMv8.2 NEON+SHA3`, `ARMv8.0 NEON`, `WASM_SIMD128`, `Scalar`).
- **Fixed-Width Public Types & ISA Isolation:** Public enums use explicit 32-bit widths (`sizeof(CheetahOptions) == 32 B` on LP64 / `28 B` on ILP32, `-fshort-enums` safe), and non-baseline SIMD instructions are strictly isolated inside runtime-dispatched leaf translation units (`30` versioned C ABI exports: `27` `CHEETAH_2.0` + `3` `CHEETAH_2.1`).
- **Opt-In Fuzzing (`CHEETAH_BUILD_FUZZERS=ON`):** Three OSS-Fuzz-ready Clang `libFuzzer` targets (`fuzz_cheetah_c_api`, `fuzz_cheetah_codec`, `fuzz_shard_ec`; see [fuzz/README.md](../fuzz/README.md)) verified under ASan, UBSan, LSan, and TSan with zero crashes, races, leaks, or undefined behavior.
- **Security Policy:** See [SECURITY.md](../SECURITY.md).

---

## License

BSD-3-Clause — see [License.md](../License.md).
