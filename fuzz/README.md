# Cheetah-RS `libFuzzer` + Sanitizer Suite

This directory contains three OSS-Fuzz-ready `libFuzzer` targets covering the Cheetah C API, within-engine cross-ISA differential parity, and ShardEC errors-and-erasures correction atomicity.

## Targets

| Target | Source | Coverage |
| --- | --- | --- |
| `fuzz_cheetah_c_api` | [fuzz_cheetah_c_api.cpp](fuzz_cheetah_c_api.cpp) | All 27 `CHEETAH_2.0` exported `cheetah_*` C functions in `include/cheetah.h` under hostile and valid lifecycle inputs: zero/overflowing `(K, R, shard_bytes)`, misaligned/NULL/near-`UINTPTR_MAX` wrapping/overlapping pointers and workspaces, invalid `CheetahOptions` / enum values (`CHEETAH_ISA_SCALAR..CHEETAH_ISA_SVE2` and out-of-range enums), undersized workspaces, hostile `CheetahErrorReport` layouts and `CHEETAH_REPORT_TRUNCATED`, rejection-time before/after buffer immutability snapshots, read-only input deduplication, `CHEETAH_FLAG_PREVALIDATED`, `CHEETAH_CORRECT_COLLABORATIVE_IRS`, unsorted/duplicate mixed `REPLACE`/`DELTA` and `GF(2^32)` (`N > 65536`) parity updates, cross-size (`S1 -> S2`) plan reuse, shared `CheetahThreadPool`, and concurrent `const CheetahPlan*` calls |
| `fuzz_cheetah_codec` | [fuzz_cheetah_codec.cpp](fuzz_cheetah_codec.cpp) | Within-engine cross-ISA differential parity across every supported host ISA (`SCALAR`, `SSSE3`, `AVX2`, `AVX512`, `AVX2_GFNI`, `AVX512_GFNI`, `NEON`, `NEON_SHA3`, `SVE2`) and `1T` vs multi-thread execution; spans Direct GF8/GF16 (RAID-5, RAID-6, Cauchy), GF8/GF16/GF32 LCH HighRate/LowRate/Spillover, `S in {64, 128, 192, 256, 320, 512, 1024, 4096}` (incl. GF32 `64 B [16 B x 4]` tails and `>= 1024 B` paths), non-prefix `v != 0` parity erasures, and `CHEETAH_RECOVER_DATA_ONLY` / `CHEETAH_RECOVER_ALL` |
| `fuzz_shard_ec` | [fuzz_shard_ec.cpp](fuzz_shard_ec.cpp) | `cheetah_plan_verify`, `cheetah_plan_locate`, and `cheetah_plan_correct` across GF8/GF16/GF32, all generator families, Mode-1 and Mode-2 multi-tile stripes, `e=1, s=0, R>=3` fastpaths, `e>=2`, mixed erasures + errors (`2e + s <= R`), and adversarial uncorrectable / split-tile corruptions (`2e + s > R`), enforcing 100% exact recovery on correctable stripes and strict zero-partial-write atomicity on every error status |

All targets link against `cheetah_fuzz_lib` configured in [cmake/fuzz.cmake](../cmake/fuzz.cmake). `cheetah_fuzz_lib` is built from `CHEETAH_BASELINE_SOURCES` and `CHEETAH_SIMD_LEAF_SOURCES` with `UNITY_BUILD OFF` and IPO/LTO disabled so baseline translation units keep strict x86-64 SSE2 flags (`-march=x86-64 -mno-*`) while SIMD leaf translation units retain their exact per-file ISA flags.

## Requirements

- POSIX/GNU-driver Clang with `libFuzzer`, AddressSanitizer, and UndefinedBehaviorSanitizer runtimes (e.g. `clang++-20`).
- CMake 3.20+.

`CHEETAH_BUILD_FUZZERS` defaults to `OFF`, so standard GCC, Clang, and MSVC builds are completely unaffected.

## Building & Running Deterministic Smoke Tests

```bash
cmake -S . -B build-fuzz \
    -DCMAKE_CXX_COMPILER=clang++-20 \
    -DCHEETAH_BUILD_FUZZERS=ON
cmake --build build-fuzz -j
```

By default, fuzz targets and `cheetah_fuzz_lib` compile with `-fsanitize=fuzzer-no-link,address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -gline-tables-only -O2` and link with `-fsanitize=fuzzer,address,undefined -fno-sanitize-recover=all`.

Run the deterministic smoke suite (`-seed=1 -runs=200` per target by default; override via `-DCHEETAH_FUZZ_SMOKE_RUNS=N`):

```bash
# Via CTest
ctest --test-dir build-fuzz -R "_smoke$" --output-on-failure

# Or via the convenience build target
cmake --build build-fuzz --target fuzz_smoke
```

## Multi-Core Fuzzing Campaigns

Create a persistent corpus directory per target and run multi-core campaigns:

```bash
mkdir -p /tmp/cheetah-corpus/{c_api,codec,shard_ec}

export ASAN_OPTIONS="detect_leaks=1:halt_on_error=1:abort_on_error=1"
export UBSAN_OPTIONS="print_stacktrace=1:halt_on_error=1"

./build-fuzz/fuzz_cheetah_c_api /tmp/cheetah-corpus/c_api    -workers=4 -jobs=4 -max_total_time=60
./build-fuzz/fuzz_cheetah_codec /tmp/cheetah-corpus/codec    -workers=4 -jobs=4 -max_total_time=60
./build-fuzz/fuzz_shard_ec      /tmp/cheetah-corpus/shard_ec -workers=4 -jobs=4 -max_total_time=60
```

(The paths above assume a single-config generator such as Unix Makefiles or Ninja; on multi-config generators such as `Ninja Multi-Config`, executables live under `./build-fuzz/<Config>/fuzz_*`.)

To minimize a corpus into a compact coverage-preserving seed directory:

```bash
mkdir -p /tmp/cheetah-corpus/codec-min
./build-fuzz/fuzz_cheetah_codec -merge=1 /tmp/cheetah-corpus/codec-min /tmp/cheetah-corpus/codec
```

## Sanitizer Overrides & OSS-Fuzz Integration (`$LIB_FUZZING_ENGINE`)

Override the default sanitizer list via `-DCHEETAH_FUZZER_SANITIZERS=...` (for example, UBSan-only):

```bash
cmake -S . -B build-fuzz-ubsan \
    -DCMAKE_CXX_COMPILER=clang++-20 \
    -DCHEETAH_BUILD_FUZZERS=ON \
    -DCHEETAH_FUZZER_SANITIZERS="undefined"
cmake --build build-fuzz-ubsan --target fuzz_cheetah_c_api fuzz_cheetah_codec fuzz_shard_ec -j
```

[cmake/fuzz.cmake](../cmake/fuzz.cmake) automatically honors OSS-Fuzz `$LIB_FUZZING_ENGINE` and explicit `CHEETAH_FUZZ_LINK_FLAGS` / `CHEETAH_FUZZ_COMPILE_FLAGS` (with link precedence `CHEETAH_FUZZ_LINK_FLAGS` > `$LIB_FUZZING_ENGINE` > `CHEETAH_FUZZER_SANITIZERS`) without injecting conflicting sanitizer flags when `$CXXFLAGS` already carries sanitizer or coverage instrumentation:

```bash
cmake -S . -B "$WORK/build-fuzz" \
    -DCMAKE_CXX_COMPILER="$CXX" \
    -DCMAKE_CXX_FLAGS="$CXXFLAGS" \
    -DCHEETAH_BUILD_TESTS=OFF \
    -DCHEETAH_BUILD_EXAMPLES=OFF \
    -DCHEETAH_BUILD_CLI=OFF \
    -DCHEETAH_BUILD_FUZZERS=ON
cmake --build "$WORK/build-fuzz" --target fuzz_cheetah_c_api fuzz_cheetah_codec fuzz_shard_ec -j
cp "$WORK/build-fuzz"/fuzz_{cheetah_c_api,cheetah_codec,shard_ec} "$OUT/"
```

## ThreadSanitizer (TSan) Corpus Replay

Because AddressSanitizer and ThreadSanitizer are mutually exclusive, build a separate TSan configuration to replay an evolved corpus under `-fsanitize=thread` and verify data-race freedom across multi-threaded plans and concurrent `const CheetahPlan*` calls:

```bash
cmake -S . -B build-fuzz-tsan \
    -DCMAKE_CXX_COMPILER=clang++-20 \
    -DCHEETAH_BUILD_TESTS=OFF \
    -DCHEETAH_BUILD_EXAMPLES=OFF \
    -DCHEETAH_BUILD_CLI=OFF \
    -DCHEETAH_BUILD_FUZZERS=ON \
    -DCHEETAH_FUZZER_SANITIZERS="thread"
cmake --build build-fuzz-tsan --target fuzz_cheetah_c_api fuzz_cheetah_codec fuzz_shard_ec -j

TSAN_OPTIONS="halt_on_error=1:second_deadlock_stack=1" \
    setarch x86_64 -R ./build-fuzz-tsan/fuzz_cheetah_c_api -runs=0 /tmp/cheetah-corpus/c_api
TSAN_OPTIONS="halt_on_error=1:second_deadlock_stack=1" \
    setarch x86_64 -R ./build-fuzz-tsan/fuzz_cheetah_codec -runs=0 /tmp/cheetah-corpus/codec
TSAN_OPTIONS="halt_on_error=1:second_deadlock_stack=1" \
    setarch x86_64 -R ./build-fuzz-tsan/fuzz_shard_ec      -runs=0 /tmp/cheetah-corpus/shard_ec
```

(`setarch x86_64 -R` avoids Linux high-entropy ASLR shadow-mapping conflicts with TSan.)

## Reproducing & Minimizing Crashes

```bash
# Replay a crash artifact
./build-fuzz/fuzz_shard_ec ./crash-<sha1>

# Minimize a crashing input
./build-fuzz/fuzz_shard_ec -minimize_crash=1 -max_total_time=30 ./crash-<sha1>
```
