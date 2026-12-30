# Security Policy

## Supported Versions

Security fixes are maintained on the current `main` branch and the latest published release.

## Reporting a Vulnerability

If you discover a memory safety issue, out-of-bounds access, integer overflow,
undefined behavior, or silent data corruption bug in Cheetah-RS (including the
C/C++ library, CLI, or Rust, Go, and Python bindings), please report it privately via GitHub
Security Advisories on `https://github.com/catid/cheetah/security/advisories`
rather than opening a public issue.

Please include:
- Exact `(K, R, shard_bytes)` parameters, engine, ISA, and thread count.
- Minimal reproduction code or CLI command.
- Compiler, OS, and CPU architecture details.

## Security & Robustness Notes for Integrators

- **Not a cryptographic MAC:** Reed-Solomon parity detects and corrects random or
  accidental bit/shard corruptions up to the MDS bound (`2*e + s <= R`), not
  adversarial forgery by an attacker who can rewrite both data and parity. Pair
  Cheetah-RS with a cryptographic MAC or authenticated encryption (e.g.,
  HMAC-SHA256, keyed BLAKE3, AEAD such as AES-GCM or ChaCha20-Poly1305, or a
  hash stored in a separately signed/trusted manifest) when threat models
  include malicious tampering.
- **Shard vs. workspace alignment & disjointness contract:**
  - *Shard lengths & 1-byte pointer alignment:* `shard_bytes` must satisfy
    `0 < shard_bytes <= SIZE_MAX / 4` and be a multiple of
    `cheetah_plan_granularity(plan)` (`1 B` for `R == 0` and `GF(2^8)`, `2 B` for
    `GF(2^16)`, `4 B` for `GF(2^32)`). Caller data, parity, and delta shard
    pointers accept arbitrary **1-byte alignment** (64-byte alignment is
    recommended for large-slab non-temporal streaming stores).
  - *Mandatory 64-byte workspace alignment:* Every non-`NULL` `workspace` pointer
    MUST be aligned to `CHEETAH_ALIGNMENT` (`64` bytes), returning
    `CHEETAH_BAD_ALIGNMENT` otherwise. Passing `workspace == NULL` with
    `workspace_bytes == 0` is valid whenever `cheetah_plan_scratch_bytes()`
    reports `*out_bytes == 0`.
  - *Non-overlap (`recover` vs. in-place `correct` / `update_parity`) & trusted `CHEETAH_FLAG_PREVALIDATED` fastpath:*
    - In `cheetah_plan_encode` and `cheetah_plan_recover`, writable output shard
      buffers (`recovery_data[0..R-1]` on `encode`; or reconstructed erased
      destination slots `shards[i]` with `erased[i] != 0` on `recover`,
      excluding unreconstructed erased parity slots `i >= K` when
      `CHEETAH_RECOVER_DATA_ONLY` is set, which are never written and may be
      `NULL`) must be pairwise disjoint and disjoint from every
      surviving/readable input shard buffer (read-only input shards may alias
      one another, e.g., zero-page deduplication).
    - In `cheetah_plan_update_parity`, `recovery_data[0..R-1]` parity buffers
      are read and updated in place: they must be pairwise disjoint and
      disjoint from every `updates[u].old_data` and `updates[u].new_data`
      payload buffer (read-only `old_data`/`new_data` inputs may alias one
      another).
    - In `cheetah_plan_correct`, surviving corrupted shard slots are
      **intentionally read and repaired in place** within `shards[0..K+R-1]`,
      while reconstructed erased slots `erased[i] != 0` are written into
      `shards[i]` (under `CHEETAH_CORRECT_DATA_ONLY`, surviving parity slots
      `i >= K` are strictly read-only and erased parity slots `i >= K` with
      `erased[i] != 0` are unreconstructed and may be `NULL`): every writable
      candidate shard slot (surviving data slots, surviving parity slots unless
      `CHEETAH_CORRECT_DATA_ONLY` is set, and reconstructed erased slots — i.e.,
      all `erased[i] != 0` except `i >= K` under `CHEETAH_CORRECT_DATA_ONLY`)
      must be **pairwise disjoint from all other non-`NULL` shard slots**.
    - Across all calls (`encode`, `recover`, `verify`, `locate`, `correct`, and
      `update_parity`), **every writable shard/parity destination buffer**,
      `workspace`, `out_valid`, `out_report`, and `out_report->error_indices`
      must be pairwise non-overlapping and disjoint from `plan` (and its
      internal state/tables/thread pool), every read-only input/update payload
      buffer (except the same-slot in-place read/write buffers explicitly noted
      above for `correct` and `update_parity`), and all caller
      descriptor/pointer/mask/update/report metadata arrays (`original_data`,
      `recovery_data`, `shards`, `erased`, and `updates`). Passing
      `CHEETAH_FLAG_PREVALIDATED` skips runtime overlap verification on hot
      paths and MUST only be used when the caller has already enforced these
      full validity, alignment, and disjointness invariants.
  - *Concurrency & shared-pool lifetime:* `const CheetahPlan*` is immutable and
    lock-free across concurrent threads, provided each concurrent call supplies
    disjoint writable output buffers, `out_valid`/`out_report` structs, and its
    own per-call `Scratch` / `workspace` buffer. Any non-owned
    `CheetahOptions.pool` (`CheetahThreadPool*`) must outlive every `CheetahPlan`
    created with it.
  - *All-or-nothing Shard-EC failure immutability:* Under the disjointness
    contract, `cheetah_plan_correct` validates writable disjointness and
    preflights Mode-2 replay before crossing the commit boundary so failed calls
    never mutate disjoint caller shard buffers (`workspace` is scratch, and
    `out_report` is untouched on preflight errors while recording failure
    diagnostics such as `num_erasures` on `CHEETAH_NEED_MORE_DATA` /
    `CHEETAH_UNCORRECTABLE`). The Python, Rust, and Go bindings pin PEP 3118 /
    Rust slice / `runtime.Pinner` buffers directly and delegate write-overlap
    validation to C `cheetah_plan_*`.
- **Fixed-width C public types:** Public enums use explicit 32-bit
  `int32_t`/`uint32_t` representations across C99 (fixed-width typedefs) and
  C11/C++20 (paired with compile-time `CHEETAH_STATIC_ASSERT` layout checks:
  `CheetahOptions` `32 B` LP64/LLP64 vs `28 B` ILP32, `CheetahErrorReport` `24 B`
  vs `20 B`, `CheetahParityUpdate` `24 B` vs `12 B`, `-fshort-enums` safe),
  preventing cross-compiler struct-size mismatches.
- **Runtime dispatch for nine native backends** includes scalar, five x86
  backends (`SSSE3`, `AVX2`, `AVX-512`, `AVX2+GFNI`, `AVX-512+GFNI`) and three
  Arm backends (`NEON`, `NEON_SHA3`, `SVE2`). WebAssembly SIMD128 is the tenth
  backend. Native builds isolate SIMD kernels in separate translation units
  and check CPUID/XCR0 or HWCAP at runtime. Both AVX-512 backends require
  `AVX512F+DQ+BW+VL` and OS support for saving ZMM state. CMake builds pin baseline TUs
  to SSE2 (x86-64) or baseline `ARMv8.0-A` (ARM64), reject `-msse2avx`, and
  disable per-config LTO/IPO. Python wheel builds (`setup.py`)
  likewise reject inherited `-msse2avx` and append probed baseline SSE2 flags
  when compiling the C extension.
- **Opt-in fuzzing & sanitizer verification:** Three Clang `libFuzzer` harnesses
  under `fuzz/` (`CHEETAH_BUILD_FUZZERS=ON`, `fuzz_smoke` target:
  `fuzz_cheetah_c_api`, `fuzz_cheetah_codec`, and `fuzz_shard_ec`; default
  `CHEETAH_FUZZER_SANITIZERS=address,undefined` with Linux LSan `detect_leaks=1`
  or a separate `thread` build), paired with C/C++, Rust, Go (`go test -race` &
  `GOEXPERIMENT=cgocheck2`), and Python (`pytest`) test suites, exercise
  malformed inputs, boundary shapes, alignment/overlap rejection, and sanitizer
  invariants on demand.
