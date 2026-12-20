# Security Policy

## Supported Versions

Security fixes are maintained on the current `main` branch and the latest published release.

## Reporting a Vulnerability

If you discover a memory safety issue, out-of-bounds access, integer overflow,
undefined behavior, or silent data corruption bug in Cheetah-RS (including the
C/C++ library, CLI, or Python bindings), please report it privately via GitHub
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
- **Buffer contract & all-or-nothing Shard-EC atomicity:** C/C++ callers must
  supply mutually non-overlapping writable shard and workspace buffers
  (`buffer_bytes > 0`, divisible by `cheetah_plan_granularity(plan)` in
  `{1, 2, 4}` B, `<= SIZE_MAX / 4`; 64-byte alignment recommended for peak
  throughput). On
  `cheetah_plan_correct`, Cheetah actively validates writable buffer disjointness
  and preflights Mode-2 replay before crossing the commit boundary so error paths
  never partially overwrite caller shard or `recovered_*` destination buffers
  (under the disjointness contract; `workspace` is scratch and `out_report` is
  left untouched on preflight errors while recording failure diagnostics on
  `CHEETAH_NEED_MORE_DATA` / `CHEETAH_UNCORRECTABLE`). The Python package
  additionally enforces alignment staging and `O(M log M)` write-overlap
  validation automatically, and the Rust and Go bindings encapsulate checked
  slice boundaries.
- **Fixed-width C public types:** Public enums use explicit 32-bit
  `int32_t`/`uint32_t` representations across C99 (fixed-width typedefs) and
  C11/C++20 (paired with compile-time `CHEETAH_STATIC_ASSERT` layout checks,
  `-fshort-enums` safe), preventing cross-compiler struct-size mismatches.
- **Zero-`SIGILL` 7-ISA isolation & build hardening:** Non-baseline SIMD
  instructions (`SSSE3`, `AVX2`, `AVX-512`, `AVX2+GFNI`, `AVX-512+GFNI`, `NEON`)
  are strictly isolated inside pure-POD leaf translation units gated behind
  runtime CPUID/XCR0/HWCAP checks (uniformly requiring `AVX512F+DQ+BW+VL` and
  OS ZMM state saving for both AVX-512 backends). CMake builds pin baseline TUs
  to SSE2 (x86-64) or baseline `ARMv8.0-A` (ARM64), reject `-msse2avx`, and
  disable per-config LTO/IPO ISA bleeding; Python wheel builds (`setup.py`)
  likewise reject inherited `-msse2avx` and append probed baseline SSE2 flags
  when compiling the C extension.
- **Opt-in fuzzing & sanitizer verification:** Opt-in `libFuzzer` harnesses
  under `fuzz/` (`CHEETAH_BUILD_FUZZERS=ON`, `fuzz_smoke` target, covering the C
  API, codecs, and Shard-EC; default `CHEETAH_FUZZER_SANITIZERS=address,undefined`
  with Linux LSan `detect_leaks=1` or a separate `thread` build) and Go native
  fuzz targets (`examples/go/cheetah/cheetah_test.go`) are provided to exercise
  malformed inputs, boundary shapes, alignment/overlap rejection, and sanitizer
  invariants on demand.
