# Security Policy

## Supported Versions

| Version | Supported |
| ------- | --------- |
| 2.1.x   | Yes       |
| 2.0.x   | Security fixes only |
| < 2.0   | No        |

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
- **Buffer contract:** C/C++ callers must supply 64-byte aligned, mutually
  non-overlapping writable shard and workspace buffers (`buffer_bytes` a
  multiple of 64, `<= SIZE_MAX / 4`). The Python package enforces alignment
  staging and `O(M log M)` write-overlap validation automatically.
- **Zero-`SIGILL` ISA isolation:** Non-baseline SIMD instructions (`SSSE3`,
  `AVX2`, `AVX2+GFNI`, `AVX-512+GFNI`, `NEON`) are strictly isolated inside
  pure-POD leaf translation units gated behind runtime CPUID/XCR0/HWCAP checks.
