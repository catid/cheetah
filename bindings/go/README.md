# Go Bindings for Cheetah-RS (`CHEETAH_2.0`)

Safe, zero-dependency cgo bindings (`v3.0.0`, `27`-symbol `CHEETAH_2.0` ABI) for Cheetah-RS MDS Reed-Solomon erasure coding, shard-level error correction (`Shard-EC`), and incremental `O(R * S)` parity updates.

## Highlights

- **Reusable `cheetah.Scratch` (`0 allocs/op`)**: Pre-allocates C workspace and pointer/mask staging slabs once per worker goroutine.
- **Shared `cheetah.ThreadPool`**: Share one topology-aware worker pool across many immutable, lock-free `*cheetah.Plan` instances.
- **Unified `(shards, erased []bool)` API**: Across `Recover` / `RecoverBytes`, `Locate` / `LocateBytes`, and `Correct` / `CorrectBytes`, plus `(bool, error)` `Verify` / `VerifyBytes` and auto-sorting / duplicate-coalescing `UpdateParity` / `UpdateParityBytes`.
- **100% `GOEXPERIMENT=cgocheck2` & `-race` clean**.
