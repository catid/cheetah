# Go Bindings for Cheetah-RS (`CHEETAH_2.0` / `CHEETAH_2.1`)

Safe, zero-dependency cgo bindings (`v3.1.0`, `CHEETAH_2.0` / `CHEETAH_2.1` ABI) for Cheetah-RS MDS Reed-Solomon erasure coding, shard-level error correction (`Shard-EC`), and incremental `O(R * S)` parity updates.

## Highlights

- **Zero-Allocation Hot Path (`0 B/op, 0 allocs/op` with `AlignedBuf` + `Scratch`)**: Pre-allocating C workspace and pointer/mask/update staging slabs in a per-goroutine `*cheetah.Scratch` achieves strict `0 allocs/op` across `AlignedBuf` methods (`Encode`, `Recover`, `Verify`, `Locate`, `LocateInto`, `Correct`, `UpdateParity`). Standard Go `[][]byte` methods (`*Bytes`) reuse the same C slabs (`0` C-heap allocations/op) while pinning Go slices via `runtime.Pinner`.
- **Shared `cheetah.ThreadPool`**: Share one topology-aware worker pool across many immutable, lock-free `*cheetah.Plan` instances (each concurrent goroutine supplies its own `*cheetah.Scratch`).
- **Unified `(shards, erased []bool)` API**: Across `Recover` / `RecoverBytes`, `Locate` / `LocateBytes`, and `Correct` / `CorrectBytes`, plus `(bool, error)` `Verify` / `VerifyBytes` and auto-sorting / duplicate-coalescing `UpdateParity` / `UpdateParityBytes`.
- **100% `GOEXPERIMENT=cgocheck2` & `-race` clean** (keep `*cheetah.AlignedBuf` live and unclosed while accessing zero-copy `AlignedBuf.Bytes()` views, or use `WithBytes` / `CloneBytes`).
