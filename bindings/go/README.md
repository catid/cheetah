# Cheetah-RS Go Bindings (`bindings/go`)

Self-contained, zero-dependency Go (`cgo`) bindings for Cheetah-RS (`CHEETAH_1.0` + `CHEETAH_1.1`):

- **`github.com/catid/cheetah/bindings/go/cheetah`**:
  - Zero-copy `runtime.Pinner` slice API (`EncodeBytes`, `DecodeBytes`, `VerifyBytes`, `LocateErrorsBytes`, `CorrectInPlaceBytes`, `UpdateParityBytes`, `UpdateParityDeltaBytes`, `UpdateParityBatchBytes`) supporting arbitrary 1-byte alignment and odd shard sizes (`S % plan.Granularity() == 0`).
  - Preserves 64-byte aligned `*AlignedBuf` API (`Encode`, `Decode`, `DecodeAll`, `Verify`, `Locate`, `Correct`).
  - Strictly clean under `-race` and `GOEXPERIMENT=cgocheck2`.
- **`cmd/demo`** (and root `go run .`): Unified 5-stage demo (Solana Agave `32+32` unaligned `923/987/1228 B`, single & batch incremental `update_parity`, `16+6` `Shard-EC`, and Tower `GF(2^16)` / `GF(2^32)`).

## Build & Test

```bash
# 1. Build libcheetah from repository root:
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target cheetah -j

# 2. Run tests, race detector, cgocheck2, and demo inside bindings/go/:
cd bindings/go
go vet ./...
go test -v -race ./...
GOEXPERIMENT=cgocheck2 go test -count=1 ./...
go run ./cmd/demo
```
