# Cheetah for Go

Four one-byte data shards hold `11 22 33 44` in hex. The default `4+2` plan adds `44 83`. If the middle two shards go missing, their positions and the four surviving bytes are enough to recover `22 33`.

## How do I try it?

Use Go 1.22 or newer with cgo enabled, a C compiler and the [native build tools](../../docs/USAGE.md#how-do-i-build-it). From the repository root, build the library first. The Go package looks for headers under `include/` and the library under `build/`.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
cd bindings/go
go test ./...
go run ./cmd/demo
```

Run the following program from `bindings/go` with `go run /tmp/recover.go` after saving it to that path. Import the `cheetah` subpackage. The module root contains a demo.

```go
package main

import (
    "fmt"

    "github.com/catid/cheetah/bindings/go/cheetah"
)

func check(err error) {
    if err != nil {
        panic(err)
    }
}

func main() {
    plan, err := cheetah.NewPlan(4, 2, nil)
    check(err)
    defer plan.Close()
    scratch, err := cheetah.NewScratch(plan, 1)
    check(err)
    defer scratch.Close()

    shards := [][]byte{{0x11}, {0x22}, {0x33}, {0x44}, {0}, {0}}
    data, parity := shards[:4], shards[4:]
    check(plan.EncodeBytes(data, parity, scratch))

    shards[1][0], shards[2][0] = 0, 0
    erased := []bool{false, true, true, false, false, false}
    check(plan.RecoverBytes(shards, erased, cheetah.RecoverAll, scratch))
    ok, err := plan.VerifyBytes(data, parity, scratch)
    check(err)
    fmt.Printf("%x %x %t\n", data[1], data[2], ok) // 22 33 true
}
```

Keep all data shards first, then parity. Each shard needs the same positive length, divisible by `plan.Granularity()`. Only the mask tells the decoder what is missing. A byte of zero is valid data.

## Which operation fits?

| What you know | Method | Result |
|---|---|---|
| You have the originals | `EncodeBytes` | Fills your parity slices. |
| You want a consistency check | `VerifyBytes` | A mismatch returns `false, nil`. Check the error first. |
| You trust all survivors | `RecoverBytes` | Fills the missing destinations marked `true`. |
| Some survivors may be wrong | `LocateBytes` / `CorrectBytes` | Reports unknown positions, with in-place repair on correction. |
| A few originals changed | `UpdateParityBytes` | Applies `ReplaceUpdate` or `DeltaUpdate` entries to existing parity. |
| Damage varies along each shard | `WitnessGenerateBytes` / `ScrubExtentsBytes` | Generates tags or checks and repairs matching block offsets. |

Recovery needs one mask entry per shard. With `RecoverDataOnly` you may leave missing parity slices nil. Erased parity still uses part of the budget. For location or correction, a nil mask means no known erasures. The usual guarantee is `2 × unknown errors + erasures ≤ R`.

Use separate destination buffers. After a successful update, apply the corresponding data changes yourself. For example, `cheetah.DeltaUpdate(1, []byte{0x01})` changes the parity for `22 → 23` to `45 81` in this stripe.

## How do I scrub a shard?

Use the same block size for `WitnessGenerateBytes` and `ScrubExtentsBytes`. Choose **4 KiB** when it divides the shard length. Otherwise use a power of two that divides the length, with a minimum of 64 B.

For `PHILCH32` shards longer than 64 B, the safe minimum is **128 B**. Splitting a 128 B group into two 64 B blocks changes the symbol layout. If no suitable size divides the shard, check and repair whole shards instead.

A scrub commits repairs one block position at a time. If `errors.Is(err, cheetah.ErrUncorrectable)`, earlier blocks can already be healed. Check `report.UncorrectableBlocks` for the remaining count and `report.BytesRewritten` for the shard and tag bytes written. Pass `cheetah.ScrubVerifyOnly` for a read-only preview.

## Which buffers can I reuse?

- **Go slices** work with the `Bytes` methods. The wrapper pins their backing memory for each native call. Keep it stable until the call returns.
- **C-owned memory** from `NewAlignedBuf` works with `Encode`, `Recover` and the other methods that take an explicit shard size. Use `WithBytes` for a temporary view or `CloneBytes` for an independent copy. A `Bytes()` view needs its owner to stay live and open.
- **Scratch** holds native workspace and reusable arrays. `NewScratch` prepares the six core operations with capacity for up to `K` updates. `NewScratchOps` lets you narrow that request. Scrubbing has its own `ScrubScratchBytes` query. An undersized scratch may grow.

With a supplied scratch, `LocateReport.ErrorIndices` borrows storage until the next locate or correct call on that scratch, or until it closes. Copy it to keep it. For caller-owned storage, pass a `[]uint32` to `LocateBytesInto` or `LocateInto` and check `Written` and `Truncated`.

Share a plan across goroutines with separate scratch and writable buffers per call. The default plan uses one thread. Set `Options.AutoThreads` for automatic sizing, or use `Options.Pool` to share a `ThreadPool` across plans. Close resources after their last use.

<details>
<summary>How do I link an installed library or check cgo usage?</summary>

The `cheetah_custom_cgo` build tag disables the default linker flags. Supply the matching headers and library with cgo flags. For example, from `bindings/go` on Linux with an installation under `/opt/cheetah`, run

```sh
CGO_CFLAGS="-I/opt/cheetah/include" \
CGO_LDFLAGS="-L/opt/cheetah/lib -Wl,-rpath,/opt/cheetah/lib -lcheetah -lstdc++ -lpthread -lm" \
go test -tags cheetah_custom_cgo ./...
```

For additional checks on a supported host, run `GOEXPERIMENT=cgocheck2 go test ./...` and `go test -race ./...` separately.

</details>

See the [slice methods](cheetah/bytes.go), [plan and buffer types](cheetah/cheetah.go), [wire format](../../codec_details.md) and [scrub limits](../../docs/USAGE.md#how-do-i-scrub-part-of-a-shard).
