# Cheetah-RS Go Package, Demo & Fuzz Suite (`cgo`)

Self-contained, zero-dependency Go package (`examples/go/cheetah`), demo binaries
(`examples/go/cmd/demo` and root `go run .`), unit tests, and native Go fuzz targets
calling the Cheetah-RS C11 API (`include/cheetah.h`).

## Package Layout

- `cheetah/`: Reusable `package cheetah` (`github.com/catid/cheetah/examples/go/cheetah`)
  exposing thread-safe `*Plan`, 64-byte aligned C-backed `*AlignedBuf`, `Options`,
  `Engine`, `CpuIsa` (including `CpuIsaAVX512 = 7`), `ErrorReport`, checked
  `size_t`/integer allocation helpers, unit tests, golden wire-vector verification,
  and native fuzz targets (`FuzzCheetahRoundTrip`, `FuzzCheetahCorrect`).
- `cmd/demo/`: Standalone demo binary (`go run ./cmd/demo`).
- `main.go` / `cheetah_test.go`: Root demo compatibility entrypoint (`go run .`).

## Build, Test & Fuzz

1. Build `libcheetah.a` from the repository root:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target cheetah -j
```

2. Run demo, unit tests, race detector, `cgocheck2`, and fuzz targets inside `examples/go/`:

```bash
cd examples/go
go run ./cmd/demo
go test -v ./...
go test -race ./...
GOEXPERIMENT=cgocheck2 go test ./...
go test -fuzz=FuzzCheetahRoundTrip -fuzztime=5s ./cheetah
go test -fuzz=FuzzCheetahCorrect -fuzztime=5s ./cheetah
```

To link against a custom build directory instead of `../../build`, pass the
`cheetah_custom_cgo` build tag with `CGO_LDFLAGS`:

```bash
CGO_LDFLAGS="-L/path/to/your/build -lcheetah -lstdc++ -lpthread -lm" \
  go test -tags cheetah_custom_cgo -race -v ./...
```
