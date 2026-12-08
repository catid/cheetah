# Cheetah-RS Go cgo Example

Self-contained Go example calling the Cheetah-RS C11 API (`include/cheetah.h`)
via `cgo` with **zero external Go module dependencies**. All Go files (`go.mod`,
`main.go`, `cheetah_test.go`) are localized inside `examples/go/` and are
completely optional for C/C++ builds.

## Build & Run

1. Build `libcheetah.a` from the repository root:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target cheetah -j
```

2. Run or test the Go example inside `examples/go/`:

```bash
cd examples/go
go run .
go test -v ./...
```

If you built `libcheetah.a` in a custom directory instead of `build/`, pass it via `CGO_LDFLAGS`:

```bash
CGO_LDFLAGS="-L/path/to/your/build" go test -v ./...
```
