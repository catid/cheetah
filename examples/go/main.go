// Self-contained Go cgo demo entrypoint for Cheetah-RS.
//
// For reusable Go bindings, import "github.com/catid/cheetah/examples/go/cheetah".
// This root main package preserves `go run .` compatibility alongside `go run ./cmd/demo`.
package main

import (
	"fmt"
	"os"

	"github.com/catid/cheetah/examples/go/internal/demo"
)

func main() {
	if err := demo.Run(); err != nil {
		fmt.Fprintf(os.Stderr, "cheetah demo failed: %v\n", err)
		os.Exit(1)
	}
}
