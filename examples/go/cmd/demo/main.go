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
