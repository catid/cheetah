package main

import (
	"testing"

	"github.com/catid/cheetah/examples/go/internal/demo"
)

func TestCheetahGoExample(t *testing.T) {
	if err := demo.Run(); err != nil {
		t.Fatalf("demo.Run failed: %v", err)
	}
}
