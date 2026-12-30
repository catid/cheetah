package main

import (
	"testing"

	"github.com/catid/cheetah/bindings/go/internal/demo"
)

func TestCheetahGoExample(t *testing.T) {
	if err := demo.Run(); err != nil {
		t.Fatalf("demo.Run failed: %v", err)
	}
}
