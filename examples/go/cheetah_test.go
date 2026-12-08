package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

type wireVectorFile struct {
	FormatVersion int          `json:"format_version"`
	Vectors       []wireVector `json:"vectors"`
}

type wireVector struct {
	Name            string `json:"name"`
	Engine          string `json:"engine"`
	ResolvedEngine  string `json:"resolved_engine"`
	K               int    `json:"k"`
	R               int    `json:"r"`
	ShardBytes      int    `json:"shard_bytes"`
	Seed            int    `json:"seed"`
	ParitySHA256    string `json:"parity_sha256"`
	ParityHead32Hex string `json:"parity_head32_hex"`
	ParityTail32Hex string `json:"parity_tail32_hex"`
	ParityHex       string `json:"parity_hex"`
}

func TestCheetahGoExample(t *testing.T) {
	if err := runDemo(); err != nil {
		t.Fatalf("runDemo failed: %v", err)
	}
}

func TestFrozenGoldenWireVectors(t *testing.T) {
	raw, err := os.ReadFile(filepath.Join("..", "..", "tests", "wire_vectors.json"))
	if err != nil {
		t.Fatalf("failed to read wire_vectors.json: %v", err)
	}
	var doc wireVectorFile
	if err := json.Unmarshal(raw, &doc); err != nil {
		t.Fatalf("failed to parse wire_vectors.json: %v", err)
	}
	if len(doc.Vectors) == 0 {
		t.Fatalf("wire_vectors.json contains no vectors")
	}

	for _, v := range doc.Vectors {
		got, resolved, err := encodeDeterministicVector(v.Engine, v.K, v.R, v.ShardBytes, v.Seed)
		if err != nil {
			t.Fatalf("vector %s encode failed: %v", v.Name, err)
		}
		if resolved != v.ResolvedEngine {
			t.Fatalf("vector %s resolved engine %q != expected %q", v.Name, resolved, v.ResolvedEngine)
		}
		sum := sha256.Sum256(got)
		gotSHA := hex.EncodeToString(sum[:])
		if gotSHA != v.ParitySHA256 {
			t.Fatalf("vector %s sha256 mismatch: got %s want %s", v.Name, gotSHA, v.ParitySHA256)
		}
		if len(got) >= 32 {
			if hex.EncodeToString(got[:32]) != v.ParityHead32Hex {
				t.Fatalf("vector %s head32 mismatch", v.Name)
			}
			if hex.EncodeToString(got[len(got)-32:]) != v.ParityTail32Hex {
				t.Fatalf("vector %s tail32 mismatch", v.Name)
			}
		}
		if v.ParityHex != "" && hex.EncodeToString(got) != v.ParityHex {
			t.Fatalf("vector %s full parity hex mismatch", v.Name)
		}
	}
}
