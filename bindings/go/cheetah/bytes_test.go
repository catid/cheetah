package cheetah_test

import (
	"bytes"
	"errors"
	"testing"

	"github.com/catid/cheetah/bindings/go/cheetah"
)

func TestBytesUnsortedDuplicateUpdatesAndCollaborativeIRS(t *testing.T) {
	const k, r, s = 10, 6, 333
	plan, err := cheetah.NewPlan(k, r, nil)
	if err != nil {
		t.Fatalf("NewPlan: %v", err)
	}
	defer plan.Close()

	sc, err := cheetah.NewScratch(plan, s)
	if err != nil {
		t.Fatalf("NewScratch: %v", err)
	}
	defer sc.Close()

	shards := make([][]byte, k+r)
	for i := range shards {
		shards[i] = make([]byte, s)
		if i < k {
			fillBuf(shards[i], i, 4242)
		}
	}
	if err := plan.EncodeBytes(shards[:k], shards[k:], sc); err != nil {
		t.Fatalf("EncodeBytes: %v", err)
	}

	// Unsorted + duplicate-index mixed Replace + Delta updates (C-27)!
	old7 := append([]byte(nil), shards[7]...)
	new7 := make([]byte, s)
	fillBuf(new7, 7, 9001)
	copy(shards[7], new7)

	dlt2 := make([]byte, s)
	fillBuf(dlt2, 2, 9002)
	for b := 0; b < s; b++ {
		shards[2][b] ^= dlt2[b]
	}

	dlt7Dup := make([]byte, s)
	fillBuf(dlt7Dup, 7, 9003)
	for b := 0; b < s; b++ {
		shards[7][b] ^= dlt7Dup[b]
	}

	upds := []cheetah.ParityUpdate{
		cheetah.ReplaceUpdate(7, old7, new7),
		cheetah.DeltaUpdate(2, dlt2),
		cheetah.DeltaUpdate(7, dlt7Dup),
	}
	if err := plan.UpdateParityBytes(upds, shards[k:], sc); err != nil {
		t.Fatalf("UpdateParityBytes(unsorted+dup): %v", err)
	}
	ok, err := plan.VerifyBytes(shards[:k], shards[k:], sc)
	if err != nil || !ok {
		t.Fatalf("VerifyBytes after update: ok=%v err=%v", ok, err)
	}

	golden := make([][]byte, k+r)
	for i := range shards {
		golden[i] = append([]byte(nil), shards[i]...)
	}

	// Corrupt 5 shards (e = 5 = R - 1 > R/2): standard CorrectBytes -> ErrUncorrectable,
	// CorrectCollaborativeIRS -> exact 5-shard recovery!
	bad5 := []int{0, 3, 5, 9, 13}
	for idx, slot := range bad5 {
		fillBuf(shards[slot], slot, 88000+idx*19)
	}
	if _, err := plan.CorrectBytes(shards, nil, cheetah.CorrectAll, sc); !errors.Is(err, cheetah.ErrUncorrectable) {
		t.Fatalf("standard CorrectBytes(e=5 on 10+6) err = %v, want ErrUncorrectable", err)
	}
	rep, err := plan.CorrectBytes(shards, nil, cheetah.CorrectAll|cheetah.CorrectCollaborativeIRS, sc)
	if err != nil {
		t.Fatalf("CorrectCollaborativeIRS(e=5 on 10+6): %v", err)
	}
	if rep.NumErrors != 5 || len(rep.ErrorIndices) != 5 {
		t.Fatalf("unexpected CollaborativeIRS report: %+v", rep)
	}
	for i := range shards {
		if !bytes.Equal(shards[i], golden[i]) {
			t.Fatalf("shard %d mismatch after CollaborativeIRS", i)
		}
	}
}

func BenchmarkGoScratchMTU(b *testing.B) {
	const k, r, s = 10, 6, 1408
	plan, err := cheetah.NewPlan(k, r, nil)
	if err != nil {
		b.Fatal(err)
	}
	defer plan.Close()

	sc, err := cheetah.NewScratch(plan, s)
	if err != nil {
		b.Fatal(err)
	}
	defer sc.Close()

	shards := make([][]byte, k+r)
	aligned := make([]*cheetah.AlignedBuf, k+r)
	for i := range shards {
		shards[i] = make([]byte, s)
		ab, err := cheetah.NewAlignedBuf(s)
		if err != nil {
			b.Fatal(err)
		}
		defer ab.Close()
		if i < k {
			fillBuf(shards[i], i, 123)
			copy(ab.Bytes(), shards[i])
		}
		aligned[i] = ab
	}

	b.Run("EncodeAlignedBufScratch", func(b *testing.B) {
		b.SetBytes(int64(k * s))
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			if err := plan.Encode(s, aligned[:k], aligned[k:], sc); err != nil {
				b.Fatal(err)
			}
		}
	})

	b.Run("EncodeBytesScratch", func(b *testing.B) {
		b.SetBytes(int64(k * s))
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			if err := plan.EncodeBytes(shards[:k], shards[k:], sc); err != nil {
				b.Fatal(err)
			}
		}
	})
}
