package demo

import (
	"bytes"
	"errors"
	"fmt"
	"strings"

	"github.com/catid/cheetah/examples/go/cheetah"
)

// Run executes the end-to-end Cheetah-RS Go demo covering detection, encode,
// verify, erasure decode, error location, and atomic errors-and-erasures healing.
func Run() error {
	if err := cheetah.Init(); err != nil {
		return err
	}
	isas, err := cheetah.SupportedISAs()
	if err != nil {
		return err
	}
	isaNames := make([]string, len(isas))
	for i, isa := range isas {
		isaNames[i] = isa.String()
	}
	fmt.Printf("Cheetah-RS Go example (detected ISA: %s, supported: [%s])\n",
		cheetah.DetectedISA(), strings.Join(isaNames, ", "))

	const (
		k          = 16
		r          = 6
		shardBytes = 4096
	)

	plan, err := cheetah.NewPlan(k, r, shardBytes, nil)
	if err != nil {
		return err
	}
	defer plan.Close()

	fmt.Printf("Plan: %d+%d x %dB -> engine=%s (%s), isa=%s\n",
		k, r, shardBytes, plan.Engine(), plan.EngineDetail(), plan.ISA())

	ws1, err := plan.WorkspaceBytes(shardBytes)
	if err != nil {
		return err
	}
	ws2, err := plan.VerifyWorkspaceBytes(shardBytes)
	if err != nil {
		return err
	}
	ws3, err := plan.CorrectWorkspaceBytes(shardBytes)
	if err != nil {
		return err
	}
	ws, err := cheetah.NewAlignedBuf(max(ws1, max(ws2, ws3)))
	if err != nil {
		return err
	}
	defer ws.Close()

	orig := make([]*cheetah.AlignedBuf, k)
	origSnap := make([][]byte, k)
	for i := 0; i < k; i++ {
		b, err := cheetah.NewAlignedBuf(shardBytes)
		if err != nil {
			return err
		}
		defer b.Close()
		s := b.Bytes()
		for j := range s {
			s[j] = byte((i*37 + j*13 + 7) & 0xFF)
		}
		orig[i] = b
		origSnap[i] = append([]byte(nil), s...)
	}

	parity := make([]*cheetah.AlignedBuf, r)
	for i := 0; i < r; i++ {
		b, err := cheetah.NewAlignedBuf(shardBytes)
		if err != nil {
			return err
		}
		defer b.Close()
		parity[i] = b
	}

	// 1. Encode & verify intact stripe.
	if err := plan.Encode(shardBytes, orig, parity, ws); err != nil {
		return err
	}
	parSnap := make([][]byte, r)
	for i := 0; i < r; i++ {
		parSnap[i] = append([]byte(nil), parity[i].Bytes()...)
	}
	if err := plan.Verify(shardBytes, orig, parity, ws); err != nil {
		return err
	}
	fmt.Println("[PASS] encode + verify intact stripe")

	// 2. Erasure decode (lose 3 data shards: 0, 5, 15).
	erased := []int{0, 5, 15}
	decOrig := append([]*cheetah.AlignedBuf(nil), orig...)
	recOrig := make([]*cheetah.AlignedBuf, k)
	for _, idx := range erased {
		b, err := cheetah.NewAlignedBuf(shardBytes)
		if err != nil {
			return err
		}
		defer b.Close()
		decOrig[idx] = nil
		recOrig[idx] = b
	}
	if err := plan.Decode(shardBytes, decOrig, parity, recOrig, ws); err != nil {
		return err
	}
	for _, idx := range erased {
		if !bytes.Equal(recOrig[idx].Bytes(), origSnap[idx]) {
			return fmt.Errorf("decoded shard %d mismatch", idx)
		}
	}
	fmt.Printf("[PASS] erasure decode recovered %d lost data shards bit-exact\n", len(erased))

	// 3. Silent corruption + erasure self-healing (2 errors + 2 erasures: 2*2 + 2 = 6 <= R).
	orig[2].Bytes()[100] ^= 0xA5
	parity[1].Bytes()[2048] ^= 0x5A

	if err := plan.Verify(shardBytes, orig, parity, ws); !errors.Is(err, cheetah.ErrDataCorrupted) {
		return fmt.Errorf("expected ErrDataCorrupted, got %v", err)
	}

	corrOrig := append([]*cheetah.AlignedBuf(nil), orig...)
	corrPar := append([]*cheetah.AlignedBuf(nil), parity...)
	corrOrig[0] = nil
	corrPar[0] = nil

	rep, err := plan.Locate(shardBytes, corrOrig, corrPar, r, ws)
	if err != nil {
		return err
	}
	if rep.NumErrors != 2 || rep.NumErasures != 2 || len(rep.ErrorIndices) != 2 ||
		rep.ErrorIndices[0] != 2 || rep.ErrorIndices[1] != k+1 {
		return fmt.Errorf("unexpected locate report: %+v", rep)
	}
	fmt.Printf("[PASS] locate found %d unknown errors %v + %d erasures\n",
		rep.NumErrors, rep.ErrorIndices, rep.NumErasures)

	recD0, err := cheetah.NewAlignedBuf(shardBytes)
	if err != nil {
		return err
	}
	defer recD0.Close()
	recP0, err := cheetah.NewAlignedBuf(shardBytes)
	if err != nil {
		return err
	}
	defer recP0.Close()

	outOrig := make([]*cheetah.AlignedBuf, k)
	outPar := make([]*cheetah.AlignedBuf, r)
	outOrig[0] = recD0
	outPar[0] = recP0

	if _, err := plan.Correct(shardBytes, corrOrig, corrPar, outOrig, outPar, cheetah.CorrectAll, r, ws); err != nil {
		return err
	}
	if !bytes.Equal(recD0.Bytes(), origSnap[0]) ||
		!bytes.Equal(recP0.Bytes(), parSnap[0]) ||
		!bytes.Equal(orig[2].Bytes(), origSnap[2]) ||
		!bytes.Equal(parity[1].Bytes(), parSnap[1]) {
		return fmt.Errorf("corrected shard data mismatch")
	}
	fmt.Println("[PASS] atomic errors-and-erasures self-healing verified bit-exact!")
	return nil
}
