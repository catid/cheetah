package cheetah

import (
	"bytes"
	"errors"
	"math"
	"runtime"
	"sync"
	"testing"
	"unsafe"
)

// makeAlignedGoSlice allocates a Go-managed []byte slice aligned to 64 bytes
// so runtime.Pinner + GOEXPERIMENT=cgocheck2 are exercised on genuine Go heap memory.
func makeAlignedGoSlice(n int) []byte {
	raw := make([]byte, n+Alignment)
	addr := uintptr(unsafe.Pointer(unsafe.SliceData(raw)))
	off := int((Alignment - (addr % Alignment)) % Alignment)
	return raw[off : off+n]
}

func TestPlanGranularityAndUpdateWorkspaceBytes(t *testing.T) {
	p8, err := NewPlan(32, 32, 64, nil)
	if err != nil {
		t.Fatalf("NewPlan 32+32: %v", err)
	}
	defer p8.Close()
	if got := p8.Granularity(); got != 1 {
		t.Fatalf("32+32 Granularity() = %d, want 1", got)
	}
	if ws, err := p8.UpdateWorkspaceBytes(1228, 1); err != nil || ws != 0 {
		t.Fatalf("32+32 UpdateWorkspaceBytes(1228, 1) = (%d, %v), want (0, nil)", ws, err)
	}
	if ws, err := p8.UpdateWorkspaceBytes(1228, 4); err != nil || ws != 0 {
		t.Fatalf("32+32 UpdateWorkspaceBytes(1228, 4) = (%d, %v), want (0, nil)", ws, err)
	}

	p16, err := NewPlan(300, 20, 64, nil)
	if err != nil {
		t.Fatalf("NewPlan 300+20: %v", err)
	}
	defer p16.Close()
	if got := p16.Granularity(); got != 2 {
		t.Fatalf("300+20 Granularity() = %d, want 2", got)
	}
	if _, err := p16.UpdateWorkspaceBytes(1025, 1); !errors.Is(err, ErrInvalidSize) {
		t.Fatalf("300+20 odd size err = %v, want ErrInvalidSize", err)
	}

	p32, err := NewPlan(65537, 4, 64, nil)
	if err != nil {
		t.Fatalf("NewPlan 65537+4: %v", err)
	}
	defer p32.Close()
	if got := p32.Granularity(); got != 4 {
		t.Fatalf("65537+4 Granularity() = %d, want 4", got)
	}
}

func TestBytesZeroCopyAlignedAndConcurrent(t *testing.T) {
	const k, r, s = 16, 4, 4096
	plan, err := NewPlan(k, r, s, nil)
	if err != nil {
		t.Fatalf("NewPlan: %v", err)
	}
	defer plan.Close()

	wsNeed, err := plan.WorkspaceBytes(s)
	if err != nil {
		t.Fatalf("WorkspaceBytes: %v", err)
	}
	vws, err := plan.VerifyWorkspaceBytes(s)
	if err != nil {
		t.Fatalf("VerifyWorkspaceBytes: %v", err)
	}
	cws, err := plan.CorrectWorkspaceBytes(s)
	if err != nil {
		t.Fatalf("CorrectWorkspaceBytes: %v", err)
	}
	wsSz := max(wsNeed, max(vws, cws))

	var wg sync.WaitGroup
	errCh := make(chan error, 4)
	for g := 0; g < 4; g++ {
		wg.Add(1)
		go func(tid int) {
			defer wg.Done()
			ws, err := NewAlignedBuf(wsSz)
			if err != nil {
				errCh <- err
				return
			}
			defer ws.Close()

			data := make([][]byte, k)
			for i := 0; i < k; i++ {
				b := makeAlignedGoSlice(s)
				for j := range b {
					b[j] = byte((tid*53 + i*19 + j*7) & 0xFF)
				}
				data[i] = b
			}
			parity := make([][]byte, r)
			for j := 0; j < r; j++ {
				parity[j] = makeAlignedGoSlice(s)
			}
			if err := plan.EncodeBytes(data, parity, ws); err != nil {
				errCh <- err
				return
			}
			if err := plan.VerifyBytes(data, parity, ws); err != nil {
				errCh <- err
				return
			}

			erasures := make([]bool, k)
			erasures[0], erasures[7], erasures[15] = true, true, true
			out := make([][]byte, k)
			out[0], out[7], out[15] = makeAlignedGoSlice(s), makeAlignedGoSlice(s), makeAlignedGoSlice(s)
			if err := plan.DecodeBytes(data, erasures, parity, out, ws); err != nil {
				errCh <- err
				return
			}
			for _, idx := range []int{0, 7, 15} {
				if !bytes.Equal(out[idx], data[idx]) {
					errCh <- errors.New("decoded shard mismatch")
					return
				}
			}

			// Corrupt data[2] and exercise LocateErrorsBytes + CorrectInPlaceBytes on Go heap slices.
			orig2 := append([]byte(nil), data[2]...)
			data[2][17] ^= 0xFF
			if err := plan.VerifyBytes(data, parity, ws); !errors.Is(err, ErrDataCorrupted) {
				errCh <- errors.New("expected ErrDataCorrupted")
				return
			}
			loc, err := plan.LocateErrorsBytes(data, parity, r, ws)
			if err != nil || len(loc.ErrorIndices) != 1 || loc.ErrorIndices[0] != 2 {
				errCh <- errors.New("LocateErrorsBytes mismatch")
				return
			}
			allShards := append(append([][]byte(nil), data...), parity...)
			rep, err := plan.CorrectInPlaceBytes(allShards, nil, CorrectAll, r, ws)
			if err != nil || len(rep.ErrorIndices) != 1 || rep.ErrorIndices[0] != 2 || !bytes.Equal(allShards[2], orig2) {
				errCh <- errors.New("CorrectInPlaceBytes mismatch")
				return
			}
		}(g)
	}
	wg.Wait()
	close(errCh)
	for err := range errCh {
		t.Fatalf("concurrent Bytes test failed: %v", err)
	}
}

func TestBytesUnalignedOddSAndUpdateParity(t *testing.T) {
	const k, r = 32, 32
	plan, err := NewPlan(k, r, 1228, nil)
	if err != nil {
		t.Fatalf("NewPlan 32+32: %v", err)
	}
	defer plan.Close()

	for _, s := range []int{923, 987, 1228} {
		wsNeed, err := plan.WorkspaceBytes(s)
		if err != nil {
			t.Fatalf("WorkspaceBytes(%d): %v", s, err)
		}
		ws, err := NewAlignedBuf(wsNeed)
		if err != nil {
			t.Fatalf("NewAlignedBuf: %v", err)
		}

		data := make([][]byte, k)
		for i := 0; i < k; i++ {
			raw := make([]byte, 3+s+5)
			sl := raw[3 : 3+s]
			for j := range sl {
				sl[j] = byte((i*31 + j*13 + s) & 0xFF)
			}
			data[i] = sl
		}
		parity := make([][]byte, r)
		fresh := make([][]byte, r)
		for j := 0; j < r; j++ {
			parity[j] = make([]byte, 5+s+3)[5 : 5+s]
			fresh[j] = make([]byte, s)
		}

		if err := plan.EncodeBytes(data, parity, ws); err != nil {
			ws.Close()
			t.Fatalf("EncodeBytes S=%d: %v", s, err)
		}
		if err := plan.VerifyBytes(data, parity, ws); err != nil {
			ws.Close()
			t.Fatalf("VerifyBytes S=%d: %v", s, err)
		}

		// Update shard 7 (replace) + shard 19 (delta) via batch.
		old7 := append([]byte(nil), data[7]...)
		new7 := make([]byte, s)
		for j := range new7 {
			new7[j] = byte((j*71 + 9) & 0xFF)
		}
		delta19 := make([]byte, s)
		for j := range delta19 {
			delta19[j] = byte((j*17 + 5) & 0xFF)
		}
		batch := []ParityUpdate{
			ReplaceUpdate(7, old7, new7),
			DeltaUpdate(19, delta19),
		}
		if err := plan.UpdateParityBatchBytes(batch, parity, nil); err != nil {
			ws.Close()
			t.Fatalf("UpdateParityBatchBytes S=%d: %v", s, err)
		}
		data[7] = new7
		for j := range data[19] {
			data[19][j] ^= delta19[j]
		}
		if err := plan.EncodeBytes(data, fresh, ws); err != nil {
			ws.Close()
			t.Fatalf("EncodeBytes ref S=%d: %v", s, err)
		}
		for j := 0; j < r; j++ {
			if !bytes.Equal(parity[j], fresh[j]) {
				ws.Close()
				t.Fatalf("S=%d batch update parity[%d] mismatch", s, j)
			}
		}
		ws.Close()
	}
}

func TestGate2AlignedBufConcurrentCloseAndValidation(t *testing.T) {
	plan, err := NewPlan(4, 2, 1024, nil)
	if err != nil {
		t.Fatalf("NewPlan: %v", err)
	}
	defer plan.Close()

	data := make([][]byte, 4)
	par := make([][]byte, 2)
	for i := range data {
		data[i] = make([]byte, 256)
		for b := range data[i] {
			data[i][b] = byte((i*17 + b) & 0xFF)
		}
	}
	for j := range par {
		par[j] = make([]byte, 256)
	}
	encWsLen, err := plan.WorkspaceBytes(256)
	if err != nil {
		t.Fatalf("WorkspaceBytes: %v", err)
	}
	encWs, err := NewAlignedBuf(encWsLen)
	if err != nil {
		t.Fatalf("NewAlignedBuf: %v", err)
	}
	defer encWs.Close()
	if err := plan.EncodeBytes(data, par, encWs); err != nil {
		t.Fatalf("EncodeBytes: %v", err)
	}

	// [P1-NEON-03] 1. Closed workspace rejected on VerifyBytes & empty UpdateParityBatchBytes
	closedWs, err := NewAlignedBuf(256)
	if err != nil {
		t.Fatalf("NewAlignedBuf: %v", err)
	}
	closedWs.Close()
	if err := plan.VerifyBytes(data, par, closedWs); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("expected ErrInvalidArgument for closed ws on VerifyBytes, got %v", err)
	}
	if err := plan.UpdateParityBatchBytes(nil, par, closedWs); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("expected ErrInvalidArgument for closed ws on empty UpdateParityBatchBytes, got %v", err)
	}

	// [P1-NEON-03] 2. Empty batch validates all parity lengths and parity-vs-parity overlap
	if err := plan.UpdateParityBatchBytes(nil, [][]byte{par[0], nil}, nil); !errors.Is(err, ErrInvalidSize) {
		t.Fatalf("expected ErrInvalidSize for nil parity[1] on empty batch, got %v", err)
	}
	if err := plan.UpdateParityBatchBytes(nil, [][]byte{par[0], par[0]}, nil); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("expected ErrInvalidArgument for overlapping parity on empty batch, got %v", err)
	}

	// [P0-NEON-03] 3. Concurrent AlignedBuf.Close() stress against Encode / Verify
	// (including repeated zero-page deduplicated shard handles and reverse AB-BA lock order!)
	const rounds = 64
	for r := 0; r < rounds; r++ {
		sharedOrig, err := NewAlignedBuf(4096)
		if err != nil {
			t.Fatalf("NewAlignedBuf: %v", err)
		}
		p0, err := NewAlignedBuf(4096)
		if err != nil {
			t.Fatalf("NewAlignedBuf: %v", err)
		}
		p1, err := NewAlignedBuf(4096)
		if err != nil {
			t.Fatalf("NewAlignedBuf: %v", err)
		}
		wslen, err := plan.WorkspaceBytes(4096)
		if err != nil {
			t.Fatalf("WorkspaceBytes: %v", err)
		}
		ws, err := NewAlignedBuf(wslen)
		if err != nil {
			t.Fatalf("NewAlignedBuf: %v", err)
		}

		origsA := []*AlignedBuf{sharedOrig, sharedOrig, sharedOrig, sharedOrig}
		recsA := []*AlignedBuf{p0, p1}
		recsB := []*AlignedBuf{p1, p0}

		var wg sync.WaitGroup
		wg.Add(4)
		go func() {
			defer wg.Done()
			_ = plan.Encode(4096, origsA, recsA, ws)
		}()
		go func() {
			defer wg.Done()
			_ = plan.Verify(4096, origsA, recsB, ws)
		}()
		go func() {
			defer wg.Done()
			sharedOrig.Close()
			p0.Close()
		}()
		go func() {
			defer wg.Done()
			ws.Close()
			p1.Close()
		}()
		wg.Wait()
	}
}

func TestAlignedBufHelpersPinnerAndMaxLocationsClamp(t *testing.T) {
	const k, r, s = 8, 4, 307
	plan, err := NewPlan(k, r, s, nil)
	if err != nil {
		t.Fatalf("NewPlan: %v", err)
	}
	defer plan.Close()

	// Exercise AlignedBuf.Bytes() passed into *Bytes APIs (Go 1.22+ runtime.Pinner on C memory)
	// plus CloneBytes, CopyTo, and WithBytes.
	dataBufs := make([]*AlignedBuf, k)
	dataSlices := make([][]byte, k)
	for i := 0; i < k; i++ {
		b, err := NewAlignedBuf(s)
		if err != nil {
			t.Fatalf("NewAlignedBuf data[%d]: %v", i, err)
		}
		defer b.Close()
		b.WithBytes(func(view []byte) {
			for j := range view {
				view[j] = byte((i*41 + j*13 + 7) & 0xFF)
			}
		})
		dataBufs[i] = b
		dataSlices[i] = b.Bytes()
	}

	cloned0 := dataBufs[0].CloneBytes()
	if !bytes.Equal(cloned0, dataSlices[0]) {
		t.Fatalf("CloneBytes mismatch")
	}
	dst := make([]byte, 19)
	if n := dataBufs[0].CopyTo(dst); n != 19 || !bytes.Equal(dst, cloned0[:19]) {
		t.Fatalf("CopyTo = %d, mismatch", n)
	}

	parBufs := make([]*AlignedBuf, r)
	parSlices := make([][]byte, r)
	for j := 0; j < r; j++ {
		b, err := NewAlignedBuf(s)
		if err != nil {
			t.Fatalf("NewAlignedBuf parity[%d]: %v", j, err)
		}
		defer b.Close()
		parBufs[j] = b
		parSlices[j] = b.Bytes()
	}

	wsNeed, err := plan.WorkspaceBytes(s)
	if err != nil {
		t.Fatalf("WorkspaceBytes: %v", err)
	}
	cwsNeed, err := plan.CorrectWorkspaceBytes(s)
	if err != nil {
		t.Fatalf("CorrectWorkspaceBytes: %v", err)
	}
	ws, err := NewAlignedBuf(max(wsNeed, cwsNeed))
	if err != nil {
		t.Fatalf("NewAlignedBuf ws: %v", err)
	}
	defer ws.Close()

	if err := plan.EncodeBytes(dataSlices, parSlices, ws); err != nil {
		t.Fatalf("EncodeBytes on C-backed AlignedBuf.Bytes(): %v", err)
	}
	if err := plan.VerifyBytes(dataSlices, parSlices, ws); err != nil {
		t.Fatalf("VerifyBytes on C-backed AlignedBuf.Bytes(): %v", err)
	}

	// Corrupt 2 shards (2e = 4 <= R) and pass math.MaxUint32 / (1<<30) maxLocations.
	orig2 := dataBufs[2].CloneBytes()
	origP1 := parBufs[1].CloneBytes()
	dataSlices[2][5] ^= 0xA5
	parSlices[1][s-1] ^= 0x3C

	repLoc, err := plan.LocateErrorsBytes(dataSlices, parSlices, math.MaxUint32, ws)
	if err != nil {
		t.Fatalf("LocateErrorsBytes(MaxUint32): %v", err)
	}
	if repLoc.NumErrors != 2 || len(repLoc.ErrorIndices) != 2 || repLoc.ErrorIndices[0] != 2 || repLoc.ErrorIndices[1] != uint32(k+1) {
		t.Fatalf("LocateErrorsBytes(MaxUint32) got %+v", repLoc)
	}

	allShards := make([][]byte, 0, k+r)
	allShards = append(allShards, dataSlices...)
	allShards = append(allShards, parSlices...)
	repCor, err := plan.CorrectInPlaceBytes(allShards, nil, CorrectAll, 1<<30, ws)
	if err != nil {
		t.Fatalf("CorrectInPlaceBytes(1<<30): %v", err)
	}
	if repCor.NumErrors != 2 || !bytes.Equal(dataSlices[2], orig2) || !bytes.Equal(parSlices[1], origP1) {
		t.Fatalf("CorrectInPlaceBytes(1<<30) failed recovery: %+v", repCor)
	}
	runtime.KeepAlive(dataBufs)
	runtime.KeepAlive(parBufs)

	// CH-Nit-06: Also exercise C-backed AlignedBuf.Bytes() with DecodeBytes & UpdateParity*Bytes!
	{
		recBuf, err := NewAlignedBuf(s)
		if err != nil {
			t.Fatalf("NewAlignedBuf rec: %v", err)
		}
		defer recBuf.Close()
		availD := make([][]byte, k)
		copy(availD, dataSlices)
		availD[0] = nil
		outD := make([][]byte, k)
		outD[0] = recBuf.Bytes()
		if err := plan.DecodeBytes(availD, nil, parSlices, outD, ws); err != nil {
			t.Fatalf("DecodeBytes on AlignedBuf.Bytes(): %v", err)
		}
		if !bytes.Equal(recBuf.Bytes(), dataSlices[0]) {
			t.Fatalf("DecodeBytes on AlignedBuf.Bytes() mismatch")
		}

		newBuf, err := NewAlignedBuf(s)
		if err != nil {
			t.Fatalf("NewAlignedBuf new: %v", err)
		}
		defer newBuf.Close()
		newSl := newBuf.Bytes()
		for b := 0; b < s; b++ {
			newSl[b] = dataSlices[1][b] ^ 0x55
		}
		if err := plan.UpdateParityBytes(1, dataSlices[1], newSl, parSlices, nil); err != nil {
			t.Fatalf("UpdateParityBytes on AlignedBuf.Bytes(): %v", err)
		}
		copy(dataSlices[1], newSl)
		if err := plan.VerifyBytes(dataSlices, parSlices, ws); err != nil {
			t.Fatalf("VerifyBytes after UpdateParityBytes on AlignedBuf.Bytes(): %v", err)
		}
	}

	// CH-P1-08: Leading or trailing non-nil empty make([]byte, 0) in LocateErrorsBytes & DecodeBytes MUST return ErrInvalidSize (never OOB read!)
	{
		badLocLead := make([][]byte, k)
		copy(badLocLead, dataSlices)
		badLocLead[0] = make([]byte, 0)
		if _, err := plan.LocateErrorsBytes(badLocLead, parSlices, 2, ws); !errors.Is(err, ErrInvalidSize) {
			t.Fatalf("expected ErrInvalidSize on leading 0-byte slice in LocateErrorsBytes, got %v", err)
		}
		badLocTrail := make([][]byte, k)
		copy(badLocTrail, dataSlices)
		badLocTrail[k-1] = make([]byte, 0)
		if _, err := plan.LocateErrorsBytes(badLocTrail, parSlices, 2, ws); !errors.Is(err, ErrInvalidSize) {
			t.Fatalf("expected ErrInvalidSize on trailing 0-byte slice in LocateErrorsBytes, got %v", err)
		}
		badLocParLead := make([][]byte, k) // all nil data so parity[0] is first surviving shard!
		badPar := make([][]byte, r)
		copy(badPar, parSlices)
		badPar[0] = make([]byte, 0)
		if _, err := plan.LocateErrorsBytes(badLocParLead, badPar, 2, ws); !errors.Is(err, ErrInvalidSize) {
			t.Fatalf("expected ErrInvalidSize on leading 0-byte parity slice in LocateErrorsBytes, got %v", err)
		}

		outDec := make([][]byte, k)
		outDec[1] = make([]byte, s)
		badDecLead := make([][]byte, k)
		copy(badDecLead, dataSlices)
		badDecLead[0] = make([]byte, 0)
		badDecLead[1] = nil
		if err := plan.DecodeBytes(badDecLead, nil, parSlices, outDec, ws); !errors.Is(err, ErrInvalidSize) {
			t.Fatalf("expected ErrInvalidSize on leading 0-byte slice in DecodeBytes, got %v", err)
		}
		badDecPar := make([][]byte, k) // all k=6? erase 2 data shards [0,1], surviving starts at [2] or test k<=r parity-first
		copy(badDecPar, dataSlices)
		badDecPar[0] = nil
		badDecPar[1] = nil
		outDec[0] = make([]byte, s)
		if err := plan.DecodeBytes(badDecPar, nil, badPar, outDec, ws); !errors.Is(err, ErrInvalidSize) {
			t.Fatalf("expected ErrInvalidSize on 0-byte parity slice in DecodeBytes, got %v", err)
		}
		p22, err := NewPlan(2, 2, s, nil)
		if err != nil {
			t.Fatalf("NewPlan(2,2): %v", err)
		}
		defer p22.Close()
		allNilData := make([][]byte, 2)
		badPar22 := [][]byte{make([]byte, 0), make([]byte, s)}
		out22 := [][]byte{make([]byte, s), make([]byte, s)}
		if err := p22.DecodeBytes(allNilData, nil, badPar22, out22, nil); !errors.Is(err, ErrInvalidSize) {
			t.Fatalf("expected ErrInvalidSize when first surviving shard is 0-byte parity[0] in DecodeBytes, got %v", err)
		}
	}

	// CH-P1-07: Shared inner *planState across value copy & GC finalizer safety (no premature destroy or double-free).
	{
		var copyVal Plan
		func() {
			pOrig, err := NewPlan(4, 2, 64, nil)
			if err != nil {
				t.Fatalf("NewPlan orig: %v", err)
			}
			// Deliberately copy outer Plan value and drop pOrig so GC collects pOrig while copyVal stays live.
			copyPtr := (*[unsafe.Sizeof(Plan{})]byte)(unsafe.Pointer(pOrig))
			*(*[unsafe.Sizeof(Plan{})]byte)(unsafe.Pointer(&copyVal)) = *copyPtr
		}()
		runtime.GC()
		runtime.GC()
		if copyVal.OriginalCount() != 4 || copyVal.RecoveryCount() != 2 {
			t.Fatalf("shared *planState prematurely finalized while value copy was live!")
		}
		copyVal.Close()
		if copyVal.OriginalCount() != 0 {
			t.Fatalf("expected 0 after Close() on shared *planState")
		}
	}

	// CH-R2-P2-02 & Nit-05: AlignedBuf.Bytes() on UpdateParityDeltaBytes/UpdateParityBatchBytes,
	// non-first empty slice in UpdateParityBatchBytes -> ErrInvalidSize, and zero-value Plan safety.
	{
		deltaBuf, err := NewAlignedBuf(s)
		if err != nil {
			t.Fatalf("NewAlignedBuf delta: %v", err)
		}
		defer deltaBuf.Close()
		dSl := deltaBuf.Bytes()
		for b := 0; b < s; b++ {
			dSl[b] = byte((b * 7) ^ 0x3C)
		}
		if err := plan.UpdateParityDeltaBytes(0, dSl, parSlices, nil); err != nil {
			t.Fatalf("UpdateParityDeltaBytes on AlignedBuf.Bytes(): %v", err)
		}
		for b := 0; b < s; b++ {
			dataSlices[0][b] ^= dSl[b]
		}
		if err := plan.UpdateParityBatchBytes([]ParityUpdate{DeltaUpdate(0, dSl)}, parSlices, nil); err != nil {
			t.Fatalf("UpdateParityBatchBytes on AlignedBuf.Bytes(): %v", err)
		}
		for b := 0; b < s; b++ {
			dataSlices[0][b] ^= dSl[b]
		}
		if err := plan.VerifyBytes(dataSlices, parSlices, ws); err != nil {
			t.Fatalf("VerifyBytes after UpdateParityDelta/Batch on AlignedBuf.Bytes(): %v", err)
		}
		if err := plan.UpdateParityBatchBytes(
			[]ParityUpdate{DeltaUpdate(0, dSl), DeltaUpdate(1, dSl[:0])},
			parSlices,
			nil,
		); !errors.Is(err, ErrInvalidSize) {
			t.Fatalf("expected ErrInvalidSize on non-first buf[:0] in UpdateParityBatchBytes, got %v", err)
		}
		var zp Plan
		if zp.OriginalCount() != 0 || zp.RecoveryCount() != 0 || zp.Granularity() != 0 {
			t.Fatalf("expected zero counts on zero-value Plan")
		}
		if err := zp.EncodeBytes(dataSlices, parSlices, nil); !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("expected ErrInvalidArgument on zero-value Plan.EncodeBytes, got %v", err)
		}
		zp.Close()
	}

	// Exercise GC finalizer safety when AlignedBuf and Plan are dropped without explicit Close().
	func() {
		pTmp, err := NewPlan(4, 2, 64, nil)
		if err != nil {
			t.Fatalf("NewPlan tmp: %v", err)
		}
		bTmp, err := NewAlignedBuf(256)
		if err != nil {
			t.Fatalf("NewAlignedBuf tmp: %v", err)
		}
		if pTmp.RecoveryCount() != 2 || bTmp.Len() != 256 {
			t.Fatalf("unexpected tmp state")
		}
	}()
	runtime.GC()
	runtime.GC()
}
