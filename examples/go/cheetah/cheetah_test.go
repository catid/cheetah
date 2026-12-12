package cheetah

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"math"
	"os"
	"path/filepath"
	"sync"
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

func freeBufs(bufs []*AlignedBuf) {
	for _, b := range bufs {
		if b != nil {
			b.Close()
		}
	}
}

func makeDeterministicShards(t testing.TB, count, shardBytes, seed int) []*AlignedBuf {
	t.Helper()
	out := make([]*AlignedBuf, count)
	for i := 0; i < count; i++ {
		b, err := NewAlignedBuf(shardBytes)
		if err != nil {
			freeBufs(out)
			t.Fatalf("NewAlignedBuf(%d) failed: %v", shardBytes, err)
		}
		s := b.Bytes()
		for j := range s {
			s[j] = byte((i*37 + j*13 + seed) & 0xFF)
		}
		out[i] = b
	}
	return out
}

func makeEmptyShards(t testing.TB, count, shardBytes int) []*AlignedBuf {
	t.Helper()
	out := make([]*AlignedBuf, count)
	for i := 0; i < count; i++ {
		b, err := NewAlignedBuf(shardBytes)
		if err != nil {
			freeBufs(out)
			t.Fatalf("NewAlignedBuf(%d) failed: %v", shardBytes, err)
		}
		out[i] = b
	}
	return out
}

func TestABIAndISAs(t *testing.T) {
	if !IsSupported() {
		t.Fatalf("expected Cheetah to be supported on host CPU")
	}
	if err := Init(); err != nil {
		t.Fatalf("Init failed: %v", err)
	}
	if CpuIsaAVX512 != 7 {
		t.Fatalf("CpuIsaAVX512 = %d, want 7", CpuIsaAVX512)
	}
	if got := ISAName(CpuIsaAVX512); got != "AVX512" {
		t.Fatalf("ISAName(CpuIsaAVX512) = %q, want %q", got, "AVX512")
	}
	if got := ISAName(CpuIsaAVX512GFNI); got != "AVX512_GFNI" {
		t.Fatalf("ISAName(CpuIsaAVX512GFNI) = %q, want %q", got, "AVX512_GFNI")
	}
	if got := EngineName(EngineTowerLCH); got != "TOWER_LCH_GF65536" {
		t.Fatalf("EngineName(EngineTowerLCH) = %q, want %q", got, "TOWER_LCH_GF65536")
	}

	isas, err := SupportedISAs()
	if err != nil {
		t.Fatalf("SupportedISAs failed: %v", err)
	}
	if len(isas) == 0 {
		t.Fatalf("SupportedISAs returned empty list")
	}
	hasScalar := false
	hasDetected := false
	det := DetectedISA()
	for _, isa := range isas {
		if isa == CpuIsaScalar {
			hasScalar = true
		}
		if isa == det {
			hasDetected = true
		}
	}
	if !hasScalar {
		t.Fatalf("SupportedISAs missing CpuIsaScalar: %v", isas)
	}
	if !hasDetected {
		t.Fatalf("SupportedISAs missing DetectedISA %s: %v", det, isas)
	}
}

func TestBug25CheckedHelpers(t *testing.T) {
	if n, err := sizeToInt(0); err != nil || n != 0 {
		t.Fatalf("sizeToInt(0) = (%d, %v), want (0, nil)", n, err)
	}
	if n, err := sizeToInt(4096); err != nil || n != 4096 {
		t.Fatalf("sizeToInt(4096) = (%d, %v), want (4096, nil)", n, err)
	}
	if _, err := sizeToInt(maxSizeT); !errors.Is(err, ErrInvalidSize) {
		t.Fatalf("sizeToInt(SIZE_MAX) err = %v, want ErrInvalidSize", err)
	}

	if prod, err := checkedMulInt(16, 4096); err != nil || prod != 65536 {
		t.Fatalf("checkedMulInt(16, 4096) = (%d, %v)", prod, err)
	}
	if prod, err := checkedMulInt(0, maxInt); err != nil || prod != 0 {
		t.Fatalf("checkedMulInt(0, maxInt) = (%d, %v)", prod, err)
	}
	if _, err := checkedMulInt(-1, 64); !errors.Is(err, ErrInvalidSize) {
		t.Fatalf("checkedMulInt(-1, 64) err = %v, want ErrInvalidSize", err)
	}
	if _, err := checkedMulInt(maxInt, 2); !errors.Is(err, ErrInvalidSize) {
		t.Fatalf("checkedMulInt(maxInt, 2) err = %v, want ErrInvalidSize", err)
	}

	if s, raw, err := checkedAllocPtrArray(0); err != nil || s != nil || raw != nil {
		t.Fatalf("checkedAllocPtrArray(0) = (%v, %v, %v), want (nil, nil, nil)", s, raw, err)
	}
	if _, _, err := checkedAllocPtrArray(-1); !errors.Is(err, ErrInvalidCounts) {
		t.Fatalf("checkedAllocPtrArray(-1) err = %v, want ErrInvalidCounts", err)
	}
	if s, raw, err := checkedAllocUint32Array(0); err != nil || s != nil || raw != nil {
		t.Fatalf("checkedAllocUint32Array(0) = (%v, %v, %v), want (nil, nil, nil)", s, raw, err)
	}
	if _, _, err := checkedAllocUint32Array(-1); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("checkedAllocUint32Array(-1) err = %v, want ErrInvalidArgument", err)
	}

	if _, err := NewAlignedBuf(-1); !errors.Is(err, ErrInvalidSize) {
		t.Fatalf("NewAlignedBuf(-1) err = %v, want ErrInvalidSize", err)
	}
	empty, err := NewAlignedBuf(0)
	if err != nil {
		t.Fatalf("NewAlignedBuf(0) failed: %v", err)
	}
	if empty.Len() != 0 || !empty.IsAligned() || empty.Bytes() != nil {
		t.Fatalf("unexpected empty AlignedBuf state")
	}
	empty.Close()
	empty.Close() // idempotent
}

func TestEncodeVerifyDecodeAllAndEdgeCounts(t *testing.T) {
	const (
		k          = 12
		r          = 4
		shardBytes = 512
	)
	plan, err := NewPlan(k, r, shardBytes, nil)
	if err != nil {
		t.Fatalf("NewPlan failed: %v", err)
	}
	defer plan.Close()
	if plan.OriginalCount() != k || plan.RecoveryCount() != r || plan.EngineDetail() == "" {
		t.Fatalf("unexpected plan metadata: k=%d r=%d detail=%q", plan.OriginalCount(), plan.RecoveryCount(), plan.EngineDetail())
	}

	wsBytes, err := plan.WorkspaceBytes(shardBytes)
	if err != nil {
		t.Fatalf("WorkspaceBytes failed: %v", err)
	}
	vwsBytes, err := plan.VerifyWorkspaceBytes(shardBytes)
	if err != nil {
		t.Fatalf("VerifyWorkspaceBytes failed: %v", err)
	}
	ws, err := NewAlignedBuf(wsBytes)
	if err != nil {
		t.Fatalf("NewAlignedBuf ws failed: %v", err)
	}
	defer ws.Close()
	vws, err := NewAlignedBuf(vwsBytes)
	if err != nil {
		t.Fatalf("NewAlignedBuf vws failed: %v", err)
	}
	defer vws.Close()

	orig := makeDeterministicShards(t, k, shardBytes, 11)
	defer freeBufs(orig)
	par := makeEmptyShards(t, r, shardBytes)
	defer freeBufs(par)

	if err := plan.Encode(shardBytes, orig, par, ws); err != nil {
		t.Fatalf("Encode failed: %v", err)
	}
	if err := plan.Verify(shardBytes, orig, par, vws); err != nil {
		t.Fatalf("Verify failed: %v", err)
	}

	// Erase 2 data shards + 2 parity shards and recover all via DecodeAll.
	decOrig := append([]*AlignedBuf(nil), orig...)
	decPar := append([]*AlignedBuf(nil), par...)
	decOrig[0], decOrig[11] = nil, nil
	decPar[1], decPar[3] = nil, nil

	recOrig := make([]*AlignedBuf, k)
	recPar := make([]*AlignedBuf, r)
	recOrig[0], _ = NewAlignedBuf(shardBytes)
	recOrig[11], _ = NewAlignedBuf(shardBytes)
	recPar[1], _ = NewAlignedBuf(shardBytes)
	recPar[3], _ = NewAlignedBuf(shardBytes)
	defer freeBufs(recOrig)
	defer freeBufs(recPar)

	if err := plan.DecodeAll(shardBytes, decOrig, decPar, recOrig, recPar, ws); err != nil {
		t.Fatalf("DecodeAll failed: %v", err)
	}
	if !bytes.Equal(recOrig[0].Bytes(), orig[0].Bytes()) ||
		!bytes.Equal(recOrig[11].Bytes(), orig[11].Bytes()) ||
		!bytes.Equal(recPar[1].Bytes(), par[1].Bytes()) ||
		!bytes.Equal(recPar[3].Bytes(), par[3].Bytes()) {
		t.Fatalf("DecodeAll mismatch")
	}

	// Zero-page deduplicated read-only inputs must succeed and yield zero parity.
	zeroShard, err := NewAlignedBuf(shardBytes)
	if err != nil {
		t.Fatalf("NewAlignedBuf zeroShard: %v", err)
	}
	defer zeroShard.Close()
	dedupOrig := make([]*AlignedBuf, k)
	for i := range dedupOrig {
		dedupOrig[i] = zeroShard
	}
	dedupPar := makeEmptyShards(t, r, shardBytes)
	defer freeBufs(dedupPar)
	for _, b := range dedupPar {
		for j := range b.Bytes() {
			b.Bytes()[j] = 0xFF
		}
	}
	if err := plan.Encode(shardBytes, dedupOrig, dedupPar, ws); err != nil {
		t.Fatalf("Encode zero-page dedup failed: %v", err)
	}
	for i, b := range dedupPar {
		for _, v := range b.Bytes() {
			if v != 0 {
				t.Fatalf("dedup parity[%d] non-zero byte %x", i, v)
			}
		}
	}

	// Overlap between writable output and workspace must be rejected cleanly.
	if err := plan.Encode(shardBytes, orig, par, par[0]); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("overlapping workspace expected ErrInvalidArgument, got %v", err)
	}

	// R == 1 RAID-5 zero-byte verify workspace.
	optsDirect := DefaultOptions()
	optsDirect.Engine = EngineDirect
	r5, err := NewPlan(4, 1, 128, &optsDirect)
	if err != nil {
		t.Fatalf("NewPlan RAID-5 failed: %v", err)
	}
	defer r5.Close()
	r5WsLen, err := r5.WorkspaceBytes(128)
	if err != nil {
		t.Fatalf("r5.WorkspaceBytes: %v", err)
	}
	r5Ws, _ := NewAlignedBuf(r5WsLen)
	defer r5Ws.Close()
	r5VwsLen, err := r5.VerifyWorkspaceBytes(128)
	if err != nil {
		t.Fatalf("r5.VerifyWorkspaceBytes: %v", err)
	}
	r5Vws, _ := NewAlignedBuf(r5VwsLen)
	defer r5Vws.Close()
	r5Orig := makeDeterministicShards(t, 4, 128, 3)
	defer freeBufs(r5Orig)
	r5Par := makeEmptyShards(t, 1, 128)
	defer freeBufs(r5Par)
	if err := r5.Encode(128, r5Orig, r5Par, r5Ws); err != nil {
		t.Fatalf("r5.Encode: %v", err)
	}
	if err := r5.Verify(128, r5Orig, r5Par, r5Vws); err != nil {
		t.Fatalf("r5.Verify: %v", err)
	}

	// R == 0 degenerate plan (including P2-1 workspace error parity and nil *Plan guards).
	r0, err := NewPlan(4, 0, 128, nil)
	if err != nil {
		t.Fatalf("NewPlan R=0 failed: %v", err)
	}
	defer r0.Close()
	if err := r0.Encode(128, r5Orig, nil, nil); err != nil {
		t.Fatalf("r0.Encode failed: %v", err)
	}
	if err := r0.Verify(128, r5Orig, nil, nil); !errors.Is(err, ErrUnsupported) {
		t.Fatalf("r0.Verify expected ErrUnsupported, got %v", err)
	}
	if _, err := r0.VerifyWorkspaceBytes(128); !errors.Is(err, ErrUnsupported) {
		t.Fatalf("r0.VerifyWorkspaceBytes expected ErrUnsupported, got %v", err)
	}
	if _, err := r0.CorrectWorkspaceBytes(128); !errors.Is(err, ErrUnsupported) {
		t.Fatalf("r0.CorrectWorkspaceBytes expected ErrUnsupported, got %v", err)
	}
	var nilPlan *Plan
	if nilPlan.OriginalCount() != 0 || nilPlan.RecoveryCount() != 0 || nilPlan.EngineDetail() != "" {
		t.Fatalf("nil *Plan getters returned unexpected non-zero values")
	}
	if _, err := nilPlan.WorkspaceBytes(128); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("nilPlan.WorkspaceBytes expected ErrInvalidArgument, got %v", err)
	}
	if err := nilPlan.Encode(128, r5Orig, nil, nil); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("nilPlan.Encode expected ErrInvalidArgument, got %v", err)
	}

	// P1-7: concurrent Close() on AlignedBuf is race-free and idempotent.
	closeBuf, err := NewAlignedBuf(128)
	if err != nil {
		t.Fatalf("NewAlignedBuf closeBuf: %v", err)
	}
	var closeWg sync.WaitGroup
	for g := 0; g < 4; g++ {
		closeWg.Add(1)
		go func() {
			defer closeWg.Done()
			closeBuf.Close()
		}()
	}
	closeWg.Wait()
	if closeBuf.Len() != 0 || closeBuf.Bytes() != nil {
		t.Fatalf("closed AlignedBuf should report len=0, bytes=nil")
	}

	// P2: s > R precedence returns ErrNeedMoreData even with nil destination slices.
	manyLostOrig := make([]*AlignedBuf, k)
	for i := 0; i < r+1; i++ {
		manyLostOrig[i] = nil
	}
	for i := r + 1; i < k; i++ {
		manyLostOrig[i] = orig[i]
	}
	if err := plan.Decode(shardBytes, manyLostOrig, par, nil, ws); !errors.Is(err, ErrNeedMoreData) {
		t.Fatalf("Decode s > R with nil dest expected ErrNeedMoreData, got %v", err)
	}
	if _, err := plan.Correct(shardBytes, manyLostOrig, par, nil, nil, CorrectAll, r, ws); !errors.Is(err, ErrNeedMoreData) {
		t.Fatalf("Correct s > R with nil dest expected ErrNeedMoreData, got %v", err)
	}
}

func TestCorrectZeroPageDedup(t *testing.T) {
	// P1-5: include/cheetah.h:64-66 zero-page deduplication in Plan.Correct.
	const (
		k          = 8
		r          = 4
		shardBytes = 256
	)
	plan, err := NewPlan(k, r, shardBytes, nil)
	if err != nil {
		t.Fatalf("NewPlan failed: %v", err)
	}
	defer plan.Close()

	ws1, _ := plan.WorkspaceBytes(shardBytes)
	ws2, _ := plan.CorrectWorkspaceBytes(shardBytes)
	ws, err := NewAlignedBuf(max(ws1, ws2))
	if err != nil {
		t.Fatalf("NewAlignedBuf ws: %v", err)
	}
	defer ws.Close()

	zeroShard, err := NewAlignedBuf(shardBytes)
	if err != nil {
		t.Fatalf("NewAlignedBuf zeroShard: %v", err)
	}
	defer zeroShard.Close()

	orig := make([]*AlignedBuf, k)
	orig[0] = zeroShard
	orig[1] = zeroShard
	for i := 2; i < k; i++ {
		b, err := NewAlignedBuf(shardBytes)
		if err != nil {
			freeBufs(orig[2:i])
			t.Fatalf("NewAlignedBuf orig[%d]: %v", i, err)
		}
		s := b.Bytes()
		for j := range s {
			s[j] = byte((i*37 + j*13 + 5) & 0xFF)
		}
		orig[i] = b
	}
	defer freeBufs(orig[2:])

	par := makeEmptyShards(t, r, shardBytes)
	defer freeBufs(par)

	if err := plan.Encode(shardBytes, orig, par, ws); err != nil {
		t.Fatalf("Encode dedup failed: %v", err)
	}

	// 1. Intact deduplicated stripe succeeds cleanly.
	rep, err := plan.Correct(shardBytes, orig, par, make([]*AlignedBuf, k), make([]*AlignedBuf, r), CorrectAll, r, ws)
	if err != nil {
		t.Fatalf("intact dedup Correct failed: %v", err)
	}
	if rep.NumErrors != 0 || rep.NumErasures != 0 {
		t.Fatalf("unexpected intact dedup report: %+v", rep)
	}

	// 2. Disjoint shard corruption + erasure while slots 0 & 1 share zeroShard heals cleanly.
	refD3 := append([]byte(nil), orig[3].Bytes()...)
	refD5 := append([]byte(nil), orig[5].Bytes()...)
	orig[3].Bytes()[17] ^= 0xA5
	inO := append([]*AlignedBuf(nil), orig...)
	inO[5] = nil
	recD5, _ := NewAlignedBuf(shardBytes)
	defer recD5.Close()
	outO := make([]*AlignedBuf, k)
	outO[5] = recD5

	rep2, err := plan.Correct(shardBytes, inO, par, outO, nil, CorrectDataOnly, r, ws)
	if err != nil {
		t.Fatalf("dedup disjoint repair failed: %v", err)
	}
	if rep2.NumErrors != 1 || rep2.NumErasures != 1 || len(rep2.ErrorIndices) != 1 || rep2.ErrorIndices[0] != 3 {
		t.Fatalf("unexpected dedup repair report: %+v", rep2)
	}
	if !bytes.Equal(orig[3].Bytes(), refD3) || !bytes.Equal(recD5.Bytes(), refD5) {
		t.Fatalf("dedup disjoint repair data mismatch")
	}
	for _, b := range zeroShard.Bytes() {
		if b != 0 {
			t.Fatalf("dedup zeroShard unexpectedly mutated")
		}
	}

	// 3. Corrupted deduplicated shard -> atomically rejected with ErrInvalidArgument and 0 mutations.
	zeroShard.Bytes()[0] ^= 0x5A
	corruptSnap := append([]byte(nil), zeroShard.Bytes()...)
	if _, err := plan.Correct(shardBytes, orig, par, make([]*AlignedBuf, k), nil, CorrectDataOnly, r, ws); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("corrupted dedup Correct expected ErrInvalidArgument, got %v", err)
	}
	if !bytes.Equal(zeroShard.Bytes(), corruptSnap) {
		t.Fatalf("corrupted dedup Correct mutated aliased shard")
	}
	zeroShard.Bytes()[0] ^= 0x5A
}

func TestLocateCorrectAndUncorrectableAtomicity(t *testing.T) {
	const (
		k          = 16
		r          = 6
		shardBytes = 1024
	)
	plan, err := NewPlan(k, r, shardBytes, nil)
	if err != nil {
		t.Fatalf("NewPlan failed: %v", err)
	}
	defer plan.Close()

	ws1, _ := plan.WorkspaceBytes(shardBytes)
	ws2, _ := plan.VerifyWorkspaceBytes(shardBytes)
	ws3, _ := plan.CorrectWorkspaceBytes(shardBytes)
	wsNeed := max(ws1, max(ws2, ws3))
	ws, err := NewAlignedBuf(wsNeed)
	if err != nil {
		t.Fatalf("NewAlignedBuf ws: %v", err)
	}
	defer ws.Close()

	orig := makeDeterministicShards(t, k, shardBytes, 7)
	defer freeBufs(orig)
	par := makeEmptyShards(t, r, shardBytes)
	defer freeBufs(par)
	if err := plan.Encode(shardBytes, orig, par, ws); err != nil {
		t.Fatalf("Encode: %v", err)
	}

	origRef := make([][]byte, k)
	for i := range orig {
		origRef[i] = append([]byte(nil), orig[i].Bytes()...)
	}
	parRef := make([][]byte, r)
	for j := range par {
		parRef[j] = append([]byte(nil), par[j].Bytes()...)
	}

	// Corrupt orig[2] + par[1], erase orig[0] + par[0]: 2*2 + 2 = 6 <= R.
	orig[2].Bytes()[100] ^= 0xA5
	par[1].Bytes()[512] ^= 0x5A
	if err := plan.Verify(shardBytes, orig, par, ws); !errors.Is(err, ErrDataCorrupted) {
		t.Fatalf("Verify expected ErrDataCorrupted, got %v", err)
	}

	locOrig := append([]*AlignedBuf(nil), orig...)
	locPar := append([]*AlignedBuf(nil), par...)
	locOrig[0] = nil
	locPar[0] = nil

	// Oversized maxLocations = math.MaxUint32 must stay bounded without OOM.
	rep, err := plan.Locate(shardBytes, locOrig, locPar, math.MaxUint32, ws)
	if err != nil {
		t.Fatalf("Locate failed: %v", err)
	}
	if rep.NumErrors != 2 || rep.NumErasures != 2 || rep.Truncated ||
		len(rep.ErrorIndices) != 2 || rep.ErrorIndices[0] != 2 || rep.ErrorIndices[1] != k+1 {
		t.Fatalf("unexpected Locate report: %+v", rep)
	}

	// Truncated maxLocations = 1.
	repTrunc, err := plan.Locate(shardBytes, locOrig, locPar, 1, ws)
	if err != nil {
		t.Fatalf("Locate truncated failed: %v", err)
	}
	if repTrunc.NumErrors != 2 || !repTrunc.Truncated || len(repTrunc.ErrorIndices) != 1 || repTrunc.ErrorIndices[0] != 2 {
		t.Fatalf("unexpected truncated Locate report: %+v", repTrunc)
	}

	// Uncorrectable: add 3rd error -> 2*3 + 2 = 8 > 6 -> zero bytes mutated!
	origUncorr := make([]*AlignedBuf, k)
	for i := range orig {
		origUncorr[i], _ = NewAlignedBufFromBytes(orig[i].Bytes())
	}
	defer freeBufs(origUncorr)
	origUncorr[4].Bytes()[64] ^= 0x3C
	uncorrSnap := make([][]byte, k)
	for i := range origUncorr {
		uncorrSnap[i] = append([]byte(nil), origUncorr[i].Bytes()...)
	}
	uOrig := append([]*AlignedBuf(nil), origUncorr...)
	uOrig[0] = nil
	recD0Sent, _ := NewAlignedBufFromBytes(bytes.Repeat([]byte{0xEE}, shardBytes))
	recP0Sent, _ := NewAlignedBufFromBytes(bytes.Repeat([]byte{0xDD}, shardBytes))
	defer recD0Sent.Close()
	defer recP0Sent.Close()
	uOutO := make([]*AlignedBuf, k)
	uOutP := make([]*AlignedBuf, r)
	uOutO[0] = recD0Sent
	uOutP[0] = recP0Sent

	if _, err := plan.Correct(shardBytes, uOrig, locPar, uOutO, uOutP, CorrectAll, r, ws); !errors.Is(err, ErrUncorrectable) {
		t.Fatalf("expected ErrUncorrectable, got %v", err)
	}
	for i := range origUncorr {
		if !bytes.Equal(origUncorr[i].Bytes(), uncorrSnap[i]) {
			t.Fatalf("uncorrectable Correct mutated orig[%d]", i)
		}
	}
	if !bytes.Equal(recD0Sent.Bytes(), bytes.Repeat([]byte{0xEE}, shardBytes)) ||
		!bytes.Equal(recP0Sent.Bytes(), bytes.Repeat([]byte{0xDD}, shardBytes)) {
		t.Fatalf("uncorrectable Correct mutated recovery buffers")
	}

	// CorrectLocateOnly: zero mutation.
	lrep, err := plan.Correct(shardBytes, locOrig, locPar, nil, nil, CorrectLocateOnly, r, ws)
	if err != nil {
		t.Fatalf("CorrectLocateOnly failed: %v", err)
	}
	if lrep.NumErrors != 2 || lrep.NumErasures != 2 {
		t.Fatalf("unexpected CorrectLocateOnly report: %+v", lrep)
	}

	// CorrectDataOnly: repairs data, leaves corrupted parity untouched.
	doOrig := make([]*AlignedBuf, k)
	for i := range orig {
		doOrig[i], _ = NewAlignedBufFromBytes(orig[i].Bytes())
	}
	defer freeBufs(doOrig)
	doPar := make([]*AlignedBuf, r)
	for j := range par {
		doPar[j], _ = NewAlignedBufFromBytes(par[j].Bytes())
	}
	defer freeBufs(doPar)
	par1Corrupt := append([]byte(nil), doPar[1].Bytes()...)
	doInO := append([]*AlignedBuf(nil), doOrig...)
	doInP := append([]*AlignedBuf(nil), doPar...)
	doInO[0], doInP[0] = nil, nil
	doOutO := make([]*AlignedBuf, k)
	doOutO[0], _ = NewAlignedBuf(shardBytes)
	defer doOutO[0].Close()
	if _, err := plan.Correct(shardBytes, doInO, doInP, doOutO, nil, CorrectDataOnly, r, ws); err != nil {
		t.Fatalf("CorrectDataOnly failed: %v", err)
	}
	if !bytes.Equal(doOutO[0].Bytes(), origRef[0]) ||
		!bytes.Equal(doOrig[2].Bytes(), origRef[2]) ||
		!bytes.Equal(doPar[1].Bytes(), par1Corrupt) {
		t.Fatalf("CorrectDataOnly verification failed")
	}

	// CorrectAll: repairs both data and parity bit-exact.
	outO := make([]*AlignedBuf, k)
	outP := make([]*AlignedBuf, r)
	outO[0], _ = NewAlignedBuf(shardBytes)
	outP[0], _ = NewAlignedBuf(shardBytes)
	defer outO[0].Close()
	defer outP[0].Close()
	crep, err := plan.Correct(shardBytes, locOrig, locPar, outO, outP, CorrectAll, r, ws)
	if err != nil {
		t.Fatalf("CorrectAll failed: %v", err)
	}
	if crep.NumErrors != 2 || crep.NumErasures != 2 {
		t.Fatalf("unexpected CorrectAll report: %+v", crep)
	}
	if !bytes.Equal(outO[0].Bytes(), origRef[0]) ||
		!bytes.Equal(outP[0].Bytes(), parRef[0]) ||
		!bytes.Equal(orig[2].Bytes(), origRef[2]) ||
		!bytes.Equal(par[1].Bytes(), parRef[1]) {
		t.Fatalf("CorrectAll bit-exact check failed")
	}
}

func TestConcurrentSharedPlan(t *testing.T) {
	const (
		k          = 10
		r          = 4
		shardBytes = 512
	)
	opts := DefaultOptions()
	opts.NumThreads = 2
	plan, err := NewPlan(k, r, shardBytes, &opts)
	if err != nil {
		t.Fatalf("NewPlan failed: %v", err)
	}
	defer plan.Close()

	ws1, _ := plan.WorkspaceBytes(shardBytes)
	ws2, _ := plan.VerifyWorkspaceBytes(shardBytes)
	ws3, _ := plan.CorrectWorkspaceBytes(shardBytes)
	wsNeed := max(ws1, max(ws2, ws3))

	var wg sync.WaitGroup
	errCh := make(chan error, 8)
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func(gid int) {
			defer wg.Done()
			ws, err := NewAlignedBuf(wsNeed)
			if err != nil {
				errCh <- err
				return
			}
			defer ws.Close()
			for iter := 0; iter < 6; iter++ {
				orig := make([]*AlignedBuf, k)
				for i := 0; i < k; i++ {
					b, err := NewAlignedBuf(shardBytes)
					if err != nil {
						freeBufs(orig)
						errCh <- err
						return
					}
					s := b.Bytes()
					for j := range s {
						s[j] = byte((gid*53 + iter*29 + i*17 + j) & 0xFF)
					}
					orig[i] = b
				}
				par := make([]*AlignedBuf, r)
				for j := 0; j < r; j++ {
					b, err := NewAlignedBuf(shardBytes)
					if err != nil {
						freeBufs(orig)
						freeBufs(par)
						errCh <- err
						return
					}
					par[j] = b
				}
				if err := plan.Encode(shardBytes, orig, par, ws); err != nil {
					freeBufs(orig)
					freeBufs(par)
					errCh <- err
					return
				}
				if err := plan.Verify(shardBytes, orig, par, ws); err != nil {
					freeBufs(orig)
					freeBufs(par)
					errCh <- err
					return
				}
				freeBufs(orig)
				freeBufs(par)
			}
		}(g)
	}
	wg.Wait()
	close(errCh)
	for err := range errCh {
		t.Fatalf("concurrent worker failed: %v", err)
	}
}

func TestFrozenGoldenWireVectors(t *testing.T) {
	isas, err := SupportedISAs()
	if err != nil {
		t.Fatalf("SupportedISAs failed: %v", err)
	}
	raw, err := os.ReadFile(filepath.Join("..", "..", "..", "tests", "wire_vectors.json"))
	if err != nil {
		t.Fatalf("failed to read wire_vectors.json: %v", err)
	}
	var doc wireVectorFile
	if err := json.Unmarshal(raw, &doc); err != nil {
		t.Fatalf("failed to parse wire_vectors.json: %v", err)
	}
	if doc.FormatVersion != 1 {
		t.Fatalf("unexpected format_version %d", doc.FormatVersion)
	}
	if len(doc.Vectors) != 11 {
		t.Fatalf("expected 11 golden wire vectors, got %d", len(doc.Vectors))
	}

	for _, v := range doc.Vectors {
		eng, err := ParseEngineName(v.Engine)
		if err != nil {
			t.Fatalf("vector %s ParseEngineName: %v", v.Name, err)
		}
		func(v wireVector, eng Engine) {
			orig := makeDeterministicShards(t, v.K, v.ShardBytes, v.Seed)
			defer freeBufs(orig)
			for _, isa := range isas {
				func(isa CpuIsa) {
					opts := DefaultOptions()
					opts.Engine = eng
					opts.CpuIsa = isa
					plan, err := NewPlan(uint32(v.K), uint32(v.R), v.ShardBytes, &opts)
					if err != nil {
						t.Fatalf("vector %s isa %s NewPlan: %v", v.Name, isa, err)
					}
					defer plan.Close()
					if gotEng := plan.Engine().String(); gotEng != v.ResolvedEngine {
						t.Fatalf("vector %s isa %s resolved engine %q != %q", v.Name, isa, gotEng, v.ResolvedEngine)
					}
					ws1, err := plan.WorkspaceBytes(v.ShardBytes)
					if err != nil {
						t.Fatalf("vector %s WorkspaceBytes: %v", v.Name, err)
					}
					ws2, err := plan.VerifyWorkspaceBytes(v.ShardBytes)
					if err != nil {
						t.Fatalf("vector %s VerifyWorkspaceBytes: %v", v.Name, err)
					}
					ws, err := NewAlignedBuf(max(ws1, ws2))
					if err != nil {
						t.Fatalf("vector %s NewAlignedBuf ws: %v", v.Name, err)
					}
					defer ws.Close()
					par := makeEmptyShards(t, v.R, v.ShardBytes)
					defer freeBufs(par)
					if err := plan.Encode(v.ShardBytes, orig, par, ws); err != nil {
						t.Fatalf("vector %s isa %s Encode: %v", v.Name, isa, err)
					}
					if err := plan.Verify(v.ShardBytes, orig, par, ws); err != nil {
						t.Fatalf("vector %s isa %s Verify: %v", v.Name, isa, err)
					}

					totalBytes, err := checkedMulInt(v.R, v.ShardBytes)
					if err != nil {
						t.Fatalf("checkedMulInt: %v", err)
					}
					got := make([]byte, 0, totalBytes)
					for _, p := range par {
						got = append(got, p.Bytes()...)
					}
					sum := sha256.Sum256(got)
					if gotSHA := hex.EncodeToString(sum[:]); gotSHA != v.ParitySHA256 {
						t.Fatalf("vector %s isa %s sha256 mismatch: got %s want %s", v.Name, isa, gotSHA, v.ParitySHA256)
					}
					if len(got) >= 32 {
						if hex.EncodeToString(got[:32]) != v.ParityHead32Hex {
							t.Fatalf("vector %s isa %s head32 mismatch", v.Name, isa)
						}
						if hex.EncodeToString(got[len(got)-32:]) != v.ParityTail32Hex {
							t.Fatalf("vector %s isa %s tail32 mismatch", v.Name, isa)
						}
					}
					if v.ParityHex != "" && hex.EncodeToString(got) != v.ParityHex {
						t.Fatalf("vector %s isa %s full parity hex mismatch", v.Name, isa)
					}
				}(isa)
			}
		}(v, eng)
	}
}

func FuzzCheetahRoundTrip(f *testing.F) {
	f.Add(uint8(4), uint8(2), uint8(1), uint8(0), uint64(0x05), []byte{1, 2, 3, 4})
	f.Add(uint8(10), uint8(4), uint8(3), uint8(1), uint64(0x55), []byte{0xAA, 0x55, 0x11})
	f.Add(uint8(16), uint8(6), uint8(2), uint8(2), uint64(0x10103), []byte{0xFF, 0x00, 0x7E})
	f.Add(uint8(8), uint8(1), uint8(4), uint8(3), uint64(0x01), []byte{0x42})

	f.Fuzz(func(t *testing.T, kRaw, rRaw, blocksRaw, engRaw uint8, eraseMask uint64, seedBytes []byte) {
		k := int(kRaw%32) + 1
		r := int(rRaw%8) + 1
		shardBytes := (int(blocksRaw%8) + 1) * Granularity
		eng := Engine(engRaw % 4)

		opts := DefaultOptions()
		opts.Engine = eng
		plan, err := NewPlan(uint32(k), uint32(r), shardBytes, &opts)
		if err != nil {
			t.Fatalf("NewPlan(%d,%d,%d,%s) failed: %v", k, r, shardBytes, eng, err)
		}
		defer plan.Close()

		optsScalar := opts
		optsScalar.CpuIsa = CpuIsaScalar
		scalarPlan, err := NewPlan(uint32(k), uint32(r), shardBytes, &optsScalar)
		if err != nil {
			t.Fatalf("NewPlan scalar failed: %v", err)
		}
		defer scalarPlan.Close()

		ws1, _ := plan.WorkspaceBytes(shardBytes)
		ws2, _ := plan.VerifyWorkspaceBytes(shardBytes)
		sws1, _ := scalarPlan.WorkspaceBytes(shardBytes)
		ws, err := NewAlignedBuf(max(max(ws1, ws2), sws1))
		if err != nil {
			t.Fatalf("NewAlignedBuf ws: %v", err)
		}
		defer ws.Close()

		orig := make([]*AlignedBuf, k)
		for i := 0; i < k; i++ {
			b, err := NewAlignedBuf(shardBytes)
			if err != nil {
				freeBufs(orig)
				t.Fatalf("NewAlignedBuf orig: %v", err)
			}
			s := b.Bytes()
			for j := range s {
				v := byte((i*37 + j*13 + 7) & 0xFF)
				if len(seedBytes) > 0 {
					v ^= seedBytes[(i*shardBytes+j)%len(seedBytes)]
				}
				s[j] = v
			}
			orig[i] = b
		}
		defer freeBufs(orig)

		par := makeEmptyShards(t, r, shardBytes)
		defer freeBufs(par)
		scalarPar := makeEmptyShards(t, r, shardBytes)
		defer freeBufs(scalarPar)

		if err := plan.Encode(shardBytes, orig, par, ws); err != nil {
			t.Fatalf("Encode failed: %v", err)
		}
		if err := scalarPlan.Encode(shardBytes, orig, scalarPar, ws); err != nil {
			t.Fatalf("Scalar Encode failed: %v", err)
		}
		for j := 0; j < r; j++ {
			if !bytes.Equal(par[j].Bytes(), scalarPar[j].Bytes()) {
				t.Fatalf("cross-ISA parity mismatch on shard %d (%s vs SCALAR)", j, plan.ISA())
			}
		}
		if err := plan.Verify(shardBytes, orig, par, ws); err != nil {
			t.Fatalf("Verify failed: %v", err)
		}

		// Select up to r erasures across data + parity shards using eraseMask.
		decOrig := append([]*AlignedBuf(nil), orig...)
		decPar := append([]*AlignedBuf(nil), par...)
		recOrig := make([]*AlignedBuf, k)
		recPar := make([]*AlignedBuf, r)
		defer freeBufs(recOrig)
		defer freeBufs(recPar)

		erased := 0
		for i := 0; i < k && erased < r; i++ {
			if ((eraseMask >> uint(i%64)) & 1) != 0 {
				decOrig[i] = nil
				recOrig[i], _ = NewAlignedBuf(shardBytes)
				erased++
			}
		}
		for j := 0; j < r && erased < r; j++ {
			if ((eraseMask >> uint((k+j)%64)) & 1) != 0 {
				decPar[j] = nil
				recPar[j], _ = NewAlignedBuf(shardBytes)
				erased++
			}
		}

		if err := plan.DecodeAll(shardBytes, decOrig, decPar, recOrig, recPar, ws); err != nil {
			t.Fatalf("DecodeAll failed (k=%d r=%d erased=%d): %v", k, r, erased, err)
		}
		for i := 0; i < k; i++ {
			if recOrig[i] != nil && !bytes.Equal(recOrig[i].Bytes(), orig[i].Bytes()) {
				t.Fatalf("DecodeAll data[%d] mismatch", i)
			}
		}
		for j := 0; j < r; j++ {
			if recPar[j] != nil && !bytes.Equal(recPar[j].Bytes(), par[j].Bytes()) {
				t.Fatalf("DecodeAll parity[%d] mismatch", j)
			}
		}
	})
}

func FuzzCheetahCorrect(f *testing.F) {
	f.Add(uint8(8), uint8(4), uint8(1), uint8(0), uint8(1), uint8(1), uint8(1), uint16(7), uint8(0x5A))
	f.Add(uint8(12), uint8(6), uint8(2), uint8(1), uint8(1), uint8(2), uint8(2), uint16(33), uint8(0xA5))
	f.Add(uint8(6), uint8(4), uint8(1), uint8(2), uint8(0), uint8(0), uint8(3), uint16(12), uint8(0xFF))
	f.Add(uint8(10), uint8(4), uint8(3), uint8(3), uint8(2), uint8(1), uint8(2), uint16(99), uint8(0x3C))

	f.Fuzz(func(t *testing.T, kRaw, rRaw, blocksRaw, engRaw, modeRaw, sRaw, eRaw uint8, posSeed uint16, xorByte uint8) {
		k := int(kRaw%20) + 2
		r := int(rRaw%7) + 2
		shardBytes := (int(blocksRaw%4) + 1) * Granularity
		eng := Engine(engRaw % 4)
		mode := CorrectFlags(modeRaw % 3)
		if xorByte == 0 {
			xorByte = 0x5A
		}

		opts := DefaultOptions()
		opts.Engine = eng
		plan, err := NewPlan(uint32(k), uint32(r), shardBytes, &opts)
		if err != nil {
			t.Fatalf("NewPlan failed: %v", err)
		}
		defer plan.Close()

		ws1, _ := plan.WorkspaceBytes(shardBytes)
		ws2, _ := plan.CorrectWorkspaceBytes(shardBytes)
		ws, err := NewAlignedBuf(max(ws1, ws2))
		if err != nil {
			t.Fatalf("NewAlignedBuf ws: %v", err)
		}
		defer ws.Close()

		orig := makeDeterministicShards(t, k, shardBytes, int(posSeed&0xFF))
		defer freeBufs(orig)
		par := makeEmptyShards(t, r, shardBytes)
		defer freeBufs(par)
		if err := plan.Encode(shardBytes, orig, par, ws); err != nil {
			t.Fatalf("Encode failed: %v", err)
		}

		origRef := make([][]byte, k)
		for i := range orig {
			origRef[i] = append([]byte(nil), orig[i].Bytes()...)
		}
		parRef := make([][]byte, r)
		for j := range par {
			parRef[j] = append([]byte(nil), par[j].Bytes()...)
		}

		total := k + r
		// Build a deterministic permutation of [0..k+r) from posSeed.
		perm := make([]int, total)
		for i := range perm {
			perm[i] = i
		}
		st := uint32(posSeed) + 1
		for i := total - 1; i > 0; i-- {
			st = st*1664525 + 1013904223
			j := int(st % uint32(i+1))
			perm[i], perm[j] = perm[j], perm[i]
		}

		sCount := int(sRaw) % (r + 2) // includes s == r+1 (NeedMoreData)
		if sCount > total {
			sCount = total
		}
		eMax := total - sCount
		eCount := int(eRaw) % (r/2 + 2)
		if eCount > eMax {
			eCount = eMax
		}

		inOrig := append([]*AlignedBuf(nil), orig...)
		inPar := append([]*AlignedBuf(nil), par...)
		outOrig := make([]*AlignedBuf, k)
		outPar := make([]*AlignedBuf, r)
		defer freeBufs(outOrig)
		defer freeBufs(outPar)

		for idx := 0; idx < sCount; idx++ {
			p := perm[idx]
			if p < k {
				inOrig[p] = nil
				outOrig[p], _ = NewAlignedBufFromBytes(bytes.Repeat([]byte{0xEE}, shardBytes))
			} else {
				inPar[p-k] = nil
				outPar[p-k], _ = NewAlignedBufFromBytes(bytes.Repeat([]byte{0xDD}, shardBytes))
			}
		}

		corrupted := make(map[int]bool, eCount)
		bytePos := int(posSeed) % shardBytes
		for idx := 0; idx < eCount; idx++ {
			p := perm[sCount+idx]
			corrupted[p] = true
			if p < k {
				orig[p].Bytes()[bytePos] ^= xorByte
			} else {
				par[p-k].Bytes()[bytePos] ^= xorByte
			}
		}

		origPre := make([][]byte, k)
		for i := range orig {
			origPre[i] = append([]byte(nil), orig[i].Bytes()...)
		}
		parPre := make([][]byte, r)
		for j := range par {
			parPre[j] = append([]byte(nil), par[j].Bytes()...)
		}

		var passOutO, passOutP []*AlignedBuf
		if mode != CorrectLocateOnly {
			passOutO = outOrig
		}
		if mode == CorrectAll {
			passOutP = outPar
		}

		rep, err := plan.Correct(shardBytes, inOrig, inPar, passOutO, passOutP, mode, uint32(r), ws)

		if sCount > r {
			if !errors.Is(err, ErrNeedMoreData) {
				t.Fatalf("s=%d > r=%d expected ErrNeedMoreData, got %v", sCount, r, err)
			}
			for i := range orig {
				if !bytes.Equal(orig[i].Bytes(), origPre[i]) {
					t.Fatalf("ErrNeedMoreData mutated orig[%d]", i)
				}
			}
			for j := range par {
				if !bytes.Equal(par[j].Bytes(), parPre[j]) {
					t.Fatalf("ErrNeedMoreData mutated par[%d]", j)
				}
			}
			return
		}

		if 2*eCount+sCount <= r {
			if err != nil {
				t.Fatalf("correctable (k=%d r=%d s=%d e=%d mode=%d) failed: %v", k, r, sCount, eCount, mode, err)
			}
			if int(rep.NumErrors) != eCount || int(rep.NumErasures) != sCount {
				t.Fatalf("report count mismatch: got (%d,%d) want (%d,%d)", rep.NumErrors, rep.NumErasures, eCount, sCount)
			}
			if len(rep.ErrorIndices) != eCount {
				t.Fatalf("report indices len %d != %d", len(rep.ErrorIndices), eCount)
			}
			for idx, gotPos := range rep.ErrorIndices {
				if idx > 0 && rep.ErrorIndices[idx-1] >= gotPos {
					t.Fatalf("error indices not strictly sorted: %v", rep.ErrorIndices)
				}
				if !corrupted[int(gotPos)] {
					t.Fatalf("unexpected error index %d", gotPos)
				}
			}

			switch mode {
			case CorrectLocateOnly:
				for i := range orig {
					if !bytes.Equal(orig[i].Bytes(), origPre[i]) {
						t.Fatalf("LocateOnly mutated orig[%d]", i)
					}
				}
				for j := range par {
					if !bytes.Equal(par[j].Bytes(), parPre[j]) {
						t.Fatalf("LocateOnly mutated par[%d]", j)
					}
				}
			case CorrectDataOnly:
				for i := 0; i < k; i++ {
					if inOrig[i] == nil {
						if !bytes.Equal(outOrig[i].Bytes(), origRef[i]) {
							t.Fatalf("DataOnly erased orig[%d] mismatch", i)
						}
					} else if !bytes.Equal(orig[i].Bytes(), origRef[i]) {
						t.Fatalf("DataOnly repaired orig[%d] mismatch", i)
					}
				}
				for j := 0; j < r; j++ {
					if !bytes.Equal(par[j].Bytes(), parPre[j]) {
						t.Fatalf("DataOnly mutated read-only par[%d]", j)
					}
				}
			case CorrectAll:
				for i := 0; i < k; i++ {
					if inOrig[i] == nil {
						if !bytes.Equal(outOrig[i].Bytes(), origRef[i]) {
							t.Fatalf("CorrectAll erased orig[%d] mismatch", i)
						}
					} else if !bytes.Equal(orig[i].Bytes(), origRef[i]) {
						t.Fatalf("CorrectAll repaired orig[%d] mismatch", i)
					}
				}
				for j := 0; j < r; j++ {
					if inPar[j] == nil {
						if !bytes.Equal(outPar[j].Bytes(), parRef[j]) {
							t.Fatalf("CorrectAll erased par[%d] mismatch", j)
						}
					} else if !bytes.Equal(par[j].Bytes(), parRef[j]) {
						t.Fatalf("CorrectAll repaired par[%d] mismatch", j)
					}
				}
			}
			return
		}

		// Beyond guaranteed bounded-distance radius (2*e + s > r): if Correct fails,
		// it must return ErrUncorrectable and mutate ZERO caller bytes.
		if err != nil {
			if !errors.Is(err, ErrUncorrectable) {
				t.Fatalf("2e+s=%d > r=%d unexpected error: %v", 2*eCount+sCount, r, err)
			}
			for i := range orig {
				if !bytes.Equal(orig[i].Bytes(), origPre[i]) {
					t.Fatalf("Uncorrectable mutated orig[%d]", i)
				}
			}
			for j := range par {
				if !bytes.Equal(par[j].Bytes(), parPre[j]) {
					t.Fatalf("Uncorrectable mutated par[%d]", j)
				}
			}
			for i := range outOrig {
				if outOrig[i] != nil && !bytes.Equal(outOrig[i].Bytes(), bytes.Repeat([]byte{0xEE}, shardBytes)) {
					t.Fatalf("Uncorrectable mutated outOrig[%d]", i)
				}
			}
			for j := range outPar {
				if outPar[j] != nil && !bytes.Equal(outPar[j].Bytes(), bytes.Repeat([]byte{0xDD}, shardBytes)) {
					t.Fatalf("Uncorrectable mutated outPar[%d]", j)
				}
			}
		}
	})
}
