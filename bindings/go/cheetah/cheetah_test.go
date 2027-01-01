package cheetah_test

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"sync"
	"testing"

	"github.com/catid/cheetah/bindings/go/cheetah"
)

func fillBuf(b []byte, idx, salt int) {
	for i := range b {
		b[i] = byte(((idx * 37) + (i * 13) + salt) & 0xFF)
	}
}

func TestABIAndSupportedISAs(t *testing.T) {
	isa := cheetah.DetectedISA()
	if isa == cheetah.CpuIsaAuto {
		t.Fatalf("DetectedISA returned Auto")
	}
	if cheetah.EngineName(cheetah.EnginePhiLCH16) != "PHILCH16" {
		t.Fatalf("PHILCH16 name mismatch: %s", cheetah.EngineName(cheetah.EnginePhiLCH16))
	}
	if cheetah.EngineName(cheetah.EnginePhiLCH32) != "PHILCH32" {
		t.Fatalf("PHILCH32 name mismatch: %s", cheetah.EngineName(cheetah.EnginePhiLCH32))
	}
	if cheetah.ISAName(cheetah.CpuIsaNEONSHA3) != "NEON_SHA3" {
		t.Fatalf("NEON_SHA3 name mismatch: %s", cheetah.ISAName(cheetah.CpuIsaNEONSHA3))
	}
	if cheetah.ISAName(cheetah.CpuIsaSVE2) != "SVE2" {
		t.Fatalf("SVE2 name mismatch: %s", cheetah.ISAName(cheetah.CpuIsaSVE2))
	}
	if cheetah.ISAName(cheetah.CpuIsaWasmSIMD128) != "WASM_SIMD128" {
		t.Fatalf("WASM_SIMD128 name mismatch: %s", cheetah.ISAName(cheetah.CpuIsaWasmSIMD128))
	}
	isas, err := cheetah.SupportedISAs()
	if err != nil || len(isas) == 0 {
		t.Fatalf("SupportedISAs failed: %v (len=%d)", err, len(isas))
	}
}

func TestSharedThreadPoolAndConcurrentPlans(t *testing.T) {
	pool, err := cheetah.NewThreadPool(4, cheetah.SpinHoldOff)
	if err != nil {
		t.Fatalf("NewThreadPool: %v", err)
	}
	defer pool.Close()
	if pool.NumThreads() < 1 {
		t.Fatalf("pool.NumThreads() = %d", pool.NumThreads())
	}

	opts1 := cheetah.DefaultOptions()
	opts1.Pool = pool
	plan1, err := cheetah.NewPlan(12, 4, &opts1)
	if err != nil {
		t.Fatalf("NewPlan 12+4: %v", err)
	}
	defer plan1.Close()

	opts2 := cheetah.DefaultOptions()
	opts2.Pool = pool
	opts2.Engine = cheetah.EnginePhiLCH16
	plan2, err := cheetah.NewPlan(24, 8, &opts2)
	if err != nil {
		t.Fatalf("NewPlan 24+8: %v", err)
	}
	defer plan2.Close()

	var wg sync.WaitGroup
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func(gid int) {
			defer wg.Done()
			pl := plan1
			if gid%2 == 1 {
				pl = plan2
			}
			k := int(pl.OriginalCount())
			r := int(pl.RecoveryCount())
			const s = 2048
			sc, err := cheetah.NewScratch(pl, s)
			if err != nil {
				t.Errorf("NewScratch: %v", err)
				return
			}
			defer sc.Close()

			shards := make([]*cheetah.AlignedBuf, k+r)
			for i := range shards {
				b, err := cheetah.NewAlignedBuf(s)
				if err != nil {
					t.Errorf("NewAlignedBuf: %v", err)
					return
				}
				defer b.Close()
				if i < k {
					fillBuf(b.Bytes(), i, gid*97+1)
				}
				shards[i] = b
			}
			if err := pl.Encode(s, shards[:k], shards[k:], sc); err != nil {
				t.Errorf("Encode: %v", err)
				return
			}
			ok, err := pl.Verify(s, shards[:k], shards[k:], sc)
			if err != nil || !ok {
				t.Errorf("Verify: ok=%v err=%v", ok, err)
				return
			}
			lost := gid % k
			golden := shards[lost].CloneBytes()
			clear(shards[lost].Bytes())
			erased := make([]bool, k+r)
			erased[lost] = true
			if err := pl.Recover(s, shards, erased, cheetah.RecoverDataOnly|cheetah.RecoverFlagPrevalidated, sc); err != nil {
				t.Errorf("Recover: %v", err)
				return
			}
			if !bytes.Equal(shards[lost].Bytes(), golden) {
				t.Errorf("Recovered shard %d mismatch", lost)
			}
		}(g)
	}
	wg.Wait()
}

// W4-P0-17 regression test: Plan must retain the acquired *threadPoolState directly rather
// than the mutable outer *ThreadPool wrapper, surviving *poolA = *poolB reassignment and
// early pool.Close() before plan.Close().
func TestThreadPoolStructReassignmentAndEarlyClose(t *testing.T) {
	t.Run("EarlyPoolCloseBeforePlanClose", func(t *testing.T) {
		pool, err := cheetah.NewThreadPool(2, cheetah.SpinHoldOff)
		if err != nil {
			t.Fatalf("NewThreadPool: %v", err)
		}
		opts := cheetah.DefaultOptions()
		opts.Pool = pool
		plan, err := cheetah.NewPlan(16, 4, &opts)
		if err != nil {
			pool.Close()
			t.Fatalf("NewPlan: %v", err)
		}
		// Close outer pool BEFORE plan.Close(): new plans must be rejected, while live plan keeps working!
		pool.Close()
		if pool.NumThreads() != 0 {
			plan.Close()
			t.Fatalf("closed pool.NumThreads() = %d, want 0", pool.NumThreads())
		}
		if _, err := cheetah.NewPlan(8, 2, &opts); !errors.Is(err, cheetah.ErrInvalidArgument) {
			plan.Close()
			t.Fatalf("NewPlan on closed pool = %v, want ErrInvalidArgument", err)
		}

		const s = 4096
		data := make([][]byte, 16)
		parity := make([][]byte, 4)
		for i := range data {
			data[i] = make([]byte, s)
			fillBuf(data[i], i, 33)
		}
		for i := range parity {
			parity[i] = make([]byte, s)
		}
		if err := plan.EncodeBytes(data, parity, nil); err != nil {
			plan.Close()
			t.Fatalf("EncodeBytes after early pool.Close(): %v", err)
		}
		ok, err := plan.VerifyBytes(data, parity, nil)
		if err != nil || !ok {
			plan.Close()
			t.Fatalf("VerifyBytes after early pool.Close(): ok=%v err=%v", ok, err)
		}
		plan.Close()
	})

	t.Run("OuterStructReassignment", func(t *testing.T) {
		poolA, err := cheetah.NewThreadPool(2, cheetah.SpinHoldOff)
		if err != nil {
			t.Fatalf("NewThreadPool A: %v", err)
		}
		poolB, err := cheetah.NewThreadPool(2, cheetah.SpinHoldOff)
		if err != nil {
			poolA.Close()
			t.Fatalf("NewThreadPool B: %v", err)
		}

		optsA := cheetah.DefaultOptions()
		optsA.Pool = poolA
		planA, err := cheetah.NewPlan(8, 2, &optsA)
		if err != nil {
			poolA.Close()
			poolB.Close()
			t.Fatalf("NewPlan A: %v", err)
		}

		optsB := cheetah.DefaultOptions()
		optsB.Pool = poolB
		planB, err := cheetah.NewPlan(16, 4, &optsB)
		if err != nil {
			planA.Close()
			poolA.Close()
			poolB.Close()
			t.Fatalf("NewPlan B: %v", err)
		}

		// Mark poolA closing before overwriting the outer struct value *poolA = *poolB.
		poolA.Close()
		*poolA = *poolB

		// Closing planA must release poolA's original state (destroying poolA cleanly) and MUST NOT
		// decrement poolB's reference count!
		planA.Close()

		// Now close poolB while planB is still live: poolB's C pool must remain alive for planB!
		poolB.Close()

		const s = 4096
		shards := make([][]byte, 20)
		for i := range shards {
			shards[i] = make([]byte, s)
			if i < 16 {
				fillBuf(shards[i], i, 91)
			}
		}
		if err := planB.EncodeBytes(shards[:16], shards[16:], nil); err != nil {
			planB.Close()
			t.Fatalf("planB.EncodeBytes after *poolA=*poolB + planA.Close() + poolB.Close(): %v", err)
		}
		ok, err := planB.VerifyBytes(shards[:16], shards[16:], nil)
		if err != nil || !ok {
			planB.Close()
			t.Fatalf("planB.VerifyBytes failed: ok=%v err=%v", ok, err)
		}
		planB.Close()
	})
}

func TestZeroAllocsAlignedBufScratchAndU128Heapsort(t *testing.T) {
	const k, r, s = 256, 16, 128
	const u = 128 // U > 64 regression test for W4-P1-18!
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

	shards := make([]*cheetah.AlignedBuf, k+r)
	for i := range shards {
		b, err := cheetah.NewAlignedBuf(s)
		if err != nil {
			t.Fatalf("NewAlignedBuf: %v", err)
		}
		defer b.Close()
		if i < k {
			fillBuf(b.Bytes(), i, 77)
		}
		shards[i] = b
	}
	// Reverse data buffer order to force >24-element O(N log N) heapsort + dedup lock path!
	for lo, hi := 0, k-1; lo < hi; lo, hi = lo+1, hi-1 {
		shards[lo], shards[hi] = shards[hi], shards[lo]
	}
	erased := make([]bool, k+r)
	erased[1] = true

	if err := plan.Encode(s, shards[:k], shards[k:], sc); err != nil {
		t.Fatalf("warm Encode: %v", err)
	}
	allocsEnc := testing.AllocsPerRun(50, func() {
		if err := plan.Encode(s, shards[:k], shards[k:], sc); err != nil {
			t.Fatalf("Encode: %v", err)
		}
	})
	if allocsEnc != 0 {
		t.Fatalf("AlignedBuf Encode allocs = %.1f, want 0", allocsEnc)
	}
	allocsVer := testing.AllocsPerRun(50, func() {
		ok, err := plan.Verify(s, shards[:k], shards[k:], sc)
		if err != nil || !ok {
			t.Fatalf("Verify: ok=%v err=%v", ok, err)
		}
	})
	if allocsVer != 0 {
		t.Fatalf("AlignedBuf Verify allocs = %.1f, want 0", allocsVer)
	}
	allocsRec := testing.AllocsPerRun(50, func() {
		if err := plan.Recover(s, shards, erased, cheetah.RecoverDataOnly, sc); err != nil {
			t.Fatalf("Recover: %v", err)
		}
	})
	if allocsRec != 0 {
		t.Fatalf("AlignedBuf Recover allocs = %.1f, want 0", allocsRec)
	}

	// Verify NewScratch pre-allocated full K = 256 (> 64) C update descriptors up front.
	if sc.UpdateCapacity() != k {
		t.Fatalf("NewScratch UpdateCapacity = %d, want %d", sc.UpdateCapacity(), k)
	}

	// Build U = 128 AlignedParityUpdate items (exercise NewScratchOps with explicit maxUpdates = 128
	// WITHOUT pre-warming UpdateParity so any C.calloc descriptor cap regression is caught on run #1!).
	scU128, err := cheetah.NewScratchOps(plan, s, cheetah.OpUpdate|cheetah.OpVerify, u)
	if err != nil {
		t.Fatalf("NewScratchOps(U=128): %v", err)
	}
	defer scU128.Close()
	if scU128.UpdateCapacity() != u {
		t.Fatalf("NewScratchOps(U=128) UpdateCapacity = %d, want %d", scU128.UpdateCapacity(), u)
	}
	baseCAllocs := scU128.CAllocCount()
	if baseCAllocs == 0 {
		t.Fatalf("expected non-zero initial C slab allocations in NewScratchOps")
	}

	zeroDeltas := make([]*cheetah.AlignedBuf, u)
	upds := make([]cheetah.AlignedParityUpdate, u)
	for i := 0; i < u; i++ {
		zb, err := cheetah.NewAlignedBuf(s) // all-zero delta preserves codeword across repeated runs
		if err != nil {
			t.Fatalf("NewAlignedBuf delta: %v", err)
		}
		defer zb.Close()
		zeroDeltas[i] = zb
		upds[i] = cheetah.AlignedDeltaUpdate(uint32((u-1-i)*2), zb)
	}
	allocsUpd := testing.AllocsPerRun(50, func() {
		if err := plan.UpdateParity(s, upds, shards[k:], scU128); err != nil {
			t.Fatalf("UpdateParity(U=128): %v", err)
		}
	})
	if allocsUpd != 0 {
		t.Fatalf("AlignedBuf UpdateParity(U=128) Go allocs = %.1f, want 0", allocsUpd)
	}
	if scU128.CAllocCount() != baseCAllocs {
		t.Fatalf("UpdateParity(U=128) performed %d unexpected C slab allocation(s) after NewScratchOps",
			scU128.CAllocCount()-baseCAllocs)
	}
	ok, err := plan.Verify(s, shards[:k], shards[k:], scU128)
	if err != nil || !ok {
		t.Fatalf("Verify after U=128 UpdateParity: ok=%v err=%v", ok, err)
	}
	if scU128.CAllocCount() != baseCAllocs {
		t.Fatalf("Verify performed %d unexpected C slab allocation(s) after NewScratchOps",
			scU128.CAllocCount()-baseCAllocs)
	}

	// Positive control: lazy NewEmptyScratch grows C descriptor capacity once on first U=128 call, then 0 times.
	lazySc := cheetah.NewEmptyScratch()
	defer lazySc.Close()
	if lazySc.UpdateCapacity() != 0 || lazySc.CAllocCount() != 0 {
		t.Fatalf("expected empty lazy Scratch before first call")
	}
	if err := plan.UpdateParity(s, upds, shards[k:], lazySc); err != nil {
		t.Fatalf("first lazy UpdateParity(U=128): %v", err)
	}
	lazyAfterFirst := lazySc.CAllocCount()
	if lazySc.UpdateCapacity() != u || lazyAfterFirst == 0 {
		t.Fatalf("lazy Scratch did not record C descriptor growth: cap=%d allocs=%d", lazySc.UpdateCapacity(), lazyAfterFirst)
	}
	lazyAllocs := testing.AllocsPerRun(20, func() {
		if err := plan.UpdateParity(s, upds, shards[k:], lazySc); err != nil {
			t.Fatalf("steady lazy UpdateParity(U=128): %v", err)
		}
	})
	if lazyAllocs != 0 || lazySc.CAllocCount() != lazyAfterFirst {
		t.Fatalf("steady lazy UpdateParity(U=128): Go allocs=%.1f, C alloc delta=%d",
			lazyAllocs, lazySc.CAllocCount()-lazyAfterFirst)
	}
}

// W4-P1-18: Full SHA-256 + ResolvedEngine + VerifyBytes cross-ISA verification across ALL 11
// frozen wire vectors in tests/wire_vectors.json.
func TestFrozenWireVectorsGo(t *testing.T) {
	isas, err := cheetah.SupportedISAs()
	if err != nil || len(isas) == 0 {
		t.Fatalf("SupportedISAs: %v (len=%d)", err, len(isas))
	}

	p := filepath.Join("..", "..", "..", "tests", "wire_vectors.json")
	raw, err := os.ReadFile(p)
	if err != nil {
		t.Fatalf("ReadFile(%s): %v", p, err)
	}
	var doc struct {
		Vectors []struct {
			Name            string `json:"name"`
			Engine          string `json:"engine"`
			ResolvedEngine  string `json:"resolved_engine"`
			K               uint32 `json:"k"`
			R               uint32 `json:"r"`
			ShardBytes      int    `json:"shard_bytes"`
			Seed            int    `json:"seed"`
			ParitySHA256    string `json:"parity_sha256"`
			ParityHead32Hex string `json:"parity_head32_hex"`
			ParityTail32Hex string `json:"parity_tail32_hex"`
			ParityHex       string `json:"parity_hex"`
		} `json:"vectors"`
	}
	if err := json.Unmarshal(raw, &doc); err != nil {
		t.Fatalf("Unmarshal wire_vectors.json: %v", err)
	}
	if len(doc.Vectors) != 11 {
		t.Fatalf("expected 11 vectors, got %d", len(doc.Vectors))
	}

	for _, v := range doc.Vectors {
		eng, err := cheetah.ParseWireEngineName(v.Engine, v.K, v.R)
		if err != nil {
			t.Fatalf("ParseWireEngineName(%s): %v", v.Engine, err)
		}
		wantResolved, err := cheetah.ParseWireEngineName(v.ResolvedEngine, v.K, v.R)
		if err != nil {
			t.Fatalf("ParseWireEngineName(resolved %s): %v", v.ResolvedEngine, err)
		}

		data := make([][]byte, v.K)
		dataSlab := make([]byte, int(v.K)*v.ShardBytes)
		for i := 0; i < int(v.K); i++ {
			sl := dataSlab[i*v.ShardBytes : (i+1)*v.ShardBytes]
			fillBuf(sl, i, v.Seed)
			data[i] = sl
		}

		for _, isa := range isas {
			opts := cheetah.DefaultOptions()
			opts.Engine = eng
			opts.CpuIsa = isa
			opts.HintShardBytes = uint32(v.ShardBytes)
			plan, err := cheetah.NewPlan(v.K, v.R, &opts)
			if err != nil {
				t.Fatalf("%s [%s] NewPlan: %v", v.Name, isa, err)
			}
			if plan.ISA() != isa {
				gotISA := plan.ISA()
				plan.Close()
				t.Fatalf("%s [%s] resolved ISA = %s, want %s", v.Name, isa, gotISA, isa)
			}
			if plan.Engine() != wantResolved {
				gotEng := plan.Engine()
				plan.Close()
				t.Fatalf("%s [%s] resolved engine = %s, want %s", v.Name, isa, gotEng, wantResolved)
			}

			parSlab := make([]byte, int(v.R)*v.ShardBytes)
			par := make([][]byte, v.R)
			for r := 0; r < int(v.R); r++ {
				par[r] = parSlab[r*v.ShardBytes : (r+1)*v.ShardBytes]
			}
			sc, err := cheetah.NewScratch(plan, v.ShardBytes)
			if err != nil {
				plan.Close()
				t.Fatalf("%s [%s] NewScratch: %v", v.Name, isa, err)
			}
			if err := plan.EncodeBytes(data, par, sc); err != nil {
				sc.Close()
				plan.Close()
				t.Fatalf("%s [%s] EncodeBytes: %v", v.Name, isa, err)
			}
			ok, err := plan.VerifyBytes(data, par, sc)
			sc.Close()
			plan.Close()
			if err != nil || !ok {
				t.Fatalf("%s [%s] VerifyBytes: ok=%v err=%v", v.Name, isa, ok, err)
			}

			sum := sha256.Sum256(parSlab)
			gotSHA256 := hex.EncodeToString(sum[:])
			if gotSHA256 != v.ParitySHA256 {
				t.Fatalf("%s [%s] parity SHA-256 = %s, want %s", v.Name, isa, gotSHA256, v.ParitySHA256)
			}
			gotHead := hex.EncodeToString(par[0][:32])
			gotTail := hex.EncodeToString(par[v.R-1][v.ShardBytes-32:])
			if gotHead != v.ParityHead32Hex || gotTail != v.ParityTail32Hex {
				t.Fatalf("%s [%s] head/tail mismatch: head=%s (want %s), tail=%s (want %s)",
					v.Name, isa, gotHead, v.ParityHead32Hex, gotTail, v.ParityTail32Hex)
			}
			if v.ParityHex != "" && hex.EncodeToString(parSlab) != v.ParityHex {
				t.Fatalf("%s [%s] full parity_hex mismatch", v.Name, isa)
			}
		}
	}
}

func TestC8MaxUpdatesAndC5Precedence(t *testing.T) {
	p8, err := cheetah.NewPlan(8, 4, nil)
	if err != nil {
		t.Fatalf("NewPlan 8+4: %v", err)
	}
	defer p8.Close()

	// C-8 & P2 #18: UpdateWorkspaceBytes helper + opMask/maxUpdates checked BEFORE shardBytes!
	if _, err := p8.UpdateWorkspaceBytes(256, 4); err != nil {
		t.Fatalf("UpdateWorkspaceBytes(256, 4): %v", err)
	}
	if _, err := p8.UpdateWorkspaceBytes(0, 9); !errors.Is(err, cheetah.ErrInvalidArgument) {
		t.Fatalf("UpdateWorkspaceBytes(size=0, maxUpdates=9 > K=8) err = %v, want ErrInvalidArgument", err)
	}
	if _, err := p8.ScratchBytes(0, 0, 0); !errors.Is(err, cheetah.ErrInvalidArgument) {
		t.Fatalf("ScratchBytes(size=0, opMask=0) err = %v, want ErrInvalidArgument", err)
	}

	// C-5: R == 0 with missing > 0 -> ErrNeedMoreData; intact -> ErrUnsupported;
	// mismatched shard buffer on R == 0 -> ErrInvalidSize on BOTH Verify and VerifyBytes (P2 #18)!
	p0, err := cheetah.NewPlan(4, 0, nil)
	if err != nil {
		t.Fatalf("NewPlan 4+0: %v", err)
	}
	defer p0.Close()
	shards := [][]byte{make([]byte, 64), make([]byte, 64), make([]byte, 64), make([]byte, 64)}
	er1 := []bool{true, false, false, false}
	if err := p0.RecoverBytes(shards, er1, cheetah.RecoverDataOnly, nil); !errors.Is(err, cheetah.ErrNeedMoreData) {
		t.Fatalf("R=0 RecoverBytes(missing=1) = %v, want ErrNeedMoreData", err)
	}
	if _, err := p0.LocateBytes(shards, er1, nil); !errors.Is(err, cheetah.ErrNeedMoreData) {
		t.Fatalf("R=0 LocateBytes(missing=1) = %v, want ErrNeedMoreData", err)
	}
	if _, err := p0.CorrectBytes(shards, er1, cheetah.CorrectDataOnly, nil); !errors.Is(err, cheetah.ErrNeedMoreData) {
		t.Fatalf("R=0 CorrectBytes(missing=1) = %v, want ErrNeedMoreData", err)
	}
	if _, err := p0.VerifyBytes(shards, nil, nil); !errors.Is(err, cheetah.ErrUnsupported) {
		t.Fatalf("R=0 VerifyBytes(intact) = %v, want ErrUnsupported", err)
	}
	if _, err := p0.LocateBytes(shards, nil, nil); !errors.Is(err, cheetah.ErrUnsupported) {
		t.Fatalf("R=0 LocateBytes(intact) = %v, want ErrUnsupported", err)
	}

	badBytesR0 := [][]byte{make([]byte, 64), make([]byte, 32), make([]byte, 64), make([]byte, 64)}
	if _, err := p0.VerifyBytes(badBytesR0, nil, nil); !errors.Is(err, cheetah.ErrInvalidSize) {
		t.Fatalf("R=0 VerifyBytes(mismatched len) = %v, want ErrInvalidSize", err)
	}
	ab64, err := cheetah.NewAlignedBuf(64)
	if err != nil {
		t.Fatalf("NewAlignedBuf(64): %v", err)
	}
	defer ab64.Close()
	ab32, err := cheetah.NewAlignedBuf(32)
	if err != nil {
		t.Fatalf("NewAlignedBuf(32): %v", err)
	}
	defer ab32.Close()
	ab0, err := cheetah.NewAlignedBuf(0)
	if err != nil {
		t.Fatalf("NewAlignedBuf(0): %v", err)
	}
	defer ab0.Close()
	abClosed, err := cheetah.NewAlignedBuf(64)
	if err != nil {
		t.Fatalf("NewAlignedBuf(64 closed): %v", err)
	}
	abClosed.Close()
	closedSc := cheetah.NewEmptyScratch()
	closedSc.Close()

	validAB := []*cheetah.AlignedBuf{ab64, ab64, ab64, ab64}
	zeroLenAB := []*cheetah.AlignedBuf{ab64, ab0, ab64, ab64}
	zeroLenBytes := [][]byte{make([]byte, 64), {}, make([]byte, 64), make([]byte, 64)}
	closedShardAB := []*cheetah.AlignedBuf{ab64, abClosed, ab64, ab64}

	// Valid args on R=0 -> ErrUnsupported consistently across AlignedBuf and []byte APIs
	if _, err := p0.Verify(64, validAB, nil, nil); !errors.Is(err, cheetah.ErrUnsupported) {
		t.Fatalf("R=0 Verify(intact) = %v, want ErrUnsupported", err)
	}
	if _, err := p0.Locate(64, validAB, nil, nil); !errors.Is(err, cheetah.ErrUnsupported) {
		t.Fatalf("R=0 Locate(intact) = %v, want ErrUnsupported", err)
	}
	if _, err := p0.Correct(64, validAB, nil, cheetah.CorrectDataOnly, nil); !errors.Is(err, cheetah.ErrUnsupported) {
		t.Fatalf("R=0 Correct(intact) = %v, want ErrUnsupported", err)
	}
	if _, err := p0.CorrectBytes(shards, nil, cheetah.CorrectDataOnly, nil); !errors.Is(err, cheetah.ErrUnsupported) {
		t.Fatalf("R=0 CorrectBytes(intact) = %v, want ErrUnsupported", err)
	}

	// Open 0-length NewAlignedBuf(0) and 0-length []byte{} -> ErrInvalidSize consistently
	if _, err := p0.Verify(64, []*cheetah.AlignedBuf{ab64, ab32, ab64, ab64}, nil, nil); !errors.Is(err, cheetah.ErrInvalidSize) {
		t.Fatalf("R=0 Verify(mismatched len) = %v, want ErrInvalidSize", err)
	}
	if _, err := p0.Verify(64, zeroLenAB, nil, nil); !errors.Is(err, cheetah.ErrInvalidSize) {
		t.Fatalf("R=0 Verify(NewAlignedBuf(0)) = %v, want ErrInvalidSize", err)
	}
	if _, err := p0.VerifyBytes(zeroLenBytes, nil, nil); !errors.Is(err, cheetah.ErrInvalidSize) {
		t.Fatalf("R=0 VerifyBytes(0-len slice) = %v, want ErrInvalidSize", err)
	}
	if _, err := p0.Locate(64, zeroLenAB, nil, nil); !errors.Is(err, cheetah.ErrInvalidSize) {
		t.Fatalf("R=0 Locate(NewAlignedBuf(0)) = %v, want ErrInvalidSize", err)
	}
	if _, err := p0.LocateBytes(zeroLenBytes, nil, nil); !errors.Is(err, cheetah.ErrInvalidSize) {
		t.Fatalf("R=0 LocateBytes(0-len slice) = %v, want ErrInvalidSize", err)
	}
	if _, err := p0.Correct(64, zeroLenAB, nil, cheetah.CorrectDataOnly, nil); !errors.Is(err, cheetah.ErrInvalidSize) {
		t.Fatalf("R=0 Correct(NewAlignedBuf(0)) = %v, want ErrInvalidSize", err)
	}
	if _, err := p0.CorrectBytes(zeroLenBytes, nil, cheetah.CorrectDataOnly, nil); !errors.Is(err, cheetah.ErrInvalidSize) {
		t.Fatalf("R=0 CorrectBytes(0-len slice) = %v, want ErrInvalidSize", err)
	}

	// Closed AlignedBuf / closed Scratch on R=0 -> ErrInvalidArgument BEFORE ErrUnsupported!
	if _, err := p0.Verify(64, closedShardAB, nil, nil); !errors.Is(err, cheetah.ErrInvalidArgument) {
		t.Fatalf("R=0 Verify(closed AlignedBuf) = %v, want ErrInvalidArgument", err)
	}
	for name, gotErr := range map[string]error{
		"Verify":          func() error { _, e := p0.Verify(64, validAB, nil, closedSc); return e }(),
		"VerifyBytes":     func() error { _, e := p0.VerifyBytes(shards, nil, closedSc); return e }(),
		"Locate":          func() error { _, e := p0.Locate(64, validAB, nil, closedSc); return e }(),
		"LocateBytes":     func() error { _, e := p0.LocateBytes(shards, nil, closedSc); return e }(),
		"LocateInto":      func() error { _, e := p0.LocateInto(64, validAB, nil, nil, closedSc); return e }(),
		"LocateBytesInto": func() error { _, e := p0.LocateBytesInto(shards, nil, nil, closedSc); return e }(),
		"Correct":         func() error { _, e := p0.Correct(64, validAB, nil, cheetah.CorrectDataOnly, closedSc); return e }(),
		"CorrectBytes":    func() error { _, e := p0.CorrectBytes(shards, nil, cheetah.CorrectDataOnly, closedSc); return e }(),
	} {
		if !errors.Is(gotErr, cheetah.ErrInvalidArgument) {
			t.Fatalf("R=0 %s(closed Scratch) = %v, want ErrInvalidArgument", name, gotErr)
		}
	}

	// C-5: all-erased empty slices -> ErrNeedMoreData (not ErrInvalidSize)
	empty8 := make([][]byte, 12)
	allEr := make([]bool, 12)
	for i := range allEr {
		allEr[i] = true
	}
	if err := p8.RecoverBytes(empty8, allEr, cheetah.RecoverDataOnly, nil); !errors.Is(err, cheetah.ErrNeedMoreData) {
		t.Fatalf("all-erased RecoverBytes = %v, want ErrNeedMoreData", err)
	}
}

func TestIsaAndResultEnumParity(t *testing.T) {
	isaCases := []struct {
		isa  cheetah.CpuIsa
		raw  uint32
		name string
	}{
		{cheetah.CpuIsaAuto, 0, "AUTO"},
		{cheetah.CpuIsaScalar, 1, "SCALAR"},
		{cheetah.CpuIsaSSSE3, 2, "SSSE3"},
		{cheetah.CpuIsaAVX2, 3, "AVX2"},
		{cheetah.CpuIsaAVX2GFNI, 4, "AVX2_GFNI"},
		{cheetah.CpuIsaNEON, 5, "NEON"},
		{cheetah.CpuIsaAVX512GFNI, 6, "AVX512_GFNI"},
		{cheetah.CpuIsaAVX512, 7, "AVX512"},
		{cheetah.CpuIsaNEONSHA3, 8, "NEON_SHA3"},
		{cheetah.CpuIsaSVE2, 9, "SVE2"},
		{cheetah.CpuIsaWasmSIMD128, 10, "WASM_SIMD128"},
	}
	for _, tc := range isaCases {
		if uint32(tc.isa) != tc.raw {
			t.Fatalf("CpuIsa %s = %d, want %d", tc.name, tc.isa, tc.raw)
		}
		if got := cheetah.ISAName(tc.isa); got != tc.name {
			t.Fatalf("ISAName(%d) = %q, want %q", tc.raw, got, tc.name)
		}
	}
	for code := cheetah.Result(0); code >= cheetah.Result(-11); code-- {
		s := cheetah.ResultString(code)
		if s == "" || s == "CHEETAH_UNKNOWN_RESULT" {
			t.Fatalf("ResultString(%d) = %q", code, s)
		}
	}
	opts := cheetah.DefaultOptions()
	opts.CpuIsa = cheetah.CpuIsaWasmSIMD128
	if p, err := cheetah.NewPlan(4, 2, &opts); err == nil {
		p.Close()
		t.Fatalf("NewPlan(CpuIsaWasmSIMD128) unexpectedly succeeded on native host")
	} else if !errors.Is(err, cheetah.ErrPlatformUnsupported) {
		t.Fatalf("NewPlan(CpuIsaWasmSIMD128) = %v, want ErrPlatformUnsupported", err)
	}
}


func TestVersionParityAndSubBlockScrub(t *testing.T) {
	if cheetah.VersionMajor != 3 || cheetah.VersionMinor < 1 {
		t.Fatalf("unexpected Go VersionMajor.VersionMinor = %d.%d (expected 3.1+ matching cheetah.h)",
			cheetah.VersionMajor, cheetah.VersionMinor)
	}
	p, err := cheetah.NewPlan(6, 3, nil)
	if err != nil {
		t.Fatalf("NewPlan: %v", err)
	}
	defer p.Close()

	const s = 512
	const blk = 128
	const numBlocks = s / blk
	sc := cheetah.NewEmptyScratch()
	defer sc.Close()

	shards := make([][]byte, 9)
	orig := make([][]byte, 9)
	for i := range shards {
		shards[i] = make([]byte, s)
		if i < 6 {
			for b := 0; b < s; b++ {
				shards[i][b] = byte((i*43 + b*19 + 11) & 0xFF)
			}
		}
	}
	if err := p.EncodeBytes(shards[:6], shards[6:], sc); err != nil {
		t.Fatalf("EncodeBytes: %v", err)
	}
	for i := range shards {
		orig[i] = append([]byte(nil), shards[i]...)
	}
	tags := make([]cheetah.Witness128, 9*numBlocks)
	if err := p.WitnessGenerateBytes(0xABCDEF0123456789, blk, shards, tags, sc); err != nil {
		t.Fatalf("WitnessGenerateBytes: %v", err)
	}
	origTags := append([]cheetah.Witness128(nil), tags...)

	// Corrupt 2 data shards + 1 tag on block 3 (3 == R culprits > floor(R/2) = 1)
	shards[1][3*blk+15] ^= 0xCC
	shards[5][3*blk+93] ^= 0x33
	tags[6*numBlocks+3][0] ^= 0x01

	rep, err := p.ScrubExtentsBytes(0xABCDEF0123456789, blk, shards, tags, cheetah.ScrubNone, sc)
	if err != nil {
		t.Fatalf("ScrubExtentsBytes: %v", err)
	}
	if rep.BlocksTotal != numBlocks || rep.BlocksHealed != 1 || rep.UncorrectableBlocks != 0 || rep.TagsRegenerated != 1 || rep.WitnessMode != 1 {
		t.Fatalf("unexpected ScrubReport: %+v", rep)
	}
	for i := range shards {
		if !bytes.Equal(shards[i], orig[i]) {
			t.Fatalf("shard %d mismatch after scrub", i)
		}
	}
	for i := range tags {
		if tags[i] != origTags[i] {
			t.Fatalf("tag %d mismatch after scrub", i)
		}
	}
}


func TestOptionsDefaultSingleThreadedVsAutoThreads(t *testing.T) {
	// 1. nil Options -> 1T default
	pNil, err := cheetah.NewPlan(10, 6, nil)
	if err != nil {
		t.Fatalf("NewPlan(nil): %v", err)
	}
	defer pNil.Close()
	if got := pNil.NumThreads(); got != 1 {
		t.Fatalf("NewPlan(nil).NumThreads() = %d, want 1", got)
	}

	// 2. Zero-initialized &Options{Engine: ..., HintShardBytes: 1<<20} with omitted NumThreads: 0
	//    MUST preserve single-threaded default (1) and never clobber cOpts.num_threads to 0!
	pZero, err := cheetah.NewPlan(10, 6, &cheetah.Options{
		Engine:         cheetah.EngineAuto,
		HintShardBytes: 1 << 20,
	})
	if err != nil {
		t.Fatalf("NewPlan(&Options{}): %v", err)
	}
	defer pZero.Close()
	if got := pZero.NumThreads(); got != 1 {
		t.Fatalf("NewPlan(&Options{HintShardBytes: 1MiB}).NumThreads() = %d, want 1 (zero-init clobber!)", got)
	}

	// 3. DefaultOptions() -> 1T
	defOpts := cheetah.DefaultOptions()
	if defOpts.NumThreads != 1 || defOpts.AutoThreads {
		t.Fatalf("DefaultOptions() = %+v, want NumThreads=1 AutoThreads=false", defOpts)
	}
	pDef, err := cheetah.NewPlan(10, 6, &defOpts)
	if err != nil {
		t.Fatalf("NewPlan(&defOpts): %v", err)
	}
	defer pDef.Close()
	if got := pDef.NumThreads(); got != 1 {
		t.Fatalf("NewPlan(&defOpts).NumThreads() = %d, want 1", got)
	}

	// 4. Explicit AutoThreads: true -> opts into C num_threads = 0 auto-pool
	pAuto, err := cheetah.NewPlan(10, 6, &cheetah.Options{
		AutoThreads:    true,
		HintShardBytes: 1 << 20,
	})
	if err != nil {
		t.Fatalf("NewPlan(AutoThreads: true): %v", err)
	}
	defer pAuto.Close()
	if pAuto.NumThreads() == 0 {
		t.Fatal("automatic plan returned zero threads")
	}
	if runtime.NumCPU() > 1 && pAuto.NumThreads() == 1 {
		// NumCPU counts SMT siblings. Check the native physical-core policy.
		pool, err := cheetah.NewThreadPool(0, 0)
		if err != nil {
			t.Fatal(err)
		}
		defer pool.Close()
		if pool.NumThreads() > 1 {
			t.Fatalf("automatic plan used one thread with a %d-thread automatic pool", pool.NumThreads())
		}
	}

	// 5. Starting from DefaultOptions() and setting AutoThreads = true must also enable auto-pool
	defAuto := cheetah.DefaultOptions()
	defAuto.AutoThreads = true
	defAuto.HintShardBytes = 1 << 20
	pDefAuto, err := cheetah.NewPlan(10, 6, &defAuto)
	if err != nil {
		t.Fatalf("NewPlan(defAuto): %v", err)
	}
	defer pDefAuto.Close()
	if pDefAuto.NumThreads() != pAuto.NumThreads() {
		t.Fatalf("defAuto.NumThreads() = %d != %d", pDefAuto.NumThreads(), pAuto.NumThreads())
	}

	// 6. Conflicting AutoThreads: true + NumThreads > 1 must fail closed with ErrInvalidArgument
	if pBad, err := cheetah.NewPlan(10, 6, &cheetah.Options{
		AutoThreads: true,
		NumThreads:  4,
	}); err == nil {
		pBad.Close()
		t.Fatalf("expected ErrInvalidArgument for AutoThreads=true + NumThreads=4")
	} else if !errors.Is(err, cheetah.ErrInvalidArgument) {
		t.Fatalf("got err = %v, want ErrInvalidArgument", err)
	}
}

func TestScrubTaglessAutoHealAndPrevalidated(t *testing.T) {
	p, err := cheetah.NewPlan(6, 3, nil)
	if err != nil {
		t.Fatalf("NewPlan: %v", err)
	}
	defer p.Close()

	const s = 512
	const blk = 128
	const numBlocks = s / blk
	sc := cheetah.NewEmptyScratch()
	defer sc.Close()

	orig := make([][]byte, 9)
	for i := range orig {
		orig[i] = make([]byte, s)
		if i < 6 {
			fillBuf(orig[i], i, 29)
		}
	}
	if err := p.EncodeBytes(orig[:6], orig[6:], sc); err != nil {
		t.Fatalf("EncodeBytes: %v", err)
	}
	cloneShards := func() [][]byte {
		cp := make([][]byte, len(orig))
		for i := range orig {
			cp[i] = append([]byte(nil), orig[i]...)
		}
		return cp
	}

	// 1. Tagless Mode B (tagsInOut == nil): |S| = 2 <= R - 1 = 2 parity-verified promotion
	shardsB := cloneShards()
	shardsB[0][0*blk+7] ^= 0x11   // block 0: 1 error -> locates suspect 0
	shardsB[2][1*blk+19] ^= 0x22  // block 1: 1 error -> locates suspect 2
	shardsB[0][2*blk+31] ^= 0x44  // block 2: 2 errors in S={0,2} (> floor(R/2)=1) -> Pass 2 heals!
	shardsB[2][2*blk+63] ^= 0x88

	repVerifyB, err := p.ScrubExtentsBytes(0x1111, blk, shardsB, nil, cheetah.ScrubVerifyOnly, sc)
	if err != nil {
		t.Fatalf("ScrubExtentsBytes(Mode B VerifyOnly): %v", err)
	}
	if repVerifyB.WitnessMode != 0 || repVerifyB.BlocksHealed != 3 || repVerifyB.BytesRewritten != 0 {
		t.Fatalf("unexpected Mode B VerifyOnly report: %+v", repVerifyB)
	}
	if shardsB[0][2*blk+31] == orig[0][2*blk+31] {
		t.Fatalf("VerifyOnly unexpectedly mutated shardsB")
	}

	repHealB, err := p.ScrubExtentsBytes(0x1111, blk, shardsB, nil, cheetah.ScrubNone, sc)
	if err != nil {
		t.Fatalf("ScrubExtentsBytes(Mode B AutoHeal): %v", err)
	}
	if repHealB.WitnessMode != 0 || repHealB.BlocksHealed != 3 || repHealB.UncorrectableBlocks != 0 || repHealB.BytesRewritten == 0 {
		t.Fatalf("unexpected Mode B AutoHeal report: %+v", repHealB)
	}
	for i := range shardsB {
		if !bytes.Equal(shardsB[i], orig[i]) {
			t.Fatalf("Mode B shard %d mismatch after heal", i)
		}
	}

	// 2. Tagless Mode B boundary |S| == R = 3: fails closed by default, heals with ScrubAllowUnverifiedRPromotion
	shardsB3 := cloneShards()
	shardsB3[0][0*blk+3] ^= 0xA1  // block 0 -> suspect 0
	shardsB3[2][1*blk+5] ^= 0xA2  // block 1 -> suspect 2
	shardsB3[4][2*blk+9] ^= 0xA3  // block 2 -> suspect 4
	shardsB3[0][3*blk+1] ^= 0xB1  // block 3 -> all 3 suspects {0,2,4} corrupted
	shardsB3[2][3*blk+2] ^= 0xB2
	shardsB3[4][3*blk+3] ^= 0xB3

	repRefused, err := p.ScrubExtentsBytes(0x2222, blk, shardsB3, nil, cheetah.ScrubNone, sc)
	if !errors.Is(err, cheetah.ErrUncorrectable) || repRefused.BlocksHealed != 3 || repRefused.UncorrectableBlocks != 1 {
		t.Fatalf("Mode B |S|==R without opt-in: err=%v rep=%+v, want ErrUncorrectable, BlocksHealed=3 & UncorrectableBlocks=1", err, repRefused)
	}
	// Re-create freshstripe with the same |S| == R = 3 Cross-LBA pattern for opt-in promotion
	shardsB3 = cloneShards()
	shardsB3[0][0*blk+3] ^= 0xA1
	shardsB3[2][1*blk+5] ^= 0xA2
	shardsB3[4][2*blk+9] ^= 0xA3
	shardsB3[0][3*blk+1] ^= 0xB1
	shardsB3[2][3*blk+2] ^= 0xB2
	shardsB3[4][3*blk+3] ^= 0xB3
	repPromoted, err := p.ScrubExtentsBytes(0x2222, blk, shardsB3, nil, cheetah.ScrubAllowUnverifiedRPromotion, sc)
	if err != nil || repPromoted.UncorrectableBlocks != 0 {
		t.Fatalf("Mode B |S|==R with ScrubAllowUnverifiedRPromotion: err=%v rep=%+v", err, repPromoted)
	}
	for i := range shardsB3 {
		if !bytes.Equal(shardsB3[i], orig[i]) {
			t.Fatalf("Mode B |S|==R shard %d mismatch after opt-in promotion", i)
		}
	}

	// 3. Mode A witness SCRUB_AUTO_HEAL + ScrubDataOnly + ScrubVerifyOnly
	tags := make([]cheetah.Witness128, 9*numBlocks)
	if err := p.WitnessGenerateBytes(0x3333, blk, orig, tags, sc); err != nil {
		t.Fatalf("WitnessGenerateBytes: %v", err)
	}
	origTags := append([]cheetah.Witness128(nil), tags...)
	shardsA := cloneShards()
	shardsA[1][1*blk+10] ^= 0x55
	shardsA[4][1*blk+20] ^= 0xAA
	shardsA[7][1*blk+30] ^= 0xFF // parity shard 7 also corrupted (3 == R total!)

	repDataOnly, err := p.ScrubExtentsBytes(0x3333, blk, shardsA, tags, cheetah.ScrubDataOnly, sc)
	if err != nil || repDataOnly.BlocksHealed != 1 || !bytes.Equal(shardsA[1], orig[1]) || !bytes.Equal(shardsA[4], orig[4]) {
		t.Fatalf("Mode A ScrubDataOnly failed: err=%v rep=%+v", err, repDataOnly)
	}
	if bytes.Equal(shardsA[7], orig[7]) {
		t.Fatalf("Mode A ScrubDataOnly unexpectedly rewrote parity shard 7")
	}
	repFullA, err := p.ScrubExtentsBytes(0x3333, blk, shardsA, tags, cheetah.ScrubNone, sc)
	if err != nil || repFullA.UncorrectableBlocks != 0 {
		t.Fatalf("Mode A full heal after DataOnly failed: err=%v rep=%+v", err, repFullA)
	}
	for i := range shardsA {
		if !bytes.Equal(shardsA[i], orig[i]) {
			t.Fatalf("Mode A shard %d mismatch", i)
		}
	}
	for i := range tags {
		if tags[i] != origTags[i] {
			t.Fatalf("Mode A tag %d mismatch", i)
		}
	}

	// 4. PREVALIDATED on RecoverBytes & CorrectBytes
	shardsRec := cloneShards()
	erased := make([]bool, 9)
	for _, idx := range []int{0, 3, 7} {
		erased[idx] = true
		clear(shardsRec[idx])
	}
	if err := p.RecoverBytes(shardsRec, erased, cheetah.RecoverAll|cheetah.RecoverFlagPrevalidated, sc); err != nil {
		t.Fatalf("RecoverBytes(PREVALIDATED): %v", err)
	}
	for i := range shardsRec {
		if !bytes.Equal(shardsRec[i], orig[i]) {
			t.Fatalf("RecoverBytes(PREVALIDATED) shard %d mismatch", i)
		}
	}

	shardsCor := cloneShards()
	erasedCor := make([]bool, 9)
	erasedCor[5] = true
	clear(shardsCor[5])
	shardsCor[2][77] ^= 0xEE // 2*1 + 1 == 3 <= R
	locRep, err := p.CorrectBytes(shardsCor, erasedCor, cheetah.CorrectAll|cheetah.CorrectFlagPrevalidated, sc)
	if err != nil {
		t.Fatalf("CorrectBytes(PREVALIDATED): %v", err)
	}
	if locRep.NumErrors != 1 || locRep.NumErasures != 1 || len(locRep.ErrorIndices) != 1 || locRep.ErrorIndices[0] != 2 {
		t.Fatalf("CorrectBytes(PREVALIDATED) report = %+v", locRep)
	}
	for i := range shardsCor {
		if !bytes.Equal(shardsCor[i], orig[i]) {
			t.Fatalf("CorrectBytes(PREVALIDATED) shard %d mismatch", i)
		}
	}

	// 5. R6 regressions: PREVALIDATED slice-overlap rejection, non-pow2 blockBytes=192, R==0/flags precedence,
	//    and WitnessGenerateBytes/ScrubExtentsBytes Pinner C-slab cleanup across GC + Scratch reuse!
	sharedSlab := make([]byte, s*2)
	ovShards := cloneShards()
	ovShards[0] = sharedSlab[0:s]
	ovShards[1] = sharedSlab[s/2 : s/2+s]
	ovErased := make([]bool, 9)
	ovErased[0] = true
	ovErased[1] = true
	if err := p.RecoverBytes(ovShards, ovErased, cheetah.RecoverAll|cheetah.RecoverFlagPrevalidated, sc); !errors.Is(err, cheetah.ErrInvalidArgument) {
		t.Fatalf("RecoverBytes(PREVALIDATED) overlapping slices err = %v, want ErrInvalidArgument", err)
	}
	ovErased[1] = false
	if _, err := p.CorrectBytes(ovShards, ovErased, cheetah.CorrectAll|cheetah.CorrectFlagPrevalidated, sc); !errors.Is(err, cheetah.ErrInvalidArgument) {
		t.Fatalf("CorrectBytes(PREVALIDATED) overlapping slices err = %v, want ErrInvalidArgument", err)
	}

	s384 := make([][]byte, 9)
	for i := range s384 {
		s384[i] = make([]byte, 384)
	}
	tags18 := make([]cheetah.Witness128, 18)
	if err := p.WitnessGenerateBytes(1, 192, s384, tags18, sc); !errors.Is(err, cheetah.ErrInvalidSize) {
		t.Fatalf("WitnessGenerateBytes(blockBytes=192) err = %v, want ErrInvalidSize", err)
	}
	if _, err := p.ScrubExtentsBytes(1, 192, s384, nil, cheetah.ScrubFlags(0x80), sc); !errors.Is(err, cheetah.ErrInvalidArgument) {
		t.Fatalf("ScrubExtentsBytes(flags=0x80) err = %v, want ErrInvalidArgument", err)
	}

	pR0, err := cheetah.NewPlan(4, 0, nil)
	if err != nil {
		t.Fatalf("NewPlan(4,0): %v", err)
	}
	defer pR0.Close()
	if _, err := pR0.ScrubScratchBytes(384, 192, 0); !errors.Is(err, cheetah.ErrUnsupported) {
		t.Fatalf("R==0 ScrubScratchBytes err = %v, want ErrUnsupported", err)
	}
	if err := pR0.WitnessGenerateBytes(1, 192, s384[:4], nil, sc); !errors.Is(err, cheetah.ErrUnsupported) {
		t.Fatalf("R==0 WitnessGenerateBytes err = %v, want ErrUnsupported", err)
	}

	// Exercise WitnessGenerateBytes + ScrubExtentsBytes -> runtime.GC() -> smaller-K EncodeBytes reusing sc!
	tagsGo := make([]cheetah.Witness128, 9*(s/blk))
	shClean := cloneShards()
	if err := p.WitnessGenerateBytes(0x777, blk, shClean, tagsGo, sc); err != nil {
		t.Fatalf("WitnessGenerateBytes: %v", err)
	}
	shClean[0][0] ^= 0x55
	if _, err := p.ScrubExtentsBytes(0x777, blk, shClean, tagsGo, 0, sc); err != nil {
		t.Fatalf("ScrubExtentsBytes: %v", err)
	}
	runtime.GC()
	if err := pR0.EncodeBytes(s384[:4], nil, sc); err != nil {
		t.Fatalf("pR0.EncodeBytes reusing sc after ScrubExtentsBytes + GC: %v", err)
	}
}
