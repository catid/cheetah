package cheetah_test

import (
	"bytes"
	"encoding/hex"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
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

func TestZeroAllocsAlignedBufAndScratch(t *testing.T) {
	const k, r, s = 10, 4, 1408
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
	erased := make([]bool, k+r)
	erased[1] = true

	// Warm once, then assert 0 Go heap allocations per run on AlignedBuf + Scratch!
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
}

func TestFrozenWireVectorsGo(t *testing.T) {
	p := filepath.Join("..", "..", "..", "tests", "wire_vectors.json")
	raw, err := os.ReadFile(p)
	if err != nil {
		t.Fatalf("ReadFile(%s): %v", p, err)
	}
	var doc struct {
		Vectors []struct {
			Name            string `json:"name"`
			Engine          string `json:"engine"`
			K               uint32 `json:"k"`
			R               uint32 `json:"r"`
			ShardBytes      int    `json:"shard_bytes"`
			Seed            int    `json:"seed"`
			ParityHead32Hex string `json:"parity_head32_hex"`
			ParityTail32Hex string `json:"parity_tail32_hex"`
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
		opts := cheetah.DefaultOptions()
		opts.Engine = eng
		opts.HintShardBytes = uint32(v.ShardBytes)
		plan, err := cheetah.NewPlan(v.K, v.R, &opts)
		if err != nil {
			t.Fatalf("%s NewPlan: %v", v.Name, err)
		}
		data := make([][]byte, v.K)
		slab := make([]byte, int(v.K+v.R)*v.ShardBytes)
		for i := 0; i < int(v.K); i++ {
			sl := slab[i*v.ShardBytes : (i+1)*v.ShardBytes]
			fillBuf(sl, i, v.Seed)
			data[i] = sl
		}
		par := make([][]byte, v.R)
		for r := 0; r < int(v.R); r++ {
			par[r] = slab[(int(v.K)+r)*v.ShardBytes : (int(v.K)+r+1)*v.ShardBytes]
		}
		sc, err := cheetah.NewScratch(plan, v.ShardBytes)
		if err != nil {
			plan.Close()
			t.Fatalf("%s NewScratch: %v", v.Name, err)
		}
		if err := plan.EncodeBytes(data, par, sc); err != nil {
			sc.Close()
			plan.Close()
			t.Fatalf("%s EncodeBytes: %v", v.Name, err)
		}
		gotHead := hex.EncodeToString(par[0][:32])
		gotTail := hex.EncodeToString(par[v.R-1][v.ShardBytes-32:])
		sc.Close()
		plan.Close()
		if gotHead != v.ParityHead32Hex || gotTail != v.ParityTail32Hex {
			t.Fatalf("%s wire mismatch: head=%s (want %s), tail=%s (want %s)",
				v.Name, gotHead, v.ParityHead32Hex, gotTail, v.ParityTail32Hex)
		}
	}
}

func TestC8MaxUpdatesAndC5Precedence(t *testing.T) {
	p8, err := cheetah.NewPlan(8, 4, nil)
	if err != nil {
		t.Fatalf("NewPlan 8+4: %v", err)
	}
	defer p8.Close()

	// C-8: maxUpdates > K must return ErrInvalidArgument!
	if _, err := p8.ScratchBytes(256, cheetah.OpUpdate, 9); !errors.Is(err, cheetah.ErrInvalidArgument) {
		t.Fatalf("ScratchBytes(maxUpdates=9 > K=8) err = %v, want ErrInvalidArgument", err)
	}

	// C-5: R == 0 with missing > 0 -> ErrNeedMoreData; intact -> ErrUnsupported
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
