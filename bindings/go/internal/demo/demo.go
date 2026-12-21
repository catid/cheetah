package demo

import (
	"bytes"
	"fmt"
	"unsafe"

	"github.com/catid/cheetah/bindings/go/cheetah"
)

func fillPattern(buf []byte, shardIdx, salt int) {
	for j := range buf {
		buf[j] = byte(((shardIdx * 37) ^ (j*13 + salt)) & 0xFF)
	}
}

func makeUnalignedShards(count, shardBytes, offset, dataCount, salt int) ([][]byte, []*cheetah.AlignedBuf, error) {
	slabs := make([]*cheetah.AlignedBuf, count)
	shards := make([][]byte, count)
	for i := 0; i < count; i++ {
		b, err := cheetah.NewAlignedBuf(offset + shardBytes + 8)
		if err != nil {
			for j := 0; j < i; j++ {
				slabs[j].Close()
			}
			return nil, nil, err
		}
		slabs[i] = b
		sl := b.Slice()[offset : offset+shardBytes]
		if i < dataCount {
			fillPattern(sl, i, salt)
		}
		shards[i] = sl
	}
	return shards, slabs, nil
}

func closeSlabs(slabs []*cheetah.AlignedBuf) {
	for _, b := range slabs {
		b.Close()
	}
}

func stage1SolanaAgave() error {
	const k, r = 32, 32
	plan, err := cheetah.NewPlan(k, r, nil)
	if err != nil {
		return err
	}
	defer plan.Close()
	if plan.Granularity() != 1 {
		return fmt.Errorf("32+32 granularity = %d, want 1", plan.Granularity())
	}

	scratch, err := cheetah.NewScratch(plan, 1228)
	if err != nil {
		return err
	}
	defer scratch.Close()

	cases := [][2]int{{923, 1}, {987, 3}, {1228, 7}}
	for _, tc := range cases {
		s, offset := tc[0], tc[1]
		shards, slabs, err := makeUnalignedShards(k+r, s, offset, k, s)
		if err != nil {
			return err
		}
		if uintptr(unsafe.Pointer(unsafe.SliceData(shards[0])))%64 != uintptr(offset) {
			closeSlabs(slabs)
			return fmt.Errorf("unexpected alignment for offset %d", offset)
		}

		if err := plan.EncodeBytes(shards[:k], shards[k:], scratch); err != nil {
			closeSlabs(slabs)
			return err
		}
		ok, err := plan.VerifyBytes(shards[:k], shards[k:], scratch)
		if err != nil || !ok {
			closeSlabs(slabs)
			return fmt.Errorf("VerifyBytes failed: ok=%v err=%v", ok, err)
		}

		golden := make([][]byte, k+r)
		for i := range shards {
			golden[i] = append([]byte(nil), shards[i]...)
		}

		erased := make([]bool, k+r)
		for i := 0; i < 16; i++ {
			erased[i*2] = true
			clear(shards[i*2])
			erased[k+i*2+1] = true
			clear(shards[k+i*2+1])
		}
		if err := plan.RecoverBytes(shards, erased, cheetah.RecoverAll, scratch); err != nil {
			closeSlabs(slabs)
			return err
		}
		for i := 0; i < k+r; i++ {
			if !bytes.Equal(shards[i], golden[i]) {
				closeSlabs(slabs)
				return fmt.Errorf("stage1 S=%d shard %d mismatch", s, i)
			}
		}
		closeSlabs(slabs)
	}
	return nil
}

func stage2ShardECAndUpdates() error {
	const k, r, s = 16, 6, 987
	plan, err := cheetah.NewPlan(k, r, nil)
	if err != nil {
		return err
	}
	defer plan.Close()

	scratch, err := cheetah.NewScratch(plan, s)
	if err != nil {
		return err
	}
	defer scratch.Close()

	shards, slabs, err := makeUnalignedShards(k+r, s, 5, k, 200)
	if err != nil {
		return err
	}
	defer closeSlabs(slabs)

	if err := plan.EncodeBytes(shards[:k], shards[k:], scratch); err != nil {
		return err
	}

	old9 := append([]byte(nil), shards[9]...)
	new9 := make([]byte, s)
	fillPattern(new9, 9, 1200)
	copy(shards[9], new9)

	dlt2 := make([]byte, s)
	fillPattern(dlt2, 2, 1300)
	for b := 0; b < s; b++ {
		shards[2][b] ^= dlt2[b]
	}

	updates := []cheetah.ParityUpdate{
		cheetah.ReplaceUpdate(9, old9, new9),
		cheetah.DeltaUpdate(2, dlt2),
	}
	if err := plan.UpdateParityBytes(updates, shards[k:], scratch); err != nil {
		return err
	}
	ok, err := plan.VerifyBytes(shards[:k], shards[k:], scratch)
	if err != nil || !ok {
		return fmt.Errorf("verify after UpdateParityBytes failed: ok=%v err=%v", ok, err)
	}

	golden := make([][]byte, k+r)
	for i := range shards {
		golden[i] = append([]byte(nil), shards[i]...)
	}

	shards[3][42] ^= 0xFF
	shards[k+4][s-1] ^= 0xA5
	ok, err = plan.VerifyBytes(shards[:k], shards[k:], scratch)
	if err != nil || ok {
		return fmt.Errorf("corrupted VerifyBytes expected ok=false, got ok=%v err=%v", ok, err)
	}

	loc, err := plan.LocateBytes(shards, nil, scratch)
	if err != nil {
		return err
	}
	if loc.NumErrors != 2 || len(loc.ErrorIndices) != 2 || loc.ErrorIndices[0] != 3 || loc.ErrorIndices[1] != uint32(k+4) {
		return fmt.Errorf("unexpected LocateBytes report: %+v", loc)
	}

	cor, err := plan.CorrectBytes(shards, nil, cheetah.CorrectAll, scratch)
	if err != nil {
		return err
	}
	if cor.NumErrors != 2 {
		return fmt.Errorf("unexpected CorrectBytes report: %+v", cor)
	}
	for i := 0; i < k+r; i++ {
		if !bytes.Equal(shards[i], golden[i]) {
			return fmt.Errorf("shard %d mismatch after CorrectBytes", i)
		}
	}
	return nil
}

func stage3PhiLCH16AndPhiLCH32() error {
	// PhiLCH16 (300+20, S=1026 B)
	{
		const k, r, s = 300, 20, 1026
		plan, err := cheetah.NewPlan(k, r, nil)
		if err != nil {
			return err
		}
		defer plan.Close()
		if plan.Engine() != cheetah.EnginePhiLCH16 || plan.Granularity() != 2 {
			return fmt.Errorf("expected PHILCH16 g=2, got %s g=%d", plan.Engine(), plan.Granularity())
		}
		scratch, err := cheetah.NewScratch(plan, s)
		if err != nil {
			return err
		}
		defer scratch.Close()

		shards := make([][]byte, k+r)
		for i := range shards {
			shards[i] = make([]byte, s)
			if i < k {
				fillPattern(shards[i], i, 600)
			}
		}
		if err := plan.EncodeBytes(shards[:k], shards[k:], scratch); err != nil {
			return err
		}
		golden := make([][]byte, k+r)
		for i := range shards {
			golden[i] = append([]byte(nil), shards[i]...)
		}
		erased := make([]bool, k+r)
		for t := 0; t < 10; t++ {
			idx := t * 29
			erased[idx] = true
			clear(shards[idx])
		}
		if err := plan.RecoverBytes(shards, erased, cheetah.RecoverDataOnly, scratch); err != nil {
			return err
		}
		for i := 0; i < k; i++ {
			if !bytes.Equal(shards[i], golden[i]) {
				return fmt.Errorf("PhiLCH16 shard %d mismatch", i)
			}
		}
	}
	return nil
}

func Run() error {
	fmt.Printf("Cheetah-RS Go v3.0.0 (CHEETAH_2.0) demo (detected ISA: %s)\n", cheetah.DetectedISA())
	if err := stage1SolanaAgave(); err != nil {
		return err
	}
	fmt.Println("[PASS] Stage 1: Solana Agave 32+32 S={923,987,1228} B unaligned encode/verify/recover")
	if err := stage2ShardECAndUpdates(); err != nil {
		return err
	}
	fmt.Println("[PASS] Stage 2: Storage 16+6 S=987 B update_parity + Shard-EC locate/correct")
	if err := stage3PhiLCH16AndPhiLCH32(); err != nil {
		return err
	}
	fmt.Println("[PASS] Stage 3: PhiLCH16 300+20 S=1026 B encode/recover")
	return nil
}
