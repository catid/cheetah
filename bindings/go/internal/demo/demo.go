package demo

import (
	"bytes"
	"errors"
	"fmt"
	"strings"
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
	plan, err := cheetah.NewPlan(k, r, 1228, nil)
	if err != nil {
		return err
	}
	defer plan.Close()
	if plan.Granularity() != 1 {
		return fmt.Errorf("32+32 granularity = %d, want 1", plan.Granularity())
	}

	cases := [][2]int{{923, 1}, {987, 3}, {1228, 7}}
	for _, tc := range cases {
		s, offset := tc[0], tc[1]
		wsNeed, err := plan.WorkspaceBytes(s)
		if err != nil {
			return err
		}
		vws, err := plan.VerifyWorkspaceBytes(s)
		if err != nil {
			return err
		}
		ws, err := cheetah.NewAlignedBuf(max(wsNeed, vws))
		if err != nil {
			return err
		}

		shards, slabs, err := makeUnalignedShards(k+r, s, offset, k, s)
		if err != nil {
			ws.Close()
			return err
		}
		if uintptr(unsafe.Pointer(unsafe.SliceData(shards[0])))%64 != uintptr(offset) {
			closeSlabs(slabs)
			ws.Close()
			return fmt.Errorf("unexpected alignment for offset %d", offset)
		}

		data := shards[:k]
		parity := shards[k:]
		if err := plan.EncodeBytes(data, parity, ws); err != nil {
			closeSlabs(slabs)
			ws.Close()
			return err
		}
		if err := plan.VerifyBytes(data, parity, ws); err != nil {
			closeSlabs(slabs)
			ws.Close()
			return err
		}

		golden := make([][]byte, k+r)
		for i := range shards {
			golden[i] = append([]byte(nil), shards[i]...)
		}

		// Erase 32 mixed shreds (16 data + 16 parity) and recover.
		erasures := make([]bool, k+r)
		out := make([][]byte, k+r)
		for i := 0; i < 16; i++ {
			erasures[i*2] = true
			out[i*2] = make([]byte, s)
			erasures[k+i*2+1] = true
			out[k+i*2+1] = make([]byte, s)
		}
		if err := plan.DecodeBytes(data, erasures, parity, out, ws); err != nil {
			closeSlabs(slabs)
			ws.Close()
			return err
		}
		for i := 0; i < k+r; i++ {
			if erasures[i] && !bytes.Equal(out[i], golden[i]) {
				closeSlabs(slabs)
				ws.Close()
				return fmt.Errorf("stage1 S=%d shard %d mismatch", s, i)
			}
		}
		closeSlabs(slabs)
		ws.Close()
	}
	fmt.Println("[PASS] Stage 1: Solana Agave 32+32 unaligned S in {923, 987, 1228} B encode/verify/decode")
	return nil
}

func stage2SingleUpdateParity() error {
	const k, r, s = 32, 32, 1228
	plan, err := cheetah.NewPlan(k, r, s, nil)
	if err != nil {
		return err
	}
	defer plan.Close()

	updWs, err := plan.UpdateWorkspaceBytes(s, 1)
	if err != nil || updWs != 0 {
		return fmt.Errorf("32+32 U=1 UpdateWorkspaceBytes = (%d, %v), want (0, nil)", updWs, err)
	}
	encWsNeed, err := plan.WorkspaceBytes(s)
	if err != nil {
		return err
	}
	ws, err := cheetah.NewAlignedBuf(encWsNeed)
	if err != nil {
		return err
	}
	defer ws.Close()

	data := make([][]byte, k)
	for i := 0; i < k; i++ {
		data[i] = make([]byte, s)
		fillPattern(data[i], i, 200)
	}
	parity := make([][]byte, r)
	fresh := make([][]byte, r)
	for j := 0; j < r; j++ {
		parity[j] = make([]byte, s)
		fresh[j] = make([]byte, s)
	}
	if err := plan.EncodeBytes(data, parity, ws); err != nil {
		return err
	}

	// Single replace on shred 7 (zero workspace!).
	old7 := append([]byte(nil), data[7]...)
	new7 := make([]byte, s)
	fillPattern(new7, 7, 999)
	if err := plan.UpdateParityBytes(7, old7, new7, parity, nil); err != nil {
		return err
	}
	data[7] = new7
	if err := plan.EncodeBytes(data, fresh, ws); err != nil {
		return err
	}
	for j := 0; j < r; j++ {
		if !bytes.Equal(parity[j], fresh[j]) {
			return fmt.Errorf("stage2 replace parity[%d] mismatch", j)
		}
	}

	// Single precomputed delta on shred 7 (zero workspace!).
	delta7 := make([]byte, s)
	fillPattern(delta7, 77, 333)
	if err := plan.UpdateParityDeltaBytes(7, delta7, parity, nil); err != nil {
		return err
	}
	for b := range data[7] {
		data[7][b] ^= delta7[b]
	}
	if err := plan.EncodeBytes(data, fresh, ws); err != nil {
		return err
	}
	for j := 0; j < r; j++ {
		if !bytes.Equal(parity[j], fresh[j]) {
			return fmt.Errorf("stage2 delta parity[%d] mismatch", j)
		}
	}
	fmt.Println("[PASS] Stage 2: Single-shard UpdateParityBytes & UpdateParityDeltaBytes on 32+32 S=1228 B")
	return nil
}

func stage3BatchUpdateParity() error {
	const k, r, s = 32, 32, 1228
	plan, err := cheetah.NewPlan(k, r, s, nil)
	if err != nil {
		return err
	}
	defer plan.Close()

	updWs, err := plan.UpdateWorkspaceBytes(s, 4)
	if err != nil || updWs != 0 {
		return fmt.Errorf("32+32 U=4 UpdateWorkspaceBytes = (%d, %v), want (0, nil)", updWs, err)
	}
	encWsNeed, err := plan.WorkspaceBytes(s)
	if err != nil {
		return err
	}
	ws, err := cheetah.NewAlignedBuf(encWsNeed)
	if err != nil {
		return err
	}
	defer ws.Close()

	data := make([][]byte, k)
	for i := 0; i < k; i++ {
		data[i] = make([]byte, s)
		fillPattern(data[i], i, 400)
	}
	parity := make([][]byte, r)
	fresh := make([][]byte, r)
	for j := 0; j < r; j++ {
		parity[j] = make([]byte, s)
		fresh[j] = make([]byte, s)
	}
	if err := plan.EncodeBytes(data, parity, ws); err != nil {
		return err
	}

	old2 := append([]byte(nil), data[2]...)
	new2 := make([]byte, s)
	fillPattern(new2, 2, 1001)
	delta9 := make([]byte, s)
	fillPattern(delta9, 9, 1002)
	old19 := append([]byte(nil), data[19]...)
	new19 := make([]byte, s)
	fillPattern(new19, 19, 1003)
	delta31 := make([]byte, s)
	fillPattern(delta31, 31, 1004)

	batch := []cheetah.ParityUpdate{
		cheetah.ReplaceUpdate(2, old2, new2),
		cheetah.DeltaUpdate(9, delta9),
		cheetah.ReplaceUpdate(19, old19, new19),
		cheetah.DeltaUpdate(31, delta31),
	}
	if err := plan.UpdateParityBatchBytes(batch, parity, nil); err != nil {
		return err
	}
	data[2] = new2
	for b := range data[9] {
		data[9][b] ^= delta9[b]
	}
	data[19] = new19
	for b := range data[31] {
		data[31][b] ^= delta31[b]
	}
	if err := plan.EncodeBytes(data, fresh, ws); err != nil {
		return err
	}
	for j := 0; j < r; j++ {
		if !bytes.Equal(parity[j], fresh[j]) {
			return fmt.Errorf("stage3 batch parity[%d] mismatch", j)
		}
	}
	fmt.Println("[PASS] Stage 3: Fused U=4 mixed REPLACE+DELTA UpdateParityBatchBytes at {2, 9, 19, 31}")
	return nil
}

func stage4StorageShardEC() error {
	const k, r, s, offset = 16, 6, 987, 3
	plan, err := cheetah.NewPlan(k, r, s, nil)
	if err != nil {
		return err
	}
	defer plan.Close()

	ws1, err := plan.WorkspaceBytes(s)
	if err != nil {
		return err
	}
	ws2, err := plan.VerifyWorkspaceBytes(s)
	if err != nil {
		return err
	}
	ws3, err := plan.CorrectWorkspaceBytes(s)
	if err != nil {
		return err
	}
	ws, err := cheetah.NewAlignedBuf(max(ws1, max(ws2, ws3)))
	if err != nil {
		return err
	}
	defer ws.Close()

	shards, slabs, err := makeUnalignedShards(k+r, s, offset, k, 500)
	if err != nil {
		return err
	}
	defer closeSlabs(slabs)

	if err := plan.EncodeBytes(shards[:k], shards[k:], ws); err != nil {
		return err
	}
	golden := make([][]byte, k+r)
	for i := range shards {
		golden[i] = append([]byte(nil), shards[i]...)
	}

	// Corrupt 2 shards (data 3 and parity 4 -> indices 3 and 20).
	shards[3][42] ^= 0xFF
	shards[k+4][s-1] ^= 0xA5

	if err := plan.VerifyBytes(shards[:k], shards[k:], ws); !errors.Is(err, cheetah.ErrDataCorrupted) {
		return fmt.Errorf("stage4 expected ErrDataCorrupted, got %v", err)
	}
	loc, err := plan.LocateErrorsBytes(shards[:k], shards[k:], r, ws)
	if err != nil {
		return err
	}
	if len(loc.ErrorIndices) != 2 || loc.ErrorIndices[0] != 3 || loc.ErrorIndices[1] != k+4 {
		return fmt.Errorf("stage4 unexpected locate indices: %+v", loc)
	}
	rep, err := plan.CorrectInPlaceBytes(shards, nil, cheetah.CorrectAll, r, ws)
	if err != nil {
		return err
	}
	if len(rep.ErrorIndices) != 2 || rep.ErrorIndices[0] != 3 || rep.ErrorIndices[1] != k+4 {
		return fmt.Errorf("stage4 unexpected correct indices: %+v", rep)
	}
	for i := range shards {
		if !bytes.Equal(shards[i], golden[i]) {
			return fmt.Errorf("stage4 shard %d not restored", i)
		}
	}
	fmt.Println("[PASS] Stage 4: Storage 16+6 Shard-EC S=987 B unaligned verify -> locate -> correct")
	return nil
}

func stage5TowerGF16AndGF32() error {
	// GF(2^16): 300+20, g=2, S=1026 B
	{
		const k, r, s = 300, 20, 1026
		plan, err := cheetah.NewPlan(k, r, s, nil)
		if err != nil {
			return err
		}
		defer plan.Close()
		if plan.Granularity() != 2 {
			return fmt.Errorf("300+20 granularity = %d, want 2", plan.Granularity())
		}
		wsNeed, err := plan.WorkspaceBytes(s)
		if err != nil {
			return err
		}
		ws, err := cheetah.NewAlignedBuf(wsNeed)
		if err != nil {
			return err
		}
		defer ws.Close()

		data := make([][]byte, k)
		for i := 0; i < k; i++ {
			data[i] = make([]byte, s)
			fillPattern(data[i], i, 600)
		}
		parity := make([][]byte, r)
		for j := 0; j < r; j++ {
			parity[j] = make([]byte, s)
		}
		if err := plan.EncodeBytes(data, parity, ws); err != nil {
			return err
		}

		old5 := append([]byte(nil), data[5]...)
		new5 := make([]byte, s)
		fillPattern(new5, 5, 1600)
		if err := plan.UpdateParityBytes(5, old5, new5, parity, nil); err != nil {
			return err
		}
		data[5] = new5

		erasures := make([]bool, k)
		out := make([][]byte, k)
		for t := 0; t < 10; t++ {
			idx := t * 29
			erasures[idx] = true
			out[idx] = make([]byte, s)
		}
		if err := plan.DecodeBytes(data, erasures, parity, out, ws); err != nil {
			return err
		}
		for t := 0; t < 10; t++ {
			idx := t * 29
			if !bytes.Equal(out[idx], data[idx]) {
				return fmt.Errorf("stage5 GF16 shard %d mismatch", idx)
			}
		}
	}

	// GF(2^32): 65537+4, g=4, S=132 B
	{
		const k, r, s = 65537, 4, 132
		plan, err := cheetah.NewPlan(k, r, s, nil)
		if err != nil {
			return err
		}
		defer plan.Close()
		if plan.Granularity() != 4 {
			return fmt.Errorf("65537+4 granularity = %d, want 4", plan.Granularity())
		}
		wsNeed, err := plan.WorkspaceBytes(s)
		if err != nil {
			return err
		}
		ws, err := cheetah.NewAlignedBuf(wsNeed)
		if err != nil {
			return err
		}
		defer ws.Close()

		backing := make([]byte, k*s)
		data := make([][]byte, k)
		for i := 0; i < k; i++ {
			sl := backing[i*s : (i+1)*s]
			fillPattern(sl, i, 700)
			data[i] = sl
		}
		parity := make([][]byte, r)
		for j := 0; j < r; j++ {
			parity[j] = make([]byte, s)
		}
		if err := plan.EncodeBytes(data, parity, ws); err != nil {
			return err
		}

		const idxU = 12345
		oldU := append([]byte(nil), data[idxU]...)
		newU := make([]byte, s)
		fillPattern(newU, idxU, 1700)
		if err := plan.UpdateParityBytes(idxU, oldU, newU, parity, nil); err != nil {
			return err
		}
		data[idxU] = newU

		lost := []int{0, idxU, 32768, 65536}
		erasures := make([]bool, k)
		out := make([][]byte, k)
		for _, idx := range lost {
			erasures[idx] = true
			out[idx] = make([]byte, s)
		}
		if err := plan.DecodeBytes(data, erasures, parity, out, ws); err != nil {
			return err
		}
		for _, idx := range lost {
			if !bytes.Equal(out[idx], data[idx]) {
				return fmt.Errorf("stage5 GF32 shard %d mismatch", idx)
			}
		}
	}
	fmt.Println("[PASS] Stage 5: Tower GF(2^16) 300+20 S=1026 B & GF(2^32) 65537+4 S=132 B encode/update/decode")
	return nil
}

// Run executes the unified 5-stage Cheetah-RS v1.1 Go demo.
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
	fmt.Printf("Cheetah-RS Go v2.2.0 demo (detected ISA: %s, supported: [%s])\n",
		cheetah.DetectedISA(), strings.Join(isaNames, ", "))

	if err := stage1SolanaAgave(); err != nil {
		return err
	}
	if err := stage2SingleUpdateParity(); err != nil {
		return err
	}
	if err := stage3BatchUpdateParity(); err != nil {
		return err
	}
	if err := stage4StorageShardEC(); err != nil {
		return err
	}
	if err := stage5TowerGF16AndGF32(); err != nil {
		return err
	}
	fmt.Println("ALL 5 STAGES PASSED!")
	return nil
}
