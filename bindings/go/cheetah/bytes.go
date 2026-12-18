package cheetah

/*
#include "cheetah.h"
#include <stdlib.h>
*/
import "C"

import (
	"fmt"
	"runtime"
	"unsafe"
)

// UpdateKind mirrors CheetahUpdateKind from include/cheetah.h (CHEETAH_1.1).
type UpdateKind uint32

const (
	// UpdateReplace computes delta := OldData XOR NewData and folds into parity.
	UpdateReplace UpdateKind = C.CHEETAH_UPDATE_REPLACE
	// UpdateDelta folds caller-precomputed XOR Delta into parity.
	UpdateDelta UpdateKind = C.CHEETAH_UPDATE_DELTA
)

// ParityUpdate describes one shard mutation for Plan.UpdateParityBatchBytes.
// Batch slices MUST be sorted in strictly ascending OriginalIndex order.
type ParityUpdate struct {
	OriginalIndex uint32
	Kind          UpdateKind
	OldData       []byte
	NewData       []byte
	Delta         []byte
}

// ReplaceUpdate constructs a CHEETAH_UPDATE_REPLACE ParityUpdate descriptor.
func ReplaceUpdate(originalIndex uint32, oldData, newData []byte) ParityUpdate {
	return ParityUpdate{
		OriginalIndex: originalIndex,
		Kind:          UpdateReplace,
		OldData:       oldData,
		NewData:       newData,
	}
}

// DeltaUpdate constructs a CHEETAH_UPDATE_DELTA ParityUpdate descriptor.
func DeltaUpdate(originalIndex uint32, delta []byte) ParityUpdate {
	return ParityUpdate{
		OriginalIndex: originalIndex,
		Kind:          UpdateDelta,
		Delta:         delta,
	}
}

func pinSlice(pin *runtime.Pinner, b []byte) unsafe.Pointer {
	ptr := unsafe.SliceData(b)
	pin.Pin(ptr)
	return unsafe.Pointer(ptr)
}

func checkedAllocUpdateArray(n int) ([]C.CheetahParityUpdate, unsafe.Pointer, error) {
	if n < 0 {
		return nil, nil, fmt.Errorf("negative update count %d: %w", n, ErrInvalidArgument)
	}
	if n == 0 {
		return nil, nil, nil
	}
	elemSize := int(unsafe.Sizeof(C.CheetahParityUpdate{}))
	if _, err := checkedMulInt(n, elemSize); err != nil {
		return nil, nil, err
	}
	raw := C.calloc(C.size_t(n), C.size_t(elemSize))
	if raw == nil {
		return nil, nil, fmt.Errorf("calloc(%d CheetahParityUpdate): %w", n, ErrOutOfMemory)
	}
	return unsafe.Slice((*C.CheetahParityUpdate)(raw), n), raw, nil
}

// EncodeBytes performs zero-copy systematic encoding over standard Go [][]byte slices
// (arbitrary 1-byte alignment, uniform shard length S divisible by p.Granularity()).
func (p *Plan) EncodeBytes(data [][]byte, parity [][]byte, ws *AlignedBuf) error {
	if p == nil || p.state == nil {
		return fmt.Errorf("plan is nil: %w", ErrInvalidArgument)
	}
	p.state.mu.RLock()
	defer p.state.mu.RUnlock()
	defer runtime.KeepAlive(p.state)
	if p.state.raw == nil {
		return fmt.Errorf("plan is closed: %w", ErrInvalidArgument)
	}
	if len(data) != int(p.state.k) || len(parity) != int(p.state.r) {
		return fmt.Errorf("shard slice counts (%d,%d) != (%d,%d): %w", len(data), len(parity), p.state.k, p.state.r, ErrInvalidCounts)
	}
	shardBytes := len(data[0])
	if err := p.validatePlanShardBytesLocked(shardBytes); err != nil {
		return err
	}
	bufGuard := lockAlignedBufs(ws)
	defer bufGuard.unlock()
	wsPtr, wsBytes, err := validateWorkspaceLocked(ws)
	if err != nil {
		return err
	}

	var pin runtime.Pinner
	defer pin.Unpin()

	origPtrs, origRaw, err := checkedAllocPtrArray(len(data))
	if err != nil {
		return err
	}
	defer func() {
		clear(origPtrs)
		C.free(origRaw)
	}()

	parPtrs, parRaw, err := checkedAllocPtrArray(len(parity))
	if err != nil {
		return err
	}
	if parRaw != nil {
		defer func() {
			clear(parPtrs)
			C.free(parRaw)
		}()
	}

	spans := make([]byteSpan, 0, len(data)+len(parity)+1)
	for i, s := range data {
		if len(s) != shardBytes {
			return fmt.Errorf("data[%d] len %d != %d: %w", i, len(s), shardBytes, ErrInvalidSize)
		}
		ptr := pinSlice(&pin, s)
		origPtrs[i] = ptr
		spans, err = appendSpan(spans, ptr, shardBytes, false)
		if err != nil {
			return err
		}
	}
	for j, s := range parity {
		if len(s) != shardBytes {
			return fmt.Errorf("parity[%d] len %d != %d: %w", j, len(s), shardBytes, ErrInvalidSize)
		}
		ptr := pinSlice(&pin, s)
		parPtrs[j] = ptr
		spans, err = appendSpan(spans, ptr, shardBytes, true)
		if err != nil {
			return err
		}
	}
	if wsPtr != nil {
		spans, err = appendSpan(spans, wsPtr, int(wsBytes), true)
		if err != nil {
			return err
		}
	}
	if err := checkDisjointSpans(spans); err != nil {
		return err
	}

	rc := C.cheetah_plan_encode(
		p.state.raw,
		C.size_t(shardBytes),
		(*unsafe.Pointer)(origRaw),
		(*unsafe.Pointer)(parRaw),
		wsPtr,
		wsBytes,
	)
	runtime.KeepAlive(data)
	runtime.KeepAlive(parity)
	runtime.KeepAlive(ws)
	return checkResult(rc, "cheetah_plan_encode")
}

// DecodeBytes performs zero-copy erasure recovery over standard Go [][]byte slices.
//
// Parameters:
//   - availData: length K; surviving data shards (nil or marked true in erasures if lost).
//   - erasures: optional; if nil, nil entries in availData/availParity indicate erasures.
//     If len(erasures) == K, erasures[i] marks lost data shards; if len(erasures) == K+R,
//     erasures[0..K-1] marks lost data shards and erasures[K..K+R-1] marks lost parity shards.
//   - availParity: length R; surviving parity shards (nil or marked true in erasures if lost).
//   - out: length K (recover data shards only) or length K+R (recover both lost data into
//     out[0..K-1] and lost parity into out[K..K+R-1]).
func (p *Plan) DecodeBytes(
	availData [][]byte,
	erasures []bool,
	availParity [][]byte,
	out [][]byte,
	ws *AlignedBuf,
) error {
	if p == nil || p.state == nil {
		return fmt.Errorf("plan is nil: %w", ErrInvalidArgument)
	}
	p.state.mu.RLock()
	defer p.state.mu.RUnlock()
	defer runtime.KeepAlive(p.state)
	if p.state.raw == nil {
		return fmt.Errorf("plan is closed: %w", ErrInvalidArgument)
	}
	k := int(p.state.k)
	r := int(p.state.r)
	if len(availData) != k || len(availParity) != r {
		return fmt.Errorf("shard slice counts (%d,%d) != (%d,%d): %w", len(availData), len(availParity), k, r, ErrInvalidCounts)
	}
	if erasures != nil && len(erasures) != k && len(erasures) != k+r {
		return fmt.Errorf("erasures length %d must be 0, %d, or %d: %w", len(erasures), k, k+r, ErrInvalidCounts)
	}
	recoverParity := false
	switch len(out) {
	case k:
		recoverParity = false
	case k + r:
		recoverParity = (r > 0)
	default:
		return fmt.Errorf("out length %d must be %d or %d: %w", len(out), k, k+r, ErrInvalidCounts)
	}

	isDataErased := func(i int) bool {
		if erasures != nil && erasures[i] {
			return true
		}
		return availData[i] == nil
	}
	isParityErased := func(j int) bool {
		if erasures != nil && len(erasures) == k+r && erasures[k+j] {
			return true
		}
		return availParity[j] == nil
	}

	shardBytes := 0
	sCount := 0
	for i := 0; i < k; i++ {
		if isDataErased(i) {
			sCount++
			if len(out[i]) > 0 {
				if shardBytes == 0 {
					shardBytes = len(out[i])
				} else if len(out[i]) != shardBytes {
					return fmt.Errorf("out[%d] len %d != %d: %w", i, len(out[i]), shardBytes, ErrInvalidSize)
				}
			}
		} else {
			if len(availData[i]) == 0 {
				return fmt.Errorf("availData[%d] is empty (0 bytes): %w", i, ErrInvalidSize)
			}
			if shardBytes == 0 {
				shardBytes = len(availData[i])
			} else if len(availData[i]) != shardBytes {
				return fmt.Errorf("availData[%d] len %d != %d: %w", i, len(availData[i]), shardBytes, ErrInvalidSize)
			}
		}
	}
	for j := 0; j < r; j++ {
		if isParityErased(j) {
			sCount++
			if recoverParity && len(out[k+j]) > 0 {
				if shardBytes == 0 {
					shardBytes = len(out[k+j])
				} else if len(out[k+j]) != shardBytes {
					return fmt.Errorf("out[%d] len %d != %d: %w", k+j, len(out[k+j]), shardBytes, ErrInvalidSize)
				}
			}
		} else {
			if len(availParity[j]) == 0 {
				return fmt.Errorf("availParity[%d] is empty (0 bytes): %w", j, ErrInvalidSize)
			}
			if shardBytes == 0 {
				shardBytes = len(availParity[j])
			} else if len(availParity[j]) != shardBytes {
				return fmt.Errorf("availParity[%d] len %d != %d: %w", j, len(availParity[j]), shardBytes, ErrInvalidSize)
			}
		}
	}
	if err := p.validatePlanShardBytesLocked(shardBytes); err != nil {
		return err
	}
	if sCount > r {
		return fmt.Errorf("%d erasures exceed recovery count %d: %w", sCount, r, ErrNeedMoreData)
	}
	bufGuard := lockAlignedBufs(ws)
	defer bufGuard.unlock()
	wsPtr, wsBytes, err := validateWorkspaceLocked(ws)
	if err != nil {
		return err
	}

	var pin runtime.Pinner
	defer pin.Unpin()

	origPtrs, origRaw, err := checkedAllocPtrArray(k)
	if err != nil {
		return err
	}
	defer func() {
		clear(origPtrs)
		C.free(origRaw)
	}()

	parPtrs, parRaw, err := checkedAllocPtrArray(r)
	if err != nil {
		return err
	}
	if parRaw != nil {
		defer func() {
			clear(parPtrs)
			C.free(parRaw)
		}()
	}

	recOrigPtrs, recOrigRaw, err := checkedAllocPtrArray(k)
	if err != nil {
		return err
	}
	defer func() {
		clear(recOrigPtrs)
		C.free(recOrigRaw)
	}()

	var recParPtrs []unsafe.Pointer
	var recParRaw unsafe.Pointer
	if recoverParity {
		recParPtrs, recParRaw, err = checkedAllocPtrArray(r)
		if err != nil {
			return err
		}
		if recParRaw != nil {
			defer func() {
				clear(recParPtrs)
				C.free(recParRaw)
			}()
		}
	}

	spans := make([]byteSpan, 0, k+r+1)
	for i := 0; i < k; i++ {
		if !isDataErased(i) {
			if len(availData[i]) != shardBytes {
				return fmt.Errorf("availData[%d] len %d != %d: %w", i, len(availData[i]), shardBytes, ErrInvalidSize)
			}
			ptr := pinSlice(&pin, availData[i])
			origPtrs[i] = ptr
			spans, err = appendSpan(spans, ptr, shardBytes, false)
			if err != nil {
				return err
			}
		} else {
			if len(out[i]) != shardBytes {
				return fmt.Errorf("missing output buffer out[%d] (len %d != %d): %w", i, len(out[i]), shardBytes, ErrInvalidArgument)
			}
			ptr := pinSlice(&pin, out[i])
			recOrigPtrs[i] = ptr
			spans, err = appendSpan(spans, ptr, shardBytes, true)
			if err != nil {
				return err
			}
		}
	}
	for j := 0; j < r; j++ {
		if !isParityErased(j) {
			if len(availParity[j]) != shardBytes {
				return fmt.Errorf("availParity[%d] len %d != %d: %w", j, len(availParity[j]), shardBytes, ErrInvalidSize)
			}
			ptr := pinSlice(&pin, availParity[j])
			parPtrs[j] = ptr
			spans, err = appendSpan(spans, ptr, shardBytes, false)
			if err != nil {
				return err
			}
		} else if recoverParity {
			if len(out[k+j]) != shardBytes {
				return fmt.Errorf("missing parity output buffer out[%d] (len %d != %d): %w", k+j, len(out[k+j]), shardBytes, ErrInvalidArgument)
			}
			ptr := pinSlice(&pin, out[k+j])
			recParPtrs[j] = ptr
			spans, err = appendSpan(spans, ptr, shardBytes, true)
			if err != nil {
				return err
			}
		}
	}
	if wsPtr != nil {
		spans, err = appendSpan(spans, wsPtr, int(wsBytes), true)
		if err != nil {
			return err
		}
	}
	if err := checkDisjointSpans(spans); err != nil {
		return err
	}

	flags := DecodeDataOnly
	if recoverParity {
		flags = DecodeAll
	}
	rc := C.cheetah_plan_decode_ex(
		p.state.raw,
		C.size_t(shardBytes),
		(*unsafe.Pointer)(origRaw),
		(*unsafe.Pointer)(parRaw),
		(*unsafe.Pointer)(recOrigRaw),
		(*unsafe.Pointer)(recParRaw),
		C.uint32_t(flags),
		wsPtr,
		wsBytes,
	)
	runtime.KeepAlive(availData)
	runtime.KeepAlive(availParity)
	runtime.KeepAlive(out)
	runtime.KeepAlive(ws)
	return checkResult(rc, "cheetah_plan_decode_ex")
}

// VerifyBytes performs zero-copy intact-stripe parity verification over Go [][]byte slices.
// Returns nil if parity matches or an error matching ErrDataCorrupted on mismatch.
func (p *Plan) VerifyBytes(data [][]byte, parity [][]byte, ws *AlignedBuf) error {
	if p == nil || p.state == nil {
		return fmt.Errorf("plan is nil: %w", ErrInvalidArgument)
	}
	p.state.mu.RLock()
	defer p.state.mu.RUnlock()
	defer runtime.KeepAlive(p.state)
	if p.state.raw == nil {
		return fmt.Errorf("plan is closed: %w", ErrInvalidArgument)
	}
	if len(data) != int(p.state.k) || len(parity) != int(p.state.r) {
		return fmt.Errorf("shard slice counts (%d,%d) != (%d,%d): %w", len(data), len(parity), p.state.k, p.state.r, ErrInvalidCounts)
	}
	if p.state.r == 0 {
		return fmt.Errorf("verify requires recovery_count > 0: %w", ErrUnsupported)
	}
	shardBytes := len(data[0])
	if err := p.validatePlanShardBytesLocked(shardBytes); err != nil {
		return err
	}
	bufGuard := lockAlignedBufs(ws)
	defer bufGuard.unlock()
	wsPtr, wsBytes, err := validateWorkspaceLocked(ws)
	if err != nil {
		return err
	}

	var pin runtime.Pinner
	defer pin.Unpin()

	origPtrs, origRaw, err := checkedAllocPtrArray(len(data))
	if err != nil {
		return err
	}
	defer func() {
		clear(origPtrs)
		C.free(origRaw)
	}()

	parPtrs, parRaw, err := checkedAllocPtrArray(len(parity))
	if err != nil {
		return err
	}
	defer func() {
		clear(parPtrs)
		C.free(parRaw)
	}()

	spans := make([]byteSpan, 0, len(data)+len(parity)+1)
	for i, s := range data {
		if len(s) != shardBytes {
			return fmt.Errorf("data[%d] len %d != %d: %w", i, len(s), shardBytes, ErrInvalidSize)
		}
		ptr := pinSlice(&pin, s)
		origPtrs[i] = ptr
		spans, err = appendSpan(spans, ptr, shardBytes, false)
		if err != nil {
			return err
		}
	}
	for j, s := range parity {
		if len(s) != shardBytes {
			return fmt.Errorf("parity[%d] len %d != %d: %w", j, len(s), shardBytes, ErrInvalidSize)
		}
		ptr := pinSlice(&pin, s)
		parPtrs[j] = ptr
		spans, err = appendSpan(spans, ptr, shardBytes, false)
		if err != nil {
			return err
		}
	}
	if wsPtr != nil {
		spans, err = appendSpan(spans, wsPtr, int(wsBytes), true)
		if err != nil {
			return err
		}
	}
	if err := checkDisjointSpans(spans); err != nil {
		return err
	}

	rc := C.cheetah_plan_verify(
		p.state.raw,
		C.size_t(shardBytes),
		(*unsafe.Pointer)(origRaw),
		(*unsafe.Pointer)(parRaw),
		wsPtr,
		wsBytes,
	)
	runtime.KeepAlive(data)
	runtime.KeepAlive(parity)
	runtime.KeepAlive(ws)
	return checkResult(rc, "cheetah_plan_verify")
}

// LocateErrorsBytes performs read-only Shard-EC error location across standard Go [][]byte slices
// (nil entries denote known erasures).
func (p *Plan) LocateErrorsBytes(
	data [][]byte,
	parity [][]byte,
	maxLocations uint32,
	ws *AlignedBuf,
) (*ErrorReport, error) {
	if p == nil || p.state == nil {
		return nil, fmt.Errorf("plan is nil: %w", ErrInvalidArgument)
	}
	p.state.mu.RLock()
	defer p.state.mu.RUnlock()
	defer runtime.KeepAlive(p.state)
	if p.state.raw == nil {
		return nil, fmt.Errorf("plan is closed: %w", ErrInvalidArgument)
	}
	k := int(p.state.k)
	r := int(p.state.r)
	if len(data) != k || len(parity) != r {
		return nil, fmt.Errorf("shard slice counts (%d,%d) != (%d,%d): %w", len(data), len(parity), k, r, ErrInvalidCounts)
	}
	if r == 0 {
		return nil, fmt.Errorf("locate requires recovery_count > 0: %w", ErrUnsupported)
	}

	shardBytes := 0
	for i, s := range data {
		if s != nil {
			if len(s) == 0 {
				return nil, fmt.Errorf("data[%d] is empty (0 bytes): %w", i, ErrInvalidSize)
			}
			if shardBytes == 0 {
				shardBytes = len(s)
			} else if len(s) != shardBytes {
				return nil, fmt.Errorf("data[%d] len %d != %d: %w", i, len(s), shardBytes, ErrInvalidSize)
			}
		}
	}
	for j, s := range parity {
		if s != nil {
			if len(s) == 0 {
				return nil, fmt.Errorf("parity[%d] is empty (0 bytes): %w", j, ErrInvalidSize)
			}
			if shardBytes == 0 {
				shardBytes = len(s)
			} else if len(s) != shardBytes {
				return nil, fmt.Errorf("parity[%d] len %d != %d: %w", j, len(s), shardBytes, ErrInvalidSize)
			}
		}
	}
	if err := p.validatePlanShardBytesLocked(shardBytes); err != nil {
		return nil, err
	}
	bufGuard := lockAlignedBufs(ws)
	defer bufGuard.unlock()
	wsPtr, wsBytes, err := validateWorkspaceLocked(ws)
	if err != nil {
		return nil, err
	}

	var pin runtime.Pinner
	defer pin.Unpin()

	origPtrs, origRaw, err := checkedAllocPtrArray(k)
	if err != nil {
		return nil, err
	}
	defer func() {
		clear(origPtrs)
		C.free(origRaw)
	}()

	parPtrs, parRaw, err := checkedAllocPtrArray(r)
	if err != nil {
		return nil, err
	}
	defer func() {
		clear(parPtrs)
		C.free(parRaw)
	}()

	spans := make([]byteSpan, 0, k+r+1)
	for i, s := range data {
		if s != nil {
			ptr := pinSlice(&pin, s)
			origPtrs[i] = ptr
			spans, err = appendSpan(spans, ptr, shardBytes, false)
			if err != nil {
				return nil, err
			}
		}
	}
	for j, s := range parity {
		if s != nil {
			ptr := pinSlice(&pin, s)
			parPtrs[j] = ptr
			spans, err = appendSpan(spans, ptr, shardBytes, false)
			if err != nil {
				return nil, err
			}
		}
	}
	if wsPtr != nil {
		spans, err = appendSpan(spans, wsPtr, int(wsBytes), true)
		if err != nil {
			return nil, err
		}
	}
	if err := checkDisjointSpans(spans); err != nil {
		return nil, err
	}

	allocCap := clampMaxLocations(maxLocations, p.state.r)
	idxSlice, idxRaw, err := checkedAllocUint32Array(allocCap)
	if err != nil {
		return nil, err
	}
	if idxRaw != nil {
		defer C.free(idxRaw)
	}

	var rawRep C.CheetahErrorReport
	rawRep.struct_size = C.uint32_t(unsafe.Sizeof(rawRep))
	rawRep.max_locations = C.uint32_t(allocCap)
	rawRep.error_indices = (*C.uint32_t)(idxRaw)

	rc := C.cheetah_plan_locate(
		p.state.raw,
		C.size_t(shardBytes),
		(*unsafe.Pointer)(origRaw),
		(*unsafe.Pointer)(parRaw),
		&rawRep,
		wsPtr,
		wsBytes,
	)
	runtime.KeepAlive(data)
	runtime.KeepAlive(parity)
	runtime.KeepAlive(ws)

	rep := &ErrorReport{
		NumErrors:   uint32(rawRep.num_errors),
		NumErasures: uint32(rawRep.num_erasures),
		Truncated:   (uint32(rawRep.flags_out) & C.CHEETAH_REPORT_TRUNCATED) != 0,
	}
	if err := checkResult(rc, "cheetah_plan_locate"); err != nil {
		return rep, err
	}
	nWritten := int(rep.NumErrors)
	if nWritten > allocCap {
		nWritten = allocCap
	}
	if nWritten > 0 {
		rep.ErrorIndices = make([]uint32, nWritten)
		for i := 0; i < nWritten; i++ {
			rep.ErrorIndices[i] = uint32(idxSlice[i])
		}
	}
	return rep, nil
}

// CorrectInPlaceBytes performs atomic Shard-EC errors-and-erasures self-healing in place
// across shards[0..K+R-1] (arbitrary 1-byte aligned Go slices).
//
// If erasures != nil (length K+R), shards where erasures[i] == true are treated as known
// erasures and reconstructed directly into shards[i]; surviving shards are repaired in place.
func (p *Plan) CorrectInPlaceBytes(
	shards [][]byte,
	erasures []bool,
	flags CorrectFlags,
	maxLocations uint32,
	ws *AlignedBuf,
) (*ErrorReport, error) {
	if p == nil || p.state == nil {
		return nil, fmt.Errorf("plan is nil: %w", ErrInvalidArgument)
	}
	p.state.mu.RLock()
	defer p.state.mu.RUnlock()
	defer runtime.KeepAlive(p.state)
	if p.state.raw == nil {
		return nil, fmt.Errorf("plan is closed: %w", ErrInvalidArgument)
	}
	k := int(p.state.k)
	r := int(p.state.r)
	if len(shards) != k+r {
		return nil, fmt.Errorf("shards length %d != %d: %w", len(shards), k+r, ErrInvalidCounts)
	}
	if erasures != nil && len(erasures) != k+r {
		return nil, fmt.Errorf("erasures length %d != %d: %w", len(erasures), k+r, ErrInvalidCounts)
	}
	if (flags &^ (CorrectAll | CorrectLocateOnly)) != 0 {
		return nil, fmt.Errorf("invalid correct flags %d: %w", flags, ErrInvalidArgument)
	}
	if r == 0 {
		return nil, fmt.Errorf("correct requires recovery_count > 0: %w", ErrUnsupported)
	}
	shardBytes := len(shards[0])
	if err := p.validatePlanShardBytesLocked(shardBytes); err != nil {
		return nil, err
	}
	bufGuard := lockAlignedBufs(ws)
	defer bufGuard.unlock()
	wsPtr, wsBytes, err := validateWorkspaceLocked(ws)
	if err != nil {
		return nil, err
	}

	locateOnly := (flags & CorrectLocateOnly) != 0
	correctAll := !locateOnly && (flags&CorrectAll) != 0

	var pin runtime.Pinner
	defer pin.Unpin()

	origPtrs, origRaw, err := checkedAllocPtrArray(k)
	if err != nil {
		return nil, err
	}
	defer func() {
		clear(origPtrs)
		C.free(origRaw)
	}()

	parPtrs, parRaw, err := checkedAllocPtrArray(r)
	if err != nil {
		return nil, err
	}
	defer func() {
		clear(parPtrs)
		C.free(parRaw)
	}()

	recOrigPtrs, recOrigRaw, err := checkedAllocPtrArray(k)
	if err != nil {
		return nil, err
	}
	defer func() {
		clear(recOrigPtrs)
		C.free(recOrigRaw)
	}()

	var recParPtrs []unsafe.Pointer
	var recParRaw unsafe.Pointer
	if correctAll {
		recParPtrs, recParRaw, err = checkedAllocPtrArray(r)
		if err != nil {
			return nil, err
		}
		defer func() {
			clear(recParPtrs)
			C.free(recParRaw)
		}()
	}

	spans := make([]byteSpan, 0, k+r+1)
	for i := 0; i < k; i++ {
		if len(shards[i]) != shardBytes {
			return nil, fmt.Errorf("shards[%d] len %d != %d: %w", i, len(shards[i]), shardBytes, ErrInvalidSize)
		}
		ptr := pinSlice(&pin, shards[i])
		erased := erasures != nil && erasures[i]
		if erased {
			if !locateOnly {
				recOrigPtrs[i] = ptr
			}
			spans, err = appendSpan(spans, ptr, shardBytes, !locateOnly)
		} else {
			origPtrs[i] = ptr
			spans, err = appendSpan(spans, ptr, shardBytes, !locateOnly)
		}
		if err != nil {
			return nil, err
		}
	}
	for j := 0; j < r; j++ {
		if len(shards[k+j]) != shardBytes {
			return nil, fmt.Errorf("shards[%d] len %d != %d: %w", k+j, len(shards[k+j]), shardBytes, ErrInvalidSize)
		}
		ptr := pinSlice(&pin, shards[k+j])
		erased := erasures != nil && erasures[k+j]
		if erased {
			if correctAll {
				recParPtrs[j] = ptr
			}
			spans, err = appendSpan(spans, ptr, shardBytes, correctAll)
		} else {
			parPtrs[j] = ptr
			spans, err = appendSpan(spans, ptr, shardBytes, correctAll)
		}
		if err != nil {
			return nil, err
		}
	}
	if wsPtr != nil {
		spans, err = appendSpan(spans, wsPtr, int(wsBytes), true)
		if err != nil {
			return nil, err
		}
	}
	if err := checkDisjointSpans(spans); err != nil {
		return nil, err
	}

	allocCap := clampMaxLocations(maxLocations, p.state.r)
	idxSlice, idxRaw, err := checkedAllocUint32Array(allocCap)
	if err != nil {
		return nil, err
	}
	if idxRaw != nil {
		defer C.free(idxRaw)
	}

	var rawRep C.CheetahErrorReport
	rawRep.struct_size = C.uint32_t(unsafe.Sizeof(rawRep))
	rawRep.max_locations = C.uint32_t(allocCap)
	rawRep.error_indices = (*C.uint32_t)(idxRaw)

	rc := C.cheetah_plan_correct(
		p.state.raw,
		C.size_t(shardBytes),
		(*unsafe.Pointer)(origRaw),
		(*unsafe.Pointer)(parRaw),
		(*unsafe.Pointer)(recOrigRaw),
		(*unsafe.Pointer)(recParRaw),
		C.uint32_t(flags),
		&rawRep,
		wsPtr,
		wsBytes,
	)
	runtime.KeepAlive(shards)
	runtime.KeepAlive(ws)

	rep := &ErrorReport{
		NumErrors:   uint32(rawRep.num_errors),
		NumErasures: uint32(rawRep.num_erasures),
		Truncated:   (uint32(rawRep.flags_out) & C.CHEETAH_REPORT_TRUNCATED) != 0,
	}
	if err := checkResult(rc, "cheetah_plan_correct"); err != nil {
		return rep, err
	}
	nWritten := int(rep.NumErrors)
	if nWritten > allocCap {
		nWritten = allocCap
	}
	if nWritten > 0 {
		rep.ErrorIndices = make([]uint32, nWritten)
		for i := 0; i < nWritten; i++ {
			rep.ErrorIndices[i] = uint32(idxSlice[i])
		}
	}
	return rep, nil
}

// UpdateParityBytes performs an incremental O(R * S) single-shard replacement parity update
// over standard Go byte slices (CHEETAH_1.1). Pass ws == nil when UpdateWorkspaceBytes == 0.
func (p *Plan) UpdateParityBytes(
	originalIndex uint32,
	oldShard []byte,
	newShard []byte,
	parity [][]byte,
	ws *AlignedBuf,
) error {
	if p == nil || p.state == nil {
		return fmt.Errorf("plan is nil: %w", ErrInvalidArgument)
	}
	p.state.mu.RLock()
	defer p.state.mu.RUnlock()
	defer runtime.KeepAlive(p.state)
	if p.state.raw == nil {
		return fmt.Errorf("plan is closed: %w", ErrInvalidArgument)
	}
	if len(parity) != int(p.state.r) {
		return fmt.Errorf("parity count %d != %d: %w", len(parity), p.state.r, ErrInvalidCounts)
	}
	shardBytes := len(oldShard)
	if len(newShard) != shardBytes {
		return fmt.Errorf("newShard len %d != oldShard len %d: %w", len(newShard), shardBytes, ErrInvalidSize)
	}
	if err := p.validatePlanShardBytesLocked(shardBytes); err != nil {
		return err
	}
	bufGuard := lockAlignedBufs(ws)
	defer bufGuard.unlock()
	wsPtr, wsBytes, err := validateWorkspaceLocked(ws)
	if err != nil {
		return err
	}

	var pin runtime.Pinner
	defer pin.Unpin()

	oldPtr := pinSlice(&pin, oldShard)
	newPtr := pinSlice(&pin, newShard)

	parPtrs, parRaw, err := checkedAllocPtrArray(len(parity))
	if err != nil {
		return err
	}
	if parRaw != nil {
		defer func() {
			clear(parPtrs)
			C.free(parRaw)
		}()
	}

	spans := make([]byteSpan, 0, len(parity)+3)
	spans, err = appendSpan(spans, oldPtr, shardBytes, false)
	if err != nil {
		return err
	}
	spans, err = appendSpan(spans, newPtr, shardBytes, false)
	if err != nil {
		return err
	}
	for j, s := range parity {
		if len(s) != shardBytes {
			return fmt.Errorf("parity[%d] len %d != %d: %w", j, len(s), shardBytes, ErrInvalidSize)
		}
		ptr := pinSlice(&pin, s)
		parPtrs[j] = ptr
		spans, err = appendSpan(spans, ptr, shardBytes, true)
		if err != nil {
			return err
		}
	}
	if wsPtr != nil {
		spans, err = appendSpan(spans, wsPtr, int(wsBytes), true)
		if err != nil {
			return err
		}
	}
	if err := checkDisjointSpans(spans); err != nil {
		return err
	}

	rc := C.cheetah_plan_update_parity(
		p.state.raw,
		C.size_t(shardBytes),
		C.uint32_t(originalIndex),
		oldPtr,
		newPtr,
		(*unsafe.Pointer)(parRaw),
		wsPtr,
		wsBytes,
	)
	runtime.KeepAlive(oldShard)
	runtime.KeepAlive(newShard)
	runtime.KeepAlive(parity)
	runtime.KeepAlive(ws)
	return checkResult(rc, "cheetah_plan_update_parity")
}

// UpdateParityDeltaBytes performs an incremental O(R * S) single-shard precomputed-delta parity
// update over standard Go byte slices (CHEETAH_1.1). Pass ws == nil when UpdateWorkspaceBytes == 0.
func (p *Plan) UpdateParityDeltaBytes(
	originalIndex uint32,
	delta []byte,
	parity [][]byte,
	ws *AlignedBuf,
) error {
	if p == nil || p.state == nil {
		return fmt.Errorf("plan is nil: %w", ErrInvalidArgument)
	}
	p.state.mu.RLock()
	defer p.state.mu.RUnlock()
	defer runtime.KeepAlive(p.state)
	if p.state.raw == nil {
		return fmt.Errorf("plan is closed: %w", ErrInvalidArgument)
	}
	if len(parity) != int(p.state.r) {
		return fmt.Errorf("parity count %d != %d: %w", len(parity), p.state.r, ErrInvalidCounts)
	}
	shardBytes := len(delta)
	if err := p.validatePlanShardBytesLocked(shardBytes); err != nil {
		return err
	}
	bufGuard := lockAlignedBufs(ws)
	defer bufGuard.unlock()
	wsPtr, wsBytes, err := validateWorkspaceLocked(ws)
	if err != nil {
		return err
	}

	var pin runtime.Pinner
	defer pin.Unpin()

	deltaPtr := pinSlice(&pin, delta)

	parPtrs, parRaw, err := checkedAllocPtrArray(len(parity))
	if err != nil {
		return err
	}
	if parRaw != nil {
		defer func() {
			clear(parPtrs)
			C.free(parRaw)
		}()
	}

	spans := make([]byteSpan, 0, len(parity)+2)
	spans, err = appendSpan(spans, deltaPtr, shardBytes, false)
	if err != nil {
		return err
	}
	for j, s := range parity {
		if len(s) != shardBytes {
			return fmt.Errorf("parity[%d] len %d != %d: %w", j, len(s), shardBytes, ErrInvalidSize)
		}
		ptr := pinSlice(&pin, s)
		parPtrs[j] = ptr
		spans, err = appendSpan(spans, ptr, shardBytes, true)
		if err != nil {
			return err
		}
	}
	if wsPtr != nil {
		spans, err = appendSpan(spans, wsPtr, int(wsBytes), true)
		if err != nil {
			return err
		}
	}
	if err := checkDisjointSpans(spans); err != nil {
		return err
	}

	rc := C.cheetah_plan_update_parity_delta(
		p.state.raw,
		C.size_t(shardBytes),
		C.uint32_t(originalIndex),
		deltaPtr,
		(*unsafe.Pointer)(parRaw),
		wsPtr,
		wsBytes,
	)
	runtime.KeepAlive(delta)
	runtime.KeepAlive(parity)
	runtime.KeepAlive(ws)
	return checkResult(rc, "cheetah_plan_update_parity_delta")
}

// UpdateParityBatchBytes executes a fused multi-shard parity update across strictly ascending
// OriginalIndex descriptors (UpdateReplace and/or UpdateDelta, CHEETAH_1.1).
func (p *Plan) UpdateParityBatchBytes(
	updates []ParityUpdate,
	parity [][]byte,
	ws *AlignedBuf,
) error {
	if p == nil || p.state == nil {
		return fmt.Errorf("plan is nil: %w", ErrInvalidArgument)
	}
	p.state.mu.RLock()
	defer p.state.mu.RUnlock()
	defer runtime.KeepAlive(p.state)
	if p.state.raw == nil {
		return fmt.Errorf("plan is closed: %w", ErrInvalidArgument)
	}
	if len(parity) != int(p.state.r) {
		return fmt.Errorf("parity count %d != %d: %w", len(parity), p.state.r, ErrInvalidCounts)
	}
	bufGuard := lockAlignedBufs(ws)
	defer bufGuard.unlock()
	wsPtr, wsBytes, err := validateWorkspaceLocked(ws)
	if err != nil {
		return err
	}
	if len(updates) == 0 {
		if len(parity) == 0 {
			return nil
		}
		shardBytes := len(parity[0])
		if err := p.validatePlanShardBytesLocked(shardBytes); err != nil {
			return err
		}
		spans := make([]byteSpan, 0, len(parity)+1)
		for j, s := range parity {
			if len(s) != shardBytes {
				return fmt.Errorf("parity[%d] len %d != %d: %w", j, len(s), shardBytes, ErrInvalidSize)
			}
			sp := unsafe.Pointer(unsafe.SliceData(s))
			spans, err = appendSpan(spans, sp, shardBytes, true)
			if err != nil {
				return err
			}
		}
		if wsPtr != nil {
			spans, err = appendSpan(spans, wsPtr, int(wsBytes), true)
			if err != nil {
				return err
			}
		}
		return checkDisjointSpans(spans)
	}

	var shardBytes int
	switch updates[0].Kind {
	case UpdateReplace:
		shardBytes = len(updates[0].OldData)
	case UpdateDelta:
		shardBytes = len(updates[0].Delta)
	default:
		return fmt.Errorf("invalid update kind %d: %w", updates[0].Kind, ErrInvalidArgument)
	}
	if err := p.validatePlanShardBytesLocked(shardBytes); err != nil {
		return err
	}

	var pin runtime.Pinner
	defer pin.Unpin()

	updSlice, updRaw, err := checkedAllocUpdateArray(len(updates))
	if err != nil {
		return err
	}
	defer func() {
		clear(updSlice)
		C.free(updRaw)
	}()

	parPtrs, parRaw, err := checkedAllocPtrArray(len(parity))
	if err != nil {
		return err
	}
	if parRaw != nil {
		defer func() {
			clear(parPtrs)
			C.free(parRaw)
		}()
	}

	spans := make([]byteSpan, 0, len(parity)+2*len(updates)+1)
	descSize := C.size_t(unsafe.Sizeof(C.CheetahParityUpdate{}))
	for u, item := range updates {
		var desc C.CheetahParityUpdate
		desc.struct_size = descSize
		desc.original_index = C.uint32_t(item.OriginalIndex)
		desc.kind = C.uint32_t(item.Kind)
		switch item.Kind {
		case UpdateReplace:
			if item.Delta != nil {
				return fmt.Errorf("update[%d] replace item has non-nil Delta: %w", u, ErrInvalidArgument)
			}
			if len(item.OldData) != shardBytes || len(item.NewData) != shardBytes {
				return fmt.Errorf("update[%d] invalid replace buffer size: %w", u, ErrInvalidSize)
			}
			oldPtr := pinSlice(&pin, item.OldData)
			newPtr := pinSlice(&pin, item.NewData)
			desc.old_data = oldPtr
			desc.new_data = newPtr
			spans, err = appendSpan(spans, oldPtr, shardBytes, false)
			if err != nil {
				return err
			}
			spans, err = appendSpan(spans, newPtr, shardBytes, false)
			if err != nil {
				return err
			}
		case UpdateDelta:
			if item.OldData != nil || item.NewData != nil {
				return fmt.Errorf("update[%d] delta item has non-nil OldData/NewData: %w", u, ErrInvalidArgument)
			}
			if len(item.Delta) != shardBytes {
				return fmt.Errorf("update[%d] invalid delta buffer size: %w", u, ErrInvalidSize)
			}
			deltaPtr := pinSlice(&pin, item.Delta)
			desc.delta = deltaPtr
			spans, err = appendSpan(spans, deltaPtr, shardBytes, false)
			if err != nil {
				return err
			}
		default:
			return fmt.Errorf("update[%d] invalid kind %d: %w", u, item.Kind, ErrInvalidArgument)
		}
		updSlice[u] = desc
	}

	for j, s := range parity {
		if len(s) != shardBytes {
			return fmt.Errorf("parity[%d] len %d != %d: %w", j, len(s), shardBytes, ErrInvalidSize)
		}
		ptr := pinSlice(&pin, s)
		parPtrs[j] = ptr
		spans, err = appendSpan(spans, ptr, shardBytes, true)
		if err != nil {
			return err
		}
	}
	if wsPtr != nil {
		spans, err = appendSpan(spans, wsPtr, int(wsBytes), true)
		if err != nil {
			return err
		}
	}
	if err := checkDisjointSpans(spans); err != nil {
		return err
	}

	rc := C.cheetah_plan_update_parity_batch(
		p.state.raw,
		C.size_t(shardBytes),
		C.uint32_t(len(updates)),
		(*C.CheetahParityUpdate)(updRaw),
		(*unsafe.Pointer)(parRaw),
		wsPtr,
		wsBytes,
	)
	runtime.KeepAlive(updates)
	runtime.KeepAlive(parity)
	runtime.KeepAlive(ws)
	return checkResult(rc, "cheetah_plan_update_parity_batch")
}
