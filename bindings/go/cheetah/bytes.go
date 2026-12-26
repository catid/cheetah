package cheetah

/*
#include "cheetah.h"
#include "cheetah/scrub.h"
#include <stdlib.h>
*/
import "C"

import (
	"fmt"
	"runtime"
	"unsafe"
)

// ParityUpdate describes one Go byte-slice shard mutation for Plan.UpdateParityBytes (CHEETAH_2.0).
// Unsorted and duplicate OriginalIndex entries are automatically sorted and coalesced.
// When OldData == nil, NewData holds the precomputed XOR delta; otherwise delta := OldData XOR NewData.
type ParityUpdate struct {
	OriginalIndex uint32
	OldData       []byte
	NewData       []byte
}

// ReplaceUpdate constructs a replacement ParityUpdate (delta := oldData XOR newData).
func ReplaceUpdate(originalIndex uint32, oldData, newData []byte) ParityUpdate {
	return ParityUpdate{
		OriginalIndex: originalIndex,
		OldData:       oldData,
		NewData:       newData,
	}
}

// DeltaUpdate constructs a precomputed-delta ParityUpdate.
func DeltaUpdate(originalIndex uint32, delta []byte) ParityUpdate {
	return ParityUpdate{
		OriginalIndex: originalIndex,
		OldData:       nil,
		NewData:       delta,
	}
}

func pinByteSlice(pin *runtime.Pinner, b []byte) unsafe.Pointer {
	ptr := unsafe.SliceData(b)
	pin.Pin(ptr)
	return unsafe.Pointer(ptr)
}

// EncodeBytes performs zero-copy systematic encoding over standard Go [][]byte slices
// (arbitrary 1-byte alignment, 0 C-heap allocs per call when reusing a per-goroutine Scratch).
func (p *Plan) EncodeBytes(data [][]byte, parity [][]byte, scratch *Scratch) error {
	if p == nil || p.state == nil {
		return fmt.Errorf("plan is nil: %w", ErrInvalidArgument)
	}
	p.state.mu.RLock()
	defer p.state.mu.RUnlock()
	defer runtime.KeepAlive(p.state)
	if p.state.raw == nil {
		return fmt.Errorf("plan is closed: %w", ErrInvalidArgument)
	}
	st, isTemp, err := acquireScratch(scratch)
	if err != nil {
		return err
	}
	defer releaseScratch(st, isTemp)
	defer runtime.KeepAlive(scratch)

	k, r := int(p.state.k), int(p.state.r)
	if len(data) != k || len(parity) != r {
		return fmt.Errorf("counts (%d,%d) != (%d,%d): %w", len(data), len(parity), k, r, ErrInvalidCounts)
	}
	shardBytes := len(data[0])
	if err := p.validatePlanShardBytesLocked(shardBytes); err != nil {
		return err
	}

	reqWs, err := p.scratchBytesWithLocked(st, shardBytes, OpEncode, 0)
	if err != nil {
		return err
	}
	wsPtr, wsLen, err := st.ensureWsLocked(reqWs)
	if err != nil {
		return err
	}
	origPtrs, origRaw, err := st.ensurePtrsALocked(k)
	if err != nil {
		return err
	}
	parPtrs, parRaw, err := st.ensurePtrsBLocked(r)
	if err != nil {
		return err
	}

	defer func() {
		clear(origPtrs)
		clear(parPtrs)
		st.pin.Unpin()
	}()

	for i, s := range data {
		if len(s) != shardBytes {
			return fmt.Errorf("data[%d] len %d != %d: %w", i, len(s), shardBytes, ErrInvalidSize)
		}
		origPtrs[i] = pinByteSlice(&st.pin, s)
	}
	for j, s := range parity {
		if len(s) != shardBytes {
			return fmt.Errorf("parity[%d] len %d != %d: %w", j, len(s), shardBytes, ErrInvalidSize)
		}
		parPtrs[j] = pinByteSlice(&st.pin, s)
	}

	rc := C.cheetah_plan_encode(
		p.state.raw,
		C.size_t(shardBytes),
		(*unsafe.Pointer)(origRaw),
		(*unsafe.Pointer)(parRaw),
		wsPtr,
		wsLen,
	)
	return checkResult(rc, "cheetah_plan_encode")
}

// VerifyBytes verifies intact stripe parity over Go [][]byte slices, returning (true, nil) when
// valid and (false, nil) when corrupted (C-33).
func (p *Plan) VerifyBytes(data [][]byte, parity [][]byte, scratch *Scratch) (bool, error) {
	if p == nil || p.state == nil {
		return false, fmt.Errorf("plan is nil: %w", ErrInvalidArgument)
	}
	p.state.mu.RLock()
	defer p.state.mu.RUnlock()
	defer runtime.KeepAlive(p.state)
	if p.state.raw == nil {
		return false, fmt.Errorf("plan is closed: %w", ErrInvalidArgument)
	}
	st, isTemp, err := acquireScratch(scratch)
	if err != nil {
		return false, err
	}
	defer releaseScratch(st, isTemp)
	defer runtime.KeepAlive(scratch)

	k, r := int(p.state.k), int(p.state.r)
	if len(data) != k || len(parity) != r {
		return false, fmt.Errorf("counts (%d,%d) != (%d,%d): %w", len(data), len(parity), k, r, ErrInvalidCounts)
	}
	shardBytes := len(data[0])
	if err := p.validatePlanShardBytesLocked(shardBytes); err != nil {
		return false, err
	}
	for i, s := range data {
		if len(s) != shardBytes {
			return false, fmt.Errorf("data[%d] len %d != %d: %w", i, len(s), shardBytes, ErrInvalidSize)
		}
	}
	if r == 0 {
		return false, ErrUnsupported
	}

	reqWs, err := p.scratchBytesWithLocked(st, shardBytes, OpVerify, 0)
	if err != nil {
		return false, err
	}
	wsPtr, wsLen, err := st.ensureWsLocked(reqWs)
	if err != nil {
		return false, err
	}
	origPtrs, origRaw, err := st.ensurePtrsALocked(k)
	if err != nil {
		return false, err
	}
	parPtrs, parRaw, err := st.ensurePtrsBLocked(r)
	if err != nil {
		return false, err
	}

	defer func() {
		clear(origPtrs)
		clear(parPtrs)
		st.pin.Unpin()
	}()

	for i, s := range data {
		origPtrs[i] = pinByteSlice(&st.pin, s)
	}
	for j, s := range parity {
		if len(s) != shardBytes {
			return false, fmt.Errorf("parity[%d] len %d != %d: %w", j, len(s), shardBytes, ErrInvalidSize)
		}
		parPtrs[j] = pinByteSlice(&st.pin, s)
	}

	sc, err := st.ensureScalarsLocked()
	if err != nil {
		return false, err
	}
	sc.valid = 0
	rc := C.cheetah_plan_verify(
		p.state.raw,
		C.size_t(shardBytes),
		(*unsafe.Pointer)(origRaw),
		(*unsafe.Pointer)(parRaw),
		&sc.valid,
		wsPtr,
		wsLen,
	)
	if err := checkResult(rc, "cheetah_plan_verify"); err != nil {
		return false, err
	}
	return sc.valid != 0, nil
}

// RecoverBytes performs unified erasure recovery over shards[0..K+R] and erased[0..K+R] (true = erased).
func (p *Plan) RecoverBytes(shards [][]byte, erased []bool, flags RecoverFlags, scratch *Scratch) error {
	if p == nil || p.state == nil {
		return fmt.Errorf("plan is nil: %w", ErrInvalidArgument)
	}
	p.state.mu.RLock()
	defer p.state.mu.RUnlock()
	defer runtime.KeepAlive(p.state)
	if p.state.raw == nil {
		return fmt.Errorf("plan is closed: %w", ErrInvalidArgument)
	}
	st, isTemp, err := acquireScratch(scratch)
	if err != nil {
		return err
	}
	defer releaseScratch(st, isTemp)
	defer runtime.KeepAlive(scratch)

	k, r := int(p.state.k), int(p.state.r)
	n := k + r
	if len(shards) != n || len(erased) != n {
		return fmt.Errorf("shards/erased len != %d: %w", n, ErrInvalidCounts)
	}
	if (flags &^ (RecoverAll | RecoverFlagPrevalidated)) != 0 {
		return fmt.Errorf("invalid recover flags 0x%x: %w", uint32(flags), ErrInvalidArgument)
	}

	// Unified C-5 preflight order:
	// (1) Validate present shard lengths against each other.
	shardBytes := -1
	missing := 0
	for i := 0; i < n; i++ {
		if erased[i] {
			missing++
		} else {
			sl := len(shards[i])
			if err := p.validatePlanShardBytesLocked(sl); err != nil {
				return err
			}
			if shardBytes < 0 {
				shardBytes = sl
			} else if sl != shardBytes {
				return fmt.Errorf("shards[%d] len %d != %d: %w", i, sl, shardBytes, ErrInvalidSize)
			}
		}
	}
	// (2) Check missing > R BEFORE destination checks (handles R==0 & all-erased NeedMoreData!).
	if missing > r || shardBytes < 0 {
		return ErrNeedMoreData
	}

	reqWs, err := p.scratchBytesWithLocked(st, shardBytes, OpRecover, 0)
	if err != nil {
		return err
	}
	wsPtr, wsLen, err := st.ensureWsLocked(reqWs)
	if err != nil {
		return err
	}
	shPtrs, shRaw, err := st.ensurePtrsALocked(n)
	if err != nil {
		return err
	}
	erArr, erRaw, err := st.ensureErasedLocked(n)
	if err != nil {
		return err
	}

	defer func() {
		clear(shPtrs)
		st.pin.Unpin()
	}()

	recAll := (flags & RecoverAll) != 0
	for i := 0; i < n; i++ {
		if erased[i] {
			erArr[i] = 1
			if i < k || recAll {
				if len(shards[i]) != shardBytes {
					return fmt.Errorf("erased shards[%d] len %d != %d: %w", i, len(shards[i]), shardBytes, ErrInvalidSize)
				}
				shPtrs[i] = pinByteSlice(&st.pin, shards[i])
			} else {
				shPtrs[i] = nil
			}
		} else {
			erArr[i] = 0
			shPtrs[i] = pinByteSlice(&st.pin, shards[i])
		}
	}

	rc := C.cheetah_plan_recover(
		p.state.raw,
		C.size_t(shardBytes),
		(*unsafe.Pointer)(shRaw),
		erRaw,
		C.uint32_t(flags&^RecoverFlagPrevalidated),
		wsPtr,
		wsLen,
	)
	return checkResult(rc, "cheetah_plan_recover")
}

// LocateBytesInto performs read-only error location over Go [][]byte slices, writing indices into dst.
func (p *Plan) LocateBytesInto(shards [][]byte, erased []bool, dst []uint32, scratch *Scratch) (LocateSummary, error) {
	if p == nil || p.state == nil {
		return LocateSummary{}, fmt.Errorf("plan is nil: %w", ErrInvalidArgument)
	}
	p.state.mu.RLock()
	defer p.state.mu.RUnlock()
	defer runtime.KeepAlive(p.state)
	if p.state.raw == nil {
		return LocateSummary{}, fmt.Errorf("plan is closed: %w", ErrInvalidArgument)
	}
	st, isTemp, err := acquireScratch(scratch)
	if err != nil {
		return LocateSummary{}, err
	}
	defer releaseScratch(st, isTemp)
	defer runtime.KeepAlive(scratch)

	k, r := int(p.state.k), int(p.state.r)
	n := k + r
	if len(shards) != n || (len(erased) != 0 && len(erased) != n) {
		return LocateSummary{}, fmt.Errorf("shards/erased len != %d: %w", n, ErrInvalidCounts)
	}

	// Unified C-5 preflight order:
	shardBytes := -1
	missing := 0
	for i := 0; i < n; i++ {
		if len(erased) > 0 && erased[i] {
			missing++
		} else {
			sl := len(shards[i])
			if err := p.validatePlanShardBytesLocked(sl); err != nil {
				return LocateSummary{}, err
			}
			if shardBytes < 0 {
				shardBytes = sl
			} else if sl != shardBytes {
				return LocateSummary{}, fmt.Errorf("shards[%d] len %d != %d: %w", i, sl, shardBytes, ErrInvalidSize)
			}
		}
	}
	if missing > r {
		return LocateSummary{}, ErrNeedMoreData
	}
	if r == 0 {
		return LocateSummary{}, ErrUnsupported
	}
	if shardBytes < 0 {
		return LocateSummary{}, ErrNeedMoreData
	}

	reqWs, err := p.scratchBytesWithLocked(st, shardBytes, OpLocate, 0)
	if err != nil {
		return LocateSummary{}, err
	}
	wsPtr, wsLen, err := st.ensureWsLocked(reqWs)
	if err != nil {
		return LocateSummary{}, err
	}
	shPtrs, shRaw, err := st.ensurePtrsALocked(n)
	if err != nil {
		return LocateSummary{}, err
	}
	erArr, erRaw, err := st.ensureErasedLocked(n)
	if err != nil {
		return LocateSummary{}, err
	}
	maxLoc := len(dst)
	if maxLoc > r {
		maxLoc = r
	}
	cIdx, cIdxRaw, err := st.ensureErrIdxLocked(maxLoc)
	if err != nil {
		return LocateSummary{}, err
	}

	defer func() {
		clear(shPtrs)
		st.pin.Unpin()
	}()

	for i := 0; i < n; i++ {
		if len(erased) > 0 && erased[i] {
			erArr[i] = 1
			shPtrs[i] = nil
		} else {
			erArr[i] = 0
			shPtrs[i] = pinByteSlice(&st.pin, shards[i])
		}
	}

	sc, err := st.ensureScalarsLocked()
	if err != nil {
		return LocateSummary{}, err
	}
	sc.report = C.CheetahErrorReport{error_indices: cIdxRaw, max_locations: C.uint32_t(maxLoc)}
	var erArg *C.uint8_t
	if len(erased) > 0 {
		erArg = erRaw
	}
	rc := C.cheetah_plan_locate(
		p.state.raw,
		C.size_t(shardBytes),
		(*unsafe.Pointer)(shRaw),
		erArg,
		&sc.report,
		wsPtr,
		wsLen,
	)
	if err := checkResult(rc, "cheetah_plan_locate"); err != nil {
		return LocateSummary{}, err
	}
	written := int(sc.report.num_errors)
	if written > maxLoc {
		written = maxLoc
	}
	for i := 0; i < written; i++ {
		dst[i] = uint32(cIdx[i])
	}
	return LocateSummary{
		Written:     written,
		NumErrors:   uint32(sc.report.num_errors),
		NumErasures: uint32(sc.report.num_erasures),
		Truncated:   (sc.report.flags_out & C.CHEETAH_REPORT_TRUNCATED) != 0,
	}, nil
}

// LocateBytes performs read-only error location over Go [][]byte slices.
//
// Warning: When scratch != nil, LocateReport.ErrorIndices aliases scratch's internal buffer and is
// overwritten by subsequent Locate*/Correct* calls on the same Scratch.
func (p *Plan) LocateBytes(shards [][]byte, erased []bool, scratch *Scratch) (LocateReport, error) {
	if p == nil || p.state == nil {
		return LocateReport{}, fmt.Errorf("plan is nil: %w", ErrInvalidArgument)
	}
	r := int(p.state.r)
	if scratch != nil && scratch.state != nil {
		scratch.state.mu.Lock()
		if !scratch.state.closed && r > 0 {
			_, _, _ = scratch.state.ensureErrIdxLocked(r)
		}
		var dst []uint32
		if !scratch.state.closed && len(scratch.state.goErrIdx) >= r {
			dst = scratch.state.goErrIdx[:r]
		}
		scratch.state.mu.Unlock()
		if dst != nil || r == 0 {
			sum, err := p.LocateBytesInto(shards, erased, dst, scratch)
			if err != nil {
				return LocateReport{}, err
			}
			var sliceOut []uint32
			if sum.Written > 0 {
				sliceOut = dst[:sum.Written]
			}
			return LocateReport{
				ErrorIndices: sliceOut,
				NumErrors:    sum.NumErrors,
				NumErasures:  sum.NumErasures,
				Truncated:    sum.Truncated,
			}, nil
		}
	}
	var dst []uint32
	if r > 0 {
		dst = make([]uint32, r)
	}
	sum, err := p.LocateBytesInto(shards, erased, dst, scratch)
	if err != nil {
		return LocateReport{}, err
	}
	return LocateReport{
		ErrorIndices: dst[:sum.Written],
		NumErrors:    sum.NumErrors,
		NumErasures:  sum.NumErasures,
		Truncated:    sum.Truncated,
	}, nil
}

// CorrectBytes performs joint errors-and-erasures correction over Go [][]byte slices.
//
// Warning: When scratch != nil, LocateReport.ErrorIndices aliases scratch's internal buffer and is
// overwritten by subsequent Locate*/Correct* calls on the same Scratch.
func (p *Plan) CorrectBytes(shards [][]byte, erased []bool, flags CorrectFlags, scratch *Scratch) (LocateReport, error) {
	if p == nil || p.state == nil {
		return LocateReport{}, fmt.Errorf("plan is nil: %w", ErrInvalidArgument)
	}
	p.state.mu.RLock()
	defer p.state.mu.RUnlock()
	defer runtime.KeepAlive(p.state)
	if p.state.raw == nil {
		return LocateReport{}, fmt.Errorf("plan is closed: %w", ErrInvalidArgument)
	}
	st, isTemp, err := acquireScratch(scratch)
	if err != nil {
		return LocateReport{}, err
	}
	defer releaseScratch(st, isTemp)
	defer runtime.KeepAlive(scratch)

	k, r := int(p.state.k), int(p.state.r)
	n := k + r
	if len(shards) != n || (len(erased) != 0 && len(erased) != n) {
		return LocateReport{}, fmt.Errorf("shards/erased len != %d: %w", n, ErrInvalidCounts)
	}

	// Mirror native C cheetah_plan_correct C-5 precedence:
	// (1) Validate present shard sizes/granularity BEFORE flags!
	shardBytes := -1
	missing := 0
	for i := 0; i < n; i++ {
		if len(erased) > 0 && erased[i] {
			missing++
		} else {
			sl := len(shards[i])
			if err := p.validatePlanShardBytesLocked(sl); err != nil {
				return LocateReport{}, err
			}
			if shardBytes < 0 {
				shardBytes = sl
			} else if sl != shardBytes {
				return LocateReport{}, fmt.Errorf("shards[%d] len %d != %d: %w", i, sl, shardBytes, ErrInvalidSize)
			}
		}
	}
	allowed := CorrectAll | CorrectCollaborativeIRS | CorrectFlagPrevalidated
	if (flags &^ allowed) != 0 {
		return LocateReport{}, fmt.Errorf("invalid correct flags 0x%x: %w", uint32(flags), ErrInvalidArgument)
	}
	if missing > r {
		return LocateReport{}, ErrNeedMoreData
	}
	if r == 0 {
		return LocateReport{}, ErrUnsupported
	}
	if shardBytes < 0 {
		return LocateReport{}, ErrNeedMoreData
	}
	var tempOut []uint32
	if isTemp && r > 0 {
		tempOut = make([]uint32, r)
	}

	reqWs, err := p.scratchBytesWithLocked(st, shardBytes, OpCorrect, 0)
	if err != nil {
		return LocateReport{}, err
	}
	wsPtr, wsLen, err := st.ensureWsLocked(reqWs)
	if err != nil {
		return LocateReport{}, err
	}
	shPtrs, shRaw, err := st.ensurePtrsALocked(n)
	if err != nil {
		return LocateReport{}, err
	}
	erArr, erRaw, err := st.ensureErasedLocked(n)
	if err != nil {
		return LocateReport{}, err
	}
	cIdx, cIdxRaw, err := st.ensureErrIdxLocked(r)
	if err != nil {
		return LocateReport{}, err
	}

	defer func() {
		clear(shPtrs)
		st.pin.Unpin()
	}()

	corrAll := (flags & CorrectAll) != 0
	for i := 0; i < n; i++ {
		if len(erased) > 0 && erased[i] {
			erArr[i] = 1
			if i < k || corrAll {
				if len(shards[i]) != shardBytes {
					return LocateReport{}, fmt.Errorf("erased shards[%d] len %d != %d: %w", i, len(shards[i]), shardBytes, ErrInvalidSize)
				}
				shPtrs[i] = pinByteSlice(&st.pin, shards[i])
			} else {
				shPtrs[i] = nil
			}
		} else {
			erArr[i] = 0
			shPtrs[i] = pinByteSlice(&st.pin, shards[i])
		}
	}

	sc, err := st.ensureScalarsLocked()
	if err != nil {
		return LocateReport{}, err
	}
	sc.report = C.CheetahErrorReport{error_indices: cIdxRaw, max_locations: C.uint32_t(r)}
	var erArg *C.uint8_t
	if len(erased) > 0 {
		erArg = erRaw
	}
	rc := C.cheetah_plan_correct(
		p.state.raw,
		C.size_t(shardBytes),
		(*unsafe.Pointer)(shRaw),
		erArg,
		C.uint32_t(flags&^CorrectFlagPrevalidated),
		&sc.report,
		wsPtr,
		wsLen,
	)
	if err := checkResult(rc, "cheetah_plan_correct"); err != nil {
		return LocateReport{}, err
	}
	written := int(sc.report.num_errors)
	if written > r {
		written = r
	}
	var outSlice []uint32
	if written > 0 {
		if isTemp {
			outSlice = tempOut[:written]
		} else {
			outSlice = st.goErrIdx[:written]
		}
		for i := 0; i < written; i++ {
			outSlice[i] = uint32(cIdx[i])
		}
	}
	return LocateReport{
		ErrorIndices: outSlice,
		NumErrors:    uint32(sc.report.num_errors),
		NumErasures:  uint32(sc.report.num_erasures),
		Truncated:    (sc.report.flags_out & C.CHEETAH_REPORT_TRUNCATED) != 0,
	}, nil
}

// UpdateParityBytes performs unified incremental parity updates over Go [][]byte slices (C-27).
func (p *Plan) UpdateParityBytes(updates []ParityUpdate, parity [][]byte, scratch *Scratch) error {
	if p == nil || p.state == nil {
		return fmt.Errorf("plan is nil: %w", ErrInvalidArgument)
	}
	p.state.mu.RLock()
	defer p.state.mu.RUnlock()
	defer runtime.KeepAlive(p.state)
	if p.state.raw == nil {
		return fmt.Errorf("plan is closed: %w", ErrInvalidArgument)
	}
	st, isTemp, err := acquireScratch(scratch)
	if err != nil {
		return err
	}
	defer releaseScratch(st, isTemp)
	defer runtime.KeepAlive(scratch)

	k, r := int(p.state.k), int(p.state.r)
	if len(parity) != r {
		return fmt.Errorf("parity count %d != %d: %w", len(parity), r, ErrInvalidCounts)
	}

	// Mirror native C cheetah_plan_update_parity C-5 precedence: shardBytes BEFORE len(updates) > k.
	var shardBytes int
	switch {
	case len(updates) > 0:
		shardBytes = len(updates[0].NewData)
	case len(parity) > 0:
		shardBytes = len(parity[0])
	default:
		return nil
	}
	if err := p.validatePlanShardBytesLocked(shardBytes); err != nil {
		return err
	}
	for i, u := range updates {
		if len(u.NewData) != shardBytes {
			return fmt.Errorf("update[%d] NewData len %d != %d: %w", i, len(u.NewData), shardBytes, ErrInvalidSize)
		}
		if u.OldData != nil && len(u.OldData) != shardBytes {
			return fmt.Errorf("update[%d] OldData len %d != %d: %w", i, len(u.OldData), shardBytes, ErrInvalidSize)
		}
	}
	for j, s := range parity {
		if len(s) != shardBytes {
			return fmt.Errorf("parity[%d] len %d != %d: %w", j, len(s), shardBytes, ErrInvalidSize)
		}
	}
	if len(updates) > k {
		return fmt.Errorf("updates count %d > %d: %w", len(updates), k, ErrInvalidArgument)
	}

	reqWs, err := p.scratchBytesWithLocked(st, shardBytes, OpUpdate, uint32(len(updates)))
	if err != nil {
		return err
	}
	wsPtr, wsLen, err := st.ensureWsLocked(reqWs)
	if err != nil {
		return err
	}
	parPtrs, parRaw, err := st.ensurePtrsBLocked(r)
	if err != nil {
		return err
	}
	cUpds, cUpdsRaw, err := st.ensureUpdatesLocked(len(updates))
	if err != nil {
		return err
	}

	defer func() {
		clear(parPtrs)
		clear(cUpds)
		st.pin.Unpin()
	}()

	for i, u := range updates {
		if u.OriginalIndex >= p.state.k {
			return fmt.Errorf("update[%d] index %d >= %d: %w", i, u.OriginalIndex, k, ErrInvalidArgument)
		}
		var oldPtr unsafe.Pointer
		if u.OldData != nil {
			oldPtr = pinByteSlice(&st.pin, u.OldData)
		}
		newPtr := pinByteSlice(&st.pin, u.NewData)
		cUpds[i] = C.CheetahParityUpdate{
			old_data:       oldPtr,
			new_data:       newPtr,
			original_index: C.uint32_t(u.OriginalIndex),
		}
	}
	for j, s := range parity {
		parPtrs[j] = pinByteSlice(&st.pin, s)
	}

	rc := C.cheetah_plan_update_parity(
		p.state.raw,
		C.size_t(shardBytes),
		cUpdsRaw,
		C.uint32_t(len(updates)),
		(*unsafe.Pointer)(parRaw),
		wsPtr,
		wsLen,
	)
	return checkResult(rc, "cheetah_plan_update_parity")
}


// WitnessGenerateBytes computes 128-bit domain-separated sub-block witness tags over Go [][]byte slices.
func (p *Plan) WitnessGenerateBytes(stripeID uint64, blockBytes int, shards [][]byte, outTags []Witness128, scratch *Scratch) error {
	if p == nil || p.state == nil {
		return fmt.Errorf("plan is nil: %w", ErrInvalidArgument)
	}
	p.state.mu.RLock()
	defer p.state.mu.RUnlock()
	defer runtime.KeepAlive(p.state)
	if p.state.raw == nil {
		return fmt.Errorf("plan is closed: %w", ErrInvalidArgument)
	}
	st, isTemp, err := acquireScratch(scratch)
	if err != nil {
		return err
	}
	defer releaseScratch(st, isTemp)
	defer runtime.KeepAlive(scratch)

	n := int(p.state.k + p.state.r)
	if len(shards) != n {
		return fmt.Errorf("shards len %d != %d: %w", len(shards), n, ErrInvalidCounts)
	}
	shardBytes := len(shards[0])
	for i := 1; i < n; i++ {
		if len(shards[i]) != shardBytes {
			return fmt.Errorf("shards[%d] len %d != %d: %w", i, len(shards[i]), shardBytes, ErrInvalidSize)
		}
	}
	totalTags, err := p.validateScrubTotalTagsLocked(shardBytes, blockBytes)
	if err != nil {
		return err
	}
	if len(outTags) < totalTags {
		return fmt.Errorf("outTags len %d < %d: %w", len(outTags), totalTags, ErrInvalidSize)
	}
	shPtrs, shRaw, err := st.ensurePtrsALocked(n)
	if err != nil {
		return err
	}
	defer func() {
		clear(shPtrs)
		st.pin.Unpin()
	}()
	for i := 0; i < n; i++ {
		shPtrs[i] = pinByteSlice(&st.pin, shards[i])
	}
	tagPtr := (*C.CheetahWitness128)(unsafe.Pointer(unsafe.SliceData(outTags)))
	st.pin.Pin(tagPtr)

	rc := C.cheetah_plan_witness_generate(
		p.state.raw,
		C.uint64_t(stripeID),
		C.size_t(shardBytes),
		C.size_t(blockBytes),
		(*unsafe.Pointer)(shRaw),
		tagPtr,
		nil,
		0,
	)
	return checkResult(rc, "cheetah_plan_witness_generate")
}

// ScrubExtentsBytes audits and heals sub-block silent bit-rot over Go [][]byte slices.
func (p *Plan) ScrubExtentsBytes(stripeID uint64, blockBytes int, shards [][]byte, tagsInOut []Witness128, flags ScrubFlags, scratch *Scratch) (ScrubReport, error) {
	if p == nil || p.state == nil {
		return ScrubReport{}, fmt.Errorf("plan is nil: %w", ErrInvalidArgument)
	}
	p.state.mu.RLock()
	defer p.state.mu.RUnlock()
	defer runtime.KeepAlive(p.state)
	if p.state.raw == nil {
		return ScrubReport{}, fmt.Errorf("plan is closed: %w", ErrInvalidArgument)
	}
	st, isTemp, err := acquireScratch(scratch)
	if err != nil {
		return ScrubReport{}, err
	}
	defer releaseScratch(st, isTemp)
	defer runtime.KeepAlive(scratch)

	const allowedScrubFlags = ScrubVerifyOnly | ScrubDataOnly | ScrubAllowUnverifiedRPromotion
	if (flags &^ allowedScrubFlags) != 0 {
		return ScrubReport{}, fmt.Errorf("invalid scrub flags 0x%x: %w", uint32(flags), ErrInvalidArgument)
	}
	n := int(p.state.k + p.state.r)
	if len(shards) != n {
		return ScrubReport{}, fmt.Errorf("shards len %d != %d: %w", len(shards), n, ErrInvalidCounts)
	}
	shardBytes := len(shards[0])
	for i := 1; i < n; i++ {
		if len(shards[i]) != shardBytes {
			return ScrubReport{}, fmt.Errorf("shards[%d] len %d != %d: %w", i, len(shards[i]), shardBytes, ErrInvalidSize)
		}
	}
	totalTags, err := p.validateScrubTotalTagsLocked(shardBytes, blockBytes)
	if err != nil {
		return ScrubReport{}, err
	}
	if tagsInOut != nil && len(tagsInOut) < totalTags {
		return ScrubReport{}, fmt.Errorf("tagsInOut len %d < %d: %w", len(tagsInOut), totalTags, ErrInvalidSize)
	}
	reqWs, err := p.scrubScratchBytesWithLocked(st, shardBytes, blockBytes, flags)
	if err != nil {
		return ScrubReport{}, err
	}
	wsPtr, wsLen, err := st.ensureWsLocked(reqWs)
	if err != nil {
		return ScrubReport{}, err
	}
	shPtrs, shRaw, err := st.ensurePtrsALocked(n)
	if err != nil {
		return ScrubReport{}, err
	}
	sc, err := st.ensureScalarsLocked()
	if err != nil {
		return ScrubReport{}, err
	}
	defer func() {
		clear(shPtrs)
		st.pin.Unpin()
	}()
	for i := 0; i < n; i++ {
		shPtrs[i] = pinByteSlice(&st.pin, shards[i])
	}
	var tagPtr *C.CheetahWitness128
	if tagsInOut != nil {
		tagPtr = (*C.CheetahWitness128)(unsafe.Pointer(unsafe.SliceData(tagsInOut)))
		st.pin.Pin(tagPtr)
	}
	sc.scrub_report = C.CheetahScrubReport{}
	rc := C.cheetah_plan_scrub_extents(
		p.state.raw,
		C.uint64_t(stripeID),
		C.size_t(shardBytes),
		C.size_t(blockBytes),
		(*unsafe.Pointer)(shRaw),
		tagPtr,
		C.uint32_t(flags),
		&sc.scrub_report,
		wsPtr,
		wsLen,
	)
	rep := scrubReportFromC(&sc.scrub_report)
	if err := checkResult(rc, "cheetah_plan_scrub_extents"); err != nil {
		return rep, err
	}
	return rep, nil
}
