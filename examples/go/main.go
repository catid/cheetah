// Self-contained Go cgo example for Cheetah-RS (zero external Go module dependencies).
//
// Build libcheetah.a first (e.g., `cmake -S ../.. -B ../../build -DCMAKE_BUILD_TYPE=Release && cmake --build ../../build --target cheetah -j`),
// then run `go run .` or `go test -v ./...` inside examples/go/.
package main

/*
#cgo CFLAGS: -I${SRCDIR}/../../include
#cgo linux LDFLAGS: -L${SRCDIR}/../../build -lcheetah -lstdc++ -lpthread -lm
#cgo darwin LDFLAGS: -L${SRCDIR}/../../build -lcheetah -lc++ -lpthread
#cgo windows LDFLAGS: -L${SRCDIR}/../../build -lcheetah -lstdc++

#include "cheetah.h"
#include <stdlib.h>
*/
import "C"

import (
	"bytes"
	"fmt"
	"unsafe"
)

type alignedBuf struct {
	ptr unsafe.Pointer
	n   int
}

func newAlignedBuf(n int) *alignedBuf {
	if n == 0 {
		return &alignedBuf{}
	}
	p := C.cheetah_alloc_aligned(C.size_t(n))
	if p == nil {
		panic(fmt.Sprintf("cheetah_alloc_aligned(%d) failed", n))
	}
	if uintptr(p)%64 != 0 {
		C.cheetah_free_aligned(p)
		panic("buffer not 64-byte aligned")
	}
	b := unsafe.Slice((*byte)(p), n)
	clear(b)
	return &alignedBuf{ptr: p, n: n}
}

func (a *alignedBuf) bytes() []byte {
	if a.n == 0 || a.ptr == nil {
		return nil
	}
	return unsafe.Slice((*byte)(a.ptr), a.n)
}

func (a *alignedBuf) free() {
	if a.ptr != nil {
		C.cheetah_free_aligned(a.ptr)
		a.ptr = nil
		a.n = 0
	}
}

func checkResult(rc C.CheetahResult, op string) error {
	if rc != C.CHEETAH_SUCCESS {
		return fmt.Errorf("%s failed: %s (%d)", op, C.GoString(C.cheetah_result_string(rc)), int(rc))
	}
	return nil
}

func allocPtrArray(n int) ([]unsafe.Pointer, unsafe.Pointer) {
	raw := C.calloc(C.size_t(n), C.size_t(unsafe.Sizeof(unsafe.Pointer(nil))))
	if raw == nil {
		panic("calloc failed")
	}
	return unsafe.Slice((*unsafe.Pointer)(raw), n), raw
}

func runDemo() error {
	if err := checkResult(C.cheetah_init(), "cheetah_init"); err != nil {
		return err
	}
	det := C.cheetah_detected_isa()
	fmt.Printf("Cheetah-RS Go cgo example (detected ISA: %s)\n", C.GoString(C.cheetah_isa_name(det)))

	const (
		k          = 16
		r          = 6
		shardBytes = 4096
	)

	opts := C.cheetah_options_default()
	var plan *C.CheetahPlan
	if err := checkResult(C.cheetah_plan_create(C.uint32_t(k), C.uint32_t(r), C.size_t(shardBytes), &opts, &plan), "cheetah_plan_create"); err != nil {
		return err
	}
	defer C.cheetah_plan_destroy(plan)

	fmt.Printf("Plan: %d+%d x %dB -> engine=%s (%s), isa=%s\n",
		k, r, shardBytes,
		C.GoString(C.cheetah_engine_name(C.cheetah_plan_engine(plan))),
		C.GoString(C.cheetah_plan_engine_detail(plan)),
		C.GoString(C.cheetah_isa_name(C.cheetah_plan_isa(plan))),
	)

	wsNeed := int(C.cheetah_plan_workspace_bytes(plan, C.size_t(shardBytes)))
	if v := int(C.cheetah_plan_verify_workspace_bytes(plan, C.size_t(shardBytes))); v > wsNeed {
		wsNeed = v
	}
	if c := int(C.cheetah_plan_correct_workspace_bytes(plan, C.size_t(shardBytes))); c > wsNeed {
		wsNeed = c
	}
	ws := newAlignedBuf(wsNeed)
	defer ws.free()

	orig := make([]*alignedBuf, k)
	origSnap := make([][]byte, k)
	for i := 0; i < k; i++ {
		orig[i] = newAlignedBuf(shardBytes)
		defer orig[i].free()
		s := orig[i].bytes()
		for j := range s {
			s[j] = byte((i*37 + j*13 + 7) & 0xFF)
		}
		origSnap[i] = append([]byte(nil), s...)
	}

	parity := make([]*alignedBuf, r)
	for i := 0; i < r; i++ {
		parity[i] = newAlignedBuf(shardBytes)
		defer parity[i].free()
	}

	origPtrs, origPtrsRaw := allocPtrArray(k)
	defer C.free(origPtrsRaw)
	parPtrs, parPtrsRaw := allocPtrArray(r)
	defer C.free(parPtrsRaw)
	for i := 0; i < k; i++ {
		origPtrs[i] = orig[i].ptr
	}
	for i := 0; i < r; i++ {
		parPtrs[i] = parity[i].ptr
	}

	// 1. Encode
	if err := checkResult(C.cheetah_plan_encode(
		plan, C.size_t(shardBytes),
		(*unsafe.Pointer)(origPtrsRaw),
		(*unsafe.Pointer)(parPtrsRaw),
		ws.ptr, C.size_t(ws.n),
	), "cheetah_plan_encode"); err != nil {
		return err
	}

	parSnap := make([][]byte, r)
	for i := 0; i < r; i++ {
		parSnap[i] = append([]byte(nil), parity[i].bytes()...)
	}

	// 2. Verify intact stripe
	if err := checkResult(C.cheetah_plan_verify(
		plan, C.size_t(shardBytes),
		(*unsafe.Pointer)(origPtrsRaw),
		(*unsafe.Pointer)(parPtrsRaw),
		ws.ptr, C.size_t(ws.n),
	), "cheetah_plan_verify"); err != nil {
		return err
	}
	fmt.Println("[PASS] encode + verify intact stripe")

	// 3. Erasure decode (lose 3 data shards: 0, 5, 15)
	erased := []int{0, 5, 15}
	decOrig, decOrigRaw := allocPtrArray(k)
	defer C.free(decOrigRaw)
	copy(decOrig, origPtrs)
	recOrig, recOrigRaw := allocPtrArray(k)
	defer C.free(recOrigRaw)
	recBufs := make([]*alignedBuf, len(erased))
	for s, idx := range erased {
		recBufs[s] = newAlignedBuf(shardBytes)
		defer recBufs[s].free()
		decOrig[idx] = nil
		recOrig[idx] = recBufs[s].ptr
	}

	if err := checkResult(C.cheetah_plan_decode_ex(
		plan, C.size_t(shardBytes),
		(*unsafe.Pointer)(decOrigRaw),
		(*unsafe.Pointer)(parPtrsRaw),
		(*unsafe.Pointer)(recOrigRaw),
		nil,
		C.uint32_t(C.CHEETAH_DECODE_DATA_ONLY),
		ws.ptr, C.size_t(ws.n),
	), "cheetah_plan_decode_ex"); err != nil {
		return err
	}
	for s, idx := range erased {
		if !bytes.Equal(recBufs[s].bytes(), origSnap[idx]) {
			return fmt.Errorf("decoded shard %d mismatch", idx)
		}
	}
	fmt.Printf("[PASS] erasure decode recovered %d lost data shards bit-exact\n", len(erased))

	// 4. Silent corruption + erasure self-healing (2 errors + 2 erasures: 2*2 + 2 = 6 <= R)
	orig[2].bytes()[100] ^= 0xA5
	parity[1].bytes()[2048] ^= 0x5A

	vrc := C.cheetah_plan_verify(
		plan, C.size_t(shardBytes),
		(*unsafe.Pointer)(origPtrsRaw),
		(*unsafe.Pointer)(parPtrsRaw),
		ws.ptr, C.size_t(ws.n),
	)
	if vrc != C.CHEETAH_DATA_CORRUPTED {
		return fmt.Errorf("expected CHEETAH_DATA_CORRUPTED, got %d", int(vrc))
	}

	corrOrig, corrOrigRaw := allocPtrArray(k)
	defer C.free(corrOrigRaw)
	copy(corrOrig, origPtrs)
	corrOrig[0] = nil

	corrPar, corrParRaw := allocPtrArray(r)
	defer C.free(corrParRaw)
	copy(corrPar, parPtrs)
	corrPar[0] = nil

	errIdxRaw := C.calloc(C.size_t(r), C.size_t(unsafe.Sizeof(C.uint32_t(0))))
	defer C.free(errIdxRaw)
	errIdx := unsafe.Slice((*C.uint32_t)(errIdxRaw), r)

	rep := C.CheetahErrorReport{
		struct_size:   C.uint32_t(unsafe.Sizeof(C.CheetahErrorReport{})),
		max_locations: C.uint32_t(r),
		error_indices: (*C.uint32_t)(errIdxRaw),
	}
	if err := checkResult(C.cheetah_plan_locate(
		plan, C.size_t(shardBytes),
		(*unsafe.Pointer)(corrOrigRaw),
		(*unsafe.Pointer)(corrParRaw),
		&rep, ws.ptr, C.size_t(ws.n),
	), "cheetah_plan_locate"); err != nil {
		return err
	}
	if rep.num_errors != 2 || rep.num_erasures != 2 || errIdx[0] != 2 || errIdx[1] != k+1 {
		return fmt.Errorf("unexpected locate report: errors=%d erasures=%d idx=[%d,%d]",
			rep.num_errors, rep.num_erasures, errIdx[0], errIdx[1])
	}
	fmt.Printf("[PASS] locate found %d unknown errors [%d, %d] + %d erasures\n",
		rep.num_errors, errIdx[0], errIdx[1], rep.num_erasures)

	recD0 := newAlignedBuf(shardBytes)
	defer recD0.free()
	recP0 := newAlignedBuf(shardBytes)
	defer recP0.free()

	outOrig, outOrigRaw := allocPtrArray(k)
	defer C.free(outOrigRaw)
	outOrig[0] = recD0.ptr
	outPar, outParRaw := allocPtrArray(r)
	defer C.free(outParRaw)
	outPar[0] = recP0.ptr

	if err := checkResult(C.cheetah_plan_correct(
		plan, C.size_t(shardBytes),
		(*unsafe.Pointer)(corrOrigRaw),
		(*unsafe.Pointer)(corrParRaw),
		(*unsafe.Pointer)(outOrigRaw),
		(*unsafe.Pointer)(outParRaw),
		C.uint32_t(C.CHEETAH_CORRECT_ALL),
		&rep, ws.ptr, C.size_t(ws.n),
	), "cheetah_plan_correct"); err != nil {
		return err
	}
	if !bytes.Equal(recD0.bytes(), origSnap[0]) ||
		!bytes.Equal(recP0.bytes(), parSnap[0]) ||
		!bytes.Equal(orig[2].bytes(), origSnap[2]) ||
		!bytes.Equal(parity[1].bytes(), parSnap[1]) {
		return fmt.Errorf("corrected shard data mismatch")
	}
	fmt.Println("[PASS] atomic errors-and-erasures self-healing verified bit-exact!")
	return nil
}

func parseEngineName(name string) (C.CheetahEngine, error) {
	switch name {
	case "AUTO":
		return C.CHEETAH_ENGINE_AUTO, nil
	case "DIRECT":
		return C.CHEETAH_ENGINE_DIRECT, nil
	case "GF256_LCH":
		return C.CHEETAH_ENGINE_GF256_LCH, nil
	case "TOWER_LCH_GF65536", "TOWER_LCH":
		return C.CHEETAH_ENGINE_TOWER_LCH, nil
	default:
		return C.CHEETAH_ENGINE_AUTO, fmt.Errorf("unknown engine name %q", name)
	}
}

func encodeDeterministicVector(engineName string, k, r, shardBytes, seed int) ([]byte, string, error) {
	if err := checkResult(C.cheetah_init(), "cheetah_init"); err != nil {
		return nil, "", err
	}
	eng, err := parseEngineName(engineName)
	if err != nil {
		return nil, "", err
	}
	opts := C.cheetah_options_default()
	opts.engine = eng
	var plan *C.CheetahPlan
	if err := checkResult(C.cheetah_plan_create(C.uint32_t(k), C.uint32_t(r), C.size_t(shardBytes), &opts, &plan), "cheetah_plan_create"); err != nil {
		return nil, "", err
	}
	defer C.cheetah_plan_destroy(plan)
	resolved := C.GoString(C.cheetah_engine_name(C.cheetah_plan_engine(plan)))

	wsNeed := int(C.cheetah_plan_workspace_bytes(plan, C.size_t(shardBytes)))
	ws := newAlignedBuf(wsNeed)
	defer ws.free()

	dataSlab := newAlignedBuf(k * shardBytes)
	defer dataSlab.free()
	dataSlice := dataSlab.bytes()
	origPtrs, origPtrsRaw := allocPtrArray(k)
	defer C.free(origPtrsRaw)
	for i := 0; i < k; i++ {
		off := i * shardBytes
		for j := 0; j < shardBytes; j++ {
			dataSlice[off+j] = byte((i*37 + j*13 + seed) & 0xFF)
		}
		origPtrs[i] = unsafe.Add(dataSlab.ptr, off)
	}

	parSlab := newAlignedBuf(r * shardBytes)
	defer parSlab.free()
	parPtrs, parPtrsRaw := allocPtrArray(r)
	defer C.free(parPtrsRaw)
	for j := 0; j < r; j++ {
		parPtrs[j] = unsafe.Add(parSlab.ptr, j*shardBytes)
	}

	if err := checkResult(C.cheetah_plan_encode(
		plan, C.size_t(shardBytes),
		(*unsafe.Pointer)(origPtrsRaw),
		(*unsafe.Pointer)(parPtrsRaw),
		ws.ptr, C.size_t(ws.n),
	), "cheetah_plan_encode"); err != nil {
		return nil, "", err
	}
	out := append([]byte(nil), parSlab.bytes()...)
	return out, resolved, nil
}

func main() {
	if err := runDemo(); err != nil {
		panic(err)
	}
}
