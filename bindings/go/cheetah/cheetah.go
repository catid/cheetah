// Package cheetah provides safe, zero-dependency Go bindings for the
// Cheetah-RS C11 Reed-Solomon erasure coding ABI (include/cheetah.h).
//
// All shard and workspace buffers are 64-byte aligned C-allocated blocks owned
// by AlignedBuf, keeping all cgo pointer-array calls strictly compliant with
// GOEXPERIMENT=cgocheck2. A single *Plan is safe for concurrent use across
// goroutines when each call uses disjoint workspaces and writable buffers.
package cheetah

/*
#include "cheetah.h"
#include <stdlib.h>
*/
import "C"

import (
	"errors"
	"fmt"
	"runtime"
	"sort"
	"sync"
	"unsafe"
)

const (
	// Alignment is the required byte alignment for AlignedBuf and caller workspaces (64 B).
	Alignment = 64
	// Granularity is the legacy v1.0 64 B constant; for per-plan 1/2/4 B shard quantum use Plan.Granularity().
	Granularity = 64
	// MaxShards is the maximum total shard count (K + R <= 16,777,216).
	MaxShards = 16777216

	maxInt   = int(^uint(0) >> 1)
	maxSizeT = ^C.size_t(0)
)

// Result mirrors CheetahResult from include/cheetah.h.
type Result int32

const (
	ResultSuccess             Result = C.CHEETAH_SUCCESS
	ResultNeedMoreData        Result = C.CHEETAH_NEED_MORE_DATA
	ResultInvalidArgument     Result = C.CHEETAH_INVALID_ARGUMENT
	ResultInvalidCounts       Result = C.CHEETAH_INVALID_COUNTS
	ResultInvalidSize         Result = C.CHEETAH_INVALID_SIZE
	ResultBadAlignment        Result = C.CHEETAH_BAD_ALIGNMENT
	ResultWorkspaceTooSmall   Result = C.CHEETAH_WORKSPACE_TOO_SMALL
	ResultUnsupported         Result = C.CHEETAH_UNSUPPORTED
	ResultPlatformUnsupported Result = C.CHEETAH_PLATFORM_UNSUPPORTED
	ResultNotInitialized      Result = C.CHEETAH_NOT_INITIALIZED
	ResultOutOfMemory         Result = C.CHEETAH_OUT_OF_MEMORY
	ResultInternalError       Result = C.CHEETAH_INTERNAL_ERROR
	ResultDataCorrupted       Result = C.CHEETAH_DATA_CORRUPTED
	ResultUncorrectable       Result = C.CHEETAH_UNCORRECTABLE
)

// Sentinel errors matched via errors.Is against *CheetahError.
var (
	ErrNeedMoreData        = errors.New("CHEETAH_NEED_MORE_DATA")
	ErrInvalidArgument     = errors.New("CHEETAH_INVALID_ARGUMENT")
	ErrInvalidCounts       = errors.New("CHEETAH_INVALID_COUNTS")
	ErrInvalidSize         = errors.New("CHEETAH_INVALID_SIZE")
	ErrBadAlignment        = errors.New("CHEETAH_BAD_ALIGNMENT")
	ErrWorkspaceTooSmall   = errors.New("CHEETAH_WORKSPACE_TOO_SMALL")
	ErrUnsupported         = errors.New("CHEETAH_UNSUPPORTED")
	ErrPlatformUnsupported = errors.New("CHEETAH_PLATFORM_UNSUPPORTED")
	ErrNotInitialized      = errors.New("CHEETAH_NOT_INITIALIZED")
	ErrOutOfMemory         = errors.New("CHEETAH_OUT_OF_MEMORY")
	ErrInternalError       = errors.New("CHEETAH_INTERNAL_ERROR")
	ErrDataCorrupted       = errors.New("CHEETAH_DATA_CORRUPTED")
	ErrUncorrectable       = errors.New("CHEETAH_UNCORRECTABLE")
)

func sentinelForResult(rc Result) error {
	switch rc {
	case ResultNeedMoreData:
		return ErrNeedMoreData
	case ResultInvalidArgument:
		return ErrInvalidArgument
	case ResultInvalidCounts:
		return ErrInvalidCounts
	case ResultInvalidSize:
		return ErrInvalidSize
	case ResultBadAlignment:
		return ErrBadAlignment
	case ResultWorkspaceTooSmall:
		return ErrWorkspaceTooSmall
	case ResultUnsupported:
		return ErrUnsupported
	case ResultPlatformUnsupported:
		return ErrPlatformUnsupported
	case ResultNotInitialized:
		return ErrNotInitialized
	case ResultOutOfMemory:
		return ErrOutOfMemory
	case ResultInternalError:
		return ErrInternalError
	case ResultDataCorrupted:
		return ErrDataCorrupted
	case ResultUncorrectable:
		return ErrUncorrectable
	default:
		return nil
	}
}

// CheetahError wraps a non-zero CheetahResult code with operation context.
type CheetahError struct {
	Code Result
	Op   string
}

func (e *CheetahError) Error() string {
	return fmt.Sprintf("%s failed: %s (%d)", e.Op, ResultString(e.Code), int32(e.Code))
}

// Unwrap returns the sentinel error corresponding to e.Code.
func (e *CheetahError) Unwrap() error {
	return sentinelForResult(e.Code)
}

func checkResult(rc C.CheetahResult, op string) error {
	r := Result(rc)
	if r == ResultSuccess {
		return nil
	}
	return &CheetahError{Code: r, Op: op}
}

// Engine mirrors CheetahEngine from include/cheetah.h.
type Engine uint32

const (
	EngineAuto     Engine = C.CHEETAH_ENGINE_AUTO
	EngineDirect   Engine = C.CHEETAH_ENGINE_DIRECT
	EngineGF256LCH Engine = C.CHEETAH_ENGINE_GF256_LCH
	EngineTowerLCH Engine = C.CHEETAH_ENGINE_TOWER_LCH
)

func (e Engine) String() string {
	return EngineName(e)
}

// ParseEngineName parses canonical wire/config engine names.
func ParseEngineName(name string) (Engine, error) {
	switch name {
	case "AUTO":
		return EngineAuto, nil
	case "DIRECT":
		return EngineDirect, nil
	case "GF256_LCH":
		return EngineGF256LCH, nil
	case "TOWER_LCH", "TOWER_LCH_GF65536":
		return EngineTowerLCH, nil
	default:
		return EngineAuto, fmt.Errorf("unknown engine name %q: %w", name, ErrInvalidArgument)
	}
}

// CpuIsa mirrors CheetahCpuIsa from include/cheetah.h.
type CpuIsa uint32

const (
	CpuIsaAuto       CpuIsa = C.CHEETAH_ISA_AUTO
	CpuIsaScalar     CpuIsa = C.CHEETAH_ISA_SCALAR
	CpuIsaSSSE3      CpuIsa = C.CHEETAH_ISA_SSSE3
	CpuIsaAVX2       CpuIsa = C.CHEETAH_ISA_AVX2
	CpuIsaAVX2GFNI   CpuIsa = C.CHEETAH_ISA_AVX2_GFNI
	CpuIsaNEON       CpuIsa = C.CHEETAH_ISA_NEON
	CpuIsaAVX512GFNI CpuIsa = C.CHEETAH_ISA_AVX512_GFNI
	CpuIsaAVX512     CpuIsa = C.CHEETAH_ISA_AVX512
)

func (isa CpuIsa) String() string {
	return ISAName(isa)
}

// DecodeFlags mirrors CHEETAH_DECODE_* flags from include/cheetah.h.
type DecodeFlags uint32

const (
	DecodeDataOnly DecodeFlags = C.CHEETAH_DECODE_DATA_ONLY
	DecodeAll      DecodeFlags = C.CHEETAH_DECODE_ALL
)

// CorrectFlags mirrors CHEETAH_CORRECT_* flags from include/cheetah.h.
type CorrectFlags uint32

const (
	CorrectDataOnly   CorrectFlags = C.CHEETAH_CORRECT_DATA_ONLY
	CorrectAll        CorrectFlags = C.CHEETAH_CORRECT_ALL
	CorrectLocateOnly CorrectFlags = C.CHEETAH_CORRECT_LOCATE_ONLY
)

// Options configures Plan creation.
type Options struct {
	Engine     Engine
	NumThreads uint32
	CpuIsa     CpuIsa
}

// DefaultOptions returns Cheetah's canonical default options (Auto engine, 1 thread, Auto ISA).
func DefaultOptions() Options {
	raw := C.cheetah_options_default()
	return Options{
		Engine:     Engine(raw.engine),
		NumThreads: uint32(raw.num_threads),
		CpuIsa:     CpuIsa(raw.cpu_isa),
	}
}

func (o Options) toC() C.CheetahOptions {
	return C.CheetahOptions{
		struct_size: C.uint32_t(unsafe.Sizeof(C.CheetahOptions{})),
		engine:      C.CheetahEngine(o.Engine),
		num_threads: C.uint32_t(o.NumThreads),
		flags:       0,
		cpu_isa:     C.CheetahCpuIsa(o.CpuIsa),
	}
}

// ErrorReport contains sorted corrupted shard indices and counts from Locate or Correct.
type ErrorReport struct {
	ErrorIndices []uint32
	NumErrors    uint32
	NumErasures  uint32
	Truncated    bool
}

// Init initializes Cheetah-RS runtime CPU feature detection (idempotent and thread-safe).
func Init() error {
	return checkResult(C.cheetah_init(), "cheetah_init")
}

// IsSupported reports whether Cheetah-RS can run on this host CPU.
func IsSupported() bool {
	return C.cheetah_is_supported() != 0
}

// DetectedISA returns the fastest ISA supported on the host CPU (never CpuIsaAuto).
func DetectedISA() CpuIsa {
	return CpuIsa(C.cheetah_detected_isa())
}

// ResultString returns the human-readable C ABI string for a Result code.
func ResultString(rc Result) string {
	return C.GoString(C.cheetah_result_string(C.CheetahResult(rc)))
}

// EngineName returns the human-readable C ABI string for an Engine.
func EngineName(e Engine) string {
	return C.GoString(C.cheetah_engine_name(C.CheetahEngine(e)))
}

// ISAName returns the human-readable C ABI string for a CpuIsa.
func ISAName(isa CpuIsa) string {
	return C.GoString(C.cheetah_isa_name(C.CheetahCpuIsa(isa)))
}

// SupportedISAs probes all compiled & host-supported ISAs in fastest-first order.
func SupportedISAs() ([]CpuIsa, error) {
	if err := Init(); err != nil {
		return nil, err
	}
	candidates := []CpuIsa{
		CpuIsaAVX512GFNI,
		CpuIsaAVX2GFNI,
		CpuIsaAVX512,
		CpuIsaAVX2,
		CpuIsaSSSE3,
		CpuIsaNEON,
		CpuIsaScalar,
	}
	out := make([]CpuIsa, 0, len(candidates))
	for _, isa := range candidates {
		opts := DefaultOptions()
		opts.CpuIsa = isa
		p, err := NewPlan(4, 2, Granularity, &opts)
		if err != nil {
			if errors.Is(err, ErrPlatformUnsupported) {
				continue
			}
			return nil, err
		}
		p.Close()
		out = append(out, isa)
	}
	return out, nil
}

// BUG-25: checked size_t -> int conversion rejecting values exceeding Go's maxInt.
func sizeToInt(sz C.size_t) (int, error) {
	if uint64(sz) > uint64(maxInt) {
		return 0, fmt.Errorf("size %d overflows Go int: %w", uint64(sz), ErrInvalidSize)
	}
	return int(sz), nil
}

// BUG-25: checked non-negative integer product avoiding silent signed wraparound.
func checkedMulInt(a, b int) (int, error) {
	if a < 0 || b < 0 {
		return 0, fmt.Errorf("negative dimension (%d * %d): %w", a, b, ErrInvalidSize)
	}
	if a == 0 || b == 0 {
		return 0, nil
	}
	if a > maxInt/b {
		return 0, fmt.Errorf("product %d * %d overflows Go int: %w", a, b, ErrInvalidSize)
	}
	return a * b, nil
}

func validatePositiveShardBytes(shardBytes int) error {
	if shardBytes <= 0 || shardBytes > maxInt/4 {
		return fmt.Errorf("invalid shardBytes %d: %w", shardBytes, ErrInvalidSize)
	}
	return nil
}

// BUG-25: checked C-heap pointer array allocation returning errors instead of unchecked unsafe.Slice.
func checkedAllocPtrArray(n int) ([]unsafe.Pointer, unsafe.Pointer, error) {
	if n < 0 {
		return nil, nil, fmt.Errorf("negative pointer array length %d: %w", n, ErrInvalidCounts)
	}
	if n == 0 {
		return nil, nil, nil
	}
	elemSize := int(unsafe.Sizeof(unsafe.Pointer(nil)))
	if _, err := checkedMulInt(n, elemSize); err != nil {
		return nil, nil, err
	}
	raw := C.calloc(C.size_t(n), C.size_t(elemSize))
	if raw == nil {
		return nil, nil, fmt.Errorf("calloc(%d pointers): %w", n, ErrOutOfMemory)
	}
	return unsafe.Slice((*unsafe.Pointer)(raw), n), raw, nil
}

// BUG-25: checked C-heap uint32 array allocation guarding n == 0 and OOM.
func checkedAllocUint32Array(n int) ([]C.uint32_t, unsafe.Pointer, error) {
	if n < 0 {
		return nil, nil, fmt.Errorf("negative uint32 array length %d: %w", n, ErrInvalidArgument)
	}
	if n == 0 {
		return nil, nil, nil
	}
	elemSize := int(unsafe.Sizeof(C.uint32_t(0)))
	if _, err := checkedMulInt(n, elemSize); err != nil {
		return nil, nil, err
	}
	raw := C.calloc(C.size_t(n), C.size_t(elemSize))
	if raw == nil {
		return nil, nil, fmt.Errorf("calloc(%d uint32s): %w", n, ErrOutOfMemory)
	}
	return unsafe.Slice((*C.uint32_t)(raw), n), raw, nil
}

// noCopy may be embedded into structs which must not be copied
// after first use (checked statically by `go vet -copylocks`).
type noCopy struct{}

func (*noCopy) Lock()   {}
func (*noCopy) Unlock() {}

type alignedBufState struct {
	mu     sync.RWMutex
	ptr    unsafe.Pointer
	n      int
	closed bool
}

func (st *alignedBufState) finalize() {
	if st == nil {
		return
	}
	st.mu.Lock()
	defer st.mu.Unlock()
	if st.ptr != nil {
		C.cheetah_free_aligned(st.ptr)
		st.ptr = nil
	}
	st.n = 0
	st.closed = true
}

// AlignedBuf owns a 64-byte aligned C-allocated buffer created via cheetah_alloc_aligned.
// Call Close() when finished to release the underlying C allocation.
type AlignedBuf struct {
	_     noCopy
	state *alignedBufState
}

// NewAlignedBuf allocates a zero-initialized 64-byte aligned buffer of n bytes.
func NewAlignedBuf(n int) (*AlignedBuf, error) {
	if n < 0 {
		return nil, fmt.Errorf("negative buffer size %d: %w", n, ErrInvalidSize)
	}
	if n == 0 {
		return &AlignedBuf{state: &alignedBufState{}}, nil
	}
	p := C.cheetah_alloc_aligned(C.size_t(n))
	if p == nil {
		return nil, fmt.Errorf("cheetah_alloc_aligned(%d): %w", n, ErrOutOfMemory)
	}
	if uintptr(p)%Alignment != 0 {
		C.cheetah_free_aligned(p)
		return nil, fmt.Errorf("cheetah_alloc_aligned(%d) misaligned: %w", n, ErrBadAlignment)
	}
	clear(unsafe.Slice((*byte)(p), n))
	st := &alignedBufState{ptr: p, n: n}
	runtime.SetFinalizer(st, (*alignedBufState).finalize)
	return &AlignedBuf{state: st}, nil
}

// NewAlignedBufFromBytes allocates a 64-byte aligned buffer initialized with a copy of src.
func NewAlignedBufFromBytes(src []byte) (*AlignedBuf, error) {
	b, err := NewAlignedBuf(len(src))
	if err != nil {
		return nil, err
	}
	copy(b.Bytes(), src)
	return b, nil
}

// Len returns the buffer size in bytes.
func (a *AlignedBuf) Len() int {
	if a == nil || a.state == nil {
		return 0
	}
	a.state.mu.RLock()
	defer a.state.mu.RUnlock()
	return a.state.n
}

// IsAligned reports whether the buffer meets Cheetah's 64-byte alignment requirement.
func (a *AlignedBuf) IsAligned() bool {
	if a == nil || a.state == nil {
		return true
	}
	a.state.mu.RLock()
	defer a.state.mu.RUnlock()
	if a.state.n == 0 {
		return true
	}
	return a.state.ptr != nil && uintptr(a.state.ptr)%Alignment == 0
}

// Bytes returns a zero-copy slice view over the aligned C buffer (nil when empty or closed).
//
// WARNING: The returned slice aliases C-allocated memory owned by AlignedBuf, not Go GC memory.
// The caller MUST keep the AlignedBuf alive (e.g. via runtime.KeepAlive(a) or WithBytes) for as
// long as the slice is read or written, and MUST NOT use the slice after Close(). Use CloneBytes
// or CopyTo when a Go-heap-managed copy independent of AlignedBuf's lifetime is needed.
func (a *AlignedBuf) Bytes() []byte {
	if a == nil || a.state == nil {
		return nil
	}
	a.state.mu.RLock()
	defer a.state.mu.RUnlock()
	if a.state.n == 0 || a.state.ptr == nil {
		return nil
	}
	return unsafe.Slice((*byte)(a.state.ptr), a.state.n)
}

// Slice returns a zero-copy slice view over the aligned C buffer (alias for Bytes; see Bytes
// lifetime warning).
func (a *AlignedBuf) Slice() []byte {
	return a.Bytes()
}

// CloneBytes returns a newly allocated Go-managed copy of the buffer contents (nil when empty or closed).
func (a *AlignedBuf) CloneBytes() []byte {
	if a == nil || a.state == nil {
		return nil
	}
	a.state.mu.RLock()
	defer a.state.mu.RUnlock()
	if a.state.n == 0 || a.state.ptr == nil {
		return nil
	}
	out := make([]byte, a.state.n)
	copy(out, unsafe.Slice((*byte)(a.state.ptr), a.state.n))
	return out
}

// CopyTo copies up to min(len(dst), a.Len()) bytes into dst while holding a read lock on the
// underlying C allocation, returning the number of bytes copied.
func (a *AlignedBuf) CopyTo(dst []byte) int {
	if a == nil || a.state == nil || len(dst) == 0 {
		return 0
	}
	a.state.mu.RLock()
	defer a.state.mu.RUnlock()
	if a.state.n == 0 || a.state.ptr == nil {
		return 0
	}
	return copy(dst, unsafe.Slice((*byte)(a.state.ptr), a.state.n))
}

// WithBytes invokes fn with a zero-copy slice view while holding a read lock that keeps the
// underlying C allocation alive across fn's execution (passes nil when empty or closed).
// NOTE: Do not re-enter methods on the same *AlignedBuf (Close, Len, Bytes, WithBytes) inside fn;
// RWMutex prohibits upgrading RLock to Lock and blocks nested RLock behind a concurrent Close() waiter.
func (a *AlignedBuf) WithBytes(fn func([]byte)) {
	if fn == nil {
		return
	}
	if a == nil || a.state == nil {
		fn(nil)
		return
	}
	a.state.mu.RLock()
	defer a.state.mu.RUnlock()
	if a.state.n == 0 || a.state.ptr == nil {
		fn(nil)
		return
	}
	fn(unsafe.Slice((*byte)(a.state.ptr), a.state.n))
}

// Close releases the underlying C allocation. Safe to call multiple times, concurrently, or on nil.
func (a *AlignedBuf) Close() {
	if a == nil || a.state == nil {
		return
	}
	a.state.mu.Lock()
	defer a.state.mu.Unlock()
	runtime.SetFinalizer(a.state, nil)
	if a.state.ptr != nil {
		C.cheetah_free_aligned(a.state.ptr)
		a.state.ptr = nil
	}
	a.state.n = 0
	a.state.closed = true
}

// alignedBufGuard holds sorted, deduplicated read locks across all AlignedBuf handles
// participating in a cgo operation so concurrent AlignedBuf.Close() cannot free C memory
// while C/SIMD kernels execute (deadlock-free against repeated handles and AB-BA ordering).
type alignedBufGuard struct {
	states []*alignedBufState
}

func lockAlignedBufs(single *AlignedBuf, lists ...[]*AlignedBuf) alignedBufGuard {
	capHint := 0
	if single != nil && single.state != nil {
		capHint++
	}
	for _, lst := range lists {
		capHint += len(lst)
	}
	if capHint == 0 {
		return alignedBufGuard{}
	}
	states := make([]*alignedBufState, 0, capHint)
	if single != nil && single.state != nil {
		states = append(states, single.state)
	}
	for _, lst := range lists {
		for _, b := range lst {
			if b != nil && b.state != nil {
				states = append(states, b.state)
			}
		}
	}
	if len(states) == 0 {
		return alignedBufGuard{}
	}
	if len(states) > 1 {
		sort.Slice(states, func(i, j int) bool {
			return uintptr(unsafe.Pointer(states[i])) < uintptr(unsafe.Pointer(states[j]))
		})
		w := 1
		for i := 1; i < len(states); i++ {
			if states[i] != states[w-1] {
				states[w] = states[i]
				w++
			}
		}
		states = states[:w]
	}
	for _, st := range states {
		st.mu.RLock()
	}
	return alignedBufGuard{states: states}
}

func (g alignedBufGuard) unlock() {
	for i := len(g.states) - 1; i >= 0; i-- {
		g.states[i].mu.RUnlock()
	}
}

// validateShardLocked must be called while a.state.mu.RLock() is held via lockAlignedBufs.
func (a *AlignedBuf) validateShardLocked(shardBytes int) (unsafe.Pointer, error) {
	if a == nil || a.state == nil || a.state.closed || a.state.ptr == nil {
		return nil, fmt.Errorf("nil or closed shard buffer: %w", ErrInvalidArgument)
	}
	if a.state.n != shardBytes {
		return nil, fmt.Errorf("shard buffer length %d != %d: %w", a.state.n, shardBytes, ErrInvalidSize)
	}
	if uintptr(a.state.ptr)%Alignment != 0 {
		return nil, fmt.Errorf("shard buffer misaligned: %w", ErrBadAlignment)
	}
	return a.state.ptr, nil
}

// validateWorkspaceLocked must be called while ws.state.mu.RLock() is held via lockAlignedBufs.
func validateWorkspaceLocked(ws *AlignedBuf) (unsafe.Pointer, C.size_t, error) {
	if ws == nil || ws.state == nil {
		return nil, 0, nil
	}
	if ws.state.closed {
		return nil, 0, fmt.Errorf("closed workspace buffer: %w", ErrInvalidArgument)
	}
	if ws.state.n == 0 {
		return nil, 0, nil
	}
	if ws.state.ptr == nil {
		return nil, 0, fmt.Errorf("closed workspace buffer: %w", ErrInvalidArgument)
	}
	if uintptr(ws.state.ptr)%Alignment != 0 {
		return nil, 0, fmt.Errorf("workspace buffer misaligned: %w", ErrBadAlignment)
	}
	return ws.state.ptr, C.size_t(ws.state.n), nil
}

type byteSpan struct {
	start    uintptr
	end      uintptr // inclusive last byte
	writable bool
}

func appendSpan(spans []byteSpan, p unsafe.Pointer, n int, writable bool) ([]byteSpan, error) {
	if p == nil || n <= 0 {
		return spans, nil
	}
	start := uintptr(p)
	spanLen := uintptr(n - 1)
	if start > ^uintptr(0)-spanLen {
		return nil, fmt.Errorf("address range overflow: %w", ErrInvalidArgument)
	}
	return append(spans, byteSpan{
		start:    start,
		end:      start + spanLen,
		writable: writable,
	}), nil
}

func checkDisjointSpansEx(spans []byteSpan, rejectPartialRO bool) error {
	if len(spans) < 2 {
		return nil
	}
	sort.Slice(spans, func(i, j int) bool {
		if spans[i].start != spans[j].start {
			return spans[i].start < spans[j].start
		}
		if spans[i].writable != spans[j].writable {
			return spans[i].writable
		}
		return spans[i].end < spans[j].end
	})
	maxAnyEnd := spans[0].end
	hasWritable := spans[0].writable
	var maxWriteEnd uintptr
	if hasWritable {
		maxWriteEnd = spans[0].end
	}
	hasRO := !spans[0].writable
	var prevROStart, prevROEnd, maxROEnd uintptr
	if hasRO {
		prevROStart = spans[0].start
		prevROEnd = spans[0].end
		maxROEnd = spans[0].end
	}
	for _, s := range spans[1:] {
		if s.writable {
			if s.start <= maxAnyEnd {
				return fmt.Errorf("overlapping writable buffer: %w", ErrInvalidArgument)
			}
			hasWritable = true
			maxWriteEnd = s.end
		} else {
			if hasWritable && s.start <= maxWriteEnd {
				return fmt.Errorf("read buffer overlaps writable buffer: %w", ErrInvalidArgument)
			}
			if rejectPartialRO && hasRO {
				if (s.start != prevROStart || s.end != prevROEnd) && s.start <= maxROEnd {
					return fmt.Errorf("surviving shard buffers partially overlap: %w", ErrInvalidArgument)
				}
			}
			prevROStart = s.start
			prevROEnd = s.end
			if !hasRO || s.end > maxROEnd {
				maxROEnd = s.end
			}
			hasRO = true
		}
		if s.end > maxAnyEnd {
			maxAnyEnd = s.end
		}
	}
	return nil
}

func checkDisjointSpans(spans []byteSpan) error {
	return checkDisjointSpansEx(spans, false)
}

type planState struct {
	mu  sync.RWMutex
	raw *C.CheetahPlan
	k   uint32
	r   uint32
	g   int
}

func (s *planState) close() {
	if s == nil {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	runtime.SetFinalizer(s, nil)
	if s.raw != nil {
		C.cheetah_plan_destroy(s.raw)
		s.raw = nil
	}
}

// Plan wraps an opaque C CheetahPlan handle. A Plan is safe for concurrent use
// across goroutines when each caller supplies disjoint workspaces and outputs.
// Always release deterministic native resources with defer plan.Close().
type Plan struct {
	_     noCopy
	state *planState
}

// NewPlan initializes Cheetah if needed and creates a reusable codec plan.
// Pass opts == nil to use DefaultOptions().
func NewPlan(originalCount, recoveryCount uint32, hintShardBytes int, opts *Options) (*Plan, error) {
	if err := Init(); err != nil {
		return nil, err
	}
	if err := validatePositiveShardBytes(hintShardBytes); err != nil {
		return nil, err
	}
	o := DefaultOptions()
	if opts != nil {
		o = *opts
	}
	cOpts := o.toC()
	var raw *C.CheetahPlan
	if err := checkResult(
		C.cheetah_plan_create(
			C.uint32_t(originalCount),
			C.uint32_t(recoveryCount),
			C.size_t(hintShardBytes),
			&cOpts,
			&raw,
		),
		"cheetah_plan_create",
	); err != nil {
		return nil, err
	}
	if raw == nil {
		return nil, &CheetahError{Code: ResultInternalError, Op: "cheetah_plan_create"}
	}
	gran := int(C.cheetah_plan_granularity(raw))
	if gran < 1 {
		gran = 1
	}
	st := &planState{raw: raw, k: originalCount, r: recoveryCount, g: gran}
	runtime.SetFinalizer(st, (*planState).close)
	return &Plan{state: st}, nil
}

// Granularity returns the minimum shard byte-size quantum (1 for GF(2^8) or R==0,
// 2 for GF(2^16), 4 for GF(2^32)). Returns 0 if the plan is nil or closed.
func (p *Plan) Granularity() int {
	if p == nil || p.state == nil {
		return 0
	}
	p.state.mu.RLock()
	defer p.state.mu.RUnlock()
	defer runtime.KeepAlive(p.state)
	if p.state.raw == nil {
		return 0
	}
	return p.state.g
}

// validatePlanShardBytesLocked validates shardBytes while p.state.mu.RLock() is held.
func (p *Plan) validatePlanShardBytesLocked(shardBytes int) error {
	if shardBytes <= 0 || shardBytes > maxInt/4 || (p.state.g > 1 && shardBytes%p.state.g != 0) {
		return fmt.Errorf("invalid shardBytes %d for granularity %d: %w", shardBytes, p.state.g, ErrInvalidSize)
	}
	return nil
}

// UpdateWorkspaceBytes returns the 64-byte aligned workspace bytes required to execute
// numUpdates simultaneous incremental parity updates at shardBytes (guaranteed 0 whenever
// recovery_count <= 64 && numUpdates <= 4 on valid inputs).
func (p *Plan) UpdateWorkspaceBytes(shardBytes int, numUpdates uint32) (int, error) {
	if p == nil || p.state == nil {
		return 0, fmt.Errorf("plan is nil: %w", ErrInvalidArgument)
	}
	p.state.mu.RLock()
	defer p.state.mu.RUnlock()
	defer runtime.KeepAlive(p.state)
	if p.state.raw == nil {
		return 0, fmt.Errorf("plan is closed: %w", ErrInvalidArgument)
	}
	if err := p.validatePlanShardBytesLocked(shardBytes); err != nil {
		return 0, err
	}
	raw := C.cheetah_plan_update_workspace_bytes(p.state.raw, C.size_t(shardBytes), C.uint32_t(numUpdates))
	return sizeToInt(raw)
}

// Close destroys the underlying C plan. Safe to call multiple times or concurrently.
func (p *Plan) Close() {
	if p == nil || p.state == nil {
		return
	}
	p.state.close()
}

// OriginalCount returns the plan's original data shard count (K).
func (p *Plan) OriginalCount() uint32 {
	if p == nil || p.state == nil {
		return 0
	}
	p.state.mu.RLock()
	defer p.state.mu.RUnlock()
	defer runtime.KeepAlive(p.state)
	if p.state.raw == nil {
		return 0
	}
	return uint32(C.cheetah_plan_original_count(p.state.raw))
}

// RecoveryCount returns the plan's recovery parity shard count (R).
func (p *Plan) RecoveryCount() uint32 {
	if p == nil || p.state == nil {
		return 0
	}
	p.state.mu.RLock()
	defer p.state.mu.RUnlock()
	defer runtime.KeepAlive(p.state)
	if p.state.raw == nil {
		return 0
	}
	return uint32(C.cheetah_plan_recovery_count(p.state.raw))
}

// Engine returns the resolved Reed-Solomon engine.
func (p *Plan) Engine() Engine {
	if p == nil || p.state == nil {
		return EngineAuto
	}
	p.state.mu.RLock()
	defer p.state.mu.RUnlock()
	defer runtime.KeepAlive(p.state)
	if p.state.raw == nil {
		return EngineAuto
	}
	return Engine(C.cheetah_plan_engine(p.state.raw))
}

// ISA returns the resolved CPU ISA backend.
func (p *Plan) ISA() CpuIsa {
	if p == nil || p.state == nil {
		return CpuIsaScalar
	}
	p.state.mu.RLock()
	defer p.state.mu.RUnlock()
	defer runtime.KeepAlive(p.state)
	if p.state.raw == nil {
		return CpuIsaScalar
	}
	return CpuIsa(C.cheetah_plan_isa(p.state.raw))
}

// EngineDetail returns the resolved engine/field description string.
func (p *Plan) EngineDetail() string {
	if p == nil || p.state == nil {
		return ""
	}
	p.state.mu.RLock()
	defer p.state.mu.RUnlock()
	defer runtime.KeepAlive(p.state)
	if p.state.raw == nil {
		return ""
	}
	return C.GoString(C.cheetah_plan_engine_detail(p.state.raw))
}

// NumThreads returns the effective worker thread count on the plan.
func (p *Plan) NumThreads() uint32 {
	if p == nil || p.state == nil {
		return 0
	}
	p.state.mu.RLock()
	defer p.state.mu.RUnlock()
	defer runtime.KeepAlive(p.state)
	if p.state.raw == nil {
		return 0
	}
	return uint32(C.cheetah_plan_num_threads(p.state.raw))
}

// WorkspaceBytes returns the minimum workspace size in bytes for Encode/Decode/DecodeAll.
func (p *Plan) WorkspaceBytes(shardBytes int) (int, error) {
	if p == nil || p.state == nil {
		return 0, fmt.Errorf("plan is nil: %w", ErrInvalidArgument)
	}
	if err := validatePositiveShardBytes(shardBytes); err != nil {
		return 0, err
	}
	p.state.mu.RLock()
	defer p.state.mu.RUnlock()
	defer runtime.KeepAlive(p.state)
	if p.state.raw == nil {
		return 0, fmt.Errorf("plan is closed: %w", ErrInvalidArgument)
	}
	if err := p.validatePlanShardBytesLocked(shardBytes); err != nil {
		return 0, err
	}
	raw := C.cheetah_plan_workspace_bytes(p.state.raw, C.size_t(shardBytes))
	if p.state.r > 0 && raw == 0 {
		return 0, fmt.Errorf("workspace sizing failed or overflowed: %w", ErrInvalidSize)
	}
	return sizeToInt(raw)
}

// VerifyWorkspaceBytes returns the minimum workspace size in bytes for Verify.
func (p *Plan) VerifyWorkspaceBytes(shardBytes int) (int, error) {
	if p == nil || p.state == nil {
		return 0, fmt.Errorf("plan is nil: %w", ErrInvalidArgument)
	}
	if err := validatePositiveShardBytes(shardBytes); err != nil {
		return 0, err
	}
	p.state.mu.RLock()
	defer p.state.mu.RUnlock()
	defer runtime.KeepAlive(p.state)
	if p.state.raw == nil {
		return 0, fmt.Errorf("plan is closed: %w", ErrInvalidArgument)
	}
	if err := p.validatePlanShardBytesLocked(shardBytes); err != nil {
		return 0, err
	}
	if p.state.r == 0 {
		return 0, fmt.Errorf("verify requires recovery_count > 0: %w", ErrUnsupported)
	}
	return sizeToInt(C.cheetah_plan_verify_workspace_bytes(p.state.raw, C.size_t(shardBytes)))
}

// CorrectWorkspaceBytes returns the minimum workspace size in bytes for Locate and Correct.
func (p *Plan) CorrectWorkspaceBytes(shardBytes int) (int, error) {
	if p == nil || p.state == nil {
		return 0, fmt.Errorf("plan is nil: %w", ErrInvalidArgument)
	}
	if err := validatePositiveShardBytes(shardBytes); err != nil {
		return 0, err
	}
	p.state.mu.RLock()
	defer p.state.mu.RUnlock()
	defer runtime.KeepAlive(p.state)
	if p.state.raw == nil {
		return 0, fmt.Errorf("plan is closed: %w", ErrInvalidArgument)
	}
	if err := p.validatePlanShardBytesLocked(shardBytes); err != nil {
		return 0, err
	}
	if p.state.r == 0 {
		return 0, fmt.Errorf("locate/correct requires recovery_count > 0: %w", ErrUnsupported)
	}
	raw := C.cheetah_plan_correct_workspace_bytes(p.state.raw, C.size_t(shardBytes))
	if raw == 0 {
		return 0, fmt.Errorf("correct workspace sizing failed or overflowed: %w", ErrInvalidSize)
	}
	return sizeToInt(raw)
}

// Encode computes R recovery parity shards from K original data shards.
func (p *Plan) Encode(shardBytes int, originals []*AlignedBuf, recovery []*AlignedBuf, workspace *AlignedBuf) error {
	if p == nil || p.state == nil {
		return fmt.Errorf("plan is nil: %w", ErrInvalidArgument)
	}
	if err := validatePositiveShardBytes(shardBytes); err != nil {
		return err
	}
	p.state.mu.RLock()
	defer p.state.mu.RUnlock()
	defer runtime.KeepAlive(p.state)
	if p.state.raw == nil {
		return fmt.Errorf("plan is closed: %w", ErrInvalidArgument)
	}
	if err := p.validatePlanShardBytesLocked(shardBytes); err != nil {
		return err
	}
	if len(originals) != int(p.state.k) || len(recovery) != int(p.state.r) {
		return fmt.Errorf("shard slice counts (%d,%d) != (%d,%d): %w", len(originals), len(recovery), p.state.k, p.state.r, ErrInvalidCounts)
	}
	bufGuard := lockAlignedBufs(workspace, originals, recovery)
	defer bufGuard.unlock()
	wsPtr, wsBytes, err := validateWorkspaceLocked(workspace)
	if err != nil {
		return err
	}

	origPtrs, origRaw, err := checkedAllocPtrArray(len(originals))
	if err != nil {
		return err
	}
	defer C.free(origRaw)
	parPtrs, parRaw, err := checkedAllocPtrArray(len(recovery))
	if err != nil {
		return err
	}
	if parRaw != nil {
		defer C.free(parRaw)
	}

	spans := make([]byteSpan, 0, len(originals)+len(recovery)+1)
	for i, b := range originals {
		ptr, err := b.validateShardLocked(shardBytes)
		if err != nil {
			return err
		}
		origPtrs[i] = ptr
		spans, err = appendSpan(spans, ptr, shardBytes, false)
		if err != nil {
			return err
		}
	}
	for j, b := range recovery {
		ptr, err := b.validateShardLocked(shardBytes)
		if err != nil {
			return err
		}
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
	runtime.KeepAlive(originals)
	runtime.KeepAlive(recovery)
	runtime.KeepAlive(workspace)
	return checkResult(rc, "cheetah_plan_encode")
}

// Decode recovers lost original shards (entries where originals[i] == nil) into recoveredOriginal[i].
func (p *Plan) Decode(
	shardBytes int,
	originals []*AlignedBuf,
	recovery []*AlignedBuf,
	recoveredOriginal []*AlignedBuf,
	workspace *AlignedBuf,
) error {
	return p.decodeImpl(shardBytes, originals, recovery, recoveredOriginal, nil, DecodeDataOnly, workspace)
}

// DecodeAll recovers both lost original shards and lost recovery shards.
func (p *Plan) DecodeAll(
	shardBytes int,
	originals []*AlignedBuf,
	recovery []*AlignedBuf,
	recoveredOriginal []*AlignedBuf,
	recoveredRecovery []*AlignedBuf,
	workspace *AlignedBuf,
) error {
	return p.decodeImpl(shardBytes, originals, recovery, recoveredOriginal, recoveredRecovery, DecodeAll, workspace)
}

func (p *Plan) decodeImpl(
	shardBytes int,
	originals []*AlignedBuf,
	recovery []*AlignedBuf,
	recoveredOriginal []*AlignedBuf,
	recoveredRecovery []*AlignedBuf,
	flags DecodeFlags,
	workspace *AlignedBuf,
) error {
	if p == nil || p.state == nil {
		return fmt.Errorf("plan is nil: %w", ErrInvalidArgument)
	}
	if err := validatePositiveShardBytes(shardBytes); err != nil {
		return err
	}
	p.state.mu.RLock()
	defer p.state.mu.RUnlock()
	defer runtime.KeepAlive(p.state)
	if p.state.raw == nil {
		return fmt.Errorf("plan is closed: %w", ErrInvalidArgument)
	}
	if err := p.validatePlanShardBytesLocked(shardBytes); err != nil {
		return err
	}
	if len(originals) != int(p.state.k) || len(recovery) != int(p.state.r) {
		return fmt.Errorf("shard slice count mismatch: %w", ErrInvalidCounts)
	}
	if (flags &^ DecodeAll) != 0 {
		return fmt.Errorf("invalid decode flags %d: %w", flags, ErrInvalidArgument)
	}
	recoverParity := (flags & DecodeAll) != 0
	sCount := 0
	for _, b := range originals {
		if b == nil {
			sCount++
		}
	}
	for _, b := range recovery {
		if b == nil {
			sCount++
		}
	}
	tooManyErasures := sCount > int(p.state.r)
	if !tooManyErasures && len(recoveredOriginal) != int(p.state.k) {
		return fmt.Errorf("shard slice count mismatch: %w", ErrInvalidCounts)
	}
	if !tooManyErasures && recoverParity && len(recoveredRecovery) != int(p.state.r) {
		return fmt.Errorf("recoveredRecovery count mismatch: %w", ErrInvalidCounts)
	}
	bufGuard := lockAlignedBufs(workspace, originals, recovery, recoveredOriginal, recoveredRecovery)
	defer bufGuard.unlock()
	wsPtr, wsBytes, err := validateWorkspaceLocked(workspace)
	if err != nil {
		return err
	}

	origPtrs, origRaw, err := checkedAllocPtrArray(len(originals))
	if err != nil {
		return err
	}
	defer C.free(origRaw)
	parPtrs, parRaw, err := checkedAllocPtrArray(len(recovery))
	if err != nil {
		return err
	}
	if parRaw != nil {
		defer C.free(parRaw)
	}
	var recOrigPtrs []unsafe.Pointer
	var recOrigRaw unsafe.Pointer
	if !tooManyErasures {
		recOrigPtrs, recOrigRaw, err = checkedAllocPtrArray(len(recoveredOriginal))
		if err != nil {
			return err
		}
		defer C.free(recOrigRaw)
	}

	var recParPtrs []unsafe.Pointer
	var recParRaw unsafe.Pointer
	if !tooManyErasures && recoverParity {
		recParPtrs, recParRaw, err = checkedAllocPtrArray(len(recoveredRecovery))
		if err != nil {
			return err
		}
		if recParRaw != nil {
			defer C.free(recParRaw)
		}
	}

	spans := make([]byteSpan, 0, len(originals)+len(recovery)+1)
	for i := 0; i < len(originals); i++ {
		if originals[i] != nil {
			ptr, err := originals[i].validateShardLocked(shardBytes)
			if err != nil {
				return err
			}
			origPtrs[i] = ptr
			spans, err = appendSpan(spans, ptr, shardBytes, false)
			if err != nil {
				return err
			}
		} else if !tooManyErasures && recoveredOriginal[i] != nil {
			ptr, err := recoveredOriginal[i].validateShardLocked(shardBytes)
			if err != nil {
				return err
			}
			recOrigPtrs[i] = ptr
			spans, err = appendSpan(spans, ptr, shardBytes, true)
			if err != nil {
				return err
			}
		}
	}
	for j := 0; j < len(recovery); j++ {
		if recovery[j] != nil {
			ptr, err := recovery[j].validateShardLocked(shardBytes)
			if err != nil {
				return err
			}
			parPtrs[j] = ptr
			spans, err = appendSpan(spans, ptr, shardBytes, false)
			if err != nil {
				return err
			}
		} else if !tooManyErasures && recoverParity && recoveredRecovery[j] != nil {
			ptr, err := recoveredRecovery[j].validateShardLocked(shardBytes)
			if err != nil {
				return err
			}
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
	runtime.KeepAlive(originals)
	runtime.KeepAlive(recovery)
	runtime.KeepAlive(recoveredOriginal)
	runtime.KeepAlive(recoveredRecovery)
	runtime.KeepAlive(workspace)
	return checkResult(rc, "cheetah_plan_decode_ex")
}

// Verify performs fast fused intact-stripe parity verification.
// Returns ErrDataCorrupted (wrapped in *CheetahError) if any parity mismatch is detected.
func (p *Plan) Verify(shardBytes int, originals []*AlignedBuf, recovery []*AlignedBuf, workspace *AlignedBuf) error {
	if p == nil || p.state == nil {
		return fmt.Errorf("plan is nil: %w", ErrInvalidArgument)
	}
	if err := validatePositiveShardBytes(shardBytes); err != nil {
		return err
	}
	p.state.mu.RLock()
	defer p.state.mu.RUnlock()
	defer runtime.KeepAlive(p.state)
	if p.state.raw == nil {
		return fmt.Errorf("plan is closed: %w", ErrInvalidArgument)
	}
	if err := p.validatePlanShardBytesLocked(shardBytes); err != nil {
		return err
	}
	if len(originals) != int(p.state.k) || len(recovery) != int(p.state.r) {
		return fmt.Errorf("shard slice count mismatch: %w", ErrInvalidCounts)
	}
	bufGuard := lockAlignedBufs(workspace, originals, recovery)
	defer bufGuard.unlock()
	wsPtr, wsBytes, err := validateWorkspaceLocked(workspace)
	if err != nil {
		return err
	}

	origPtrs, origRaw, err := checkedAllocPtrArray(len(originals))
	if err != nil {
		return err
	}
	defer C.free(origRaw)
	parPtrs, parRaw, err := checkedAllocPtrArray(len(recovery))
	if err != nil {
		return err
	}
	if parRaw != nil {
		defer C.free(parRaw)
	}

	spans := make([]byteSpan, 0, len(originals)+len(recovery)+1)
	for i, b := range originals {
		ptr, err := b.validateShardLocked(shardBytes)
		if err != nil {
			return err
		}
		origPtrs[i] = ptr
		spans, err = appendSpan(spans, ptr, shardBytes, false)
		if err != nil {
			return err
		}
	}
	for j, b := range recovery {
		ptr, err := b.validateShardLocked(shardBytes)
		if err != nil {
			return err
		}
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
	runtime.KeepAlive(originals)
	runtime.KeepAlive(recovery)
	runtime.KeepAlive(workspace)
	return checkResult(rc, "cheetah_plan_verify")
}

func clampMaxLocations(requested, recoveryCount uint32) int {
	limit := recoveryCount / 2
	if requested > limit {
		requested = limit
	}
	if uint64(requested) > uint64(maxInt) {
		return maxInt
	}
	return int(requested)
}

func reportFromC(rep *C.CheetahErrorReport, errIdx []C.uint32_t, capLen int) *ErrorReport {
	nErr := int(rep.num_errors)
	written := nErr
	if written > capLen {
		written = capLen
	}
	outIdx := make([]uint32, written)
	for i := 0; i < written; i++ {
		outIdx[i] = uint32(errIdx[i])
	}
	return &ErrorReport{
		ErrorIndices: outIdx,
		NumErrors:    uint32(rep.num_errors),
		NumErasures:  uint32(rep.num_erasures),
		Truncated:    (rep.flags_out & C.CHEETAH_REPORT_TRUNCATED) != 0,
	}
}

// Locate performs pure read-only shard-level error location across intact or partially erased stripes.
func (p *Plan) Locate(
	shardBytes int,
	originals []*AlignedBuf,
	recovery []*AlignedBuf,
	maxLocations uint32,
	workspace *AlignedBuf,
) (*ErrorReport, error) {
	if p == nil || p.state == nil {
		return nil, fmt.Errorf("plan is nil: %w", ErrInvalidArgument)
	}
	if err := validatePositiveShardBytes(shardBytes); err != nil {
		return nil, err
	}
	p.state.mu.RLock()
	defer p.state.mu.RUnlock()
	defer runtime.KeepAlive(p.state)
	if p.state.raw == nil {
		return nil, fmt.Errorf("plan is closed: %w", ErrInvalidArgument)
	}
	if err := p.validatePlanShardBytesLocked(shardBytes); err != nil {
		return nil, err
	}
	if len(originals) != int(p.state.k) || len(recovery) != int(p.state.r) {
		return nil, fmt.Errorf("shard slice count mismatch: %w", ErrInvalidCounts)
	}
	bufGuard := lockAlignedBufs(workspace, originals, recovery)
	defer bufGuard.unlock()
	wsPtr, wsBytes, err := validateWorkspaceLocked(workspace)
	if err != nil {
		return nil, err
	}

	origPtrs, origRaw, err := checkedAllocPtrArray(len(originals))
	if err != nil {
		return nil, err
	}
	defer C.free(origRaw)
	parPtrs, parRaw, err := checkedAllocPtrArray(len(recovery))
	if err != nil {
		return nil, err
	}
	if parRaw != nil {
		defer C.free(parRaw)
	}

	spans := make([]byteSpan, 0, len(originals)+len(recovery)+1)
	for i, b := range originals {
		if b != nil {
			ptr, err := b.validateShardLocked(shardBytes)
			if err != nil {
				return nil, err
			}
			origPtrs[i] = ptr
			spans, err = appendSpan(spans, ptr, shardBytes, false)
			if err != nil {
				return nil, err
			}
		}
	}
	for j, b := range recovery {
		if b != nil {
			ptr, err := b.validateShardLocked(shardBytes)
			if err != nil {
				return nil, err
			}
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
	errIdx, errIdxRaw, err := checkedAllocUint32Array(allocCap)
	if err != nil {
		return nil, err
	}
	if errIdxRaw != nil {
		defer C.free(errIdxRaw)
	}

	rep := C.CheetahErrorReport{
		struct_size:   C.uint32_t(unsafe.Sizeof(C.CheetahErrorReport{})),
		max_locations: C.uint32_t(allocCap),
		error_indices: (*C.uint32_t)(errIdxRaw),
	}
	rc := C.cheetah_plan_locate(
		p.state.raw,
		C.size_t(shardBytes),
		(*unsafe.Pointer)(origRaw),
		(*unsafe.Pointer)(parRaw),
		&rep,
		wsPtr,
		wsBytes,
	)
	runtime.KeepAlive(originals)
	runtime.KeepAlive(recovery)
	runtime.KeepAlive(workspace)
	if err := checkResult(rc, "cheetah_plan_locate"); err != nil {
		return nil, err
	}
	return reportFromC(&rep, errIdx, allocCap), nil
}

// Correct performs atomic Verify-Then-Commit errors-and-erasures self-healing.
// Under CorrectLocateOnly, recoveredOriginal and recoveredRecovery may be nil.
// Under CorrectDataOnly, recoveredRecovery may be nil and surviving parity shards are read-only.
func (p *Plan) Correct(
	shardBytes int,
	originals []*AlignedBuf,
	recovery []*AlignedBuf,
	recoveredOriginal []*AlignedBuf,
	recoveredRecovery []*AlignedBuf,
	flags CorrectFlags,
	maxLocations uint32,
	workspace *AlignedBuf,
) (*ErrorReport, error) {
	if p == nil || p.state == nil {
		return nil, fmt.Errorf("plan is nil: %w", ErrInvalidArgument)
	}
	if err := validatePositiveShardBytes(shardBytes); err != nil {
		return nil, err
	}
	p.state.mu.RLock()
	defer p.state.mu.RUnlock()
	defer runtime.KeepAlive(p.state)
	if p.state.raw == nil {
		return nil, fmt.Errorf("plan is closed: %w", ErrInvalidArgument)
	}
	if err := p.validatePlanShardBytesLocked(shardBytes); err != nil {
		return nil, err
	}
	if len(originals) != int(p.state.k) || len(recovery) != int(p.state.r) {
		return nil, fmt.Errorf("shard slice count mismatch: %w", ErrInvalidCounts)
	}
	if (flags &^ (CorrectAll | CorrectLocateOnly)) != 0 {
		return nil, fmt.Errorf("invalid correct flags %d: %w", flags, ErrInvalidArgument)
	}
	locateOnly := (flags & CorrectLocateOnly) != 0
	correctAll := !locateOnly && (flags&CorrectAll) != 0

	sCount := 0
	for _, b := range originals {
		if b == nil {
			sCount++
		}
	}
	for _, b := range recovery {
		if b == nil {
			sCount++
		}
	}
	// Preserve include/cheetah.h:511-521 precedence: when s > R, destination slots are unread.
	tooManyErasures := sCount > int(p.state.r)
	if !locateOnly && !tooManyErasures && len(recoveredOriginal) != int(p.state.k) {
		return nil, fmt.Errorf("recoveredOriginal count mismatch: %w", ErrInvalidCounts)
	}
	if correctAll && !tooManyErasures && len(recoveredRecovery) != int(p.state.r) {
		return nil, fmt.Errorf("recoveredRecovery count mismatch: %w", ErrInvalidCounts)
	}
	bufGuard := lockAlignedBufs(workspace, originals, recovery, recoveredOriginal, recoveredRecovery)
	defer bufGuard.unlock()
	wsPtr, wsBytes, err := validateWorkspaceLocked(workspace)
	if err != nil {
		return nil, err
	}

	origPtrs, origRaw, err := checkedAllocPtrArray(len(originals))
	if err != nil {
		return nil, err
	}
	defer C.free(origRaw)
	parPtrs, parRaw, err := checkedAllocPtrArray(len(recovery))
	if err != nil {
		return nil, err
	}
	if parRaw != nil {
		defer C.free(parRaw)
	}

	var recOrigPtrs []unsafe.Pointer
	var recOrigRaw unsafe.Pointer
	if !locateOnly && !tooManyErasures {
		recOrigPtrs, recOrigRaw, err = checkedAllocPtrArray(len(recoveredOriginal))
		if err != nil {
			return nil, err
		}
		if recOrigRaw != nil {
			defer C.free(recOrigRaw)
		}
	}

	var recParPtrs []unsafe.Pointer
	var recParRaw unsafe.Pointer
	if correctAll && !tooManyErasures {
		recParPtrs, recParRaw, err = checkedAllocPtrArray(len(recoveredRecovery))
		if err != nil {
			return nil, err
		}
		if recParRaw != nil {
			defer C.free(recParRaw)
		}
	}

	spans := make([]byteSpan, 0, len(originals)+len(recovery)+1)
	// Surviving shards may share exact backing storage (zero-page deduplication, include/cheetah.h:64-66):
	// mark surviving shards read-only against writable recovery destinations/workspace while rejecting
	// partial non-identical overlaps; C's cheetah_plan_correct atomically rejects corrupted aliases.
	for i := 0; i < len(originals); i++ {
		if originals[i] != nil {
			ptr, err := originals[i].validateShardLocked(shardBytes)
			if err != nil {
				return nil, err
			}
			origPtrs[i] = ptr
			spans, err = appendSpan(spans, ptr, shardBytes, false)
			if err != nil {
				return nil, err
			}
		} else if !locateOnly && !tooManyErasures && recoveredOriginal[i] != nil {
			ptr, err := recoveredOriginal[i].validateShardLocked(shardBytes)
			if err != nil {
				return nil, err
			}
			recOrigPtrs[i] = ptr
			spans, err = appendSpan(spans, ptr, shardBytes, true)
			if err != nil {
				return nil, err
			}
		}
	}
	for j := 0; j < len(recovery); j++ {
		if recovery[j] != nil {
			ptr, err := recovery[j].validateShardLocked(shardBytes)
			if err != nil {
				return nil, err
			}
			parPtrs[j] = ptr
			spans, err = appendSpan(spans, ptr, shardBytes, false)
			if err != nil {
				return nil, err
			}
		} else if correctAll && !tooManyErasures && recoveredRecovery[j] != nil {
			ptr, err := recoveredRecovery[j].validateShardLocked(shardBytes)
			if err != nil {
				return nil, err
			}
			recParPtrs[j] = ptr
			spans, err = appendSpan(spans, ptr, shardBytes, true)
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
	if err := checkDisjointSpansEx(spans, true); err != nil {
		return nil, err
	}

	allocCap := clampMaxLocations(maxLocations, p.state.r)
	errIdx, errIdxRaw, err := checkedAllocUint32Array(allocCap)
	if err != nil {
		return nil, err
	}
	if errIdxRaw != nil {
		defer C.free(errIdxRaw)
	}

	rep := C.CheetahErrorReport{
		struct_size:   C.uint32_t(unsafe.Sizeof(C.CheetahErrorReport{})),
		max_locations: C.uint32_t(allocCap),
		error_indices: (*C.uint32_t)(errIdxRaw),
	}
	rc := C.cheetah_plan_correct(
		p.state.raw,
		C.size_t(shardBytes),
		(*unsafe.Pointer)(origRaw),
		(*unsafe.Pointer)(parRaw),
		(*unsafe.Pointer)(recOrigRaw),
		(*unsafe.Pointer)(recParRaw),
		C.uint32_t(flags),
		&rep,
		wsPtr,
		wsBytes,
	)
	runtime.KeepAlive(originals)
	runtime.KeepAlive(recovery)
	runtime.KeepAlive(recoveredOriginal)
	runtime.KeepAlive(recoveredRecovery)
	runtime.KeepAlive(workspace)
	if err := checkResult(rc, "cheetah_plan_correct"); err != nil {
		return nil, err
	}
	return reportFromC(&rep, errIdx, allocCap), nil
}
