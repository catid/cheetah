// Package cheetah provides safe, zero-dependency Go bindings for the Cheetah-RS
// CHEETAH_2.0 / CHEETAH_2.1 C11 Reed-Solomon erasure coding & scrub ABI (include/cheetah.h, include/cheetah/scrub.h).
//
// C-heap AlignedBuf calls paired with a reused per-goroutine Scratch achieve
// strict 0 B/op, 0 allocs/op on all hot paths. Standard Go [][]byte methods
// (*Bytes) stage pointers in the same reusable C Scratch slabs (0 C-heap
// allocations per call) with explicit runtime.Pinner lifecycles for full
// GOEXPERIMENT=cgocheck2 compliance.
package cheetah

/*
#include "cheetah.h"
#include "cheetah/scrub.h"
#include <stdlib.h>
#include <string.h>

typedef struct {
    size_t out_bytes;
    uint8_t valid;
    CheetahErrorReport report;
    CheetahScrubReport scrub_report;
} cheetah_go_scalars_t;
*/
import "C"

import (
	"errors"
	"fmt"
	"runtime"
	"sync"
	"unsafe"
)

const (
	VersionMajor = int(C.CHEETAH_VERSION_MAJOR)
	VersionMinor = int(C.CHEETAH_VERSION_MINOR)
	VersionPatch = int(C.CHEETAH_VERSION_PATCH)
	APIVersion   = int(C.CHEETAH_API_VERSION)

	ScrubDefaultBlockBytes = int(C.CHEETAH_SCRUB_DEFAULT_BLOCK_BYTES)
	ScrubMinBlockBytes     = int(C.CHEETAH_SCRUB_MIN_BLOCK_BYTES)
	ScrubMaxBlockBytes     = int(C.CHEETAH_SCRUB_MAX_BLOCK_BYTES)

	// Alignment is the required byte alignment for C workspaces (64 B).
	Alignment = 64
	// MaxShards is the maximum total shard count (K + R <= 16,777,216).
	MaxShards = 16777216
	// SpinHoldOff disables worker idle spinning (0 us) in Options.SpinHoldUs / NewThreadPool.
	SpinHoldOff uint32 = 0xFFFFFFFF

	maxInt   = int(^uint(0) >> 1)
	maxSizeT = ^C.size_t(0)
	// MaxShardBytes mirrors C's SIZE_MAX / 4 shard size ceiling (fits in Go int on 32-bit and 64-bit).
	MaxShardBytes = int(maxSizeT / 4)
)

// Result mirrors CheetahResult from include/cheetah.h (CHEETAH_2.0).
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
	ResultOutOfMemory         Result = C.CHEETAH_OUT_OF_MEMORY
	ResultInternalError       Result = C.CHEETAH_INTERNAL_ERROR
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
	ErrOutOfMemory         = errors.New("CHEETAH_OUT_OF_MEMORY")
	ErrInternalError       = errors.New("CHEETAH_INTERNAL_ERROR")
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
	case ResultOutOfMemory:
		return ErrOutOfMemory
	case ResultInternalError:
		return ErrInternalError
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

// Engine mirrors CheetahEngine from include/cheetah.h (CHEETAH_2.0).
//
// Wire-format warning: explicit engines (EngineDirect, EngineGF256LCH, EnginePhiLCH16,
// EnginePhiLCH32) use distinct generator matrices for R >= 3 (and R == 2, K >= 2) and are
// NOT wire-interchangeable. Cooperating encoders and decoders must resolve to the same
// engine and exact shardBytes (use EngineAuto unless pinning a persisted storage format).
type Engine uint32

const (
	EngineAuto     Engine = C.CHEETAH_ENGINE_AUTO
	EngineDirect   Engine = C.CHEETAH_ENGINE_DIRECT
	EngineGF256LCH Engine = C.CHEETAH_ENGINE_GF256_LCH
	EnginePhiLCH16 Engine = C.CHEETAH_ENGINE_PHILCH16
	EnginePhiLCH32 Engine = C.CHEETAH_ENGINE_PHILCH32
)

func (e Engine) String() string {
	return EngineName(e)
}

// ParseEngineName parses canonical CHEETAH_2.0 engine names.
func ParseEngineName(name string) (Engine, error) {
	switch name {
	case "AUTO":
		return EngineAuto, nil
	case "DIRECT":
		return EngineDirect, nil
	case "GF256_LCH":
		return EngineGF256LCH, nil
	case "PHILCH16":
		return EnginePhiLCH16, nil
	case "PHILCH32":
		return EnginePhiLCH32, nil
	default:
		return EngineAuto, fmt.Errorf("unknown engine name %q: %w", name, ErrInvalidArgument)
	}
}

// ParseWireEngineName maps both CHEETAH_2.0 names and historical wire_vectors.json labels.
func ParseWireEngineName(name string, k, r uint32) (Engine, error) {
	if name == "TOWER_LCH" || name == "TOWER_LCH_GF65536" {
		if uint64(k)+uint64(r) > 65536 {
			return EnginePhiLCH32, nil
		}
		return EnginePhiLCH16, nil
	}
	return ParseEngineName(name)
}

// CpuIsa mirrors CheetahCpuIsa from include/cheetah.h (CHEETAH_2.0, 10 concrete ISAs + Auto).
type CpuIsa uint32

const (
	CpuIsaAuto        CpuIsa = C.CHEETAH_ISA_AUTO
	CpuIsaScalar      CpuIsa = C.CHEETAH_ISA_SCALAR
	CpuIsaSSSE3       CpuIsa = C.CHEETAH_ISA_SSSE3
	CpuIsaAVX2        CpuIsa = C.CHEETAH_ISA_AVX2
	CpuIsaAVX2GFNI    CpuIsa = C.CHEETAH_ISA_AVX2_GFNI
	CpuIsaNEON        CpuIsa = C.CHEETAH_ISA_NEON
	CpuIsaAVX512GFNI  CpuIsa = C.CHEETAH_ISA_AVX512_GFNI
	CpuIsaAVX512      CpuIsa = C.CHEETAH_ISA_AVX512
	CpuIsaNEONSHA3    CpuIsa = C.CHEETAH_ISA_NEON_SHA3
	CpuIsaSVE2        CpuIsa = C.CHEETAH_ISA_SVE2
	CpuIsaWasmSIMD128 CpuIsa = C.CHEETAH_ISA_WASM_SIMD128
)

func (isa CpuIsa) String() string {
	return ISAName(isa)
}

// NtPolicy mirrors CheetahNtPolicy from include/cheetah.h (CHEETAH_2.0).
type NtPolicy uint32

const (
	NtAuto   NtPolicy = C.CHEETAH_NT_AUTO
	NtOff    NtPolicy = C.CHEETAH_NT_OFF
	NtAlways NtPolicy = C.CHEETAH_NT_ALWAYS
)

// OpMask mirrors CHEETAH_OP_* bitmask constants for Plan.ScratchBytes / NewScratchOps.
type OpMask uint32

const (
	OpEncode  OpMask = C.CHEETAH_OP_ENCODE
	OpRecover OpMask = C.CHEETAH_OP_RECOVER
	OpVerify  OpMask = C.CHEETAH_OP_VERIFY
	OpLocate  OpMask = C.CHEETAH_OP_LOCATE
	OpCorrect OpMask = C.CHEETAH_OP_CORRECT
	OpUpdate  OpMask = C.CHEETAH_OP_UPDATE
	OpAll     OpMask = C.CHEETAH_OP_ALL
)

// RecoverFlags mirrors CHEETAH_RECOVER_* and CHEETAH_FLAG_PREVALIDATED.
type RecoverFlags uint32

const (
	RecoverDataOnly         RecoverFlags = C.CHEETAH_RECOVER_DATA_ONLY
	RecoverAll              RecoverFlags = C.CHEETAH_RECOVER_ALL
	// RecoverFlagPrevalidated skips C's O(N log N) pairwise shard-pointer overlap check.
	// Callers MUST guarantee all writable output shard buffers and Scratch are mutually disjoint.
	RecoverFlagPrevalidated RecoverFlags = C.CHEETAH_FLAG_PREVALIDATED
)

// CorrectFlags mirrors CHEETAH_CORRECT_* and CHEETAH_FLAG_PREVALIDATED.
type CorrectFlags uint32

const (
	CorrectDataOnly         CorrectFlags = C.CHEETAH_CORRECT_DATA_ONLY
	CorrectAll              CorrectFlags = C.CHEETAH_CORRECT_ALL
	CorrectCollaborativeIRS CorrectFlags = C.CHEETAH_CORRECT_COLLABORATIVE_IRS
	// CorrectFlagPrevalidated skips C's O(N log N) pairwise shard-pointer overlap check.
	// Callers MUST guarantee all in-place writable shard buffers and Scratch are mutually disjoint.
	CorrectFlagPrevalidated CorrectFlags = C.CHEETAH_FLAG_PREVALIDATED
)

// ScrubFlags mirrors CHEETAH_SCRUB_* bitmask constants from include/cheetah/scrub.h.
type ScrubFlags uint32

const (
	ScrubNone                      ScrubFlags = 0
	ScrubVerifyOnly                ScrubFlags = C.CHEETAH_SCRUB_VERIFY_ONLY
	ScrubDataOnly                  ScrubFlags = C.CHEETAH_SCRUB_DATA_ONLY
	// ScrubAllowUnverifiedRPromotion opts into full-radius |S| == R tagless Mode B suspect
	// promotion (0 spare parity checks) and unauthenticated n_bad == R Mode A double-rot healing.
	ScrubAllowUnverifiedRPromotion ScrubFlags = C.CHEETAH_SCRUB_ALLOW_UNVERIFIED_R_PROMOTION
)

// Witness128 holds one 128-bit domain-separated sub-block witness tag (CheetahWitness128).
type Witness128 [16]byte

// ScrubReport mirrors CheetahScrubReport from include/cheetah/scrub.h.
type ScrubReport struct {
	BlocksTotal         int
	BlocksVerifiedClean int
	BlocksHealed        int
	TagsRegenerated     int
	UncorrectableBlocks int
	BytesRewritten      uint64
	CulpritShardMaskLo  uint64
	CulpritShardCount   uint32
	WitnessMode         uint32
}

// LocateReport holds discovered corrupted shard indices and counts from Locate/LocateBytes
// or Correct/CorrectBytes.
//
// Lifetime note: When a non-nil *Scratch is supplied, ErrorIndices aliases Scratch's internal
// reusable buffer to achieve 0 allocs/op and remains valid only until the next Locate*/Correct*
// call or Scratch.Close() on that *Scratch. Copy ErrorIndices (or use LocateInto / LocateBytesInto
// with a caller-owned slice) if retaining the indices across subsequent Scratch operations.
type LocateReport struct {
	ErrorIndices []uint32
	NumErrors    uint32
	NumErasures  uint32
	Truncated    bool
}

// LocateSummary holds zero-slice summary counts returned by LocateInto / LocateBytesInto.
type LocateSummary struct {
	Written     int
	NumErrors   uint32
	NumErasures uint32
	Truncated   bool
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
	candidates := []CpuIsa{
		CpuIsaAVX512GFNI,
		CpuIsaAVX2GFNI,
		CpuIsaAVX512,
		CpuIsaAVX2,
		CpuIsaSSSE3,
		CpuIsaSVE2,
		CpuIsaNEONSHA3,
		CpuIsaNEON,
		CpuIsaWasmSIMD128,
		CpuIsaScalar,
	}
	out := make([]CpuIsa, 0, len(candidates))
	for _, isa := range candidates {
		opts := DefaultOptions()
		opts.CpuIsa = isa
		p, err := NewPlan(4, 2, &opts)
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

func sizeToInt(sz C.size_t) (int, error) {
	if uint64(sz) > uint64(maxInt) {
		return 0, fmt.Errorf("size %d overflows Go int: %w", uint64(sz), ErrInvalidSize)
	}
	return int(sz), nil
}

func validatePositiveShardBytes(shardBytes int) error {
	if shardBytes <= 0 || shardBytes > MaxShardBytes {
		return fmt.Errorf("invalid shardBytes %d: %w", shardBytes, ErrInvalidSize)
	}
	return nil
}

// ============================================================================
// ThreadPool — Shared Worker Pool Across Many Plans (C-30)
// ============================================================================

type threadPoolState struct {
	mu      sync.RWMutex
	raw     *C.CheetahThreadPool
	refs    int
	closing bool
}

func (s *threadPoolState) finalize() {
	s.close()
}

func (s *threadPoolState) acquireForPlan() (*C.CheetahThreadPool, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.raw == nil || s.closing {
		return nil, fmt.Errorf("ThreadPool is closed: %w", ErrInvalidArgument)
	}
	s.refs++
	return s.raw, nil
}

func (s *threadPoolState) releaseFromPlan() {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.refs > 0 {
		s.refs--
	}
	if s.closing && s.refs == 0 && s.raw != nil {
		runtime.SetFinalizer(s, nil)
		C.cheetah_thread_pool_destroy(s.raw)
		s.raw = nil
	}
}

func (s *threadPoolState) close() {
	if s == nil {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.closing = true
	if s.refs == 0 && s.raw != nil {
		runtime.SetFinalizer(s, nil)
		C.cheetah_thread_pool_destroy(s.raw)
		s.raw = nil
	}
}

// ThreadPool wraps an opaque CheetahThreadPool shareable across many Plans.
//
// Calling Close() marks the pool closed to new Plans immediately while deferring
// C worker destruction until every live Plan bound to the pool has been closed.
type ThreadPool struct {
	state *threadPoolState
}

// NewThreadPool creates a shared worker thread pool (numThreads == 0 auto-tunes;
// spinHoldUs == 0 uses default 1,500 us; SpinHoldOff disables worker spinning).
func NewThreadPool(numThreads, spinHoldUs uint32) (*ThreadPool, error) {
	var raw *C.CheetahThreadPool
	rc := C.cheetah_thread_pool_create(C.uint32_t(numThreads), C.uint32_t(spinHoldUs), &raw)
	if err := checkResult(rc, "cheetah_thread_pool_create"); err != nil {
		return nil, err
	}
	st := &threadPoolState{raw: raw}
	runtime.SetFinalizer(st, (*threadPoolState).finalize)
	return &ThreadPool{state: st}, nil
}

func (tp *ThreadPool) NumThreads() uint32 {
	if tp == nil || tp.state == nil {
		return 0
	}
	tp.state.mu.RLock()
	defer tp.state.mu.RUnlock()
	if tp.state.raw == nil || tp.state.closing {
		return 0
	}
	return uint32(C.cheetah_thread_pool_num_threads(tp.state.raw))
}

func (tp *ThreadPool) Close() {
	if tp == nil || tp.state == nil {
		return
	}
	tp.state.close()
}

// Options configures Plan creation (CHEETAH_2.0).
//
// Zero-value safety: passing `&Options{Engine: ...}` with omitted `NumThreads: 0` and
// `AutoThreads: false` preserves Cheetah's canonical single-threaded default (`1` thread) and
// never spawns background worker threads implicitly. Set `AutoThreads: true` to request C's
// hardware-aware automatic worker pool (`cOpts.num_threads = 0`), or set `NumThreads > 1` for
// an explicit worker count.
//
// Note: when `AutoThreads: true`, `Pool == nil`, and `HintShardBytes == 0`, C permanently sizes
// the plan-owned worker pool assuming 4 KiB shards; set `HintShardBytes` to the maximum expected
// shard size or share a `*ThreadPool` via `Pool` to scale across larger dynamic shard sizes.
type Options struct {
	Engine         Engine
	CpuIsa         CpuIsa
	NumThreads     uint32
	AutoThreads    bool
	SpinHoldUs     uint32
	NtPolicy       NtPolicy
	HintShardBytes uint32
	Pool           *ThreadPool
}

// DefaultOptions returns Cheetah's canonical default options (Auto engine, Auto ISA, 1T, HintShardBytes=0).
func DefaultOptions() Options {
	raw := C.cheetah_options_default()
	return Options{
		Engine:         Engine(raw.engine),
		CpuIsa:         CpuIsa(raw.cpu_isa),
		NumThreads:     uint32(raw.num_threads),
		SpinHoldUs:     uint32(raw.spin_hold_us),
		NtPolicy:       NtPolicy(raw.nt_policy),
		HintShardBytes: uint32(raw.hint_shard_bytes),
		Pool:           nil,
	}
}

// ============================================================================
// AlignedBuf — 64-Byte Aligned C-Heap Buffer
// ============================================================================

type alignedBufState struct {
	mu     sync.RWMutex
	ptr    unsafe.Pointer
	n      int
	closed bool
}

func (s *alignedBufState) finalize() {
	if s == nil {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.ptr != nil {
		C.cheetah_free_aligned(s.ptr)
		s.ptr = nil
	}
	s.n = 0
	s.closed = true
}

// AlignedBuf owns a 64-byte aligned C heap buffer allocated via cheetah_alloc_aligned.
//
// Call Close() deterministically when finished (a GC finalizer provides a fallback
// safety net). Any raw []byte view obtained via Bytes() or Slice() aliases C memory
// directly and MUST NOT be read or written after Close() or after the AlignedBuf
// becomes unreachable to the Go garbage collector.
type AlignedBuf struct {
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

func (a *AlignedBuf) Len() int {
	if a == nil || a.state == nil {
		return 0
	}
	a.state.mu.RLock()
	defer a.state.mu.RUnlock()
	return a.state.n
}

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

// Bytes returns a zero-copy []byte view backed directly by AlignedBuf's C-heap memory.
//
// Lifetime & concurrency warning: Because Go's garbage collector does not track C pointers
// inside the returned slice header, the caller MUST keep `a` reachable (e.g. via defer a.Close()
// or runtime.KeepAlive(a)) for the entire use of the slice and MUST NOT call a.Close()
// concurrently or access the slice after a.Close(). When a scoped callback or Go-heap copy
// is preferred, use WithBytes, CopyTo, or CloneBytes instead.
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

// Slice is an alias for Bytes; the same C-memory lifetime and Close() rules apply.
func (a *AlignedBuf) Slice() []byte {
	return a.Bytes()
}

// CloneBytes returns a fresh Go-heap []byte copy that remains valid after a.Close().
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

// CopyTo copies up to len(dst) bytes into a caller-owned Go slice under a read lock.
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

// WithBytes invokes fn with a read-locked []byte view, preventing concurrent Close() or GC
// finalization for the duration of fn. Do not retain the slice argument after fn returns.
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

// Close releases the underlying 64-byte aligned C buffer immediately (idempotent).
// Any slice previously returned by Bytes() or Slice() becomes invalid upon Close().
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

func (a *AlignedBuf) validateShardLocked(shardBytes int) (unsafe.Pointer, error) {
	if a == nil || a.state == nil || a.state.closed {
		return nil, fmt.Errorf("nil or closed shard buffer: %w", ErrInvalidArgument)
	}
	if a.state.n != shardBytes {
		return nil, fmt.Errorf("shard buffer length %d != %d: %w", a.state.n, shardBytes, ErrInvalidSize)
	}
	if a.state.ptr == nil {
		return nil, fmt.Errorf("nil shard buffer pointer: %w", ErrInvalidArgument)
	}
	return a.state.ptr, nil
}

// ============================================================================
// Reusable Scratch — Zero-Allocation C Workspace + Pointer Staging (C-15, C-28)
// ============================================================================

type scratchState struct {
	mu       sync.Mutex
	closed   bool
	wsPtr    unsafe.Pointer
	wsCap    int
	ptrsA    unsafe.Pointer // *unsafe.Pointer[ptrsACap]
	ptrsACap int
	ptrsB    unsafe.Pointer // *unsafe.Pointer[ptrsBCap]
	ptrsBCap int
	erased   unsafe.Pointer // *C.uint8_t[erCap]
	erCap    int
	updates  unsafe.Pointer // *C.CheetahParityUpdate[updCap]
	updCap   int
	errIdx   unsafe.Pointer // *C.uint32_t[errCap]
	errCap   int
	scalars     *C.cheetah_go_scalars_t
	cAllocCount int
	goErrIdx    []uint32
	lockBuf     []*alignedBufState
	pin         runtime.Pinner
}

func (s *scratchState) finalize() {
	s.close()
}

func (s *scratchState) freeCSlabsLocked() {
	if s.wsPtr != nil {
		C.cheetah_free_aligned(s.wsPtr)
		s.wsPtr = nil
		s.wsCap = 0
	}
	if s.ptrsA != nil {
		C.free(s.ptrsA)
		s.ptrsA = nil
		s.ptrsACap = 0
	}
	if s.ptrsB != nil {
		C.free(s.ptrsB)
		s.ptrsB = nil
		s.ptrsBCap = 0
	}
	if s.erased != nil {
		C.free(s.erased)
		s.erased = nil
		s.erCap = 0
	}
	if s.updates != nil {
		C.free(s.updates)
		s.updates = nil
		s.updCap = 0
	}
	if s.errIdx != nil {
		C.free(s.errIdx)
		s.errIdx = nil
		s.errCap = 0
	}
	if s.scalars != nil {
		C.free(unsafe.Pointer(s.scalars))
		s.scalars = nil
	}
}

func (s *scratchState) close() {
	if s == nil {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	runtime.SetFinalizer(s, nil)
	s.freeCSlabsLocked()
	s.goErrIdx = nil
	s.lockBuf = nil
	s.closed = true
}

func (s *scratchState) ensureWsLocked(req int) (unsafe.Pointer, C.size_t, error) {
	if req <= 0 {
		return nil, 0, nil
	}
	if req <= s.wsCap && s.wsPtr != nil {
		return s.wsPtr, C.size_t(s.wsCap), nil
	}
	p := C.cheetah_alloc_aligned(C.size_t(req))
	if p == nil {
		return nil, 0, fmt.Errorf("cheetah_alloc_aligned(%d): %w", req, ErrOutOfMemory)
	}
	if s.wsPtr != nil {
		C.cheetah_free_aligned(s.wsPtr)
	}
	s.wsPtr = p
	s.wsCap = req
	s.cAllocCount++
	return s.wsPtr, C.size_t(s.wsCap), nil
}

func ensureCSlab(cur *unsafe.Pointer, curCap *int, need int, elemSize uintptr, allocCounter *int) ([]byte, error) {
	if need <= 0 {
		return nil, nil
	}
	if need > *curCap || *cur == nil {
		if uint64(need) > uint64(maxInt)/uint64(elemSize) {
			return nil, ErrInvalidSize
		}
		raw := C.calloc(C.size_t(need), C.size_t(elemSize))
		if raw == nil {
			return nil, ErrOutOfMemory
		}
		if *cur != nil {
			C.free(*cur)
		}
		*cur = raw
		*curCap = need
		if allocCounter != nil {
			*allocCounter++
		}
	}
	return unsafe.Slice((*byte)(*cur), need*int(elemSize)), nil
}

func (s *scratchState) ensurePtrsALocked(n int) ([]unsafe.Pointer, unsafe.Pointer, error) {
	if n <= 0 {
		return nil, nil, nil
	}
	if _, err := ensureCSlab(&s.ptrsA, &s.ptrsACap, n, unsafe.Sizeof(unsafe.Pointer(nil)), &s.cAllocCount); err != nil {
		return nil, nil, err
	}
	return unsafe.Slice((*unsafe.Pointer)(s.ptrsA), n), s.ptrsA, nil
}

func (s *scratchState) ensurePtrsBLocked(n int) ([]unsafe.Pointer, unsafe.Pointer, error) {
	if n <= 0 {
		return nil, nil, nil
	}
	if _, err := ensureCSlab(&s.ptrsB, &s.ptrsBCap, n, unsafe.Sizeof(unsafe.Pointer(nil)), &s.cAllocCount); err != nil {
		return nil, nil, err
	}
	return unsafe.Slice((*unsafe.Pointer)(s.ptrsB), n), s.ptrsB, nil
}

func (s *scratchState) ensureErasedLocked(n int) ([]C.uint8_t, *C.uint8_t, error) {
	if n <= 0 {
		return nil, nil, nil
	}
	if _, err := ensureCSlab(&s.erased, &s.erCap, n, 1, &s.cAllocCount); err != nil {
		return nil, nil, err
	}
	return unsafe.Slice((*C.uint8_t)(s.erased), n), (*C.uint8_t)(s.erased), nil
}

func (s *scratchState) ensureUpdatesLocked(n int) ([]C.CheetahParityUpdate, *C.CheetahParityUpdate, error) {
	if n <= 0 {
		return nil, nil, nil
	}
	if _, err := ensureCSlab(&s.updates, &s.updCap, n, unsafe.Sizeof(C.CheetahParityUpdate{}), &s.cAllocCount); err != nil {
		return nil, nil, err
	}
	return unsafe.Slice((*C.CheetahParityUpdate)(s.updates), n), (*C.CheetahParityUpdate)(s.updates), nil
}

func (s *scratchState) ensureErrIdxLocked(n int) ([]C.uint32_t, *C.uint32_t, error) {
	if n <= 0 {
		return nil, nil, nil
	}
	if _, err := ensureCSlab(&s.errIdx, &s.errCap, n, 4, &s.cAllocCount); err != nil {
		return nil, nil, err
	}
	if cap(s.goErrIdx) < n {
		s.goErrIdx = make([]uint32, n)
	} else {
		s.goErrIdx = s.goErrIdx[:n]
	}
	return unsafe.Slice((*C.uint32_t)(s.errIdx), n), (*C.uint32_t)(s.errIdx), nil
}

func (s *scratchState) ensureScalarsLocked() (*C.cheetah_go_scalars_t, error) {
	if s.scalars == nil {
		raw := C.calloc(1, C.size_t(unsafe.Sizeof(C.cheetah_go_scalars_t{})))
		if raw == nil {
			return nil, ErrOutOfMemory
		}
		s.scalars = (*C.cheetah_go_scalars_t)(raw)
		s.cAllocCount++
	}
	return s.scalars, nil
}

// sortAlignedStates sorts buf in ascending uintptr address order with 0 allocations:
//   - O(N) fastpath when already non-decreasing
//   - in-place insertion sort for small N <= 24
//   - iterative O(N log N) binary max-heap heapsort for N > 24 (0 recursion, 0 allocs)
func sortAlignedStates(buf []*alignedBufState) {
	n := len(buf)
	if n <= 1 {
		return
	}
	sorted := true
	prev := uintptr(unsafe.Pointer(buf[0]))
	for i := 1; i < n; i++ {
		cur := uintptr(unsafe.Pointer(buf[i]))
		if cur < prev {
			sorted = false
			break
		}
		prev = cur
	}
	if sorted {
		return
	}
	if n <= 24 {
		for i := 1; i < n; i++ {
			cur := buf[i]
			curAddr := uintptr(unsafe.Pointer(cur))
			j := i - 1
			for j >= 0 && uintptr(unsafe.Pointer(buf[j])) > curAddr {
				buf[j+1] = buf[j]
				j--
			}
			buf[j+1] = cur
		}
		return
	}

	siftDown := func(root, end int) {
		val := buf[root]
		valAddr := uintptr(unsafe.Pointer(val))
		for {
			child := 2*root + 1
			if child >= end {
				break
			}
			childAddr := uintptr(unsafe.Pointer(buf[child]))
			if right := child + 1; right < end {
				if rightAddr := uintptr(unsafe.Pointer(buf[right])); rightAddr > childAddr {
					child = right
					childAddr = rightAddr
				}
			}
			if valAddr >= childAddr {
				break
			}
			buf[root] = buf[child]
			root = child
		}
		buf[root] = val
	}

	for start := (n - 2) / 2; start >= 0; start-- {
		siftDown(start, n)
	}
	for end := n - 1; end > 0; end-- {
		buf[0], buf[end] = buf[end], buf[0]
		siftDown(0, end)
	}
}

func (s *scratchState) sortDedupAndRLock(buf []*alignedBufState) {
	sortAlignedStates(buf)
	if len(buf) > 1 {
		w := 1
		for i := 1; i < len(buf); i++ {
			if buf[i] != buf[w-1] {
				buf[w] = buf[i]
				w++
			}
		}
		clear(buf[w:])
		buf = buf[:w]
	}
	for _, st := range buf {
		st.mu.RLock()
	}
	s.lockBuf = buf
}

func (s *scratchState) lockAligned1(a []*AlignedBuf) {
	buf := s.lockBuf[:0]
	for _, b := range a {
		if b != nil && b.state != nil {
			buf = append(buf, b.state)
		}
	}
	s.sortDedupAndRLock(buf)
}

func (s *scratchState) lockAligned2(a, b []*AlignedBuf) {
	buf := s.lockBuf[:0]
	for _, x := range a {
		if x != nil && x.state != nil {
			buf = append(buf, x.state)
		}
	}
	for _, x := range b {
		if x != nil && x.state != nil {
			buf = append(buf, x.state)
		}
	}
	s.sortDedupAndRLock(buf)
}

func (s *scratchState) lockAlignedUpdates(updates []AlignedParityUpdate, parity []*AlignedBuf) {
	buf := s.lockBuf[:0]
	for i := range updates {
		if updates[i].OldData != nil && updates[i].OldData.state != nil {
			buf = append(buf, updates[i].OldData.state)
		}
		if updates[i].NewData != nil && updates[i].NewData.state != nil {
			buf = append(buf, updates[i].NewData.state)
		}
	}
	for _, x := range parity {
		if x != nil && x.state != nil {
			buf = append(buf, x.state)
		}
	}
	s.sortDedupAndRLock(buf)
}

func (s *scratchState) unlockAligned() {
	for i := len(s.lockBuf) - 1; i >= 0; i-- {
		s.lockBuf[i].mu.RUnlock()
	}
	clear(s.lockBuf)
	s.lockBuf = s.lockBuf[:0]
}

// Scratch holds reusable C workspace + pointer/mask/update staging slabs for zero-allocation calls.
//
// Concurrency & lifetime rules:
//   - A Scratch instance is NOT safe for concurrent use by multiple goroutines simultaneously;
//     use one Scratch per worker goroutine (or a sync.Pool of *Scratch) when sharing a *Plan.
//   - Do not call Scratch.Close() concurrently with an in-flight Plan call using it.
//   - LocateReport.ErrorIndices returned by Locate, LocateBytes, Correct, or CorrectBytes with a
//     non-nil *Scratch aliases Scratch's internal buffer until the next Locate*/Correct* call or Close().
type Scratch struct {
	state *scratchState
}

// NewEmptyScratch creates an empty Scratch that grows lazily on first use.
func NewEmptyScratch() *Scratch {
	st := &scratchState{}
	runtime.SetFinalizer(st, (*scratchState).finalize)
	return &Scratch{state: st}
}

// NewScratch pre-allocates all C workspace and staging arrays for plan at shardBytes across OpAll
// (including full K update descriptor slots so any U <= K update batch performs 0 reallocations).
func NewScratch(plan *Plan, shardBytes int) (*Scratch, error) {
	if plan == nil {
		return nil, fmt.Errorf("plan is nil: %w", ErrInvalidArgument)
	}
	return NewScratchOps(plan, shardBytes, OpAll, plan.OriginalCount())
}

// NewScratchOps pre-allocates Scratch for specific opMask and maxUpdates (0 hot-path reallocations
// for any update batch with len(updates) <= maxUpdates).
func NewScratchOps(plan *Plan, shardBytes int, opMask OpMask, maxUpdates uint32) (*Scratch, error) {
	if plan == nil {
		return nil, fmt.Errorf("plan is nil: %w", ErrInvalidArgument)
	}
	wsReq, err := plan.ScratchBytes(shardBytes, opMask, maxUpdates)
	if err != nil {
		return nil, err
	}
	k := int(plan.OriginalCount())
	r := int(plan.RecoveryCount())
	n := k + r

	uPre := 0
	if (opMask & OpUpdate) != 0 {
		uPre = int(maxUpdates)
		if uPre > k {
			uPre = k
		}
	}
	lockCap := n
	if r+2*uPre > lockCap {
		lockCap = r + 2*uPre
	}

	st := &scratchState{
		lockBuf: make([]*alignedBufState, 0, lockCap),
	}
	if _, _, err := st.ensureWsLocked(wsReq); err != nil {
		st.freeCSlabsLocked()
		return nil, err
	}
	if _, _, err := st.ensurePtrsALocked(n); err != nil {
		st.freeCSlabsLocked()
		return nil, err
	}
	if r > 0 {
		if _, _, err := st.ensurePtrsBLocked(r); err != nil {
			st.freeCSlabsLocked()
			return nil, err
		}
		if _, _, err := st.ensureErrIdxLocked(r); err != nil {
			st.freeCSlabsLocked()
			return nil, err
		}
	}
	if _, _, err := st.ensureErasedLocked(n); err != nil {
		st.freeCSlabsLocked()
		return nil, err
	}
	if uPre > 0 {
		if _, _, err := st.ensureUpdatesLocked(uPre); err != nil {
			st.freeCSlabsLocked()
			return nil, err
		}
	}
	if _, err := st.ensureScalarsLocked(); err != nil {
		st.freeCSlabsLocked()
		return nil, err
	}
	runtime.SetFinalizer(st, (*scratchState).finalize)
	return &Scratch{state: st}, nil
}

func (sc *Scratch) WorkspaceCapacity() int {
	if sc == nil || sc.state == nil {
		return 0
	}
	sc.state.mu.Lock()
	defer sc.state.mu.Unlock()
	return sc.state.wsCap
}

// UpdateCapacity returns the number of pre-allocated C CheetahParityUpdate descriptor slots in sc.
func (sc *Scratch) UpdateCapacity() int {
	if sc == nil || sc.state == nil {
		return 0
	}
	sc.state.mu.Lock()
	defer sc.state.mu.Unlock()
	return sc.state.updCap
}

// CAllocCount returns the cumulative number of C workspace/staging slab allocations performed on sc.
func (sc *Scratch) CAllocCount() int {
	if sc == nil || sc.state == nil {
		return 0
	}
	sc.state.mu.Lock()
	defer sc.state.mu.Unlock()
	return sc.state.cAllocCount
}

func (sc *Scratch) Close() {
	if sc == nil || sc.state == nil {
		return
	}
	sc.state.close()
}

func acquireScratch(sc *Scratch) (*scratchState, bool, error) {
	if sc == nil {
		tmp := &scratchState{}
		tmp.mu.Lock()
		return tmp, true, nil
	}
	if sc.state == nil {
		return nil, false, fmt.Errorf("invalid scratch: %w", ErrInvalidArgument)
	}
	sc.state.mu.Lock()
	if sc.state.closed {
		sc.state.mu.Unlock()
		return nil, false, fmt.Errorf("scratch is closed: %w", ErrInvalidArgument)
	}
	return sc.state, false, nil
}

func releaseScratch(st *scratchState, isTemp bool) {
	if isTemp {
		st.freeCSlabsLocked()
	}
	st.mu.Unlock()
}

// ============================================================================
// Plan — Immutable Lock-Free Reed-Solomon Codec Plan (CHEETAH_2.0)
// ============================================================================

type planState struct {
	mu        sync.RWMutex
	raw       *C.CheetahPlan
	k         uint32
	r         uint32
	g         int
	poolOwner *threadPoolState // immutable reference to acquired *threadPoolState (W4-P0-17)
}

func (s *planState) finalize() {
	s.close()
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
	if s.poolOwner != nil {
		s.poolOwner.releaseFromPlan()
		s.poolOwner = nil
	}
}

// Plan wraps an immutable, lock-free C CheetahPlan handle.
//
// Concurrency rules: A *Plan is safe for concurrent calls across multiple goroutines
// provided each concurrent call supplies its own per-goroutine *Scratch (or nil) and
// mutually disjoint writable output shard buffers.
type Plan struct {
	state *planState
}

// NewPlan creates a reusable CheetahPlan for (originalCount, recoveryCount).
// Pass opts == nil for Cheetah's canonical defaults (Auto engine, Auto ISA, 1T, HintShardBytes=0).
func NewPlan(originalCount, recoveryCount uint32, opts *Options) (*Plan, error) {
	var rawPlan *C.CheetahPlan
	var rc C.CheetahResult
	var poolSt *threadPoolState

	if opts == nil {
		rc = C.cheetah_plan_create(C.uint32_t(originalCount), C.uint32_t(recoveryCount), nil, &rawPlan)
	} else {
		if opts.AutoThreads && opts.NumThreads > 1 {
			return nil, fmt.Errorf("ambiguous Options: AutoThreads cannot be combined with NumThreads=%d (> 1): %w", opts.NumThreads, ErrInvalidArgument)
		}
		cOpts := C.cheetah_options_default()
		cOpts.engine = C.CheetahEngine(opts.Engine)
		cOpts.cpu_isa = C.CheetahCpuIsa(opts.CpuIsa)
		if opts.AutoThreads {
			cOpts.num_threads = 0
		} else if opts.NumThreads >= 1 {
			cOpts.num_threads = C.uint32_t(opts.NumThreads)
		}
		cOpts.spin_hold_us = C.uint32_t(opts.SpinHoldUs)
		cOpts.nt_policy = C.CheetahNtPolicy(opts.NtPolicy)
		cOpts.hint_shard_bytes = C.uint32_t(opts.HintShardBytes)
		if opts.Pool != nil {
			acquiredState := opts.Pool.state
			if acquiredState == nil {
				return nil, fmt.Errorf("invalid ThreadPool: %w", ErrInvalidArgument)
			}
			poolRaw, err := acquiredState.acquireForPlan()
			if err != nil {
				return nil, err
			}
			cOpts.pool = poolRaw
			poolSt = acquiredState
			rc = C.cheetah_plan_create(C.uint32_t(originalCount), C.uint32_t(recoveryCount), &cOpts, &rawPlan)
			if rc != C.CHEETAH_SUCCESS {
				acquiredState.releaseFromPlan()
				poolSt = nil
			}
		} else {
			rc = C.cheetah_plan_create(C.uint32_t(originalCount), C.uint32_t(recoveryCount), &cOpts, &rawPlan)
		}
	}
	if err := checkResult(rc, "cheetah_plan_create"); err != nil {
		return nil, err
	}
	g := int(C.cheetah_plan_granularity(rawPlan))
	if g <= 0 {
		g = 1
	}
	st := &planState{
		raw:       rawPlan,
		k:         uint32(C.cheetah_plan_original_count(rawPlan)),
		r:         uint32(C.cheetah_plan_recovery_count(rawPlan)),
		g:         g,
		poolOwner: poolSt,
	}
	runtime.SetFinalizer(st, (*planState).finalize)
	return &Plan{state: st}, nil
}

func (p *Plan) Close() {
	if p == nil || p.state == nil {
		return
	}
	p.state.close()
}

func (p *Plan) OriginalCount() uint32 {
	if p == nil || p.state == nil {
		return 0
	}
	return p.state.k
}

func (p *Plan) RecoveryCount() uint32 {
	if p == nil || p.state == nil {
		return 0
	}
	return p.state.r
}

func (p *Plan) TotalCount() uint32 {
	if p == nil || p.state == nil {
		return 0
	}
	return p.state.k + p.state.r
}

func (p *Plan) Granularity() int {
	if p == nil || p.state == nil {
		return 0
	}
	return p.state.g
}

func (p *Plan) NumThreads() uint32 {
	if p == nil || p.state == nil {
		return 0
	}
	p.state.mu.RLock()
	defer p.state.mu.RUnlock()
	if p.state.raw == nil {
		return 0
	}
	return uint32(C.cheetah_plan_num_threads(p.state.raw))
}

func (p *Plan) Engine() Engine {
	if p == nil || p.state == nil {
		return EngineAuto
	}
	p.state.mu.RLock()
	defer p.state.mu.RUnlock()
	if p.state.raw == nil {
		return EngineAuto
	}
	return Engine(C.cheetah_plan_engine(p.state.raw))
}

func (p *Plan) ISA() CpuIsa {
	if p == nil || p.state == nil {
		return CpuIsaAuto
	}
	p.state.mu.RLock()
	defer p.state.mu.RUnlock()
	if p.state.raw == nil {
		return CpuIsaAuto
	}
	return CpuIsa(C.cheetah_plan_isa(p.state.raw))
}

func (p *Plan) EngineDetail() string {
	if p == nil || p.state == nil {
		return ""
	}
	p.state.mu.RLock()
	defer p.state.mu.RUnlock()
	if p.state.raw == nil {
		return ""
	}
	return C.GoString(C.cheetah_plan_engine_detail(p.state.raw))
}

func (p *Plan) validatePlanShardBytesLocked(shardBytes int) error {
	if err := validatePositiveShardBytes(shardBytes); err != nil {
		return err
	}
	if p.state.g > 1 && shardBytes%p.state.g != 0 {
		return fmt.Errorf("shardBytes %d not divisible by granularity %d: %w", shardBytes, p.state.g, ErrInvalidSize)
	}
	return nil
}

func (p *Plan) scratchBytesWithLocked(st *scratchState, shardBytes int, opMask OpMask, maxUpdates uint32) (int, error) {
	// Mirror native C cheetah_plan_scratch_bytes validation order: opMask & maxUpdates BEFORE shardBytes.
	if opMask == 0 || (opMask&^OpAll) != 0 {
		return 0, fmt.Errorf("invalid opMask 0x%x: %w", uint32(opMask), ErrInvalidArgument)
	}
	if (opMask&OpUpdate) != 0 && maxUpdates > p.state.k {
		return 0, fmt.Errorf("maxUpdates %d > originalCount %d: %w", maxUpdates, p.state.k, ErrInvalidArgument)
	}
	if err := p.validatePlanShardBytesLocked(shardBytes); err != nil {
		return 0, err
	}
	if st != nil {
		sc, err := st.ensureScalarsLocked()
		if err != nil {
			return 0, err
		}
		sc.out_bytes = 0
		rc := C.cheetah_plan_scratch_bytes(
			p.state.raw,
			C.size_t(shardBytes),
			C.uint32_t(opMask),
			C.uint32_t(maxUpdates),
			&sc.out_bytes,
		)
		if err := checkResult(rc, "cheetah_plan_scratch_bytes"); err != nil {
			return 0, err
		}
		return sizeToInt(sc.out_bytes)
	}
	var out C.size_t
	rc := C.cheetah_plan_scratch_bytes(
		p.state.raw,
		C.size_t(shardBytes),
		C.uint32_t(opMask),
		C.uint32_t(maxUpdates),
		&out,
	)
	if err := checkResult(rc, "cheetah_plan_scratch_bytes"); err != nil {
		return 0, err
	}
	return sizeToInt(out)
}

func (p *Plan) scratchBytesLocked(shardBytes int, opMask OpMask, maxUpdates uint32) (int, error) {
	return p.scratchBytesWithLocked(nil, shardBytes, opMask, maxUpdates)
}

// ScratchBytes returns exact scratch workspace bytes required for opMask and maxUpdates (validating maxUpdates <= K, C-8).
func (p *Plan) ScratchBytes(shardBytes int, opMask OpMask, maxUpdates uint32) (int, error) {
	if p == nil || p.state == nil {
		return 0, fmt.Errorf("plan is nil: %w", ErrInvalidArgument)
	}
	p.state.mu.RLock()
	defer p.state.mu.RUnlock()
	defer runtime.KeepAlive(p.state)
	if p.state.raw == nil {
		return 0, fmt.Errorf("plan is closed: %w", ErrInvalidArgument)
	}
	return p.scratchBytesLocked(shardBytes, opMask, maxUpdates)
}

// UpdateWorkspaceBytes is a convenience helper forwarding to p.ScratchBytes(shardBytes, OpUpdate, maxUpdates).
func (p *Plan) UpdateWorkspaceBytes(shardBytes int, maxUpdates uint32) (int, error) {
	return p.ScratchBytes(shardBytes, OpUpdate, maxUpdates)
}

// AlignedParityUpdate describes one AlignedBuf shard mutation for Plan.UpdateParity.
type AlignedParityUpdate struct {
	OriginalIndex uint32
	OldData       *AlignedBuf // nil => NewData holds precomputed XOR delta
	NewData       *AlignedBuf
}

func AlignedReplaceUpdate(originalIndex uint32, oldData, newData *AlignedBuf) AlignedParityUpdate {
	return AlignedParityUpdate{OriginalIndex: originalIndex, OldData: oldData, NewData: newData}
}

func AlignedDeltaUpdate(originalIndex uint32, delta *AlignedBuf) AlignedParityUpdate {
	return AlignedParityUpdate{OriginalIndex: originalIndex, OldData: nil, NewData: delta}
}

// Encode performs systematic encoding over AlignedBuf slices (0 allocs/op with reused Scratch).
func (p *Plan) Encode(shardBytes int, data []*AlignedBuf, parity []*AlignedBuf, scratch *Scratch) error {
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

	st.lockAligned2(data, parity)
	defer st.unlockAligned()

	for i := 0; i < k; i++ {
		ptr, err := data[i].validateShardLocked(shardBytes)
		if err != nil {
			return err
		}
		origPtrs[i] = ptr
	}
	for j := 0; j < r; j++ {
		ptr, err := parity[j].validateShardLocked(shardBytes)
		if err != nil {
			return err
		}
		parPtrs[j] = ptr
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

// Verify checks intact stripe parity over AlignedBuf slices, returning (true, nil) when valid
// and (false, nil) when corrupted (C-33, 0 allocs/op with reused Scratch).
func (p *Plan) Verify(shardBytes int, data []*AlignedBuf, parity []*AlignedBuf, scratch *Scratch) (bool, error) {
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
	if err := p.validatePlanShardBytesLocked(shardBytes); err != nil {
		return false, err
	}

	st.lockAligned2(data, parity)
	defer st.unlockAligned()

	// Validate data shard buffers before R == 0 check, aligning R == 0 error precedence with VerifyBytes (P2 #18).
	for i := 0; i < k; i++ {
		if _, err := data[i].validateShardLocked(shardBytes); err != nil {
			return false, err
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

	for i := 0; i < k; i++ {
		origPtrs[i] = data[i].state.ptr
	}
	for j := 0; j < r; j++ {
		ptr, err := parity[j].validateShardLocked(shardBytes)
		if err != nil {
			return false, err
		}
		parPtrs[j] = ptr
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

// Recover performs unified erasure recovery over shards[0..K+R] and erased[0..K+R] (true = erased).
func (p *Plan) Recover(shardBytes int, shards []*AlignedBuf, erased []bool, flags RecoverFlags, scratch *Scratch) error {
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
	if err := p.validatePlanShardBytesLocked(shardBytes); err != nil {
		return err
	}

	st.lockAligned1(shards)
	defer st.unlockAligned()

	// Unified C-5 preflight order: (1) validate present shards, (2) check missing > R, (3) stage outputs.
	missing := 0
	for i := 0; i < n; i++ {
		if erased[i] {
			missing++
		} else if _, err := shards[i].validateShardLocked(shardBytes); err != nil {
			return err
		}
	}
	if missing > r {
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

	recAll := (flags & RecoverAll) != 0
	for i := 0; i < n; i++ {
		if erased[i] {
			erArr[i] = 1
			if i < k || recAll {
				ptr, err := shards[i].validateShardLocked(shardBytes)
				if err != nil {
					return err
				}
				shPtrs[i] = ptr
			} else {
				shPtrs[i] = nil
			}
		} else {
			erArr[i] = 0
			shPtrs[i] = shards[i].state.ptr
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

// LocateInto performs read-only error location over AlignedBuf shards, writing indices into dst.
func (p *Plan) LocateInto(shardBytes int, shards []*AlignedBuf, erased []bool, dst []uint32, scratch *Scratch) (LocateSummary, error) {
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
	if err := p.validatePlanShardBytesLocked(shardBytes); err != nil {
		return LocateSummary{}, err
	}

	st.lockAligned1(shards)
	defer st.unlockAligned()

	missing := 0
	for i := 0; i < n; i++ {
		if len(erased) > 0 && erased[i] {
			missing++
		} else if _, err := shards[i].validateShardLocked(shardBytes); err != nil {
			return LocateSummary{}, err
		}
	}
	if missing > r {
		return LocateSummary{}, ErrNeedMoreData
	}
	if r == 0 {
		return LocateSummary{}, ErrUnsupported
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

	for i := 0; i < n; i++ {
		if len(erased) > 0 && erased[i] {
			erArr[i] = 1
			shPtrs[i] = nil
		} else {
			erArr[i] = 0
			shPtrs[i] = shards[i].state.ptr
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

// Locate performs read-only error location returning a LocateReport (0 allocs/op when scratch != nil).
//
// Warning: When scratch != nil, LocateReport.ErrorIndices aliases scratch's internal buffer and is
// overwritten by subsequent Locate*/Correct* calls on the same Scratch.
func (p *Plan) Locate(shardBytes int, shards []*AlignedBuf, erased []bool, scratch *Scratch) (LocateReport, error) {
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
			sum, err := p.LocateInto(shardBytes, shards, erased, dst, scratch)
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
	sum, err := p.LocateInto(shardBytes, shards, erased, dst, scratch)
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

// Correct performs joint errors-and-erasures correction over AlignedBuf shards (0 allocs/op with Scratch).
//
// Warning: When scratch != nil, LocateReport.ErrorIndices aliases scratch's internal buffer and is
// overwritten by subsequent Locate*/Correct* calls on the same Scratch.
func (p *Plan) Correct(shardBytes int, shards []*AlignedBuf, erased []bool, flags CorrectFlags, scratch *Scratch) (LocateReport, error) {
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
	// Mirror native C cheetah_plan_correct C-5 precedence: present shard sizes BEFORE flags!
	if err := p.validatePlanShardBytesLocked(shardBytes); err != nil {
		return LocateReport{}, err
	}

	st.lockAligned1(shards)
	defer st.unlockAligned()

	missing := 0
	for i := 0; i < n; i++ {
		if len(erased) > 0 && erased[i] {
			missing++
		} else if _, err := shards[i].validateShardLocked(shardBytes); err != nil {
			return LocateReport{}, err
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

	corrAll := (flags & CorrectAll) != 0
	for i := 0; i < n; i++ {
		if len(erased) > 0 && erased[i] {
			erArr[i] = 1
			if i < k || corrAll {
				ptr, err := shards[i].validateShardLocked(shardBytes)
				if err != nil {
					return LocateReport{}, err
				}
				shPtrs[i] = ptr
			} else {
				shPtrs[i] = nil
			}
		} else {
			erArr[i] = 0
			shPtrs[i] = shards[i].state.ptr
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

// UpdateParity performs unified incremental parity updates over AlignedBuf slices (C-27, 0 allocs/op
// when using a Scratch pre-allocated with maxUpdates >= len(updates)).
func (p *Plan) UpdateParity(shardBytes int, updates []AlignedParityUpdate, parity []*AlignedBuf, scratch *Scratch) error {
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
	if err := p.validatePlanShardBytesLocked(shardBytes); err != nil {
		return err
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

	st.lockAlignedUpdates(updates, parity)
	defer st.unlockAligned()

	for i, u := range updates {
		if u.OriginalIndex >= p.state.k {
			return fmt.Errorf("update[%d] index %d >= %d: %w", i, u.OriginalIndex, k, ErrInvalidArgument)
		}
		newPtr, err := u.NewData.validateShardLocked(shardBytes)
		if err != nil {
			return err
		}
		var oldPtr unsafe.Pointer
		if u.OldData != nil {
			oldPtr, err = u.OldData.validateShardLocked(shardBytes)
			if err != nil {
				return err
			}
		}
		cUpds[i] = C.CheetahParityUpdate{
			old_data:       oldPtr,
			new_data:       newPtr,
			original_index: C.uint32_t(u.OriginalIndex),
		}
	}
	for j := 0; j < r; j++ {
		ptr, err := parity[j].validateShardLocked(shardBytes)
		if err != nil {
			return err
		}
		parPtrs[j] = ptr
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


func scrubReportFromC(c *C.CheetahScrubReport) ScrubReport {
	return ScrubReport{
		BlocksTotal:         int(c.blocks_total),
		BlocksVerifiedClean: int(c.blocks_verified_clean),
		BlocksHealed:        int(c.blocks_healed),
		TagsRegenerated:     int(c.tags_regenerated),
		UncorrectableBlocks: int(c.uncorrectable_blocks),
		BytesRewritten:      uint64(c.bytes_rewritten),
		CulpritShardMaskLo:  uint64(c.culprit_shard_mask_lo),
		CulpritShardCount:   uint32(c.culprit_shard_count),
		WitnessMode:         uint32(c.witness_mode),
	}
}

func (p *Plan) validateScrubTotalTagsLocked(shardBytes, blockBytes int) (int, error) {
	if p.state.r == 0 {
		return 0, ErrUnsupported
	}
	if err := p.validatePlanShardBytesLocked(shardBytes); err != nil {
		return 0, err
	}
	effBlk := blockBytes
	if effBlk == 0 {
		effBlk = ScrubDefaultBlockBytes
	}
	gran := p.state.g
	if effBlk < ScrubMinBlockBytes || effBlk > ScrubMaxBlockBytes ||
		(effBlk&(effBlk-1)) != 0 || (gran > 1 && effBlk%gran != 0) ||
		effBlk > shardBytes || shardBytes%effBlk != 0 {
		return 0, fmt.Errorf("invalid scrub blockBytes %d for shardBytes %d: %w", blockBytes, shardBytes, ErrInvalidSize)
	}
	numBlocks := shardBytes / effBlk
	n := int(p.state.k + p.state.r)
	if n > 0 && numBlocks > maxInt/n {
		return 0, fmt.Errorf("total scrub blocks overflow: %w", ErrInvalidSize)
	}
	return n * numBlocks, nil
}

func (p *Plan) scrubScratchBytesWithLocked(st *scratchState, shardBytes, blockBytes int, flags ScrubFlags) (int, error) {
	const allowedScrubFlags = ScrubVerifyOnly | ScrubDataOnly | ScrubAllowUnverifiedRPromotion
	if (flags &^ allowedScrubFlags) != 0 {
		return 0, fmt.Errorf("invalid scrub flags 0x%x: %w", uint32(flags), ErrInvalidArgument)
	}
	if p.state.r == 0 {
		return 0, ErrUnsupported
	}
	if _, err := p.validateScrubTotalTagsLocked(shardBytes, blockBytes); err != nil {
		return 0, err
	}
	if st != nil {
		sc, err := st.ensureScalarsLocked()
		if err != nil {
			return 0, err
		}
		sc.out_bytes = 0
		rc := C.cheetah_plan_scrub_scratch_bytes(
			p.state.raw,
			C.size_t(shardBytes),
			C.size_t(blockBytes),
			C.uint32_t(flags),
			&sc.out_bytes,
		)
		if err := checkResult(rc, "cheetah_plan_scrub_scratch_bytes"); err != nil {
			return 0, err
		}
		return sizeToInt(sc.out_bytes)
	}
	var out C.size_t
	rc := C.cheetah_plan_scrub_scratch_bytes(
		p.state.raw,
		C.size_t(shardBytes),
		C.size_t(blockBytes),
		C.uint32_t(flags),
		&out,
	)
	if err := checkResult(rc, "cheetah_plan_scrub_scratch_bytes"); err != nil {
		return 0, err
	}
	return sizeToInt(out)
}

// ScrubScratchBytes returns exact workspace bytes required by ScrubExtents / ScrubExtentsBytes.
func (p *Plan) ScrubScratchBytes(shardBytes, blockBytes int, flags ScrubFlags) (int, error) {
	if p == nil || p.state == nil {
		return 0, fmt.Errorf("plan is nil: %w", ErrInvalidArgument)
	}
	p.state.mu.RLock()
	defer p.state.mu.RUnlock()
	defer runtime.KeepAlive(p.state)
	if p.state.raw == nil {
		return 0, fmt.Errorf("plan is closed: %w", ErrInvalidArgument)
	}
	return p.scrubScratchBytesWithLocked(nil, shardBytes, blockBytes, flags)
}

// WitnessGenerate computes 128-bit domain-separated sub-block witness tags across all K+R AlignedBuf shards.
func (p *Plan) WitnessGenerate(stripeID uint64, shardBytes, blockBytes int, shards []*AlignedBuf, outTags []Witness128, scratch *Scratch) error {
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
	st.lockAligned1(shards)
	defer st.unlockAligned()
	for i := 0; i < n; i++ {
		ptr, err := shards[i].validateShardLocked(shardBytes)
		if err != nil {
			return err
		}
		shPtrs[i] = ptr
	}
	defer func() {
		clear(shPtrs)
		st.pin.Unpin()
	}()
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

// ScrubExtents audits and heals sub-block silent bit-rot across all K+R AlignedBuf shards.
// Pass tagsInOut == nil for Mode B witness-free 2-pass scrubbing, or len(tagsInOut) >= N*(S/B) for Mode A.
func (p *Plan) ScrubExtents(stripeID uint64, shardBytes, blockBytes int, shards []*AlignedBuf, tagsInOut []Witness128, flags ScrubFlags, scratch *Scratch) (ScrubReport, error) {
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
	st.lockAligned1(shards)
	defer st.unlockAligned()
	for i := 0; i < n; i++ {
		ptr, err := shards[i].validateShardLocked(shardBytes)
		if err != nil {
			return ScrubReport{}, err
		}
		shPtrs[i] = ptr
	}
	defer func() {
		clear(shPtrs)
		st.pin.Unpin()
	}()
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
