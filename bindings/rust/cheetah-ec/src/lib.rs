//! Safe, zero-copy Rust bindings for Cheetah-RS (`CHEETAH_2.0`) MDS Reed-Solomon erasure coding,
//! shard-level error correction (`Shard-EC`), and incremental `O(R * S)` parity updates.
//!
//! - Zero third-party runtime dependencies (wraps [`cheetah_sys`] directly).
//! - Arbitrary 1-byte aligned caller slices (`&[u8]`, `&mut [u8]`, `Vec<u8>`, [`AlignedBuf`])
//!   and arbitrary shard sizes `S > 0` divisible by [`Plan::granularity`] (`1` for `GF(2^8)`,
//!   `2` for `GF(2^16)`, `4` for `GF(2^32)`).
//! - Zero hot-path heap allocations when reusing a caller-owned [`Scratch`] (including
//!   zero-allocation borrowed `&[u32]` [`LocateReport`] and [`Plan::locate_into`]).
//! - Immutable, lock-free [`Plan`] (`Send + Sync`) with optional shared [`ThreadPool`].
//! - Drop-in Solana Agave / `reed-solomon-erasure` adapter in [`compat::ShredCoder`].

pub use cheetah_sys as sys;

pub mod compat;

use std::ffi::{c_void, CStr};
use std::fmt;
use std::marker::PhantomData;
use std::ops::{Deref, DerefMut};
use std::ptr::{self, NonNull};
use std::slice;
use std::sync::Arc;

/// Minimum required alignment in bytes for C workspaces (`64`).
pub const ALIGNMENT: usize = sys::CHEETAH_ALIGNMENT;

/// Maximum supported total shards `K + R` (`16,777,216`).
pub const MAX_SHARDS: u32 = sys::CHEETAH_MAX_SHARDS;

/// Maximum valid `shard_bytes` (`usize::MAX / 4`).
pub const MAX_SHARD_BYTES: usize = usize::MAX / 4;

/// Sentinel for [`Options::spin_hold_us`] / [`ThreadPool::new`] disabling worker idle spin (`0 us`).
pub const SPIN_HOLD_OFF: u32 = sys::CHEETAH_SPIN_HOLD_OFF;

// Operation bitmask constants for `Plan::scratch_bytes` / `Scratch::for_plan_ops`.
pub const OP_ENCODE: u32 = sys::CHEETAH_OP_ENCODE;
pub const OP_RECOVER: u32 = sys::CHEETAH_OP_RECOVER;
pub const OP_VERIFY: u32 = sys::CHEETAH_OP_VERIFY;
pub const OP_LOCATE: u32 = sys::CHEETAH_OP_LOCATE;
pub const OP_CORRECT: u32 = sys::CHEETAH_OP_CORRECT;
pub const OP_UPDATE: u32 = sys::CHEETAH_OP_UPDATE;
pub const OP_ALL: u32 = sys::CHEETAH_OP_ALL;

// Flags for `Plan::recover_with_flags` and `Plan::correct`.
pub const RECOVER_DATA_ONLY: u32 = sys::CHEETAH_RECOVER_DATA_ONLY;
pub const RECOVER_ALL: u32 = sys::CHEETAH_RECOVER_ALL;
pub const CORRECT_DATA_ONLY: u32 = sys::CHEETAH_CORRECT_DATA_ONLY;
pub const CORRECT_ALL: u32 = sys::CHEETAH_CORRECT_ALL;
pub const CORRECT_COLLABORATIVE_IRS: u32 = sys::CHEETAH_CORRECT_COLLABORATIVE_IRS;
pub const FLAG_PREVALIDATED: u32 = sys::CHEETAH_FLAG_PREVALIDATED;

/// Error codes mapped 1-to-1 from `CHEETAH_2.0` `CheetahResult`.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum Error {
    NeedMoreData,
    InvalidArgument,
    InvalidCounts,
    InvalidSize,
    BadAlignment,
    WorkspaceTooSmall,
    Unsupported,
    PlatformUnsupported,
    OutOfMemory,
    InternalError,
    Uncorrectable,
    Unknown(i32),
}

impl Error {
    pub fn from_raw(code: sys::CheetahResult) -> Result<(), Self> {
        match code {
            sys::CHEETAH_SUCCESS => Ok(()),
            sys::CHEETAH_NEED_MORE_DATA => Err(Self::NeedMoreData),
            sys::CHEETAH_INVALID_ARGUMENT => Err(Self::InvalidArgument),
            sys::CHEETAH_INVALID_COUNTS => Err(Self::InvalidCounts),
            sys::CHEETAH_INVALID_SIZE => Err(Self::InvalidSize),
            sys::CHEETAH_BAD_ALIGNMENT => Err(Self::BadAlignment),
            sys::CHEETAH_WORKSPACE_TOO_SMALL => Err(Self::WorkspaceTooSmall),
            sys::CHEETAH_UNSUPPORTED => Err(Self::Unsupported),
            sys::CHEETAH_PLATFORM_UNSUPPORTED => Err(Self::PlatformUnsupported),
            sys::CHEETAH_OUT_OF_MEMORY => Err(Self::OutOfMemory),
            sys::CHEETAH_INTERNAL_ERROR => Err(Self::InternalError),
            sys::CHEETAH_UNCORRECTABLE => Err(Self::Uncorrectable),
            other => Err(Self::Unknown(other)),
        }
    }

    pub fn to_raw(self) -> sys::CheetahResult {
        match self {
            Self::NeedMoreData => sys::CHEETAH_NEED_MORE_DATA,
            Self::InvalidArgument => sys::CHEETAH_INVALID_ARGUMENT,
            Self::InvalidCounts => sys::CHEETAH_INVALID_COUNTS,
            Self::InvalidSize => sys::CHEETAH_INVALID_SIZE,
            Self::BadAlignment => sys::CHEETAH_BAD_ALIGNMENT,
            Self::WorkspaceTooSmall => sys::CHEETAH_WORKSPACE_TOO_SMALL,
            Self::Unsupported => sys::CHEETAH_UNSUPPORTED,
            Self::PlatformUnsupported => sys::CHEETAH_PLATFORM_UNSUPPORTED,
            Self::OutOfMemory => sys::CHEETAH_OUT_OF_MEMORY,
            Self::InternalError => sys::CHEETAH_INTERNAL_ERROR,
            Self::Uncorrectable => sys::CHEETAH_UNCORRECTABLE,
            Self::Unknown(code) => code,
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let ptr = unsafe { sys::cheetah_result_string(self.to_raw()) };
        if !ptr.is_null() {
            if let Ok(s) = unsafe { CStr::from_ptr(ptr) }.to_str() {
                return f.write_str(s);
            }
        }
        write!(f, "CheetahError({})", self.to_raw())
    }
}

impl std::error::Error for Error {}

/// Engine selection policy (`CHEETAH_2.0`).
#[derive(Debug, Copy, Clone, Eq, PartialEq, Default)]
pub enum Engine {
    #[default]
    Auto,
    Direct,
    Gf256Lch,
    PhiLch16,
    PhiLch32,
}

impl Engine {
    pub fn to_raw(self) -> sys::CheetahEngine {
        match self {
            Self::Auto => sys::CHEETAH_ENGINE_AUTO,
            Self::Direct => sys::CHEETAH_ENGINE_DIRECT,
            Self::Gf256Lch => sys::CHEETAH_ENGINE_GF256_LCH,
            Self::PhiLch16 => sys::CHEETAH_ENGINE_PHILCH16,
            Self::PhiLch32 => sys::CHEETAH_ENGINE_PHILCH32,
        }
    }

    pub fn from_raw(raw: sys::CheetahEngine) -> Self {
        match raw {
            sys::CHEETAH_ENGINE_DIRECT => Self::Direct,
            sys::CHEETAH_ENGINE_GF256_LCH => Self::Gf256Lch,
            sys::CHEETAH_ENGINE_PHILCH16 => Self::PhiLch16,
            sys::CHEETAH_ENGINE_PHILCH32 => Self::PhiLch32,
            _ => Self::Auto,
        }
    }

    pub fn name(self) -> &'static str {
        let ptr = unsafe { sys::cheetah_engine_name(self.to_raw()) };
        if ptr.is_null() {
            return "UNKNOWN";
        }
        unsafe { CStr::from_ptr(ptr) }.to_str().unwrap_or("UNKNOWN")
    }
}

impl fmt::Display for Engine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// CPU SIMD/scalar execution backend (`CHEETAH_2.0`, 9 concrete ISAs + `Auto`).
#[derive(Debug, Copy, Clone, Eq, PartialEq, Default)]
pub enum CpuIsa {
    #[default]
    Auto,
    Scalar,
    Ssse3,
    Avx2,
    Avx2Gfni,
    Neon,
    Avx512Gfni,
    Avx512,
    NeonSha3,
    Sve2,
}

impl CpuIsa {
    pub const ALL_CONCRETE: [CpuIsa; 9] = [
        CpuIsa::Scalar,
        CpuIsa::Ssse3,
        CpuIsa::Avx2,
        CpuIsa::Avx2Gfni,
        CpuIsa::Neon,
        CpuIsa::Avx512Gfni,
        CpuIsa::Avx512,
        CpuIsa::NeonSha3,
        CpuIsa::Sve2,
    ];

    pub fn to_raw(self) -> sys::CheetahCpuIsa {
        match self {
            Self::Auto => sys::CHEETAH_ISA_AUTO,
            Self::Scalar => sys::CHEETAH_ISA_SCALAR,
            Self::Ssse3 => sys::CHEETAH_ISA_SSSE3,
            Self::Avx2 => sys::CHEETAH_ISA_AVX2,
            Self::Avx2Gfni => sys::CHEETAH_ISA_AVX2_GFNI,
            Self::Neon => sys::CHEETAH_ISA_NEON,
            Self::Avx512Gfni => sys::CHEETAH_ISA_AVX512_GFNI,
            Self::Avx512 => sys::CHEETAH_ISA_AVX512,
            Self::NeonSha3 => sys::CHEETAH_ISA_NEON_SHA3,
            Self::Sve2 => sys::CHEETAH_ISA_SVE2,
        }
    }

    pub fn from_raw(raw: sys::CheetahCpuIsa) -> Self {
        match raw {
            sys::CHEETAH_ISA_SCALAR => Self::Scalar,
            sys::CHEETAH_ISA_SSSE3 => Self::Ssse3,
            sys::CHEETAH_ISA_AVX2 => Self::Avx2,
            sys::CHEETAH_ISA_AVX2_GFNI => Self::Avx2Gfni,
            sys::CHEETAH_ISA_NEON => Self::Neon,
            sys::CHEETAH_ISA_AVX512_GFNI => Self::Avx512Gfni,
            sys::CHEETAH_ISA_AVX512 => Self::Avx512,
            sys::CHEETAH_ISA_NEON_SHA3 => Self::NeonSha3,
            sys::CHEETAH_ISA_SVE2 => Self::Sve2,
            _ => Self::Auto,
        }
    }

    pub fn name(self) -> &'static str {
        let ptr = unsafe { sys::cheetah_isa_name(self.to_raw()) };
        if ptr.is_null() {
            return "UNKNOWN";
        }
        unsafe { CStr::from_ptr(ptr) }.to_str().unwrap_or("UNKNOWN")
    }
}

impl fmt::Display for CpuIsa {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Non-temporal streaming store policy (`CHEETAH_2.0`).
#[derive(Debug, Copy, Clone, Eq, PartialEq, Default)]
pub enum NtPolicy {
    #[default]
    Auto,
    Off,
    Always,
}

impl NtPolicy {
    pub fn to_raw(self) -> sys::CheetahNtPolicy {
        match self {
            Self::Auto => sys::CHEETAH_NT_AUTO,
            Self::Off => sys::CHEETAH_NT_OFF,
            Self::Always => sys::CHEETAH_NT_ALWAYS,
        }
    }
}

/// Reusable shared worker thread pool (`Send + Sync`) shareable across many [`Plan`]s.
pub struct ThreadPool {
    raw: NonNull<sys::CheetahThreadPool>,
}

// SAFETY: CheetahThreadPool uses lock-free atomic CAS leasing across concurrent callers.
unsafe impl Send for ThreadPool {}
unsafe impl Sync for ThreadPool {}

impl ThreadPool {
    /// Create a shared worker thread pool (`num_threads == 0` auto-tunes; `spin_hold_us == 0`
    /// uses default `1,500 us`; [`SPIN_HOLD_OFF`] disables worker spinning).
    pub fn new(num_threads: u32, spin_hold_us: u32) -> Result<Self, Error> {
        let mut ptr: *mut sys::CheetahThreadPool = ptr::null_mut();
        let rc = unsafe { sys::cheetah_thread_pool_create(num_threads, spin_hold_us, &mut ptr) };
        Error::from_raw(rc)?;
        let raw = NonNull::new(ptr).ok_or(Error::InternalError)?;
        Ok(Self { raw })
    }

    #[inline]
    pub fn num_threads(&self) -> u32 {
        unsafe { sys::cheetah_thread_pool_num_threads(self.raw.as_ptr()) }
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        unsafe { sys::cheetah_thread_pool_destroy(self.raw.as_ptr()) };
    }
}

impl fmt::Debug for ThreadPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ThreadPool")
            .field("num_threads", &self.num_threads())
            .finish()
    }
}

/// Configuration options for [`Plan`] creation.
#[derive(Debug, Clone)]
pub struct Options {
    pub engine: Engine,
    pub cpu_isa: CpuIsa,
    pub num_threads: u32,
    pub spin_hold_us: u32,
    pub nt_policy: NtPolicy,
    /// Optional expected shard size hint (`0` = dynamic per-call sizing, `C-3`).
    pub hint_shard_bytes: u32,
    /// Optional shared worker thread pool (guaranteed to outlive [`Plan`] via [`Arc`]).
    pub pool: Option<Arc<ThreadPool>>,
}

impl Default for Options {
    fn default() -> Self {
        Self::new()
    }
}

impl Options {
    pub fn new() -> Self {
        Self {
            engine: Engine::Auto,
            cpu_isa: CpuIsa::Auto,
            num_threads: 1,
            spin_hold_us: 0,
            nt_policy: NtPolicy::Auto,
            hint_shard_bytes: 0,
            pool: None,
        }
    }

    pub fn with_engine(mut self, engine: Engine) -> Self {
        self.engine = engine;
        self
    }

    pub fn with_cpu_isa(mut self, cpu_isa: CpuIsa) -> Self {
        self.cpu_isa = cpu_isa;
        self
    }

    pub fn with_num_threads(mut self, num_threads: u32) -> Self {
        self.num_threads = num_threads;
        self
    }

    pub fn with_spin_hold_us(mut self, spin_hold_us: u32) -> Self {
        self.spin_hold_us = spin_hold_us;
        self
    }

    pub fn with_nt_policy(mut self, nt_policy: NtPolicy) -> Self {
        self.nt_policy = nt_policy;
        self
    }

    pub fn with_hint_shard_bytes(mut self, hint_shard_bytes: u32) -> Self {
        self.hint_shard_bytes = hint_shard_bytes;
        self
    }

    pub fn with_pool(mut self, pool: Arc<ThreadPool>) -> Self {
        self.pool = Some(pool);
        self
    }

    fn to_raw(&self) -> sys::CheetahOptions {
        sys::CheetahOptions {
            engine: self.engine.to_raw(),
            cpu_isa: self.cpu_isa.to_raw(),
            num_threads: self.num_threads,
            spin_hold_us: self.spin_hold_us,
            nt_policy: self.nt_policy.to_raw(),
            hint_shard_bytes: self.hint_shard_bytes,
            pool: self
                .pool
                .as_ref()
                .map_or(ptr::null_mut(), |p| p.raw.as_ptr()),
        }
    }
}

/// Zero-allocation summary returned by [`Plan::locate_into`].
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct LocateSummary {
    pub written: usize,
    pub num_errors: u32,
    pub num_erasures: u32,
    pub truncated: bool,
}

/// Zero-allocation borrowed report returned by [`Plan::locate`] and [`Plan::correct`] (`C-8`).
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct LocateReport<'a> {
    pub error_indices: &'a [u32],
    pub num_errors: u32,
    pub num_erasures: u32,
    pub truncated: bool,
}

/// Single descriptor for [`Plan::update_parity`] (`24 B` C representation; unsorted & duplicate
/// indices are automatically sorted and coalesced by Cheetah).
#[derive(Debug, Copy, Clone)]
pub enum ParityUpdate<'a> {
    /// Compute `delta = old_data XOR new_data` and fold into parity.
    Replace {
        original_index: u32,
        old_data: &'a [u8],
        new_data: &'a [u8],
    },
    /// Fold caller-precomputed XOR `delta` into parity.
    Delta {
        original_index: u32,
        delta: &'a [u8],
    },
}

impl<'a> ParityUpdate<'a> {
    #[inline]
    pub fn replace(original_index: u32, old_data: &'a [u8], new_data: &'a [u8]) -> Self {
        Self::Replace {
            original_index,
            old_data,
            new_data,
        }
    }

    #[inline]
    pub fn delta(original_index: u32, delta: &'a [u8]) -> Self {
        Self::Delta {
            original_index,
            delta,
        }
    }

    #[inline]
    pub fn original_index(&self) -> u32 {
        match *self {
            Self::Replace { original_index, .. } | Self::Delta { original_index, .. } => {
                original_index
            }
        }
    }
}

/// Returns the fastest SIMD/scalar backend supported by both this binary and host CPU.
pub fn detected_isa() -> CpuIsa {
    CpuIsa::from_raw(unsafe { sys::cheetah_detected_isa() })
}

/// Enumerate every concrete [`CpuIsa`] backend supported on the current host CPU.
pub fn available_isas() -> Vec<CpuIsa> {
    let mut out = Vec::with_capacity(CpuIsa::ALL_CONCRETE.len());
    for &isa in &CpuIsa::ALL_CONCRETE {
        let raw_opts = Options::new().with_cpu_isa(isa).to_raw();
        let mut raw_plan: *mut sys::CheetahPlan = ptr::null_mut();
        let rc = unsafe { sys::cheetah_plan_create(2, 1, &raw_opts, &mut raw_plan) };
        if rc == sys::CHEETAH_SUCCESS {
            unsafe { sys::cheetah_plan_destroy(raw_plan) };
            out.push(isa);
        }
    }
    out
}

/// 64-byte aligned heap buffer backed by `cheetah_alloc_aligned` / `cheetah_free_aligned`.
pub struct AlignedBuf {
    ptr: NonNull<u8>,
    len: usize,
    capacity: usize,
}

unsafe impl Send for AlignedBuf {}
unsafe impl Sync for AlignedBuf {}

impl AlignedBuf {
    /// Allocate a zero-initialized 64-byte aligned buffer of `len` bytes.
    pub fn new(len: usize) -> Result<Self, Error> {
        if len == 0 {
            return Ok(Self {
                ptr: NonNull::dangling(),
                len: 0,
                capacity: 0,
            });
        }
        let raw = unsafe { sys::cheetah_alloc_aligned(len) } as *mut u8;
        let ptr = NonNull::new(raw).ok_or(Error::OutOfMemory)?;
        unsafe { ptr::write_bytes(ptr.as_ptr(), 0, len) };
        Ok(Self {
            ptr,
            len,
            capacity: len,
        })
    }

    /// Grow scratch buffer capacity to `>= min_len` **without** copying previous scratch contents (`C-8`).
    pub fn ensure_scratch(&mut self, min_len: usize) -> Result<(), Error> {
        if min_len <= self.capacity {
            self.len = self.len.max(min_len);
            return Ok(());
        }
        let raw = unsafe { sys::cheetah_alloc_aligned(min_len) } as *mut u8;
        let ptr = NonNull::new(raw).ok_or(Error::OutOfMemory)?;
        if self.capacity > 0 {
            unsafe { sys::cheetah_free_aligned(self.ptr.as_ptr().cast()) };
        }
        self.ptr = ptr;
        self.len = min_len;
        self.capacity = min_len;
        Ok(())
    }

    /// Ensure `self.len() >= min_len` (without redundant scratch memcpy on growth, `C-8`).
    #[inline]
    pub fn ensure_len(&mut self, min_len: usize) -> Result<(), Error> {
        self.ensure_scratch(min_len)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        if self.capacity == 0 {
            ptr::null()
        } else {
            self.ptr.as_ptr()
        }
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        if self.capacity == 0 {
            ptr::null_mut()
        } else {
            self.ptr.as_ptr()
        }
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
        }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.len == 0 {
            &mut []
        } else {
            unsafe { slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
        }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        if self.capacity > 0 {
            unsafe { sys::cheetah_free_aligned(self.ptr.as_ptr().cast()) };
        }
    }
}

impl Deref for AlignedBuf {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl DerefMut for AlignedBuf {
    fn deref_mut(&mut self) -> &mut [u8] {
        self.as_mut_slice()
    }
}

impl AsRef<[u8]> for AlignedBuf {
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl AsMut<[u8]> for AlignedBuf {
    fn as_mut(&mut self) -> &mut [u8] {
        self.as_mut_slice()
    }
}

impl fmt::Debug for AlignedBuf {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AlignedBuf")
            .field("len", &self.len)
            .field("capacity", &self.capacity)
            .finish()
    }
}

/// Reusable per-thread/per-call scratch state (`Send`, `!Sync`) enabling zero hot-path
/// heap allocations across all [`Plan`] calls.
pub struct Scratch {
    workspace: AlignedBuf,
    const_ptrs_a: Vec<*const c_void>,
    const_ptrs_b: Vec<*const c_void>,
    mut_ptrs_a: Vec<*mut c_void>,
    erased_u8: Vec<u8>,
    updates: Vec<sys::CheetahParityUpdate>,
    error_indices: Vec<u32>,
    _not_sync: PhantomData<*mut ()>,
}

unsafe impl Send for Scratch {}

impl Default for Scratch {
    fn default() -> Self {
        Self::new()
    }
}

impl Scratch {
    /// Construct an empty [`Scratch`] that grows lazily on first use.
    pub fn new() -> Self {
        Self {
            workspace: AlignedBuf {
                ptr: NonNull::dangling(),
                len: 0,
                capacity: 0,
            },
            const_ptrs_a: Vec::new(),
            const_ptrs_b: Vec::new(),
            mut_ptrs_a: Vec::new(),
            erased_u8: Vec::new(),
            updates: Vec::new(),
            error_indices: Vec::new(),
            _not_sync: PhantomData,
        }
    }

    /// Pre-allocate all C workspace and Rust staging buffers for `plan` at `shard_bytes` (`C-8`).
    pub fn for_plan(plan: &Plan, shard_bytes: usize) -> Result<Self, Error> {
        Self::for_plan_ops(plan, shard_bytes, OP_ALL, plan.original_count())
    }

    /// Pre-allocate scratch for specific `op_mask` (`OP_*` bitmask) and `max_updates`.
    pub fn for_plan_ops(
        plan: &Plan,
        shard_bytes: usize,
        op_mask: u32,
        max_updates: u32,
    ) -> Result<Self, Error> {
        plan.validate_shard_len(shard_bytes)?;
        let ws_bytes = plan.scratch_bytes(shard_bytes, op_mask, max_updates)?;
        let k = plan.original_count() as usize;
        let r = plan.recovery_count() as usize;
        let n = k + r;
        let mut workspace = AlignedBuf {
            ptr: NonNull::dangling(),
            len: 0,
            capacity: 0,
        };
        if ws_bytes > 0 {
            workspace.ensure_scratch(ws_bytes)?;
        }
        Ok(Self {
            workspace,
            const_ptrs_a: Vec::with_capacity(n),
            const_ptrs_b: Vec::with_capacity(r),
            mut_ptrs_a: Vec::with_capacity(n),
            erased_u8: Vec::with_capacity(n),
            updates: Vec::with_capacity((max_updates as usize).min(k.min(64))),
            error_indices: vec![0u32; r],
            _not_sync: PhantomData,
        })
    }

    #[inline]
    pub fn workspace_capacity(&self) -> usize {
        self.workspace.capacity
    }

    fn clear_transient(&mut self) {
        self.const_ptrs_a.clear();
        self.const_ptrs_b.clear();
        self.mut_ptrs_a.clear();
        self.erased_u8.clear();
        self.updates.clear();
    }

    fn workspace_args(&mut self, required: usize) -> Result<(*mut c_void, usize), Error> {
        if required == 0 {
            return Ok((ptr::null_mut(), 0));
        }
        self.workspace.ensure_scratch(required)?;
        Ok((self.workspace.as_mut_ptr().cast(), self.workspace.len()))
    }
}

impl fmt::Debug for Scratch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Scratch")
            .field("workspace_capacity", &self.workspace_capacity())
            .finish()
    }
}

/// Immutable, lock-free Reed-Solomon plan (`Send + Sync`, `CHEETAH_2.0`).
pub struct Plan {
    raw: NonNull<sys::CheetahPlan>,
    k: u32,
    r: u32,
    gran: usize,
    _pool_owner: Option<Arc<ThreadPool>>,
}

unsafe impl Send for Plan {}
unsafe impl Sync for Plan {}

impl Plan {
    /// Create an immutable [`Plan`] for `(original_count, recovery_count)` with default options
    /// (`Engine::Auto`, `CpuIsa::Auto`, `num_threads = 1`, `hint_shard_bytes = 0`).
    pub fn new(original_count: u32, recovery_count: u32) -> Result<Self, Error> {
        Self::with_options(original_count, recovery_count, &Options::default())
    }

    /// Create an immutable [`Plan`] with explicit [`Options`].
    pub fn with_options(
        original_count: u32,
        recovery_count: u32,
        options: &Options,
    ) -> Result<Self, Error> {
        let raw_opts = options.to_raw();
        let mut ptr: *mut sys::CheetahPlan = ptr::null_mut();
        let rc = unsafe {
            sys::cheetah_plan_create(original_count, recovery_count, &raw_opts, &mut ptr)
        };
        Error::from_raw(rc)?;
        let raw = NonNull::new(ptr).ok_or(Error::InternalError)?;
        let gran = unsafe { sys::cheetah_plan_granularity(raw.as_ptr()) };
        Ok(Self {
            raw,
            k: original_count,
            r: recovery_count,
            gran,
            _pool_owner: options.pool.clone(),
        })
    }

    #[inline]
    pub fn original_count(&self) -> u32 {
        self.k
    }

    #[inline]
    pub fn recovery_count(&self) -> u32 {
        self.r
    }

    #[inline]
    pub fn total_shards(&self) -> usize {
        (self.k as usize) + (self.r as usize)
    }

    #[inline]
    pub fn granularity(&self) -> usize {
        self.gran
    }

    #[inline]
    pub fn num_threads(&self) -> u32 {
        unsafe { sys::cheetah_plan_num_threads(self.raw.as_ptr()) }
    }

    #[inline]
    pub fn engine(&self) -> Engine {
        Engine::from_raw(unsafe { sys::cheetah_plan_engine(self.raw.as_ptr()) })
    }

    #[inline]
    pub fn isa(&self) -> CpuIsa {
        CpuIsa::from_raw(unsafe { sys::cheetah_plan_isa(self.raw.as_ptr()) })
    }

    pub fn engine_detail(&self) -> &str {
        let ptr = unsafe { sys::cheetah_plan_engine_detail(self.raw.as_ptr()) };
        if ptr.is_null() {
            return "";
        }
        unsafe { CStr::from_ptr(ptr) }.to_str().unwrap_or("")
    }

    #[inline]
    #[allow(clippy::manual_is_multiple_of)]
    pub fn validate_shard_len(&self, shard_bytes: usize) -> Result<(), Error> {
        if shard_bytes == 0 || shard_bytes > MAX_SHARD_BYTES || (shard_bytes % self.gran) != 0 {
            return Err(Error::InvalidSize);
        }
        Ok(())
    }

    /// Exact scratch workspace bytes required for `op_mask` (`OP_*` bitmask) and `max_updates`.
    pub fn scratch_bytes(
        &self,
        shard_bytes: usize,
        op_mask: u32,
        max_updates: u32,
    ) -> Result<usize, Error> {
        let mut out: usize = 0;
        let rc = unsafe {
            sys::cheetah_plan_scratch_bytes(
                self.raw.as_ptr(),
                shard_bytes,
                op_mask,
                max_updates,
                &mut out,
            )
        };
        Error::from_raw(rc)?;
        Ok(out)
    }

    /// Systematic encode: read `K` `data` shards and write `R` `parity` shards.
    pub fn encode<D: AsRef<[u8]>, P: AsMut<[u8]>>(
        &self,
        data: &[D],
        parity: &mut [P],
        scratch: &mut Scratch,
    ) -> Result<(), Error> {
        let k = self.k as usize;
        let r = self.r as usize;
        if data.len() != k || parity.len() != r {
            return Err(Error::InvalidCounts);
        }
        let s = data[0].as_ref().len();
        self.validate_shard_len(s)?;

        scratch.clear_transient();
        for d in data {
            let sl = d.as_ref();
            if sl.len() != s {
                scratch.clear_transient();
                return Err(Error::InvalidSize);
            }
            scratch.const_ptrs_a.push(sl.as_ptr().cast());
        }
        for p in parity.iter_mut() {
            let sl = p.as_mut();
            if sl.len() != s {
                scratch.clear_transient();
                return Err(Error::InvalidSize);
            }
            scratch.mut_ptrs_a.push(sl.as_mut_ptr().cast());
        }

        let req_ws = self.scratch_bytes(s, OP_ENCODE, 0)?;
        let (ws_ptr, ws_len) = scratch.workspace_args(req_ws)?;
        let par_ptr = if r == 0 {
            ptr::null()
        } else {
            scratch.mut_ptrs_a.as_ptr()
        };
        let rc = unsafe {
            sys::cheetah_plan_encode(
                self.raw.as_ptr(),
                s,
                scratch.const_ptrs_a.as_ptr(),
                par_ptr,
                ws_ptr,
                ws_len,
            )
        };
        scratch.clear_transient();
        Error::from_raw(rc)
    }

    /// Systematic encode when inputs are held as `&mut [D]` (`split_at_mut`).
    pub fn encode_mut_inputs<D: AsMut<[u8]>, P: AsMut<[u8]>>(
        &self,
        data: &mut [D],
        parity: &mut [P],
        scratch: &mut Scratch,
    ) -> Result<(), Error> {
        let k = self.k as usize;
        let r = self.r as usize;
        if data.len() != k || parity.len() != r {
            return Err(Error::InvalidCounts);
        }
        let s = data[0].as_mut().len();
        self.validate_shard_len(s)?;

        scratch.clear_transient();
        for d in data.iter_mut() {
            let sl = d.as_mut();
            if sl.len() != s {
                scratch.clear_transient();
                return Err(Error::InvalidSize);
            }
            scratch.const_ptrs_a.push(sl.as_ptr().cast());
        }
        for p in parity.iter_mut() {
            let sl = p.as_mut();
            if sl.len() != s {
                scratch.clear_transient();
                return Err(Error::InvalidSize);
            }
            scratch.mut_ptrs_a.push(sl.as_mut_ptr().cast());
        }

        let req_ws = self.scratch_bytes(s, OP_ENCODE, 0)?;
        let (ws_ptr, ws_len) = scratch.workspace_args(req_ws)?;
        let par_ptr = if r == 0 {
            ptr::null()
        } else {
            scratch.mut_ptrs_a.as_ptr()
        };
        let rc = unsafe {
            sys::cheetah_plan_encode(
                self.raw.as_ptr(),
                s,
                scratch.const_ptrs_a.as_ptr(),
                par_ptr,
                ws_ptr,
                ws_len,
            )
        };
        scratch.clear_transient();
        Error::from_raw(rc)
    }

    /// Intact-stripe verification (`C-33`): returns `Ok(true)` if valid codeword, `Ok(false)` if
    /// corrupted, or `Err(...)` on invalid arguments / `R == 0` (`Unsupported`).
    pub fn verify<D: AsRef<[u8]>, P: AsRef<[u8]>>(
        &self,
        data: &[D],
        parity: &[P],
        scratch: &mut Scratch,
    ) -> Result<bool, Error> {
        let k = self.k as usize;
        let r = self.r as usize;
        if data.len() != k || parity.len() != r {
            return Err(Error::InvalidCounts);
        }
        let s = data[0].as_ref().len();
        self.validate_shard_len(s)?;
        if r == 0 {
            for d in data {
                if d.as_ref().len() != s {
                    return Err(Error::InvalidSize);
                }
            }
            return Err(Error::Unsupported);
        }

        scratch.clear_transient();
        for d in data {
            let sl = d.as_ref();
            if sl.len() != s {
                scratch.clear_transient();
                return Err(Error::InvalidSize);
            }
            scratch.const_ptrs_a.push(sl.as_ptr().cast());
        }
        for p in parity {
            let sl = p.as_ref();
            if sl.len() != s {
                scratch.clear_transient();
                return Err(Error::InvalidSize);
            }
            scratch.const_ptrs_b.push(sl.as_ptr().cast());
        }

        let req_ws = self.scratch_bytes(s, OP_VERIFY, 0)?;
        let (ws_ptr, ws_len) = scratch.workspace_args(req_ws)?;
        let mut valid: u8 = 0;
        let rc = unsafe {
            sys::cheetah_plan_verify(
                self.raw.as_ptr(),
                s,
                scratch.const_ptrs_a.as_ptr(),
                scratch.const_ptrs_b.as_ptr(),
                &mut valid,
                ws_ptr,
                ws_len,
            )
        };
        scratch.clear_transient();
        Error::from_raw(rc)?;
        Ok(valid != 0)
    }

    /// Unified in-place erasure recovery over `shards[0..K+R]` and `erased[0..K+R]` (`true = erased`).
    ///
    /// When `recover_parity == false`, only erased data slots (`0..K`) are written (erased parity
    /// slots `K..K+R` may even be empty slices!).
    pub fn recover<T: AsMut<[u8]>>(
        &self,
        shards: &mut [T],
        erased: &[bool],
        recover_parity: bool,
        scratch: &mut Scratch,
    ) -> Result<(), Error> {
        let flags = if recover_parity {
            RECOVER_ALL
        } else {
            RECOVER_DATA_ONLY
        };
        self.recover_with_flags(shards, erased, flags, scratch)
    }

    /// Unified erasure recovery accepting explicit `RECOVER_* | FLAG_PREVALIDATED` flags.
    pub fn recover_with_flags<T: AsMut<[u8]>>(
        &self,
        shards: &mut [T],
        erased: &[bool],
        recover_flags: u32,
        scratch: &mut Scratch,
    ) -> Result<(), Error> {
        let k = self.k as usize;
        let r = self.r as usize;
        let n = k + r;
        if shards.len() != n || erased.len() != n {
            return Err(Error::InvalidCounts);
        }
        if (recover_flags & !(RECOVER_ALL | FLAG_PREVALIDATED)) != 0 {
            return Err(Error::InvalidArgument);
        }

        // Unified C-5 preflight order:
        // (1) Validate present shard lengths against each other.
        let mut present_len: Option<usize> = None;
        let mut missing_total = 0usize;
        for (i, is_er) in erased.iter().copied().enumerate() {
            if is_er {
                missing_total += 1;
            } else {
                let len_i = shards[i].as_mut().len();
                self.validate_shard_len(len_i)?;
                if let Some(prev) = present_len {
                    if len_i != prev {
                        return Err(Error::InvalidSize);
                    }
                } else {
                    present_len = Some(len_i);
                }
            }
        }
        // (2) Check missing > R BEFORE destination checks (handles R==0 & all-erased NeedMoreData!).
        if missing_total > r {
            return Err(Error::NeedMoreData);
        }
        let s = match present_len {
            Some(v) => v,
            None => return Err(Error::NeedMoreData),
        };

        // (3) Stage pointers & validate writable destination lengths.
        let rec_all = (recover_flags & RECOVER_ALL) != 0;
        scratch.clear_transient();
        for (i, sh) in shards.iter_mut().enumerate() {
            let is_er = erased[i];
            scratch.erased_u8.push(u8::from(is_er));
            if !is_er || i < k || rec_all {
                let sl = sh.as_mut();
                if sl.len() != s {
                    scratch.clear_transient();
                    return Err(Error::InvalidSize);
                }
                scratch.mut_ptrs_a.push(sl.as_mut_ptr().cast());
            } else {
                scratch.mut_ptrs_a.push(ptr::null_mut());
            }
        }

        let req_ws = self.scratch_bytes(s, OP_RECOVER, 0)?;
        let (ws_ptr, ws_len) = scratch.workspace_args(req_ws)?;
        let rc = unsafe {
            sys::cheetah_plan_recover(
                self.raw.as_ptr(),
                s,
                scratch.mut_ptrs_a.as_ptr(),
                scratch.erased_u8.as_ptr(),
                recover_flags,
                ws_ptr,
                ws_len,
            )
        };
        scratch.clear_transient();
        Error::from_raw(rc)
    }

    /// Zero-allocation read-only error location writing discovered corrupted indices into caller
    /// `out_indices` (`C-31`).
    ///
    /// `erased` may be empty (`&[]`) when no shards are erased, or length `K + R` (`true = erased`).
    /// Erased slots in `shards` are never read and may be empty slices.
    pub fn locate_into<S: AsRef<[u8]>>(
        &self,
        shards: &[S],
        erased: &[bool],
        out_indices: &mut [u32],
        scratch: &mut Scratch,
    ) -> Result<LocateSummary, Error> {
        let k = self.k as usize;
        let r = self.r as usize;
        let n = k + r;
        if shards.len() != n || (!erased.is_empty() && erased.len() != n) {
            return Err(Error::InvalidCounts);
        }

        // Unified C-5 preflight order:
        let mut present_len: Option<usize> = None;
        let mut missing_total = 0usize;
        for i in 0..n {
            let is_er = !erased.is_empty() && erased[i];
            if is_er {
                missing_total += 1;
            } else {
                let len_i = shards[i].as_ref().len();
                self.validate_shard_len(len_i)?;
                if let Some(prev) = present_len {
                    if len_i != prev {
                        return Err(Error::InvalidSize);
                    }
                } else {
                    present_len = Some(len_i);
                }
            }
        }
        if missing_total > r {
            return Err(Error::NeedMoreData);
        }
        if r == 0 {
            return Err(Error::Unsupported);
        }
        let s = present_len.ok_or(Error::NeedMoreData)?;

        scratch.clear_transient();
        for i in 0..n {
            let is_er = !erased.is_empty() && erased[i];
            scratch.erased_u8.push(u8::from(is_er));
            if is_er {
                scratch.const_ptrs_a.push(ptr::null());
            } else {
                scratch.const_ptrs_a.push(shards[i].as_ref().as_ptr().cast());
            }
        }

        let max_loc = u32::try_from(out_indices.len().min(u32::MAX as usize)).unwrap_or(u32::MAX);
        let mut raw_rep = sys::CheetahErrorReport {
            error_indices: if max_loc == 0 {
                ptr::null_mut()
            } else {
                out_indices.as_mut_ptr()
            },
            max_locations: max_loc,
            num_errors: 0,
            num_erasures: 0,
            flags_out: 0,
        };
        let req_ws = self.scratch_bytes(s, OP_LOCATE, 0)?;
        let (ws_ptr, ws_len) = scratch.workspace_args(req_ws)?;
        let rc = unsafe {
            sys::cheetah_plan_locate(
                self.raw.as_ptr(),
                s,
                scratch.const_ptrs_a.as_ptr(),
                if erased.is_empty() {
                    ptr::null()
                } else {
                    scratch.erased_u8.as_ptr()
                },
                &mut raw_rep,
                ws_ptr,
                ws_len,
            )
        };
        scratch.clear_transient();
        Error::from_raw(rc)?;
        let written = (raw_rep.num_errors as usize).min(max_loc as usize);
        Ok(LocateSummary {
            written,
            num_errors: raw_rep.num_errors,
            num_erasures: raw_rep.num_erasures,
            truncated: (raw_rep.flags_out & sys::CHEETAH_REPORT_TRUNCATED) != 0,
        })
    }

    /// Zero-allocation read-only error location borrowing `error_indices: &'s [u32]` directly
    /// from `scratch` (`0` `.to_vec()` heap allocations, `C-8`).
    pub fn locate<'s, S: AsRef<[u8]>>(
        &self,
        shards: &[S],
        erased: &[bool],
        scratch: &'s mut Scratch,
    ) -> Result<LocateReport<'s>, Error> {
        let r = self.r as usize;
        if scratch.error_indices.len() < r {
            scratch.error_indices.resize(r, 0);
        }
        // Split borrow: temporarily take error_indices buffer so locate_into can use scratch.
        let mut idx_buf = std::mem::take(&mut scratch.error_indices);
        let res = self.locate_into(shards, erased, &mut idx_buf[..r], scratch);
        scratch.error_indices = idx_buf;
        let summary = res?;
        Ok(LocateReport {
            error_indices: &scratch.error_indices[..summary.written],
            num_errors: summary.num_errors,
            num_erasures: summary.num_erasures,
            truncated: summary.truncated,
        })
    }

    /// Zero-allocation joint errors-and-erasures correction over `shards[0..K+R]` and
    /// `erased[0..K+R]` (`true = erased`), borrowing `error_indices: &'s [u32]` from `scratch` (`C-8`, `C-29`).
    ///
    /// Pass `CORRECT_DATA_ONLY`, `CORRECT_ALL`, optionally OR'd with `CORRECT_COLLABORATIVE_IRS`
    /// (solves up to `e <= R - s - 1` beyond half-distance) and/or `FLAG_PREVALIDATED`.
    pub fn correct<'s, T: AsMut<[u8]>>(
        &self,
        shards: &mut [T],
        erased: &[bool],
        correct_flags: u32,
        scratch: &'s mut Scratch,
    ) -> Result<LocateReport<'s>, Error> {
        let k = self.k as usize;
        let r = self.r as usize;
        let n = k + r;
        if shards.len() != n || (!erased.is_empty() && erased.len() != n) {
            return Err(Error::InvalidCounts);
        }
        let allowed = CORRECT_ALL | CORRECT_COLLABORATIVE_IRS | FLAG_PREVALIDATED;
        if (correct_flags & !allowed) != 0 {
            return Err(Error::InvalidArgument);
        }

        // Unified C-5 preflight order:
        let mut present_len: Option<usize> = None;
        let mut missing_total = 0usize;
        for i in 0..n {
            let is_er = !erased.is_empty() && erased[i];
            if is_er {
                missing_total += 1;
            } else {
                let len_i = shards[i].as_mut().len();
                self.validate_shard_len(len_i)?;
                if let Some(prev) = present_len {
                    if len_i != prev {
                        return Err(Error::InvalidSize);
                    }
                } else {
                    present_len = Some(len_i);
                }
            }
        }
        if missing_total > r {
            return Err(Error::NeedMoreData);
        }
        if r == 0 {
            return Err(Error::Unsupported);
        }
        let s = present_len.ok_or(Error::NeedMoreData)?;

        let corr_all = (correct_flags & CORRECT_ALL) != 0;
        scratch.clear_transient();
        for (i, sh) in shards.iter_mut().enumerate() {
            let is_er = !erased.is_empty() && erased[i];
            scratch.erased_u8.push(u8::from(is_er));
            if !is_er || i < k || corr_all {
                let sl = sh.as_mut();
                if sl.len() != s {
                    scratch.clear_transient();
                    return Err(Error::InvalidSize);
                }
                scratch.mut_ptrs_a.push(sl.as_mut_ptr().cast());
            } else {
                scratch.mut_ptrs_a.push(ptr::null_mut());
            }
        }

        if scratch.error_indices.len() < r {
            scratch.error_indices.resize(r, 0);
        }
        let max_loc = u32::try_from(r).unwrap_or(u32::MAX);
        let mut raw_rep = sys::CheetahErrorReport {
            error_indices: if max_loc == 0 {
                ptr::null_mut()
            } else {
                scratch.error_indices.as_mut_ptr()
            },
            max_locations: max_loc,
            num_errors: 0,
            num_erasures: 0,
            flags_out: 0,
        };
        let req_ws = self.scratch_bytes(s, OP_CORRECT, 0)?;
        let (ws_ptr, ws_len) = self_ws_for_correct(scratch, req_ws)?;
        let rc = unsafe {
            sys::cheetah_plan_correct(
                self.raw.as_ptr(),
                s,
                scratch.mut_ptrs_a.as_ptr(),
                if erased.is_empty() {
                    ptr::null()
                } else {
                    scratch.erased_u8.as_ptr()
                },
                correct_flags,
                &mut raw_rep,
                ws_ptr,
                ws_len,
            )
        };
        scratch.clear_transient();
        Error::from_raw(rc)?;
        let written = (raw_rep.num_errors as usize).min(r);
        Ok(LocateReport {
            error_indices: &scratch.error_indices[..written],
            num_errors: raw_rep.num_errors,
            num_erasures: raw_rep.num_erasures,
            truncated: (raw_rep.flags_out & sys::CHEETAH_REPORT_TRUNCATED) != 0,
        })
    }

    /// Unified incremental `O(U * R * S)` parity update (`C-27`).
    ///
    /// Accepts 1 or up to `K` [`ParityUpdate`] items (`Replace` and/or `Delta`) in arbitrary
    /// order; unsorted and duplicate `original_index` entries are automatically sorted and
    /// coalesced with zero heap allocations.
    pub fn update_parity<P: AsMut<[u8]>>(
        &self,
        updates: &[ParityUpdate<'_>],
        parity: &mut [P],
        scratch: &mut Scratch,
    ) -> Result<(), Error> {
        let k = self.k as usize;
        let r = self.r as usize;
        if parity.len() != r {
            return Err(Error::InvalidCounts);
        }
        if updates.len() > k {
            return Err(Error::InvalidArgument);
        }
        let u = u32::try_from(updates.len()).map_err(|_| Error::InvalidArgument)?;

        let shard_len: Option<usize> = match updates.first() {
            Some(ParityUpdate::Replace { old_data, .. }) => Some(old_data.len()),
            Some(ParityUpdate::Delta { delta, .. }) => Some(delta.len()),
            None => parity.first_mut().map(|p| p.as_mut().len()),
        };
        let s = match shard_len {
            Some(n) => n,
            None => return Ok(()),
        };
        self.validate_shard_len(s)?;

        scratch.clear_transient();
        for upd in updates {
            match *upd {
                ParityUpdate::Replace {
                    original_index,
                    old_data,
                    new_data,
                } => {
                    if old_data.len() != s || new_data.len() != s {
                        scratch.clear_transient();
                        return Err(Error::InvalidSize);
                    }
                    if original_index >= self.k {
                        scratch.clear_transient();
                        return Err(Error::InvalidArgument);
                    }
                    scratch.updates.push(sys::CheetahParityUpdate {
                        old_data: old_data.as_ptr().cast(),
                        new_data: new_data.as_ptr().cast(),
                        original_index,
                    });
                }
                ParityUpdate::Delta {
                    original_index,
                    delta,
                } => {
                    if delta.len() != s {
                        scratch.clear_transient();
                        return Err(Error::InvalidSize);
                    }
                    if original_index >= self.k {
                        scratch.clear_transient();
                        return Err(Error::InvalidArgument);
                    }
                    scratch.updates.push(sys::CheetahParityUpdate {
                        old_data: ptr::null(),
                        new_data: delta.as_ptr().cast(),
                        original_index,
                    });
                }
            }
        }
        for p in parity.iter_mut() {
            let sl = p.as_mut();
            if sl.len() != s {
                scratch.clear_transient();
                return Err(Error::InvalidSize);
            }
            scratch.mut_ptrs_a.push(sl.as_mut_ptr().cast());
        }

        let req_ws = self.scratch_bytes(s, OP_UPDATE, u)?;
        let (ws_ptr, ws_len) = scratch.workspace_args(req_ws)?;
        let upd_ptr = if u == 0 {
            ptr::null()
        } else {
            scratch.updates.as_ptr()
        };
        let par_ptr = if r == 0 {
            ptr::null()
        } else {
            scratch.mut_ptrs_a.as_ptr()
        };
        let rc = unsafe {
            sys::cheetah_plan_update_parity(
                self.raw.as_ptr(),
                s,
                upd_ptr,
                u,
                par_ptr,
                ws_ptr,
                ws_len,
            )
        };
        scratch.clear_transient();
        Error::from_raw(rc)
    }
}

#[inline]
fn self_ws_for_correct(scratch: &mut Scratch, req_ws: usize) -> Result<(*mut c_void, usize), Error> {
    scratch.workspace_args(req_ws)
}

impl Drop for Plan {
    fn drop(&mut self) {
        unsafe { sys::cheetah_plan_destroy(self.raw.as_ptr()) };
    }
}

impl fmt::Debug for Plan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Plan")
            .field("k", &self.k)
            .field("r", &self.r)
            .field("granularity", &self.gran)
            .field("engine", &self.engine())
            .field("isa", &self.isa())
            .field("num_threads", &self.num_threads())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compat::ShredCoder;
    use std::thread;

    fn fill_det(buf: &mut [u8], idx: usize, salt: u64) {
        let mut x = (idx as u64)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(salt ^ 0xBF58_476D_1CE4_E5B9);
        for b in buf.iter_mut() {
            x ^= x >> 30;
            x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x ^= x >> 27;
            *b = (x & 0xFF) as u8;
        }
    }

    #[test]
    fn c3_dynamic_hint_and_shared_thread_pool_concurrency() {
        let pool = Arc::new(ThreadPool::new(4, SPIN_HOLD_OFF).expect("pool"));
        assert!(pool.num_threads() >= 1);

        // C-3: default Options uses hint_shard_bytes == 0 and honours num_threads > 1!
        let opts_a = Options::new().with_pool(Arc::clone(&pool));
        let opts_b = Options::new()
            .with_engine(Engine::PhiLch16)
            .with_pool(Arc::clone(&pool));
        let plan_a = Arc::new(Plan::with_options(16, 4, &opts_a).expect("plan_a"));
        let plan_b = Arc::new(Plan::with_options(32, 8, &opts_b).expect("plan_b"));

        let mut handles = Vec::new();
        for tid in 0..8usize {
            let pa = Arc::clone(&plan_a);
            let pb = Arc::clone(&plan_b);
            handles.push(thread::spawn(move || {
                let pl = if (tid & 1) == 0 { &pa } else { &pb };
                let k = pl.original_count() as usize;
                let r = pl.recovery_count() as usize;
                let s = 4096usize;
                let mut sc = Scratch::for_plan(pl, s).expect("scratch");
                let mut shards: Vec<Vec<u8>> = (0..(k + r))
                    .map(|i| {
                        let mut v = vec![0u8; s];
                        if i < k {
                            fill_det(&mut v, i, (tid as u64) * 97 + 1);
                        }
                        v
                    })
                    .collect();
                let (d_mut, p_mut) = shards.split_at_mut(k);
                pl.encode_mut_inputs(d_mut, p_mut, &mut sc).expect("encode");
                let golden = shards.clone();

                let (d_ro, p_ro) = shards.split_at(k);
                assert!(pl.verify(d_ro, p_ro, &mut sc).expect("verify"));

                let mut erased = vec![false; k + r];
                let lost = tid % k;
                erased[lost] = true;
                shards[lost].fill(0xAA);
                pl.recover(&mut shards, &erased, false, &mut sc)
                    .expect("recover");
                assert_eq!(shards[lost], golden[lost]);
            }));
        }
        for h in handles {
            h.join().expect("thread join");
        }
    }

    #[test]
    fn c5_preflight_precedence_and_c8_scratch_validation() {
        let p_r0 = Plan::new(4, 0).expect("4+0");
        assert_eq!(
            Scratch::for_plan(&p_r0, 0).unwrap_err(),
            Error::InvalidSize
        );
        let mut sc = Scratch::new();
        let mut shards: Vec<Vec<u8>> = (0..4).map(|_| vec![0u8; 64]).collect();

        // C-5: R == 0 with missing > 0 -> NeedMoreData (NOT Unsupported!)
        let erased_one = [true, false, false, false];
        assert_eq!(
            p_r0.recover(&mut shards, &erased_one, false, &mut sc)
                .unwrap_err(),
            Error::NeedMoreData
        );
        assert_eq!(
            p_r0.locate(&shards, &erased_one, &mut sc).unwrap_err(),
            Error::NeedMoreData
        );
        assert_eq!(
            p_r0.correct(&mut shards, &erased_one, CORRECT_DATA_ONLY, &mut sc)
                .unwrap_err(),
            Error::NeedMoreData
        );

        // C-5: R == 0 intact (missing == 0) -> Unsupported on verify/locate/correct
        let intact = [false; 4];
        assert_eq!(
            p_r0.verify(&shards, &[] as &[&[u8]], &mut sc).unwrap_err(),
            Error::Unsupported
        );
        assert_eq!(
            p_r0.locate(&shards, &intact, &mut sc).unwrap_err(),
            Error::Unsupported
        );
        assert_eq!(
            p_r0.correct(&mut shards, &intact, CORRECT_DATA_ONLY, &mut sc)
                .unwrap_err(),
            Error::Unsupported
        );

        // C-5: All-erased stripe (even with empty destination buffers!) -> NeedMoreData (NOT InvalidSize!)
        let p42 = Plan::new(4, 2).expect("4+2");
        let mut empty_shards: Vec<Vec<u8>> = (0..6).map(|_| Vec::new()).collect();
        let all_erased = [true; 6];
        assert_eq!(
            p42.recover(&mut empty_shards, &all_erased, false, &mut sc)
                .unwrap_err(),
            Error::NeedMoreData
        );
        assert_eq!(
            p42.locate(&empty_shards, &all_erased, &mut sc).unwrap_err(),
            Error::NeedMoreData
        );

        // C-8: Scratch::for_plan validates granularity (GF(2^16) rejects odd S=63)
        let p16 = Plan::with_options(260, 8, &Options::new().with_engine(Engine::PhiLch16))
            .expect("p16");
        assert_eq!(p16.granularity(), 2);
        assert_eq!(
            Scratch::for_plan(&p16, 63).unwrap_err(),
            Error::InvalidSize
        );
    }

    #[test]
    fn shard_ec_borrowed_locate_into_collaborative_irs_and_unsorted_updates() {
        let k = 10usize;
        let r = 6usize;
        let s = 333usize; // non-64B arbitrary 1B shard length
        let plan = Plan::new(k as u32, r as u32).expect("10+6");
        let mut sc = Scratch::for_plan(&plan, s).expect("scratch");

        let mut shards: Vec<Vec<u8>> = (0..(k + r))
            .map(|i| {
                let mut v = vec![0u8; s];
                if i < k {
                    fill_det(&mut v, i, 4242);
                }
                v
            })
            .collect();
        {
            let (dm, pm) = shards.split_at_mut(k);
            plan.encode_mut_inputs(dm, pm, &mut sc).expect("encode");
        }

        // Unsorted + duplicate-index mixed Replace/Delta parity update (C-27)!
        let old7 = shards[7].clone();
        let mut new7 = vec![0u8; s];
        fill_det(&mut new7, 7, 9001);
        shards[7].copy_from_slice(&new7);

        let mut dlt2 = vec![0u8; s];
        fill_det(&mut dlt2, 2, 9002);
        for (dst, &d) in shards[2].iter_mut().zip(dlt2.iter()) {
            *dst ^= d;
        }

        let mut dlt7_dup = vec![0u8; s];
        fill_det(&mut dlt7_dup, 7, 9003);
        for (dst, &d) in shards[7].iter_mut().zip(dlt7_dup.iter()) {
            *dst ^= d;
        }

        let updates = [
            ParityUpdate::replace(7, &old7, &new7),
            ParityUpdate::delta(2, &dlt2),
            ParityUpdate::delta(7, &dlt7_dup),
        ];
        plan.update_parity(&updates, &mut shards[k..], &mut sc)
            .expect("unsorted+dup update_parity");
        assert!(plan
            .verify(&shards[..k], &shards[k..], &mut sc)
            .expect("verify after update"));
        let golden = shards.clone();

        // Corrupt 3 shards (2e = 6 <= R): test locate_into AND borrowed locate + correct
        for &slot in &[1usize, 8, 14] {
            for (b, byte) in shards[slot].iter_mut().enumerate() {
                *byte ^= (0x51 + slot + b) as u8;
            }
        }
        assert!(!plan
            .verify(&shards[..k], &shards[k..], &mut sc)
            .expect("verify corrupt"));

        let mut out_idx = [0u32; 8];
        let sum = plan
            .locate_into(&shards, &[], &mut out_idx, &mut sc)
            .expect("locate_into");
        assert_eq!(sum.num_errors, 3);
        assert_eq!(&out_idx[..sum.written], &[1, 8, 14]);

        {
            let rep = plan.locate(&shards, &[], &mut sc).expect("locate");
            assert_eq!(rep.error_indices, &[1, 8, 14]);
        }
        {
            let rep = plan
                .correct(&mut shards, &[], CORRECT_ALL, &mut sc)
                .expect("correct");
            assert_eq!(rep.error_indices, &[1, 8, 14]);
        }
        assert_eq!(shards, golden);

        // Corrupt 5 shards (e = 5 = R - 1 > R/2): Collaborative IRS (C-18)!
        for (t, &slot) in [0usize, 3, 5, 9, 13].iter().enumerate() {
            fill_det(&mut shards[slot], slot, 0xDEAD_0000 + t as u64);
        }
        assert_eq!(
            plan.correct(&mut shards, &[], CORRECT_ALL, &mut sc)
                .unwrap_err(),
            Error::Uncorrectable
        );
        {
            let rep = plan
                .correct(
                    &mut shards,
                    &[],
                    CORRECT_ALL | CORRECT_COLLABORATIVE_IRS,
                    &mut sc,
                )
                .expect("collaborative IRS");
            assert_eq!(rep.error_indices, &[0, 3, 5, 9, 13]);
        }
        assert_eq!(shards, golden);
    }


    #[test]
    fn ffi_result_engine_isa_enum_parity_with_c_header() {
        let pairs = [
            (Error::NeedMoreData, "CHEETAH_NEED_MORE_DATA"),
            (Error::InvalidArgument, "CHEETAH_INVALID_ARGUMENT"),
            (Error::InvalidCounts, "CHEETAH_INVALID_COUNTS"),
            (Error::InvalidSize, "CHEETAH_INVALID_SIZE"),
            (Error::BadAlignment, "CHEETAH_BAD_ALIGNMENT"),
            (Error::WorkspaceTooSmall, "CHEETAH_WORKSPACE_TOO_SMALL"),
            (Error::Unsupported, "CHEETAH_UNSUPPORTED"),
            (Error::PlatformUnsupported, "CHEETAH_PLATFORM_UNSUPPORTED"),
            (Error::OutOfMemory, "CHEETAH_OUT_OF_MEMORY"),
            (Error::InternalError, "CHEETAH_INTERNAL_ERROR"),
            (Error::Uncorrectable, "CHEETAH_UNCORRECTABLE"),
        ];
        for (err, expected) in pairs {
            assert_eq!(err.to_string(), expected);
        }
        assert_eq!(Engine::PhiLch16.name(), "PHILCH16");
        assert_eq!(Engine::PhiLch32.name(), "PHILCH32");
        assert_eq!(CpuIsa::NeonSha3.name(), "NEON_SHA3");
        assert_eq!(CpuIsa::Sve2.name(), "SVE2");
    }

    #[test]
    fn shred_coder_solana_923b_roundtrip() {
        let coder = ShredCoder::new(32, 32).expect("32+32");
        let s = 923usize;
        let mut stripe: Vec<Vec<u8>> = (0..64)
            .map(|i| {
                let mut v = vec![0u8; s];
                if i < 32 {
                    fill_det(&mut v, i, 123);
                }
                v
            })
            .collect();
        coder.encode(&mut stripe).expect("encode");
        assert!(coder.verify(&stripe).expect("verify"));
        let golden = stripe.clone();

        let mut opt_stripe: Vec<Option<Vec<u8>>> = stripe.into_iter().map(Some).collect();
        for i in (0..64).step_by(2) {
            opt_stripe[i] = None;
        }
        coder.reconstruct(&mut opt_stripe).expect("reconstruct");
        for i in 0..64 {
            assert_eq!(opt_stripe[i].as_deref().unwrap(), golden[i].as_slice());
        }
    }
}
