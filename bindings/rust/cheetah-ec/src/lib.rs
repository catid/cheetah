//! Safe, zero-copy Rust bindings for Cheetah-RS (`CHEETAH_2.0` / `CHEETAH_2.1`) MDS Reed-Solomon erasure coding,
//! shard-level error correction (`Shard-EC`), and incremental `O(R * S)` parity updates.
//!
//! - Zero third-party runtime dependencies (wraps [`purrfec_cheetah_sys`] directly).
//! - Arbitrary 1-byte aligned caller slices (`&[u8]`, `&mut [u8]`, `Vec<u8>`, [`AlignedBuf`])
//!   and arbitrary shard sizes `S > 0` divisible by [`Plan::granularity`] (`1` for `GF(2^8)`,
//!   `2` for `GF(2^16)`, `4` for `GF(2^32)`).
//! - Zero hot-path heap allocations when reusing a caller-owned [`Scratch`] (including
//!   zero-allocation borrowed `&[u32]` [`LocateReport`] and [`Plan::locate_into`]).
//! - Immutable, lock-free [`Plan`] (`Send + Sync`) with optional shared [`ThreadPool`].
//! - Drop-in Solana Agave / `reed-solomon-erasure` adapter in [`compat::ShredCoder`].

pub use purrfec_cheetah_sys as sys;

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
/// Trusted-caller fastpath flag for [`Plan::recover_with_flags`] and [`Plan::correct`]:
/// skips C's `O(N log N)` pairwise shard-pointer overlap check (still checking `NULL`, 64B
/// scratch alignment/capacity, and `s <= R`). Safe Rust `&mut [S]` slices of distinct owned
/// `Vec<u8>` / `AlignedBuf` shards are disjoint by construction; callers wrapping custom `AsMut`
/// views MUST ensure writable shard slices never alias one another.
pub const FLAG_PREVALIDATED: u32 = sys::CHEETAH_FLAG_PREVALIDATED;

// Sub-block witness & beyond-floor(R/2) scrub constants (`include/cheetah/scrub.h`, `CHEETAH_2.1`).
pub const SCRUB_DEFAULT_BLOCK_BYTES: usize = sys::CHEETAH_SCRUB_DEFAULT_BLOCK_BYTES;
pub const SCRUB_MIN_BLOCK_BYTES: usize = sys::CHEETAH_SCRUB_MIN_BLOCK_BYTES;
pub const SCRUB_MAX_BLOCK_BYTES: usize = sys::CHEETAH_SCRUB_MAX_BLOCK_BYTES;
/// Default scrub policy (`0`): heal verified corrupted data + parity sub-blocks and witness tags.
pub const SCRUB_DEFAULT: u32 = 0;
pub const SCRUB_VERIFY_ONLY: u32 = sys::CHEETAH_SCRUB_VERIFY_ONLY;
pub const SCRUB_DATA_ONLY: u32 = sys::CHEETAH_SCRUB_DATA_ONLY;
/// Opt-in full-radius `|S| == R` tagless Mode B suspect promotion (`0` spare parity equations;
/// default Mode B promotes `1 <= |S| <= R - 1` with `>= 1` parity verification check) and
/// unauthenticated `n_bad == R` Mode A simultaneous data+tag corruption healing.
pub const SCRUB_ALLOW_UNVERIFIED_R_PROMOTION: u32 = sys::CHEETAH_SCRUB_ALLOW_UNVERIFIED_R_PROMOTION;

/// 16-byte domain-separated sub-block witness tag (`CheetahWitness128`).
pub type Witness128 = sys::CheetahWitness128;

/// Sub-block scrub audit & repair report (`CheetahScrubReport`).
pub type ScrubReport = sys::CheetahScrubReport;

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

/// Reed-Solomon wire-format engine selection policy (`CHEETAH_2.0`).
///
/// **Wire-format warning:** Explicit variants (`Direct`, `Gf256Lch`, `PhiLch16`, `PhiLch32`) use
/// distinct generator matrices for `R >= 3` (and `R == 2, K >= 2`) and are **not**
/// wire-interchangeable. Cooperating encoders and decoders must resolve to the same engine and
/// exact `shard_bytes` (prefer [`Engine::Auto`] unless pinning an explicit persisted format).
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

/// CPU SIMD/scalar execution backend (`CHEETAH_2.0`, 10 concrete ISAs + `Auto`).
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
    WasmSimd128,
}

impl CpuIsa {
    pub const ALL_CONCRETE: [CpuIsa; 10] = [
        CpuIsa::Scalar,
        CpuIsa::Ssse3,
        CpuIsa::Avx2,
        CpuIsa::Avx2Gfni,
        CpuIsa::Neon,
        CpuIsa::Avx512Gfni,
        CpuIsa::Avx512,
        CpuIsa::NeonSha3,
        CpuIsa::Sve2,
        CpuIsa::WasmSimd128,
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
            Self::WasmSimd128 => sys::CHEETAH_ISA_WASM_SIMD128,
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
            sys::CHEETAH_ISA_WASM_SIMD128 => Self::WasmSimd128,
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

    /// Configure worker concurrency (`1` = default single-threaded, `0` = auto-tuned, `>1` = explicit).
    ///
    /// Note: when `num_threads == 0`, `pool == None`, and `hint_shard_bytes == 0`, C permanently
    /// caps the plan-owned worker pool assuming `4 KiB` shards; set [`Self::with_hint_shard_bytes`]
    /// to the maximum target shard size or share a [`ThreadPool`] via [`Self::with_pool`].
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

/// 64-byte aligned, zero-initialized heap buffer backed by `cheetah_alloc_aligned` /
/// `cheetah_free_aligned`.
///
/// Every byte exposed through safe `&[u8]` / `&mut [u8]` slices is guaranteed to be initialized,
/// and growing via [`AlignedBuf::ensure_len`] or [`AlignedBuf::resize`] preserves existing prefix
/// bytes while zero-initializing newly exposed trailing bytes.
pub struct AlignedBuf {
    ptr: NonNull<u8>,
    len: usize,
    capacity: usize,
}

// SAFETY: AlignedBuf owns its heap allocation exclusively; &AlignedBuf yields &[u8] and
// &mut AlignedBuf yields &mut [u8], identical to Box<[u8]>.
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

    /// Allocate a zero-initialized 64-byte aligned buffer of `len` bytes (alias for [`Self::new`]).
    #[inline]
    pub fn with_len(len: usize) -> Result<Self, Error> {
        Self::new(len)
    }

    /// Deprecated safe forwarding wrapper for [`Self::ensure_len`]; prefer [`Scratch`] for
    /// reusable codec workspaces.
    #[deprecated(note = "Use Scratch instead")]
    #[inline]
    pub fn ensure_scratch(&mut self, min_len: usize) -> Result<(), Error> {
        self.ensure_len(min_len)
    }

    /// Ensure `self.len() >= min_len`, preserving existing `0..self.len` prefix bytes and
    /// zero-initializing any newly exposed bytes in `self.len..min_len`.
    pub fn ensure_len(&mut self, min_len: usize) -> Result<(), Error> {
        if min_len <= self.len {
            return Ok(());
        }
        if min_len <= self.capacity {
            // SAFETY: `self.ptr` has `self.capacity >= min_len > self.len` allocated bytes.
            // Zero-fill newly exposed bytes so previously shrunk dirty bytes never resurface.
            unsafe {
                ptr::write_bytes(self.ptr.as_ptr().add(self.len), 0, min_len - self.len);
            }
            self.len = min_len;
            return Ok(());
        }
        let raw = unsafe { sys::cheetah_alloc_aligned(min_len) } as *mut u8;
        let ptr = NonNull::new(raw).ok_or(Error::OutOfMemory)?;
        // SAFETY: `ptr` is freshly allocated with `min_len > self.len` bytes and disjoint from
        // `self.ptr`. Copy initialized prefix `0..self.len`, zero-fill `self.len..min_len`, then
        // release the previous allocation.
        unsafe {
            if self.len > 0 {
                ptr::copy_nonoverlapping(self.ptr.as_ptr(), ptr.as_ptr(), self.len);
            }
            ptr::write_bytes(ptr.as_ptr().add(self.len), 0, min_len - self.len);
            if self.capacity > 0 {
                sys::cheetah_free_aligned(self.ptr.as_ptr().cast());
            }
        }
        self.ptr = ptr;
        self.len = min_len;
        self.capacity = min_len;
        Ok(())
    }

    /// Resize buffer logical length to `new_len`, preserving prefix bytes up to
    /// `min(self.len, new_len)` and zero-initializing any newly exposed trailing bytes.
    pub fn resize(&mut self, new_len: usize) -> Result<(), Error> {
        if new_len <= self.len {
            self.len = new_len;
            return Ok(());
        }
        self.ensure_len(new_len)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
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

/// Strictly private, discard-only 64-byte aligned C workspace allocation (`C-8`).
///
/// Unlike public [`AlignedBuf`], `RawWorkspace` never forms Rust `&[u8]` / `&mut [u8]` references
/// over uninitialized memory and only passes `(*mut c_void, usize)` to C FFI entrypoints.
struct RawWorkspace {
    ptr: NonNull<u8>,
    capacity: usize,
}

// SAFETY: RawWorkspace owns its heap allocation exclusively.
unsafe impl Send for RawWorkspace {}

impl RawWorkspace {
    #[inline]
    const fn new() -> Self {
        Self {
            ptr: NonNull::dangling(),
            capacity: 0,
        }
    }

    fn ensure_uninit(&mut self, min_bytes: usize) -> Result<(), Error> {
        if min_bytes <= self.capacity {
            return Ok(());
        }
        let raw = unsafe { sys::cheetah_alloc_aligned(min_bytes) } as *mut u8;
        let ptr = NonNull::new(raw).ok_or(Error::OutOfMemory)?;
        if self.capacity > 0 {
            unsafe { sys::cheetah_free_aligned(self.ptr.as_ptr().cast()) };
        }
        self.ptr = ptr;
        self.capacity = min_bytes;
        Ok(())
    }

    #[inline]
    fn as_ffi_pair(&mut self) -> (*mut c_void, usize) {
        if self.capacity == 0 {
            (ptr::null_mut(), 0)
        } else {
            (self.ptr.as_ptr().cast(), self.capacity)
        }
    }
}

impl Drop for RawWorkspace {
    fn drop(&mut self) {
        if self.capacity > 0 {
            unsafe { sys::cheetah_free_aligned(self.ptr.as_ptr().cast()) };
        }
    }
}

/// Reusable per-thread/per-call scratch state (`Send`, `!Sync`) enabling zero hot-path
/// heap allocations across all [`Plan`] calls.
pub struct Scratch {
    workspace: RawWorkspace,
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

#[inline]
fn reserve_vec_min<T>(v: &mut Vec<T>, min_cap: usize) {
    v.clear();
    if v.capacity() < min_cap {
        v.reserve(min_cap - v.len());
    }
}

impl Scratch {
    /// Construct an empty [`Scratch`] that grows lazily on first use.
    pub fn new() -> Self {
        Self {
            workspace: RawWorkspace::new(),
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
        let mut sc = Self::new();
        sc.ensure_for_ops(plan, shard_bytes, op_mask, max_updates)?;
        Ok(sc)
    }

    /// Pre-allocate scratch for [`Plan::scrub_extents`] at `(shard_bytes, block_bytes, flags)`.
    pub fn for_plan_scrub(
        plan: &Plan,
        shard_bytes: usize,
        block_bytes: usize,
        flags: u32,
    ) -> Result<Self, Error> {
        let mut sc = Self::new();
        sc.ensure_for_scrub(plan, shard_bytes, block_bytes, flags)?;
        Ok(sc)
    }

    /// Ensure this [`Scratch`] has sufficient workspace and staging capacity for [`Plan::scrub_extents`].
    pub fn ensure_for_scrub(
        &mut self,
        plan: &Plan,
        shard_bytes: usize,
        block_bytes: usize,
        flags: u32,
    ) -> Result<(), Error> {
        let ws_bytes = plan.scrub_scratch_bytes(shard_bytes, block_bytes, flags)?;
        let n = plan.total_count() as usize;
        if ws_bytes > 0 {
            self.workspace.ensure_uninit(ws_bytes)?;
        }
        reserve_vec_min(&mut self.const_ptrs_a, n);
        reserve_vec_min(&mut self.mut_ptrs_a, n);
        Ok(())
    }

    /// Ensure this [`Scratch`] has sufficient C workspace and Rust descriptor staging capacity for
    /// all operations on `plan` at `shard_bytes` (including up to `plan.original_count()` updates).
    pub fn ensure_for(&mut self, plan: &Plan, shard_bytes: usize) -> Result<(), Error> {
        self.ensure_for_ops(plan, shard_bytes, OP_ALL, plan.original_count())
    }

    /// Ensure this [`Scratch`] has sufficient C workspace and Rust descriptor staging capacity for
    /// `op_mask` (`OP_*` bitmask) and `max_updates` (`0` hot-path reallocations when `U <= max_updates`).
    pub fn ensure_for_ops(
        &mut self,
        plan: &Plan,
        shard_bytes: usize,
        op_mask: u32,
        max_updates: u32,
    ) -> Result<(), Error> {
        // Mirror native C cheetah_plan_scratch_bytes validation order (op_mask / max_updates BEFORE shard_bytes).
        let ws_bytes = plan.scratch_bytes(shard_bytes, op_mask, max_updates)?;
        let k = plan.original_count() as usize;
        let r = plan.recovery_count() as usize;
        let n = k + r;
        if ws_bytes > 0 {
            self.workspace.ensure_uninit(ws_bytes)?;
        }
        reserve_vec_min(&mut self.const_ptrs_a, n);
        reserve_vec_min(&mut self.const_ptrs_b, r);
        reserve_vec_min(&mut self.mut_ptrs_a, n);
        reserve_vec_min(&mut self.erased_u8, n);
        let upd_cap = if (op_mask & OP_UPDATE) != 0 {
            (max_updates as usize).min(k)
        } else {
            0
        };
        reserve_vec_min(&mut self.updates, upd_cap);
        if self.error_indices.len() < r {
            self.error_indices.resize(r, 0);
        }
        Ok(())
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
        self.workspace.ensure_uninit(required)?;
        Ok(self.workspace.as_ffi_pair())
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
    pub fn total_count(&self) -> u32 {
        self.k + self.r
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

    fn encode_staged(&self, s: usize, scratch: &mut Scratch) -> Result<(), Error> {
        let req_ws = match self.scratch_bytes(s, OP_ENCODE, 0) {
            Ok(v) => v,
            Err(e) => {
                scratch.clear_transient();
                return Err(e);
            }
        };
        let (ws_ptr, ws_len) = match scratch.workspace_args(req_ws) {
            Ok(v) => v,
            Err(e) => {
                scratch.clear_transient();
                return Err(e);
            }
        };
        let par_ptr = if self.r == 0 {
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

    fn stage_encode_parity<P: AsMut<[u8]>>(
        &self,
        s: usize,
        parity: &mut [P],
        scratch: &mut Scratch,
    ) -> Result<(), Error> {
        for p in parity.iter_mut() {
            let sl = p.as_mut();
            if sl.len() != s {
                scratch.clear_transient();
                return Err(Error::InvalidSize);
            }
            scratch.mut_ptrs_a.push(sl.as_mut_ptr().cast());
        }
        self.encode_staged(s, scratch)
    }

    /// Systematic encode: read `K` `data` shards and write `R` `parity` shards.
    pub fn encode<D: AsRef<[u8]>, P: AsMut<[u8]>>(
        &self,
        data: &[D],
        parity: &mut [P],
        scratch: &mut Scratch,
    ) -> Result<(), Error> {
        if data.len() != self.k as usize || parity.len() != self.r as usize {
            return Err(Error::InvalidCounts);
        }
        scratch.clear_transient();
        let mut shard_len: Option<usize> = None;
        for d in data {
            let sl = d.as_ref();
            if let Some(s) = shard_len {
                if sl.len() != s {
                    scratch.clear_transient();
                    return Err(Error::InvalidSize);
                }
            } else {
                if let Err(e) = self.validate_shard_len(sl.len()) {
                    scratch.clear_transient();
                    return Err(e);
                }
                shard_len = Some(sl.len());
            }
            scratch.const_ptrs_a.push(sl.as_ptr().cast());
        }
        let s = shard_len.ok_or(Error::InvalidCounts)?;
        self.stage_encode_parity(s, parity, scratch)
    }

    /// Systematic encode over a split mutable slice `&mut [&mut [u8]]` (`data, parity`).
    pub fn encode_mut_inputs<D: AsMut<[u8]>, P: AsMut<[u8]>>(
        &self,
        data: &mut [D],
        parity: &mut [P],
        scratch: &mut Scratch,
    ) -> Result<(), Error> {
        if data.len() != self.k as usize || parity.len() != self.r as usize {
            return Err(Error::InvalidCounts);
        }
        scratch.clear_transient();
        let mut shard_len: Option<usize> = None;
        for d in data.iter_mut() {
            let sl: &[u8] = d.as_mut();
            if let Some(s) = shard_len {
                if sl.len() != s {
                    scratch.clear_transient();
                    return Err(Error::InvalidSize);
                }
            } else {
                if let Err(e) = self.validate_shard_len(sl.len()) {
                    scratch.clear_transient();
                    return Err(e);
                }
                shard_len = Some(sl.len());
            }
            scratch.const_ptrs_a.push(sl.as_ptr().cast());
        }
        let s = shard_len.ok_or(Error::InvalidCounts)?;
        self.stage_encode_parity(s, parity, scratch)
    }

    /// Exact scratch workspace bytes required by [`Plan::scrub_extents`].
    pub fn scrub_scratch_bytes(
        &self,
        shard_bytes: usize,
        block_bytes: usize,
        flags: u32,
    ) -> Result<usize, Error> {
        let mut out: usize = 0;
        let rc = unsafe {
            sys::cheetah_plan_scrub_scratch_bytes(
                self.raw.as_ptr(),
                shard_bytes,
                block_bytes,
                flags,
                &mut out,
            )
        };
        Error::from_raw(rc)?;
        Ok(out)
    }

    #[inline]
    #[allow(clippy::manual_is_multiple_of)]
    fn validate_scrub_blocks(&self, shard_bytes: usize, block_bytes: usize) -> Result<usize, Error> {
        if self.recovery_count() == 0 {
            return Err(Error::Unsupported);
        }
        self.validate_shard_len(shard_bytes)?;
        let eff_blk = if block_bytes == 0 {
            SCRUB_DEFAULT_BLOCK_BYTES
        } else {
            block_bytes
        };
        if !(SCRUB_MIN_BLOCK_BYTES..=SCRUB_MAX_BLOCK_BYTES).contains(&eff_blk)
            || !eff_blk.is_power_of_two()
            || (self.gran > 1 && (eff_blk % self.gran) != 0)
            || eff_blk > shard_bytes
            || (shard_bytes % eff_blk) != 0
        {
            return Err(Error::InvalidSize);
        }
        let num_blocks = shard_bytes / eff_blk;
        (self.total_count() as usize)
            .checked_mul(num_blocks)
            .ok_or(Error::InvalidSize)
    }

    /// Generate 128-bit domain-separated sub-block witness tags across all `N = K + R` shards.
    pub fn witness_generate<S: AsRef<[u8]>>(
        &self,
        stripe_id: u64,
        block_bytes: usize,
        shards: &[S],
        out_tags: &mut [Witness128],
        scratch: &mut Scratch,
    ) -> Result<(), Error> {
        let n = self.total_count() as usize;
        if shards.len() != n {
            return Err(Error::InvalidCounts);
        }
        scratch.clear_transient();
        let mut shard_len: Option<usize> = None;
        for sh in shards {
            let sl = sh.as_ref();
            if let Some(s) = shard_len {
                if sl.len() != s {
                    scratch.clear_transient();
                    return Err(Error::InvalidSize);
                }
            } else {
                shard_len = Some(sl.len());
            }
            scratch.const_ptrs_a.push(sl.as_ptr().cast());
        }
        let s = shard_len.ok_or(Error::InvalidCounts)?;
        let total_tags = match self.validate_scrub_blocks(s, block_bytes) {
            Ok(t) => t,
            Err(e) => {
                scratch.clear_transient();
                return Err(e);
            }
        };
        if out_tags.len() < total_tags {
            scratch.clear_transient();
            return Err(Error::InvalidSize);
        }
        let rc = unsafe {
            sys::cheetah_plan_witness_generate(
                self.raw.as_ptr(),
                stripe_id,
                s,
                block_bytes,
                scratch.const_ptrs_a.as_ptr(),
                out_tags.as_mut_ptr(),
                ptr::null_mut(),
                0,
            )
        };
        scratch.clear_transient();
        Error::from_raw(rc)
    }

    /// Scrub and heal sub-block silent bit-rot across all `N = K + R` shards (Mode A with witness
    /// `tags_inout = Some(...)`, or Mode B witness-free 2-pass scrub with `tags_inout = None`).
    /// On uncorrectable blocks, returns `Err(Error::Uncorrectable)`; use [`Plan::scrub_extents_with_report`]
    /// to inspect the partial [`ScrubReport`] alongside `Error::Uncorrectable`.
    pub fn scrub_extents<S: AsMut<[u8]>>(
        &self,
        stripe_id: u64,
        block_bytes: usize,
        shards: &mut [S],
        tags_inout: Option<&mut [Witness128]>,
        flags: u32,
        scratch: &mut Scratch,
    ) -> Result<ScrubReport, Error> {
        let mut rep = ScrubReport::default();
        self.scrub_extents_with_report(
            stripe_id,
            block_bytes,
            shards,
            tags_inout,
            flags,
            &mut rep,
            scratch,
        )?;
        Ok(rep)
    }

    /// Like [`Plan::scrub_extents`], populating `out_report` even when returning `Err(Error::Uncorrectable)`.
    #[allow(clippy::too_many_arguments)]
    pub fn scrub_extents_with_report<S: AsMut<[u8]>>(
        &self,
        stripe_id: u64,
        block_bytes: usize,
        shards: &mut [S],
        tags_inout: Option<&mut [Witness128]>,
        flags: u32,
        out_report: &mut ScrubReport,
        scratch: &mut Scratch,
    ) -> Result<(), Error> {
        const ALLOWED_SCRUB_FLAGS: u32 =
            SCRUB_VERIFY_ONLY | SCRUB_DATA_ONLY | SCRUB_ALLOW_UNVERIFIED_R_PROMOTION;
        if (flags & !ALLOWED_SCRUB_FLAGS) != 0 {
            return Err(Error::InvalidArgument);
        }
        let n = self.total_count() as usize;
        if shards.len() != n {
            return Err(Error::InvalidCounts);
        }
        scratch.clear_transient();
        let mut shard_len: Option<usize> = None;
        for sh in shards.iter_mut() {
            let sl = sh.as_mut();
            if let Some(s) = shard_len {
                if sl.len() != s {
                    scratch.clear_transient();
                    return Err(Error::InvalidSize);
                }
            } else {
                shard_len = Some(sl.len());
            }
            scratch.mut_ptrs_a.push(sl.as_mut_ptr().cast());
        }
        let s = shard_len.ok_or(Error::InvalidCounts)?;
        let total_tags = match self.validate_scrub_blocks(s, block_bytes) {
            Ok(t) => t,
            Err(e) => {
                scratch.clear_transient();
                return Err(e);
            }
        };
        let tags_ptr = match tags_inout {
            Some(tags) => {
                if tags.len() < total_tags {
                    scratch.clear_transient();
                    return Err(Error::InvalidSize);
                }
                tags.as_mut_ptr()
            }
            None => ptr::null_mut(),
        };
        let req_ws = match self.scrub_scratch_bytes(s, block_bytes, flags) {
            Ok(v) => v,
            Err(e) => {
                scratch.clear_transient();
                return Err(e);
            }
        };
        let (ws_ptr, ws_len) = match scratch.workspace_args(req_ws) {
            Ok(v) => v,
            Err(e) => {
                scratch.clear_transient();
                return Err(e);
            }
        };
        *out_report = ScrubReport::default();
        let rc = unsafe {
            sys::cheetah_plan_scrub_extents(
                self.raw.as_ptr(),
                stripe_id,
                s,
                block_bytes,
                scratch.mut_ptrs_a.as_ptr(),
                tags_ptr,
                flags,
                out_report,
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

        scratch.clear_transient();
        let mut shard_len: Option<usize> = None;
        for d in data {
            // Bind `as_ref()` once per element for both length validation and FFI pointer extraction.
            let sl = d.as_ref();
            if let Some(s) = shard_len {
                if sl.len() != s {
                    scratch.clear_transient();
                    return Err(Error::InvalidSize);
                }
            } else {
                if let Err(e) = self.validate_shard_len(sl.len()) {
                    scratch.clear_transient();
                    return Err(e);
                }
                shard_len = Some(sl.len());
            }
            scratch.const_ptrs_a.push(sl.as_ptr().cast());
        }
        let s = shard_len.ok_or(Error::InvalidCounts)?;
        if r == 0 {
            scratch.clear_transient();
            return Err(Error::Unsupported);
        }
        for p in parity {
            let sl = p.as_ref();
            if sl.len() != s {
                scratch.clear_transient();
                return Err(Error::InvalidSize);
            }
            scratch.const_ptrs_b.push(sl.as_ptr().cast());
        }

        let req_ws = match self.scratch_bytes(s, OP_VERIFY, 0) {
            Ok(v) => v,
            Err(e) => {
                scratch.clear_transient();
                return Err(e);
            }
        };
        let (ws_ptr, ws_len) = match scratch.workspace_args(req_ws) {
            Ok(v) => v,
            Err(e) => {
                scratch.clear_transient();
                return Err(e);
            }
        };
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
        // Native C cheetah_plan_recover validates recover_flags before shard_bytes.
        if (recover_flags & !(RECOVER_ALL | FLAG_PREVALIDATED)) != 0 {
            return Err(Error::InvalidArgument);
        }

        // Stage all present & destination pointers in a SINGLE mutable traversal of `shards`
        // so inline fixed arrays (e.g. `[[u8; 64]; 6]`) never suffer Stacked-Borrows invalidation
        // from a second `shards.iter_mut()`, while deferring destination-size errors until C-5
        // erasure-count checks complete.
        let rec_all = (recover_flags & RECOVER_ALL) != 0;
        scratch.clear_transient();
        let mut present_len: Option<usize> = None;
        let mut first_erased_dst_len: Option<usize> = None;
        let mut erased_dst_mismatch = false;
        let mut missing_total = 0usize;
        for (i, (sh, &is_er)) in shards.iter_mut().zip(erased.iter()).enumerate() {
            scratch.erased_u8.push(u8::from(is_er));
            if is_er {
                missing_total += 1;
                if i < k || rec_all {
                    let sl = sh.as_mut();
                    let len_i = sl.len();
                    if let Some(prev_dst) = first_erased_dst_len {
                        if len_i != prev_dst {
                            erased_dst_mismatch = true;
                        }
                    } else {
                        first_erased_dst_len = Some(len_i);
                    }
                    scratch.mut_ptrs_a.push(sl.as_mut_ptr().cast());
                } else {
                    scratch.mut_ptrs_a.push(ptr::null_mut());
                }
            } else {
                let sl = sh.as_mut();
                let len_i = sl.len();
                if let Err(e) = self.validate_shard_len(len_i) {
                    scratch.clear_transient();
                    return Err(e);
                }
                if let Some(prev) = present_len {
                    if len_i != prev {
                        scratch.clear_transient();
                        return Err(Error::InvalidSize);
                    }
                } else {
                    present_len = Some(len_i);
                }
                scratch.mut_ptrs_a.push(sl.as_mut_ptr().cast());
            }
        }
        if missing_total > r {
            scratch.clear_transient();
            return Err(Error::NeedMoreData);
        }
        let s = match present_len {
            Some(v) => v,
            None => {
                scratch.clear_transient();
                return Err(Error::NeedMoreData);
            }
        };
        if erased_dst_mismatch || first_erased_dst_len.is_some_and(|d| d != s) {
            scratch.clear_transient();
            return Err(Error::InvalidSize);
        }

        let req_ws = match self.scratch_bytes(s, OP_RECOVER, 0) {
            Ok(v) => v,
            Err(e) => {
                scratch.clear_transient();
                return Err(e);
            }
        };
        let (ws_ptr, ws_len) = match scratch.workspace_args(req_ws) {
            Ok(v) => v,
            Err(e) => {
                scratch.clear_transient();
                return Err(e);
            }
        };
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

    /// Crate-internal helper for [`compat::ShredCoder::reconstruct_with_scratch`] eliminating
    /// temporary `Vec<bool>` and `Vec<&mut [u8]>` heap allocations on loss.
    pub(crate) fn recover_option_vecs(
        &self,
        shards: &mut [Option<Vec<u8>>],
        recover_parity: bool,
        scratch: &mut Scratch,
    ) -> Result<(), Error> {
        let k = self.k as usize;
        let r = self.r as usize;
        let n = k + r;
        if shards.len() != n {
            return Err(Error::InvalidCounts);
        }

        let mut shard_len: Option<usize> = None;
        let mut missing_total = 0usize;
        for slot in shards.iter() {
            match slot {
                Some(buf) => {
                    self.validate_shard_len(buf.len())?;
                    if let Some(prev) = shard_len {
                        if buf.len() != prev {
                            return Err(Error::InvalidSize);
                        }
                    } else {
                        shard_len = Some(buf.len());
                    }
                }
                None => missing_total += 1,
            }
        }
        if missing_total > r {
            return Err(Error::NeedMoreData);
        }
        let s = shard_len.ok_or(Error::NeedMoreData)?;
        if missing_total == 0 {
            return Ok(());
        }

        scratch.clear_transient();
        for (i, slot) in shards.iter_mut().enumerate() {
            if slot.is_none() {
                scratch.erased_u8.push(1);
                if i < k || recover_parity {
                    let mut v = vec![0u8; s];
                    scratch.mut_ptrs_a.push(v.as_mut_ptr().cast());
                    *slot = Some(v);
                } else {
                    scratch.mut_ptrs_a.push(ptr::null_mut());
                }
            } else {
                scratch.erased_u8.push(0);
                let v = slot.as_mut().expect("checked is_some");
                scratch.mut_ptrs_a.push(v.as_mut_ptr().cast());
            }
        }

        let rollback = |shards_out: &mut [Option<Vec<u8>>], sc: &mut Scratch| {
            for (slot, &er) in shards_out.iter_mut().zip(sc.erased_u8.iter()) {
                if er != 0 {
                    *slot = None;
                }
            }
            sc.clear_transient();
        };

        let req_ws = match self.scratch_bytes(s, OP_RECOVER, 0) {
            Ok(v) => v,
            Err(e) => {
                rollback(shards, scratch);
                return Err(e);
            }
        };
        let (ws_ptr, ws_len) = match scratch.workspace_args(req_ws) {
            Ok(v) => v,
            Err(e) => {
                rollback(shards, scratch);
                return Err(e);
            }
        };
        let flags = if recover_parity {
            RECOVER_ALL
        } else {
            RECOVER_DATA_ONLY
        };
        let rc = unsafe {
            sys::cheetah_plan_recover(
                self.raw.as_ptr(),
                s,
                scratch.mut_ptrs_a.as_ptr(),
                scratch.erased_u8.as_ptr(),
                flags,
                ws_ptr,
                ws_len,
            )
        };
        if rc != sys::CHEETAH_SUCCESS {
            rollback(shards, scratch);
            return Error::from_raw(rc);
        }
        scratch.clear_transient();
        Ok(())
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

        // Bind `let sl = sh.as_ref();` ONCE per present shard for both length validation and
        // pointer extraction (preventing stateful `AsRef` double-call OOB FFI reads, W4-P0-16).
        scratch.clear_transient();
        let mut present_len: Option<usize> = None;
        let mut missing_total = 0usize;
        for (i, sh) in shards.iter().enumerate() {
            let is_er = !erased.is_empty() && erased[i];
            scratch.erased_u8.push(u8::from(is_er));
            if is_er {
                missing_total += 1;
                scratch.const_ptrs_a.push(ptr::null());
            } else {
                let sl = sh.as_ref();
                let len_i = sl.len();
                if let Err(e) = self.validate_shard_len(len_i) {
                    scratch.clear_transient();
                    return Err(e);
                }
                if let Some(prev) = present_len {
                    if len_i != prev {
                        scratch.clear_transient();
                        return Err(Error::InvalidSize);
                    }
                } else {
                    present_len = Some(len_i);
                }
                scratch.const_ptrs_a.push(sl.as_ptr().cast());
            }
        }
        if missing_total > r {
            scratch.clear_transient();
            return Err(Error::NeedMoreData);
        }
        if r == 0 {
            scratch.clear_transient();
            return Err(Error::Unsupported);
        }
        let s = match present_len {
            Some(v) => v,
            None => {
                scratch.clear_transient();
                return Err(Error::NeedMoreData);
            }
        };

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
        let req_ws = match self.scratch_bytes(s, OP_LOCATE, 0) {
            Ok(v) => v,
            Err(e) => {
                scratch.clear_transient();
                return Err(e);
            }
        };
        let (ws_ptr, ws_len) = match scratch.workspace_args(req_ws) {
            Ok(v) => v,
            Err(e) => {
                scratch.clear_transient();
                return Err(e);
            }
        };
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

        // Mirror native C cheetah_plan_correct C-5 validation order in a SINGLE `shards.iter_mut()`
        // traversal (avoiding Stacked-Borrows invalidation on inline arrays like `[[u8; 64]; 6]`):
        // Step 1: Validate present shard sizes/granularity while staging active erased destinations.
        let allowed = CORRECT_ALL | CORRECT_COLLABORATIVE_IRS | FLAG_PREVALIDATED;
        let flags_valid = (correct_flags & !allowed) == 0;
        let corr_all = flags_valid && ((correct_flags & CORRECT_ALL) != 0);
        scratch.clear_transient();
        let mut present_len: Option<usize> = None;
        let mut first_erased_dst_len: Option<usize> = None;
        let mut erased_dst_mismatch = false;
        let mut missing_total = 0usize;
        for (i, sh) in shards.iter_mut().enumerate() {
            let is_er = !erased.is_empty() && erased[i];
            scratch.erased_u8.push(u8::from(is_er));
            if is_er {
                missing_total += 1;
                if flags_valid && (i < k || corr_all) {
                    let sl = sh.as_mut();
                    let len_i = sl.len();
                    if let Some(prev_dst) = first_erased_dst_len {
                        if len_i != prev_dst {
                            erased_dst_mismatch = true;
                        }
                    } else {
                        first_erased_dst_len = Some(len_i);
                    }
                    scratch.mut_ptrs_a.push(sl.as_mut_ptr().cast());
                } else {
                    scratch.mut_ptrs_a.push(ptr::null_mut());
                }
            } else {
                let sl = sh.as_mut();
                let len_i = sl.len();
                if let Err(e) = self.validate_shard_len(len_i) {
                    scratch.clear_transient();
                    return Err(e);
                }
                if let Some(prev) = present_len {
                    if len_i != prev {
                        scratch.clear_transient();
                        return Err(Error::InvalidSize);
                    }
                } else {
                    present_len = Some(len_i);
                }
                scratch.mut_ptrs_a.push(sl.as_mut_ptr().cast());
            }
        }

        // Step 2: Validate correct_flags (AFTER present shard size check, BEFORE erasure counts / R==0).
        if !flags_valid {
            scratch.clear_transient();
            return Err(Error::InvalidArgument);
        }

        // Step 3: Erasure count & R == 0 checks.
        if missing_total > r {
            scratch.clear_transient();
            return Err(Error::NeedMoreData);
        }
        if r == 0 {
            scratch.clear_transient();
            return Err(Error::Unsupported);
        }
        let s = match present_len {
            Some(v) => v,
            None => {
                scratch.clear_transient();
                return Err(Error::NeedMoreData);
            }
        };

        // Step 4: Enforce destination length == s after C-5 precedence checks.
        if erased_dst_mismatch || first_erased_dst_len.is_some_and(|d| d != s) {
            scratch.clear_transient();
            return Err(Error::InvalidSize);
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
        let req_ws = match self.scratch_bytes(s, OP_CORRECT, 0) {
            Ok(v) => v,
            Err(e) => {
                scratch.clear_transient();
                return Err(e);
            }
        };
        let (ws_ptr, ws_len) = match self_ws_for_correct(scratch, req_ws) {
            Ok(v) => v,
            Err(e) => {
                scratch.clear_transient();
                return Err(e);
            }
        };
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

        // Mirror native C cheetah_plan_update_parity C-5 validation order (W4-P1-17):
        // Step 1: Validate shard_bytes & uniform slice sizes BEFORE `num_updates > K`!
        scratch.clear_transient();
        let mut shard_len: Option<usize> = match updates.first() {
            Some(ParityUpdate::Replace { old_data, .. }) => Some(old_data.len()),
            Some(ParityUpdate::Delta { delta, .. }) => Some(delta.len()),
            None => None,
        };
        if let Some(s0) = shard_len {
            self.validate_shard_len(s0)?;
        }
        for upd in updates {
            match *upd {
                ParityUpdate::Replace {
                    old_data, new_data, ..
                } => {
                    let s0 = shard_len.expect("non-empty updates");
                    if old_data.len() != s0 || new_data.len() != s0 {
                        return Err(Error::InvalidSize);
                    }
                }
                ParityUpdate::Delta { delta, .. } => {
                    let s0 = shard_len.expect("non-empty updates");
                    if delta.len() != s0 {
                        return Err(Error::InvalidSize);
                    }
                }
            }
        }
        for p in parity.iter_mut() {
            // Bind `as_mut()` once per parity shard.
            let sl = p.as_mut();
            if let Some(s0) = shard_len {
                if sl.len() != s0 {
                    scratch.clear_transient();
                    return Err(Error::InvalidSize);
                }
            } else {
                if let Err(e) = self.validate_shard_len(sl.len()) {
                    scratch.clear_transient();
                    return Err(e);
                }
                shard_len = Some(sl.len());
            }
            scratch.mut_ptrs_a.push(sl.as_mut_ptr().cast());
        }
        let s = match shard_len {
            Some(n) => n,
            None => return Ok(()),
        };

        // Step 2: Validate update count <= K (AFTER shard_bytes / granularity validation).
        if updates.len() > k {
            scratch.clear_transient();
            return Err(Error::InvalidArgument);
        }
        let u = match u32::try_from(updates.len()) {
            Ok(v) => v,
            Err(_) => {
                scratch.clear_transient();
                return Err(Error::InvalidArgument);
            }
        };

        // Step 3: Validate indices and stage C descriptors (`0` allocations when pre-reserved).
        for upd in updates {
            match *upd {
                ParityUpdate::Replace {
                    original_index,
                    old_data,
                    new_data,
                } => {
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

        let req_ws = match self.scratch_bytes(s, OP_UPDATE, u) {
            Ok(v) => v,
            Err(e) => {
                scratch.clear_transient();
                return Err(e);
            }
        };
        let (ws_ptr, ws_len) = match scratch.workspace_args(req_ws) {
            Ok(v) => v,
            Err(e) => {
                scratch.clear_transient();
                return Err(e);
            }
        };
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
fn self_ws_for_correct(
    scratch: &mut Scratch,
    req_ws: usize,
) -> Result<(*mut c_void, usize), Error> {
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
    use std::cell::Cell;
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

        // W4-P1-17: Exact C-5 validation precedence matching native C entrypoints:
        // 1) Scratch::for_plan_ops checks op_mask & max_updates BEFORE shard_bytes (matching cheetah_plan_scratch_bytes)
        assert_eq!(
            Scratch::for_plan_ops(&p16, 0, 0, 0).unwrap_err(),
            Error::InvalidArgument
        );
        assert_eq!(
            Scratch::for_plan_ops(&p16, 0, 1 << 6, 0).unwrap_err(),
            Error::InvalidArgument
        );
        assert_eq!(
            Scratch::for_plan_ops(&p16, 0, OP_UPDATE, 261).unwrap_err(),
            Error::InvalidArgument
        );
        // 2) Plan::correct checks shard_bytes / granularity BEFORE correct_flags
        let mut odd_shards16: Vec<Vec<u8>> = (0..268).map(|_| vec![0u8; 63]).collect();
        assert_eq!(
            p16.correct(&mut odd_shards16, &[], 0xDEAD_BEEF, &mut sc)
                .unwrap_err(),
            Error::InvalidSize
        );
        let mut valid_shards16: Vec<Vec<u8>> = (0..268).map(|_| vec![0u8; 64]).collect();
        let all_erased16 = vec![true; 268];
        assert_eq!(
            p16.correct(&mut valid_shards16, &all_erased16, 0xDEAD_BEEF, &mut sc)
                .unwrap_err(),
            Error::InvalidArgument
        );
        // 3) Plan::update_parity checks shard_bytes / granularity BEFORE updates.len() > K
        let bad_buf = [0u8; 63];
        let over_k_bad_size: Vec<ParityUpdate<'_>> =
            (0..261).map(|_| ParityUpdate::delta(0, &bad_buf)).collect();
        let mut par16_odd: Vec<Vec<u8>> = (0..8).map(|_| vec![0u8; 63]).collect();
        assert_eq!(
            p16.update_parity(&over_k_bad_size, &mut par16_odd, &mut sc)
                .unwrap_err(),
            Error::InvalidSize
        );
        let ok_buf = [0u8; 64];
        let over_k_ok_size: Vec<ParityUpdate<'_>> =
            (0..261).map(|_| ParityUpdate::delta(0, &ok_buf)).collect();
        let mut par16_ok: Vec<Vec<u8>> = (0..8).map(|_| vec![0u8; 64]).collect();
        assert_eq!(
            p16.update_parity(&over_k_ok_size, &mut par16_ok, &mut sc)
                .unwrap_err(),
            Error::InvalidArgument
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
    fn ffi_constants_and_prevalidated_flag_parity() {
        // Result codes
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
        assert_eq!(Engine::Auto.name(), "AUTO");
        assert_eq!(Engine::Direct.name(), "DIRECT");
        assert_eq!(Engine::Gf256Lch.name(), "GF256_LCH");
        assert_eq!(Engine::PhiLch16.name(), "PHILCH16");
        assert_eq!(Engine::PhiLch32.name(), "PHILCH32");
        assert_eq!(CpuIsa::NeonSha3.name(), "NEON_SHA3");
        assert_eq!(CpuIsa::Sve2.name(), "SVE2");
        assert_eq!(CpuIsa::WasmSimd128.name(), "WASM_SIMD128");

        // W4-P0-14: Verify every CHEETAH_OP_*, CHEETAH_RECOVER_*, CHEETAH_CORRECT_*,
        // CHEETAH_FLAG_*, CHEETAH_NT_*, and CHEETAH_REPORT_* constant matches include/cheetah.h.
        assert_eq!(sys::CHEETAH_ALIGNMENT, unsafe { sys::cheetah_alignment() });
        assert_eq!(sys::CHEETAH_MAX_SHARDS, 16_777_216);
        assert_eq!(sys::CHEETAH_SPIN_HOLD_OFF, 0xFFFF_FFFF);

        assert_eq!(sys::CHEETAH_OP_ENCODE, 1 << 0);
        assert_eq!(sys::CHEETAH_OP_RECOVER, 1 << 1);
        assert_eq!(sys::CHEETAH_OP_VERIFY, 1 << 2);
        assert_eq!(sys::CHEETAH_OP_LOCATE, 1 << 3);
        assert_eq!(sys::CHEETAH_OP_CORRECT, 1 << 4);
        assert_eq!(sys::CHEETAH_OP_UPDATE, 1 << 5);
        assert_eq!(
            sys::CHEETAH_OP_ALL,
            sys::CHEETAH_OP_ENCODE
                | sys::CHEETAH_OP_RECOVER
                | sys::CHEETAH_OP_VERIFY
                | sys::CHEETAH_OP_LOCATE
                | sys::CHEETAH_OP_CORRECT
                | sys::CHEETAH_OP_UPDATE
        );
        assert_eq!(sys::CHEETAH_OP_ALL, 0x3F);

        assert_eq!(sys::CHEETAH_RECOVER_DATA_ONLY, 0);
        assert_eq!(sys::CHEETAH_RECOVER_ALL, 1);
        assert_eq!(sys::CHEETAH_CORRECT_DATA_ONLY, 0);
        assert_eq!(sys::CHEETAH_CORRECT_ALL, 1);
        assert_eq!(sys::CHEETAH_CORRECT_COLLABORATIVE_IRS, 4);
        assert_eq!(sys::CHEETAH_FLAG_PREVALIDATED, 0x80);
        assert_eq!(FLAG_PREVALIDATED, 0x80);
        assert_eq!(sys::CHEETAH_REPORT_TRUNCATED, 1);

        assert_eq!(sys::CHEETAH_NT_AUTO, 0);
        assert_eq!(sys::CHEETAH_NT_OFF, 1);
        assert_eq!(sys::CHEETAH_NT_ALWAYS, 2);

        // Verify C runtime accepts every NT_* policy and rejects out-of-range NT policy = 3.
        let def_opts = unsafe { sys::cheetah_options_default() };
        assert_eq!(def_opts.engine, sys::CHEETAH_ENGINE_AUTO);
        assert_eq!(def_opts.cpu_isa, sys::CHEETAH_ISA_AUTO);
        assert_eq!(def_opts.nt_policy, sys::CHEETAH_NT_AUTO);
        for nt in [NtPolicy::Auto, NtPolicy::Off, NtPolicy::Always] {
            let _p = Plan::with_options(4, 2, &Options::new().with_nt_policy(nt)).expect("nt ok");
        }
        {
            let mut bad_opts = def_opts;
            bad_opts.nt_policy = 3;
            let mut out_p: *mut sys::CheetahPlan = ptr::null_mut();
            let rc = unsafe { sys::cheetah_plan_create(4, 2, &bad_opts, &mut out_p) };
            assert_eq!(rc, sys::CHEETAH_INVALID_ARGUMENT);
        }

        // Verify C runtime accepts every OP_* bit and rejects bit 6 (1 << 6).
        let plan = Plan::new(8, 4).expect("8+4");
        for op in [
            OP_ENCODE,
            OP_RECOVER,
            OP_VERIFY,
            OP_LOCATE,
            OP_CORRECT,
            OP_UPDATE,
            OP_ALL,
        ] {
            let _ = plan.scratch_bytes(256, op, 2).expect("valid op");
        }
        assert_eq!(
            plan.scratch_bytes(256, 1 << 6, 0).unwrap_err(),
            Error::InvalidArgument
        );

        // Real recover & correct execution using FLAG_PREVALIDATED (0x80) end-to-end!
        let s = 256usize;
        let mut sc = Scratch::for_plan(&plan, s).expect("scratch");
        let mut shards: Vec<Vec<u8>> = (0..12)
            .map(|i| {
                let mut v = vec![0u8; s];
                if i < 8 {
                    fill_det(&mut v, i, 777);
                }
                v
            })
            .collect();
        {
            let (dm, pm) = shards.split_at_mut(8);
            plan.encode_mut_inputs(dm, pm, &mut sc).expect("encode");
        }
        let golden = shards.clone();

        // Recover with RECOVER_ALL | FLAG_PREVALIDATED and RECOVER_DATA_ONLY | FLAG_PREVALIDATED
        let mut erased = [false; 12];
        erased[2] = true;
        erased[10] = true;
        shards[2].fill(0xEE);
        shards[10].fill(0xEE);
        plan.recover_with_flags(
            &mut shards,
            &erased,
            RECOVER_ALL | FLAG_PREVALIDATED,
            &mut sc,
        )
        .expect("recover_with_flags PREVALIDATED");
        assert_eq!(shards, golden);

        erased = [false; 12];
        erased[5] = true;
        shards[5].fill(0xCC);
        plan.recover_with_flags(
            &mut shards,
            &erased,
            RECOVER_DATA_ONLY | FLAG_PREVALIDATED,
            &mut sc,
        )
        .expect("recover DATA_ONLY | PREVALIDATED");
        assert_eq!(shards, golden);

        // Correct with CORRECT_ALL | FLAG_PREVALIDATED and CORRECT_ALL | CORRECT_COLLABORATIVE_IRS | FLAG_PREVALIDATED
        shards[1][17] ^= 0x5A;
        shards[9][200] ^= 0xA5;
        {
            let rep = plan
                .correct(&mut shards, &[], CORRECT_ALL | FLAG_PREVALIDATED, &mut sc)
                .expect("correct PREVALIDATED");
            assert_eq!(rep.error_indices, &[1, 9]);
        }
        assert_eq!(shards, golden);

        for (t, &idx) in [0usize, 4, 9].iter().enumerate() {
            fill_det(&mut shards[idx], idx, 0xBEEF_0000 + t as u64);
        }
        {
            let rep = plan
                .correct(
                    &mut shards,
                    &[],
                    CORRECT_ALL | CORRECT_COLLABORATIVE_IRS | FLAG_PREVALIDATED,
                    &mut sc,
                )
                .expect("correct COLLABORATIVE_IRS | PREVALIDATED");
            assert_eq!(rep.error_indices, &[0, 4, 9]);
        }
        assert_eq!(shards, golden);

        // Verify legacy bogus 0x100 is rejected by both safe Rust wrappers and direct raw C FFI!
        assert_eq!(
            plan.recover_with_flags(&mut shards, &[false; 12], 0x100, &mut sc)
                .unwrap_err(),
            Error::InvalidArgument
        );
        assert_eq!(
            plan.correct(&mut shards, &[], 0x100, &mut sc).unwrap_err(),
            Error::InvalidArgument
        );
        let raw_ptrs: Vec<*mut c_void> = shards
            .iter_mut()
            .map(|v| v.as_mut_ptr().cast::<c_void>())
            .collect();
        let raw_erased = [0u8; 12];
        let req_ws = plan.scratch_bytes(s, OP_ALL, 0).expect("scratch_bytes");
        let (ws_ptr, ws_len) = sc.workspace_args(req_ws).expect("workspace_args");
        let rc_rec = unsafe {
            sys::cheetah_plan_recover(
                plan.raw.as_ptr(),
                s,
                raw_ptrs.as_ptr(),
                raw_erased.as_ptr(),
                0x100,
                ws_ptr,
                ws_len,
            )
        };
        assert_eq!(rc_rec, sys::CHEETAH_INVALID_ARGUMENT);
        let mut raw_rep = sys::CheetahErrorReport {
            error_indices: ptr::null_mut(),
            max_locations: 0,
            num_errors: 0,
            num_erasures: 0,
            flags_out: 0,
        };
        let rc_cor = unsafe {
            sys::cheetah_plan_correct(
                plan.raw.as_ptr(),
                s,
                raw_ptrs.as_ptr(),
                ptr::null(),
                0x100,
                &mut raw_rep,
                ws_ptr,
                ws_len,
            )
        };
        assert_eq!(rc_cor, sys::CHEETAH_INVALID_ARGUMENT);
    }

    #[test]
    fn inline_fixed_shard_arrays_recover_and_correct_single_borrow() {
        let plan = Plan::new(4, 2).expect("4+2 plan");
        let mut sc = Scratch::for_plan(&plan, 64).expect("scratch");
        let mut shards = [[0u8; 64]; 6];
        for (i, slot) in shards[..4].iter_mut().enumerate() {
            fill_det(slot, i, 0x5150_0000);
        }
        {
            let (d, p) = shards.split_at_mut(4);
            plan.encode_mut_inputs(d, p, &mut sc).expect("encode inline");
        }
        let golden = shards;
        assert!(plan.verify(&shards[..4], &shards[4..], &mut sc).expect("verify inline"));

        // Erase 1 data + 1 parity shard in inline [[u8; 64]; 6] and recover all in place.
        shards[1] = [0xEE; 64];
        shards[5] = [0xEE; 64];
        let erased = [false, true, false, false, false, true];
        plan.recover(&mut shards, &erased, true, &mut sc)
            .expect("recover inline [[u8; 64]; 6]");
        assert_eq!(shards, golden);

        // Corrupt 1 shard (2*1 + 0 <= 2) in inline [[u8; 64]; 6] and correct in place.
        shards[2][17] ^= 0xA5;
        {
            let rep = plan
                .correct(&mut shards, &[], CORRECT_ALL, &mut sc)
                .expect("correct inline [[u8; 64]; 6]");
            assert_eq!(rep.error_indices, &[2]);
            assert_eq!(rep.num_errors, 1);
            assert_eq!(rep.num_erasures, 0);
        }
        assert_eq!(shards, golden);

        // Erase 1 data shard (missing_total = 1 > 0) in inline [[u8; 64]; 6] and correct in place,
        // exercising the erasure-destination staging path on inline arrays (R3-P1-32).
        shards[1] = [0xDD; 64];
        let erased_one = [false, true, false, false, false, false];
        {
            let rep = plan
                .correct(&mut shards, &erased_one, CORRECT_ALL, &mut sc)
                .expect("correct inline [[u8; 64]; 6] with 1 erasure");
            assert!(rep.error_indices.is_empty());
            assert_eq!(rep.num_errors, 0);
            assert_eq!(rep.num_erasures, 1);
        }
        assert_eq!(shards, golden);

        // Deprecated AlignedBuf::ensure_scratch safe forwarding wrapper check.
        let mut ab = AlignedBuf::new(32).expect("alloc 32");
        ab.as_mut_slice().fill(0x7B);
        #[allow(deprecated)]
        ab.ensure_scratch(96).expect("ensure_scratch 96");
        assert_eq!(ab.len(), 96);
        assert!(ab.as_slice()[..32].iter().all(|&b| b == 0x7B));
        assert!(ab.as_slice()[32..].iter().all(|&b| b == 0));
    }

    #[test]
    fn aligned_buf_growth_zero_inits_and_preserves_prefix() {
        let mut buf = AlignedBuf::with_len(67).expect("alloc 67 B");
        assert_eq!(buf.len(), 67);
        assert_eq!(buf.capacity(), 67);
        assert!(buf.iter().all(|&x| x == 0));

        for (i, b) in buf.as_mut_slice().iter_mut().enumerate() {
            *b = ((i * 29 + 11) & 0xFF) as u8;
        }
        let expected_prefix = buf.as_slice().to_vec();

        // Grow beyond capacity via ensure_len: preserves prefix and zero-inits newly exposed tail.
        buf.ensure_len(513).expect("grow to 513 B");
        assert_eq!(buf.len(), 513);
        assert_eq!(&buf[..67], expected_prefix.as_slice());
        assert!(buf[67..].iter().all(|&x| x == 0));

        // Dirty tail bytes [100..513), shrink to 100 via resize, then re-grow within capacity to 400:
        // re-exposed bytes [100..400) MUST be freshly zero-initialized!
        buf[100..513].fill(0xFE);
        buf.resize(100).expect("shrink to 100 B");
        assert_eq!(buf.len(), 100);
        assert_eq!(buf.capacity(), 513);
        assert_eq!(&buf[..67], expected_prefix.as_slice());
        assert!(buf[67..100].iter().all(|&x| x == 0));

        buf.resize(400).expect("re-grow within capacity to 400 B");
        assert_eq!(buf.len(), 400);
        assert_eq!(&buf[..67], expected_prefix.as_slice());
        assert!(buf[67..400].iter().all(|&x| x == 0));
    }

    struct StatefulShard {
        data: Vec<u8>,
        ref_calls: Cell<usize>,
        mut_calls: usize,
    }

    impl StatefulShard {
        fn new(data: Vec<u8>) -> Self {
            Self {
                data,
                ref_calls: Cell::new(0),
                mut_calls: 0,
            }
        }
    }

    impl AsRef<[u8]> for StatefulShard {
        fn as_ref(&self) -> &[u8] {
            let c = self.ref_calls.get();
            self.ref_calls.set(c + 1);
            // If called more than once in a single Plan operation, return empty slice to trap
            // any double-AsRef OOB FFI read bug!
            if c == 0 {
                self.data.as_slice()
            } else {
                &[]
            }
        }
    }

    impl AsMut<[u8]> for StatefulShard {
        fn as_mut(&mut self) -> &mut [u8] {
            let c = self.mut_calls;
            self.mut_calls += 1;
            if c == 0 {
                self.data.as_mut_slice()
            } else {
                &mut []
            }
        }
    }

    #[test]
    fn stateful_as_ref_and_as_mut_bound_once_per_element() {
        let k = 4usize;
        let r = 4usize;
        let s = 64usize;
        let plan = Plan::new(k as u32, r as u32).expect("4+4");
        let mut sc = Scratch::for_plan(&plan, s).expect("scratch");

        let mut shards: Vec<StatefulShard> = (0..(k + r))
            .map(|i| {
                let mut v = vec![0u8; s];
                if i < k {
                    fill_det(&mut v, i, 5150);
                }
                StatefulShard::new(v)
            })
            .collect();

        // encode
        {
            let (d, p) = shards.split_at_mut(k);
            plan.encode(d, p, &mut sc).expect("encode stateful");
        }
        for sh in &mut shards {
            assert!(sh.ref_calls.get() <= 1 && sh.mut_calls <= 1);
            sh.ref_calls.set(0);
            sh.mut_calls = 0;
        }

        // verify
        assert!(plan
            .verify(&shards[..k], &shards[k..], &mut sc)
            .expect("verify stateful"));
        for sh in &mut shards {
            assert_eq!(sh.ref_calls.get(), 1);
            sh.ref_calls.set(0);
        }

        // locate_into with 1 corruption and 1 erasure
        let saved0 = shards[0].data.clone();
        let saved1 = shards[1].data.clone();
        shards[1].data[7] ^= 0x33;
        let erased = [true, false, false, false, false, false, false, false];
        shards[0].data.clear(); // erased slot is empty!
        let mut out_idx = [0u32; 4];
        let sum = plan
            .locate_into(&shards, &erased, &mut out_idx, &mut sc)
            .expect("locate_into stateful");
        assert_eq!(sum.num_errors, 1);
        assert_eq!(&out_idx[..sum.written], &[1]);
        assert_eq!(shards[0].ref_calls.get(), 0, "erased shard never read");
        for sh in &shards[1..] {
            assert_eq!(sh.ref_calls.get(), 1, "present shard bound once");
            sh.ref_calls.set(0);
        }

        // correct repairs both erased slot 0 and corrupted slot 1 with 1 as_mut() call per slot
        shards[0].data = vec![0u8; s];
        {
            let rep = plan
                .correct(&mut shards, &erased, CORRECT_ALL, &mut sc)
                .expect("correct stateful");
            assert_eq!(rep.error_indices, &[1]);
        }
        for sh in &mut shards {
            assert_eq!(sh.mut_calls, 1);
            sh.mut_calls = 0;
        }
        assert_eq!(shards[0].data, saved0);
        assert_eq!(shards[1].data, saved1);

        // recover_with_flags
        shards[2].data.fill(0);
        let erased_rec = [false, false, true, false, false, true, false, false];
        shards[5].data.clear(); // non-recovered parity slot never touched when RECOVER_DATA_ONLY
        plan.recover_with_flags(&mut shards, &erased_rec, RECOVER_DATA_ONLY, &mut sc)
            .expect("recover stateful");
        for (idx, sh) in shards.iter().enumerate() {
            if idx == 5 {
                assert_eq!(sh.mut_calls, 0);
            } else {
                assert_eq!(sh.mut_calls, 1);
            }
        }
    }

    #[test]
    fn scratch_preallocates_u128_updates_with_zero_hotpath_reallocations() {
        let k = 256usize;
        let r = 16usize;
        let s = 128usize;
        let u = 128usize; // U >= 65 regression test for W4-P0-16!
        let plan = Plan::new(k as u32, r as u32).expect("256+16");
        let sc = Scratch::for_plan(&plan, s).expect("Scratch::for_plan");
        assert!(sc.updates.capacity() >= k);

        // Also test Scratch::ensure_for_ops with explicit max_updates = 128
        let mut sc_u128 = Scratch::new();
        sc_u128
            .ensure_for_ops(&plan, s, OP_ENCODE | OP_UPDATE | OP_VERIFY, u as u32)
            .expect("ensure_for_ops U=128");
        assert!(sc_u128.updates.capacity() >= u);

        let mut shards: Vec<Vec<u8>> = (0..(k + r))
            .map(|i| {
                let mut v = vec![0u8; s];
                if i < k {
                    fill_det(&mut v, i, 31337);
                }
                v
            })
            .collect();
        {
            let (dm, pm) = shards.split_at_mut(k);
            plan.encode_mut_inputs(dm, pm, &mut sc_u128)
                .expect("encode 256+16");
        }

        let deltas: Vec<Vec<u8>> = (0..u)
            .map(|t| {
                let mut d = vec![0u8; s];
                fill_det(&mut d, t, 88888);
                let idx = (t * 2) % k;
                for (dst, &b) in shards[idx].iter_mut().zip(d.iter()) {
                    *dst ^= b;
                }
                d
            })
            .collect();
        let upd_descs: Vec<ParityUpdate<'_>> = deltas
            .iter()
            .enumerate()
            .map(|(t, d)| ParityUpdate::delta(((t * 2) % k) as u32, d.as_slice()))
            .collect();

        let ws_ptr_before = sc_u128.workspace.ptr;
        let ws_cap_before = sc_u128.workspace_capacity();
        let upd_ptr_before = sc_u128.updates.as_ptr();
        let upd_cap_before = sc_u128.updates.capacity();
        let mut_ptr_before = sc_u128.mut_ptrs_a.as_ptr();
        let mut_cap_before = sc_u128.mut_ptrs_a.capacity();

        plan.update_parity(&upd_descs, &mut shards[k..], &mut sc_u128)
            .expect("update_parity U=128");

        assert_eq!(sc_u128.workspace.ptr, ws_ptr_before);
        assert_eq!(sc_u128.workspace_capacity(), ws_cap_before);
        assert_eq!(sc_u128.updates.as_ptr(), upd_ptr_before);
        assert_eq!(sc_u128.updates.capacity(), upd_cap_before);
        assert_eq!(sc_u128.mut_ptrs_a.as_ptr(), mut_ptr_before);
        assert_eq!(sc_u128.mut_ptrs_a.capacity(), mut_cap_before);

        assert!(plan
            .verify(&shards[..k], &shards[k..], &mut sc_u128)
            .expect("verify after U=128 update"));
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

        let mut sc = Scratch::for_plan(coder.plan(), s).expect("scratch");
        let mut_ptr_before = sc.mut_ptrs_a.as_ptr();
        let er_ptr_before = sc.erased_u8.as_ptr();

        let mut opt_stripe: Vec<Option<Vec<u8>>> = stripe.into_iter().map(Some).collect();
        for i in (0..64).step_by(2) {
            opt_stripe[i] = None;
        }
        coder
            .reconstruct_with_scratch(&mut opt_stripe, true, &mut sc)
            .expect("reconstruct");
        assert_eq!(sc.mut_ptrs_a.as_ptr(), mut_ptr_before);
        assert_eq!(sc.erased_u8.as_ptr(), er_ptr_before);
        for (i, slot) in opt_stripe.iter().enumerate() {
            assert_eq!(slot.as_deref().unwrap(), golden[i].as_slice());
        }
    }

    // Minimal pure-std SHA-256 + JSON helpers for cross-ISA golden wire vector verification.
    fn sha256_hex(data: &[u8]) -> String {
        const K_CONST: [u32; 64] = [
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
            0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
            0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
            0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
            0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
            0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
            0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
            0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
            0xc67178f2,
        ];
        let mut h: [u32; 8] = [
            0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
            0x5be0cd19,
        ];
        let bit_len = (data.len() as u64) * 8;
        let mut msg = data.to_vec();
        msg.push(0x80);
        while (msg.len() % 64) != 56 {
            msg.push(0);
        }
        msg.extend_from_slice(&bit_len.to_be_bytes());
        for chunk in msg.chunks_exact(64) {
            let mut w = [0u32; 64];
            for i in 0..16 {
                w[i] = u32::from_be_bytes(chunk[4 * i..4 * i + 4].try_into().unwrap());
            }
            for i in 16..64 {
                let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
                let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
                w[i] = w[i - 16]
                    .wrapping_add(s0)
                    .wrapping_add(w[i - 7])
                    .wrapping_add(s1);
            }
            let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
            for i in 0..64 {
                let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
                let ch = (e & f) ^ ((!e) & g);
                let t1 = hh
                    .wrapping_add(s1)
                    .wrapping_add(ch)
                    .wrapping_add(K_CONST[i])
                    .wrapping_add(w[i]);
                let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
                let maj = (a & b) ^ (a & c) ^ (b & c);
                let t2 = s0.wrapping_add(maj);
                hh = g;
                g = f;
                f = e;
                e = d.wrapping_add(t1);
                d = c;
                c = b;
                b = a;
                a = t1.wrapping_add(t2);
            }
            for (dst, add) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
                *dst = dst.wrapping_add(add);
            }
        }
        let mut out = String::with_capacity(64);
        for word in h {
            use std::fmt::Write;
            let _ = write!(&mut out, "{word:08x}");
        }
        out
    }

    fn extract_json_str<'a>(obj: &'a str, key: &str) -> Option<&'a str> {
        let needle = format!("\"{key}\"");
        let pos = obj.find(&needle)?;
        let rest = &obj[pos + needle.len()..];
        let colon = rest.find(':')?;
        let after = rest[colon + 1..].trim_start();
        let after = after.strip_prefix('"')?;
        let end = after.find('"')?;
        Some(&after[..end])
    }

    fn extract_json_u64(obj: &str, key: &str) -> Option<u64> {
        let needle = format!("\"{key}\"");
        let pos = obj.find(&needle)?;
        let rest = &obj[pos + needle.len()..];
        let colon = rest.find(':')?;
        let after = rest[colon + 1..].trim_start();
        let end = after
            .find(|c: char| !c.is_ascii_digit())
            .unwrap_or(after.len());
        after[..end].parse().ok()
    }

    fn map_wire_engine(name: &str, k: u32, r: u32) -> (Engine, &'static str) {
        match name {
            "DIRECT" => (Engine::Direct, "DIRECT"),
            "GF256_LCH" => (Engine::Gf256Lch, "GF256_LCH"),
            "PHILCH16" => (Engine::PhiLch16, "PHILCH16"),
            "PHILCH32" => (Engine::PhiLch32, "PHILCH32"),
            "TOWER_LCH" | "TOWER_LCH_GF65536" => {
                if (k as u64) + (r as u64) > 65_536 {
                    (Engine::PhiLch32, "PHILCH32")
                } else {
                    (Engine::PhiLch16, "PHILCH16")
                }
            }
            _ => (Engine::Auto, "AUTO"),
        }
    }

    #[test]
    fn frozen_wire_vectors_cross_isa_sha256() {
        let isas = available_isas();
        assert!(!isas.is_empty());

        let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let vec_path = manifest_dir.join("../../../tests/wire_vectors.json");
        if !vec_path.is_file() {
            return;
        }
        let raw = std::fs::read_to_string(&vec_path)
            .expect("failed to read ../../../tests/wire_vectors.json");

        let vec_start = raw.find("\"vectors\"").expect("missing vectors key");
        let arr_start = raw[vec_start..].find('[').unwrap() + vec_start + 1;
        let arr_end = raw.rfind(']').unwrap();
        let body = &raw[arr_start..arr_end];

        let mut count = 0usize;
        let mut cursor = 0usize;
        while let Some(rel_open) = body[cursor..].find('{') {
            let open = cursor + rel_open;
            let close = body[open..].find('}').expect("unclosed vector object") + open;
            let obj = &body[open..=close];
            cursor = close + 1;

            let name = extract_json_str(obj, "name").unwrap();
            let k = extract_json_u64(obj, "k").unwrap() as u32;
            let r = extract_json_u64(obj, "r").unwrap() as u32;
            let s = extract_json_u64(obj, "shard_bytes").unwrap() as usize;
            let seed = extract_json_u64(obj, "seed").unwrap() as usize;
            let (engine, _) = map_wire_engine(extract_json_str(obj, "engine").unwrap(), k, r);
            let (_, expected_resolved) =
                map_wire_engine(extract_json_str(obj, "resolved_engine").unwrap(), k, r);
            let expected_sha256 = extract_json_str(obj, "parity_sha256").unwrap();

            let mut orig_flat = vec![0u8; (k as usize) * s];
            for i in 0..(k as usize) {
                let row = &mut orig_flat[i * s..(i + 1) * s];
                for (j, byte) in row.iter_mut().enumerate() {
                    *byte = ((i * 37 + j * 13 + seed) & 0xFF) as u8;
                }
            }
            let orig_slices: Vec<&[u8]> = orig_flat.chunks_exact(s).collect();

            for &isa in &isas {
                let plan = Plan::with_options(
                    k,
                    r,
                    &Options::new().with_engine(engine).with_cpu_isa(isa),
                )
                .unwrap();
                assert_eq!(
                    plan.isa(),
                    isa,
                    "vector {name} requested isa {isa}, got {}",
                    plan.isa()
                );
                assert_eq!(
                    plan.engine().name(),
                    expected_resolved,
                    "vector {name} isa {isa}"
                );

                let mut scratch = Scratch::for_plan(&plan, s).unwrap();
                let mut par_flat = vec![0u8; (r as usize) * s];
                {
                    let mut par_slices: Vec<&mut [u8]> = par_flat.chunks_exact_mut(s).collect();
                    plan.encode(&orig_slices, &mut par_slices, &mut scratch)
                        .unwrap();
                }
                {
                    let par_ro: Vec<&[u8]> = par_flat.chunks_exact(s).collect();
                    assert!(plan.verify(&orig_slices, &par_ro, &mut scratch).unwrap());
                }
                assert_eq!(
                    sha256_hex(&par_flat),
                    expected_sha256,
                    "golden SHA-256 mismatch for {name} on {isa}"
                );
            }
            count += 1;
        }
        assert_eq!(count, 11, "expected all 11 golden wire vectors");
    }

    #[test]
    fn test_isa_and_status_enum_parity() {
        let all_isas = [
            (CpuIsa::Auto, 0u32, "AUTO"),
            (CpuIsa::Scalar, 1u32, "SCALAR"),
            (CpuIsa::Ssse3, 2u32, "SSSE3"),
            (CpuIsa::Avx2, 3u32, "AVX2"),
            (CpuIsa::Avx2Gfni, 4u32, "AVX2_GFNI"),
            (CpuIsa::Neon, 5u32, "NEON"),
            (CpuIsa::Avx512Gfni, 6u32, "AVX512_GFNI"),
            (CpuIsa::Avx512, 7u32, "AVX512"),
            (CpuIsa::NeonSha3, 8u32, "NEON_SHA3"),
            (CpuIsa::Sve2, 9u32, "SVE2"),
            (CpuIsa::WasmSimd128, 10u32, "WASM_SIMD128"),
        ];
        assert_eq!(CpuIsa::ALL_CONCRETE.len(), 10);
        for (isa, raw, expected_name) in all_isas {
            assert_eq!(isa.to_raw(), raw);
            assert_eq!(CpuIsa::from_raw(raw), isa);
            assert_eq!(isa.name(), expected_name);
        }
        // Requesting WASM_SIMD128 on non-WASM hosts must return PlatformUnsupported (never InvalidArgument).
        #[cfg(not(target_arch = "wasm32"))]
        {
            let err = Plan::with_options(4, 2, &Options::new().with_cpu_isa(CpuIsa::WasmSimd128))
                .expect_err("WasmSimd128 must reject on native non-WASM host");
            assert_eq!(err, Error::PlatformUnsupported);
        }
    }

    #[test]
    fn test_subblock_witness_and_scrub_extents() {
        let k = 6usize;
        let r = 3usize;
        let n = k + r;
        let s = 512usize;
        let blk = 128usize;
        let num_blocks = s / blk;
        let plan = Plan::new(k as u32, r as u32).unwrap();
        let mut scratch = Scratch::for_plan(&plan, s).unwrap();
        scratch.ensure_for_scrub(&plan, s, blk, 0).unwrap();

        let mut shards: Vec<Vec<u8>> = (0..n)
            .map(|i| (0..s).map(|b| ((i * 37 + b * 13 + 7) & 0xFF) as u8).collect())
            .collect();
        {
            let (data_part, par_part) = shards.split_at_mut(k);
            plan.encode_mut_inputs(data_part, par_part, &mut scratch).unwrap();
        }
        let orig = shards.clone();
        let mut tags = vec![Witness128::default(); n * num_blocks];
        plan.witness_generate(0xCAFE_BABE_1234_5678, blk, &shards, &mut tags, &mut scratch)
            .unwrap();
        let orig_tags = tags.clone();

        // Corrupt R = 3 shards on block 1 (2 data + 1 tag) -> Mode A heals beyond floor(R/2) = 1!
        shards[0][blk + 5] ^= 0xA5;
        shards[3][blk + 61] ^= 0x5A;
        tags[7 * num_blocks + 1].bytes[0] ^= 0x01;
        let rep = plan
            .scrub_extents(0xCAFE_BABE_1234_5678, blk, &mut shards, Some(&mut tags), 0, &mut scratch)
            .unwrap();
        assert_eq!(rep.blocks_total, num_blocks);
        assert_eq!(rep.blocks_healed, 1);
        assert_eq!(rep.uncorrectable_blocks, 0);
        assert_eq!(rep.tags_regenerated, 1);
        assert_eq!(rep.witness_mode, 1);
        assert_eq!(shards, orig);
        assert_eq!(tags, orig_tags);
    }

    #[test]
    fn test_scrub_tagless_auto_heal_and_prevalidated() {
        let k = 6usize;
        let r = 3usize;
        let n = k + r;
        let s = 512usize;
        let blk = 128usize;
        let num_blocks = s / blk;
        let plan = Plan::new(k as u32, r as u32).unwrap();
        let mut scratch = Scratch::for_plan(&plan, s).unwrap();
        scratch.ensure_for_scrub(&plan, s, blk, SCRUB_DEFAULT).unwrap();

        let mut orig: Vec<Vec<u8>> = (0..n)
            .map(|i| (0..s).map(|b| ((i * 53 + b * 23 + 13) & 0xFF) as u8).collect())
            .collect();
        {
            let (data_part, par_part) = orig.split_at_mut(k);
            plan.encode_mut_inputs(data_part, par_part, &mut scratch).unwrap();
        }

        // 1. Tagless Mode B (None tags): |S| = 2 <= R - 1 parity-verified suspect promotion
        let mut shards_b = orig.clone();
        shards_b[1][9] ^= 0x11;
        shards_b[4][blk + 21] ^= 0x22;
        shards_b[1][2 * blk + 33] ^= 0x44;
        shards_b[4][2 * blk + 65] ^= 0x88;

        let rep_verify = plan
            .scrub_extents(0x9999, blk, &mut shards_b, None, SCRUB_VERIFY_ONLY, &mut scratch)
            .unwrap();
        assert_eq!(rep_verify.witness_mode, 0);
        assert_eq!(rep_verify.blocks_healed, 3);
        assert_eq!(rep_verify.bytes_rewritten, 0);
        assert_ne!(shards_b[1][2 * blk + 33], orig[1][2 * blk + 33]);

        let rep_heal = plan
            .scrub_extents(0x9999, blk, &mut shards_b, None, SCRUB_DEFAULT, &mut scratch)
            .unwrap();
        assert_eq!(rep_heal.witness_mode, 0);
        assert_eq!(rep_heal.blocks_healed, 3);
        assert_eq!(rep_heal.uncorrectable_blocks, 0);
        assert!(rep_heal.bytes_rewritten > 0);
        assert_eq!(shards_b, orig);

        // 2. Tagless Mode B boundary |S| == R = 3 requires SCRUB_ALLOW_UNVERIFIED_R_PROMOTION
        let mut shards_b3 = orig.clone();
        shards_b3[0][5] ^= 0x10;
        shards_b3[2][blk + 5] ^= 0x20;
        shards_b3[5][2 * blk + 5] ^= 0x40;
        shards_b3[0][3 * blk + 5] ^= 0x81;
        shards_b3[2][3 * blk + 6] ^= 0x82;
        shards_b3[5][3 * blk + 7] ^= 0x83;

        let mut fail_rep = ScrubReport::default();
        let err = plan
            .scrub_extents_with_report(
                0xAAAA,
                blk,
                &mut shards_b3,
                None,
                SCRUB_DEFAULT,
                &mut fail_rep,
                &mut scratch,
            )
            .expect_err("Mode B |S| == R must fail closed without SCRUB_ALLOW_UNVERIFIED_R_PROMOTION");
        assert_eq!(err, Error::Uncorrectable);
        assert_eq!(fail_rep.blocks_healed, 3);
        assert_eq!(fail_rep.uncorrectable_blocks, 1);

        let mut shards_b3 = orig.clone();
        shards_b3[0][5] ^= 0x10;
        shards_b3[2][blk + 5] ^= 0x20;
        shards_b3[5][2 * blk + 5] ^= 0x40;
        shards_b3[0][3 * blk + 5] ^= 0x81;
        shards_b3[2][3 * blk + 6] ^= 0x82;
        shards_b3[5][3 * blk + 7] ^= 0x83;
        let rep_promo = plan
            .scrub_extents(
                0xAAAA,
                blk,
                &mut shards_b3,
                None,
                SCRUB_ALLOW_UNVERIFIED_R_PROMOTION,
                &mut scratch,
            )
            .unwrap();
        assert_eq!(rep_promo.uncorrectable_blocks, 0);
        assert_eq!(shards_b3, orig);

        // 3. Mode A SCRUB_AUTO_HEAL + SCRUB_DATA_ONLY + SCRUB_VERIFY_ONLY
        let mut tags = vec![Witness128::default(); n * num_blocks];
        plan.witness_generate(0xBBBB, blk, &orig, &mut tags, &mut scratch).unwrap();
        let orig_tags = tags.clone();
        let mut shards_a = orig.clone();
        shards_a[0][blk + 3] ^= 0x3C;
        shards_a[3][blk + 7] ^= 0xC3;
        shards_a[8][blk + 11] ^= 0xFF;

        let rep_data = plan
            .scrub_extents(0xBBBB, blk, &mut shards_a, Some(&mut tags), SCRUB_DATA_ONLY, &mut scratch)
            .unwrap();
        assert_eq!(rep_data.blocks_healed, 1);
        assert_eq!(shards_a[0], orig[0]);
        assert_eq!(shards_a[3], orig[3]);
        assert_ne!(shards_a[8], orig[8]);

        let rep_full_a = plan
            .scrub_extents(0xBBBB, blk, &mut shards_a, Some(&mut tags), SCRUB_DEFAULT, &mut scratch)
            .unwrap();
        assert_eq!(rep_full_a.uncorrectable_blocks, 0);
        assert_eq!(shards_a, orig);
        assert_eq!(tags, orig_tags);

        // 4. FLAG_PREVALIDATED on recover_with_flags and correct
        let mut shards_rec = orig.clone();
        let mut erased = vec![false; n];
        for &idx in &[1usize, 4, 6] {
            erased[idx] = true;
            shards_rec[idx].fill(0);
        }
        plan.recover_with_flags(&mut shards_rec, &erased, RECOVER_ALL | FLAG_PREVALIDATED, &mut scratch)
            .unwrap();
        assert_eq!(shards_rec, orig);

        let mut shards_cor = orig.clone();
        let mut erased_cor = vec![false; n];
        erased_cor[7] = true;
        shards_cor[7].fill(0);
        shards_cor[2][123] ^= 0x7E;
        let loc_rep = plan
            .correct(&mut shards_cor, &erased_cor, CORRECT_ALL | FLAG_PREVALIDATED, &mut scratch)
            .unwrap();
        assert_eq!(loc_rep.num_errors, 1);
        assert_eq!(loc_rep.num_erasures, 1);
        assert_eq!(loc_rep.error_indices, &[2]);
        assert_eq!(shards_cor, orig);

        // 5. R6 regressions: non-power-of-two block_bytes = 192 & R == 0 / invalid scrub flags precedence!
        let mut s384 = vec![vec![0u8; 384]; n];
        let mut t18 = vec![Witness128::default(); n * 2];
        assert_eq!(
            plan.witness_generate(1, 192, &s384, &mut t18, &mut scratch),
            Err(Error::InvalidSize)
        );
        assert_eq!(
            plan.scrub_extents(1, 192, &mut s384, None, 0x80, &mut scratch),
            Err(Error::InvalidArgument)
        );
        let plan_r0 = Plan::new(4, 0).unwrap();
        let mut s_r0 = vec![vec![0u8; 384]; 4];
        assert_eq!(
            plan_r0.witness_generate(1, 192, &s_r0, &mut [], &mut scratch),
            Err(Error::Unsupported)
        );
        assert_eq!(
            plan_r0.scrub_extents(1, 192, &mut s_r0, None, SCRUB_DEFAULT, &mut scratch),
            Err(Error::Unsupported)
        );
        assert_eq!(
            plan_r0.scrub_extents(1, 192, &mut s_r0, None, 0x80, &mut scratch),
            Err(Error::InvalidArgument)
        );
    }
}
