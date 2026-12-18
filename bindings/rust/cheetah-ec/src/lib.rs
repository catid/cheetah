//! Safe, zero-copy Rust bindings for Cheetah-RS MDS Reed-Solomon erasure coding,
//! shard-level error correction (`Shard-EC`), and incremental `O(R * S)` parity updates.
//!
//! - Zero third-party dependencies (wraps [`cheetah_sys`] directly).
//! - Arbitrary 1-byte aligned caller slices (`&[u8]`, `&mut [u8]`, `Vec<u8>`, [`AlignedBuf`])
//!   and arbitrary shard sizes `S > 0` divisible by [`Plan::granularity`] (`1` for `GF(2^8)`,
//!   `2` for `GF(2^16)`, `4` for `GF(2^32)`).
//! - Zero hot-path heap allocations when reusing a caller-owned [`Scratch`].
//! - Drop-in Solana Agave / `reed-solomon-erasure` adapter in [`compat::ShredCoder`].

pub use cheetah_sys as sys;

pub mod compat;

use std::ffi::{c_void, CStr};
use std::fmt;
use std::marker::PhantomData;
use std::mem::size_of;
use std::ops::{Deref, DerefMut};
use std::ptr::{self, NonNull};
use std::slice;
use std::sync::OnceLock;

/// Minimum required alignment in bytes for C workspaces (`64`).
pub const ALIGNMENT: usize = sys::CHEETAH_ALIGNMENT;

/// Universal all-field SIMD packet granularity in bytes (`64`).
/// Use [`Plan::granularity`] for a specific plan's field symbol byte quantum (`1`, `2`, or `4`).
pub const GRANULARITY: usize = sys::CHEETAH_GRANULARITY;

/// Maximum supported total shards `K + R` (`16,777,216`).
pub const MAX_SHARDS: u32 = sys::CHEETAH_MAX_SHARDS;

/// Error codes mapped 1-to-1 from `CheetahResult`.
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
    NotInitialized,
    OutOfMemory,
    InternalError,
    DataCorrupted,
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
            sys::CHEETAH_NOT_INITIALIZED => Err(Self::NotInitialized),
            sys::CHEETAH_OUT_OF_MEMORY => Err(Self::OutOfMemory),
            sys::CHEETAH_INTERNAL_ERROR => Err(Self::InternalError),
            sys::CHEETAH_DATA_CORRUPTED => Err(Self::DataCorrupted),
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
            Self::NotInitialized => sys::CHEETAH_NOT_INITIALIZED,
            Self::OutOfMemory => sys::CHEETAH_OUT_OF_MEMORY,
            Self::InternalError => sys::CHEETAH_INTERNAL_ERROR,
            Self::DataCorrupted => sys::CHEETAH_DATA_CORRUPTED,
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

/// Engine selection policy.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Default)]
pub enum Engine {
    #[default]
    Auto,
    Direct,
    Gf256Lch,
    TowerLch,
}

impl Engine {
    pub fn to_raw(self) -> sys::CheetahEngine {
        match self {
            Self::Auto => sys::CHEETAH_ENGINE_AUTO,
            Self::Direct => sys::CHEETAH_ENGINE_DIRECT,
            Self::Gf256Lch => sys::CHEETAH_ENGINE_GF256_LCH,
            Self::TowerLch => sys::CHEETAH_ENGINE_TOWER_LCH,
        }
    }

    pub fn from_raw(raw: sys::CheetahEngine) -> Self {
        match raw {
            sys::CHEETAH_ENGINE_DIRECT => Self::Direct,
            sys::CHEETAH_ENGINE_GF256_LCH => Self::Gf256Lch,
            sys::CHEETAH_ENGINE_TOWER_LCH => Self::TowerLch,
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

/// CPU SIMD/scalar execution backend.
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
}

impl CpuIsa {
    pub const ALL_CONCRETE: [CpuIsa; 7] = [
        CpuIsa::Scalar,
        CpuIsa::Ssse3,
        CpuIsa::Avx2,
        CpuIsa::Avx2Gfni,
        CpuIsa::Neon,
        CpuIsa::Avx512Gfni,
        CpuIsa::Avx512,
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

/// Configuration options for [`Plan`] creation.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct Options {
    pub engine: Engine,
    pub num_threads: u32,
    pub cpu_isa: CpuIsa,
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
            num_threads: 1,
            cpu_isa: CpuIsa::Auto,
        }
    }

    pub fn with_engine(mut self, engine: Engine) -> Self {
        self.engine = engine;
        self
    }

    pub fn with_num_threads(mut self, num_threads: u32) -> Self {
        self.num_threads = num_threads;
        self
    }

    pub fn with_cpu_isa(mut self, cpu_isa: CpuIsa) -> Self {
        self.cpu_isa = cpu_isa;
        self
    }

    fn to_raw(self) -> sys::CheetahOptions {
        sys::CheetahOptions {
            struct_size: size_of::<sys::CheetahOptions>() as u32,
            engine: self.engine.to_raw(),
            num_threads: self.num_threads,
            flags: 0,
            cpu_isa: self.cpu_isa.to_raw(),
        }
    }
}

/// Report returned by [`Plan::locate_errors`], [`Plan::correct`], and [`Plan::correct_in_place`].
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct ErrorReport {
    pub error_indices: Vec<u32>,
    pub num_errors: u32,
    pub num_erasures: u32,
    pub truncated: bool,
}

/// Single descriptor for [`Plan::update_parity_batch`].
///
/// Batch slices MUST be sorted in strictly ascending `original_index` order.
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
    pub fn replace(original_index: u32, old_data: &'a [u8], new_data: &'a [u8]) -> Self {
        Self::Replace {
            original_index,
            old_data,
            new_data,
        }
    }

    pub fn delta(original_index: u32, delta: &'a [u8]) -> Self {
        Self::Delta {
            original_index,
            delta,
        }
    }

    pub fn original_index(&self) -> u32 {
        match *self {
            Self::Replace { original_index, .. } | Self::Delta { original_index, .. } => {
                original_index
            }
        }
    }
}

static INIT_ONCE: OnceLock<Result<(), Error>> = OnceLock::new();

/// Initialize Cheetah-RS (thread-safe and idempotent). Called automatically by [`Plan::new`].
pub fn init() -> Result<(), Error> {
    *INIT_ONCE.get_or_init(|| Error::from_raw(unsafe { sys::cheetah_init() }))
}

/// Returns `true` if Cheetah can execute on this host CPU (always `true`).
pub fn is_supported() -> bool {
    unsafe { sys::cheetah_is_supported() != 0 }
}

/// Returns the fastest SIMD/scalar backend supported by both this binary and host CPU.
pub fn detected_isa() -> CpuIsa {
    CpuIsa::from_raw(unsafe { sys::cheetah_detected_isa() })
}

/// Runtime workspace alignment requirement (`64` bytes).
pub fn alignment() -> usize {
    unsafe { sys::cheetah_alignment() }
}

/// Universal all-field SIMD packet granularity (`64` bytes).
pub fn granularity() -> usize {
    unsafe { sys::cheetah_granularity() }
}

/// Enumerate all concrete CPU ISAs executable on the current host and binary.
pub fn supported_isas() -> Result<Vec<CpuIsa>, Error> {
    init()?;
    let mut out = Vec::new();
    for &isa in &CpuIsa::ALL_CONCRETE {
        let opts = Options::new().with_cpu_isa(isa).to_raw();
        let mut raw_plan: *mut sys::CheetahPlan = ptr::null_mut();
        let rc = unsafe { sys::cheetah_plan_create(2, 1, 64, &opts, &mut raw_plan) };
        if rc == sys::CHEETAH_SUCCESS {
            unsafe { sys::cheetah_plan_destroy(raw_plan) };
            out.push(isa);
        }
    }
    Ok(out)
}

/// 64-byte aligned heap buffer backed by `cheetah_alloc_aligned` / `cheetah_free_aligned`.
///
/// Recommended for large-buffer non-temporal streaming and mandatory for C workspaces.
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

    /// Ensure `self.len() >= min_len`, reallocating (64-byte aligned) and preserving existing
    /// `0..self.len` prefix bytes when growing.
    pub fn ensure_len(&mut self, min_len: usize) -> Result<(), Error> {
        if min_len <= self.capacity {
            self.len = self.len.max(min_len);
            return Ok(());
        }
        let grown = Self::new(min_len)?;
        if self.len > 0 {
            // SAFETY: `self.ptr` is valid for `self.len` bytes, `grown.ptr` is freshly allocated
            // for `min_len >= self.len` bytes, and the allocations do not overlap.
            unsafe {
                ptr::copy_nonoverlapping(self.ptr.as_ptr(), grown.ptr.as_ptr(), self.len);
            }
        }
        *self = grown;
        Ok(())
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
/// heap allocations across [`Plan`] calls.
///
/// Owns one 64-byte aligned C workspace (`AlignedBuf`) plus reusable Rust pointer/descriptor
/// vectors stored strictly **outside** the C workspace.
pub struct Scratch {
    workspace: AlignedBuf,
    const_ptrs_a: Vec<*const c_void>,
    const_ptrs_b: Vec<*const c_void>,
    mut_ptrs_a: Vec<*mut c_void>,
    mut_ptrs_b: Vec<*mut c_void>,
    updates: Vec<sys::CheetahParityUpdate>,
    error_indices: Vec<u32>,
    _not_sync: PhantomData<*mut ()>,
}

// SAFETY: Scratch exclusively owns its heap buffers and only populates raw pointer vectors
// transiently inside a single `&mut Scratch` FFI call (cleared before returning).
// PhantomData<*mut ()> keeps Scratch strictly `!Sync`.
unsafe impl Send for Scratch {}

impl Default for Scratch {
    fn default() -> Self {
        Self::new()
    }
}

impl Scratch {
    /// Create an empty `Scratch` (grows lazily on first use, then reuses allocations).
    pub fn new() -> Self {
        Self {
            workspace: AlignedBuf::new(0).expect("zero-length AlignedBuf cannot fail"),
            const_ptrs_a: Vec::new(),
            const_ptrs_b: Vec::new(),
            mut_ptrs_a: Vec::new(),
            mut_ptrs_b: Vec::new(),
            updates: Vec::new(),
            error_indices: Vec::new(),
            _not_sync: PhantomData,
        }
    }

    /// Pre-allocate workspace and pointer tables for `(plan, shard_bytes)` so subsequent hot-loop
    /// calls perform zero heap allocations.
    pub fn for_plan(plan: &Plan, shard_bytes: usize) -> Result<Self, Error> {
        let mut s = Self::new();
        let k = plan.original_count() as usize;
        let r = plan.recovery_count() as usize;
        let ws_need = plan
            .encode_workspace_bytes(shard_bytes)
            .max(plan.verify_workspace_bytes(shard_bytes))
            .max(plan.correct_workspace_bytes(shard_bytes))
            .max(plan.update_workspace_bytes(shard_bytes, 4.min(k as u32)));
        s.workspace.ensure_len(ws_need)?;
        s.const_ptrs_a.reserve(k);
        s.const_ptrs_b.reserve(r);
        s.mut_ptrs_a.reserve(k.max(r));
        s.mut_ptrs_b.reserve(r);
        s.updates.reserve(4.min(k));
        s.error_indices.reserve(r / 2);
        Ok(s)
    }

    /// Ensure the 64-byte aligned C workspace has at least `min_bytes` capacity.
    pub fn ensure_workspace(&mut self, min_bytes: usize) -> Result<(), Error> {
        self.workspace.ensure_len(min_bytes)
    }

    /// Return the current allocated C workspace length in bytes.
    pub fn workspace_len(&self) -> usize {
        self.workspace.len()
    }

    fn clear_transient_ptrs(&mut self) {
        self.const_ptrs_a.clear();
        self.const_ptrs_b.clear();
        self.mut_ptrs_a.clear();
        self.mut_ptrs_b.clear();
        self.updates.clear();
    }

    fn workspace_args(&mut self, required: usize) -> Result<(*mut c_void, usize), Error> {
        if required == 0 {
            return Ok((ptr::null_mut(), 0));
        }
        self.workspace.ensure_len(required)?;
        Ok((self.workspace.as_mut_ptr().cast(), self.workspace.len()))
    }
}

impl fmt::Debug for Scratch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Scratch")
            .field("workspace_len", &self.workspace.len())
            .finish()
    }
}

/// RAII guard ensuring transient raw pointers in [`Scratch`] are cleared on every exit path
/// (including early `?` error returns and unwinds).
struct ScratchGuard<'a>(&'a mut Scratch);

impl<'a> ScratchGuard<'a> {
    #[inline]
    fn new(scratch: &'a mut Scratch) -> Self {
        scratch.clear_transient_ptrs();
        Self(scratch)
    }
}

impl Deref for ScratchGuard<'_> {
    type Target = Scratch;

    #[inline]
    fn deref(&self) -> &Scratch {
        self.0
    }
}

impl DerefMut for ScratchGuard<'_> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Scratch {
        self.0
    }
}

impl Drop for ScratchGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.0.clear_transient_ptrs();
    }
}

/// Reusable, thread-safe (`Send + Sync`) Cheetah-RS codec plan.
pub struct Plan {
    raw: NonNull<sys::CheetahPlan>,
    k: u32,
    r: u32,
    granularity: usize,
}

// SAFETY: Per include/cheetah.h, a const CheetahPlan* is safe to share concurrently across threads
// as long as each concurrent call uses disjoint Scratch/workspace and writable output buffers.
unsafe impl Send for Plan {}
unsafe impl Sync for Plan {}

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
            .field("granularity", &self.granularity)
            .field("engine", &self.engine())
            .field("isa", &self.isa())
            .field("detail", &self.engine_detail())
            .finish()
    }
}

impl Plan {
    /// Create a plan with default options (`Engine::Auto`, `1` thread, `CpuIsa::Auto`).
    pub fn new(original_count: u32, recovery_count: u32) -> Result<Self, Error> {
        Self::with_options(original_count, recovery_count, &Options::default())
    }

    /// Create a plan with explicit [`Options`].
    pub fn with_options(
        original_count: u32,
        recovery_count: u32,
        opts: &Options,
    ) -> Result<Self, Error> {
        Self::create(original_count, recovery_count, GRANULARITY, *opts)
    }

    /// Create a plan tuned for `shard_bytes` and explicit [`Options`].
    pub fn create(
        original_count: u32,
        recovery_count: u32,
        shard_bytes: usize,
        opts: Options,
    ) -> Result<Self, Error> {
        init()?;
        let raw_opts = opts.to_raw();
        let mut out: *mut sys::CheetahPlan = ptr::null_mut();
        let rc = unsafe {
            sys::cheetah_plan_create(
                original_count,
                recovery_count,
                shard_bytes,
                &raw_opts,
                &mut out,
            )
        };
        Error::from_raw(rc)?;
        let raw = NonNull::new(out).ok_or(Error::InternalError)?;
        let gran = unsafe { sys::cheetah_plan_granularity(raw.as_ptr()) };
        Ok(Self {
            raw,
            k: original_count,
            r: recovery_count,
            granularity: gran.max(1),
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
        self.k as usize + self.r as usize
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

    /// Minimum shard byte-size quantum (`1` for `R==0`/`GF(2^8)`, `2` for `GF(2^16)`, `4` for `GF(2^32)`).
    #[inline]
    pub fn granularity(&self) -> usize {
        self.granularity
    }

    pub fn encode_workspace_bytes(&self, shard_bytes: usize) -> usize {
        unsafe { sys::cheetah_plan_workspace_bytes(self.raw.as_ptr(), shard_bytes) }
    }

    pub fn decode_workspace_bytes(&self, shard_bytes: usize) -> usize {
        unsafe { sys::cheetah_plan_workspace_bytes(self.raw.as_ptr(), shard_bytes) }
    }

    pub fn verify_workspace_bytes(&self, shard_bytes: usize) -> usize {
        unsafe { sys::cheetah_plan_verify_workspace_bytes(self.raw.as_ptr(), shard_bytes) }
    }

    pub fn correct_workspace_bytes(&self, shard_bytes: usize) -> usize {
        unsafe { sys::cheetah_plan_correct_workspace_bytes(self.raw.as_ptr(), shard_bytes) }
    }

    /// Required 64-byte aligned workspace bytes for `update_parity*` (`0` whenever `R <= 64 && num_updates <= 4`).
    pub fn update_workspace_bytes(&self, shard_bytes: usize, num_updates: u32) -> usize {
        unsafe {
            sys::cheetah_plan_update_workspace_bytes(self.raw.as_ptr(), shard_bytes, num_updates)
        }
    }

    #[allow(clippy::manual_is_multiple_of)]
    pub(crate) fn validate_shard_len(&self, shard_bytes: usize) -> Result<(), Error> {
        if shard_bytes == 0 || shard_bytes % self.granularity != 0 {
            return Err(Error::InvalidSize);
        }
        Ok(())
    }

    /// Systematic encode from `K` read-only data slices into `R` writable parity slices.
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

        let mut scratch = ScratchGuard::new(scratch);
        for d in data {
            let sl = d.as_ref();
            if sl.len() != s {
                scratch.clear_transient_ptrs();
                return Err(Error::InvalidSize);
            }
            scratch.const_ptrs_a.push(sl.as_ptr().cast());
        }
        for p in parity.iter_mut() {
            let sl = p.as_mut();
            if sl.len() != s {
                scratch.clear_transient_ptrs();
                return Err(Error::InvalidSize);
            }
            scratch.mut_ptrs_a.push(sl.as_mut_ptr().cast());
        }

        let req_ws = self.encode_workspace_bytes(s);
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
        scratch.clear_transient_ptrs();
        Error::from_raw(rc)
    }

    /// Systematic encode when inputs are held as `&mut [D]` (e.g. `split_at_mut` on `&mut [&mut [u8]]`),
    /// avoiding any temporary pointer `Vec` allocation.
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

        let mut scratch = ScratchGuard::new(scratch);
        for d in data.iter_mut() {
            let sl = d.as_mut();
            if sl.len() != s {
                scratch.clear_transient_ptrs();
                return Err(Error::InvalidSize);
            }
            scratch.const_ptrs_a.push(sl.as_ptr().cast());
        }
        for p in parity.iter_mut() {
            let sl = p.as_mut();
            if sl.len() != s {
                scratch.clear_transient_ptrs();
                return Err(Error::InvalidSize);
            }
            scratch.mut_ptrs_a.push(sl.as_mut_ptr().cast());
        }

        let req_ws = self.encode_workspace_bytes(s);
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
        scratch.clear_transient_ptrs();
        Error::from_raw(rc)
    }

    /// Erasure decode recovering lost original (data) shards into `out_data[i]` where `data[i]` is `None`.
    pub fn decode<D: AsRef<[u8]>, P: AsRef<[u8]>, OD: AsMut<[u8]>>(
        &self,
        data: &[Option<D>],
        parity: &[Option<P>],
        out_data: &mut [Option<OD>],
        scratch: &mut Scratch,
    ) -> Result<(), Error> {
        self.decode_inner::<D, P, OD, &mut [u8]>(data, parity, out_data, None, scratch)
    }

    /// Erasure decode recovering both lost original shards and lost parity shards (`CHEETAH_DECODE_ALL`).
    pub fn decode_all<D: AsRef<[u8]>, P: AsRef<[u8]>, OD: AsMut<[u8]>, OP: AsMut<[u8]>>(
        &self,
        data: &[Option<D>],
        parity: &[Option<P>],
        out_data: &mut [Option<OD>],
        out_parity: &mut [Option<OP>],
        scratch: &mut Scratch,
    ) -> Result<(), Error> {
        self.decode_inner(data, parity, out_data, Some(out_parity), scratch)
    }

    fn decode_inner<D: AsRef<[u8]>, P: AsRef<[u8]>, OD: AsMut<[u8]>, OP: AsMut<[u8]>>(
        &self,
        data: &[Option<D>],
        parity: &[Option<P>],
        out_data: &mut [Option<OD>],
        mut out_parity: Option<&mut [Option<OP>]>,
        scratch: &mut Scratch,
    ) -> Result<(), Error> {
        let decode_all = out_parity.is_some();
        let k = self.k as usize;
        let r = self.r as usize;
        if data.len() != k
            || parity.len() != r
            || out_data.len() != k
            || out_parity.as_ref().is_some_and(|op| op.len() != r)
        {
            return Err(Error::InvalidCounts);
        }

        // Determine uniform shard length across all present inputs and required outputs.
        let mut shard_len: Option<usize> = None;
        let mut check_len = |n: usize| -> Result<(), Error> {
            match shard_len {
                None => {
                    shard_len = Some(n);
                    Ok(())
                }
                Some(prev) if prev == n => Ok(()),
                Some(_) => Err(Error::InvalidSize),
            }
        };

        let mut scratch = ScratchGuard::new(scratch);
        let mut missing_d = 0usize;
        let mut missing_p = 0usize;

        for (i, slot) in data.iter().enumerate() {
            match slot {
                Some(buf) => {
                    let sl = buf.as_ref();
                    check_len(sl.len())?;
                    scratch.const_ptrs_a.push(sl.as_ptr().cast());
                    scratch.mut_ptrs_a.push(ptr::null_mut());
                }
                None => {
                    missing_d += 1;
                    scratch.const_ptrs_a.push(ptr::null());
                    match out_data[i].as_mut() {
                        Some(out) => {
                            let sl = out.as_mut();
                            check_len(sl.len())?;
                            scratch.mut_ptrs_a.push(sl.as_mut_ptr().cast());
                        }
                        None => {
                            scratch.clear_transient_ptrs();
                            return Err(Error::InvalidArgument);
                        }
                    }
                }
            }
        }

        for (j, slot) in parity.iter().enumerate() {
            match slot {
                Some(buf) => {
                    let sl = buf.as_ref();
                    check_len(sl.len())?;
                    scratch.const_ptrs_b.push(sl.as_ptr().cast());
                    scratch.mut_ptrs_b.push(ptr::null_mut());
                }
                None => {
                    missing_p += 1;
                    scratch.const_ptrs_b.push(ptr::null());
                    if let Some(op) = out_parity.as_deref_mut() {
                        match op[j].as_mut() {
                            Some(out) => {
                                let sl = out.as_mut();
                                check_len(sl.len())?;
                                scratch.mut_ptrs_b.push(sl.as_mut_ptr().cast());
                            }
                            None => {
                                scratch.clear_transient_ptrs();
                                return Err(Error::InvalidArgument);
                            }
                        }
                    } else {
                        scratch.mut_ptrs_b.push(ptr::null_mut());
                    }
                }
            }
        }

        let s = match shard_len {
            Some(n) => n,
            None => {
                scratch.clear_transient_ptrs();
                return Err(Error::InvalidSize);
            }
        };
        if let Err(e) = self.validate_shard_len(s) {
            scratch.clear_transient_ptrs();
            return Err(e);
        }
        if missing_d + missing_p > r {
            scratch.clear_transient_ptrs();
            return Err(Error::NeedMoreData);
        }

        let req_ws = self.decode_workspace_bytes(s);
        let (ws_ptr, ws_len) = scratch.workspace_args(req_ws)?;
        let par_in_ptr = if r == 0 {
            ptr::null()
        } else {
            scratch.const_ptrs_b.as_ptr()
        };
        let par_out_ptr = if !decode_all || r == 0 {
            ptr::null()
        } else {
            scratch.mut_ptrs_b.as_ptr()
        };
        let flags = if decode_all {
            sys::CHEETAH_DECODE_ALL
        } else {
            sys::CHEETAH_DECODE_DATA_ONLY
        };
        let rc = unsafe {
            sys::cheetah_plan_decode_ex(
                self.raw.as_ptr(),
                s,
                scratch.const_ptrs_a.as_ptr(),
                par_in_ptr,
                scratch.mut_ptrs_a.as_ptr(),
                par_out_ptr,
                flags,
                ws_ptr,
                ws_len,
            )
        };
        scratch.clear_transient_ptrs();
        Error::from_raw(rc)
    }

    /// Zero-allocation in-place erasure reconstruction directly into `shards[0..K+R]` buffers.
    ///
    /// Slots where `present[i] == true` are read-only surviving shards; slots where
    /// `present[i] == false` are overwritten with the reconstructed shards.
    pub fn reconstruct_in_place<T: AsMut<[u8]>>(
        &self,
        shards: &mut [T],
        present: &[bool],
        recover_parity: bool,
        scratch: &mut Scratch,
    ) -> Result<(), Error> {
        let k = self.k as usize;
        let r = self.r as usize;
        if shards.len() != k + r || present.len() != k + r {
            return Err(Error::InvalidCounts);
        }
        let s = shards[0].as_mut().len();
        self.validate_shard_len(s)?;

        let mut scratch = ScratchGuard::new(scratch);
        let mut missing_total = 0usize;
        for (idx, shard) in shards.iter_mut().enumerate() {
            let sl = shard.as_mut();
            if sl.len() != s {
                scratch.clear_transient_ptrs();
                return Err(Error::InvalidSize);
            }
            if idx < k {
                if present[idx] {
                    scratch.const_ptrs_a.push(sl.as_ptr().cast());
                    scratch.mut_ptrs_a.push(ptr::null_mut());
                } else {
                    missing_total += 1;
                    scratch.const_ptrs_a.push(ptr::null());
                    scratch.mut_ptrs_a.push(sl.as_mut_ptr().cast());
                }
            } else if present[idx] {
                scratch.const_ptrs_b.push(sl.as_ptr().cast());
                scratch.mut_ptrs_b.push(ptr::null_mut());
            } else {
                missing_total += 1;
                scratch.const_ptrs_b.push(ptr::null());
                if recover_parity {
                    scratch.mut_ptrs_b.push(sl.as_mut_ptr().cast());
                } else {
                    scratch.mut_ptrs_b.push(ptr::null_mut());
                }
            }
        }
        if missing_total > r {
            scratch.clear_transient_ptrs();
            return Err(Error::NeedMoreData);
        }

        let req_ws = self.decode_workspace_bytes(s);
        let (ws_ptr, ws_len) = scratch.workspace_args(req_ws)?;
        let par_in_ptr = if r == 0 {
            ptr::null()
        } else {
            scratch.const_ptrs_b.as_ptr()
        };
        let par_out_ptr = if !recover_parity || r == 0 {
            ptr::null()
        } else {
            scratch.mut_ptrs_b.as_ptr()
        };
        let flags = if recover_parity {
            sys::CHEETAH_DECODE_ALL
        } else {
            sys::CHEETAH_DECODE_DATA_ONLY
        };
        let rc = unsafe {
            sys::cheetah_plan_decode_ex(
                self.raw.as_ptr(),
                s,
                scratch.const_ptrs_a.as_ptr(),
                par_in_ptr,
                scratch.mut_ptrs_a.as_ptr(),
                par_out_ptr,
                flags,
                ws_ptr,
                ws_len,
            )
        };
        scratch.clear_transient_ptrs();
        Error::from_raw(rc)
    }

    /// Fast intact-stripe parity verification.
    ///
    /// Returns `Ok(true)` if parity matches, `Ok(false)` if corruption is detected
    /// (`CHEETAH_DATA_CORRUPTED`), or `Err(...)` for invalid arguments/unsupported configurations.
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
        if r == 0 {
            return Err(Error::Unsupported);
        }
        let s = data[0].as_ref().len();
        self.validate_shard_len(s)?;

        let mut scratch = ScratchGuard::new(scratch);
        for d in data {
            let sl = d.as_ref();
            if sl.len() != s {
                scratch.clear_transient_ptrs();
                return Err(Error::InvalidSize);
            }
            scratch.const_ptrs_a.push(sl.as_ptr().cast());
        }
        for p in parity {
            let sl = p.as_ref();
            if sl.len() != s {
                scratch.clear_transient_ptrs();
                return Err(Error::InvalidSize);
            }
            scratch.const_ptrs_b.push(sl.as_ptr().cast());
        }

        let req_ws = self.verify_workspace_bytes(s);
        let (ws_ptr, ws_len) = scratch.workspace_args(req_ws)?;
        let rc = unsafe {
            sys::cheetah_plan_verify(
                self.raw.as_ptr(),
                s,
                scratch.const_ptrs_a.as_ptr(),
                scratch.const_ptrs_b.as_ptr(),
                ws_ptr,
                ws_len,
            )
        };
        scratch.clear_transient_ptrs();
        match rc {
            sys::CHEETAH_SUCCESS => Ok(true),
            sys::CHEETAH_DATA_CORRUPTED => Ok(false),
            other => {
                Error::from_raw(other)?;
                Ok(true)
            }
        }
    }

    /// Read-only shard-level error location (`Shard-EC`) across intact or partially erased stripes.
    pub fn locate_errors<D: AsRef<[u8]>, P: AsRef<[u8]>>(
        &self,
        data: &[Option<D>],
        parity: &[Option<P>],
        scratch: &mut Scratch,
    ) -> Result<ErrorReport, Error> {
        let k = self.k as usize;
        let r = self.r as usize;
        if data.len() != k || parity.len() != r {
            return Err(Error::InvalidCounts);
        }
        if r == 0 {
            return Err(Error::Unsupported);
        }

        let mut shard_len: Option<usize> = None;
        let mut scratch = ScratchGuard::new(scratch);
        for slot in data {
            match slot {
                Some(buf) => {
                    let sl = buf.as_ref();
                    match shard_len {
                        None => shard_len = Some(sl.len()),
                        Some(prev) if prev == sl.len() => {}
                        Some(_) => {
                            scratch.clear_transient_ptrs();
                            return Err(Error::InvalidSize);
                        }
                    }
                    scratch.const_ptrs_a.push(sl.as_ptr().cast());
                }
                None => scratch.const_ptrs_a.push(ptr::null()),
            }
        }
        for slot in parity {
            match slot {
                Some(buf) => {
                    let sl = buf.as_ref();
                    match shard_len {
                        None => shard_len = Some(sl.len()),
                        Some(prev) if prev == sl.len() => {}
                        Some(_) => {
                            scratch.clear_transient_ptrs();
                            return Err(Error::InvalidSize);
                        }
                    }
                    scratch.const_ptrs_b.push(sl.as_ptr().cast());
                }
                None => scratch.const_ptrs_b.push(ptr::null()),
            }
        }

        let s = match shard_len {
            Some(n) => n,
            None => {
                scratch.clear_transient_ptrs();
                return Err(Error::InvalidSize);
            }
        };
        if let Err(e) = self.validate_shard_len(s) {
            scratch.clear_transient_ptrs();
            return Err(e);
        }

        let max_loc = r / 2;
        scratch.error_indices.resize(max_loc, 0);
        let mut raw_report = sys::CheetahErrorReport {
            struct_size: size_of::<sys::CheetahErrorReport>() as u32,
            max_locations: max_loc as u32,
            error_indices: if max_loc == 0 {
                ptr::null_mut()
            } else {
                scratch.error_indices.as_mut_ptr()
            },
            num_errors: 0,
            num_erasures: 0,
            flags_out: 0,
        };

        let req_ws = self.correct_workspace_bytes(s);
        let (ws_ptr, ws_len) = scratch.workspace_args(req_ws)?;
        let rc = unsafe {
            sys::cheetah_plan_locate(
                self.raw.as_ptr(),
                s,
                scratch.const_ptrs_a.as_ptr(),
                scratch.const_ptrs_b.as_ptr(),
                &mut raw_report,
                ws_ptr,
                ws_len,
            )
        };
        scratch.clear_transient_ptrs();
        Error::from_raw(rc)?;

        let written = (raw_report.num_errors as usize).min(max_loc);
        Ok(ErrorReport {
            error_indices: scratch.error_indices[..written].to_vec(),
            num_errors: raw_report.num_errors,
            num_erasures: raw_report.num_erasures,
            truncated: (raw_report.flags_out & sys::CHEETAH_REPORT_TRUNCATED) != 0,
        })
    }

    /// Atomic shard-level errors-and-erasures self-healing directly in place across `shards[0..K+R]`.
    ///
    /// Slots where `present[i] == true` are surviving shards (repaired in place if silently
    /// corrupted); slots where `present[i] == false` are erasures reconstructed directly into
    /// `shards[i]`. On any error (including [`Error::Uncorrectable`]), zero shard bytes are modified.
    pub fn correct_in_place<T: AsMut<[u8]>>(
        &self,
        shards: &mut [T],
        present: &[bool],
        correct_parity: bool,
        scratch: &mut Scratch,
    ) -> Result<ErrorReport, Error> {
        let k = self.k as usize;
        let r = self.r as usize;
        if shards.len() != k + r || present.len() != k + r {
            return Err(Error::InvalidCounts);
        }
        if r == 0 {
            return Err(Error::Unsupported);
        }
        let s = shards[0].as_mut().len();
        self.validate_shard_len(s)?;

        // Reuse scratch's four pointer vectors:
        //   const_ptrs_a -> original_data (*mut c_void cast)
        //   const_ptrs_b -> recovery_data (*mut c_void cast)
        //   mut_ptrs_a   -> recovered_original
        //   mut_ptrs_b   -> recovered_recovery
        let mut scratch = ScratchGuard::new(scratch);
        for (idx, shard) in shards.iter_mut().enumerate() {
            let sl = shard.as_mut();
            if sl.len() != s {
                scratch.clear_transient_ptrs();
                return Err(Error::InvalidSize);
            }
            if idx < k {
                if present[idx] {
                    scratch.const_ptrs_a.push(sl.as_mut_ptr().cast());
                    scratch.mut_ptrs_a.push(ptr::null_mut());
                } else {
                    scratch.const_ptrs_a.push(ptr::null());
                    scratch.mut_ptrs_a.push(sl.as_mut_ptr().cast());
                }
            } else if present[idx] {
                scratch.const_ptrs_b.push(sl.as_mut_ptr().cast());
                scratch.mut_ptrs_b.push(ptr::null_mut());
            } else {
                scratch.const_ptrs_b.push(ptr::null());
                if correct_parity {
                    scratch.mut_ptrs_b.push(sl.as_mut_ptr().cast());
                } else {
                    scratch.mut_ptrs_b.push(ptr::null_mut());
                }
            }
        }

        let max_loc = r / 2;
        scratch.error_indices.resize(max_loc, 0);
        let mut raw_report = sys::CheetahErrorReport {
            struct_size: size_of::<sys::CheetahErrorReport>() as u32,
            max_locations: max_loc as u32,
            error_indices: if max_loc == 0 {
                ptr::null_mut()
            } else {
                scratch.error_indices.as_mut_ptr()
            },
            num_errors: 0,
            num_erasures: 0,
            flags_out: 0,
        };

        let req_ws = self.correct_workspace_bytes(s);
        let (ws_ptr, ws_len) = scratch.workspace_args(req_ws)?;
        let flags = if correct_parity {
            sys::CHEETAH_CORRECT_ALL
        } else {
            sys::CHEETAH_CORRECT_DATA_ONLY
        };
        let rc = unsafe {
            sys::cheetah_plan_correct(
                self.raw.as_ptr(),
                s,
                scratch.const_ptrs_a.as_ptr() as *const *mut c_void,
                scratch.const_ptrs_b.as_ptr() as *const *mut c_void,
                scratch.mut_ptrs_a.as_ptr(),
                if correct_parity {
                    scratch.mut_ptrs_b.as_ptr()
                } else {
                    ptr::null()
                },
                flags,
                &mut raw_report,
                ws_ptr,
                ws_len,
            )
        };
        scratch.clear_transient_ptrs();
        Error::from_raw(rc)?;

        let written = (raw_report.num_errors as usize).min(max_loc);
        Ok(ErrorReport {
            error_indices: scratch.error_indices[..written].to_vec(),
            num_errors: raw_report.num_errors,
            num_erasures: raw_report.num_erasures,
            truncated: (raw_report.flags_out & sys::CHEETAH_REPORT_TRUNCATED) != 0,
        })
    }

    /// Incremental `O(R * S)` single-shard replacement parity update (`CHEETAH_1.1`).
    ///
    /// Updates `parity[r] ^= G[r, original_index] * (old_data XOR new_data)` for all `r in 0..R`.
    pub fn update_parity<P: AsMut<[u8]>>(
        &self,
        original_index: u32,
        old_data: &[u8],
        new_data: &[u8],
        parity: &mut [P],
        scratch: &mut Scratch,
    ) -> Result<(), Error> {
        let r = self.r as usize;
        if parity.len() != r {
            return Err(Error::InvalidCounts);
        }
        let s = old_data.len();
        if new_data.len() != s {
            return Err(Error::InvalidSize);
        }
        self.validate_shard_len(s)?;

        let mut scratch = ScratchGuard::new(scratch);
        for p in parity.iter_mut() {
            let sl = p.as_mut();
            if sl.len() != s {
                scratch.clear_transient_ptrs();
                return Err(Error::InvalidSize);
            }
            scratch.mut_ptrs_a.push(sl.as_mut_ptr().cast());
        }

        let req_ws = self.update_workspace_bytes(s, 1);
        let (ws_ptr, ws_len) = scratch.workspace_args(req_ws)?;
        let par_ptr = if r == 0 {
            ptr::null()
        } else {
            scratch.mut_ptrs_a.as_ptr()
        };
        let rc = unsafe {
            sys::cheetah_plan_update_parity(
                self.raw.as_ptr(),
                s,
                original_index,
                old_data.as_ptr().cast(),
                new_data.as_ptr().cast(),
                par_ptr,
                ws_ptr,
                ws_len,
            )
        };
        scratch.clear_transient_ptrs();
        Error::from_raw(rc)
    }

    /// Incremental `O(R * S)` single-shard precomputed-delta parity update (`CHEETAH_1.1`).
    ///
    /// Updates `parity[r] ^= G[r, original_index] * delta` for all `r in 0..R`.
    pub fn update_parity_delta<P: AsMut<[u8]>>(
        &self,
        original_index: u32,
        delta: &[u8],
        parity: &mut [P],
        scratch: &mut Scratch,
    ) -> Result<(), Error> {
        let r = self.r as usize;
        if parity.len() != r {
            return Err(Error::InvalidCounts);
        }
        let s = delta.len();
        self.validate_shard_len(s)?;

        let mut scratch = ScratchGuard::new(scratch);
        for p in parity.iter_mut() {
            let sl = p.as_mut();
            if sl.len() != s {
                scratch.clear_transient_ptrs();
                return Err(Error::InvalidSize);
            }
            scratch.mut_ptrs_a.push(sl.as_mut_ptr().cast());
        }

        let req_ws = self.update_workspace_bytes(s, 1);
        let (ws_ptr, ws_len) = scratch.workspace_args(req_ws)?;
        let par_ptr = if r == 0 {
            ptr::null()
        } else {
            scratch.mut_ptrs_a.as_ptr()
        };
        let rc = unsafe {
            sys::cheetah_plan_update_parity_delta(
                self.raw.as_ptr(),
                s,
                original_index,
                delta.as_ptr().cast(),
                par_ptr,
                ws_ptr,
                ws_len,
            )
        };
        scratch.clear_transient_ptrs();
        Error::from_raw(rc)
    }

    /// Fused multi-shard batch parity update (`CHEETAH_1.1`).
    ///
    /// `updates` MUST be sorted in strictly ascending `original_index` order (`O(U)` duplicate rejection).
    pub fn update_parity_batch<P: AsMut<[u8]>>(
        &self,
        updates: &[ParityUpdate<'_>],
        parity: &mut [P],
        scratch: &mut Scratch,
    ) -> Result<(), Error> {
        let r = self.r as usize;
        if parity.len() != r {
            return Err(Error::InvalidCounts);
        }
        let u = u32::try_from(updates.len()).map_err(|_| Error::InvalidArgument)?;

        // Determine shard length from first update or first parity slice.
        let shard_len: Option<usize> = match updates.first() {
            Some(ParityUpdate::Replace { old_data, .. }) => Some(old_data.len()),
            Some(ParityUpdate::Delta { delta, .. }) => Some(delta.len()),
            None => parity.first_mut().map(|p| p.as_mut().len()),
        };
        let s = match shard_len {
            Some(n) => n,
            None => {
                // Both updates and parity are empty (U == 0, R == 0): valid no-op.
                return Ok(());
            }
        };
        self.validate_shard_len(s)?;

        let mut scratch = ScratchGuard::new(scratch);
        for upd in updates {
            let desc = match *upd {
                ParityUpdate::Replace {
                    original_index,
                    old_data,
                    new_data,
                } => {
                    if old_data.len() != s || new_data.len() != s {
                        scratch.clear_transient_ptrs();
                        return Err(Error::InvalidSize);
                    }
                    sys::CheetahParityUpdate {
                        struct_size: size_of::<sys::CheetahParityUpdate>(),
                        original_index,
                        kind: sys::CHEETAH_UPDATE_REPLACE,
                        flags: 0,
                        reserved: 0,
                        old_data: old_data.as_ptr().cast(),
                        new_data: new_data.as_ptr().cast(),
                        delta: ptr::null(),
                    }
                }
                ParityUpdate::Delta {
                    original_index,
                    delta,
                } => {
                    if delta.len() != s {
                        scratch.clear_transient_ptrs();
                        return Err(Error::InvalidSize);
                    }
                    sys::CheetahParityUpdate {
                        struct_size: size_of::<sys::CheetahParityUpdate>(),
                        original_index,
                        kind: sys::CHEETAH_UPDATE_DELTA,
                        flags: 0,
                        reserved: 0,
                        old_data: ptr::null(),
                        new_data: ptr::null(),
                        delta: delta.as_ptr().cast(),
                    }
                }
            };
            scratch.updates.push(desc);
        }

        for p in parity.iter_mut() {
            let sl = p.as_mut();
            if sl.len() != s {
                scratch.clear_transient_ptrs();
                return Err(Error::InvalidSize);
            }
            scratch.mut_ptrs_a.push(sl.as_mut_ptr().cast());
        }

        let req_ws = self.update_workspace_bytes(s, u);
        let (ws_ptr, ws_len) = scratch.workspace_args(req_ws)?;
        let upd_ptr = if updates.is_empty() {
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
            sys::cheetah_plan_update_parity_batch(
                self.raw.as_ptr(),
                s,
                u,
                upd_ptr,
                par_ptr,
                ws_ptr,
                ws_len,
            )
        };
        scratch.clear_transient_ptrs();
        Error::from_raw(rc)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compat::ShredCoder;
    use std::sync::Arc;
    use std::thread;

    fn assert_send<T: Send>() {}
    fn assert_sync<T: Sync>() {}

    #[test]
    fn test_send_sync_bounds() {
        assert_send::<Plan>();
        assert_sync::<Plan>();
        assert_send::<AlignedBuf>();
        assert_sync::<AlignedBuf>();
        assert_send::<Scratch>();
        assert_send::<ShredCoder>();
        assert_sync::<ShredCoder>();
    }

    #[test]
    fn test_granularity_and_zero_workspace_contract() {
        let p_gf8 = Plan::new(32, 32).unwrap();
        assert_eq!(p_gf8.granularity(), 1);
        assert_eq!(p_gf8.update_workspace_bytes(1228, 1), 0);
        assert_eq!(p_gf8.update_workspace_bytes(1228, 4), 0);

        let p_r0 = Plan::new(8, 0).unwrap();
        assert_eq!(p_r0.granularity(), 1);
        assert_eq!(p_r0.update_workspace_bytes(123, 1), 0);

        let p_gf16 = Plan::new(300, 20).unwrap();
        assert_eq!(p_gf16.granularity(), 2);
        assert_eq!(p_gf16.update_workspace_bytes(1026, 1), 0);
        assert_eq!(p_gf16.update_workspace_bytes(1025, 1), 0); // odd size invalid for GF16

        let p_gf32 = Plan::new(65_537, 4).unwrap();
        assert_eq!(p_gf32.granularity(), 4);
        assert_eq!(p_gf32.update_workspace_bytes(132, 1), 0);
    }

    #[test]
    fn test_concurrent_shared_plan_encode_verify() {
        let k = 16u32;
        let r = 4u32;
        let s = 4096usize;
        let plan = Arc::new(
            Plan::create(k, r, s, Options::new().with_num_threads(2)).unwrap(),
        );

        let mut handles = Vec::new();
        for tid in 0..4u8 {
            let p = Arc::clone(&plan);
            handles.push(thread::spawn(move || {
                let mut scratch = Scratch::for_plan(&p, s).unwrap();
                for iter in 0..8u8 {
                    let orig: Vec<AlignedBuf> = (0..k as usize)
                        .map(|i| {
                            let mut b = AlignedBuf::new(s).unwrap();
                            for (j, byte) in b.as_mut_slice().iter_mut().enumerate() {
                                *byte = ((tid as usize * 53 + iter as usize * 29 + i * 17 + j) & 0xFF) as u8;
                            }
                            b
                        })
                        .collect();
                    let mut parity: Vec<AlignedBuf> = (0..r).map(|_| AlignedBuf::new(s).unwrap()).collect();
                    p.encode(&orig, &mut parity, &mut scratch).unwrap();
                    assert!(p.verify(&orig, &parity, &mut scratch).unwrap());
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    }

    #[test]
    fn test_solana_agave_unaligned_odd_s_and_shred_coder() {
        let k = 32usize;
        let r = 32usize;
        let coder = ShredCoder::new(k, r).unwrap();
        assert_eq!(coder.granularity(), 1);

        for (case_idx, &s) in [923usize, 987usize, 1228usize].iter().enumerate() {
            let offset = [1usize, 3usize, 7usize][case_idx];
            // Allocate deliberately unaligned slabs (+1, +3, +7 byte offsets).
            let mut backing: Vec<AlignedBuf> = (0..(k + r))
                .map(|i| {
                    let mut v = AlignedBuf::new(offset + s + 8).unwrap();
                    if i < k {
                        let sl = v.as_mut_slice();
                        for j in 0..s {
                            sl[offset + j] = ((i * 41 + j * 13 + s + 7) & 0xFF) as u8;
                        }
                    }
                    v
                })
                .collect();

            let mut slices: Vec<&mut [u8]> = backing
                .iter_mut()
                .map(|v| &mut v.as_mut_slice()[offset..offset + s])
                .collect();
            assert_eq!((slices[0].as_ptr() as usize) % 64, offset % 64);

            coder.encode(&mut slices).unwrap();
            let ro_refs: Vec<&[u8]> = slices.iter().map(|sl| &**sl).collect();
            assert!(coder.verify(&ro_refs).unwrap());

            let orig_copy: Vec<Vec<u8>> = slices.iter().map(|sl| sl.to_vec()).collect();

            // Erase 32 mixed shards (16 data + 16 parity) and recover in place.
            let mut present = vec![true; k + r];
            for i in 0..16 {
                present[i * 2] = false;
                slices[i * 2].fill(0xAA);
                present[k + i * 2 + 1] = false;
                slices[k + i * 2 + 1].fill(0x55);
            }
            coder.reconstruct_in_place(&mut slices, &present, true).unwrap();
            for i in 0..(k + r) {
                assert_eq!(slices[i], orig_copy[i].as_slice(), "mismatch at shard {i} for S={s}");
            }
        }
    }

    #[test]
    fn test_update_parity_single_delta_and_batch() {
        let k = 32usize;
        let r = 32usize;
        let s = 1228usize;
        let plan = Plan::new(k as u32, r as u32).unwrap();
        let mut scratch = Scratch::for_plan(&plan, s).unwrap();

        let mut data: Vec<Vec<u8>> = (0..k)
            .map(|i| (0..s).map(|j| ((i * 29 + j * 17 + 3) & 0xFF) as u8).collect())
            .collect();
        let mut parity: Vec<Vec<u8>> = (0..r).map(|_| vec![0u8; s]).collect();
        plan.encode(&data, &mut parity, &mut scratch).unwrap();

        // 1. Single-shard replace on shred 7.
        let old7 = data[7].clone();
        let new7: Vec<u8> = (0..s).map(|j| ((j * 71 + 19) & 0xFF) as u8).collect();
        plan.update_parity(7, &old7, &new7, &mut parity, &mut scratch)
            .unwrap();
        data[7] = new7;

        let mut ref_parity: Vec<Vec<u8>> = (0..r).map(|_| vec![0u8; s]).collect();
        plan.encode(&data, &mut ref_parity, &mut scratch).unwrap();
        assert_eq!(parity, ref_parity, "single update_parity mismatch vs fresh encode");

        // 2. Single-shard delta on shred 13.
        let delta13: Vec<u8> = (0..s).map(|j| ((j * 11 + 5) & 0xFF) as u8).collect();
        plan.update_parity_delta(13, &delta13, &mut parity, &mut scratch)
            .unwrap();
        for (dst, &d) in data[13].iter_mut().zip(delta13.iter()) {
            *dst ^= d;
        }
        plan.encode(&data, &mut ref_parity, &mut scratch).unwrap();
        assert_eq!(parity, ref_parity, "update_parity_delta mismatch vs fresh encode");

        // 3. Fused batch U=4 mixed REPLACE + DELTA at {2, 9, 19, 31}.
        let old2 = data[2].clone();
        let new2: Vec<u8> = (0..s).map(|j| ((j * 3 + 91) & 0xFF) as u8).collect();
        let delta9: Vec<u8> = (0..s).map(|j| ((j * 5 + 47) & 0xFF) as u8).collect();
        let old19 = data[19].clone();
        let new19: Vec<u8> = (0..s).map(|j| ((j * 7 + 13) & 0xFF) as u8).collect();
        let delta31: Vec<u8> = (0..s).map(|j| ((j * 19 + 23) & 0xFF) as u8).collect();

        let batch = [
            ParityUpdate::replace(2, &old2, &new2),
            ParityUpdate::delta(9, &delta9),
            ParityUpdate::replace(19, &old19, &new19),
            ParityUpdate::delta(31, &delta31),
        ];
        plan.update_parity_batch(&batch, &mut parity, &mut scratch)
            .unwrap();

        data[2] = new2;
        for (dst, &d) in data[9].iter_mut().zip(delta9.iter()) {
            *dst ^= d;
        }
        data[19] = new19;
        for (dst, &d) in data[31].iter_mut().zip(delta31.iter()) {
            *dst ^= d;
        }
        plan.encode(&data, &mut ref_parity, &mut scratch).unwrap();
        assert_eq!(parity, ref_parity, "update_parity_batch mismatch vs fresh encode");
    }

    #[test]
    fn test_shard_ec_unaligned_16_plus_6() {
        let k = 16usize;
        let r = 6usize;
        let s = 987usize;
        let plan = Plan::new(k as u32, r as u32).unwrap();
        let mut scratch = Scratch::for_plan(&plan, s).unwrap();

        let mut backing: Vec<Vec<u8>> = (0..(k + r))
            .map(|i| {
                let mut v = vec![0u8; 3 + s + 5];
                if i < k {
                    for j in 0..s {
                        v[3 + j] = ((i * 31 + j * 7 + 11) & 0xFF) as u8;
                    }
                }
                v
            })
            .collect();
        let mut shards: Vec<&mut [u8]> = backing.iter_mut().map(|v| &mut v[3..3 + s]).collect();
        let (d_mut, p_mut) = shards.split_at_mut(k);
        plan.encode_mut_inputs(d_mut, p_mut, &mut scratch).unwrap();

        let golden: Vec<Vec<u8>> = shards.iter().map(|sl| sl.to_vec()).collect();

        // Inject 2 silent corruptions (data[4], parity[2] => shard index 18).
        shards[4][17] ^= 0xFF;
        shards[k + 2][986] ^= 0x5A;

        let d_ro: Vec<&[u8]> = shards[..k].iter().map(|sl| &**sl).collect();
        let p_ro: Vec<&[u8]> = shards[k..].iter().map(|sl| &**sl).collect();
        assert!(!plan.verify(&d_ro, &p_ro, &mut scratch).unwrap());

        let d_opt: Vec<Option<&[u8]>> = d_ro.iter().copied().map(Some).collect();
        let p_opt: Vec<Option<&[u8]>> = p_ro.iter().copied().map(Some).collect();
        let loc = plan.locate_errors(&d_opt, &p_opt, &mut scratch).unwrap();
        assert_eq!(loc.error_indices, vec![4, (k + 2) as u32]);
        assert_eq!(loc.num_erasures, 0);

        let present = vec![true; k + r];
        let rep = plan
            .correct_in_place(&mut shards, &present, true, &mut scratch)
            .unwrap();
        assert_eq!(rep.error_indices, vec![4, (k + 2) as u32]);
        for i in 0..(k + r) {
            assert_eq!(shards[i], golden[i].as_slice());
        }
    }

    // Minimal pure-std SHA-256 + JSON helpers for golden wire vector certification.
    fn sha256_hex(data: &[u8]) -> String {
        const K: [u32; 64] = [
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
                    .wrapping_add(K[i])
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

    fn engine_from_name(name: &str) -> Engine {
        match name {
            "DIRECT" => Engine::Direct,
            "GF256_LCH" => Engine::Gf256Lch,
            "TOWER_LCH" => Engine::TowerLch,
            _ => Engine::Auto,
        }
    }

    #[test]
    fn test_frozen_v2_golden_wire_vectors() {
        let isas = supported_isas().unwrap();
        assert!(!isas.is_empty());

        let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let vec_path = manifest_dir.join("../../../tests/wire_vectors.json");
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
            let engine = engine_from_name(extract_json_str(obj, "engine").unwrap());
            let expected_resolved = extract_json_str(obj, "resolved_engine").unwrap();
            let k = extract_json_u64(obj, "k").unwrap() as u32;
            let r = extract_json_u64(obj, "r").unwrap() as u32;
            let s = extract_json_u64(obj, "shard_bytes").unwrap() as usize;
            let seed = extract_json_u64(obj, "seed").unwrap() as u32;
            let expected_sha256 = extract_json_str(obj, "parity_sha256").unwrap();

            let orig: Vec<AlignedBuf> = (0..k as usize)
                .map(|i| {
                    let mut b = AlignedBuf::new(s).unwrap();
                    for (j, byte) in b.as_mut_slice().iter_mut().enumerate() {
                        *byte = ((i * 37 + j * 13 + seed as usize) & 0xFF) as u8;
                    }
                    b
                })
                .collect();

            for &isa in &isas {
                let plan = Plan::create(
                    k,
                    r,
                    s,
                    Options::new().with_engine(engine).with_cpu_isa(isa),
                )
                .unwrap();
                assert_eq!(plan.engine().name(), expected_resolved, "vector {name} isa {isa}");

                let mut scratch = Scratch::for_plan(&plan, s).unwrap();
                let mut parity: Vec<AlignedBuf> = (0..r).map(|_| AlignedBuf::new(s).unwrap()).collect();
                plan.encode(&orig, &mut parity, &mut scratch).unwrap();
                assert!(plan.verify(&orig, &parity, &mut scratch).unwrap());

                let mut got = Vec::with_capacity(r as usize * s);
                for p in &parity {
                    got.extend_from_slice(p);
                }
                assert_eq!(
                    sha256_hex(&got),
                    expected_sha256,
                    "golden SHA-256 mismatch for {name} on {isa}"
                );
            }
            count += 1;
        }
        assert_eq!(count, 11, "expected all 11 golden wire vectors");
    }

    #[test]
    fn test_shred_coder_reconstruct_zero_missing_enforces_granularity() {
        let coder = crate::compat::ShredCoder::new(260, 4).expect("GF16 ShredCoder");
        assert_eq!(coder.plan().granularity(), 2);
        let mut odd_shards: Vec<Option<Vec<u8>>> = (0..264).map(|_| Some(vec![0u8; 3])).collect();
        assert_eq!(
            coder.reconstruct(&mut odd_shards),
            Err(Error::InvalidSize)
        );
    }

    #[test]
    fn test_aligned_buf_ensure_len_preserves_prefix() {
        let mut buf = AlignedBuf::new(67).expect("alloc 67 B");
        for (i, b) in buf.as_mut_slice().iter_mut().enumerate() {
            *b = ((i * 29 + 11) & 0xFF) as u8;
        }
        let expected_prefix = buf.as_slice().to_vec();
        buf.ensure_len(513).expect("grow to 513 B");
        assert_eq!(buf.len(), 513);
        assert_eq!(&buf.as_slice()[..67], expected_prefix.as_slice());
        assert!(buf.as_slice()[67..].iter().all(|&x| x == 0));
    }

    #[test]
    fn test_scratch_guard_clears_transient_ptrs_on_early_error_and_r1_correct() {
        let plan = Plan::new(4, 1).expect("4+1 RAID-5 plan");
        let mut scratch = Scratch::new();

        // Trigger mismatched shard length mid-iteration in decode and verify transient vectors are cleared.
        let d0 = vec![0x11u8; 64];
        let d1 = vec![0x22u8; 64];
        let d2 = vec![0x33u8; 32]; // mismatched!
        let data = [Some(d0.as_slice()), None, Some(d2.as_slice()), Some(d1.as_slice())];
        let p0 = vec![0x44u8; 64];
        let parity = [Some(p0.as_slice())];
        let mut out1 = vec![0u8; 64];
        let mut out_data: [Option<&mut [u8]>; 4] = [None, Some(out1.as_mut_slice()), None, None];
        assert_eq!(
            plan.decode(&data, &parity, &mut out_data, &mut scratch),
            Err(Error::InvalidSize)
        );
        assert!(scratch.const_ptrs_a.is_empty());
        assert!(scratch.mut_ptrs_a.is_empty());

        // Exercise R=1 (max_loc = r / 2 == 0) correct_in_place with 1 known erasure (2*0 + 1 <= 1).
        let s = 97usize;
        let orig: Vec<Vec<u8>> = (0..4)
            .map(|i| (0..s).map(|j| ((i * 43 + j * 7 + 3) & 0xFF) as u8).collect())
            .collect();
        let mut par = vec![vec![0u8; s]; 1];
        plan.encode(&orig, &mut par, &mut scratch).unwrap();

        let mut stripe: Vec<Vec<u8>> = orig.clone();
        stripe.push(par[0].clone());
        stripe[2].fill(0xEE);
        let present = [true, true, false, true, true];
        let rep = plan
            .correct_in_place(&mut stripe, &present, true, &mut scratch)
            .expect("R=1 erasure recovery via correct_in_place");
        assert_eq!(rep.num_errors, 0);
        assert_eq!(rep.num_erasures, 1);
        assert_eq!(stripe[2], orig[2]);
    }

    #[test]
    fn test_update_parity_single_delta_and_batch_matches_full_encode() {
        for &(k, r, s) in &[(10u32, 4u32, 923usize), (16, 6, 307), (300, 20, 514)] {
            let plan = Plan::create(k, r, s, Options::default()).unwrap();
            let mut scratch = Scratch::for_plan(&plan, s).unwrap();
            let mut data: Vec<Vec<u8>> = (0..k as usize)
                .map(|i| (0..s).map(|j| ((i * 31 + j * 17 + 5) & 0xFF) as u8).collect())
                .collect();
            let mut parity: Vec<Vec<u8>> = (0..r as usize).map(|_| vec![0u8; s]).collect();
            plan.encode(&data, &mut parity, &mut scratch).unwrap();

            // 1. update_parity (single replacement)
            let new0: Vec<u8> = (0..s).map(|j| ((j * 53 + 99) & 0xFF) as u8).collect();
            plan.update_parity(0, &data[0], &new0, &mut parity, &mut scratch).unwrap();
            data[0] = new0;

            // 2. update_parity_delta (single precomputed XOR delta)
            let new3: Vec<u8> = (0..s).map(|j| ((j * 71 + 19) & 0xFF) as u8).collect();
            let delta3: Vec<u8> = data[3].iter().zip(&new3).map(|(a, b)| a ^ b).collect();
            plan.update_parity_delta(3, &delta3, &mut parity, &mut scratch).unwrap();
            data[3] = new3;

            // 3. update_parity_batch (mixed Replace + Delta in ascending index order)
            let idx_a = 1usize;
            let idx_b = (k as usize) - 1;
            let new_a: Vec<u8> = (0..s).map(|j| ((j * 13 + 211) & 0xFF) as u8).collect();
            let new_b: Vec<u8> = (0..s).map(|j| ((j * 97 + 43) & 0xFF) as u8).collect();
            let delta_b: Vec<u8> = data[idx_b].iter().zip(&new_b).map(|(a, b)| a ^ b).collect();
            {
                let batch = [
                    ParityUpdate::Replace {
                        original_index: idx_a as u32,
                        old_data: &data[idx_a],
                        new_data: &new_a,
                    },
                    ParityUpdate::Delta {
                        original_index: idx_b as u32,
                        delta: &delta_b,
                    },
                ];
                plan.update_parity_batch(&batch, &mut parity, &mut scratch).unwrap();
            }
            data[idx_a] = new_a;
            data[idx_b] = new_b;

            let mut expected_parity: Vec<Vec<u8>> = (0..r as usize).map(|_| vec![0u8; s]).collect();
            plan.encode(&data, &mut expected_parity, &mut scratch).unwrap();
            assert_eq!(parity, expected_parity, "mismatch for {k}+{r} S={s}");
        }
    }
}
