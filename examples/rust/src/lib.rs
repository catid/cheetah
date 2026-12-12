//! Safe, zero-dependency Rust bindings for the Cheetah-RS C11 ABI (`include/cheetah.h`).
//!
//! # Features
//! - Zero external crate dependencies (Rust standard library only, MSRV `1.75.0`).
//! - 64-byte aligned RAII buffers (`AlignedBuf`) backed by `cheetah_alloc_aligned` /
//!   `cheetah_free_aligned`.
//! - Safe reusable [`Plan`] implementing [`Send`] + [`Sync`] for concurrent sharing
//!   across worker threads with disjoint caller-owned workspaces.
//! - Full coverage of systematic encode, erasure decode (`decode` / `decode_all`),
//!   fused parity verification (`verify`), read-only error location (`locate`), and
//!   atomic errors-and-erasures self-healing (`correct`).
//!
//! # Quick Start
//! ```
//! use cheetah_rs::{AlignedBuf, Options, Plan};
//!
//! let k = 8u32;
//! let r = 4u32;
//! let shard_bytes = 256usize;
//! let plan = Plan::create(k, r, shard_bytes, Options::default())?;
//!
//! let mut ws = AlignedBuf::new(plan.workspace_bytes(shard_bytes))?;
//! let mut orig: Vec<AlignedBuf> = (0..k)
//!     .map(|i| {
//!         let mut b = AlignedBuf::new(shard_bytes).unwrap();
//!         for (j, byte) in b.as_mut_slice().iter_mut().enumerate() {
//!             *byte = ((i as usize * 31 + j * 17 + 3) & 0xFF) as u8;
//!         }
//!         b
//!     })
//!     .collect();
//! let mut parity: Vec<AlignedBuf> = (0..r)
//!     .map(|_| AlignedBuf::new(shard_bytes).unwrap())
//!     .collect();
//!
//! plan.encode(shard_bytes, &orig, &mut parity, &mut ws)?;
//!
//! let mut vws = AlignedBuf::new(plan.verify_workspace_bytes(shard_bytes))?;
//! plan.verify(shard_bytes, &orig, &parity, &mut vws)?;
//!
//! // Recover two erased original shards.
//! let mut partial_orig: Vec<Option<&[u8]>> = orig.iter().map(|b| Some(b.as_slice())).collect();
//! partial_orig[1] = None;
//! partial_orig[6] = None;
//! let partial_par: Vec<Option<&[u8]>> = parity.iter().map(|b| Some(b.as_slice())).collect();
//! let mut rec_1 = AlignedBuf::new(shard_bytes)?;
//! let mut rec_6 = AlignedBuf::new(shard_bytes)?;
//! let mut rec_orig: Vec<Option<&mut [u8]>> = (0..k).map(|_| None).collect();
//! rec_orig[1] = Some(rec_1.as_mut_slice());
//! rec_orig[6] = Some(rec_6.as_mut_slice());
//!
//! plan.decode(shard_bytes, &partial_orig, &partial_par, &mut rec_orig, &mut ws)?;
//! assert_eq!(rec_1.as_slice(), orig[1].as_slice());
//! assert_eq!(rec_6.as_slice(), orig[6].as_slice());
//! # Ok::<(), cheetah_rs::Error>(())
//! ```

#![deny(unsafe_op_in_unsafe_fn)]

use std::ffi::{c_char, c_int, c_void, CStr};
use std::fmt;
use std::mem::size_of;
use std::ops::{Deref, DerefMut};
use std::ptr;

/// Required byte alignment for all shard and workspace buffers (64 bytes).
pub const ALIGNMENT: usize = 64;

/// Required byte-size granularity for shard lengths (64 bytes).
pub const GRANULARITY: usize = 64;

/// Maximum supported total shards (`K + R <= 16,777,216`).
pub const MAX_SHARDS: u32 = 16_777_216;

/// Raw C11 ABI declarations matching `include/cheetah.h`.
pub mod ffi {
    use std::ffi::{c_char, c_int, c_void};

    /// Opaque C plan handle.
    #[repr(C)]
    pub struct CheetahPlan {
        _private: [u8; 0],
    }

    /// Fixed-layout C options structure (`20` bytes).
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct CheetahOptions {
        pub struct_size: u32,
        pub engine: u32,
        pub num_threads: u32,
        pub flags: u32,
        pub cpu_isa: u32,
    }

    /// Fixed-layout C error report structure (`24` bytes on ILP32, `32` bytes on LP64/LLP64).
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct CheetahErrorReport {
        pub struct_size: u32,
        pub max_locations: u32,
        pub error_indices: *mut u32,
        pub num_errors: u32,
        pub num_erasures: u32,
        pub flags_out: u32,
    }

    pub const CHEETAH_SUCCESS: c_int = 0;
    pub const CHEETAH_NEED_MORE_DATA: c_int = -1;
    pub const CHEETAH_INVALID_ARGUMENT: c_int = -2;
    pub const CHEETAH_INVALID_COUNTS: c_int = -3;
    pub const CHEETAH_INVALID_SIZE: c_int = -4;
    pub const CHEETAH_BAD_ALIGNMENT: c_int = -5;
    pub const CHEETAH_WORKSPACE_TOO_SMALL: c_int = -6;
    pub const CHEETAH_UNSUPPORTED: c_int = -7;
    pub const CHEETAH_PLATFORM_UNSUPPORTED: c_int = -8;
    pub const CHEETAH_NOT_INITIALIZED: c_int = -9;
    pub const CHEETAH_OUT_OF_MEMORY: c_int = -10;
    pub const CHEETAH_INTERNAL_ERROR: c_int = -11;
    pub const CHEETAH_DATA_CORRUPTED: c_int = -12;
    pub const CHEETAH_UNCORRECTABLE: c_int = -13;

    pub const CHEETAH_ENGINE_AUTO: u32 = 0;
    pub const CHEETAH_ENGINE_DIRECT: u32 = 1;
    pub const CHEETAH_ENGINE_GF256_LCH: u32 = 2;
    pub const CHEETAH_ENGINE_TOWER_LCH: u32 = 3;

    pub const CHEETAH_ISA_AUTO: u32 = 0;
    pub const CHEETAH_ISA_SCALAR: u32 = 1;
    pub const CHEETAH_ISA_SSSE3: u32 = 2;
    pub const CHEETAH_ISA_AVX2: u32 = 3;
    pub const CHEETAH_ISA_AVX2_GFNI: u32 = 4;
    pub const CHEETAH_ISA_NEON: u32 = 5;
    pub const CHEETAH_ISA_AVX512_GFNI: u32 = 6;
    pub const CHEETAH_ISA_AVX512: u32 = 7;

    pub const CHEETAH_DECODE_DATA_ONLY: u32 = 0;
    pub const CHEETAH_DECODE_ALL: u32 = 1;

    pub const CHEETAH_CORRECT_DATA_ONLY: u32 = 0;
    pub const CHEETAH_CORRECT_ALL: u32 = 1;
    pub const CHEETAH_CORRECT_LOCATE_ONLY: u32 = 2;
    pub const CHEETAH_REPORT_TRUNCATED: u32 = 1;

    extern "C" {
        pub fn cheetah_init() -> c_int;
        pub fn cheetah_is_supported() -> c_int;
        pub fn cheetah_detected_isa() -> u32;
        pub fn cheetah_options_default() -> CheetahOptions;
        pub fn cheetah_result_string(result: c_int) -> *const c_char;
        pub fn cheetah_engine_name(engine: u32) -> *const c_char;
        pub fn cheetah_isa_name(isa: u32) -> *const c_char;
        pub fn cheetah_alignment() -> usize;
        pub fn cheetah_granularity() -> usize;
        pub fn cheetah_alloc_aligned(bytes: usize) -> *mut c_void;
        pub fn cheetah_free_aligned(ptr: *mut c_void);

        pub fn cheetah_encode_work_count(original_count: u32, recovery_count: u32) -> u32;
        pub fn cheetah_decode_work_count(original_count: u32, recovery_count: u32) -> u32;

        pub fn cheetah_workspace_bytes(
            original_count: u32,
            recovery_count: u32,
            buffer_bytes: usize,
            opts: *const CheetahOptions,
        ) -> usize;

        pub fn cheetah_encode(
            buffer_bytes: usize,
            original_count: u32,
            recovery_count: u32,
            original_data: *const *const c_void,
            recovery_data: *const *mut c_void,
            workspace: *mut c_void,
            workspace_bytes: usize,
        ) -> c_int;

        pub fn cheetah_decode(
            buffer_bytes: usize,
            original_count: u32,
            recovery_count: u32,
            original_data: *const *const c_void,
            recovery_data: *const *const c_void,
            recovered_original: *const *mut c_void,
            workspace: *mut c_void,
            workspace_bytes: usize,
        ) -> c_int;

        pub fn cheetah_plan_create(
            original_count: u32,
            recovery_count: u32,
            buffer_bytes: usize,
            opts: *const CheetahOptions,
            out_plan: *mut *mut CheetahPlan,
        ) -> c_int;
        pub fn cheetah_plan_destroy(plan: *mut CheetahPlan);
        pub fn cheetah_plan_engine(plan: *const CheetahPlan) -> u32;
        pub fn cheetah_plan_isa(plan: *const CheetahPlan) -> u32;
        pub fn cheetah_plan_engine_detail(plan: *const CheetahPlan) -> *const c_char;
        pub fn cheetah_plan_original_count(plan: *const CheetahPlan) -> u32;
        pub fn cheetah_plan_recovery_count(plan: *const CheetahPlan) -> u32;
        pub fn cheetah_plan_num_threads(plan: *const CheetahPlan) -> u32;
        pub fn cheetah_plan_workspace_bytes(
            plan: *const CheetahPlan,
            buffer_bytes: usize,
        ) -> usize;
        pub fn cheetah_plan_verify_workspace_bytes(
            plan: *const CheetahPlan,
            buffer_bytes: usize,
        ) -> usize;
        pub fn cheetah_plan_correct_workspace_bytes(
            plan: *const CheetahPlan,
            buffer_bytes: usize,
        ) -> usize;

        pub fn cheetah_plan_encode(
            plan: *const CheetahPlan,
            buffer_bytes: usize,
            original_data: *const *const c_void,
            recovery_data: *const *mut c_void,
            workspace: *mut c_void,
            workspace_bytes: usize,
        ) -> c_int;

        pub fn cheetah_plan_decode(
            plan: *const CheetahPlan,
            buffer_bytes: usize,
            original_data: *const *const c_void,
            recovery_data: *const *const c_void,
            recovered_original: *const *mut c_void,
            workspace: *mut c_void,
            workspace_bytes: usize,
        ) -> c_int;

        pub fn cheetah_plan_decode_ex(
            plan: *const CheetahPlan,
            buffer_bytes: usize,
            original_data: *const *const c_void,
            recovery_data: *const *const c_void,
            recovered_original: *const *mut c_void,
            recovered_recovery: *const *mut c_void,
            decode_flags: u32,
            workspace: *mut c_void,
            workspace_bytes: usize,
        ) -> c_int;

        pub fn cheetah_plan_verify(
            plan: *const CheetahPlan,
            buffer_bytes: usize,
            original_data: *const *const c_void,
            recovery_data: *const *const c_void,
            workspace: *mut c_void,
            workspace_bytes: usize,
        ) -> c_int;

        pub fn cheetah_plan_locate(
            plan: *const CheetahPlan,
            buffer_bytes: usize,
            original_data: *const *const c_void,
            recovery_data: *const *const c_void,
            out_report: *mut CheetahErrorReport,
            workspace: *mut c_void,
            workspace_bytes: usize,
        ) -> c_int;

        pub fn cheetah_plan_correct(
            plan: *const CheetahPlan,
            buffer_bytes: usize,
            original_data: *const *mut c_void,
            recovery_data: *const *mut c_void,
            recovered_original: *const *mut c_void,
            recovered_recovery: *const *mut c_void,
            correct_flags: u32,
            out_report: *mut CheetahErrorReport,
            workspace: *mut c_void,
            workspace_bytes: usize,
        ) -> c_int;
    }
}

// Compile-time ABI layout parity assertions against `include/cheetah.h`.
const _: () = {
    assert!(size_of::<c_int>() == 4);
    assert!(size_of::<ffi::CheetahOptions>() == 20);
    assert!(
        size_of::<ffi::CheetahErrorReport>() == if size_of::<*mut u8>() == 4 { 24 } else { 32 }
    );
    assert!(CpuIsa::Avx512 as u32 == ffi::CHEETAH_ISA_AVX512);
    assert!(ffi::CHEETAH_ISA_AVX512 == 7);
};

/// Typed error returned by Cheetah-RS operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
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
    /// Convert a raw `CheetahResult` status code into `Result<(), Error>`.
    #[inline]
    pub fn from_code(rc: c_int) -> Result<(), Self> {
        match rc {
            ffi::CHEETAH_SUCCESS => Ok(()),
            ffi::CHEETAH_NEED_MORE_DATA => Err(Self::NeedMoreData),
            ffi::CHEETAH_INVALID_ARGUMENT => Err(Self::InvalidArgument),
            ffi::CHEETAH_INVALID_COUNTS => Err(Self::InvalidCounts),
            ffi::CHEETAH_INVALID_SIZE => Err(Self::InvalidSize),
            ffi::CHEETAH_BAD_ALIGNMENT => Err(Self::BadAlignment),
            ffi::CHEETAH_WORKSPACE_TOO_SMALL => Err(Self::WorkspaceTooSmall),
            ffi::CHEETAH_UNSUPPORTED => Err(Self::Unsupported),
            ffi::CHEETAH_PLATFORM_UNSUPPORTED => Err(Self::PlatformUnsupported),
            ffi::CHEETAH_NOT_INITIALIZED => Err(Self::NotInitialized),
            ffi::CHEETAH_OUT_OF_MEMORY => Err(Self::OutOfMemory),
            ffi::CHEETAH_INTERNAL_ERROR => Err(Self::InternalError),
            ffi::CHEETAH_DATA_CORRUPTED => Err(Self::DataCorrupted),
            ffi::CHEETAH_UNCORRECTABLE => Err(Self::Uncorrectable),
            other => Err(Self::Unknown(other)),
        }
    }

    /// Return the underlying C ABI `CheetahResult` integer code.
    #[inline]
    pub const fn code(self) -> i32 {
        match self {
            Self::NeedMoreData => ffi::CHEETAH_NEED_MORE_DATA,
            Self::InvalidArgument => ffi::CHEETAH_INVALID_ARGUMENT,
            Self::InvalidCounts => ffi::CHEETAH_INVALID_COUNTS,
            Self::InvalidSize => ffi::CHEETAH_INVALID_SIZE,
            Self::BadAlignment => ffi::CHEETAH_BAD_ALIGNMENT,
            Self::WorkspaceTooSmall => ffi::CHEETAH_WORKSPACE_TOO_SMALL,
            Self::Unsupported => ffi::CHEETAH_UNSUPPORTED,
            Self::PlatformUnsupported => ffi::CHEETAH_PLATFORM_UNSUPPORTED,
            Self::NotInitialized => ffi::CHEETAH_NOT_INITIALIZED,
            Self::OutOfMemory => ffi::CHEETAH_OUT_OF_MEMORY,
            Self::InternalError => ffi::CHEETAH_INTERNAL_ERROR,
            Self::DataCorrupted => ffi::CHEETAH_DATA_CORRUPTED,
            Self::Uncorrectable => ffi::CHEETAH_UNCORRECTABLE,
            Self::Unknown(c) => c,
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} ({})", result_string(self.code()), self.code())
    }
}

impl std::error::Error for Error {}

/// Reed-Solomon engine selection (`CheetahEngine`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum Engine {
    Auto = ffi::CHEETAH_ENGINE_AUTO,
    Direct = ffi::CHEETAH_ENGINE_DIRECT,
    Gf256Lch = ffi::CHEETAH_ENGINE_GF256_LCH,
    TowerLch = ffi::CHEETAH_ENGINE_TOWER_LCH,
}

impl Engine {
    /// Human-readable canonical C ABI engine name.
    pub fn name(self) -> &'static str {
        engine_name(self)
    }
}

impl TryFrom<u32> for Engine {
    type Error = Error;

    fn try_from(value: u32) -> Result<Self, Self::Error> {
        match value {
            ffi::CHEETAH_ENGINE_AUTO => Ok(Self::Auto),
            ffi::CHEETAH_ENGINE_DIRECT => Ok(Self::Direct),
            ffi::CHEETAH_ENGINE_GF256_LCH => Ok(Self::Gf256Lch),
            ffi::CHEETAH_ENGINE_TOWER_LCH => Ok(Self::TowerLch),
            _ => Err(Error::InvalidArgument),
        }
    }
}

impl fmt::Display for Engine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Hardware SIMD backend selection (`CheetahCpuIsa`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum CpuIsa {
    Auto = ffi::CHEETAH_ISA_AUTO,
    Scalar = ffi::CHEETAH_ISA_SCALAR,
    Ssse3 = ffi::CHEETAH_ISA_SSSE3,
    Avx2 = ffi::CHEETAH_ISA_AVX2,
    Avx2Gfni = ffi::CHEETAH_ISA_AVX2_GFNI,
    Neon = ffi::CHEETAH_ISA_NEON,
    Avx512Gfni = ffi::CHEETAH_ISA_AVX512_GFNI,
    Avx512 = ffi::CHEETAH_ISA_AVX512,
}

impl CpuIsa {
    /// Human-readable canonical C ABI ISA name.
    pub fn name(self) -> &'static str {
        isa_name(self)
    }
}

impl TryFrom<u32> for CpuIsa {
    type Error = Error;

    fn try_from(value: u32) -> Result<Self, Self::Error> {
        match value {
            ffi::CHEETAH_ISA_AUTO => Ok(Self::Auto),
            ffi::CHEETAH_ISA_SCALAR => Ok(Self::Scalar),
            ffi::CHEETAH_ISA_SSSE3 => Ok(Self::Ssse3),
            ffi::CHEETAH_ISA_AVX2 => Ok(Self::Avx2),
            ffi::CHEETAH_ISA_AVX2_GFNI => Ok(Self::Avx2Gfni),
            ffi::CHEETAH_ISA_NEON => Ok(Self::Neon),
            ffi::CHEETAH_ISA_AVX512_GFNI => Ok(Self::Avx512Gfni),
            ffi::CHEETAH_ISA_AVX512 => Ok(Self::Avx512),
            _ => Err(Error::InvalidArgument),
        }
    }
}

impl fmt::Display for CpuIsa {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Correction mode for [`Plan::correct`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum CorrectMode {
    /// Repair corrupted and recover erased original shards only (parity shards remain read-only).
    DataOnly = ffi::CHEETAH_CORRECT_DATA_ONLY,
    /// Repair corrupted and recover erased original and recovery shards.
    All = ffi::CHEETAH_CORRECT_ALL,
    /// Detect and report unknown error indices without mutating any shard buffer.
    LocateOnly = ffi::CHEETAH_CORRECT_LOCATE_ONLY,
}

/// Plan creation options (`CheetahOptions`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Options {
    pub engine: Engine,
    pub num_threads: u32,
    pub cpu_isa: CpuIsa,
}

impl Default for Options {
    fn default() -> Self {
        // SAFETY: `cheetah_options_default` is a pure value-returning C function.
        let raw = unsafe { ffi::cheetah_options_default() };
        Self {
            engine: Engine::try_from(raw.engine).unwrap_or(Engine::Auto),
            num_threads: raw.num_threads,
            cpu_isa: CpuIsa::try_from(raw.cpu_isa).unwrap_or(CpuIsa::Auto),
        }
    }
}

impl Options {
    /// Construct default plan options (`Engine::Auto`, `num_threads = 1`, `CpuIsa::Auto`).
    pub fn new() -> Self {
        Self::default()
    }

    /// Select a Reed-Solomon engine policy.
    pub const fn with_engine(mut self, engine: Engine) -> Self {
        self.engine = engine;
        self
    }

    /// Configure worker thread count (`0` = auto-tuned, `1` = single-threaded, `>1` = explicit).
    pub const fn with_num_threads(mut self, num_threads: u32) -> Self {
        self.num_threads = num_threads;
        self
    }

    /// Override the hardware SIMD backend ISA.
    pub const fn with_cpu_isa(mut self, cpu_isa: CpuIsa) -> Self {
        self.cpu_isa = cpu_isa;
        self
    }

    fn to_raw(self) -> ffi::CheetahOptions {
        ffi::CheetahOptions {
            struct_size: size_of::<ffi::CheetahOptions>() as u32,
            engine: self.engine as u32,
            num_threads: self.num_threads,
            flags: 0,
            cpu_isa: self.cpu_isa as u32,
        }
    }
}

/// Result report returned by [`Plan::locate`] and [`Plan::correct`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ErrorReport {
    /// Sorted ascending corrupted shard indices in `[0, K + R)` (`[0..K)` original, `[K..K+R)` parity).
    pub error_indices: Vec<u32>,
    /// Total count of unknown corrupted shards detected (untruncated).
    pub num_errors: u32,
    /// Total count of known erased (`None`) shards observed.
    pub num_erasures: u32,
    /// `true` iff `num_errors` exceeded `max_locations` and `error_indices` was truncated.
    pub truncated: bool,
}

fn cstr_static(ptr: *const c_char) -> &'static str {
    if ptr.is_null() {
        return "";
    }
    // SAFETY: Cheetah's static string table functions return NUL-terminated static UTF-8/ASCII literals.
    unsafe { CStr::from_ptr(ptr) }.to_str().unwrap_or("")
}

/// Initialize Cheetah-RS runtime CPU feature detection (idempotent and thread-safe).
pub fn init() -> Result<(), Error> {
    // SAFETY: `cheetah_init` is thread-safe and idempotent.
    Error::from_code(unsafe { ffi::cheetah_init() })
}

/// Return `true` if Cheetah-RS can execute on the host CPU.
pub fn is_supported() -> bool {
    // SAFETY: Safe to call before or after `cheetah_init`.
    unsafe { ffi::cheetah_is_supported() != 0 }
}

/// Return the fastest SIMD/scalar backend supported on the host CPU (never `CpuIsa::Auto`).
pub fn detected_isa() -> CpuIsa {
    // SAFETY: Safe to call before or after `cheetah_init`.
    let raw = unsafe { ffi::cheetah_detected_isa() };
    CpuIsa::try_from(raw).unwrap_or(CpuIsa::Scalar)
}

/// Return the static human-readable name for a `CheetahResult` code.
pub fn result_string(code: i32) -> &'static str {
    // SAFETY: Returns a pointer to a static NUL-terminated ASCII literal.
    cstr_static(unsafe { ffi::cheetah_result_string(code) })
}

/// Return the static human-readable name for an [`Engine`].
pub fn engine_name(engine: Engine) -> &'static str {
    // SAFETY: Returns a pointer to a static NUL-terminated ASCII literal.
    cstr_static(unsafe { ffi::cheetah_engine_name(engine as u32) })
}

/// Return the static human-readable name for a [`CpuIsa`].
pub fn isa_name(isa: CpuIsa) -> &'static str {
    // SAFETY: Returns a pointer to a static NUL-terminated ASCII literal.
    cstr_static(unsafe { ffi::cheetah_isa_name(isa as u32) })
}

/// Probe and return all [`CpuIsa`] backends supported on this host and build, fastest first.
pub fn supported_isas() -> Result<Vec<CpuIsa>, Error> {
    init()?;
    const CANDIDATES: [CpuIsa; 7] = [
        CpuIsa::Avx512Gfni,
        CpuIsa::Avx2Gfni,
        CpuIsa::Avx512,
        CpuIsa::Avx2,
        CpuIsa::Ssse3,
        CpuIsa::Neon,
        CpuIsa::Scalar,
    ];
    let mut out = Vec::new();
    for isa in CANDIDATES {
        match Plan::create(4, 2, GRANULARITY, Options::new().with_cpu_isa(isa)) {
            Ok(_) => out.push(isa),
            Err(Error::PlatformUnsupported) => {}
            Err(e) => return Err(e),
        }
    }
    Ok(out)
}

/// 64-byte aligned heap buffer allocated via `cheetah_alloc_aligned` / `cheetah_free_aligned`.
pub struct AlignedBuf {
    ptr: *mut u8,
    len: usize,
}

// SAFETY: `AlignedBuf` uniquely owns its heap allocation with no interior mutability.
unsafe impl Send for AlignedBuf {}
// SAFETY: Shared references only expose immutable byte slices (`&[u8]`).
unsafe impl Sync for AlignedBuf {}

impl AlignedBuf {
    /// Allocate a zero-initialized 64-byte aligned buffer of `len` bytes.
    pub fn new(len: usize) -> Result<Self, Error> {
        if len > isize::MAX as usize {
            return Err(Error::InvalidSize);
        }
        if len == 0 {
            return Ok(Self {
                ptr: ptr::null_mut(),
                len: 0,
            });
        }
        // SAFETY: `cheetah_alloc_aligned` returns either NULL or a 64B-aligned heap block of `len` bytes.
        let raw = unsafe { ffi::cheetah_alloc_aligned(len) } as *mut u8;
        if raw.is_null() {
            return Err(Error::OutOfMemory);
        }
        if (raw as usize) % ALIGNMENT != 0 {
            // SAFETY: `raw` was returned by `cheetah_alloc_aligned`.
            unsafe { ffi::cheetah_free_aligned(raw as *mut c_void) };
            return Err(Error::BadAlignment);
        }
        // SAFETY: `raw` is valid for `len` writable bytes (and `len <= isize::MAX as usize`).
        unsafe { ptr::write_bytes(raw, 0, len) };
        Ok(Self { ptr: raw, len })
    }

    /// Alias of [`AlignedBuf::new`] for clarity.
    pub fn zeroed(len: usize) -> Result<Self, Error> {
        Self::new(len)
    }

    /// Allocate a 64-byte aligned buffer initialized from `src`.
    pub fn from_slice(src: &[u8]) -> Result<Self, Error> {
        if src.len() > isize::MAX as usize {
            return Err(Error::InvalidSize);
        }
        if src.is_empty() {
            return Ok(Self {
                ptr: ptr::null_mut(),
                len: 0,
            });
        }
        // SAFETY: Allocates `src.len()` aligned bytes.
        let raw = unsafe { ffi::cheetah_alloc_aligned(src.len()) } as *mut u8;
        if raw.is_null() {
            return Err(Error::OutOfMemory);
        }
        if (raw as usize) % ALIGNMENT != 0 {
            // SAFETY: `raw` was returned by `cheetah_alloc_aligned`.
            unsafe { ffi::cheetah_free_aligned(raw as *mut c_void) };
            return Err(Error::BadAlignment);
        }
        // SAFETY: `raw` is a fresh heap allocation disjoint from `src` and valid for `src.len()` bytes.
        unsafe { ptr::copy_nonoverlapping(src.as_ptr(), raw, src.len()) };
        Ok(Self {
            ptr: raw,
            len: src.len(),
        })
    }

    /// Fallible clone returning `Err(Error::OutOfMemory)` on allocation failure.
    pub fn try_clone(&self) -> Result<Self, Error> {
        Self::from_slice(self.as_slice())
    }

    /// Buffer length in bytes.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` iff `len() == 0`.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns `true` iff the buffer meets Cheetah's 64-byte alignment requirement.
    #[inline]
    pub fn is_aligned(&self) -> bool {
        self.len == 0 || (self.ptr as usize) % ALIGNMENT == 0
    }

    /// Borrow buffer contents as an immutable byte slice.
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            // SAFETY: `self.ptr` is non-null, initialized, and valid for `self.len` bytes.
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    /// Borrow buffer contents as a mutable byte slice.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.len == 0 {
            &mut []
        } else {
            // SAFETY: `&mut self` guarantees exclusive access to `self.ptr[..self.len]`.
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
        }
    }

    #[inline]
    fn as_mut_void_ptr(&mut self) -> *mut c_void {
        if self.len == 0 {
            ptr::null_mut()
        } else {
            self.ptr as *mut c_void
        }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` was allocated by `cheetah_alloc_aligned` and is freed exactly once.
            unsafe { ffi::cheetah_free_aligned(self.ptr as *mut c_void) };
            self.ptr = ptr::null_mut();
            self.len = 0;
        }
    }
}

impl Deref for AlignedBuf {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl DerefMut for AlignedBuf {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.as_mut_slice()
    }
}

impl AsRef<[u8]> for AlignedBuf {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl AsMut<[u8]> for AlignedBuf {
    #[inline]
    fn as_mut(&mut self) -> &mut [u8] {
        self.as_mut_slice()
    }
}

impl Clone for AlignedBuf {
    fn clone(&self) -> Self {
        self.try_clone().expect("AlignedBuf allocation failed")
    }
}

impl fmt::Debug for AlignedBuf {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AlignedBuf")
            .field("len", &self.len)
            .field("aligned64", &self.is_aligned())
            .finish()
    }
}

#[derive(Clone, Copy)]
struct ByteSpan {
    start: usize,
    end: usize, // inclusive last byte address
    writable: bool,
}

fn validate_shard_bytes(shard_bytes: usize) -> Result<(), Error> {
    if shard_bytes == 0 || (shard_bytes % GRANULARITY) != 0 || shard_bytes > (usize::MAX / 4) {
        return Err(Error::InvalidSize);
    }
    Ok(())
}

fn validate_shard_slice(slice: &[u8], shard_bytes: usize) -> Result<*const c_void, Error> {
    if slice.len() != shard_bytes {
        return Err(Error::InvalidSize);
    }
    let ptr = slice.as_ptr();
    if (ptr as usize) % ALIGNMENT != 0 {
        return Err(Error::BadAlignment);
    }
    Ok(ptr as *const c_void)
}

fn validate_shard_slice_mut(slice: &mut [u8], shard_bytes: usize) -> Result<*mut c_void, Error> {
    if slice.len() != shard_bytes {
        return Err(Error::InvalidSize);
    }
    let ptr = slice.as_mut_ptr();
    if (ptr as usize) % ALIGNMENT != 0 {
        return Err(Error::BadAlignment);
    }
    Ok(ptr as *mut c_void)
}

fn push_span(spans: &mut Vec<ByteSpan>, ptr: usize, len: usize, writable: bool) -> Result<(), Error> {
    if len == 0 || ptr == 0 {
        return Ok(());
    }
    let end = ptr
        .checked_add(len - 1)
        .ok_or(Error::InvalidArgument)?;
    spans.push(ByteSpan {
        start: ptr,
        end,
        writable,
    });
    Ok(())
}

/// Verify all writable spans are mutually non-overlapping and disjoint from every readable span.
/// Read-only spans are permitted to share backing storage (e.g., zero-page deduplication).
fn check_disjoint_spans(spans: &mut [ByteSpan]) -> Result<(), Error> {
    if spans.len() < 2 {
        return Ok(());
    }
    spans.sort_unstable_by(|a, b| {
        a.start
            .cmp(&b.start)
            .then_with(|| b.writable.cmp(&a.writable))
            .then_with(|| a.end.cmp(&b.end))
    });
    let mut max_any_end: usize = spans[0].end;
    let mut has_writable = spans[0].writable;
    let mut max_write_end: usize = if spans[0].writable { spans[0].end } else { 0 };

    for span in &spans[1..] {
        if span.writable {
            if span.start <= max_any_end {
                return Err(Error::InvalidArgument);
            }
            has_writable = true;
            max_write_end = span.end;
        } else if has_writable && span.start <= max_write_end {
            return Err(Error::InvalidArgument);
        }
        if span.end > max_any_end {
            max_any_end = span.end;
        }
    }
    Ok(())
}

/// Reusable, thread-safe Cheetah-RS codec plan (`CheetahPlan`).
///
/// A single `Plan` can be wrapped in `std::sync::Arc` and executed concurrently from
/// multiple threads as long as each thread supplies its own disjoint [`AlignedBuf`]
/// workspace and writable output buffers.
///
/// # Multi-Threaded Sharing Example
/// ```
/// use std::sync::Arc;
/// use std::thread;
/// use cheetah_rs::{AlignedBuf, Options, Plan};
///
/// let plan = Arc::new(Plan::create(6, 2, 128, Options::default())?);
/// let mut handles = Vec::new();
/// for tid in 0..2u8 {
///     let p = Arc::clone(&plan);
///     handles.push(thread::spawn(move || -> Result<(), cheetah_rs::Error> {
///         let mut ws = AlignedBuf::new(p.workspace_bytes(128))?;
///         let orig: Vec<AlignedBuf> = (0..6)
///             .map(|i| {
///                 let mut b = AlignedBuf::new(128).unwrap();
///                 b.as_mut_slice().fill(tid.wrapping_mul(19).wrapping_add(i as u8));
///                 b
///             })
///             .collect();
///         let mut parity: Vec<AlignedBuf> = (0..2)
///             .map(|_| AlignedBuf::new(128).unwrap())
///             .collect();
///         p.encode(128, &orig, &mut parity, &mut ws)?;
///         let mut vws = AlignedBuf::new(p.verify_workspace_bytes(128))?;
///         p.verify(128, &orig, &parity, &mut vws)
///     }));
/// }
/// for h in handles {
///     h.join().unwrap()?;
/// }
/// # Ok::<(), cheetah_rs::Error>(())
/// ```
pub struct Plan {
    raw: *mut ffi::CheetahPlan,
    k: u32,
    r: u32,
}

// SAFETY: `CheetahPlan` is heap-allocated and immutable except for an internal mutex
// guarding its worker pool; `include/cheetah.h` explicitly guarantees thread-safety across
// concurrent calls on a shared `const CheetahPlan*` with disjoint caller workspaces/outputs.
unsafe impl Send for Plan {}
unsafe impl Sync for Plan {}

impl Plan {
    /// Create a reusable plan for `(original_count, recovery_count, hint_shard_bytes)`
    /// with the given [`Options`]. Automatically initializes Cheetah if needed.
    pub fn create(
        original_count: u32,
        recovery_count: u32,
        hint_shard_bytes: usize,
        options: Options,
    ) -> Result<Self, Error> {
        init()?;
        validate_shard_bytes(hint_shard_bytes)?;
        let raw_opts = options.to_raw();
        let mut raw_plan = ptr::null_mut();
        // SAFETY: `raw_opts` and `raw_plan` are valid stack pointers for the duration of the call.
        let rc = unsafe {
            ffi::cheetah_plan_create(
                original_count,
                recovery_count,
                hint_shard_bytes,
                &raw_opts,
                &mut raw_plan,
            )
        };
        Error::from_code(rc)?;
        if raw_plan.is_null() {
            return Err(Error::InternalError);
        }
        Ok(Self {
            raw: raw_plan,
            k: original_count,
            r: recovery_count,
        })
    }

    /// Original data shard count (`K`).
    #[inline]
    pub fn original_count(&self) -> u32 {
        // SAFETY: `self.raw` is a live `CheetahPlan`.
        unsafe { ffi::cheetah_plan_original_count(self.raw) }
    }

    /// Recovery parity shard count (`R`).
    #[inline]
    pub fn recovery_count(&self) -> u32 {
        // SAFETY: `self.raw` is a live `CheetahPlan`.
        unsafe { ffi::cheetah_plan_recovery_count(self.raw) }
    }

    /// Resolved Reed-Solomon engine.
    pub fn engine(&self) -> Engine {
        // SAFETY: `self.raw` is a live `CheetahPlan`.
        let raw = unsafe { ffi::cheetah_plan_engine(self.raw) };
        Engine::try_from(raw).unwrap_or(Engine::Auto)
    }

    /// Resolved SIMD / scalar CPU ISA backend.
    pub fn isa(&self) -> CpuIsa {
        // SAFETY: `self.raw` is a live `CheetahPlan`.
        let raw = unsafe { ffi::cheetah_plan_isa(self.raw) };
        CpuIsa::try_from(raw).unwrap_or(CpuIsa::Scalar)
    }

    /// Detailed engine and finite-field description string.
    pub fn engine_detail(&self) -> &str {
        // SAFETY: `cheetah_plan_engine_detail` returns a NUL-terminated string valid at least for `&self`.
        let p = unsafe { ffi::cheetah_plan_engine_detail(self.raw) };
        if p.is_null() {
            ""
        } else {
            unsafe { CStr::from_ptr(p) }.to_str().unwrap_or("")
        }
    }

    /// Effective thread count configured on this plan.
    pub fn num_threads(&self) -> u32 {
        // SAFETY: `self.raw` is a live `CheetahPlan`.
        unsafe { ffi::cheetah_plan_num_threads(self.raw) }
    }

    /// Minimum workspace size in bytes required for [`Plan::encode`], [`Plan::decode`], and [`Plan::decode_all`].
    pub fn workspace_bytes(&self, shard_bytes: usize) -> usize {
        if validate_shard_bytes(shard_bytes).is_err() {
            return 0;
        }
        // SAFETY: `self.raw` is a live `CheetahPlan`.
        unsafe { ffi::cheetah_plan_workspace_bytes(self.raw, shard_bytes) }
    }

    /// Minimum workspace size in bytes required for [`Plan::verify`] (may be `0`, e.g. RAID-5 `R == 1`).
    pub fn verify_workspace_bytes(&self, shard_bytes: usize) -> usize {
        if validate_shard_bytes(shard_bytes).is_err() {
            return 0;
        }
        // SAFETY: `self.raw` is a live `CheetahPlan`.
        unsafe { ffi::cheetah_plan_verify_workspace_bytes(self.raw, shard_bytes) }
    }

    /// Minimum workspace size in bytes required for [`Plan::locate`] and [`Plan::correct`].
    pub fn correct_workspace_bytes(&self, shard_bytes: usize) -> usize {
        if validate_shard_bytes(shard_bytes).is_err() {
            return 0;
        }
        // SAFETY: `self.raw` is a live `CheetahPlan`.
        unsafe { ffi::cheetah_plan_correct_workspace_bytes(self.raw, shard_bytes) }
    }

    /// Systematic encode: compute `R` parity shards from `K` original data shards.
    pub fn encode<S: AsRef<[u8]>, D: AsMut<[u8]>>(
        &self,
        shard_bytes: usize,
        originals: &[S],
        recovery: &mut [D],
        workspace: &mut AlignedBuf,
    ) -> Result<(), Error> {
        validate_shard_bytes(shard_bytes)?;
        if originals.len() != self.k as usize || recovery.len() != self.r as usize {
            return Err(Error::InvalidCounts);
        }

        let mut spans = Vec::with_capacity(originals.len() + recovery.len() + 1);
        let mut orig_ptrs = Vec::with_capacity(originals.len());
        for s in originals {
            let ptr = validate_shard_slice(s.as_ref(), shard_bytes)?;
            push_span(&mut spans, ptr as usize, shard_bytes, false)?;
            orig_ptrs.push(ptr);
        }

        let mut rec_ptrs = Vec::with_capacity(recovery.len());
        for d in recovery.iter_mut() {
            let ptr = validate_shard_slice_mut(d.as_mut(), shard_bytes)?;
            push_span(&mut spans, ptr as usize, shard_bytes, true)?;
            rec_ptrs.push(ptr);
        }

        let ws_ptr = workspace.as_mut_void_ptr();
        push_span(&mut spans, ws_ptr as usize, workspace.len(), true)?;
        check_disjoint_spans(&mut spans)?;

        let rec_arg = if rec_ptrs.is_empty() {
            ptr::null()
        } else {
            rec_ptrs.as_ptr()
        };
        // SAFETY: All shard buffers and workspace are validated for length, 64B alignment,
        // non-overlap, and live for the entire synchronous C call.
        let rc = unsafe {
            ffi::cheetah_plan_encode(
                self.raw,
                shard_bytes,
                orig_ptrs.as_ptr(),
                rec_arg,
                ws_ptr,
                workspace.len(),
            )
        };
        Error::from_code(rc)
    }

    /// Systematic erasure decode recovering lost original data shards (`CHEETAH_DECODE_DATA_ONLY`).
    pub fn decode<S: AsRef<[u8]>, P: AsRef<[u8]>, D: AsMut<[u8]>>(
        &self,
        shard_bytes: usize,
        originals: &[Option<S>],
        recovery: &[Option<P>],
        recovered_original: &mut [Option<D>],
        workspace: &mut AlignedBuf,
    ) -> Result<(), Error> {
        let mut empty_rec_par: [Option<&mut [u8]>; 0] = [];
        self.decode_impl(
            shard_bytes,
            originals,
            recovery,
            recovered_original,
            &mut empty_rec_par,
            ffi::CHEETAH_DECODE_DATA_ONLY,
            workspace,
        )
    }

    /// Systematic erasure decode recovering both lost original shards and lost recovery shards
    /// (`CHEETAH_DECODE_ALL`).
    pub fn decode_all<S: AsRef<[u8]>, P: AsRef<[u8]>, DO: AsMut<[u8]>, DP: AsMut<[u8]>>(
        &self,
        shard_bytes: usize,
        originals: &[Option<S>],
        recovery: &[Option<P>],
        recovered_original: &mut [Option<DO>],
        recovered_recovery: &mut [Option<DP>],
        workspace: &mut AlignedBuf,
    ) -> Result<(), Error> {
        self.decode_impl(
            shard_bytes,
            originals,
            recovery,
            recovered_original,
            recovered_recovery,
            ffi::CHEETAH_DECODE_ALL,
            workspace,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_impl<S: AsRef<[u8]>, P: AsRef<[u8]>, DO: AsMut<[u8]>, DP: AsMut<[u8]>>(
        &self,
        shard_bytes: usize,
        originals: &[Option<S>],
        recovery: &[Option<P>],
        recovered_original: &mut [Option<DO>],
        recovered_recovery: &mut [Option<DP>],
        decode_flags: u32,
        workspace: &mut AlignedBuf,
    ) -> Result<(), Error> {
        validate_shard_bytes(shard_bytes)?;
        if originals.len() != self.k as usize
            || recovery.len() != self.r as usize
            || recovered_original.len() != self.k as usize
        {
            return Err(Error::InvalidCounts);
        }
        let recover_parity = (decode_flags & ffi::CHEETAH_DECODE_ALL) != 0;
        if recover_parity && recovered_recovery.len() != self.r as usize {
            return Err(Error::InvalidCounts);
        }

        let mut spans =
            Vec::with_capacity(originals.len() + recovery.len() + recovered_original.len() + 1);
        let mut orig_ptrs = vec![ptr::null(); originals.len()];
        let mut rec_orig_ptrs = vec![ptr::null_mut(); originals.len()];
        // Split slice borrows once via iter()/iter_mut() (Stacked Borrows safe for inline AsMut<[u8]>).
        for (i, (orig_slot, rec_slot)) in originals
            .iter()
            .zip(recovered_original.iter_mut())
            .enumerate()
        {
            if let Some(s) = orig_slot {
                let ptr = validate_shard_slice(s.as_ref(), shard_bytes)?;
                push_span(&mut spans, ptr as usize, shard_bytes, false)?;
                orig_ptrs[i] = ptr;
            } else if let Some(d) = rec_slot {
                let ptr = validate_shard_slice_mut(d.as_mut(), shard_bytes)?;
                push_span(&mut spans, ptr as usize, shard_bytes, true)?;
                rec_orig_ptrs[i] = ptr;
            }
        }

        let mut par_ptrs = vec![ptr::null(); recovery.len()];
        let mut rec_par_ptrs = if recover_parity {
            vec![ptr::null_mut(); recovery.len()]
        } else {
            Vec::new()
        };
        if recover_parity {
            for (j, (par_slot, rec_slot)) in recovery
                .iter()
                .zip(recovered_recovery.iter_mut())
                .enumerate()
            {
                if let Some(p) = par_slot {
                    let ptr = validate_shard_slice(p.as_ref(), shard_bytes)?;
                    push_span(&mut spans, ptr as usize, shard_bytes, false)?;
                    par_ptrs[j] = ptr;
                } else if let Some(d) = rec_slot {
                    let ptr = validate_shard_slice_mut(d.as_mut(), shard_bytes)?;
                    push_span(&mut spans, ptr as usize, shard_bytes, true)?;
                    rec_par_ptrs[j] = ptr;
                }
            }
        } else {
            for (j, par_slot) in recovery.iter().enumerate() {
                if let Some(p) = par_slot {
                    let ptr = validate_shard_slice(p.as_ref(), shard_bytes)?;
                    push_span(&mut spans, ptr as usize, shard_bytes, false)?;
                    par_ptrs[j] = ptr;
                }
            }
        }

        let ws_ptr = workspace.as_mut_void_ptr();
        push_span(&mut spans, ws_ptr as usize, workspace.len(), true)?;
        check_disjoint_spans(&mut spans)?;

        let par_arg = if par_ptrs.is_empty() {
            ptr::null()
        } else {
            par_ptrs.as_ptr()
        };
        let rec_par_arg = if !recover_parity || rec_par_ptrs.is_empty() {
            ptr::null()
        } else {
            rec_par_ptrs.as_ptr()
        };

        // SAFETY: All shard buffers and workspace are validated for length, 64B alignment,
        // non-overlap, and live for the entire synchronous C call.
        let rc = unsafe {
            ffi::cheetah_plan_decode_ex(
                self.raw,
                shard_bytes,
                orig_ptrs.as_ptr(),
                par_arg,
                rec_orig_ptrs.as_ptr(),
                rec_par_arg,
                decode_flags,
                ws_ptr,
                workspace.len(),
            )
        };
        Error::from_code(rc)
    }

    /// Fast fused intact-stripe parity verification.
    ///
    /// Returns `Ok(())` if all parity bytes match, or `Err(Error::DataCorrupted)` on mismatch.
    pub fn verify<S: AsRef<[u8]>, P: AsRef<[u8]>>(
        &self,
        shard_bytes: usize,
        originals: &[S],
        recovery: &[P],
        workspace: &mut AlignedBuf,
    ) -> Result<(), Error> {
        validate_shard_bytes(shard_bytes)?;
        if originals.len() != self.k as usize || recovery.len() != self.r as usize {
            return Err(Error::InvalidCounts);
        }

        let mut spans = Vec::with_capacity(originals.len() + recovery.len() + 1);
        let mut orig_ptrs = Vec::with_capacity(originals.len());
        for s in originals {
            let ptr = validate_shard_slice(s.as_ref(), shard_bytes)?;
            push_span(&mut spans, ptr as usize, shard_bytes, false)?;
            orig_ptrs.push(ptr);
        }

        let mut par_ptrs = Vec::with_capacity(recovery.len());
        for p in recovery {
            let ptr = validate_shard_slice(p.as_ref(), shard_bytes)?;
            push_span(&mut spans, ptr as usize, shard_bytes, false)?;
            par_ptrs.push(ptr);
        }

        let ws_ptr = workspace.as_mut_void_ptr();
        push_span(&mut spans, ws_ptr as usize, workspace.len(), true)?;
        check_disjoint_spans(&mut spans)?;

        let par_arg = if par_ptrs.is_empty() {
            ptr::null()
        } else {
            par_ptrs.as_ptr()
        };
        // SAFETY: All inputs are validated for length, alignment, and disjointness from workspace.
        let rc = unsafe {
            ffi::cheetah_plan_verify(
                self.raw,
                shard_bytes,
                orig_ptrs.as_ptr(),
                par_arg,
                ws_ptr,
                workspace.len(),
            )
        };
        Error::from_code(rc)
    }

    /// Pure read-only shard-level error location across intact or partially erased stripes.
    ///
    /// Never mutates any caller shard buffer. Detects up to `e` unknown corrupted shards
    /// alongside `s` `None` erasures whenever `2 * e + s <= R`.
    pub fn locate<S: AsRef<[u8]>, P: AsRef<[u8]>>(
        &self,
        shard_bytes: usize,
        originals: &[Option<S>],
        recovery: &[Option<P>],
        max_locations: u32,
        workspace: &mut AlignedBuf,
    ) -> Result<ErrorReport, Error> {
        validate_shard_bytes(shard_bytes)?;
        if originals.len() != self.k as usize || recovery.len() != self.r as usize {
            return Err(Error::InvalidCounts);
        }

        let mut spans = Vec::with_capacity(originals.len() + recovery.len() + 1);
        let mut orig_ptrs = vec![ptr::null(); originals.len()];
        for (i, slot) in originals.iter().enumerate() {
            if let Some(s) = slot {
                let ptr = validate_shard_slice(s.as_ref(), shard_bytes)?;
                push_span(&mut spans, ptr as usize, shard_bytes, false)?;
                orig_ptrs[i] = ptr;
            }
        }

        let mut par_ptrs = vec![ptr::null(); recovery.len()];
        for (j, slot) in recovery.iter().enumerate() {
            if let Some(p) = slot {
                let ptr = validate_shard_slice(p.as_ref(), shard_bytes)?;
                push_span(&mut spans, ptr as usize, shard_bytes, false)?;
                par_ptrs[j] = ptr;
            }
        }

        let ws_ptr = workspace.as_mut_void_ptr();
        push_span(&mut spans, ws_ptr as usize, workspace.len(), true)?;
        check_disjoint_spans(&mut spans)?;

        // Bound allocation to mathematical RS maximum `R / 2` so oversized `max_locations` cannot OOM.
        let alloc_cap = (max_locations.min(self.r / 2)) as usize;
        let mut indices = vec![0u32; alloc_cap];
        let mut report = ffi::CheetahErrorReport {
            struct_size: size_of::<ffi::CheetahErrorReport>() as u32,
            max_locations: alloc_cap as u32,
            error_indices: if alloc_cap > 0 {
                indices.as_mut_ptr()
            } else {
                ptr::null_mut()
            },
            num_errors: 0,
            num_erasures: 0,
            flags_out: 0,
        };

        let par_arg = if par_ptrs.is_empty() {
            ptr::null()
        } else {
            par_ptrs.as_ptr()
        };
        // SAFETY: All inputs, report, error_indices, and workspace are valid and disjoint.
        let rc = unsafe {
            ffi::cheetah_plan_locate(
                self.raw,
                shard_bytes,
                orig_ptrs.as_ptr(),
                par_arg,
                &mut report,
                ws_ptr,
                workspace.len(),
            )
        };
        Error::from_code(rc)?;
        let written = (report.num_errors as usize).min(alloc_cap);
        indices.truncate(written);
        Ok(ErrorReport {
            error_indices: indices,
            num_errors: report.num_errors,
            num_erasures: report.num_erasures,
            truncated: (report.flags_out & ffi::CHEETAH_REPORT_TRUNCATED) != 0,
        })
    }

    /// Atomic shard-level errors-and-erasures self-healing (`cheetah_plan_correct`).
    ///
    /// - Under [`CorrectMode::LocateOnly`], `recovered_original` and `recovered_recovery` may be
    ///   empty slices (`&mut []`) and zero caller buffers are mutated.
    /// - Under [`CorrectMode::DataOnly`], `recovered_recovery` may be empty (`&mut []`) and
    ///   surviving parity shards remain read-only.
    /// - Under [`CorrectMode::All`], both corrupted surviving shards and erased shards (data and
    ///   parity) are repaired/recovered atomically. If `Err(Error::Uncorrectable)` or any other
    ///   error is returned, zero bytes are written to any shard or recovery buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn correct<O: AsMut<[u8]>, P: AsMut<[u8]>, RO: AsMut<[u8]>, RP: AsMut<[u8]>>(
        &self,
        shard_bytes: usize,
        originals: &mut [Option<O>],
        recovery: &mut [Option<P>],
        recovered_original: &mut [Option<RO>],
        recovered_recovery: &mut [Option<RP>],
        mode: CorrectMode,
        max_locations: u32,
        workspace: &mut AlignedBuf,
    ) -> Result<ErrorReport, Error> {
        validate_shard_bytes(shard_bytes)?;
        if originals.len() != self.k as usize || recovery.len() != self.r as usize {
            return Err(Error::InvalidCounts);
        }
        let locate_only = mode == CorrectMode::LocateOnly;
        let correct_all = mode == CorrectMode::All;

        if !locate_only && recovered_original.len() != self.k as usize {
            return Err(Error::InvalidCounts);
        }
        if correct_all && recovered_recovery.len() != self.r as usize {
            return Err(Error::InvalidCounts);
        }

        let mut spans = Vec::with_capacity(
            originals.len() + recovery.len() + recovered_original.len() + recovered_recovery.len() + 1,
        );

        let mut orig_ptrs = vec![ptr::null_mut(); originals.len()];
        let mut rec_orig_ptrs = if !locate_only {
            vec![ptr::null_mut(); originals.len()]
        } else {
            Vec::new()
        };
        // Split slice borrows once via iter_mut() (Stacked Borrows safe for inline AsMut<[u8]>).
        if !locate_only {
            for (i, (orig_slot, rec_slot)) in originals
                .iter_mut()
                .zip(recovered_original.iter_mut())
                .enumerate()
            {
                if let Some(o) = orig_slot {
                    let ptr = validate_shard_slice_mut(o.as_mut(), shard_bytes)?;
                    push_span(&mut spans, ptr as usize, shard_bytes, true)?;
                    orig_ptrs[i] = ptr;
                } else if let Some(d) = rec_slot {
                    let ptr = validate_shard_slice_mut(d.as_mut(), shard_bytes)?;
                    push_span(&mut spans, ptr as usize, shard_bytes, true)?;
                    rec_orig_ptrs[i] = ptr;
                }
            }
        } else {
            for (i, orig_slot) in originals.iter_mut().enumerate() {
                if let Some(o) = orig_slot {
                    let ptr = validate_shard_slice_mut(o.as_mut(), shard_bytes)?;
                    push_span(&mut spans, ptr as usize, shard_bytes, false)?;
                    orig_ptrs[i] = ptr;
                }
            }
        }

        let mut par_ptrs = vec![ptr::null_mut(); recovery.len()];
        let mut rec_par_ptrs = if correct_all {
            vec![ptr::null_mut(); recovery.len()]
        } else {
            Vec::new()
        };
        if correct_all {
            for (j, (par_slot, rec_slot)) in recovery
                .iter_mut()
                .zip(recovered_recovery.iter_mut())
                .enumerate()
            {
                if let Some(p) = par_slot {
                    let ptr = validate_shard_slice_mut(p.as_mut(), shard_bytes)?;
                    push_span(&mut spans, ptr as usize, shard_bytes, true)?;
                    par_ptrs[j] = ptr;
                } else if let Some(d) = rec_slot {
                    let ptr = validate_shard_slice_mut(d.as_mut(), shard_bytes)?;
                    push_span(&mut spans, ptr as usize, shard_bytes, true)?;
                    rec_par_ptrs[j] = ptr;
                }
            }
        } else {
            for (j, par_slot) in recovery.iter_mut().enumerate() {
                if let Some(p) = par_slot {
                    let ptr = validate_shard_slice_mut(p.as_mut(), shard_bytes)?;
                    push_span(&mut spans, ptr as usize, shard_bytes, false)?;
                    par_ptrs[j] = ptr;
                }
            }
        }

        let ws_ptr = workspace.as_mut_void_ptr();
        push_span(&mut spans, ws_ptr as usize, workspace.len(), true)?;
        check_disjoint_spans(&mut spans)?;

        let alloc_cap = (max_locations.min(self.r / 2)) as usize;
        let mut indices = vec![0u32; alloc_cap];
        let mut report = ffi::CheetahErrorReport {
            struct_size: size_of::<ffi::CheetahErrorReport>() as u32,
            max_locations: alloc_cap as u32,
            error_indices: if alloc_cap > 0 {
                indices.as_mut_ptr()
            } else {
                ptr::null_mut()
            },
            num_errors: 0,
            num_erasures: 0,
            flags_out: 0,
        };

        let par_arg = if par_ptrs.is_empty() {
            ptr::null()
        } else {
            par_ptrs.as_ptr()
        };
        let rec_orig_arg = if locate_only || rec_orig_ptrs.is_empty() {
            ptr::null()
        } else {
            rec_orig_ptrs.as_ptr()
        };
        let rec_par_arg = if !correct_all || rec_par_ptrs.is_empty() {
            ptr::null()
        } else {
            rec_par_ptrs.as_ptr()
        };

        // SAFETY: All shard buffers, destination buffers, report, error_indices, and workspace
        // are validated for length, alignment, and disjointness, and remain live during the call.
        let rc = unsafe {
            ffi::cheetah_plan_correct(
                self.raw,
                shard_bytes,
                orig_ptrs.as_ptr(),
                par_arg,
                rec_orig_arg,
                rec_par_arg,
                mode as u32,
                &mut report,
                ws_ptr,
                workspace.len(),
            )
        };
        Error::from_code(rc)?;
        let written = (report.num_errors as usize).min(alloc_cap);
        indices.truncate(written);
        Ok(ErrorReport {
            error_indices: indices,
            num_errors: report.num_errors,
            num_erasures: report.num_erasures,
            truncated: (report.flags_out & ffi::CHEETAH_REPORT_TRUNCATED) != 0,
        })
    }
}

impl Drop for Plan {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: `self.raw` was created by `cheetah_plan_create` and is destroyed once.
            unsafe { ffi::cheetah_plan_destroy(self.raw) };
            self.raw = ptr::null_mut();
        }
    }
}

impl fmt::Debug for Plan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Plan")
            .field("k", &self.k)
            .field("r", &self.r)
            .field("engine", &self.engine())
            .field("isa", &self.isa())
            .field("num_threads", &self.num_threads())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::MaybeUninit;
    use std::sync::Arc;
    use std::thread;

    fn hex_decode(s: &str) -> Vec<u8> {
        assert_eq!(s.len() % 2, 0);
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect()
    }

    fn hex_encode(bytes: &[u8]) -> String {
        use std::fmt::Write;
        let mut out = String::with_capacity(bytes.len() * 2);
        for &b in bytes {
            let _ = write!(&mut out, "{:02x}", b);
        }
        out
    }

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
        let mut padded = data.to_vec();
        padded.push(0x80);
        while (padded.len() % 64) != 56 {
            padded.push(0);
        }
        padded.extend_from_slice(&bit_len.to_be_bytes());
        for chunk in padded.chunks_exact(64) {
            let mut w = [0u32; 64];
            for i in 0..16 {
                w[i] = u32::from_be_bytes([
                    chunk[4 * i],
                    chunk[4 * i + 1],
                    chunk[4 * i + 2],
                    chunk[4 * i + 3],
                ]);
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
            let delta = [a, b, c, d, e, f, g, hh];
            for i in 0..8 {
                h[i] = h[i].wrapping_add(delta[i]);
            }
        }
        let mut out = String::with_capacity(64);
        for word in h {
            use std::fmt::Write;
            let _ = write!(&mut out, "{:08x}", word);
        }
        out
    }

    fn extract_json_str<'a>(obj: &'a str, key: &str) -> Option<&'a str> {
        let pat = format!("\"{}\":", key);
        let idx = obj.find(&pat)?;
        let rest = obj[idx + pat.len()..].trim_start();
        let rest = rest.strip_prefix('"')?;
        let end = rest.find('"')?;
        Some(&rest[..end])
    }

    fn extract_json_u64(obj: &str, key: &str) -> Option<u64> {
        let pat = format!("\"{}\":", key);
        let idx = obj.find(&pat)?;
        let rest = obj[idx + pat.len()..].trim_start();
        let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
        digits.parse().ok()
    }

    fn engine_from_name(name: &str) -> Engine {
        match name {
            "AUTO" => Engine::Auto,
            "DIRECT" => Engine::Direct,
            "GF256_LCH" => Engine::Gf256Lch,
            "TOWER_LCH" | "TOWER_LCH_GF65536" => Engine::TowerLch,
            other => panic!("unknown engine name: {}", other),
        }
    }

    #[test]
    fn test_abi_layout_and_isa_constants() {
        assert!(is_supported());
        init().unwrap();
        assert_eq!(unsafe { ffi::cheetah_alignment() }, ALIGNMENT);
        assert_eq!(unsafe { ffi::cheetah_granularity() }, GRANULARITY);

        // Verify exact C ABI field offsets (MSRV 1.75 safe: uses ptr::addr_of! on MaybeUninit).
        let opts = MaybeUninit::<ffi::CheetahOptions>::uninit();
        let base = opts.as_ptr() as usize;
        assert_eq!(
            unsafe { ptr::addr_of!((*opts.as_ptr()).struct_size) as usize } - base,
            0
        );
        assert_eq!(
            unsafe { ptr::addr_of!((*opts.as_ptr()).engine) as usize } - base,
            4
        );
        assert_eq!(
            unsafe { ptr::addr_of!((*opts.as_ptr()).num_threads) as usize } - base,
            8
        );
        assert_eq!(
            unsafe { ptr::addr_of!((*opts.as_ptr()).flags) as usize } - base,
            12
        );
        assert_eq!(
            unsafe { ptr::addr_of!((*opts.as_ptr()).cpu_isa) as usize } - base,
            16
        );

        assert_eq!(CpuIsa::Avx512 as u32, 7);
        assert_eq!(CpuIsa::try_from(7).unwrap(), CpuIsa::Avx512);
        assert_eq!(isa_name(CpuIsa::Avx512), "AVX512");
        assert_eq!(isa_name(CpuIsa::Avx512Gfni), "AVX512_GFNI");
        assert_eq!(isa_name(CpuIsa::Scalar), "SCALAR");
        assert_eq!(engine_name(Engine::TowerLch), "TOWER_LCH_GF65536");

        let isas = supported_isas().unwrap();
        assert!(isas.contains(&CpuIsa::Scalar));
        assert!(isas.contains(&detected_isa()));
    }

    #[test]
    fn test_aligned_buf_and_zero_len() {
        let empty = AlignedBuf::new(0).unwrap();
        assert!(empty.is_empty());
        assert_eq!(empty.len(), 0);
        assert!(empty.is_aligned());
        assert_eq!(empty.as_slice(), &[]);

        let src = vec![0x5Au8; 192];
        let buf = AlignedBuf::from_slice(&src).unwrap();
        assert_eq!(buf.len(), 192);
        assert!(buf.is_aligned());
        assert_eq!(buf.as_slice(), src.as_slice());

        let cloned = buf.try_clone().unwrap();
        assert_eq!(cloned.as_slice(), buf.as_slice());

        // P1-3: len > isize::MAX as usize must be rejected cleanly before allocation.
        assert_eq!(AlignedBuf::new((isize::MAX as usize) + 1).unwrap_err(), Error::InvalidSize);
        assert_eq!(AlignedBuf::new(usize::MAX).unwrap_err(), Error::InvalidSize);
    }

    #[test]
    fn test_inline_aligned_shard_stacked_borrows_safety() {
        // P1-4: Safe inline #[repr(align(64))] shard type without heap indirection.
        #[repr(align(64))]
        #[derive(Clone)]
        struct InlineShard([u8; 64]);

        impl AsRef<[u8]> for InlineShard {
            fn as_ref(&self) -> &[u8] {
                &self.0
            }
        }
        impl AsMut<[u8]> for InlineShard {
            fn as_mut(&mut self) -> &mut [u8] {
                &mut self.0
            }
        }

        let k = 6u32;
        let r = 4u32;
        let sb = 64usize;
        let plan = Plan::create(k, r, sb, Options::new()).unwrap();
        let ws_need = plan
            .workspace_bytes(sb)
            .max(plan.verify_workspace_bytes(sb))
            .max(plan.correct_workspace_bytes(sb));
        let mut ws = AlignedBuf::new(ws_need).unwrap();

        let orig: Vec<InlineShard> = (0..k)
            .map(|i| {
                let mut arr = [0u8; 64];
                for (j, b) in arr.iter_mut().enumerate() {
                    *b = ((i as usize * 37 + j * 13 + 9) & 0xFF) as u8;
                }
                InlineShard(arr)
            })
            .collect();
        let mut par: Vec<InlineShard> = (0..r).map(|_| InlineShard([0u8; 64])).collect();

        plan.encode(sb, &orig, &mut par, &mut ws).unwrap();
        plan.verify(sb, &orig, &par, &mut ws).unwrap();

        // DecodeAll directly into inline Option<InlineShard> slots.
        let mut dec_o: Vec<Option<InlineShard>> = orig.iter().cloned().map(Some).collect();
        let mut dec_p: Vec<Option<InlineShard>> = par.iter().cloned().map(Some).collect();
        dec_o[0] = None;
        dec_o[5] = None;
        dec_p[1] = None;
        let mut rec_o: Vec<Option<InlineShard>> = vec![None; k as usize];
        let mut rec_p: Vec<Option<InlineShard>> = vec![None; r as usize];
        rec_o[0] = Some(InlineShard([0u8; 64]));
        rec_o[5] = Some(InlineShard([0u8; 64]));
        rec_p[1] = Some(InlineShard([0u8; 64]));

        plan.decode_all(sb, &dec_o, &dec_p, &mut rec_o, &mut rec_p, &mut ws)
            .unwrap();
        assert_eq!(rec_o[0].as_ref().unwrap().0, orig[0].0);
        assert_eq!(rec_o[5].as_ref().unwrap().0, orig[5].0);
        assert_eq!(rec_p[1].as_ref().unwrap().0, par[1].0);

        // Correct (1 error + 2 erasures: 2*1 + 2 = 4 <= R) directly on inline Option<InlineShard> slices.
        let mut cor_o: Vec<Option<InlineShard>> = orig.iter().cloned().map(Some).collect();
        let mut cor_p: Vec<Option<InlineShard>> = par.iter().cloned().map(Some).collect();
        cor_o[2].as_mut().unwrap().0[11] ^= 0xA5;
        cor_o[0] = None;
        cor_p[0] = None;
        let mut out_o: Vec<Option<InlineShard>> = vec![None; k as usize];
        let mut out_p: Vec<Option<InlineShard>> = vec![None; r as usize];
        out_o[0] = Some(InlineShard([0u8; 64]));
        out_p[0] = Some(InlineShard([0u8; 64]));

        let rep = plan
            .correct(
                sb,
                &mut cor_o,
                &mut cor_p,
                &mut out_o,
                &mut out_p,
                CorrectMode::All,
                r,
                &mut ws,
            )
            .unwrap();
        assert_eq!(rep.num_errors, 1);
        assert_eq!(rep.num_erasures, 2);
        assert_eq!(rep.error_indices, vec![2]);
        assert_eq!(cor_o[2].as_ref().unwrap().0, orig[2].0);
        assert_eq!(out_o[0].as_ref().unwrap().0, orig[0].0);
        assert_eq!(out_p[0].as_ref().unwrap().0, par[0].0);
    }

    #[test]
    fn test_encode_verify_decode_all_and_edge_counts() {
        let k = 12u32;
        let r = 4u32;
        let shard_bytes = 512usize;
        let plan = Plan::create(k, r, shard_bytes, Options::new()).unwrap();
        assert_eq!(plan.original_count(), k);
        assert_eq!(plan.recovery_count(), r);
        assert!(!plan.engine_detail().is_empty());

        let mut ws = AlignedBuf::new(plan.workspace_bytes(shard_bytes)).unwrap();
        let mut vws = AlignedBuf::new(plan.verify_workspace_bytes(shard_bytes)).unwrap();

        let orig: Vec<AlignedBuf> = (0..k)
            .map(|i| {
                let mut b = AlignedBuf::new(shard_bytes).unwrap();
                for (j, byte) in b.as_mut_slice().iter_mut().enumerate() {
                    *byte = ((i as usize * 41 + j * 19 + 11) & 0xFF) as u8;
                }
                b
            })
            .collect();
        let mut parity: Vec<AlignedBuf> = (0..r)
            .map(|_| AlignedBuf::new(shard_bytes).unwrap())
            .collect();

        plan.encode(shard_bytes, &orig, &mut parity, &mut ws).unwrap();
        plan.verify(shard_bytes, &orig, &parity, &mut vws).unwrap();

        // Erase 2 data shards + 2 parity shards and recover ALL via decode_all.
        let mut partial_orig: Vec<Option<&[u8]>> = orig.iter().map(|b| Some(b.as_slice())).collect();
        let mut partial_par: Vec<Option<&[u8]>> = parity.iter().map(|b| Some(b.as_slice())).collect();
        partial_orig[0] = None;
        partial_orig[11] = None;
        partial_par[1] = None;
        partial_par[3] = None;

        let mut rd0 = AlignedBuf::new(shard_bytes).unwrap();
        let mut rd11 = AlignedBuf::new(shard_bytes).unwrap();
        let mut rp1 = AlignedBuf::new(shard_bytes).unwrap();
        let mut rp3 = AlignedBuf::new(shard_bytes).unwrap();

        let mut rec_orig: Vec<Option<&mut [u8]>> = (0..k).map(|_| None).collect();
        rec_orig[0] = Some(rd0.as_mut_slice());
        rec_orig[11] = Some(rd11.as_mut_slice());
        let mut rec_par: Vec<Option<&mut [u8]>> = (0..r).map(|_| None).collect();
        rec_par[1] = Some(rp1.as_mut_slice());
        rec_par[3] = Some(rp3.as_mut_slice());

        plan.decode_all(
            shard_bytes,
            &partial_orig,
            &partial_par,
            &mut rec_orig,
            &mut rec_par,
            &mut ws,
        )
        .unwrap();
        assert_eq!(rd0.as_slice(), orig[0].as_slice());
        assert_eq!(rd11.as_slice(), orig[11].as_slice());
        assert_eq!(rp1.as_slice(), parity[1].as_slice());
        assert_eq!(rp3.as_slice(), parity[3].as_slice());

        // R == 1 RAID-5 zero-byte verify workspace must succeed with empty AlignedBuf.
        let raid5 = Plan::create(4, 1, 128, Options::new().with_engine(Engine::Direct)).unwrap();
        let mut r5_ws = AlignedBuf::new(raid5.workspace_bytes(128)).unwrap();
        let mut r5_vws = AlignedBuf::new(raid5.verify_workspace_bytes(128)).unwrap();
        let r5_orig: Vec<AlignedBuf> = (0..4).map(|_| AlignedBuf::from_slice(&[0x33; 128]).unwrap()).collect();
        let mut r5_par = vec![AlignedBuf::new(128).unwrap()];
        raid5.encode(128, &r5_orig, &mut r5_par, &mut r5_ws).unwrap();
        raid5.verify(128, &r5_orig, &r5_par, &mut r5_vws).unwrap();

        // R == 0 degenerate plan.
        let r0 = Plan::create(4, 0, 128, Options::new()).unwrap();
        let mut r0_ws = AlignedBuf::new(r0.workspace_bytes(128)).unwrap();
        let mut empty_par: Vec<AlignedBuf> = Vec::new();
        r0.encode(128, &r5_orig, &mut empty_par, &mut r0_ws).unwrap();
        assert_eq!(
            r0.verify(128, &r5_orig, &empty_par, &mut r0_ws),
            Err(Error::Unsupported)
        );

        // Read-only zero-page deduplication: all K original inputs may alias the same &[u8].
        let zero_page = AlignedBuf::new(shard_bytes).unwrap();
        let dedup_orig: Vec<&[u8]> = vec![zero_page.as_slice(); k as usize];
        let mut dedup_par: Vec<AlignedBuf> = (0..r)
            .map(|_| AlignedBuf::from_slice(&vec![0xFFu8; shard_bytes]).unwrap())
            .collect();
        plan.encode(shard_bytes, &dedup_orig, &mut dedup_par, &mut ws)
            .unwrap();
        for p in &dedup_par {
            assert!(p.as_slice().iter().all(|&b| b == 0));
        }
    }

    #[test]
    fn test_locate_correct_and_uncorrectable_atomicity() {
        let k = 16u32;
        let r = 6u32;
        let shard_bytes = 1024usize;
        let plan = Plan::create(k, r, shard_bytes, Options::new()).unwrap();

        let ws_need = plan
            .workspace_bytes(shard_bytes)
            .max(plan.verify_workspace_bytes(shard_bytes))
            .max(plan.correct_workspace_bytes(shard_bytes));
        let mut ws = AlignedBuf::new(ws_need).unwrap();

        let mut orig: Vec<AlignedBuf> = (0..k)
            .map(|i| {
                let mut b = AlignedBuf::new(shard_bytes).unwrap();
                for (j, byte) in b.as_mut_slice().iter_mut().enumerate() {
                    *byte = ((i as usize * 37 + j * 13 + 7) & 0xFF) as u8;
                }
                b
            })
            .collect();
        let mut parity: Vec<AlignedBuf> = (0..r)
            .map(|_| AlignedBuf::new(shard_bytes).unwrap())
            .collect();
        plan.encode(shard_bytes, &orig, &mut parity, &mut ws).unwrap();

        let orig_ref: Vec<Vec<u8>> = orig.iter().map(|b| b.as_slice().to_vec()).collect();
        let par_ref: Vec<Vec<u8>> = parity.iter().map(|b| b.as_slice().to_vec()).collect();

        // Corrupt orig[2] and parity[1], erase orig[0] and parity[0]: 2*2 + 2 = 6 <= R.
        orig[2].as_mut_slice()[100] ^= 0xA5;
        parity[1].as_mut_slice()[512] ^= 0x5A;

        assert_eq!(
            plan.verify(shard_bytes, &orig, &parity, &mut ws),
            Err(Error::DataCorrupted)
        );

        let mut loc_orig: Vec<Option<&[u8]>> = orig.iter().map(|b| Some(b.as_slice())).collect();
        let mut loc_par: Vec<Option<&[u8]>> = parity.iter().map(|b| Some(b.as_slice())).collect();
        loc_orig[0] = None;
        loc_par[0] = None;

        // Oversized max_locations = u32::MAX must succeed without OOM.
        let rep = plan
            .locate(shard_bytes, &loc_orig, &loc_par, u32::MAX, &mut ws)
            .unwrap();
        assert_eq!(rep.num_errors, 2);
        assert_eq!(rep.num_erasures, 2);
        assert!(!rep.truncated);
        assert_eq!(rep.error_indices, vec![2, k + 1]);

        // Truncated max_locations = 1.
        let rep_trunc = plan
            .locate(shard_bytes, &loc_orig, &loc_par, 1, &mut ws)
            .unwrap();
        assert_eq!(rep_trunc.num_errors, 2);
        assert_eq!(rep_trunc.num_erasures, 2);
        assert!(rep_trunc.truncated);
        assert_eq!(rep_trunc.error_indices, vec![2]);

        // Uncorrectable: add a 3rd error (2*3 + 2 = 8 > 6) -> zero mutations!
        let mut orig_uncorr = orig.clone();
        orig_uncorr[4].as_mut_slice()[64] ^= 0x3C;
        let orig_uncorr_snap: Vec<Vec<u8>> = orig_uncorr.iter().map(|b| b.as_slice().to_vec()).collect();
        let mut rec_d0_sentinel = AlignedBuf::from_slice(&vec![0xEEu8; shard_bytes]).unwrap();
        let mut rec_p0_sentinel = AlignedBuf::from_slice(&vec![0xDDu8; shard_bytes]).unwrap();
        {
            let mut m_orig: Vec<Option<&mut [u8]>> = orig_uncorr
                .iter_mut()
                .map(|b| Some(b.as_mut_slice()))
                .collect();
            let mut m_par: Vec<Option<&mut [u8]>> = parity
                .iter_mut()
                .map(|b| Some(b.as_mut_slice()))
                .collect();
            m_orig[0] = None;
            m_par[0] = None;
            let mut out_o: Vec<Option<&mut [u8]>> = (0..k).map(|_| None).collect();
            let mut out_p: Vec<Option<&mut [u8]>> = (0..r).map(|_| None).collect();
            out_o[0] = Some(rec_d0_sentinel.as_mut_slice());
            out_p[0] = Some(rec_p0_sentinel.as_mut_slice());

            let res = plan.correct(
                shard_bytes,
                &mut m_orig,
                &mut m_par,
                &mut out_o,
                &mut out_p,
                CorrectMode::All,
                r,
                &mut ws,
            );
            assert_eq!(res, Err(Error::Uncorrectable));
        }
        // Verify strict Verify-Then-Commit zero mutation!
        for i in 0..k as usize {
            assert_eq!(orig_uncorr[i].as_slice(), orig_uncorr_snap[i].as_slice());
        }
        assert!(rec_d0_sentinel.as_slice().iter().all(|&b| b == 0xEE));
        assert!(rec_p0_sentinel.as_slice().iter().all(|&b| b == 0xDD));

        // Verify CorrectMode::LocateOnly never mutates and accepts empty recovery slices.
        {
            let mut orig_loc = orig.clone();
            let mut par_loc = parity.clone();
            let mut m_orig: Vec<Option<&mut [u8]>> =
                orig_loc.iter_mut().map(|b| Some(b.as_mut_slice())).collect();
            let mut m_par: Vec<Option<&mut [u8]>> =
                par_loc.iter_mut().map(|b| Some(b.as_mut_slice())).collect();
            m_orig[0] = None;
            m_par[0] = None;
            let mut empty_o: [Option<&mut [u8]>; 0] = [];
            let mut empty_p: [Option<&mut [u8]>; 0] = [];
            let lrep = plan
                .correct(
                    shard_bytes,
                    &mut m_orig,
                    &mut m_par,
                    &mut empty_o,
                    &mut empty_p,
                    CorrectMode::LocateOnly,
                    r,
                    &mut ws,
                )
                .unwrap();
            assert_eq!(lrep.num_errors, 2);
            assert_eq!(lrep.num_erasures, 2);
            assert_eq!(lrep.error_indices, vec![2, k + 1]);
            assert_eq!(orig_loc[2].as_slice(), orig[2].as_slice());
            assert_eq!(par_loc[1].as_slice(), parity[1].as_slice());
        }

        // Verify CorrectMode::DataOnly repairs data shards while leaving corrupted parity read-only.
        {
            let mut orig_do = orig.clone();
            let mut par_do = parity.clone();
            let par1_corrupt = par_do[1].as_slice().to_vec();
            let mut rec_d0_do = AlignedBuf::new(shard_bytes).unwrap();
            {
                let mut m_orig: Vec<Option<&mut [u8]>> =
                    orig_do.iter_mut().map(|b| Some(b.as_mut_slice())).collect();
                let mut m_par: Vec<Option<&mut [u8]>> =
                    par_do.iter_mut().map(|b| Some(b.as_mut_slice())).collect();
                m_orig[0] = None;
                m_par[0] = None;
                let mut out_o: Vec<Option<&mut [u8]>> = (0..k).map(|_| None).collect();
                out_o[0] = Some(rec_d0_do.as_mut_slice());
                let mut empty_p: [Option<&mut [u8]>; 0] = [];
                let drep = plan
                    .correct(
                        shard_bytes,
                        &mut m_orig,
                        &mut m_par,
                        &mut out_o,
                        &mut empty_p,
                        CorrectMode::DataOnly,
                        r,
                        &mut ws,
                    )
                    .unwrap();
                assert_eq!(drep.num_errors, 2);
                assert_eq!(drep.num_erasures, 2);
            }
            assert_eq!(rec_d0_do.as_slice(), orig_ref[0].as_slice());
            assert_eq!(orig_do[2].as_slice(), orig_ref[2].as_slice());
            assert_eq!(par_do[1].as_slice(), par1_corrupt.as_slice());
        }

        // Now perform full atomic CorrectMode::All on the 2-error + 2-erasure stripe.
        let mut rec_d0 = AlignedBuf::new(shard_bytes).unwrap();
        let mut rec_p0 = AlignedBuf::new(shard_bytes).unwrap();
        {
            let mut m_orig: Vec<Option<&mut [u8]>> =
                orig.iter_mut().map(|b| Some(b.as_mut_slice())).collect();
            let mut m_par: Vec<Option<&mut [u8]>> =
                parity.iter_mut().map(|b| Some(b.as_mut_slice())).collect();
            m_orig[0] = None;
            m_par[0] = None;
            let mut out_o: Vec<Option<&mut [u8]>> = (0..k).map(|_| None).collect();
            let mut out_p: Vec<Option<&mut [u8]>> = (0..r).map(|_| None).collect();
            out_o[0] = Some(rec_d0.as_mut_slice());
            out_p[0] = Some(rec_p0.as_mut_slice());

            let crep = plan
                .correct(
                    shard_bytes,
                    &mut m_orig,
                    &mut m_par,
                    &mut out_o,
                    &mut out_p,
                    CorrectMode::All,
                    r,
                    &mut ws,
                )
                .unwrap();
            assert_eq!(crep.num_errors, 2);
            assert_eq!(crep.num_erasures, 2);
            assert_eq!(crep.error_indices, vec![2, k + 1]);
        }
        assert_eq!(rec_d0.as_slice(), orig_ref[0].as_slice());
        assert_eq!(rec_p0.as_slice(), par_ref[0].as_slice());
        assert_eq!(orig[2].as_slice(), orig_ref[2].as_slice());
        assert_eq!(parity[1].as_slice(), par_ref[1].as_slice());
    }

    #[test]
    fn test_send_sync_concurrent_shared_plan() {
        let k = 10u32;
        let r = 4u32;
        let shard_bytes = 512usize;
        let plan = Arc::new(
            Plan::create(k, r, shard_bytes, Options::new().with_num_threads(2)).unwrap(),
        );

        let mut handles = Vec::new();
        for tid in 0..4u8 {
            let p = Arc::clone(&plan);
            handles.push(thread::spawn(move || {
                let ws_need = p
                    .workspace_bytes(shard_bytes)
                    .max(p.verify_workspace_bytes(shard_bytes));
                let mut ws = AlignedBuf::new(ws_need).unwrap();
                for iter in 0..8u8 {
                    let orig: Vec<AlignedBuf> = (0..k)
                        .map(|i| {
                            let mut b = AlignedBuf::new(shard_bytes).unwrap();
                            for (j, byte) in b.as_mut_slice().iter_mut().enumerate() {
                                *byte = ((tid as usize * 53 + iter as usize * 29 + i as usize * 17 + j) & 0xFF) as u8;
                            }
                            b
                        })
                        .collect();
                    let mut parity: Vec<AlignedBuf> = (0..r)
                        .map(|_| AlignedBuf::new(shard_bytes).unwrap())
                        .collect();
                    p.encode(shard_bytes, &orig, &mut parity, &mut ws).unwrap();
                    p.verify(shard_bytes, &orig, &parity, &mut ws).unwrap();
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    }

    #[test]
    fn test_validation_error_paths() {
        assert_eq!(
            Plan::create(4, 2, 63, Options::new()).unwrap_err(),
            Error::InvalidSize
        );
        assert_eq!(
            Plan::create(0, 2, 64, Options::new()).unwrap_err(),
            Error::InvalidCounts
        );

        let plan = Plan::create(4, 2, 128, Options::new()).unwrap();
        let mut ws = AlignedBuf::new(plan.workspace_bytes(128)).unwrap();
        let orig: Vec<AlignedBuf> = (0..4)
            .map(|_| AlignedBuf::new(128).unwrap())
            .collect();
        let mut parity: Vec<AlignedBuf> = (0..2)
            .map(|_| AlignedBuf::new(128).unwrap())
            .collect();

        // Misaligned input slice -> BadAlignment.
        let unaligned_backing = AlignedBuf::new(256).unwrap();
        let bad_slice = &unaligned_backing.as_slice()[1..129];
        let bad_orig: Vec<&[u8]> = vec![
            bad_slice,
            orig[1].as_slice(),
            orig[2].as_slice(),
            orig[3].as_slice(),
        ];
        assert_eq!(
            plan.encode(128, &bad_orig, &mut parity, &mut ws),
            Err(Error::BadAlignment)
        );

        // Wrong shard count -> InvalidCounts.
        assert_eq!(
            plan.encode(128, &orig[..3], &mut parity, &mut ws),
            Err(Error::InvalidCounts)
        );

        // Undersized workspace -> WorkspaceTooSmall (if plan requires > 0 bytes).
        if plan.workspace_bytes(128) > 64 {
            let mut tiny_ws = AlignedBuf::new(64).unwrap();
            assert_eq!(
                plan.encode(128, &orig, &mut parity, &mut tiny_ws),
                Err(Error::WorkspaceTooSmall)
            );
        }
    }

    #[test]
    fn test_frozen_v2_golden_wire_vectors() {
        let isas = supported_isas().unwrap();
        assert!(!isas.is_empty());

        let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let vec_path = manifest_dir.join("../../tests/wire_vectors.json");
        let raw = std::fs::read_to_string(&vec_path)
            .expect("failed to read ../../tests/wire_vectors.json");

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
            let shard_bytes = extract_json_u64(obj, "shard_bytes").unwrap() as usize;
            let seed = extract_json_u64(obj, "seed").unwrap() as u32;
            let expected_sha256 = extract_json_str(obj, "parity_sha256").unwrap();
            let expected_head32 = extract_json_str(obj, "parity_head32_hex");
            let expected_tail32 = extract_json_str(obj, "parity_tail32_hex");
            let expected_full_hex = extract_json_str(obj, "parity_hex");

            let orig: Vec<AlignedBuf> = (0..k)
                .map(|i| {
                    let mut b = AlignedBuf::new(shard_bytes).unwrap();
                    for (j, byte) in b.as_mut_slice().iter_mut().enumerate() {
                        *byte = ((i as usize * 37 + j * 13 + seed as usize) & 0xFF) as u8;
                    }
                    b
                })
                .collect();

            for &isa in &isas {
                let plan = Plan::create(
                    k,
                    r,
                    shard_bytes,
                    Options::new().with_engine(engine).with_cpu_isa(isa),
                )
                .unwrap();
                assert_eq!(plan.engine().name(), expected_resolved, "vector {name} isa {isa}");

                let ws_need = plan
                    .workspace_bytes(shard_bytes)
                    .max(plan.verify_workspace_bytes(shard_bytes));
                let mut ws = AlignedBuf::new(ws_need).unwrap();
                let mut parity: Vec<AlignedBuf> = (0..r)
                    .map(|_| AlignedBuf::new(shard_bytes).unwrap())
                    .collect();

                plan.encode(shard_bytes, &orig, &mut parity, &mut ws).unwrap();
                plan.verify(shard_bytes, &orig, &parity, &mut ws).unwrap();

                let mut got = Vec::with_capacity(r as usize * shard_bytes);
                for p in &parity {
                    got.extend_from_slice(p.as_slice());
                }
                assert_eq!(
                    sha256_hex(&got),
                    expected_sha256,
                    "golden SHA-256 mismatch for {name} on {isa}"
                );
                if got.len() >= 32 {
                    if let Some(h32) = expected_head32 {
                        assert_eq!(hex_encode(&got[..32]), h32, "head32 mismatch for {name} on {isa}");
                    }
                    if let Some(t32) = expected_tail32 {
                        assert_eq!(
                            hex_encode(&got[got.len() - 32..]),
                            t32,
                            "tail32 mismatch for {name} on {isa}"
                        );
                    }
                }
                if let Some(full_hex) = expected_full_hex {
                    assert_eq!(got, hex_decode(full_hex), "parity_hex mismatch for {name} on {isa}");
                }
            }
            count += 1;
        }
        assert_eq!(count, 11, "expected all 11 golden wire vectors");
    }
}
