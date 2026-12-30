//! Raw C11 FFI bindings for Cheetah-RS (`CHEETAH_2.0` / `CHEETAH_2.1`, 30 ABI symbols).
#![no_std]
#![allow(non_camel_case_types)]

use core::ffi::{c_char, c_void};

pub const CHEETAH_VERSION_MAJOR: u32 = 3;
pub const CHEETAH_VERSION_MINOR: u32 = 1;
pub const CHEETAH_VERSION_PATCH: u32 = 0;
pub const CHEETAH_API_VERSION: u32 = 2;
pub const CHEETAH_HAS_SHARD_EC: u32 = 1;

pub const CHEETAH_MAX_SHARDS: u32 = 16_777_216;
pub const CHEETAH_ALIGNMENT: usize = 64;
pub const CHEETAH_SPIN_HOLD_OFF: u32 = 0xFFFF_FFFF;

pub type CheetahResult = i32;
pub const CHEETAH_SUCCESS: CheetahResult = 0;
pub const CHEETAH_NEED_MORE_DATA: CheetahResult = -1;
pub const CHEETAH_INVALID_ARGUMENT: CheetahResult = -2;
pub const CHEETAH_INVALID_COUNTS: CheetahResult = -3;
pub const CHEETAH_INVALID_SIZE: CheetahResult = -4;
pub const CHEETAH_BAD_ALIGNMENT: CheetahResult = -5;
pub const CHEETAH_WORKSPACE_TOO_SMALL: CheetahResult = -6;
pub const CHEETAH_UNSUPPORTED: CheetahResult = -7;
pub const CHEETAH_PLATFORM_UNSUPPORTED: CheetahResult = -8;
pub const CHEETAH_OUT_OF_MEMORY: CheetahResult = -9;
pub const CHEETAH_INTERNAL_ERROR: CheetahResult = -10;
pub const CHEETAH_UNCORRECTABLE: CheetahResult = -11;

pub type CheetahEngine = u32;
pub const CHEETAH_ENGINE_AUTO: CheetahEngine = 0;
pub const CHEETAH_ENGINE_DIRECT: CheetahEngine = 1;
pub const CHEETAH_ENGINE_GF256_LCH: CheetahEngine = 2;
pub const CHEETAH_ENGINE_PHILCH16: CheetahEngine = 3;
pub const CHEETAH_ENGINE_PHILCH32: CheetahEngine = 4;

pub type CheetahCpuIsa = u32;
pub const CHEETAH_ISA_AUTO: CheetahCpuIsa = 0;
pub const CHEETAH_ISA_SCALAR: CheetahCpuIsa = 1;
pub const CHEETAH_ISA_SSSE3: CheetahCpuIsa = 2;
pub const CHEETAH_ISA_AVX2: CheetahCpuIsa = 3;
pub const CHEETAH_ISA_AVX2_GFNI: CheetahCpuIsa = 4;
pub const CHEETAH_ISA_NEON: CheetahCpuIsa = 5;
pub const CHEETAH_ISA_AVX512_GFNI: CheetahCpuIsa = 6;
pub const CHEETAH_ISA_AVX512: CheetahCpuIsa = 7;
pub const CHEETAH_ISA_NEON_SHA3: CheetahCpuIsa = 8;
pub const CHEETAH_ISA_SVE2: CheetahCpuIsa = 9;
pub const CHEETAH_ISA_WASM_SIMD128: CheetahCpuIsa = 10;

pub type CheetahNtPolicy = u32;
pub const CHEETAH_NT_AUTO: CheetahNtPolicy = 0;
pub const CHEETAH_NT_OFF: CheetahNtPolicy = 1;
pub const CHEETAH_NT_ALWAYS: CheetahNtPolicy = 2;

pub const CHEETAH_OP_ENCODE: u32 = 1 << 0;
pub const CHEETAH_OP_RECOVER: u32 = 1 << 1;
pub const CHEETAH_OP_VERIFY: u32 = 1 << 2;
pub const CHEETAH_OP_LOCATE: u32 = 1 << 3;
pub const CHEETAH_OP_CORRECT: u32 = 1 << 4;
pub const CHEETAH_OP_UPDATE: u32 = 1 << 5;
pub const CHEETAH_OP_ALL: u32 = 0x3F;

pub const CHEETAH_RECOVER_DATA_ONLY: u32 = 0;
pub const CHEETAH_RECOVER_ALL: u32 = 1;

pub const CHEETAH_CORRECT_DATA_ONLY: u32 = 0;
pub const CHEETAH_CORRECT_ALL: u32 = 1;
pub const CHEETAH_CORRECT_COLLABORATIVE_IRS: u32 = 4;

pub const CHEETAH_FLAG_PREVALIDATED: u32 = 1 << 7;
pub const CHEETAH_REPORT_TRUNCATED: u32 = 1;

#[repr(C)]
pub struct CheetahPlan {
    _private: [u8; 0],
}

#[repr(C)]
pub struct CheetahThreadPool {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CheetahErrorReport {
    pub error_indices: *mut u32,
    pub max_locations: u32,
    pub num_errors: u32,
    pub num_erasures: u32,
    pub flags_out: u32,
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CheetahParityUpdate {
    pub old_data: *const c_void,
    pub new_data: *const c_void,
    pub original_index: u32,
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CheetahOptions {
    pub engine: CheetahEngine,
    pub cpu_isa: CheetahCpuIsa,
    pub num_threads: u32,
    pub spin_hold_us: u32,
    pub nt_policy: CheetahNtPolicy,
    pub hint_shard_bytes: u32,
    pub pool: *mut CheetahThreadPool,
}

// Compile-time ABI layout invariants matching include/cheetah.h static_asserts.
const _: () = {
    use core::mem::{offset_of, size_of};
    let ptr_sz = size_of::<*const c_void>();

    assert!(size_of::<CheetahResult>() == 4);
    assert!(size_of::<CheetahEngine>() == 4);
    assert!(size_of::<CheetahCpuIsa>() == 4);
    assert!(size_of::<CheetahNtPolicy>() == 4);

    assert!(size_of::<CheetahOptions>() == if ptr_sz == 4 { 28 } else { 32 });
    assert!(offset_of!(CheetahOptions, engine) == 0);
    assert!(offset_of!(CheetahOptions, cpu_isa) == 4);
    assert!(offset_of!(CheetahOptions, num_threads) == 8);
    assert!(offset_of!(CheetahOptions, spin_hold_us) == 12);
    assert!(offset_of!(CheetahOptions, nt_policy) == 16);
    assert!(offset_of!(CheetahOptions, hint_shard_bytes) == 20);
    assert!(offset_of!(CheetahOptions, pool) == 24);

    assert!(size_of::<CheetahErrorReport>() == if ptr_sz == 4 { 20 } else { 24 });
    assert!(offset_of!(CheetahErrorReport, error_indices) == 0);
    assert!(offset_of!(CheetahErrorReport, max_locations) == ptr_sz);

    assert!(size_of::<CheetahParityUpdate>() == if ptr_sz == 4 { 12 } else { 24 });
    assert!(offset_of!(CheetahParityUpdate, old_data) == 0);
    assert!(offset_of!(CheetahParityUpdate, new_data) == ptr_sz);
    assert!(offset_of!(CheetahParityUpdate, original_index) == 2 * ptr_sz);
};

extern "C" {
    // 1..8: Runtime ISA Queries, Option Defaults, Strings & Aligned Allocation
    pub fn cheetah_detected_isa() -> CheetahCpuIsa;
    pub fn cheetah_options_default() -> CheetahOptions;
    pub fn cheetah_result_string(result: CheetahResult) -> *const c_char;
    pub fn cheetah_engine_name(engine: CheetahEngine) -> *const c_char;
    pub fn cheetah_isa_name(isa: CheetahCpuIsa) -> *const c_char;
    pub fn cheetah_alignment() -> usize;
    pub fn cheetah_alloc_aligned(bytes: usize) -> *mut c_void;
    pub fn cheetah_free_aligned(ptr: *mut c_void);

    // 9..11: Reusable Shared Worker Thread Pool
    pub fn cheetah_thread_pool_create(
        num_threads: u32,
        spin_hold_us: u32,
        out_pool: *mut *mut CheetahThreadPool,
    ) -> CheetahResult;
    pub fn cheetah_thread_pool_num_threads(pool: *const CheetahThreadPool) -> u32;
    pub fn cheetah_thread_pool_destroy(pool: *mut CheetahThreadPool);

    // 12..20: Plan Creation, Destruction & Metadata Queries
    pub fn cheetah_plan_create(
        original_count: u32,
        recovery_count: u32,
        options: *const CheetahOptions,
        out_plan: *mut *mut CheetahPlan,
    ) -> CheetahResult;
    pub fn cheetah_plan_destroy(plan: *mut CheetahPlan);
    pub fn cheetah_plan_original_count(plan: *const CheetahPlan) -> u32;
    pub fn cheetah_plan_recovery_count(plan: *const CheetahPlan) -> u32;
    pub fn cheetah_plan_granularity(plan: *const CheetahPlan) -> usize;
    pub fn cheetah_plan_num_threads(plan: *const CheetahPlan) -> u32;
    pub fn cheetah_plan_engine(plan: *const CheetahPlan) -> CheetahEngine;
    pub fn cheetah_plan_isa(plan: *const CheetahPlan) -> CheetahCpuIsa;
    pub fn cheetah_plan_engine_detail(plan: *const CheetahPlan) -> *const c_char;

    // 21..27: Scratch Sizing, Encode, Recover, Verify, Locate, Correct & Parity Update
    pub fn cheetah_plan_scratch_bytes(
        plan: *const CheetahPlan,
        shard_bytes: usize,
        op_mask: u32,
        max_updates: u32,
        out_bytes: *mut usize,
    ) -> CheetahResult;
    pub fn cheetah_plan_encode(
        plan: *const CheetahPlan,
        shard_bytes: usize,
        original_data: *const *const c_void,
        recovery_data: *const *mut c_void,
        workspace: *mut c_void,
        workspace_bytes: usize,
    ) -> CheetahResult;
    pub fn cheetah_plan_recover(
        plan: *const CheetahPlan,
        shard_bytes: usize,
        shards: *const *mut c_void,
        erased: *const u8,
        recover_flags: u32,
        workspace: *mut c_void,
        workspace_bytes: usize,
    ) -> CheetahResult;
    pub fn cheetah_plan_verify(
        plan: *const CheetahPlan,
        shard_bytes: usize,
        original_data: *const *const c_void,
        recovery_data: *const *const c_void,
        out_valid: *mut u8,
        workspace: *mut c_void,
        workspace_bytes: usize,
    ) -> CheetahResult;
    pub fn cheetah_plan_locate(
        plan: *const CheetahPlan,
        shard_bytes: usize,
        shards: *const *const c_void,
        erased: *const u8,
        out_report: *mut CheetahErrorReport,
        workspace: *mut c_void,
        workspace_bytes: usize,
    ) -> CheetahResult;
    pub fn cheetah_plan_correct(
        plan: *const CheetahPlan,
        shard_bytes: usize,
        shards: *const *mut c_void,
        erased: *const u8,
        correct_flags: u32,
        out_report: *mut CheetahErrorReport,
        workspace: *mut c_void,
        workspace_bytes: usize,
    ) -> CheetahResult;
    pub fn cheetah_plan_update_parity(
        plan: *const CheetahPlan,
        shard_bytes: usize,
        updates: *const CheetahParityUpdate,
        num_updates: u32,
        recovery_data: *const *mut c_void,
        workspace: *mut c_void,
        workspace_bytes: usize,
    ) -> CheetahResult;

    pub fn cheetah_plan_scrub_scratch_bytes(
        plan: *const CheetahPlan,
        shard_bytes: usize,
        block_bytes: usize,
        flags: u32,
        out_bytes: *mut usize,
    ) -> CheetahResult;
    pub fn cheetah_plan_witness_generate(
        plan: *const CheetahPlan,
        stripe_id: u64,
        shard_bytes: usize,
        block_bytes: usize,
        shards: *const *const c_void,
        out_tags: *mut CheetahWitness128,
        workspace: *mut c_void,
        workspace_bytes: usize,
    ) -> CheetahResult;
    pub fn cheetah_plan_scrub_extents(
        plan: *const CheetahPlan,
        stripe_id: u64,
        shard_bytes: usize,
        block_bytes: usize,
        shards: *const *mut c_void,
        tags_inout: *mut CheetahWitness128,
        flags: u32,
        out_report: *mut CheetahScrubReport,
        workspace: *mut c_void,
        workspace_bytes: usize,
    ) -> CheetahResult;
}

pub const CHEETAH_SCRUB_DEFAULT_BLOCK_BYTES: usize = 4096;
pub const CHEETAH_SCRUB_MIN_BLOCK_BYTES: usize = 64;
#[cfg(target_pointer_width = "64")]
pub const CHEETAH_SCRUB_MAX_BLOCK_BYTES: usize = 1usize << 31;
#[cfg(not(target_pointer_width = "64"))]
pub const CHEETAH_SCRUB_MAX_BLOCK_BYTES: usize = 1usize << 30;

pub const CHEETAH_SCRUB_VERIFY_ONLY: u32 = 1 << 0;
pub const CHEETAH_SCRUB_DATA_ONLY: u32 = 1 << 1;
pub const CHEETAH_SCRUB_ALLOW_UNVERIFIED_R_PROMOTION: u32 = 1 << 2;

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct CheetahWitness128 {
    pub bytes: [u8; 16],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct CheetahScrubReport {
    pub blocks_total: usize,
    pub blocks_verified_clean: usize,
    pub blocks_healed: usize,
    pub tags_regenerated: usize,
    pub uncorrectable_blocks: usize,
    pub bytes_rewritten: u64,
    pub culprit_shard_mask_lo: u64,
    pub culprit_shard_count: u32,
    pub witness_mode: u32,
}
