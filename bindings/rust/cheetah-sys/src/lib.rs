//! Raw C11 FFI bindings for Cheetah-RS (`CHEETAH_1.0` + `CHEETAH_1.1`, 38 ABI symbols).
#![no_std]
#![allow(non_camel_case_types)]

use core::ffi::{c_char, c_int, c_void};

pub const CHEETAH_VERSION_MAJOR: u32 = 2;
pub const CHEETAH_VERSION_MINOR: u32 = 2;
pub const CHEETAH_VERSION_PATCH: u32 = 0;
pub const CHEETAH_API_VERSION: u32 = 2;
pub const CHEETAH_HAS_SHARD_EC: u32 = 1;

pub const CHEETAH_MAX_SHARDS: u32 = 16_777_216;
pub const CHEETAH_ALIGNMENT: usize = 64;
pub const CHEETAH_GRANULARITY: usize = 64;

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
pub const CHEETAH_NOT_INITIALIZED: CheetahResult = -9;
pub const CHEETAH_OUT_OF_MEMORY: CheetahResult = -10;
pub const CHEETAH_INTERNAL_ERROR: CheetahResult = -11;
pub const CHEETAH_DATA_CORRUPTED: CheetahResult = -12;
pub const CHEETAH_UNCORRECTABLE: CheetahResult = -13;

pub type CheetahEngine = u32;
pub const CHEETAH_ENGINE_AUTO: CheetahEngine = 0;
pub const CHEETAH_ENGINE_DIRECT: CheetahEngine = 1;
pub const CHEETAH_ENGINE_GF256_LCH: CheetahEngine = 2;
pub const CHEETAH_ENGINE_TOWER_LCH: CheetahEngine = 3;

pub type CheetahCpuIsa = u32;
pub const CHEETAH_ISA_AUTO: CheetahCpuIsa = 0;
pub const CHEETAH_ISA_SCALAR: CheetahCpuIsa = 1;
pub const CHEETAH_ISA_SSSE3: CheetahCpuIsa = 2;
pub const CHEETAH_ISA_AVX2: CheetahCpuIsa = 3;
pub const CHEETAH_ISA_AVX2_GFNI: CheetahCpuIsa = 4;
pub const CHEETAH_ISA_NEON: CheetahCpuIsa = 5;
pub const CHEETAH_ISA_AVX512_GFNI: CheetahCpuIsa = 6;
pub const CHEETAH_ISA_AVX512: CheetahCpuIsa = 7;

pub const CHEETAH_DECODE_DATA_ONLY: u32 = 0;
pub const CHEETAH_DECODE_ALL: u32 = 1;

pub const CHEETAH_CORRECT_DATA_ONLY: u32 = 0;
pub const CHEETAH_CORRECT_ALL: u32 = 1;
pub const CHEETAH_CORRECT_LOCATE_ONLY: u32 = 2;
pub const CHEETAH_REPORT_TRUNCATED: u32 = 1;

pub type CheetahUpdateKind = u32;
pub const CHEETAH_UPDATE_REPLACE: CheetahUpdateKind = 0;
pub const CHEETAH_UPDATE_DELTA: CheetahUpdateKind = 1;

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CheetahErrorReport {
    pub struct_size: u32,
    pub max_locations: u32,
    pub error_indices: *mut u32,
    pub num_errors: u32,
    pub num_erasures: u32,
    pub flags_out: u32,
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CheetahParityUpdate {
    pub struct_size: usize,
    pub original_index: u32,
    pub kind: CheetahUpdateKind,
    pub flags: u32,
    pub reserved: u32,
    pub old_data: *const c_void,
    pub new_data: *const c_void,
    pub delta: *const c_void,
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CheetahOptions {
    pub struct_size: u32,
    pub engine: CheetahEngine,
    pub num_threads: u32,
    pub flags: u32,
    pub cpu_isa: CheetahCpuIsa,
}

#[repr(C)]
pub struct CheetahPlan {
    _private: [u8; 0],
}

// Compile-time ABI layout invariants matching include/cheetah.h static_asserts.
const _: () = {
    use core::mem::{align_of, offset_of, size_of};
    let ptr_sz = size_of::<*const c_void>();

    assert!(size_of::<CheetahResult>() == 4);
    assert!(size_of::<CheetahEngine>() == 4);
    assert!(size_of::<CheetahCpuIsa>() == 4);
    assert!(size_of::<CheetahUpdateKind>() == 4);

    assert!(size_of::<CheetahOptions>() == 20);
    assert!(offset_of!(CheetahOptions, struct_size) == 0);
    assert!(offset_of!(CheetahOptions, engine) == 4);
    assert!(offset_of!(CheetahOptions, num_threads) == 8);
    assert!(offset_of!(CheetahOptions, flags) == 12);
    assert!(offset_of!(CheetahOptions, cpu_isa) == 16);

    assert!(size_of::<CheetahErrorReport>() == if ptr_sz == 4 { 24 } else { 32 });

    assert!(size_of::<CheetahParityUpdate>() == if ptr_sz == 4 { 32 } else { 48 });
    assert!(align_of::<CheetahParityUpdate>() == if ptr_sz == 4 { 4 } else { 8 });
    assert!(offset_of!(CheetahParityUpdate, struct_size) == 0);
    assert!(offset_of!(CheetahParityUpdate, original_index) == if ptr_sz == 4 { 4 } else { 8 });
    assert!(offset_of!(CheetahParityUpdate, kind) == if ptr_sz == 4 { 8 } else { 12 });
    assert!(offset_of!(CheetahParityUpdate, flags) == if ptr_sz == 4 { 12 } else { 16 });
    assert!(offset_of!(CheetahParityUpdate, reserved) == if ptr_sz == 4 { 16 } else { 20 });
    assert!(offset_of!(CheetahParityUpdate, old_data) == if ptr_sz == 4 { 20 } else { 24 });
    assert!(offset_of!(CheetahParityUpdate, new_data) == if ptr_sz == 4 { 24 } else { 32 });
    assert!(offset_of!(CheetahParityUpdate, delta) == if ptr_sz == 4 { 28 } else { 40 });
};

extern "C" {
    // -------------------------------------------------------------------------
    // CHEETAH_1.0 (33 symbols)
    // -------------------------------------------------------------------------
    pub fn cheetah_init() -> CheetahResult;
    pub fn cheetah_is_supported() -> c_int;
    pub fn cheetah_detected_isa() -> CheetahCpuIsa;
    pub fn cheetah_options_default() -> CheetahOptions;
    pub fn cheetah_result_string(result: CheetahResult) -> *const c_char;
    pub fn cheetah_engine_name(engine: CheetahEngine) -> *const c_char;
    pub fn cheetah_isa_name(isa: CheetahCpuIsa) -> *const c_char;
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
    ) -> CheetahResult;

    pub fn cheetah_decode(
        buffer_bytes: usize,
        original_count: u32,
        recovery_count: u32,
        original_data: *const *const c_void,
        recovery_data: *const *const c_void,
        recovered_original: *const *mut c_void,
        workspace: *mut c_void,
        workspace_bytes: usize,
    ) -> CheetahResult;

    pub fn cheetah_plan_create(
        original_count: u32,
        recovery_count: u32,
        buffer_bytes: usize,
        opts: *const CheetahOptions,
        out_plan: *mut *mut CheetahPlan,
    ) -> CheetahResult;
    pub fn cheetah_plan_destroy(plan: *mut CheetahPlan);
    pub fn cheetah_plan_engine(plan: *const CheetahPlan) -> CheetahEngine;
    pub fn cheetah_plan_isa(plan: *const CheetahPlan) -> CheetahCpuIsa;
    pub fn cheetah_plan_engine_detail(plan: *const CheetahPlan) -> *const c_char;
    pub fn cheetah_plan_original_count(plan: *const CheetahPlan) -> u32;
    pub fn cheetah_plan_recovery_count(plan: *const CheetahPlan) -> u32;
    pub fn cheetah_plan_num_threads(plan: *const CheetahPlan) -> u32;
    pub fn cheetah_plan_workspace_bytes(plan: *const CheetahPlan, buffer_bytes: usize) -> usize;

    pub fn cheetah_plan_encode(
        plan: *const CheetahPlan,
        buffer_bytes: usize,
        original_data: *const *const c_void,
        recovery_data: *const *mut c_void,
        workspace: *mut c_void,
        workspace_bytes: usize,
    ) -> CheetahResult;

    pub fn cheetah_plan_decode(
        plan: *const CheetahPlan,
        buffer_bytes: usize,
        original_data: *const *const c_void,
        recovery_data: *const *const c_void,
        recovered_original: *const *mut c_void,
        workspace: *mut c_void,
        workspace_bytes: usize,
    ) -> CheetahResult;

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
    ) -> CheetahResult;

    pub fn cheetah_plan_verify_workspace_bytes(
        plan: *const CheetahPlan,
        buffer_bytes: usize,
    ) -> usize;

    pub fn cheetah_plan_verify(
        plan: *const CheetahPlan,
        buffer_bytes: usize,
        original_data: *const *const c_void,
        recovery_data: *const *const c_void,
        workspace: *mut c_void,
        workspace_bytes: usize,
    ) -> CheetahResult;

    pub fn cheetah_plan_correct_workspace_bytes(
        plan: *const CheetahPlan,
        buffer_bytes: usize,
    ) -> usize;

    pub fn cheetah_plan_locate(
        plan: *const CheetahPlan,
        buffer_bytes: usize,
        original_data: *const *const c_void,
        recovery_data: *const *const c_void,
        out_report: *mut CheetahErrorReport,
        workspace: *mut c_void,
        workspace_bytes: usize,
    ) -> CheetahResult;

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
    ) -> CheetahResult;

    // -------------------------------------------------------------------------
    // CHEETAH_1.1 (5 additive symbols)
    // -------------------------------------------------------------------------
    pub fn cheetah_plan_granularity(plan: *const CheetahPlan) -> usize;

    pub fn cheetah_plan_update_workspace_bytes(
        plan: *const CheetahPlan,
        buffer_bytes: usize,
        num_updates: u32,
    ) -> usize;

    pub fn cheetah_plan_update_parity(
        plan: *const CheetahPlan,
        buffer_bytes: usize,
        original_index: u32,
        old_data: *const c_void,
        new_data: *const c_void,
        recovery_data: *const *mut c_void,
        workspace: *mut c_void,
        workspace_bytes: usize,
    ) -> CheetahResult;

    pub fn cheetah_plan_update_parity_delta(
        plan: *const CheetahPlan,
        buffer_bytes: usize,
        original_index: u32,
        delta: *const c_void,
        recovery_data: *const *mut c_void,
        workspace: *mut c_void,
        workspace_bytes: usize,
    ) -> CheetahResult;

    pub fn cheetah_plan_update_parity_batch(
        plan: *const CheetahPlan,
        buffer_bytes: usize,
        num_updates: u32,
        updates: *const CheetahParityUpdate,
        recovery_data: *const *mut c_void,
        workspace: *mut c_void,
        workspace_bytes: usize,
    ) -> CheetahResult;
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::{align_of, offset_of, size_of};

    #[test]
    fn abi_layout_and_runtime_init() {
        let ptr_sz = size_of::<*const c_void>();
        assert_eq!(size_of::<CheetahOptions>(), 20);
        assert_eq!(size_of::<CheetahErrorReport>(), if ptr_sz == 4 { 24 } else { 32 });
        assert_eq!(size_of::<CheetahParityUpdate>(), if ptr_sz == 4 { 32 } else { 48 });
        assert_eq!(align_of::<CheetahParityUpdate>(), if ptr_sz == 4 { 4 } else { 8 });
        assert_eq!(offset_of!(CheetahParityUpdate, struct_size), 0);
        assert_eq!(offset_of!(CheetahParityUpdate, original_index), if ptr_sz == 4 { 4 } else { 8 });
        assert_eq!(offset_of!(CheetahParityUpdate, kind), if ptr_sz == 4 { 8 } else { 12 });
        assert_eq!(offset_of!(CheetahParityUpdate, flags), if ptr_sz == 4 { 12 } else { 16 });
        assert_eq!(offset_of!(CheetahParityUpdate, reserved), if ptr_sz == 4 { 16 } else { 20 });
        assert_eq!(offset_of!(CheetahParityUpdate, old_data), if ptr_sz == 4 { 20 } else { 24 });
        assert_eq!(offset_of!(CheetahParityUpdate, new_data), if ptr_sz == 4 { 24 } else { 32 });
        assert_eq!(offset_of!(CheetahParityUpdate, delta), if ptr_sz == 4 { 28 } else { 40 });

        unsafe {
            assert_eq!(cheetah_init(), CHEETAH_SUCCESS);
            assert_eq!(cheetah_is_supported(), 1);
            assert_eq!(cheetah_alignment(), CHEETAH_ALIGNMENT);
            assert_eq!(cheetah_granularity(), CHEETAH_GRANULARITY);
            assert_ne!(cheetah_detected_isa(), CHEETAH_ISA_AUTO);
            assert_eq!(cheetah_plan_granularity(core::ptr::null()), 0);
        }
    }
}
