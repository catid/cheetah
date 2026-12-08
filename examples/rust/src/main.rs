//! Self-contained Rust FFI example for Cheetah-RS (zero external crates).
//!
//! Demonstrates:
//!   1. Runtime CPU ISA detection and plan creation via the C11 ABI (`include/cheetah.h`)
//!   2. 64-byte aligned RAII buffers (`cheetah_alloc_aligned` / `cheetah_free_aligned`)
//!   3. Systematic encode + fast fused parity verify
//!   4. Erasure recovery (`cheetah_plan_decode_ex`)
//!   5. Mixed errors-and-erasures location (`cheetah_plan_locate`) and atomic self-healing (`cheetah_plan_correct`)

use std::ffi::{c_char, c_int, c_void, CStr};
use std::ptr;

#[repr(C)]
struct CheetahPlan {
    _private: [u8; 0],
}

#[repr(C)]
struct CheetahOptions {
    struct_size: u32,
    engine: u32,
    num_threads: u32,
    flags: u32,
    cpu_isa: u32,
}

#[repr(C)]
struct CheetahErrorReport {
    struct_size: u32,
    max_locations: u32,
    error_indices: *mut u32,
    num_errors: u32,
    num_erasures: u32,
    flags_out: u32,
}

const CHEETAH_SUCCESS: c_int = 0;
const CHEETAH_DATA_CORRUPTED: c_int = -12;
const CHEETAH_DECODE_DATA_ONLY: u32 = 0;
const CHEETAH_CORRECT_ALL: u32 = 1;

extern "C" {
    fn cheetah_init() -> c_int;
    fn cheetah_detected_isa() -> u32;
    fn cheetah_isa_name(isa: u32) -> *const c_char;
    fn cheetah_engine_name(engine: u32) -> *const c_char;
    fn cheetah_result_string(result: c_int) -> *const c_char;
    fn cheetah_options_default() -> CheetahOptions;
    fn cheetah_alloc_aligned(bytes: usize) -> *mut c_void;
    fn cheetah_free_aligned(ptr: *mut c_void);

    fn cheetah_plan_create(
        original_count: u32,
        recovery_count: u32,
        buffer_bytes: usize,
        opts: *const CheetahOptions,
        out_plan: *mut *mut CheetahPlan,
    ) -> c_int;
    fn cheetah_plan_destroy(plan: *mut CheetahPlan);
    fn cheetah_plan_engine(plan: *const CheetahPlan) -> u32;
    fn cheetah_plan_isa(plan: *const CheetahPlan) -> u32;
    fn cheetah_plan_engine_detail(plan: *const CheetahPlan) -> *const c_char;
    fn cheetah_plan_workspace_bytes(plan: *const CheetahPlan, buffer_bytes: usize) -> usize;
    fn cheetah_plan_verify_workspace_bytes(plan: *const CheetahPlan, buffer_bytes: usize) -> usize;
    fn cheetah_plan_correct_workspace_bytes(plan: *const CheetahPlan, buffer_bytes: usize) -> usize;

    fn cheetah_plan_encode(
        plan: *const CheetahPlan,
        buffer_bytes: usize,
        original_data: *const *const c_void,
        recovery_data: *const *mut c_void,
        workspace: *mut c_void,
        workspace_bytes: usize,
    ) -> c_int;

    fn cheetah_plan_decode_ex(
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

    fn cheetah_plan_verify(
        plan: *const CheetahPlan,
        buffer_bytes: usize,
        original_data: *const *const c_void,
        recovery_data: *const *const c_void,
        workspace: *mut c_void,
        workspace_bytes: usize,
    ) -> c_int;

    fn cheetah_plan_locate(
        plan: *const CheetahPlan,
        buffer_bytes: usize,
        original_data: *const *const c_void,
        recovery_data: *const *const c_void,
        out_report: *mut CheetahErrorReport,
        workspace: *mut c_void,
        workspace_bytes: usize,
    ) -> c_int;

    fn cheetah_plan_correct(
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

fn cstr(p: *const c_char) -> String {
    unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
}

fn check(rc: c_int, op: &str) {
    if rc != CHEETAH_SUCCESS {
        panic!("{op} failed: {} ({rc})", cstr(unsafe { cheetah_result_string(rc) }));
    }
}

struct AlignedBuf {
    ptr: *mut u8,
    len: usize,
}

impl AlignedBuf {
    fn new(len: usize) -> Self {
        if len == 0 {
            return Self { ptr: ptr::null_mut(), len: 0 };
        }
        let raw = unsafe { cheetah_alloc_aligned(len) } as *mut u8;
        assert!(!raw.is_null(), "cheetah_alloc_aligned({len}) failed");
        assert_eq!((raw as usize) % 64, 0, "buffer must be 64-byte aligned");
        unsafe { ptr::write_bytes(raw, 0, len) };
        Self { ptr: raw, len }
    }

    fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.len == 0 {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
        }
    }

    fn as_ptr(&self) -> *const c_void {
        self.ptr as *const c_void
    }

    fn as_mut_ptr(&mut self) -> *mut c_void {
        self.ptr as *mut c_void
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { cheetah_free_aligned(self.ptr as *mut c_void) };
        }
    }
}

struct Plan {
    raw: *mut CheetahPlan,
}

impl Plan {
    fn create(k: u32, r: u32, shard_bytes: usize) -> Self {
        let opts = unsafe { cheetah_options_default() };
        let mut raw = ptr::null_mut();
        check(
            unsafe { cheetah_plan_create(k, r, shard_bytes, &opts, &mut raw) },
            "cheetah_plan_create",
        );
        Self { raw }
    }
}

impl Drop for Plan {
    fn drop(&mut self) {
        unsafe { cheetah_plan_destroy(self.raw) };
    }
}

fn run_demo() {
    check(unsafe { cheetah_init() }, "cheetah_init");
    let detected = unsafe { cheetah_detected_isa() };
    println!("Cheetah-RS Rust FFI example (detected ISA: {})", cstr(unsafe { cheetah_isa_name(detected) }));

    let k: u32 = 16;
    let r: u32 = 6;
    let shard_bytes: usize = 4096;

    let plan = Plan::create(k, r, shard_bytes);
    let eng_name = cstr(unsafe { cheetah_engine_name(cheetah_plan_engine(plan.raw)) });
    let detail = cstr(unsafe { cheetah_plan_engine_detail(plan.raw) });
    let isa_name = cstr(unsafe { cheetah_isa_name(cheetah_plan_isa(plan.raw)) });
    println!("Plan: {k}+{r} x {shard_bytes}B -> engine={eng_name} ({detail}), isa={isa_name}");

    let ws_bytes = [
        unsafe { cheetah_plan_workspace_bytes(plan.raw, shard_bytes) },
        unsafe { cheetah_plan_verify_workspace_bytes(plan.raw, shard_bytes) },
        unsafe { cheetah_plan_correct_workspace_bytes(plan.raw, shard_bytes) },
    ]
    .into_iter()
    .max()
    .unwrap();
    let mut ws = AlignedBuf::new(ws_bytes);

    // 1. Populate deterministic original data shards
    let mut orig: Vec<AlignedBuf> = (0..k)
        .map(|i| {
            let mut b = AlignedBuf::new(shard_bytes);
            for (j, byte) in b.as_mut_slice().iter_mut().enumerate() {
                *byte = ((i as usize * 37 + j * 13 + 7) & 0xFF) as u8;
            }
            b
        })
        .collect();
    let mut parity: Vec<AlignedBuf> = (0..r).map(|_| AlignedBuf::new(shard_bytes)).collect();

    // 2. Encode
    let orig_ptrs: Vec<*const c_void> = orig.iter().map(AlignedBuf::as_ptr).collect();
    let par_mut_ptrs: Vec<*mut c_void> = parity.iter_mut().map(AlignedBuf::as_mut_ptr).collect();
    check(
        unsafe {
            cheetah_plan_encode(
                plan.raw,
                shard_bytes,
                orig_ptrs.as_ptr(),
                par_mut_ptrs.as_ptr(),
                ws.as_mut_ptr(),
                ws.len,
            )
        },
        "cheetah_plan_encode",
    );

    // 3. Verify intact stripe
    let par_ptrs: Vec<*const c_void> = parity.iter().map(AlignedBuf::as_ptr).collect();
    check(
        unsafe {
            cheetah_plan_verify(
                plan.raw,
                shard_bytes,
                orig_ptrs.as_ptr(),
                par_ptrs.as_ptr(),
                ws.as_mut_ptr(),
                ws.len,
            )
        },
        "cheetah_plan_verify (intact)",
    );
    println!("[PASS] encode + verify intact stripe");

    // 4. Erasure decode (lose 3 data shards: 0, 5, 15)
    let erased = [0usize, 5, 15];
    let mut partial_orig = orig_ptrs.clone();
    let mut rec_storage: Vec<AlignedBuf> = erased.iter().map(|_| AlignedBuf::new(shard_bytes)).collect();
    let mut rec_ptrs = vec![ptr::null_mut(); k as usize];
    for (slot, &idx) in erased.iter().enumerate() {
        partial_orig[idx] = ptr::null();
        rec_ptrs[idx] = rec_storage[slot].as_mut_ptr();
    }
    check(
        unsafe {
            cheetah_plan_decode_ex(
                plan.raw,
                shard_bytes,
                partial_orig.as_ptr(),
                par_ptrs.as_ptr(),
                rec_ptrs.as_ptr(),
                ptr::null(),
                CHEETAH_DECODE_DATA_ONLY,
                ws.as_mut_ptr(),
                ws.len,
            )
        },
        "cheetah_plan_decode_ex",
    );
    for (slot, &idx) in erased.iter().enumerate() {
        assert_eq!(rec_storage[slot].as_slice(), orig[idx].as_slice());
    }
    println!("[PASS] erasure decode recovered {} lost data shards bit-exact", erased.len());

    // 5. Silent corruption + erasure self-healing (2 errors + 2 erasures: 2*2 + 2 = 6 <= R)
    let orig_snapshot: Vec<Vec<u8>> = orig.iter().map(|b| b.as_slice().to_vec()).collect();
    let par_snapshot: Vec<Vec<u8>> = parity.iter().map(|b| b.as_slice().to_vec()).collect();

    orig[2].as_mut_slice()[100] ^= 0xA5;
    parity[1].as_mut_slice()[2048] ^= 0x5A;

    let v_rc = unsafe {
        cheetah_plan_verify(
            plan.raw,
            shard_bytes,
            orig_ptrs.as_ptr(),
            par_ptrs.as_ptr(),
            ws.as_mut_ptr(),
            ws.len,
        )
    };
    assert_eq!(v_rc, CHEETAH_DATA_CORRUPTED, "verify must detect silent corruption");

    let mut loc_orig: Vec<*const c_void> = orig.iter().map(AlignedBuf::as_ptr).collect();
    let mut loc_par: Vec<*const c_void> = parity.iter().map(AlignedBuf::as_ptr).collect();
    loc_orig[0] = ptr::null();
    loc_par[0] = ptr::null();

    let mut err_indices = vec![0u32; r as usize];
    let mut report = CheetahErrorReport {
        struct_size: std::mem::size_of::<CheetahErrorReport>() as u32,
        max_locations: r,
        error_indices: err_indices.as_mut_ptr(),
        num_errors: 0,
        num_erasures: 0,
        flags_out: 0,
    };
    check(
        unsafe {
            cheetah_plan_locate(
                plan.raw,
                shard_bytes,
                loc_orig.as_ptr(),
                loc_par.as_ptr(),
                &mut report,
                ws.as_mut_ptr(),
                ws.len,
            )
        },
        "cheetah_plan_locate",
    );
    assert_eq!(report.num_errors, 2);
    assert_eq!(report.num_erasures, 2);
    assert_eq!(&err_indices[..2], &[2u32, k + 1]);
    println!(
        "[PASS] locate found {} unknown errors {:?} + {} erasures",
        report.num_errors,
        &err_indices[..report.num_errors as usize],
        report.num_erasures
    );

    let mut mut_orig: Vec<*mut c_void> = orig.iter_mut().map(AlignedBuf::as_mut_ptr).collect();
    let mut mut_par: Vec<*mut c_void> = parity.iter_mut().map(AlignedBuf::as_mut_ptr).collect();
    mut_orig[0] = ptr::null_mut();
    mut_par[0] = ptr::null_mut();

    let mut rec_d0 = AlignedBuf::new(shard_bytes);
    let mut rec_p0 = AlignedBuf::new(shard_bytes);
    let mut corr_rec_orig = vec![ptr::null_mut(); k as usize];
    let mut corr_rec_par = vec![ptr::null_mut(); r as usize];
    corr_rec_orig[0] = rec_d0.as_mut_ptr();
    corr_rec_par[0] = rec_p0.as_mut_ptr();

    check(
        unsafe {
            cheetah_plan_correct(
                plan.raw,
                shard_bytes,
                mut_orig.as_ptr(),
                mut_par.as_ptr(),
                corr_rec_orig.as_ptr(),
                corr_rec_par.as_ptr(),
                CHEETAH_CORRECT_ALL,
                &mut report,
                ws.as_mut_ptr(),
                ws.len,
            )
        },
        "cheetah_plan_correct",
    );
    assert_eq!(rec_d0.as_slice(), orig_snapshot[0].as_slice());
    assert_eq!(rec_p0.as_slice(), par_snapshot[0].as_slice());
    assert_eq!(orig[2].as_slice(), orig_snapshot[2].as_slice());
    assert_eq!(parity[1].as_slice(), par_snapshot[1].as_slice());
    println!("[PASS] atomic errors-and-erasures self-healing verified bit-exact!");
}

fn main() {
    run_demo();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex_decode(s: &str) -> Vec<u8> {
        assert_eq!(s.len() % 2, 0);
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect()
    }

    fn verify_golden_vector(engine: u32, k: u32, r: u32, shard_bytes: usize, seed: u32, expected_hex: &str) {
        check(unsafe { cheetah_init() }, "cheetah_init");
        let mut opts = unsafe { cheetah_options_default() };
        opts.engine = engine;
        let mut raw_plan = ptr::null_mut();
        check(
            unsafe { cheetah_plan_create(k, r, shard_bytes, &opts, &mut raw_plan) },
            "cheetah_plan_create",
        );
        let plan = Plan { raw: raw_plan };
        let ws_bytes = unsafe { cheetah_plan_workspace_bytes(plan.raw, shard_bytes) };
        let mut ws = AlignedBuf::new(ws_bytes);

        let orig: Vec<AlignedBuf> = (0..k)
            .map(|i| {
                let mut b = AlignedBuf::new(shard_bytes);
                for (j, byte) in b.as_mut_slice().iter_mut().enumerate() {
                    *byte = ((i as usize * 37 + j * 13 + seed as usize) & 0xFF) as u8;
                }
                b
            })
            .collect();
        let mut parity: Vec<AlignedBuf> = (0..r).map(|_| AlignedBuf::new(shard_bytes)).collect();
        let orig_ptrs: Vec<*const c_void> = orig.iter().map(AlignedBuf::as_ptr).collect();
        let par_mut_ptrs: Vec<*mut c_void> = parity.iter_mut().map(AlignedBuf::as_mut_ptr).collect();

        check(
            unsafe {
                cheetah_plan_encode(
                    plan.raw,
                    shard_bytes,
                    orig_ptrs.as_ptr(),
                    par_mut_ptrs.as_ptr(),
                    ws.as_mut_ptr(),
                    ws.len,
                )
            },
            "cheetah_plan_encode (golden)",
        );

        let mut got = Vec::with_capacity(r as usize * shard_bytes);
        for p in &parity {
            got.extend_from_slice(p.as_slice());
        }
        assert_eq!(got, hex_decode(expected_hex));
    }

    #[test]
    fn test_rust_ffi_end_to_end() {
        run_demo();
    }

    #[test]
    fn test_frozen_v2_golden_wire_vectors() {
        // Frozen v2.0.0 vectors matching tests/wire_vectors.json
        verify_golden_vector(
            1, 8, 1, 64, 7,
            "b870288068b0f85088f0b840d89008b0d850a800a850d8b00890d840b8f08850f8b068802870b8d08830f84058900870d8d06800e85058f00890d8c078308850",
        );
        verify_golden_vector(
            1, 10, 2, 64, 11,
            "c375e795e37dff7de395e775c36d8f6d0355e7b5e31ddf9da375275583ad0f2dc3b5a71523bdbfbd2315a7b5432d0fad83d527f5a39d5f1d63b567d503ed8fedba05ee892db339afdf2e96f9bd7064515094874bb265cfe6b9e6b868159a4c559d8ae1db9c360a4168c29d762ebd95d4380e3018b92a5cc6d4630af2f9c96ba5",
        );
        verify_golden_vector(
            1, 16, 4, 64, 19,
            "10807000300090c030207060502010c0f0c0d000504070401020d0e0f020304090003000f08010c07060b02050e010c030c0500050c030c010e05020b06070c0b7e2e5c64774f0c34c51e6039b6a90eb159af09cb5465f6690c85d18d29b2f29144af6b8b48e0789806207b01a929ef9ebd0d30d26f227329ee257428fcc5d9d9849d386b806ea25e007b3a7b774963c798ef95923db9505f1d0046204c65e4e79747632f9fcd78522513b5e54b2be3cf12e9628681b5451d9519ba4da436a8e2d267abf65a16ab8bd6b2699c8ab9f86834c3be22791c09488edc7804d6e66c24887fae3dba0e06d9abc6d04cee762d71d99dbfd0a234c6c7519b5d092a32870",
        );
    }
}
