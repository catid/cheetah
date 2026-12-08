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

    // Re-collect pointer arrays after mutating buffers (Stacked Borrows provenance hygiene).
    let orig_ptrs_corrupt: Vec<*const c_void> = orig.iter().map(AlignedBuf::as_ptr).collect();
    let par_ptrs_corrupt: Vec<*const c_void> = parity.iter().map(AlignedBuf::as_ptr).collect();

    let v_rc = unsafe {
        cheetah_plan_verify(
            plan.raw,
            shard_bytes,
            orig_ptrs_corrupt.as_ptr(),
            par_ptrs_corrupt.as_ptr(),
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

    fn sha256_hex(data: &[u8]) -> String {
        const K: [u32; 64] = [
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
            0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
            0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
            0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
            0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
            0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
            0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
        ];
        let mut h: [u32; 8] = [
            0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
            0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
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
                w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
            }
            let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
            for i in 0..64 {
                let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
                let ch = (e & f) ^ ((!e) & g);
                let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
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

    fn engine_from_name(name: &str) -> u32 {
        match name {
            "AUTO" => 0,
            "DIRECT" => 1,
            "GF256_LCH" => 2,
            "TOWER_LCH" | "TOWER_LCH_GF65536" => 3,
            other => panic!("unknown engine name: {}", other),
        }
    }

    #[test]
    fn test_rust_ffi_end_to_end() {
        run_demo();
    }

    #[test]
    fn test_frozen_v2_golden_wire_vectors() {
        check(unsafe { cheetah_init() }, "cheetah_init");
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
            let k = extract_json_u64(obj, "k").unwrap() as u32;
            let r = extract_json_u64(obj, "r").unwrap() as u32;
            let shard_bytes = extract_json_u64(obj, "shard_bytes").unwrap() as usize;
            let seed = extract_json_u64(obj, "seed").unwrap() as u32;
            let expected_sha256 = extract_json_str(obj, "parity_sha256").unwrap();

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
            assert_eq!(
                sha256_hex(&got),
                expected_sha256,
                "golden SHA-256 mismatch for {}",
                name
            );
            if let Some(full_hex) = extract_json_str(obj, "parity_hex") {
                assert_eq!(got, hex_decode(full_hex), "parity_hex mismatch for {}", name);
            }
            count += 1;
        }
        assert_eq!(count, 11, "expected all 11 golden wire vectors");
    }
}
