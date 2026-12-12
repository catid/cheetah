//! Demo binary exercising the safe [`cheetah_rs`] Rust crate.
//!
//! Demonstrates:
//!   1. Runtime CPU ISA detection and reusable [`Plan`] creation
//!   2. 64-byte aligned RAII buffers ([`AlignedBuf`])
//!   3. Systematic encode + fast fused parity verify
//!   4. Erasure recovery ([`Plan::decode`])
//!   5. Mixed errors-and-erasures location ([`Plan::locate`]) and atomic self-healing
//!      ([`Plan::correct`])

use cheetah_rs::{
    detected_isa, init, supported_isas, AlignedBuf, CorrectMode, Error, Options, Plan,
};

fn run_demo() -> Result<(), Error> {
    init()?;
    let det = detected_isa();
    let isas: Vec<&str> = supported_isas()?.into_iter().map(|i| i.name()).collect();
    println!(
        "Cheetah-RS Rust example (detected ISA: {}, supported: [{}])",
        det,
        isas.join(", ")
    );

    let k = 16u32;
    let r = 6u32;
    let shard_bytes = 4096usize;

    let plan = Plan::create(k, r, shard_bytes, Options::default())?;
    println!(
        "Plan: {k}+{r} x {shard_bytes}B -> engine={} ({}), isa={}",
        plan.engine(),
        plan.engine_detail(),
        plan.isa()
    );

    let ws_bytes = plan
        .workspace_bytes(shard_bytes)
        .max(plan.verify_workspace_bytes(shard_bytes))
        .max(plan.correct_workspace_bytes(shard_bytes));
    let mut ws = AlignedBuf::new(ws_bytes)?;

    // 1. Populate deterministic original data shards.
    let mut orig: Vec<AlignedBuf> = (0..k)
        .map(|i| {
            let mut b = AlignedBuf::new(shard_bytes).expect("alloc orig");
            for (j, byte) in b.as_mut_slice().iter_mut().enumerate() {
                *byte = ((i as usize * 37 + j * 13 + 7) & 0xFF) as u8;
            }
            b
        })
        .collect();
    let mut parity: Vec<AlignedBuf> = (0..r)
        .map(|_| AlignedBuf::new(shard_bytes).expect("alloc parity"))
        .collect();

    // 2. Encode & verify intact stripe.
    plan.encode(shard_bytes, &orig, &mut parity, &mut ws)?;
    plan.verify(shard_bytes, &orig, &parity, &mut ws)?;
    println!("[PASS] encode + verify intact stripe");

    // 3. Erasure decode (lose 3 data shards: 0, 5, 15).
    let erased = [0usize, 5, 15];
    let mut partial_orig: Vec<Option<&[u8]>> = orig.iter().map(|b| Some(b.as_slice())).collect();
    let partial_par: Vec<Option<&[u8]>> = parity.iter().map(|b| Some(b.as_slice())).collect();
    let mut rec_storage: Vec<AlignedBuf> = erased
        .iter()
        .map(|_| AlignedBuf::new(shard_bytes).expect("alloc rec"))
        .collect();
    let mut rec_orig: Vec<Option<&mut [u8]>> = (0..k).map(|_| None).collect();
    for (idx, buf) in erased.iter().copied().zip(rec_storage.iter_mut()) {
        partial_orig[idx] = None;
        rec_orig[idx] = Some(buf.as_mut_slice());
    }
    plan.decode(shard_bytes, &partial_orig, &partial_par, &mut rec_orig, &mut ws)?;
    for (slot, &idx) in erased.iter().enumerate() {
        assert_eq!(rec_storage[slot].as_slice(), orig[idx].as_slice());
    }
    println!(
        "[PASS] erasure decode recovered {} lost data shards bit-exact",
        erased.len()
    );

    // 4. Silent corruption + erasure self-healing (2 errors + 2 erasures: 2*2 + 2 = 6 <= R).
    let orig_snapshot: Vec<Vec<u8>> = orig.iter().map(|b| b.as_slice().to_vec()).collect();
    let par_snapshot: Vec<Vec<u8>> = parity.iter().map(|b| b.as_slice().to_vec()).collect();

    orig[2].as_mut_slice()[100] ^= 0xA5;
    parity[1].as_mut_slice()[2048] ^= 0x5A;

    assert_eq!(
        plan.verify(shard_bytes, &orig, &parity, &mut ws),
        Err(Error::DataCorrupted),
        "verify must detect silent corruption"
    );

    let mut loc_orig: Vec<Option<&[u8]>> = orig.iter().map(|b| Some(b.as_slice())).collect();
    let mut loc_par: Vec<Option<&[u8]>> = parity.iter().map(|b| Some(b.as_slice())).collect();
    loc_orig[0] = None;
    loc_par[0] = None;

    let report = plan.locate(shard_bytes, &loc_orig, &loc_par, r, &mut ws)?;
    assert_eq!(report.num_errors, 2);
    assert_eq!(report.num_erasures, 2);
    assert_eq!(report.error_indices, vec![2, k + 1]);
    println!(
        "[PASS] locate found {} unknown errors {:?} + {} erasures",
        report.num_errors, report.error_indices, report.num_erasures
    );

    let mut rec_d0 = AlignedBuf::new(shard_bytes)?;
    let mut rec_p0 = AlignedBuf::new(shard_bytes)?;
    {
        let mut mut_orig: Vec<Option<&mut [u8]>> =
            orig.iter_mut().map(|b| Some(b.as_mut_slice())).collect();
        let mut mut_par: Vec<Option<&mut [u8]>> =
            parity.iter_mut().map(|b| Some(b.as_mut_slice())).collect();
        mut_orig[0] = None;
        mut_par[0] = None;

        let mut corr_orig: Vec<Option<&mut [u8]>> = (0..k).map(|_| None).collect();
        let mut corr_par: Vec<Option<&mut [u8]>> = (0..r).map(|_| None).collect();
        corr_orig[0] = Some(rec_d0.as_mut_slice());
        corr_par[0] = Some(rec_p0.as_mut_slice());

        let crep = plan.correct(
            shard_bytes,
            &mut mut_orig,
            &mut mut_par,
            &mut corr_orig,
            &mut corr_par,
            CorrectMode::All,
            r,
            &mut ws,
        )?;
        assert_eq!(crep.num_errors, 2);
        assert_eq!(crep.num_erasures, 2);
    }

    assert_eq!(rec_d0.as_slice(), orig_snapshot[0].as_slice());
    assert_eq!(rec_p0.as_slice(), par_snapshot[0].as_slice());
    assert_eq!(orig[2].as_slice(), orig_snapshot[2].as_slice());
    assert_eq!(parity[1].as_slice(), par_snapshot[1].as_slice());
    println!("[PASS] atomic errors-and-erasures self-healing verified bit-exact!");
    Ok(())
}

fn main() {
    if let Err(err) = run_demo() {
        eprintln!("cheetah-rs-example failed: {err}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn test_rust_demo_end_to_end() {
        super::run_demo().expect("run_demo failed");
    }
}
