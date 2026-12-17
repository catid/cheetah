//! Unified 5-stage end-to-end Cheetah-RS v1.1 Rust codec demo.
//!
//! Run from `bindings/rust/`:
//!   cargo run --release --example codec

use cheetah_ec::compat::ShredCoder;
use cheetah_ec::{detected_isa, AlignedBuf, ParityUpdate, Plan, Scratch};

fn fill_pattern(buf: &mut [u8], shard_idx: usize, salt: usize) {
    for (j, b) in buf.iter_mut().enumerate() {
        *b = ((shard_idx.wrapping_mul(37) ^ j.wrapping_mul(13).wrapping_add(salt)) & 0xFF) as u8;
    }
}

fn stage1_solana_agave() {
    let k = 32usize;
    let r = 32usize;
    let coder = ShredCoder::new(k, r).expect("ShredCoder 32+32");
    assert_eq!(coder.granularity(), 1);

    for &(s, offset) in &[(923usize, 1usize), (987usize, 3usize), (1228usize, 7usize)] {
        let mut slabs: Vec<AlignedBuf> = (0..(k + r))
            .map(|i| {
                let mut b = AlignedBuf::new(offset + s + 8).expect("alloc");
                if i < k {
                    fill_pattern(&mut b.as_mut_slice()[offset..offset + s], i, s);
                }
                b
            })
            .collect();
        let mut shards: Vec<&mut [u8]> = slabs
            .iter_mut()
            .map(|b| &mut b.as_mut_slice()[offset..offset + s])
            .collect();
        assert_eq!((shards[0].as_ptr() as usize) % 64, offset);

        coder.encode(&mut shards).expect("encode");
        let ro: Vec<&[u8]> = shards.iter().map(|sl| &**sl).collect();
        assert!(coder.verify(&ro).expect("verify"));

        let golden: Vec<Vec<u8>> = shards.iter().map(|sl| sl.to_vec()).collect();

        // Erase 32 mixed shreds (16 data + 16 parity) and recover.
        let mut present = vec![true; k + r];
        for i in 0..16 {
            present[i * 2] = false;
            shards[i * 2].fill(0xDE);
            present[k + i * 2 + 1] = false;
            shards[k + i * 2 + 1].fill(0xAD);
        }
        coder
            .reconstruct_in_place(&mut shards, &present, true)
            .expect("reconstruct");
        for i in 0..(k + r) {
            assert_eq!(shards[i], golden[i].as_slice());
        }
    }
    println!("[PASS] Stage 1: Solana Agave 32+32 unaligned S in {{923, 987, 1228}} B encode/verify/decode");
}

fn stage2_single_update_parity() {
    let k = 32usize;
    let r = 32usize;
    let s = 1228usize;
    let plan = Plan::new(k as u32, r as u32).expect("plan 32+32");
    let mut scratch = Scratch::for_plan(&plan, s).expect("scratch");
    assert_eq!(plan.update_workspace_bytes(s, 1), 0);

    let mut data: Vec<Vec<u8>> = (0..k)
        .map(|i| {
            let mut v = vec![0u8; s];
            fill_pattern(&mut v, i, 200);
            v
        })
        .collect();
    let mut parity: Vec<Vec<u8>> = (0..r).map(|_| vec![0u8; s]).collect();
    plan.encode(&data, &mut parity, &mut scratch).expect("encode");

    // Mutate shred 7 via update_parity (replace).
    let old7 = data[7].clone();
    let mut new7 = vec![0u8; s];
    fill_pattern(&mut new7, 7, 999);
    plan.update_parity(7, &old7, &new7, &mut parity, &mut scratch)
        .expect("update_parity");
    data[7] = new7;

    let mut fresh: Vec<Vec<u8>> = (0..r).map(|_| vec![0u8; s]).collect();
    plan.encode(&data, &mut fresh, &mut scratch).expect("fresh encode");
    assert_eq!(parity, fresh);

    // Mutate shred 7 again via precomputed XOR delta.
    let mut delta7 = vec![0u8; s];
    fill_pattern(&mut delta7, 77, 333);
    plan.update_parity_delta(7, &delta7, &mut parity, &mut scratch)
        .expect("update_parity_delta");
    for (dst, &d) in data[7].iter_mut().zip(delta7.iter()) {
        *dst ^= d;
    }
    plan.encode(&data, &mut fresh, &mut scratch).expect("fresh encode 2");
    assert_eq!(parity, fresh);
    println!("[PASS] Stage 2: Single-shard update_parity & update_parity_delta on 32+32 S=1228 B");
}

fn stage3_batch_update_parity() {
    let k = 32usize;
    let r = 32usize;
    let s = 1228usize;
    let plan = Plan::new(k as u32, r as u32).expect("plan 32+32");
    let mut scratch = Scratch::for_plan(&plan, s).expect("scratch");
    assert_eq!(plan.update_workspace_bytes(s, 4), 0);

    let mut data: Vec<Vec<u8>> = (0..k)
        .map(|i| {
            let mut v = vec![0u8; s];
            fill_pattern(&mut v, i, 400);
            v
        })
        .collect();
    let mut parity: Vec<Vec<u8>> = (0..r).map(|_| vec![0u8; s]).collect();
    plan.encode(&data, &mut parity, &mut scratch).expect("encode");

    let old2 = data[2].clone();
    let mut new2 = vec![0u8; s];
    fill_pattern(&mut new2, 2, 1001);

    let mut delta9 = vec![0u8; s];
    fill_pattern(&mut delta9, 9, 1002);

    let old19 = data[19].clone();
    let mut new19 = vec![0u8; s];
    fill_pattern(&mut new19, 19, 1003);

    let mut delta31 = vec![0u8; s];
    fill_pattern(&mut delta31, 31, 1004);

    let batch = [
        ParityUpdate::replace(2, &old2, &new2),
        ParityUpdate::delta(9, &delta9),
        ParityUpdate::replace(19, &old19, &new19),
        ParityUpdate::delta(31, &delta31),
    ];
    plan.update_parity_batch(&batch, &mut parity, &mut scratch)
        .expect("update_parity_batch");

    data[2] = new2;
    for (dst, &d) in data[9].iter_mut().zip(delta9.iter()) {
        *dst ^= d;
    }
    data[19] = new19;
    for (dst, &d) in data[31].iter_mut().zip(delta31.iter()) {
        *dst ^= d;
    }

    let mut fresh: Vec<Vec<u8>> = (0..r).map(|_| vec![0u8; s]).collect();
    plan.encode(&data, &mut fresh, &mut scratch).expect("fresh encode");
    assert_eq!(parity, fresh);
    println!("[PASS] Stage 3: Fused U=4 mixed REPLACE+DELTA update_parity_batch at {{2, 9, 19, 31}}");
}

fn stage4_storage_shard_ec() {
    let k = 16usize;
    let r = 6usize;
    let s = 987usize;
    let offset = 3usize;
    let plan = Plan::new(k as u32, r as u32).expect("plan 16+6");
    let mut scratch = Scratch::for_plan(&plan, s).expect("scratch");

    let mut slabs: Vec<AlignedBuf> = (0..(k + r))
        .map(|i| {
            let mut b = AlignedBuf::new(offset + s + 8).expect("alloc");
            if i < k {
                fill_pattern(&mut b.as_mut_slice()[offset..offset + s], i, 500);
            }
            b
        })
        .collect();
    let mut shards: Vec<&mut [u8]> = slabs
        .iter_mut()
        .map(|b| &mut b.as_mut_slice()[offset..offset + s])
        .collect();
    let (d_mut, p_mut) = shards.split_at_mut(k);
    plan.encode_mut_inputs(d_mut, p_mut, &mut scratch)
        .expect("encode 16+6");

    let golden: Vec<Vec<u8>> = shards.iter().map(|sl| sl.to_vec()).collect();

    // Corrupt 2 shards (data 3 and parity 4 => global indices 3 and 20).
    shards[3][42] ^= 0xFF;
    shards[k + 4][s - 1] ^= 0xA5;

    let d_ro: Vec<&[u8]> = shards[..k].iter().map(|sl| &**sl).collect();
    let p_ro: Vec<&[u8]> = shards[k..].iter().map(|sl| &**sl).collect();
    assert!(!plan.verify(&d_ro, &p_ro, &mut scratch).expect("verify"));

    let d_opt: Vec<Option<&[u8]>> = d_ro.iter().copied().map(Some).collect();
    let p_opt: Vec<Option<&[u8]>> = p_ro.iter().copied().map(Some).collect();
    let loc = plan.locate_errors(&d_opt, &p_opt, &mut scratch).expect("locate");
    assert_eq!(loc.error_indices, vec![3, (k + 4) as u32]);

    let present = vec![true; k + r];
    let rep = plan
        .correct_in_place(&mut shards, &present, true, &mut scratch)
        .expect("correct");
    assert_eq!(rep.error_indices, vec![3, (k + 4) as u32]);
    for i in 0..(k + r) {
        assert_eq!(shards[i], golden[i].as_slice());
    }
    println!("[PASS] Stage 4: Storage 16+6 Shard-EC S=987 B unaligned verify -> locate -> correct");
}

fn stage5_tower_gf16_and_gf32() {
    // GF(2^16): 300+20, g=2, S=1026 B
    {
        let k = 300usize;
        let r = 20usize;
        let s = 1026usize;
        let plan = Plan::new(k as u32, r as u32).expect("plan 300+20");
        assert_eq!(plan.granularity(), 2);
        let mut scratch = Scratch::for_plan(&plan, s).expect("scratch");

        let mut data: Vec<Vec<u8>> = (0..k)
            .map(|i| {
                let mut v = vec![0u8; s];
                fill_pattern(&mut v, i, 600);
                v
            })
            .collect();
        let mut parity: Vec<Vec<u8>> = (0..r).map(|_| vec![0u8; s]).collect();
        plan.encode(&data, &mut parity, &mut scratch).expect("encode 300+20");

        let old5 = data[5].clone();
        let mut new5 = vec![0u8; s];
        fill_pattern(&mut new5, 5, 1600);
        plan.update_parity(5, &old5, &new5, &mut parity, &mut scratch)
            .expect("update_parity 300+20");
        data[5] = new5;

        // Erase 10 data shards and recover.
        let mut d_in: Vec<Option<&[u8]>> = data.iter().map(|v| Some(v.as_slice())).collect();
        let mut d_out: Vec<Option<Vec<u8>>> = (0..k).map(|_| None).collect();
        for idx in (0..10).map(|t| t * 29) {
            d_in[idx] = None;
            d_out[idx] = Some(vec![0u8; s]);
        }
        let p_in: Vec<Option<&[u8]>> = parity.iter().map(|v| Some(v.as_slice())).collect();
        plan.decode(&d_in, &p_in, &mut d_out, &mut scratch)
            .expect("decode 300+20");
        for idx in (0..10).map(|t| t * 29) {
            assert_eq!(d_out[idx].as_deref().unwrap(), data[idx].as_slice());
        }
    }

    // GF(2^32): 65537+4, g=4, S=132 B
    {
        let k = 65_537usize;
        let r = 4usize;
        let s = 132usize;
        let plan = Plan::new(k as u32, r as u32).expect("plan 65537+4");
        assert_eq!(plan.granularity(), 4);
        let mut scratch = Scratch::for_plan(&plan, s).expect("scratch");

        let mut backing = vec![0u8; k * s];
        for (idx, chunk) in backing.chunks_exact_mut(s).enumerate() {
            fill_pattern(chunk, idx, 700);
        }
        let mut data: Vec<&[u8]> = backing.chunks_exact(s).collect();
        let mut parity: Vec<Vec<u8>> = (0..r).map(|_| vec![0u8; s]).collect();
        plan.encode(&data, &mut parity, &mut scratch).expect("encode 65537+4");

        // Update shard 12345.
        let idx_u = 12_345usize;
        let old_u = data[idx_u].to_vec();
        let mut new_u = vec![0u8; s];
        fill_pattern(&mut new_u, idx_u, 1700);
        plan.update_parity(idx_u as u32, &old_u, &new_u, &mut parity, &mut scratch)
            .expect("update_parity 65537+4");
        data[idx_u] = &new_u;

        // Erase 4 shards (including updated shard) and recover.
        let lost = [0usize, 12_345usize, 32_768usize, 65_536usize];
        let mut d_in: Vec<Option<&[u8]>> = data.iter().copied().map(Some).collect();
        let mut d_out: Vec<Option<Vec<u8>>> = (0..k).map(|_| None).collect();
        for &idx in &lost {
            d_in[idx] = None;
            d_out[idx] = Some(vec![0u8; s]);
        }
        let p_in: Vec<Option<&[u8]>> = parity.iter().map(|v| Some(v.as_slice())).collect();
        plan.decode(&d_in, &p_in, &mut d_out, &mut scratch)
            .expect("decode 65537+4");
        for &idx in &lost {
            assert_eq!(d_out[idx].as_deref().unwrap(), data[idx]);
        }
    }
    println!("[PASS] Stage 5: Tower GF(2^16) 300+20 S=1026 B & GF(2^32) 65537+4 S=132 B encode/update/decode");
}

fn main() {
    println!("Cheetah-RS Rust v2.2.0 demo (detected ISA: {})", detected_isa());
    stage1_solana_agave();
    stage2_single_update_parity();
    stage3_batch_update_parity();
    stage4_storage_shard_ec();
    stage5_tower_gf16_and_gf32();
    println!("ALL 5 STAGES PASSED!");
}
