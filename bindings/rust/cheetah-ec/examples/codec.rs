//! End-to-end CHEETAH_2.0 Rust demonstration across Solana Agave 923 B shreds,
//! unsorted + duplicate-index incremental O(R*S) parity updates, Shard-EC locate/correct,
//! GF(2^16) PhiLCH16, and GF(2^32) PhiLCH32 (N > 65,536).

use purrfec_cheetah::compat::ShredCoder;
use purrfec_cheetah::{detected_isa, Engine, ParityUpdate, Plan, Scratch, CORRECT_ALL};

fn fill_pattern(buf: &mut [u8], idx: usize, salt: u64) {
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

fn main() {
    println!(
        "Cheetah-RS Rust v3.0.0 (CHEETAH_2.0) demo (detected ISA: {})",
        detected_isa()
    );

    // Stage 1: Solana Agave 32+32 at S = 923 B
    {
        let coder = ShredCoder::new(32, 32).expect("ShredCoder 32+32");
        let s = 923usize;
        let mut stripe: Vec<Vec<u8>> = (0..64)
            .map(|i| {
                let mut v = vec![0u8; s];
                if i < 32 {
                    fill_pattern(&mut v, i, 100);
                }
                v
            })
            .collect();
        coder.encode(&mut stripe).expect("encode");
        assert!(coder.verify(&stripe).expect("verify"));
        let golden = stripe.clone();

        let mut erased = [false; 64];
        for i in (0..64).step_by(2) {
            erased[i] = true;
            stripe[i].fill(0);
        }
        coder
            .recover_in_place(&mut stripe, &erased, true)
            .expect("recover_in_place");
        assert_eq!(stripe, golden);
        println!("[PASS] Stage 1: Solana Agave 32+32 S=923 B encode/verify/recover");
    }

    // Stage 2: Unsorted + duplicate-index incremental parity updates + Shard-EC on 16+6 @ S=987 B
    {
        let k = 16usize;
        let r = 6usize;
        let s = 987usize;
        let plan = Plan::new(k as u32, r as u32).expect("16+6");
        let mut scratch = Scratch::for_plan(&plan, s).expect("scratch");

        let mut shards: Vec<Vec<u8>> = (0..(k + r))
            .map(|i| {
                let mut v = vec![0u8; s];
                if i < k {
                    fill_pattern(&mut v, i, 200);
                }
                v
            })
            .collect();
        {
            let (dm, pm) = shards.split_at_mut(k);
            plan.encode_mut_inputs(dm, pm, &mut scratch).expect("encode");
        }

        let old9 = shards[9].clone();
        let mut new9 = vec![0u8; s];
        fill_pattern(&mut new9, 9, 1200);
        shards[9].copy_from_slice(&new9);

        let mut dlt2 = vec![0u8; s];
        fill_pattern(&mut dlt2, 2, 1300);
        for (dst, &d) in shards[2].iter_mut().zip(dlt2.iter()) {
            *dst ^= d;
        }

        // Second (duplicate-index) delta folded onto shard 9 in the same batch!
        let mut dlt9_dup = vec![0u8; s];
        fill_pattern(&mut dlt9_dup, 9, 1400);
        for (dst, &d) in shards[9].iter_mut().zip(dlt9_dup.iter()) {
            *dst ^= d;
        }

        let updates = [
            ParityUpdate::replace(9, &old9, &new9),
            ParityUpdate::delta(2, &dlt2),
            ParityUpdate::delta(9, &dlt9_dup),
        ];
        plan.update_parity(&updates, &mut shards[k..], &mut scratch)
            .expect("update_parity");
        assert!(plan
            .verify(&shards[..k], &shards[k..], &mut scratch)
            .expect("verify"));
        let golden = shards.clone();

        // Corrupt 2 shards and locate + correct with zero heap allocations!
        shards[3][42] ^= 0xFF;
        shards[k + 4][s - 1] ^= 0xA5;
        {
            let loc = plan.locate(&shards, &[], &mut scratch).expect("locate");
            assert_eq!(loc.error_indices, &[3, (k + 4) as u32]);
        }
        {
            let rep = plan
                .correct(&mut shards, &[], CORRECT_ALL, &mut scratch)
                .expect("correct");
            assert_eq!(rep.error_indices, &[3, (k + 4) as u32]);
        }
        assert_eq!(shards, golden);
        println!(
            "[PASS] Stage 2: Storage 16+6 S=987 B unsorted+duplicate update_parity + zero-alloc locate/correct"
        );
    }

    // Stage 3: GF(2^16) PhiLCH16 (300+20, S=1026 B)
    {
        let k = 300usize;
        let r = 20usize;
        let s = 1026usize;
        let plan = Plan::new(k as u32, r as u32).expect("300+20");
        assert_eq!(plan.engine(), Engine::PhiLch16);
        assert_eq!(plan.granularity(), 2);
        let mut scratch = Scratch::for_plan(&plan, s).expect("scratch");
        let mut shards: Vec<Vec<u8>> = (0..(k + r))
            .map(|i| {
                let mut v = vec![0u8; s];
                if i < k {
                    fill_pattern(&mut v, i, 600);
                }
                v
            })
            .collect();
        {
            let (dm, pm) = shards.split_at_mut(k);
            plan.encode_mut_inputs(dm, pm, &mut scratch)
                .expect("encode 300+20");
        }
        let golden = shards.clone();
        let mut erased = vec![false; k + r];
        for idx in (0..10).map(|t| t * 29) {
            erased[idx] = true;
            shards[idx].fill(0);
        }
        plan.recover(&mut shards, &erased, false, &mut scratch)
            .expect("recover 300+20");
        assert_eq!(shards, golden);
        println!("[PASS] Stage 3: PhiLCH16 300+20 S=1026 B encode/recover");
    }

    // Stage 4: GF(2^32) PhiLCH32 (65537+4, S=132 B, N = 65,541 > 65,536)
    {
        let k = 65_537usize;
        let r = 4usize;
        let n = k + r;
        let s = 132usize;
        let plan = Plan::new(k as u32, r as u32).expect("65537+4");
        assert_eq!(plan.engine(), Engine::PhiLch32);
        assert_eq!(plan.granularity(), 4);
        let mut scratch = Scratch::for_plan(&plan, s).expect("scratch 65537+4");

        let mut flat = vec![0u8; n * s];
        for i in 0..k {
            fill_pattern(&mut flat[i * s..(i + 1) * s], i, 900);
        }
        {
            let mut slices: Vec<&mut [u8]> = flat.chunks_exact_mut(s).collect();
            let (dm, pm) = slices.split_at_mut(k);
            plan.encode_mut_inputs(dm, pm, &mut scratch)
                .expect("encode 65537+4");
        }

        // Incremental parity update on shard 65,536 followed by verify + 4-erasure recovery
        let mut delta = vec![0u8; s];
        fill_pattern(&mut delta, 65_536, 1900);
        for (dst, &d) in flat[65_536 * s..65_537 * s].iter_mut().zip(delta.iter()) {
            *dst ^= d;
        }
        {
            let mut parity_slices: Vec<&mut [u8]> = flat[k * s..].chunks_exact_mut(s).collect();
            let upd = [ParityUpdate::delta(65_536, &delta)];
            plan.update_parity(&upd, &mut parity_slices, &mut scratch)
                .expect("update_parity 65537+4");
        }
        {
            let ro_slices: Vec<&[u8]> = flat.chunks_exact(s).collect();
            assert!(plan
                .verify(&ro_slices[..k], &ro_slices[k..], &mut scratch)
                .expect("verify 65537+4"));
        }

        let lost_indices = [0usize, 1024, 65_536, k + 2];
        let saved: Vec<Vec<u8>> = lost_indices
            .iter()
            .map(|&idx| flat[idx * s..(idx + 1) * s].to_vec())
            .collect();
        let mut erased = vec![false; n];
        for &idx in &lost_indices {
            erased[idx] = true;
            flat[idx * s..(idx + 1) * s].fill(0);
        }
        {
            let mut slices: Vec<&mut [u8]> = flat.chunks_exact_mut(s).collect();
            plan.recover(&mut slices, &erased, true, &mut scratch)
                .expect("recover 65537+4");
        }
        for (&idx, expected) in lost_indices.iter().zip(saved.iter()) {
            assert_eq!(&flat[idx * s..(idx + 1) * s], expected.as_slice());
        }
        println!("[PASS] Stage 4: PhiLCH32 65537+4 S=132 B encode/update_parity/verify/recover");
    }

    println!("ALL STAGES PASSED!");
}
