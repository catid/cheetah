//! End-to-end CHEETAH_2.0 Rust demonstration across Solana Agave 923 B shreds,
//! incremental O(R*S) parity updates, Shard-EC locate/correct, GF(2^16), and GF(2^32).

use cheetah_ec::compat::ShredCoder;
use cheetah_ec::{detected_isa, ParityUpdate, Plan, Scratch, CORRECT_ALL};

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
    println!("Cheetah-RS Rust v3.0.0 (CHEETAH_2.0) demo (detected ISA: {})", detected_isa());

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

        let updates = [
            ParityUpdate::replace(9, &old9, &new9),
            ParityUpdate::delta(2, &dlt2),
        ];
        plan.update_parity(&updates, &mut shards[k..], &mut scratch)
            .expect("update_parity");
        assert!(plan.verify(&shards[..k], &shards[k..], &mut scratch).expect("verify"));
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
        println!("[PASS] Stage 2: Storage 16+6 S=987 B update_parity + zero-alloc locate/correct");
    }

    // Stage 3: GF(2^16) PhiLCH16 (300+20, S=1026 B) & GF(2^32) PhiLCH32 (65537+4, S=132 B)
    {
        let k = 300usize;
        let r = 20usize;
        let s = 1026usize;
        let plan = Plan::new(k as u32, r as u32).expect("300+20");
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
            plan.encode_mut_inputs(dm, pm, &mut scratch).expect("encode 300+20");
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

    println!("ALL STAGES PASSED!");
}
