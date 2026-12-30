#!/usr/bin/env python3
"""Unified 5-stage end-to-end Cheetah-RS 3.0.0 (CHEETAH_2.0) Python codec demo.

Run from `bindings/python/` (with `cheetah_rs` installed):
    python3 examples/codec.py
    python3 -O examples/codec.py
"""

from __future__ import annotations

import sys
import cheetah_rs as cheetah


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(f"codec example check failed: {message}")


def _pattern(shard_idx: int, length: int, salt: int) -> bytes:
    return bytes(((shard_idx * 37) ^ (j * 13 + salt)) & 0xFF for j in range(length))


def stage1_solana_agave() -> None:
    k, r = 32, 32
    plan = cheetah.Plan(k, r, hint_shard_bytes=1228)
    _require(plan.granularity == 1, f"expected granularity 1, got {plan.granularity}")

    for s, off in ((923, 1), (987, 3), (1228, 7)):
        slabs = [cheetah.AlignedBuffer(off + s + 8) for _ in range(k + r)]
        views = [memoryview(slabs[i])[off : off + s] for i in range(k + r)]
        try:
            for i in range(k):
                views[i][:] = _pattern(i, s, s)
            data_v = views[:k]
            par_v = views[k:]
            plan.encode_into(data_v, par_v)
            _require(plan.verify(data_v, par_v) is True, f"Stage 1 verify failed for S={s}")
            golden = [v.tobytes() for v in views]

            erased = [(i % 2 == 0) if i < k else ((i - k) % 2 == 1) for i in range(k + r)]
            shards = [None if erased[i] else views[i] for i in range(k + r)]
            rec_all = plan.recover(shards, erased, recover_all=True)
            _require(rec_all == golden, f"Stage 1 recover_all mismatch for S={s}")
        finally:
            for v in views:
                v.release()
    print("[PASS] Stage 1: Solana Agave 32+32 unaligned S in {923, 987, 1228} B encode/verify/recover")


def stage2_unsorted_duplicate_update_parity() -> None:
    k, r, s = 32, 32, 1228
    plan = cheetah.Plan(k, r)
    _require(
        plan.scratch_bytes(s, cheetah.OpMask.UPDATE, 4) == 0,
        "expected 0 B update scratch on GF(2^8) 32+32",
    )

    data = [bytearray(_pattern(i, s, 400)) for i in range(k)]
    parity = [bytearray(s) for _ in range(r)]
    plan.encode_into(data, parity)

    old2 = bytes(data[2])
    mid2 = _pattern(2, s, 1001)
    fin2 = _pattern(2, s, 1005)
    delta9 = _pattern(9, s, 1002)
    old19 = bytes(data[19])
    new19 = _pattern(19, s, 1003)

    # Unsorted + duplicate-index updates are auto-sorted and wave-coalesced!
    batch = [
        (19, old19, new19),
        cheetah.ParityUpdate.replace(2, old2, mid2),
        cheetah.ParityUpdate.delta(9, delta9),
        cheetah.ParityUpdate.replace(2, mid2, fin2),
    ]
    plan.update_parity(batch, parity)
    data[2] = bytearray(fin2)
    for j in range(s):
        data[9][j] ^= delta9[j]
    data[19] = bytearray(new19)
    _require([bytes(p) for p in parity] == plan.encode(data), "Stage 2 update_parity mismatch")
    print("[PASS] Stage 2: Auto-sorted & duplicate-coalesced update_parity on 32+32 S=1228 B")


def stage3_storage_shard_ec_and_collaborative_irs() -> None:
    k, r, s = 16, 6, 987
    plan = cheetah.Plan(k, r)
    data = [_pattern(i, s, 500) for i in range(k)]
    parity = plan.encode(data)

    # Standard 2*e + s <= R: 2 silent errors + 2 erasures = 6 <= 6
    shards = [bytearray(x) for x in (*data, *parity)]
    shards[3][17] ^= 0xA5
    shards[k + 2][55] ^= 0x3C
    erased = [i in (0, k + 5) for i in range(k + r)]
    shards[0] = bytearray(s)
    shards[k + 5] = bytearray(s)

    rep_loc = plan.locate(shards, erased)
    _require(
        rep_loc.error_indices == (3, k + 2) and rep_loc.num_erasures == 2,
        f"Stage 3 locate unexpected report: {rep_loc}",
    )

    rep = plan.correct_into(shards, erased, flags=cheetah.CorrectFlags.ALL)
    _require(rep == rep_loc, f"Stage 3 correct_into report mismatch: {rep} != {rep_loc}")
    _require([bytes(x) for x in shards[:k]] == data, "Stage 3 repaired data mismatch")
    _require([bytes(x) for x in shards[k:]] == parity, "Stage 3 repaired parity mismatch")

    # Opt-in Collaborative IRS: 5 random multi-byte corruptions on 10+6 (e = 5 <= R - 1)!
    plan10 = cheetah.Plan(10, 6)
    d10 = [_pattern(i, 512, 810) for i in range(10)]
    p10 = plan10.encode(d10)
    sh10 = [bytearray(x) for x in (*d10, *p10)]
    for idx in (1, 3, 6, 9, 12):
        for b in range(0, 512, 7):
            sh10[idx][b] ^= ((idx * 29 + b * 17 + 3) & 0xFF) or 1
    rep10 = plan10.correct_into(
        sh10, flags=cheetah.CorrectFlags.ALL | cheetah.CorrectFlags.COLLABORATIVE_IRS
    )
    _require(rep10.error_indices == (1, 3, 6, 9, 12), f"Stage 3 IRS indices mismatch: {rep10}")
    _require([bytes(x) for x in sh10[:10]] == d10, "Stage 3 IRS repaired data mismatch")
    print("[PASS] Stage 3: Shard-EC Verify-Then-Commit + Collaborative IRS (10+6 e=5)")


def stage4_philch16_and_shared_thread_pool() -> None:
    with cheetah.ThreadPool(4) as pool:
        plan_a = cheetah.Plan(300, 20, pool=pool)
        plan_b = cheetah.Plan(64, 16, pool=pool)
        _require(
            plan_a.engine == cheetah.Engine.PHILCH16 and plan_a.granularity == 2,
            f"Stage 4 unexpected engine/granularity: {plan_a.engine}, {plan_a.granularity}",
        )
        s = 1026
        sc = cheetah.Scratch.for_plan(plan_a, s)
        data = [_pattern(i, s, 900) for i in range(300)]
        parity = plan_a.encode(data, workspace=sc)
        _require(plan_a.verify(data, parity, workspace=sc) is True, "Stage 4 plan_a verify failed")

        erased = [i < 20 for i in range(320)]
        shards = [
            None if erased[i] else (data[i] if i < 300 else parity[i - 300]) for i in range(320)
        ]
        _require(plan_a.recover(shards, erased, workspace=sc) == data, "Stage 4 recover mismatch")

        d_b = [_pattern(i, 512, 901) for i in range(64)]
        p_b = plan_b.encode(d_b)
        _require(plan_b.verify(d_b, p_b) is True, "Stage 4 plan_b verify failed")
    print("[PASS] Stage 4: PhiLCH16 300+20 S=1026 B + shared ThreadPool across multiple Plans")


def stage5_philch32_extreme_scale() -> None:
    k, r, s = 65537, 4, 132
    with cheetah.Plan(k, r, num_threads=4) as plan:
        _require(
            plan.engine == cheetah.Engine.PHILCH32 and plan.granularity == 4,
            f"Stage 5 expected PhiLCH32 gran=4, got {plan.engine}, {plan.granularity}",
        )
        zero = cheetah.AlignedBuffer(s, fill=0)
        d7 = cheetah.AlignedBuffer.from_bytes(_pattern(7, s, 707))
        d65536 = cheetah.AlignedBuffer.from_bytes(_pattern(65536, s, 708))
        data = [d7 if i == 7 else (d65536 if i == 65536 else zero) for i in range(k)]
        parity = cheetah.alloc_shards(r, s)
        sc = cheetah.Scratch.for_plan(plan, s)

        plan.encode_into(data, parity, workspace=sc)
        _require(plan.verify(data, parity, workspace=sc) is True, "Stage 5 verify failed")

        erased = [i in (7, 65536) for i in range(k + r)]
        rec7 = cheetah.AlignedBuffer(s)
        rec_last = cheetah.AlignedBuffer(s)
        shards = [
            rec7
            if i == 7
            else (rec_last if i == 65536 else (data[i] if i < k else parity[i - k]))
            for i in range(k + r)
        ]
        plan.recover_into(shards, erased, workspace=sc)
        _require(rec7.tobytes() == d7.tobytes(), "Stage 5 shard 7 recovery mismatch")
        _require(rec_last.tobytes() == d65536.tobytes(), "Stage 5 shard 65536 recovery mismatch")
    print("[PASS] Stage 5: PhiLCH32 65537+4 S=132 B (N > 65536) encode/verify/recover")


def main() -> int:
    print(
        f"Cheetah-RS Python v{cheetah.__version__} (CHEETAH_2.0, ISA: {cheetah.detected_isa().name})"
    )
    stage1_solana_agave()
    stage2_unsorted_duplicate_update_parity()
    stage3_storage_shard_ec_and_collaborative_irs()
    stage4_philch16_and_shared_thread_pool()
    stage5_philch32_extreme_scale()
    print("ALL PYTHON CODEC STAGES PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
