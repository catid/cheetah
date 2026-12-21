#!/usr/bin/env python3
"""Unified 5-stage end-to-end Cheetah-RS 3.0.0 (CHEETAH_2.0) Python codec demo.

Run from `bindings/python/` (with `cheetah_rs` installed):
    python3 examples/codec.py
"""

from __future__ import annotations

import sys
import cheetah_rs as cheetah


def _pattern(shard_idx: int, length: int, salt: int) -> bytes:
    return bytes(((shard_idx * 37) ^ (j * 13 + salt)) & 0xFF for j in range(length))


def stage1_solana_agave() -> None:
    k, r = 32, 32
    plan = cheetah.Plan(k, r, hint_shard_bytes=1228)
    assert plan.granularity == 1

    for s, off in ((923, 1), (987, 3), (1228, 7)):
        slabs = [cheetah.AlignedBuffer(off + s + 8) for _ in range(k + r)]
        views = [memoryview(slabs[i])[off : off + s] for i in range(k + r)]
        try:
            for i in range(k):
                views[i][:] = _pattern(i, s, s)
            data_v = views[:k]
            par_v = views[k:]
            plan.encode_into(data_v, par_v)
            assert plan.verify(data_v, par_v) is True
            golden = [v.tobytes() for v in views]

            erased = [(i % 2 == 0) if i < k else ((i - k) % 2 == 1) for i in range(k + r)]
            shards = [None if erased[i] else views[i] for i in range(k + r)]
            rec_all = plan.recover(shards, erased, recover_all=True)
            assert rec_all == golden
        finally:
            for v in views:
                v.release()
    print("[PASS] Stage 1: Solana Agave 32+32 unaligned S in {923, 987, 1228} B encode/verify/recover")


def stage2_unsorted_duplicate_update_parity() -> None:
    k, r, s = 32, 32, 1228
    plan = cheetah.Plan(k, r)
    assert plan.scratch_bytes(s, cheetah.OpMask.UPDATE, 4) == 0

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
    assert [bytes(p) for p in parity] == plan.encode(data)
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
    assert rep_loc.error_indices == (3, k + 2) and rep_loc.num_erasures == 2

    rep = plan.correct_into(shards, erased, flags=cheetah.CorrectFlags.ALL)
    assert rep == rep_loc
    assert [bytes(x) for x in shards[:k]] == data
    assert [bytes(x) for x in shards[k:]] == parity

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
    assert rep10.error_indices == (1, 3, 6, 9, 12)
    assert [bytes(x) for x in sh10[:10]] == d10
    print("[PASS] Stage 3: Shard-EC Verify-Then-Commit + Collaborative IRS (10+6 e=5)")


def stage4_philch16_and_shared_thread_pool() -> None:
    with cheetah.ThreadPool(4) as pool:
        plan_a = cheetah.Plan(300, 20, pool=pool)
        plan_b = cheetah.Plan(64, 16, pool=pool)
        assert plan_a.engine == cheetah.Engine.PHILCH16 and plan_a.granularity == 2
        s = 1026
        sc = cheetah.Scratch.for_plan(plan_a, s)
        data = [_pattern(i, s, 900) for i in range(300)]
        parity = plan_a.encode(data, workspace=sc)
        assert plan_a.verify(data, parity, workspace=sc) is True

        erased = [i < 20 for i in range(320)]
        shards = [None if erased[i] else (data[i] if i < 300 else parity[i - 300]) for i in range(320)]
        assert plan_a.recover(shards, erased, workspace=sc) == data

        d_b = [_pattern(i, 512, 901) for i in range(64)]
        p_b = plan_b.encode(d_b)
        assert plan_b.verify(d_b, p_b) is True
    print("[PASS] Stage 4: PhiLCH16 300+20 S=1026 B + shared ThreadPool across multiple Plans")


def main() -> int:
    print(
        f"Cheetah-RS Python v{cheetah.__version__} (CHEETAH_2.0, ISA: {cheetah.detected_isa().name})"
    )
    stage1_solana_agave()
    stage2_unsorted_duplicate_update_parity()
    stage3_storage_shard_ec_and_collaborative_irs()
    stage4_philch16_and_shared_thread_pool()
    print("ALL PYTHON CODEC STAGES PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
