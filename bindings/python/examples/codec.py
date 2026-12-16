#!/usr/bin/env python3
"""Unified 5-stage end-to-end Cheetah-RS v1.1 Python codec demo.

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
    codec = cheetah.Codec(k, r, 1228)
    assert codec.shard_granularity == 1

    for s, off in ((923, 1), (987, 3), (1228, 7)):
        slabs = [cheetah.AlignedBuffer(off + s + 8) for _ in range(k + r)]
        views = [memoryview(slabs[i])[off : off + s] for i in range(k + r)]
        try:
            for i in range(k):
                views[i][:] = _pattern(i, s, s)
            data_v = views[:k]
            par_v = views[k:]
            codec.encode_into(data_v, par_v)
            assert codec.verify(data_v, par_v) is True
            golden = [v.tobytes() for v in views]

            # Erase 32 mixed shreds (16 data + 16 parity) and recover.
            in_d = [None if (i % 2 == 0) else data_v[i] for i in range(k)]
            in_p = [None if (j % 2 == 1) else par_v[j] for j in range(r)]
            rec_d, rec_p = codec.decode_all(in_d, in_p)
            assert rec_d == golden[:k]
            assert rec_p == golden[k:]
        finally:
            for v in views:
                v.release()
    print("[PASS] Stage 1: Solana Agave 32+32 unaligned S in {923, 987, 1228} B encode/verify/decode")


def stage2_single_update_parity() -> None:
    k, r, s = 32, 32, 1228
    codec = cheetah.Codec(k, r, s)
    assert codec.update_workspace_bytes(s, 1) == 0

    data = [bytearray(_pattern(i, s, 200)) for i in range(k)]
    parity = [bytearray(s) for _ in range(r)]
    codec.encode_into(data, parity)

    old7 = bytes(data[7])
    new7 = _pattern(7, s, 999)
    codec.update_parity(7, old7, new7, parity)
    data[7] = bytearray(new7)
    assert [bytes(p) for p in parity] == codec.encode(data)

    delta7 = _pattern(77, s, 333)
    codec.update_parity_delta(7, delta7, parity)
    for j in range(s):
        data[7][j] ^= delta7[j]
    assert [bytes(p) for p in parity] == codec.encode(data)
    print("[PASS] Stage 2: Single-shard update_parity & update_parity_delta on 32+32 S=1228 B")


def stage3_batch_update_parity() -> None:
    k, r, s = 32, 32, 1228
    codec = cheetah.Codec(k, r, s)
    assert codec.update_workspace_bytes(s, 4) == 0

    data = [bytearray(_pattern(i, s, 400)) for i in range(k)]
    parity = [bytearray(s) for _ in range(r)]
    codec.encode_into(data, parity)

    old2 = bytes(data[2])
    new2 = _pattern(2, s, 1001)
    delta9 = _pattern(9, s, 1002)
    old19 = bytes(data[19])
    new19 = _pattern(19, s, 1003)
    delta31 = _pattern(31, s, 1004)

    batch = [
        cheetah.ParityUpdate.replace(2, old2, new2),
        (9, delta9),
        (19, old19, new19),
        cheetah.ParityUpdate.from_delta(31, delta31),
    ]
    codec.update_parity_batch(batch, parity)
    data[2] = bytearray(new2)
    for j in range(s):
        data[9][j] ^= delta9[j]
    data[19] = bytearray(new19)
    for j in range(s):
        data[31][j] ^= delta31[j]
    assert [bytes(p) for p in parity] == codec.encode(data)
    print("[PASS] Stage 3: Fused U=4 mixed REPLACE+DELTA update_parity_batch at {2, 9, 19, 31}")


def stage4_storage_shard_ec() -> None:
    k, r, s, off = 16, 6, 987, 3
    codec = cheetah.Codec(k, r, s)
    slabs = [cheetah.AlignedBuffer(off + s + 8) for _ in range(k + r)]
    views = [memoryview(slabs[i])[off : off + s] for i in range(k + r)]
    try:
        for i in range(k):
            views[i][:] = _pattern(i, s, 500)
        codec.encode_into(views[:k], views[k:])
        golden = [v.tobytes() for v in views]

        views[3][42] ^= 0xFF
        views[k + 4][s - 1] ^= 0xA5
        assert codec.verify(views[:k], views[k:]) is False
        loc = codec.locate(views[:k], views[k:])
        assert loc.error_indices == (3, k + 4)
        rep = codec.correct_into(views[:k], views[k:], flags=cheetah.CorrectFlags.ALL)
        assert rep.error_indices == (3, k + 4)
        assert [v.tobytes() for v in views] == golden
    finally:
        for v in views:
            v.release()
    print("[PASS] Stage 4: Storage 16+6 Shard-EC S=987 B unaligned verify -> locate -> correct")


def stage5_tower_gf16_and_gf32() -> None:
    # GF(2^16): 300+20, g=2, S=1026 B
    c16 = cheetah.Codec(300, 20, 1026)
    assert c16.shard_granularity == 2
    d16 = [bytearray(_pattern(i, 1026, 600)) for i in range(300)]
    p16 = [bytearray(1026) for _ in range(20)]
    c16.encode_into(d16, p16)

    old5 = bytes(d16[5])
    new5 = _pattern(5, 1026, 1600)
    c16.update_parity(5, old5, new5, p16)
    d16[5] = bytearray(new5)

    lost16 = [t * 29 for t in range(10)]
    in_d16 = [None if i in lost16 else d16[i] for i in range(300)]
    rec16 = c16.decode(in_d16, p16)
    for idx in lost16:
        assert rec16[idx] == bytes(d16[idx])

    # GF(2^32): 65537+4, g=4, S=132 B
    k32, r32, s32 = 65537, 4, 132
    c32 = cheetah.Codec(k32, r32, s32)
    assert c32.shard_granularity == 4
    # Fill fast deterministic pattern across 65,537 x 132 B (~8.65 MiB)
    base_pat = bytearray(_pattern(1, s32, 700))
    backing = bytearray(k32 * s32)
    mv = memoryview(backing)
    d32 = [mv[i * s32 : (i + 1) * s32] for i in range(k32)]
    try:
        for i in range(k32):
            base_pat[0] = i & 0xFF
            base_pat[1] = (i >> 8) & 0xFF
            base_pat[2] = (i >> 16) & 0xFF
            d32[i][:] = base_pat
        p32 = [bytearray(s32) for _ in range(r32)]
        c32.encode_into(d32, p32)

        idx_u = 12345
        old_u = d32[idx_u].tobytes()
        new_u = _pattern(idx_u, s32, 1700)
        c32.update_parity(idx_u, old_u, new_u, p32)
        d32[idx_u][:] = new_u

        lost32 = {0, idx_u, 32768, 65536}
        in_d32 = [None if i in lost32 else d32[i] for i in range(k32)]
        rec32 = c32.decode(in_d32, p32)
        for idx in lost32:
            assert rec32[idx] == d32[idx].tobytes()
    finally:
        for view in d32:
            view.release()
        mv.release()
    print("[PASS] Stage 5: Tower GF(2^16) 300+20 S=1026 B & GF(2^32) 65537+4 S=132 B encode/update/decode")


def main() -> int:
    print(
        f"Cheetah-RS Python v{cheetah.__version__} demo "
        f"(detected ISA: {cheetah.detected_isa().name}, "
        f"supported: {[i.name for i in cheetah.supported_isas()]})"
    )
    stage1_solana_agave()
    stage2_single_update_parity()
    stage3_batch_update_parity()
    stage4_storage_shard_ec()
    stage5_tower_gf16_and_gf32()
    print("ALL 5 STAGES PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
