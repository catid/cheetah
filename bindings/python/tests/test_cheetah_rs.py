from __future__ import annotations

import ast
from collections.abc import Sequence as AbcSequence
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import importlib.util
import json
import mmap
import os
from pathlib import Path
import subprocess
import sys
import threading
import tracemalloc
from typing import List, Optional

import pytest
import cheetah_rs as cheetah


def _make_shards(count: int, shard_bytes: int, seed: int = 1) -> List[bytes]:
    out: List[bytes] = []
    for i in range(count):
        out.append(
            bytes(((i * 73 + j * 29 + seed * 17 + (j >> 5)) & 0xFF) for j in range(shard_bytes))
        )
    return out


def _flip_byte(buf: bytes, offset: int, mask: int = 0xA5) -> bytes:
    b = bytearray(buf)
    b[offset] ^= mask
    return bytes(b)


def test_metadata_and_diagnostics():
    assert cheetah.VERSION_INFO == (3, 1, 0)
    assert cheetah.__version__ == "3.1.0"
    assert cheetah.API_VERSION == 2
    assert cheetah.HAS_SHARD_EC is True
    assert cheetah.ALIGNMENT == 64
    assert cheetah.alignment() == 64
    assert cheetah.MAX_SHARDS == 16_777_216
    assert cheetah.SPIN_HOLD_OFF == 0xFFFFFFFF

    # Removed legacy CHEETAH_1.x symbols must not exist
    for removed in ("GRANULARITY", "is_supported", "DataCorruptedError", "UpdateKind", "DecodeFlags"):
        assert not hasattr(cheetah, removed)

    isa = cheetah.detected_isa()
    sup = cheetah.supported_isas()
    assert isa in sup
    assert cheetah.CpuIsa.SCALAR in sup
    assert cheetah.isa_name(isa) != "UNKNOWN_ISA"
    assert cheetah.isa_name(cheetah.CpuIsa.NEON_SHA3) == "NEON_SHA3"
    assert cheetah.isa_name(cheetah.CpuIsa.SVE2) == "SVE2"
    assert cheetah.isa_name(cheetah.CpuIsa.WASM_SIMD128) == "WASM_SIMD128"
    assert cheetah.engine_name(cheetah.Engine.PHILCH16) == "PHILCH16"
    assert cheetah.engine_name(cheetah.Engine.PHILCH32) == "PHILCH32"

    for res in cheetah.Result:
        s = cheetah.result_string(res)
        assert s.startswith("CHEETAH_") and s != "CHEETAH_UNKNOWN_RESULT"


def test_aligned_buffer_and_scratch_protocol():
    buf0 = cheetah.AlignedBuffer(0)
    assert len(buf0) == 0 and buf0.nbytes == 0 and buf0.is_aligned is True
    assert buf0.address % 64 == 0
    assert buf0.tobytes() == b""

    buf = cheetah.alloc_aligned(1408, fill=0x5A)
    assert len(buf) == 1408 and buf.is_aligned is True and buf.address % 64 == 0
    assert buf.tobytes() == b"\x5A" * 1408
    buf.fill(0x11)
    assert buf.tobytes() == b"\x11" * 1408

    cp = cheetah.AlignedBuffer.from_bytes(b"hello cheetah 2.0")
    assert cp.is_aligned and cp.tobytes() == b"hello cheetah 2.0"

    # P2 #19: AlignedBuffer.from_bytes is positional-only (METH_O | METH_CLASS)
    with pytest.raises(TypeError):
        cheetah.AlignedBuffer.from_bytes(data=b"keyword rejected")  # type: ignore[call-arg]

    plan = cheetah.Plan(10, 4)
    sc = cheetah.Scratch.for_plan(plan, 1408)
    assert sc.nbytes == plan.scratch_bytes(1408, cheetah.OpMask.ALL, 10)
    assert sc.buffer.is_aligned


def test_correct_bytes_1byte_shards_preserves_cpython_singletons():
    """W4-P0-18: Plan.correct() on 1-byte shards MUST NOT mutate CPython's cached 1-byte singletons."""
    singleton_00 = bytes([0x00])
    singleton_01 = bytes([0x01])
    singleton_5a = bytes([0x5A])
    singleton_ff = bytes([0xFF])
    ids_before = (id(singleton_00), id(singleton_01), id(singleton_5a), id(singleton_ff))
    assert (id(bytes([0x00])), id(bytes([0x01])), id(bytes([0x5A])), id(bytes([0xFF]))) == ids_before

    plan = cheetah.Plan(4, 6, engine=cheetah.Engine.DIRECT)
    assert plan.granularity == 1
    data = [singleton_00, singleton_01, singleton_5a, singleton_ff]
    parity = plan.encode(data)
    assert plan.verify(data, parity) is True

    # Corrupt shards[0] (holding singleton_ff -> repaired to 0x00) and shards[1] (holding singleton_00 -> repaired to 0x01)
    # plus erase shards[2]. If correct_bytes passed interned PyBytes pointers to C, singleton_ff and singleton_00
    # would be overwritten in-place across the entire Python interpreter!
    damaged: List[Optional[bytes]] = [
        singleton_ff,
        singleton_00,
        None,
        singleton_ff,
        *parity,
    ]
    repaired, rep = plan.correct(damaged, flags=cheetah.CorrectFlags.ALL)
    assert rep.error_indices == (0, 1)
    assert rep.num_errors == 2 and rep.num_erasures == 1
    assert repaired == [*data, *parity]
    for out_b in repaired:
        assert out_b is not None and id(out_b) not in ids_before

    # Verify global 1-byte singletons have identical ids and completely uncorrupted byte values!
    assert (id(bytes([0x00])), id(bytes([0x01])), id(bytes([0x5A])), id(bytes([0xFF]))) == ids_before
    assert singleton_00[0] == 0x00 and b"\x00"[0] == 0x00
    assert singleton_01[0] == 0x01 and b"\x01"[0] == 0x01
    assert singleton_5a[0] == 0x5A and b"\x5a"[0] == 0x5A
    assert singleton_ff[0] == 0xFF and b"\xff"[0] == 0xFF


def test_aligned_buffer_resize_close_export_and_fill_guards():
    """W4-P0-19: AlignedBuffer resize/reinit/close/export guards and concurrent fill safety."""
    buf = cheetah.AlignedBuffer(128, fill=0xAA)
    assert buf.closed is False and buf.nbytes == 128

    # Grow preserving prefix and filling trailing bytes
    buf.resize(256, fill=0x55)
    assert buf.nbytes == 256 and buf.is_aligned
    assert buf.tobytes() == (b"\xAA" * 128) + (b"\x55" * 128)

    # Shrink and re-grow: newly re-exposed bytes must be freshly filled (never stale)
    buf.resize(64)
    assert buf.nbytes == 64 and buf.tobytes() == b"\xAA" * 64
    buf.resize(160)
    assert buf.nbytes == 160 and buf.tobytes() == (b"\xAA" * 64) + (b"\x00" * 96)

    # Active memoryview export blocks resize, __init__, fill, and close (R2-P0-18)
    mv = memoryview(buf)
    try:
        with pytest.raises(BufferError):
            buf.resize(320)
        with pytest.raises(BufferError):
            buf.__init__(320)  # type: ignore[misc]
        with pytest.raises(BufferError):
            buf.fill(0x22)
        with pytest.raises(BufferError):
            buf.close()
    finally:
        mv.release()

    buf.close()
    assert buf.closed is True and len(buf) == 0 and buf.nbytes == 0
    buf.close()  # idempotent
    with pytest.raises(ValueError):
        memoryview(buf)
    with pytest.raises(ValueError):
        buf.tobytes()
    with pytest.raises(ValueError):
        buf.fill(0)
    with pytest.raises(ValueError):
        buf.resize(64)

    # R2-P0-18: Concurrent fill() (exclusive GIL-released memset) vs fill/tobytes/resize/close
    # must never data-race, tear tobytes() snapshots, or UAF.
    for round_idx in range(12):
        do_close = (round_idx % 2) == 1
        shared = cheetah.AlignedBuffer(512 * 1024, fill=round_idx & 0xFF)
        barrier = threading.Barrier(5)

        def filler(tid: int) -> None:
            barrier.wait()
            for k_iter in range(16):
                try:
                    shared.fill(((tid + 1) * 37 + k_iter) & 0xFF)
                except (BufferError, ValueError):
                    pass

        def reader() -> None:
            barrier.wait()
            for _ in range(16):
                try:
                    snap = shared.tobytes()
                except (BufferError, ValueError):
                    continue
                if snap:
                    # Every non-empty snapshot under uniform fill/resize must be untorn
                    assert len(snap) % 65536 == 0

        def mutator() -> None:
            barrier.wait()
            for k_iter in range(16):
                try:
                    shared.resize(
                        256 * 1024 + (k_iter % 3) * 65536,
                        fill=(0xA0 + k_iter) & 0xFF,
                    )
                except (BufferError, ValueError):
                    pass
            if do_close:
                try:
                    shared.close()
                except BufferError:
                    pass

        with ThreadPoolExecutor(max_workers=5) as ex:
            futs = (
                [ex.submit(filler, i) for i in range(3)]
                + [ex.submit(reader), ex.submit(mutator)]
            )
            for f in futs:
                f.result()

        if not do_close:
            # Pure fill-only race without resize must leave a 100% uniform buffer
            uniform = cheetah.AlignedBuffer(256 * 1024, fill=0x11)
            b2 = threading.Barrier(4)

            def uniform_worker(tid: int) -> None:
                b2.wait()
                for k_iter in range(20):
                    try:
                        if tid == 3:
                            snap = uniform.tobytes()
                            assert snap == bytes([snap[0]]) * len(snap)
                        else:
                            uniform.fill(((tid + 1) * 53 + k_iter) & 0xFF)
                    except BufferError:
                        pass

            with ThreadPoolExecutor(max_workers=4) as ex2:
                for f2 in [ex2.submit(uniform_worker, t) for t in range(4)]:
                    f2.result()
            fin = uniform.tobytes()
            assert fin == bytes([fin[0]]) * len(fin)
            uniform.close()


def test_reentrant_index_guards_on_aligned_buffer_scratch_and_plan():
    """R2-P0-17 & R2-P0-21: Reentrant __index__ callbacks must not bypass state/lease guards or UAF."""
    held_views: List[memoryview] = []

    class ExportOnIndex:
        def __init__(self, target: cheetah.AlignedBuffer, val: int) -> None:
            self._target = target
            self._val = val

        def __index__(self) -> int:
            held_views.append(memoryview(self._target))
            return self._val

    class CloseBufOnIndex:
        def __init__(self, target: cheetah.AlignedBuffer, val: int) -> None:
            self._target = target
            self._val = val

        def __index__(self) -> int:
            self._target.close()
            return self._val

    # 1. AlignedBuffer.resize / __init__ / fill with reentrant export
    buf = cheetah.AlignedBuffer(128, fill=0x33)
    with pytest.raises(BufferError):
        buf.resize(ExportOnIndex(buf, 512))  # type: ignore[arg-type]
    assert len(held_views) == 1 and bytes(held_views[0]) == b"\x33" * 128
    held_views.pop().release()

    with pytest.raises(BufferError):
        buf.__init__(ExportOnIndex(buf, 512))  # type: ignore[arg-type,misc]
    assert len(held_views) == 1 and bytes(held_views[0]) == b"\x33" * 128
    held_views.pop().release()

    with pytest.raises(BufferError):
        buf.fill(ExportOnIndex(buf, 0x77))  # type: ignore[arg-type]
    assert len(held_views) == 1 and bytes(held_views[0]) == b"\x33" * 128
    held_views.pop().release()

    # 2. AlignedBuffer.resize / fill with reentrant close()
    buf_c1 = cheetah.AlignedBuffer(128, fill=0x44)
    with pytest.raises(ValueError):
        buf_c1.resize(256, fill=CloseBufOnIndex(buf_c1, 0x99))  # type: ignore[arg-type]
    assert buf_c1.closed is True

    buf_c2 = cheetah.AlignedBuffer(128, fill=0x55)
    with pytest.raises(ValueError):
        buf_c2.fill(CloseBufOnIndex(buf_c2, 0x11))  # type: ignore[arg-type]
    assert buf_c2.closed is True

    # 3. Scratch.ensure & _Scratch.reserve_meta with reentrant callbacks
    plan = cheetah.Plan(8, 4)
    sc = cheetah.Scratch.for_plan(plan, 128)
    with pytest.raises(BufferError):
        sc.ensure(ExportOnIndex(sc.buffer, sc.nbytes + 4096))  # type: ignore[arg-type]
    held_views.pop().release()

    d8 = cheetah.alloc_shards(8, 128, fill=0x21)
    p4 = cheetah.alloc_shards(4, 128)

    class UseScratchOnIndex:
        def __index__(self) -> int:
            plan.encode_into(d8, p4, workspace=sc)
            return 32

    sc._raw.reserve_meta(16, 4, UseScratchOnIndex())
    assert plan.verify(d8, p4, workspace=sc) is True

    if sys.version_info >= (3, 12):
        raw8 = _make_shards(8, 128, seed=77)

        class ReserveWhileInUseExporter:
            def __buffer__(self, flags: int) -> memoryview:
                with pytest.raises(cheetah.InvalidArgumentError) as ei_rm:
                    sc._raw.reserve_meta(512, 64, 512)
                assert ei_rm.value.code == cheetah.Result.INVALID_ARGUMENT
                return memoryview(raw8[0])

        got_par = plan.encode([ReserveWhileInUseExporter(), *raw8[1:]], workspace=sc)  # type: ignore[list-item]
        assert got_par == plan.encode(raw8)

    # 4. R2-P0-21: Plan.scratch_bytes with reentrant Plan.close() inside __index__
    for which_arg in ("shard_bytes", "op_mask", "max_updates"):
        p_tmp = cheetah.Plan(8, 4)

        class ClosePlanOnIndex:
            def __init__(self, target_plan: cheetah.Plan, val: int) -> None:
                self._p = target_plan
                self._v = val

            def __index__(self) -> int:
                self._p.close()
                return self._v

        sb_arg: object = ClosePlanOnIndex(p_tmp, 128) if which_arg == "shard_bytes" else 128
        om_arg: object = (
            ClosePlanOnIndex(p_tmp, int(cheetah.OpMask.ALL))
            if which_arg == "op_mask"
            else cheetah.OpMask.ALL
        )
        mu_arg: object = ClosePlanOnIndex(p_tmp, 4) if which_arg == "max_updates" else 4
        with pytest.raises(cheetah.InvalidArgumentError) as ei_sb:
            p_tmp.scratch_bytes(sb_arg, om_arg, mu_arg)  # type: ignore[arg-type]
        assert ei_sb.value.code == cheetah.Result.INVALID_ARGUMENT
        assert p_tmp.closed is True


def test_concurrent_plan_close_and_thread_pool_close_safety():
    """W4-P0-19: Concurrent Plan.close() during active GIL-released ops and Pool.close() during Plan creation."""
    data = _make_shards(24, 4096, seed=91)

    # (1) Concurrent Plan.close() while workers run encode/recover/correct without the GIL
    for _ in range(16):
        plan = cheetah.Plan(24, 8, num_threads=2)
        par_ref = plan.encode(data)
        barrier = threading.Barrier(5)

        def op_worker(tid: int) -> None:
            barrier.wait()
            for it in range(12):
                try:
                    if (tid + it) % 3 == 0:
                        got = plan.encode(data)
                        assert got == par_ref
                    elif (tid + it) % 3 == 1:
                        sh: List[Optional[bytes]] = [*data, *par_ref]
                        sh[tid % 24] = None
                        sh[24 + (it % 8)] = None
                        assert plan.recover(sh) == data
                    else:
                        sh_c: List[Optional[bytes]] = [*data, *par_ref]
                        sh_c[it % 24] = _flip_byte(data[it % 24], 7, 0x3C)
                        rep_out, rep = plan.correct(sh_c)
                        assert rep.error_indices == (it % 24,) and rep_out[:24] == data
                except cheetah.InvalidArgumentError as exc:
                    assert exc.code == cheetah.Result.INVALID_ARGUMENT
                    break

        def closer() -> None:
            barrier.wait()
            plan.close()

        with ThreadPoolExecutor(max_workers=5) as ex:
            futs = [ex.submit(op_worker, t) for t in range(4)] + [ex.submit(closer)]
            for f in futs:
                f.result()
        assert plan.closed is True

    # (2) Concurrent ThreadPool.close() while workers construct Plans bound to pool
    d8 = _make_shards(8, 512, seed=92)
    for _ in range(16):
        pool = cheetah.ThreadPool(2)
        barrier = threading.Barrier(5)

        def creator() -> None:
            barrier.wait()
            for _ in range(8):
                try:
                    p = cheetah.Plan(8, 4, pool=pool)
                except cheetah.InvalidArgumentError as exc:
                    assert exc.code == cheetah.Result.INVALID_ARGUMENT
                    continue
                try:
                    par = p.encode(d8)
                    assert p.verify(d8, par) is True
                finally:
                    p.close()

        def pool_closer() -> None:
            barrier.wait()
            pool.close()

        with ThreadPoolExecutor(max_workers=5) as ex:
            futs = [ex.submit(creator) for _ in range(4)] + [ex.submit(pool_closer)]
            for f in futs:
                f.result()
        assert pool.closed is True

    # (3) R2-P0-19: Two concurrent Plan.close() callers + concurrent ThreadPool.close() + active worker
    d16 = _make_shards(16, 1024, seed=93)
    for _ in range(64):
        pool = cheetah.ThreadPool(2)
        plan = cheetah.Plan(16, 4, pool=pool)
        ref16 = plan.encode(d16)
        barrier = threading.Barrier(4)

        def plan_closer() -> None:
            barrier.wait()
            plan.close()

        def pool_closer_race() -> None:
            barrier.wait()
            pool.close()

        def runner_race() -> None:
            barrier.wait()
            try:
                got = plan.encode(d16)
                assert got == ref16
            except cheetah.InvalidArgumentError as exc:
                assert exc.code == cheetah.Result.INVALID_ARGUMENT

        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = [
                ex.submit(plan_closer),
                ex.submit(plan_closer),
                ex.submit(pool_closer_race),
                ex.submit(runner_race),
            ]
            for f in futs:
                f.result()
        assert plan.closed is True and pool.closed is True


def test_large_plan_scratch_reuses_c_metadata_zero_per_call_allocs():
    """W4-P0-19: Large-plan (N=320 > 64, U=128 > 64) Scratch reuses C metadata arrays with 0 per-call allocs."""
    k, r, s = 300, 20, 514
    plan = cheetah.Plan(k, r)
    assert plan.engine == cheetah.Engine.PHILCH16
    sc = cheetah.Scratch.for_plan(plan, s, op_mask=cheetah.OpMask.ALL, max_updates=128)
    base_meta_allocs = sc.meta_alloc_count
    assert base_meta_allocs > 0

    data_ab = [cheetah.AlignedBuffer.from_bytes(x) for x in _make_shards(k, s, seed=401)]
    par_ab = cheetah.alloc_shards(r, s)

    for _ in range(4):
        plan.encode_into(data_ab, par_ab, workspace=sc)
        assert plan.verify(data_ab, par_ab, workspace=sc) is True

        par_bytes = plan.encode(data_ab, workspace=sc)
        assert par_bytes == [b.tobytes() for b in par_ab]

        erased = [i < 8 for i in range(k + r)]
        rec_slots = cheetah.alloc_shards(8, s)
        shards_into = [
            rec_slots[i] if i < 8 else (data_ab[i] if i < k else par_ab[i - k])
            for i in range(k + r)
        ]
        plan.recover_into(shards_into, erased, workspace=sc)
        assert [rec_slots[i].tobytes() for i in range(8)] == [data_ab[i].tobytes() for i in range(8)]

        shards_opt: List[Optional[cheetah.AlignedBuffer]] = [
            None if i < 8 else (data_ab[i] if i < k else par_ab[i - k]) for i in range(k + r)
        ]
        rec_b = plan.recover(shards_opt, erased, workspace=sc)
        assert rec_b[:8] == [data_ab[i].tobytes() for i in range(8)]

        rep_loc = plan.locate([*data_ab, *par_ab], workspace=sc)
        assert rep_loc.num_errors == 0 and rep_loc.num_erasures == 0

        rep_ci = plan.correct_into([*data_ab, *par_ab], flags=cheetah.CorrectFlags.ALL, workspace=sc)
        assert rep_ci.num_errors == 0

        deltas = [_make_shards(1, s, seed=600 + u)[0] for u in range(128)]
        upds = [cheetah.ParityUpdate.delta(u * 2, deltas[u]) for u in range(128)]
        par_mut = [bytearray(b.tobytes()) for b in par_ab]
        plan.update_parity(upds, par_mut, workspace=sc)

    assert sc.meta_alloc_count == base_meta_allocs

    # R2-P0-22: True zero-allocation steady-state verification under tracemalloc across
    # list, tuple, and custom collections.abc.Sequence containers + 128 ParityUpdate descriptors.
    class _FixedSeqView(AbcSequence):
        __slots__ = ("_items",)

        def __init__(self, items: tuple) -> None:
            self._items = items

        def __len__(self) -> int:
            return len(self._items)

        def __getitem__(self, index: int):  # type: ignore[override]
            return self._items[index]

    data_tup = tuple(data_ab)
    par_tup = tuple(par_ab)
    data_seq = _FixedSeqView(data_tup)
    erased_steady = [i < 8 for i in range(k + r)]
    rec_steady = cheetah.alloc_shards(8, s)
    shards_into_list = [
        rec_steady[i] if i < 8 else (data_ab[i] if i < k else par_ab[i - k])
        for i in range(k + r)
    ]
    shards_into_tup = tuple(shards_into_list)
    deltas_steady = [_make_shards(1, s, seed=900 + u)[0] for u in range(128)]
    upds_list = [cheetah.ParityUpdate.delta(u * 2, deltas_steady[u]) for u in range(128)]
    upds_tup = tuple(upds_list)
    upds_3tup = tuple((u * 2, deltas_steady[u], deltas_steady[u]) for u in range(128))
    upds_seq = _FixedSeqView(upds_tup)

    shards_into_seq = _FixedSeqView(shards_into_tup)
    erased_seq = _FixedSeqView(tuple(erased_steady))

    def _run_steady_batch() -> None:
        plan.encode_into(data_ab, par_ab, workspace=sc)
        plan.encode_into(data_tup, par_tup, workspace=sc)
        plan.encode_into(data_seq, par_ab, workspace=sc)  # type: ignore[arg-type]
        if not plan.verify(data_ab, par_ab, workspace=sc):
            raise RuntimeError("steady verify(list) failed")
        if not plan.verify(data_tup, par_tup, workspace=sc):
            raise RuntimeError("steady verify(tuple) failed")
        if not plan.verify(data_seq, par_tup, workspace=sc):  # type: ignore[arg-type]
            raise RuntimeError("steady verify(seq300) failed")
        plan.recover_into(shards_into_list, erased_steady, workspace=sc)
        plan.recover_into(shards_into_tup, erased_steady, workspace=sc)
        plan.recover_into(shards_into_seq, erased_seq, workspace=sc)  # type: ignore[arg-type]
        plan.update_parity(upds_list, par_ab, workspace=sc)
        plan.update_parity(upds_tup, par_tup, workspace=sc)
        plan.update_parity(upds_3tup, par_ab, workspace=sc)
        plan.update_parity(upds_seq, par_ab, workspace=sc)  # type: ignore[arg-type]

    _run_steady_batch()
    _run_steady_batch()
    assert sc.meta_alloc_count == base_meta_allocs

    # R3-P0-17 & R3-P1-39: Measure steady-state Python heap allocations (including K=300 & N=320
    # custom Sequence containers!) in an isolated child interpreter with controlled tracemalloc
    # state so pre-enabled tracing in the caller neither skews integer retention nor has its peak reset.
    iso_env = dict(os.environ)
    iso_env.pop("PYTHONTRACEMALLOC", None)
    iso_probe = """
import collections.abc, operator, tracemalloc
import cheetah_rs as cheetah

class _FixedSeqView(collections.abc.Sequence):
    __slots__ = ("_items", "_len", "_seen", "_reused")
    def __init__(self, items):
        self._items = items
        n = len(items)
        self._len = n
        self._seen = [None] * n
        self._reused = [False] * n
    def __len__(self):
        return self._len
    def __getitem__(self, index):
        prev = self._seen[index]
        if prev is None:
            self._seen[index] = index
        else:
            if prev is not index:
                raise AssertionError(f"index object identity changed at {index}")
            self._reused[index] = True
        return self._items[index]

k, r, s = 300, 20, 514
plan = cheetah.Plan(k, r)
sc = cheetah.Scratch.for_plan(plan, s, op_mask=cheetah.OpMask.ALL, max_updates=128)
base_meta = sc.meta_alloc_count
data_ab = [cheetah.AlignedBuffer(s, fill=(i * 7 + 3) & 0xFF) for i in range(k)]
par_ab = cheetah.alloc_shards(r, s)
plan.encode_into(data_ab, par_ab, workspace=sc)
data_tup = tuple(data_ab)
par_tup = tuple(par_ab)
data_seq = _FixedSeqView(data_tup)
erased_steady = [i < 8 for i in range(k + r)]
erased_seq = _FixedSeqView(tuple(erased_steady))
rec_steady = cheetah.alloc_shards(8, s)
shards_into_list = [rec_steady[i] if i < 8 else (data_ab[i] if i < k else par_ab[i - k]) for i in range(k + r)]
shards_into_tup = tuple(shards_into_list)
shards_into_seq = _FixedSeqView(shards_into_tup)
deltas_steady = [bytes([u & 0xFF]) * s for u in range(128)]
upds_list = [cheetah.ParityUpdate.delta(u * 2, deltas_steady[u]) for u in range(128)]
upds_tup = tuple(upds_list)
upds_3tup = tuple((u * 2, deltas_steady[u], deltas_steady[u]) for u in range(128))
upds_seq = _FixedSeqView(upds_tup)

def _builtin_batch():
    plan.encode_into(data_ab, par_ab, workspace=sc)
    plan.encode_into(data_tup, par_tup, workspace=sc)
    assert plan.verify(data_ab, par_ab, workspace=sc)
    assert plan.verify(data_tup, par_tup, workspace=sc)
    plan.recover_into(shards_into_list, erased_steady, workspace=sc)
    plan.recover_into(shards_into_tup, erased_steady, workspace=sc)
    plan.update_parity(upds_list, par_ab, workspace=sc)
    plan.update_parity(upds_tup, par_tup, workspace=sc)
    plan.update_parity(upds_3tup, par_ab, workspace=sc)

def _custom_seq_batch():
    plan.encode_into(data_seq, par_ab, workspace=sc)
    assert plan.verify(data_seq, par_tup, workspace=sc)
    plan.recover_into(shards_into_seq, erased_seq, workspace=sc)
    plan.update_parity(upds_seq, par_ab, workspace=sc)

_builtin_batch()
_custom_seq_batch()

# Preconstruct exact cached index tuples BEFORE tracing so callback overhead calibration never boxes ints!
cal_idx_data = tuple(data_seq._seen)
cal_idx_shards = tuple(shards_into_seq._seen)
cal_idx_erased = tuple(erased_seq._seen)
cal_idx_upds = tuple(upds_seq._seen)
assert all(x is not None for x in cal_idx_data) and len(cal_idx_data) == k
assert all(x is not None for x in cal_idx_shards) and len(cal_idx_shards) == k + r

cal_seq_data = _FixedSeqView(data_tup)
cal_seq_shards = _FixedSeqView(shards_into_tup)
cal_seq_erased = _FixedSeqView(tuple(erased_steady))
cal_seq_upds = _FixedSeqView(upds_tup)
_gitem = operator.getitem

def _cal_seq_callbacks():
    _ = len(cal_seq_data)
    for idx_o in cal_idx_data:
        _ = _gitem(cal_seq_data, idx_o)
    _ = len(cal_seq_data)
    for idx_o in cal_idx_data:
        _ = _gitem(cal_seq_data, idx_o)
    _ = len(cal_seq_shards)
    _ = len(cal_seq_erased)
    for idx_o in cal_idx_shards:
        _ = _gitem(cal_seq_shards, idx_o)
    for idx_o in cal_idx_erased:
        _ = _gitem(cal_seq_erased, idx_o)
    _ = len(cal_seq_upds)
    for idx_o in cal_idx_upds:
        _ = _gitem(cal_seq_upds, idx_o)

for _ in range(3):
    _cal_seq_callbacks()
    _custom_seq_batch()
tracemalloc.start()
for _ in range(2):
    _builtin_batch()
    _cal_seq_callbacks()
    _custom_seq_batch()

# 1. Measure built-in containers directly with zero calibration subtraction!
b_cur0 = tracemalloc.get_traced_memory()[0]
tracemalloc.reset_peak()
_builtin_batch()
b_cur1, b_peak1 = tracemalloc.get_traced_memory()

# 2. Measure preconstructed-index C-protocol (`operator.getitem`) callback overhead separately!
c_cur0 = tracemalloc.get_traced_memory()[0]
tracemalloc.reset_peak()
_cal_seq_callbacks()
c_cur1, c_peak1 = tracemalloc.get_traced_memory()
cal_peak_delta = max(0, c_peak1 - c_cur0)

# 3. Measure 300-shard / 320-shard custom Sequence views!
_custom_seq_batch()
s_cur0 = tracemalloc.get_traced_memory()[0]
tracemalloc.reset_peak()
_custom_seq_batch()
s_cur1, s_peak1 = tracemalloc.get_traced_memory()
tracemalloc.stop()

assert b_cur1 <= b_cur0 and (b_peak1 - b_cur0) == 0, (
    f"built-in steady-state batch allocated memory: cur0={b_cur0}, cur1={b_cur1}, peak1={b_peak1}"
)
assert s_cur1 <= s_cur0 and (s_peak1 - s_cur0) <= cal_peak_delta, (
    f"custom-sequence steady-state batch allocated memory beyond callback overhead: "
    f"cur0={s_cur0}, cur1={s_cur1}, peak1={s_peak1}, cal={cal_peak_delta}"
)
assert all(data_seq._reused) and all(shards_into_seq._reused) and all(erased_seq._reused) and all(upds_seq._reused), (
    "expected C-extension index-object identity reuse across all indices 0..319 (including > 256)"
)
# Verify negative guard: a freshly allocated int > 256 must fail the identity check!
fresh_299 = int("29" + "9")
assert fresh_299 is not shards_into_seq._seen[299]
identity_guarded = False
try:
    _ = shards_into_seq[fresh_299]
except AssertionError:
    identity_guarded = True
assert identity_guarded
assert sc.meta_alloc_count == base_meta, f"meta_alloc_count grew: {base_meta} -> {sc.meta_alloc_count}"
"""
    subprocess.run([sys.executable, "-B", "-c", iso_probe], check=True, env=iso_env)

    # Reentrant / concurrent reuse of the same Scratch while in_use == 1 must fail closed!
    if sys.version_info >= (3, 12):
        small_plan = cheetah.Plan(4, 2)
        small_sc = cheetah.Scratch.for_plan(small_plan, 64)
        small_raw = _make_shards(4, 64, seed=19)
        small_par = small_plan.encode(small_raw, workspace=small_sc)

        class ReentrantScratchUser:
            def __buffer__(self, flags: int) -> memoryview:
                with pytest.raises(cheetah.InvalidArgumentError) as ei:
                    small_plan.verify(small_raw, small_par, workspace=small_sc)
                assert ei.value.code == cheetah.Result.INVALID_ARGUMENT
                return memoryview(small_raw[0])

        got_p = small_plan.encode([ReentrantScratchUser(), *small_raw[1:]], workspace=small_sc)  # type: ignore[list-item]
        assert got_p == small_par


def test_update_parity_propagates_descriptor_property_exceptions():
    """R2-P1-37: Raising @property descriptors on ParityUpdate-like objects must propagate untouched."""
    plan = cheetah.Plan(4, 2)
    par = cheetah.alloc_shards(2, 64)
    delta = b"\x11" * 64

    for exc_cls, msg in ((RuntimeError, "prop-runtime-boom"), (MemoryError, "prop-oom"), (AttributeError, "prop-attr-unavailable")):
        class BadIndexDesc:
            @property
            def original_index(self) -> int:
                raise exc_cls(msg)

            new_data = delta
            old_data = None

        class BadNewDataDesc:
            original_index = 0

            @property
            def new_data(self) -> bytes:
                raise exc_cls(msg)

            old_data = None

        class BadOldDataDesc:
            original_index = 0
            new_data = delta

            @property
            def old_data(self) -> bytes:
                raise exc_cls(msg)

        for desc in (BadIndexDesc(), BadNewDataDesc(), BadOldDataDesc()):
            with pytest.raises(exc_cls, match=msg):
                plan.update_parity([desc], par)  # type: ignore[list-item]


@pytest.mark.parametrize(
    "k,r,shard_bytes,engine",
    [
        (10, 4, 923, cheetah.Engine.DIRECT),
        (10, 6, 1408, cheetah.Engine.AUTO),
        (32, 32, 1228, cheetah.Engine.GF256_LCH),
        (300, 20, 1026, cheetah.Engine.PHILCH16),
        (256, 16, 516, cheetah.Engine.PHILCH32),
    ],
)
def test_encode_recover_verify_roundtrip_all_engines(k, r, shard_bytes, engine):
    plan = cheetah.Plan(k, r, engine=engine)
    data = _make_shards(k, shard_bytes, seed=k + r)
    sc = cheetah.Scratch.for_plan(plan, shard_bytes)

    parity = plan.encode(data, workspace=sc)
    assert len(parity) == r
    assert plan.verify(data, parity, workspace=sc) is True

    # Corrupted parity returns False cleanly without raising DataCorruptedError (C-33)!
    bad_par = list(parity)
    bad_par[0] = _flip_byte(bad_par[0], 0, 0x01)
    assert plan.verify(data, bad_par, workspace=sc) is False

    # Erase min(r, k) mixed data & parity shards
    n = k + r
    erased = [False] * n
    for e in range(min(r, 6)):
        erased[(e * 7) % n] = True
    shards: List[Optional[bytes]] = [
        None if erased[i] else (data[i] if i < k else parity[i - k]) for i in range(n)
    ]
    rec_data = plan.recover(shards, erased, workspace=sc)
    assert rec_data == data
    rec_all = plan.recover(shards, erased, recover_all=True, workspace=sc)
    assert rec_all == [*data, *parity]


def test_cross_isa_bit_exact_wire_parity():
    sup = cheetah.supported_isas()
    for k, r, s, eng in (
        (10, 6, 987, cheetah.Engine.AUTO),
        (20, 8, 1228, cheetah.Engine.DIRECT),
        (300, 20, 514, cheetah.Engine.PHILCH16),
        (256, 16, 516, cheetah.Engine.PHILCH32),
    ):
        data = _make_shards(k, s, seed=99)
        ref_par = None
        for isa in sup:
            plan = cheetah.Plan(k, r, engine=eng, cpu_isa=isa)
            assert plan.isa == isa, f"expected resolved ISA {isa.name}, got {plan.isa.name}"
            par = plan.encode(data)
            if ref_par is None:
                ref_par = par
            else:
                assert par == ref_par, f"wire mismatch on {eng.name} {isa.name}"


def test_philch32_large_n_above_65536():
    k, r, s = 65536, 4, 64
    plan = cheetah.Plan(k, r, num_threads=4)
    assert plan.engine == cheetah.Engine.PHILCH32 and plan.granularity == 4
    zero = cheetah.AlignedBuffer(s, fill=0)
    d7 = cheetah.AlignedBuffer.from_bytes(_make_shards(1, s, seed=77)[0])
    data = [d7 if i == 7 else zero for i in range(k)]
    parity = cheetah.alloc_shards(r, s)
    plan.encode_into(data, parity)
    assert plan.verify(data, parity) is True

    erased = [False] * (k + r)
    erased[7] = True
    rec7 = cheetah.AlignedBuffer(s)
    shards = [rec7 if i == 7 else (data[i] if i < k else parity[i - k]) for i in range(k + r)]
    plan.recover_into(shards, erased)
    assert rec7.tobytes() == d7.tobytes()


def test_shard_ec_locate_correct_and_collaborative_irs():
    k, r, s = 16, 6, 987
    plan = cheetah.Plan(k, r)
    data = _make_shards(k, s, seed=321)
    parity = plan.encode(data)

    # 2 silent errors + 2 erasures -> 2*2 + 2 = 6 <= 6
    damaged: List[Optional[bytes]] = [*data, *parity]
    damaged[2] = _flip_byte(data[2], 13, 0xFF)
    damaged[k + 3] = _flip_byte(parity[3], 400, 0x55)
    damaged[5] = None
    damaged[k + 1] = None

    rep = plan.locate(damaged)
    assert rep.error_indices == (2, k + 3)
    assert rep.num_errors == 2 and rep.num_erasures == 2 and rep.truncated is False

    rep_t = plan.locate(damaged, max_locations=1)
    assert rep_t.error_indices == (2,) and rep_t.num_errors == 2 and rep_t.truncated is True

    healed, rep2 = plan.correct(damaged, flags=cheetah.CorrectFlags.ALL)
    assert rep2 == rep
    assert healed == [*data, *parity]

    # C-31 DATA_ONLY correct_into with read-only `bytes` surviving parity + None erased parity
    c31_shards: List[Optional[object]] = [bytearray(x) for x in data] + [
        parity[0],
        None,
        *parity[2:],
    ]
    c31_erased = [i == (k + 1) for i in range(k + r)]
    c31_shards[2] = bytearray(_flip_byte(data[2], 13, 0xFF))
    rep_c31 = plan.correct_into(c31_shards, c31_erased, flags=cheetah.CorrectFlags.DATA_ONLY)  # type: ignore[arg-type]
    assert rep_c31.error_indices == (2,) and rep_c31.num_erasures == 1
    assert [bytes(c31_shards[i]) for i in range(k)] == data  # type: ignore[arg-type]

    # Opt-in Collaborative IRS (C-18): 10+6 with e = 5 random multi-byte shard corruptions!
    p10 = cheetah.Plan(10, 6)
    d10 = _make_shards(10, 512, seed=810)
    par10 = p10.encode(d10)
    mut10 = [bytearray(x) for x in (*d10, *par10)]
    for idx in (0, 3, 7, 11, 14):
        for off in range(0, 512, 9):
            mut10[idx][off] ^= ((idx * 31 + off * 13 + 7) & 0xFF) or 1

    with pytest.raises(cheetah.UncorrectableError):
        p10.locate(mut10)

    rep_irs = p10.correct_into(
        mut10, flags=cheetah.CorrectFlags.ALL | cheetah.CorrectFlags.COLLABORATIVE_IRS
    )
    assert rep_irs.error_indices == (0, 3, 7, 11, 14)
    assert [bytes(x) for x in mut10] == [*d10, *par10]


def test_zero_copy_unaligned_mmap_and_numpy():
    k, r, s = 8, 4, 517
    plan = cheetah.Plan(k, r)
    with mmap.mmap(-1, (k + r) * (s + 16)) as mm:
        views = [memoryview(mm)[i * (s + 16) + 3 : i * (s + 16) + 3 + s] for i in range(k + r)]
        try:
            src = _make_shards(k, s, seed=42)
            for i in range(k):
                views[i][:] = src[i]
            plan.encode_into(views[:k], views[k:])
            assert plan.verify(views[:k], views[k:]) is True
        finally:
            for v in views:
                v.release()

    np = pytest.importorskip("numpy")
    arr_d = [np.frombuffer(_make_shards(1, 256, seed=10 + i)[0], dtype=np.uint8).copy() for i in range(k)]
    arr_p = [np.zeros(256, dtype=np.uint8) for _ in range(r)]
    plan.encode_into(arr_d, arr_p)
    assert plan.verify(arr_d, arr_p) is True


def test_c5_preflight_precedence_and_c8_max_updates():
    # C-5: On R == 0, erased stripe -> NeedMoreDataError; intact stripe -> UnsupportedError
    p0 = cheetah.Plan(4, 0)
    d4 = _make_shards(4, 64, seed=12)
    assert p0.encode(d4) == []
    assert p0.recover(d4, [False] * 4) == d4

    with pytest.raises(cheetah.NeedMoreDataError):
        p0.recover([None, d4[1], d4[2], d4[3]])
    with pytest.raises(cheetah.NeedMoreDataError):
        p0.locate([None, d4[1], d4[2], d4[3]])
    with pytest.raises(cheetah.NeedMoreDataError):
        p0.correct([None, d4[1], d4[2], d4[3]])
    with pytest.raises(cheetah.NeedMoreDataError):
        mut4 = [bytearray(x) for x in d4]
        p0.correct_into(mut4, [True, False, False, False])

    with pytest.raises(cheetah.UnsupportedError):
        p0.verify(d4, [])
    with pytest.raises(cheetah.UnsupportedError):
        p0.locate(d4)
    with pytest.raises(cheetah.UnsupportedError):
        p0.correct(d4)

    # C-5: All-None stripe on K=4, R=2 -> NeedMoreDataError (not InvalidSize!)
    p2 = cheetah.Plan(4, 2)
    with pytest.raises(cheetah.NeedMoreDataError):
        p2.recover([None] * 6)
    with pytest.raises(cheetah.NeedMoreDataError):
        p2.locate([None] * 6)
    with pytest.raises(cheetah.NeedMoreDataError):
        p2.correct([None] * 6)

    # C-5: Unaligned workspace is caught in step 1 even before early exits!
    raw_ws = cheetah.AlignedBuffer(256)
    bad_ws = memoryview(raw_ws)[1:129]
    try:
        with pytest.raises(cheetah.InvalidArgumentError) as ei:
            p0.recover(d4, [False] * 4, workspace=bad_ws)
        assert ei.value.code == cheetah.Result.BAD_ALIGNMENT
    finally:
        bad_ws.release()

    # C-5 mixed-invalid precedence parity with native C:
    # 1. scratch_bytes: invalid op_mask / max_updates > K (INVALID_ARGUMENT) before bad shard_bytes (INVALID_SIZE)
    with pytest.raises(cheetah.InvalidArgumentError) as ei_sb1:
        p2.scratch_bytes(0, op_mask=0)
    assert ei_sb1.value.code == cheetah.Result.INVALID_ARGUMENT
    with pytest.raises(cheetah.InvalidArgumentError) as ei_sb2:
        p2.scratch_bytes(0, cheetah.OpMask.UPDATE, 5)
    assert ei_sb2.value.code == cheetah.Result.INVALID_ARGUMENT
    with pytest.raises(cheetah.InvalidArgumentError) as ei_sb3:
        cheetah.Scratch.for_plan(p2, 0, op_mask=cheetah.OpMask.UPDATE, max_updates=5)
    assert ei_sb3.value.code == cheetah.Result.INVALID_ARGUMENT

    # 2. correct / update_parity: invalid shard_bytes (INVALID_SIZE) before bad flags or U > K (INVALID_ARGUMENT)
    p16 = cheetah.Plan(300, 20)  # granularity == 2
    odd_shards = [bytearray(63) for _ in range(320)]
    with pytest.raises(cheetah.InvalidArgumentError) as ei_cor:
        p16.correct_into(odd_shards, flags=0x400)
    assert ei_cor.value.code == cheetah.Result.INVALID_SIZE
    with pytest.raises(cheetah.InvalidArgumentError) as ei_upd:
        p2.update_parity([(0, b"")] * 5, [bytearray(0), bytearray(0)])
    assert ei_upd.value.code == cheetah.Result.INVALID_SIZE

    # R2-P1-36: invalid flags (e.g. 0x401 setting ALL | unknown bit) with immutable surviving parity
    # MUST raise InvalidArgumentError (INVALID_ARGUMENT), never BufferError!
    with pytest.raises(cheetah.InvalidArgumentError) as ei_bad_flg:
        p2.correct_into(
            [bytearray(64) for _ in range(4)] + [b"\x00" * 64, b"\x00" * 64],  # type: ignore[arg-type]
            flags=0x401,
        )
    assert ei_bad_flg.value.code == cheetah.Result.INVALID_ARGUMENT

    # C-8: max_updates > K in scratch_bytes -> InvalidArgumentError
    with pytest.raises(cheetah.InvalidArgumentError) as ei_c8:
        p2.scratch_bytes(64, cheetah.OpMask.UPDATE, 5)
    assert ei_c8.value.code == cheetah.Result.INVALID_ARGUMENT
    assert p2.scratch_bytes(64, cheetah.OpMask.UPDATE, 4) == 0


def test_python_raised_exceptions_always_carry_code():
    """P2 #19: Every Python-raised InvalidArgumentError and direct CheetahError subclass carries `.code`."""
    assert cheetah.InvalidArgumentError("direct").code == cheetah.Result.INVALID_ARGUMENT
    assert cheetah.NeedMoreDataError("direct").code == cheetah.Result.NEED_MORE_DATA
    assert cheetah.UncorrectableError("direct").code == cheetah.Result.UNCORRECTABLE
    assert cheetah.UnsupportedError("direct").code == cheetah.Result.UNSUPPORTED
    assert cheetah.CheetahError("direct").code == cheetah.Result.INTERNAL_ERROR

    with pytest.raises(cheetah.InvalidArgumentError) as ei_eng:
        cheetah.Plan(4, 2, engine="nonexistent_engine")
    assert ei_eng.value.code == cheetah.Result.INVALID_ARGUMENT

    with pytest.raises(cheetah.InvalidArgumentError) as ei_isa:
        cheetah.Plan(4, 2, cpu_isa="nonexistent_isa")
    assert ei_isa.value.code == cheetah.Result.INVALID_ARGUMENT

    p = cheetah.Plan(4, 2)
    par = [bytearray(64), bytearray(64)]
    for bad_updates in (b"bytes", bytearray(b"ba"), "str", [(0,)], [object()]):
        with pytest.raises(cheetah.InvalidArgumentError) as ei_u:
            p.update_parity(bad_updates, par)  # type: ignore[arg-type]
        assert ei_u.value.code == cheetah.Result.INVALID_ARGUMENT


def test_pyi_stub_writable_buffer_and_positional_from_bytes():
    """W4-P1-20 + P2 #19: Verify __init__.pyi rejects Any/bytes/Buffer in WritableBuffer and enforces positional `/`."""
    pyi_path = Path(cheetah.__file__).resolve().parent / "__init__.pyi"
    assert pyi_path.is_file(), f"missing type stub: {pyi_path}"
    src = pyi_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(pyi_path))

    # 1. Zero `Any` anywhere in __init__.pyi
    all_names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    assert "Any" not in all_names, "__init__.pyi must not fall back to Any"

    # 2. WritableBuffer definition must NOT mention `bytes`, `Buffer`, or `_ReadOnlyBuffer`
    wb_assigns = [
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "WritableBuffer" for t in node.targets)
    ]
    assert len(wb_assigns) == 1
    wb_names = {node.id for node in ast.walk(wb_assigns[0].value) if isinstance(node, ast.Name)}
    assert "bytes" not in wb_names
    assert "Buffer" not in wb_names
    assert "_Buffer" not in wb_names
    assert "_ReadOnlyBuffer" not in wb_names
    for expected_member in ("bytearray", "memoryview", "AlignedBuffer", "mmap", "PickleBuffer"):
        assert expected_member in wb_names

    # 3. AlignedBuffer.from_bytes must declare positional-only `data` (`/`)
    ab_cls = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "AlignedBuffer"
    )
    fb_fn = next(
        node for node in ab_cls.body if isinstance(node, ast.FunctionDef) and node.name == "from_bytes"
    )
    posonly_names = [arg.arg for arg in fb_fn.args.posonlyargs]
    assert posonly_names == ["cls", "data"], f"expected positional-only (cls, data, /), got {posonly_names}"
    assert fb_fn.args.args == []

    # 4. Plan.recover_into and Plan.correct_into must provide @overload signatures distinguishing ALL vs DATA_ONLY
    plan_cls = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Plan"
    )
    rec_defs = [
        node for node in plan_cls.body if isinstance(node, ast.FunctionDef) and node.name == "recover_into"
    ]
    cor_defs = [
        node for node in plan_cls.body if isinstance(node, ast.FunctionDef) and node.name == "correct_into"
    ]
    assert len(rec_defs) >= 2
    assert len(cor_defs) >= 2

    # 5. R2-P1-34: Destination shard aliases for recover_into / correct_into must strictly
    # exclude `bytes` and `ReadableBuffer` so writable slots never type-check immutable bytes.
    for alias_name in (
        "_RecoverAllShard",
        "_RecoverDataOnlyShard",
        "_CorrectAllShard",
        "_CorrectDataOnlyShard",
    ):
        matches = [
            node
            for node in tree.body
            if isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == alias_name for t in node.targets)
        ]
        assert len(matches) == 1, f"missing stub alias {alias_name}"
        rhs_names = {n.id for n in ast.walk(matches[0].value) if isinstance(n, ast.Name)}
        assert "WritableBuffer" in rhs_names
        for forbidden in ("bytes", "ReadableBuffer", "Buffer", "_ReadOnlyBuffer"):
            assert forbidden not in rhs_names, f"{alias_name} must not permit {forbidden}"

    # 6. R2-P2 #16: Every non-private top-level symbol defined in __init__.pyi must match __all__.
    def _collect_top_level_defs(stmts: list) -> set[str]:
        defined: set[str] = set()
        for node in stmts:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                defined.add(node.name)
            elif isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        defined.add(t.id)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                defined.add(node.target.id)
            elif isinstance(node, ast.If):
                defined |= _collect_top_level_defs(node.body)
                defined |= _collect_top_level_defs(node.orelse)
        return defined

    all_defined = _collect_top_level_defs(tree.body)
    public_stub_names = {
        name for name in all_defined if not (name.startswith("_") and name != "__version__")
    }
    assert public_stub_names == set(cheetah.__all__), (
        f"__init__.pyi public symbols mismatch __all__: "
        f"extra={sorted(public_stub_names - set(cheetah.__all__))}, "
        f"missing={sorted(set(cheetah.__all__) - public_stub_names)}"
    )


def test_unsorted_and_duplicate_update_parity():
    k, r, s = 16, 4, 777
    plan = cheetah.Plan(k, r)
    data = [bytearray(_make_shards(1, s, seed=50 + i)[0]) for i in range(k)]
    parity = [bytearray(s) for _ in range(r)]
    plan.encode_into(data, parity)

    old3 = bytes(data[3])
    mid3 = _make_shards(1, s, seed=501)[0]
    fin3 = _make_shards(1, s, seed=502)[0]
    delta11 = _make_shards(1, s, seed=503)[0]
    delta0_a = _make_shards(1, s, seed=504)[0]
    delta0_b = _make_shards(1, s, seed=505)[0]

    plan.update_parity(
        [
            (11, delta11),
            cheetah.ParityUpdate.replace(3, old3, mid3),
            cheetah.ParityUpdate.delta(0, delta0_a),
            (3, mid3, fin3),
            (0, delta0_b),
        ],
        parity,
    )
    data[3] = bytearray(fin3)
    for j in range(s):
        data[11][j] ^= delta11[j]
        data[0][j] ^= delta0_a[j] ^ delta0_b[j]
    assert [bytes(x) for x in parity] == plan.encode(data)


def test_security_and_abi_regressions():
    with pytest.raises(cheetah.InvalidArgumentError):
        cheetah.Plan((1 << 64) + 4, 2)
    with pytest.raises(cheetah.InvalidArgumentError):
        cheetah.Plan(-(1 << 64) + 4, 2)
    with pytest.raises(cheetah.InvalidArgumentError):
        cheetah.Plan(4, (1 << 64) + 2)
    with pytest.raises(cheetah.InvalidArgumentError):
        cheetah.Plan(4, 2, num_threads=(1 << 64) + 1)
    with pytest.raises(cheetah.InvalidArgumentError):
        cheetah.Plan(4, 2, num_threads=-1)

    plan = cheetah.Plan(4, 2)
    d = cheetah.alloc_shards(4, 64, fill=1)
    p = cheetah.alloc_shards(2, 64)
    plan.encode_into(d, p)
    with pytest.raises(cheetah.InvalidArgumentError):
        plan.correct_into([*d, *p], flags=1 << 32)
    with pytest.raises(cheetah.InvalidArgumentError):
        plan.correct_into([*d, *p], flags=-1)

    assert cheetah.isa_name((1 << 32) + int(cheetah.CpuIsa.AVX2_GFNI)) == "UNKNOWN_ISA"
    assert cheetah.engine_name((1 << 32) + int(cheetah.Engine.DIRECT)) == "UNKNOWN_ENGINE"
    assert cheetah.result_string(1 << 32) == "CHEETAH_UNKNOWN_RESULT"

    plan_cls = type(plan._plan)
    with pytest.raises(TypeError):
        plan_cls.__new__(plan_cls)
    plan._plan.__init__(8, 4)  # type: ignore[misc]
    assert plan.k == 4 and plan.r == 2
    assert plan.verify(d, p) is True

    # Reentrant __buffer__ mutating caller's list mid-acquisition must not UAF (Python 3.12+)
    if sys.version_info >= (3, 12):
        for k_mut, r_mut in ((4, 2), (61, 4)):
            shards: List[object] = []

            class MutatingExporter:
                def __init__(self, payload: bytes) -> None:
                    self._buf = payload

                def __buffer__(self, flags: int) -> memoryview:
                    shards.clear()
                    return memoryview(self._buf)

            c_mut = cheetah.Plan(k_mut, r_mut)
            raw = _make_shards(k_mut, 64, seed=55 + k_mut)
            shards.extend([MutatingExporter(raw[0]), *raw[1:]])
            out = cheetah.alloc_shards(r_mut, 64)
            c_mut.encode_into(shards, out)  # type: ignore[arg-type]
            assert shards == []
            assert [b.tobytes() for b in out] == c_mut.encode(raw)

    for bad_sb in (0, -64, 1 << 62, 1 << 63, 1 << 100):
        with pytest.raises(cheetah.InvalidArgumentError) as ei:
            plan.scratch_bytes(bad_sb)
        assert ei.value.code == cheetah.Result.INVALID_SIZE

    for bad_num in (1.9, True, False):
        with pytest.raises(TypeError):
            cheetah.Plan(4, 2, engine=bad_num)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            cheetah.Plan(4, 2, cpu_isa=bad_num)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            cheetah.isa_name(bad_num)  # type: ignore[arg-type]


def test_correct_into_zero_page_dedup_and_overlap_rejection():
    k, r, s = 8, 4, 256
    plan = cheetah.Plan(k, r)
    ws = plan.alloc_scratch(s)

    zero_ab = cheetah.AlignedBuffer(s, fill=0)
    data_ab = [
        zero_ab,
        zero_ab,
        *[cheetah.AlignedBuffer.from_bytes(x) for x in _make_shards(k - 2, s, seed=71)],
    ]
    par_ab = cheetah.alloc_shards(r, s)
    plan.encode_into(data_ab, par_ab, workspace=ws)
    assert plan.verify(data_ab, par_ab, workspace=ws) is True

    # (a) Intact dedup stripe succeeds
    rep = plan.correct_into([*data_ab, *par_ab], flags=cheetah.CorrectFlags.ALL, workspace=ws)
    assert rep.num_errors == 0 and rep.num_erasures == 0

    # (b) Disjoint shard error + erasure while slots 0 & 1 share zero_ab
    ref_d3 = data_ab[3].tobytes()
    ref_d5 = data_ab[5].tobytes()
    memoryview(data_ab[3])[17] ^= 0xA5
    rec_d5 = cheetah.AlignedBuffer(s)
    shards = [*data_ab, *par_ab]
    shards[5] = rec_d5
    erased = [i == 5 for i in range(k + r)]
    rep2 = plan.correct_into(shards, erased, flags=cheetah.CorrectFlags.DATA_ONLY, workspace=ws)
    assert rep2.num_errors == 1 and rep2.num_erasures == 1 and rep2.error_indices == (3,)
    assert data_ab[3].tobytes() == ref_d3
    assert rec_d5.tobytes() == ref_d5
    assert zero_ab.tobytes() == bytes(s)

    # (c) Corrupted deduplicated shard -> atomically rejected (0 writes!)
    memoryview(zero_ab)[0] ^= 0x5A
    corrupt_snap = zero_ab.tobytes()
    with pytest.raises(cheetah.InvalidArgumentError):
        plan.correct_into([*data_ab, *par_ab], flags=cheetah.CorrectFlags.DATA_ONLY, workspace=ws)
    assert zero_ab.tobytes() == corrupt_snap
    memoryview(zero_ab)[0] ^= 0x5A

    # (d) Partial non-identical memoryview overlap on any written shard MUST be rejected with 0 writes!
    slab = cheetah.AlignedBuffer(s + 64, fill=0)
    part_a = memoryview(slab)[0:s]
    part_b = memoryview(slab)[64 : 64 + s]
    try:
        # Case 1: erased destination part_b overlaps surviving part_a
        er_ov = [i == 1 for i in range(k + r)]
        with pytest.raises(cheetah.InvalidArgumentError):
            plan.correct_into([part_a, part_b, *data_ab[2:], *par_ab], er_ov, workspace=ws)
        with pytest.raises(cheetah.InvalidArgumentError):
            plan.recover_into([part_a, part_b, *data_ab[2:], *par_ab], er_ov, workspace=ws)
        # Case 2: single corrupted byte at offset 0 of part_a (outside part_b, so e=1 <= 2),
        # yet repairing part_a in-place would alias surviving part_b -> atomically rejected!
        part_a[0] ^= 0x33
        snap_slab = slab.tobytes()
        with pytest.raises(cheetah.InvalidArgumentError):
            plan.correct_into([part_a, part_b, *data_ab[2:], *par_ab], workspace=ws)
        assert slab.tobytes() == snap_slab
        with pytest.raises(cheetah.InvalidArgumentError):
            plan.encode_into(data_ab, [par_ab[0], par_ab[0], par_ab[2], par_ab[3]], workspace=ws)
    finally:
        part_a.release()
        part_b.release()


def test_shared_thread_pool_concurrent_plans_and_premature_close_safety():
    pool = cheetah.ThreadPool(4)
    assert 1 <= pool.num_threads <= 4 and pool.closed is False

    p_a = cheetah.Plan(16, 4, pool=pool)
    p_b = cheetah.Plan(32, 8, pool=pool)
    # Premature pool.close() while Plans are still open MUST NOT UAF!
    pool.close()
    assert pool.closed is True
    with pytest.raises(cheetah.InvalidArgumentError):
        cheetah.Plan(8, 2, pool=pool)

    def worker(tid: int) -> None:
        d_a = _make_shards(16, 1024, seed=100 + tid)
        par_a = p_a.encode(d_a)
        assert p_a.verify(d_a, par_a) is True
        d_b = _make_shards(32, 1024, seed=200 + tid)
        par_b = p_b.encode(d_b)
        assert p_b.verify(d_b, par_b) is True

    with ThreadPoolExecutor(max_workers=6) as ex:
        list(ex.map(worker, range(18)))

    p_a.close()
    p_b.close()
    assert p_a.closed and p_b.closed
    with pytest.raises(cheetah.InvalidArgumentError):
        p_a.encode(_make_shards(16, 64))


def _resolve_wire_vectors_for_layout(
    pkg_root: Path,
    *,
    cwd: Optional[Path] = None,
    env_override: Optional[str] = None,
) -> Path:
    """R3-P1-34: Require canonical wire_vectors.json in repo checkouts and unpacked sdists;
    allow external env/cwd fallback strictly for standalone installed-wheel test runs."""
    repo_root = pkg_root.parents[1] if len(pkg_root.parents) >= 2 else None
    has_pkg_info = (pkg_root / "PKG-INFO").is_file()
    is_repo_checkout = (
        not has_pkg_info
        and repo_root is not None
        and pkg_root.name == "python"
        and pkg_root.parent.name == "bindings"
        and (repo_root / "CMakeLists.txt").is_file()
        and (repo_root / "include" / "cheetah.h").is_file()
    )
    is_sdist_tree = has_pkg_info or (
        not is_repo_checkout
        and ((pkg_root / "pyproject.toml").is_file() or (pkg_root / "setup.py").is_file())
    )
    if is_sdist_tree:
        sdist_vec = pkg_root / "_csrc" / "tests" / "wire_vectors.json"
        if not sdist_vec.is_file():
            pytest.fail(f"unpacked sdist is missing packaged wire vectors at {sdist_vec}")
        return sdist_vec
    if is_repo_checkout and repo_root is not None:
        repo_vec = repo_root / "tests" / "wire_vectors.json"
        staged_vec = pkg_root / "_csrc" / "tests" / "wire_vectors.json"
        if repo_vec.is_file():
            return repo_vec
        if staged_vec.is_file():
            return staged_vec
        pytest.fail(f"repository checkout is missing canonical wire vectors at {repo_vec}")

    eff_env = os.environ.get("CHEETAH_WIRE_VECTORS_JSON") if env_override is None else env_override
    eff_cwd = Path.cwd() if cwd is None else cwd
    candidates: List[Path] = []
    if eff_env:
        candidates.append(Path(eff_env))
    candidates.append(pkg_root / "_csrc" / "tests" / "wire_vectors.json")
    candidates.append(pkg_root / "tests" / "wire_vectors.json")
    candidates.append(eff_cwd / "tests" / "wire_vectors.json")
    for cand in candidates:
        if cand.is_file():
            return cand
    pytest.fail(f"missing required frozen golden wire vectors (searched {[str(p) for p in candidates]})")


def test_frozen_golden_wire_vectors():
    """W4-P1-21 + R2-P1-32: Full SHA-256 + resolved_engine + exact plan.isa + verify over all 11 frozen vectors."""
    pkg_root = Path(__file__).resolve().parents[1]
    vec_path = _resolve_wire_vectors_for_layout(pkg_root)

    doc = json.loads(vec_path.read_text(encoding="utf-8"))
    assert doc["format_version"] == 1
    vectors = doc["vectors"]
    assert len(vectors) == 11

    isas = cheetah.supported_isas()
    assert len(isas) >= 1
    for v in vectors:
        k = int(v["k"])
        r = int(v["r"])
        sb = int(v["shard_bytes"])
        seed = int(v["seed"])
        req_eng = cheetah.parse_wire_engine_name(v["engine"], k, r)
        exp_eng = cheetah.parse_wire_engine_name(v["resolved_engine"], k, r)

        if k > 1000:
            base_row = bytes((j * 13 + seed) & 0xFF for j in range(sb))
            table = [bytes((b + delta) & 0xFF for b in base_row) for delta in range(256)]
            data = [table[(i * 37) & 0xFF] for i in range(k)]
        else:
            data = [
                bytes(((i * 37) + (b * 13) + seed) & 0xFF for b in range(sb)) for i in range(k)
            ]

        n_threads = 4 if (k + r) > 4096 else 1
        for isa in isas:
            with cheetah.Plan(k, r, engine=req_eng, cpu_isa=isa, num_threads=n_threads) as plan:
                assert plan.isa == isa, f"{v['name']} ({isa.name}): plan.isa={plan.isa} != {isa}"
                assert plan.engine == exp_eng, f"{v['name']} ({isa.name}): {plan.engine} != {exp_eng}"
                parity = plan.encode(data)
                joined = b"".join(parity)
                assert hashlib.sha256(joined).hexdigest() == v["parity_sha256"], (
                    f"golden SHA-256 mismatch on {v['name']} ({isa.name})"
                )
                head = min(32, len(joined))
                assert joined[:head].hex() == v["parity_head32_hex"], v["name"]
                assert joined[-head:].hex() == v["parity_tail32_hex"], v["name"]
                if "parity_hex" in v:
                    assert joined.hex() == v["parity_hex"], v["name"]
                assert plan.verify(data, parity) is True


def test_python_examples_end_to_end(tmp_path: Path):
    """W4-P1-21 + P2 #19: Zero `assert` in examples, pass under `python -O`, exclusive publish, manifest engine."""
    py_root = Path(__file__).resolve().parents[1]
    codec_ex = py_root / "examples" / "codec.py"
    fp = py_root / "examples" / "file_protect.py"

    # Both example scripts must contain ZERO `assert` statements so `python -O` never strips checks.
    for ex_file in (codec_ex, fp):
        tree = ast.parse(ex_file.read_text(encoding="utf-8"), filename=str(ex_file))
        asserts = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        assert asserts == [], f"{ex_file.name} contains {len(asserts)} assert statement(s)"

    env = dict(os.environ)
    res1 = subprocess.run(
        [sys.executable, "-O", str(codec_ex)],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    assert "ALL PYTHON CODEC STAGES PASSED!" in res1.stdout

    res_demo = subprocess.run(
        [sys.executable, "-O", str(fp), "demo"],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    assert "[PASS] zero-copy 16+4 x 64KiB encode_into:" in res_demo.stdout

    src_file = tmp_path / "payload.bin"
    shard_dir = tmp_path / "shards"
    out_file = tmp_path / "restored.bin"
    payload = os.urandom(33_333)
    src_file.write_bytes(payload)

    # Encode explicitly with non-default PHILCH32 on 8+4 (where AUTO would choose GF256_LCH/DIRECT).
    # P2 #19: verify & heal MUST load manifest["engine"] ("PHILCH32") rather than defaulting to AUTO!
    subprocess.run(
        [
            sys.executable,
            "-O",
            str(fp),
            "encode",
            str(src_file),
            str(shard_dir),
            "-k",
            "8",
            "-r",
            "4",
            "-e",
            "PHILCH32",
        ],
        check=True,
        env=env,
    )
    manifest = json.loads((shard_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["engine"] == "PHILCH32"

    # W4-P1-21: Re-encoding into an existing shard_dir MUST fail without clobbering existing shards!
    dup_enc = subprocess.run(
        [sys.executable, "-O", str(fp), "encode", str(src_file), str(shard_dir), "-k", "8", "-r", "4"],
        capture_output=True,
        text=True,
        env=env,
    )
    assert dup_enc.returncode != 0
    assert json.loads((shard_dir / "manifest.json").read_text(encoding="utf-8"))["engine"] == "PHILCH32"

    subprocess.run([sys.executable, "-O", str(fp), "verify", str(shard_dir)], check=True, env=env)

    # Delete 1 shard + corrupt 1 shard
    (shard_dir / "data_0001.chk").unlink()
    p0 = shard_dir / "parity_0000.chk"
    b = bytearray(p0.read_bytes())
    b[7] ^= 0xFF
    p0.write_bytes(bytes(b))

    ver_deg = subprocess.run([sys.executable, "-O", str(fp), "verify", str(shard_dir)], env=env)
    assert ver_deg.returncode == 1

    # W4-P1-21 & R2-P1-35: Healing onto a path inside shard_dir (including a nested path beneath
    # a missing shard `data_0001.chk/evil.bin`) MUST be rejected BEFORE `mkdir()` creates any directory!
    nested_missing_shard_out = shard_dir / "data_0001.chk" / "evil.bin"
    collide_nested = subprocess.run(
        [sys.executable, "-O", str(fp), "heal", str(shard_dir), str(nested_missing_shard_out)],
        capture_output=True,
        text=True,
        env=env,
    )
    assert collide_nested.returncode != 0
    assert not (shard_dir / "data_0001.chk").exists(), (
        "rejected heal path inside shard_dir must not create a directory at missing shard path!"
    )

    collide_heal = subprocess.run(
        [sys.executable, "-O", str(fp), "heal", str(shard_dir), str(shard_dir / "inside.bin")],
        capture_output=True,
        text=True,
        env=env,
    )
    assert collide_heal.returncode != 0

    subprocess.run([sys.executable, "-O", str(fp), "heal", str(shard_dir), str(out_file)], check=True, env=env)
    assert out_file.read_bytes() == payload
    subprocess.run([sys.executable, "-O", str(fp), "verify", str(shard_dir)], check=True, env=env)

    # W4-P1-21: Healing onto an already-existing output_file MUST be rejected without overwriting!
    out_file.write_bytes(b"keep-existing")
    existing_heal = subprocess.run(
        [sys.executable, "-O", str(fp), "heal", str(shard_dir), str(out_file)],
        capture_output=True,
        text=True,
        env=env,
    )
    assert existing_heal.returncode != 0
    assert out_file.read_bytes() == b"keep-existing"


def test_setup_py_build_helpers(tmp_path: Path):
    setup_path = Path(__file__).resolve().parents[1] / "setup.py"
    if not setup_path.is_file():
        pytest.skip("setup.py not present alongside installed wheel")
    pytest.importorskip("setuptools")

    spec = importlib.util.spec_from_file_location("_cheetah_setup_under_test", setup_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    mod._verify_version_parity()
    assert mod._split_compiler_prefix(["gcc", "-O3", "-fPIC"]) == (["gcc"], ["-O3", "-fPIC"])

    # W4-P1-21: macOS Mach-O export allowlist restricts symbols strictly to _PyInit__cheetah_rs
    darwin_args = mod._darwin_export_link_args(tmp_path)
    exp_file = tmp_path / "cheetah_py_exports_darwin.txt"
    assert exp_file.is_file()
    assert exp_file.read_text(encoding="utf-8") == "_PyInit__cheetah_rs\n"
    assert f"-Wl,-exported_symbols_list,{exp_file}" in darwin_args

    for bad_env in (
        {"CC": "gcc -Wa,-msse2avx"},
        {"CXX": "g++ -Xassembler -msse2avx"},
        {"CFLAGS": "-O3 --for-assembler=-msse2avx"},
    ):
        with pytest.raises(RuntimeError):
            mod._reject_assembler_sse2avx(environ=bad_env)
    for bad_cl in ('/arch:AVX2', '"/arch:AVX2"', "'-arch:avx512'"):
        with pytest.raises(RuntimeError):
            mod._reject_windows_avx_env(environ={"CL": f"/O2 {bad_cl}"})


@pytest.mark.skipif(not hasattr(os, "fork"), reason="POSIX os.fork() required")
def test_multithreaded_plan_and_pool_posix_fork_safety():
    """W4-P1-19: Inherited threaded Plan/ThreadPool handles fail closed after os.fork() without deadlocking."""
    pool = cheetah.ThreadPool(4)
    mt_gf8 = cheetah.Plan(16, 6, pool=pool)
    mt_gf16 = cheetah.Plan(300, 20, num_threads=4)
    st_gf8 = cheetah.Plan(12, 4, num_threads=1)

    d8 = _make_shards(16, 923, seed=701)
    p8 = mt_gf8.encode(d8)
    assert mt_gf8.verify(d8, p8) is True

    d16 = _make_shards(300, 514, seed=702)
    p16 = mt_gf16.encode(d16)
    assert mt_gf16.verify(d16, p16) is True

    d_st = _make_shards(12, 257, seed=703)
    p_st = st_gf8.encode(d_st)
    assert st_gf8.verify(d_st, p_st) is True

    import warnings

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        pid = os.fork()
    if pid == 0:
        code = 1
        try:
            # 1. Inherited multithreaded Plans & ThreadPool MUST fail closed with InvalidArgumentError
            for inherited_mt, sample_d, sample_p in ((mt_gf8, d8, p8), (mt_gf16, d16, p16)):
                for fn in (
                    lambda p=inherited_mt, d=sample_d: p.encode(d),
                    lambda p=inherited_mt, d=sample_d, pr=sample_p: p.verify(d, pr),
                    lambda p=inherited_mt, d=sample_d, pr=sample_p: p.recover([*d, *pr]),
                    lambda p=inherited_mt, d=sample_d, pr=sample_p: p.locate([*d, *pr]),
                    lambda p=inherited_mt, d=sample_d, pr=sample_p: p.correct([*d, *pr]),
                    lambda p=inherited_mt: p.scratch_bytes(514),
                ):
                    try:
                        fn()
                        raise AssertionError("expected InvalidArgumentError on inherited threaded Plan")
                    except cheetah.InvalidArgumentError as exc:
                        assert exc.code == cheetah.Result.INVALID_ARGUMENT

            try:
                cheetah.Plan(8, 2, pool=pool)
                raise AssertionError("expected InvalidArgumentError on inherited ThreadPool")
            except cheetah.InvalidArgumentError as exc:
                assert exc.code == cheetah.Result.INVALID_ARGUMENT

            # 2. Inherited single-threaded Plan (no worker threads) continues working safely
            assert st_gf8.encode(d_st) == p_st
            assert st_gf8.verify(d_st, p_st) is True

            # 3. Freshly created ThreadPool + multithreaded Plan inside child works normally
            with cheetah.ThreadPool(2) as child_pool:
                child_mt = cheetah.Plan(12, 4, pool=child_pool)
                assert child_mt.encode(d_st) == p_st
                assert child_mt.verify(d_st, p_st) is True
                child_mt.close()

            # 4. Closing/GC-collecting inherited threaded handles in child skips dead-thread join (0 deadlock)
            mt_gf8.close()
            mt_gf16.close()
            pool.close()
            del st_gf8, mt_gf8, mt_gf16, pool
            gc.collect()
            code = 0
        except BaseException:
            import traceback

            traceback.print_exc()
            code = 2
        finally:
            os._exit(code)
    else:
        import signal
        import time

        deadline = time.monotonic() + 15.0
        status = 0
        reaped = False
        while time.monotonic() < deadline:
            wpid, st = os.waitpid(pid, os.WNOHANG)
            if wpid == pid:
                status = st
                reaped = True
                break
            time.sleep(0.01)
        if not reaped:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            os.waitpid(pid, 0)
            pytest.fail("fork() child timed out after 15s")
        assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, f"fork child failed: status={status}"
        assert mt_gf8.encode(d8) == p8
        assert mt_gf16.encode(d16) == p16
        mt_gf8.close()
        mt_gf16.close()
        st_gf8.close()
        pool.close()


@pytest.mark.skipif(not hasattr(os, "fork"), reason="POSIX os.fork() required")
def test_posix_fork_inside_buffer_callback_fails_closed_before_c_dispatch():
    """R2-P0-21: os.fork() triggered inside a Python buffer/sequence callback AFTER initial plan-open check
    MUST still fail closed before entering native C worker threads."""
    import signal
    import time
    import warnings

    mt_plan = cheetah.Plan(8, 4, num_threads=2)
    d8 = _make_shards(8, 512, seed=881)
    p8_ref = mt_plan.encode(d8)
    child_pid_holder: List[int] = []

    class ForkingShard:
        def __init__(self, payload: bytes) -> None:
            self._payload = payload

        def __buffer__(self, flags: int) -> memoryview:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=DeprecationWarning)
                pid = os.fork()
            if pid > 0:
                child_pid_holder.append(pid)
            return memoryview(self._payload)

    if sys.version_info >= (3, 12):
        parent_pid = os.getpid()
        # R3-P0-18 guard check: a pre-fork exception (e.g. wrong shard count before __buffer__)
        # MUST raise normally in the parent and NEVER execute os._exit(0)!
        with pytest.raises(cheetah.InvalidArgumentError) as pre_ei:
            try:
                mt_plan.encode([ForkingShard(d8[0])])  # type: ignore[list-item]
            finally:
                if os.getpid() != parent_pid:
                    os._exit(99)
        assert pre_ei.value.code == cheetah.Result.INVALID_COUNTS
        assert child_pid_holder == []

        # Calling encode with ForkingShard forks mid-staging (after Plan_encode_bytes top-of-call check).
        child_exit_code = 5
        try:
            got = mt_plan.encode([ForkingShard(d8[0]), *d8[1:]])  # type: ignore[list-item]
        except cheetah.InvalidArgumentError as exc:
            if os.getpid() != parent_pid:
                child_exit_code = 0 if exc.code == cheetah.Result.INVALID_ARGUMENT else 3
                try:
                    mt_plan.close()
                except BaseException:
                    child_exit_code = 4
                os._exit(child_exit_code)
            raise
        finally:
            if os.getpid() != parent_pid:
                os._exit(child_exit_code)

        assert got == p8_ref
        assert len(child_pid_holder) == 1
        cpid = child_pid_holder[0]
        deadline = time.monotonic() + 10.0
        reaped = False
        status = 0
        while time.monotonic() < deadline:
            wpid, st = os.waitpid(cpid, os.WNOHANG)
            if wpid == cpid:
                status = st
                reaped = True
                break
            time.sleep(0.01)
        if not reaped:
            try:
                os.kill(cpid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            os.waitpid(cpid, 0)
            pytest.fail("post-staging fork() child timed out")
        assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, f"child failed: status={status}"

    mt_plan.close()


def test_r3_list_and_tuple_subclasses_honor_overridden_sequence_protocol():
    """R3-P0-02: list and tuple subclasses overriding __getitem__/__iter__ must not read stale backing storage."""
    plan = cheetah.Plan(4, 2)
    real_data = _make_shards(4, 64, seed=314)
    expected_par = plan.encode(real_data)

    class ZeroBackedListSubclass(list):
        def __init__(self, hidden: List[bytes]) -> None:
            super().__init__([bytes(64) for _ in hidden])
            self._hidden = list(hidden)

        def __getitem__(self, idx):  # type: ignore[override]
            return self._hidden[idx]

        def __iter__(self):
            return iter(self._hidden)

    class ZeroBackedTupleSubclass(tuple):
        def __new__(cls, hidden: AbcSequence[object]):
            obj = super().__new__(cls, [bytes(64) if isinstance(x, (bytes, bytearray)) else False for x in hidden])
            obj._hidden = tuple(hidden)  # type: ignore[attr-defined]
            return obj

        def __getitem__(self, idx):  # type: ignore[override]
            return self._hidden[idx]  # type: ignore[attr-defined]

        def __iter__(self):
            return iter(self._hidden)  # type: ignore[attr-defined]

    sub_list_data = ZeroBackedListSubclass(real_data)
    sub_tup_data = ZeroBackedTupleSubclass(real_data)
    assert plan.encode(sub_list_data) == expected_par
    assert plan.encode(sub_tup_data) == expected_par  # type: ignore[arg-type]
    assert plan.verify(sub_list_data, expected_par) is True
    assert plan.verify(sub_tup_data, ZeroBackedTupleSubclass(expected_par)) is True  # type: ignore[arg-type]

    # Overridden list/tuple subclass erasure masks & shard containers during recovery and correction
    class MaskListSubclass(list):
        def __init__(self, real_mask: List[bool]) -> None:
            super().__init__([False] * len(real_mask))
            self._real_mask = real_mask

        def __getitem__(self, idx):  # type: ignore[override]
            return self._real_mask[idx]

        def __iter__(self):
            return iter(self._real_mask)

    real_mask = [True, False, False, True, False, False]
    degraded = [bytes(64), real_data[1], real_data[2], bytes(64), expected_par[0], expected_par[1]]
    rec_from_list_sub = plan.recover(
        ZeroBackedListSubclass(degraded),
        MaskListSubclass(real_mask),
    )
    assert rec_from_list_sub == real_data
    rec_from_tup_sub = plan.recover(
        ZeroBackedTupleSubclass(degraded),  # type: ignore[arg-type]
        ZeroBackedTupleSubclass(real_mask),  # type: ignore[arg-type]
    )
    assert rec_from_tup_sub == real_data


def test_r3_post_staging_fork_precedes_native_scratch_bytes_and_boolean_memoryview_masks(tmp_path: Path):
    """R3-P1-33, R3-P1-34, R3-P1-35, R3-P1-37, R3-P1-38, R3-P1-39 regression suite."""
    import importlib.util
    import signal
    import time
    import warnings

    # 1. R3-P1-37: Boolean memoryview erasure masks (`memoryview(...).cast("?")`) work across all erasure APIs
    p42 = cheetah.Plan(4, 2)
    d4 = _make_shards(4, 64, seed=707)
    par2 = p42.encode(d4)
    mv_mask = memoryview(bytearray([1, 0, 0, 0, 0, 1])).cast("?")
    deg_opt: List[Optional[bytes]] = [None, d4[1], d4[2], d4[3], par2[0], None]
    assert p42.recover(deg_opt, mv_mask) == d4  # type: ignore[arg-type]

    into_slots: List[object] = [bytearray(64), d4[1], d4[2], d4[3], par2[0], bytearray(64)]
    p42.recover_into(into_slots, mv_mask, flags=cheetah.RecoverFlags.ALL)  # type: ignore[arg-type]
    assert bytes(into_slots[0]) == d4[0] and bytes(into_slots[5]) == par2[1]  # type: ignore[arg-type]

    mv_mask_1 = memoryview(bytearray([1, 0, 0, 0, 0, 0])).cast("?")
    loc_rep = p42.locate([None, d4[1], d4[2], d4[3], par2[0], par2[1]], mv_mask_1)  # type: ignore[arg-type]
    assert loc_rep.num_erasures == 1 and loc_rep.num_errors == 0
    healed, corr_rep = p42.correct(
        [None, d4[1], d4[2], d4[3], par2[0], par2[1]],
        mv_mask_1,  # type: ignore[arg-type]
        flags=cheetah.CorrectFlags.ALL,
    )
    assert corr_rep.num_erasures == 1 and healed == [*d4, *par2]

    # Single memoryview passed as shard/update container MUST still be rejected with INVALID_ARGUMENT
    with pytest.raises(cheetah.InvalidArgumentError):
        p42.encode(memoryview(bytearray(64 * 4)))  # type: ignore[arg-type]

    # 2. R3-P1-38: Direct native fastcall embedded-NUL keyword aliases must be rejected with TypeError
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        p42._plan.encode_bytes(**{"data_shards\x00extra": d4})  # type: ignore[attr-defined]
    with pytest.raises(TypeError):
        p42._plan.verify(d4, **{"parity_shards\x00tail": par2})  # type: ignore[attr-defined]

    # 3. R3-P1-33: Callback-forked child with undersized 64 B workspace MUST report INVALID_ARGUMENT
    # (inherited threaded Plan rejection) BEFORE native cheetah_plan_scratch_bytes / WORKSPACE_TOO_SMALL!
    if hasattr(os, "fork") and sys.version_info >= (3, 12):
        mt_p = cheetah.Plan(64, 16, num_threads=2)
        d64 = _make_shards(64, 1024, seed=515)
        out16 = cheetah.alloc_shards(16, 1024)
        tiny_ws = cheetah.AlignedBuffer(64)
        assert mt_p.scratch_bytes(1024, cheetah.OpMask.ENCODE) > 64
        cpids: List[int] = []
        parent_pid = os.getpid()

        class ForkExporter:
            def __buffer__(self, flags: int) -> memoryview:
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=DeprecationWarning)
                    pid = os.fork()
                if pid > 0:
                    cpids.append(pid)
                return memoryview(d64[0])

        child_rc = 9
        parent_raised = False
        try:
            mt_p.encode_into([ForkExporter(), *d64[1:]], out16, workspace=tiny_ws)  # type: ignore[list-item]
        except cheetah.InvalidArgumentError as exc:
            if os.getpid() != parent_pid:
                child_rc = 0 if (exc.code == cheetah.Result.INVALID_ARGUMENT and "fork" in str(exc)) else 7
                os._exit(child_rc)
            # In parent, tiny_ws is legitimately too small -> WORKSPACE_TOO_SMALL!
            assert exc.code == cheetah.Result.WORKSPACE_TOO_SMALL
            parent_raised = True
        finally:
            if os.getpid() != parent_pid:
                os._exit(child_rc)
        assert parent_raised, "parent must raise WORKSPACE_TOO_SMALL on undersized 64 B workspace"

        assert len(cpids) == 1
        cpid = cpids[0]
        deadline = time.monotonic() + 10.0
        reaped = False
        st_code = 0
        while time.monotonic() < deadline:
            wp, st = os.waitpid(cpid, os.WNOHANG)
            if wp == cpid:
                st_code = st
                reaped = True
                break
            time.sleep(0.01)
        if not reaped:
            try:
                os.kill(cpid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            os.waitpid(cpid, 0)
            pytest.fail("R3-P1-33 child timed out")
        assert os.WIFEXITED(st_code) and os.WEXITSTATUS(st_code) == 0, f"R3-P1-33 child exit={st_code}"
        mt_p.close()

    # 4. R3-P1-34: Unpacked sdist missing `_csrc/tests/wire_vectors.json` must fail even with valid cwd/env
    fake_sdist = tmp_path / "fake_unpacked_sdist"
    fake_sdist.mkdir()
    (fake_sdist / "pyproject.toml").write_text("[project]\nname='cheetah-rs'\n", encoding="utf-8")
    real_vec = _resolve_wire_vectors_for_layout(Path(__file__).resolve().parents[1])
    fake_cwd = tmp_path / "cwd_with_vectors"
    (fake_cwd / "tests").mkdir(parents=True)
    (fake_cwd / "tests" / "wire_vectors.json").write_bytes(real_vec.read_bytes())
    with pytest.raises(pytest.fail.Exception, match="unpacked sdist is missing packaged wire vectors"):
        _resolve_wire_vectors_for_layout(fake_sdist, cwd=fake_cwd, env_override=str(real_vec))

    # 5. R3-P1-35: `file_protect.cmd_heal` traversal `shard_dir/data_0001.chk/../../restored.bin`
    # must NEVER create `data_0001.chk/` as a directory inside `shard_dir`!
    fp_path = Path(__file__).resolve().parents[1] / "examples" / "file_protect.py"
    if fp_path.is_file():
        spec = importlib.util.spec_from_file_location("cheetah_file_protect_ex", fp_path)
        assert spec is not None and spec.loader is not None
        fp_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fp_mod)
        src_bin = tmp_path / "orig.bin"
        src_bin.write_bytes(b"cheetah-r3-p1-35-payload" * 100)
        stripe_dir = tmp_path / "stripe_dir"
        fp_mod.cmd_encode(src_bin, stripe_dir, k=4, r=2)
        missing_shard = stripe_dir / "data_0001.chk"
        missing_shard.unlink()
        traversal_out = stripe_dir / "data_0001.chk" / ".." / ".." / "escaped_restored.bin"
        with pytest.raises(ValueError):
            fp_mod.cmd_heal(stripe_dir, traversal_out)
        assert not missing_shard.exists() and not missing_shard.is_dir()
        clean_out = tmp_path / "clean_restored.bin"
        fp_mod.cmd_heal(stripe_dir, clean_out)
        assert clean_out.read_bytes() == src_bin.read_bytes()
        assert missing_shard.is_file()

    # 6. R3-P1-39: Pre-enabled tracemalloc with large baseline (> 2 MiB) & peak must not fail or lose its peak!
    was_tr = tracemalloc.is_tracing()
    if not was_tr:
        tracemalloc.start()
    try:
        big_anchor = bytearray(2 * 1024 * 1024)
        spike = bytearray(2 * 1024 * 1024)
        del spike
        peak_before = tracemalloc.get_traced_memory()[1]
        assert peak_before >= len(big_anchor)
        test_large_plan_scratch_reuses_c_metadata_zero_per_call_allocs()
        assert tracemalloc.is_tracing() is True
        peak_after = tracemalloc.get_traced_memory()[1]
        assert peak_after >= peak_before, f"global tracemalloc peak was reset: {peak_before} -> {peak_after}"
        del big_anchor
    finally:
        if not was_tr:
            tracemalloc.stop()


def test_tuple_subclass_updates_slots_missing_attr_and_sdist_under_dist(tmp_path: Path):
    p = cheetah.Plan(4, 2)
    d = _make_shards(4, 64, seed=909)
    par_ref = [bytearray(x) for x in p.encode(d)]
    new_d1 = bytes([(b ^ 0x5A) for b in d[1]])
    delta_d1 = bytes([a ^ b for a, b in zip(d[1], new_d1)])
    exp_par = p.encode([d[0], new_d1, d[2], d[3]])

    class SubTuple2(tuple):
        def __new__(cls, idx: int, real_delta: bytes):
            obj = super().__new__(cls, (idx, bytes(len(real_delta))))
            obj._real = (idx, real_delta)  # type: ignore[attr-defined]
            return obj
        def __getitem__(self, i):  # type: ignore[override]
            return self._real[i]  # type: ignore[attr-defined]

    class SubTuple3(tuple):
        def __new__(cls, idx: int, old_b: bytes, real_new_b: bytes):
            obj = super().__new__(cls, (idx, old_b, old_b))
            obj._real = (idx, old_b, real_new_b)  # type: ignore[attr-defined]
            return obj
        def __getitem__(self, i):  # type: ignore[override]
            return self._real[i]  # type: ignore[attr-defined]

    par_sub2 = [bytearray(x) for x in par_ref]
    p.update_parity([SubTuple2(1, delta_d1)], par_sub2)  # type: ignore[list-item]
    assert [bytes(x) for x in par_sub2] == exp_par

    par_sub3 = [bytearray(x) for x in par_ref]
    p.update_parity([SubTuple3(1, d[1], new_d1)], par_sub3)  # type: ignore[list-item]
    assert [bytes(x) for x in par_sub3] == exp_par

    # Uninitialized __slots__ member `new_data` must raise InvalidArgumentError (not AttributeError),
    # while a user @property raising internal AttributeError must still propagate AttributeError!
    class UninitSlotsUpdate:
        __slots__ = ("original_index", "old_data", "new_data")
        def __init__(self) -> None:
            self.original_index = 0
            self.old_data = None

    with pytest.raises(cheetah.InvalidArgumentError):
        p.update_parity([UninitSlotsUpdate()], [bytearray(x) for x in par_ref])  # type: ignore[list-item]

    class RaisingPropUpdate:
        original_index = 0
        old_data = None
        @property
        def new_data(self) -> bytes:
            raise AttributeError("custom property bug")

    with pytest.raises(AttributeError, match="custom property bug"):
        p.update_parity([RaisingPropUpdate()], [bytearray(x) for x in par_ref])  # type: ignore[list-item]

    # Unpacked sdist nested under <repo>/dist/<pkg> without _csrc/tests/wire_vectors.json MUST fail!
    fake_repo = tmp_path / "repo"
    (fake_repo / "include").mkdir(parents=True)
    (fake_repo / "tests").mkdir(parents=True)
    (fake_repo / "CMakeLists.txt").write_text("project(cheetah)\n", encoding="utf-8")
    (fake_repo / "include" / "cheetah.h").write_text("/* stub */\n", encoding="utf-8")
    (fake_repo / "tests" / "wire_vectors.json").write_text("{}", encoding="utf-8")
    nested_sdist = fake_repo / "dist" / "cheetah_rs-3.1.0"
    nested_sdist.mkdir(parents=True)
    (nested_sdist / "pyproject.toml").write_text("[project]\nname='cheetah-rs'\n", encoding="utf-8")
    with pytest.raises(pytest.fail.Exception, match="unpacked sdist is missing packaged wire vectors"):
        _resolve_wire_vectors_for_layout(nested_sdist)


def test_file_protect_heal_rejects_dotdot_dangling_symlink(tmp_path: Path):
    # file_protect.cmd_heal must reject `missing/../dangling_symlink` without following the symlink!
    fp_path = Path(__file__).resolve().parents[1] / "examples" / "file_protect.py"
    spec = importlib.util.spec_from_file_location("file_protect_r5_mod", fp_path)
    assert spec is not None and spec.loader is not None
    fp_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fp_mod)

    src_file = tmp_path / "src.bin"
    src_file.write_bytes(b"cheetah-r5-heal-payload" * 20)
    sdir = tmp_path / "stripe_dir"
    fp_mod.cmd_encode(src_file, sdir, k=4, r=2)
    victim = tmp_path / "victim_outside.bin"
    dangling = tmp_path / "dangling_link"
    try:
        dangling.symlink_to(victim)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlink creation unavailable or unprivileged on this host: {exc}")
    sneaky_out = tmp_path / "missing_sub" / ".." / "dangling_link"
    with pytest.raises((ValueError, OSError)):
        fp_mod.cmd_heal(sdir, sneaky_out)
    assert not victim.exists()


def test_isa_engine_and_status_enum_parity():
    expected_isas = [
        (cheetah.CpuIsa.AUTO, 0, "AUTO"),
        (cheetah.CpuIsa.SCALAR, 1, "SCALAR"),
        (cheetah.CpuIsa.SSSE3, 2, "SSSE3"),
        (cheetah.CpuIsa.AVX2, 3, "AVX2"),
        (cheetah.CpuIsa.AVX2_GFNI, 4, "AVX2_GFNI"),
        (cheetah.CpuIsa.NEON, 5, "NEON"),
        (cheetah.CpuIsa.AVX512_GFNI, 6, "AVX512_GFNI"),
        (cheetah.CpuIsa.AVX512, 7, "AVX512"),
        (cheetah.CpuIsa.NEON_SHA3, 8, "NEON_SHA3"),
        (cheetah.CpuIsa.SVE2, 9, "SVE2"),
        (cheetah.CpuIsa.WASM_SIMD128, 10, "WASM_SIMD128"),
    ]
    assert len(list(cheetah.CpuIsa)) == 11
    for member, raw, name in expected_isas:
        assert int(member) == raw
        assert cheetah.CpuIsa(raw) is member
        assert cheetah.isa_name(member) == name

    expected_engines = [
        (cheetah.Engine.AUTO, 0, "AUTO"),
        (cheetah.Engine.DIRECT, 1, "DIRECT"),
        (cheetah.Engine.GF256_LCH, 2, "GF256_LCH"),
        (cheetah.Engine.PHILCH16, 3, "PHILCH16"),
        (cheetah.Engine.PHILCH32, 4, "PHILCH32"),
    ]
    assert len(list(cheetah.Engine)) == 5
    for eng, raw, name in expected_engines:
        assert int(eng) == raw
        assert cheetah.Engine(raw) is eng
        assert cheetah.engine_name(eng) == name

    assert len(list(cheetah.Result)) == 12
    for code in range(0, -12, -1):
        res = cheetah.Result(code)
        s = cheetah.result_string(res)
        assert s.startswith("CHEETAH_") and s != "CHEETAH_UNKNOWN_RESULT"

    for alias in ("wasm_simd128", "wasm-simd128", "simd128", cheetah.CpuIsa.WASM_SIMD128):
        with pytest.raises(cheetah.UnsupportedError) as exc_info:
            cheetah.Plan(4, 2, cpu_isa=alias)
        assert exc_info.value.code == cheetah.Result.PLATFORM_UNSUPPORTED

    # CHEETAH-R2-006: uninitialized Plan.__repr__ must not raise AttributeError
    uninit_plan = cheetah.Plan.__new__(cheetah.Plan)
    assert repr(uninit_plan) == "Plan(<uninitialized>)"
    closed_plan = cheetah.Plan(4, 2)
    closed_plan.close()
    assert repr(closed_plan) == "Plan(k=4, r=2, closed=True)"



def test_scratch_for_plan_ignores_max_updates_without_update_op():
    """Astra Round-2 P1 regression: Scratch.for_plan must not reserve update metadata when OpMask.UPDATE is omitted."""
    plan = cheetah.Plan(4, 2)
    non_update_mask = (
        cheetah.OpMask.ENCODE
        | cheetah.OpMask.RECOVER
        | cheetah.OpMask.VERIFY
        | cheetah.OpMask.LOCATE
        | cheetah.OpMask.CORRECT
    )
    # 1. max_updates > CHEETAH_MAX_SHARDS (16,777,217) is accepted by plan.scratch_bytes when UPDATE is absent;
    #    Scratch.for_plan must match and pass 0 to reserve_meta rather than failing with CheetahInvalidArgumentError.
    expected_ws = plan.scratch_bytes(64, op_mask=cheetah.OpMask.ENCODE, max_updates=16_777_217)
    sc_hi = cheetah.Scratch.for_plan(plan, 64, op_mask=cheetah.OpMask.ENCODE, max_updates=16_777_217)
    assert sc_hi.nbytes >= expected_ws

    # 2. max_updates == CHEETAH_MAX_SHARDS (16,777,216) without UPDATE must still work cleanly for encode/verify
    #    without reserving 384 MiB of unused CheetahParityUpdate metadata.
    sc_no_upd = cheetah.Scratch.for_plan(plan, 64, op_mask=non_update_mask, max_updates=16_777_216)
    data = [bytes([i + 1]) * 64 for i in range(4)]
    parity = plan.encode(data, workspace=sc_no_upd)
    assert plan.verify(data, parity, workspace=sc_no_upd)

    # 3. When OpMask.UPDATE IS requested, max_updates > plan.k must still fail closed, and type/sign checks hold.
    with pytest.raises(cheetah.InvalidArgumentError):
        cheetah.Scratch.for_plan(plan, 64, op_mask=cheetah.OpMask.UPDATE, max_updates=plan.k + 1)
    with pytest.raises((ValueError, OverflowError, cheetah.InvalidArgumentError)):
        cheetah.Scratch.for_plan(plan, 64, op_mask=cheetah.OpMask.ENCODE, max_updates=-1)
    with pytest.raises(TypeError):
        cheetah.Scratch.for_plan(plan, 64, op_mask=cheetah.OpMask.ENCODE, max_updates=True)  # type: ignore[arg-type]



def test_recover_zero_copy_intact_bytes_and_subblock_scrub():
    plan = cheetah.Plan(6, 3)
    s = 512
    blk = 128
    data = [bytes(((i * 31 + b * 11 + 5) & 0xFF) for b in range(s)) for i in range(6)]
    parity = plan.encode(data)

    # CH-OPT-07: intact immutable bytes objects are returned zero-copy via Py_INCREF
    degraded = [None, data[1], None, data[3], data[4], data[5], parity[0], parity[1], None]
    rec = plan.recover(degraded)
    assert rec == data
    assert rec[1] is data[1]
    assert rec[3] is data[3]
    assert rec[4] is data[4]
    assert rec[5] is data[5]

    # CH-BUG-11: witness_generate + beyond-floor(R/2) Mode A scrub_extents
    all_orig = [*data, *parity]
    tags_raw = plan.witness_generate(0xFEEDFACE12345678, all_orig, block_bytes=blk)
    assert isinstance(tags_raw, bytes) and len(tags_raw) == 9 * (s // blk) * 16
    shards_mut = [bytearray(x) for x in all_orig]
    tags_mut = bytearray(tags_raw)
    # Corrupt 2 data shards + 1 tag on block 2 (3 == R culprits > floor(R/2) = 1)
    shards_mut[0][2 * blk + 9] ^= 0xAA
    shards_mut[4][2 * blk + 77] ^= 0x55
    tags_mut[(8 * (s // blk) + 2) * 16] ^= 0x01
    ws = cheetah.AlignedBuffer(plan.scrub_scratch_bytes(s, block_bytes=blk))
    rep = plan.scrub_extents(
        0xFEEDFACE12345678, shards_mut, tags_mut, block_bytes=blk, workspace=ws
    )
    assert rep.blocks_total == s // blk
    assert rep.blocks_healed == 1
    assert rep.uncorrectable_blocks == 0
    assert rep.tags_regenerated == 1
    assert rep.witness_mode == 1
    assert [bytes(x) for x in shards_mut] == all_orig
    assert bytes(tags_mut) == tags_raw



def test_scrub_tagless_auto_heal_prevalidated_and_stub_parity():
    import ast
    from pathlib import Path

    # 1. Automated __init__.py vs __init__.pyi export parity check
    pkg_dir = Path(cheetah.__file__).resolve().parent
    pyi_path = pkg_dir / "__init__.pyi"
    assert pyi_path.is_file()
    tree = ast.parse(pyi_path.read_text(encoding="utf-8"))
    pyi_names = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            pyi_names.add(node.name)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            pyi_names.add(node.target.id)
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    pyi_names.add(tgt.id)
        elif isinstance(node, ast.If):
            for sub in [*node.body, *node.orelse]:
                if isinstance(sub, ast.Assign):
                    for tgt in sub.targets:
                        if isinstance(tgt, ast.Name):
                            pyi_names.add(tgt.id)
                elif isinstance(sub, ast.AnnAssign) and isinstance(sub.target, ast.Name):
                    pyi_names.add(sub.target.id)
    runtime_all = set(cheetah.__all__)
    missing_in_pyi = runtime_all - pyi_names
    assert not missing_in_pyi, f"Exports missing from __init__.pyi: {sorted(missing_in_pyi)}"
    for sym in runtime_all:
        assert hasattr(cheetah, sym), f"__all__ symbol {sym!r} missing at runtime"

    # 2. Tagless Mode B (tags_inout=None): |S| = 2 <= R - 1 parity-verified promotion
    plan = cheetah.Plan(6, 3)
    s = 512
    blk = 128
    data = [bytes(((i * 47 + b * 19 + 7) & 0xFF) for b in range(s)) for i in range(6)]
    parity = plan.encode(data)
    all_orig = [*data, *parity]

    shards_b = [bytearray(x) for x in all_orig]
    shards_b[0][0 * blk + 11] ^= 0x11
    shards_b[3][1 * blk + 22] ^= 0x22
    shards_b[0][2 * blk + 33] ^= 0x44
    shards_b[3][2 * blk + 44] ^= 0x88

    # VERIFY_ONLY accepts immutable read-only `bytes` buffers and writes 0 bytes
    rep_verify_b = plan.scrub_extents(
        0x1234, [bytes(x) for x in shards_b], None, block_bytes=blk, flags=cheetah.ScrubFlags.VERIFY_ONLY
    )
    assert rep_verify_b.witness_mode == 0
    assert rep_verify_b.blocks_healed == 3
    assert rep_verify_b.bytes_rewritten == 0

    rep_heal_b = plan.scrub_extents(0x1234, shards_b, None, block_bytes=blk)
    assert rep_heal_b.witness_mode == 0
    assert rep_heal_b.blocks_healed == 3
    assert rep_heal_b.uncorrectable_blocks == 0
    assert rep_heal_b.bytes_rewritten > 0
    assert [bytes(x) for x in shards_b] == all_orig

    # Tagless Mode B |S| == R = 3 fails closed by default, heals with ALLOW_UNVERIFIED_R_PROMOTION
    shards_b3 = [bytearray(x) for x in all_orig]
    shards_b3[1][0 * blk + 2] ^= 0x10
    shards_b3[2][1 * blk + 2] ^= 0x20
    shards_b3[5][2 * blk + 2] ^= 0x40
    shards_b3[1][3 * blk + 5] ^= 0x91
    shards_b3[2][3 * blk + 6] ^= 0x92
    shards_b3[5][3 * blk + 7] ^= 0x93

    with pytest.raises(cheetah.UncorrectableError):
        plan.scrub_extents(0x2345, shards_b3, None, block_bytes=blk)

    shards_b3 = [bytearray(x) for x in all_orig]
    shards_b3[1][0 * blk + 2] ^= 0x10
    shards_b3[2][1 * blk + 2] ^= 0x20
    shards_b3[5][2 * blk + 2] ^= 0x40
    shards_b3[1][3 * blk + 5] ^= 0x91
    shards_b3[2][3 * blk + 6] ^= 0x92
    shards_b3[5][3 * blk + 7] ^= 0x93
    rep_promo = plan.scrub_extents(
        0x2345,
        shards_b3,
        None,
        block_bytes=blk,
        flags=cheetah.ScrubFlags.ALLOW_UNVERIFIED_R_PROMOTION,
    )
    assert rep_promo.uncorrectable_blocks == 0
    assert [bytes(x) for x in shards_b3] == all_orig

    # 3. Mode A witness SCRUB_AUTO_HEAL + VERIFY_ONLY (on immutable bytes) + DATA_ONLY
    tags_raw = plan.witness_generate(0x3456, all_orig, block_bytes=blk)
    shards_a = [bytearray(x) for x in all_orig]
    tags_a = bytearray(tags_raw)
    shards_a[0][1 * blk + 4] ^= 0xAA
    shards_a[2][1 * blk + 8] ^= 0x55
    shards_a[7][1 * blk + 12] ^= 0xFF

    rep_vo_a = plan.scrub_extents(
        0x3456,
        [bytes(x) for x in shards_a],
        bytes(tags_a),
        block_bytes=blk,
        flags=cheetah.ScrubFlags.VERIFY_ONLY,
    )
    assert rep_vo_a.witness_mode == 1 and rep_vo_a.blocks_healed == 1 and rep_vo_a.bytes_rewritten == 0

    rep_do_a = plan.scrub_extents(
        0x3456, shards_a, tags_a, block_bytes=blk, flags=cheetah.ScrubFlags.DATA_ONLY
    )
    assert rep_do_a.blocks_healed == 1
    assert bytes(shards_a[0]) == all_orig[0] and bytes(shards_a[2]) == all_orig[2]
    assert bytes(shards_a[7]) != all_orig[7]

    rep_full_a = plan.scrub_extents(0x3456, shards_a, tags_a, block_bytes=blk)
    assert rep_full_a.uncorrectable_blocks == 0
    assert [bytes(x) for x in shards_a] == all_orig
    assert bytes(tags_a) == tags_raw

    # 4. PREVALIDATED on recover_into, correct, and correct_into
    rec_bufs = [bytearray(x) for x in all_orig]
    erased = [idx in (0, 4, 8) for idx in range(9)]
    for idx in (0, 4, 8):
        rec_bufs[idx][:] = b"\x00" * s
    plan.recover_into(
        rec_bufs,
        erased,
        flags=cheetah.RecoverFlags.ALL | cheetah.RecoverFlags.PREVALIDATED,
    )
    assert [bytes(x) for x in rec_bufs] == all_orig

    cor_in = list(all_orig)
    cor_in[6] = None
    cor_in[1] = bytes([cor_in[1][0] ^ 0xFE]) + cor_in[1][1:]
    healed_out, rep_cor = plan.correct(
        cor_in,
        flags=cheetah.CorrectFlags.ALL | cheetah.CorrectFlags.PREVALIDATED,
    )
    assert rep_cor.error_indices == (1,) and rep_cor.num_erasures == 1
    assert healed_out == all_orig

    cor_bufs = [bytearray(x) for x in all_orig]
    erased_cor = [i == 7 for i in range(9)]
    cor_bufs[7][:] = b"\x00" * s
    cor_bufs[3][17] ^= 0x7B
    rep_ci = plan.correct_into(
        cor_bufs,
        erased_cor,
        flags=cheetah.CorrectFlags.ALL | cheetah.CorrectFlags.PREVALIDATED,
    )
    assert rep_ci.error_indices == (3,) and rep_ci.num_erasures == 1
    assert [bytes(x) for x in cor_bufs] == all_orig

    # 5. R6 regressions: partial-heal UncorrectableError.report, PREVALIDATED overlap guard,
    #    non-pow2 block_bytes=192, R==0/flags precedence, and clean PyErr on stripe_id/block_bytes overflow!
    for bad_sid in (-1, 1 << 64):
        with pytest.raises(cheetah.InvalidArgumentError) as exc_info:
            plan.witness_generate(bad_sid, all_orig, block_bytes=blk)
        assert exc_info.value.code == cheetah.Result.INVALID_ARGUMENT
    for bad_blk in (-1, 1 << 64, 192):
        with pytest.raises(cheetah.InvalidArgumentError) as exc_info:
            plan.witness_generate(1, [b"\x00" * 384] * 9, block_bytes=bad_blk)
        assert exc_info.value.code == cheetah.Result.INVALID_SIZE

    with cheetah.Plan(4, 0) as p_r0:
        with pytest.raises(cheetah.UnsupportedError):
            p_r0.witness_generate(1, all_orig[:4], block_bytes=192)
        with pytest.raises(cheetah.UnsupportedError):
            p_r0.scrub_extents(1, [bytearray(x) for x in all_orig[:4]], block_bytes=192)
        with pytest.raises(cheetah.InvalidArgumentError) as exc_info:
            p_r0.scrub_extents(1, [bytearray(x) for x in all_orig[:4]], flags=0x80, block_bytes=192)
        assert exc_info.value.code == cheetah.Result.INVALID_ARGUMENT

    shared_slab = bytearray(s * 2)
    ov_bufs = [memoryview(shared_slab)[0:s], memoryview(shared_slab)[s // 2 : s // 2 + s]] + [
        bytearray(x) for x in all_orig[2:]
    ]
    with pytest.raises(cheetah.InvalidArgumentError):
        plan.recover_into(
            ov_bufs,
            [i < 2 for i in range(9)],
            flags=cheetah.RecoverFlags.ALL | cheetah.RecoverFlags.PREVALIDATED,
        )
    with pytest.raises(cheetah.InvalidArgumentError):
        plan.correct_into(
            ov_bufs,
            [i == 0 for i in range(9)],
            flags=cheetah.CorrectFlags.ALL | cheetah.CorrectFlags.PREVALIDATED,
        )

    part_sh = [bytearray(x) for x in all_orig]
    part_tags = bytearray(tags_raw)
    for j in range(4):
        part_sh[j][0] ^= 0xFF  # LBA 0: 4 > R=3 corruptions -> uncorrectable
    part_sh[5][blk] ^= 0x5A    # LBA 1: healable data rot
    part_tags[(6 * (s // blk) + 1) * 16] ^= 0xA5  # LBA 1 shard 6: healable tag rot
    with pytest.raises(cheetah.UncorrectableError) as uncorr_exc:
        plan.scrub_extents(0x3456, part_sh, part_tags, block_bytes=blk)
    assert uncorr_exc.value.report is not None
    assert uncorr_exc.value.report.uncorrectable_blocks == 1
    assert uncorr_exc.value.report.blocks_healed == 1
    assert uncorr_exc.value.report.tags_regenerated == 1
    assert bytes(part_sh[5][blk : 2 * blk]) == all_orig[5][blk : 2 * blk]
