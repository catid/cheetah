"""Comprehensive test suite for the cheetah_rs Python package."""

from __future__ import annotations

import concurrent.futures
import gc
import mmap
import os
import random
import tempfile
import tracemalloc
from typing import List, Optional

import pytest

import cheetah_rs as cheetah


def _make_shards(k: int, shard_bytes: int, seed: int = 12345) -> List[bytes]:
    rng = random.Random(seed)
    return [rng.randbytes(shard_bytes) for _ in range(k)]


def _flip_byte(buf: bytes, offset: int, mask: int = 0x5A) -> bytes:
    ba = bytearray(buf)
    ba[offset] ^= mask
    return bytes(ba)


def test_metadata_and_diagnostics():
    assert cheetah.__version__ == "2.1.0"
    assert cheetah.VERSION_INFO == (2, 1, 0)
    assert cheetah.API_VERSION == 2
    assert cheetah.HAS_SHARD_EC is True
    assert cheetah.ALIGNMENT == 64
    assert cheetah.GRANULARITY == 64
    assert cheetah.MAX_SHARDS == 16_777_216
    assert cheetah.is_supported() is True

    det = cheetah.detected_isa()
    assert det != cheetah.CpuIsa.AUTO
    assert len(cheetah.isa_name(det)) > 0

    isas = cheetah.supported_isas()
    assert cheetah.CpuIsa.SCALAR in isas
    assert det in isas
    assert cheetah.isa_name(cheetah.CpuIsa.AVX512_GFNI) == "AVX512_GFNI"
    assert cheetah.engine_name(cheetah.Engine.DIRECT) == "DIRECT"
    assert cheetah.result_string(cheetah.Result.SUCCESS) == "CHEETAH_SUCCESS"


def test_aligned_buffer_protocol_and_helpers():
    buf = cheetah.AlignedBuffer(256, fill=0xAB)
    assert len(buf) == 256
    assert buf.nbytes == 256
    assert buf.is_aligned is True
    assert buf.address % 64 == 0
    assert buf.tobytes() == bytes([0xAB]) * 256

    mv = memoryview(buf)
    assert len(mv) == 256
    assert mv[0] == 0xAB
    mv[0] = 0x42
    assert buf.tobytes()[0] == 0x42
    mv.release()

    buf.fill(0x11)
    assert buf.tobytes() == bytes([0x11]) * 256

    buf2 = cheetah.AlignedBuffer.from_bytes(b"hello world" * 10)
    assert buf2.address % 64 == 0
    assert buf2.tobytes() == b"hello world" * 10

    empty = cheetah.AlignedBuffer(0)
    assert len(empty) == 0
    assert empty.tobytes() == b""
    assert empty.address % 64 == 0

    shards = cheetah.alloc_shards(4, 128, fill=7)
    assert len(shards) == 4
    assert all(s.address % 64 == 0 and len(s) == 128 for s in shards)

    with pytest.raises(ValueError):
        cheetah.AlignedBuffer(-1)
    with pytest.raises(ValueError):
        cheetah.AlignedBuffer(64, fill=256)
    with pytest.raises(ValueError):
        buf.fill(-1)


@pytest.mark.parametrize(
    "k,r,shard_bytes,engine",
    [
        (1, 1, 64, cheetah.Engine.DIRECT),
        (8, 1, 128, cheetah.Engine.DIRECT),
        (10, 2, 192, cheetah.Engine.DIRECT),
        (16, 4, 1408, cheetah.Engine.DIRECT),
        (40, 12, 512, cheetah.Engine.GF256_LCH),
        (192, 64, 256, cheetah.Engine.GF256_LCH),
        (300, 20, 128, cheetah.Engine.DIRECT),
        (300, 40, 256, cheetah.Engine.TOWER_LCH),
        (512, 128, 192, cheetah.Engine.AUTO),
    ],
)
def test_encode_decode_verify_roundtrip_all_engines(k, r, shard_bytes, engine):
    codec = cheetah.Codec(k, r, shard_bytes, engine=engine)
    assert codec.k == k
    assert codec.r == r
    assert codec.n == k + r
    assert len(codec.engine_detail) > 0
    assert "Codec(" in repr(codec)

    data = _make_shards(k, shard_bytes, seed=k * 1000 + r)
    parity = codec.encode(data)
    assert len(parity) == r
    assert all(isinstance(p, bytes) and len(p) == shard_bytes for p in parity)

    # Intact verify
    assert codec.verify(data, parity) is True

    # Corrupted verify
    bad_data = list(data)
    bad_data[0] = _flip_byte(bad_data[0], 17)
    assert codec.verify(bad_data, parity) is False

    # Erase up to min(k, r) data shards and recover
    rng = random.Random(k * 31 + r)
    erase_cnt = min(k, r)
    erased_data_idx = set(rng.sample(range(k), erase_cnt))
    partial_data: List[Optional[bytes]] = [
        None if i in erased_data_idx else data[i] for i in range(k)
    ]
    partial_par: List[Optional[bytes]] = list(parity)
    recovered = codec.decode(partial_data, partial_par)
    assert recovered == data

    # Mixed data + parity erasures with decode_all
    if r >= 2 and k >= 2:
        p_data: List[Optional[bytes]] = list(data)
        p_par: List[Optional[bytes]] = list(parity)
        p_data[0] = None
        p_par[0] = None
        rec_d, rec_p = codec.decode_all(p_data, p_par)
        assert rec_d == data
        assert rec_p == parity


def test_cross_isa_bit_exact_wire_parity():
    isas = cheetah.supported_isas()
    assert len(isas) >= 1
    cases = [
        (16, 4, 192, cheetah.Engine.DIRECT),
        (10, 1, 128, cheetah.Engine.DIRECT),
        (12, 2, 128, cheetah.Engine.DIRECT),
        (64, 16, 256, cheetah.Engine.GF256_LCH),
        (260, 16, 128, cheetah.Engine.DIRECT),
        (300, 40, 192, cheetah.Engine.TOWER_LCH),
    ]
    for k, r, sb, eng in cases:
        data = _make_shards(k, sb, seed=k * 7 + r)
        ref_codec = cheetah.Codec(k, r, sb, engine=eng, cpu_isa=isas[0])
        ref_par = ref_codec.encode(data)
        for isa in isas[1:]:
            c = cheetah.Codec(k, r, sb, engine=eng, cpu_isa=isa)
            assert c.isa == isa
            par = c.encode(data)
            assert par == ref_par, f"wire mismatch between {isas[0].name} and {isa.name} on {k}+{r}"
            assert c.verify(data, ref_par) is True

            # Cross-ISA decode (encode on ref, decode on isa)
            lost_d: List[Optional[bytes]] = list(data)
            lost_d[0] = None
            if r >= 2:
                lost_d[k - 1] = None
            assert c.decode(lost_d, ref_par) == data


def test_philch32_large_n_above_65536():
    k, r, sb = 65537, 4, 128
    # Use repeated zero/constant read-only buffers for fast setup (zero-page dedup is legal!)
    zero = cheetah.AlignedBuffer(sb, fill=0)
    one = cheetah.AlignedBuffer(sb, fill=0x3C)
    data = [one if (i % 97 == 0) else zero for i in range(k)]

    codec = cheetah.Codec(k, r, sb, engine="tower_lch")
    assert codec.engine == cheetah.Engine.TOWER_LCH
    par = codec.encode(data)
    assert len(par) == r
    assert codec.verify(data, par) is True

    # Recover 2 erased data shards
    partial_d: List[Optional[cheetah.AlignedBuffer]] = list(data)
    partial_d[0] = None
    partial_d[65536] = None
    rec = codec.decode(partial_d, par)
    assert rec[0] == one.tobytes()
    assert rec[65536] == zero.tobytes()

    # Cross-ISA parity with SCALAR on N > 65536
    scalar_codec = cheetah.Codec(k, r, sb, engine="tower_lch", cpu_isa="scalar")
    assert scalar_codec.encode(data) == par


def test_shard_ec_locate_and_correct_bytes_and_inplace():
    for k, r, sb, eng in [
        (16, 6, 192, cheetah.Engine.DIRECT),
        (64, 8, 256, cheetah.Engine.GF256_LCH),
        (300, 10, 192, cheetah.Engine.TOWER_LCH),
    ]:
        codec = cheetah.Codec(k, r, sb, engine=eng)
        data = _make_shards(k, sb, seed=k + r)
        parity = codec.encode(data)

        # Clean locate
        rep_clean = codec.locate(data, parity)
        assert rep_clean == cheetah.ErrorReport(
            error_indices=(), num_errors=0, num_erasures=0, truncated=False
        )

        # Mixed 2 unknown errors (1 data + 1 parity) + 2 erasures (2*2 + 2 = 6 <= r)
        corrupt_d: List[Optional[bytes]] = list(data)
        corrupt_p: List[Optional[bytes]] = list(parity)
        corrupt_d[1] = _flip_byte(data[1], 5)
        corrupt_p[2] = _flip_byte(parity[2], 77)
        corrupt_d[0] = None
        corrupt_p[0] = None

        rep = codec.locate(corrupt_d, corrupt_p)
        assert rep.num_errors == 2
        assert rep.num_erasures == 2
        assert rep.error_indices == (1, k + 2)
        assert rep.truncated is False

        # Truncated report check (max_locations=1)
        rep_trunc = codec.locate(corrupt_d, corrupt_p, max_locations=1)
        assert rep_trunc.num_errors == 2
        assert rep_trunc.error_indices == (1,)
        assert rep_trunc.truncated is True

        # Returning correct() DATA_ONLY: repairs data + recovers erased data, keeps parity untouched
        fixed_d, out_p, rep_d = codec.correct(corrupt_d, corrupt_p, correct_parity=False)
        assert fixed_d == data
        assert out_p[0] is None
        assert out_p[2] == corrupt_p[2]
        assert rep_d.error_indices == (1, k + 2)

        # Returning correct() ALL: repairs both data & parity + recovers all erasures
        fixed_d2, fixed_p2, rep_all = codec.correct(corrupt_d, corrupt_p, correct_parity=True)
        assert fixed_d2 == data
        assert fixed_p2 == parity
        assert rep_all.error_indices == (1, k + 2)

        # In-place zero-copy correct_into() with AlignedBuffer + reusable workspace
        ws = codec.alloc_workspace(sb, for_correct=True)
        ab_d: List[Optional[cheetah.AlignedBuffer]] = [
            None if i == 0 else cheetah.AlignedBuffer.from_bytes(corrupt_d[i])  # type: ignore[arg-type]
            for i in range(k)
        ]
        ab_p: List[Optional[cheetah.AlignedBuffer]] = [
            None if j == 0 else cheetah.AlignedBuffer.from_bytes(corrupt_p[j])  # type: ignore[arg-type]
            for j in range(r)
        ]
        rec_d = [cheetah.AlignedBuffer(sb) if i == 0 else None for i in range(k)]
        rec_p = [cheetah.AlignedBuffer(sb) if j == 0 else None for j in range(r)]
        rep_in = codec.correct_into(
            ab_d,
            ab_p,
            rec_d,
            rec_p,
            flags=cheetah.CorrectFlags.ALL,
            workspace=ws,
        )
        assert rep_in.error_indices == (1, k + 2)
        assert rec_d[0].tobytes() == data[0]  # type: ignore[union-attr]
        assert rec_p[0].tobytes() == parity[0]  # type: ignore[union-attr]
        for i in range(1, k):
            assert ab_d[i].tobytes() == data[i]  # type: ignore[union-attr]
        for j in range(1, r):
            assert ab_p[j].tobytes() == parity[j]  # type: ignore[union-attr]

        # Exceeding RS radius (2*e > r) must raise UncorrectableError and NEVER mutate buffers!
        too_many = [bytearray(d) for d in data]
        num_bad = r // 2 + 1
        for idx in range(num_bad):
            too_many[idx][0] ^= 0xFF
        snapshot = [bytes(b) for b in too_many]
        with pytest.raises(cheetah.UncorrectableError) as ei:
            codec.correct_into(too_many, parity, flags=cheetah.CorrectFlags.DATA_ONLY)
        assert ei.value.code == cheetah.Result.UNCORRECTABLE
        assert [bytes(b) for b in too_many] == snapshot


def test_zero_copy_into_aligned_and_unaligned_and_mmap():
    k, r, sb = 12, 4, 4096
    codec = cheetah.Codec(k, r, sb)
    ws = codec.alloc_workspace(sb, for_correct=True)

    # 1. AlignedBuffer zero-copy encode_into / decode_into + repr()
    ab_data = [cheetah.AlignedBuffer.from_bytes(b) for b in _make_shards(k, sb, seed=99)]
    ab_par = cheetah.alloc_shards(r, sb)
    assert "AlignedBuffer(size=4096" in repr(ab_data[0])
    assert "AlignedBuffer(size=0" in repr(cheetah.AlignedBuffer(0))
    codec.encode_into(ab_data, ab_par, workspace=ws)
    assert codec.verify(ab_data, ab_par, workspace=ws) is True

    ab_rec = [cheetah.AlignedBuffer(sb) if i in (2, 7) else None for i in range(k)]
    partial_d: List[Optional[cheetah.AlignedBuffer]] = [
        None if i in (2, 7) else ab_data[i] for i in range(k)
    ]
    codec.decode_into(partial_d, ab_par, ab_rec, workspace=ws)
    assert ab_rec[2].tobytes() == ab_data[2].tobytes()  # type: ignore[union-attr]
    assert ab_rec[7].tobytes() == ab_data[7].tobytes()  # type: ignore[union-attr]

    # 2. Unaligned bytearray / memoryview staging fallback
    ba_data = [bytearray(b.tobytes()) for b in ab_data]
    ba_par = [bytearray(sb) for _ in range(r)]
    codec.encode_into(ba_data, ba_par)
    assert [bytes(p) for p in ba_par] == [p.tobytes() for p in ab_par]

    # 3. mmap page-aligned (4096B -> 64B aligned) zero-copy interop (runs even without NumPy)
    with tempfile.TemporaryFile() as f:
        f.write(b"".join(b.tobytes() for b in ab_data))
        f.flush()
        with mmap.mmap(f.fileno(), k * sb, access=mmap.ACCESS_READ) as mm:
            mm_views = [memoryview(mm)[i * sb : (i + 1) * sb] for i in range(k)]
            assert codec.encode(mm_views) == [p.tobytes() for p in ab_par]
            for v in mm_views:
                v.release()


def test_numpy_zero_copy_interop():
    np = pytest.importorskip("numpy")
    k, r, sb = 12, 4, 4096
    codec = cheetah.Codec(k, r, sb)
    ws = codec.alloc_workspace(sb)
    ab_data = [cheetah.AlignedBuffer.from_bytes(b) for b in _make_shards(k, sb, seed=99)]
    ab_par = cheetah.alloc_shards(r, sb)
    codec.encode_into(ab_data, ab_par, workspace=ws)
    np_views = [np.frombuffer(b, dtype=np.uint8) for b in ab_data]
    np_out = [np.frombuffer(b, dtype=np.uint8) for b in cheetah.alloc_shards(r, sb)]
    codec.encode_into(np_views, np_out, workspace=ws)
    assert all(np.array_equal(np_out[j], np.frombuffer(ab_par[j], dtype=np.uint8)) for j in range(r))


def test_security_and_abi_regressions():
    import sys

    # 1. Oversized and negative integer wraparound must never silently wrap
    with pytest.raises(cheetah.InvalidArgumentError):
        cheetah.Codec((1 << 64) + 4, 2, 64)
    with pytest.raises(cheetah.InvalidArgumentError):
        cheetah.Codec(-(1 << 64) + 4, 2, 64)
    with pytest.raises(cheetah.InvalidArgumentError):
        cheetah.Codec(4, (1 << 64) + 2, 64)
    with pytest.raises(cheetah.InvalidArgumentError):
        cheetah.Codec(4, 2, 64, num_threads=(1 << 64) + 1)
    with pytest.raises(cheetah.InvalidArgumentError):
        cheetah.Codec(4, 2, 64, num_threads=-1)

    codec = cheetah.Codec(4, 2, 64)
    d = cheetah.alloc_shards(4, 64, fill=1)
    p = cheetah.alloc_shards(2, 64)
    codec.encode_into(d, p)
    with pytest.raises(cheetah.InvalidArgumentError):
        codec.correct_into(d, p, flags=1 << 32)
    with pytest.raises(cheetah.InvalidArgumentError):
        codec.correct_into(d, p, flags=-1)

    # 2. Diagnostic helpers must not truncate 64-bit ints to 32-bit enums
    assert cheetah.isa_name((1 << 32) + int(cheetah.CpuIsa.AVX2_GFNI)) == "UNKNOWN_ISA"
    assert cheetah.engine_name((1 << 32) + int(cheetah.Engine.DIRECT)) == "UNKNOWN_ENGINE"
    assert cheetah.result_string(1 << 32) == "CHEETAH_UNKNOWN_RESULT"

    # 3. _Plan is immutable: cannot construct NULL-handle instance, and __init__ is a safe no-op
    plan_cls = type(codec._plan)
    with pytest.raises(TypeError):
        plan_cls.__new__(plan_cls)
    codec._plan.__init__(8, 4, 64)  # type: ignore[misc]
    assert codec.k == 4 and codec.r == 2
    assert codec.verify(d, p) is True

    # 4. Reentrant __buffer__ mutating caller's list mid-acquisition must not UAF (Python 3.12+)
    if sys.version_info >= (3, 12):
        shards: List[object] = []

        class MutatingExporter:
            def __init__(self, payload: bytes) -> None:
                self._buf = payload

            def __buffer__(self, flags: int) -> memoryview:
                shards.clear()
                return memoryview(self._buf)

        raw = _make_shards(4, 64, seed=55)
        shards.extend([MutatingExporter(raw[0]), raw[1], raw[2], raw[3]])
        out = cheetah.alloc_shards(2, 64)
        codec.encode_into(shards, out)  # type: ignore[arg-type]
        assert shards == []
        assert [b.tobytes() for b in out] == codec.encode(raw)


def test_r_zero_and_edge_cases():
    data = _make_shards(4, 64, seed=7)
    codec0 = cheetah.Codec(4, 0, 64)
    assert codec0.encode(data) == []
    assert codec0.decode(data, []) == data
    with pytest.raises(cheetah.NeedMoreDataError):
        codec0.decode([None, data[1], data[2], data[3]], [])
    with pytest.raises(cheetah.UnsupportedError):
        codec0.verify(data, [])
    with pytest.raises(cheetah.UnsupportedError):
        codec0.locate(data, [])
    with pytest.raises(cheetah.UnsupportedError):
        codec0.correct(data, [])


def test_overlap_and_argument_validation():
    codec = cheetah.Codec(4, 2, 128)
    data = cheetah.alloc_shards(4, 128, fill=3)
    par = cheetah.alloc_shards(2, 128)
    ws = codec.alloc_workspace(128)

    # Duplicate writable output buffer -> overlap error!
    with pytest.raises(cheetah.InvalidArgumentError):
        codec.encode_into(data, [par[0], par[0]], workspace=ws)

    # Output overlapping input -> overlap error!
    with pytest.raises(cheetah.InvalidArgumentError):
        codec.encode_into(data, [data[0], par[1]], workspace=ws)

    # Workspace overlapping output -> overlap error!
    big_ws = cheetah.AlignedBuffer(max(codec.workspace_bytes(128), 256))
    sub_par = memoryview(big_ws)[:128]
    with pytest.raises(cheetah.InvalidArgumentError):
        codec.encode_into(data, [sub_par, par[1]], workspace=big_ws)
    sub_par.release()

    # Duplicate read-only inputs (zero-page dedup) MUST be allowed!
    codec.encode_into([data[0], data[0], data[0], data[0]], par, workspace=ws)

    # Unaligned workspace rejected with InvalidArgumentError (subclass of ValueError)
    unaligned_ws = bytearray(codec.workspace_bytes(128) + 64)
    mv_unaligned = memoryview(unaligned_ws)[1:]
    with pytest.raises((cheetah.InvalidArgumentError, ValueError)):
        codec.encode_into(data, par, workspace=mv_unaligned)
    mv_unaligned.release()

    # Wrong shard length / non-multiple of 64
    with pytest.raises(cheetah.InvalidArgumentError):
        codec.encode([b"a" * 63] * 4)
    with pytest.raises(cheetah.InvalidArgumentError):
        codec.encode([b"a" * 64] * 3)

    # Too many erasures
    with pytest.raises(cheetah.NeedMoreDataError):
        codec.decode([None, None, None, data[3]], [par[0], par[1]])
    with pytest.raises(cheetah.NeedMoreDataError):
        codec.decode([None] * 4, [None] * 2)

    # Invalid strings / counts
    with pytest.raises(cheetah.InvalidArgumentError):
        cheetah.Codec(0, 2, 64)
    with pytest.raises(cheetah.InvalidArgumentError):
        cheetah.Codec(4, 2, 64, engine="bogus")
    with pytest.raises(cheetah.InvalidArgumentError):
        cheetah.Codec(4, 2, 64, cpu_isa="bogus")


def test_oneshot_and_split_join_helpers():
    blob = os.urandom(12345)
    shards, orig_len = cheetah.split_bytes(blob, k=8)
    assert orig_len == 12345
    assert len(shards) == 8
    assert all(len(s) % 64 == 0 for s in shards)

    par = cheetah.encode(shards, r=3)
    assert cheetah.verify(shards, par) is True

    # Lose 3 shards and recover original payload
    damaged: List[Optional[bytes]] = list(shards)
    damaged[1] = None
    damaged[4] = None
    damaged[7] = None
    recovered = cheetah.decode(damaged, par)
    assert cheetah.join_bytes(recovered, orig_len) == blob

    # Corrupt 1 shard + erase 1 shard, self-heal via one-shot correct()
    corrupted: List[Optional[bytes]] = list(shards)
    corrupted[2] = _flip_byte(shards[2], 33)
    corrupted[5] = None
    rep = cheetah.locate(corrupted, par)
    assert rep.error_indices == (2,)
    assert rep.num_erasures == 1
    healed, _, rep2 = cheetah.correct(corrupted, par)
    assert rep2 == rep
    assert cheetah.join_bytes(healed, orig_len) == blob

    # Empty blob roundtrip
    empty_shards, empty_len = cheetah.split_bytes(b"", k=4)
    assert empty_len == 0
    assert cheetah.join_bytes(empty_shards, empty_len) == b""


def test_multithreaded_concurrent_codec_and_leak_stability():
    k, r, sb = 32, 8, 4096
    # Shared plan with internal C++ threads + concurrent Python callers (GIL released)
    codec = cheetah.Codec(k, r, sb, num_threads=2)

    def worker(seed: int) -> bool:
        ws = codec.alloc_workspace(sb, for_correct=True)
        data = _make_shards(k, sb, seed=seed)
        par = codec.encode(data, workspace=ws)
        if not codec.verify(data, par, workspace=ws):
            return False
        partial: List[Optional[bytes]] = list(data)
        partial[seed % k] = None
        partial[(seed + 3) % k] = _flip_byte(data[(seed + 3) % k], 11)
        fixed_d, _, rep = codec.correct(partial, par, workspace=ws)
        return fixed_d == data and rep.error_indices == ((seed + 3) % k,)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(worker, range(32)))
    assert all(results)

    # Leak / refcount stability check across 500 iterations
    gc.collect()
    tracemalloc.start()
    data_small = _make_shards(8, 256, seed=1)
    c_small = cheetah.Codec(8, 4, 256)
    ws_small = c_small.alloc_workspace(256, for_correct=True)
    for _ in range(100):
        p = c_small.encode(data_small, workspace=ws_small)
        assert c_small.verify(data_small, p, workspace=ws_small)
    gc.collect()
    snap1 = tracemalloc.take_snapshot()
    for _ in range(500):
        p = c_small.encode(data_small, workspace=ws_small)
        assert c_small.verify(data_small, p, workspace=ws_small)
    gc.collect()
    snap2 = tracemalloc.take_snapshot()
    tracemalloc.stop()
    diff_bytes = sum(s.size_diff for s in snap2.compare_to(snap1, "lineno"))
    assert diff_bytes < 64 * 1024, f"unexpected Python heap growth: {diff_bytes} bytes"


def test_python_example_app_end_to_end(tmp_path):
    import importlib.util
    from pathlib import Path

    example_path = Path(__file__).resolve().parents[2] / "examples" / "python" / "file_protect.py"
    spec = importlib.util.spec_from_file_location("file_protect", example_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # 1. Self-contained demo
    assert mod.main(["demo"]) == 0

    # 2. Real file encode -> verify -> delete+corrupt -> verify(1) -> heal -> bit-exact restore
    src_file = tmp_path / "sample.bin"
    payload = os.urandom(33_333)
    src_file.write_bytes(payload)
    shard_dir = tmp_path / "shards"
    out_file = tmp_path / "restored.bin"

    assert mod.main(["encode", str(src_file), str(shard_dir), "-k", "10", "-r", "4"]) == 0
    assert mod.main(["verify", str(shard_dir)]) == 0

    # Delete 1 shard and silently corrupt 1 shard (2*1 + 1 = 3 <= 4)
    (shard_dir / "data_000000.bin").unlink()
    d3 = shard_dir / "data_000003.bin"
    raw = bytearray(d3.read_bytes())
    raw[17] ^= 0xFF
    d3.write_bytes(bytes(raw))

    assert mod.main(["verify", str(shard_dir)]) == 1
    # Refusing to overwrite stripe files inside shard_dir
    with pytest.raises(ValueError):
        mod.main(["heal", str(shard_dir), str(shard_dir / "manifest.json")])
    assert mod.main(["heal", str(shard_dir), str(out_file)]) == 0
    assert out_file.read_bytes() == payload
    assert mod.main(["verify", str(shard_dir)]) == 0

    # Refusing existing destination directory (including an empty directory via RENAME_NOREPLACE)
    with pytest.raises(ValueError):
        mod.main(["encode", str(src_file), str(shard_dir), "-k", "10", "-r", "4"])
    empty_dir = tmp_path / "empty_existing"
    empty_dir.mkdir()
    with pytest.raises(FileExistsError):
        stage_probe = tmp_path / "stage_probe"
        stage_probe.mkdir()
        try:
            mod._atomic_rename_noreplace(stage_probe, empty_dir)
        finally:
            if stage_probe.exists():
                stage_probe.rmdir()
    with pytest.raises(ValueError):
        mod.main(["encode", str(src_file), str(empty_dir), "-k", "10", "-r", "4"])
    shard_dir2 = tmp_path / "shards_v2"
    assert mod.main(["encode", str(src_file), str(shard_dir2), "-k", "8", "-r", "2"]) == 0
    assert mod.main(["verify", str(shard_dir2)]) == 0


def test_frozen_golden_wire_vectors():
    import hashlib
    import json
    from pathlib import Path

    vec_path = Path(__file__).resolve().parents[2] / "tests" / "wire_vectors.json"
    doc = json.loads(vec_path.read_text(encoding="utf-8"))
    assert doc["format_version"] == 1
    vectors = doc["vectors"]
    assert len(vectors) == 11

    isas = cheetah.supported_isas()
    for v in vectors:
        k = int(v["k"])
        r = int(v["r"])
        sb = int(v["shard_bytes"])
        seed = int(v["seed"])
        # Deterministic byte formula shared across C++, Python, Rust, and Go
        if k > 1000:
            # Fast byte-array fill for N = 65537+4
            base_row = bytes((j * 13 + seed) & 0xFF for j in range(sb))
            table = [bytes((b + delta) & 0xFF for b in base_row) for delta in range(256)]
            data = [table[(i * 37) & 0xFF] for i in range(k)]
        else:
            data = [
                bytes((i * 37 + j * 13 + seed) & 0xFF for j in range(sb))
                for i in range(k)
            ]

        # Verify across all host-supported ISAs for every frozen golden vector
        for isa in isas:
            codec = cheetah.Codec(k, r, sb, engine=v["engine"], cpu_isa=isa)
            assert cheetah.engine_name(codec.engine) == v["resolved_engine"]
            par = codec.encode(data)
            joined = b"".join(par)
            assert hashlib.sha256(joined).hexdigest() == v["parity_sha256"], (
                f"golden SHA-256 mismatch on {v['name']} ({isa.name})"
            )
            assert joined[:32].hex() == v["parity_head32_hex"]
            assert joined[-32:].hex() == v["parity_tail32_hex"]
            if "parity_hex" in v:
                assert joined.hex() == v["parity_hex"]
            assert codec.verify(data, par) is True
