"""Comprehensive test suite for the cheetah_rs Python package."""

from __future__ import annotations

import concurrent.futures
import gc
import importlib.util
import mmap
import os
import random
import tempfile
import tracemalloc
from pathlib import Path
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
    assert cheetah.__version__ == "2.2.0"
    assert cheetah.VERSION_INFO == (2, 2, 0)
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
    assert cheetah.isa_name(cheetah.CpuIsa.AVX512) == "AVX512"
    assert int(cheetah.CpuIsa.AVX512) == 7
    assert cheetah.engine_name(cheetah.Engine.DIRECT) == "DIRECT"
    assert cheetah.result_string(cheetah.Result.SUCCESS) == "CHEETAH_SUCCESS"

    # String alias parity: "avx512" maps to CpuIsa.AVX512 (7), distinct from "avx512_gfni" (6)
    assert cheetah._coerce_isa("avx512") == int(cheetah.CpuIsa.AVX512)
    assert cheetah._coerce_isa("AVX512") == int(cheetah.CpuIsa.AVX512)
    assert cheetah._coerce_isa("avx512_nogfni") == int(cheetah.CpuIsa.AVX512)
    assert cheetah._coerce_isa("avx512_gfni") == int(cheetah.CpuIsa.AVX512_GFNI)
    assert cheetah._coerce_isa("avx512-gfni") == int(cheetah.CpuIsa.AVX512_GFNI)
    if cheetah.CpuIsa.AVX512 in isas:
        c512 = cheetah.Codec(10, 4, 128, cpu_isa="avx512")
        assert c512.isa == cheetah.CpuIsa.AVX512
        d512 = _make_shards(10, 128, seed=512)
        p512 = c512.encode(d512)
        assert c512.verify(d512, p512) is True
        assert p512 == cheetah.Codec(10, 4, 128, cpu_isa="scalar").encode(d512)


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
        for k_mut, r_mut in ((4, 2), (61, 4)):  # test both K+R<=64 stack path and K+R>64 heap path
            shards: List[object] = []

            class MutatingExporter:
                def __init__(self, payload: bytes) -> None:
                    self._buf = payload

                def __buffer__(self, flags: int) -> memoryview:
                    shards.clear()
                    return memoryview(self._buf)

            c_mut = cheetah.Codec(k_mut, r_mut, 64)
            raw = _make_shards(k_mut, 64, seed=55 + k_mut)
            shards.extend([MutatingExporter(raw[0]), *raw[1:]])
            out = cheetah.alloc_shards(r_mut, 64)
            c_mut.encode_into(shards, out)  # type: ignore[arg-type]
            assert shards == []
            assert [b.tobytes() for b in out] == c_mut.encode(raw)

    # 5. BUG-07: Workspace query upper size bound (SIZE_MAX/4) must raise InvalidArgumentError(INVALID_SIZE)
    for bad_sb in (0, -64, 1 << 62, 1 << 63, 1 << 100):
        with pytest.raises(cheetah.InvalidArgumentError) as ei:
            codec.workspace_bytes(bad_sb)
        assert ei.value.code == cheetah.Result.INVALID_SIZE
        with pytest.raises(cheetah.InvalidArgumentError) as ei:
            codec.verify_workspace_bytes(bad_sb)
        assert ei.value.code == cheetah.Result.INVALID_SIZE
        with pytest.raises(cheetah.InvalidArgumentError) as ei:
            codec.correct_workspace_bytes(bad_sb)
        assert ei.value.code == cheetah.Result.INVALID_SIZE
        with pytest.raises(cheetah.InvalidArgumentError) as ei:
            cheetah.Codec(4, 2, bad_sb)
        assert ei.value.code == cheetah.Result.INVALID_SIZE

    # 6. BUG-08: Lossy integer coercion (float, bool, __int__-only) rejected; __index__ accepted
    class IntOnly:
        def __init__(self, val: int) -> None:
            self._v = val

        def __int__(self) -> int:
            return self._v

    class IndexObj:
        def __init__(self, val: int) -> None:
            self._v = val

        def __index__(self) -> int:
            return self._v

    for bad_num in (1.9, True, False, IntOnly(1)):
        with pytest.raises(TypeError):
            cheetah.Codec(4, 2, 64, engine=bad_num)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            cheetah.Codec(4, 2, 64, cpu_isa=bad_num)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            cheetah.isa_name(bad_num)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            cheetah.engine_name(bad_num)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            cheetah.result_string(bad_num)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            codec.locate(d, p, max_locations=bad_num)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            codec.correct(d, p, max_locations=bad_num)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            codec.correct_into(d, p, flags=bad_num)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            codec.correct_into(d, p, max_locations=bad_num)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        cheetah.Codec(True, 2, 64)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        cheetah.Codec(4, 2, True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        cheetah.Codec(4, 2, 64, num_threads=True)  # type: ignore[arg-type]

    # Valid __index__ objects MUST be accepted cleanly
    c_idx = cheetah.Codec(4, 2, IndexObj(64), engine=IndexObj(1), cpu_isa=IndexObj(1))  # type: ignore[arg-type]
    assert c_idx.engine == cheetah.Engine.DIRECT and c_idx.isa == cheetah.CpuIsa.SCALAR
    assert cheetah.engine_name(IndexObj(1)) == "DIRECT"  # type: ignore[arg-type]
    assert cheetah.isa_name(IndexObj(7)) == "AVX512"  # type: ignore[arg-type]
    assert cheetah.result_string(IndexObj(0)) == "CHEETAH_SUCCESS"  # type: ignore[arg-type]
    rep_idx = codec.locate(d, p, max_locations=IndexObj(1))  # type: ignore[arg-type]
    assert rep_idx.num_errors == 0

    # 7. BUG-11: Huge max_locations clamped cleanly to R // 2 (no 64 MiB allocation amplification)
    d_bad = [cheetah.AlignedBuffer.from_bytes(x.tobytes()) for x in d]
    mv_bad = memoryview(d_bad[0])
    mv_bad[0] ^= 0xFF
    mv_bad.release()
    for huge_ml in (1 << 24, 1 << 60, 1 << 100):
        rep_h = codec.locate(d_bad, p, max_locations=huge_ml)
        assert rep_h.num_errors == 1 and rep_h.error_indices == (0,) and rep_h.truncated is False
        fd_h, _, rep_c = codec.correct(d_bad, p, max_locations=huge_ml)
        assert fd_h[0] == d[0].tobytes() and rep_c.error_indices == (0,) and rep_c.truncated is False
    rep_zero = codec.locate(d_bad, p, max_locations=0)
    assert rep_zero.num_errors == 1 and rep_zero.error_indices == () and rep_zero.truncated is True
    with pytest.raises(cheetah.InvalidArgumentError):
        codec.locate(d_bad, p, max_locations=-2)
    with pytest.raises(cheetah.InvalidArgumentError):
        codec.locate(d_bad, p, max_locations=-(1 << 80))

    # 8. BUG-22: AlignedBuffer.__init__ is transactional on allocation failure
    tb = cheetah.AlignedBuffer(4096, fill=0x5A)
    with pytest.raises(MemoryError):
        tb.__init__(1 << 62)  # type: ignore[misc]
    assert len(tb) == 4096
    assert tb.tobytes() == bytes([0x5A]) * 4096

    # 9. POLISH-06a: Boundary coverage at K+R=64 (stack fast-path) and K+R=65 (heap fallback)
    for k_b, r_b in ((60, 4), (61, 4)):
        cb = cheetah.Codec(k_b, r_b, 128)
        wsb = cb.alloc_workspace(128, for_correct=True)
        db = tuple(cheetah.AlignedBuffer.from_bytes(x) for x in _make_shards(k_b, 128, seed=k_b))
        pb = tuple(cheetah.alloc_shards(r_b, 128))
        cb.encode_into(db, pb, workspace=wsb)
        assert cb.verify(db, pb, workspace=wsb) is True
        dec_d: List[Optional[cheetah.AlignedBuffer]] = list(db)
        dec_d[0] = None
        dec_d[k_b - 1] = None
        out_d = [cheetah.AlignedBuffer(128) if i in (0, k_b - 1) else None for i in range(k_b)]
        cb.decode_into(dec_d, pb, out_d, workspace=wsb)
        assert out_d[0].tobytes() == db[0].tobytes()  # type: ignore[union-attr]
        assert out_d[k_b - 1].tobytes() == db[k_b - 1].tobytes()  # type: ignore[union-attr]
        # Corrupt 1 shard + erase 1 shard -> locate + correct_into
        cor_d: List[Optional[cheetah.AlignedBuffer]] = [
            None if i == 0 else cheetah.AlignedBuffer.from_bytes(db[i].tobytes()) for i in range(k_b)
        ]
        mv_c = memoryview(cor_d[1])  # type: ignore[arg-type]
        mv_c[7] ^= 0xAA
        mv_c.release()
        rep_b = cb.locate(cor_d, pb, workspace=wsb)
        assert rep_b.num_errors == 1 and rep_b.num_erasures == 1 and rep_b.error_indices == (1,)
        rec0 = [cheetah.AlignedBuffer(128) if i == 0 else None for i in range(k_b)]
        rep_b2 = cb.correct_into(cor_d, pb, rec0, workspace=wsb)
        assert rep_b2 == rep_b
        assert rec0[0].tobytes() == db[0].tobytes()  # type: ignore[union-attr]
        assert cor_d[1].tobytes() == db[1].tobytes()  # type: ignore[union-attr]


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

    # Non-multiple of GF(2^16) granularity=2 rejected; mismatched shard lengths rejected
    codec16 = cheetah.Codec(300, 20, 64)
    assert codec16.shard_granularity == 2
    with pytest.raises(cheetah.InvalidArgumentError):
        codec16.workspace_bytes(63)
    with pytest.raises(cheetah.InvalidArgumentError):
        codec.encode([b"a" * 64, b"a" * 63, b"a" * 64, b"a" * 64])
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
    assert all(len(s) == len(shards[0]) for s in shards)
    shards64, _ = cheetah.split_bytes(blob, k=8, granularity=cheetah.GRANULARITY)
    assert all(len(s) % 64 == 0 for s in shards64)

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

    example_path = Path(__file__).resolve().parents[1] / "examples" / "file_protect.py"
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

    pkg_root = Path(__file__).resolve().parents[1]
    sdist_vec = pkg_root / "_csrc" / "tests" / "wire_vectors.json"
    repo_vec = pkg_root.parents[1] / "tests" / "wire_vectors.json" if len(pkg_root.parents) >= 2 else sdist_vec
    vec_path = repo_vec if repo_vec.is_file() else sdist_vec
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


def test_correct_into_zero_page_dedup_unaligned_and_bool_guards():
    """Verify P1-6 zero-page dedup in correct_into (aligned + unaligned), partial-overlap
    rejection, deterministic 1B-misaligned staging, and strict bool rejection on helpers."""
    k, r, s = 8, 4, 256
    codec = cheetah.Codec(k, r, s)
    ws = codec.alloc_workspace(s, for_correct=True)

    # 1. Strict bool rejection on AlignedBuffer and helper functions (BUG-08 / P2-2)
    with pytest.raises(TypeError):
        cheetah.AlignedBuffer(True)
    with pytest.raises(TypeError):
        cheetah.AlignedBuffer(64, fill=True)
    with pytest.raises(TypeError):
        cheetah.alloc_aligned(True)
    with pytest.raises(TypeError):
        cheetah.alloc_shards(True, 64)
    with pytest.raises(TypeError):
        cheetah.alloc_shards(2, True)
    with pytest.raises(TypeError):
        cheetah.split_bytes(b"hello", True)
    with pytest.raises(TypeError):
        cheetah.join_bytes([b"hello"], True)

    # 2. AlignedBuffer zero-page deduplication in correct_into
    zero_ab = cheetah.AlignedBuffer(s)
    data_ab = [zero_ab, zero_ab] + [
        cheetah.AlignedBuffer.from_bytes(bytes(((i * 37 + j * 13 + 5) & 0xFF) for j in range(s)))
        for i in range(2, k)
    ]
    par_ab = cheetah.alloc_shards(r, s)
    codec.encode_into(data_ab, par_ab, workspace=ws)
    assert codec.verify(data_ab, par_ab, workspace=ws) is True

    # (a) Intact dedup stripe succeeds
    rep = codec.correct_into(data_ab, par_ab, flags=cheetah.CorrectFlags.ALL, workspace=ws)
    assert rep.num_errors == 0 and rep.num_erasures == 0

    # (b) Disjoint shard error + erasure while slots 0 & 1 share zero_ab
    ref_d3 = data_ab[3].tobytes()
    ref_d5 = data_ab[5].tobytes()
    memoryview(data_ab[3])[17] ^= 0xA5
    in_d = list(data_ab)
    in_d[5] = None
    rec_d5 = cheetah.AlignedBuffer(s)
    out_d = [None] * k
    out_d[5] = rec_d5
    rep = codec.correct_into(in_d, par_ab, out_d, flags=cheetah.CorrectFlags.DATA_ONLY, workspace=ws)
    assert rep.num_errors == 1 and rep.num_erasures == 1 and rep.error_indices == (3,)
    assert data_ab[3].tobytes() == ref_d3
    assert rec_d5.tobytes() == ref_d5
    assert zero_ab.tobytes() == bytes(s)

    # (c) Corrupted deduplicated shard -> atomically rejected (0 writes!)
    # Note: flipping a byte in zero_ab corrupts BOTH slots 0 and 1 (2*2 = 4 <= R),
    # which C must reject because both corrupted shards alias the same writable pointer.
    memoryview(zero_ab)[0] ^= 0x5A
    corrupt_snap = zero_ab.tobytes()
    with pytest.raises(cheetah.InvalidArgumentError):
        codec.correct_into(data_ab, par_ab, flags=cheetah.CorrectFlags.DATA_ONLY, workspace=ws)
    assert zero_ab.tobytes() == corrupt_snap
    memoryview(zero_ab)[0] ^= 0x5A

    # 3. Unaligned (deterministic +1B memoryview) zero-page deduplication & repair
    def make_misaligned_view(init_bytes: bytes):
        backing = cheetah.AlignedBuffer(s + 64)
        mv = memoryview(backing)[1 : 1 + s]
        mv[:] = init_bytes
        return backing, mv

    b_zero, mv_zero = make_misaligned_view(bytes(s))
    b_data = [b_zero, b_zero]
    mv_data = [mv_zero, mv_zero]
    for i in range(2, k):
        bk, mv = make_misaligned_view(bytes(((i * 41 + j * 19 + 11) & 0xFF) for j in range(s)))
        b_data.append(bk)
        mv_data.append(mv)
    b_par, mv_par = [], []
    for _ in range(r):
        bk, mv = make_misaligned_view(bytes(s))
        b_par.append(bk)
        mv_par.append(mv)

    codec.encode_into(mv_data, mv_par, workspace=ws)
    assert codec.verify(mv_data, mv_par, workspace=ws) is True

    # (a) Intact unaligned dedup stripe succeeds
    rep_u = codec.correct_into(mv_data, mv_par, flags=cheetah.CorrectFlags.ALL, workspace=ws)
    assert rep_u.num_errors == 0 and rep_u.num_erasures == 0

    # (b) Disjoint unaligned error + erasure repair leaves dedup mv_zero untouched
    ref_u4 = mv_data[4].tobytes()
    ref_u6 = mv_data[6].tobytes()
    mv_data[4][33] ^= 0x3C
    in_u = list(mv_data)
    in_u[6] = None
    b_rec6, mv_rec6 = make_misaligned_view(bytes(s))
    out_u = [None] * k
    out_u[6] = mv_rec6
    rep_u2 = codec.correct_into(in_u, mv_par, out_u, flags=cheetah.CorrectFlags.DATA_ONLY, workspace=ws)
    assert rep_u2.num_errors == 1 and rep_u2.num_erasures == 1 and rep_u2.error_indices == (4,)
    assert mv_data[4].tobytes() == ref_u4
    assert mv_rec6.tobytes() == ref_u6
    assert mv_zero.tobytes() == bytes(s)

    # (c) Corrupted unaligned deduplicated shard -> atomically rejected (0 writes!)
    mv_zero[12] ^= 0x77
    u_corrupt_snap = mv_zero.tobytes()
    with pytest.raises(cheetah.InvalidArgumentError):
        codec.correct_into(mv_data, mv_par, flags=cheetah.CorrectFlags.DATA_ONLY, workspace=ws)
    assert mv_zero.tobytes() == u_corrupt_snap
    mv_zero[12] ^= 0x77

    # 4. Partial non-identical memoryview overlap among surviving shards MUST be rejected
    slab = cheetah.AlignedBuffer(s + 64)
    part_a = memoryview(slab)[0:s]
    part_b = memoryview(slab)[64 : 64 + s]
    bad_surv = [part_a, part_b] + list(data_ab[2:])
    with pytest.raises(cheetah.InvalidArgumentError):
        codec.correct_into(bad_surv, par_ab, flags=cheetah.CorrectFlags.DATA_ONLY, workspace=ws)
    # Keep backing references alive through the test
    assert len(b_data) == k and len(b_par) == r and b_rec6.nbytes == s + 64


def test_setup_py_build_helpers():
    """Verify setup.py compiler/linker parsing and baseline x86-64 fencing helpers."""
    setup_path = Path(__file__).resolve().parents[1] / "setup.py"
    if not setup_path.is_file():
        pytest.skip("setup.py not present alongside installed wheel")
    pytest.importorskip("setuptools")

    spec = importlib.util.spec_from_file_location("_cheetah_setup_under_test", setup_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # 1. _split_compiler_prefix preserves multi-token env/wrapper prefixes cleanly
    assert mod._split_compiler_prefix([]) == ([], [])
    assert mod._split_compiler_prefix(["gcc", "-O3", "-fPIC"]) == (["gcc"], ["-O3", "-fPIC"])
    assert mod._split_compiler_prefix(
        ["env", "-i", "-u", "FOO", "LC_ALL=C", "ccache", "clang-20", "-shared", "-Wl,-O1"]
    ) == (["env", "-i", "-u", "FOO", "LC_ALL=C", "ccache", "clang-20"], ["-shared", "-Wl,-O1"])
    assert mod._split_compiler_prefix(["env", "LC_ALL=C", "--", "gcc", "-shared"]) == (
        ["env", "LC_ALL=C", "--", "gcc"],
        ["-shared"],
    )

    # 2. _extract_compiler_probe_cmd preserves target flags and strips -arch when requested
    uni_cmd = ["clang", "-fno-common", "-arch", "arm64", "-arch", "x86_64", "-O2", "-march=native"]
    assert mod._extract_compiler_probe_cmd(uni_cmd) == ["clang", "-arch", "arm64", "-arch", "x86_64"]
    assert mod._extract_compiler_probe_cmd(uni_cmd, strip_arch=True) == ["clang"]
    cross_cmd = [
        "env",
        "-u",
        "TMP",
        "ccache",
        "clang",
        "--target",
        "aarch64-linux-gnu",
        "-isysroot/sdk",
        "-B/cross/bin",
        "-m64",
        "-O3",
        "-mavx2",
        "-B",
    ]
    assert mod._extract_compiler_probe_cmd(cross_cmd) == [
        "env",
        "-u",
        "TMP",
        "ccache",
        "clang",
        "--target",
        "aarch64-linux-gnu",
        "-isysroot/sdk",
        "-B/cross/bin",
        "-m64",
    ]

    # 3. _reject_assembler_sse2avx catches CC/CXX/CFLAGS/LDSHARED/LDCXXSHARED/extra_cmds
    mod._reject_assembler_sse2avx(
        extra_cmds=[["gcc", "-O3", "-msse2", "-mno-avx"]],
        environ={"CC": "env LC_ALL=C gcc", "CFLAGS": "-O3 -march=native -mavx2 -msse2"},
    )
    for bad_env in (
        {"CC": "gcc -Wa,-msse2avx"},
        {"CXX": "g++ -Xassembler -msse2avx"},
        {"CFLAGS": "-O3 --for-assembler=-msse2avx"},
        {"LDSHARED": "gcc -shared -Wa,--msse2avx"},
        {"LDCXXSHARED": "g++ -shared -msse2avx"},
    ):
        with pytest.raises(RuntimeError):
            mod._reject_assembler_sse2avx(environ=bad_env)
    with pytest.raises(RuntimeError):
        mod._reject_assembler_sse2avx(
            extra_cmds=[["clang", "-Wa,-msse2avx"]],
            environ={},
        )

    # 4. _reject_windows_avx_env catches quoted and unquoted /arch:AVX* options
    mod._reject_windows_avx_env(environ={"CL": "/O2 /arch:SSE2"})
    for bad_cl in ('/arch:AVX2', '"/arch:AVX2"', "'-arch:avx512'"):
        with pytest.raises(RuntimeError):
            mod._reject_windows_avx_env(environ={"CL": f"/O2 {bad_cl}"})

    # 5. _validate_macosx_deployment_target validates every dotted segment
    assert mod._validate_macosx_deployment_target("") == "11.0"
    assert mod._validate_macosx_deployment_target("11") == "11"
    assert mod._validate_macosx_deployment_target("14.2.1") == "14.2.1"
    for bad_ver in ("10.15", "11.0.bogus", "11.0.", "-11.0", "11.-1"):
        with pytest.raises(RuntimeError):
            mod._validate_macosx_deployment_target(bad_ver)

    # 6. _resolve_cxx_linker_so honors LDCXXSHARED > CXX > default cxx_linker while preserving tail flags
    orig_ld = ["env", "LC_ALL=C", "clang-20", "-shared", "-Wl,-O1", "--target=x86_64-linux-gnu"]
    sys_cxx = ["x86_64-linux-gnu-g++", "-shared", "-Wl,-O1"]
    assert mod._resolve_cxx_linker_so(
        orig_ld,
        ["clang++-20", "-shared", "-Wl,-z,now"],
        environ={"LDCXXSHARED": "clang++-20 -shared -Wl,-z,now", "CXX": "ignored++"},
    ) == ["clang++-20", "-shared", "-Wl,-z,now"]
    assert mod._resolve_cxx_linker_so(
        orig_ld,
        sys_cxx,
        environ={"CC": "env LC_ALL=C clang-20", "CXX": "env LC_ALL=C clang++-20"},
    ) == ["env", "LC_ALL=C", "clang++-20", "-shared", "-Wl,-O1", "--target=x86_64-linux-gnu"]
    assert mod._resolve_cxx_linker_so(
        ["x86_64-linux-gnu-gcc", "-shared", "-Wl,-O1"],
        sys_cxx,
        environ={},
    ) == sys_cxx
    assert mod._resolve_cxx_linker_so(
        orig_ld,
        sys_cxx,
        environ={"CC": "env LC_ALL=C clang-20", "CFLAGS": "--target=x86_64-linux-gnu"},
    ) == ["x86_64-linux-gnu-g++", "-shared", "-Wl,-O1", "--target=x86_64-linux-gnu"]
    assert mod._resolve_cxx_linker_so(
        orig_ld,
        None,
        environ={"CXX": "g++"},
    ) == ["g++", "-shared", "-Wl,-O1", "--target=x86_64-linux-gnu"]


def test_v11_granularity_and_update_workspace_bytes():
    c8 = cheetah.Codec(32, 32, 64)
    assert c8.shard_granularity == 1
    assert c8.update_workspace_bytes(1228, 1) == 0
    assert c8.update_workspace_bytes(1228, 4) == 0

    c0 = cheetah.Codec(8, 0, 64)
    assert c0.shard_granularity == 1
    assert c0.update_workspace_bytes(123, 1) == 0

    c16 = cheetah.Codec(300, 20, 64)
    assert c16.shard_granularity == 2
    assert c16.update_workspace_bytes(1026, 1) == 0
    with pytest.raises(cheetah.InvalidArgumentError):
        c16.update_workspace_bytes(1025, 1)

    c32 = cheetah.Codec(65537, 4, 64)
    assert c32.shard_granularity == 4
    assert c32.update_workspace_bytes(132, 1) == 0
    with pytest.raises(cheetah.InvalidArgumentError):
        c32.update_workspace_bytes(130, 1)


def test_v11_solana_agave_unaligned_odd_s_and_updates():
    k, r = 32, 32
    codec = cheetah.Codec(k, r, 1228)
    assert codec.shard_granularity == 1

    for s, off in ((923, 1), (987, 3), (1228, 7)):
        slabs = [cheetah.AlignedBuffer(off + s + 8) for _ in range(k + r)]
        views = [memoryview(slabs[i])[off : off + s] for i in range(k + r)]
        try:
            for i in range(k):
                views[i][:] = bytes(((i * 37) ^ (j * 13 + s)) & 0xFF for j in range(s))
            data_v = views[:k]
            par_v = views[k:]
            codec.encode_into(data_v, par_v)
            assert codec.verify(data_v, par_v) is True

            golden = [v.tobytes() for v in views]

            # Erase 32 mixed shards (16 data + 16 parity) and recover.
            in_d = [None if (i % 2 == 0) else data_v[i] for i in range(k)]
            in_p = [None if (j % 2 == 1) else par_v[j] for j in range(r)]
            rec_d, rec_p = codec.decode_all(in_d, in_p)
            assert rec_d == golden[:k]
            assert rec_p == golden[k:]
        finally:
            for v in views:
                v.release()

    # Incremental update_parity, update_parity_delta, and update_parity_batch on S=1228 B
    s = 1228
    data = [bytearray(((i * 29 + j * 17 + 3) & 0xFF) for j in range(s)) for i in range(k)]
    parity = [bytearray(s) for _ in range(r)]
    codec.encode_into(data, parity)

    old7 = bytes(data[7])
    new7 = bytes(((j * 71 + 19) & 0xFF) for j in range(s))
    codec.update_parity(7, old7, new7, parity)
    data[7] = bytearray(new7)
    assert [bytes(p) for p in parity] == codec.encode(data)

    delta13 = bytes(((j * 11 + 5) & 0xFF) for j in range(s))
    codec.update_parity_delta(13, delta13, parity)
    for j in range(s):
        data[13][j] ^= delta13[j]
    assert [bytes(p) for p in parity] == codec.encode(data)

    old2 = bytes(data[2])
    new2 = bytes(((j * 3 + 91) & 0xFF) for j in range(s))
    delta9 = bytes(((j * 5 + 47) & 0xFF) for j in range(s))
    old19 = bytes(data[19])
    new19 = bytes(((j * 7 + 13) & 0xFF) for j in range(s))
    delta31 = bytes(((j * 19 + 23) & 0xFF) for j in range(s))

    batch = [
        cheetah.ParityUpdate.replace(2, old2, new2),
        (9, delta9),
        (19, old19, new19),
        cheetah.UpdateSpec.from_delta(31, delta31),
    ]
    codec.update_parity_batch(batch, parity)
    data[2] = bytearray(new2)
    for j in range(s):
        data[9][j] ^= delta9[j]
    data[19] = bytearray(new19)
    for j in range(s):
        data[31][j] ^= delta31[j]
    assert [bytes(p) for p in parity] == codec.encode(data)


def test_v11_shard_ec_unaligned_and_tower_odd():
    # Storage 16+6 Shard-EC S=987 B unaligned
    k, r, s = 16, 6, 987
    codec = cheetah.Codec(k, r, s)
    slabs = [cheetah.AlignedBuffer(3 + s + 5) for _ in range(k + r)]
    views = [memoryview(slabs[i])[3 : 3 + s] for i in range(k + r)]
    try:
        for i in range(k):
            views[i][:] = bytes(((i * 31 + j * 7 + 11) & 0xFF) for j in range(s))
        codec.encode_into(views[:k], views[k:])
        golden = [v.tobytes() for v in views]

        views[3][42] ^= 0xFF
        views[k + 4][s - 1] ^= 0xA5
        assert codec.verify(views[:k], views[k:]) is False
        rep = codec.locate(views[:k], views[k:])
        assert rep.error_indices == (3, k + 4)
        rep2 = codec.correct_into(views[:k], views[k:], flags=cheetah.CorrectFlags.ALL)
        assert rep2.error_indices == (3, k + 4)
        assert [v.tobytes() for v in views] == golden
    finally:
        for v in views:
            v.release()

    # Tower GF(2^16) 300+20 S=1026 B encode -> update_parity -> decode
    c16 = cheetah.Codec(300, 20, 1026)
    d16 = [bytearray(((i * 19 + j * 5) & 0xFF) for j in range(1026)) for i in range(300)]
    p16 = [bytearray(1026) for _ in range(20)]
    c16.encode_into(d16, p16)
    old5 = bytes(d16[5])
    new5 = bytes(((j * 37 + 9) & 0xFF) for j in range(1026))
    c16.update_parity(5, old5, new5, p16)
    d16[5] = bytearray(new5)
    assert [bytes(p) for p in p16] == c16.encode(d16)
    erased = [None if (i in (0, 5, 100, 299)) else d16[i] for i in range(300)]
    rec = c16.decode(erased, p16)
    for idx in (0, 5, 100, 299):
        assert rec[idx] == bytes(d16[idx])



def test_v11_update_parity_batch_r0_and_u0_validation():
    c0 = cheetah.Codec(4, 0, 64)
    c0.update_parity_batch([], [])
    with pytest.raises(ValueError):
        c0.update_parity_batch([], [bytearray(64)])
    with pytest.raises(ValueError):
        c0.update_parity_batch([cheetah.UpdateSpec.from_delta(0, bytearray(64))], [bytearray(64)])
    with pytest.raises(TypeError):
        c0.update_parity_batch([], 12345)  # type: ignore[arg-type]

    c2 = cheetah.Codec(4, 2, 64)
    p0 = bytearray(64)
    with pytest.raises(TypeError):
        c2.update_parity_batch([], [bytearray(64), bytearray(64)], workspace=12345)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        c2.update_parity_batch([], [p0, p0])


@pytest.mark.skipif(not hasattr(os, "fork"), reason="POSIX os.fork() required")
def test_multithreaded_codec_and_module_oneshot_posix_fork_safety():
    # Warm multithreaded worker pools and exercise module-level one-shot helpers across fork().
    mt_gf8 = cheetah.Codec(16, 6, 923, num_threads=4)
    mt_gf16 = cheetah.Codec(300, 20, 514, num_threads=4)

    d8 = _make_shards(16, 923, seed=701)
    p8 = mt_gf8.encode(d8)
    assert mt_gf8.verify(d8, p8) is True

    d16 = _make_shards(300, 514, seed=702)
    p16 = mt_gf16.encode(d16)
    assert mt_gf16.verify(d16, p16) is True

    # Exercise Python one-shot convenience helper prior to fork() (native C cheetah_encode
    # OneShotPlanCache fork-safety is additionally covered directly in C++ test_runtime.cpp).
    os_par = cheetah.encode(d8, r=4)
    assert len(os_par) == 4

    import warnings
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        pid = os.fork()
    if pid == 0:
        code = 1
        try:
            # 1. Inherited multithreaded plans fall back cleanly to 1T caller execution in child.
            assert mt_gf8.encode(d8) == p8
            erased8 = [None if i in (1, 7, 14) else d8[i] for i in range(16)]
            assert mt_gf8.decode(erased8, p8) == d8

            par_mut = [bytearray(x) for x in p8]
            new_d2 = _flip_byte(d8[2], 17, 0x7E)
            mt_gf8.update_parity(2, d8[2], new_d2, par_mut)
            d8_mod = list(d8)
            d8_mod[2] = new_d2
            assert [bytes(x) for x in par_mut] == mt_gf8.encode(d8_mod)

            corrupted_d8 = list(d8)
            corrupted_d8[4] = _flip_byte(corrupted_d8[4], 100, 0x33)
            healed_d, healed_p, rep = mt_gf8.correct(corrupted_d8, p8)
            assert rep.error_indices == (4,)
            assert healed_d == d8 and healed_p == p8

            assert mt_gf16.encode(d16) == p16

            # 2. Python one-shot convenience helper works cleanly across fork().
            assert cheetah.encode(d8, r=4) == os_par

            # 3. Fresh multithreaded plans created inside the child spawn their own fresh workers.
            child_mt = cheetah.Codec(12, 4, 257, num_threads=2)
            dc = _make_shards(12, 257, seed=703)
            pc = child_mt.encode(dc)
            assert child_mt.verify(dc, pc) is True

            # 4. Explicit teardown & GC of inherited parent-thread-pool plans must never hang or crash.
            del child_mt
            del mt_gf8
            del mt_gf16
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
            pytest.fail("fork() child timed out after 15s (deadlock regression!)")
        assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, f"fork child failed: status={status}"
        # Parent multithreaded pools continue working unaffected after child exits.
        assert mt_gf8.encode(d8) == p8
        assert mt_gf16.encode(d16) == p16
