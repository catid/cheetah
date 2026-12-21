from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import gc
import importlib.util
import json
import mmap
import os
from pathlib import Path
import subprocess
import sys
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
    assert cheetah.VERSION_INFO == (3, 0, 0)
    assert cheetah.__version__ == "3.0.0"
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

    plan = cheetah.Plan(10, 4)
    sc = cheetah.Scratch.for_plan(plan, 1408)
    assert sc.nbytes == plan.scratch_bytes(1408, cheetah.OpMask.ALL, 10)
    assert sc.buffer.is_aligned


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

    # C-8: max_updates > K in scratch_bytes -> InvalidArgumentError
    with pytest.raises(cheetah.InvalidArgumentError):
        p2.scratch_bytes(64, cheetah.OpMask.UPDATE, 5)
    assert p2.scratch_bytes(64, cheetah.OpMask.UPDATE, 4) == 0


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
    data_ab = [zero_ab, zero_ab, *[cheetah.AlignedBuffer.from_bytes(x) for x in _make_shards(k - 2, s, seed=71)]]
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
    assert pool.num_threads == 4 and pool.closed is False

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


def test_frozen_golden_wire_vectors():
    vec_path = Path(__file__).resolve().parents[3] / "tests" / "wire_vectors.json"
    if not vec_path.is_file():
        pytest.skip("tests/wire_vectors.json not present")
    doc = json.loads(vec_path.read_text(encoding="utf-8"))
    vectors = doc["vectors"]
    assert len(vectors) == 11

    for v in vectors:
        k = int(v["k"])
        r = int(v["r"])
        sb = int(v["shard_bytes"])
        seed = int(v["seed"])
        eng = cheetah.parse_wire_engine_name(v["engine"], k, r)
        plan = cheetah.Plan(k, r, engine=eng, num_threads=4 if (k + r) > 4096 else 1)

        data = [
            bytes((((i * 37) + (b * 13) + seed) & 0xFF) for b in range(sb))
            for i in range(k)
        ]
        parity = plan.encode(data)
        head = min(32, sb)
        assert parity[0][:head].hex() == v["parity_head32_hex"], v["name"]
        assert parity[r - 1][sb - head :].hex() == v["parity_tail32_hex"], v["name"]


def test_python_examples_end_to_end(tmp_path: Path):
    py_root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    res1 = subprocess.run(
        [sys.executable, str(py_root / "examples" / "codec.py")],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    assert "ALL PYTHON CODEC STAGES PASSED!" in res1.stdout

    fp = py_root / "examples" / "file_protect.py"
    src_file = tmp_path / "payload.bin"
    shard_dir = tmp_path / "shards"
    out_file = tmp_path / "restored.bin"
    payload = os.urandom(33_333)
    src_file.write_bytes(payload)

    subprocess.run([sys.executable, str(fp), "encode", str(src_file), str(shard_dir), "-k", "8", "-r", "4"], check=True, env=env)
    subprocess.run([sys.executable, str(fp), "verify", str(shard_dir)], check=True, env=env)

    # Delete 1 shard + corrupt 1 shard
    (shard_dir / "data_0001.chk").unlink()
    p0 = shard_dir / "parity_0000.chk"
    b = bytearray(p0.read_bytes())
    b[7] ^= 0xFF
    p0.write_bytes(bytes(b))

    ver_deg = subprocess.run([sys.executable, str(fp), "verify", str(shard_dir)], env=env)
    assert ver_deg.returncode == 1

    subprocess.run([sys.executable, str(fp), "heal", str(shard_dir), str(out_file)], check=True, env=env)
    assert out_file.read_bytes() == payload
    subprocess.run([sys.executable, str(fp), "verify", str(shard_dir)], check=True, env=env)


def test_setup_py_build_helpers():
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
    pool = cheetah.ThreadPool(4)
    mt_gf8 = cheetah.Plan(16, 6, pool=pool)
    mt_gf16 = cheetah.Plan(300, 20, num_threads=4)

    d8 = _make_shards(16, 923, seed=701)
    p8 = mt_gf8.encode(d8)
    assert mt_gf8.verify(d8, p8) is True

    d16 = _make_shards(300, 514, seed=702)
    p16 = mt_gf16.encode(d16)
    assert mt_gf16.verify(d16, p16) is True

    import warnings
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        pid = os.fork()
    if pid == 0:
        code = 1
        try:
            assert mt_gf8.encode(d8) == p8
            shards8: List[Optional[bytes]] = [
                None if i in (1, 7, 14) else (d8[i] if i < 16 else p8[i - 16]) for i in range(22)
            ]
            assert mt_gf8.recover(shards8) == d8

            par_mut = [bytearray(x) for x in p8]
            new_d2 = _flip_byte(d8[2], 17, 0x7E)
            mt_gf8.update_parity([cheetah.ParityUpdate.replace(2, d8[2], new_d2)], par_mut)
            d8_mod = list(d8)
            d8_mod[2] = new_d2
            assert [bytes(x) for x in par_mut] == mt_gf8.encode(d8_mod)

            corrupted8: List[Optional[bytes]] = [*d8, *p8]
            corrupted8[4] = _flip_byte(d8[4], 100, 0x33)
            healed, rep = mt_gf8.correct(corrupted8, flags=cheetah.CorrectFlags.ALL)
            assert rep.error_indices == (4,) and healed == [*d8, *p8]

            assert mt_gf16.encode(d16) == p16

            child_mt = cheetah.Plan(12, 4, num_threads=2)
            dc = _make_shards(12, 257, seed=703)
            pc = child_mt.encode(dc)
            assert child_mt.verify(dc, pc) is True

            del child_mt, mt_gf8, mt_gf16, pool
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
