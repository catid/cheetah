#!/usr/bin/env python3
"""Self-healing file protection CLI & demo built on Cheetah-RS 3.0.0 (CHEETAH_2.0).

Usage:
    python3 examples/file_protect.py demo
    python3 examples/file_protect.py encode <input_file> <shard_dir> [-k 16] [-r 4]
    python3 examples/file_protect.py verify <shard_dir>
    python3 examples/file_protect.py heal   <shard_dir> <output_file>
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import List, Optional

import cheetah_rs as cheetah


def _shard_path(shard_dir: Path, kind: str, idx: int) -> Path:
    return shard_dir / f"{kind}_{idx:04d}.chk"


def _atomic_write_bytes(dest: Path, payload: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.tmp.{os.getpid()}")
    tmp.write_bytes(payload)
    os.replace(tmp, dest)


def cmd_encode(input_file: Path, shard_dir: Path, k: int, r: int) -> None:
    raw = input_file.read_bytes()
    plan = cheetah.Plan(k, r)
    data_shards, orig_len = cheetah.split_bytes(raw, k=k, granularity=plan.granularity)
    shard_bytes = len(data_shards[0])
    parity_shards = plan.encode(data_shards)

    shard_dir.mkdir(parents=True, exist_ok=True)
    for i, s in enumerate(data_shards):
        _atomic_write_bytes(_shard_path(shard_dir, "data", i), s)
    for j, s in enumerate(parity_shards):
        _atomic_write_bytes(_shard_path(shard_dir, "parity", j), s)

    manifest = {
        "k": k,
        "r": r,
        "shard_bytes": shard_bytes,
        "original_length": orig_len,
        "engine": plan.engine.name,
    }
    _atomic_write_bytes(shard_dir / "manifest.json", json.dumps(manifest, indent=2).encode("utf-8"))
    print(f"Encoded {orig_len:,} B -> {k}+{r} x {shard_bytes} B shards in {shard_dir}")


def _load_stripe(shard_dir: Path):
    manifest = json.loads((shard_dir / "manifest.json").read_text(encoding="utf-8"))
    k = int(manifest["k"])
    r = int(manifest["r"])
    sb = int(manifest["shard_bytes"])
    orig_len = int(manifest["original_length"])
    shards: List[Optional[bytes]] = []
    erased: List[bool] = []

    for i in range(k):
        p = _shard_path(shard_dir, "data", i)
        if p.is_file() and p.stat().st_size == sb:
            shards.append(p.read_bytes())
            erased.append(False)
        else:
            shards.append(None)
            erased.append(True)
    for j in range(r):
        p = _shard_path(shard_dir, "parity", j)
        if p.is_file() and p.stat().st_size == sb:
            shards.append(p.read_bytes())
            erased.append(False)
        else:
            shards.append(None)
            erased.append(True)
    return k, r, sb, orig_len, shards, erased


def cmd_verify(shard_dir: Path) -> int:
    k, r, _sb, _orig_len, shards, erased = _load_stripe(shard_dir)
    plan = cheetah.Plan(k, r)
    if not any(erased):
        data_s = [s for s in shards[:k] if s is not None]
        par_s = [s for s in shards[k:] if s is not None]
        if plan.verify(data_s, par_s):
            print("Stripe OK: all shards present and parity verified.")
            return 0
    rep = plan.locate(shards, erased)
    print(
        f"Stripe DEGRADED: {rep.num_erasures} missing, "
        f"{rep.num_errors} silent corruption(s) at indices {list(rep.error_indices)}"
    )
    return 1


def cmd_heal(shard_dir: Path, output_file: Path) -> None:
    k, r, _sb, orig_len, shards, erased = _load_stripe(shard_dir)
    plan = cheetah.Plan(k, r)
    repaired_shards, rep = plan.correct(shards, erased, flags=cheetah.CorrectFlags.ALL)
    repaired_data = [s for s in repaired_shards[:k] if s is not None]
    restored = cheetah.join_bytes(repaired_data, orig_len)

    for i in range(k):
        if erased[i] or i in rep.error_indices:
            assert repaired_shards[i] is not None
            _atomic_write_bytes(_shard_path(shard_dir, "data", i), repaired_shards[i])
    for j in range(r):
        idx = k + j
        if erased[idx] or idx in rep.error_indices:
            if repaired_shards[idx] is not None:
                _atomic_write_bytes(_shard_path(shard_dir, "parity", j), repaired_shards[idx])

    _atomic_write_bytes(output_file, restored)
    print(
        f"Healed {rep.num_erasures} erasure(s) + {rep.num_errors} silent error(s) "
        f"{list(rep.error_indices)} -> wrote {len(restored):,} bytes to {output_file}"
    )


def run_demo() -> None:
    print(
        f"Cheetah-RS Python v{cheetah.__version__} "
        f"(detected ISA: {cheetah.detected_isa().name}, "
        f"supported: {[i.name for i in cheetah.supported_isas()]})"
    )

    payload = os.urandom(100_000)
    k, r = 16, 6
    plan = cheetah.Plan(k, r)
    data_shards, orig_len = cheetah.split_bytes(payload, k=k, granularity=plan.granularity)
    shard_bytes = len(data_shards[0])

    parity = plan.encode(data_shards)
    assert plan.verify(data_shards, parity) is True
    print(
        f"[PASS] encode + verify {orig_len:,}B as {k}+{r} x {shard_bytes}B "
        f"({plan.engine_detail}, {plan.isa.name})"
    )

    # Lose 3 data shards and recover
    shards: List[Optional[bytes]] = [*data_shards, *parity]
    for idx in (0, 5, 15):
        shards[idx] = None
    recovered = plan.recover(shards)
    assert cheetah.join_bytes(recovered, orig_len) == payload
    print("[PASS] erasure recover reconstructed 3 missing shards bit-exact")

    # Inject 2 silent corruptions + 2 erasures (2*2 + 2 = 6 <= R)
    damaged: List[Optional[bytes]] = [*data_shards, *parity]
    bad_d2 = bytearray(data_shards[2])
    bad_d2[42] ^= 0xFF
    bad_p1 = bytearray(parity[1])
    bad_p1[99] ^= 0x5A
    damaged[2] = bytes(bad_d2)
    damaged[k + 1] = bytes(bad_p1)
    damaged[0] = None
    damaged[k] = None

    report = plan.locate(damaged)
    assert report.error_indices == (2, k + 1) and report.num_erasures == 2
    healed_all, report2 = plan.correct(damaged, flags=cheetah.CorrectFlags.ALL)
    assert report2 == report
    healed_d = [s for s in healed_all[:k] if s is not None]
    assert cheetah.join_bytes(healed_d, orig_len) == payload
    assert healed_all[k:] == parity
    print(f"[PASS] located & self-healed errors={list(report.error_indices)} + {report.num_erasures} erasures")

    # Zero-copy AlignedBuffer + reusable Scratch throughput snippet
    z_k, z_r, z_sb = 16, 4, 65536
    z_plan = cheetah.Plan(z_k, z_r, hint_shard_bytes=z_sb)
    z_data = cheetah.alloc_shards(z_k, z_sb, fill=0x33)
    z_par = cheetah.alloc_shards(z_r, z_sb)
    z_sc = cheetah.Scratch.for_plan(z_plan, z_sb, op_mask=cheetah.OpMask.ENCODE)

    for _ in range(20):
        z_plan.encode_into(z_data, z_par, workspace=z_sc)
    iters = 200
    t0 = time.perf_counter()
    for _ in range(iters):
        z_plan.encode_into(z_data, z_par, workspace=z_sc)
    elapsed = time.perf_counter() - t0
    gb_s = (iters * z_k * z_sb) / (elapsed * 1e9)
    print(f"[PASS] zero-copy 16+4 x 64KiB encode_into: {gb_s:.2f} GB/s ({z_plan.isa.name})")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Cheetah-RS Python example app")
    sub = parser.add_subparsers(dest="cmd")

    sub.add_parser("demo", help="Run self-contained end-to-end demo (default)")

    p_enc = sub.add_parser("encode", help="Encode a file into k data + r parity shards")
    p_enc.add_argument("input_file", type=Path)
    p_enc.add_argument("shard_dir", type=Path)
    p_enc.add_argument("-k", type=int, default=16)
    p_enc.add_argument("-r", type=int, default=4)

    p_ver = sub.add_parser("verify", help="Verify shard integrity or locate corrupted shards")
    p_ver.add_argument("shard_dir", type=Path)

    p_heal = sub.add_parser("heal", help="Self-heal erasures + silent corruptions and reconstruct file")
    p_heal.add_argument("shard_dir", type=Path)
    p_heal.add_argument("output_file", type=Path)

    args = parser.parse_args(argv)
    if args.cmd in (None, "demo"):
        run_demo()
        return 0
    if args.cmd == "encode":
        cmd_encode(args.input_file, args.shard_dir, args.k, args.r)
        return 0
    if args.cmd == "verify":
        return cmd_verify(args.shard_dir)
    if args.cmd == "heal":
        cmd_heal(args.shard_dir, args.output_file)
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
