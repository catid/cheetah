#!/usr/bin/env python3
"""Self-contained Python example app for Cheetah-RS.

Run with no arguments for an end-to-end self-contained demo (encoding,
erasure recovery, silent corruption detection & atomic self-healing, plus a
zero-copy AlignedBuffer micro-demo), or use subcommands to protect real files:

    python3 file_protect.py demo
    python3 file_protect.py encode  INPUT_FILE  SHARD_DIR -k 16 -r 4
    python3 file_protect.py verify  SHARD_DIR
    python3 file_protect.py heal    SHARD_DIR   OUTPUT_FILE
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import List, Optional

import cheetah_rs as cheetah


MANIFEST_NAME = "manifest.json"


def _shard_path(shard_dir: Path, prefix: str, index: int) -> Path:
    return shard_dir / f"{prefix}_{index:06d}.bin"


def cmd_encode(input_file: Path, shard_dir: Path, k: int, r: int) -> None:
    payload = input_file.read_bytes()
    data_shards, orig_len = cheetah.split_bytes(payload, k=k)
    shard_bytes = len(data_shards[0])

    codec = cheetah.Codec(k, r, shard_bytes)
    parity_shards = codec.encode(data_shards)

    shard_dir.mkdir(parents=True, exist_ok=True)
    for i, shard in enumerate(data_shards):
        _shard_path(shard_dir, "data", i).write_bytes(shard)
    for j, shard in enumerate(parity_shards):
        _shard_path(shard_dir, "parity", j).write_bytes(shard)

    manifest = {
        "k": k,
        "r": r,
        "shard_bytes": shard_bytes,
        "original_length": orig_len,
        "engine": codec.engine.name,
        "engine_detail": codec.engine_detail,
    }
    (shard_dir / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"Encoded {orig_len:,} bytes -> {k} data + {r} parity shards "
        f"({shard_bytes:,} B each) using {codec.engine_detail} [{codec.isa.name}]"
    )


def _load_shards(shard_dir: Path):
    manifest = json.loads((shard_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
    k = int(manifest["k"])
    r = int(manifest["r"])
    shard_bytes = int(manifest["shard_bytes"])
    orig_len = int(manifest["original_length"])

    data_shards: List[Optional[bytes]] = []
    for i in range(k):
        p = _shard_path(shard_dir, "data", i)
        data_shards.append(p.read_bytes() if p.is_file() else None)

    parity_shards: List[Optional[bytes]] = []
    for j in range(r):
        p = _shard_path(shard_dir, "parity", j)
        parity_shards.append(p.read_bytes() if p.is_file() else None)

    return k, r, shard_bytes, orig_len, data_shards, parity_shards


def cmd_verify(shard_dir: Path) -> int:
    k, r, shard_bytes, _, data_shards, parity_shards = _load_shards(shard_dir)
    codec = cheetah.Codec(k, r, shard_bytes)

    if any(s is None for s in data_shards) or any(s is None for s in parity_shards):
        rep = codec.locate(data_shards, parity_shards)
        print(
            f"DEGRADED: {rep.num_erasures} missing shard(s), "
            f"{rep.num_errors} silently corrupted shard(s) at {list(rep.error_indices)}"
        )
        return 1

    if codec.verify(data_shards, parity_shards):  # type: ignore[arg-type]
        print(f"OK: all {k} data + {r} parity shards verified intact [{codec.isa.name}]")
        return 0

    rep = codec.locate(data_shards, parity_shards)
    print(f"CORRUPTED: {rep.num_errors} bad shard(s) located at indices {list(rep.error_indices)}")
    return 1


def cmd_heal(shard_dir: Path, output_file: Path) -> None:
    k, r, shard_bytes, orig_len, data_shards, parity_shards = _load_shards(shard_dir)
    codec = cheetah.Codec(k, r, shard_bytes)

    repaired_data, repaired_parity, rep = codec.correct(
        data_shards, parity_shards, correct_parity=True
    )
    for i, shard in enumerate(repaired_data):
        if data_shards[i] is None or i in rep.error_indices:
            _shard_path(shard_dir, "data", i).write_bytes(shard)
    for j, shard in enumerate(repaired_parity):
        if shard is not None and (parity_shards[j] is None or (k + j) in rep.error_indices):
            _shard_path(shard_dir, "parity", j).write_bytes(shard)

    restored = cheetah.join_bytes(repaired_data, orig_len)
    output_file.write_bytes(restored)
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

    # 1. Arbitrary-length payload encode, erasure decode, and mixed error+erasure self-healing
    payload = os.urandom(100_000)
    k, r = 16, 6
    data_shards, orig_len = cheetah.split_bytes(payload, k=k)
    shard_bytes = len(data_shards[0])

    codec = cheetah.Codec(k, r, shard_bytes)
    parity = codec.encode(data_shards)
    assert codec.verify(data_shards, parity)
    print(
        f"[PASS] encode + verify {orig_len:,}B as {k}+{r} x {shard_bytes}B "
        f"({codec.engine_detail}, {codec.isa.name})"
    )

    # Lose 3 data shards and recover
    lost_data: List[Optional[bytes]] = list(data_shards)
    for idx in (0, 5, 15):
        lost_data[idx] = None
    recovered = codec.decode(lost_data, parity)
    assert cheetah.join_bytes(recovered, orig_len) == payload
    print("[PASS] erasure decode recovered 3 missing shards bit-exact")

    # Inject 2 silent corruptions + 2 erasures (2*2 + 2 = 6 <= R)
    damaged_d: List[Optional[bytes]] = list(data_shards)
    damaged_p: List[Optional[bytes]] = list(parity)
    bad_d2 = bytearray(data_shards[2])
    bad_d2[42] ^= 0xFF
    bad_p1 = bytearray(parity[1])
    bad_p1[99] ^= 0x5A
    damaged_d[2] = bytes(bad_d2)
    damaged_p[1] = bytes(bad_p1)
    damaged_d[0] = None
    damaged_p[0] = None

    report = codec.locate(damaged_d, damaged_p)
    assert report.error_indices == (2, k + 1) and report.num_erasures == 2
    healed_d, healed_p, report2 = codec.correct(damaged_d, damaged_p, correct_parity=True)
    assert report2 == report
    assert cheetah.join_bytes(healed_d, orig_len) == payload
    assert healed_p == parity
    print(f"[PASS] located & self-healed errors={list(report.error_indices)} + {report.num_erasures} erasures")

    # 2. Zero-copy AlignedBuffer + reusable workspace throughput snippet
    z_k, z_r, z_sb = 16, 4, 65536
    z_codec = cheetah.Codec(z_k, z_r, z_sb)
    z_data = cheetah.alloc_shards(z_k, z_sb, fill=0x33)
    z_par = cheetah.alloc_shards(z_r, z_sb)
    z_ws = z_codec.alloc_workspace(z_sb)

    # Warmup + measure 200 zero-copy encodes
    for _ in range(20):
        z_codec.encode_into(z_data, z_par, workspace=z_ws)
    iters = 200
    t0 = time.perf_counter()
    for _ in range(iters):
        z_codec.encode_into(z_data, z_par, workspace=z_ws)
    elapsed = time.perf_counter() - t0
    gb_s = (iters * z_k * z_sb) / (elapsed * 1e9)
    print(f"[PASS] zero-copy 16+4 x 64KiB encode_into: {gb_s:.2f} GB/s ({z_codec.isa.name})")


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
