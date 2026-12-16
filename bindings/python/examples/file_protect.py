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
import ctypes
import errno
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import List, Optional

import cheetah_rs as cheetah


MANIFEST_NAME = "manifest.json"


def _shard_path(shard_dir: Path, prefix: str, index: int) -> Path:
    return shard_dir / f"{prefix}_{index:06d}.bin"


def _atomic_write_bytes(dest: Path, data: bytes) -> None:
    if dest.is_symlink():
        raise ValueError(f"refusing to write through symlink: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.tmp.", dir=str(dest.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
        os.replace(tmp_path, dest)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _atomic_rename_noreplace(src: Path, dst: Path) -> None:
    """Atomically rename src -> dst without replacing any existing path (even an
    empty directory). Fail-closed on POSIX if kernel exclusive rename is unavailable."""
    if os.name == "nt":
        # On Windows, os.rename (MoveFileW) always fails with FileExistsError if dst exists.
        os.rename(src, dst)
        return
    if sys.platform.startswith("linux"):
        libc = ctypes.CDLL(None, use_errno=True)
        renameat2 = getattr(libc, "renameat2", None)
        if renameat2 is None:
            raise OSError(errno.ENOSYS, "renameat2(RENAME_NOREPLACE) is unavailable on this libc")
        renameat2.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        renameat2.restype = ctypes.c_int
        AT_FDCWD = -100
        RENAME_NOREPLACE = 1
        rc = renameat2(AT_FDCWD, os.fsencode(src), AT_FDCWD, os.fsencode(dst), RENAME_NOREPLACE)
        if rc == 0:
            return
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err), str(src), None, str(dst))
    if sys.platform == "darwin":
        libc = ctypes.CDLL(None, use_errno=True)
        renamex_np = getattr(libc, "renamex_np", None)
        if renamex_np is None:
            raise OSError(errno.ENOSYS, "renamex_np(RENAME_EXCL) is unavailable on this libc")
        renamex_np.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        renamex_np.restype = ctypes.c_int
        RENAME_EXCL = 0x00000004
        rc = renamex_np(os.fsencode(src), os.fsencode(dst), RENAME_EXCL)
        if rc == 0:
            return
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err), str(src), None, str(dst))
    raise OSError(errno.ENOSYS, f"exclusive atomic directory rename is unsupported on {sys.platform}")


def _read_regular_file(path: Path) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"expected regular non-symlink file: {path}")
    return path.read_bytes()


def cmd_encode(input_file: Path, shard_dir: Path, k: int, r: int) -> None:
    if k < 1 or r < 0 or k + r > cheetah.MAX_SHARDS:
        raise ValueError(f"invalid counts k={k}, r={r} (require k >= 1, r >= 0, k + r <= {cheetah.MAX_SHARDS})")
    if shard_dir.is_symlink() or shard_dir.exists():
        raise ValueError(
            f"destination path {shard_dir} already exists (provide a new directory path for each stripe)"
        )

    payload = _read_regular_file(input_file)
    probe_codec = cheetah.Codec(k, r, cheetah.GRANULARITY)
    data_shards, orig_len = cheetah.split_bytes(payload, k=k, granularity=probe_codec.shard_granularity)
    shard_bytes = len(data_shards[0])

    codec = cheetah.Codec(k, r, shard_bytes, engine=probe_codec.engine)
    parity_shards = codec.encode(data_shards)

    shard_dir.parent.mkdir(parents=True, exist_ok=True)
    # Stage the entire stripe generation in a sibling directory, then publish in one atomic rename.
    stage_dir = Path(tempfile.mkdtemp(prefix=f".{shard_dir.name}.stage.", dir=str(shard_dir.parent)))
    try:
        for i, shard in enumerate(data_shards):
            _atomic_write_bytes(_shard_path(stage_dir, "data", i), shard)
        for j, shard in enumerate(parity_shards):
            _atomic_write_bytes(_shard_path(stage_dir, "parity", j), shard)

        manifest = {
            "k": k,
            "r": r,
            "shard_bytes": shard_bytes,
            "original_length": orig_len,
            "engine": codec.engine.name,
            "engine_detail": codec.engine_detail,
        }
        _atomic_write_bytes(
            stage_dir / MANIFEST_NAME,
            (json.dumps(manifest, indent=2) + "\n").encode("utf-8"),
        )

        # Single kernel-atomic no-replace publish (refuses even a concurrently created empty dir).
        try:
            _atomic_rename_noreplace(stage_dir, shard_dir)
        except OSError as exc:
            raise ValueError(
                f"destination path {shard_dir} already exists or could not be published atomically"
            ) from exc
    except BaseException:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise

    print(
        f"Encoded {orig_len:,} bytes -> {k} data + {r} parity shards "
        f"({shard_bytes:,} B each) using {codec.engine_detail} [{codec.isa.name}]"
    )


def _load_shards(shard_dir: Path):
    if shard_dir.is_symlink() or not shard_dir.is_dir():
        raise ValueError(f"invalid shard directory: {shard_dir}")
    manifest_path = shard_dir / MANIFEST_NAME
    manifest = json.loads(_read_regular_file(manifest_path).decode("utf-8"))
    k = int(manifest["k"])
    r = int(manifest["r"])
    shard_bytes = int(manifest["shard_bytes"])
    orig_len = int(manifest["original_length"])
    engine_name = str(manifest.get("engine", "AUTO"))

    if k < 1 or r < 0 or k + r > cheetah.MAX_SHARDS:
        raise ValueError(f"manifest has invalid counts: k={k}, r={r}")
    if shard_bytes <= 0:
        raise ValueError(f"manifest has invalid shard_bytes: {shard_bytes}")
    codec = cheetah.Codec(k, r, shard_bytes, engine=engine_name)
    if (shard_bytes % codec.shard_granularity) != 0:
        raise ValueError(
            f"manifest shard_bytes={shard_bytes} is not a multiple of granularity={codec.shard_granularity}"
        )
    if orig_len < 0 or orig_len > k * shard_bytes:
        raise ValueError(f"manifest has invalid original_length: {orig_len} (max {k * shard_bytes})")

    def _read_shard(path: Path) -> Optional[bytes]:
        if not path.exists() and not path.is_symlink():
            return None
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"refusing non-regular or symlink shard path: {path}")
        raw = path.read_bytes()
        if len(raw) != shard_bytes:
            # Treat truncated/size-corrupted shard as erased so MDS recovery can heal it.
            return None
        return raw

    data_shards: List[Optional[bytes]] = [_read_shard(_shard_path(shard_dir, "data", i)) for i in range(k)]
    parity_shards: List[Optional[bytes]] = [_read_shard(_shard_path(shard_dir, "parity", j)) for j in range(r)]
    return k, r, shard_bytes, orig_len, codec, data_shards, parity_shards


def cmd_verify(shard_dir: Path) -> int:
    k, r, _, _, codec, data_shards, parity_shards = _load_shards(shard_dir)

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
    if output_file.is_symlink():
        raise ValueError(f"refusing to write through symlink: {output_file}")
    resolved_dir = shard_dir.resolve()
    resolved_out = output_file.resolve()
    if resolved_out == resolved_dir or resolved_dir in resolved_out.parents:
        raise ValueError(
            f"output_file ({output_file}) must not collide with shard directory ({shard_dir})"
        )
    k, r, _, orig_len, codec, data_shards, parity_shards = _load_shards(shard_dir)

    repaired_data, repaired_parity, rep = codec.correct(
        data_shards, parity_shards, correct_parity=True
    )
    # Validate reconstructed payload length before mutating any on-disk shard or output file.
    restored = cheetah.join_bytes(repaired_data, orig_len)
    for i, shard in enumerate(repaired_data):
        if data_shards[i] is None or i in rep.error_indices:
            _atomic_write_bytes(_shard_path(shard_dir, "data", i), shard)
    for j, shard in enumerate(repaired_parity):
        if shard is not None and (parity_shards[j] is None or (k + j) in rep.error_indices):
            _atomic_write_bytes(_shard_path(shard_dir, "parity", j), shard)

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

    p_enc = sub.add_parser("encode", help="Encode a file into a new k data + r parity shard directory")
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
