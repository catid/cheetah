#!/usr/bin/env python3
"""Self-healing file protection CLI & demo built on Cheetah-RS 3.0.0 (CHEETAH_2.0).

Usage:
    python3 examples/file_protect.py demo
    python3 examples/file_protect.py encode <input_file> <shard_dir> [-k 16] [-r 4] [-e AUTO]
    python3 examples/file_protect.py verify <shard_dir>
    python3 examples/file_protect.py heal   <shard_dir> <output_file>
"""

from __future__ import annotations

import argparse
import ctypes
import errno
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import List, Optional, Tuple, Union

import cheetah_rs as cheetah

MANIFEST_NAME = "manifest.json"


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(f"file_protect check failed: {message}")


def _shard_path(shard_dir: Path, kind: str, idx: int) -> Path:
    return shard_dir / f"{kind}_{idx:04d}.chk"


def _atomic_rename_noreplace(src: Path, dst: Path) -> None:
    """Atomically rename src -> dst without replacing any existing path (even an
    empty directory). Fail-closed on POSIX if kernel exclusive rename is unavailable."""
    if os.name == "nt":
        # On Windows, os.rename (MoveFileW) fails with FileExistsError if dst exists.
        os.rename(src, dst)
        return
    if sys.platform.startswith("linux"):
        libc = ctypes.CDLL(None, use_errno=True)
        renameat2 = getattr(libc, "renameat2", None)
        if renameat2 is None:
            raise OSError(errno.ENOSYS, "renameat2(RENAME_NOREPLACE) is unavailable on this libc")
        renameat2.argtypes = [
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_uint,
        ]
        renameat2.restype = ctypes.c_int
        at_fdcwd = -100
        rename_noreplace = 1
        rc = renameat2(at_fdcwd, os.fsencode(src), at_fdcwd, os.fsencode(dst), rename_noreplace)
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
        rename_excl = 0x00000004
        rc = renamex_np(os.fsencode(src), os.fsencode(dst), rename_excl)
        if rc == 0:
            return
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err), str(src), None, str(dst))
    raise OSError(errno.ENOSYS, f"exclusive atomic rename is unsupported on {sys.platform}")


def _atomic_write_bytes(dest: Path, payload: bytes, *, allow_replace: bool = True) -> None:
    if dest.is_symlink():
        raise ValueError(f"refusing to write through symlink: {dest}")
    if not allow_replace and dest.exists():
        raise ValueError(f"refusing to overwrite existing destination path: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.tmp.", dir=str(dest.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
            f.flush()
        if allow_replace:
            os.replace(tmp_path, dest)
        else:
            try:
                _atomic_rename_noreplace(tmp_path, dest)
            except OSError as exc:
                raise ValueError(
                    f"destination path {dest} already exists or could not be published exclusively"
                ) from exc
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _read_regular_file(path: Path) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"expected regular non-symlink file: {path}")
    return path.read_bytes()


def cmd_encode(
    input_file: Path,
    shard_dir: Path,
    k: int,
    r: int,
    *,
    engine: Union[cheetah.Engine, str] = cheetah.Engine.AUTO,
) -> None:
    if k < 1 or r < 0 or k + r > cheetah.MAX_SHARDS:
        raise ValueError(
            f"invalid counts k={k}, r={r} (require k >= 1, r >= 0, k + r <= {cheetah.MAX_SHARDS})"
        )
    if shard_dir.is_symlink() or shard_dir.exists():
        raise ValueError(
            f"destination path {shard_dir} already exists (provide a new directory path for each stripe)"
        )

    raw = _read_regular_file(input_file)
    resolved_eng = (
        cheetah.parse_wire_engine_name(engine, k, r) if isinstance(engine, str) else engine
    )
    plan = cheetah.Plan(k, r, engine=resolved_eng)
    data_shards, orig_len = cheetah.split_bytes(raw, k=k, granularity=plan.granularity)
    shard_bytes = len(data_shards[0])
    parity_shards = plan.encode(data_shards)

    shard_dir.parent.mkdir(parents=True, exist_ok=True)
    # Stage the full stripe + manifest in a sibling directory, then publish in one exclusive atomic rename.
    stage_dir = Path(
        tempfile.mkdtemp(prefix=f".{shard_dir.name}.stage.", dir=str(shard_dir.parent))
    )
    try:
        for i, s in enumerate(data_shards):
            _atomic_write_bytes(_shard_path(stage_dir, "data", i), s, allow_replace=False)
        for j, s in enumerate(parity_shards):
            _atomic_write_bytes(_shard_path(stage_dir, "parity", j), s, allow_replace=False)

        manifest = {
            "k": k,
            "r": r,
            "shard_bytes": shard_bytes,
            "original_length": orig_len,
            "engine": plan.engine.name,
            "engine_detail": plan.engine_detail,
        }
        _atomic_write_bytes(
            stage_dir / MANIFEST_NAME,
            (json.dumps(manifest, indent=2) + "\n").encode("utf-8"),
            allow_replace=False,
        )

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
        f"Encoded {orig_len:,} B -> {k}+{r} x {shard_bytes} B shards in {shard_dir} "
        f"({plan.engine.name} / {plan.engine_detail})"
    )


def _load_stripe(
    shard_dir: Path,
) -> Tuple[int, int, int, int, cheetah.Plan, List[Optional[bytes]], List[bool]]:
    if shard_dir.is_symlink() or not shard_dir.is_dir():
        raise ValueError(f"invalid shard directory: {shard_dir}")
    manifest_raw = _read_regular_file(shard_dir / MANIFEST_NAME)
    manifest = json.loads(manifest_raw.decode("utf-8"))
    k = int(manifest["k"])
    r = int(manifest["r"])
    sb = int(manifest["shard_bytes"])
    orig_len = int(manifest["original_length"])
    engine_raw = str(manifest.get("engine", "AUTO"))

    if k < 1 or r < 0 or k + r > cheetah.MAX_SHARDS:
        raise ValueError(f"manifest has invalid counts: k={k}, r={r}")
    if sb <= 0:
        raise ValueError(f"manifest has invalid shard_bytes: {sb}")

    engine = cheetah.parse_wire_engine_name(engine_raw, k, r)
    plan = cheetah.Plan(k, r, engine=engine)
    if (sb % plan.granularity) != 0:
        raise ValueError(
            f"manifest shard_bytes={sb} is not a multiple of engine {plan.engine.name} granularity={plan.granularity}"
        )
    if orig_len < 0 or orig_len > k * sb:
        raise ValueError(f"manifest has invalid original_length: {orig_len} (max {k * sb})")

    shards: List[Optional[bytes]] = []
    erased: List[bool] = []

    def _read_shard(path: Path) -> None:
        if not path.exists() and not path.is_symlink():
            shards.append(None)
            erased.append(True)
            return
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"refusing non-regular or symlink shard path: {path}")
        raw = path.read_bytes()
        if len(raw) != sb:
            # Treat truncated/size-corrupted shard as erased so MDS recovery can heal it.
            shards.append(None)
            erased.append(True)
            return
        shards.append(raw)
        erased.append(False)

    for i in range(k):
        _read_shard(_shard_path(shard_dir, "data", i))
    for j in range(r):
        _read_shard(_shard_path(shard_dir, "parity", j))
    return k, r, sb, orig_len, plan, shards, erased


def cmd_verify(shard_dir: Path) -> int:
    k, _r, _sb, _orig_len, plan, shards, erased = _load_stripe(shard_dir)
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


def _path_traverses_through_dir(raw_path: Path, forbidden_dirs: List[Path]) -> bool:
    """Return True if any uncollapsed lexical prefix of `raw_path` enters `forbidden_dirs`."""
    cur = Path(os.getcwd()) if not raw_path.is_absolute() else Path(raw_path.anchor)
    parts = raw_path.parts[1:] if raw_path.is_absolute() else raw_path.parts
    for part in parts:
        if part in ("", "."):
            continue
        if part == "..":
            cur = cur.parent
        else:
            cur = cur / part
        cur_res = cur.resolve(strict=False)
        for fdir in forbidden_dirs:
            if cur == fdir or cur_res == fdir or fdir in cur.parents or fdir in cur_res.parents:
                return True
    return False


def cmd_heal(shard_dir: Path, output_file: Path) -> None:
    if shard_dir.is_symlink() or not shard_dir.is_dir():
        raise ValueError(f"invalid shard directory: {shard_dir}")
    if ".." in output_file.parts:
        raise ValueError(f"refusing parent-traversal '..' in output_file: {output_file}")
    resolved_dir = shard_dir.resolve()
    abs_dir = Path(os.path.abspath(shard_dir))
    abs_out = Path(os.path.abspath(output_file))
    for anc in (abs_out, *abs_out.parents):
        if anc.is_symlink():
            raise ValueError(f"refusing symlink component in output_file: {output_file}")
    canonical_parent = abs_out.parent.resolve(strict=False)
    publish_out = canonical_parent / abs_out.name
    if (
        output_file.is_symlink()
        or output_file.exists()
        or abs_out.is_symlink()
        or abs_out.exists()
        or publish_out.is_symlink()
        or publish_out.exists()
    ):
        raise ValueError(
            f"refusing to overwrite existing or symlink output_file: {output_file}"
        )
    if (
        publish_out == resolved_dir
        or resolved_dir in publish_out.parents
        or publish_out in resolved_dir.parents
        or abs_out == abs_dir
        or abs_dir in abs_out.parents
        or _path_traverses_through_dir(output_file, [abs_dir, resolved_dir])
    ):
        raise ValueError(
            f"output_file ({output_file}) must not collide with or traverse through shard directory ({shard_dir})"
        )

    k, r, _sb, orig_len, plan, shards, erased = _load_stripe(shard_dir)
    repaired_shards, rep = plan.correct(shards, erased, flags=cheetah.CorrectFlags.ALL)
    repaired_data: List[bytes] = []
    for i in range(k):
        s_i = repaired_shards[i]
        if s_i is None:
            raise RuntimeError(f"missing repaired data shard {i}")
        repaired_data.append(s_i)
    restored = cheetah.join_bytes(repaired_data, orig_len)

    canonical_parent.mkdir(parents=True, exist_ok=True)
    resolved_parent = canonical_parent.resolve(strict=True)
    publish_out = resolved_parent / abs_out.name
    if (
        publish_out == resolved_dir
        or resolved_dir in publish_out.parents
        or publish_out in resolved_dir.parents
    ):
        raise ValueError(
            f"output_file ({output_file}) must not collide with shard directory ({shard_dir})"
        )
    if publish_out.is_symlink() or publish_out.exists():
        raise ValueError(
            f"refusing to overwrite existing or symlink output_file: {output_file}"
        )

    # Write output file exclusively (without resolving final component) so dangling symlinks cannot be followed.
    _atomic_write_bytes(publish_out, restored, allow_replace=False)

    for i in range(k):
        if erased[i] or i in rep.error_indices:
            s_i = repaired_shards[i]
            if s_i is None:
                raise RuntimeError(f"missing repaired data shard {i}")
            _atomic_write_bytes(_shard_path(shard_dir, "data", i), s_i)
    for j in range(r):
        idx = k + j
        if erased[idx] or idx in rep.error_indices:
            s_p = repaired_shards[idx]
            if s_p is not None:
                _atomic_write_bytes(_shard_path(shard_dir, "parity", j), s_p)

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
    _require(plan.verify(data_shards, parity) is True, "demo intact stripe verify failed")
    print(
        f"[PASS] encode + verify {orig_len:,}B as {k}+{r} x {shard_bytes}B "
        f"({plan.engine_detail}, {plan.isa.name})"
    )

    # Lose 3 data shards and recover
    shards: List[Optional[bytes]] = [*data_shards, *parity]
    for idx in (0, 5, 15):
        shards[idx] = None
    recovered = plan.recover(shards)
    _require(cheetah.join_bytes(recovered, orig_len) == payload, "demo erasure recover mismatch")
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
    _require(
        report.error_indices == (2, k + 1) and report.num_erasures == 2,
        f"demo locate unexpected report: {report}",
    )
    healed_all, report2 = plan.correct(damaged, flags=cheetah.CorrectFlags.ALL)
    _require(report2 == report, f"demo correct report mismatch: {report2} != {report}")
    healed_d = [s for s in healed_all[:k] if s is not None]
    _require(cheetah.join_bytes(healed_d, orig_len) == payload, "demo self-healed data mismatch")
    _require(healed_all[k:] == parity, "demo self-healed parity mismatch")
    print(
        f"[PASS] located & self-healed errors={list(report.error_indices)} + {report.num_erasures} erasures"
    )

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
    p_enc.add_argument("-e", "--engine", type=str, default="AUTO")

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
        cmd_encode(args.input_file, args.shard_dir, args.k, args.r, engine=args.engine)
        return 0
    if args.cmd == "verify":
        return cmd_verify(args.shard_dir)
    if args.cmd == "heal":
        cmd_heal(args.shard_dir, args.output_file)
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
