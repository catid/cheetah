#!/usr/bin/env python3
"""Mode-B Quiet Microscope Diagnostic Runner for catid/cheetah.

Implements the host-contention, CPU-pinning, per-thread contamination, and
structured Cycle-0/Cycle-1/Final diagnostic contract from RECONCILED_SPEC.md
(R5, sections 1.1 & 5.2) and NEXT_12H_MASTER_ROADMAP.md (R9, section 3):

  - Quiet-window pre-flight:
      * Sustained 1-minute /proc/loadavg < 0.15 for 30 consecutive seconds
      * Zero competing external compute processes (/proc/[0-9]*/comm +
        non-self utime+stime delta == 0)
      * Aggregate target-core /proc/stat idle >= 97%
      * >= 1.5 GiB MemAvailable guard before 16,777,152+64 @ 64 B runs
  - Per-thread external core contamination guard during every timed sample:
      * Polls /proc/<pid>/task/<tid>/stat (processor field #39 + utime/stime)
        cross-checked against os.wait4 rusage and /proc/stat deltas
      * Aborts and re-runs any sample with > 5.0% external core utilization
        (up to --max-retries; fails closed if contamination persists)
  - Exact affinity & 63T-alongside-64T policy:
      * 1T runs pinned to CPU 16 (or last physical core on smaller hosts)
      * <= 63T runs pinned to physical cores excluding CPU 0 and its SMT sibling
      * 64T runs pinned to full physical chip (including CPU 0) and ALWAYS
        paired with a 63T sibling excluding CPU 0 / SMT sibling
  - Structured JSON + CSV capture across 7 Microscope-0 suites:
      1. loss_rows_24      : All 24 AUTO loss rows (11 cold DRAM + 13 warm)
      2. pool_trace_64_16  : 64+16 64 KiB pool-trace (64T vs 63T vs 16T vs 1T)
      3. philch16_1536_512 : PhiLCH16 1,536+512 @ 4 KiB (+ 64 KiB ref)
      4. philch32_prepared : PhiLCH32 GF(2^32) PreparedRepairPlan (Toom-2.5)
      5. extreme_16m       : 16,777,152+64 @ 64 B (1T / 8T / 63T / 64T)
      6. spill_200_50_ab   : 200+50 aligned vs cauchy8x1 A/B (encode & verify)
      7. shard_ec          : Shard-EC 1e (192+64/200+50/10+4), e=500
                             (65,537+1,000), and 12,288+4,096 @ 4 KiB

Usage (always invoke with `python3 -B` to keep 0 __pycache__ artifacts):
  python3 -B scripts/run_cheetah_microscope.py --dry-run
  python3 -B scripts/run_cheetah_microscope.py --self-test
  python3 -B scripts/run_cheetah_microscope.py \\
      --build-dir /path/to/build_release \\
      --diag-build-dir /path/to/build_pool_diag \\
      --output-dir /tmp/cheetah_microscope_0
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import dataclasses
import datetime
import hashlib
import json
import math
import os
import pathlib
import re
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Set, Tuple

sys.dont_write_bytecode = True

DEFAULT_GROUPS: Tuple[str, ...] = (
    "loss_rows_24",
    "pool_trace_64_16",
    "philch16_1536_512",
    "philch32_prepared",
    "extreme_16m",
    "spill_200_50_ab",
    "shard_ec",
)

OPTIONAL_GROUPS: Tuple[str, ...] = (
    "non_gfni_shear",
)

ALL_GROUPS: Tuple[str, ...] = DEFAULT_GROUPS + OPTIONAL_GROUPS

# External compute process names that must not be running during Mode-B windows.
COMPUTE_PROCESS_NAMES: Set[str] = {
    "cc1",
    "cc1plus",
    "clang",
    "clang++",
    "clang-20",
    "g++",
    "gcc",
    "ld",
    "ld.bfd",
    "ld.lld",
    "gold",
    "ninja",
    "make",
    "cmake",
    "lean",
    "lake",
    "ctest",
    "bench_ab",
    "bench_rateless",
    "lynx_bench_harness",
    "bench_adapter_lynx",
    "pgo_train_cheetah",
    "pgo_train_serval",
    "test_ec_candidate",
    "test_runtime",
    "test_small_repair",
    "test_quotient32",
    "test_portable",
    "cheetah_tests",
    "test_serval_v2_stream",
    "test_serval_v2_fountain",
    "test_clay_b1",
    "test_lrc_d0",
}

# Linux /proc/<pid>/comm is truncated to TASK_COMM_LEN - 1 (15 bytes).
COMPUTE_COMM_MATCHES: Set[str] = {name[:15] for name in COMPUTE_PROCESS_NAMES}


def is_compute_process_identity(comm: str, cmdline_raw: bytes = b"") -> bool:
    if comm in COMPUTE_COMM_MATCHES or comm.startswith("fuzz_"):
        return True
    if cmdline_raw:
        argv0 = cmdline_raw.split(b"\x00", 1)[0].decode("latin-1").strip()
        if argv0:
            base = os.path.basename(argv0)
            if base in COMPUTE_PROCESS_NAMES or base.startswith("fuzz_"):
                return True
    return False

# Exact 24 AUTO loss rows from results/vs_actual_leopard.csv (astra63_report.md:79-112):
# 11 cold-DRAM object_storage rows + 13 warm packet_fec/scaling_a rows.
# Tuple fields:
#   (csv_row, suite, cache_mode, K, R, shard_bytes, rotations, threads_mode,
#    losing_ops, prev_enc, prev_dec, prev_rnd, comp_enc, comp_dec, comp_rnd)
LOSS_ROWS_24: Tuple[Tuple[Any, ...], ...] = (
    # --- 11 Cold-DRAM object_storage rows (>= 512 MiB rotating slab) ---
    (154, "object_storage", "cold", 10, 4, 65536, 586, "1T", "D", 21.0226, 7.8120, 12.7850, None, 11.4672, None),
    (162, "object_storage", "cold", 10, 4, 65536, 586, "MT", "E,D,X", 28.9573, 21.6580, 27.2937, 55.9778, 36.8663, 31.4457),
    (170, "object_storage", "cold", 16, 4, 65536, 410, "1T", "E", 21.7352, 10.3931, 14.9948, 23.8551, None, None),
    (178, "object_storage", "cold", 16, 4, 65536, 410, "MT", "E,D,X", 30.3278, 27.4167, 30.0178, 52.2981, 44.6763, 36.2165),
    (186, "object_storage", "cold", 64, 16, 65536, 103, "1T", "E", 16.0566, 11.2241, 11.7283, 19.2411, None, None),
    (194, "object_storage", "cold", 64, 16, 65536, 103, "MT", "D", 103.4787, 10.9978, 95.4868, None, 63.4539, None),
    (202, "object_storage", "cold", 256, 64, 65536, 26, "1T", "E", 11.6784, 9.4320, 9.6528, 11.7867, None, None),
    (238, "object_storage", "cold", 16, 4, 262144, 103, "1T", "E,D", 21.5144, 9.7362, 14.7098, 25.6729, 18.5146, None),
    (246, "object_storage", "cold", 16, 4, 262144, 103, "MT", "D", 104.8189, 39.4211, 119.3305, None, 77.8742, None),
    (254, "object_storage", "cold", 64, 16, 262144, 26, "1T", "E", 16.0870, 9.8849, 11.6681, 16.8598, None, None),
    (282, "object_storage", "cold", 16, 4, 1048576, 26, "1T", "E,D", 18.3072, 9.4225, 14.3272, 24.6851, 18.0841, None),
    # --- 13 Warm-cache packet_fec & scaling_a rows ---
    (2, "packet_fec", "warm", 10, 4, 1408, 1, "1T", "X", 102.0290, 24.6652, 24.7874, None, None, 28.6762),
    (18, "packet_fec", "warm", 12, 4, 1408, 1, "1T", "X", 111.7784, 28.5195, 28.4744, None, None, 32.6238),
    (74, "packet_fec", "warm", 64, 16, 1408, 1, "MT", "E", 23.9064, 21.7206, 12.7313, 46.1210, None, None),
    (90, "packet_fec", "warm", 128, 32, 1408, 1, "MT", "E", 40.6574, 26.5910, 15.9305, 55.5625, None, None),
    (106, "packet_fec", "warm", 200, 50, 1408, 1, "MT", "E", 33.0609, 20.4160, 18.0881, 62.1692, None, None),
    (126, "packet_fec", "warm", 192, 64, 4096, 1, "1T", "E", 27.0650, 26.4096, 15.8582, 28.2666, None, None),
    (368, "scaling_a", "warm", 48, 16, 4096, 1, "1T", "E", 35.1659, 34.3803, 19.7874, 42.2642, None, None),
    (375, "scaling_a", "warm", 48, 16, 4096, 1, "MT", "E", 54.1466, 51.5516, 23.5283, 69.1478, None, None),
    (389, "scaling_a", "warm", 96, 32, 4096, 1, "MT", "E", 68.8072, 42.5558, 36.0459, 89.9842, None, None),
    (403, "scaling_a", "warm", 192, 64, 4096, 1, "MT", "D", 104.0770, 51.1530, 37.6466, None, 54.9511, None),
    (556, "scaling_a", "warm", 16, 16, 4096, 1, "1T", "E", 28.7881, 27.4701, 27.6326, 29.9490, None, None),
    (591, "scaling_a", "warm", 64, 64, 4096, 1, "MT", "E", 46.1135, 29.5974, 29.5307, 48.8346, None, None),
    (838, "scaling_a", "warm", 1536, 512, 65536, 1, "1T", "E", 6.3241, 6.8006, 4.7871, 7.0546, None, None),
)


@dataclasses.dataclass
class HostTopology:
    online_cpus: List[int]
    allowed_cpus: List[int]
    physical_cpus: List[int]
    smt_siblings_of_cpu0: Set[int]
    ccds: List[List[int]]
    mem_total_mib: float
    mem_available_mib: float
    cpu_model: str
    smt_siblings_map: Dict[int, List[int]] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class BenchCase:
    case_id: str
    group: str
    label: str
    binary_kind: str  # "release" or "diag"
    operation: str
    k: int
    r: int
    erasures: int
    shard_bytes: int
    threads: int  # 0 = AUTO
    affinity_policy: str  # "1t_cpu16" | "mt_no_cpu0" | "mt_16t_2per_ccd" | "mt_64t_full"
    engine: str = "auto"
    isa: str = "auto"
    pattern: str = "spread"
    rotations: int = 1
    spill_mode: str = "default"
    pool_trace: bool = False
    verify: bool = True
    seed: int = 2601
    warmup: int = 5
    repetitions: int = 31
    iters_per_rep: int = 8
    min_free_ram_gib: float = 0.0
    csv_ref_row: Optional[int] = None
    cache_mode: str = "warm"
    prev_cheetah_gbs: Optional[float] = None
    competitor_gbs: Optional[float] = None
    notes: str = ""


def parse_cpu_list(spec: str) -> List[int]:
    cpus: Set[int] = set()
    for part in spec.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            cpus.update(range(int(lo_s), int(hi_s) + 1))
        else:
            cpus.add(int(part))
    return sorted(cpus)


def format_cpu_list(cpus: Sequence[int]) -> str:
    if not cpus:
        return ""
    ordered = sorted(set(cpus))
    ranges: List[str] = []
    start = prev = ordered[0]
    for c in ordered[1:]:
        if c == prev + 1:
            prev = c
        else:
            ranges.append(f"{start}-{prev}" if start != prev else str(start))
            start = prev = c
    ranges.append(f"{start}-{prev}" if start != prev else str(start))
    return ",".join(ranges)


def read_meminfo_mib() -> Tuple[float, float]:
    total_kib = 0.0
    avail_kib = 0.0
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    total_kib = float(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    avail_kib = float(line.split()[1])
    except OSError:
        pass
    return total_kib / 1024.0, avail_kib / 1024.0


def read_cpu_model() -> str:
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "unknown"


def discover_host_topology() -> HostTopology:
    allowed = (
        sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else list(range(os.cpu_count() or 1))
    )
    sys_cpu = pathlib.Path("/sys/devices/system/cpu")
    online_path = sys_cpu / "online"
    if online_path.exists():
        try:
            online = parse_cpu_list(online_path.read_text(encoding="utf-8"))
        except OSError:
            online = list(allowed)
    else:
        online = list(allowed)

    physical_set: Set[int] = set()
    smt_cpu0: Set[int] = {0}
    smt_siblings_map: Dict[int, List[int]] = {}
    l3_groups: Dict[Tuple[int, ...], List[int]] = {}
    online_set = set(online)

    for cpu in online:
        sib_path = sys_cpu / f"cpu{cpu}" / "topology" / "thread_siblings_list"
        if sib_path.exists():
            try:
                sibs = [c for c in parse_cpu_list(sib_path.read_text(encoding="utf-8")) if c in online_set]
                if sibs:
                    physical_set.add(sibs[0])
                    for sc in sibs:
                        smt_siblings_map[sc] = list(sibs)
                    if 0 in sibs:
                        smt_cpu0.update(sibs)
                else:
                    physical_set.add(cpu)
                    smt_siblings_map.setdefault(cpu, [cpu])
            except OSError:
                physical_set.add(cpu)
                smt_siblings_map.setdefault(cpu, [cpu])
        else:
            physical_set.add(cpu)
            smt_siblings_map.setdefault(cpu, [cpu])

    physical = sorted(c for c in physical_set if c in online_set)
    if not physical:
        physical = list(online)

    for cpu in physical:
        l3_path = sys_cpu / f"cpu{cpu}" / "cache" / "index3" / "shared_cpu_list"
        if l3_path.exists():
            try:
                shared = tuple(c for c in parse_cpu_list(l3_path.read_text(encoding="utf-8")) if c in physical_set)
                if shared:
                    l3_groups[shared] = list(shared)
            except OSError:
                pass

    if l3_groups:
        ccds = [l3_groups[k] for k in sorted(l3_groups.keys())]
    else:
        ccds = [physical]

    mem_total, mem_avail = read_meminfo_mib()
    return HostTopology(
        online_cpus=online,
        allowed_cpus=allowed,
        physical_cpus=physical,
        smt_siblings_of_cpu0=smt_cpu0,
        ccds=ccds,
        mem_total_mib=mem_total,
        mem_available_mib=mem_avail,
        cpu_model=read_cpu_model(),
        smt_siblings_map=smt_siblings_map,
    )


def expand_with_smt_siblings(
    cpus: Sequence[int],
    smt_siblings_map: Optional[Dict[int, List[int]]] = None,
) -> Tuple[Set[int], Set[int]]:
    """Return (monitored_cpus, smt_peers) expanding physical cores with SMT siblings."""
    base = set(cpus)
    monitored = set(base)
    if smt_siblings_map:
        for c in base:
            monitored.update(smt_siblings_map.get(c, [c]))
    smt_peers = monitored - base
    return monitored, smt_peers


def select_runner_helper_cpu(topo: HostTopology) -> Optional[int]:
    """Select an SMT sibling of CPU 0 (e.g. CPU 64 on Zen 5) outside 1..63 & 65..127."""
    allowed = set(topo.allowed_cpus)
    for c in sorted(topo.smt_siblings_of_cpu0):
        if c != 0 and c in allowed:
            return c
    return None


@contextlib.contextmanager
def pin_self_temporarily(cpus: Optional[Sequence[int]]) -> Iterator[bool]:
    """Temporarily pin the current Python runner thread/process and restore afterward."""
    if not cpus or not hasattr(os, "sched_getaffinity") or not hasattr(os, "sched_setaffinity"):
        yield False
        return
    try:
        orig = os.sched_getaffinity(0)
    except OSError:
        yield False
        return
    want = set(cpus)
    if not want.issubset(orig):
        yield False
        return
    pinned = False
    try:
        os.sched_setaffinity(0, want)
        pinned = True
    except OSError:
        pinned = False
    try:
        yield pinned
    finally:
        if pinned:
            try:
                os.sched_setaffinity(0, orig)
            except OSError:
                pass


def resolve_affinity_cpus(topo: HostTopology, policy: str) -> List[int]:
    phys_no_0 = [c for c in topo.physical_cpus if c not in topo.smt_siblings_of_cpu0]
    if not phys_no_0:
        phys_no_0 = list(topo.physical_cpus)

    if policy == "1t_cpu16":
        if 16 in phys_no_0:
            return [16]
        return [phys_no_0[-1]]

    if policy == "mt_no_cpu0":
        return phys_no_0

    if policy == "mt_16t_2per_ccd":
        picked: List[int] = []
        for ccd in topo.ccds:
            elig = [c for c in ccd if c not in topo.smt_siblings_of_cpu0]
            if len(elig) < 2:
                raise ValueError(
                    f"mt_16t_2per_ccd requires >= 2 eligible physical cores per CCD "
                    f"(CCD {ccd} has only {len(elig)} excluding {sorted(topo.smt_siblings_of_cpu0)})"
                )
            picked.extend(elig[:2])
        if len(picked) != 16:
            raise ValueError(
                f"mt_16t_2per_ccd requires exactly 16 cores (2/CCD across 8 CCDs), "
                f"got {len(picked)} across {len(topo.ccds)} CCDs"
            )
        return sorted(picked)

    if policy == "mt_64t_full":
        return list(topo.physical_cpus)

    raise ValueError(f"Unknown affinity policy: {policy}")


def read_loadavg_1m() -> float:
    with open("/proc/loadavg", "r", encoding="utf-8") as fh:
        return float(fh.read().split()[0])


PF_KTHREAD = 0x00200000


def read_proc_text_lossy(path: pathlib.Path) -> str:
    return path.read_bytes().decode("latin-1")


def parse_proc_stat_line(raw: str) -> Optional[Tuple[int, str, str, int, int, int, int]]:
    """Parse /proc/<pid>/stat or /proc/<pid>/task/<tid>/stat safely.

    Handles process names containing spaces, parentheses, or arbitrary non-UTF8
    bytes by locating the rightmost ')'.
    Returns (tid_or_pid, comm, state, flags, utime, stime, processor_field_39).
    """
    lp = raw.find("(")
    rp = raw.rfind(")")
    if lp < 0 or rp <= lp:
        return None
    try:
        pid = int(raw[:lp].strip())
        comm = raw[lp + 1 : rp]
        after = raw[rp + 2 :].split()
        # after[0] is field #3 (state):
        #   field #3  (state)     -> after[0]
        #   field #9  (flags)     -> after[6]
        #   field #14 (utime)     -> after[11]
        #   field #15 (stime)     -> after[12]
        #   field #39 (processor) -> after[36]
        if len(after) < 37:
            return None
        state = after[0]
        flags = int(after[6])
        utime = int(after[11])
        stime = int(after[12])
        processor = int(after[36])
        return pid, comm, state, flags, utime, stime, processor
    except (ValueError, IndexError):
        return None


def read_system_cpu_jiffies() -> Dict[int, Tuple[int, int]]:
    """Return {cpu_id: (busy_jiffies, total_jiffies)} from /proc/stat."""
    out: Dict[int, Tuple[int, int]] = {}
    with open("/proc/stat", "r", encoding="utf-8") as fh:
        for line in fh:
            if not line.startswith("cpu"):
                continue
            parts = line.split()
            tag = parts[0]
            if tag == "cpu" or not tag[3:].isdigit():
                continue
            cpu_id = int(tag[3:])
            vals = [int(x) for x in parts[1:]]
            # Fields: user(0), nice(1), system(2), idle(3), iowait(4),
            #         irq(5), softirq(6), steal(7), [guest(8), guest_nice(9)]
            idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
            busy = vals[0] + vals[1] + vals[2]
            if len(vals) > 5:
                busy += vals[5]
            if len(vals) > 6:
                busy += vals[6]
            if len(vals) > 7:
                busy += vals[7]
            total = busy + idle
            out[cpu_id] = (busy, total)
    return out


def own_ancestor_pids() -> Set[int]:
    ancestors: Set[int] = set()
    cur = os.getpid()
    while cur > 1 and cur not in ancestors:
        ancestors.add(cur)
        try:
            raw = read_proc_text_lossy(pathlib.Path(f"/proc/{cur}/stat"))
            rp = raw.rfind(")")
            if rp < 0:
                break
            after = raw[rp + 2 :].split()
            cur = int(after[1])  # field #4 ppid
        except (OSError, ValueError, IndexError):
            break
    return ancestors


def snapshot_all_tasks(exclude_pids: Set[int]) -> Dict[Tuple[int, int], Tuple[str, int, int]]:
    """Snapshot {(pid, tid): (comm, utime+stime, processor)} for live user tasks.

    Fails closed (raises RuntimeError) if /proc itself cannot be enumerated.
    """
    snap: Dict[Tuple[int, int], Tuple[str, int, int]] = {}
    proc_root = pathlib.Path("/proc")
    try:
        entries = os.listdir(proc_root)
    except OSError as exc:
        raise RuntimeError(f"failed to list /proc: {exc}") from exc
    for name in entries:
        if not name.isdigit():
            continue
        pid = int(name)
        if pid in exclude_pids:
            continue
        task_dir = proc_root / name / "task"
        try:
            tids = os.listdir(task_dir)
        except (FileNotFoundError, ProcessLookupError):
            continue
        except OSError as exc:
            raise RuntimeError(f"failed to list {task_dir}: {exc}") from exc
        for tname in tids:
            if not tname.isdigit():
                continue
            tid = int(tname)
            try:
                raw = read_proc_text_lossy(task_dir / tname / "stat")
            except (FileNotFoundError, ProcessLookupError):
                continue
            except OSError as exc:
                raise RuntimeError(f"failed to read {task_dir / tname / 'stat'}: {exc}") from exc
            parsed = parse_proc_stat_line(raw)
            if parsed is None:
                continue
            _, comm, state, flags, ut, st, cpu = parsed
            if state == "Z" or (flags & PF_KTHREAD) != 0:
                continue
            snap[(pid, tid)] = (comm, ut + st, cpu)
    return snap


def snapshot_tasks_for_pids(include_pids: Set[int]) -> Dict[Tuple[int, int], Tuple[str, int, int]]:
    """Snapshot {(pid, tid): (comm, utime+stime, processor)} for specific PIDs (e.g. ancestors)."""
    snap: Dict[Tuple[int, int], Tuple[str, int, int]] = {}
    proc_root = pathlib.Path("/proc")
    for pid in include_pids:
        task_dir = proc_root / str(pid) / "task"
        try:
            tids = os.listdir(task_dir)
        except (FileNotFoundError, ProcessLookupError):
            continue
        except OSError as exc:
            raise RuntimeError(f"failed to list {task_dir}: {exc}") from exc
        for tname in tids:
            if not tname.isdigit():
                continue
            tid = int(tname)
            try:
                raw = read_proc_text_lossy(task_dir / tname / "stat")
            except (FileNotFoundError, ProcessLookupError):
                continue
            except OSError as exc:
                raise RuntimeError(f"failed to read {task_dir / tname / 'stat'}: {exc}") from exc
            parsed = parse_proc_stat_line(raw)
            if parsed is None:
                continue
            _, comm, state, flags, ut, st, cpu = parsed
            if state == "Z" or (flags & PF_KTHREAD) != 0:
                continue
            snap[(pid, tid)] = (comm, ut + st, cpu)
    return snap


def compute_ticks_by_cpu(
    before: Dict[Tuple[int, int], Tuple[str, int, int]],
    after: Dict[Tuple[int, int], Tuple[str, int, int]],
) -> Dict[int, int]:
    """Compute per-CPU tick deltas from two task snapshots."""
    out: Dict[int, int] = {}
    for key, (_comm, ticks, cpu) in after.items():
        prev = before.get(key)
        dt = (ticks - prev[1]) if prev is not None else ticks
        if dt > 0:
            out[cpu] = out.get(cpu, 0) + dt
    return out


def detect_external_compute_processes(exclude_pids: Set[int]) -> List[str]:
    """Detect competing external compute processes via 15-byte comm AND argv[0] cmdline."""
    found: List[str] = []
    proc_root = pathlib.Path("/proc")
    try:
        entries = os.listdir(proc_root)
    except OSError as exc:
        raise RuntimeError(f"failed to list /proc: {exc}") from exc
    for name in entries:
        if not name.isdigit():
            continue
        pid = int(name)
        if pid in exclude_pids:
            continue
        try:
            raw_stat = read_proc_text_lossy(proc_root / name / "stat")
            parsed = parse_proc_stat_line(raw_stat)
            if parsed is None:
                continue
            _, _, state, flags, _, _, _ = parsed
            if state == "Z" or (flags & PF_KTHREAD) != 0:
                continue
            comm = read_proc_text_lossy(proc_root / name / "comm").strip()
            cmdline_raw = b""
            try:
                cmdline_raw = (proc_root / name / "cmdline").read_bytes()
            except (FileNotFoundError, ProcessLookupError):
                pass
        except (FileNotFoundError, ProcessLookupError):
            continue
        except OSError as exc:
            raise RuntimeError(f"failed to inspect /proc/{pid}: {exc}") from exc
        if is_compute_process_identity(comm, cmdline_raw):
            found.append(f"{comm}({pid})")
    return sorted(found)


def evaluate_quiet_sample(
    target_cpus: Sequence[int],
    prev_jiff: Dict[int, Tuple[int, int]],
    cur_jiff: Dict[int, Tuple[int, int]],
    now_load: float,
    loadavg_max: float,
    ext_compute: Sequence[str],
    ext_ticks_delta: int,
    min_idle_pct: float = 97.0,
    smt_siblings_map: Optional[Dict[int, List[int]]] = None,
    ancestor_ticks_by_cpu: Optional[Dict[int, int]] = None,
    ext_ticks_by_cpu: Optional[Dict[int, int]] = None,
    min_per_cpu_idle_pct_threshold: float = 95.0,
    max_ext_task_pct: float = 5.0,
    check_loadavg: bool = True,
) -> Dict[str, Any]:
    """Evaluate one 1-second quiet-window sample across physical cores + SMT siblings.

    Credits own-ancestor ticks (e.g. runner + parent controller) per CPU before
    checking aggregate idle (>= 97%) and per-core idle (>= 95%), and enforces
    zero external compute processes and max_per_cpu_ext_task_pct <= 5.0%.
    Fails closed on any missing or non-advancing CPU counter.
    """
    monitored_cpus = sorted(expand_with_smt_siblings(target_cpus, smt_siblings_map)[0])
    cpu_all_d: Dict[int, int] = {}
    busy_d = 0
    total_d = 0
    min_per_cpu_idle_pct = 100.0
    worst_cpu: Optional[int] = None
    incomplete_counters = len(monitored_cpus) == 0

    for c in monitored_cpus:
        if c not in cur_jiff or c not in prev_jiff:
            incomplete_counters = True
            break
        bd = cur_jiff[c][0] - prev_jiff[c][0]
        ad = cur_jiff[c][1] - prev_jiff[c][1]
        if ad <= 0 or bd < 0:
            incomplete_counters = True
            break
        anc_credit = min(bd, ancestor_ticks_by_cpu.get(c, 0)) if ancestor_ticks_by_cpu else 0
        eff_bd = bd - anc_credit
        core_idle = max(0.0, min(100.0, 100.0 * (1.0 - (float(eff_bd) / float(ad)))))
        if core_idle < min_per_cpu_idle_pct:
            min_per_cpu_idle_pct = core_idle
            worst_cpu = c
        cpu_all_d[c] = ad
        busy_d += eff_bd
        total_d += ad

    if incomplete_counters or total_d <= 0:
        idle_pct = 0.0
        min_per_cpu_idle_pct = 0.0
        max_per_cpu_ext_task_pct = 100.0
        counters_valid = False
    else:
        idle_pct = max(0.0, min(100.0, 100.0 * (1.0 - (float(busy_d) / float(total_d)))))
        counters_valid = True
        max_per_cpu_ext_task_pct = 0.0
        if ext_ticks_by_cpu is not None:
            for c, dt in ext_ticks_by_cpu.items():
                if dt <= 0:
                    continue
                ad = cpu_all_d.get(c, 0)
                if ad <= 0 and c in cur_jiff and c in prev_jiff:
                    ad = cur_jiff[c][1] - prev_jiff[c][1]
                pct = (100.0 * float(dt) / float(ad)) if ad > 0 else 100.0
                if pct > max_per_cpu_ext_task_pct:
                    max_per_cpu_ext_task_pct = pct
        elif ext_ticks_delta > 0:
            min_core_ad = min(cpu_all_d.values())
            max_per_cpu_ext_task_pct = 100.0 * float(ext_ticks_delta) / float(min_core_ad)

    ok = (
        counters_valid
        and ((not check_loadavg) or (now_load < loadavg_max))
        and len(ext_compute) == 0
        and max_per_cpu_ext_task_pct <= max_ext_task_pct
        and idle_pct >= min_idle_pct
        and min_per_cpu_idle_pct >= min_per_cpu_idle_pct_threshold
    )
    return {
        "ok": ok,
        "counters_valid": counters_valid,
        "monitored_cpu_count": len(monitored_cpus),
        "target_total_ticks": total_d,
        "idle_pct": round(idle_pct, 2),
        "min_per_cpu_idle_pct": round(min_per_cpu_idle_pct, 2),
        "max_per_cpu_ext_task_pct": round(max_per_cpu_ext_task_pct, 3),
        "worst_cpu": worst_cpu,
    }


def wait_for_quiet_host(
    target_cpus: Sequence[int],
    loadavg_max: float,
    quiet_seconds: int,
    timeout_seconds: int,
    min_idle_pct: float = 97.0,
    smt_siblings_map: Optional[Dict[int, List[int]]] = None,
    runner_cpu: Optional[int] = None,
    check_loadavg: bool = True,
) -> Dict[str, Any]:
    """Enforce sustained Mode-B idle window before benchmarking (strictly fail-closed)."""
    exclude = own_ancestor_pids()
    t_start = time.monotonic()
    streak = 0
    samples: List[Dict[str, Any]] = []
    pin_list = [runner_cpu] if runner_cpu is not None else None

    with pin_self_temporarily(pin_list):
        try:
            prev_jiff = read_system_cpu_jiffies()
            prev_tasks = snapshot_all_tasks(exclude)
            prev_anc = snapshot_tasks_for_pids(exclude)
        except (OSError, RuntimeError) as exc:
            return {
                "passed": False,
                "error": str(exc),
                "quiet_seconds_achieved": 0,
                "final_loadavg_1m": -1.0,
                "final_idle_pct": 0.0,
                "final_min_per_cpu_idle_pct": 0.0,
                "wait_elapsed_s": 0.0,
                "recent_samples": [],
            }

        while True:
            time.sleep(1.0)
            try:
                now_load = read_loadavg_1m()
                cur_jiff = read_system_cpu_jiffies()
                cur_tasks = snapshot_all_tasks(exclude)
                cur_anc = snapshot_tasks_for_pids(exclude)
                ext_compute = detect_external_compute_processes(exclude)
            except (OSError, RuntimeError) as exc:
                return {
                    "passed": False,
                    "error": str(exc),
                    "quiet_seconds_achieved": streak,
                    "final_loadavg_1m": -1.0,
                    "final_idle_pct": 0.0,
                    "final_min_per_cpu_idle_pct": 0.0,
                    "wait_elapsed_s": round(time.monotonic() - t_start, 2),
                    "recent_samples": samples[-10:],
                }

            ext_ticks_by_pid: Dict[int, Tuple[str, int]] = {}
            ext_ticks_by_cpu: Dict[int, int] = {}
            ext_ticks_delta = 0
            for (pid, tid), (comm, ticks, cpu) in cur_tasks.items():
                prev_entry = prev_tasks.get((pid, tid))
                dt = (ticks - prev_entry[1]) if prev_entry is not None else ticks
                if dt > 0:
                    ext_ticks_delta += dt
                    ext_ticks_by_cpu[cpu] = ext_ticks_by_cpu.get(cpu, 0) + dt
                    old_comm, old_dt = ext_ticks_by_pid.get(pid, (comm, 0))
                    ext_ticks_by_pid[pid] = (old_comm, old_dt + dt)

            ancestor_ticks_by_cpu = compute_ticks_by_cpu(prev_anc, cur_anc)
            active_ext_procs = sorted(
                f"{comm}({pid}):{dt}t" for pid, (comm, dt) in ext_ticks_by_pid.items()
            )

            qsample = evaluate_quiet_sample(
                target_cpus=target_cpus,
                prev_jiff=prev_jiff,
                cur_jiff=cur_jiff,
                now_load=now_load,
                loadavg_max=loadavg_max,
                ext_compute=ext_compute,
                ext_ticks_delta=ext_ticks_delta,
                min_idle_pct=min_idle_pct,
                smt_siblings_map=smt_siblings_map,
                ancestor_ticks_by_cpu=ancestor_ticks_by_cpu,
                ext_ticks_by_cpu=ext_ticks_by_cpu,
                check_loadavg=check_loadavg,
            )
            if qsample["ok"]:
                streak += 1
            else:
                streak = 0

            samples.append(
                {
                    "elapsed_s": round(time.monotonic() - t_start, 2),
                    "loadavg_1m": round(now_load, 4),
                    "idle_pct": qsample["idle_pct"],
                    "min_per_cpu_idle_pct": qsample["min_per_cpu_idle_pct"],
                    "max_per_cpu_ext_task_pct": qsample["max_per_cpu_ext_task_pct"],
                    "counters_valid": qsample["counters_valid"],
                    "monitored_cpu_count": qsample["monitored_cpu_count"],
                    "target_total_ticks": qsample["target_total_ticks"],
                    "ext_compute": ext_compute,
                    "ext_ticks_delta": ext_ticks_delta,
                    "ancestor_ticks_total": sum(ancestor_ticks_by_cpu.values()),
                    "active_ext_procs": active_ext_procs[:8],
                    "streak_s": streak,
                }
            )

            prev_jiff = cur_jiff
            prev_tasks = cur_tasks
            prev_anc = cur_anc

            if streak >= quiet_seconds:
                return {
                    "passed": True,
                    "quiet_seconds_achieved": streak,
                    "final_loadavg_1m": round(now_load, 4),
                    "final_idle_pct": qsample["idle_pct"],
                    "final_min_per_cpu_idle_pct": qsample["min_per_cpu_idle_pct"],
                    "wait_elapsed_s": round(time.monotonic() - t_start, 2),
                    "recent_samples": samples[-5:],
                }

            if (time.monotonic() - t_start) >= timeout_seconds:
                return {
                    "passed": False,
                    "quiet_seconds_achieved": streak,
                    "final_loadavg_1m": round(now_load, 4),
                    "final_idle_pct": qsample["idle_pct"],
                    "final_min_per_cpu_idle_pct": qsample["min_per_cpu_idle_pct"],
                    "wait_elapsed_s": round(time.monotonic() - t_start, 2),
                    "recent_samples": samples[-10:],
                }


# Regex parsers matching tests/bench_ab.cpp human-readable output formats.
RE_BENCH_STD = re.compile(
    r"^bench_ab op=(?P<op>\S+) engine=(?P<engine>\S+) \((?P<detail>[^)]*)\) isa=(?P<isa>\S+) "
    r"K=(?P<k>\d+) R=(?P<r>\d+) E=(?P<e>\d+) S=(?P<s>\d+) T=(?P<t>\d+) "
    r"(?:rot=(?P<rot>\d+) pat=(?P<pat>\S+) )?"
    r"ws=(?P<ws>\d+) B (?:plan_create_us=(?P<plan_us>[0-9.]+) )?"
    r"\| median=(?P<gbs>[0-9.]+) GB/s\s+"
    r"(?:p10=(?P<p10>[0-9.]+) us\s+)?"
    r"p50=(?P<p50>[0-9.]+) us\s+"
    r"(?:p90=(?P<p90>[0-9.]+) us\s+)?"
    r"p95=(?P<p95>[0-9.]+) us\s+p99=(?P<p99>[0-9.]+) us$"
)

RE_BENCH_PREPARED = re.compile(
    r"^bench_ab op=prepared_decode codec=(?P<detail>\S+) isa=(?P<isa>\S+) "
    r"K=(?P<k>\d+) R=(?P<r>\d+) E=(?P<e>\d+) S=(?P<s>\d+) T=(?P<t>\d+) "
    r"ws=(?P<ws>\d+) B (?:prepare_us=(?P<plan_us>[0-9.]+) )?"
    r"\| median=(?P<gbs>[0-9.]+) GB/s\s+"
    r"(?:p10=(?P<p10>[0-9.]+) us\s+)?"
    r"p50=(?P<p50>[0-9.]+) us\s+"
    r"(?:p90=(?P<p90>[0-9.]+) us\s+)?"
    r"p95=(?P<p95>[0-9.]+) us\s+p99=(?P<p99>[0-9.]+) us$"
)

RE_BENCH_SPILL = re.compile(
    r"^bench_ab op=(?P<op>\S+) engine=(?P<engine>\S+) \(spill=(?P<detail>[^)]*)\) isa=(?P<isa>\S+) "
    r"K=(?P<k>\d+) R=(?P<r>\d+) S=(?P<s>\d+) T=(?P<t>\d+) ws=(?P<ws>\d+) B "
    r"\| median=(?P<gbs>[0-9.]+) GB/s\s+"
    r"(?:p10=(?P<p10>[0-9.]+) us\s+)?"
    r"p50=(?P<p50>[0-9.]+) us\s+"
    r"(?:p90=(?P<p90>[0-9.]+) us\s+)?"
    r"p95=(?P<p95>[0-9.]+) us\s+p99=(?P<p99>[0-9.]+) us$"
)

RE_POOL_DIAG = re.compile(
    r"^\s*pool_diag: dispatches=(?P<dispatches>\d+) wakeups=(?P<wakeups>\d+) "
    r"futex=(?P<futex>\d+) evictions=(?P<evictions>\d+) ccd0_team=(?P<ccd0_team>\d+)$"
)

RE_POOL_TRACE_HDR = re.compile(
    r"^\s*pool_trace: active_t=(?P<active_t>\d+) caller_cpu=(?P<caller_cpu>-?\d+) "
    r"total_dispatch_ns=(?P<total_dispatch_ns>\d+)$"
)

RE_POOL_TRACE_RANK = re.compile(
    r"^\s*rank=(?P<rank>\d+) tid=(?P<tid>\d+) cpu=(?P<cpu>-?\d+) futex=(?P<futex>\d+) "
    r"wake_ns=(?P<wake_ns>\d+) start_ns=(?P<start_ns>\d+) "
    r"done_ns=(?P<done_ns>\d+) join_ns=(?P<join_ns>\d+)$"
)


def parse_bench_ab_output(stdout_text: str) -> Dict[str, Any]:
    parsed: Dict[str, Any] = {}
    ranks: Optional[List[Dict[str, int]]] = None
    for raw_line in stdout_text.splitlines():
        line = raw_line.rstrip()
        m = RE_BENCH_STD.match(line)
        if m:
            gd = m.groupdict()
            std_fields: Dict[str, Any] = {
                "op": gd["op"],
                "engine": gd["engine"],
                "engine_detail": gd["detail"],
                "isa": gd["isa"],
                "k": int(gd["k"]),
                "r": int(gd["r"]),
                "e": int(gd["e"]),
                "shard_bytes": int(gd["s"]),
                "actual_threads": int(gd["t"]),
                "rotations": int(gd["rot"]) if gd["rot"] else 1,
                "ws_bytes": int(gd["ws"]),
                "plan_create_us": float(gd["plan_us"]) if gd["plan_us"] else None,
                "goodput_gbs": float(gd["gbs"]),
                "p10_us": float(gd["p10"]) if gd["p10"] else None,
                "p50_us": float(gd["p50"]),
                "p90_us": float(gd["p90"]) if gd["p90"] else None,
                "p95_us": float(gd["p95"]),
                "p99_us": float(gd["p99"]),
            }
            if gd["pat"]:
                std_fields["pattern"] = gd["pat"]
            parsed.update(std_fields)
            continue
        m = RE_BENCH_PREPARED.match(line)
        if m:
            gd = m.groupdict()
            parsed.update(
                {
                    "op": "prepared_decode",
                    "engine": "PORTABLE",
                    "engine_detail": gd["detail"],
                    "isa": gd["isa"],
                    "k": int(gd["k"]),
                    "r": int(gd["r"]),
                    "e": int(gd["e"]),
                    "shard_bytes": int(gd["s"]),
                    "actual_threads": int(gd["t"]),
                    "rotations": 1,
                    "pattern": "prefix",
                    "ws_bytes": int(gd["ws"]),
                    "plan_create_us": None,
                    "prepare_us": float(gd["plan_us"]) if gd["plan_us"] else None,
                    "goodput_gbs": float(gd["gbs"]),
                    "p10_us": float(gd["p10"]) if gd["p10"] else None,
                    "p50_us": float(gd["p50"]),
                    "p90_us": float(gd["p90"]) if gd["p90"] else None,
                    "p95_us": float(gd["p95"]),
                    "p99_us": float(gd["p99"]),
                }
            )
            continue
        m = RE_BENCH_SPILL.match(line)
        if m:
            gd = m.groupdict()
            parsed.update(
                {
                    "op": gd["op"],
                    "engine": gd["engine"],
                    "engine_detail": f"spill={gd['detail']}",
                    "isa": gd["isa"],
                    "k": int(gd["k"]),
                    "r": int(gd["r"]),
                    "e": 0,
                    "shard_bytes": int(gd["s"]),
                    "actual_threads": int(gd["t"]),
                    "rotations": 1,
                    "pattern": "none",
                    "ws_bytes": int(gd["ws"]),
                    "plan_create_us": None,
                    "goodput_gbs": float(gd["gbs"]),
                    "p10_us": float(gd["p10"]) if gd["p10"] else None,
                    "p50_us": float(gd["p50"]),
                    "p90_us": float(gd["p90"]) if gd["p90"] else None,
                    "p95_us": float(gd["p95"]),
                    "p99_us": float(gd["p99"]),
                }
            )
            continue
        m = RE_POOL_DIAG.match(line)
        if m:
            parsed["pool_diag"] = {k: int(v) for k, v in m.groupdict().items()}
            continue
        m = RE_POOL_TRACE_HDR.match(line)
        if m:
            ranks = []
            parsed["pool_trace"] = {
                "active_t": int(m.group("active_t")),
                "caller_cpu": int(m.group("caller_cpu")),
                "total_dispatch_ns": int(m.group("total_dispatch_ns")),
                "ranks": ranks,
            }
            continue
        m = RE_POOL_TRACE_RANK.match(line)
        if m and ranks is not None:
            ranks.append({k: int(v) for k, v in m.groupdict().items()})
            continue

    if "pool_trace" in parsed and parsed["pool_trace"]["ranks"]:
        pt_ranks = parsed["pool_trace"]["ranks"]
        wake_vals = [rk["wake_ns"] for rk in pt_ranks]
        start_vals = [rk["start_ns"] for rk in pt_ranks]
        done_vals = [rk["done_ns"] for rk in pt_ranks]
        join_vals = [rk["join_ns"] for rk in pt_ranks]
        parsed["pool_trace"]["summary"] = {
            "rank_count": len(pt_ranks),
            "futex_woke_ranks": sum(1 for rk in pt_ranks if rk["futex"] != 0),
            "max_wake_ns": max(wake_vals),
            "max_start_ns": max(start_vals),
            "min_done_ns": min(done_vals),
            "max_done_ns": max(done_vals),
            "done_spread_ns": max(done_vals) - min(done_vals),
            "max_join_ns": max(join_vals),
        }
    return parsed


def build_bench_command(
    case: BenchCase,
    release_bin: pathlib.Path,
    diag_bin: pathlib.Path,
    reps_override: Optional[int] = None,
    iters_override: Optional[int] = None,
) -> List[str]:
    exe = diag_bin if case.binary_kind == "diag" else release_bin
    reps = reps_override if reps_override is not None else case.repetitions
    iters = iters_override if iters_override is not None else case.iters_per_rep
    cmd: List[str] = [
        str(exe),
        "--k",
        str(case.k),
        "--r",
        str(case.r),
        "--erasures",
        str(case.erasures),
        "--bytes",
        str(case.shard_bytes),
        "--threads",
        str(case.threads),
        "--engine",
        case.engine,
        "--isa",
        case.isa,
        "--operation",
        case.operation,
        "--seed",
        str(case.seed),
        "--warmup",
        str(case.warmup),
        "--repetitions",
        str(reps),
        "--iters-per-rep",
        str(iters),
    ]
    if case.rotations > 1:
        cmd.extend(["--rotations", str(case.rotations)])
    if case.pattern != "spread":
        cmd.extend(["--pattern", case.pattern])
    if case.spill_mode != "default":
        cmd.extend(["--spill-mode", case.spill_mode])
    if case.pool_trace:
        cmd.append("--pool-trace")
    if case.verify:
        cmd.append("--verify")
    return cmd


def build_microscope_cases(selected_groups: Sequence[str]) -> List[BenchCase]:
    cases: List[BenchCase] = []
    wanted = set(selected_groups)

    # 1. All 24 AUTO loss rows (11 cold DRAM + 13 warm)
    if "loss_rows_24" in wanted:
        for (
            csv_row,
            suite,
            cache_mode,
            k,
            r,
            s,
            rot,
            tmode,
            losing_ops,
            prev_enc,
            prev_dec,
            prev_rnd,
            comp_enc,
            comp_dec,
            comp_rnd,
        ) in LOSS_ROWS_24:
            is_cold = cache_mode == "cold"
            is_mt = tmode == "MT"
            t_arg = 0 if is_mt else 1
            aff = "mt_no_cpu0" if is_mt else "1t_cpu16"
            warmup = 3 if is_cold else (3 if k >= 1000 else 5)
            reps = 15 if is_cold else (15 if k >= 1000 else 31)
            iters = 1 if is_cold else (2 if k >= 1000 else 16)

            op_specs = [
                ("enc", "encode", "spread", 0, prev_enc, comp_enc),
                ("dec_shuf", "decode", "shuffled", r, prev_dec, comp_dec),
                ("dec_rand", "decode", "random", r, prev_rnd, comp_rnd),
            ]
            for tag, op, pat, er, p_ref, c_ref in op_specs:
                cases.append(
                    BenchCase(
                        case_id=f"loss24_L{csv_row}_{k}p{r}_S{s}_{cache_mode}_{tmode}_{tag}",
                        group="loss_rows_24",
                        label=f"L{csv_row} {k}+{r} S={s} {cache_mode} {tmode} {tag}",
                        binary_kind="release",
                        operation=op,
                        k=k,
                        r=r,
                        erasures=er,
                        shard_bytes=s,
                        threads=t_arg,
                        affinity_policy=aff,
                        pattern=pat,
                        rotations=rot,
                        warmup=warmup,
                        repetitions=reps,
                        iters_per_rep=iters,
                        csv_ref_row=csv_row,
                        cache_mode=cache_mode,
                        prev_cheetah_gbs=p_ref,
                        competitor_gbs=c_ref,
                        notes=f"suite={suite} losing_ops={losing_ops}",
                    )
                )
            # For L194 (64+16 64KB cold MT), pair explicit 63T & 64T shuffled decode
            # right alongside AUTO MT per 63T-alongside-64T policy.
            if csv_row == 194:
                for t_cnt, pol in ((63, "mt_no_cpu0"), (64, "mt_64t_full")):
                    cases.append(
                        BenchCase(
                            case_id=f"loss24_L194_64p16_S65536_cold_{t_cnt}T_dec_shuf",
                            group="loss_rows_24",
                            label=f"L194 64+16 S=65536 cold {t_cnt}T dec_shuf",
                            binary_kind="release",
                            operation="decode",
                            k=64,
                            r=16,
                            erasures=16,
                            shard_bytes=65536,
                            threads=t_cnt,
                            affinity_policy=pol,
                            pattern="shuffled",
                            rotations=103,
                            warmup=3,
                            repetitions=15,
                            iters_per_rep=1,
                            csv_ref_row=194,
                            cache_mode="cold",
                            prev_cheetah_gbs=10.9978,
                            competitor_gbs=63.4539,
                            notes="63T vs 64T controlled pair on L194 anomaly",
                        )
                    )

    # 2. 64+16 64 KiB Pool-Trace Diagnostic (64T vs 63T vs 16T vs 1T)
    if "pool_trace_64_16" in wanted:
        for t_cnt, pol, note in (
            (64, "mt_64t_full", "full chip incl. CPU 0"),
            (63, "mt_no_cpu0", "63 physical cores excl. CPU 0/64"),
            (16, "mt_16t_2per_ccd", "16T 2/CCD excl. CPU 0/64"),
            (1, "1t_cpu16", "1T reference on CPU 16"),
        ):
            cases.append(
                BenchCase(
                    case_id=f"pool_trace_64p16_S65536_cold_{t_cnt}T_dec_shuf",
                    group="pool_trace_64_16",
                    label=f"64+16 S=65536 cold {t_cnt}T pool-trace",
                    binary_kind="diag",
                    operation="decode",
                    k=64,
                    r=16,
                    erasures=16,
                    shard_bytes=65536,
                    threads=t_cnt,
                    affinity_policy=pol,
                    pattern="shuffled",
                    rotations=103,
                    pool_trace=True,
                    warmup=3,
                    repetitions=15,
                    iters_per_rep=1,
                    csv_ref_row=194,
                    cache_mode="cold",
                    prev_cheetah_gbs=10.9978,
                    competitor_gbs=63.4539,
                    notes=note,
                )
            )

    # 3. PhiLCH16 1,536+512 @ 4 KiB (+ 64 KiB ref) Cycle-0 Baseline for Cycle-1 C-3d
    if "philch16_1536_512" in wanted:
        for s_bytes, warm_w, reps, iters in ((4096, 3, 15, 4), (65536, 2, 9, 1)):
            for op, pat, er, tag in (
                ("encode", "spread", 0, "enc"),
                ("decode", "shuffled", 128, "dec_e128"),
                ("decode", "shuffled", 512, "dec_e512"),
            ):
                for t_cnt, pol in (
                    (1, "1t_cpu16"),
                    (8, "mt_no_cpu0"),
                    (63, "mt_no_cpu0"),
                    (64, "mt_64t_full"),
                ):
                    cases.append(
                        BenchCase(
                            case_id=f"philch16_1536p512_S{s_bytes}_{t_cnt}T_{tag}",
                            group="philch16_1536_512",
                            label=f"PhiLCH16 1536+512 S={s_bytes} {t_cnt}T {tag}",
                            binary_kind="release",
                            operation=op,
                            k=1536,
                            r=512,
                            erasures=er,
                            shard_bytes=s_bytes,
                            threads=t_cnt,
                            affinity_policy=pol,
                            engine="tower_lch",
                            pattern=pat,
                            warmup=warm_w,
                            repetitions=reps,
                            iters_per_rep=iters,
                            notes="Cycle-0 C-3d PhiLCH16 baseline",
                        )
                    )

    # 4. PhiLCH32 GF(2^32) PreparedRepairPlan (Toom-2.5) Cycle-0 Baseline for Cycle-1 C-3d
    if "philch32_prepared" in wanted:
        for k, r, ers in ((65537, 16, (1, 4, 16)), (65537, 1000, (4, 16))):
            for er in ers:
                for isa in ("avx512", "avx2"):
                    for t_cnt, pol in ((1, "1t_cpu16"), (8, "mt_no_cpu0")):
                        cases.append(
                            BenchCase(
                                case_id=f"philch32_prep_{k}p{r}_e{er}_S4096_{isa}_{t_cnt}T",
                                group="philch32_prepared",
                                label=f"PhiLCH32 Prepared {k}+{r} e={er} S=4096 {isa} {t_cnt}T",
                                binary_kind="release",
                                operation="prepared_decode",
                                k=k,
                                r=r,
                                erasures=er,
                                shard_bytes=4096,
                                threads=t_cnt,
                                affinity_policy=pol,
                                engine="tower_lch",
                                isa=isa,
                                warmup=2,
                                repetitions=11,
                                iters_per_rep=1,
                                notes="Cycle-0 C-3d GF(2^32) PreparedRepairPlan Toom-2.5 baseline",
                            )
                        )

    # 5. Extreme HighRate 16,777,152+64 @ 64 B (1T / 8T / 63T / 64T) — C-3b Private Reduction
    if "extreme_16m" in wanted:
        for t_cnt, pol, prev_ref in (
            (1, "1t_cpu16", 3.5959),
            (8, "mt_no_cpu0", None),
            (63, "mt_no_cpu0", 1.9557),
            (64, "mt_64t_full", 1.9557),
        ):
            cases.append(
                BenchCase(
                    case_id=f"extreme_16777152p64_S64_{t_cnt}T_enc",
                    group="extreme_16m",
                    label=f"16.7M+64 S=64 {t_cnt}T encode",
                    binary_kind="release",
                    operation="encode",
                    k=16777152,
                    r=64,
                    erasures=0,
                    shard_bytes=64,
                    threads=t_cnt,
                    affinity_policy=pol,
                    engine="tower_lch",
                    warmup=2,
                    repetitions=9,
                    iters_per_rep=1,
                    min_free_ram_gib=1.5,
                    prev_cheetah_gbs=prev_ref,
                    notes="C-3b private transform reduction (requires >= 1.5 GiB free RAM)",
                )
            )

    # 6. 200+50 aligned vs cauchy8x1 A/B (C-2b)
    if "spill_200_50_ab" in wanted:
        for s_bytes, t_list, iters in (
            (1408, (1, 7), 16),
            (4096, (1, 8), 8),
            (65536, (1, 8), 2),
        ):
            for t_cnt in t_list:
                pol = "1t_cpu16" if t_cnt == 1 else "mt_no_cpu0"
                for isa in ("avx512_gfni", "avx2_gfni"):
                    for op in ("encode", "verify"):
                        for sm in ("aligned", "cauchy8x1"):
                            cases.append(
                                BenchCase(
                                    case_id=f"spill_200p50_S{s_bytes}_{t_cnt}T_{isa}_{op}_{sm}",
                                    group="spill_200_50_ab",
                                    label=f"200+50 S={s_bytes} {t_cnt}T {isa} {op} {sm}",
                                    binary_kind="release",
                                    operation=op,
                                    k=200,
                                    r=50,
                                    erasures=0,
                                    shard_bytes=s_bytes,
                                    threads=t_cnt,
                                    affinity_policy=pol,
                                    engine="gf256_lch",
                                    isa=isa,
                                    spill_mode=sm,
                                    warmup=5,
                                    repetitions=31,
                                    iters_per_rep=iters,
                                    notes="C-2b aligned vs cauchy8x1 paired A/B",
                                )
                            )

    # 7. Shard-EC scaling: C-4a (1e), C-4b (e=500), C-4c (12,288+4,096)
    if "shard_ec" in wanted:
        shard_ec_specs = [
            # C-4a: field-aware fused 1e + 15 data-row workers
            ("c4a_192p64_S4096_1e", 192, 64, 1, 4096, (1, 16, 63, 64), 3, 21, 4, "C-4a 1e holdout & scaling"),
            ("c4a_192p64_S65536_1e", 192, 64, 1, 65536, (1, 16, 63, 64), 3, 15, 2, "C-4a 1e 64 KiB scaling"),
            ("c4a_200p50_S4096_1e", 200, 50, 1, 4096, (1, 16), 3, 21, 4, "C-4a 1e spillover"),
            ("c4a_10p4_S65536_1e", 10, 4, 1, 65536, (1, 16, 63, 64), 3, 21, 4, "C-4a 1e Direct GF8"),
            # C-4b: 128 B NW-6 packet slicing (32/31 slabs) at e=500 (+ e=250 PGO holdout)
            ("c4b_65537p1000_S4096_e500", 65537, 1000, 500, 4096, (1, 16, 32, 63, 64), 2, 9, 1, "C-4b 128B NW-6 e=500"),
            ("c4b_65537p1000_S4096_e250", 65537, 1000, 250, 4096, (16,), 2, 9, 1, "C-4b PGO holdout anchor"),
            # C-4c: path_b_hr_verify_only_tile 16 MiB 1-pass on 12,288+4,096 @ 4 KiB
            ("c4c_12288p4096_S4096_e20", 12288, 4096, 20, 4096, (1, 16, 63, 64), 2, 11, 1, "C-4c 16MiB 1-pass Path-B m_D=20"),
            ("c4c_12288p4096_S4096_e100", 12288, 4096, 100, 4096, (1, 16, 63, 64), 2, 9, 1, "C-4c 16MiB 1-pass Path-B m_D=100"),
        ]
        for prefix, k, r, er, s_bytes, t_list, warmup, reps, iters, note in shard_ec_specs:
            for t_cnt in t_list:
                pol = (
                    "1t_cpu16"
                    if t_cnt == 1
                    else (
                        "mt_16t_2per_ccd"
                        if t_cnt == 16
                        else ("mt_64t_full" if t_cnt == 64 else "mt_no_cpu0")
                    )
                )
                cases.append(
                    BenchCase(
                        case_id=f"shard_ec_{prefix}_{t_cnt}T",
                        group="shard_ec",
                        label=f"Shard-EC {k}+{r} S={s_bytes} e={er} {t_cnt}T",
                        binary_kind="release",
                        operation="correct",
                        k=k,
                        r=r,
                        erasures=er,
                        shard_bytes=s_bytes,
                        threads=t_cnt,
                        affinity_policy=pol,
                        warmup=warmup,
                        repetitions=reps,
                        iters_per_rep=iters,
                        notes=note,
                    )
                )

    # Optional: non-GFNI deferred shear q <= 128 check (C-3c)
    if "non_gfni_shear" in wanted:
        for k, r, s_bytes, iters in ((256, 32, 4096, 8), (65537, 16, 4096, 1)):
            for isa in ("avx512", "avx2", "ssse3"):
                for op, er in (("encode", 0), ("decode", min(16, r))):
                    for t_cnt, pol in ((1, "1t_cpu16"), (8, "mt_no_cpu0")):
                        cases.append(
                            BenchCase(
                                case_id=f"shear_{k}p{r}_S{s_bytes}_{isa}_{op}_{t_cnt}T",
                                group="non_gfni_shear",
                                label=f"Shear {k}+{r} S={s_bytes} {isa} {op} {t_cnt}T",
                                binary_kind="release",
                                operation=op,
                                k=k,
                                r=r,
                                erasures=er,
                                shard_bytes=s_bytes,
                                threads=t_cnt,
                                affinity_policy=pol,
                                engine="tower_lch",
                                isa=isa,
                                pattern="shuffled" if op == "decode" else "spread",
                                warmup=3,
                                repetitions=15,
                                iters_per_rep=iters,
                                notes="C-3c bounded q <= 128 non-GFNI shear",
                            )
                        )

    return cases


def evaluate_contamination(
    pinned_cpus: Sequence[int],
    observed_cpus: Set[int],
    observed_affinity: Optional[List[int]],
    jiff_before: Dict[int, Tuple[int, int]],
    jiff_after: Dict[int, Tuple[int, int]],
    ext_tasks_before: Dict[Tuple[int, int], Tuple[str, int, int]],
    ext_tasks_after: Dict[Tuple[int, int], Tuple[str, int, int]],
    bench_ticks_rusage: float,
    contamination_max_pct: float,
    smt_siblings_map: Optional[Dict[int, List[int]]] = None,
    require_affinity_observation: bool = True,
    affinity_mismatch_observed: bool = False,
    monitor_error: Optional[str] = None,
    ancestor_ticks_by_cpu: Optional[Dict[int, int]] = None,
) -> Dict[str, Any]:
    """Compute per-core, SMT-sibling, and whole-target external utilization (fail-closed)."""
    pinned_sorted = sorted(set(pinned_cpus))
    pinned_set = set(pinned_sorted)
    target_cpus = pinned_set | set(observed_cpus)
    active_cpus = set(observed_cpus) if observed_cpus else set(pinned_set)
    monitored_cpus, smt_peer_cpus = expand_with_smt_siblings(
        sorted(target_cpus), smt_siblings_map
    )
    # Keep 1T (e.g. CPU 16 + SMT peer 80) 100% strict; allow ancestor credit on MT runs.
    allow_ancestor_credit = len(target_cpus) > 1

    cpu_busy_d: Dict[int, int] = {}
    cpu_all_d: Dict[int, int] = {}
    incomplete_cpu_counters = len(monitored_cpus) == 0
    for c in monitored_cpus:
        if c not in jiff_after or c not in jiff_before:
            incomplete_cpu_counters = True
            continue
        bd = jiff_after[c][0] - jiff_before[c][0]
        ad = jiff_after[c][1] - jiff_before[c][1]
        if ad <= 0 or bd < 0:
            incomplete_cpu_counters = True
            continue
        cpu_busy_d[c] = bd
        cpu_all_d[c] = ad

    total_busy_d = sum(cpu_busy_d.get(c, 0) for c in target_cpus)
    total_all_d = sum(cpu_all_d.get(c, 0) for c in target_cpus)
    active_busy_d = sum(cpu_busy_d.get(c, 0) for c in active_cpus)
    active_all_d = sum(cpu_all_d.get(c, 0) for c in active_cpus)
    zero_tick_sample = (
        (len(target_cpus) == 0)
        or incomplete_cpu_counters
        or (total_all_d <= 0)
        or (active_all_d <= 0)
    )

    ext_ticks_by_cpu: Dict[int, int] = {}
    ext_culprits: Dict[str, int] = {}
    for key, (comm, ticks, cpu) in ext_tasks_after.items():
        if cpu not in monitored_cpus:
            continue
        prev = ext_tasks_before.get(key)
        dt = (ticks - prev[1]) if prev is not None else ticks
        if dt > 0:
            ext_ticks_by_cpu[cpu] = ext_ticks_by_cpu.get(cpu, 0) + dt
            ext_culprits[comm] = ext_culprits.get(comm, 0) + dt

    max_per_cpu_ext_task_pct = 0.0
    worst_ext_cpu: Optional[int] = None
    for c, ext_t in ext_ticks_by_cpu.items():
        ad = cpu_all_d.get(c, 0)
        pct = (100.0 * float(ext_t) / float(ad)) if ad > 0 else 100.0
        if pct > max_per_cpu_ext_task_pct:
            max_per_cpu_ext_task_pct = pct
            worst_ext_cpu = c

    ancestor_target_ticks = (
        float(sum(min(cpu_busy_d.get(c, 0), ancestor_ticks_by_cpu.get(c, 0)) for c in target_cpus))
        if (allow_ancestor_credit and ancestor_ticks_by_cpu)
        else 0.0
    )

    if not zero_tick_sample:
        # Subtract whole-process wait4 rusage (and MT ancestor ticks) from the full
        # target_cpus busy sum, allowing 1.0 tick of Linux HZ=100 /proc/stat-vs-rusage
        # jiffy quantization on short (< 100-tick) runs when 0 external tasks ticked.
        min_target_core_all_d = min(cpu_all_d[c] for c in target_cpus)
        jiffy_slack = (
            (1.0 + 0.08 * float(len(target_cpus) - 1))
            if (max_per_cpu_ext_task_pct == 0.0 and min_target_core_all_d < 100)
            else 0.0
        )
        total_ext_busy = max(
            0.0,
            float(total_busy_d) - bench_ticks_rusage - ancestor_target_ticks - jiffy_slack,
        )
        procstat_ext_pct = 100.0 * total_ext_busy / float(total_all_d)
        procstat_single_core_bound_pct = (
            100.0 * total_ext_busy / float(min_target_core_all_d)
        )
    else:
        procstat_ext_pct = 100.0
        procstat_single_core_bound_pct = 100.0

    # On MT runs (len(pinned_set) > 1), workers legitimately migrate across pinned_set
    # between polls; rely on total_ext_busy + ext_tasks + smt_peers instead of flagging
    # unobserved pinned cores. Keep strict on 1T runs.
    max_unobserved_cpu_busy_pct = 0.0
    if observed_cpus and len(pinned_set) == 1:
        for c in pinned_set - observed_cpus:
            ad = cpu_all_d.get(c, 0)
            pct = (100.0 * float(cpu_busy_d.get(c, 0)) / float(ad)) if ad > 0 else 100.0
            if pct > max_unobserved_cpu_busy_pct:
                max_unobserved_cpu_busy_pct = pct

    max_smt_peer_busy_pct = 0.0
    worst_smt_peer_cpu: Optional[int] = None
    for c in smt_peer_cpus:
        ad = cpu_all_d.get(c, 0)
        if ad > 0:
            bd = cpu_busy_d.get(c, 0)
            if allow_ancestor_credit and ancestor_ticks_by_cpu:
                bd = max(0, bd - ancestor_ticks_by_cpu.get(c, 0))
            pct = 100.0 * float(bd) / float(ad)
        else:
            pct = 100.0
        if pct > max_smt_peer_busy_pct:
            max_smt_peer_busy_pct = pct
            worst_smt_peer_cpu = c

    external_core_util_pct = max(
        procstat_ext_pct,
        procstat_single_core_bound_pct,
        max_per_cpu_ext_task_pct,
        max_unobserved_cpu_busy_pct,
        max_smt_peer_busy_pct,
    )
    affinity_violation = sorted(set(observed_cpus) - pinned_set)
    affinity_unobserved = bool(require_affinity_observation and observed_affinity is None)
    affinity_mask_mismatch = bool(
        affinity_mismatch_observed
        or (observed_affinity is not None and sorted(observed_affinity) != pinned_sorted)
    )
    contaminated = (
        zero_tick_sample
        or (external_core_util_pct > contamination_max_pct)
        or (len(affinity_violation) > 0)
        or affinity_mask_mismatch
        or affinity_unobserved
        or (monitor_error is not None)
    )
    return {
        "target_cpu_total_ticks": total_all_d,
        "target_cpu_busy_ticks": total_busy_d,
        "active_cpu_total_ticks": active_all_d,
        "active_cpu_busy_ticks": active_busy_d,
        "monitored_cpu_count": len(monitored_cpus),
        "incomplete_cpu_counters": incomplete_cpu_counters,
        "zero_tick_sample": zero_tick_sample,
        "procstat_ext_util_pct": round(procstat_ext_pct, 3),
        "procstat_single_core_bound_pct": round(procstat_single_core_bound_pct, 3),
        "max_per_cpu_ext_task_pct": round(max_per_cpu_ext_task_pct, 3),
        "max_unobserved_cpu_busy_pct": round(max_unobserved_cpu_busy_pct, 3),
        "max_smt_peer_busy_pct": round(max_smt_peer_busy_pct, 3),
        "worst_ext_cpu": worst_ext_cpu,
        "worst_smt_peer_cpu": worst_smt_peer_cpu,
        "external_core_util_pct": round(external_core_util_pct, 3),
        "external_culprits": ext_culprits,
        "affinity_violation_cpus": affinity_violation,
        "affinity_mask_mismatch": affinity_mask_mismatch,
        "affinity_unobserved": affinity_unobserved,
        "monitor_error": monitor_error,
        "contaminated": contaminated,
    }


def _pool_trace_is_complete(pt: Optional[Dict[str, Any]]) -> bool:
    if not pt:
        return False
    active_t = pt.get("active_t", 0)
    ranks = pt.get("ranks", [])
    if active_t <= 0 or len(ranks) != active_t:
        return False
    rank_ids = [rk.get("rank") for rk in ranks]
    return set(rank_ids) == set(range(active_t))


def classify_case_status(
    case: BenchCase,
    returncode: int,
    contaminated: bool,
    parsed: Dict[str, Any],
) -> Tuple[str, Optional[str]]:
    """Classify execution outcome strictly (fail closed on missing pool_diag / pool_trace)."""
    if returncode != 0:
        return "exec_error", None
    if contaminated:
        return "contaminated_aborted", None
    if "goodput_gbs" not in parsed:
        return "parse_error", None
    if case.pool_trace or case.binary_kind == "diag":
        if "pool_diag" not in parsed:
            return "missing_diag", "missing pool_diag counters (non-POOL_DIAG binary?)"
        if case.threads > 1:
            if not _pool_trace_is_complete(parsed.get("pool_trace")):
                return "missing_diag", "missing or incomplete MT pool_trace rank timestamps"
        else:
            dispatches = parsed["pool_diag"].get("dispatches", 0)
            if dispatches > 0:
                if not _pool_trace_is_complete(parsed.get("pool_trace")):
                    return "missing_diag", "missing pool_trace despite dispatches > 0"
            else:
                return "ok", "1T_inline_no_pool_dispatch"
    return "ok", None


def run_monitored_command(
    cmd: List[str],
    pinned_cpus: List[int],
    contamination_max_pct: float,
    poll_interval_s: float = 0.010,
    smt_siblings_map: Optional[Dict[int, List[int]]] = None,
    runner_cpu: Optional[int] = None,
    check_loadavg: bool = True,
) -> Dict[str, Any]:
    """Execute one benchmark binary with exact affinity and /proc task monitoring."""
    clk_tck = float(os.sysconf("SC_CLK_TCK"))
    pinned_sorted = sorted(set(pinned_cpus))
    pinned_set = set(pinned_sorted)
    exclude_base = own_ancestor_pids()
    has_sched_getaffinity = hasattr(os, "sched_getaffinity")

    monitored_init, _ = expand_with_smt_siblings(pinned_sorted, smt_siblings_map)
    pin_runner = (
        [runner_cpu]
        if (runner_cpu is not None and len(pinned_set) <= 63 and runner_cpu not in monitored_init)
        else None
    )

    def _apply_affinity() -> None:
        if hasattr(os, "sched_setaffinity") and pinned_cpus:
            os.sched_setaffinity(0, pinned_set)

    with pin_self_temporarily(pin_runner):
        jiff_before = read_system_cpu_jiffies()
        ext_tasks_before = snapshot_all_tasks(exclude_base)
        anc_before = snapshot_tasks_for_pids(exclude_base)

        with tempfile.TemporaryFile(mode="w+b") as out_f, tempfile.TemporaryFile(mode="w+b") as err_f:
            t0 = time.monotonic()
            proc = subprocess.Popen(
                cmd,
                stdout=out_f,
                stderr=err_f,
                preexec_fn=_apply_affinity,
            )
            child_pid = proc.pid
            observed_cpus: Set[int] = set()
            observed_affinity: Optional[List[int]] = None
            affinity_mismatch_observed = False
            monitor_errors: List[str] = []
            tid_ticks: Dict[int, int] = {}
            poll_count = 0

            # Wait using non-blocking os.wait4(WNOHANG) so we capture exact kernel
            # rusage AND poll /proc/<pid>/task/<tid>/stat + sched_getaffinity while live.
            status = 0
            rusage = None
            try:
                while True:
                    task_dir = pathlib.Path(f"/proc/{child_pid}/task")
                    if has_sched_getaffinity:
                        try:
                            cur_aff = sorted(os.sched_getaffinity(child_pid))
                            observed_affinity = cur_aff
                            if cur_aff != pinned_sorted:
                                affinity_mismatch_observed = True
                        except (FileNotFoundError, ProcessLookupError):
                            pass
                        except OSError as exc:
                            if len(monitor_errors) < 4:
                                monitor_errors.append(f"sched_getaffinity({child_pid}): {exc}")
                    try:
                        tids = os.listdir(task_dir)
                    except (FileNotFoundError, ProcessLookupError):
                        tids = []
                    except OSError as exc:
                        tids = []
                        if len(monitor_errors) < 4:
                            monitor_errors.append(f"listdir({task_dir}): {exc}")

                    for tname in tids:
                        if not tname.isdigit():
                            continue
                        tid = int(tname)
                        try:
                            raw = read_proc_text_lossy(task_dir / tname / "stat")
                        except (FileNotFoundError, ProcessLookupError):
                            continue
                        except OSError as exc:
                            if len(monitor_errors) < 4:
                                monitor_errors.append(f"read({task_dir / tname / 'stat'}): {exc}")
                            continue
                        parsed = parse_proc_stat_line(raw)
                        if parsed is None:
                            if len(monitor_errors) < 4:
                                monitor_errors.append(f"malformed_stat(tid={tid})")
                            continue
                        _, _comm, _state, _flags, ut, st, cpu = parsed
                        observed_cpus.add(cpu)
                        prev_t = tid_ticks.get(tid, 0)
                        if ut + st > prev_t:
                            tid_ticks[tid] = ut + st
                    poll_count += 1

                    wpid, status, rusage = os.wait4(child_pid, os.WNOHANG)
                    if wpid == child_pid:
                        break
                    time.sleep(poll_interval_s)
            except BaseException:
                try:
                    proc.kill()
                    os.wait4(child_pid, 0)
                    proc.returncode = -9
                except OSError:
                    pass
                raise

            wall_s = time.monotonic() - t0
            jiff_after = read_system_cpu_jiffies()
            ext_tasks_after = snapshot_all_tasks(exclude_base | {child_pid})
            anc_after = snapshot_tasks_for_pids(exclude_base)

            out_f.seek(0)
            err_f.seek(0)
            stdout_text = out_f.read().decode("utf-8", errors="replace")
            stderr_text = err_f.read().decode("utf-8", errors="replace")

    # Decode wait status into Python-style returncode and mark proc as reaped
    # so Popen.__del__ never attempts a second waitpid on a recycled PID.
    if os.WIFEXITED(status):
        returncode = os.WEXITSTATUS(status)
    elif os.WIFSIGNALED(status):
        returncode = -os.WTERMSIG(status)
    else:
        returncode = 1
    proc.returncode = returncode

    bench_cpu_s = (rusage.ru_utime + rusage.ru_stime) if rusage is not None else 0.0
    bench_ticks_rusage = bench_cpu_s * clk_tck
    bench_ticks_polled = float(sum(tid_ticks.values()))
    monitor_error_str = "; ".join(monitor_errors) if monitor_errors else None
    ancestor_ticks_by_cpu = compute_ticks_by_cpu(anc_before, anc_after)

    contam = evaluate_contamination(
        pinned_cpus=pinned_cpus,
        observed_cpus=observed_cpus,
        observed_affinity=observed_affinity,
        jiff_before=jiff_before,
        jiff_after=jiff_after,
        ext_tasks_before=ext_tasks_before,
        ext_tasks_after=ext_tasks_after,
        bench_ticks_rusage=bench_ticks_rusage,
        contamination_max_pct=contamination_max_pct,
        smt_siblings_map=smt_siblings_map,
        require_affinity_observation=has_sched_getaffinity,
        affinity_mismatch_observed=affinity_mismatch_observed,
        monitor_error=monitor_error_str,
        ancestor_ticks_by_cpu=ancestor_ticks_by_cpu,
    )

    return {
        "returncode": returncode,
        "wall_s": round(wall_s, 4),
        "peak_rss_kib": int(rusage.ru_maxrss) if rusage is not None else 0,
        "bench_cpu_s": round(bench_cpu_s, 4),
        "bench_ticks_rusage": round(bench_ticks_rusage, 2),
        "bench_ticks_polled": round(bench_ticks_polled, 2),
        "poll_count": poll_count,
        "pinned_cpus": format_cpu_list(pinned_cpus),
        "observed_affinity": format_cpu_list(observed_affinity or []),
        "observed_cpus": format_cpu_list(sorted(observed_cpus)),
        "stdout": stdout_text,
        "stderr": stderr_text,
        **contam,
    }


def run_case_with_retries(
    case: BenchCase,
    cpus: List[int],
    cmd: List[str],
    max_retries: int,
    contamination_max_pct: float,
    has_more_cases: bool,
    read_avail_gib_fn: Callable[[], float],
    run_cmd_fn: Callable[[List[str], List[int], float], Dict[str, Any]],
    requalify_fn: Callable[[], Dict[str, Any]],
    log_fn: Optional[Callable[[str], None]] = None,
) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]], Optional[str], bool, bool]:
    """Run one benchmark case with RAM checks, contamination retries, and post-case quiet gate.

    Returns (final_run, attempt_logs, insufficient_ram_msg, retry_requalify_failed,
    post_case_requalify_failed). Guarantees that whenever a case exits contaminated
    (including --max-retries 0 or exhausted retries) and more cases remain, a full
    quiet-window requalification runs before the next case can start.
    """
    attempt_logs: List[Dict[str, Any]] = []
    final_run: Optional[Dict[str, Any]] = None
    insufficient_ram_msg: Optional[str] = None
    retry_requalify_failed = False
    post_case_requalify_failed = False

    for attempt in range(1, max_retries + 2):
        # Re-verify free RAM before EVERY attempt (initial + retries).
        if case.min_free_ram_gib > 0.0:
            avail_gib = read_avail_gib_fn()
            if avail_gib < case.min_free_ram_gib:
                insufficient_ram_msg = (
                    f"MemAvailable={avail_gib:.2f}GiB < {case.min_free_ram_gib:.2f}GiB"
                )
                break

        run_res = run_cmd_fn(cmd, cpus, contamination_max_pct)
        attempt_logs.append(
            {
                "attempt": attempt,
                "returncode": run_res["returncode"],
                "wall_s": run_res["wall_s"],
                "external_core_util_pct": run_res["external_core_util_pct"],
                "procstat_ext_util_pct": run_res["procstat_ext_util_pct"],
                "procstat_single_core_bound_pct": run_res["procstat_single_core_bound_pct"],
                "max_per_cpu_ext_task_pct": run_res["max_per_cpu_ext_task_pct"],
                "max_unobserved_cpu_busy_pct": run_res["max_unobserved_cpu_busy_pct"],
                "max_smt_peer_busy_pct": run_res.get("max_smt_peer_busy_pct", 0.0),
                "zero_tick_sample": run_res["zero_tick_sample"],
                "affinity_mask_mismatch": run_res["affinity_mask_mismatch"],
                "affinity_unobserved": run_res.get("affinity_unobserved", False),
                "monitor_error": run_res.get("monitor_error"),
                "external_culprits": run_res["external_culprits"],
                "contaminated": run_res["contaminated"],
            }
        )
        final_run = run_res
        if run_res["returncode"] != 0:
            break
        if not run_res["contaminated"]:
            break
        if attempt <= max_retries:
            if log_fn is not None:
                log_fn(
                    f"  [retry {attempt}/{max_retries}] {case.case_id} contaminated "
                    f"(ext={run_res['external_core_util_pct']:.2f}%, "
                    f"zero_tick={run_res['zero_tick_sample']}); re-qualifying full quiet window..."
                )
            recheck = requalify_fn()
            if not recheck["passed"]:
                retry_requalify_failed = True
                break

    if (
        final_run is not None
        and final_run["contaminated"]
        and not retry_requalify_failed
        and has_more_cases
    ):
        if log_fn is not None:
            log_fn(
                f"  [post-case quiet gate] {case.case_id} finished contaminated after "
                f"exhausting retries; re-qualifying full quiet window before next case..."
            )
        post_recheck = requalify_fn()
        if not post_recheck["passed"]:
            post_case_requalify_failed = True

    return (
        final_run,
        attempt_logs,
        insufficient_ram_msg,
        retry_requalify_failed,
        post_case_requalify_failed,
    )


def git_head_sha(repo_root: pathlib.Path) -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0:
            return res.stdout.strip()
    except OSError:
        pass
    return "unknown"


CSV_COLUMNS: Tuple[str, ...] = (
    "case_id",
    "group",
    "label",
    "status",
    "csv_ref_row",
    "cache_mode",
    "operation",
    "engine",
    "engine_detail",
    "isa",
    "k",
    "r",
    "erasures",
    "shard_bytes",
    "requested_threads",
    "actual_threads",
    "rotations",
    "pattern",
    "spill_mode",
    "pinned_cpus",
    "observed_cpus",
    "ws_bytes",
    "plan_create_us",
    "prepare_us",
    "goodput_gbs",
    "p10_us",
    "p50_us",
    "p90_us",
    "p95_us",
    "p99_us",
    "prev_cheetah_gbs",
    "vs_prev_cheetah_x",
    "competitor_gbs",
    "vs_competitor_x",
    "external_core_util_pct",
    "retries",
    "peak_rss_kib",
    "notes",
)


def write_csv_report(csv_path: pathlib.Path, records: Sequence[Dict[str, Any]]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(CSV_COLUMNS), extrasaction="ignore")
        writer.writeheader()
        for rec in records:
            writer.writerow(rec)


def run_self_test() -> int:
    """Offline unit self-test (executes ZERO timed benchmark binaries)."""
    # 1. Verify /proc/self/stat parser (including spaces, parens, non-UTF8, zombie/kthread flags)
    synthetic_stat = (
        "12345 (cheetah (bench) \xff) R 1 12345 12345 0 -1 4194304 "
        "10 0 0 0 42 17 0 0 20 0 1 0 100 200 50 18446744073709551615 "
        "0 0 0 0 0 0 0 0 0 0 0 0 17 16 0 0 0 0 0"
    )
    parsed_stat = parse_proc_stat_line(synthetic_stat)
    assert parsed_stat == (12345, "cheetah (bench) \xff", "R", 4194304, 42, 17, 16), (
        f"bad stat parse: {parsed_stat}"
    )
    kthread_stat = (
        "2 (kthreadd) S 0 0 0 0 -1 2129984 "
        "0 0 0 0 0 10 0 0 20 0 1 0 1 0 0 18446744073709551615 "
        "0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0"
    )
    pk = parse_proc_stat_line(kthread_stat)
    assert pk is not None and (pk[3] & PF_KTHREAD) != 0

    self_raw = read_proc_text_lossy(pathlib.Path("/proc/self/stat"))
    self_parsed = parse_proc_stat_line(self_raw)
    assert self_parsed is not None and self_parsed[0] == os.getpid(), "failed /proc/self/stat parse"

    # Verify CLI validation rejects invalid bounds, NaN, uint32 overflow, duplicate groups, etc.
    assert validate_args(parse_args(["--loadavg-max", "nan"])) is not None
    assert validate_args(parse_args(["--loadavg-max", "0"])) is not None
    assert validate_args(parse_args(["--loadavg-max", "1.0"])) is not None
    assert validate_args(parse_args(["--contamination-max-pct", "5.5"])) is not None
    assert validate_args(parse_args(["--quiet-seconds", "1"])) is not None
    assert validate_args(parse_args(["--quiet-seconds", "30", "--preflight-timeout", "20"])) is not None
    assert validate_args(parse_args(["--max-retries", "-1"])) is not None
    assert validate_args(parse_args(["--reps-override", "0"])) is not None
    assert validate_args(parse_args(["--reps-override", "4294967296"])) is not None
    assert validate_args(parse_args(["--iters-override", "4294967296"])) is not None
    assert validate_args(parse_args(["--groups", "shard_ec,shard_ec"])) is not None
    assert validate_args(parse_args(["--dry-run", "--self-test"])) is not None
    assert validate_args(parse_args(["--dry-run"])) is None

    # Verify 15-byte truncated comm & argv[0] cmdline matching ([PA-R1-P1-2])
    assert is_compute_process_identity("test_ec_candida")
    assert is_compute_process_identity("pgo_train_cheet")
    assert is_compute_process_identity("lynx_bench_harn")
    assert is_compute_process_identity("python3", b"/tmp/build/test_serval_v2_fountain\x00--foo\x00")
    assert not is_compute_process_identity("sshd", b"/usr/sbin/sshd\x00")

    # Verify per-core contamination guard rejects 1 pegged core out of 63, zero-tick samples,
    # and observed affinity mismatch ([PA-R1-P1-3], [PA-R1-P1-5])
    cpus63 = list(range(1, 64))
    j0 = {c: (1000, 10000) for c in cpus63}
    j1_pegged = {c: (1000 + (100 if c == 5 else 0), 10100) for c in cpus63}
    c_pegged = evaluate_contamination(
        pinned_cpus=cpus63,
        observed_cpus={1, 2},
        observed_affinity=cpus63,
        jiff_before=j0,
        jiff_after=j1_pegged,
        ext_tasks_before={(999, 999): ("cc1plus", 10, 5)},
        ext_tasks_after={(999, 999): ("cc1plus", 110, 5)},
        bench_ticks_rusage=0.0,
        contamination_max_pct=5.0,
    )
    assert c_pegged["contaminated"] and c_pegged["max_per_cpu_ext_task_pct"] == 100.0
    # Also catch a vanished 1-core burner (absent from ext_tasks_after) across 63 active cores!
    j1_vanished = {c: (1000 + (80 if c == 5 else 0), 10100) for c in cpus63}
    c_vanished = evaluate_contamination(
        pinned_cpus=cpus63,
        observed_cpus=set(cpus63),
        observed_affinity=cpus63,
        jiff_before=j0,
        jiff_after=j1_vanished,
        ext_tasks_before={},
        ext_tasks_after={},
        bench_ticks_rusage=0.0,
        contamination_max_pct=5.0,
    )
    assert c_vanished["contaminated"] and c_vanished["procstat_single_core_bound_pct"] == 80.0
    c_zero = evaluate_contamination(
        pinned_cpus=[16],
        observed_cpus={16},
        observed_affinity=[16],
        jiff_before={16: (10, 100)},
        jiff_after={16: (10, 100)},
        ext_tasks_before={},
        ext_tasks_after={},
        bench_ticks_rusage=0.0,
        contamination_max_pct=5.0,
    )
    assert c_zero["contaminated"] and c_zero["zero_tick_sample"]
    c_aff_bad = evaluate_contamination(
        pinned_cpus=[16],
        observed_cpus={16},
        observed_affinity=[16, 17],
        jiff_before={16: (10, 100)},
        jiff_after={16: (60, 200)},
        ext_tasks_before={},
        ext_tasks_after={},
        bench_ticks_rusage=50.0,
        contamination_max_pct=5.0,
    )
    assert c_aff_bad["contaminated"] and c_aff_bad["affinity_mask_mismatch"]
    c_clean = evaluate_contamination(
        pinned_cpus=[16],
        observed_cpus={16},
        observed_affinity=[16],
        jiff_before={16: (10, 100)},
        jiff_after={16: (60, 200)},
        ext_tasks_before={},
        ext_tasks_after={},
        bench_ticks_rusage=50.0,
        contamination_max_pct=5.0,
    )
    assert not c_clean["contaminated"] and c_clean["external_core_util_pct"] == 0.0

    # [PA-R2-P1-1] SMT sibling contention (live task AND vanished /proc/stat delta on sibling 80)
    smt_map_16 = {16: [16, 80], 80: [16, 80]}
    c_smt_vanished = evaluate_contamination(
        pinned_cpus=[16],
        observed_cpus={16},
        observed_affinity=[16],
        jiff_before={16: (10, 100), 80: (10, 100)},
        jiff_after={16: (60, 200), 80: (90, 200)},
        ext_tasks_before={},
        ext_tasks_after={},
        bench_ticks_rusage=50.0,
        contamination_max_pct=5.0,
        smt_siblings_map=smt_map_16,
    )
    assert c_smt_vanished["contaminated"] and c_smt_vanished["max_smt_peer_busy_pct"] == 80.0
    c_smt_task = evaluate_contamination(
        pinned_cpus=[16],
        observed_cpus={16},
        observed_affinity=[16],
        jiff_before={16: (10, 100), 80: (10, 100)},
        jiff_after={16: (60, 200), 80: (12, 200)},
        ext_tasks_before={(777, 777): ("cc1plus", 0, 80)},
        ext_tasks_after={(777, 777): ("cc1plus", 30, 80)},
        bench_ticks_rusage=50.0,
        contamination_max_pct=5.0,
        smt_siblings_map=smt_map_16,
    )
    assert c_smt_task["contaminated"] and c_smt_task["max_per_cpu_ext_task_pct"] == 30.0
    c_smt_clean = evaluate_contamination(
        pinned_cpus=[16],
        observed_cpus={16},
        observed_affinity=[16],
        jiff_before={16: (10, 100), 80: (10, 100)},
        jiff_after={16: (60, 200), 80: (10, 200)},
        ext_tasks_before={},
        ext_tasks_after={},
        bench_ticks_rusage=50.0,
        contamination_max_pct=5.0,
        smt_siblings_map=smt_map_16,
    )
    assert not c_smt_clean["contaminated"] and c_smt_clean["max_smt_peer_busy_pct"] == 0.0

    # [PA-R2-P1-2] Short-window (<20 ticks) vanished burner + whole-target rusage subtraction
    j0_short = {c: (100, 1000) for c in cpus63}
    j1_short = {c: (100 + (8 if c == 5 else 0), 1010) for c in cpus63}
    c_short_vanished = evaluate_contamination(
        pinned_cpus=cpus63,
        observed_cpus=set(cpus63),
        observed_affinity=cpus63,
        jiff_before=j0_short,
        jiff_after=j1_short,
        ext_tasks_before={},
        ext_tasks_after={},
        bench_ticks_rusage=0.0,
        contamination_max_pct=5.0,
    )
    assert (
        c_short_vanished["contaminated"]
        and c_short_vanished["procstat_single_core_bound_pct"] > 15.0
    )
    # 1-tick Linux HZ=100 quantization on short (<100t) run with 0 external tasks passes cleanly
    j1_short_quant = {c: (100 + (1 if c == 5 else 0), 1010) for c in cpus63}
    c_short_quant = evaluate_contamination(
        pinned_cpus=cpus63,
        observed_cpus=set(cpus63),
        observed_affinity=cpus63,
        jiff_before=j0_short,
        jiff_after=j1_short_quant,
        ext_tasks_before={},
        ext_tasks_after={},
        bench_ticks_rusage=0.0,
        contamination_max_pct=5.0,
    )
    assert not c_short_quant["contaminated"] and c_short_quant["procstat_single_core_bound_pct"] == 0.0
    # Whole-process rusage (10t on unobserved pinned core 2) must NOT mask 8 external ticks on core 1
    c_no_mask = evaluate_contamination(
        pinned_cpus=[1, 2],
        observed_cpus={1},
        observed_affinity=[1, 2],
        jiff_before={1: (10, 100), 2: (10, 100)},
        jiff_after={1: (18, 200), 2: (20, 200)},
        ext_tasks_before={},
        ext_tasks_after={},
        bench_ticks_rusage=10.0,
        contamination_max_pct=5.0,
    )
    assert c_no_mask["contaminated"] and c_no_mask["procstat_single_core_bound_pct"] == 8.0
    # MT worker migration across pinned_set is NOT mislabeled via max_unobserved_cpu_busy_pct
    c_mt_migrate = evaluate_contamination(
        pinned_cpus=[1, 2, 3],
        observed_cpus={1},
        observed_affinity=[1, 2, 3],
        jiff_before={1: (10, 100), 2: (10, 100), 3: (10, 100)},
        jiff_after={1: (30, 200), 2: (40, 200), 3: (10, 200)},
        ext_tasks_before={},
        ext_tasks_after={},
        bench_ticks_rusage=50.0,
        contamination_max_pct=5.0,
    )
    assert not c_mt_migrate["contaminated"] and c_mt_migrate["max_unobserved_cpu_busy_pct"] == 0.0
    # MT ancestor credit works on target_cpus + smt_peer_cpus, while 1T (CPU 16+80) stays 100% strict
    smt_map_mt = {1: [1, 65], 2: [2, 66], 65: [1, 65], 66: [2, 66]}
    c_mt_anc = evaluate_contamination(
        pinned_cpus=[1, 2],
        observed_cpus={1, 2},
        observed_affinity=[1, 2],
        jiff_before={1: (10, 100), 2: (10, 100), 65: (10, 100), 66: (10, 100)},
        jiff_after={1: (68, 200), 2: (10, 200), 65: (18, 200), 66: (10, 200)},
        ext_tasks_before={},
        ext_tasks_after={},
        bench_ticks_rusage=50.0,
        contamination_max_pct=5.0,
        smt_siblings_map=smt_map_mt,
        ancestor_ticks_by_cpu={1: 8, 65: 8},
    )
    assert not c_mt_anc["contaminated"] and c_mt_anc["max_smt_peer_busy_pct"] == 0.0
    c_1t_anc_strict = evaluate_contamination(
        pinned_cpus=[16],
        observed_cpus={16},
        observed_affinity=[16],
        jiff_before={16: (10, 100), 80: (10, 100)},
        jiff_after={16: (60, 200), 80: (20, 200)},
        ext_tasks_before={},
        ext_tasks_after={},
        bench_ticks_rusage=50.0,
        contamination_max_pct=5.0,
        smt_siblings_map=smt_map_16,
        ancestor_ticks_by_cpu={80: 10},
    )
    assert c_1t_anc_strict["contaminated"] and c_1t_anc_strict["max_smt_peer_busy_pct"] == 10.0

    # [PA-R2-P1-3] Incomplete per-CPU counters, monitor errors, and quiet-window vanished/SMT burners
    c_missing_cpu = evaluate_contamination(
        pinned_cpus=[16, 17],
        observed_cpus={16, 17},
        observed_affinity=[16, 17],
        jiff_before={16: (10, 100), 17: (10, 100)},
        jiff_after={16: (60, 200)},  # CPU 17 missing
        ext_tasks_before={},
        ext_tasks_after={},
        bench_ticks_rusage=50.0,
        contamination_max_pct=5.0,
    )
    assert (
        c_missing_cpu["contaminated"]
        and c_missing_cpu["incomplete_cpu_counters"]
        and c_missing_cpu["zero_tick_sample"]
    )
    c_mon_err = evaluate_contamination(
        pinned_cpus=[16],
        observed_cpus={16},
        observed_affinity=[16],
        jiff_before={16: (10, 100)},
        jiff_after={16: (60, 200)},
        ext_tasks_before={},
        ext_tasks_after={},
        bench_ticks_rusage=50.0,
        contamination_max_pct=5.0,
        monitor_error="read(/proc/1/task/1/stat): EACCES",
    )
    assert c_mon_err["contaminated"] and c_mon_err["monitor_error"] is not None

    q_cpus64 = list(range(64))
    qj0 = {c: (1000, 10000) for c in q_cpus64}
    qj1_vanished = {c: (1000 + (50 if c == 3 else 0), 10100) for c in q_cpus64}
    qs_vanished = evaluate_quiet_sample(
        q_cpus64, qj0, qj1_vanished, 0.01, 0.15, [], 0, min_idle_pct=97.0
    )
    assert not qs_vanished["ok"] and qs_vanished["min_per_cpu_idle_pct"] == 50.0
    qs_smt_busy = evaluate_quiet_sample(
        [16],
        {16: (10, 100), 80: (10, 100)},
        {16: (10, 200), 80: (50, 200)},
        0.01,
        0.15,
        [],
        0,
        min_idle_pct=97.0,
        smt_siblings_map=smt_map_16,
    )
    assert not qs_smt_busy["ok"] and qs_smt_busy["min_per_cpu_idle_pct"] == 60.0
    qs_missing = evaluate_quiet_sample(
        [16, 17],
        {16: (10, 100), 17: (10, 100)},
        {16: (10, 200)},
        0.01,
        0.15,
        [],
        0,
        min_idle_pct=97.0,
    )
    assert not qs_missing["ok"] and not qs_missing["counters_valid"]
    qs_ok = evaluate_quiet_sample(
        [16],
        {16: (10, 100), 80: (10, 100)},
        {16: (11, 200), 80: (11, 200)},
        0.01,
        0.15,
        [],
        0,
        min_idle_pct=97.0,
        smt_siblings_map=smt_map_16,
    )
    assert qs_ok["ok"] and qs_ok["min_per_cpu_idle_pct"] == 99.0
    # Live-host HZ=100 calibration: ancestor ticks credited + 1t sshd heartbeat passes; >5% fails
    qs_anc_and_daemon = evaluate_quiet_sample(
        [0, 1, 16],
        {0: (10, 100), 1: (10, 100), 16: (10, 100)},
        {0: (18, 200), 1: (11, 200), 16: (10, 200)},
        0.11,
        0.15,
        [],
        1,
        min_idle_pct=97.0,
        ancestor_ticks_by_cpu={0: 8},
        ext_ticks_by_cpu={1: 1},
    )
    assert (
        qs_anc_and_daemon["ok"]
        and qs_anc_and_daemon["min_per_cpu_idle_pct"] == 99.0
        and qs_anc_and_daemon["max_per_cpu_ext_task_pct"] == 1.0
    )
    qs_ext_too_high = evaluate_quiet_sample(
        [0, 1, 16],
        {0: (10, 100), 1: (10, 100), 16: (10, 100)},
        {0: (10, 200), 1: (16, 200), 16: (10, 200)},
        0.11,
        0.15,
        [],
        6,
        min_idle_pct=97.0,
        ext_ticks_by_cpu={1: 6},
    )
    assert not qs_ext_too_high["ok"] and qs_ext_too_high["max_per_cpu_ext_task_pct"] == 6.0
    # Verify select_runner_helper_cpu picks CPU 64 when unpinned and restores affinity cleanly
    full_topo_mock = HostTopology(
        online_cpus=list(range(128)),
        allowed_cpus=list(range(128)),
        physical_cpus=list(range(64)),
        smt_siblings_of_cpu0={0, 64},
        ccds=[list(range(i, i + 8)) for i in range(0, 64, 8)],
        mem_total_mib=1024.0,
        mem_available_mib=1024.0,
        cpu_model="synthetic",
    )
    assert select_runner_helper_cpu(full_topo_mock) == 64
    if hasattr(os, "sched_getaffinity"):
        orig_aff = sorted(os.sched_getaffinity(0))
        with pin_self_temporarily([orig_aff[0]]):
            assert sorted(os.sched_getaffinity(0)) == [orig_aff[0]]
        assert sorted(os.sched_getaffinity(0)) == orig_aff

    # [PA-R2-P1-5] Unobserved affinity & mid-run affinity mismatch fail closed
    c_aff_none = evaluate_contamination(
        pinned_cpus=[16],
        observed_cpus={16},
        observed_affinity=None,
        jiff_before={16: (10, 100)},
        jiff_after={16: (60, 200)},
        ext_tasks_before={},
        ext_tasks_after={},
        bench_ticks_rusage=50.0,
        contamination_max_pct=5.0,
        require_affinity_observation=True,
    )
    assert c_aff_none["contaminated"] and c_aff_none["affinity_unobserved"]
    c_aff_midrun = evaluate_contamination(
        pinned_cpus=[16],
        observed_cpus={16},
        observed_affinity=[16],
        jiff_before={16: (10, 100)},
        jiff_after={16: (60, 200)},
        ext_tasks_before={},
        ext_tasks_after={},
        bench_ticks_rusage=50.0,
        contamination_max_pct=5.0,
        affinity_mismatch_observed=True,
    )
    assert c_aff_midrun["contaminated"] and c_aff_midrun["affinity_mask_mismatch"]

    # [PA-R2-P1-4] Exhausted retries (--max-retries 0 and exhausted >0) still requalify before next case
    dummy_case = BenchCase(
        case_id="retry_test",
        group="loss_rows_24",
        label="retry_test",
        binary_kind="release",
        operation="encode",
        k=16,
        r=4,
        erasures=0,
        shard_bytes=64,
        threads=1,
        affinity_policy="1t_cpu16",
    )
    contam_res = {
        "returncode": 0,
        "wall_s": 0.1,
        "external_core_util_pct": 25.0,
        "procstat_ext_util_pct": 25.0,
        "procstat_single_core_bound_pct": 25.0,
        "max_per_cpu_ext_task_pct": 25.0,
        "max_unobserved_cpu_busy_pct": 0.0,
        "max_smt_peer_busy_pct": 0.0,
        "zero_tick_sample": False,
        "affinity_mask_mismatch": False,
        "affinity_unobserved": False,
        "monitor_error": None,
        "external_culprits": {"cc1plus": 25},
        "contaminated": True,
    }
    req_calls_0 = [0]
    def _req_fail() -> Dict[str, Any]:
        req_calls_0[0] += 1
        return {"passed": False}

    _, logs0, _, r_fail0, post_fail0 = run_case_with_retries(
        case=dummy_case,
        cpus=[16],
        cmd=["bench_ab"],
        max_retries=0,
        contamination_max_pct=5.0,
        has_more_cases=True,
        read_avail_gib_fn=lambda: 100.0,
        run_cmd_fn=lambda _c, _p, _m: dict(contam_res),
        requalify_fn=_req_fail,
    )
    assert (
        len(logs0) == 1
        and req_calls_0[0] == 1
        and not r_fail0
        and post_fail0
        and logs0[0]["procstat_single_core_bound_pct"] == 25.0
    )
    req_calls_1 = [0]
    def _req_pass() -> Dict[str, Any]:
        req_calls_1[0] += 1
        return {"passed": True}

    _, logs1, _, r_fail1, post_fail1 = run_case_with_retries(
        case=dummy_case,
        cpus=[16],
        cmd=["bench_ab"],
        max_retries=1,
        contamination_max_pct=5.0,
        has_more_cases=True,
        read_avail_gib_fn=lambda: 100.0,
        run_cmd_fn=lambda _c, _p, _m: dict(contam_res),
        requalify_fn=_req_pass,
    )
    assert len(logs1) == 2 and req_calls_1[0] == 2 and not r_fail1 and not post_fail1

    # Verify fail-closed CCD topology for mt_16t_2per_ccd ([PA-R1-P1-5])
    bad_topo = HostTopology(
        online_cpus=[0, 1, 2, 3],
        allowed_cpus=[0, 1, 2, 3],
        physical_cpus=[0, 1, 2, 3],
        smt_siblings_of_cpu0={0},
        ccds=[[0, 1, 2, 3]],
        mem_total_mib=1024.0,
        mem_available_mib=1024.0,
        cpu_model="synthetic",
    )
    try:
        resolve_affinity_cpus(bad_topo, "mt_16t_2per_ccd")
        raise AssertionError("expected ValueError on incompatible mt_16t_2per_ccd topology")
    except ValueError:
        pass

    # 2. Verify /proc/stat & loadavg & topology discovery
    jiff = read_system_cpu_jiffies()
    assert len(jiff) >= 1, "expected >= 1 cpu in /proc/stat"
    assert read_loadavg_1m() >= 0.0
    topo = discover_host_topology()
    assert len(topo.physical_cpus) >= 1
    assert len(topo.smt_siblings_map) >= len(topo.physical_cpus)
    aff_1t = resolve_affinity_cpus(topo, "1t_cpu16")
    aff_16 = resolve_affinity_cpus(topo, "mt_16t_2per_ccd")
    aff_63 = resolve_affinity_cpus(topo, "mt_no_cpu0")
    aff_64 = resolve_affinity_cpus(topo, "mt_64t_full")
    assert len(aff_1t) == 1
    if len(topo.physical_cpus) >= 64:
        assert aff_1t == [16]
        assert len(aff_16) == 16 and 0 not in aff_16 and 64 not in aff_16
        assert 0 not in aff_63 and 64 not in aff_63 and len(aff_63) == 63
        assert len(aff_64) == 64 and 0 in aff_64
        if len(topo.online_cpus) >= 128:
            mon16, peers16 = expand_with_smt_siblings([16], topo.smt_siblings_map)
            assert 16 in mon16 and len(peers16) >= 1 and 80 in peers16

    # 3. Verify all 3 bench_ab output parsers + pool_diag/pool_trace
    sample_std = (
        "bench_ab op=decode engine=GF256_LCH (Regime1_LCH_GF256) isa=AVX512_GFNI "
        "K=64 R=16 E=16 S=65536 T=63 rot=103 pat=shuffled ws=4194304 B plan_create_us=125.500 "
        "| median=88.1234 GB/s  p10=45.000 us  p50=47.595 us  p90=51.200 us  p95=52.100 us  p99=54.300 us\n"
        "  pool_diag: dispatches=18 wakeups=1116 futex=0 evictions=0 ccd0_team=0\n"
        "  pool_trace: active_t=63 caller_cpu=1 total_dispatch_ns=48100\n"
        "    rank=0 tid=1001 cpu=1 futex=0 wake_ns=0 start_ns=120 done_ns=45000 join_ns=48000\n"
        "    rank=1 tid=1002 cpu=2 futex=0 wake_ns=210 start_ns=640 done_ns=47200 join_ns=48050\n"
    )
    p_std = parse_bench_ab_output(sample_std)
    assert p_std["goodput_gbs"] == 88.1234 and p_std["p10_us"] == 45.0 and p_std["p90_us"] == 51.2
    assert p_std["plan_create_us"] == 125.5 and p_std["actual_threads"] == 63
    assert p_std["pattern"] == "shuffled"
    assert p_std["pool_diag"]["futex"] == 0
    assert p_std["pool_trace"]["summary"]["done_spread_ns"] == 2200

    # Verify absent pat= in RE_BENCH_STD does NOT invent "spread" (preserves case.pattern)
    sample_no_pat = (
        "bench_ab op=encode engine=DIRECT (Regime0DirectGF256) isa=AVX512_GFNI "
        "K=16 R=4 E=0 S=65536 T=1 ws=1024 B plan_create_us=12.000 "
        "| median=30.0000 GB/s  p10=33.000 us  p50=34.952 us  p90=36.000 us  p95=36.500 us  p99=37.000 us\n"
    )
    p_no_pat = parse_bench_ab_output(sample_no_pat)
    assert "pattern" not in p_no_pat and p_no_pat["goodput_gbs"] == 30.0

    sample_prep = (
        "bench_ab op=prepared_decode codec=Regime2B_TowerLCH32 isa=AVX512 "
        "K=65537 R=16 E=4 S=4096 T=8 ws=2097152 B prepare_us=312.250 "
        "| median=19.5000 GB/s  p10=13200.000 us  p50=13766.154 us  p90=14100.000 us  "
        "p95=14250.000 us  p99=14500.000 us\n"
    )
    p_prep = parse_bench_ab_output(sample_prep)
    assert p_prep["op"] == "prepared_decode" and p_prep["prepare_us"] == 312.25
    assert p_prep["plan_create_us"] is None

    # Verify strict missing_diag classification on pool_trace cases ([PA-R1-P1-6])
    diag_mt_case = BenchCase(
        case_id="pt_mt",
        group="pool_trace_64_16",
        label="pt_mt",
        binary_kind="diag",
        operation="decode",
        k=64,
        r=16,
        erasures=16,
        shard_bytes=65536,
        threads=16,
        affinity_policy="mt_16t_2per_ccd",
        pool_trace=True,
    )
    assert classify_case_status(diag_mt_case, 0, False, {"goodput_gbs": 50.0})[0] == "missing_diag"
    assert classify_case_status(
        diag_mt_case, 0, False, {"goodput_gbs": 50.0, "pool_diag": {"dispatches": 1}}
    )[0] == "missing_diag"
    assert classify_case_status(
        diag_mt_case,
        0,
        False,
        {
            "goodput_gbs": 50.0,
            "pool_diag": {"dispatches": 1},
            "pool_trace": {"active_t": 2, "ranks": [{"rank": 0}, {"rank": 1}]},
        },
    )[0] == "ok"
    # Duplicate or non-contiguous rank IDs must be rejected as missing_diag
    assert classify_case_status(
        diag_mt_case,
        0,
        False,
        {
            "goodput_gbs": 50.0,
            "pool_diag": {"dispatches": 1},
            "pool_trace": {"active_t": 2, "ranks": [{"rank": 0}, {"rank": 0}]},
        },
    )[0] == "missing_diag"
    assert classify_case_status(
        diag_mt_case,
        0,
        False,
        {
            "goodput_gbs": 50.0,
            "pool_diag": {"dispatches": 1},
            "pool_trace": {"active_t": 2, "ranks": [{"rank": 0}, {"rank": 2}]},
        },
    )[0] == "missing_diag"
    diag_1t_case = dataclasses.replace(
        diag_mt_case, case_id="pt_1t", threads=1, affinity_policy="1t_cpu16"
    )
    assert classify_case_status(
        diag_1t_case, 0, False, {"goodput_gbs": 12.0, "pool_diag": {"dispatches": 0}}
    ) == ("ok", "1T_inline_no_pool_dispatch")

    sample_spill = (
        "bench_ab op=encode engine=GF256_LCH (spill=aligned) isa=AVX512_GFNI "
        "K=200 R=50 S=1408 T=1 ws=18432 B "
        "| median=25.4321 GB/s  p10=10.800 us  p50=11.073 us  p90=11.400 us  p95=11.500 us  p99=11.900 us\n"
    )
    p_spill = parse_bench_ab_output(sample_spill)
    assert p_spill["engine_detail"] == "spill=aligned" and p_spill["goodput_gbs"] == 25.4321

    # 4. Verify Microscope-0 suite completeness (24 loss rows, 63T paired with every 64T, unique IDs)
    cases = build_microscope_cases(DEFAULT_GROUPS)
    ids = [c.case_id for c in cases]
    assert len(ids) == len(set(ids)), "duplicate case_id detected!"
    loss_rows_seen = {c.csv_ref_row for c in cases if c.group == "loss_rows_24"}
    assert len(loss_rows_seen) == 24, f"expected 24 loss rows, got {len(loss_rows_seen)}"
    assert len([c for c in cases if c.group == "loss_rows_24" and c.cache_mode == "cold"]) == 11 * 3 + 2
    assert len([c for c in cases if c.group == "loss_rows_24" and c.cache_mode == "warm"]) == 13 * 3

    # Verify every 64T case has a matching 63T sibling and every 16T case uses mt_16t_2per_ccd!
    for c in cases:
        if c.threads == 64:
            assert c.affinity_policy == "mt_64t_full", f"64T case must use mt_64t_full: {c.case_id}"
            sib_id = c.case_id.replace("_64T", "_63T")
            assert sib_id in ids, f"missing 63T sibling {sib_id} for {c.case_id}"
        if c.threads == 63:
            assert c.affinity_policy == "mt_no_cpu0", f"63T case must use mt_no_cpu0: {c.case_id}"
        if c.threads == 16:
            assert c.affinity_policy == "mt_16t_2per_ccd", (
                f"16T case must use mt_16t_2per_ccd: {c.case_id}"
            )

    # Verify all 7 mandatory groups are populated
    for grp in DEFAULT_GROUPS:
        assert any(c.group == grp for c in cases), f"empty default group: {grp}"

    # 5. Verify CSV writer schema round-trip in a temporary file (cleaned up immediately)
    with tempfile.TemporaryDirectory(prefix="cheetah_microscope_selftest_") as td:
        tmp_csv = pathlib.Path(td) / "test.csv"
        write_csv_report(
            tmp_csv,
            [{"case_id": "test_1", "group": "loss_rows_24", "status": "ok", "goodput_gbs": 42.0}],
        )
        lines = tmp_csv.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 2 and lines[0] == ",".join(CSV_COLUMNS)

    print(
        f"SELF_TEST PASS: {len(cases)} default Microscope-0 cases across {len(DEFAULT_GROUPS)} groups "
        f"(24 loss rows [11 cold, 13 warm], 100% 63T/64T paired, parsers & /proc monitors verified)."
    )
    return 0


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Mode-B Quiet Microscope Diagnostic Runner for catid/cheetah.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--build-dir",
        type=pathlib.Path,
        default=pathlib.Path("build"),
        help="Release build directory containing bench_ab (default: ./build)",
    )
    ap.add_argument(
        "--diag-build-dir",
        type=pathlib.Path,
        default=None,
        help="Optional -DCHEETAH_ENABLE_POOL_DIAG=ON build dir for pool_trace_64_16 "
        "(defaults to --build-dir)",
    )
    ap.add_argument(
        "--output-dir",
        type=pathlib.Path,
        default=pathlib.Path("results/microscope"),
        help="Directory for structured JSON and CSV reports",
    )
    ap.add_argument(
        "--tag",
        type=str,
        default="cycle0",
        help="Run label embedded in filenames and metadata (e.g. cycle0, checkpoint1, final)",
    )
    ap.add_argument(
        "--groups",
        type=str,
        default=",".join(DEFAULT_GROUPS),
        help="Comma-separated suite groups to run, or 'all' (default: "
        + ",".join(DEFAULT_GROUPS)
        + "; optional: "
        + ",".join(OPTIONAL_GROUPS)
        + ")",
    )
    ap.add_argument(
        "--loadavg-max",
        type=float,
        default=0.15,
        help="Maximum sustained 1-min /proc/loadavg required before Mode-B start (default: 0.15)",
    )
    ap.add_argument(
        "--quiet-seconds",
        type=int,
        default=30,
        help="Consecutive seconds below --loadavg-max with 0 external compute required (default: 30)",
    )
    ap.add_argument(
        "--preflight-timeout",
        type=int,
        default=300,
        help="Max seconds to wait for host quiet pre-flight before failing closed (default: 300)",
    )
    ap.add_argument(
        "--contamination-max-pct",
        type=float,
        default=5.0,
        help="Abort & re-run any sample with external core util > pct (default: 5.0)",
    )
    ap.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Max re-run attempts per contaminated sample (default: 3)",
    )
    ap.add_argument(
        "--reps-override",
        type=int,
        default=None,
        help="Optional override for bench_ab --repetitions across all cases",
    )
    ap.add_argument(
        "--iters-override",
        type=int,
        default=None,
        help="Optional override for bench_ab --iters-per-rep across all cases",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Print complete pinned execution plan & check parameters WITHOUT running timed benchmarks",
    )
    ap.add_argument(
        "--self-test",
        action="store_true",
        help="Run offline parser, topology, and schema self-tests (0 benchmarks executed)",
    )
    return ap.parse_args(argv)


def validate_args(args: argparse.Namespace) -> Optional[str]:
    if args.dry_run and args.self_test:
        return "--dry-run and --self-test are mutually exclusive"
    if not args.tag or not re.fullmatch(r"[A-Za-z0-9._-]+", args.tag):
        return f"invalid --tag '{args.tag}' (must match [A-Za-z0-9._-]+)"
    if not math.isfinite(args.loadavg_max) or not (0.0 < args.loadavg_max <= 0.15):
        return f"--loadavg-max must be finite and in (0.0, 0.15] (got {args.loadavg_max})"
    if args.quiet_seconds < 30:
        return f"--quiet-seconds must be >= 30 per Mode-B spec (got {args.quiet_seconds})"
    if args.preflight_timeout < args.quiet_seconds:
        return (
            f"--preflight-timeout ({args.preflight_timeout}) must be >= "
            f"--quiet-seconds ({args.quiet_seconds})"
        )
    if not math.isfinite(args.contamination_max_pct) or not (
        0.0 < args.contamination_max_pct <= 5.0
    ):
        return (
            f"--contamination-max-pct must be finite and in (0.0, 5.0] "
            f"(got {args.contamination_max_pct})"
        )
    if args.max_retries < 0:
        return f"--max-retries must be >= 0 (got {args.max_retries})"
    if args.reps_override is not None and not (1 <= args.reps_override <= 0xFFFFFFFF):
        return f"--reps-override must be in [1, 4294967295] (got {args.reps_override})"
    if args.iters_override is not None and not (1 <= args.iters_override <= 0xFFFFFFFF):
        return f"--iters-override must be in [1, 4294967295] (got {args.iters_override})"
    if args.groups.strip().lower() != "all":
        raw_groups = [g.strip() for g in args.groups.split(",") if g.strip()]
        if not raw_groups:
            return "--groups must select at least one suite group"
        if len(raw_groups) != len(set(raw_groups)):
            return f"duplicate entries in --groups: {args.groups}"
        bad = [g for g in raw_groups if g not in ALL_GROUPS]
        if bad:
            return f"unknown --groups entries: {', '.join(bad)} (valid: {', '.join(ALL_GROUPS)})"
    return None


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    err = validate_args(args)
    if err is not None:
        print(f"ERROR: {err}", file=sys.stderr)
        return 2
    if args.self_test:
        return run_self_test()

    if args.groups.strip().lower() == "all":
        selected_groups = list(ALL_GROUPS)
    else:
        selected_groups = [g.strip() for g in args.groups.split(",") if g.strip()]

    repo_root = pathlib.Path(__file__).resolve().parent.parent
    release_bin = (args.build_dir / "bench_ab").resolve()
    diag_bin = ((args.diag_build_dir or args.build_dir) / "bench_ab").resolve()

    topo = discover_host_topology()
    cases = build_microscope_cases(selected_groups)

    if args.dry_run:
        # Resolve affinity for EVERY planned case in --dry-run so incompatible
        # topologies fail closed here too (not only on the printed sample).
        resolved_all: Dict[str, List[int]] = {}
        for c in cases:
            try:
                resolved_all[c.case_id] = resolve_affinity_cpus(topo, c.affinity_policy)
            except ValueError as exc:
                print(f"ERROR: case {c.case_id}: {exc}", file=sys.stderr)
                return 2
        counts: Dict[str, int] = {}
        for c in cases:
            counts[c.group] = counts.get(c.group, 0) + 1
        print(f"=== Cheetah Mode-B Microscope Dry-Run (tag={args.tag}) ===")
        print(f"repo_head       : {git_head_sha(repo_root)}")
        print(f"host            : {socket.gethostname()} | {topo.cpu_model}")
        print(
            f"topology        : {len(topo.physical_cpus)} physical cores / "
            f"{len(topo.online_cpus)} online CPUs ({len(topo.allowed_cpus)} currently allowed) / "
            f"{len(topo.ccds)} CCDs (CPU0+SMT={sorted(topo.smt_siblings_of_cpu0)})"
        )
        print(
            f"memory          : {topo.mem_available_mib / 1024.0:.2f} GiB available / "
            f"{topo.mem_total_mib / 1024.0:.2f} GiB total"
        )
        print(
            f"quiet_gate      : loadavg_1m < {args.loadavg_max:.2f} sustained {args.quiet_seconds}s, "
            f"0 external compute, contamination <= {args.contamination_max_pct:.1f}% "
            f"(max_retries={args.max_retries})"
        )
        print(f"release_bin     : {release_bin} (exists={release_bin.exists()})")
        print(f"diag_bin        : {diag_bin} (exists={diag_bin.exists()})")
        print(f"total_cases     : {len(cases)} across {len(selected_groups)} groups")
        for g in selected_groups:
            print(f"  - {g:<20s}: {counts.get(g, 0):3d} cases")
        print("\nSample planned commands (first 2 per group):")
        shown: Dict[str, int] = {}
        for c in cases:
            n = shown.get(c.group, 0)
            if n >= 2:
                continue
            shown[c.group] = n + 1
            cpus = resolved_all[c.case_id]
            cmd = build_bench_command(c, release_bin, diag_bin, args.reps_override, args.iters_override)
            print(f"  [{c.case_id}] taskset -c {format_cpu_list(cpus)} {' '.join(cmd)}")
        print("\nDRY_RUN OK (0 benchmarks executed).")
        return 0

    # Live Mode-B execution checks
    if not release_bin.is_file():
        print(f"ERROR: release bench_ab not found at {release_bin}", file=sys.stderr)
        return 1
    if any(c.binary_kind == "diag" for c in cases) and not diag_bin.is_file():
        print(f"ERROR: diag bench_ab not found at {diag_bin}", file=sys.stderr)
        return 1

    # Fail closed if the caller shell is artificially pinned to a narrow CPU subset
    # that cannot satisfy the requested live Mode-B thread counts or CPU 16 pinning.
    if len(topo.allowed_cpus) < len(topo.online_cpus):
        print(
            f"ERROR: Mode-B microscope must be launched unpinned (current affinity has "
            f"{len(topo.allowed_cpus)}/{len(topo.online_cpus)} online CPUs: "
            f"{format_cpu_list(topo.allowed_cpus)}). Launch without outer taskset.",
            file=sys.stderr,
        )
        return 2
    for c in cases:
        try:
            req_cpus = resolve_affinity_cpus(topo, c.affinity_policy)
        except ValueError as exc:
            print(f"ERROR: case {c.case_id}: {exc}", file=sys.stderr)
            return 2
        if c.threads > 0 and len(req_cpus) < c.threads:
            print(
                f"ERROR: case {c.case_id} requires {c.threads} physical CPUs under "
                f"policy '{c.affinity_policy}', but host only exposes {len(req_cpus)}.",
                file=sys.stderr,
            )
            return 2

    runner_cpu = select_runner_helper_cpu(topo)
    print(
        f"[preflight] Waiting for quiet Mode-B window: 1-min loadavg < {args.loadavg_max:.2f} "
        f"for {args.quiet_seconds}s with 0 external compute (runner_cpu={runner_cpu})...",
        flush=True,
    )
    preflight = wait_for_quiet_host(
        target_cpus=topo.physical_cpus,
        loadavg_max=args.loadavg_max,
        quiet_seconds=args.quiet_seconds,
        timeout_seconds=args.preflight_timeout,
        smt_siblings_map=topo.smt_siblings_map,
        runner_cpu=runner_cpu,
    )
    if not preflight["passed"]:
        print(
            f"ERROR: Quiet pre-flight timed out after {preflight['wait_elapsed_s']}s "
            f"(loadavg={preflight['final_loadavg_1m']}, idle={preflight['final_idle_pct']}%, "
            f"min_cpu_idle={preflight['final_min_per_cpu_idle_pct']}%, "
            f"streak={preflight['quiet_seconds_achieved']}/{args.quiet_seconds}s).",
            file=sys.stderr,
        )
        return 1

    print(
        f"[preflight] PASS in {preflight['wait_elapsed_s']}s "
        f"(loadavg={preflight['final_loadavg_1m']}, idle={preflight['final_idle_pct']}%, "
        f"min_cpu_idle={preflight['final_min_per_cpu_idle_pct']}%).",
        flush=True,
    )

    records: List[Dict[str, Any]] = []
    any_failure = False
    abort_remaining_noisy = False

    def _read_avail_gib() -> float:
        _, avail_mib = read_meminfo_mib()
        return avail_mib / 1024.0

    def _run_cmd(cmd_args: List[str], pinned: List[int], max_pct: float) -> Dict[str, Any]:
        return run_monitored_command(
            cmd_args,
            pinned,
            max_pct,
            smt_siblings_map=topo.smt_siblings_map,
            runner_cpu=runner_cpu,
        )

    def _requalify() -> Dict[str, Any]:
        # Intra-run retry requalification ignores lagging 1-min loadavg EMA from our
        # own just-exited 16T/63T/64T benchmark while still requiring 10s of verified
        # instantaneous idle (>= 97% host, >= 95% per-core, 0 external compute).
        return wait_for_quiet_host(
            target_cpus=topo.physical_cpus,
            loadavg_max=args.loadavg_max,
            quiet_seconds=min(args.quiet_seconds, 10),
            timeout_seconds=args.preflight_timeout,
            smt_siblings_map=topo.smt_siblings_map,
            runner_cpu=runner_cpu,
            check_loadavg=False,
        )

    for idx, case in enumerate(cases, start=1):
        cpus = resolve_affinity_cpus(topo, case.affinity_policy)
        cmd = build_bench_command(
            case, release_bin, diag_bin, args.reps_override, args.iters_override
        )

        (
            final_run,
            attempt_logs,
            insufficient_ram_msg,
            retry_requalify_failed,
            post_case_requalify_failed,
        ) = run_case_with_retries(
            case=case,
            cpus=cpus,
            cmd=cmd,
            max_retries=args.max_retries,
            contamination_max_pct=args.contamination_max_pct,
            has_more_cases=(idx < len(cases)),
            read_avail_gib_fn=_read_avail_gib,
            run_cmd_fn=_run_cmd,
            requalify_fn=_requalify,
            log_fn=lambda msg: print(msg, flush=True),
        )
        if retry_requalify_failed or post_case_requalify_failed:
            abort_remaining_noisy = True

        retries = max(0, len(attempt_logs) - 1)
        if insufficient_ram_msg is not None and final_run is None:
            any_failure = True
            print(
                f"[{idx}/{len(cases)}] SKIP/FAIL {case.case_id}: {insufficient_ram_msg}",
                file=sys.stderr,
                flush=True,
            )
            records.append(
                {
                    "case_id": case.case_id,
                    "group": case.group,
                    "label": case.label,
                    "status": "insufficient_ram",
                    "csv_ref_row": case.csv_ref_row,
                    "cache_mode": case.cache_mode,
                    "operation": case.operation,
                    "k": case.k,
                    "r": case.r,
                    "erasures": case.erasures,
                    "shard_bytes": case.shard_bytes,
                    "requested_threads": case.threads,
                    "rotations": case.rotations,
                    "pattern": case.pattern,
                    "spill_mode": case.spill_mode,
                    "pinned_cpus": format_cpu_list(cpus),
                    "retries": retries,
                    "notes": insufficient_ram_msg,
                }
            )
            continue

        assert final_run is not None
        parsed = parse_bench_ab_output(final_run["stdout"]) if final_run["returncode"] == 0 else {}
        if insufficient_ram_msg is not None:
            status, diag_note = "insufficient_ram", insufficient_ram_msg
        elif retry_requalify_failed:
            status, diag_note = "host_noisy_aborted", "quiet requalification failed during retry"
        else:
            status, diag_note = classify_case_status(
                case, final_run["returncode"], final_run["contaminated"], parsed
            )
            if post_case_requalify_failed:
                extra = "post-case quiet requalification failed; aborting remaining cases"
                diag_note = f"{diag_note}; {extra}" if diag_note else extra
        if status != "ok":
            any_failure = True

        gbs = parsed.get("goodput_gbs")
        vs_prev = (
            round(gbs / case.prev_cheetah_gbs, 4)
            if (gbs is not None and case.prev_cheetah_gbs and case.prev_cheetah_gbs > 0.0)
            else None
        )
        vs_comp = (
            round(gbs / case.competitor_gbs, 4)
            if (gbs is not None and case.competitor_gbs and case.competitor_gbs > 0.0)
            else None
        )

        notes_str = case.notes if not diag_note else (f"{case.notes}; {diag_note}" if case.notes else diag_note)
        rec: Dict[str, Any] = {
            "case_id": case.case_id,
            "group": case.group,
            "label": case.label,
            "status": status,
            "csv_ref_row": case.csv_ref_row,
            "cache_mode": case.cache_mode,
            "operation": parsed.get("op", case.operation),
            "engine": parsed.get("engine", case.engine),
            "engine_detail": parsed.get("engine_detail", ""),
            "isa": parsed.get("isa", case.isa),
            "k": case.k,
            "r": case.r,
            "erasures": parsed.get("e", case.erasures),
            "shard_bytes": case.shard_bytes,
            "requested_threads": case.threads,
            "actual_threads": parsed.get("actual_threads"),
            "rotations": case.rotations,
            "pattern": parsed.get("pattern", case.pattern),
            "spill_mode": case.spill_mode,
            "pinned_cpus": final_run["pinned_cpus"],
            "observed_affinity": final_run["observed_affinity"],
            "observed_cpus": final_run["observed_cpus"],
            "affinity_violation_cpus": final_run["affinity_violation_cpus"],
            "affinity_mask_mismatch": final_run["affinity_mask_mismatch"],
            "ws_bytes": parsed.get("ws_bytes"),
            "plan_create_us": parsed.get("plan_create_us"),
            "prepare_us": parsed.get("prepare_us"),
            "goodput_gbs": gbs,
            "p10_us": parsed.get("p10_us"),
            "p50_us": parsed.get("p50_us"),
            "p90_us": parsed.get("p90_us"),
            "p95_us": parsed.get("p95_us"),
            "p99_us": parsed.get("p99_us"),
            "prev_cheetah_gbs": case.prev_cheetah_gbs,
            "vs_prev_cheetah_x": vs_prev,
            "competitor_gbs": case.competitor_gbs,
            "vs_competitor_x": vs_comp,
            "external_core_util_pct": final_run["external_core_util_pct"],
            "retries": retries,
            "peak_rss_kib": final_run["peak_rss_kib"],
            "wall_s": final_run["wall_s"],
            "cmdline": f"taskset -c {final_run['pinned_cpus']} {' '.join(cmd)}",
            "notes": notes_str,
            "monitor_attempts": attempt_logs,
        }
        if "pool_diag" in parsed:
            rec["pool_diag"] = parsed["pool_diag"]
        if "pool_trace" in parsed:
            rec["pool_trace"] = parsed["pool_trace"]
        if status != "ok":
            rec["stderr"] = final_run["stderr"][-1024:]

        records.append(rec)
        gbs_str = f"{gbs:.3f} GB/s" if gbs is not None else "N/A"
        print(
            f"[{idx}/{len(cases)}] {status:<18s} {case.case_id:<48s} "
            f"{gbs_str:>12s}  ext={final_run['external_core_util_pct']:.2f}%",
            flush=True,
        )
        if abort_remaining_noisy:
            print(
                "ERROR: Host quiet requalification failed; aborting remaining microscope cases.",
                file=sys.stderr,
                flush=True,
            )
            break

    # Compute paired 200+50 aligned vs cauchy8x1 speedup summary
    spill_pairs: List[Dict[str, Any]] = []
    by_id = {r["case_id"]: r for r in records}
    for r in records:
        if r["group"] == "spill_200_50_ab" and r["spill_mode"] == "aligned" and r["status"] == "ok":
            alt_id = r["case_id"][: -len("_aligned")] + "_cauchy8x1"
            alt = by_id.get(alt_id)
            if alt and alt["status"] == "ok" and alt["goodput_gbs"] and r["goodput_gbs"]:
                spill_pairs.append(
                    {
                        "aligned_id": r["case_id"],
                        "cauchy8x1_id": alt_id,
                        "aligned_gbs": r["goodput_gbs"],
                        "cauchy8x1_gbs": alt["goodput_gbs"],
                        "aligned_vs_cauchy8x1_x": round(r["goodput_gbs"] / alt["goodput_gbs"], 4),
                    }
                )

    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M%SZ")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / f"cheetah_microscope_{args.tag}_{ts}.json"
    csv_path = args.output_dir / f"cheetah_microscope_{args.tag}_{ts}.csv"

    write_csv_report(csv_path, records)
    csv_sha256 = hashlib.sha256(csv_path.read_bytes()).hexdigest()

    report = {
        "schema_version": 1,
        "tag": args.tag,
        "timestamp_utc": ts,
        "git_head": git_head_sha(repo_root),
        "csv_file": csv_path.name,
        "csv_sha256": csv_sha256,
        "host": {
            "hostname": socket.gethostname(),
            "cpu_model": topo.cpu_model,
            "physical_cpus": format_cpu_list(topo.physical_cpus),
            "online_cpus": format_cpu_list(topo.online_cpus),
            "allowed_cpus": format_cpu_list(topo.allowed_cpus),
            "ccd_count": len(topo.ccds),
            "cpu0_smt_siblings": sorted(topo.smt_siblings_of_cpu0),
            "mem_total_mib": round(topo.mem_total_mib, 2),
            "mem_available_mib": round(topo.mem_available_mib, 2),
        },
        "config": {
            "build_dir": str(args.build_dir.resolve()),
            "diag_build_dir": str((args.diag_build_dir or args.build_dir).resolve()),
            "groups": selected_groups,
            "loadavg_max": args.loadavg_max,
            "quiet_seconds": args.quiet_seconds,
            "contamination_max_pct": args.contamination_max_pct,
            "max_retries": args.max_retries,
        },
        "preflight": preflight,
        "summary": {
            "total_cases": len(records),
            "ok_cases": sum(1 for r in records if r["status"] == "ok"),
            "failed_cases": sum(1 for r in records if r["status"] != "ok"),
            "spill_200_50_ab_pairs": spill_pairs,
        },
        "records": records,
    }

    json_path.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"\nWrote JSON: {json_path}")
    print(f"Wrote CSV : {csv_path} (sha256={csv_sha256})")
    return 1 if any_failure else 0


if __name__ == "__main__":
    raise SystemExit(main())
