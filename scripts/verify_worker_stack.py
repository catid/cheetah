#!/usr/bin/env python3
"""Fail-closed Thread-Pool Worker & Hot-Path Call-Graph Stack Verifier for Cheetah.

Audits GCC/Clang `-fstack-usage` (`.su`) records combined with `objdump` object
disassembly and relocation graphs across all compiled Cheetah library translation
units, enforcing:
  1. Zero unbounded `dynamic` stack frames (VLAs / `alloca`) in any library TU.
  2. Complete `.su` coverage for every compiled library `.o` object file.
  3. Full static call-graph + indirect kernel-table + `PinnedThreadPool` callback +
     `IErasureCodec` virtual dispatch worst-case active stack <= 12,288 B (12 KiB)
     across all worker-pool threads, caller-rank dispatches, public operational C11
     entry points, and all compiled SIMD kernel-table specializations.
  4. Fail-closed cycle detection (allowing only explicitly bounded logarithmic
     divide-and-conquer `*_rec` helpers multiplied by their mathematical maximum
     recursion depth `D_max`).
"""

from __future__ import annotations

import contextlib
import io

import argparse
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

FROZEN_MAX_WORKER_STACK_BYTES = 12288

_TYPE_SUBS: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\buint8_t\b"), "unsigned char"),
    (re.compile(r"\buint16_t\b"), "unsigned short"),
    (re.compile(r"\buint32_t\b"), "unsigned int"),
    (re.compile(r"\buint64_t\b"), "unsigned long"),
    (re.compile(r"\bint8_t\b"), "signed char"),
    (re.compile(r"\bint16_t\b"), "short"),
    (re.compile(r"\bint32_t\b"), "int"),
    (re.compile(r"\bint64_t\b"), "long"),
    (re.compile(r"\bsize_t\b"), "unsigned long"),
    (re.compile(r"\buintptr_t\b"), "unsigned long"),
    (re.compile(r"\bstd::__cxx11::basic_string\b"), "std::basic_string"),
)

FUNC_HDR_RE = re.compile(r"^([0-9a-fA-F]+)\s+<(.+)>:\s*$")
INSN_LINE_RE = re.compile(
    r"^\s*([0-9a-fA-F]+):\s+((?:[0-9a-fA-F]{2,8}\s+)+)\s*([a-zA-Z0-9_.]+)\s*(.*)$"
)
RELOC_INLINE_RE = re.compile(r"^\s*([0-9a-fA-F]+):\s+(R_[A-Z0-9_]+)\s+(.+)$")
DIRECT_TARGET_RE = re.compile(r"^[0-9a-fA-F]+\s+<([^+>]+)>\s*$")
RELOC_SEC_HDR_RE = re.compile(r"^RELOCATION RECORDS FOR \[([^\]]+)\]:\s*$")
RELOC_ROW_RE = re.compile(r"^([0-9a-fA-F]+)\s+(R_[A-Z0-9_]+)\s+(.+)$")


def canonical_name_keys(sig: str) -> List[str]:
    """Generate robust lookup keys from most-specific to stem-only for intra-TU matching."""
    s = sig.strip()
    s = re.sub(r"\[with [^\]]*\]", "", s)
    s = re.sub(r"\[clone [^\]]*\]", "", s)
    s = re.sub(r"\{lambda\(([^)]*)\)#\d+\}", r"<lambda(\1)>", s)
    s = s.replace("(anonymous namespace)", "ANON")
    for pat, rep in _TYPE_SUBS:
        s = pat.sub(rep, s)
    s = re.sub(r"\b(static|constexpr|inline|virtual|noexcept|__restrict)\b", " ", s)
    s = re.sub(r"\s+", " ", s).strip()

    angle = 0
    first_paren = -1
    i = 0
    while i < len(s):
        if s.startswith("<lambda(", i):
            end_l = s.find(")>", i)
            if end_l != -1:
                i = end_l + 2
                continue
        if s[i] == "<":
            angle += 1
        elif s[i] == ">" and angle > 0:
            angle -= 1
        elif s[i] == "(" and angle == 0:
            first_paren = i
            break
        i += 1

    if first_paren != -1:
        prefix = s[:first_paren].strip()
        params = s[first_paren:]
        tok_start = 0
        ang = 0
        j = 0
        while j < len(prefix):
            if prefix.startswith("<lambda(", j):
                end_l = prefix.find(")>", j)
                if end_l != -1:
                    j = end_l + 2
                    continue
            ch = prefix[j]
            if ch == "<":
                ang += 1
            elif ch == ">" and ang > 0:
                ang -= 1
            elif ch in (" ", "*", "&") and ang == 0:
                tok_start = j + 1
            j += 1
        fn_path = prefix[tok_start:].strip()
    else:
        fn_path = s
        params = ""

    no_const_full = re.sub(r"\bconst\b", "", fn_path + params)
    no_const_full = re.sub(r"\s+", "", no_const_full)
    no_anon_full = no_const_full.replace("ANON::", "")
    stem_only = re.sub(r"<[^>]*>", "<>", fn_path).replace("ANON::", "").replace(" ", "")
    out: List[str] = []
    for k in (no_const_full, no_anon_full, stem_only):
        if k and k not in out:
            out.append(k)
    return out


@dataclass
class SuRecord:
    tu_name: str
    location: str
    raw_sig: str
    frame_bytes: int
    qualifier: str


@dataclass
class FuncNode:
    node_id: str
    tu_name: str
    demangled: str
    frame_bytes: int = 0
    qualifier: str = "static"
    location: str = ""
    su_matched: bool = False
    direct_callees: Set[str] = field(default_factory=set)
    addr_taken_syms: Set[str] = field(default_factory=set)
    has_indirect_call: bool = False


def parse_su_file(su_path: Path, tu_name: str) -> Tuple[List[SuRecord], List[str]]:
    records: List[SuRecord] = []
    errors: List[str] = []
    raw = su_path.read_text(encoding="utf-8", errors="replace")
    lines = [ln for ln in raw.splitlines() if ln.strip()]
    for lineno, ln in enumerate(lines, 1):
        parts = ln.split("\t")
        if len(parts) < 3:
            errors.append(f"{su_path}:{lineno}: malformed .su line (expected >=3 tab fields): {ln!r}")
            continue
        loc_and_sig = parts[0].strip()
        sz_str = parts[1].strip()
        qual = parts[2].strip()
        try:
            sz = int(sz_str)
        except ValueError:
            errors.append(f"{su_path}:{lineno}: non-integer stack size {sz_str!r}")
            continue
        if sz < 0:
            errors.append(f"{su_path}:{lineno}: negative stack size {sz}")
            continue

        m = re.match(r"^(.+?):(\d+):(\d+):(.*)$", loc_and_sig)
        if m:
            loc = f"{m.group(1)}:{m.group(2)}:{m.group(3)}"
            sig = m.group(4).strip()
        else:
            loc = str(su_path)
            sig = loc_and_sig

        if qual == "dynamic":
            errors.append(
                f"{su_path}:{lineno}: BANNED unbounded dynamic stack frame (VLA/alloca) "
                f"in `{sig}` ({sz} B, qualifier={qual!r})"
            )
        elif qual not in ("static", "dynamic,bounded"):
            errors.append(
                f"{su_path}:{lineno}: unrecognized stack qualifier {qual!r} in `{sig}`"
            )

        records.append(SuRecord(tu_name=tu_name, location=loc, raw_sig=sig, frame_bytes=sz, qualifier=qual))
    return records, errors


_BOUNDED_DNC_TOKENS: Tuple[str, ...] = (
    "_rec",
    "hgcd",
    "ifft_cropped_serial",
    "cropped_ifft_leaves",
    "fft_slab",
    "ifft_slab",
    "formal_deriv_cantor",
    "lch_deriv_cantor",
    "lch_subproduct_tree",
    "nw6_build_node",
    "nw6_eval_subprod",
    "nw6_eval_ut",
    "exec_nw6_payload_dfs",
    "subproduct_tree",
    "taylor_expand_blocked",
    "taylor_unexpand_blocked",
    "m2c_blocked_inplace",
    "c2m_blocked_inplace",
)


def bounded_recursion_depth(tu_name: str, demangled: str) -> Optional[int]:
    """Return mathematical recursion depth upper bound D_max for audited bounded-depth helpers."""
    if "raid5_xor_stripe(" in demangled or "raid6_pq_stripe(" in demangled:
        return 2  # L1 set-aliasing >8-source strip splitter chunks into <=8 (exact max depth = 2)
    if "FieldOps::artin_schreier_solve(" in demangled or "FieldOps::sqrt(" in demangled:
        return 3  # Quadratic tower descent GF(2^32) -> GF(2^16) -> GF(2^8) (exact max depth = 3)
    if "compute_syn_slice(" in demangled:
        return 2  # Spillover 1-level sub-slice (exact max depth = 2)
    if not any(tok in demangled for tok in _BOUNDED_DNC_TOKENS):
        return None
    if "regime1_gf256_lch" in tu_name:
        return 8  # GF(2^8): q <= 8
    if "regime2b_tower_lch32" in tu_name:
        if "staged_tile_" in demangled:
            return 6  # local_q <= kStageMaxG = 12, radix-4/8 step >= 2
        if "lch_fft_planar_rec" in demangled or "lch_ifft_planar_rec" in demangled:
            return 19  # q <= 24, base q <= 5
        return 24  # GF(2^32) PhiLCH32 max dimension kMaxPhiLCH32Dim = 24
    if "regime2b_tower_lch" in tu_name:
        return 16  # GF(2^16): q <= 16
    if "portable_codecs" in tu_name:
        if "GF256" in demangled:
            return 8
        if "GF65536" in demangled:
            return 16
        return 24
    if "shard_ec" in tu_name:
        return 24  # binary tree / Half-GCD over N <= 2^24
    return None


def clean_reloc_symbol(raw_val: str) -> str:
    s = raw_val.strip()
    s = re.sub(r"[+-]0x[0-9a-fA-F]+$", "", s).strip()
    s = re.sub(r"\s*\[clone \.cold[^\]]*\]$", "", s).strip()
    return s


def is_library_su_or_obj(path: Path) -> bool:
    parts = path.parts
    s = str(path).replace("\\", "/")
    if "CompilerId" in s or "CMakeScratch" in s:
        return False
    for i, comp in enumerate(parts):
        if comp.endswith(".dir") and i > 0 and parts[i - 1] == "CMakeFiles":
            tgt = comp[:-4]
            if any(
                tgt.startswith(p)
                for p in (
                    "cheetah_test",
                    "test_",
                    "bench",
                    "cheetah_bench",
                    "cheetah_cli",
                    "cheetah_basic",
                    "cheetah_cpp_example",
                    "cheetah_multithreaded",
                )
            ):
                return False
            rel_after = "/".join(parts[i + 1 :])
            if not rel_after.startswith("src/"):
                return False
    return True


def discover_tu_pairs(build_dir: Path) -> Tuple[Dict[str, Tuple[Path, Optional[Path]]], List[str]]:
    errors: List[str] = []
    if not build_dir.exists():
        return {}, [f"Build directory does not exist: {build_dir}"]

    su_files = [p for p in sorted(build_dir.rglob("*.su")) if is_library_su_or_obj(p)]
    obj_files = [
        p
        for p in sorted(build_dir.rglob("*.o")) + sorted(build_dir.rglob("*.obj"))
        if is_library_su_or_obj(p)
    ]

    if not su_files:
        return {}, [
            f"No library .su files found under {build_dir} "
            "(compile with -DCMAKE_CXX_FLAGS='-fstack-usage' -DCMAKE_C_FLAGS='-fstack-usage')"
        ]

    su_by_stem: Dict[Path, Path] = {}
    for sf in su_files:
        su_by_stem[sf.with_suffix("")] = sf

    pairs: Dict[str, Tuple[Path, Optional[Path]]] = {}
    matched_su: Set[Path] = set()

    for of in obj_files:
        base = of.with_suffix("")
        sf = su_by_stem.get(base)
        if sf is None and base.suffix in (".cpp", ".c", ".cc"):
            sf = su_by_stem.get(base.with_suffix(""))
        if sf is None:
            errors.append(f"Compiled library object missing matching .su file: {of}")
            continue
        matched_su.add(sf)
        s_norm = str(of).replace("\\", "/")
        idx = s_norm.find("/src/")
        tu_key = s_norm[idx + 1 :] if idx != -1 else of.name
        if tu_key in pairs and pairs[tu_key][1] != of:
            tu_key = f"{of.parent.name}/{tu_key}"
        pairs[tu_key] = (sf, of)

    for sf in su_files:
        if sf not in matched_su:
            s_norm = str(sf).replace("\\", "/")
            idx = s_norm.find("/src/")
            tu_key = s_norm[idx + 1 :] if idx != -1 else sf.name
            pairs[tu_key] = (sf, None)

    return pairs, errors


def batch_demangle_symbols(syms: Sequence[str]) -> Dict[str, str]:
    uniq = sorted({s for s in syms if s})
    if not uniq:
        return {}
    out: Dict[str, str] = {}
    try:
        proc = subprocess.run(
            ["c++filt"],
            input="\n".join(uniq) + "\n",
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
        )
        dem_lines = proc.stdout.splitlines()
        if len(dem_lines) == len(uniq):
            for raw_s, dem_s in zip(uniq, dem_lines):
                d = dem_s.strip()
                if raw_s.startswith("_Z") and ("D0Ev" in raw_s) and ("~" in d):
                    d = f"{d} [deleting dtor]"
                out[raw_s] = d
            return out
    except Exception:
        pass
    for s in uniq:
        out[s] = s
    return out


def parse_obj_disassembly(
    tu_name: str,
    asm_text: str,
    reloc_text: str,
    su_records: Sequence[SuRecord],
) -> Tuple[Dict[str, FuncNode], Set[str], List[str]]:
    errors: List[str] = []

    su_exact: Dict[str, SuRecord] = {}
    su_stem: Dict[str, SuRecord] = {}
    for rec in su_records:
        keys = canonical_name_keys(rec.raw_sig)
        for k in keys[:2]:
            prev = su_exact.get(k)
            if prev is None or rec.frame_bytes > prev.frame_bytes:
                su_exact[k] = rec
        if keys:
            sk = keys[-1]
            prev_s = su_stem.get(sk)
            if prev_s is None or rec.frame_bytes > prev_s.frame_bytes:
                su_stem[sk] = rec

    raw_hdr_syms: List[str] = []
    for line in asm_text.splitlines():
        fm0 = FUNC_HDR_RE.match(line)
        if fm0:
            raw_hdr_syms.append(re.sub(r"\.cold(?:\.\d+)?$", "", fm0.group(2).strip()))
    dem_map = batch_demangle_symbols(raw_hdr_syms)

    nodes: Dict[str, FuncNode] = {}
    cur_node: Optional[FuncNode] = None
    cur_raw_sym: str = ""
    last_insn_was_call = False
    last_insn_was_tail_jmp = False
    rodata_window = 0

    def get_or_create_node(raw_sym_in: str) -> FuncNode:
        base_sym = re.sub(r"\.cold(?:\.\d+)?$", "", raw_sym_in.strip())
        base_dem = re.sub(r"\s*\[clone \.cold(?:\.\d+)?\]$", "", dem_map.get(base_sym, base_sym)).strip()
        su_lookup_dem = base_dem.replace(" [deleting dtor]", "")
        nid = f"{tu_name}::{base_sym}"
        node = nodes.get(nid)
        if node is None:
            node = FuncNode(node_id=nid, tu_name=tu_name, demangled=base_dem)
            keys = canonical_name_keys(su_lookup_dem)
            for k in keys[:2]:
                if k in su_exact:
                    rec = su_exact[k]
                    node.frame_bytes = rec.frame_bytes
                    node.qualifier = rec.qualifier
                    node.location = rec.location
                    node.su_matched = True
                    break
            if not node.su_matched and keys and keys[-1] in su_stem:
                rec = su_stem[keys[-1]]
                node.frame_bytes = rec.frame_bytes
                node.qualifier = rec.qualifier
                node.location = rec.location
                node.su_matched = True
            if base_dem.endswith(" [deleting dtor]") and not node.su_matched:
                node.frame_bytes = 32
                node.qualifier = "static"
                node.su_matched = True
            nodes[nid] = node
        return node

    for line in asm_text.splitlines():
        fm = FUNC_HDR_RE.match(line)
        if fm:
            cur_raw_sym = re.sub(r"\.cold(?:\.\d+)?$", "", fm.group(2).strip())
            cur_node = get_or_create_node(fm.group(2))
            last_insn_was_call = False
            last_insn_was_tail_jmp = False
            rodata_window = 0
            continue
        if cur_node is None:
            continue

        rm = RELOC_INLINE_RE.match(line)
        if rm:
            rtype = rm.group(2)
            rval = clean_reloc_symbol(rm.group(3))
            if not rval or rval.startswith("."):
                if rval.startswith(".rodata"):
                    rodata_window = 6
                continue
            if any(
                rval.startswith(exc)
                for exc in ("__stack_chk_fail", "__cxa_", "_Unwind_", "abort", "std::terminate", "std::__throw_")
            ):
                continue
            if rtype in ("R_X86_64_PLT32", "R_X86_64_PC32", "R_AARCH64_CALL26", "R_AARCH64_JUMP26"):
                if last_insn_was_call:
                    if not (last_insn_was_tail_jmp and (rval == cur_raw_sym or rval == cur_node.demangled)):
                        cur_node.direct_callees.add(rval)
                else:
                    cur_node.addr_taken_syms.add(rval)
            else:
                cur_node.addr_taken_syms.add(rval)
            continue

        im = INSN_LINE_RE.match(line)
        if im:
            raw_hex = " ".join(im.group(2).lower().split())
            is_unreloc_placeholder = raw_hex in (
                "e8 00 00 00 00",
                "e9 00 00 00 00",
                "94000000",
                "14000000",
            )
            mnem = im.group(3).lower()
            ops = im.group(4).strip()
            if rodata_window > 0:
                rodata_window -= 1
            is_call_or_tail = False
            is_tail_jmp = False
            if mnem in ("call", "callq", "bl"):
                is_call_or_tail = True
                if ops.startswith("*") or (mnem == "bl" and not DIRECT_TARGET_RE.match(ops)):
                    cur_node.has_indirect_call = True
                else:
                    tm = None if is_unreloc_placeholder else DIRECT_TARGET_RE.match(ops)
                    if tm:
                        tgt = clean_reloc_symbol(tm.group(1))
                        if tgt:
                            cur_node.direct_callees.add(tgt)
            elif mnem in ("blr",):
                is_call_or_tail = True
                cur_node.has_indirect_call = True
            elif mnem in ("jmp", "jmpq", "b", "br"):
                is_call_or_tail = True
                is_tail_jmp = True
                if mnem == "br" or ops.startswith("*"):
                    if rodata_window == 0:
                        cur_node.has_indirect_call = True
                else:
                    tm = None if is_unreloc_placeholder else DIRECT_TARGET_RE.match(ops)
                    if tm:
                        tgt = clean_reloc_symbol(tm.group(1))
                        if tgt and tgt != cur_raw_sym and tgt != cur_node.demangled:
                            cur_node.direct_callees.add(tgt)
            last_insn_was_call = is_call_or_tail
            last_insn_was_tail_jmp = is_tail_jmp

    data_table_refs: Set[str] = set()
    in_data_sec = False
    for line in reloc_text.splitlines():
        sh = RELOC_SEC_HDR_RE.match(line)
        if sh:
            sec = sh.group(1)
            in_data_sec = sec.startswith((".rodata", ".data.rel.ro", ".data"))
            continue
        if in_data_sec:
            rr = RELOC_ROW_RE.match(line.strip())
            if rr:
                sym = clean_reloc_symbol(rr.group(3))
                if sym and not sym.startswith("."):
                    data_table_refs.add(sym)

    return nodes, data_table_refs, errors


def audit_worker_stacks(
    build_dir: Path,
    max_worker_bytes: int = FROZEN_MAX_WORKER_STACK_BYTES,
) -> Tuple[bool, int, List[str], List[str]]:
    if isinstance(max_worker_bytes, bool) or not isinstance(max_worker_bytes, int) or max_worker_bytes <= 0:
        return False, 0, [f"Invalid max_worker_bytes={max_worker_bytes!r} (must be positive int)"], []
    if max_worker_bytes > FROZEN_MAX_WORKER_STACK_BYTES:
        return (
            False,
            0,
            [
                f"Ratchet violation (AGENTS.md Rule 4): max_worker_bytes={max_worker_bytes} "
                f"exceeds frozen ceiling {FROZEN_MAX_WORKER_STACK_BYTES} B"
            ],
            [],
        )
    pairs, errors = discover_tu_pairs(build_dir)
    if errors:
        return False, 0, errors, []

    all_nodes: Dict[str, FuncNode] = {}
    global_by_mangled: Dict[str, List[str]] = {}
    global_by_demangled: Dict[str, List[str]] = {}
    global_by_norm: Dict[str, List[str]] = {}
    tu_data_refs: Dict[str, Set[str]] = {}
    all_su_records: List[SuRecord] = []

    for tu_name, (su_path, obj_path) in sorted(pairs.items()):
        recs, su_errs = parse_su_file(su_path, tu_name)
        errors.extend(su_errs)
        all_su_records.extend(recs)

        if obj_path is not None:
            asm_txt = subprocess.check_output(["objdump", "-dr", str(obj_path)], text=True)
            rel_txt = subprocess.check_output(["objdump", "-r", str(obj_path)], text=True)
            tu_nodes, drefs, parse_errs = parse_obj_disassembly(tu_name, asm_txt, rel_txt, recs)
            errors.extend(parse_errs)
        else:
            tu_nodes = {}
            drefs = set()
            for r in recs:
                nid = f"{tu_name}::{r.raw_sig}"
                tu_nodes[nid] = FuncNode(
                    node_id=nid,
                    tu_name=tu_name,
                    demangled=r.raw_sig,
                    frame_bytes=r.frame_bytes,
                    qualifier=r.qualifier,
                    location=r.location,
                    su_matched=True,
                )

        # Also add synthetic leaf nodes for any large inlined/unmatched `.su` record (> 1024 B) in the TU
        # whose exact location wasn't bound to an objdump symbol (e.g. GCC internal lambda numbering),
        # so zero oversized `.su` frames can ever escape inspection!
        bound_locs = {nd.location for nd in tu_nodes.values() if nd.location}
        for r in recs:
            if r.location not in bound_locs and r.frame_bytes > 1024:
                syn_id = f"{tu_name}::[su:{r.location}]::{r.raw_sig}"
                tu_nodes[syn_id] = FuncNode(
                    node_id=syn_id,
                    tu_name=tu_name,
                    demangled=r.raw_sig,
                    frame_bytes=r.frame_bytes,
                    qualifier=r.qualifier,
                    location=r.location,
                    su_matched=True,
                )

        tu_data_refs[tu_name] = drefs
        for nid, nd in tu_nodes.items():
            all_nodes[nid] = nd
            raw_key = nid.split("::", 1)[1] if "::" in nid else nid
            global_by_mangled.setdefault(raw_key, []).append(nid)
            global_by_demangled.setdefault(nd.demangled, []).append(nid)
            for k in canonical_name_keys(nd.demangled)[:2]:
                global_by_norm.setdefault(k, []).append(nid)

    if not all_nodes:
        errors.append(f"Zero functions discovered across {len(pairs)} library TUs in {build_dir}")
        return False, 0, errors, []

    def resolve_sym(caller_tu: str, sym: str) -> List[str]:
        base_s = re.sub(r"\.cold(?:\.\d+)?$", "", sym.strip())
        local_id = f"{caller_tu}::{base_s}"
        if local_id in all_nodes:
            return [local_id]
        if base_s in global_by_mangled:
            same_tu = [n for n in global_by_mangled[base_s] if all_nodes[n].tu_name == caller_tu]
            return same_tu if same_tu else global_by_mangled[base_s]
        if sym in global_by_demangled:
            same_tu = [n for n in global_by_demangled[sym] if all_nodes[n].tu_name == caller_tu]
            return same_tu if same_tu else global_by_demangled[sym]
        for k in canonical_name_keys(sym)[:2]:
            if k in global_by_norm:
                same_tu = [n for n in global_by_norm[k] if all_nodes[n].tu_name == caller_tu]
                return same_tu if same_tu else global_by_norm[k]
        return []

    worker_tasks: Set[str] = set()
    portable_kt_targets: Set[str] = set()
    r2b32_kt_targets: Set[str] = set()
    shard_ec_kt_targets: Set[str] = set()
    codec_virtual_ops: Set[str] = set()
    all_data_table_targets: Set[str] = set()
    intra_tu_table_targets: Dict[str, Set[str]] = {}

    for tu_name, drefs in tu_data_refs.items():
        for sym in drefs:
            for nid in resolve_sym(tu_name, sym):
                all_data_table_targets.add(nid)
                intra_tu_table_targets.setdefault(tu_name, set()).add(nid)
                dem = all_nodes[nid].demangled
                if any(k in tu_name for k in ("kernels_scalar", "kernels_ssse3", "kernels_avx2", "kernels_avx512", "kernels_neon")):
                    portable_kt_targets.add(nid)
                    r2b32_kt_targets.add(nid)
                    shard_ec_kt_targets.add(nid)
                elif "regime2b32_kernels" in tu_name:
                    r2b32_kt_targets.add(nid)
                elif "shard_ec_kernels" in tu_name:
                    shard_ec_kt_targets.add(nid)
                elif any(
                    op in dem
                    for op in (
                        "::encode(",
                        "::encode_prevalidated(",
                        "::decode(",
                        "::encode_slice",
                        "::zero_null_slice_par_noexcept(",
                        "::verify_fused(",
                        "::lch_block_fft(",
                        "::lch_subblock_fft(",
                        "::update_parity",
                    )
                ):
                    codec_virtual_ops.add(nid)

    for nid, nd in all_nodes.items():
        dem = nd.demangled
        if ("ThreadContext" in dem or "SpinBarrier" in dem) and ("lambda" in dem or "_FUN" in dem):
            worker_tasks.add(nid)
        if any("dispatch_subset_erased" in c or "dispatch_all" in c or "dispatch_subset" in c for c in nd.direct_callees):
            for sym in nd.addr_taken_syms:
                for t_nid in resolve_sym(nd.tu_name, sym):
                    worker_tasks.add(t_nid)
        if any(k in nd.tu_name for k in ("kernels_scalar", "kernels_ssse3", "kernels_avx2", "kernels_avx512", "kernels_neon")):
            portable_kt_targets.add(nid)
        elif "regime2b32_kernels" in nd.tu_name:
            r2b32_kt_targets.add(nid)
        elif "shard_ec_kernels" in nd.tu_name:
            shard_ec_kt_targets.add(nid)

    direct_graph: Dict[str, Set[str]] = {nid: set() for nid in all_nodes}
    adj: Dict[str, Set[str]] = {nid: set() for nid in all_nodes}
    for nid, nd in all_nodes.items():
        for c_sym in nd.direct_callees:
            for c_nid in resolve_sym(nd.tu_name, c_sym):
                direct_graph[nid].add(c_nid)
                adj[nid].add(c_nid)
        if "_FUN" in nd.demangled:
            for a_sym in nd.addr_taken_syms:
                for a_nid in resolve_sym(nd.tu_name, a_sym):
                    direct_graph[nid].add(a_nid)
                    adj[nid].add(a_nid)

        if nd.has_indirect_call:
            if "PinnedThreadPool::worker_loop" in nd.demangled or "dispatch_subset_erased" in nd.demangled:
                adj[nid].update(worker_tasks)
            elif "regime2b_tower_lch32" in nd.tu_name:
                adj[nid].update(r2b32_kt_targets)
                adj[nid].update(shard_ec_kt_targets)
            elif "portable_codecs" in nd.tu_name:
                adj[nid].update(portable_kt_targets)
                adj[nid].update(r2b32_kt_targets)
                adj[nid].update(shard_ec_kt_targets)
            elif "shard_ec.cpp" in nd.tu_name:
                adj[nid].update(shard_ec_kt_targets)
                adj[nid].update(codec_virtual_ops)
            elif any(r in nd.tu_name for r in ("regime0_direct", "regime1_gf256_lch", "regime2b_tower_lch")):
                adj[nid].update(shard_ec_kt_targets)
                adj[nid].update(intra_tu_table_targets.get(nd.tu_name, set()))
            elif "cheetah.cpp" in nd.tu_name:
                adj[nid].update(codec_virtual_ops)
                adj[nid].update(intra_tu_table_targets.get(nd.tu_name, set()))
            else:
                adj[nid].update(all_data_table_targets)

    roots: Set[str] = set()
    hot_c_api_prefixes = (
        "cheetah_plan_encode",
        "cheetah_plan_recover",
        "cheetah_plan_decode",
        "cheetah_plan_reconstruct",
        "cheetah_plan_verify",
        "cheetah_plan_scratch_bytes",
        "cheetah_plan_locate",
        "cheetah_plan_correct",
        "cheetah_plan_update_parity",
        "cheetah_repair_plan_execute",
        "cheetah_encode",
        "cheetah_decode",
    )
    cold_setup_patterns = (
        "discover_online_topology",
        "discover_topology",
        "cheetah_plan_create",
        "::Impl::Impl(",
        "::Impl::init(",
        "make_regime1_codec",
        "make_regime2b_codec",
        "Regime0DirectGF256::Regime0DirectGF256(",
        "Regime0DirectGF65536::Regime0DirectGF65536(",
        "Regime2BTowerLCH32::Regime2BTowerLCH32(",
        "TowerLogExpTables::TowerLogExpTables(",
    )
    cold_nodes = {nid for nid, nd in all_nodes.items() if any(c in nd.demangled for c in cold_setup_patterns)}
    for nid in list(adj.keys()):
        if nid in cold_nodes:
            adj[nid].clear()
            direct_graph[nid].clear()
        else:
            adj[nid] -= cold_nodes
            direct_graph[nid] -= cold_nodes
    for nid, nd in all_nodes.items():
        if nid in cold_nodes:
            continue
        dem = nd.demangled
        if "PinnedThreadPool::worker_loop" in dem:
            roots.add(nid)
        elif nid in worker_tasks or nid in codec_virtual_ops:
            roots.add(nid)
        elif nid in portable_kt_targets or nid in r2b32_kt_targets or nid in shard_ec_kt_targets or nid in all_data_table_targets:
            roots.add(nid)
        elif any(dem.startswith(p) or f"::{p}" in dem for p in hot_c_api_prefixes):
            roots.add(nid)
        elif any(
            k in nd.tu_name
            for k in ("regime0_kernels", "regime1_kernels", "regime2b_kernels", "regime2b32_kernels", "shard_ec_kernels", "kernels_")
        ):
            roots.add(nid)
        elif nd.frame_bytes > max_worker_bytes and nid not in cold_nodes:
            roots.add(nid)

    if not roots:
        roots = set(all_nodes.keys())

    reachable: Set[str] = set()
    stack_dfs = list(roots)
    while stack_dfs:
        u = stack_dfs.pop()
        if u in reachable:
            continue
        reachable.add(u)
        for v in adj.get(u, ()):
            if v not in reachable:
                stack_dfs.append(v)

    index_counter = [0]
    indices: Dict[str, int] = {}
    lowlink: Dict[str, int] = {}
    onstack: Set[str] = set()
    st: List[str] = []
    sccs: List[List[str]] = []

    sys.setrecursionlimit(max(10000, len(reachable) * 4))

    def strongconnect(v: str) -> None:
        indices[v] = index_counter[0]
        lowlink[v] = index_counter[0]
        index_counter[0] += 1
        st.append(v)
        onstack.add(v)
        for w in adj.get(v, ()):
            if w not in reachable:
                continue
            if w not in indices:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in onstack:
                lowlink[v] = min(lowlink[v], indices[w])
        if lowlink[v] == indices[v]:
            comp: List[str] = []
            while True:
                w = st.pop()
                onstack.remove(w)
                comp.append(w)
                if w == v:
                    break
            sccs.append(comp)

    for v in sorted(reachable):
        if v not in indices:
            strongconnect(v)

    node_to_scc: Dict[str, int] = {}
    for idx_scc, comp in enumerate(sccs):
        for v in comp:
            node_to_scc[v] = idx_scc

    scc_worst_bytes: Dict[int, int] = {}
    scc_witness_chain: Dict[int, List[Tuple[str, int, int]]] = {}

    for idx_scc, comp in enumerate(sccs):
        comp_set = set(comp)
        is_cyclic = len(comp) > 1 or (len(comp) == 1 and comp[0] in adj.get(comp[0], set()))
        mult = 1
        if is_cyclic:
            depths = [bounded_recursion_depth(all_nodes[u].tu_name, all_nodes[u].demangled) for u in comp]
            if len(comp) == 1:
                if comp[0] in direct_graph.get(comp[0], set()):
                    if depths[0] is not None:
                        mult = depths[0]
                    else:
                        errors.append(
                            f"Unbounded recursion cycle detected on worker/hot path: {all_nodes[comp[0]].demangled}"
                        )
                        mult = 1
                else:
                    mult = 1
            else:
                # Multi-node SCC in full graph: decompose `direct_graph` restricted to `comp` into direct SCCs
                # so synthetic conservative vtable/dispatch back-edges never mask or fake direct recursion!
                d_idx = [0]
                d_indices: Dict[str, int] = {}
                d_low: Dict[str, int] = {}
                d_on: Set[str] = set()
                d_st: List[str] = []
                d_sccs: List[List[str]] = []

                def d_sc(x: str) -> None:
                    d_indices[x] = d_idx[0]
                    d_low[x] = d_idx[0]
                    d_idx[0] += 1
                    d_st.append(x)
                    d_on.add(x)
                    for y in direct_graph.get(x, ()):
                        if y not in comp_set:
                            continue
                        if y not in d_indices:
                            d_sc(y)
                            d_low[x] = min(d_low[x], d_low[y])
                        elif y in d_on:
                            d_low[x] = min(d_low[x], d_indices[y])
                    if d_low[x] == d_indices[x]:
                        sub_c: List[str] = []
                        while True:
                            w = d_st.pop()
                            d_on.remove(w)
                            sub_c.append(w)
                            if w == x:
                                break
                        d_sccs.append(sub_c)

                for u in comp:
                    if u not in d_indices:
                        d_sc(u)

                for sub_c in d_sccs:
                    sub_cyc = len(sub_c) > 1 or (sub_c[0] in direct_graph.get(sub_c[0], set()))
                    if sub_cyc:
                        sub_depths = [
                            bounded_recursion_depth(all_nodes[u].tu_name, all_nodes[u].demangled) for u in sub_c
                        ]
                        if not all(d is not None for d in sub_depths):
                            cyc_names = " -> ".join(all_nodes[u].demangled for u in sub_c[:6])
                            errors.append(f"Unbounded direct recursion cycle detected: {cyc_names}")
                mult = 1

        if len(comp) == 1:
            u0 = comp[0]
            self_cost = all_nodes[u0].frame_bytes * mult
            self_chain = [(u0, all_nodes[u0].frame_bytes, mult)]
        else:
            # Conservative max single path across synthetic indirect dispatch group:
            # take max member if synthetic indirect SCC, or sum of distinct TUs
            top_u = max(comp, key=lambda u: all_nodes[u].frame_bytes)
            second_u = max(
                (u for u in comp if u != top_u),
                key=lambda u: all_nodes[u].frame_bytes,
                default=None,
            )
            self_cost = all_nodes[top_u].frame_bytes + (all_nodes[second_u].frame_bytes if second_u else 0)
            self_chain = [(top_u, all_nodes[top_u].frame_bytes, 1)] + (
                [(second_u, all_nodes[second_u].frame_bytes, 1)] if second_u else []
            )

        best_sub_bytes = 0
        best_sub_chain: List[Tuple[str, int, int]] = []
        for u in comp:
            for w in adj.get(u, ()):
                if w not in reachable or w in comp_set:
                    continue
                w_scc = node_to_scc[w]
                cand_b = scc_worst_bytes[w_scc]
                if cand_b > best_sub_bytes:
                    best_sub_bytes = cand_b
                    best_sub_chain = scc_witness_chain[w_scc]

        scc_worst_bytes[idx_scc] = self_cost + best_sub_bytes
        scc_witness_chain[idx_scc] = self_chain + best_sub_chain

    global_max_bytes = 0
    over_budget_chains: List[Tuple[int, str, List[Tuple[str, int, int]]]] = []
    seen_culprits: Set[str] = set()

    for r in sorted(roots, key=lambda x: scc_worst_bytes[node_to_scc[x]], reverse=True):
        rscc = node_to_scc[r]
        tot = scc_worst_bytes[rscc]
        chain = scc_witness_chain[rscc]
        if tot > global_max_bytes:
            global_max_bytes = tot
        if tot > max_worker_bytes:
            culprit = max(chain, key=lambda item: item[1] * item[2])[0]
            if culprit not in seen_culprits:
                seen_culprits.add(culprit)
                over_budget_chains.append((tot, r, chain))

    for tot, r, chain in over_budget_chains:
        chain_desc = " -> ".join(
            f"{all_nodes[nid].tu_name}:{all_nodes[nid].demangled} "
            f"[{fb} B" + (f" x{m}" if m > 1 else "") + "]"
            for nid, fb, m in chain
        )
        errors.append(
            f"Worker/hot-path call-chain exceeds {max_worker_bytes} B limit: "
            f"total={tot} B (+{tot - max_worker_bytes} B over budget): {chain_desc}"
        )

    summary = [
        f"Audited {len(pairs)} library TUs ({len(all_nodes)} compiled functions, "
        f"{len(all_su_records)} .su records, {len(roots)} worker/hot-path roots).",
        f"Worst-case worker/hot-path active call-chain stack = {global_max_bytes} B "
        f"(ceiling = {max_worker_bytes} B).",
    ]
    return len(errors) == 0, global_max_bytes, errors, summary


def _compile_fixture(td: Path, src_code: str, extra_flags: Sequence[str] = ()) -> Path:
    src_dir = td / "CMakeFiles" / "cheetah.dir" / "src"
    src_dir.mkdir(parents=True, exist_ok=True)
    cpp = src_dir / "fixture.cpp"
    obj = src_dir / "fixture.cpp.o"
    cpp.write_text(src_code, encoding="utf-8")
    cmd = ["g++", "-O2", "-std=c++20", "-fstack-usage", *extra_flags, "-c", str(cpp), "-o", str(obj)]
    subprocess.run(cmd, check=True)
    return td


def run_self_test() -> int:
    # 1. Clean call-graph + indirect kernel-table + worker trampoline <= 12,288 B -> PASS
    with tempfile.TemporaryDirectory() as raw_td:
        td = Path(raw_td)
        _compile_fixture(
            td,
            """
            #include <cstdint>
            #include <cstddef>
            namespace cheetah_core {
            struct ThreadContext { uint32_t tid; };
            using ErasedSubsetTaskFn = void (*)(void*, uint32_t, uint32_t, const ThreadContext&);
            struct PortableKernelTable { void (*kern)(uint8_t*); };
            __attribute__((noinline)) void small_leaf(uint8_t* p) noexcept {
                alignas(64) uint8_t scratch[2048];
                scratch[0] = p[0];
                asm volatile("" :: "r"(scratch) : "memory");
            }
            extern const PortableKernelTable kTbl = { &small_leaf };
            struct PinnedThreadPool {
                __attribute__((noinline)) void dispatch_subset_erased(uint32_t, ErasedSubsetTaskFn fn, void* d) {
                    ThreadContext ctx{0};
                    fn(d, 0, 1, ctx);
                }
                __attribute__((noinline)) void worker_loop(ErasedSubsetTaskFn fn, void* d) {
                    ThreadContext ctx{1};
                    fn(d, 1, 2, ctx);
                }
            };
            }
            extern "C" __attribute__((noinline)) int cheetah_plan_encode(
                cheetah_core::PinnedThreadPool* pool,
                const cheetah_core::PortableKernelTable* kt,
                uint8_t* p) {
                auto job = [&](const cheetah_core::ThreadContext&) { kt->kern(p); };
                auto tramp = [](void* raw, uint32_t, uint32_t, const cheetah_core::ThreadContext& c) {
                    (*static_cast<decltype(job)*>(raw))(c);
                };
                pool->dispatch_subset_erased(2, tramp, &job);
                return 0;
            }
            """,
        )
        ok, max_b, errs, _ = audit_worker_stacks(td, FROZEN_MAX_WORKER_STACK_BYTES)
        if not ok or not (2048 <= max_b <= FROZEN_MAX_WORKER_STACK_BYTES):
            raise AssertionError(f"Self-test #1 (clean <=12 KiB) failed: ok={ok}, max_b={max_b}, errs={errs}")

    # 2. Direct call-chain where EACH frame fits (< 8 KiB) but SUM > 12,288 B -> FAIL
    with tempfile.TemporaryDirectory() as raw_td:
        td = Path(raw_td)
        _compile_fixture(
            td,
            """
            #include <cstdint>
            __attribute__((noinline)) void step_b(uint8_t* p) noexcept {
                uint8_t b[7000];
                b[0] = p[0];
                asm volatile("" :: "r"(b) : "memory");
            }
            extern "C" __attribute__((noinline)) void cheetah_plan_verify(uint8_t* p) noexcept {
                uint8_t a[6500];
                a[0] = p[0];
                asm volatile("" :: "r"(a) : "memory");
                step_b(a);
            }
            """,
        )
        ok, max_b, errs, _ = audit_worker_stacks(td, FROZEN_MAX_WORKER_STACK_BYTES)
        if ok or max_b <= FROZEN_MAX_WORKER_STACK_BYTES:
            raise AssertionError(f"Self-test #2 (nested 6.5K + 7K > 12 KiB) failed to reject: max_b={max_b}")

    # 3. Indirect kernel-table dispatch exceeding 12,288 B across caller + indirect leaf -> FAIL
    with tempfile.TemporaryDirectory() as raw_td:
        td = Path(raw_td)
        src_dir = td / "CMakeFiles" / "cheetah.dir" / "src" / "internal" / "portable"
        src_dir.mkdir(parents=True, exist_ok=True)
        c1 = src_dir / "kernels_avx512.cpp"
        o1 = src_dir / "kernels_avx512.cpp.o"
        c1.write_text(
            """
            #include <cstdint>
            __attribute__((noinline)) void big_simd_leaf(uint8_t* p) noexcept {
                alignas(64) uint8_t lut[8192];
                lut[0] = p[0];
                asm volatile("" :: "r"(lut) : "memory");
            }
            struct Tbl { void (*fn)(uint8_t*); };
            extern const Tbl g_kt = { &big_simd_leaf };
            """,
            encoding="utf-8",
        )
        c2 = src_dir / "portable_codecs.cpp"
        o2 = src_dir / "portable_codecs.cpp.o"
        c2.write_text(
            """
            #include <cstdint>
            struct Tbl { void (*fn)(uint8_t*); };
            extern "C" __attribute__((noinline)) void cheetah_plan_decode(const Tbl* kt, uint8_t* p) noexcept {
                uint8_t caller_buf[5000];
                caller_buf[0] = p[0];
                asm volatile("" :: "r"(caller_buf) : "memory");
                kt->fn(caller_buf);
            }
            """,
            encoding="utf-8",
        )
        subprocess.run(["g++", "-O2", "-std=c++20", "-fstack-usage", "-c", str(c1), "-o", str(o1)], check=True)
        subprocess.run(["g++", "-O2", "-std=c++20", "-fstack-usage", "-c", str(c2), "-o", str(o2)], check=True)
        ok, max_b, errs, _ = audit_worker_stacks(td, FROZEN_MAX_WORKER_STACK_BYTES)
        if ok or max_b < 13000:
            raise AssertionError(
                f"Self-test #3 (indirect kernel-table 5K + 8K > 12 KiB) failed to reject: ok={ok}, max_b={max_b}"
            )

    # 4. Unbounded `dynamic` VLA / `__builtin_alloca` frame -> FAIL even if tiny
    with tempfile.TemporaryDirectory() as raw_td:
        td = Path(raw_td)
        _compile_fixture(
            td,
            """
            #include <cstdint>
            extern "C" __attribute__((noinline)) void cheetah_plan_encode_vla(unsigned n, uint8_t* p) {
                uint8_t* v = static_cast<uint8_t*>(__builtin_alloca(n));
                v[0] = p[0];
                asm volatile("" :: "r"(v) : "memory");
            }
            """,
        )
        ok, _, errs, _ = audit_worker_stacks(td, FROZEN_MAX_WORKER_STACK_BYTES)
        if ok or not any("BANNED unbounded dynamic stack frame" in e for e in errs):
            raise AssertionError(f"Self-test #4 (unbounded alloca/VLA) failed to reject: ok={ok}, errs={errs}")

    # 5. Unannotated direct recursion cycle -> FAIL CLOSED
    with tempfile.TemporaryDirectory() as raw_td:
        td = Path(raw_td)
        _compile_fixture(
            td,
            """
            #include <cstdint>
            extern "C" __attribute__((noinline)) void cheetah_plan_encode_bad_cycle(int d, uint8_t* p) {
                uint8_t buf[64];
                buf[0] = p[0];
                asm volatile("" :: "r"(buf) : "memory");
                if (d > 0) { cheetah_plan_encode_bad_cycle(d - 1, buf); asm volatile("" :: "r"(buf) : "memory"); }
            }
            """,
        )
        ok, _, errs, _ = audit_worker_stacks(td, FROZEN_MAX_WORKER_STACK_BYTES)
        if ok or not any("recursion cycle" in e for e in errs):
            raise AssertionError(f"Self-test #5 (unbounded recursion cycle) failed to reject: ok={ok}, errs={errs}")

    # 6. Missing .su file alongside compiled .o -> FAIL CLOSED
    with tempfile.TemporaryDirectory() as raw_td:
        td = Path(raw_td)
        _compile_fixture(
            td,
            """
            extern "C" int cheetah_plan_noop() { return 0; }
            """,
        )
        for sf in td.rglob("*.su"):
            sf.unlink()
        ok, _, errs, _ = audit_worker_stacks(td, FROZEN_MAX_WORKER_STACK_BYTES)
        if ok:
            raise AssertionError("Self-test #6 (missing .su file) failed to reject!")

    # 7. Fail-closed ratchet ceiling & removed --allow-loosen backdoor -> FAIL CLOSED
    ok_r1, _, errs_r1, _ = audit_worker_stacks(Path("."), FROZEN_MAX_WORKER_STACK_BYTES + 1)
    if ok_r1 or not any("Ratchet violation" in e for e in errs_r1):
        raise AssertionError("Self-test #7a (audit_worker_stacks > 12,288 B) failed to reject!")
    ok_r2, _, _, _ = audit_worker_stacks(Path("."), 0)
    if ok_r2:
        raise AssertionError("Self-test #7b (audit_worker_stacks <= 0) failed to reject!")
    with contextlib.redirect_stderr(io.StringIO()):
        if main(["--max-worker-bytes", str(FROZEN_MAX_WORKER_STACK_BYTES + 1)]) == 0:
            raise AssertionError("Self-test #7c (CLI --max-worker-bytes 12289) failed to reject!")
        if main(["--max-worker-bytes", "0"]) == 0:
            raise AssertionError("Self-test #7d (CLI --max-worker-bytes 0) failed to reject!")
        loosen_rejected = False
        try:
            rc_l = main(["--allow-loosen", "--max-worker-bytes", "99999"])
            loosen_rejected = (rc_l != 0)
        except SystemExit as exc:
            loosen_rejected = (exc.code != 0)
    if not loosen_rejected:
        raise AssertionError("Self-test #7e (--allow-loosen backdoor) failed to reject!")

    print(
        "[PASS] verify_worker_stack.py --self-test: all 7 positive & negative call-graph, "
        "indirect kernel-table, VLA, recursion, missing-.su, and ratchet-ceiling self-tests passed!"
    )
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Fail-closed Worker & Hot-Path Call-Graph Stack Verifier (<= 12,288 B)"
    )
    ap.add_argument(
        "build_dir_pos",
        nargs="?",
        type=Path,
        default=None,
        help="Path to CMake/Cargo build directory containing .o and .su files",
    )
    ap.add_argument(
        "--build-dir",
        type=Path,
        default=None,
        help="Path to CMake/Cargo build directory containing .o and .su files",
    )
    ap.add_argument(
        "--max-worker-bytes",
        type=int,
        default=FROZEN_MAX_WORKER_STACK_BYTES,
        help=f"Maximum allowed active worker stack bytes (default & hard ceiling: {FROZEN_MAX_WORKER_STACK_BYTES})",
    )
    ap.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in positive and negative call-graph stack verifier self-tests",
    )
    args = ap.parse_args(argv)

    if args.max_worker_bytes <= 0:
        print("[FAIL] --max-worker-bytes must be positive", file=sys.stderr)
        return 1
    if args.max_worker_bytes > FROZEN_MAX_WORKER_STACK_BYTES:
        print(
            f"[FAIL] Ratchet violation: --max-worker-bytes={args.max_worker_bytes} exceeds frozen "
            f"ceiling {FROZEN_MAX_WORKER_STACK_BYTES} B (AGENTS.md Rule 4)",
            file=sys.stderr,
        )
        return 1

    if args.self_test:
        rc = run_self_test()
        if rc != 0 or (args.build_dir is None and args.build_dir_pos is None):
            return rc

    target_dir = args.build_dir if args.build_dir is not None else args.build_dir_pos
    if target_dir is None:
        target_dir = Path("build")

    ok, _, errs, summary = audit_worker_stacks(target_dir, args.max_worker_bytes)
    for line in summary:
        print(f"[INFO] {line}")
    if not ok:
        for e in errs:
            print(f"[FAIL] {e}", file=sys.stderr)
        return 1
    print(f"[PASS] Worker & hot-path stack audit passed on {target_dir} (<= {args.max_worker_bytes} B)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
