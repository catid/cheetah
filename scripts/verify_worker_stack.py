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
import shutil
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


def _split_top_level_semi(clause: str) -> List[str]:
    out: List[str] = []
    depth = 0
    cur: List[str] = []
    for ch in clause:
        if ch in "<([":
            depth += 1
        elif ch in ">)]" and depth > 0:
            depth -= 1
        elif ch == ";" and depth == 0:
            out.append("".join(cur).strip())
            cur = []
            continue
        cur.append(ch)
    if cur:
        out.append("".join(cur).strip())
    return [x for x in out if x]


_GCC_MULTIWORD_INTS: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\blong long unsigned int\b"), "unsigned long long"),
    (re.compile(r"\bunsigned long long int\b"), "unsigned long long"),
    (re.compile(r"\blong unsigned int\b"), "unsigned long"),
    (re.compile(r"\bunsigned long int\b"), "unsigned long"),
    (re.compile(r"\bshort unsigned int\b"), "unsigned short"),
    (re.compile(r"\bunsigned short int\b"), "unsigned short"),
    (re.compile(r"\blong long int\b"), "long long"),
    (re.compile(r"\blong int\b"), "long"),
    (re.compile(r"\bshort int\b"), "short"),
)


def _split_top_level_comma(clause: str) -> List[str]:
    out: List[str] = []
    depth = 0
    cur: List[str] = []
    for ch in clause:
        if ch in "<([{":
            depth += 1
        elif ch in ">)]}" and depth > 0:
            depth -= 1
        elif ch == "," and depth == 0:
            out.append("".join(cur).strip())
            cur = []
            continue
        cur.append(ch)
    if cur:
        out.append("".join(cur).strip())
    return [x for x in out if x]


def _reconstruct_gcc_truncated_variadic(sig: str, location: str = "") -> str:
    """Recover GCC `toplev.cc` `strrchr(name, '.')`-truncated variadic templates `) [with _Args = {...}; ...]`."""
    st = sig.strip()
    if not st.startswith(") [with "):
        return st
    m = re.match(r"^\)\s*\[with\s+(.+)\]\s*$", st)
    if not m:
        return st
    bmap: Dict[str, str] = {}
    for item in _split_top_level_semi(m.group(1)):
        if "=" not in item:
            continue
        lhs, rhs = item.split("=", 1)
        ltoks = lhs.strip().split()
        if ltoks:
            bmap[ltoks[-1].lstrip(".")] = rhs.strip()
    raw_args = bmap.get("_Args", "")
    unpacked: List[str] = []
    if raw_args.startswith("{") and raw_args.endswith("}"):
        for elem in _split_top_level_comma(raw_args[1:-1]):
            unpacked.append(elem if elem.endswith("&") else f"{elem}&&")
    args_str = ", ".join(unpacked)
    if "stl_tree.h" in location or ("_Key" in bmap and "_KeyOfValue" in bmap):
        it_param = "std::_Rb_tree_const_iterator<_Val>"
        full_params = f"{it_param}, {args_str}" if args_str else it_param
        return (
            f"std::_Rb_tree<_Key, _Val, _KeyOfValue, _Compare, _Alloc>::_M_emplace_hint_unique"
            f"({full_params}) [with {m.group(1)}]"
        )
    if "vector.tcc" in location or ("_Tp" in bmap and "_Alloc" in bmap):
        return f"std::vector<_Tp, _Alloc>::emplace_back({args_str}) [with {m.group(1)}]"
    return st


def expand_gcc_with_clause(sig: str, location: str = "") -> str:
    """Substitute GCC `[with T = unsigned char; uint8_t Bits = 8]` bindings into demangled sig."""
    sig = _reconstruct_gcc_truncated_variadic(sig, location)
    m = re.search(r"\[with\s+(.+)\]\s*$", sig)
    if not m:
        return sig
    base = sig[: m.start()].strip()
    bindings: List[Tuple[str, str]] = []
    for item in _split_top_level_semi(m.group(1)):
        if "=" not in item:
            continue
        lhs, rhs = item.split("=", 1)
        lhs_tokens = lhs.strip().split()
        if not lhs_tokens:
            continue
        key = lhs_tokens[-1].lstrip(".")
        val = rhs.strip()
        val_m = re.match(r"^\([A-Za-z_][\w:]*\)(\d+)[uUlL]*$", val)
        if val_m:
            val = val_m.group(1)
        elif re.match(r"^\d+[uUlL]+$", val):
            val = re.sub(r"[uUlL]+$", "", val)
        if re.match(r"^[A-Za-z_]\w*$", key):
            bindings.append((key, val))
    for key, val in bindings:
        base = re.sub(rf"\b{re.escape(key)}\b", lambda _, v=val: v, base)
    return base


def _strip_balanced_lambdas(s: str) -> str:
    out: List[str] = []
    i = 0
    n = len(s)
    while i < n:
        if s.startswith("{lambda(", i):
            depth = 1
            j = i + 8
            while j < n and depth > 0:
                if s[j] == "(":
                    depth += 1
                elif s[j] == ")":
                    depth -= 1
                j += 1
            m_tail = re.match(r"#\d+\}", s[j:])
            if m_tail:
                out.append("<lambda>")
                i = j + m_tail.end()
                continue
        elif s.startswith("<lambda(", i):
            depth = 1
            j = i + 8
            while j < n and depth > 0:
                if s[j] == "(":
                    depth += 1
                elif s[j] == ")":
                    depth -= 1
                j += 1
            if j < n and s[j] == ">":
                out.append("<lambda>")
                i = j + 1
                continue
        out.append(s[i])
        i += 1
    return "".join(out)


def _strip_trailing_fn_angle(fn_path: str) -> str:
    if (
        not fn_path.endswith(">")
        or fn_path.endswith("<lambda>")
        or fn_path.endswith("operator<=>")
        or fn_path.endswith("operator->")
        or fn_path.endswith("operator>>")
        or fn_path.endswith("operator>")
    ):
        return fn_path
    depth = 0
    for i in range(len(fn_path) - 1, -1, -1):
        if fn_path[i] == ">":
            depth += 1
        elif fn_path[i] == "<":
            depth -= 1
            if depth == 0:
                return fn_path[:i]
    return fn_path


def _collapse_angles_keep_lambda(s: str) -> str:
    out: List[str] = []
    i = 0
    n = len(s)
    while i < n:
        if s.startswith("<lambda>", i):
            out.append("<lambda>")
            i += 8
            continue
        if s.startswith("operator<=>", i):
            out.append("operator<=>")
            i += 11
            continue
        if s[i] == "<":
            depth = 1
            j = i + 1
            while j < n and depth > 0:
                if s[j] == "<":
                    depth += 1
                elif s[j] == ">":
                    depth -= 1
                j += 1
            out.append("<>")
            i = j
            continue
        out.append(s[i])
        i += 1
    return "".join(out)


def _strip_default_std_tpl_args(s: str) -> str:
    s = s.replace(",std::char_traits<char>", "")
    while True:
        idx = s.find(",std::allocator<")
        if idx == -1:
            break
        depth = 1
        j = idx + len(",std::allocator<")
        while j < len(s) and depth > 0:
            if s[j] == "<":
                depth += 1
            elif s[j] == ">":
                depth -= 1
            j += 1
        if depth == 0:
            s = s[:idx] + s[j:]
        else:
            break
    return s



def _is_lambda_call_sig(s: str) -> bool:
    t = s.strip()
    changed = True
    while changed:
        changed = False
        for kw in ("const", "mutable", "noexcept"):
            if t.endswith(kw) and (len(t) == len(kw) or not (t[-len(kw) - 1].isalnum() or t[-len(kw) - 1] == "_")):
                t = t[: -len(kw)].rstrip()
                changed = True
    if t.endswith("::<lambda>"):
        return True
    if t.endswith(")"):
        depth = 0
        idx = len(t) - 1
        while idx >= 0:
            if t[idx] == ")":
                depth += 1
            elif t[idx] == "(":
                depth -= 1
                if depth == 0:
                    break
            idx -= 1
        if idx > 0 and t[:idx].rstrip().endswith("::<lambda>::operator()"):
            return True
    return False

def canonical_name_keys(sig: str, location: str = "", clone_num: Optional[str] = None, clone_kind: Optional[str] = None) -> List[str]:
    """Generate robust lookup keys from most-specific to stem-only for intra-TU matching."""
    raw_trimmed = sig.strip()
    m_su_clone = re.match(r"^(\d+|constprop|isra|part)(\(.*\))(?:\s*const)?(?:\s*noexcept)?$", raw_trimmed)
    if m_su_clone and clone_num is None:
        clone_num = m_su_clone.group(1)

    s = expand_gcc_with_clause(raw_trimmed, location)
    s = re.sub(r"\[with [^\]]*\]", "", s)
    s = re.sub(r"\[clone [^\]]*\]", "", s)
    s = re.sub(r"'lambda'\([^)]*\)", "<lambda>", _strip_balanced_lambdas(s))
    s = re.sub(r"\$_\d+", "<lambda>", s)
    s = s.replace("(anonymous namespace)", "ANON").replace("{anonymous}", "ANON")
    s = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", s)
    for pat, rep_s in _TYPE_SUBS:
        s = pat.sub(rep_s, s)
    for pat, rep_s in _GCC_MULTIWORD_INTS:
        s = pat.sub(rep_s, s)
    s = re.sub(r"\b(static|constexpr|inline|virtual|noexcept|__restrict)\b", " ", s)
    s = re.sub(r"\s+", " ", s).strip()

    angle = 0
    first_paren = -1
    for i, ch in enumerate(s):
        if s.startswith("operator<=>", i):
            continue
        if ch == "<":
            angle += 1
        elif ch == ">" and angle > 0:
            angle -= 1
        elif ch == "(" and angle == 0:
            first_paren = i
            break

    if first_paren != -1:
        prefix = s[:first_paren].strip()
        params = s[first_paren:]
        tok_start = 0
        ang = 0
        for j, ch in enumerate(prefix):
            if ch == "<":
                ang += 1
            elif ch == ">" and ang > 0:
                ang -= 1
            elif ch in (" ", "*", "&") and ang == 0:
                tok_start = j + 1
        fn_path = prefix[tok_start:].strip()
    else:
        fn_path = s
        params = ""

    def _clean(x: str) -> str:
        x = re.sub(r"\bconst\b", "", x)
        x = re.sub(r"\s+", "", x)
        return _strip_default_std_tpl_args(x)

    if m_su_clone:
        cp = _clean(params).replace("ANON::", "")
        cp_col = _clean(_collapse_angles_keep_lambda(params)).replace("ANON::", "")
        out_c = [f"__gcc_clone_{clone_num}::{cp}"]
        if cp_col != cp:
            out_c.append(f"__gcc_clone_{clone_num}::{cp_col}")
        return out_c

    fn_stripped = _strip_trailing_fn_angle(fn_path)
    no_const_full = _clean(fn_path + params)
    no_anon_full = no_const_full.replace("ANON::", "")
    stripped_no_anon = _clean(fn_stripped + params).replace("ANON::", "")
    collapsed_full = _clean(
        _collapse_angles_keep_lambda(fn_stripped) + _collapse_angles_keep_lambda(params)
    ).replace("ANON::", "")
    stem_only = _clean(_collapse_angles_keep_lambda(fn_stripped)).replace("ANON::", "")
    if "::_FUN(" in s:
        stem_only += "::_FUN"
    elif _is_lambda_call_sig(s):
        stem_only += "::<lambda>"

    out: List[str] = []
    for k in (no_const_full, no_anon_full, stripped_no_anon, collapsed_full):
        if k and k not in out:
            out.append(k)
    for ctag in (clone_num, clone_kind):
        if ctag is not None and params:
            cp = _clean(params).replace("ANON::", "")
            cp_col = _clean(_collapse_angles_keep_lambda(params)).replace("ANON::", "")
            for ck in (f"__gcc_clone_{ctag}::{cp}", f"__gcc_clone_{ctag}::{cp_col}"):
                if ck not in out:
                    out.append(ck)
    if stem_only and stem_only not in out:
        out.append(stem_only)
    return out


@dataclass
class SuRecord:
    tu_name: str
    location: str
    raw_sig: str
    frame_bytes: int
    qualifier: str
    is_mangled: bool = False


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

        is_mangled_rec = False
        m_gcc = re.match(r"^(.+?):(\d+):(\d+):(.*)$", loc_and_sig)
        if m_gcc:
            loc = f"{m_gcc.group(1)}:{m_gcc.group(2)}:{m_gcc.group(3)}"
            sig = m_gcc.group(4).strip()
            is_mangled_rec = sig.startswith("_Z")
        else:
            m_clang = re.match(r"^(.+?):(\d+):([A-Za-z_.$][\w.$@]*)$", loc_and_sig)
            if m_clang:
                loc = f"{m_clang.group(1)}:{m_clang.group(2)}"
                sig = m_clang.group(3).strip()
                is_mangled_rec = True
            else:
                errors.append(
                    f"{su_path}:{lineno}: unrecognized .su header format (expected GCC file:line:col:sig "
                    f"or Clang file:line:sym): {loc_and_sig!r}"
                )
                continue

        if qual == "dynamic":
            errors.append(
                f"{su_path}:{lineno}: BANNED unbounded dynamic stack frame (VLA/alloca) "
                f"in `{sig}` ({sz} B, qualifier={qual!r})"
            )
        elif qual not in ("static", "dynamic,bounded"):
            errors.append(
                f"{su_path}:{lineno}: unrecognized stack qualifier {qual!r} in `{sig}`"
            )

        records.append(
            SuRecord(
                tu_name=tu_name,
                location=loc,
                raw_sig=sig,
                frame_bytes=sz,
                qualifier=qual,
                is_mangled=is_mangled_rec,
            )
        )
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
                    "cheetah_internal_static",
                    "fuzz_",
                    "pgo_train",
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


def batch_demangle_symbols(syms: Sequence[str], errors: Optional[List[str]] = None) -> Dict[str, str]:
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
        if len(dem_lines) != len(uniq):
            if errors is not None:
                errors.append(
                    f"c++filt output line-count mismatch: expected {len(uniq)}, got {len(dem_lines)}"
                )
            return {}
        still_mangled: List[str] = []
        for raw_s, dem_s in zip(uniq, dem_lines):
            d = dem_s.strip()
            if raw_s.startswith("_Z") and d == raw_s:
                still_mangled.append(raw_s)
            out[raw_s] = d
        if still_mangled:
            for alt_tool in ("llvm-cxxfilt", "llvm-cxxfilt-20", "llvm-cxxfilt-18"):
                if shutil.which(alt_tool):
                    try:
                        p2 = subprocess.run(
                            [alt_tool],
                            input="\n".join(still_mangled) + "\n",
                            stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL,
                            text=True,
                            check=True,
                        )
                        alt_lines = p2.stdout.splitlines()
                        if len(alt_lines) == len(still_mangled):
                            for rs, ds in zip(still_mangled, alt_lines):
                                if ds.strip():
                                    out[rs] = ds.strip()
                            break
                    except Exception:
                        pass
            for rs in still_mangled:
                if out.get(rs) == rs:
                    toks = [ident for _, ident in re.findall(r"(\d+)([A-Za-z_][\w]*)", rs)]
                    if toks:
                        out[rs] = "::".join(toks) + "()"
        for raw_s in uniq:
            d = out[raw_s]
            if raw_s.startswith("_Z") and ("D0Ev" in raw_s) and ("~" in d) and "[deleting dtor]" not in d:
                out[raw_s] = f"{d} [deleting dtor]"
        return out
    except Exception as exc:
        if errors is not None:
            errors.append(f"Required demangler `c++filt` failed: {exc}")
        return {}


def parse_elf_func_bodies(
    obj_path: Optional[Path],
) -> Tuple[
    Dict[str, Tuple[str, int, str]],
    Dict[Tuple[str, int], List[str]],
    Dict[str, List[Tuple[int, int]]],
]:
    """Return (sym_to_body, body_aliases, vtable_ranges_by_sec) from readelf."""
    if obj_path is None or not obj_path.is_file():
        return {}, {}, {}
    sec_names: Dict[str, str] = {}
    try:
        sec_out = subprocess.check_output(["readelf", "-SW", str(obj_path)], text=True, stderr=subprocess.DEVNULL)
        for ln in sec_out.splitlines():
            m_s = re.match(r"^\s*\[\s*(\d+)\]\s+(\S+)", ln)
            if m_s:
                sec_names[m_s.group(1)] = m_s.group(2)
        sym_out = subprocess.check_output(["readelf", "-Ws", str(obj_path)], text=True, stderr=subprocess.DEVNULL)
    except Exception:
        return {}, {}, {}

    sym_to_body: Dict[str, Tuple[str, int, str]] = {}
    body_aliases: Dict[Tuple[str, int], List[str]] = {}
    vtable_ranges: Dict[str, List[Tuple[int, int]]] = {}
    for ln in sym_out.splitlines():
        parts = ln.split()
        if len(parts) < 8 or parts[6] in ("UND", "ABS"):
            continue
        shndx = parts[6]
        sec_nm = sec_names.get(shndx, "")
        try:
            val = int(parts[1], 16)
            sz = int(parts[2], 0)
        except ValueError:
            continue
        if parts[3] == "OBJECT":
            obj_nm = parts[7].strip()
            if obj_nm.startswith(("_ZTV", "_ZTI", "_ZTS")):
                vtable_ranges.setdefault(sec_nm, []).append((val, val + max(sz, 8)))
            continue
        if parts[3] != "FUNC":
            continue
        if ".text.unlikely" in sec_nm or sec_nm.endswith(".cold"):
            continue
        raw_name = re.sub(r"\.cold(?:\.\d+)?$", "", parts[7].strip())
        if not raw_name or raw_name.startswith("$"):
            continue
        body_key = (shndx, val)
        sym_to_body[raw_name] = (shndx, val, sec_nm)
        lst = body_aliases.setdefault(body_key, [])
        if raw_name not in lst:
            lst.append(raw_name)
    return sym_to_body, body_aliases, vtable_ranges


def parse_obj_disassembly(
    tu_name: str,
    asm_text: str,
    reloc_text: str,
    su_records: Sequence[SuRecord],
    obj_path: Optional[Path] = None,
) -> Tuple[Dict[str, FuncNode], Set[str], List[str]]:
    errors: List[str] = []
    sym_to_body, body_aliases, vtable_ranges = parse_elf_func_bodies(obj_path)

    raw_hdr_syms: List[str] = []
    for line in asm_text.splitlines():
        fm0 = FUNC_HDR_RE.match(line)
        if fm0:
            raw_hdr_syms.append(re.sub(r"\.cold(?:\.\d+)?$", "", fm0.group(2).strip()))
    mangled_su_syms = [r.raw_sig for r in su_records if r.is_mangled]
    alias_syms = [s for lst in body_aliases.values() for s in lst]
    dem_map = batch_demangle_symbols([*raw_hdr_syms, *mangled_su_syms, *alias_syms], errors)

    su_by_mangled: Dict[str, Tuple[int, SuRecord]] = {}
    su_exact: Dict[str, List[Tuple[int, SuRecord]]] = {}
    su_stem: Dict[str, List[Tuple[int, SuRecord]]] = {}
    for idx_rec, rec in enumerate(su_records):
        if rec.is_mangled:
            prev_m = su_by_mangled.get(rec.raw_sig)
            if prev_m is None or rec.frame_bytes > prev_m[1].frame_bytes:
                su_by_mangled[rec.raw_sig] = (idx_rec, rec)
            dem_sig = dem_map.get(rec.raw_sig, rec.raw_sig).replace(" [deleting dtor]", "")
        else:
            if re.match(r"^[A-Za-z_][\w]*$", rec.raw_sig):
                prev_c = su_by_mangled.get(rec.raw_sig)
                if prev_c is None or rec.frame_bytes > prev_c[1].frame_bytes:
                    su_by_mangled[rec.raw_sig] = (idx_rec, rec)
            dem_sig = rec.raw_sig
        keys = canonical_name_keys(dem_sig, location=rec.location)
        exact_ks = keys[:-1] if (len(keys) > 1 and not keys[0].startswith("__gcc_clone_")) else keys
        for k in exact_ks:
            su_exact.setdefault(k, []).append((idx_rec, rec))
        if keys and not keys[-1].startswith("__gcc_clone_"):
            su_stem.setdefault(keys[-1], []).append((idx_rec, rec))

    nodes: Dict[str, FuncNode] = {}
    node_su_idx: Dict[str, int] = {}
    body_su_idx: Dict[Tuple[str, int], int] = {}
    used_su_indices: Set[int] = set()
    node_raw_sym: Dict[str, str] = {}
    cur_node: Optional[FuncNode] = None
    cur_raw_sym: str = ""
    last_insn_was_call = False
    last_insn_was_tail_jmp = False
    rodata_window = 0

    def _bind_node(node: FuncNode, idx_rec: int, rec: SuRecord, bkey: Optional[Tuple[str, int]] = None) -> None:
        node.frame_bytes = rec.frame_bytes
        node.qualifier = rec.qualifier
        node.location = rec.location
        node.su_matched = True
        node_su_idx[node.node_id] = idx_rec
        used_su_indices.add(idx_rec)
        if bkey is not None:
            body_su_idx[bkey] = idx_rec

    def _pick_su_hit(
        hits: Sequence[Tuple[int, SuRecord]],
        allow_reuse: bool = False,
    ) -> Optional[Tuple[int, SuRecord]]:
        avail = [item for item in hits if item[0] not in used_su_indices]
        if avail:
            return max(avail, key=lambda item: item[1].frame_bytes)
        if allow_reuse and hits:
            return max(hits, key=lambda item: item[1].frame_bytes)
        return None

    def get_or_create_node(raw_sym_in: str) -> FuncNode:
        base_sym = re.sub(r"\.cold(?:\.\d+)?$", "", raw_sym_in.strip())
        base_dem = re.sub(r"\s*\[clone \.cold(?:\.\d+)?\]$", "", dem_map.get(base_sym, base_sym)).strip()
        su_lookup_dem = base_dem.replace(" [deleting dtor]", "")
        nid = f"{tu_name}::{base_sym}"
        node = nodes.get(nid)
        if node is None:
            node = FuncNode(node_id=nid, tu_name=tu_name, demangled=base_dem)
            node_raw_sym[nid] = base_sym

            cand_syms = [base_sym]
            binfo = sym_to_body.get(base_sym)
            bkey: Optional[Tuple[str, int]] = (binfo[0], binfo[1]) if binfo is not None else None
            if bkey is not None and bkey in body_su_idx:
                prev_idx = body_su_idx[bkey]
                _bind_node(node, prev_idx, su_records[prev_idx], bkey)
                nodes[nid] = node
                return node

            if binfo is not None:
                for al in body_aliases.get((binfo[0], binfo[1]), ()):
                    if al not in cand_syms:
                        cand_syms.append(al)

            # Stage 1: Exact mangled symbol or same-body ELF alias ((shndx, st_value) C1==C2 / D1==D2)
            best_m: Optional[Tuple[int, SuRecord]] = None
            for cs in cand_syms:
                hit = su_by_mangled.get(cs)
                if hit is not None and (best_m is None or hit[1].frame_bytes > best_m[1].frame_bytes):
                    best_m = hit
            if best_m is not None:
                _bind_node(node, best_m[0], best_m[1], bkey)

            # Stage 2: Template-substituted + normalized demangled signature.
            # Non-COMDAT GCC clones in `.text` defer to Stage 3 bijection; COMDAT clones match `__gcc_clone_<N>::...`.
            is_comdat = binfo is not None and binfo[2].startswith(".text.")
            m_clone = re.search(r"\.(part|constprop|isra)\.(\d+)$", base_sym)
            is_gcc_clone = m_clone is not None
            if not node.su_matched and (not is_gcc_clone or is_comdat):
                c_kind = m_clone.group(1) if (m_clone and is_comdat) else None
                c_num = m_clone.group(2) if (m_clone and is_comdat) else None
                keys = canonical_name_keys(su_lookup_dem, clone_num=c_num, clone_kind=c_kind)
                exact_ks = keys[:-1] if len(keys) > 1 else keys
                for k in exact_ks:
                    hits = su_exact.get(k)
                    if hits:
                        best_e = _pick_su_hit(hits, allow_reuse=(bkey is None))
                        if best_e is not None:
                            _bind_node(node, best_e[0], best_e[1], bkey)
                            break
                if not node.su_matched and (not is_gcc_clone or is_comdat) and keys and keys[-1] in su_stem:
                    hits_s = su_stem[keys[-1]]
                    if len(hits_s) == 1 or is_comdat:
                        best_s = _pick_su_hit(hits_s, allow_reuse=(bkey is None))
                        if best_s is not None:
                            _bind_node(node, best_s[0], best_s[1], bkey)

            nodes[nid] = node
        return node

    # Pre-bind COMDAT symbols (`.text.*`) before non-COMDAT `.text` symbols so COMDAT `.su`
    # indices are never consumed by same-stem `.text` overloads before COMDAT matching runs!
    for hdr_sym in raw_hdr_syms:
        b_pre = sym_to_body.get(hdr_sym)
        if b_pre is not None and b_pre[2].startswith(".text."):
            get_or_create_node(hdr_sym)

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

    # Stage 3: Align any remaining unmatched non-COMDAT `.text` bodies (GCC `.part.0`/`.constprop.0`/
    # `.isra.0` clones and `{lambda()#N}` numbering differences) using GCC's monotonic `.text` emission order!
    if any(not nd.su_matched for nd in nodes.values()) and sym_to_body:
        comdat_used_su: Set[int] = set()
        text_bodies: List[Tuple[int, List[FuncNode]]] = []
        by_body_nodes: Dict[Tuple[str, int], List[FuncNode]] = {}
        for nid, nd in nodes.items():
            rsym = node_raw_sym.get(nid, "")
            binfo = sym_to_body.get(rsym)
            if binfo is None:
                continue
            shndx, addr, sec_nm = binfo
            if sec_nm == ".text":
                by_body_nodes.setdefault((shndx, addr), []).append(nd)
            elif nd.su_matched and nid in node_su_idx:
                comdat_used_su.add(node_su_idx[nid])

        for (_, addr), bnodes in sorted(by_body_nodes.items(), key=lambda kv: kv[0][1]):
            text_bodies.append((addr, bnodes))

        non_comdat_su: List[Tuple[int, SuRecord]] = [
            (i, r) for i, r in enumerate(su_records) if i not in comdat_used_su
        ]
        if len(text_bodies) == len(non_comdat_su):
            # Exact 1-to-1 bijection in `.text`: bind every `.text` body directly to its positional
            # `.su` record (so thin wrappers like `48 B` `gf16_matmul` aren't inflated by `.part.0`!).
            for (_, bnodes), (su_i, rec) in zip(text_bodies, non_comdat_su):
                for nd in bnodes:
                    _bind_node(nd, su_i, rec)
        elif non_comdat_su and text_bodies:
            # Fail-closed anchored monotonic interval matching: ONLY bind intervals where
            # `len(unmatched_b) == len(cand_slice)` (never guess if any `.su` record is missing!).
            su_pos_map = {su_i: pos for pos, (su_i, _) in enumerate(non_comdat_su)}
            anchors: List[Tuple[int, int]] = []
            last_su_pos = -1
            for b_pos, (_, bnodes) in enumerate(text_bodies):
                m_idxs = [
                    node_su_idx[nd.node_id]
                    for nd in bnodes
                    if nd.su_matched and nd.node_id in node_su_idx and node_su_idx[nd.node_id] in su_pos_map
                ]
                if m_idxs:
                    sp = su_pos_map[m_idxs[0]]
                    if sp > last_su_pos:
                        anchors.append((b_pos, sp))
                        last_su_pos = sp
            bounds = [(-1, -1), *anchors, (len(text_bodies), len(non_comdat_su))]
            for (b_lo, s_lo), (b_hi, s_hi) in zip(bounds, bounds[1:]):
                unmatched_b = [
                    b_idx
                    for b_idx in range(b_lo + 1, b_hi)
                    if any(not nd.su_matched for nd in text_bodies[b_idx][1])
                ]
                if not unmatched_b:
                    continue
                cand_slice = non_comdat_su[s_lo + 1 : s_hi]
                if len(unmatched_b) == len(cand_slice):
                    for b_idx, (su_i, rec) in zip(unmatched_b, cand_slice):
                        for nd in text_bodies[b_idx][1]:
                            if not nd.su_matched:
                                _bind_node(nd, su_i, rec)

        # Also propagate across any ELF same-body aliases (e.g. C1/C2 or D1/D2 in COMDAT)
        for nid, nd in nodes.items():
            if nd.su_matched:
                continue
            rsym = node_raw_sym.get(nid, "")
            binfo = sym_to_body.get(rsym)
            if binfo is None:
                continue
            for al in body_aliases.get((binfo[0], binfo[1]), ()):
                al_nid = f"{tu_name}::{al}"
                al_nd = nodes.get(al_nid)
                if al_nd is not None and al_nd.su_matched and al_nid in node_su_idx:
                    _bind_node(nd, node_su_idx[al_nid], su_records[node_su_idx[al_nid]])
                    break

    data_table_refs: Set[str] = set()
    cur_data_sec = ""
    in_data_sec = False
    in_vtable_sec = False
    for line in reloc_text.splitlines():
        sh = RELOC_SEC_HDR_RE.match(line)
        if sh:
            sec = sh.group(1)
            cur_data_sec = sec
            in_data_sec = sec.startswith((".rodata", ".data.rel.ro", ".data"))
            in_vtable_sec = ("_ZTV" in sec or "_ZTI" in sec or "_ZTS" in sec)
            continue
        if in_data_sec:
            rr = RELOC_ROW_RE.match(line.strip())
            if rr:
                try:
                    roff = int(rr.group(1), 16)
                except ValueError:
                    roff = -1
                sym = clean_reloc_symbol(rr.group(3))
                if sym and not sym.startswith("."):
                    is_vt = in_vtable_sec or any(
                        lo <= roff < hi for lo, hi in vtable_ranges.get(cur_data_sec, ())
                    )
                    if is_vt:
                        data_table_refs.add(f"__vtable__::{sym}")
                    else:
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
            tu_nodes, drefs, parse_errs = parse_obj_disassembly(
                tu_name, asm_txt, rel_txt, recs, obj_path=obj_path
            )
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
    vtable_dtor_targets: Set[str] = set()
    all_data_table_targets: Set[str] = set()
    intra_tu_table_targets: Dict[str, Set[str]] = {}

    for tu_name, drefs in tu_data_refs.items():
        for raw_sym in drefs:
            is_vtable_ref = raw_sym.startswith("__vtable__::")
            sym = raw_sym[len("__vtable__::") :] if is_vtable_ref else raw_sym
            for nid in resolve_sym(tu_name, sym):
                dem = all_nodes[nid].demangled
                if is_vtable_ref and ("::~" in dem or "_M_dispose(" in dem or "_M_destroy(" in dem):
                    vtable_dtor_targets.add(nid)
                    all_data_table_targets.add(nid)
                elif not is_vtable_ref:
                    all_data_table_targets.add(nid)
                    if all_nodes[nid].tu_name == tu_name:
                        intra_tu_table_targets.setdefault(tu_name, set()).add(nid)
                if not is_vtable_ref and "kernels_avx512" in tu_name:
                    portable_kt_targets.add(nid)
                elif not is_vtable_ref and any(
                    k in tu_name for k in ("kernels_scalar", "kernels_ssse3", "kernels_avx2", "kernels_neon")
                ):
                    portable_kt_targets.add(nid)
                    r2b32_kt_targets.add(nid)
                    shard_ec_kt_targets.add(nid)
                elif not is_vtable_ref and "regime2b32_kernels" in tu_name:
                    r2b32_kt_targets.add(nid)
                elif not is_vtable_ref and "shard_ec_kernels" in tu_name:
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

    dse_max_frame = max(
        (nd.frame_bytes for nd in all_nodes.values() if "dispatch_subset_erased" in nd.demangled),
        default=0,
    )
    rank0_relays: List[Tuple[str, str, List[str]]] = []
    for nid, nd in list(all_nodes.items()):
        dem = nd.demangled
        if ("ThreadContext" in dem or "SpinBarrier" in dem) and ("lambda" in dem or "_FUN" in dem or "__invoke" in dem):
            worker_tasks.add(nid)
        calls_pool_dispatch = any(
            "dispatch_subset_erased" in c or "dispatch_all" in c or "dispatch_subset" in c
            for c in nd.direct_callees
        )
        if calls_pool_dispatch:
            local_thunks: List[str] = []
            for sym in nd.addr_taken_syms:
                for t_nid in resolve_sym(nd.tu_name, sym):
                    worker_tasks.add(t_nid)
                    local_thunks.append(t_nid)
            if local_thunks:
                relay_id = f"{nid}::[rank0_dispatch]"
                all_nodes[relay_id] = FuncNode(
                    node_id=relay_id,
                    tu_name=nd.tu_name,
                    demangled="[PinnedThreadPool::dispatch_subset_erased rank-0 frame]",
                    frame_bytes=dse_max_frame,
                    qualifier="static",
                    location=nd.location,
                    su_matched=True,
                )
                rank0_relays.append((nid, relay_id, local_thunks))

    direct_graph: Dict[str, Set[str]] = {nid: set() for nid in all_nodes}
    adj: Dict[str, Set[str]] = {nid: set() for nid in all_nodes}
    for caller_nid, relay_id, local_thunks in rank0_relays:
        adj[caller_nid].add(relay_id)
        adj[relay_id].update(local_thunks)

    for nid, nd in all_nodes.items():
        if nid.endswith("::[rank0_dispatch]"):
            continue
        for c_sym in nd.direct_callees:
            for c_nid in resolve_sym(nd.tu_name, c_sym):
                direct_graph[nid].add(c_nid)
                adj[nid].add(c_nid)
        if "_FUN" in nd.demangled or "__invoke" in nd.demangled:
            for a_sym in nd.addr_taken_syms:
                for a_nid in resolve_sym(nd.tu_name, a_sym):
                    direct_graph[nid].add(a_nid)
                    adj[nid].add(a_nid)

        if nd.has_indirect_call:
            if "PinnedThreadPool::worker_loop" in nd.demangled:
                adj[nid].update(worker_tasks)
            elif "dispatch_subset_erased" in nd.demangled:
                # Worker threads 1..T-1 are audited via `worker_loop -> worker_tasks`;
                # rank-0 inline execution is audited via per-callsite `[rank0_dispatch]` relays.
                pass
            elif "IErasureCodec::zero_null_slice_par_noexcept(" in nd.demangled:
                adj[nid].update(v for v in all_nodes if "::encode_slice_zero_null(" in all_nodes[v].demangled)
            elif "pu_codec_object_span(" in nd.demangled:
                adj[nid].update(v for v in all_nodes if "::object_span(" in all_nodes[v].demangled)
            elif "pu_codec_describe(" in nd.demangled:
                adj[nid].update(v for v in all_nodes if "::describe_shard_ec(" in all_nodes[v].demangled)
            elif "pu_codec_symbol_bits(" in nd.demangled:
                adj[nid].update(v for v in all_nodes if "::config(" in all_nodes[v].demangled)
            elif "regime2b_tower_lch32" in nd.tu_name:
                adj[nid].update(r2b32_kt_targets)
                adj[nid].update(shard_ec_kt_targets)
            elif "portable_codecs" in nd.tu_name:
                adj[nid].update(portable_kt_targets)
                adj[nid].update(r2b32_kt_targets)
                adj[nid].update(shard_ec_kt_targets)
            elif any(
                k in nd.tu_name
                for k in (
                    "kernels_scalar",
                    "kernels_ssse3",
                    "kernels_avx2",
                    "kernels_avx512",
                    "kernels_neon",
                    "regime0_kernels",
                    "regime1_kernels",
                    "regime2b_kernels",
                    "regime2b32_kernels",
                    "shard_ec_kernels",
                )
            ):
                adj[nid].update(intra_tu_table_targets.get(nd.tu_name, set()))
            elif "shard_ec.cpp" in nd.tu_name or "parity_update" in nd.tu_name:
                adj[nid].update(shard_ec_kt_targets)
                adj[nid].update(intra_tu_table_targets.get(nd.tu_name, set()))
                if "IErasureCodec" in nd.demangled and any(
                    p in nd.demangled for p in ("path_b_", "path_c_", "slab_lch_")
                ):
                    adj[nid].update(v for v in codec_virtual_ops if "::lch_" in all_nodes[v].demangled)
                elif "IErasureCodec" in nd.demangled and any(
                    p in nd.demangled for p in ("replay_syn_slice", "compute_syn_slice", "preflight_syn_slice")
                ):
                    adj[nid].update(
                        v
                        for v in codec_virtual_ops
                        if "::encode_slice" in all_nodes[v].demangled
                        or "::zero_null_slice_par_noexcept(" in all_nodes[v].demangled
                    )
                elif "IErasureCodec" in nd.demangled or "PuBatchEntryArgs" in nd.demangled:
                    adj[nid].update(
                        v for v in codec_virtual_ops if "::verify_fused(" not in all_nodes[v].demangled
                    )
            elif any(r in nd.tu_name for r in ("regime0_direct", "regime1_gf256_lch", "regime2b_tower_lch")):
                adj[nid].update(shard_ec_kt_targets)
                adj[nid].update(intra_tu_table_targets.get(nd.tu_name, set()))
            elif "cheetah.cpp" in nd.tu_name:
                adj[nid].update(vtable_dtor_targets)
                if "query_preflight_wire_pkt" in nd.demangled or "preflight_encode_slice" in nd.demangled:
                    adj[nid].update(
                        v
                        for v in all_nodes
                        if "describe_shard_ec_wire(" in all_nodes[v].demangled
                        or "::encode_slice" in all_nodes[v].demangled
                        or "::zero_null_slice_par_noexcept(" in all_nodes[v].demangled
                    )
                elif "encode_plan_small_staged_fallback" in nd.demangled:
                    adj[nid].update(v for v in codec_virtual_ops if "::encode(" in all_nodes[v].demangled)
                elif "clear_prepared_repair_plan" not in nd.demangled:
                    adj[nid].update(codec_virtual_ops)
                    if "cheetah_repair_plan_execute" in nd.demangled:
                        adj[nid].update(all_data_table_targets)
                    else:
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
        "cheetah_repair_plan_prepare",
        "::repair_prepare(",
        "prepare_repair_plan",
        "Regime0RepairAccess::prepare_",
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

    unmatched_reachable = sorted(
        nid for nid in reachable if not nid.startswith(tuple(f"{t}::[su:" for t in pairs)) and not all_nodes[nid].su_matched
    )
    if unmatched_reachable:
        sample_u = ", ".join(
            f"{all_nodes[u].tu_name}::{all_nodes[u].demangled}" for u in unmatched_reachable[:8]
        )
        errors.append(
            f"Fail-closed: {len(unmatched_reachable)} reachable compiled function(s) failed to match any "
            f"compiler .su record (0 fabricated fallback frames allowed): {sample_u}"
        )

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

    # 8. Cross-TU `cheetah_plan_recover -> ::encode_prevalidated` virtual dispatch > 12,288 B -> FAIL (R2-P1-18)
    with tempfile.TemporaryDirectory() as raw_td:
        td = Path(raw_td)
        src_dir = td / "CMakeFiles" / "cheetah.dir" / "src"
        src_dir.mkdir(parents=True, exist_ok=True)
        hdr = src_dir / "ic.hpp"
        hdr.write_text(
            """
            #pragma once
            #include <cstdint>
            struct IErasureCodec {
                virtual ~IErasureCodec() = default;
                virtual int encode_prevalidated(uint8_t* p) const noexcept = 0;
            };
            """,
            encoding="utf-8",
        )
        c1 = src_dir / "cheetah.cpp"
        c2 = src_dir / "regime2b_tower_lch.cpp"
        c1.write_text(
            """
            #include "ic.hpp"
            extern "C" __attribute__((noinline)) int cheetah_plan_recover(const IErasureCodec* c, uint8_t* p) {
                alignas(64) uint8_t stage[7000];
                stage[0] = p[0];
                asm volatile("" :: "r"(stage) : "memory");
                return c->encode_prevalidated(stage);
            }
            """,
            encoding="utf-8",
        )
        c2.write_text(
            """
            #include "ic.hpp"
            struct BigCodec final : IErasureCodec {
                __attribute__((noinline)) int encode_prevalidated(uint8_t* p) const noexcept override {
                    alignas(64) uint8_t slab[6500];
                    slab[0] = p[0];
                    asm volatile("" :: "r"(slab) : "memory");
                    return slab[0];
                }
            };
            const IErasureCodec* make_big() noexcept {
                static const BigCodec kB{};
                return &kB;
            }
            """,
            encoding="utf-8",
        )
        subprocess.run(
            ["g++", "-O2", "-std=c++20", "-fno-exceptions", "-fno-rtti", "-fstack-usage", "-c", str(c1), "-o", str(src_dir / "cheetah.cpp.o")],
            check=True,
        )
        subprocess.run(
            ["g++", "-O2", "-std=c++20", "-fno-exceptions", "-fno-rtti", "-fstack-usage", "-c", str(c2), "-o", str(src_dir / "regime2b_tower_lch.cpp.o")],
            check=True,
        )
        ok8, max8, errs8, _ = audit_worker_stacks(td, FROZEN_MAX_WORKER_STACK_BYTES)
        if ok8 or max8 < 13500:
            raise AssertionError(
                f"Self-test #8 (cheetah_plan_recover -> ::encode_prevalidated > 12 KiB) failed to reject: ok={ok8}, max_b={max8}, errs={errs8}"
            )

    # 9. Clang mangled `.su` format (`file:line:_ZN...`) + `D0Ev -> D2Ev` chain > 12,288 B -> FAIL (R2-P0-02 / R2-P1-18)
    with tempfile.TemporaryDirectory() as raw_td:
        td = Path(raw_td)
        _compile_fixture(
            td,
            """
            #include <cstdint>
            struct BaseObj {
                virtual ~BaseObj() = default;
            };
            struct HeavyDtor : BaseObj {
                uint8_t x = 0;
                __attribute__((noinline)) ~HeavyDtor() override {
                    alignas(64) uint8_t tmp[8192];
                    tmp[0] = x;
                    asm volatile("" :: "r"(tmp) : "memory");
                }
            };
            __attribute__((noinline)) BaseObj* make_heavy() { return new HeavyDtor(); }
            extern "C" __attribute__((noinline)) void cheetah_plan_recover_dtor(BaseObj* b, uint8_t* p) {
                alignas(64) uint8_t local_b[5000];
                local_b[0] = p[0];
                asm volatile("" :: "r"(local_b) : "memory");
                delete b;
            }
            """,
        )
        obj9 = next(td.rglob("*.o"))
        su9 = next(td.rglob("*.su"))
        # Rewrite .su into exact Clang mangled 3-field format (`fixture.cpp:line:mangled_sym\tbytes\tstatic`)
        sym_out9 = subprocess.check_output(["readelf", "-Ws", str(obj9)], text=True)
        clang_lines: List[str] = []
        seen_m9: Set[str] = set()
        for ln9 in sym_out9.splitlines():
            ps9 = ln9.split()
            if len(ps9) >= 8 and ps9[3] == "FUNC" and ps9[6] != "UND":
                snm = ps9[7]
                if snm in seen_m9 or snm.startswith("$"):
                    continue
                seen_m9.add(snm)
                fb9 = 8256 if ("HeavyDtorD2Ev" in snm or "HeavyDtorD1Ev" in snm) else (5056 if "cheetah_plan_recover_dtor" in snm else 32)
                clang_lines.append(f"fixture.cpp:10:{snm}\t{fb9}\tstatic")
        su9.write_text("\n".join(clang_lines) + "\n", encoding="utf-8")
        ok9, max9, errs9, _ = audit_worker_stacks(td, FROZEN_MAX_WORKER_STACK_BYTES)
        if ok9 or max9 < 13300 or any("failed to match" in e for e in errs9):
            raise AssertionError(
                f"Self-test #9 (Clang mangled .su D0Ev->D2Ev > 12 KiB) failed: ok={ok9}, max9={max9}, errs={errs9}"
            )

    # 10. Deleted .su record for reachable compiled function -> FAIL CLOSED (0 fake 32B fallback!)
    with tempfile.TemporaryDirectory() as raw_td:
        td = Path(raw_td)
        _compile_fixture(
            td,
            """
            #include <cstdint>
            __attribute__((noinline)) void helper_missing_su(uint8_t* p) {
                asm volatile("" :: "r"(p) : "memory");
            }
            extern "C" __attribute__((noinline)) void cheetah_plan_encode_miss(uint8_t* p) {
                helper_missing_su(p);
            }
            """,
        )
        su10 = next(td.rglob("*.su"))
        kept10 = [ln for ln in su10.read_text(encoding="utf-8").splitlines() if "helper_missing_su" not in ln]
        su10.write_text("\n".join(kept10) + "\n", encoding="utf-8")
        ok10, _, errs10, _ = audit_worker_stacks(td, FROZEN_MAX_WORKER_STACK_BYTES)
        if ok10 or not any("failed to match any compiler .su record" in e for e in errs10):
            raise AssertionError(
                f"Self-test #10 (missing .su record for reachable function) failed to reject: ok={ok10}, errs={errs10}"
            )

    print(
        "[PASS] verify_worker_stack.py --self-test: all 10 positive & negative call-graph, "
        "Clang/GCC .su, virtual recover->encode_prevalidated, D0->D2, VLA, recursion, and ratchet self-tests passed!"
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
