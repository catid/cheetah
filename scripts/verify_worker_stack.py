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
    if st.startswith("_Idxs = ") and st.endswith("]") and "tuple" in location:
        return "std::__tuple_cmp()"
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
    unused_vals: List[str] = []
    for key, val in bindings:
        pat_k = re.compile(rf"\b{re.escape(key)}\b")
        if pat_k.search(base):
            base = pat_k.sub(lambda _, v=val: v, base)
        else:
            unused_vals.append(val)
    if unused_vals and "(" in base:
        ang = 0
        fp = -1
        for idx_c, ch_c in enumerate(base):
            if ch_c == "<":
                ang += 1
            elif ch_c == ">" and ang > 0:
                ang -= 1
            elif ch_c == "(" and ang == 0:
                fp = idx_c
                break
        if fp > 0 and base[fp - 1] != ">":
            base = f"{base[:fp]}<{', '.join(unused_vals)}>{base[fp:]}"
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
                after = j + m_tail.end()
                if s.startswith("::operator()(", after):
                    out.append("<lambda>(")
                    i = after + len("::operator()(")
                elif re.match(r"^\s*(?:const|mutable|noexcept|\s)*$", s[after:]):
                    lam_args = s[i + 7 : j]
                    out.append(f"<lambda>{lam_args}")
                    i = after
                else:
                    out.append("<lambda>")
                    i = after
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
                after = j + 1
                if s.startswith("::operator()(", after):
                    out.append("<lambda>(")
                    i = after + len("::operator()(")
                elif re.match(r"^\s*(?:const|mutable|noexcept|\s)*$", s[after:]):
                    lam_args = s[i + 7 : j]
                    out.append(f"<lambda>{lam_args}")
                    i = after
                else:
                    out.append("<lambda>")
                    i = after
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

def _strip_enclosing_fn_scope_params(s: str) -> str:
    """Turn `outer(int, Foo*)::<lambda>::_FUN(void*)` into `outer::<lambda>::_FUN(void*)`."""
    out: List[str] = []
    i = 0
    n = len(s)
    angle = 0
    while i < n:
        if s.startswith("operator<=>", i) or s.startswith("operator()", i):
            tok = "operator<=>" if s.startswith("operator<=>", i) else "operator()"
            out.append(tok)
            i += len(tok)
            continue
        ch = s[i]
        if ch == "<":
            angle += 1
            out.append(ch)
            i += 1
            continue
        if ch == ">" and angle > 0:
            angle -= 1
            out.append(ch)
            i += 1
            continue
        if ch == "(" and angle == 0:
            depth = 1
            j = i + 1
            while j < n and depth > 0:
                if s[j] == "(":
                    depth += 1
                elif s[j] == ")":
                    depth -= 1
                j += 1
            k = j
            while k < n and s[k].isspace():
                k += 1
            for kw in ("const", "mutable", "noexcept"):
                if s.startswith(kw, k) and (k + len(kw) == n or not (s[k + len(kw)].isalnum() or s[k + len(kw)] == "_")):
                    k += len(kw)
                    while k < n and s[k].isspace():
                        k += 1
            if s.startswith("::", k):
                i = k
                continue
        out.append(ch)
        i += 1
    return "".join(out)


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
    s = _strip_enclosing_fn_scope_params(re.sub(r"\s+", " ", s).strip())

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
        if not stem_only.endswith("::_FUN"):
            stem_only += "::_FUN"
    elif _is_lambda_call_sig(s):
        if not stem_only.endswith("::<lambda>"):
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


_CXXFILT_CMD = "c++filt"
_READELF_CMD = "readelf"
_OBJDUMP_CMD = "objdump"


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
    indirect_slot_offs: Set[int] = field(default_factory=set)
    has_untyped_indirect: bool = False
    raw_aliases: Set[str] = field(default_factory=set)
    demangled_aliases: Set[str] = field(default_factory=set)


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

    # Inherit qualified stem for GCC `-fstack-usage` truncated clone records (`0(...)`, `constprop(...)`,
    # `isra(...)`, `part(...)`) when a sibling `.su` record exists at the exact same `file:line:col`.
    def _extract_decl_stem_before_params(decl: str) -> Optional[str]:
        if re.match(r"^(?:\d+|constprop|isra|part)\(", decl):
            return None
        ang = 0
        par = 0
        for idx, ch in enumerate(decl):
            if ch == "<":
                ang += 1
            elif ch == ">" and ang > 0:
                ang -= 1
            elif ch == "(" and ang == 0:
                # Skip `operator()` token
                prev = decl[:idx].rstrip()
                if prev.endswith("operator") and idx + 1 < len(decl) and decl[idx + 1] == ")":
                    continue
                if par == 0:
                    stem = decl[:idx].strip()
                    return stem if ("::" in stem or " " in stem) else None
                par += 1
            elif ch == ")" and ang == 0 and par > 0:
                par -= 1
        return None

    loc_to_stems: Dict[str, List[str]] = {}
    for rec in records:
        if not rec.is_mangled:
            st = _extract_decl_stem_before_params(rec.raw_sig)
            if st:
                lst = loc_to_stems.setdefault(rec.location, [])
                if st not in lst:
                    lst.append(st)
    for rec in records:
        if not rec.is_mangled:
            m_tr = re.match(r"^(\d+|constprop|isra|part)(\(.*\)(?:\s*const)?(?:\s*noexcept)?)$", rec.raw_sig)
            if m_tr:
                sib_stems = loc_to_stems.get(rec.location, ())
                if len(sib_stems) == 1:
                    rec.raw_sig = f"{sib_stems[0]}{m_tr.group(2)}"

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
        if "GF65536" in demangled or "PortableTowerLCH::" in demangled:
            return 16
        return 24
    if "shard_ec" in tu_name:
        return 24  # binary tree / Half-GCD over N <= 2^24
    return None


def clean_reloc_symbol(raw_val: str) -> str:
    s = raw_val.strip()
    s = re.sub(r"\s*\[clone \.cold[^\]]*\]$", "", s).strip()
    s = re.sub(r"[+-]0x[0-9a-fA-F]+$", "", s).strip()
    return s


def parse_reloc_target(raw_val: str) -> Tuple[str, int]:
    """Return `(base_symbol_or_section, signed_addend)` from an objdump relocation value."""
    s = raw_val.strip()
    s = re.sub(r"\s*\[clone \.cold[^\]]*\]$", "", s).strip()
    m_off = re.match(r"^(.*?)([+-])0x([0-9a-fA-F]+)$", s)
    if m_off:
        base = m_off.group(1).strip()
        add = int(m_off.group(3), 16) * (-1 if m_off.group(2) == "-" else 1)
        return base, add
    return s, 0


def classify_library_target(path: Path) -> Optional[str]:
    """Return the library target key (`cheetah`, `cheetah_internal_static`, or `default`) or None if non-library."""
    parts = path.parts
    s = str(path).replace("\\", "/")
    if "CompilerId" in s or "CMakeScratch" in s:
        return None
    for i, comp in enumerate(parts):
        if comp.endswith(".dir") and i > 0 and parts[i - 1] == "CMakeFiles":
            tgt = comp[:-4]
            if any(
                tgt.startswith(p)
                for p in (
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
                return None
            rel_after = "/".join(parts[i + 1 :])
            if not rel_after.startswith("src/"):
                return None
            return tgt
    return "default"


def is_library_su_or_obj(path: Path) -> bool:
    return classify_library_target(path) is not None


def discover_target_tu_pairs(
    build_dir: Path,
) -> Tuple[Dict[str, Dict[str, Tuple[Path, Path]]], List[str]]:
    errors: List[str] = []
    if not build_dir.exists():
        return {}, [f"Build directory does not exist: {build_dir}"]

    su_by_tgt: Dict[str, List[Path]] = {}
    obj_by_tgt: Dict[str, List[Path]] = {}
    for p in sorted(build_dir.rglob("*.su")):
        tgt = classify_library_target(p)
        if tgt is not None:
            su_by_tgt.setdefault(tgt, []).append(p)
    for p in sorted(build_dir.rglob("*.o")) + sorted(build_dir.rglob("*.obj")):
        tgt = classify_library_target(p)
        if tgt is not None:
            obj_by_tgt.setdefault(tgt, []).append(p)

    all_tgts = sorted(set(su_by_tgt.keys()) | set(obj_by_tgt.keys()))
    if not all_tgts or not any(su_by_tgt.values()):
        for tgt in all_tgts:
            for of in obj_by_tgt.get(tgt, ()):
                errors.append(f"[{tgt}] Compiled library object missing matching .su file: {of}")
        if not errors:
            errors.append(
                f"No library .su files found under {build_dir} "
                "(compile with -DCMAKE_CXX_FLAGS='-fstack-usage' -DCMAKE_C_FLAGS='-fstack-usage')"
            )
        return {}, errors

    target_pairs: Dict[str, Dict[str, Tuple[Path, Path]]] = {}
    for tgt in all_tgts:
        su_files = su_by_tgt.get(tgt, [])
        obj_files = obj_by_tgt.get(tgt, [])
        su_by_stem: Dict[Path, Path] = {sf.with_suffix(""): sf for sf in su_files}
        pairs: Dict[str, Tuple[Path, Path]] = {}
        matched_su: Set[Path] = set()

        for of in obj_files:
            base = of.with_suffix("")
            sf = su_by_stem.get(base)
            if sf is None and base.suffix in (".cpp", ".c", ".cc"):
                sf = su_by_stem.get(base.with_suffix(""))
            if sf is None:
                errors.append(f"[{tgt}] Compiled library object missing matching .su file: {of}")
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
                errors.append(f"[{tgt}] Fail-closed: orphan .su file missing compiled object (.o/.obj): {sf}")

        if pairs:
            target_pairs[tgt] = pairs

    return target_pairs, errors


def _looks_mangled_itanium(sym: str) -> bool:
    return sym.startswith("_Z") or sym.startswith("__Z")


def batch_demangle_symbols(syms: Sequence[str], errors: List[str]) -> Dict[str, str]:
    uniq = sorted({s for s in syms if s})
    if not uniq:
        return {}
    out: Dict[str, str] = {}
    try:
        proc = subprocess.run(
            [_CXXFILT_CMD],
            input="\n".join(uniq) + "\n",
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
        )
        dem_lines = proc.stdout.splitlines()
        if len(dem_lines) != len(uniq):
            errors.append(
                f"Fail-closed: `{_CXXFILT_CMD}` output line-count mismatch: expected {len(uniq)}, got {len(dem_lines)}"
            )
            return {}
        still_mangled: List[str] = []
        for raw_s, dem_s in zip(uniq, dem_lines):
            d = dem_s.strip()
            if _looks_mangled_itanium(raw_s) and d == raw_s:
                still_mangled.append(raw_s)
            out[raw_s] = d
        if still_mangled:
            for alt_tool in ("llvm-cxxfilt", "llvm-cxxfilt-20", "llvm-cxxfilt-18"):
                if _CXXFILT_CMD == "c++filt" and shutil.which(alt_tool):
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
                                ds_clean = ds.strip()
                                if ds_clean and ds_clean != rs:
                                    out[rs] = ds_clean
                        still_mangled = [rs for rs in still_mangled if out.get(rs, rs) == rs]
                        if not still_mangled:
                            break
                    except Exception:
                        pass
            # Handle compiler clone suffixes (`_ZN...fooEv.part.0`) if base symbol genuinely demangles
            for rs in list(still_mangled):
                m_dot = re.match(r"^(_?_Z[^.]+)((?:\.(?:part|constprop|isra|cold|llvm)(?:\.[0-9]+)?)+)$", rs)
                if m_dot:
                    base_m, suf_m = m_dot.group(1), m_dot.group(2)
                    p_sub = subprocess.run(
                        [_CXXFILT_CMD],
                        input=base_m + "\n",
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        check=True,
                    )
                    dem_b = p_sub.stdout.strip()
                    if dem_b and dem_b != base_m and not _looks_mangled_itanium(dem_b):
                        out[rs] = f"{dem_b} [clone {suf_m}]"
            # R3-P0-11: Fail closed on any unresolved mangled C++ symbol (0 fabricated token signatures!)
            unresolved = [rs for rs in still_mangled if out.get(rs, rs) == rs]
            if unresolved:
                errors.append(
                    f"Fail-closed: {len(unresolved)} mangled C++ symbol(s) could not be demangled: "
                    f"{unresolved[:8]}"
                )
        for raw_s in uniq:
            d = out[raw_s]
            if _looks_mangled_itanium(raw_s) and ("D0Ev" in raw_s) and ("~" in d) and "[deleting dtor]" not in d:
                out[raw_s] = f"{d} [deleting dtor]"
        return out
    except Exception as exc:
        errors.append(f"Fail-closed: required demangler `{_CXXFILT_CMD}` failed: {exc}")
        return {}


@dataclass
class ElfObjectMeta:
    sym_to_body: Dict[str, Tuple[str, int, str]] = field(default_factory=dict)
    body_aliases: Dict[Tuple[str, int], List[str]] = field(default_factory=dict)
    vtable_ranges: Dict[str, List[Tuple[int, int]]] = field(default_factory=dict)
    kt_kind_ranges: Dict[str, List[Tuple[int, int, str]]] = field(default_factory=dict)
    sec_addr_to_sym: Dict[Tuple[str, int], str] = field(default_factory=dict)
    sec_func_ranges: Dict[str, List[Tuple[int, int, str]]] = field(default_factory=dict)
    cold_sec_addrs: Set[Tuple[str, int]] = field(default_factory=set)


def parse_elf_func_bodies(
    obj_path: Optional[Path],
    errors: List[str],
) -> ElfObjectMeta:
    """Extract ELF section names, function bodies, same-body aliases, and section+offset lookup maps (fail-closed)."""
    meta = ElfObjectMeta()
    if obj_path is None or not obj_path.is_file():
        errors.append(f"Fail-closed: missing ELF object file for metadata extraction: {obj_path}")
        return meta
    sec_names: Dict[str, str] = {}
    try:
        sec_proc = subprocess.run(
            [_READELF_CMD, "-SW", str(obj_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
        )
        for ln in sec_proc.stdout.splitlines():
            m_s = re.match(r"^\s*\[\s*(\d+)\]\s+(\S+)", ln)
            if m_s:
                sec_names[m_s.group(1)] = m_s.group(2)
        sym_proc = subprocess.run(
            [_READELF_CMD, "-Ws", str(obj_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
        )
    except Exception as exc:
        errors.append(f"Fail-closed: `{_READELF_CMD}` metadata extraction failed on {obj_path}: {exc}")
        return meta

    if not sec_names:
        errors.append(f"Fail-closed: `{_READELF_CMD} -SW` returned zero ELF sections on {obj_path}")
        return meta

    for ln in sym_proc.stdout.splitlines():
        parts = ln.split()
        if len(parts) < 8:
            continue
        stype = parts[3]
        if stype not in ("FUNC", "OBJECT"):
            continue
        shndx = parts[-2]
        raw_sym_col = parts[-1].strip()
        if shndx in ("UND", "ABS"):
            continue
        sec_nm = sec_names.get(shndx, "")
        try:
            val = int(parts[1], 16)
            sz = int(parts[2], 0)
        except ValueError:
            continue
        if stype == "OBJECT":
            if raw_sym_col.startswith(("_ZTV", "_ZTI", "_ZTS")):
                meta.vtable_ranges.setdefault(sec_nm, []).append((val, val + max(sz, 8)))
            elif "ShardEC" in raw_sym_col or "shard_ec" in raw_sym_col:
                meta.kt_kind_ranges.setdefault(sec_nm, []).append((val, val + max(sz, 8), "__shard_ec_kt__"))
            elif "R2B32" in raw_sym_col or "r2b32" in raw_sym_col:
                meta.kt_kind_ranges.setdefault(sec_nm, []).append((val, val + max(sz, 8), "__r2b32_kt__"))
            elif (
                "PortableKernelImpl" in raw_sym_col
                or "PortableTable" in raw_sym_col
                or "portable_table" in raw_sym_col
            ):
                meta.kt_kind_ranges.setdefault(sec_nm, []).append((val, val + max(sz, 8), "__portable_kt__"))
            elif sz >= 8:
                meta.kt_kind_ranges.setdefault(sec_nm, []).append((val, val + sz, "__data_tbl__"))
            continue
        if not raw_sym_col or raw_sym_col.startswith("$"):
            continue
        if re.search(r"\.cold(?:\.\d+)?$", raw_sym_col):
            meta.cold_sec_addrs.add((sec_nm, val))
            continue
        body_key = (shndx, val)
        meta.sym_to_body[raw_sym_col] = (shndx, val, sec_nm)
        lst = meta.body_aliases.setdefault(body_key, [])
        if raw_sym_col not in lst:
            lst.append(raw_sym_col)
        meta.sec_addr_to_sym.setdefault((sec_nm, val), raw_sym_col)
        meta.sec_func_ranges.setdefault(sec_nm, []).append((val, val + max(sz, 1), raw_sym_col))
    return meta


def _resolve_section_offset_sym(
    meta: ElfObjectMeta,
    sec_nm: str,
    target_addr: int,
) -> Tuple[Optional[str], bool]:
    """Resolve `(sec_nm, target_addr)` to `(func_sym, is_cold_split)`."""
    if (sec_nm, target_addr) in meta.cold_sec_addrs or sec_nm == ".text.unlikely" or sec_nm.endswith(".cold"):
        hit = meta.sec_addr_to_sym.get((sec_nm, target_addr))
        if hit is not None:
            return hit, False
        return None, True
    exact = meta.sec_addr_to_sym.get((sec_nm, target_addr))
    if exact is not None:
        return exact, False
    for lo, hi, fn_sym in meta.sec_func_ranges.get(sec_nm, ()):
        if lo <= target_addr < hi:
            return fn_sym, False
    return None, False


def _is_independently_compatible_su(
    raw_sym: str,
    demangled: str,
    rec: SuRecord,
    dem_map: Dict[str, str],
) -> bool:
    """Verify independent identity compatibility before allowing Stage-3 monotonic `.text` interval binding."""
    clean_dem = demangled.replace(" [deleting dtor]", "").strip()
    rec_dem = (
        dem_map.get(rec.raw_sig, rec.raw_sig).replace(" [deleting dtor]", "").strip()
        if rec.is_mangled
        else rec.raw_sig.strip()
    )
    body_keys = set(canonical_name_keys(clean_dem))
    rec_keys = set(canonical_name_keys(rec_dem, location=rec.location))
    if body_keys & rec_keys:
        return True

    m_clones = list(re.finditer(r"\.(part|constprop|isra)\.(\d+)", raw_sym))
    if m_clones:
        valid_tags = {m.group(1) for m in m_clones} | {m.group(2) for m in m_clones}
        m_su_c = re.match(r"^(\d+|constprop|isra|part)\(.*\)(?:\s*const)?(?:\s*noexcept)?$", rec_dem)
        if m_su_c and m_su_c.group(1) in valid_tags:
            return True
        parent_dem = re.sub(r"\s*\[clone [^\]]*\]", "", clean_dem).strip()
        if set(canonical_name_keys(parent_dem)) & rec_keys:
            return True

    # GCC `toplev.cc` `strrchr(name, '.')` suffix truncation when a template argument contains `.`
    if not rec.is_mangled and len(rec_dem) >= 4:
        exp_dem = expand_gcc_with_clause(clean_dem)
        if f".{rec_dem}" in exp_dem or f".{rec_dem}" in clean_dem or f".{rec_dem}" in raw_sym:
            return True

    return False


_PTR_DATA_RELOC_TYPES: Set[str] = {
    "R_X86_64_64",
    "R_X86_64_32",
    "R_X86_64_32S",
    "R_386_32",
    "R_AARCH64_ABS64",
    "R_AARCH64_ABS32",
    "R_ARM_ABS32",
}
_X86_PCREL_RELOC_TYPES: Set[str] = {
    "R_X86_64_PC32",
    "R_X86_64_PLT32",
    "R_X86_64_GOTPCREL",
    "R_X86_64_GOTPCRELX",
    "R_X86_64_REX_GOTPCRELX",
}


def parse_obj_disassembly(
    tu_name: str,
    asm_text: str,
    reloc_text: str,
    su_records: Sequence[SuRecord],
    obj_path: Optional[Path] = None,
) -> Tuple[Dict[str, FuncNode], Set[str], List[str]]:
    errors: List[str] = []
    elf_meta = parse_elf_func_bodies(obj_path, errors)
    sym_to_body = elf_meta.sym_to_body
    body_aliases = elf_meta.body_aliases
    vtable_ranges = elf_meta.vtable_ranges

    raw_hdr_syms: List[str] = []
    for line in asm_text.splitlines():
        fm0 = FUNC_HDR_RE.match(line)
        if fm0:
            s_hdr = fm0.group(2).strip()
            raw_hdr_syms.append(re.sub(r"\.cold(?:\.\d+)?$", "", s_hdr))
    mangled_su_syms = [r.raw_sig for r in su_records if r.is_mangled]
    alias_syms = [s for lst in body_aliases.values() for s in lst]
    dem_map = batch_demangle_symbols([*raw_hdr_syms, *mangled_su_syms, *alias_syms], errors)
    if errors:
        return {}, set(), errors

    su_by_mangled: Dict[str, List[Tuple[int, SuRecord]]] = {}
    su_exact: Dict[str, List[Tuple[int, SuRecord]]] = {}
    su_stem: Dict[str, List[Tuple[int, SuRecord]]] = {}
    for idx_rec, rec in enumerate(su_records):
        if rec.is_mangled:
            su_by_mangled.setdefault(rec.raw_sig, []).append((idx_rec, rec))
            dem_sig = dem_map.get(rec.raw_sig, rec.raw_sig).replace(" [deleting dtor]", "")
        else:
            if re.match(r"^[A-Za-z_][\w]*$", rec.raw_sig):
                su_by_mangled.setdefault(rec.raw_sig, []).append((idx_rec, rec))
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
    accounted_alias_su_indices: Set[int] = set()
    node_raw_sym: Dict[str, str] = {}
    cur_node: Optional[FuncNode] = None
    cur_raw_sym: str = ""
    last_insn_was_call = False
    last_insn_was_tail_jmp = False
    last_insn_was_branch = False
    last_insn_end_addr: Optional[int] = None
    rodata_window = 0
    reg_slot_off: Dict[str, int] = {}
    rsp_slot_off: Dict[int, int] = {}
    rbp_slot_off: Dict[int, int] = {}
    branch_reg_snaps: Dict[int, Dict[str, int]] = {}
    prev_uncond_xfer = False
    jtable_regs: Set[str] = set()

    _X86_MEM_SLOT_RE = re.compile(r"^\*(-?(?:0x[0-9a-fA-F]+|\d+))?\(%([a-z0-9]+)\)$")
    _X86_REG_IND_RE = re.compile(r"^\*%([a-z0-9]+)$")
    _X86_MOV_LOAD_RE = re.compile(r"^(-?(?:0x[0-9a-fA-F]+|\d+))?\(%([a-z0-9]+)\),\s*%([a-z0-9]+)$")
    _X86_MOV_REG_RE = re.compile(r"^%([a-z0-9]+),\s*%([a-z0-9]+)$")
    _X86_MOV_SPILL_RE = re.compile(r"^%([a-z0-9]+),\s*(-?(?:0x[0-9a-fA-F]+|\d+))?\(%(rsp|rbp)\)$")
    _ARM_LDR_SLOT_RE = re.compile(r"^(x\d+),\s*\[(x\d+|sp)(?:,\s*#(-?(?:0x[0-9a-fA-F]+|\d+)))?\]$")
    _ARM_STR_SPILL_RE = re.compile(r"^(x\d+),\s*\[sp(?:,\s*#(-?(?:0x[0-9a-fA-F]+|\d+)))?\]$")

    def _invalidate_call_ret_regs() -> None:
        for r_ret in ("rax", "eax", "rdx", "edx", "x0", "x1"):
            reg_slot_off.pop(r_ret, None)

    def _record_indirect_site(node: FuncNode, op_str: str, is_arm_reg: bool = False) -> None:
        node.has_indirect_call = True
        s_op = op_str.strip()
        if is_arm_reg:
            reg_nm = s_op.lower()
            if reg_nm in reg_slot_off:
                node.indirect_slot_offs.add(reg_slot_off[reg_nm])
            else:
                node.has_untyped_indirect = True
            return
        m_mem = _X86_MEM_SLOT_RE.match(s_op)
        if m_mem:
            base_r = m_mem.group(2).lower()
            disp_v = int(m_mem.group(1), 0) if m_mem.group(1) else 0
            if base_r in ("rsp", "esp"):
                if disp_v in rsp_slot_off:
                    node.indirect_slot_offs.add(rsp_slot_off[disp_v])
                else:
                    node.has_untyped_indirect = True
            elif base_r == "rbp" and disp_v < 0:
                if disp_v in rbp_slot_off:
                    node.indirect_slot_offs.add(rbp_slot_off[disp_v])
                else:
                    node.has_untyped_indirect = True
            elif disp_v >= 0:
                node.indirect_slot_offs.add(disp_v)
            else:
                node.has_untyped_indirect = True
            return
        m_reg = _X86_REG_IND_RE.match(s_op)
        if m_reg:
            rn = m_reg.group(1).lower()
            if rn in reg_slot_off:
                node.indirect_slot_offs.add(reg_slot_off[rn])
            else:
                node.has_untyped_indirect = True
            return
        node.has_untyped_indirect = True

    def _bind_node(node: FuncNode, idx_rec: int, rec: SuRecord, bkey: Optional[Tuple[str, int]] = None) -> None:
        node.frame_bytes = rec.frame_bytes
        node.qualifier = rec.qualifier
        node.location = rec.location
        node.su_matched = True
        node_su_idx[node.node_id] = idx_rec
        used_su_indices.add(idx_rec)
        if bkey is not None:
            body_su_idx[bkey] = idx_rec
            for al in body_aliases.get(bkey, ()):
                for al_idx, _ in su_by_mangled.get(al, ()):
                    accounted_alias_su_indices.add(al_idx)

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
            if binfo is not None:
                for al in body_aliases.get((binfo[0], binfo[1]), ()):
                    node.raw_aliases.add(al)
                    al_dem = re.sub(r"\s*\[clone \.cold(?:\.\d+)?\]$", "", dem_map.get(al, al)).strip()
                    if al_dem:
                        node.demangled_aliases.add(al_dem)
                    if al not in cand_syms:
                        cand_syms.append(al)
            node.raw_aliases.add(base_sym)
            node.demangled_aliases.add(base_dem)

            if bkey is not None and bkey in body_su_idx:
                prev_idx = body_su_idx[bkey]
                _bind_node(node, prev_idx, su_records[prev_idx], bkey)
                nodes[nid] = node
                return node

            # Stage 1: Exact mangled symbol or same-body ELF alias ((shndx, st_value) C1==C2 / D1==D2)
            m_hits: List[Tuple[int, SuRecord]] = []
            for cs in cand_syms:
                for item in su_by_mangled.get(cs, ()):
                    if item not in m_hits:
                        m_hits.append(item)
            best_m = _pick_su_hit(m_hits, allow_reuse=(bkey is None))
            if best_m is not None:
                _bind_node(node, best_m[0], best_m[1], bkey)

            # Stage 2: Template-substituted + normalized demangled signature.
            is_comdat = binfo is not None and binfo[2].startswith((".text.", ".text.unlikely."))
            m_clone = re.search(r"(?:\.(part|constprop|isra)\.(\d+))+$", base_sym)
            is_gcc_clone = m_clone is not None
            if not node.su_matched and (not is_gcc_clone or is_comdat):
                c_kind = m_clone.group(1) if (m_clone and is_comdat) else None
                c_num = m_clone.group(2) if (m_clone and is_comdat) else None
                for cand_dem in [su_lookup_dem, *(d.replace(" [deleting dtor]", "") for d in sorted(node.demangled_aliases))]:
                    if node.su_matched:
                        break
                    keys = canonical_name_keys(cand_dem, clone_num=c_num, clone_kind=c_kind)
                    exact_ks = keys[:-1] if len(keys) > 1 else keys
                    for k in exact_ks:
                        hits = su_exact.get(k)
                        if hits and (len(hits) == 1 or is_comdat or bkey is None):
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
    # indices are never consumed by same-stem `.text` overloads before COMDAT matching runs.
    for hdr_sym in raw_hdr_syms:
        b_pre = sym_to_body.get(hdr_sym)
        if b_pre is not None and b_pre[2].startswith((".text.", ".text.unlikely.")):
            get_or_create_node(hdr_sym)

    for line in asm_text.splitlines():
        fm = FUNC_HDR_RE.match(line)
        if fm:
            cur_raw_sym = re.sub(r"\.cold(?:\.\d+)?$", "", fm.group(2).strip())
            cur_node = get_or_create_node(fm.group(2))
            last_insn_was_call = False
            last_insn_was_tail_jmp = False
            last_insn_was_branch = False
            last_insn_end_addr = None
            rodata_window = 0
            reg_slot_off.clear()
            rsp_slot_off.clear()
            rbp_slot_off.clear()
            branch_reg_snaps.clear()
            prev_uncond_xfer = False
            jtable_regs.clear()
            continue
        if cur_node is None:
            continue

        rm = RELOC_INLINE_RE.match(line)
        if rm:
            try:
                reloc_off = int(rm.group(1), 16)
            except ValueError:
                reloc_off = 0
            rtype = rm.group(2)
            rbase, radd = parse_reloc_target(rm.group(3))
            if not rbase:
                continue
            if rbase.startswith("."):
                if rbase.startswith(".rodata"):
                    rodata_window = 6
                    continue
                if rbase == ".text" or rbase.startswith(".text."):
                    pc_bias = 0
                    if rtype in _X86_PCREL_RELOC_TYPES and last_insn_end_addr is not None and last_insn_end_addr >= reloc_off:
                        pc_bias = last_insn_end_addr - reloc_off
                    target_addr = radd + pc_bias
                    resolved_sym, is_cold_split = _resolve_section_offset_sym(elf_meta, rbase, target_addr)
                    if is_cold_split:
                        continue
                    if resolved_sym is None:
                        errors.append(
                            f"{tu_name}: Fail-closed: unresolved section-relative code target "
                            f"{rbase}+{hex(target_addr)} in `{cur_node.demangled}` (raw `{rm.group(3).strip()}`)"
                        )
                        continue
                    rval = resolved_sym
                else:
                    continue
            else:
                rval = rbase

            if any(
                rval.startswith(exc)
                for exc in ("__stack_chk_fail", "__cxa_", "_Unwind_", "abort", "std::terminate", "std::__throw_")
            ):
                continue
            if rtype in ("R_X86_64_PLT32", "R_X86_64_PC32", "R_AARCH64_CALL26", "R_AARCH64_JUMP26"):
                if last_insn_was_call:
                    if not (last_insn_was_tail_jmp and (rval == cur_raw_sym or rval in cur_node.raw_aliases or rval == cur_node.demangled)):
                        cur_node.direct_callees.add(rval)
                elif not last_insn_was_branch:
                    cur_node.addr_taken_syms.add(rval)
            else:
                cur_node.addr_taken_syms.add(rval)
            continue

        im = INSN_LINE_RE.match(line)
        if im:
            try:
                insn_addr = int(im.group(1), 16)
            except ValueError:
                insn_addr = 0
            if insn_addr in branch_reg_snaps:
                snap = branch_reg_snaps[insn_addr]
                if prev_uncond_xfer:
                    reg_slot_off = dict(snap)
                else:
                    reg_slot_off = {k: v for k, v in reg_slot_off.items() if snap.get(k) == v}
            prev_uncond_xfer = False
            raw_hex_tokens = im.group(2).lower().split()
            raw_hex = " ".join(raw_hex_tokens)
            # On x86-64 each token is a 2-hex-digit byte; on ARM64 objdump prints one 8-hex-digit 4-byte word.
            insn_byte_len = sum(max(len(tok) // 2, 1) for tok in raw_hex_tokens)
            last_insn_end_addr = insn_addr + insn_byte_len
            is_unreloc_placeholder = raw_hex in (
                "e8 00 00 00 00",
                "e9 00 00 00 00",
                "94000000",
                "14000000",
            ) or raw_hex.endswith(" 00 00 00 00")
            mnem = im.group(3).lower()
            ops = im.group(4).strip()
            if mnem == "notrack":
                # x86-64 CET `notrack jmp *reg` is exclusively emitted for intra-function `switch` jump tables
                # (all C/C++ function entry points carry `endbr64` and never use `notrack`).
                last_insn_was_call = False
                last_insn_was_tail_jmp = False
                last_insn_was_branch = True
                continue
            if rodata_window > 0:
                rodata_window -= 1
            is_call_or_tail = False
            is_tail_jmp = False
            is_branch = False
            if mnem in ("call", "callq", "bl"):
                is_call_or_tail = True
                if ops.startswith("*"):
                    _record_indirect_site(cur_node, ops, is_arm_reg=False)
                elif mnem == "bl" and not DIRECT_TARGET_RE.match(ops):
                    cur_node.has_indirect_call = True
                    cur_node.has_untyped_indirect = True
                else:
                    tm = None if is_unreloc_placeholder else DIRECT_TARGET_RE.match(ops)
                    if tm:
                        tgt = clean_reloc_symbol(tm.group(1))
                        if tgt:
                            cur_node.direct_callees.add(tgt)
                _invalidate_call_ret_regs()
            elif mnem in ("blr",):
                is_call_or_tail = True
                _record_indirect_site(cur_node, ops, is_arm_reg=True)
                _invalidate_call_ret_regs()
            elif mnem in ("jmp", "jmpq", "b", "br"):
                is_call_or_tail = True
                is_tail_jmp = True
                prev_uncond_xfer = True
                if mnem == "br":
                    if rodata_window == 0:
                        _record_indirect_site(cur_node, ops, is_arm_reg=True)
                elif ops.startswith("*"):
                    m_jr = _X86_REG_IND_RE.match(ops.strip())
                    is_pic_switch_jt = m_jr is not None and m_jr.group(1).lower() in jtable_regs
                    if rodata_window == 0 and not is_pic_switch_jt:
                        _record_indirect_site(cur_node, ops, is_arm_reg=False)
                else:
                    m_loc_j = re.match(r"^([0-9a-fA-F]+)\s+<", ops)
                    if m_loc_j and not is_unreloc_placeholder:
                        t_a = int(m_loc_j.group(1), 16)
                        if t_a > insn_addr:
                            if t_a not in branch_reg_snaps:
                                branch_reg_snaps[t_a] = dict(reg_slot_off)
                            else:
                                branch_reg_snaps[t_a] = {
                                    k: v for k, v in branch_reg_snaps[t_a].items() if reg_slot_off.get(k) == v
                                }
                    tm = None if is_unreloc_placeholder else DIRECT_TARGET_RE.match(ops)
                    if tm:
                        tgt = clean_reloc_symbol(tm.group(1))
                        if tgt and tgt != cur_raw_sym and tgt not in cur_node.raw_aliases and tgt != cur_node.demangled:
                            cur_node.direct_callees.add(tgt)
            elif mnem in ("ret", "retq"):
                prev_uncond_xfer = True
            elif mnem.startswith("j") or mnem.startswith("b.") or mnem in ("cbz", "cbnz", "tbz", "tbnz"):
                is_branch = True
                m_loc_b = re.search(r"(?:^|,\s*)([0-9a-fA-F]+)\s+<", ops)
                if m_loc_b and not is_unreloc_placeholder:
                    t_a = int(m_loc_b.group(1), 16)
                    if t_a > insn_addr:
                        if t_a not in branch_reg_snaps:
                            branch_reg_snaps[t_a] = dict(reg_slot_off)
                        else:
                            branch_reg_snaps[t_a] = {
                                k: v for k, v in branch_reg_snaps[t_a].items() if reg_slot_off.get(k) == v
                            }
            else:
                if mnem in ("movslq", "movsxd") and ",4)," in ops.replace(" ", ""):
                    dst_jt = ops.rsplit(",", 1)[-1].strip().lstrip("%").lower()
                    jtable_regs.add(dst_jt)
                elif mnem in ("add", "addq") and "," in ops:
                    dst_jt = ops.rsplit(",", 1)[-1].strip().lstrip("%").lower()
                    # `add %rdx, %rcx` preserves `rcx` in `jtable_regs` when `rcx` came from `movslq (...,4)`
                elif "," in ops and "%" in ops and not mnem.startswith(("test", "cmp")):
                    dst_jt = ops.rsplit(",", 1)[-1].strip().lstrip("%").lower()
                    jtable_regs.discard(dst_jt)
                if mnem in ("mov", "movq"):
                    m_ld = _X86_MOV_LOAD_RE.match(ops)
                    m_rr = _X86_MOV_REG_RE.match(ops)
                    m_sp = _X86_MOV_SPILL_RE.match(ops)
                    if m_ld:
                        b_reg = m_ld.group(2).lower()
                        d_reg = m_ld.group(3).lower()
                        disp_ld = int(m_ld.group(1), 0) if m_ld.group(1) else 0
                        if b_reg in ("rsp", "esp"):
                            if disp_ld in rsp_slot_off:
                                reg_slot_off[d_reg] = rsp_slot_off[disp_ld]
                            else:
                                reg_slot_off.pop(d_reg, None)
                        elif b_reg == "rbp" and disp_ld < 0:
                            if disp_ld in rbp_slot_off:
                                reg_slot_off[d_reg] = rbp_slot_off[disp_ld]
                            else:
                                reg_slot_off.pop(d_reg, None)
                        elif disp_ld >= 0:
                            reg_slot_off[d_reg] = disp_ld
                        else:
                            reg_slot_off.pop(d_reg, None)
                    elif m_rr:
                        s_reg, d_reg = m_rr.group(1).lower(), m_rr.group(2).lower()
                        if s_reg in reg_slot_off:
                            reg_slot_off[d_reg] = reg_slot_off[s_reg]
                        else:
                            reg_slot_off.pop(d_reg, None)
                    elif m_sp:
                        s_reg = m_sp.group(1).lower()
                        disp_sp = int(m_sp.group(2), 0) if m_sp.group(2) else 0
                        sp_base = m_sp.group(3).lower()
                        if sp_base == "rsp":
                            if s_reg in reg_slot_off:
                                rsp_slot_off[disp_sp] = reg_slot_off[s_reg]
                            else:
                                rsp_slot_off.pop(disp_sp, None)
                        elif disp_sp < 0:
                            if s_reg in reg_slot_off:
                                rbp_slot_off[disp_sp] = reg_slot_off[s_reg]
                            else:
                                rbp_slot_off.pop(disp_sp, None)
                    elif "," in ops:
                        dst_tok = ops.rsplit(",", 1)[-1].strip()
                        m_rsp_clob = re.match(r"^(-?(?:0x[0-9a-fA-F]+|\d+))?\(%rsp\)$", dst_tok)
                        if m_rsp_clob:
                            rsp_slot_off.pop(int(m_rsp_clob.group(1), 0) if m_rsp_clob.group(1) else 0, None)
                        else:
                            reg_slot_off.pop(dst_tok.lstrip("%").lower(), None)
                elif mnem == "ldr":
                    m_al = _ARM_LDR_SLOT_RE.match(ops.lower())
                    if m_al:
                        d_reg = m_al.group(1)
                        b_reg = m_al.group(2)
                        disp_al = int(m_al.group(3), 0) if m_al.group(3) else 0
                        if b_reg == "sp":
                            if disp_al in rsp_slot_off:
                                reg_slot_off[d_reg] = rsp_slot_off[disp_al]
                            else:
                                reg_slot_off.pop(d_reg, None)
                        elif disp_al >= 0:
                            reg_slot_off[d_reg] = disp_al
                        else:
                            reg_slot_off.pop(d_reg, None)
                elif mnem == "str":
                    m_as = _ARM_STR_SPILL_RE.match(ops.lower())
                    if m_as:
                        s_reg = m_as.group(1)
                        disp_as = int(m_as.group(2), 0) if m_as.group(2) else 0
                        if s_reg in reg_slot_off:
                            rsp_slot_off[disp_as] = reg_slot_off[s_reg]
                        else:
                            rsp_slot_off.pop(disp_as, None)
                elif not mnem.startswith(("test", "cmp", "tst", "ccmp", "cmn", "ucomis", "comis", "ptest", "vptest")) and "," in ops:
                    if "%" in ops:
                        dst_tok = ops.rsplit(",", 1)[-1].strip()
                        m_rsp_clob = re.match(r"^(-?(?:0x[0-9a-fA-F]+|\d+))?\(%rsp\)$", dst_tok)
                        if m_rsp_clob:
                            rsp_slot_off.pop(int(m_rsp_clob.group(1), 0) if m_rsp_clob.group(1) else 0, None)
                        else:
                            reg_slot_off.pop(dst_tok.lstrip("%").lower(), None)
                    else:
                        reg_slot_off.pop(ops.split(",", 1)[0].strip().lower(), None)
                # Assembler-resolved intra-section address-taken function (e.g. x86 RIP-relative `lea ... # 40 <fn>` or ARM64 `adr x0, 40 <fn>`).
                # Note: ARM64 `adrp` computes a 4 KiB page base resolved by `R_AARCH64_ADR_*` relocation (handled above),
                # and unrelocated `adrp xN, 0` in `.o` prints `<current_section_sym>` at offset 0.
                if not is_unreloc_placeholder and mnem != "adrp":
                    m_rip = re.search(r"(?:#\s*|,\s*)[0-9a-fA-F]+\s+<([^+>]+)>\s*$", ops)
                    if m_rip:
                        ref_sym = clean_reloc_symbol(m_rip.group(1))
                        if ref_sym and ref_sym in sym_to_body:
                            cur_node.addr_taken_syms.add(ref_sym)

            last_insn_was_call = is_call_or_tail
            last_insn_was_tail_jmp = is_tail_jmp
            last_insn_was_branch = is_branch

    # Stage 2c (run before Stage 3 so K-to-K same-stem groups — e.g. multi-clone families and local-lambda
    # `_FUN` thunks — bind 1-to-1 in `.text` address order before anchor interval interpolation or clone reuse):
    unmatched_by_stem: Dict[str, List[FuncNode]] = {}
    for nid, nd in nodes.items():
        if nd.su_matched:
            continue
        clean_d = re.sub(r"\s*\[clone [^\]]*\]", "", nd.demangled.replace(" [deleting dtor]", "")).strip()
        ks = canonical_name_keys(clean_d)
        if ks:
            unmatched_by_stem.setdefault(ks[-1], []).append(nd)
    for stem_k, u_nodes in unmatched_by_stem.items():
        avail_st = [item for item in su_stem.get(stem_k, ()) if item[0] not in used_su_indices]
        if len(u_nodes) == len(avail_st) and len(avail_st) > 0:
            u_sorted = sorted(
                u_nodes,
                key=lambda nd_x: sym_to_body.get(node_raw_sym.get(nd_x.node_id, ""), ("", 0, ""))[1],
            )
            for nd_u, (su_i, rec_u) in zip(u_sorted, avail_st):
                rs_u = node_raw_sym.get(nd_u.node_id, "")
                bi_u = sym_to_body.get(rs_u)
                bk_u = (bi_u[0], bi_u[1]) if bi_u is not None else None
                _bind_node(nd_u, su_i, rec_u, bk_u)

    # Stage 3 (R3-P0-10): Preserve all verified Stage-1/Stage-2/2c bindings unconditionally (NEVER overwrite!).
    # Compute the Longest Increasing Subsequence (LIS) of `(body_pos, su_pos)` anchors (immune to out-of-order
    # `_FUN` static thunks emitted at `.text` head) and bind remaining unmatched non-COMDAT `.text` bodies
    # within strictly monotonic anchor intervals ONLY when counts match 1-to-1 AND every pair passes
    # `_is_independently_compatible_su`.
    if any(not nd.su_matched for nd in nodes.values()) and sym_to_body:
        import bisect

        comdat_used_su: Set[int] = set()
        text_bodies: List[Tuple[int, Tuple[str, int], List[FuncNode]]] = []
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

        for bkey, bnodes in sorted(by_body_nodes.items(), key=lambda kv: kv[0][1]):
            text_bodies.append((bkey[1], bkey, bnodes))

        non_comdat_su: List[Tuple[int, SuRecord]] = [
            (i, r) for i, r in enumerate(su_records) if i not in comdat_used_su
        ]
        if non_comdat_su and text_bodies:
            su_pos_map = {su_i: pos for pos, (su_i, _) in enumerate(non_comdat_su)}
            raw_anchors: List[Tuple[int, int]] = []
            for b_pos, (_, _, bnodes) in enumerate(text_bodies):
                m_idxs = [
                    node_su_idx[nd.node_id]
                    for nd in bnodes
                    if nd.su_matched and nd.node_id in node_su_idx and node_su_idx[nd.node_id] in su_pos_map
                ]
                if m_idxs:
                    raw_anchors.append((b_pos, su_pos_map[m_idxs[0]]))

            # Patience-sorting LIS on `sp` across strictly increasing `b_pos`
            anchors: List[Tuple[int, int]] = []
            if raw_anchors:
                tails_sp: List[int] = []
                tails_idx: List[int] = []
                prev_idx: List[int] = [-1] * len(raw_anchors)
                for idx_a, (_, sp) in enumerate(raw_anchors):
                    pos_t = bisect.bisect_left(tails_sp, sp)
                    if pos_t == len(tails_sp):
                        tails_sp.append(sp)
                        tails_idx.append(idx_a)
                    else:
                        tails_sp[pos_t] = sp
                        tails_idx[pos_t] = idx_a
                    if pos_t > 0:
                        prev_idx[idx_a] = tails_idx[pos_t - 1]
                cur_a = tails_idx[-1]
                while cur_a != -1:
                    anchors.append(raw_anchors[cur_a])
                    cur_a = prev_idx[cur_a]
                anchors.reverse()

            anchor_b_set = {b_p for b_p, _ in anchors}
            bounds = [(-1, -1), *anchors, (len(text_bodies), len(non_comdat_su))]
            for (b_lo, s_lo), (b_hi, s_hi) in zip(bounds, bounds[1:]):
                unmatched_b = [
                    b_idx
                    for b_idx in range(b_lo + 1, b_hi)
                    if b_idx not in anchor_b_set and any(not nd.su_matched for nd in text_bodies[b_idx][2])
                ]
                if not unmatched_b:
                    continue
                cand_slice = [
                    (su_i, rec)
                    for (su_i, rec) in non_comdat_su[s_lo + 1 : s_hi]
                    if su_i not in used_su_indices
                ]
                if len(unmatched_b) == len(cand_slice):
                    all_compat = True
                    for b_idx, (_, rec) in zip(unmatched_b, cand_slice):
                        for nd in text_bodies[b_idx][2]:
                            if not nd.su_matched and not _is_independently_compatible_su(
                                node_raw_sym.get(nd.node_id, ""), nd.demangled, rec, dem_map
                            ):
                                all_compat = False
                                break
                        if not all_compat:
                            break
                    if all_compat:
                        for b_idx, (su_i, rec) in zip(unmatched_b, cand_slice):
                            bkey_cur = text_bodies[b_idx][1]
                            for nd in text_bodies[b_idx][2]:
                                if not nd.su_matched:
                                    _bind_node(nd, su_i, rec, bkey_cur)

        # Propagate verified bindings across same-body ELF aliases (e.g. C1/C2 or D1/D2)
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
                    _bind_node(nd, node_su_idx[al_nid], su_records[node_su_idx[al_nid]], (binfo[0], binfo[1]))
                    break

    # Stage 2b: After Stage 2c and Stage 3, bind any remaining compiler clones that share a single `.su` record
    for nid, nd in nodes.items():
        if nd.su_matched:
            continue
        rsym = node_raw_sym.get(nid, "")
        binfo = sym_to_body.get(rsym)
        bkey_2b: Optional[Tuple[str, int]] = (binfo[0], binfo[1]) if binfo is not None else None
        if bkey_2b is not None and bkey_2b in body_su_idx:
            prev_idx = body_su_idx[bkey_2b]
            _bind_node(nd, prev_idx, su_records[prev_idx], bkey_2b)
            continue
        m_cl = re.search(r"(?:\.(part|constprop|isra)\.(\d+))+$", rsym)
        c_kind = m_cl.group(1) if m_cl else None
        c_num = m_cl.group(2) if m_cl else None
        clean_dem = re.sub(r"\s*\[clone [^\]]*\]", "", nd.demangled.replace(" [deleting dtor]", "")).strip()
        keys = canonical_name_keys(clean_dem, clone_num=c_num, clone_kind=c_kind)
        exact_ks = keys[:-1] if len(keys) > 1 else keys
        for k in exact_ks:
            hits_e = su_exact.get(k, ())
            avail_e = [item for item in hits_e if item[0] not in used_su_indices]
            if len(avail_e) == 1:
                _bind_node(nd, avail_e[0][0], avail_e[0][1], bkey_2b)
                break
            if not avail_e and len(hits_e) >= 1 and m_cl is not None:
                best_reuse = max(hits_e, key=lambda item: item[1].frame_bytes)
                _bind_node(nd, best_reuse[0], best_reuse[1], bkey_2b)
                break
        if not nd.su_matched and keys and keys[-1] in su_stem:
            hits_st = su_stem[keys[-1]]
            avail_s = [item for item in hits_st if item[0] not in used_su_indices]
            if len(avail_s) == 1:
                _bind_node(nd, avail_s[0][0], avail_s[0][1], bkey_2b)
            elif not avail_s and len(hits_st) == 1 and m_cl is not None:
                _bind_node(nd, hits_st[0][0], hits_st[0][1], bkey_2b)

    # Reject stale/unmatched `.su` records that do not correspond to any compiled body or alias in `.o` (R3-P0-10)
    stale_su = [
        su_records[i]
        for i in range(len(su_records))
        if i not in used_su_indices and i not in accounted_alias_su_indices
    ]
    if stale_su:
        sample_st = ", ".join(f"{r.location}:{r.raw_sig} ({r.frame_bytes} B)" for r in stale_su[:6])
        errors.append(
            f"{tu_name}: Fail-closed: {len(stale_su)} stale or ambiguous .su record(s) did not match any "
            f"compiled ELF function body: {sample_st}"
        )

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
                rtype_d = rr.group(2)
                rbase_d, radd_d = parse_reloc_target(rr.group(3))
                sym: Optional[str] = None
                if rbase_d and not rbase_d.startswith("."):
                    sym = rbase_d
                elif (
                    rbase_d
                    and (rbase_d == ".text" or rbase_d.startswith(".text."))
                    and rtype_d in _PTR_DATA_RELOC_TYPES
                ):
                    res_d, is_cold_d = _resolve_section_offset_sym(elf_meta, rbase_d, radd_d)
                    if not is_cold_d:
                        if res_d is None:
                            errors.append(
                                f"{tu_name}: Fail-closed: unresolved section-relative function pointer in "
                                f"{cur_data_sec} -> {rbase_d}+{hex(radd_d)}"
                            )
                        else:
                            sym = res_d
                if sym:
                    is_vt = in_vtable_sec or any(
                        lo <= roff < hi for lo, hi in vtable_ranges.get(cur_data_sec, ())
                    )
                    if is_vt:
                        data_table_refs.add(f"__vtable__::{sym}")
                    else:
                        kt_tag: Optional[str] = None
                        kt_off: Optional[int] = None
                        for lo, hi, tag_k in elf_meta.kt_kind_ranges.get(cur_data_sec, ()):
                            if lo <= roff < hi:
                                kt_tag = tag_k
                                if roff >= lo:
                                    kt_off = roff - lo
                                break
                        if kt_tag is not None:
                            if kt_off is not None:
                                data_table_refs.add(f"{kt_tag}@{kt_off}::{sym}")
                            else:
                                data_table_refs.add(f"{kt_tag}::{sym}")
                        else:
                            data_table_refs.add(sym)

    return nodes, data_table_refs, errors


def _audit_single_target_worker_stacks(
    target_name: str,
    pairs: Dict[str, Tuple[Path, Path]],
    max_worker_bytes: int,
) -> Tuple[bool, int, List[str], List[str]]:
    errors: List[str] = []
    all_nodes: Dict[str, FuncNode] = {}
    local_alias_to_nid: Dict[Tuple[str, str], str] = {}
    global_by_mangled: Dict[str, List[str]] = {}
    global_by_demangled: Dict[str, List[str]] = {}
    global_by_norm: Dict[str, List[str]] = {}
    tu_data_refs: Dict[str, Set[str]] = {}
    all_su_records: List[SuRecord] = []

    def _add_unique(lst_map: Dict[str, List[str]], key: str, val: str) -> None:
        if not key:
            return
        lst = lst_map.setdefault(key, [])
        if val not in lst:
            lst.append(val)

    for tu_name, (su_path, obj_path) in sorted(pairs.items()):
        recs, su_errs = parse_su_file(su_path, tu_name)
        errors.extend(f"[{target_name}] {e}" for e in su_errs)
        all_su_records.extend(recs)

        try:
            asm_txt = subprocess.check_output(
                [_OBJDUMP_CMD, "-dr", str(obj_path)], text=True, stderr=subprocess.PIPE
            )
            rel_txt = subprocess.check_output(
                [_OBJDUMP_CMD, "-r", str(obj_path)], text=True, stderr=subprocess.PIPE
            )
        except Exception as exc:
            errors.append(f"[{target_name}] Fail-closed: `{_OBJDUMP_CMD}` failed on {obj_path}: {exc}")
            continue

        tu_nodes, drefs, parse_errs = parse_obj_disassembly(
            tu_name, asm_txt, rel_txt, recs, obj_path=obj_path
        )
        errors.extend(f"[{target_name}] {e}" for e in parse_errs)

        tu_data_refs[tu_name] = drefs
        for nid, nd in tu_nodes.items():
            all_nodes[nid] = nd
            raw_key = nid.split("::", 1)[1] if "::" in nid else nid
            # R3-P0-12: Index canonical symbol AND every same-body ELF alias in local & global resolvers!
            for raw_al in sorted(nd.raw_aliases | {raw_key}):
                local_alias_to_nid.setdefault((tu_name, raw_al), nid)
                _add_unique(global_by_mangled, raw_al, nid)
            for dem_al in sorted(nd.demangled_aliases | {nd.demangled}):
                _add_unique(global_by_demangled, dem_al, nid)
                clean_dem_al = dem_al.replace(" [deleting dtor]", "")
                _add_unique(global_by_demangled, clean_dem_al, nid)
                for k in canonical_name_keys(clean_dem_al)[:2]:
                    _add_unique(global_by_norm, k, nid)

    if not all_nodes:
        errors.append(f"[{target_name}] Zero functions discovered across {len(pairs)} library TUs")
        return False, 0, errors, []

    # R3-P0-14: Require ZERO unmatched compiled function bodies globally across ALL compiled TUs
    # BEFORE applying hot-path reachability / cold-setup exclusions!
    unmatched_global = sorted(
        nid
        for nid, nd in all_nodes.items()
        if not nid.endswith("::[rank0_dispatch]") and not nd.su_matched
    )
    if unmatched_global:
        sample_ug = ", ".join(
            f"{all_nodes[u].tu_name}::{all_nodes[u].demangled}" for u in unmatched_global[:8]
        )
        errors.append(
            f"[{target_name}] Fail-closed: {len(unmatched_global)} compiled function(s) failed to match any "
            f"compiler .su record (0 fabricated fallback frames allowed): {sample_ug}"
        )

    def resolve_sym(caller_tu: str, sym: str) -> List[str]:
        base_s = re.sub(r"\.cold(?:\.\d+)?$", "", sym.strip())
        local_id = f"{caller_tu}::{base_s}"
        if local_id in all_nodes:
            return [local_id]
        alias_hit = local_alias_to_nid.get((caller_tu, base_s))
        if alias_hit is not None and alias_hit in all_nodes:
            return [alias_hit]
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
    portable_kt_by_off: Dict[int, Set[str]] = {}
    r2b32_kt_by_off: Dict[int, Set[str]] = {}
    shard_ec_kt_by_off: Dict[int, Set[str]] = {}
    nid_table_offs: Dict[str, Set[int]] = {}
    codec_virtual_ops: Set[str] = set()
    vtable_dtor_targets: Set[str] = set()
    all_data_table_targets: Set[str] = set()
    intra_tu_table_targets: Dict[str, Set[str]] = {}
    tu_addr_taken_targets: Dict[str, Set[str]] = {}

    for nid_src, nd_src in all_nodes.items():
        for a_sym in nd_src.addr_taken_syms:
            for a_nid in resolve_sym(nd_src.tu_name, a_sym):
                tu_addr_taken_targets.setdefault(all_nodes[a_nid].tu_name, set()).add(a_nid)

    _TAG_DREF_RE = re.compile(r"^(__vtable__|__shard_ec_kt__|__r2b32_kt__|__portable_kt__|__data_tbl__)(?:@(\d+))?::(.*)$")
    for tu_name, drefs in tu_data_refs.items():
        for raw_sym in drefs:
            tag_prefix = ""
            slot_off_val: Optional[int] = None
            sym = raw_sym
            m_td = _TAG_DREF_RE.match(raw_sym)
            if m_td:
                tag_prefix = m_td.group(1)
                slot_off_val = int(m_td.group(2)) if m_td.group(2) is not None else None
                sym = m_td.group(3)
            is_vtable_ref = tag_prefix == "__vtable__"
            for nid in resolve_sym(tu_name, sym):
                dem = all_nodes[nid].demangled
                if slot_off_val is not None:
                    nid_table_offs.setdefault(nid, set()).add(slot_off_val)
                if is_vtable_ref and ("::~" in dem or "_M_dispose(" in dem or "_M_destroy(" in dem):
                    vtable_dtor_targets.add(nid)
                    all_data_table_targets.add(nid)
                elif not is_vtable_ref:
                    all_data_table_targets.add(nid)
                    if all_nodes[nid].tu_name == tu_name:
                        intra_tu_table_targets.setdefault(tu_name, set()).add(nid)
                if tag_prefix == "__shard_ec_kt__":
                    shard_ec_kt_targets.add(nid)
                    if slot_off_val is not None:
                        shard_ec_kt_by_off.setdefault(slot_off_val, set()).add(nid)
                elif tag_prefix == "__r2b32_kt__":
                    r2b32_kt_targets.add(nid)
                    if slot_off_val is not None:
                        r2b32_kt_by_off.setdefault(slot_off_val, set()).add(nid)
                elif tag_prefix == "__portable_kt__":
                    portable_kt_targets.add(nid)
                    if slot_off_val is not None:
                        portable_kt_by_off.setdefault(slot_off_val, set()).add(nid)
                elif not is_vtable_ref and "regime2b32_kernels" in tu_name:
                    r2b32_kt_targets.add(nid)
                    if slot_off_val is not None:
                        r2b32_kt_by_off.setdefault(slot_off_val, set()).add(nid)
                elif not is_vtable_ref and "shard_ec_kernels" in tu_name:
                    shard_ec_kt_targets.add(nid)
                    if slot_off_val is not None:
                        shard_ec_kt_by_off.setdefault(slot_off_val, set()).add(nid)
                elif not is_vtable_ref and any(
                    k in tu_name
                    for k in ("kernels_scalar", "kernels_ssse3", "kernels_avx2", "kernels_avx512", "kernels_neon", "kernels_sve")
                ):
                    if not any(d.startswith("__portable_kt__") for d in drefs):
                        portable_kt_targets.add(nid)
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
                        "::lch_formal_deriv(",
                        "::describe_shard_ec(",
                        "::update_parity",
                    )
                ):
                    codec_virtual_ops.add(nid)

    dse_max_frame = max(
        (nd.frame_bytes for nd in all_nodes.values() if "dispatch_subset_erased" in nd.demangled),
        default=0,
    )
    for nid, nd in all_nodes.items():
        dem = nd.demangled
        if ("ThreadContext" in dem or "SpinBarrier" in dem) and ("lambda" in dem or "_FUN" in dem or "__invoke" in dem):
            worker_tasks.add(nid)

    rank0_relays: List[Tuple[str, str, List[str]]] = []
    unresolved_pool_callers: List[str] = []
    for nid, nd in list(all_nodes.items()):
        dem = nd.demangled
        calls_pool_dispatch = any(
            "dispatch_subset_erased" in c or "dispatch_all" in c or "dispatch_subset" in c
            for c in nd.direct_callees
        )
        if calls_pool_dispatch:
            local_thunks: List[str] = []
            for sym in nd.addr_taken_syms:
                for t_nid in resolve_sym(nd.tu_name, sym):
                    if t_nid != nid:
                        worker_tasks.add(t_nid)
                        local_thunks.append(t_nid)
            calls_erased_directly = any("dispatch_subset_erased" in c for c in nd.direct_callees)
            if not local_thunks and calls_erased_directly and "PinnedThreadPool::" not in dem:
                fallback_thunks = [
                    t
                    for t in (tu_addr_taken_targets.get(nd.tu_name, set()) | worker_tasks)
                    if t != nid and "PinnedThreadPool::" not in all_nodes[t].demangled
                ]
                if fallback_thunks:
                    worker_tasks.update(fallback_thunks)
                    local_thunks.extend(sorted(fallback_thunks))
                else:
                    unresolved_pool_callers.append(nid)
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

    unresolved_indirect_callers: List[str] = []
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
                continue
            if "dispatch_subset_erased" in nd.demangled:
                # Worker threads 1..T-1 are audited via `worker_loop -> worker_tasks`;
                # rank-0 inline execution is audited via per-callsite `[rank0_dispatch]` relays.
                continue

            ind_targets: Set[str] = set()
            for a_sym in nd.addr_taken_syms:
                for a_nid in resolve_sym(nd.tu_name, a_sym):
                    if a_nid != nid:
                        ind_targets.add(a_nid)

            if "IErasureCodec::zero_null_slice_par_noexcept(" in nd.demangled:
                ind_targets.update(v for v in all_nodes if "::encode_slice_zero_null(" in all_nodes[v].demangled)
            elif "pu_codec_object_span(" in nd.demangled:
                ind_targets.update(v for v in all_nodes if "::object_span(" in all_nodes[v].demangled)
            elif "pu_codec_describe(" in nd.demangled:
                ind_targets.update(v for v in all_nodes if "::describe_shard_ec(" in all_nodes[v].demangled)
            elif "pu_codec_symbol_bits(" in nd.demangled:
                ind_targets.update(v for v in all_nodes if "::config(" in all_nodes[v].demangled)
            elif "regime2b_tower_lch32" in nd.tu_name:
                if any(s in nd.demangled for s in ("exec_staged_step(", "exec_staged_window(", "staged_tile_")):
                    ind_targets.update(
                        v
                        for v in r2b32_kt_targets
                        if "gf16_matmul" not in all_nodes[v].demangled and "bary" not in all_nodes[v].demangled
                    )
                else:
                    ind_targets.update(r2b32_kt_targets)
                    ind_targets.update(shard_ec_kt_targets)
            elif "portable_codecs" in nd.tu_name:
                if "GF256" in nd.demangled or "_pd8(" in nd.demangled:
                    ind_targets.update(
                        v
                        for v in portable_kt_targets
                        if not any(t in all_nodes[v].demangled for t in ("gf16_", "tower_", "r2b32_", "gf32", "bary"))
                    )
                elif "ifft_rec_sub(" in nd.demangled or "fft_rec_sub(" in nd.demangled:
                    ind_targets.update(
                        v
                        for v in portable_kt_targets
                        if not any(t in all_nodes[v].demangled for t in ("gf16_matmul", "gf8_matmul", "r2b32_", "gf32", "bary"))
                    )
                elif "GF65536" in nd.demangled or "PortableTowerLCH::" in nd.demangled or "_pd16(" in nd.demangled:
                    ind_targets.update(
                        v
                        for v in portable_kt_targets
                        if not any(t in all_nodes[v].demangled for t in ("r2b32_", "gf32"))
                    )
                    if "PortableTowerLCH::" in nd.demangled:
                        ind_targets.update(
                            v
                            for v in r2b32_kt_targets
                            if not any(t in all_nodes[v].demangled for t in ("bary", "gf32", "toom7", "s64"))
                        )
                else:
                    ind_targets.update(
                        v
                        for v in portable_kt_targets
                        if not any(t in all_nodes[v].demangled for t in ("r2b32_", "gf32"))
                    )
                    ind_targets.update(
                        v
                        for v in shard_ec_kt_targets
                        if "berlekamp_massey" not in all_nodes[v].demangled
                    )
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
                ind_targets.update(intra_tu_table_targets.get(nd.tu_name, set()))
            elif "shard_ec.cpp" in nd.tu_name or "parity_update" in nd.tu_name:
                if "parity_update" in nd.tu_name or "parity_update::" in nd.demangled:
                    ind_targets.update(
                        v
                        for v in shard_ec_kt_targets
                        if "berlekamp_massey" not in all_nodes[v].demangled and "_bm_" not in all_nodes[v].demangled
                    )
                else:
                    ind_targets.update(shard_ec_kt_targets)
                ind_targets.update(intra_tu_table_targets.get(nd.tu_name, set()))
                if "IErasureCodec" in nd.demangled and any(
                    p in nd.demangled for p in ("path_b_", "path_c_", "slab_lch_")
                ):
                    ind_targets.update(v for v in codec_virtual_ops if "::lch_" in all_nodes[v].demangled)
                elif "IErasureCodec" in nd.demangled and any(
                    p in nd.demangled for p in ("replay_syn_slice", "compute_syn_slice", "preflight_syn_slice")
                ):
                    ind_targets.update(
                        v
                        for v in codec_virtual_ops
                        if "::encode_slice" in all_nodes[v].demangled
                        or "::zero_null_slice_par_noexcept(" in all_nodes[v].demangled
                    )
                elif "IErasureCodec" in nd.demangled or "PuBatchEntryArgs" in nd.demangled:
                    ind_targets.update(
                        v for v in codec_virtual_ops if "::verify_fused(" not in all_nodes[v].demangled
                    )
            elif any(r in nd.tu_name for r in ("regime0_direct", "regime1_gf256_lch", "regime2b_tower_lch")):
                ind_targets.update(shard_ec_kt_targets)
                ind_targets.update(intra_tu_table_targets.get(nd.tu_name, set()))
            elif "cheetah.cpp" in nd.tu_name:
                ind_targets.update(vtable_dtor_targets)
                if "query_preflight_wire_pkt" in nd.demangled or "preflight_encode_slice" in nd.demangled:
                    ind_targets.update(
                        v
                        for v in all_nodes
                        if "describe_shard_ec_wire(" in all_nodes[v].demangled
                        or "::encode_slice" in all_nodes[v].demangled
                        or "::zero_null_slice_par_noexcept(" in all_nodes[v].demangled
                    )
                elif "encode_plan_small_staged_fallback" in nd.demangled:
                    ind_targets.update(v for v in codec_virtual_ops if "::encode(" in all_nodes[v].demangled)
                elif "clear_prepared_repair_plan" not in nd.demangled:
                    ind_targets.update(codec_virtual_ops)
                    if "cheetah_repair_plan_execute" in nd.demangled:
                        ind_targets.update(all_data_table_targets)
                    else:
                        ind_targets.update(intra_tu_table_targets.get(nd.tu_name, set()))
            else:
                ind_targets.update(all_data_table_targets)

            # R3-P0-13: Conservative TU-compatible fallback when narrow dispatch lists are empty
            if not ind_targets:
                ind_targets.update(
                    t
                    for t in (
                        intra_tu_table_targets.get(nd.tu_name, set())
                        | tu_addr_taken_targets.get(nd.tu_name, set())
                    )
                    if t != nid
                )
            # Refine struct/kernel-table dispatch by exact byte slot offset when every indirect call
            # site in `nd` uses a constant non-stack struct field displacement `call *disp(%reg)`
            if ind_targets and nd.indirect_slot_offs and not nd.has_untyped_indirect:
                addr_direct = {
                    a_nid
                    for a_sym in nd.addr_taken_syms
                    for a_nid in resolve_sym(nd.tu_name, a_sym)
                    if a_nid != nid
                }
                non_table_cands = {
                    v for v in ind_targets if v in addr_direct or v in codec_virtual_ops or v in vtable_dtor_targets
                }
                table_cands = ind_targets - non_table_cands
                if table_cands:
                    filtered_tbl: Set[str] = set()
                    for s_off in nd.indirect_slot_offs:
                        off_hits = {v for v in table_cands if s_off in nid_table_offs.get(v, ())}
                        if off_hits:
                            filtered_tbl.update(off_hits)
                        else:
                            # Conservative fail-safe: if any offset has no known slot metadata, keep all `table_cands`
                            filtered_tbl.update(table_cands)
                            break
                    ind_targets = non_table_cands | filtered_tbl
            if ind_targets:
                adj[nid].update(ind_targets)
            elif "clear_prepared_repair_plan" not in nd.demangled:
                unresolved_indirect_callers.append(nid)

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
        roots = set(all_nodes.keys()) - cold_nodes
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

    reach_unres_pool = [u for u in unresolved_pool_callers if u in reachable]
    if reach_unres_pool:
        sample_p = ", ".join(f"{all_nodes[u].tu_name}::{all_nodes[u].demangled}" for u in reach_unres_pool[:6])
        errors.append(
            f"[{target_name}] Fail-closed: {len(reach_unres_pool)} reachable pool-dispatch callsite(s) "
            f"resolved zero worker callback targets: {sample_p}"
        )

    reach_unres_ind = [u for u in unresolved_indirect_callers if u in reachable]
    if reach_unres_ind:
        sample_i = ", ".join(f"{all_nodes[u].tu_name}::{all_nodes[u].demangled}" for u in reach_unres_ind[:6])
        errors.append(
            f"[{target_name}] Fail-closed: {len(reach_unres_ind)} reachable indirect callsite(s) "
            f"resolved zero candidate targets: {sample_i}"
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

        best_tot_bytes = self_cost
        best_tot_chain: List[Tuple[str, int, int]] = list(self_chain)
        for u in comp:
            for w in adj.get(u, ()):
                if w not in reachable or w in comp_set:
                    continue
                w_scc = node_to_scc[w]
                w_chain = scc_witness_chain[w_scc]
                # If both `u` and `w` are single-node bounded recursion stages on the same binary FFT/IFFT
                # tree dimension (`ifft_cropped_serial*` -> `ifft_serial_rec*` with identical D_max = mult),
                # total active tree depth across both stages combined is bounded by D_max (k + (D_max - k) = D_max).
                if (
                    len(comp) == 1
                    and mult > 1
                    and "ifft_cropped_serial" in all_nodes[u].demangled
                    and w_chain
                    and w_chain[0][0] == w
                    and w_chain[0][2] == mult
                    and "ifft_serial_rec" in all_nodes[w].demangled
                ):
                    u_fb = all_nodes[u].frame_bytes
                    w_fb = w_chain[0][1]
                    tail_after_w = scc_worst_bytes[w_scc] - (w_fb * mult)
                    # Worst split across 1 <= k <= mult frames (at least 1 frame of caller u)
                    if w_fb >= u_fb:
                        comb_tree = u_fb * 1 + w_fb * (mult - 1)
                        comb_chain = [(u, u_fb, 1), (w, w_fb, mult - 1)] + w_chain[1:]
                    else:
                        comb_tree = u_fb * mult
                        comb_chain = [(u, u_fb, mult)] + w_chain[1:]
                    cand_tot = comb_tree + tail_after_w
                    if cand_tot > best_tot_bytes:
                        best_tot_bytes = cand_tot
                        best_tot_chain = comb_chain
                else:
                    cand_tot = self_cost + scc_worst_bytes[w_scc]
                    if cand_tot > best_tot_bytes:
                        best_tot_bytes = cand_tot
                        best_tot_chain = self_chain + w_chain

        scc_worst_bytes[idx_scc] = best_tot_bytes
        scc_witness_chain[idx_scc] = best_tot_chain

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

    compiled_fn_count = sum(1 for nid in all_nodes if not nid.endswith("::[rank0_dispatch]"))
    summary = [
        f"[{target_name}] Audited {len(pairs)} library TUs ({compiled_fn_count} compiled functions, "
        f"{len(all_su_records)} .su records, {len(roots)} worker/hot-path roots).",
        f"[{target_name}] Worst-case worker/hot-path active call-chain stack = {global_max_bytes} B "
        f"(ceiling = {max_worker_bytes} B).",
    ]
    return len(errors) == 0, global_max_bytes, errors, summary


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
    target_pairs, errors = discover_target_tu_pairs(build_dir)
    if errors:
        return False, 0, errors, []

    overall_ok = True
    overall_max = 0
    all_errors: List[str] = []
    all_summaries: List[str] = []
    for tgt_name, pairs in sorted(target_pairs.items()):
        t_ok, t_max, t_errs, t_sum = _audit_single_target_worker_stacks(tgt_name, pairs, max_worker_bytes)
        if not t_ok:
            overall_ok = False
        if t_max > overall_max:
            overall_max = t_max
        all_errors.extend(t_errs)
        all_summaries.extend(t_sum)
    return overall_ok and len(all_errors) == 0, overall_max, all_errors, all_summaries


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

    # 9. Clang mangled `.su` format + `caller -> D0Ev -> D2Ev(alias of D1Ev)` 3-frame chain (R3-P1-21 & R3-P0-12):
    # Choose frame sizes (4,500 + 3,500 + 4,500 = 12,500 B > 12,288 B) so EVERY 2-frame subset is <= 9,000 B <= 12,288 B,
    # requiring the `D0Ev -> D2Ev` edge (resolved via ELF same-body alias D1Ev==D2Ev) to trigger rejection!
    with tempfile.TemporaryDirectory() as raw_td:
        td = Path(raw_td)
        src_dir9 = td / "CMakeFiles" / "cheetah.dir" / "src"
        src_dir9.mkdir(parents=True, exist_ok=True)
        cpp9 = src_dir9 / "cheetah.cpp"
        obj9 = src_dir9 / "cheetah.cpp.o"
        su9 = src_dir9 / "cheetah.cpp.su"
        cpp9.write_text(
            """
            #include <cstdint>
            struct BaseObj {
                virtual ~BaseObj() = default;
            };
            struct HeavyDtor : BaseObj {
                uint8_t x = 0;
                __attribute__((noinline)) ~HeavyDtor() override {
                    alignas(64) uint8_t tmp[4400];
                    tmp[0] = x;
                    asm volatile("" :: "r"(tmp) : "memory");
                }
            };
            __attribute__((noinline)) BaseObj* make_heavy() { return new HeavyDtor(); }
            extern "C" __attribute__((noinline)) void cheetah_plan_recover_dtor(BaseObj* b, uint8_t* p) {
                alignas(64) uint8_t local_b[4400];
                local_b[0] = p[0];
                asm volatile("" :: "r"(local_b) : "memory");
                delete b;
            }
            """,
            encoding="utf-8",
        )
        subprocess.run(["g++", "-O2", "-std=c++20", "-fstack-usage", "-c", str(cpp9), "-o", str(obj9)], check=True)
        sym_out9 = subprocess.check_output(["readelf", "-Ws", str(obj9)], text=True)
        clang_lines: List[str] = []
        seen_m9: Set[str] = set()
        for ln9 in sym_out9.splitlines():
            ps9 = ln9.split()
            if len(ps9) >= 8 and ps9[3] == "FUNC" and ps9[-2] != "UND":
                snm = ps9[-1]
                if snm in seen_m9 or snm.startswith("$") or re.search(r"\.cold(?:\.\d+)?$", snm):
                    continue
                seen_m9.add(snm)
                if "HeavyDtorD0Ev" in snm:
                    fb9 = 3500
                elif "HeavyDtorD2Ev" in snm or "HeavyDtorD1Ev" in snm:
                    fb9 = 4500
                elif "cheetah_plan_recover_dtor" in snm:
                    fb9 = 4500
                else:
                    fb9 = 32
                clang_lines.append(f"cheetah.cpp:10:{snm}\t{fb9}\tstatic")
        su9.write_text("\n".join(clang_lines) + "\n", encoding="utf-8")
        ok9, max9, errs9, _ = audit_worker_stacks(td, FROZEN_MAX_WORKER_STACK_BYTES)
        joined_e9 = "\n".join(errs9)
        if (
            ok9
            or max9 < 12500
            or any("failed to match" in e for e in errs9)
            or "cheetah_plan_recover_dtor" not in joined_e9
            or "[deleting dtor]" not in joined_e9
            or "~HeavyDtor()" not in joined_e9
        ):
            raise AssertionError(
                f"Self-test #9 (3-frame caller->D0Ev->D2Ev alias chain = 12,500 B > 12 KiB) failed: "
                f"ok={ok9}, max9={max9}, errs={errs9}"
            )

    # 10. Deleted .su record for compiled function (even cold/unreachable!) -> FAIL CLOSED (R3-P0-14)
    with tempfile.TemporaryDirectory() as raw_td:
        td = Path(raw_td)
        _compile_fixture(
            td,
            """
            #include <cstdint>
            __attribute__((noinline)) void cheetah_plan_create_helper_unmatched(uint8_t* p) {
                asm volatile("" :: "r"(p) : "memory");
            }
            extern "C" __attribute__((noinline)) void cheetah_plan_encode_ok(uint8_t* p) {
                asm volatile("" :: "r"(p) : "memory");
            }
            """,
        )
        su10 = next(td.rglob("*.su"))
        kept10 = [ln for ln in su10.read_text(encoding="utf-8").splitlines() if "cheetah_plan_create_helper_unmatched" not in ln]
        su10.write_text("\n".join(kept10) + "\n", encoding="utf-8")
        ok10, _, errs10, _ = audit_worker_stacks(td, FROZEN_MAX_WORKER_STACK_BYTES)
        if ok10 or not any("failed to match any compiler .su record" in e for e in errs10):
            raise AssertionError(
                f"Self-test #10 (missing .su record for cold/unreached compiled function) failed to reject: ok={ok10}, errs={errs10}"
            )

    # 11. R3-P0-10: Positional rebinding attack (`[recover, helper, other]` vs `[recover=7000, stale=64, helper=6000]`)
    # MUST preserve verified `recover=7000 + helper=6000 = 13,000 B` AND reject `other` + `stale`!
    with tempfile.TemporaryDirectory() as raw_td:
        td = Path(raw_td)
        _compile_fixture(
            td,
            """
            #include <cstdint>
            __attribute__((noinline)) void helper_fn(uint8_t* p) {
                uint8_t h[6000]; h[0] = p[0];
                asm volatile("" :: "r"(h) : "memory");
            }
            extern "C" __attribute__((noinline)) void cheetah_plan_recover_pos(uint8_t* p) {
                uint8_t r[7000]; r[0] = p[0];
                asm volatile("" :: "r"(r) : "memory");
                helper_fn(r);
            }
            __attribute__((noinline)) void other_fn(uint8_t* p) {
                asm volatile("" :: "r"(p) : "memory");
            }
            """,
        )
        su11 = next(td.rglob("*.su"))
        su11.write_text(
            "fixture.cpp:6:18:void cheetah_plan_recover_pos(uint8_t*)\t7000\tstatic\n"
            "fixture.cpp:99:6:void stale_unrelated(uint8_t*)\t64\tstatic\n"
            "fixture.cpp:2:6:void helper_fn(uint8_t*)\t6000\tstatic\n",
            encoding="utf-8",
        )
        ok11, max11, errs11, _ = audit_worker_stacks(td, FROZEN_MAX_WORKER_STACK_BYTES)
        if (
            ok11
            or max11 < 13000
            or not any("failed to match any compiler .su record" in e for e in errs11)
            or not any("stale or ambiguous .su record" in e for e in errs11)
        ):
            raise AssertionError(
                f"Self-test #11 (R3-P0-10 positional overwrite attack) failed: ok={ok11}, max11={max11}, errs={errs11}"
            )

    # 12. R3-P0-11: Unresolved mangled symbol & failing `readelf` MUST fail closed (0 fabricated sigs / empty maps)
    dem_errs12: List[str] = []
    batch_demangle_symbols(["_Z999totally_invalid_corrupt_mangled_sym"], dem_errs12)
    if not dem_errs12 or not any("could not be demangled" in e for e in dem_errs12):
        raise AssertionError(f"Self-test #12a (R3-P0-11 unresolved mangled symbol) failed to reject: {dem_errs12}")
    with tempfile.TemporaryDirectory() as raw_td:
        td = Path(raw_td)
        _compile_fixture(td, 'extern "C" int cheetah_plan_encode_re() { return 0; }')
        obj12 = next(td.rglob("*.o"))
        saved_re = globals()["_READELF_CMD"]
        try:
            globals()["_READELF_CMD"] = "/nonexistent_readelf_binary_r3_p0_11"
            re_errs12: List[str] = []
            parse_elf_func_bodies(obj12, re_errs12)
            if not re_errs12:
                raise AssertionError("Self-test #12b (R3-P0-11 failed readelf) failed to record error!")
            ok12, _, errs12, _ = audit_worker_stacks(td, FROZEN_MAX_WORKER_STACK_BYTES)
            if ok12 or not any("readelf" in e or "metadata extraction failed" in e for e in errs12):
                raise AssertionError(f"Self-test #12c (R3-P0-11 audit fail-closed on readelf error) failed: {errs12}")
        finally:
            globals()["_READELF_CMD"] = saved_re

    # 13. R3-P0-12: Explicit same-body ELF alias (`alias_target` aliased to `canonical_body`, caller calls `alias_target`)
    with tempfile.TemporaryDirectory() as raw_td:
        td = Path(raw_td)
        src_dir13 = td / "CMakeFiles" / "cheetah.dir" / "src"
        src_dir13.mkdir(parents=True, exist_ok=True)
        asm13 = src_dir13 / "alias_tu.s"
        obj13 = src_dir13 / "alias_tu.cpp.o"
        su13 = src_dir13 / "alias_tu.cpp.su"
        asm13.write_text(
            ".text\n"
            ".globl canonical_body\n"
            ".type canonical_body, @function\n"
            "canonical_body:\n"
            "  ret\n"
            ".size canonical_body, .-canonical_body\n"
            ".globl alias_target\n"
            ".type alias_target, @function\n"
            ".set alias_target, canonical_body\n"
            '.section .text.caller,"ax",@progbits\n'
            ".globl cheetah_plan_encode_alias\n"
            ".type cheetah_plan_encode_alias, @function\n"
            "cheetah_plan_encode_alias:\n"
            "  call alias_target\n"
            "  ret\n"
            ".size cheetah_plan_encode_alias, .-cheetah_plan_encode_alias\n",
            encoding="utf-8",
        )
        subprocess.run(["gcc", "-c", str(asm13), "-o", str(obj13)], check=True)
        su13.write_text(
            "alias_tu.cpp:1:canonical_body\t6500\tstatic\n"
            "alias_tu.cpp:5:cheetah_plan_encode_alias\t6500\tstatic\n",
            encoding="utf-8",
        )
        ok13, max13, errs13, _ = audit_worker_stacks(td, FROZEN_MAX_WORKER_STACK_BYTES)
        if ok13 or max13 < 13000 or any("failed to match" in e for e in errs13):
            raise AssertionError(
                f"Self-test #13 (R3-P0-12 ELF same-body alias direct edge) failed: ok={ok13}, max13={max13}, errs={errs13}"
            )

    # 14. R3-P0-13: Section-relative `.text+off` static callback & static table dispatch (7,000 B + 6,000 B = 13,000 B > 12,288 B)
    with tempfile.TemporaryDirectory() as raw_td:
        td = Path(raw_td)
        src_dir14 = td / "CMakeFiles" / "cheetah.dir" / "src" / "internal" / "regime0"
        src_dir14.mkdir(parents=True, exist_ok=True)
        cpp14 = src_dir14 / "regime0_direct.cpp"
        obj14 = src_dir14 / "regime0_direct.cpp.o"
        cpp14.write_text(
            """
            #include <cstdint>
            static __attribute__((noinline)) void pad_head(uint8_t* p) noexcept {
                asm volatile("" :: "r"(p) : "memory");
            }
            static __attribute__((noinline)) void static_heavy_cb(uint8_t* p) noexcept {
                alignas(64) uint8_t b[6000];
                b[0] = p[0];
                asm volatile("" :: "r"(b) : "memory");
            }
            struct LocalKt { void (*fn1)(uint8_t*); void (*fn2)(uint8_t*); };
            extern const LocalKt g_local_kt = { &pad_head, &static_heavy_cb };
            template <int Tag>
            __attribute__((noinline)) void run_via_table(const LocalKt* kt, uint8_t* p) noexcept {
                alignas(64) uint8_t a[7000];
                a[0] = p[0];
                asm volatile("" :: "r"(a) : "memory");
                kt->fn2(a);
            }
            extern "C" __attribute__((noinline)) void cheetah_plan_encode_secrel(const LocalKt* kt, uint8_t* p) noexcept {
                pad_head(p);
                run_via_table<1>(kt, p);
            }
            """,
            encoding="utf-8",
        )
        subprocess.run(["g++", "-O2", "-fPIC", "-std=c++20", "-fstack-usage", "-c", str(cpp14), "-o", str(obj14)], check=True)
        ok14, max14, errs14, _ = audit_worker_stacks(td, FROZEN_MAX_WORKER_STACK_BYTES)
        if ok14 or max14 < 13000:
            raise AssertionError(
                f"Self-test #14 (R3-P0-13 section-relative .text+off indirect table 7K+6K) failed: ok={ok14}, max14={max14}, errs={errs14}"
            )

    # 15. R3-P0-14: Independent `cheetah_internal_static` audit (clean `cheetah.dir`, oversized `cheetah_internal_static.dir` -> FAIL!)
    with tempfile.TemporaryDirectory() as raw_td:
        td = Path(raw_td)
        _compile_fixture(
            td,
            """
            #include <cstdint>
            extern "C" __attribute__((noinline)) void cheetah_plan_encode_clean(uint8_t* p) {
                uint8_t a[1024]; a[0] = p[0];
                asm volatile("" :: "r"(a) : "memory");
            }
            """,
        )
        int_dir = td / "CMakeFiles" / "cheetah_internal_static.dir" / "src"
        int_dir.mkdir(parents=True, exist_ok=True)
        int_cpp = int_dir / "fixture.cpp"
        int_obj = int_dir / "fixture.cpp.o"
        int_cpp.write_text(
            """
            #include <cstdint>
            extern "C" __attribute__((noinline)) void cheetah_plan_encode_clean(uint8_t* p) {
                uint8_t a[13000]; a[0] = p[0];
                asm volatile("" :: "r"(a) : "memory");
            }
            """,
            encoding="utf-8",
        )
        subprocess.run(["g++", "-O2", "-std=c++20", "-fstack-usage", "-c", str(int_cpp), "-o", str(int_obj)], check=True)
        ok15, max15, errs15, _ = audit_worker_stacks(td, FROZEN_MAX_WORKER_STACK_BYTES)
        if ok15 or max15 < 13000 or not any("cheetah_internal_static" in e or "exceeds" in e for e in errs15):
            raise AssertionError(
                f"Self-test #15 (R3-P0-14 cheetah_internal_static independent audit) failed: ok={ok15}, max15={max15}, errs={errs15}"
            )

    print(
        "[PASS] verify_worker_stack.py --self-test: all 15 positive & negative call-graph, "
        "Clang/GCC .su, positional-overwrite guard, fail-closed readelf/demangler, ELF alias, "
        "section-relative .text+off, cheetah_internal_static, D0->D2, VLA, recursion, and ratchet self-tests passed!"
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
