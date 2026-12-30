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

import argparse
import contextlib
import functools
import io
import json
import os
import platform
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
    (re.compile(r"\b(?:std::)?__cxx11::basic_string\b"), "std::basic_string"),
    (re.compile(r"(?<!std::)\bchar_traits<"), "std::char_traits<"),
    (re.compile(r"(?<!std::)\ballocator<"), "std::allocator<"),
    (re.compile(r"(?<!std::)\bvector<"), "std::vector<"),
    (re.compile(r"(?<!std::)\bpair<"), "std::pair<"),
    (re.compile(r"\bstd::common_comparison_category_t<"), "std::common_comparison_category<"),
    (re.compile(r"\b(?:unsigned long(?: long)?|long unsigned(?: int)?|long long unsigned(?: int)?) __vector\(2\)"), "uint64x2_t"),
    (re.compile(r"\b(?:unsigned long(?: long)?|long unsigned(?: int)?|long long unsigned(?: int)?) __vector\(1\)"), "uint64x1_t"),
    (re.compile(r"(?<!unsigned )\blong long(?: int)? __vector\(2\)"), "__m128i"),
    (re.compile(r"\b__int128 __vector\(1\)"), "__m128i"),
    (re.compile(r"(?<!unsigned )\blong long(?: int)? __vector\(4\)"), "__m256i"),
    (re.compile(r"(?<!unsigned )\blong long(?: int)? __vector\(8\)"), "__m512i"),
    (re.compile(r"(?<!unsigned )(?<!long )\blong(?: int)? __vector\(2\)"), "int64x2_t"),
    (re.compile(r"(?<!unsigned )(?<!long )\blong(?: int)? __vector\(1\)"), "int64x1_t"),
    (re.compile(r"\bunsigned char __vector\(16\)"), "uint8x16_t"),
    (re.compile(r"\bunsigned char __vector\(8\)"), "uint8x8_t"),
    (re.compile(r"\bsigned char __vector\(16\)"), "int8x16_t"),
    (re.compile(r"\bsigned char __vector\(8\)"), "int8x8_t"),
    (re.compile(r"(?<!unsigned )(?<!signed )\bchar __vector\(16\)"), "int8x16_t"),
    (re.compile(r"(?<!unsigned )(?<!signed )\bchar __vector\(8\)"), "int8x8_t"),
    (re.compile(r"\b(?:unsigned short(?: int)?|short unsigned(?: int)?) __vector\(8\)"), "uint16x8_t"),
    (re.compile(r"\b(?:unsigned short(?: int)?|short unsigned(?: int)?) __vector\(4\)"), "uint16x4_t"),
    (re.compile(r"(?<!unsigned )\bshort(?: int)? __vector\(8\)"), "int16x8_t"),
    (re.compile(r"(?<!unsigned )\bshort(?: int)? __vector\(4\)"), "int16x4_t"),
    (re.compile(r"\bunsigned int __vector\(4\)"), "uint32x4_t"),
    (re.compile(r"\bunsigned int __vector\(2\)"), "uint32x2_t"),
    (re.compile(r"(?<!unsigned )(?<!short )(?<!long )\bint __vector\(4\)"), "int32x4_t"),
    (re.compile(r"(?<!unsigned )(?<!short )(?<!long )\bint __vector\(2\)"), "int32x2_t"),
    (re.compile(r"\bfloat __vector\(2\)"), "float32x2_t"),
    (re.compile(r"\bfloat __vector\(4\)"), "__m128"),
    (re.compile(r"\bfloat __vector\(8\)"), "__m256"),
    (re.compile(r"\bfloat __vector\(16\)"), "__m512"),
    (re.compile(r"\bdouble __vector\(1\)"), "float64x1_t"),
    (re.compile(r"\bdouble __vector\(2\)"), "__m128d"),
    (re.compile(r"\bdouble __vector\(4\)"), "__m256d"),
    (re.compile(r"\bdouble __vector\(8\)"), "__m512d"),
    (re.compile(r"\b(?:__Float32x4_t|float32x4_t)\b"), "__m128"),
    (re.compile(r"\b__Float32x2_t\b"), "float32x2_t"),
    (re.compile(r"\b(?:__Float64x2_t|float64x2_t)\b"), "__m128d"),
    (re.compile(r"\b__Float64x1_t\b"), "float64x1_t"),
    (re.compile(r"\b__Uint8x16_t\b"), "uint8x16_t"),
    (re.compile(r"\b__Uint8x8_t\b"), "uint8x8_t"),
    (re.compile(r"\b__Uint16x8_t\b"), "uint16x8_t"),
    (re.compile(r"\b__Uint16x4_t\b"), "uint16x4_t"),
    (re.compile(r"\b__Uint32x4_t\b"), "uint32x4_t"),
    (re.compile(r"\b__Uint32x2_t\b"), "uint32x2_t"),
    (re.compile(r"\b__Uint64x2_t\b"), "uint64x2_t"),
    (re.compile(r"\b__Uint64x1_t\b"), "uint64x1_t"),
    (re.compile(r"\b__Int8x16_t\b"), "int8x16_t"),
    (re.compile(r"\b__Int8x8_t\b"), "int8x8_t"),
    (re.compile(r"\b__Int16x8_t\b"), "int16x8_t"),
    (re.compile(r"\b__Int16x4_t\b"), "int16x4_t"),
    (re.compile(r"\b__Int32x4_t\b"), "int32x4_t"),
    (re.compile(r"\b__Int32x2_t\b"), "int32x2_t"),
    (re.compile(r"\b__Int64x2_t\b"), "int64x2_t"),
    (re.compile(r"\b__Int64x1_t\b"), "int64x1_t"),
    (re.compile(r"\b__Poly8x16_t\b"), "poly8x16_t"),
    (re.compile(r"\b__Poly8x8_t\b"), "poly8x8_t"),
    (re.compile(r"\b__Poly16x8_t\b"), "poly16x8_t"),
    (re.compile(r"\b__Poly16x4_t\b"), "poly16x4_t"),
    (re.compile(r"\b__Poly64x2_t\b"), "poly64x2_t"),
    (re.compile(r"\b__Poly64x1_t\b"), "poly64x1_t"),
    (re.compile(r"\b__Poly128_t\b"), "poly128_t"),
)

FUNC_HDR_RE = re.compile(r"^([0-9a-fA-F]+)\s+<(.+)>:\s*$")
INSN_LINE_RE = re.compile(
    r"^\s*([0-9a-fA-F]+):\s+([0-9a-fA-F]{2,8}(?: [0-9a-fA-F]{2,8})*)\s*(?:\t|\s{2,})\s*([a-zA-Z0-9_.]+)\s*(.*)$"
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
        return "std::__tuple_cmp_variadic_su()"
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
    bmap_stl = dict(bindings)
    if "_Alloc" in bmap_stl and "_Allocator" not in bmap_stl and re.search(r"\b_Allocator\b", base):
        bindings.append(("_Allocator", bmap_stl["_Alloc"]))
        bmap_stl["_Allocator"] = bmap_stl["_Alloc"]
    if "_Key" in bmap_stl:
        base = re.sub(r"\bkey_type\b", lambda _: bmap_stl["_Key"], base)
    if "_Val" in bmap_stl and ("_Rb_tree" in base or "stl_tree" in location):
        v_stl = bmap_stl["_Val"]
        base = re.sub(r"\bconst_iterator\b", lambda _: f"std::_Rb_tree_const_iterator<{v_stl}>", base)
        base = re.sub(r"\biterator\b", lambda _: f"std::_Rb_tree_iterator<{v_stl}>", base)
        base = re.sub(r"\b_Link_type\b", lambda _: f"std::_Rb_tree_node<{v_stl}>*", base)
        base = re.sub(r"\b_Const_Link_type\b", lambda _: f"const std::_Rb_tree_node<{v_stl}>*", base)
    if "_CharT" in bmap_stl and ("basic_string" in base or "basic_string" in location):
        ch_stl = bmap_stl["_CharT"]
        base = re.sub(r"\bsize_type\b", "unsigned long", base)
        base = re.sub(r"\bpointer\b", lambda _: f"{ch_stl}*", base)
        base = re.sub(r"\bconst_pointer\b", lambda _: f"const {ch_stl}*", base)
    if "_Tp" in bmap_stl and ("std::vector" in base or "stl_vector" in location or "vector.tcc" in location):
        tp_stl = bmap_stl["_Tp"]
        alloc_stl = bmap_stl.get("_Alloc", f"std::allocator<{tp_stl}>")
        vec_ty = f"std::vector<{tp_stl}, {alloc_stl}>"
        base = re.sub(r"\bsize_type\b", "unsigned long", base)
        base = re.sub(r"\ballocator_type\b", lambda _: alloc_stl, base)
        base = re.sub(r"\bvalue_type\b", lambda _: tp_stl, base)
        base = re.sub(r"\bpointer\b", lambda _: f"{tp_stl}*", base)
        base = re.sub(r"\bconst_pointer\b", lambda _: f"const {tp_stl}*", base)
        base = re.sub(
            r"\bconst_iterator\b",
            lambda _: f"__gnu_cxx::__normal_iterator<const {tp_stl}*, {vec_ty}>",
            base,
        )
        base = re.sub(
            r"\biterator\b",
            lambda _: f"__gnu_cxx::__normal_iterator<{tp_stl}*, {vec_ty}>",
            base,
        )

    def _find_top_paren(decl_s: str) -> int:
        ang_d = 0
        for i_c, c_c in enumerate(decl_s):
            if decl_s.startswith("operator()", i_c):
                continue
            if decl_s.startswith("operator<=>", i_c):
                continue
            if c_c == "<":
                ang_d += 1
            elif c_c == ">" and ang_d > 0:
                ang_d -= 1
            elif c_c == "(" and ang_d == 0:
                return i_c
        return -1

    def _is_top_level_ptr_type(t_val: str) -> bool:
        ang_v = 0
        par_v = 0
        for ch_v in t_val:
            if ch_v == "<":
                ang_v += 1
            elif ch_v == ">" and ang_v > 0:
                ang_v -= 1
            elif ch_v in "([":
                par_v += 1
            elif ch_v in ")]" and par_v > 0:
                par_v -= 1
            elif ang_v == 0 and par_v == 0 and ch_v == "*":
                return True
        return False

    fp_init = _find_top_paren(base)
    pre_paren_orig = base[:fp_init] if fp_init > 0 else base
    fn_tpl_vals: List[str] = []
    for key, val in bindings:
        pat_k = re.compile(rf"\b{re.escape(key)}\b")
        if not pat_k.search(pre_paren_orig):
            fn_tpl_vals.append(val)
        if pat_k.search(base):
            if _is_top_level_ptr_type(val):
                base = re.sub(rf"\bconst\s+{re.escape(key)}\b", lambda _, v=val: f"{v} const", base)
                base = re.sub(rf"\b{re.escape(key)}\s+const\b", lambda _, v=val: f"{v} const", base)
            base = pat_k.sub(lambda _, v=val: v, base)

    if fn_tpl_vals and "(" in base:
        fp = _find_top_paren(base)
        if fp > 0 and base[fp - 1] != ">":
            # Do not append `<...>` onto constructors `Class<T>::Class(...)` or destructors `~Class(...)`
            fn_head = base[:fp].strip()
            tail_id = fn_head.rsplit("::", 1)[-1].strip()
            enclosing_part = fn_head[: -len(tail_id)].rstrip(":") if "::" in fn_head else ""
            enclosing_cls = _strip_trailing_fn_angle(enclosing_part).rsplit("::", 1)[-1].strip()
            if not tail_id.startswith("~") and not (enclosing_cls and enclosing_cls == tail_id):
                base = f"{base[:fp]}<{', '.join(fn_tpl_vals)}>{base[fp:]}"
    base = re.sub(r"\b__gnu_cxx::_S_single\b", "0", base)
    base = re.sub(r"\b__gnu_cxx::_S_mutex\b", "1", base)
    base = re.sub(r"\b__gnu_cxx::_S_atomic\b", "2", base)
    base = re.sub(r"(?<!std::)\b__cxx11::basic_string\b", "std::__cxx11::basic_string", base)
    base = re.sub(r"(?<!std::)\bchar_traits<", "std::char_traits<", base)
    base = re.sub(r"(?<!std::)\ballocator<", "std::allocator<", base)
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
    for def_tag in (",std::allocator<", ",std::default_delete<"):
        while True:
            idx = s.find(def_tag)
            if idx == -1:
                break
            depth = 1
            j = idx + len(def_tag)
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
    s = s.replace("std::basic_string<char>", "std::string")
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
    """Turn `outer(int, Foo*)::<lambda>::_FUN(void*)` into `outer::<lambda>::_FUN(void*)` at any template depth."""
    out: List[str] = []
    i = 0
    n = len(s)
    while i < n:
        if s.startswith("operator<=>", i) or s.startswith("operator()", i):
            tok = "operator<=>" if s.startswith("operator<=>", i) else "operator()"
            out.append(tok)
            i += len(tok)
            continue
        ch = s[i]
        if ch == "(":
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


def _norm_single_cpp_type_const(raw_t: str, is_template_arg: bool = False) -> str:
    """Canonicalize East (`int const*`) and West (`const int*`) C++ qualifiers while
    preserving pointee/reference/template constness and dropping only ABI-erased top-level by-value const."""
    t = raw_t.strip()
    if not t:
        return ""
    # Recursively normalize `<lambda>(arg1, ...)` and template argument lists `<...>` at top level of `t`
    t = re.sub(r"&\s*&&", "&", t)
    out_chars: List[str] = []
    i = 0
    n = len(t)
    paren = 0
    while i < n:
        if paren == 0 and t.startswith("<lambda>(", i):
            p_start = i + len("<lambda>(")
            p_depth = 1
            j = p_start
            while j < n and p_depth > 0:
                if t[j] == "(":
                    p_depth += 1
                elif t[j] == ")":
                    p_depth -= 1
                j += 1
            if p_depth == 0:
                lam_inner = t[p_start : j - 1].strip()
                if not lam_inner or lam_inner == "void":
                    out_chars.append("<lambda>()")
                else:
                    norm_largs = [
                        _norm_single_cpp_type_const(a, is_template_arg=False)
                        for a in _split_top_level_comma(lam_inner)
                    ]
                    out_chars.append(f"<lambda>({','.join(norm_largs)})")
                i = j
                continue
        ch = t[i]
        if ch in "([":
            paren += 1
            out_chars.append(ch)
            i += 1
            continue
        if ch in ")]" and paren > 0:
            paren -= 1
            out_chars.append(ch)
            i += 1
            continue
        if ch == "<" and paren == 0:
            if t.startswith("<lambda>", i):
                out_chars.append("<lambda>")
                i += 8
                continue
            depth = 1
            j = i + 1
            while j < n and depth > 0:
                if t.startswith("<lambda>", j):
                    j += 8
                    continue
                if t[j] == "<":
                    depth += 1
                elif t[j] == ">":
                    depth -= 1
                j += 1
            if depth == 0:
                inner_targs = _split_top_level_comma(t[i + 1 : j - 1])
                norm_targs = [_norm_single_cpp_type_const(a, is_template_arg=True) for a in inner_targs]
                out_chars.append(f"<{','.join(norm_targs)}>")
                i = j
                continue
        out_chars.append(ch)
        i += 1
    t = "".join(out_chars)

    # Scan outside `<...>` for the first pointer/reference/declarator token (`*`, `&`, `(`, `[`)
    ang = 0
    first_ind = -1
    has_ind_or_arr = False
    for idx, ch in enumerate(t):
        if ch == "<":
            ang += 1
        elif ch == ">" and ang > 0:
            ang -= 1
        elif ang == 0 and ch in "*&([":
            if first_ind == -1:
                first_ind = idx
            if ch in "*&[":
                has_ind_or_arr = True
        elif ang == 0 and ch in "*&[" and first_ind != -1:
            has_ind_or_arr = True
    # Check inside `(*)` / `(&)` if `first_ind` landed on `(`
    if not has_ind_or_arr and first_ind != -1:
        ang2 = 0
        for ch in t[first_ind:]:
            if ch == "<":
                ang2 += 1
            elif ch == ">" and ang2 > 0:
                ang2 -= 1
            elif ang2 == 0 and ch in "*&[":
                has_ind_or_arr = True
                break

    def _strip_outer_const(seg: str) -> Tuple[str, bool]:
        found = False
        res: List[str] = []
        k = 0
        m_len = len(seg)
        a_d = 0
        while k < m_len:
            if seg[k] == "<":
                a_d += 1
                res.append(seg[k])
                k += 1
            elif seg[k] == ">" and a_d > 0:
                a_d -= 1
                res.append(seg[k])
                k += 1
            elif a_d == 0 and seg.startswith("const", k) and (
                (k == 0 or not (seg[k - 1].isalnum() or seg[k - 1] == "_"))
                and (k + 5 == m_len or not (seg[k + 5].isalnum() or seg[k + 5] == "_"))
            ):
                found = True
                k += 5
            else:
                res.append(seg[k])
                k += 1
        return "".join(res).strip(), found

    if not has_ind_or_arr:
        cleaned_base, had_c = _strip_outer_const(t)
        if is_template_arg and had_c:
            return f"const {cleaned_base}"
        return cleaned_base

    base_part = t[:first_ind]
    ind_part = t[first_ind:]
    cleaned_base, had_c = _strip_outer_const(base_part)
    # Trailing top-level pointer const (`T* const`) is by-value and ABI-erased
    ind_part = re.sub(r"\*\s*const\s*$", "*", ind_part)
    prefix_c = "const " if had_c else ""
    return f"{prefix_c}{cleaned_base}{ind_part}"


def _canonicalize_fn_and_params_const(fn_part: str, params_part: str) -> Tuple[str, str]:
    norm_fn = _norm_single_cpp_type_const(fn_part, is_template_arg=False)
    p = params_part.strip()
    if not p.startswith("("):
        return norm_fn, p
    depth = 0
    end_p = -1
    for idx, ch in enumerate(p):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                end_p = idx
                break
    if end_p == -1:
        return norm_fn, p
    inner = p[1:end_p].strip()
    tail_qual = p[end_p + 1 :].strip()
    # GCC `.su` omits `const` on `<lambda(...)>` closure call operators while `c++filt` prints `operator()(...) const`.
    is_lambda_fn = norm_fn.endswith("<lambda>")
    mem_const = "" if is_lambda_fn else ("const" if re.search(r"\bconst\b", tail_qual) else "")
    if not inner or inner == "void":
        return norm_fn, f"(){mem_const}"
    norm_args = [_norm_single_cpp_type_const(a, is_template_arg=False) for a in _split_top_level_comma(inner)]
    return norm_fn, f"({','.join(norm_args)}){mem_const}"


def _enclosing_scope_prefixes(fn_clean: str) -> List[str]:
    """Return enclosing `ns::` / `ns::Class::` prefixes of `fn_clean` (longest first)."""
    parts: List[str] = []
    ang = 0
    cur: List[str] = []
    i = 0
    n = len(fn_clean)
    while i < n:
        ch = fn_clean[i]
        if ch == "<" and not fn_clean.startswith("<lambda>", i):
            ang += 1
            cur.append(ch)
            i += 1
        elif ch == ">" and ang > 0:
            ang -= 1
            cur.append(ch)
            i += 1
        elif ang == 0 and fn_clean.startswith("::", i):
            parts.append("".join(cur))
            cur = []
            i += 2
        else:
            cur.append(ch)
            i += 1
    prefixes: List[str] = []
    for end_idx in range(len(parts), 0, -1):
        cand_p = "::".join(parts[:end_idx]) + "::"
        if "<lambda>" not in cand_p and cand_p not in prefixes:
            prefixes.append(cand_p)
        no_a = cand_p.replace("ANON::", "")
        if no_a and no_a != "::" and "<lambda>" not in no_a and no_a not in prefixes:
            prefixes.append(no_a)
    prefixes.sort(key=len, reverse=True)
    return prefixes


@functools.lru_cache(maxsize=65536)
def _canonical_name_keys_cached(
    sig: str,
    location: str = "",
    clone_num: Optional[str] = None,
    clone_kind: Optional[str] = None,
    include_stem: bool = True,
    su_clone_only: Optional[str] = None,
) -> Tuple[str, ...]:
    """Generate const-aware canonical lookup keys from most-specific signature to (optional) stem."""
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
    # Strip C-style casts on non-type integer/enum template arguments (e.g. `<(unsigned char)4, true>` / `<(__gnu_cxx::_Lock_policy)2>`)
    s = re.sub(
        r"\((?:unsigned|signed|short|long|char|int|bool|__gnu_cxx::_Lock_policy)\s*(?:unsigned|signed|short|long|char|int|bool|\s)*\)(\d+)[uUlL]*",
        r"\1",
        s,
    )
    s = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", s)
    for pat, rep_s in _TYPE_SUBS:
        s = pat.sub(rep_s, s)
    for pat, rep_s in _GCC_MULTIWORD_INTS:
        s = pat.sub(rep_s, s)
    s = re.sub(r"\b(static|constexpr|inline|virtual|noexcept|__restrict|typename)\b", " ", s)
    s = _strip_enclosing_fn_scope_params(re.sub(r"\s+", " ", s).strip())
    # Strip leading return types inside template arguments from `llvm-cxxfilt` local-scope demangling
    # (e.g. `<bool cheetah_core::PinnedThreadPool::...<cheetah_core::CodecStatus cheetah_core::...>>`).
    s = re.sub(
        r"(?<=[<,])\s*(?:bool|void|int|unsigned int|unsigned long|size_t|[A-Za-z_][\w:]*::CodecStatus)\s+(?=[A-Za-z_][\w:]*::[A-Za-z_])",
        "",
        s,
    )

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

    def _clean_compact(x: str) -> str:
        x = re.sub(r"\bconst\s+(?=[A-Za-z_:])", "CONST\x00", x)
        x = re.sub(r"\s+", "", x)
        x = x.replace("CONST\x00", "const ")
        return _strip_default_std_tpl_args(x)

    norm_fn, norm_params = _canonicalize_fn_and_params_const(fn_path, params)

    _NS_INTERNAL_RE = re.compile(r"\bcheetah_core::(?:(?:ANON|[a-z][a-z0-9_]*)::(?!<lambda>))*")

    if m_su_clone:
        norm_p_no_anon = norm_params.replace("ANON::", "")
        norm_p_ns_rel = _NS_INTERNAL_RE.sub("", norm_p_no_anon)
        cp = _clean_compact(norm_p_no_anon)
        cp_ns = _clean_compact(norm_p_ns_rel)
        cp_col = _clean_compact(_collapse_angles_keep_lambda(norm_p_ns_rel))
        out_c: List[str] = []
        for ck_i in (f"__gcc_clone_{clone_num}::{cp}", f"__gcc_clone_{clone_num}::{cp_ns}", f"__gcc_clone_{clone_num}::{cp_col}"):
            if ck_i not in out_c:
                out_c.append(ck_i)
        return tuple(out_c)

    fn_stripped = _strip_trailing_fn_angle(norm_fn)
    fn_no_anon_sp = norm_fn.replace("ANON::", "")
    fn_stripped_no_anon_sp = fn_stripped.replace("ANON::", "")
    params_no_anon_sp = norm_params.replace("ANON::", "")

    # Strip enclosing scope prefixes BEFORE `_clean_compact` removes spaces (so `const Enclosing::T*` matches!)
    scope_prefs = _enclosing_scope_prefixes(_clean_compact(fn_stripped_no_anon_sp))
    scope_rel_params_sp = params_no_anon_sp
    scope_rel_fn_sp = fn_no_anon_sp
    for sp_pref in scope_prefs:
        pat_sp = re.compile(rf"(?<![\w:]){re.escape(sp_pref)}")
        scope_rel_params_sp = pat_sp.sub("", scope_rel_params_sp)
        if "<" in scope_rel_fn_sp:
            lt_i = scope_rel_fn_sp.index("<")
            scope_rel_fn_sp = scope_rel_fn_sp[:lt_i] + pat_sp.sub("", scope_rel_fn_sp[lt_i:])

    def _norm_lambda_ref_collapse(txt: str) -> str:
        # Unify GCC `.su` uncollapsed `<Lambda>(Lambda&&)` forwarding refs with Itanium `<Lambda&>(Lambda&)`
        txt = re.sub(r"(<lambda>\([^()]*\))\s*(?:&&|&)(?=\s*[,>)])", r"\1", txt)
        return txt

    ns_rel_fn_sp = _norm_lambda_ref_collapse(_NS_INTERNAL_RE.sub("", scope_rel_fn_sp))
    ns_rel_fn_stripped_sp = _norm_lambda_ref_collapse(_NS_INTERNAL_RE.sub("", fn_stripped_no_anon_sp))
    ns_rel_params_sp = _norm_lambda_ref_collapse(_NS_INTERNAL_RE.sub("", scope_rel_params_sp))

    compact_fn = _clean_compact(norm_fn)
    compact_fn_no_anon = _clean_compact(fn_no_anon_sp)
    compact_fn_stripped = _clean_compact(fn_stripped_no_anon_sp)
    compact_params = _clean_compact(norm_params)
    compact_params_no_anon = _clean_compact(params_no_anon_sp)
    scope_rel_params = _clean_compact(scope_rel_params_sp)
    ns_rel_params = _clean_compact(ns_rel_params_sp)

    def _collapse_closure_Forward_param(p_compact: str) -> str:
        if not p_compact.startswith("(") or "<lambda>" not in p_compact:
            return p_compact
        ep_idx = p_compact.rfind(")")
        if ep_idx == -1:
            return p_compact
        p_in = p_compact[1:ep_idx]
        p_tail = p_compact[ep_idx + 1 :]
        if not p_in:
            return p_compact
        out_a: List[str] = []
        for a_tok in _split_top_level_comma(p_in):
            if a_tok.endswith("::<lambda>&&"):
                out_a.append("<lambda>&&")
            elif a_tok.endswith("::<lambda>&"):
                out_a.append("const<lambda>&" if a_tok.startswith("const") else "<lambda>&")
            elif a_tok.endswith("::<lambda>"):
                out_a.append("<lambda>")
            else:
                out_a.append(a_tok)
        return f"({','.join(out_a)}){p_tail}"

    raw_has_trailing_const = bool(
        first_paren != -1 and re.search(r"\bconst\b", params.rsplit(")", 1)[-1])
    )

    exact_full = compact_fn + compact_params
    no_anon_full = compact_fn_no_anon + compact_params_no_anon
    scope_rel_full = _clean_compact(scope_rel_fn_sp) + scope_rel_params
    ns_rel_full = _clean_compact(ns_rel_fn_sp) + ns_rel_params
    stripped_no_anon = compact_fn_stripped + compact_params_no_anon
    scope_rel_stripped = compact_fn_stripped + scope_rel_params
    ns_rel_stripped = _clean_compact(ns_rel_fn_stripped_sp) + ns_rel_params

    # Precision secondary exact keys:
    # (a) Trailing default boolean template arg omitted in GCC `.su` enclosing scope (`<8>` vs `<8,true>`)
    no_anon_defbool = re.sub(r",(?:true|false)>", ">", no_anon_full)
    ns_rel_defbool = re.sub(r",(?:true|false)>", ">", ns_rel_full)
    # (b) GCC Itanium `SG_` nested-lambda parameter substitution compression (`fn<outer<inner::<lambda>>::<lambda>>(..., inner::<lambda>&&)`)
    ns_rel_lam_param = (
        _clean_compact(ns_rel_fn_sp) + _collapse_closure_Forward_param(ns_rel_params)
        if "<lambda>" in ns_rel_fn_sp
        else ""
    )
    no_anon_lam_param = (
        compact_fn_no_anon + _collapse_closure_Forward_param(compact_params_no_anon)
        if "<lambda>" in fn_no_anon_sp
        else ""
    )

    stem_only = _clean_compact(re.sub(r"\bconst\b", "", _collapse_angles_keep_lambda(fn_stripped))).replace(
        "ANON::", ""
    )
    if "::_FUN(" in s:
        if not stem_only.endswith("::_FUN"):
            stem_only += "::_FUN"
    elif _is_lambda_call_sig(s):
        if not stem_only.endswith("::<lambda>"):
            stem_only += "::<lambda>"

    base_keys: List[str] = []
    for k in (
        exact_full,
        no_anon_full,
        scope_rel_full,
        ns_rel_full,
        no_anon_defbool,
        ns_rel_defbool,
        no_anon_lam_param,
        ns_rel_lam_param,
        stripped_no_anon,
        scope_rel_stripped,
        ns_rel_stripped,
    ):
        if k and k not in base_keys:
            base_keys.append(k)

    def _with_raw_const_variants(p_list: Sequence[str]) -> List[str]:
        res_p: List[str] = []
        for pv in p_list:
            if not pv:
                continue
            if raw_has_trailing_const and not pv.endswith("const"):
                pvc = f"{pv}const"
                if pvc not in res_p:
                    res_p.append(pvc)
            if pv not in res_p:
                res_p.append(pv)
        return res_p

    if su_clone_only is not None:
        out_sc: List[str] = [f"__clone_{su_clone_only}::{k}" for k in base_keys]
        if norm_params:
            cp_col = _clean_compact(_collapse_angles_keep_lambda(ns_rel_params_sp))
            for pv in _with_raw_const_variants((scope_rel_params, ns_rel_params, cp_col)):
                ck = f"__gcc_clone_{su_clone_only}::{pv}"
                if ck not in out_sc:
                    out_sc.append(ck)
        return tuple(out_sc)

    out: List[str] = []
    for ctag in (clone_num, clone_kind):
        if ctag is not None:
            for k in base_keys:
                ck_full = f"__clone_{ctag}::{k}"
                if ck_full not in out:
                    out.append(ck_full)
    # GCC emits numeric `0(params)` ONLY for `.part.0`, and `constprop(params)` / `isra(params)` for `.constprop`/`.isra`.
    gcc_nameless_tags: List[str] = []
    if clone_kind == "part" and clone_num is not None:
        gcc_nameless_tags.append(clone_num)
    if clone_kind is not None and clone_kind not in gcc_nameless_tags:
        gcc_nameless_tags.append(clone_kind)
    for ctag in gcc_nameless_tags:
        if norm_params:
            cp_col = _clean_compact(_collapse_angles_keep_lambda(ns_rel_params_sp))
            for cp_v in _with_raw_const_variants(
                (compact_params_no_anon, scope_rel_params, ns_rel_params, cp_col)
            ):
                ck = f"__gcc_clone_{ctag}::{cp_v}"
                if ck not in out:
                    out.append(ck)
    for k in base_keys:
        if k not in out:
            out.append(k)
    if include_stem and stem_only and stem_only not in out:
        out.append(stem_only)
    return tuple(out)


def canonical_name_keys(
    sig: str,
    location: str = "",
    clone_num: Optional[str] = None,
    clone_kind: Optional[str] = None,
    include_stem: bool = True,
    su_clone_only: Optional[str] = None,
) -> List[str]:
    return list(
        _canonical_name_keys_cached(
            sig,
            location=location,
            clone_num=clone_num,
            clone_kind=clone_kind,
            include_stem=include_stem,
            su_clone_only=su_clone_only,
        )
    )


@dataclass
class SuRecord:
    tu_name: str
    location: str
    raw_sig: str
    frame_bytes: int
    qualifier: str
    is_mangled: bool = False
    clone_tag: Optional[str] = None


_CXXFILT_CMD = "c++filt"
_READELF_CMD = "readelf"
_OBJDUMP_CMD = "objdump"


@dataclass
class IndirectSite:
    addr: int
    mnemonic: str
    operand: str
    proven_table_slot: Optional[Tuple[str, int]] = None
    proven_sym: Optional[str] = None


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
    non_tail_callees: Set[str] = field(default_factory=set)
    addr_taken_syms: Set[str] = field(default_factory=set)
    addr_taken_counts: Dict[str, int] = field(default_factory=dict)
    indirect_sites: List[IndirectSite] = field(default_factory=list)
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
                rec.clone_tag = m_tr.group(1)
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
            return 8  # PortableLCHGF256 (portable_codecs.cpp): symbol_bits = 8, N <= 2^8 => q <= 8
        if "GF65536" in demangled or "PortableTowerLCH::" in demangled:
            # PortableTowerLCH (src/internal/portable/portable_codecs.cpp:4770,5796,5842) enforces
            # sc.N <= kOrder16 (65,536 = 2^16), symbol_bits = 16, and guards fft_rec_sub/ifft_rec_sub
            # entry with `if (q == 0u || q > 16u || ...) return;` => exact depth bound D_max = 16.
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
    """Return the library target key (`cheetah`, `cheetah/Release`, `cheetah_internal_static`, `default`) or None."""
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
            after = parts[i + 1 :]
            if not after:
                return None
            if after[0] == "src":
                return tgt
            # Multi-config CMake generators (Ninja Multi-Config / Visual Studio):
            # `CMakeFiles/<target>.dir/<Config>/src/...`
            if len(after) >= 2 and after[1] == "src" and not after[0].endswith(".dir"):
                return f"{tgt}/{after[0]}"
            return None
    return "default"


def is_library_su_or_obj(path: Path) -> bool:
    return classify_library_target(path) is not None


def _cmake_truthy(val: Optional[str]) -> bool:
    return val is not None and val.strip().upper() in ("1", "ON", "YES", "TRUE", "Y")


def _parse_cmake_cache_vars(cache_path: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if not cache_path.is_file():
        return out
    for raw_ln in cache_path.read_text(encoding="utf-8", errors="replace").splitlines():
        ln = raw_ln.strip()
        if not ln or ln.startswith(("//", "#")):
            continue
        m_c = re.match(r"^([A-Za-z0-9_]+):[A-Za-z0-9_-]+=(.*)$", ln)
        if m_c:
            out[m_c.group(1)] = m_c.group(2).strip()
    return out


def _expected_required_cmake_targets(build_dir: Path) -> Set[str]:
    """Determine which base CMake library targets MUST exist and be audited under `build_dir`."""
    cmake_files_dir = build_dir / "CMakeFiles"
    cache_path = build_dir / "CMakeCache.txt"
    manifest_path = build_dir / "cheetah_isa_manifest.json"
    is_cmake = cmake_files_dir.is_dir() or cache_path.is_file() or manifest_path.is_file()
    if not is_cmake:
        return set()

    required: Set[str] = {"cheetah"}
    if (cmake_files_dir / "cheetah_internal_static.dir").exists():
        required.add("cheetah_internal_static")

    tgt_dirs_txt = cmake_files_dir / "TargetDirectories.txt"
    if tgt_dirs_txt.is_file():
        td_raw = tgt_dirs_txt.read_text(encoding="utf-8", errors="replace")
        if "cheetah_internal_static.dir" in td_raw:
            required.add("cheetah_internal_static")

    cache_vars = _parse_cmake_cache_vars(cache_path)
    if cache_vars:
        wants_internal_consumers = (
            _cmake_truthy(cache_vars.get("CHEETAH_BUILD_TESTS"))
            or _cmake_truthy(cache_vars.get("CHEETAH_BUILD_PGO_TRAIN"))
            or cache_vars.get("CHEETAH_PGO_MODE", "").strip().upper() in ("GENERATE", "GEN")
        )
        has_shared_artifact = (
            any(build_dir.glob("libcheetah.so*"))
            or any(build_dir.glob("*/libcheetah.so*"))
            or any(build_dir.glob("libcheetah*.dylib"))
            or any(build_dir.glob("*/libcheetah*.dylib"))
        )
        is_shared_cfg = (
            _cmake_truthy(cache_vars.get("BUILD_SHARED_LIBS"))
            or has_shared_artifact
            or ("BUILD_SHARED_LIBS" not in cache_vars and "CMAKE_PROJECT_NAME" not in cache_vars)
        )
        if wants_internal_consumers and is_shared_cfg:
            required.add("cheetah_internal_static")
    return required


def _expected_manifest_sources(build_dir: Path, errors: List[str]) -> Set[str]:
    manifest_path = build_dir / "cheetah_isa_manifest.json"
    if not manifest_path.is_file():
        return set()
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        tiers = data.get("tiers")
        srcs: Set[str] = set()
        if isinstance(tiers, dict):
            for tier_list in tiers.values():
                if isinstance(tier_list, list):
                    for item in tier_list:
                        if isinstance(item, str) and item.strip():
                            srcs.add(item.strip().replace("\\", "/"))
        elif isinstance(data.get("objects"), list):
            for obj_item in data["objects"]:
                if isinstance(obj_item, dict) and isinstance(obj_item.get("source"), str) and obj_item["source"].strip():
                    srcs.add(obj_item["source"].strip().replace("\\", "/"))
        else:
            errors.append(f"Fail-closed: malformed `tiers` object in {manifest_path}")
            return set()
        if not srcs:
            errors.append(f"Fail-closed: empty compilation inventory in {manifest_path}")
        return srcs
    except Exception as exc:
        errors.append(f"Fail-closed: unable to parse {manifest_path}: {exc}")
        return set()


def _normalize_tu_source_path(tu_key: str) -> str:
    s = tu_key.replace("\\", "/")
    if s.endswith(".obj"):
        s = s[:-4]
    elif s.endswith(".o"):
        s = s[:-2]
    return s


def discover_target_tu_pairs(
    build_dir: Path,
) -> Tuple[Dict[str, Dict[str, Tuple[Path, Path]]], List[str]]:
    errors: List[str] = []
    if not build_dir.exists():
        return {}, [f"Build directory does not exist: {build_dir}"]

    required_base_tgts = _expected_required_cmake_targets(build_dir)
    expected_srcs = _expected_manifest_sources(build_dir, errors)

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
            base_tgt_nm, cfg_nm = (tgt.split("/", 1) if "/" in tgt else (tgt, ""))
            tdir_marker = f"{base_tgt_nm}.dir"
            of_parts = of.parts
            tu_key = of.name
            for idx_p in range(len(of_parts) - 1, -1, -1):
                if of_parts[idx_p] == tdir_marker and idx_p > 0 and of_parts[idx_p - 1] == "CMakeFiles":
                    rel_parts = list(of_parts[idx_p + 1 :])
                    if cfg_nm and rel_parts and rel_parts[0] == cfg_nm:
                        rel_parts = rel_parts[1:]
                    if rel_parts:
                        tu_key = "/".join(rel_parts)
                    break
            else:
                try:
                    rel_b = of.relative_to(build_dir).as_posix()
                    idx_s = rel_b.find("src/")
                    tu_key = rel_b[idx_s:] if idx_s != -1 else rel_b
                except ValueError:
                    tu_key = of.name
            if tu_key in pairs and pairs[tu_key][1] != of:
                tu_key = f"{of.parent.name}/{tu_key}"
            pairs[tu_key] = (sf, of)

        for sf in su_files:
            if sf not in matched_su:
                errors.append(f"[{tgt}] Fail-closed: orphan .su file missing compiled object (.o/.obj): {sf}")

        if pairs:
            target_pairs[tgt] = pairs

    tgts_by_cfg: Dict[str, Set[str]] = {}
    for t_full in target_pairs:
        b_nm, c_nm = (t_full.split("/", 1) if "/" in t_full else (t_full, ""))
        tgts_by_cfg.setdefault(c_nm, set()).add(b_nm)
    if not tgts_by_cfg:
        tgts_by_cfg[""] = set()
    for cfg_k, present_base in sorted(tgts_by_cfg.items()):
        cfg_sfx = f"/{cfg_k}" if cfg_k else ""
        for req_t in sorted(required_base_tgts):
            if req_t not in present_base:
                errors.append(
                    f"Fail-closed: required CMake library target `{req_t}{cfg_sfx}` "
                    f"(`CMakeFiles/{req_t}.dir{cfg_sfx}`) is missing compiled object/.su artifacts under {build_dir}"
                )

    if expected_srcs:
        for tgt, pairs in sorted(target_pairs.items()):
            found_srcs = {_normalize_tu_source_path(k) for k in pairs}
            missing_srcs = sorted(expected_srcs - found_srcs)
            if missing_srcs:
                errors.append(
                    f"[{tgt}] Fail-closed: {len(missing_srcs)} expected library TU(s) from "
                    f"cheetah_isa_manifest.json missing (.o/.su): {missing_srcs[:8]}"
                )

    return target_pairs, errors


def _looks_mangled_itanium(sym: str) -> bool:
    return sym.startswith("_Z") or sym.startswith("__Z")


_UNRESOLVED_MANGLED_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_$])_?_Z(?:[NKLSGTVr]|\d|[a-z]{2})[A-Za-z0-9_$]+")


def _is_valid_demangled_output(raw_sym: str, dem_str: str) -> bool:
    """Reject empty demangler output or output still containing unresolved Itanium mangled tokens."""
    d = dem_str.strip()
    if not d:
        return False
    if _looks_mangled_itanium(raw_sym):
        if d == raw_sym or _looks_mangled_itanium(d):
            return False
        if _UNRESOLVED_MANGLED_TOKEN_RE.search(d):
            return False
    return True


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
        still_invalid: List[str] = []
        for raw_s, dem_s in zip(uniq, dem_lines):
            d = dem_s.strip()
            if not _is_valid_demangled_output(raw_s, d):
                still_invalid.append(raw_s)
            out[raw_s] = d
        if still_invalid:
            for alt_tool in ("llvm-cxxfilt", "llvm-cxxfilt-20", "llvm-cxxfilt-18"):
                if _CXXFILT_CMD == "c++filt" and shutil.which(alt_tool):
                    try:
                        p2 = subprocess.run(
                            [alt_tool],
                            input="\n".join(still_invalid) + "\n",
                            stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL,
                            text=True,
                            check=True,
                        )
                        alt_lines = p2.stdout.splitlines()
                        if len(alt_lines) == len(still_invalid):
                            for rs, ds in zip(still_invalid, alt_lines):
                                ds_clean = ds.strip()
                                if _is_valid_demangled_output(rs, ds_clean):
                                    out[rs] = ds_clean
                        still_invalid = [
                            rs for rs in still_invalid if not _is_valid_demangled_output(rs, out.get(rs, ""))
                        ]
                        if not still_invalid:
                            break
                    except Exception:
                        pass
            # Handle compiler clone suffixes (`_ZN...fooEv.part.0`) if base symbol genuinely demangles
            for rs in list(still_invalid):
                m_dot = re.match(r"^(_?_Z[^.]+)((?:\.(?:part|constprop|isra|cold|llvm)(?:\.[0-9]+)?)+)$", rs)
                if m_dot:
                    base_m, suf_m = m_dot.group(1), m_dot.group(2)
                    cand_tools = [_CXXFILT_CMD]
                    if _CXXFILT_CMD == "c++filt":
                        for at in ("llvm-cxxfilt", "llvm-cxxfilt-20", "llvm-cxxfilt-18"):
                            if shutil.which(at):
                                cand_tools.append(at)
                    for tool_b in cand_tools:
                        p_sub = subprocess.run(
                            [tool_b],
                            input=base_m + "\n",
                            stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE,
                            text=True,
                            check=True,
                        )
                        dem_b = p_sub.stdout.strip()
                        if _is_valid_demangled_output(base_m, dem_b):
                            out[rs] = f"{dem_b} [clone {suf_m}]"
                            break
            unresolved = [rs for rs in uniq if not _is_valid_demangled_output(rs, out.get(rs, ""))]
            if unresolved:
                errors.append(
                    f"Fail-closed: {len(unresolved)} symbol(s) produced empty or unresolved mangled demangler output: "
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
    kt_kind_ranges: Dict[str, List[Tuple[int, int, str, str]]] = field(default_factory=dict)
    kt_obj_syms: Dict[str, Tuple[str, int, int, str]] = field(default_factory=dict)
    sec_addr_to_sym: Dict[Tuple[str, int], str] = field(default_factory=dict)
    sec_func_ranges: Dict[str, List[Tuple[int, int, str]]] = field(default_factory=dict)
    cold_sec_addrs: Set[Tuple[str, int]] = field(default_factory=set)
    exec_nonempty_sections: Set[str] = field(default_factory=set)
    func_sec_addr_sizes: Dict[Tuple[str, int], Tuple[int, str]] = field(default_factory=dict)


def _read_elf64_shstrtab_names(obj_path: Path) -> Dict[str, str]:
    """Read untruncated ELF64 `.shstrtab` section names directly from `obj_path` (GNU `readelf -SW` truncates at 255 chars)."""
    import struct

    out: Dict[str, str] = {}
    try:
        raw = obj_path.read_bytes()
        if len(raw) < 64 or raw[:5] != b"\x7fELF\x02":
            return out
        endian = "<" if raw[5] == 1 else (">" if raw[5] == 2 else "")
        if not endian:
            return out
        e_shoff = struct.unpack_from(f"{endian}Q", raw, 40)[0]
        e_shentsize, e_shnum, e_shstrndx = struct.unpack_from(f"{endian}HHH", raw, 58)
        if e_shoff == 0 or e_shentsize < 64 or e_shoff + e_shentsize > len(raw):
            return out
        if e_shnum == 0:
            e_shnum = struct.unpack_from(f"{endian}Q", raw, e_shoff + 32)[0]
        if e_shstrndx == 0xFFFF:
            e_shstrndx = struct.unpack_from(f"{endian}I", raw, e_shoff + 40)[0]
        if e_shstrndx >= e_shnum or e_shoff + e_shnum * e_shentsize > len(raw):
            return out
        str_hdr_off = e_shoff + e_shstrndx * e_shentsize
        str_off, str_sz = struct.unpack_from(f"{endian}QQ", raw, str_hdr_off + 24)
        if str_off + str_sz > len(raw):
            return out
        shstr = raw[str_off : str_off + str_sz]
        for idx in range(e_shnum):
            sh_name_off = struct.unpack_from(f"{endian}I", raw, e_shoff + idx * e_shentsize)[0]
            if sh_name_off < len(shstr):
                end_z = shstr.find(b"\x00", sh_name_off)
                raw_nm = shstr[sh_name_off:] if end_z == -1 else shstr[sh_name_off:end_z]
                out[str(idx)] = raw_nm.decode("utf-8", errors="replace")
    except Exception:
        return {}
    return out


def parse_elf_func_bodies(
    obj_path: Optional[Path],
    errors: List[str],
) -> ElfObjectMeta:
    """Extract ELF section names, executable section inventory, function bodies, and data-table metadata (fail-closed)."""
    meta = ElfObjectMeta()
    if obj_path is None or not obj_path.is_file():
        errors.append(f"Fail-closed: missing ELF object file for metadata extraction: {obj_path}")
        return meta
    exact_sh_names = _read_elf64_shstrtab_names(obj_path)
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
                s_idx = m_s.group(1)
                re_nm = m_s.group(2)
                full_nm = exact_sh_names.get(s_idx)
                if full_nm and full_nm.startswith(re_nm):
                    sec_names[s_idx] = full_nm
                else:
                    sec_names[s_idx] = re_nm
            m_exec = re.match(
                r"^\s*\[\s*(\d+)\]\s+(\S+)\s+(\S+)\s+[0-9a-fA-F]+\s+[0-9a-fA-F]+\s+([0-9a-fA-F]+)\s+[0-9a-fA-F]+\s+([A-Za-z]+)\s+\d+\s+\d+\s+\d+\s*$",
                ln,
            )
            if m_exec and "X" in m_exec.group(5) and m_exec.group(3) != "NOBITS":
                if int(m_exec.group(4), 16) > 0:
                    e_idx = m_exec.group(1)
                    meta.exec_nonempty_sections.add(sec_names.get(e_idx, m_exec.group(2)))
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
    if "Symbol table" not in sym_proc.stdout and "Num:" not in sym_proc.stdout:
        errors.append(f"Fail-closed: `{_READELF_CMD} -Ws` returned missing/truncated symbol table on {obj_path}")
        return meta

    for ln in sym_proc.stdout.splitlines():
        parts = ln.split()
        if len(parts) < 8 or not parts[0].endswith(":"):
            continue
        stype = parts[3]
        if stype not in ("FUNC", "OBJECT"):
            continue
        shndx = parts[-2]
        raw_sym_col = parts[-1].strip()
        if shndx in ("UND", "ABS"):
            continue
        if shndx not in sec_names:
            errors.append(
                f"Fail-closed: `{_READELF_CMD} -Ws` symbol `{raw_sym_col}` references unknown section index `{shndx}` on {obj_path}"
            )
            continue
        sec_nm = sec_names[shndx]
        try:
            val = int(parts[1], 16)
            sz = int(parts[2], 0)
        except ValueError:
            errors.append(
                f"Fail-closed: `{_READELF_CMD} -Ws` malformed value/size columns in row `{ln.strip()}` on {obj_path}"
            )
            continue
        if stype == "OBJECT":
            if raw_sym_col.startswith(("_ZTV", "_ZTI", "_ZTS")):
                meta.vtable_ranges.setdefault(sec_nm, []).append((val, val + max(sz, 8)))
            else:
                kt_kind: Optional[str] = None
                if "ShardEC" in raw_sym_col or "shard_ec" in raw_sym_col:
                    kt_kind = "__shard_ec_kt__"
                elif "R2B32" in raw_sym_col or "r2b32" in raw_sym_col:
                    kt_kind = "__r2b32_kt__"
                elif (
                    "PortableKernelImpl" in raw_sym_col
                    or "PortableTable" in raw_sym_col
                    or "portable_table" in raw_sym_col
                ):
                    kt_kind = "__portable_kt__"
                elif sz >= 8:
                    kt_kind = "__data_tbl__"
                if kt_kind is not None:
                    hi_val = val + (max(sz, 8) if kt_kind != "__data_tbl__" else sz)
                    meta.kt_kind_ranges.setdefault(sec_nm, []).append((val, hi_val, kt_kind, raw_sym_col))
                    if sec_nm.startswith((".rodata", ".data.rel.ro")):
                        meta.kt_obj_syms[raw_sym_col] = (sec_nm, val, hi_val, kt_kind)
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
        if sec_nm in meta.exec_nonempty_sections and sz > 0:
            prev_sz_ent = meta.func_sec_addr_sizes.get((sec_nm, val))
            if prev_sz_ent is None or sz > prev_sz_ent[0]:
                meta.func_sec_addr_sizes[(sec_nm, val)] = (sz, raw_sym_col)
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


_CPP_FUNDAMENTAL_COMPACT: Set[str] = {
    "void",
    "bool",
    "char",
    "signedchar",
    "unsignedchar",
    "short",
    "unsignedshort",
    "int",
    "unsignedint",
    "long",
    "unsignedlong",
    "longlong",
    "unsignedlonglong",
    "float",
    "double",
    "longdouble",
    "wchar_t",
    "char8_t",
    "char16_t",
    "char32_t",
    "__int128",
    "unsigned__int128",
}


def _split_compact_fn_and_args(compact_sig: str) -> Optional[Tuple[str, List[str], str]]:
    ang = 0
    fp = -1
    for i, ch in enumerate(compact_sig):
        if compact_sig.startswith("operator<=>", i):
            continue
        if ch == "<" and not compact_sig.startswith("<lambda>", i):
            ang += 1
        elif ch == ">" and ang > 0:
            ang -= 1
        elif ch == "(" and ang == 0:
            fp = i
            break
    if fp == -1:
        return None
    fn_p = compact_sig[:fp]
    rest = compact_sig[fp:]
    depth = 0
    ep = -1
    for idx, ch in enumerate(rest):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                ep = idx
                break
    if ep == -1:
        return None
    inner = rest[1:ep]
    m_const = rest[ep + 1 :]
    args = [] if not inner else _split_top_level_comma(inner)
    return fn_p, args, m_const


def _is_typedef_compatible_cpp_sig(body_dem: str, rec: SuRecord) -> bool:
    """Allow unexpanded user `typedef`/`using` identifiers in GCC `.su` parameters while enforcing
    exact qualified function name, member constness, parameter arity, and built-in/const pointer fidelity."""
    if rec.is_mangled:
        return False
    b_clean = re.sub(r"\s*\[clone [^\]]*\]", "", body_dem).strip()
    if rec.raw_sig.strip().startswith("_Idxs = ") and "tuple" in rec.location and "std::__tuple_cmp<" in b_clean:
        return True
    b_ks = canonical_name_keys(b_clean, include_stem=False)
    r_ks = canonical_name_keys(rec.raw_sig, location=rec.location, include_stem=False)
    if not b_ks or not r_ks:
        return False
    # Compare scope/namespace-relative stripped-template keys
    b_sp = _split_compact_fn_and_args(b_ks[-2] if len(b_ks) >= 2 else b_ks[0])
    r_sp = _split_compact_fn_and_args(r_ks[-2] if len(r_ks) >= 2 else r_ks[0])
    if b_sp is None or r_sp is None:
        return False
    b_fn, b_args, b_mc = b_sp
    r_fn, r_args, r_mc = r_sp
    if b_fn != r_fn or b_mc != r_mc or len(b_args) != len(r_args):
        return False
    for ba, ra in zip(b_args, r_args):
        if ba == ra:
            continue
        r_const = ra.startswith("const") and len(ra) > 5 and not (ra[5].isalnum() or ra[5] == "_")
        b_const = ba.startswith("const") and len(ba) > 5 and not (ba[5].isalnum() or ba[5] == "_")
        ra_core = ra[5:].lstrip() if r_const else ra
        ba_core = ba[5:].lstrip() if b_const else ba
        while ra_core and ba_core and ra_core[-1] in "*&" and ra_core[-1] == ba_core[-1]:
            ra_core = ra_core[:-1]
            ba_core = ba_core[:-1]
        is_user_typedef_id = (
            bool(re.match(r"^[A-Za-z_][\w:]*$", ra_core)) and ra_core not in _CPP_FUNDAMENTAL_COMPACT
        ) or bool(re.match(r"^[A-Za-z_][\w:]*<[^<>]+>::[A-Za-z_]\w*$", ra_core))
        if not is_user_typedef_id:
            return False
        if r_const != b_const:
            return False
    return True


def _is_independently_compatible_su(
    raw_sym: str,
    demangled: str,
    rec: SuRecord,
    dem_map: Dict[str, str],
) -> bool:
    """Verify strict signature compatibility (never bare stem on mangled C++ symbols)."""
    clean_dem = demangled.replace(" [deleting dtor]", "").strip()
    rec_dem = (
        dem_map.get(rec.raw_sig, rec.raw_sig).replace(" [deleting dtor]", "").strip()
        if rec.is_mangled
        else rec.raw_sig.strip()
    )
    if not _looks_mangled_itanium(raw_sym):
        # Unmangled C / `extern "C"` symbol (cannot be overloaded in ELF):
        if rec.raw_sig.strip() == raw_sym:
            return True
        if not rec.is_mangled and "::" not in rec_dem.split("(", 1)[0]:
            rec_ks = canonical_name_keys(rec_dem, location=rec.location, include_stem=True)
            if rec_ks and rec_ks[-1] == raw_sym:
                return True
        return False

    m_clones = list(re.finditer(r"\.(part|constprop|isra|specialized)\.(\d+)", raw_sym))
    if rec.clone_tag is not None and not m_clones:
        return False

    c_kind = m_clones[-1].group(1) if m_clones else None
    c_num = m_clones[-1].group(2) if m_clones else None
    parent_dem = re.sub(r"\s*\[clone [^\]]*\]", "", clean_dem).strip()

    body_exact = set(canonical_name_keys(parent_dem, clone_num=c_num, clone_kind=c_kind, include_stem=False))
    rec_exact = set(
        canonical_name_keys(
            rec_dem, location=rec.location, include_stem=False, su_clone_only=rec.clone_tag
        )
    )
    if body_exact & rec_exact:
        return True

    if _is_typedef_compatible_cpp_sig(parent_dem, rec):
        return True

    # GCC `toplev.cc` `strrchr(name, '.')` suffix truncation when a template argument contains `.`
    if not rec.is_mangled and len(rec_dem) >= 4 and "(" in rec_dem:
        exp_dem = expand_gcc_with_clause(clean_dem)
        if f".{rec_dem}" in exp_dem or f".{rec_dem}" in clean_dem:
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


_X86_INSN_PREFIXES: Set[str] = {
    "notrack",
    "bnd",
    "ds",
    "cs",
    "es",
    "fs",
    "gs",
    "ss",
    "lock",
    "rep",
    "repe",
    "repz",
    "repne",
    "repnz",
    "data16",
    "addr32",
    "rex",
    "rex64",
}
_DISASM_SEC_RE = re.compile(r"^Disassembly of section\s+([^:]+):\s*$")


_X86_SUBREG_TO_64: Dict[str, str] = {
    "eax": "rax", "ax": "rax", "al": "rax", "ah": "rax",
    "ebx": "rbx", "bx": "rbx", "bl": "rbx", "bh": "rbx",
    "ecx": "rcx", "cx": "rcx", "cl": "rcx", "ch": "rcx",
    "edx": "rdx", "dx": "rdx", "dl": "rdx", "dh": "rdx",
    "esi": "rsi", "si": "rsi", "sil": "rsi",
    "edi": "rdi", "di": "rdi", "dil": "rdi",
    "ebp": "rbp", "bp": "rbp", "bpl": "rbp",
    "esp": "rsp", "spl": "rsp",
    **{f"r{i}d": f"r{i}" for i in range(8, 16)},
    **{f"r{i}w": f"r{i}" for i in range(8, 16)},
    **{f"r{i}b": f"r{i}" for i in range(8, 16)},
    **{f"ymm{i}": f"xmm{i}" for i in range(32)},
    **{f"zmm{i}": f"xmm{i}" for i in range(32)},
}


def _arm_reg64(reg_tok: str) -> str:
    r = reg_tok.strip().lower()
    if r == "wzr":
        return "xzr"
    if r.startswith("w") and r[1:].isdigit():
        return f"x{r[1:]}"
    return r


def _canon_reg64(reg_tok: str) -> str:
    raw = reg_tok.strip().lower()
    if raw == "%sp":
        return "rsp"
    s = raw.lstrip("%")
    s = _arm_reg64(s)
    return _X86_SUBREG_TO_64.get(s, s)


def _is_nonstring_rodata_sec(sec_name: str) -> bool:
    return (sec_name == ".rodata" or sec_name.startswith(".rodata.")) and not sec_name.startswith(".rodata.str")


def parse_obj_disassembly(
    tu_name: str,
    asm_text: str,
    reloc_text: str,
    su_records: Sequence[SuRecord],
    obj_path: Optional[Path] = None,
) -> Tuple[Dict[str, FuncNode], Set[str], List[str]]:
    errors: List[str] = []
    elf_meta = parse_elf_func_bodies(obj_path, errors)
    if errors:
        return {}, set(), errors
    sym_to_body = elf_meta.sym_to_body
    body_aliases = elf_meta.body_aliases
    vtable_ranges = elf_meta.vtable_ranges

    is_x86_64_tu = bool(re.search(r"file format\s+elf64-x86-64\b", asm_text[:512], re.IGNORECASE))
    exact_x86_static_fb: Dict[str, int] = {}
    x86_fb_seen: Set[str] = set()
    x86_fb_disqualified: Set[str] = set()
    cur_fb_sym: Optional[str] = None
    cur_fb_in_prologue = True
    cur_fb_saw_sub_rsp = False
    cur_fb_pushes = 0
    cur_fb_sub_rsp = 0
    cur_fb_insns = 0

    def _finalize_x86_fb() -> None:
        if (
            is_x86_64_tu
            and cur_fb_sym is not None
            and cur_fb_insns > 0
            and cur_fb_sym not in x86_fb_disqualified
        ):
            exact_x86_static_fb[cur_fb_sym] = 8 + 8 * cur_fb_pushes + cur_fb_sub_rsp
        elif cur_fb_sym is not None and cur_fb_sym in x86_fb_disqualified:
            exact_x86_static_fb.pop(cur_fb_sym, None)

    def _x86_dst_operand(op_s: str) -> str:
        par_d = 0
        last_comma = -1
        for i_o, ch_o in enumerate(op_s):
            if ch_o == "(":
                par_d += 1
            elif ch_o == ")" and par_d > 0:
                par_d -= 1
            elif ch_o == "," and par_d == 0:
                last_comma = i_o
        return op_s[last_comma + 1 :].strip().lower() if last_comma != -1 else op_s.strip().lower()

    disasm_sections: Set[str] = set()
    disasm_sec_addrs: Set[Tuple[str, int]] = set()
    cur_scan_sec = ""
    raw_hdr_syms: List[str] = []
    non_cold_hdr_syms: List[str] = []
    for line in asm_text.splitlines():
        msec0 = _DISASM_SEC_RE.match(line.strip())
        if msec0:
            _finalize_x86_fb()
            cur_fb_sym = None
            cur_scan_sec = msec0.group(1).strip()
            disasm_sections.add(cur_scan_sec)
            continue
        fm0 = FUNC_HDR_RE.match(line)
        if fm0:
            _finalize_x86_fb()
            hdr_addr0 = int(fm0.group(1), 16)
            s_hdr = fm0.group(2).strip()
            if cur_scan_sec:
                disasm_sec_addrs.add((cur_scan_sec, hdr_addr0))
            base_hdr0 = re.sub(r"\.cold(?:\.\d+)?$", "", s_hdr)
            raw_hdr_syms.append(base_hdr0)
            is_cold_hdr0 = s_hdr != base_hdr0 or (
                (cur_scan_sec, hdr_addr0) in elf_meta.cold_sec_addrs
                or cur_scan_sec == ".text.unlikely"
                or cur_scan_sec.endswith(".cold")
            )
            if not is_cold_hdr0:
                non_cold_hdr_syms.append(s_hdr)
            if is_x86_64_tu:
                if is_cold_hdr0 or base_hdr0 in x86_fb_seen:
                    x86_fb_disqualified.add(base_hdr0)
                    exact_x86_static_fb.pop(base_hdr0, None)
                    cur_fb_sym = None
                else:
                    x86_fb_seen.add(base_hdr0)
                    cur_fb_sym = base_hdr0
                    cur_fb_in_prologue = True
                    cur_fb_saw_sub_rsp = False
                    cur_fb_pushes = 0
                    cur_fb_sub_rsp = 0
                    cur_fb_insns = 0
            continue
        if is_x86_64_tu and cur_fb_sym is not None and cur_fb_sym not in x86_fb_disqualified:
            im0 = INSN_LINE_RE.match(line)
            if im0:
                cur_fb_insns += 1
                mn0 = im0.group(3).lower()
                op0 = im0.group(4).strip()
                while (mn0 in _X86_INSN_PREFIXES or mn0.startswith("rex.")) and op0:
                    ps0 = op0.split(None, 1)
                    mn0 = ps0[0].lower()
                    op0 = ps0[1].strip() if len(ps0) > 1 else ""
                op0 = op0.split("#", 1)[0].strip()
                if any(k in op0 for k in ("alloca", "chkstk", "morestack")):
                    x86_fb_disqualified.add(cur_fb_sym)
                elif mn0 in ("enter", "leave", "leaveq", "pushf", "pushfq", "popf", "popfq"):
                    x86_fb_disqualified.add(cur_fb_sym)
                elif mn0 in ("push", "pushq"):
                    if (
                        not cur_fb_in_prologue
                        or cur_fb_saw_sub_rsp
                        or not re.match(r"^%r[a-z0-9]+$", op0.lower())
                        or op0.lower() == "%rsp"
                    ):
                        x86_fb_disqualified.add(cur_fb_sym)
                    else:
                        cur_fb_pushes += 1
                elif mn0 in ("pop", "popq"):
                    if cur_fb_in_prologue or op0.lower() in ("%rsp", "%esp"):
                        x86_fb_disqualified.add(cur_fb_sym)
                elif mn0 in ("call", "callq", "jmp", "jmpq", "ret", "retq") or mn0.startswith("j"):
                    cur_fb_in_prologue = False
                else:
                    dst0 = _x86_dst_operand(op0)
                    if dst0 in ("%rsp", "%esp", "%spl"):
                        if mn0 in ("sub", "subq") and cur_fb_in_prologue and not cur_fb_saw_sub_rsp:
                            m_sub0 = re.match(r"^\$(-?(?:0x[0-9a-fA-F]+|\d+)),\s*%rsp$", op0)
                            if m_sub0 and 0 <= int(m_sub0.group(1), 0) < (1 << 31):
                                cur_fb_sub_rsp = int(m_sub0.group(1), 0)
                                cur_fb_saw_sub_rsp = True
                            else:
                                x86_fb_disqualified.add(cur_fb_sym)
                        elif mn0 in ("add", "addq") and not cur_fb_in_prologue:
                            m_add0 = re.match(r"^\$(-?(?:0x[0-9a-fA-F]+|\d+)),\s*%rsp$", op0)
                            if not (
                                m_add0
                                and 0 <= int(m_add0.group(1), 0) < (1 << 31)
                                and int(m_add0.group(1), 0) == cur_fb_sub_rsp
                            ):
                                x86_fb_disqualified.add(cur_fb_sym)
                        else:
                            x86_fb_disqualified.add(cur_fb_sym)
    _finalize_x86_fb()
    if is_x86_64_tu and exact_x86_static_fb:
        for al_list0 in body_aliases.values():
            fb_vals0 = {exact_x86_static_fb[s0] for s0 in al_list0 if s0 in exact_x86_static_fb}
            if len(fb_vals0) == 1:
                v_fb0 = next(iter(fb_vals0))
                for s0 in al_list0:
                    if s0 not in x86_fb_disqualified:
                        exact_x86_static_fb.setdefault(s0, v_fb0)

    # Cross-check ELF executable sections, ELF FUNC symbol rows, and objdump disassembly headers (fail-closed)
    missing_exec_secs = sorted(elf_meta.exec_nonempty_sections - disasm_sections)
    if missing_exec_secs:
        errors.append(
            f"{tu_name}: Fail-closed: non-empty executable ELF section(s) missing from `{_OBJDUMP_CMD} -dr` output: "
            f"{missing_exec_secs[:6]}"
        )
    if elf_meta.exec_nonempty_sections and not raw_hdr_syms:
        errors.append(
            f"{tu_name}: Fail-closed: `{_OBJDUMP_CMD} -dr` produced zero function headers across non-empty "
            f"executable section(s) {sorted(elf_meta.exec_nonempty_sections)[:6]}"
        )
    if (raw_hdr_syms or su_records) and not sym_to_body and not elf_meta.cold_sec_addrs:
        errors.append(
            f"{tu_name}: Fail-closed: `{_READELF_CMD} -Ws` extracted zero defined FUNC symbols despite "
            f"{len(raw_hdr_syms)} disassembled header(s) and {len(su_records)} .su record(s)"
        )
    missing_in_elf = sorted({s for s in non_cold_hdr_syms if s not in sym_to_body and not s.startswith(".")})
    if missing_in_elf:
        errors.append(
            f"{tu_name}: Fail-closed: {len(missing_in_elf)} disassembled function(s) missing FUNC entry in "
            f"`{_READELF_CMD} -Ws`: {missing_in_elf[:6]}"
        )
    missing_in_disasm = sorted(
        {
            sym_k
            for (sh_k, addr_k), al_list in body_aliases.items()
            for sym_k in al_list[:1]
            if sym_to_body[sym_k][2] in elf_meta.exec_nonempty_sections
            and (sym_to_body[sym_k][2], addr_k) not in disasm_sec_addrs
        }
    )
    if missing_in_disasm:
        errors.append(
            f"{tu_name}: Fail-closed: {len(missing_in_disasm)} ELF FUNC body/bodies missing from `{_OBJDUMP_CMD} -dr` "
            f"disassembly: {missing_in_disasm[:6]}"
        )

    mangled_su_syms = [r.raw_sig for r in su_records if r.is_mangled]
    alias_syms = [s for lst in body_aliases.values() for s in lst]
    dem_map = batch_demangle_symbols([*raw_hdr_syms, *mangled_su_syms, *alias_syms], errors)
    if errors:
        return {}, set(), errors

    su_by_mangled: Dict[str, List[Tuple[int, SuRecord]]] = {}
    su_exact: Dict[str, List[Tuple[int, SuRecord]]] = {}
    su_c_stem: Dict[str, List[Tuple[int, SuRecord]]] = {}
    su_rec_exact_ks: List[List[str]] = []
    for idx_rec, rec in enumerate(su_records):
        if rec.is_mangled:
            su_by_mangled.setdefault(rec.raw_sig, []).append((idx_rec, rec))
            dem_sig = dem_map.get(rec.raw_sig, rec.raw_sig).replace(" [deleting dtor]", "")
        else:
            if re.match(r"^[A-Za-z_][\w]*$", rec.raw_sig):
                su_by_mangled.setdefault(rec.raw_sig, []).append((idx_rec, rec))
            dem_sig = rec.raw_sig
        exact_ks = canonical_name_keys(
            dem_sig, location=rec.location, include_stem=False, su_clone_only=rec.clone_tag
        )
        su_rec_exact_ks.append(exact_ks)
        for k in exact_ks:
            su_exact.setdefault(k, []).append((idx_rec, rec))
        if not rec.is_mangled and "::" not in dem_sig.split("(", 1)[0]:
            all_ks = canonical_name_keys(dem_sig, location=rec.location, include_stem=True)
            if all_ks and not all_ks[-1].startswith(("__gcc_clone_", "__clone_")):
                su_c_stem.setdefault(all_ks[-1], []).append((idx_rec, rec))

    nodes: Dict[str, FuncNode] = {}
    node_su_idx: Dict[str, int] = {}
    body_su_idx: Dict[Tuple[str, int], Tuple[int, int, str]] = {}
    used_su_indices: Set[int] = set()
    accounted_alias_su_indices: Set[int] = set()
    node_raw_sym: Dict[str, str] = {}
    node_bkey: Dict[str, Optional[Tuple[str, int]]] = {}
    node_cand_pairs: Dict[str, List[Tuple[str, str]]] = {}

    def _bind_node(
        node: FuncNode,
        idx_rec: int,
        rec: SuRecord,
        bkey: Optional[Tuple[str, int]] = None,
        override_bytes: Optional[int] = None,
        override_qual: Optional[str] = None,
    ) -> None:
        fb_val = override_bytes if override_bytes is not None else rec.frame_bytes
        q_val = override_qual if override_qual is not None else rec.qualifier
        node.frame_bytes = fb_val
        node.qualifier = q_val
        node.location = rec.location
        node.su_matched = True
        node_su_idx[node.node_id] = idx_rec
        used_su_indices.add(idx_rec)
        if bkey is not None:
            body_su_idx[bkey] = (idx_rec, fb_val, q_val)
            cur_rs = node_raw_sym.get(node.node_id, "")
            for al in body_aliases.get(bkey, ()):
                for al_idx, _ in su_by_mangled.get(al, ()):
                    accounted_alias_su_indices.add(al_idx)
                if al == cur_rs:
                    continue
                al_dem = re.sub(r"\s*\[clone \.cold(?:\.\d+)?\]$", "", dem_map.get(al, al)).replace(
                    " [deleting dtor]", ""
                ).strip()
                al_clean = re.sub(r"\s*\[clone [^\]]*\]", "", al_dem).strip()
                for al_k in canonical_name_keys(al_clean, include_stem=False):
                    if al_k.startswith(("__gcc_clone_", "__clone_")):
                        continue
                    for al_idx, al_rec in su_exact.get(al_k, ()):
                        if not al_rec.is_mangled:
                            accounted_alias_su_indices.add(al_idx)

    def _pick_conservative_su_hit(
        hits: Sequence[Tuple[int, SuRecord]],
        remaining_expected_bodies: int = 1,
        exact_fb: Optional[int] = None,
    ) -> Optional[Tuple[int, SuRecord, int, str]]:
        avail = [item for item in hits if item[0] not in used_su_indices]
        if not avail or len(avail) < max(1, remaining_expected_bodies):
            return None
        # When a colliding `.su` bucket contains multiple records of differing sizes (e.g. numbered local
        # lambdas `{lambda#1}` vs `{lambda#3}` `_FUN` thunks where GCC `.su` omits lambda ordinals), pair
        # disassembly-proven non-realigned x86-64 static frames (`8 + 8*entry_pushes + entry_sub_rsp`) with
        # matching `static` `.su` records first, and otherwise consume the smallest remaining record while
        # charging `max(frame_bytes)` across all unconsumed records in the bucket.
        if exact_fb is not None and len({r.frame_bytes for _, r in avail}) > 1:
            avail_exact = [(i, r) for i, r in avail if r.qualifier == "static" and r.frame_bytes == exact_fb]
            if avail_exact:
                c_idx, c_rec = avail_exact[0]
                return c_idx, c_rec, c_rec.frame_bytes, c_rec.qualifier
        avail_sorted = sorted(avail, key=lambda item: item[1].frame_bytes)
        chosen_idx, chosen_rec = avail_sorted[0]
        ub_bytes = max(r.frame_bytes for _, r in avail_sorted)
        ub_qual = (
            "dynamic,bounded"
            if any(r.qualifier == "dynamic,bounded" for _, r in avail_sorted)
            else chosen_rec.qualifier
        )
        return chosen_idx, chosen_rec, ub_bytes, ub_qual

    def _init_node_shell(raw_sym_in: str) -> FuncNode:
        base_sym = re.sub(r"\.cold(?:\.\d+)?$", "", raw_sym_in.strip())
        base_dem = re.sub(r"\s*\[clone \.cold(?:\.\d+)?\]$", "", dem_map.get(base_sym, base_sym)).strip()
        nid = f"{tu_name}::{base_sym}"
        node = nodes.get(nid)
        if node is not None:
            return node
        node = FuncNode(node_id=nid, tu_name=tu_name, demangled=base_dem)
        node_raw_sym[nid] = base_sym
        cand_syms = [base_sym]
        cand_pairs: List[Tuple[str, str]] = [(base_sym, base_dem)]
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
                    cand_pairs.append((al, al_dem))
        node.raw_aliases.add(base_sym)
        node.demangled_aliases.add(base_dem)
        node_bkey[nid] = bkey
        node_cand_pairs[nid] = cand_pairs
        nodes[nid] = node
        return node

    _TOP_LAMBDA_ORD_RE = re.compile(r"#(\d+)\}::operator\(\)\([^()]*\)(?:\s*const)?\s*$")
    all_bodies_by_k_ord: Dict[str, Dict[int, Set[Tuple[str, int]]]] = {}
    non_ord_keys: Set[str] = set()

    def _extract_top_lambda_ord(clean_dem_str: str) -> Optional[int]:
        m_lo = _TOP_LAMBDA_ORD_RE.search(clean_dem_str)
        return int(m_lo.group(1)) if m_lo else None

    def _narrow_lambda_ordinal_hits(
        kx: str,
        hits: Sequence[Tuple[int, SuRecord]],
        ord_num: Optional[int],
        pass_ord_bodies: Dict[Tuple[str, int], Set[Tuple[str, int]]],
    ) -> Optional[Tuple[Sequence[Tuple[int, SuRecord]], int]]:
        if ord_num is None or len(hits) <= 1 or kx in non_ord_keys:
            return None
        ord_map = all_bodies_by_k_ord.get(kx)
        if not ord_map or len(ord_map) <= 1:
            return None
        loc_groups: Dict[Tuple[str, int, int], List[Tuple[int, SuRecord]]] = {}
        for idx_h, rec_h in hits:
            if rec_h.is_mangled:
                return None
            m_lc = re.match(r"^(.+):(\d+):(\d+)$", rec_h.location)
            if not m_lc:
                return None
            l_key = (m_lc.group(1), int(m_lc.group(2)), int(m_lc.group(3)))
            loc_groups.setdefault(l_key, []).append((idx_h, rec_h))
        sorted_locs = sorted(loc_groups.keys())
        m_cnt = len(sorted_locs)
        if m_cnt <= 1 or set(ord_map.keys()) != set(range(1, m_cnt + 1)):
            return None
        if not all(len(loc_groups[sorted_locs[i - 1]]) >= len(ord_map[i]) for i in range(1, m_cnt + 1)):
            return None
        if not (1 <= ord_num <= m_cnt):
            return None
        sub_hits = loc_groups[sorted_locs[ord_num - 1]]
        sub_rem = len(pass_ord_bodies.get((kx, ord_num), set()))
        return sub_hits, sub_rem

    def _run_stage2_pass(target_nodes: Sequence[FuncNode], clone_fallback: bool) -> None:
        # Count distinct STILL-UNMATCHED ELF bodies per candidate key for this pass.
        rem_bodies_by_k: Dict[str, Set[Tuple[str, int]]] = {}
        rem_bodies_by_k_ord: Dict[Tuple[str, int], Set[Tuple[str, int]]] = {}
        node_pass_keys: Dict[str, List[Tuple[str, str, Optional[int], List[str]]]] = {}
        for nd_p in target_nodes:
            if nd_p.su_matched:
                continue
            bkey_p = node_bkey.get(nd_p.node_id)
            if bkey_p is not None and bkey_p in body_su_idx:
                prev_idx, prev_fb, prev_q = body_su_idx[bkey_p]
                _bind_node(nd_p, prev_idx, su_records[prev_idx], bkey_p, prev_fb, prev_q)
                continue
            base_s_p = node_raw_sym[nd_p.node_id]
            m_cl_p = re.search(r"(?:\.(part|constprop|isra|specialized)\.(\d+))+$", base_s_p)
            ck_p = m_cl_p.group(1) if m_cl_p else None
            cn_p = m_cl_p.group(2) if m_cl_p else None
            if not clone_fallback and ck_p is not None:
                key_pred = lambda k_x: k_x.startswith(("__clone_", "__gcc_clone_"))
            elif clone_fallback and ck_p is not None:
                key_pred = lambda k_x: not k_x.startswith(("__clone_", "__gcc_clone_"))
            elif not clone_fallback and ck_p is None:
                key_pred = lambda k_x: not k_x.startswith(("__clone_", "__gcc_clone_"))
            else:
                continue

            bk_eff = bkey_p if bkey_p is not None else ("__nobinfo__", hash(base_s_p))
            per_cand_ks: List[Tuple[str, str, Optional[int], List[str]]] = []
            for c_sym, c_dem in node_cand_pairs.get(nd_p.node_id, ()):
                c_clean = re.sub(r"\s*\[clone [^\]]*\]", "", c_dem.replace(" [deleting dtor]", "")).strip()
                ord_c = _extract_top_lambda_ord(c_clean)
                ks_f = [
                    kx
                    for kx in canonical_name_keys(c_clean, clone_num=cn_p, clone_kind=ck_p, include_stem=False)
                    if key_pred(kx)
                ]
                if ks_f:
                    per_cand_ks.append((c_sym, c_dem, ord_c, ks_f))
                    for kx in ks_f:
                        rem_bodies_by_k.setdefault(kx, set()).add(bk_eff)
                        if ord_c is not None:
                            rem_bodies_by_k_ord.setdefault((kx, ord_c), set()).add(bk_eff)
            node_pass_keys[nd_p.node_id] = per_cand_ks

        # Bind nodes with disassembly-proven exact static frames before dynamic/realigned siblings so
        # proven `static` `.su` entries are claimed before dynamic siblings take `max(remaining)`.
        bind_nodes = sorted(
            target_nodes,
            key=lambda nd_x: 0 if exact_x86_static_fb.get(node_raw_sym[nd_x.node_id]) is not None else 1,
        )
        for nd_p in bind_nodes:
            if nd_p.su_matched:
                continue
            bkey_p = node_bkey.get(nd_p.node_id)
            if bkey_p is not None and bkey_p in body_su_idx:
                prev_idx, prev_fb, prev_q = body_su_idx[bkey_p]
                _bind_node(nd_p, prev_idx, su_records[prev_idx], bkey_p, prev_fb, prev_q)
                continue
            bk_eff = bkey_p if bkey_p is not None else ("__nobinfo__", hash(node_raw_sym[nd_p.node_id]))
            nd_exact_fb = exact_x86_static_fb.get(node_raw_sym[nd_p.node_id])
            for c_sym, c_dem, ord_c, ks_f in node_pass_keys.get(nd_p.node_id, ()):
                if nd_p.su_matched:
                    break
                for kx in ks_f:
                    hits = su_exact.get(kx, ())
                    if not hits:
                        continue
                    narrowed = _narrow_lambda_ordinal_hits(kx, hits, ord_c, rem_bodies_by_k_ord)
                    if narrowed is not None:
                        eff_hits, rem_n = narrowed
                    else:
                        eff_hits = hits
                        rem_n = len(rem_bodies_by_k.get(kx, set()))
                    best_e = _pick_conservative_su_hit(
                        eff_hits, remaining_expected_bodies=rem_n, exact_fb=nd_exact_fb
                    )
                    if best_e is None and not clone_fallback and kx.startswith("__clone_"):
                        base_kx = kx.split("::", 1)[1] if "::" in kx else ""
                        if base_kx:
                            avail_clone = [it for it in eff_hits if it[0] not in used_su_indices]
                            avail_parent = [
                                it for it in su_exact.get(base_kx, ()) if it[0] not in used_su_indices
                            ]
                            non_clone_cnt = len(rem_bodies_by_k.get(base_kx, set()))
                            if avail_clone and (
                                len(avail_clone) + max(0, len(avail_parent) - non_clone_cnt) >= max(1, rem_n)
                            ):
                                combined_pool = [*avail_clone, *avail_parent]
                                c_idx, c_rec = sorted(avail_clone, key=lambda item: item[1].frame_bytes)[0]
                                ub_b = max(r.frame_bytes for _, r in combined_pool)
                                ub_q = (
                                    "dynamic,bounded"
                                    if any(r.qualifier == "dynamic,bounded" for _, r in combined_pool)
                                    else c_rec.qualifier
                                )
                                best_e = (c_idx, c_rec, ub_b, ub_q)
                    if best_e is not None and _is_independently_compatible_su(
                        c_sym, c_dem, best_e[1], dem_map
                    ):
                        _bind_node(nd_p, best_e[0], best_e[1], bkey_p, best_e[2], best_e[3])
                        for _, _, ord_done, ks_done in node_pass_keys.get(nd_p.node_id, ()):
                            for k_done in ks_done:
                                if k_done in rem_bodies_by_k:
                                    rem_bodies_by_k[k_done].discard(bk_eff)
                                if ord_done is not None and (k_done, ord_done) in rem_bodies_by_k_ord:
                                    rem_bodies_by_k_ord[(k_done, ord_done)].discard(bk_eff)
                        break

    # Pre-initialize all disassembled function nodes (COMDAT `.text.*` before non-COMDAT `.text`).
    comdat_hdrs: List[str] = []
    non_comdat_hdrs: List[str] = []
    for hdr_sym in raw_hdr_syms:
        b_pre = sym_to_body.get(hdr_sym)
        if b_pre is not None and b_pre[2].startswith((".text.", ".text.unlikely.")):
            comdat_hdrs.append(hdr_sym)
        else:
            non_comdat_hdrs.append(hdr_sym)
    ordered_nodes: List[FuncNode] = []
    seen_init_nids: Set[str] = set()
    for hdr_sym in [*comdat_hdrs, *non_comdat_hdrs]:
        nd_i = _init_node_shell(hdr_sym)
        if nd_i.node_id not in seen_init_nids:
            seen_init_nids.add(nd_i.node_id)
            ordered_nodes.append(nd_i)

    for nd_ord in ordered_nodes:
        bk_ord = node_bkey.get(nd_ord.node_id)
        bk_ord_eff = bk_ord if bk_ord is not None else ("__nobinfo__", hash(node_raw_sym[nd_ord.node_id]))
        for _, c_dem_o in node_cand_pairs.get(nd_ord.node_id, ()):
            c_clean_o = re.sub(r"\s*\[clone [^\]]*\]", "", c_dem_o.replace(" [deleting dtor]", "")).strip()
            ord_v = _extract_top_lambda_ord(c_clean_o)
            for kx_o in canonical_name_keys(c_clean_o, include_stem=False):
                if kx_o.startswith(("__clone_", "__gcc_clone_")):
                    continue
                if ord_v is not None:
                    all_bodies_by_k_ord.setdefault(kx_o, {}).setdefault(ord_v, set()).add(bk_ord_eff)
                else:
                    non_ord_keys.add(kx_o)

    # Stage 1: Exact mangled symbol or same-body ELF alias ((shndx, st_value) C1==C2 / D1==D2)
    for nd_s1 in ordered_nodes:
        bkey_s1 = node_bkey.get(nd_s1.node_id)
        if bkey_s1 is not None and bkey_s1 in body_su_idx:
            prev_idx, prev_fb, prev_q = body_su_idx[bkey_s1]
            _bind_node(nd_s1, prev_idx, su_records[prev_idx], bkey_s1, prev_fb, prev_q)
            continue
        m_hits: List[Tuple[int, SuRecord]] = []
        for c_sym, _ in node_cand_pairs.get(nd_s1.node_id, ()):
            for item in su_by_mangled.get(c_sym, ()):
                if item not in m_hits:
                    m_hits.append(item)
        best_m = _pick_conservative_su_hit(m_hits, remaining_expected_bodies=1)
        if best_m is not None:
            _bind_node(nd_s1, best_m[0], best_m[1], bkey_s1, best_m[2], best_m[3])

    # Stage 2A: Non-clone exact signatures + explicit clone-tag (`__clone_` / `__gcc_clone_`) signatures
    _run_stage2_pass(ordered_nodes, clone_fallback=False)
    # Stage 2B: Remaining compiler clones (`.constprop.N`, `.isra.N`, `.part.N`, `.specialized.N`) against unconsumed parent `.su` records
    _run_stage2_pass(ordered_nodes, clone_fallback=True)

    # Stage 3 (C-only): Unmangled C / `extern "C"` symbols (never mangled C++!)
    for nd_c in ordered_nodes:
        if nd_c.su_matched:
            continue
        bkey_c = node_bkey.get(nd_c.node_id)
        if bkey_c is not None and bkey_c in body_su_idx:
            prev_idx, prev_fb, prev_q = body_su_idx[bkey_c]
            _bind_node(nd_c, prev_idx, su_records[prev_idx], bkey_c, prev_fb, prev_q)
            continue
        base_s_c = node_raw_sym[nd_c.node_id]
        if not _looks_mangled_itanium(base_s_c) and base_s_c in su_c_stem:
            best_c = _pick_conservative_su_hit(su_c_stem[base_s_c], remaining_expected_bodies=1)
            if best_c is not None and _is_independently_compatible_su(
                base_s_c, nd_c.demangled, best_c[1], dem_map
            ):
                _bind_node(nd_c, best_c[0], best_c[1], bkey_c, best_c[2], best_c[3])

    def get_or_create_node(raw_sym_in: str) -> FuncNode:
        return _init_node_shell(raw_sym_in)

    _X86_MEM_SLOT_RE = re.compile(r"^\*(-?(?:0x[0-9a-fA-F]+|\d+))?\(%([a-z0-9]+)\)$")
    _X86_SCALED_MEM_JMP_RE = re.compile(r"^\*(-?(?:0x[0-9a-fA-F]+|\d+))?\(,\s*%([a-z0-9]+),\s*8\)$")
    _X86_REG_IND_RE = re.compile(r"^\*%([a-z0-9]+)$")
    _X86_MOV_LOAD_RE = re.compile(r"^(-?(?:0x[0-9a-fA-F]+|\d+))?\(%([a-z0-9]+)\),\s*%([a-z0-9]+)$")
    _X86_MOV_REG_RE = re.compile(r"^%([a-z0-9]+),\s*%([a-z0-9]+)$")
    _X86_MOV_SPILL_RE = re.compile(r"^%([a-z0-9]+),\s*(-?(?:0x[0-9a-fA-F]+|\d+))?\(%(rsp|rbp)\)$")
    _X86_RIP_DST_RE = re.compile(r"^(-?(?:0x[0-9a-fA-F]+|\d+))?\(%rip\),\s*%([a-z0-9]+)$")
    _X86_JT_LOAD_RE = re.compile(r"^(-?(?:0x[0-9a-fA-F]+|\d+))?\(%([a-z0-9]+),\s*%[a-z0-9]+,\s*4\),\s*%([a-z0-9]+)$")
    _ARM_LDR_SLOT_RE = re.compile(r"^([wx]\d+),\s*\[(x\d+|sp)(?:,\s*#(-?(?:0x[0-9a-fA-F]+|\d+)))?\]$")
    _ARM_STR_SPILL_RE = re.compile(r"^([wx]\d+),\s*\[sp(?:,\s*#(-?(?:0x[0-9a-fA-F]+|\d+)))?\]$")
    _ARM_JT_IDX_LDR_RE = re.compile(r"^([wx]\d+),\s*\[(x\d+),\s*[wx]\d+(?:,[^\]]+)?\]$")
    _CONT_HEX_LINE_RE = re.compile(r"^\s*([0-9a-fA-F]+):\s+([0-9a-fA-F]{2,8}(?: [0-9a-fA-F]{2,8})*)\s*$")

    # Extract exact `.rodata* -> .text*` jump-table relocation entries so intra-procedural CFG fixed-point
    # analysis connects each proven `.rodata` switch jump to its exact basic-block targets.
    rodata_code_relocs: Dict[str, Dict[int, Tuple[str, str, int]]] = {}
    cur_ro_rsec = ""
    in_ro_rsec = False
    for rline in reloc_text.splitlines():
        rsh0 = RELOC_SEC_HDR_RE.match(rline)
        if rsh0:
            cur_ro_rsec = rsh0.group(1)
            in_ro_rsec = _is_nonstring_rodata_sec(cur_ro_rsec)
            continue
        if in_ro_rsec:
            rrr0 = RELOC_ROW_RE.match(rline.strip())
            if rrr0:
                try:
                    r_off0 = int(rrr0.group(1), 16)
                except ValueError:
                    continue
                r_ty0 = rrr0.group(2)
                if r_ty0 not in (
                    "R_X86_64_PC32",
                    "R_AARCH64_PREL32",
                    "R_X86_64_64",
                    "R_X86_64_32S",
                    "R_AARCH64_ABS64",
                ):
                    continue
                rb_t0, ra_t0 = parse_reloc_target(rrr0.group(3))
                if not rb_t0:
                    continue
                if rb_t0 == ".text" or rb_t0.startswith(".text."):
                    rodata_code_relocs.setdefault(cur_ro_rsec, {})[r_off0] = (r_ty0, rb_t0, ra_t0)
                elif rb_t0 in sym_to_body:
                    _, sym_b0, t_sec0 = sym_to_body[rb_t0]
                    rodata_code_relocs.setdefault(cur_ro_rsec, {})[r_off0] = (r_ty0, t_sec0, sym_b0 + ra_t0)

    # Partition disassembly into `(sec_name, hdr_addr, hdr_sym, body_lines)` function chunks and
    # collect all `.rodata*` jump-table base anchor offsets referenced across the TU.
    func_chunks: List[Tuple[str, int, str, List[str]]] = []
    cur_chunk_sec = ".text"
    cur_chunk_hdr: Optional[Tuple[str, int, str]] = None
    cur_chunk_lines: List[str] = []
    jt_anchor_sets: Dict[str, Set[int]] = {}
    scan_end_addr: Optional[int] = None
    for line in asm_text.splitlines():
        msec_c = _DISASM_SEC_RE.match(line.strip())
        if msec_c:
            if cur_chunk_hdr is not None:
                func_chunks.append((cur_chunk_hdr[0], cur_chunk_hdr[1], cur_chunk_hdr[2], cur_chunk_lines))
                cur_chunk_hdr = None
                cur_chunk_lines = []
            cur_chunk_sec = msec_c.group(1).strip()
            scan_end_addr = None
            continue
        fm_c = FUNC_HDR_RE.match(line)
        if fm_c:
            if cur_chunk_hdr is not None:
                func_chunks.append((cur_chunk_hdr[0], cur_chunk_hdr[1], cur_chunk_hdr[2], cur_chunk_lines))
            cur_chunk_hdr = (cur_chunk_sec, int(fm_c.group(1), 16), fm_c.group(2))
            cur_chunk_lines = []
            scan_end_addr = None
            continue
        if cur_chunk_hdr is None:
            continue
        cur_chunk_lines.append(line)
        im_sc = INSN_LINE_RE.match(line)
        if im_sc:
            try:
                ia_sc = int(im_sc.group(1), 16)
            except ValueError:
                ia_sc = 0
            blen_sc = sum(max(len(tok) // 2, 1) for tok in im_sc.group(2).lower().split())
            scan_end_addr = ia_sc + blen_sc
        else:
            mc_sc = _CONT_HEX_LINE_RE.match(line)
            if mc_sc and scan_end_addr is not None:
                try:
                    ca_sc = int(mc_sc.group(1), 16)
                except ValueError:
                    ca_sc = -1
                if ca_sc == scan_end_addr:
                    scan_end_addr += sum(max(len(tok) // 2, 1) for tok in mc_sc.group(2).lower().split())
            else:
                rm_sc = RELOC_INLINE_RE.match(line)
                if rm_sc:
                    try:
                        roff_sc = int(rm_sc.group(1), 16)
                    except ValueError:
                        roff_sc = 0
                    rtype_sc = rm_sc.group(2)
                    rbase_sc, radd_sc = parse_reloc_target(rm_sc.group(3))
                    if rbase_sc and _is_nonstring_rodata_sec(rbase_sc):
                        bias_sc = (
                            (scan_end_addr - roff_sc)
                            if (rtype_sc in _X86_PCREL_RELOC_TYPES and scan_end_addr is not None and scan_end_addr >= roff_sc)
                            else 0
                        )
                        anc_off = (
                            radd_sc
                            if rtype_sc == "R_AARCH64_ADD_ABS_LO12_NC"
                            else (radd_sc + bias_sc)
                        )
                        if anc_off in rodata_code_relocs.get(rbase_sc, {}):
                            jt_anchor_sets.setdefault(rbase_sc, set()).add(anc_off)
    if cur_chunk_hdr is not None:
        func_chunks.append((cur_chunk_hdr[0], cur_chunk_hdr[1], cur_chunk_hdr[2], cur_chunk_lines))

    all_jt_anchors_by_sec: Dict[str, List[int]] = {
        sec_k: sorted(offs_k) for sec_k, offs_k in jt_anchor_sets.items()
    }

    ProvSnap = Tuple[
        Dict[str, Tuple[str, int]],
        Dict[str, Tuple[str, int]],
        Dict[str, str],
        Dict[str, str],
        Dict[int, Tuple[str, int]],
        Dict[int, Tuple[str, int]],
        Dict[int, str],
        Dict[int, str],
    ]

    def _copy_prov_snap(s: ProvSnap) -> ProvSnap:
        return (
            dict(s[0]),
            dict(s[1]),
            dict(s[2]),
            dict(s[3]),
            dict(s[4]),
            dict(s[5]),
            dict(s[6]),
            dict(s[7]),
        )

    def _meet_prov_snap(a: ProvSnap, b: ProvSnap) -> ProvSnap:
        return (
            {k: v for k, v in a[0].items() if b[0].get(k) == v},
            {k: v for k, v in a[1].items() if b[1].get(k) == v},
            {k: v for k, v in a[2].items() if b[2].get(k) == v},
            {k: v for k, v in a[3].items() if b[3].get(k) == v},
            {k: v for k, v in a[4].items() if b[4].get(k) == v},
            {k: v for k, v in a[5].items() if b[5].get(k) == v},
            {k: v for k, v in a[6].items() if b[6].get(k) == v},
            {k: v for k, v in a[7].items() if b[7].get(k) == v},
        )

    for func_sec, func_lo, hdr_sym_raw, func_lines in func_chunks:
        cur_raw_sym = re.sub(r"\.cold(?:\.\d+)?$", "", hdr_sym_raw.strip())
        cur_node = get_or_create_node(hdr_sym_raw)

        func_insn_addrs: Set[int] = set()
        func_hi = func_lo
        tmp_end_a: Optional[int] = None
        for fln in func_lines:
            im_f = INSN_LINE_RE.match(fln)
            if im_f:
                try:
                    ia_f = int(im_f.group(1), 16)
                except ValueError:
                    continue
                func_insn_addrs.add(ia_f)
                bl_f = sum(max(len(tok) // 2, 1) for tok in im_f.group(2).lower().split())
                tmp_end_a = ia_f + bl_f
                if tmp_end_a > func_hi:
                    func_hi = tmp_end_a
            else:
                mc_f = _CONT_HEX_LINE_RE.match(fln)
                if mc_f and tmp_end_a is not None:
                    try:
                        ca_f = int(mc_f.group(1), 16)
                    except ValueError:
                        ca_f = -1
                    if ca_f == tmp_end_a:
                        tmp_end_a += sum(max(len(tok) // 2, 1) for tok in mc_f.group(2).lower().split())
                        if tmp_end_a > func_hi:
                            func_hi = tmp_end_a

        exp_sz_ent = elf_meta.func_sec_addr_sizes.get((func_sec, func_lo))
        if exp_sz_ent is not None:
            exp_sz, exp_sym_nm = exp_sz_ent
            if not func_insn_addrs or func_hi < func_lo + exp_sz:
                errors.append(
                    f"{tu_name}: Fail-closed: incomplete/truncated `{_OBJDUMP_CMD} -dr` body for ELF FUNC "
                    f"`{exp_sym_nm}` at {func_sec}+{hex(func_lo)} (decoded {len(func_insn_addrs)} insns covering "
                    f"{func_hi - func_lo} B, expected st_size={exp_sz} B)"
                )

        jt_targets_cache: Dict[str, Optional[List[int]]] = {}

        def _resolve_jt_targets_in_func(jt_id: str) -> Optional[List[int]]:
            if jt_id in jt_targets_cache:
                return jt_targets_cache[jt_id]
            parts_jt = jt_id.split(":")
            if len(parts_jt) != 3 or parts_jt[0] != "jt":
                jt_targets_cache[jt_id] = None
                return None
            ro_sec = parts_jt[1]
            try:
                jt_base = int(parts_jt[2])
            except ValueError:
                jt_targets_cache[jt_id] = None
                return None
            sec_rmap = rodata_code_relocs.get(ro_sec)
            if not sec_rmap or jt_base not in sec_rmap:
                jt_targets_cache[jt_id] = None
                return None
            rt0, _, _ = sec_rmap[jt_base]
            stride = 4 if rt0 in ("R_X86_64_PC32", "R_AARCH64_PREL32", "R_X86_64_32S") else 8
            anchors = all_jt_anchors_by_sec.get(ro_sec, ())
            next_anc: Optional[int] = None
            for anc in anchors:
                if anc > jt_base:
                    next_anc = anc
                    break
            targets: List[int] = []
            k_idx = 0
            while True:
                roff = jt_base + k_idx * stride
                if k_idx > 0 and next_anc is not None and roff >= next_anc:
                    break
                entry = sec_rmap.get(roff)
                if entry is None:
                    break
                rt_e, tsec_e, radd_e = entry
                if tsec_e != func_sec:
                    # A code relocation pointing to a different section before `next_anc` means this `.rodata`
                    # table is NOT a pure intra-function switch table (e.g. function-pointer table): fail closed!
                    jt_targets_cache[jt_id] = None
                    return None
                case_a = radd_e - (roff - jt_base) if rt_e in ("R_X86_64_PC32", "R_AARCH64_PREL32") else radd_e
                if not (func_lo <= case_a < func_hi) or case_a not in func_insn_addrs:
                    # Entry targets outside `[func_lo, func_hi)` before `next_anc`: fail closed!
                    jt_targets_cache[jt_id] = None
                    return None
                if case_a not in targets:
                    targets.append(case_a)
                k_idx += 1
            res_tgts = targets if targets else None
            jt_targets_cache[jt_id] = res_tgts
            return res_tgts

        # Monotone intra-procedural CFG fixed-point state over reachable basic-block entry labels:
        branch_prov_snaps: Dict[int, ProvSnap] = {}
        untargeted_switch_snap: Optional[ProvSnap] = None

        reg_table_base: Dict[str, Tuple[str, int]] = {}
        reg_slot_prov: Dict[str, Tuple[str, int]] = {}
        reg_fn_sym: Dict[str, str] = {}
        rodata_jt_base_regs: Dict[str, str] = {}
        rsp_slot_prov: Dict[int, Tuple[str, int]] = {}
        rbp_slot_prov: Dict[int, Tuple[str, int]] = {}
        rsp_jt_slots: Dict[int, str] = {}
        rbp_jt_slots: Dict[int, str] = {}

        arm_adrp_rodata: Set[str] = set()
        arm_adrp_kt: Dict[str, Tuple[str, int]] = {}
        arm_adrp_fn: Dict[str, Tuple[str, int]] = {}
        rodata_jt_off_regs: Dict[str, str] = {}
        arm_pc_anchor_regs: Set[str] = set()
        proven_switch_target_jt: Dict[str, str] = {}

        def _snap_now() -> ProvSnap:
            return (
                dict(reg_table_base),
                dict(reg_slot_prov),
                dict(reg_fn_sym),
                dict(rodata_jt_base_regs),
                dict(rsp_slot_prov),
                dict(rbp_slot_prov),
                dict(rsp_jt_slots),
                dict(rbp_jt_slots),
            )

        def _load_snap(s: ProvSnap) -> None:
            nonlocal reg_table_base, reg_slot_prov, reg_fn_sym, rodata_jt_base_regs
            nonlocal rsp_slot_prov, rbp_slot_prov, rsp_jt_slots, rbp_jt_slots
            reg_table_base = dict(s[0])
            reg_slot_prov = dict(s[1])
            reg_fn_sym = dict(s[2])
            rodata_jt_base_regs = dict(s[3])
            rsp_slot_prov = dict(s[4])
            rbp_slot_prov = dict(s[5])
            rsp_jt_slots = dict(s[6])
            rbp_jt_slots = dict(s[7])

        def _clear_transient_prov() -> None:
            arm_adrp_rodata.clear()
            arm_adrp_kt.clear()
            arm_adrp_fn.clear()
            rodata_jt_off_regs.clear()
            arm_pc_anchor_regs.clear()
            proven_switch_target_jt.clear()

        def _clear_all_prov() -> None:
            reg_table_base.clear()
            reg_slot_prov.clear()
            reg_fn_sym.clear()
            rodata_jt_base_regs.clear()
            rsp_slot_prov.clear()
            rbp_slot_prov.clear()
            rsp_jt_slots.clear()
            rbp_jt_slots.clear()
            _clear_transient_prov()

        def _clobber_reg(r_raw: str) -> None:
            r = _canon_reg64(r_raw)
            reg_table_base.pop(r, None)
            reg_slot_prov.pop(r, None)
            reg_fn_sym.pop(r, None)
            arm_adrp_rodata.discard(r)
            arm_adrp_kt.pop(r, None)
            arm_adrp_fn.pop(r, None)
            rodata_jt_base_regs.pop(r, None)
            rodata_jt_off_regs.pop(r, None)
            arm_pc_anchor_regs.discard(r)
            proven_switch_target_jt.pop(r, None)

        def _invalidate_after_call() -> None:
            for r_volatile in (
                "rax", "rcx", "rdx", "rsi", "rdi",
                "r8", "r9", "r10", "r11",
                *(f"xmm{i}" for i in range(32)),
                *(f"x{i}" for i in range(19)),
            ):
                _clobber_reg(r_volatile)

        def _record_edge(target_a: int) -> None:
            if not (func_lo <= target_a < func_hi) or target_a not in func_insn_addrs:
                return
            cur_s = _snap_now()
            if target_a not in branch_prov_snaps:
                branch_prov_snaps[target_a] = cur_s
            else:
                branch_prov_snaps[target_a] = _meet_prov_snap(branch_prov_snaps[target_a], cur_s)

        MAX_CFG_PASSES = 32
        p_direct_callees: Set[str] = set()
        p_non_tail_callees: Set[str] = set()
        p_addr_taken_syms: Set[str] = set()
        p_addr_taken_counts: Dict[str, int] = {}
        p_indirect_sites: List[IndirectSite] = []
        p_errors: List[str] = []
        converged = False

        for cfg_pass in range(MAX_CFG_PASSES):
            prev_snaps_copy = {a_k: _copy_prov_snap(st_k) for a_k, st_k in branch_prov_snaps.items()}
            prev_untargeted_copy = (
                _copy_prov_snap(untargeted_switch_snap) if untargeted_switch_snap is not None else None
            )

            p_direct_callees = set()
            p_non_tail_callees = set()
            p_addr_taken_syms = set()
            p_addr_taken_counts = {}
            p_indirect_sites = []
            p_errors = []
            saw_any_indirect_insn = False

            _clear_all_prov()
            reachable = True
            prev_uncond_xfer = False
            prev_xfer_was_ret = False
            last_insn_was_call = False
            last_insn_was_tail_jmp = False
            last_insn_was_branch = False
            last_insn_end_addr: Optional[int] = None
            last_mnem = ""
            last_x86_rip_dst: Optional[str] = None
            last_arm_adrp_dst: Optional[str] = None
            last_arm_add_regs: Optional[Tuple[str, str]] = None
            last_arm_ldr_got: Optional[Tuple[str, Optional[Tuple[str, int]], Optional[Tuple[str, int]]]] = None
            last_scaled_ind_jmp_idx: Optional[int] = None
            last_rip_got_call_site_idx: Optional[int] = None

            def _record_indirect_site_pass(
                addr_site: int,
                mnem_site: str,
                op_str: str,
                is_arm_reg: bool = False,
            ) -> int:
                s_op = op_str.strip()
                prov_slot: Optional[Tuple[str, int]] = None
                prov_sym: Optional[str] = None
                if reachable:
                    if is_arm_reg:
                        reg_nm = _arm_reg64(s_op)
                        if reg_nm in reg_fn_sym:
                            prov_sym = reg_fn_sym[reg_nm]
                        elif reg_nm in reg_slot_prov:
                            prov_slot = reg_slot_prov[reg_nm]
                    else:
                        m_mem = _X86_MEM_SLOT_RE.match(s_op)
                        if m_mem:
                            base_r = _canon_reg64(m_mem.group(2))
                            disp_v = int(m_mem.group(1), 0) if m_mem.group(1) else 0
                            if base_r == "rsp":
                                prov_slot = rsp_slot_prov.get(disp_v)
                            elif base_r == "rbp" and disp_v < 0:
                                prov_slot = rbp_slot_prov.get(disp_v)
                            elif base_r in reg_table_base:
                                t_key, b_off = reg_table_base[base_r]
                                if b_off + disp_v >= 0:
                                    prov_slot = (t_key, b_off + disp_v)
                        else:
                            m_reg = _X86_REG_IND_RE.match(s_op)
                            if m_reg:
                                rn = _canon_reg64(m_reg.group(1))
                                if rn in reg_fn_sym:
                                    prov_sym = reg_fn_sym[rn]
                                elif rn in reg_slot_prov:
                                    prov_slot = reg_slot_prov[rn]
                p_indirect_sites.append(
                    IndirectSite(
                        addr=addr_site,
                        mnemonic=mnem_site,
                        operand=s_op,
                        proven_table_slot=prov_slot,
                        proven_sym=prov_sym,
                    )
                )
                return len(p_indirect_sites) - 1

            for line in func_lines:
                mc_cont = _CONT_HEX_LINE_RE.match(line)
                if mc_cont and last_insn_end_addr is not None:
                    try:
                        ca_c = int(mc_cont.group(1), 16)
                    except ValueError:
                        ca_c = -1
                    if ca_c == last_insn_end_addr:
                        last_insn_end_addr += sum(max(len(tok) // 2, 1) for tok in mc_cont.group(2).lower().split())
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
                    pc_bias = 0
                    if (
                        rtype in _X86_PCREL_RELOC_TYPES
                        and last_insn_end_addr is not None
                        and last_insn_end_addr >= reloc_off
                    ):
                        pc_bias = last_insn_end_addr - reloc_off
                    actual_add = radd + pc_bias

                    if rbase.startswith("."):
                        if _is_nonstring_rodata_sec(rbase):
                            jt_id_cur = f"jt:{rbase}:{actual_add}"
                            if reachable and last_mnem in ("lea", "leaq") and last_x86_rip_dst is not None:
                                rodata_jt_base_regs[last_x86_rip_dst] = jt_id_cur
                            elif reachable and last_mnem == "adrp" and last_arm_adrp_dst is not None:
                                arm_adrp_rodata.add(last_arm_adrp_dst)
                            elif (
                                reachable
                                and last_mnem == "add"
                                and last_arm_add_regs is not None
                                and rtype == "R_AARCH64_ADD_ABS_LO12_NC"
                                and last_arm_add_regs[1] in arm_adrp_rodata
                            ):
                                rodata_jt_base_regs[last_arm_add_regs[0]] = f"jt:{rbase}:{radd}"
                            elif (
                                last_scaled_ind_jmp_idx is not None
                                and last_scaled_ind_jmp_idx < len(p_indirect_sites)
                            ):
                                jt_tgts_s = _resolve_jt_targets_in_func(jt_id_cur) if reachable else None
                                if jt_tgts_s:
                                    p_indirect_sites.pop(last_scaled_ind_jmp_idx)
                                    for case_as in jt_tgts_s:
                                        _record_edge(case_as)
                                last_scaled_ind_jmp_idx = None
                            continue
                        if rbase == ".text" or rbase.startswith(".text."):
                            target_addr = actual_add
                            resolved_sym, is_cold_split = _resolve_section_offset_sym(elf_meta, rbase, target_addr)
                            if is_cold_split:
                                continue
                            if resolved_sym is None:
                                p_errors.append(
                                    f"{tu_name}: Fail-closed: unresolved section-relative code target "
                                    f"{rbase}+{hex(target_addr)} in `{cur_node.demangled}` (raw `{rm.group(3).strip()}`)"
                                )
                                continue
                            rval = resolved_sym
                        elif rbase.startswith((".rodata", ".data.rel.ro")) and actual_add >= 0:
                            if reachable:
                                for lo_k, hi_k, _, obj_sym_k in elf_meta.kt_kind_ranges.get(rbase, ()):
                                    if obj_sym_k in elf_meta.kt_obj_syms and lo_k <= actual_add < hi_k:
                                        rel_off_k = actual_add - lo_k
                                        t_key_k = f"obj:{tu_name}::{obj_sym_k}"
                                        if last_mnem in ("lea", "leaq") and last_x86_rip_dst is not None:
                                            reg_table_base[last_x86_rip_dst] = (t_key_k, rel_off_k)
                                        elif last_mnem in ("mov", "movq") and last_x86_rip_dst is not None:
                                            reg_slot_prov[last_x86_rip_dst] = (t_key_k, rel_off_k)
                                        elif (
                                            last_rip_got_call_site_idx is not None
                                            and last_rip_got_call_site_idx < len(p_indirect_sites)
                                        ):
                                            p_indirect_sites[last_rip_got_call_site_idx].proven_table_slot = (
                                                t_key_k,
                                                rel_off_k,
                                            )
                                        break
                            continue
                        else:
                            continue
                    else:
                        rval = rbase

                    if rval in elf_meta.kt_obj_syms:
                        if reachable:
                            t_obj_key = f"obj:{tu_name}::{rval}"
                            if last_mnem in ("lea", "leaq") and last_x86_rip_dst is not None and actual_add >= 0:
                                reg_table_base[last_x86_rip_dst] = (t_obj_key, actual_add)
                            elif (
                                last_mnem in ("mov", "movq")
                                and last_x86_rip_dst is not None
                                and rtype in ("R_X86_64_GOTPCREL", "R_X86_64_GOTPCRELX", "R_X86_64_REX_GOTPCRELX")
                            ):
                                reg_table_base[last_x86_rip_dst] = (t_obj_key, 0)
                            elif (
                                last_mnem in ("mov", "movq")
                                and last_x86_rip_dst is not None
                                and rtype == "R_X86_64_PC32"
                                and actual_add >= 0
                            ):
                                reg_slot_prov[last_x86_rip_dst] = (t_obj_key, actual_add)
                            elif (
                                last_rip_got_call_site_idx is not None
                                and last_rip_got_call_site_idx < len(p_indirect_sites)
                                and rtype == "R_X86_64_PC32"
                                and actual_add >= 0
                            ):
                                p_indirect_sites[last_rip_got_call_site_idx].proven_table_slot = (
                                    t_obj_key,
                                    actual_add,
                                )
                            elif last_mnem == "adrp" and last_arm_adrp_dst is not None:
                                arm_adrp_kt[last_arm_adrp_dst] = (rval, radd)
                            elif (
                                last_mnem == "add"
                                and last_arm_add_regs is not None
                                and rtype == "R_AARCH64_ADD_ABS_LO12_NC"
                                and last_arm_add_regs[1] in arm_adrp_kt
                                and arm_adrp_kt[last_arm_add_regs[1]][0] == rval
                                and radd >= 0
                            ):
                                reg_table_base[last_arm_add_regs[0]] = (t_obj_key, radd)
                            elif (
                                last_mnem == "ldr"
                                and last_arm_ldr_got is not None
                                and rtype == "R_AARCH64_LD64_GOT_LO12_NC"
                                and last_arm_ldr_got[1] is not None
                                and last_arm_ldr_got[1][0] == rval
                            ):
                                reg_table_base[last_arm_ldr_got[0]] = (t_obj_key, 0)
                        continue

                    if any(
                        rval.startswith(exc)
                        for exc in ("__stack_chk_fail", "__cxa_", "_Unwind_", "abort", "std::terminate", "std::__throw_")
                    ):
                        continue

                    if (
                        last_rip_got_call_site_idx is not None
                        and last_rip_got_call_site_idx < len(p_indirect_sites)
                        and rtype in ("R_X86_64_GOTPCREL", "R_X86_64_GOTPCRELX", "R_X86_64_REX_GOTPCRELX")
                    ):
                        p_indirect_sites.pop(last_rip_got_call_site_idx)
                        last_rip_got_call_site_idx = None
                        is_self_tail_g = last_insn_was_tail_jmp and (
                            rval == cur_raw_sym or rval in cur_node.raw_aliases or rval == cur_node.demangled
                        )
                        if not is_self_tail_g:
                            p_direct_callees.add(rval)
                            if not last_insn_was_tail_jmp:
                                p_non_tail_callees.add(rval)
                        continue

                    if reachable:
                        if (
                            last_mnem in ("mov", "movq")
                            and last_x86_rip_dst is not None
                            and rtype in ("R_X86_64_GOTPCREL", "R_X86_64_GOTPCRELX", "R_X86_64_REX_GOTPCRELX")
                        ):
                            reg_fn_sym[last_x86_rip_dst] = rval
                        elif last_mnem in ("lea", "leaq") and last_x86_rip_dst is not None and actual_add == 0:
                            reg_fn_sym[last_x86_rip_dst] = rval
                        elif last_mnem == "adrp" and last_arm_adrp_dst is not None:
                            arm_adrp_fn[last_arm_adrp_dst] = (rval, radd)
                        elif (
                            last_mnem == "add"
                            and last_arm_add_regs is not None
                            and rtype == "R_AARCH64_ADD_ABS_LO12_NC"
                            and last_arm_add_regs[1] in arm_adrp_fn
                            and arm_adrp_fn[last_arm_add_regs[1]][0] == rval
                            and radd == 0
                        ):
                            reg_fn_sym[last_arm_add_regs[0]] = rval
                        elif (
                            last_mnem == "ldr"
                            and last_arm_ldr_got is not None
                            and rtype == "R_AARCH64_LD64_GOT_LO12_NC"
                            and last_arm_ldr_got[2] is not None
                            and last_arm_ldr_got[2][0] == rval
                            and radd == 0
                        ):
                            reg_fn_sym[last_arm_ldr_got[0]] = rval

                    if rtype in ("R_X86_64_PLT32", "R_X86_64_PC32", "R_AARCH64_CALL26", "R_AARCH64_JUMP26"):
                        if last_insn_was_call:
                            is_self_tail = last_insn_was_tail_jmp and (
                                rval == cur_raw_sym or rval in cur_node.raw_aliases or rval == cur_node.demangled
                            )
                            if not is_self_tail:
                                p_direct_callees.add(rval)
                                if not last_insn_was_tail_jmp:
                                    p_non_tail_callees.add(rval)
                        elif not last_insn_was_branch:
                            p_addr_taken_syms.add(rval)
                            p_addr_taken_counts[rval] = p_addr_taken_counts.get(rval, 0) + 1
                    else:
                        p_addr_taken_syms.add(rval)
                        if not (last_mnem == "adrp" and rtype.startswith("R_AARCH64_ADR_")):
                            p_addr_taken_counts[rval] = p_addr_taken_counts.get(rval, 0) + 1
                    continue

                im = INSN_LINE_RE.match(line)
                if im:
                    try:
                        insn_addr = int(im.group(1), 16)
                    except ValueError:
                        insn_addr = 0
                    raw_hex_tokens = im.group(2).lower().split()
                    raw_hex = " ".join(raw_hex_tokens)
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
                    while (mnem in _X86_INSN_PREFIXES or mnem.startswith("rex.")) and ops:
                        p_split = ops.split(None, 1)
                        mnem = p_split[0].lower()
                        ops = p_split[1].strip() if len(p_split) > 1 else ""
                    ops_raw = ops
                    if "%" in ops or ops.startswith("*") or mnem in (
                        "call", "callq", "jmp", "jmpq", "lea", "leaq", "movslq", "movsxd", "movq", "addq"
                    ):
                        ops = ops.split("#", 1)[0].strip()

                    is_pure_nop = mnem in ("nop", "nopl", "nopw", "fnop", "endbr64", "endbr32") or (
                        mnem in ("xchg", "xchgw") and ops.replace(" ", "") in ("%ax,%ax", "%eax,%eax")
                    )
                    if insn_addr in branch_prov_snaps:
                        if prev_uncond_xfer or not reachable:
                            _load_snap(branch_prov_snaps[insn_addr])
                            reachable = True
                        else:
                            _load_snap(_meet_prov_snap(_snap_now(), branch_prov_snaps[insn_addr]))
                        _clear_transient_prov()
                        prev_uncond_xfer = False
                        prev_xfer_was_ret = False
                    elif prev_uncond_xfer:
                        if is_pure_nop:
                            # Alignment NOP padding after `jmp`/`ret` must not clear `prev_uncond_xfer`.
                            last_insn_was_call = False
                            last_insn_was_tail_jmp = False
                            last_insn_was_branch = False
                            continue
                        _clear_all_prov()
                        if not prev_xfer_was_ret and untargeted_switch_snap is not None:
                            _load_snap(untargeted_switch_snap)
                            reachable = True
                        else:
                            reachable = False
                        prev_uncond_xfer = False
                        prev_xfer_was_ret = False
                    elif not reachable:
                        _clear_all_prov()

                    last_mnem = mnem
                    last_x86_rip_dst = None
                    last_arm_adrp_dst = None
                    last_arm_add_regs = None
                    last_arm_ldr_got = None
                    last_scaled_ind_jmp_idx = None
                    last_rip_got_call_site_idx = None

                    is_call_or_tail = False
                    is_tail_jmp = False
                    is_branch = False
                    if mnem in ("call", "callq", "bl"):
                        is_call_or_tail = True
                        if ops.startswith("*"):
                            saw_any_indirect_insn = True
                            c_idx = _record_indirect_site_pass(insn_addr, mnem, ops, is_arm_reg=False)
                            if re.match(r"^\*(-?(?:0x[0-9a-fA-F]+|\d+))?\(%rip\)$", ops.strip()):
                                last_rip_got_call_site_idx = c_idx
                        elif mnem == "bl" and not DIRECT_TARGET_RE.match(ops):
                            saw_any_indirect_insn = True
                            _record_indirect_site_pass(insn_addr, mnem, ops, is_arm_reg=True)
                        else:
                            tm = None if is_unreloc_placeholder else DIRECT_TARGET_RE.match(ops)
                            if tm:
                                tgt = clean_reloc_symbol(tm.group(1))
                                if tgt:
                                    p_direct_callees.add(tgt)
                                    p_non_tail_callees.add(tgt)
                        if reachable:
                            _invalidate_after_call()
                    elif mnem in ("blr",):
                        is_call_or_tail = True
                        saw_any_indirect_insn = True
                        _record_indirect_site_pass(insn_addr, mnem, ops, is_arm_reg=True)
                        if reachable:
                            _invalidate_after_call()
                    elif mnem in ("jmp", "jmpq", "b", "br"):
                        is_call_or_tail = True
                        is_tail_jmp = True
                        prev_uncond_xfer = True
                        prev_xfer_was_ret = False
                        if mnem == "br":
                            saw_any_indirect_insn = True
                            r_br = _arm_reg64(ops)
                            sw_jt_arm = proven_switch_target_jt.get(r_br) if reachable else None
                            if sw_jt_arm is not None:
                                jt_tgts_a = _resolve_jt_targets_in_func(sw_jt_arm)
                                if jt_tgts_a:
                                    for case_aa in jt_tgts_a:
                                        _record_edge(case_aa)
                                else:
                                    cur_sa = _snap_now()
                                    untargeted_switch_snap = (
                                        cur_sa
                                        if untargeted_switch_snap is None
                                        else _meet_prov_snap(untargeted_switch_snap, cur_sa)
                                    )
                            else:
                                _record_indirect_site_pass(insn_addr, mnem, ops, is_arm_reg=True)
                        elif ops.startswith("*"):
                            saw_any_indirect_insn = True
                            m_jr = _X86_REG_IND_RE.match(ops.strip())
                            jr_reg = _canon_reg64(m_jr.group(1)) if m_jr is not None else ""
                            sw_jt_x86 = proven_switch_target_jt.get(jr_reg) if (reachable and jr_reg) else None
                            if sw_jt_x86 is not None:
                                jt_tgts_x = _resolve_jt_targets_in_func(sw_jt_x86)
                                if jt_tgts_x:
                                    for case_ax in jt_tgts_x:
                                        _record_edge(case_ax)
                                else:
                                    cur_sx = _snap_now()
                                    untargeted_switch_snap = (
                                        cur_sx
                                        if untargeted_switch_snap is None
                                        else _meet_prov_snap(untargeted_switch_snap, cur_sx)
                                    )
                            else:
                                site_idx = _record_indirect_site_pass(insn_addr, mnem, ops, is_arm_reg=False)
                                if _X86_SCALED_MEM_JMP_RE.match(ops.strip()):
                                    last_scaled_ind_jmp_idx = site_idx
                                elif re.match(r"^\*(-?(?:0x[0-9a-fA-F]+|\d+))?\(%rip\)$", ops.strip()):
                                    last_rip_got_call_site_idx = site_idx
                        else:
                            m_loc_j = re.match(r"^([0-9a-fA-F]+)\s+<", ops)
                            if m_loc_j and not is_unreloc_placeholder and reachable:
                                _record_edge(int(m_loc_j.group(1), 16))
                            tm = None if is_unreloc_placeholder else DIRECT_TARGET_RE.match(ops)
                            if tm:
                                tgt = clean_reloc_symbol(tm.group(1))
                                if (
                                    tgt
                                    and tgt != cur_raw_sym
                                    and tgt not in cur_node.raw_aliases
                                    and tgt != cur_node.demangled
                                ):
                                    p_direct_callees.add(tgt)
                    elif mnem in ("ret", "retq"):
                        prev_uncond_xfer = True
                        prev_xfer_was_ret = True
                    elif mnem.startswith("j") or mnem.startswith("b.") or mnem in ("cbz", "cbnz", "tbz", "tbnz"):
                        is_branch = True
                        m_loc_b = re.search(r"(?:^|,\s*)([0-9a-fA-F]+)\s+<", ops)
                        if m_loc_b and not is_unreloc_placeholder and reachable:
                            _record_edge(int(m_loc_b.group(1), 16))
                    else:
                        if reachable:
                            if mnem in ("lea", "leaq"):
                                m_rip_l = _X86_RIP_DST_RE.match(ops)
                                if m_rip_l:
                                    r_raw_l = m_rip_l.group(2).lower()
                                    d_r = _canon_reg64(r_raw_l)
                                    _clobber_reg(d_r)
                                    if r_raw_l == d_r:
                                        last_x86_rip_dst = d_r
                                else:
                                    m_lea_jt = re.match(
                                        r"^\(%([a-z0-9]+),\s*%([a-z0-9]+)(?:,\s*1)?\),\s*%([a-z0-9]+)$", ops
                                    )
                                    m_lea_disp = _X86_MOV_LOAD_RE.match(ops)
                                    if m_lea_jt:
                                        r1_raw, r2_raw, rd_raw = (
                                            m_lea_jt.group(1).lower(),
                                            m_lea_jt.group(2).lower(),
                                            m_lea_jt.group(3).lower(),
                                        )
                                        r1, r2, rd = _canon_reg64(r1_raw), _canon_reg64(r2_raw), _canon_reg64(rd_raw)
                                        sw_jt_l: Optional[str] = None
                                        if r1_raw == r1 and r2_raw == r2 and rd_raw == rd:
                                            if (
                                                r1 in rodata_jt_base_regs
                                                and rodata_jt_off_regs.get(r2) == rodata_jt_base_regs[r1]
                                            ):
                                                sw_jt_l = rodata_jt_base_regs[r1]
                                            elif (
                                                r2 in rodata_jt_base_regs
                                                and rodata_jt_off_regs.get(r1) == rodata_jt_base_regs[r2]
                                            ):
                                                sw_jt_l = rodata_jt_base_regs[r2]
                                        _clobber_reg(rd)
                                        if sw_jt_l is not None:
                                            proven_switch_target_jt[rd] = sw_jt_l
                                    elif m_lea_disp:
                                        disp_l = int(m_lea_disp.group(1), 0) if m_lea_disp.group(1) else 0
                                        br_raw, dr_raw = m_lea_disp.group(2).lower(), m_lea_disp.group(3).lower()
                                        br_l, dr_l = _canon_reg64(br_raw), _canon_reg64(dr_raw)
                                        prev_tb = reg_table_base.get(br_l) if (br_raw == br_l and dr_raw == dr_l) else None
                                        _clobber_reg(dr_l)
                                        if prev_tb is not None and prev_tb[1] + disp_l >= 0:
                                            reg_table_base[dr_l] = (prev_tb[0], prev_tb[1] + disp_l)
                                    elif "," in ops:
                                        _clobber_reg(ops.rsplit(",", 1)[-1].strip())
                            elif mnem in ("movslq", "movsxd"):
                                m_jtl = _X86_JT_LOAD_RE.match(ops)
                                if m_jtl:
                                    b_raw, d_raw = m_jtl.group(2).lower(), m_jtl.group(3).lower()
                                    b_jt, d_jt = _canon_reg64(b_raw), _canon_reg64(d_raw)
                                    jt_id_b = rodata_jt_base_regs.get(b_jt) if (b_raw == b_jt and d_raw == d_jt) else None
                                    _clobber_reg(d_jt)
                                    if jt_id_b is not None:
                                        rodata_jt_off_regs[d_jt] = jt_id_b
                                elif "," in ops:
                                    _clobber_reg(ops.rsplit(",", 1)[-1].strip())
                            elif mnem in ("add", "addq"):
                                if "%" in ops and "," in ops:
                                    m_add_rr = _X86_MOV_REG_RE.match(ops)
                                    if m_add_rr:
                                        sr_raw, dr_raw = m_add_rr.group(1).lower(), m_add_rr.group(2).lower()
                                        sr_a, dr_a = _canon_reg64(sr_raw), _canon_reg64(dr_raw)
                                        sw_jt_add: Optional[str] = None
                                        if sr_raw == sr_a and dr_raw == dr_a:
                                            if (
                                                sr_a in rodata_jt_base_regs
                                                and rodata_jt_off_regs.get(dr_a) == rodata_jt_base_regs[sr_a]
                                            ):
                                                sw_jt_add = rodata_jt_base_regs[sr_a]
                                            elif (
                                                dr_a in rodata_jt_base_regs
                                                and rodata_jt_off_regs.get(sr_a) == rodata_jt_base_regs[dr_a]
                                            ):
                                                sw_jt_add = rodata_jt_base_regs[dr_a]
                                        _clobber_reg(dr_a)
                                        if sw_jt_add is not None:
                                            proven_switch_target_jt[dr_a] = sw_jt_add
                                    else:
                                        _clobber_reg(ops.rsplit(",", 1)[-1].strip())
                                else:
                                    a_parts = [p.strip() for p in ops.split(",")]
                                    if len(a_parts) >= 3:
                                        ad_r = _arm_reg64(a_parts[0])
                                        as1_r = _arm_reg64(a_parts[1])
                                        as2_r = _arm_reg64(a_parts[2].split()[0])
                                        if a_parts[2].startswith("#"):
                                            had_ro = as1_r in arm_adrp_rodata
                                            prev_kt = arm_adrp_kt.get(as1_r)
                                            prev_fn = arm_adrp_fn.get(as1_r)
                                            _clobber_reg(ad_r)
                                            if had_ro:
                                                arm_adrp_rodata.add(ad_r)
                                            if prev_kt is not None:
                                                arm_adrp_kt[ad_r] = prev_kt
                                            if prev_fn is not None:
                                                arm_adrp_fn[ad_r] = prev_fn
                                            last_arm_add_regs = (ad_r, as1_r)
                                        else:
                                            sw_arm_jt: Optional[str] = None
                                            if as1_r in arm_pc_anchor_regs and as2_r in rodata_jt_off_regs:
                                                sw_arm_jt = rodata_jt_off_regs[as2_r]
                                            elif as2_r in arm_pc_anchor_regs and as1_r in rodata_jt_off_regs:
                                                sw_arm_jt = rodata_jt_off_regs[as1_r]
                                            _clobber_reg(ad_r)
                                            if sw_arm_jt is not None:
                                                proven_switch_target_jt[ad_r] = sw_arm_jt
                            elif mnem == "adrp":
                                a_dst = _arm_reg64(ops.split(",", 1)[0])
                                _clobber_reg(a_dst)
                                last_arm_adrp_dst = a_dst
                            elif mnem == "adr":
                                a_dst = _arm_reg64(ops.split(",", 1)[0])
                                _clobber_reg(a_dst)
                                arm_pc_anchor_regs.add(a_dst)
                            elif mnem in ("ldrb", "ldrsb", "ldrh", "ldrsh", "ldrsw"):
                                m_aj = _ARM_JT_IDX_LDR_RE.match(ops.lower())
                                if m_aj:
                                    d_aj = _arm_reg64(m_aj.group(1))
                                    b_aj = _arm_reg64(m_aj.group(2))
                                    jt_id_arm = rodata_jt_base_regs.get(b_aj)
                                    _clobber_reg(d_aj)
                                    if jt_id_arm is not None:
                                        rodata_jt_off_regs[d_aj] = jt_id_arm
                                elif "," in ops:
                                    _clobber_reg(ops.split(",", 1)[0])
                                    m_wb_l = re.search(r"\[(x\d+|sp)[^\]]*\]!", ops.lower()) or re.search(
                                        r"\[(x\d+|sp)\],\s*#", ops.lower()
                                    )
                                    if m_wb_l:
                                        wb_l = _arm_reg64(m_wb_l.group(1))
                                        if wb_l == "sp":
                                            rsp_slot_prov.clear()
                                            rsp_jt_slots.clear()
                                        else:
                                            _clobber_reg(wb_l)
                            elif mnem in ("mov", "movq", "vmovq"):
                                m_rip_m = _X86_RIP_DST_RE.match(ops)
                                m_ld = _X86_MOV_LOAD_RE.match(ops)
                                m_rr = _X86_MOV_REG_RE.match(ops)
                                m_sp = _X86_MOV_SPILL_RE.match(ops)
                                if m_rip_m:
                                    d_raw_m = m_rip_m.group(2).lower()
                                    d_rm = _canon_reg64(d_raw_m)
                                    _clobber_reg(d_rm)
                                    if d_raw_m == d_rm:
                                        last_x86_rip_dst = d_rm
                                elif m_ld:
                                    b_raw_l = m_ld.group(2).lower()
                                    d_raw_l = m_ld.group(3).lower()
                                    b_reg = _canon_reg64(b_raw_l)
                                    d_reg = _canon_reg64(d_raw_l)
                                    disp_ld = int(m_ld.group(1), 0) if m_ld.group(1) else 0
                                    new_sp: Optional[Tuple[str, int]] = None
                                    jt_reload_id: Optional[str] = None
                                    if d_raw_l == d_reg and b_raw_l == b_reg:
                                        if b_reg == "rsp":
                                            new_sp = rsp_slot_prov.get(disp_ld)
                                            jt_reload_id = rsp_jt_slots.get(disp_ld)
                                        elif b_reg == "rbp" and disp_ld < 0:
                                            new_sp = rbp_slot_prov.get(disp_ld)
                                            jt_reload_id = rbp_jt_slots.get(disp_ld)
                                        elif b_reg in reg_table_base:
                                            t_k, b_o = reg_table_base[b_reg]
                                            if b_o + disp_ld >= 0:
                                                new_sp = (t_k, b_o + disp_ld)
                                    _clobber_reg(d_reg)
                                    if new_sp is not None:
                                        reg_slot_prov[d_reg] = new_sp
                                    if jt_reload_id is not None:
                                        rodata_jt_base_regs[d_reg] = jt_reload_id
                                elif m_rr:
                                    s_raw_r, d_raw_r = m_rr.group(1).lower(), m_rr.group(2).lower()
                                    s_reg, d_reg = _canon_reg64(s_raw_r), _canon_reg64(d_raw_r)
                                    is_64_rr = (s_raw_r == s_reg and d_raw_r == d_reg)
                                    if not is_64_rr:
                                        _clobber_reg(d_reg)
                                    elif s_reg != d_reg:
                                        tb_c = reg_table_base.get(s_reg)
                                        sp_c = reg_slot_prov.get(s_reg)
                                        fs_c = reg_fn_sym.get(s_reg)
                                        sw_c = proven_switch_target_jt.get(s_reg)
                                        jb_id = rodata_jt_base_regs.get(s_reg)
                                        _clobber_reg(d_reg)
                                        if tb_c is not None:
                                            reg_table_base[d_reg] = tb_c
                                        if sp_c is not None:
                                            reg_slot_prov[d_reg] = sp_c
                                        if fs_c is not None:
                                            reg_fn_sym[d_reg] = fs_c
                                        if sw_c is not None:
                                            proven_switch_target_jt[d_reg] = sw_c
                                        if jb_id is not None:
                                            rodata_jt_base_regs[d_reg] = jb_id
                                elif m_sp:
                                    s_raw_s = m_sp.group(1).lower()
                                    s_reg = _canon_reg64(s_raw_s)
                                    disp_sp = int(m_sp.group(2), 0) if m_sp.group(2) else 0
                                    sp_base = m_sp.group(3).lower()
                                    is_64_sp = (s_raw_s == s_reg)
                                    if sp_base == "rsp":
                                        if is_64_sp and s_reg in reg_slot_prov:
                                            rsp_slot_prov[disp_sp] = reg_slot_prov[s_reg]
                                        else:
                                            rsp_slot_prov.pop(disp_sp, None)
                                        if is_64_sp and s_reg in rodata_jt_base_regs:
                                            rsp_jt_slots[disp_sp] = rodata_jt_base_regs[s_reg]
                                        else:
                                            rsp_jt_slots.pop(disp_sp, None)
                                    elif disp_sp < 0:
                                        if is_64_sp and s_reg in reg_slot_prov:
                                            rbp_slot_prov[disp_sp] = reg_slot_prov[s_reg]
                                        else:
                                            rbp_slot_prov.pop(disp_sp, None)
                                        if is_64_sp and s_reg in rodata_jt_base_regs:
                                            rbp_jt_slots[disp_sp] = rodata_jt_base_regs[s_reg]
                                        else:
                                            rbp_jt_slots.pop(disp_sp, None)
                                elif "," in ops:
                                    if "%" in ops:
                                        dst_tok = ops.rsplit(",", 1)[-1].strip()
                                        m_rsp_clob = re.match(r"^(-?(?:0x[0-9a-fA-F]+|\d+))?\(%rsp\)$", dst_tok)
                                        if m_rsp_clob:
                                            d_cl = int(m_rsp_clob.group(1), 0) if m_rsp_clob.group(1) else 0
                                            rsp_slot_prov.pop(d_cl, None)
                                            rsp_jt_slots.pop(d_cl, None)
                                        else:
                                            _clobber_reg(dst_tok)
                                    else:
                                        a_toks = [p.strip() for p in ops.split(",")]
                                        if len(a_toks) == 2 and a_toks[0].lower().startswith("x") and a_toks[1].lower().startswith("x"):
                                            ad_m, as_m = _arm_reg64(a_toks[0]), _arm_reg64(a_toks[1])
                                            if ad_m != as_m:
                                                tb_m = reg_table_base.get(as_m)
                                                sp_m = reg_slot_prov.get(as_m)
                                                fs_m = reg_fn_sym.get(as_m)
                                                sw_m = proven_switch_target_jt.get(as_m)
                                                jb_m = rodata_jt_base_regs.get(as_m)
                                                _clobber_reg(ad_m)
                                                if tb_m is not None:
                                                    reg_table_base[ad_m] = tb_m
                                                if sp_m is not None:
                                                    reg_slot_prov[ad_m] = sp_m
                                                if fs_m is not None:
                                                    reg_fn_sym[ad_m] = fs_m
                                                if sw_m is not None:
                                                    proven_switch_target_jt[ad_m] = sw_m
                                                if jb_m is not None:
                                                    rodata_jt_base_regs[ad_m] = jb_m
                                        else:
                                            _clobber_reg(a_toks[0])
                            elif mnem == "ldr":
                                m_al = _ARM_LDR_SLOT_RE.match(ops.lower())
                                if m_al:
                                    d_raw_a = m_al.group(1).lower()
                                    d_reg = _arm_reg64(d_raw_a)
                                    b_reg = _arm_reg64(m_al.group(2))
                                    disp_al = int(m_al.group(3), 0) if m_al.group(3) else 0
                                    is_64_al = d_raw_a.startswith("x")
                                    prev_l_kt = arm_adrp_kt.get(b_reg) if (is_64_al and disp_al == 0) else None
                                    prev_l_fn = arm_adrp_fn.get(b_reg) if (is_64_al and disp_al == 0) else None
                                    new_asp: Optional[Tuple[str, int]] = None
                                    new_ajt: Optional[str] = None
                                    if is_64_al:
                                        if b_reg == "sp":
                                            new_asp = rsp_slot_prov.get(disp_al)
                                            new_ajt = rsp_jt_slots.get(disp_al)
                                        elif b_reg in reg_table_base:
                                            t_k, b_o = reg_table_base[b_reg]
                                            if b_o + disp_al >= 0:
                                                new_asp = (t_k, b_o + disp_al)
                                    _clobber_reg(d_reg)
                                    last_arm_ldr_got = (d_reg, prev_l_kt, prev_l_fn)
                                    if new_asp is not None:
                                        reg_slot_prov[d_reg] = new_asp
                                    if new_ajt is not None:
                                        rodata_jt_base_regs[d_reg] = new_ajt
                                elif "," in ops:
                                    _clobber_reg(ops.split(",", 1)[0])
                            elif mnem in ("ldp", "ldnp", "ldxp", "ldaxp", "ldpsw", "casp", "caspa", "caspl", "caspal"):
                                a_pair = [p.strip() for p in ops.split(",")]
                                if len(a_pair) >= 2:
                                    _clobber_reg(a_pair[0])
                                    _clobber_reg(a_pair[1])
                                m_wb_p = re.search(r"\[(x\d+|sp)[^\]]*\]!", ops.lower()) or re.search(
                                    r"\[(x\d+|sp)\],\s*#", ops.lower()
                                )
                                if m_wb_p:
                                    wb_r = _arm_reg64(m_wb_p.group(1))
                                    if wb_r == "sp":
                                        rsp_slot_prov.clear()
                                        rsp_jt_slots.clear()
                                    else:
                                        _clobber_reg(wb_r)
                            elif mnem in ("stp", "stnp"):
                                m_stp_sp = re.match(
                                    r"^([wx]\d+),\s*([wx]\d+),\s*\[sp(?:,\s*#(-?(?:0x[0-9a-fA-F]+|\d+)))?\](!)?$",
                                    ops.lower(),
                                )
                                if m_stp_sp:
                                    if m_stp_sp.group(4):
                                        rsp_slot_prov.clear()
                                        rsp_jt_slots.clear()
                                    else:
                                        d_stp = int(m_stp_sp.group(3), 0) if m_stp_sp.group(3) else 0
                                        w_stp = 8 if m_stp_sp.group(1).startswith("x") else 4
                                        for off_s in (d_stp, d_stp + w_stp):
                                            rsp_slot_prov.pop(off_s, None)
                                            rsp_jt_slots.pop(off_s, None)
                                elif "[sp]" in ops.lower():
                                    rsp_slot_prov.clear()
                                    rsp_jt_slots.clear()
                                else:
                                    m_wb_s = re.search(r"\[(x\d+)[^\]]*\]!", ops.lower()) or re.search(
                                        r"\[(x\d+)\],\s*#", ops.lower()
                                    )
                                    if m_wb_s:
                                        _clobber_reg(m_wb_s.group(1))
                            elif mnem == "str":
                                m_as = _ARM_STR_SPILL_RE.match(ops.lower())
                                if m_as:
                                    s_raw_a = m_as.group(1).lower()
                                    s_reg = _arm_reg64(s_raw_a)
                                    disp_as = int(m_as.group(2), 0) if m_as.group(2) else 0
                                    is_64_as = s_raw_a.startswith("x")
                                    if is_64_as and s_reg in reg_slot_prov:
                                        rsp_slot_prov[disp_as] = reg_slot_prov[s_reg]
                                    else:
                                        rsp_slot_prov.pop(disp_as, None)
                                    if is_64_as and s_reg in rodata_jt_base_regs:
                                        rsp_jt_slots[disp_as] = rodata_jt_base_regs[s_reg]
                                    else:
                                        rsp_jt_slots.pop(disp_as, None)
                                elif "[sp" in ops.lower():
                                    rsp_slot_prov.clear()
                                    rsp_jt_slots.clear()
                            elif mnem in ("pop", "popq") and ops.startswith("%"):
                                _clobber_reg(ops)
                            elif (
                                mnem.startswith(("inc", "dec", "neg", "not", "bswap", "set"))
                                and ops.startswith("%")
                                and "," not in ops
                            ):
                                _clobber_reg(ops)
                            elif mnem in ("mul", "mulq", "mull", "div", "divq", "divl", "idiv", "idivq", "idivl") and "," not in ops:
                                _clobber_reg("rax")
                                _clobber_reg("rdx")
                            elif mnem in ("cdq", "cqo", "cqto"):
                                _clobber_reg("rdx")
                            elif mnem in ("cltq", "cdqe", "cwtl", "cwde"):
                                _clobber_reg("rax")
                            elif not mnem.startswith(
                                ("test", "cmp", "tst", "ccmp", "cmn", "ucomis", "comis", "ptest", "vptest", "nop", "endbr")
                            ) and "," in ops:
                                if "%" in ops:
                                    dst_tok = ops.rsplit(",", 1)[-1].strip()
                                    m_rsp_clob = re.match(r"^(-?(?:0x[0-9a-fA-F]+|\d+))?\(%rsp\)$", dst_tok)
                                    if m_rsp_clob:
                                        d_cl2 = int(m_rsp_clob.group(1), 0) if m_rsp_clob.group(1) else 0
                                        rsp_slot_prov.pop(d_cl2, None)
                                        rsp_jt_slots.pop(d_cl2, None)
                                    else:
                                        _clobber_reg(dst_tok)
                                else:
                                    a_toks = [p.strip() for p in ops.split(",")]
                                    if mnem == "mov" and len(a_toks) == 2 and a_toks[0].lower().startswith("x") and a_toks[1].lower().startswith("x"):
                                        ad_m, as_m = _arm_reg64(a_toks[0]), _arm_reg64(a_toks[1])
                                        if ad_m != as_m:
                                            tb_m = reg_table_base.get(as_m)
                                            sp_m = reg_slot_prov.get(as_m)
                                            fs_m = reg_fn_sym.get(as_m)
                                            sw_m = proven_switch_target_jt.get(as_m)
                                            jb_m = rodata_jt_base_regs.get(as_m)
                                            _clobber_reg(ad_m)
                                            if tb_m is not None:
                                                reg_table_base[ad_m] = tb_m
                                            if sp_m is not None:
                                                reg_slot_prov[ad_m] = sp_m
                                            if fs_m is not None:
                                                reg_fn_sym[ad_m] = fs_m
                                            if sw_m is not None:
                                                proven_switch_target_jt[ad_m] = sw_m
                                            if jb_m is not None:
                                                rodata_jt_base_regs[ad_m] = jb_m
                                    else:
                                        _clobber_reg(a_toks[0])

                        if not is_unreloc_placeholder and mnem != "adrp":
                            m_rip = re.search(r"(?:#\s*|,\s*)[0-9a-fA-F]+\s+<([^+>]+)>\s*$", ops_raw)
                            if m_rip:
                                ref_sym = clean_reloc_symbol(m_rip.group(1))
                                if ref_sym and ref_sym in sym_to_body:
                                    p_addr_taken_syms.add(ref_sym)
                                    p_addr_taken_counts[ref_sym] = p_addr_taken_counts.get(ref_sym, 0) + 1
                                    if reachable:
                                        if mnem in ("lea", "leaq") and last_x86_rip_dst is not None:
                                            reg_fn_sym[last_x86_rip_dst] = ref_sym
                                        elif mnem == "adr":
                                            reg_fn_sym[_arm_reg64(ops.split(",", 1)[0])] = ref_sym

                    last_insn_was_call = is_call_or_tail
                    last_insn_was_tail_jmp = is_tail_jmp
                    last_insn_was_branch = is_branch

            if not saw_any_indirect_insn:
                converged = True
                break
            if branch_prov_snaps == prev_snaps_copy and untargeted_switch_snap == prev_untargeted_copy:
                converged = True
                break

        if not converged:
            # Fail-closed fallback if a pathological irreducible CFG exceeded MAX_CFG_PASSES:
            # strip any unproven provenance from indirect sites rather than trusting non-converged state.
            for site_nc in p_indirect_sites:
                site_nc.proven_table_slot = None
                site_nc.proven_sym = None

        cur_node.direct_callees.update(p_direct_callees)
        cur_node.non_tail_callees.update(p_non_tail_callees)
        cur_node.addr_taken_syms.update(p_addr_taken_syms)
        for a_k, a_cnt in p_addr_taken_counts.items():
            cur_node.addr_taken_counts[a_k] = cur_node.addr_taken_counts.get(a_k, 0) + a_cnt
        cur_node.indirect_sites.extend(p_indirect_sites)
        errors.extend(p_errors)

    # Stage 2c: Pair K-to-K unmatched groups that share the EXACT SAME uncollapsed const-aware signature
    # (ODR-valid ONLY for local `<lambda>#1..#K` closures inside one function or `.part`/`.constprop`/`.isra`
    # clones of one function — distinct C++ overloads like `helper(int*)` vs `helper(const int*)` have
    # distinct `primary_k` keys and are never grouped together!).
    def _lambda_ord_key(nd_x: FuncNode) -> Tuple[int, int, int]:
        rs_x = node_raw_sym.get(nd_x.node_id, "")
        bi_x = sym_to_body.get(rs_x, ("0", 0, ""))
        sh_i = int(bi_x[0]) if bi_x[0].isdigit() else 0
        m_lo = re.findall(r"\{lambda\([^}]*\)#(\d+)\}", nd_x.demangled)
        l_ord = int(m_lo[-1]) if m_lo else 0
        return (l_ord, sh_i, bi_x[1])

    def _su_loc_key(item: Tuple[int, SuRecord]) -> Tuple[int, int, int]:
        idx_s, rec_s = item
        m_lc = re.search(r":(\d+)(?::(\d+))?$", rec_s.location)
        if m_lc:
            return (int(m_lc.group(1)), int(m_lc.group(2) or 0), idx_s)
        return (0, 0, idx_s)

    unmatched_groups: Dict[str, Tuple[List[str], List[FuncNode]]] = {}
    for nid, nd in nodes.items():
        if nd.su_matched:
            continue
        clean_d = re.sub(r"\s*\[clone [^\]]*\]", "", nd.demangled.replace(" [deleting dtor]", "")).strip()
        eks = [k for k in canonical_name_keys(clean_d, include_stem=False) if not k.startswith("__gcc_clone_")]
        if eks:
            grp = unmatched_groups.get(eks[0])
            if grp is None:
                unmatched_groups[eks[0]] = (eks, [nd])
            else:
                grp[1].append(nd)

    for primary_k, (cand_ks, u_nodes) in unmatched_groups.items():
        for k in cand_ks:
            avail_ex = [item for item in su_exact.get(k, ()) if item[0] not in used_su_indices]
            if len(avail_ex) != len(u_nodes) or not avail_ex:
                continue
            same_fb = len({(r.frame_bytes, r.qualifier) for _, r in avail_ex}) == 1
            same_su_sig = len({su_rec_exact_ks[su_i][0] for su_i, _ in avail_ex if su_rec_exact_ks[su_i]}) <= 1
            if not (same_fb or same_su_sig):
                continue
            is_lam_grp = any("{lambda(" in nd_u.demangled for nd_u in u_nodes)
            u_sorted = sorted(u_nodes, key=_lambda_ord_key)
            su_sorted = sorted(avail_ex, key=_su_loc_key) if is_lam_grp else avail_ex
            if all(
                _is_independently_compatible_su(node_raw_sym.get(nd_u.node_id, ""), nd_u.demangled, rec_u, dem_map)
                for nd_u, (_, rec_u) in zip(u_sorted, su_sorted)
            ):
                for nd_u, (su_i, rec_u) in zip(u_sorted, su_sorted):
                    rs_u = node_raw_sym.get(nd_u.node_id, "")
                    bi_u = sym_to_body.get(rs_u)
                    bk_u = (bi_u[0], bi_u[1]) if bi_u is not None else None
                    _bind_node(nd_u, su_i, rec_u, bk_u)
                break

    # Stage 3: Preserve all verified Stage-1/Stage-2/2c bindings unconditionally.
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
                    if all_compat and len(unmatched_b) > 1:
                        for idx_i, b_i in enumerate(unmatched_b):
                            rec_i = cand_slice[idx_i][1]
                            nd_i = text_bodies[b_i][2][0]
                            for idx_j, (_, rec_j) in enumerate(cand_slice):
                                if idx_i == idx_j:
                                    continue
                                if (rec_i.frame_bytes, rec_i.qualifier) != (rec_j.frame_bytes, rec_j.qualifier):
                                    if _is_independently_compatible_su(
                                        node_raw_sym.get(nd_i.node_id, ""), nd_i.demangled, rec_j, dem_map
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

    # Stage 2b: Bind remaining unmatched nodes ONLY via same-body ELF aliases or a unique unconsumed
    # signature-compatible `.su` record (zero reuse of consumed records across distinct bodies!).
    still_unmatched = [nd for nd in nodes.values() if not nd.su_matched]
    for nd in still_unmatched:
        if nd.su_matched:
            continue
        rsym = node_raw_sym.get(nd.node_id, "")
        binfo = sym_to_body.get(rsym)
        bkey_2b: Optional[Tuple[str, int]] = (binfo[0], binfo[1]) if binfo is not None else None
        if bkey_2b is not None and bkey_2b in body_su_idx:
            prev_idx, prev_fb, prev_q = body_su_idx[bkey_2b]
            _bind_node(nd, prev_idx, su_records[prev_idx], bkey_2b, prev_fb, prev_q)
            continue
        m_cl = re.search(r"(?:\.(part|constprop|isra|specialized)\.(\d+))+$", rsym)
        c_kind = m_cl.group(1) if m_cl else None
        c_num = m_cl.group(2) if m_cl else None
        clean_dem = re.sub(r"\s*\[clone [^\]]*\]", "", nd.demangled.replace(" [deleting dtor]", "")).strip()
        exact_ks = canonical_name_keys(clean_dem, clone_num=c_num, clone_kind=c_kind, include_stem=False)
        for k in exact_ks:
            hits_e = su_exact.get(k, ())
            avail_e = [
                item
                for item in hits_e
                if item[0] not in used_su_indices
                and _is_independently_compatible_su(rsym, nd.demangled, item[1], dem_map)
            ]
            if len(avail_e) == 1:
                other_compat = any(
                    o_nd.node_id != nd.node_id
                    and not o_nd.su_matched
                    and (
                        bkey_2b is None
                        or sym_to_body.get(node_raw_sym.get(o_nd.node_id, ""), ("", -1, ""))[:2] != bkey_2b
                    )
                    and _is_independently_compatible_su(
                        node_raw_sym.get(o_nd.node_id, ""), o_nd.demangled, avail_e[0][1], dem_map
                    )
                    for o_nd in still_unmatched
                )
                if not other_compat:
                    _bind_node(nd, avail_e[0][0], avail_e[0][1], bkey_2b)
                    break
        if not nd.su_matched and _looks_mangled_itanium(rsym):
            avail_td = [
                (su_i, rec_i)
                for su_i, rec_i in enumerate(su_records)
                if su_i not in used_su_indices and _is_typedef_compatible_cpp_sig(clean_dem, rec_i)
            ]
            if len(avail_td) == 1:
                other_td = any(
                    o_nd.node_id != nd.node_id
                    and not o_nd.su_matched
                    and (
                        bkey_2b is None
                        or sym_to_body.get(node_raw_sym.get(o_nd.node_id, ""), ("", -1, ""))[:2] != bkey_2b
                    )
                    and _is_independently_compatible_su(
                        node_raw_sym.get(o_nd.node_id, ""), o_nd.demangled, avail_td[0][1], dem_map
                    )
                    for o_nd in still_unmatched
                )
                if not other_td:
                    _bind_node(nd, avail_td[0][0], avail_td[0][1], bkey_2b)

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
                        kt_obj_nm: Optional[str] = None
                        for lo, hi, tag_k, obj_sym_k in elf_meta.kt_kind_ranges.get(cur_data_sec, ()):
                            if lo <= roff < hi:
                                kt_tag = tag_k
                                kt_obj_nm = obj_sym_k
                                if roff >= lo:
                                    kt_off = roff - lo
                                break
                        if kt_tag is not None:
                            if kt_off is not None and kt_obj_nm is not None:
                                data_table_refs.add(f"{kt_tag}@{kt_obj_nm}+{kt_off}::{sym}")
                            elif kt_off is not None:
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
    proven_table_slots: Dict[Tuple[str, int], Set[str]] = {}
    known_proven_tables: Set[str] = set()
    codec_virtual_ops: Set[str] = set()
    vtable_dtor_targets: Set[str] = set()
    all_data_table_targets: Set[str] = set()
    intra_tu_table_targets: Dict[str, Set[str]] = {}
    tu_addr_taken_targets: Dict[str, Set[str]] = {}
    all_deleter_targets: Set[str] = set()

    node_consumed_syms: Dict[str, Dict[str, int]] = {}
    for nid_c, nd_c in all_nodes.items():
        c_map: Dict[str, int] = {}
        for st_c in nd_c.indirect_sites:
            if st_c.proven_sym:
                c_map[st_c.proven_sym] = c_map.get(st_c.proven_sym, 0) + 1
        node_consumed_syms[nid_c] = c_map

    for nid_src, nd_src in all_nodes.items():
        cons_src = node_consumed_syms.get(nid_src, {})
        for a_sym in nd_src.addr_taken_syms:
            if nd_src.addr_taken_counts.get(a_sym, 1) <= cons_src.get(a_sym, 0):
                continue
            for a_nid in resolve_sym(nd_src.tu_name, a_sym):
                tu_addr_taken_targets.setdefault(all_nodes[a_nid].tu_name, set()).add(a_nid)
                dem_a = all_nodes[a_nid].demangled
                if any(
                    tok in dem_a
                    for tok in ("::~", "destroy", "delete", "deleter", "release", "free", "clear", "reset", "lambda", "_FUN", "__invoke")
                ):
                    all_deleter_targets.add(a_nid)

    _TAG_DREF_RE = re.compile(
        r"^(__vtable__|__shard_ec_kt__|__r2b32_kt__|__portable_kt__|__data_tbl__)(?:@(?:([^+:]+)\+)?(\d+))?::(.*)$"
    )
    for tu_name, drefs in tu_data_refs.items():
        for raw_sym in drefs:
            tag_prefix = ""
            obj_sym_nm: Optional[str] = None
            slot_off_val: Optional[int] = None
            sym = raw_sym
            m_td = _TAG_DREF_RE.match(raw_sym)
            if m_td:
                tag_prefix = m_td.group(1)
                obj_sym_nm = m_td.group(2)
                slot_off_val = int(m_td.group(3)) if m_td.group(3) is not None else None
                sym = m_td.group(4)
            is_vtable_ref = tag_prefix == "__vtable__"
            if not is_vtable_ref and obj_sym_nm is not None:
                known_proven_tables.add(f"obj:{tu_name}::{obj_sym_nm}")
            for nid in resolve_sym(tu_name, sym):
                dem = all_nodes[nid].demangled
                if not is_vtable_ref and obj_sym_nm is not None and slot_off_val is not None:
                    t_key = f"obj:{tu_name}::{obj_sym_nm}"
                    proven_table_slots.setdefault((t_key, slot_off_val), set()).add(nid)
                if is_vtable_ref and ("::~" in dem or "_M_dispose(" in dem or "_M_destroy(" in dem):
                    vtable_dtor_targets.add(nid)
                    all_deleter_targets.add(nid)
                    all_data_table_targets.add(nid)
                elif not is_vtable_ref:
                    all_data_table_targets.add(nid)
                    is_repair_plan_vt = (
                        (obj_sym_nm is not None and "kRepairVtable" in obj_sym_nm)
                        or "::execute_repair_plan_hook(" in dem
                        or "::clear_repair_plan_hook(" in dem
                    )
                    if all_nodes[nid].tu_name == tu_name and not is_repair_plan_vt:
                        intra_tu_table_targets.setdefault(tu_name, set()).add(nid)
                if tag_prefix == "__shard_ec_kt__":
                    shard_ec_kt_targets.add(nid)
                elif tag_prefix == "__r2b32_kt__":
                    r2b32_kt_targets.add(nid)
                elif tag_prefix == "__portable_kt__":
                    portable_kt_targets.add(nid)
                elif not is_vtable_ref and "regime2b32_kernels" in tu_name:
                    r2b32_kt_targets.add(nid)
                elif not is_vtable_ref and "shard_ec_kernels" in tu_name:
                    shard_ec_kt_targets.add(nid)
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
            ".specialized." not in c
            and ("dispatch_subset_erased" in c or "dispatch_all" in c or "dispatch_subset" in c)
            for c in nd.direct_callees
        )
        if calls_pool_dispatch:
            cons_pool = node_consumed_syms.get(nid, {})
            local_thunks: List[str] = []
            for sym in nd.addr_taken_syms:
                if nd.addr_taken_counts.get(sym, 1) <= cons_pool.get(sym, 0):
                    continue
                for t_nid in resolve_sym(nd.tu_name, sym):
                    if t_nid != nid:
                        worker_tasks.add(t_nid)
                        local_thunks.append(t_nid)
            calls_erased_directly = any(
                ".specialized." not in c and "dispatch_subset_erased" in c for c in nd.direct_callees
            )
            calls_unresolved_wrapper = not calls_erased_directly and not any(
                resolve_sym(nd.tu_name, c)
                for c in nd.direct_callees
                if ".specialized." not in c and ("dispatch_all" in c or "dispatch_subset" in c)
            )
            if not local_thunks and (calls_erased_directly or calls_unresolved_wrapper) and "PinnedThreadPool::" not in dem:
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
    non_tail_direct_graph: Dict[str, Set[str]] = {nid: set() for nid in all_nodes}
    non_tail_adj: Dict[str, Set[str]] = {nid: set() for nid in all_nodes}
    adj: Dict[str, Set[str]] = {nid: set() for nid in all_nodes}
    for caller_nid, relay_id, local_thunks in rank0_relays:
        adj[caller_nid].add(relay_id)
        adj[relay_id].update(local_thunks)
        non_tail_adj[caller_nid].add(relay_id)
        non_tail_adj[relay_id].update(local_thunks)

    def _is_external_runtime_sym(sym_nm: str) -> bool:
        s = sym_nm.split("@", 1)[0].strip()
        if s in {
            "free", "malloc", "calloc", "realloc", "posix_memalign", "aligned_alloc",
            "memcpy", "memmove", "memset", "memcmp", "abort", "sysconf", "syscall",
            "nanosleep", "atexit",
        }:
            return True
        return s.startswith(
            (
                "_Zdl", "_Zda", "_Znw", "_Zna",
                "pthread_", "sched_", "clock_",
                "__cxa_", "__gxx_", "_Unwind_",
                "__tls_get_addr", "__stack_chk_fail",
            )
        )

    def _compute_unproven_candidates(nid_u: str, nd_u: FuncNode) -> Set[str]:
        cands: Set[str] = set()
        cons_u = node_consumed_syms.get(nid_u, {})
        for a_sym in nd_u.addr_taken_syms:
            if nd_u.addr_taken_counts.get(a_sym, 1) <= cons_u.get(a_sym, 0):
                continue
            for a_nid in resolve_sym(nd_u.tu_name, a_sym):
                if a_nid != nid_u:
                    cands.add(a_nid)

        if "IErasureCodec::zero_null_slice_par_noexcept(" in nd_u.demangled:
            cands.update(v for v in all_nodes if "::encode_slice_zero_null(" in all_nodes[v].demangled)
        elif "pu_codec_object_span(" in nd_u.demangled:
            cands.update(v for v in all_nodes if "::object_span(" in all_nodes[v].demangled)
        elif "pu_codec_describe(" in nd_u.demangled:
            cands.update(v for v in all_nodes if "::describe_shard_ec(" in all_nodes[v].demangled)
        elif "pu_codec_symbol_bits(" in nd_u.demangled:
            cands.update(v for v in all_nodes if "::config(" in all_nodes[v].demangled)
        elif "regime2b_tower_lch32" in nd_u.tu_name:
            may_call_s64 = any(s in nd_u.demangled for s in ("encode_s64", "encode_high"))
            may_call_bary = any(
                s in nd_u.demangled
                for s in ("bary", "dual_lagrange", "accum_fewloss", "decode_low", "execute_repair")
            )
            is_lin4_only = "accum_fewloss_lin_precomp(" in nd_u.demangled
            is_gf16sub_only = "accum_fewloss_gf16sub(" in nd_u.demangled
            is_bary14_gen_only = "accum_fewloss_weights_gen<" in nd_u.demangled or "accum_fewloss_weights_gen(" in nd_u.demangled
            is_staged_fft = any(
                s in nd_u.demangled for s in ("exec_staged_step(", "exec_staged_window(", "staged_tile_")
            )
            is_fft_only = is_lin4_only or is_gf16sub_only or is_bary14_gen_only or is_staged_fft or any(
                s in nd_u.demangled for s in ("exec_top_", "ifft_", "fft_", "cropped_ifft_", "formal_deriv_")
            )
            for v in r2b32_kt_targets:
                v_dem = all_nodes[v].demangled
                if is_lin4_only:
                    if "_lin(" in v_dem and "accum_many" not in v_dem and "toom7" not in v_dem:
                        cands.add(v)
                    continue
                if is_gf16sub_only or is_bary14_gen_only:
                    if "bary32_accum_" in v_dem and "accum_many" not in v_dem and "toom7" not in v_dem:
                        cands.add(v)
                    continue
                if is_staged_fft and "gf16_matmul" in v_dem:
                    continue
                if not may_call_s64 and "encode_s64" in v_dem:
                    continue
                if not may_call_bary and ("bary" in v_dem or "toom7" in v_dem):
                    continue
                cands.add(v)
            if (is_lin4_only or is_gf16sub_only or is_bary14_gen_only) and not cands:
                # On ISAs where optional specialized R2b32KernelTable slots (`*_lin` / `bary32_accum_*`)
                # are all `nullptr` (e.g. ARM64), the `if (kt->slot != nullptr) kt->slot(...)` callsite is
                # still emitted before link-time; bound it conservatively by `r2b32_kt_targets` rather than
                # falling through to intra-TU address-taken / repair-hook tables.
                cands.update(v for v in r2b32_kt_targets if v != nid_u)
            if not is_fft_only:
                cands.update(shard_ec_kt_targets)
        elif "portable_codecs" in nd_u.tu_name:
            if "PortableDirectGF256::" in nd_u.demangled or "_pd8(" in nd_u.demangled:
                cands.update(
                    v
                    for v in portable_kt_targets
                    if not any(
                        t in all_nodes[v].demangled
                        for t in ("gf16_", "tower_", "r2b32_", "gf32", "bary", "_r4_", "_r8_", "cantor", "fwht")
                    )
                )
            elif "PortableDirectGF65536::" in nd_u.demangled or "_pd16(" in nd_u.demangled:
                cands.update(
                    v
                    for v in portable_kt_targets
                    if not any(
                        t in all_nodes[v].demangled
                        for t in ("r2b32_", "gf32", "bary", "_r4_", "_r8_", "cantor", "fwht")
                    )
                )
            elif "GF256" in nd_u.demangled:
                cands.update(
                    v
                    for v in portable_kt_targets
                    if not any(t in all_nodes[v].demangled for t in ("gf16_", "tower_", "r2b32_", "gf32", "bary"))
                )
            elif "ifft_rec_sub(" in nd_u.demangled or "fft_rec_sub(" in nd_u.demangled:
                cands.update(
                    v
                    for v in portable_kt_targets
                    if not any(t in all_nodes[v].demangled for t in ("gf16_matmul", "gf8_matmul", "r2b32_", "gf32", "bary"))
                )
            elif "GF65536" in nd_u.demangled or "PortableTowerLCH::" in nd_u.demangled:
                cands.update(
                    v
                    for v in portable_kt_targets
                    if not any(t in all_nodes[v].demangled for t in ("r2b32_", "gf32"))
                )
                if "PortableTowerLCH::" in nd_u.demangled:
                    cands.update(
                        v
                        for v in r2b32_kt_targets
                        if not any(t in all_nodes[v].demangled for t in ("bary", "gf32", "toom7", "s64"))
                    )
            else:
                cands.update(
                    v
                    for v in portable_kt_targets
                    if not any(t in all_nodes[v].demangled for t in ("r2b32_", "gf32"))
                )
                cands.update(
                    v
                    for v in shard_ec_kt_targets
                    if "berlekamp_massey" not in all_nodes[v].demangled
                )
        elif any(
            k in nd_u.tu_name
            for k in (
                "kernels_scalar",
                "kernels_ssse3",
                "kernels_avx2",
                "kernels_avx512",
                "kernels_neon",
                "kernels_sve",
                "regime0_kernels",
                "regime1_kernels",
                "regime2b_kernels",
                "regime2b32_kernels",
                "shard_ec_kernels",
            )
        ):
            cands.update(intra_tu_table_targets.get(nd_u.tu_name, set()))
        elif "shard_ec.cpp" in nd_u.tu_name or "parity_update" in nd_u.tu_name:
            if "parity_update" in nd_u.tu_name or "parity_update::" in nd_u.demangled:
                cands.update(
                    v
                    for v in shard_ec_kt_targets
                    if "berlekamp_massey" not in all_nodes[v].demangled and "_bm_" not in all_nodes[v].demangled
                )
            elif "lch_fft_inplace_specialized" in nd_u.demangled or "lch_ifft_inplace_specialized" in nd_u.demangled:
                cands.update(
                    v
                    for v in shard_ec_kt_targets
                    if not any(
                        t in all_nodes[v].demangled
                        for t in ("berlekamp_massey", "_bm_", "project_dot_")
                    )
                )
            else:
                cands.update(shard_ec_kt_targets)
            cands.update(intra_tu_table_targets.get(nd_u.tu_name, set()))
            if "IErasureCodec" in nd_u.demangled and any(
                p in nd_u.demangled for p in ("path_b_", "path_c_", "slab_lch_")
            ):
                cands.update(v for v in codec_virtual_ops if "::lch_" in all_nodes[v].demangled)
            elif "IErasureCodec" in nd_u.demangled and any(
                p in nd_u.demangled for p in ("replay_syn_slice", "compute_syn_slice", "preflight_syn_slice")
            ):
                if "PinnedThreadPool::" not in nd_u.demangled:
                    cands.update(
                        v
                        for v in codec_virtual_ops
                        if "::encode_slice" in all_nodes[v].demangled
                        or "::zero_null_slice_par_noexcept(" in all_nodes[v].demangled
                    )
            elif "IErasureCodec" in nd_u.demangled or "PuBatchEntryArgs" in nd_u.demangled:
                cands.update(
                    v for v in codec_virtual_ops if "::verify_fused(" not in all_nodes[v].demangled
                )
        elif any(r in nd_u.tu_name for r in ("regime0_direct", "regime1_gf256_lch", "regime2b_tower_lch")):
            cands.update(shard_ec_kt_targets)
            cands.update(intra_tu_table_targets.get(nd_u.tu_name, set()))
        elif "cheetah.cpp" in nd_u.tu_name:
            cands.update(vtable_dtor_targets)
            if "clear_prepared_repair_plan" in nd_u.demangled:
                cands.update(all_deleter_targets)
            elif "query_preflight_wire_pkt" in nd_u.demangled or "preflight_encode_slice" in nd_u.demangled:
                cands.update(
                    v
                    for v in all_nodes
                    if "describe_shard_ec_wire(" in all_nodes[v].demangled
                    or "::encode_slice" in all_nodes[v].demangled
                    or "::zero_null_slice_par_noexcept(" in all_nodes[v].demangled
                )
            elif "encode_plan_small_staged_fallback" in nd_u.demangled:
                cands.update(v for v in codec_virtual_ops if "::encode(" in all_nodes[v].demangled)
            else:
                cands.update(codec_virtual_ops)
                if "cheetah_repair_plan_execute" in nd_u.demangled:
                    cands.update(all_data_table_targets)
                else:
                    cands.update(intra_tu_table_targets.get(nd_u.tu_name, set()))
        else:
            if "clear_prepared_repair_plan" in nd_u.demangled:
                cands.update(all_deleter_targets)
            else:
                cands.update(all_data_table_targets)

        if not cands:
            cands.update(
                t
                for t in (
                    intra_tu_table_targets.get(nd_u.tu_name, set())
                    | tu_addr_taken_targets.get(nd_u.tu_name, set())
                )
                if t != nid_u
            )
        cands.discard(nid_u)
        return cands

    unresolved_indirect_sites: List[Tuple[str, IndirectSite]] = []
    for nid, nd in all_nodes.items():
        if nid.endswith("::[rank0_dispatch]"):
            continue
        for c_sym in nd.direct_callees:
            for c_nid in resolve_sym(nd.tu_name, c_sym):
                direct_graph[nid].add(c_nid)
                adj[nid].add(c_nid)
        for c_sym in nd.non_tail_callees:
            for c_nid in resolve_sym(nd.tu_name, c_sym):
                non_tail_direct_graph[nid].add(c_nid)
                non_tail_adj[nid].add(c_nid)
        if "_FUN" in nd.demangled or "__invoke" in nd.demangled:
            for a_sym in nd.addr_taken_syms:
                for a_nid in resolve_sym(nd.tu_name, a_sym):
                    direct_graph[nid].add(a_nid)
                    non_tail_direct_graph[nid].add(a_nid)
                    non_tail_adj[nid].add(a_nid)
                    adj[nid].add(a_nid)

        if nd.indirect_sites:
            cached_unproven: Optional[Set[str]] = None
            pool_dispatch_site_consumed = False
            for site in nd.indirect_sites:
                is_tail_site = site.mnemonic in ("jmp", "jmpq", "b", "br")
                if (
                    not pool_dispatch_site_consumed
                    and not is_tail_site
                    and site.proven_sym is None
                    and site.proven_table_slot is None
                    and "PinnedThreadPool::worker_loop" in nd.demangled
                ):
                    pool_dispatch_site_consumed = True
                    if worker_tasks:
                        adj[nid].update(worker_tasks)
                        non_tail_adj[nid].update(worker_tasks)
                    else:
                        unresolved_indirect_sites.append((nid, site))
                    continue
                if (
                    not pool_dispatch_site_consumed
                    and not is_tail_site
                    and site.proven_sym is None
                    and site.proven_table_slot is None
                    and "dispatch_subset_erased" in nd.demangled
                    and ".specialized." not in nid
                ):
                    pool_dispatch_site_consumed = True
                    if not worker_tasks:
                        unresolved_indirect_sites.append((nid, site))
                    elif not rank0_relays:
                        adj[nid].update(worker_tasks)
                        non_tail_adj[nid].update(worker_tasks)
                    continue

                if site.proven_sym:
                    sym_hits = [v for v in resolve_sym(nd.tu_name, site.proven_sym) if v != nid]
                    if sym_hits:
                        adj[nid].update(sym_hits)
                        if not is_tail_site:
                            non_tail_adj[nid].update(sym_hits)
                    elif not _is_external_runtime_sym(site.proven_sym):
                        unresolved_indirect_sites.append((nid, site))
                    continue

                if site.proven_table_slot is not None:
                    t_key_s, t_off_s = site.proven_table_slot
                    if t_key_s in known_proven_tables:
                        slot_hits = proven_table_slots.get((t_key_s, t_off_s), set()) - {nid}
                        if slot_hits:
                            adj[nid].update(slot_hits)
                            if not is_tail_site:
                                non_tail_adj[nid].update(slot_hits)
                        else:
                            unresolved_indirect_sites.append((nid, site))
                        continue

                if cached_unproven is None:
                    cached_unproven = _compute_unproven_candidates(nid, nd)
                if cached_unproven:
                    adj[nid].update(cached_unproven)
                    if not is_tail_site:
                        non_tail_adj[nid].update(cached_unproven)
                else:
                    unresolved_indirect_sites.append((nid, site))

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
            non_tail_direct_graph[nid].clear()
            non_tail_adj[nid].clear()
        else:
            adj[nid] -= cold_nodes
            direct_graph[nid] -= cold_nodes
            non_tail_direct_graph[nid] -= cold_nodes
            non_tail_adj[nid] -= cold_nodes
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

    reach_unres_ind = [(u, st) for (u, st) in unresolved_indirect_sites if u in reachable]
    if reach_unres_ind:
        sample_i = ", ".join(
            f"{all_nodes[u].tu_name}::{all_nodes[u].demangled}@{hex(st.addr)}({st.mnemonic} {st.operand})"
            for u, st in reach_unres_ind[:6]
        )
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
                # When `ifft_cropped_serial*` hands off to `ifft_serial_rec*` / `ifft_serial_from_ptrs_rec*`
                # at the SAME dimension `q_dim` (`1 <= k <= D_max` caller frames active, plus `D_max - k + 1`
                # callee frames down to base `q_dim == 0`), active tree depth is `D_max + 1` frames UNLESS
                # disassembly proves every call edge `u -> w` is a tail-call jump (`jmp`/`b`) that pops `u`'s
                # frame prior to entering `w` (yielding `(k - 1) + (D_max - k + 1) = D_max` active frames).
                if (
                    len(comp) == 1
                    and mult > 1
                    and "ifft_cropped_serial" in all_nodes[u].demangled
                    and all_nodes[u].tu_name == all_nodes[w].tu_name
                    and w_chain
                    and w_chain[0][0] == w
                    and w_chain[0][2] == mult
                    and (
                        "ifft_serial_rec" in all_nodes[w].demangled
                        or "ifft_serial_from_ptrs_rec" in all_nodes[w].demangled
                    )
                ):
                    u_fb = all_nodes[u].frame_bytes
                    w_fb = w_chain[0][1]
                    tail_after_w = scc_worst_bytes[w_scc] - (w_fb * mult)
                    is_proven_tail_handoff = (
                        w in direct_graph.get(u, set())
                        and w not in non_tail_direct_graph.get(u, set())
                        and not all_nodes[u].indirect_sites
                    )
                    if is_proven_tail_handoff:
                        if w_fb >= u_fb:
                            comb_tree = w_fb * mult
                            comb_chain = [(w, w_fb, mult)] + w_chain[1:]
                        else:
                            comb_tree = u_fb * (mult - 1) + w_fb * 1
                            comb_chain = [(u, u_fb, mult - 1), (w, w_fb, 1)] + w_chain[1:]
                    else:
                        if w_fb >= u_fb:
                            comb_tree = u_fb * 1 + w_fb * mult
                            comb_chain = [(u, u_fb, 1), (w, w_fb, mult)] + w_chain[1:]
                        else:
                            comb_tree = u_fb * mult + w_fb * 1
                            comb_chain = [(u, u_fb, mult), (w, w_fb, 1)] + w_chain[1:]
                    cand_tot = comb_tree + tail_after_w
                    if cand_tot > best_tot_bytes:
                        best_tot_bytes = cand_tot
                        best_tot_chain = comb_chain
                elif len(comp) == 1 and mult == 1 and w not in non_tail_adj.get(u, set()):
                    # Disassembly-proven tail-call jump (`jmp`/`b`/`br` with zero non-tail edges `u -> w`):
                    # `u` pops its own stack frame prior to jumping to `w`, so peak stack depth is
                    # `max(u_fb, scc_worst_bytes[w_scc])`.
                    cand_tot = max(self_cost, scc_worst_bytes[w_scc])
                    cand_chain = w_chain if scc_worst_bytes[w_scc] >= self_cost else self_chain
                    if cand_tot > best_tot_bytes:
                        best_tot_bytes = cand_tot
                        best_tot_chain = cand_chain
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


def _resolve_self_test_compilers() -> Tuple[List[str], List[str], str]:
    """Honor `CC`/`CXX` environment overrides and detect target ELF architecture (`x86_64` vs `arm64`)."""
    import shlex

    raw_cc = os.environ.get("CC", "").strip()
    raw_cxx = os.environ.get("CXX", "").strip()

    def _derive_cxx(cc_toks: List[str]) -> Optional[List[str]]:
        if not cc_toks:
            return None
        prog = cc_toks[-1]
        d_dir, b_nm = os.path.dirname(prog), os.path.basename(prog)
        cand_nm: Optional[str] = None
        if "clang" in b_nm and "clang++" not in b_nm:
            cand_nm = b_nm.replace("clang", "clang++", 1)
        elif re.search(r"(^|-)gcc(-\d+)?$", b_nm):
            cand_nm = re.sub(r"gcc(-\d+)?$", r"g++\1", b_nm)
        elif b_nm == "cc":
            cand_nm = "c++"
        if cand_nm:
            full_c = os.path.join(d_dir, cand_nm) if d_dir else cand_nm
            if shutil.which(full_c):
                return [*cc_toks[:-1], full_c]
        return None

    def _derive_cc(cxx_toks: List[str]) -> Optional[List[str]]:
        if not cxx_toks:
            return None
        prog = cxx_toks[-1]
        d_dir, b_nm = os.path.dirname(prog), os.path.basename(prog)
        cand_nm: Optional[str] = None
        if "clang++" in b_nm:
            cand_nm = b_nm.replace("clang++", "clang", 1)
        elif re.search(r"(^|-)g\+\+(-\d+)?$", b_nm):
            cand_nm = re.sub(r"g\+\+(-\d+)?$", r"gcc\1", b_nm)
        elif b_nm == "c++":
            cand_nm = "cc"
        if cand_nm:
            full_c = os.path.join(d_dir, cand_nm) if d_dir else cand_nm
            if shutil.which(full_c):
                return [*cxx_toks[:-1], full_c]
        return None

    cc_cmd = shlex.split(raw_cc) if raw_cc else []
    cxx_cmd = shlex.split(raw_cxx) if raw_cxx else []

    if cc_cmd and not cxx_cmd:
        cxx_cmd = _derive_cxx(cc_cmd) or []
    elif cxx_cmd and not cc_cmd:
        cc_cmd = _derive_cc(cxx_cmd) or []

    if not cxx_cmd:
        for cand in ("g++", "clang++", "c++"):
            if shutil.which(cand):
                cxx_cmd = [cand]
                break
    if not cc_cmd:
        cc_cmd = _derive_cc(cxx_cmd) or []
        if not cc_cmd:
            for cand in ("gcc", "clang", "cc"):
                if shutil.which(cand):
                    cc_cmd = [cand]
                    break

    if not cc_cmd or not cxx_cmd:
        raise RuntimeError(f"Unable to locate working C/C++ compilers (CC={raw_cc!r}, CXX={raw_cxx!r})")

    mach = ""
    try:
        mach = subprocess.check_output([*cc_cmd, "-dumpmachine"], text=True, stderr=subprocess.PIPE).strip().lower()
    except Exception:
        mach = platform.machine().lower()

    if "aarch64" in mach or "arm64" in mach:
        arch = "arm64"
    elif "x86_64" in mach or "amd64" in mach:
        arch = "x86_64"
    else:
        pm = platform.machine().lower()
        arch = "arm64" if ("aarch64" in pm or "arm64" in pm) else "x86_64"

    return cc_cmd, cxx_cmd, arch


def _compile_fixture(
    td: Path,
    src_code: str,
    extra_flags: Sequence[str] = (),
    cxx_cmd: Optional[Sequence[str]] = None,
) -> Path:
    if cxx_cmd is None:
        _, cxx_cmd, _ = _resolve_self_test_compilers()
    src_dir = td / "CMakeFiles" / "cheetah.dir" / "src"
    src_dir.mkdir(parents=True, exist_ok=True)
    cpp = src_dir / "fixture.cpp"
    obj = src_dir / "fixture.cpp.o"
    cpp.write_text(src_code, encoding="utf-8")
    cmd = [*cxx_cmd, "-O2", "-std=c++20", "-fstack-usage", *extra_flags, "-c", str(cpp), "-o", str(obj)]
    subprocess.run(cmd, check=True)
    return td


def run_self_test() -> int:
    import stat

    cc_cmd, cxx_cmd, target_arch = _resolve_self_test_compilers()
    sym_type_fn = "%function" if target_arch == "arm64" else "@function"
    sec_progbits = "%progbits" if target_arch == "arm64" else "@progbits"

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
                    alignas(64) uint8_t dse_pad[512];
                    dse_pad[0] = 1;
                    asm volatile("" :: "r"(dse_pad) : "memory");
                    ThreadContext ctx{0};
                    fn(d, 0, 1, ctx);
                }
                __attribute__((noinline)) void worker_loop(ErasedSubsetTaskFn fn, void* d) {
                    alignas(64) uint8_t wl_pad[512];
                    wl_pad[0] = 2;
                    asm volatile("" :: "r"(wl_pad) : "memory");
                    ThreadContext ctx{1};
                    fn(d, 1, 2, ctx);
                }
            };
            }
            extern "C" __attribute__((noinline)) int cheetah_plan_encode(
                cheetah_core::PinnedThreadPool* pool,
                const cheetah_core::PortableKernelTable* kt,
                uint8_t* p) {
                alignas(64) uint8_t enc_pad[512];
                enc_pad[0] = p[0];
                asm volatile("" :: "r"(enc_pad) : "memory");
                auto job = [&](const cheetah_core::ThreadContext&) { kt->kern(p); };
                auto tramp = [](void* raw, uint32_t, uint32_t, const cheetah_core::ThreadContext& c) {
                    (*static_cast<decltype(job)*>(raw))(c);
                };
                pool->dispatch_subset_erased(2, tramp, &job);
                return 0;
            }
            """,
            cxx_cmd=cxx_cmd,
        )
        ok, max_b, errs, _ = audit_worker_stacks(td, FROZEN_MAX_WORKER_STACK_BYTES)
        if not ok or not (2800 <= max_b <= FROZEN_MAX_WORKER_STACK_BYTES):
            raise AssertionError(f"Self-test #1 (clean <=12 KiB) failed: ok={ok}, max_b={max_b}, errs={errs}")

    # 2. Direct call-chain where EACH frame fits (< 8 KiB) but SUM > 12,288 B -> FAIL (red-zone immune)
    with tempfile.TemporaryDirectory() as raw_td:
        td = Path(raw_td)
        _compile_fixture(
            td,
            """
            #include <cstdint>
            __attribute__((noinline)) void step_b(uint8_t* p) noexcept {
                alignas(64) uint8_t b[7168];
                b[0] = p[0];
                asm volatile("" :: "r"(b) : "memory");
            }
            extern "C" __attribute__((noinline)) void cheetah_plan_verify(uint8_t* p) noexcept {
                alignas(64) uint8_t a[7168];
                a[0] = p[0];
                asm volatile("" :: "r"(a) : "memory");
                step_b(a);
            }
            """,
            cxx_cmd=cxx_cmd,
        )
        ok, max_b, errs, _ = audit_worker_stacks(td, FROZEN_MAX_WORKER_STACK_BYTES)
        if ok or max_b <= FROZEN_MAX_WORKER_STACK_BYTES:
            raise AssertionError(f"Self-test #2 (nested 7 KiB + 7 KiB > 12 KiB) failed to reject: max_b={max_b}")

    # 3. Indirect kernel-table dispatch exceeding 12,288 B across caller + indirect leaf -> FAIL (red-zone immune)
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
                alignas(64) uint8_t caller_buf[6144];
                caller_buf[0] = p[0];
                asm volatile("" :: "r"(caller_buf) : "memory");
                kt->fn(caller_buf);
            }
            """,
            encoding="utf-8",
        )
        subprocess.run([*cxx_cmd, "-O2", "-std=c++20", "-fstack-usage", "-c", str(c1), "-o", str(o1)], check=True)
        subprocess.run([*cxx_cmd, "-O2", "-std=c++20", "-fstack-usage", "-c", str(c2), "-o", str(o2)], check=True)
        ok, max_b, errs, _ = audit_worker_stacks(td, FROZEN_MAX_WORKER_STACK_BYTES)
        if ok or max_b <= FROZEN_MAX_WORKER_STACK_BYTES:
            raise AssertionError(
                f"Self-test #3 (indirect kernel-table 6 KiB + 8 KiB > 12 KiB) failed to reject: ok={ok}, max_b={max_b}"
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
            cxx_cmd=cxx_cmd,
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
            cxx_cmd=cxx_cmd,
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
            cxx_cmd=cxx_cmd,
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

    # 8. Cross-TU `cheetah_plan_recover -> ::encode_prevalidated` virtual dispatch > 12,288 B -> FAIL (red-zone immune)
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
                alignas(64) uint8_t stage[7168];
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
                    alignas(64) uint8_t slab[7168];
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
            [*cxx_cmd, "-O2", "-std=c++20", "-fno-exceptions", "-fno-rtti", "-fstack-usage", "-c", str(c1), "-o", str(src_dir / "cheetah.cpp.o")],
            check=True,
        )
        subprocess.run(
            [*cxx_cmd, "-O2", "-std=c++20", "-fno-exceptions", "-fno-rtti", "-fstack-usage", "-c", str(c2), "-o", str(src_dir / "regime2b_tower_lch.cpp.o")],
            check=True,
        )
        ok8, max8, errs8, _ = audit_worker_stacks(td, FROZEN_MAX_WORKER_STACK_BYTES)
        if ok8 or max8 <= FROZEN_MAX_WORKER_STACK_BYTES:
            raise AssertionError(
                f"Self-test #8 (cheetah_plan_recover -> ::encode_prevalidated > 12 KiB) failed to reject: ok={ok8}, max_b={max8}, errs={errs8}"
            )

    # 9. Clang mangled `.su` format + ordered 3-frame `caller -> D0Ev -> D2Ev` destructor witness chain:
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
        subprocess.run([*cxx_cmd, "-O2", "-std=c++20", "-fstack-usage", "-c", str(cpp9), "-o", str(obj9)], check=True)
        sym_out9 = subprocess.check_output([_READELF_CMD, "-Ws", str(obj9)], text=True)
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
                elif "HeavyDtorD2Ev" in snm:
                    fb9 = 4500
                elif "HeavyDtorD1Ev" in snm:
                    # Assign a small 1200 B frame to D1Ev: if D1Ev is a distinct non-aliased body and D0Ev failed
                    # to reach D2Ev (or if ELF alias resolution did not propagate max(4500, 1200) = 4500 B to the
                    # unified D1/D2 body!), total would be 4500 + 3500 + 1200 = 9200 <= 12288 and fail max9 >= 12500!
                    fb9 = 1200
                elif "cheetah_plan_recover_dtor" in snm:
                    fb9 = 4500
                else:
                    fb9 = 32
                clang_lines.append(f"cheetah.cpp:10:{snm}\t{fb9}\tstatic")
        su9.write_text("\n".join(clang_lines) + "\n", encoding="utf-8")
        ok9, max9, errs9, _ = audit_worker_stacks(td, FROZEN_MAX_WORKER_STACK_BYTES)
        has_ordered_dtor_chain = False
        for e9 in errs9:
            if "exceeds" not in e9 or ": " not in e9:
                continue
            segs9 = [s.strip() for s in e9.split(" -> ")]
            idx_caller = next(
                (i for i, s in enumerate(segs9) if "cheetah_plan_recover_dtor" in s and "[4500 B]" in s),
                -1,
            )
            idx_d0 = next(
                (
                    i
                    for i, s in enumerate(segs9)
                    if i > idx_caller >= 0 and "~HeavyDtor" in s and "[deleting dtor]" in s and "[3500 B]" in s
                ),
                -1,
            )
            idx_d2 = next(
                (
                    i
                    for i, s in enumerate(segs9)
                    if i > idx_d0 >= 0 and "~HeavyDtor" in s and "[deleting dtor]" not in s and "[4500 B]" in s
                ),
                -1,
            )
            if 0 <= idx_caller < idx_d0 < idx_d2:
                has_ordered_dtor_chain = True
                break
        if ok9 or max9 < 12500 or any("failed to match" in e for e in errs9) or not has_ordered_dtor_chain:
            raise AssertionError(
                f"Self-test #9 (ordered 3-frame caller->D0Ev->D2Ev chain >= 12,500 B > 12 KiB) failed: "
                f"ok={ok9}, max9={max9}, ordered={has_ordered_dtor_chain}, errs={errs9}"
            )

    # 10. Deleted .su record for compiled function (even cold/unreachable!) -> FAIL CLOSED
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
            cxx_cmd=cxx_cmd,
        )
        su10 = next(td.rglob("*.su"))
        kept10 = [ln for ln in su10.read_text(encoding="utf-8").splitlines() if "cheetah_plan_create_helper_unmatched" not in ln]
        su10.write_text("\n".join(kept10) + "\n", encoding="utf-8")
        ok10, _, errs10, _ = audit_worker_stacks(td, FROZEN_MAX_WORKER_STACK_BYTES)
        if ok10 or not any("failed to match any compiler .su record" in e for e in errs10):
            raise AssertionError(
                f"Self-test #10 (missing .su record for cold/unreached compiled function) failed to reject: ok={ok10}, errs={errs10}"
            )

    # 11. Positional rebinding guard (`[recover, helper, other]` vs `[recover=7000, stale=64, helper=6000]`):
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
            cxx_cmd=cxx_cmd,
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
                f"Self-test #11 (positional overwrite guard) failed: ok={ok11}, max11={max11}, errs={errs11}"
            )

    # 12. Unresolved mangled symbol & failing `readelf` MUST fail closed (0 fabricated sigs / empty maps)
    dem_errs12: List[str] = []
    batch_demangle_symbols(["_Z999totally_invalid_corrupt_mangled_sym"], dem_errs12)
    if not dem_errs12 or not any(
        "could not be demangled" in e or "unresolved mangled" in e for e in dem_errs12
    ):
        raise AssertionError(f"Self-test #12a (unresolved mangled symbol) failed to reject: {dem_errs12}")
    with tempfile.TemporaryDirectory() as raw_td:
        td = Path(raw_td)
        _compile_fixture(td, 'extern "C" int cheetah_plan_encode_re() { return 0; }', cxx_cmd=cxx_cmd)
        obj12 = next(td.rglob("*.o"))
        saved_re = globals()["_READELF_CMD"]
        try:
            globals()["_READELF_CMD"] = "/nonexistent_readelf_binary_fail_closed"
            re_errs12: List[str] = []
            parse_elf_func_bodies(obj12, re_errs12)
            if not re_errs12:
                raise AssertionError("Self-test #12b (failed readelf) failed to record error!")
            ok12, _, errs12, _ = audit_worker_stacks(td, FROZEN_MAX_WORKER_STACK_BYTES)
            if ok12 or not any("readelf" in e or "metadata extraction failed" in e for e in errs12):
                raise AssertionError(f"Self-test #12c (audit fail-closed on readelf error) failed: {errs12}")
        finally:
            globals()["_READELF_CMD"] = saved_re

    # 13. Explicit same-body ELF alias (`alias_target` aliased to `canonical_body`, native x86-64 / ARM64 assembly)
    with tempfile.TemporaryDirectory() as raw_td:
        td = Path(raw_td)
        src_dir13 = td / "CMakeFiles" / "cheetah.dir" / "src"
        src_dir13.mkdir(parents=True, exist_ok=True)
        asm13 = src_dir13 / "alias_tu.s"
        obj13 = src_dir13 / "alias_tu.cpp.o"
        su13 = src_dir13 / "alias_tu.cpp.su"
        if target_arch == "arm64":
            caller_body13 = (
                "  stp x29, x30, [sp, #-16]!\n"
                "  bl alias_target\n"
                "  ldp x29, x30, [sp], #16\n"
                "  ret\n"
            )
        else:
            caller_body13 = (
                "  call alias_target\n"
                "  ret\n"
            )
        asm13.write_text(
            ".text\n"
            ".globl canonical_body\n"
            f".type canonical_body, {sym_type_fn}\n"
            "canonical_body:\n"
            "  ret\n"
            ".size canonical_body, .-canonical_body\n"
            ".globl alias_target\n"
            f".type alias_target, {sym_type_fn}\n"
            ".set alias_target, canonical_body\n"
            f'.section .text.caller,"ax",{sec_progbits}\n'
            ".globl cheetah_plan_encode_alias\n"
            f".type cheetah_plan_encode_alias, {sym_type_fn}\n"
            "cheetah_plan_encode_alias:\n"
            + caller_body13
            + ".size cheetah_plan_encode_alias, .-cheetah_plan_encode_alias\n",
            encoding="utf-8",
        )
        subprocess.run([*cc_cmd, "-c", str(asm13), "-o", str(obj13)], check=True)
        su13.write_text(
            "alias_tu.cpp:1:canonical_body\t6500\tstatic\n"
            "alias_tu.cpp:5:cheetah_plan_encode_alias\t6500\tstatic\n",
            encoding="utf-8",
        )
        ok13, max13, errs13, _ = audit_worker_stacks(td, FROZEN_MAX_WORKER_STACK_BYTES)
        if ok13 or max13 < 13000 or any("failed to match" in e for e in errs13):
            raise AssertionError(
                f"Self-test #13 (ELF same-body alias direct edge on {target_arch}) failed: ok={ok13}, max13={max13}, errs={errs13}"
            )

    # 14. Section-relative `.text+off` static callback & static table dispatch (red-zone immune)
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
                alignas(64) uint8_t b[7168];
                b[0] = p[0];
                asm volatile("" :: "r"(b) : "memory");
            }
            struct LocalKt { void (*fn1)(uint8_t*); void (*fn2)(uint8_t*); };
            extern const LocalKt g_local_kt = { &pad_head, &static_heavy_cb };
            template <int Tag>
            __attribute__((noinline)) void run_via_table(const LocalKt* kt, uint8_t* p) noexcept {
                alignas(64) uint8_t a[7168];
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
        subprocess.run([*cxx_cmd, "-O2", "-fPIC", "-std=c++20", "-fstack-usage", "-c", str(cpp14), "-o", str(obj14)], check=True)
        ok14, max14, errs14, _ = audit_worker_stacks(td, FROZEN_MAX_WORKER_STACK_BYTES)
        if ok14 or max14 <= FROZEN_MAX_WORKER_STACK_BYTES:
            raise AssertionError(
                f"Self-test #14 (section-relative .text+off indirect table 7 KiB + 7 KiB) failed: ok={ok14}, max14={max14}, errs={errs14}"
            )

    # 15. Independent `cheetah_internal_static` audit (clean `cheetah.dir`, oversized `cheetah_internal_static.dir` -> FAIL, red-zone immune)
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
            cxx_cmd=cxx_cmd,
        )
        int_dir = td / "CMakeFiles" / "cheetah_internal_static.dir" / "src"
        int_dir.mkdir(parents=True, exist_ok=True)
        int_cpp = int_dir / "fixture.cpp"
        int_obj = int_dir / "fixture.cpp.o"
        int_cpp.write_text(
            """
            #include <cstdint>
            extern "C" __attribute__((noinline)) void cheetah_plan_encode_clean(uint8_t* p) {
                alignas(64) uint8_t a[14336]; a[0] = p[0];
                asm volatile("" :: "r"(a) : "memory");
            }
            """,
            encoding="utf-8",
        )
        subprocess.run([*cxx_cmd, "-O2", "-std=c++20", "-fstack-usage", "-c", str(int_cpp), "-o", str(int_obj)], check=True)
        ok15, max15, errs15, _ = audit_worker_stacks(td, FROZEN_MAX_WORKER_STACK_BYTES)
        if ok15 or max15 <= FROZEN_MAX_WORKER_STACK_BYTES or not any("cheetah_internal_static" in e or "exceeds" in e for e in errs15):
            raise AssertionError(
                f"Self-test #15 (cheetah_internal_static independent audit) failed: ok={ok15}, max15={max15}, errs={errs15}"
            )

    # 16. `ifft_cropped_serial -> ifft_serial_rec` same-dimension handoff:
    # non-tail `call`/`bl` charges `D_max + 1 = 9` frames (`9 * 1,440 = 12,960 B > 12,288 B` -> FAIL),
    # whereas disassembly-proven tail-jump `jmp`/`b` charges `D_max = 8` frames (`8 * 1,440 = 11,520 B <= 12,288 B` -> PASS).
    for is_tail16 in (False, True):
        with tempfile.TemporaryDirectory() as raw_td:
            td = Path(raw_td)
            dir16 = td / "CMakeFiles" / "cheetah.dir" / "src" / "internal" / "regime1"
            dir16.mkdir(parents=True, exist_ok=True)
            asm16 = dir16 / "regime1_gf256_lch.s"
            obj16 = dir16 / "regime1_gf256_lch.cpp.o"
            su16 = dir16 / "regime1_gf256_lch.cpp.su"
            if target_arch == "arm64":
                rec_body16 = (
                    "  cbz w0, .Lrec_done\n"
                    "  stp x29, x30, [sp, #-16]!\n"
                    "  sub w0, w0, #1\n"
                    "  bl ifft_serial_rec_from_ptrs\n"
                    "  ldp x29, x30, [sp], #16\n"
                    ".Lrec_done:\n"
                    "  ret\n"
                )
                handoff_insn16 = (
                    "  b ifft_serial_rec_from_ptrs\n"
                    if is_tail16
                    else (
                        "  stp x29, x30, [sp, #-16]!\n"
                        "  bl ifft_serial_rec_from_ptrs\n"
                        "  ldp x29, x30, [sp], #16\n"
                        "  ret\n"
                    )
                )
                crop_body16 = (
                    "  cbz w1, .Lcrop_handoff\n"
                    "  stp x29, x30, [sp, #-16]!\n"
                    "  sub w0, w0, #1\n"
                    "  bl ifft_cropped_serial_from_ptrs\n"
                    "  ldp x29, x30, [sp], #16\n"
                    "  ret\n"
                    ".Lcrop_handoff:\n"
                    + handoff_insn16
                )
                entry_body16 = (
                    "  stp x29, x30, [sp, #-16]!\n"
                    "  bl ifft_cropped_serial_from_ptrs\n"
                    "  ldp x29, x30, [sp], #16\n"
                    "  ret\n"
                )
            else:
                rec_body16 = (
                    "  testl %edi, %edi\n"
                    "  je .Lrec_done\n"
                    "  subq $8, %rsp\n"
                    "  subl $1, %edi\n"
                    "  call ifft_serial_rec_from_ptrs\n"
                    "  addq $8, %rsp\n"
                    ".Lrec_done:\n"
                    "  ret\n"
                )
                handoff_insn16 = (
                    "  jmp ifft_serial_rec_from_ptrs\n"
                    if is_tail16
                    else (
                        "  subq $8, %rsp\n"
                        "  call ifft_serial_rec_from_ptrs\n"
                        "  addq $8, %rsp\n"
                        "  ret\n"
                    )
                )
                crop_body16 = (
                    "  testl %esi, %esi\n"
                    "  je .Lcrop_handoff\n"
                    "  subq $8, %rsp\n"
                    "  subl $1, %edi\n"
                    "  call ifft_cropped_serial_from_ptrs\n"
                    "  addq $8, %rsp\n"
                    "  ret\n"
                    ".Lcrop_handoff:\n"
                    + handoff_insn16
                )
                entry_body16 = (
                    "  subq $8, %rsp\n"
                    "  call ifft_cropped_serial_from_ptrs\n"
                    "  addq $8, %rsp\n"
                    "  ret\n"
                )
            asm16.write_text(
                f'.section .text.rec,"ax",{sec_progbits}\n'
                ".globl ifft_serial_rec_from_ptrs\n"
                f".type ifft_serial_rec_from_ptrs, {sym_type_fn}\n"
                "ifft_serial_rec_from_ptrs:\n"
                + rec_body16
                + ".size ifft_serial_rec_from_ptrs, .-ifft_serial_rec_from_ptrs\n"
                f'.section .text.crop,"ax",{sec_progbits}\n'
                ".globl ifft_cropped_serial_from_ptrs\n"
                f".type ifft_cropped_serial_from_ptrs, {sym_type_fn}\n"
                "ifft_cropped_serial_from_ptrs:\n"
                + crop_body16
                + ".size ifft_cropped_serial_from_ptrs, .-ifft_cropped_serial_from_ptrs\n"
                f'.section .text.entry,"ax",{sec_progbits}\n'
                ".globl cheetah_plan_decode_r1\n"
                f".type cheetah_plan_decode_r1, {sym_type_fn}\n"
                "cheetah_plan_decode_r1:\n"
                + entry_body16
                + ".size cheetah_plan_decode_r1, .-cheetah_plan_decode_r1\n",
                encoding="utf-8",
            )
            subprocess.run([*cc_cmd, "-c", str(asm16), "-o", str(obj16)], check=True)
            su16.write_text(
                "regime1_gf256_lch.cpp:10:ifft_serial_rec_from_ptrs\t1440\tstatic\n"
                "regime1_gf256_lch.cpp:20:ifft_cropped_serial_from_ptrs\t1440\tstatic\n"
                "regime1_gf256_lch.cpp:30:cheetah_plan_decode_r1\t0\tstatic\n",
                encoding="utf-8",
            )
            ok16, max16, errs16, _ = audit_worker_stacks(td, FROZEN_MAX_WORKER_STACK_BYTES)
            if not is_tail16:
                if ok16 or max16 != 12960:
                    raise AssertionError(
                        f"Self-test #16a (non-tail D_max+1 = 9*1440 = 12,960 B) failed: ok={ok16}, max16={max16}, errs={errs16}"
                    )
            else:
                if not ok16 or max16 != 11520:
                    raise AssertionError(
                        f"Self-test #16b (proven tail-jump D_max = 8*1440 = 11,520 B) failed: ok={ok16}, max16={max16}, errs={errs16}"
                    )

    # 17. `.su` overload const-signature discrimination, unique-stem signature check, and distinct-body clone rejection:
    with tempfile.TemporaryDirectory() as raw_td:
        td = Path(raw_td)
        _compile_fixture(
            td,
            """
            #include <cstdint>
            __attribute__((noinline)) void ovl_helper(int* p) noexcept {
                asm volatile("" :: "r"(p) : "memory");
            }
            __attribute__((noinline)) void ovl_helper(const int* p) noexcept {
                alignas(64) uint8_t big[7168];
                big[0] = static_cast<uint8_t>(*p);
                asm volatile("" :: "r"(big) : "memory");
            }
            extern "C" __attribute__((noinline)) void cheetah_plan_encode_ovl(const int* p) noexcept {
                alignas(64) uint8_t stage[6500];
                stage[0] = static_cast<uint8_t>(*p);
                asm volatile("" :: "r"(stage) : "memory");
                ovl_helper(p);
                asm volatile("" :: "r"(stage) : "memory");
            }
            """,
            cxx_cmd=cxx_cmd,
        )
        su17a = next(td.rglob("*.su"))
        # Reversed relative to `.text` order (`const int*` first, `int*` second):
        su17a.write_text(
            "fixture.cpp:5:6:void ovl_helper(const int*)\t7168\tstatic\n"
            "fixture.cpp:2:6:void ovl_helper(int*)\t64\tstatic\n"
            "fixture.cpp:10:18:void cheetah_plan_encode_ovl(const int*)\t6500\tstatic\n",
            encoding="utf-8",
        )
        ok17a, max17a, errs17a, _ = audit_worker_stacks(td, FROZEN_MAX_WORKER_STACK_BYTES)
        if ok17a or max17a != 13668 or any("failed to match" in e for e in errs17a):
            raise AssertionError(
                f"Self-test #17a (const-overload reversed .su order) failed: ok={ok17a}, max17a={max17a}, errs={errs17a}"
            )

    with tempfile.TemporaryDirectory() as raw_td:
        td = Path(raw_td)
        _compile_fixture(
            td,
            """
            #include <cstdint>
            __attribute__((noinline)) void unique_stem_fn(int* p) noexcept {
                asm volatile("" :: "r"(p) : "memory");
            }
            extern "C" __attribute__((noinline)) void cheetah_plan_encode_ustem(int* p) noexcept {
                unique_stem_fn(p);
            }
            """,
            cxx_cmd=cxx_cmd,
        )
        su17b = next(td.rglob("*.su"))
        su17b.write_text(
            "fixture.cpp:2:6:void unique_stem_fn(double*)\t64\tstatic\n"
            "fixture.cpp:5:18:void cheetah_plan_encode_ustem(int*)\t64\tstatic\n",
            encoding="utf-8",
        )
        ok17b, _, errs17b, _ = audit_worker_stacks(td, FROZEN_MAX_WORKER_STACK_BYTES)
        if ok17b or not any("failed to match any compiler .su record" in e for e in errs17b):
            raise AssertionError(f"Self-test #17b (unique-stem C++ signature mismatch) failed: ok={ok17b}, errs={errs17b}")

    with tempfile.TemporaryDirectory() as raw_td:
        td = Path(raw_td)
        dir17c = td / "CMakeFiles" / "cheetah.dir" / "src"
        dir17c.mkdir(parents=True, exist_ok=True)
        asm17c = dir17c / "clone_tu.s"
        obj17c = dir17c / "clone_tu.cpp.o"
        su17c = dir17c / "clone_tu.cpp.su"
        asm17c.write_text(
            ".text\n"
            ".globl _Z9cloned_fnPi\n"
            f".type _Z9cloned_fnPi, {sym_type_fn}\n"
            "_Z9cloned_fnPi:\n"
            "  ret\n"
            ".size _Z9cloned_fnPi, .-_Z9cloned_fnPi\n"
            f".type _Z9cloned_fnPi.part.0, {sym_type_fn}\n"
            "_Z9cloned_fnPi.part.0:\n"
            "  ret\n"
            ".size _Z9cloned_fnPi.part.0, .-_Z9cloned_fnPi.part.0\n"
            ".globl cheetah_plan_encode_cl\n"
            f".type cheetah_plan_encode_cl, {sym_type_fn}\n"
            "cheetah_plan_encode_cl:\n"
            "  ret\n"
            ".size cheetah_plan_encode_cl, .-cheetah_plan_encode_cl\n",
            encoding="utf-8",
        )
        subprocess.run([*cc_cmd, "-c", str(asm17c), "-o", str(obj17c)], check=True)
        su17c.write_text(
            "clone_tu.cpp:1:6:void cloned_fn(int*)\t64\tstatic\n"
            "clone_tu.cpp:9:18:void cheetah_plan_encode_cl()\t64\tstatic\n",
            encoding="utf-8",
        )
        ok17c, _, errs17c, _ = audit_worker_stacks(td, FROZEN_MAX_WORKER_STACK_BYTES)
        if ok17c or not any("failed to match any compiler .su record" in e for e in errs17c):
            raise AssertionError(
                f"Self-test #17c (distinct .part.0 clone missing .su record) failed to reject: ok={ok17c}, errs={errs17c}"
            )

    # 18. Demangler empty/partially-mangled fail-closed check & `readelf -Ws` vs `objdump -dr` consistency check:
    with tempfile.TemporaryDirectory() as raw_td:
        td = Path(raw_td)
        fake_cxxfilt = td / "fake_cxxfilt.py"
        fake_cxxfilt.write_text(
            "#!/usr/bin/env python3\n"
            "import sys\n"
            "lines = sys.stdin.read().splitlines()\n"
            "for i, _ in enumerate(lines):\n"
            "    print('' if i == 0 else 'partial_wrap(_Z3fooPi)')\n",
            encoding="utf-8",
        )
        fake_cxxfilt.chmod(fake_cxxfilt.stat().st_mode | stat.S_IEXEC)
        saved_cf = globals()["_CXXFILT_CMD"]
        try:
            globals()["_CXXFILT_CMD"] = str(fake_cxxfilt)
            d_errs18: List[str] = []
            batch_demangle_symbols(["_Z3barv", "_Z3fooPi"], d_errs18)
            if not d_errs18 or "_Z3barv" not in d_errs18[0] or "_Z3fooPi" not in d_errs18[0]:
                raise AssertionError(f"Self-test #18a (empty & partially-mangled demangler output) failed: {d_errs18}")
        finally:
            globals()["_CXXFILT_CMD"] = saved_cf

        _compile_fixture(td, 'extern "C" int cheetah_plan_encode_re_empty() { return 0; }', cxx_cmd=cxx_cmd)
        real_re = shutil.which(globals()["_READELF_CMD"]) or globals()["_READELF_CMD"]
        fake_re = td / "fake_readelf.py"
        fake_re.write_text(
            "#!/usr/bin/env python3\n"
            "import subprocess, sys\n"
            f"REAL = {real_re!r}\n"
            "if '-SW' in sys.argv:\n"
            "    sys.exit(subprocess.call([REAL, *sys.argv[1:]]))\n"
            "print(\"Symbol table '.symtab' contains 1 entries:\")\n"
            "print('   Num:    Value          Size Type    Bind   Vis      Ndx Name')\n"
            "print('     0: 0000000000000000     0 NOTYPE  LOCAL  DEFAULT  UND ')\n",
            encoding="utf-8",
        )
        fake_re.chmod(fake_re.stat().st_mode | stat.S_IEXEC)
        saved_re18 = globals()["_READELF_CMD"]
        try:
            globals()["_READELF_CMD"] = str(fake_re)
            ok18b, _, errs18b, _ = audit_worker_stacks(td, FROZEN_MAX_WORKER_STACK_BYTES)
            if ok18b or not any("zero defined FUNC symbols" in e or "missing FUNC entry" in e for e in errs18b):
                raise AssertionError(f"Self-test #18b (0 FUNC rows vs non-empty objdump) failed: ok={ok18b}, errs={errs18b}")
        finally:
            globals()["_READELF_CMD"] = saved_re18

    # 19. Unproven pointer-register indirect call (`(*slot_ptr)(stage)` at displacement 0) MUST NOT filter out
    # higher-offset table entry `huge_cb` (`6,500 B + 7,168 B > 12,288 B`, while standalone `huge_cb <= 12,288 B`):
    with tempfile.TemporaryDirectory() as raw_td:
        td = Path(raw_td)
        _compile_fixture(
            td,
            """
            #include <cstdint>
            using SlotFn = void (*)(uint8_t*);
            __attribute__((noinline)) void tiny_cb(uint8_t* p) noexcept {
                asm volatile("" :: "r"(p) : "memory");
            }
            __attribute__((noinline)) void huge_cb(uint8_t* p) noexcept {
                alignas(64) uint8_t b[7168];
                b[0] = p[0];
                asm volatile("" :: "r"(b) : "memory");
            }
            extern const SlotFn g_slot_tbl[2] = { &tiny_cb, &huge_cb };
            extern "C" __attribute__((noinline)) void cheetah_plan_encode_unproven_slot(
                const SlotFn* slot_ptr,
                uint8_t* p) noexcept {
                alignas(64) uint8_t a[6500];
                a[0] = p[0];
                asm volatile("" :: "r"(a) : "memory");
                (*slot_ptr)(a);
            }
            """,
            cxx_cmd=cxx_cmd,
        )
        ok19, max19, errs19, _ = audit_worker_stacks(td, FROZEN_MAX_WORKER_STACK_BYTES)
        joined19 = "\n".join(errs19)
        if ok19 or max19 <= FROZEN_MAX_WORKER_STACK_BYTES or "huge_cb" not in joined19:
            raise AssertionError(
                f"Self-test #19 (unproven register offset-0 must retain huge_cb at +8) failed: ok={ok19}, max19={max19}, errs={errs19}"
            )

    # 20. Per-callsite indirect tracking, x86 `notrack` prefix peeling, unproven indirect tail-jump, and empty `worker_loop`:
    with tempfile.TemporaryDirectory() as raw_td:
        td = Path(raw_td)
        dir20a = td / "CMakeFiles" / "cheetah.dir" / "src"
        dir20a.mkdir(parents=True, exist_ok=True)
        asm20a = dir20a / "two_sites.s"
        obj20a = dir20a / "two_sites.cpp.o"
        su20a = dir20a / "two_sites.cpp.su"
        if target_arch == "arm64":
            caller20a = (
                "  stp x29, x30, [sp, #-16]!\n"
                "  mov x19, x0\n"
                "  adrp x8, known_leaf\n"
                "  add x8, x8, :lo12:known_leaf\n"
                "  blr x8\n"
                "  blr x19\n"
                "  ldp x29, x30, [sp], #16\n"
                "  ret\n"
            )
        else:
            caller20a = (
                "  pushq %rbx\n"
                "  movq %rdi, %rbx\n"
                "  leaq known_leaf(%rip), %rax\n"
                "  notrack call *%rax\n"
                "  notrack call *%rbx\n"
                "  popq %rbx\n"
                "  ret\n"
            )
        asm20a.write_text(
            f'.section .text.leaf,"ax",{sec_progbits}\n'
            ".globl known_leaf\n"
            f".type known_leaf, {sym_type_fn}\n"
            "known_leaf:\n"
            "  ret\n"
            ".size known_leaf, .-known_leaf\n"
            f'.section .text.caller,"ax",{sec_progbits}\n'
            ".globl cheetah_plan_encode_two_sites\n"
            f".type cheetah_plan_encode_two_sites, {sym_type_fn}\n"
            "cheetah_plan_encode_two_sites:\n"
            + caller20a
            + ".size cheetah_plan_encode_two_sites, .-cheetah_plan_encode_two_sites\n",
            encoding="utf-8",
        )
        subprocess.run([*cc_cmd, "-c", str(asm20a), "-o", str(obj20a)], check=True)
        su20a.write_text(
            "two_sites.cpp:1:known_leaf\t64\tstatic\n"
            "two_sites.cpp:6:cheetah_plan_encode_two_sites\t64\tstatic\n",
            encoding="utf-8",
        )
        ok20a, _, errs20a, _ = audit_worker_stacks(td, FROZEN_MAX_WORKER_STACK_BYTES)
        if ok20a or not any("resolved zero candidate targets" in e for e in errs20a):
            raise AssertionError(
                f"Self-test #20a (per-callsite indirect tracking + prefix peeling) failed: ok={ok20a}, errs={errs20a}"
            )

    with tempfile.TemporaryDirectory() as raw_td:
        td = Path(raw_td)
        dir20b = td / "CMakeFiles" / "cheetah.dir" / "src"
        dir20b.mkdir(parents=True, exist_ok=True)
        asm20b = dir20b / "ind_jmp.s"
        obj20b = dir20b / "ind_jmp.cpp.o"
        su20b = dir20b / "ind_jmp.cpp.su"
        jmp_insn20b = "  br x0\n" if target_arch == "arm64" else "  notrack jmp *%rdi\n"
        asm20b.write_text(
            ".text\n"
            ".globl cheetah_plan_encode_ind_tailjmp\n"
            f".type cheetah_plan_encode_ind_tailjmp, {sym_type_fn}\n"
            "cheetah_plan_encode_ind_tailjmp:\n"
            + jmp_insn20b
            + ".size cheetah_plan_encode_ind_tailjmp, .-cheetah_plan_encode_ind_tailjmp\n",
            encoding="utf-8",
        )
        subprocess.run([*cc_cmd, "-c", str(asm20b), "-o", str(obj20b)], check=True)
        su20b.write_text("ind_jmp.cpp:1:cheetah_plan_encode_ind_tailjmp\t32\tstatic\n", encoding="utf-8")
        ok20b, _, errs20b, _ = audit_worker_stacks(td, FROZEN_MAX_WORKER_STACK_BYTES)
        if ok20b or not any("resolved zero candidate targets" in e for e in errs20b):
            raise AssertionError(
                f"Self-test #20b (unproven indirect tail-jump without switch table) failed: ok={ok20b}, errs={errs20b}"
            )

    with tempfile.TemporaryDirectory() as raw_td:
        td = Path(raw_td)
        _compile_fixture(
            td,
            """
            namespace cheetah_core {
            struct PinnedThreadPool {
                __attribute__((noinline)) void worker_loop(void (*fn)(void*), void* d) {
                    fn(d);
                }
            };
            }
            extern "C" __attribute__((noinline)) void cheetah_plan_encode_wl(
                cheetah_core::PinnedThreadPool* p,
                void (*fn)(void*),
                void* d) {
                p->worker_loop(fn, d);
            }
            """,
            cxx_cmd=cxx_cmd,
        )
        ok20c, _, errs20c, _ = audit_worker_stacks(td, FROZEN_MAX_WORKER_STACK_BYTES)
        if ok20c or not any("resolved zero candidate targets" in e for e in errs20c):
            raise AssertionError(
                f"Self-test #20c (empty worker_tasks in PinnedThreadPool::worker_loop) failed: ok={ok20c}, errs={errs20c}"
            )

    # 21. Required CMake targets (`cheetah` + `cheetah_internal_static`), `cheetah_isa_manifest.json` completeness,
    # and multi-config (`CMakeFiles/cheetah.dir/Release/src/...`) object discovery:
    with tempfile.TemporaryDirectory() as raw_td:
        td = Path(raw_td)
        _compile_fixture(
            td,
            'extern "C" int cheetah_plan_encode_cm() { return 0; }',
            cxx_cmd=cxx_cmd,
        )
        (td / "CMakeCache.txt").write_text(
            "BUILD_SHARED_LIBS:BOOL=ON\nCHEETAH_BUILD_TESTS:BOOL=ON\n",
            encoding="utf-8",
        )
        ok21a, _, errs21a, _ = audit_worker_stacks(td, FROZEN_MAX_WORKER_STACK_BYTES)
        if ok21a or not any("cheetah_internal_static" in e and "required CMake library target" in e for e in errs21a):
            raise AssertionError(
                f"Self-test #21a (missing required cheetah_internal_static target) failed: ok={ok21a}, errs={errs21a}"
            )

        (td / "CMakeCache.txt").write_text("BUILD_SHARED_LIBS:BOOL=OFF\n", encoding="utf-8")
        rel_dir = td / "CMakeFiles" / "cheetah.dir" / "Release" / "src"
        rel_dir.mkdir(parents=True, exist_ok=True)
        for f_old in list((td / "CMakeFiles" / "cheetah.dir" / "src").glob("fixture.cpp.*")):
            shutil.move(str(f_old), str(rel_dir / f_old.name))
        ok21b, _, errs21b, sum21b = audit_worker_stacks(td, FROZEN_MAX_WORKER_STACK_BYTES)
        if not ok21b or not any("[cheetah/Release]" in s for s in sum21b):
            raise AssertionError(
                f"Self-test #21b (multi-config cheetah/Release discovery) failed: ok={ok21b}, errs={errs21b}, sum={sum21b}"
            )

        (td / "cheetah_isa_manifest.json").write_text(
            json.dumps({"tiers": {"baseline": ["src/fixture.cpp", "src/missing_manifest_tu.cpp"]}}),
            encoding="utf-8",
        )
        ok21c, _, errs21c, _ = audit_worker_stacks(td, FROZEN_MAX_WORKER_STACK_BYTES)
        if ok21c or not any("missing_manifest_tu.cpp" in e for e in errs21c):
            raise AssertionError(
                f"Self-test #21c (cheetah_isa_manifest.json missing TU check) failed: ok={ok21c}, errs={errs21c}"
            )

    # 22. ARM64 GNU `c++filt` NEON `__vector(N)` & vendor typedef `.su` signature normalization + const-mismatch guard
    su_neon_sig = (
        "static void {anonymous}::NeonOps::neon_toom7_reconstruct_16("
        "uint8_t*, const uint8x16_t (*)[8], const uint8x16_t (*)[8], uint32_t, size_t, bool)"
    )
    dem_neon_sig = (
        "(anonymous namespace)::NeonOps::neon_toom7_reconstruct_16("
        "unsigned char*, unsigned char __vector(16) const (*) [8], "
        "unsigned char __vector(16) const (*) [8], unsigned int, unsigned long, bool)"
    )
    dem_neon_nonconst = (
        "(anonymous namespace)::NeonOps::neon_toom7_reconstruct_16("
        "unsigned char*, unsigned char __vector(16) (*) [8], "
        "unsigned char __vector(16) const (*) [8], unsigned int, unsigned long, bool)"
    )
    ks_su_neon = set(canonical_name_keys(su_neon_sig, include_stem=False))
    ks_dem_neon = set(canonical_name_keys(dem_neon_sig, include_stem=False))
    ks_dem_nonconst = set(canonical_name_keys(dem_neon_nonconst, include_stem=False))
    if not (ks_su_neon & ks_dem_neon) or (ks_su_neon & ks_dem_nonconst):
        raise AssertionError(
            f"Self-test #22a (NEON uint8x16_t / __vector(16) normalization) failed: "
            f"su={ks_su_neon}, dem={ks_dem_neon}, nonconst={ks_dem_nonconst}"
        )
    neon_pairs = [
        ("void ns::k(uint8x8_t, int8x16_t, int8x8_t)", "ns::k(unsigned char __vector(8), signed char __vector(16), char __vector(8))"),
        ("void ns::k(uint16x8_t, uint16x4_t, int16x8_t, int16x4_t)", "ns::k(unsigned short __vector(8), short unsigned int __vector(4), short __vector(8), short int __vector(4))"),
        ("void ns::k(uint32x4_t, uint32x2_t, int32x4_t, int32x2_t)", "ns::k(unsigned int __vector(4), unsigned int __vector(2), int __vector(4), int __vector(2))"),
        ("void ns::k(uint64x2_t, uint64x1_t, int64x2_t, int64x1_t)", "ns::k(unsigned long __vector(2), long unsigned int __vector(1), long __vector(2), long int __vector(1))"),
        ("void ns::k(float32x4_t, float32x2_t, float64x2_t, float64x1_t)", "ns::k(float __vector(4), float __vector(2), double __vector(2), double __vector(1))"),
        ("void ns::k(poly8x8_t, poly16x4_t, poly64x1_t)", "ns::k(__Poly8x8_t, __Poly16x4_t, __Poly64x1_t)"),
    ]
    for su_p, dem_p in neon_pairs:
        if not (set(canonical_name_keys(su_p, include_stem=False)) & set(canonical_name_keys(dem_p, include_stem=False))):
            raise AssertionError(f"Self-test #22b NEON pair mismatch: {su_p} vs {dem_p}")
    # Ensure x86 `__m128i` (`long long __vector(2)`) never collides with ARM64 `int64x2_t` (`long __vector(2)`) or `uint64x2_t`
    k_m128i = set(canonical_name_keys("ns::v(long long __vector(2))", include_stem=False))
    k_i64x2 = set(canonical_name_keys("ns::v(int64x2_t)", include_stem=False))
    k_u64x2 = set(canonical_name_keys("ns::v(uint64x2_t)", include_stem=False))
    if (k_m128i & k_i64x2) or (k_m128i & k_u64x2) or (k_i64x2 & k_u64x2):
        raise AssertionError("Self-test #22c (__m128i vs int64x2_t / uint64x2_t collision guard) failed!")

    # 23. Hoisted `.rodata` PIC switch base `%r12` across out-of-order clobber + backward branch -> PASS,
    #     and real loop back-edge 32-bit `%r12d` clobber -> FAIL-CLOSED unproven indirect site!
    if target_arch == "x86_64":
        with tempfile.TemporaryDirectory() as raw_td23:
            td23 = Path(raw_td23)
            for is_bad_clobber in (False, True):
                clob_insn = "movl $0, %r12d" if is_bad_clobber else "nop"
                asm_23 = td23 / ("sw_bad.s" if is_bad_clobber else "sw_good.s")
                obj_23 = td23 / ("sw_bad.o" if is_bad_clobber else "sw_good.o")
                asm_23.write_text(
                    "\t.text\n"
                    "\t.globl hoisted_switch_fn\n"
                    "\t.type hoisted_switch_fn, @function\n"
                    "hoisted_switch_fn:\n"
                    "\tpushq %r12\n"
                    "\ttestl %edi, %edi\n"
                    "\tje .Lother_clobber\n"
                    "\tleaq .Ljt23(%rip), %r12\n"
                    "\tjmp .Lloop_hdr\n"
                    ".Lother_clobber:\n"
                    "\tmovl $7, %r12d\n"
                    "\tpopq %r12\n"
                    "\tret\n"
                    ".Lback_fallthrough:\n"
                    "\taddl $1, %esi\n"
                    "\tcmpl $4, %esi\n"
                    "\tjae .Lexit\n"
                    ".Lloop_hdr:\n"
                    "\tcmpl $2, %edx\n"
                    "\tje .Lback_fallthrough\n"
                    "\tmovl %esi, %eax\n"
                    "\tandl $1, %eax\n"
                    "\tmovslq (%r12,%rax,4), %rax\n"
                    "\taddq %r12, %rax\n"
                    "\tjmp *%rax\n"
                    ".Lcase0:\n"
                    "\taddl $1, %esi\n"
                    f"\t{clob_insn}\n"
                    "\tcmpl $4, %esi\n"
                    "\tjb .Lloop_hdr\n"
                    "\tjmp .Lexit\n"
                    ".Lcase1:\n"
                    "\taddl $2, %esi\n"
                    ".Lexit:\n"
                    "\tpopq %r12\n"
                    "\tret\n"
                    "\t.size hoisted_switch_fn, .-hoisted_switch_fn\n"
                    "\t.section .rodata\n"
                    "\t.align 4\n"
                    ".Ljt23:\n"
                    "\t.long .Lcase0 - .Ljt23\n"
                    "\t.long .Lcase1 - .Ljt23\n",
                    encoding="utf-8",
                )
                subprocess.run([*cc_cmd, "-c", str(asm_23), "-o", str(obj_23)], check=True)
                dis_23 = subprocess.check_output([_OBJDUMP_CMD, "-dr", str(obj_23)], text=True)
                rel_23 = subprocess.check_output([_OBJDUMP_CMD, "-r", str(obj_23)], text=True)
                su_23 = [SuRecord("sw23.o", "sw.s:1:1", "hoisted_switch_fn", 16, "static", False)]
                nodes_23, _, errs_23 = parse_obj_disassembly("sw23.o", dis_23, rel_23, su_23, obj_path=obj_23)
                if errs_23 or len(nodes_23) != 1:
                    raise AssertionError(f"Self-test #23 parse failed (bad={is_bad_clobber}): errs={errs_23}")
                fn_23 = next(iter(nodes_23.values()))
                if not is_bad_clobber and fn_23.indirect_sites:
                    raise AssertionError(
                        f"Self-test #23a (hoisted %r12 switch across out-of-order clobber + backward branch) "
                        f"falsely left unresolved site: {fn_23.indirect_sites}"
                    )
                if is_bad_clobber and not fn_23.indirect_sites:
                    raise AssertionError(
                        "Self-test #23b (loop back-edge 32-bit %r12d clobber) failed to invalidate hoisted %r12 switch!"
                    )

    # 24. R5 regressions: `const int*` vs `int*` typedef guard, `partial_wrap(_ZdlPv)` demangler rejection,
    #     parent `/src/` directory manifest resolution, and per-configuration target completeness!
    rec_const_int = SuRecord("t.o", "t.cpp:1:1", "void ns::helper(const int*)", 32, "static", False)
    if _is_typedef_compatible_cpp_sig("ns::helper(int*)", rec_const_int):
        raise AssertionError("Self-test #24a (`const int*` vs `int*` typedef guard) falsely matched!")
    rec_typedef_const = SuRecord("t.o", "t.cpp:2:1", "void ns::helper(const MyIntAlias*)", 32, "static", False)
    if not _is_typedef_compatible_cpp_sig("ns::helper(int const*)", rec_typedef_const):
        raise AssertionError("Self-test #24b (`const MyIntAlias*` vs `int const*`) failed to match!")
    if _is_typedef_compatible_cpp_sig("ns::helper(int*)", rec_typedef_const):
        raise AssertionError("Self-test #24c (`const MyIntAlias*` vs non-const `int*`) falsely matched!")
    if _is_valid_demangled_output("_Z12partial_wrapPv", "partial_wrap(_ZdlPv)"):
        raise AssertionError("Self-test #24d (`partial_wrap(_ZdlPv)`) failed to reject unresolved operator token!")

    with tempfile.TemporaryDirectory() as raw_td24:
        # Build dir nested inside a parent `/src/` path + mismatched `cheetah/Release` vs `cheetah_internal_static/Debug`
        nested_bdir = Path(raw_td24) / "workspace" / "src" / "cheetah_build"
        _compile_fixture(
            nested_bdir,
            "extern \"C\" int cheetah_plan_encode(int x) { return x + 1; }\n",
            cxx_cmd=cxx_cmd,
        )
        (nested_bdir / "cheetah_isa_manifest.json").write_text(
            json.dumps({"tiers": {"baseline": ["src/fixture.cpp"]}}),
            encoding="utf-8",
        )
        ok24p, _, errs24p, _ = audit_worker_stacks(nested_bdir, FROZEN_MAX_WORKER_STACK_BYTES)
        if not ok24p:
            raise AssertionError(f"Self-test #24e (parent `/src/` path manifest check) failed: {errs24p}")

        # Move `cheetah` to `Release` and copy to `cheetah_internal_static/Debug` (mismatched configs -> MUST FAIL!)
        (nested_bdir / "CMakeCache.txt").write_text("BUILD_SHARED_LIBS:BOOL=ON\nCHEETAH_BUILD_TESTS:BOOL=ON\n", encoding="utf-8")
        rel24 = nested_bdir / "CMakeFiles" / "cheetah.dir" / "Release" / "src"
        dbg24 = nested_bdir / "CMakeFiles" / "cheetah_internal_static.dir" / "Debug" / "src"
        rel24.mkdir(parents=True, exist_ok=True)
        dbg24.mkdir(parents=True, exist_ok=True)
        for f24 in list((nested_bdir / "CMakeFiles" / "cheetah.dir" / "src").glob("fixture.cpp.*")):
            shutil.copy2(str(f24), str(dbg24 / f24.name))
            shutil.move(str(f24), str(rel24 / f24.name))
        ok24f, _, errs24f, _ = audit_worker_stacks(nested_bdir, FROZEN_MAX_WORKER_STACK_BYTES)
        if ok24f or not any("cheetah_internal_static/Release" in e for e in errs24f):
            raise AssertionError(
                f"Self-test #24f (mismatched Release vs Debug required targets) failed: ok={ok24f}, errs={errs24f}"
            )

    print(
        f"[PASS] verify_worker_stack.py --self-test ({target_arch}, CC={' '.join(cc_cmd)}, CXX={' '.join(cxx_cmd)}): "
        "all 24 positive & negative call-graph, recursion D_max+1, strict .su signature/const/clone/NEON, "
        "fail-closed readelf/demangler, proven-only table slot, CFG fixed-point switch, per-callsite indirect, "
        "CMake per-config target/manifest, ELF alias, D0->D2, VLA, and ratchet self-tests passed!"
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
