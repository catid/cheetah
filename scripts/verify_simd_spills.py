#!/usr/bin/env python3
"""Fail-closed Hot-Loop SIMD Vector Stack-Spill Detector for Cheetah.

Disassembles compiled SIMD kernel object/library binaries via architecture-aware
`objdump -d` / `llvm-objdump -d` selection and enforces ZERO compiler vector-register
stack spills inside call-free backward-branch hot loops across:
  - x86-64 AVX-512 (`%zmm0..%zmm31` stack-frame stores + reloads / EVEX memory ops
    referencing `[%rsp + disp]` or frame-pointer `[%rbp + disp]`).
  - ARM64 / AArch64 NEON (`q0..q31` `str`/`stp` + `ldr`/`ldp` 128-bit vector spills)
    and SVE/SVE2 (`z0..z31` / `p0..p15` scalable vector & predicate stack accesses)
    referencing `[sp, ...]` or frame-pointer `[x29/fp, ...]`.

For fixed-width x86-64 `%zmm` and ARM64 NEON `q0..q31` stack slots, distinguishes
genuine compiler register-allocator spill/reload slots (slots that are BOTH written
and read within the same call-free loop) from the benign patterns below — while
applying a stricter zero-tolerance rule to ARM64 SVE/SVE2 (`z0..z31` / `p0..p15`),
where ANY single in-loop scalable vector or predicate stack read or write is rejected:
  - Function prologue/epilogue callee-saved register saves/restores outside loops,
  - `-fomit-frame-pointer` general-purpose pointer usage of `%rbp` / `x29` when the
    function prologue never establishes `%rbp` from `%rsp` (or `x29`/`fp` from `sp`),
  - Read-only precomputed constant LUT tables staged on the stack prior to the loop,
  - Write-only stack array initialization loops,
  - Scalar stack-argument broadcasts (`vpbroadcastb/w/d/q`), and
  - Non-stack pointer loads/stores (`(%rdi)`, `(%rsi)`, `[x0]`, etc.).
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import platform
import re
import shutil
import struct
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

FROZEN_MAX_SPILLS = 0
EM_X86_64 = 62
EM_AARCH64 = 183
MACHO_MH_MAGIC_64 = 0xFEEDFACF
MACHO_MH_CIGAM_64 = 0xCFFAEDFE
MACHO_FAT_MAGIC = 0xCAFEBABE
MACHO_FAT_CIGAM = 0xBEBAFECA
MACHO_FAT_MAGIC_64 = 0xCAFEBABF
MACHO_FAT_CIGAM_64 = 0xBFBAFECA
MACHO_CPU_TYPE_X86_64 = 0x01000007
MACHO_CPU_TYPE_ARM64 = 0x0100000C

FUNC_HDR_RE = re.compile(r"^([0-9a-fA-F]+)\s+<(.+)>:\s*$")
MACHO_FUNC_HDR_RE = re.compile(r"^([_A-Za-z$][\w$.<>:, ()*&~+-]*):\s*$")
INSN_RE = re.compile(
    r"^\s*([0-9a-fA-F]+):\s+(?:[0-9a-fA-F]{2,8}\s+)+\s*([a-zA-Z0-9_.]+)\s*(.*)$"
)
# Also support llvm-objdump lines without raw hex bytes (`   1040: stp q20, q21, [sp, #64]`)
INSN_NOHEX_RE = re.compile(r"^\s*([0-9a-fA-F]+):\s+([a-zA-Z][a-zA-Z0-9_.]*)\s+(.*)$")

X86_BR_TARGET_RE = re.compile(r"(?:^|[\s,])(?:0x)?([0-9a-fA-F]+)\s+<")
ARM64_BR_TARGET_RE = re.compile(r"(?:^|[\s,])(?:0x)?([0-9a-fA-F]+)\s*<")

# Unindexed stack slot in AT&T syntax: `0x40(%rsp)`, `-0x2b0(%rbp)`, `(%rsp)` (no index reg!)
X86_ATT_SLOT_RE = re.compile(r"(-?0x[0-9a-fA-F]+|-?\d+)?\(\s*(%rsp|%rbp)\s*\)")
# Unindexed stack slot in Intel syntax: `[rsp + 0x40]`, `[rbp - 688]`, `[rsp]`
X86_INTEL_SLOT_RE = re.compile(
    r"\[\s*(rsp|rbp)\s*(?:([+-])\s*(0x[0-9a-fA-F]+|\d+))?\s*\]", re.IGNORECASE
)

# ARM64 stack memory operand: `[sp]`, `[sp, #64]`, `[sp, #0x40]`, `[x29, #-32]`, `[fp, #16]`,
# plus SVE VL/PL-scaled stack offsets `[sp, #3, mul vl]`, `[x29, #-2, mul vl]`.
ARM64_SLOT_RE = re.compile(
    r"\[\s*(sp|x29|fp)\s*(?:,\s*#?(-?0x[0-9a-fA-F]+|-?\d+)(\s*,\s*mul\s+vl)?)?\s*\]",
    re.IGNORECASE,
)
ARM64_QREG_RE = re.compile(r"\bq(?:[0-9]|[12][0-9]|3[01])\b", re.IGNORECASE)
ARM64_ZREG_RE = re.compile(r"\bz(?:[0-9]|[12][0-9]|3[01])(?:\.[bhsdq])?\b", re.IGNORECASE)
ARM64_PREG_RE = re.compile(r"\bp(?:[0-9]|1[0-5])(?:/[zm]|\.[bhsdq])?\b", re.IGNORECASE)


@dataclass(frozen=True)
class SpillSite:
    obj_name: str
    func_name: str
    loop_start: int
    loop_end: int
    addr: int
    arch: str
    rw: str
    slot_desc: str
    insn_text: str


def _parse_int_offset(raw: Optional[str], sign: str = "+") -> int:
    if not raw:
        return 0
    s = raw.strip()
    val = int(s, 16) if s.lower().startswith(("-0x", "+0x", "0x")) else int(s, 10)
    return -val if sign == "-" else val


def detect_arch_from_disasm(asm_text: str) -> str:
    head = asm_text[:4096].lower()
    if "aarch64" in head or "arm64" in head:
        return "arm64"
    if "x86-64" in head or "x86_64" in head:
        return "x86_64"
    # Fallback heuristic on instruction registers / mnemonics (including Mach-O --macho output)
    if (
        "%rsp" in asm_text
        or "%rbp" in asm_text
        or "%zmm" in asm_text
        or "%ymm" in asm_text
        or "%xmm" in asm_text
    ):
        return "x86_64"
    if (
        re.search(
            r"\b(?:stp|ldp|cbnz|cbz|tbz|tbnz|retab|retaa|b\.(?:eq|ne|lt|le|gt|ge|lo|ls|hi|hs|cc|cs|mi|pl))\b",
            asm_text,
            re.IGNORECASE,
        )
        or re.search(r"\b[qvz](?:[0-9]|[12][0-9]|3[01])(?:\.[0-9]*[bhsdq])?\b", asm_text, re.IGNORECASE)
        or "[sp" in asm_text.lower()
        or "[x29" in asm_text.lower()
    ):
        return "arm64"
    return "x86_64"


def _function_establishes_frame_pointer(
    arch: str, fn_insns: Sequence[Tuple[int, str, str]]
) -> bool:
    """Return True iff the function establishes %rbp from %rsp (x86-64) or x29/fp from sp (ARM64)."""
    if arch == "x86_64":
        for _, mnem, ops in fn_insns:
            lm = mnem.lower()
            if lm == "enter":
                return True
            if lm in ("mov", "movq", "lea", "leaq"):
                # AT&T: `mov %rsp,%rbp` or `lea -0x80(%rsp),%rbp`
                if re.search(r"%rsp\b.*,\s*%rbp\s*$", ops, re.IGNORECASE):
                    return True
                # Intel: `mov rbp, rsp` or `lea rbp, [rsp - 128]`
                if re.search(r"^\s*rbp\s*,.*\brsp\b", ops, re.IGNORECASE):
                    return True
        return False
    for _, mnem, ops in fn_insns:
        lm = mnem.lower()
        if lm in ("mov", "add", "sub"):
            if re.search(r"^\s*(?:x29|fp)\s*,\s*sp\b", ops, re.IGNORECASE):
                return True
    return False


def _extract_x86_zmm_stack_access(
    mnem: str, ops: str, allow_rbp: bool = True
) -> Optional[Tuple[str, Tuple[str, int]]]:
    """Return (W|R, (base_reg, byte_disp)) if instruction accesses a %zmm stack spill slot."""
    low_ops = ops.lower()
    if "zmm" not in low_ops:
        return None
    low_mnem = mnem.lower()
    # Scalar argument broadcasts from stack (`vpbroadcastb/w/d/q 0x40(%rsp), %zmm0`) are NOT vector spills
    if low_mnem.startswith("vpbroadcast"):
        return None

    att_m = X86_ATT_SLOT_RE.search(ops)
    if att_m:
        base = att_m.group(2).lower().lstrip("%")
        if base == "rbp" and not allow_rbp:
            return None
        disp = _parse_int_offset(att_m.group(1))
        slot = (base, disp)
        parts = [p.strip() for p in ops.split(",")]
        # In AT&T syntax, destination is the LAST operand
        if X86_ATT_SLOT_RE.search(parts[-1]):
            if low_mnem.startswith((
                "vmovdqa", "vmovdqu", "vmovaps", "vmovups", "vmovapd", "vmovupd",
                "vextracti", "vextractf", "vpcompress", "vcompress",
            )):
                return ("W", slot)
            return None
        return ("R", slot)

    intel_m = X86_INTEL_SLOT_RE.search(ops)
    if intel_m:
        base = intel_m.group(1).lower()
        if base == "rbp" and not allow_rbp:
            return None
        sign = intel_m.group(2) or "+"
        disp = _parse_int_offset(intel_m.group(3), sign)
        slot = (base, disp)
        parts = [p.strip() for p in ops.split(",")]
        # In Intel syntax, destination is the FIRST operand
        if X86_INTEL_SLOT_RE.search(parts[0]):
            if low_mnem.startswith((
                "vmovdqa", "vmovdqu", "vmovaps", "vmovups", "vmovapd", "vmovupd",
                "vextracti", "vextractf", "vpcompress", "vcompress",
            )):
                return ("W", slot)
            return None
        return ("R", slot)

    return None


def _extract_arm64_q_stack_access(
    mnem: str, ops: str, allow_fp: bool = True
) -> Optional[Tuple[str, List[Tuple[str, int]]]]:
    """Return (W|R, [(base_tag, disp), ...]) for ARM64 Q/SVE-Z/SVE-P stack spill loads/stores."""
    low_mnem = mnem.lower()
    is_store = low_mnem in ("str", "stur", "stp") or bool(
        re.fullmatch(r"st(?:nt)?1[bhwd]", low_mnem)
    )
    is_load = low_mnem in ("ldr", "ldur", "ldp") or bool(
        re.fullmatch(r"ld(?:nt|ff|nf)?1(?:s?[bhwd]|rq[bhwd]|ro[bhwd])", low_mnem)
    )
    if not (is_store or is_load):
        return None
    has_q = bool(ARM64_QREG_RE.search(ops))
    has_z = bool(ARM64_ZREG_RE.search(ops))
    # For `st1*`/`ld1*`, SVE always specifies a governing predicate `pN` PLUS a `zN` vector; only
    # bare `str pN, [sp, ...]` / `ldr pN, [sp, ...]` (where `has_z` is False) is a predicate spill.
    has_p = (not has_z) and (not has_q) and low_mnem in ("str", "ldr") and bool(ARM64_PREG_RE.search(ops))
    if not (has_q or has_z or has_p):
        return None
    sm = ARM64_SLOT_RE.search(ops)
    if not sm:
        return None
    base = sm.group(1).lower()
    if base == "fp":
        base = "x29"
    if base == "x29" and not allow_fp:
        return None
    disp = _parse_int_offset(sm.group(2))
    is_mul_vl = bool(sm.group(3))
    if has_p:
        slot_base = f"{base}_pl" if (is_mul_vl and disp != 0) else f"{base}_p"
        slots = [(slot_base, disp)]
    elif has_z:
        slot_base = f"{base}_z_vl" if (is_mul_vl and disp != 0) else f"{base}_z"
        slots = [(slot_base, disp)]
    elif has_q and low_mnem in ("stp", "ldp"):
        q_regs = ARM64_QREG_RE.findall(ops)
        slots = [(base, disp), (base, disp + 16)] if len(q_regs) >= 2 else [(base, disp)]
    else:
        slots = [(base, disp)]
    rw = "W" if is_store else "R"
    return (rw, slots)


SECTION_BANNER_RE = re.compile(
    r"^(?:Contents of\s+\(([A-Za-z0-9_]+,[A-Za-z0-9_.$]+)\)\s+section"
    r"|\(([A-Za-z0-9_]+,[A-Za-z0-9_.$]+)\)\s+section"
    r"|Disassembly of section\s+(.+?):)\s*$"
)
ARCHIVE_OR_FILE_BANNER_RE = re.compile(
    r"^(?:Archive\s*:.*|.+:\s+file format\s+.+|.+\([^()]+\.(?:o|obj)\):)\s*$",
    re.IGNORECASE,
)
MACHO_FILETYPE_RE = re.compile(
    r"\b(OBJECT|EXECUTE|DYLIB|BUNDLE|PRELOAD|KEXT_BUNDLE|DYLINKER|FVMLIB|CORE|DSYM)\b"
)
X86_ONLY_BASELINE_MANIFEST_SRCS: Set[str] = {
    "src/internal/regime0/regime0_direct.cpp",
    "src/internal/regime1/regime1_gf256_lch.cpp",
    "src/internal/regime2b/regime2b_tower_lch.cpp",
    "src/internal/regime0/regime0_direct_avx512.cpp",
    "src/internal/regime1/regime1_gf256_lch_avx512.cpp",
    "src/internal/regime2b/regime2b_tower_lch_avx512.cpp",
}


def match_section_banner(line: str) -> Optional[str]:
    m = SECTION_BANNER_RE.match(line.strip())
    if not m:
        return None
    return (m.group(1) or m.group(2) or m.group(3) or "").strip()


def _is_macho_func_header(line: str, obj_name: str = "") -> Optional[str]:
    m = MACHO_FUNC_HDR_RE.match(line)
    if not m:
        return None
    cand = m.group(1).strip()
    low = cand.lower()
    obj_base = Path(obj_name.split("[")[0]).name.lower() if obj_name else ""
    if (
        "/" in cand
        or "\\" in cand
        or low.startswith("disassembly of ")
        or low.startswith("contents of ")
        or low.startswith("archive ")
        or low.endswith(" section")
        or low in ("section",)
        or "(architecture " in low
        or "file format " in low
        or low.endswith((".o", ".obj", ".a", ".so", ".dylib", ".dll", ".exe"))
        or ".so." in low
        or (obj_base and low == obj_base)
    ):
        return None
    return cand


def enumerate_macho_exec_sections(
    objdump_bin: str, target_path: Path, arch: str
) -> Tuple[List[Tuple[str, str]], int, Set[str], List[str]]:
    """Enumerate all non-empty executable Mach-O sections in slice `arch` via `--private-headers`.

    Returns `(unique_seg_sect_pairs, total_exec_section_instances, linker_stub_sections, errors)`.
    """
    cmd = [objdump_bin, "--macho", f"--arch={arch}", "--private-headers", str(target_path)]
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        return [], 0, set(), [
            f"`{' '.join(cmd)}` failed (rc={proc.returncode}): {proc.stderr.strip()}"
        ]

    instances: List[Tuple[str, str, str, str]] = []
    enum_errs: List[str] = []
    cur_filetype = ""
    seg_initprot = ""
    in_section = False
    sec_name = ""
    seg_name = ""
    sec_size = 0
    sec_type = ""
    sec_attrs = ""

    def flush_sec() -> None:
        nonlocal in_section, sec_name, seg_name, sec_size, sec_type, sec_attrs
        if not in_section:
            return
        in_section = False
        if sec_size > 0 and seg_name and sec_name:
            has_insn_attr = (
                "PURE_INSTRUCTIONS" in sec_attrs or "SOME_INSTRUCTIONS" in sec_attrs
            )
            sec_low = sec_name.lower()
            is_code_or_stub_named = (
                sec_low.startswith("__text")
                or "code" in sec_low
                or "stub" in sec_low
                or sec_type == "S_SYMBOL_STUBS"
            )
            if has_insn_attr:
                instances.append((seg_name, sec_name, cur_filetype, sec_type))
            elif (
                (cur_filetype not in ("OBJECT", "") and "x" in seg_initprot)
                or (cur_filetype == "OBJECT" and (seg_name == "__TEXT" or is_code_or_stub_named))
            ):
                # Standard Mach-O `__TEXT` read-only data / unwind / literal sections reside in
                # `__TEXT` without instruction attributes. Reject code/stub-named sections first,
                # never grant a blanket `S_COALESCED` or prefix exemption, and allow only exact
                # known Darwin non-code metadata section names.

                exact_noncode_names = {
                    "__cstring",
                    "__const",
                    "__unwind_info",
                    "__eh_frame",
                    "__gcc_except_tab",
                    "__ustring",
                    "__oslogstring",
                    "__info_plist",
                    "__literal4",
                    "__literal8",
                    "__literal16",
                    "__objc_classname",
                    "__objc_methname",
                    "__objc_methtype",
                    "__objc_classrefs",
                    "__objc_superrefs",
                    "__objc_selrefs",
                    "__objc_protorefs",
                    "__objc_classlist",
                    "__objc_nlclslist",
                    "__objc_catlist",
                    "__objc_nlcatlist",
                    "__objc_protolist",
                    "__objc_imageinfo",
                    "__objc_const",
                    "__swift5_typeref",
                    "__swift5_reflstr",
                    "__swift5_fieldmd",
                    "__swift5_assocty",
                    "__swift5_proto",
                    "__swift5_protos",
                    "__swift5_types",
                    "__swift5_builtin",
                    "__swift5_capture",
                    "__swift5_mpenum",
                    "__swift5_acfuncs",
                    "__dof_magmalloc",
                    "__rodata",
                }
                if is_code_or_stub_named or sec_name not in exact_noncode_names:
                    enum_errs.append(
                        f"{target_path.name}[{arch}]: executable segment section "
                        f"({seg_name},{sec_name}) lacks PURE_INSTRUCTIONS/SOME_INSTRUCTIONS"
                    )
        sec_name = ""
        seg_name = ""
        sec_size = 0
        sec_type = ""
        sec_attrs = ""

    for raw_ln in proc.stdout.splitlines():
        s = raw_ln.strip()
        if not s:
            continue
        if s.startswith(("Archive :", "Mach header", "Load command ")):
            flush_sec()
            if s.startswith("Load command "):
                seg_initprot = ""
            continue
        if s.startswith("MH_MAGIC"):
            m_ft = MACHO_FILETYPE_RE.search(s)
            if m_ft:
                cur_filetype = m_ft.group(1)
            continue
        if s == "Section":
            flush_sec()
            in_section = True
            continue
        if not in_section:
            if s.startswith("initprot "):
                seg_initprot = s.split(None, 1)[1].strip().lower()
            continue
        if s.startswith("sectname "):
            sec_name = s.split(None, 1)[1].strip()
        elif s.startswith("segname "):
            seg_name = s.split(None, 1)[1].strip()
        elif s.startswith("size "):
            val_s = s.split(None, 1)[1].strip()
            try:
                sec_size = int(val_s, 0)
            except ValueError:
                sec_size = 0
        elif s.startswith("type "):
            sec_type = s.split(None, 1)[1].strip()
        elif s.startswith("attributes "):
            sec_attrs = s.split(None, 1)[1].strip()

    flush_sec()
    unique_pairs = list(dict.fromkeys((seg, sect) for (seg, sect, _, _) in instances))
    linker_stubs: Set[str] = set()
    for seg, sect, ftype, stype in instances:
        if ftype in ("EXECUTE", "DYLIB", "BUNDLE") and (
            stype == "S_SYMBOL_STUBS"
            or sect in ("__stubs", "__stub_helper", "__objc_stubs", "__auth_stubs")
        ):
            linker_stubs.add(f"{seg},{sect}")
    return unique_pairs, len(instances), linker_stubs, enum_errs


def disassemble_macho_slice(
    objdump_bin: str,
    target_path: Path,
    arch: str,
    decode_flags: Sequence[str] = (),
    demangle: bool = False,
    preserve_decode_flags: bool = False,
) -> Tuple[str, List[Tuple[str, str]], int, Set[str], List[str]]:
    """Disassemble every non-empty executable Mach-O section in slice `arch` explicitly."""
    unique_pairs, total_instances, linker_stubs, enum_errs = enumerate_macho_exec_sections(
        objdump_bin, target_path, arch
    )
    if enum_errs or not unique_pairs:
        return "", unique_pairs, total_instances, linker_stubs, enum_errs
    sec_args = [f"--section={seg},{sect}" for (seg, sect) in unique_pairs]
    extra = ["-C"] if demangle else []
    cmd = [
        objdump_bin,
        "--macho",
        "--no-symbolic-operands",
        *decode_flags,
        f"--arch={arch}",
        *sec_args,
        *extra,
        str(target_path),
    ]
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0 and decode_flags and not preserve_decode_flags:
        cmd_fb = [
            objdump_bin,
            "--macho",
            "--no-symbolic-operands",
            f"--arch={arch}",
            *sec_args,
            *extra,
            str(target_path),
        ]
        proc = subprocess.run(
            cmd_fb,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    if proc.returncode != 0:
        return "", unique_pairs, total_instances, linker_stubs, [
            f"`{' '.join(cmd)}` failed (rc={proc.returncode}): {proc.stderr.strip()}"
        ]
    return proc.stdout, unique_pairs, total_instances, linker_stubs, []


def analyze_disassembly_stats(
    asm_text: str,
    obj_name: str = "<mem>",
    arch_hint: Optional[str] = None,
    require_section_banner: bool = False,
    expected_exec_sections: Optional[int] = None,
    linker_stub_sections: Optional[Set[str]] = None,
    section_errors_out: Optional[List[str]] = None,
) -> Tuple[List[SpillSite], int, int]:
    arch = arch_hint if arch_hint in ("x86_64", "arm64") else detect_arch_from_disasm(asm_text)
    spills: List[SpillSite] = []
    func_count = 0
    insn_count = 0

    in_exec_section = not require_section_banner
    cur_sec_label: Optional[str] = None
    sec_func_count = 0
    sec_insn_count = 0
    seen_exec_sections = 0

    cur_func: Optional[str] = None
    fn_insns: List[Tuple[int, str, str]] = []

    def flush_func() -> None:
        nonlocal func_count, insn_count, sec_func_count, sec_insn_count
        if not cur_func or not fn_insns:
            return
        func_count += 1
        insn_count += len(fn_insns)
        sec_func_count += 1
        sec_insn_count += len(fn_insns)
        f_start = fn_insns[0][0]
        uses_frame_ptr = _function_establishes_frame_pointer(arch, fn_insns)
        loops: List[Tuple[int, int]] = []

        def _resolve_target_token(tok: str) -> Optional[int]:
            clean = tok.strip().lstrip("$#")
            if not clean:
                return None
            if re.fullmatch(r"(?:0x)?[0-9a-fA-F]+", clean):
                return int(clean, 16)
            sym_tok = clean.strip("<>")
            cands = {cur_func}
            if cur_func.startswith("_") and len(cur_func) > 1:
                cands.add(cur_func[1:])
            else:
                cands.add("_" + cur_func)
            if sym_tok in cands:
                return f_start
            m_off = re.match(r"^(.+?)\+(0x[0-9a-fA-F]+|\d+)$", sym_tok)
            if m_off and m_off.group(1) in cands:
                off_s = m_off.group(2)
                off_v = int(off_s, 16) if off_s.lower().startswith("0x") else int(off_s, 10)
                return f_start + off_v
            return None

        for addr, mnem, ops in fn_insns:
            lm = mnem.lower()
            if arch == "x86_64":
                if lm.startswith("j"):
                    if not ops.startswith("*"):
                        m = X86_BR_TARGET_RE.search(ops)
                        if m:
                            tgt: Optional[int] = int(m.group(1), 16)
                        else:
                            first_tok = ops.split()[0] if ops.split() else ""
                            tgt = _resolve_target_token(first_tok)
                        if tgt is not None and f_start <= tgt < addr:
                            loops.append((tgt, addr))
            else:
                if lm in ("b", "cbz", "cbnz", "tbz", "tbnz") or lm.startswith("b."):
                    m = ARM64_BR_TARGET_RE.search(ops)
                    if m:
                        tgt = int(m.group(1), 16)
                    else:
                        toks = [t.strip() for t in ops.split(",")]
                        last_tok = toks[-1].split()[0] if toks and toks[-1].split() else ""
                        tgt = _resolve_target_token(last_tok)
                    if tgt is not None and f_start <= tgt < addr:
                        loops.append((tgt, addr))

        if not loops:
            return

        seen_addr_rw: Set[Tuple[int, str]] = set()
        for lo, hi in loops:
            # Skip outer driver loops that make subroutine calls (`call`/`bl`/`blr`)
            has_subroutine_call = False
            for a, mn, _ in fn_insns:
                if lo <= a <= hi:
                    lmn = mn.lower()
                    if arch == "x86_64" and lmn in ("call", "callq"):
                        has_subroutine_call = True
                        break
                    if arch == "arm64" and lmn in ("bl", "blr"):
                        has_subroutine_call = True
                        break
            if has_subroutine_call:
                continue

            w_slots: Set[Tuple[str, int]] = set()
            r_slots: Set[Tuple[str, int]] = set()
            inloop_sve_slots: Set[Tuple[str, int]] = set()
            candidates: List[Tuple[int, str, str, List[Tuple[str, int]], str]] = []

            for a, mn, ops in fn_insns:
                if not (lo <= a <= hi):
                    continue
                if arch == "x86_64":
                    acc = _extract_x86_zmm_stack_access(mn, ops, allow_rbp=uses_frame_ptr)
                    if acc is not None:
                        rw, sl = acc
                        if rw == "W":
                            w_slots.add(sl)
                        else:
                            r_slots.add(sl)
                        candidates.append((a, mn, ops, [sl], rw))
                else:
                    acc_a = _extract_arm64_q_stack_access(mn, ops, allow_fp=uses_frame_ptr)
                    if acc_a is not None:
                        rw, sls = acc_a
                        for sl in sls:
                            if rw == "W":
                                w_slots.add(sl)
                            else:
                                r_slots.add(sl)
                            if sl[0].endswith(("_z", "_z_vl", "_p", "_pl")):
                                inloop_sve_slots.add(sl)
                        candidates.append((a, mn, ops, sls, rw))

            # Fixed-width %zmm / NEON Q slots require an in-loop write+read pair (`w_slots & r_slots`),
            # whereas any single in-loop SVE scalable Z/P stack access (`inloop_sve_slots`) fails closed.
            spilled_slots = (w_slots & r_slots) | inloop_sve_slots
            if not spilled_slots:
                continue

            for a, mn, ops, sls, rw in candidates:
                hit_sls = [sl for sl in sls if sl in spilled_slots]
                if hit_sls and (a, rw) not in seen_addr_rw:
                    seen_addr_rw.add((a, rw))
                    base_r, disp_b = hit_sls[0]
                    slot_s = f"[{base_r}{disp_b:+d}]"
                    spills.append(
                        SpillSite(
                            obj_name=obj_name,
                            func_name=cur_func,
                            loop_start=lo,
                            loop_end=hi,
                            addr=a,
                            arch=arch,
                            rw=rw,
                            slot_desc=slot_s,
                            insn_text=f"{mn} {ops}".strip(),
                        )
                    )

    def close_section() -> None:
        nonlocal cur_func, fn_insns, cur_sec_label
        flush_func()
        cur_func = None
        fn_insns = []
        if cur_sec_label is not None:
            if (sec_func_count == 0 or sec_insn_count == 0) and section_errors_out is not None:
                section_errors_out.append(
                    f"{obj_name}: executable section ({cur_sec_label}) has "
                    f"funcs={sec_func_count}, insns={sec_insn_count} — refusing blind pass"
                )
            cur_sec_label = None

    unheaded_errs = 0
    for line in asm_text.splitlines():
        if ARCHIVE_OR_FILE_BANNER_RE.match(line):
            close_section()
            if require_section_banner:
                in_exec_section = False
            continue
        sec_lbl = match_section_banner(line)
        if sec_lbl is not None:
            close_section()
            in_exec_section = True
            cur_sec_label = sec_lbl
            seen_exec_sections += 1
            sec_func_count = 0
            sec_insn_count = 0
            if linker_stub_sections and sec_lbl in linker_stub_sections:
                cur_func = sec_lbl.split(",")[-1]
                fn_insns = []
            continue
        fm = FUNC_HDR_RE.match(line)
        if fm:
            flush_func()
            in_exec_section = True
            cur_func = fm.group(2).strip()
            fn_insns = []
            continue
        if in_exec_section:
            mf = _is_macho_func_header(line, obj_name=obj_name)
            if mf is not None:
                flush_func()
                cur_func = mf
                fn_insns = []
                continue
        im = INSN_RE.match(line) or INSN_NOHEX_RE.match(line)
        if im:
            if cur_func is None:
                if in_exec_section and section_errors_out is not None:
                    unheaded_errs += 1
                    if unheaded_errs <= 5:
                        section_errors_out.append(
                            f"{obj_name}: instruction outside recognized function header "
                            f"in ({cur_sec_label or 'unknown'}): {line.strip()}"
                        )
                continue
            fn_insns.append((int(im.group(1), 16), im.group(2), im.group(3)))

    close_section()
    if (
        expected_exec_sections is not None
        and seen_exec_sections != expected_exec_sections
        and section_errors_out is not None
    ):
        section_errors_out.append(
            f"{obj_name}: disassembled {seen_exec_sections}/{expected_exec_sections} executable sections"
        )
    return spills, func_count, insn_count


def analyze_disassembly_text(
    asm_text: str, obj_name: str = "<mem>", arch_hint: Optional[str] = None
) -> List[SpillSite]:
    spills, _, _ = analyze_disassembly_stats(asm_text, obj_name=obj_name, arch_hint=arch_hint)
    return spills


def is_simd_kernel_object(path: Path) -> bool:
    s = str(path).replace("\\", "/")
    if "CompilerId" in s or "CMakeScratch" in s:
        return False
    parts = path.parts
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
    name = path.name
    return ("kernels_" in name or "_kernels" in name) and name.endswith((".o", ".obj"))


def detect_elf_machine_bytes(raw: bytes) -> Optional[int]:
    """Extract ELF e_machine from an ELF object/shared library or static `.a` archive."""
    if len(raw) >= 20 and raw[:4] == b"\x7fELF":
        endian = "<" if raw[5] == 1 else (">" if raw[5] == 2 else None)
        if endian is not None:
            return int(struct.unpack(endian + "H", raw[18:20])[0])
    if raw[:8] == b"!<arch>\n":
        idx = raw.find(b"\x7fELF", 8)
        if idx >= 0 and idx + 20 <= len(raw):
            endian = "<" if raw[idx + 5] == 1 else (">" if raw[idx + 5] == 2 else None)
            if endian is not None:
                return int(struct.unpack(endian + "H", raw[idx + 18 : idx + 20])[0])
    return None


def detect_elf_machine(path: Path) -> Optional[int]:
    try:
        with path.open("rb") as f:
            head = f.read(2 * 1024 * 1024)
        return detect_elf_machine_bytes(head)
    except OSError:
        return None


def objdump_candidates_for_machine(
    e_machine: Optional[int], host_machine: Optional[str] = None
) -> Tuple[str, ...]:
    hm = (host_machine if host_machine is not None else platform.machine()).lower()
    llvm_cands = (
        "llvm-objdump-20",
        "llvm-objdump-19",
        "llvm-objdump-18",
        "llvm-objdump-17",
        "llvm-objdump",
    )
    if e_machine == EM_AARCH64:
        if hm in ("aarch64", "arm64"):
            return ("objdump", "aarch64-linux-gnu-objdump") + llvm_cands
        # Cross-arch (e.g. x86_64 host auditing cross-compiled ARM64 ELF): NEVER select host GNU objdump!
        return ("aarch64-linux-gnu-objdump",) + llvm_cands
    if e_machine == EM_X86_64:
        if hm in ("x86_64", "amd64"):
            return ("objdump", "x86_64-linux-gnu-objdump") + llvm_cands
        return ("x86_64-linux-gnu-objdump",) + llvm_cands
    return llvm_cands + ("objdump",)


def detect_macho_cputypes_bytes(raw: bytes) -> Optional[Set[int]]:
    if len(raw) >= 8:
        magic_le = struct.unpack("<I", raw[:4])[0]
        magic_be = struct.unpack(">I", raw[:4])[0]
        if magic_le == MACHO_MH_MAGIC_64:
            return {struct.unpack("<I", raw[4:8])[0]}
        if magic_be == MACHO_MH_MAGIC_64:
            return {struct.unpack(">I", raw[4:8])[0]}
        if magic_be == MACHO_FAT_MAGIC:
            nfat = struct.unpack(">I", raw[4:8])[0]
            if 0 < nfat <= 16 and len(raw) >= 8 + nfat * 20:
                return {struct.unpack(">I", raw[8 + i * 20 : 12 + i * 20])[0] for i in range(nfat)}
            return set()
        if magic_be == MACHO_FAT_CIGAM:
            nfat = struct.unpack("<I", raw[4:8])[0]
            if 0 < nfat <= 16 and len(raw) >= 8 + nfat * 20:
                return {struct.unpack("<I", raw[8 + i * 20 : 12 + i * 20])[0] for i in range(nfat)}
            return set()
        if magic_be == MACHO_FAT_MAGIC_64:
            nfat = struct.unpack(">I", raw[4:8])[0]
            if 0 < nfat <= 16 and len(raw) >= 8 + nfat * 32:
                return {struct.unpack(">I", raw[8 + i * 32 : 12 + i * 32])[0] for i in range(nfat)}
            return set()
        if magic_be == MACHO_FAT_CIGAM_64:
            nfat = struct.unpack("<I", raw[4:8])[0]
            if 0 < nfat <= 16 and len(raw) >= 8 + nfat * 32:
                return {struct.unpack("<I", raw[8 + i * 32 : 12 + i * 32])[0] for i in range(nfat)}
            return set()
    if raw[:8] == b"!<arch>\n":
        cputypes: Set[int] = set()
        le_sig = struct.pack("<I", MACHO_MH_MAGIC_64)
        pos = 8
        while True:
            idx = raw.find(le_sig, pos)
            if idx < 0 or idx + 8 > len(raw):
                break
            cputypes.add(struct.unpack("<I", raw[idx + 4 : idx + 8])[0])
            pos = idx + 8
        if cputypes:
            return cputypes
    return None


def detect_macho_arches(path: Path) -> Optional[Tuple[List[str], Set[int]]]:
    try:
        with path.open("rb") as f:
            head = f.read(2 * 1024 * 1024)
    except OSError:
        return None
    mc = detect_macho_cputypes_bytes(head)
    if mc is None:
        return None
    arches: List[str] = []
    unknown: Set[int] = set()
    if MACHO_CPU_TYPE_X86_64 in mc:
        arches.append("x86_64")
    if MACHO_CPU_TYPE_ARM64 in mc:
        arches.append("arm64")
    for ct in mc:
        if ct not in (MACHO_CPU_TYPE_X86_64, MACHO_CPU_TYPE_ARM64):
            unknown.add(ct)
    return arches, unknown


def find_objdump_for_target(
    path: Path, objdump_override: Optional[str] = None
) -> str:
    if objdump_override:
        found = shutil.which(objdump_override)
        if found:
            return found
        p = Path(objdump_override)
        if p.is_file():
            return str(p)
        raise RuntimeError(f"Requested --objdump binary not found: {objdump_override!r}")

    macho_info = detect_macho_arches(path)
    if macho_info is not None:
        llvm_cands: Tuple[str, ...] = (
            "llvm-objdump-20",
            "llvm-objdump-19",
            "llvm-objdump-18",
            "llvm-objdump-17",
            "llvm-objdump",
        )
        cands = llvm_cands + (("objdump",) if sys.platform == "darwin" else ())
        for cand in cands:
            found = shutil.which(cand)
            if found:
                return found
        raise RuntimeError(f"No Mach-O capable llvm-objdump found for {path}; tried {cands}")

    e_machine = detect_elf_machine(path)
    cands = objdump_candidates_for_machine(e_machine)
    for cand in cands:
        found = shutil.which(cand)
        if found:
            return found
    raise RuntimeError(
        f"No suitable disassembler found for {path} (e_machine={e_machine}); tried {cands}"
    )


def audit_targets(
    targets: Sequence[Path],
    max_spills: int = FROZEN_MAX_SPILLS,
    objdump_override: Optional[str] = None,
    required_arches: Optional[Sequence[str]] = None,
) -> Tuple[bool, List[SpillSite], List[str], List[str]]:
    if isinstance(max_spills, bool) or not isinstance(max_spills, int) or max_spills < 0:
        return False, [], [f"Invalid max_spills={max_spills!r} (must be 0)"], []
    if max_spills > FROZEN_MAX_SPILLS:
        return (
            False,
            [],
            [
                f"Ratchet violation (AGENTS.md §3): max_spills={max_spills} > {FROZEN_MAX_SPILLS} "
                "(zero hot-loop vector spills required)"
            ],
            [],
        )

    def _tier_required_arches(tier: str, rel_src: str, manifest_arch: str) -> List[str]:
        if tier in ("ssse3", "avx2", "avx2_gfni", "avx512", "avx512_gfni"):
            return ["x86_64"]
        if tier in ("neon", "neon_pmull", "neon_sha3", "sve2"):
            return ["arm64"]
        if manifest_arch == "macos_universal":
            if rel_src in X86_ONLY_BASELINE_MANIFEST_SRCS:
                return ["x86_64"]
            return ["x86_64", "arm64"]
        if manifest_arch in ("arm64", "aarch64"):
            return ["arm64"]
        return ["x86_64"]

    def _infer_dir_manifest_arches(root_dir: Path, candidates: Sequence[Path]) -> Dict[Path, List[str]]:
        mapping: Dict[Path, List[str]] = {}
        tsv_files = sorted(root_dir.rglob("cheetah_objects.tsv"))
        for tsv in tsv_files:
            try:
                for raw_ln in tsv.read_text(encoding="utf-8").splitlines():
                    ln = raw_ln.strip()
                    if not ln or ln.startswith("#"):
                        continue
                    parts = ln.split("\t")
                    if len(parts) >= 2:
                        op = Path(parts[0])
                        tier = parts[1].strip()
                        rel_s = parts[2].strip() if len(parts) >= 3 else op.name
                        if op.exists():
                            mapping[op.resolve()] = _tier_required_arches(tier, rel_s, "")
            except OSError:
                pass

        m_path = root_dir / "cheetah_isa_manifest.json"
        if not m_path.is_file():
            found_m = sorted(root_dir.rglob("cheetah_isa_manifest.json"))
            if found_m:
                m_path = found_m[0]
        if m_path.is_file():
            try:
                m_data = json.loads(m_path.read_text(encoding="utf-8"))
                m_arch = str(m_data.get("arch", ""))
                tiers_obj = m_data.get("tiers", {})
                src_to_tier: Dict[str, str] = {}
                base_to_src_tier: Dict[str, Tuple[str, str]] = {}
                if isinstance(tiers_obj, dict):
                    for tier, srcs in tiers_obj.items():
                        if isinstance(srcs, list):
                            for s in srcs:
                                s_norm = str(s).replace("\\", "/")
                                src_to_tier[s_norm] = str(tier)
                                base_to_src_tier[Path(s_norm).name] = (s_norm, str(tier))
                for cand in candidates:
                    rc = cand.resolve()
                    if rc in mapping:
                        continue
                    if cand.name.startswith("libcheetah") and cand.suffix in (".a", ".so", ".dylib"):
                        if m_arch == "macos_universal":
                            mapping[rc] = ["x86_64", "arm64"]
                        elif m_arch in ("arm64", "aarch64"):
                            mapping[rc] = ["arm64"]
                        elif m_arch == "x86_64":
                            mapping[rc] = ["x86_64"]
                        continue
                    rel_cand = ""
                    parts = cand.parts
                    for i, comp in enumerate(parts):
                        if comp.endswith(".dir") and i + 1 < len(parts):
                            rel_cand = "/".join(parts[i + 1 :])
                            break
                    for suf in (".o", ".obj"):
                        if rel_cand.endswith(suf):
                            rel_cand = rel_cand[: -len(suf)]
                            break
                    if rel_cand in src_to_tier:
                        mapping[rc] = _tier_required_arches(src_to_tier[rel_cand], rel_cand, m_arch)
                        continue
                    bname = cand.name
                    for suf in (".o", ".obj"):
                        if bname.endswith(suf):
                            bname = bname[: -len(suf)]
                            break
                    bname_stripped = re.sub(r"^[0-9a-fA-F]{16}-", "", bname)
                    for key in (bname, bname_stripped, f"{bname_stripped}.cpp"):
                        if key in base_to_src_tier:
                            s_rel, tier = base_to_src_tier[key]
                            mapping[rc] = _tier_required_arches(tier, s_rel, m_arch)
                            break
            except (OSError, ValueError, TypeError):
                pass
        return mapping

    errors: List[str] = []
    obj_paths: List[Path] = []
    dir_manifest_arches: Dict[Path, List[str]] = {}

    for t in targets:
        if not t.exists():
            errors.append(f"Target path does not exist: {t}")
            continue
        if t.is_dir():
            found = [p for p in sorted(t.rglob("*")) if p.is_file() and is_simd_kernel_object(p)]
            if not found:
                found = [
                    p
                    for p in sorted(t.rglob("*"))
                    if p.is_file()
                    and p.name.startswith("libcheetah")
                    and p.suffix in (".a", ".so", ".dylib")
                ]
            if not found:
                errors.append(f"No compiled SIMD kernel objects or libcheetah binaries found under {t}")
            else:
                dir_manifest_arches.update(_infer_dir_manifest_arches(t, found))
            obj_paths.extend(found)
        else:
            obj_paths.append(t)

    if errors:
        return False, [], errors, []

    unique_objs: List[Path] = []
    seen_paths: Set[Path] = set()
    for p in obj_paths:
        rp = p.resolve()
        if rp not in seen_paths:
            seen_paths.add(rp)
            unique_objs.append(p)

    all_spills: List[SpillSite] = []
    tools_used: Set[str] = set()
    for obj in unique_objs:
        try:
            objdump_bin = find_objdump_for_target(obj, objdump_override)
        except RuntimeError as exc:
            errors.append(str(exc))
            continue
        tools_used.add(Path(objdump_bin).name)
        macho_info = detect_macho_arches(obj)
        if macho_info is not None:
            m_arches, m_unknown = macho_info
            if m_unknown:
                errors.append(f"{obj.name}: unsupported Mach-O cputype(s): {[hex(x) for x in sorted(m_unknown)]}")
                continue
            if not m_arches:
                errors.append(f"{obj.name}: Mach-O binary contains 0 supported architecture slices")
                continue
            eff_req = (
                [("arm64" if a == "aarch64" else a) for a in required_arches]
                if required_arches is not None
                else dir_manifest_arches.get(obj.resolve())
            )
            if eff_req is not None:
                missing_sl = [a for a in eff_req if a not in m_arches]
                if missing_sl:
                    errors.append(
                        f"{obj.name}: missing required Mach-O slice(s) {missing_sl} (present={m_arches})"
                    )
                    continue
                active_set = set(eff_req)
                # When required_arches was explicitly specified by caller, inspect those slices;
                # in standalone directory mode, also inspect any non-empty inactive slice for spills.
                slices = list(eff_req) if required_arches is not None else list(m_arches)
            else:
                active_set = set(m_arches)
                slices = list(m_arches)

            for sl_arch in slices:
                dec_flags = ["--mattr=+all"] if sl_arch == "arm64" else []
                dis_out, exec_pairs, exp_secs, stub_secs, dis_errs = disassemble_macho_slice(
                    objdump_bin, obj, sl_arch, decode_flags=dec_flags, demangle=True
                )
                if dis_errs:
                    errors.extend(dis_errs)
                    continue
                if exp_secs == 0:
                    if sl_arch not in active_set:
                        continue
                    errors.append(
                        f"{obj.name}[{sl_arch}]: disassembled 0 recognized functions/instructions "
                        "(funcs=0, insns=0) — refusing blind pass"
                    )
                    continue
                sec_errs: List[str] = []
                sl_spills, fn_cnt, insn_cnt = analyze_disassembly_stats(
                    dis_out,
                    f"{obj.name}[{sl_arch}]",
                    arch_hint=sl_arch,
                    require_section_banner=True,
                    expected_exec_sections=exp_secs,
                    linker_stub_sections=stub_secs,
                    section_errors_out=sec_errs,
                )
                if sec_errs:
                    errors.extend(sec_errs)
                if fn_cnt == 0 or insn_cnt == 0:
                    errors.append(
                        f"{obj.name}[{sl_arch}]: disassembled 0 recognized functions/instructions "
                        f"(funcs={fn_cnt}, insns={insn_cnt}) — refusing blind pass"
                    )
                    continue
                all_spills.extend(sl_spills)
        else:
            em = detect_elf_machine(obj)
            elf_arch: Optional[str] = (
                "arm64" if em == EM_AARCH64 else ("x86_64" if em == EM_X86_64 else None)
            )
            if required_arches is not None and elf_arch is not None:
                req_list = [("arm64" if a == "aarch64" else a) for a in required_arches]
                if len(req_list) > 1 or (req_list and elf_arch not in req_list):
                    errors.append(
                        f"{obj.name}: ELF arch '{elf_arch}' does not satisfy required slice(s) {req_list}"
                    )
                    continue
            cmd = [objdump_bin, "-d", "-C", str(obj)]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                cmd_str = " ".join(cmd)
                errors.append(f"`{cmd_str}` failed (rc={proc.returncode}): {proc.stderr.strip()}")
                continue
            el_spills, fn_cnt, insn_cnt = analyze_disassembly_stats(
                proc.stdout, obj.name, arch_hint=elf_arch
            )
            if fn_cnt == 0 or insn_cnt == 0:
                errors.append(
                    f"{obj.name}: disassembled 0 recognized functions/instructions "
                    f"(funcs={fn_cnt}, insns={insn_cnt}) — refusing blind pass"
                )
                continue
            all_spills.extend(el_spills)

    zmm_spills = [s for s in all_spills if s.arch == "x86_64"]
    q_spills = [s for s in all_spills if s.arch == "arm64"]

    tools_label = ", ".join(sorted(tools_used)) if tools_used else "none"
    summary = [
        f"Audited {len(unique_objs)} compiled SIMD kernel artifacts via `{tools_label}`.",
        f"Hot-loop ZMM spills = {len(zmm_spills)}; Hot-loop ARM64 Q/Z/P spills = {len(q_spills)} "
        f"(total = {len(all_spills)}, ceiling = {max_spills}).",
    ]

    if len(all_spills) > max_spills:
        by_fn: Dict[Tuple[str, str], List[SpillSite]] = {}
        for sp in all_spills:
            by_fn.setdefault((sp.obj_name, sp.func_name), []).append(sp)
        for (oname, fname), sites in sorted(by_fn.items(), key=lambda kv: len(kv[1]), reverse=True):
            sample = "; ".join(
                f"0x{s.addr:x} ({s.rw} {s.slot_desc}: `{s.insn_text}`)" for s in sites[:3]
            )
            errors.append(
                f"{oname} :: `{fname}` has {len(sites)} hot-loop {sites[0].arch} vector spill/reload "
                f"instructions (e.g. {sample})"
            )

    return len(errors) == 0, all_spills, errors, summary


# ---------------------------------------------------------------------------
# Built-In Multi-Architecture Self-Test Suite (`--self-test`)
# ---------------------------------------------------------------------------

def run_self_test() -> int:
    # 1. Clean x86-64 AVX-512 loop: non-stack memory (%rdi/%rsi), pre-loop stack LUT read-only inside loop,
    #    and scalar argument `vpbroadcastq 0x40(%rsp), %zmm3` -> 0 spills!
    clean_x86 = """
test_clean.o:     file format elf64-x86-64

Disassembly of section .text:

0000000000000000 <clean_avx512_kernel(unsigned char*, unsigned char const*, unsigned long)>:
   0:   62 f1 fd 48 7f 44 24 80     vmovdqa64 %zmm0,0x80(%rsp)
   8:   48 31 c0                    xor    %rax,%rax
  10:   62 f1 fd 48 6f 4c 24 80     vmovdqa64 0x80(%rsp),%zmm1
  18:   62 f2 fd 48 59 5c 24 40     vpbroadcastq 0x40(%rsp),%zmm3
  20:   62 f1 fd 48 6f 14 06        vmovdqu64 (%rsi,%rax,1),%zmm2
  27:   62 f1 f5 48 ef d2           vpxorq %zmm2,%zmm1,%zmm2
  2d:   62 f1 fd 48 7f 14 07        vmovdqu64 %zmm2,(%rdi,%rax,1)
  34:   48 83 c0 40                 add    $0x40,%rax
  38:   48 39 d0                    cmp    %rdx,%rax
  3b:   72 d3                       jb     10 <clean_avx512_kernel(unsigned char*, unsigned char const*, unsigned long)+0x10>
  3d:   c3                          ret
"""
    s1 = analyze_disassembly_text(clean_x86, "test_clean.o")
    if s1:
        raise AssertionError(f"Self-test #1 (clean x86-64 AVX-512) falsely flagged spills: {s1}")

    # 2. Spilling x86-64 AVX-512 hot loop with `mov %rsp,%rbp` frame pointer:
    #    `%zmm7` spilled to `-0x2b0(%rbp)` and reloaded via `vpternlogd` -> FAIL (2 sites)!
    bad_x86 = """
test_bad_x86.o:     file format elf64-x86-64

Disassembly of section .text:

0000000000000100 <spilling_zmm_kernel(unsigned char*, unsigned long)>:
 100:   55                          push   %rbp
 101:   48 89 e5                    mov    %rsp,%rbp
 104:   48 31 c0                    xor    %rax,%rax
 110:   62 f1 7d 48 7f bd 50 fd ff ff   vmovdqa32 %zmm7,-0x2b0(%rbp)
 11a:   62 f3 75 48 25 bd 50 fd ff ff 96 vpternlogd $0x96,-0x2b0(%rbp),%zmm1,%zmm7
 125:   48 83 c0 40                 add    $0x40,%rax
 129:   48 39 f0                    cmp    %rsi,%rax
 12c:   72 e2                       jb     110 <spilling_zmm_kernel(unsigned char*, unsigned long)+0x10>
 12e:   5d                          pop    %rbp
 12f:   c3                          ret
"""
    s2 = analyze_disassembly_text(bad_x86, "test_bad_x86.o")
    if len(s2) != 2 or {x.rw for x in s2} != {"W", "R"}:
        raise AssertionError(f"Self-test #2 (spilling x86-64 ZMM) expected 2 W+R sites, got: {s2}")

    # 3. Clean ARM64 NEON function: prologue/epilogue callee-saved `stp/ldp q8, q9, [sp, #16]` OUTSIDE loop
    #    and read-only stack table `ldr q4, [sp, #64]` INSIDE loop -> 0 spills!
    clean_arm64 = """
test_clean_arm64.o:     file format elf64-littleaarch64

Disassembly of section .text:

0000000000000000 <clean_neon_kernel>:
   0:   a9bf7bfd    stp x29, x30, [sp, #-128]!
   4:   ad00a7e8    stp q8, q9, [sp, #16]
   8:   3dc013e4    ldr q4, [sp, #64]
   c:   d2800003    mov x3, #0x0
  10:   3ce36820    ldr q0, [x1, x3]
  14:   3dc013e5    ldr q5, [sp, #64]
  18:   4e251c00    eor v0.16b, v0.16b, v5.16b
  1c:   3ca36800    str q0, [x0, x3]
  20:   91004063    add x3, x3, #0x10
  24:   eb02007f    cmp x3, x2
  28:   54ffff43    b.cc 10 <clean_neon_kernel+0x10>
  2c:   ad40a7e8    ldp q8, q9, [sp, #16]
  30:   a8c87bfd    ldp x29, x30, [sp], #128
  34:   d65f03c0    ret
"""
    s3 = analyze_disassembly_text(clean_arm64, "test_clean_arm64.o")
    if s3:
        raise AssertionError(f"Self-test #3 (clean ARM64 NEON prologue/LUT) falsely flagged spills: {s3}")

    # 4. Spilling ARM64 NEON hot loop: `stp q20, q21, [sp, #64]` + `ldr q21, [sp, #80]` inside loop -> FAIL (2 sites)!
    bad_arm64 = """
test_bad_arm64.o:     file format elf64-littleaarch64

Disassembly of section .text:

0000000000000200 <spilling_neon_kernel>:
 200:   d2800003    mov x3, #0x0
 204:   ad0257f4    stp q20, q21, [sp, #64]
 208:   3dc017f5    ldr q21, [sp, #80]
 20c:   91004063    add x3, x3, #0x10
 210:   eb02007f    cmp x3, x2
 214:   54ffff83    b.cc 204 <spilling_neon_kernel+0x4>
 218:   d65f03c0    ret
"""
    s4 = analyze_disassembly_text(bad_arm64, "test_bad_arm64.o")
    if len(s4) != 2 or {x.arch for x in s4} != {"arm64"} or {x.rw for x in s4} != {"W", "R"}:
        raise AssertionError(f"Self-test #4 (spilling ARM64 Q21 via stp+ldr +16B) expected 2 sites, got: {s4}")

    # 5. `-fomit-frame-pointer` x86-64 function using `%rbp` as general-purpose heap pointer (`push %rbp`
    #    with NO `mov %rsp,%rbp`) doing W+R to `0x0(%rbp)` inside loop -> 0 spills!
    omit_fp_x86 = """
test_omit_fp.o:     file format elf64-x86-64

Disassembly of section .text:

0000000000000300 <omit_fp_pointer_rbp(unsigned char*, unsigned long)>:
 300:   55                          push   %rbp
 301:   48 89 fdf                   mov    %rdi,%rbp
 304:   48 31 c0                    xor    %rax,%rax
 310:   62 f1 fe 48 6f 45 00        vmovdqu64 0x0(%rbp),%zmm0
 317:   62 f1 f5 48 ef c1           vpxorq %zmm1,%zmm0,%zmm0
 31d:   62 f1 fe 48 7f 45 00        vmovdqu64 %zmm0,0x0(%rbp)
 324:   48 83 c5 40                 add    $0x40,%rbp
 328:   48 83 c0 40                 add    $0x40,%rax
 32c:   48 39 f0                    cmp    %rsi,%rax
 32f:   72 df                       jb     310 <omit_fp_pointer_rbp(unsigned char*, unsigned long)+0x10>
 331:   5d                          pop    %rbp
 332:   c3                          ret
"""
    s5 = analyze_disassembly_text(omit_fp_x86, "test_omit_fp.o")
    if s5:
        raise AssertionError(f"Self-test #5 (-fomit-frame-pointer %rbp pointer) falsely flagged spills: {s5}")

    # 6. Cross-arch ELF `e_machine == 183` (EM_AARCH64) detection & host-`objdump` exclusion on x86_64
    fake_aarch64_elf = b"\x7fELF\x02\x01\x01" + (b"\x00" * 9) + struct.pack("<HH", 1, EM_AARCH64)
    if detect_elf_machine_bytes(fake_aarch64_elf) != EM_AARCH64:
        raise AssertionError("Self-test #6a failed to decode EM_AARCH64 (183) from little-endian ELF header")
    cross_cands = objdump_candidates_for_machine(EM_AARCH64, host_machine="x86_64")
    if "objdump" in cross_cands:
        raise AssertionError(f"Self-test #6b included host x86_64 `objdump` for EM_AARCH64: {cross_cands}")

    # 7. Fail-closed ratchet ceiling & removed --allow-loosen backdoor -> FAIL CLOSED
    ok_r, _, errs_r, _ = audit_targets([Path(".")], max_spills=1)
    if ok_r or not any("Ratchet violation" in e for e in errs_r):
        raise AssertionError("Self-test #7a (audit_targets max_spills=1) failed to reject!")
    with contextlib.redirect_stderr(io.StringIO()):
        if main(["--max-spills", "1"]) == 0:
            raise AssertionError("Self-test #7b (CLI --max-spills 1) failed to reject!")
        if main(["--max-spills", "-1"]) == 0:
            raise AssertionError("Self-test #7c (CLI --max-spills -1) failed to reject!")
        loosen_rejected = False
        try:
            rc_l = main(["--allow-loosen", "--max-spills", "10"])
            loosen_rejected = (rc_l != 0)
        except SystemExit as exc:
            loosen_rejected = (exc.code != 0)
    if not loosen_rejected:
        raise AssertionError("Self-test #7d (--allow-loosen backdoor) failed to reject!")

    # 8. ARM64 SVE `z0..z31` and `p0..p15` stack spills (`[sp, #imm, mul vl]`) inside leaf hot loop
    #    must FAIL, whereas SVE prologue/epilogue callee-saved `str/ldr z8/p4` outside loop -> 0 spills!
    clean_sve = """
test_clean_sve.o:     file format elf64-littleaarch64

Disassembly of section .text:

0000000000000400 <clean_sve2_kernel>:
 400:   e58043e8    str z8, [sp, #1, mul vl]
 404:   e58003e4    str p4, [sp, #1, mul vl]
 408:   d2800003    mov x3, #0x0
 40c:   a4034020    ld1b {z0.b}, p0/z, [x1, x3]
 410:   e4034000    st1b {z0.b}, p0, [x0, x3]
 414:   0430e3e3    incb x3
 418:   eb02007f    cmp x3, x2
 41c:   54ffff83    b.cc 40c <clean_sve2_kernel+0xc>
 420:   858003e4    ldr p4, [sp, #1, mul vl]
 424:   858043e8    ldr z8, [sp, #1, mul vl]
 428:   d65f03c0    ret
"""
    if analyze_disassembly_text(clean_sve, "test_clean_sve.o"):
        raise AssertionError("Self-test #8a (clean SVE prologue/epilogue) falsely flagged spills")

    bad_sve = """
test_bad_sve.o:     file format elf64-littleaarch64

Disassembly of section .text:

0000000000000500 <spilling_sve2_kernel>:
 500:   d2800003    mov x3, #0x0
 504:   e58243e7    str z7, [sp, #2, mul vl]
 508:   e58103e3    str p3, [sp, #1, mul vl]
 50c:   858243e7    ldr z7, [sp, #2, mul vl]
 510:   858103e3    ldr p3, [sp, #1, mul vl]
 514:   0430e3e3    incb x3
 518:   eb02007f    cmp x3, x2
 51c:   54ffff43    b.cc 504 <spilling_sve2_kernel+0x4>
 520:   d65f03c0    ret
"""
    s8 = analyze_disassembly_text(bad_sve, "test_bad_sve.o")
    if len(s8) != 4 or {x.rw for x in s8} != {"W", "R"}:
        raise AssertionError(f"Self-test #8b (spilling SVE Z7 + P3) expected 4 W+R sites, got: {s8}")

    # 9. Mach-O `--macho` / otool style disassembly (no `<sym>:` angle brackets, plain hex branch targets)
    #    AND universal fat Mach-O 2-slice (`x86_64` clean + `arm64` spilling) + 0-insn fail-closed gate!
    macho_arm64_asm = """
test_macho_arm64.o:
(__TEXT,__text) section
_arm_macho_spill_loop:
       0: 00 00 80 d2   mov x0, #0x0
       4: e0 03 80 3d   str q0, [sp]
       8: e0 03 c0 3d   ldr q0, [sp]
       c: 00 04 00 91   add x0, x0, #0x1
      10: 1f 00 01 eb   cmp x0, x1
      14: 81 ff ff 54   b.ne 0x4
      18: c0 03 5f d6   ret
"""
    s9m = analyze_disassembly_text(macho_arm64_asm, "test_macho_arm64.o")
    if len(s9m) != 2 or {x.arch for x in s9m} != {"arm64"} or {x.rw for x in s9m} != {"W", "R"}:
        raise AssertionError(f"Self-test #9a (Mach-O --macho ARM64 Q spill) expected 2 W+R sites, got: {s9m}")

    def _make_thin_macho64(cputype: int, cpusubtype: int, code: bytes, sym_name: bytes) -> bytes:
        # Minimal valid 64-bit MH_OBJECT with LC_SEGMENT_64 (__TEXT,__text) + LC_SYMTAB (1 external symbol at 0)
        hdr_sz = 32
        seg_cmd_sz = 72 + 80
        sym_cmd_sz = 24
        cmds_sz = seg_cmd_sz + sym_cmd_sz
        text_off = (hdr_sz + cmds_sz + 15) & ~15
        sym_off = (text_off + len(code) + 7) & ~7
        strtab = b"\x00" + sym_name + b"\x00"
        str_off = sym_off + 16
        hdr = struct.pack("<IIIIIIII", MACHO_MH_MAGIC_64, cputype, cpusubtype, 1, 2, cmds_sz, 0, 0)
        seg = struct.pack(
            "<II16sQQQQIIII",
            0x19, seg_cmd_sz, b"\x00" * 16, 0, len(code), text_off, len(code), 7, 7, 1, 0,
        )
        sect = struct.pack(
            "<16s16sQQIIIIIIII",
            b"__text".ljust(16, b"\x00"), b"__TEXT".ljust(16, b"\x00"),
            0, len(code), text_off, 4, 0, 0, 0x80000400, 0, 0, 0,
        )
        symcmd = struct.pack("<IIIIII", 0x02, sym_cmd_sz, sym_off, 1, str_off, len(strtab))
        nlist64 = struct.pack("<IBBHQ", 1, 0x0F, 1, 0, 0)
        buf = bytearray(hdr + seg + sect + symcmd)
        buf.extend(b"\x00" * (text_off - len(buf)))
        buf.extend(code)
        buf.extend(b"\x00" * (sym_off - len(buf)))
        buf.extend(nlist64)
        buf.extend(strtab)
        return bytes(buf)

    import tempfile
    x86_thin = _make_thin_macho64(MACHO_CPU_TYPE_X86_64, 3, b"\xc3", b"_x86_clean")
    arm_code = struct.pack(
        "<6I",
        0xD2800008,  # mov x8, #0
        0x3D8003E0,  # str q0, [sp]
        0x3DC003E0,  # ldr q0, [sp]
        0x91000508,  # add x8, x8, #1
        0x54FFFFA1,  # b.ne -12 (0x4)
        0xD65F03C0,  # ret
    )
    arm_thin = _make_thin_macho64(MACHO_CPU_TYPE_ARM64, 0, arm_code, b"_arm_spill")
    off1 = 64
    off2 = (off1 + len(x86_thin) + 63) & ~63
    fat_hdr = struct.pack(
        ">II", MACHO_FAT_MAGIC, 2
    ) + struct.pack(
        ">IIIII", MACHO_CPU_TYPE_X86_64, 3, off1, len(x86_thin), 4
    ) + struct.pack(
        ">IIIII", MACHO_CPU_TYPE_ARM64, 0, off2, len(arm_thin), 4
    )
    fat_bytes = bytearray(fat_hdr)
    fat_bytes.extend(b"\x00" * (off1 - len(fat_bytes)))
    fat_bytes.extend(x86_thin)
    fat_bytes.extend(b"\x00" * (off2 - len(fat_bytes)))
    fat_bytes.extend(arm_thin)

    empty_arm_thin = _make_thin_macho64(MACHO_CPU_TYPE_ARM64, 0, b"", b"_empty")
    has_llvm_objdump = any(
        shutil.which(c) for c in ("llvm-objdump-20", "llvm-objdump-19", "llvm-objdump-18", "llvm-objdump-17", "llvm-objdump")
    )
    if has_llvm_objdump:
        with tempfile.TemporaryDirectory() as td:
            fat_p = Path(td) / "universal_spill.o"
            fat_p.write_bytes(bytes(fat_bytes))
            ok_u, sp_u, errs_u, _ = audit_targets([fat_p])
            if ok_u or len(sp_u) != 2:
                raise AssertionError(
                    f"Self-test #9b (universal Mach-O hidden ARM64 spill) failed to catch 2 spills: ok={ok_u}, sp={sp_u}, errs={errs_u}"
                )
            empty_p = Path(td) / "empty_slice.o"
            empty_p.write_bytes(empty_arm_thin)
            ok_e, _, errs_e, _ = audit_targets([empty_p])
            if ok_e or not any("0 recognized functions/instructions" in e for e in errs_e):
                raise AssertionError(f"Self-test #9c (0-insn Mach-O object) failed to fail closed: ok={ok_e}, errs={errs_e}")

            # Self-test #9d & #9e: Symbolic Mach-O backward branches targeting function entry 0x0 (_arm and _x86)
            arm_sym_code = struct.pack(
                "<5I",
                0x3D800BE6,  # 0x0: str q6, [sp, #0x20]
                0x3DC00BE7,  # 0x4: ldr q7, [sp, #0x20]
                0xF1000400,  # 0x8: subs x0, x0, #1
                0x54FFFFA1,  # 0xc: b.ne 0x0 (_arm)
                0xD65F03C0,  # 0x10: ret
            )
            arm_sym_thin = _make_thin_macho64(MACHO_CPU_TYPE_ARM64, 0, arm_sym_code, b"_arm")
            off_s2 = (64 + len(x86_thin) + 63) & ~63
            fat_arm_sym = bytearray(
                struct.pack(">II", MACHO_FAT_MAGIC, 2)
                + struct.pack(">IIIII", MACHO_CPU_TYPE_X86_64, 3, 64, len(x86_thin), 4)
                + struct.pack(">IIIII", MACHO_CPU_TYPE_ARM64, 0, off_s2, len(arm_sym_thin), 4)
            )
            fat_arm_sym.extend(b"\x00" * (64 - len(fat_arm_sym)) + x86_thin)
            fat_arm_sym.extend(b"\x00" * (off_s2 - len(fat_arm_sym)) + arm_sym_thin)
            sym_arm_p = Path(td) / "universal_sym_arm.o"
            sym_arm_p.write_bytes(bytes(fat_arm_sym))
            ok_sa, sp_sa, errs_sa, _ = audit_targets([sym_arm_p])
            if ok_sa or len(sp_sa) != 2:
                raise AssertionError(
                    f"Self-test #9d (symbolic ARM64 Mach-O branch b.ne _arm) failed: ok={ok_sa}, sp={sp_sa}, errs={errs_sa}"
                )

            x86_sym_code = bytes.fromhex("62f1fe487f442401 62f1fe486f4c2401 48ffc9 75eb c3")
            x86_sym_thin = _make_thin_macho64(MACHO_CPU_TYPE_X86_64, 3, x86_sym_code, b"_x86")
            arm_clean_thin = _make_thin_macho64(MACHO_CPU_TYPE_ARM64, 0, struct.pack("<I", 0xD65F03C0), b"_arm_clean")
            off_x2 = (64 + len(x86_sym_thin) + 63) & ~63
            fat_x86_sym = bytearray(
                struct.pack(">II", MACHO_FAT_MAGIC, 2)
                + struct.pack(">IIIII", MACHO_CPU_TYPE_X86_64, 3, 64, len(x86_sym_thin), 4)
                + struct.pack(">IIIII", MACHO_CPU_TYPE_ARM64, 0, off_x2, len(arm_clean_thin), 4)
            )
            fat_x86_sym.extend(b"\x00" * (64 - len(fat_x86_sym)) + x86_sym_thin)
            fat_x86_sym.extend(b"\x00" * (off_x2 - len(fat_x86_sym)) + arm_clean_thin)
            sym_x86_p = Path(td) / "universal_sym_x86.o"
            sym_x86_p.write_bytes(bytes(fat_x86_sym))
            ok_sx, sp_sx, errs_sx, _ = audit_targets([sym_x86_p])
            if ok_sx or len(sp_sx) != 2:
                raise AssertionError(
                    f"Self-test #9e (symbolic x86-64 Mach-O branch jne _x86) failed: ok={ok_sx}, sp={sp_sx}, errs={errs_sx}"
                )

            # Helper to build thin 64-bit Mach-O with arbitrary multiple executable sections & optional symbols
            def _make_multi_sec_macho64(
                cputype: int,
                cpusubtype: int,
                sections: Sequence[Tuple[bytes, bytes, bytes]],
                symbols: Sequence[Tuple[bytes, int, int]],
            ) -> bytes:
                hdr_sz = 32
                nsects = len(sections)
                seg_cmd_sz = 72 + 80 * nsects
                sym_cmd_sz = 24 if symbols else 0
                cmds_sz = seg_cmd_sz + sym_cmd_sz
                cur_off = (hdr_sz + cmds_sz + 15) & ~15
                sec_Hdrs = bytearray()
                code_blob = bytearray()
                cur_addr = 0
                for seg_nm, sect_nm, scode in sections:
                    pad = ((cur_off + len(code_blob) + 15) & ~15) - (cur_off + len(code_blob))
                    code_blob.extend(b"\x00" * pad)
                    s_off = cur_off + len(code_blob)
                    s_addr = (cur_addr + 15) & ~15
                    code_blob.extend(scode)
                    cur_addr = s_addr + len(scode)
                    sec_Hdrs.extend(
                        struct.pack(
                            "<16s16sQQIIIIIIII",
                            sect_nm.ljust(16, b"\x00"),
                            seg_nm.ljust(16, b"\x00"),
                            s_addr,
                            len(scode),
                            s_off,
                            4,
                            0,
                            0,
                            0x80000400,
                            0,
                            0,
                            0,
                        )
                    )
                ncmds = 1 + (1 if symbols else 0)
                hdr = struct.pack(
                    "<IIIIIIII", MACHO_MH_MAGIC_64, cputype, cpusubtype, 1, ncmds, cmds_sz, 0, 0
                )
                seg = struct.pack(
                    "<II16sQQQQIIII",
                    0x19,
                    seg_cmd_sz,
                    b"\x00" * 16,
                    0,
                    cur_addr,
                    cur_off,
                    len(code_blob),
                    7,
                    7,
                    nsects,
                    0,
                )
                buf = bytearray(hdr + seg + sec_Hdrs)
                if symbols:
                    sym_off = (cur_off + len(code_blob) + 7) & ~7
                    strtab = bytearray(b"\x00")
                    nlists = bytearray()
                    for sname, ssect1, sval in symbols:
                        soff_s = len(strtab)
                        strtab.extend(sname + b"\x00")
                        nlists.extend(struct.pack("<IBBHQ", soff_s, 0x0F, ssect1, 0, sval))
                    str_off = sym_off + len(nlists)
                    symcmd = struct.pack(
                        "<IIIIII", 0x02, sym_cmd_sz, sym_off, len(symbols), str_off, len(strtab)
                    )
                    buf.extend(symcmd)
                    buf.extend(b"\x00" * (cur_off - len(buf)))
                    buf.extend(code_blob)
                    buf.extend(b"\x00" * (sym_off - len(buf)))
                    buf.extend(nlists + strtab)
                else:
                    buf.extend(b"\x00" * (cur_off - len(buf)))
                    buf.extend(code_blob)
                return bytes(buf)

            def _wrap_fat(x86_b: bytes, arm_b: bytes) -> bytes:
                o_x = 64
                o_a = (o_x + len(x86_b) + 63) & ~63
                fb = bytearray(
                    struct.pack(">II", MACHO_FAT_MAGIC, 2)
                    + struct.pack(">IIIII", MACHO_CPU_TYPE_X86_64, 3, o_x, len(x86_b), 4)
                    + struct.pack(">IIIII", MACHO_CPU_TYPE_ARM64, 0, o_a, len(arm_b), 4)
                )
                fb.extend(b"\x00" * (o_x - len(fb)) + x86_b)
                fb.extend(b"\x00" * (o_a - len(fb)) + arm_b)
                return bytes(fb)

            # P1-4: Bare-filename (`nosym.o` and extensionless `_nosym`) symbol-free Mach-O MUST fail closed!
            nosym_arm = _make_multi_sec_macho64(
                MACHO_CPU_TYPE_ARM64, 0, [(b"__TEXT", b"__text", struct.pack("<I", 0xD65F03C0))], []
            )
            nosym_x86 = _make_multi_sec_macho64(
                MACHO_CPU_TYPE_X86_64, 3, [(b"__TEXT", b"__text", b"\xc3")], []
            )
            bare_dir = Path(td) / "bare_cwd"
            bare_dir.mkdir(parents=True, exist_ok=True)
            (bare_dir / "nosym.o").write_bytes(_wrap_fat(x86_thin, nosym_arm))
            (bare_dir / "nosym_x86.o").write_bytes(_wrap_fat(nosym_x86, arm_clean_thin))
            (bare_dir / "_nosym").write_bytes(nosym_arm)
            prev_cwd = os.getcwd()
            try:
                os.chdir(bare_dir)
                for bname in ("nosym.o", "nosym_x86.o", "_nosym"):
                    ok_bn, _, errs_bn, _ = audit_targets([Path(bname)])
                    if ok_bn:
                        raise AssertionError(
                            f"Self-test P1-4 (bare filename {bname!r} symbol-free Mach-O) falsely passed!"
                        )
            finally:
                os.chdir(prev_cwd)

            # P1-5: Secondary executable Mach-O section (`__TEXT,__text_cold`) spills & symbol-free checks!
            arm_multi_spill = _make_multi_sec_macho64(
                MACHO_CPU_TYPE_ARM64,
                0,
                [
                    (b"__TEXT", b"__text", struct.pack("<I", 0xD65F03C0)),
                    (b"__TEXT", b"__text_cold", arm_sym_code),
                ],
                [(b"_ok_text", 1, 0), (b"_cold_spill", 2, 0x10)],
            )
            p_arm_cold = Path(td) / "arm_cold_spill.o"
            p_arm_cold.write_bytes(_wrap_fat(x86_thin, arm_multi_spill))
            ok_ac, sp_ac, _, _ = audit_targets([p_arm_cold])
            if ok_ac or len(sp_ac) != 2:
                raise AssertionError(
                    f"Self-test P1-5a (ARM64 Q spill in __TEXT,__text_cold) failed: ok={ok_ac}, sp={sp_ac}"
                )

            x86_multi_spill = _make_multi_sec_macho64(
                MACHO_CPU_TYPE_X86_64,
                3,
                [
                    (b"__TEXT", b"__text", b"\xc3"),
                    (b"__TEXT", b"__text_cold", x86_sym_code),
                ],
                [(b"_ok_text", 1, 0), (b"_cold_x86_spill", 2, 0x10)],
            )
            p_x86_cold = Path(td) / "x86_cold_spill.o"
            p_x86_cold.write_bytes(_wrap_fat(x86_multi_spill, arm_clean_thin))
            ok_xc, sp_xc, _, _ = audit_targets([p_x86_cold])
            if ok_xc or len(sp_xc) != 2:
                raise AssertionError(
                    f"Self-test P1-5b (x86-64 ZMM spill in __TEXT,__text_cold) failed: ok={ok_xc}, sp={sp_xc}"
                )

            arm_cold_nosym = _make_multi_sec_macho64(
                MACHO_CPU_TYPE_ARM64,
                0,
                [
                    (b"__TEXT", b"__text", struct.pack("<I", 0xD65F03C0)),
                    (b"__TEXT", b"__text_cold", struct.pack("<I", 0xD65F03C0)),
                ],
                [(b"_ok_text", 1, 0)],
            )
            p_cold_ns = Path(td) / "arm_cold_nosym.o"
            p_cold_ns.write_bytes(_wrap_fat(x86_thin, arm_cold_nosym))
            ok_cns, _, _, _ = audit_targets([p_cold_ns])
            if ok_cns:
                raise AssertionError(
                    "Self-test P1-5c (symbol-free __TEXT,__text_cold after valid __TEXT,__text) falsely passed!"
                )

            # P2-10: Standalone universal directory mode with inactive slices (`kernels_avx512` & `kernels_neon`)
            u_dir = Path(td) / "univ_stand_dir"
            u_cm = u_dir / "CMakeFiles" / "cheetah.dir" / "src" / "internal" / "portable"
            u_cm.mkdir(parents=True, exist_ok=True)
            (u_dir / "cheetah_isa_manifest.json").write_text(
                json.dumps(
                    {
                        "arch": "macos_universal",
                        "tiers": {
                            "avx512": ["src/internal/portable/kernels_avx512.cpp"],
                            "neon": ["src/internal/portable/kernels_neon.cpp"],
                        },
                    }
                ),
                encoding="utf-8",
            )
            empty_x86_sl = _make_multi_sec_macho64(MACHO_CPU_TYPE_X86_64, 3, [], [])
            empty_arm_sl = _make_multi_sec_macho64(MACHO_CPU_TYPE_ARM64, 0, [], [])
            (u_cm / "kernels_avx512.cpp.o").write_bytes(_wrap_fat(x86_thin, empty_arm_sl))
            (u_cm / "kernels_neon.cpp.o").write_bytes(_wrap_fat(empty_x86_sl, arm_clean_thin))
            ok_ud, sp_ud, errs_ud, _ = audit_targets([u_dir])
            if not ok_ud or sp_ud:
                raise AssertionError(
                    f"Self-test P2-10a (universal dir mode with inactive slices) falsely failed: errs={errs_ud}"
                )
            # Active slice empty MUST still fail closed in universal directory mode!
            (u_cm / "kernels_avx512.cpp.o").write_bytes(_wrap_fat(empty_x86_sl, empty_arm_sl))
            ok_ud_bad, _, _, _ = audit_targets([u_dir])
            if ok_ud_bad:
                raise AssertionError(
                    "Self-test P2-10b (universal dir mode with empty active x86_64 slice) falsely passed!"
                )

            # P1-7: Linked Mach-O DYLIB with __TEXT read-only data/unwind sections (__unwind_info, __cstring, __const)
            def _make_dylib_with_rodata(cputype: int, cpusubtype: int, code: bytes, sym: bytes) -> bytes:
                hdr_sz = 32
                nsects = 4
                seg_cmd_sz = 72 + 80 * nsects
                id_cmd_sz = 32
                sym_cmd_sz = 24
                cmds_sz = seg_cmd_sz + id_cmd_sz + sym_cmd_sz
                base_off = (hdr_sz + cmds_sz + 15) & ~15
                sec_specs = [
                    (b"__text", b"__TEXT", code, 0x80000400),
                    (b"__cstring", b"__TEXT", b"cheetah\x00", 0x00000002),
                    (b"__unwind_info", b"__TEXT", b"\x01\x00\x00\x00\x1c\x00\x00\x00", 0x00000000),
                    (b"__const", b"__TEXT", b"\x01\x02\x03\x04", 0x00000000),
                ]
                blob = bytearray()
                shdrs = bytearray()
                cur_a = 0
                for snm, gnm, sbytes, sflags in sec_specs:
                    pad = ((base_off + len(blob) + 15) & ~15) - (base_off + len(blob))
                    blob.extend(b"\x00" * pad)
                    soff = base_off + len(blob)
                    saddr = (cur_a + 15) & ~15
                    blob.extend(sbytes)
                    cur_a = saddr + len(sbytes)
                    shdrs.extend(
                        struct.pack(
                            "<16s16sQQIIIIIIII",
                            snm.ljust(16, b"\x00"),
                            gnm.ljust(16, b"\x00"),
                            saddr,
                            len(sbytes),
                            soff,
                            4,
                            0,
                            0,
                            sflags,
                            0,
                            0,
                            0,
                        )
                    )
                # filetype = 6 (MH_DYLIB), ncmds = 3 (LC_SEGMENT_64 + LC_ID_DYLIB + LC_SYMTAB), initprot = 5 (r-x)
                hdr = struct.pack("<IIIIIIII", MACHO_MH_MAGIC_64, cputype, cpusubtype, 6, 3, cmds_sz, 0, 0)
                seg = struct.pack(
                    "<II16sQQQQIIII", 0x19, seg_cmd_sz, b"__TEXT".ljust(16, b"\x00"),
                    0, cur_a, base_off, len(blob), 5, 5, nsects, 0
                )
                idcmd = struct.pack("<IIIIII8s", 0x0D, id_cmd_sz, 24, 0, 0x10000, 0x10000, b"libt.so\x00")
                sym_off = (base_off + len(blob) + 7) & ~7
                strtab = b"\x00" + sym + b"\x00"
                nl = struct.pack("<IBBHQ", 1, 0x0F, 1, 0, 0)
                symc = struct.pack("<IIIIII", 0x02, sym_cmd_sz, sym_off, 1, sym_off + len(nl), len(strtab))
                out_b = bytearray(hdr + seg + shdrs + idcmd + symc)
                out_b.extend(b"\x00" * (base_off - len(out_b)) + blob)
                out_b.extend(b"\x00" * (sym_off - len(out_b)) + nl + strtab)
                return bytes(out_b)

            dyl_arm = Path(td) / "libclean_arm.dylib"
            dyl_arm.write_bytes(_make_dylib_with_rodata(MACHO_CPU_TYPE_ARM64, 0, struct.pack("<I", 0xD65F03C0), b"_f"))
            ok_da, _, errs_da, _ = audit_targets([dyl_arm])
            if not ok_da:
                raise AssertionError(f"Self-test P1-7a (ARM64 Mach-O dylib with __unwind_info/__cstring) failed: {errs_da}")

            dyl_x86 = Path(td) / "libclean_x86.dylib"
            dyl_x86.write_bytes(_make_dylib_with_rodata(MACHO_CPU_TYPE_X86_64, 3, b"\xc3", b"_f"))
            ok_dx, _, errs_dx, _ = audit_targets([dyl_x86])
            if not ok_dx:
                raise AssertionError(f"Self-test P1-7b (x86-64 Mach-O dylib with __unwind_info/__cstring) failed: {errs_dx}")

            clang_b = next((shutil.which(c) for c in ("clang-20", "clang-19", "clang-18", "clang") if shutil.which(c)), None)
            ld64_b = next((shutil.which(c) for c in ("ld64.lld-20", "ld64.lld-19", "ld64.lld-18", "ld64.lld") if shutil.which(c)), None)
            if clang_b and ld64_b:
                c_src = Path(td) / "real_dylib.c"
                c_src.write_text(
                    'int f(void) { return 1; }\nconst char *g(void) { return "cheetah-macho"; }\n',
                    encoding="utf-8",
                )
                for m_arch, c_tgt, c_extra in (
                    ("arm64", "arm64-apple-macos11", ["-march=armv8-a+simd+nosve+nocrypto+nosha3", "-mcpu=generic+nosve+nocrypto+nosha3"]),
                    ("x86_64", "x86_64-apple-macos11", ["-march=x86-64"]),
                ):
                    ro_p = Path(td) / f"real_{m_arch}.o"
                    rd_p = Path(td) / f"libreal_{m_arch}.dylib"
                    subprocess.run([clang_b, f"--target={c_tgt}", "-O2", *c_extra, "-c", str(c_src), "-o", str(ro_p)], check=True)
                    subprocess.run(
                        [ld64_b, "-arch", m_arch, "-platform_version", "macos", "11.0", "11.0", "-dylib", str(ro_p), "-o", str(rd_p)],
                        check=True,
                    )
                    ok_rd, _, errs_rd, _ = audit_targets([rd_p])
                    if not ok_rd:
                        raise AssertionError(
                            f"Self-test P1-7c (real ld64.lld {m_arch} dylib) failed: {errs_rd}"
                        )

                # P1-7d: Genuine linked Mach-O dylibs with unattributed S_COALESCED `__text_cold` / `__unk_coal`
                # or unattributed prefix-named `__objc_code` / `__literal_code` / `__swift5_code` MUST fail closed!
                for bad_sec_spec, bad_tag in (
                    ("__TEXT,__text_cold,coalesced", "coalesced_text_cold"),
                    ("__TEXT,__unk_coal,coalesced", "coalesced_unk"),
                    ("__TEXT,__objc_code,regular", "objc_code"),
                    ("__TEXT,__literal_code,regular", "literal_code"),
                    ("__TEXT,__swift5_code,regular", "swift5_code"),
                ):
                    s_arm = Path(td) / f"bad_{bad_tag}_arm.s"
                    s_arm.write_text(
                        ".text\n.globl _hot\n_hot:\n  b _cold\n"
                        f".section {bad_sec_spec}\n_cold:\n"
                        "  .long 0x3d800be6\n  .long 0x3dc00be7\n  .long 0xf1000400\n  .long 0x54ffffa1\n  .long 0xd65f03c0\n",
                        encoding="utf-8",
                    )
                    bo_a = Path(td) / f"bad_{bad_tag}_arm.o"
                    bd_a = Path(td) / f"libbad_{bad_tag}_arm.dylib"
                    subprocess.run([clang_b, "--target=arm64-apple-macos11", "-c", str(s_arm), "-o", str(bo_a)], check=True)
                    subprocess.run(
                        [ld64_b, "-arch", "arm64", "-platform_version", "macos", "11.0", "11.0", "-dylib", str(bo_a), "-o", str(bd_a)],
                        check=True,
                    )
                    ok_ba, _, _, _ = audit_targets([bd_a])
                    if ok_ba:
                        raise AssertionError(f"Self-test P1-7d (ARM64 {bad_sec_spec}) falsely passed!")

                    s_x86 = Path(td) / f"bad_{bad_tag}_x86.s"
                    s_x86.write_text(
                        ".text\n.globl _hot\n_hot:\n  jmp _cold\n"
                        f".section {bad_sec_spec}\n_cold:\n"
                        "  .byte 0x62,0xf1,0xfe,0x48,0x7f,0x44,0x24,0x01\n"
                        "  .byte 0x62,0xf1,0xfe,0x48,0x6f,0x4c,0x24,0x01\n"
                        "  .byte 0x48,0xff,0xc9,0x75,0xeb,0xc3\n",
                        encoding="utf-8",
                    )
                    bo_x = Path(td) / f"bad_{bad_tag}_x86.o"
                    bd_x = Path(td) / f"libbad_{bad_tag}_x86.dylib"
                    subprocess.run([clang_b, "--target=x86_64-apple-macos11", "-c", str(s_x86), "-o", str(bo_x)], check=True)
                    subprocess.run(
                        [ld64_b, "-arch", "x86_64", "-platform_version", "macos", "11.0", "11.0", "-dylib", str(bo_x), "-o", str(bd_x)],
                        check=True,
                    )
                    ok_bx, _, _, _ = audit_targets([bd_x])
                    if ok_bx:
                        raise AssertionError(f"Self-test P1-7d (x86-64 {bad_sec_spec}) falsely passed!")
                    for bo_chk, bo_lbl in ((bo_a, "ARM64 MH_OBJECT"), (bo_x, "x86-64 MH_OBJECT")):
                        ok_bo, _, _, _ = audit_targets([bo_chk])
                        if ok_bo:
                            raise AssertionError(f"Self-test P1-7d ({bo_lbl} {bad_sec_spec}) falsely passed!")
                    lipo_b = shutil.which("llvm-lipo-20") or shutil.which("llvm-lipo") or shutil.which("lipo")
                    if lipo_b:
                        bd_u = Path(td) / f"libbad_{bad_tag}_univ.dylib"
                        subprocess.run([lipo_b, "-create", "-output", str(bd_u), str(bd_a), str(bd_x)], check=True)
                        ok_bu, _, _, _ = audit_targets([bd_u])
                        if ok_bu:
                            raise AssertionError(f"Self-test P1-7d (universal {bad_sec_spec}) falsely passed!")

    # Also test raw text symbolic backward branches directly without --no-symbolic-operands
    sym_arm_txt = "_arm:\n 0: str q6, [sp, #0x20]\n 4: ldr q7, [sp, #0x20]\n 8: subs x0, x0, #0x1\n c: b.ne _arm\n 10: ret\n"
    if len(analyze_disassembly_text(sym_arm_txt, "sym_arm.o", arch_hint="arm64")) != 2:
        raise AssertionError("Self-test #9f (raw text b.ne _arm symbolic loop) failed")
    sve_prehdr_txt = (
        "0000000000000000 <tower32_scale>:\n"
        " 0: e58043e0\tstr z0, [sp, #1, mul vl]\n"
        " 4: e58043e1\tstr z1, [sp]\n"
        " 8: 858043e7\tldr z7, [sp, #1, mul vl]\n"
        " c: 858043e6\tldr z6, [sp]\n"
        " 10: f1000400\tsubs x0, x0, #0x1\n"
        " 14: 54ffffa1\tb.ne 8 <tower32_scale+0x8>\n"
        " 18: d65f03c0\tret\n"
    )
    if len(analyze_disassembly_text(sve_prehdr_txt, "sve_prehdr.o", arch_hint="arm64")) != 2:
        raise AssertionError("Self-test #9h (preheader SVE str z + in-loop ldr z [sp, #k, mul vl]) failed")
    sym_x86_txt = "_x86:\n 0: 62 f1 fe 48 7f 44 24 01\tvmovdqu64 %zmm0, 0x40(%rsp)\n 8: 62 f1 fe 48 6f 4c 24 01\tvmovdqu64 0x40(%rsp), %zmm1\n 10: 48 ff c9\tdecq %rcx\n 13: 75 eb\tjne _x86\n 15: c3\tretq\n"
    if len(analyze_disassembly_text(sym_x86_txt, "sym_x86.o", arch_hint="x86_64")) != 2:
        raise AssertionError("Self-test #9g (raw text jne _x86 symbolic loop) failed")

    # Self-test #9i (Fable 5.2 #4633): x86-64 backward `jmpq` loop back-edge MUST detect %zmm stack spill!
    jmpq_x86_txt = (
        "0000000000000000 <hot_jmpq>:\n"
        " 0: 48 85 ff\ttestq %rdi, %rdi\n"
        " 3: 74 17\tje 1c <hot_jmpq+0x1c>\n"
        " 5: 62 f1 fe 48 7f 44 24 01\tvmovdqu64 %zmm0, 0x40(%rsp)\n"
        " d: 62 f1 fe 48 6f 4c 24 01\tvmovdqu64 0x40(%rsp), %zmm1\n"
        " 15: 48 ff cf\tdecq %rdi\n"
        " 18: 74 02\tje 1c <hot_jmpq+0x1c>\n"
        " 1a: eb e9\tjmpq 5 <hot_jmpq+0x5>\n"
        " 1c: c3\tretq\n"
    )
    if len(analyze_disassembly_text(jmpq_x86_txt, "jmpq_x86.o", arch_hint="x86_64")) != 2:
        raise AssertionError("Self-test #9i (x86-64 backward jmpq loop %zmm spill) failed")

    # Self-test #9j (Fable 5.2 #4633): SVE `st1b` / `ld1b` stack access inside loop MUST be rejected!
    sve_st1_ld1_txt = (
        "0000000000000000 <sve_st1_loop>:\n"
        " 0: e401e3e0\tst1b {z0.b}, p0, [sp, #1, mul vl]\n"
        " 4: a401a3e1\tld1b {z1.b}, p0/z, [sp, #1, mul vl]\n"
        " 8: f1000400\tsubs x0, x0, #0x1\n"
        " c: 54ffffa1\tb.ne 0 <sve_st1_loop>\n"
        " 10: d65f03c0\tret\n"
    )
    if len(analyze_disassembly_text(sve_st1_ld1_txt, "sve_st1.o", arch_hint="arm64")) != 2:
        raise AssertionError("Self-test #9j (SVE st1b/ld1b [sp, #1, mul vl] in-loop stack spill) failed")

    print(
        "[PASS] verify_simd_spills.py --self-test: all 9 x86-64 %zmm, ARM64 Q/SVE Z/P-register, "
        "universal Mach-O 2-slice, 0-insn fail-closed, -fomit-frame-pointer %rbp, cross-arch ELF, "
        "and ratchet-ceiling self-tests passed!"
    )
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Fail-closed Hot-Loop SIMD Vector Stack-Spill Verifier (0 ZMM / ARM64 Q spills)"
    )
    ap.add_argument(
        "targets",
        nargs="*",
        type=Path,
        help="Build directory or compiled .o / .a / .so artifacts to audit (default: build)",
    )
    ap.add_argument(
        "--build-dir",
        type=Path,
        default=None,
        help="Optional build directory alias",
    )
    ap.add_argument(
        "--objdump",
        type=str,
        default=None,
        help="Optional explicit objdump / llvm-objdump executable override",
    )
    ap.add_argument(
        "--max-spills",
        type=int,
        default=FROZEN_MAX_SPILLS,
        help="Maximum allowed hot-loop vector spill instructions (default & hard ceiling: 0)",
    )
    ap.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in x86-64 %%zmm and ARM64 Q disassembly self-tests",
    )
    args = ap.parse_args(argv)

    if args.max_spills < 0:
        print("[FAIL] --max-spills must be 0", file=sys.stderr)
        return 1
    if args.max_spills > FROZEN_MAX_SPILLS:
        print(
            f"[FAIL] Ratchet violation: --max-spills={args.max_spills} > 0 (AGENTS.md §3 requires 0 hot-loop spills)",
            file=sys.stderr,
        )
        return 1

    all_targets: List[Path] = list(args.targets)
    if args.build_dir is not None:
        all_targets.append(args.build_dir)

    if args.self_test:
        _ = ap.format_help()
        rc = run_self_test()
        if rc != 0 or not all_targets:
            return rc

    if not all_targets:
        all_targets = [Path("build")]

    ok, _, errs, summary = audit_targets(
        all_targets, max_spills=args.max_spills, objdump_override=args.objdump
    )
    for line in summary:
        print(f"[INFO] {line}")
    if not ok:
        for e in errs:
            print(f"[FAIL] {e}", file=sys.stderr)
        return 1
    print("[PASS] Zero hot-loop SIMD vector spills detected!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
