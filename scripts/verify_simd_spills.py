#!/usr/bin/env python3
"""Fail-closed Hot-Loop SIMD Vector Stack-Spill Detector for Cheetah.

Disassembles compiled SIMD kernel object/library binaries via architecture-aware
`objdump -d` / `llvm-objdump -d` selection and enforces ZERO compiler vector-register
stack spills inside call-free backward-branch hot loops across:
  - x86-64 AVX-512 (`%zmm0..%zmm31` stack-frame stores + reloads / EVEX memory ops
    referencing `[%rsp + disp]` or frame-pointer `[%rbp + disp]`).
  - ARM64 / AArch64 NEON (`q0..q31` `str`/`stp` + `ldr`/`ldp` 128-bit vector spills
    referencing `[sp, #imm]` or frame-pointer `[x29/fp, #imm]`).

Distinguishes genuine compiler register-allocator spill/reload slots (slots that are
BOTH written and read within the same call-free loop) from:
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

FUNC_HDR_RE = re.compile(r"^([0-9a-fA-F]+)\s+<(.+)>:\s*$")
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
    # Fallback heuristic on instruction registers
    if "%rsp" in asm_text or "%zmm" in asm_text or "%ymm" in asm_text:
        return "x86_64"
    if re.search(r"\b(?:stp|ldp|cbnz|cbz)\b", asm_text) or "[sp" in asm_text.lower():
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
    is_store = low_mnem in ("str", "stur", "stp")
    is_load = low_mnem in ("ldr", "ldur", "ldp")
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
    elif has_z and is_mul_vl and disp != 0:
        slots = [(f"{base}_vl", disp)]
    elif has_q and low_mnem in ("stp", "ldp"):
        q_regs = ARM64_QREG_RE.findall(ops)
        slots = [(base, disp), (base, disp + 16)] if len(q_regs) >= 2 else [(base, disp)]
    else:
        slots = [(base, disp)]
    rw = "W" if is_store else "R"
    return (rw, slots)


def analyze_disassembly_text(asm_text: str, obj_name: str = "<mem>") -> List[SpillSite]:
    arch = detect_arch_from_disasm(asm_text)
    spills: List[SpillSite] = []

    cur_func: Optional[str] = None
    fn_insns: List[Tuple[int, str, str]] = []

    def flush_func() -> None:
        if not cur_func or not fn_insns:
            return
        f_start = fn_insns[0][0]
        uses_frame_ptr = _function_establishes_frame_pointer(arch, fn_insns)
        loops: List[Tuple[int, int]] = []

        for addr, mnem, ops in fn_insns:
            lm = mnem.lower()
            if arch == "x86_64":
                if lm.startswith("j") and lm not in ("jmpq",) or lm == "jmp":
                    if not ops.startswith("*"):
                        m = X86_BR_TARGET_RE.search(ops)
                        if m:
                            tgt = int(m.group(1), 16)
                            if f_start <= tgt < addr:
                                loops.append((tgt, addr))
            else:
                if lm in ("b", "cbz", "cbnz", "tbz", "tbnz") or lm.startswith("b."):
                    m = ARM64_BR_TARGET_RE.search(ops)
                    if m:
                        tgt = int(m.group(1), 16)
                        if f_start <= tgt < addr:
                            loops.append((tgt, addr))
                    else:
                        toks = [t.strip().lstrip("#") for t in ops.split(",")]
                        last_tok = toks[-1].split()[0] if toks and toks[-1].split() else ""
                        if re.fullmatch(r"(?:0x)?[0-9a-fA-F]+", last_tok):
                            tgt = int(last_tok, 16)
                            if f_start <= tgt < addr:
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
                        candidates.append((a, mn, ops, sls, rw))

            spilled_slots = w_slots & r_slots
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

    for line in asm_text.splitlines():
        fm = FUNC_HDR_RE.match(line)
        if fm:
            flush_func()
            cur_func = fm.group(2).strip()
            fn_insns = []
            continue
        if cur_func is None:
            continue
        im = INSN_RE.match(line) or INSN_NOHEX_RE.match(line)
        if im:
            fn_insns.append((int(im.group(1), 16), im.group(2), im.group(3)))

    flush_func()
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

    errors: List[str] = []
    obj_paths: List[Path] = []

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
        cmd = [objdump_bin, "-d", "-C", str(obj)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            cmd_str = " ".join(cmd)
            errors.append(f"`{cmd_str}` failed (rc={proc.returncode}): {proc.stderr.strip()}")
            continue
        all_spills.extend(analyze_disassembly_text(proc.stdout, obj.name))

    zmm_spills = [s for s in all_spills if s.arch == "x86_64"]
    q_spills = [s for s in all_spills if s.arch == "arm64"]

    tools_label = ", ".join(sorted(tools_used)) if tools_used else "none"
    summary = [
        f"Audited {len(unique_objs)} compiled SIMD kernel artifacts via `{tools_label}`.",
        f"Hot-loop ZMM spills = {len(zmm_spills)}; Hot-loop ARM64 Q spills = {len(q_spills)} "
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

    print(
        "[PASS] verify_simd_spills.py --self-test: all 8 x86-64 %zmm, ARM64 Q/SVE Z/P-register, "
        "-fomit-frame-pointer %rbp, cross-arch ELF, and ratchet-ceiling self-tests passed!"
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
