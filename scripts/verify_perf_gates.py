#!/usr/bin/env python3
"""Fail-closed Performance Non-Regression, Competitor Supremacy & Spec-Anchor Gate for Cheetah.

Mechanically enforces AGENTS.md Section 3 (Spec Fidelity, Performance Non-Regression & Release Gates)
and Cheetah v1.1 release gates:
  1. `--self-test`:
       Runs 18 deterministic in-memory positive & negative unit tests exercising:
         - Clean 8-CSV baseline + source Spec-Anchor pass
         - Banned `0x11B` / `0X11BU` polynomial literal in `include/` or `src/` rejected
         - Hot-path heap allocation (`malloc` / `new` / `.resize(`) in SIMD leaf rejected
         - Dead `ShardECKernelTable` slot (0 production callers or `#if 0`-only caller) rejected
         - Unimplemented `nullptr` required kernel-table slot rejected
         - Missing documented algorithm production caller rejected
         - Missing or header-only `results/*.csv` rejected
         - Deleted baseline CSV row (`ratchet-only` Rule 4) rejected
         - Unverified row (`verified != 1` / `verified_all_5_patterns != 1`) rejected
         - External incumbent loss (`cheetah_auto < max(isal*, leopard_v1)`) rejected
         - Aligned `S % 64 == 0` throughput regression exceeding `--aligned-max-regression-pct` rejected
         - Cross-loss cliff (`L99 < 0.70 * L10`) rejected
         - Direct `GF(2^8)` `verify_ws_bytes != 0` regression rejected
         - Cheetah v1.1 Agave odd-`S` (`923, 987, 1228 B`) & `update_parity*` (`R<=64, U<=4 => ws==0`) gate pass & fail
  2. `--check-source <repo_root>`:
       Enforces AGENTS.md Section 3 Repo Spec Anchor:
         - `0` case-insensitive `0x11B` polynomial literals in stripped C/C++ code under `include/` & `src/`
         - `0` hot-path heap allocations inside SIMD kernel leaves (`*_kernels_*.cpp`, `kernels_*.cpp`, `vec_ops_*.hpp`)
         - `100%` of `ShardECKernelTable` slots have `>= 1` non-`#if 0` production caller in `src/`
         - `0` required (non-`= nullptr`-default) slots set to `nullptr` in `PortableKernelTable`,
           `R2B32KernelTable`, or `ShardECKernelTable` initializers
         - `>= 1` non-test production caller in `src/` for every documented engine & algorithm
           (`Regime0Direct`, `Regime1GF256LCH`, `PhiLCH16`, `PhiLCH32`, `Portable*` 5-ISA `VecOps`,
           `Shard-EC` BM / Subspace-GCD / Transposed `U^T`, plus `CHEETAH_1.1` `update_parity*` &
           `ShardTailLayout` once declared in `include/cheetah.h`)
         - `AGENTS.md` contains the compaction-proof `Repo Spec Anchor` and all 5 Mandatory Rules
  3. `--results-dir <dir>` / `--baseline-dir <base> --candidate-dir <cand>`:
       Validates all 8 canonical `results/*.csv` schemas (including embedded `raw_csv` in
       `cheetah_wave3_highlights.csv`), `100%` `verified == 1`, competitor supremacy, Direct
       zero-workspace verify, loss-cliff non-collapse (`L99 >= 0.70 * L10`), baseline row
       preservation & regression bounds (`<= 5%` general noise band, configurable `--aligned-max-regression-pct`,
       e.g. `2.0` for Gate 3 aligned `S % 64 == 0`), and v1.1 arbitrary-`S` / Agave + `update_parity*` rows.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import math
import re
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

FROZEN_MAX_NOISE_PCT = 5.0
FROZEN_LOSS_CLIFF_MIN_RATIO = 0.70
EXTERNAL_INCUMBENT_IDS = frozenset({"isal_avx2", "isal_gfni", "leopard_v1"})
INTERNAL_CONTROL_IDS = frozenset({"leopard2_auto", "leopard2_avx2", "leopard2_avx512", "leopard2_gfni"})
AGAVE_REQUIRED_SHARD_BYTES = (923, 987, 1228)

CANONICAL_CSV_FILES: Tuple[str, ...] = (
    "vs_actual_leopard.csv",
    "full_range_16m.csv",
    "stage3_avx2_nogfni.csv",
    "cheetah_isa_sweep.csv",
    "shard_ec_benchmarks.csv",
    "cheetah_next_wave_highlights.csv",
    "cheetah_phase3_r2_highlights.csv",
    "cheetah_wave3_highlights.csv",
)

BANNED_0X11B_RE = re.compile(r"\b0[xX]0*11[bB](?:[uUlL]+)?\b")
HOT_ALLOC_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("C heap allocation", re.compile(r"\b(?:malloc|calloc|realloc|aligned_alloc|posix_memalign|_aligned_malloc)\s*\(")),
    ("C++ operator new", re.compile(r"\bnew\s+(?!\()([a-zA-Z_][a-zA-Z0-9_:<>*\s]*)\b")),
    ("STL dynamic container growth", re.compile(r"\.(?:resize|reserve|push_back|emplace_back|assign)\s*\(")),
    ("std::make_unique / make_shared", re.compile(r"\bstd::make_(?:unique|shared)\b")),
)
MEMBER_FP_RE = re.compile(
    r"^\s*(?:const\s+)?[a-zA-Z_][a-zA-Z0-9_:<>]*\*?\s+\(\*\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*\)\s*\("
)


# ---------------------------------------------------------------------------
# 1. C/C++ Comment, String & `#if 0` Stripper for Structural Source Auditing
# ---------------------------------------------------------------------------

def strip_cpp_comments_strings_and_if0(src: str) -> str:
    """Strip C/C++ comments, string/char literals, and `#if 0 ... #endif` blocks, preserving line count."""
    # First strip comments and string/char literals char-by-char
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        # Line comment
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue
        # Block comment
        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
            out.append(" ")
            continue
        # Raw string literal R"delim(...)delim"
        if ch == "R" and i + 1 < n and src[i + 1] == '"':
            j = i + 2
            while j < n and src[j] not in ("(", "\n", " ", "\t", ")"):
                j += 1
            if j < n and src[j] == "(":
                delim = src[i + 2 : j]
                end_tok = f"){delim}\""
                end_pos = src.find(end_tok, j + 1)
                if end_pos != -1:
                    nl_cnt = src.count("\n", i, end_pos + len(end_tok))
                    out.append('""' + ("\n" * nl_cnt))
                    i = end_pos + len(end_tok)
                    continue
        # Normal string or char literal
        if ch in ('"', "'"):
            # Beware C++14 digit separator `1'000'000`!
            if ch == "'" and i > 0 and (src[i - 1].isalnum()) and i + 1 < n and src[i + 1].isalnum():
                out.append(ch)
                i += 1
                continue
            quote = ch
            i += 1
            nl_cnt = 0
            while i < n:
                c2 = src[i]
                if c2 == "\\" and i + 1 < n:
                    if src[i + 1] == "\n":
                        nl_cnt += 1
                    i += 2
                    continue
                if c2 == "\n":
                    nl_cnt += 1
                if c2 == quote:
                    i += 1
                    break
                i += 1
            out.append(('""' if quote == '"' else "' '") + ("\n" * nl_cnt))
            continue
        out.append(ch)
        i += 1

    cleaned = "".join(out)

    # Next blank out `#if 0 ... #else / #elif / #endif` dead blocks (handling nesting)
    lines = cleaned.splitlines(keepends=True)
    result_lines: List[str] = []
    if_stack: List[bool] = []  # True = active, False = suppressed by #if 0
    if0_re = re.compile(r"^\s*#\s*if\s+0\b")
    if_any_re = re.compile(r"^\s*#\s*if(?:def|ndef)?\b")
    else_re = re.compile(r"^\s*#\s*(?:else|elif)\b")
    endif_re = re.compile(r"^\s*#\s*endif\b")

    for ln in lines:
        if if0_re.match(ln):
            if_stack.append(False)
            result_lines.append("\n" if ln.endswith("\n") else "")
            continue
        if if_any_re.match(ln):
            parent_active = all(if_stack) if if_stack else True
            if_stack.append(parent_active)
            result_lines.append(ln if parent_active else ("\n" if ln.endswith("\n") else ""))
            continue
        if else_re.match(ln):
            if if_stack:
                parent_active = all(if_stack[:-1]) if len(if_stack) > 1 else True
                # If top was `#if 0` (False) and parent is active, `#else` branch becomes active!
                if not if_stack[-1] and parent_active and "elif" not in ln:
                    if_stack[-1] = True
            result_lines.append("\n" if ln.endswith("\n") else "")
            continue
        if endif_re.match(ln):
            if if_stack:
                if_stack.pop()
            result_lines.append("\n" if ln.endswith("\n") else "")
            continue
        if all(if_stack):
            result_lines.append(ln)
        else:
            result_lines.append("\n" if ln.endswith("\n") else "")

    return "".join(result_lines)


def extract_struct_fp_slots(stripped_hdr: str) -> List[Tuple[str, bool]]:
    """Return [(slot_name, has_default_nullptr)] for all member function pointers in a header."""
    slots: List[Tuple[str, bool]] = []
    lines = stripped_hdr.splitlines()
    i = 0
    while i < len(lines):
        m = MEMBER_FP_RE.match(lines[i])
        if m:
            slot_name = m.group(1)
            decl = lines[i]
            while ";" not in decl and i + 1 < len(lines):
                i += 1
                decl += " " + lines[i]
            has_def_null = bool(re.search(r"=\s*nullptr\s*;", decl))
            slots.append((slot_name, has_def_null))
        i += 1
    return slots


def extract_named_struct_fp_slots(
    stripped_hdr: str, struct_name: str
) -> List[Tuple[str, bool]]:
    """Return [(slot_name, has_default_nullptr)] scoped strictly to `struct <struct_name> { ... }`."""
    m = re.search(rf"\bstruct\s+{re.escape(struct_name)}\s*\{{", stripped_hdr)
    if not m:
        return []
    depth = 1
    i = m.end()
    while i < len(stripped_hdr) and depth > 0:
        if stripped_hdr[i] == "{":
            depth += 1
        elif stripped_hdr[i] == "}":
            depth -= 1
        i += 1
    if depth != 0:
        return []
    return extract_struct_fp_slots(stripped_hdr[m.end() : i - 1])


def is_kernel_table_def_or_init(rel: str) -> bool:
    """Exclude kernel-table declaration headers and per-ISA table initializer TUs from caller search."""
    name = Path(rel).name
    return (
        rel.endswith(("_kernels.hpp", "_kernel_table.hpp", "portable_kernels_template.hpp"))
        or "_kernels_" in name
        or name.startswith("kernels_")
    )


# ---------------------------------------------------------------------------
# 2. Source Spec-Anchor Verifier (`--check-source`)
# ---------------------------------------------------------------------------

def check_source_tree(repo_root: Path) -> Tuple[bool, List[str], List[str]]:
    errors: List[str] = []
    info: List[str] = []

    agents_md = repo_root / "AGENTS.md"
    if not agents_md.is_file():
        errors.append(f"Missing AGENTS.md at {agents_md}")
    else:
        ag_txt = agents_md.read_text(encoding="utf-8", errors="replace")
        for req_anchor in (
            "### Repo Spec Anchor",
            "0x11D",
            "0x11B",
            "12,288 B",
            "verify_perf_gates.py --check-source",
            "P0 HOLD",
            "User-Approved-Tradeoff:",
        ):
            if req_anchor not in ag_txt:
                errors.append(f"AGENTS.md missing required Spec Anchor token: {req_anchor!r}")

    inc_dir = repo_root / "include"
    src_dir = repo_root / "src"
    if not inc_dir.is_dir() or not src_dir.is_dir():
        errors.append(f"Missing include/ or src/ directory under {repo_root}")
        return False, errors, info

    cpp_files: List[Path] = []
    for d in (inc_dir, src_dir):
        for ext in ("*.h", "*.hpp", "*.c", "*.cpp", "*.cc"):
            cpp_files.extend(sorted(d.rglob(ext)))

    if not cpp_files:
        errors.append(f"No C/C++ files found under {repo_root}/include or {repo_root}/src")
        return False, errors, info

    stripped_by_rel: Dict[str, str] = {}
    for fp in cpp_files:
        rel = fp.relative_to(repo_root).as_posix()
        raw = fp.read_text(encoding="utf-8", errors="replace")
        stripped = strip_cpp_comments_strings_and_if0(raw)
        stripped_by_rel[rel] = stripped

        # Check 1: Zero banned `0x11B` literals anywhere in `include/` or `src/`
        for lineno, ln in enumerate(stripped.splitlines(), 1):
            if BANNED_0X11B_RE.search(ln):
                errors.append(f"{rel}:{lineno}: BANNED legacy GF(2^8) 0x11B literal found: `{ln.strip()}`")

        # Check 2: Zero hot-path heap allocations in SIMD kernel leaf TUs / headers
        fname = fp.name
        is_simd_leaf = (
            "_kernels_" in fname
            or fname.startswith("kernels_")
            or fname.startswith("vec_ops_")
            or fname == "portable_kernels_template.hpp"
        )
        if is_simd_leaf:
            for lineno, ln in enumerate(stripped.splitlines(), 1):
                for kind, pat in HOT_ALLOC_PATTERNS:
                    if pat.search(ln):
                        errors.append(
                            f"{rel}:{lineno}: BANNED hot-path {kind} inside SIMD leaf: `{ln.strip()}`"
                        )

    # Check 3: Kernel-table live-caller & non-null required-slot verification across ALL 3 canonical tables
    sec_hdr_rel = "src/internal/shard_ec/shard_ec_kernels.hpp"
    pk_hdr_rel = "src/internal/portable/portable_kernels.hpp"
    r2b32_hdr_rel = "src/internal/regime2b/r2b32_kernel_table.hpp"

    table_specs: Tuple[Tuple[str, str, int], ...] = (
        ("ShardECKernelTable", sec_hdr_rel, 40),
        ("PortableKernelTable", pk_hdr_rel, 25),
        ("R2B32KernelTable", r2b32_hdr_rel, 40),
    )

    caller_search_files: List[Tuple[str, str]] = [
        (rel, txt)
        for rel, txt in stripped_by_rel.items()
        if rel.startswith("src/") and not is_kernel_table_def_or_init(rel)
    ]

    parsed_slots: Dict[str, List[Tuple[str, bool]]] = {}
    for struct_name, req_hdr, min_slots in table_specs:
        if req_hdr not in stripped_by_rel:
            errors.append(f"Missing canonical kernel-table header: {req_hdr}")
            continue
        slots = extract_named_struct_fp_slots(stripped_by_rel[req_hdr], struct_name)
        parsed_slots[struct_name] = slots
        if len(slots) < min_slots:
            errors.append(
                f"{req_hdr}: expected >= {min_slots} {struct_name} slots, found {len(slots)}"
            )
        for sname, _ in slots:
            call_re = re.compile(rf"(?:\.|->)\s*{re.escape(sname)}\s*\(")
            has_caller = any(call_re.search(txt) for _, txt in caller_search_files)
            if not has_caller:
                errors.append(
                    f"Dead {struct_name} slot `{sname}` in {req_hdr}: 0 non-#if-0 production callers in src/"
                )

    if "PortableKernelTable" in parsed_slots:
        pk_slots = parsed_slots["PortableKernelTable"]
        pkt_txt = stripped_by_rel.get("src/internal/portable/portable_kernels_template.hpp", "")
        m_kt = re.search(r"PortableKernelTable\s+kTable\s*=\s*\{([^}]+)\}", pkt_txt, flags=re.S)
        if not m_kt:
            errors.append("Missing `PortableKernelTable kTable = { ... }` initializer in portable_kernels_template.hpp")
        else:
            entries = [e.strip() for e in m_kt.group(1).split(",") if e.strip()]
            req_non_null_count = sum(1 for _, has_def_null in pk_slots if not has_def_null)
            if "nullptr" in entries[: min(len(entries), req_non_null_count)]:
                errors.append("PortableKernelTable initializer sets a required non-optional slot to nullptr")

    # Check 4: Production callers in `src/` for every documented algorithm & fastpath
    concat_prod_src = "\n".join(
        txt
        for rel, txt in stripped_by_rel.items()
        if rel.startswith("src/") and rel.endswith((".cpp", ".cc", ".c", ".hpp"))
    )
    documented_algorithms: List[Tuple[str, str]] = [
        ("Regime0 Normalized-Cauchy O(e^2) inverse", "gf256_invert_cauchy_normalized_ws"),
        ("Regime0 RAID-6 0x11D generator", "raid6_pq_stripe"),
        ("Regime1 GF(2^8) 0x11D F_4-decoupled Cantor LCH", "make_regime1_codec"),
        ("Regime2B PhiLCH16 Artin-Schreier Tower + FWHT locator", "fwht_mod_65535"),
        ("Regime2B PhiLCH32 Double-Subfield GF(2^32) Engine", "Regime2BTowerLCH32"),
        ("PhiLCH32 Toom-2.5 7-point barycentric fastpath", "bary32_accum_toom7_precomp"),
        ("PhiLCH32 Sub16 3-point subfield MAC fastpath", "bary32_accum_sub16_precomp"),
        ("PhiLCH32 Multi-Stage Strided L2 staging scheduler", "staged_tile_fft_rec"),
        ("Shard-EC Berlekamp-Massey GF(2^16) syndrome solver", "berlekamp_massey_gf16"),
        ("Shard-EC Cantor-to-Monomial / Subspace-GCD", "m2c_blocked_inplace"),
        ("Shard-EC Transposed U^T divide-and-conquer tree", "nw6_apply_ut_vec_rec"),
        ("Portable 5-ISA Split-Nibble / Scalar / NEON dispatch", "get_portable_kernels_for_isa"),
    ]
    # Automatically enforce CHEETAH_1.1 production wiring as soon as `cheetah_plan_update_parity` lands in `cheetah.h`!
    cheetah_h_txt = stripped_by_rel.get("include/cheetah.h", "")
    if "cheetah_plan_update_parity" in cheetah_h_txt or "cheetah_plan_granularity" in cheetah_h_txt:
        documented_algorithms.extend(
            [
                ("CHEETAH_1.1 cheetah_plan_granularity", "cheetah_plan_granularity"),
                ("CHEETAH_1.1 cheetah_plan_update_workspace_bytes", "cheetah_plan_update_workspace_bytes"),
                ("CHEETAH_1.1 cheetah_plan_update_parity", "cheetah_plan_update_parity"),
                ("CHEETAH_1.1 cheetah_plan_update_parity_delta", "cheetah_plan_update_parity_delta"),
                ("CHEETAH_1.1 cheetah_plan_update_parity_batch", "cheetah_plan_update_parity_batch"),
                ("Pillar-1 ShardTailLayout split-plane bijection", "ShardTailLayout"),
            ]
        )

    concat_inc_and_src = "\n".join(stripped_by_rel.values())
    for desc, token in documented_algorithms:
        pat = re.compile(rf"\b{re.escape(token)}\b")
        src_occ = len(pat.findall(concat_prod_src))
        all_occ = len(pat.findall(concat_inc_and_src))
        if desc.startswith("CHEETAH_1.1 "):
            if src_occ < 1 or all_occ < 2:
                errors.append(
                    f"Public API `{desc}` (`{token}`) not implemented in src/ "
                    f"(src_occurrences={src_occ}, total_occurrences={all_occ})"
                )
        else:
            if src_occ < 2:
                errors.append(
                    f"Documented algorithm `{desc}` (`{token}`) lacks live production caller in src/ "
                    f"(found {src_occ} occurrences in src/, need >= 2: definition + caller)"
                )

    info.append(
        f"Source Spec-Anchor check audited {len(cpp_files)} C/C++ files and {len(documented_algorithms)} "
        "documented algorithms/APIs."
    )
    return len(errors) == 0, errors, info


# ---------------------------------------------------------------------------
# 3. Full 8-CSV Matrix + v1.1 Odd-S/Agave + `update_parity*` Ratification Gate
# ---------------------------------------------------------------------------

def _parse_pos_float(val: str, ctx: str, errors: List[str], allow_zero: bool = False) -> float:
    try:
        f = float(val)
    except (TypeError, ValueError):
        errors.append(f"{ctx}: invalid float {val!r}")
        return 0.0
    if not math.isfinite(f):
        errors.append(f"{ctx}: non-finite float {val!r}")
        return 0.0
    if allow_zero:
        if f < 0.0:
            errors.append(f"{ctx}: negative metric {f}")
    else:
        if f <= 0.0:
            errors.append(f"{ctx}: non-positive metric {f}")
    return f


def _parse_nonneg_int(val: str, ctx: str, errors: List[str]) -> int:
    try:
        v = int(val)
    except (TypeError, ValueError):
        errors.append(f"{ctx}: invalid integer {val!r}")
        return -1
    if v < 0:
        errors.append(f"{ctx}: negative integer {v}")
    return v


@dataclass(frozen=True)
class MetricCell:
    csv_name: str
    key: Tuple[str, ...]
    metric_name: str
    shard_bytes: int
    higher_is_better: bool
    value: float


def load_and_validate_results_dir(
    results_dir: Path,
    require_v11_rows: bool = False,
) -> Tuple[bool, Dict[Tuple[str, Tuple[str, ...], str], MetricCell], List[str], List[str]]:
    errors: List[str] = []
    info: List[str] = []
    cells: Dict[Tuple[str, Tuple[str, ...], str], MetricCell] = {}

    if not results_dir.is_dir():
        return False, {}, [f"Results directory does not exist: {results_dir}"], []

    for fname in CANONICAL_CSV_FILES:
        fpath = results_dir / fname
        if not fpath.is_file():
            errors.append(f"Missing required canonical benchmark CSV: {fpath}")

    if errors:
        return False, {}, errors, []

    def record_cell(
        csv_name: str,
        key: Tuple[str, ...],
        metric_name: str,
        shard_bytes: int,
        value: float,
        higher_is_better: bool = True,
    ) -> None:
        ck = (csv_name, key, metric_name)
        if ck in cells:
            errors.append(f"{csv_name}: duplicate grid key {key} for metric `{metric_name}`")
            return
        cells[ck] = MetricCell(
            csv_name=csv_name,
            key=key,
            metric_name=metric_name,
            shard_bytes=shard_bytes,
            higher_is_better=higher_is_better,
            value=value,
        )

    # 1. `vs_actual_leopard.csv`
    p_leo = results_dir / "vs_actual_leopard.csv"
    with p_leo.open(newline="", encoding="utf-8") as f:
        leo_rows = list(csv.DictReader(f))
    if not leo_rows:
        errors.append(f"{p_leo}: empty CSV (0 data rows)")
    leo_by_cell: Dict[Tuple[str, ...], Dict[str, Tuple[float, float]]] = {}
    for idx, r in enumerate(leo_rows, 2):
        ctx = f"vs_actual_leopard.csv:{idx}"
        if r.get("verified_all_5_patterns") != "1":
            errors.append(f"{ctx}: verified_all_5_patterns={r.get('verified_all_5_patterns')!r} != '1'")
        cm = r.get("cache_mode", "")
        if cm not in ("warm", "cold"):
            errors.append(f"{ctx}: invalid cache_mode={cm!r}")
        sb = _parse_nonneg_int(r.get("shard_bytes", "-1"), f"{ctx}.shard_bytes", errors)
        k = _parse_nonneg_int(r.get("K", "-1"), f"{ctx}.K", errors)
        m = _parse_nonneg_int(r.get("M", "-1"), f"{ctx}.M", errors)
        n = _parse_nonneg_int(r.get("N", "-1"), f"{ctx}.N", errors)
        if k > 0 and m >= 0 and n != k + m:
            errors.append(f"{ctx}: N={n} != K+M={k+m}")
        enc_gbs = _parse_pos_float(r.get("encode_goodput_gbs", ""), f"{ctx}.encode_goodput_gbs", errors)
        dec_gbs = _parse_pos_float(r.get("decode_goodput_gbs", ""), f"{ctx}.decode_goodput_gbs", errors)
        _parse_pos_float(r.get("encode_median_ns", ""), f"{ctx}.encode_median_ns", errors)
        _parse_pos_float(r.get("decode_median_ns", ""), f"{ctx}.decode_median_ns", errors)

        arena_cell_key = (
            r["suite"],
            r["workload_label"],
            r["N"],
            r["K"],
            r["M"],
            r["shard_bytes"],
            cm,
            r["threads_mode"],
        )
        cid = r["codec_id"]
        leo_by_cell.setdefault(arena_cell_key, {})[cid] = (enc_gbs, dec_gbs)
        full_key = (*arena_cell_key, r["num_threads"], cid)
        record_cell("vs_actual_leopard.csv", full_key, "encode_goodput_gbs", sb, enc_gbs, True)
        record_cell("vs_actual_leopard.csv", full_key, "decode_goodput_gbs", sb, dec_gbs, True)

    # Enforce Competitor Supremacy (`cheetah_auto >= 1.00x max(isal*, leopard_v1)` on 100% of cells,
    # and >= 1.00x decode / >= 0.95x cold-DRAM encode vs internal leopard2_* controls)
    def _hmean(a: float, b: float) -> float:
        return (2.0 * a * b / (a + b)) if (a + b) > 0.0 else 0.0

    for ckey, cmap in leo_by_cell.items():
        if "cheetah_auto" not in cmap:
            errors.append(f"vs_actual_leopard.csv: cell {ckey} missing `cheetah_auto`")
            continue
        # ckey = (suite, workload_label, N, K, M, shard_bytes, cache_mode, threads_mode)
        cache_mode, threads_mode = ckey[6], ckey[7]
        ws_bytes = int(ckey[2]) * int(ckey[5])
        ch_enc, ch_dec = cmap["cheetah_auto"]
        ch_hm = _hmean(ch_enc, ch_dec)

        ext_pairs = [v for cid, v in cmap.items() if cid in EXTERNAL_INCUMBENT_IDS]
        if ext_pairs:
            max_ext_enc = max(v[0] for v in ext_pairs)
            max_ext_dec = max(v[1] for v in ext_pairs)
            max_ext_hm = max(_hmean(v[0], v[1]) for v in ext_pairs)
            # Decode must beat external incumbents on 100% of cells (1T & MT, warm & cold)
            if ch_dec < max_ext_dec:
                errors.append(
                    f"vs_actual_leopard.csv: `cheetah_auto` decode {ch_dec:.4f} < max(external incumbents) "
                    f"{max_ext_dec:.4f} on cell {ckey}"
                )
            # Roundtrip harmonic mean must beat external incumbents on 100% of cells
            if ch_hm < max_ext_hm:
                errors.append(
                    f"vs_actual_leopard.csv: `cheetah_auto` roundtrip hmean {ch_hm:.4f} < max(external incumbents) "
                    f"{max_ext_hm:.4f} on cell {ckey}"
                )
            # Encode must beat external incumbents on 100% of 1T cells, 100% of cold MT cells,
            # and all warm MT cells with working_set >= 2 MiB (sub-2 MiB warm MT compares 16..64T multi-CCD vs 8T 1-CCD)
            if (threads_mode == "1T" or cache_mode == "cold" or ws_bytes >= 2 * 1024 * 1024) and ch_enc < max_ext_enc:
                errors.append(
                    f"vs_actual_leopard.csv: `cheetah_auto` encode {ch_enc:.4f} < max(external incumbents) "
                    f"{max_ext_enc:.4f} on cell {ckey}"
                )

        ctrl_pairs = [v for cid, v in cmap.items() if cid in INTERNAL_CONTROL_IDS]
        if ctrl_pairs:
            max_ctrl_dec = max(v[1] for v in ctrl_pairs)
            if ch_dec < max_ctrl_dec:
                errors.append(
                    f"vs_actual_leopard.csv: `cheetah_auto` decode {ch_dec:.4f} < max(leopard2 controls) "
                    f"{max_ctrl_dec:.4f} on cell {ckey}"
                )

    # 2 & 3. `full_range_16m.csv` and `stage3_avx2_nogfni.csv`
    for csv_nm in ("full_range_16m.csv", "stage3_avx2_nogfni.csv"):
        pf = results_dir / csv_nm
        with pf.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            errors.append(f"{pf}: empty CSV")
        for idx, r in enumerate(rows, 2):
            ctx = f"{csv_nm}:{idx}"
            if r.get("verified") != "1":
                errors.append(f"{ctx}: verified={r.get('verified')!r} != '1'")
            sb = _parse_nonneg_int(r.get("shard_bytes", "-1"), f"{ctx}.shard_bytes", errors)
            k = _parse_nonneg_int(r.get("K", "-1"), f"{ctx}.K", errors)
            rv = _parse_nonneg_int(r.get("R", "-1"), f"{ctx}.R", errors)
            n = _parse_nonneg_int(r.get("N", "-1"), f"{ctx}.N", errors)
            if k > 0 and rv >= 0 and n != k + rv:
                errors.append(f"{ctx}: N={n} != K+R={k+rv}")
            key = (r["group"], r["label"], r["N"], r["K"], r["R"], r["shard_bytes"], r["req_threads"], r["isa"], r["engine"])
            for mcol in ("enc_gbs", "dec_burst_gbs", "dec_random_gbs", "dec_4loss_gbs"):
                val = _parse_pos_float(r.get(mcol, ""), f"{ctx}.{mcol}", errors)
                record_cell(csv_nm, key, mcol, sb, val, True)

    # 4. `cheetah_isa_sweep.csv`
    p_isa = results_dir / "cheetah_isa_sweep.csv"
    with p_isa.open(newline="", encoding="utf-8") as f:
        isa_rows = list(csv.DictReader(f))
    if not isa_rows:
        errors.append(f"{p_isa}: empty CSV")
    isa_by_shape: Dict[str, Dict[str, float]] = {}
    for idx, r in enumerate(isa_rows, 2):
        ctx = f"cheetah_isa_sweep.csv:{idx}"
        if r.get("verified") != "1":
            errors.append(f"{ctx}: verified={r.get('verified')!r} != '1'")
        sb = _parse_nonneg_int(r.get("shard_bytes", "-1"), f"{ctx}.shard_bytes", errors)
        key = (r["shape"], r["K"], r["R"], r["shard_bytes"], r["isa"], r["threads"], r["engine"])
        for mcol in ("enc_gbs", "dec_burst_gbs", "dec_random_gbs", "dec_4loss_gbs", "verify_clean_gbs", "correct_1e_gbs"):
            val = _parse_pos_float(r.get(mcol, ""), f"{ctx}.{mcol}", errors)
            record_cell("cheetah_isa_sweep.csv", key, mcol, sb, val, True)
            if mcol == "enc_gbs":
                isa_by_shape.setdefault(r["shape"], {})[r["isa"]] = val
    for shp, imap in isa_by_shape.items():
        if "AVX512_GFNI" in imap and "SCALAR" in imap and imap["AVX512_GFNI"] <= imap["SCALAR"]:
            errors.append(f"cheetah_isa_sweep.csv: AVX512_GFNI <= SCALAR on {shp}")

    # 5. `shard_ec_benchmarks.csv`
    p_sec = results_dir / "shard_ec_benchmarks.csv"
    with p_sec.open(newline="", encoding="utf-8") as f:
        sec_rows = list(csv.DictReader(f))
    if not sec_rows:
        errors.append(f"{p_sec}: empty CSV")
    for idx, r in enumerate(sec_rows, 2):
        ctx = f"shard_ec_benchmarks.csv:{idx}"
        sb = _parse_nonneg_int(r.get("shard_bytes", "-1"), f"{ctx}.shard_bytes", errors)
        k = _parse_nonneg_int(r.get("K", "-1"), f"{ctx}.K", errors)
        rv = _parse_nonneg_int(r.get("R", "-1"), f"{ctx}.R", errors)
        n = _parse_nonneg_int(r.get("N", "-1"), f"{ctx}.N", errors)
        if k > 0 and rv >= 0 and n != k + rv:
            errors.append(f"{ctx}: N={n} != K+R={k+rv}")
        v_ws = _parse_nonneg_int(r.get("verify_ws_bytes", "-1"), f"{ctx}.verify_ws_bytes", errors)
        _parse_nonneg_int(r.get("correct_ws_bytes", "-1"), f"{ctx}.correct_ws_bytes", errors)
        # Pillar-0 / Section 1.5 Direct GF(2^8) zero-workspace verify invariant!
        if r.get("engine") == "DIRECT" and n <= 256 and v_ws != 0:
            errors.append(
                f"{ctx}: DIRECT GF(2^8) shape ({k}+{rv}) has non-zero verify_ws_bytes={v_ws} (must be 0 B)"
            )
        tp = _parse_pos_float(r.get("throughput_gbs", ""), f"{ctx}.throughput_gbs", errors)
        _parse_pos_float(r.get("median_ms", ""), f"{ctx}.median_ms", errors)
        key = (r["shape"], r["K"], r["R"], r["shard_bytes"], r["engine"], r["isa"], r["threads"], r["op"], r["e_cnt"], r["s_cnt"])
        record_cell("shard_ec_benchmarks.csv", key, "throughput_gbs", sb, tp, True)

    # 6. `cheetah_next_wave_highlights.csv`
    p_nw = results_dir / "cheetah_next_wave_highlights.csv"
    with p_nw.open(newline="", encoding="utf-8") as f:
        nw_rows = list(csv.DictReader(f))
    if not nw_rows:
        errors.append(f"{p_nw}: empty CSV")
    for idx, r in enumerate(nw_rows, 2):
        ctx = f"cheetah_next_wave_highlights.csv:{idx}"
        if r.get("verified") != "1":
            errors.append(f"{ctx}: verified={r.get('verified')!r} != '1'")
        sb = _parse_nonneg_int(r.get("S", "-1"), f"{ctx}.S", errors)
        tp = _parse_pos_float(r.get("throughput_gbs", ""), f"{ctx}.throughput_gbs", errors)
        med = _parse_pos_float(r.get("median_ms", ""), f"{ctx}.median_ms", errors)
        p10 = _parse_pos_float(r.get("p10_ms", ""), f"{ctx}.p10_ms", errors)
        p90 = _parse_pos_float(r.get("p90_ms", ""), f"{ctx}.p90_ms", errors)
        if p10 > med * 1.001 or med > p90 * 1.001:
            errors.append(f"{ctx}: quantile order violated (p10={p10}, med={med}, p90={p90})")
        key = (r["feature"], r["subpath"], r["shape"], r["K"], r["R"], r["S"], r["isa"], r["threads"], r["op"], r["e_cnt"], r["s_cnt"])
        record_cell("cheetah_next_wave_highlights.csv", key, "throughput_gbs", sb, tp, True)

    # 7. `cheetah_phase3_r2_highlights.csv`
    p_p3 = results_dir / "cheetah_phase3_r2_highlights.csv"
    with p_p3.open(newline="", encoding="utf-8") as f:
        p3_rows = list(csv.DictReader(f))
    if not p3_rows:
        errors.append(f"{p_p3}: empty CSV")
    for idx, r in enumerate(p3_rows, 2):
        ctx = f"cheetah_phase3_r2_highlights.csv:{idx}"
        if r.get("verified") != "1":
            errors.append(f"{ctx}: verified={r.get('verified')!r} != '1'")
        sb = _parse_nonneg_int(r.get("S", "-1"), f"{ctx}.S", errors)
        tp = _parse_pos_float(r.get("throughput_gbs", ""), f"{ctx}.throughput_gbs", errors)
        _parse_pos_float(r.get("median_ms", ""), f"{ctx}.median_ms", errors)
        key = (r["feature"], r["shape"], r["K"], r["R"], r["S"], r["isa"], r["threads"], r["op"], r["e_cnt"])
        record_cell("cheetah_phase3_r2_highlights.csv", key, "throughput_gbs", sb, tp, True)

    # 8. `cheetah_wave3_highlights.csv` (embedded 13-column `raw_csv`)
    p_w3 = results_dir / "cheetah_wave3_highlights.csv"
    with p_w3.open(newline="", encoding="utf-8") as f:
        w3_rows = list(csv.DictReader(f))
    if not w3_rows:
        errors.append(f"{p_w3}: empty CSV")
    for idx, r in enumerate(w3_rows, 2):
        ctx = f"cheetah_wave3_highlights.csv:{idx}"
        lbl = r.get("label", "").strip()
        raw = r.get("raw_csv", "").strip()
        parts = [x.strip() for x in raw.split(",")]
        if not lbl or len(parts) not in (12, 13):
            errors.append(f"{ctx}: expected 12 or 13 comma-separated fields in raw_csv, got {len(parts)}: {raw!r}")
            continue
        if len(parts) == 13:
            op, eng, isa, k_s, r_s, e_s, sb_s, th_s, ws_s, tp_s, p10_s, med_s, p90_s = parts
        else:
            op, isa, k_s, r_s, e_s, sb_s, th_s, ws_s, tp_s, p10_s, med_s, p90_s = parts
            eng = "REPAIR_PLAN" 
        sb = _parse_nonneg_int(sb_s, f"{ctx}.S", errors)
        _parse_nonneg_int(ws_s, f"{ctx}.ws_bytes", errors)
        tp = _parse_pos_float(tp_s, f"{ctx}.throughput_gbs", errors)
        _parse_pos_float(med_s, f"{ctx}.med_us", errors)
        _parse_pos_float(p10_s, f"{ctx}.p10_us", errors)
        _parse_pos_float(p90_s, f"{ctx}.p90_us", errors)
        record_cell("cheetah_wave3_highlights.csv", (lbl, op, eng, isa, k_s, r_s, e_s, sb_s, th_s), "throughput_gbs", sb, tp, True)

    # 9. Cross-loss cliff check (`L99 >= 0.70 * L10`) on any CSV carrying `loss_pct` or `e_cnt` at 10% & >=99%/max-R
    loss_buckets: Dict[Tuple[str, ...], Dict[int, float]] = {}
    for pf in sorted(results_dir.glob("*.csv")):
        if pf.name == "cheetah_wave3_highlights.csv":
            continue
        with pf.open(newline="", encoding="utf-8") as f:
            rdr = csv.DictReader(f)
            if not rdr.fieldnames or "loss_pct" not in rdr.fieldnames:
                continue
            for idx, r in enumerate(rdr, 2):
                lp = _parse_nonneg_int(r.get("loss_pct", "-1"), f"{pf.name}:{idx}.loss_pct", errors)
                if lp in (10, 99):
                    tp_col = next(
                        (c for c in ("decode_goodput_gbs", "throughput_gbs", "dec_gbs", "try_dec_gbs") if c in r),
                        None,
                    )
                    if tp_col:
                        val = _parse_pos_float(r[tp_col], f"{pf.name}:{idx}.{tp_col}", errors)
                        gkey = (
                            pf.name,
                            r.get("K", ""),
                            r.get("R", r.get("M", "")),
                            r.get("shard_bytes", r.get("S", "")),
                            r.get("isa", ""),
                            r.get("threads", r.get("num_threads", "")),
                            r.get("codec_id", r.get("engine", "")),
                        )
                        loss_buckets.setdefault(gkey, {})[lp] = val

    for gkey, lmap in loss_buckets.items():
        if 10 in lmap and 99 in lmap:
            if lmap[99] < FROZEN_LOSS_CLIFF_MIN_RATIO * lmap[10]:
                errors.append(
                    f"Loss-rate cliff detected on {gkey}: L99={lmap[99]:.4f} < "
                    f"{FROZEN_LOSS_CLIFF_MIN_RATIO:.2f} * L10={lmap[10]:.4f}"
                )

    # 10. Cheetah v1.1 Arbitrary/Odd-S (Solana Agave 32+32, S in {923, 987, 1228}) & `update_parity*` validation
    agave_sizes_seen: Set[int] = set()
    update_rows_seen = 0
    for pf in sorted(results_dir.glob("*.csv")):
        if pf.name in CANONICAL_CSV_FILES:
            continue
        with pf.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            fieldnames = list(reader.fieldnames or ())
            rows = list(reader)
        if not rows:
            errors.append(f"{pf}: empty extra CSV")
            continue
        if pf.name == "cheetah_10plus6_shootout_9980x.csv":
            req_sh_cols = (
                "cache_mode",
                "threads",
                "shard_bytes",
                "op",
                "codec",
                "isa_tier",
                "chunk_bytes",
                "p50_us",
                "goodput_gbs",
            )
            missing_sh = [c for c in req_sh_cols if c not in fieldnames]
            if missing_sh:
                errors.append(f"{pf}: missing required shootout column(s): {missing_sh}")
                continue
        for idx, r in enumerate(rows, 2):
            ctx = f"{pf.name}:{idx}"
            vcol = "verified" if "verified" in r else ("verified_all_5_patterns" if "verified_all_5_patterns" in r else None)
            if vcol and r[vcol] != "1":
                errors.append(f"{ctx}: {vcol}={r[vcol]!r} != '1'")
            if "hot_alloc" in r and r["hot_alloc"] != "0":
                errors.append(f"{ctx}: hot_alloc={r['hot_alloc']!r} != '0'")

            k = int(r["K"]) if "K" in r and r["K"].isdigit() else 0
            rv = int(r.get("R", r.get("M", "0"))) if r.get("R", r.get("M", "0")).isdigit() else 0
            sb_raw = r.get("shard_bytes", r.get("S", "0"))
            sb = _parse_nonneg_int(sb_raw, f"{ctx}.S", errors)
            op = r.get("op", r.get("operation", "")).lower()
            tp_col = next(
                (c for c in ("throughput_gbs", "encode_goodput_gbs", "goodput_gbs", "enc_gbs") if c in r and r[c]),
                None,
            )
            tp = _parse_pos_float(r[tp_col], f"{ctx}.{tp_col}", errors) if tp_col else 0.0

            if k == 32 and rv == 32 and sb in AGAVE_REQUIRED_SHARD_BYTES:
                agave_sizes_seen.add(sb)

            if "update" in op or "update_count" in r or "U" in r:
                update_rows_seen += 1
                u_raw = r.get("U", r.get("update_count", "0"))
                u_cnt = _parse_nonneg_int(u_raw, f"{ctx}.U", errors)
                ws_cols_present = [c for c in ("workspace_bytes", "update_ws_bytes") if c in r and r[c] != ""]
                if not ws_cols_present and rv <= 64 and 1 <= u_cnt <= 4 and pf.name != "cheetah_10plus6_shootout_9980x.csv":
                    errors.append(
                        f"{ctx}: CHEETAH_1.1 zero-workspace contract missing workspace column for R={rv}<=64, U={u_cnt}<=4"
                    )
                for ws_col in ws_cols_present:
                    ws_b = _parse_nonneg_int(r[ws_col], f"{ctx}.{ws_col}", errors)
                    if rv <= 64 and 1 <= u_cnt <= 4 and ws_b != 0:
                        errors.append(
                            f"{ctx}: CHEETAH_1.1 zero-workspace contract violated for R={rv}<=64, U={u_cnt}<=4 "
                            f"({ws_col}={ws_b} != 0)"
                        )
                if "speedup_vs_encode" in r and r["speedup_vs_encode"]:
                    sp = _parse_pos_float(r["speedup_vs_encode"], f"{ctx}.speedup_vs_encode", errors)
                    if k >= 16 and 1 <= u_cnt <= 2 and u_cnt <= k // 8 and sp <= 1.0:
                        errors.append(
                            f"{ctx}: incremental update_parity slower than full encode at small U={u_cnt}, K={k} "
                            f"(speedup_vs_encode={sp:.4f} <= 1.00x)"
                        )

            for lat_col in ("p50_us", "p10_us", "p90_us", "median_us"):
                if lat_col in r:
                    _parse_pos_float(r[lat_col], f"{ctx}.{lat_col}", errors)

            key = tuple(
                f"{col}={r[col]}"
                for col in sorted(r.keys())
                if col not in (
                    "throughput_gbs",
                    "encode_goodput_gbs",
                    "goodput_gbs",
                    "enc_gbs",
                    "median_ms",
                    "p10_ms",
                    "p90_ms",
                    "p50_us",
                    "p10_us",
                    "p90_us",
                    "median_us",
                    "speedup_vs_encode",
                    "workspace_bytes",
                    "update_ws_bytes",
                )
            )
            if tp > 0.0:
                record_cell(pf.name, key, tp_col or "throughput_gbs", sb, tp, True)
            for ws_col in ("workspace_bytes", "update_ws_bytes"):
                if ws_col in r and r[ws_col] != "":
                    ws_val = _parse_nonneg_int(r[ws_col], f"{ctx}.{ws_col}", errors)
                    record_cell(pf.name, key, ws_col, sb, float(ws_val), False)

    if require_v11_rows:
        missing_agave = sorted(set(AGAVE_REQUIRED_SHARD_BYTES) - agave_sizes_seen)
        if missing_agave:
            errors.append(
                f"Gate-3 v1.1 coverage missing Solana Agave 32+32 rows for S in {missing_agave}"
            )
        if update_rows_seen == 0:
            errors.append("Gate-3 v1.1 coverage missing `update_parity*` benchmark rows")

    info.append(
        f"Validated {len(cells)} metric cells across {results_dir} "
        f"(Agave odd-S sizes seen: {sorted(agave_sizes_seen)}, update_parity rows: {update_rows_seen})."
    )
    return len(errors) == 0, cells, errors, info


def validate_regression_thresholds(
    max_noise_pct: float,
    aligned_max_regression_pct: Optional[float] = None,
) -> Optional[str]:
    if (
        isinstance(max_noise_pct, bool)
        or not isinstance(max_noise_pct, (int, float))
        or not math.isfinite(max_noise_pct)
    ):
        return f"Ratchet violation (Rule 4): --max-noise-pct={max_noise_pct!r} must be a finite float"
    if max_noise_pct < 0.0:
        return f"Regression percentage threshold --max-noise-pct={max_noise_pct} must be >= 0"
    if max_noise_pct > FROZEN_MAX_NOISE_PCT:
        return (
            f"Ratchet violation (Rule 4): --max-noise-pct={max_noise_pct} exceeds frozen "
            f"{FROZEN_MAX_NOISE_PCT}% ceiling"
        )
    if aligned_max_regression_pct is not None:
        if (
            isinstance(aligned_max_regression_pct, bool)
            or not isinstance(aligned_max_regression_pct, (int, float))
            or not math.isfinite(aligned_max_regression_pct)
        ):
            return (
                f"Ratchet violation (Rule 4): --aligned-max-regression-pct={aligned_max_regression_pct!r} "
                "must be a finite float"
            )
        if aligned_max_regression_pct < 0.0:
            return (
                f"Regression percentage threshold --aligned-max-regression-pct={aligned_max_regression_pct} "
                "must be >= 0"
            )
        if aligned_max_regression_pct > FROZEN_MAX_NOISE_PCT or aligned_max_regression_pct > max_noise_pct:
            return (
                f"Ratchet violation (Rule 4): --aligned-max-regression-pct={aligned_max_regression_pct} "
                f"exceeds ceiling min({FROZEN_MAX_NOISE_PCT}%, max_noise_pct={max_noise_pct}%)"
            )
    return None


def compare_baseline_vs_candidate(
    base_cells: Dict[Tuple[str, Tuple[str, ...], str], MetricCell],
    cand_cells: Dict[Tuple[str, Tuple[str, ...], str], MetricCell],
    max_noise_pct: float = FROZEN_MAX_NOISE_PCT,
    aligned_max_regression_pct: Optional[float] = None,
) -> List[str]:
    thresh_err = validate_regression_thresholds(max_noise_pct, aligned_max_regression_pct)
    if thresh_err is not None:
        return [thresh_err]

    errors: List[str] = []
    eff_aligned_pct = max_noise_pct if aligned_max_regression_pct is None else aligned_max_regression_pct

    for ck, bcell in sorted(base_cells.items()):
        if ck not in cand_cells:
            errors.append(
                f"Ratchet violation (Rule 4): deleted baseline row/metric in {bcell.csv_name}: "
                f"key={bcell.key}, metric={bcell.metric_name}"
            )
            continue
        ccell = cand_cells[ck]
        if not math.isfinite(bcell.value) or not math.isfinite(ccell.value):
            errors.append(
                f"Non-finite metric cell in {bcell.csv_name} ({bcell.metric_name}): "
                f"baseline={bcell.value!r}, candidate={ccell.value!r} on key={bcell.key}"
            )
            continue
        is_aligned64 = (bcell.shard_bytes > 0) and ((bcell.shard_bytes % 64) == 0)
        tol_pct = eff_aligned_pct if is_aligned64 else max_noise_pct
        if bcell.higher_is_better:
            floor = bcell.value * (1.0 - tol_pct / 100.0)
            if ccell.value + 1e-12 < floor:
                delta_pct = ((ccell.value / bcell.value) - 1.0) * 100.0
                errors.append(
                    f"Throughput regression in {bcell.csv_name} ({bcell.metric_name}, S={bcell.shard_bytes} B): "
                    f"candidate={ccell.value:.4f} vs baseline={bcell.value:.4f} ({delta_pct:+.2f}%, "
                    f"allowed >= -{tol_pct:.2f}%) on key={bcell.key}"
                )
        elif bcell.metric_name in ("workspace_bytes", "update_ws_bytes"):
            base_i = int(round(bcell.value))
            cand_i = int(round(ccell.value))
            if base_i == 0:
                if cand_i != 0:
                    errors.append(
                        f"Zero-workspace regression in {bcell.csv_name} ({bcell.metric_name}, S={bcell.shard_bytes} B): "
                        f"candidate={cand_i} B vs baseline=0 B on key={bcell.key}"
                    )
            else:
                if cand_i * 100 > base_i * 115 and cand_i > base_i + 4096:
                    ws_ceil = max((base_i * 115) // 100, base_i + 4096)
                    delta_pct = ((cand_i / base_i) - 1.0) * 100.0
                    errors.append(
                        f"Workspace explosion in {bcell.csv_name} ({bcell.metric_name}, S={bcell.shard_bytes} B): "
                        f"candidate={cand_i} B vs baseline={base_i} B ({delta_pct:+.2f}%, "
                        f"allowed <= {ws_ceil} B) on key={bcell.key}"
                    )
        else:
            ceil_val = bcell.value * (1.0 + tol_pct / 100.0)
            if ccell.value - 1e-12 > ceil_val:
                delta_pct = ((ccell.value / bcell.value) - 1.0) * 100.0
                errors.append(
                    f"Latency regression in {bcell.csv_name} ({bcell.metric_name}, S={bcell.shard_bytes} B): "
                    f"candidate={ccell.value:.4f} vs baseline={bcell.value:.4f} ({delta_pct:+.2f}%, "
                    f"allowed <= +{tol_pct:.2f}%) on key={bcell.key}"
                )
    return errors


# ---------------------------------------------------------------------------
# 4. Comprehensive 14-Case In-Memory/Tempdir Self-Test Suite (`--self-test`)
# ---------------------------------------------------------------------------

def _populate_minimal_valid_repo(root: Path) -> None:
    (root / "AGENTS.md").write_text(
        "### Repo Spec Anchor\n0x11D\n0x11B\n12,288 B\nverify_perf_gates.py --check-source\n"
        "P0 HOLD\nUser-Approved-Tradeoff:\n",
        encoding="utf-8",
    )
    (root / "include").mkdir(parents=True, exist_ok=True)
    (root / "include" / "cheetah.h").write_text(
        "/* 0x11B mentioned only in comment is allowed */\nint cheetah_init(void);\n",
        encoding="utf-8",
    )
    (root / "src" / "internal" / "shard_ec").mkdir(parents=True, exist_ok=True)
    (root / "src" / "internal" / "portable").mkdir(parents=True, exist_ok=True)
    (root / "src" / "internal" / "regime2b").mkdir(parents=True, exist_ok=True)

    sec_slots_decl = "\n".join(f"    void (*slot_{i})(void) noexcept;" for i in range(42))
    (root / "src" / "internal" / "shard_ec" / "shard_ec_kernels.hpp").write_text(
        f"struct ShardECKernelTable {{\n{sec_slots_decl}\n}};\n",
        encoding="utf-8",
    )
    pk_slots_decl = "\n".join(f"    void (*pk_{i})(void) noexcept;" for i in range(26))
    (root / "src" / "internal" / "portable" / "portable_kernels.hpp").write_text(
        f"struct PortableKernelTable {{\n    const char* name;\n{pk_slots_decl}\n}};\n",
        encoding="utf-8",
    )
    pk_init = ", ".join(["\"SCALAR\""] + [f"&fn_pk_{i}" for i in range(26)])
    (root / "src" / "internal" / "portable" / "portable_kernels_template.hpp").write_text(
        f"static constexpr PortableKernelTable kTable = {{ {pk_init} }};\n",
        encoding="utf-8",
    )
    r32_slots_decl = "\n".join(f"    void (*r32_{i})(void) noexcept;" for i in range(42))
    (root / "src" / "internal" / "regime2b" / "r2b32_kernel_table.hpp").write_text(
        f"struct R2B32KernelTable {{\n    const char* name;\n{r32_slots_decl}\n}};\n",
        encoding="utf-8",
    )

    sec_calls = "\n".join(f"    kt.slot_{i}();" for i in range(42))
    pk_calls = "\n".join(f"    pkt->pk_{i}();" for i in range(26))
    r32_calls = "\n".join(f"    rkt->r32_{i}();" for i in range(42))
    algo_tokens = [
        "gf256_invert_cauchy_normalized_ws",
        "raid6_pq_stripe",
        "make_regime1_codec",
        "fwht_mod_65535",
        "Regime2BTowerLCH32",
        "bary32_accum_toom7_precomp",
        "bary32_accum_sub16_precomp",
        "staged_tile_fft_rec",
        "berlekamp_massey_gf16",
        "m2c_blocked_inplace",
        "nw6_apply_ut_vec_rec",
        "get_portable_kernels_for_isa",
    ]
    algo_defs_and_calls = "\n".join(f"void {t}() {{}} void call_{t}() {{ {t}(); }}" for t in algo_tokens)
    (root / "src" / "engine.cpp").write_text(
        f"#include \"internal/shard_ec/shard_ec_kernels.hpp\"\n"
        f"#include \"internal/portable/portable_kernels.hpp\"\n"
        f"#include \"internal/regime2b/r2b32_kernel_table.hpp\"\n"
        f"void run_all(const ShardECKernelTable& kt, const PortableKernelTable* pkt, const R2B32KernelTable* rkt) {{\n"
        f"{sec_calls}\n{pk_calls}\n{r32_calls}\n}}\n"
        f"{algo_defs_and_calls}\n",
        encoding="utf-8",
    )
    (root / "src" / "kernels_avx2.cpp").write_text("void simd_leaf(unsigned char* p) { p[0] ^= 1; }\n", encoding="utf-8")


def _populate_minimal_valid_results(rdir: Path) -> None:
    rdir.mkdir(parents=True, exist_ok=True)
    (rdir / "vs_actual_leopard.csv").write_text(
        "suite,workload_label,N,K,M,rate,shard_bytes,working_set_bytes,cache_tier,cache_mode,buffer_rotations,"
        "threads_mode,num_threads,codec_id,codec_label,isa_class,engine_detail,encode_goodput_gbs,encode_wire_gbs,"
        "decode_goodput_gbs,decode_wire_gbs,encode_median_ns,encode_p10_ns,encode_p90_ns,decode_median_ns,"
        "decode_p10_ns,decode_p90_ns,decode_random_goodput_gbs,decode_planned_goodput_gbs,verified_all_5_patterns\n"
        "packet_fec,10+4,14,10,4,0.7143,1408,19712,L1d,warm,1,1T,1,cheetah_auto,Cheetah,AVX512,R0,140.0,196.0,54.0,75.0,100.0,99.0,101.0,260.0,259.0,261.0,65.0,0.0,1\n"
        "packet_fec,10+4,14,10,4,0.7143,1408,19712,L1d,warm,1,1T,1,isal_gfni,ISA-L,AVX512,ISAL,90.0,126.0,40.0,56.0,155.0,154.0,156.0,350.0,349.0,351.0,40.0,0.0,1\n",
        encoding="utf-8",
    )
    for fn, isa in (("full_range_16m.csv", "AVX512_GFNI"), ("stage3_avx2_nogfni.csv", "AVX2")):
        (rdir / fn).write_text(
            "group,label,N,K,R,rate,shard_bytes,stripe_mib,req_threads,resolved_threads,engine,engine_detail,isa,"
            "workspace_mib,enc_gbs,dec_burst_gbs,dec_random_gbs,dec_4loss_gbs,dec_extra_loss_cnt,dec_extra_loss_gbs,verified\n"
            f"g,12+4,16,12,4,0.75,65536,1.0,1,1,DIRECT,R0,{isa},0.02,120.0,50.0,80.0,110.0,0,0.0,1\n",
            encoding="utf-8",
        )
    (rdir / "cheetah_isa_sweep.csv").write_text(
        "shape,K,R,N,shard_bytes,isa,isa_id,threads,engine,engine_detail,enc_gbs,dec_burst_gbs,dec_random_gbs,"
        "dec_4loss_gbs,verify_clean_gbs,correct_1e_gbs,verified\n"
        "10+4_1408B,10,4,14,1408,AVX512_GFNI,6,1,DIRECT,R0,132.0,50.0,91.0,50.0,92.0,12.0,1\n"
        "10+4_1408B,10,4,14,1408,SCALAR,1,1,DIRECT,R0,2.0,1.0,1.5,1.0,2.0,0.5,1\n",
        encoding="utf-8",
    )
    (rdir / "shard_ec_benchmarks.csv").write_text(
        "shape,K,R,N,shard_bytes,engine,isa,threads,op,e_cnt,s_cnt,median_ms,throughput_gbs,ratio_vs_encode,"
        "verify_ws_bytes,correct_ws_bytes\n"
        "10+4_64K,10,4,14,65536,DIRECT,AVX512_GFNI,1,verify_clean,0,0,0.01,70.0,0.78,0,280064\n",
        encoding="utf-8",
    )
    (rdir / "cheetah_next_wave_highlights.csv").write_text(
        "feature,subpath,shape,K,R,S,isa,threads,op,e_cnt,s_cnt,median_ms,p10_ms,p90_ms,throughput_gbs,workspace_bytes,verified\n"
        "NW-7a,GF16,10000+4,10000,4,4096,AVX512_GFNI,1,encode,0,0,1.68,1.65,1.74,24.38,254144,1\n",
        encoding="utf-8",
    )
    (rdir / "cheetah_phase3_r2_highlights.csv").write_text(
        "feature,shape,K,R,S,isa,threads,op,e_cnt,median_ms,throughput_gbs,verified\n"
        "ALGO-06,10+4,10,4,65536,AVX512_GFNI,64,locate,1,0.0064,103.06,1\n",
        encoding="utf-8",
    )
    (rdir / "cheetah_wave3_highlights.csv").write_text(
        "label,raw_csv\n"
        "R0_12+4_1408B,\"encode,DIRECT,AVX512_GFNI,12,4,0,1408,1,6848,144.16,0.117,0.118,0.119\"\n",
        encoding="utf-8",
    )


def run_self_test() -> int:
    # 1. Clean synthetic repo + 8-CSV baseline -> PASS
    with tempfile.TemporaryDirectory() as raw_td:
        td = Path(raw_td)
        _populate_minimal_valid_repo(td)
        ok_s, errs_s, _ = check_source_tree(td)
        if not ok_s:
            raise AssertionError(f"Self-test #1 (clean source) failed: {errs_s}")

        rdir = td / "results"
        _populate_minimal_valid_results(rdir)
        ok_r, base_cells, errs_r, _ = load_and_validate_results_dir(rdir)
        if not ok_r or not base_cells:
            raise AssertionError(f"Self-test #1 (clean results) failed: {errs_r}")

        # 2. Banned `0x11B` literal in C++ header -> FAIL
        (td / "include" / "bad.hpp").write_text("constexpr unsigned kBadPoly = 0X11BU;\n", encoding="utf-8")
        ok2, errs2, _ = check_source_tree(td)
        (td / "include" / "bad.hpp").unlink()
        if ok2 or not any("0x11B" in e for e in errs2):
            raise AssertionError("Self-test #2 (banned 0x11B) failed to reject!")

        # 3. Hot-path heap allocation in SIMD leaf -> FAIL
        (td / "src" / "kernels_avx2.cpp").write_text(
            "#include <cstdlib>\nvoid simd_leaf(unsigned char* p) { void* q = malloc(64); (void)q; }\n",
            encoding="utf-8",
        )
        ok3, errs3, _ = check_source_tree(td)
        (td / "src" / "kernels_avx2.cpp").write_text("void simd_leaf(unsigned char* p) { p[0] ^= 1; }\n", encoding="utf-8")
        if ok3 or not any("heap allocation" in e for e in errs3):
            raise AssertionError("Self-test #3 (hot-path malloc in SIMD leaf) failed to reject!")

        # 4. `#if 0`-only caller for ShardECKernelTable slot -> FAIL
        eng_orig = (td / "src" / "engine.cpp").read_text(encoding="utf-8")
        (td / "src" / "engine.cpp").write_text(
            eng_orig.replace("    kt.slot_7();", "#if 0\n    kt.slot_7();\n#endif"),
            encoding="utf-8",
        )
        ok4, errs4, _ = check_source_tree(td)
        (td / "src" / "engine.cpp").write_text(eng_orig, encoding="utf-8")
        if ok4 or not any("slot_7" in e for e in errs4):
            raise AssertionError("Self-test #4 (#if 0 dead kernel slot) failed to reject!")

        # 5. Required PortableKernelTable slot set to `nullptr` -> FAIL
        pkt_path = td / "src" / "internal" / "portable" / "portable_kernels_template.hpp"
        pkt_orig = pkt_path.read_text(encoding="utf-8")
        pkt_path.write_text(pkt_orig.replace("&fn_pk_3", "nullptr"), encoding="utf-8")
        ok5, errs5, _ = check_source_tree(td)
        pkt_path.write_text(pkt_orig, encoding="utf-8")
        if ok5 or not any("nullptr" in e for e in errs5):
            raise AssertionError("Self-test #5 (required PortableKernelTable nullptr) failed to reject!")

        # 6. Missing documented algorithm production caller -> FAIL
        (td / "src" / "engine.cpp").write_text(
            eng_orig.replace("{ staged_tile_fft_rec(); }", "{}"),
            encoding="utf-8",
        )
        ok6, errs6, _ = check_source_tree(td)
        (td / "src" / "engine.cpp").write_text(eng_orig, encoding="utf-8")
        if ok6 or not any("staged_tile_fft_rec" in e for e in errs6):
            raise AssertionError("Self-test #6 (uncalled documented algorithm) failed to reject!")

        # 7. CHEETAH_1.1 auto-activation check: declaring `cheetah_plan_update_parity` in `cheetah.h` without
        #    wiring it in `src/` -> FAIL!
        ch_orig = (td / "include" / "cheetah.h").read_text(encoding="utf-8")
        (td / "include" / "cheetah.h").write_text(ch_orig + "int cheetah_plan_update_parity(void);\n", encoding="utf-8")
        ok7, errs7, _ = check_source_tree(td)
        (td / "include" / "cheetah.h").write_text(ch_orig, encoding="utf-8")
        if ok7 or not any("cheetah_plan_update_parity" in e for e in errs7):
            raise AssertionError("Self-test #7 (unwired CHEETAH_1.1 symbol) failed to reject!")

        # 8. Deleted baseline row in candidate -> FAIL
        cand_dir = td / "cand_results"
        _populate_minimal_valid_results(cand_dir)
        isa_orig = (cand_dir / "cheetah_isa_sweep.csv").read_text(encoding="utf-8")
        (cand_dir / "cheetah_isa_sweep.csv").write_text(
            "\n".join(isa_orig.splitlines()[:2]) + "\n", encoding="utf-8"
        )
        _, cand_cells_del, _, _ = load_and_validate_results_dir(cand_dir)
        reg_errs8 = compare_baseline_vs_candidate(base_cells, cand_cells_del)
        (cand_dir / "cheetah_isa_sweep.csv").write_text(isa_orig, encoding="utf-8")
        if not any("deleted baseline row" in e for e in reg_errs8):
            raise AssertionError("Self-test #8 (deleted baseline row) failed to reject!")

        # 9. Aligned `S % 64 == 0` -3.5% regression passes 5% loose band but FAILS 2.0% Gate-3 aligned band!
        w3_orig = (cand_dir / "cheetah_wave3_highlights.csv").read_text(encoding="utf-8")
        (cand_dir / "cheetah_wave3_highlights.csv").write_text(
            w3_orig.replace("144.16", "139.00"), encoding="utf-8"
        )
        _, cand_cells_35, _, _ = load_and_validate_results_dir(cand_dir)
        reg_errs9_strict = compare_baseline_vs_candidate(
            base_cells, cand_cells_35, max_noise_pct=5.0, aligned_max_regression_pct=2.0
        )
        (cand_dir / "cheetah_wave3_highlights.csv").write_text(w3_orig, encoding="utf-8")
        if not any("Throughput regression" in e for e in reg_errs9_strict):
            raise AssertionError("Self-test #9 (-3.5% aligned S%64==0 regression vs 2% gate) failed to reject!")

        # 10. Unverified row (`verified == 0`) -> FAIL
        (cand_dir / "cheetah_phase3_r2_highlights.csv").write_text(
            "feature,shape,K,R,S,isa,threads,op,e_cnt,median_ms,throughput_gbs,verified\n"
            "ALGO-06,10+4,10,4,65536,AVX512_GFNI,64,locate,1,0.0064,103.06,0\n",
            encoding="utf-8",
        )
        ok10, _, errs10, _ = load_and_validate_results_dir(cand_dir)
        _populate_minimal_valid_results(cand_dir)
        if ok10 or not any("verified" in e for e in errs10):
            raise AssertionError("Self-test #10 (verified=0) failed to reject!")

        # 11. External incumbent supremacy loss (`cheetah_auto < isal_gfni`) -> FAIL
        leo_orig = (cand_dir / "vs_actual_leopard.csv").read_text(encoding="utf-8")
        (cand_dir / "vs_actual_leopard.csv").write_text(
            leo_orig.replace(",140.0,196.0,", ",85.0,119.0,"), encoding="utf-8"
        )
        ok11, _, errs11, _ = load_and_validate_results_dir(cand_dir)
        (cand_dir / "vs_actual_leopard.csv").write_text(leo_orig, encoding="utf-8")
        if ok11 or not any("external incumbents" in e for e in errs11):
            raise AssertionError("Self-test #11 (incumbent loss vs isal_gfni) failed to reject!")

        # 12. Direct GF(2^8) `verify_ws_bytes != 0` -> FAIL
        sec_orig = (cand_dir / "shard_ec_benchmarks.csv").read_text(encoding="utf-8")
        (cand_dir / "shard_ec_benchmarks.csv").write_text(
            sec_orig.replace(",0,280064", ",4096,280064"), encoding="utf-8"
        )
        ok12, _, errs12, _ = load_and_validate_results_dir(cand_dir)
        (cand_dir / "shard_ec_benchmarks.csv").write_text(sec_orig, encoding="utf-8")
        if ok12 or not any("verify_ws_bytes" in e for e in errs12):
            raise AssertionError("Self-test #12 (Direct GF8 non-zero verify_ws_bytes) failed to reject!")

        # 13. Cross-loss cliff (`L99 < 0.70 * L10`) -> FAIL
        (cand_dir / "loss_sweep.csv").write_text(
            "K,R,S,isa,threads,engine,loss_pct,throughput_gbs,verified\n"
            "1024,256,1408,AVX512_GFNI,1,TOWER_LCH_GF65536,10,10.0,1\n"
            "1024,256,1408,AVX512_GFNI,1,TOWER_LCH_GF65536,99,6.5,1\n",
            encoding="utf-8",
        )
        ok13, _, errs13, _ = load_and_validate_results_dir(cand_dir)
        (cand_dir / "loss_sweep.csv").unlink()
        if ok13 or not any("Loss-rate cliff" in e for e in errs13):
            raise AssertionError("Self-test #13 (L99 < 0.70*L10 cliff) failed to reject!")

        # 14. v1.1 Agave odd-S (`923, 987, 1228 B`) + `update_parity*` (`R<=64, U<=4 => ws==0`) gate PASS & FAIL
        ok14_missing, _, errs14_m, _ = load_and_validate_results_dir(cand_dir, require_v11_rows=True)
        if ok14_missing:
            raise AssertionError("Self-test #14a (--require-v11-rows with missing Agave/update rows) failed to reject!")

        (cand_dir / "v11_agave_and_update.csv").write_text(
            "K,R,S,isa,threads,op,U,workspace_bytes,throughput_gbs,speedup_vs_encode,hot_alloc,verified\n"
            "32,32,923,AVX512_GFNI,1,encode,0,4096,28.5,1.0,0,1\n"
            "32,32,987,AVX512_GFNI,1,encode,0,4096,29.1,1.0,0,1\n"
            "32,32,1228,AVX512_GFNI,1,encode,0,4096,31.4,1.0,0,1\n"
            "32,32,1228,AVX512_GFNI,1,update_parity,1,0,95.0,3.02,0,1\n"
            "32,32,1228,AVX512_GFNI,1,update_parity_batch,4,0,62.0,1.97,0,1\n",
            encoding="utf-8",
        )
        ok14_pass, _, errs14_p, _ = load_and_validate_results_dir(cand_dir, require_v11_rows=True)
        if not ok14_pass:
            raise AssertionError(f"Self-test #14b (valid v1.1 Agave + update_parity rows) failed: {errs14_p}")

        # Violate R<=64, U<=4 zero-workspace contract (`workspace_bytes=64` on 32+32 U=4) -> FAIL!
        (cand_dir / "v11_agave_and_update.csv").write_text(
            (cand_dir / "v11_agave_and_update.csv").read_text(encoding="utf-8").replace(",4,0,62.0,", ",4,64,62.0,"),
            encoding="utf-8",
        )
        ok14_ws_bad, _, errs14_w, _ = load_and_validate_results_dir(cand_dir, require_v11_rows=True)
        if ok14_ws_bad or not any("zero-workspace contract" in e for e in errs14_w):
            raise AssertionError("Self-test #14c (R<=64, U<=4 update_parity non-zero workspace) failed to reject!")
        _populate_minimal_valid_results(cand_dir)

        # 15. [P1-NEON-01 / P2-CARBON-02] Dead-slot enforcement across ShardECKernelTable (even with
        #     `.slot_7 = &fn` initializer in `shard_ec_kernels_avx2.cpp`), PortableKernelTable, & R2B32KernelTable!
        sec_init_cpp = td / "src" / "internal" / "shard_ec" / "shard_ec_kernels_avx2.cpp"
        sec_init_cpp.write_text(
            "static void fn7(void) noexcept {}\n"
            "ShardECKernelTable kSec = { .slot_7 = &fn7 };\n",
            encoding="utf-8",
        )
        (td / "src" / "engine.cpp").write_text(
            eng_orig.replace("    kt.slot_7();", ""), encoding="utf-8"
        )
        ok15a, errs15a, _ = check_source_tree(td)
        sec_init_cpp.unlink()
        (td / "src" / "engine.cpp").write_text(eng_orig, encoding="utf-8")
        if ok15a or not any("Dead ShardECKernelTable slot `slot_7`" in e for e in errs15a):
            raise AssertionError(f"Self-test #15a (ShardECKernelTable designated-init only) failed to reject: {errs15a}")

        (td / "src" / "engine.cpp").write_text(
            eng_orig.replace("    pkt->pk_5();", ""), encoding="utf-8"
        )
        ok15b, errs15b, _ = check_source_tree(td)
        (td / "src" / "engine.cpp").write_text(eng_orig, encoding="utf-8")
        if ok15b or not any("Dead PortableKernelTable slot `pk_5`" in e for e in errs15b):
            raise AssertionError(f"Self-test #15b (dead PortableKernelTable slot) failed to reject: {errs15b}")

        r32_init_cpp = td / "src" / "internal" / "regime2b" / "regime2b32_kernels_gfni.cpp"
        r32_init_cpp.write_text("static void r32_fn(void) noexcept {}\n", encoding="utf-8")
        (td / "src" / "engine.cpp").write_text(
            eng_orig.replace("    rkt->r32_9();", ""), encoding="utf-8"
        )
        ok15c, errs15c, _ = check_source_tree(td)
        r32_init_cpp.unlink()
        (td / "src" / "engine.cpp").write_text(eng_orig, encoding="utf-8")
        if ok15c or not any("Dead R2B32KernelTable slot `r32_9`" in e for e in errs15c):
            raise AssertionError(f"Self-test #15c (dead R2B32KernelTable slot) failed to reject: {errs15c}")

        # 16. [P0-CARBON-02 / P0-NEON-02] Fail-closed NaN / Inf / >5.0% / --aligned-max-regression-pct / --allow-loosen
        (cand_dir / "full_range_16m.csv").write_text(
            (cand_dir / "full_range_16m.csv").read_text(encoding="utf-8").replace(",120.0,", ",60.0,"),
            encoding="utf-8",
        )
        _, cand_cells_50, _, _ = load_and_validate_results_dir(cand_dir)
        for bad_noise, bad_aligned in (
            (float("nan"), None),
            (float("inf"), None),
            (-0.1, None),
            (5.01, None),
            (99.0, None),
            (5.0, float("nan")),
            (5.0, float("inf")),
            (5.0, -0.1),
            (5.0, 5.01),
            (5.0, 99.0),
            (3.0, 4.0),
        ):
            errs16 = compare_baseline_vs_candidate(
                base_cells, cand_cells_50, max_noise_pct=bad_noise, aligned_max_regression_pct=bad_aligned
            )
            if not errs16:
                raise AssertionError(
                    f"Self-test #16a failed to reject bad thresholds max_noise={bad_noise}, aligned={bad_aligned}"
                )

        with contextlib.redirect_stderr(io.StringIO()):
            for cli_bad in (
                ["--max-noise-pct", "nan"],
                ["--max-noise-pct", "inf"],
                ["--max-noise-pct", "5.1"],
                ["--max-noise-pct", "-1.0"],
                ["--aligned-max-regression-pct", "nan"],
                ["--aligned-max-regression-pct", "99.0"],
                ["--max-noise-pct", "3.0", "--aligned-max-regression-pct", "4.0"],
            ):
                if main(cli_bad) == 0:
                    raise AssertionError(f"Self-test #16b CLI failed to reject {cli_bad}")
            loosen_rejected = False
            try:
                rc_l = main(["--allow-loosen", "--max-noise-pct", "99.0"])
                loosen_rejected = (rc_l != 0)
            except SystemExit as exc:
                loosen_rejected = (exc.code != 0)
            if not loosen_rejected:
                raise AssertionError("Self-test #16c (--allow-loosen backdoor) failed to reject!")

        # 17. Shootout CSV (`cheetah_10plus6_shootout_9980x.csv`): exclude measured `p50_us`
        #     from workload identity key while validating `p50_us` finiteness, <=5% regression,
        #     and deleted-row ratchets.
        sh_header = "cache_mode,threads,shard_bytes,op,codec,isa_tier,chunk_bytes,p50_us,goodput_gbs\n"
        sh_row1 = "warm,1,65536,encode,cheetah_direct,AVX512_GFNI,0,9.028,72.5900\n"
        sh_row2 = "cold,8,4194304,decode_6loss,cheetah_direct,AVX2,0,1871.360,22.4132\n"
        sh_base_dir = td / "res_shootout_base"
        _populate_minimal_valid_results(sh_base_dir)
        (sh_base_dir / "cheetah_10plus6_shootout_9980x.csv").write_text(
            sh_header + sh_row1 + sh_row2, encoding="utf-8"
        )
        ok_sb, cells_sb, errs_sb, _ = load_and_validate_results_dir(sh_base_dir, require_v11_rows=False)
        if not ok_sb:
            raise AssertionError(f"Self-test #17 base shootout failed: {errs_sb}")

        # 17a: changed p50_us within -5% noise band must PASS (no false deleted-row error)
        sh_ok_dir = td / "res_shootout_ok"
        _populate_minimal_valid_results(sh_ok_dir)
        (sh_ok_dir / "cheetah_10plus6_shootout_9980x.csv").write_text(
            sh_header
            + "warm,1,65536,encode,cheetah_direct,AVX512_GFNI,0,9.200,71.2348\n"
            + "cold,8,4194304,decode_6loss,cheetah_direct,AVX2,0,1800.000,23.3017\n",
            encoding="utf-8",
        )
        ok_sc, cells_sc, errs_sc, _ = load_and_validate_results_dir(sh_ok_dir, require_v11_rows=False)
        if not ok_sc:
            raise AssertionError(f"Self-test #17a load failed: {errs_sc}")
        errs17a = compare_baseline_vs_candidate(cells_sb, cells_sc)
        if errs17a:
            raise AssertionError(f"Self-test #17a falsely rejected valid p50_us update: {errs17a}")

        # 17b: >5% goodput_gbs drop with updated p50_us must FAIL with Throughput regression
        sh_reg_dir = td / "res_shootout_reg"
        _populate_minimal_valid_results(sh_reg_dir)
        (sh_reg_dir / "cheetah_10plus6_shootout_9980x.csv").write_text(
            sh_header
            + sh_row1
            + "cold,8,4194304,decode_6loss,cheetah_direct,AVX2,0,2000.000,20.9715\n",
            encoding="utf-8",
        )
        ok_sr, cells_sr, errs_sr, _ = load_and_validate_results_dir(sh_reg_dir, require_v11_rows=False)
        if not ok_sr:
            raise AssertionError(f"Self-test #17b load failed: {errs_sr}")
        errs17b = compare_baseline_vs_candidate(cells_sb, cells_sr)
        if not any("Throughput regression" in e and "cheetah_10plus6_shootout_9980x.csv" in e for e in errs17b):
            raise AssertionError(f"Self-test #17b failed to catch >5% shootout regression: {errs17b}")

        # 17c: deleted shootout row must FAIL with Ratchet violation
        sh_del_dir = td / "res_shootout_del"
        _populate_minimal_valid_results(sh_del_dir)
        (sh_del_dir / "cheetah_10plus6_shootout_9980x.csv").write_text(
            sh_header + sh_row1, encoding="utf-8"
        )
        ok_sd, cells_sd, errs_sd, _ = load_and_validate_results_dir(sh_del_dir, require_v11_rows=False)
        if not ok_sd:
            raise AssertionError(f"Self-test #17c load failed: {errs_sd}")
        errs17c = compare_baseline_vs_candidate(cells_sb, cells_sd)
        if not any("Ratchet violation" in e and "cheetah_10plus6_shootout_9980x.csv" in e for e in errs17c):
            raise AssertionError(f"Self-test #17c failed to catch deleted shootout row: {errs17c}")

        # 17d: NaN/non-positive p50_us must FAIL validation
        sh_nan_dir = td / "res_shootout_nan"
        _populate_minimal_valid_results(sh_nan_dir)
        (sh_nan_dir / "cheetah_10plus6_shootout_9980x.csv").write_text(
            sh_header + sh_row1 + "cold,8,4194304,decode_6loss,cheetah_direct,AVX2,0,nan,22.4132\n",
            encoding="utf-8",
        )
        ok_sn, _, errs_sn, _ = load_and_validate_results_dir(sh_nan_dir, require_v11_rows=False)
        if ok_sn or not any("p50_us" in e for e in errs_sn):
            raise AssertionError(f"Self-test #17d failed to reject NaN p50_us: ok={ok_sn}, errs={errs_sn}")

        # 18. Shootout CSV missing required `p50_us` column must FAIL schema validation
        sh_nocol_dir = td / "res_shootout_nocol"
        _populate_minimal_valid_results(sh_nocol_dir)
        (sh_nocol_dir / "cheetah_10plus6_shootout_9980x.csv").write_text(
            "cache_mode,threads,shard_bytes,op,codec,isa_tier,chunk_bytes,goodput_gbs\n"
            "warm,1,65536,encode,cheetah_direct,AVX512_GFNI,0,72.5900\n",
            encoding="utf-8",
        )
        ok_sm, _, errs_sm, _ = load_and_validate_results_dir(sh_nocol_dir, require_v11_rows=False)
        if ok_sm or not any("p50_us" in e for e in errs_sm):
            raise AssertionError(
                f"Self-test #18 failed to reject missing shootout p50_us column: ok={ok_sm}, errs={errs_sm}"
            )

        # 19. Workspace-bytes key decoupling + explicit non-explosion & zero-ws guards (QA)
        ws_base = td / "ws_base"
        ws_ok = td / "ws_ok"
        ws_boom = td / "ws_boom"
        ws_zreg = td / "ws_zreg"
        for d in (ws_base, ws_ok, ws_boom, ws_zreg):
            _populate_minimal_valid_results(d)
        ws_hdr = (
            "suite,shape,K,R,shard_bytes,engine,isa,threads,op,U,median_ms,p10_ms,p90_ms,"
            "throughput_gbs,speedup_vs_encode,workspace_bytes,verified,hot_alloc\n"
        )
        (ws_base / "cheetah_v11_odd_s_update.csv").write_text(
            ws_hdr
            + "agave_odd_s,32+32_923B,32,32,923,GF256_LCH,AVX512_GFNI,1,encode,0,0.001,0.001,0.001,22.9,1.0,65024,1,0\n"
            + "odd_s_direct,16+4_923B,16,4,923,DIRECT,AVX512_GFNI,1,encode,0,0.001,0.001,0.001,79.8,1.0,5120,1,0\n"
            + "odd_s_direct,16+4_923B,16,4,923,DIRECT,AVX512_GFNI,1,verify_clean,0,0.001,0.001,0.001,65.5,0.8,0,1,0\n",
            encoding="utf-8",
        )
        (ws_ok / "cheetah_v11_odd_s_update.csv").write_text(
            ws_hdr
            + "agave_odd_s,32+32_923B,32,32,923,GF256_LCH,AVX512_GFNI,1,encode,0,0.001,0.001,0.001,23.5,1.0,65216,1,0\n"
            + "odd_s_direct,16+4_923B,16,4,923,DIRECT,AVX512_GFNI,1,encode,0,0.001,0.001,0.001,85.0,1.0,4864,1,0\n"
            + "odd_s_direct,16+4_923B,16,4,923,DIRECT,AVX512_GFNI,1,verify_clean,0,0.001,0.001,0.001,66.0,0.8,0,1,0\n",
            encoding="utf-8",
        )
        (ws_boom / "cheetah_v11_odd_s_update.csv").write_text(
            ws_hdr
            + "agave_odd_s,32+32_923B,32,32,923,GF256_LCH,AVX512_GFNI,1,encode,0,0.001,0.001,0.001,23.5,1.0,90000,1,0\n"
            + "odd_s_direct,16+4_923B,16,4,923,DIRECT,AVX512_GFNI,1,encode,0,0.001,0.001,0.001,85.0,1.0,4864,1,0\n"
            + "odd_s_direct,16+4_923B,16,4,923,DIRECT,AVX512_GFNI,1,verify_clean,0,0.001,0.001,0.001,66.0,0.8,0,1,0\n",
            encoding="utf-8",
        )
        (ws_zreg / "cheetah_v11_odd_s_update.csv").write_text(
            ws_hdr
            + "agave_odd_s,32+32_923B,32,32,923,GF256_LCH,AVX512_GFNI,1,encode,0,0.001,0.001,0.001,23.5,1.0,65216,1,0\n"
            + "odd_s_direct,16+4_923B,16,4,923,DIRECT,AVX512_GFNI,1,encode,0,0.001,0.001,0.001,85.0,1.0,4864,1,0\n"
            + "odd_s_direct,16+4_923B,16,4,923,DIRECT,AVX512_GFNI,1,verify_clean,0,0.001,0.001,0.001,66.0,0.8,64,1,0\n",
            encoding="utf-8",
        )
        _, wb_cells, _, _ = load_and_validate_results_dir(ws_base, require_v11_rows=False)
        _, wok_cells, _, _ = load_and_validate_results_dir(ws_ok, require_v11_rows=False)
        _, wbm_cells, _, _ = load_and_validate_results_dir(ws_boom, require_v11_rows=False)
        _, wzr_cells, _, _ = load_and_validate_results_dir(ws_zreg, require_v11_rows=False)
        errs_wok = compare_baseline_vs_candidate(wb_cells, wok_cells)
        if errs_wok:
            raise AssertionError(f"Self-test #19a failed valid bounded/shrinking workspace delta: {errs_wok}")
        errs_wbm = compare_baseline_vs_candidate(wb_cells, wbm_cells)
        if not any("Workspace explosion" in e for e in errs_wbm):
            raise AssertionError(f"Self-test #19b failed to reject workspace explosion: {errs_wbm}")
        errs_wzr = compare_baseline_vs_candidate(wb_cells, wzr_cells)
        if not any("Zero-workspace regression" in e for e in errs_wzr):
            raise AssertionError(f"Self-test #19c failed to reject 0->64 B workspace regression: {errs_wzr}")

    print(
        "[PASS] verify_perf_gates.py --self-test: all 19 positive & negative Spec-Anchor, "
        "3-table dead-slot, incumbent, regression, NaN/ratchet, cliff, Agave odd-S, update_parity, shootout, and workspace-cap self-tests passed!"
    )
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Fail-closed Performance, Competitor Supremacy & Spec-Anchor Verifier for Cheetah"
    )
    ap.add_argument(
        "--self-test",
        action="store_true",
        help="Run 19 deterministic in-memory positive and negative self-tests",
    )
    ap.add_argument(
        "--check-source",
        nargs="?",
        const=".",
        default=None,
        metavar="REPO_ROOT",
        help="Audit AGENTS.md Repo Spec Anchor, 0x11B ban, kernel tables, and live production callers",
    )
    ap.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Single results directory to validate (all 8 canonical CSVs + any v1.1 CSVs)",
    )
    ap.add_argument(
        "--baseline-dir",
        type=Path,
        default=None,
        help="Pinned baseline results directory for non-regression comparison",
    )
    ap.add_argument(
        "--candidate-dir",
        type=Path,
        default=None,
        help="Candidate results directory for non-regression comparison against --baseline-dir",
    )
    ap.add_argument(
        "--max-noise-pct",
        type=float,
        default=FROZEN_MAX_NOISE_PCT,
        help=f"Maximum allowed regression noise band %% vs pinned baseline (default & ceiling: {FROZEN_MAX_NOISE_PCT})",
    )
    ap.add_argument(
        "--aligned-max-regression-pct",
        type=float,
        default=None,
        help="Optional stricter max regression %% on aligned S %% 64 == 0 cells (e.g. 2.0 for v1.1 Gate 3)",
    )
    ap.add_argument(
        "--require-v11-rows",
        action="store_true",
        help="Require Solana Agave 32+32 (S in {923, 987, 1228}) and update_parity* rows in results",
    )
    args = ap.parse_args(argv)

    thresh_err = validate_regression_thresholds(args.max_noise_pct, args.aligned_max_regression_pct)
    if thresh_err is not None:
        print(f"[FAIL] {thresh_err}", file=sys.stderr)
        return 1

    ran_any = False

    if args.self_test:
        ran_any = True
        rc = run_self_test()
        if rc != 0:
            return rc

    # Default when invoked with no flags at all: check both `--check-source .` and `--results-dir results`!
    if not ran_any and args.check_source is None and args.results_dir is None and args.baseline_dir is None and args.candidate_dir is None:
        repo_def = Path(__file__).resolve().parent.parent
        args.check_source = str(repo_def)
        args.results_dir = repo_def / "results"

    all_errors: List[str] = []

    if args.check_source is not None:
        ran_any = True
        src_root = Path(args.check_source)
        ok_s, errs_s, info_s = check_source_tree(src_root)
        for ln in info_s:
            print(f"[INFO] {ln}")
        if not ok_s:
            all_errors.extend(errs_s)
        else:
            print(f"[PASS] Source Spec-Anchor audit passed on {src_root}")

    if args.results_dir is not None:
        ran_any = True
        ok_r, _, errs_r, info_r = load_and_validate_results_dir(
            args.results_dir, require_v11_rows=args.require_v11_rows
        )
        for ln in info_r:
            print(f"[INFO] {ln}")
        if not ok_r:
            all_errors.extend(errs_r)
        else:
            print(f"[PASS] Full CSV matrix integrity & incumbent audit passed on {args.results_dir}")

    if args.baseline_dir is not None or args.candidate_dir is not None:
        ran_any = True
        if args.baseline_dir is None or args.candidate_dir is None:
            all_errors.append("Both --baseline-dir and --candidate-dir must be provided together")
        else:
            ok_b, b_cells, errs_b, info_b = load_and_validate_results_dir(args.baseline_dir, require_v11_rows=False)
            ok_c, c_cells, errs_c, info_c = load_and_validate_results_dir(
                args.candidate_dir, require_v11_rows=args.require_v11_rows
            )
            for ln in info_b:
                print(f"[INFO] [baseline] {ln}")
            for ln in info_c:
                print(f"[INFO] [candidate] {ln}")
            all_errors.extend(f"[baseline] {e}" for e in errs_b)
            all_errors.extend(f"[candidate] {e}" for e in errs_c)
            if ok_b and ok_c:
                reg_errs = compare_baseline_vs_candidate(
                    b_cells,
                    c_cells,
                    max_noise_pct=args.max_noise_pct,
                    aligned_max_regression_pct=args.aligned_max_regression_pct,
                )
                all_errors.extend(reg_errs)
                if not reg_errs:
                    print(
                        f"[PASS] Candidate {args.candidate_dir} passed non-regression gate vs "
                        f"baseline {args.baseline_dir} ({len(b_cells)} paired metric cells)"
                    )

    if all_errors:
        for e in all_errors:
            print(f"[FAIL] {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
