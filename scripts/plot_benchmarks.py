#!/usr/bin/env python3
"""
Publication-quality benchmark plotter and Markdown table generator for Cheetah
(full-range N = 16 .. 16,777,216 = 2^24) and apples-to-apples comparisons vs
Actual Upstream Leopard (v1 & v2) and Intel ISA-L v2.31.0 (N <= 65,536).

Generates 13 high-DPI (300 DPI) PNG charts readable on both light & dark GitHub themes
(with all N > 256 Leopard-comparison headline suites split into vertical, near-square
A/B pairs for high-magnification social sharing):
  1. docs/charts/cheetah_full_range_16m.png
  2. docs/charts/headline_large_mt_a_enc_dec.png
  3. docs/charts/headline_large_mt_b_random_dec.png
  4. docs/charts/headline_large_1t_a_4k.png
  5. docs/charts/headline_large_1t_b_64k.png
  6. docs/charts/headline_large_workloads_a_storage.png
  7. docs/charts/headline_large_workloads_b_archival.png
  8. docs/charts/small_1t_vs_leopard.png
  9. docs/charts/small_workloads_vs_leopard.png
 10. docs/charts/cheetah_architecture.png
 11. docs/charts/cheetah_shard_ec.png
 12. docs/charts/cheetah_10plus6_vs_isal.png
 13. docs/charts/cheetah_v11_update_odd_s.png
Plus an auto-generated Markdown tables snippet:
  - docs/benchmark_tables.md

Usage:
  python3 scripts/plot_benchmarks.py --arch-only --csv results/vs_actual_leopard.csv \
      --full-range-csv results/full_range_16m.csv --out-charts docs/charts
  python3 scripts/plot_benchmarks.py --csv results/vs_actual_leopard.csv \
      --full-range-csv results/full_range_16m.csv \
      --nogfni-csv results/stage3_avx2_nogfni.csv \
      --shard-ec-csv results/shard_ec_benchmarks.csv \
      --out-charts docs/charts --out-tables docs/benchmark_tables.md
  python3 scripts/plot_benchmarks.py --self-test
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.ticker import FuncFormatter
import numpy as np


# =============================================================================
# Visual Palette & Typography (Colorblind-Safe Okabe-Ito + High Contrast)
# =============================================================================

CODEC_STYLE: Dict[str, Dict[str, Any]] = {
    "cheetah_auto": {
        "label": "Cheetah AUTO (AVX-512+GFNI 512b)",
        "short": "Cheetah (AVX-512+GFNI)",
        "color": "#D55E00",      # Vivid vermilion (hero)
        "marker": "o",
        "ls": "-",
        "lw": 2.6,
        "zorder": 10,
    },
    "cheetah_tower": {
        "label": "Cheetah Tower-LCH (PhiLCH16 512b)",
        "short": "Cheetah Tower-LCH",
        "color": "#E69F00",      # Amber gold
        "marker": "^",
        "ls": "-.",
        "lw": 1.9,
        "zorder": 7,
    },
    "leopard2_auto": {
        "label": "Leopard 2 — Native AUTO (Zen 5)",
        "short": "Leopard 2 (AUTO)",
        "color": "#3B82F6",      # Bright royal blue
        "marker": "h",
        "ls": "-.",
        "lw": 2.0,
        "zorder": 6,
    },
    "leopard2_avx512": {
        "label": "Leopard 2 — AVX-512VL (EVEX 256b)",
        "short": "Leopard 2 (AVX-512VL)",
        "color": "#0072B2",      # Strong blue
        "marker": "s",
        "ls": "-",
        "lw": 2.1,
        "zorder": 5,
    },
    "leopard2_gfni": {
        "label": "Leopard 2 — AVX2+GFNI (256b VEX)",
        "short": "Leopard 2 (AVX2+GFNI)",
        "color": "#009E73",      # Bluish green
        "marker": "P",
        "ls": "-",
        "lw": 2.1,
        "zorder": 5,
    },
    "leopard2_avx2": {
        "label": "Leopard 2 — AVX2 (256b LUT)",
        "short": "Leopard 2 (AVX2)",
        "color": "#56B4E9",      # Sky blue
        "marker": "v",
        "ls": "--",
        "lw": 1.9,
        "zorder": 4,
    },
    "leopard_v1": {
        "label": "Leopard v1 — AVX2 (256b LUT)",
        "short": "Leopard v1 (AVX2)",
        "color": "#6C757D",      # Neutral slate gray
        "marker": "X",
        "ls": ":",
        "lw": 1.9,
        "zorder": 3,
    },
    "isal_gfni": {
        "label": "Intel ISA-L v2.31 (AVX2+GFNI, N<=256)",
        "short": "ISA-L (AVX2+GFNI)",
        "color": "#9333EA",      # High-contrast vivid purple
        "marker": "*",
        "ls": "-.",
        "lw": 1.9,
        "zorder": 5,
    },
    "isal_avx2": {
        "label": "Intel ISA-L v2.31 (AVX2, N<=256)",
        "short": "ISA-L (AVX2)",
        "color": "#C084FC",      # Light lavender (ISA-L purple family)
        "marker": "h",
        "ls": ":",
        "lw": 1.6,
        "zorder": 2,
    },
}


def setup_rcparams() -> None:
    plt.rcParams.update({
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FAFBFC",
        "savefig.facecolor": "#FFFFFF",
        "savefig.edgecolor": "#FFFFFF",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linewidth": 0.7,
        "grid.linestyle": "-",
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.labelweight": "bold",
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.8,
        "legend.framealpha": 0.96,
        "legend.facecolor": "#FFFFFF",
        "legend.edgecolor": "#CBD5E1",
        "figure.titlesize": 13.5,
        "figure.titleweight": "bold",
    })


def setup_square_rcparams() -> None:
    setup_rcparams()
    plt.rcParams.update({
        "font.size": 10.6,
        "axes.titlesize": 11.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.8,
        "xtick.labelsize": 9.8,
        "ytick.labelsize": 9.8,
        "legend.fontsize": 9.2,
        "figure.titlesize": 12.6,
        "figure.titleweight": "bold",
    })


_KEEP_LABEL_MODIFIERS = frozenset({
    "warm", "cold", "dram", "l1", "l1d", "l2", "l3", "l3-ccd", "l3-agg",
    "quic", "packet", "storage", "archival", "burst", "random", "clean", "1t", "mt",
})


def fmt_binary_units(label: str) -> str:
    """Normalize legacy power-of-2 CSV unit suffixes ('64KB', '256KB', '1MB', '2GB') to IEC KiB/MiB/GiB for display."""
    s = re.sub(r"(?<![0-9.])1\.4KB\b", "1408 B", label)
    s = re.sub(r"(?<![0-9.])(1|4|64|256)KB\b", r"\1 KiB", s)
    s = re.sub(r"(?<![0-9.])1MB\b", "1 MiB", s)
    s = re.sub(r"(?<![0-9.])([1-4])GB\b", r"\1 GiB", s)
    s = re.sub(r"(?<![0-9.])(64|256|512)B\b", r"\1 B", s)
    # Strip retired archival algorithm suffixes after a binary size (e.g. "(2 GiB <Algo>)" -> "(2 GiB)"),
    # while preserving meaningful cache/workload modifiers like "warm", "cold", "DRAM", or "50%".
    def _strip_legacy_algo(m: re.Match[str]) -> str:
        size_part, tag = m.group(1), m.group(2)
        if tag.lower() in _KEEP_LABEL_MODIFIERS:
            return m.group(0)
        return f"({size_part})"

    s = re.sub(r"\((\d+(?:\.\d+)?\s*(?:B|KiB|MiB|GiB))\s+([A-Za-z][A-Za-z0-9_-]*)\)", _strip_legacy_algo, s)
    return s


def fmt_workload_2line(label: str) -> str:
    """Convert '4096+1024 (64KB)' -> '4096+1024\\n(64 KiB)' for crisp horizontal x-ticks."""
    disp = fmt_binary_units(label)
    idx = disp.find(" (")
    if idx != -1:
        return disp[:idx] + "\n" + disp[idx + 1:]
    return disp


def fmt_n_tick(x: float, _pos: int = 0) -> str:
    n = int(round(x))
    if n == 16777216:
        return "16M\n(2²⁴)"
    if n == 4194304:
        return "4M\n(2²²)"
    if n == 1048576:
        return "1M\n(2²⁰)"
    if n >= 1048576 and (n % 1048576 == 0):
        return f"{n // 1048576}M"
    if n >= 1024 and (n % 1024 == 0):
        return f"{n // 1024}K"
    if n >= 1000:
        return f"{n / 1000:.1f}k"
    return str(n)


def fmt_gbs_tick(y: float, _pos: int = 0) -> str:
    if y >= 10:
        return f"{y:.0f}"
    if y >= 1:
        return f"{y:g}"
    if y >= 0.1:
        return f"{y:.1f}"
    return f"{y:.2f}"


def load_full_range_csv(csv_path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        for idx, r in enumerate(csv.DictReader(f), start=2):
            raw_v = r["verified"].strip()
            if int(raw_v) != 1:
                raise ValueError(
                    f"Refusing to publish unverified/malformed row (verified={raw_v!r}, expected 1) "
                    f"at {csv_path}:{idx} ({r.get('label', '?')})"
                )
            verified = True
            rows.append({
                "group": r["group"].strip(),
                "label": r["label"].strip(),
                "N": int(r["N"]),
                "K": int(r["K"]),
                "R": int(r["R"]),
                "rate": float(r["rate"]),
                "shard_bytes": int(r["shard_bytes"]),
                "stripe_mib": float(r["stripe_mib"]),
                "req_threads": int(r["req_threads"]),
                "resolved_threads": int(r["resolved_threads"]),
                "engine": r["engine"].strip(),
                "engine_detail": r["engine_detail"].strip(),
                "isa": r["isa"].strip(),
                "workspace_mib": float(r["workspace_mib"]),
                "enc_gbs": float(r["enc_gbs"]),
                "dec_burst_gbs": float(r["dec_burst_gbs"]),
                "dec_random_gbs": float(r["dec_random_gbs"]),
                "dec_4loss_gbs": float(r["dec_4loss_gbs"]),
                "dec_extra_loss_cnt": int(r.get("dec_extra_loss_cnt", 0) or 0),
                "dec_extra_loss_gbs": float(r.get("dec_extra_loss_gbs", 0.0) or 0.0),
                "verified": verified,
            })
    return rows


ACTIVE_SHARD_EC_ENGINES = frozenset({
    "AUTO",
    "DIRECT",
    "DIRECT_GF8",
    "DIRECT_GF16",
    "GF8_LCH",
    "GF256_LCH",
    "PHILCH16",
    "PHILCH32",
    "CHEETAH_ENGINE_AUTO",
    "CHEETAH_ENGINE_DIRECT",
    "CHEETAH_ENGINE_GF256_LCH",
    "CHEETAH_ENGINE_PHILCH16",
    "CHEETAH_ENGINE_PHILCH32",
    "TOWER_LCH",
    "TOWER_LCH_GF65536",
    "TOWER_LCH_GF2P32",
    "PhiLCH16",
    "PhiLCH32",
})


def load_shard_ec_csv(csv_path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for idx, r in enumerate(reader, start=2):
            if not r.get("shape"):
                continue
            eng = r["engine"].strip()
            if eng not in ACTIVE_SHARD_EC_ENGINES:
                continue
            med_ms = float(r["median_ms"])
            gbs = float(r["throughput_gbs"])
            ratio = float(r["ratio_vs_encode"])
            if not (math.isfinite(med_ms) and med_ms > 0.0 and math.isfinite(gbs) and gbs > 0.0 and math.isfinite(ratio) and ratio > 0.0):
                raise ValueError(f"Non-positive or non-finite Shard-EC metric at {csv_path}:{idx}")
            rows.append({
                "shape": r["shape"].strip(),
                "K": int(r["K"]),
                "R": int(r["R"]),
                "N": int(r["N"]),
                "shard_bytes": int(r["shard_bytes"]),
                "engine": eng,
                "isa": r["isa"].strip(),
                "threads": int(r["threads"]),
                "op": r["op"].strip(),
                "e_cnt": int(r["e_cnt"]),
                "s_cnt": int(r["s_cnt"]),
                "median_ms": med_ms,
                "throughput_gbs": gbs,
                "ratio_vs_encode": ratio,
                "verify_ws_bytes": int(r["verify_ws_bytes"]),
                "correct_ws_bytes": int(r["correct_ws_bytes"]),
            })
    return rows


def fmt_ws_bytes(b: int) -> str:
    if b == 0:
        return "0 B"
    if b < 1024:
        return f"{b} B"
    if b < 1024 * 1024:
        return f"{b / 1024.0:.1f} KiB"
    return f"{b / (1024.0 * 1024.0):.1f} MiB"


def fmt_shard_bytes(sb: int) -> str:
    if sb >= 1048576 and sb % 1048576 == 0:
        return f"{sb // 1048576} MiB"
    if sb >= 1024 and sb % 1024 == 0:
        return f"{sb // 1024} KiB"
    return f"{sb} B"


def friendly_engine_name(detail: str) -> str:
    mapping = {
        "DIRECT": "Direct",
        "GF256_LCH": "GF(2^8) LCH",
        "PHILCH16": "PhiLCH16 GF(2^16)",
        "PHILCH32": "PhiLCH32 GF(2^32)",
        "Regime0DirectGF256": "Direct GF(2^8)",
        "Portable_Direct_GF256": "Direct GF(2^8)",
        "Regime1_LCH_GF256": "GF(2^8) LCH",
        "Portable_LCH_GF256": "GF(2^8) LCH",
        "Regime2B_TowerLCH_GF65536": "Tower-LCH GF(2^16)",
        "Portable_TowerLCH_GF65536": "Tower-LCH GF(2^16)",
        "Regime2B_PhiLCH32_GF2p32": "PhiLCH32 GF(2^32)",
        "Portable_PhiLCH32_GF2p32": "PhiLCH32 GF(2^32)",
    }
    return mapping.get(detail, detail)


def load_csv_rows(csv_path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        for idx, r in enumerate(csv.DictReader(f), start=2):
            raw_v = r["verified_all_5_patterns"].strip()
            if int(raw_v) != 1:
                raise ValueError(
                    f"Refusing to publish unverified/malformed row (verified_all_5_patterns={raw_v!r}, expected 1) "
                    f"at {csv_path}:{idx} "
                    f"({r.get('suite', '?')}/{r.get('workload_label', '?')}/{r.get('codec_id', '?')})"
                )
            verified = True
            rows.append({
                "suite": r["suite"].strip(),
                "workload_label": r["workload_label"].strip(),
                "N": int(r["N"]),
                "K": int(r["K"]),
                "M": int(r["M"]),
                "rate": float(r["rate"]),
                "shard_bytes": int(r["shard_bytes"]),
                "working_set_bytes": int(r["working_set_bytes"]),
                "cache_tier": r["cache_tier"].strip(),
                "cache_mode": r["cache_mode"].strip(),
                "buffer_rotations": int(r["buffer_rotations"]),
                "threads_mode": r["threads_mode"].strip(),
                "num_threads": int(r["num_threads"]),
                "codec_id": r["codec_id"].strip(),
                "codec_label": r["codec_label"].strip(),
                "isa_class": r["isa_class"].strip(),
                "engine_detail": r["engine_detail"].strip(),
                "encode_goodput_gbs": float(r["encode_goodput_gbs"]),
                "encode_wire_gbs": float(r["encode_wire_gbs"]),
                "decode_goodput_gbs": float(r["decode_goodput_gbs"]),
                "decode_wire_gbs": float(r["decode_wire_gbs"]),
                "encode_median_ns": float(r["encode_median_ns"]),
                "decode_median_ns": float(r["decode_median_ns"]),
                "decode_random_goodput_gbs": float(r.get("decode_random_goodput_gbs", 0.0) or 0.0),
                "decode_planned_goodput_gbs": float(r.get("decode_planned_goodput_gbs", 0.0) or 0.0),
                "verified_all_5_patterns": verified,
            })
    return rows


def _is_auto_direct(n: int, k: int, r: int) -> bool:
    if r == 0:
        return n <= 256
    return (n <= 256 and (k <= 4 or r <= 4)) or (256 < n <= 65536 and r <= 2)


def _is_auto_gf256_lch(n: int, k: int, r: int) -> bool:
    return n <= 256 and k >= 5 and r >= 5


def _is_auto_tower_lch(n: int, _k: int, r: int) -> bool:
    if r == 0:
        return n > 256
    return n > 256 and not (n <= 65536 and r <= 2)


# =============================================================================
# Chart 10: Clean Visual Cheetah Architecture Diagram
# =============================================================================

def plot_cheetah_architecture(
    out_path: Path,
    rows: Optional[List[Dict[str, Any]]] = None,
    full_rows: Optional[List[Dict[str, Any]]] = None,
    shootout_csv: Optional[Path] = None,
    wave3_csv: Optional[Path] = None,
) -> None:
    setup_rcparams()
    fig, ax = plt.subplots(figsize=(14.6, 8.6), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 63)
    ax.axis("off")

    # Compute live verified metrics when CSVs are supplied (with certified defaults)
    direct_enc_10p6 = 535.3
    direct_rep1_10p6 = 1204.8
    if shootout_csv and shootout_csv.exists():
        with shootout_csv.open("r", newline="", encoding="utf-8") as f:
            for srow in csv.DictReader(f):
                if (
                    srow.get("codec") == "cheetah_direct"
                    and srow.get("isa_tier") == "AVX512_GFNI"
                    and srow.get("cache_mode") == "warm"
                    and srow.get("threads") == "8"
                    and srow.get("shard_bytes") == "262144"
                ):
                    if srow.get("op") == "encode":
                        direct_enc_10p6 = float(srow["goodput_gbs"])
                    elif srow.get("op") == "repair_1loss":
                        direct_rep1_10p6 = float(srow["goodput_gbs"])

    gf256_4loss = 637.7
    if full_rows:
        r192 = next(
            (r for r in full_rows if r["group"] == "sweep_r75" and r["N"] == 256 and r["req_threads"] == 64),
            None,
        )
        if r192 and r192["dec_4loss_gbs"] > 0:
            gf256_4loss = r192["dec_4loss_gbs"]

    phi16_peak_enc = 553.6
    if rows:
        cands_16 = [
            r["encode_goodput_gbs"]
            for r in rows
            if r["codec_id"] == "cheetah_auto"
            and _is_auto_tower_lch(r["N"], r["K"], r["M"])
            and r["N"] <= 65536
            and r["encode_goodput_gbs"] > 0
        ]
        if cands_16:
            phi16_peak_enc = max(cands_16)

    phi32_16m_enc = 158.0
    if wave3_csv and wave3_csv.exists():
        with wave3_csv.open("r", newline="", encoding="utf-8") as f:
            for wrow in csv.DictReader(f):
                raw = wrow.get("raw_csv", "")
                parts = raw.split(",")
                if len(parts) >= 10 and parts[0] == "encode" and parts[3] == "16777152" and parts[6] == "64":
                    phi32_16m_enc = float(parts[9])
                    break
    elif full_rows:
        r16m_lo = next(
            (r for r in full_rows if r["N"] == 16777216 and r["R"] == 64 and r["req_threads"] == 64),
            None,
        )
        if r16m_lo and r16m_lo["enc_gbs"] > 0:
            phi32_16m_enc = r16m_lo["enc_gbs"]

    r0_line = f"{direct_enc_10p6:.1f} GB/s 8T enc · {direct_rep1_10p6:,.1f} GB/s 1-loss (10+6)"
    r1_line = f"{gf256_4loss:.1f} GB/s 4-loss · 0 B delta updates"
    r2b16_line = f"{phi16_peak_enc:.1f} GB/s 64T encode (256+64, 64 KiB)"
    r2b32_line = f"{phi32_16m_enc:.1f} GB/s 63T encode at 16.7M (64 B)"

    arch_callout = (
        "Key Design:  Subfield-Collapsed Tower-LCH reduces upper GF(2¹⁶) and GF(2³²) stages into byte-width GF(2⁸) butterflies,\n"
        "pairing L2 cache tiling, non-temporal DRAM streaming, and 0-extra-parity 2e + s ≤ R self-healing up to 16.7M shards."
    )
    tower_bottom_line = f"• Peaks at {phi16_peak_enc:.1f} GB/s (64T); {phi32_16m_enc:.1f} GB/s at 16.7M shards"

    # Background title banner
    ax.text(
        50, 60.6,
        "Cheetah Architecture: Automatic Engine Selection (up to 16.7M Shards) & Subfield-Collapsed Pipelines",
        ha="center", va="center", fontsize=12.8, fontweight="bold", color="#0F172A",
    )
    ax.text(
        50, 57.9,
        "Engines: Direct Cauchy · GF(2⁸) LCH · PhiLCH16 · PhiLCH32 + 0-Extra-Parity Self-Healing  •  9 Bit-Exact CPU Backends (+ AUTO)",
        ha="center", va="center", fontsize=7.8, color="#475569",
    )

    def draw_box(x: float, y: float, w: float, h: float, title: str, body: str,
                 fc: str, ec: str, title_color: str = "#0F172A", body_size: float = 8.4,
                 title_size: float = 9.5) -> None:
        box = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.35,rounding_size=0.9",
            facecolor=fc, edgecolor=ec, linewidth=1.6, zorder=3,
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h - 1.35, title, ha="center", va="top",
                fontsize=title_size, fontweight="bold", color=title_color, zorder=4)
        ax.text(x + w / 2, y + (h - 2.3) / 2, body, ha="center", va="center",
                fontsize=body_size, color="#1E293B", linespacing=1.34, zorder=4)

    def draw_arrow(x0: float, y0: float, x1: float, y1: float, color: str = "#334155") -> None:
        arr = FancyArrowPatch(
            (x0, y0), (x1, y1),
            arrowstyle="-|>,head_length=6,head_width=3.8",
            color=color, linewidth=1.6, zorder=5,
        )
        ax.add_patch(arr)

    # -------------------------------------------------------------------------
    # Top Band: Automatic 4-Engine Selection by (K, R)
    # -------------------------------------------------------------------------
    ax.text(
        2.0, 54.6,
        "1. AUTOMATIC 4-ENGINE SELECTION BY (K, R) — ENCODE, DECODE, DELTA UPDATE, VERIFY, LOCATE & SELF-HEAL",
        fontsize=8.9, fontweight="bold", color="#0F172A", ha="left", va="center",
    )

    engines = [
        (2.0, 23.2, "Direct Cauchy",
         f"N ≤ 256 (K ≤ 4 or R ≤ 4); N ≤ 64K (R ≤ 2)\nCache-tiled Cauchy + RAID-5 / RAID-6\n{r0_line}",
         "#EFF6FF", "#2563EB", "#1D4ED8"),
        (26.6, 22.4, "GF(2⁸) LCH",
         f"N ≤ 256  (K ≥ 5 and R ≥ 5)\nNative 1-byte GF(2⁸) Radix-8 · unpadded ≥ 1 B\n{r1_line}",
         "#ECFDF5", "#059669", "#047857"),
        (50.4, 23.2, "PhiLCH16",
         f"257 ≤ N ≤ 65,536 (R ≥ 3) · GF(2¹⁶)\nTop 8 stages collapsed to GF(2⁸) · ≥ 2 B shards\n{r2b16_line}",
         "#FFFBEB", "#D97706", "#B45309"),
        (75.0, 23.0, "PhiLCH32",
         f"65,537 ≤ N ≤ 16,777,216 (2²⁴) · GF(2³²)\nDouble-subfield collapse (GF(2⁸) + GF(2¹⁶))\n{r2b32_line}",
         "#FDF2F8", "#DB2777", "#BE185D"),
    ]
    for rx, rw, rtitle, rbody, rfc, rec, rtc in engines:
        draw_box(rx, 43.6, rw, 9.6, rtitle, rbody, rfc, rec, title_color=rtc, body_size=7.3, title_size=9.1)

    # -------------------------------------------------------------------------
    # Middle Band: Subfield-Collapsed Tower-LCH + Self-Healing Pipeline
    # -------------------------------------------------------------------------
    ax.text(
        2.0, 40.7,
        "2. SUBFIELD-COLLAPSED TOWER-LCH PIPELINE & SELF-HEALING ARCHITECTURE (UP TO 16.7M SHARDS)",
        fontsize=8.9, fontweight="bold", color="#0F172A", ha="left", va="center",
    )

    pipe_frame = FancyBboxPatch(
        (1.6, 16.6), 96.8, 22.9,
        boxstyle="round,pad=0.3,rounding_size=1.0",
        facecolor="#F8FAFC", edgecolor="#94A3B8", linewidth=1.2, linestyle="--", zorder=1,
    )
    ax.add_patch(pipe_frame)

    draw_box(
        2.8, 21.4, 16.5, 14.8,
        "1. Planar Ingress",
        "Vectorized 64 B / 128 B lanes:\nGF(2¹⁶): [lo | hi] byte planes\nGF(2³²): [4 × byte planes]\n\n• Native 0x11D tower basis\n• 1 / 2 / 4 B shard lengths\n• Zero hot-path allocations\n• Deterministic wire format",
        "#FFFFFF", "#475569", "#0F172A", body_size=7.45, title_size=8.9,
    )
    draw_box(
        22.0, 21.4, 16.5, 14.8,
        "2. Subfield Collapse",
        "Cantor-Basis Tower FFT &\nPruned Additive Transforms\n\n• Top 8 stages in GF(2⁸)\n• Mid 8 stages in GF(2¹⁶)\n• Bottom ≤ 8 in GF(2³²)\n• Deferred-shear wide encode\n• 0 B delta parity updates",
        "#FEF3C7", "#D97706", "#92400E", body_size=7.45, title_size=8.9,
    )
    draw_box(
        41.2, 21.4, 16.5, 14.8,
        "3. Cache & DRAM Tiling",
        "L1/L2 Cache Blocking &\nStreaming DRAM Egress\n\n• L2 multi-stage butterfly tiles\n• Non-temporal stores above L3\n  (avoids DRAM RFO traffic)\n• ≤ 12 KiB worker stack usage\n• Lock-free multi-core scaling",
        "#E0F2FE", "#0284C7", "#0369A1", body_size=7.35, title_size=8.9,
    )
    draw_box(
        60.4, 21.4, 17.5, 14.8,
        "4. Decode & Self-Heal",
        "On Decode / Locate / Correct\n(Bypassed on Encode & Verify)\n\n• Small-loss barycentric &\n  coset FWHT erasure repair\n• Adaptive BM / Half-GCD\n  error-locator solvers\n• Verify-then-commit atomicity",
        "#FCE7F3", "#DB2777", "#9D174D", body_size=7.35, title_size=8.9,
    )
    draw_box(
        80.6, 21.4, 16.5, 14.8,
        "5. Bit-Exact Output",
        "Encode · Decode · Update\nVerify · Locate · Correct\n\n• Exact MDS fault tolerance\n  up to 16.7M (2²⁴) shards\n• 2e + s ≤ R self-healing\n  (0 extra parity bytes)\n• Bit-identical on all 9 ISAs",
        "#DCFCE7", "#16A34A", "#166534", body_size=7.45, title_size=8.9,
    )

    draw_arrow(19.5, 28.8, 21.8, 28.8)
    draw_arrow(38.7, 28.8, 41.0, 28.8)
    draw_arrow(57.9, 28.8, 60.2, 28.8)
    draw_arrow(78.1, 28.8, 80.4, 28.8)

    # Encode / Verify bypass path above Box 4 so Decode/Self-Heal is not misread as an encode stage
    bypass_y = 37.55
    ax.plot([49.45, 49.45, 88.85], [36.5, bypass_y, bypass_y], color="#0284C7", linewidth=1.45, linestyle="-", zorder=5)
    draw_arrow(88.85, bypass_y, 88.85, 36.55, color="#0284C7")
    ax.text(
        69.15, bypass_y + 0.12,
        "Encode / Verify Direct Egress (bypasses Erasure & Error Solvers)",
        ha="center", va="bottom", fontsize=7.25, fontweight="bold", color="#0369A1",
        bbox=dict(facecolor="#F8FAFC", edgecolor="none", pad=0.4), zorder=6,
    )

    ax.text(
        50, 18.7,
        arch_callout,
        ha="center", va="center", fontsize=7.9, fontweight="bold", color="#831843", linespacing=1.32, zorder=4,
    )

    # -------------------------------------------------------------------------
    # Bottom Band: Algebraic Scaling & 9 Bit-Exact Runtime CPU Backends
    # -------------------------------------------------------------------------
    ax.text(
        2.0, 14.3,
        "3. ALGEBRAIC SCALING & 9 BIT-EXACT RUNTIME CPU BACKENDS",
        fontsize=9.3, fontweight="bold", color="#0F172A", ha="left", va="center",
    )

    draw_box(
        2.0, 1.8, 30.5, 11.4,
        "Classic GF(2¹⁶) RS Ceiling (N ≤ 65,536)",
        "• Hard architectural ceiling at N = 2¹⁶ = 65,536 shards\n"
        "• General 16-bit butterfly costs 4× GF(2⁸) multiplies\n"
        "• Multi-pass decode exceeds L3 cache above N = 4,096\n"
        "• Heavy cross-core DRAM traffic on 1–4 GiB stripes",
        "#F1F5F9", "#64748B", "#334155", body_size=7.75, title_size=8.8,
    )
    draw_box(
        34.7, 1.8, 30.5, 11.4,
        "Subfield-Collapsed Tower-LCH Advantage",
        "• PhiLCH16 (≤ 2¹⁶): top 8 stages collapse to GF(2⁸)\n"
        "• PhiLCH32 (≤ 2²⁴): top 8 GF(2⁸) + mid 8 GF(2¹⁶) collapse\n"
        "• L2 butterfly staging & non-temporal DRAM streaming\n"
        f"{tower_bottom_line}",
        "#FFFBEB", "#D97706", "#92400E", body_size=7.55, title_size=8.8,
    )
    draw_box(
        67.4, 1.8, 30.6, 11.4,
        "9 Bit-Exact CPU Backends & Self-Healing",
        "• x86-64: AVX-512+GFNI · AVX2+GFNI · AVX-512 · AVX2 · SSSE3\n"
        "• ARM64: baseline ARMv8.0-A NEON + runtime SHA3 & SVE2\n"
        "• Portable Scalar C++20 · 0 B verify WS on Direct & R = 1\n"
        "• Atomic 2e + s ≤ R self-healing (0 extra parity bytes)",
        "#FDF2F8", "#DB2777", "#9D174D", body_size=7.3, title_size=8.8,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


# =============================================================================
# Chart 1 (NEW): Cheetah Full-Range Scaling N = 16 (2^4) .. 16,777,216 (2^24)
# =============================================================================

def plot_full_range_16m(full_rows: List[Dict[str, Any]], out_path: Path) -> None:
    setup_rcparams()
    plt.rcParams.update({
        "font.size": 10.2,
        "axes.titlesize": 11.4,
        "axes.labelsize": 10.4,
        "xtick.labelsize": 9.6,
        "ytick.labelsize": 9.6,
        "legend.fontsize": 9.4,
        "figure.titlesize": 13.6,
    })

    fr_isa = full_rows[0]["isa"] if full_rows else "AVX512_GFNI"
    fr_isa_disp = (
        "512-bit AVX-512+GFNI (ZMM)" if fr_isa == "AVX512_GFNI"
        else ("Strictly 256-bit AVX2+GFNI" if fr_isa == "AVX2_GFNI" else fr_isa)
    )
    fig, axes = plt.subplots(2, 1, figsize=(13.2, 9.4), dpi=300, sharex=True)
    fig.suptitle(
        "Cheetah Full-Range Throughput Scaling: N = 16 (2⁴) to 16,777,216 (2²⁴) Shards\n"
        f"CHEETAH_ENGINE_AUTO (Pure-(K, R) Wire-Invariant) • {fr_isa_disp} • Rate K/N = 0.75",
        y=0.988, fontweight="bold", color="#0F172A",
    )

    series_specs = [
        ("enc_gbs", "Encode", "#D55E00", "o", "-", 2.6, 10),
        ("dec_burst_gbs", "Burst Erasure Decode (full R)", "#0072B2", "s", "--", 2.1, 11),
        ("dec_random_gbs", "Seeded Random Decode (full R)", "#CC79A7", "^", "-.", 2.05, 7),
        ("dec_4loss_gbs", "4-Loss Fast Repair", "#009E73", "D", "-", 2.15, 9),
    ]

    sweep = [r for r in full_rows if r["group"] == "sweep_r75"]
    panel_cfgs = [
        (64, "A. Multi-Core (64 Threads Across All N = 16 .. 16.7M) — 1 MiB .. 4 GiB Stripes"),
        (1, "B. Single-Core (1 Thread, Pinned Core) — 1 MiB .. 4 GiB Stripes"),
    ]

    xticks = [16, 64, 256, 1024, 4096, 16384, 65536, 262144, 1048576, 4194304, 16777216]
    xlim = (11.5, 28000000.0)

    handles_map: Dict[str, Any] = {}

    for pidx, (req_t, ptitle) in enumerate(panel_cfgs):
        ax = axes[pidx]
        ax.set_title(ptitle, pad=9, color="#0F172A")
        sub = sorted([r for r in sweep if r["req_threads"] == req_t], key=lambda r: r["N"])
        by_n = {r["N"]: r for r in sub}

        # Subtle regime background shading
        ax.axvspan(xlim[0], 22.6, color="#EFF6FF", alpha=0.72, zorder=0)
        ax.axvspan(22.6, 362.0, color="#ECFDF5", alpha=0.65, zorder=0)
        ax.axvspan(362.0, 65536.0, color="#FFFBEB", alpha=0.68, zorder=0)
        ax.axvspan(65536.0, xlim[1], color="#F3E8FF", alpha=0.45, zorder=0)

        # Subtle regime boundary markers (2^4/2^5, 2^8/2^9)
        for bx in (22.6, 362.0):
            ax.axvline(bx, color="#94A3B8", linestyle=":", linewidth=1.0, zorder=1)

        # Prominent 16-bit RS Ceiling vertical line at N = 65,536 (2^16)
        ax.axvline(65536.0, color="#B91C1C", linestyle="--", linewidth=1.9, zorder=4)

        for key, lbl, col, mk, ls, lw, zo in series_specs:
            xs = [r["N"] for r in sub if r[key] > 0]
            ys = [r[key] for r in sub if r[key] > 0]
            if not xs:
                continue
            line, = ax.plot(
                xs, ys,
                label=lbl, color=col, marker=mk, linestyle=ls, linewidth=lw,
                markersize=5.2 if key == "dec_burst_gbs" else 5.8,
                markerfacecolor="#FFFFFF" if key == "dec_burst_gbs" else col,
                markeredgecolor=col if key == "dec_burst_gbs" else "#FFFFFF",
                markeredgewidth=1.2 if key == "dec_burst_gbs" else 0.55,
                zorder=zo,
            )
            handles_map[key] = line

        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlim(*xlim)
        ax.set_xticks(xticks)
        ax.xaxis.set_major_formatter(FuncFormatter(fmt_n_tick))
        ax.yaxis.set_major_formatter(FuncFormatter(fmt_gbs_tick))
        ax.set_ylabel("Goodput (GB/s, log scale)")

        if req_t == 64:
            ax.set_ylim(1.8, 4200.0)
            ax.set_yticks([2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000])
            # Regime header pills along top band (well clear of >1,000 GB/s peak)
            pill_y = 2500.0
            pill_kw = dict(ha="center", va="center", fontsize=8.3, fontweight="bold", zorder=11)
            ax.text(16.0, pill_y, "Direct", color="#1D4ED8",
                    bbox=dict(facecolor="#DBEAFE", edgecolor="#93C5FD", pad=2.2, lw=0.8), **pill_kw)
            ax.text(90.0, pill_y, "GF(2⁸) LCH\n(N = 32..256)", color="#047857",
                    bbox=dict(facecolor="#D1FAE5", edgecolor="#6EE7B7", pad=2.2, lw=0.8), **pill_kw)
            ax.text(4096.0, pill_y, "GF(2¹⁶) Tower-LCH (PhiLCH16)\nN = 512 .. 65,536", color="#B45309",
                    bbox=dict(facecolor="#FEF3C7", edgecolor="#FCD34D", pad=2.2, lw=0.8), **pill_kw)
            ax.text(1400000.0, pill_y, "GF(2³²) Double-Subfield PhiLCH32 — Beyond 16-bit RS Ceiling\nN = 131,072 (2¹⁷) .. 16,777,216 (2²⁴)", color="#6B21A8",
                    bbox=dict(facecolor="#EDE9FE", edgecolor="#C4B5FD", pad=2.4, lw=0.9), **pill_kw)

            # Vertical ceiling label (placed cleanly below curves on left of 2^16 line)
            ax.text(
                54000.0, 2.35, "Traditional 16-bit RS Ceiling\nN = 2¹⁶ (65,536)",
                ha="right", va="bottom", fontsize=8.5, fontweight="bold", color="#991B1B",
                bbox=dict(facecolor="#FEF2F2", alpha=0.95, edgecolor="#FCA5A5", linewidth=0.9, pad=2.6),
                zorder=11,
            )

            # Non-overlapping callouts for 131K, 1M, 4M, 16.7M (64T)
            c_box = dict(facecolor="#FFFFFF", alpha=0.95, edgecolor="#CBD5E1", linewidth=0.9, pad=2.6)
            hero_box = dict(facecolor="#FFF7ED", alpha=0.97, edgecolor="#D55E00", linewidth=1.25, pad=3.0)
            arr_kw = dict(arrowstyle="-|>", mutation_scale=11, lw=1.25, shrinkB=4)

            if 131072 in by_n:
                r = by_n[131072]
                ax.annotate(
                    f"131K (2¹⁷)\nEnc {r['enc_gbs']:.2f} • Burst {r['dec_burst_gbs']:.2f}\n4-Loss {r['dec_4loss_gbs']:.2f} GB/s",
                    xy=(131072, r["dec_4loss_gbs"]),
                    xytext=(155000, 650.0),
                    ha="center", va="center", fontsize=7.8, fontweight="bold", color="#1E293B",
                    bbox=c_box, arrowprops=dict(color="#009E73", **arr_kw), zorder=12,
                )
            if 1048576 in by_n:
                r = by_n[1048576]
                ax.annotate(
                    f"1M (2²⁰, 4 GiB)\nEnc {r['enc_gbs']:.2f} • Burst {r['dec_burst_gbs']:.2f}\n4-Loss {r['dec_4loss_gbs']:.2f} GB/s",
                    xy=(1048576, r["dec_4loss_gbs"]),
                    xytext=(1075000, 650.0),
                    ha="center", va="center", fontsize=7.8, fontweight="bold", color="#1E293B",
                    bbox=c_box, arrowprops=dict(color="#009E73", **arr_kw), zorder=12,
                )
            if 4194304 in by_n:
                r = by_n[4194304]
                ax.annotate(
                    f"4M (2²², 4 GiB)\nEnc {r['enc_gbs']:.2f} • Burst {r['dec_burst_gbs']:.2f}\n4-Loss {r['dec_4loss_gbs']:.2f} GB/s",
                    xy=(4194304, r["dec_4loss_gbs"]),
                    xytext=(3400000, 185.0),
                    ha="center", va="center", fontsize=7.8, fontweight="bold", color="#1E293B",
                    bbox=c_box, arrowprops=dict(color="#009E73", connectionstyle="arc3,rad=-0.06", **arr_kw), zorder=12,
                )
            if 16777216 in by_n:
                r = by_n[16777216]
                ax.annotate(
                    f"16.7M (2²⁴, 4 GiB)\nEnc {r['enc_gbs']:.2f} • Burst {r['dec_burst_gbs']:.2f}\nRand {r['dec_random_gbs']:.2f} • 4-Loss {r['dec_4loss_gbs']:.2f} GB/s",
                    xy=(16777216, r["dec_4loss_gbs"]),
                    xytext=(9400000, 620.0),
                    ha="center", va="center", fontsize=7.9, fontweight="bold", color="#9A3412",
                    bbox=hero_box, arrowprops=dict(color="#D55E00", connectionstyle="arc3,rad=-0.12", **arr_kw), zorder=13,
                )
        else:
            ax.set_ylim(0.45, 145.0)
            ax.set_yticks([0.5, 1, 2, 5, 10, 20, 50, 100])
            ax.set_xlabel("Total Shards N = K + R (log₂ scale)")

            c_box = dict(facecolor="#FFFFFF", alpha=0.95, edgecolor="#CBD5E1", linewidth=0.9, pad=2.5)
            hero_box = dict(facecolor="#FFF7ED", alpha=0.97, edgecolor="#D55E00", linewidth=1.25, pad=2.8)
            arr_kw = dict(arrowstyle="-|>", mutation_scale=11, lw=1.25, shrinkB=4)

            if 131072 in by_n:
                r = by_n[131072]
                ax.annotate(
                    f"131K (2¹⁷): PhiLCH32 16/17\nsubfield-collapsed (8 GF8 + 8 GF16)!\nEnc {r['enc_gbs']:.2f} • 4-Loss {r['dec_4loss_gbs']:.2f} GB/s",
                    xy=(131072, r["dec_4loss_gbs"]),
                    xytext=(135000, 66.0),
                    ha="center", va="center", fontsize=7.6, fontweight="bold", color="#6B21A8",
                    bbox=dict(facecolor="#FAF5FF", alpha=0.96, edgecolor="#C084FC", linewidth=1.0, pad=2.5),
                    arrowprops=dict(color="#7E22CE", connectionstyle="arc3,rad=0.08", **arr_kw), zorder=12,
                )
            if 1048576 in by_n:
                r = by_n[1048576]
                ax.annotate(
                    f"1M (2²⁰)\nEnc {r['enc_gbs']:.2f} • Burst {r['dec_burst_gbs']:.2f}\n4-Loss {r['dec_4loss_gbs']:.2f} GB/s",
                    xy=(1048576, r["dec_4loss_gbs"]),
                    xytext=(1750000, 68.0),
                    ha="center", va="center", fontsize=7.7, fontweight="bold", color="#1E293B",
                    bbox=c_box, arrowprops=dict(color="#009E73", **arr_kw), zorder=12,
                )
            if 4194304 in by_n:
                r = by_n[4194304]
                ax.annotate(
                    f"4M (2²²)\nEnc {r['enc_gbs']:.2f} • Rand {r['dec_random_gbs']:.2f} • 4-Loss {r['dec_4loss_gbs']:.2f} GB/s",
                    xy=(4194304, r["dec_random_gbs"]),
                    xytext=(3400000, 1.82),
                    ha="center", va="center", fontsize=7.7, fontweight="bold", color="#1E293B",
                    bbox=c_box, arrowprops=dict(color="#CC79A7", connectionstyle="arc3,rad=-0.06", **arr_kw), zorder=12,
                )
            if 16777216 in by_n:
                r = by_n[16777216]
                ax.annotate(
                    f"16.7M (2²⁴, 1T)\nEnc {r['enc_gbs']:.2f} • Burst {r['dec_burst_gbs']:.2f}\nRand {r['dec_random_gbs']:.2f} • 4-Loss {r['dec_4loss_gbs']:.2f} GB/s",
                    xy=(16777216, r["dec_4loss_gbs"]),
                    xytext=(10800000, 24.0),
                    ha="center", va="center", fontsize=7.8, fontweight="bold", color="#9A3412",
                    bbox=hero_box, arrowprops=dict(color="#D55E00", connectionstyle="arc3,rad=-0.12", **arr_kw), zorder=13,
                )

    ordered_h = [handles_map[k] for k, *_ in series_specs if k in handles_map]
    ordered_l = [lbl for k, lbl, *_ in series_specs if k in handles_map]
    fig.legend(
        ordered_h, ordered_l,
        loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.032),
        frameon=True, borderpad=0.6, handlelength=2.4, columnspacing=1.5,
    )
    fig.text(
        0.5, 0.008,
        "S adapts to cap stripe ≤ 4 GiB: 64 KiB (2⁴..2¹⁴), 4 KiB (2¹⁵..2²⁰), 1 KiB (2²¹..2²²), 512 B (2²³), 256 B (2²⁴). "
        "Median of 7 runs (5 if ≥150ms, 3 if ≥800ms); verified bit-exact on burst, random, and 4-loss masks (results/full_range_16m.csv).",
        ha="center", va="center", fontsize=7.9, color="#475569",
    )

    fig.tight_layout(rect=[0.0, 0.072, 1.0, 0.942])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)


# =============================================================================
# Helper: Shared 2x2 Single-Core (1T) Scaling Plotter (Split Large vs Small)
# =============================================================================

def _plot_scaling_1t_regime(
    rows: List[Dict[str, Any]],
    out_path: Path,
    *,
    n_min: int,
    n_max: int,
    xticks: List[int],
    xlim: Tuple[float, float],
    codecs_order: List[str],
    suptitle: str,
    show_dram_64k: bool = False,
    show_64k_callout: bool = False,
) -> None:
    setup_rcparams()
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 8.1), dpi=300, sharex=True)
    fig.suptitle(suptitle, y=0.985, fontsize=13.0)

    panels = [
        (0, 0, 4096, "encode_goodput_gbs", "Encode Goodput — S = 4 KiB (1T)"),
        (0, 1, 4096, "decode_goodput_gbs", "Max-Data Erasure Decode (Shuffled E_d = M) — S = 4 KiB (1T)"),
        (1, 0, 65536, "encode_goodput_gbs", "Encode Goodput — S = 64 KiB (1T)"),
        (1, 1, 65536, "decode_goodput_gbs", "Max-Data Erasure Decode (Shuffled E_d = M) — S = 64 KiB (1T)"),
    ]

    s_rows = [
        r for r in rows
        if r["suite"] == "scaling_a"
        and r["threads_mode"] == "1T"
        and r["cache_mode"] == "warm"
        and abs(r["rate"] - 0.75) < 0.03
        and n_min <= r["N"] <= n_max
    ]

    handles_map: Dict[str, Any] = {}
    for row_i, col_i, s_bytes, metric, title in panels:
        ax = axes[row_i, col_i]
        ax.set_title(title, pad=8)
        sub = [r for r in s_rows if r["shard_bytes"] == s_bytes]

        if show_dram_64k and s_bytes == 65536:
            ax.axvspan(4096, xlim[1], color="#FCE7F3", alpha=0.25, zorder=0)
            ax.axvline(4096, color="#BE185D", linestyle="--", linewidth=1.1, zorder=1)

        for cid in codecs_order:
            pts = sorted([(r["N"], r[metric]) for r in sub if r["codec_id"] == cid], key=lambda p: p[0])
            if not pts:
                continue
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            st = CODEC_STYLE[cid]
            line, = ax.plot(
                xs, ys,
                label=st["label"],
                color=st["color"],
                marker=st["marker"],
                linestyle=st["ls"],
                linewidth=st["lw"],
                markersize=5.8,
                markeredgecolor="#FFFFFF",
                markeredgewidth=0.5,
                zorder=st["zorder"],
            )
            handles_map[cid] = line

        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlim(*xlim)
        ax.xaxis.set_major_formatter(FuncFormatter(fmt_n_tick))
        ax.set_xticks(xticks)
        ymin, ymax = ax.get_ylim()
        ax.set_ylim(ymin, ymax * 2.1)
        ymax_top = ax.get_ylim()[1]
        box_kw = dict(facecolor="#FFFFFF", alpha=0.88, edgecolor="#E2E8F0", linewidth=0.7, pad=2.5)

        if show_64k_callout:
            ch_64k = next((r[metric] for r in sub if r["N"] == 65536 and r["codec_id"] == "cheetah_auto"), None)
            l2_64k = next((r[metric] for r in sub if r["N"] == 65536 and r["codec_id"] == "leopard2_gfni"), None)
            l1_64k = next((r[metric] for r in sub if r["N"] == 65536 and r["codec_id"] == "leopard_v1"), None)
            if ch_64k and l2_64k and l2_64k > 0:
                txt = f"N = 65,536: {ch_64k:.2f} GB/s\n{ch_64k/l2_64k:.2f}× vs Leo2-GFNI"
                if l1_64k and l1_64k > 0:
                    txt += f"  •  {ch_64k/l1_64k:.1f}× vs Leo1"
                ax.text(
                    xlim[1] * 0.88, ymax_top * 0.82, txt,
                    ha="right", va="top", fontsize=7.9, fontweight="bold",
                    color="#9A3412", bbox=box_kw, zorder=10,
                )
            if show_dram_64k and s_bytes == 65536:
                ax.text(
                    4500, ymin * 1.15, "True DRAM (>256 MiB)",
                    ha="left", va="bottom", fontsize=7.6, fontweight="bold",
                    color="#9D174D", zorder=9,
                )

        if col_i == 0:
            ax.set_ylabel("Goodput (GB/s, log scale)")
        if row_i == 1:
            ax.set_xlabel("Total Shards N = K + M (log₂ scale)")

    ordered_handles = [handles_map[c] for c in codecs_order if c in handles_map]
    ordered_labels = [CODEC_STYLE[c]["label"] for c in codecs_order if c in handles_map]
    fig.legend(
        ordered_handles, ordered_labels,
        loc="lower center", ncol=min(4, max(1, len(ordered_handles))),
        bbox_to_anchor=(0.5, 0.01), frameon=True, borderpad=0.6, handlelength=2.5,
    )
    fig.tight_layout(rect=[0.0, 0.085, 1.0, 0.925])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


# =============================================================================
# Headline Large-Code (N > 256) Square Vertical A/B Pair 1: Multi-Core (64T)
# =============================================================================

def plot_headline_large_mt_a_enc_dec(rows: List[Dict[str, Any]], out_path: Path) -> None:
    setup_square_rcparams()
    fig, axes = plt.subplots(2, 1, figsize=(8.6, 8.8), dpi=300, sharex=True)
    fig.suptitle(
        "Cheetah vs Leopard (v1 & v2) — 64-Core Large-Code Scaling (A)\n"
        "Encode & Max-Data Erasure Decode (N = 512..65,536, S = 64 KiB, Rate 0.75)",
        y=0.985,
    )

    codecs_order = [
        "cheetah_auto",
        "cheetah_tower",
        "leopard2_gfni",
        "leopard2_avx512",
        "leopard2_avx2",
        "leopard_v1",
    ]
    sub = [
        r for r in rows
        if r["suite"] == "scaling_a"
        and r["threads_mode"] == "MT"
        and r["cache_mode"] == "warm"
        and r["shard_bytes"] == 65536
        and r["N"] >= 512
        and abs(r["rate"] - 0.75) < 0.03
    ]

    panel_specs = [
        ("encode_goodput_gbs", "Encode Goodput — 64 Cores, S = 64 KiB"),
        ("decode_goodput_gbs", "Max-Data Erasure Decode Goodput (Shuffled E_d = M) — 64 Cores, S = 64 KiB"),
    ]

    handles_map: Dict[str, Any] = {}
    box_kw = dict(facecolor="#FFFFFF", alpha=0.92, edgecolor="#E2E8F0", linewidth=0.8, pad=2.8)

    for idx, (metric, title) in enumerate(panel_specs):
        ax = axes[idx]
        ax.set_title(title, pad=8)
        ax.axvspan(4096, 82000, color="#FCE7F3", alpha=0.28, zorder=0)
        ax.axvline(4096, color="#BE185D", linestyle="--", linewidth=1.2, zorder=1)

        for cid in codecs_order:
            pts = sorted([(r["N"], r[metric]) for r in sub if r["codec_id"] == cid and r[metric] > 0], key=lambda p: p[0])
            if not pts:
                continue
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            st = CODEC_STYLE[cid]
            line, = ax.plot(
                xs, ys,
                label=st["label"],
                color=st["color"],
                marker=st["marker"],
                linestyle=st["ls"],
                linewidth=st["lw"] * 1.15,
                markersize=6.6,
                markeredgecolor="#FFFFFF",
                markeredgewidth=0.6,
                zorder=st["zorder"],
            )
            handles_map[cid] = line

        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlim(440, 82000)
        ax.xaxis.set_major_formatter(FuncFormatter(fmt_n_tick))
        ax.set_xticks([512, 1024, 2048, 4096, 8192, 16384, 32768, 65536])
        ymin, ymax = ax.get_ylim()
        ax.set_ylim(ymin, ymax * 3.1)
        ymax_top = ax.get_ylim()[1]
        ax.set_ylabel("Goodput (GB/s, log scale)")

        # Compute exact dynamic speedup ranges from CSV (zero stale hardcoded strings)
        sub_lut = {(r["N"], r["codec_id"]): r[metric] for r in sub if r[metric] > 0}
        def _ratio_band(n_lo: int, n_hi: int, base_cid: str) -> Tuple[float, float]:
            rats = []
            for n in sorted({r["N"] for r in sub if n_lo <= r["N"] <= n_hi}):
                cv = sub_lut.get((n, "cheetah_auto"), 0.0)
                bv = sub_lut.get((n, base_cid), 0.0)
                if cv > 0 and bv > 0:
                    rats.append(cv / bv)
            return (min(rats), max(rats)) if rats else (0.0, 0.0)

        if idx == 0:
            ch_l3_peak = max((r[metric] for r in sub if r["codec_id"] == "cheetah_auto" and r["N"] <= 4096), default=0.0)
            l3_lo, l3_hi = _ratio_band(512, 4096, "leopard2_gfni")
            dr_lo, dr_hi = _ratio_band(16384, 65536, "leopard2_gfni")
            l3_txt = f"L3 Cache Resident\nUp to {ch_l3_peak:.2f} GB/s" if ch_l3_peak > 0 else "L3 Cache Resident"
            if l3_hi > 0:
                l3_txt += f" ({l3_lo:.1f}×–{l3_hi:.1f}× vs Leo2-GFNI)"
            dr_txt = (
                f"1–4 GiB True DRAM\n{dr_lo:.1f}×–{dr_hi:.1f}× vs Leo2-GFNI"
                if dr_hi > 0 else "1–4 GiB True DRAM"
            )
            ax.text(490, ymax_top * 0.85, l3_txt,
                    fontsize=8.8, fontweight="bold", color="#92400E", va="top", bbox=box_kw, zorder=10)
            ax.text(4600, ymax_top * 0.85, dr_txt,
                    fontsize=9.0, fontweight="bold", color="#9D174D", va="top", bbox=box_kw, zorder=10)
        else:
            l3_lo, l3_hi = _ratio_band(512, 4096, "leopard2_gfni")
            dr_lo, dr_hi = _ratio_band(16384, 65536, "leopard2_gfni")
            _, dr_l1_hi = _ratio_band(16384, 65536, "leopard_v1")
            l3_txt = (
                f"L3 Cache Resident\n{l3_lo:.1f}×–{l3_hi:.1f}× vs Leo2-GFNI"
                if l3_hi > 0 else "L3 Cache Resident"
            )
            dr_txt = (
                f"1–4 GiB True DRAM\n{dr_lo:.1f}×–{dr_hi:.1f}× vs Leo2-GFNI"
                if dr_hi > 0 else "1–4 GiB True DRAM"
            )
            if dr_l1_hi > 0:
                dr_txt += f"  •  up to {dr_l1_hi:.1f}× vs Leo1"
            ax.text(490, ymax_top * 0.85, l3_txt,
                    fontsize=9.0, fontweight="bold", color="#92400E", va="top", bbox=box_kw, zorder=10)
            ax.text(4600, ymax_top * 0.85, dr_txt,
                    fontsize=8.8, fontweight="bold", color="#9D174D", va="top", bbox=box_kw, zorder=10)
            ax.set_xlabel("Total Shards N = K + M (log₂ scale)")

    ordered_handles = [handles_map[c] for c in codecs_order if c in handles_map]
    ordered_labels = [CODEC_STYLE[c]["label"] for c in codecs_order if c in handles_map]
    fig.legend(
        ordered_handles, ordered_labels,
        loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.008),
        frameon=True, borderpad=0.65, handlelength=2.4, columnspacing=1.4,
    )
    fig.tight_layout(rect=[0.0, 0.145, 1.0, 0.945])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def plot_headline_large_mt_b_random_dec(rows: List[Dict[str, Any]], out_path: Path) -> None:
    setup_square_rcparams()
    fig, ax = plt.subplots(1, 1, figsize=(8.6, 7.6), dpi=300)
    fig.suptitle(
        "Cheetah vs Leopard (v1 & v2) — 64-Core Large-Code Scaling (B)\n"
        "Seeded Uniform Random Erasure Decode (N = 512..65,536, S = 64 KiB)",
        y=0.982,
    )

    codecs_order = [
        "cheetah_auto",
        "cheetah_tower",
        "leopard2_gfni",
        "leopard2_avx512",
        "leopard2_avx2",
        "leopard_v1",
    ]
    sub = [
        r for r in rows
        if r["suite"] == "scaling_a"
        and r["threads_mode"] == "MT"
        and r["cache_mode"] == "warm"
        and r["shard_bytes"] == 65536
        and r["N"] >= 512
        and abs(r["rate"] - 0.75) < 0.03
    ]
    metric = "decode_random_goodput_gbs"
    ax.set_title("Seeded Uniform Random Erasure Decode Goodput — 64 Cores, S = 64 KiB, Rate 0.75", pad=9)
    ax.axvspan(4096, 82000, color="#FCE7F3", alpha=0.28, zorder=0)
    ax.axvline(4096, color="#BE185D", linestyle="--", linewidth=1.3, zorder=1)

    handles_map: Dict[str, Any] = {}
    for cid in codecs_order:
        pts = sorted([(r["N"], r[metric]) for r in sub if r["codec_id"] == cid and r[metric] > 0], key=lambda p: p[0])
        if not pts:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        st = CODEC_STYLE[cid]
        line, = ax.plot(
            xs, ys,
            label=st["label"],
            color=st["color"],
            marker=st["marker"],
            linestyle=st["ls"],
            linewidth=st["lw"] * 1.22,
            markersize=7.2,
            markeredgecolor="#FFFFFF",
            markeredgewidth=0.65,
            zorder=st["zorder"],
        )
        handles_map[cid] = line

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlim(440, 82000)
    ax.xaxis.set_major_formatter(FuncFormatter(fmt_n_tick))
    ax.set_xticks([512, 1024, 2048, 4096, 8192, 16384, 32768, 65536])
    ymin, ymax = ax.get_ylim()
    ax.set_ylim(ymin, ymax * 3.1)
    ymax_top = ax.get_ylim()[1]
    ax.set_ylabel("Goodput (GB/s, log scale)")
    ax.set_xlabel("Total Shards N = K + M (log₂ scale)")

    box_kw = dict(facecolor="#FFFFFF", alpha=0.92, edgecolor="#E2E8F0", linewidth=0.8, pad=3.0)
    rand_lut = {(r["N"], r["codec_id"]): r[metric] for r in sub if r[metric] > 0}
    rand_rats = []
    rand_ns = []
    for n in sorted({r["N"] for r in sub}):
        cv = rand_lut.get((n, "cheetah_auto"), 0.0)
        lv = rand_lut.get((n, "leopard2_gfni"), 0.0)
        if cv > 0 and lv > 0:
            rand_rats.append(cv / lv)
            rand_ns.append(n)
    has_l3 = any(n <= 4096 for n in rand_ns)
    has_dram = any(n > 4096 for n in rand_ns)
    has_multi_gb = any(n >= 16384 for n in rand_ns)
    dram_desc = "Multi-GB DRAM" if has_multi_gb else "DRAM"
    if has_l3 and has_dram:
        scope_line = f"Across L3-Resident & {dram_desc} Stripes"
    elif has_dram:
        scope_line = f"Across {dram_desc} Stripes"
    elif has_l3:
        scope_line = "Across L3-Resident Stripes"
    else:
        scope_line = "Seeded Uniform Random Erasure Decode"
    if rand_rats and min(rand_rats) > 1.0:
        rand_box_txt = f"Cheetah AUTO Leads Leo2-GFNI ({min(rand_rats):.1f}×–{max(rand_rats):.1f}×)\n{scope_line}"
    elif rand_rats:
        rand_box_txt = f"Cheetah AUTO vs Leo2-GFNI ({min(rand_rats):.2f}×–{max(rand_rats):.1f}×)\n{scope_line}"
    else:
        rand_box_txt = f"Seeded Uniform Random Erasure Decode\n{scope_line}"
    ax.text(490, ymax_top * 0.85, rand_box_txt,
            fontsize=9.2, fontweight="bold", color="#92400E", va="top", bbox=box_kw, zorder=10)

    # Highlight largest DRAM point (prefer N = 65536, else largest N >= 16384 present)
    dram_ns = sorted({r["N"] for r in sub if r["N"] >= 16384 and r["codec_id"] == "cheetah_auto" and r[metric] > 0})
    hi_n = dram_ns[-1] if dram_ns else None
    if hi_n is not None:
        auto_hi = next((r[metric] for r in sub if r["N"] == hi_n and r["codec_id"] == "cheetah_auto"), None)
        l2_hi = next((r[metric] for r in sub if r["N"] == hi_n and r["codec_id"] == "leopard2_gfni"), None)
        l1_hi = next((r[metric] for r in sub if r["N"] == hi_n and r["codec_id"] == "leopard_v1"), None)
        hi_row = next((r for r in sub if r["N"] == hi_n and r["codec_id"] == "cheetah_auto"), None)
        if auto_hi and l2_hi and l2_hi > 0 and hi_row:
            ratio_l2 = auto_hi / l2_hi
            gb_sz = hi_n * hi_row["shard_bytes"] / (1024.0 ** 3)
            note = f"Cheetah AUTO ({hi_row['K']:,}+{hi_row['M']:,}, {gb_sz:.0f} GiB)\n{auto_hi:.1f} vs {l2_hi:.2f} GB/s\n{ratio_l2:.1f}× vs Leo2-GFNI"
            if l1_hi and l1_hi > 0:
                note += f"  •  {auto_hi/l1_hi:.1f}× vs Leo1"
            ax.annotate(
                note,
                xy=(hi_n, auto_hi),
                xytext=(5600, ymax_top * 0.83),
                fontsize=9.3, fontweight="bold", color="#9D174D", va="top",
                bbox=dict(facecolor="#FFF1F2", alpha=0.96, edgecolor="#DB2777", linewidth=1.2, pad=3.4),
                arrowprops=dict(arrowstyle="-|>", mutation_scale=14, color="#DB2777", lw=1.7, shrinkB=6, connectionstyle="arc3,rad=-0.14"),
                zorder=11,
            )

    ordered_handles = [handles_map[c] for c in codecs_order if c in handles_map]
    ordered_labels = [CODEC_STYLE[c]["label"] for c in codecs_order if c in handles_map]
    fig.legend(
        ordered_handles, ordered_labels,
        loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.008),
        frameon=True, borderpad=0.65, handlelength=2.4, columnspacing=1.4,
    )
    fig.tight_layout(rect=[0.0, 0.165, 1.0, 0.935])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


# =============================================================================
# Headline Large-Code (N > 256) Square Vertical A/B Pair 2: Single-Core (1T)
# =============================================================================

def _plot_headline_large_1t_vertical(
    rows: List[Dict[str, Any]],
    out_path: Path,
    *,
    s_bytes: int,
    s_label: str,
    part_tag: str,
    show_dram: bool,
) -> None:
    setup_square_rcparams()
    fig, axes = plt.subplots(2, 1, figsize=(8.6, 8.8), dpi=300, sharex=True)
    fig.suptitle(
        f"Cheetah vs Leopard (v1 & v2) — Single-Core Large-Code Scaling ({part_tag})\n"
        f"S = {s_label} Shards (1T, N = 512..65,536, Rate 0.75)",
        y=0.985,
    )

    codecs_order = ["cheetah_auto", "leopard2_gfni", "leopard2_avx512", "leopard2_avx2", "leopard_v1"]
    sub = [
        r for r in rows
        if r["suite"] == "scaling_a"
        and r["threads_mode"] == "1T"
        and r["cache_mode"] == "warm"
        and abs(r["rate"] - 0.75) < 0.03
        and r["shard_bytes"] == s_bytes
        and 512 <= r["N"] <= 65536
    ]

    panel_specs = [
        ("encode_goodput_gbs", f"Encode Goodput — S = {s_label} (1T)"),
        ("decode_goodput_gbs", f"Max-Data Erasure Decode (Shuffled E_d = M) — S = {s_label} (1T)"),
    ]

    handles_map: Dict[str, Any] = {}
    box_kw = dict(facecolor="#FFFFFF", alpha=0.92, edgecolor="#E2E8F0", linewidth=0.8, pad=2.8)

    for idx, (metric, title) in enumerate(panel_specs):
        ax = axes[idx]
        ax.set_title(title, pad=8)
        if show_dram:
            ax.axvspan(4096, 82000, color="#FCE7F3", alpha=0.26, zorder=0)
            ax.axvline(4096, color="#BE185D", linestyle="--", linewidth=1.2, zorder=1)

        for cid in codecs_order:
            pts = sorted([(r["N"], r[metric]) for r in sub if r["codec_id"] == cid and r[metric] > 0], key=lambda p: p[0])
            if not pts:
                continue
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            st = CODEC_STYLE[cid]
            line, = ax.plot(
                xs, ys,
                label=st["label"],
                color=st["color"],
                marker=st["marker"],
                linestyle=st["ls"],
                linewidth=st["lw"] * 1.15,
                markersize=6.6,
                markeredgecolor="#FFFFFF",
                markeredgewidth=0.6,
                zorder=st["zorder"],
            )
            handles_map[cid] = line

        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlim(440, 82000)
        ax.xaxis.set_major_formatter(FuncFormatter(fmt_n_tick))
        ax.set_xticks([512, 1024, 2048, 4096, 8192, 16384, 32768, 65536])
        ymin, ymax = ax.get_ylim()
        ax.set_ylim(ymin, ymax * 2.25)
        ymax_top = ax.get_ylim()[1]
        ax.set_ylabel("Goodput (GB/s, log scale)")

        ch_64k = next((r[metric] for r in sub if r["N"] == 65536 and r["codec_id"] == "cheetah_auto"), None)
        l2_64k = next((r[metric] for r in sub if r["N"] == 65536 and r["codec_id"] == "leopard2_gfni"), None)
        l1_64k = next((r[metric] for r in sub if r["N"] == 65536 and r["codec_id"] == "leopard_v1"), None)
        if ch_64k and l2_64k and l2_64k > 0:
            txt = f"N = 65,536: {ch_64k:.2f} GB/s\n{ch_64k/l2_64k:.2f}× vs Leo2-GFNI"
            if l1_64k and l1_64k > 0:
                txt += f"  •  {ch_64k/l1_64k:.1f}× vs Leo1"
            ax.text(
                74000, ymax_top * 0.84, txt,
                ha="right", va="top", fontsize=9.0, fontweight="bold",
                color="#9A3412", bbox=box_kw, zorder=10,
            )
        if show_dram:
            ax.text(
                4550, ymin * 1.15, "True DRAM (>256 MiB)",
                ha="left", va="bottom", fontsize=8.8, fontweight="bold",
                color="#9D174D", zorder=9,
            )
        if idx == 1:
            ax.set_xlabel("Total Shards N = K + M (log₂ scale)")

    ordered_handles = [handles_map[c] for c in codecs_order if c in handles_map]
    ordered_labels = [CODEC_STYLE[c]["label"] for c in codecs_order if c in handles_map]
    fig.legend(
        ordered_handles, ordered_labels,
        loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.008),
        frameon=True, borderpad=0.65, handlelength=2.4, columnspacing=1.4,
    )
    fig.tight_layout(rect=[0.0, 0.115, 1.0, 0.945])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def plot_headline_large_1t_a_4k(rows: List[Dict[str, Any]], out_path: Path) -> None:
    _plot_headline_large_1t_vertical(rows, out_path, s_bytes=4096, s_label="4 KiB", part_tag="A", show_dram=False)


def plot_headline_large_1t_b_64k(rows: List[Dict[str, Any]], out_path: Path) -> None:
    _plot_headline_large_1t_vertical(rows, out_path, s_bytes=65536, s_label="64 KiB", part_tag="B", show_dram=True)


# =============================================================================
# Headline Large-Code (N > 256) Square Vertical A/B Pair 3: Realistic Workloads
# =============================================================================

def _plot_headline_workloads_vertical(
    rows: List[Dict[str, Any]],
    out_path: Path,
    *,
    figsize: Tuple[float, float],
    suite_name: str,
    tmode: str,
    cmode: str,
    codecs_bar: List[str],
    suptitle: str,
    panel_enc_title: str,
    panel_dec_title: str,
    tick_fontsize: float,
    badge_fontsize: float,
    bottom_rect: float,
) -> None:
    setup_square_rcparams()
    fig, axes = plt.subplots(2, 1, figsize=figsize, dpi=300)
    fig.suptitle(suptitle, y=0.985)

    sub = [
        r for r in rows
        if r["suite"] == suite_name
        and r["threads_mode"] == tmode
        and r["cache_mode"] == cmode
        and r["N"] > 256
    ]
    labels: List[str] = []
    for r in sub:
        if r["workload_label"] not in labels:
            labels.append(r["workload_label"])

    present_codecs = [c for c in codecs_bar if any(r["codec_id"] == c for r in sub)]
    lookup = {(r["workload_label"], r["codec_id"]): r for r in sub}
    tick_labels = [fmt_workload_2line(wl) for wl in labels]

    legend_handles: Dict[str, Any] = {}
    for row_i, (metric, title) in enumerate([
        ("encode_goodput_gbs", panel_enc_title),
        ("decode_goodput_gbs", panel_dec_title),
    ]):
        ax = axes[row_i]
        ax.set_title(title, pad=8)
        if not labels:
            ax.text(0.5, 0.5, f"No data for {suite_name}", ha="center", va="center")
            continue

        x = np.arange(len(labels))
        n_c = max(1, len(present_codecs))
        width = min(0.80 / n_c, 0.16)

        ymax = 0.0
        for ci, cid in enumerate(present_codecs):
            vals = [lookup[(wl, cid)][metric] if (wl, cid) in lookup else 0.0 for wl in labels]
            ymax = max(ymax, max(vals) if vals else 0.0)
            offset = (ci - (n_c - 1) / 2.0) * width
            st = CODEC_STYLE[cid]
            bars = ax.bar(
                x + offset, vals, width=width * 0.90,
                label=st["label"], color=st["color"],
                edgecolor="#FFFFFF", linewidth=0.6, zorder=3,
            )
            if cid not in legend_handles:
                legend_handles[cid] = bars[0]
            if cid == "cheetah_auto":
                y_pad = max(0.4, ymax * 0.018)
                for wl, b, v in zip(labels, bars, vals):
                    if v <= 0:
                        continue
                    val_txt = f"{v:.0f}" if v >= 10 else f"{v:.1f}"
                    if (wl, "leopard2_gfni") in lookup:
                        l2v = lookup[(wl, "leopard2_gfni")][metric]
                        if l2v > 0 and v >= l2v * 1.02:
                            ratio = v / l2v
                            r_str = f"{ratio:.2f}×" if ratio < 1.15 else f"{ratio:.1f}×"
                            val_txt = f"{val_txt}\n({r_str})"
                    ax.text(
                        b.get_x() + b.get_width() / 2.0, v + y_pad,
                        val_txt,
                        ha="center", va="bottom",
                        fontsize=badge_fontsize, fontweight="bold",
                        color="#9A3412", linespacing=1.08, zorder=6,
                    )

        ax.set_xticks(x)
        ax.set_xticklabels(tick_labels, rotation=0, ha="center", fontsize=tick_fontsize)
        ax.set_ylim(0, max(1.0, ymax * 1.28))
        ax.set_ylabel("Goodput (GB/s)")

    ordered_h = [legend_handles[c] for c in codecs_bar if c in legend_handles]
    ordered_l = [CODEC_STYLE[c]["label"] for c in codecs_bar if c in legend_handles]
    fig.legend(
        ordered_h, ordered_l,
        loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.008),
        frameon=True, borderpad=0.65, columnspacing=1.4,
    )
    fig.tight_layout(rect=[0.0, bottom_rect, 1.0, 0.945])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def plot_headline_large_workloads_a_storage(rows: List[Dict[str, Any]], out_path: Path) -> None:
    _plot_headline_workloads_vertical(
        rows, out_path,
        figsize=(8.8, 9.0),
        suite_name="object_storage", tmode="MT", cmode="cold",
        codecs_bar=["cheetah_auto", "leopard2_gfni", "leopard2_auto", "leopard2_avx512", "leopard2_avx2", "leopard_v1"],
        suptitle=(
            "Cheetah vs Leopard (v1 & v2) — Large Production Workloads (A)\n"
            "Object Storage / Ceph / S3 (64T, Cold DRAM >= 512 MiB Slab)"
        ),
        panel_enc_title="Encode Goodput — Cold DRAM >= 512 MiB Slab (64T)",
        panel_dec_title="Max-Data Erasure Decode (Shuffled E_d = M) — Cold DRAM >= 512 MiB Slab (64T)",
        tick_fontsize=9.8,
        badge_fontsize=8.9,
        bottom_rect=0.115,
    )


def plot_headline_large_workloads_b_archival(rows: List[Dict[str, Any]], out_path: Path) -> None:
    _plot_headline_workloads_vertical(
        rows, out_path,
        figsize=(9.2, 9.2),
        suite_name="archival_dram", tmode="MT", cmode="warm",
        codecs_bar=["cheetah_auto", "leopard2_gfni", "leopard2_avx512", "leopard2_avx2", "leopard_v1"],
        suptitle=(
            "Cheetah vs Leopard (v1 & v2) — Large Production Workloads (B)\n"
            "Huge Archival & AI Checkpoints (64T, 1–4 GiB True DRAM, S = 64 KiB)"
        ),
        panel_enc_title="Encode Goodput — 1–4 GiB True DRAM (64T, S = 64 KiB)",
        panel_dec_title="Max-Data Erasure Decode (Shuffled E_d = M) — 1–4 GiB True DRAM (64T, S = 64 KiB)",
        tick_fontsize=8.5,
        badge_fontsize=8.5,
        bottom_rect=0.105,
    )


# =============================================================================
# Small-Code Chart 1: 1T Single-Core Small-Code (N=16..256) incl. Intel ISA-L
# =============================================================================

def plot_small_1t(rows: List[Dict[str, Any]], out_path: Path) -> None:
    # Dynamically compute max speedup vs ISA-L GFNI at N = 64..256 and actual 1T decode comparison vs Leopard 2
    s_all = [
        r for r in rows
        if r["suite"] == "scaling_a" and r["threads_mode"] == "1T" and r["cache_mode"] == "warm"
        and abs(r["rate"] - 0.75) < 0.03 and 16 <= r["N"] <= 256
    ]
    lut = {(r["N"], r["shard_bytes"], r["codec_id"]): r for r in s_all}
    isal_max = 0.0
    dec_pairs: List[Tuple[float, float]] = []
    for (n, sb, cid), r in lut.items():
        if cid != "cheetah_auto":
            continue
        if n >= 64:
            isg = lut.get((n, sb, "isal_gfni"))
            if isg:
                if isg["encode_goodput_gbs"] > 0:
                    isal_max = max(isal_max, r["encode_goodput_gbs"] / isg["encode_goodput_gbs"])
                if isg["decode_goodput_gbs"] > 0:
                    isal_max = max(isal_max, r["decode_goodput_gbs"] / isg["decode_goodput_gbs"])
        l2 = lut.get((n, sb, "leopard2_gfni"))
        if l2 and r["decode_goodput_gbs"] > 0 and l2["decode_goodput_gbs"] > 0:
            dec_pairs.append((r["decode_goodput_gbs"], l2["decode_goodput_gbs"]))
    leads_all_l2_dec = bool(dec_pairs) and all(c > l for c, l in dec_pairs)
    if leads_all_l2_dec and isal_max >= 2.0:
        sub_line = f"Cheetah Leads Leo2-GFNI on All 1T Decodes & Beats ISA-L up to {isal_max:.0f}× at N = 64..256"
    elif isal_max >= 2.0:
        sub_line = f"Cheetah vs Upstream Leopard (v1 & v2) & Beats ISA-L up to {isal_max:.0f}× at N = 64..256"
    else:
        sub_line = "Cheetah vs Upstream Leopard (v1 & v2) and Intel ISA-L v2.31 (N = 16..256, 1T)"
    _plot_scaling_1t_regime(
        rows, out_path,
        n_min=16, n_max=256,
        xticks=[16, 32, 64, 128, 256],
        xlim=(13.5, 310),
        codecs_order=["cheetah_auto", "leopard2_gfni", "leopard2_avx512", "leopard2_avx2", "leopard_v1", "isal_gfni"],
        suptitle=(
            "Small-Codeword GF(2⁸) Scaling (1T, N = 16..256, Rate 0.75): Cheetah vs Leopard (v1 & v2) & Intel ISA-L v2.31\n"
            f"{sub_line}"
        ),
        show_dram_64k=False,
        show_64k_callout=False,
    )


# =============================================================================
# Helper: Shared 2x2 Grouped-Bar Realistic Workload Plotter (Small-Code Suite)
# =============================================================================

def _plot_workloads_2x2(
    rows: List[Dict[str, Any]],
    out_path: Path,
    *,
    suites_cfg: List[Tuple[str, str, str, str, int, int]],
    codecs_bar: List[str],
    suptitle: str,
    show_speedup_badges: bool = False,
) -> None:
    setup_rcparams()
    fig, axes = plt.subplots(2, 2, figsize=(15.2, 8.55), dpi=300)
    fig.suptitle(suptitle, y=0.985, fontsize=12.8)

    legend_handles: Dict[str, Any] = {}
    for row_i, (suite_name, tmode, cmode, section_title, n_min, n_max) in enumerate(suites_cfg):
        sub = [
            r for r in rows
            if r["suite"] == suite_name
            and r["threads_mode"] == tmode
            and r["cache_mode"] == cmode
            and n_min <= r["N"] <= n_max
        ]
        labels: List[str] = []
        for r in sub:
            if r["workload_label"] not in labels:
                labels.append(r["workload_label"])
        if not labels:
            for col_i in (0, 1):
                axes[row_i, col_i].text(0.5, 0.5, f"No data for {suite_name}", ha="center", va="center")
            continue

        present_codecs = [c for c in codecs_bar if any(r["codec_id"] == c for r in sub)]
        lookup = {(r["workload_label"], r["codec_id"]): r for r in sub}

        for col_i, (metric, kind) in enumerate([
            ("encode_goodput_gbs", "Encode"),
            ("decode_goodput_gbs", "Max-Data Erasure Decode (Shuffled E_d = M)"),
        ]):
            ax = axes[row_i, col_i]
            ax.set_title(f"{section_title}\n{kind}", fontsize=10.0, pad=8)
            x = np.arange(len(labels))
            n_c = max(1, len(present_codecs))
            width = min(0.80 / n_c, 0.16)

            ymax = 0.0
            for ci, cid in enumerate(present_codecs):
                vals = [lookup[(wl, cid)][metric] if (wl, cid) in lookup else 0.0 for wl in labels]
                ymax = max(ymax, max(vals) if vals else 0.0)
                offset = (ci - (n_c - 1) / 2.0) * width
                st = CODEC_STYLE[cid]
                bars = ax.bar(
                    x + offset, vals, width=width * 0.90,
                    label=st["label"], color=st["color"],
                    edgecolor="#FFFFFF", linewidth=0.5, zorder=3,
                )
                if cid not in legend_handles:
                    legend_handles[cid] = bars[0]
                if cid == "cheetah_auto":
                    y_pad = max(0.35, ymax * 0.016)
                    for wl, b, v in zip(labels, bars, vals):
                        if v <= 0:
                            continue
                        val_txt = f"{v:.0f}" if v >= 10 else f"{v:.1f}"
                        if show_speedup_badges and (wl, "leopard2_gfni") in lookup:
                            l2v = lookup[(wl, "leopard2_gfni")][metric]
                            if l2v > 0 and v >= l2v * 1.02:
                                ratio = v / l2v
                                r_str = f"{ratio:.2f}×" if ratio < 1.15 else f"{ratio:.1f}×"
                                val_txt = f"{val_txt}\n({r_str})"
                        ax.text(
                            b.get_x() + b.get_width() / 2.0, v + y_pad,
                            val_txt,
                            ha="center", va="bottom",
                            fontsize=7.0 if show_speedup_badges else 7.2,
                            fontweight="bold", color="#9A3412", linespacing=1.08, zorder=6,
                        )

            ax.set_xticks(x)
            ax.set_xticklabels([fmt_binary_units(wl) for wl in labels], rotation=15, ha="right", fontsize=8.5)
            ax.set_ylim(0, max(1.0, ymax * (1.30 if show_speedup_badges else 1.24)))
            if col_i == 0:
                ax.set_ylabel("Goodput (GB/s)")

    ordered_h = [legend_handles[c] for c in codecs_bar if c in legend_handles]
    ordered_l = [CODEC_STYLE[c]["label"] for c in codecs_bar if c in legend_handles]
    fig.legend(
        ordered_h, ordered_l,
        loc="lower center", ncol=min(4, max(1, len(ordered_h))),
        bbox_to_anchor=(0.5, 0.008), frameon=True, borderpad=0.6,
    )
    fig.tight_layout(rect=[0.0, 0.085, 1.0, 0.935])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


# =============================================================================
# Small-Code Chart 2: Small Realistic Workloads (N <= 256, Packet FEC & Storage)
# =============================================================================

def plot_small_workloads(rows: List[Dict[str, Any]], out_path: Path) -> None:
    _plot_workloads_2x2(
        rows, out_path,
        suites_cfg=[
            ("packet_fec", "1T", "warm", "A. Packet / Video / QUIC FEC (1T, Warm, N <= 256)", 1, 256),
            ("object_storage", "MT", "cold", "B. Small Object Storage (MT, Cold DRAM >= 512 MiB Slab, N <= 256)", 1, 256),
        ],
        codecs_bar=["cheetah_auto", "leopard2_gfni", "leopard2_auto", "leopard2_avx512", "leopard2_avx2", "leopard_v1", "isal_gfni"],
        suptitle=(
            "Small-Codeword Realistic Workloads (N <= 256): Cheetah vs Leopard (v1 & v2) & Intel ISA-L v2.31\n"
            "Goodput (K·S / t_median, SI GB/s) — Higher is Better"
        ),
        show_speedup_badges=False,
    )


# =============================================================================
# Chart 11: Shard-Level Error Detection & Self-Healing (verify / locate / correct)
# =============================================================================

def plot_shard_ec(sec_rows: List[Dict[str, Any]], out_path: Path) -> None:
    setup_rcparams()
    plt.rcParams.update({
        "font.size": 10.0,
        "axes.titlesize": 11.4,
        "axes.labelsize": 10.2,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 9.4,
        "legend.fontsize": 8.9,
        "figure.titlesize": 13.4,
    })

    # Canonical operating points spanning N = 14 .. 16,777,216 (2^24)
    shape_order = [
        ("10+4_1M",          "10+4\n1 MiB\n(Direct)"),
        ("60+4_64K",         "60+4\n64 KiB\n(Direct)"),
        ("192+64_64K",       "192+64\n64 KiB\n(GF8 LCH)"),
        ("200+50_64K",       "200+50\n64 KiB\n(Spill)"),
        ("12288+4096_4K",    "12K+4K\n4 KiB\n(PhiLCH16)"),
        ("43690+21846_4K",   "43.7K+21.8K\n4 KiB\n(Spill)"),
        ("98304+32768_4K",   "98K+33K\n4 KiB\n(PhiLCH32)"),
        ("524288+524288_4K", "524K+524K\n4 KiB\n(2 GiB data)"),
        ("4194248+56_4K",    "4.19M+56\n4 KiB\n(16 GiB data)"),
        ("16777152+64_4K",   "16.7M+64\n4 KiB\n(64 GiB data)"),
    ]

    lut: Dict[Tuple[str, str, int, str], Dict[str, Any]] = {}
    lut_ec: Dict[Tuple[str, str, int, str, int], Dict[str, Any]] = {}
    for r in sec_rows:
        lut[(r["isa"], r["shape"], r["threads"], r["op"])] = r
        lut_ec[(r["isa"], r["shape"], r["threads"], r["op"], r["e_cnt"])] = r

    # Prefer AVX512_GFNI, then AVX2_GFNI; fall back to whatever ISA is present in synthetic self-tests
    if any(r["isa"] == "AVX512_GFNI" for r in sec_rows):
        isa = "AVX512_GFNI"
    elif any(r["isa"] == "AVX2_GFNI" for r in sec_rows):
        isa = "AVX2_GFNI"
    else:
        isa = sec_rows[0]["isa"]
    if isa == "AVX512_GFNI":
        isa_disp = "512-bit AVX-512+GFNI (ZMM)"
        isa_footer = "512-bit AVX-512+GFNI (32 ZMMs, VPTERNLOGD, 64B VMOVNTDQ)"
    elif isa == "AVX2_GFNI":
        isa_disp = "Strictly 256-bit VEX AVX2+GFNI"
        isa_footer = "Strictly 256-bit VEX AVX2+GFNI (0 EVEX)"
    else:
        isa_disp = f"ISA: {isa}"
        isa_footer = f"ISA: {isa}"
    active = [(s, lbl) for s, lbl in shape_order if (isa, s, 64, "encode") in lut]
    if not active:
        return

    # Pin exact (op, e_cnt) for the large-e / mix series so legend & footnote match plotted data 100%
    pinned_bige: Dict[str, Tuple[str, int]] = {
        "10+4_1M":          ("correct_mix",  1),
        "60+4_64K":         ("correct_mix",  1),
        "192+64_64K":       ("correct_bige", 20),
        "200+50_64K":       ("correct_bige", 16),
        "12288+4096_4K":    ("correct_bige", 100),
        "43690+21846_4K":   ("correct_bige", 100),
        "98304+32768_4K":   ("correct_bige", 100),
        "524288+524288_4K": ("correct_bige", 100),
        "4194248+56_4K":    ("correct_bige", 16),
        "16777152+64_4K":   ("correct_bige", 16),
    }

    xs = np.arange(len(active), dtype=float)
    labels = [lbl for _, lbl in active]

    def get_metric(shape: str, thr: int, ops: Tuple[str, ...], field: str) -> Optional[float]:
        if ops == ("correct_bige", "correct_mix") and shape in pinned_bige:
            pop, pec = pinned_bige[shape]
            r = lut_ec.get((isa, shape, thr, pop, pec))
            return float(r[field]) if r is not None else None
        for op in ops:
            r = lut.get((isa, shape, thr, op))
            if r is not None:
                return float(r[field])
        return None

    n_vals = [lut[(isa, s, 64, "encode")]["N"] for s, _ in active]
    n_lo, n_hi = min(n_vals), max(n_vals)
    n_range_txt = (
        f"N = {n_lo:,} to {n_hi:,} (2²⁴) Shards"
        if n_hi == 16777216
        else (f"N = {n_lo:,} to {n_hi:,} Shards" if n_lo != n_hi else f"N = {n_lo:,} Shards")
    )

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.6, 9.8), dpi=300, sharex=True)
    fig.suptitle(
        f"Cheetah Shard-Level Error Detection & Self-Healing: {n_range_txt}\n"
        f"Zero Wire-Format Changes (2e + s ≤ R Exact MDS) • {isa_disp} • Threadripper 9980X",
        y=0.986, fontweight="bold", color="#0F172A",
    )

    # Subtle regime shading matching cheetah_full_range_16m.png
    x_min, x_max = -0.55, len(active) - 0.45
    def shade_regimes(ax: Any) -> None:
        if len(active) == 10:
            ax.axvspan(x_min, 1.5, color="#EFF6FF", alpha=0.72, zorder=0)
            ax.axvspan(1.5, 3.5, color="#ECFDF5", alpha=0.65, zorder=0)
            ax.axvspan(3.5, 5.5, color="#FFFBEB", alpha=0.68, zorder=0)
            ax.axvspan(5.5, x_max, color="#F3E8FF", alpha=0.45, zorder=0)
            for bx in (1.5, 3.5):
                ax.axvline(bx, color="#94A3B8", linestyle=":", linewidth=1.0, zorder=1)
            ax.axvline(5.5, color="#B91C1C", linestyle="--", linewidth=1.8, zorder=4)

    # --- Panel A: 64T Throughput (GB/s, grouped bars on log y-axis) ---
    ax1.set_title("A. Multi-Core (64T) Goodput: Encode vs Fused Verify & Atomic Self-Healing (GB/s, higher is better)", pad=9, color="#0F172A")
    shade_regimes(ax1)

    bar_specs = [
        ("Encode (baseline)",                 ("encode",),                             "#D55E00"),
        ("Verify (clean, fused)",             ("verify_clean",),                       "#0072B2"),
        ("Correct (0-err clean)",             ("correct_0e",),                         "#009E73"),
        ("Correct (1-err)",                   ("correct_1e",),                         "#E69F00"),
        ("Correct (large-e: 16–100 / mix)",   ("correct_bige", "correct_mix"),         "#CC79A7"),
    ]
    n_bars = len(bar_specs)
    bw = 0.156
    offsets = (np.arange(n_bars) - (n_bars - 1) / 2.0) * bw

    for b_idx, (blbl, ops, col) in enumerate(bar_specs):
        vals = [get_metric(s, 64, ops, "throughput_gbs") or 0.0 for s, _ in active]
        ax1.bar(
            xs + offsets[b_idx], vals, width=bw * 0.94,
            label=blbl, color=col, edgecolor="#FFFFFF", linewidth=0.55, zorder=5,
        )

    ax1.set_yscale("log")
    ax1.set_xlim(x_min, x_max)
    ax1.set_ylim(1.5, 3200.0)
    ax1.set_yticks([2, 5, 10, 20, 50, 100, 200, 500, 1000])
    ax1.yaxis.set_major_formatter(FuncFormatter(fmt_gbs_tick))
    ax1.set_ylabel("Goodput (GB/s, log scale)")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=5, frameon=True)

    if len(active) == 10:
        pill_y = 2250.0
        pkw = dict(ha="center", va="center", fontsize=8.2, fontweight="bold", zorder=11)
        ax1.text(0.5, pill_y, "Direct GF(2⁸)\n(0 B verify WS)", color="#1D4ED8",
                 bbox=dict(facecolor="#DBEAFE", edgecolor="#93C5FD", pad=2.2, lw=0.8), **pkw)
        ax1.text(2.5, pill_y, "GF(2⁸) LCH\n(N ≤ 256)", color="#047857",
                 bbox=dict(facecolor="#D1FAE5", edgecolor="#6EE7B7", pad=2.2, lw=0.8), **pkw)
        ax1.text(4.5, pill_y, "PhiLCH16\n(N ≤ 65,536)", color="#B45309",
                 bbox=dict(facecolor="#FEF3C7", edgecolor="#FCD34D", pad=2.2, lw=0.8), **pkw)
        ax1.text(7.5, pill_y, "Double-Subfield PhiLCH32 — Beyond 2¹⁶ Ceiling\n(N = 131K .. 16.7M Shards, up to 64 GiB Orig. Data)", color="#6B21A8",
                 bbox=dict(facecolor="#EDE9FE", edgecolor="#C4B5FD", pad=2.4, lw=0.9), **pkw)

        # Clean non-overlapping hero value annotations on Panel A
        c_box = dict(facecolor="#FFFFFF", alpha=0.95, edgecolor="#CBD5E1", lw=0.85, pad=2.2)
        h_box = dict(facecolor="#FFF7ED", alpha=0.97, edgecolor="#D55E00", lw=1.15, pad=2.5)
        akw = dict(arrowstyle="-|>", mutation_scale=10, lw=1.15, shrinkB=3)

        v0_c0 = get_metric("10+4_1M", 64, ("correct_0e",), "throughput_gbs")
        v0_v = get_metric("10+4_1M", 64, ("verify_clean",), "throughput_gbs")
        if v0_c0 and v0_v:
            ax1.annotate(
                f"Verify {v0_v:.0f} • 0e {v0_c0:.0f} GB/s",
                xy=(0 + offsets[2], v0_c0), xytext=(1.02, 1220.0),
                ha="center", va="center", fontsize=7.6, fontweight="bold", color="#0F172A",
                bbox=c_box, arrowprops=dict(color="#009E73", **akw), zorder=12,
            )
        v2_v = get_metric("192+64_64K", 64, ("verify_clean",), "throughput_gbs")
        if v2_v:
            ax1.annotate(
                f"Verify {v2_v:.0f} GB/s",
                xy=(2 + offsets[1], v2_v), xytext=(2.5, 920.0),
                ha="center", va="center", fontsize=7.6, fontweight="bold", color="#0F172A",
                bbox=c_box, arrowprops=dict(color="#0072B2", **akw), zorder=12,
            )
        v8_e16 = get_metric("4194248+56_4K", 64, ("correct_bige", "correct_mix"), "throughput_gbs")
        if v8_e16:
            ax1.annotate(
                f"4.19M (16 GiB data)\ne=16: {v8_e16:.1f} GB/s",
                xy=(8 + offsets[4], v8_e16), xytext=(7.25, 290.0),
                ha="center", va="center", fontsize=7.6, fontweight="bold", color="#0F172A",
                bbox=c_box, arrowprops=dict(color="#CC79A7", **akw), zorder=12,
            )
        v9_c1 = get_metric("16777152+64_4K", 64, ("correct_1e",), "throughput_gbs")
        v9_v = get_metric("16777152+64_4K", 64, ("verify_clean",), "throughput_gbs")
        v9_r1e = get_metric("16777152+64_4K", 64, ("correct_1e",), "ratio_vs_encode")
        if v9_c1 and v9_v:
            r1e_line = f"\n({v9_r1e:.2f}× Encode Time!)" if v9_r1e is not None else ""
            ax1.annotate(
                f"16.7M (2²⁴, 64 GiB data)\nVerify {v9_v:.1f} • 1e {v9_c1:.1f} GB/s{r1e_line}",
                xy=(9 + offsets[3], v9_c1), xytext=(8.72, 760.0),
                ha="center", va="center", fontsize=7.7, fontweight="bold", color="#9A3412",
                bbox=h_box, arrowprops=dict(color="#D55E00", **akw), zorder=12,
            )

    # --- Panel B: Overhead Ratio vs Encode (t_op / t_encode, log y-axis, lower is better) ---
    ax2.set_title("B. Cost Relative to Encode (t_op / t_encode, log scale — lower is better; 1.0× = encode parity)", pad=9, color="#0F172A")
    shade_regimes(ax2)
    ax2.axhspan(0.12, 1.05, color="#DCFCE7", alpha=0.35, zorder=0)
    ax2.axhline(1.0, color="#15803D", linestyle="--", linewidth=1.6, zorder=3)

    line_specs = [
        ("Verify clean (64T)",               64, ("verify_clean",),                     "#0072B2", "s", "-",  2.3, 10, False),
        ("Correct 0-err (64T)",              64, ("correct_0e",),                       "#009E73", "o", "--", 2.1, 11, True),
        ("Verify clean (1T)",                 1, ("verify_clean",),                     "#56B4E9", "v", ":",  1.9,  7, False),
        ("Correct 1-err (64T)",              64, ("correct_1e",),                       "#E69F00", "D", "-",  2.2,  9, False),
        ("Correct 1-err (1T)",                1, ("correct_1e",),                       "#D55E00", "^", "-.", 1.9,  8, False),
        ("Correct large-e / mix (64T)",      64, ("correct_bige", "correct_mix"),       "#CC79A7", "P", "-",  2.2,  9, False),
    ]
    for llbl, thr, ops, col, mk, ls, lw, zo, hollow in line_specs:
        px, py = [], []
        for idx, (s, _) in enumerate(active):
            val = get_metric(s, thr, ops, "ratio_vs_encode")
            if val is not None and val > 0.0:
                px.append(float(idx))
                py.append(val)
        if px:
            ax2.plot(
                px, py, label=llbl, color=col, marker=mk, linestyle=ls, linewidth=lw,
                markersize=6.2 if not hollow else 5.8,
                markerfacecolor="#FFFFFF" if hollow else col,
                markeredgecolor=col if hollow else "#FFFFFF",
                markeredgewidth=1.35 if hollow else 0.55,
                zorder=zo,
            )

    ax2.set_yscale("log")
    ax2.set_xlim(x_min, x_max)
    ax2.set_ylim(0.12, 56.0)
    ax2.set_yticks([0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0])
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}×"))
    ax2.set_ylabel("Latency Ratio vs Encode (log scale)")
    ax2.set_xticks(xs)
    ax2.set_xticklabels(labels)
    ax2.legend(loc="upper right", ncol=3, frameon=True, fontsize=8.4)

    if len(active) == 10:
        ver_ratios = [v for v in (get_metric(s, 64, ("verify_clean",), "ratio_vs_encode") for s, _ in active) if v is not None]
        c0_ratios = [v for v in (get_metric(s, 64, ("correct_0e",), "ratio_vs_encode") for s, _ in active) if v is not None]
        if ver_ratios:
            ver_rng = f"{min(ver_ratios):.2f}×–{max(ver_ratios):.2f}×"
            n_v = len(ver_ratios)
            scope_lbl = f"All {n_v} Plotted 64T Shapes" if n_v == len(active) else f"{n_v}/{len(active)} Plotted 64T Shapes"
            if c0_ratios:
                c0_rng = f"{min(c0_ratios):.2f}×–{max(c0_ratios):.2f}×"
                c0_part = f" (Correct 0-err: {c0_rng})" if len(c0_ratios) == n_v else f" (Correct 0-err {len(c0_ratios)}/{len(active)}: {c0_rng})"
            else:
                c0_part = ""
            ax2.text(
                7.45, 0.44, f"1.0× Parity Band: Fused Verify Runs at {ver_rng} Encode Time\nAcross {scope_lbl}{c0_part}",
                ha="center", va="center", fontsize=7.8, fontweight="bold", color="#166534",
                bbox=dict(facecolor="#F0FDF4", alpha=0.96, edgecolor="#86EFAC", lw=0.85, pad=2.6), zorder=11,
            )
        r9_1e = get_metric("16777152+64_4K", 64, ("correct_1e",), "ratio_vs_encode")
        r9_16 = get_metric("16777152+64_4K", 64, ("correct_bige", "correct_mix"), "ratio_vs_encode")
        if r9_1e and r9_16:
            ax2.annotate(
                f"16.7M (64 GiB data)\n1e: {r9_1e:.2f}× • e=16: {r9_16:.2f}× enc time",
                xy=(9.0, r9_16), xytext=(8.15, 6.2),
                ha="center", va="center", fontsize=7.8, fontweight="bold", color="#0F172A",
                bbox=dict(facecolor="#FFF7ED", alpha=0.96, edgecolor="#D55E00", lw=1.0, pad=2.5),
                arrowprops=dict(arrowstyle="-|>", mutation_scale=10, lw=1.15, color="#D55E00", shrinkB=4),
                zorder=12,
            )

    footer_line2 = (
        "Large-e bars/points show e=16 (200+50, 4.19M, 16.7M), e=20 (192+64), e=100 (12K..524K); Direct GF(2⁸) (R=4) shows mixed e=1, s=2; GiB = orig. data K·S (results/shard_ec_benchmarks.csv)."
        if len(active) == 10
        else f"Plotted shapes ({len(active)}): {', '.join(s for s, _ in active)}; GiB = orig. data K·S (results/shard_ec_benchmarks.csv)."
    )
    fig.text(
        0.5, 0.008,
        f"Idle AMD Threadripper 9980X (64C/128T) • GCC 13.3 -O3 • {isa_footer} • CLOCK_MONOTONIC_RAW median (3–31 runs).\n"
        f"{footer_line2}",
        ha="center", va="bottom", fontsize=7.6, color="#475569",
    )
    plt.tight_layout(rect=[0.0, 0.042, 1.0, 0.935], h_pad=2.3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# =============================================================================
# Markdown Benchmark Tables Generator (for README.md / docs/benchmark_tables.md)
# =============================================================================

def generate_markdown_tables(
    rows: List[Dict[str, Any]],
    out_path: Path,
    full_rows: Optional[List[Dict[str, Any]]] = None,
    nogfni_rows: Optional[List[Dict[str, Any]]] = None,
    shard_ec_rows: Optional[List[Dict[str, Any]]] = None,
    isa_sweep_rows: Optional[List[Dict[str, Any]]] = None,
    highlights_rows: Optional[List[Dict[str, Any]]] = None,
    next_wave_rows: Optional[List[Dict[str, Any]]] = None,
) -> None:
    lines: List[str] = []
    lines.append("## Benchmarks — Full-Range `N = 16 .. 16,777,216 (2^24)` & Comparisons vs Upstream Leopard and Intel ISA-L")
    lines.append("")
    primary_isa = (
        "AVX512_GFNI"
        if (full_rows and any(r["isa"] == "AVX512_GFNI" for r in full_rows))
        or (shard_ec_rows and any(r["isa"] == "AVX512_GFNI" for r in shard_ec_rows))
        or any("512" in r.get("isa_class", "") for r in rows if r.get("codec_id") == "cheetah_auto")
        else "AVX2_GFNI"
    )
    ch_isa_hdr = "512b AVX-512+GFNI" if primary_isa == "AVX512_GFNI" else "256b GFNI"
    ch_isa_md = "`AVX-512+GFNI`" if primary_isa == "AVX512_GFNI" else "`AVX2+GFNI`"
    ch_isa_note = (
        "Under the `CHEETAH_2.0` C11/C++20 ABI, Cheetah `AUTO` runs **512-bit AVX-512F/BW/VL + GFNI (32 ZMMs)** in isolated leaf TUs "
        "(across 9 concrete CPU ISAs + `AUTO` — 5 x86-64 SIMD including plain non-GFNI `CHEETAH_ISA_AVX512 = 7`, 3 ARM SIMD [`ARMv9 SVE2`, `ARMv8.2-A NEON+SHA3`, baseline `ARMv8.0-A NEON`], and `Scalar` — while 128-bit `SSSE3` and 256-bit `AVX2` / `AVX2+GFNI` leaf TUs stay untouched at `-mno-avx512*` with 0 EVEX)"
        if primary_isa == "AVX512_GFNI"
        else "Under the `CHEETAH_2.0` C11/C++20 ABI, Cheetah is compiled **strictly 256-bit AVX2 + VEX GFNI (`-mno-avx512*`)**"
    )
    lines.append(
        "> Measured apples-to-apples on an idle **AMD Ryzen Threadripper 9980X (64C/128T, 8 CCDs × 32 MiB L3 = 256 MiB Agg-L3)** "
        "using identical 64B-aligned buffers and `CLOCK_MONOTONIC_RAW` medians after warmup: `vs_actual_leopard` uses 3–9 repeats (`>= 15` for short unbatched calls) with mandatory 5-pattern exact MDS verification; "
        "the full-range and non-GFNI `AVX2` sweeps use 7 repeats (5 if `>= 150 ms`, 3 if `>= 800 ms`; 5/3 on non-GFNI) verified bit-exact on burst, seeded random, and 4-loss masks. "
        "All values report **Goodput** (`K·S / t_median`, SI decimal GB/s); in all `Enc / Dec` comparison tables below, `Dec` reports **max-data erasure decode** (shuffled `E_d = M = R` lost data shards). "
        f"{ch_isa_note}. "
        "In `results/vs_actual_leopard.csv`, 100% (`282/282`) of `cheetah_auto` and `cheetah_tower` rows were refreshed on the idle 9980X alongside preserved verified `leopard*`/`isal*` reference rows "
        "(upstream Leopard 2 in **AVX2**, **AVX2+GFNI (256-bit VEX)**, **AVX-512VL (EVEX 256-bit)**, and **Native AUTO (Zen 5)** modes)."
    )
    lines.append("")

    # Section 0: Full-Range 16 .. 16,777,216 (2^24) Cheetah AUTO Scaling
    if full_rows:
        lines.append(f"### Full-Range Scaling (`N = 16 .. 16,777,216 = 2^24`, Cheetah `AUTO`, {ch_isa_md})")
        lines.append("")
        lines.append("![Cheetah Full-Range Scaling 16 to 16.7M Shards](charts/cheetah_full_range_16m.png)")
        lines.append("")
        sweep_1t = {r["N"]: r for r in full_rows if r["group"] == "sweep_r75" and r["req_threads"] == 1}
        sweep_64t = {r["N"]: r for r in full_rows if r["group"] == "sweep_r75" and r["req_threads"] == 64}
        ns_full = sorted(set(sweep_1t.keys()) | set(sweep_64t.keys()))
        if ns_full:
            lines.append("#### Power-of-2 Full-Range Sweep (`N = 2^4 .. 2^24`, Rate `K/N = 0.75`, `results/full_range_16m.csv`)")
            lines.append("")
            lines.append("| `N` (`2^p`) | `K + R` | `S` | Engine | `1T` Enc / Burst / Rand / 4-Loss (GB/s) | MT (Req 64T) Enc / Burst / Rand / 4-Loss (GB/s) | MT `T` | MT WS |")
            lines.append("| ---: | :---: | :---: | :--- | :---: | :---: | ---: | ---: |")
            for n in ns_full:
                r1 = sweep_1t.get(n)
                r64 = sweep_64t.get(n)
                ref = r64 or r1
                assert ref is not None
                p = int(round(math.log2(n)))
                eng = friendly_engine_name(ref["engine_detail"])
                s_str = fmt_shard_bytes(ref["shard_bytes"])
                t1_str = (
                    f"{r1['enc_gbs']:.2f} / {r1['dec_burst_gbs']:.2f} / {r1['dec_random_gbs']:.2f} / {r1['dec_4loss_gbs']:.2f}"
                    if r1 else "—"
                )
                t64_str = (
                    f"**{r64['enc_gbs']:.2f} / {r64['dec_burst_gbs']:.2f}** / {r64['dec_random_gbs']:.2f} / **{r64['dec_4loss_gbs']:.2f}**"
                    if r64 else "—"
                )
                mt_t_str = f"{r64['resolved_threads']}T" if r64 else "—"
                if r64:
                    ws_mib = r64["workspace_mib"]
                    ws_str = f"{ws_mib:.2f} MiB" if (0.0 < ws_mib < 0.1) else f"{ws_mib:.1f} MiB"
                else:
                    ws_str = "—"
                lines.append(
                    f"| {n:,} (`2^{p}`) | `{ref['K']:,}+{ref['R']:,}` | {s_str} | {eng} | {t1_str} | {t64_str} | {mt_t_str} | {ws_str} |"
                )
            lines.append("")

        callouts_1t = {r["label"]: r for r in full_rows if r["group"] == "callout_gt64k" and r["req_threads"] == 1}
        callouts_64t = {r["label"]: r for r in full_rows if r["group"] == "callout_gt64k" and r["req_threads"] == 64}
        c_labels: List[str] = []
        for r in full_rows:
            if r["group"] == "callout_gt64k" and r["label"] not in c_labels:
                c_labels.append(r["label"])
        if c_labels:
            lines.append("#### Beyond-`2^16` Additional Operating Points (`r = 0.75 / 0.96` & Low-Parity, `PhiLCH32`)")
            lines.append("")
            lines.append("| Operating Point | `S` | Stripe | `1T` Enc / Burst / Rand / 4-Loss (GB/s) | `64T` Enc / Burst / Rand / 4-Loss (GB/s) | `64T` WS |")
            lines.append("| :--- | :---: | ---: | :---: | :---: | ---: |")
            for lbl in c_labels:
                r1 = callouts_1t.get(lbl)
                r64 = callouts_64t.get(lbl)
                ref = r64 or r1
                assert ref is not None
                s_str = fmt_shard_bytes(ref["shard_bytes"])
                stripe_str = f"{ref['stripe_mib']/1024.0:.1f} GiB" if ref["stripe_mib"] >= 1024.0 else f"{ref['stripe_mib']:.0f} MiB"
                t1_str = (
                    f"{r1['enc_gbs']:.2f} / {r1['dec_burst_gbs']:.2f} / {r1['dec_random_gbs']:.2f} / {r1['dec_4loss_gbs']:.2f}"
                    if r1 else "—"
                )
                t64_str = (
                    f"**{r64['enc_gbs']:.2f} / {r64['dec_burst_gbs']:.2f}** / {r64['dec_random_gbs']:.2f} / **{r64['dec_4loss_gbs']:.2f}**"
                    if r64 else "—"
                )
                ws_str = f"{r64['workspace_mib']:.1f} MiB" if r64 else "—"
                lines.append(f"| {fmt_binary_units(lbl)} | {s_str} | {stripe_str} | {t1_str} | {t64_str} | {ws_str} |")
            lines.append("")

    if nogfni_rows:
        ng_1t = {r["label"]: r for r in nogfni_rows if r["req_threads"] == 1}
        ng_64t = {r["label"]: r for r in nogfni_rows if r["req_threads"] == 64}
        ng_labels: List[str] = []
        for r in nogfni_rows:
            if r["label"] not in ng_labels:
                ng_labels.append(r["label"])
        if ng_labels:
            lines.append("### Non-GFNI `AVX2` (`CHEETAH_ISA_AVX2`) Portability Spot-Check (`10+4` to `16.7M`)")
            lines.append("")
            lines.append("| Workload | Engine | `1T` Enc / Burst / Rand / 4-Loss (GB/s) | MT (Req 64T) Enc / Burst / Rand / 4-Loss (GB/s) | MT `T` |")
            lines.append("| :--- | :--- | :---: | :---: | ---: |")
            for lbl in ng_labels:
                r1 = ng_1t.get(lbl)
                r64 = ng_64t.get(lbl)
                ref = r64 or r1
                assert ref is not None
                eng = friendly_engine_name(ref["engine_detail"])
                t1_str = (
                    f"{r1['enc_gbs']:.2f} / {r1['dec_burst_gbs']:.2f} / {r1['dec_random_gbs']:.2f} / {r1['dec_4loss_gbs']:.2f}"
                    if r1 else "—"
                )
                t64_str = (
                    f"**{r64['enc_gbs']:.2f} / {r64['dec_burst_gbs']:.2f}** / {r64['dec_random_gbs']:.2f} / **{r64['dec_4loss_gbs']:.2f}**"
                    if r64 else "—"
                )
                mt_t_str = f"{r64['resolved_threads']}T" if r64 else "—"
                lines.append(f"| {fmt_binary_units(lbl)} | {eng} | {t1_str} | {t64_str} | {mt_t_str} |")
            lines.append("")

    lines.append("### Headline Large-Code (`256 < N <= 65,536`) Benchmark Charts vs Leopard 1 & 2")
    lines.append("")
    lines.append("> In all `Enc / Dec` comparison tables below (`results/vs_actual_leopard.csv`), `Enc` is systematic encode goodput and `Dec` is **max-data erasure decode** goodput (shuffled `E_d = M = R` lost data shards; seeded uniform random decode is shown in Part B below).")
    lines.append("")
    lines.append("| Part A | Part B |")
    lines.append("| :---: | :---: |")
    lines.append("| ![64-Core Large-Code Encode & Max-Data Erasure Decode](charts/headline_large_mt_a_enc_dec.png) | ![64-Core Large-Code Seeded Random Erasure Decode](charts/headline_large_mt_b_random_dec.png) |")
    lines.append("| ![Single-Core Large-Code Scaling S=4 KiB](charts/headline_large_1t_a_4k.png) | ![Single-Core Large-Code Scaling S=64 KiB](charts/headline_large_1t_b_64k.png) |")
    lines.append("| ![Large Object Storage Cold-DRAM Workloads](charts/headline_large_workloads_a_storage.png) | ![Huge 1-4 GiB Archival & AI Checkpoints](charts/headline_large_workloads_b_archival.png) |")
    lines.append("")

    def fmt_pair(r: Optional[Dict[str, Any]]) -> str:
        if not r:
            return "—"
        return f"{r['encode_goodput_gbs']:.2f} / {r['decode_goodput_gbs']:.2f}"

    def fmt_ratio(ch: Optional[Dict[str, Any]], base: Optional[Dict[str, Any]]) -> str:
        if not ch or not base or base["encode_goodput_gbs"] <= 0 or base["decode_goodput_gbs"] <= 0:
            return "—"
        re = ch["encode_goodput_gbs"] / base["encode_goodput_gbs"]
        rd = ch["decode_goodput_gbs"] / base["decode_goodput_gbs"]
        return f"**{re:.2f}x / {rd:.2f}x**"

    # Table 1: Single-Core Scaling (S = 4 KiB & 64 KiB, Rate 0.75)
    for s_val, s_lbl in [(4096, "4 KiB"), (65536, "64 KiB")]:
        sub = [
            r for r in rows
            if r["suite"] == "scaling_a" and r["threads_mode"] == "1T"
            and r["cache_mode"] == "warm" and r["shard_bytes"] == s_val
            and abs(r["rate"] - 0.75) < 0.03
        ]
        if not sub:
            continue
        ns = sorted({r["N"] for r in sub})
        lut = {(r["N"], r["codec_id"]): r for r in sub}
        has_l2u = any(r["codec_id"] == "leopard2_auto" for r in sub)
        lines.append(f"### Single-Core (1T) Scaling — `S = {s_lbl}`, Rate `K/N = 0.75` (`Enc / Dec` GB/s)")
        lines.append("")
        if has_l2u:
            lines.append(f"| `N` | `K` | Cheetah AUTO ({ch_isa_hdr}) | Leopard 1 (AVX2) | Leopard 2 (AVX2) | Leopard 2 (256b GFNI) | Leopard 2 (AVX-512VL) | Leopard 2 (AUTO) | ISA-L (GFNI) | Cheetah vs Leo2-GFNI |")
            lines.append("| ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        else:
            lines.append(f"| `N` | `K` | Cheetah AUTO ({ch_isa_hdr}) | Leopard 1 (AVX2) | Leopard 2 (AVX2) | Leopard 2 (256b GFNI) | Leopard 2 (AVX-512VL) | ISA-L (GFNI) | Cheetah vs Leo2-GFNI |")
            lines.append("| ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for n in ns:
            ch = lut.get((n, "cheetah_auto"))
            k = ch["K"] if ch else next(r["K"] for r in sub if r["N"] == n)
            l1 = lut.get((n, "leopard_v1"))
            l2a = lut.get((n, "leopard2_avx2"))
            l2g = lut.get((n, "leopard2_gfni"))
            l2x = lut.get((n, "leopard2_avx512"))
            l2u = lut.get((n, "leopard2_auto"))
            isg = lut.get((n, "isal_gfni"))
            if has_l2u:
                lines.append(
                    f"| {n:,} | {k:,} | **{fmt_pair(ch)}** | {fmt_pair(l1)} | {fmt_pair(l2a)} | {fmt_pair(l2g)} | {fmt_pair(l2x)} | {fmt_pair(l2u)} | {fmt_pair(isg)} | {fmt_ratio(ch, l2g)} |"
                )
            else:
                lines.append(
                    f"| {n:,} | {k:,} | **{fmt_pair(ch)}** | {fmt_pair(l1)} | {fmt_pair(l2a)} | {fmt_pair(l2g)} | {fmt_pair(l2x)} | {fmt_pair(isg)} | {fmt_ratio(ch, l2g)} |"
                )
        lines.append("")

    # Table 2: Multi-Core (64C/128T) S = 64 KiB L3 -> True DRAM
    sub_mt = [
        r for r in rows
        if r["suite"] == "scaling_a" and r["threads_mode"] == "MT"
        and r["cache_mode"] == "warm" and r["shard_bytes"] == 65536
        and r["N"] >= 512 and abs(r["rate"] - 0.75) < 0.03
    ]
    if sub_mt:
        ns = sorted({r["N"] for r in sub_mt})
        lut = {(r["N"], r["codec_id"]): r for r in sub_mt}
        has_l2u = any(r["codec_id"] == "leopard2_auto" for r in sub_mt)
        lines.append("### Multi-Core (64C/128T) Scaling — `S = 64 KiB`, Rate `K/N = 0.75` (`Enc / Dec` GB/s)")
        lines.append("")
        if has_l2u:
            lines.append("| `N` | `K` | Tier | Cheetah AUTO (Engine) | Leopard 1 (AVX2) | Leopard 2 (AVX2) | Leopard 2 (256b GFNI) | Leopard 2 (AVX-512VL) | Leopard 2 (AUTO) | Cheetah vs Leo2-GFNI |")
            lines.append("| ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        else:
            lines.append("| `N` | `K` | Tier | Cheetah AUTO (Engine) | Leopard 1 (AVX2) | Leopard 2 (AVX2) | Leopard 2 (256b GFNI) | Leopard 2 (AVX-512VL) | Cheetah vs Leo2-GFNI |")
            lines.append("| ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for n in ns:
            ch = lut.get((n, "cheetah_auto"))
            k = ch["K"] if ch else next(r["K"] for r in sub_mt if r["N"] == n)
            tier = ch["cache_tier"] if ch else ""
            eng = ch["engine_detail"] if ch else ""
            l1 = lut.get((n, "leopard_v1"))
            l2a = lut.get((n, "leopard2_avx2"))
            l2g = lut.get((n, "leopard2_gfni"))
            l2x = lut.get((n, "leopard2_avx512"))
            l2u = lut.get((n, "leopard2_auto"))
            if has_l2u:
                lines.append(
                    f"| {n:,} | {k:,} | {tier} | **{fmt_pair(ch)}** ({eng}) | {fmt_pair(l1)} | {fmt_pair(l2a)} | {fmt_pair(l2g)} | {fmt_pair(l2x)} | {fmt_pair(l2u)} | {fmt_ratio(ch, l2g)} |"
                )
            else:
                lines.append(
                    f"| {n:,} | {k:,} | {tier} | **{fmt_pair(ch)}** ({eng}) | {fmt_pair(l1)} | {fmt_pair(l2a)} | {fmt_pair(l2g)} | {fmt_pair(l2x)} | {fmt_ratio(ch, l2g)} |"
                )
        lines.append("")

    # Table 3: Realistic Production Workloads
    for suite_name, tmode, cmode, heading in [
        ("packet_fec", "1T", "warm", "### Realistic Workload A — Packet / Video / QUIC FEC (1T, Warm, `Enc / Dec` GB/s)"),
        ("object_storage", "MT", "cold", "### Realistic Workload B — Distributed Object Storage / Ceph / S3 (MT, Cold DRAM `>= 512 MiB` Slab, `Enc / Dec` GB/s)"),
        ("archival_dram", "MT", "warm", "### Realistic Workload C — Huge Archival / AI Checkpoints (MT, 1–4 GiB True DRAM, `S = 64 KiB`, `Enc / Dec` GB/s)"),
    ]:
        sub = [
            r for r in rows
            if r["suite"] == suite_name and r["threads_mode"] == tmode and r["cache_mode"] == cmode
        ]
        if not sub:
            continue
        wls: List[str] = []
        for r in sub:
            if r["workload_label"] not in wls:
                wls.append(r["workload_label"])
        lut = {(r["workload_label"], r["codec_id"]): r for r in sub}
        has_l2u = any(r["codec_id"] == "leopard2_auto" for r in sub)
        has_isg = any(r["codec_id"] == "isal_gfni" for r in sub)
        lines.append(heading)
        lines.append("")
        if suite_name == "object_storage":
            lines.append(
                "> Note: `MT` rows in this cold-storage table cap at `64T` per codec; across `results/vs_actual_leopard.csv`, "
                "auto-tuned `MT` rows span `1T` (tiny L1/L2 stripes avoiding thread-pool overhead) up to `64T` (storage/scaling/archival) and `128T` (`200+50 1.4 KiB`)."
            )
            lines.append("")
        hdr = ["Workload", f"Cheetah AUTO ({ch_isa_hdr})", "Leopard 1 (AVX2)", "Leopard 2 (AVX2)", "Leopard 2 (256b GFNI)", "Leopard 2 (AVX-512VL)"]
        if has_l2u:
            hdr.append("Leopard 2 (AUTO)")
        if has_isg:
            hdr.append("ISA-L (GFNI)")
        hdr.append("Cheetah vs Leo2-GFNI")
        lines.append("| " + " | ".join(hdr) + " |")
        lines.append("| :--- | " + " | ".join([":---:"] * (len(hdr) - 1)) + " |")
        for wl in wls:
            ch = lut.get((wl, "cheetah_auto"))
            l1 = lut.get((wl, "leopard_v1"))
            l2a = lut.get((wl, "leopard2_avx2"))
            l2g = lut.get((wl, "leopard2_gfni"))
            l2x = lut.get((wl, "leopard2_avx512"))
            l2u = lut.get((wl, "leopard2_auto"))
            isg = lut.get((wl, "isal_gfni"))
            row_cells = [fmt_binary_units(wl), f"**{fmt_pair(ch)}**", fmt_pair(l1), fmt_pair(l2a), fmt_pair(l2g), fmt_pair(l2x)]
            if has_l2u:
                row_cells.append(fmt_pair(l2u))
            if has_isg:
                row_cells.append(fmt_pair(isg))
            row_cells.append(fmt_ratio(ch, l2g))
            lines.append("| " + " | ".join(row_cells) + " |")
        lines.append("")

    # Table 4: Small-Code Charts + Candid "Where Leopard 2 Is Faster" Summary (auto-verified from CSV)
    lines.append("### Small-Codeword (`N <= 256`) Charts & Where Leopard 2 Is Faster")
    lines.append("")
    lines.append("![Small-Code Single-Core Scaling vs Leopard & ISA-L](charts/small_1t_vs_leopard.png)")
    lines.append("![Small-Code Realistic Workloads vs Leopard & ISA-L](charts/small_workloads_vs_leopard.png)")
    lines.append("")

    # Compute exact summary examples from CSV so nothing is hardcoded out of sync
    all_lut = {
        (r["suite"], r["workload_label"], r["cache_mode"], r["threads_mode"], r["codec_id"]): r
        for r in rows
    }
    def best_l2(suite: str, wl: str, cm: str, tm: str, metric: str) -> Optional[Dict[str, Any]]:
        cands = [
            all_lut[(suite, wl, cm, tm, cid)]
            for cid in ("leopard2_gfni", "leopard2_avx2", "leopard2_avx512", "leopard2_auto")
            if (suite, wl, cm, tm, cid) in all_lut
        ]
        return max(cands, key=lambda x: x[metric]) if cands else None

    small_n_wins: List[str] = []
    small_n_ratios: List[float] = []
    small_n_dec_ratios: List[Tuple[float, str]] = []
    mid_1t_wins: List[str] = []
    mid_1t_ratios: List[float] = []
    mid_1t_ns: List[int] = []
    mid_1t_refs: set[str] = set()
    other_wins: List[str] = []
    other_dec_ratios: List[Tuple[float, str]] = []
    seen_keys = []
    for r in rows:
        k = (r["suite"], r["workload_label"], r["cache_mode"], r["threads_mode"])
        if k not in seen_keys:
            seen_keys.append(k)

    l2_tag = {
        "leopard2_gfni": "Leo2-GFNI",
        "leopard2_avx2": "Leo2-AVX2",
        "leopard2_avx512": "Leo2-AVX512",
        "leopard2_auto": "Leo2-AUTO",
    }

    for suite, wl, cm, tm in seen_keys:
        ch = all_lut.get((suite, wl, cm, tm, "cheetah_auto"))
        if not ch:
            continue
        # Always report single-backend (enc / dec) pairs — never mix encode from one backend with decode from another!
        l2g = all_lut.get((suite, wl, cm, tm, "leopard2_gfni"))
        be = best_l2(suite, wl, cm, tm, "encode_goodput_gbs")
        bd = best_l2(suite, wl, cm, tm, "decode_goodput_gbs")
        if not be or not bd:
            continue
        ref = l2g if l2g is not None else be
        ce, cd = ch["encode_goodput_gbs"], ch["decode_goodput_gbs"]
        re_max, rd_max = be["encode_goodput_gbs"], bd["decode_goodput_gbs"]
        if re_max <= ce * 1.02 and rd_max <= cd * 1.02:
            continue
        sb = ch["shard_bytes"]
        s_str = fmt_shard_bytes(sb)
        ref_lbl = l2_tag.get(ref["codec_id"], ref["codec_id"])
        ref_e, ref_d = ref["encode_goodput_gbs"], ref["decode_goodput_gbs"]
        alt_note = ""
        if be["codec_id"] != ref["codec_id"] and be["encode_goodput_gbs"] > ref_e * 1.01:
            alt_note = f"; {l2_tag.get(be['codec_id'], be['codec_id'])} `{be['encode_goodput_gbs']:.2f}/{be['decode_goodput_gbs']:.2f} GB/s`"
        elif bd["codec_id"] != ref["codec_id"] and bd["decode_goodput_gbs"] > ref_d * 1.01:
            alt_note = f"; {l2_tag.get(bd['codec_id'], bd['codec_id'])} `{bd['encode_goodput_gbs']:.2f}/{bd['decode_goodput_gbs']:.2f} GB/s`"
        extra_ctx = ""
        if suite == "object_storage" and cm == "cold" and tm == "MT" and cd > 0 and ref_d > cd * 2.0:
            rand_part = f" and random decode `{ch['decode_random_goodput_gbs']:.2f} GB/s`" if ch["decode_random_goodput_gbs"] > 0 else ""
            enc_part = f"; Cheetah wins encode `{ce/ref_e:.2f}×`{rand_part}" if ref_e > 0 and ce > ref_e else ""
            extra_ctx = f" (`{ref_d/cd:.2f}×` shuffled max-data decode{enc_part})"
        desc = f"`{ch['K']}+{ch['M']}` (`S={s_str}`, {cm}, {tm}): Cheetah `{ce:.2f}/{cd:.2f}` vs {ref_lbl} `{ref_e:.2f}/{ref_d:.2f} GB/s`{alt_note}{extra_ctx}"
        if ch["N"] <= 256:
            if ce > 0 and re_max > ce * 1.02:
                small_n_ratios.append(re_max / ce)
            if suite == "object_storage" and cm == "cold" and tm == "MT" and cd > 0 and ref_d > cd * 1.02:
                small_n_dec_ratios.append((ref_d / cd, f"`{ch['K']}+{ch['M']}` (`{ref_d:.2f} / {cd:.2f} GB/s`)"))
            if (suite == "object_storage" and cm == "cold" and tm == "MT" and ch["N"] in (14, 20, 80) and sb == 65536) or \
               (suite == "packet_fec" and tm == "1T" and ch["N"] in (80, 250)) or \
               (suite == "scaling_a" and sb == 65536 and tm == "1T" and ch["N"] in (16, 256)):
                small_n_wins.append(desc)
        elif tm == "1T" and ch["N"] <= 8192 and ref_e > ce * 1.02 and cd > ref_d:
            mid_1t_ratios.append(ref_e / ce)
            mid_1t_ns.append(ch["N"])
            mid_1t_refs.add(ref_lbl)
            mid_1t_wins.append(
                f"`{ch['K']}+{ch['M']}` (`S={s_str}`, {cm}, 1T): {ref_lbl} enc `{ref_e:.2f}` vs Cheetah `{ce:.2f} GB/s` (**{ref_e/ce:.2f}x**; Cheetah still wins decode `{cd:.2f}` vs `{ref_d:.2f} GB/s`)"
            )
        elif ch["N"] > 256:
            if suite == "object_storage" and cm == "cold" and tm == "MT" and cd > 0 and ref_d > cd * 1.02:
                other_dec_ratios.append((ref_d / cd, f"`{ch['K']}+{ch['M']}` (`{ref_d:.2f} / {cd:.2f} GB/s`)"))
            other_wins.append(desc)

    sn_rng = (
        f"`{min(small_n_ratios):.2f}×–{max(small_n_ratios):.2f}×`"
        if len(small_n_ratios) >= 2 and abs(max(small_n_ratios) - min(small_n_ratios)) >= 0.01
        else (f"`{small_n_ratios[0]:.2f}×`" if small_n_ratios else "measurably")
    )
    m1_rng = (
        f"`{min(mid_1t_ratios):.2f}x`"
        if len(mid_1t_ratios) == 1
        else (f"`{min(mid_1t_ratios):.2f}x–{max(mid_1t_ratios):.2f}x`" if mid_1t_ratios else "modestly")
    )
    m1_n_band = (
        f"`N = {mid_1t_ns[0]:,}`"
        if len(set(mid_1t_ns)) == 1
        else (f"`N = {min(mid_1t_ns):,}..{max(mid_1t_ns):,}`" if mid_1t_ns else "`N > 256`")
    )

    # Dynamically check planned/random decode exceptions on N > 256 (zero hardcoded numbers)
    extra_notes: List[str] = []
    for suite, wl, cm, tm in seen_keys:
        ch = all_lut.get((suite, wl, cm, tm, "cheetah_auto"))
        if not ch or ch["N"] <= 256:
            continue
        bp = best_l2(suite, wl, cm, tm, "decode_planned_goodput_gbs")
        br = best_l2(suite, wl, cm, tm, "decode_random_goodput_gbs")
        if bp and ch["decode_planned_goodput_gbs"] > 0 and bp["decode_planned_goodput_gbs"] > ch["decode_planned_goodput_gbs"] * 1.03:
            extra_notes.append(
                f"`{ch['K']}+{ch['M']}` (`S={ch['shard_bytes']//1024} KiB`, {cm}, {tm}) planned `decode_with_plan()`: "
                f"Leo2 `{bp['decode_planned_goodput_gbs']:.1f}` vs Cheetah `{ch['decode_planned_goodput_gbs']:.1f} GB/s` "
                f"(Cheetah enc `{ch['encode_goodput_gbs']:.1f}` / dec `{ch['decode_goodput_gbs']:.1f}` / rand `{ch['decode_random_goodput_gbs']:.1f}` GB/s)"
            )
        if br and ch["decode_random_goodput_gbs"] > 0 and br["decode_random_goodput_gbs"] > ch["decode_random_goodput_gbs"] * 1.03:
            extra_notes.append(
                f"`{ch['K']}+{ch['M']}` (`S={ch['shard_bytes']//1024} KiB`, {cm}, {tm}) random decode: "
                f"Leo2 `{br['decode_random_goodput_gbs']:.1f}` vs Cheetah `{ch['decode_random_goodput_gbs']:.1f} GB/s`"
            )

    has_any_l2_win = bool(small_n_ratios or small_n_wins or mid_1t_wins or other_wins or extra_notes)
    if has_any_l2_win:
        lines.append(
            "Cheetah's primary engineering focus is large-codeword (`N > 256`), multi-core, and DRAM-resident Reed-Solomon erasure coding. "
            "Across our apples-to-apples benchmark suite, upstream **Leopard 2** outperforms Cheetah in the following regimes (exact verified numbers from `results/vs_actual_leopard.csv`):"
        )
        lines.append("")

    sec_idx = 1
    if small_n_ratios or small_n_wins:
        dec_clause = ""
        if small_n_dec_ratios:
            max_r, max_lbl = max(small_n_dec_ratios, key=lambda x: x[0])
            dec_clause = f", and on cold-DRAM multi-core shuffled max-data decode reach `{max_r:.2f}×` on {max_lbl}"
        ex_suffix = " Representative single-backend examples:" if small_n_wins else ""
        lines.append(
            f"{sec_idx}. **Small-codeword `GF(2^8)` regime (`N <= 256`):** Leopard 2's hand-specialized `GF(2^8)` butterfly kernels (`T2/T8/T16/T32`) outperform Cheetah on encode by {sn_rng} on select small-`N` sizes (especially 1T encode and cold-DRAM small-stripe storage){dec_clause}.{ex_suffix}"
        )
        for item in small_n_wins[:6]:
            lines.append(f"   - {item}")
        sec_idx += 1
    if mid_1t_wins:
        # Check actual sweep coverage & wins against CSV before asserting them
        s4k_pairs = [
            (all_lut[k], all_lut.get((k[0], k[1], k[2], k[3], "leopard2_gfni")))
            for k in all_lut
            if k[4] == "cheetah_auto" and k[0] == "scaling_a" and k[2] == "warm" and k[3] == "1T"
            and all_lut[k]["shard_bytes"] == 4096 and all_lut[k]["N"] >= 512
        ]
        s4k_ns = sorted({c["N"] for c, _ in s4k_pairs})
        sweeps_4k_1t = len(s4k_ns) >= 2 and all(
            l2 is not None and c["encode_goodput_gbs"] > l2["encode_goodput_gbs"] and c["decode_goodput_gbs"] > l2["decode_goodput_gbs"]
            for c, l2 in s4k_pairs
        )
        mt64_pairs = [
            (all_lut[k], all_lut.get((k[0], k[1], k[2], k[3], "leopard2_gfni")))
            for k in all_lut
            if k[4] == "cheetah_auto" and k[0] == "scaling_a" and k[2] == "warm" and k[3] == "MT"
            and all_lut[k]["shard_bytes"] == 65536 and all_lut[k]["N"] >= 512
        ]
        mt64_ns = sorted({c["N"] for c, _ in mt64_pairs})
        wins_mt64_enc = len(mt64_ns) >= 2 and all(
            l2 is not None and c["encode_goodput_gbs"] > l2["encode_goodput_gbs"]
            for c, l2 in mt64_pairs
        )
        ref_summary = " / ".join(sorted(mid_1t_refs)) if mid_1t_refs else "Leopard 2"
        cell_lbl = "Isolated mid-size single-core (`1T`) encode cell" if len(mid_1t_wins) == 1 else "Select mid-size single-core (`1T`) encode cells"
        this_lbl = "this cell" if len(mid_1t_wins) == 1 else "these cells"
        extra_clauses = ["Cheetah wins decode across " + this_lbl]
        if sweeps_4k_1t:
            extra_clauses.append(f"sweeps all measured `S = 4 KiB` `1T` cells (`N = {s4k_ns[0]:,}..{s4k_ns[-1]:,}`)")
        if wins_mt64_enc:
            extra_clauses.append(f"wins all measured multi-core `S = 64 KiB` encode points (`N = {mt64_ns[0]:,}..{mt64_ns[-1]:,}`)")
        lines.append(
            f"{sec_idx}. **{cell_lbl} ({m1_n_band}):** {ref_summary} narrowly edges out Cheetah on `1T` encode by {m1_rng} on {this_lbl} while " + ", and ".join(extra_clauses) + ":"
        )
        for item in mid_1t_wins[:6]:
            lines.append(f"   - {item}")
        sec_idx += 1
    if other_wins:
        lines.append(f"{sec_idx}. **Other isolated `N > 256` cells where Leopard 2 is faster:**")
        for item in other_wins[:6]:
            lines.append(f"   - {item}")
        sec_idx += 1
    if extra_notes:
        lines.append("   - **Planned / random decode exceptions (`N > 256`):**")
        for note in extra_notes[:5]:
            lines.append(f"     - {note}")
    if sec_idx == 1 and not extra_notes:
        lines.append("*(No Leopard 2 comparison cells exceeded Cheetah by >2% in the supplied CSV.)*")
    lines.append("")

    # Section S: Shard-Level Error Detection & Self-Healing (verify / locate / correct)
    active_sec_rows = [r for r in shard_ec_rows if r["engine"] in ACTIVE_SHARD_EC_ENGINES] if shard_ec_rows else []
    if active_sec_rows:
        lines.append("---")
        lines.append("")
        lines.append("### Shard-Level Error Detection & Self-Healing (`verify`, `locate`, `correct`)")
        lines.append("")
        lines.append(
            "> Measured on an idle **AMD Ryzen Threadripper 9980X (64C/128T)** (`CLOCK_MONOTONIC_RAW` median of 3–31 runs, GCC 13.3 `-O3`, "
            "exact `2e + s <= R` MDS recovery verified on every call, zero wire-format changes). "
            "Throughput values report original-payload goodput (`K·S / t_median`, SI decimal GB/s). "
            "Parenthesized ratios in **Verify (Clean)** and **Correct (`0e`)** report **operation latency divided by encode latency** (`t_op / t_enc`; `< 1.00×` is faster than encode, `> 1.00×` is slower). "
            f"Active {len(active_sec_rows)}-row dataset in [results/shard_ec_benchmarks.csv](../results/shard_ec_benchmarks.csv) "
            "(note: `TOWER_LCH_GF65536` in historical CSV rows corresponds to `CHEETAH_ENGINE_PHILCH16` at `N <= 65,536` and `CHEETAH_ENGINE_PHILCH32` at `N > 65,536` in the `CHEETAH_2.0` ABI)."
        )
        lines.append("")
        lines.append("![Cheetah Shard-EC Performance](charts/cheetah_shard_ec.png)")
        lines.append("")

        def append_sec_table(title: str, isa_filter: str, thr_filter: int) -> None:
            sub = [
                r for r in active_sec_rows
                if r["isa"] == isa_filter and r["threads"] == thr_filter
            ]
            if not sub:
                return
            order: List[str] = []
            by_s: Dict[str, Dict[str, Dict[str, Any]]] = {}
            for r in sub:
                if r["shape"] not in order:
                    order.append(r["shape"])
                by_s.setdefault(r["shape"], {})[r["op"]] = r
            lines.append(f"#### {title}")
            lines.append("")
            lines.append(
                "| Shape (`K+R`, `S`) | Engine | Enc | Verify (Clean) | Correct (`0e`) | Locate / Correct (`1e`) | Correct (`4e` / Mix) | Correct (Large-`e`) | Verify / Correct WS |"
            )
            lines.append("| :--- | :--- | ---: | ---: | ---: | :---: | :---: | :---: | ---: |")
            for shp in order:
                ops = by_s[shp]
                ref = ops["encode"]
                s_str = fmt_shard_bytes(ref["shard_bytes"])
                enc_s = f"{ref['throughput_gbs']:.2f}"
                ver = ops.get("verify_clean")
                ver_s = f"**{ver['throughput_gbs']:.2f}** (`{ver['ratio_vs_encode']:.2f}×`)" if ver else "—"
                c0 = ops.get("correct_0e")
                c0_s = f"**{c0['throughput_gbs']:.2f}** (`{c0['ratio_vs_encode']:.2f}×`)" if c0 else "—"
                l1, c1 = ops.get("locate_1e"), ops.get("correct_1e")
                lc1_s = f"{l1['throughput_gbs']:.2f} / {c1['throughput_gbs']:.2f}" if (l1 and c1) else "—"
                c4, cm = ops.get("correct_4e"), ops.get("correct_mix")
                if c4 and cm:
                    c4m_s = f"{c4['throughput_gbs']:.2f} / {cm['throughput_gbs']:.2f} (`e={cm['e_cnt']},s={cm['s_cnt']}`)"
                elif cm:
                    c4m_s = f"— / {cm['throughput_gbs']:.2f} (`e={cm['e_cnt']},s={cm['s_cnt']}`)"
                else:
                    c4m_s = "—"
                cb1, cb2 = ops.get("correct_bige"), ops.get("correct_bige2")
                if cb1 and cb2:
                    big_s = f"{cb1['throughput_gbs']:.2f} (`e={cb1['e_cnt']}`) / {cb2['throughput_gbs']:.2f} (`e={cb2['e_cnt']}`)"
                elif cb1:
                    big_s = f"{cb1['throughput_gbs']:.2f} (`e={cb1['e_cnt']}`)"
                else:
                    big_s = "—"
                cor_ws_s = fmt_ws_bytes(ref['correct_ws_bytes']) if ref['correct_ws_bytes'] > 0 else "—"
                ws_s = f"{fmt_ws_bytes(ref['verify_ws_bytes'])} / {cor_ws_s}"
                lines.append(
                    f"| `{ref['K']:,}+{ref['R']:,}` ({s_str}) | `{ref['engine']}` | {enc_s} | {ver_s} | {c0_s} | {lc1_s} | {c4m_s} | {big_s} | {ws_s} |"
                )
            lines.append("")

        sec_isa = "AVX512_GFNI" if any(r["isa"] == "AVX512_GFNI" for r in shard_ec_rows) else "AVX2_GFNI"
        sec_isa_lbl = "AVX-512+GFNI" if sec_isa == "AVX512_GFNI" else "AVX2+GFNI"
        append_sec_table(f"Multi-Core (`64T`, `{sec_isa_lbl}`, Goodput GB/s)", sec_isa, 64)
        append_sec_table(f"Single-Core (`1T`, `{sec_isa_lbl}`, Goodput GB/s)", sec_isa, 1)
        append_sec_table("Non-GFNI `AVX2` Portability Spot-Check (`64T`, Goodput GB/s)", "AVX2", 64)
        append_sec_table("Non-GFNI `AVX2` Portability Spot-Check (`1T`, Goodput GB/s)", "AVX2", 1)

    if isa_sweep_rows:
        shape_order: List[str] = []
        by_shape: Dict[str, Dict[str, Dict[str, Any]]] = {}
        for r in isa_sweep_rows:
            if int(r["verified"]) != 1:
                raise ValueError(f"Unverified ISA sweep row: {r}")
            if r["shape"] not in shape_order:
                shape_order.append(r["shape"])
            by_shape.setdefault(r["shape"], {})[r["isa"]] = r
        enc_ratios = [float(by_shape[s]["AVX512"]["enc_gbs"]) / float(by_shape[s]["AVX2"]["enc_gbs"]) for s in shape_order if "AVX512" in by_shape[s] and "AVX2" in by_shape[s]]
        cor_ratios = [float(by_shape[s]["AVX512"]["correct_1e_gbs"]) / float(by_shape[s]["AVX2"]["correct_1e_gbs"]) for s in shape_order if "AVX512" in by_shape[s] and "AVX2" in by_shape[s]]
        lines.append("---")
        lines.append("")
        lines.append("### Forced-ISA 6-Backend x86-64 Portability Sweep (`1T`, `results/cheetah_isa_sweep.csv`)")
        lines.append("")
        lines.append(
            f"> Measured on the idle Threadripper 9980X (`1T`, `Enc / 1e Cor` Goodput GB/s, every row `verified == 1`). "
            f"Demonstrates plain 512-bit **`AVX-512` (`CHEETAH_ISA_AVX512 = 7`, non-GFNI)** delivering **`{min(enc_ratios):.2f}×–{max(enc_ratios):.2f}×`** encode "
            f"and **`{min(cor_ratios):.2f}×–{max(cor_ratios):.2f}×`** `1e` Shard-EC speedup over 256-bit non-GFNI `AVX2` across all four engines (`Direct`, `GF256_LCH`, `PhiLCH16`, `PhiLCH32`)."
        )
        lines.append("")
        lines.append("| Shape (`K+R`, `S`) | `AVX-512+GFNI` | `AVX2+GFNI` | `AVX-512` (No GFNI) | `AVX2` (No GFNI) | `SSSE3` | `Scalar` | `AVX-512` vs `AVX2` (`Enc / 1e Cor`) |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for shp in shape_order:
            d = by_shape[shp]
            ref = next(iter(d.values()))
            s_lbl = f"`{int(ref['K']):,}+{int(ref['R']):,}` ({fmt_shard_bytes(int(ref['shard_bytes']))})"
            def _ip(isa_k: str) -> str:
                return f"{float(d[isa_k]['enc_gbs']):.2f} / {float(d[isa_k]['correct_1e_gbs']):.2f}" if isa_k in d else "—"
            r_enc = float(d["AVX512"]["enc_gbs"]) / float(d["AVX2"]["enc_gbs"])
            r_cor = float(d["AVX512"]["correct_1e_gbs"]) / float(d["AVX2"]["correct_1e_gbs"])
            lines.append(
                f"| {s_lbl} | **{_ip('AVX512_GFNI')}** | {_ip('AVX2_GFNI')} | **{_ip('AVX512')}** | {_ip('AVX2')} | {_ip('SSSE3')} | {_ip('SCALAR')} | **{r_enc:.2f}× / {r_cor:.2f}×** |"
            )
        lines.append("")

    if highlights_rows:
        xfer5 = [r for r in highlights_rows if r["feature"] == "XFER-05_AVX512"]
        if xfer5:
            x_shapes: List[str] = []
            x_by: Dict[str, Dict[str, Dict[str, Any]]] = {}
            for r in xfer5:
                if r["shape"] not in x_shapes:
                    x_shapes.append(r["shape"])
                x_by.setdefault(r["shape"], {})[r["isa"]] = r
            lines.append("#### Plain `AVX-512` (Non-GFNI) vs `AVX2` & `AVX-512+GFNI` Cold-Slab Encode Scaling")
            lines.append("")
            lines.append("| Shape (`K+R`, `S`, Threads) | `AVX-512+GFNI` (GB/s) | `AVX-512` No-GFNI (GB/s) | `AVX2` No-GFNI (GB/s) | `AVX-512` vs `AVX2` |")
            lines.append("| :--- | ---: | ---: | ---: | ---: |")
            for shp in x_shapes:
                d = x_by[shp]
                ref = next(iter(d.values()))
                s_lbl = f"`{int(ref['K']):,}+{int(ref['R']):,}` ({fmt_shard_bytes(int(ref['S']))}, `{int(ref['threads'])}T`)"
                g5 = float(d["AVX512_GFNI"]["throughput_gbs"])
                a5 = float(d["AVX512"]["throughput_gbs"])
                a2 = float(d["AVX2"]["throughput_gbs"])
                lines.append(f"| {s_lbl} | {g5:.2f} | **{a5:.2f}** | {a2:.2f} | **{a5/a2:.2f}×** |")
            lines.append("")

        hr = [r for r in highlights_rows if r["feature"] == "ALGO-02/03/08"]
        if hr:
            hr_order: List[str] = []
            hr_by: Dict[str, Dict[int, Dict[str, Any]]] = {}
            for r in hr:
                if r["shape"] not in hr_order:
                    hr_order.append(r["shape"])
                hr_by.setdefault(r["shape"], {})[int(r["e_cnt"])] = r
            lines.append("---")
            lines.append("")
            lines.append("### High-Rate Small-Loss Erasure Recovery (`AVX-512+GFNI`)")
            lines.append("")
            lines.append(
                "> Unified reduced-quotient locator, cropped shifted bulk inverse transform, and subfield-factored `GF(2^32)` residual recovery "
                "(goodput GB/s, median of idle-host runs, 100% bit-exact verified)."
            )
            lines.append("")
            lines.append("| Shape (`K+R`, `S`, Threads) | `E_d = 1` (GB/s) | `E_d = 4` (GB/s) | `E_d = 8` (GB/s) | `E_d = 16` (GB/s) | `E_d = 32` (GB/s) |")
            lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
            from decimal import Decimal, ROUND_HALF_UP
            for shp in hr_order:
                d = hr_by[shp]
                ref = next(iter(d.values()))
                s_lbl = f"`{int(ref['K']):,}+{int(ref['R']):,}` ({fmt_shard_bytes(int(ref['S']))}, `{int(ref['threads'])}T`)"
                cells = []
                for ec in (1, 4, 8, 16, 32):
                    if ec in d:
                        vs = str(Decimal(str(d[ec]["throughput_gbs"])).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
                        cells.append(f"**{vs}**" if ec in (1, 4) else vs)
                    else:
                        cells.append("—")
                lines.append(f"| {s_lbl} | " + " | ".join(cells) + " |")
            lines.append("")

        me = [r for r in highlights_rows if r["feature"] == "R2-3B.3+3B.5/ALGO-06"]
        if me:
            me_order: List[str] = []
            me_by: Dict[str, Dict[Tuple[str, int], Dict[str, Any]]] = {}
            for r in me:
                if r["shape"] not in me_order:
                    me_order.append(r["shape"])
                me_by.setdefault(r["shape"], {})[(r["op"], int(r["e_cnt"]))] = r
            lines.append("---")
            lines.append("")
            lines.append("### Multi-Error Shard-EC Scaling (`e = 1 .. 128`, `AVX-512+GFNI`)")
            lines.append("")
            lines.append(
                "> Showcases scaled-Cauchy `e = 1` fastpath, closed-form characteristic-2 degree-3/4 solvers, and deterministic "
                "Coordinate-Bit Subspace-GCD & `GF(2^32)/GF(2^16)` Subfield-GCD root finders (`Locate / Correct` Goodput GB/s, zero extra workspace, 100% bit-exact verified)."
            )
            lines.append("")
            lines.append("| Shape (`K+R`, `S`, Threads) | `e = 1` (GB/s) | `e = 3` (GB/s) | `e = 4` (GB/s) | `e = 16` (GB/s) | `e = 64` (GB/s) | `e = 128` (GB/s) |")
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
            for shp in me_order:
                d = me_by[shp]
                ref = next(iter(d.values()))
                s_lbl = f"`{int(ref['K']):,}+{int(ref['R']):,}` ({fmt_shard_bytes(int(ref['S']))}, `{int(ref['threads'])}T`)"
                cells = []
                for ec in (1, 3, 4, 16, 64, 128):
                    loc = d.get(("locate", ec))
                    cor = d.get(("correct", ec))
                    if loc and cor:
                        lv, cv = float(loc["throughput_gbs"]), float(cor["throughput_gbs"])
                        cells.append(f"**{lv:.2f} / {cv:.2f}**" if ec in (1, 128) else f"{lv:.2f} / {cv:.2f}")
                    else:
                        cells.append("—")
                lines.append(f"| {s_lbl} | " + " | ".join(cells) + " |")
            lines.append("")

    if next_wave_rows:
        nw_verified = [r for r in next_wave_rows if int(r.get("verified", 0)) == 1]
        nw_lut: Dict[Tuple[Any, ...], Dict[str, Any]] = {
            (r["feature"], r["subpath"], r["shape"], r["isa"], int(r["threads"]), r["op"], int(r["e_cnt"]), int(r["s_cnt"])): r
            for r in nw_verified
        }

        def nw_gbs(key: Tuple[Any, ...], bold: bool = False) -> str:
            rec = nw_lut.get(key)
            if not rec:
                return "—"
            val = f"{float(rec['throughput_gbs']):.2f}"
            return f"**{val}**" if bold else val

        def nw_gbs_ms(key: Tuple[Any, ...], bold: bool = False) -> str:
            rec = nw_lut.get(key)
            if not rec:
                return "—"
            val = f"{float(rec['throughput_gbs']):.2f}"
            ms = float(rec["median_ms"])
            ms_s = f"{ms:.3f} ms" if ms < 1.0 else f"{ms:.2f} ms"
            return f"**{val}** ({ms_s})" if bold else f"{val} ({ms_s})"

        def nw_ws(key: Tuple[Any, ...]) -> str:
            rec = nw_lut.get(key)
            if not rec:
                return "—"
            wsb = int(rec["workspace_bytes"])
            if wsb == 0:
                return "0 B"
            if wsb < 1024 * 1024:
                return f"{wsb / 1024.0:.1f} KiB"
            return f"{wsb / (1024.0 * 1024.0):.2f} MiB"

        lines.append("---")
        lines.append("")
        lines.append("### Deferred-Shear, Multi-Error, Toom-2.5 & Transposed Product-Tree Highlights")
        lines.append("")
        lines.append(
            f"> Measured on the idle Threadripper 9980X (`GCC 13.3 -O3 -DNDEBUG`, `1T = CPU 8`, `8T = CCD1 CPUs 8..15`; "
            f"`{len(nw_verified)}/{len(next_wave_rows)}` rows `verified == 1`). "
            "Full raw datasets archived in [results/](../results/)."
        )
        lines.append("")

        # Deferred-Shear High-Rate Encode (+ HighRate control rows)
        lines.append("#### Pure-`GF(2^8)` Deferred-Shear High-Rate Encode (`PhiLCH16` & `PhiLCH32`, Goodput GB/s)")
        lines.append("")
        lines.append(
            "> Note: Deferred-shear encode runs on **`1T` `AVX-512+GFNI`** (`SingleThread`, `M == T`, `T in {4..64}`: `10,000+4` and `65,537+16`); "
            "`8T` columns use multi-threaded HighRate encode, `1T` `AVX-512` / `AVX2` columns are non-deferred portable/fallback comparison baselines, "
            "and `10,000+1,000` / `65,537+1,000` (`T = 1,024`, `M != T`) are standard HighRate control rows."
        )
        lines.append("")
        lines.append("| Subpath / Role | Shape (`K+R`, `S`) | `1T` `AVX-512+GFNI` | `8T` `AVX-512+GFNI` (MT HighRate) | `1T` `AVX-512` (non-deferred) | `1T` `AVX2` (non-deferred) | `1T / 8T` WS |")
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | ---: |")
        nw7a_specs = [
            ("GF16_DeferredShear", "`GF16_DeferredShear` (`1T` GFNI deferred-shear)", "10000+4_4KB", "`10,000+4` (4 KiB)"),
            ("GF16_DeferredShear", "`GF16_DeferredShear` (`1T` GFNI deferred-shear)", "10000+4_64KB", "`10,000+4` (64 KiB)"),
            ("GF16_DeferredShear", "Standard HighRate control (`T=1,024`)", "10000+1000_4KB", "`10,000+1,000` (4 KiB)"),
            ("GF32_DeferredShear", "`GF32_DeferredShear` (`1T` GFNI deferred-shear)", "65537+16_4KB", "`65,537+16` (4 KiB)"),
            ("GF32_DeferredShear", "`GF32_DeferredShear` (`1T` GFNI deferred-shear)", "65537+16_64KB", "`65,537+16` (64 KiB)"),
            ("GF32_DeferredShear", "Standard HighRate control (`T=1,024`)", "65537+1000_4KB", "`65,537+1,000` (4 KiB)"),
        ]
        for sp, sp_lbl, shp, lbl in nw7a_specs:
            k1 = ("NW-7a", sp, shp, "AVX512_GFNI", 1, "encode", 0, 0)
            k8 = ("NW-7a", sp, shp, "AVX512_GFNI", 8, "encode", 0, 0)
            k5 = ("NW-7a", sp, shp, "AVX512", 1, "encode", 0, 0)
            k2 = ("NW-7a", sp, shp, "AVX2", 1, "encode", 0, 0)
            lines.append(
                f"| {sp_lbl} | {lbl} | {nw_gbs_ms(k1, True)} | {nw_gbs_ms(k8, True)} | {nw_gbs(k5)} | {nw_gbs(k2)} | {nw_ws(k1)} / {nw_ws(k8)} |"
            )
        lines.append("")

        # Deferred-Shear Cropped IFFT
        lines.append("#### Deferred-Shear Cropped Bulk IFFT (`oneshot` & `PreparedRepairPlan`, Goodput GB/s)")
        lines.append("")
        lines.append(
            "> Note: Deferred-shear cropped IFFT runs on **GFNI** (`1T`/`8T` `AVX-512+GFNI`) for `q_dim in [2..6]` (`q in {4..64}`, i.e., `e in {16, 64}` below); "
            "`e = 256` (`q = 256`) and non-GFNI `1T` `AVX-512` / `AVX2` columns run non-deferred cropped IFFT baselines "
            "(and `GF16_PreparedRepair` is the `0 B` WS `PreparedRepairPlan` path)."
        )
        lines.append("")
        lines.append("| Subpath / Role | Shape (`K+R`, `S`) | `e` | `1T` `AVX-512+GFNI` | `8T` `AVX-512+GFNI` | `1T` `AVX-512` (non-deferred) | `1T` `AVX2` (non-deferred) | `1T / 8T` WS |")
        lines.append("| :--- | :--- | ---: | :---: | :---: | :---: | :---: | ---: |")
        nw2_specs = [
            ("GF16_CroppedIFFT", "`GF16_CroppedIFFT` (GFNI deferred-shear)", "10000+1000_4KB", "`10,000+1,000` (4 KiB)", "decode_oneshot", 16),
            ("GF16_CroppedIFFT", "`GF16_CroppedIFFT` (GFNI deferred-shear)", "10000+1000_4KB", "`10,000+1,000` (4 KiB)", "decode_oneshot", 64),
            ("GF16_CroppedIFFT", "`GF16_CroppedIFFT` (non-deferred, `q=256`)", "10000+1000_4KB", "`10,000+1,000` (4 KiB)", "decode_oneshot", 256),
            ("GF16_CroppedIFFT", "`GF16_CroppedIFFT` (GFNI deferred-shear)", "10000+1000_64KB", "`10,000+1,000` (64 KiB)", "decode_oneshot", 16),
            ("GF16_PreparedRepair", "`GF16_PreparedRepair` (`0 B` WS plan)", "10000+1000_4KB", "`10,000+1,000` (4 KiB)", "decode_prepared", 16),
            ("GF32_CroppedIFFT", "`GF32_CroppedIFFT` (GFNI deferred-shear)", "65537+1000_4KB", "`65,537+1,000` (4 KiB)", "decode_oneshot", 16),
            ("GF32_CroppedIFFT", "`GF32_CroppedIFFT` (GFNI deferred-shear)", "65537+1000_4KB", "`65,537+1,000` (4 KiB)", "decode_oneshot", 64),
        ]
        for sp, sp_lbl, shp, lbl, op, ec in nw2_specs:
            k1 = ("NW-2", sp, shp, "AVX512_GFNI", 1, op, ec, 0)
            k8 = ("NW-2", sp, shp, "AVX512_GFNI", 8, op, ec, 0)
            k5 = ("NW-2", sp, shp, "AVX512", 1, op, ec, 0)
            k2 = ("NW-2", sp, shp, "AVX2", 1, op, ec, 0)
            lines.append(
                f"| {sp_lbl} | {lbl} | {ec} | {nw_gbs_ms(k1, True)} | {nw_gbs_ms(k8, True)} | {nw_gbs(k5)} | {nw_gbs(k2)} | {nw_ws(k1)} / {nw_ws(k8)} |"
            )
        lines.append("")

        # Shard-EC Narrow-Prefix (192+64)
        lines.append("#### Shard-EC Narrow-Prefix Multi-Row `e <= 4` (`192+64`, `Locate / Correct` GB/s)")
        lines.append("")
        lines.append("| Shape (`S`) | Faults (`e, s`) | `1T` `AVX-512+GFNI` (`Loc / Cor`) | `8T` `AVX-512+GFNI` (`Loc / Cor`) | `1T` `AVX-512` (`Loc / Cor`) | `1T` `AVX2` (`Loc / Cor`) |")
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: |")

        def nw3_pair(shp: str, isa: str, thr: int, ec: int, sc: int, bold: bool = False) -> str:
            kl = ("NW-3", "Tier075_NarrowPrefix", shp, isa, thr, "locate", ec, sc)
            kc = ("NW-3", "Tier075_NarrowPrefix", shp, isa, thr, "correct", ec, sc)
            rl, rc = nw_lut.get(kl), nw_lut.get(kc)
            if not rl or not rc:
                return "—"
            s = f"{float(rl['throughput_gbs']):.2f} / {float(rc['throughput_gbs']):.2f}"
            return f"**{s}**" if bold else s

        nw3_specs = [
            ("192+64_4KB", "`192+64` (4 KiB)", 1, 0, "`e=1, s=0` (Tier 0.5 control)"),
            ("192+64_4KB", "`192+64` (4 KiB)", 2, 0, "`e=2, s=0`"),
            ("192+64_4KB", "`192+64` (4 KiB)", 3, 0, "`e=3, s=0`"),
            ("192+64_4KB", "`192+64` (4 KiB)", 4, 0, "`e=4, s=0`"),
            ("192+64_4KB", "`192+64` (4 KiB)", 2, 2, "`e=2, s=2` (mix)"),
            ("192+64_4KB", "`192+64` (4 KiB)", 3, 2, "`e=3, s=2` (mix)"),
            ("192+64_64KB", "`192+64` (64 KiB)", 2, 0, "`e=2, s=0`"),
            ("192+64_64KB", "`192+64` (64 KiB)", 3, 0, "`e=3, s=0`"),
            ("192+64_64KB", "`192+64` (64 KiB)", 4, 0, "`e=4, s=0`"),
        ]
        for shp, lbl, ec, sc, flbl in nw3_specs:
            lines.append(
                f"| {lbl} | {flbl} | {nw3_pair(shp, 'AVX512_GFNI', 1, ec, sc, True)} | "
                f"{nw3_pair(shp, 'AVX512_GFNI', 8, ec, sc, True)} | "
                f"{nw3_pair(shp, 'AVX512', 1, ec, sc)} | {nw3_pair(shp, 'AVX2', 1, ec, sc)} |"
            )
        lines.append("")

        # Toom-2.5 PreparedRepairPlan (GF(2^32))
        lines.append("#### Tower-Native Toom-2.5 `GF(2^32)` `PreparedRepairPlan` (`0 B` `1T` WS, Goodput GB/s)")
        lines.append("")
        lines.append("| Subpath | Shape (`K+R`, `S`) | `e` | `1T` `AVX-512+GFNI` | `8T` `AVX-512+GFNI` | `1T` `AVX-512` | `1T` `AVX2` | `1T / 8T` WS |")
        lines.append("| :--- | :--- | ---: | :---: | :---: | :---: | :---: | ---: |")
        nw5_specs = [
            ("SubfieldBarycentric", "65537+1000_4KB", "`65,537+1,000` (4 KiB)", 8),
            ("SubfieldBarycentric", "65537+1000_4KB", "`65,537+1,000` (4 KiB)", 16),
            ("SubfieldBarycentric_hi", "70000+1000_4KB", "`70,000+1,000` (4 KiB)", 8),
            ("SubfieldBarycentric_hi", "70000+1000_4KB", "`70,000+1,000` (4 KiB)", 16),
            ("DenseLinear_hi32", "4096+48_4KB", "`4,096+48` (4 KiB)", 8),
            ("DenseLinear_hi32", "4096+48_4KB", "`4,096+48` (4 KiB)", 16),
            ("DenseLinear_hi32_16K", "4096+48_16KB", "`4,096+48` (16 KiB)", 8),
            ("DenseLinear_hi32_16K", "4096+48_16KB", "`4,096+48` (16 KiB)", 16),
            ("DualVandermonde_hi32", "4096+64_4KB", "`4,096+64` (4 KiB)", 8),
            ("DualVandermonde_hi32", "4096+64_4KB", "`4,096+64` (4 KiB)", 16),
            ("DualVandermonde_sub", "4096+64_4KB", "`4,096+64` (4 KiB)", 8),
            ("DualVandermonde_sub", "4096+64_4KB", "`4,096+64` (4 KiB)", 16),
        ]
        for sp, shp, lbl, ec in nw5_specs:
            k1 = ("NW-5/Track3B", sp, shp, "AVX512_GFNI", 1, "decode_prepared", ec, 0)
            k8 = ("NW-5/Track3B", sp, shp, "AVX512_GFNI", 8, "decode_prepared", ec, 0)
            k5 = ("NW-5/Track3B", sp, shp, "AVX512", 1, "decode_prepared", ec, 0)
            k2 = ("NW-5/Track3B", sp, shp, "AVX2", 1, "decode_prepared", ec, 0)
            lines.append(
                f"| `{sp}` | {lbl} | {ec} | {nw_gbs_ms(k1, True)} | {nw_gbs_ms(k8, True)} | {nw_gbs(k5)} | {nw_gbs(k2)} | {nw_ws(k1)} / {nw_ws(k8)} |"
            )
        lines.append("")

        # Transposed Product-Tree U^T (PhiLCH32 & Shard-EC, 65,537+1,000, 4 KiB)
        lines.append("#### Transposed Product-Tree `U^T` (`65,537+1,000`, `4 KiB`, Goodput GB/s)")
        lines.append("")
        lines.append("| Subpath | Op / Faults | `1T` `AVX-512+GFNI` | `8T` `AVX-512+GFNI` | `1T` `AVX-512` | `1T` `AVX2` | `1T / 8T` WS |")
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | ---: |")
        for ec in (512, 1000):
            k1 = ("NW-6", "lch32_UT_Tree", "65537+1000_4KB", "AVX512_GFNI", 1, "decode_oneshot", ec, 0)
            k8 = ("NW-6", "lch32_UT_Tree", "65537+1000_4KB", "AVX512_GFNI", 8, "decode_oneshot", ec, 0)
            k5 = ("NW-6", "lch32_UT_Tree", "65537+1000_4KB", "AVX512", 1, "decode_oneshot", ec, 0)
            k2 = ("NW-6", "lch32_UT_Tree", "65537+1000_4KB", "AVX2", 1, "decode_oneshot", ec, 0)
            lines.append(
                f"| `lch32_UT_Tree` | `decode_oneshot` (`e={ec}`) | {nw_gbs_ms(k1, True)} | {nw_gbs_ms(k8, True)} | {nw_gbs(k5)} | {nw_gbs(k2)} | {nw_ws(k1)} / {nw_ws(k8)} |"
            )
        for ec, tag in ((64, "`e=64`"), (256, "`e=256`"), (500, "`e=500` (`R/2`)")):
            kl1 = ("NW-6", "shard_ec_UT_Tree", "65537+1000_4KB", "AVX512_GFNI", 1, "locate", ec, 0)
            kc1 = ("NW-6", "shard_ec_UT_Tree", "65537+1000_4KB", "AVX512_GFNI", 1, "correct", ec, 0)
            kl8 = ("NW-6", "shard_ec_UT_Tree", "65537+1000_4KB", "AVX512_GFNI", 8, "locate", ec, 0)
            kc8 = ("NW-6", "shard_ec_UT_Tree", "65537+1000_4KB", "AVX512_GFNI", 8, "correct", ec, 0)
            p1 = f"**{float(nw_lut[kl1]['throughput_gbs']):.2f} / {float(nw_lut[kc1]['throughput_gbs']):.2f}**" if kl1 in nw_lut and kc1 in nw_lut else "—"
            p8 = f"**{float(nw_lut[kl8]['throughput_gbs']):.2f} / {float(nw_lut[kc8]['throughput_gbs']):.2f}**" if kl8 in nw_lut and kc8 in nw_lut else "—"
            lines.append(
                f"| `shard_ec_UT_Tree` | `locate / correct` ({tag}) | {p1} | {p8} | — | — | {nw_ws(kc1)} / {nw_ws(kc8)} |"
            )
        lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


# =============================================================================
# Chart 12: RS(10+6) Shootout vs 512-Bit Intel ISA-L (`cheetah_10plus6_vs_isal.png`)
# =============================================================================

def plot_10plus6_vs_isal(shootout_csv: Path, out_path: Path) -> None:
    setup_rcparams()
    with shootout_csv.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"Empty shootout CSV: {shootout_csv}")

    sizes = [
        (32768, "32 KiB"),
        (65536, "64 KiB"),
        (262144, "256 KiB"),
        (1048576, "1 MiB"),
        (4194304, "4 MiB"),
    ]
    panels = [
        ("warm", "1", "A. Warm Cache — Single Core (1T)"),
        ("warm", "8", "B. Warm Cache — 8 Cores (8T)"),
        ("cold", "1", "C. Cold DRAM — Single Core (1T)"),
        ("cold", "8", "D. Cold DRAM — 8 Cores (8T)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.5), dpi=180)
    fig.patch.set_facecolor("#FFFFFF")
    fig.suptitle(
        "Cheetah vs 512-Bit Intel ISA-L — RS(10+6) Shootout (AMD 9980X, AVX-512+GFNI)",
        fontsize=15.5,
        fontweight="bold",
        color="#0F172A",
        y=0.968,
    )

    w = 0.19
    xs = np.arange(len(sizes))
    c_ch_enc = "#D55E00"
    c_is_enc = "#8B5CF6"
    c_ch_dec = "#0072B2"
    c_is_dec = "#8E9AAF"

    legend_handles = None
    for ax, (cm, th, title) in zip(axes.flat, panels):
        sub = [r for r in rows if r.get("cache_mode") == cm and r.get("threads") == th]
        ch_enc_vals, is_enc_vals, ch_dec_vals, is_dec_vals = [], [], [], []
        for sb, _ in sizes:
            sb_s = str(sb)
            ce = max(
                (
                    float(r["goodput_gbs"])
                    for r in sub
                    if r.get("shard_bytes") == sb_s
                    and r.get("codec") == "cheetah_direct"
                    and r.get("isa_tier") == "AVX512_GFNI"
                    and r.get("op") == "encode"
                ),
                default=0.0,
            )
            ie = max(
                (
                    float(r["goodput_gbs"])
                    for r in sub
                    if r.get("shard_bytes") == sb_s
                    and str(r.get("codec", "")).startswith("isal_")
                    and r.get("isa_tier") == "AVX512_GFNI"
                    and r.get("op") == "encode"
                ),
                default=0.0,
            )
            cd = max(
                (
                    float(r["goodput_gbs"])
                    for r in sub
                    if r.get("shard_bytes") == sb_s
                    and r.get("codec") == "cheetah_direct"
                    and r.get("isa_tier") == "AVX512_GFNI"
                    and r.get("op") == "decode_6loss"
                ),
                default=0.0,
            )
            id_v = max(
                (
                    float(r["goodput_gbs"])
                    for r in sub
                    if r.get("shard_bytes") == sb_s
                    and str(r.get("codec", "")).startswith("isal_")
                    and r.get("isa_tier") == "AVX512_GFNI"
                    and r.get("op") == "decode_6loss"
                ),
                default=0.0,
            )
            ch_enc_vals.append(ce)
            is_enc_vals.append(ie)
            ch_dec_vals.append(cd)
            is_dec_vals.append(id_v)

        b1 = ax.bar(xs - 1.5 * w, ch_enc_vals, width=w, color=c_ch_enc, edgecolor="#475569", linewidth=0.55, label="Cheetah DIRECT — Encode", zorder=3)
        b2 = ax.bar(xs - 0.5 * w, is_enc_vals, width=w, color=c_is_enc, edgecolor="#475569", linewidth=0.55, label="Intel ISA-L 512b — Encode (best)", zorder=3)
        b3 = ax.bar(xs + 0.5 * w, ch_dec_vals, width=w, color=c_ch_dec, edgecolor="#475569", linewidth=0.55, label="Cheetah DIRECT — 6-Loss Decode", zorder=3)
        b4 = ax.bar(xs + 1.5 * w, is_dec_vals, width=w, color=c_is_dec, edgecolor="#475569", linewidth=0.55, label="Intel ISA-L 512b — 6-Loss Decode (best)", zorder=3)
        if legend_handles is None:
            legend_handles = [b1, b2, b3, b4]

        ymax = max([1.0, *ch_enc_vals, *is_enc_vals, *ch_dec_vals, *is_dec_vals])
        ax.set_ylim(0.0, ymax * 1.22)
        ax.set_title(title, fontsize=12.0, fontweight="bold", color="#0F172A", pad=9)
        ax.set_ylabel("Goodput (GB/s)", fontsize=10.5, fontweight="bold", color="#1E293B")
        ax.set_xticks(xs)
        ax.set_xticklabels([lbl for _, lbl in sizes], fontsize=9.8, color="#1E293B")
        ax.grid(axis="y", color="#E2E8F0", linewidth=0.7, zorder=0)
        ax.grid(axis="x", visible=False)

        for xi, (ce, ie, cd, id_v) in enumerate(zip(ch_enc_vals, is_enc_vals, ch_dec_vals, is_dec_vals)):
            if ie > 0.0 and ce > 0.0:
                re_v = ce / ie
                col_e = "#991B1B" if re_v >= 1.0 else "#6D28D9"
                ax.text(
                    xi - 1.0 * w,
                    max(ce, ie) + ymax * 0.025,
                    f"{re_v:.2f}x",
                    ha="center",
                    va="bottom",
                    fontsize=8.8,
                    fontweight="bold",
                    color=col_e,
                )
            if id_v > 0.0 and cd > 0.0:
                rd_v = cd / id_v
                col_d = "#075985" if rd_v >= 1.0 else "#6D28D9"
                ax.text(
                    xi + 1.0 * w,
                    max(cd, id_v) + ymax * 0.025,
                    f"{rd_v:.2f}x",
                    ha="center",
                    va="bottom",
                    fontsize=8.8,
                    fontweight="bold",
                    color=col_d,
                )

    if legend_handles:
        fig.legend(
            handles=legend_handles,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.922),
            ncol=4,
            frameon=True,
            facecolor="#F8FAFC",
            edgecolor="#CBD5E1",
            fontsize=9.6,
        )

    fig.text(
        0.5,
        0.018,
        "Verified goodput (K*S/t, GB/s) on idle pinned AMD Threadripper 9980X. ISA-L baseline is max(unchunked, best-chunked) with 512-bit AVX-512+GFNI dispatch verified.\n"
        "Labels above each bar pair show Cheetah DIRECT speedup vs best ISA-L (left: Encode, right: 6-Loss Decode). Source: results/cheetah_10plus6_shootout_9980x.csv.",
        ha="center",
        va="bottom",
        fontsize=8.8,
        color="#475569",
    )
    fig.subplots_adjust(left=0.06, right=0.98, top=0.845, bottom=0.095, wspace=0.14, hspace=0.27)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


# =============================================================================
# Chart 13: Incremental Parity Updates & Arbitrary Shard Sizes (`cheetah_v11_update_odd_s.png`)
# =============================================================================

def plot_v11_update_odd_s(v11_csv: Path, out_path: Path) -> None:
    setup_rcparams()
    with v11_csv.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"Empty v11 CSV: {v11_csv}")

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(16.0, 6.4), dpi=180)
    fig.patch.set_facecolor("#FFFFFF")
    fig.suptitle(
        "Cheetah Capabilities — Incremental Parity Updates & Arbitrary Shard Sizes (AMD 9980X)",
        fontsize=15.0,
        fontweight="bold",
        color="#0F172A",
        y=0.962,
    )

    # Panel A: Incremental Parity Updates vs Full Encode (0 B Workspace)
    upd_shapes = [
        ("16+4_64KB", "16+4\n64 KiB (1T)"),
        ("10+6_1MB_8T", "10+6\n1 MiB (8T)"),
        ("32+32_923B", "32+32\n923 B (1T)"),
        ("300+40_4KB", "300+40\n4 KiB (1T)"),
        ("1000+64_4KB", "1000+64\n4 KiB (1T)"),
    ]
    upd_rows = [r for r in rows if r.get("suite") == "update_parity"]
    enc_lookup = {
        r["shape"]: float(r["throughput_gbs"])
        for r in rows
        if r.get("op") == "encode"
    }

    def get_upd(shp: str, op_name: str, u_str: str) -> Tuple[float, float]:
        for r in upd_rows:
            if r.get("shape") == shp and r.get("op") == op_name and r.get("U") == u_str:
                return float(r["throughput_gbs"]), float(r["speedup_vs_encode"])
        return 0.0, 1.0

    xa = np.arange(len(upd_shapes))
    wa = 0.155
    base_vals, u4_vals, u2_vals, u1_vals, ud_vals, ud_sp = [], [], [], [], [], []
    for shp, _ in upd_shapes:
        d_tp, d_sp = get_upd(shp, "update_parity_delta", "1")
        u1_tp, _ = get_upd(shp, "update_parity", "1")
        u2_tp, _ = get_upd(shp, "update_parity_batch", "2")
        u4_tp, _ = get_upd(shp, "update_parity_batch", "4")
        b_tp = enc_lookup.get(shp, (d_tp / d_sp) if d_sp > 0.0 else 0.0)
        base_vals.append(b_tp)
        u4_vals.append(u4_tp)
        u2_vals.append(u2_tp)
        u1_vals.append(u1_tp)
        ud_vals.append(d_tp)
        ud_sp.append((d_tp / b_tp) if b_tp > 0.0 else d_sp)

    ax_a.bar(xa - 2.0 * wa, base_vals, width=wa, color="#7F8C9A", edgecolor="#475569", linewidth=0.55, label="Full Re-Encode (baseline)", zorder=3)
    ax_a.bar(xa - 1.0 * wa, u4_vals, width=wa, color="#2997E8", edgecolor="#475569", linewidth=0.55, label="update_parity_batch (U=4, 0 B ws)", zorder=3)
    ax_a.bar(xa + 0.0 * wa, u2_vals, width=wa, color="#0072B2", edgecolor="#475569", linewidth=0.55, label="update_parity_batch (U=2, 0 B ws)", zorder=3)
    ax_a.bar(xa + 1.0 * wa, u1_vals, width=wa, color="#E69F00", edgecolor="#475569", linewidth=0.55, label="update_parity (old+new, 0 B ws)", zorder=3)
    ax_a.bar(xa + 2.0 * wa, ud_vals, width=wa, color="#D55E00", edgecolor="#475569", linewidth=0.55, label="update_parity_delta (U=1, 0 B ws)", zorder=3)

    ax_a.set_yscale("log")
    ax_a.set_ylim(10.0, 12500.0)
    ax_a.set_yticks([10, 30, 100, 300, 1000, 3000])
    ax_a.get_yaxis().set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,d}"))
    ax_a.set_title("A. Incremental Parity Updates vs Full Encode (0 B Workspace)", fontsize=11.8, fontweight="bold", color="#0F172A", pad=9)
    ax_a.set_ylabel("Effective Stripe Goodput (GB/s, log scale)", fontsize=10.5, fontweight="bold", color="#1E293B")
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels([lbl for _, lbl in upd_shapes], fontsize=9.5, color="#1E293B")
    ax_a.grid(axis="y", color="#E2E8F0", linewidth=0.7, zorder=0)
    ax_a.grid(axis="x", visible=False)
    ax_a.legend(loc="upper left", ncol=2, fontsize=8.3, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

    for xi, (bv, dv, sp) in enumerate(zip(base_vals, ud_vals, ud_sp)):
        if bv > 0.0:
            ax_a.text(xi - 2.0 * wa, bv * 1.09, f"{bv:.0f}", ha="center", va="bottom", fontsize=8.5, color="#1E293B")
        if dv > 0.0:
            ax_a.text(
                xi + 1.55 * wa,
                dv * 1.13,
                f"{sp:.1f}x\n({dv:.0f})",
                ha="center",
                va="bottom",
                fontsize=8.6,
                fontweight="bold",
                color="#991B1B",
            )

    # Panel B: Zero-Padding Arbitrary Sizes (32+32 Solana Agave, 1T GF256_LCH)
    agave_specs = [
        ("32+32_923B", "923 B\n(odd)", True),
        ("32+32_960B", "960 B\n(pad64)", False),
        ("32+32_987B", "987 B\n(odd)", True),
        ("32+32_1024B", "1,024 B\n(pad64)", False),
        ("32+32_1228B", "1,228 B\n(unpadded)", True),
        ("32+32_1280B", "1,280 B\n(pad64)", False),
    ]
    agave_lut = {
        (r["shape"], r["op"]): float(r["throughput_gbs"])
        for r in rows
        if r.get("suite") in ("agave_odd_s", "agave_padded64")
    }
    xb = np.arange(len(agave_specs))
    wb = 0.19
    enc_b = [agave_lut.get((shp, "encode"), 0.0) for shp, _, _ in agave_specs]
    dec_b = [agave_lut.get((shp, "decode_burst"), 0.0) for shp, _, _ in agave_specs]
    ver_b = [agave_lut.get((shp, "verify_clean"), 0.0) for shp, _, _ in agave_specs]
    cor_b = [agave_lut.get((shp, "correct_1e"), 0.0) for shp, _, _ in agave_specs]

    for xi, (_, _, shaded) in enumerate(agave_specs):
        if shaded:
            ax_b.axvspan(xi - 0.46, xi + 0.46, color="#FBF6E8", zorder=0)

    ax_b.bar(xb - 1.5 * wb, enc_b, width=wb, color="#D55E00", edgecolor="#475569", linewidth=0.55, label="Encode", zorder=3)
    ax_b.bar(xb - 0.5 * wb, dec_b, width=wb, color="#0072B2", edgecolor="#475569", linewidth=0.55, label="Decode (Burst)", zorder=3)
    ax_b.bar(xb + 0.5 * wb, ver_b, width=wb, color="#009E73", edgecolor="#475569", linewidth=0.55, label="Verify (Clean)", zorder=3)
    ax_b.bar(xb + 1.5 * wb, cor_b, width=wb, color="#E69F00", edgecolor="#475569", linewidth=0.55, label="Correct (1e)", zorder=3)

    ymax_b = max([1.0, *enc_b, *dec_b, *ver_b, *cor_b])
    ax_b.set_ylim(0.0, ymax_b * 1.24)
    ax_b.set_xlim(-0.55, len(agave_specs) - 0.45)
    ax_b.set_title("B. Zero-Padding Arbitrary Sizes (32+32 Solana Agave, 1T GF256_LCH)", fontsize=11.8, fontweight="bold", color="#0F172A", pad=9)
    ax_b.set_ylabel("Goodput (GB/s)", fontsize=10.5, fontweight="bold", color="#1E293B")
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([lbl for _, lbl, _ in agave_specs], fontsize=9.3, color="#1E293B")
    ax_b.grid(axis="y", color="#E2E8F0", linewidth=0.7, zorder=1)
    ax_b.grid(axis="x", visible=False)
    ax_b.legend(loc="upper left", ncol=2, fontsize=8.8, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

    for xi, (ev, cv) in enumerate(zip(enc_b, cor_b)):
        if ev > 0.0:
            ax_b.text(xi - 1.5 * wb, ev + ymax_b * 0.018, f"{ev:.1f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#991B1B")
        if cv > 0.0:
            ax_b.text(xi + 1.5 * wb, cv + ymax_b * 0.018, f"{cv:.1f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#92400E")

    fig.text(
        0.5,
        0.022,
        "Panel A: Effective stripe goodput (K*S/t) for 1..4 shard updates vs full encode (0 B caller workspace; annotations show delta speedup & GB/s).\n"
        "Panel B: Native 1-byte granularity on Solana Agave 32+32 odd/unpadded shard sizes (shaded) vs 64B-padded baselines — 0 wire padding bytes. Source: results/cheetah_v11_odd_s_update.csv.",
        ha="center",
        va="bottom",
        fontsize=8.6,
        color="#475569",
    )
    fig.subplots_adjust(left=0.06, right=0.985, top=0.84, bottom=0.165, wspace=0.14)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


# =============================================================================
# Built-in Self-Test (Synthetic Smoke Check — Writes Only to Temp Dir)
# =============================================================================

def run_self_test() -> None:
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        csv_p = tdir / "mock.csv"
        fieldnames = [
            "suite", "workload_label", "N", "K", "M", "rate", "shard_bytes",
            "working_set_bytes", "cache_tier", "cache_mode", "buffer_rotations",
            "threads_mode", "num_threads", "codec_id", "codec_label", "isa_class",
            "engine_detail", "encode_goodput_gbs", "encode_wire_gbs",
            "decode_goodput_gbs", "decode_wire_gbs", "encode_median_ns",
            "encode_p10_ns", "encode_p90_ns", "decode_median_ns",
            "decode_p10_ns", "decode_p90_ns", "decode_random_goodput_gbs",
            "verified_all_5_patterns",
        ]
        mock_rows: List[Dict[str, Any]] = []
        for s in (4096, 65536):
            for n in (16, 64, 256, 512, 4096, 16384, 32768, 65536):
                k = round(n * 0.75)
                for tm, nt in (("1T", 1), ("MT", 64)):
                    for cid, mult in (
                        ("cheetah_auto", 1.0),
                        ("cheetah_tower", 1.0),
                        ("leopard2_avx512", 0.8),
                        ("leopard2_gfni", 0.65),
                        ("leopard2_avx2", 0.45),
                        ("leopard_v1", 0.35),
                        ("isal_gfni", 0.5),
                    ):
                        if cid == "isal_gfni" and n > 256:
                            continue
                        if cid == "cheetah_tower" and n <= 256:
                            continue
                        base = (40.0 if tm == "1T" else 180.0) / math.log2(n) * mult
                        mock_rows.append({
                            "suite": "scaling_a", "workload_label": f"{k}+{n-k}",
                            "N": n, "K": k, "M": n - k, "rate": k / n, "shard_bytes": s,
                            "working_set_bytes": n * s, "cache_tier": "DRAM" if n * s > 256 * 1024 * 1024 else "L3-Agg",
                            "cache_mode": "warm", "buffer_rotations": 1, "threads_mode": tm,
                            "num_threads": nt, "codec_id": cid, "codec_label": cid,
                            "isa_class": "AVX2+GFNI", "engine_detail": "Regime2B_TowerLCH",
                            "encode_goodput_gbs": base, "encode_wire_gbs": base / 0.75,
                            "decode_goodput_gbs": base * 0.55, "decode_wire_gbs": base * 0.55 / 0.75,
                            "encode_median_ns": 1000.0, "encode_p10_ns": 950.0, "encode_p90_ns": 1050.0,
                            "decode_median_ns": 1800.0, "decode_p10_ns": 1750.0, "decode_p90_ns": 1850.0,
                            "decode_random_goodput_gbs": base * 0.5, "verified_all_5_patterns": 1,
                        })
        for suite, tm, cm, wls in [
            ("packet_fec", "1T", "warm", [("10+4 (1.4KB)", 14, 10, 1408), ("64+16 (4KB)", 80, 64, 4096)]),
            ("object_storage", "MT", "cold", [("16+4 (64KB)", 20, 16, 65536), ("1024+256 (64KB)", 1280, 1024, 65536)]),
            ("archival_dram", "MT", "warm", [("24480+8160 (2GB)", 32640, 24480, 65536), ("49152+16384 (4GB)", 65536, 49152, 65536)]),
        ]:
            for wl, n, k, s in wls:
                for cid, mult in (("cheetah_auto", 1.0), ("leopard2_avx512", 0.75), ("leopard2_gfni", 0.6), ("leopard2_avx2", 0.4), ("leopard_v1", 0.3)):
                    mock_rows.append({
                        "suite": suite, "workload_label": wl, "N": n, "K": k, "M": n - k,
                        "rate": k / n, "shard_bytes": s, "working_set_bytes": n * s,
                        "cache_tier": "DRAM", "cache_mode": cm, "buffer_rotations": 1,
                        "threads_mode": tm, "num_threads": 1 if tm == "1T" else 64,
                        "codec_id": cid, "codec_label": cid, "isa_class": "AVX2+GFNI",
                        "engine_detail": "AUTO", "encode_goodput_gbs": 50.0 * mult,
                        "encode_wire_gbs": 66.0 * mult, "decode_goodput_gbs": 30.0 * mult,
                        "decode_wire_gbs": 40.0 * mult, "encode_median_ns": 1000.0,
                        "encode_p10_ns": 950.0, "encode_p90_ns": 1050.0,
                        "decode_median_ns": 1500.0, "decode_p10_ns": 1450.0,
                        "decode_p90_ns": 1550.0, "decode_random_goodput_gbs": 28.0 * mult,
                        "verified_all_5_patterns": 1,
                    })
        with csv_p.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(mock_rows)

        loaded = load_csv_rows(csv_p)

        # Synthetic full-range 16..16.7M & non-GFNI CSV round-trip + unverified rejection checks
        fr_fields = [
            "group", "label", "N", "K", "R", "rate", "shard_bytes", "stripe_mib",
            "req_threads", "resolved_threads", "engine", "engine_detail", "isa",
            "workspace_mib", "enc_gbs", "dec_burst_gbs", "dec_random_gbs", "dec_4loss_gbs",
            "dec_extra_loss_cnt", "dec_extra_loss_gbs", "verified",
        ]
        fr_raw: List[Dict[str, Any]] = []
        for req_t, scale in ((1, 1.0), (64, 10.0)):
            for p in range(4, 25):
                n = 1 << p
                k = (n * 3) // 4
                r = n - k
                sb = 65536 if p <= 14 else (4096 if p <= 20 else (1024 if p <= 22 else (512 if p == 23 else 256)))
                eng = "Regime0DirectGF256" if p == 4 else ("Regime1_LCH_GF256" if p <= 8 else ("Regime2B_TowerLCH_GF65536" if p <= 16 else "Regime2B_PhiLCH32_GF2p32"))
                base = max(1.2, (50.0 if req_t == 1 else 260.0) / (p - 1.5))
                fr_raw.append({
                    "group": "sweep_r75", "label": f"N=2^{p}", "N": n, "K": k, "R": r,
                    "rate": 0.75, "shard_bytes": sb, "stripe_mib": n * sb / 1048576.0,
                    "req_threads": req_t, "resolved_threads": req_t, "engine": "AUTO",
                    "engine_detail": eng, "isa": "AVX2_GFNI", "workspace_mib": 16.0 * scale,
                    "enc_gbs": base, "dec_burst_gbs": base * 0.92, "dec_random_gbs": base * 0.45,
                    "dec_4loss_gbs": base * 1.6, "dec_extra_loss_cnt": 0, "dec_extra_loss_gbs": 0.0,
                    "verified": 1,
                })
        fr_csv = tdir / "mock_full_range.csv"
        with fr_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fr_fields)
            w.writeheader()
            w.writerows(fr_raw)
        fr_rows = load_full_range_csv(fr_csv)

        ng_csv = tdir / "mock_nogfni.csv"
        ng_raw = [dict(fr_raw[0], group="nogfni_avx2", label="12+4 (64KB)", isa="AVX2", resolved_threads=1),
                  dict(fr_raw[21], group="nogfni_avx2", label="12+4 (64KB)", isa="AVX2", resolved_threads=1)]
        with ng_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fr_fields)
            w.writeheader()
            w.writerows(ng_raw)
        ng_rows = load_full_range_csv(ng_csv)

        sec_fields = [
            "shape", "K", "R", "N", "shard_bytes", "engine", "isa", "threads",
            "op", "e_cnt", "s_cnt", "median_ms", "throughput_gbs", "ratio_vs_encode",
            "verify_ws_bytes", "correct_ws_bytes",
        ]
        sec_raw: List[Dict[str, Any]] = []
        for shp, k, r, sb, eng, bige in (
            ("10+4_1M", 10, 4, 1048576, "DIRECT", 0),
            ("60+4_64K", 60, 4, 65536, "DIRECT", 0),
            ("192+64_64K", 192, 64, 65536, "GF8_LCH", 20),
            ("200+50_64K", 200, 50, 65536, "GF8_LCH", 16),
            ("12288+4096_4K", 12288, 4096, 4096, "PHILCH16", 100),
            ("43690+21846_4K", 43690, 21846, 4096, "TOWER_LCH", 100),
            ("98304+32768_4K", 98304, 32768, 4096, "PHILCH32", 100),
            ("524288+524288_4K", 524288, 524288, 4096, "TOWER_LCH", 100),
            ("4194248+56_4K", 4194248, 56, 4096, "TOWER_LCH", 16),
            ("16777152+64_4K", 16777152, 64, 4096, "TOWER_LCH", 16),
        ):
            for thr, base in ((1, 10.0), (64, 100.0)):
                mix_e = 1 if r == 4 else 3
                for op, mult, ec, sc in (
                    ("encode", 1.0, 0, 0), ("verify_clean", 1.1, 0, 0),
                    ("correct_0e", 1.05, 0, 0), ("locate_1e", 0.5, 1, 0),
                    ("correct_1e", 0.45, 1, 0), ("correct_mix", 0.4, mix_e, 2),
                ):
                    sec_raw.append({
                        "shape": shp, "K": k, "R": r, "N": k + r, "shard_bytes": sb,
                        "engine": eng, "isa": "AVX2_GFNI", "threads": thr, "op": op,
                        "e_cnt": ec, "s_cnt": sc, "median_ms": 1.0 / mult,
                        "throughput_gbs": base * mult, "ratio_vs_encode": 1.0 / mult,
                        "verify_ws_bytes": 0 if eng == "DIRECT" else 4096,
                        "correct_ws_bytes": 65536,
                    })
                if r > 4:
                    sec_raw.append({
                        "shape": shp, "K": k, "R": r, "N": k + r, "shard_bytes": sb,
                        "engine": eng, "isa": "AVX2_GFNI", "threads": thr, "op": "correct_4e",
                        "e_cnt": 4, "s_cnt": 0, "median_ms": 2.2,
                        "throughput_gbs": base / 2.2, "ratio_vs_encode": 2.2,
                        "verify_ws_bytes": 4096, "correct_ws_bytes": 65536,
                    })
                if bige > 0:
                    sec_raw.append({
                        "shape": shp, "K": k, "R": r, "N": k + r, "shard_bytes": sb,
                        "engine": eng, "isa": "AVX2_GFNI", "threads": thr, "op": "correct_bige",
                        "e_cnt": bige, "s_cnt": 0, "median_ms": 3.0,
                        "throughput_gbs": base / 3.0, "ratio_vs_encode": 3.0,
                        "verify_ws_bytes": 4096, "correct_ws_bytes": 65536,
                    })
        # Verify retired engine rows & legacy parenthetical descriptors are stripped cleanly
        sec_raw.append({
            "shape": "100+20_4K", "K": 100, "R": 20, "N": 120, "shard_bytes": 4096,
            "engine": "RETIRED_ENGINE", "isa": "AVX2_GFNI", "threads": 64, "op": "encode",
            "e_cnt": 0, "s_cnt": 0, "median_ms": 1.0,
            "throughput_gbs": 10.0, "ratio_vs_encode": 1.0,
            "verify_ws_bytes": 0, "correct_ws_bytes": 0,
        })
        sec_csv = tdir / "mock_shard_ec.csv"
        with sec_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=sec_fields)
            w.writeheader()
            w.writerows(sec_raw)
        sec_rows = load_shard_ec_csv(sec_csv)
        assert all(r["engine"] != "RETIRED_ENGINE" for r in sec_rows), "load_shard_ec_csv failed to filter retired engine!"
        assert {"PHILCH16", "PHILCH32", "TOWER_LCH"}.issubset({r["engine"] for r in sec_rows}), "CHEETAH_2.0 uppercase engines dropped!"
        assert fmt_binary_units("24672+8224 (2GB LegacyTag)") == "24672+8224 (2 GiB)"
        assert fmt_binary_units("24672+8224 (2GB warm)") == "24672+8224 (2 GiB warm)"
        assert fmt_binary_units("24672+8224 (2GB cold)") == "24672+8224 (2 GiB cold)"
        assert fmt_binary_units("16448+16448 (2GB 50%)") == "16448+16448 (2 GiB 50%)"
        assert not _is_auto_direct(1024, 1024, 0) and _is_auto_tower_lch(1024, 1024, 0)
        assert _is_auto_direct(64, 64, 0) and not _is_auto_tower_lch(64, 64, 0)

        # Verify loaders strictly require verified == 1 (reject 0, -1, 2)
        for bad_val in (0, -1, 2):
            bad_cmp = tdir / f"bad_cmp_{bad_val}.csv"
            with bad_cmp.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fieldnames)
                w.writeheader()
                w.writerow(dict(mock_rows[0], verified_all_5_patterns=bad_val))
            try:
                load_csv_rows(bad_cmp)
                raise AssertionError(f"load_csv_rows accepted verified_all_5_patterns={bad_val}!")
            except ValueError:
                pass
            bad_fr = tdir / f"bad_fr_{bad_val}.csv"
            with bad_fr.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fr_fields)
                w.writeheader()
                w.writerow(dict(fr_raw[0], verified=bad_val))
            try:
                load_full_range_csv(bad_fr)
                raise AssertionError(f"load_full_range_csv accepted verified={bad_val}!")
            except ValueError:
                pass

        plot_full_range_16m(fr_rows, tdir / "full16m.png")
        plot_headline_large_mt_a_enc_dec(loaded, tdir / "h_mt_a.png")
        plot_headline_large_mt_b_random_dec(loaded, tdir / "h_mt_b.png")
        plot_headline_large_1t_a_4k(loaded, tdir / "h_1t_a.png")
        plot_headline_large_1t_b_64k(loaded, tdir / "h_1t_b.png")
        plot_headline_large_workloads_a_storage(loaded, tdir / "h_wl_a.png")
        plot_headline_large_workloads_b_archival(loaded, tdir / "h_wl_b.png")
        plot_small_1t(loaded, tdir / "s_1t.png")
        plot_small_workloads(loaded, tdir / "s_wl.png")
        plot_cheetah_architecture(tdir / "arch.png", rows=loaded, full_rows=fr_rows)
        plot_shard_ec(sec_rows, tdir / "shard_ec.png")

        sh_mock = tdir / "mock_10p6.csv"
        with sh_mock.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["cache_mode", "threads", "shard_bytes", "op", "codec", "isa_tier", "chunk_bytes", "p50_us", "goodput_gbs"])
            w.writeheader()
            for cm in ("warm", "cold"):
                for th in ("1", "8"):
                    for sb in (32768, 65536, 262144, 1048576, 4194304):
                        for op in ("encode", "decode_6loss"):
                            w.writerow({"cache_mode": cm, "threads": th, "shard_bytes": sb, "op": op, "codec": "cheetah_direct", "isa_tier": "AVX512_GFNI", "chunk_bytes": 0, "p50_us": 10.0, "goodput_gbs": 80.0})
                            w.writerow({"cache_mode": cm, "threads": th, "shard_bytes": sb, "op": op, "codec": "isal_gfni", "isa_tier": "AVX512_GFNI", "chunk_bytes": 0, "p50_us": 15.0, "goodput_gbs": 50.0})
        plot_10plus6_vs_isal(sh_mock, tdir / "sh_10p6.png")

        v11_mock = tdir / "mock_v11.csv"
        with v11_mock.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["suite", "shape", "K", "R", "shard_bytes", "engine", "isa", "threads", "op", "U", " throughput_gbs".strip(), "speedup_vs_encode"])
            w.writeheader()
            for shp in ("16+4_64KB", "10+6_1MB_8T", "32+32_923B", "300+40_4KB", "1000+64_4KB"):
                for op, u, tp, sp in (("update_parity_delta", 1, 800.0, 12.0), ("update_parity", 1, 700.0, 10.5), ("update_parity_batch", 2, 420.0, 6.3), ("update_parity_batch", 4, 240.0, 3.6)):
                    w.writerow({"suite": "update_parity", "shape": shp, "K": 16, "R": 4, "shard_bytes": 4096, "engine": "GF256_LCH", "isa": "AVX512_GFNI", "threads": 1, "op": op, "U": u, "throughput_gbs": tp, "speedup_vs_encode": sp})
            for shp, sb, su in (("32+32_923B", 923, "agave_odd_s"), ("32+32_960B", 960, "agave_padded64"), ("32+32_987B", 987, "agave_odd_s"), ("32+32_1024B", 1024, "agave_padded64"), ("32+32_1228B", 1228, "agave_odd_s"), ("32+32_1280B", 1280, "agave_padded64")):
                for op, tp in (("encode", 25.0), ("decode_burst", 22.0), ("verify_clean", 21.0), ("correct_1e", 9.0)):
                    w.writerow({"suite": su, "shape": shp, "K": 32, "R": 32, "shard_bytes": sb, "engine": "GF256_LCH", "isa": "AVX512_GFNI", "threads": 1, "op": op, "U": 0, "throughput_gbs": tp, "speedup_vs_encode": 1.0})
        plot_v11_update_odd_s(v11_mock, tdir / "v11_cap.png")

        generate_markdown_tables(loaded, tdir / "tables.md", full_rows=fr_rows, nogfni_rows=ng_rows, shard_ec_rows=sec_rows)
        for fn in (
            "full16m.png", "h_mt_a.png", "h_mt_b.png", "h_1t_a.png", "h_1t_b.png",
            "h_wl_a.png", "h_wl_b.png", "s_1t.png", "s_wl.png", "arch.png", "shard_ec.png",
            "sh_10p6.png", "v11_cap.png", "tables.md",
        ):
            p = tdir / fn
            assert p.exists() and p.stat().st_size > 1000, f"Missing or tiny output: {p}"
        md_txt = (tdir / "tables.md").read_text(encoding="utf-8")
        assert "Power-of-2 Full-Range Sweep" in md_txt and "Non-GFNI `AVX2`" in md_txt and "Shard-Level Error Detection" in md_txt
        assert "12+4 (64 KiB)" in md_txt and "0 B / 64.0 KiB" in md_txt and "operation latency divided by encode latency" in md_txt
        assert "RETIRED_ENGINE" not in md_txt
        assert "`CHEETAH_2.0`" in md_txt and "ABI" in md_txt, "Generated Markdown missing explicit CHEETAH_2.0 ABI wording!"
        assert "CHEETAH_ENGINE_PHILCH16" in md_txt and "CHEETAH_ENGINE_PHILCH32" in md_txt
        # Also verify non-GFNI-only input renders cleanly in plot_shard_ec
        sec_avx2_only = [dict(r, isa="AVX2") for r in sec_rows]
        plot_shard_ec(sec_avx2_only, tdir / "shard_ec_avx2.png")
        assert (tdir / "shard_ec_avx2.png").stat().st_size > 1000
    print("[self-test] plot_benchmarks.py PASSED (all 13 charts + CSV/verification guards + benchmark_tables.md).")


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Generate Cheetah full-range, Shard-EC, and vs-Leopard benchmark charts and tables.")
    ap.add_argument("--csv", type=Path, default=None, help="Path to vs_actual_leopard.csv")
    ap.add_argument("--full-range-csv", type=Path, default=None, help="Path to full_range_16m.csv (N = 16..16.7M)")
    ap.add_argument("--nogfni-csv", type=Path, default=None, help="Path to stage3_avx2_nogfni.csv")
    ap.add_argument("--shard-ec-csv", type=Path, default=None, help="Path to shard_ec_benchmarks.csv")
    ap.add_argument("--isa-sweep-csv", type=Path, default=None, help="Path to cheetah_isa_sweep.csv")
    ap.add_argument("--highlights-json", type=Path, default=None, help="Path to cheetah_phase3_r2_highlights.json")
    ap.add_argument("--next-wave-json", type=Path, default=None, help="Path to cheetah_next_wave_highlights.json")
    ap.add_argument("--shootout-csv", type=Path, default=None, help="Path to cheetah_10plus6_shootout_9980x.csv")
    ap.add_argument("--v11-csv", type=Path, default=None, help="Path to cheetah_v11_odd_s_update.csv")
    ap.add_argument("--out-charts", type=Path, default=repo_root / "docs" / "charts")
    ap.add_argument("--out-tables", type=Path, default=repo_root / "docs" / "benchmark_tables.md")
    ap.add_argument("--arch-only", action="store_true", help="Only render cheetah_architecture.png")
    ap.add_argument("--full-range-only", action="store_true", help="Only render cheetah_full_range_16m.png")
    ap.add_argument("--shard-ec-only", action="store_true", help="Only render cheetah_shard_ec.png")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic smoke test in temp dir")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return 0

    # Strictly fail if any explicitly supplied optional CSV path does not exist
    if args.full_range_csv is not None and not args.full_range_csv.exists():
        print(f"ERROR: --full-range-csv not found: {args.full_range_csv}", file=sys.stderr)
        return 1
    if args.nogfni_csv is not None and not args.nogfni_csv.exists():
        print(f"ERROR: --nogfni-csv not found: {args.nogfni_csv}", file=sys.stderr)
        return 1
    if args.shard_ec_csv is not None and not args.shard_ec_csv.exists():
        print(f"ERROR: --shard-ec-csv not found: {args.shard_ec_csv}", file=sys.stderr)
        return 1
    if args.isa_sweep_csv is not None and not args.isa_sweep_csv.exists():
        print(f"ERROR: --isa-sweep-csv not found: {args.isa_sweep_csv}", file=sys.stderr)
        return 1
    if args.highlights_json is not None and not args.highlights_json.exists():
        print(f"ERROR: --highlights-json not found: {args.highlights_json}", file=sys.stderr)
        return 1
    if args.next_wave_json is not None and not args.next_wave_json.exists():
        print(f"ERROR: --next-wave-json not found: {args.next_wave_json}", file=sys.stderr)
        return 1
    if args.csv is not None and not args.csv.exists():
        print(f"ERROR: --csv not found: {args.csv}", file=sys.stderr)
        return 1

    full_csv = args.full_range_csv
    if full_csv is None:
        default_full = repo_root / "results" / "full_range_16m.csv"
        if default_full.exists():
            full_csv = default_full
    nogfni_csv = args.nogfni_csv
    if nogfni_csv is None:
        default_ng = repo_root / "results" / "stage3_avx2_nogfni.csv"
        if default_ng.exists():
            nogfni_csv = default_ng
    shard_ec_csv = args.shard_ec_csv
    if shard_ec_csv is None:
        default_sec = repo_root / "results" / "shard_ec_benchmarks.csv"
        if default_sec.exists():
            shard_ec_csv = default_sec
    isa_sweep_csv = args.isa_sweep_csv
    if isa_sweep_csv is None:
        default_isa = repo_root / "results" / "cheetah_isa_sweep.csv"
        if default_isa.exists():
            isa_sweep_csv = default_isa
    highlights_json = args.highlights_json
    if highlights_json is None:
        default_hi = repo_root / "results" / "cheetah_phase3_r2_highlights.json"
        if default_hi.exists():
            highlights_json = default_hi
    next_wave_json = args.next_wave_json
    if next_wave_json is None:
        default_nw = repo_root / "results" / "cheetah_next_wave_highlights.json"
        if default_nw.exists():
            next_wave_json = default_nw

    full_rows = load_full_range_csv(full_csv) if full_csv else None
    nogfni_rows = load_full_range_csv(nogfni_csv) if nogfni_csv else None
    shard_ec_rows = load_shard_ec_csv(shard_ec_csv) if shard_ec_csv else None
    isa_sweep_rows = None
    if isa_sweep_csv:
        with isa_sweep_csv.open("r", newline="", encoding="utf-8") as f:
            isa_sweep_rows = list(csv.DictReader(f))
    highlights_rows = json.loads(highlights_json.read_text(encoding="utf-8")).get("results") if highlights_json else None
    next_wave_rows = json.loads(next_wave_json.read_text(encoding="utf-8")).get("records") if next_wave_json else None

    if args.shard_ec_only:
        if not shard_ec_rows:
            print(f"ERROR: shard-ec CSV not found or empty: {shard_ec_csv}", file=sys.stderr)
            return 1
        plot_shard_ec(shard_ec_rows, args.out_charts / "cheetah_shard_ec.png")
        print(f"Wrote {args.out_charts / 'cheetah_shard_ec.png'}")
        return 0

    if args.full_range_only:
        if not full_rows:
            print(f"ERROR: full-range CSV not found or empty: {full_csv}", file=sys.stderr)
            return 1
        plot_full_range_16m(full_rows, args.out_charts / "cheetah_full_range_16m.png")
        print(f"Wrote {args.out_charts / 'cheetah_full_range_16m.png'}")
        return 0

    if args.arch_only:
        cmp_csv = args.csv
        if cmp_csv is None:
            default_cmp = repo_root / "results" / "vs_actual_leopard.csv"
            if default_cmp.exists():
                cmp_csv = default_cmp
        rows_opt = load_csv_rows(cmp_csv) if cmp_csv else None
        shootout_p = repo_root / "results" / "cheetah_10plus6_shootout_9980x.csv"
        wave3_p = repo_root / "results" / "cheetah_wave3_highlights.csv"
        plot_cheetah_architecture(
            args.out_charts / "cheetah_architecture.png",
            rows=rows_opt,
            full_rows=full_rows,
            shootout_csv=shootout_p if shootout_p.exists() else None,
            wave3_csv=wave3_p if wave3_p.exists() else None,
        )
        print(f"Wrote {args.out_charts / 'cheetah_architecture.png'}")
        return 0

    if not args.csv:
        print("ERROR: --csv is required (or pass --arch-only / --full-range-only / --shard-ec-only / --self-test)", file=sys.stderr)
        return 1

    rows = load_csv_rows(args.csv)
    if not rows:
        print(f"ERROR: CSV file has no data rows: {args.csv}", file=sys.stderr)
        return 1

    chart_cnt = 9
    if full_rows:
        plot_full_range_16m(full_rows, args.out_charts / "cheetah_full_range_16m.png")
        print(f"Wrote {args.out_charts / 'cheetah_full_range_16m.png'}")
        chart_cnt += 1
    if shard_ec_rows:
        plot_shard_ec(shard_ec_rows, args.out_charts / "cheetah_shard_ec.png")
        print(f"Wrote {args.out_charts / 'cheetah_shard_ec.png'}")
        chart_cnt += 1

    shootout_p = args.shootout_csv if args.shootout_csv is not None else (repo_root / "results" / "cheetah_10plus6_shootout_9980x.csv")
    v11_p = args.v11_csv if args.v11_csv is not None else (repo_root / "results" / "cheetah_v11_odd_s_update.csv")
    wave3_p = repo_root / "results" / "cheetah_wave3_highlights.csv"
    if shootout_p.exists():
        plot_10plus6_vs_isal(shootout_p, args.out_charts / "cheetah_10plus6_vs_isal.png")
        print(f"Wrote {args.out_charts / 'cheetah_10plus6_vs_isal.png'}")
        chart_cnt += 1
    if v11_p.exists():
        plot_v11_update_odd_s(v11_p, args.out_charts / "cheetah_v11_update_odd_s.png")
        print(f"Wrote {args.out_charts / 'cheetah_v11_update_odd_s.png'}")
        chart_cnt += 1
    plot_cheetah_architecture(
        args.out_charts / "cheetah_architecture.png",
        rows=rows,
        full_rows=full_rows,
        shootout_csv=shootout_p if shootout_p.exists() else None,
        wave3_csv=wave3_p if wave3_p.exists() else None,
    )
    print(f"Wrote {args.out_charts / 'cheetah_architecture.png'}")
    plot_headline_large_mt_a_enc_dec(rows, args.out_charts / "headline_large_mt_a_enc_dec.png")
    plot_headline_large_mt_b_random_dec(rows, args.out_charts / "headline_large_mt_b_random_dec.png")
    plot_headline_large_1t_a_4k(rows, args.out_charts / "headline_large_1t_a_4k.png")
    plot_headline_large_1t_b_64k(rows, args.out_charts / "headline_large_1t_b_64k.png")
    plot_headline_large_workloads_a_storage(rows, args.out_charts / "headline_large_workloads_a_storage.png")
    plot_headline_large_workloads_b_archival(rows, args.out_charts / "headline_large_workloads_b_archival.png")
    plot_small_1t(rows, args.out_charts / "small_1t_vs_leopard.png")
    plot_small_workloads(rows, args.out_charts / "small_workloads_vs_leopard.png")
    generate_markdown_tables(
        rows,
        args.out_tables,
        full_rows=full_rows,
        nogfni_rows=nogfni_rows,
        shard_ec_rows=shard_ec_rows,
        isa_sweep_rows=isa_sweep_rows,
        highlights_rows=highlights_rows,
        next_wave_rows=next_wave_rows,
    )
    print(f"Generated {chart_cnt} charts in {args.out_charts} and tables in {args.out_tables} from {len(rows)} rows.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
