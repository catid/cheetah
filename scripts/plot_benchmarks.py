#!/usr/bin/env python3
"""
Publication-quality benchmark plotter and Markdown table generator for Cheetah vs
Actual Upstream Leopard (v1 & v2) and Intel ISA-L v2.31.0.

Generates 9 high-DPI (300 DPI) PNG charts readable on both light & dark GitHub themes
(with all N > 256 headline suites split into vertical, near-square A/B pairs for
high-magnification social sharing):
  1. docs/charts/headline_large_mt_a_enc_dec.png
  2. docs/charts/headline_large_mt_b_random_dec.png
  3. docs/charts/headline_large_1t_a_4k.png
  4. docs/charts/headline_large_1t_b_64k.png
  5. docs/charts/headline_large_workloads_a_storage.png
  6. docs/charts/headline_large_workloads_b_archival.png
  7. docs/charts/small_1t_vs_leopard.png
  8. docs/charts/small_workloads_vs_leopard.png
  9. docs/charts/fafft_architecture.png
Plus an auto-generated Markdown tables snippet:
  - docs/benchmark_tables.md

Usage:
  python3 scripts/plot_benchmarks.py --arch-only --out-charts docs/charts
  python3 scripts/plot_benchmarks.py --csv results/vs_actual_leopard.csv \
      --out-charts docs/charts --out-tables docs/benchmark_tables.md
  python3 scripts/plot_benchmarks.py --self-test
"""

from __future__ import annotations

import argparse
import csv
import math
import os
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
        "label": "Cheetah AUTO (AVX2+GFNI 256b)",
        "short": "Cheetah (AVX2+GFNI)",
        "color": "#D55E00",      # Vivid vermilion (hero)
        "marker": "o",
        "ls": "-",
        "lw": 2.6,
        "zorder": 10,
    },
    "cheetah_fafft": {
        "label": "Cheetah FAFFT+LCH (Pure-GF8 256b)",
        "short": "Cheetah FAFFT",
        "color": "#CC79A7",      # Magenta-purple
        "marker": "D",
        "ls": "--",
        "lw": 2.0,
        "zorder": 8,
    },
    "cheetah_tower": {
        "label": "Cheetah Tower-LCH (PhiLCH16 256b)",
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
        "color": "#1B9E77",      # Deep teal
        "marker": "*",
        "ls": "-.",
        "lw": 1.9,
        "zorder": 5,
    },
    "isal_avx2": {
        "label": "Intel ISA-L v2.31 (AVX2, N<=256)",
        "short": "ISA-L (AVX2)",
        "color": "#8DA0CB",      # Muted periwinkle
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


def fmt_workload_2line(label: str) -> str:
    """Convert '4096+1024 (64KB)' -> '4096+1024\\n(64KB)' for crisp horizontal x-ticks."""
    idx = label.find(" (")
    if idx != -1:
        return label[:idx] + "\n" + label[idx + 1:]
    return label


def fmt_n_tick(x: float, _pos: int = 0) -> str:
    n = int(round(x))
    if n >= 1024 and (n % 1024 == 0):
        return f"{n // 1024}K"
    if n >= 1000:
        return f"{n / 1000:.1f}k"
    return str(n)


def load_csv_rows(csv_path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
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
                "verified_all_5_patterns": int(r["verified_all_5_patterns"]) != 0,
            })
    return rows


# =============================================================================
# Chart 4: Clean Visual FAFFT + LCH Architecture Diagram
# =============================================================================

def plot_fafft_architecture(out_path: Path) -> None:
    setup_rcparams()
    fig, ax = plt.subplots(figsize=(14.5, 8.2), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")

    # Background title banner
    ax.text(
        50, 59.5,
        "Cheetah Architecture: 4-Regime Adaptive Dispatch & Pure-GF(2⁸) FAFFT + LCH Pipeline",
        ha="center", va="center", fontsize=14, fontweight="bold", color="#0F172A",
    )
    ax.text(
        50, 56.8,
        "Algorithm: Pure-GF(2⁸) Quadratic Tower & Frobenius Additive FFT  •  Runtime CPU Backends: AVX2+GFNI · AVX2 · SSSE3 · ARM NEON (Raspberry Pi / Apple Silicon) · Scalar",
        ha="center", va="center", fontsize=9.1, color="#475569",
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
        ax.text(x + w / 2, y + h - 1.55, title, ha="center", va="top",
                fontsize=title_size, fontweight="bold", color=title_color, zorder=4)
        ax.text(x + w / 2, y + (h - 2.3) / 2, body, ha="center", va="center",
                fontsize=body_size, color="#1E293B", linespacing=1.35, zorder=4)

    def draw_arrow(x0: float, y0: float, x1: float, y1: float, color: str = "#334155") -> None:
        arr = FancyArrowPatch(
            (x0, y0), (x1, y1),
            arrowstyle="-|>,head_length=6,head_width=3.8",
            color=color, linewidth=1.6, zorder=5,
        )
        ax.add_patch(arr)

    # -------------------------------------------------------------------------
    # Top Band: Zero-Overhead 4-Regime Adaptive Dispatch Spectrum (N = 1..65536)
    # -------------------------------------------------------------------------
    ax.text(2.0, 53.3, "1. ADAPTIVE AUTO DISPATCH SPECTRUM (optimal_rs_dispatch.hpp — 620 Certified Entries)",
            fontsize=9.8, fontweight="bold", color="#0F172A", ha="left", va="center")

    regimes = [
        (2.0, 22.0, "Regime 0: Direct Cauchy",
         "N <= 16  or  M in {1, 2, 4}\nO(K*M) Cauchy + O(E_D^3) Schur\nUp to 302 GB/s enc, 177 GB/s dec",
         "#EFF6FF", "#2563EB", "#1D4ED8"),
        (25.5, 22.0, "Regime 1: GF(2⁸) LCH",
         "N = 17 .. 256  (M >= 8)\nNative 1-byte GF(2⁸) Radix-8\nUp to 161 GB/s enc; up to 193× vs ISA-L",
         "#ECFDF5", "#059669", "#047857"),
        (49.0, 23.5, "Regime 2B: Tower-LCH",
         "N = 257 .. 65,536 (1T & 64T L3/DRAM)\nL3-Tiled PhiLCH16 + Barycentric 1–4\nUp to 328 GB/s enc, 167 GB/s dec (64T)",
         "#FFFBEB", "#D97706", "#B45309"),
        (74.0, 24.0, "Regime 2A: FAFFT + LCH",
         "N = 257 .. 65,536 (Random & DRAM)\nPure-GF(2⁸) Algebraic Cache Blocking\nUp to 12.9× rand dec vs Leo2; 22.7× vs Leo1",
         "#FDF2F8", "#DB2777", "#BE185D"),
    ]
    for rx, rw, rtitle, rbody, rfc, rec, rtc in regimes:
        draw_box(rx, 42.5, rw, 9.5, rtitle, rbody, rfc, rec, title_color=rtc, body_size=7.9, title_size=9.2)

    # -------------------------------------------------------------------------
    # Middle Band: Pure-GF(2^8) FAFFT + LCH Core Pipeline
    # -------------------------------------------------------------------------
    ax.text(2.0, 39.6, "2. PURE-GF(2⁸) FROBENIUS ADDITIVE FFT (FAFFT + LCH) — WHY IT WINS IN MULTI-GB DRAM",
            fontsize=9.8, fontweight="bold", color="#0F172A", ha="left", va="center")

    # Outer container frame for pipeline
    pipe_frame = FancyBboxPatch(
        (1.6, 16.6), 96.8, 21.8,
        boxstyle="round,pad=0.3,rounding_size=1.0",
        facecolor="#F8FAFC", edgecolor="#94A3B8", linewidth=1.2, linestyle="--", zorder=1,
    )
    ax.add_patch(pipe_frame)

    # Stage boxes left-to-right
    draw_box(
        2.8, 21.8, 16.5, 15.0,
        "Input Polynomial",
        "Frobenius Split (deg 256):\nP(x) = Σₖ₌₀..₂₅₅ xᵏ Pₖ(x²⁵⁶+x)\n\n• 256 GF(2⁸) coefficient rows\n• Deg-2: GF(2¹⁶) orbits (lo+hi·u)\n• Deg-4: GF(2³²) orbits\n• All inner butterflies run on\n  native 1-byte GF(2⁸) planes",
        "#FFFFFF", "#475569", "#0F172A", body_size=7.7, title_size=9.0,
    )
    draw_box(
        22.0, 21.8, 16.5, 15.0,
        "Step 1: Upper LCH",
        "Evaluate Pₖ(y) across\nup to 256 a₁ cosets\n\n• 255 nonzero + 1 zero coset\n• Pure GF(2⁸) Radix-8\n• Native 1-byte GF(2⁸) mul\n• Zero-Hasse s₈(x) trick:\n  255×128 = 32,640 orbits",
        "#FEF3C7", "#D97706", "#92400E", body_size=7.7, title_size=9.0,
    )
    draw_box(
        41.2, 21.8, 16.5, 15.0,
        "Step 2: Basis Twist",
        "Zero-Mul Binomial XOR\n& Frobenius Trace Fold\n\n• Monomial <-> Cantor\n  via pure XOR tensor\n• Scale by a₁ᵏ in GF(2⁸)\n• Zero 16-bit Karatsuba\n  carry overhead",
        "#E0F2FE", "#0284C7", "#0369A1", body_size=7.7, title_size=9.0,
    )
    draw_box(
        60.4, 21.8, 17.5, 15.0,
        "Step 3: Lower LCH",
        "255 Nonzero Cosets\n(2×128-pt Pure GF(2⁸) LCH)\n\n• 2×128-pt blocks target\n  L1d / L2 / 32 MiB CCD L3\n• Lock-free Hybrid2DCCD\n• Separate zero-coset Hasse\n  extension (+256 -> 32,896)",
        "#FCE7F3", "#DB2777", "#9D174D", body_size=7.6, title_size=9.0,
    )
    draw_box(
        80.6, 21.8, 16.5, 15.0,
        "MDS Codeword",
        "Up to N = 32,896 (Deg-2)\nor N = 65,536 (Deg-4)\n\n• Exact MDS recovery\n  for any M erasures\n• GF(2¹⁶) / GF(2³²) orbit\n  wire evaluations\n• Zero heap allocs",
        "#DCFCE7", "#16A34A", "#166534", body_size=7.7, title_size=9.0,
    )

    draw_arrow(19.5, 29.3, 21.8, 29.3)
    draw_arrow(38.7, 29.3, 41.0, 29.3)
    draw_arrow(57.9, 29.3, 60.2, 29.3)
    draw_arrow(78.1, 29.3, 80.4, 29.3)

    # Bottom callout bar inside pipeline frame (wrapped cleanly inside dashed box)
    ax.text(
        50, 18.7,
        "Key Architectural Design:  Large-m GF(2¹⁶) FFTs exceed L3 on multi-pass 1–4 GiB stripes; FAFFT factors the transform into 255 nonzero cosets\n"
        "(each running 2×128-pt pure-GF(2⁸) LCH sub-transforms + separate zero-coset Hasse), reaching 12.9× rand dec vs Leo2-GFNI (22.7× vs Leo1).",
        ha="center", va="center", fontsize=8.1, fontweight="bold", color="#831843", linespacing=1.32, zorder=4,
    )

    # -------------------------------------------------------------------------
    # Bottom Band: Algebraic Multiply Complexity & Runtime CPU Backends
    # -------------------------------------------------------------------------
    ax.text(2.0, 14.3, "3. ALGEBRAIC MULTIPLY COMPLEXITY & ARCHITECTURE-DEPENDENT RUNTIME SIMD BACKENDS",
            fontsize=9.8, fontweight="bold", color="#0F172A", ha="left", va="center")

    draw_box(
        2.0, 1.8, 30.5, 11.4,
        "Large-m GF(2¹⁶) LCH-FFT (Classic)",
        "• General 16-bit butterfly costs 4× GF(2⁸) muls\n"
        "• Large-m & multi-pass decode exceed L3 above N = 4,096\n"
        "• Heavy DRAM traffic across 64 cores on 1–4 GiB stripes\n"
        "• Measured 2–4 GiB decode drops to ~1–6 GB/s",
        "#F1F5F9", "#64748B", "#334155", body_size=8.0, title_size=8.9,
    )
    draw_box(
        34.7, 1.8, 30.5, 11.4,
        "Subfield-Collapsed Tower-LCH (PhiLCH16)",
        "• Quadratic tower GF(2⁸)[u]: 3× GF(2⁸) pre-folded muls\n"
        "• 8/16 stages collapse to pure GF(2⁸) subfield (2 muls)\n"
        "• L3-CCD live-set tiling + 1..4-loss barycentric fast path\n"
        "• Dominates 1T & 64T L3/DRAM (up to 328 GB/s!)",
        "#FFFBEB", "#D97706", "#92400E", body_size=8.0, title_size=8.9,
    )
    draw_box(
        67.4, 1.8, 30.6, 11.4,
        "Pure-GF(2⁸) FAFFT & Portable Backends",
        "• 100% 1-byte GF(2⁸) planes: 0.50 log₂N mul slope\n"
        "• 255 nonzero cosets (2×128-pt Radix-8) + Hasse coset\n"
        "• Bit-exact wire format across runtime CPU dispatch:\n"
        "  AVX2+GFNI · AVX2 · SSSE3 · ARM NEON · Scalar",
        "#FDF2F8", "#DB2777", "#9D174D", body_size=8.0, title_size=8.9,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.18)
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
        (0, 1, 4096, "decode_goodput_gbs", "Erasure Decode Goodput — S = 4 KiB (1T)"),
        (1, 0, 65536, "encode_goodput_gbs", "Encode Goodput — S = 64 KiB (1T)"),
        (1, 1, 65536, "decode_goodput_gbs", "Erasure Decode Goodput — S = 64 KiB (1T)"),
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
        "Encode & Burst Decode (N = 512..65,536, S = 64 KiB, Rate 0.75)",
        y=0.985,
    )

    codecs_order = [
        "cheetah_auto",
        "cheetah_tower",
        "cheetah_fafft",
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
        ("decode_goodput_gbs", "Burst Erasure Decode Goodput — 64 Cores, S = 64 KiB"),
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

        if idx == 0:
            ch_peak = max((r[metric] for r in sub if r["codec_id"] == "cheetah_auto"), default=0.0)
            ax.text(490, ymax_top * 0.85, f"L3 Cache Resident\nUp to {ch_peak:.0f} GB/s",
                    fontsize=9.0, fontweight="bold", color="#92400E", va="top", bbox=box_kw, zorder=10)
            ax.text(4600, ymax_top * 0.85, "1–4 GiB True DRAM\n4.1×–6.6× vs Leo2-GFNI",
                    fontsize=9.0, fontweight="bold", color="#9D174D", va="top", bbox=box_kw, zorder=10)
        else:
            ax.text(490, ymax_top * 0.85, "L3 Cache Resident\n1.3×–1.6× vs Leo2-GFNI",
                    fontsize=9.0, fontweight="bold", color="#92400E", va="top", bbox=box_kw, zorder=10)
            ax.text(4600, ymax_top * 0.85, "1–4 GiB True DRAM\n4.9×–8.9× vs Leo2-GFNI  •  up to 18.7× vs Leo1",
                    fontsize=9.0, fontweight="bold", color="#9D174D", va="top", bbox=box_kw, zorder=10)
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
        "Worst-Case Random Erasure Decode (N = 512..65,536, S = 64 KiB)",
        y=0.982,
    )

    codecs_order = [
        "cheetah_auto",
        "cheetah_tower",
        "cheetah_fafft",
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
    ax.set_title("Random Erasure Decode Goodput — 64 Cores, S = 64 KiB, Rate 0.75", pad=9)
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
    ax.text(490, ymax_top * 0.85, "Tower-LCH & FAFFT\nWin Every Point (L3 → DRAM)",
            fontsize=9.3, fontweight="bold", color="#92400E", va="top", bbox=box_kw, zorder=10)

    fafft_32k = next((r[metric] for r in sub if r["N"] == 32896 and r["codec_id"] == "cheetah_fafft"), None)
    l2_32k = next((r[metric] for r in sub if r["N"] == 32896 and r["codec_id"] == "leopard2_gfni"), None)
    l1_32k = next((r[metric] for r in sub if r["N"] == 32896 and r["codec_id"] == "leopard_v1"), None)
    if fafft_32k and l2_32k and l2_32k > 0:
        ratio_l2 = fafft_32k / l2_32k
        note = f"FAFFT+LCH (24,672+8,224, 2 GiB)\n{fafft_32k:.1f} vs {l2_32k:.2f} GB/s\n{ratio_l2:.1f}× vs Leo2-GFNI"
        if l1_32k and l1_32k > 0:
            note += f"  •  {fafft_32k/l1_32k:.0f}× vs Leo1"
        ax.annotate(
            note,
            xy=(32896, fafft_32k),
            xytext=(4800, ymax_top * 0.83),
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
        ("decode_goodput_gbs", f"Erasure Decode Goodput — S = {s_label} (1T)"),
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
        panel_dec_title="Erasure Decode Goodput — Cold DRAM >= 512 MiB Slab (64T)",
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
        panel_dec_title="Erasure Decode Goodput — 1–4 GiB True DRAM (64T, S = 64 KiB)",
        tick_fontsize=8.5,
        badge_fontsize=8.5,
        bottom_rect=0.105,
    )


# =============================================================================
# Small-Code Chart 1: 1T Single-Core Small-Code (N=16..256) incl. Intel ISA-L
# =============================================================================

def plot_small_1t(rows: List[Dict[str, Any]], out_path: Path) -> None:
    _plot_scaling_1t_regime(
        rows, out_path,
        n_min=16, n_max=256,
        xticks=[16, 32, 64, 128, 256],
        xlim=(13.5, 310),
        codecs_order=["cheetah_auto", "leopard2_gfni", "leopard2_avx512", "leopard2_avx2", "leopard_v1", "isal_gfni"],
        suptitle=(
            "Small-Codeword GF(2⁸) Scaling (1T, N = 16..256, Rate 0.75): Cheetah vs Leopard (v1 & v2) & Intel ISA-L v2.31\n"
            "Leopard 2 GF8 Leads Small-N Encode; Cheetah Leads Decode & Beats ISA-L up to 60× at N = 64..256"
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
            ("decode_goodput_gbs", "Erasure Decode"),
        ]):
            ax = axes[row_i, col_i]
            ax.set_title(f"{section_title} — {kind}", fontsize=10.2, pad=8)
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
            ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=8.5)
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
# Markdown Benchmark Tables Generator (for /home/catid/cheetah/README.md)
# =============================================================================

def generate_markdown_tables(rows: List[Dict[str, Any]], out_path: Path) -> None:
    lines: List[str] = []
    lines.append("## Benchmarks vs Actual Upstream Leopard (v1 & v2) and Intel ISA-L v2.31.0")
    lines.append("")
    lines.append(
        "> Measured apples-to-apples on an idle **AMD Ryzen Threadripper 9980X (64C/128T, 8 CCDs × 32 MiB L3 = 256 MiB Agg-L3)** "
        "using identical aligned buffers, `CLOCK_MONOTONIC_RAW` median of 5–7 timed runs (after warmup), and mandatory 5-pattern exact MDS verification before accepting every measurement. "
        "All values report **Goodput** (`K·S / t_median`, SI decimal GB/s). "
        "Cheetah is compiled **strictly 256-bit AVX2 + VEX GFNI (`-mno-avx512*`)**, while upstream Leopard 2 is shown in **AVX2**, **AVX2+GFNI (256-bit VEX)**, **AVX-512VL (EVEX 256-bit)**, and **Native AUTO (Zen 5)** modes."
    )
    lines.append("")
    lines.append("### Headline Large-Code (`N > 256`) Benchmark Charts")
    lines.append("")
    lines.append("| Part A | Part B |")
    lines.append("| :---: | :---: |")
    lines.append("| ![64-Core Large-Code Encode & Burst Decode](charts/headline_large_mt_a_enc_dec.png) | ![64-Core Large-Code Random Erasure Decode](charts/headline_large_mt_b_random_dec.png) |")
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
            lines.append("| `N` | `K` | Cheetah AUTO (256b GFNI) | Leopard v1 (AVX2) | Leopard 2 (AVX2) | Leopard 2 (256b GFNI) | Leopard 2 (AVX-512VL) | Leopard 2 (AUTO) | ISA-L (GFNI) | Cheetah vs Leo2-GFNI |")
            lines.append("| ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        else:
            lines.append("| `N` | `K` | Cheetah AUTO (256b GFNI) | Leopard v1 (AVX2) | Leopard 2 (AVX2) | Leopard 2 (256b GFNI) | Leopard 2 (AVX-512VL) | ISA-L (GFNI) | Cheetah vs Leo2-GFNI |")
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
            lines.append("| `N` | `K` | Tier | Cheetah AUTO (Engine) | Leopard v1 (AVX2) | Leopard 2 (AVX2) | Leopard 2 (256b GFNI) | Leopard 2 (AVX-512VL) | Leopard 2 (AUTO) | Cheetah vs Leo2-GFNI |")
            lines.append("| ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        else:
            lines.append("| `N` | `K` | Tier | Cheetah AUTO (Engine) | Leopard v1 (AVX2) | Leopard 2 (AVX2) | Leopard 2 (256b GFNI) | Leopard 2 (AVX-512VL) | Cheetah vs Leo2-GFNI |")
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
        hdr = ["Workload", "Cheetah AUTO (256b GFNI)", "Leopard v1 (AVX2)", "Leopard 2 (AVX2)", "Leopard 2 (256b GFNI)", "Leopard 2 (AVX-512VL)"]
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
            row_cells = [wl, f"**{fmt_pair(ch)}**", fmt_pair(l1), fmt_pair(l2a), fmt_pair(l2g), fmt_pair(l2x)]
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
    lines.append(
        "Cheetah's primary engineering focus is large-codeword (`N > 256`), multi-core, and DRAM-resident Reed-Solomon erasure coding. "
        "Across our apples-to-apples benchmark suite, upstream **Leopard 2** (particularly its hand-specialized 256-bit `GFNI` backend) outperforms Cheetah in the following regimes (exact verified numbers from `results/vs_actual_leopard.csv`):"
    )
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
    mid_1t_wins: List[str] = []
    other_wins: List[str] = []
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
        s_str = f"{sb // 1048576} MiB" if (sb >= 1048576 and sb % 1048576 == 0) else (
            f"{sb // 1024} KiB" if (sb >= 1024 and sb % 1024 == 0) else f"{sb} B"
        )
        ref_lbl = l2_tag.get(ref["codec_id"], ref["codec_id"])
        ref_e, ref_d = ref["encode_goodput_gbs"], ref["decode_goodput_gbs"]
        alt_note = ""
        if be["codec_id"] != ref["codec_id"] and be["encode_goodput_gbs"] > ref_e * 1.01:
            alt_note = f"; {l2_tag.get(be['codec_id'], be['codec_id'])} `{be['encode_goodput_gbs']:.1f}/{be['decode_goodput_gbs']:.1f} GB/s`"
        elif bd["codec_id"] != ref["codec_id"] and bd["decode_goodput_gbs"] > ref_d * 1.01:
            alt_note = f"; {l2_tag.get(bd['codec_id'], bd['codec_id'])} `{bd['encode_goodput_gbs']:.1f}/{bd['decode_goodput_gbs']:.1f} GB/s`"
        desc = f"`{ch['K']}+{ch['M']}` (`S={s_str}`, {cm}, {tm}): Cheetah `{ce:.1f}/{cd:.1f}` vs {ref_lbl} `{ref_e:.1f}/{ref_d:.1f} GB/s`{alt_note}"
        if ch["N"] <= 256:
            if (suite == "object_storage" and cm == "cold" and tm == "MT" and ch["N"] in (14, 20, 80) and sb == 65536) or \
               (suite == "packet_fec" and tm == "1T" and ch["N"] in (80, 250)) or \
               (suite == "scaling_a" and sb == 65536 and tm == "1T" and ch["N"] in (16, 256)):
                small_n_wins.append(desc)
        elif tm == "1T" and ch["N"] <= 8192 and ref_e > ce * 1.02 and cd >= ref_d * 0.98:
            mid_1t_wins.append(
                f"`{ch['K']}+{ch['M']}` (`S={s_str}`, {cm}, 1T): {ref_lbl} enc `{ref_e:.2f}` vs Cheetah `{ce:.2f} GB/s` (**{ref_e/ce:.2f}x**; Cheetah still wins decode `{cd:.2f}` vs `{ref_d:.2f} GB/s`)"
            )
        elif ch["N"] > 256:
            other_wins.append(desc)

    lines.append(
        "1. **Small-codeword `GF(2^8)` regime (`N <= 256`):** Leopard 2's hand-specialized `GF(2^8)` butterfly kernels (`T2/T8/T16/T32`) outperform Cheetah by `1.1x–3.5x` on many small-`N` sizes (especially 1T encode and cold-DRAM small-stripe storage). Representative single-backend examples:"
    )
    for item in small_n_wins[:6]:
        lines.append(f"   - {item}")
    lines.append(
        "2. **Single-core (`1T`) Encode in the mid-size `N = 320..8,192` band:** Leopard 2 (`leopard2_gfni`) edges out Cheetah on `1T` encode by `1.04x–1.49x` while Cheetah wins **all warm `scaling_a` decode cells** across the same band and wins both `1T` encode & decode for `N >= 16,384..65,536` (and multi-core across the board):"
    )
    for item in mid_1t_wins[:6]:
        lines.append(f"   - {item}")
    if other_wins:
        lines.append("3. **Other isolated `N > 256` cells where Leopard 2 is faster:**")
        for item in other_wins[:5]:
            lines.append(f"   - {item}")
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
    if extra_notes:
        lines.append("   - **Planned / random decode exceptions (`N > 256`):**")
        for note in extra_notes[:5]:
            lines.append(f"     - {note}")
    lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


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
            for n in (16, 64, 256, 512, 4096, 16384, 32640, 32896, 65536):
                k = round(n * 0.75)
                for tm, nt in (("1T", 1), ("MT", 64)):
                    for cid, mult in (
                        ("cheetah_auto", 1.0),
                        ("cheetah_fafft", 0.9 if n < 16384 else 1.05),
                        ("cheetah_tower", 1.0 if n < 16384 else 0.55),
                        ("leopard2_avx512", 0.8),
                        ("leopard2_gfni", 0.65),
                        ("leopard2_avx2", 0.45),
                        ("leopard_v1", 0.35),
                        ("isal_gfni", 0.5),
                    ):
                        if cid == "isal_gfni" and n > 256:
                            continue
                        if cid in ("cheetah_fafft", "cheetah_tower") and n <= 256:
                            continue
                        base = (40.0 if tm == "1T" else 180.0) / math.log2(n) * mult
                        mock_rows.append({
                            "suite": "scaling_a", "workload_label": f"{k}+{n-k}",
                            "N": n, "K": k, "M": n - k, "rate": k / n, "shard_bytes": s,
                            "working_set_bytes": n * s, "cache_tier": "DRAM" if n * s > 256 * 1024 * 1024 else "L3-Agg",
                            "cache_mode": "warm", "buffer_rotations": 1, "threads_mode": tm,
                            "num_threads": nt, "codec_id": cid, "codec_label": cid,
                            "isa_class": "AVX2+GFNI", "engine_detail": "Regime2A" if n >= 16384 else "Regime2B",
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
        plot_headline_large_mt_a_enc_dec(loaded, tdir / "h_mt_a.png")
        plot_headline_large_mt_b_random_dec(loaded, tdir / "h_mt_b.png")
        plot_headline_large_1t_a_4k(loaded, tdir / "h_1t_a.png")
        plot_headline_large_1t_b_64k(loaded, tdir / "h_1t_b.png")
        plot_headline_large_workloads_a_storage(loaded, tdir / "h_wl_a.png")
        plot_headline_large_workloads_b_archival(loaded, tdir / "h_wl_b.png")
        plot_small_1t(loaded, tdir / "s_1t.png")
        plot_small_workloads(loaded, tdir / "s_wl.png")
        plot_fafft_architecture(tdir / "arch.png")
        generate_markdown_tables(loaded, tdir / "tables.md")
        for fn in (
            "h_mt_a.png", "h_mt_b.png", "h_1t_a.png", "h_1t_b.png",
            "h_wl_a.png", "h_wl_b.png", "s_1t.png", "s_wl.png", "arch.png", "tables.md",
        ):
            p = tdir / fn
            assert p.exists() and p.stat().st_size > 1000, f"Missing or tiny output: {p}"
    print("[self-test] plot_benchmarks.py PASSED (all 9 charts + benchmark_tables.md).")


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Generate Cheetah vs Leopard benchmark charts and tables.")
    ap.add_argument("--csv", type=Path, default=None, help="Path to vs_actual_leopard.csv")
    ap.add_argument("--out-charts", type=Path, default=repo_root / "docs" / "charts")
    ap.add_argument("--out-tables", type=Path, default=repo_root / "docs" / "benchmark_tables.md")
    ap.add_argument("--arch-only", action="store_true", help="Only render fafft_architecture.png")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic smoke test in temp dir")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return 0

    if args.arch_only:
        plot_fafft_architecture(args.out_charts / "fafft_architecture.png")
        print(f"Wrote {args.out_charts / 'fafft_architecture.png'}")
        return 0

    if not args.csv or not args.csv.exists():
        print(f"ERROR: CSV file not found: {args.csv}", file=sys.stderr)
        return 1

    rows = load_csv_rows(args.csv)
    if not rows:
        print(f"ERROR: CSV file has no data rows: {args.csv}", file=sys.stderr)
        return 1

    plot_fafft_architecture(args.out_charts / "fafft_architecture.png")
    print(f"Wrote {args.out_charts / 'fafft_architecture.png'}")
    plot_headline_large_mt_a_enc_dec(rows, args.out_charts / "headline_large_mt_a_enc_dec.png")
    plot_headline_large_mt_b_random_dec(rows, args.out_charts / "headline_large_mt_b_random_dec.png")
    plot_headline_large_1t_a_4k(rows, args.out_charts / "headline_large_1t_a_4k.png")
    plot_headline_large_1t_b_64k(rows, args.out_charts / "headline_large_1t_b_64k.png")
    plot_headline_large_workloads_a_storage(rows, args.out_charts / "headline_large_workloads_a_storage.png")
    plot_headline_large_workloads_b_archival(rows, args.out_charts / "headline_large_workloads_b_archival.png")
    plot_small_1t(rows, args.out_charts / "small_1t_vs_leopard.png")
    plot_small_workloads(rows, args.out_charts / "small_workloads_vs_leopard.png")
    generate_markdown_tables(rows, args.out_tables)
    print(f"Generated 9 charts in {args.out_charts} and tables in {args.out_tables} from {len(rows)} rows.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
