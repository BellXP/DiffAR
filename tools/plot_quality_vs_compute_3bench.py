#!/usr/bin/env python3
"""Generate publication-grade 1x3 Figure 1: Quality vs. Compute (3 Benchmarks).

Reads verified exact metrics from a standalone JSON file (default:
`assets/figure_data_v12.json` relative to the repo root) and writes:
  - <out-dir>/quality_vs_compute_3bench.png  (300 DPI, opaque white)
  - <out-dir>/quality_vs_compute_3bench.pdf  (Type 42 TrueType embedded)

Usage:
    python plot_quality_vs_compute_3bench.py \
        --data-json path/to/quality_data_v12.json \
        --out-dir path/to/out_dir
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np


# ---------------------------------------------------------------------------
# Semantic Palette (matched to DiffAR v1.2 Type-42 house style)
# ---------------------------------------------------------------------------
INK_PRIMARY = "#1E293B"
INK_DARK = "#111827"
INK_MUTED = "#475569"
SPINE_COLOR = "#334155"
GRID_COLOR = "#E2E8F0"
LEGEND_BG = "#F8FAFC"
LEGEND_EDGE = "#CBD5E1"

COL_TV = "#2563EB"         # TV Head (1.48 MiB)
COL_AGE = "#0F766E"        # age_entropy (0-train)
COL_FIXED = "#64748B"      # Fixed Stride (k=16, 8, 4)
COL_FIXED_TXT = "#475569"
COL_REF = "#475569"        # k=1 / Clean-AR ref line
COL_ORACLE_TV = "#7C3AED"  # Oracle TV star
COL_ORACLE_KL = "#D97706"  # Oracle KL star

PREFERRED_FONTS = ("InterPlot", "Liberation Sans", "Arial", "Helvetica", "DejaVu Sans")


def select_sans_font(override: str | None = None) -> str:
    """Select highest-priority static sans-serif font installed locally."""
    available = {f.name for f in fm.fontManager.ttflist}
    if override:
        if override not in available:
            raise ValueError(
                f"Requested font {override!r} not found. Sample: {sorted(available)[:12]}"
            )
        return override
    for name in PREFERRED_FONTS:
        if name in available:
            return name
    return "sans-serif"


def apply_style(font_family: str) -> None:
    """Configure crisp upright Type-42 typography and high-contrast strokes."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [font_family],
        "font.style": "normal",
        "text.hinting": "none",
        "text.parse_math": True,
        "mathtext.fontset": "custom",
        "mathtext.rm": font_family,
        "mathtext.it": font_family,
        "mathtext.bf": f"{font_family}:bold",
        "mathtext.sf": font_family,
        "mathtext.tt": font_family,
        "mathtext.cal": font_family,
        "mathtext.default": "rm",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.unicode_minus": False,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.edgecolor": "white",
        "savefig.transparent": False,
        "axes.edgecolor": SPINE_COLOR,
        "axes.linewidth": 0.95,
        "axes.labelcolor": INK_DARK,
        "axes.titlesize": 11.4,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK_DARK,
        "axes.labelsize": 9.8,
        "xtick.color": INK_PRIMARY,
        "ytick.color": INK_PRIMARY,
        "xtick.labelsize": 8.9,
        "ytick.labelsize": 8.9,
        "xtick.major.width": 0.85,
        "ytick.major.width": 0.85,
        "xtick.major.size": 3.6,
        "ytick.major.size": 3.6,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.fontsize": 8.5,
    })


def unwrap_quality_tasks(raw: dict[str, Any]) -> dict[str, Any]:
    """Accept either standalone quality_data_v12.json or combined figure_data_v12.json."""
    if "tasks" in raw and isinstance(raw["tasks"], dict):
        return raw["tasks"]
    if "quality" in raw and isinstance(raw["quality"], dict) and "tasks" in raw["quality"]:
        return raw["quality"]["tasks"]
    raise KeyError("Expected top-level 'tasks' or 'quality.tasks' in data JSON.")


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE_COLOR)
    ax.spines["bottom"].set_color(SPINE_COLOR)
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.75, zorder=0)
    ax.set_axisbelow(True)


def annotate_pt(
    ax: plt.Axes,
    x: float,
    y: float,
    text: str,
    xytext: tuple[float, float],
    color: str,
    *,
    ha: str = "center",
    va: str = "center",
    fontsize: float = 7.2,
    weight: str = "bold",
    arrow: bool = False,
    arrow_color: str | None = None,
    shrink_b: float = 4.5,
    textcoords: str = "offset points",
    pad: float = 0.16,
    zorder: float = 7.5,
) -> matplotlib.text.Annotation:
    arrowprops = None
    if arrow:
        arrowprops = dict(
            arrowstyle="-",
            color=arrow_color or color,
            lw=0.85,
            shrinkA=1.2,
            shrinkB=shrink_b,
        )
    return ax.annotate(
        text,
        xy=(x, y),
        xytext=xytext,
        textcoords=textcoords,
        ha=ha,
        va=va,
        fontsize=fontsize,
        fontweight=weight,
        color=color,
        linespacing=1.14,
        arrowprops=arrowprops,
        bbox=dict(boxstyle=f"round,pad={pad}", facecolor="white", edgecolor="none", alpha=0.96),
        zorder=zorder,
    )


def plot_mode_curves(ax: plt.Axes, mode_data: dict[str, Any], *, solid: bool) -> None:
    """Plot Fixed Stride, age_entropy, and TV Head curves for one eval mode."""
    ls = "-" if solid else "--"
    lw_fix = 1.85 if solid else 1.55
    lw_age = 2.00 if solid else 1.75
    lw_tv = 2.30 if solid else 1.95
    mew = 0.9 if solid else 1.6

    def style_pts(col: str) -> tuple[str, str]:
        return (col, "white") if solid else ("white", col)

    for key, col, marker, ms, lw, z in (
        ("fixed", COL_FIXED, "s", 6.0, lw_fix, 3.0),
        ("age_entropy", COL_AGE, "^", 7.0, lw_age, 4.0),
        ("tv_head", COL_TV, "o", 6.6, lw_tv, 5.0),
    ):
        pts = sorted(mode_data[key], key=lambda p: float(p["leff"]))
        mfc, mec = style_pts(col)
        ax.plot(
            [float(p["leff"]) for p in pts],
            [float(p["acc"]) for p in pts],
            color=col,
            ls=ls,
            lw=lw,
            marker=marker,
            markersize=ms,
            markerfacecolor=mfc,
            markeredgecolor=mec,
            markeredgewidth=mew,
            zorder=z,
        )


def add_ref_line(
    ax: plt.Axes,
    y_val: float,
    label: str,
    *,
    ls: str,
    lw: float,
    x_text: float = 15.48,
    dy: float = 0.0,
    va: str = "bottom",
    ha: str = "right",
    fontsize: float = 6.75,
) -> matplotlib.text.Text:
    ax.axhline(y_val, color=COL_REF, ls=ls, lw=lw, zorder=1.4)
    return ax.text(
        x_text,
        y_val + dy,
        label,
        ha=ha,
        va=va,
        fontsize=fontsize,
        fontweight="bold",
        color=INK_MUTED,
        bbox=dict(boxstyle="square,pad=0.08", facecolor="white", edgecolor="none", alpha=0.92),
        zorder=6.2,
    )


def get_pt(mode_data: dict[str, Any], series: str, idx: int) -> tuple[float, float]:
    pts = sorted(mode_data[series], key=lambda p: float(p["leff"]))
    return float(pts[idx]["leff"]), float(pts[idx]["acc"])


def build_figure(raw_data: dict[str, Any], font_family: str) -> tuple[plt.Figure, dict[str, Any]]:
    apply_style(font_family)
    tasks = unwrap_quality_tasks(raw_data)

    fig, axes = plt.subplots(1, 3, figsize=(15.6, 5.25), dpi=300)
    fig.subplots_adjust(left=0.048, right=0.988, bottom=0.160, top=0.805, wspace=0.195)
    fig.patch.set_facecolor("white")
    fig.patch.set_alpha(1.0)

    ax_he, ax_gsm, ax_math = axes
    for ax in axes:
        style_axes(ax)
        ax.set_xlim(6.4, 14.3)
        ax.set_xticks([7, 8, 9, 10, 11, 12, 13, 14])
        ax.set_xlabel(r"Equivalent Weight-Read Layers / tok ($L_{\mathrm{eff}}$)", labelpad=6.0)

    # -----------------------------------------------------------------------
    # Single Shared Top Legend (zero interior legends inside any subplot)
    # -----------------------------------------------------------------------
    legend_handles = [
        mlines.Line2D([], [], color=COL_TV, lw=2.3, ls="-", marker="o", markersize=6.6,
                      markerfacecolor=COL_TV, markeredgecolor="white", markeredgewidth=0.9,
                      label="TV Head (1.48 MiB)"),
        mlines.Line2D([], [], color=COL_AGE, lw=2.0, ls="-", marker="^", markersize=7.0,
                      markerfacecolor=COL_AGE, markeredgecolor="white", markeredgewidth=0.9,
                      label="age_entropy (0-train)"),
        mlines.Line2D([], [], color=COL_FIXED, lw=1.85, ls="-", marker="s", markersize=6.0,
                      markerfacecolor=COL_FIXED, markeredgecolor="white", markeredgewidth=0.9,
                      label="Fixed Stride (k=16, 8, 4)"),
        mlines.Line2D([], [], color=COL_REF, lw=1.25, ls="--",
                      label="k=1 / Clean-AR Ref"),
        mlines.Line2D([], [], color=INK_PRIMARY, lw=2.0, ls="-", marker="o", markersize=6.3,
                      markerfacecolor=INK_PRIMARY, markeredgecolor="white", markeredgewidth=0.9,
                      label="no_thinking"),
        mlines.Line2D([], [], color=INK_PRIMARY, lw=1.8, ls="--", marker="o", markersize=6.3,
                      markerfacecolor="white", markeredgecolor=INK_PRIMARY, markeredgewidth=1.6,
                      label="thinking @ 4096"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.518, 0.962),
        ncol=6,
        frameon=True,
        facecolor=LEGEND_BG,
        edgecolor=LEGEND_EDGE,
        framealpha=1.0,
        borderpad=0.52,
        handlelength=2.2,
        handletextpad=0.55,
        columnspacing=1.55,
        fontsize=8.45,
    )

    panel_texts: dict[str, list[Any]] = {"a": [], "b": [], "c": []}

    # =======================================================================
    # Panel (a): HumanEval (pass@1)
    # =======================================================================
    he = tasks["humaneval"]
    he_nt, he_th = he["no_thinking"], he["thinking"]
    ax_he.set_ylim(26.0, 88.5)
    ax_he.set_yticks([30, 40, 50, 60, 70, 80])
    ax_he.set_ylabel("HumanEval pass@1 (%)", labelpad=5.0)
    ax_he.set_title("(a) HumanEval (pass@1)", pad=9.5)

    he_nt_k1 = float(he_nt["k1"]["acc"])
    he_nt_ar = float(he_nt["clean_ar"]["acc"])
    he_th_k1 = float(he_th["k1"]["acc"])
    he_th_ar = float(he_th["clean_ar"]["acc"])

    panel_texts["a"].append(add_ref_line(
        ax_he, he_nt_k1,
        f"k=1 (36L): {he_nt_k1:.1f}%  |  Clean-AR (36L): {he_nt_ar:.1f}%",
        ls="--", lw=1.15, x_text=14.18, dy=1.25, va="bottom",
    ))
    panel_texts["a"].append(add_ref_line(
        ax_he, he_th_k1,
        f"k=1 (36L): {he_th_k1:.1f}%\nClean-AR (36L): {he_th_ar:.1f}%",
        ls=":", lw=1.25, x_text=14.18, dy=-1.05, va="top", fontsize=6.55,
    ))

    plot_mode_curves(ax_he, he_nt, solid=True)
    plot_mode_curves(ax_he, he_th, solid=False)

    # Exact (L_eff, Acc) Oracle stars
    otv = he["oracles"]["oracle_tv"]
    okl = he["oracles"]["oracle_kl"]
    ax_he.plot(
        [float(otv["leff"])], [float(otv["acc"])],
        marker="*", markersize=12.8, ls="none",
        markerfacecolor=COL_ORACLE_TV, markeredgecolor="white", markeredgewidth=0.75,
        zorder=6.8,
    )
    ax_he.plot(
        [float(okl["leff"])], [float(okl["acc"])],
        marker="*", markersize=12.8, ls="none",
        markerfacecolor=COL_ORACLE_KL, markeredgecolor="white", markeredgewidth=0.75,
        zorder=6.8,
    )

    # Oracle callouts in clean open whitespace
    panel_texts["a"].append(annotate_pt(
        ax_he, float(otv["leff"]), float(otv["acc"]),
        f"Oracle TV: {float(otv['acc']):.1f}% @ {float(otv['leff']):.2f}L",
        (6.58, 85.4), COL_ORACLE_TV, textcoords="data",
        ha="left", va="center", fontsize=6.85, arrow=True, shrink_b=6.2,
    ))
    panel_texts["a"].append(annotate_pt(
        ax_he, float(okl["leff"]), float(okl["acc"]),
        f"Oracle KL: {float(okl['acc']):.1f}% @ {float(okl['leff']):.2f}L",
        (6.58, 76.2), COL_ORACLE_KL, textcoords="data",
        ha="left", va="center", fontsize=6.85, arrow=True, shrink_b=6.2,
    ))

    # Fixed Stride labels (no_thinking)
    x, y = get_pt(he_nt, "fixed", 0)
    panel_texts["a"].append(annotate_pt(ax_he, x, y, "k=16", (6, -9), COL_FIXED_TXT, ha="left", va="top", fontsize=7.0))
    x, y = get_pt(he_nt, "fixed", 1)
    panel_texts["a"].append(annotate_pt(ax_he, x, y, "k=8", (-6, 6), COL_FIXED_TXT, ha="right", va="bottom", fontsize=7.0))
    x, y = get_pt(he_nt, "fixed", 2)
    panel_texts["a"].append(annotate_pt(ax_he, x, y, "k=4", (8, 0), COL_FIXED_TXT, ha="left", va="center", fontsize=7.0))

    # Fixed Stride labels (thinking)
    x, y = get_pt(he_th, "fixed", 0)
    panel_texts["a"].append(annotate_pt(ax_he, x, y, "k=16", (8, -2), COL_FIXED_TXT, ha="left", va="center", fontsize=7.0))
    x, y = get_pt(he_th, "fixed", 1)
    panel_texts["a"].append(annotate_pt(ax_he, x, y, "k=8", (6, -9), COL_FIXED_TXT, ha="left", va="top", fontsize=7.0))
    x, y = get_pt(he_th, "fixed", 2)
    panel_texts["a"].append(annotate_pt(ax_he, x, y, "k=4", (0, -9), COL_FIXED_TXT, ha="center", va="top", fontsize=7.0))

    # Selective adaptive callouts (no_thinking)
    x, y = get_pt(he_nt, "age_entropy", 1)
    panel_texts["a"].append(annotate_pt(
        ax_he, x, y,
        f"age_ent τ=0.125: {y:.1f}% @ {x:.2f}L",
        (14.16, 79.4), COL_AGE, textcoords="data",
        ha="right", va="center", fontsize=6.75, arrow=True, shrink_b=5.0,
    ))
    x, y = get_pt(he_nt, "tv_head", 2)
    panel_texts["a"].append(annotate_pt(
        ax_he, x, y,
        f"TV τ=0.125: {y:.1f}% @ {x:.2f}L",
        (14.16, 75.3), COL_TV, textcoords="data",
        ha="right", va="center", fontsize=6.75, arrow=True, shrink_b=5.0,
    ))

    # =======================================================================
    # Panel (b): GSM8K (Exact Match)
    # =======================================================================
    gsm = tasks["gsm8k"]
    gsm_nt, gsm_th = gsm["no_thinking"], gsm["thinking"]
    ax_gsm.set_ylim(75.5, 92.6)
    ax_gsm.set_yticks([76, 78, 80, 82, 84, 86, 88, 90, 92])
    ax_gsm.set_ylabel("GSM8K Exact Match (%)", labelpad=5.0)
    ax_gsm.set_title("(b) GSM8K (Exact Match)", pad=9.5)

    gsm_nt_ar = float(gsm_nt["clean_ar"]["acc"])
    gsm_nt_k1 = float(gsm_nt["k1"]["acc"])
    gsm_th_k1 = float(gsm_th["k1"]["acc"])
    gsm_th_ar = float(gsm_th["clean_ar"]["acc"])

    panel_texts["b"].append(add_ref_line(
        ax_gsm, gsm_nt_ar,
        f"Clean-AR (36L): {gsm_nt_ar:.1f}%  |  k=1 (36L): {gsm_nt_k1:.1f}%",
        ls="--", lw=1.15, x_text=14.18, dy=0.34, va="bottom",
    ))
    panel_texts["b"].append(add_ref_line(
        ax_gsm, gsm_th_k1,
        f"k=1 (36L): {gsm_th_k1:.1f}%\nClean-AR (36L): {gsm_th_ar:.1f}%",
        ls=":", lw=1.25, x_text=14.18, dy=-0.52, va="top", fontsize=6.5,
    ))

    plot_mode_curves(ax_gsm, gsm_nt, solid=True)
    plot_mode_curves(ax_gsm, gsm_th, solid=False)

    # Fixed Stride labels (no_thinking)
    x, y = get_pt(gsm_nt, "fixed", 0)
    panel_texts["b"].append(annotate_pt(ax_gsm, x, y, "k=16", (6, 7), COL_FIXED_TXT, ha="left", va="bottom", fontsize=7.0))
    x, y = get_pt(gsm_nt, "fixed", 1)
    panel_texts["b"].append(annotate_pt(ax_gsm, x, y, "k=8", (1, -10), COL_FIXED_TXT, ha="center", va="top", fontsize=7.0))
    x, y = get_pt(gsm_nt, "fixed", 2)
    panel_texts["b"].append(annotate_pt(ax_gsm, x, y, "k=4", (0, -9), COL_FIXED_TXT, ha="center", va="top", fontsize=7.0))

    # Fixed Stride labels (thinking)
    x, y = get_pt(gsm_th, "fixed", 0)
    panel_texts["b"].append(annotate_pt(ax_gsm, x, y, "k=16", (8, -2), COL_FIXED_TXT, ha="left", va="center", fontsize=7.0))
    x, y = get_pt(gsm_th, "fixed", 1)
    panel_texts["b"].append(annotate_pt(ax_gsm, x, y, "k=8", (0, -9), COL_FIXED_TXT, ha="center", va="top", fontsize=7.0))
    x, y = get_pt(gsm_th, "fixed", 2)
    panel_texts["b"].append(annotate_pt(ax_gsm, x, y, "k=4", (0, -9), COL_FIXED_TXT, ha="center", va="top", fontsize=7.0))

    # Selective TV Head callouts (no_thinking)
    x, y = get_pt(gsm_nt, "tv_head", 2)
    panel_texts["b"].append(annotate_pt(
        ax_gsm, x, y,
        f"TV τ=0.125: {y:.1f}% @ {x:.2f}L",
        (6.58, 91.75), COL_TV, textcoords="data",
        ha="left", va="center", fontsize=6.8, arrow=True, shrink_b=5.0,
    ))
    x, y = get_pt(gsm_nt, "tv_head", 0)
    panel_texts["b"].append(annotate_pt(
        ax_gsm, x, y,
        f"TV τ=0.3: {y:.1f}% @ {x:.2f}L",
        (6.58, 88.95), COL_TV, textcoords="data",
        ha="left", va="center", fontsize=6.8, arrow=True, shrink_b=5.0,
    ))

    # =======================================================================
    # Panel (c): MATH-500 (Accuracy)
    # =======================================================================
    m5 = tasks["math500"]
    m5_nt, m5_th = m5["no_thinking"], m5["thinking"]
    ax_math.set_ylim(31.0, 76.5)
    ax_math.set_yticks([35, 40, 45, 50, 55, 60, 65, 70, 75])
    ax_math.set_ylabel("MATH-500 Accuracy (%)", labelpad=5.0)
    ax_math.set_title("(c) MATH-500 (Accuracy)", pad=9.5)

    m5_nt_k1 = float(m5_nt["k1"]["acc"])
    m5_nt_ar = float(m5_nt["clean_ar"]["acc"])
    m5_th_k1 = float(m5_th["k1"]["acc"])
    m5_th_ar = float(m5_th["clean_ar"]["acc"])

    panel_texts["c"].append(add_ref_line(
        ax_math, m5_nt_k1,
        f"k=1 (36L): {m5_nt_k1:.1f}%  |  Clean-AR (36L): {m5_nt_ar:.1f}%",
        ls="--", lw=1.15, x_text=14.18, dy=0.80, va="bottom",
    ))
    panel_texts["c"].append(add_ref_line(
        ax_math, m5_th_k1,
        f"k=1 (36L): {m5_th_k1:.1f}%\nClean-AR (36L): {m5_th_ar:.1f}%",
        ls=":", lw=1.25, x_text=14.18, dy=0.80, va="bottom", fontsize=6.55,
    ))

    plot_mode_curves(ax_math, m5_nt, solid=True)
    plot_mode_curves(ax_math, m5_th, solid=False)

    # Fixed Stride labels (no_thinking)
    x, y = get_pt(m5_nt, "fixed", 0)
    panel_texts["c"].append(annotate_pt(ax_math, x, y, "k=16", (0, -9), COL_FIXED_TXT, ha="center", va="top", fontsize=7.0))
    x, y = get_pt(m5_nt, "fixed", 1)
    panel_texts["c"].append(annotate_pt(ax_math, x, y, "k=8", (7, -8), COL_FIXED_TXT, ha="left", va="top", fontsize=7.0))
    x, y = get_pt(m5_nt, "fixed", 2)
    panel_texts["c"].append(annotate_pt(ax_math, x, y, "k=4", (0, -9), COL_FIXED_TXT, ha="center", va="top", fontsize=7.0))

    # Fixed Stride labels (thinking)
    x, y = get_pt(m5_th, "fixed", 0)
    panel_texts["c"].append(annotate_pt(ax_math, x, y, "k=16", (8, -2), COL_FIXED_TXT, ha="left", va="center", fontsize=7.0))
    x, y = get_pt(m5_th, "fixed", 1)
    panel_texts["c"].append(annotate_pt(ax_math, x, y, "k=8", (0, -10), COL_FIXED_TXT, ha="center", va="top", fontsize=7.0))
    x, y = get_pt(m5_th, "fixed", 2)
    panel_texts["c"].append(annotate_pt(ax_math, x, y, "k=4", (0, -9), COL_FIXED_TXT, ha="center", va="top", fontsize=7.0))

    # Selective TV Head callouts (no_thinking & thinking)
    x, y = get_pt(m5_nt, "tv_head", 2)
    panel_texts["c"].append(annotate_pt(
        ax_math, x, y,
        f"TV τ=0.125: {y:.1f}% @ {x:.2f}L",
        (6.58, 73.2), COL_TV, textcoords="data",
        ha="left", va="center", fontsize=6.8, arrow=True, shrink_b=5.0,
    ))
    x, y = get_pt(m5_th, "tv_head", 2)
    panel_texts["c"].append(annotate_pt(
        ax_math, x, y,
        f"thinking TV τ=0.125:\n{y:.1f}% @ {x:.2f}L",
        (10.85, 60.4), COL_TV, textcoords="data",
        ha="center", va="bottom", fontsize=6.75, arrow=True, shrink_b=5.2,
    ))

    # -----------------------------------------------------------------------
    # Clean OSS-only 1-line Footer
    # -----------------------------------------------------------------------
    footer = (
        "Qwen3-4B (31/5, S=16)  |  "
        r"$L_{\mathrm{eff}} = 5 + 31(1 + \bar{R})/16$"
        "  |  Greedy eval (no_thinking & thinking @ 4096)  |  DiffAR v1.2"
    )
    fig.text(0.518, 0.028, footer, ha="center", va="bottom", fontsize=8.0, color=INK_MUTED)

    # -----------------------------------------------------------------------
    # Programmatic text-bbox overlap audit across all 3 panels
    # -----------------------------------------------------------------------
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    def check_overlaps(artists: list[Any]) -> list[tuple[str, str]]:
        hits = []
        boxes = []
        for a in artists:
            bp = a.get_bbox_patch() if hasattr(a, "get_bbox_patch") else None
            boxes.append((bp if bp is not None else a).get_window_extent(renderer=renderer))
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                if boxes[i].overlaps(boxes[j]):
                    hits.append((artists[i].get_text().replace("\n", " "), artists[j].get_text().replace("\n", " ")))
        return hits

    ov = {k: check_overlaps(v) for k, v in panel_texts.items()}
    audit = {
        "font_family": font_family,
        "panel_a_overlaps": ov["a"],
        "panel_b_overlaps": ov["b"],
        "panel_c_overlaps": ov["c"],
    }
    return fig, audit


def inspect_pdf_fonts(pdf_path: Path) -> dict[str, Any]:
    """Pure-Python PDF font inspection verifying Type 42 / TrueType (0 Type 3, 0 DejaVu)."""
    blob = pdf_path.read_bytes()
    subtypes = sorted({
        m.decode("latin1")
        for m in re.findall(rb"/Subtype\s*/(?:Type0|Type1|Type3|TrueType|CIDFontType2)", blob)
    })
    basefonts = sorted({
        m.decode("latin1")
        for m in re.findall(rb"/BaseFont\s*/[^\s/>\[]+", blob)
    })
    return {
        "subtypes": subtypes,
        "basefonts": basefonts,
        "has_type3": any("Type3" in s for s in subtypes),
        "has_dejavu": any("dejavu" in s.lower() for s in basefonts),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    default_data = Path(__file__).resolve().parents[1] / "assets" / "figure_data_v12.json"
    default_out = Path(__file__).resolve().parents[1] / "assets"
    p = argparse.ArgumentParser(description="Generate quality_vs_compute_3bench.{png,pdf}")
    p.add_argument("--data-json", type=Path, default=default_data, help="Path to figure data JSON.")
    p.add_argument("--out-dir", type=Path, default=default_out, help="Directory for output PNG & PDF.")
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--font", type=str, default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    raw_data = json.loads(args.data_json.read_text(encoding="utf-8"))
    font_family = select_sans_font(args.font)
    fig, audit = build_figure(raw_data, font_family)

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "quality_vs_compute_3bench.png"
    pdf_path = out_dir / "quality_vs_compute_3bench.pdf"

    fig.savefig(png_path, dpi=args.dpi, facecolor="white", edgecolor="white", transparent=False)
    fig.savefig(pdf_path, facecolor="white", edgecolor="white", transparent=False)
    plt.close(fig)

    pdf_info = inspect_pdf_fonts(pdf_path)
    print(f"font={font_family}")
    print(f"saved_png={png_path} ({png_path.stat().st_size} bytes)")
    print(f"saved_pdf={pdf_path} ({pdf_path.stat().st_size} bytes)")
    print("bbox_audit:", json.dumps(audit))
    print("pdf_fonts:", json.dumps(pdf_info))

    assert not pdf_info["has_type3"], f"Type3 font found: {pdf_info}"
    assert not any(audit[k] for k in ("panel_a_overlaps", "panel_b_overlaps", "panel_c_overlaps")), (
        f"Text bbox overlap detected: {audit}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
