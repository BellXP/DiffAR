#!/usr/bin/env python3
"""Generate publication-grade 1x3 Figure 2: 3-Axis vLLM 0.21.0 Scaling.

Reads verified exact metrics from a standalone JSON file (default:
`assets/figure_data_v12.json` relative to the repo root) and writes:
  - <out-dir>/vllm_3axis_scaling.png  (300 DPI, opaque white)
  - <out-dir>/vllm_3axis_scaling.pdf  (Type 42 TrueType embedded)

Usage:
    python plot_vllm_3axis_scaling.py \
        --data-json path/to/figure_data_v12.json \
        --out-dir path/to/out_dir
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter


# ---------------------------------------------------------------------------
# Semantic Palette (matched to DiffAR v1.2 Figure 1 Type-42 house style)
# ---------------------------------------------------------------------------
INK_PRIMARY = "#1E293B"
INK_DARK = "#111827"
INK_MUTED = "#475569"
SPINE_COLOR = "#334155"
GRID_COLOR = "#E2E8F0"
ANCHOR_COLOR = "#CBD5E1"
ANCHOR_TEXT = "#64748B"
LEGEND_BG = "#F8FAFC"
LEGEND_EDGE = "#CBD5E1"
BASELINE_COLOR = "#111111"

COL_K16 = "#1D4ED8"   # DiffAR k=16 (6.94L) - royal blue
COL_K8 = "#0F766E"    # DiffAR k=8 (8.88L) - deep teal
COL_K4 = "#64748B"    # DiffAR k=4 (12.75L) - slate gray

NOTE_BG = "#F8FAFC"
NOTE_EDGE = "#CBD5E1"

PREFERRED_FONTS = ("Arial", "Liberation Sans", "Helvetica", "DejaVu Sans")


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
    """Configure crisp upright Type-42 typography matching Figure 1."""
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
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK_DARK,
        "axes.labelsize": 9.8,
        "xtick.color": INK_PRIMARY,
        "ytick.color": INK_PRIMARY,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "xtick.major.width": 0.85,
        "ytick.major.width": 0.85,
        "xtick.major.size": 3.6,
        "ytick.major.size": 3.6,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.fontsize": 8.4,
    })


def unwrap_vllm_panels(raw: dict[str, Any]) -> dict[str, Any]:
    """Accept either combined figure_data_v12.json or standalone vllm_3axis_summary.json."""
    if "panels" in raw and isinstance(raw["panels"], dict):
        return raw["panels"]
    if "vllm_3axis" in raw and isinstance(raw["vllm_3axis"], dict) and "panels" in raw["vllm_3axis"]:
        return raw["vllm_3axis"]["panels"]
    raise KeyError("Expected top-level 'panels' or 'vllm_3axis.panels' in data JSON.")


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE_COLOR)
    ax.spines["bottom"].set_color(SPINE_COLOR)
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.75, zorder=0)
    ax.set_axisbelow(True)


def add_anchor_guide(ax: plt.Axes, x_val: float, y_text: float = 0.915) -> matplotlib.text.Text:
    """Draw subtle vertical dotted guide marking the shared central anchor."""
    ax.axvline(x_val, color=ANCHOR_COLOR, ls=":", lw=1.3, zorder=1.2)
    return ax.text(
        x_val,
        y_text,
        "anchor",
        ha="center",
        va="bottom",
        fontsize=6.9,
        fontweight="bold",
        color=ANCHOR_TEXT,
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.92),
        zorder=2.0,
    )


def add_note_box(
    ax: plt.Axes,
    x: float,
    y: float,
    text: str,
    *,
    ha: str = "left",
    va: str = "top",
    fontsize: float = 7.15,
    color: str = INK_PRIMARY,
) -> matplotlib.text.Text:
    """Place a subtle light-bordered callout pill in open panel whitespace."""
    return ax.text(
        x,
        y,
        text,
        ha=ha,
        va=va,
        fontsize=fontsize,
        fontweight="bold",
        color=color,
        linespacing=1.18,
        bbox=dict(
            boxstyle="round,pad=0.34",
            facecolor=NOTE_BG,
            edgecolor=NOTE_EDGE,
            linewidth=0.8,
            alpha=0.96,
        ),
        zorder=6.0,
    )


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
    fontsize: float = 7.05,
    weight: str = "bold",
    arrow: bool = False,
    arrow_color: str | None = None,
    shrink_b: float = 4.2,
    textcoords: str = "offset points",
    pad: float = 0.14,
    zorder: float = 7.5,
) -> matplotlib.text.Annotation:
    arrowprops = None
    if arrow:
        arrowprops = dict(
            arrowstyle="-",
            color=arrow_color or color,
            lw=0.8,
            shrinkA=1.0,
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
        linespacing=1.12,
        arrowprops=arrowprops,
        bbox=dict(boxstyle=f"round,pad={pad}", facecolor="white", edgecolor="none", alpha=0.95),
        zorder=zorder,
    )


def fmt_int_or_k(val: float, _pos: int | None = None) -> str:
    v = int(round(val))
    if v >= 1024 and v % 1024 == 0:
        return f"{v // 1024}K"
    return str(v)


def extract_series(
    panel_data: dict[str, Any], engine: str, x_key: str
) -> tuple[list[float], list[float], list[float]]:
    rows = sorted(panel_data["comparisons_vs_ar"][engine], key=lambda r: float(r[x_key]))
    xs = [float(r[x_key]) for r in rows]
    dec = [float(r["decode_speedup"]) for r in rows]
    e2e = [float(r["e2e_speedup"]) for r in rows]
    return xs, dec, e2e


def plot_panel_curves(ax: plt.Axes, panel_data: dict[str, Any], x_key: str) -> dict[str, dict[float, tuple[float, float]]]:
    """Plot Native AR baseline + k=16/8/4 Decode (solid) & E2E (dashed) curves."""
    ax.axhline(1.0, color=BASELINE_COLOR, ls="--", lw=1.2, zorder=1.6)

    specs = (
        ("diffar_k4", COL_K4, "^", 6.5, 1.85, 3.0),
        ("diffar_k8", COL_K8, "s", 5.8, 2.05, 4.0),
        ("diffar_k16", COL_K16, "o", 6.4, 2.35, 5.0),
    )
    lookup: dict[str, dict[float, tuple[float, float]]] = {}
    for eng, col, marker, ms, lw, z_base in specs:
        xs, dec, e2e = extract_series(panel_data, eng, x_key)
        lookup[eng] = {x: (d, e) for x, d, e in zip(xs, dec, e2e)}
        # E2E dashed line + hollow white-filled marker
        ax.plot(
            xs,
            e2e,
            color=col,
            ls="--",
            lw=max(lw - 0.30, 1.50),
            marker=marker,
            markersize=ms,
            markerfacecolor="white",
            markeredgecolor=col,
            markeredgewidth=1.6,
            zorder=z_base,
        )
        # Decode solid line + filled marker
        ax.plot(
            xs,
            dec,
            color=col,
            ls="-",
            lw=lw,
            marker=marker,
            markersize=ms,
            markerfacecolor=col,
            markeredgecolor="white",
            markeredgewidth=0.9,
            zorder=z_base + 0.5,
        )
    return lookup


def setup_log2_x(ax: plt.Axes, ticks: list[int], pad_left: float = 0.42, pad_right: float = 0.92, is_k: bool = False) -> None:
    ax.set_xscale("log", base=2)
    ax.set_xlim(2 ** (math.log2(ticks[0]) - pad_left), 2 ** (math.log2(ticks[-1]) + pad_right))
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    if is_k:
        ax.xaxis.set_major_formatter(FuncFormatter(fmt_int_or_k))
    else:
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: str(int(round(v)))))
    ax.minorticks_off()


def build_figure(raw_data: dict[str, Any], font_family: str) -> tuple[plt.Figure, dict[str, Any]]:
    apply_style(font_family)
    panels = unwrap_vllm_panels(raw_data)

    fig, axes = plt.subplots(1, 3, figsize=(15.6, 5.05), dpi=300)
    fig.subplots_adjust(left=0.050, right=0.988, bottom=0.165, top=0.790, wspace=0.165)
    fig.patch.set_facecolor("white")
    fig.patch.set_alpha(1.0)

    ax_b, ax_lp, ax_lr = axes
    for ax in axes:
        style_axes(ax)
        ax.set_ylim(0.88, 2.90)
        ax.set_yticks([1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}".rstrip("0").rstrip(".") + "×" if v % 0.5 else f"{v:.1f}×"))

    ax_b.set_ylabel("Speedup vs. Native vLLM 0.21.0 AR (×)", labelpad=5.5)

    # -----------------------------------------------------------------------
    # Single Shared Top Legend (zero interior legends inside any subplot)
    # -----------------------------------------------------------------------
    legend_handles = [
        mlines.Line2D([], [], color=COL_K16, lw=2.35, ls="-", marker="o", markersize=6.4,
                      markerfacecolor=COL_K16, markeredgecolor="white", markeredgewidth=0.9,
                      label="DiffAR k=16 (6.94L)"),
        mlines.Line2D([], [], color=COL_K8, lw=2.05, ls="-", marker="s", markersize=5.8,
                      markerfacecolor=COL_K8, markeredgecolor="white", markeredgewidth=0.9,
                      label="DiffAR k=8 (8.88L)"),
        mlines.Line2D([], [], color=COL_K4, lw=1.85, ls="-", marker="^", markersize=6.5,
                      markerfacecolor=COL_K4, markeredgecolor="white", markeredgewidth=0.9,
                      label="DiffAR k=4 (12.75L)"),
        mlines.Line2D([], [], color=BASELINE_COLOR, lw=1.2, ls="--",
                      label="Native AR (1.00×, 36L)"),
        mlines.Line2D([], [], color=INK_PRIMARY, lw=2.05, ls="-", marker="o", markersize=6.2,
                      markerfacecolor=INK_PRIMARY, markeredgecolor="white", markeredgewidth=0.9,
                      label="Decode Speedup"),
        mlines.Line2D([], [], color=INK_PRIMARY, lw=1.8, ls="--", marker="o", markersize=6.2,
                      markerfacecolor="white", markeredgecolor=INK_PRIMARY, markeredgewidth=1.6,
                      label="E2E Speedup"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.519, 0.955),
        ncol=6,
        frameon=True,
        facecolor=LEGEND_BG,
        edgecolor=LEGEND_EDGE,
        framealpha=1.0,
        borderpad=0.52,
        handlelength=2.2,
        handletextpad=0.55,
        columnspacing=1.45,
        fontsize=8.35,
    )

    panel_texts: dict[str, list[Any]] = {"a": [], "b": [], "c": []}

    # =======================================================================
    # Panel (a): Batch Size Scaling (Lp=4096, Lr=2048)
    # =======================================================================
    setup_log2_x(ax_b, [1, 2, 4, 8, 16, 32, 64], pad_left=0.45, pad_right=1.18, is_k=False)
    ax_b.set_xlabel("Batch Size ($B$)", labelpad=6.0)
    ax_b.set_title("(a) Batch Size Scaling (Lp=4096, Lr=2048)", pad=9.5)
    panel_texts["a"].append(add_anchor_guide(ax_b, 16.0))
    lk_a = plot_panel_curves(ax_b, panels["axis1_batch"], "B")

    # Selective endpoint & peak annotations
    d2, _ = lk_a["diffar_k16"][2.0]
    d8, _ = lk_a["diffar_k16"][8.0]
    panel_texts["a"].append(annotate_pt(
        ax_b, math.sqrt(2.0 * 8.0), max(d2, d8), f"{d8:.2f}× (B=2/8)", (0, 11), COL_K16,
        ha="center", va="bottom", fontsize=7.0, arrow=False,
    ))
    d64_16, e64_16 = lk_a["diffar_k16"][64.0]
    panel_texts["a"].append(annotate_pt(
        ax_b, 64.0, d64_16, f"{d64_16:.2f}× Dec", (7, 2), COL_K16,
        ha="left", va="center", fontsize=6.95,
    ))
    panel_texts["a"].append(annotate_pt(
        ax_b, 64.0, e64_16, f"{e64_16:.2f}× E2E", (7, -2), COL_K16,
        ha="left", va="center", fontsize=6.95,
    ))
    d64_8, _ = lk_a["diffar_k8"][64.0]
    panel_texts["a"].append(annotate_pt(
        ax_b, 64.0, d64_8, f"{d64_8:.2f}× Dec", (7, 2), COL_K8,
        ha="left", va="center", fontsize=6.95,
    ))
    d64_4, e64_4 = lk_a["diffar_k4"][64.0]
    panel_texts["a"].append(annotate_pt(
        ax_b, 64.0, d64_4, f"{d64_4:.2f}× / {e64_4:.2f}×", (7, 4), COL_K4,
        ha="left", va="bottom", fontsize=6.75,
    ))

    panel_texts["a"].append(add_note_box(
        ax_b, 0.88, 2.81, "All k = 16, 8, 4 > 1.0× through B=64",
        ha="left", va="top", fontsize=7.1,
    ))

    # =======================================================================
    # Panel (b): Prompt Length Scaling (B=16, Lr=2048)
    # =======================================================================
    setup_log2_x(ax_lp, [256, 512, 1024, 2048, 4096, 8192], pad_left=0.50, pad_right=1.18, is_k=True)
    ax_lp.set_xlabel(r"Prompt Length ($L_p$, tokens)", labelpad=6.0)
    ax_lp.set_title("(b) Prompt Length Scaling (B=16, Lr=2048)", pad=9.5)
    panel_texts["b"].append(add_anchor_guide(ax_lp, 4096.0))
    lk_b = plot_panel_curves(ax_lp, panels["axis2_prompt"], "Lp")

    d256_16, _ = lk_b["diffar_k16"][256.0]
    d8k_16, e8k_16 = lk_b["diffar_k16"][8192.0]
    d8k_8, _ = lk_b["diffar_k8"][8192.0]
    d8k_4, _ = lk_b["diffar_k4"][8192.0]

    panel_texts["b"].append(annotate_pt(
        ax_lp, 256.0, d256_16, f"{d256_16:.2f}×", (0, 10), COL_K16,
        ha="center", va="bottom", fontsize=7.0,
    ))
    panel_texts["b"].append(annotate_pt(
        ax_lp, 8192.0, d8k_16, f"{d8k_16:.2f}× Dec", (7, 1), COL_K16,
        ha="left", va="center", fontsize=6.95,
    ))
    # k=16 E2E (2.25×) and k=8 Decode (2.24×) are vertically nearly identical at 8K: fan cleanly
    panel_texts["b"].append(annotate_pt(
        ax_lp, 8192.0, e8k_16, f"{e8k_16:.2f}× E2E", (11000.0, 2.34), COL_K16,
        textcoords="data", ha="left", va="center", fontsize=6.9, arrow=True, shrink_b=4.5,
    ))
    panel_texts["b"].append(annotate_pt(
        ax_lp, 8192.0, d8k_8, f"{d8k_8:.2f}× Dec", (11000.0, 2.13), COL_K8,
        textcoords="data", ha="left", va="center", fontsize=6.9, arrow=True, shrink_b=4.5,
    ))
    panel_texts["b"].append(annotate_pt(
        ax_lp, 8192.0, d8k_4, f"{d8k_4:.2f}× Dec", (7, 1), COL_K4,
        ha="left", va="center", fontsize=6.95,
    ))

    panel_texts["b"].append(add_note_box(
        ax_lp, 218.0, 2.78, "5L vs 36L KV reads ↑",
        ha="left", va="top", fontsize=7.2, color=COL_K16,
    ))

    # =======================================================================
    # Panel (c): Response Length Scaling (B=16, Lp=4096)
    # =======================================================================
    setup_log2_x(ax_lr, [256, 512, 1024, 2048, 4096], pad_left=0.52, pad_right=1.08, is_k=True)
    ax_lr.set_xlabel(r"Response Length ($L_r$, tokens)", labelpad=6.0)
    ax_lr.set_title("(c) Response Length Scaling (B=16, Lp=4096)", pad=9.5)
    panel_texts["c"].append(add_anchor_guide(ax_lr, 2048.0))
    lk_c = plot_panel_curves(ax_lr, panels["axis3_response"], "Lr")

    _, e256_16 = lk_c["diffar_k16"][256.0]
    d4k_16, e4k_16 = lk_c["diffar_k16"][4096.0]
    d4k_8, e4k_8 = lk_c["diffar_k8"][4096.0]
    d4k_4, _ = lk_c["diffar_k4"][4096.0]

    panel_texts["c"].append(annotate_pt(
        ax_lr, 256.0, e256_16, f"{e256_16:.2f}× E2E", (0, 11), COL_K16,
        ha="center", va="bottom", fontsize=6.9,
    ))
    panel_texts["c"].append(annotate_pt(
        ax_lr, 4096.0, d4k_16, f"{d4k_16:.2f}× Dec", (7, 4), COL_K16,
        ha="left", va="center", fontsize=6.95,
    ))
    panel_texts["c"].append(annotate_pt(
        ax_lr, 4096.0, e4k_16, f"{e4k_16:.2f}× E2E", (7, -6), COL_K16,
        ha="left", va="center", fontsize=6.95,
    ))
    panel_texts["c"].append(annotate_pt(
        ax_lr, 4096.0, d4k_8, f"{d4k_8:.2f}× Dec", (7, 5), COL_K8,
        ha="left", va="center", fontsize=6.95,
    ))
    panel_texts["c"].append(annotate_pt(
        ax_lr, 4096.0, e4k_8, f"{e4k_8:.2f}× E2E", (7, -7), COL_K8,
        ha="left", va="center", fontsize=6.95,
    ))
    panel_texts["c"].append(annotate_pt(
        ax_lr, 4096.0, d4k_4, f"{d4k_4:.2f}× Dec", (7, 2), COL_K4,
        ha="left", va="center", fontsize=6.95,
    ))

    panel_texts["c"].append(add_note_box(
        ax_lr, 222.0, 2.81, "Prefill amortizes → E2E converges to Decode",
        ha="left", va="top", fontsize=7.05,
    ))

    # -----------------------------------------------------------------------
    # Clean OSS-only 1-line Footer
    # -----------------------------------------------------------------------
    footer = (
        "Qwen3-4B (31/5, S=16)  |  "
        "Exclusive single-GPU vLLM 0.21.0 (0 tenants, identical flags, CV ≤ 2.6%)  |  "
        r"TV Head (τ=0.2) operates near $k_{\mathrm{eff}}$ ≈ 7–9  |  DiffAR v1.2"
    )
    fig.text(0.519, 0.028, footer, ha="center", va="bottom", fontsize=8.0, color=INK_MUTED)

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
                    hits.append((
                        artists[i].get_text().replace("\n", " "),
                        artists[j].get_text().replace("\n", " "),
                    ))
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
        "has_cmsy": any("cmsy" in s.lower() for s in basefonts),
        "has_lastresort": any("lastresort" in s.lower() for s in basefonts),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    default_data = Path(__file__).resolve().parents[1] / "assets" / "figure_data_v12.json"
    default_out = Path(__file__).resolve().parents[1] / "assets"
    p = argparse.ArgumentParser(description="Generate vllm_3axis_scaling.{png,pdf}")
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
    png_path = out_dir / "vllm_3axis_scaling.png"
    pdf_path = out_dir / "vllm_3axis_scaling.pdf"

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
    assert not pdf_info["has_cmsy"], f"Cmsy font found: {pdf_info}"
    assert not any(audit[k] for k in ("panel_a_overlaps", "panel_b_overlaps", "panel_c_overlaps")), (
        f"Text bbox overlap detected: {audit}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
