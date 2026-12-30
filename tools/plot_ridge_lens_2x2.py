#!/usr/bin/env python3
"""Reproduce the Uno/Type-42 2x2 Ridge Lens figure from raw summary.json files.

Usage:
    python plot_ridge_lens_2x2.py \
        --data-dir /xupeng/exp_runs/diffar/updates/v12_qwen3_31_5/eval/ridge_lens_20261223 \
        --out-prefix /xupeng/exp_runs/diffar/updates/v12_qwen3_31_5/eval/ridge_lens_20261223/ridge_lens_qwen3_4b_2x2

Supports both subdirectory layout (<data-dir>/<run>/summary.json) and flat layout
(<data-dir>/<run>.summary.json). All plotted values and annotations are read
programmatically from the verified summary.json files.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.path as mpath
import matplotlib.pyplot as plt
import numpy as np


# Uno / Type-42 high-contrast semantic palette (opaque white background)
INK_PRIMARY = "#111111"
INK_SECONDARY = "#27272A"
GRID_COLOR = "#E4E7EC"
SPINE_COLOR = "#27272A"
LEGEND_EDGE = "#DCE2EC"
CALLOUT_EDGE = "#334155"

COL_CAL = "#2563EB"      # Temp-Cal Ridge Lens
COL_RIDGE = "#0F766E"    # Residual Ridge Lens
COL_RAW = "#C2410C"      # Raw Unit-RMS Logit Lens
COL_BIGRAM = "#64748B"   # Layer-0 Bigram Baseline
COL_SHUF = "#7C3AED"     # Shuffled-Target Control
COL_SPLIT = "#1D4ED8"    # 31/5 Split line & label
COL_SPLIT_BG = "#EFF6FF" # 31/5 Split shaded fast-decoder region
COL_KNEE = "#D97706"     # L22 knee line & marker

PANEL_SPECS = [
    ("qwen3_4b_instruct_fineweb", "(a) Qwen3-4B (Instruct) \u2014 FineWeb"),
    ("qwen3_4b_instruct_gsm8k", "(b) Qwen3-4B (Instruct) \u2014 GSM8K"),
    ("qwen3_4b_base_fineweb", "(c) Qwen3-4B-Base \u2014 FineWeb"),
    ("qwen3_4b_base_gsm8k", "(d) Qwen3-4B-Base \u2014 GSM8K"),
]

PREFERRED_FONTS = ("InterPlot", "Liberation Sans", "Arial", "Helvetica", "DejaVu Sans")


def select_sans_font(override: str | None = None) -> str:
    """Pick the highest-priority static sans-serif font installed locally."""
    available = {f.name for f in fm.fontManager.ttflist}
    if override:
        if override not in available:
            raise ValueError(f"Requested font {override!r} not found. Available sample: {sorted(available)[:12]}")
        return override
    for name in PREFERRED_FONTS:
        if name in available:
            return name
    return "sans-serif"


def apply_uno_style(font_family: str) -> None:
    """Configure pure upright static Type-42 typography and high-contrast strokes."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [font_family],
        "text.hinting": "none",
        "text.parse_math": False,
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
        "axes.linewidth": 0.85,
        "axes.labelcolor": INK_PRIMARY,
        "axes.titlesize": 7.45,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK_PRIMARY,
        "axes.labelsize": 6.80,
        "xtick.color": INK_SECONDARY,
        "ytick.color": INK_SECONDARY,
        "xtick.labelsize": 6.40,
        "ytick.labelsize": 6.40,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.fontsize": 6.35,
    })


def load_summary(data_dir: Path, run_name: str) -> dict:
    """Load summary.json from either <data_dir>/<run>/summary.json or flat layout."""
    candidates = [
        data_dir / run_name / "summary.json",
        data_dir / f"{run_name}.summary.json",
    ]
    for path in candidates:
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"Could not find summary.json for {run_name!r} in {data_dir}")


def rounded_rect_patch_pt(
    ax: plt.Axes,
    cx_data: float,
    cy_data: float,
    width_pt: float,
    height_pt: float,
    radius_pt: float,
    *,
    facecolor: str = "white",
    edgecolor: str = CALLOUT_EDGE,
    linewidth: float = 0.80,
    zorder: float = 5.0,
) -> tuple[mpatches.PathPatch, tuple[float, float, float, float]]:
    """Draw an exact-bounds cubic-Bezier rounded box sized strictly in physical pt.

    Returns the patch and its (x0, y0, x1, y1) bounds in display pixels.
    """
    fig = ax.figure
    dpi = float(fig.dpi)
    px_per_pt = dpi / 72.0

    cx_disp, cy_disp = ax.transData.transform((cx_data, cy_data))
    w_px = width_pt * px_per_pt
    h_px = height_pt * px_per_pt
    r_px = min(radius_pt * px_per_pt, 0.45 * min(w_px, h_px))
    k = 0.5522847498 * r_px

    x0 = cx_disp - 0.5 * w_px
    x1 = cx_disp + 0.5 * w_px
    y0 = cy_disp - 0.5 * h_px
    y1 = cy_disp + 0.5 * h_px

    verts = [
        (x0 + r_px, y0),
        (x1 - r_px, y0),
        (x1 - r_px + k, y0), (x1, y0 + r_px - k), (x1, y0 + r_px),
        (x1, y1 - r_px),
        (x1, y1 - r_px + k), (x1 - r_px + k, y1), (x1 - r_px, y1),
        (x0 + r_px, y1),
        (x0 + r_px - k, y1), (x0, y1 - r_px + k), (x0, y1 - r_px),
        (x0, y0 + r_px),
        (x0, y0 + r_px - k), (x0 + r_px - k, y0), (x0 + r_px, y0),
    ]
    codes = [
        mpath.Path.MOVETO,
        mpath.Path.LINETO,
        mpath.Path.CURVE4, mpath.Path.CURVE4, mpath.Path.CURVE4,
        mpath.Path.LINETO,
        mpath.Path.CURVE4, mpath.Path.CURVE4, mpath.Path.CURVE4,
        mpath.Path.LINETO,
        mpath.Path.CURVE4, mpath.Path.CURVE4, mpath.Path.CURVE4,
        mpath.Path.LINETO,
        mpath.Path.CURVE4, mpath.Path.CURVE4, mpath.Path.CURVE4,
    ]
    path_disp = mpath.Path(verts, codes)
    path_trans = mpath.Path(ax.figure.transFigure.inverted().transform(path_disp.vertices), path_disp.codes)
    patch = mpatches.PathPatch(
        path_trans,
        transform=fig.transFigure,
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        alpha=1.0,
        zorder=zorder,
        clip_on=False,
    )
    ax.add_patch(patch)
    return patch, (x0, y0, x1, y1)


def draw_horizontal_keynote_arrow(
    ax: plt.Axes,
    x_start_disp: float,
    x_target_data: float,
    y_data: float,
    *,
    tip_gap_pt: float = 3.8,
    head_len_pt: float = 4.6,
    head_w_pt: float = 4.3,
    lw: float = 1.05,
    color: str = INK_PRIMARY,
    halo_lw: float = 2.3,
    zorder: float = 5.3,
) -> tuple[float, float]:
    """Draw a horizontal isotropic display-space arrow ending tip_gap_pt before target."""
    fig = ax.figure
    px_per_pt = float(fig.dpi) / 72.0
    x_end_disp, y_disp = ax.transData.transform((x_target_data, y_data))
    tip_x = x_end_disp - tip_gap_pt * px_per_pt
    head_len_px = head_len_pt * px_per_pt
    head_half_w_px = 0.5 * head_w_pt * px_per_pt
    shaft_end_x = tip_x - head_len_px * 0.85

    inv_fig = fig.transFigure.inverted()
    if halo_lw > 0:
        p0, p1 = inv_fig.transform([(x_start_disp + 0.5 * px_per_pt, y_disp), (shaft_end_x, y_disp)])
        ax.add_line(mlines.Line2D(
            [p0[0], p1[0]], [p0[1], p1[1]],
            transform=fig.transFigure,
            color="white",
            linewidth=halo_lw,
            solid_capstyle="butt",
            zorder=zorder - 0.1,
            clip_on=False,
        ))
    p0, p1 = inv_fig.transform([(x_start_disp, y_disp), (shaft_end_x, y_disp)])
    ax.add_line(mlines.Line2D(
        [p0[0], p1[0]], [p0[1], p1[1]],
        transform=fig.transFigure,
        color=color,
        linewidth=lw,
        solid_capstyle="butt",
        zorder=zorder,
        clip_on=False,
    ))
    tri_disp = [
        (tip_x, y_disp),
        (tip_x - head_len_px, y_disp + head_half_w_px),
        (tip_x - head_len_px, y_disp - head_half_w_px),
    ]
    tri_fig = inv_fig.transform(tri_disp)
    ax.add_patch(mpatches.Polygon(
        tri_fig,
        closed=True,
        transform=fig.transFigure,
        facecolor=color,
        edgecolor="none",
        zorder=zorder + 0.1,
        clip_on=False,
    ))
    return x_start_disp, tip_x


def build_figure(data_dir: Path, font_family: str) -> tuple[plt.Figure, list[dict]]:
    """Construct the 2x2 Ridge Lens figure and collect geometry audit metrics."""
    apply_uno_style(font_family)

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.45), dpi=300, sharex=True, sharey=True)
    fig.subplots_adjust(left=0.068, right=0.985, bottom=0.088, top=0.838, wspace=0.095, hspace=0.225)
    fig.patch.set_facecolor("white")
    fig.patch.set_alpha(1.0)

    y_min, y_max = 0.0, 11.2
    x_min, x_max = -1.0, 36.8
    xticks = [0, 6, 12, 18, 22, 27, 31, 36]
    yticks = [0, 2, 4, 6, 8, 10]
    knee_layer = 22
    split_layer = 31

    panel_records: list[dict] = []
    for idx, (ax, (run_name, title)) in enumerate(zip(axes.flat, PANEL_SPECS)):
        summary = load_summary(data_dir, run_name)
        meta = summary["metadata"]
        layers_data = summary["layers"]
        shuf_kls = summary["sanity_checks"]["shuffled_target_negative_control"]["shuffled_kls"]

        xs = np.array([int(r["layer"]) for r in layers_data], dtype=float)
        raw_kl = np.array([float(r["raw_logit_lens_kl"]) for r in layers_data], dtype=float)
        ridge_kl = np.array([float(r["ridge_kl"]) for r in layers_data], dtype=float)
        cal_kl = np.array([float(r["cal_ridge_kl"]) for r in layers_data], dtype=float)
        bigram_kl = float(meta["bigram_kl"])
        num_layers = int(meta["num_layers"])

        row_l0 = layers_data[0]
        row_l22 = layers_data[knee_layer]
        row_l31 = layers_data[split_layer]
        l0_raw = float(row_l0["raw_logit_lens_kl"])
        l22_cal = float(row_l22["cal_ridge_kl"])
        l31_cal = float(row_l31["cal_ridge_kl"])
        l31_top1_pct = float(row_l31["cal_ridge_top1"]) * 100.0

        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_xticks(xticks)
        ax.set_yticks(yticks)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", color=GRID_COLOR, linewidth=0.55, zorder=0)
        ax.set_axisbelow(True)

        # Shaded 5L fast-decoder region and split/knee reference lines
        ax.axvspan(split_layer, num_layers, facecolor=COL_SPLIT_BG, edgecolor="none", alpha=1.0, zorder=0.4)
        ax.axvline(knee_layer, color=COL_KNEE, linestyle=":", linewidth=1.25, zorder=1.6)
        ax.axvline(split_layer, color=COL_SPLIT, linestyle="--", linewidth=1.15, zorder=1.6)

        # Curves
        ax.axhline(bigram_kl, color=COL_BIGRAM, linestyle="--", linewidth=1.10, zorder=2.0)
        ax.plot(np.arange(len(shuf_kls)), shuf_kls, color=COL_SHUF, linestyle=":", linewidth=1.35, zorder=2.5)
        ax.plot(xs, raw_kl, color=COL_RAW, linestyle="-.", linewidth=1.35, zorder=3.0)
        ax.plot(xs, ridge_kl, color=COL_RIDGE, linestyle="-", linewidth=1.35, zorder=3.5)
        ax.plot(xs, cal_kl, color=COL_CAL, linestyle="-", linewidth=2.15, zorder=4.0)

        # Key milestone markers
        ax.plot(
            [knee_layer], [l22_cal],
            marker="o", markersize=4.8,
            markerfacecolor="white", markeredgecolor=COL_KNEE, markeredgewidth=1.45,
            linestyle="none", zorder=6.0,
        )
        ax.plot(
            [split_layer], [l31_cal],
            marker="o", markersize=5.0,
            markerfacecolor=COL_CAL, markeredgecolor="white", markeredgewidth=0.95,
            linestyle="none", zorder=6.2,
        )

        # Title & axis labels
        ax.set_title(title, fontsize=7.45, fontweight="bold", color=INK_PRIMARY, pad=5.0)
        if idx in (0, 2):
            ax.set_ylabel("Forward KL to Final Layer (nats)", fontsize=6.80, color=INK_PRIMARY, labelpad=4.0)
        if idx in (2, 3):
            ax.set_xlabel("Layer Index i", fontsize=6.80, color=INK_PRIMARY, labelpad=3.5)
        ax.tick_params(axis="x", which="both", labelbottom=(idx in (2, 3)))

        # In-plot labels
        ax.text(
            0.032, 0.905,
            f"Raw Logit Lens\n(L0 = {l0_raw:.0f} nats)",
            transform=ax.transAxes,
            ha="left", va="top",
            fontsize=5.75, color=COL_RAW, linespacing=1.18, zorder=4.5,
        )
        ax.text(
            knee_layer + 0.65, 10.62,
            "L22 Knee",
            ha="left", va="top",
            fontsize=5.75, fontweight="bold", color=COL_KNEE, zorder=4.5,
        )
        ax.text(
            0.5 * (split_layer + num_layers), 10.62,
            "5L Dec",
            ha="center", va="top",
            fontsize=5.75, fontweight="bold", color=COL_SPLIT, zorder=4.5,
        )

        panel_records.append({
            "ax": ax,
            "run_name": run_name,
            "xs": xs,
            "cal_kl": cal_kl,
            "ridge_kl": ridge_kl,
            "raw_kl": raw_kl,
            "shuf_kls": np.asarray(shuf_kls, dtype=float),
            "bigram_kl": bigram_kl,
            "l22_cal": l22_cal,
            "l31_cal": l31_cal,
            "l31_top1_pct": l31_top1_pct,
        })

    # Shared top legend (3 columns x 2 rows)
    legend_handles = [
        mlines.Line2D([], [], color=COL_CAL, lw=2.15, ls="-", label="Temp-Cal Ridge Lens"),
        mlines.Line2D([], [], color=COL_RIDGE, lw=1.35, ls="-", label="Residual Ridge Lens"),
        mlines.Line2D([], [], color=COL_RAW, lw=1.35, ls="-.", label="Raw Unit-RMS Logit Lens"),
        mlines.Line2D([], [], color=COL_BIGRAM, lw=1.10, ls="--", label="Layer-0 Bigram Baseline"),
        mlines.Line2D([], [], color=COL_SHUF, lw=1.35, ls=":", label="Shuffled-Target Control"),
        mpatches.Patch(facecolor=COL_SPLIT_BG, edgecolor=COL_SPLIT, lw=0.85, ls="--", label="31/5 Split (5L Fast Decoder)"),
    ]
    legend = fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.525, 0.978),
        ncol=3,
        frameon=True,
        facecolor="#FAFBFC",
        edgecolor=LEGEND_EDGE,
        framealpha=1.0,
        borderpad=0.38,
        labelspacing=0.28,
        columnspacing=1.15,
        handlelength=1.65,
        handletextpad=0.45,
        fontsize=6.35,
    )
    legend.get_frame().set_linewidth(0.70)

    # Draw canvas once so exact data<->display transforms are finalized before adding callouts
    fig.canvas.draw()
    px_per_pt = float(fig.dpi) / 72.0

    audit_results: list[dict] = []
    box_center_x = 12.6
    box_w_pt = 50.5
    box_h_pt = 16.0
    box_r_pt = 2.9

    for rec in panel_records:
        ax = rec["ax"]
        l31_cal = rec["l31_cal"]
        l31_top1_pct = rec["l31_top1_pct"]

        # Place box cleanly above x-axis while keeping arrow strictly horizontal on straight right edge
        # and keeping top edge well below the cal_ridge_kl curve.
        min_box_y_data = 0.96
        box_center_y = max(l31_cal, min_box_y_data)

        _, (bx0, by0, bx1, by1) = rounded_rect_patch_pt(
            ax, box_center_x, box_center_y, box_w_pt, box_h_pt, box_r_pt,
            facecolor="white", edgecolor=CALLOUT_EDGE, linewidth=0.80, zorder=5.0,
        )

        inv_fig = fig.transFigure.inverted()
        cx_disp = 0.5 * (bx0 + bx1)
        cy_disp = 0.5 * (by0 + by1)
        tx1, ty1 = inv_fig.transform((cx_disp, cy_disp + 2.9 * px_per_pt))
        tx2, ty2 = inv_fig.transform((cx_disp, cy_disp - 3.3 * px_per_pt))

        ax.text(
            tx1, ty1,
            f"L31: {l31_cal:.2f} nats",
            transform=fig.transFigure,
            ha="center", va="center",
            fontsize=6.15, fontweight="bold", color=INK_PRIMARY,
            zorder=5.4, clip_on=False,
        )
        ax.text(
            tx2, ty2,
            f"Top-1 = {l31_top1_pct:.0f}%",
            transform=fig.transFigure,
            ha="center", va="center",
            fontsize=5.75, color=INK_SECONDARY,
            zorder=5.4, clip_on=False,
        )

        # Horizontal arrow from box right edge to L31 marker
        _, arrow_y_disp = ax.transData.transform((split_layer, l31_cal))
        arrow_start_x, arrow_tip_x = draw_horizontal_keynote_arrow(
            ax, bx1, split_layer, l31_cal,
            tip_gap_pt=3.6, head_len_pt=4.5, head_w_pt=4.2,
            lw=1.05, color=INK_PRIMARY, halo_lw=2.4, zorder=5.3,
        )

        # Programmatic clearance checks in both data units and physical pt
        box_x0_data, box_y0_data = ax.transData.inverted().transform((bx0, by0))
        box_x1_data, box_y1_data = ax.transData.inverted().transform((bx1, by1))
        x22_disp, _ = ax.transData.transform((knee_layer, l31_cal))
        gap_to_x22_pt = (x22_disp - bx1) / px_per_pt
        gap_to_x22_data = knee_layer - box_x1_data

        # Curve clearance over box x span
        mask = (rec["xs"] >= np.floor(box_x0_data)) & (rec["xs"] <= np.ceil(box_x1_data))
        min_curve_y = float(np.min(rec["cal_kl"][mask]))
        _, min_curve_disp = ax.transData.transform((box_center_x, min_curve_y))
        gap_to_curve_pt = (min_curve_disp - by1) / px_per_pt

        # Straight vertical right edge clearance for arrow anchor
        arrow_above_corner_pt = (arrow_y_disp - (by0 + box_r_pt * px_per_pt)) / px_per_pt
        arrow_below_corner_pt = ((by1 - box_r_pt * px_per_pt) - arrow_y_disp) / px_per_pt

        # Verify L22 marker clearance from arrow
        _, l22_disp_y = ax.transData.transform((knee_layer, rec["l22_cal"]))
        arrow_to_l22_marker_pt = (l22_disp_y - arrow_y_disp) / px_per_pt

        # Verify bottom gap above x-axis
        _, y0_axis_disp = ax.transData.transform((box_center_x, 0.0))
        gap_to_xaxis_pt = (by0 - y0_axis_disp) / px_per_pt

        audit_results.append({
            "run_name": rec["run_name"],
            "l31_cal": round(l31_cal, 4),
            "l31_top1_pct": round(l31_top1_pct, 2),
            "box_x_data": (round(float(box_x0_data), 2), round(float(box_x1_data), 2)),
            "box_y_data": (round(float(box_y0_data), 2), round(float(box_y1_data), 2)),
            "gap_to_x22_data": round(float(gap_to_x22_data), 2),
            "gap_to_x22_pt": round(float(gap_to_x22_pt), 2),
            "gap_to_curve_pt": round(float(gap_to_curve_pt), 2),
            "gap_to_xaxis_pt": round(float(gap_to_xaxis_pt), 2),
            "arrow_above_bottom_corner_pt": round(float(arrow_above_corner_pt), 2),
            "arrow_below_top_corner_pt": round(float(arrow_below_corner_pt), 2),
            "arrow_to_l22_marker_pt": round(float(arrow_to_l22_marker_pt), 2),
        })

    return fig, audit_results


def check_audit(audit_results: list[dict]) -> None:
    """Assert strict geometric clearance invariants for every panel."""
    for r in audit_results:
        assert r["box_x_data"][1] <= 19.5, f"{r['run_name']}: box right edge {r['box_x_data'][1]} > 19.5"
        assert r["gap_to_x22_pt"] >= 18.0, f"{r['run_name']}: gap_to_x22_pt={r['gap_to_x22_pt']}"
        assert r["gap_to_curve_pt"] >= 3.5, f"{r['run_name']}: gap_to_curve_pt={r['gap_to_curve_pt']}"
        assert r["gap_to_xaxis_pt"] >= 1.2, f"{r['run_name']}: gap_to_xaxis_pt={r['gap_to_xaxis_pt']}"
        assert r["arrow_above_bottom_corner_pt"] >= 0.5, f"{r['run_name']}: arrow touches bottom corner"
        assert r["arrow_below_top_corner_pt"] >= 0.5, f"{r['run_name']}: arrow touches top corner"
        assert r["arrow_to_l22_marker_pt"] >= 10.0, f"{r['run_name']}: arrow too close to L22 marker"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    default_dir = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description="Generate Uno/Type-42 2x2 Ridge Lens figure.")
    p.add_argument("--data-dir", type=Path, default=default_dir, help="Directory holding summary.json files.")
    p.add_argument("--out-prefix", type=Path, default=None, help="Output prefix without extension (writes .png and .pdf).")
    p.add_argument("--dpi", type=int, default=300, help="PNG output DPI.")
    p.add_argument("--font", type=str, default=None, help="Optional explicit sans-serif font family.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    data_dir = args.data_dir.resolve()
    out_prefix = (args.out_prefix if args.out_prefix is not None else data_dir / "ridge_lens_qwen3_4b_2x2").resolve()
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    font_family = select_sans_font(args.font)
    fig, audit_results = build_figure(data_dir, font_family)
    check_audit(audit_results)

    png_path = out_prefix.with_suffix(".png")
    pdf_path = out_prefix.with_suffix(".pdf")
    fig.savefig(png_path, dpi=args.dpi, facecolor="white", edgecolor="white", transparent=False)
    fig.savefig(pdf_path, facecolor="white", edgecolor="white", transparent=False)
    plt.close(fig)

    print(f"font={font_family}")
    print(f"saved_png={png_path} ({png_path.stat().st_size} bytes)")
    print(f"saved_pdf={pdf_path} ({pdf_path.stat().st_size} bytes)")
    for row in audit_results:
        print("audit:", json.dumps(row))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
