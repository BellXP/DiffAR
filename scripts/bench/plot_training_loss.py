#!/usr/bin/env python
"""Plot training loss curves from Megatron DiffAR train logs."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ITER_RE = re.compile(r"iteration\s+(\d+)/")
LM_LOSS_RE = re.compile(r"lm loss:\s+([\d.E+-]+)")
CLEAN_STREAM_LOSS_RE = re.compile(r"diffar clean stream loss:\s+([\d.E+-]+)")
NOISY_STREAM_LOSS_RE = re.compile(r"diffar noisy stream loss:\s+([\d.E+-]+)")

LOSS_KINDS = frozenset({"lm", "clean_stream", "noisy_stream"})
LOSS_LABELS = {
    "lm": "lm loss",
    "clean_stream": "clean stream loss",
    "noisy_stream": "noisy stream loss",
}

DEFAULT_RUNS = (
    ("prefix-cl", "diffar_1b_e9d10_s128_prefix-cl", "lm"),
    ("prefix-cs-ar_w1c1n", "diffar_1b_e9d10_s128_prefix-cs-ar_w1c1n", "noisy_stream"),
    ("prefix-cs", "diffar_1b_e9d10_s128_prefix-cs", "lm"),
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--checkpoint-root",
        type=Path,
        default=Path("out"),
        help="Root directory containing run subfolders (default: out)",
    )
    p.add_argument(
        "--run",
        action="append",
        metavar="LABEL=DIR:LOSS",
        help=(
            "Repeatable. DIR is run folder name under checkpoint-root; "
            "LOSS is 'lm', 'clean_stream', or 'noisy_stream'. "
            "Example: --run prefix-cl=diffar_1b_e9d10_s128_prefix-cl:lm"
        ),
    )
    p.add_argument("--output-png", type=Path, required=True)
    p.add_argument(
        "--output-diff-png",
        type=Path,
        default=None,
        help="Loss-difference figure path (default: <output-png stem>_diff.png)",
    )
    p.add_argument(
        "--baseline",
        default="apcs",
        help="Run label used as baseline for the difference plot (default: apcs)",
    )
    p.add_argument("--title", default="Training loss vs. iteration")
    p.add_argument(
        "--diff-title",
        default=None,
        help="Title for difference plot (default: Loss difference vs. <baseline>)",
    )
    return p.parse_args()


def _parse_run_spec(spec: str) -> tuple[str, str, str]:
    label, rest = spec.split("=", 1)
    label = label.strip()
    if ":" not in rest:
        raise argparse.ArgumentTypeError(
            f"expected LABEL=DIR:LOSS, got {spec!r} (missing :lm, :clean_stream, or :noisy_stream)"
        )
    run_dir, loss_kind = rest.rsplit(":", 1)
    run_dir = run_dir.strip()
    loss_kind = loss_kind.strip()
    if loss_kind not in LOSS_KINDS:
        raise argparse.ArgumentTypeError(
            f"loss kind must be one of {sorted(LOSS_KINDS)}, got {loss_kind!r}"
        )
    if not label or not run_dir:
        raise argparse.ArgumentTypeError(spec)
    return label, run_dir, loss_kind


def _loss_pattern(loss_kind: str) -> re.Pattern[str]:
    if loss_kind == "lm":
        return LM_LOSS_RE
    if loss_kind == "clean_stream":
        return CLEAN_STREAM_LOSS_RE
    return NOISY_STREAM_LOSS_RE


def parse_train_logs(log_dir: Path, loss_kind: str) -> dict[int, float]:
    """Parse all train_*.log files; later files override duplicate iterations."""
    loss_re = _loss_pattern(loss_kind)
    points: dict[int, float] = {}

    for log_path in sorted(log_dir.glob("train_*.log")):
        with log_path.open(encoding="utf-8", errors="replace") as fh:
            for line in fh:
                iter_m = ITER_RE.search(line)
                loss_m = loss_re.search(line)
                if iter_m is None or loss_m is None:
                    continue
                iteration = int(iter_m.group(1))
                points[iteration] = float(loss_m.group(1))

    if not points:
        raise ValueError(f"no {loss_kind} loss points found in {log_dir}")
    return points


def _loss_diff(
    baseline: dict[int, float], other: dict[int, float]
) -> tuple[list[int], list[float]]:
    common = sorted(set(baseline) & set(other))
    return common, [other[i] - baseline[i] for i in common]


def _load_series(
    checkpoint_root: Path, runs: tuple[tuple[str, str, str], ...]
) -> dict[str, tuple[dict[int, float], str]]:
    series: dict[str, tuple[dict[int, float], str]] = {}
    for label, run_dir, loss_kind in runs:
        log_dir = checkpoint_root / run_dir / "logs"
        if not log_dir.is_dir():
            raise FileNotFoundError(f"missing logs directory: {log_dir}")
        series[label] = (parse_train_logs(log_dir, loss_kind), loss_kind)
    return series


def main() -> None:
    args = parse_args()
    if args.run:
        runs = tuple(_parse_run_spec(spec) for spec in args.run)
    else:
        runs = DEFAULT_RUNS

    series = _load_series(args.checkpoint_root, runs)
    args.output_png.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(9, 5.5))
    for label, (points, loss_kind) in series.items():
        iterations = sorted(points)
        losses = [points[i] for i in iterations]
        loss_name = LOSS_LABELS[loss_kind]
        plt.plot(iterations, losses, label=f"{label} ({loss_name})", linewidth=1.5)

    plt.xlabel("Iteration")
    plt.ylabel("Loss")
    plt.ylim(top=3)
    plt.title(args.title)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.output_png, dpi=200)
    print(f"wrote {args.output_png}")

    if args.baseline not in series:
        raise ValueError(
            f"baseline {args.baseline!r} not in runs: {sorted(series)}"
        )
    baseline_points, _ = series[args.baseline]
    diff_path = args.output_diff_png or args.output_png.with_name(
        f"{args.output_png.stem}_diff{args.output_png.suffix}"
    )

    plt.figure(figsize=(9, 5.5))
    for label, (points, loss_kind) in series.items():
        if label == args.baseline:
            continue
        iterations, diffs = _loss_diff(baseline_points, points)
        if not iterations:
            continue
        loss_name = LOSS_LABELS[loss_kind]
        plt.plot(
            iterations,
            diffs,
            label=f"{label} - {args.baseline} ({loss_name})",
            linewidth=1.5,
        )

    plt.axhline(0.0, color="black", linewidth=0.8, linestyle="-", alpha=0.5)
    plt.xlabel("Iteration")
    plt.ylim(-0.2, 0.2)
    plt.ylabel(f"Loss difference (vs. {args.baseline})")
    plt.title(args.diff_title or f"Loss difference vs. {args.baseline}")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(diff_path, dpi=200)
    print(f"wrote {diff_path}")


if __name__ == "__main__":
    main()
