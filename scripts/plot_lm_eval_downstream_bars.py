#!/usr/bin/env python
"""Grouped bar chart: lm-eval `results` accuracy per task, multiple runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Common primary tasks from multi-benchmark JSON; excludes MMLU aggregate and subtasks.
DEFAULT_TASK_ORDER = (
    "hellaswag",
    "piqa",
    "winogrande",
    "arc_challenge",
    "openbookqa",
    "arc_easy",
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--run",
        action="append",
        metavar="LABEL=PATH",
        required=True,
        help="Repeatable. Example: --run GPT=/path/results.json",
    )
    p.add_argument("--output-png", required=True)
    p.add_argument(
        "--tasks",
        default=",".join(DEFAULT_TASK_ORDER),
        help=f"Comma-separated task names (default: {','.join(DEFAULT_TASK_ORDER)})",
    )
    return p.parse_args()


def _split_run(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        raise argparse.ArgumentTypeError(f"expected LABEL=PATH, got {spec!r}")
    label, path = spec.split("=", 1)
    label = label.strip()
    path = Path(path.strip())
    if not label:
        raise argparse.ArgumentTypeError(spec)
    return label, path


def _accuracy(task_result: dict) -> tuple[float, str]:
    """Prefer normalized acc when reported (standard for Hellaswag / PIQA / ARC / OBQA)."""
    if "acc_norm,none" in task_result:
        return float(task_result["acc_norm,none"]), "acc_norm"
    if "acc,none" in task_result:
        return float(task_result["acc,none"]), "acc"
    raise KeyError("no acc,none or acc_norm,none")


def main() -> None:
    args = parse_args()
    tasks = tuple(t.strip() for t in args.tasks.split(",") if t.strip())
    runs = [_split_run(s) for s in args.run]

    series: dict[str, dict[str, float]] = {}
    for label, json_path in runs:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        block = payload.get("results")
        if not isinstance(block, dict):
            raise ValueError(f"{json_path}: missing results dict")

        vals: dict[str, float] = {}
        for t in tasks:
            if t not in block:
                raise KeyError(f"{json_path}: results missing task {t!r}")
            vals[t], _ = _accuracy(block[t])
        series[label] = vals

    x = np.arange(len(tasks))
    n = len(series)
    width = 0.8 / max(n, 1)

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, (label, vals) in enumerate(series.items()):
        offset = width * (i - (n - 1) / 2)
        heights = [vals[t] for t in tasks]
        ax.bar(x + offset, heights, width, label=label)

    ax.set_xticks(x, [t.replace("_", " ") for t in tasks], rotation=20, ha="right")
    ax.set_ylabel("Accuracy (acc_norm when available, else acc)")
    ax.set_title("Downstream benchmarks (lm-eval)")
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=9)

    plt.tight_layout()
    out = Path(args.output_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=200)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
