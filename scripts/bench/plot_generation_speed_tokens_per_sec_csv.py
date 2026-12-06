#!/usr/bin/env python
"""Plot tokens_per_sec vs. length from a combined generation-speed CSV."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-csv", required=True)
    p.add_argument(
        "--output-png",
        default=None,
        help="defaults to same dir as CSV with suffix _tokens_per_sec.png",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    path = Path(args.input_csv)
    by_label: dict[str, list[tuple[int, float]]] = defaultdict(list)

    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            label = row["label"].strip()
            length = int(row["length"])
            tps = float(row["tokens_per_sec"])
            by_label[label].append((length, tps))

    for pts in by_label.values():
        pts.sort(key=lambda x: x[0])

    plt.figure(figsize=(8, 5))
    for label, pts in sorted(by_label.items()):
        lengths, tps = zip(*pts, strict=True)
        plt.plot(lengths, tps, marker="o", linewidth=2, markersize=5, label=label)

    plt.xlabel("Generated tokens (length)")
    plt.ylabel("Tokens per second")
    plt.title("Generation throughput vs. output length")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()

    out = (
        Path(args.output_png)
        if args.output_png
        else path.with_name(path.stem + "_tokens_per_sec.png")
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=200)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
