#!/usr/bin/env python
"""Plot generation speed benchmark JSON files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot generation benchmark results.")
    parser.add_argument("--input-json", action="append", required=True)
    parser.add_argument("--output-png", required=True)
    parser.add_argument("--output-csv", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = []
    plt.figure(figsize=(8, 5))
    for input_path in args.input_json:
        payload = json.loads(Path(input_path).read_text(encoding="utf-8"))
        label = payload["label"]
        lengths = [row["length"] for row in payload["results"]]
        means = [row["mean_sec"] for row in payload["results"]]
        plt.plot(lengths, means, marker="o", label=label)
        for row in payload["results"]:
            rows.append(
                {
                    "label": label,
                    "length": row["length"],
                    "mean_sec": row["mean_sec"],
                    "median_sec": row["median_sec"],
                    "tokens_per_sec": row["tokens_per_sec"],
                }
            )

    plt.xlabel("Generated tokens")
    plt.ylabel("Generation time (seconds)")
    plt.title("Generation Time vs. Output Length")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()

    output_png = Path(args.output_png)
    output_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_png, dpi=200)

    if args.output_csv:
        output_csv = Path(args.output_csv)
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        lines = ["label,length,mean_sec,median_sec,tokens_per_sec"]
        for row in rows:
            lines.append(
                f"{row['label']},{row['length']},{row['mean_sec']},"
                f"{row['median_sec']},{row['tokens_per_sec']}"
            )
        output_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Wrote plot to {output_png}")
    if args.output_csv:
        print(f"Wrote CSV to {args.output_csv}")


if __name__ == "__main__":
    main()
