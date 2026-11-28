#!/usr/bin/env python3
"""Summarize token counts for Megatron indexed dataset prefixes."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np


def add_megatron_to_path(megatron_path: str) -> None:
    if not megatron_path:
        raise SystemExit("Set MEGATRON_PATH (or MEGATRON_ROOT) to the Megatron-LM checkout (see README Path mapping)")
    path = os.path.abspath(megatron_path)
    if path not in sys.path:
        sys.path.insert(0, path)


def discover_prefixes(data_root: str) -> list[str]:
    prefixes: list[str] = []
    for idx_path in Path(data_root).rglob("*.idx"):
        prefix = str(idx_path)[:-4]
        if Path(prefix + ".bin").exists():
            prefixes.append(prefix)
    return sorted(prefixes)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", help="Indexed prefixes or directories containing .idx/.bin files.")
    parser.add_argument("--megatron-path", default=os.environ.get("MEGATRON_PATH") or os.environ.get("MEGATRON_ROOT") or str(Path(__file__).resolve().parents[2] / "third_party" / "Megatron-LM"))
    parser.add_argument("--thresholds", type=int, nargs="+", default=[4096, 8192])
    parser.add_argument("--output-json", default="")
    return parser.parse_args()


def percentile_from_histogram(histogram: dict[int, int], q: float) -> int:
    total = sum(histogram.values())
    if total <= 0:
        return 0
    target = max(1, int(round((total - 1) * q)) + 1)
    cumulative = 0
    for length, count in sorted(histogram.items()):
        cumulative += count
        if cumulative >= target:
            return int(length)
    return int(max(histogram))


def summarize_lengths(histogram: dict[int, int], total_tokens: int, thresholds: list[int]) -> dict[str, object]:
    documents = sum(histogram.values())
    max_length = max(histogram) if histogram else 0
    summary: dict[str, object] = {
        "documents": int(documents),
        "tokens": int(total_tokens),
        "mean": total_tokens / documents if documents else 0.0,
        "p50": percentile_from_histogram(histogram, 0.50),
        "p90": percentile_from_histogram(histogram, 0.90),
        "p95": percentile_from_histogram(histogram, 0.95),
        "p99": percentile_from_histogram(histogram, 0.99),
        "p999": percentile_from_histogram(histogram, 0.999),
        "max": int(max_length),
        "thresholds": {},
    }
    threshold_payload = {}
    for threshold in thresholds:
        docs = 0
        tokens = 0
        for length, count in histogram.items():
            if length > threshold:
                docs += count
                tokens += length * count
        threshold_payload[str(threshold)] = {
            "documents_above": int(docs),
            "document_fraction_above": docs / documents if documents else 0.0,
            "tokens_in_above_documents": int(tokens),
            "token_fraction_in_above_documents": tokens / total_tokens if total_tokens else 0.0,
        }
    summary["thresholds"] = threshold_payload
    return summary


def main() -> None:
    args = parse_args()
    add_megatron_to_path(args.megatron_path)
    from megatron.core.datasets.indexed_dataset import MMapIndexedDataset

    prefixes: list[str] = []
    for path in args.paths:
        if Path(path).is_dir():
            prefixes.extend(discover_prefixes(path))
        elif path.endswith(".idx"):
            prefixes.append(path[:-4])
        elif path.endswith(".bin"):
            prefixes.append(path[:-4])
        else:
            prefixes.append(path)
    prefixes = sorted(dict.fromkeys(prefixes))
    if not prefixes:
        raise SystemExit("No indexed dataset prefixes found.")

    shards = []
    total_tokens = 0
    total_documents = 0
    global_histogram: dict[int, int] = {}
    for prefix in prefixes:
        dataset = MMapIndexedDataset(prefix, mmap=True)
        lengths = np.asarray(dataset.sequence_lengths, dtype=np.int64)
        tokens = int(lengths.sum())
        documents = int(dataset.document_indices.shape[0] - 1)
        unique_lengths, unique_counts = np.unique(lengths, return_counts=True)
        shard_histogram = {
            int(length): int(count) for length, count in zip(unique_lengths, unique_counts, strict=True)
        }
        for length, count in shard_histogram.items():
            global_histogram[length] = global_histogram.get(length, 0) + count
        total_tokens += tokens
        total_documents += documents
        shards.append(
            {
                "prefix": prefix,
                "tokens": tokens,
                "documents": documents,
                "length_summary": summarize_lengths(shard_histogram, tokens, args.thresholds),
            }
        )

    result = {
        "prefix_count": len(prefixes),
        "tokens": total_tokens,
        "documents": total_documents,
        "length_summary": summarize_lengths(global_histogram, total_tokens, args.thresholds),
        "shards": shards,
    }
    text = json.dumps(result, indent=2, sort_keys=True)
    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_json).write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
