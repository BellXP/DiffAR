#!/usr/bin/env python3
"""Profile Dolmino document token lengths with the DeepSeek-V3 tokenizer."""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

try:
    from transformers import AutoTokenizer, PreTrainedTokenizerFast
except ModuleNotFoundError as exc:  # pragma: no cover - environment guard
    raise SystemExit("Missing dependency: transformers. Activate the training environment first.") from exc

from dolmino_stream import DEFAULT_FILE_REGEX, infer_source_from_path, iter_rows, list_zst_files


DEFAULT_DATASET = "allenai/dolma3_dolmino_mix-100B-1125"
DEFAULT_TOKENIZER = os.environ.get("TOKENIZER_MODEL", "")
CANARY_TEXT = "The capital of France is"
CANARY_IDS = [671, 6102, 294, 8760, 344]


@dataclass
class LengthStats:
    lengths: list[int] = field(default_factory=list)
    total_tokens: int = 0
    documents: int = 0
    above_doc_counts: dict[int, int] = field(default_factory=lambda: defaultdict(int))
    above_token_counts: dict[int, int] = field(default_factory=lambda: defaultdict(int))

    def add(self, length: int, thresholds: Iterable[int]) -> None:
        self.lengths.append(length)
        self.total_tokens += length
        self.documents += 1
        for threshold in thresholds:
            if length > threshold:
                self.above_doc_counts[threshold] += 1
                self.above_token_counts[threshold] += length


def _extract_added_token_content(value: object) -> str | None:
    if isinstance(value, dict):
        content = value.get("content")
        return str(content) if content is not None else None
    return str(value) if value is not None else None


def _prefer_raw_tokenizer_json(tokenizer_path: str) -> bool:
    path = Path(tokenizer_path)
    tokenizer_json = path / "tokenizer.json"
    tokenizer_config = path / "tokenizer_config.json"
    if not tokenizer_json.exists() or not tokenizer_config.exists():
        return False

    try:
        cfg = json.loads(tokenizer_config.read_text(encoding="utf-8"))
        tok = json.loads(tokenizer_json.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False

    return (
        cfg.get("tokenizer_class") in {"LlamaTokenizer", "LlamaTokenizerFast"}
        and tok.get("model", {}).get("type") == "BPE"
        and tok.get("decoder", {}).get("type") == "ByteLevel"
    )


def load_deepseek_tokenizer(tokenizer_path: str):
    """Match Megatron's patched local DeepSeek tokenizer behavior."""
    if not tokenizer_path:
        raise SystemExit("Set TOKENIZER_MODEL to the DeepSeek-V3 tokenizer snapshot directory (see README Path mapping)")
    if _prefer_raw_tokenizer_json(tokenizer_path):
        path = Path(tokenizer_path)
        cfg = json.loads((path / "tokenizer_config.json").read_text(encoding="utf-8"))
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_file=str(path / "tokenizer.json"),
            bos_token=_extract_added_token_content(cfg.get("bos_token")),
            eos_token=_extract_added_token_content(cfg.get("eos_token")),
            pad_token=_extract_added_token_content(cfg.get("pad_token")),
            unk_token=_extract_added_token_content(cfg.get("unk_token")),
            clean_up_tokenization_spaces=cfg.get("clean_up_tokenization_spaces", False),
        )
        if cfg.get("chat_template") is not None:
            tokenizer.chat_template = cfg["chat_template"]
        return tokenizer

    return AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True, use_fast=True)


def verify_tokenizer_canary(tokenizer) -> None:
    ids = tokenizer(CANARY_TEXT, add_special_tokens=False).input_ids
    if ids != CANARY_IDS:
        raise SystemExit(
            "DeepSeek tokenizer canary failed. "
            f"Expected {CANARY_IDS} for {CANARY_TEXT!r}, got {ids}. "
            "Do not profile or preprocess until the tokenizer path matches pretraining."
        )


def percentile(sorted_lengths: list[int], q: float) -> int:
    if not sorted_lengths:
        return 0
    idx = round((len(sorted_lengths) - 1) * q)
    return int(sorted_lengths[idx])


def summarize(stats: LengthStats, thresholds: list[int]) -> dict[str, object]:
    lengths = sorted(stats.lengths)
    payload: dict[str, object] = {
        "documents": stats.documents,
        "tokens": stats.total_tokens,
        "mean": stats.total_tokens / stats.documents if stats.documents else 0.0,
        "p50": percentile(lengths, 0.50),
        "p90": percentile(lengths, 0.90),
        "p95": percentile(lengths, 0.95),
        "p99": percentile(lengths, 0.99),
        "p999": percentile(lengths, 0.999),
        "max": lengths[-1] if lengths else 0,
        "thresholds": {},
    }
    threshold_payload = {}
    for threshold in thresholds:
        docs = stats.above_doc_counts.get(threshold, 0)
        tokens = stats.above_token_counts.get(threshold, 0)
        threshold_payload[str(threshold)] = {
            "documents_above": docs,
            "document_fraction_above": docs / stats.documents if stats.documents else 0.0,
            "tokens_in_above_documents": tokens,
            "token_fraction_in_above_documents": tokens / stats.total_tokens if stats.total_tokens else 0.0,
        }
    payload["thresholds"] = threshold_payload
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-name", default=DEFAULT_DATASET)
    parser.add_argument("--split", default="train")
    parser.add_argument("--file-regex", default=os.environ.get("DOLMINO_FILE_REGEX", DEFAULT_FILE_REGEX))
    parser.add_argument("--file-list-cache", default=os.environ.get("DOLMINO_FILE_LIST_CACHE", ""))
    parser.add_argument("--local-data-dir", default=os.environ.get("DOLMINO_LOCAL_ZST_DIR", ""))
    parser.add_argument("--max-files", type=int, default=0, help="Limit matched .jsonl.zst files before profiling.")
    parser.add_argument("--max-files-per-source", type=int, default=0, help="Balanced source sampling limit.")
    parser.add_argument("--tokenizer-model", default=DEFAULT_TOKENIZER)
    parser.add_argument("--text-key", default="text")
    parser.add_argument("--source-key", default="source")
    parser.add_argument("--max-documents", type=int, default=100_000, help="Use 0 for the full split.")
    parser.add_argument("--max-documents-per-file", type=int, default=0, help="Cap rows read from each selected file.")
    parser.add_argument("--thresholds", type=int, nargs="+", default=[4096, 8192])
    parser.add_argument("--append-eod", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output-json", default="")
    parser.add_argument("--progress-interval", type=int, default=10_000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tokenizer = load_deepseek_tokenizer(args.tokenizer_model)
    verify_tokenizer_canary(tokenizer)

    eod_length = 1 if args.append_eod else 0
    files = list_zst_files(
        args.dataset_name,
        file_regex=args.file_regex,
        cache_path=args.file_list_cache,
        max_files=args.max_files,
        max_files_per_source=args.max_files_per_source,
        local_data_dir=args.local_data_dir,
    )
    overall = LengthStats()
    by_source: dict[str, LengthStats] = defaultdict(LengthStats)

    for row, filename in iter_rows(
        args.dataset_name,
        files,
        max_documents=args.max_documents,
        max_documents_per_file=args.max_documents_per_file,
        progress_interval=args.progress_interval,
        local_data_dir=args.local_data_dir,
    ):
        text = row.get(args.text_key)
        if text is None:
            continue
        length = len(tokenizer(str(text), add_special_tokens=False).input_ids) + eod_length
        source = str(row.get(args.source_key) or infer_source_from_path(filename))
        overall.add(length, args.thresholds)
        by_source[source].add(length, args.thresholds)

    result = {
        "dataset": args.dataset_name,
        "split": args.split,
        "file_regex": args.file_regex,
        "matched_files": len(files),
        "local_data_dir": args.local_data_dir,
        "max_files_per_source": args.max_files_per_source,
        "tokenizer_model": args.tokenizer_model,
        "append_eod": args.append_eod,
        "max_documents": args.max_documents,
        "max_documents_per_file": args.max_documents_per_file,
        "overall": summarize(overall, args.thresholds),
        "by_source": {
            source: summarize(stats, args.thresholds)
            for source, stats in sorted(by_source.items(), key=lambda item: item[0])
        },
    }

    text = json.dumps(result, indent=2, sort_keys=True)
    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_json).write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
