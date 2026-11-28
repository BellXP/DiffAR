#!/usr/bin/env python3
"""Export Dolmino HF rows into sharded JSONL for Megatron preprocessing."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from dolmino_stream import DEFAULT_FILE_REGEX, infer_source_from_path, iter_rows, list_zst_files


DEFAULT_DATASET = "allenai/dolma3_dolmino_mix-100B-1125"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-name", default=DEFAULT_DATASET)
    parser.add_argument("--split", default="train")
    parser.add_argument("--file-regex", default=os.environ.get("DOLMINO_FILE_REGEX", DEFAULT_FILE_REGEX))
    parser.add_argument("--file-list-cache", default=os.environ.get("DOLMINO_FILE_LIST_CACHE", ""))
    parser.add_argument("--local-data-dir", default=os.environ.get("DOLMINO_LOCAL_ZST_DIR", ""))
    parser.add_argument("--max-files", type=int, default=0, help="Limit matched .jsonl.zst files before export.")
    parser.add_argument("--max-files-per-source", type=int, default=0, help="Balanced source sampling limit.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--shards", type=int, default=256)
    parser.add_argument("--text-key", default="text")
    parser.add_argument("--source-key", default="source")
    parser.add_argument("--max-documents", type=int, default=0, help="0 exports the full split.")
    parser.add_argument("--max-documents-per-file", type=int, default=0, help="Cap rows read from each selected file.")
    parser.add_argument("--progress-interval", type=int, default=100_000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.shards <= 0:
        raise SystemExit("--shards must be positive")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.jsonl"

    files = list_zst_files(
        args.dataset_name,
        file_regex=args.file_regex,
        cache_path=args.file_list_cache,
        max_files=args.max_files,
        max_files_per_source=args.max_files_per_source,
        local_data_dir=args.local_data_dir,
    )
    handles = []
    counts = [0 for _ in range(args.shards)]
    try:
        for shard_id in range(args.shards):
            path = output_dir / f"dolmino_{shard_id:05d}.jsonl"
            handles.append(path.open("w", encoding="utf-8"))

        exported = 0
        skipped = 0
        for row, filename in iter_rows(
            args.dataset_name,
            files,
            max_documents=args.max_documents,
            max_documents_per_file=args.max_documents_per_file,
            progress_interval=args.progress_interval,
            local_data_dir=args.local_data_dir,
        ):
            text = row.get(args.text_key)
            if not text:
                skipped += 1
                continue

            shard_id = exported % args.shards
            payload = {
                "text": str(text),
                "id": row.get("id"),
                "source": row.get(args.source_key) or infer_source_from_path(filename),
                "version": row.get("version"),
                "created": row.get("created"),
                "added": row.get("added"),
            }
            handles[shard_id].write(json.dumps(payload, ensure_ascii=False) + "\n")
            counts[shard_id] += 1
            exported += 1

            if args.max_documents > 0 and exported >= args.max_documents:
                break
    finally:
        for handle in handles:
            handle.close()

    with manifest_path.open("w", encoding="utf-8") as manifest:
        for shard_id, count in enumerate(counts):
            if count == 0:
                continue
            path = output_dir / f"dolmino_{shard_id:05d}.jsonl"
            manifest.write(json.dumps({"path": str(path), "documents": count}) + "\n")

    print(
        " ".join(
            [
                f"exported={sum(counts)}",
                f"skipped={skipped}",
                f"matched_files={len(files)}",
                f"file_regex={args.file_regex}",
                f"local_data_dir={args.local_data_dir or '<hf-stream>'}",
                f"shards_with_data={sum(1 for count in counts if count)}",
            ]
        )
    )
    print(f"manifest={manifest_path}")


if __name__ == "__main__":
    main()
