#!/usr/bin/env python3
"""Download selected Dolmino JSONL-zstd shards from Hugging Face."""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from huggingface_hub import hf_hub_download

from dolmino_stream import DEFAULT_FILE_REGEX, DEFAULT_REPO_ID, list_zst_files


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-name", default=DEFAULT_REPO_ID)
    parser.add_argument("--file-regex", default=os.environ.get("DOLMINO_FILE_REGEX", DEFAULT_FILE_REGEX))
    parser.add_argument("--file-list-cache", default=os.environ.get("DOLMINO_FILE_LIST_CACHE", ""))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-files", type=int, default=0)
    parser.add_argument("--max-files-per-source", type=int, default=0)
    parser.add_argument("--max-retries", type=int, default=50)
    parser.add_argument("--retry-sleep-seconds", type=float, default=30.0)
    parser.add_argument("--progress-interval", type=int, default=100)
    parser.add_argument("--num-workers", type=int, default=8)
    return parser.parse_args()


def download_one(args: argparse.Namespace, filename: str, output_dir: Path) -> tuple[str, str]:
    target_path = output_dir / filename
    if target_path.exists() and target_path.stat().st_size > 0:
        return filename, "skipped"

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    for attempt in range(1, args.max_retries + 1):
        try:
            hf_hub_download(
                repo_id=args.dataset_name,
                repo_type="dataset",
                filename=filename,
                local_dir=str(output_dir),
                token=token,
            )
            return filename, "downloaded"
        except Exception as exc:  # noqa: BLE001 - log and retry any transient hub/download error
            if attempt >= args.max_retries:
                return filename, f"failed:{type(exc).__name__}: {exc}"
            sleep_for = args.retry_sleep_seconds * min(attempt, 6)
            print(
                " ".join(
                    [
                        f"retry_file={filename}",
                        f"attempt={attempt}/{args.max_retries}",
                        f"sleep_seconds={sleep_for:.1f}",
                        f"error={type(exc).__name__}: {exc}",
                    ]
                )
            )
            time.sleep(sleep_for)

    return filename, "failed:unknown"


def main() -> None:
    args = parse_args()
    if args.num_workers <= 0:
        raise SystemExit("--num-workers must be positive")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    files = list_zst_files(
        args.dataset_name,
        file_regex=args.file_regex,
        cache_path=args.file_list_cache,
        max_files=args.max_files,
        max_files_per_source=args.max_files_per_source,
    )
    manifest_path = output_dir / "download_manifest.txt"
    manifest_path.write_text("\n".join(files) + "\n", encoding="utf-8")

    downloaded = 0
    skipped = 0
    failed: list[str] = []
    completed = 0
    with ThreadPoolExecutor(max_workers=args.num_workers) as executor:
        future_to_file = {
            executor.submit(download_one, args, filename, output_dir): filename for filename in files
        }
        for future in as_completed(future_to_file):
            filename, status = future.result()
            completed += 1
            if status == "downloaded":
                downloaded += 1
            elif status == "skipped":
                skipped += 1
            else:
                failed.append(filename)
                print(f"{status} file={filename}")

            if args.progress_interval > 0 and completed % args.progress_interval == 0:
                print(
                    f"checked={completed}/{len(files)} downloaded={downloaded} "
                    f"skipped={skipped} failed={len(failed)}"
                )

    print(
        " ".join(
            [
                f"matched_files={len(files)}",
                f"downloaded={downloaded}",
                f"skipped={skipped}",
                f"failed={len(failed)}",
                f"manifest={manifest_path}",
            ]
        )
    )
    if failed:
        failed_path = output_dir / "download_failed.txt"
        failed_path.write_text("\n".join(failed) + "\n", encoding="utf-8")
        raise SystemExit(f"Some files failed to download; see {failed_path}")


if __name__ == "__main__":
    main()
