"""Direct streaming helpers for Dolmino JSONL-zstd shards on Hugging Face."""

from __future__ import annotations

import io
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Iterator

import requests
import zstandard as zstd
from huggingface_hub import HfApi, hf_hub_url


DEFAULT_REPO_ID = "allenai/dolma3_dolmino_mix-100B-1125"
DEFAULT_FILE_REGEX = r"^data/ingredient1-.*\.jsonl\.zst$"


def list_zst_files(
    repo_id: str,
    file_regex: str = DEFAULT_FILE_REGEX,
    cache_path: str = "",
    max_files: int = 0,
    max_files_per_source: int = 0,
    local_data_dir: str = "",
) -> list[str]:
    """List Dolmino JSONL-zstd files, optionally using a local file-list cache."""
    pattern = re.compile(file_regex)
    cache = Path(cache_path) if cache_path else None
    local_root = Path(local_data_dir) if local_data_dir else None

    if local_root:
        if not local_root.exists():
            raise SystemExit(f"Local Dolmino data directory does not exist: {local_root}")
        files = [
            str(path.relative_to(local_root))
            for path in local_root.rglob("*.jsonl.zst")
            if path.is_file()
        ]
    elif cache and cache.exists():
        files = [line.strip() for line in cache.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        files = HfApi().list_repo_files(repo_id, repo_type="dataset")
        files = [name for name in files if name.endswith(".jsonl.zst")]
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text("\n".join(files) + "\n", encoding="utf-8")

    selected = [name for name in files if pattern.search(name)]
    selected.sort()
    if max_files_per_source > 0:
        per_source_counts: dict[str, int] = {}
        balanced = []
        for name in selected:
            source = infer_source_from_path(name)
            count = per_source_counts.get(source, 0)
            if count >= max_files_per_source:
                continue
            balanced.append(name)
            per_source_counts[source] = count + 1
        selected = balanced
    if max_files > 0:
        selected = selected[:max_files]
    if not selected:
        raise SystemExit(f"No .jsonl.zst files matched regex {file_regex!r} in {repo_id}.")
    return selected


def infer_source_from_path(path: str) -> str:
    """Infer a useful source label from a Dolmino file path."""
    if not path.startswith("data/"):
        return path
    name = path.split("/", 2)[1]
    return name.rsplit("_part_", 1)[0]


def _iter_zst_jsonl_stream(raw_stream, filename: str) -> Iterator[dict[str, object]]:
    dctx = zstd.ZstdDecompressor()
    with dctx.stream_reader(raw_stream) as reader:
        text_stream = io.TextIOWrapper(reader, encoding="utf-8")
        for line_no, line in enumerate(text_stream, start=1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                print(
                    f"Skipping malformed JSON in {filename}:{line_no}: {exc}",
                    file=sys.stderr,
                )


def iter_zst_jsonl(
    repo_id: str,
    filename: str,
    timeout: int = 120,
    local_data_dir: str = "",
) -> Iterator[dict[str, object]]:
    """Yield JSON rows from a local or HF-hosted .jsonl.zst file without datasets/pyarrow."""
    if local_data_dir:
        local_path = Path(local_data_dir) / filename
        with local_path.open("rb") as handle:
            yield from _iter_zst_jsonl_stream(handle, filename)
        return

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else None
    url = hf_hub_url(repo_id=repo_id, filename=filename, repo_type="dataset")

    with requests.get(url, stream=True, timeout=timeout, headers=headers) as response:
        response.raise_for_status()
        yield from _iter_zst_jsonl_stream(response.raw, filename)


def iter_rows(
    repo_id: str,
    files: list[str],
    max_documents: int = 0,
    max_documents_per_file: int = 0,
    progress_interval: int = 100_000,
    max_retries: int = 20,
    retry_sleep_seconds: float = 30.0,
    local_data_dir: str = "",
) -> Iterator[tuple[dict[str, object], str]]:
    """Yield rows across files with progress logging."""
    emitted = 0
    for file_idx, filename in enumerate(files, start=1):
        print(f"reading_file={file_idx}/{len(files)} path={filename}", file=sys.stderr)
        emitted_from_file = 0
        attempts = 0
        while True:
            rows_seen_this_attempt = 0
            try:
                for row in iter_zst_jsonl(repo_id, filename, local_data_dir=local_data_dir):
                    rows_seen_this_attempt += 1
                    if rows_seen_this_attempt <= emitted_from_file:
                        continue

                    emitted += 1
                    emitted_from_file += 1
                    yield row, filename
                    if progress_interval > 0 and emitted % progress_interval == 0:
                        print(f"streamed_documents={emitted}", file=sys.stderr)
                    if max_documents > 0 and emitted >= max_documents:
                        return
                    if max_documents_per_file > 0 and emitted_from_file >= max_documents_per_file:
                        break
                break
            except (requests.RequestException, zstd.ZstdError, OSError) as exc:
                attempts += 1
                if attempts > max_retries:
                    raise
                sleep_for = retry_sleep_seconds * min(attempts, 6)
                print(
                    " ".join(
                        [
                            f"retry_file={filename}",
                            f"attempt={attempts}/{max_retries}",
                            f"rows_emitted_from_file={emitted_from_file}",
                            f"sleep_seconds={sleep_for:.1f}",
                            f"error={type(exc).__name__}: {exc}",
                        ]
                    ),
                    file=sys.stderr,
                )
                time.sleep(sleep_for)
