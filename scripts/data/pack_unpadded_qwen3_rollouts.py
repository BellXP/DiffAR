#!/usr/bin/env python3
"""Stream-pack fixed-stride padded Qwen3-4B rollout IndexedDatasets into a zero-padding uint32 memmap.

Each source consists of ``<prefix>_text_document.bin`` (int32/uint32 fixed stride),
``<prefix>_prompt_lengths.npy``, and ``<prefix>_response_lengths.npy``.
Documents are read sequentially (NFS-friendly), sliced strictly to their real
unpadded length ``prompt_len + response_len`` (with trailing pad 151643 trimmed
if any), round-robin interleaved across sources, buffer-shuffled deterministically,
and written sequentially to ``<out_bin>`` plus ``<out_bin>.meta.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from megatron.core.datasets.indexed_dataset import IndexedDataset


def _parse_sources(source_args: list[str] | None, sources_json: str | None) -> list[tuple[str, str]]:
    sources: list[tuple[str, str]] = []
    if sources_json:
        raw = json.loads(Path(sources_json).read_text(encoding="utf-8"))
        for entry in raw:
            if isinstance(entry, dict):
                sources.append((str(entry["name"]), str(entry["prefix"])))
            else:
                sources.append((str(entry[0]), str(entry[1])))
    for spec in source_args or []:
        if "=" not in spec:
            raise ValueError(f"Expected --source name=prefix, got {spec!r}")
        name, prefix = spec.split("=", 1)
        sources.append((name.strip(), prefix.strip()))
    if not sources:
        raise ValueError("Provide at least one dataset source via --source name=prefix or --sources-json.")
    return sources


class SourceStream:
    """Sequential reader over a fixed-stride padded IndexedDataset."""

    def __init__(self, name: str, prefix: str, pad_id: int, valid_vocab: int) -> None:
        self.name = name
        self.prefix = prefix
        self.pad_id = int(pad_id)
        self.valid_vocab = int(valid_vocab)
        self.pl = np.load(f"{prefix}_prompt_lengths.npy", mmap_mode="r")
        self.rl = np.load(f"{prefix}_response_lengths.npy", mmap_mode="r")
        self.n_docs = len(self.pl)
        assert len(self.rl) == self.n_docs, f"Length mismatch for {name}"

        ds = IndexedDataset(f"{prefix}_text_document")
        assert len(ds) == self.n_docs, f"IndexedDataset docs {len(ds)} != npy {self.n_docs} for {name}"
        self.seq_lens = np.asarray(ds.index.sequence_lengths, dtype=np.int64)
        self.dtype = ds.index.dtype
        self.itemsize = np.dtype(self.dtype).itemsize
        self.tok_offsets = np.asarray(ds.index.sequence_pointers, dtype=np.int64) // self.itemsize
        bin_path = f"{prefix}_text_document.bin"
        self.bin_data = np.memmap(bin_path, dtype=self.dtype, mode="r")
        self.cursor = 0
        self.emitted_tokens = 0
        self.emitted_docs = 0
        self.trimmed_pad_tokens = 0

    def remaining(self) -> int:
        return self.n_docs - self.cursor

    def read_docs(self, count: int) -> list[np.ndarray]:
        end = min(self.cursor + count, self.n_docs)
        if end <= self.cursor:
            return []
        pls = np.asarray(self.pl[self.cursor : end], dtype=np.int64)
        rls = np.asarray(self.rl[self.cursor : end], dtype=np.int64)
        max_lens = self.seq_lens[self.cursor : end]
        offs = self.tok_offsets[self.cursor : end]
        lens = np.minimum(pls + rls, max_lens)
        base_doc = self.cursor
        self.cursor = end

        docs: list[np.ndarray] = []
        for idx in range(end - base_doc):
            L = int(lens[idx])
            if L <= 0:
                continue
            off = int(offs[idx])
            row = np.asarray(self.bin_data[off : off + L], dtype=np.int64)
            # Strip any trailing pad tokens if present
            orig_L = L
            while L > 0 and int(row[L - 1]) == self.pad_id:
                L -= 1
            if L <= 0:
                continue
            if L < orig_L:
                self.trimmed_pad_tokens += orig_L - L
                row = row[:L]
            if int(row.min()) < 0 or int(row.max()) >= self.valid_vocab:
                raise ValueError(
                    f"Out-of-range token in {self.name} doc {base_doc + idx}: "
                    f"min={int(row.min())}, max={int(row.max())}, valid_vocab={self.valid_vocab}"
                )
            docs.append(row.astype(np.uint32, copy=False))
            self.emitted_tokens += L
            self.emitted_docs += 1
        return docs


def main() -> None:
    parser = argparse.ArgumentParser(description="Pack unpadded Qwen3-4B rollouts into uint32 memmap.")
    parser.add_argument(
        "--out-bin",
        type=str,
        required=True,
        help="Destination path for packed uint32 memmap.",
    )
    parser.add_argument(
        "--source",
        action="append",
        default=[],
        help="Dataset source as name=prefix (repeatable; reads <prefix>_text_document.{bin,idx} and length .npy files).",
    )
    parser.add_argument(
        "--sources-json",
        type=str,
        default=None,
        help="JSON file listing [name, prefix] pairs or {name, prefix} objects.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pad-token-id", type=int, default=151643)
    parser.add_argument("--valid-vocab-size", type=int, default=151669)
    parser.add_argument("--rounds", type=int, default=400, help="Number of proportional interleave rounds.")
    args = parser.parse_args()

    out_path = Path(args.out_bin)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".bin.tmp")

    t0 = time.time()
    sources = _parse_sources(args.source, args.sources_json)
    streams = [SourceStream(name, pfx, args.pad_token_id, args.valid_vocab_size) for name, pfx in sources]
    total_docs_all = sum(s.n_docs for s in streams)
    print(f"Opened {len(streams)} streams: total_docs={total_docs_all:,}", flush=True)

    # Docs per round per stream so all 5 streams finish together with uniform domain mix everywhere
    per_round = [max(1, (s.n_docs + args.rounds - 1) // args.rounds) for s in streams]
    rng = np.random.default_rng(args.seed)

    total_written_tokens = 0
    pad_token_count = 0
    im_end_count = 0
    round_idx = 0

    with open(tmp_path, "wb") as fout:
        while any(s.remaining() > 0 for s in streams):
            buf_docs: list[np.ndarray] = []
            for s, cnt in zip(streams, per_round):
                if s.remaining() > 0:
                    buf_docs.extend(s.read_docs(cnt))
            if not buf_docs:
                break
            order = rng.permutation(len(buf_docs))
            packed = np.concatenate([buf_docs[i] for i in order])
            pad_token_count += int(np.sum(packed == args.pad_token_id))
            im_end_count += int(np.sum(packed == 151645))
            fout.write(packed.tobytes())
            total_written_tokens += int(packed.size)
            round_idx += 1
            if round_idx % 40 == 0 or not any(s.remaining() > 0 for s in streams):
                elapsed = time.time() - t0
                gb = (total_written_tokens * 4) / (1024 ** 3)
                print(
                    f"[round {round_idx:3d}/{args.rounds}] written={total_written_tokens:,} tok "
                    f"({gb:.2f} GiB) | pad_frac={pad_token_count / max(1, total_written_tokens):.6f} | "
                    f"elapsed={elapsed:.1f}s",
                    flush=True,
                )

    os.replace(tmp_path, out_path)
    meta = {
        "out_bin": str(out_path),
        "dtype": "uint32",
        "seed": int(args.seed),
        "total_tokens": int(total_written_tokens),
        "total_bytes": int(out_path.stat().st_size),
        "pad_token_id": int(args.pad_token_id),
        "pad_token_count": int(pad_token_count),
        "pad_token_frac": float(pad_token_count / max(1, total_written_tokens)),
        "im_end_token_count": int(im_end_count),
        "valid_vocab_size": int(args.valid_vocab_size),
        "elapsed_sec": round(time.time() - t0, 2),
        "sources": [
            {
                "name": s.name,
                "prefix": s.prefix,
                "docs": s.emitted_docs,
                "tokens": s.emitted_tokens,
                "trimmed_pad_tokens": s.trimmed_pad_tokens,
                "share": round(s.emitted_tokens / max(1, total_written_tokens), 6),
            }
            for s in streams
        ],
    }
    meta_path = Path(f"{out_path}.meta.json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"DONE: {out_path} ({meta['total_bytes'] / (1024**3):.2f} GiB, {total_written_tokens:,} tokens)", flush=True)


if __name__ == "__main__":
    main()
