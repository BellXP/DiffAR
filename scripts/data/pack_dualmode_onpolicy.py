#!/usr/bin/env python3
"""Pack dual-mode (no_thinking + thinking) Qwen3-4B on-policy rollouts into a zero-padding uint32 memmap.

Each source consists of ``<prefix>_text_document.{bin,idx}``, ``<prefix>_prompt_lengths.npy``,
and ``<prefix>_response_lengths.npy``. Specify sources explicitly via ``--sources-json`` or
repeatable ``--source name:mode:repeats=prefix`` flags (no hardcoded cluster paths).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MEGATRON_ROOT = PROJECT_ROOT / "third_party" / "Megatron-LM"
if MEGATRON_ROOT.is_dir() and str(MEGATRON_ROOT) not in sys.path:
    sys.path.insert(0, str(MEGATRON_ROOT))

from megatron.core.datasets.indexed_dataset import IndexedDataset

PAD_ID = 151643
IM_END_ID = 151645
THINK_OPEN_ID = 151667
THINK_CLOSE_ID = 151668
VALID_VOCAB = 151669


def _parse_sources(
    source_args: list[str] | None,
    sources_json: str | None,
) -> list[tuple[str, str, str, int]]:
    sources: list[tuple[str, str, str, int]] = []
    if sources_json:
        raw = json.loads(Path(sources_json).read_text(encoding="utf-8"))
        for entry in raw:
            if isinstance(entry, dict):
                sources.append(
                    (
                        str(entry["name"]),
                        str(entry["prefix"]),
                        str(entry["mode"]),
                        int(entry.get("repeats", 1)),
                    )
                )
            else:
                name, prefix, mode, repeats = entry
                sources.append((str(name), str(prefix), str(mode), int(repeats)))
    for spec in source_args or []:
        if "=" not in spec:
            raise ValueError(f"Expected --source name:mode:repeats=prefix, got {spec!r}")
        lhs, prefix = spec.split("=", 1)
        parts = lhs.split(":")
        if len(parts) != 3:
            raise ValueError(f"Expected name:mode:repeats before '=', got {lhs!r}")
        name, mode, repeats_s = parts
        sources.append((name.strip(), prefix.strip(), mode.strip(), int(repeats_s)))
    if not sources:
        raise ValueError(
            "Provide at least one source via --source name:mode:repeats=prefix or --sources-json."
        )
    for name, _, mode, repeats in sources:
        if mode not in ("no_thinking", "thinking"):
            raise ValueError(f"Source {name!r} has invalid mode {mode!r}; expected no_thinking or thinking.")
        if repeats < 1:
            raise ValueError(f"Source {name!r} repeats must be >= 1, got {repeats}.")
    return sources


class Stream:
    def __init__(self, name: str, prefix: str, mode: str, repeats: int, pad_id: int, valid_vocab: int) -> None:
        self.name, self.prefix, self.mode, self.repeats = name, prefix, mode, repeats
        self.pad_id = int(pad_id)
        self.valid_vocab = int(valid_vocab)
        self.pl = np.load(f"{prefix}_prompt_lengths.npy", mmap_mode="r")
        self.rl = np.load(f"{prefix}_response_lengths.npy", mmap_mode="r")
        self.n_docs = len(self.pl)
        assert len(self.rl) == self.n_docs, f"npy len mismatch: {name}"
        ds = IndexedDataset(f"{prefix}_text_document")
        assert len(ds) == self.n_docs, f"idx len mismatch: {name}"
        self.seq_lens = np.asarray(ds.index.sequence_lengths, dtype=np.int64)
        self.dtype = ds.index.dtype
        self.itemsize = np.dtype(self.dtype).itemsize
        self.tok_offsets = np.asarray(ds.index.sequence_pointers, dtype=np.int64) // self.itemsize
        self.bin_data = np.memmap(f"{prefix}_text_document.bin", dtype=self.dtype, mode="r")
        self.total_slots = self.n_docs * repeats
        self.slot_cursor = 0
        self.emitted_tokens = 0
        self.emitted_docs = 0
        self.trimmed_pad_tokens = 0

    def remaining(self) -> int:
        return self.total_slots - self.slot_cursor

    def read_docs(self, count: int) -> list[np.ndarray]:
        end = min(self.slot_cursor + count, self.total_slots)
        if end <= self.slot_cursor:
            return []
        docs: list[np.ndarray] = []
        cur = self.slot_cursor
        self.slot_cursor = end
        while cur < end:
            doc_start = cur % self.n_docs
            take = min(end - cur, self.n_docs - doc_start)
            doc_end = doc_start + take
            pls = np.asarray(self.pl[doc_start:doc_end], dtype=np.int64)
            rls = np.asarray(self.rl[doc_start:doc_end], dtype=np.int64)
            max_lens = self.seq_lens[doc_start:doc_end]
            offs = self.tok_offsets[doc_start:doc_end]
            lens = np.minimum(pls + rls, max_lens)
            for idx in range(take):
                length = int(lens[idx])
                if length <= 0:
                    continue
                off = int(offs[idx])
                row = np.asarray(self.bin_data[off : off + length], dtype=np.int64)
                orig_len = length
                while length > 0 and int(row[length - 1]) == self.pad_id:
                    length -= 1
                if length <= 0:
                    continue
                if length < orig_len:
                    self.trimmed_pad_tokens += orig_len - length
                    row = row[:length]
                mn, mx = int(row.min()), int(row.max())
                if mn < 0 or mx >= self.valid_vocab:
                    raise ValueError(f"OOB token in {self.name} doc {doc_start + idx}: [{mn}, {mx}]")
                docs.append(row.astype(np.uint32, copy=False))
                self.emitted_tokens += length
                self.emitted_docs += 1
            cur += take
        return docs


def main() -> None:
    parser = argparse.ArgumentParser(description="Pack dual-mode Qwen3-4B on-policy rollouts into uint32 memmap.")
    parser.add_argument("--out-bin", type=str, required=True, help="Output path for packed uint32 memmap.")
    parser.add_argument(
        "--source",
        action="append",
        default=[],
        help="Source spec name:mode:repeats=prefix (mode in {no_thinking, thinking}; repeatable).",
    )
    parser.add_argument(
        "--sources-json",
        type=str,
        default=None,
        help="JSON list of {name, prefix, mode, repeats} objects or [name, prefix, mode, repeats] tuples.",
    )
    parser.add_argument("--pad-token-id", type=int, default=PAD_ID)
    parser.add_argument("--valid-vocab-size", type=int, default=VALID_VOCAB)
    parser.add_argument("--rounds", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_bin = Path(args.out_bin)
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    sources = _parse_sources(args.source, args.sources_json)

    t0 = time.time()
    streams = [Stream(*s, args.pad_token_id, args.valid_vocab_size) for s in sources]
    print(f"Opened {len(streams)} streams (total_slots={sum(s.total_slots for s in streams):,})", flush=True)
    per_round = [max(1, (s.total_slots + args.rounds - 1) // args.rounds) for s in streams]
    rng = np.random.default_rng(args.seed)
    tmp_path = out_bin.with_suffix(".bin.tmp")
    total_tok = pad_cnt = im_end_cnt = think_open_cnt = think_close_cnt = 0
    ridx = 0
    with open(tmp_path, "wb") as fout:
        while any(s.remaining() > 0 for s in streams):
            buf: list[np.ndarray] = []
            for s, cnt in zip(streams, per_round):
                if s.remaining() > 0:
                    buf.extend(s.read_docs(cnt))
            if not buf:
                break
            order = rng.permutation(len(buf))
            packed = np.concatenate([buf[i] for i in order])
            pad_cnt += int(np.sum(packed == args.pad_token_id))
            im_end_cnt += int(np.sum(packed == IM_END_ID))
            think_open_cnt += int(np.sum(packed == THINK_OPEN_ID))
            think_close_cnt += int(np.sum(packed == THINK_CLOSE_ID))
            fout.write(packed.tobytes())
            total_tok += int(packed.size)
            ridx += 1
            if ridx % 40 == 0 or not any(s.remaining() > 0 for s in streams):
                print(
                    f"[round {ridx:3d}/{args.rounds}] tok={total_tok:,} ({total_tok * 4 / (1024**3):.2f} GiB) | "
                    f"pad_frac={pad_cnt / max(1, total_tok):.6f} | elapsed={time.time() - t0:.1f}s",
                    flush=True,
                )
    os.replace(tmp_path, out_bin)
    nothink_tok = sum(s.emitted_tokens for s in streams if s.mode == "no_thinking")
    think_tok = sum(s.emitted_tokens for s in streams if s.mode == "thinking")
    meta = {
        "out_bin": str(out_bin),
        "dtype": "uint32",
        "seed": int(args.seed),
        "total_tokens": int(total_tok),
        "total_bytes": int(out_bin.stat().st_size),
        "no_thinking_tokens": int(nothink_tok),
        "thinking_tokens": int(think_tok),
        "no_thinking_share": round(nothink_tok / max(1, total_tok), 6),
        "thinking_share": round(think_tok / max(1, total_tok), 6),
        "pad_token_id": int(args.pad_token_id),
        "pad_token_count": int(pad_cnt),
        "pad_token_frac": float(pad_cnt / max(1, total_tok)),
        "im_end_token_count": int(im_end_cnt),
        "think_open_token_count": int(think_open_cnt),
        "think_close_token_count": int(think_close_cnt),
        "valid_vocab_size": int(args.valid_vocab_size),
        "elapsed_sec": round(time.time() - t0, 2),
        "sources": [
            {
                "name": s.name,
                "mode": s.mode,
                "repeats": s.repeats,
                "prefix": s.prefix,
                "docs": s.emitted_docs,
                "tokens": s.emitted_tokens,
                "trimmed_pad_tokens": s.trimmed_pad_tokens,
                "share": round(s.emitted_tokens / max(1, total_tok), 6),
            }
            for s in streams
        ],
    }
    Path(f"{out_bin}.meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(
        f"DONE: {out_bin} ({meta['total_bytes'] / (1024**3):.2f} GiB, {total_tok:,} tok, "
        f"no_think={meta['no_thinking_share']:.3f}, think={meta['thinking_share']:.3f})",
        flush=True,
    )


if __name__ == "__main__":
    main()
