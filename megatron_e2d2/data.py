"""Datasets and E2D2-AR batch transforms for Megatron pretraining."""

from __future__ import annotations

import json
import os
import hashlib
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset, Subset


def shift_right_per_block(tokens: torch.Tensor, block_size: int, mask_token_id: int) -> torch.Tensor:
    """Teacher-forcing input: reset shift at every diffusion block."""
    batch, seq_len = tokens.shape
    if seq_len % block_size != 0:
        raise ValueError(f"seq_len={seq_len} must be divisible by block_size={block_size}")
    blocks = tokens.view(batch, seq_len // block_size, block_size)
    shifted = torch.empty_like(blocks)
    shifted[:, :, 0] = mask_token_id
    shifted[:, :, 1:] = blocks[:, :, :-1]
    return shifted.view(batch, seq_len)


def sample_noisy_per_block(
    tokens: torch.Tensor,
    block_size: int,
    mask_token_id: int,
    corruption_mode: str = "random_mask",
    hybrid_random_mask_prob: float = 0.5,
    return_mask_prob: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply E2D2's block-wise mask perturbation and return noisy tokens and mask metadata."""
    batch, seq_len = tokens.shape
    if seq_len % block_size != 0:
        raise ValueError(f"seq_len={seq_len} must be divisible by block_size={block_size}")

    blocks = tokens.view(batch, seq_len // block_size, block_size)
    num_blocks = seq_len // block_size

    if corruption_mode == "random_mask":
        t = torch.rand(batch, num_blocks, 1, device=tokens.device)
        masked = torch.rand_like(blocks, dtype=torch.float32) < t

        empty = ~masked.any(dim=-1)
        forced = torch.randint(block_size, (batch, num_blocks, 1), device=tokens.device)
        fallback = torch.zeros_like(masked).scatter_(-1, forced, True)
        masked = masked | (empty.unsqueeze(-1) & fallback)
    elif corruption_mode == "block_causal":
        cut = torch.randint(block_size, (batch, num_blocks, 1), device=tokens.device)
        offsets = torch.arange(block_size, device=tokens.device).view(1, 1, block_size)
        masked = offsets >= cut
        t = (block_size - cut).to(dtype=torch.float32) / float(block_size)
    elif corruption_mode == "hybrid":
        if not 0.0 <= hybrid_random_mask_prob <= 1.0:
            raise ValueError(
                f"hybrid_random_mask_prob={hybrid_random_mask_prob!r} must be in [0, 1]"
            )

        random_t = torch.rand(batch, num_blocks, 1, device=tokens.device)
        random_masked = torch.rand_like(blocks, dtype=torch.float32) < random_t

        empty = ~random_masked.any(dim=-1)
        forced = torch.randint(block_size, (batch, num_blocks, 1), device=tokens.device)
        fallback = torch.zeros_like(random_masked).scatter_(-1, forced, True)
        random_masked = random_masked | (empty.unsqueeze(-1) & fallback)

        cut = torch.randint(block_size, (batch, num_blocks, 1), device=tokens.device)
        offsets = torch.arange(block_size, device=tokens.device).view(1, 1, block_size)
        block_masked = offsets >= cut
        block_t = (block_size - cut).to(dtype=torch.float32) / float(block_size)

        use_random_mask = (
            torch.rand(batch, num_blocks, 1, device=tokens.device) < hybrid_random_mask_prob
        )
        masked = torch.where(use_random_mask, random_masked, block_masked)
        t = torch.where(use_random_mask, random_t, block_t)
    else:
        raise ValueError(
            f"Unsupported E2D2 corruption_mode={corruption_mode!r}; "
            "expected 'random_mask', 'block_causal', or 'hybrid'."
        )

    noisy = blocks.masked_fill(masked, mask_token_id)
    if return_mask_prob:
        return noisy.view(batch, seq_len), masked.view(batch, seq_len), t
    return noisy.view(batch, seq_len), masked.view(batch, seq_len)


class MemmapSequenceDataset(Dataset):
    """nanoGPT-style contiguous token dataset backed by train.bin/val.bin."""

    def __init__(self, path: str, seq_len: int, split: str, dtype: str = "uint16") -> None:
        if os.path.isdir(path):
            file_name = "train.bin" if split == "train" else "val.bin"
            candidate = os.path.join(path, file_name)
            if not os.path.exists(candidate):
                candidate = os.path.join(path, "train.bin")
            path = candidate
        self.data = np.memmap(path, dtype=np.dtype(dtype), mode="r")
        self.seq_len = seq_len

    def __len__(self) -> int:
        return max(0, len(self.data) - self.seq_len + 1)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        sample = np.asarray(self.data[idx : idx + self.seq_len], dtype=np.int64)
        return {"tokens": torch.from_numpy(sample)}


class JsonlTokenDataset(Dataset):
    """Small JSONL text dataset for quick FineWeb/OpenWebText-style experiments."""

    def __init__(
        self,
        path: str,
        tokenizer,
        seq_len: int,
        text_key: str = "text",
        append_eod: bool = True,
        cache_path: Optional[str] = None,
    ) -> None:
        cached = _load_jsonl_token_cache(path, seq_len, text_key, append_eod, cache_path)
        if cached is not None:
            self.tokens = cached
            self.seq_len = seq_len
            return

        tokens: list[int] = []
        eod: Optional[int] = getattr(tokenizer, "eod", None)
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                text = record.get(text_key)
                if text is None:
                    text = record.get("content", "")
                ids = tokenizer.tokenize(str(text))
                tokens.extend(ids)
                if append_eod and eod is not None:
                    tokens.append(int(eod))

        if len(tokens) < seq_len:
            raise ValueError(f"{path} produced {len(tokens)} tokens, fewer than seq_len={seq_len}")
        self.tokens = torch.tensor(tokens, dtype=torch.long)
        _save_jsonl_token_cache(self.tokens, path, seq_len, text_key, append_eod, cache_path)
        self.seq_len = seq_len

    def __len__(self) -> int:
        return max(0, self.tokens.numel() // self.seq_len)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        start = idx * self.seq_len
        return {"tokens": self.tokens[start : start + self.seq_len].clone()}


def _jsonl_token_cache_files(
    path: str,
    seq_len: int,
    text_key: str,
    append_eod: bool,
    cache_path: Optional[str],
) -> Optional[tuple[str, str, dict[str, object]]]:
    if not cache_path:
        return None
    stat = os.stat(path)
    meta = {
        "path": os.path.abspath(path),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "seq_len": int(seq_len),
        "text_key": text_key,
        "append_eod": bool(append_eod),
    }
    digest = hashlib.sha256(json.dumps(meta, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    os.makedirs(cache_path, exist_ok=True)
    prefix = os.path.join(cache_path, f"e2d2_jsonl_tokens_{digest}")
    return f"{prefix}.npy", f"{prefix}.json", meta


def _load_jsonl_token_cache(
    path: str,
    seq_len: int,
    text_key: str,
    append_eod: bool,
    cache_path: Optional[str],
) -> Optional[torch.Tensor]:
    files = _jsonl_token_cache_files(path, seq_len, text_key, append_eod, cache_path)
    if files is None:
        return None
    token_file, meta_file, expected_meta = files
    if not os.path.exists(token_file) or not os.path.exists(meta_file):
        return None
    try:
        with open(meta_file, "r", encoding="utf-8") as handle:
            cached_meta = json.load(handle)
        if cached_meta != expected_meta:
            return None
        tokens = np.load(token_file, mmap_mode="r")
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    return torch.from_numpy(np.asarray(tokens, dtype=np.int64))


def _save_jsonl_token_cache(
    tokens: torch.Tensor,
    path: str,
    seq_len: int,
    text_key: str,
    append_eod: bool,
    cache_path: Optional[str],
) -> None:
    files = _jsonl_token_cache_files(path, seq_len, text_key, append_eod, cache_path)
    if files is None:
        return
    token_file, meta_file, meta = files
    token_tmp = f"{token_file}.{os.getpid()}.tmp"
    meta_tmp = f"{meta_file}.{os.getpid()}.tmp"
    np.save(token_tmp, tokens.cpu().numpy().astype(np.int64, copy=False))
    if not token_tmp.endswith(".npy"):
        token_tmp = f"{token_tmp}.npy"
    with open(meta_tmp, "w", encoding="utf-8") as handle:
        json.dump(meta, handle, sort_keys=True)
    os.replace(token_tmp, token_file)
    os.replace(meta_tmp, meta_file)


@dataclass(frozen=True)
class SplitSlices:
    train: slice
    valid: slice
    test: slice


def _split_slices(length: int, split: str) -> SplitSlices:
    parts = [float(x) for x in split.split(",")]
    if len(parts) != 3:
        raise ValueError(f"--split must have train,valid,test ratios, got {split!r}")
    total = sum(parts)
    train_end = int(length * parts[0] / total)
    valid_end = train_end + int(length * parts[1] / total)
    if valid_end == train_end and length - train_end > 1:
        valid_end = train_end + 1
    return SplitSlices(slice(0, train_end), slice(train_end, valid_end), slice(valid_end, length))


def _build_indexed_e2d2_datasets(args, train_val_test_num_samples):
    """Build Megatron indexed datasets and keep only the token field for E2D2."""
    from megatron.core import parallel_state
    from megatron.core.datasets.blended_megatron_dataset_builder import (
        BlendedMegatronDatasetBuilder,
    )
    from megatron.core.datasets.gpt_dataset import GPTDataset
    from pretrain_gpt import core_gpt_dataset_config_from_args

    def is_dataset_built_on_rank() -> bool:
        return parallel_state.get_tensor_model_parallel_rank() == 0

    config = core_gpt_dataset_config_from_args(args)
    return BlendedMegatronDatasetBuilder(
        GPTDataset,
        train_val_test_num_samples,
        is_dataset_built_on_rank,
        config,
    ).build()


def build_e2d2_datasets(args, tokenizer, train_val_test_num_samples=None):
    """Build train/valid/test datasets from custom E2D2 args."""
    seq_len = args.seq_length
    data_format = args.e2d2_data_format

    if data_format == "indexed":
        return _build_indexed_e2d2_datasets(args, train_val_test_num_samples)

    if data_format == "memmap":
        train_ds = MemmapSequenceDataset(
            args.e2d2_data_path, seq_len, "train", dtype=args.e2d2_memmap_dtype
        )
        valid_ds = MemmapSequenceDataset(
            args.e2d2_data_path, seq_len, "valid", dtype=args.e2d2_memmap_dtype
        )
        return train_ds, valid_ds, valid_ds

    if data_format != "jsonl":
        raise ValueError(f"Unsupported --e2d2-data-format={data_format!r}")

    full = JsonlTokenDataset(
        args.e2d2_data_path,
        tokenizer=tokenizer,
        seq_len=seq_len,
        text_key=args.e2d2_text_key,
        append_eod=not args.e2d2_no_append_eod,
        cache_path=getattr(args, "data_cache_path", None),
    )
    slices = _split_slices(len(full), args.split)
    train = Subset(full, range(*slices.train.indices(len(full))))
    valid = Subset(full, range(*slices.valid.indices(len(full))))
    test = Subset(full, range(*slices.test.indices(len(full))))
    return train, valid if len(valid) > 0 else train, test if len(test) > 0 else valid
