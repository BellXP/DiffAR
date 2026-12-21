#!/usr/bin/env python
"""Benchmark dense, FlexAttention, and MagiAttention on DiffAR masks."""

from __future__ import annotations

import argparse
import csv
import math
import sys
import warnings
from collections.abc import Callable
from pathlib import Path

import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from megatron_diffar.masks import (  # noqa: E402
    make_compressed_encoder_allowed_mask,
    make_compressed_encoder_flex_attention_mask,
    make_compressed_encoder_magi_attention_mask,
    make_decoder_allowed_mask,
    make_decoder_flex_attention_mask,
    make_decoder_magi_attention_mask,
    make_decoder_prefix_clean_latent_allowed_mask,
    make_decoder_prefix_clean_latent_flex_attention_mask,
    make_decoder_prefix_clean_latent_magi_attention_mask,
)


def _dtype(name: str) -> torch.dtype:
    return {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[name]


def _parse_ints(value: str) -> list[int]:
    return [int(item) for item in value.split(",") if item]


def _dense_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    allowed_mask: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    return F.scaled_dot_product_attention(
        q,
        k,
        v,
        attn_mask=allowed_mask.unsqueeze(0).unsqueeze(0),
        dropout_p=0.0,
        scale=scale,
    )


def _magi_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    magi_mask,
    scale: float,
    flex_flash_attn_func,
) -> torch.Tensor:
    batch_size, num_heads, q_len, head_dim = q.shape
    kv_len = k.size(2)
    q_flat = q.permute(0, 2, 1, 3).contiguous().view(batch_size * q_len, num_heads, head_dim)
    k_flat = k.permute(0, 2, 1, 3).contiguous().view(batch_size * kv_len, num_heads, head_dim)
    v_flat = v.permute(0, 2, 1, 3).contiguous().view(batch_size * kv_len, num_heads, head_dim)
    out, _ = flex_flash_attn_func(
        q_flat,
        k_flat,
        v_flat,
        magi_mask.q_ranges,
        magi_mask.k_ranges,
        magi_mask.attn_type_map,
        softmax_scale=scale,
        max_seqlen_q=magi_mask.max_seqlen_q,
    )
    return out.view(batch_size, q_len, num_heads, head_dim).permute(0, 2, 1, 3).contiguous()


def _time_backend(fn: Callable[[], torch.Tensor], warmup: int, iters: int) -> tuple[float, float]:
    # Include one untimed call so compiled/custom kernels can finish lazy setup before warmup.
    fn()
    torch.cuda.synchronize()
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    peak_mib = torch.cuda.max_memory_allocated() / 1024**2
    return start.elapsed_time(end) / iters, peak_mib


def _case_masks(kind: str, seq_len: int, block_size: int, compression_rate: int, batch_size: int, device):
    if kind == "encoder":
        q_len = kv_len = seq_len + seq_len // compression_rate
        allowed = make_compressed_encoder_allowed_mask(
            seq_len,
            block_size,
            compression_rate,
            device=device,
        )
        flex_mask = make_compressed_encoder_flex_attention_mask(
            seq_len,
            block_size,
            compression_rate,
            batch_size,
            device=device,
        )
        magi_mask = make_compressed_encoder_magi_attention_mask(
            seq_len,
            block_size,
            compression_rate,
            batch_size,
            device=device,
        )
    elif kind == "decoder":
        q_len = seq_len
        kv_len = 2 * seq_len
        allowed = make_decoder_allowed_mask(seq_len, block_size, device=device)
        flex_mask = make_decoder_flex_attention_mask(seq_len, block_size, batch_size, device=device)
        magi_mask = make_decoder_magi_attention_mask(seq_len, block_size, batch_size, device=device)
    elif kind == "decoder_clean_latent":
        q_len = seq_len
        kv_len = 2 * seq_len + seq_len // compression_rate
        allowed = make_decoder_prefix_clean_latent_allowed_mask(
            seq_len,
            block_size,
            compression_rate,
            device=device,
        )
        flex_mask = make_decoder_prefix_clean_latent_flex_attention_mask(
            seq_len,
            block_size,
            compression_rate,
            batch_size,
            device=device,
        )
        magi_mask = make_decoder_prefix_clean_latent_magi_attention_mask(
            seq_len,
            block_size,
            compression_rate,
            batch_size,
            device=device,
        )
    else:
        raise ValueError(f"Unsupported benchmark kind: {kind}")
    return q_len, kv_len, allowed, flex_mask, magi_mask


def _run_case(args, kind: str, seq_len: int, batch_size: int, flex_attention, flex_flash_attn_func):
    torch.manual_seed(args.seed + seq_len + batch_size)
    device = torch.device("cuda")
    dtype = _dtype(args.dtype)
    q_len, kv_len, allowed, flex_mask, magi_mask = _case_masks(
        kind,
        seq_len,
        args.block_size,
        args.compression_rate,
        batch_size,
        device,
    )
    q = torch.randn(batch_size, args.heads, q_len, args.head_dim, device=device, dtype=dtype)
    k = torch.randn(batch_size, args.heads, kv_len, args.head_dim, device=device, dtype=dtype)
    v = torch.randn(batch_size, args.heads, kv_len, args.head_dim, device=device, dtype=dtype)
    scale = 1.0 / math.sqrt(args.head_dim)

    fns = {
        "dense": lambda: _dense_sdpa(q, k, v, allowed, scale),
        "flex": lambda: flex_attention(q, k, v, block_mask=flex_mask.block_mask, scale=scale),
        "magi": lambda: _magi_attention(q, k, v, magi_mask, scale, flex_flash_attn_func),
    }
    dense_out = fns["dense"]()
    torch.cuda.synchronize()

    row = {
        "kind": kind,
        "seq_len": seq_len,
        "q_len": q_len,
        "kv_len": kv_len,
        "batch_size": batch_size,
        "block_size": args.block_size,
        "compression_rate": args.compression_rate,
        "heads": args.heads,
        "head_dim": args.head_dim,
        "dtype": args.dtype,
    }
    for backend, fn in fns.items():
        out = fn()
        diff = (out.float() - dense_out.float()).abs()
        ms, peak_mib = _time_backend(fn, args.warmup, args.iters)
        row[f"{backend}_ms"] = ms
        row[f"{backend}_peak_mib"] = peak_mib
        row[f"{backend}_max_abs_vs_dense"] = diff.max().item()
        row[f"{backend}_mean_abs_vs_dense"] = diff.mean().item()

    row["flex_speedup_vs_dense"] = row["dense_ms"] / row["flex_ms"]
    row["magi_speedup_vs_dense"] = row["dense_ms"] / row["magi_ms"]
    return row


def _print_row(row: dict[str, float | int | str]) -> None:
    print(
        f"{row['kind']:20s} seq={row['seq_len']:4d} batch={row['batch_size']:2d} "
        f"q={row['q_len']:4d} kv={row['kv_len']:4d} | "
        f"dense={row['dense_ms']:8.3f} ms "
        f"flex={row['flex_ms']:8.3f} ms ({row['flex_speedup_vs_dense']:5.2f}x) "
        f"magi={row['magi_ms']:8.3f} ms ({row['magi_speedup_vs_dense']:5.2f}x) | "
        f"peak MiB d/f/m={row['dense_peak_mib']:.0f}/{row['flex_peak_mib']:.0f}/{row['magi_peak_mib']:.0f} | "
        f"mean_abs f/m={row['flex_mean_abs_vs_dense']:.2e}/{row['magi_mean_abs_vs_dense']:.2e}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq-lens", type=str, default="128,512,2048")
    parser.add_argument("--batch-sizes", type=str, default="1,4")
    parser.add_argument(
        "--kinds",
        type=str,
        default="encoder,decoder_clean_latent",
        help="Comma-separated: encoder,decoder,decoder_clean_latent",
    )
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--compression-rate", type=int, default=8)
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--dtype", choices=["fp16", "bf16", "fp32"], default="bf16")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--output-csv", type=str, default=None)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for this benchmark.")
    if args.dtype == "fp32":
        raise ValueError("MagiAttention benchmark supports fp16/bf16 compute, not fp32.")

    warnings.filterwarnings("ignore", message="Failed to import magi_attn_comm extension module.*")
    from magi_attention.functional import flex_flash_attn_func
    from torch.nn.attention.flex_attention import flex_attention

    compiled_flex_attention = torch.compile(flex_attention)
    seq_lens = _parse_ints(args.seq_lens)
    batch_sizes = _parse_ints(args.batch_sizes)
    kinds = [item for item in args.kinds.split(",") if item]

    rows = []
    print(
        f"block_size={args.block_size} compression_rate={args.compression_rate} "
        f"heads={args.heads} head_dim={args.head_dim} dtype={args.dtype} "
        f"warmup={args.warmup} iters={args.iters}"
    )
    for kind in kinds:
        for seq_len in seq_lens:
            for batch_size in batch_sizes:
                row = _run_case(
                    args,
                    kind,
                    seq_len,
                    batch_size,
                    compiled_flex_attention,
                    flex_flash_attn_func,
                )
                rows.append(row)
                _print_row(row)

    if args.output_csv:
        output_path = Path(args.output_csv)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
