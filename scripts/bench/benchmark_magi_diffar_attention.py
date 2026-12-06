#!/usr/bin/env python
"""Microbenchmark DiffAR dense attention masks against MagiAttention ranges."""

from __future__ import annotations

import argparse
import math
import sys
import time
import warnings
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from megatron_diffar.masks import (  # noqa: E402
    MAGI_ATTN_CAUSAL,
    make_decoder_allowed_mask,
    make_decoder_magi_attention_mask,
    make_compressed_encoder_allowed_mask,
    make_compressed_encoder_magi_attention_mask,
    make_encoder_allowed_mask,
    make_encoder_magi_attention_mask,
)


def _dtype(name: str) -> torch.dtype:
    return {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[name]


def _dense_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
    q_len, num_heads, head_dim = q.shape
    kv_len = k.size(0)
    batch_size = allowed.size(0)
    scale = 1.0 / math.sqrt(head_dim)

    q = q.view(batch_size, q_len // batch_size, num_heads, head_dim).permute(0, 2, 1, 3)
    k = k.view(batch_size, kv_len // batch_size, num_heads, head_dim).permute(0, 2, 1, 3)
    v = v.view(batch_size, kv_len // batch_size, num_heads, head_dim).permute(0, 2, 1, 3)

    scores = torch.matmul(q, k.transpose(-1, -2)) * scale
    scores = scores.masked_fill(~allowed[:, None], torch.finfo(scores.dtype).min)
    probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
    out = torch.matmul(probs, v)
    return out.permute(0, 2, 1, 3).contiguous().view(q_len, num_heads, head_dim)


def _batched_allowed(base: torch.Tensor, batch_size: int) -> torch.Tensor:
    return base.unsqueeze(0).expand(batch_size, -1, -1).contiguous()


def _time_ms(fn, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def _run_case(args, kind: str, flex_flash_attn_func) -> None:
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    dtype = _dtype(args.dtype)
    seq_len = args.seq_len
    block_size = args.block_size
    batch_size = args.batch_size
    heads = args.heads
    head_dim = args.head_dim

    if kind == "encoder":
        if args.compression_rate == 1:
            q_len = kv_len = 2 * seq_len
            base_allowed = make_encoder_allowed_mask(seq_len, block_size, device=device)
            magi_mask = make_encoder_magi_attention_mask(seq_len, block_size, batch_size, device=device)
        else:
            clean_len = seq_len // args.compression_rate
            q_len = kv_len = clean_len + seq_len
            base_allowed = make_compressed_encoder_allowed_mask(
                seq_len,
                block_size,
                args.compression_rate,
                device=device,
            )
            magi_mask = make_compressed_encoder_magi_attention_mask(
                seq_len,
                block_size,
                args.compression_rate,
                batch_size,
                device=device,
            )
    else:
        q_len = seq_len
        kv_len = 2 * seq_len
        base_allowed = make_decoder_allowed_mask(seq_len, block_size, device=device)
        magi_mask = make_decoder_magi_attention_mask(seq_len, block_size, batch_size, device=device)

    q = torch.randn(batch_size * q_len, heads, head_dim, device=device, dtype=dtype)
    k = torch.randn(batch_size * kv_len, heads, head_dim, device=device, dtype=dtype)
    v = torch.randn(batch_size * kv_len, heads, head_dim, device=device, dtype=dtype)
    allowed = _batched_allowed(base_allowed, batch_size)

    dense_out = _dense_attention(q, k, v, allowed)
    magi_out, _ = flex_flash_attn_func(
        q,
        k,
        v,
        magi_mask.q_ranges,
        magi_mask.k_ranges,
        magi_mask.attn_type_map,
        softmax_scale=1.0 / math.sqrt(head_dim),
        max_seqlen_q=magi_mask.max_seqlen_q,
    )
    torch.cuda.synchronize()

    diff = (dense_out.float() - magi_out.float()).abs()
    max_abs = diff.max().item()
    mean_abs = diff.mean().item()
    dense_ms = _time_ms(lambda: _dense_attention(q, k, v, allowed), args.warmup, args.iters)
    magi_ms = _time_ms(
        lambda: flex_flash_attn_func(
            q,
            k,
            v,
            magi_mask.q_ranges,
            magi_mask.k_ranges,
            magi_mask.attn_type_map,
            softmax_scale=1.0 / math.sqrt(head_dim),
            max_seqlen_q=magi_mask.max_seqlen_q,
        ),
        args.warmup,
        args.iters,
    )
    causal_ranges = int((magi_mask.attn_type_map == MAGI_ATTN_CAUSAL).sum().item())
    print(
        f"{kind:7s} ranges={magi_mask.q_ranges.size(0):5d} causal={causal_ranges:5d} "
        f"dense={dense_ms:8.3f} ms magi={magi_ms:8.3f} ms "
        f"speedup={dense_ms / magi_ms:6.2f}x max_abs={max_abs:.4e} mean_abs={mean_abs:.4e}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--block-size", type=int, default=8)
    parser.add_argument("--compression-rate", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=64)
    parser.add_argument("--dtype", choices=["fp16", "bf16", "fp32"], default="bf16")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for this benchmark.")

    warnings.filterwarnings("ignore", message="Failed to import magi_attn_comm extension module.*")
    from magi_attention.functional import flex_flash_attn_func

    print(
        f"seq_len={args.seq_len} block_size={args.block_size} batch={args.batch_size} "
        f"compression_rate={args.compression_rate} heads={args.heads} "
        f"head_dim={args.head_dim} dtype={args.dtype}"
    )
    _run_case(args, "encoder", flex_flash_attn_func)
    _run_case(args, "decoder", flex_flash_attn_func)


if __name__ == "__main__":
    main()
