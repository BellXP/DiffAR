#!/usr/bin/env python
"""Benchmark local Q-Former cross-attention implementations.

The local compressor has structural locality: each compressed query attends
only the d clean tokens in its own chunk. This script compares grouped SDPA
against a manual einsum/softmax implementation for that exact shape.
"""

from __future__ import annotations

import argparse
import time

import torch
from torch.nn import functional as F


def _dtype(name: str) -> torch.dtype:
    return {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[name]


def manual_local_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    head_dim = q.size(-1)
    scores = torch.einsum("bqhd,bqkhd->bhqk", q, k) / (head_dim ** 0.5)
    weights = torch.softmax(scores.float(), dim=-1).to(q.dtype)
    return torch.einsum("bhqk,bqkhd->bqhd", weights, v)


def grouped_sdpa_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    batch_size, n_query, n_head, head_dim = q.shape
    compression_rate = k.size(2)
    qg = q.permute(0, 2, 1, 3).reshape(batch_size * n_head * n_query, 1, head_dim)
    kg = k.permute(0, 3, 1, 2, 4).reshape(
        batch_size * n_head * n_query,
        compression_rate,
        head_dim,
    )
    vg = v.permute(0, 3, 1, 2, 4).reshape(
        batch_size * n_head * n_query,
        compression_rate,
        head_dim,
    )
    out = F.scaled_dot_product_attention(qg, kg, vg)
    return out.view(batch_size, n_head, n_query, head_dim).permute(0, 2, 1, 3).contiguous()


def time_ms(fn, warmup: int, iters: int) -> float:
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--compression-rate", type=int, nargs="+", default=[2, 4, 8, 16])
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--dtype", choices=["fp16", "bf16", "fp32"], default="bf16")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for this benchmark.")

    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    dtype = _dtype(args.dtype)
    print(
        f"seq_len={args.seq_len} batch={args.batch_size} heads={args.heads} "
        f"head_dim={args.head_dim} dtype={args.dtype}"
    )
    for rate in args.compression_rate:
        if args.seq_len % rate != 0:
            print(f"rate={rate}: skipped because seq_len is not divisible")
            continue
        n_query = args.seq_len // rate
        q = torch.randn(args.batch_size, n_query, args.heads, args.head_dim, device=device, dtype=dtype)
        k = torch.randn(args.batch_size, n_query, rate, args.heads, args.head_dim, device=device, dtype=dtype)
        v = torch.randn_like(k)

        manual = manual_local_attention(q, k, v)
        sdpa = grouped_sdpa_attention(q, k, v)
        diff = (manual.float() - sdpa.float()).abs()
        manual_ms = time_ms(lambda: manual_local_attention(q, k, v), args.warmup, args.iters)
        sdpa_ms = time_ms(lambda: grouped_sdpa_attention(q, k, v), args.warmup, args.iters)
        print(
            f"rate={rate:2d} n_query={n_query:5d} "
            f"manual={manual_ms:8.3f} ms grouped_sdpa={sdpa_ms:8.3f} ms "
            f"sdpa/manual={sdpa_ms / manual_ms:6.2f} "
            f"max_abs={diff.max().item():.4e} mean_abs={diff.mean().item():.4e}"
        )


if __name__ == "__main__":
    main()
