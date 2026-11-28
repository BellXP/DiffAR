#!/usr/bin/env python
"""Benchmark generation time for a local Megatron E2D2 checkpoint."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Iterable

import torch

from megatron.core import parallel_state
from megatron.core.tokenizers.utils.build_tokenizer import build_tokenizer
from megatron.training import get_args, print_rank_0
from megatron.training.initialize import initialize_megatron

from sample_e2d2_megatron import (
    _add_sampling_args,
    _encode,
    _fallback_prompt_token,
    _strip_leading_bos,
    _build_model,
    generate_e2d2,
)


def _add_benchmark_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser = _add_sampling_args(parser)
    group = parser.add_argument_group("generation speed benchmark")
    group.add_argument("--benchmark-lengths", default="8,16,32,64,128")
    group.add_argument("--benchmark-repeats", type=int, default=3)
    group.add_argument("--benchmark-warmup", type=int, default=1)
    group.add_argument("--benchmark-label", type=str, default="E2D2")
    group.add_argument("--benchmark-output-path", type=str, required=True)
    group.add_argument(
        "--benchmark-use-kv-cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable the block-local E2D2 decoder KV cache during benchmarked generation.",
    )
    group.add_argument(
        "--benchmark-use-encoder-kv-cache",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable the experimental E2D2 encoder clean-stream KV cache.",
    )
    return parser


def _parse_lengths(value: str) -> list[int]:
    lengths = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not lengths or any(length <= 0 for length in lengths):
        raise ValueError("--benchmark-lengths must contain positive integers")
    return lengths


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values)


def _write_output(path: str, payload: dict) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _cuda_memory_snapshot(device: torch.device) -> dict[str, int]:
    return {
        "allocated_bytes": int(torch.cuda.memory_allocated(device)),
        "reserved_bytes": int(torch.cuda.memory_reserved(device)),
        "max_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "max_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
    }


def _dtype_bytes(args) -> int:
    if getattr(args, "bf16", False) or getattr(args, "fp16", False):
        return 2
    return 4


def _estimate_attention_kv_cache_bytes(
    args,
    *,
    num_layers: int,
    batch_size: int,
    sequence_length: int,
) -> int:
    tp_world_size = max(1, parallel_state.get_tensor_model_parallel_world_size())
    num_kv_heads = int(getattr(args, "num_query_groups", None) or args.num_attention_heads)
    num_kv_heads_per_rank = num_kv_heads // tp_world_size
    return int(
        num_layers
        * 2
        * batch_size
        * max(0, sequence_length)
        * num_kv_heads_per_rank
        * args.kv_channels
        * _dtype_bytes(args)
    )


def _estimate_e2d2_kv_cache_usage(args, *, batch_size: int, generated_tokens: int) -> dict[str, int | str]:
    block_size = int(args.e2d2_diff_block_size)
    max_prefix_len = max(0, int(args.seq_length) - block_size)
    clean_cache_len = min(max_prefix_len, generated_tokens)
    compression_rate = max(1, int(args.e2d2_clean_compression_rate))
    compressed_clean_len = (
        (clean_cache_len + compression_rate - 1) // compression_rate
        if args.e2d2_clean_compression == "qformer"
        else clean_cache_len
    )
    decoder_context_len = block_size + max_prefix_len
    if args.e2d2_decoder_conditioning == "ar_prefix_with_clean_latent":
        decoder_context_len += compressed_clean_len

    decoder_bytes = (
        _estimate_attention_kv_cache_bytes(
            args,
            num_layers=int(args.decoder_num_layers),
            batch_size=batch_size,
            sequence_length=decoder_context_len,
        )
        if getattr(args, "sample_use_kv_cache", False)
        else 0
    )
    encoder_bytes = (
        _estimate_attention_kv_cache_bytes(
            args,
            num_layers=int(args.encoder_num_layers),
            batch_size=batch_size,
            sequence_length=clean_cache_len,
        )
        if getattr(args, "sample_use_encoder_kv_cache", False)
        else 0
    )
    qformer_bytes = (
        _estimate_attention_kv_cache_bytes(
            args,
            num_layers=int(args.e2d2_clean_qformer_num_layers),
            batch_size=batch_size,
            sequence_length=compressed_clean_len,
        )
        if (
            getattr(args, "sample_use_encoder_kv_cache", False)
            and args.e2d2_clean_compression == "qformer"
            and getattr(args, "e2d2_clean_qformer_use_kv_cache", False)
        )
        else 0
    )
    return {
        "estimated_decoder_kv_cache_bytes_per_rank": decoder_bytes,
        "estimated_encoder_kv_cache_bytes_per_rank": encoder_bytes,
        "estimated_qformer_kv_cache_bytes_per_rank": qformer_bytes,
        "estimated_total_kv_cache_bytes_per_rank": decoder_bytes + encoder_bytes + qformer_bytes,
        "estimate_note": "Shape estimate for live cache tensors; CUDA peak deltas below are measured.",
    }


def main() -> None:
    initialize_megatron(
        extra_args_provider=_add_benchmark_args,
        args_defaults={"tokenizer_type": "GPT2BPETokenizer"},
    )
    args = get_args()
    if args.pipeline_model_parallel_size > 1:
        raise ValueError("E2D2 benchmark expects pipeline model parallel size 1.")
    if args.context_parallel_size > 1:
        raise ValueError("E2D2 benchmark expects context parallel size 1.")
    if parallel_state.get_data_parallel_world_size() > 1:
        raise ValueError("E2D2 benchmark expects data parallel size 1.")

    torch.manual_seed(int(args.seed))
    torch.cuda.manual_seed(int(args.seed))
    args.sample_use_kv_cache = bool(args.benchmark_use_kv_cache)
    args.sample_use_encoder_kv_cache = bool(args.benchmark_use_encoder_kv_cache)
    if args.sample_use_encoder_kv_cache and not args.sample_use_kv_cache:
        raise ValueError("--benchmark-use-encoder-kv-cache requires --benchmark-use-kv-cache")
    if (
        args.sample_use_encoder_kv_cache
        and args.e2d2_clean_compression != "none"
        and not (
            args.e2d2_clean_compression == "qformer"
            and getattr(args, "e2d2_clean_qformer_use_kv_cache", False)
        )
    ):
        raise ValueError(
            "--benchmark-use-encoder-kv-cache is not supported with clean compression yet"
        )

    tokenizer = build_tokenizer(args)
    model = _build_model()
    device = torch.device("cuda", torch.cuda.current_device())

    prompt_ids = _encode(tokenizer, args.sample_prompt)
    if not args.sample_keep_leading_bos:
        prompt_ids = _strip_leading_bos(tokenizer, prompt_ids)
    if not prompt_ids:
        prompt_ids = [_fallback_prompt_token(tokenizer)]
    prompt = torch.tensor(prompt_ids, dtype=torch.long, device=device).unsqueeze(0)

    lengths = _parse_lengths(args.benchmark_lengths)
    results = []
    payload = {
        "label": args.benchmark_label,
        "architecture": "e2d2",
        "prompt": args.sample_prompt,
        "prompt_tokens": len(prompt_ids),
        "repeats": int(args.benchmark_repeats),
        "warmup": int(args.benchmark_warmup),
        "kv_cache": bool(args.sample_use_kv_cache),
        "encoder_kv_cache": bool(args.sample_use_encoder_kv_cache),
        "kv_cache_usage": {
            "decoder_kv_cache": bool(args.sample_use_kv_cache),
            "encoder_kv_cache": bool(args.sample_use_encoder_kv_cache),
            "qformer_kv_cache": bool(
                getattr(args, "e2d2_clean_qformer_use_kv_cache", False)
            ),
            "reported_per_rank": True,
            "dtype_bytes": _dtype_bytes(args),
        },
        "e2d2_config": {
            "encoder_num_layers": int(args.encoder_num_layers),
            "decoder_num_layers": int(args.decoder_num_layers),
            "diff_block_size": int(args.e2d2_diff_block_size),
            "decoder_conditioning": args.e2d2_decoder_conditioning,
            "encoder_refresh": args.e2d2_encoder_refresh,
            "attention_backend": args.e2d2_attention_backend,
            "clean_compression": args.e2d2_clean_compression,
            "clean_compression_rate": int(args.e2d2_clean_compression_rate),
            "clean_qformer_num_layers": int(args.e2d2_clean_qformer_num_layers),
            "clean_qformer_use_kv_cache": bool(
                getattr(args, "e2d2_clean_qformer_use_kv_cache", False)
            ),
            "corrector_steps": int(args.e2d2_corrector_steps),
            "corrector_attention": args.e2d2_corrector_attention,
            "corrector_prefix_source": args.e2d2_corrector_prefix_source,
            "corrector_update_mode": args.e2d2_corrector_update_mode,
        },
        "results": results,
    }
    for length in lengths:
        args.sample_max_new_tokens = int(length)
        for _ in range(max(0, int(args.benchmark_warmup))):
            _ = generate_e2d2(model, prompt, tokenizer, args)
            torch.cuda.synchronize(device)

        timings = []
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        memory_before = _cuda_memory_snapshot(device)
        for _ in range(max(1, int(args.benchmark_repeats))):
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            output = generate_e2d2(model, prompt, tokenizer, args)
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - start
            generated_tokens = int(output.size(1) - prompt.size(1))
            timings.append(elapsed)
        memory_after = _cuda_memory_snapshot(device)

        row = {
            "length": int(length),
            "generated_tokens": generated_tokens,
            "times_sec": timings,
            "mean_sec": _mean(timings),
            "median_sec": statistics.median(timings),
            "tokens_per_sec": generated_tokens / _mean(timings),
            "kv_cache_usage": {
                **_estimate_e2d2_kv_cache_usage(
                    args,
                    batch_size=prompt.size(0),
                    generated_tokens=generated_tokens,
                ),
                "cuda_memory_before": memory_before,
                "cuda_memory_after": memory_after,
                "cuda_peak_allocated_delta_bytes": max(
                    0,
                    memory_after["max_allocated_bytes"] - memory_before["allocated_bytes"],
                ),
                "cuda_peak_reserved_delta_bytes": max(
                    0,
                    memory_after["max_reserved_bytes"] - memory_before["reserved_bytes"],
                ),
            },
        }
        results.append(row)
        print_rank_0(
            f"{args.benchmark_label}: length={length}, "
            f"mean={row['mean_sec']:.4f}s, median={row['median_sec']:.4f}s, "
            f"tok/s={row['tokens_per_sec']:.2f}"
        )
        if torch.distributed.get_rank() == 0:
            _write_output(args.benchmark_output_path, payload)

    if torch.distributed.get_rank() == 0:
        _write_output(args.benchmark_output_path, payload)
        print_rank_0(f"Wrote benchmark results to {args.benchmark_output_path}")

    torch.distributed.barrier()
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
