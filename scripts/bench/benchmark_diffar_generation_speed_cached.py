#!/usr/bin/env python
"""Speed benchmark for the block-refresh KV-cached sampler of DiffAR checkpoints
supporting causal clean-stream block refresh (``prefix+cs+ar`` and ``fuse+cs+ar``).

The sampler is ``megatron_diffar.generate.generate_block_refresh_cached``;
the protocol mirrors ``benchmark_diffar_generation_speed.py`` (2048-token
generation, 4-token prompt, KV cache on both sides, single GPU).

Cached layout (mirrors the uncached generate_diffar semantics exactly):

* encoder: the clean stream is token-causal
  (make_causal_clean_encoder_allowed_mask), so its K/V are cached per layer
  and extended one block at a time with a causal-within-chunk mask.  The
  current noisy block is encoded once per block (encoder_refresh=block),
  attending to every cached clean entry (all earlier blocks) plus
  bidirectional within the block.
* decoder: per layer the fused KV is
  [block prefix-token KV (appended per generated token),
   clean-stream KV (prefilled once per block, token-causal),
   noisy-stream KV (appended per token, causal inside the block)].
  A noisy query at position p may attend every cached entry (prefix tokens
  q < p in the block, all clean entries from earlier blocks, noisy entries
  q <= p), so the decode step needs no attention mask.
* The auxiliary clean-stream decoder queries feed only the clean-stream KV
  entries (clean queries attend clean KV only), so they are prefilled once
  per committed block instead of being recomputed per token.

--validate-cached compares cached vs uncached greedy token ids for several
prompt lengths and reports exact-match / divergence statistics.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import time
from pathlib import Path

import torch

from megatron.core.tokenizers.utils.build_tokenizer import build_tokenizer
from megatron.core.typed_torch import apply_module
from megatron.training import get_args, print_rank_0
from megatron.training.initialize import initialize_megatron

from megatron_diffar.generate import (
    BLOCK_REFRESH_CONDITIONING,
    BLOCK_REFRESH_CONDITIONINGS,
    _build_model,
    _encode,
    _fallback_prompt_token,
    _strip_leading_bos,
    generate_block_refresh_cached,
    generate_diffar,
)
from megatron_diffar.model import FUSE_CONDITIONING_MODES
from benchmark_diffar_generation_speed import (
    _add_benchmark_args,
    _cuda_memory_snapshot,
    _dtype_bytes,
    _estimate_attention_kv_cache_bytes,
    _mean,
    _parse_lengths,
    _write_output,
)

_VALIDATION_PROMPT_TEXT = (
    "The history of artificial intelligence began in antiquity, with myths, "
    "stories and rumors of artificial beings endowed with intelligence or "
    "consciousness by master craftsmen. The seeds of modern AI were planted by "
    "philosophers who attempted to describe the process of human thinking as "
    "the mechanical manipulation of symbols. This work culminated in the "
    "invention of the programmable digital computer in the 1940s, a machine "
    "based on the abstract essence of mathematical reasoning. Researchers "
    "then began to ask whether it might be possible to build an electronic "
    "brain that could perform the same tasks. The field of artificial "
    "intelligence research was founded at a workshop held on the campus of "
    "Dartmouth College during the summer of 1956, and those who attended "
    "would become the leaders of AI research for decades."
)


def _add_validation_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    # _add_benchmark_args already chains _add_sampling_args.
    parser = _add_benchmark_args(parser)
    group = parser.add_argument_group("cached sampler validation")
    group.add_argument(
        "--validate-cached",
        action="store_true",
        help="Run cached-vs-uncached greedy validation probes before benchmarking.",
    )
    group.add_argument(
        "--validation-prompt-lengths",
        type=str,
        default="4,32,128",
        help="Comma-separated probe prompt token lengths for validation.",
    )
    group.add_argument(
        "--validation-new-tokens",
        type=int,
        default=256,
        help="Generated tokens per validation probe (greedy).",
    )
    group.add_argument(
        "--validation-output-path",
        type=str,
        default=None,
        help="Where to write the validation report JSON.",
    )
    return parser


def _compare_generated(
    cached: torch.Tensor, uncached: torch.Tensor, prompt_len: int
) -> dict:
    cached_ids = [int(v) for v in cached[0, prompt_len:].tolist()]
    uncached_ids = [int(v) for v in uncached[0, prompt_len:].tolist()]
    n = min(len(cached_ids), len(uncached_ids))
    matches = [cached_ids[i] == uncached_ids[i] for i in range(n)]
    first_divergence = next((i for i, ok in enumerate(matches) if not ok), None)
    return {
        "compared_tokens": n,
        "exact_match": all(matches) and len(cached_ids) == len(uncached_ids),
        "first_divergence_position": first_divergence,
        "top1_agreement_rate": (sum(matches) / n) if n else 1.0,
        "cached_ids": cached_ids,
        "uncached_ids": uncached_ids,
    }


def _run_validation(model, tokenizer, args, device) -> dict:
    prompt_lengths = [
        int(item)
        for item in args.validation_prompt_lengths.split(",")
        if item.strip()
    ]
    prompt_ids = _encode(tokenizer, _VALIDATION_PROMPT_TEXT)
    if len(prompt_ids) < max(prompt_lengths):
        raise ValueError(
            "Validation prompt text is too short for the requested prompt lengths."
        )

    original = {
        "sample_max_new_tokens": args.sample_max_new_tokens,
        "sample_temperature": args.sample_temperature,
        "sample_top_k": args.sample_top_k,
        "sample_top_p": args.sample_top_p,
        "sample_use_kv_cache": args.sample_use_kv_cache,
        "sample_use_encoder_kv_cache": args.sample_use_encoder_kv_cache,
    }
    args.sample_max_new_tokens = int(args.validation_new_tokens)
    args.sample_temperature = 0.0
    args.sample_top_k = 0
    args.sample_top_p = 1.0
    try:
        checks = []
        for prompt_len in prompt_lengths:
            prompt = (
                torch.tensor(prompt_ids[:prompt_len], dtype=torch.long, device=device)
                .unsqueeze(0)
            )
            args.sample_use_kv_cache = False
            args.sample_use_encoder_kv_cache = False
            uncached = generate_diffar(model, prompt, tokenizer, args)
            torch.cuda.synchronize(device)

            args.sample_use_kv_cache = True
            args.sample_use_encoder_kv_cache = True
            cached = generate_block_refresh_cached(model, prompt, tokenizer, args)
            torch.cuda.synchronize(device)

            comparison = _compare_generated(cached, uncached, prompt.size(1))
            comparison["prompt_tokens"] = prompt_len
            comparison["prompt_ids"] = prompt_ids[:prompt_len]
            checks.append(comparison)
            print_rank_0(
                f"[validate-cached] prompt_tokens={prompt_len}: "
                f"exact_match={comparison['exact_match']}, "
                f"first_divergence={comparison['first_divergence_position']}, "
                f"top1_agreement={comparison['top1_agreement_rate']:.4f}"
            )
    finally:
        for key, value in original.items():
            setattr(args, key, value)

    exact_matches = sum(1 for check in checks if check["exact_match"])
    return {
        "conditioning": args.diffar_decoder_conditioning,
        "generation": "greedy (temperature 0, top-k 0, top-p 1)",
        "new_tokens_per_prompt": int(args.validation_new_tokens),
        "prompt_lengths": prompt_lengths,
        "exact_match_rate": (exact_matches / len(checks)) if checks else 0.0,
        "prompts": checks,
    }


def _estimate_block_refresh_kv_cache_usage(args, *, batch_size: int, generated_tokens: int) -> dict:
    block_size = int(args.diffar_block_size)
    max_prefix_len = max(0, int(args.seq_length) - block_size)
    clean_cache_len = min(max_prefix_len, generated_tokens)
    if args.diffar_decoder_conditioning in FUSE_CONDITIONING_MODES:
        # Decoder live KV per layer: 2-stream [clean-stream cache | block noisy stream].
        decoder_context_len = clean_cache_len + block_size
        estimate_note = (
            "Shape estimate for live cache tensors (decoder: 2-stream Fuse "
            "clean-stream KV + block noisy KV per layer; encoder: clean-stream "
            "KV); CUDA peak deltas below are measured."
        )
    else:
        # Decoder fused KV per layer: block prefix tokens + clean-stream cache + block noisy stream.
        decoder_context_len = block_size + clean_cache_len + block_size
        estimate_note = (
            "Shape estimate for live cache tensors (decoder: block prefix tokens "
            "+ clean-stream KV + block noisy KV per layer; encoder: clean-stream "
            "KV); CUDA peak deltas below are measured."
        )
    decoder_bytes = _estimate_attention_kv_cache_bytes(
        args,
        num_layers=int(args.decoder_num_layers),
        batch_size=batch_size,
        sequence_length=decoder_context_len,
    )
    encoder_bytes = _estimate_attention_kv_cache_bytes(
        args,
        num_layers=int(args.encoder_num_layers),
        batch_size=batch_size,
        sequence_length=clean_cache_len,
    )
    return {
        "estimated_decoder_kv_cache_bytes_per_rank": decoder_bytes,
        "estimated_encoder_kv_cache_bytes_per_rank": encoder_bytes,
        "estimated_qformer_kv_cache_bytes_per_rank": 0,
        "estimated_total_kv_cache_bytes_per_rank": decoder_bytes + encoder_bytes,
        "estimate_note": estimate_note,
    }


def main() -> None:
    initialize_megatron(
        extra_args_provider=_add_validation_args,
        args_defaults={"tokenizer_type": "GPT2BPETokenizer"},
    )
    args = get_args()
    if args.pipeline_model_parallel_size > 1:
        raise ValueError("DiffAR benchmark expects pipeline model parallel size 1.")
    if args.context_parallel_size > 1:
        raise ValueError("DiffAR benchmark expects context parallel size 1.")
    if args.diffar_decoder_conditioning not in BLOCK_REFRESH_CONDITIONINGS:
        raise ValueError(
            "This benchmark requires --diffar-decoder-conditioning in "
            f"{sorted(BLOCK_REFRESH_CONDITIONINGS)}, got {args.diffar_decoder_conditioning!r}."
        )
    if getattr(args, "diffar_clean_compression", "none") != "none":
        raise ValueError(
            "DiffAR block-refresh cached benchmark requires --diffar-clean-compression none."
        )
    if bool(getattr(args, "multi_latent_attention", False)):
        raise ValueError("DiffAR block-refresh cached benchmark does not support MLA yet.")

    torch.manual_seed(int(args.seed))
    torch.cuda.manual_seed(int(args.seed))
    args.sample_use_kv_cache = bool(args.benchmark_use_kv_cache)
    args.sample_use_encoder_kv_cache = bool(args.benchmark_use_encoder_kv_cache)
    if args.sample_use_encoder_kv_cache and not args.sample_use_kv_cache:
        raise ValueError("--benchmark-use-encoder-kv-cache requires --benchmark-use-kv-cache")

    encoder_layers = int(args.encoder_num_layers or args.num_layers)
    decoder_layers = (
        int(args.decoder_num_layers)
        if args.decoder_num_layers is not None
        else int(args.num_layers)
    )
    keep_base = os.environ.get("DIFFAR_EVAL_KEEP_BASE_NUM_LAYERS")
    if keep_base == "1":
        args.num_layers = encoder_layers
    elif keep_base == "0" or args.diffar_decoder_conditioning in FUSE_CONDITIONING_MODES:
        args.num_layers = encoder_layers + decoder_layers

    tokenizer = build_tokenizer(args)
    if int(getattr(args, "diffar_eod_token_id", -1)) == -1:
        eod = getattr(tokenizer, "eod", None)
        args.diffar_eod_token_id = int(eod) if eod is not None else -2
    model = _build_model()
    device = torch.device("cuda", torch.cuda.current_device())

    validation_report = None
    if args.validate_cached:
        validation_report = _run_validation(model, tokenizer, args, device)
        if args.validation_output_path and torch.distributed.get_rank() == 0:
            _write_output(args.validation_output_path, validation_report)
            print_rank_0(f"Wrote cached-vs-uncached validation report to {args.validation_output_path}")

    prompt_ids = _encode(tokenizer, args.sample_prompt)
    if not args.sample_keep_leading_bos:
        prompt_ids = _strip_leading_bos(tokenizer, prompt_ids)
    if not prompt_ids:
        prompt_ids = [_fallback_prompt_token(tokenizer)]
    prompt = torch.tensor(prompt_ids, dtype=torch.long, device=device).unsqueeze(0)

    lengths = _parse_lengths(args.benchmark_lengths)
    results = []
    validation_summary = None
    if validation_report is not None:
        prompt_key = (
            "prompts"
            if "prompts" in validation_report
            else ("checks" if "checks" in validation_report else None)
        )
        if prompt_key is not None:
            validation_summary = {
                key: value for key, value in validation_report.items() if key != prompt_key
            }
            validation_summary[prompt_key] = [
                {
                    k: v
                    for k, v in check.items()
                    if k not in ("cached_ids", "uncached_ids", "prompt_ids")
                }
                for check in validation_report[prompt_key]
            ]
        else:
            validation_summary = dict(validation_report)
    payload = {
        "label": args.benchmark_label,
        "architecture": "diffar",
        "generation_path": "block-refresh-cached",
        "prompt": args.sample_prompt,
        "prompt_tokens": len(prompt_ids),
        "repeats": int(args.benchmark_repeats),
        "warmup": int(args.benchmark_warmup),
        "kv_cache": bool(args.sample_use_kv_cache),
        "encoder_kv_cache": bool(args.sample_use_encoder_kv_cache),
        "kv_cache_usage": {
            "decoder_kv_cache": bool(args.sample_use_kv_cache),
            "encoder_kv_cache": bool(args.sample_use_encoder_kv_cache),
            "qformer_kv_cache": False,
            "reported_per_rank": True,
            "dtype_bytes": _dtype_bytes(args),
        },
        "diffar_config": {
            "encoder_num_layers": int(args.encoder_num_layers),
            "decoder_num_layers": int(args.decoder_num_layers),
            "block_size": int(args.diffar_block_size),
            "decoder_conditioning": args.diffar_decoder_conditioning,
            "refresh_mode": args.diffar_refresh_mode,
            "attention_backend": args.diffar_attention_backend,
            "clean_compression": args.diffar_clean_compression,
            "clean_compression_rate": int(args.diffar_clean_compression_rate),
            "clean_qformer_num_layers": int(args.diffar_clean_qformer_num_layers),
            "clean_qformer_use_kv_cache": False,
        },
        "validation": validation_summary,
        "results": results,
    }
    for length in lengths:
        args.sample_max_new_tokens = int(length)
        for _ in range(max(0, int(args.benchmark_warmup))):
            _ = generate_block_refresh_cached(model, prompt, tokenizer, args)
            torch.cuda.synchronize(device)

        timings = []
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        memory_before = _cuda_memory_snapshot(device)
        for _ in range(max(1, int(args.benchmark_repeats))):
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            output = generate_block_refresh_cached(model, prompt, tokenizer, args)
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
                **_estimate_block_refresh_kv_cache_usage(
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
