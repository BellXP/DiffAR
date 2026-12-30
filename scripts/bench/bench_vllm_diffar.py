#!/usr/bin/env python3
"""Throughput & latency benchmark for DiffAR v1.2 zero-patch vLLM 0.21.0 serving."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path


def _build_prompts(model_path: str, prompt_len: int, concurrency: int) -> list[dict]:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path)
    base = (
        "The history of artificial intelligence began in antiquity, with myths, stories and rumors "
        "of artificial beings endowed with intelligence or consciousness by master craftsmen. "
        "Modern transformer language models enable high-throughput parallel serving on modern GPUs. "
    ) * 128
    ids = tok.encode(base, add_special_tokens=False)
    while len(ids) < prompt_len + concurrency:
        ids = ids + ids
    return [{"prompt_token_ids": ids[i : i + prompt_len]} for i in range(concurrency)]


def run_bench(
    *,
    model_path: str,
    adapter_path: str | None,
    stride_k: int,
    concurrency: int,
    prompt_len: int,
    gen_len: int,
    cudagraph: bool,
    gpu_memory_utilization: float,
    max_model_len: int,
    warmup_runs: int = 1,
    timed_runs: int = 3,
) -> dict:
    from vllm import LLM, SamplingParams

    is_diffar = adapter_path is not None
    if is_diffar:
        os.environ["DIFFAR_ADAPTER_PATH"] = str(adapter_path)
        os.environ["DIFFAR_STRIDE_K"] = str(stride_k)
        os.environ["DIFFAR_ENABLE_CUDAGRAPH"] = "1" if cudagraph else "0"
        os.environ.setdefault("VLLM_PLUGINS", "diffar")
    else:
        os.environ.setdefault("VLLM_PLUGINS", "")

    prompts = _build_prompts(model_path, prompt_len, concurrency)
    sp = SamplingParams(temperature=0.0, max_tokens=gen_len, ignore_eos=True)

    llm_kwargs: dict = dict(
        model=model_path,
        dtype="bfloat16",
        max_model_len=max_model_len,
        block_size=16,
        gpu_memory_utilization=gpu_memory_utilization,
        max_num_seqs=max(concurrency, 16),
        max_num_batched_tokens=max(max_model_len, max(concurrency, 16) * 16),
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
        disable_cascade_attn=True,
        async_scheduling=False,
    )
    if is_diffar:
        llm_kwargs["hf_overrides"] = {"architectures": ["DiffARQwen3ForCausalLM"]}
        llm_kwargs["enforce_eager"] = True
    else:
        llm_kwargs["enforce_eager"] = not cudagraph

    llm = LLM(**llm_kwargs)

    # Warmup
    for _ in range(warmup_runs):
        _ = llm.generate(prompts, sp, use_tqdm=False)

    latencies: list[float] = []
    total_out_tokens = 0
    for _ in range(timed_runs):
        t0 = time.perf_counter()
        outs = llm.generate(prompts, sp, use_tqdm=False)
        t1 = time.perf_counter()
        latencies.append(t1 - t0)
        total_out_tokens = sum(len(o.outputs[0].token_ids) for o in outs)

    mean_lat = sum(latencies) / len(latencies)
    out_tok_s = total_out_tokens / mean_lat
    tot_tok_s = (concurrency * prompt_len + total_out_tokens) / mean_lat
    res = {
        "mode": f"diffar_k{stride_k}" if is_diffar else "base_ar",
        "cudagraph": cudagraph,
        "concurrency": concurrency,
        "prompt_len": prompt_len,
        "gen_len": gen_len,
        "mean_e2e_sec": round(mean_lat, 4),
        "output_tok_per_sec": round(out_tok_s, 2),
        "total_tok_per_sec": round(tot_tok_s, 2),
        "per_req_tok_per_sec": round(out_tok_s / concurrency, 2),
        "latencies_sec": [round(x, 4) for x in latencies],
    }
    del llm
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark DiffAR v1.2 vLLM 0.21.0 serving")
    parser.add_argument("--model", required=True, help="Path to HF Qwen3-4B model")
    parser.add_argument("--adapter", default=None, help="Path to DiffAR v1.2 adapter dir (omit for Base-AR)")
    parser.add_argument("--stride-k", type=int, default=16, choices=[1, 4, 8, 16])
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--prompt-len", type=int, default=256)
    parser.add_argument("--gen-len", type=int, default=128)
    parser.add_argument("--no-cudagraph", action="store_true")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--warmup-runs", type=int, default=1)
    parser.add_argument("--timed-runs", type=int, default=3)
    parser.add_argument("--out-json", default=None)
    args = parser.parse_args()

    res = run_bench(
        model_path=args.model,
        adapter_path=args.adapter,
        stride_k=args.stride_k,
        concurrency=args.concurrency,
        prompt_len=args.prompt_len,
        gen_len=args.gen_len,
        cudagraph=not args.no_cudagraph,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        warmup_runs=args.warmup_runs,
        timed_runs=args.timed_runs,
    )
    print(json.dumps(res, indent=2))
    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
