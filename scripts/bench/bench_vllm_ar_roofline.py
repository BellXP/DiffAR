#!/usr/bin/env python3
"""Stage 0 Exclusive 0-Tenant vLLM 0.21.0 Native Qwen3-4B AR Roofline Benchmark.

Measures native vLLM 0.21.0 Qwen3-4B AR decode throughput & TPOT across
concurrency B in {1, 4, 8, 16, 32, 64, 128} and prompt lengths
Lp in {256, 1024, 4096, 8192} (gen_len=256, ignore_eos=True, greedy)
on a single exclusive 0-tenant L20X GPU.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import argparse

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
# Default to clean stock vLLM (zero plugins loaded) for native AR baselines.
os.environ.setdefault("VLLM_PLUGINS", "")

from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt


def gpu_tenants(phys_gpu: int) -> list[str]:
    uuid = subprocess.check_output(
        ["nvidia-smi", f"--id={phys_gpu}", "--query-gpu=uuid", "--format=csv,noheader"],
        text=True,
    ).strip()
    apps = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory", "--format=csv,noheader"],
        text=True,
    ).strip().splitlines()
    my_pid = str(os.getpid())
    foreign = []
    for line in apps:
        if not line.strip():
            continue
        parts = [x.strip() for x in line.split(",")]
        if parts[0] == uuid and parts[1] != my_pid:
            foreign.append(line.strip())
    return foreign


def main() -> None:
    parser = argparse.ArgumentParser(description="Native vLLM 0.21.0 AR Roofline Benchmark")
    parser.add_argument("--phys-gpu", type=int, default=int(os.environ.get("PHYS_GPU", "0")))
    parser.add_argument("--model", default=os.environ.get("DIFFAR_BASE_MODEL", "Qwen/Qwen3-4B"))
    parser.add_argument("--out", default=os.environ.get("OUT_JSON", "vllm_ar_roofline.json"))
    args = parser.parse_args()
    phys_gpu = args.phys_gpu
    model_path = args.model
    out_path = Path(args.out)
    tenants_before = gpu_tenants(phys_gpu)
    print(f"[Stage0] phys_gpu={phys_gpu} tenants_before={tenants_before}", flush=True)
    if tenants_before:
        raise RuntimeError(f"GPU {phys_gpu} not exclusive: {tenants_before}")

    llm = LLM(
        model=model_path,
        dtype="bfloat16",
        max_model_len=10240,
        max_num_seqs=128,
        max_num_batched_tokens=16384,
        gpu_memory_utilization=0.78,
        enable_prefix_caching=False,
        enforce_eager=False,
        trust_remote_code=True,
    )

    gen_len = 256
    prompt_lens = [256, 1024, 4096, 8192]
    batches = [1, 4, 8, 16, 32, 64, 128]
    sp = SamplingParams(temperature=0.0, max_tokens=gen_len, min_tokens=gen_len, ignore_eos=True)

    # Warmup
    warm_prompts = [TokensPrompt(prompt_token_ids=[1000 + i for i in range(64)]) for _ in range(4)]
    llm.generate(warm_prompts, sp, use_tqdm=False)

    results = []
    for lp in prompt_lens:
        for b in batches:
            # Skip OOM-risky combinations only if needed (128 * 8448 = 1.08M KV tokens; 4B Qwen3 KV ~144 KB/tok -> ~150 GiB!)
            # Qwen3-4B: 36L * 2(K,V) * 8 KV heads * 128 dim * 2 B = 147,456 B/tok (~144 KiB/tok).
            # 115 GiB KV budget holds ~830k tokens. Check b * (lp + gen_len) <= 720_000.
            if b * (lp + gen_len) > 580_000:
                print(f"[Stage0] SKIP Lp={lp} B={b} (KV tokens {b*(lp+gen_len):,} > 580k budget)", flush=True)
                continue
            # Use distinct token IDs per request so no accidental caching
            prompts = [
                TokensPrompt(prompt_token_ids=[(1000 + r * 37 + i) % 100000 for i in range(lp)])
                for r in range(b)
            ]
            # 1 warmup + 2 timed runs (measure both total e2e and approximate prefill-subtracted decode!)
            sp_prefill = SamplingParams(temperature=0.0, max_tokens=1, min_tokens=1, ignore_eos=True)
            t_pf0 = time.perf_counter()
            llm.generate(prompts, sp_prefill, use_tqdm=False)
            t_pf = time.perf_counter() - t_pf0

            times = []
            for rep in range(2):
                t0 = time.perf_counter()
                outs = llm.generate(prompts, sp, use_tqdm=False)
                dt = time.perf_counter() - t0
                actual_gen = sum(len(o.outputs[0].token_ids) for o in outs)
                assert actual_gen == b * gen_len, f"Expected {b*gen_len}, got {actual_gen}"
                times.append(dt)

            mean_e2e = sum(times) / len(times)
            mean_dec = max(1e-6, mean_e2e - t_pf)
            e2e_tps = (b * gen_len) / mean_e2e
            dec_tps = (b * (gen_len - 1)) / mean_dec
            tpot_ms = 1000.0 * mean_dec / (gen_len - 1)
            rec = {
                "prompt_len": lp,
                "batch_size": b,
                "gen_len": gen_len,
                "prefill_s": round(t_pf, 4),
                "e2e_times_s": [round(x, 4) for x in times],
                "mean_e2e_s": round(mean_e2e, 4),
                "mean_decode_s": round(mean_dec, 4),
                "e2e_tok_per_s": round(e2e_tps, 2),
                "decode_tok_per_s": round(dec_tps, 2),
                "per_req_decode_tok_per_s": round(dec_tps / b, 2),
                "tpot_ms": round(tpot_ms, 3),
            }
            results.append(rec)
            print(
                f"[Stage0] Lp={lp:4d} B={b:3d} | pf={t_pf:6.3f}s e2e={mean_e2e:6.3f}s dec={mean_dec:6.3f}s | "
                f"dec_tps={dec_tps:8.1f} tok/s ({dec_tps/b:6.1f}/req, TPOT={tpot_ms:6.2f} ms)",
                flush=True,
            )

    # Check foreign tenants (excluding our own VLLM::EngineCore child)
    uuid = subprocess.check_output(
        ["nvidia-smi", f"--id={phys_gpu}", "--query-gpu=uuid", "--format=csv,noheader"],
        text=True,
    ).strip()
    apps_after = [
        line.strip()
        for line in subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory", "--format=csv,noheader"],
            text=True,
        ).strip().splitlines()
        if line.strip().startswith(uuid)
    ]
    payload = {
        "benchmark": "vllm_0_21_0_qwen3_4b_ar_roofline",
        "model": model_path,
        "phys_gpu": phys_gpu,
        "tenants_before": tenants_before,
        "apps_after": apps_after,
        "results": results,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[Stage0] SAVED {out_path} ({len(results)} cells)", flush=True)


if __name__ == "__main__":
    main()
