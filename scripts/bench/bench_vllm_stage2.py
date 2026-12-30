#!/usr/bin/env python3
"""Stage 2 Exclusive 0-Tenant Head-to-Head Re-Benchmark (Round 2 Optimizations).

Runs on a verified 0-tenant GPU with per-block tenants_before & tenants_after checks:
  - Matrix A (DIFFAR_COALESCE_HOLD_STEPS=3): Full 27-cell Stage 0 AR grid across k in {16, 8, 4}.
  - Matrix B Staggered CB (B=64, mixed Lp in [512, 6144], seed-42 Poisson trace, gen=256):
      k=16 (H=3), k=16 (H=0), k=8 (H=3), k=4 (H=3).
  - Test C: Live `vllm serve` OpenAI HTTP API smoke (H=3, k=16, 8 concurrent requests, 0 warnings).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def get_gpu_uuid(phys_gpu: int) -> str:
    return subprocess.check_output(
        ["nvidia-smi", f"--id={phys_gpu}", "--query-gpu=uuid", "--format=csv,noheader"],
        text=True,
    ).strip()


def list_gpu_apps(phys_gpu: int) -> list[str]:
    uuid = get_gpu_uuid(phys_gpu)
    lines = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory", "--format=csv,noheader"],
        text=True,
    ).strip().splitlines()
    return [line.strip() for line in lines if line.strip().startswith(uuid)]


def foreign_gpu_tenants(phys_gpu: int, allowed_pids: set[str] | None = None) -> list[str]:
    allowed = allowed_pids or {str(os.getpid())}
    out = []
    for line in list_gpu_apps(phys_gpu):
        parts = [x.strip() for x in line.split(",")]
        if len(parts) >= 2 and parts[1] not in allowed:
            out.append(line)
    return out


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * (p / 100.0)
    lo = int(math.floor(idx))
    hi = min(len(s) - 1, lo + 1)
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def _make_diffar_llm(model_path: str, adapter_path: str, stride_k: int, hold_steps: int):
    from vllm import LLM

    os.environ["VLLM_PLUGINS"] = "diffar"
    os.environ["DIFFAR_ADAPTER_PATH"] = adapter_path
    os.environ["DIFFAR_STRIDE_K"] = str(stride_k)
    os.environ["DIFFAR_ENABLE_CUDAGRAPH"] = "1"
    os.environ["DIFFAR_COALESCE_HOLD_STEPS"] = str(hold_steps)
    return LLM(
        model=model_path,
        dtype="bfloat16",
        max_model_len=10240,
        max_num_seqs=128,
        max_num_batched_tokens=16384,
        gpu_memory_utilization=0.78,
        block_size=16,
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
        disable_cascade_attn=True,
        async_scheduling=False,
        enforce_eager=True,
        hf_overrides={"architectures": ["DiffARQwen3ForCausalLM"]},
        trust_remote_code=True,
    )


def worker_matrix_a(args: argparse.Namespace) -> None:
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    tenants_before = foreign_gpu_tenants(args.phys_gpu)
    if tenants_before:
        raise RuntimeError(f"GPU {args.phys_gpu} NOT exclusive before MatrixA k={args.stride_k}: {tenants_before}")

    stride_k = args.stride_k
    hold_steps = args.hold_steps
    llm = _make_diffar_llm(args.model, args.adapter, stride_k, hold_steps)
    try:
        gen_len = 256
        prompt_lens = [256, 1024, 4096, 8192]
        batches = [1, 4, 8, 16, 32, 64, 128]
        sp = SamplingParams(temperature=0.0, max_tokens=gen_len, min_tokens=gen_len, ignore_eos=True)
        sp_prefill = SamplingParams(temperature=0.0, max_tokens=1, min_tokens=1, ignore_eos=True)

        warm_prompts = [TokensPrompt(prompt_token_ids=[1000 + i for i in range(64)]) for _ in range(4)]
        llm.generate(warm_prompts, sp, use_tqdm=False)

        results = []
        for lp in prompt_lens:
            for b in batches:
                if b * (lp + gen_len) > 580_000:
                    print(f"[Stage2 MatrixA k={stride_k} H={hold_steps}] SKIP Lp={lp} B={b} (>580k KV)", flush=True)
                    continue
                prompts = [
                    TokensPrompt(prompt_token_ids=[(1000 + r * 37 + i) % 100000 for i in range(lp)])
                    for r in range(b)
                ]
                t_pf0 = time.perf_counter()
                llm.generate(prompts, sp_prefill, use_tqdm=False)
                t_pf = time.perf_counter() - t_pf0

                times = []
                for _ in range(2):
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
                    "stride_k": stride_k,
                    "hold_steps": hold_steps,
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
                    f"[Stage2 MatrixA k={stride_k:2d} H={hold_steps}] Lp={lp:4d} B={b:3d} | "
                    f"pf={t_pf:6.3f}s e2e={mean_e2e:6.3f}s dec={mean_dec:6.3f}s | "
                    f"dec_tps={dec_tps:8.1f} tok/s (TPOT={tpot_ms:6.2f} ms)",
                    flush=True,
                )

        apps_after = list_gpu_apps(args.phys_gpu)
        # Verify only our own VLLM::EngineCore is present
        non_engine = [a for a in apps_after if "VLLM::EngineCore" not in a and str(os.getpid()) not in a]
        if non_engine:
            raise RuntimeError(f"Foreign tenant appeared during MatrixA k={stride_k}: {apps_after}")
        payload = {
            "stride_k": stride_k,
            "hold_steps": hold_steps,
            "tenants_before": tenants_before,
            "apps_after": apps_after,
            "results": results,
        }
        Path(args.part_out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    finally:
        try:
            llm.llm_engine.engine_core.shutdown()
        except Exception:
            pass


def _build_staggered_trace(num_reqs: int = 64, seed: int = 42) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    trace = []
    t_arr = 0.0
    for i in range(num_reqs):
        lp = rng.randint(512, 6144)
        if i >= 8:
            t_arr += rng.expovariate(28.0)
        trace.append({
            "req_id": f"cb_{i:03d}",
            "arrival_s": round(t_arr, 5),
            "prompt_len": lp,
            "prompt_token_ids": [(2000 + i * 53 + j) % 100000 for j in range(lp)],
        })
    return trace


def worker_matrix_b(args: argparse.Namespace) -> None:
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    tenants_before = foreign_gpu_tenants(args.phys_gpu)
    if tenants_before:
        raise RuntimeError(f"GPU {args.phys_gpu} NOT exclusive before MatrixB k={args.stride_k} H={args.hold_steps}: {tenants_before}")

    stride_k = args.stride_k
    hold_steps = args.hold_steps
    llm = _make_diffar_llm(args.model, args.adapter, stride_k, hold_steps)
    try:
        gen_len = 256
        sp = SamplingParams(temperature=0.0, max_tokens=gen_len, min_tokens=gen_len, ignore_eos=True)

        warm_prompts = [TokensPrompt(prompt_token_ids=[1000 + i for i in range(128)]) for _ in range(4)]
        llm.generate(warm_prompts, sp, use_tqdm=False)

        trace = _build_staggered_trace(num_reqs=64, seed=42)
        eng = llm.llm_engine

        run_summaries = []
        for rep in range(2):
            submitted: dict[str, float] = {}
            finished_at: dict[str, float] = {}
            tok_counts: dict[str, int] = {}

            next_idx = 0
            t_start = time.perf_counter()
            while next_idx < len(trace) or eng.has_unfinished_requests():
                now = time.perf_counter()
                elapsed = now - t_start
                while next_idx < len(trace) and trace[next_idx]["arrival_s"] <= elapsed:
                    item = trace[next_idx]
                    rid = f"{item['req_id']}_r{rep}"
                    eng.add_request(rid, TokensPrompt(prompt_token_ids=item["prompt_token_ids"]), sp)
                    submitted[rid] = time.perf_counter()
                    next_idx += 1

                if not eng.has_unfinished_requests():
                    if next_idx < len(trace):
                        sleep_s = max(0.0, trace[next_idx]["arrival_s"] - (time.perf_counter() - t_start))
                        if sleep_s > 0:
                            time.sleep(min(sleep_s, 0.005))
                    continue

                step_outs = eng.step()
                t_step = time.perf_counter()
                for ro in step_outs:
                    if ro.finished:
                        rid = ro.request_id
                        finished_at[rid] = t_step
                        tok_counts[rid] = len(ro.outputs[0].token_ids) if ro.outputs else 0

            total_wall = time.perf_counter() - t_start
            assert len(finished_at) == len(trace), f"Expected {len(trace)}, got {len(finished_at)}"
            total_out_toks = sum(tok_counts.values())
            assert total_out_toks == len(trace) * gen_len

            e2e_lats = [finished_at[r] - submitted[r] for r in finished_at]
            run_summaries.append({
                "total_wall_s": round(total_wall, 4),
                "agg_output_tok_per_s": round(total_out_toks / total_wall, 2),
                "e2e_latency_p50_s": round(percentile(e2e_lats, 50), 4),
                "e2e_latency_p95_s": round(percentile(e2e_lats, 95), 4),
                "e2e_latency_p99_s": round(percentile(e2e_lats, 99), 4),
            })
            print(
                f"[Stage2 MatrixB k={stride_k} H={hold_steps} rep={rep}] wall={total_wall:.3f}s "
                f"agg={total_out_toks/total_wall:.1f} tok/s | "
                f"e2e p50/p95/p99={run_summaries[-1]['e2e_latency_p50_s']:.3f}/"
                f"{run_summaries[-1]['e2e_latency_p95_s']:.3f}/"
                f"{run_summaries[-1]['e2e_latency_p99_s']:.3f}s",
                flush=True,
            )

        apps_after = list_gpu_apps(args.phys_gpu)
        non_engine = [a for a in apps_after if "VLLM::EngineCore" not in a and str(os.getpid()) not in a]
        if non_engine:
            raise RuntimeError(f"Foreign tenant appeared during MatrixB k={stride_k} H={hold_steps}: {apps_after}")

        keys = list(run_summaries[0].keys())
        mean_summary = {k: round(sum(r[k] for r in run_summaries) / len(run_summaries), 4) for k in keys}
        payload = {
            "stride_k": stride_k,
            "hold_steps": hold_steps,
            "num_reqs": len(trace),
            "gen_len": gen_len,
            "prompt_len_min": min(x["prompt_len"] for x in trace),
            "prompt_len_max": max(x["prompt_len"] for x in trace),
            "prompt_len_mean": round(sum(x["prompt_len"] for x in trace) / len(trace), 1),
            "trace_duration_s": trace[-1]["arrival_s"],
            "tenants_before": tenants_before,
            "apps_after": apps_after,
            "runs": run_summaries,
            "mean": mean_summary,
        }
        Path(args.part_out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    finally:
        try:
            llm.llm_engine.engine_core.shutdown()
        except Exception:
            pass


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def run_test_c_vllm_serve(
    model_path: str,
    adapter_path: str,
    phys_gpu: int,
    out_path: Path,
    log_path: Path,
) -> dict[str, Any]:
    tenants_before = foreign_gpu_tenants(phys_gpu)
    if tenants_before:
        raise RuntimeError(f"GPU {phys_gpu} NOT exclusive before vllm serve smoke: {tenants_before}")

    port = _find_free_port()
    vllm_bin = str(Path(sys.executable).parent / "vllm")
    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": str(phys_gpu),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "VLLM_PLUGINS": "diffar",
        "DIFFAR_ADAPTER_PATH": adapter_path,
        "DIFFAR_STRIDE_K": "16",
        "DIFFAR_ENABLE_CUDAGRAPH": "1",
        "DIFFAR_COALESCE_HOLD_STEPS": "3",
    })
    cmd = [
        vllm_bin,
        "serve",
        model_path,
        "--hf-overrides",
        '{"architectures":["DiffARQwen3ForCausalLM"]}',
        "--enforce-eager",
        "--block-size",
        "16",
        "--no-enable-prefix-caching",
        "--no-enable-chunked-prefill",
        "--disable-cascade-attn",
        "--no-async-scheduling",
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "4096",
        "--max-num-batched-tokens",
        "8192",
        "--max-num-seqs",
        "32",
        "--gpu-memory-utilization",
        "0.5",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    print(f"[TestC] Launching vllm serve (H=3, k=16) on 127.0.0.1:{port} ...", flush=True)
    log_f = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)

    prompts = [
        "What is 17 * 23? Answer briefly.",
        "Write a one-line Python function to check if a number is prime.",
        "Explain what paged KV caching does in two sentences.",
        "Solve for x: 3x + 7 = 28.",
        "List the first 6 Fibonacci numbers.",
        "What is the time complexity of binary search and why?",
        "Convert 100 degrees Celsius to Fahrenheit.",
        "Write a Python expression that reverses a list `a`.",
    ]

    result: dict[str, Any] = {
        "phys_gpu": phys_gpu,
        "tenants_before": tenants_before,
        "port": port,
        "stride_k": 16,
        "hold_steps": 3,
        "startup_s": None,
        "all_http_200": False,
        "num_requests": len(prompts),
        "responses": [],
        "clean_shutdown": False,
        "apps_after_shutdown": [],
        "priority_not_set_warnings": None,
        "jit_monitor_warnings": None,
    }
    try:
        t0 = time.perf_counter()
        ready = False
        while time.perf_counter() - t0 < 240.0:
            if proc.poll() is not None:
                raise RuntimeError(f"vllm serve exited early with code {proc.returncode}; see {log_path}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2.0) as resp:
                    if resp.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(1.0)
        if not ready:
            raise RuntimeError(f"vllm serve failed to become healthy within 240s; see {log_path}")
        result["startup_s"] = round(time.perf_counter() - t0, 2)
        print(f"[TestC] Ready in {result['startup_s']}s. Sending 8 concurrent requests...", flush=True)

        def _send(idx: int, user_prompt: str) -> dict[str, Any]:
            body = json.dumps({
                "model": model_path,
                "messages": [{"role": "user", "content": user_prompt}],
                "temperature": 0.0,
                "max_tokens": 96,
                "chat_template_kwargs": {"enable_thinking": False},
            }).encode("utf-8")
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            ts = time.perf_counter()
            with urllib.request.urlopen(req, timeout=120.0) as resp:
                status = resp.status
                raw = json.loads(resp.read().decode("utf-8"))
            dt = time.perf_counter() - ts
            content = raw["choices"][0]["message"]["content"]
            return {
                "idx": idx,
                "http_status": status,
                "latency_s": round(dt, 4),
                "prompt": user_prompt,
                "content": content,
                "usage": raw.get("usage", {}),
            }

        t_req0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(_send, i, p) for i, p in enumerate(prompts)]
            resps = [f.result() for f in futs]
        t_req_wall = time.perf_counter() - t_req0
        resps.sort(key=lambda x: x["idx"])
        result["wall_s_8_concurrent"] = round(t_req_wall, 4)
        result["responses"] = resps
        result["all_http_200"] = all(r["http_status"] == 200 and len(r["content"].strip()) > 0 for r in resps)
        assert result["all_http_200"], f"Some requests failed: {resps}"
        print(f"[TestC] 8/8 HTTP 200 in {t_req_wall:.3f}s! Sample[0]: {resps[0]['content'][:70]!r}", flush=True)
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=30.0)
                result["clean_shutdown"] = True
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10.0)
                result["clean_shutdown"] = False
        else:
            result["clean_shutdown"] = (proc.returncode == 0)
        log_f.close()
        time.sleep(2.0)
        result["apps_after_shutdown"] = list_gpu_apps(phys_gpu)
        log_text = log_path.read_text(encoding="utf-8", errors="ignore")
        result["priority_not_set_warnings"] = log_text.count("Priority not set for op")
        result["jit_monitor_warnings"] = sum(
            1 for ln in log_text.splitlines() if "WARNING" in ln and "jit_monitor" in ln
        )

    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        f"[TestC] SAVED {out_path} (clean_shutdown={result['clean_shutdown']}, "
        f"priority_warn={result['priority_not_set_warnings']}, jit_warn={result['jit_monitor_warnings']}, "
        f"apps_after={result['apps_after_shutdown']})",
        flush=True,
    )
    return result


def run_orchestrator(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    parts_dir = out_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    tenants_before = foreign_gpu_tenants(args.phys_gpu)
    print(f"[Stage2] phys_gpu={args.phys_gpu} tenants_before={tenants_before}", flush=True)
    if tenants_before:
        raise RuntimeError(f"GPU {args.phys_gpu} is NOT exclusive! Found: {tenants_before}")

    base_env = os.environ.copy()
    base_env["CUDA_VISIBLE_DEVICES"] = str(args.phys_gpu)
    base_env["HF_HUB_OFFLINE"] = "1"
    base_env["TRANSFORMERS_OFFLINE"] = "1"
    base_env["VLLM_PLUGINS"] = "diffar"

    def _run_child(sub_args: list[str]) -> None:
        cmd = [sys.executable, __file__, *sub_args]
        print(f"\n[Stage2] >>> Running: {' '.join(sub_args)}", flush=True)
        subprocess.run(cmd, env=base_env, check=True)
        for _ in range(30):
            if not list_gpu_apps(args.phys_gpu):
                break
            time.sleep(0.5)

    # 1. Full Matrix A (all 27 cells) for k in {16, 8, 4} with H=3
    matrix_a: dict[str, Any] = {}
    for k in (16, 8, 4):
        part = parts_dir / f"matrix_a_k{k}_h3.json"
        _run_child([
            "--worker", "matrix_a",
            "--phys-gpu", str(args.phys_gpu),
            "--model", args.model,
            "--adapter", args.adapter,
            "--stride-k", str(k),
            "--hold-steps", "3",
            "--part-out", str(part),
        ])
        matrix_a[f"k{k}"] = json.loads(part.read_text(encoding="utf-8"))

    # 2. Matrix B Staggered CB: k=16 (H=3), k=16 (H=0), k=8 (H=3), k=4 (H=3)
    matrix_b: dict[str, Any] = {}
    for tag, k, h in [
        ("diffar_k16_h3", 16, 3),
        ("diffar_k16_h0", 16, 0),
        ("diffar_k8_h3", 8, 3),
        ("diffar_k4_h3", 4, 3),
    ]:
        part = parts_dir / f"matrix_b_{tag}.json"
        _run_child([
            "--worker", "matrix_b",
            "--phys-gpu", str(args.phys_gpu),
            "--model", args.model,
            "--adapter", args.adapter,
            "--stride-k", str(k),
            "--hold-steps", str(h),
            "--part-out", str(part),
        ])
        matrix_b[tag] = json.loads(part.read_text(encoding="utf-8"))

    # Load Stage 0 AR Roofline and Stage 1 DiffAR baselines for direct cell-by-cell comparison
    ar_ref = json.loads(Path(args.stage0_json).read_text(encoding="utf-8"))
    ar_map = {(r["prompt_len"], r["batch_size"]): r for r in ar_ref["results"]}

    s1_ref = json.loads(Path(args.stage1_json).read_text(encoding="utf-8"))
    s1_maps = {
        k_key: {(r["prompt_len"], r["batch_size"]): r for r in blk["results"]}
        for k_key, blk in s1_ref["matrix_a"].items()
    }
    s0_cb_ar = s1_ref["matrix_b_staggered_cb"]["native_ar"]["mean"]

    comparisons: dict[str, list[dict[str, Any]]] = {}
    for k_key, block in matrix_a.items():
        rows = []
        s1_map = s1_maps.get(k_key, {})
        for r in block["results"]:
            key = (r["prompt_len"], r["batch_size"])
            ar = ar_map.get(key)
            s1 = s1_map.get(key)
            row: dict[str, Any] = {
                "prompt_len": r["prompt_len"],
                "batch_size": r["batch_size"],
                "r2_tpot_ms": r["tpot_ms"],
                "r2_dec_tps": r["decode_tok_per_s"],
                "r2_e2e_tps": r["e2e_tok_per_s"],
            }
            if ar:
                row.update({
                    "ar_tpot_ms": ar["tpot_ms"],
                    "ar_dec_tps": ar["decode_tok_per_s"],
                    "ar_e2e_tps": ar["e2e_tok_per_s"],
                    "r2_vs_ar_decode_speedup": round(ar["tpot_ms"] / r["tpot_ms"], 3),
                    "r2_vs_ar_e2e_speedup": round(r["e2e_tok_per_s"] / ar["e2e_tok_per_s"], 3),
                })
            if s1:
                row.update({
                    "s1_tpot_ms": s1["tpot_ms"],
                    "s1_dec_tps": s1["decode_tok_per_s"],
                    "r2_vs_s1_decode_gain": round(s1["tpot_ms"] / r["tpot_ms"], 3),
                })
            rows.append(row)
        comparisons[k_key] = rows

    cb_comparison = {"stage0_native_ar": s0_cb_ar}
    for tag, blk in matrix_b.items():
        m = blk["mean"]
        cb_comparison[tag] = {
            **m,
            "speedup_vs_ar": round(m["agg_output_tok_per_s"] / s0_cb_ar["agg_output_tok_per_s"], 3),
        }

    h2h_payload = {
        "benchmark": "vllm_0_21_0_diffar_v12_stage2_opt_head2head",
        "model": args.model,
        "adapter": args.adapter,
        "stage0_ar_ref": args.stage0_json,
        "stage1_diffar_ref": args.stage1_json,
        "phys_gpu": args.phys_gpu,
        "tenants_before": tenants_before,
        "apps_after_all_children": list_gpu_apps(args.phys_gpu),
        "matrix_a": matrix_a,
        "matrix_a_comparison": comparisons,
        "matrix_b_staggered_cb": matrix_b,
        "matrix_b_comparison": cb_comparison,
    }
    h2h_path = out_dir / "vllm_diffar_stage2_head2head.json"
    h2h_path.write_text(json.dumps(h2h_payload, indent=2), encoding="utf-8")
    print(f"\n[Stage2] SAVED {h2h_path}", flush=True)

    # 3. Test C: vllm serve OpenAI HTTP API Live Smoke (H=3, k=16)
    run_test_c_vllm_serve(
        model_path=args.model,
        adapter_path=args.adapter,
        phys_gpu=args.phys_gpu,
        out_path=out_dir / "vllm_serve_stage2_smoke.json",
        log_path=out_dir / "vllm_serve_stage2_smoke.log",
    )
    print("\n[Stage2] ALL ROUND 2 BENCHMARKS & SMOKE COMPLETE!", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--worker", choices=["matrix_a", "matrix_b"], default=None)
    p.add_argument("--stride-k", type=int, default=16)
    p.add_argument("--hold-steps", type=int, default=3)
    p.add_argument("--phys-gpu", type=int, required=True)
    p.add_argument("--model", default=os.environ.get("DIFFAR_BASE_MODEL", "Qwen/Qwen3-4B"))
    p.add_argument(
        "--adapter",
        default=os.environ.get("DIFFAR_ADAPTER_PATH", "BellXP/DiffAR-Qwen3-4B-Adapter"),
    )
    p.add_argument(
        "--stage0-json",
        default=os.environ.get("STAGE0_JSON", "vllm_ar_roofline.json"),
    )
    p.add_argument(
        "--stage1-json",
        default=os.environ.get("STAGE1_JSON", "vllm_diffar_head2head.json"),
    )
    p.add_argument(
        "--out-dir",
        default=os.environ.get("OUT_DIR", "out/vllm_stage2"),
    )
    p.add_argument("--part-out", default="")
    args = p.parse_args()
    if args.worker == "matrix_a":
        worker_matrix_a(args)
    elif args.worker == "matrix_b":
        worker_matrix_b(args)
    else:
        run_orchestrator(args)


if __name__ == "__main__":
    main()
