#!/usr/bin/env python3
"""Stage 2 Long-Generation Benchmarks (Matrix C Output-Length Scaling & Matrix B-Long CB).

Runs all 4 engines (Native vLLM 0.21.0 FULL-CG AR, DiffAR k=16/8/4 with H=3) sequentially
on the SAME exclusive 0-tenant physical GPU, verifying tenants_before == [] and zero
foreign tenants after every engine block.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ENGINES = [
    ("native_ar", "ar", None, None),
    ("diffar_k16", "diffar", 16, 3),
    ("diffar_k8", "diffar", 8, 3),
    ("diffar_k4", "diffar", 4, 3),
]

MATRIX_C_LP_B = [
    (256, 1),
    (256, 16),
    (256, 64),
    (4096, 1),
    (4096, 16),
    (4096, 64),
    (8192, 1),
    (8192, 32),
]
MATRIX_C_GEN_LENS = [256, 1024, 2048, 4096]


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


def assert_only_our_engine_on_gpu(phys_gpu: int, label: str) -> list[str]:
    apps = list_gpu_apps(phys_gpu)
    foreign = [a for a in apps if "VLLM::EngineCore" not in a and str(os.getpid()) not in a]
    if foreign:
        raise RuntimeError(f"Foreign tenant detected during {label} on GPU {phys_gpu}: {apps}")
    return apps


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * (p / 100.0)
    lo = int(math.floor(idx))
    hi = min(len(s) - 1, lo + 1)
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def _make_llm(mode: str, model_path: str, adapter_path: str, stride_k: int | None, hold_steps: int | None, max_model_len: int):
    from vllm import LLM

    if mode == "ar":
        os.environ["VLLM_PLUGINS"] = ""
        return LLM(
            model=model_path,
            dtype="bfloat16",
            max_model_len=max_model_len,
            max_num_seqs=128,
            max_num_batched_tokens=16384,
            gpu_memory_utilization=0.78,
            enable_prefix_caching=False,
            enforce_eager=False,
            trust_remote_code=True,
        )
    assert stride_k is not None and hold_steps is not None
    os.environ["VLLM_PLUGINS"] = "diffar"
    os.environ["DIFFAR_ADAPTER_PATH"] = adapter_path
    os.environ["DIFFAR_STRIDE_K"] = str(stride_k)
    os.environ["DIFFAR_ENABLE_CUDAGRAPH"] = "1"
    os.environ["DIFFAR_COALESCE_HOLD_STEPS"] = str(hold_steps)
    return LLM(
        model=model_path,
        dtype="bfloat16",
        max_model_len=max_model_len,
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


def _mandatory_warmup(llm) -> None:
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    sp_w = SamplingParams(temperature=0.0, max_tokens=64, min_tokens=64, ignore_eos=True)
    p1 = [TokensPrompt(prompt_token_ids=[1000 + i for i in range(256)])]
    p4 = [TokensPrompt(prompt_token_ids=[1000 + r * 31 + i for i in range(256)]) for r in range(4)]
    for _ in range(3):
        llm.generate(p1, sp_w, use_tqdm=False)
    for _ in range(2):
        llm.generate(p4, sp_w, use_tqdm=False)


def _steady_mean(times: list[float]) -> float:
    if len(times) <= 2:
        return sum(times) / len(times)
    # If 3 reps were run due to >5% spread, drop outlier and average the 2 closest steady runs (or median)
    s = sorted(times)
    if abs(s[1] - s[0]) <= abs(s[2] - s[1]):
        return (s[0] + s[1]) / 2.0
    return (s[1] + s[2]) / 2.0


def worker_matrix_c(args: argparse.Namespace) -> None:
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    tenants_before = foreign_gpu_tenants(args.phys_gpu)
    if tenants_before:
        raise RuntimeError(f"GPU {args.phys_gpu} NOT exclusive before MatrixC {args.tag}: {tenants_before}")

    llm = _make_llm(args.mode, args.model, args.adapter, args.stride_k, args.hold_steps, max_model_len=12288)
    try:
        _mandatory_warmup(llm)
        sp_pf = SamplingParams(temperature=0.0, max_tokens=1, min_tokens=1, ignore_eos=True)

        # Measure prefill_s cleanly once per (Lp, B): 1 warmup + 2 timed runs
        prefill_map: dict[tuple[int, int], float] = {}
        prompts_map: dict[tuple[int, int], list[Any]] = {}
        for lp, b in MATRIX_C_LP_B:
            prompts = [
                TokensPrompt(prompt_token_ids=[(1000 + r * 37 + i) % 100000 for i in range(lp)])
                for r in range(b)
            ]
            prompts_map[(lp, b)] = prompts
            llm.generate(prompts, sp_pf, use_tqdm=False)  # warmup
            pf_ts = []
            for _ in range(2):
                t0 = time.perf_counter()
                llm.generate(prompts, sp_pf, use_tqdm=False)
                pf_ts.append(time.perf_counter() - t0)
            prefill_map[(lp, b)] = sum(pf_ts) / len(pf_ts)

        results = []
        for lp, b in MATRIX_C_LP_B:
            prompts = prompts_map[(lp, b)]
            t_pf = prefill_map[(lp, b)]
            for gen_len in MATRIX_C_GEN_LENS:
                sp = SamplingParams(temperature=0.0, max_tokens=gen_len, min_tokens=gen_len, ignore_eos=True)
                times = []
                for _ in range(2):
                    t0 = time.perf_counter()
                    outs = llm.generate(prompts, sp, use_tqdm=False)
                    dt = time.perf_counter() - t0
                    actual_gen = sum(len(o.outputs[0].token_ids) for o in outs)
                    assert actual_gen == b * gen_len, f"Expected {b*gen_len}, got {actual_gen}"
                    times.append(dt)
                spread = (max(times) - min(times)) / max(min(times), 1e-9)
                if spread > 0.05:
                    t0 = time.perf_counter()
                    outs = llm.generate(prompts, sp, use_tqdm=False)
                    dt = time.perf_counter() - t0
                    assert sum(len(o.outputs[0].token_ids) for o in outs) == b * gen_len
                    times.append(dt)

                mean_e2e = _steady_mean(times)
                mean_dec = max(1e-6, mean_e2e - t_pf)
                e2e_tps = (b * gen_len) / mean_e2e
                dec_tps = (b * (gen_len - 1)) / mean_dec
                tpot_ms = 1000.0 * mean_dec / (gen_len - 1)
                rec = {
                    "engine": args.tag,
                    "prompt_len": lp,
                    "batch_size": b,
                    "gen_len": gen_len,
                    "prefill_s": round(t_pf, 4),
                    "e2e_times_s": [round(x, 4) for x in times],
                    "spread_pct": round(100.0 * (max(times) - min(times)) / max(min(times), 1e-9), 2),
                    "mean_e2e_s": round(mean_e2e, 4),
                    "mean_decode_s": round(mean_dec, 4),
                    "e2e_tok_per_s": round(e2e_tps, 2),
                    "decode_tok_per_s": round(dec_tps, 2),
                    "tpot_ms": round(tpot_ms, 3),
                }
                results.append(rec)
                print(
                    f"[MatrixC {args.tag:10s}] Lp={lp:4d} B={b:2d} gen={gen_len:4d} | "
                    f"pf={t_pf:5.3f}s e2e={mean_e2e:6.3f}s | e2e={e2e_tps:8.1f} tok/s "
                    f"dec={dec_tps:8.1f} tok/s (TPOT={tpot_ms:5.2f}ms, spread={rec['spread_pct']:.1f}%)",
                    flush=True,
                )

        apps_after = assert_only_our_engine_on_gpu(args.phys_gpu, f"MatrixC {args.tag}")
        payload = {
            "engine": args.tag,
            "mode": args.mode,
            "stride_k": args.stride_k,
            "hold_steps": args.hold_steps,
            "phys_gpu": args.phys_gpu,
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


def worker_matrix_b_long(args: argparse.Namespace) -> None:
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    tenants_before = foreign_gpu_tenants(args.phys_gpu)
    if tenants_before:
        raise RuntimeError(f"GPU {args.phys_gpu} NOT exclusive before MatrixB-Long {args.tag}: {tenants_before}")

    llm = _make_llm(args.mode, args.model, args.adapter, args.stride_k, args.hold_steps, max_model_len=10240)
    try:
        _mandatory_warmup(llm)
        trace = _build_staggered_trace(num_reqs=64, seed=42)
        eng = llm.llm_engine

        by_gen: dict[str, Any] = {}
        for gen_len in (1024, 2048):
            sp = SamplingParams(temperature=0.0, max_tokens=gen_len, min_tokens=gen_len, ignore_eos=True)
            runs = []
            for rep in range(2):
                submitted: dict[str, float] = {}
                finished_at: dict[str, float] = {}
                tok_counts: dict[str, int] = {}
                next_idx = 0
                t_start = time.perf_counter()
                while next_idx < len(trace) or eng.has_unfinished_requests():
                    el = time.perf_counter() - t_start
                    while next_idx < len(trace) and trace[next_idx]["arrival_s"] <= el:
                        item = trace[next_idx]
                        rid = f"{item['req_id']}_g{gen_len}_r{rep}"
                        eng.add_request(rid, TokensPrompt(prompt_token_ids=item["prompt_token_ids"]), sp)
                        submitted[rid] = time.perf_counter()
                        next_idx += 1
                    if not eng.has_unfinished_requests():
                        if next_idx < len(trace):
                            sl = max(0.0, trace[next_idx]["arrival_s"] - (time.perf_counter() - t_start))
                            if sl > 0:
                                time.sleep(min(sl, 0.005))
                        continue
                    for ro in eng.step():
                        if ro.finished:
                            finished_at[ro.request_id] = time.perf_counter()
                            tok_counts[ro.request_id] = len(ro.outputs[0].token_ids) if ro.outputs else 0
                wall = time.perf_counter() - t_start
                assert len(finished_at) == len(trace)
                tot_out = sum(tok_counts.values())
                assert tot_out == len(trace) * gen_len
                lats = [finished_at[r] - submitted[r] for r in finished_at]
                runs.append({
                    "total_wall_s": round(wall, 4),
                    "agg_output_tok_per_s": round(tot_out / wall, 2),
                    "e2e_latency_p50_s": round(percentile(lats, 50), 4),
                    "e2e_latency_p95_s": round(percentile(lats, 95), 4),
                    "e2e_latency_p99_s": round(percentile(lats, 99), 4),
                })
                print(
                    f"[MatrixB-Long {args.tag:10s} gen={gen_len:4d} rep={rep}] "
                    f"wall={wall:.3f}s agg={tot_out/wall:.1f} tok/s | "
                    f"p50/p95/p99={runs[-1]['e2e_latency_p50_s']:.3f}/"
                    f"{runs[-1]['e2e_latency_p95_s']:.3f}/{runs[-1]['e2e_latency_p99_s']:.3f}s",
                    flush=True,
                )
            keys = list(runs[0].keys())
            mean_s = {k: round(sum(r[k] for r in runs) / len(runs), 4) for k in keys}
            by_gen[f"gen_{gen_len}"] = {"gen_len": gen_len, "runs": runs, "mean": mean_s}

        apps_after = assert_only_our_engine_on_gpu(args.phys_gpu, f"MatrixB-Long {args.tag}")
        payload = {
            "engine": args.tag,
            "mode": args.mode,
            "stride_k": args.stride_k,
            "hold_steps": args.hold_steps,
            "phys_gpu": args.phys_gpu,
            "num_reqs": len(trace),
            "prompt_len_min": min(x["prompt_len"] for x in trace),
            "prompt_len_max": max(x["prompt_len"] for x in trace),
            "prompt_len_mean": round(sum(x["prompt_len"] for x in trace) / len(trace), 1),
            "trace_duration_s": trace[-1]["arrival_s"],
            "tenants_before": tenants_before,
            "apps_after": apps_after,
            "by_gen_len": by_gen,
        }
        Path(args.part_out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    finally:
        try:
            llm.llm_engine.engine_core.shutdown()
        except Exception:
            pass


def run_suite(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    parts_dir = out_dir / f"parts_{args.suite}"
    parts_dir.mkdir(parents=True, exist_ok=True)

    tenants_before = foreign_gpu_tenants(args.phys_gpu)
    print(f"[{args.suite}] phys_gpu={args.phys_gpu} tenants_before={tenants_before}", flush=True)
    if tenants_before:
        raise RuntimeError(f"GPU {args.phys_gpu} is NOT exclusive! Found: {tenants_before}")

    base_env = os.environ.copy()
    base_env["CUDA_VISIBLE_DEVICES"] = str(args.phys_gpu)
    base_env["HF_HUB_OFFLINE"] = "1"
    base_env["TRANSFORMERS_OFFLINE"] = "1"

    parts: dict[str, Any] = {}
    for tag, mode, k, h in ENGINES:
        part_out = parts_dir / f"{tag}.json"
        cmd = [
            sys.executable, __file__,
            "--worker", args.suite,
            "--phys-gpu", str(args.phys_gpu),
            "--model", args.model,
            "--adapter", args.adapter,
            "--tag", tag,
            "--mode", mode,
            "--part-out", str(part_out),
        ]
        if k is not None:
            cmd += ["--stride-k", str(k)]
        if h is not None:
            cmd += ["--hold-steps", str(h)]
        env = base_env.copy()
        env["VLLM_PLUGINS"] = "diffar" if mode == "diffar" else ""
        print(f"\n[{args.suite}] >>> Running engine={tag} on GPU {args.phys_gpu}", flush=True)
        subprocess.run(cmd, env=env, check=True)
        for _ in range(30):
            if not list_gpu_apps(args.phys_gpu):
                break
            time.sleep(0.5)
        parts[tag] = json.loads(part_out.read_text(encoding="utf-8"))

    apps_after_all = list_gpu_apps(args.phys_gpu)
    if args.suite == "matrix_c":
        ar_map = {(r["prompt_len"], r["batch_size"], r["gen_len"]): r for r in parts["native_ar"]["results"]}
        comparisons: dict[str, list[dict[str, Any]]] = {}
        for tag in ("diffar_k16", "diffar_k8", "diffar_k4"):
            rows = []
            for r in parts[tag]["results"]:
                ar = ar_map[(r["prompt_len"], r["batch_size"], r["gen_len"])]
                rows.append({
                    "prompt_len": r["prompt_len"],
                    "batch_size": r["batch_size"],
                    "gen_len": r["gen_len"],
                    "ar_e2e_s": ar["mean_e2e_s"],
                    "diffar_e2e_s": r["mean_e2e_s"],
                    "ar_e2e_tps": ar["e2e_tok_per_s"],
                    "diffar_e2e_tps": r["e2e_tok_per_s"],
                    "e2e_speedup": round(r["e2e_tok_per_s"] / ar["e2e_tok_per_s"], 3),
                    "ar_dec_tps": ar["decode_tok_per_s"],
                    "diffar_dec_tps": r["decode_tok_per_s"],
                    "ar_tpot_ms": ar["tpot_ms"],
                    "diffar_tpot_ms": r["tpot_ms"],
                    "decode_speedup": round(ar["tpot_ms"] / r["tpot_ms"], 3),
                })
            comparisons[tag] = rows
        out_path = out_dir / "vllm_genlen_sweep.json"
        payload = {
            "benchmark": "vllm_0_21_0_diffar_v12_genlen_scaling_matrix_c",
            "phys_gpu": args.phys_gpu,
            "tenants_before": tenants_before,
            "apps_after_all_children": apps_after_all,
            "engines": parts,
            "comparisons_vs_ar": comparisons,
        }
    else:
        comparisons_b: dict[str, Any] = {}
        for gkey in ("gen_1024", "gen_2048"):
            ar_m = parts["native_ar"]["by_gen_len"][gkey]["mean"]
            comparisons_b[gkey] = {"native_ar": {**ar_m, "speedup_vs_ar": 1.0}}
            for tag in ("diffar_k16", "diffar_k8", "diffar_k4"):
                m = parts[tag]["by_gen_len"][gkey]["mean"]
                comparisons_b[gkey][tag] = {
                    **m,
                    "speedup_vs_ar": round(m["agg_output_tok_per_s"] / ar_m["agg_output_tok_per_s"], 3),
                }
        out_path = out_dir / "vllm_matrix_b_long.json"
        payload = {
            "benchmark": "vllm_0_21_0_diffar_v12_matrix_b_long",
            "phys_gpu": args.phys_gpu,
            "tenants_before": tenants_before,
            "apps_after_all_children": apps_after_all,
            "engines": parts,
            "comparisons_vs_ar": comparisons_b,
        }

    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[{args.suite}] SAVED {out_path} (apps_after_all={apps_after_all})", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--suite", choices=["matrix_c", "matrix_b_long"], default=None)
    p.add_argument("--worker", choices=["matrix_c", "matrix_b_long"], default=None)
    p.add_argument("--phys-gpu", type=int, required=True)
    p.add_argument("--model", default=os.environ.get("DIFFAR_BASE_MODEL", "Qwen/Qwen3-4B"))
    p.add_argument(
        "--adapter",
        default=os.environ.get("DIFFAR_ADAPTER_PATH", "BellXP/DiffAR-Qwen3-4B-Adapter"),
    )
    p.add_argument(
        "--out-dir",
        default=os.environ.get("OUT_DIR", "out/vllm_stage2_long"),
    )
    p.add_argument("--tag", default="")
    p.add_argument("--mode", choices=["ar", "diffar"], default="diffar")
    p.add_argument("--stride-k", type=int, default=None)
    p.add_argument("--hold-steps", type=int, default=None)
    p.add_argument("--part-out", default="")
    args = p.parse_args()
    if args.worker == "matrix_c":
        worker_matrix_c(args)
    elif args.worker == "matrix_b_long":
        worker_matrix_b_long(args)
    elif args.suite:
        run_suite(args)
    else:
        raise SystemExit("Must pass --suite or --worker")


if __name__ == "__main__":
    main()
