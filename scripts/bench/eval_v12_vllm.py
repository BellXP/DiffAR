#!/usr/bin/env python3
"""Offline vLLM evaluation runner for DiffAR v1.2 (GSM8K, MATH-500, HumanEval).

Imports prompt truncation and exact graders (`truncate_prompt_ids`, `load_jsonl`,
`grade_row`, `grade_gsm8k`, `grade_math`, `run_humaneval_program`) directly from
`eval_v12_suite.py` (passed via `--eval-suite-py` or `DIFFAR_EVAL_SUITE_PY`) so
there is zero grader divergence versus the Megatron reference evaluation.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

GEN_TASKS = ("gsm8k", "math500", "humaneval")
DEFAULT_STOP_TOKEN_IDS = (151645, 151643)


def _load_eval_suite(suite_py: str):
    path = Path(suite_py).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"eval_v12_suite.py not found: {path}")
    spec = importlib.util.spec_from_file_location("_diffar_eval_v12_suite", str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _grade_rows_in_process(suite_mod: Any, task: str, rows: list[dict], responses: list[str]) -> list[dict]:
    graded = []
    for idx, (row, resp) in enumerate(zip(rows, responses)):
        ok, extra = suite_mod.grade_row(task, row, resp)
        graded.append({"idx": idx, "ok": bool(ok), **extra})
    return graded


def _grade_rows_via_subprocess(
    grader_python: str,
    suite_py: str,
    task: str,
    rows: list[dict],
    responses: list[str],
    tmp_dir: Path,
) -> list[dict]:
    inp_path = tmp_dir / f"_grade_in_{task}.json"
    out_path = tmp_dir / f"_grade_out_{task}.json"
    inp_path.write_text(json.dumps({"task": task, "rows": rows, "responses": responses}), encoding="utf-8")
    code = (
        "import importlib.util, json, sys\n"
        "suite_py, inp_p, out_p = sys.argv[1:4]\n"
        "spec = importlib.util.spec_from_file_location('_suite', suite_py)\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        "d = json.loads(open(inp_p, encoding='utf-8').read())\n"
        "res = []\n"
        "for idx, (row, resp) in enumerate(zip(d['rows'], d['responses'])):\n"
        "    ok, extra = mod.grade_row(d['task'], row, resp)\n"
        "    res.append({'idx': idx, 'ok': bool(ok), **extra})\n"
        "open(out_p, 'w', encoding='utf-8').write(json.dumps(res))\n"
    )
    subprocess.run([grader_python, "-c", code, suite_py, str(inp_path), str(out_path)], check=True)
    graded = json.loads(out_path.read_text(encoding="utf-8"))
    inp_path.unlink(missing_ok=True)
    out_path.unlink(missing_ok=True)
    return graded


def _grade_rows(
    suite_mod: Any,
    suite_py: str,
    grader_python: str | None,
    task: str,
    rows: list[dict],
    responses: list[str],
    tmp_dir: Path,
) -> list[dict]:
    if grader_python:
        return _grade_rows_via_subprocess(grader_python, suite_py, task, rows, responses, tmp_dir)
    return _grade_rows_in_process(suite_mod, task, rows, responses)


def _build_llm(args: argparse.Namespace):
    os.environ["VLLM_PLUGINS"] = "diffar"
    os.environ["DIFFAR_ADAPTER_PATH"] = args.adapter
    os.environ["DIFFAR_STRIDE_K"] = str(args.stride_k)
    os.environ["DIFFAR_ENABLE_CUDAGRAPH"] = "1" if args.enable_cudagraph else "0"

    from vllm import LLM

    return LLM(
        model=args.model,
        dtype="bfloat16",
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=max(args.max_num_batched_tokens, args.max_model_len, args.max_num_seqs * 16),
        gpu_memory_utilization=args.gpu_memory_utilization,
        block_size=16,
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
        disable_cascade_attn=True,
        async_scheduling=False,
        enforce_eager=True,
        hf_overrides={"architectures": ["DiffARQwen3ForCausalLM"]},
        trust_remote_code=True,
    )


def _run_task(
    llm: Any,
    tok: Any,
    suite_mod: Any,
    args: argparse.Namespace,
    task: str,
    out_dir: Path,
    *,
    thinking_mode: str,
    max_new_override: int | None = None,
    limit_override: int | None = None,
    write_jsonl: bool = True,
    logprobs: int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    limit = limit_override if limit_override is not None else args.limit
    rows = suite_mod.load_jsonl(Path(args.eval_dataset_dir) / f"{task}.jsonl", limit)
    enable_thinking = thinking_mode == "thinking"
    max_new = suite_mod.resolve_max_new_tokens(
        task, thinking_mode, max_new_override if max_new_override is not None else args.max_new_tokens, args.max_model_len
    )

    prompts = []
    for row in rows:
        prompt_text = tok.apply_chat_template(
            [{"role": "user", "content": row["turns"][0]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        p_ids = suite_mod.truncate_prompt_ids(
            tok.encode(prompt_text, add_special_tokens=False), args.max_model_len, max_new
        )
        prompts.append(TokensPrompt(prompt_token_ids=p_ids))

    sp = SamplingParams(
        temperature=0.0,
        top_k=1,
        top_p=1.0,
        max_tokens=max_new,
        stop_token_ids=list(DEFAULT_STOP_TOKEN_IDS),
        ignore_eos=False,
        logprobs=logprobs,
    )

    t0 = time.perf_counter()
    outputs = llm.generate(prompts, sp, use_tqdm=True)
    elapsed_s = time.perf_counter() - t0

    responses: list[str] = []
    gen_token_counts: list[int] = []
    gen_token_ids_list: list[list[int]] = []
    gen_logprobs_list: list[Any] = []
    for o in outputs:
        g_ids = list(o.outputs[0].token_ids)
        gen_token_counts.append(len(g_ids))
        gen_token_ids_list.append(g_ids)
        gen_logprobs_list.append(o.outputs[0].logprobs)
        responses.append(tok.decode(g_ids, skip_special_tokens=True))

    graded = _grade_rows(
        suite_mod, args.eval_suite_py, args.grader_python, task, rows, responses, out_dir
    )

    merged: list[dict[str, Any]] = []
    for idx, (g, resp, n_tok) in enumerate(zip(graded, responses, gen_token_counts)):
        rec = {
            "idx": idx,
            "ok": bool(g["ok"]),
            "thinking_mode": thinking_mode,
            "gen_tokens": n_tok,
            "response": resp,
            **{k: v for k, v in g.items() if k not in ("idx", "ok")},
        }
        if logprobs is not None:
            rec["_token_ids"] = gen_token_ids_list[idx]
            rec["_logprobs"] = gen_logprobs_list[idx]
        merged.append(rec)

    n = len(merged)
    total_gen_tokens = sum(gen_token_counts)
    acc = sum(1 for r in merged if r["ok"]) / max(n, 1)
    summary = {
        "n": n,
        "accuracy": acc,
        "thinking_mode": thinking_mode,
        "avg_gen_tokens": total_gen_tokens / max(n, 1),
        "total_gen_tokens": total_gen_tokens,
        "elapsed_s": round(elapsed_s, 2),
        "tokens_per_s_per_gpu": total_gen_tokens / max(elapsed_s, 1e-9),
        "encoder_passes_per_block_nominal": 16.0 / min(args.stride_k, 16),
        "max_new_tokens": max_new,
    }
    if write_jsonl:
        jsonl_path = out_dir / f"{task}_k{args.stride_k}.jsonl"
        with open(jsonl_path, "w", encoding="utf-8") as f:
            for r in merged:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(
        f"[{task} ({thinking_mode})] k={args.stride_k} acc={acc:.4f} ({sum(r['ok'] for r in merged)}/{n}) "
        f"avg_tok={summary['avg_gen_tokens']:.1f} tok/s={summary['tokens_per_s_per_gpu']:.1f} "
        f"wall={elapsed_s:.1f}s",
        flush=True,
    )
    return summary, merged


def _run_parity_check(
    llm: Any,
    tok: Any,
    suite_mod: Any,
    args: argparse.Namespace,
    out_dir: Path,
) -> dict[str, Any]:
    ref_rows = suite_mod.load_jsonl(Path(args.parity_ref_jsonl), args.parity_rows)
    n_check = len(ref_rows)
    summary, merged = _run_task(
        llm,
        tok,
        suite_mod,
        args,
        "gsm8k",
        out_dir,
        thinking_mode="no_thinking",
        max_new_override=512,
        limit_override=n_check,
        write_jsonl=False,
        logprobs=3,
    )
    grade_matches = 0
    pred_matches = 0
    diffs = []
    for got, ref in zip(merged, ref_rows):
        same_ok = bool(got["ok"]) == bool(ref["ok"])
        same_pred = str(got.get("pred", "")) == str(ref.get("pred", ""))
        grade_matches += int(same_ok)
        pred_matches += int(same_pred)
        if not same_ok or not same_pred:
            got_ids = [t for t in got.get("_token_ids", []) if t not in DEFAULT_STOP_TOKEN_IDS]
            ref_ids = tok.encode(ref.get("response", ""), add_special_tokens=False)
            first_div = next(
                (i for i, (a, b) in enumerate(zip(got_ids, ref_ids)) if a != b),
                min(len(got_ids), len(ref_ids)),
            )
            div_info: dict[str, Any] = {
                "first_div_step": first_div,
                "got_tok": got_ids[first_div] if first_div < len(got_ids) else None,
                "ref_tok": ref_ids[first_div] if first_div < len(ref_ids) else None,
                "got_tok_str": tok.decode([got_ids[first_div]]) if first_div < len(got_ids) else "",
                "ref_tok_str": tok.decode([ref_ids[first_div]]) if first_div < len(ref_ids) else "",
            }
            lps = got.get("_logprobs") or []
            if first_div < len(lps) and lps[first_div]:
                top = sorted(((v.logprob, int(k)) for k, v in lps[first_div].items()), reverse=True)
                div_info["vllm_top3_ids"] = [tid for _, tid in top[:3]]
                div_info["vllm_top3_logprobs"] = [round(lp, 4) for lp, _ in top[:3]]
                div_info["vllm_logit_gap"] = round(top[0][0] - top[1][0], 4) if len(top) >= 2 else None
                div_info["ref_in_vllm_top3"] = div_info["ref_tok"] in div_info["vllm_top3_ids"]
            diffs.append({
                "idx": got["idx"],
                "got_ok": got["ok"],
                "ref_ok": ref["ok"],
                "got_pred": got.get("pred"),
                "ref_pred": ref.get("pred"),
                "got_tokens": got["gen_tokens"],
                "ref_tokens": ref.get("gen_tokens"),
                **div_info,
            })
    parity_report = {
        "task": "gsm8k",
        "thinking_mode": "no_thinking",
        "stride_k": args.stride_k,
        "n_rows": n_check,
        "vllm_accuracy": summary["accuracy"],
        "megatron_ref_accuracy": sum(1 for r in ref_rows if r["ok"]) / max(n_check, 1),
        "grade_exact_matches": grade_matches,
        "pred_exact_matches": pred_matches,
        "min_required_grade_matches": args.parity_min_matches,
        "diffs": diffs,
    }
    print(
        f"[PARITY CHECK gsm8k no_thinking k={args.stride_k}] "
        f"grade_match={grade_matches}/{n_check}, pred_match={pred_matches}/{n_check}, "
        f"vllm_acc={parity_report['vllm_accuracy']:.4f}, ref_acc={parity_report['megatron_ref_accuracy']:.4f}",
        flush=True,
    )
    if grade_matches < args.parity_min_matches:
        raise RuntimeError(
            f"Parity check FAILED: {grade_matches}/{n_check} < required {args.parity_min_matches}; diffs={diffs}"
        )
    return parity_report


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=os.environ.get("DIFFAR_HF_DIR", ""), required=not os.environ.get("DIFFAR_HF_DIR"))
    p.add_argument("--adapter", default=os.environ.get("DIFFAR_ADAPTER_PATH", ""), required=not os.environ.get("DIFFAR_ADAPTER_PATH"))
    p.add_argument("--eval-dataset-dir", default=os.environ.get("DIFFAR_EVAL_DATASET_DIR", ""), required=not os.environ.get("DIFFAR_EVAL_DATASET_DIR"))
    p.add_argument("--eval-suite-py", default=os.environ.get("DIFFAR_EVAL_SUITE_PY", ""), required=not os.environ.get("DIFFAR_EVAL_SUITE_PY"))
    p.add_argument("--grader-python", default=os.environ.get("DIFFAR_GRADER_PYTHON", ""))
    p.add_argument("--out-dir", required=True)
    p.add_argument("--tasks", default="gsm8k,math500,humaneval")
    p.add_argument("--thinking-mode", choices=["no_thinking", "thinking"], default="thinking")
    p.add_argument("--stride-k", type=int, default=1)
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--max-new-tokens", type=int, default=4096)
    p.add_argument("--max-num-seqs", type=int, default=64)
    p.add_argument("--max-num-batched-tokens", type=int, default=16384)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.80)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--enable-cudagraph", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--parity-ref-jsonl", default="")
    p.add_argument("--parity-rows", type=int, default=16)
    p.add_argument("--parity-min-matches", type=int, default=15)
    p.add_argument("--parity-only", action="store_true")
    return p


def main() -> None:
    args = build_parser().parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suite_mod = _load_eval_suite(args.eval_suite_py)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    for t in tasks:
        if t not in GEN_TASKS:
            raise ValueError(f"Unknown task {t!r}; expected subset of {GEN_TASKS}")

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    t_all0 = time.perf_counter()
    llm = _build_llm(args)
    try:
        parity_report = None
        if args.parity_ref_jsonl:
            parity_report = _run_parity_check(llm, tok, suite_mod, args, out_dir)
            (out_dir / "parity_check.json").write_text(json.dumps(parity_report, indent=2), encoding="utf-8")
            if args.parity_only:
                return

        task_results: dict[str, Any] = {}
        for task in tasks:
            rec, _ = _run_task(llm, tok, suite_mod, args, task, out_dir, thinking_mode=args.thinking_mode)
            task_results[task] = {f"k{args.stride_k}": rec}

        payload = {
            "engine": "diffar_vllm_0_21_0",
            "model": {
                "init_from_hf": Path(args.model).name,
                "adapter": True,
                "adapter_name": Path(args.adapter).name,
                "stride_k": args.stride_k,
                "max_model_len": args.max_model_len,
                "max_new_tokens": args.max_new_tokens,
                "max_num_seqs": args.max_num_seqs,
                "thinking_mode": args.thinking_mode,
                "grader_python": args.grader_python or sys.executable,
            },
            "strides": [args.stride_k],
            "world_size": 1,
            "parity_check": parity_report,
            "tasks": task_results,
            "elapsed_s": round(time.perf_counter() - t_all0, 1),
        }
        summary_path = out_dir / "summary.json"
        summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[eval_v12_vllm] SAVED {summary_path} (elapsed={payload['elapsed_s']}s)", flush=True)
    finally:
        try:
            llm.llm_engine.engine_core.shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    main()
