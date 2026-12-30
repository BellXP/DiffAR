#!/usr/bin/env python3
"""Standalone Parallel Decoding Ceiling Probe (DiffAR Proposition 1).

Computes the exact two-sided Rao-Blackwell sandwich [H_LB^(N)(m_i), H_UB^(N)(m_i)]
for the per-position marginal entropy H(m_i) of an autoregressive teacher p(y_{1:K} | c),
alongside its conditional entropy E[H(p_i)] and the irreducible multi-token
correlation floor (total correlation):

    TC_i = H(m_i) - E[H(p_i)] >= 0

Any conditionally independent (parallel / factorized) block decoder that predicts
tokens y_1, ..., y_k simultaneously given only prefix c incurs at least

    (1/k) * sum_{i=1}^k TC_i    nats/token

of irreducible KL divergence relative to the autoregressive joint p(y_{1:k} | c),
regardless of model size, training data, or optimizer.

Zero Megatron dependency: requires only PyTorch and HuggingFace `transformers`.

Example:
    python parallel_ceiling_probe.py \
        --model Qwen/Qwen3-4B-Base \
        --num-rollouts 256 --horizon 32 --batch-size 32 \
        --out-json qwen3_4b_base_ceiling.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_PROMPTS: list[dict[str, str]] = [
    # --- Math / Multi-step Reasoning (4 prompts) ---
    {
        "id": "math_01",
        "domain": "math",
        "text": (
            "Problem: A bakery bakes 144 croissants every morning. They pack them into "
            "boxes of 12 and sell each box for $18. If 3 boxes go unsold and are donated "
            "at the end of the day, how much revenue does the bakery make?\n"
            "Solution: Let's solve this step by step.\n"
        ),
    },
    {
        "id": "math_02",
        "domain": "math",
        "text": (
            "Problem: Two trains leave stations 420 kilometers apart at the same time "
            "and travel toward each other. One train travels at 65 km/h and the other "
            "at 75 km/h. How many hours will it take for the two trains to meet?\n"
            "Solution: Let's solve this step by step.\n"
        ),
    },
    {
        "id": "math_03",
        "domain": "math",
        "text": (
            "Problem: A rectangular garden is 3 meters longer than twice its width. "
            "If the perimeter of the garden is 54 meters, what is its area in square meters?\n"
            "Solution: Let's solve this step by step.\n"
        ),
    },
    {
        "id": "math_04",
        "domain": "math",
        "text": (
            "Problem: Sarah invests $2,000 in an account earning 5% annual interest "
            "compounded once per year. After 2 years, she withdraws $500. How much money "
            "remains in the account?\n"
            "Solution: Let's solve this step by step.\n"
        ),
    },
    # --- Python / Algorithmic Code Completion (4 prompts) ---
    {
        "id": "code_01",
        "domain": "code",
        "text": (
            "def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:\n"
            '    """Merge all overlapping closed intervals and return them sorted."""\n'
        ),
    },
    {
        "id": "code_02",
        "domain": "code",
        "text": (
            "def longest_increasing_subsequence(nums: list[int]) -> int:\n"
            '    """Return the length of the longest strictly increasing subsequence in O(n log n)."""\n'
        ),
    },
    {
        "id": "code_03",
        "domain": "code",
        "text": (
            "class LRUCache:\n"
            '    """Fixed-capacity Least Recently Used cache with O(1) get and put."""\n\n'
            "    def __init__(self, capacity: int) -> None:\n"
        ),
    },
    {
        "id": "code_04",
        "domain": "code",
        "text": (
            "def dijkstra(graph: dict[int, list[tuple[int, float]]], source: int) -> dict[int, float]:\n"
            '    """Compute shortest-path distances from source in a non-negative weighted graph."""\n'
        ),
    },
    # --- Open-Ended Technical / Expository Prose (4 prompts) ---
    {
        "id": "prose_01",
        "domain": "prose",
        "text": (
            "The key architectural trade-off between autoregressive language models and "
            "masked diffusion language models arises during inference, because "
        ),
    },
    {
        "id": "prose_02",
        "domain": "prose",
        "text": (
            "During the late nineteenth century, advances in precision thermodynamics and "
            "electromagnetism transformed industrial manufacturing in several ways. First, "
        ),
    },
    {
        "id": "prose_03",
        "domain": "prose",
        "text": (
            "When designing a distributed consensus protocol for geo-replicated databases, "
            "engineers must carefully balance tail latency against fault tolerance. In practice, "
        ),
    },
    {
        "id": "prose_04",
        "domain": "prose",
        "text": (
            "Recent observations from deep-sea hydrothermal vents have reshaped biologists' "
            "understanding of chemosynthetic ecosystems. Unlike sunlit marine environments, "
        ),
    },
]


def compute_sandwich(
    p_all_cpu: torch.Tensor,
    h_p_cpu: torch.Tensor,
    n_sub: int,
    device: torch.device,
    chunk_rows: int = 64,
) -> dict[str, Any]:
    """Compute exact zero-cancellation Rao-Blackwell sandwich [H_LB, H_UB] for first n_sub rollouts.

    Parameters
    ----------
    p_all_cpu : Tensor[N, K, V] (float32, CPU)
        Exact next-token probability vectors p_i^(n) for rollout n and offset i.
    h_p_cpu : Tensor[N, K] (float64, CPU)
        Exact conditional entropies H(p_i^(n)).
    """
    k_horizon = int(p_all_cpu.shape[1])
    h_lb = torch.empty(k_horizon, dtype=torch.float64)
    h_ub = torch.empty(k_horizon, dtype=torch.float64)
    h_p_mean = h_p_cpu[:n_sub].mean(dim=0).double()
    h_p_sem = (h_p_cpu[:n_sub].std(dim=0, unbiased=True) / math.sqrt(n_sub)).double()

    for t in range(k_horizon):
        p_t = p_all_cpu[:n_sub, t, :].to(device=device, dtype=torch.float32)
        s_tot = p_t.double().sum(dim=0)
        m_hat = (s_tot / float(n_sub)).clamp(min=1e-45)
        h_lb[t] = float(-(m_hat * m_hat.log()).sum().item())

        # Zero-cancellation leave-one-out sum: remove the argmax row explicitly
        # so (S_tot - p_n) never suffers catastrophic cancellation near p_n ~ S_tot.
        top_idx = p_t.argmax(dim=0)
        p_zeroed = p_t.double()
        p_zeroed.scatter_(0, top_idx.unsqueeze(0), 0.0)
        s_rest = p_zeroed.sum(dim=0)
        del p_zeroed

        ce_loo = torch.empty(n_sub, dtype=torch.float64, device=device)
        for c0 in range(0, n_sub, chunk_rows):
            c1 = min(c0 + chunk_rows, n_sub)
            rows = torch.arange(c0, c1, device=device).unsqueeze(1)
            p_blk = p_t[c0:c1].double()
            is_top = rows == top_idx.unsqueeze(0)
            sum_other = torch.where(is_top, s_rest.unsqueeze(0), s_tot.unsqueeze(0) - p_blk)
            m_loo = (sum_other / float(n_sub - 1)).clamp(min=1e-45)
            ce_loo[c0:c1] = -(p_blk * m_loo.log()).sum(dim=1)
        h_ub[t] = float(ce_loo.mean().item())
        del p_t, s_tot, m_hat, s_rest, ce_loo

    # Exact mathematical invariants:
    # (1) At offset i=1 (t=0), all rollouts share identical prefix c, so H_LB = H_UB = H(p_1).
    assert abs(float(h_lb[0]) - float(h_p_mean[0])) < 1e-4, (
        f"i=1 H_LB anchor failed: {h_lb[0]:.6f} vs {h_p_mean[0]:.6f}"
    )
    assert abs(float(h_ub[0]) - float(h_p_mean[0])) < 1e-4, (
        f"i=1 H_UB anchor failed: {h_ub[0]:.6f} vs {h_p_mean[0]:.6f}"
    )
    # (2) Concavity of entropy guarantees H(p_i) <= H_LB(m_i) <= H_UB(m_i) for every finite N.
    assert bool(((h_lb - h_p_mean) >= -1e-5).all()), "Finite-sample concavity violation: H_LB < H_p"
    assert bool(((h_ub - h_lb) >= -1e-5).all()), "Sandwich ordering violation: H_UB < H_LB"

    tc_lb = (h_lb - h_p_mean).clamp(min=0.0)
    tc_ub = (h_ub - h_p_mean).clamp(min=0.0)
    return {
        "n_sub": int(n_sub),
        "H_p": h_p_mean.tolist(),
        "H_p_sem": h_p_sem.tolist(),
        "H_LB": h_lb.tolist(),
        "H_UB": h_ub.tolist(),
        "TC_LB": tc_lb.tolist(),
        "TC_UB": tc_ub.tolist(),
    }


def _load_prompts(prompts_file: str | None) -> list[dict[str, str]]:
    if not prompts_file:
        return DEFAULT_PROMPTS
    path = Path(prompts_file)
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    out: list[dict[str, str]] = []
    for idx, ln in enumerate(lines):
        if ln.startswith("{"):
            obj = json.loads(ln)
            out.append({
                "id": str(obj.get("id", f"p_{idx:03d}")),
                "domain": str(obj.get("domain", "custom")),
                "text": str(obj["text"]),
            })
        else:
            out.append({"id": f"p_{idx:03d}", "domain": "custom", "text": ln})
    return out


def _encode_prompt(tokenizer, text: str, apply_chat_template: bool, disable_thinking: bool) -> list[int]:
    if apply_chat_template and hasattr(tokenizer, "apply_chat_template"):
        msgs = [{"role": "user", "content": text}]
        kwargs: dict[str, Any] = {"tokenize": True, "add_generation_prompt": True}
        if disable_thinking:
            kwargs["enable_thinking"] = False
        try:
            ids = tokenizer.apply_chat_template(msgs, **kwargs)
        except TypeError:
            kwargs.pop("enable_thinking", None)
            ids = tokenizer.apply_chat_template(msgs, **kwargs)
        if hasattr(ids, "input_ids"):
            ids = ids["input_ids"]
        elif isinstance(ids, dict) and "input_ids" in ids:
            ids = ids["input_ids"]
        if isinstance(ids, list) and ids and isinstance(ids[0], list):
            ids = ids[0]
        if not isinstance(ids, list):
            ids = list(ids)
        return [int(x) for x in ids]
    return [int(x) for x in tokenizer.encode(text, add_special_tokens=True)]


def _summarize_group(rows: list[dict[str, Any]], n_key: str, strides: list[int]) -> dict[str, Any]:
    out: dict[str, Any] = {"num_prompts": len(rows), "by_stride": {}}
    if not rows:
        return out
    k_horizon = len(rows[0]["by_N"][n_key]["H_p"])
    for k in strides:
        if k > k_horizon:
            continue
        hp = sum(sum(r["by_N"][n_key]["H_p"][:k]) / k for r in rows) / len(rows)
        hlb = sum(sum(r["by_N"][n_key]["H_LB"][:k]) / k for r in rows) / len(rows)
        hub = sum(sum(r["by_N"][n_key]["H_UB"][:k]) / k for r in rows) / len(rows)
        tclb = sum(sum(r["by_N"][n_key]["TC_LB"][:k]) / k for r in rows) / len(rows)
        tcub = sum(sum(r["by_N"][n_key]["TC_UB"][:k]) / k for r in rows) / len(rows)
        out["by_stride"][str(k)] = {
            "mean_H_p": hp,
            "mean_H_LB": hlb,
            "mean_H_UB": hub,
            "mean_TC_LB": tclb,
            "mean_TC_UB": tcub,
            "ppl_mult_LB": math.exp(tclb),
            "ppl_mult_UB": math.exp(tcub),
        }
    return out


def _print_markdown_summary(model_name: str, n_primary: int, summary: dict[str, Any], strides: list[int]) -> None:
    print(f"\n### Parallel Decoding Ceiling Probe: `{model_name}` (N={n_primary} ancestral rollouts)\n")
    print("| Domain | Stride k | E[H(p)] | H_LB(m) | H_UB(m) | Irreducible Penalty TC [LB, UB] (nats/tok) | Min PPL Mult [LB, UB] |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for dom, grp in summary.items():
        for k in strides:
            sk = str(k)
            if sk not in grp["by_stride"]:
                continue
            r = grp["by_stride"][sk]
            print(
                f"| {dom} (n={grp['num_prompts']}) | {k} | {r['mean_H_p']:.4f} | "
                f"{r['mean_H_LB']:.4f} | {r['mean_H_UB']:.4f} | "
                f"[{r['mean_TC_LB']:.4f}, {r['mean_TC_UB']:.4f}] | "
                f"[{r['ppl_mult_LB']:.2f}x, {r['ppl_mult_UB']:.2f}x] |"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="HF model id or local checkpoint path")
    parser.add_argument("--num-rollouts", type=int, default=256, help="Ancestral rollouts N per prompt")
    parser.add_argument("--horizon", type=int, default=32, help="Block horizon K (tokens)")
    parser.add_argument("--batch-size", type=int, default=32, help="Rollout batch size per GPU")
    parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature (1.0 = exact ancestral)")
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--prompts-file", default=None, help="Optional JSONL or line-delimited prompts file")
    parser.add_argument("--apply-chat-template", action="store_true", help="Format prompts with tokenizer chat template")
    parser.add_argument("--disable-thinking", action="store_true", help="Pass enable_thinking=False to chat template")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out-json", required=True, help="Output JSON path")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    torch_dtype = dtype_map[args.dtype]

    t_load = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch_dtype,
        trust_remote_code=True,
    ).to(device)
    model.eval()
    vocab_size = int(model.config.vocab_size)
    print(f"[probe] loaded {args.model} (V={vocab_size}, dtype={args.dtype}) on {device} in {time.time() - t_load:.1f}s", flush=True)

    prompts = _load_prompts(args.prompts_file)
    n_roll = int(args.num_rollouts)
    k_horizon = int(args.horizon)
    sub_ns = sorted({n for n in (64, 128, 256, 512, n_roll) if n <= n_roll})
    strides = [k for k in (1, 2, 4, 8, 16, 32, 64) if k <= k_horizon]

    prompt_results: list[dict[str, Any]] = []
    for p_idx, item in enumerate(prompts):
        t0 = time.time()
        prefix_ids = _encode_prompt(tokenizer, item["text"], args.apply_chat_template, args.disable_thinking)
        lp = len(prefix_ids)

        p_all_cpu = torch.empty((n_roll, k_horizon, vocab_size), dtype=torch.float32, device="cpu")
        h_p_cpu = torch.empty((n_roll, k_horizon), dtype=torch.float64, device="cpu")
        gen = torch.Generator(device=device)
        gen.manual_seed(args.seed + p_idx)

        prefix_1d = torch.tensor(prefix_ids, dtype=torch.long, device=device)

        for n0 in range(0, n_roll, args.batch_size):
            n1 = min(n0 + args.batch_size, n_roll)
            b = n1 - n0
            cur_in = prefix_1d.unsqueeze(0).expand(b, -1).contiguous()
            past_kv = None

            with torch.inference_mode():
                out = model(input_ids=cur_in, use_cache=True)
                logits = out.logits[:, -1, :vocab_size]
                past_kv = out.past_key_values

                for step in range(k_horizon):
                    step_logits = logits.float()
                    if args.temperature != 1.0:
                        step_logits = step_logits / float(args.temperature)
                    log_p = F.log_softmax(step_logits, dim=-1)
                    p_t = log_p.exp()
                    h_t = -(p_t * log_p).sum(dim=-1)
                    next_tok = torch.multinomial(p_t, num_samples=1, generator=gen)

                    p_all_cpu[n0:n1, step, :] = p_t.cpu()
                    h_p_cpu[n0:n1, step] = h_t.double().cpu()

                    if step + 1 < k_horizon:
                        out = model(input_ids=next_tok, past_key_values=past_kv, use_cache=True)
                        logits = out.logits[:, -1, :vocab_size]
                        past_kv = out.past_key_values

            del past_kv, out, logits
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # Verify i=1 determinism across rollout batches
        max_p1_diff = float((p_all_cpu[:, 0, :] - p_all_cpu[0:1, 0, :]).abs().max().item())
        assert max_p1_diff < 1e-3, f"i=1 distribution drifted across batches: {max_p1_diff}"

        by_n = {}
        for n_sub in sub_ns:
            by_n[str(n_sub)] = compute_sandwich(p_all_cpu, h_p_cpu, n_sub, device)
        del p_all_cpu

        primary = by_n[str(n_roll)]
        m_hp = sum(primary["H_p"]) / k_horizon
        m_tc_lb = sum(primary["TC_LB"]) / k_horizon
        m_tc_ub = sum(primary["TC_UB"]) / k_horizon
        print(
            f"[probe] {item['id']} ({item['domain']}, lp={lp}) in {time.time() - t0:.1f}s | "
            f"mean_H_p={m_hp:.4f} | mean_TC_1:{k_horizon}=[{m_tc_lb:.4f}, {m_tc_ub:.4f}] nats/tok "
            f"(max_p1_diff={max_p1_diff:.2e})",
            flush=True,
        )
        prompt_results.append({
            "id": item["id"],
            "domain": item["domain"],
            "prompt_tokens": lp,
            "max_p1_diff": max_p1_diff,
            "by_N": by_n,
        })

    # Aggregate overall and by domain
    n_key = str(n_roll)
    domains = sorted({r["domain"] for r in prompt_results})
    summary = {"overall": _summarize_group(prompt_results, n_key, strides)}
    for dom in domains:
        summary[dom] = _summarize_group([r for r in prompt_results if r["domain"] == dom], n_key, strides)

    _print_markdown_summary(args.model, n_roll, summary, strides)

    payload = {
        "model": args.model,
        "vocab_size": vocab_size,
        "num_rollouts": n_roll,
        "sub_N": sub_ns,
        "horizon": k_horizon,
        "temperature": float(args.temperature),
        "dtype": args.dtype,
        "apply_chat_template": bool(args.apply_chat_template),
        "disable_thinking": bool(args.disable_thinking),
        "seed": int(args.seed),
        "summary": summary,
        "prompts": prompt_results,
    }
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[probe] saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
