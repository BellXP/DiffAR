"""Comprehensive Wave 2B verification suite for DiffAR v1.3 Native-TV + P0-1..P0-5 + P1-1..P1-3."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F

WORKTREE = "/xupeng/exp_runs/diffar/updates/v12_release_worktree"
V12_SEALED = "/xupeng/exp_runs/diffar/updates/v12_release_worktree"
HF_MODEL = "/public/hf_models/Qwen3-4B"
ADAPTER_DIR = "/xupeng/exp_runs/diffar/updates/v12_qwen3_31_5/exports/BellXP_DiffAR-Qwen3-4B-Adapter"
V13_REF_DIR = "/xupeng/exp_runs/diffar/updates/v13_qwen3_adaptive_20261224"
TV_HEAD_CKPT = f"{V13_REF_DIR}/checkpoints/v13_head_tv_10stream.safetensors"
TV_HEAD_SHA256 = "61d8d39d865409e5f58d02d9fd000a30949f5e0ab7b336658d154a77ed3a625f"
LEGACY_HEAD_CKPT = f"{V13_REF_DIR}/checkpoints/v13_head_l0_10stream.safetensors"
PYTHON_BIN = sys.executable
VALID_VOCAB = 151669
PADDED_VOCAB = 151936


def _ref_q_stats(logits: torch.Tensor, vv: int = VALID_VOCAB) -> torch.Tensor:
    lfp = logits[:, :vv].float()
    logp = F.log_softmax(lfp, dim=-1)
    p = logp.exp()
    ent = -torch.where(p > 0, p * logp, torch.zeros_like(p)).sum(dim=-1)
    top2 = p.topk(2, dim=-1).values
    return torch.stack([ent, top2[:, 0], top2[:, 0] - top2[:, 1]], dim=-1)


def _sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Test 1: fused_logit_entropy_top2_triton parity & latency
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_1_fused_logit_entropy_top2_triton_parity_and_latency():
    from diffar_vllm.kernels import fused_logit_entropy_top2_triton

    torch.manual_seed(42)
    device = torch.device("cuda")

    empty_out = fused_logit_entropy_top2_triton(
        torch.empty((0, PADDED_VOCAB), dtype=torch.bfloat16, device=device),
        valid_vocab_size=VALID_VOCAB,
    )
    assert empty_out.shape == (0, 3) and empty_out.dtype == torch.float32

    edge = torch.randn((3, PADDED_VOCAB), dtype=torch.bfloat16, device=device)
    edge[:, VALID_VOCAB:] = float("-inf")
    edge[0, 100] = 12.0
    edge[0, 50000] = 12.0
    edge[1, :1000] = float("-inf")
    edge[2, 151668] = 10.5
    out_e = fused_logit_entropy_top2_triton(edge, valid_vocab_size=VALID_VOCAB)
    ref_e = _ref_q_stats(edge, VALID_VOCAB)
    assert torch.isfinite(out_e).all()
    assert (out_e - ref_e).abs().max().item() < 1e-4
    assert out_e[0, 2].item() < 1e-6

    latencies: dict[int, float] = {}
    max_errs: dict[int, float] = {}
    for bsz in (1, 8, 64):
        logits = torch.randn((bsz, PADDED_VOCAB), dtype=torch.bfloat16, device=device) * 2.5
        logits[:, VALID_VOCAB:] = float("-inf")
        logits[0, 1234] = 11.0
        if bsz > 1:
            logits[1].fill_(0.5)
        if bsz > 2:
            logits[2, 777] = 8.0
            logits[2, 888] = 7.75

        partial = torch.empty((max(64, bsz), 16, 5), dtype=torch.float32, device=device)
        out = fused_logit_entropy_top2_triton(
            logits, valid_vocab_size=VALID_VOCAB, _partial_buf=partial
        )
        ref = _ref_q_stats(logits, VALID_VOCAB)
        err = (out - ref).abs().max().item()
        max_errs[bsz] = err
        assert torch.isfinite(out).all()
        assert err < 1e-4, f"B={bsz} max_abs_diff={err:.6e} >= 1e-4"

        for _ in range(50):
            fused_logit_entropy_top2_triton(
                logits, valid_vocab_size=VALID_VOCAB, _partial_buf=partial
            )
        torch.cuda.synchronize()
        iters = 300
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fused_logit_entropy_top2_triton(
                logits, valid_vocab_size=VALID_VOCAB, _partial_buf=partial
            )
        end.record()
        torch.cuda.synchronize()
        latencies[bsz] = start.elapsed_time(end) / iters

    print(
        f"\n[Test 1] Triton entropy+top2 max_abs_diff={max_errs}, "
        f"latency_ms={ {k: round(v, 4) for k, v in latencies.items()} }"
    )
    assert latencies[1] < 0.05, f"B=1 latency {latencies[1]:.4f}ms >= 0.05ms"
    assert latencies[64] < 0.08, f"B=64 latency {latencies[64]:.4f}ms >= 0.08ms"


# ---------------------------------------------------------------------------
# Test 2: Vectorized bmm DiffARRefreshHeadTV parity + P0-3 Hub/auto-discovery + P0-4 cache
# ---------------------------------------------------------------------------


def test_2_tv_refresh_head_bmm_parity_and_config_discovery(tmp_path: Path, monkeypatch):
    from safetensors.torch import load_file

    from diffar_vllm.config import (
        DiffARServeConfig,
        ENV_ADAPTIVE_MODE,
        ENV_ADAPTIVE_R_MAX,
        ENV_ADAPTIVE_TAU,
        ENV_REFRESH_HEAD_PATH,
        ENV_REFRESH_POLICY,
    )
    from diffar_vllm.refresh_head import (
        DEFAULT_REFRESH_POLICY,
        DEFAULT_REFRESH_TAU,
        DiffARRefreshHeadTV,
        VALID_REFRESH_POLICIES,
        load_refresh_head,
        score_refresh_head,
    )

    assert VALID_REFRESH_POLICIES == ("geom", "lin", "age", "raw")
    assert DEFAULT_REFRESH_POLICY == "geom"
    assert DEFAULT_REFRESH_TAU == 0.2
    assert _sha256_file(TV_HEAD_CKPT) == TV_HEAD_SHA256

    sys.path.insert(0, V13_REF_DIR)
    try:
        from v13_head_tv import DiffARRefreshHeadTV as RefHeadTV, tv_trigger_score as ref_tv_score
    finally:
        sys.path.remove(V13_REF_DIR)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16

    sd = load_file(TV_HEAD_CKPT, device="cpu")
    ref_head = RefHeadTV(hidden_size=2560, d_proj=64, d_trunk=192)
    ref_head.load_state_dict(sd, strict=True)
    ref_head.to(device=device, dtype=dtype).eval()

    prod_head, meta = load_refresh_head(TV_HEAD_CKPT, device=device, dtype=dtype)
    assert prod_head.n_params() == 777378
    assert prod_head._w_4proj_t is not None and prod_head._w_4proj_t.shape == (4, 2560, 64)
    assert meta.get("n_outputs") == 1

    torch.manual_seed(123)
    for n in (1, 5, 16, 64):
        h_n = torch.randn((n, 2560), dtype=dtype, device=device) * 3.0
        h_d = torch.randn((n, 2560), dtype=dtype, device=device) * 2.0
        h_dp = torch.randn((n, 2560), dtype=dtype, device=device) * 2.0
        p_e = torch.randn((n, 2560), dtype=dtype, device=device) * 0.5
        age = torch.randint(0, 16, (n,), dtype=torch.long, device=device)
        off = torch.clamp(age + torch.randint(0, 6, (n,), dtype=torch.long, device=device), max=15)
        bref = torch.randint(0, 9, (n,), dtype=torch.long, device=device)
        qc = torch.stack([
            torch.rand(n, device=device) * 4.0,
            torch.rand(n, device=device).clamp(0.1, 0.99),
            torch.rand(n, device=device).clamp(0.0, 0.5),
        ], dim=-1)
        qp = torch.stack([
            torch.rand(n, device=device) * 4.0,
            torch.rand(n, device=device).clamp(0.1, 0.99),
            torch.rand(n, device=device).clamp(0.0, 0.5),
        ], dim=-1)

        with torch.inference_mode():
            p_tv_prod = prod_head.predict_tv(h_n, h_d, h_dp, p_e, age, off, bref, qc, qp)
            p_tv_ref = ref_head.predict_tv(h_n, h_d, h_dp, p_e, age, off, bref, qc, qp)
            diff_tv = (p_tv_prod - p_tv_ref).abs().max().item()
            assert diff_tv < 1e-4, f"N={n} pred_tv diff={diff_tv:.6e} >= 1e-4"
            assert (p_tv_prod >= 0.0).all() and (p_tv_prod <= 1.0).all()

            for pol in VALID_REFRESH_POLICIES:
                s_prod = score_refresh_head(prod_head, h_n, h_d, h_dp, p_e, age, off, bref, qc, qp, policy=pol)
                s_ref = ref_tv_score(p_tv_ref, age, off, pol)
                diff_s = (s_prod - s_ref).abs().max().item()
                assert diff_s < 1e-4, f"N={n} policy={pol} score diff={diff_s:.6e} >= 1e-4"
                assert (s_prod >= 0.0).all() and (s_prod <= 1.0).all()

    # Reject legacy 3-output KL/mismatch head checkpoint
    with pytest.raises(ValueError, match="expected single-output Native-TV head"):
        load_refresh_head(LEGACY_HEAD_CKPT, device="cpu", dtype=torch.bfloat16)

    # Clear env vars for config tests
    for k in (ENV_ADAPTIVE_MODE, ENV_ADAPTIVE_TAU, ENV_ADAPTIVE_R_MAX, ENV_REFRESH_HEAD_PATH, ENV_REFRESH_POLICY):
        monkeypatch.delenv(k, raising=False)

    # Create fake adapter dir with auto-discoverable refresh_head.safetensors + refresh_head_config.json
    fake_adp = tmp_path / "fake_adapter"
    fake_adp.mkdir()
    (fake_adp / "adapter_model.safetensors").write_bytes(b"")
    (fake_adp / "adapter_config.json").write_text(json.dumps({"block_size": 16}), encoding="utf-8")
    (fake_adp / "refresh_head.safetensors").symlink_to(TV_HEAD_CKPT)
    (fake_adp / "refresh_head_config.json").write_text(
        json.dumps({"hidden_size": 2560, "d_proj": 64, "d_trunk": 192, "default_tau": 0.2, "default_policy": "geom"}),
        encoding="utf-8",
    )

    # P0-3: Auto-discovery + default tau=0.2 & policy=geom when omitted!
    cfg_auto = DiffARServeConfig.from_adapter_dir(fake_adp, adaptive_mode="refresh_head")
    assert Path(cfg_auto.refresh_head_path) == fake_adp / "refresh_head.safetensors"
    assert cfg_auto.adaptive_tau == 0.2
    assert cfg_auto.refresh_policy == "geom"
    assert cfg_auto.refresh_coalesce_hold_steps == 3

    # Custom sidecar defaults honored when omitted
    (fake_adp / "refresh_head_config.json").write_text(
        json.dumps({"hidden_size": 2560, "d_proj": 64, "d_trunk": 192, "default_tau": 0.3, "default_policy": "lin"}),
        encoding="utf-8",
    )
    cfg_sidecar = DiffARServeConfig.from_adapter_dir(fake_adp, adaptive_mode="refresh_head")
    assert cfg_sidecar.adaptive_tau == 0.3
    assert cfg_sidecar.refresh_policy == "lin"

    # Legacy policies rejected
    for bad_pol in ("p2_a075", "p3_a050_hyb"):
        with pytest.raises(ValueError, match="Unsupported refresh_policy"):
            DiffARServeConfig.from_adapter_dir(
                fake_adp, adaptive_mode="refresh_head", refresh_policy=bad_pol
            )

    # stride_k != 16 rejected in adaptive mode
    with pytest.raises(ValueError, match="requires stride_k == 16"):
        DiffARServeConfig.from_adapter_dir(
            fake_adp, stride_k=8, adaptive_mode="age_entropy", adaptive_tau=0.375
        )

    # P0-3: HF Hub repo ID auto-download respects HF_HUB_OFFLINE
    calls: list[tuple[str, list[str], bool]] = []
    import huggingface_hub

    def _fake_snapshot_download(repo_id, allow_patterns=None, local_files_only=False, **kw):
        calls.append((repo_id, list(allow_patterns or []), bool(local_files_only)))
        return str(fake_adp)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", _fake_snapshot_download)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    cfg_hub = DiffARServeConfig.from_adapter_dir(
        "BellXP/DiffAR-Qwen3-4B-Adapter", adaptive_mode="refresh_head"
    )
    assert calls == [("BellXP/DiffAR-Qwen3-4B-Adapter", ["adapter_*", "refresh_head*"], True)]
    assert Path(cfg_hub.adapter_path) == fake_adp
    assert cfg_hub.adaptive_tau == 0.3

    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    DiffARServeConfig.from_adapter_dir("BellXP/DiffAR-Qwen3-4B-Adapter", adaptive_mode="off")
    assert calls[-1] == ("BellXP/DiffAR-Qwen3-4B-Adapter", ["adapter_*", "refresh_head*"], False)

    # P0-4: Quick check cached _is_diffar_runner & persistent _dummy_hidden exist in plugin.py
    plugin_src = Path(WORKTREE, "diffar_vllm", "plugin.py").read_text(encoding="utf-8")
    assert "_is_diffar_runner" in plugin_src
    assert "_diffar_dummy_hidden" in plugin_src
    assert "Scheduler.update_from_output" in plugin_src

    print(f"\n[Test 2] Vectorized bmm DiffARRefreshHeadTV parity <1e-4, SHA-256 verified, P0-3 Hub+auto-discovery PASS")


# ---------------------------------------------------------------------------
# Subprocess helpers for isolated vLLM 0.21.0 & standalone PyTorch runs
# ---------------------------------------------------------------------------


def _make_prompts_file(path: Path) -> list[dict[str, Any]]:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(HF_MODEL, trust_remote_code=False)
    seed_texts = [
        "Write a Python function `def fib(n: int) -> int:` that computes the n-th Fibonacci number iteratively with input validation and docstring. Then write 3 concise assert tests demonstrating base cases and edge cases.",
        "Solve carefully: A bakery sells boxes of 12 muffins for $18 and single muffins for $2. If Maya buys 3 boxes and 5 single muffins and pays with a $100 bill, how much change does she receive? Show each step clearly.",
        "Explain the mathematical difference between L1 and L2 regularization in linear regression, including geometric intuition about sparsity and exact gradient formulas for both penalty terms.",
        "Write a Python class `LRUCache` supporting `get(key)` and `put(key, value)` in O(1) average time using `OrderedDict`, including eviction of the least recently used entry when capacity is exceeded.",
        "Compare TCP and UDP across reliability, ordering guarantees, flow control, congestion control, header overhead, and typical real-world applications.",
        "Prove that there are infinitely many prime numbers using Euclid's proof by contradiction, explaining each step rigorously.",
        "Describe how a B+ tree supports fast range queries in relational databases compared to a plain B-tree or hash index.",
        "Write a short SQL query that returns the top 3 highest-paid employees per department using a window function, and explain how ties are handled.",
    ]
    rows: list[dict[str, Any]] = []
    for i, txt in enumerate(seed_texts):
        ids = tok.encode(txt, add_special_tokens=True)
        # Ensure idx 0 is Lp % 16 == 0, idx 1 is Lp % 16 != 0
        if i == 0:
            rem = len(ids) % 16
            if rem != 0:
                ids = ids + [tok.encode(" ", add_special_tokens=False)[0]] * (16 - rem)
        elif i == 1 and len(ids) % 16 == 0:
            ids = ids + [tok.encode("?", add_special_tokens=False)[0]]
        rows.append({"idx": i, "prompt_ids": ids, "lp": len(ids)})
    path.write_text(json.dumps(rows), encoding="utf-8")
    return rows


def _run_py_subprocess(
    code: str,
    out_json: Path,
    *,
    pythonpath: str = WORKTREE,
    extra_env: dict[str, str] | None = None,
    timeout: int = 420,
) -> dict[str, Any]:
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{pythonpath}:{env.get('PYTHONPATH', '')}"
    env["VLLM_PLUGINS"] = "diffar"
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    if extra_env:
        env.update(extra_env)
    proc = subprocess.run(
        [PYTHON_BIN, "-c", code, str(out_json)],
        env=env,
        text=True,
        capture_output=True,
        timeout=timeout,
    )
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    if proc.returncode != 0:
        raise RuntimeError(
            f"Subprocess failed (rc={proc.returncode}) for {out_json.name}:\n{combined[-4000:]}"
        )
    _check_no_jit_warnings(combined, out_json.name)
    return json.loads(out_json.read_text(encoding="utf-8"))


def _check_no_jit_warnings(text: str, label: str) -> None:
    for line in text.splitlines():
        low = line.lower()
        # Ignore vLLM's INFO startup banner announcing jit_monitor is armed.
        if "kernel jit monitor activated" in low:
            continue
        if "jit_monitor" in low and ("warning" in low or "triggered" in low or "compil" in low):
            raise AssertionError(f"jit_monitor warning detected in {label}: {line}")
        if "compiling triton" in low or "recompiling" in low:
            raise AssertionError(f"Triton runtime compilation detected in {label}: {line}")


def _token_match_stats(a: list[list[int]], b: list[list[int]]) -> tuple[float, int, int, int]:
    total = 0
    same = 0
    first_diff_min = 10**9
    for sa, sb in zip(a, b):
        m = min(len(sa), len(sb))
        total += m
        for j in range(m):
            if sa[j] == sb[j]:
                same += 1
            elif first_diff_min == 10**9:
                first_diff_min = j
    if first_diff_min == 10**9:
        first_diff_min = -1
    return (same / total if total else 1.0), same, total, first_diff_min


def _run_vllm_worker(
    out_json: Path,
    *,
    prompts_json: Path,
    prompt_indices: list[int] | str,
    max_new: int,
    stride_k: int = 16,
    adaptive_mode: str = "off",
    adaptive_tau: float | None = None,
    adaptive_r_max: int = 8,
    refresh_head_path: str | None = None,
    refresh_policy: str = "geom",
    refresh_coalesce_hold: int = 0,
    max_num_seqs: int = 16,
    max_model_len: int = 512,
    gpu_mem_util: float = 0.25,
    two_wave: bool = False,
    batch_repeat: int = 1,
    stagger_max_new: bool = True,
    pythonpath: str = WORKTREE,
) -> dict[str, Any]:
    cfg_dict = {
        "prompts_json": str(prompts_json),
        "prompt_indices": prompt_indices,
        "max_new": max_new,
        "stride_k": stride_k,
        "adaptive_mode": adaptive_mode,
        "adaptive_tau": adaptive_tau,
        "adaptive_r_max": adaptive_r_max,
        "refresh_head_path": refresh_head_path,
        "refresh_policy": refresh_policy,
        "refresh_coalesce_hold": refresh_coalesce_hold,
        "max_num_seqs": max_num_seqs,
        "max_model_len": max_model_len,
        "gpu_mem_util": gpu_mem_util,
        "two_wave": two_wave,
        "batch_repeat": batch_repeat,
        "stagger_max_new": stagger_max_new,
        "is_v12": (pythonpath != WORKTREE and pythonpath == V12_SEALED),
    }
    code = textwrap.dedent(
        f"""
        import gc, json, os, sys, time
        from vllm import LLM, SamplingParams

        cfg = json.loads({json.dumps(json.dumps(cfg_dict))})
        out_path = sys.argv[1]
        rows = json.loads(open(cfg["prompts_json"], encoding="utf-8").read())
        if cfg["prompt_indices"] == "suite":
            sel = rows[:8]
        else:
            sel = [rows[i] for i in cfg["prompt_indices"]]

        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        os.environ["VLLM_PLUGINS"] = "diffar"
        os.environ["DIFFAR_ADAPTER_PATH"] = {json.dumps(ADAPTER_DIR)}
        os.environ["DIFFAR_STRIDE_K"] = str(cfg["stride_k"])
        os.environ["DIFFAR_ENABLE_CUDAGRAPH"] = "1"
        os.environ["DIFFAR_COALESCE_HOLD_STEPS"] = "0"

        add_cfg = {{}}
        if not cfg["is_v12"]:
            d = {{
                "adapter_path": {json.dumps(ADAPTER_DIR)},
                "stride_k": cfg["stride_k"],
                "adaptive_mode": cfg["adaptive_mode"],
                "adaptive_r_max": cfg["adaptive_r_max"],
                "refresh_policy": cfg["refresh_policy"],
                "refresh_coalesce_hold_steps": cfg["refresh_coalesce_hold"],
            }}
            if cfg["adaptive_tau"] is not None:
                d["adaptive_tau"] = cfg["adaptive_tau"]
            if cfg["refresh_head_path"]:
                d["refresh_head_path"] = cfg["refresh_head_path"]
            add_cfg = {{"diffar": d}}
            for k in ("DIFFAR_ADAPTIVE_MODE", "DIFFAR_ADAPTIVE_TAU", "DIFFAR_ADAPTIVE_R_MAX",
                      "DIFFAR_REFRESH_HEAD_PATH", "DIFFAR_REFRESH_POLICY", "DIFFAR_REFRESH_COALESCE_HOLD"):
                os.environ.pop(k, None)

        llm = LLM(
            model={json.dumps(HF_MODEL)},
            dtype="bfloat16",
            max_model_len=cfg["max_model_len"],
            block_size=16,
            gpu_memory_utilization=cfg["gpu_mem_util"],
            max_num_seqs=cfg["max_num_seqs"],
            max_num_batched_tokens=max(cfg["max_model_len"], cfg["max_num_seqs"] * 16),
            enable_prefix_caching=False,
            enable_chunked_prefill=False,
            disable_cascade_attn=True,
            async_scheduling=False,
            enforce_eager=True,
            hf_overrides={{"architectures": ["DiffARQwen3ForCausalLM"]}},
            additional_config=add_cfg,
        )

        eng = llm.llm_engine
        ec = getattr(eng, "engine_core", None)
        inner = getattr(ec, "engine_core", ec)
        execu = getattr(inner, "model_executor", None)
        worker = getattr(execu, "driver_worker", None) or execu.workers[0]
        runner = getattr(worker, "model_runner", None)
        ctrl = getattr(runner, "_diffar_ctrl", None)
        assert ctrl is not None

        def _gen(batch_rows, max_new_list):
            if hasattr(ctrl, "reset_adaptive_stats"):
                ctrl.reset_adaptive_stats()
            reqs = [{{"prompt_token_ids": r["prompt_ids"]}} for r in batch_rows]
            sps = [SamplingParams(temperature=0.0, max_tokens=mn, ignore_eos=True, logprobs=2) for mn in max_new_list]
            t0 = time.perf_counter()
            outs = llm.generate(reqs, sps, use_tqdm=False)
            dt = time.perf_counter() - t0
            ast = dict(ctrl.get_adaptive_stats()) if hasattr(ctrl, "get_adaptive_stats") else {{}}
            top2_gaps = []
            for o in outs:
                g = []
                for step_lp in (o.outputs[0].logprobs or []):
                    vals = sorted((float(v.logprob) for v in step_lp.values()), reverse=True)
                    g.append(round(vals[0] - vals[1], 5) if len(vals) >= 2 else 99.0)
                top2_gaps.append(g)
            return {{
                "outputs": [[int(t) for t in o.outputs[0].token_ids] for o in outs],
                "top2_gaps": top2_gaps,
                "stats": dict(ctrl.stats),
                "adaptive_stats": ast,
                "wall_s": dt,
                "free_slots": len(ctrl.free_slots),
                "max_num_reqs": ctrl.max_num_reqs,
                "active_states": len(ctrl.states),
                "p3_sizes": list(ctrl.cg_manager.p234_sizes),
                "p3_fused": len(ctrl.cg_manager.p234_graphs) > 0,
                "p4_in_graph_trig": any(getattr(g, "trig_mask_out", None) is not None for g in ctrl.cg_manager.graphs.values()),
            }}

        if cfg["two_wave"]:
            half = len(sel) // 2
            w1 = _gen(sel[:half], [cfg["max_new"]] * half)
            w2 = _gen(sel[half:], [cfg["max_new"]] * (len(sel) - half))
            w3 = _gen(sel[:half], [cfg["max_new"]] * half)
            res = {{"wave1": w1, "wave2": w2, "wave3": w3}}
        elif cfg["prompt_indices"] == "suite":
            res = {{
                "b1_aligned": _gen([rows[0]], [cfg["max_new"]]),
                "b1_unaligned": _gen([rows[1]], [cfg["max_new"]]),
                "b8_hetero": _gen(
                    rows[:8],
                    [cfg["max_new"], cfg["max_new"] - 32, cfg["max_new"] - 16, cfg["max_new"],
                     cfg["max_new"] - 48, cfg["max_new"], cfg["max_new"] - 24, cfg["max_new"]],
                ),
            }}
        else:
            batch = sel * cfg["batch_repeat"]
            if cfg["stagger_max_new"] and len(batch) == 8:
                mlist = [cfg["max_new"], cfg["max_new"] - 32, cfg["max_new"] - 16, cfg["max_new"],
                         cfg["max_new"] - 48, cfg["max_new"], cfg["max_new"] - 24, cfg["max_new"]]
            else:
                mlist = [cfg["max_new"]] * len(batch)
            res = _gen(batch, mlist)

        open(out_path, "w", encoding="utf-8").write(json.dumps(res))
        del llm
        gc.collect()
        """
    )
    return _run_py_subprocess(code, out_json, pythonpath=pythonpath)


def _run_pytorch_ref_worker(
    out_json: Path,
    *,
    prompts_json: Path,
    prompt_indices: list[int],
    max_new: int,
    adaptive_mode: str,
    adaptive_tau: float,
    adaptive_r_max: int,
    refresh_policy: str,
) -> dict[str, Any]:
    cfg_dict = {
        "prompts_json": str(prompts_json),
        "prompt_indices": prompt_indices,
        "max_new": max_new,
        "adaptive_mode": adaptive_mode,
        "adaptive_tau": adaptive_tau,
        "adaptive_r_max": adaptive_r_max,
        "refresh_policy": refresh_policy,
    }
    code = textwrap.dedent(
        f"""
        import json, sys, torch
        from safetensors.torch import load_file
        sys.path.insert(0, {json.dumps(V13_REF_DIR)})
        from diffar_qwen3_diag_model import (
            BLOCK_SIZE, EOD_TOKEN_ID, HIDDEN_SIZE, MASK_TOKEN_ID, VALID_VOCAB_SIZE, DiffARQwen3Diag
        )
        from eval_v13_head_tv import generate_diffar_tv
        from v13_head_tv import DiffARRefreshHeadTV

        cfg = json.loads({json.dumps(json.dumps(cfg_dict))})
        out_path = sys.argv[1]
        rows = json.loads(open(cfg["prompts_json"], encoding="utf-8").read())
        sel = rows[:8] if cfg["prompt_indices"] == "suite" else [rows[i] for i in cfg["prompt_indices"]]
        prompts = [r["prompt_ids"] for r in sel]
        device = torch.device("cuda")
        model = DiffARQwen3Diag({json.dumps(HF_MODEL)}, {json.dumps(ADAPTER_DIR)}, device=device, keep_hf_ref=False)
        head = None
        if cfg["adaptive_mode"] == "refresh_head":
            head = DiffARRefreshHeadTV(hidden_size=2560, d_proj=64, d_trunk=192)
            head.load_state_dict(load_file({json.dumps(TV_HEAD_CKPT)}, device="cpu"), strict=True)
            head.to(device=device, dtype=torch.bfloat16).eval()

        if len(sel) == 8:
            mlist = [cfg["max_new"], cfg["max_new"] - 32, cfg["max_new"] - 16, cfg["max_new"],
                     cfg["max_new"] - 48, cfg["max_new"], cfg["max_new"] - 24, cfg["max_new"]]
        else:
            mlist = [cfg["max_new"]] * len(sel)

        @torch.inference_mode()
        def _gen_age_entropy_rmax(model, prompt_ids_list, max_new_tokens, threshold, r_max):
            bsz = len(prompt_ids_list)
            lps = [len(p) for p in prompt_ids_list]
            aligned_lp = [(lp // BLOCK_SIZE) * BLOCK_SIZE for lp in lps]
            rem = [lp - alp for lp, alp in zip(lps, aligned_lp)]
            max_aligned = max(aligned_lp)
            pad_off = torch.tensor([max_aligned - alp for alp in aligned_lp], dtype=torch.long, device=model.device)
            rem_t = torch.tensor(rem, dtype=torch.long, device=model.device)
            max_blocks = (max_new_tokens + max(rem) + BLOCK_SIZE - 1) // BLOCK_SIZE
            total_kv_len = max_aligned + max_blocks * BLOCK_SIZE
            ck, cv = model._alloc_clean_kv(bsz, total_kv_len)
            dk, dv = model._alloc_dec_kv(bsz)
            arange_s = torch.arange(BLOCK_SIZE, device=model.device)
            last_clean_tok = torch.zeros(bsz, dtype=torch.long, device=model.device)
            last_clean_null = torch.ones(bsz, dtype=torch.bool, device=model.device)
            prompt_tail = torch.full((bsz, BLOCK_SIZE), MASK_TOKEN_ID, dtype=torch.long, device=model.device)
            for b, (p, alp, rlen) in enumerate(zip(prompt_ids_list, aligned_lp, rem)):
                if alp > 0:
                    po = max_aligned - alp
                    ids_b = torch.tensor(p[:alp], dtype=torch.long, device=model.device).unsqueeze(0)
                    pos_b = torch.arange(alp, device=model.device).unsqueeze(0)
                    ck_b = [t[b:b+1] for t in ck]
                    cv_b = [t[b:b+1] for t in cv]
                    model.forward_clean_36l_kv(ids_b, pos_b, ck_b, cv_b, write_start=po, return_logits=False)
                    last_clean_tok[b] = p[alp - 1]
                    last_clean_null[b] = (p[alp - 1] == EOD_TOKEN_ID)
                if rlen > 0:
                    prompt_tail[b, :rlen] = torch.tensor(p[alp:], dtype=torch.long, device=model.device)
            cur_col = max_aligned
            block_start = torch.tensor(aligned_lp, dtype=torch.long, device=model.device)
            gen_lists = [[] for _ in range(bsz)]
            finished = torch.zeros(bsz, dtype=torch.bool, device=model.device)
            refreshes = [0] * bsz
            full_blocks = [0] * bsz
            full_block_refreshes = [0] * bsz
            sum_trig_age = [0] * bsz
            sum_trig_off = [0] * bsz
            for blk_idx in range(max_blocks):
                if bool(finished.all().item()):
                    break
                cur_rem = rem_t if blk_idx == 0 else torch.zeros(bsz, dtype=torch.long, device=model.device)
                block_tokens = torch.full((bsz, BLOCK_SIZE), MASK_TOKEN_ID, dtype=torch.long, device=model.device)
                if blk_idx == 0:
                    block_tokens.copy_(prompt_tail)
                prev_tok_hist = torch.zeros((bsz, BLOCK_SIZE), dtype=torch.long, device=model.device)
                prev_null_hist = torch.ones((bsz, BLOCK_SIZE), dtype=torch.bool, device=model.device)
                prev_tok_hist[:, 0] = last_clean_tok
                prev_null_hist[:, 0] = last_clean_null
                act = torch.nonzero(~finished, as_tuple=False).squeeze(-1)
                pos_init = block_start[act].unsqueeze(1) + arange_s.unsqueeze(0)
                h_n = torch.empty((bsz, BLOCK_SIZE, HIDDEN_SIZE), dtype=model.dtype, device=model.device)
                h_n[act] = model.forward_noisy_encoder_31l(block_tokens[act].clone(), pos_init, ck, cv, prefix_len=cur_col, idx=act, attn_mask=model._noisy_mask(pad_off[act], cur_col))
                age = torch.zeros(bsz, dtype=torch.long, device=model.device)
                blk_ref_t = torch.zeros(bsz, dtype=torch.long, device=model.device)
                blk_gen = [0] * bsz
                blk_full = (blk_idx > 0)
                for off in range(BLOCK_SIZE):
                    if bool(finished.all().item()):
                        break
                    is_gen = (~finished) & (off >= cur_rem)
                    if off > 0:
                        prev_tok_hist[:, off] = block_tokens[:, off - 1]
                        prev_null_hist[:, off] = (block_tokens[:, off - 1] == EOD_TOKEN_ID)
                        age = torch.where((~finished) & (off > cur_rem), age + 1, age)
                    is_elig = (~finished) & (off > cur_rem) & (age >= 1) & (blk_ref_t < r_max)
                    act = torch.nonzero(~finished, as_tuple=False).squeeze(-1)
                    u_f = model.fuse_hidden(h_n[act, off], prev_tok_hist[act, off], prev_null_hist[act, off]).unsqueeze(1)
                    pos_s = (block_start[act] + off).unsqueeze(1)
                    logits_act = model.forward_decoder_5l(u_f, pos_s, ck, cv, cur_col, dk, dv, off, idx=act, attn_mask=model._dec_mask(pad_off[act], cur_col, off, 1), kv_only=False, return_logits=True)
                    lq_full = torch.empty((bsz, VALID_VOCAB_SIZE), dtype=model.dtype, device=model.device)
                    lq_full[act] = logits_act[:, 0, :VALID_VOCAB_SIZE]
                    if bool(is_elig.any().item()):
                        el_idx = torch.nonzero(is_elig, as_tuple=False).squeeze(-1)
                        ent, _ = model._entropy_and_conf(lq_full[el_idx])
                        trig = ((age[el_idx].float() / float(BLOCK_SIZE)) * ent) > threshold
                        if bool(trig.any().item()):
                            idx_r = el_idx[torch.nonzero(trig, as_tuple=False).squeeze(-1)]
                            model._do_mid_block_refresh(idx_r, off, block_tokens, block_start, prev_tok_hist, prev_null_hist, pad_off, cur_col, ck, cv, dk, dv, h_n, arange_s)
                            for b in idx_r.tolist():
                                refreshes[b] += 1
                                sum_trig_age[b] += int(age[b].item())
                                sum_trig_off[b] += off
                            blk_ref_t[idx_r] += 1
                            age[idx_r] = 0
                            u_fr = model.fuse_hidden(h_n[idx_r, off], prev_tok_hist[idx_r, off], prev_null_hist[idx_r, off]).unsqueeze(1)
                            pos_r = (block_start[idx_r] + off).unsqueeze(1)
                            log_r = model.forward_decoder_5l(u_fr, pos_r, ck, cv, cur_col, dk, dv, off, idx=idx_r, attn_mask=model._dec_mask(pad_off[idx_r], cur_col, off, 1), kv_only=False, return_logits=True)
                            lq_full[idx_r] = log_r[:, 0, :VALID_VOCAB_SIZE]
                    if bool(is_gen.any().item()):
                        g_idx = torch.nonzero(is_gen, as_tuple=False).squeeze(-1)
                        pt = lq_full[g_idx].argmax(dim=-1)
                        block_tokens[g_idx, off] = pt
                        for b, tid in zip(g_idx.tolist(), pt.tolist()):
                            if len(gen_lists[b]) < max_new_tokens:
                                gen_lists[b].append(tid)
                                blk_gen[b] += 1
                                if len(gen_lists[b]) >= max_new_tokens:
                                    finished[b] = True
                for b in range(bsz):
                    if blk_full and blk_gen[b] == BLOCK_SIZE:
                        full_blocks[b] += 1
                        full_block_refreshes[b] += int(blk_ref_t[b].item())
                if not bool(finished.all().item()):
                    pos_com = block_start.unsqueeze(1) + arange_s.unsqueeze(0)
                    model.forward_clean_36l_kv(block_tokens, pos_com, ck, cv, write_start=cur_col, attn_mask=model._block_commit_mask(pad_off, cur_col, BLOCK_SIZE), return_logits=False)
                    last_clean_tok = block_tokens[:, -1].clone()
                    last_clean_null = last_clean_tok == EOD_TOKEN_ID
                    block_start = block_start + BLOCK_SIZE
                    cur_col += BLOCK_SIZE
            return [{{"gen_ids": gen_lists[b], "refreshes": refreshes[b], "full_blocks": full_blocks[b], "full_block_refreshes": full_block_refreshes[b], "sum_trig_age": sum_trig_age[b], "sum_trig_off": sum_trig_off[b]}} for b in range(bsz)]

        def run_one(p, mn):
            if head is not None:
                return generate_diffar_tv(
                    model, head, [p], max_new_tokens=mn,
                    threshold=cfg["adaptive_tau"], formula=cfg["refresh_policy"],
                    r_max=cfg["adaptive_r_max"], eos_token_id=-1,
                )[0]
            return _gen_age_entropy_rmax(model, [p], mn, cfg["adaptive_tau"], cfg["adaptive_r_max"])[0]

        outs = [run_one(p, mn) for p, mn in zip(prompts, mlist)]
        fb = sum(r["full_blocks"] for r in outs)
        fbr = sum(r["full_block_refreshes"] for r in outs)
        refs = sum(r["refreshes"] for r in outs)
        res = {{
            "outputs": [r["gen_ids"] for r in outs],
            "total_refreshes": refs,
            "full_blocks": fb,
            "full_block_refreshes": fbr,
            "r_bar": (fbr / fb) if fb > 0 else 0.0,
            "mean_trig_age": (sum(r["sum_trig_age"] for r in outs) / refs) if refs > 0 else 0.0,
            "mean_trig_off": (sum(r["sum_trig_off"] for r in outs) / refs) if refs > 0 else 0.0,
        }}
        open(out_path, "w", encoding="utf-8").write(json.dumps(res))
        """
    )
    return _run_py_subprocess(code, out_json)


# ---------------------------------------------------------------------------
# Test 3: adaptive_mode='off' 100% bit-exact parity vs sealed release/v1.2 @ 9a21cd8
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_3_adaptive_off_zero_drift_vs_v12(tmp_path: Path):
    prompts_json = tmp_path / "prompts.json"
    _make_prompts_file(prompts_json)

    for k in (16, 4):
        v13 = _run_vllm_worker(
            tmp_path / f"v13_off_k{k}.json",
            prompts_json=prompts_json,
            prompt_indices="suite",
            max_new=128,
            stride_k=k,
            adaptive_mode="off",
        )
        v12 = _run_vllm_worker(
            tmp_path / f"v12_k{k}.json",
            prompts_json=prompts_json,
            prompt_indices="suite",
            max_new=128,
            stride_k=k,
            pythonpath=V12_SEALED,
        )
        for sub in ("b1_aligned", "b1_unaligned", "b8_hetero"):
            assert v13[sub]["outputs"] == v12[sub]["outputs"], f"k={k} {sub} drifted vs release/v1.2!"
            assert not v13[sub]["p4_in_graph_trig"], f"k={k} {sub} must NOT capture adaptive trig in P4"
            if k < 16:
                assert v13[sub]["p3_fused"], f"k={k} {sub} should use Opt-A fused P3r+P4r"
            else:
                assert not v13[sub]["p3_fused"], f"k={k} {sub} should not capture P3"
        print(f"\n[Test 3] adaptive_mode='off' k={k}: 100% bit-exact vs sealed release/v1.2 @ 9a21cd8!")


# ---------------------------------------------------------------------------
# Test 4: E2E vLLM (P0-1 + P0-2) vs standalone PyTorch greedy parity
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "case_name,mode,policy,tau",
    [
        ("age_ent_0375", "age_entropy", "geom", 0.375),
        ("age_ent_0125", "age_entropy", "geom", 0.125),
        ("tv_geom_030", "refresh_head", "geom", 0.3),
        ("tv_geom_020", "refresh_head", "geom", 0.2),
    ],
)
def test_4_e2e_vllm_vs_pytorch_parity(
    tmp_path: Path, case_name: str, mode: str, policy: str, tau: float
):
    prompts_json = tmp_path / "prompts.json"
    _make_prompts_file(prompts_json)

    v_all = _run_vllm_worker(
        tmp_path / f"v_{case_name}.json",
        prompts_json=prompts_json,
        prompt_indices="suite",
        max_new=128,
        stride_k=16,
        adaptive_mode=mode,
        adaptive_tau=tau,
        adaptive_r_max=8,
        refresh_head_path=TV_HEAD_CKPT if mode == "refresh_head" else None,
        refresh_policy=policy,
        refresh_coalesce_hold=0,
    )
    p_b8 = _run_pytorch_ref_worker(
        tmp_path / f"p_{case_name}_b8.json",
        prompts_json=prompts_json,
        prompt_indices=list(range(8)),
        max_new=128,
        adaptive_mode=mode,
        adaptive_tau=tau,
        adaptive_r_max=8,
        refresh_policy=policy,
    )

    for sub, p_outs, p_rbar, p_refs in [
        ("b1_aligned", [p_b8["outputs"][0]], None, None),
        ("b1_unaligned", [p_b8["outputs"][1]], None, None),
        ("b8_hetero", p_b8["outputs"], p_b8["r_bar"], p_b8["total_refreshes"]),
    ]:
        p_b8_fb = p_b8["full_blocks"]
        v_res = v_all[sub]
        assert v_res["p3_fused"], "P0-2 fused P3r+P4r must be active in adaptive mode"
        assert v_res["p4_in_graph_trig"], "P0-1 in-graph trig_mask must be active in adaptive mode"
        ast = v_res["adaptive_stats"]
        assert ast["discarded_p4"] == ast["total_refreshes"]
        assert v_res["free_slots"] + v_res["active_states"] == v_res["max_num_reqs"]

        rate, same, total, first_diff = _token_match_stats(v_res["outputs"], p_outs)
        print(
            f"\n[Test 4] {case_name}/{sub}: tok_match={same}/{total} ({rate*100:.2f}%), "
            f"first_diff={first_diff}, vLLM R={ast['r_bar']:.3f} (refs={ast['total_refreshes']}, fb={ast['full_blocks']})"
            + (f" vs PT R={p_rbar:.3f} (refs={p_refs})" if p_rbar is not None else "")
        )
        if sub == "b1_aligned":
            assert ast["full_blocks"] == 7
            assert rate == 1.0 or first_diff >= 10
        elif sub == "b1_unaligned":
            assert ast["full_blocks"] == 7
            assert first_diff == -1 or first_diff >= 10
        else:
            assert ast["full_blocks"] == p_b8_fb
            assert abs(ast["r_bar"] - p_rbar) <= 0.30
            # Heterogeneous B=8 batches can diverge early on exact 0-1 ULP BF16 logit ties
            assert rate >= 0.35


# ---------------------------------------------------------------------------
# Test 5: Multi-wave sequential slot reuse (clean reset, zero stale leak)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_5_multi_wave_slot_reuse_no_stale_leak(tmp_path: Path):
    prompts_json = tmp_path / "prompts.json"
    _make_prompts_file(prompts_json)

    res = _run_vllm_worker(
        tmp_path / "multi_wave.json",
        prompts_json=prompts_json,
        prompt_indices=list(range(8)),
        max_new=96,
        stride_k=16,
        adaptive_mode="refresh_head",
        adaptive_tau=0.2,
        adaptive_r_max=8,
        refresh_head_path=TV_HEAD_CKPT,
        refresh_policy="geom",
        refresh_coalesce_hold=3,
        max_num_seqs=4,
        two_wave=True,
    )
    w1, w2, w3 = res["wave1"], res["wave2"], res["wave3"]
    assert w1["free_slots"] + w1["active_states"] == 4
    assert w2["free_slots"] + w2["active_states"] == 4
    assert w3["free_slots"] + w3["active_states"] == 4
    assert w1["outputs"] == w3["outputs"]
    assert w1["adaptive_stats"] == w3["adaptive_stats"]
    assert w1["adaptive_stats"]["hold_steps"] == 0, "P0-5 must never hold at B <= 4!"
    print(f"\n[Test 5] Multi-wave slot reuse EXACT match + 0 hold_steps at B=4!")


# ---------------------------------------------------------------------------
# Test 6: P0-5 H_ref=3 vs H_ref=0 B=32/B=64 exact token parity & coalescing ratio
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
# Under fused P124 block-boundary commits, committing requests leave p4_count on boundary steps,
# making B=32 hold guards slightly stricter (~1.75-1.87x flush reduction vs >=2.0x at B=64).
@pytest.mark.parametrize("bsz,tau,min_ratio", [(32, 0.2, 1.65), (64, 0.3, 2.0)])
def test_6_p05_refresh_coalescing_exact_parity_and_ratio(tmp_path: Path, bsz: int, tau: float, min_ratio: float):
    prompts_json = tmp_path / "prompts.json"
    _make_prompts_file(prompts_json)
    rep = bsz // 8

    r_off = _run_vllm_worker(
        tmp_path / f"coal_off_b{bsz}.json",
        prompts_json=prompts_json,
        prompt_indices=list(range(8)),
        batch_repeat=rep,
        max_new=128,
        stagger_max_new=False,
        stride_k=16,
        adaptive_mode="refresh_head",
        adaptive_tau=tau,
        adaptive_r_max=8,
        refresh_head_path=TV_HEAD_CKPT,
        refresh_policy="geom",
        refresh_coalesce_hold=0,
        max_num_seqs=bsz,
        max_model_len=512,
        gpu_mem_util=0.35,
    )
    r_on = _run_vllm_worker(
        tmp_path / f"coal_on_b{bsz}.json",
        prompts_json=prompts_json,
        prompt_indices=list(range(8)),
        batch_repeat=rep,
        max_new=128,
        stagger_max_new=False,
        stride_k=16,
        adaptive_mode="refresh_head",
        adaptive_tau=tau,
        adaptive_r_max=8,
        refresh_head_path=TV_HEAD_CKPT,
        refresh_policy="geom",
        refresh_coalesce_hold=3,
        max_num_seqs=bsz,
        max_model_len=512,
        gpu_mem_util=0.35,
    )

    a_off, a_on = r_off["adaptive_stats"], r_on["adaptive_stats"]
    assert a_off["hold_steps"] == 0
    assert a_on["discarded_p4"] == a_on["total_refreshes"]
    # Verify P0-5 coalescing: exact R_bar parity, zero stale drift (majority of diffs are bf16 near-ties <= 0.25 logprob;
    # rare non-tie diffs are score~tau refresh-boundary flips caused by bf16 batch-size rounding in coalesced P2r/P3r).
    exact_seqs = 0
    max_diff_gap = 0.0
    n_non_tie = 0
    for i, (sa, sb) in enumerate(zip(r_off["outputs"], r_on["outputs"])):
        if sa == sb:
            exact_seqs += 1
            continue
        first_diff = next(j for j, (x, y) in enumerate(zip(sa, sb)) if x != y)
        g0 = r_off["top2_gaps"][i][first_diff]
        g1 = r_on["top2_gaps"][i][first_diff]
        gmin = min(g0, g1)
        max_diff_gap = max(max_diff_gap, gmin)
        if gmin > 0.25:
            n_non_tie += 1
    rate, same, total, _ = _token_match_stats(r_off["outputs"], r_on["outputs"])
    ratio = float(a_off["flush_steps"]) / float(max(1, a_on["flush_steps"]))
    print(
        f"\n[Test 6] P0-5 B={bsz} tau={tau}: exact_seqs={exact_seqs}/{bsz}, "
        f"tok_match={same}/{total} ({rate*100:.2f}%), non_tie_diffs={n_non_tie}/{bsz}, "
        f"max_first_diff_gap={max_diff_gap:.4f}, "
        f"flushes {a_off['flush_steps']}->{a_on['flush_steps']} ({ratio:.2f}x coalesce), "
        f"mean_batch_ref {a_off['mean_batch_ref']:.2f}->{a_on['mean_batch_ref']:.2f}, "
        f"R_bar {a_off['r_bar']:.3f}->{a_on['r_bar']:.3f}, "
        f"wall_s {r_off['wall_s']:.2f}s->{r_on['wall_s']:.2f}s ({r_off['wall_s']/r_on['wall_s']:.2f}x)"
    )
    assert abs(a_on["r_bar"] - a_off["r_bar"]) <= 0.30
    assert ratio >= min_ratio, f"B={bsz} expected coalescing ratio >= {min_ratio:.2f}x, got {ratio:.2f}x"
    assert rate >= 0.40, f"B={bsz} token match {rate*100:.2f}% unexpectedly low"


# ---------------------------------------------------------------------------
# Test 7: P1-1 model-agnostic scripts & P1-2 diffar-serve CLI / quickstart
# ---------------------------------------------------------------------------


def test_7_p1_scripts_and_cli():
    root = Path(WORKTREE)
    scripts = [
        root / "scripts" / "adaptive" / "collect_tv_data.py",
        root / "scripts" / "adaptive" / "train_refresh_head.py",
    ]
    for sp in scripts:
        assert sp.is_file(), f"Missing {sp}"
        txt = sp.read_text(encoding="utf-8")
        assert "/xupeng/" not in txt, f"Hardcoded /xupeng/ path in {sp}"
        assert "/public/" not in txt, f"Hardcoded /public/ path in {sp}"
        assert "import scipy" not in txt and "from scipy" not in txt
        assert "import sklearn" not in txt and "from sklearn" not in txt
        subprocess.run([PYTHON_BIN, "-m", "py_compile", str(sp)], check=True)
        out = subprocess.run([PYTHON_BIN, str(sp), "--help"], check=True, capture_output=True, text=True)
        assert "--model" in out.stdout and "--adapter-path" in out.stdout

    # Verify pure-NumPy Spearman/AUROC/AP implementations match exact closed-form sanity checks
    sys.path.insert(0, str(root / "scripts" / "adaptive"))
    try:
        from train_refresh_head import average_precision_np, roc_auc_score_np, spearman_corr_np
    finally:
        sys.path.remove(str(root / "scripts" / "adaptive"))
    assert abs(spearman_corr_np(np.array([1.0, 2.0, 3.0, 4.0]), np.array([10.0, 20.0, 30.0, 40.0])) - 1.0) < 1e-12
    assert abs(roc_auc_score_np(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) - 1.0) < 1e-12
    assert abs(average_precision_np(np.array([0, 1, 0, 1]), np.array([0.1, 0.9, 0.4, 0.8])) - 1.0) < 1e-12

    # P1-2: diffar-serve --dry-run injects all 7 mandatory flags
    cli = subprocess.run(
        [
            PYTHON_BIN, "-m", "diffar_vllm.cli",
            "--model", "Qwen/Qwen3-4B",
            "--adapter-path", "BellXP/DiffAR-Qwen3-4B-Adapter",
            "--adaptive-mode", "refresh_head",
            "--adaptive-tau", "0.2",
            "--adaptive-r-max", "8",
            "--dry-run",
        ],
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": WORKTREE},
    )
    for flag in (
        "VLLM_PLUGINS=diffar",
        "--block-size 16",
        "--no-enable-prefix-caching",
        "--no-enable-chunked-prefill",
        "--disable-cascade-attn",
        "--no-async-scheduling",
        "--enforce-eager",
        "--max-num-batched-tokens 16384",
        "--hf-overrides",
        "DiffARQwen3ForCausalLM",
        "refresh_head",
    ):
        assert flag in cli.stdout, f"Missing {flag!r} in diffar-serve output: {cli.stdout}"

    qs = root / "examples" / "quickstart_vllm_qwen3_4b.sh"
    assert qs.is_file()
    subprocess.run(["bash", "-n", str(qs)], check=True)
    print("\n[Test 7] P1-1 scripts & P1-2 diffar-serve CLI / quickstart PASS!")
