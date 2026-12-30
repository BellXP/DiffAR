#!/usr/bin/env python
"""Unified offline post-training evaluation runner for DiffAR v1.2 (Qwen3 retrofit).

One command, data-parallel over ``torchrun --nproc_per_node N`` (rows are sharded ``rows[rank::world]``):

  * ``val_nll``   : coarse-to-fine CTF-k NLL on a packed uint32 ``val.bin`` for every k in ``--strides``
                    (+ Clean-AR NLL drift reference, per-offset NLL j=0..S-1, KL/TV vs Clean-AR at k=S).
  * ``gsm8k`` / ``math500`` / ``humaneval`` : chat-template (``--thinking-mode {no_thinking,thinking,both}``) KV-cached DiffAR
                    generation for every k in ``--strides`` (k=S -> block refresh, k<S -> stride-k refresh),
                    scored with \\boxed{} extraction (+ ``math_verify`` when installed) and sandboxed
                    HumanEval execution (subprocess, timeout + rlimits).

Model: ``--diffar-init-from-hf <hf_dir>`` plus either ``--diffar-load-adapter <exported adapter dir>`` or
``--load <torch_dist ckpt dir> [--ckpt-step N]``. All paths come from the CLI / environment
(``DIFFAR_EVAL_DATASET_DIR``, ``DIFFAR_VAL_BIN``, ``DIFFAR_HF_DIR``); nothing is hardcoded.

Datasets: ``<eval-dataset-dir>/{gsm8k,math500,humaneval}.jsonl`` with rows
``{"turns": [prompt], "gold": {"answer": ...}}`` (HumanEval: ``gold = {"entry_point", "test"}``).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Iterable, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
GEN_TASKS = ("gsm8k", "math500", "humaneval")
ALL_TASKS = ("val_nll",) + GEN_TASKS
DEFAULT_MAX_NEW_TOKENS = {"gsm8k": 512, "math500": 1024, "humaneval": 512}
DEFAULT_THINKING_MAX_NEW_TOKENS = {"gsm8k": 4096, "math500": 4096, "humaneval": 4096}
THINKING_MODES = ("no_thinking", "thinking", "both")
DEFAULT_EOD_FINEWEB = 151643
DEFAULT_EOD_DUALMODE = 151645


# ----------------------------------------------------------------------------- pure helpers (CPU-testable)


def parse_int_list(text: str) -> list[int]:
    vals = [int(x) for x in str(text).replace(" ", "").split(",") if x]
    if not vals or any(v < 1 for v in vals):
        raise ValueError(f"expected comma-separated positive ints, got {text!r}")
    return vals


def parse_tasks(text: str) -> list[str]:
    tasks = [t for t in str(text).replace(" ", "").split(",") if t]
    bad = [t for t in tasks if t not in ALL_TASKS]
    if bad or not tasks:
        raise ValueError(f"unknown tasks {bad}; choose from {ALL_TASKS}")
    return tasks


def shard_rows(rows: Sequence, rank: int, world: int) -> list:
    return list(rows[rank::world])


def resolve_thinking_modes(mode: str) -> list[str]:
    if mode == "no_thinking":
        return ["no_thinking"]
    if mode == "thinking":
        return ["thinking"]
    if mode == "both":
        return ["no_thinking", "thinking"]
    raise ValueError(f"unsupported thinking_mode={mode!r}; expected one of {THINKING_MODES}")


def resolve_max_new_tokens(task: str, thinking_mode: str, explicit: int | None, seq_length: int) -> int:
    if explicit is not None:
        max_new = int(explicit)
    elif thinking_mode == "thinking":
        if int(seq_length) < 8192:
            raise ValueError(
                f"--thinking-mode {thinking_mode} defaults to 4096 max_new_tokens and expects "
                f"--seq-length >= 8192 (got {seq_length}); pass --seq-length 8192 or explicit --max-new-tokens."
            )
        max_new = DEFAULT_THINKING_MAX_NEW_TOKENS[task]
    else:
        max_new = DEFAULT_MAX_NEW_TOKENS[task]
    if max_new <= 0:
        raise ValueError(f"max_new_tokens must be positive, got {max_new}")
    if max_new >= int(seq_length):
        raise ValueError(f"max_new_tokens ({max_new}) must be strictly less than seq_length ({seq_length})")
    return max_new


def truncate_prompt_ids(p_ids: Sequence[int], seq_length: int, max_new_tokens: int) -> list[int]:
    max_prompt = int(seq_length) - int(max_new_tokens)
    if max_prompt <= 0:
        raise ValueError(
            f"max_new_tokens ({max_new_tokens}) must be strictly less than seq_length ({seq_length})"
        )
    ids = list(p_ids)
    if len(ids) > max_prompt:
        return ids[-max_prompt:]
    return ids


def strip_thinking(text: str) -> tuple[str, bool]:
    """Strip Qwen3 ``<think>...</think>`` blocks; return ``(final_text, unclosed_think)``."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    if "<think>" in cleaned:
        return "", True
    if "</think>" in cleaned:
        cleaned = cleaned.rsplit("</think>", 1)[-1]
    return cleaned.strip(), False


def infer_eod_token_id(
    explicit: int | None = None,
    adapter_cfg: dict | None = None,
    ckpt_args=None,
    *,
    dataset_preset: str | None = None,
) -> int:
    if explicit is not None:
        return int(explicit)
    if adapter_cfg:
        val = adapter_cfg.get("eod_token_id")
        if val is None:
            val = (adapter_cfg.get("model_args") or {}).get("diffar_eod_token_id")
        if val is not None:
            return int(val)
    if ckpt_args is not None:
        val = ckpt_args.get("diffar_eod_token_id") if isinstance(ckpt_args, dict) else getattr(ckpt_args, "diffar_eod_token_id", None)
        if val is not None and int(val) >= 0:
            return int(val)
    if dataset_preset == "fineweb_only":
        return DEFAULT_EOD_FINEWEB
    if dataset_preset in ("blend", "onpolicy_only"):
        return DEFAULT_EOD_DUALMODE
    return DEFAULT_EOD_DUALMODE


def sync_eod_token_id(model, args, eod_token_id: int) -> int:
    eod = int(eod_token_id)
    if args is not None:
        args.diffar_eod_token_id = eod
    if hasattr(model, "diffar_config") and model.diffar_config is not None:
        if dataclasses.is_dataclass(model.diffar_config):
            model.diffar_config = dataclasses.replace(model.diffar_config, eod_token_id=eod)
        else:
            model.diffar_config.eod_token_id = eod
    return eod


def _load_ckpt_common_args(load_dir: str | None, ckpt_step: int | None = None):
    if not load_dir:
        return None
    base = Path(load_dir)
    step = ckpt_step
    if step is None:
        tracker = base / "latest_checkpointed_iteration.txt"
        if tracker.is_file():
            raw = tracker.read_text(encoding="utf-8").strip()
            if raw.isdigit():
                step = int(raw)
    if step is None:
        return None
    common_pt = base / f"iter_{step:07d}" / "common.pt"
    if not common_pt.is_file():
        return None
    try:
        import torch

        state = torch.load(str(common_pt), map_location="cpu", weights_only=False)
        return state.get("args") if isinstance(state, dict) else None
    except Exception:
        return None


def extract_last_boxed(text: str) -> str | None:
    text, unclosed = strip_thinking(text)
    if unclosed:
        return None
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    depth = 0
    start = idx + len("\\boxed{")
    for i in range(start, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            if depth == 0:
                return text[start:i].strip()
            depth -= 1
    return None


def extract_gsm8k_answer(text: str) -> str:
    text, unclosed = strip_thinking(text)
    if unclosed:
        return ""
    boxed = extract_last_boxed(text)
    if boxed is not None:
        return boxed
    m = re.findall(r"####\s*([^\n]+)", text)
    if m:
        return m[-1].strip()
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    return nums[-1].strip() if nums else ""


def normalize_number(s: str) -> str:
    s = str(s).strip().replace(",", "").replace("$", "").replace(" ", "")
    s = re.sub(r"^\\text\{(.*)\}$", r"\1", s)
    if s.endswith("."):
        s = s[:-1]
    m = re.match(r"^(-?\d+)(?:\.0+)?$", s)
    if m:
        return str(int(m.group(1)))
    return s


def _math_verify_equal(gold: str, pred: str) -> bool | None:
    try:
        from math_verify import parse, verify  # type: ignore
    except Exception:
        return None
    try:
        return bool(verify(parse(f"${gold}$"), parse(f"${pred}$")))
    except Exception:
        return None


def grade_gsm8k(response: str, gold: str) -> bool:
    pred = extract_gsm8k_answer(response)
    if not pred:
        return False
    if normalize_number(pred) == normalize_number(gold):
        return True
    mv = _math_verify_equal(str(gold), pred)
    return bool(mv)


def _strip_math(s: str) -> str:
    s = str(s).strip().strip("$").replace(" ", "").replace("\\!", "")
    s = s.replace("\\left", "").replace("\\right", "").replace("dfrac", "frac").replace("tfrac", "frac")
    return s.rstrip(".")


def grade_math(response: str, gold: str) -> bool:
    pred = extract_last_boxed(response)
    if pred is None:
        return False
    if _strip_math(pred) == _strip_math(gold):
        return True
    mv = _math_verify_equal(str(gold), pred)
    return bool(mv)


_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL)


def extract_prompt_code(prompt: str) -> str:
    blocks = _CODE_BLOCK_RE.findall(prompt)
    return blocks[0] if blocks else prompt


def extract_completion_code(response: str, entry_point: str) -> str:
    response, unclosed = strip_thinking(response)
    if unclosed or not response:
        return ""
    blocks = _CODE_BLOCK_RE.findall(response)
    if not blocks:
        # Unterminated block (generation hit max tokens) -> take everything after the fence.
        m = re.search(r"```(?:python|py)?[ \t]*\n(.*)$", response, re.DOTALL)
        blocks = [m.group(1)] if m else [response]
    for block in blocks:
        if re.search(rf"def\s+{re.escape(entry_point)}\s*\(", block):
            return block
    return blocks[0]


def _is_indented_body(code: str, entry_point: str) -> bool:
    if re.search(rf"^def\s+{re.escape(entry_point)}\s*\(", code, re.MULTILINE):
        return False
    for line in code.splitlines():
        if line.strip():
            return line[0] in (" ", "\t")
    return False


def build_humaneval_program(prompt: str, response: str, entry_point: str, test: str) -> str:
    prompt_code = extract_prompt_code(prompt)
    comp_code = extract_completion_code(response, entry_point)
    if not comp_code.strip():
        return ""
    if _is_indented_body(comp_code, entry_point):
        sep = "" if (not prompt_code or prompt_code.endswith("\n")) else "\n"
        combined = f"{prompt_code}{sep}{comp_code}"
        return "\n".join([combined, test, f"check({entry_point})", ""])
    return "\n".join([prompt_code, comp_code, test, f"check({entry_point})", ""])


def _limit_resources() -> None:  # pragma: no cover - runs in the child process
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
        resource.setrlimit(resource.RLIMIT_CPU, (20, 20))
        resource.setrlimit(resource.RLIMIT_FSIZE, (16 << 20, 16 << 20))
    except Exception:
        pass
    os.setsid()


def run_humaneval_program(program: str, timeout_s: float = 10.0) -> tuple[bool, str]:
    """Execute ``program`` in an isolated child interpreter (temp cwd, no env, timeout, rlimits)."""
    with tempfile.TemporaryDirectory(prefix="he_") as tmp:
        path = Path(tmp) / "prog.py"
        path.write_text(program, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(path)],
                cwd=tmp,
                env={"PATH": "/usr/bin:/bin", "PYTHONHASHSEED": "0"},
                capture_output=True,
                text=True,
                timeout=timeout_s,
                preexec_fn=_limit_resources if os.name == "posix" else None,
            )
        except subprocess.TimeoutExpired:
            return False, "timeout"
        return proc.returncode == 0, (proc.stderr or "")[-500:]


def load_jsonl(path: Path, limit: int | None = None) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
                if limit is not None and len(rows) >= limit:
                    break
    return rows


def grade_row(task: str, row: dict, response: str) -> tuple[bool, dict]:
    gold = row.get("gold") or {}
    if task == "gsm8k":
        return grade_gsm8k(response, str(gold["answer"])), {"pred": extract_gsm8k_answer(response)}
    if task == "math500":
        return grade_math(response, str(gold["answer"])), {"pred": extract_last_boxed(response)}
    if task == "humaneval":
        _, unclosed = strip_thinking(response)
        if unclosed:
            return False, {"stderr_tail": "unclosed <think>"}
        program = build_humaneval_program(row["turns"][0], response, gold["entry_point"], gold["test"])
        if not program:
            return False, {"stderr_tail": "empty completion"}
        ok, err = run_humaneval_program(program)
        return ok, {"stderr_tail": err}
    raise ValueError(task)


# ----------------------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--diffar-init-from-hf", default=os.environ.get("DIFFAR_HF_DIR"), help="HF Qwen3 base dir (frozen base).")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--diffar-load-adapter", default=None, help="Exported v1.2 adapter dir (adapter_model.safetensors + adapter_config.json).")
    src.add_argument("--load", default=None, help="torch_dist checkpoint dir (Megatron --load).")
    p.add_argument("--ckpt-step", type=int, default=None, help="Specific iteration to load with --load.")
    p.add_argument("--tokenizer", default=None, help="HF tokenizer dir (defaults to --diffar-init-from-hf).")
    p.add_argument("--eval-dataset-dir", default=os.environ.get("DIFFAR_EVAL_DATASET_DIR"), help="Dir with gsm8k/math500/humaneval .jsonl.")
    p.add_argument("--val-bin", default=os.environ.get("DIFFAR_VAL_BIN"), help="Packed uint32 held-out val.bin for val_nll.")
    p.add_argument("--val-rows", type=int, default=64, help="Number of seq-length rows of val.bin to score.")
    p.add_argument("--val-batch-size", type=int, default=4)
    p.add_argument("--tasks", default="val_nll,gsm8k,math500,humaneval")
    p.add_argument("--strides", default="1,4,8,16", help="k values: CTF-k for val_nll; refresh stride for generation (k=S -> block refresh).")
    p.add_argument("--limit", type=int, default=None, help="Max rows per generation task (smoke tests).")
    p.add_argument("--max-new-tokens", type=int, default=None, help="Override per-task generation budget.")
    p.add_argument("--seq-length", type=int, default=2048)
    p.add_argument("--block-size", type=int, default=16)
    p.add_argument("--lora-rank", type=int, default=None, help="Defaults to adapter_config.json or 128.")
    p.add_argument("--lora-alpha", type=float, default=None, help="Defaults to adapter_config.json or 256.")
    p.add_argument("--eos-token-id", type=int, default=None, help="Stop token (default: <|im_end|> of the tokenizer).")
    p.add_argument(
        "--eod-token-id",
        type=int,
        default=None,
        help="EOD token id for Fuse e_null resets (auto-inferred from adapter_config.json / common.pt; defaults to 151645 for dual-mode/blend, 151643 for fineweb_only).",
    )
    p.add_argument(
        "--thinking-mode",
        choices=THINKING_MODES,
        default="no_thinking",
        help="Qwen3 chat template thinking mode for generation tasks (default: no_thinking).",
    )
    p.add_argument("--out-dir", required=True)
    p.add_argument(
        "--sample-use-cuda-graph",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable CUDA graphs for DiffAR generation (default: enabled on CUDA).",
    )
    p.add_argument("--seed", type=int, default=1234)
    return p


def validate_cli(a: argparse.Namespace) -> None:
    a.task_list = parse_tasks(a.tasks)
    a.stride_list = parse_int_list(a.strides)
    if any(k > a.block_size for k in a.stride_list):
        raise SystemExit(f"--strides must be <= --block-size ({a.block_size})")
    if not a.diffar_init_from_hf:
        raise SystemExit("--diffar-init-from-hf (or DIFFAR_HF_DIR) is required")
    if not (a.diffar_load_adapter or a.load):
        raise SystemExit("pass --diffar-load-adapter or --load")
    if "val_nll" in a.task_list and not a.val_bin:
        raise SystemExit("val_nll requires --val-bin (or DIFFAR_VAL_BIN)")
    if any(t in GEN_TASKS for t in a.task_list) and not a.eval_dataset_dir:
        raise SystemExit("generation tasks require --eval-dataset-dir (or DIFFAR_EVAL_DATASET_DIR)")
    a.thinking_modes = resolve_thinking_modes(a.thinking_mode)
    for task in a.task_list:
        if task in GEN_TASKS:
            for mode in a.thinking_modes:
                try:
                    resolve_max_new_tokens(task, mode, a.max_new_tokens, a.seq_length)
                except ValueError as exc:
                    raise SystemExit(str(exc)) from exc


# ----------------------------------------------------------------------------- GPU runtime


def _init_distributed():
    import torch

    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29571")
    torch.cuda.set_device(local_rank)
    torch.distributed.init_process_group(backend="nccl", rank=rank, world_size=world)
    return rank, world


def _build_model(a: argparse.Namespace):
    import torch
    from unittest import mock

    sys.path.insert(0, str(PROJECT_ROOT))
    sys.path.insert(0, str(PROJECT_ROOT / "third_party" / "Megatron-LM"))
    from megatron.core import parallel_state, tensor_parallel
    from megatron.core.enums import ModelType
    from megatron.core.num_microbatches_calculator import init_num_microbatches_calculator
    from megatron.training.arguments import core_transformer_config_from_args, parse_args, validate_args
    from megatron.training.checkpointing import load_checkpoint
    from megatron.training.global_vars import set_args

    import megatron_diffar.pretrain_diffar as pre_mod
    from megatron_diffar.hf_qwen3_bridge import load_hf_qwen3_into_diffar, load_v12_adapter_into_diffar
    from megatron_diffar.model import build_diffar_model_from_args

    parallel_state.initialize_model_parallel(1, 1)
    tensor_parallel.model_parallel_cuda_manual_seed(a.seed)

    rank_, alpha_ = a.lora_rank, a.lora_alpha
    acfg = None
    if a.diffar_load_adapter:
        cfg_path = Path(a.diffar_load_adapter) / "adapter_config.json"
        if cfg_path.is_file():
            acfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            rank_ = rank_ or acfg.get("lora_rank") or (acfg.get("model_args") or {}).get("diffar_lora_rank")
            alpha_ = alpha_ or acfg.get("lora_alpha") or (acfg.get("model_args") or {}).get("diffar_lora_alpha")
    rank_ = int(rank_ or 128)
    alpha_ = float(alpha_ or 256.0)
    ckpt_args = _load_ckpt_common_args(a.load, a.ckpt_step) if a.load else None
    resolved_eod = infer_eod_token_id(a.eod_token_id, adapter_cfg=acfg, ckpt_args=ckpt_args)
    preset = "fineweb_only" if resolved_eod == DEFAULT_EOD_FINEWEB else "blend"

    env = {k: v for k, v in os.environ.items() if k not in ("RANK", "NODE_RANK", "TRAIN_ITERS")}
    env.update(
        {
            "DIFFAR_LAUNCHER_DRY_RUN": "1",
            "DATASET_PRESET": preset,
            "DIFFAR_EOD_TOKEN_ID": str(resolved_eod),
            "NNODES": "1",
            "GPUS_PER_NODE": "1",
            "MICRO_BATCH_SIZE": "1",
            "GLOBAL_BATCH_SIZE": "1",
            "SEQ_LEN": str(a.seq_length),
            "LORA_RANK": str(rank_),
            "LORA_ALPHA": str(int(alpha_)) if float(alpha_).is_integer() else str(alpha_),
            "DIFFAR_BLOCK_SIZE": str(a.block_size),
            "HF_QWEN3_PATH": str(a.diffar_init_from_hf),
            "TOKENIZER_MODEL": str(a.tokenizer or a.diffar_init_from_hf),
        }
    )
    launcher = PROJECT_ROOT / "scripts/pretrain/train_diffar_v12_qwen3_4b_e31d5_s16.sh"
    res = subprocess.run(["bash", str(launcher)], env=env, capture_output=True, text=True, check=True)
    lines = [ln for ln in res.stdout.splitlines() if ln and not ln.startswith("=== DRY RUN")]
    with mock.patch.object(sys, "argv", ["eval_v12_suite.py"] + lines):
        args = parse_args(extra_args_provider=pre_mod.add_diffar_args)
    args.rank, args.world_size, args.model_type = 0, 1, ModelType.encoder_or_decoder
    args.diffar_init_from_hf = None  # loaded explicitly below
    args.load = a.load
    args.ckpt_step = a.ckpt_step
    args.no_load_optim = True
    args.no_load_rng = True
    args.finetune = False
    args.use_checkpoint_args = False
    validate_args(args)
    pre_mod._resolve_mask_and_vocab(args)
    set_args(args)
    cfg = core_transformer_config_from_args(args)
    cfg.gradient_accumulation_fusion = False
    model = build_diffar_model_from_args(args, cfg)
    sync_eod_token_id(model, args, resolved_eod)
    args.num_layers = int(args.encoder_num_layers) + int(args.decoder_num_layers)
    info: dict = {"lora_rank": rank_, "lora_alpha": alpha_, "eod_token_id": resolved_eod}
    if a.load:
        init_num_microbatches_calculator(0, None, 1, 1, 1)
        iteration, _ = load_checkpoint([model], None, None, strict=True)
        info["iteration"] = int(iteration)
        sync_eod_token_id(model, args, resolved_eod)
    else:
        load_hf_qwen3_into_diffar(model, a.diffar_init_from_hf)
        info.update(load_v12_adapter_into_diffar(model, a.diffar_load_adapter, args=args))
    model = model.cuda().to(torch.bfloat16).eval()
    return model, args, info


def _reduce_sum(values: list[float]) -> list[float]:
    import torch

    t = torch.tensor(values, dtype=torch.float64, device="cuda")
    torch.distributed.all_reduce(t)
    return t.tolist()


def eval_val_nll(model, args, a, rank: int, world: int) -> dict:
    import numpy as np
    import torch
    import torch.nn.functional as F

    from megatron_diffar.data import shift_right_per_block
    from megatron_diffar.masks import make_causal_clean_encoder_flex_attention_mask, make_decoder_fuse_cs_ar_flex_attention_mask

    S, blk, B = int(args.seq_length), int(args.diffar_block_size), int(a.val_batch_size)
    mask_id, v_valid = int(args.diffar_mask_token_id), int(args.diffar_valid_vocab_size)
    mm = np.memmap(a.val_bin, dtype=np.uint32, mode="r")
    rows = np.array(mm[: a.val_rows * S], dtype=np.int64).reshape(a.val_rows, S)
    my_rows = shard_rows(list(range(a.val_rows)), rank, world)
    dev = torch.device("cuda")
    offs_all = torch.arange(S, device=dev) % blk
    masks: dict = {}

    def _masks(b):
        if b not in masks:
            masks[b] = (
                make_causal_clean_encoder_flex_attention_mask(S, blk, b, device=dev),
                make_decoder_fuse_cs_ar_flex_attention_mask(S, blk, b, device=dev),
            )
        return masks[b]

    out: dict = {}
    for k in a.stride_list:
        nll = clean_nll = kl = tv = 0.0
        n_tok = 0
        off_nll = torch.zeros(blk, dtype=torch.float64, device=dev)
        off_cnt = torch.zeros(blk, dtype=torch.float64, device=dev)
        with_ref = k == a.stride_list[0]
        t0 = time.time()
        with torch.inference_mode():
            for i in range(0, len(my_rows), B):
                idx = my_rows[i : i + B]
                clean = torch.from_numpy(rows[idx]).to(dev)
                b = clean.size(0)
                enc_mask, dec_mask = _masks(b)
                dec_in = shift_right_per_block(clean, blk, mask_id)
                if with_ref:
                    cl_full = model(
                        clean_input_ids=clean, noisy_input_ids=clean, decoder_input_ids=dec_in,
                        encoder_attention_mask=enc_mask, decoder_attention_mask=dec_mask,
                        return_clean_stream_logits=True, prefix_input_ids=clean,
                    )
                    clean_logits = cl_full[:, :-1, :v_valid]
                    clean_nll += float(
                        F.cross_entropy(
                            clean_logits[:, blk - 1 :].float().reshape(-1, v_valid), clean[:, blk:].reshape(-1), reduction="sum"
                        ).item()
                    )
                noisy = clean.clone()
                noisy[:, blk:] = mask_id
                for bstart in range(blk, S, blk):
                    for j0 in range(0, blk, k):
                        score = torch.zeros_like(clean, dtype=torch.bool)
                        score[:, bstart + j0 : bstart + min(j0 + k, blk)] = True
                        logits = model(
                            clean_input_ids=clean, noisy_input_ids=noisy, decoder_input_ids=dec_in,
                            encoder_attention_mask=enc_mask, decoder_attention_mask=dec_mask,
                            prefix_input_ids=clean, lm_labels=None,
                        )
                        log_q = F.log_softmax(logits[score][:, :v_valid].float(), dim=-1)
                        tgt = clean[score]
                        tok_nll = -log_q.gather(1, tgt.unsqueeze(1)).squeeze(1)
                        nll += float(tok_nll.sum().item())
                        o = offs_all.unsqueeze(0).expand_as(score)[score]
                        off_nll.index_add_(0, o, tok_nll.double())
                        off_cnt.index_add_(0, o, torch.ones_like(tok_nll, dtype=torch.float64))
                        if with_ref:
                            log_p = F.log_softmax(clean_logits[score[:, 1:]].float(), dim=-1)
                            p_, q_ = log_p.exp(), log_q.exp()
                            kl += float((p_ * (log_p - log_q)).sum().item())
                            tv += float((0.5 * (q_ - p_).abs()).sum().item())
                        n_tok += int(tgt.numel())
                        noisy = torch.where(score, clean, noisy)
        tot = _reduce_sum([nll, clean_nll, kl, tv, float(n_tok)] + off_nll.tolist() + off_cnt.tolist())
        nll_s, clean_s, kl_s, tv_s, n_s = tot[:5]
        per_off = [tot[5 + j] / max(tot[5 + blk + j], 1.0) for j in range(blk)]
        rec = {"nll": nll_s / n_s, "ppl": math.exp(nll_s / n_s), "scored_tokens": int(n_s), "per_offset_nll": per_off,
               "elapsed_s": round(time.time() - t0, 1)}
        if with_ref:
            rec.update({"clean_ar_nll": clean_s / n_s, "kl_vs_clean": kl_s / n_s, "tv_vs_clean": tv_s / n_s})
        out[f"k{k}"] = rec
        if rank == 0:
            print(f"[val_nll] k={k} nll={rec['nll']:.6f} ({rec['elapsed_s']}s)", flush=True)
    return out


def eval_generation(model, args, a, task: str, tok, rank: int, world: int, *, thinking_mode: str = "no_thinking", file_prefix: str | None = None) -> dict:
    import torch

    from megatron_diffar.generate import generate_diffar

    rows = load_jsonl(Path(a.eval_dataset_dir) / f"{task}.jsonl", a.limit)
    my = shard_rows(list(enumerate(rows)), rank, world)
    eos = a.eos_token_id
    if eos is None:
        im_end = tok.convert_tokens_to_ids("<|im_end|>")
        eos = int(im_end) if isinstance(im_end, int) and im_end >= 0 else int(tok.eos_token_id)
    enable_thinking = thinking_mode == "thinking"
    max_new = resolve_max_new_tokens(task, thinking_mode, a.max_new_tokens, int(args.seq_length))
    blk = int(args.diffar_block_size)
    v_valid = int(args.diffar_valid_vocab_size)
    eod_id = int(getattr(model.diffar_config, "eod_token_id", args.diffar_eod_token_id))
    tok_ns = argparse.Namespace(eod=eos, eos_token_id=eos)
    prefix = file_prefix or task
    out: dict = {}
    for k in a.stride_list:
        gen_args = argparse.Namespace(
            diffar_block_size=blk, diffar_mask_token_id=int(args.diffar_mask_token_id), diffar_eod_token_id=eod_id,
            diffar_attention_backend="flex", diffar_decoder_conditioning=args.diffar_decoder_conditioning,
            diffar_clean_compression="none", diffar_clean_compression_rate=1,
            diffar_valid_vocab_size=v_valid, sample_valid_vocab_size=v_valid,
            sample_max_new_tokens=max_new, sample_temperature=0.0, sample_top_k=1, sample_top_p=1.0,
            sample_stop_on_eos=True, sample_eos_token_id=eos,
            diffar_refresh_mode="block", diffar_refresh_stride=(0 if k >= blk else k),
            use_kv_cache=True, sample_use_kv_cache=True, sample_use_encoder_kv_cache=True,
            sample_use_cuda_graph=bool(a.sample_use_cuda_graph),
            diffar_clean_qformer_use_kv_cache=False, seq_length=int(args.seq_length), seed=a.seed,
            vocab_size=int(args.padded_vocab_size),
        )
        local = []
        gen_tokens = 0
        gen_time = 0.0
        with torch.inference_mode():
            for idx, row in my:
                prompt_text = tok.apply_chat_template(
                    [{"role": "user", "content": row["turns"][0]}], tokenize=False, add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                )
                p_ids = truncate_prompt_ids(
                    tok.encode(prompt_text, add_special_tokens=False), int(args.seq_length), max_new
                )
                p_t = torch.tensor([p_ids], dtype=torch.long, device="cuda")
                torch.cuda.synchronize()
                t0 = time.time()
                out_t = generate_diffar(model, p_t, tok_ns, gen_args)
                torch.cuda.synchronize()
                dt = time.time() - t0
                g_ids = out_t[0, len(p_ids) :].tolist()
                resp = tok.decode(g_ids, skip_special_tokens=True)
                ok, extra = grade_row(task, row, resp)
                gen_tokens += len(g_ids)
                gen_time += dt
                local.append({
                    "idx": idx, "ok": bool(ok), "thinking_mode": thinking_mode,
                    "gen_tokens": len(g_ids), "time_s": round(dt, 3), "response": resp, **extra,
                })
        gathered: list = [None] * world
        torch.distributed.all_gather_object(gathered, local)
        tot = _reduce_sum([float(gen_tokens), gen_time])
        if rank == 0:
            merged = sorted((r for part in gathered for r in part), key=lambda r: r["idx"])
            n = len(merged)
            acc = sum(r["ok"] for r in merged) / max(n, 1)
            rec = {
                "n": n,
                "accuracy": acc,
                "thinking_mode": thinking_mode,
                "avg_gen_tokens": sum(r["gen_tokens"] for r in merged) / max(n, 1),
                "tokens_per_s_per_gpu": tot[0] / max(tot[1], 1e-9),
                "encoder_passes_per_block_nominal": blk / min(k, blk),
                "max_new_tokens": max_new,
            }
            out[f"k{k}"] = rec
            with open(Path(a.out_dir) / f"{prefix}_k{k}.jsonl", "w", encoding="utf-8") as f:
                for r in merged:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"[{prefix}] k={k} acc={acc:.4f} n={n} tok/s/gpu={rec['tokens_per_s_per_gpu']:.1f}", flush=True)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    validate_cli(a)
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    rank, world = _init_distributed()
    t0 = time.time()
    model, args, info = _build_model(a)
    summary: dict = {"model": {"init_from_hf": Path(a.diffar_init_from_hf).name, "adapter": bool(a.diffar_load_adapter),
                               "torch_dist": bool(a.load), "ckpt_step": a.ckpt_step, **{k: v for k, v in info.items() if k != "adapter_path"}},
                     "strides": a.stride_list, "world_size": world, "tasks": {}}
    if "val_nll" in a.task_list:
        summary["tasks"]["val_nll"] = eval_val_nll(model, args, a, rank, world)
    gen_tasks = [t for t in a.task_list if t in GEN_TASKS]
    if gen_tasks:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(a.tokenizer or a.diffar_init_from_hf)
        for task in gen_tasks:
            for mode in a.thinking_modes:
                if a.thinking_mode == "no_thinking":
                    key = task
                else:
                    key = f"{task}_{mode}"
                summary["tasks"][key] = eval_generation(
                    model, args, a, task, tok, rank, world, thinking_mode=mode, file_prefix=key
                )
    summary["elapsed_s"] = round(time.time() - t0, 1)
    if rank == 0:
        (Path(a.out_dir) / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"[eval_v12_suite] wrote {Path(a.out_dir) / 'summary.json'}", flush=True)
    import torch

    torch.distributed.barrier()
    torch.distributed.destroy_process_group()
    return 0


if __name__ == "__main__":
    sys.exit(main())
