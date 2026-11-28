#!/usr/bin/env python
"""Few-shot constraint-probe generation (Sudoku / logic-grid zebra) for Megatron
GPT and E2D2 checkpoints.  Mirrors scripts/eval_squad_*_megatron.py: same model
loading, same greedy sampling entry points, different prompts and scoring.

Launch with the same MODEL_ARGS used for the lm-eval runs (see
scripts/run_probe_1b_*.sh); select the family with --probe-architecture.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm

from megatron.core import parallel_state
from megatron.core.tokenizers.utils.build_tokenizer import build_tokenizer
from megatron.training import get_args, print_rank_0
from megatron.training.initialize import initialize_megatron

ARCH: str | None = None
SAMPLER = None  # sample_gpt_megatron or sample_e2d2_megatron, chosen before Megatron init


def _pick_architecture() -> str:
    argv = sys.argv[1:]
    for i, token in enumerate(argv):
        if token == "--probe-architecture" and i + 1 < len(argv):
            return argv[i + 1]
        if token.startswith("--probe-architecture="):
            return token.split("=", 1)[1]
    raise ValueError("pass --probe-architecture {gpt,e2d2,mdlm}")


def _add_probe_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    assert SAMPLER is not None
    parser = SAMPLER._add_sampling_args(parser)
    group = parser.add_argument_group("constraint probes")
    group.add_argument("--probe-architecture", choices=["gpt", "e2d2", "mdlm"], required=True)
    group.add_argument("--probe-task", choices=["sudoku", "zebra", "chem_balance", "dna_design"], required=True)
    group.add_argument("--probe-file", required=True, help="JSONL puzzle file")
    group.add_argument("--probe-max-examples", type=int, default=512,
                       help="targets after the few-shot slice (0 = all remaining)")
    group.add_argument("--probe-fewshot", type=int, default=3)
    group.add_argument("--probe-output-path", required=True)
    return parser


def _board(text: str) -> str:
    return re.sub(r"\D", "", text)


def _is_valid_sudoku(board: str) -> bool:
    if len(board) != 81 or any(ch not in "123456789" for ch in board):
        return False
    units = []
    for i in range(9):
        units.append(board[i * 9:(i + 1) * 9])
        units.append(board[i::9])
    for br in range(3):
        for bc in range(3):
            units.append("".join(
                board[(br * 3 + dr) * 9 + bc * 3 + dc] for dr in range(3) for dc in range(3)
            ))
    return all(sorted(unit) == list("123456789") for unit in units)


def _cut_eos(completion: str) -> str:
    return completion.split("</s>")[0]


def score_sudoku(completion: str, row: dict[str, Any]) -> dict[str, Any]:
    completion = _cut_eos(completion)
    solution = row["solution"]
    board = _board(completion)[:81]
    cell_correct = sum(1 for a, b in zip(board, solution) if a == b)
    return {
        "exact": board == solution,
        "cell_accuracy": cell_correct / 81.0,
        "complete_81": len(board) == 81,
        "valid_sudoku": _is_valid_sudoku(board) if len(board) == 81 else False,
    }


def score_zebra(completion: str, row: dict[str, Any]) -> dict[str, Any]:
    completion = _cut_eos(completion)
    pairs = re.findall(r"([A-Z][a-z]+)\s+owns the ([a-z]+)", completion)
    predicted = dict(pairs)
    gold = dict(row["solution_pairs"])
    correct = sum(1 for n, p in gold.items() if predicted.get(n) == p)
    exact = correct == len(gold) and len(predicted) == len(gold)
    return {
        "exact": exact,
        "friend_accuracy": correct / len(gold),
        "parsed_any": bool(predicted),
        "n_pairs": len(predicted),
    }


def format_sudoku(row: dict[str, Any], *, with_solution: bool, header: bool = False) -> str:
    puzzle = row["puzzle"]
    solution = row["solution"]
    lines = []
    if header:
        lines.append("Complete the Sudoku solution. Rows shown as 9 digits; 0 is an empty cell.")
    lines.append("Puzzle:")
    lines.append("/".join(puzzle[i:i + 9] for i in range(0, 81, 9)))
    if with_solution:
        lines.append("Solution:")
        lines.append("/".join(solution[i:i + 9] for i in range(0, 81, 9)))
    return "\n".join(lines)


def format_zebra(row: dict[str, Any], *, with_solution: bool) -> str:
    from gen_zebra_puzzles import format_puzzle

    return format_puzzle(row, include_solution=with_solution)


def main() -> None:
    global ARCH, SAMPLER
    ARCH = _pick_architecture()
    scripts_dir = Path(__file__).resolve().parent
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    if ARCH in {"e2d2", "mdlm"}:
        import sample_e2d2_megatron as SAMPLER

        generate = SAMPLER.generate_mdlm if ARCH == "mdlm" else SAMPLER.generate_e2d2
    else:
        import sample_gpt_megatron as SAMPLER

        generate = SAMPLER.generate_gpt

    initialize_megatron(
        extra_args_provider=_add_probe_args,
        args_defaults={"tokenizer_type": "GPT2BPETokenizer"},
    )
    args = get_args()
    if args.pipeline_model_parallel_size > 1:
        raise ValueError("probe evaluation expects pipeline model parallel size 1.")
    if args.context_parallel_size > 1:
        raise ValueError("probe evaluation expects context parallel size 1.")
    if parallel_state.get_data_parallel_world_size() > 1:
        raise ValueError("probe evaluation expects data parallel size 1.")
    if args.padded_vocab_size is None:
        raise ValueError("Pass --padded-vocab-size to match the checkpoint embedding shape.")

    if ARCH in {"e2d2", "mdlm"}:
        # pretrain_e2d2_ar.py stores num_layers = encoder + decoder in checkpoint
        # metadata; mirror that so Megatron's check_checkpoint_args passes.
        # Older checkpoints (e.g. the Jun-9 base iter_47684) store num_layers = 9
        # (encoder only), so read the value actually saved instead of assuming.
        # MDLM checkpoints (encoder-only model) follow the same rule.
        import torch as _torch

        _iter_dir = Path(args.load) / f"iter_{int(args.ckpt_step):07d}"
        _common = _torch.load(_iter_dir / "common.pt", map_location="cpu", weights_only=False)
        _saved = getattr(_common.get("args"), "num_layers", None)
        args.num_layers = int(_saved) if _saved is not None \
            else args.encoder_num_layers + args.decoder_num_layers

    torch.manual_seed(int(args.seed))
    torch.cuda.manual_seed(int(args.seed))

    tokenizer = build_tokenizer(args)
    model = SAMPLER._build_model()
    device = torch.device("cuda", torch.cuda.current_device())

    rows = [json.loads(line) for line in Path(args.probe_file).open() if line.strip()]
    k = max(0, int(args.probe_fewshot))
    fewshot_rows = rows[:k]
    remaining = rows[k:]
    n_targets = len(remaining) if args.probe_max_examples in (0, None) \
        else min(int(args.probe_max_examples), len(remaining))
    targets = remaining[:n_targets]

    if args.probe_task == "sudoku":
        fmt = lambda row, with_solution: format_sudoku(
            row, with_solution=with_solution, header=(row is fewshot_rows[0])
        )
        scorer = score_sudoku
    elif args.probe_task == "chem_balance":
        import probe_chem_balance as _m

        fmt = lambda row, with_solution: _m.format_doc(
            row, with_solution=with_solution, header=(row is fewshot_rows[0])
        )
        scorer = _m.score
    elif args.probe_task == "dna_design":
        import probe_dna_design as _m

        fmt = lambda row, with_solution: _m.format_doc(
            row, with_solution=with_solution, header=(row is fewshot_rows[0])
        )
        scorer = _m.score
    else:
        fmt, scorer = format_zebra, score_zebra

    header = "\n\n".join(fmt(r, with_solution=True) for r in fewshot_rows)
    if header:
        header += "\n\n"

    samples: list[dict[str, Any]] = []
    iterator = tqdm(targets, desc=f"probe {ARCH}/{args.probe_task}",
                    disable=torch.distributed.get_rank() != 0)
    for row in iterator:
        target_text = fmt(row, with_solution=False)
        prompt_text = header + target_text + "\nSolution:"
        prompt_ids = SAMPLER._encode(tokenizer, prompt_text)
        if not getattr(args, "sample_keep_leading_bos", False):
            prompt_ids = SAMPLER._strip_leading_bos(tokenizer, prompt_ids)
        if not prompt_ids:
            prompt_ids = [SAMPLER._fallback_prompt_token(tokenizer)]
        prompt = torch.tensor(prompt_ids, dtype=torch.long, device=device).unsqueeze(0)
        outputs = generate(model, prompt, tokenizer, args)
        if torch.distributed.get_rank() == 0:
            full_ids = outputs[0].tolist()
            completion = SAMPLER._decode_completion(tokenizer, prompt_text, prompt_ids, full_ids)
            first_line = completion.split("\n", 1)[0].strip()
            scores = scorer(completion, row)
            samples.append({
                "target": target_text,
                "completion": completion,
                "first_line": first_line,
                **scores,
            })

    if torch.distributed.get_rank() == 0:
        count = max(1, len(samples))
        metrics = {
            "num_examples": len(samples),
            "architecture": ARCH,
            "probe_task": args.probe_task,
            "fewshot": k,
            "max_new_tokens": int(getattr(args, "sample_max_new_tokens", 0)),
            "temperature": float(getattr(args, "sample_temperature", 0.0)),
        }
        if args.probe_task == "sudoku":
            metrics.update({
                "exact": 100.0 * sum(s["exact"] for s in samples) / count,
                "cell_accuracy": 100.0 * sum(s["cell_accuracy"] for s in samples) / count,
                "complete_81_rate": 100.0 * sum(s["complete_81"] for s in samples) / count,
                "valid_sudoku_rate": 100.0 * sum(s["valid_sudoku"] for s in samples) / count,
            })
        elif args.probe_task == "zebra":
            metrics.update({
                "exact": 100.0 * sum(s["exact"] for s in samples) / count,
                "friend_accuracy": 100.0 * sum(s["friend_accuracy"] for s in samples) / count,
                "parsed_any_rate": 100.0 * sum(s["parsed_any"] for s in samples) / count,
            })
        else:
            metrics.update({
                "exact": 100.0 * sum(s["exact"] for s in samples) / count,
                "constraint_rate": 100.0 * sum(s["constraint_rate"] for s in samples) / count,
                "parsed_any_rate": 100.0 * sum(s["parsed_ok"] for s in samples) / count,
            })
        payload = {"metrics": metrics, "config": {
            "probe_file": args.probe_file,
            "fewshot_rows": k,
            "decoder_conditioning": getattr(args, "e2d2_decoder_conditioning", None),
            "encoder_refresh": getattr(args, "e2d2_encoder_refresh", None),
            "diff_block_size": getattr(args, "e2d2_diff_block_size", None),
        }, "samples": samples}
        out = Path(args.probe_output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print_rank_0(f"probe metrics: {json.dumps({k_: v for k_, v in metrics.items() if isinstance(v, (int, float))})}")
        print_rank_0(f"Wrote probe results to {out}")

    torch.distributed.barrier()
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
