#!/usr/bin/env python
"""Pipeline smoke test for the MDLM (no-decoder) sampler.

Loads an MDLM checkpoint with the same MODEL_ARGS used at training time, runs
``generate_mdlm`` over a few sudoku probe prompts and asserts the invariants
the probe evaluation relies on: the prompt region is never rewritten, every
completion position is committed (no mask token survives), outputs are valid
token id sequences, and the forward logits stay finite.  Generation quality is
expected to be near zero for a 30-iteration smoke checkpoint; this script only
verifies the pipeline runs end to end.

Launch like a probe run (single GPU):
  torchrun --nproc_per_node 1 scripts/test_mdlm_sampler.py \
      <MODEL_ARGS> --load <ckpt_dir> --ckpt-step <step> \
      --e2d2-mdlm-no-decoder --decoder-num-layers 0 \
      --test-probe-file out/probe_lm1b/sudoku_puzzles_640.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from megatron.core import parallel_state
from megatron.core.tokenizers.utils.build_tokenizer import build_tokenizer
from megatron.training import get_args, print_rank_0
from megatron.training.initialize import initialize_megatron

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sample_e2d2_megatron as sampler
from eval_probe_megatron import format_sudoku, score_sudoku


def _add_test_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser = sampler._add_sampling_args(parser)
    group = parser.add_argument_group("mdlm sampler smoke test")
    group.add_argument("--probe-architecture", choices=["mdlm"], default="mdlm",
                       help="accepted for parity with eval_probe_megatron.py; must be mdlm")
    group.add_argument("--test-probe-file", required=True, help="JSONL puzzle file")
    group.add_argument("--test-num-samples", type=int, default=4)
    group.add_argument("--test-probe-fewshot", type=int, default=3)
    return parser


def _fix_num_layers_from_checkpoint(args) -> None:
    """Mirror eval_probe_megatron.py: adopt the num_layers saved in common.pt."""
    import torch as _torch

    _iter_dir = Path(args.load) / f"iter_{int(args.ckpt_step):07d}"
    _common = _torch.load(_iter_dir / "common.pt", map_location="cpu", weights_only=False)
    _saved = getattr(_common.get("args"), "num_layers", None)
    if _saved is not None:
        args.num_layers = int(_saved)


def main() -> None:
    initialize_megatron(
        extra_args_provider=_add_test_args,
        args_defaults={"tokenizer_type": "GPT2BPETokenizer"},
    )
    args = get_args()
    if args.probe_architecture != "mdlm":
        raise ValueError("this smoke test only supports --probe-architecture mdlm")
    if args.pipeline_model_parallel_size > 1:
        raise ValueError("the MDLM sampler smoke test expects pipeline model parallel size 1.")
    if args.context_parallel_size > 1:
        raise ValueError("the MDLM sampler smoke test expects context parallel size 1.")
    if parallel_state.get_data_parallel_world_size() > 1:
        raise ValueError("the MDLM sampler smoke test expects data parallel size 1.")
    if args.padded_vocab_size is None:
        raise ValueError("Pass --padded-vocab-size to match the checkpoint embedding shape.")
    if not getattr(args, "e2d2_mdlm_no_decoder", False):
        raise ValueError("pass --e2d2-mdlm-no-decoder (with --decoder-num-layers 0)")

    _fix_num_layers_from_checkpoint(args)
    torch.manual_seed(int(args.seed))
    torch.cuda.manual_seed(int(args.seed))

    tokenizer = build_tokenizer(args)
    model = sampler._build_model()
    device = torch.device("cuda", torch.cuda.current_device())
    mask_token_id = int(args.e2d2_mask_token_id)

    rows = [json.loads(line) for line in Path(args.test_probe_file).open() if line.strip()]
    k = max(0, int(args.test_probe_fewshot))
    header = "\n\n".join(
        format_sudoku(row, with_solution=True, header=(idx == 0)) for idx, row in enumerate(rows[:k])
    )
    if header:
        header += "\n\n"

    failures: list[str] = []
    samples: list[dict] = []
    for row_idx, row in enumerate(rows[k : k + int(args.test_num_samples)]):
        prompt_text = header + format_sudoku(row, with_solution=False) + "\nSolution:"
        prompt_ids = sampler._encode(tokenizer, prompt_text)
        prompt_ids = sampler._strip_leading_bos(tokenizer, prompt_ids)
        if not prompt_ids:
            prompt_ids = [sampler._fallback_prompt_token(tokenizer)]
        prompt = torch.tensor(prompt_ids, dtype=torch.long, device=device).unsqueeze(0)

        outputs = sampler.generate_mdlm(model, prompt, tokenizer, args)
        prompt_len = prompt.size(1)
        expected_len = prompt_len + min(
            int(args.sample_max_new_tokens), int(args.seq_length) - prompt_len
        )
        completion_ids = outputs[0, prompt_len:].tolist()

        checks = {
            "shape": tuple(outputs.shape) == (1, expected_len),
            "prompt_unchanged": bool(torch.equal(outputs[0, :prompt_len], prompt[0])),
            "no_mask_committed": mask_token_id not in completion_ids,
            "ids_in_vocab": bool(
                (outputs >= 0).all() and (outputs < int(args.padded_vocab_size)).all()
            ),
            "decodes": isinstance(sampler._decode(tokenizer, completion_ids), str),
        }
        if not all(checks.values()):
            failures.append(f"row {row_idx}: " + ", ".join(k_ for k_, ok in checks.items() if not ok))

        # One extra forward to confirm the denoising logits stay finite.
        encoder_mask, _ = sampler._build_masks(
            outputs.size(1), 1, args, device, {}
        )
        with torch.no_grad():
            logits = sampler._mdlm_step_logits(model, outputs, encoder_mask, args)
        if not bool(torch.isfinite(logits).all()):
            failures.append(f"row {row_idx}: non-finite logits")
        del logits

        completion = sampler._decode_completion(tokenizer, prompt_text, prompt_ids, outputs[0].tolist())
        scores = score_sudoku(completion, row)
        samples.append({"row": row_idx, "checks": checks, **scores})
        print_rank_0(
            f"[row {row_idx}] checks={'PASS' if all(checks.values()) else 'FAIL'} "
            f"completion={completion!r} scores={scores}"
        )

    if torch.distributed.get_rank() == 0:
        summary = {
            "num_samples": len(samples),
            "cell_accuracy_avg": sum(s["cell_accuracy"] for s in samples) / max(1, len(samples)),
            "exact": sum(s["exact"] for s in samples),
            "failures": failures,
            "status": "PASS" if not failures else "FAIL",
        }
        print_rank_0(f"mdlm sampler smoke test summary: {json.dumps(summary)}")
        if failures:
            raise SystemExit(1)

    torch.distributed.barrier()
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
