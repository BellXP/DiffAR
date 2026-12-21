#!/usr/bin/env python
"""Smoke test of the MDLM sampler (``megatron_diffar.generate.generate_mdlm``).

Self-contained: a fixed list of short prompts is denoised twice (greedy, fixed seed) and the
invariants below are asserted.  It needs an MDLM checkpoint trained with
``scripts/pretrain/train_mdlm_1b.sh`` (the HF release does not ship one):

    torchrun --nproc_per_node 1 scripts/sample/test_mdlm_sampler.py \\
        --load $CKPT --ckpt-step $STEP --padded-vocab-size $V --seq-length 2048 \\
        --decoder-num-layers 0 --diffar-mdlm-no-decoder --diffar-decoder-conditioning self_condition \\
        --diffar-mask-token-id 32000 --diffar-block-size 64 --sample-temperature 0

Checks per prompt: the prompt prefix is preserved, no ``[MASK]`` id is committed, the output
length is prompt + ``--sample-max-new-tokens`` (capped by ``--seq-length``), ids are in vocabulary,
and two greedy runs with the same seed produce identical token ids.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root

from megatron.core import parallel_state  # noqa: E402
from megatron.core.tokenizers.utils.build_tokenizer import build_tokenizer  # noqa: E402
from megatron.training import get_args, print_rank_0  # noqa: E402
from megatron.training.initialize import initialize_megatron  # noqa: E402

import megatron_diffar.generate as sampler  # noqa: E402

PROMPTS = [
    "The capital of France is",
    "Machine learning is a field of study that",
    "In 1969, the first humans landed on",
    "Photosynthesis is the process by which plants",
    "The quick brown fox jumps over the",
    "Water boils at a temperature of",
    "The Pythagorean theorem states that",
    "A binary search algorithm finds an element in",
]


def _add_test_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser = sampler._add_sampling_args(parser)
    group = parser.add_argument_group("mdlm sampler smoke test")
    group.add_argument("--test-num-samples", type=int, default=4, help="Number of embedded prompts to denoise.")
    return parser


def _fix_num_layers_from_checkpoint(args) -> None:
    """Adopt the encoder ``num_layers`` saved in the checkpoint's common.pt."""
    iter_dir = Path(args.load) / f"iter_{int(args.ckpt_step):07d}"
    common = torch.load(iter_dir / "common.pt", map_location="cpu", weights_only=False)
    saved = getattr(common.get("args"), "num_layers", None)
    if saved is not None:
        args.num_layers = int(saved)


def main() -> None:
    initialize_megatron(
        extra_args_provider=_add_test_args,
        args_defaults={"tokenizer_type": "GPT2BPETokenizer"},
    )
    args = get_args()
    if args.pipeline_model_parallel_size > 1:
        raise ValueError("the MDLM sampler smoke test expects pipeline model parallel size 1.")
    if args.context_parallel_size > 1:
        raise ValueError("the MDLM sampler smoke test expects context parallel size 1.")
    if parallel_state.get_data_parallel_world_size() > 1:
        raise ValueError("the MDLM sampler smoke test expects data parallel size 1.")
    if args.padded_vocab_size is None:
        raise ValueError("Pass --padded-vocab-size to match the checkpoint embedding shape.")
    if not getattr(args, "diffar_mdlm_no_decoder", False):
        raise ValueError("pass --diffar-mdlm-no-decoder (with --decoder-num-layers 0)")
    if float(args.sample_temperature) != 0.0:
        raise ValueError("the smoke test is greedy: pass --sample-temperature 0")

    _fix_num_layers_from_checkpoint(args)
    torch.manual_seed(int(args.seed))
    torch.cuda.manual_seed(int(args.seed))

    tokenizer = build_tokenizer(args)
    model = sampler._build_model()
    device = torch.device("cuda", torch.cuda.current_device())
    mask_token_id = int(args.diffar_mask_token_id)

    failures: list[str] = []
    samples: list[dict] = []
    for row_idx, prompt_text in enumerate(PROMPTS[: max(1, int(args.test_num_samples))]):
        prompt_ids = sampler._encode(tokenizer, prompt_text)
        prompt_ids = sampler._strip_leading_bos(tokenizer, prompt_ids)
        if not prompt_ids:
            prompt_ids = [sampler._fallback_prompt_token(tokenizer)]
        prompt = torch.tensor(prompt_ids, dtype=torch.long, device=device).unsqueeze(0)

        outputs = sampler.generate_mdlm(model, prompt, tokenizer, args)
        outputs_again = sampler.generate_mdlm(model, prompt, tokenizer, args)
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
            "greedy_reproducible": bool(torch.equal(outputs, outputs_again)),
            "decodes": isinstance(sampler._decode(tokenizer, completion_ids), str),
        }
        if not all(checks.values()):
            failures.append(f"row {row_idx}: " + ", ".join(k_ for k_, ok in checks.items() if not ok))

        # One extra forward to confirm the denoising logits stay finite.
        encoder_mask, _ = sampler._build_masks(outputs.size(1), 1, args, device, {})
        with torch.no_grad():
            logits = sampler._mdlm_step_logits(model, outputs, encoder_mask, args)
        if not bool(torch.isfinite(logits).all()):
            failures.append(f"row {row_idx}: non-finite logits")
        del logits

        completion = sampler._decode_completion(tokenizer, prompt_text, prompt_ids, outputs[0].tolist())
        samples.append({"row": row_idx, "checks": checks})
        print_rank_0(f"[row {row_idx}] checks={'PASS' if all(checks.values()) else 'FAIL'} completion={completion!r}")

    if torch.distributed.get_rank() == 0:
        summary = {
            "num_samples": len(samples),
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
