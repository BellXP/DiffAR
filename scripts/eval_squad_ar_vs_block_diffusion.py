#!/usr/bin/env python
"""Evaluate AR and block-diffusion generators on SQuAD v1.1.

This script keeps the benchmark pipeline independent from the local Megatron
runtime while exposing narrow wrapper methods that can be replaced with the
project's custom GPT/E2D2 inference code.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import evaluate
import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoModelForMaskedLM, AutoTokenizer


PROMPT_TEMPLATE = "Context: {context}\nQuestion: {question}\nAnswer:"


@dataclass(frozen=True)
class SquadExample:
    """Preprocessed SQuAD example for text-to-text generation."""

    id: str
    prompt: str
    reference: dict[str, Any]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark AR and block-diffusion generators on SQuAD v1.1."
    )
    parser.add_argument(
        "--ar-model",
        required=True,
        help="Hugging Face model name/path for the autoregressive baseline.",
    )
    parser.add_argument(
        "--diffusion-model",
        required=True,
        help="Hugging Face model name/path for the block-diffusion placeholder.",
    )
    parser.add_argument(
        "--diffusion-model-type",
        choices=["causal-lm", "masked-lm"],
        default="causal-lm",
        help="HF model head to use for the placeholder diffusion denoiser.",
    )
    parser.add_argument(
        "--max-examples",
        type=int,
        default=500,
        help="Number of validation examples to evaluate. Use <=0 for the full split.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=30)
    parser.add_argument(
        "--diffusion-steps",
        type=int,
        default=16,
        help="Number of placeholder reverse-diffusion denoising steps.",
    )
    parser.add_argument(
        "--max-input-tokens",
        type=int,
        default=1024,
        help="Maximum prompt tokens kept before answer generation.",
    )
    parser.add_argument(
        "--torch-dtype",
        choices=["auto", "float32", "float16", "bfloat16"],
        default="auto",
        help="Model dtype. 'auto' uses fp16 on CUDA and fp32 on CPU.",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Torch device, e.g. cuda, cuda:0, or cpu.",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Optional path for predictions and aggregate metrics.",
    )
    return parser.parse_args()


def resolve_dtype(dtype_name: str, device: torch.device) -> torch.dtype:
    if dtype_name == "float32":
        return torch.float32
    if dtype_name == "float16":
        return torch.float16
    if dtype_name == "bfloat16":
        return torch.bfloat16
    return torch.float16 if device.type == "cuda" else torch.float32


def preprocess_example(example: dict[str, Any]) -> SquadExample:
    prompt = PROMPT_TEMPLATE.format(
        context=example["context"],
        question=example["question"],
    )
    answers = example["answers"]
    reference = {
        "id": str(example["id"]),
        "answers": {
            "answer_start": [int(start) for start in answers["answer_start"]],
            "text": [str(text) for text in answers["text"]],
        },
    }
    return SquadExample(id=str(example["id"]), prompt=prompt, reference=reference)


def clean_generated_answer(text: str) -> str:
    """Strip whitespace and keep only the first generated line."""
    return text.strip().split("\n", maxsplit=1)[0].strip()


def ensure_padding_token(tokenizer) -> None:
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token


def load_tokenizer(model_name_or_path: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=True)
    tokenizer.truncation_side = "left"
    ensure_padding_token(tokenizer)
    return tokenizer


def load_hf_model(
    model_name_or_path: str,
    *,
    model_type: str,
    device: torch.device,
    dtype: torch.dtype,
):
    model_cls = AutoModelForMaskedLM if model_type == "masked-lm" else AutoModelForCausalLM
    model = model_cls.from_pretrained(model_name_or_path, torch_dtype=dtype)
    model.to(device)
    model.eval()
    return model


class ARGenerator:
    """Autoregressive text-to-text generation wrapper."""

    def __init__(
        self,
        model,
        tokenizer,
        *,
        device: torch.device,
        max_input_tokens: int,
        max_new_tokens: int,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.max_input_tokens = max_input_tokens
        self.max_new_tokens = max_new_tokens

    @torch.inference_mode()
    def generate_ar_answer(self, prompt: str) -> str:
        encoded = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_input_tokens,
        ).to(self.device)

        output_ids = self.model.generate(
            **encoded,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        prompt_len = encoded["input_ids"].shape[1]
        answer_ids = output_ids[0, prompt_len:]
        answer = self.tokenizer.decode(answer_ids, skip_special_tokens=True)
        return clean_generated_answer(answer)


class BlockDiffusionGenerator:
    """Placeholder block-diffusion generation wrapper.

    Replace ``denoise_step`` with the custom E2D2 reverse-diffusion call. The
    expected contract is intentionally small: prompt tokens are clamped in
    ``input_ids[:, :prompt_len]`` and only the appended answer block may change.
    """

    def __init__(
        self,
        model,
        tokenizer,
        *,
        device: torch.device,
        max_input_tokens: int,
        answer_block_tokens: int,
        diffusion_steps: int,
        model_type: str,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.max_input_tokens = max_input_tokens
        self.answer_block_tokens = answer_block_tokens
        self.diffusion_steps = max(1, diffusion_steps)
        self.model_type = model_type
        self.noise_token_id = self._resolve_noise_token_id()

    def _resolve_noise_token_id(self) -> int:
        for token_id in (
            self.tokenizer.mask_token_id,
            self.tokenizer.eos_token_id,
            self.tokenizer.pad_token_id,
            self.tokenizer.unk_token_id,
        ):
            if token_id is not None:
                return int(token_id)
        raise ValueError("Tokenizer needs a mask/eos/pad/unk token for placeholder noise.")

    @torch.inference_mode()
    def denoise_step(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        *,
        prompt_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict replacement tokens and confidence for the answer block.

        This default implementation uses a HF logits head as a stand-in for a
        real block-diffusion denoiser. Swap this method with E2D2 model code
        such as the block-level logic in ``scripts/sample_e2d2_megatron.py``.
        """
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        if self.model_type == "causal-lm":
            start = max(prompt_len - 1, 0)
            end = start + self.answer_block_tokens
        else:
            start = prompt_len
            end = prompt_len + self.answer_block_tokens
        block_logits = outputs.logits[:, start:end, :]
        block_logits = block_logits.float()
        if 0 <= self.noise_token_id < block_logits.shape[-1]:
            block_logits[:, :, self.noise_token_id] = float("-inf")
        probs = torch.softmax(block_logits, dim=-1)
        confidence, tokens = probs.max(dim=-1)
        return tokens, confidence

    @torch.inference_mode()
    def generate_diffusion_answer(self, prompt: str) -> str:
        prompt_ids = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_input_tokens,
        )["input_ids"].to(self.device)
        prompt_len = prompt_ids.shape[1]

        answer_block = torch.full(
            (1, self.answer_block_tokens),
            fill_value=self.noise_token_id,
            dtype=torch.long,
            device=self.device,
        )
        input_ids = torch.cat([prompt_ids, answer_block], dim=1)
        attention_mask = torch.ones_like(input_ids)

        active = torch.ones((1, self.answer_block_tokens), dtype=torch.bool, device=self.device)
        for step_idx in range(self.diffusion_steps):
            if not active.any():
                break
            proposed_tokens, confidence = self.denoise_step(
                input_ids,
                attention_mask,
                prompt_len=prompt_len,
            )
            confidence = confidence.masked_fill(~active, float("-inf"))
            remaining_steps = self.diffusion_steps - step_idx

            active_positions = active[0].nonzero(as_tuple=False).flatten()
            fill_count = max(1, (active_positions.numel() + remaining_steps - 1) // remaining_steps)
            chosen_rel = torch.topk(
                confidence[0, active_positions],
                k=min(fill_count, active_positions.numel()),
            ).indices
            chosen_positions = active_positions[chosen_rel]

            answer_positions = prompt_len + chosen_positions
            input_ids[0, answer_positions] = proposed_tokens[0, chosen_positions]
            active[0, chosen_positions] = False

        answer_ids = input_ids[0, prompt_len : prompt_len + self.answer_block_tokens]
        answer = self.tokenizer.decode(answer_ids, skip_special_tokens=True)
        return clean_generated_answer(answer)


def evaluate_generators(
    examples: list[SquadExample],
    *,
    ar_generator: ARGenerator,
    diffusion_generator: BlockDiffusionGenerator,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    ar_predictions: list[dict[str, str]] = []
    diffusion_predictions: list[dict[str, str]] = []

    for example in tqdm(examples, desc="Evaluating SQuAD"):
        ar_predictions.append(
            {
                "id": example.id,
                "prediction_text": ar_generator.generate_ar_answer(example.prompt),
            }
        )
        diffusion_predictions.append(
            {
                "id": example.id,
                "prediction_text": diffusion_generator.generate_diffusion_answer(example.prompt),
            }
        )

    return ar_predictions, diffusion_predictions


def write_outputs(
    path: str,
    *,
    ar_predictions: list[dict[str, str]],
    diffusion_predictions: list[dict[str, str]],
    references: list[dict[str, Any]],
    ar_metrics: dict[str, float],
    diffusion_metrics: dict[str, float],
) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metrics": {
            "ar": ar_metrics,
            "block_diffusion": diffusion_metrics,
        },
        "predictions": {
            "ar": ar_predictions,
            "block_diffusion": diffusion_predictions,
        },
        "references": references,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    dtype = resolve_dtype(args.torch_dtype, device)

    dataset = load_dataset("squad", split="validation")
    if args.max_examples > 0:
        dataset = dataset.select(range(min(args.max_examples, len(dataset))))
    examples = [preprocess_example(example) for example in dataset]
    references = [example.reference for example in examples]

    ar_tokenizer = load_tokenizer(args.ar_model)
    diffusion_tokenizer = load_tokenizer(args.diffusion_model)
    ar_model = load_hf_model(args.ar_model, model_type="causal-lm", device=device, dtype=dtype)
    diffusion_model = load_hf_model(
        args.diffusion_model,
        model_type=args.diffusion_model_type,
        device=device,
        dtype=dtype,
    )

    ar_generator = ARGenerator(
        ar_model,
        ar_tokenizer,
        device=device,
        max_input_tokens=args.max_input_tokens,
        max_new_tokens=args.max_new_tokens,
    )
    diffusion_generator = BlockDiffusionGenerator(
        diffusion_model,
        diffusion_tokenizer,
        device=device,
        max_input_tokens=args.max_input_tokens,
        answer_block_tokens=args.max_new_tokens,
        diffusion_steps=args.diffusion_steps,
        model_type=args.diffusion_model_type,
    )

    ar_predictions, diffusion_predictions = evaluate_generators(
        examples,
        ar_generator=ar_generator,
        diffusion_generator=diffusion_generator,
    )

    squad_metric = evaluate.load("squad")
    ar_metrics = squad_metric.compute(predictions=ar_predictions, references=references)
    diffusion_metrics = squad_metric.compute(
        predictions=diffusion_predictions,
        references=references,
    )

    print("\nSQuAD v1.1 results")
    print(f"AR baseline:        EM={ar_metrics['exact_match']:.2f} F1={ar_metrics['f1']:.2f}")
    print(
        "Block diffusion:    "
        f"EM={diffusion_metrics['exact_match']:.2f} F1={diffusion_metrics['f1']:.2f}"
    )

    if args.output_json:
        write_outputs(
            args.output_json,
            ar_predictions=ar_predictions,
            diffusion_predictions=diffusion_predictions,
            references=references,
            ar_metrics=ar_metrics,
            diffusion_metrics=diffusion_metrics,
        )


if __name__ == "__main__":
    main()
