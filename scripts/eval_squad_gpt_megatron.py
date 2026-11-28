#!/usr/bin/env python
"""Evaluate a local Megatron GPT checkpoint on SQuAD v1.1 generation."""

from __future__ import annotations

import argparse
import json
import re
import string
from pathlib import Path
from typing import Any

import evaluate
import torch
from datasets import load_dataset
from tqdm import tqdm

from megatron.core import parallel_state
from megatron.core.tokenizers.utils.build_tokenizer import build_tokenizer
from megatron.training import get_args, print_rank_0
from megatron.training.initialize import initialize_megatron

from sample_gpt_megatron import (
    _add_sampling_args,
    _build_causal_attention_mask,
    _decode,
    _decode_completion,
    _encode,
    _fallback_prompt_token,
    _infer_valid_vocab_size,
    _sample_token_synced,
    _strip_leading_bos,
    _build_model,
    generate_gpt,
)


PROMPT_TEMPLATE = "Context: {context}\nQuestion: {question}\nAnswer:"
LEADING_SPAN_PREFIXES = {"a", "an", "the", "at", "in", "on", "by", "to", "from", "of", "for"}


def _add_squad_eval_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser = _add_sampling_args(parser)
    group = parser.add_argument_group("SQuAD evaluation")
    group.add_argument("--squad-max-examples", type=int, default=16)
    group.add_argument("--squad-output-path", type=str, required=True)
    group.add_argument(
        "--squad-truncate-at-newline",
        action="store_true",
        help="Keep only the first generated line before scoring.",
    )
    group.add_argument(
        "--squad-extractive-postprocess",
        action="store_true",
        help="Replace generated answers with the longest generated token span found in the context.",
    )
    group.add_argument(
        "--squad-stop-at-newline",
        action="store_true",
        help="Stop generation as soon as the decoded completion contains a newline.",
    )
    return parser


def _clean_answer(text: str, *, truncate_at_newline: bool) -> str:
    text = text.strip()
    if truncate_at_newline:
        text = text.split("\n", maxsplit=1)[0].strip()
    return text


def _token_spans(text: str) -> list[tuple[str, int, int]]:
    return [(match.group(0), match.start(), match.end()) for match in re.finditer(r"\S+", text)]


def _normalize_span(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def _strip_contextual_prefixes(text: str, context: str) -> str:
    normalized_context = _normalize_span(context)
    current = text.strip()
    while True:
        match = re.match(r"^(\S+)\s+(.+)$", current)
        if match is None:
            return current
        first_token = match.group(1).strip(string.punctuation).lower()
        candidate = match.group(2).strip()
        if first_token not in LEADING_SPAN_PREFIXES:
            return current
        if _normalize_span(candidate) not in normalized_context:
            return current
        current = candidate


def _extractive_postprocess(answer: str, context: str) -> str:
    """Trim a generated sentence toward a span copied from the SQuAD context."""
    answer_tokens = _token_spans(answer)
    if not answer_tokens:
        return answer

    normalized_context = _normalize_span(context)
    best_text = answer
    best_len = 0
    best_chars = 0
    for start_idx in range(len(answer_tokens)):
        for end_idx in range(start_idx + 1, len(answer_tokens) + 1):
            start = answer_tokens[start_idx][1]
            end = answer_tokens[end_idx - 1][2]
            candidate = answer[start:end].strip()
            normalized_candidate = _normalize_span(candidate)
            if not normalized_candidate or normalized_candidate not in normalized_context:
                continue
            token_len = end_idx - start_idx
            char_len = len(candidate)
            if (token_len, char_len) > (best_len, best_chars):
                best_text = candidate
                best_len = token_len
                best_chars = char_len

    return _strip_contextual_prefixes(best_text, context)


def _normalize_for_contains(text: str) -> str:
    text = text.lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def _contains_reference_answer(prediction_text: str, reference: dict[str, Any]) -> bool:
    normalized_prediction = _normalize_for_contains(prediction_text)
    if not normalized_prediction:
        return False
    for answer in reference["answers"]["text"]:
        normalized_answer = _normalize_for_contains(answer)
        if normalized_answer and normalized_answer in normalized_prediction:
            return True
    return False


def _build_prompt(example: dict[str, Any]) -> str:
    return PROMPT_TEMPLATE.format(context=example["context"], question=example["question"])


def _build_reference(example: dict[str, Any]) -> dict[str, Any]:
    answers = example["answers"]
    return {
        "id": str(example["id"]),
        "answers": {
            "answer_start": [int(start) for start in answers["answer_start"]],
            "text": [str(text) for text in answers["text"]],
        },
    }


def _write_output(path: str, payload: dict[str, Any]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


@torch.inference_mode()
def _generate_gpt_until_newline(model, prompt: torch.Tensor, tokenizer, args) -> torch.Tensor:
    max_new_tokens = int(args.sample_max_new_tokens)
    if max_new_tokens <= 0:
        return prompt

    seq_length = int(args.seq_length)
    device = prompt.device
    generator = torch.Generator(device=device)
    generator.manual_seed(int(args.seed))

    out = prompt
    valid_vocab_size = None
    mask_cache: dict[int, torch.Tensor] = {}
    prompt_len = prompt.size(1)

    for _ in range(max_new_tokens):
        input_tokens = out[:, -seq_length:].contiguous()
        input_len = input_tokens.size(1)
        position_ids = torch.arange(input_len, dtype=torch.long, device=device).unsqueeze(0)
        position_ids = position_ids.expand_as(input_tokens)
        attention_mask = mask_cache.get(input_len)
        if attention_mask is None:
            attention_mask = _build_causal_attention_mask(input_len, device)
            mask_cache[input_len] = attention_mask

        logits = model(
            input_tokens,
            position_ids,
            attention_mask,
            labels=None,
            runtime_gather_output=True,
        )
        step_logits = logits[:, -1, :]
        if valid_vocab_size is None:
            valid_vocab_size = _infer_valid_vocab_size(args, tokenizer, step_logits.size(-1))
        token = _sample_token_synced(step_logits, generator, args, valid_vocab_size)
        out = torch.cat([out, token], dim=1)

        completion = _decode(tokenizer, out[0, prompt_len:].tolist())
        if "\n" in completion:
            break

    return out


def main() -> None:
    initialize_megatron(
        extra_args_provider=_add_squad_eval_args,
        args_defaults={"tokenizer_type": "GPT2BPETokenizer"},
    )
    args = get_args()
    if args.pipeline_model_parallel_size > 1:
        raise ValueError("SQuAD GPT evaluation expects pipeline model parallel size 1.")
    if args.context_parallel_size > 1:
        raise ValueError("SQuAD GPT evaluation expects context parallel size 1.")
    if parallel_state.get_data_parallel_world_size() > 1:
        raise ValueError("SQuAD GPT evaluation expects data parallel size 1.")
    if args.padded_vocab_size is None:
        raise ValueError("Pass --padded-vocab-size to match the checkpoint embedding shape.")

    torch.manual_seed(int(args.seed))
    torch.cuda.manual_seed(int(args.seed))

    tokenizer = build_tokenizer(args)
    model = _build_model()
    device = torch.device("cuda", torch.cuda.current_device())

    dataset = load_dataset("squad", split="validation")
    if args.squad_max_examples > 0:
        dataset = dataset.select(range(min(int(args.squad_max_examples), len(dataset))))

    predictions: list[dict[str, str]] = []
    references: list[dict[str, Any]] = []
    samples: list[dict[str, Any]] = []

    iterator = tqdm(
        dataset,
        desc="Evaluating SQuAD AR",
        disable=torch.distributed.get_rank() != 0,
    )
    for example in iterator:
        prompt_text = _build_prompt(example)
        prompt_ids = _encode(tokenizer, prompt_text)
        if not args.sample_keep_leading_bos:
            prompt_ids = _strip_leading_bos(tokenizer, prompt_ids)
        if not prompt_ids:
            prompt_ids = [_fallback_prompt_token(tokenizer)]

        prompt = torch.tensor(prompt_ids, dtype=torch.long, device=device).unsqueeze(0)
        if args.squad_stop_at_newline:
            outputs = _generate_gpt_until_newline(model, prompt, tokenizer, args)
        else:
            outputs = generate_gpt(model, prompt, tokenizer, args)

        if torch.distributed.get_rank() == 0:
            full_ids = outputs[0].tolist()
            raw_completion = _decode_completion(tokenizer, prompt_text, prompt_ids, full_ids)
            newline_completion = _clean_answer(raw_completion, truncate_at_newline=True)
            prediction_text = _clean_answer(
                raw_completion,
                truncate_at_newline=bool(args.squad_truncate_at_newline),
            )
            reference = _build_reference(example)
            if args.squad_extractive_postprocess:
                prediction_text = _extractive_postprocess(prediction_text, example["context"])
            prediction = {"id": str(example["id"]), "prediction_text": prediction_text}
            contains_reference = _contains_reference_answer(newline_completion, reference)
            predictions.append(prediction)
            references.append(reference)
            samples.append(
                {
                    "id": str(example["id"]),
                    "prompt": prompt_text,
                    "prediction": prediction_text,
                    "newline_completion": newline_completion,
                    "raw_completion": raw_completion,
                    "answers": reference["answers"]["text"],
                    "contains_reference_answer": contains_reference,
                }
            )

    if torch.distributed.get_rank() == 0:
        squad_metric = evaluate.load("squad")
        metrics = squad_metric.compute(predictions=predictions, references=references)
        contains_reference_count = sum(
            1 for sample in samples if sample["contains_reference_answer"]
        )
        diagnostic_metrics = {
            "contains_reference_source": "newline_completion",
            "contains_reference_answer": 100.0 * contains_reference_count / max(1, len(samples)),
            "contains_reference_count": contains_reference_count,
        }
        payload = {
            "metrics": metrics,
            "diagnostic_metrics": diagnostic_metrics,
            "num_examples": len(predictions),
            "predictions": predictions,
            "references": references,
            "samples": samples,
        }
        _write_output(args.squad_output_path, payload)
        print_rank_0(
            "SQuAD AR results: "
            f"EM={metrics['exact_match']:.2f}, F1={metrics['f1']:.2f}, "
            f"contains_ref={diagnostic_metrics['contains_reference_answer']:.2f}, "
            f"examples={len(predictions)}"
        )
        print_rank_0(f"Wrote SQuAD predictions to {args.squad_output_path}")

    torch.distributed.barrier()
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
