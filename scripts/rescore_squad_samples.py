#!/usr/bin/env python
"""Re-score saved SQuAD generation samples with optional post-processing."""

from __future__ import annotations

import argparse
import json
import re
import string
from pathlib import Path
from typing import Any

import evaluate


LEADING_SPAN_PREFIXES = {"a", "an", "the", "at", "in", "on", "by", "to", "from", "of", "for"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Re-score saved SQuAD sample JSON.")
    parser.add_argument("--input-json", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--truncate-at-newline", action="store_true")
    parser.add_argument("--extractive-postprocess", action="store_true")
    return parser.parse_args()


def clean_answer(text: str, *, truncate_at_newline: bool) -> str:
    text = text.strip()
    if truncate_at_newline:
        text = text.split("\n", maxsplit=1)[0].strip()
    return text


def extract_context(prompt: str) -> str:
    prefix = "Context: "
    question_marker = "\nQuestion:"
    if prompt.startswith(prefix) and question_marker in prompt:
        return prompt[len(prefix) : prompt.index(question_marker)]
    return prompt


def token_spans(text: str) -> list[tuple[str, int, int]]:
    return [(match.group(0), match.start(), match.end()) for match in re.finditer(r"\S+", text)]


def normalize_span(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def strip_contextual_prefixes(text: str, context: str) -> str:
    normalized_context = normalize_span(context)
    current = text.strip()
    while True:
        match = re.match(r"^(\S+)\s+(.+)$", current)
        if match is None:
            return current
        first_token = match.group(1).strip(string.punctuation).lower()
        candidate = match.group(2).strip()
        if first_token not in LEADING_SPAN_PREFIXES:
            return current
        if normalize_span(candidate) not in normalized_context:
            return current
        current = candidate


def extractive_postprocess(answer: str, context: str) -> str:
    answer_tokens = token_spans(answer)
    if not answer_tokens:
        return answer

    normalized_context = normalize_span(context)
    best_text = answer
    best_len = 0
    best_chars = 0
    for start_idx in range(len(answer_tokens)):
        for end_idx in range(start_idx + 1, len(answer_tokens) + 1):
            start = answer_tokens[start_idx][1]
            end = answer_tokens[end_idx - 1][2]
            candidate = answer[start:end].strip()
            normalized_candidate = normalize_span(candidate)
            if not normalized_candidate or normalized_candidate not in normalized_context:
                continue
            token_len = end_idx - start_idx
            char_len = len(candidate)
            if (token_len, char_len) > (best_len, best_chars):
                best_text = candidate
                best_len = token_len
                best_chars = char_len

    return strip_contextual_prefixes(best_text, context)


def normalize_for_contains(text: str) -> str:
    text = text.lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def contains_reference_answer(prediction_text: str, reference: dict[str, Any]) -> bool:
    normalized_prediction = normalize_for_contains(prediction_text)
    if not normalized_prediction:
        return False
    for answer in reference["answers"]["text"]:
        normalized_answer = normalize_for_contains(answer)
        if normalized_answer and normalized_answer in normalized_prediction:
            return True
    return False


def reference_from_sample(sample: dict[str, Any], fallback_reference: dict[str, Any]) -> dict[str, Any]:
    if fallback_reference:
        return fallback_reference
    answers = [str(answer) for answer in sample["answers"]]
    return {
        "id": str(sample["id"]),
        "answers": {
            "answer_start": [0 for _ in answers],
            "text": answers,
        },
    }


def main() -> None:
    args = parse_args()
    payload = json.loads(Path(args.input_json).read_text(encoding="utf-8"))
    fallback_references = {
        str(reference["id"]): reference for reference in payload.get("references", [])
    }

    predictions: list[dict[str, str]] = []
    references: list[dict[str, Any]] = []
    samples: list[dict[str, Any]] = []
    for sample in payload["samples"]:
        reference = reference_from_sample(sample, fallback_references.get(str(sample["id"]), {}))
        raw_completion = sample.get("raw_completion", sample.get("prediction", ""))
        newline_completion = clean_answer(raw_completion, truncate_at_newline=True)
        prediction_text = clean_answer(
            raw_completion,
            truncate_at_newline=args.truncate_at_newline,
        )
        context = extract_context(sample["prompt"])
        if args.extractive_postprocess:
            prediction_text = extractive_postprocess(prediction_text, context)

        prediction = {"id": str(sample["id"]), "prediction_text": prediction_text}
        predictions.append(prediction)
        references.append(reference)
        samples.append(
            {
                **sample,
                "prediction": prediction_text,
                "newline_completion": newline_completion,
                "contains_reference_answer": contains_reference_answer(
                    newline_completion, reference
                ),
            }
        )

    squad_metric = evaluate.load("squad")
    metrics = squad_metric.compute(predictions=predictions, references=references)
    contains_reference_count = sum(1 for sample in samples if sample["contains_reference_answer"])
    result = {
        "metrics": metrics,
        "diagnostic_metrics": {
            "contains_reference_source": "newline_completion",
            "contains_reference_answer": 100.0 * contains_reference_count / max(1, len(samples)),
            "contains_reference_count": contains_reference_count,
        },
        "num_examples": len(samples),
        "predictions": predictions,
        "references": references,
        "samples": samples,
    }

    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        "SQuAD sample re-score: "
        f"EM={metrics['exact_match']:.2f}, F1={metrics['f1']:.2f}, "
        f"contains_ref={result['diagnostic_metrics']['contains_reference_answer']:.2f}, "
        f"examples={len(samples)}"
    )


if __name__ == "__main__":
    main()
