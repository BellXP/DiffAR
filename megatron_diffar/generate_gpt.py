#!/usr/bin/env python
"""Sample from a local Megatron GPT checkpoint."""

from __future__ import annotations

import argparse
import json
import sys
from functools import partial
from pathlib import Path
from typing import Iterable

import torch

import sys
from pathlib import Path

# Works both as `torchrun -m megatron_diffar.<module>` (cwd = repository root) and by path:
# the repository root goes on sys.path so the package's own imports resolve.
_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import megatron_diffar  # registers the safetensors checkpoint backend
from megatron.core import InferenceParams
from gpt_builders import gpt_builder
from megatron.core import parallel_state
from megatron.core.enums import ModelType
from megatron.core.tokenizers.utils.build_tokenizer import build_tokenizer
from megatron.training import get_args, print_rank_0
from megatron.training.checkpointing import load_checkpoint
from megatron.training.initialize import initialize_megatron
from megatron.training.training import get_model, unwrap_model
from model_provider import model_provider as gpt_model_provider


def _add_sampling_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    sample = parser.add_argument_group("sampling")
    sample.add_argument("--sample-prompt", type=str, default="Who are you?")
    sample.add_argument("--sample-prompt-file", type=str, default=None)
    sample.add_argument("--sample-num-samples", type=int, default=2)
    sample.add_argument("--sample-max-new-tokens", type=int, default=128)
    sample.add_argument("--sample-temperature", type=float, default=1.0)
    sample.add_argument("--sample-top-k", type=int, default=10)
    sample.add_argument("--sample-top-p", type=float, default=1.0)
    sample.add_argument("--sample-output-path", type=str, default=None)
    sample.add_argument("--sample-print-full-text", action="store_true")
    sample.add_argument("--sample-print-token-ids", action="store_true")
    sample.add_argument(
        "--sample-keep-leading-bos",
        action="store_true",
        help="Keep a tokenizer-inserted leading BOS token in the prompt.",
    )
    sample.add_argument(
        "--sample-valid-vocab-size",
        type=int,
        default=None,
        help="Largest token id plus one that may be sampled. Defaults to tokenizer vocab size.",
    )
    sample.add_argument(
        "--sample-use-kv-cache",
        action="store_true",
        help="Use Megatron-Core static KV cache during autoregressive decoding.",
    )
    # Inference-only entrypoint: disable Megatron's wgrad-accumulation fusion by
    # default so sampling works without NVIDIA Apex's fused_weight_gradient_mlp_cuda.
    parser.set_defaults(gradient_accumulation_fusion=False)
    return parser


def _unwrap_single_model(model):
    unwrapped = unwrap_model(model)
    if isinstance(unwrapped, list):
        if len(unwrapped) != 1:
            raise ValueError("GPT sampler expects exactly one model chunk")
        return unwrapped[0]
    return unwrapped


def _build_model():
    # Inference never runs backward/wgrad accumulation; keep fusion off even if loaded via checkpoint args.
    get_args().gradient_accumulation_fusion = False
    provider = partial(gpt_model_provider, gpt_builder)
    model = get_model(provider, ModelType.encoder_or_decoder, wrap_with_ddp=False)
    load_checkpoint(model, optimizer=None, opt_param_scheduler=None, strict=True)
    for module in model:
        module.eval()
    return _unwrap_single_model(model)


def _read_prompt(args) -> str:
    if args.sample_prompt_file:
        return Path(args.sample_prompt_file).read_text(encoding="utf-8")
    return args.sample_prompt


def _as_int_list(value: int | Iterable[int]) -> list[int]:
    if isinstance(value, int):
        return [int(value)]
    return [int(item) for item in value]


def _encode(tokenizer, text: str) -> list[int]:
    return [int(token) for token in tokenizer.tokenize(text)]


def _get_bos_token_id(tokenizer) -> int | None:
    for name in ("bos", "bos_id"):
        try:
            value = getattr(tokenizer, name, None)
        except Exception:
            value = None
        if value is not None:
            return int(value)
    return None


def _strip_leading_bos(tokenizer, ids: list[int]) -> list[int]:
    bos_id = _get_bos_token_id(tokenizer)
    if bos_id is not None and ids and ids[0] == bos_id:
        return ids[1:]
    return ids


def _decode(tokenizer, ids: Iterable[int]) -> str:
    return tokenizer.detokenize(_as_int_list(ids))


def _decode_completion(tokenizer, prompt_text: str, prompt_ids: list[int], full_ids: list[int]) -> str:
    completion_ids = full_ids[len(prompt_ids) :]
    full_text = _decode(tokenizer, full_ids)

    for prefix in (prompt_text, _decode(tokenizer, prompt_ids)):
        if prefix and full_text.startswith(prefix):
            return full_text[len(prefix) :]
    return _decode(tokenizer, completion_ids)


def _fallback_prompt_token(tokenizer) -> int:
    for name in ("bos", "bos_id", "eod", "eos_id", "pad_id"):
        value = getattr(tokenizer, name, None)
        if value is not None:
            return int(value)
    return 0


def _infer_valid_vocab_size(args, tokenizer, logits_vocab_size: int) -> int:
    if args.sample_valid_vocab_size is not None:
        return min(int(args.sample_valid_vocab_size), logits_vocab_size)

    candidates = []
    tokenizer_vocab_size = getattr(tokenizer, "vocab_size", None)
    if tokenizer_vocab_size is not None:
        candidates.append(int(tokenizer_vocab_size))
    if getattr(args, "vocab_size", None) is not None:
        candidates.append(int(args.vocab_size))

    candidates = [value for value in candidates if 0 < value <= logits_vocab_size]
    return min(candidates) if candidates else logits_vocab_size


def _build_causal_attention_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    return torch.triu(
        torch.ones((seq_len, seq_len), dtype=torch.bool, device=device),
        diagonal=1,
    ).view(1, 1, seq_len, seq_len)


def _apply_top_p(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    if top_p >= 1.0:
        return logits
    if top_p <= 0.0:
        raise ValueError("--sample-top-p must be in (0, 1]")

    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
    sorted_probs = torch.softmax(sorted_logits, dim=-1)
    remove = torch.cumsum(sorted_probs, dim=-1) > top_p
    remove[..., 1:] = remove[..., :-1].clone()
    remove[..., 0] = False
    sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))

    filtered = torch.full_like(logits, float("-inf"))
    return filtered.scatter(dim=-1, index=sorted_indices, src=sorted_logits)


def _sample_token(
    logits: torch.Tensor,
    *,
    temperature: float,
    top_k: int,
    top_p: float,
    valid_vocab_size: int,
    generator: torch.Generator,
) -> torch.Tensor:
    if temperature < 0.0:
        raise ValueError("--sample-temperature must be non-negative")

    logits = logits.float()
    if valid_vocab_size < logits.size(-1):
        logits[:, valid_vocab_size:] = float("-inf")

    if temperature == 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)

    logits = logits / max(temperature, 1e-6)
    if top_k > 0:
        threshold, _ = torch.topk(logits, min(top_k, logits.size(-1)), dim=-1)
        logits = logits.masked_fill(logits < threshold[:, [-1]], float("-inf"))
    logits = _apply_top_p(logits, top_p)
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator)


def _sample_token_synced(logits: torch.Tensor, generator: torch.Generator, args, valid_vocab_size: int):
    tp_world_size = parallel_state.get_tensor_model_parallel_world_size()
    is_tp_src = parallel_state.get_tensor_model_parallel_rank() == 0

    if tp_world_size == 1 or is_tp_src:
        token = _sample_token(
            logits,
            temperature=float(args.sample_temperature),
            top_k=int(args.sample_top_k),
            top_p=float(args.sample_top_p),
            valid_vocab_size=valid_vocab_size,
            generator=generator,
        )
    else:
        token = torch.empty((logits.size(0), 1), dtype=torch.long, device=logits.device)

    if tp_world_size > 1:
        torch.distributed.broadcast(
            token,
            src=parallel_state.get_tensor_model_parallel_src_rank(),
            group=parallel_state.get_tensor_model_parallel_group(),
        )
    return token


@torch.inference_mode()
def generate_gpt(model, prompt: torch.Tensor, tokenizer, args) -> torch.Tensor:
    if getattr(args, "sample_use_kv_cache", False):
        return generate_gpt_cached(model, prompt, tokenizer, args)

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

    return out


@torch.inference_mode()
def generate_gpt_cached(model, prompt: torch.Tensor, tokenizer, args) -> torch.Tensor:
    max_new_tokens = int(args.sample_max_new_tokens)
    if max_new_tokens <= 0:
        return prompt

    seq_length = int(args.seq_length)
    total_len = prompt.size(1) + max_new_tokens
    if total_len > seq_length:
        raise ValueError(
            "KV-cache GPT generation requires prompt_tokens + sample_max_new_tokens "
            f"<= seq_length ({total_len} > {seq_length})."
        )

    device = prompt.device
    generator = torch.Generator(device=device)
    generator.manual_seed(int(args.seed))
    valid_vocab_size = None
    out = prompt

    inference_context = InferenceParams(
        max_batch_size=prompt.size(0),
        max_sequence_length=total_len,
    )
    inference_context.enable_prefill_mode()

    prompt_len = prompt.size(1)
    position_ids = torch.arange(prompt_len, dtype=torch.long, device=device).unsqueeze(0)
    position_ids = position_ids.expand_as(prompt)
    attention_mask = _build_causal_attention_mask(prompt_len, device)

    logits = model(
        prompt,
        position_ids,
        attention_mask,
        labels=None,
        inference_context=inference_context,
        runtime_gather_output=True,
    )
    inference_context.sequence_len_offset = prompt_len
    inference_context.enable_decode_mode()

    for step_idx in range(max_new_tokens):
        step_logits = logits[:, -1, :]
        if valid_vocab_size is None:
            valid_vocab_size = _infer_valid_vocab_size(args, tokenizer, step_logits.size(-1))
        token = _sample_token_synced(step_logits, generator, args, valid_vocab_size)
        out = torch.cat([out, token], dim=1)

        if step_idx + 1 == max_new_tokens:
            break

        decode_position = prompt_len + step_idx
        input_tokens = token.contiguous()
        position_ids = torch.full_like(input_tokens, decode_position)
        logits = model(
            input_tokens,
            position_ids,
            attention_mask=None,
            labels=None,
            inference_context=inference_context,
            runtime_gather_output=True,
        )
        inference_context.sequence_len_offset += 1

    return out


def _write_outputs(path: str, records: list[dict]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix == ".json":
        output_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    else:
        text = "\n\n".join(record["completion"] for record in records)
        output_path.write_text(text + "\n", encoding="utf-8")


def main() -> None:
    initialize_megatron(
        extra_args_provider=_add_sampling_args,
        args_defaults={"tokenizer_type": "GPT2BPETokenizer"},
    )
    args = get_args()
    if args.pipeline_model_parallel_size > 1:
        raise ValueError("This GPT sampler expects pipeline model parallel size 1.")
    if args.context_parallel_size > 1:
        raise ValueError("This GPT sampler expects context parallel size 1.")
    if parallel_state.get_data_parallel_world_size() > 1:
        raise ValueError("Sampling expects data parallel size 1; launch only TP_SIZE ranks.")
    if args.padded_vocab_size is None:
        raise ValueError("Pass --padded-vocab-size to match the checkpoint embedding shape.")

    torch.manual_seed(int(args.seed))
    torch.cuda.manual_seed(int(args.seed))

    tokenizer = build_tokenizer(args)
    model = _build_model()
    device = torch.device("cuda", torch.cuda.current_device())

    prompt_text = _read_prompt(args)
    prompt_ids = _encode(tokenizer, prompt_text)
    if not args.sample_keep_leading_bos:
        prompt_ids = _strip_leading_bos(tokenizer, prompt_ids)
    if not prompt_ids:
        prompt_ids = [_fallback_prompt_token(tokenizer)]
    prompt = torch.tensor(prompt_ids, dtype=torch.long, device=device).unsqueeze(0)
    prompt = prompt.expand(int(args.sample_num_samples), -1).contiguous()

    outputs = generate_gpt(model, prompt, tokenizer, args)

    if torch.distributed.get_rank() == 0:
        records = []
        print_rank_0(f"\nGenerating {args.sample_num_samples} sample(s)\n")
        print_rank_0("=" * 60)
        for sample_idx in range(outputs.size(0)):
            full_ids = outputs[sample_idx].tolist()
            completion_ids = full_ids[len(prompt_ids) :]
            full_text = _decode(tokenizer, full_ids)
            completion = _decode_completion(tokenizer, prompt_text, prompt_ids, full_ids)
            rendered = full_text if args.sample_print_full_text else completion
            print_rank_0(f"--- Sample {sample_idx + 1} ---")
            print_rank_0(rendered)
            if args.sample_print_token_ids:
                print_rank_0(f"completion_token_ids: {completion_ids}")
            print_rank_0("")
            records.append(
                {
                    "prompt": prompt_text,
                    "prompt_token_ids": prompt_ids,
                    "completion": completion,
                    "completion_detokenized_from_ids": _decode(tokenizer, completion_ids),
                    "text": full_text,
                    "completion_token_ids": completion_ids,
                }
            )
        print_rank_0("=" * 60)
        if args.sample_output_path:
            _write_outputs(args.sample_output_path, records)
            print_rank_0(f"Samples written to {args.sample_output_path}")

    torch.distributed.barrier()
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
