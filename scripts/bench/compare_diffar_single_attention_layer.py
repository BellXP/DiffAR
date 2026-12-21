#!/usr/bin/env python
"""Save isolated encoder layer-0 attention outputs for backend comparison."""

from __future__ import annotations

import os
import types
from pathlib import Path

import torch

from megatron.core import parallel_state
from megatron.core.tokenizers.utils.build_tokenizer import build_tokenizer
from megatron.training import get_args, print_rank_0
from megatron.training.initialize import initialize_megatron

from megatron_diffar.generate import (
    _add_sampling_args,
    _build_masks,
    _build_model,
    _fallback_prompt_token,
    _read_prompt,
    _strip_leading_bos,
    _validate_clean_compression_args,
    _validate_correction_args,
)


def _configure_determinism() -> None:
    if os.getenv("DIFFAR_DETERMINISTIC_COMPARE", "0").lower() not in {"1", "true", "yes"}:
        return
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _first_generation_block_inputs(prompt: torch.Tensor, args, device: torch.device):
    block_size = int(args.diffar_block_size)
    mask_token_id = int(args.diffar_mask_token_id)
    seq_length = int(args.seq_length)
    max_prefix_len = max(seq_length - block_size, 0)
    x0 = prompt[:, -max_prefix_len:] if max_prefix_len > 0 else prompt[:, :0]
    curr_len = x0.size(1)
    aligned_len = (curr_len // block_size) * block_size
    residual = curr_len - aligned_len
    seq_len = aligned_len + block_size
    block_start = aligned_len

    clean = torch.full((prompt.size(0), seq_len), mask_token_id, dtype=torch.long, device=device)
    noisy = torch.full_like(clean, mask_token_id)

    if aligned_len > 0:
        prefix = x0[:, :aligned_len]
        clean[:, :aligned_len] = prefix
        noisy[:, :aligned_len] = prefix

    if residual > 0:
        residual_tokens = x0[:, aligned_len:]
        clean[:, block_start : block_start + residual] = residual_tokens
        noisy[:, block_start : block_start + residual] = residual_tokens

    return clean, noisy, seq_len


def _encoder_attention_inputs(model, clean: torch.Tensor, noisy: torch.Tensor):
    clean_input = model._embed(clean)
    noisy_input = model._embed(noisy)
    clean_input = model._compress_clean(clean_input)
    encoder_input = torch.cat([clean_input, noisy_input], dim=0)

    rotary_pos_emb = None
    if model.position_embedding_type == "rope":
        base_rope = model._rope(noisy.size(1))
        if model.diffar_config.clean_compression == "none":
            clean_rope = base_rope
        else:
            clean_rope = base_rope[:: model.diffar_config.clean_compression_rate]
        encoder_rope = torch.cat([clean_rope, base_rope], dim=0)
        rotary_pos_emb = (encoder_rope, encoder_rope)

    return encoder_input, rotary_pos_emb


def _capture_core_attention(core_attention, captures: dict[str, torch.Tensor]) -> None:
    original_forward = core_attention.forward

    def wrapped_forward(self, *args, **kwargs):
        output = original_forward(*args, **kwargs)
        captures["encoder_layer0_core_attention_output"] = output.detach().float().cpu()
        return output

    core_attention.forward = types.MethodType(wrapped_forward, core_attention)


@torch.inference_mode()
def main() -> None:
    _configure_determinism()
    initialize_megatron(
        extra_args_provider=_add_sampling_args,
        args_defaults={"tokenizer_type": "GPT2BPETokenizer"},
    )
    args = get_args()
    if args.pipeline_model_parallel_size > 1:
        raise ValueError("Single-layer comparison expects pipeline model parallel size 1.")
    if args.context_parallel_size > 1:
        raise ValueError("Single-layer comparison expects context parallel size 1.")
    if parallel_state.get_data_parallel_world_size() > 1:
        raise ValueError("Single-layer comparison expects data parallel size 1.")
    if not args.sample_output_path:
        raise ValueError("Pass --sample-output-path to choose where activations are saved.")
    _validate_clean_compression_args(args)
    _validate_correction_args(args)

    torch.manual_seed(int(args.seed))
    torch.cuda.manual_seed(int(args.seed))

    tokenizer = build_tokenizer(args)
    model = _build_model()
    captures: dict[str, torch.Tensor] = {}
    encoder_layer0 = model.encoder.layers[0]
    _capture_core_attention(encoder_layer0.self_attention.core_attention, captures)

    device = torch.device("cuda", torch.cuda.current_device())
    prompt_text = _read_prompt(args)
    prompt_ids = _strip_leading_bos(tokenizer, _read_prompt_ids(tokenizer, prompt_text))
    if not prompt_ids:
        prompt_ids = [_fallback_prompt_token(tokenizer)]
    prompt = torch.tensor(prompt_ids, dtype=torch.long, device=device).unsqueeze(0)
    prompt = prompt.expand(int(args.sample_num_samples), -1).contiguous()

    clean, noisy, seq_len = _first_generation_block_inputs(prompt, args, device)
    encoder_mask, _ = _build_masks(seq_len, prompt.size(0), args, device, cache={})
    encoder_input, rotary_pos_emb = _encoder_attention_inputs(model, clean, noisy)
    attention_output, attention_bias = encoder_layer0.self_attention(
        encoder_input,
        attention_mask=encoder_mask,
        rotary_pos_emb=rotary_pos_emb,
    )

    if torch.distributed.get_rank() == 0:
        payload = {
            "backend": args.diffar_attention_backend,
            "prompt": prompt_text,
            "prompt_token_ids": prompt_ids,
            "seq_len": seq_len,
            "sample_num_samples": int(args.sample_num_samples),
            "encoder_attention_input": encoder_input.detach().float().cpu(),
            "encoder_layer0_attention_output": attention_output.detach().float().cpu(),
            "encoder_layer0_attention_bias": (
                None if attention_bias is None else attention_bias.detach().float().cpu()
            ),
            **captures,
        }
        output_path = Path(args.sample_output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, output_path)
        print_rank_0(f"Saved isolated attention outputs to {output_path}")

    torch.distributed.barrier()
    torch.distributed.destroy_process_group()


def _read_prompt_ids(tokenizer, prompt_text: str) -> list[int]:
    return [int(token) for token in tokenizer.tokenize(prompt_text)]


if __name__ == "__main__":
    main()
