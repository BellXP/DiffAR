#!/usr/bin/env python
"""Cached-decode speed benchmark for the E2D2 ar_prefix_with_causal_clean_stream
decoder conditioning (paper name: Prefix+CS+AR, legacy name: APCCS).

This script adds KV-cached generation for ar_prefix_with_causal_clean_stream,
which sample_e2d2_megatron.generate_e2d2_cached does not support, and
benchmarks it with the same protocol as benchmark_e2d2_generation_speed.py
(2048-token generation, 4-token prompt, KV cache on both sides, single GPU).

Cached layout (mirrors the uncached generate_e2d2 semantics exactly):

* encoder: the clean stream is token-causal
  (make_causal_clean_encoder_allowed_mask), so its K/V are cached per layer
  and extended one block at a time with a causal-within-chunk mask.  The
  current noisy block is encoded once per block (encoder_refresh=block),
  attending to every cached clean entry (all earlier blocks) plus
  bidirectional within the block.
* decoder: per layer the fused KV is
  [block prefix-token KV (appended per generated token),
   clean-stream KV (prefilled once per block, token-causal),
   noisy-stream KV (appended per token, causal inside the block)].
  A noisy query at position p may attend every cached entry (prefix tokens
  q < p in the block, all clean entries from earlier blocks, noisy entries
  q <= p), so the decode step needs no attention mask.
* The auxiliary clean-stream decoder queries feed only the clean-stream KV
  entries (clean queries attend clean KV only), so they are prefilled once
  per committed block instead of being recomputed per token.

--cscar-validate compares cached vs uncached greedy token ids for several
probe prompt lengths and reports exact-match / divergence statistics.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path

import torch

from megatron.core.tokenizers.utils.build_tokenizer import build_tokenizer
from megatron.core.typed_torch import apply_module
from megatron.training import get_args, print_rank_0
from megatron.training.initialize import initialize_megatron

from sample_e2d2_megatron import (
    _apply_rope,
    _append_prefix_token_to_decoder_cache,
    _build_model,
    _cached_e2d2_step_logits,
    _dense_attention_from_megatron_mask,
    _embed_position_range,
    _encode,
    _encoder_layer_forward_cached,
    _fallback_prompt_token,
    _infer_valid_vocab_size,
    _init_e2d2_encoder_cache,
    _project_cross_attention_q,
    _project_cross_attention_kv,
    _project_self_attention_qkv,
    _reset_e2d2_encoder_cache,
    _sample_token_synced,
    _strip_leading_bos,
    generate_e2d2,
)
from benchmark_e2d2_generation_speed import (
    _add_benchmark_args,
    _cuda_memory_snapshot,
    _dtype_bytes,
    _estimate_attention_kv_cache_bytes,
    _mean,
    _parse_lengths,
    _write_output,
)

CSCAR_CONDITIONING = "ar_prefix_with_causal_clean_stream"

_VALIDATION_PROBE_TEXT = (
    "The history of artificial intelligence began in antiquity, with myths, "
    "stories and rumors of artificial beings endowed with intelligence or "
    "consciousness by master craftsmen. The seeds of modern AI were planted by "
    "philosophers who attempted to describe the process of human thinking as "
    "the mechanical manipulation of symbols. This work culminated in the "
    "invention of the programmable digital computer in the 1940s, a machine "
    "based on the abstract essence of mathematical reasoning. Researchers "
    "then began to ask whether it might be possible to build an electronic "
    "brain that could perform the same tasks. The field of artificial "
    "intelligence research was founded at a workshop held on the campus of "
    "Dartmouth College during the summer of 1956, and those who attended "
    "would become the leaders of AI research for decades."
)


def _add_cscar_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    # _add_benchmark_args already chains _add_sampling_args.
    parser = _add_benchmark_args(parser)
    group = parser.add_argument_group("cscar validation")
    group.add_argument(
        "--cscar-validate",
        action="store_true",
        help="Run cached-vs-uncached greedy validation probes before benchmarking.",
    )
    group.add_argument(
        "--cscar-validation-prompt-lengths",
        type=str,
        default="4,32,128",
        help="Comma-separated probe prompt token lengths for validation.",
    )
    group.add_argument(
        "--cscar-validation-new-tokens",
        type=int,
        default=256,
        help="Generated tokens per validation probe (greedy).",
    )
    group.add_argument(
        "--cscar-validation-output-path",
        type=str,
        default=None,
        help="Where to write the validation report JSON.",
    )
    return parser


def _build_causal_prefill_mask(
    *,
    chunk_start: int,
    chunk_len: int,
    total_keys: int,
    device: torch.device,
) -> torch.Tensor:
    """Megatron-convention (True=masked) mask; keys are positions 0..total_keys-1
    and queries are absolute positions chunk_start..chunk_start+chunk_len-1; a
    query may attend keys at positions <= its own."""
    q_pos = torch.arange(chunk_start, chunk_start + chunk_len, device=device).unsqueeze(1)
    k_pos = torch.arange(total_keys, device=device).unsqueeze(0)
    return (k_pos > q_pos).unsqueeze(0).unsqueeze(0)


def _init_cscar_decoder_clean_cache(model) -> dict:
    num_layers = len(model.decoder.layers)
    return {
        "clean_len": 0,
        "keys": [None] * num_layers,
        "values": [None] * num_layers,
    }


def _reset_cscar_decoder_clean_cache(cache: dict) -> None:
    cache["clean_len"] = 0
    for idx in range(len(cache["keys"])):
        cache["keys"][idx] = None
        cache["values"][idx] = None


def _encoder_layer_forward_causal_cached(
    model,
    layer,
    hidden_states: torch.Tensor,
    *,
    cached_key: torch.Tensor | None,
    cached_value: torch.Tensor | None,
    rope: torch.Tensor | None,
    attention_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """_encoder_layer_forward_cached with an explicit attention mask.

    ar_prefix_with_causal_clean_stream needs token-causal attention inside the
    newly appended clean chunk, which the block-causal helper hardcodes away.
    """
    normed_hidden = apply_module(layer.input_layernorm)(hidden_states)
    if isinstance(normed_hidden, tuple):
        normed_hidden, residual = normed_hidden
    else:
        residual = hidden_states
    if layer.config.fp32_residual_connection:
        residual = residual.float()

    attention = layer.self_attention
    query, key, value = _project_self_attention_qkv(attention, normed_hidden)
    if rope is not None:
        query = _apply_rope(model, query, rope)
        key = _apply_rope(model, key, rope)

    full_key = key if cached_key is None else torch.cat([cached_key, key], dim=0)
    full_value = value if cached_value is None else torch.cat([cached_value, value], dim=0)
    context_layer = _dense_attention_from_megatron_mask(
        query,
        full_key,
        full_value,
        attention_mask,
    )
    attention_output_with_bias = attention.linear_proj(context_layer)

    with layer.bias_dropout_add_exec_handler():
        hidden_states = layer.self_attn_bda(layer.training, layer.config.bias_dropout_fusion)(
            attention_output_with_bias, residual, layer.hidden_dropout
        )
    hidden_states = layer._forward_mlp(hidden_states)
    return hidden_states, key, value


def _prefill_cscar_decoder_clean_block(
    model,
    dec_cache: dict,
    chunk_encoder_hidden: torch.Tensor,
    *,
    chunk_start: int,
    rope: torch.Tensor | None,
) -> None:
    """Prefill the decoder clean-stream KV entries for one committed block.

    chunk_encoder_hidden holds the encoder clean-stream outputs (decoder
    queries) for absolute positions [chunk_start, chunk_start+B).  Per layer,
    K/V come from the layer input, and attention is token-causal over
    [cached clean KV | chunk KV] exactly as make_decoder_causal_clean_stream_
    allowed_mask prescribes for clean queries (clean_query_mask).
    """
    chunk_len = chunk_encoder_hidden.size(0)
    device = chunk_encoder_hidden.device
    hidden_states = chunk_encoder_hidden
    for layer_idx, layer in enumerate(model.decoder.layers):
        normed_decoder = apply_module(layer.input_layernorm)(hidden_states)
        if isinstance(normed_decoder, tuple):
            normed_decoder, residual = normed_decoder
        else:
            residual = hidden_states
        if layer.config.fp32_residual_connection:
            residual = residual.float()

        attention = layer.cross_attention
        query = _project_cross_attention_q(attention, normed_decoder)
        key, value = _project_cross_attention_kv(attention, normed_decoder)
        if rope is not None:
            query = _apply_rope(model, query, rope)
            key = _apply_rope(model, key, rope)

        cached_key = dec_cache["keys"][layer_idx]
        cached_value = dec_cache["values"][layer_idx]
        if cached_key is None:
            full_key, full_value = key, value
        else:
            full_key = torch.cat([cached_key, key], dim=0)
            full_value = torch.cat([cached_value, value], dim=0)
        causal_mask = _build_causal_prefill_mask(
            chunk_start=chunk_start,
            chunk_len=chunk_len,
            total_keys=full_key.size(0),
            device=device,
        )
        context_layer = _dense_attention_from_megatron_mask(query, full_key, full_value, causal_mask)
        attention_output_with_bias = attention.linear_proj(context_layer)

        with layer.bias_dropout_add_exec_handler():
            hidden_states = layer.cross_attn_bda(layer.training, layer.config.bias_dropout_fusion)(
                attention_output_with_bias, residual, layer.hidden_dropout
            )
        hidden_states = layer._forward_mlp(hidden_states)
        dec_cache["keys"][layer_idx] = full_key
        dec_cache["values"][layer_idx] = full_value
    # The last layer's outputs (and the final layernorm) never feed anything:
    # clean decoder outputs are only consumed as K/V of the next layer, so we
    # can stop here.
    dec_cache["clean_len"] = chunk_start + chunk_len


def _extend_cscar_caches(
    model,
    encoder_cache: dict,
    dec_cache: dict,
    clean_prefix_ids: torch.Tensor,
    *,
    block_size: int,
) -> None:
    """Extend the encoder clean cache and decoder clean-stream KV cache.

    Both caches are keyed on the same clean prefix; if the generation window
    slid (cached tokens no longer match the prefix), both reset together.
    """
    target_len = clean_prefix_ids.size(1)
    cached_len = int(encoder_cache["cached_len"])
    if target_len < cached_len:
        _reset_e2d2_encoder_cache(encoder_cache)
        _reset_cscar_decoder_clean_cache(dec_cache)
        cached_len = 0
    if cached_len > 0 and not torch.equal(encoder_cache["tokens"], clean_prefix_ids[:, :cached_len]):
        _reset_e2d2_encoder_cache(encoder_cache)
        _reset_cscar_decoder_clean_cache(dec_cache)
        cached_len = 0

    device = clean_prefix_ids.device
    while cached_len < target_len:
        block_end = min(cached_len + block_size, target_len)
        if block_end - cached_len != block_size:
            raise ValueError("CSCaR clean-cache extension expects full clean blocks.")

        clean_block_hidden = _embed_position_range(
            model,
            clean_prefix_ids[:, cached_len:block_end],
            cached_len,
        )
        base_rope = model._rope(block_end) if model.position_embedding_type == "rope" else None
        rope = (
            base_rope[cached_len:block_end].contiguous() if base_rope is not None else None
        )
        encoder_causal_mask = _build_causal_prefill_mask(
            chunk_start=cached_len,
            chunk_len=block_size,
            total_keys=block_end,
            device=device,
        )

        hidden_states = clean_block_hidden
        for layer_idx, layer in enumerate(model.encoder.layers):
            hidden_states, key, value = _encoder_layer_forward_causal_cached(
                model,
                layer,
                hidden_states,
                cached_key=encoder_cache["layer_keys"][layer_idx],
                cached_value=encoder_cache["layer_values"][layer_idx],
                rope=rope,
                attention_mask=encoder_causal_mask,
            )
            encoder_cache["layer_keys"][layer_idx] = (
                key
                if encoder_cache["layer_keys"][layer_idx] is None
                else torch.cat([encoder_cache["layer_keys"][layer_idx], key], dim=0)
            )
            encoder_cache["layer_values"][layer_idx] = (
                value
                if encoder_cache["layer_values"][layer_idx] is None
                else torch.cat([encoder_cache["layer_values"][layer_idx], value], dim=0)
            )

        clean_hidden_states = hidden_states
        if model.encoder.final_layernorm is not None:
            clean_hidden_states = apply_module(model.encoder.final_layernorm)(clean_hidden_states)
        encoder_cache["clean_hidden_states"] = (
            clean_hidden_states
            if encoder_cache["clean_hidden_states"] is None
            else torch.cat([encoder_cache["clean_hidden_states"], clean_hidden_states], dim=0)
        )
        encoder_cache["tokens"] = (
            clean_prefix_ids[:, :block_end].contiguous()
            if encoder_cache["tokens"] is None
            else torch.cat(
                [encoder_cache["tokens"], clean_prefix_ids[:, cached_len:block_end]], dim=1
            )
        )
        encoder_cache["cached_len"] = block_end

        _prefill_cscar_decoder_clean_block(
            model,
            dec_cache,
            clean_hidden_states,
            chunk_start=cached_len,
            rope=rope,
        )
        cached_len = block_end


def _encode_noisy_block_cscar(
    model,
    encoder_cache: dict,
    noisy_block_ids: torch.Tensor,
    *,
    block_start: int,
) -> torch.Tensor:
    """Encode the current noisy block once (encoder_refresh=block).

    Noisy queries attend every cached clean entry (all earlier blocks) plus
    bidirectional attention inside the block, so plain unmasked attention over
    [cached clean KV | block KV] matches make_causal_clean_encoder_allowed_mask.
    """
    block_size = noisy_block_ids.size(1)
    hidden_states = _embed_position_range(model, noisy_block_ids, block_start)
    base_rope = (
        model._rope(block_start + block_size)
        if model.position_embedding_type == "rope"
        else None
    )
    for layer_idx, layer in enumerate(model.encoder.layers):
        hidden_states, _, _ = _encoder_layer_forward_cached(
            model,
            layer,
            hidden_states,
            cached_key=encoder_cache["layer_keys"][layer_idx],
            cached_value=encoder_cache["layer_values"][layer_idx],
            position_start=block_start,
            base_rope=base_rope,
        )
    if model.encoder.final_layernorm is not None:
        hidden_states = apply_module(model.encoder.final_layernorm)(hidden_states)
    return hidden_states


def _decode_one_cscar_token_cached(
    model,
    hidden_states: torch.Tensor,
    *,
    position: int,
    layer_caches: list[dict],
    dec_clean_cache: dict,
    base_rope: torch.Tensor | None,
) -> torch.Tensor:
    """One noisy-stream decoder step with per-layer fused KV
    [prefix tokens | clean-stream cache | noisy stream].  Every cached entry is
    visible to the query, so no attention mask is needed."""
    for layer_idx, (layer, cache) in enumerate(zip(model.decoder.layers, layer_caches)):
        normed_decoder = apply_module(layer.input_layernorm)(hidden_states)
        if isinstance(normed_decoder, tuple):
            normed_decoder, residual = normed_decoder
        else:
            residual = hidden_states
        if layer.config.fp32_residual_connection:
            residual = residual.float()

        attention = layer.cross_attention
        query = _project_cross_attention_q(attention, normed_decoder)
        noisy_key, noisy_value = _project_cross_attention_kv(attention, normed_decoder)
        if base_rope is not None:
            position_rope = base_rope[position : position + 1]
            query = _apply_rope(model, query, position_rope)
            noisy_key = _apply_rope(model, noisy_key, position_rope)

        cache["noisy_keys"].append(noisy_key)
        cache["noisy_values"].append(noisy_value)
        clean_key = dec_clean_cache["keys"][layer_idx]
        clean_value = dec_clean_cache["values"][layer_idx]
        # The clean-stream cache is empty only for the very first block
        # (block_start == 0); every later block prefills at least one block.
        key_parts = [k for k in [*cache["prefix_keys"], clean_key, *cache["noisy_keys"]] if k is not None]
        value_parts = [
            v for v in [*cache["prefix_values"], clean_value, *cache["noisy_values"]] if v is not None
        ]
        key = torch.cat(key_parts, dim=0)
        value = torch.cat(value_parts, dim=0)
        context_layer = _dense_attention_from_megatron_mask(query, key, value, None)
        attention_output_with_bias = attention.linear_proj(context_layer)

        with layer.bias_dropout_add_exec_handler():
            hidden_states = layer.cross_attn_bda(layer.training, layer.config.bias_dropout_fusion)(
                attention_output_with_bias, residual, layer.hidden_dropout
            )
        hidden_states = layer._forward_mlp(hidden_states)

    if model.decoder.final_layernorm is not None:
        hidden_states = apply_module(model.decoder.final_layernorm)(hidden_states)
    return hidden_states


@torch.inference_mode()
def generate_e2d2_cscar_cached(model, prompt: torch.Tensor, tokenizer, args) -> torch.Tensor:
    """KV-cached generation for ar_prefix_with_causal_clean_stream (Prefix+CS+AR).

    Semantically mirrors sample_e2d2_megatron.generate_e2d2 run with
    --sample-use-kv-cache off, encoder_refresh=block: identical token stream up
    to floating-point reduction order in attention.
    """
    if args.e2d2_decoder_conditioning != CSCAR_CONDITIONING:
        raise ValueError(
            "generate_e2d2_cscar_cached requires "
            f"--e2d2-decoder-conditioning {CSCAR_CONDITIONING}, got "
            f"{args.e2d2_decoder_conditioning!r}."
        )
    if args.e2d2_clean_compression != "none":
        raise ValueError("generate_e2d2_cscar_cached requires --e2d2-clean-compression none.")
    if args.e2d2_encoder_refresh != "block":
        raise ValueError("generate_e2d2_cscar_cached requires --e2d2-encoder-refresh block.")
    if int(getattr(args, "e2d2_corrector_steps", 0)) != 0:
        raise ValueError("generate_e2d2_cscar_cached requires --e2d2-corrector-steps 0.")
    if getattr(model.config, "multi_latent_attention", False):
        raise ValueError("E2D2 CSCaR KV-cache generation does not support MLA yet.")

    block_size = int(args.e2d2_diff_block_size)
    mask_token_id = int(args.e2d2_mask_token_id)
    max_new_tokens = int(args.sample_max_new_tokens)
    if max_new_tokens <= 0:
        return prompt

    seq_length = int(args.seq_length)
    max_prefix_len = max(seq_length - block_size, 0)
    if seq_length % block_size != 0:
        raise ValueError(f"seq_length={seq_length} must be divisible by block_size={block_size}")
    if mask_token_id < 0:
        raise ValueError("--e2d2-mask-token-id must resolve to a non-negative token id")

    device = prompt.device
    batch_size = prompt.size(0)
    initial_curr_len = min(prompt.size(1), max_prefix_len) if max_prefix_len > 0 else 0
    initial_residual = initial_curr_len % block_size
    n_blocks = math.ceil((max_new_tokens + initial_residual) / block_size)
    generator = torch.Generator(device=device)
    generator.manual_seed(int(args.seed))

    out = prompt
    valid_vocab_size = None
    encoder_cache = _init_e2d2_encoder_cache(model)
    dec_clean_cache = _init_cscar_decoder_clean_cache(model)

    for _ in range(n_blocks):
        x0 = out[:, -max_prefix_len:] if max_prefix_len > 0 else out[:, :0]
        curr_len = x0.size(1)
        aligned_len = (curr_len // block_size) * block_size
        residual = curr_len - aligned_len
        block_start = aligned_len

        # 1) extend encoder clean cache + decoder clean-stream KV cache.
        _extend_cscar_caches(
            model,
            encoder_cache,
            dec_clean_cache,
            x0[:, :aligned_len],
            block_size=block_size,
        )

        # 2) encode the noisy block once (residual tokens + MASKs).
        noisy_block = torch.full(
            (batch_size, block_size), mask_token_id, dtype=torch.long, device=device
        )
        if residual > 0:
            noisy_block[:, :residual] = x0[:, aligned_len:curr_len]
        noisy_encoder_hidden = _encode_noisy_block_cscar(
            model,
            encoder_cache,
            noisy_block,
            block_start=block_start,
        )

        # 3) per-block decoder caches: prefix-token KV and noisy-stream KV.
        base_rope = (
            model._rope(block_start + block_size)
            if model.position_embedding_type == "rope"
            else None
        )
        layer_caches = [
            {"prefix_keys": [], "prefix_values": [], "noisy_keys": [], "noisy_values": []}
            for _ in range(len(model.decoder.layers))
        ]

        block_tokens = []
        for offset in range(block_size):
            position = block_start + offset
            hidden_states = noisy_encoder_hidden[offset : offset + 1]
            decoded = _decode_one_cscar_token_cached(
                model,
                hidden_states,
                position=position,
                layer_caches=layer_caches,
                dec_clean_cache=dec_clean_cache,
                base_rope=base_rope,
            )

            if offset < residual:
                token = x0[:, aligned_len + offset : aligned_len + offset + 1]
            else:
                logits = _cached_e2d2_step_logits(model, decoded)
                step_logits = logits[:, -1, :]
                if valid_vocab_size is None:
                    valid_vocab_size = _infer_valid_vocab_size(
                        args, tokenizer, step_logits.size(-1)
                    )
                token = _sample_token_synced(step_logits, generator, args, valid_vocab_size)
                block_tokens.append(token)

            _append_prefix_token_to_decoder_cache(
                model,
                layer_caches,
                token,
                position=position,
                base_rope=base_rope,
            )

        out = torch.cat([out, torch.cat(block_tokens, dim=1)], dim=1)

    return out[:, : prompt.size(1) + max_new_tokens]


def _compare_generated(
    cached: torch.Tensor, uncached: torch.Tensor, prompt_len: int
) -> dict:
    cached_ids = [int(v) for v in cached[0, prompt_len:].tolist()]
    uncached_ids = [int(v) for v in uncached[0, prompt_len:].tolist()]
    n = min(len(cached_ids), len(uncached_ids))
    matches = [cached_ids[i] == uncached_ids[i] for i in range(n)]
    first_divergence = next((i for i, ok in enumerate(matches) if not ok), None)
    return {
        "compared_tokens": n,
        "exact_match": all(matches) and len(cached_ids) == len(uncached_ids),
        "first_divergence_position": first_divergence,
        "top1_agreement_rate": (sum(matches) / n) if n else 1.0,
        "cached_ids": cached_ids,
        "uncached_ids": uncached_ids,
    }


def _run_validation(model, tokenizer, args, device) -> dict:
    probe_lengths = [
        int(item)
        for item in args.cscar_validation_prompt_lengths.split(",")
        if item.strip()
    ]
    probe_ids = _encode(tokenizer, _VALIDATION_PROBE_TEXT)
    if len(probe_ids) < max(probe_lengths):
        raise ValueError(
            "Validation probe text is too short for the requested prompt lengths."
        )

    original = {
        "sample_max_new_tokens": args.sample_max_new_tokens,
        "sample_temperature": args.sample_temperature,
        "sample_top_k": args.sample_top_k,
        "sample_top_p": args.sample_top_p,
        "sample_use_kv_cache": args.sample_use_kv_cache,
        "sample_use_encoder_kv_cache": args.sample_use_encoder_kv_cache,
    }
    args.sample_max_new_tokens = int(args.cscar_validation_new_tokens)
    args.sample_temperature = 0.0
    args.sample_top_k = 0
    args.sample_top_p = 1.0
    try:
        probes = []
        for prompt_len in probe_lengths:
            prompt = (
                torch.tensor(probe_ids[:prompt_len], dtype=torch.long, device=device)
                .unsqueeze(0)
            )
            args.sample_use_kv_cache = False
            args.sample_use_encoder_kv_cache = False
            uncached = generate_e2d2(model, prompt, tokenizer, args)
            torch.cuda.synchronize(device)

            args.sample_use_kv_cache = True
            args.sample_use_encoder_kv_cache = True
            cached = generate_e2d2_cscar_cached(model, prompt, tokenizer, args)
            torch.cuda.synchronize(device)

            comparison = _compare_generated(cached, uncached, prompt.size(1))
            comparison["prompt_tokens"] = prompt_len
            comparison["prompt_ids"] = probe_ids[:prompt_len]
            probes.append(comparison)
            print_rank_0(
                f"CSCaR validation prompt_tokens={prompt_len}: "
                f"exact_match={comparison['exact_match']}, "
                f"first_divergence={comparison['first_divergence_position']}, "
                f"top1_agreement={comparison['top1_agreement_rate']:.4f}"
            )
    finally:
        for key, value in original.items():
            setattr(args, key, value)

    exact_matches = sum(1 for probe in probes if probe["exact_match"])
    return {
        "conditioning": CSCAR_CONDITIONING,
        "generation": "greedy (temperature 0, top-k 0, top-p 1)",
        "new_tokens_per_probe": int(args.cscar_validation_new_tokens),
        "probe_prompt_lengths": probe_lengths,
        "exact_match_rate": (exact_matches / len(probes)) if probes else 0.0,
        "probes": probes,
    }


def _estimate_cscar_kv_cache_usage(args, *, batch_size: int, generated_tokens: int) -> dict:
    block_size = int(args.e2d2_diff_block_size)
    max_prefix_len = max(0, int(args.seq_length) - block_size)
    clean_cache_len = min(max_prefix_len, generated_tokens)
    # Decoder fused KV per layer: block prefix tokens + clean-stream cache + block noisy stream.
    decoder_context_len = block_size + clean_cache_len + block_size
    decoder_bytes = _estimate_attention_kv_cache_bytes(
        args,
        num_layers=int(args.decoder_num_layers),
        batch_size=batch_size,
        sequence_length=decoder_context_len,
    )
    encoder_bytes = _estimate_attention_kv_cache_bytes(
        args,
        num_layers=int(args.encoder_num_layers),
        batch_size=batch_size,
        sequence_length=clean_cache_len,
    )
    return {
        "estimated_decoder_kv_cache_bytes_per_rank": decoder_bytes,
        "estimated_encoder_kv_cache_bytes_per_rank": encoder_bytes,
        "estimated_qformer_kv_cache_bytes_per_rank": 0,
        "estimated_total_kv_cache_bytes_per_rank": decoder_bytes + encoder_bytes,
        "estimate_note": (
            "Shape estimate for live cache tensors (decoder: block prefix tokens "
            "+ clean-stream KV + block noisy KV per layer; encoder: clean-stream "
            "KV); CUDA peak deltas below are measured."
        ),
    }


def main() -> None:
    initialize_megatron(
        extra_args_provider=_add_cscar_args,
        args_defaults={"tokenizer_type": "GPT2BPETokenizer"},
    )
    args = get_args()
    if args.pipeline_model_parallel_size > 1:
        raise ValueError("E2D2 benchmark expects pipeline model parallel size 1.")
    if args.context_parallel_size > 1:
        raise ValueError("E2D2 benchmark expects context parallel size 1.")
    if args.e2d2_decoder_conditioning != CSCAR_CONDITIONING:
        raise ValueError(
            f"This benchmark requires --e2d2-decoder-conditioning {CSCAR_CONDITIONING}."
        )

    torch.manual_seed(int(args.seed))
    torch.cuda.manual_seed(int(args.seed))
    args.sample_use_kv_cache = bool(args.benchmark_use_kv_cache)
    args.sample_use_encoder_kv_cache = bool(args.benchmark_use_encoder_kv_cache)
    if args.sample_use_encoder_kv_cache and not args.sample_use_kv_cache:
        raise ValueError("--benchmark-use-encoder-kv-cache requires --benchmark-use-kv-cache")

    tokenizer = build_tokenizer(args)
    model = _build_model()
    device = torch.device("cuda", torch.cuda.current_device())

    validation_report = None
    if args.cscar_validate:
        validation_report = _run_validation(model, tokenizer, args, device)
        if args.cscar_validation_output_path and torch.distributed.get_rank() == 0:
            _write_output(args.cscar_validation_output_path, validation_report)
            print_rank_0(f"Wrote CSCaR validation report to {args.cscar_validation_output_path}")

    prompt_ids = _encode(tokenizer, args.sample_prompt)
    if not args.sample_keep_leading_bos:
        prompt_ids = _strip_leading_bos(tokenizer, prompt_ids)
    if not prompt_ids:
        prompt_ids = [_fallback_prompt_token(tokenizer)]
    prompt = torch.tensor(prompt_ids, dtype=torch.long, device=device).unsqueeze(0)

    lengths = _parse_lengths(args.benchmark_lengths)
    results = []
    validation_summary = None
    if validation_report is not None:
        validation_summary = {
            key: value for key, value in validation_report.items() if key != "probes"
        }
        validation_summary["probes"] = [
            {
                k: v
                for k, v in probe.items()
                if k not in ("cached_ids", "uncached_ids", "prompt_ids")
            }
            for probe in validation_report["probes"]
        ]
    payload = {
        "label": args.benchmark_label,
        "architecture": "e2d2",
        "generation_path": "cscar-cached",
        "prompt": args.sample_prompt,
        "prompt_tokens": len(prompt_ids),
        "repeats": int(args.benchmark_repeats),
        "warmup": int(args.benchmark_warmup),
        "kv_cache": bool(args.sample_use_kv_cache),
        "encoder_kv_cache": bool(args.sample_use_encoder_kv_cache),
        "kv_cache_usage": {
            "decoder_kv_cache": bool(args.sample_use_kv_cache),
            "encoder_kv_cache": bool(args.sample_use_encoder_kv_cache),
            "qformer_kv_cache": False,
            "reported_per_rank": True,
            "dtype_bytes": _dtype_bytes(args),
        },
        "e2d2_config": {
            "encoder_num_layers": int(args.encoder_num_layers),
            "decoder_num_layers": int(args.decoder_num_layers),
            "diff_block_size": int(args.e2d2_diff_block_size),
            "decoder_conditioning": args.e2d2_decoder_conditioning,
            "encoder_refresh": args.e2d2_encoder_refresh,
            "attention_backend": args.e2d2_attention_backend,
            "clean_compression": args.e2d2_clean_compression,
            "clean_compression_rate": int(args.e2d2_clean_compression_rate),
            "clean_qformer_num_layers": int(args.e2d2_clean_qformer_num_layers),
            "clean_qformer_use_kv_cache": False,
            "corrector_steps": int(args.e2d2_corrector_steps),
            "corrector_attention": args.e2d2_corrector_attention,
            "corrector_prefix_source": args.e2d2_corrector_prefix_source,
            "corrector_update_mode": args.e2d2_corrector_update_mode,
        },
        "validation": validation_summary,
        "results": results,
    }
    for length in lengths:
        args.sample_max_new_tokens = int(length)
        for _ in range(max(0, int(args.benchmark_warmup))):
            _ = generate_e2d2_cscar_cached(model, prompt, tokenizer, args)
            torch.cuda.synchronize(device)

        timings = []
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        memory_before = _cuda_memory_snapshot(device)
        for _ in range(max(1, int(args.benchmark_repeats))):
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            output = generate_e2d2_cscar_cached(model, prompt, tokenizer, args)
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - start
            generated_tokens = int(output.size(1) - prompt.size(1))
            timings.append(elapsed)
        memory_after = _cuda_memory_snapshot(device)

        row = {
            "length": int(length),
            "generated_tokens": generated_tokens,
            "times_sec": timings,
            "mean_sec": _mean(timings),
            "median_sec": statistics.median(timings),
            "tokens_per_sec": generated_tokens / _mean(timings),
            "kv_cache_usage": {
                **_estimate_cscar_kv_cache_usage(
                    args,
                    batch_size=prompt.size(0),
                    generated_tokens=generated_tokens,
                ),
                "cuda_memory_before": memory_before,
                "cuda_memory_after": memory_after,
                "cuda_peak_allocated_delta_bytes": max(
                    0,
                    memory_after["max_allocated_bytes"] - memory_before["allocated_bytes"],
                ),
                "cuda_peak_reserved_delta_bytes": max(
                    0,
                    memory_after["max_reserved_bytes"] - memory_before["reserved_bytes"],
                ),
            },
        }
        results.append(row)
        print_rank_0(
            f"{args.benchmark_label}: length={length}, "
            f"mean={row['mean_sec']:.4f}s, median={row['median_sec']:.4f}s, "
            f"tok/s={row['tokens_per_sec']:.2f}"
        )
        if torch.distributed.get_rank() == 0:
            _write_output(args.benchmark_output_path, payload)

    if torch.distributed.get_rank() == 0:
        _write_output(args.benchmark_output_path, payload)
        print_rank_0(f"Wrote benchmark results to {args.benchmark_output_path}")

    torch.distributed.barrier()
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
