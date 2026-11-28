#!/usr/bin/env python
"""Sample from a local Megatron E2D2-AR checkpoint.

The sampler follows nanoGPT's E2D2-AR generation recipe, but uses the
Megatron frontend's full clean/noisy streams.  For each generation step we:

1. keep a block-aligned prefix in the clean stream,
2. put residual prompt tokens plus MASKs in the current noisy block, and
3. autoregress within that block through the decoder input only.

This avoids leaking unknown tokens through the clean stream while preserving
the attention-mask shapes expected by the Megatron model.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Iterable

import torch
import torch.nn.functional as F

from megatron.core import parallel_state
from megatron.core.models.common.embeddings.rope_utils import apply_rotary_pos_emb
from megatron.core.enums import ModelType
from megatron.core.tensor_parallel.mappings import gather_from_tensor_model_parallel_region
from megatron.core.tokenizers.utils.build_tokenizer import build_tokenizer
from megatron.core.typed_torch import apply_module
from megatron.training import get_args, print_rank_0
from megatron.training.arguments import core_transformer_config_from_args
from megatron.training.checkpointing import load_checkpoint
from megatron.training.initialize import initialize_megatron
from megatron.training.training import get_model, unwrap_model

from megatron_e2d2.data import shift_right_per_block
from megatron_e2d2.masks import (
    make_causal_clean_encoder_attention_mask,
    make_causal_clean_encoder_flex_attention_mask,
    make_causal_clean_encoder_magi_attention_mask,
    make_compressed_encoder_attention_mask,
    make_compressed_encoder_flex_attention_mask,
    make_compressed_encoder_magi_attention_mask,
    make_decoder_attention_mask,
    make_decoder_causal_clean_stream_attention_mask,
    make_decoder_causal_clean_stream_bidirectional_attention_mask,
    make_decoder_causal_clean_stream_bidirectional_flex_attention_mask,
    make_decoder_causal_clean_stream_bidirectional_magi_attention_mask,
    make_decoder_causal_clean_stream_flex_attention_mask,
    make_decoder_causal_clean_stream_magi_attention_mask,
    make_decoder_clean_stream_attention_mask,
    make_decoder_clean_stream_bidirectional_attention_mask,
    make_decoder_clean_stream_bidirectional_flex_attention_mask,
    make_decoder_clean_stream_bidirectional_magi_attention_mask,
    make_decoder_clean_stream_flex_attention_mask,
    make_decoder_clean_stream_magi_attention_mask,
    make_decoder_flex_attention_mask,
    make_decoder_full_latents_attention_mask,
    make_decoder_full_latents_bidirectional_attention_mask,
    make_decoder_full_latents_bidirectional_flex_attention_mask,
    make_decoder_full_latents_bidirectional_magi_attention_mask,
    make_decoder_full_latents_flex_attention_mask,
    make_decoder_full_latents_magi_attention_mask,
    make_decoder_full_prefix_attention_mask,
    make_decoder_full_prefix_bidirectional_attention_mask,
    make_decoder_full_prefix_bidirectional_flex_attention_mask,
    make_decoder_full_prefix_bidirectional_magi_attention_mask,
    make_decoder_full_prefix_flex_attention_mask,
    make_decoder_full_prefix_magi_attention_mask,
    make_decoder_magi_attention_mask,
    make_decoder_prefix_attention_mask,
    make_decoder_prefix_bidirectional_attention_mask,
    make_decoder_prefix_bidirectional_flex_attention_mask,
    make_decoder_prefix_bidirectional_magi_attention_mask,
    make_decoder_prefix_clean_latent_attention_mask,
    make_decoder_prefix_clean_latent_bidirectional_attention_mask,
    make_decoder_prefix_clean_latent_bidirectional_flex_attention_mask,
    make_decoder_prefix_clean_latent_bidirectional_magi_attention_mask,
    make_decoder_prefix_clean_latent_flex_attention_mask,
    make_decoder_prefix_clean_latent_magi_attention_mask,
    make_decoder_prefix_flex_attention_mask,
    make_decoder_prefix_magi_attention_mask,
    make_decoder_tf_full_cross_attention_mask,
    make_decoder_tf_full_cross_flex_attention_mask,
    make_decoder_tf_full_cross_magi_attention_mask,
    make_encoder_attention_mask,
    make_encoder_flex_attention_mask,
    make_encoder_magi_attention_mask,
)
from megatron_e2d2.model import build_e2d2_model_from_args


def _add_sampling_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    e2d2 = parser.add_argument_group("E2D2 sampling model")
    e2d2.add_argument("--e2d2-diff-block-size", type=int, default=64)
    e2d2.add_argument("--e2d2-mask-token-id", type=int, default=-1)
    e2d2.add_argument("--e2d2-attention-backend", choices=["dense", "magi", "flex"], default="dense")
    e2d2.add_argument(
        "--e2d2-decoder-conditioning",
        choices=[
            "teacher_forcing",
            "teacher_forcing_full_cross",
            "self_condition",
            "ar_prefix",
            "ar_full_causal_prefix",
            "ar_prefix_with_clean_latent",
            "ar_prefix_with_full_latents",
            "ar_prefix_with_clean_stream",
            "ar_prefix_with_causal_clean_stream",
        ],
        default="teacher_forcing",
    )
    e2d2.add_argument(
        "--e2d2-mdlm-no-decoder",
        action="store_true",
        default=False,
        help=(
            "MDLM mode: skip the AR decoder; LM logits come from the "
            "bidirectional encoder states over the noisy stream. Requires "
            "--decoder-num-layers 0."
        ),
    )
    e2d2.add_argument(
        "--e2d2-clean-compression",
        choices=["none", "linear", "qformer"],
        default="none",
    )
    e2d2.add_argument("--e2d2-clean-compression-rate", type=int, default=1)
    e2d2.add_argument("--e2d2-clean-qformer-num-layers", type=int, default=1)
    e2d2.add_argument(
        "--e2d2-clean-qformer-use-kv-cache",
        action="store_true",
        help=(
            "Use block-incremental Q-Former clean-compression KV cache during "
            "cached sampling. Requires qformer compression and encoder KV cache."
        ),
    )
    e2d2.add_argument("--e2d2-corrector-steps", type=int, default=0)
    e2d2.add_argument(
        "--e2d2-corrector-attention",
        choices=["causal", "bidirectional"],
        default="bidirectional",
    )
    e2d2.add_argument(
        "--e2d2-corrector-prefix-source",
        choices=["y_pred", "clean_label"],
        default="y_pred",
        help="Training prefix source that the sampling correction mode should match.",
    )
    e2d2.add_argument(
        "--e2d2-corrector-update-mode",
        choices=["parallel", "autoregressive"],
        default="parallel",
        help="Update all block positions at once or correct token by token.",
    )
    e2d2.add_argument(
        "--e2d2-self-correction-loss-weight",
        type=float,
        default=0.0,
        help="Training compatibility no-op for shared command templates.",
    )
    e2d2.add_argument(
        "--e2d2-self-correction-weight-mode",
        choices=["mask_probability", "constant"],
        default="mask_probability",
        help="Training compatibility no-op for shared command templates.",
    )

    sample = parser.add_argument_group("sampling")
    sample.add_argument("--sample-prompt", type=str, default="Who are you?")
    sample.add_argument("--sample-prompt-file", type=str, default=None)
    sample.add_argument("--sample-num-samples", type=int, default=2)
    sample.add_argument("--sample-max-new-tokens", type=int, default=128)
    sample.add_argument("--sample-temperature", type=float, default=1.0)
    sample.add_argument("--sample-top-k", type=int, default=10)
    sample.add_argument("--sample-top-p", type=float, default=1.0)
    sample.add_argument(
        "--e2d2-parallel-decode",
        action="store_true",
        help=(
            "Confidence-mode AR-prefix refinement decodes the whole block in "
            "parallel: one decode forward per refinement step with the current "
            "noisy stream as decode prefix, all masked positions sampled at once, "
            "then ceil(n_masked/remaining_steps) highest-confidence tokens "
            "committed (terminal argmax fill for anything left). AR-prefix "
            "training attends within a block causally, so parallel decode is a "
            "deliberate train/inference mismatch isolated by this flag."
        ),
    )
    sample.add_argument(
        "--e2d2-encoder-refresh",
        choices=["block", "token", "confidence"],
        default="block",
    )
    sample.add_argument("--e2d2-confidence-refinement-steps", type=int, default=16)
    sample.add_argument("--sample-output-path", type=str, default=None)
    sample.add_argument("--sample-print-full-text", action="store_true")
    sample.add_argument("--sample-print-token-ids", action="store_true")
    sample.add_argument(
        "--sample-block-boundary-annotation",
        type=str,
        default=None,
        help="String inserted at E2D2 token block boundaries in rendered sample text.",
    )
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
        help=(
            "Use the block-local E2D2 decoder KV cache. Currently supports "
            "teacher_forcing, ar_prefix, and ar_prefix_with_clean_latent "
            "conditioning with block encoder refresh."
        ),
    )
    sample.add_argument(
        "--sample-use-encoder-kv-cache",
        action="store_true",
        help=(
            "Additionally cache E2D2 encoder clean-stream K/V by block. "
            "Requires --sample-use-kv-cache and block encoder refresh."
        ),
    )
    return parser


def _e2d2_model_provider(pre_process=True, post_process=True, config=None, **kwargs):
    del kwargs
    args = get_args()
    if args.pipeline_model_parallel_size > 1:
        raise ValueError("E2D2 sampling currently expects --pipeline-model-parallel-size 1")
    if args.e2d2_mask_token_id < 0:
        args.e2d2_mask_token_id = args.vocab_size or args.padded_vocab_size - 1
    if args.e2d2_mask_token_id >= args.padded_vocab_size:
        raise ValueError(
            f"e2d2 mask id {args.e2d2_mask_token_id} is outside padded vocab "
            f"size {args.padded_vocab_size}; pass the checkpoint's --padded-vocab-size"
        )
    _validate_clean_compression_args(args)
    _validate_correction_args(args)
    if not pre_process or not post_process:
        raise ValueError("E2D2 sampling does not support pipeline stage partial models")
    if config is None:
        config = core_transformer_config_from_args(args)
    return build_e2d2_model_from_args(args, config)


def _unwrap_single_model(model):
    unwrapped = unwrap_model(model)
    if isinstance(unwrapped, list):
        if len(unwrapped) != 1:
            raise ValueError("E2D2 sampler expects exactly one model chunk")
        return unwrapped[0]
    return unwrapped


def _build_model():
    model = get_model(_e2d2_model_provider, ModelType.encoder_or_decoder, wrap_with_ddp=False)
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

    # Some tokenizers render the first generated piece differently when decoded
    # without the prompt context. Prefer slicing the full decoded text when the
    # prompt round-trips cleanly.
    for prefix in (prompt_text, _decode(tokenizer, prompt_ids)):
        if prefix and full_text.startswith(prefix):
            return full_text[len(prefix) :]
    return _decode(tokenizer, completion_ids)


def _decode_with_block_boundaries(
    tokenizer,
    ids: list[int],
    block_size: int,
    annotation: str | None,
    *,
    start_position: int = 0,
) -> str:
    if not annotation:
        return _decode(tokenizer, ids)
    if block_size <= 0:
        raise ValueError("--e2d2-diff-block-size must be positive for boundary annotation")

    pieces: list[str] = []
    chunk: list[int] = []
    for offset, token_id in enumerate(ids):
        absolute_position = start_position + offset
        if absolute_position > 0 and absolute_position % block_size == 0:
            if chunk:
                pieces.append(_decode(tokenizer, chunk))
                chunk = []
            pieces.append(annotation)
        chunk.append(token_id)
    if chunk:
        pieces.append(_decode(tokenizer, chunk))
    return "".join(pieces)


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
    if int(args.e2d2_mask_token_id) > 0:
        candidates.append(int(args.e2d2_mask_token_id))
    if getattr(args, "vocab_size", None) is not None:
        candidates.append(int(args.vocab_size))

    candidates = [value for value in candidates if 0 < value <= logits_vocab_size]
    return min(candidates) if candidates else logits_vocab_size


def _validate_clean_compression_args(args) -> None:
    mode = args.e2d2_clean_compression
    rate = int(args.e2d2_clean_compression_rate)
    block_size = int(args.e2d2_diff_block_size)
    if rate <= 0:
        raise ValueError("--e2d2-clean-compression-rate must be positive")
    if mode == "none" and rate != 1:
        raise ValueError("--e2d2-clean-compression-rate must be 1 when compression is 'none'")
    if args.e2d2_decoder_conditioning == "ar_prefix_with_causal_clean_stream" and mode != "none":
        raise ValueError(
            "--e2d2-decoder-conditioning ar_prefix_with_causal_clean_stream "
            "requires --e2d2-clean-compression none"
        )
    if mode != "none":
        if rate > block_size:
            raise ValueError("--e2d2-clean-compression-rate must not exceed block size")
        if block_size % rate != 0:
            raise ValueError("--e2d2-diff-block-size must be divisible by compression rate")
        if int(args.seq_length) % rate != 0:
            raise ValueError("--seq-length must be divisible by compression rate")
        if int(args.e2d2_clean_qformer_num_layers) <= 0 and mode == "qformer":
            raise ValueError("--e2d2-clean-qformer-num-layers must be positive")
    if getattr(args, "e2d2_clean_qformer_use_kv_cache", False):
        if mode != "qformer":
            raise ValueError("--e2d2-clean-qformer-use-kv-cache requires qformer compression")
        if not getattr(args, "sample_use_kv_cache", False):
            raise ValueError("--e2d2-clean-qformer-use-kv-cache requires --sample-use-kv-cache")
        if not getattr(args, "sample_use_encoder_kv_cache", False):
            raise ValueError(
                "--e2d2-clean-qformer-use-kv-cache requires --sample-use-encoder-kv-cache"
            )


def _validate_correction_args(args) -> None:
    corrector_steps = int(args.e2d2_corrector_steps)
    if corrector_steps < 0:
        raise ValueError("--e2d2-corrector-steps must be non-negative")
    if float(args.e2d2_self_correction_loss_weight) < 0.0:
        raise ValueError("--e2d2-self-correction-loss-weight must be non-negative")
    if corrector_steps == 0:
        return
    if args.e2d2_corrector_update_mode == "autoregressive":
        if args.e2d2_corrector_prefix_source != "clean_label":
            raise ValueError(
                "--e2d2-corrector-update-mode autoregressive currently expects "
                "--e2d2-corrector-prefix-source clean_label"
            )
        if getattr(args, "sample_use_kv_cache", False):
            raise ValueError(
                "--e2d2-corrector-update-mode autoregressive is not supported with "
                "--sample-use-kv-cache"
            )
    elif args.e2d2_corrector_prefix_source == "clean_label":
        raise ValueError(
            "--e2d2-corrector-prefix-source clean_label requires "
            "--e2d2-corrector-update-mode autoregressive"
        )
    if args.e2d2_corrector_prefix_source == "clean_label":
        if args.e2d2_decoder_conditioning not in {
            "ar_prefix",
            "ar_full_causal_prefix",
            "ar_prefix_with_clean_latent",
            "ar_prefix_with_full_latents",
            "ar_prefix_with_clean_stream",
            "ar_prefix_with_causal_clean_stream",
        }:
            raise ValueError(
                "--e2d2-corrector-prefix-source clean_label requires "
                "--e2d2-decoder-conditioning ar_prefix, ar_full_causal_prefix, "
                "ar_prefix_with_clean_latent, ar_prefix_with_full_latents, "
                "ar_prefix_with_clean_stream, or ar_prefix_with_causal_clean_stream"
            )
        if args.e2d2_corrector_attention != "causal":
            raise ValueError(
                "--e2d2-corrector-prefix-source clean_label requires "
                "--e2d2-corrector-attention causal"
            )


def _build_masks(
    seq_len: int,
    batch_size: int,
    args,
    device: torch.device,
    cache: dict,
    *,
    clean_seq_len: int | None = None,
    noisy_position_offset: int = 0,
):
    key = (
        seq_len,
        int(args.e2d2_diff_block_size),
        batch_size if args.e2d2_attention_backend in {"magi", "flex"} else 0,
        args.e2d2_attention_backend,
        args.e2d2_decoder_conditioning,
        args.e2d2_clean_compression,
        int(args.e2d2_clean_compression_rate),
        clean_seq_len,
        noisy_position_offset,
        device.type,
        device.index,
    )
    if key in cache:
        return cache[key]

    block_size = int(args.e2d2_diff_block_size)
    compression = args.e2d2_clean_compression
    compression_rate = int(args.e2d2_clean_compression_rate)
    if args.e2d2_attention_backend == "magi":
        if args.e2d2_decoder_conditioning == "ar_prefix":
            decoder_mask = make_decoder_prefix_magi_attention_mask(
                seq_len, block_size, batch_size, device=device
            )
        elif args.e2d2_decoder_conditioning == "ar_full_causal_prefix":
            decoder_mask = make_decoder_full_prefix_magi_attention_mask(
                seq_len, block_size, batch_size, device=device
            )
        elif args.e2d2_decoder_conditioning == "ar_prefix_with_clean_latent":
            decoder_mask = make_decoder_prefix_clean_latent_magi_attention_mask(
                seq_len,
                block_size,
                int(args.e2d2_clean_compression_rate),
                batch_size,
                device=device,
            )
        elif args.e2d2_decoder_conditioning == "ar_prefix_with_full_latents":
            decoder_mask = make_decoder_full_latents_magi_attention_mask(
                seq_len,
                block_size,
                int(args.e2d2_clean_compression_rate),
                batch_size,
                device=device,
            )
        elif args.e2d2_decoder_conditioning == "ar_prefix_with_clean_stream":
            decoder_mask = make_decoder_clean_stream_magi_attention_mask(
                seq_len,
                block_size,
                int(args.e2d2_clean_compression_rate),
                batch_size,
                clean_seq_len=clean_seq_len,
                noisy_position_offset=noisy_position_offset,
                device=device,
            )
        elif args.e2d2_decoder_conditioning == "ar_prefix_with_causal_clean_stream":
            decoder_mask = make_decoder_causal_clean_stream_magi_attention_mask(
                seq_len,
                block_size,
                batch_size,
                clean_seq_len=clean_seq_len,
                noisy_position_offset=noisy_position_offset,
                device=device,
            )
        elif args.e2d2_decoder_conditioning == "teacher_forcing_full_cross":
            decoder_mask = make_decoder_tf_full_cross_magi_attention_mask(
                seq_len,
                block_size,
                int(args.e2d2_clean_compression_rate),
                batch_size,
                device=device,
            )
        else:
            decoder_mask = make_decoder_magi_attention_mask(
                seq_len, block_size, batch_size, device=device
            )
        encoder_mask = (
            make_causal_clean_encoder_magi_attention_mask(
                seq_len, block_size, batch_size, device=device
            )
            if args.e2d2_decoder_conditioning == "ar_prefix_with_causal_clean_stream"
            else (
                make_encoder_magi_attention_mask(seq_len, block_size, batch_size, device=device)
                if compression == "none"
                else make_compressed_encoder_magi_attention_mask(
                    seq_len,
                    block_size,
                    compression_rate,
                    batch_size,
                    device=device,
                )
            )
        )
        masks = (encoder_mask, decoder_mask)
    elif args.e2d2_attention_backend == "flex":
        if args.e2d2_decoder_conditioning == "ar_prefix":
            decoder_mask = make_decoder_prefix_flex_attention_mask(
                seq_len, block_size, batch_size, device=device
            )
        elif args.e2d2_decoder_conditioning == "ar_full_causal_prefix":
            decoder_mask = make_decoder_full_prefix_flex_attention_mask(
                seq_len, block_size, batch_size, device=device
            )
        elif args.e2d2_decoder_conditioning == "ar_prefix_with_clean_latent":
            decoder_mask = make_decoder_prefix_clean_latent_flex_attention_mask(
                seq_len,
                block_size,
                int(args.e2d2_clean_compression_rate),
                batch_size,
                device=device,
            )
        elif args.e2d2_decoder_conditioning == "ar_prefix_with_full_latents":
            decoder_mask = make_decoder_full_latents_flex_attention_mask(
                seq_len,
                block_size,
                int(args.e2d2_clean_compression_rate),
                batch_size,
                device=device,
            )
        elif args.e2d2_decoder_conditioning == "ar_prefix_with_clean_stream":
            decoder_mask = make_decoder_clean_stream_flex_attention_mask(
                seq_len,
                block_size,
                int(args.e2d2_clean_compression_rate),
                batch_size,
                clean_seq_len=clean_seq_len,
                noisy_position_offset=noisy_position_offset,
                device=device,
            )
        elif args.e2d2_decoder_conditioning == "ar_prefix_with_causal_clean_stream":
            decoder_mask = make_decoder_causal_clean_stream_flex_attention_mask(
                seq_len,
                block_size,
                batch_size,
                clean_seq_len=clean_seq_len,
                noisy_position_offset=noisy_position_offset,
                device=device,
            )
        elif args.e2d2_decoder_conditioning == "teacher_forcing_full_cross":
            decoder_mask = make_decoder_tf_full_cross_flex_attention_mask(
                seq_len,
                block_size,
                int(args.e2d2_clean_compression_rate),
                batch_size,
                device=device,
            )
        else:
            decoder_mask = make_decoder_flex_attention_mask(
                seq_len, block_size, batch_size, device=device
            )
        encoder_mask = (
            make_causal_clean_encoder_flex_attention_mask(
                seq_len, block_size, batch_size, device=device
            )
            if args.e2d2_decoder_conditioning == "ar_prefix_with_causal_clean_stream"
            else (
                make_encoder_flex_attention_mask(seq_len, block_size, batch_size, device=device)
                if compression == "none"
                else make_compressed_encoder_flex_attention_mask(
                    seq_len,
                    block_size,
                    compression_rate,
                    batch_size,
                    device=device,
                )
            )
        )
        masks = (encoder_mask, decoder_mask)
    else:
        if args.e2d2_decoder_conditioning == "ar_prefix":
            decoder_mask = make_decoder_prefix_attention_mask(seq_len, block_size, device=device)
        elif args.e2d2_decoder_conditioning == "ar_full_causal_prefix":
            decoder_mask = make_decoder_full_prefix_attention_mask(
                seq_len, block_size, device=device
            )
        elif args.e2d2_decoder_conditioning == "ar_prefix_with_clean_latent":
            decoder_mask = make_decoder_prefix_clean_latent_attention_mask(
                seq_len,
                block_size,
                int(args.e2d2_clean_compression_rate),
                device=device,
            )
        elif args.e2d2_decoder_conditioning == "ar_prefix_with_full_latents":
            decoder_mask = make_decoder_full_latents_attention_mask(
                seq_len,
                block_size,
                int(args.e2d2_clean_compression_rate),
                device=device,
            )
        elif args.e2d2_decoder_conditioning == "ar_prefix_with_clean_stream":
            decoder_mask = make_decoder_clean_stream_attention_mask(
                seq_len,
                block_size,
                int(args.e2d2_clean_compression_rate),
                clean_seq_len=clean_seq_len,
                noisy_position_offset=noisy_position_offset,
                device=device,
            )
        elif args.e2d2_decoder_conditioning == "ar_prefix_with_causal_clean_stream":
            decoder_mask = make_decoder_causal_clean_stream_attention_mask(
                seq_len,
                block_size,
                clean_seq_len=clean_seq_len,
                noisy_position_offset=noisy_position_offset,
                device=device,
            )
        elif args.e2d2_decoder_conditioning == "teacher_forcing_full_cross":
            decoder_mask = make_decoder_tf_full_cross_attention_mask(
                seq_len,
                block_size,
                int(args.e2d2_clean_compression_rate),
                device=device,
            )
        else:
            decoder_mask = make_decoder_attention_mask(seq_len, block_size, device=device)
        encoder_mask = (
            make_causal_clean_encoder_attention_mask(seq_len, block_size, device=device)
            if args.e2d2_decoder_conditioning == "ar_prefix_with_causal_clean_stream"
            else (
                make_encoder_attention_mask(seq_len, block_size, device=device)
                if compression == "none"
                else make_compressed_encoder_attention_mask(
                    seq_len,
                    block_size,
                    compression_rate,
                    device=device,
                )
            )
        )
        masks = (encoder_mask, decoder_mask)
    cache[key] = masks
    return masks


def _build_corrector_decoder_mask(
    seq_len: int,
    batch_size: int,
    args,
    device: torch.device,
    cache: dict,
):
    key = (
        "corrector",
        seq_len,
        int(args.e2d2_diff_block_size),
        batch_size if args.e2d2_attention_backend in {"magi", "flex"} else 0,
        args.e2d2_attention_backend,
        args.e2d2_decoder_conditioning,
        args.e2d2_corrector_attention,
        int(args.e2d2_clean_compression_rate),
        device.type,
        device.index,
    )
    if key in cache:
        return cache[key]

    block_size = int(args.e2d2_diff_block_size)
    if args.e2d2_attention_backend == "magi":
        if args.e2d2_decoder_conditioning == "ar_prefix":
            mask = (
                make_decoder_prefix_bidirectional_magi_attention_mask(
                    seq_len, block_size, batch_size, device=device
                )
                if args.e2d2_corrector_attention == "bidirectional"
                else make_decoder_prefix_magi_attention_mask(
                    seq_len, block_size, batch_size, device=device
                )
            )
        elif args.e2d2_decoder_conditioning == "ar_full_causal_prefix":
            mask = (
                make_decoder_full_prefix_bidirectional_magi_attention_mask(
                    seq_len, block_size, batch_size, device=device
                )
                if args.e2d2_corrector_attention == "bidirectional"
                else make_decoder_full_prefix_magi_attention_mask(
                    seq_len, block_size, batch_size, device=device
                )
            )
        elif args.e2d2_decoder_conditioning == "ar_prefix_with_clean_latent":
            mask = (
                make_decoder_prefix_clean_latent_bidirectional_magi_attention_mask(
                    seq_len,
                    block_size,
                    int(args.e2d2_clean_compression_rate),
                    batch_size,
                    device=device,
                )
                if args.e2d2_corrector_attention == "bidirectional"
                else make_decoder_prefix_clean_latent_magi_attention_mask(
                    seq_len,
                    block_size,
                    int(args.e2d2_clean_compression_rate),
                    batch_size,
                    device=device,
                )
            )
        elif args.e2d2_decoder_conditioning == "ar_prefix_with_full_latents":
            mask = (
                make_decoder_full_latents_bidirectional_magi_attention_mask(
                    seq_len,
                    block_size,
                    int(args.e2d2_clean_compression_rate),
                    batch_size,
                    device=device,
                )
                if args.e2d2_corrector_attention == "bidirectional"
                else make_decoder_full_latents_magi_attention_mask(
                    seq_len,
                    block_size,
                    int(args.e2d2_clean_compression_rate),
                    batch_size,
                    device=device,
                )
            )
        elif args.e2d2_decoder_conditioning == "ar_prefix_with_clean_stream":
            mask = (
                make_decoder_clean_stream_bidirectional_magi_attention_mask(
                    seq_len,
                    block_size,
                    int(args.e2d2_clean_compression_rate),
                    batch_size,
                    device=device,
                )
                if args.e2d2_corrector_attention == "bidirectional"
                else make_decoder_clean_stream_magi_attention_mask(
                    seq_len,
                    block_size,
                    int(args.e2d2_clean_compression_rate),
                    batch_size,
                    device=device,
                )
            )
        elif args.e2d2_decoder_conditioning == "ar_prefix_with_causal_clean_stream":
            mask = (
                make_decoder_causal_clean_stream_bidirectional_magi_attention_mask(
                    seq_len,
                    block_size,
                    batch_size,
                    device=device,
                )
                if args.e2d2_corrector_attention == "bidirectional"
                else make_decoder_causal_clean_stream_magi_attention_mask(
                    seq_len,
                    block_size,
                    batch_size,
                    device=device,
                )
            )
        elif args.e2d2_decoder_conditioning == "teacher_forcing_full_cross":
            mask = make_decoder_tf_full_cross_magi_attention_mask(
                seq_len,
                block_size,
                int(args.e2d2_clean_compression_rate),
                batch_size,
                device=device,
            )
        else:
            mask = make_decoder_magi_attention_mask(seq_len, block_size, batch_size, device=device)
    elif args.e2d2_attention_backend == "flex":
        if args.e2d2_decoder_conditioning == "ar_prefix":
            mask = (
                make_decoder_prefix_bidirectional_flex_attention_mask(
                    seq_len, block_size, batch_size, device=device
                )
                if args.e2d2_corrector_attention == "bidirectional"
                else make_decoder_prefix_flex_attention_mask(
                    seq_len, block_size, batch_size, device=device
                )
            )
        elif args.e2d2_decoder_conditioning == "ar_full_causal_prefix":
            mask = (
                make_decoder_full_prefix_bidirectional_flex_attention_mask(
                    seq_len, block_size, batch_size, device=device
                )
                if args.e2d2_corrector_attention == "bidirectional"
                else make_decoder_full_prefix_flex_attention_mask(
                    seq_len, block_size, batch_size, device=device
                )
            )
        elif args.e2d2_decoder_conditioning == "ar_prefix_with_clean_latent":
            mask = (
                make_decoder_prefix_clean_latent_bidirectional_flex_attention_mask(
                    seq_len,
                    block_size,
                    int(args.e2d2_clean_compression_rate),
                    batch_size,
                    device=device,
                )
                if args.e2d2_corrector_attention == "bidirectional"
                else make_decoder_prefix_clean_latent_flex_attention_mask(
                    seq_len,
                    block_size,
                    int(args.e2d2_clean_compression_rate),
                    batch_size,
                    device=device,
                )
            )
        elif args.e2d2_decoder_conditioning == "ar_prefix_with_full_latents":
            mask = (
                make_decoder_full_latents_bidirectional_flex_attention_mask(
                    seq_len,
                    block_size,
                    int(args.e2d2_clean_compression_rate),
                    batch_size,
                    device=device,
                )
                if args.e2d2_corrector_attention == "bidirectional"
                else make_decoder_full_latents_flex_attention_mask(
                    seq_len,
                    block_size,
                    int(args.e2d2_clean_compression_rate),
                    batch_size,
                    device=device,
                )
            )
        elif args.e2d2_decoder_conditioning == "ar_prefix_with_clean_stream":
            mask = (
                make_decoder_clean_stream_bidirectional_flex_attention_mask(
                    seq_len,
                    block_size,
                    int(args.e2d2_clean_compression_rate),
                    batch_size,
                    device=device,
                )
                if args.e2d2_corrector_attention == "bidirectional"
                else make_decoder_clean_stream_flex_attention_mask(
                    seq_len,
                    block_size,
                    int(args.e2d2_clean_compression_rate),
                    batch_size,
                    device=device,
                )
            )
        elif args.e2d2_decoder_conditioning == "ar_prefix_with_causal_clean_stream":
            mask = (
                make_decoder_causal_clean_stream_bidirectional_flex_attention_mask(
                    seq_len,
                    block_size,
                    batch_size,
                    device=device,
                )
                if args.e2d2_corrector_attention == "bidirectional"
                else make_decoder_causal_clean_stream_flex_attention_mask(
                    seq_len,
                    block_size,
                    batch_size,
                    device=device,
                )
            )
        elif args.e2d2_decoder_conditioning == "teacher_forcing_full_cross":
            mask = make_decoder_tf_full_cross_flex_attention_mask(
                seq_len,
                block_size,
                int(args.e2d2_clean_compression_rate),
                batch_size,
                device=device,
            )
        else:
            mask = make_decoder_flex_attention_mask(seq_len, block_size, batch_size, device=device)
    else:
        if args.e2d2_decoder_conditioning == "ar_prefix":
            mask = (
                make_decoder_prefix_bidirectional_attention_mask(seq_len, block_size, device=device)
                if args.e2d2_corrector_attention == "bidirectional"
                else make_decoder_prefix_attention_mask(seq_len, block_size, device=device)
            )
        elif args.e2d2_decoder_conditioning == "ar_full_causal_prefix":
            mask = (
                make_decoder_full_prefix_bidirectional_attention_mask(
                    seq_len, block_size, device=device
                )
                if args.e2d2_corrector_attention == "bidirectional"
                else make_decoder_full_prefix_attention_mask(seq_len, block_size, device=device)
            )
        elif args.e2d2_decoder_conditioning == "ar_prefix_with_clean_latent":
            mask = (
                make_decoder_prefix_clean_latent_bidirectional_attention_mask(
                    seq_len,
                    block_size,
                    int(args.e2d2_clean_compression_rate),
                    device=device,
                )
                if args.e2d2_corrector_attention == "bidirectional"
                else make_decoder_prefix_clean_latent_attention_mask(
                    seq_len,
                    block_size,
                    int(args.e2d2_clean_compression_rate),
                    device=device,
                )
            )
        elif args.e2d2_decoder_conditioning == "ar_prefix_with_full_latents":
            mask = (
                make_decoder_full_latents_bidirectional_attention_mask(
                    seq_len,
                    block_size,
                    int(args.e2d2_clean_compression_rate),
                    device=device,
                )
                if args.e2d2_corrector_attention == "bidirectional"
                else make_decoder_full_latents_attention_mask(
                    seq_len,
                    block_size,
                    int(args.e2d2_clean_compression_rate),
                    device=device,
                )
            )
        elif args.e2d2_decoder_conditioning == "ar_prefix_with_clean_stream":
            mask = (
                make_decoder_clean_stream_bidirectional_attention_mask(
                    seq_len,
                    block_size,
                    int(args.e2d2_clean_compression_rate),
                    device=device,
                )
                if args.e2d2_corrector_attention == "bidirectional"
                else make_decoder_clean_stream_attention_mask(
                    seq_len,
                    block_size,
                    int(args.e2d2_clean_compression_rate),
                    device=device,
                )
            )
        elif args.e2d2_decoder_conditioning == "ar_prefix_with_causal_clean_stream":
            mask = (
                make_decoder_causal_clean_stream_bidirectional_attention_mask(
                    seq_len,
                    block_size,
                    device=device,
                )
                if args.e2d2_corrector_attention == "bidirectional"
                else make_decoder_causal_clean_stream_attention_mask(
                    seq_len,
                    block_size,
                    device=device,
                )
            )
        elif args.e2d2_decoder_conditioning == "teacher_forcing_full_cross":
            mask = make_decoder_tf_full_cross_attention_mask(
                seq_len,
                block_size,
                int(args.e2d2_clean_compression_rate),
                device=device,
            )
        else:
            mask = make_decoder_attention_mask(seq_len, block_size, device=device)
    cache[key] = mask
    return mask


def _encode_for_decode(model, clean, noisy, encoder_mask, args):
    if args.e2d2_decoder_conditioning in {
        "ar_prefix_with_clean_latent",
        "ar_prefix_with_full_latents",
        "ar_prefix_with_clean_stream",
        "ar_prefix_with_causal_clean_stream",
        "teacher_forcing_full_cross",
    }:
        return model._encode_streams(
            clean_input_ids=clean,
            noisy_input_ids=noisy,
            encoder_attention_mask=encoder_mask,
        )
    return None, model._encode(
        clean_input_ids=clean,
        noisy_input_ids=noisy,
        encoder_attention_mask=encoder_mask,
    )


def _decode_logits(
    model,
    decoder_input,
    encoder_hidden_states,
    decoder_mask,
    prefix_input=None,
    clean_encoder_hidden_states=None,
    noisy_position_offset: int = 0,
):
    decoder_hidden_states = model._decode(
        decoder_input_ids=decoder_input,
        encoder_hidden_states=encoder_hidden_states,
        decoder_attention_mask=decoder_mask,
        prefix_input_ids=prefix_input,
        clean_encoder_hidden_states=clean_encoder_hidden_states,
        noisy_position_offset=noisy_position_offset,
    )
    if model.e2d2_config.decoder_conditioning in {
        "ar_prefix_with_clean_stream",
        "ar_prefix_with_causal_clean_stream",
    }:
        if clean_encoder_hidden_states is None:
            raise ValueError("clean-stream decoding requires clean_encoder_hidden_states")
        decoder_hidden_states = decoder_hidden_states[clean_encoder_hidden_states.size(0) :]
    output_weight = model.shared_embedding_or_output_weight()
    logits = model.lm_head(decoder_hidden_states, word_embeddings_weight=output_weight)
    logits = logits.transpose(0, 1).contiguous()
    if parallel_state.get_tensor_model_parallel_world_size() > 1:
        logits = gather_from_tensor_model_parallel_region(logits)
    return logits


def _linear_output(module, hidden_states: torch.Tensor) -> torch.Tensor:
    output = apply_module(module)(hidden_states)
    if isinstance(output, tuple):
        return output[0]
    return output


def _embed_position_range(model, token_ids: torch.Tensor, position_start: int) -> torch.Tensor:
    position_ids = torch.arange(
        int(position_start),
        int(position_start) + token_ids.size(1),
        dtype=torch.long,
        device=token_ids.device,
    ).unsqueeze(0)
    position_ids = position_ids.expand_as(token_ids)
    return model.embedding(input_ids=token_ids, position_ids=position_ids)


def _embed_single_position(model, token_ids: torch.Tensor, position: int) -> torch.Tensor:
    return _embed_position_range(model, token_ids, position)


def _project_self_attention_qkv(attention, hidden_states: torch.Tensor):
    qkv = attention.get_query_key_value_tensors(
        hidden_states,
        key_value_states=None,
        output_gate=attention.config.attention_output_gate,
        split_qkv=True,
    )
    if attention.config.attention_output_gate:
        raise ValueError("E2D2 encoder KV cache does not support attention_output_gate.")
    return qkv


def _project_cross_attention_kv(attention, key_value_states: torch.Tensor):
    mixed_kv = _linear_output(attention.linear_kv, key_value_states)
    new_shape = mixed_kv.size()[:-1] + (
        attention.num_attention_heads_per_partition,
        2 * attention.hidden_size_per_attention_head,
    )
    mixed_kv = mixed_kv.view(*new_shape)
    return mixed_kv.chunk(2, dim=-1)


def _project_cross_attention_q(attention, hidden_states: torch.Tensor) -> torch.Tensor:
    query = _linear_output(attention.linear_q, hidden_states)
    new_shape = query.size()[:-1] + (
        attention.num_attention_heads_per_partition,
        attention.hidden_size_per_attention_head,
    )
    return query.view(*new_shape)


def _apply_rope(model, tensor: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    return apply_rotary_pos_emb(
        tensor,
        freqs,
        config=model.config,
        cp_group=model.pg_collection.cp,
    )


def _apply_rope_unfused(model, tensor: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    original_apply_rope_fusion = model.config.apply_rope_fusion
    model.config.apply_rope_fusion = False
    try:
        return _apply_rope(model, tensor, freqs)
    finally:
        model.config.apply_rope_fusion = original_apply_rope_fusion


def _dense_attention_from_megatron_mask(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
) -> torch.Tensor:
    q = query.permute(1, 2, 0, 3).contiguous()
    k = key.permute(1, 2, 0, 3).contiguous()
    v = value.permute(1, 2, 0, 3).contiguous()
    attn_bias = None
    if attention_mask is not None:
        # Megatron boolean masks use True=masked; SDPA accepts additive masks directly.
        attn_bias = torch.zeros(attention_mask.shape, dtype=q.dtype, device=q.device)
        attn_bias = attn_bias.masked_fill(attention_mask, float("-inf"))
    output = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, dropout_p=0.0)
    output = output.permute(2, 0, 1, 3).contiguous()
    return output.view(output.size(0), output.size(1), -1)


def _init_e2d2_encoder_cache(model) -> dict:
    num_layers = len(model.encoder.layers)
    return {
        "cached_len": 0,
        "tokens": None,
        "clean_hidden_states": None,
        "layer_keys": [None] * num_layers,
        "layer_values": [None] * num_layers,
    }


def _reset_e2d2_encoder_cache(cache: dict) -> None:
    for key in ("cached_len", "tokens", "clean_hidden_states"):
        cache[key] = 0 if key == "cached_len" else None
    for idx in range(len(cache["layer_keys"])):
        cache["layer_keys"][idx] = None
        cache["layer_values"][idx] = None


def _encoder_layer_forward_cached(
    model,
    layer,
    hidden_states: torch.Tensor,
    *,
    cached_key: torch.Tensor | None,
    cached_value: torch.Tensor | None,
    position_start: int,
    base_rope: torch.Tensor | None,
    rope: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    normed_hidden = apply_module(layer.input_layernorm)(hidden_states)
    if isinstance(normed_hidden, tuple):
        normed_hidden, residual = normed_hidden
    else:
        residual = hidden_states
    if layer.config.fp32_residual_connection:
        residual = residual.float()

    attention = layer.self_attention
    query, key, value = _project_self_attention_qkv(attention, normed_hidden)
    if rope is None and base_rope is not None:
        rope = base_rope[position_start : position_start + hidden_states.size(0)]
    if rope is not None:
        query = _apply_rope(model, query, rope)
        key = _apply_rope(model, key, rope)

    full_key = key if cached_key is None else torch.cat([cached_key, key], dim=0)
    full_value = value if cached_value is None else torch.cat([cached_value, value], dim=0)
    context_layer = _dense_attention_from_megatron_mask(
        query,
        full_key,
        full_value,
        attention_mask=None,
    )
    attention_output_with_bias = attention.linear_proj(context_layer)

    with layer.bias_dropout_add_exec_handler():
        hidden_states = layer.self_attn_bda(layer.training, layer.config.bias_dropout_fusion)(
            attention_output_with_bias, residual, layer.hidden_dropout
        )
    hidden_states = layer._forward_mlp(hidden_states)
    return hidden_states, key, value


def _extend_e2d2_encoder_clean_cache(
    model,
    cache: dict,
    clean_prefix_ids: torch.Tensor,
    *,
    block_size: int,
    qformer_cache: dict | None = None,
) -> None:
    compression = model.e2d2_config.clean_compression
    compression_rate = int(model.e2d2_config.clean_compression_rate)
    if compression == "qformer" and qformer_cache is None:
        raise ValueError("Q-Former encoder cache extension requires a Q-Former cache.")
    if compression not in {"none", "qformer"}:
        raise ValueError("Encoder KV-cache sampling is supported only for none or qformer compression.")

    target_len = clean_prefix_ids.size(1)
    cached_len = int(cache["cached_len"])
    if target_len < cached_len:
        _reset_e2d2_encoder_cache(cache)
        if qformer_cache is not None:
            model._reset_clean_compression_cache(qformer_cache)
        cached_len = 0
    if cached_len > 0 and not torch.equal(cache["tokens"], clean_prefix_ids[:, :cached_len]):
        # The generation window slid or the prefix changed; cached positions are no longer valid.
        _reset_e2d2_encoder_cache(cache)
        if qformer_cache is not None:
            model._reset_clean_compression_cache(qformer_cache)
        cached_len = 0

    while cached_len < target_len:
        block_end = min(cached_len + block_size, target_len)
        if block_end - cached_len != block_size:
            raise ValueError("Encoder clean-cache extension expects full clean blocks.")
        clean_block_hidden = _embed_position_range(
            model,
            clean_prefix_ids[:, cached_len:block_end],
            cached_len,
        )
        if compression == "qformer":
            hidden_states = model._compress_clean_incremental(
                clean_block_hidden,
                qformer_cache,
                pos_offset=cached_len,
            )
            rope_positions = torch.arange(
                cached_len,
                block_end,
                compression_rate,
                dtype=torch.long,
                device=clean_prefix_ids.device,
            )
        else:
            hidden_states = clean_block_hidden
            rope_positions = torch.arange(
                cached_len,
                block_end,
                dtype=torch.long,
                device=clean_prefix_ids.device,
            )
        base_rope = model._rope(block_end) if model.position_embedding_type == "rope" else None
        rope = base_rope[rope_positions] if base_rope is not None else None

        for layer_idx, layer in enumerate(model.encoder.layers):
            hidden_states, key, value = _encoder_layer_forward_cached(
                model,
                layer,
                hidden_states,
                cached_key=cache["layer_keys"][layer_idx],
                cached_value=cache["layer_values"][layer_idx],
                position_start=cached_len,
                base_rope=base_rope,
                rope=rope,
            )
            cache["layer_keys"][layer_idx] = (
                key
                if cache["layer_keys"][layer_idx] is None
                else torch.cat([cache["layer_keys"][layer_idx], key], dim=0)
            )
            cache["layer_values"][layer_idx] = (
                value
                if cache["layer_values"][layer_idx] is None
                else torch.cat([cache["layer_values"][layer_idx], value], dim=0)
            )

        clean_hidden_states = hidden_states
        if model.encoder.final_layernorm is not None:
            clean_hidden_states = apply_module(model.encoder.final_layernorm)(clean_hidden_states)
        cache["clean_hidden_states"] = (
            clean_hidden_states
            if cache["clean_hidden_states"] is None
            else torch.cat([cache["clean_hidden_states"], clean_hidden_states], dim=0)
        )
        cache["tokens"] = (
            clean_prefix_ids[:, :block_end].contiguous()
            if cache["tokens"] is None
            else torch.cat([cache["tokens"], clean_prefix_ids[:, cached_len:block_end]], dim=1)
        )
        cache["cached_len"] = block_end
        cached_len = block_end


def _encode_current_noisy_with_encoder_cache(
    model,
    clean: torch.Tensor,
    noisy: torch.Tensor,
    *,
    block_start: int,
    block_size: int,
    encoder_cache: dict,
    qformer_cache: dict | None = None,
) -> torch.Tensor:
    _extend_e2d2_encoder_clean_cache(
        model,
        encoder_cache,
        clean[:, :block_start],
        block_size=block_size,
        qformer_cache=qformer_cache,
    )

    hidden_states = _embed_position_range(
        model,
        noisy[:, block_start : block_start + block_size],
        block_start,
    )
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


def _clean_encoder_hidden_from_cache(cache: dict) -> torch.Tensor | None:
    return cache["clean_hidden_states"]


def _build_e2d2_decoder_static_cache(
    model,
    context_hidden_states: torch.Tensor,
    seq_len: int,
    *,
    context_start: int = 0,
    context_rope_positions: torch.Tensor | None = None,
    clean_len: int | None = None,
    clean_context_len: int | None = None,
):
    base_rope = model._rope(seq_len) if model.position_embedding_type == "rope" else None
    layer_caches = []
    context_len = context_hidden_states.size(0)
    for layer in model.decoder.layers:
        attention = layer.cross_attention
        context_key, context_value = _project_cross_attention_kv(attention, context_hidden_states)
        if base_rope is not None:
            apply_rope_fn = _apply_rope_unfused if context_rope_positions is not None else _apply_rope
            context_key = apply_rope_fn(
                model,
                context_key,
                (
                    base_rope[context_rope_positions].contiguous()
                    if context_rope_positions is not None
                    else base_rope[context_start : context_start + context_len]
                ),
            )
        layer_caches.append(
            {
                "context_key": context_key,
                "context_value": context_value,
                "context_start": int(context_start),
                "context_len": int(context_len),
                "clean_len": clean_len,
                "clean_context_len": clean_context_len,
                "prefix_keys": [],
                "prefix_values": [],
                "decoder_keys": [],
                "decoder_values": [],
            }
        )
    return layer_caches, base_rope


def _append_prefix_token_to_decoder_cache(
    model,
    layer_caches: list[dict],
    token_ids: torch.Tensor,
    *,
    position: int,
    base_rope: torch.Tensor | None,
) -> None:
    prefix_hidden = _embed_single_position(model, token_ids, position)
    for layer, cache in zip(model.decoder.layers, layer_caches):
        attention = layer.cross_attention
        prefix_key, prefix_value = _project_cross_attention_kv(attention, prefix_hidden)
        if base_rope is not None:
            position_rope = base_rope[position : position + 1]
            prefix_key = _apply_rope(model, prefix_key, position_rope)
        cache["prefix_keys"].append(prefix_key)
        cache["prefix_values"].append(prefix_value)


def _decode_one_e2d2_token_cached(
    model,
    hidden_states: torch.Tensor,
    *,
    position: int,
    block_start: int,
    seq_len: int,
    decoder_mask: torch.Tensor,
    layer_caches: list[dict],
    base_rope: torch.Tensor | None,
) -> torch.Tensor:
    for layer, cache in zip(model.decoder.layers, layer_caches):
        normed_decoder = apply_module(layer.input_layernorm)(hidden_states)
        if isinstance(normed_decoder, tuple):
            normed_decoder, residual = normed_decoder
        else:
            residual = hidden_states
        if layer.config.fp32_residual_connection:
            residual = residual.float()

        attention = layer.cross_attention
        query = _project_cross_attention_q(attention, normed_decoder)
        decoder_key, decoder_value = _project_cross_attention_kv(attention, normed_decoder)
        if base_rope is not None:
            position_rope = base_rope[position : position + 1]
            query = _apply_rope(model, query, position_rope)
            decoder_key = _apply_rope(model, decoder_key, position_rope)

        cache["decoder_keys"].append(decoder_key)
        cache["decoder_values"].append(decoder_value)
        if cache["clean_len"] is None:
            key_parts = [cache["context_key"], *cache["decoder_keys"]]
            value_parts = [cache["context_value"], *cache["decoder_values"]]
            mask_parts = [
                decoder_mask[
                    :,
                    :,
                    position : position + 1,
                    cache["context_start"] : cache["context_start"] + cache["context_len"],
                ],
                decoder_mask[
                    :,
                    :,
                    position : position + 1,
                    seq_len + block_start : seq_len + position + 1,
                ],
            ]
        else:
            clean_len = int(cache["clean_len"])
            clean_context_len = int(cache["clean_context_len"] or 0)
            prefix_len = len(cache["prefix_keys"])
            decoder_len = len(cache["decoder_keys"])
            key_parts = [
                cache["context_key"],
                *cache["prefix_keys"],
                *cache["decoder_keys"],
            ]
            value_parts = [
                cache["context_value"],
                *cache["prefix_values"],
                *cache["decoder_values"],
            ]
            mask_parts = [
                decoder_mask[:, :, position : position + 1, 0:clean_context_len],
                decoder_mask[
                    :,
                    :,
                    position : position + 1,
                    clean_len + block_start : clean_len + block_start + prefix_len,
                ],
                decoder_mask[
                    :,
                    :,
                    position : position + 1,
                    clean_len + seq_len + block_start : clean_len + seq_len + block_start + decoder_len,
                ],
            ]
        key = torch.cat(key_parts, dim=0)
        value = torch.cat(value_parts, dim=0)
        mask = torch.cat(mask_parts, dim=-1)
        context_layer = _dense_attention_from_megatron_mask(query, key, value, mask)
        attention_output_with_bias = attention.linear_proj(context_layer)

        with layer.bias_dropout_add_exec_handler():
            hidden_states = layer.cross_attn_bda(layer.training, layer.config.bias_dropout_fusion)(
                attention_output_with_bias, residual, layer.hidden_dropout
            )
        hidden_states = layer._forward_mlp(hidden_states)

    if model.decoder.final_layernorm is not None:
        hidden_states = apply_module(model.decoder.final_layernorm)(hidden_states)
    return hidden_states


def _cached_e2d2_step_logits(model, hidden_states: torch.Tensor) -> torch.Tensor:
    output_weight = model.shared_embedding_or_output_weight()
    logits = model.lm_head(hidden_states, word_embeddings_weight=output_weight)
    logits = logits.transpose(0, 1).contiguous()
    if parallel_state.get_tensor_model_parallel_world_size() > 1:
        logits = gather_from_tensor_model_parallel_region(logits)
    return logits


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


def _sample_token_with_confidence(
    logits: torch.Tensor,
    *,
    temperature: float,
    top_k: int,
    top_p: float,
    valid_vocab_size: int,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    if temperature < 0.0:
        raise ValueError("--sample-temperature must be non-negative")

    logits = logits.float()
    if valid_vocab_size < logits.size(-1):
        logits[:, valid_vocab_size:] = float("-inf")

    if temperature == 0.0:
        token = torch.argmax(logits, dim=-1, keepdim=True)
        probs = torch.softmax(logits, dim=-1)
        confidence = probs.gather(dim=-1, index=token).squeeze(-1)
        return token, confidence

    logits = logits / max(temperature, 1e-6)
    if top_k > 0:
        threshold, _ = torch.topk(logits, min(top_k, logits.size(-1)), dim=-1)
        logits = logits.masked_fill(logits < threshold[:, [-1]], float("-inf"))
    logits = _apply_top_p(logits, top_p)
    probs = torch.softmax(logits, dim=-1)
    token = torch.multinomial(probs, num_samples=1, generator=generator)
    confidence = probs.gather(dim=-1, index=token).squeeze(-1)
    return token, confidence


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


def _sample_token_with_confidence_synced(
    logits: torch.Tensor, generator: torch.Generator, args, valid_vocab_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    tp_world_size = parallel_state.get_tensor_model_parallel_world_size()
    is_tp_src = parallel_state.get_tensor_model_parallel_rank() == 0

    if tp_world_size == 1 or is_tp_src:
        token, confidence = _sample_token_with_confidence(
            logits,
            temperature=float(args.sample_temperature),
            top_k=int(args.sample_top_k),
            top_p=float(args.sample_top_p),
            valid_vocab_size=valid_vocab_size,
            generator=generator,
        )
    else:
        token = torch.empty((logits.size(0), 1), dtype=torch.long, device=logits.device)
        confidence = torch.empty((logits.size(0),), dtype=torch.float32, device=logits.device)

    if tp_world_size > 1:
        src_rank = parallel_state.get_tensor_model_parallel_src_rank()
        group = parallel_state.get_tensor_model_parallel_group()
        torch.distributed.broadcast(token, src=src_rank, group=group)
        torch.distributed.broadcast(confidence, src=src_rank, group=group)
    return token, confidence


def _refine_block_confidence_parallel(
    encode_current_noisy,
    decode_current_logits,
    select_step_logits,
    noisy: torch.Tensor,
    active_mask: torch.Tensor,
    decoder_input: torch.Tensor,
    *,
    block_start: int,
    residual: int,
    block_size: int,
    device: torch.device,
    generator: torch.Generator,
    tokenizer,
    args,
    valid_vocab_size: int | None,
) -> int | None:
    """Refine the current block with fully parallel decode.

    Each refinement step runs one decode forward over the whole block (the
    current noisy stream is the decode prefix), samples every masked position
    at once and commits the ceil(n_masked / remaining_steps) highest-confidence
    tokens; committed positions stay fixed, the rest go back in masked.  Any
    positions left after the final step are argmax-filled from one extra
    forward.  Mutates ``noisy`` and ``active_mask`` in place and returns the
    (possibly inferred) valid vocab size.
    """
    bsz = noisy.size(0)
    offsets = list(range(residual, block_size))
    block_slice = slice(block_start + residual, block_start + block_size)
    steps = max(1, int(args.e2d2_confidence_refinement_steps))

    def block_step_logits():
        logits = decode_current_logits(
            decoder_input, encoder_hidden_states, noisy, clean_encoder_hidden_states
        )
        block_logits = torch.stack(
            [select_step_logits(logits, offset) for offset in offsets], dim=1
        ).float()
        if valid_vocab_size is not None and valid_vocab_size < block_logits.size(-1):
            block_logits[..., valid_vocab_size:] = float("-inf")
        block_logits[:, :, int(args.e2d2_mask_token_id)] = float("-inf")
        return block_logits

    for step_idx in range(steps):
        if not bool(active_mask.any()):
            break
        clean_encoder_hidden_states, encoder_hidden_states = encode_current_noisy()
        block_logits = block_step_logits()
        if valid_vocab_size is None:
            valid_vocab_size = _infer_valid_vocab_size(args, tokenizer, block_logits.size(-1))
            if valid_vocab_size < block_logits.size(-1):
                block_logits[..., valid_vocab_size:] = float("-inf")
        sampled_token, pos_confidence = _sample_mdlm_positions(
            block_logits, generator, args, valid_vocab_size
        )
        proposal = noisy.clone()
        proposal[:, block_slice] = torch.where(
            active_mask[:, residual:], sampled_token, noisy[:, block_slice]
        )
        confidence = torch.full(
            (bsz, block_size), float("-inf"), dtype=torch.float32, device=device
        )
        confidence[:, residual:] = pos_confidence
        confidence = confidence.masked_fill(~active_mask, float("-inf"))

        remaining_steps = steps - step_idx
        for row_idx in range(bsz):
            positions = active_mask[row_idx].nonzero(as_tuple=False).flatten()
            if positions.numel() == 0:
                continue
            fill_count = max(1, math.ceil(positions.numel() / remaining_steps))
            chosen_rel = torch.topk(
                confidence[row_idx, positions],
                k=min(fill_count, positions.numel()),
            ).indices
            chosen_pos = positions[chosen_rel]
            noisy[row_idx, block_start + chosen_pos] = proposal[
                row_idx, block_start + chosen_pos
            ]
            active_mask[row_idx, chosen_pos] = False

    if bool(active_mask.any()):
        clean_encoder_hidden_states, encoder_hidden_states = encode_current_noisy()
        tok = torch.argmax(block_step_logits(), dim=-1)
        fill = active_mask[:, residual:]
        noisy[:, block_slice] = torch.where(fill, tok, noisy[:, block_slice])
        active_mask[:, residual:] = False

    return valid_vocab_size


def _correct_current_block(
    model,
    clean: torch.Tensor,
    noisy: torch.Tensor,
    decoder_input: torch.Tensor,
    encoder_mask,
    *,
    block_start: int,
    residual: int,
    tokenizer,
    args,
    masks_cache: dict,
    generator: torch.Generator,
    valid_vocab_size: int | None,
) -> int | None:
    corrector_steps = max(0, int(getattr(args, "e2d2_corrector_steps", 0)))
    if corrector_steps == 0:
        return valid_vocab_size

    block_size = int(args.e2d2_diff_block_size)
    mask_token_id = int(args.e2d2_mask_token_id)
    batch_size = noisy.size(0)
    seq_len = noisy.size(1)
    corrector_mask = _build_corrector_decoder_mask(
        seq_len, batch_size, args, noisy.device, masks_cache
    )

    for _ in range(corrector_steps):
        clean_encoder_hidden_states, encoder_hidden_states = _encode_for_decode(
            model,
            clean,
            noisy,
            encoder_mask,
            args,
        )
        if args.e2d2_decoder_conditioning in {"teacher_forcing", "teacher_forcing_full_cross"}:
            correction_decoder_input = shift_right_per_block(noisy, block_size, mask_token_id)
        else:
            correction_decoder_input = decoder_input
        logits = _decode_logits(
            model,
            correction_decoder_input,
            encoder_hidden_states,
            corrector_mask,
            prefix_input=noisy,
            clean_encoder_hidden_states=clean_encoder_hidden_states,
        )
        block_logits = logits[:, block_start : block_start + block_size, :].float()
        if valid_vocab_size is None:
            valid_vocab_size = _infer_valid_vocab_size(args, tokenizer, block_logits.size(-1))
        if valid_vocab_size < block_logits.size(-1):
            block_logits[:, :, valid_vocab_size:] = float("-inf")
        block_logits[:, :, mask_token_id] = float("-inf")

        sampled = _sample_token_synced(
            block_logits.reshape(batch_size * block_size, -1),
            generator,
            args,
            valid_vocab_size,
        ).view(batch_size, block_size)
        if residual < block_size:
            noisy[:, block_start + residual : block_start + block_size] = sampled[:, residual:]

    return valid_vocab_size


def _correct_current_block_autoregressive(
    model,
    clean: torch.Tensor,
    noisy: torch.Tensor,
    decoder_input: torch.Tensor,
    encoder_mask,
    *,
    block_start: int,
    residual: int,
    tokenizer,
    args,
    masks_cache: dict,
    generator: torch.Generator,
    valid_vocab_size: int | None,
) -> int | None:
    corrector_steps = max(0, int(getattr(args, "e2d2_corrector_steps", 0)))
    if corrector_steps == 0:
        return valid_vocab_size

    block_size = int(args.e2d2_diff_block_size)
    mask_token_id = int(args.e2d2_mask_token_id)
    batch_size = noisy.size(0)
    seq_len = noisy.size(1)
    corrector_mask = _build_corrector_decoder_mask(
        seq_len, batch_size, args, noisy.device, masks_cache
    )

    for _ in range(corrector_steps):
        step_noisy = noisy.clone()
        clean_encoder_hidden_states, encoder_hidden_states = _encode_for_decode(
            model,
            clean,
            step_noisy,
            encoder_mask,
            args,
        )
        for offset in range(residual, block_size):
            logits = _decode_logits(
                model,
                decoder_input,
                encoder_hidden_states,
                corrector_mask,
                prefix_input=noisy,
                clean_encoder_hidden_states=clean_encoder_hidden_states,
            )
            step_logits = logits[:, block_start + offset, :].float()
            if valid_vocab_size is None:
                valid_vocab_size = _infer_valid_vocab_size(args, tokenizer, step_logits.size(-1))
            if valid_vocab_size < step_logits.size(-1):
                step_logits[:, valid_vocab_size:] = float("-inf")
            step_logits[:, mask_token_id] = float("-inf")
            token = _sample_token_synced(step_logits, generator, args, valid_vocab_size)
            noisy[:, block_start + offset] = token.squeeze(1)

    return valid_vocab_size


@torch.inference_mode()
def generate_e2d2(model, prompt: torch.Tensor, tokenizer, args) -> torch.Tensor:
    if getattr(args, "e2d2_clean_qformer_use_kv_cache", False) and not getattr(
        args, "sample_use_kv_cache", False
    ):
        raise ValueError("--e2d2-clean-qformer-use-kv-cache requires --sample-use-kv-cache")
    if (
        getattr(args, "sample_use_kv_cache", False)
        and args.e2d2_decoder_conditioning
        in {
            "ar_prefix_with_full_latents",
            "ar_prefix_with_clean_stream",
            "ar_prefix_with_causal_clean_stream",
        }
    ):
        raise ValueError(
            f"Cached {args.e2d2_decoder_conditioning} generation is not supported yet; "
            "use non-cached sampling."
        )
    if (
        getattr(args, "sample_use_kv_cache", False)
        and args.e2d2_decoder_conditioning == "teacher_forcing_full_cross"
    ):
        raise ValueError(
            "Cached teacher_forcing_full_cross generation is not supported yet; "
            "use non-cached sampling."
        )
    if getattr(args, "e2d2_parallel_decode", False):
        if args.e2d2_decoder_conditioning in {"teacher_forcing", "teacher_forcing_full_cross"}:
            raise ValueError(
                "--e2d2-parallel-decode applies to AR-prefix conditioning, not "
                f"{args.e2d2_decoder_conditioning}"
            )
        if args.e2d2_encoder_refresh != "confidence":
            raise ValueError("--e2d2-parallel-decode requires --e2d2-encoder-refresh confidence")
        if getattr(args, "sample_use_kv_cache", False):
            raise ValueError("--e2d2-parallel-decode does not support the KV-cache path")

    if getattr(args, "sample_use_kv_cache", False):
        return generate_e2d2_cached(model, prompt, tokenizer, args)
    if getattr(args, "sample_use_encoder_kv_cache", False):
        raise ValueError("--sample-use-encoder-kv-cache requires --sample-use-kv-cache")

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
    encoder_refresh = args.e2d2_encoder_refresh
    confidence_steps = max(1, int(args.e2d2_confidence_refinement_steps))
    masks_cache: dict = {}
    generator = torch.Generator(device=device)
    generator.manual_seed(int(args.seed))

    out = prompt
    valid_vocab_size = None

    for _ in range(n_blocks):
        x0 = out[:, -max_prefix_len:] if max_prefix_len > 0 else out[:, :0]
        curr_len = x0.size(1)
        aligned_len = (curr_len // block_size) * block_size
        residual = curr_len - aligned_len
        seq_len = aligned_len + block_size
        block_start = aligned_len

        clean = torch.full(
            (batch_size, seq_len), mask_token_id, dtype=torch.long, device=device
        )
        noisy = torch.full_like(clean, mask_token_id)
        decoder_input = torch.full_like(clean, mask_token_id)

        if aligned_len > 0:
            prefix = x0[:, :aligned_len]
            clean[:, :aligned_len] = prefix
            noisy[:, :aligned_len] = prefix

        if residual > 0:
            residual_tokens = x0[:, aligned_len:]
            clean[:, block_start : block_start + residual] = residual_tokens
            noisy[:, block_start : block_start + residual] = residual_tokens
            decoder_input[:, block_start + 1 : block_start + residual + 1] = residual_tokens

        encoder_mask, decoder_mask = _build_masks(seq_len, batch_size, args, device, masks_cache)
        clean_stream_mode = args.e2d2_decoder_conditioning in {
            "ar_prefix_with_clean_stream",
            "ar_prefix_with_causal_clean_stream",
        }

        def encode_current_noisy():
            return _encode_for_decode(model, clean, noisy, encoder_mask, args)

        def decode_current_logits(
            decoder_input_arg,
            encoder_hidden_states_arg,
            prefix_arg,
            clean_encoder_hidden_states_arg,
        ):
            if not clean_stream_mode:
                return _decode_logits(
                    model,
                    decoder_input_arg,
                    encoder_hidden_states_arg,
                    decoder_mask,
                    prefix_input=prefix_arg,
                    clean_encoder_hidden_states=clean_encoder_hidden_states_arg,
                )
            if clean_encoder_hidden_states_arg is None:
                raise ValueError("clean-stream sampling requires clean encoder hidden states")
            _, current_decoder_mask = _build_masks(
                block_size,
                batch_size,
                args,
                device,
                masks_cache,
                clean_seq_len=block_start,
                noisy_position_offset=block_start,
            )
            clean_len = block_start // int(args.e2d2_clean_compression_rate)
            return _decode_logits(
                model,
                None,
                encoder_hidden_states_arg[block_start : block_start + block_size],
                current_decoder_mask,
                prefix_input=prefix_arg[:, block_start : block_start + block_size],
                clean_encoder_hidden_states=clean_encoder_hidden_states_arg[:clean_len],
                noisy_position_offset=block_start,
            )

        def select_step_logits(logits, offset: int):
            return logits[:, offset if clean_stream_mode else block_start + offset, :]

        block_tokens = []
        if encoder_refresh == "confidence":
            active_mask = torch.zeros((batch_size, block_size), dtype=torch.bool, device=device)
            active_mask[:, residual:] = True

            if args.e2d2_decoder_conditioning in {"teacher_forcing", "teacher_forcing_full_cross"}:
                for step_idx in range(confidence_steps):
                    if not active_mask.any():
                        break
                    clean_encoder_hidden_states, encoder_hidden_states = encode_current_noisy()
                    proposal = noisy.clone()
                    confidence = torch.full(
                        (batch_size, block_size), float("-inf"), dtype=torch.float32, device=device
                    )
                    rollout_prefix = decoder_input.clone()
                    for offset in range(residual, block_size):
                        logits = decode_current_logits(
                            rollout_prefix,
                            encoder_hidden_states,
                            noisy,
                            clean_encoder_hidden_states,
                        )
                        step_logits = select_step_logits(logits, offset).float()
                        if valid_vocab_size is None:
                            valid_vocab_size = _infer_valid_vocab_size(
                                args, tokenizer, step_logits.size(-1)
                            )
                        if valid_vocab_size < step_logits.size(-1):
                            step_logits[:, valid_vocab_size:] = float("-inf")
                        step_logits[:, mask_token_id] = float("-inf")
                        sampled_token, pos_confidence = _sample_token_with_confidence_synced(
                            step_logits, generator, args, valid_vocab_size
                        )
                        tok = sampled_token.squeeze(1)
                        committed = ~active_mask[:, offset]
                        next_token = torch.where(committed, noisy[:, block_start + offset], tok)
                        proposal[:, block_start + offset] = next_token
                        confidence[:, offset] = pos_confidence
                        if offset + 1 < block_size:
                            rollout_prefix[:, block_start + offset + 1] = next_token

                    remaining_steps = confidence_steps - step_idx
                    for row_idx in range(batch_size):
                        positions = active_mask[row_idx].nonzero(as_tuple=False).flatten()
                        if positions.numel() == 0:
                            continue
                        fill_count = max(1, math.ceil(positions.numel() / remaining_steps))
                        chosen_rel = torch.topk(
                            confidence[row_idx, positions],
                            k=min(fill_count, positions.numel()),
                        ).indices
                        chosen_pos = positions[chosen_rel]
                        noisy[row_idx, block_start + chosen_pos] = proposal[
                            row_idx, block_start + chosen_pos
                        ]
                        active_mask[row_idx, chosen_pos] = False
                decoder_input[:, block_start + 1 : block_start + block_size] = noisy[
                    :, block_start : block_start + block_size - 1
                ]
            else:
                if getattr(args, "e2d2_parallel_decode", False):
                    valid_vocab_size = _refine_block_confidence_parallel(
                        encode_current_noisy=encode_current_noisy,
                        decode_current_logits=decode_current_logits,
                        select_step_logits=select_step_logits,
                        noisy=noisy,
                        active_mask=active_mask,
                        decoder_input=decoder_input,
                        block_start=block_start,
                        residual=residual,
                        block_size=block_size,
                        device=device,
                        generator=generator,
                        tokenizer=tokenizer,
                        args=args,
                        valid_vocab_size=valid_vocab_size,
                    )
                for step_idx in range(confidence_steps):
                    if not active_mask.any():
                        break
                    clean_encoder_hidden_states, encoder_hidden_states = encode_current_noisy()
                    proposal = noisy.clone()
                    confidence = torch.full(
                        (batch_size, block_size), float("-inf"), dtype=torch.float32, device=device
                    )
                    rollout_prefix = noisy.clone()
                    for offset in range(residual, block_size):
                        logits = decode_current_logits(
                            decoder_input,
                            encoder_hidden_states,
                            rollout_prefix,
                            clean_encoder_hidden_states,
                        )
                        step_logits = select_step_logits(logits, offset).float()
                        if valid_vocab_size is None:
                            valid_vocab_size = _infer_valid_vocab_size(
                                args, tokenizer, step_logits.size(-1)
                            )
                        if valid_vocab_size < step_logits.size(-1):
                            step_logits[:, valid_vocab_size:] = float("-inf")
                        step_logits[:, mask_token_id] = float("-inf")
                        sampled_token, pos_confidence = _sample_token_with_confidence_synced(
                            step_logits, generator, args, valid_vocab_size
                        )
                        tok = sampled_token.squeeze(1)
                        committed = ~active_mask[:, offset]
                        next_token = torch.where(committed, noisy[:, block_start + offset], tok)
                        proposal[:, block_start + offset] = next_token
                        rollout_prefix[:, block_start + offset] = next_token
                        confidence[:, offset] = pos_confidence
                    confidence = confidence.masked_fill(~active_mask, float("-inf"))

                    remaining_steps = confidence_steps - step_idx
                    for row_idx in range(batch_size):
                        positions = active_mask[row_idx].nonzero(as_tuple=False).flatten()
                        if positions.numel() == 0:
                            continue
                        fill_count = max(1, math.ceil(positions.numel() / remaining_steps))
                        chosen_rel = torch.topk(
                            confidence[row_idx, positions],
                            k=min(fill_count, positions.numel()),
                        ).indices
                        chosen_pos = positions[chosen_rel]
                        noisy[row_idx, block_start + chosen_pos] = proposal[
                            row_idx, block_start + chosen_pos
                        ]
                        active_mask[row_idx, chosen_pos] = False

            block_tokens = [
                noisy[:, block_start + offset : block_start + offset + 1]
                for offset in range(residual, block_size)
            ]
        else:
            if encoder_refresh == "block":
                clean_encoder_hidden_states, encoder_hidden_states = encode_current_noisy()
            else:
                clean_encoder_hidden_states, encoder_hidden_states = None, None
            for offset in range(residual, block_size):
                if encoder_refresh == "token":
                    clean_encoder_hidden_states, encoder_hidden_states = encode_current_noisy()
                logits = decode_current_logits(
                    decoder_input,
                    encoder_hidden_states,
                    noisy,
                    clean_encoder_hidden_states,
                )
                step_logits = select_step_logits(logits, offset)
                if valid_vocab_size is None:
                    valid_vocab_size = _infer_valid_vocab_size(args, tokenizer, step_logits.size(-1))
                token = _sample_token_synced(step_logits, generator, args, valid_vocab_size)
                block_tokens.append(token)
                noisy[:, block_start + offset] = token.squeeze(1)
                if offset + 1 < block_size:
                    decoder_input[:, block_start + offset + 1] = token.squeeze(1)

        if int(getattr(args, "e2d2_corrector_steps", 0)) > 0:
            correct_block = (
                _correct_current_block_autoregressive
                if args.e2d2_corrector_update_mode == "autoregressive"
                else _correct_current_block
            )
            valid_vocab_size = correct_block(
                model,
                clean,
                noisy,
                decoder_input,
                encoder_mask,
                block_start=block_start,
                residual=residual,
                tokenizer=tokenizer,
                args=args,
                masks_cache=masks_cache,
                generator=generator,
                valid_vocab_size=valid_vocab_size,
            )
            block_tokens = [
                noisy[:, block_start + offset : block_start + offset + 1]
                for offset in range(residual, block_size)
            ]

        out = torch.cat([out, torch.cat(block_tokens, dim=1)], dim=1)

    return out[:, : prompt.size(1) + max_new_tokens]


@torch.inference_mode()
def generate_e2d2_cached(model, prompt: torch.Tensor, tokenizer, args) -> torch.Tensor:
    if getattr(args, "e2d2_clean_qformer_use_kv_cache", False) and not getattr(
        args, "sample_use_encoder_kv_cache", False
    ):
        raise ValueError("--e2d2-clean-qformer-use-kv-cache requires --sample-use-encoder-kv-cache")
    if args.e2d2_decoder_conditioning not in {
        "teacher_forcing",
        "ar_prefix",
        "ar_prefix_with_clean_latent",
    }:
        raise ValueError(
            "E2D2 KV-cache generation currently supports "
            "--e2d2-decoder-conditioning teacher_forcing, ar_prefix, "
            "or ar_prefix_with_clean_latent only."
        )
    if args.e2d2_encoder_refresh != "block":
        raise ValueError(
            "E2D2 KV-cache generation currently supports --e2d2-encoder-refresh block only."
        )
    if getattr(model.config, "multi_latent_attention", False):
        raise ValueError("E2D2 KV-cache generation does not support MLA yet.")
    if (
        args.e2d2_decoder_conditioning == "ar_prefix_with_clean_latent"
        and (
            args.e2d2_clean_compression not in {"none", "qformer"}
            or not getattr(args, "sample_use_encoder_kv_cache", False)
            or (
                args.e2d2_clean_compression == "qformer"
                and not getattr(args, "e2d2_clean_qformer_use_kv_cache", False)
            )
            or int(getattr(args, "e2d2_corrector_steps", 0)) != 0
        )
    ):
        raise ValueError(
            "Cached ar_prefix_with_clean_latent sampling currently requires "
            "clean compression none or qformer, --sample-use-encoder-kv-cache, "
            "--e2d2-clean-qformer-use-kv-cache when using qformer, "
            "and --e2d2-corrector-steps 0."
        )
    if (
        args.e2d2_clean_compression != "none"
        and getattr(args, "sample_use_encoder_kv_cache", False)
        and not (
            args.e2d2_clean_compression == "qformer"
            and getattr(args, "e2d2_clean_qformer_use_kv_cache", False)
        )
    ):
        raise ValueError("Encoder KV-cache sampling is not supported with clean compression yet.")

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
    masks_cache: dict = {}
    generator = torch.Generator(device=device)
    generator.manual_seed(int(args.seed))

    out = prompt
    valid_vocab_size = None
    encoder_cache = (
        _init_e2d2_encoder_cache(model)
        if getattr(args, "sample_use_encoder_kv_cache", False)
        else None
    )
    qformer_cache = (
        model._init_clean_compression_cache()
        if (
            encoder_cache is not None
            and args.e2d2_clean_compression == "qformer"
            and getattr(args, "e2d2_clean_qformer_use_kv_cache", False)
        )
        else None
    )

    for _ in range(n_blocks):
        x0 = out[:, -max_prefix_len:] if max_prefix_len > 0 else out[:, :0]
        curr_len = x0.size(1)
        aligned_len = (curr_len // block_size) * block_size
        residual = curr_len - aligned_len
        seq_len = aligned_len + block_size
        block_start = aligned_len

        clean = torch.full(
            (batch_size, seq_len), mask_token_id, dtype=torch.long, device=device
        )
        noisy = torch.full_like(clean, mask_token_id)

        if aligned_len > 0:
            prefix = x0[:, :aligned_len]
            clean[:, :aligned_len] = prefix
            noisy[:, :aligned_len] = prefix

        if residual > 0:
            residual_tokens = x0[:, aligned_len:]
            clean[:, block_start : block_start + residual] = residual_tokens
            noisy[:, block_start : block_start + residual] = residual_tokens

        encoder_mask, decoder_mask = _build_masks(seq_len, batch_size, args, device, masks_cache)
        if not isinstance(decoder_mask, torch.Tensor):
            if args.e2d2_decoder_conditioning == "ar_prefix":
                decoder_mask = make_decoder_prefix_attention_mask(seq_len, block_size, device=device)
            elif args.e2d2_decoder_conditioning == "ar_prefix_with_clean_latent":
                decoder_mask = make_decoder_prefix_clean_latent_attention_mask(
                    seq_len,
                    block_size,
                    int(args.e2d2_clean_compression_rate),
                    device=device,
                )
            else:
                decoder_mask = make_decoder_attention_mask(seq_len, block_size, device=device)

        encoder_start = 0
        clean_encoder_hidden_states = None
        if encoder_cache is None:
            if args.e2d2_decoder_conditioning == "ar_prefix_with_clean_latent":
                clean_encoder_hidden_states, encoder_hidden_states = model._encode_streams(
                    clean_input_ids=clean,
                    noisy_input_ids=noisy,
                    encoder_attention_mask=encoder_mask,
                )
            else:
                encoder_hidden_states = model._encode(
                    clean_input_ids=clean,
                    noisy_input_ids=noisy,
                    encoder_attention_mask=encoder_mask,
                )
        else:
            encoder_hidden_states = _encode_current_noisy_with_encoder_cache(
                model,
                clean,
                noisy,
                block_start=block_start,
                block_size=block_size,
                encoder_cache=encoder_cache,
                qformer_cache=qformer_cache,
            )
            encoder_start = block_start
            clean_encoder_hidden_states = _clean_encoder_hidden_from_cache(encoder_cache)
        if args.e2d2_decoder_conditioning == "ar_prefix":
            static_context = _embed_position_range(model, noisy, 0)
            static_context_start = 0
            context_rope_positions = None
            clean_len = None
            clean_context_len = None
        elif args.e2d2_decoder_conditioning == "ar_prefix_with_clean_latent":
            if clean_encoder_hidden_states is None:
                clean_encoder_hidden_states = encoder_hidden_states[:0]
            static_context = clean_encoder_hidden_states
            static_context_start = 0
            clean_context_len = static_context.size(0)
            clean_len = seq_len // int(args.e2d2_clean_compression_rate)
            context_rope_positions = torch.arange(
                0,
                block_start,
                int(args.e2d2_clean_compression_rate),
                dtype=torch.long,
                device=device,
            )
        else:
            static_context = encoder_hidden_states
            static_context_start = encoder_start
            context_rope_positions = None
            clean_len = None
            clean_context_len = None
        layer_caches, base_rope = _build_e2d2_decoder_static_cache(
            model,
            static_context,
            seq_len,
            context_start=static_context_start,
            context_rope_positions=context_rope_positions,
            clean_len=clean_len,
            clean_context_len=clean_context_len,
        )

        block_tokens = []
        for offset in range(block_size):
            position = block_start + offset
            if args.e2d2_decoder_conditioning in {"ar_prefix", "ar_prefix_with_clean_latent"}:
                enc_index = position - encoder_start
                hidden_states = encoder_hidden_states[enc_index : enc_index + 1]
            else:
                if offset == 0:
                    decoder_token = torch.full(
                        (batch_size, 1), mask_token_id, dtype=torch.long, device=device
                    )
                else:
                    decoder_token = noisy[:, position - 1 : position]
                hidden_states = _embed_single_position(model, decoder_token, position)
            hidden_states = _decode_one_e2d2_token_cached(
                model,
                hidden_states,
                position=position,
                block_start=block_start,
                seq_len=seq_len,
                decoder_mask=decoder_mask,
                layer_caches=layer_caches,
                base_rope=base_rope,
            )

            if offset < residual:
                if args.e2d2_decoder_conditioning == "ar_prefix_with_clean_latent":
                    _append_prefix_token_to_decoder_cache(
                        model,
                        layer_caches,
                        noisy[:, position : position + 1],
                        position=position,
                        base_rope=base_rope,
                    )
                continue

            logits = _cached_e2d2_step_logits(model, hidden_states)
            step_logits = logits[:, -1, :]
            if valid_vocab_size is None:
                valid_vocab_size = _infer_valid_vocab_size(args, tokenizer, step_logits.size(-1))
            token = _sample_token_synced(step_logits, generator, args, valid_vocab_size)
            block_tokens.append(token)
            noisy[:, position] = token.squeeze(1)
            if args.e2d2_decoder_conditioning == "ar_prefix_with_clean_latent":
                _append_prefix_token_to_decoder_cache(
                    model,
                    layer_caches,
                    noisy[:, position : position + 1],
                    position=position,
                    base_rope=base_rope,
                )

        if int(getattr(args, "e2d2_corrector_steps", 0)) > 0:
            correct_block = (
                _correct_current_block_autoregressive
                if args.e2d2_corrector_update_mode == "autoregressive"
                else _correct_current_block
            )
            valid_vocab_size = correct_block(
                model,
                clean,
                noisy,
                torch.full_like(clean, mask_token_id),
                encoder_mask,
                block_start=block_start,
                residual=residual,
                tokenizer=tokenizer,
                args=args,
                masks_cache=masks_cache,
                generator=generator,
                valid_vocab_size=valid_vocab_size,
            )
            block_tokens = [
                noisy[:, block_start + offset : block_start + offset + 1]
                for offset in range(residual, block_size)
            ]

        out = torch.cat([out, torch.cat(block_tokens, dim=1)], dim=1)

    return out[:, : prompt.size(1) + max_new_tokens]


_MDLM_TRUNCATE_WARNED = False


def _mdlm_step_logits(model, state, encoder_mask, args):
    """One bidirectional MDLM forward over ``state``; returns [batch, seq, vocab] logits.

    MDLM mode has no AR decoder, so ``model.forward`` derives lm logits straight
    from the bidirectional encoder states over the noisy stream.  Under
    self_condition training the model walks the single-stream ``_encode`` path,
    so both streams carry the current sequence state, and
    ``decoder_input_ids``/``decoder_attention_mask`` are unused placeholders.
    """
    logits = model(
        clean_input_ids=state,
        noisy_input_ids=state,
        decoder_input_ids=state,
        encoder_attention_mask=encoder_mask,
        decoder_attention_mask=encoder_mask,
    )
    if parallel_state.get_tensor_model_parallel_world_size() > 1:
        logits = gather_from_tensor_model_parallel_region(logits)
    return logits


def _sample_mdlm_positions(
    logits: torch.Tensor,
    generator: torch.Generator,
    args,
    valid_vocab_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a token and its confidence for every masked position.

    ``logits`` is ``[batch, n_mask, vocab]``; returns ``(tokens, confidence)``
    of shape ``[batch, n_mask]``, kept consistent across tensor-parallel ranks.
    """
    batch_size, n_mask, vocab = logits.shape
    tp_world_size = parallel_state.get_tensor_model_parallel_world_size()
    is_tp_src = parallel_state.get_tensor_model_parallel_rank() == 0

    flat = logits.reshape(batch_size * n_mask, vocab)
    if tp_world_size == 1 or is_tp_src:
        token, confidence = _sample_token_with_confidence(
            flat,
            temperature=float(args.sample_temperature),
            top_k=int(args.sample_top_k),
            top_p=float(args.sample_top_p),
            valid_vocab_size=valid_vocab_size,
            generator=generator,
        )
    else:
        token = torch.empty((batch_size * n_mask, 1), dtype=torch.long, device=logits.device)
        confidence = torch.zeros((batch_size * n_mask,), dtype=torch.float32, device=logits.device)

    if tp_world_size > 1:
        group = parallel_state.get_tensor_model_parallel_group()
        src = parallel_state.get_tensor_model_parallel_src_rank()
        torch.distributed.broadcast(token, src=src, group=group)
        torch.distributed.broadcast(confidence, src=src, group=group)
    return token.view(batch_size, n_mask), confidence.view(batch_size, n_mask)


def generate_mdlm(model, prompt: torch.Tensor, tokenizer, args) -> torch.Tensor:
    """Generate from an MDLM (no-decoder) checkpoint via iterative parallel denoising.

    The completion region starts as all mask tokens and is refined over
    ``--e2d2-confidence-refinement-steps`` bidirectional encoder passes.  Each
    pass samples every still-masked position once, ranks them by sampled-token
    confidence and commits the top ``ceil(n_masked / remaining_steps)`` tokens
    (the last pass commits everything left); committed tokens stay fixed and the
    rest go back in masked.  Prompt tokens are never modified, and the
    completion is capped so prompt + completion stays within ``--seq-length``.
    """
    global _MDLM_TRUNCATE_WARNED
    mask_token_id = int(args.e2d2_mask_token_id)
    if mask_token_id < 0:
        raise ValueError("--e2d2-mask-token-id must resolve to a non-negative token id")
    if not getattr(args, "e2d2_mdlm_no_decoder", False):
        raise ValueError(
            "MDLM sampling requires --e2d2-mdlm-no-decoder (with --decoder-num-layers 0) "
            "to match the checkpoint's forward branch"
        )
    if getattr(args, "e2d2_parallel_decode", False):
        raise ValueError("--e2d2-parallel-decode applies to the e2d2 AR-prefix sampler only")

    seq_length = int(args.seq_length)
    prompt_len = prompt.size(1)
    if prompt_len >= seq_length:
        raise ValueError(
            f"prompt length {prompt_len} leaves no room for an MDLM completion "
            f"within seq_length={seq_length}"
        )
    max_new_tokens = min(int(args.sample_max_new_tokens), seq_length - prompt_len)
    if max_new_tokens <= 0:
        return prompt
    if max_new_tokens < int(args.sample_max_new_tokens) and not _MDLM_TRUNCATE_WARNED:
        print_rank_0(
            f"[mdlm sampler] completion truncated to {max_new_tokens} tokens so that "
            f"prompt ({prompt_len}) + completion stays within seq_length={seq_length}"
        )
        _MDLM_TRUNCATE_WARNED = True

    device = prompt.device
    batch_size = prompt.size(0)
    state = torch.cat(
        [
            prompt,
            torch.full(
                (batch_size, max_new_tokens), mask_token_id, dtype=torch.long, device=device
            ),
        ],
        dim=1,
    )
    seq_len = state.size(1)
    if args.e2d2_attention_backend == "magi" and seq_len % int(args.e2d2_diff_block_size) != 0:
        raise ValueError(
            f"magi masks need seq_len divisible by block_size; got seq_len={seq_len} "
            f"and block_size={args.e2d2_diff_block_size} (use dense/flex for MDLM sampling)"
        )

    masks_cache: dict = {}
    encoder_mask, _ = _build_masks(seq_len, batch_size, args, device, masks_cache)
    active = torch.ones((batch_size, max_new_tokens), dtype=torch.bool, device=device)
    valid_vocab_size: int | None = None
    generator = torch.Generator(device=device)
    generator.manual_seed(int(args.seed))
    steps = max(1, int(args.e2d2_confidence_refinement_steps))

    for step_idx in range(steps):
        if not bool(active.any()):
            break
        logits = _mdlm_step_logits(model, state, encoder_mask, args)
        if valid_vocab_size is None:
            valid_vocab_size = _infer_valid_vocab_size(args, tokenizer, logits.size(-1))
        step_logits = logits[:, prompt_len:, :].float()
        if valid_vocab_size < step_logits.size(-1):
            step_logits[..., valid_vocab_size:] = float("-inf")
        step_logits[:, :, mask_token_id] = float("-inf")
        tokens, confidence = _sample_mdlm_positions(step_logits, generator, args, valid_vocab_size)

        remaining_steps = steps - step_idx
        for row_idx in range(batch_size):
            positions = active[row_idx].nonzero(as_tuple=False).flatten()
            if positions.numel() == 0:
                continue
            fill_count = max(1, math.ceil(positions.numel() / remaining_steps))
            chosen_rel = torch.topk(
                confidence[row_idx, positions],
                k=min(fill_count, positions.numel()),
            ).indices
            chosen_pos = positions[chosen_rel]
            state[row_idx, prompt_len + chosen_pos] = tokens[row_idx, chosen_pos]
            active[row_idx, chosen_pos] = False

    return state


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
        raise ValueError("This E2D2 sampler expects pipeline model parallel size 1.")
    if args.context_parallel_size > 1:
        raise ValueError("This E2D2 sampler expects context parallel size 1.")
    if parallel_state.get_data_parallel_world_size() > 1:
        raise ValueError("Sampling expects data parallel size 1; launch only TP_SIZE ranks.")
    if args.padded_vocab_size is None:
        raise ValueError("Pass --padded-vocab-size to match the checkpoint embedding shape.")
    _validate_clean_compression_args(args)
    _validate_correction_args(args)
    if (
        args.e2d2_clean_compression != "none"
        and getattr(args, "sample_use_encoder_kv_cache", False)
        and not (
            args.e2d2_clean_compression == "qformer"
            and getattr(args, "e2d2_clean_qformer_use_kv_cache", False)
        )
    ):
        raise ValueError("Encoder KV-cache sampling is not supported with clean compression yet.")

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

    outputs = generate_e2d2(model, prompt, tokenizer, args)

    if torch.distributed.get_rank() == 0:
        records = []
        print_rank_0(f"\nGenerating {args.sample_num_samples} sample(s)\n")
        print_rank_0("=" * 60)
        for sample_idx in range(outputs.size(0)):
            full_ids = outputs[sample_idx].tolist()
            completion_ids = full_ids[len(prompt_ids) :]
            raw_full_text = _decode(tokenizer, full_ids)
            raw_completion = _decode_completion(tokenizer, prompt_text, prompt_ids, full_ids)
            raw_completion_from_ids = _decode(tokenizer, completion_ids)
            if args.sample_block_boundary_annotation:
                full_text = _decode_with_block_boundaries(
                    tokenizer,
                    full_ids,
                    int(args.e2d2_diff_block_size),
                    args.sample_block_boundary_annotation,
                )
                completion = _decode_with_block_boundaries(
                    tokenizer,
                    completion_ids,
                    int(args.e2d2_diff_block_size),
                    args.sample_block_boundary_annotation,
                    start_position=len(prompt_ids),
                )
            else:
                full_text = raw_full_text
                completion = raw_completion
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
                    "completion_detokenized_from_ids": raw_completion_from_ids,
                    "text": full_text,
                    "completion_token_ids": completion_ids,
                    "e2d2_corrector_steps": int(args.e2d2_corrector_steps),
                    "e2d2_corrector_attention": args.e2d2_corrector_attention,
                    "e2d2_corrector_prefix_source": args.e2d2_corrector_prefix_source,
                    "e2d2_corrector_update_mode": args.e2d2_corrector_update_mode,
                }
            )
            if args.sample_block_boundary_annotation:
                records[-1].update(
                    {
                        "raw_completion": raw_completion,
                        "raw_text": raw_full_text,
                        "block_size": int(args.e2d2_diff_block_size),
                        "block_boundary_annotation": args.sample_block_boundary_annotation,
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
