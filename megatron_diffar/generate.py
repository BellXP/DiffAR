#!/usr/bin/env python
"""Sample from a local Megatron DiffAR checkpoint.

The sampler keeps the prefix in the clean stream and generates block by block
through the Megatron frontend's full clean/noisy streams.  For each generation step we:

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
import os
import sys
from pathlib import Path
from typing import Iterable

import torch
import torch.nn.functional as F

import sys
from pathlib import Path

# Works both as `torchrun -m megatron_diffar.<module>` (cwd = repository root) and by path:
# the repository root goes on sys.path so the package's own imports resolve.
_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from megatron.core import parallel_state
from megatron.core.models.common.embeddings.rope_utils import apply_rotary_pos_emb
from megatron.core.enums import ModelType
from megatron.core.tensor_parallel.mappings import gather_from_tensor_model_parallel_region
from megatron.core.tokenizers.utils.build_tokenizer import build_tokenizer
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.typed_torch import apply_module
from megatron.training import get_args, print_rank_0
from megatron.training.arguments import core_transformer_config_from_args
from megatron.training.checkpointing import load_checkpoint
from megatron.training.initialize import initialize_megatron
from megatron.training.training import get_model, unwrap_model

from megatron_diffar.data import build_prev_token_ids_and_null_mask
from megatron_diffar.masks import (
    make_causal_clean_encoder_attention_mask,
    make_causal_clean_encoder_flex_attention_mask,
    make_causal_clean_encoder_magi_attention_mask,
    make_compressed_encoder_attention_mask,
    make_compressed_encoder_flex_attention_mask,
    make_compressed_encoder_magi_attention_mask,
    make_decoder_attention_mask,
    make_decoder_causal_clean_stream_attention_mask,
    make_decoder_causal_clean_stream_flex_attention_mask,
    make_decoder_causal_clean_stream_magi_attention_mask,
    make_decoder_clean_stream_attention_mask,
    make_decoder_clean_stream_flex_attention_mask,
    make_decoder_clean_stream_magi_attention_mask,
    make_decoder_flex_attention_mask,
    make_decoder_fuse_cs_ar_attention_mask,
    make_decoder_fuse_cs_ar_flex_attention_mask,
    make_decoder_fuse_cs_ar_magi_attention_mask,
    make_decoder_magi_attention_mask,
    make_decoder_prefix_attention_mask,
    make_decoder_prefix_clean_latent_attention_mask,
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
from megatron_diffar.model import (
    CAUSAL_CLEAN_ENCODER_MODES,
    FUSE_CONDITIONING_MODES,
    SELF_ATTN_DECODER_MODES,
    build_diffar_model_from_args,
)


def _add_sampling_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    diffar = parser.add_argument_group("DiffAR sampling model")
    diffar.add_argument("--diffar-block-size", type=int, default=64)
    diffar.add_argument("--diffar-mask-token-id", type=int, default=-1)
    diffar.add_argument("--diffar-attention-backend", choices=["dense", "magi", "flex"], default="dense")
    diffar.add_argument(
        "--diffar-decoder-conditioning",
        choices=[
            "tok",
            "tok+cl",
            "self_condition",
            "prefix",
            "prefix+cl",
            "prefix+cs",
            "prefix+cs+ar",
            "fuse+cs+ar",
        ],
        default="tok",
    )
    diffar.add_argument("--diffar-eod-token-id", type=int, default=-1)
    diffar.add_argument("--diffar-fuse-zero-init", action="store_true", default=False)
    diffar.add_argument("--diffar-no-encoder-final-norm", action="store_true", default=False)
    diffar.add_argument("--diffar-trainable-mask-embedding", action="store_true", default=False)
    diffar.add_argument("--diffar-valid-vocab-size", type=int, default=-1)
    diffar.add_argument("--diffar-gated-lora", action="store_true", default=False)
    diffar.add_argument("--diffar-lora-rank", type=int, default=64)
    diffar.add_argument("--diffar-lora-alpha", type=float, default=128.0)
    diffar.add_argument(
        "--diffar-lora-clean-stream",
        choices=["off", "shared"],
        default="off",
    )
    diffar.add_argument("--diffar-init-from-hf", type=str, default=None)
    diffar.add_argument(
        "--diffar-load-adapter",
        type=str,
        default=None,
        help=(
            "Exported DiffAR v1.2 adapter dir (adapter_model.safetensors + adapter_config.json) "
            "loaded on top of --diffar-init-from-hf; mutually exclusive with --load."
        ),
    )
    diffar.add_argument("--diffar-freeze-base", action="store_true", default=False)
    diffar.add_argument(
        "--diffar-mdlm-no-decoder",
        action="store_true",
        default=False,
        help=(
            "MDLM mode: skip the AR decoder; LM logits come from the "
            "bidirectional encoder states over the noisy stream. Requires "
            "--decoder-num-layers 0."
        ),
    )
    diffar.add_argument(
        "--diffar-clean-compression",
        choices=["none", "linear", "qformer"],
        default="none",
    )
    diffar.add_argument("--diffar-clean-compression-rate", type=int, default=1)
    diffar.add_argument("--diffar-clean-qformer-num-layers", type=int, default=1)
    diffar.add_argument(
        "--diffar-clean-qformer-use-kv-cache",
        action="store_true",
        help=(
            "Use block-incremental Q-Former clean-compression KV cache during "
            "cached sampling. Requires qformer compression and encoder KV cache."
        ),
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
        "--diffar-refresh-mode",
        choices=["block", "token"],
        default="block",
    )
    sample.add_argument(
        "--diffar-refresh-stride",
        type=int,
        default=0,
        help=(
            "Optional encoder refresh stride k >= 1 within each block when "
            "--diffar-refresh-mode block; 0 uses default block/token refresh mode."
        ),
    )
    sample.add_argument(
        "--diffar-mdlm-steps",
        type=int,
        default=16,
        help="Number of confidence-ranked denoising passes of the MDLM sampler (generate_mdlm).",
    )
    sample.add_argument("--sample-output-path", type=str, default=None)
    sample.add_argument("--sample-print-full-text", action="store_true")
    sample.add_argument("--sample-print-token-ids", action="store_true")
    sample.add_argument(
        "--sample-block-boundary-annotation",
        type=str,
        default=None,
        help="String inserted at DiffAR token block boundaries in rendered sample text.",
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
            "Use the block-local DiffAR decoder KV cache. Currently supports "
            "tok, prefix, and prefix+cl "
            "conditioning with block encoder refresh."
        ),
    )
    sample.add_argument(
        "--sample-stop-on-eos",
        action="store_true",
        default=False,
        help="Stop generation immediately when EOS/EOD is emitted (batch_size == 1).",
    )
    sample.add_argument(
        "--sample-use-encoder-kv-cache",
        action="store_true",
        help=(
            "Additionally cache DiffAR encoder clean-stream K/V by block. "
            "Requires --sample-use-kv-cache and block encoder refresh."
        ),
    )
    sample.add_argument(
        "--sample-use-cuda-graph",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Capture CUDA graphs for static-shape DiffAR block-refresh/stride inference "
            "(CUDA + --sample-use-kv-cache + fuse conditioning; falls back to eager otherwise)."
        ),
    )
    # Inference-only entrypoint: disable Megatron's wgrad-accumulation fusion by
    # default so sampling works without NVIDIA Apex's fused_weight_gradient_mlp_cuda.
    parser.set_defaults(gradient_accumulation_fusion=False)
    return parser


def _diffar_model_provider(pre_process=True, post_process=True, config=None, **kwargs):
    del kwargs
    args = get_args()
    if args.pipeline_model_parallel_size > 1:
        raise ValueError("DiffAR sampling currently expects --pipeline-model-parallel-size 1")
    if args.diffar_mask_token_id < 0:
        args.diffar_mask_token_id = args.vocab_size or args.padded_vocab_size - 1
    if args.diffar_mask_token_id >= args.padded_vocab_size:
        raise ValueError(
            f"diffar mask id {args.diffar_mask_token_id} is outside padded vocab "
            f"size {args.padded_vocab_size}; pass the checkpoint's --padded-vocab-size"
        )
    _validate_clean_compression_args(args)
    _validate_mdlm_args(args)
    if not pre_process or not post_process:
        raise ValueError("DiffAR sampling does not support pipeline stage partial models")
    if config is None:
        config = core_transformer_config_from_args(args)
    return build_diffar_model_from_args(args, config)


def _unwrap_single_model(model):
    unwrapped = unwrap_model(model)
    if isinstance(unwrapped, list):
        if len(unwrapped) != 1:
            raise ValueError("DiffAR sampler expects exactly one model chunk")
        return unwrapped[0]
    return unwrapped


def _build_model():
    # Inference never runs backward/wgrad accumulation; keep fusion off even if loaded via checkpoint args.
    args = get_args()
    args.gradient_accumulation_fusion = False
    model = get_model(_diffar_model_provider, ModelType.encoder_or_decoder, wrap_with_ddp=False)
    adapter_dir = getattr(args, "diffar_load_adapter", None)
    if adapter_dir and getattr(args, "load", None):
        raise ValueError("--load and --diffar-load-adapter are mutually exclusive")
    if adapter_dir and not getattr(args, "diffar_init_from_hf", None):
        raise ValueError("--diffar-load-adapter requires --diffar-init-from-hf (the frozen base)")
    if getattr(args, "load", None):
        load_checkpoint(model, optimizer=None, opt_param_scheduler=None, strict=True)
    elif getattr(args, "diffar_init_from_hf", None):
        from megatron_diffar.hf_qwen3_bridge import load_hf_qwen3_into_diffar, load_v12_adapter_into_diffar

        load_hf_qwen3_into_diffar(_unwrap_single_model(model), args.diffar_init_from_hf)
        if adapter_dir:
            load_v12_adapter_into_diffar(_unwrap_single_model(model), adapter_dir, args=args)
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
        raise ValueError("--diffar-block-size must be positive for boundary annotation")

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
    if int(getattr(args, "diffar_valid_vocab_size", -1)) > 0:
        return min(int(args.diffar_valid_vocab_size), logits_vocab_size)

    candidates = []
    tokenizer_vocab_size = getattr(tokenizer, "vocab_size", None)
    if tokenizer_vocab_size is not None:
        candidates.append(int(tokenizer_vocab_size))
    if int(args.diffar_mask_token_id) > 0:
        candidates.append(int(args.diffar_mask_token_id))
    if getattr(args, "vocab_size", None) is not None:
        candidates.append(int(args.vocab_size))

    candidates = [value for value in candidates if 0 < value <= logits_vocab_size]
    return min(candidates) if candidates else logits_vocab_size


def _validate_mdlm_args(args) -> None:
    if (args.diffar_decoder_conditioning == "self_condition") != bool(args.diffar_mdlm_no_decoder):
        raise ValueError(
            "--diffar-decoder-conditioning self_condition requires --diffar-mdlm-no-decoder, "
            "and --diffar-mdlm-no-decoder requires "
            "--diffar-decoder-conditioning self_condition"
        )


def _validate_clean_compression_args(args) -> None:
    mode = args.diffar_clean_compression
    rate = int(args.diffar_clean_compression_rate)
    block_size = int(args.diffar_block_size)
    if rate <= 0:
        raise ValueError("--diffar-clean-compression-rate must be positive")
    if mode == "none" and rate != 1:
        raise ValueError("--diffar-clean-compression-rate must be 1 when compression is 'none'")
    if args.diffar_decoder_conditioning in CAUSAL_CLEAN_ENCODER_MODES and mode != "none":
        raise ValueError(
            f"--diffar-decoder-conditioning {args.diffar_decoder_conditioning} "
            "requires --diffar-clean-compression none"
        )
    if mode != "none":
        if rate > block_size:
            raise ValueError("--diffar-clean-compression-rate must not exceed block size")
        if block_size % rate != 0:
            raise ValueError("--diffar-block-size must be divisible by compression rate")
        if int(args.seq_length) % rate != 0:
            raise ValueError("--seq-length must be divisible by compression rate")
        if int(args.diffar_clean_qformer_num_layers) <= 0 and mode == "qformer":
            raise ValueError("--diffar-clean-qformer-num-layers must be positive")
    if getattr(args, "diffar_clean_qformer_use_kv_cache", False):
        if mode != "qformer":
            raise ValueError("--diffar-clean-qformer-use-kv-cache requires qformer compression")
        if not getattr(args, "sample_use_kv_cache", False):
            raise ValueError("--diffar-clean-qformer-use-kv-cache requires --sample-use-kv-cache")
        if not getattr(args, "sample_use_encoder_kv_cache", False):
            raise ValueError(
                "--diffar-clean-qformer-use-kv-cache requires --sample-use-encoder-kv-cache"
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
        int(args.diffar_block_size),
        batch_size if args.diffar_attention_backend in {"magi", "flex"} else 0,
        args.diffar_attention_backend,
        args.diffar_decoder_conditioning,
        args.diffar_clean_compression,
        int(args.diffar_clean_compression_rate),
        clean_seq_len,
        noisy_position_offset,
        device.type,
        device.index,
    )
    if key in cache:
        return cache[key]

    block_size = int(args.diffar_block_size)
    compression = args.diffar_clean_compression
    compression_rate = int(args.diffar_clean_compression_rate)
    if args.diffar_attention_backend == "magi":
        if args.diffar_decoder_conditioning == "prefix":
            decoder_mask = make_decoder_prefix_magi_attention_mask(
                seq_len, block_size, batch_size, device=device
            )
        elif args.diffar_decoder_conditioning == "prefix+cl":
            decoder_mask = make_decoder_prefix_clean_latent_magi_attention_mask(
                seq_len,
                block_size,
                int(args.diffar_clean_compression_rate),
                batch_size,
                device=device,
            )
        elif args.diffar_decoder_conditioning == "prefix+cs":
            decoder_mask = make_decoder_clean_stream_magi_attention_mask(
                seq_len,
                block_size,
                int(args.diffar_clean_compression_rate),
                batch_size,
                clean_seq_len=clean_seq_len,
                noisy_position_offset=noisy_position_offset,
                device=device,
            )
        elif args.diffar_decoder_conditioning == "prefix+cs+ar":
            decoder_mask = make_decoder_causal_clean_stream_magi_attention_mask(
                seq_len,
                block_size,
                batch_size,
                clean_seq_len=clean_seq_len,
                noisy_position_offset=noisy_position_offset,
                device=device,
            )
        elif args.diffar_decoder_conditioning == "fuse+cs+ar":
            decoder_mask = make_decoder_fuse_cs_ar_magi_attention_mask(
                seq_len,
                block_size,
                batch_size,
                clean_seq_len=clean_seq_len,
                noisy_position_offset=noisy_position_offset,
                device=device,
            )
        elif args.diffar_decoder_conditioning == "tok+cl":
            decoder_mask = make_decoder_tf_full_cross_magi_attention_mask(
                seq_len,
                block_size,
                int(args.diffar_clean_compression_rate),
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
            if args.diffar_decoder_conditioning in CAUSAL_CLEAN_ENCODER_MODES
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
    elif args.diffar_attention_backend == "flex":
        if args.diffar_decoder_conditioning == "prefix":
            decoder_mask = make_decoder_prefix_flex_attention_mask(
                seq_len, block_size, batch_size, device=device
            )
        elif args.diffar_decoder_conditioning == "prefix+cl":
            decoder_mask = make_decoder_prefix_clean_latent_flex_attention_mask(
                seq_len,
                block_size,
                int(args.diffar_clean_compression_rate),
                batch_size,
                device=device,
            )
        elif args.diffar_decoder_conditioning == "prefix+cs":
            decoder_mask = make_decoder_clean_stream_flex_attention_mask(
                seq_len,
                block_size,
                int(args.diffar_clean_compression_rate),
                batch_size,
                clean_seq_len=clean_seq_len,
                noisy_position_offset=noisy_position_offset,
                device=device,
            )
        elif args.diffar_decoder_conditioning == "prefix+cs+ar":
            decoder_mask = make_decoder_causal_clean_stream_flex_attention_mask(
                seq_len,
                block_size,
                batch_size,
                clean_seq_len=clean_seq_len,
                noisy_position_offset=noisy_position_offset,
                device=device,
            )
        elif args.diffar_decoder_conditioning == "fuse+cs+ar":
            decoder_mask = make_decoder_fuse_cs_ar_flex_attention_mask(
                seq_len,
                block_size,
                batch_size,
                clean_seq_len=clean_seq_len,
                noisy_position_offset=noisy_position_offset,
                device=device,
            )
        elif args.diffar_decoder_conditioning == "tok+cl":
            decoder_mask = make_decoder_tf_full_cross_flex_attention_mask(
                seq_len,
                block_size,
                int(args.diffar_clean_compression_rate),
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
            if args.diffar_decoder_conditioning in CAUSAL_CLEAN_ENCODER_MODES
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
        if args.diffar_decoder_conditioning == "prefix":
            decoder_mask = make_decoder_prefix_attention_mask(seq_len, block_size, device=device)
        elif args.diffar_decoder_conditioning == "prefix+cl":
            decoder_mask = make_decoder_prefix_clean_latent_attention_mask(
                seq_len,
                block_size,
                int(args.diffar_clean_compression_rate),
                device=device,
            )
        elif args.diffar_decoder_conditioning == "prefix+cs":
            decoder_mask = make_decoder_clean_stream_attention_mask(
                seq_len,
                block_size,
                int(args.diffar_clean_compression_rate),
                clean_seq_len=clean_seq_len,
                noisy_position_offset=noisy_position_offset,
                device=device,
            )
        elif args.diffar_decoder_conditioning == "prefix+cs+ar":
            decoder_mask = make_decoder_causal_clean_stream_attention_mask(
                seq_len,
                block_size,
                clean_seq_len=clean_seq_len,
                noisy_position_offset=noisy_position_offset,
                device=device,
            )
        elif args.diffar_decoder_conditioning == "fuse+cs+ar":
            decoder_mask = make_decoder_fuse_cs_ar_attention_mask(
                seq_len,
                block_size,
                clean_seq_len=clean_seq_len,
                noisy_position_offset=noisy_position_offset,
                device=device,
            )
        elif args.diffar_decoder_conditioning == "tok+cl":
            decoder_mask = make_decoder_tf_full_cross_attention_mask(
                seq_len,
                block_size,
                int(args.diffar_clean_compression_rate),
                device=device,
            )
        else:
            decoder_mask = make_decoder_attention_mask(seq_len, block_size, device=device)
        encoder_mask = (
            make_causal_clean_encoder_attention_mask(seq_len, block_size, device=device)
            if args.diffar_decoder_conditioning in CAUSAL_CLEAN_ENCODER_MODES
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


def _encode_for_decode(model, clean, noisy, encoder_mask, args):
    if args.diffar_decoder_conditioning in (
        {"prefix+cl", "prefix+cs", "prefix+cs+ar", "tok+cl"} | FUSE_CONDITIONING_MODES
    ):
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
    prev_input_ids=None,
    prev_is_null=None,
):
    decode_kwargs = {}
    if prev_input_ids is not None or prev_is_null is not None:
        decode_kwargs["prev_input_ids"] = prev_input_ids
        decode_kwargs["prev_is_null"] = prev_is_null
    decoder_hidden_states = model._decode(
        decoder_input_ids=decoder_input,
        encoder_hidden_states=encoder_hidden_states,
        decoder_attention_mask=decoder_mask,
        prefix_input_ids=prefix_input,
        clean_encoder_hidden_states=clean_encoder_hidden_states,
        noisy_position_offset=noisy_position_offset,
        **decode_kwargs,
    )
    if model.diffar_config.decoder_conditioning in {
        "prefix+cs",
        "prefix+cs+ar",
        "fuse+cs+ar",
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
    return model._embed_with_position_offset(token_ids, position_start)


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
        raise ValueError("DiffAR encoder KV cache does not support attention_output_gate.")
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
    enable_gqa = q.size(1) != k.size(1)
    output = F.scaled_dot_product_attention(
        q, k, v, attn_mask=attn_bias, dropout_p=0.0, enable_gqa=enable_gqa
    )
    output = output.permute(2, 0, 1, 3).contiguous()
    return output.view(output.size(0), output.size(1), -1)


def _sdpa_from_bhsd_cache(
    query_sbhd: torch.Tensor,
    key_bhsd: torch.Tensor,
    value_bhsd: torch.Tensor,
    cur_len: int | None,
    attn_bias: torch.Tensor | None = None,
    *,
    is_causal: bool = False,
) -> torch.Tensor:
    """Run SDPA directly on pre-allocated [B, H_kv, max_kv, D] buffers without permute/cat copies."""
    q = query_sbhd.permute(1, 2, 0, 3).contiguous()
    k = key_bhsd if cur_len is None else key_bhsd[:, :, :cur_len, :]
    v = value_bhsd if cur_len is None else value_bhsd[:, :, :cur_len, :]
    enable_gqa = q.size(1) != k.size(1)
    output = F.scaled_dot_product_attention(
        q,
        k,
        v,
        attn_mask=None if is_causal else attn_bias,
        dropout_p=0.0,
        is_causal=is_causal,
        enable_gqa=enable_gqa,
    )
    output = output.permute(2, 0, 1, 3).contiguous()
    return output.view(output.size(0), output.size(1), -1)


def _append_sbhd_to_bhsd_buffer(
    cache: dict,
    key_sbhd: torch.Tensor,
    value_sbhd: torch.Tensor,
    *,
    min_capacity: int = 64,
) -> None:
    """Append [S_new, B, H_kv, D] KV slice into pre-allocated [B, H_kv, cap, D] buffers."""
    s_new, bsz, n_heads, head_dim = key_sbhd.shape
    cur_len = int(cache.get("buf_len", 0))
    k_buf = cache.get("k_buf")
    v_buf = cache.get("v_buf")
    needed = cur_len + s_new
    if k_buf is None or needed > k_buf.size(2):
        new_cap = max(
            int(cache.get("buf_capacity", min_capacity)),
            needed,
            (cur_len * 2) if k_buf is not None else min_capacity,
        )
        new_k = torch.empty((bsz, n_heads, new_cap, head_dim), dtype=key_sbhd.dtype, device=key_sbhd.device)
        new_v = torch.empty_like(new_k)
        if k_buf is not None and cur_len > 0:
            new_k[:, :, :cur_len, :].copy_(k_buf[:, :, :cur_len, :])
            new_v[:, :, :cur_len, :].copy_(v_buf[:, :, :cur_len, :])
        k_buf, v_buf = new_k, new_v
        cache["k_buf"] = k_buf
        cache["v_buf"] = v_buf
        cache["buf_capacity"] = new_cap
    if s_new > 0:
        k_buf[:, :, cur_len:needed, :].copy_(key_sbhd.permute(1, 2, 0, 3))
        v_buf[:, :, cur_len:needed, :].copy_(value_sbhd.permute(1, 2, 0, 3))
        cache["buf_len"] = needed


def _resolve_stop_eos_token_id(tokenizer, args) -> int | None:
    if not getattr(args, "sample_stop_on_eos", False):
        return None
    explicit = getattr(args, "sample_eos_token_id", None)
    if explicit is not None:
        return int(explicit)
    if tokenizer is None:
        return None
    for attr in ("eod", "eos_id", "eos_token_id"):
        val = getattr(tokenizer, attr, None)
        if val is not None:
            return int(val)
    return None


def _init_diffar_encoder_cache(model) -> dict:
    num_layers = len(model.encoder.layers)
    return {
        "cached_len": 0,
        "tokens": None,
        "clean_hidden_states": None,
        "layer_keys": [None] * num_layers,
        "layer_values": [None] * num_layers,
    }


def _reset_diffar_encoder_cache(cache: dict) -> None:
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


def _extend_diffar_encoder_clean_cache(
    model,
    cache: dict,
    clean_prefix_ids: torch.Tensor,
    *,
    block_size: int,
    qformer_cache: dict | None = None,
) -> None:
    compression = model.diffar_config.clean_compression
    compression_rate = int(model.diffar_config.clean_compression_rate)
    if compression == "qformer" and qformer_cache is None:
        raise ValueError("Q-Former encoder cache extension requires a Q-Former cache.")
    if compression not in {"none", "qformer"}:
        raise ValueError("Encoder KV-cache sampling is supported only for none or qformer compression.")

    target_len = clean_prefix_ids.size(1)
    cached_len = int(cache["cached_len"])
    if target_len < cached_len:
        _reset_diffar_encoder_cache(cache)
        if qformer_cache is not None:
            model._reset_clean_compression_cache(qformer_cache)
        cached_len = 0
    if cached_len > 0 and not torch.equal(cache["tokens"], clean_prefix_ids[:, :cached_len]):
        # The generation window slid or the prefix changed; cached positions are no longer valid.
        _reset_diffar_encoder_cache(cache)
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

        with model.lora_stream_context(clean_len=hidden_states.size(0)):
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
        if model.encoder.final_layernorm is not None and not isinstance(model.encoder.final_layernorm, IdentityOp):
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
    _extend_diffar_encoder_clean_cache(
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
    with model.lora_stream_context(clean_len=0):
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

    if model.encoder.final_layernorm is not None and not isinstance(model.encoder.final_layernorm, IdentityOp):
        hidden_states = apply_module(model.encoder.final_layernorm)(hidden_states)
    return hidden_states


def _clean_encoder_hidden_from_cache(cache: dict) -> torch.Tensor | None:
    return cache["clean_hidden_states"]


def _init_diffar_decoder_clean_kv_state(model) -> dict:
    num_layers = len(model.decoder.layers)
    return {
        "cached_ctx_len": 0,
        "cached_tok_len": 0,
        "window_origin_tok": 0,
        "cached_tokens": None,
        "layer_keys": [None] * num_layers,
        "layer_values": [None] * num_layers,
    }


def _reset_diffar_decoder_clean_kv_state(state: dict) -> None:
    state["cached_ctx_len"] = 0
    state["cached_tok_len"] = 0
    state["window_origin_tok"] = 0
    state["cached_tokens"] = None
    for i in range(len(state["layer_keys"])):
        state["layer_keys"][i] = None
        state["layer_values"][i] = None


def _build_diffar_decoder_static_cache(
    model,
    context_hidden_states: torch.Tensor,
    seq_len: int,
    *,
    context_start: int = 0,
    context_rope_positions: torch.Tensor | None = None,
    clean_len: int | None = None,
    clean_context_len: int | None = None,
    block_size: int | None = None,
    persistent_clean_kv: dict | None = None,
    current_clean_tokens: torch.Tensor | None = None,
    window_origin_tok: int = 0,
):
    base_rope = model._rope(seq_len) if model.position_embedding_type == "rope" else None
    layer_caches = []
    context_len = context_hidden_states.size(0)
    alloc_block = int(block_size) if block_size is not None else 64

    prev_ctx_len = 0
    if persistent_clean_kv is not None:
        cached_tok_len = int(persistent_clean_kv["cached_tok_len"])
        if (
            int(window_origin_tok) != int(persistent_clean_kv["window_origin_tok"])
            or context_len < int(persistent_clean_kv["cached_ctx_len"])
            or (
                cached_tok_len > 0
                and current_clean_tokens is not None
                and (
                    current_clean_tokens.size(1) < cached_tok_len
                    or not torch.equal(
                        persistent_clean_kv["cached_tokens"],
                        current_clean_tokens[:, :cached_tok_len],
                    )
                )
            )
        ):
            _reset_diffar_decoder_clean_kv_state(persistent_clean_kv)
        prev_ctx_len = int(persistent_clean_kv["cached_ctx_len"])

    for layer_idx, layer in enumerate(model.decoder.layers):
        attention = layer.cross_attention
        if persistent_clean_kv is not None:
            if context_len > prev_ctx_len:
                delta_hidden = context_hidden_states[prev_ctx_len:context_len]
                delta_key, delta_value = _project_cross_attention_kv(attention, delta_hidden)
                if base_rope is not None:
                    apply_rope_fn = _apply_rope_unfused if context_rope_positions is not None else _apply_rope
                    delta_pos = (
                        base_rope[context_rope_positions[prev_ctx_len:context_len]].contiguous()
                        if context_rope_positions is not None
                        else base_rope[context_start + prev_ctx_len : context_start + context_len]
                    )
                    delta_key = apply_rope_fn(model, delta_key, delta_pos)
                old_k = persistent_clean_kv["layer_keys"][layer_idx]
                old_v = persistent_clean_kv["layer_values"][layer_idx]
                context_key = delta_key if old_k is None else torch.cat([old_k, delta_key], dim=0)
                context_value = delta_value if old_v is None else torch.cat([old_v, delta_value], dim=0)
                persistent_clean_kv["layer_keys"][layer_idx] = context_key
                persistent_clean_kv["layer_values"][layer_idx] = context_value
            else:
                context_key = persistent_clean_kv["layer_keys"][layer_idx]
                context_value = persistent_clean_kv["layer_values"][layer_idx]
        else:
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

        cap = context_len + (2 * alloc_block if clean_len is not None else alloc_block)
        cache_entry = {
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
            "buf_capacity": cap,
            "buf_len": 0,
            "k_buf": None,
            "v_buf": None,
            "keep_prefix_lists": False,
        }
        if context_key is not None and context_key.size(0) > 0:
            _append_sbhd_to_bhsd_buffer(cache_entry, context_key, context_value, min_capacity=cap)
        layer_caches.append(cache_entry)

    if persistent_clean_kv is not None:
        persistent_clean_kv["cached_ctx_len"] = context_len
        persistent_clean_kv["window_origin_tok"] = int(window_origin_tok)
        if current_clean_tokens is not None:
            persistent_clean_kv["cached_tok_len"] = int(current_clean_tokens.size(1))
            persistent_clean_kv["cached_tokens"] = current_clean_tokens.clone()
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
        if cache.get("keep_prefix_lists", True):
            cache["prefix_keys"].append(prefix_key)
            cache["prefix_values"].append(prefix_value)
        if "buf_capacity" in cache:
            _append_sbhd_to_bhsd_buffer(
                cache,
                prefix_key,
                prefix_value,
                min_capacity=int(cache["buf_capacity"]),
            )


def _decode_one_diffar_token_cached(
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
    with model.lora_stream_context(clean_len=0):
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

            _append_sbhd_to_bhsd_buffer(
                cache,
                decoder_key,
                decoder_value,
                min_capacity=int(cache.get("buf_capacity", 64)),
            )
            if cache["clean_len"] is None:
                dec_len = int(cache["buf_len"]) - int(cache["context_len"])
                mask = torch.cat(
                    [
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
                            seq_len + block_start : seq_len + block_start + dec_len,
                        ],
                    ],
                    dim=-1,
                )
                attn_bias = torch.zeros(mask.shape, dtype=query.dtype, device=query.device).masked_fill(
                    mask, float("-inf")
                )
                context_layer = _sdpa_from_bhsd_cache(
                    query,
                    cache["k_buf"],
                    cache["v_buf"],
                    int(cache["buf_len"]),
                    attn_bias=attn_bias,
                )
            else:
                # In prefix+cl mode every cached entry (clean latents, earlier prefix tokens,
                # and causal noisy tokens <= position) is visible, so attn_bias is None.
                context_layer = _sdpa_from_bhsd_cache(
                    query,
                    cache["k_buf"],
                    cache["v_buf"],
                    int(cache["buf_len"]),
                    attn_bias=None,
                )
            attention_output_with_bias = attention.linear_proj(context_layer)

            with layer.bias_dropout_add_exec_handler():
                hidden_states = layer.cross_attn_bda(layer.training, layer.config.bias_dropout_fusion)(
                    attention_output_with_bias, residual, layer.hidden_dropout
                )
            hidden_states = layer._forward_mlp(hidden_states)

    if model.decoder.final_layernorm is not None and not isinstance(model.decoder.final_layernorm, IdentityOp):
        hidden_states = apply_module(model.decoder.final_layernorm)(hidden_states)
    return hidden_states


def _cached_diffar_step_logits(model, hidden_states: torch.Tensor) -> torch.Tensor:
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

    if temperature == 0.0:
        # argmax is order-invariant to bf16/fp32; slice valid vocab without full-vocab fp32 copy.
        return torch.argmax(logits[:, :valid_vocab_size], dim=-1, keepdim=True)

    logits = logits.float()
    if valid_vocab_size < logits.size(-1):
        logits[:, valid_vocab_size:] = float("-inf")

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


_DEFAULT_SAMPLE_TOKEN_SYNCED = _sample_token_synced


@torch.inference_mode()
def generate_diffar(model, prompt: torch.Tensor, tokenizer, args, stop_callback=None) -> torch.Tensor:
    if getattr(args, "diffar_clean_qformer_use_kv_cache", False) and not getattr(
        args, "sample_use_kv_cache", False
    ):
        raise ValueError("--diffar-clean-qformer-use-kv-cache requires --sample-use-kv-cache")
    if (
        getattr(args, "sample_use_kv_cache", False)
        and args.diffar_decoder_conditioning in FUSE_CONDITIONING_MODES
    ):
        stride = int(getattr(args, "diffar_refresh_stride", 0) or 0)
        if args.diffar_refresh_mode == "token" or (
            stride > 0 and stride < int(args.diffar_block_size)
        ):
            return generate_stride(model, prompt, tokenizer, args, stop_callback=stop_callback)
        return generate_block_refresh_cached(model, prompt, tokenizer, args, stop_callback=stop_callback)
    if (
        getattr(args, "sample_use_kv_cache", False)
        and args.diffar_decoder_conditioning in {"prefix+cs", "prefix+cs+ar"}
    ):
        raise ValueError(
            f"Cached {args.diffar_decoder_conditioning} generation is not supported yet; "
            "use non-cached sampling."
        )
    if (
        getattr(args, "sample_use_kv_cache", False)
        and args.diffar_decoder_conditioning == "tok+cl"
    ):
        raise ValueError(
            "Cached tok+cl generation is not supported yet; "
            "use non-cached sampling."
        )
    if getattr(args, "sample_use_kv_cache", False):
        return generate_diffar_cached(model, prompt, tokenizer, args, stop_callback=stop_callback)
    if getattr(args, "sample_use_encoder_kv_cache", False):
        raise ValueError("--sample-use-encoder-kv-cache requires --sample-use-kv-cache")

    block_size = int(args.diffar_block_size)
    mask_token_id = int(args.diffar_mask_token_id)
    max_new_tokens = int(args.sample_max_new_tokens)
    if max_new_tokens <= 0:
        return prompt

    seq_length = int(args.seq_length)
    max_prefix_len = max(seq_length - block_size, 0)
    if seq_length % block_size != 0:
        raise ValueError(f"seq_length={seq_length} must be divisible by block_size={block_size}")
    if mask_token_id < 0:
        raise ValueError("--diffar-mask-token-id must resolve to a non-negative token id")

    device = prompt.device
    batch_size = prompt.size(0)
    initial_curr_len = min(prompt.size(1), max_prefix_len) if max_prefix_len > 0 else 0
    initial_residual = initial_curr_len % block_size
    n_blocks = math.ceil((max_new_tokens + initial_residual) / block_size)
    encoder_refresh = args.diffar_refresh_mode
    refresh_stride = int(getattr(args, "diffar_refresh_stride", 0) or 0)
    if refresh_stride < 0:
        raise ValueError(f"--diffar-refresh-stride must be non-negative, got {refresh_stride}")
    if refresh_stride > 0 and encoder_refresh != "block":
        raise ValueError("--diffar-refresh-stride requires --diffar-refresh-mode block")
    masks_cache: dict = {}
    generator = torch.Generator(device=device)
    generator.manual_seed(int(args.seed))

    stop_eos_id = _resolve_stop_eos_token_id(tokenizer, args)
    finished = (
        torch.zeros((batch_size,), dtype=torch.bool, device=device)
        if stop_eos_id is not None
        else None
    )
    out = prompt
    valid_vocab_size = None
    emitted_new_tokens = 0
    stop_now = False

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
        clean_stream_mode = args.diffar_decoder_conditioning in (
            {"prefix+cs", "prefix+cs+ar"} | FUSE_CONDITIONING_MODES
        )
        is_fuse_mode = args.diffar_decoder_conditioning in FUSE_CONDITIONING_MODES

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
            clean_len = block_start // int(args.diffar_clean_compression_rate)
            prev_ids_slice = None
            prev_null_slice = None
            if is_fuse_mode:
                eod_id = int(getattr(model.diffar_config, "eod_token_id", -1))
                full_prev_ids, full_prev_null = build_prev_token_ids_and_null_mask(
                    prefix_arg, eod_token_id=eod_id
                )
                prev_ids_slice = full_prev_ids[:, block_start : block_start + block_size]
                prev_null_slice = full_prev_null[:, block_start : block_start + block_size]
            return _decode_logits(
                model,
                None,
                encoder_hidden_states_arg[block_start : block_start + block_size],
                current_decoder_mask,
                prefix_input=prefix_arg[:, block_start : block_start + block_size],
                clean_encoder_hidden_states=clean_encoder_hidden_states_arg[:clean_len],
                noisy_position_offset=block_start,
                prev_input_ids=prev_ids_slice,
                prev_is_null=prev_null_slice,
            )

        def select_step_logits(logits, offset: int):
            return logits[:, offset if clean_stream_mode else block_start + offset, :]

        block_tokens = []
        if refresh_stride == 0 and encoder_refresh == "block":
            clean_encoder_hidden_states, encoder_hidden_states = encode_current_noisy()
        else:
            clean_encoder_hidden_states, encoder_hidden_states = None, None
        for offset in range(residual, block_size):
            if refresh_stride > 0:
                if offset == residual or (offset - residual) % refresh_stride == 0:
                    clean_encoder_hidden_states, encoder_hidden_states = encode_current_noisy()
            elif encoder_refresh == "token":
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
            token, hit_eos = _update_eos_finished(token, finished, stop_eos_id)
            block_tokens.append(token)
            emitted_new_tokens += 1
            if emitted_new_tokens >= max_new_tokens or hit_eos:
                stop_now = True
                break
            noisy[:, block_start + offset] = token.squeeze(1)
            if offset + 1 < block_size:
                decoder_input[:, block_start + offset + 1] = token.squeeze(1)

        if block_tokens:
            out = torch.cat([out, torch.cat(block_tokens, dim=1)], dim=1)
        if stop_now:
            break
        if (
            stop_callback is not None
            and batch_size == 1
            and stop_callback(out[0, prompt.size(1) :])
        ):
            break

    return out[:, : prompt.size(1) + max_new_tokens]


@torch.inference_mode()
def _update_eos_finished(
    token: torch.Tensor,
    finished: Optional[torch.Tensor],
    stop_eos_id: Optional[int],
) -> tuple[torch.Tensor, bool]:
    """Track per-row EOS completion across B >= 1; return (possibly padded token, all_done)."""
    if finished is None or stop_eos_id is None:
        return token, False
    if finished.numel() == 1:
        hit = int(token[0, 0].item()) == stop_eos_id
        if hit:
            finished[0] = True
        return token, hit
    if bool(finished.any().item()):
        eos_fill = torch.full_like(token, stop_eos_id)
        token = torch.where(finished.unsqueeze(1), eos_fill, token)
    finished.logical_or_(token.squeeze(1).eq(stop_eos_id))
    return token, bool(finished.all().item())


def generate_diffar_cached(model, prompt: torch.Tensor, tokenizer, args, stop_callback=None) -> torch.Tensor:
    if getattr(args, "diffar_clean_qformer_use_kv_cache", False) and not getattr(
        args, "sample_use_encoder_kv_cache", False
    ):
        raise ValueError("--diffar-clean-qformer-use-kv-cache requires --sample-use-encoder-kv-cache")
    if args.diffar_decoder_conditioning not in {
        "tok",
        "prefix",
        "prefix+cl",
    }:
        raise ValueError(
            "DiffAR KV-cache generation currently supports "
            "--diffar-decoder-conditioning tok, prefix, "
            "or prefix+cl only."
        )
    if args.diffar_refresh_mode != "block":
        raise ValueError(
            "DiffAR KV-cache generation currently supports --diffar-refresh-mode block only."
        )
    if getattr(model.config, "multi_latent_attention", False):
        raise ValueError("DiffAR KV-cache generation does not support MLA yet.")
    if (
        args.diffar_decoder_conditioning == "prefix+cl"
        and (
            args.diffar_clean_compression not in {"none", "qformer"}
            or not getattr(args, "sample_use_encoder_kv_cache", False)
            or (
                args.diffar_clean_compression == "qformer"
                and not getattr(args, "diffar_clean_qformer_use_kv_cache", False)
            )
        )
    ):
        raise ValueError(
            "Cached prefix+cl sampling currently requires "
            "clean compression none or qformer, --sample-use-encoder-kv-cache, "
            "--diffar-clean-qformer-use-kv-cache when using qformer."
        )
    if (
        args.diffar_clean_compression != "none"
        and getattr(args, "sample_use_encoder_kv_cache", False)
        and not (
            args.diffar_clean_compression == "qformer"
            and getattr(args, "diffar_clean_qformer_use_kv_cache", False)
        )
    ):
        raise ValueError("Encoder KV-cache sampling is not supported with clean compression yet.")

    block_size = int(args.diffar_block_size)
    mask_token_id = int(args.diffar_mask_token_id)
    max_new_tokens = int(args.sample_max_new_tokens)
    if max_new_tokens <= 0:
        return prompt

    seq_length = int(args.seq_length)
    max_prefix_len = max(seq_length - block_size, 0)
    if seq_length % block_size != 0:
        raise ValueError(f"seq_length={seq_length} must be divisible by block_size={block_size}")
    if mask_token_id < 0:
        raise ValueError("--diffar-mask-token-id must resolve to a non-negative token id")

    device = prompt.device
    batch_size = prompt.size(0)
    initial_curr_len = min(prompt.size(1), max_prefix_len) if max_prefix_len > 0 else 0
    initial_residual = initial_curr_len % block_size
    n_blocks = math.ceil((max_new_tokens + initial_residual) / block_size)
    masks_cache: dict = {}
    generator = torch.Generator(device=device)
    generator.manual_seed(int(args.seed))

    stop_eos_id = _resolve_stop_eos_token_id(tokenizer, args)
    finished = (
        torch.zeros((batch_size,), dtype=torch.bool, device=device)
        if stop_eos_id is not None
        else None
    )
    out = prompt
    valid_vocab_size = None
    emitted_new_tokens = 0
    stop_now = False
    encoder_cache = (
        _init_diffar_encoder_cache(model)
        if getattr(args, "sample_use_encoder_kv_cache", False)
        else None
    )
    qformer_cache = (
        model._init_clean_compression_cache()
        if (
            encoder_cache is not None
            and args.diffar_clean_compression == "qformer"
            and getattr(args, "diffar_clean_qformer_use_kv_cache", False)
        )
        else None
    )
    dec_clean_kv_state = (
        _init_diffar_decoder_clean_kv_state(model)
        if args.diffar_decoder_conditioning == "prefix+cl"
        else None
    )

    for _ in range(n_blocks):
        window_origin_tok = max(out.size(1) - max_prefix_len, 0) if max_prefix_len > 0 else out.size(1)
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
            if args.diffar_decoder_conditioning == "prefix":
                decoder_mask = make_decoder_prefix_attention_mask(seq_len, block_size, device=device)
            elif args.diffar_decoder_conditioning == "prefix+cl":
                decoder_mask = make_decoder_prefix_clean_latent_attention_mask(
                    seq_len,
                    block_size,
                    int(args.diffar_clean_compression_rate),
                    device=device,
                )
            else:
                decoder_mask = make_decoder_attention_mask(seq_len, block_size, device=device)

        encoder_start = 0
        clean_encoder_hidden_states = None
        if encoder_cache is None:
            if args.diffar_decoder_conditioning == "prefix+cl":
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
        if args.diffar_decoder_conditioning == "prefix":
            static_context = _embed_position_range(model, noisy, 0)
            static_context_start = 0
            context_rope_positions = None
            clean_len = None
            clean_context_len = None
        elif args.diffar_decoder_conditioning == "prefix+cl":
            if clean_encoder_hidden_states is None:
                clean_encoder_hidden_states = encoder_hidden_states[:0]
            static_context = clean_encoder_hidden_states
            static_context_start = 0
            clean_context_len = static_context.size(0)
            clean_len = seq_len // int(args.diffar_clean_compression_rate)
            context_rope_positions = torch.arange(
                0,
                block_start,
                int(args.diffar_clean_compression_rate),
                dtype=torch.long,
                device=device,
            )
        else:
            static_context = encoder_hidden_states
            static_context_start = encoder_start
            context_rope_positions = None
            clean_len = None
            clean_context_len = None
        layer_caches, base_rope = _build_diffar_decoder_static_cache(
            model,
            static_context,
            seq_len,
            context_start=static_context_start,
            context_rope_positions=context_rope_positions,
            clean_len=clean_len,
            clean_context_len=clean_context_len,
            block_size=block_size,
            persistent_clean_kv=dec_clean_kv_state,
            current_clean_tokens=clean[:, :block_start] if dec_clean_kv_state is not None else None,
            window_origin_tok=window_origin_tok,
        )

        block_tokens = []
        for offset in range(block_size):
            position = block_start + offset
            if args.diffar_decoder_conditioning in {"prefix", "prefix+cl"}:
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
            hidden_states = _decode_one_diffar_token_cached(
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
                if args.diffar_decoder_conditioning == "prefix+cl":
                    _append_prefix_token_to_decoder_cache(
                        model,
                        layer_caches,
                        noisy[:, position : position + 1],
                        position=position,
                        base_rope=base_rope,
                    )
                continue

            logits = _cached_diffar_step_logits(model, hidden_states)
            step_logits = logits[:, -1, :]
            if valid_vocab_size is None:
                valid_vocab_size = _infer_valid_vocab_size(args, tokenizer, step_logits.size(-1))
            token = _sample_token_synced(step_logits, generator, args, valid_vocab_size)
            token, hit_eos = _update_eos_finished(token, finished, stop_eos_id)
            block_tokens.append(token)
            emitted_new_tokens += 1
            if emitted_new_tokens >= max_new_tokens or hit_eos:
                stop_now = True
                break
            noisy[:, position] = token.squeeze(1)
            if args.diffar_decoder_conditioning == "prefix+cl":
                _append_prefix_token_to_decoder_cache(
                    model,
                    layer_caches,
                    noisy[:, position : position + 1],
                    position=position,
                    base_rope=base_rope,
                )

        if block_tokens:
            out = torch.cat([out, torch.cat(block_tokens, dim=1)], dim=1)
        if stop_now:
            break
        if (
            stop_callback is not None
            and batch_size == 1
            and stop_callback(out[0, prompt.size(1) :])
        ):
            break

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

    The completion region starts as all mask tokens and is denoised over
    ``--diffar-mdlm-steps`` bidirectional encoder passes.  Each
    pass samples every still-masked position once, ranks them by sampled-token
    confidence and commits the top ``ceil(n_masked / remaining_steps)`` tokens
    (the last pass commits everything left); committed tokens stay fixed and the
    rest go back in masked.  Prompt tokens are never modified, and the
    completion is capped so prompt + completion stays within ``--seq-length``.
    """
    global _MDLM_TRUNCATE_WARNED
    mask_token_id = int(args.diffar_mask_token_id)
    if mask_token_id < 0:
        raise ValueError("--diffar-mask-token-id must resolve to a non-negative token id")
    if not getattr(args, "diffar_mdlm_no_decoder", False):
        raise ValueError(
            "MDLM sampling requires --diffar-mdlm-no-decoder (with --decoder-num-layers 0) "
            "to match the checkpoint's forward branch"
        )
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
    if args.diffar_attention_backend == "magi" and seq_len % int(args.diffar_block_size) != 0:
        raise ValueError(
            f"magi masks need seq_len divisible by block_size; got seq_len={seq_len} "
            f"and block_size={args.diffar_block_size} (use dense/flex for MDLM sampling)"
        )

    masks_cache: dict = {}
    encoder_mask, _ = _build_masks(seq_len, batch_size, args, device, masks_cache)
    active = torch.ones((batch_size, max_new_tokens), dtype=torch.bool, device=device)
    valid_vocab_size: int | None = None
    generator = torch.Generator(device=device)
    generator.manual_seed(int(args.seed))
    steps = max(1, int(args.diffar_mdlm_steps))
    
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


# ----------------------------------------------------------------------------------------------
# Block-refresh (prefix+cs+ar) KV-cached sampler and its stride-k variant
# ----------------------------------------------------------------------------------------------

BLOCK_REFRESH_CONDITIONING = "prefix+cs+ar"
BLOCK_REFRESH_CONDITIONINGS = {"prefix+cs+ar", "fuse+cs+ar"}


def _fuse_step_prev_and_null(
    x0: torch.Tensor,
    prev_emitted: torch.Tensor | None,
    *,
    block_start: int,
    offset: int,
    batch_size: int,
    device: torch.device,
    eod_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build (prev_token_id [B, 1], is_null [B, 1]) for residual Fuse at position=block_start+offset."""
    position = block_start + offset
    if position == 0:
        prev_tok = torch.zeros((batch_size, 1), dtype=torch.long, device=device)
        is_null = torch.ones((batch_size, 1), dtype=torch.bool, device=device)
        return prev_tok, is_null
    if offset == 0:
        prev_tok = x0[:, block_start - 1 : block_start]
    else:
        assert prev_emitted is not None
        prev_tok = prev_emitted
    if eod_token_id >= 0:
        is_null = prev_tok == eod_token_id
    else:
        is_null = torch.zeros((batch_size, 1), dtype=torch.bool, device=device)
    return prev_tok, is_null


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


def _init_block_refresh_decoder_clean_cache(model) -> dict:
    num_layers = len(model.decoder.layers)
    return {
        "clean_len": 0,
        "keys": [None] * num_layers,
        "values": [None] * num_layers,
    }


def _reset_block_refresh_decoder_clean_cache(cache: dict) -> None:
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

    prefix+cs+ar needs token-causal attention inside the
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


def _prefill_block_refresh_decoder_clean_block(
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
    use_self_attn = model.diffar_config.decoder_conditioning in SELF_ATTN_DECODER_MODES
    with model.lora_stream_context(clean_len=chunk_encoder_hidden.size(0)):
        for layer_idx, layer in enumerate(model.decoder.layers):
            cached_key = dec_cache["keys"][layer_idx]
            cached_value = dec_cache["values"][layer_idx]
            total_keys = chunk_len if cached_key is None else cached_key.size(0) + chunk_len
            causal_mask = _build_causal_prefill_mask(
                chunk_start=chunk_start,
                chunk_len=chunk_len,
                total_keys=total_keys,
                device=device,
            )
            if use_self_attn:
                hidden_states, key, value = _encoder_layer_forward_causal_cached(
                    model,
                    layer,
                    hidden_states,
                    cached_key=cached_key,
                    cached_value=cached_value,
                    rope=rope,
                    attention_mask=causal_mask,
                )
                dec_cache["keys"][layer_idx] = (
                    key if cached_key is None else torch.cat([cached_key, key], dim=0)
                )
                dec_cache["values"][layer_idx] = (
                    value if cached_value is None else torch.cat([cached_value, value], dim=0)
                )
                continue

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

            if cached_key is None:
                full_key, full_value = key, value
            else:
                full_key = torch.cat([cached_key, key], dim=0)
                full_value = torch.cat([cached_value, value], dim=0)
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


def _extend_block_refresh_caches(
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
        _reset_diffar_encoder_cache(encoder_cache)
        _reset_block_refresh_decoder_clean_cache(dec_cache)
        cached_len = 0
    if cached_len > 0 and not torch.equal(encoder_cache["tokens"], clean_prefix_ids[:, :cached_len]):
        _reset_diffar_encoder_cache(encoder_cache)
        _reset_block_refresh_decoder_clean_cache(dec_cache)
        cached_len = 0

    device = clean_prefix_ids.device
    while cached_len < target_len:
        block_end = min(cached_len + block_size, target_len)
        if block_end - cached_len != block_size:
            raise ValueError("block-refresh clean-cache extension expects full clean blocks.")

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
        with model.lora_stream_context(clean_len=clean_block_hidden.size(0)):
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
        if model.encoder.final_layernorm is not None and not isinstance(model.encoder.final_layernorm, IdentityOp):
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

        _prefill_block_refresh_decoder_clean_block(
            model,
            dec_cache,
            clean_hidden_states,
            chunk_start=cached_len,
            rope=rope,
        )
        cached_len = block_end


def _encode_noisy_block_block_refresh(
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
    with model.lora_stream_context(clean_len=0):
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
    if model.encoder.final_layernorm is not None and not isinstance(model.encoder.final_layernorm, IdentityOp):
        hidden_states = apply_module(model.encoder.final_layernorm)(hidden_states)
    return hidden_states


def _init_block_refresh_per_block_buffers(
    dec_clean_cache: dict,
    *,
    num_layers: int,
    block_size: int,
    keep_prefix_lists: bool,
    is_fuse_mode: bool = False,
) -> list[dict]:
    """Initialize per-block SDPA [B, H_kv, clean_len + (1 or 2)*S, D] KV buffers once per block."""
    clean_len = int(dec_clean_cache["clean_len"])
    cap = clean_len + (int(block_size) if is_fuse_mode else 2 * int(block_size))
    layer_caches = []
    for layer_idx in range(num_layers):
        clean_key = dec_clean_cache["keys"][layer_idx]
        clean_value = dec_clean_cache["values"][layer_idx]
        entry = {
            "prefix_keys": [],
            "prefix_values": [],
            "noisy_keys": [],
            "noisy_values": [],
            "clean_len": clean_len,
            "buf_capacity": cap,
            "buf_len": 0,
            "k_buf": None,
            "v_buf": None,
            "keep_prefix_lists": keep_prefix_lists,
        }
        if clean_key is not None and clean_key.size(0) > 0:
            _append_sbhd_to_bhsd_buffer(entry, clean_key, clean_value, min_capacity=cap)
        layer_caches.append(entry)
    return layer_caches


def _decode_one_block_refresh_token_cached(
    model,
    hidden_states: torch.Tensor,
    *,
    position: int,
    layer_caches: list[dict],
    dec_clean_cache: dict,
    base_rope: torch.Tensor | None,
) -> torch.Tensor:
    """One noisy-stream decoder step using pre-allocated contiguous [B, H_kv, cap, D] SDPA buffers
    ([prefix tokens | clean-stream cache | noisy stream] for prefix+cs+ar, or
    [clean-stream cache | noisy stream] for fuse+cs+ar). Every cached entry is
    visible to the query, so no attention mask is needed."""
    use_self_attn = model.diffar_config.decoder_conditioning in SELF_ATTN_DECODER_MODES
    with model.lora_stream_context(clean_len=0):
        for layer_idx, (layer, cache) in enumerate(zip(model.decoder.layers, layer_caches)):
            normed_decoder = apply_module(layer.input_layernorm)(hidden_states)
            if isinstance(normed_decoder, tuple):
                normed_decoder, residual = normed_decoder
            else:
                residual = hidden_states
            if layer.config.fp32_residual_connection:
                residual = residual.float()

            if use_self_attn:
                attention = layer.self_attention
                query, noisy_key, noisy_value = _project_self_attention_qkv(attention, normed_decoder)
                bda = layer.self_attn_bda
            else:
                attention = layer.cross_attention
                query = _project_cross_attention_q(attention, normed_decoder)
                noisy_key, noisy_value = _project_cross_attention_kv(attention, normed_decoder)
                bda = layer.cross_attn_bda
            if base_rope is not None:
                position_rope = base_rope[position : position + 1]
                query = _apply_rope(model, query, position_rope)
                noisy_key = _apply_rope(model, noisy_key, position_rope)

            if "buf_capacity" in cache:
                _append_sbhd_to_bhsd_buffer(
                    cache,
                    noisy_key,
                    noisy_value,
                    min_capacity=int(cache["buf_capacity"]),
                )
                context_layer = _sdpa_from_bhsd_cache(
                    query,
                    cache["k_buf"],
                    cache["v_buf"],
                    int(cache["buf_len"]),
                    attn_bias=None,
                )
            else:
                cache["noisy_keys"].append(noisy_key)
                cache["noisy_values"].append(noisy_value)
                clean_key = dec_clean_cache["keys"][layer_idx]
                clean_value = dec_clean_cache["values"][layer_idx]
                key_parts = [k for k in [*cache["prefix_keys"], clean_key, *cache["noisy_keys"]] if k is not None]
                value_parts = [
                    v for v in [*cache["prefix_values"], clean_value, *cache["noisy_values"]] if v is not None
                ]
                key = torch.cat(key_parts, dim=0)
                value = torch.cat(value_parts, dim=0)
                context_layer = _dense_attention_from_megatron_mask(query, key, value, None)
            attention_output_with_bias = attention.linear_proj(context_layer)

            with layer.bias_dropout_add_exec_handler():
                hidden_states = bda(layer.training, layer.config.bias_dropout_fusion)(
                    attention_output_with_bias, residual, layer.hidden_dropout
                )
            hidden_states = layer._forward_mlp(hidden_states)

    if model.decoder.final_layernorm is not None and not isinstance(model.decoder.final_layernorm, IdentityOp):
        hidden_states = apply_module(model.decoder.final_layernorm)(hidden_states)
    return hidden_states


# ----------------------------------------------------------------------------------------------
# Tier 1 + Tier 3: Static BHSD KV buffers, parallel clean prefill, and CUDAGraph block-refresh runner
# ----------------------------------------------------------------------------------------------


def _embed_with_position_ids(model, input_ids: torch.Tensor, pos_ids_1d: torch.Tensor) -> torch.Tensor:
    embedded = model.embedding(
        input_ids=input_ids,
        position_ids=pos_ids_1d.unsqueeze(0).expand_as(input_ids),
    )
    return model._apply_mask_embedding(embedded, input_ids)


def _fuse_noisy_hidden_with_pos_ids(
    model,
    encoder_hidden: torch.Tensor,
    prev_input_ids: torch.Tensor,
    prev_is_null: torch.Tensor,
    pos_ids_1d: torch.Tensor,
) -> torch.Tensor:
    prev_embed = _embed_with_position_ids(model, prev_input_ids, pos_ids_1d)
    return model._fuse_noisy_hidden_from_embed(encoder_hidden, prev_embed, prev_is_null)


def _build_causal_additive_bias(
    *,
    chunk_start: int,
    chunk_len: int,
    total_keys: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Additive SDPA mask [1, 1, chunk_len, total_keys] (0.0 allowed, -inf masked) for causal offset."""
    mask = _build_causal_prefill_mask(
        chunk_start=chunk_start,
        chunk_len=chunk_len,
        total_keys=total_keys,
        device=device,
    )
    bias = torch.zeros(mask.shape, dtype=dtype, device=device)
    return bias.masked_fill(mask, float("-inf"))


def _write_kv_bhsd(
    k_bufs: list[torch.Tensor | None],
    v_bufs: list[torch.Tensor | None],
    layer_idx: int,
    key_sbhd: torch.Tensor,
    value_sbhd: torch.Tensor,
    *,
    start: int,
    capacity: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Write [S_new, B, H_kv, D] into zero-initialized static [B, H_kv, capacity, D] BHSD buffers."""
    s_new, bsz, n_heads, head_dim = key_sbhd.shape
    k_buf = k_bufs[layer_idx]
    v_buf = v_bufs[layer_idx]
    if k_buf is None or k_buf.size(2) < start + s_new or k_buf.size(0) != bsz:
        new_cap = max(int(capacity), start + s_new)
        new_k = torch.zeros((bsz, n_heads, new_cap, head_dim), dtype=key_sbhd.dtype, device=key_sbhd.device)
        new_v = torch.zeros_like(new_k)
        if k_buf is not None and start > 0 and k_buf.size(0) == bsz:
            keep = min(start, k_buf.size(2))
            new_k[:, :, :keep, :].copy_(k_buf[:, :, :keep, :])
            new_v[:, :, :keep, :].copy_(v_buf[:, :, :keep, :])
        k_buf, v_buf = new_k, new_v
        k_bufs[layer_idx] = k_buf
        v_bufs[layer_idx] = v_buf
    k_buf[:, :, start : start + s_new, :].copy_(key_sbhd.permute(1, 2, 0, 3))
    v_buf[:, :, start : start + s_new, :].copy_(value_sbhd.permute(1, 2, 0, 3))
    return k_buf, v_buf


def _init_block_refresh_static_caches(
    model,
    *,
    max_kv_len: int,
    is_fuse_mode: bool,
    block_size: int,
) -> tuple[dict, dict]:
    enc_cache = {
        "cached_len": 0,
        "prefix_start_idx": 0,
        "max_kv_len": int(max_kv_len),
        "k_bufs": [None] * len(model.encoder.layers),
        "v_bufs": [None] * len(model.encoder.layers),
    }
    dec_cache = {
        "clean_len": 0,
        "max_kv_len": int(max_kv_len if is_fuse_mode else max_kv_len + block_size),
        "k_bufs": [None] * len(model.decoder.layers),
        "v_bufs": [None] * len(model.decoder.layers),
    }
    return enc_cache, dec_cache


def _reset_block_refresh_static_caches(enc_cache: dict, dec_cache: dict) -> None:
    enc_cache["cached_len"] = 0
    dec_cache["clean_len"] = 0


def _self_attn_layer_bhsd(
    model,
    layer,
    hidden_states: torch.Tensor,
    *,
    k_bufs: list[torch.Tensor | None],
    v_bufs: list[torch.Tensor | None],
    layer_idx: int,
    write_start: int,
    cur_len: int,
    capacity: int,
    rope: torch.Tensor | None,
    attn_bias: torch.Tensor | None,
    is_causal: bool = False,
) -> torch.Tensor:
    normed = apply_module(layer.input_layernorm)(hidden_states)
    if isinstance(normed, tuple):
        normed, residual = normed
    else:
        residual = hidden_states
    if layer.config.fp32_residual_connection:
        residual = residual.float()

    attention = layer.self_attention
    query, key, value = _project_self_attention_qkv(attention, normed)
    if rope is not None:
        query = _apply_rope(model, query, rope)
        key = _apply_rope(model, key, rope)

    k_buf, v_buf = _write_kv_bhsd(
        k_bufs, v_bufs, layer_idx, key, value, start=write_start, capacity=capacity
    )
    context_layer = _sdpa_from_bhsd_cache(
        query, k_buf, v_buf, cur_len, attn_bias=attn_bias, is_causal=is_causal
    )
    attention_output_with_bias = attention.linear_proj(context_layer)
    with layer.bias_dropout_add_exec_handler():
        hidden_states = layer.self_attn_bda(layer.training, layer.config.bias_dropout_fusion)(
            attention_output_with_bias, residual, layer.hidden_dropout
        )
    return layer._forward_mlp(hidden_states)


def _extend_block_refresh_caches_static(
    model,
    enc_cache: dict,
    dec_cache: dict,
    clean_prefix_ids: torch.Tensor,
    *,
    block_size: int,
    base_rope: torch.Tensor | None,
    prefix_start_idx: int = 0,
    graph_runner: "_DiffARBlockRefreshCUDAGraphRunner | None" = None,
) -> None:
    """Single-pass parallel clean prefill into pre-allocated static BHSD encoder & decoder caches."""
    target_len = int(clean_prefix_ids.size(1))
    cached_len = int(enc_cache["cached_len"])
    if target_len < cached_len or int(enc_cache.get("prefix_start_idx", 0)) != int(prefix_start_idx):
        _reset_block_refresh_static_caches(enc_cache, dec_cache)
        enc_cache["prefix_start_idx"] = int(prefix_start_idx)
        cached_len = 0

    delta_len = target_len - cached_len
    if delta_len <= 0:
        return
    if delta_len % block_size != 0:
        raise ValueError("block-refresh clean-cache extension expects full clean blocks.")

    if delta_len == block_size and graph_runner is not None and graph_runner.has_clean_graph:
        graph_runner.run_clean_block(clean_prefix_ids[:, cached_len:target_len], cached_len)
        enc_cache["cached_len"] = target_len
        dec_cache["clean_len"] = target_len
        return

    hidden_states = _embed_position_range(model, clean_prefix_ids[:, cached_len:target_len], cached_len)
    rope = base_rope[cached_len:target_len].contiguous() if base_rope is not None else None
    is_causal = cached_len == 0
    attn_bias = (
        None
        if is_causal
        else _build_causal_additive_bias(
            chunk_start=cached_len,
            chunk_len=delta_len,
            total_keys=target_len,
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
    )
    enc_cap = int(enc_cache["max_kv_len"])
    dec_cap = int(dec_cache["max_kv_len"])

    with model.lora_stream_context(clean_len=delta_len):
        for layer_idx, layer in enumerate(model.encoder.layers):
            hidden_states = _self_attn_layer_bhsd(
                model,
                layer,
                hidden_states,
                k_bufs=enc_cache["k_bufs"],
                v_bufs=enc_cache["v_bufs"],
                layer_idx=layer_idx,
                write_start=cached_len,
                cur_len=target_len,
                capacity=enc_cap,
                rope=rope,
                attn_bias=attn_bias,
                is_causal=is_causal,
            )
        if model.encoder.final_layernorm is not None and not isinstance(
            model.encoder.final_layernorm, IdentityOp
        ):
            hidden_states = apply_module(model.encoder.final_layernorm)(hidden_states)

        use_self_attn = model.diffar_config.decoder_conditioning in SELF_ATTN_DECODER_MODES
        for layer_idx, layer in enumerate(model.decoder.layers):
            if use_self_attn:
                hidden_states = _self_attn_layer_bhsd(
                    model,
                    layer,
                    hidden_states,
                    k_bufs=dec_cache["k_bufs"],
                    v_bufs=dec_cache["v_bufs"],
                    layer_idx=layer_idx,
                    write_start=cached_len,
                    cur_len=target_len,
                    capacity=dec_cap,
                    rope=rope,
                    attn_bias=attn_bias,
                    is_causal=is_causal,
                )
            else:
                normed = apply_module(layer.input_layernorm)(hidden_states)
                if isinstance(normed, tuple):
                    normed, residual = normed
                else:
                    residual = hidden_states
                if layer.config.fp32_residual_connection:
                    residual = residual.float()
                attention = layer.cross_attention
                query = _project_cross_attention_q(attention, normed)
                key, value = _project_cross_attention_kv(attention, normed)
                if rope is not None:
                    query = _apply_rope(model, query, rope)
                    key = _apply_rope(model, key, rope)
                k_buf, v_buf = _write_kv_bhsd(
                    dec_cache["k_bufs"],
                    dec_cache["v_bufs"],
                    layer_idx,
                    key,
                    value,
                    start=cached_len,
                    capacity=dec_cap,
                )
                context_layer = _sdpa_from_bhsd_cache(
                    query, k_buf, v_buf, target_len, attn_bias=attn_bias, is_causal=is_causal
                )
                attention_output_with_bias = attention.linear_proj(context_layer)
                with layer.bias_dropout_add_exec_handler():
                    hidden_states = layer.cross_attn_bda(
                        layer.training, layer.config.bias_dropout_fusion
                    )(attention_output_with_bias, residual, layer.hidden_dropout)
                hidden_states = layer._forward_mlp(hidden_states)

    enc_cache["cached_len"] = target_len
    dec_cache["clean_len"] = target_len


def _encode_noisy_block_static(
    model,
    enc_cache: dict,
    noisy_block_ids: torch.Tensor,
    *,
    block_start: int,
    base_rope: torch.Tensor | None,
    graph_runner: "_DiffARBlockRefreshCUDAGraphRunner | None" = None,
) -> torch.Tensor:
    """Zero-copy noisy block encoding writing directly into static BHSD encoder buffers."""
    if graph_runner is not None and graph_runner.has_noisy_enc_graph:
        return graph_runner.run_noisy_encoder(noisy_block_ids, block_start)

    block_size = int(noisy_block_ids.size(1))
    hidden_states = _embed_position_range(model, noisy_block_ids, block_start)
    rope = base_rope[block_start : block_start + block_size].contiguous() if base_rope is not None else None
    cur_len = block_start + block_size
    enc_cap = int(enc_cache["max_kv_len"])
    with model.lora_stream_context(clean_len=0):
        for layer_idx, layer in enumerate(model.encoder.layers):
            hidden_states = _self_attn_layer_bhsd(
                model,
                layer,
                hidden_states,
                k_bufs=enc_cache["k_bufs"],
                v_bufs=enc_cache["v_bufs"],
                layer_idx=layer_idx,
                write_start=block_start,
                cur_len=cur_len,
                capacity=enc_cap,
                rope=rope,
                attn_bias=None,
                is_causal=False,
            )
    if model.encoder.final_layernorm is not None and not isinstance(
        model.encoder.final_layernorm, IdentityOp
    ):
        hidden_states = apply_module(model.encoder.final_layernorm)(hidden_states)
    return hidden_states


def _decode_one_fuse_token_static(
    model,
    hidden_states: torch.Tensor,
    *,
    position: int,
    dec_cache: dict,
    base_rope: torch.Tensor | None,
) -> torch.Tensor:
    """Zero-copy 1-token fuse+cs+ar decoder step writing directly into static BHSD decoder buffers."""
    rope = base_rope[position : position + 1] if base_rope is not None else None
    dec_cap = int(dec_cache["max_kv_len"])
    with model.lora_stream_context(clean_len=0):
        for layer_idx, layer in enumerate(model.decoder.layers):
            hidden_states = _self_attn_layer_bhsd(
                model,
                layer,
                hidden_states,
                k_bufs=dec_cache["k_bufs"],
                v_bufs=dec_cache["v_bufs"],
                layer_idx=layer_idx,
                write_start=position,
                cur_len=position + 1,
                capacity=dec_cap,
                rope=rope,
                attn_bias=None,
                is_causal=False,
            )
    if model.decoder.final_layernorm is not None and not isinstance(
        model.decoder.final_layernorm, IdentityOp
    ):
        hidden_states = apply_module(model.decoder.final_layernorm)(hidden_states)
    return hidden_states


def _rebuild_noisy_kv_stride_static(
    model,
    noisy_decoder_input: torch.Tensor,
    *,
    offset: int,
    block_start: int,
    dec_cache: dict,
    base_rope: torch.Tensor | None,
) -> None:
    """Zero-copy stride rebuild for fuse+cs+ar directly inside static BHSD decoder buffers."""
    n = int(noisy_decoder_input.size(0))
    if n != offset:
        raise ValueError(f"refresh rebuild expected {offset} positions, got {n}")
    rope = base_rope[block_start : block_start + n].contiguous() if base_rope is not None else None
    attn_bias = _build_causal_additive_bias(
        chunk_start=block_start,
        chunk_len=n,
        total_keys=block_start + n,
        dtype=noisy_decoder_input.dtype,
        device=noisy_decoder_input.device,
    )
    dec_cap = int(dec_cache["max_kv_len"])
    hidden_states = noisy_decoder_input
    with model.lora_stream_context(clean_len=0):
        for layer_idx, layer in enumerate(model.decoder.layers):
            hidden_states = _self_attn_layer_bhsd(
                model,
                layer,
                hidden_states,
                k_bufs=dec_cache["k_bufs"],
                v_bufs=dec_cache["v_bufs"],
                layer_idx=layer_idx,
                write_start=block_start,
                cur_len=block_start + n,
                capacity=dec_cap,
                rope=rope,
                attn_bias=attn_bias,
                is_causal=False,
            )


def _init_prefix_per_block_buffers_from_static(
    dec_clean_cache: dict,
    *,
    num_layers: int,
    block_size: int,
    keep_prefix_lists: bool,
) -> list[dict]:
    """Per-block scratch buffers for legacy prefix+cs+ar (cross-attention) from static BHSD clean cache."""
    clean_len = int(dec_clean_cache["clean_len"])
    cap = clean_len + 2 * int(block_size)
    layer_caches = []
    for layer_idx in range(num_layers):
        ck = dec_clean_cache["k_bufs"][layer_idx]
        cv = dec_clean_cache["v_bufs"][layer_idx]
        entry = {
            "prefix_keys": [],
            "prefix_values": [],
            "noisy_keys": [],
            "noisy_values": [],
            "clean_len": clean_len,
            "buf_capacity": cap,
            "buf_len": 0,
            "k_buf": None,
            "v_buf": None,
            "keep_prefix_lists": keep_prefix_lists,
        }
        if ck is not None and clean_len > 0:
            bsz, n_heads, _, head_dim = ck.shape
            kb = torch.zeros((bsz, n_heads, cap, head_dim), dtype=ck.dtype, device=ck.device)
            vb = torch.zeros_like(kb)
            kb[:, :, :clean_len, :].copy_(ck[:, :, :clean_len, :])
            vb[:, :, :clean_len, :].copy_(cv[:, :, :clean_len, :])
            entry["k_buf"] = kb
            entry["v_buf"] = vb
            entry["buf_len"] = clean_len
        layer_caches.append(entry)
    return layer_caches


class _DiffARBlockRefreshCUDAGraphRunner:
    """Captures and replays static-shape CUDA graphs for DiffAR fuse+cs+ar inference:
    (1) 1-token decoder step (fuse + 5L decoder + final norm + lm_head [+ greedy argmax]),
    (2) S-token noisy encoder block step (embed + 31L encoder [+ final norm]),
    (3) S-token clean commit block step (embed + 31L clean encoder + 5L clean decoder).

    All three graphs share one memory pool and the same static zero-initialized BHSD KV buffers
    as the parallel prompt prefill path (zero copies between prefill and graph replays).
    """

    def __init__(
        self,
        model,
        *,
        batch_size: int,
        block_size: int,
        cap: int,
        dtype: torch.dtype,
        device: torch.device,
        greedy_in_graph: bool,
        valid_vocab_size: int,
    ) -> None:
        self.model = model
        self.batch_size = int(batch_size)
        self.block_size = int(block_size)
        self.cap = int(cap)
        self.dtype = dtype
        self.device = device
        self.greedy_in_graph = bool(greedy_in_graph)
        self.valid_vocab_size = int(valid_vocab_size)
        self.has_clean_graph = False
        self.has_noisy_enc_graph = False

        enc_attn0 = model.encoder.layers[0].self_attention
        dec_attn0 = model.decoder.layers[0].self_attention
        h_kv_enc = int(enc_attn0.num_query_groups_per_partition)
        d_enc = int(enc_attn0.hidden_size_per_attention_head)
        h_kv_dec = int(dec_attn0.num_query_groups_per_partition)
        d_dec = int(dec_attn0.hidden_size_per_attention_head)
        hidden_size = int(model.config.hidden_size)

        self.enc_k_bufs = [
            torch.zeros((self.batch_size, h_kv_enc, self.cap, d_enc), dtype=dtype, device=device)
            for _ in range(len(model.encoder.layers))
        ]
        self.enc_v_bufs = [
            torch.zeros((self.batch_size, h_kv_enc, self.cap, d_enc), dtype=dtype, device=device)
            for _ in range(len(model.encoder.layers))
        ]
        self.dec_k_bufs = [
            torch.zeros((self.batch_size, h_kv_dec, self.cap, d_dec), dtype=dtype, device=device)
            for _ in range(len(model.decoder.layers))
        ]
        self.dec_v_bufs = [
            torch.zeros((self.batch_size, h_kv_dec, self.cap, d_dec), dtype=dtype, device=device)
            for _ in range(len(model.decoder.layers))
        ]

        self.base_rope = model._rope(self.cap).contiguous()
        self.pos_arange = torch.arange(self.cap, dtype=torch.long, device=device)
        idx = self.pos_arange
        upper = idx.unsqueeze(0) > idx.unsqueeze(1)  # [cap, cap]
        self.add_tril = torch.zeros((self.cap, self.cap), dtype=dtype, device=device).masked_fill(
            upper, float("-inf")
        )

        # Static graph I/O buffers
        self.dec_enc_h_in = torch.zeros((1, self.batch_size, hidden_size), dtype=dtype, device=device)
        self.dec_prev_tok_in = torch.zeros((self.batch_size, 1), dtype=torch.long, device=device)
        self.dec_is_null_in = torch.zeros((self.batch_size, 1), dtype=torch.bool, device=device)
        self.dec_pos_in = torch.zeros((1,), dtype=torch.long, device=device)
        self.dec_mask_in = torch.zeros((1, 1, 1, self.cap), dtype=dtype, device=device)

        self.noisy_ids_in = torch.zeros((self.batch_size, self.block_size), dtype=torch.long, device=device)
        self.noisy_pos_in = torch.arange(self.block_size, dtype=torch.long, device=device)
        self.noisy_mask_in = torch.zeros((1, 1, 1, self.cap), dtype=dtype, device=device)

        self.clean_ids_in = torch.zeros((self.batch_size, self.block_size), dtype=torch.long, device=device)
        self.clean_pos_in = torch.arange(self.block_size, dtype=torch.long, device=device)
        self.clean_mask_in = torch.zeros((1, 1, self.block_size, self.cap), dtype=dtype, device=device)

        self.dec_mask_in[0, 0, 0].copy_(self.add_tril[0])
        self.noisy_mask_in[0, 0, 0].copy_(self.add_tril[self.block_size - 1])
        self.clean_mask_in[0, 0].copy_(self.add_tril[: self.block_size])

        self._pool = torch.cuda.graph_pool_handle()
        self._capture_all()

    def _run_layer_in_graph(
        self,
        layer,
        hidden_states: torch.Tensor,
        k_buf: torch.Tensor,
        v_buf: torch.Tensor,
        pos_in: torch.Tensor,
        rope: torch.Tensor,
        mask_in: torch.Tensor,
    ) -> torch.Tensor:
        normed = apply_module(layer.input_layernorm)(hidden_states)
        if isinstance(normed, tuple):
            normed, residual = normed
        else:
            residual = hidden_states
        attention = layer.self_attention
        query, key, value = _project_self_attention_qkv(attention, normed)
        query = _apply_rope(self.model, query, rope)
        key = _apply_rope(self.model, key, rope)
        k_buf.index_copy_(2, pos_in, key.permute(1, 2, 0, 3))
        v_buf.index_copy_(2, pos_in, value.permute(1, 2, 0, 3))
        context_layer = _sdpa_from_bhsd_cache(query, k_buf, v_buf, None, attn_bias=mask_in)
        attention_output_with_bias = attention.linear_proj(context_layer)
        with layer.bias_dropout_add_exec_handler():
            hidden_states = layer.self_attn_bda(layer.training, layer.config.bias_dropout_fusion)(
                attention_output_with_bias, residual, layer.hidden_dropout
            )
        return layer._forward_mlp(hidden_states)

    def _decoder_step_body(self) -> torch.Tensor:
        h = _fuse_noisy_hidden_with_pos_ids(
            self.model,
            self.dec_enc_h_in,
            self.dec_prev_tok_in,
            self.dec_is_null_in,
            self.dec_pos_in,
        )
        rope = self.base_rope.index_select(0, self.dec_pos_in)
        with self.model.lora_stream_context(clean_len=0):
            for idx, layer in enumerate(self.model.decoder.layers):
                h = self._run_layer_in_graph(
                    layer,
                    h,
                    self.dec_k_bufs[idx],
                    self.dec_v_bufs[idx],
                    self.dec_pos_in,
                    rope,
                    self.dec_mask_in,
                )
        if self.model.decoder.final_layernorm is not None and not isinstance(
            self.model.decoder.final_layernorm, IdentityOp
        ):
            h = apply_module(self.model.decoder.final_layernorm)(h)
        step_logits = _cached_diffar_step_logits(self.model, h)[:, -1, :]
        if self.greedy_in_graph:
            return torch.argmax(step_logits[:, : self.valid_vocab_size], dim=-1, keepdim=True)
        return step_logits

    def _noisy_enc_body(self) -> torch.Tensor:
        h = _embed_with_position_ids(self.model, self.noisy_ids_in, self.noisy_pos_in)
        rope = self.base_rope.index_select(0, self.noisy_pos_in)
        with self.model.lora_stream_context(clean_len=0):
            for idx, layer in enumerate(self.model.encoder.layers):
                h = self._run_layer_in_graph(
                    layer,
                    h,
                    self.enc_k_bufs[idx],
                    self.enc_v_bufs[idx],
                    self.noisy_pos_in,
                    rope,
                    self.noisy_mask_in,
                )
        if self.model.encoder.final_layernorm is not None and not isinstance(
            self.model.encoder.final_layernorm, IdentityOp
        ):
            h = apply_module(self.model.encoder.final_layernorm)(h)
        return h

    def _clean_block_body(self) -> None:
        h = _embed_with_position_ids(self.model, self.clean_ids_in, self.clean_pos_in)
        rope = self.base_rope.index_select(0, self.clean_pos_in)
        with self.model.lora_stream_context(clean_len=self.block_size):
            for idx, layer in enumerate(self.model.encoder.layers):
                h = self._run_layer_in_graph(
                    layer,
                    h,
                    self.enc_k_bufs[idx],
                    self.enc_v_bufs[idx],
                    self.clean_pos_in,
                    rope,
                    self.clean_mask_in,
                )
            if self.model.encoder.final_layernorm is not None and not isinstance(
                self.model.encoder.final_layernorm, IdentityOp
            ):
                h = apply_module(self.model.encoder.final_layernorm)(h)
            for idx, layer in enumerate(self.model.decoder.layers):
                h = self._run_layer_in_graph(
                    layer,
                    h,
                    self.dec_k_bufs[idx],
                    self.dec_v_bufs[idx],
                    self.clean_pos_in,
                    rope,
                    self.clean_mask_in,
                )

    def _capture_all(self) -> None:
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                _ = self._clean_block_body()
                _ = self._noisy_enc_body()
                _ = self._decoder_step_body()
        torch.cuda.current_stream(self.device).wait_stream(stream)

        self.clean_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.clean_graph, pool=self._pool):
            self._clean_block_body()
        self.has_clean_graph = True

        self.noisy_enc_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.noisy_enc_graph, pool=self._pool):
            self.noisy_enc_out = self._noisy_enc_body()
        self.has_noisy_enc_graph = True

        self.dec_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.dec_graph, pool=self._pool):
            self.dec_out = self._decoder_step_body()

        self.zero_kv_buffers()

    def zero_kv_buffers(self) -> None:
        for buf in (*self.enc_k_bufs, *self.enc_v_bufs, *self.dec_k_bufs, *self.dec_v_bufs):
            buf.zero_()

    def run_clean_block(self, clean_ids: torch.Tensor, start: int) -> None:
        self.clean_ids_in.copy_(clean_ids)
        self.clean_pos_in.copy_(self.pos_arange[start : start + self.block_size])
        self.clean_mask_in[0, 0].copy_(self.add_tril[start : start + self.block_size])
        self.clean_graph.replay()

    def run_noisy_encoder(self, noisy_ids: torch.Tensor, block_start: int) -> torch.Tensor:
        self.noisy_ids_in.copy_(noisy_ids)
        self.noisy_pos_in.copy_(self.pos_arange[block_start : block_start + self.block_size])
        self.noisy_mask_in[0, 0, 0].copy_(self.add_tril[block_start + self.block_size - 1])
        self.noisy_enc_graph.replay()
        return self.noisy_enc_out

    def run_decoder_step(
        self,
        enc_h_step: torch.Tensor,
        prev_tok: torch.Tensor,
        is_null: torch.Tensor,
        position: int,
    ) -> torch.Tensor:
        self.dec_enc_h_in.copy_(enc_h_step)
        self.dec_prev_tok_in.copy_(prev_tok)
        self.dec_is_null_in.copy_(is_null)
        self.dec_pos_in.copy_(self.pos_arange[position : position + 1])
        self.dec_mask_in[0, 0, 0].copy_(self.add_tril[position])
        self.dec_graph.replay()
        return self.dec_out


def clear_diffar_cuda_graph_cache(model) -> None:
    """Release any cached CUDAGraph runners attached to a DiffARModel."""
    cache = getattr(model, "_diffar_cuda_graph_cache", None)
    if isinstance(cache, dict):
        cache.clear()


def _maybe_get_cuda_graph_runner(
    model,
    args,
    tokenizer,
    *,
    batch_size: int,
    block_size: int,
    max_kv_len: int,
    seq_length: int,
    device: torch.device,
    is_fuse_mode: bool,
) -> tuple[_DiffARBlockRefreshCUDAGraphRunner | None, int | None]:
    if not bool(getattr(args, "sample_use_cuda_graph", True)):
        return None, None
    if device.type != "cuda" or not is_fuse_mode or model.training:
        return None, None
    if model.position_embedding_type != "rope":
        return None, None
    if getattr(model.config, "multi_latent_attention", False):
        return None, None
    if getattr(model.config, "fp32_residual_connection", False):
        return None, None
    if parallel_state.get_tensor_model_parallel_world_size() != 1:
        return None, None
    if not hasattr(model.encoder.layers[0].self_attention, "num_query_groups_per_partition"):
        return None, None

    weight = model.shared_embedding_or_output_weight()
    dtype = weight.dtype
    vocab_dim = int(weight.size(0))
    valid_vocab_size = _infer_valid_vocab_size(args, tokenizer, vocab_dim)
    greedy_in_graph = (
        float(args.sample_temperature) == 0.0
        and _sample_token_synced is _DEFAULT_SAMPLE_TOKEN_SYNCED
    )
    cap = min(int(seq_length), max(int(block_size), ((int(max_kv_len) + 255) // 256) * 256))
    if cap % block_size != 0:
        cap = min(int(seq_length), ((cap + block_size - 1) // block_size) * block_size)

    cache = getattr(model, "_diffar_cuda_graph_cache", None)
    if cache is None:
        cache = {}
        model._diffar_cuda_graph_cache = cache

    key = (
        device.index,
        dtype,
        int(batch_size),
        int(block_size),
        int(cap),
        bool(greedy_in_graph),
        int(valid_vocab_size) if greedy_in_graph else 0,
    )
    runner = cache.get(key)
    if runner is None:
        if len(cache) >= 2:
            cache.clear()
            torch.cuda.empty_cache()
        runner = _DiffARBlockRefreshCUDAGraphRunner(
            model,
            batch_size=batch_size,
            block_size=block_size,
            cap=cap,
            dtype=dtype,
            device=device,
            greedy_in_graph=greedy_in_graph,
            valid_vocab_size=valid_vocab_size,
        )
        cache[key] = runner
    return runner, valid_vocab_size


@torch.inference_mode()
def generate_block_refresh_cached(model, prompt: torch.Tensor, tokenizer, args, stop_callback=None) -> torch.Tensor:
    """KV-cached generation for prefix+cs+ar (Prefix+CS+AR).

    Semantically mirrors sample_diffar_megatron.generate_diffar run with
    --sample-use-kv-cache off, encoder_refresh=block: identical token stream up
    to floating-point reduction order in attention.
    """
    if args.diffar_decoder_conditioning not in BLOCK_REFRESH_CONDITIONINGS:
        raise ValueError(
            "generate_block_refresh_cached requires --diffar-decoder-conditioning in "
            f"{sorted(BLOCK_REFRESH_CONDITIONINGS)}, got {args.diffar_decoder_conditioning!r}."
        )
    if args.diffar_clean_compression != "none":
        raise ValueError("generate_block_refresh_cached requires --diffar-clean-compression none.")
    if args.diffar_refresh_mode != "block":
        raise ValueError("generate_block_refresh_cached requires --diffar-refresh-mode block.")
    if getattr(model.config, "multi_latent_attention", False):
        raise ValueError("DiffAR block-refresh KV-cache generation does not support MLA yet.")

    is_fuse_mode = args.diffar_decoder_conditioning in FUSE_CONDITIONING_MODES
    eod_token_id = int(getattr(model.diffar_config, "eod_token_id", -1))
    block_size = int(args.diffar_block_size)
    mask_token_id = int(args.diffar_mask_token_id)
    max_new_tokens = int(args.sample_max_new_tokens)
    if max_new_tokens <= 0:
        return prompt

    seq_length = int(args.seq_length)
    max_prefix_len = max(seq_length - block_size, 0)
    if seq_length % block_size != 0:
        raise ValueError(f"seq_length={seq_length} must be divisible by block_size={block_size}")
    if mask_token_id < 0:
        raise ValueError("--diffar-mask-token-id must resolve to a non-negative token id")

    device = prompt.device
    batch_size = prompt.size(0)
    initial_curr_len = min(prompt.size(1), max_prefix_len) if max_prefix_len > 0 else 0
    initial_residual = initial_curr_len % block_size
    n_blocks = math.ceil((max_new_tokens + initial_residual) / block_size)
    generator = torch.Generator(device=device)
    generator.manual_seed(int(args.seed))

    stop_eos_id = _resolve_stop_eos_token_id(tokenizer, args)
    out = prompt
    valid_vocab_size = None
    emitted_new_tokens = 0
    stop_now = False
    max_kv_len = min(seq_length, max(block_size, ((initial_curr_len // block_size) + n_blocks) * block_size))
    graph_runner, graph_valid_vocab = _maybe_get_cuda_graph_runner(
        model,
        args,
        tokenizer,
        batch_size=batch_size,
        block_size=block_size,
        max_kv_len=max_kv_len,
        seq_length=seq_length,
        device=device,
        is_fuse_mode=is_fuse_mode,
    )
    if graph_runner is not None:
        valid_vocab_size = graph_valid_vocab
        encoder_cache = {
            "cached_len": 0,
            "prefix_start_idx": 0,
            "max_kv_len": graph_runner.cap,
            "k_bufs": graph_runner.enc_k_bufs,
            "v_bufs": graph_runner.enc_v_bufs,
        }
        dec_clean_cache = {
            "clean_len": 0,
            "max_kv_len": graph_runner.cap,
            "k_bufs": graph_runner.dec_k_bufs,
            "v_bufs": graph_runner.dec_v_bufs,
        }
        base_rope = graph_runner.base_rope
    else:
        encoder_cache, dec_clean_cache = _init_block_refresh_static_caches(
            model, max_kv_len=max_kv_len, is_fuse_mode=is_fuse_mode, block_size=block_size
        )
        base_rope = (
            model._rope(max_kv_len).contiguous()
            if model.position_embedding_type == "rope"
            else None
        )

    noisy_block = torch.empty((batch_size, block_size), dtype=torch.long, device=device)
    finished = (
        torch.zeros((batch_size,), dtype=torch.bool, device=device)
        if stop_eos_id is not None
        else None
    )

    for _ in range(n_blocks):
        prefix_start_idx = max(0, int(out.size(1)) - max_prefix_len) if max_prefix_len > 0 else int(out.size(1))
        x0 = out[:, -max_prefix_len:] if max_prefix_len > 0 else out[:, :0]
        curr_len = x0.size(1)
        aligned_len = (curr_len // block_size) * block_size
        residual = curr_len - aligned_len
        block_start = aligned_len

        # 1) extend encoder clean cache + decoder clean-stream KV cache (parallel prefill / CUDAGraph commit).
        _extend_block_refresh_caches_static(
            model,
            encoder_cache,
            dec_clean_cache,
            x0[:, :aligned_len],
            block_size=block_size,
            base_rope=base_rope,
            prefix_start_idx=prefix_start_idx,
            graph_runner=graph_runner,
        )

        # 2) encode the noisy block once (residual tokens + MASKs).
        noisy_block.fill_(mask_token_id)
        if residual > 0:
            noisy_block[:, :residual].copy_(x0[:, aligned_len:curr_len])
        noisy_encoder_hidden = _encode_noisy_block_static(
            model,
            encoder_cache,
            noisy_block,
            block_start=block_start,
            base_rope=base_rope,
            graph_runner=graph_runner,
        )

        # 3) legacy per-block buffers only for prefix+cs+ar; fuse+cs+ar uses dec_clean_cache directly.
        layer_caches = (
            None
            if is_fuse_mode
            else _init_prefix_per_block_buffers_from_static(
                dec_clean_cache,
                num_layers=len(model.decoder.layers),
                block_size=block_size,
                keep_prefix_lists=False,
            )
        )

        block_tokens = []
        prev_emitted: torch.Tensor | None = None
        for offset in range(block_size):
            position = block_start + offset
            hidden_states = noisy_encoder_hidden[offset : offset + 1]
            if is_fuse_mode:
                prev_tok, is_null = _fuse_step_prev_and_null(
                    x0,
                    prev_emitted,
                    block_start=block_start,
                    offset=offset,
                    batch_size=batch_size,
                    device=device,
                    eod_token_id=eod_token_id,
                )
                if graph_runner is not None:
                    graph_out = graph_runner.run_decoder_step(hidden_states, prev_tok, is_null, position)
                    if offset < residual:
                        token = x0[:, aligned_len + offset : aligned_len + offset + 1]
                    else:
                        if graph_runner.greedy_in_graph:
                            token = graph_out.clone()
                        else:
                            if valid_vocab_size is None:
                                valid_vocab_size = _infer_valid_vocab_size(
                                    args, tokenizer, graph_out.size(-1)
                                )
                            token = _sample_token_synced(graph_out, generator, args, valid_vocab_size)
                        token, hit_eos = _update_eos_finished(token, finished, stop_eos_id)
                        block_tokens.append(token)
                        emitted_new_tokens += 1
                        if emitted_new_tokens >= max_new_tokens or hit_eos:
                            stop_now = True
                            break
                    prev_emitted = token
                    continue

                hidden_states = model._fuse_noisy_hidden(
                    hidden_states,
                    prev_tok,
                    prev_is_null=is_null,
                    noisy_position_offset=position,
                )
                decoded = _decode_one_fuse_token_static(
                    model,
                    hidden_states,
                    position=position,
                    dec_cache=dec_clean_cache,
                    base_rope=base_rope,
                )
            else:
                decoded = _decode_one_block_refresh_token_cached(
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
                logits = _cached_diffar_step_logits(model, decoded)
                step_logits = logits[:, -1, :]
                if valid_vocab_size is None:
                    valid_vocab_size = _infer_valid_vocab_size(
                        args, tokenizer, step_logits.size(-1)
                    )
                token = _sample_token_synced(step_logits, generator, args, valid_vocab_size)
                token, hit_eos = _update_eos_finished(token, finished, stop_eos_id)
                block_tokens.append(token)
                emitted_new_tokens += 1
                if emitted_new_tokens >= max_new_tokens or hit_eos:
                    stop_now = True
                    break

            prev_emitted = token
            if not is_fuse_mode:
                _append_prefix_token_to_decoder_cache(
                    model,
                    layer_caches,
                    token,
                    position=position,
                    base_rope=base_rope,
                )

        if block_tokens:
            out = torch.cat([out, torch.cat(block_tokens, dim=1)], dim=1)
        if stop_now:
            break
        if (
            stop_callback is not None
            and batch_size == 1
            and stop_callback(out[0, prompt.size(1) :])
        ):
            break

    return out[:, : prompt.size(1) + max_new_tokens]


_PRINTED = False  # one-shot stride statistics line


def _rebuild_noisy_kv_stride(
    model,
    noisy_decoder_input: torch.Tensor,
    *,
    offset: int,
    block_start: int,
    layer_caches: list[dict],
    dec_clean_cache: dict,
    base_rope: torch.Tensor | None,
) -> None:
    """Re-derive the noisy-stream K/V of block positions [0, offset) from refreshed decoder inputs."""
    n = noisy_decoder_input.size(0)
    if n != offset:
        raise ValueError(f"refresh rebuild expected {offset} positions, got {n}")
    is_fuse_mode = model.diffar_config.decoder_conditioning in FUSE_CONDITIONING_MODES
    use_self_attn = model.diffar_config.decoder_conditioning in SELF_ATTN_DECODER_MODES
    device = noisy_decoder_input.device
    rope = base_rope[block_start : block_start + n].contiguous() if base_rope is not None else None
    q_pos = torch.arange(n, device=device).unsqueeze(1)
    hidden_states = noisy_decoder_input
    with model.lora_stream_context(clean_len=0):
        for layer_idx, (layer, cache) in enumerate(zip(model.decoder.layers, layer_caches)):
            normed_decoder = apply_module(layer.input_layernorm)(hidden_states)
            if isinstance(normed_decoder, tuple):
                normed_decoder, residual = normed_decoder
            else:
                residual = hidden_states
            if layer.config.fp32_residual_connection:
                residual = residual.float()

            if use_self_attn:
                attention = layer.self_attention
                query, key, value = _project_self_attention_qkv(attention, normed_decoder)
                bda = layer.self_attn_bda
            else:
                attention = layer.cross_attention
                query = _project_cross_attention_q(attention, normed_decoder)
                key, value = _project_cross_attention_kv(attention, normed_decoder)
                bda = layer.cross_attn_bda
            if rope is not None:
                query = _apply_rope(model, query, rope)
                key = _apply_rope(model, key, rope)

            clean_key = dec_clean_cache["keys"][layer_idx]
            clean_value = dec_clean_cache["values"][layer_idx]
            n_clean = clean_key.size(0) if clean_key is not None else 0
            if is_fuse_mode:
                full_key = torch.cat([k for k in (clean_key, key) if k is not None], dim=0)
                full_value = torch.cat([v for v in (clean_value, value) if v is not None], dim=0)
                k_pos = torch.arange(n_clean + n, device=device).unsqueeze(0)
                allowed = (k_pos < n_clean) | ((k_pos >= n_clean) & ((k_pos - n_clean) <= q_pos))
            else:
                prefix_key = torch.cat(cache["prefix_keys"], dim=0) if cache["prefix_keys"] else None
                prefix_value = torch.cat(cache["prefix_values"], dim=0) if cache["prefix_values"] else None
                if prefix_key is None or prefix_key.size(0) != n:
                    got = 0 if prefix_key is None else prefix_key.size(0)
                    raise ValueError(
                        f"refresh rebuild: {got} prefix keys for {n} block positions"
                    )
                n_prefix = n
                full_key = torch.cat([k for k in (prefix_key, clean_key, key) if k is not None], dim=0)
                full_value = torch.cat([v for v in (prefix_value, clean_value, value) if v is not None], dim=0)
                k_pos = torch.arange(2 * n + n_clean, device=device).unsqueeze(0)
                allowed = (
                    ((k_pos < n_prefix) & (k_pos < q_pos))
                    | ((k_pos >= n_prefix) & (k_pos < n_prefix + n_clean))
                    | ((k_pos >= n_prefix + n_clean) & ((k_pos - n_prefix - n_clean) <= q_pos))
                )
            attention_mask = (~allowed).unsqueeze(0).unsqueeze(0)
            context_layer = _dense_attention_from_megatron_mask(query, full_key, full_value, attention_mask)
            attention_output_with_bias = attention.linear_proj(context_layer)
            with layer.bias_dropout_add_exec_handler():
                hidden_states = bda(layer.training, layer.config.bias_dropout_fusion)(
                    attention_output_with_bias, residual, layer.hidden_dropout
                )
            hidden_states = layer._forward_mlp(hidden_states)
            if "buf_capacity" in cache:
                clen = int(cache["clean_len"])
                k_buf = cache["k_buf"]
                v_buf = cache["v_buf"]
                if k_buf is None:
                    _, bsz, n_heads, head_dim = key.shape
                    cap = int(cache["buf_capacity"])
                    k_buf = torch.empty((bsz, n_heads, cap, head_dim), dtype=key.dtype, device=key.device)
                    v_buf = torch.empty_like(k_buf)
                    cache["k_buf"] = k_buf
                    cache["v_buf"] = v_buf
                if is_fuse_mode:
                    k_buf[:, :, clen : clen + n, :].copy_(key.permute(1, 2, 0, 3))
                    v_buf[:, :, clen : clen + n, :].copy_(value.permute(1, 2, 0, 3))
                    cache["buf_len"] = clen + n
                else:
                    k_buf[:, :, clen : clen + n, :].copy_(prefix_key.permute(1, 2, 0, 3))
                    v_buf[:, :, clen : clen + n, :].copy_(prefix_value.permute(1, 2, 0, 3))
                    k_buf[:, :, clen + n : clen + 2 * n, :].copy_(key.permute(1, 2, 0, 3))
                    v_buf[:, :, clen + n : clen + 2 * n, :].copy_(value.permute(1, 2, 0, 3))
                    cache["buf_len"] = clen + 2 * n
            else:
                cache["noisy_keys"] = [key]
                cache["noisy_values"] = [value]


@torch.inference_mode()
def generate_stride(model, prompt: torch.Tensor, tokenizer, args, stop_callback=None) -> torch.Tensor:
    """Stride-k refresh generation (see module docstring).  Steps (1) and the prefix/clean caches are the
    stock ones; only the encoder refresh inside the block loop is new."""
    if args.diffar_decoder_conditioning not in BLOCK_REFRESH_CONDITIONINGS:
        raise ValueError(
            "generate_stride requires --diffar-decoder-conditioning in "
            f"{sorted(BLOCK_REFRESH_CONDITIONINGS)}, got {args.diffar_decoder_conditioning!r}."
        )
    if args.diffar_clean_compression != "none":
        raise ValueError("generate_stride requires --diffar-clean-compression none.")
    if args.diffar_refresh_mode not in ("block", "token"):
        raise ValueError(
            f"generate_stride requires --diffar-refresh-mode block or token, got {args.diffar_refresh_mode!r}."
        )
    if getattr(model.config, "multi_latent_attention", False):
        raise ValueError("DiffAR block-refresh KV-cache generation does not support MLA yet.")

    is_fuse_mode = args.diffar_decoder_conditioning in FUSE_CONDITIONING_MODES
    eod_token_id = int(getattr(model.diffar_config, "eod_token_id", -1))
    block_size = int(args.diffar_block_size)
    raw_stride = int(getattr(args, "diffar_refresh_stride", 0) or 0)
    if args.diffar_refresh_mode == "token":
        # Token refresh (re-encode the noisy block before every decoder step) is exactly stride 1.
        if not is_fuse_mode:
            raise ValueError(
                "generate_stride supports --diffar-refresh-mode token only for fuse conditioning; "
                "use non-cached sampling for other conditionings."
            )
        if raw_stride > 0:
            raise ValueError("--diffar-refresh-stride requires --diffar-refresh-mode block")
        stride = 1
    else:
        stride = raw_stride or block_size
    if stride < 1:
        raise ValueError(f"--diffar-refresh-stride must be >= 1, got {stride}")
    mask_token_id = int(args.diffar_mask_token_id)
    max_new_tokens = int(args.sample_max_new_tokens)
    if max_new_tokens <= 0:
        return prompt

    seq_length = int(args.seq_length)
    max_prefix_len = max(seq_length - block_size, 0)
    if seq_length % block_size != 0:
        raise ValueError(f"seq_length={seq_length} must be divisible by block_size={block_size}")
    if mask_token_id < 0:
        raise ValueError("--diffar-mask-token-id must resolve to a non-negative token id")

    device = prompt.device
    batch_size = prompt.size(0)
    initial_curr_len = min(prompt.size(1), max_prefix_len) if max_prefix_len > 0 else 0
    initial_residual = initial_curr_len % block_size
    n_blocks = math.ceil((max_new_tokens + initial_residual) / block_size)
    generator = torch.Generator(device=device)
    generator.manual_seed(int(args.seed))

    stop_eos_id = _resolve_stop_eos_token_id(tokenizer, args)
    out = prompt
    valid_vocab_size = None
    stop_now = False
    max_kv_len = min(seq_length, max(block_size, ((initial_curr_len // block_size) + n_blocks) * block_size))
    graph_runner, graph_valid_vocab = _maybe_get_cuda_graph_runner(
        model,
        args,
        tokenizer,
        batch_size=batch_size,
        block_size=block_size,
        max_kv_len=max_kv_len,
        seq_length=seq_length,
        device=device,
        is_fuse_mode=is_fuse_mode,
    )
    if graph_runner is not None:
        valid_vocab_size = graph_valid_vocab
        encoder_cache = {
            "cached_len": 0,
            "prefix_start_idx": 0,
            "max_kv_len": graph_runner.cap,
            "k_bufs": graph_runner.enc_k_bufs,
            "v_bufs": graph_runner.enc_v_bufs,
        }
        dec_clean_cache = {
            "clean_len": 0,
            "max_kv_len": graph_runner.cap,
            "k_bufs": graph_runner.dec_k_bufs,
            "v_bufs": graph_runner.dec_v_bufs,
        }
        base_rope = graph_runner.base_rope
    else:
        encoder_cache, dec_clean_cache = _init_block_refresh_static_caches(
            model, max_kv_len=max_kv_len, is_fuse_mode=is_fuse_mode, block_size=block_size
        )
        base_rope = (
            model._rope(max_kv_len).contiguous()
            if model.position_embedding_type == "rope"
            else None
        )

    noisy_block = torch.empty((batch_size, block_size), dtype=torch.long, device=device)
    finished = (
        torch.zeros((batch_size,), dtype=torch.bool, device=device)
        if stop_eos_id is not None
        else None
    )
    emitted = 0  # generated tokens since the prompt end (residual prompt tokens do not count)
    stats = {"encoder_passes": 0, "kv_rebuilds": 0, "blocks": 0, "decoder_steps": 0}

    global _PRINTED
    for _ in range(n_blocks):
        prefix_start_idx = max(0, int(out.size(1)) - max_prefix_len) if max_prefix_len > 0 else int(out.size(1))
        x0 = out[:, -max_prefix_len:] if max_prefix_len > 0 else out[:, :0]
        curr_len = x0.size(1)
        aligned_len = (curr_len // block_size) * block_size
        residual = curr_len - aligned_len
        block_start = aligned_len

        # 1) extend encoder clean cache + decoder clean-stream KV cache (parallel prefill / CUDAGraph commit).
        _extend_block_refresh_caches_static(
            model,
            encoder_cache,
            dec_clean_cache,
            x0[:, :aligned_len],
            block_size=block_size,
            base_rope=base_rope,
            prefix_start_idx=prefix_start_idx,
            graph_runner=graph_runner,
        )

        # 2) encode the noisy block once at block start (residual tokens + MASKs).
        noisy_block.fill_(mask_token_id)
        if residual > 0:
            noisy_block[:, :residual].copy_(x0[:, aligned_len:curr_len])
        noisy_encoder_hidden = _encode_noisy_block_static(
            model,
            encoder_cache,
            noisy_block,
            block_start=block_start,
            base_rope=base_rope,
            graph_runner=graph_runner,
        )
        stats["encoder_passes"] += 1
        stats["blocks"] += 1

        # 3) legacy per-block buffers only for prefix+cs+ar; fuse+cs+ar uses dec_clean_cache directly.
        layer_caches = (
            None
            if is_fuse_mode
            else _init_prefix_per_block_buffers_from_static(
                dec_clean_cache,
                num_layers=len(model.decoder.layers),
                block_size=block_size,
                keep_prefix_lists=True,
            )
        )
        legacy_dec_clean_for_prefix = None
        if not is_fuse_mode:
            clen = int(dec_clean_cache["clean_len"])
            legacy_dec_clean_for_prefix = {
                "clean_len": clen,
                "keys": [
                    (kb[:, :, :clen, :].permute(2, 0, 1, 3).contiguous() if kb is not None and clen > 0 else None)
                    for kb in dec_clean_cache["k_bufs"]
                ],
                "values": [
                    (vb[:, :, :clen, :].permute(2, 0, 1, 3).contiguous() if vb is not None and clen > 0 else None)
                    for vb in dec_clean_cache["v_bufs"]
                ],
            }

        block_tokens = []
        block_prev_tokens: list[torch.Tensor] = []
        block_prev_nulls: list[torch.Tensor] = []
        prev_emitted: torch.Tensor | None = None
        for offset in range(block_size):
            position = block_start + offset
            if offset > residual and (offset - residual) % stride == 0:
                noisy_block.fill_(mask_token_id)
                if residual > 0:
                    noisy_block[:, :residual].copy_(x0[:, aligned_len:curr_len])
                if block_tokens:
                    noisy_block[:, residual:offset].copy_(torch.cat(block_tokens, dim=1))
                noisy_encoder_hidden = _encode_noisy_block_static(
                    model,
                    encoder_cache,
                    noisy_block,
                    block_start=block_start,
                    base_rope=base_rope,
                    graph_runner=graph_runner,
                )
                stats["encoder_passes"] += 1
                rebuild_input = noisy_encoder_hidden[:offset]
                if is_fuse_mode:
                    prev_chunk = torch.cat(block_prev_tokens, dim=1)
                    null_chunk = torch.cat(block_prev_nulls, dim=1)
                    rebuild_input = model._fuse_noisy_hidden(
                        rebuild_input,
                        prev_chunk,
                        prev_is_null=null_chunk,
                        noisy_position_offset=block_start,
                    )
                    _rebuild_noisy_kv_stride_static(
                        model,
                        rebuild_input,
                        offset=offset,
                        block_start=block_start,
                        dec_cache=dec_clean_cache,
                        base_rope=base_rope,
                    )
                else:
                    _rebuild_noisy_kv_stride(
                        model,
                        rebuild_input,
                        offset=offset,
                        block_start=block_start,
                        layer_caches=layer_caches,
                        dec_clean_cache=legacy_dec_clean_for_prefix,
                        base_rope=base_rope,
                    )
                stats["kv_rebuilds"] += 1

            # 4) single-token decoder step.
            hidden_states = noisy_encoder_hidden[offset : offset + 1]
            if is_fuse_mode:
                prev_tok, is_null = _fuse_step_prev_and_null(
                    x0,
                    prev_emitted,
                    block_start=block_start,
                    offset=offset,
                    batch_size=batch_size,
                    device=device,
                    eod_token_id=eod_token_id,
                )
                block_prev_tokens.append(prev_tok)
                block_prev_nulls.append(is_null)
                if graph_runner is not None:
                    graph_out = graph_runner.run_decoder_step(hidden_states, prev_tok, is_null, position)
                    stats["decoder_steps"] += 1
                    if offset < residual:
                        token = x0[:, aligned_len + offset : aligned_len + offset + 1]
                    else:
                        if graph_runner.greedy_in_graph:
                            token = graph_out.clone()
                        else:
                            if valid_vocab_size is None:
                                valid_vocab_size = _infer_valid_vocab_size(
                                    args, tokenizer, graph_out.size(-1)
                                )
                            token = _sample_token_synced(graph_out, generator, args, valid_vocab_size)
                        token, hit_eos = _update_eos_finished(token, finished, stop_eos_id)
                        block_tokens.append(token)
                        emitted += 1
                        if emitted >= max_new_tokens or hit_eos:
                            stop_now = True
                            break
                    prev_emitted = token
                    continue

                hidden_states = model._fuse_noisy_hidden(
                    hidden_states,
                    prev_tok,
                    prev_is_null=is_null,
                    noisy_position_offset=position,
                )
                decoded = _decode_one_fuse_token_static(
                    model,
                    hidden_states,
                    position=position,
                    dec_cache=dec_clean_cache,
                    base_rope=base_rope,
                )
            else:
                decoded = _decode_one_block_refresh_token_cached(
                    model,
                    hidden_states,
                    position=position,
                    layer_caches=layer_caches,
                    dec_clean_cache=legacy_dec_clean_for_prefix,
                    base_rope=base_rope,
                )
            stats["decoder_steps"] += 1

            if offset < residual:
                token = x0[:, aligned_len + offset : aligned_len + offset + 1]
            else:
                logits = _cached_diffar_step_logits(model, decoded)
                step_logits = logits[:, -1, :]
                if valid_vocab_size is None:
                    valid_vocab_size = _infer_valid_vocab_size(args, tokenizer, step_logits.size(-1))
                token = _sample_token_synced(step_logits, generator, args, valid_vocab_size)
                token, hit_eos = _update_eos_finished(token, finished, stop_eos_id)
                block_tokens.append(token)
                emitted += 1
                if emitted >= max_new_tokens or hit_eos:
                    stop_now = True
                    break

            prev_emitted = token
            if not is_fuse_mode:
                _append_prefix_token_to_decoder_cache(
                    model, layer_caches, token, position=position, base_rope=base_rope
                )

        if block_tokens:
            out = torch.cat([out, torch.cat(block_tokens, dim=1)], dim=1)
        if stop_now:
            break
        if (
            stop_callback is not None
            and batch_size == 1
            and stop_callback(out[0, prompt.size(1) :])
        ):
            break

    if not _PRINTED:
        _PRINTED = True
        blocks = max(1, stats["blocks"])
        print_rank_0(
            f"[stride] diffar_refresh_stride={stride} block_size={block_size}: "
            f"encoder passes per block = {stats['encoder_passes'] / blocks:.2f} "
            f"(S/K = {block_size / stride:.2f} for full blocks), "
            f"noisy-KV rebuilds per block = {stats['kv_rebuilds'] / blocks:.2f}, "
            f"decoder steps per block = {stats['decoder_steps'] / blocks:.1f}, blocks = {stats['blocks']}"
        )
    return out[:, : prompt.size(1) + max_new_tokens]


def main() -> None:
    initialize_megatron(
        extra_args_provider=_add_sampling_args,
        args_defaults={"tokenizer_type": "GPT2BPETokenizer"},
    )
    args = get_args()
    if args.pipeline_model_parallel_size > 1:
        raise ValueError("This DiffAR sampler expects pipeline model parallel size 1.")
    if args.context_parallel_size > 1:
        raise ValueError("This DiffAR sampler expects context parallel size 1.")
    if parallel_state.get_data_parallel_world_size() > 1:
        raise ValueError("Sampling expects data parallel size 1; launch only TP_SIZE ranks.")
    if args.padded_vocab_size is None:
        raise ValueError("Pass --padded-vocab-size to match the checkpoint embedding shape.")
    _validate_clean_compression_args(args)
    _validate_mdlm_args(args)
    if (
        args.diffar_clean_compression != "none"
        and getattr(args, "sample_use_encoder_kv_cache", False)
        and not (
            args.diffar_clean_compression == "qformer"
            and getattr(args, "diffar_clean_qformer_use_kv_cache", False)
        )
    ):
        raise ValueError("Encoder KV-cache sampling is not supported with clean compression yet.")

    torch.manual_seed(int(args.seed))
    torch.cuda.manual_seed(int(args.seed))

    encoder_layers = int(args.encoder_num_layers or args.num_layers)
    decoder_layers = (
        int(args.decoder_num_layers)
        if args.decoder_num_layers is not None
        else int(args.num_layers)
    )
    keep_base = os.environ.get("DIFFAR_EVAL_KEEP_BASE_NUM_LAYERS")
    if keep_base == "1":
        args.num_layers = encoder_layers
    elif keep_base == "0" or args.diffar_decoder_conditioning in FUSE_CONDITIONING_MODES:
        args.num_layers = encoder_layers + decoder_layers

    tokenizer = build_tokenizer(args)
    if int(getattr(args, "diffar_eod_token_id", -1)) == -1:
        eod = getattr(tokenizer, "eod", None)
        args.diffar_eod_token_id = int(eod) if eod is not None else -2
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

    outputs = generate_diffar(model, prompt, tokenizer, args)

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
                    int(args.diffar_block_size),
                    args.sample_block_boundary_annotation,
                )
                completion = _decode_with_block_boundaries(
                    tokenizer,
                    completion_ids,
                    int(args.diffar_block_size),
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
                }
            )
            if args.sample_block_boundary_annotation:
                records[-1].update(
                    {
                        "raw_completion": raw_completion,
                        "raw_text": raw_full_text,
                        "block_size": int(args.diffar_block_size),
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
