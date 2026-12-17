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
from megatron.core.typed_torch import apply_module
from megatron.training import get_args, print_rank_0
from megatron.training.arguments import core_transformer_config_from_args
from megatron.training.checkpointing import load_checkpoint
from megatron.training.initialize import initialize_megatron
from megatron.training.training import get_model, unwrap_model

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
from megatron_diffar.model import build_diffar_model_from_args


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
        ],
        default="tok",
    )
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
    get_args().gradient_accumulation_fusion = False
    model = get_model(_diffar_model_provider, ModelType.encoder_or_decoder, wrap_with_ddp=False)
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
    if args.diffar_decoder_conditioning == "prefix+cs+ar" and mode != "none":
        raise ValueError(
            "--diffar-decoder-conditioning prefix+cs+ar "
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
            if args.diffar_decoder_conditioning == "prefix+cs+ar"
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
            if args.diffar_decoder_conditioning == "prefix+cs+ar"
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
            if args.diffar_decoder_conditioning == "prefix+cs+ar"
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
    if args.diffar_decoder_conditioning in {"prefix+cl", "prefix+cs", "prefix+cs+ar", "tok+cl"}:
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
    if model.diffar_config.decoder_conditioning in {
        "prefix+cs",
        "prefix+cs+ar",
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
    output = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, dropout_p=0.0)
    output = output.permute(2, 0, 1, 3).contiguous()
    return output.view(output.size(0), output.size(1), -1)


def _sdpa_from_bhsd_cache(
    query_sbhd: torch.Tensor,
    key_bhsd: torch.Tensor,
    value_bhsd: torch.Tensor,
    cur_len: int,
    attn_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run SDPA directly on pre-allocated [B, H_kv, max_kv, D] buffers without permute/cat copies."""
    q = query_sbhd.permute(1, 2, 0, 3).contiguous()
    k = key_bhsd[:, :, :cur_len, :]
    v = value_bhsd[:, :, :cur_len, :]
    enable_gqa = q.size(1) != k.size(1)
    output = F.scaled_dot_product_attention(
        q,
        k,
        v,
        attn_mask=attn_bias,
        dropout_p=0.0,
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

    if model.decoder.final_layernorm is not None:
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


@torch.inference_mode()
def generate_diffar(model, prompt: torch.Tensor, tokenizer, args) -> torch.Tensor:
    if getattr(args, "diffar_clean_qformer_use_kv_cache", False) and not getattr(
        args, "sample_use_kv_cache", False
    ):
        raise ValueError("--diffar-clean-qformer-use-kv-cache requires --sample-use-kv-cache")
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
        return generate_diffar_cached(model, prompt, tokenizer, args)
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
        clean_stream_mode = args.diffar_decoder_conditioning in {
            "prefix+cs",
            "prefix+cs+ar",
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
            clean_len = block_start // int(args.diffar_clean_compression_rate)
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
            block_tokens.append(token)
            emitted_new_tokens += 1
            hit_eos = (
                stop_eos_id is not None
                and batch_size == 1
                and int(token[0, 0].item()) == stop_eos_id
            )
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

    return out[:, : prompt.size(1) + max_new_tokens]


@torch.inference_mode()
def generate_diffar_cached(model, prompt: torch.Tensor, tokenizer, args) -> torch.Tensor:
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
            block_tokens.append(token)
            emitted_new_tokens += 1
            hit_eos = (
                stop_eos_id is not None
                and batch_size == 1
                and int(token[0, 0].item()) == stop_eos_id
            )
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


def _init_block_refresh_per_block_buffers(
    dec_clean_cache: dict,
    *,
    num_layers: int,
    block_size: int,
    keep_prefix_lists: bool,
) -> list[dict]:
    """Initialize per-block SDPA [B, H_kv, clean_len + 2*S, D] KV buffers once per block."""
    clean_len = int(dec_clean_cache["clean_len"])
    cap = clean_len + 2 * int(block_size)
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
    """One noisy-stream decoder step using pre-allocated contiguous [B, H_kv, cap, D] SDPA buffers."""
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
            hidden_states = layer.cross_attn_bda(layer.training, layer.config.bias_dropout_fusion)(
                attention_output_with_bias, residual, layer.hidden_dropout
            )
        hidden_states = layer._forward_mlp(hidden_states)

    if model.decoder.final_layernorm is not None:
        hidden_states = apply_module(model.decoder.final_layernorm)(hidden_states)
    return hidden_states


@torch.inference_mode()
def generate_block_refresh_cached(model, prompt: torch.Tensor, tokenizer, args) -> torch.Tensor:
    """KV-cached generation for prefix+cs+ar (Prefix+CS+AR).

    Semantically mirrors sample_diffar_megatron.generate_diffar run with
    --sample-use-kv-cache off, encoder_refresh=block: identical token stream up
    to floating-point reduction order in attention.
    """
    if args.diffar_decoder_conditioning != BLOCK_REFRESH_CONDITIONING:
        raise ValueError(
            "generate_block_refresh_cached requires "
            f"--diffar-decoder-conditioning {BLOCK_REFRESH_CONDITIONING}, got "
            f"{args.diffar_decoder_conditioning!r}."
        )
    if args.diffar_clean_compression != "none":
        raise ValueError("generate_block_refresh_cached requires --diffar-clean-compression none.")
    if args.diffar_refresh_mode != "block":
        raise ValueError("generate_block_refresh_cached requires --diffar-refresh-mode block.")
    if getattr(model.config, "multi_latent_attention", False):
        raise ValueError("DiffAR block-refresh KV-cache generation does not support MLA yet.")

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
    encoder_cache = _init_diffar_encoder_cache(model)
    dec_clean_cache = _init_block_refresh_decoder_clean_cache(model)

    for _ in range(n_blocks):
        x0 = out[:, -max_prefix_len:] if max_prefix_len > 0 else out[:, :0]
        curr_len = x0.size(1)
        aligned_len = (curr_len // block_size) * block_size
        residual = curr_len - aligned_len
        block_start = aligned_len

        # 1) extend encoder clean cache + decoder clean-stream KV cache.
        _extend_block_refresh_caches(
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
        noisy_encoder_hidden = _encode_noisy_block_block_refresh(
            model,
            encoder_cache,
            noisy_block,
            block_start=block_start,
        )

        # 3) per-block decoder caches: pre-allocated [B, H_kv, clean_len + 2*S, D] SDPA buffers.
        base_rope = (
            model._rope(block_start + block_size)
            if model.position_embedding_type == "rope"
            else None
        )
        layer_caches = _init_block_refresh_per_block_buffers(
            dec_clean_cache,
            num_layers=len(model.decoder.layers),
            block_size=block_size,
            keep_prefix_lists=False,
        )

        block_tokens = []
        for offset in range(block_size):
            position = block_start + offset
            hidden_states = noisy_encoder_hidden[offset : offset + 1]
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
                block_tokens.append(token)
                emitted_new_tokens += 1
                hit_eos = (
                    stop_eos_id is not None
                    and batch_size == 1
                    and int(token[0, 0].item()) == stop_eos_id
                )
                if emitted_new_tokens >= max_new_tokens or hit_eos:
                    stop_now = True
                    break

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

    return out[:, : prompt.size(1) + max_new_tokens]


_PRINTED = False  # one-shot stride statistics line


def _rebuild_noisy_kv_stride(
    model,
    noisy_encoder_hidden: torch.Tensor,
    *,
    offset: int,
    block_start: int,
    layer_caches: list[dict],
    dec_clean_cache: dict,
    base_rope: torch.Tensor | None,
) -> None:
    """Re-derive the noisy-stream K/V of block positions [0, offset) from refreshed encoder states.

    Chunked prefill through the decoder: query i (block offset) attends the prefix-token keys j < i
    (one per processed position, so there are exactly `offset` of them), every clean-stream key and the
    noisy keys q <= i.  Same per-layer layout as _decode_one_block_refresh_token_cached
    ([prefix | clean | noisy]); the per-layer noisy lists are replaced by one chunk tensor so the
    following single-token steps keep appending to them.
    """
    n = noisy_encoder_hidden.size(0)
    if n != offset:
        raise ValueError(f"refresh rebuild expected {offset} positions, got {n}")
    device = noisy_encoder_hidden.device
    rope = base_rope[block_start : block_start + n].contiguous() if base_rope is not None else None
    q_pos = torch.arange(n, device=device).unsqueeze(1)
    hidden_states = noisy_encoder_hidden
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
        key, value = _project_cross_attention_kv(attention, normed_decoder)
        if rope is not None:
            query = _apply_rope(model, query, rope)
            key = _apply_rope(model, key, rope)

        prefix_key = torch.cat(cache["prefix_keys"], dim=0) if cache["prefix_keys"] else None
        prefix_value = torch.cat(cache["prefix_values"], dim=0) if cache["prefix_values"] else None
        clean_key = dec_clean_cache["keys"][layer_idx]
        clean_value = dec_clean_cache["values"][layer_idx]
        if prefix_key.size(0) != n:
            raise ValueError(
                f"refresh rebuild: {prefix_key.size(0)} prefix keys for {n} block positions"
            )
        n_prefix, n_clean = n, (clean_key.size(0) if clean_key is not None else 0)
        full_key = torch.cat([k for k in (prefix_key, clean_key, key) if k is not None], dim=0)
        full_value = torch.cat([v for v in (prefix_value, clean_value, value) if v is not None], dim=0)
        k_pos = torch.arange(2 * n + n_clean, device=device).unsqueeze(0)
        allowed = (
            ((k_pos < n_prefix) & (k_pos < q_pos))  # prefix keys strictly before the query
            | ((k_pos >= n_prefix) & (k_pos < n_prefix + n_clean))  # every clean key
            | ((k_pos >= n_prefix + n_clean) & ((k_pos - n_prefix - n_clean) <= q_pos))  # noisy q <= i
        )
        attention_mask = (~allowed).unsqueeze(0).unsqueeze(0)
        context_layer = _dense_attention_from_megatron_mask(query, full_key, full_value, attention_mask)
        attention_output_with_bias = attention.linear_proj(context_layer)
        with layer.bias_dropout_add_exec_handler():
            hidden_states = layer.cross_attn_bda(layer.training, layer.config.bias_dropout_fusion)(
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
            k_buf[:, :, clen : clen + n, :].copy_(prefix_key.permute(1, 2, 0, 3))
            v_buf[:, :, clen : clen + n, :].copy_(prefix_value.permute(1, 2, 0, 3))
            k_buf[:, :, clen + n : clen + 2 * n, :].copy_(key.permute(1, 2, 0, 3))
            v_buf[:, :, clen + n : clen + 2 * n, :].copy_(value.permute(1, 2, 0, 3))
            cache["buf_len"] = clen + 2 * n
        else:
            cache["noisy_keys"] = [key]
            cache["noisy_values"] = [value]


@torch.inference_mode()
def generate_stride(model, prompt: torch.Tensor, tokenizer, args) -> torch.Tensor:
    """Stride-k refresh generation (see module docstring).  Steps (1) and the prefix/clean caches are the
    stock ones; only the encoder refresh inside the block loop is new."""
    if args.diffar_decoder_conditioning != BLOCK_REFRESH_CONDITIONING:
        raise ValueError(
            "generate_stride requires "
            f"--diffar-decoder-conditioning {BLOCK_REFRESH_CONDITIONING}, got "
            f"{args.diffar_decoder_conditioning!r}."
        )
    if args.diffar_clean_compression != "none":
        raise ValueError("generate_stride requires --diffar-clean-compression none.")
    if args.diffar_refresh_mode != "block":
        raise ValueError(
            "generate_stride requires --diffar-refresh-mode block (the stride is a "
            "scoring-equivalent generation mode of the block-refresh checkpoint, not the token refresh flag)."
        )
    if getattr(model.config, "multi_latent_attention", False):
        raise ValueError("DiffAR block-refresh KV-cache generation does not support MLA yet.")

    block_size = int(args.diffar_block_size)
    stride = int(getattr(args, "diffar_refresh_stride", 0) or block_size)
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
    encoder_cache = _init_diffar_encoder_cache(model)
    dec_clean_cache = _init_block_refresh_decoder_clean_cache(model)
    emitted = 0  # generated tokens since the prompt end (residual prompt tokens do not count)
    stats = {"encoder_passes": 0, "kv_rebuilds": 0, "blocks": 0, "decoder_steps": 0}

    global _PRINTED
    for _ in range(n_blocks):
        x0 = out[:, -max_prefix_len:] if max_prefix_len > 0 else out[:, :0]
        curr_len = x0.size(1)
        aligned_len = (curr_len // block_size) * block_size
        residual = curr_len - aligned_len
        block_start = aligned_len

        # 1) extend encoder clean cache + decoder clean-stream KV cache (stock).
        _extend_block_refresh_caches(model, encoder_cache, dec_clean_cache, x0[:, :aligned_len], block_size=block_size)

        # 2) encode the noisy block once at block start (residual tokens + MASKs) -- stock step.
        noisy_block = torch.full((batch_size, block_size), mask_token_id, dtype=torch.long, device=device)
        if residual > 0:
            noisy_block[:, :residual] = x0[:, aligned_len:curr_len]
        noisy_encoder_hidden = _encode_noisy_block_block_refresh(
            model, encoder_cache, noisy_block, block_start=block_start
        )
        stats["encoder_passes"] += 1
        stats["blocks"] += 1

        # 3) per-block decoder caches: pre-allocated SDPA buffers (keep_prefix_lists=True for stride rebuilds).
        base_rope = model._rope(block_start + block_size) if model.position_embedding_type == "rope" else None
        layer_caches = _init_block_refresh_per_block_buffers(
            dec_clean_cache,
            num_layers=len(model.decoder.layers),
            block_size=block_size,
            keep_prefix_lists=True,
        )

        block_tokens = []
        for offset in range(block_size):
            position = block_start + offset
            # stride refresh: before the decoder step at block offset residual + m*K (m >= 1).  Windows are
            # anchored at the block's first decoder step (offset == residual), exactly as
            # _score_diffar_coarse_to_fine anchors on the first unreleased position of each block; the block's
            # first step is covered by the block-start encode.
            if offset > residual and (offset - residual) % stride == 0:
                noisy_block = torch.full(
                    (batch_size, block_size), mask_token_id, dtype=torch.long, device=device
                )
                if residual > 0:
                    noisy_block[:, :residual] = x0[:, aligned_len:curr_len]
                if block_tokens:
                    noisy_block[:, residual:offset] = torch.cat(block_tokens, dim=1)
                noisy_encoder_hidden = _encode_noisy_block_block_refresh(
                    model, encoder_cache, noisy_block, block_start=block_start
                )
                stats["encoder_passes"] += 1
                _rebuild_noisy_kv_stride(
                    model,
                    noisy_encoder_hidden[:offset],
                    offset=offset,
                    block_start=block_start,
                    layer_caches=layer_caches,
                    dec_clean_cache=dec_clean_cache,
                    base_rope=base_rope,
                )
                stats["kv_rebuilds"] += 1

            # 4) the stock single-token decoder step.
            hidden_states = noisy_encoder_hidden[offset : offset + 1]
            decoded = _decode_one_block_refresh_token_cached(
                model,
                hidden_states,
                position=position,
                layer_caches=layer_caches,
                dec_clean_cache=dec_clean_cache,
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
                block_tokens.append(token)
                emitted += 1
                hit_eos = (
                    stop_eos_id is not None
                    and batch_size == 1
                    and int(token[0, 0].item()) == stop_eos_id
                )
                if emitted >= max_new_tokens or hit_eos:
                    stop_now = True
                    break

            _append_prefix_token_to_decoder_cache(
                model, layer_caches, token, position=position, base_rope=base_rope
            )

        if block_tokens:
            out = torch.cat([out, torch.cat(block_tokens, dim=1)], dim=1)
        if stop_now:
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
