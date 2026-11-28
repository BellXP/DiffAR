"""Pretrain E2D2-AR with Megatron-LM as the backend."""

from __future__ import annotations

from functools import partial

import torch

from megatron.core import parallel_state, tensor_parallel
from megatron.core.tensor_parallel.mappings import gather_from_tensor_model_parallel_region
from megatron.core.enums import ModelType
from megatron.core.tokenizers.utils.build_tokenizer import build_tokenizer, vocab_size_with_padding
from megatron.training import get_args, get_timers, pretrain, print_rank_0
from megatron.training.arguments import core_transformer_config_from_args
from pretrain_gpt import loss_func

from megatron_e2d2.data import build_e2d2_datasets, sample_noisy_per_block, shift_right_per_block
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
    make_decoder_magi_attention_mask_full,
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

_MASK_CACHE = {}
_FP8_CLEAN_COMPRESSION_WARNED = False
_CORRECTION_STEP_COUNTER = 0


def add_e2d2_args(parser):
    group = parser.add_argument_group(title="E2D2-AR")
    group.add_argument("--e2d2-data-path", type=str, required=True)
    group.add_argument(
        "--e2d2-data-format",
        type=str,
        default="jsonl",
        choices=["jsonl", "memmap", "indexed"],
        help="Use JSONL, a raw nanoGPT-style memmap, or a Megatron indexed dataset prefix.",
    )
    group.add_argument("--e2d2-text-key", type=str, default="text")
    group.add_argument("--e2d2-no-append-eod", action="store_true")
    group.add_argument("--e2d2-memmap-dtype", type=str, default="uint16")
    group.add_argument("--e2d2-diff-block-size", type=int, default=8)
    group.add_argument(
        "--e2d2-mask-token-id",
        type=int,
        default=-1,
        help="Defaults to tokenizer vocab_size, reserving one model token for mask.",
    )
    group.add_argument(
        "--e2d2-masked-loss-only",
        action="store_true",
        help="Compute LM loss only where noisy encoder tokens were replaced by mask token.",
    )
    group.add_argument(
        "--e2d2-corruption-mode",
        type=str,
        default="random_mask",
        choices=["random_mask", "block_causal", "hybrid"],
        help=(
            "Training corruption process: random_mask preserves the original independent "
            "block-wise masking; block_causal samples a per-block cut and masks the suffix; "
            "hybrid samples random_mask per block with --e2d2-hybrid-random-mask-prob."
        ),
    )
    group.add_argument(
        "--e2d2-mdlm-no-decoder",
        action="store_true",
        default=False,
        help=(
            "MDLM mode: skip the AR decoder entirely; LM logits come from the "
            "bidirectional encoder states over the noisy stream. Requires "
            "--decoder-num-layers 0."
        ),
    )
    group.add_argument(
        "--e2d2-hybrid-random-mask-prob",
        type=float,
        default=0.5,
        help="For --e2d2-corruption-mode hybrid, probability of using random_mask per block.",
    )
    group.add_argument(
        "--e2d2-attention-backend",
        type=str,
        default="dense",
        choices=["dense", "magi", "flex"],
        help="Use dense Megatron/TE masks, MagiAttention ranges, or PyTorch FlexAttention masks.",
    )
    group.add_argument(
        "--e2d2-decoder-conditioning",
        type=str,
        default="teacher_forcing",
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
        help="Decoder conditioning mode: shifted tokens, encoder self-conditioning, or causal token prefix KV.",
    )
    group.add_argument(
        "--e2d2-clean-compression",
        type=str,
        default="none",
        choices=["none", "linear", "qformer"],
        help="Clean-stream compression before encoder blocks.",
    )
    group.add_argument(
        "--e2d2-clean-compression-rate",
        type=int,
        default=1,
        help="Compress clean stream length by this rate; must divide block size.",
    )
    group.add_argument(
        "--e2d2-clean-qformer-num-layers",
        type=int,
        default=1,
        help="Number of local Q-Former layers for clean compression.",
    )
    group.add_argument(
        "--e2d2-clean-stream-loss-weight",
        type=float,
        default=0.5,
        help=(
            "Weight on the clean-stream mean CE when balancing APCCS "
            "(ar_prefix_with_causal_clean_stream) losses."
        ),
    )
    group.add_argument(
        "--e2d2-noisy-stream-loss-weight",
        type=float,
        default=0.5,
        help=(
            "Weight on the noisy-stream mean CE when balancing APCCS "
            "(ar_prefix_with_causal_clean_stream) losses."
        ),
    )
    group.add_argument(
        "--e2d2-self-correction-loss-weight",
        type=float,
        default=0.0,
        help="Enable ProSeCo-style correction training with this loss coefficient.",
    )
    group.add_argument(
        "--e2d2-self-correction-weight-mode",
        type=str,
        default="mask_probability",
        choices=["mask_probability", "constant"],
        help="Weight correction tokens by 1 - per-block mask probability or use a constant.",
    )
    group.add_argument(
        "--e2d2-corrector-attention",
        type=str,
        default="bidirectional",
        choices=["causal", "bidirectional"],
        help="Attention pattern for correction passes; base denoising masks are unchanged.",
    )
    group.add_argument(
        "--e2d2-corrector-prefix-source",
        type=str,
        default="y_pred",
        choices=["y_pred", "clean_label"],
        help="Prefix tokens used by ar_prefix correction training.",
    )
    group.add_argument(
        "--e2d2-correction-loss-mode",
        type=str,
        default="all_ce",
        choices=["all_ce", "wrong_ce_correct_prob"],
        help=(
            "Correction objective: all_ce uses CE at every position; "
            "wrong_ce_correct_prob uses CE only where denoiser y_pred is wrong "
            "and 1 - p(target) where y_pred is already correct."
        ),
    )
    group.add_argument(
        "--e2d2-correction-prediction-mode",
        type=str,
        default="argmax",
        choices=["argmax", "categorical_sampling"],
        help=(
            "How to form y_pred from denoise noisy-stream logits for the correction pass: "
            "argmax or categorical_sampling from softmax(logits / temperature)."
        ),
    )
    group.add_argument(
        "--e2d2-correction-sample-temperature",
        type=float,
        default=1.0,
        help="Temperature for --e2d2-correction-prediction-mode categorical_sampling.",
    )
    return parser


def _resolve_mask_and_vocab(args) -> None:
    if args.e2d2_mask_token_id >= 0:
        mask_token_id = args.e2d2_mask_token_id
    elif getattr(args, "vocab_size", None) is not None:
        mask_token_id = args.vocab_size
    else:
        mask_token_id = args.padded_vocab_size - 1

    if mask_token_id >= args.padded_vocab_size:
        args.padded_vocab_size = vocab_size_with_padding(mask_token_id + 1, args)
    args.e2d2_mask_token_id = int(mask_token_id)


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
        if mode == "qformer" and int(args.e2d2_clean_qformer_num_layers) <= 0:
            raise ValueError("--e2d2-clean-qformer-num-layers must be positive")


def _validate_fp8_e2d2_args(args) -> None:
    global _FP8_CLEAN_COMPRESSION_WARNED
    if getattr(args, "fp8", None) is None:
        return
    if args.e2d2_attention_backend == "magi":
        raise ValueError("E2D2 FP8 support currently targets dense and flex attention, not magi.")
    if args.e2d2_clean_compression != "none" and not _FP8_CLEAN_COMPRESSION_WARNED:
        print_rank_0(
            "WARNING: E2D2 FP8 with clean-stream compression is only partially covered by FP8; "
            "linear/qformer compression modules still run through PyTorch layers."
        )
        _FP8_CLEAN_COMPRESSION_WARNED = True


def _validate_causal_clean_stream_loss_weights(args) -> None:
    clean_weight = float(args.e2d2_clean_stream_loss_weight)
    noisy_weight = float(args.e2d2_noisy_stream_loss_weight)
    if clean_weight < 0.0:
        raise ValueError("--e2d2-clean-stream-loss-weight must be non-negative")
    if noisy_weight < 0.0:
        raise ValueError("--e2d2-noisy-stream-loss-weight must be non-negative")
    if clean_weight + noisy_weight <= 0.0:
        raise ValueError(
            "--e2d2-clean-stream-loss-weight plus --e2d2-noisy-stream-loss-weight must be positive"
        )


def _validate_self_correction_args(args) -> None:
    correction_weight = float(args.e2d2_self_correction_loss_weight)
    if correction_weight < 0.0:
        raise ValueError("--e2d2-self-correction-loss-weight must be non-negative")
    if (
        correction_weight > 0.0
        and args.e2d2_correction_prediction_mode == "categorical_sampling"
        and float(args.e2d2_correction_sample_temperature) <= 0.0
    ):
        raise ValueError(
            "--e2d2-correction-sample-temperature must be positive when "
            "--e2d2-correction-prediction-mode is categorical_sampling"
        )
    if correction_weight <= 0.0 or args.e2d2_corrector_prefix_source != "clean_label":
        return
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
            "--e2d2-corrector-attention causal to avoid future clean-label leakage"
        )


def _validate_corruption_args(args) -> None:
    hybrid_random_mask_prob = float(args.e2d2_hybrid_random_mask_prob)
    if not 0.0 <= hybrid_random_mask_prob <= 1.0:
        raise ValueError("--e2d2-hybrid-random-mask-prob must be in [0, 1]")


def _validate_moe_args(args) -> None:
    if getattr(args, "overlap_moe_expert_parallel_comm", False):
        raise ValueError(
            "E2D2-AR does not support --overlap-moe-expert-parallel-comm. "
            "Megatron's EP-overlap scheduler currently assumes GPTModel.build_schedule_plan, "
            "while E2D2 uses E2D2ARModel."
        )
    if (
        getattr(args, "num_experts", None) is not None
        and int(getattr(args, "tensor_model_parallel_size", 1)) > 1
        and not getattr(args, "sequence_parallel", False)
    ):
        raise ValueError(
            "E2D2-AR MoE currently requires --tensor-model-parallel-size 1. "
            "Megatron MoE training with TP>1 requires --sequence-parallel, but E2D2 "
            "does not support sequence parallel yet."
        )


def _e2d2_base_num_layers(args) -> int:
    """Original Megatron num_layers before E2D2 exposes total depth to training utilities."""
    if not hasattr(args, "e2d2_base_num_layers"):
        args.e2d2_base_num_layers = int(args.num_layers)
    return int(args.e2d2_base_num_layers)


def _e2d2_total_num_layers(args) -> int:
    base_layers = _e2d2_base_num_layers(args)
    encoder_layers = int(args.encoder_num_layers or base_layers)
    decoder_layers = int(args.decoder_num_layers or base_layers)
    return encoder_layers + decoder_layers


def _get_static_masks(
    seq_len: int,
    block_size: int,
    batch_size: int,
    device: torch.device,
    backend: str,
    decoder_conditioning: str,
    clean_compression: str,
    clean_compression_rate: int,
):
    key = (
        seq_len,
        block_size,
        batch_size if backend in {"magi", "flex"} else 0,
        device.type,
        device.index,
        backend,
        decoder_conditioning,
        clean_compression,
        clean_compression_rate,
    )
    if key not in _MASK_CACHE:
        if backend == "magi":
            if decoder_conditioning == "ar_prefix":
                decoder_mask = make_decoder_prefix_magi_attention_mask(
                    seq_len, block_size, batch_size, device=device
                )
            elif decoder_conditioning == "ar_full_causal_prefix":
                decoder_mask = make_decoder_full_prefix_magi_attention_mask(
                    seq_len, block_size, batch_size, device=device
                )
            elif decoder_conditioning == "ar_prefix_with_clean_latent":
                decoder_mask = make_decoder_prefix_clean_latent_magi_attention_mask(
                    seq_len,
                    block_size,
                    clean_compression_rate,
                    batch_size,
                    device=device,
                )
            elif decoder_conditioning == "ar_prefix_with_full_latents":
                decoder_mask = make_decoder_full_latents_magi_attention_mask(
                    seq_len,
                    block_size,
                    clean_compression_rate,
                    batch_size,
                    device=device,
                )
            elif decoder_conditioning == "ar_prefix_with_clean_stream":
                decoder_mask = make_decoder_clean_stream_magi_attention_mask(
                    seq_len,
                    block_size,
                    clean_compression_rate,
                    batch_size,
                    device=device,
                )
            elif decoder_conditioning == "ar_prefix_with_causal_clean_stream":
                decoder_mask = make_decoder_causal_clean_stream_magi_attention_mask(
                    seq_len,
                    block_size,
                    batch_size,
                    device=device,
                )
            elif decoder_conditioning == "teacher_forcing_full_cross":
                decoder_mask = make_decoder_tf_full_cross_magi_attention_mask(
                    seq_len,
                    block_size,
                    clean_compression_rate,
                    batch_size,
                    device=device,
                )
            else:
                decoder_mask = make_decoder_magi_attention_mask(
                    seq_len, block_size, batch_size, device=device
                )
            if decoder_conditioning == "ar_prefix_with_causal_clean_stream":
                encoder_mask = make_causal_clean_encoder_magi_attention_mask(
                    seq_len, block_size, batch_size, device=device
                )
            else:
                encoder_mask = (
                    make_encoder_magi_attention_mask(seq_len, block_size, batch_size, device=device)
                    if clean_compression == "none"
                    else make_compressed_encoder_magi_attention_mask(
                        seq_len,
                        block_size,
                        clean_compression_rate,
                        batch_size,
                        device=device,
                    )
                )
            _MASK_CACHE[key] = (
                encoder_mask,
                decoder_mask,
            )
        elif backend == "flex":
            if decoder_conditioning == "ar_prefix":
                decoder_mask = make_decoder_prefix_flex_attention_mask(
                    seq_len, block_size, batch_size, device=device
                )
            elif decoder_conditioning == "ar_full_causal_prefix":
                decoder_mask = make_decoder_full_prefix_flex_attention_mask(
                    seq_len, block_size, batch_size, device=device
                )
            elif decoder_conditioning == "ar_prefix_with_clean_latent":
                decoder_mask = make_decoder_prefix_clean_latent_flex_attention_mask(
                    seq_len,
                    block_size,
                    clean_compression_rate,
                    batch_size,
                    device=device,
                )
            elif decoder_conditioning == "ar_prefix_with_full_latents":
                decoder_mask = make_decoder_full_latents_flex_attention_mask(
                    seq_len,
                    block_size,
                    clean_compression_rate,
                    batch_size,
                    device=device,
                )
            elif decoder_conditioning == "ar_prefix_with_clean_stream":
                decoder_mask = make_decoder_clean_stream_flex_attention_mask(
                    seq_len,
                    block_size,
                    clean_compression_rate,
                    batch_size,
                    device=device,
                )
            elif decoder_conditioning == "ar_prefix_with_causal_clean_stream":
                decoder_mask = make_decoder_causal_clean_stream_flex_attention_mask(
                    seq_len,
                    block_size,
                    batch_size,
                    device=device,
                )
            elif decoder_conditioning == "teacher_forcing_full_cross":
                decoder_mask = make_decoder_tf_full_cross_flex_attention_mask(
                    seq_len,
                    block_size,
                    clean_compression_rate,
                    batch_size,
                    device=device,
                )
            else:
                decoder_mask = make_decoder_flex_attention_mask(
                    seq_len, block_size, batch_size, device=device
                )
            if decoder_conditioning == "ar_prefix_with_causal_clean_stream":
                encoder_mask = make_causal_clean_encoder_flex_attention_mask(
                    seq_len, block_size, batch_size, device=device
                )
            else:
                encoder_mask = (
                    make_encoder_flex_attention_mask(seq_len, block_size, batch_size, device=device)
                    if clean_compression == "none"
                    else make_compressed_encoder_flex_attention_mask(
                        seq_len,
                        block_size,
                        clean_compression_rate,
                        batch_size,
                        device=device,
                    )
                )
            _MASK_CACHE[key] = (
                encoder_mask,
                decoder_mask,
            )
        else:
            if decoder_conditioning == "ar_prefix":
                decoder_mask = make_decoder_prefix_attention_mask(seq_len, block_size, device=device)
            elif decoder_conditioning == "ar_full_causal_prefix":
                decoder_mask = make_decoder_full_prefix_attention_mask(
                    seq_len, block_size, device=device
                )
            elif decoder_conditioning == "ar_prefix_with_clean_latent":
                decoder_mask = make_decoder_prefix_clean_latent_attention_mask(
                    seq_len,
                    block_size,
                    clean_compression_rate,
                    device=device,
                )
            elif decoder_conditioning == "ar_prefix_with_full_latents":
                decoder_mask = make_decoder_full_latents_attention_mask(
                    seq_len,
                    block_size,
                    clean_compression_rate,
                    device=device,
                )
            elif decoder_conditioning == "ar_prefix_with_clean_stream":
                decoder_mask = make_decoder_clean_stream_attention_mask(
                    seq_len,
                    block_size,
                    clean_compression_rate,
                    device=device,
                )
            elif decoder_conditioning == "ar_prefix_with_causal_clean_stream":
                decoder_mask = make_decoder_causal_clean_stream_attention_mask(
                    seq_len,
                    block_size,
                    device=device,
                )
            elif decoder_conditioning == "teacher_forcing_full_cross":
                decoder_mask = make_decoder_tf_full_cross_attention_mask(
                    seq_len,
                    block_size,
                    clean_compression_rate,
                    device=device,
                )
            else:
                decoder_mask = make_decoder_attention_mask(seq_len, block_size, device=device)
            if decoder_conditioning == "ar_prefix_with_causal_clean_stream":
                encoder_mask = make_causal_clean_encoder_attention_mask(
                    seq_len, block_size, device=device
                )
            else:
                encoder_mask = (
                    make_encoder_attention_mask(seq_len, block_size, device=device)
                    if clean_compression == "none"
                    else make_compressed_encoder_attention_mask(
                        seq_len,
                        block_size,
                        clean_compression_rate,
                        device=device,
                    )
                )
            _MASK_CACHE[key] = (
                encoder_mask,
                decoder_mask,
            )
    return _MASK_CACHE[key]


def _get_corrector_decoder_mask(
    seq_len: int,
    block_size: int,
    batch_size: int,
    device: torch.device,
    backend: str,
    decoder_conditioning: str,
    corrector_attention: str,
    clean_compression_rate: int,
):
    key = (
        "corrector",
        seq_len,
        block_size,
        batch_size if backend in {"magi", "flex"} else 0,
        device.type,
        device.index,
        backend,
        decoder_conditioning,
        corrector_attention,
        clean_compression_rate,
    )
    if key in _MASK_CACHE:
        return _MASK_CACHE[key]

    if backend == "magi":
        if decoder_conditioning == "ar_prefix":
            mask = (
                make_decoder_prefix_bidirectional_magi_attention_mask(
                    seq_len, block_size, batch_size, device=device
                )
                if corrector_attention == "bidirectional"
                else make_decoder_prefix_magi_attention_mask(
                    seq_len, block_size, batch_size, device=device
                )
            )
        elif decoder_conditioning == "ar_full_causal_prefix":
            mask = (
                make_decoder_full_prefix_bidirectional_magi_attention_mask(
                    seq_len, block_size, batch_size, device=device
                )
                if corrector_attention == "bidirectional"
                else make_decoder_full_prefix_magi_attention_mask(
                    seq_len, block_size, batch_size, device=device
                )
            )
        elif decoder_conditioning == "ar_prefix_with_clean_latent":
            mask = (
                make_decoder_prefix_clean_latent_bidirectional_magi_attention_mask(
                    seq_len,
                    block_size,
                    clean_compression_rate,
                    batch_size,
                    device=device,
                )
                if corrector_attention == "bidirectional"
                else make_decoder_prefix_clean_latent_magi_attention_mask(
                    seq_len,
                    block_size,
                    clean_compression_rate,
                    batch_size,
                    device=device,
                )
            )
        elif decoder_conditioning == "ar_prefix_with_full_latents":
            mask = (
                make_decoder_full_latents_bidirectional_magi_attention_mask(
                    seq_len,
                    block_size,
                    clean_compression_rate,
                    batch_size,
                    device=device,
                )
                if corrector_attention == "bidirectional"
                else make_decoder_full_latents_magi_attention_mask(
                    seq_len,
                    block_size,
                    clean_compression_rate,
                    batch_size,
                    device=device,
                )
            )
        elif decoder_conditioning == "ar_prefix_with_clean_stream":
            mask = (
                make_decoder_clean_stream_bidirectional_magi_attention_mask(
                    seq_len,
                    block_size,
                    clean_compression_rate,
                    batch_size,
                    device=device,
                )
                if corrector_attention == "bidirectional"
                else make_decoder_clean_stream_magi_attention_mask(
                    seq_len,
                    block_size,
                    clean_compression_rate,
                    batch_size,
                    device=device,
                )
            )
        elif decoder_conditioning == "ar_prefix_with_causal_clean_stream":
            mask = (
                make_decoder_causal_clean_stream_bidirectional_magi_attention_mask(
                    seq_len,
                    block_size,
                    batch_size,
                    device=device,
                )
                if corrector_attention == "bidirectional"
                else make_decoder_causal_clean_stream_magi_attention_mask(
                    seq_len,
                    block_size,
                    batch_size,
                    device=device,
                )
            )
        elif decoder_conditioning == "teacher_forcing_full_cross":
            mask = make_decoder_tf_full_cross_magi_attention_mask(
                seq_len,
                block_size,
                clean_compression_rate,
                batch_size,
                device=device,
            )
        else:
            mask = make_decoder_magi_attention_mask(seq_len, block_size, batch_size, device=device)
    elif backend == "flex":
        if decoder_conditioning == "ar_prefix":
            mask = (
                make_decoder_prefix_bidirectional_flex_attention_mask(
                    seq_len, block_size, batch_size, device=device
                )
                if corrector_attention == "bidirectional"
                else make_decoder_prefix_flex_attention_mask(
                    seq_len, block_size, batch_size, device=device
                )
            )
        elif decoder_conditioning == "ar_full_causal_prefix":
            mask = (
                make_decoder_full_prefix_bidirectional_flex_attention_mask(
                    seq_len, block_size, batch_size, device=device
                )
                if corrector_attention == "bidirectional"
                else make_decoder_full_prefix_flex_attention_mask(
                    seq_len, block_size, batch_size, device=device
                )
            )
        elif decoder_conditioning == "ar_prefix_with_clean_latent":
            mask = (
                make_decoder_prefix_clean_latent_bidirectional_flex_attention_mask(
                    seq_len,
                    block_size,
                    clean_compression_rate,
                    batch_size,
                    device=device,
                )
                if corrector_attention == "bidirectional"
                else make_decoder_prefix_clean_latent_flex_attention_mask(
                    seq_len,
                    block_size,
                    clean_compression_rate,
                    batch_size,
                    device=device,
                )
            )
        elif decoder_conditioning == "ar_prefix_with_full_latents":
            mask = (
                make_decoder_full_latents_bidirectional_flex_attention_mask(
                    seq_len,
                    block_size,
                    clean_compression_rate,
                    batch_size,
                    device=device,
                )
                if corrector_attention == "bidirectional"
                else make_decoder_full_latents_flex_attention_mask(
                    seq_len,
                    block_size,
                    clean_compression_rate,
                    batch_size,
                    device=device,
                )
            )
        elif decoder_conditioning == "ar_prefix_with_clean_stream":
            mask = (
                make_decoder_clean_stream_bidirectional_flex_attention_mask(
                    seq_len,
                    block_size,
                    clean_compression_rate,
                    batch_size,
                    device=device,
                )
                if corrector_attention == "bidirectional"
                else make_decoder_clean_stream_flex_attention_mask(
                    seq_len,
                    block_size,
                    clean_compression_rate,
                    batch_size,
                    device=device,
                )
            )
        elif decoder_conditioning == "ar_prefix_with_causal_clean_stream":
            mask = (
                make_decoder_causal_clean_stream_bidirectional_flex_attention_mask(
                    seq_len,
                    block_size,
                    batch_size,
                    device=device,
                )
                if corrector_attention == "bidirectional"
                else make_decoder_causal_clean_stream_flex_attention_mask(
                    seq_len,
                    block_size,
                    batch_size,
                    device=device,
                )
            )
        elif decoder_conditioning == "teacher_forcing_full_cross":
            mask = make_decoder_tf_full_cross_flex_attention_mask(
                seq_len,
                block_size,
                clean_compression_rate,
                batch_size,
                device=device,
            )
        else:
            mask = make_decoder_flex_attention_mask(seq_len, block_size, batch_size, device=device)
    else:
        if decoder_conditioning == "ar_prefix":
            mask = (
                make_decoder_prefix_bidirectional_attention_mask(seq_len, block_size, device=device)
                if corrector_attention == "bidirectional"
                else make_decoder_prefix_attention_mask(seq_len, block_size, device=device)
            )
        elif decoder_conditioning == "ar_full_causal_prefix":
            mask = (
                make_decoder_full_prefix_bidirectional_attention_mask(
                    seq_len, block_size, device=device
                )
                if corrector_attention == "bidirectional"
                else make_decoder_full_prefix_attention_mask(seq_len, block_size, device=device)
            )
        elif decoder_conditioning == "ar_prefix_with_clean_latent":
            mask = (
                make_decoder_prefix_clean_latent_bidirectional_attention_mask(
                    seq_len,
                    block_size,
                    clean_compression_rate,
                    device=device,
                )
                if corrector_attention == "bidirectional"
                else make_decoder_prefix_clean_latent_attention_mask(
                    seq_len,
                    block_size,
                    clean_compression_rate,
                    device=device,
                )
            )
        elif decoder_conditioning == "ar_prefix_with_full_latents":
            mask = (
                make_decoder_full_latents_bidirectional_attention_mask(
                    seq_len,
                    block_size,
                    clean_compression_rate,
                    device=device,
                )
                if corrector_attention == "bidirectional"
                else make_decoder_full_latents_attention_mask(
                    seq_len,
                    block_size,
                    clean_compression_rate,
                    device=device,
                )
            )
        elif decoder_conditioning == "ar_prefix_with_clean_stream":
            mask = (
                make_decoder_clean_stream_bidirectional_attention_mask(
                    seq_len,
                    block_size,
                    clean_compression_rate,
                    device=device,
                )
                if corrector_attention == "bidirectional"
                else make_decoder_clean_stream_attention_mask(
                    seq_len,
                    block_size,
                    clean_compression_rate,
                    device=device,
                )
            )
        elif decoder_conditioning == "ar_prefix_with_causal_clean_stream":
            mask = (
                make_decoder_causal_clean_stream_bidirectional_attention_mask(
                    seq_len,
                    block_size,
                    device=device,
                )
                if corrector_attention == "bidirectional"
                else make_decoder_causal_clean_stream_attention_mask(
                    seq_len,
                    block_size,
                    device=device,
                )
            )
        elif decoder_conditioning == "teacher_forcing_full_cross":
            mask = make_decoder_tf_full_cross_attention_mask(
                seq_len,
                block_size,
                clean_compression_rate,
                device=device,
            )
        else:
            mask = make_decoder_attention_mask(seq_len, block_size, device=device)

    _MASK_CACHE[key] = mask
    return mask


def model_provider(
    pre_process=True,
    post_process=True,
    add_encoder=True,
    add_decoder=True,
    config=None,
    **kwargs,
):
    del kwargs
    del add_encoder, add_decoder
    args = get_args()
    if args.pipeline_model_parallel_size > 1:
        raise ValueError("The E2D2-AR frontend currently supports pipeline-model-parallel-size=1")

    _resolve_mask_and_vocab(args)
    _validate_corruption_args(args)
    _validate_clean_compression_args(args)
    _validate_fp8_e2d2_args(args)
    _validate_causal_clean_stream_loss_weights(args)
    _validate_self_correction_args(args)
    _validate_moe_args(args)
    # Keep Megatron's original num_layers as the per-stack fallback while
    # constructing E2D2 configs. After construction, expose total E2D2 depth so
    # generic Megatron training utilities, such as FLOPs accounting, match the
    # full encoder+decoder MoE layer pattern.
    args.num_layers = _e2d2_base_num_layers(args)
    if config is None:
        config = core_transformer_config_from_args(args)
    print_rank_0(
        "building E2D2-AR model "
        f"(encoder_layers={args.encoder_num_layers or args.num_layers}, "
        f"decoder_layers={args.decoder_num_layers or args.num_layers}, "
        f"mask_token_id={args.e2d2_mask_token_id}, "
        f"corruption_mode={args.e2d2_corruption_mode}, "
        f"hybrid_random_mask_prob={args.e2d2_hybrid_random_mask_prob}, "
        f"attention_backend={args.e2d2_attention_backend}, "
        f"decoder_conditioning={args.e2d2_decoder_conditioning}, "
        f"clean_compression={args.e2d2_clean_compression}, "
        f"clean_compression_rate={args.e2d2_clean_compression_rate}) ..."
    )
    model = build_e2d2_model_from_args(args, config)
    args.num_layers = _e2d2_total_num_layers(args)
    if not pre_process or not post_process:
        raise ValueError("E2D2-AR frontend does not yet support pipeline stage partial models")
    return model


def get_batch(data_iterator):
    args = get_args()
    keys = ["tokens"]
    datatype = torch.int64

    data = next(data_iterator) if data_iterator is not None else None
    data_b = tensor_parallel.broadcast_data(keys, data, datatype)
    clean = data_b["tokens"].long()

    correction_enabled = float(args.e2d2_self_correction_loss_weight) > 0.0
    corruption = sample_noisy_per_block(
        clean,
        args.e2d2_diff_block_size,
        args.e2d2_mask_token_id,
        args.e2d2_corruption_mode,
        args.e2d2_hybrid_random_mask_prob,
        return_mask_prob=correction_enabled,
    )
    if correction_enabled:
        noisy, masked_positions, mask_probability = corruption
    else:
        noisy, masked_positions = corruption
    decoder_input = shift_right_per_block(
        clean, args.e2d2_diff_block_size, args.e2d2_mask_token_id
    )

    encoder_mask, decoder_mask = _get_static_masks(
        clean.size(1),
        args.e2d2_diff_block_size,
        clean.size(0),
        clean.device,
        args.e2d2_attention_backend,
        args.e2d2_decoder_conditioning,
        args.e2d2_clean_compression,
        args.e2d2_clean_compression_rate,
    )
    loss_mask = masked_positions.float() if args.e2d2_masked_loss_only else torch.ones_like(clean).float()
    labels = clean
    if args.e2d2_decoder_conditioning == "ar_prefix_with_causal_clean_stream":
        labels, loss_mask = _causal_clean_stream_labels_and_loss_mask(clean, loss_mask)
    prefix_input = clean
    if correction_enabled:
        corrector_decoder_mask = _get_corrector_decoder_mask(
            clean.size(1),
            args.e2d2_diff_block_size,
            clean.size(0),
            clean.device,
            args.e2d2_attention_backend,
            args.e2d2_decoder_conditioning,
            args.e2d2_corrector_attention,
            args.e2d2_clean_compression_rate,
        )
        return (
            clean,
            noisy,
            decoder_input,
            prefix_input,
            labels,
            loss_mask,
            encoder_mask,
            decoder_mask,
            mask_probability,
            corrector_decoder_mask,
        )
    return clean, noisy, decoder_input, prefix_input, labels, loss_mask, encoder_mask, decoder_mask


def _split_apccs_loss_mask(
    loss_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if loss_mask.size(1) % 2 != 0:
        raise ValueError("APCCS loss_mask must have length 2 * seq_len")
    seq_len = loss_mask.size(1) // 2
    clean_mask = loss_mask[:, :seq_len].float()
    noisy_mask = loss_mask[:, seq_len:].float()
    clean_token_count = clean_mask.sum()
    noisy_token_count = noisy_mask.sum()
    total_token_count = clean_token_count + noisy_token_count
    return clean_mask, noisy_mask, clean_token_count, noisy_token_count, total_token_count


def _split_apccs_denoise_losses(
    denoise_losses: torch.Tensor,
    loss_mask: torch.Tensor,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    if denoise_losses.size(1) != loss_mask.size(1) or denoise_losses.size(1) % 2 != 0:
        raise ValueError("APCCS denoise losses and loss_mask must both have length 2 * seq_len")
    seq_len = denoise_losses.size(1) // 2
    clean_losses = denoise_losses[:, :seq_len]
    noisy_losses = denoise_losses[:, seq_len:]
    clean_mask, noisy_mask, clean_token_count, noisy_token_count, total_token_count = (
        _split_apccs_loss_mask(loss_mask)
    )
    return (
        clean_losses,
        noisy_losses,
        clean_mask,
        noisy_mask,
        clean_token_count,
        noisy_token_count,
        total_token_count,
    )


def _apccs_balanced_denoise_mean(
    clean_losses: torch.Tensor,
    noisy_losses: torch.Tensor,
    clean_mask: torch.Tensor,
    noisy_mask: torch.Tensor,
    clean_stream_loss_weight: float,
    noisy_stream_loss_weight: float,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    clean_numerator = torch.sum(clean_losses * clean_mask)
    noisy_numerator = torch.sum(noisy_losses * noisy_mask)
    clean_token_count = clean_mask.sum()
    noisy_token_count = noisy_mask.sum()
    total_token_count = clean_token_count + noisy_token_count
    clean_mean = clean_numerator / clean_token_count.clamp_min(1.0)
    noisy_mean = noisy_numerator / noisy_token_count.clamp_min(1.0)
    weight_sum = float(clean_stream_loss_weight) + float(noisy_stream_loss_weight)
    balanced_mean = (
        float(clean_stream_loss_weight) * clean_mean
        + float(noisy_stream_loss_weight) * noisy_mean
    ) / weight_sum
    return balanced_mean, clean_numerator, noisy_numerator, clean_token_count, noisy_token_count, total_token_count


def _valid_prediction_vocab_size(args) -> int:
    if int(args.e2d2_mask_token_id) > 0:
        return min(int(args.e2d2_mask_token_id), int(args.padded_vocab_size))
    if getattr(args, "vocab_size", None) is not None:
        return min(int(args.vocab_size), int(args.padded_vocab_size))
    return int(args.padded_vocab_size)


def _mask_invalid_vocab_parallel_logits(
    local_logits: torch.Tensor,
    args,
) -> torch.Tensor:
    logits = local_logits.detach().float().clone()
    local_vocab_size = logits.size(-1)
    tp_rank = parallel_state.get_tensor_model_parallel_rank()
    vocab_start = tp_rank * local_vocab_size
    vocab_ids = torch.arange(
        vocab_start,
        vocab_start + local_vocab_size,
        dtype=torch.long,
        device=logits.device,
    )
    invalid = vocab_ids >= _valid_prediction_vocab_size(args)
    mask_token_id = int(args.e2d2_mask_token_id)
    if mask_token_id >= vocab_start and mask_token_id < vocab_start + local_vocab_size:
        invalid = invalid | (vocab_ids == mask_token_id)
    if invalid.any():
        logits.masked_fill_(invalid.view(1, 1, -1), float("-inf"))
    return logits


def _vocab_parallel_argmax(local_logits: torch.Tensor, args) -> torch.Tensor:
    """Argmax over vocab-parallel logits without gathering the full vocabulary."""
    logits = _mask_invalid_vocab_parallel_logits(local_logits, args)
    local_vocab_size = logits.size(-1)
    tp_rank = parallel_state.get_tensor_model_parallel_rank()
    tp_world_size = parallel_state.get_tensor_model_parallel_world_size()
    vocab_start = tp_rank * local_vocab_size

    local_values, local_indices = torch.max(logits, dim=-1)
    local_ids = local_indices.to(torch.long) + vocab_start
    if tp_world_size == 1:
        return local_ids

    tp_group = parallel_state.get_tensor_model_parallel_group()
    gathered_values = [torch.empty_like(local_values) for _ in range(tp_world_size)]
    gathered_ids = [torch.empty_like(local_ids) for _ in range(tp_world_size)]
    torch.distributed.all_gather(gathered_values, local_values, group=tp_group)
    torch.distributed.all_gather(gathered_ids, local_ids, group=tp_group)

    values = torch.stack(gathered_values, dim=-1)
    ids = torch.stack(gathered_ids, dim=-1)
    best_rank = torch.argmax(values, dim=-1, keepdim=True)
    return torch.gather(ids, dim=-1, index=best_rank).squeeze(-1)


def _vocab_parallel_categorical_sample(
    local_logits: torch.Tensor,
    args,
    temperature: float,
    generator: torch.Generator,
) -> torch.Tensor:
    logits = _mask_invalid_vocab_parallel_logits(local_logits, args)
    tp_world_size = parallel_state.get_tensor_model_parallel_world_size()
    if tp_world_size > 1:
        logits = gather_from_tensor_model_parallel_region(logits)

    is_tp_src = parallel_state.get_tensor_model_parallel_rank() == 0
    if tp_world_size == 1 or is_tp_src:
        flat_logits = (logits / max(float(temperature), 1e-6)).reshape(-1, logits.size(-1))
        probs = torch.softmax(flat_logits, dim=-1)
        sampled = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)
        y_pred = sampled.view(logits.size(0), logits.size(1))
    else:
        y_pred = torch.empty(
            logits.size(0),
            logits.size(1),
            dtype=torch.long,
            device=logits.device,
        )

    if tp_world_size > 1:
        torch.distributed.broadcast(
            y_pred,
            src=parallel_state.get_tensor_model_parallel_src_rank(),
            group=parallel_state.get_tensor_model_parallel_group(),
        )
    return y_pred


def _correction_sample_generator(args, device: torch.device) -> torch.Generator:
    global _CORRECTION_STEP_COUNTER
    seed = int(args.seed) + int(getattr(args, "iteration", 0)) + _CORRECTION_STEP_COUNTER
    _CORRECTION_STEP_COUNTER += 1
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    return generator


def _compute_y_pred(
    local_logits: torch.Tensor,
    args,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    if args.e2d2_correction_prediction_mode == "categorical_sampling":
        if generator is None:
            generator = _correction_sample_generator(args, local_logits.device)
        return _vocab_parallel_categorical_sample(
            local_logits,
            args,
            float(args.e2d2_correction_sample_temperature),
            generator,
        )
    return _vocab_parallel_argmax(local_logits, args)


def _vocab_parallel_target_probability(
    local_logits: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """Return p(label) from vocab-parallel logits without gathering full vocab logits."""
    logits = local_logits.float()
    local_vocab_size = logits.size(-1)
    tp_rank = parallel_state.get_tensor_model_parallel_rank()
    tp_world_size = parallel_state.get_tensor_model_parallel_world_size()
    vocab_start = tp_rank * local_vocab_size
    vocab_end = vocab_start + local_vocab_size

    local_max = torch.max(logits, dim=-1).values
    if tp_world_size > 1:
        torch.distributed.all_reduce(
            local_max,
            op=torch.distributed.ReduceOp.MAX,
            group=parallel_state.get_tensor_model_parallel_group(),
        )

    exp_logits = torch.exp(logits - local_max.unsqueeze(-1))
    denom = exp_logits.sum(dim=-1)
    if tp_world_size > 1:
        torch.distributed.all_reduce(
            denom,
            op=torch.distributed.ReduceOp.SUM,
            group=parallel_state.get_tensor_model_parallel_group(),
        )

    local_labels = labels - vocab_start
    label_is_local = (labels >= vocab_start) & (labels < vocab_end)
    local_labels = local_labels.clamp(min=0, max=local_vocab_size - 1)
    numerator = torch.gather(exp_logits, dim=-1, index=local_labels.unsqueeze(-1)).squeeze(-1)
    numerator = torch.where(label_is_local, numerator, torch.zeros_like(numerator))
    if tp_world_size > 1:
        torch.distributed.all_reduce(
            numerator,
            op=torch.distributed.ReduceOp.SUM,
            group=parallel_state.get_tensor_model_parallel_group(),
        )

    return numerator / denom.clamp_min(1e-20)


def _self_correction_token_weight(
    labels: torch.Tensor,
    mask_probability: torch.Tensor,
    block_size: int,
    weight_mode: str,
) -> torch.Tensor:
    if weight_mode == "constant":
        return torch.ones_like(labels, dtype=torch.float32)
    block_weight = (1.0 - mask_probability.squeeze(-1)).to(dtype=torch.float32)
    return block_weight.repeat_interleave(block_size, dim=1)[:, : labels.size(1)]


def _causal_clean_stream_labels_and_loss_mask(
    clean: torch.Tensor,
    noisy_loss_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    clean_labels = clean.clone()
    clean_labels[:, :-1] = clean[:, 1:]
    clean_labels[:, -1] = clean[:, -1]

    clean_loss_mask = torch.ones_like(noisy_loss_mask, dtype=torch.float32)
    clean_loss_mask[:, -1] = 0.0
    return (
        torch.cat([clean_labels, clean], dim=1),
        torch.cat([clean_loss_mask, noisy_loss_mask.float()], dim=1),
    )


def _causal_clean_stream_loss_func(
    loss_mask: torch.Tensor,
    clean_stream_loss_weight: float,
    noisy_stream_loss_weight: float,
    output_tensor,
):
    losses = output_tensor.float()
    (
        clean_losses,
        noisy_losses,
        clean_mask,
        noisy_mask,
        clean_token_count,
        noisy_token_count,
        total_token_count,
    ) = _split_apccs_denoise_losses(losses, loss_mask)
    balanced_mean, clean_numerator, noisy_numerator, clean_token_count, noisy_token_count, total_token_count = (
        _apccs_balanced_denoise_mean(
            clean_losses,
            noisy_losses,
            clean_mask,
            noisy_mask,
            clean_stream_loss_weight,
            noisy_stream_loss_weight,
        )
    )

    # Megatron divides the returned scalar by num_tokens before backward.
    loss = balanced_mean * total_token_count.clamp_min(1.0)

    clean_tokens = clean_token_count.clone().detach().to(torch.int)
    noisy_tokens = noisy_token_count.clone().detach().to(torch.int)
    num_tokens = total_token_count.clone().detach().to(torch.int)

    report = {
        "lm loss": torch.cat([loss.clone().detach().view(1), num_tokens.view(1)]),
        "e2d2 clean stream loss": torch.cat(
            [clean_numerator.clone().detach().view(1), clean_tokens.view(1)]
        ),
        "e2d2 noisy stream loss": torch.cat(
            [noisy_numerator.clone().detach().view(1), noisy_tokens.view(1)]
        ),
    }
    return loss, num_tokens, report


def _causal_clean_stream_correction_loss_func(
    loss_mask: torch.Tensor,
    clean_stream_loss_weight: float,
    noisy_stream_loss_weight: float,
    correction_token_weight: torch.Tensor,
    correction_loss_weight: float,
    output_tensor,
):
    denoise_losses, correction_losses = output_tensor
    denoise_losses = denoise_losses.float()
    correction_losses = correction_losses.float()
    correction_token_weight = correction_token_weight.float()

    (
        clean_losses,
        noisy_losses,
        clean_mask,
        noisy_mask,
        clean_token_count,
        noisy_token_count,
        total_token_count,
    ) = _split_apccs_denoise_losses(denoise_losses, loss_mask)
    balanced_mean, clean_numerator, noisy_numerator, clean_token_count, noisy_token_count, total_token_count = (
        _apccs_balanced_denoise_mean(
            clean_losses,
            noisy_losses,
            clean_mask,
            noisy_mask,
            clean_stream_loss_weight,
            noisy_stream_loss_weight,
        )
    )

    correction_weight_sum = correction_token_weight.sum().clamp_min(1e-8)
    correction_mean = torch.sum(correction_losses * correction_token_weight) / correction_weight_sum
    correction_numerator = correction_mean * noisy_token_count
    loss = balanced_mean * total_token_count.clamp_min(1.0) + float(correction_loss_weight) * correction_numerator

    clean_tokens = clean_token_count.clone().detach().to(torch.int)
    noisy_tokens = noisy_token_count.clone().detach().to(torch.int)
    num_tokens = total_token_count.clone().detach().to(torch.int)

    report = {
        "lm loss": torch.cat([loss.clone().detach().view(1), num_tokens.view(1)]),
        "e2d2 clean stream loss": torch.cat(
            [clean_numerator.clone().detach().view(1), clean_tokens.view(1)]
        ),
        "e2d2 noisy stream loss": torch.cat(
            [noisy_numerator.clone().detach().view(1), noisy_tokens.view(1)]
        ),
        "e2d2 correction loss": torch.cat(
            [correction_numerator.clone().detach().view(1), noisy_tokens.view(1)]
        ),
    }
    return loss, num_tokens, report


def _correction_loss_func(
    loss_mask: torch.Tensor,
    correction_token_weight: torch.Tensor,
    correction_loss_weight: float,
    output_tensor,
):
    denoise_losses, correction_losses = output_tensor
    denoise_losses = denoise_losses.float()
    correction_losses = correction_losses.float()
    loss_mask = loss_mask.float()
    correction_token_weight = correction_token_weight.float()

    denoise_numerator = torch.sum(denoise_losses.view(-1) * loss_mask.view(-1))
    num_tokens_float = loss_mask.sum().clamp_min(1.0)
    num_tokens = loss_mask.sum().clone().detach().to(torch.int)

    correction_weight_sum = correction_token_weight.sum().clamp_min(1e-8)
    correction_mean = torch.sum(correction_losses * correction_token_weight) / correction_weight_sum
    correction_numerator = correction_mean * num_tokens_float
    loss = denoise_numerator + float(correction_loss_weight) * correction_numerator

    report = {
        "lm loss": torch.cat([loss.clone().detach().view(1), num_tokens.view(1)]),
        "e2d2 denoise loss": torch.cat(
            [denoise_numerator.clone().detach().view(1), num_tokens.view(1)]
        ),
        "e2d2 correction loss": torch.cat(
            [correction_numerator.clone().detach().view(1), num_tokens.view(1)]
        ),
    }
    return loss, num_tokens, report


def forward_step(data_iterator, model):
    timers = get_timers()
    timers("batch-generator", log_level=2).start()
    batch = get_batch(data_iterator)
    timers("batch-generator").stop()

    args = get_args()
    if float(args.e2d2_self_correction_loss_weight) <= 0.0:
        clean, noisy, decoder_input, prefix_input, labels, loss_mask, encoder_mask, decoder_mask = batch
        output_tensor = model(
            clean_input_ids=clean,
            noisy_input_ids=noisy,
            decoder_input_ids=decoder_input,
            encoder_attention_mask=encoder_mask,
            decoder_attention_mask=decoder_mask,
            prefix_input_ids=prefix_input,
            lm_labels=labels,
        )
        if args.e2d2_decoder_conditioning == "ar_prefix_with_causal_clean_stream":
            loss_func_impl = partial(
                _causal_clean_stream_loss_func,
                loss_mask,
                float(args.e2d2_clean_stream_loss_weight),
                float(args.e2d2_noisy_stream_loss_weight),
            )
        else:
            loss_func_impl = partial(loss_func, loss_mask)
        return output_tensor, loss_func_impl

    (
        clean,
        noisy,
        decoder_input,
        prefix_input,
        labels,
        loss_mask,
        encoder_mask,
        decoder_mask,
        mask_probability,
        corrector_decoder_mask,
    ) = batch

    denoise_losses, local_logits = model(
        clean_input_ids=clean,
        noisy_input_ids=noisy,
        decoder_input_ids=decoder_input,
        encoder_attention_mask=encoder_mask,
        decoder_attention_mask=decoder_mask,
        prefix_input_ids=prefix_input,
        lm_labels=labels,
        return_logits=True,
    )
    is_apccs = args.e2d2_decoder_conditioning == "ar_prefix_with_causal_clean_stream"
    correction_generator = (
        _correction_sample_generator(args, clean.device)
        if args.e2d2_correction_prediction_mode == "categorical_sampling"
        else None
    )
    y_pred = _compute_y_pred(local_logits, args, correction_generator)
    if args.e2d2_decoder_conditioning in {"teacher_forcing", "teacher_forcing_full_cross"}:
        correction_decoder_input = shift_right_per_block(
            y_pred, args.e2d2_diff_block_size, args.e2d2_mask_token_id
        )
    else:
        correction_decoder_input = decoder_input
    correction_labels = clean if is_apccs else labels
    correction_prefix = clean if args.e2d2_corrector_prefix_source == "clean_label" else y_pred

    correction_kwargs = dict(
        clean_input_ids=clean,
        noisy_input_ids=y_pred,
        decoder_input_ids=correction_decoder_input,
        encoder_attention_mask=encoder_mask,
        decoder_attention_mask=corrector_decoder_mask,
        prefix_input_ids=correction_prefix,
        lm_labels=correction_labels,
    )
    if is_apccs:
        correction_kwargs["noisy_stream_only"] = True
    if args.e2d2_correction_loss_mode == "wrong_ce_correct_prob":
        correction_losses, correction_logits = model(**correction_kwargs, return_logits=True)
        target_prob = _vocab_parallel_target_probability(correction_logits, correction_labels)
        correction_losses = torch.where(
            y_pred.ne(correction_labels),
            correction_losses.float(),
            1 - target_prob,
        )
    else:
        correction_losses = model(**correction_kwargs)
    correction_token_weight = _self_correction_token_weight(
        correction_labels,
        mask_probability,
        args.e2d2_diff_block_size,
        args.e2d2_self_correction_weight_mode,
    )
    output_tensor = (denoise_losses, correction_losses)
    if is_apccs:
        return output_tensor, partial(
            _causal_clean_stream_correction_loss_func,
            loss_mask,
            float(args.e2d2_clean_stream_loss_weight),
            float(args.e2d2_noisy_stream_loss_weight),
            correction_token_weight,
            args.e2d2_self_correction_loss_weight,
        )
    return output_tensor, partial(
        _correction_loss_func,
        loss_mask,
        correction_token_weight,
        args.e2d2_self_correction_loss_weight,
    )


def train_valid_test_datasets_provider(train_val_test_num_samples):
    args = get_args()
    tokenizer = build_tokenizer(args)
    _resolve_mask_and_vocab(args)
    _validate_corruption_args(args)
    _validate_clean_compression_args(args)
    _validate_fp8_e2d2_args(args)
    _validate_causal_clean_stream_loss_weights(args)
    _validate_self_correction_args(args)
    _validate_moe_args(args)
    print_rank_0(f"> building E2D2 datasets from {args.e2d2_data_path}")
    return build_e2d2_datasets(args, tokenizer, train_val_test_num_samples)


if __name__ == "__main__":
    pretrain(
        train_valid_test_datasets_provider,
        model_provider,
        ModelType.encoder_or_decoder,
        forward_step,
        extra_args_provider=add_e2d2_args,
        args_defaults={"tokenizer_type": "GPT2BPETokenizer"},
    )
