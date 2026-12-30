"""Pretrain DiffAR with Megatron-LM as the backend."""

from __future__ import annotations

from functools import partial

import torch

from megatron.core import tensor_parallel
from megatron.core.enums import ModelType
from megatron.core.tokenizers.utils.build_tokenizer import build_tokenizer, vocab_size_with_padding
from megatron.training import get_args, get_timers, get_tokenizer, pretrain, print_rank_0
from megatron.training.arguments import core_transformer_config_from_args
from pretrain_gpt import loss_func

from megatron_diffar.data import (
    build_diffar_datasets,
    build_prev_token_ids_and_null_mask,
    sample_noisy_per_block,
    shift_right_per_block,
)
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
    make_decoder_magi_attention_mask_full,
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
from megatron_diffar.hf_qwen3_bridge import (
    freeze_base_for_diffar_lora,
    load_hf_qwen3_into_diffar,
)
from megatron_diffar.model import (
    CAUSAL_CLEAN_ENCODER_MODES,
    FUSE_CONDITIONING_MODES,
    build_diffar_model_from_args,
)

_MASK_CACHE = {}
_FP8_CLEAN_COMPRESSION_WARNED = False


def add_diffar_args(parser):
    group = parser.add_argument_group(title="DiffAR")
    group.add_argument("--diffar-data-path", type=str, required=True)
    group.add_argument(
        "--diffar-data-format",
        type=str,
        default="jsonl",
        choices=["jsonl", "memmap", "packed_memmap", "indexed"],
        help="Use JSONL, a raw token memmap, a non-overlapping packed memmap (with optional extra blend), or a Megatron indexed dataset prefix.",
    )
    group.add_argument("--diffar-text-key", type=str, default="text")
    group.add_argument("--diffar-no-append-eod", action="store_true")
    group.add_argument("--diffar-memmap-dtype", type=str, default="uint16")
    group.add_argument("--diffar-block-size", type=int, default=8)
    group.add_argument(
        "--diffar-mask-token-id",
        type=int,
        default=-1,
        help="Defaults to tokenizer vocab_size, reserving one model token for mask.",
    )
    group.add_argument(
        "--diffar-masked-loss-only",
        action="store_true",
        help="Compute LM loss only where noisy encoder tokens were replaced by mask token.",
    )
    group.add_argument(
        "--diffar-corruption-mode",
        type=str,
        default="random_mask",
        choices=["random_mask", "block_causal", "full_mask", "bc_full50", "hybrid"],
        help=(
            "Training corruption process: random_mask preserves the original independent "
            "block-wise masking; block_causal samples a per-block cut and masks the suffix; "
            "full_mask masks every position of every block; bc_full50 is block_causal where "
            "each block is fully masked (cut=0) with prob 0.5 and otherwise cut~Uniform{0..S-1}; "
            "hybrid samples random_mask per block with --diffar-hybrid-random-mask-prob."
        ),
    )
    group.add_argument(
        "--diffar-mdlm-no-decoder",
        action="store_true",
        default=False,
        help=(
            "MDLM mode: skip the AR decoder entirely; LM logits come from the "
            "bidirectional encoder states over the noisy stream. Requires "
            "--decoder-num-layers 0."
        ),
    )
    group.add_argument(
        "--diffar-hybrid-random-mask-prob",
        type=float,
        default=0.5,
        help="For --diffar-corruption-mode hybrid, probability of using random_mask per block.",
    )
    group.add_argument(
        "--diffar-attention-backend",
        type=str,
        default="dense",
        choices=["dense", "magi", "flex"],
        help="Use dense Megatron/TE masks, MagiAttention ranges, or PyTorch FlexAttention masks.",
    )
    group.add_argument(
        "--diffar-decoder-conditioning",
        type=str,
        default="tok",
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
        help=(
            "Decoder conditioning mode: shifted tokens, encoder self-conditioning, "
            "causal token prefix KV, or 2-stream residual fuse (fuse+cs+ar)."
        ),
    )
    group.add_argument(
        "--diffar-clean-compression",
        type=str,
        default="none",
        choices=["none", "linear", "qformer"],
        help="Clean-stream compression before encoder blocks.",
    )
    group.add_argument(
        "--diffar-clean-compression-rate",
        type=int,
        default=1,
        help="Compress clean stream length by this rate; must divide block size.",
    )
    group.add_argument(
        "--diffar-clean-qformer-num-layers",
        type=int,
        default=1,
        help="Number of local Q-Former layers for clean compression.",
    )
    group.add_argument(
        "--diffar-clean-loss-weight",
        type=float,
        default=0.5,
        help=(
            "Weight on the clean-stream mean CE when balancing the dual-stream objective "
            "(prefix+cs+ar) losses."
        ),
    )
    group.add_argument(
        "--diffar-noisy-loss-weight",
        type=float,
        default=0.5,
        help=(
            "Weight on the noisy-stream mean CE when balancing the dual-stream objective "
            "(prefix+cs+ar, fuse+cs+ar) losses."
        ),
    )
    group.add_argument(
        "--diffar-eod-token-id",
        type=int,
        default=-1,
        help=(
            "EOD token id used to reset residual-fuse previous-token embeddings to e_null. "
            "-1 auto-resolves from tokenizer.eod; set -2 to disable EOD reset."
        ),
    )
    group.add_argument(
        "--diffar-fuse-zero-init",
        action="store_true",
        default=False,
        help="Zero-initialize fuse_proj.weight instead of small-variance normal initialization.",
    )
    group.add_argument(
        "--diffar-no-encoder-final-norm",
        action="store_true",
        default=False,
        help="Omit encoder final RMSNorm/LayerNorm for continuous residual-stream AR parity.",
    )
    group.add_argument(
        "--diffar-trainable-mask-embedding",
        action="store_true",
        default=False,
        help="Allocate a standalone trainable mask_embedding vector while leaving word_embeddings frozen.",
    )
    group.add_argument(
        "--diffar-valid-vocab-size",
        type=int,
        default=-1,
        help="Mask logits >= valid_vocab_size to -inf before LM cross-entropy loss (-1 disables).",
    )
    group.add_argument(
        "--diffar-gated-lora",
        action="store_true",
        default=False,
        help="Enable StreamRoutedGatedLoRALinear adapters on encoder and decoder blocks.",
    )
    group.add_argument("--diffar-lora-rank", type=int, default=64)
    group.add_argument("--diffar-lora-alpha", type=float, default=128.0)
    group.add_argument(
        "--diffar-lora-clean-stream",
        type=str,
        default="off",
        choices=["off", "shared"],
        help="Clean-stream LoRA routing: 'off' keeps exact zero delta on clean positions.",
    )
    group.add_argument(
        "--diffar-init-from-hf",
        type=str,
        default=None,
        help="Optional path to a HuggingFace Qwen3 checkpoint directory for initialization.",
    )
    group.add_argument(
        "--diffar-freeze-base",
        action="store_true",
        default=False,
        help="Freeze base model weights and train only LoRA, Fuse, and mask_embedding.",
    )
    group.add_argument(
        "--diffar-load-adapter",
        type=str,
        default=None,
        help=(
            "Optional exported DiffAR v1.2 adapter directory (adapter_model.safetensors + "
            "adapter_config.json) loaded on top of --diffar-init-from-hf (strict config/RoPE guard)."
        ),
    )
    group.add_argument(
        "--diffar-extra-memmap-path",
        type=str,
        default=None,
        help="Optional raw memmap .bin path mixed deterministically with --diffar-data-format indexed.",
    )
    group.add_argument(
        "--diffar-extra-memmap-weight",
        type=float,
        default=0.0,
        help="Mixing weight in [0, 1] for --diffar-extra-memmap-path.",
    )
    group.add_argument(
        "--diffar-distill-kl-weight",
        type=float,
        default=0.0,
        help="Weight on Clean->Noisy Forward KL KL(p_clean || q_noisy) per masked token.",
    )
    group.add_argument(
        "--diffar-distill-rkl-weight",
        type=float,
        default=0.0,
        help="Weight on Clean->Noisy Reverse KL KL(q_noisy || p_clean) per masked token.",
    )
    group.add_argument(
        "--diffar-distill-tv-weight",
        type=float,
        default=0.0,
        help="Weight on Clean->Noisy Total Variation 0.5*||q_noisy - p_clean||_1 per masked token.",
    )
    group.add_argument(
        "--diffar-distill-temperature",
        type=float,
        default=1.0,
        help="Softmax temperature for Clean->Noisy self-distillation.",
    )
    group.add_argument(
        "--diffar-distill-chunk-size",
        type=int,
        default=512,
        help="Masked-token chunk size for fp32 self-distillation reduction.",
    )
    return parser


def _resolve_mask_and_vocab(args) -> None:
    req_vocab = getattr(args, "vocab_size", None)
    if req_vocab is not None and int(req_vocab) > int(args.padded_vocab_size):
        args.padded_vocab_size = vocab_size_with_padding(int(req_vocab), args)

    if args.diffar_mask_token_id >= 0:
        mask_token_id = args.diffar_mask_token_id
    elif req_vocab is not None:
        mask_token_id = int(req_vocab)
    else:
        mask_token_id = args.padded_vocab_size - 1

    if mask_token_id >= args.padded_vocab_size:
        args.padded_vocab_size = vocab_size_with_padding(mask_token_id + 1, args)
    args.diffar_mask_token_id = int(mask_token_id)
    valid_vocab = int(getattr(args, "diffar_valid_vocab_size", -1))
    if valid_vocab > args.padded_vocab_size:
        raise ValueError(
            f"--diffar-valid-vocab-size={valid_vocab} exceeds padded_vocab_size={args.padded_vocab_size}"
        )


def _validate_mdlm_args(args) -> None:
    if (args.diffar_decoder_conditioning == "self_condition") != bool(args.diffar_mdlm_no_decoder):
        raise ValueError(
            "--diffar-decoder-conditioning self_condition requires --diffar-mdlm-no-decoder, "
            "and --diffar-mdlm-no-decoder requires "
            "--diffar-decoder-conditioning self_condition"
        )


def _resolve_eod_token_id(args, tokenizer=None) -> None:
    if int(getattr(args, "diffar_eod_token_id", -1)) != -1:
        return
    tok = tokenizer
    if tok is None:
        try:
            tok = get_tokenizer()
        except Exception:
            tok = None
    eod = getattr(tok, "eod", None) if tok is not None else None
    args.diffar_eod_token_id = int(eod) if eod is not None else -2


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
        if mode == "qformer" and int(args.diffar_clean_qformer_num_layers) <= 0:
            raise ValueError("--diffar-clean-qformer-num-layers must be positive")


def _validate_fp8_diffar_args(args) -> None:
    global _FP8_CLEAN_COMPRESSION_WARNED
    if getattr(args, "fp8", None) is None:
        return
    if args.diffar_attention_backend == "magi":
        raise ValueError("DiffAR FP8 support currently targets dense and flex attention, not magi.")
    if args.diffar_clean_compression != "none" and not _FP8_CLEAN_COMPRESSION_WARNED:
        print_rank_0(
            "WARNING: DiffAR FP8 with clean-stream compression is only partially covered by FP8; "
            "linear/qformer compression modules still run through PyTorch layers."
        )
        _FP8_CLEAN_COMPRESSION_WARNED = True


def _validate_causal_clean_stream_loss_weights(args) -> None:
    clean_weight = float(args.diffar_clean_loss_weight)
    noisy_weight = float(args.diffar_noisy_loss_weight)
    kl_weight = float(getattr(args, "diffar_distill_kl_weight", 0.0))
    rkl_weight = float(getattr(args, "diffar_distill_rkl_weight", 0.0))
    tv_weight = float(getattr(args, "diffar_distill_tv_weight", 0.0))
    temp = float(getattr(args, "diffar_distill_temperature", 1.0))
    chunk_size = int(getattr(args, "diffar_distill_chunk_size", 512))
    if clean_weight < 0.0:
        raise ValueError("--diffar-clean-loss-weight must be non-negative")
    if noisy_weight < 0.0:
        raise ValueError("--diffar-noisy-loss-weight must be non-negative")
    if kl_weight < 0.0 or rkl_weight < 0.0 or tv_weight < 0.0:
        raise ValueError("DiffAR self-distillation loss weights must be non-negative")
    if temp <= 0.0:
        raise ValueError("--diffar-distill-temperature must be positive")
    if chunk_size <= 0:
        raise ValueError("--diffar-distill-chunk-size must be positive")
    distill_weight = kl_weight + rkl_weight + tv_weight
    if distill_weight > 0.0:
        if args.diffar_decoder_conditioning not in CAUSAL_CLEAN_ENCODER_MODES:
            raise ValueError(
                "Clean->Noisy self-distillation requires --diffar-decoder-conditioning in "
                f"{sorted(CAUSAL_CLEAN_ENCODER_MODES)}"
            )
        if int(getattr(args, "tensor_model_parallel_size", 1)) != 1:
            raise ValueError(
                "Clean->Noisy self-distillation currently requires --tensor-model-parallel-size 1"
            )
    if clean_weight + noisy_weight + distill_weight <= 0.0:
        raise ValueError(
            "Sum of clean, noisy, and self-distillation loss weights must be positive"
        )


def _validate_corruption_args(args) -> None:
    hybrid_random_mask_prob = float(args.diffar_hybrid_random_mask_prob)
    if not 0.0 <= hybrid_random_mask_prob <= 1.0:
        raise ValueError("--diffar-hybrid-random-mask-prob must be in [0, 1]")


def _validate_moe_args(args) -> None:
    if getattr(args, "overlap_moe_expert_parallel_comm", False):
        raise ValueError(
            "DiffAR does not support --overlap-moe-expert-parallel-comm. "
            "Megatron's EP-overlap scheduler currently assumes GPTModel.build_schedule_plan, "
            "while DiffAR uses DiffARModel."
        )
    if (
        getattr(args, "num_experts", None) is not None
        and int(getattr(args, "tensor_model_parallel_size", 1)) > 1
        and not getattr(args, "sequence_parallel", False)
    ):
        raise ValueError(
            "DiffAR MoE currently requires --tensor-model-parallel-size 1. "
            "Megatron MoE training with TP>1 requires --sequence-parallel, but DiffAR "
            "does not support sequence parallel yet."
        )


def _diffar_base_num_layers(args) -> int:
    """Original Megatron num_layers before DiffAR exposes total depth to training utilities."""
    if not hasattr(args, "diffar_base_num_layers"):
        args.diffar_base_num_layers = int(args.num_layers)
    return int(args.diffar_base_num_layers)


def _diffar_total_num_layers(args) -> int:
    base_layers = _diffar_base_num_layers(args)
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
            if decoder_conditioning == "prefix":
                decoder_mask = make_decoder_prefix_magi_attention_mask(
                    seq_len, block_size, batch_size, device=device
                )
            elif decoder_conditioning == "prefix+cl":
                decoder_mask = make_decoder_prefix_clean_latent_magi_attention_mask(
                    seq_len,
                    block_size,
                    clean_compression_rate,
                    batch_size,
                    device=device,
                )
            elif decoder_conditioning == "prefix+cs":
                decoder_mask = make_decoder_clean_stream_magi_attention_mask(
                    seq_len,
                    block_size,
                    clean_compression_rate,
                    batch_size,
                    device=device,
                )
            elif decoder_conditioning == "prefix+cs+ar":
                decoder_mask = make_decoder_causal_clean_stream_magi_attention_mask(
                    seq_len,
                    block_size,
                    batch_size,
                    device=device,
                )
            elif decoder_conditioning == "fuse+cs+ar":
                decoder_mask = make_decoder_fuse_cs_ar_magi_attention_mask(
                    seq_len,
                    block_size,
                    batch_size,
                    device=device,
                )
            elif decoder_conditioning == "tok+cl":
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
            if decoder_conditioning in CAUSAL_CLEAN_ENCODER_MODES:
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
            if decoder_conditioning == "prefix":
                decoder_mask = make_decoder_prefix_flex_attention_mask(
                    seq_len, block_size, batch_size, device=device
                )
            elif decoder_conditioning == "prefix+cl":
                decoder_mask = make_decoder_prefix_clean_latent_flex_attention_mask(
                    seq_len,
                    block_size,
                    clean_compression_rate,
                    batch_size,
                    device=device,
                )
            elif decoder_conditioning == "prefix+cs":
                decoder_mask = make_decoder_clean_stream_flex_attention_mask(
                    seq_len,
                    block_size,
                    clean_compression_rate,
                    batch_size,
                    device=device,
                )
            elif decoder_conditioning == "prefix+cs+ar":
                decoder_mask = make_decoder_causal_clean_stream_flex_attention_mask(
                    seq_len,
                    block_size,
                    batch_size,
                    device=device,
                )
            elif decoder_conditioning == "fuse+cs+ar":
                decoder_mask = make_decoder_fuse_cs_ar_flex_attention_mask(
                    seq_len,
                    block_size,
                    batch_size,
                    device=device,
                )
            elif decoder_conditioning == "tok+cl":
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
            if decoder_conditioning in CAUSAL_CLEAN_ENCODER_MODES:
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
            if decoder_conditioning == "prefix":
                decoder_mask = make_decoder_prefix_attention_mask(seq_len, block_size, device=device)
            elif decoder_conditioning == "prefix+cl":
                decoder_mask = make_decoder_prefix_clean_latent_attention_mask(
                    seq_len,
                    block_size,
                    clean_compression_rate,
                    device=device,
                )
            elif decoder_conditioning == "prefix+cs":
                decoder_mask = make_decoder_clean_stream_attention_mask(
                    seq_len,
                    block_size,
                    clean_compression_rate,
                    device=device,
                )
            elif decoder_conditioning == "prefix+cs+ar":
                decoder_mask = make_decoder_causal_clean_stream_attention_mask(
                    seq_len,
                    block_size,
                    device=device,
                )
            elif decoder_conditioning == "fuse+cs+ar":
                decoder_mask = make_decoder_fuse_cs_ar_attention_mask(
                    seq_len,
                    block_size,
                    device=device,
                )
            elif decoder_conditioning == "tok+cl":
                decoder_mask = make_decoder_tf_full_cross_attention_mask(
                    seq_len,
                    block_size,
                    clean_compression_rate,
                    device=device,
                )
            else:
                decoder_mask = make_decoder_attention_mask(seq_len, block_size, device=device)
            if decoder_conditioning in CAUSAL_CLEAN_ENCODER_MODES:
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
        raise ValueError("The DiffAR frontend currently supports pipeline-model-parallel-size=1")

    _resolve_mask_and_vocab(args)
    _resolve_eod_token_id(args)
    _validate_corruption_args(args)
    _validate_clean_compression_args(args)
    _validate_mdlm_args(args)
    _validate_fp8_diffar_args(args)
    _validate_causal_clean_stream_loss_weights(args)
    _validate_moe_args(args)
    # Keep Megatron's original num_layers as the per-stack fallback while
    # constructing DiffAR configs. After construction, expose total DiffAR depth so
    # generic Megatron training utilities, such as FLOPs accounting, match the
    # full encoder+decoder MoE layer pattern.
    args.num_layers = _diffar_base_num_layers(args)
    if config is None:
        config = core_transformer_config_from_args(args)
    print_rank_0(
        "building DiffAR model "
        f"(encoder_layers={args.encoder_num_layers or args.num_layers}, "
        f"decoder_layers={args.decoder_num_layers or args.num_layers}, "
        f"mask_token_id={args.diffar_mask_token_id}, "
        f"eod_token_id={getattr(args, 'diffar_eod_token_id', -1)}, "
        f"corruption_mode={args.diffar_corruption_mode}, "
        f"hybrid_random_mask_prob={args.diffar_hybrid_random_mask_prob}, "
        f"attention_backend={args.diffar_attention_backend}, "
        f"decoder_conditioning={args.diffar_decoder_conditioning}, "
        f"clean_compression={args.diffar_clean_compression}, "
        f"clean_compression_rate={args.diffar_clean_compression_rate}) ..."
    )
    model = build_diffar_model_from_args(args, config)
    if getattr(args, "diffar_init_from_hf", None):
        hf_info = load_hf_qwen3_into_diffar(model, args.diffar_init_from_hf)
        print_rank_0(f"> initialized DiffAR weights from HF {args.diffar_init_from_hf}: {hf_info}")
    if getattr(args, "diffar_freeze_base", False):
        freeze_stats = freeze_base_for_diffar_lora(model)
        pct = 100.0 * freeze_stats["trainable_params"] / max(1, freeze_stats["total_params"])
        print_rank_0(
            "> froze base model weights: "
            f"total={freeze_stats['total_params']:,}, "
            f"trainable={freeze_stats['trainable_params']:,} ({pct:.2f}%), "
            f"frozen={freeze_stats['frozen_params']:,}"
        )
    if getattr(args, "diffar_load_adapter", None):
        if not getattr(args, "diffar_init_from_hf", None):
            raise ValueError("--diffar-load-adapter requires --diffar-init-from-hf (the frozen base)")
        from megatron_diffar.hf_qwen3_bridge import load_v12_adapter_into_diffar

        adapter_info = load_v12_adapter_into_diffar(model, args.diffar_load_adapter, args=args)
        print_rank_0(f"> loaded DiffAR v1.2 adapter {args.diffar_load_adapter}: {adapter_info}")
    args.num_layers = _diffar_total_num_layers(args)
    if not pre_process or not post_process:
        raise ValueError("DiffAR frontend does not yet support pipeline stage partial models")
    return model


def get_batch(data_iterator):
    args = get_args()
    keys = ["tokens"]
    datatype = torch.int64

    data = next(data_iterator) if data_iterator is not None else None
    data_b = tensor_parallel.broadcast_data(keys, data, datatype)
    clean = data_b["tokens"].long()

    noisy, masked_positions = sample_noisy_per_block(
        clean,
        args.diffar_block_size,
        args.diffar_mask_token_id,
        args.diffar_corruption_mode,
        args.diffar_hybrid_random_mask_prob,
    )
    decoder_input = shift_right_per_block(
        clean, args.diffar_block_size, args.diffar_mask_token_id
    )

    encoder_mask, decoder_mask = _get_static_masks(
        clean.size(1),
        args.diffar_block_size,
        clean.size(0),
        clean.device,
        args.diffar_attention_backend,
        args.diffar_decoder_conditioning,
        args.diffar_clean_compression,
        args.diffar_clean_compression_rate,
    )
    loss_mask = masked_positions.float() if args.diffar_masked_loss_only else torch.ones_like(clean).float()
    labels = clean
    if args.diffar_decoder_conditioning in CAUSAL_CLEAN_ENCODER_MODES:
        labels, loss_mask = _dual_stream_labels_and_loss_mask(clean, loss_mask)
    prefix_input = clean
    return clean, noisy, decoder_input, prefix_input, labels, loss_mask, encoder_mask, decoder_mask


def _split_dual_stream_loss_mask(
    loss_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if loss_mask.size(1) % 2 != 0:
        raise ValueError("dual-stream loss_mask must have length 2 * seq_len")
    seq_len = loss_mask.size(1) // 2
    clean_mask = loss_mask[:, :seq_len].float()
    noisy_mask = loss_mask[:, seq_len:].float()
    clean_token_count = clean_mask.sum()
    noisy_token_count = noisy_mask.sum()
    total_token_count = clean_token_count + noisy_token_count
    return clean_mask, noisy_mask, clean_token_count, noisy_token_count, total_token_count


def _split_dual_stream_losses(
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
        raise ValueError("dual-stream denoise losses and loss_mask must both have length 2 * seq_len")
    seq_len = denoise_losses.size(1) // 2
    clean_losses = denoise_losses[:, :seq_len]
    noisy_losses = denoise_losses[:, seq_len:]
    clean_mask, noisy_mask, clean_token_count, noisy_token_count, total_token_count = (
        _split_dual_stream_loss_mask(loss_mask)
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


def _dual_stream_balanced_mean(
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


def _dual_stream_labels_and_loss_mask(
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


def _dual_stream_loss_func(
    loss_mask: torch.Tensor,
    clean_stream_loss_weight: float,
    noisy_stream_loss_weight: float,
    output_tensor,
    distill_kl_weight: float = 0.0,
    distill_rkl_weight: float = 0.0,
    distill_tv_weight: float = 0.0,
):
    if isinstance(output_tensor, tuple):
        raw_lm_losses, kl_mean, rkl_mean, tv_mean, distill_count = output_tensor
        losses = raw_lm_losses.float()
        has_distill = True
    else:
        losses = output_tensor.float()
        kl_mean = rkl_mean = tv_mean = distill_count = None
        has_distill = False

    (
        clean_losses,
        noisy_losses,
        clean_mask,
        noisy_mask,
        clean_token_count,
        noisy_token_count,
        total_token_count,
    ) = _split_dual_stream_losses(losses, loss_mask)

    clean_numerator = torch.sum(clean_losses * clean_mask)
    noisy_numerator = torch.sum(noisy_losses * noisy_mask)
    clean_w = float(clean_stream_loss_weight)
    noisy_w = float(noisy_stream_loss_weight)
    kl_w = float(distill_kl_weight)
    rkl_w = float(distill_rkl_weight)
    tv_w = float(distill_tv_weight)
    distill_active = has_distill and (kl_w > 0.0 or rkl_w > 0.0 or tv_w > 0.0)

    if not distill_active:
        balanced_mean, clean_numerator, noisy_numerator, clean_token_count, noisy_token_count, total_token_count = (
            _dual_stream_balanced_mean(
                clean_losses,
                noisy_losses,
                clean_mask,
                noisy_mask,
                clean_w,
                noisy_w,
            )
        )
        effective_count = total_token_count
    else:
        clean_mean = clean_numerator / clean_token_count.clamp_min(1.0)
        noisy_mean = noisy_numerator / noisy_token_count.clamp_min(1.0)
        balanced_mean = (
            (clean_w * clean_mean if clean_w > 0.0 else 0.0)
            + (noisy_w * noisy_mean if noisy_w > 0.0 else 0.0)
            + (kl_w * kl_mean if kl_w > 0.0 else 0.0)
            + (rkl_w * rkl_mean if rkl_w > 0.0 else 0.0)
            + (tv_w * tv_mean if tv_w > 0.0 else 0.0)
        )
        effective_count = total_token_count if (clean_w > 0.0 or noisy_w > 0.0) else distill_count

    # Megatron divides the returned scalar by num_tokens before backward.
    loss = balanced_mean * effective_count.clamp_min(1.0)

    clean_tokens = clean_token_count.clone().detach().to(torch.int)
    noisy_tokens = noisy_token_count.clone().detach().to(torch.int)
    num_tokens = effective_count.clone().detach().to(torch.int)

    report = {
        "lm loss": torch.cat([loss.clone().detach().view(1), num_tokens.view(1)]),
        "diffar clean loss": torch.cat(
            [clean_numerator.clone().detach().view(1), clean_tokens.view(1)]
        ),
        "diffar noisy loss": torch.cat(
            [noisy_numerator.clone().detach().view(1), noisy_tokens.view(1)]
        ),
    }
    if distill_active:
        distill_tokens = distill_count.clone().detach().to(torch.int)
        report["diffar distill kl"] = torch.cat(
            [(kl_mean.detach() * distill_count.detach()).view(1), distill_tokens.view(1)]
        )
        report["diffar distill tv"] = torch.cat(
            [(tv_mean.detach() * distill_count.detach()).view(1), distill_tokens.view(1)]
        )
        if rkl_w > 0.0:
            report["diffar distill rkl"] = torch.cat(
                [(rkl_mean.detach() * distill_count.detach()).view(1), distill_tokens.view(1)]
            )
    return loss, num_tokens, report


def forward_step(data_iterator, model):
    timers = get_timers()
    timers("batch-generator", log_level=2).start()
    batch = get_batch(data_iterator)
    timers("batch-generator").stop()

    args = get_args()
    clean, noisy, decoder_input, prefix_input, labels, loss_mask, encoder_mask, decoder_mask = batch
    if args.diffar_decoder_conditioning in FUSE_CONDITIONING_MODES:
        prev_input_ids, prev_is_null = build_prev_token_ids_and_null_mask(
            clean, eod_token_id=int(getattr(args, "diffar_eod_token_id", -2))
        )
    else:
        prev_input_ids, prev_is_null = None, None
    kl_w = float(getattr(args, "diffar_distill_kl_weight", 0.0))
    rkl_w = float(getattr(args, "diffar_distill_rkl_weight", 0.0))
    tv_w = float(getattr(args, "diffar_distill_tv_weight", 0.0))
    distill_active = (kl_w > 0.0 or rkl_w > 0.0 or tv_w > 0.0) and (
        args.diffar_decoder_conditioning in CAUSAL_CLEAN_ENCODER_MODES
    )
    noisy_mask_for_distill = loss_mask[:, clean.size(1) :] if distill_active else None
    ce_requires_grad = (
        float(args.diffar_clean_loss_weight) > 0.0
        or float(args.diffar_noisy_loss_weight) > 0.0
    )
    output_tensor = model(
        clean_input_ids=clean,
        noisy_input_ids=noisy,
        decoder_input_ids=decoder_input,
        encoder_attention_mask=encoder_mask,
        decoder_attention_mask=decoder_mask,
        prefix_input_ids=prefix_input,
        lm_labels=labels,
        prev_input_ids=prev_input_ids,
        prev_is_null=prev_is_null,
        distill_kl_weight=kl_w,
        distill_rkl_weight=rkl_w,
        distill_tv_weight=tv_w,
        distill_temperature=float(getattr(args, "diffar_distill_temperature", 1.0)),
        distill_chunk_size=int(getattr(args, "diffar_distill_chunk_size", 512)),
        distill_mask=noisy_mask_for_distill,
        ce_requires_grad=ce_requires_grad,
    )
    if args.diffar_decoder_conditioning in CAUSAL_CLEAN_ENCODER_MODES:
        loss_func_impl = partial(
            _dual_stream_loss_func,
            loss_mask,
            float(args.diffar_clean_loss_weight),
            float(args.diffar_noisy_loss_weight),
            distill_kl_weight=kl_w,
            distill_rkl_weight=rkl_w,
            distill_tv_weight=tv_w,
        )
    else:
        loss_func_impl = partial(loss_func, loss_mask)
    return output_tensor, loss_func_impl


def train_valid_test_datasets_provider(train_val_test_num_samples):
    args = get_args()
    tokenizer = build_tokenizer(args)
    _resolve_mask_and_vocab(args)
    _resolve_eod_token_id(args, tokenizer)
    _validate_corruption_args(args)
    _validate_clean_compression_args(args)
    _validate_mdlm_args(args)
    _validate_fp8_diffar_args(args)
    _validate_causal_clean_stream_loss_weights(args)
    _validate_moe_args(args)
    print_rank_0(f"> building DiffAR datasets from {args.diffar_data_path}")
    return build_diffar_datasets(args, tokenizer, train_val_test_num_samples)


if __name__ == "__main__":
    pretrain(
        train_valid_test_datasets_provider,
        model_provider,
        ModelType.encoder_or_decoder,
        forward_step,
        extra_args_provider=add_diffar_args,
        args_defaults={"tokenizer_type": "GPT2BPETokenizer"},
    )
