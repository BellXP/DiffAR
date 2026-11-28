"""E2D2-AR block masks in Megatron attention-mask convention."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


MAGI_ATTN_FULL = 0
MAGI_ATTN_CAUSAL = 1


@dataclass(frozen=True)
class MagiAttentionMask:
    """Range metadata for MagiAttention's flex_flash_attn_func."""

    q_ranges: torch.Tensor
    k_ranges: torch.Tensor
    attn_type_map: torch.Tensor
    max_seqlen_q: int
    q_len: int
    kv_len: int
    batch_size: int


@dataclass(frozen=True)
class FlexAttentionMask:
    """BlockMask metadata for PyTorch FlexAttention."""

    block_mask: Any
    q_len: int
    kv_len: int
    batch_size: int


def make_encoder_allowed_mask(seq_len: int, block_size: int, device=None) -> torch.Tensor:
    """Return fused encoder mask for [clean | noisy], with True meaning attend."""
    q_idx = torch.arange(2 * seq_len, device=device).unsqueeze(1)
    k_idx = torch.arange(2 * seq_len, device=device).unsqueeze(0)

    q_is_noisy = q_idx >= seq_len
    k_is_noisy = k_idx >= seq_len

    q_pos = torch.where(q_is_noisy, q_idx - seq_len, q_idx)
    k_pos = torch.where(k_is_noisy, k_idx - seq_len, k_idx)
    q_block = q_pos // block_size
    k_block = k_pos // block_size

    clean_to_clean = (~q_is_noisy) & (~k_is_noisy) & (q_block >= k_block)
    noisy_to_clean = q_is_noisy & (~k_is_noisy) & (q_block > k_block)
    noisy_to_noisy = q_is_noisy & k_is_noisy & (q_block == k_block)
    return clean_to_clean | noisy_to_clean | noisy_to_noisy


def make_causal_clean_encoder_allowed_mask(
    seq_len: int,
    block_size: int,
    device=None,
) -> torch.Tensor:
    """Return encoder mask for [clean | noisy] with token-causal clean attention."""
    if seq_len % block_size != 0:
        raise ValueError(f"seq_len={seq_len} must be divisible by block_size={block_size}")

    q_idx = torch.arange(2 * seq_len, device=device).unsqueeze(1)
    k_idx = torch.arange(2 * seq_len, device=device).unsqueeze(0)

    q_is_noisy = q_idx >= seq_len
    k_is_noisy = k_idx >= seq_len

    q_pos = torch.where(q_is_noisy, q_idx - seq_len, q_idx)
    k_pos = torch.where(k_is_noisy, k_idx - seq_len, k_idx)
    q_block = q_pos // block_size
    k_block = k_pos // block_size

    clean_to_clean = (~q_is_noisy) & (~k_is_noisy) & (q_pos >= k_pos)
    noisy_to_clean = q_is_noisy & (~k_is_noisy) & (q_block > k_block)
    noisy_to_noisy = q_is_noisy & k_is_noisy & (q_block == k_block)
    return clean_to_clean | noisy_to_clean | noisy_to_noisy


def make_compressed_encoder_allowed_mask(
    seq_len: int,
    block_size: int,
    compression_rate: int,
    device=None,
) -> torch.Tensor:
    """Return encoder mask for [compressed_clean | noisy], True meaning attend."""
    if compression_rate <= 0:
        raise ValueError("compression_rate must be positive")
    if seq_len % block_size != 0:
        raise ValueError(f"seq_len={seq_len} must be divisible by block_size={block_size}")
    if seq_len % compression_rate != 0:
        raise ValueError(f"seq_len={seq_len} must be divisible by compression_rate={compression_rate}")
    if block_size % compression_rate != 0:
        raise ValueError(
            f"block_size={block_size} must be divisible by compression_rate={compression_rate}"
        )

    clean_len = seq_len // compression_rate
    total_len = clean_len + seq_len
    q_idx = torch.arange(total_len, device=device).unsqueeze(1)
    k_idx = torch.arange(total_len, device=device).unsqueeze(0)

    q_is_noisy = q_idx >= clean_len
    k_is_noisy = k_idx >= clean_len

    q_clean_pos = q_idx * compression_rate
    k_clean_pos = k_idx * compression_rate
    q_noisy_pos = q_idx - clean_len
    k_noisy_pos = k_idx - clean_len

    q_pos = torch.where(q_is_noisy, q_noisy_pos, q_clean_pos)
    k_pos = torch.where(k_is_noisy, k_noisy_pos, k_clean_pos)
    q_block = q_pos // block_size
    k_block = k_pos // block_size

    clean_to_clean = (~q_is_noisy) & (~k_is_noisy) & (q_block >= k_block)
    noisy_to_clean = q_is_noisy & (~k_is_noisy) & (q_block > k_block)
    noisy_to_noisy = q_is_noisy & k_is_noisy & (q_block == k_block)
    return clean_to_clean | noisy_to_clean | noisy_to_noisy


def make_decoder_allowed_mask(seq_len: int, block_size: int, device=None) -> torch.Tensor:
    """Return decoder mask over fused keys [encoder | decoder], True meaning attend."""
    q_idx = torch.arange(seq_len, device=device).unsqueeze(1)
    kv_idx = torch.arange(2 * seq_len, device=device).unsqueeze(0)

    is_dec_kv = kv_idx >= seq_len
    q_block = q_idx // block_size
    kv_pos = torch.where(is_dec_kv, kv_idx - seq_len, kv_idx)
    kv_block = kv_pos // block_size

    cross_mask = (~is_dec_kv) & (q_block == kv_block)
    self_mask = is_dec_kv & (q_block == kv_block) & (q_idx >= kv_pos)
    return cross_mask | self_mask


def make_decoder_prefix_allowed_mask(seq_len: int, block_size: int, device=None) -> torch.Tensor:
    """Return decoder mask over fused keys [prefix_tokens | decoder], True meaning attend."""
    q_idx = torch.arange(seq_len, device=device).unsqueeze(1)
    kv_idx = torch.arange(2 * seq_len, device=device).unsqueeze(0)

    is_dec_kv = kv_idx >= seq_len
    q_block = q_idx // block_size
    kv_pos = torch.where(is_dec_kv, kv_idx - seq_len, kv_idx)
    kv_block = kv_pos // block_size

    prefix_mask = (~is_dec_kv) & (q_block == kv_block) & (q_idx > kv_pos)
    self_mask = is_dec_kv & (q_block == kv_block) & (q_idx >= kv_pos)
    return prefix_mask | self_mask


def make_decoder_full_prefix_allowed_mask(seq_len: int, block_size: int, device=None) -> torch.Tensor:
    """Return mask for full causal prefix KV plus block-causal decoder KV."""
    q_idx = torch.arange(seq_len, device=device).unsqueeze(1)
    kv_idx = torch.arange(2 * seq_len, device=device).unsqueeze(0)

    is_dec_kv = kv_idx >= seq_len
    q_block = q_idx // block_size
    kv_pos = torch.where(is_dec_kv, kv_idx - seq_len, kv_idx)
    kv_block = kv_pos // block_size

    prefix_mask = (~is_dec_kv) & (q_idx > kv_pos)
    self_mask = is_dec_kv & (q_block == kv_block) & (q_idx >= kv_pos)
    return prefix_mask | self_mask


def make_decoder_prefix_bidirectional_allowed_mask(
    seq_len: int, block_size: int, device=None
) -> torch.Tensor:
    """Return ar-prefix corrector mask with full same-block prefix visibility."""
    q_idx = torch.arange(seq_len, device=device).unsqueeze(1)
    kv_idx = torch.arange(2 * seq_len, device=device).unsqueeze(0)

    is_dec_kv = kv_idx >= seq_len
    q_block = q_idx // block_size
    kv_pos = torch.where(is_dec_kv, kv_idx - seq_len, kv_idx)
    kv_block = kv_pos // block_size

    prefix_mask = (~is_dec_kv) & (q_block == kv_block)
    self_mask = is_dec_kv & (q_block == kv_block) & (q_idx >= kv_pos)
    return prefix_mask | self_mask


def make_decoder_full_prefix_bidirectional_allowed_mask(
    seq_len: int, block_size: int, device=None
) -> torch.Tensor:
    """Return corrector mask with full prefix visibility and block-causal decoder KV."""
    q_idx = torch.arange(seq_len, device=device).unsqueeze(1)
    kv_idx = torch.arange(2 * seq_len, device=device).unsqueeze(0)

    is_dec_kv = kv_idx >= seq_len
    q_block = q_idx // block_size
    kv_pos = torch.where(is_dec_kv, kv_idx - seq_len, kv_idx)
    kv_block = kv_pos // block_size

    prefix_mask = ~is_dec_kv
    self_mask = is_dec_kv & (q_block == kv_block) & (q_idx >= kv_pos)
    return prefix_mask | self_mask


def make_decoder_prefix_clean_latent_allowed_mask(
    seq_len: int,
    block_size: int,
    compression_rate: int,
    device=None,
) -> torch.Tensor:
    """Return ar-prefix mask with previous-block clean latents as extra KV."""
    if compression_rate <= 0:
        raise ValueError("compression_rate must be positive")
    if seq_len % block_size != 0:
        raise ValueError(f"seq_len={seq_len} must be divisible by block_size={block_size}")
    if seq_len % compression_rate != 0:
        raise ValueError(f"seq_len={seq_len} must be divisible by compression_rate={compression_rate}")
    if block_size % compression_rate != 0:
        raise ValueError(
            f"block_size={block_size} must be divisible by compression_rate={compression_rate}"
        )

    clean_len = seq_len // compression_rate
    q_idx = torch.arange(seq_len, device=device).unsqueeze(1)
    kv_idx = torch.arange(clean_len + 2 * seq_len, device=device).unsqueeze(0)

    is_clean_kv = kv_idx < clean_len
    is_prefix_kv = (kv_idx >= clean_len) & (kv_idx < clean_len + seq_len)
    is_dec_kv = kv_idx >= clean_len + seq_len

    q_block = q_idx // block_size
    clean_block = (kv_idx * compression_rate) // block_size
    prefix_pos = kv_idx - clean_len
    dec_pos = kv_idx - clean_len - seq_len
    prefix_block = prefix_pos // block_size
    dec_block = dec_pos // block_size

    clean_mask = is_clean_kv & (q_block > clean_block)
    prefix_mask = is_prefix_kv & (q_block == prefix_block) & (q_idx > prefix_pos)
    self_mask = is_dec_kv & (q_block == dec_block) & (q_idx >= dec_pos)
    return clean_mask | prefix_mask | self_mask


def make_decoder_full_latents_allowed_mask(
    seq_len: int,
    block_size: int,
    compression_rate: int,
    *,
    bidirectional_prefix: bool = False,
    device=None,
) -> torch.Tensor:
    """Return APC mask with extra noisy encoder latents as same-block KV."""
    if compression_rate <= 0:
        raise ValueError("compression_rate must be positive")
    if seq_len % block_size != 0:
        raise ValueError(f"seq_len={seq_len} must be divisible by block_size={block_size}")
    if seq_len % compression_rate != 0:
        raise ValueError(f"seq_len={seq_len} must be divisible by compression_rate={compression_rate}")
    if block_size % compression_rate != 0:
        raise ValueError(
            f"block_size={block_size} must be divisible by compression_rate={compression_rate}"
        )

    clean_len = seq_len // compression_rate
    q_idx = torch.arange(seq_len, device=device).unsqueeze(1)
    kv_idx = torch.arange(clean_len + 3 * seq_len, device=device).unsqueeze(0)

    noisy_kv_start = clean_len
    prefix_kv_start = clean_len + seq_len
    dec_kv_start = clean_len + 2 * seq_len
    is_clean_kv = kv_idx < clean_len
    is_noisy_kv = (kv_idx >= noisy_kv_start) & (kv_idx < prefix_kv_start)
    is_prefix_kv = (kv_idx >= prefix_kv_start) & (kv_idx < dec_kv_start)
    is_dec_kv = kv_idx >= dec_kv_start

    q_block = q_idx // block_size
    clean_block = (kv_idx * compression_rate) // block_size
    noisy_pos = kv_idx - noisy_kv_start
    prefix_pos = kv_idx - prefix_kv_start
    dec_pos = kv_idx - dec_kv_start
    noisy_block = noisy_pos // block_size
    prefix_block = prefix_pos // block_size
    dec_block = dec_pos // block_size

    clean_mask = is_clean_kv & (q_block > clean_block)
    noisy_mask = is_noisy_kv & (q_block == noisy_block)
    if bidirectional_prefix:
        prefix_mask = is_prefix_kv & (q_block == prefix_block)
    else:
        prefix_mask = is_prefix_kv & (q_block == prefix_block) & (q_idx > prefix_pos)
    self_mask = is_dec_kv & (q_block == dec_block) & (q_idx >= dec_pos)
    return clean_mask | noisy_mask | prefix_mask | self_mask


def make_decoder_tf_full_cross_allowed_mask(
    seq_len: int,
    block_size: int,
    compression_rate: int,
    device=None,
) -> torch.Tensor:
    """Return teacher-forcing mask with [clean | noisy_encoder | decoder_self] KV."""
    if compression_rate <= 0:
        raise ValueError("compression_rate must be positive")
    if seq_len % block_size != 0:
        raise ValueError(f"seq_len={seq_len} must be divisible by block_size={block_size}")
    if seq_len % compression_rate != 0:
        raise ValueError(f"seq_len={seq_len} must be divisible by compression_rate={compression_rate}")
    if block_size % compression_rate != 0:
        raise ValueError(
            f"block_size={block_size} must be divisible by compression_rate={compression_rate}"
        )

    clean_len = seq_len // compression_rate
    q_idx = torch.arange(seq_len, device=device).unsqueeze(1)
    kv_idx = torch.arange(clean_len + 2 * seq_len, device=device).unsqueeze(0)

    is_clean_kv = kv_idx < clean_len
    is_noisy_kv = (kv_idx >= clean_len) & (kv_idx < clean_len + seq_len)
    is_dec_kv = kv_idx >= clean_len + seq_len

    q_block = q_idx // block_size
    clean_block = (kv_idx * compression_rate) // block_size
    noisy_pos = kv_idx - clean_len
    dec_pos = kv_idx - clean_len - seq_len
    noisy_block = noisy_pos // block_size
    dec_block = dec_pos // block_size

    clean_mask = is_clean_kv & (q_block > clean_block)
    noisy_cross_mask = is_noisy_kv & (q_block == noisy_block)
    self_mask = is_dec_kv & (q_block == dec_block) & (q_idx >= dec_pos)
    return clean_mask | noisy_cross_mask | self_mask


def make_decoder_prefix_clean_latent_bidirectional_allowed_mask(
    seq_len: int,
    block_size: int,
    compression_rate: int,
    device=None,
) -> torch.Tensor:
    """Return corrector mask with previous clean latents and full same-block prefix."""
    if compression_rate <= 0:
        raise ValueError("compression_rate must be positive")
    if seq_len % block_size != 0:
        raise ValueError(f"seq_len={seq_len} must be divisible by block_size={block_size}")
    if seq_len % compression_rate != 0:
        raise ValueError(f"seq_len={seq_len} must be divisible by compression_rate={compression_rate}")
    if block_size % compression_rate != 0:
        raise ValueError(
            f"block_size={block_size} must be divisible by compression_rate={compression_rate}"
        )

    clean_len = seq_len // compression_rate
    q_idx = torch.arange(seq_len, device=device).unsqueeze(1)
    kv_idx = torch.arange(clean_len + 2 * seq_len, device=device).unsqueeze(0)

    is_clean_kv = kv_idx < clean_len
    is_prefix_kv = (kv_idx >= clean_len) & (kv_idx < clean_len + seq_len)
    is_dec_kv = kv_idx >= clean_len + seq_len

    q_block = q_idx // block_size
    clean_block = (kv_idx * compression_rate) // block_size
    prefix_pos = kv_idx - clean_len
    dec_pos = kv_idx - clean_len - seq_len
    prefix_block = prefix_pos // block_size
    dec_block = dec_pos // block_size

    clean_mask = is_clean_kv & (q_block > clean_block)
    prefix_mask = is_prefix_kv & (q_block == prefix_block)
    self_mask = is_dec_kv & (q_block == dec_block) & (q_idx >= dec_pos)
    return clean_mask | prefix_mask | self_mask


def _validate_clean_stream_mask_args(
    seq_len: int,
    block_size: int,
    compression_rate: int,
    clean_seq_len: int,
    noisy_position_offset: int,
) -> None:
    if compression_rate <= 0:
        raise ValueError("compression_rate must be positive")
    if seq_len <= 0:
        raise ValueError("seq_len must be positive")
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    if block_size % compression_rate != 0:
        raise ValueError(
            f"block_size={block_size} must be divisible by compression_rate={compression_rate}"
        )
    if clean_seq_len < 0:
        raise ValueError("clean_seq_len must be non-negative")
    if clean_seq_len % compression_rate != 0:
        raise ValueError(
            f"clean_seq_len={clean_seq_len} must be divisible by compression_rate={compression_rate}"
        )
    if clean_seq_len % block_size != 0:
        raise ValueError(
            f"clean_seq_len={clean_seq_len} must be divisible by block_size={block_size}"
        )
    if noisy_position_offset < 0:
        raise ValueError("noisy_position_offset must be non-negative")
    if noisy_position_offset % block_size != 0:
        raise ValueError(
            f"noisy_position_offset={noisy_position_offset} must be divisible by block_size={block_size}"
        )
    if seq_len % block_size != 0:
        raise ValueError(f"seq_len={seq_len} must be divisible by block_size={block_size}")


def make_decoder_clean_stream_allowed_mask(
    seq_len: int,
    block_size: int,
    compression_rate: int,
    *,
    clean_seq_len: int | None = None,
    noisy_position_offset: int = 0,
    bidirectional_prefix: bool = False,
    device=None,
) -> torch.Tensor:
    """Return decoder mask for Q=[clean|noisy], KV=[prefix|clean|noisy]."""
    if clean_seq_len is None:
        clean_seq_len = seq_len
    _validate_clean_stream_mask_args(
        seq_len,
        block_size,
        compression_rate,
        clean_seq_len,
        noisy_position_offset,
    )

    clean_len = clean_seq_len // compression_rate
    q_idx = torch.arange(clean_len + seq_len, device=device).unsqueeze(1)
    kv_idx = torch.arange(seq_len + clean_len + seq_len, device=device).unsqueeze(0)
    clean_kv_start = seq_len
    noisy_kv_start = seq_len + clean_len

    q_is_clean = q_idx < clean_len
    q_clean_pos = q_idx * compression_rate
    q_noisy_pos = q_idx - clean_len + noisy_position_offset
    q_clean_block = q_clean_pos // block_size
    q_noisy_block = q_noisy_pos // block_size

    is_prefix_kv = kv_idx < seq_len
    is_clean_kv = (kv_idx >= clean_kv_start) & (kv_idx < noisy_kv_start)
    is_noisy_kv = kv_idx >= noisy_kv_start

    prefix_pos = kv_idx + noisy_position_offset
    clean_pos = (kv_idx - clean_kv_start) * compression_rate
    noisy_pos = kv_idx - noisy_kv_start + noisy_position_offset
    prefix_block = prefix_pos // block_size
    clean_block = clean_pos // block_size
    noisy_block = noisy_pos // block_size

    clean_query_mask = q_is_clean & is_clean_kv & (q_clean_block >= clean_block)
    noisy_to_clean = (~q_is_clean) & is_clean_kv & (q_noisy_block > clean_block)
    if bidirectional_prefix:
        noisy_to_prefix = (~q_is_clean) & is_prefix_kv & (q_noisy_block == prefix_block)
    else:
        noisy_to_prefix = (
            (~q_is_clean)
            & is_prefix_kv
            & (q_noisy_block == prefix_block)
            & (q_noisy_pos > prefix_pos)
        )
    noisy_to_noisy = (
        (~q_is_clean)
        & is_noisy_kv
        & (q_noisy_block == noisy_block)
        & (q_noisy_pos >= noisy_pos)
    )
    return clean_query_mask | noisy_to_clean | noisy_to_prefix | noisy_to_noisy


def make_decoder_causal_clean_stream_allowed_mask(
    seq_len: int,
    block_size: int,
    *,
    clean_seq_len: int | None = None,
    noisy_position_offset: int = 0,
    bidirectional_prefix: bool = False,
    device=None,
) -> torch.Tensor:
    """Return decoder mask for Q=[clean|noisy], KV=[prefix|clean|noisy].

    This is the no-compression APCS layout with token-causal clean-stream
    attention for the auxiliary clean next-token objective.
    """
    if clean_seq_len is None:
        clean_seq_len = seq_len
    _validate_clean_stream_mask_args(
        seq_len,
        block_size,
        1,
        clean_seq_len,
        noisy_position_offset,
    )

    clean_len = clean_seq_len
    q_idx = torch.arange(clean_len + seq_len, device=device).unsqueeze(1)
    kv_idx = torch.arange(seq_len + clean_len + seq_len, device=device).unsqueeze(0)
    clean_kv_start = seq_len
    noisy_kv_start = seq_len + clean_len

    q_is_clean = q_idx < clean_len
    q_clean_pos = q_idx
    q_noisy_pos = q_idx - clean_len + noisy_position_offset
    q_noisy_block = q_noisy_pos // block_size

    is_prefix_kv = kv_idx < seq_len
    is_clean_kv = (kv_idx >= clean_kv_start) & (kv_idx < noisy_kv_start)
    is_noisy_kv = kv_idx >= noisy_kv_start

    prefix_pos = kv_idx + noisy_position_offset
    clean_pos = kv_idx - clean_kv_start
    noisy_pos = kv_idx - noisy_kv_start + noisy_position_offset
    prefix_block = prefix_pos // block_size
    clean_block = clean_pos // block_size
    noisy_block = noisy_pos // block_size

    clean_query_mask = q_is_clean & is_clean_kv & (q_clean_pos >= clean_pos)
    noisy_to_clean = (~q_is_clean) & is_clean_kv & (q_noisy_block > clean_block)
    if bidirectional_prefix:
        noisy_to_prefix = (~q_is_clean) & is_prefix_kv & (q_noisy_block == prefix_block)
    else:
        noisy_to_prefix = (
            (~q_is_clean)
            & is_prefix_kv
            & (q_noisy_block == prefix_block)
            & (q_noisy_pos > prefix_pos)
        )
    noisy_to_noisy = (
        (~q_is_clean)
        & is_noisy_kv
        & (q_noisy_block == noisy_block)
        & (q_noisy_pos >= noisy_pos)
    )
    return clean_query_mask | noisy_to_clean | noisy_to_prefix | noisy_to_noisy


def allowed_to_megatron_mask(allowed_mask: torch.Tensor) -> torch.Tensor:
    """Convert True-attend masks to Megatron's boolean True-masked convention."""
    return (~allowed_mask).unsqueeze(0).unsqueeze(0).contiguous()


def _make_flex_attention_mask(mask_mod, q_len: int, kv_len: int, batch_size: int, device) -> FlexAttentionMask:
    try:
        from torch.nn.attention.flex_attention import create_block_mask
    except ImportError as exc:
        raise ImportError(
            "E2D2 FlexAttention backend requires torch.nn.attention.flex_attention."
        ) from exc

    block_mask = create_block_mask(mask_mod, batch_size, None, q_len, kv_len, device=device)
    return FlexAttentionMask(
        block_mask=block_mask,
        q_len=q_len,
        kv_len=kv_len,
        batch_size=batch_size,
    )


def make_encoder_attention_mask(seq_len: int, block_size: int, device=None) -> torch.Tensor:
    return allowed_to_megatron_mask(make_encoder_allowed_mask(seq_len, block_size, device=device))


def make_causal_clean_encoder_attention_mask(
    seq_len: int,
    block_size: int,
    device=None,
) -> torch.Tensor:
    return allowed_to_megatron_mask(
        make_causal_clean_encoder_allowed_mask(seq_len, block_size, device=device)
    )


def make_compressed_encoder_attention_mask(
    seq_len: int,
    block_size: int,
    compression_rate: int,
    device=None,
) -> torch.Tensor:
    return allowed_to_megatron_mask(
        make_compressed_encoder_allowed_mask(
            seq_len,
            block_size,
            compression_rate,
            device=device,
        )
    )


def make_decoder_attention_mask(seq_len: int, block_size: int, device=None) -> torch.Tensor:
    return allowed_to_megatron_mask(make_decoder_allowed_mask(seq_len, block_size, device=device))


def make_decoder_prefix_attention_mask(seq_len: int, block_size: int, device=None) -> torch.Tensor:
    return allowed_to_megatron_mask(make_decoder_prefix_allowed_mask(seq_len, block_size, device=device))


def make_decoder_full_prefix_attention_mask(seq_len: int, block_size: int, device=None) -> torch.Tensor:
    return allowed_to_megatron_mask(
        make_decoder_full_prefix_allowed_mask(seq_len, block_size, device=device)
    )


def make_decoder_prefix_bidirectional_attention_mask(
    seq_len: int, block_size: int, device=None
) -> torch.Tensor:
    return allowed_to_megatron_mask(
        make_decoder_prefix_bidirectional_allowed_mask(seq_len, block_size, device=device)
    )


def make_decoder_full_prefix_bidirectional_attention_mask(
    seq_len: int, block_size: int, device=None
) -> torch.Tensor:
    return allowed_to_megatron_mask(
        make_decoder_full_prefix_bidirectional_allowed_mask(seq_len, block_size, device=device)
    )


def make_decoder_prefix_clean_latent_attention_mask(
    seq_len: int,
    block_size: int,
    compression_rate: int,
    device=None,
) -> torch.Tensor:
    return allowed_to_megatron_mask(
        make_decoder_prefix_clean_latent_allowed_mask(
            seq_len,
            block_size,
            compression_rate,
            device=device,
        )
    )


def make_decoder_full_latents_attention_mask(
    seq_len: int,
    block_size: int,
    compression_rate: int,
    device=None,
) -> torch.Tensor:
    return allowed_to_megatron_mask(
        make_decoder_full_latents_allowed_mask(
            seq_len,
            block_size,
            compression_rate,
            device=device,
        )
    )


def make_decoder_tf_full_cross_attention_mask(
    seq_len: int,
    block_size: int,
    compression_rate: int,
    device=None,
) -> torch.Tensor:
    return allowed_to_megatron_mask(
        make_decoder_tf_full_cross_allowed_mask(
            seq_len,
            block_size,
            compression_rate,
            device=device,
        )
    )


def make_decoder_prefix_clean_latent_bidirectional_attention_mask(
    seq_len: int,
    block_size: int,
    compression_rate: int,
    device=None,
) -> torch.Tensor:
    return allowed_to_megatron_mask(
        make_decoder_prefix_clean_latent_bidirectional_allowed_mask(
            seq_len,
            block_size,
            compression_rate,
            device=device,
        )
    )


def make_decoder_full_latents_bidirectional_attention_mask(
    seq_len: int,
    block_size: int,
    compression_rate: int,
    device=None,
) -> torch.Tensor:
    return allowed_to_megatron_mask(
        make_decoder_full_latents_allowed_mask(
            seq_len,
            block_size,
            compression_rate,
            bidirectional_prefix=True,
            device=device,
        )
    )


def make_decoder_clean_stream_attention_mask(
    seq_len: int,
    block_size: int,
    compression_rate: int,
    *,
    clean_seq_len: int | None = None,
    noisy_position_offset: int = 0,
    device=None,
) -> torch.Tensor:
    return allowed_to_megatron_mask(
        make_decoder_clean_stream_allowed_mask(
            seq_len,
            block_size,
            compression_rate,
            clean_seq_len=clean_seq_len,
            noisy_position_offset=noisy_position_offset,
            device=device,
        )
    )


def make_decoder_causal_clean_stream_attention_mask(
    seq_len: int,
    block_size: int,
    *,
    clean_seq_len: int | None = None,
    noisy_position_offset: int = 0,
    device=None,
) -> torch.Tensor:
    return allowed_to_megatron_mask(
        make_decoder_causal_clean_stream_allowed_mask(
            seq_len,
            block_size,
            clean_seq_len=clean_seq_len,
            noisy_position_offset=noisy_position_offset,
            device=device,
        )
    )


def make_decoder_causal_clean_stream_bidirectional_attention_mask(
    seq_len: int,
    block_size: int,
    *,
    clean_seq_len: int | None = None,
    noisy_position_offset: int = 0,
    device=None,
) -> torch.Tensor:
    return allowed_to_megatron_mask(
        make_decoder_causal_clean_stream_allowed_mask(
            seq_len,
            block_size,
            clean_seq_len=clean_seq_len,
            noisy_position_offset=noisy_position_offset,
            bidirectional_prefix=True,
            device=device,
        )
    )


def make_decoder_clean_stream_bidirectional_attention_mask(
    seq_len: int,
    block_size: int,
    compression_rate: int,
    *,
    clean_seq_len: int | None = None,
    noisy_position_offset: int = 0,
    device=None,
) -> torch.Tensor:
    return allowed_to_megatron_mask(
        make_decoder_clean_stream_allowed_mask(
            seq_len,
            block_size,
            compression_rate,
            clean_seq_len=clean_seq_len,
            noisy_position_offset=noisy_position_offset,
            bidirectional_prefix=True,
            device=device,
        )
    )


def make_encoder_flex_attention_mask(
    seq_len: int,
    block_size: int,
    batch_size: int,
    device=None,
) -> FlexAttentionMask:
    def mask_mod(batch, head, q_idx, kv_idx):
        del batch, head
        q_is_noisy = q_idx >= seq_len
        k_is_noisy = kv_idx >= seq_len
        q_pos = torch.where(q_is_noisy, q_idx - seq_len, q_idx)
        k_pos = torch.where(k_is_noisy, kv_idx - seq_len, kv_idx)
        q_block = q_pos // block_size
        k_block = k_pos // block_size
        clean_to_clean = (~q_is_noisy) & (~k_is_noisy) & (q_block >= k_block)
        noisy_to_clean = q_is_noisy & (~k_is_noisy) & (q_block > k_block)
        noisy_to_noisy = q_is_noisy & k_is_noisy & (q_block == k_block)
        return clean_to_clean | noisy_to_clean | noisy_to_noisy

    return _make_flex_attention_mask(mask_mod, 2 * seq_len, 2 * seq_len, batch_size, device)


def make_causal_clean_encoder_flex_attention_mask(
    seq_len: int,
    block_size: int,
    batch_size: int,
    device=None,
) -> FlexAttentionMask:
    if seq_len % block_size != 0:
        raise ValueError(f"seq_len={seq_len} must be divisible by block_size={block_size}")

    def mask_mod(batch, head, q_idx, kv_idx):
        del batch, head
        q_is_noisy = q_idx >= seq_len
        k_is_noisy = kv_idx >= seq_len
        q_pos = torch.where(q_is_noisy, q_idx - seq_len, q_idx)
        k_pos = torch.where(k_is_noisy, kv_idx - seq_len, kv_idx)
        q_block = q_pos // block_size
        k_block = k_pos // block_size
        clean_to_clean = (~q_is_noisy) & (~k_is_noisy) & (q_pos >= k_pos)
        noisy_to_clean = q_is_noisy & (~k_is_noisy) & (q_block > k_block)
        noisy_to_noisy = q_is_noisy & k_is_noisy & (q_block == k_block)
        return clean_to_clean | noisy_to_clean | noisy_to_noisy

    return _make_flex_attention_mask(mask_mod, 2 * seq_len, 2 * seq_len, batch_size, device)


def make_compressed_encoder_flex_attention_mask(
    seq_len: int,
    block_size: int,
    compression_rate: int,
    batch_size: int,
    device=None,
) -> FlexAttentionMask:
    if compression_rate <= 0:
        raise ValueError("compression_rate must be positive")
    if seq_len % block_size != 0:
        raise ValueError(f"seq_len={seq_len} must be divisible by block_size={block_size}")
    if seq_len % compression_rate != 0:
        raise ValueError(f"seq_len={seq_len} must be divisible by compression_rate={compression_rate}")
    if block_size % compression_rate != 0:
        raise ValueError(
            f"block_size={block_size} must be divisible by compression_rate={compression_rate}"
        )

    clean_len = seq_len // compression_rate
    total_len = clean_len + seq_len

    def mask_mod(batch, head, q_idx, kv_idx):
        del batch, head
        q_is_noisy = q_idx >= clean_len
        k_is_noisy = kv_idx >= clean_len
        q_clean_pos = q_idx * compression_rate
        k_clean_pos = kv_idx * compression_rate
        q_noisy_pos = q_idx - clean_len
        k_noisy_pos = kv_idx - clean_len
        q_pos = torch.where(q_is_noisy, q_noisy_pos, q_clean_pos)
        k_pos = torch.where(k_is_noisy, k_noisy_pos, k_clean_pos)
        q_block = q_pos // block_size
        k_block = k_pos // block_size
        clean_to_clean = (~q_is_noisy) & (~k_is_noisy) & (q_block >= k_block)
        noisy_to_clean = q_is_noisy & (~k_is_noisy) & (q_block > k_block)
        noisy_to_noisy = q_is_noisy & k_is_noisy & (q_block == k_block)
        return clean_to_clean | noisy_to_clean | noisy_to_noisy

    return _make_flex_attention_mask(mask_mod, total_len, total_len, batch_size, device)


def make_decoder_flex_attention_mask(
    seq_len: int,
    block_size: int,
    batch_size: int,
    device=None,
) -> FlexAttentionMask:
    def mask_mod(batch, head, q_idx, kv_idx):
        del batch, head
        is_dec_kv = kv_idx >= seq_len
        q_block = q_idx // block_size
        kv_pos = torch.where(is_dec_kv, kv_idx - seq_len, kv_idx)
        kv_block = kv_pos // block_size
        cross_mask = (~is_dec_kv) & (q_block == kv_block)
        self_mask = is_dec_kv & (q_block == kv_block) & (q_idx >= kv_pos)
        return cross_mask | self_mask

    return _make_flex_attention_mask(mask_mod, seq_len, 2 * seq_len, batch_size, device)


def make_decoder_prefix_flex_attention_mask(
    seq_len: int,
    block_size: int,
    batch_size: int,
    device=None,
) -> FlexAttentionMask:
    def mask_mod(batch, head, q_idx, kv_idx):
        del batch, head
        is_dec_kv = kv_idx >= seq_len
        q_block = q_idx // block_size
        kv_pos = torch.where(is_dec_kv, kv_idx - seq_len, kv_idx)
        kv_block = kv_pos // block_size
        prefix_mask = (~is_dec_kv) & (q_block == kv_block) & (q_idx > kv_pos)
        self_mask = is_dec_kv & (q_block == kv_block) & (q_idx >= kv_pos)
        return prefix_mask | self_mask

    return _make_flex_attention_mask(mask_mod, seq_len, 2 * seq_len, batch_size, device)


def make_decoder_full_prefix_flex_attention_mask(
    seq_len: int,
    block_size: int,
    batch_size: int,
    device=None,
) -> FlexAttentionMask:
    def mask_mod(batch, head, q_idx, kv_idx):
        del batch, head
        is_dec_kv = kv_idx >= seq_len
        q_block = q_idx // block_size
        kv_pos = torch.where(is_dec_kv, kv_idx - seq_len, kv_idx)
        kv_block = kv_pos // block_size
        prefix_mask = (~is_dec_kv) & (q_idx > kv_pos)
        self_mask = is_dec_kv & (q_block == kv_block) & (q_idx >= kv_pos)
        return prefix_mask | self_mask

    return _make_flex_attention_mask(mask_mod, seq_len, 2 * seq_len, batch_size, device)


def make_decoder_prefix_bidirectional_flex_attention_mask(
    seq_len: int,
    block_size: int,
    batch_size: int,
    device=None,
) -> FlexAttentionMask:
    def mask_mod(batch, head, q_idx, kv_idx):
        del batch, head
        is_dec_kv = kv_idx >= seq_len
        q_block = q_idx // block_size
        kv_pos = torch.where(is_dec_kv, kv_idx - seq_len, kv_idx)
        kv_block = kv_pos // block_size
        prefix_mask = (~is_dec_kv) & (q_block == kv_block)
        self_mask = is_dec_kv & (q_block == kv_block) & (q_idx >= kv_pos)
        return prefix_mask | self_mask

    return _make_flex_attention_mask(mask_mod, seq_len, 2 * seq_len, batch_size, device)


def make_decoder_full_prefix_bidirectional_flex_attention_mask(
    seq_len: int,
    block_size: int,
    batch_size: int,
    device=None,
) -> FlexAttentionMask:
    def mask_mod(batch, head, q_idx, kv_idx):
        del batch, head
        is_dec_kv = kv_idx >= seq_len
        q_block = q_idx // block_size
        kv_pos = torch.where(is_dec_kv, kv_idx - seq_len, kv_idx)
        kv_block = kv_pos // block_size
        prefix_mask = ~is_dec_kv
        self_mask = is_dec_kv & (q_block == kv_block) & (q_idx >= kv_pos)
        return prefix_mask | self_mask

    return _make_flex_attention_mask(mask_mod, seq_len, 2 * seq_len, batch_size, device)


def make_decoder_prefix_clean_latent_flex_attention_mask(
    seq_len: int,
    block_size: int,
    compression_rate: int,
    batch_size: int,
    device=None,
) -> FlexAttentionMask:
    if compression_rate <= 0:
        raise ValueError("compression_rate must be positive")
    if seq_len % block_size != 0:
        raise ValueError(f"seq_len={seq_len} must be divisible by block_size={block_size}")
    if seq_len % compression_rate != 0:
        raise ValueError(f"seq_len={seq_len} must be divisible by compression_rate={compression_rate}")
    if block_size % compression_rate != 0:
        raise ValueError(
            f"block_size={block_size} must be divisible by compression_rate={compression_rate}"
        )

    clean_len = seq_len // compression_rate

    def mask_mod(batch, head, q_idx, kv_idx):
        del batch, head
        is_clean_kv = kv_idx < clean_len
        is_prefix_kv = (kv_idx >= clean_len) & (kv_idx < clean_len + seq_len)
        is_dec_kv = kv_idx >= clean_len + seq_len
        q_block = q_idx // block_size
        clean_block = (kv_idx * compression_rate) // block_size
        prefix_pos = kv_idx - clean_len
        dec_pos = kv_idx - clean_len - seq_len
        prefix_block = prefix_pos // block_size
        dec_block = dec_pos // block_size
        clean_mask = is_clean_kv & (q_block > clean_block)
        prefix_mask = is_prefix_kv & (q_block == prefix_block) & (q_idx > prefix_pos)
        self_mask = is_dec_kv & (q_block == dec_block) & (q_idx >= dec_pos)
        return clean_mask | prefix_mask | self_mask

    return _make_flex_attention_mask(
        mask_mod,
        seq_len,
        clean_len + 2 * seq_len,
        batch_size,
        device,
    )


def make_decoder_full_latents_flex_attention_mask(
    seq_len: int,
    block_size: int,
    compression_rate: int,
    batch_size: int,
    *,
    bidirectional_prefix: bool = False,
    device=None,
) -> FlexAttentionMask:
    if compression_rate <= 0:
        raise ValueError("compression_rate must be positive")
    if seq_len % block_size != 0:
        raise ValueError(f"seq_len={seq_len} must be divisible by block_size={block_size}")
    if seq_len % compression_rate != 0:
        raise ValueError(f"seq_len={seq_len} must be divisible by compression_rate={compression_rate}")
    if block_size % compression_rate != 0:
        raise ValueError(
            f"block_size={block_size} must be divisible by compression_rate={compression_rate}"
        )

    clean_len = seq_len // compression_rate
    noisy_kv_start = clean_len
    prefix_kv_start = clean_len + seq_len
    dec_kv_start = clean_len + 2 * seq_len

    def mask_mod(batch, head, q_idx, kv_idx):
        del batch, head
        is_clean_kv = kv_idx < clean_len
        is_noisy_kv = (kv_idx >= noisy_kv_start) & (kv_idx < prefix_kv_start)
        is_prefix_kv = (kv_idx >= prefix_kv_start) & (kv_idx < dec_kv_start)
        is_dec_kv = kv_idx >= dec_kv_start

        q_block = q_idx // block_size
        clean_block = (kv_idx * compression_rate) // block_size
        noisy_pos = kv_idx - noisy_kv_start
        prefix_pos = kv_idx - prefix_kv_start
        dec_pos = kv_idx - dec_kv_start
        noisy_block = noisy_pos // block_size
        prefix_block = prefix_pos // block_size
        dec_block = dec_pos // block_size

        clean_mask = is_clean_kv & (q_block > clean_block)
        noisy_mask = is_noisy_kv & (q_block == noisy_block)
        if bidirectional_prefix:
            prefix_mask = is_prefix_kv & (q_block == prefix_block)
        else:
            prefix_mask = is_prefix_kv & (q_block == prefix_block) & (q_idx > prefix_pos)
        self_mask = is_dec_kv & (q_block == dec_block) & (q_idx >= dec_pos)
        return clean_mask | noisy_mask | prefix_mask | self_mask

    return _make_flex_attention_mask(
        mask_mod,
        seq_len,
        clean_len + 3 * seq_len,
        batch_size,
        device,
    )


def make_decoder_tf_full_cross_flex_attention_mask(
    seq_len: int,
    block_size: int,
    compression_rate: int,
    batch_size: int,
    device=None,
) -> FlexAttentionMask:
    if compression_rate <= 0:
        raise ValueError("compression_rate must be positive")
    if seq_len % block_size != 0:
        raise ValueError(f"seq_len={seq_len} must be divisible by block_size={block_size}")
    if seq_len % compression_rate != 0:
        raise ValueError(f"seq_len={seq_len} must be divisible by compression_rate={compression_rate}")
    if block_size % compression_rate != 0:
        raise ValueError(
            f"block_size={block_size} must be divisible by compression_rate={compression_rate}"
        )

    clean_len = seq_len // compression_rate

    def mask_mod(batch, head, q_idx, kv_idx):
        del batch, head
        is_clean_kv = kv_idx < clean_len
        is_noisy_kv = (kv_idx >= clean_len) & (kv_idx < clean_len + seq_len)
        is_dec_kv = kv_idx >= clean_len + seq_len
        q_block = q_idx // block_size
        clean_block = (kv_idx * compression_rate) // block_size
        noisy_pos = kv_idx - clean_len
        dec_pos = kv_idx - clean_len - seq_len
        noisy_block = noisy_pos // block_size
        dec_block = dec_pos // block_size
        clean_mask = is_clean_kv & (q_block > clean_block)
        noisy_cross_mask = is_noisy_kv & (q_block == noisy_block)
        self_mask = is_dec_kv & (q_block == dec_block) & (q_idx >= dec_pos)
        return clean_mask | noisy_cross_mask | self_mask

    return _make_flex_attention_mask(
        mask_mod,
        seq_len,
        clean_len + 2 * seq_len,
        batch_size,
        device,
    )


def make_decoder_prefix_clean_latent_bidirectional_flex_attention_mask(
    seq_len: int,
    block_size: int,
    compression_rate: int,
    batch_size: int,
    device=None,
) -> FlexAttentionMask:
    if compression_rate <= 0:
        raise ValueError("compression_rate must be positive")
    if seq_len % block_size != 0:
        raise ValueError(f"seq_len={seq_len} must be divisible by block_size={block_size}")
    if seq_len % compression_rate != 0:
        raise ValueError(f"seq_len={seq_len} must be divisible by compression_rate={compression_rate}")
    if block_size % compression_rate != 0:
        raise ValueError(
            f"block_size={block_size} must be divisible by compression_rate={compression_rate}"
        )

    clean_len = seq_len // compression_rate

    def mask_mod(batch, head, q_idx, kv_idx):
        del batch, head
        is_clean_kv = kv_idx < clean_len
        is_prefix_kv = (kv_idx >= clean_len) & (kv_idx < clean_len + seq_len)
        is_dec_kv = kv_idx >= clean_len + seq_len
        q_block = q_idx // block_size
        clean_block = (kv_idx * compression_rate) // block_size
        prefix_pos = kv_idx - clean_len
        dec_pos = kv_idx - clean_len - seq_len
        prefix_block = prefix_pos // block_size
        dec_block = dec_pos // block_size
        clean_mask = is_clean_kv & (q_block > clean_block)
        prefix_mask = is_prefix_kv & (q_block == prefix_block)
        self_mask = is_dec_kv & (q_block == dec_block) & (q_idx >= dec_pos)
        return clean_mask | prefix_mask | self_mask

    return _make_flex_attention_mask(
        mask_mod,
        seq_len,
        clean_len + 2 * seq_len,
        batch_size,
        device,
    )


def make_decoder_full_latents_bidirectional_flex_attention_mask(
    seq_len: int,
    block_size: int,
    compression_rate: int,
    batch_size: int,
    device=None,
) -> FlexAttentionMask:
    return make_decoder_full_latents_flex_attention_mask(
        seq_len,
        block_size,
        compression_rate,
        batch_size,
        bidirectional_prefix=True,
        device=device,
    )


def make_decoder_clean_stream_flex_attention_mask(
    seq_len: int,
    block_size: int,
    compression_rate: int,
    batch_size: int,
    *,
    clean_seq_len: int | None = None,
    noisy_position_offset: int = 0,
    bidirectional_prefix: bool = False,
    device=None,
) -> FlexAttentionMask:
    if clean_seq_len is None:
        clean_seq_len = seq_len
    _validate_clean_stream_mask_args(
        seq_len,
        block_size,
        compression_rate,
        clean_seq_len,
        noisy_position_offset,
    )
    clean_len = clean_seq_len // compression_rate
    clean_kv_start = seq_len
    noisy_kv_start = seq_len + clean_len

    def mask_mod(batch, head, q_idx, kv_idx):
        del batch, head
        q_is_clean = q_idx < clean_len
        q_clean_pos = q_idx * compression_rate
        q_noisy_pos = q_idx - clean_len + noisy_position_offset
        q_clean_block = q_clean_pos // block_size
        q_noisy_block = q_noisy_pos // block_size

        is_prefix_kv = kv_idx < seq_len
        is_clean_kv = (kv_idx >= clean_kv_start) & (kv_idx < noisy_kv_start)
        is_noisy_kv = kv_idx >= noisy_kv_start

        prefix_pos = kv_idx + noisy_position_offset
        clean_pos = (kv_idx - clean_kv_start) * compression_rate
        noisy_pos = kv_idx - noisy_kv_start + noisy_position_offset
        prefix_block = prefix_pos // block_size
        clean_block = clean_pos // block_size
        noisy_block = noisy_pos // block_size

        clean_query_mask = q_is_clean & is_clean_kv & (q_clean_block >= clean_block)
        noisy_to_clean = (~q_is_clean) & is_clean_kv & (q_noisy_block > clean_block)
        if bidirectional_prefix:
            noisy_to_prefix = (~q_is_clean) & is_prefix_kv & (q_noisy_block == prefix_block)
        else:
            noisy_to_prefix = (
                (~q_is_clean)
                & is_prefix_kv
                & (q_noisy_block == prefix_block)
                & (q_noisy_pos > prefix_pos)
            )
        noisy_to_noisy = (
            (~q_is_clean)
            & is_noisy_kv
            & (q_noisy_block == noisy_block)
            & (q_noisy_pos >= noisy_pos)
        )
        return clean_query_mask | noisy_to_clean | noisy_to_prefix | noisy_to_noisy

    return _make_flex_attention_mask(
        mask_mod,
        clean_len + seq_len,
        seq_len + clean_len + seq_len,
        batch_size,
        device,
    )


def make_decoder_causal_clean_stream_flex_attention_mask(
    seq_len: int,
    block_size: int,
    batch_size: int,
    *,
    clean_seq_len: int | None = None,
    noisy_position_offset: int = 0,
    bidirectional_prefix: bool = False,
    device=None,
) -> FlexAttentionMask:
    if clean_seq_len is None:
        clean_seq_len = seq_len
    _validate_clean_stream_mask_args(
        seq_len,
        block_size,
        1,
        clean_seq_len,
        noisy_position_offset,
    )
    clean_len = clean_seq_len
    clean_kv_start = seq_len
    noisy_kv_start = seq_len + clean_len

    def mask_mod(batch, head, q_idx, kv_idx):
        del batch, head
        q_is_clean = q_idx < clean_len
        q_clean_pos = q_idx
        q_noisy_pos = q_idx - clean_len + noisy_position_offset
        q_noisy_block = q_noisy_pos // block_size

        is_prefix_kv = kv_idx < seq_len
        is_clean_kv = (kv_idx >= clean_kv_start) & (kv_idx < noisy_kv_start)
        is_noisy_kv = kv_idx >= noisy_kv_start

        prefix_pos = kv_idx + noisy_position_offset
        clean_pos = kv_idx - clean_kv_start
        noisy_pos = kv_idx - noisy_kv_start + noisy_position_offset
        prefix_block = prefix_pos // block_size
        clean_block = clean_pos // block_size
        noisy_block = noisy_pos // block_size

        clean_query_mask = q_is_clean & is_clean_kv & (q_clean_pos >= clean_pos)
        noisy_to_clean = (~q_is_clean) & is_clean_kv & (q_noisy_block > clean_block)
        if bidirectional_prefix:
            noisy_to_prefix = (~q_is_clean) & is_prefix_kv & (q_noisy_block == prefix_block)
        else:
            noisy_to_prefix = (
                (~q_is_clean)
                & is_prefix_kv
                & (q_noisy_block == prefix_block)
                & (q_noisy_pos > prefix_pos)
            )
        noisy_to_noisy = (
            (~q_is_clean)
            & is_noisy_kv
            & (q_noisy_block == noisy_block)
            & (q_noisy_pos >= noisy_pos)
        )
        return clean_query_mask | noisy_to_clean | noisy_to_prefix | noisy_to_noisy

    return _make_flex_attention_mask(
        mask_mod,
        clean_len + seq_len,
        seq_len + clean_len + seq_len,
        batch_size,
        device,
    )


def make_decoder_causal_clean_stream_bidirectional_flex_attention_mask(
    seq_len: int,
    block_size: int,
    batch_size: int,
    *,
    clean_seq_len: int | None = None,
    noisy_position_offset: int = 0,
    device=None,
) -> FlexAttentionMask:
    return make_decoder_causal_clean_stream_flex_attention_mask(
        seq_len,
        block_size,
        batch_size,
        clean_seq_len=clean_seq_len,
        noisy_position_offset=noisy_position_offset,
        bidirectional_prefix=True,
        device=device,
    )


def make_decoder_clean_stream_bidirectional_flex_attention_mask(
    seq_len: int,
    block_size: int,
    compression_rate: int,
    batch_size: int,
    *,
    clean_seq_len: int | None = None,
    noisy_position_offset: int = 0,
    device=None,
) -> FlexAttentionMask:
    return make_decoder_clean_stream_flex_attention_mask(
        seq_len,
        block_size,
        compression_rate,
        batch_size,
        clean_seq_len=clean_seq_len,
        noisy_position_offset=noisy_position_offset,
        bidirectional_prefix=True,
        device=device,
    )


def _tensor_ranges(ranges: list[tuple[int, int]], device) -> torch.Tensor:
    return torch.tensor(ranges, dtype=torch.int32, device=device)


def _magi_mask(
    q_ranges: list[tuple[int, int]],
    k_ranges: list[tuple[int, int]],
    attn_types: list[int],
    *,
    max_seqlen_q: int,
    q_len: int,
    kv_len: int,
    batch_size: int,
    device,
) -> MagiAttentionMask:
    return MagiAttentionMask(
        q_ranges=_tensor_ranges(q_ranges, device=device),
        k_ranges=_tensor_ranges(k_ranges, device=device),
        attn_type_map=torch.tensor(attn_types, dtype=torch.int32, device=device),
        max_seqlen_q=max_seqlen_q,
        q_len=q_len,
        kv_len=kv_len,
        batch_size=batch_size,
    )


def make_encoder_magi_attention_mask(
    seq_len: int, block_size: int, batch_size: int, device=None
) -> MagiAttentionMask:
    """Return Magi ranges for encoder self-attention over [clean | noisy]."""
    if seq_len % block_size != 0:
        raise ValueError(f"seq_len={seq_len} must be divisible by block_size={block_size}")

    q_ranges: list[tuple[int, int]] = []
    k_ranges: list[tuple[int, int]] = []
    attn_types: list[int] = []
    num_blocks = seq_len // block_size
    fused_len = 2 * seq_len

    for batch_idx in range(batch_size):
        offset = batch_idx * fused_len
        for block_idx in range(num_blocks):
            clean_q_start = offset + block_idx * block_size
            clean_q_end = clean_q_start + block_size
            q_ranges.append((clean_q_start, clean_q_end))
            k_ranges.append((offset, offset + (block_idx + 1) * block_size))
            attn_types.append(MAGI_ATTN_FULL)

            noisy_q_start = offset + seq_len + block_idx * block_size
            noisy_q_end = noisy_q_start + block_size
            if block_idx > 0:
                q_ranges.append((noisy_q_start, noisy_q_end))
                k_ranges.append((offset, offset + block_idx * block_size))
                attn_types.append(MAGI_ATTN_FULL)

            q_ranges.append((noisy_q_start, noisy_q_end))
            k_ranges.append((offset + seq_len + block_idx * block_size, noisy_q_end))
            attn_types.append(MAGI_ATTN_FULL)

    return _magi_mask(
        q_ranges,
        k_ranges,
        attn_types,
        max_seqlen_q=block_size,
        q_len=fused_len,
        kv_len=fused_len,
        batch_size=batch_size,
        device=device,
    )


def make_causal_clean_encoder_magi_attention_mask(
    seq_len: int,
    block_size: int,
    batch_size: int,
    device=None,
) -> MagiAttentionMask:
    """Return Magi ranges for [clean | noisy] with token-causal clean attention."""
    if seq_len % block_size != 0:
        raise ValueError(f"seq_len={seq_len} must be divisible by block_size={block_size}")

    q_ranges: list[tuple[int, int]] = []
    k_ranges: list[tuple[int, int]] = []
    attn_types: list[int] = []
    num_blocks = seq_len // block_size
    fused_len = 2 * seq_len

    for batch_idx in range(batch_size):
        offset = batch_idx * fused_len
        noisy_offset = offset + seq_len
        for block_idx in range(num_blocks):
            clean_q_start = offset + block_idx * block_size
            clean_q_end = clean_q_start + block_size
            if block_idx > 0:
                q_ranges.append((clean_q_start, clean_q_end))
                k_ranges.append((offset, clean_q_start))
                attn_types.append(MAGI_ATTN_FULL)

            q_ranges.append((clean_q_start, clean_q_end))
            k_ranges.append((clean_q_start, clean_q_end))
            attn_types.append(MAGI_ATTN_CAUSAL)

            noisy_q_start = noisy_offset + block_idx * block_size
            noisy_q_end = noisy_q_start + block_size
            if block_idx > 0:
                q_ranges.append((noisy_q_start, noisy_q_end))
                k_ranges.append((offset, offset + block_idx * block_size))
                attn_types.append(MAGI_ATTN_FULL)

            q_ranges.append((noisy_q_start, noisy_q_end))
            k_ranges.append((noisy_offset + block_idx * block_size, noisy_q_end))
            attn_types.append(MAGI_ATTN_FULL)

    return _magi_mask(
        q_ranges,
        k_ranges,
        attn_types,
        max_seqlen_q=block_size,
        q_len=fused_len,
        kv_len=fused_len,
        batch_size=batch_size,
        device=device,
    )


def make_compressed_encoder_magi_attention_mask(
    seq_len: int,
    block_size: int,
    compression_rate: int,
    batch_size: int,
    device=None,
) -> MagiAttentionMask:
    """Return Magi ranges for encoder self-attention over [compressed_clean | noisy]."""
    if seq_len % block_size != 0:
        raise ValueError(f"seq_len={seq_len} must be divisible by block_size={block_size}")
    if compression_rate <= 0:
        raise ValueError("compression_rate must be positive")
    if seq_len % compression_rate != 0:
        raise ValueError(f"seq_len={seq_len} must be divisible by compression_rate={compression_rate}")
    if block_size % compression_rate != 0:
        raise ValueError(
            f"block_size={block_size} must be divisible by compression_rate={compression_rate}"
        )

    clean_len = seq_len // compression_rate
    compressed_block_size = block_size // compression_rate
    fused_len = clean_len + seq_len
    num_blocks = seq_len // block_size

    q_ranges: list[tuple[int, int]] = []
    k_ranges: list[tuple[int, int]] = []
    attn_types: list[int] = []

    for batch_idx in range(batch_size):
        offset = batch_idx * fused_len
        noisy_offset = offset + clean_len
        for block_idx in range(num_blocks):
            clean_q_start = offset + block_idx * compressed_block_size
            clean_q_end = clean_q_start + compressed_block_size
            q_ranges.append((clean_q_start, clean_q_end))
            k_ranges.append((offset, offset + (block_idx + 1) * compressed_block_size))
            attn_types.append(MAGI_ATTN_FULL)

            noisy_q_start = noisy_offset + block_idx * block_size
            noisy_q_end = noisy_q_start + block_size
            if block_idx > 0:
                q_ranges.append((noisy_q_start, noisy_q_end))
                k_ranges.append((offset, offset + block_idx * compressed_block_size))
                attn_types.append(MAGI_ATTN_FULL)

            q_ranges.append((noisy_q_start, noisy_q_end))
            k_ranges.append((noisy_offset + block_idx * block_size, noisy_q_end))
            attn_types.append(MAGI_ATTN_FULL)

    return _magi_mask(
        q_ranges,
        k_ranges,
        attn_types,
        max_seqlen_q=block_size,
        q_len=fused_len,
        kv_len=fused_len,
        batch_size=batch_size,
        device=device,
    )


def make_decoder_magi_attention_mask(
    seq_len: int, block_size: int, batch_size: int, device=None
) -> MagiAttentionMask:
    """Return Magi ranges for decoder attention over fused [encoder | decoder] keys."""
    if seq_len % block_size != 0:
        raise ValueError(f"seq_len={seq_len} must be divisible by block_size={block_size}")

    q_ranges: list[tuple[int, int]] = []
    k_ranges: list[tuple[int, int]] = []
    attn_types: list[int] = []
    num_blocks = seq_len // block_size
    fused_kv_len = 2 * seq_len

    for batch_idx in range(batch_size):
        q_offset = batch_idx * seq_len
        kv_offset = batch_idx * fused_kv_len
        for block_idx in range(num_blocks):
            q_start = q_offset + block_idx * block_size
            q_end = q_start + block_size

            q_ranges.append((q_start, q_end))
            k_ranges.append((kv_offset + block_idx * block_size, kv_offset + (block_idx + 1) * block_size))
            attn_types.append(MAGI_ATTN_FULL)

            q_ranges.append((q_start, q_end))
            k_ranges.append(
                (
                    kv_offset + seq_len + block_idx * block_size,
                    kv_offset + seq_len + (block_idx + 1) * block_size,
                )
            )
            attn_types.append(MAGI_ATTN_CAUSAL)

    return _magi_mask(
        q_ranges,
        k_ranges,
        attn_types,
        max_seqlen_q=block_size,
        q_len=seq_len,
        kv_len=fused_kv_len,
        batch_size=batch_size,
        device=device,
    )


def make_decoder_prefix_magi_attention_mask(
    seq_len: int, block_size: int, batch_size: int, device=None
) -> MagiAttentionMask:
    """Return Magi ranges for decoder attention over fused [prefix | decoder] keys."""
    if seq_len % block_size != 0:
        raise ValueError(f"seq_len={seq_len} must be divisible by block_size={block_size}")

    q_ranges: list[tuple[int, int]] = []
    k_ranges: list[tuple[int, int]] = []
    attn_types: list[int] = []
    num_blocks = seq_len // block_size
    fused_kv_len = 2 * seq_len

    for batch_idx in range(batch_size):
        q_offset = batch_idx * seq_len
        kv_offset = batch_idx * fused_kv_len
        for block_idx in range(num_blocks):
            q_start = q_offset + block_idx * block_size
            q_end = q_start + block_size
            prefix_start = kv_offset + block_idx * block_size
            prefix_end = prefix_start + block_size
            decoder_start = kv_offset + seq_len + block_idx * block_size
            decoder_end = decoder_start + block_size

            if block_size > 1:
                q_ranges.append((q_start + 1, q_end))
                k_ranges.append((prefix_start, prefix_end - 1))
                attn_types.append(MAGI_ATTN_CAUSAL)

            q_ranges.append((q_start, q_end))
            k_ranges.append((decoder_start, decoder_end))
            attn_types.append(MAGI_ATTN_CAUSAL)

    return _magi_mask(
        q_ranges,
        k_ranges,
        attn_types,
        max_seqlen_q=block_size,
        q_len=seq_len,
        kv_len=fused_kv_len,
        batch_size=batch_size,
        device=device,
    )


def make_decoder_full_prefix_magi_attention_mask(
    seq_len: int, block_size: int, batch_size: int, device=None
) -> MagiAttentionMask:
    """Return Magi ranges for full causal prefix and block-causal decoder KV."""
    if seq_len % block_size != 0:
        raise ValueError(f"seq_len={seq_len} must be divisible by block_size={block_size}")

    q_ranges: list[tuple[int, int]] = []
    k_ranges: list[tuple[int, int]] = []
    attn_types: list[int] = []
    num_blocks = seq_len // block_size
    fused_kv_len = 2 * seq_len

    for batch_idx in range(batch_size):
        q_offset = batch_idx * seq_len
        kv_offset = batch_idx * fused_kv_len
        for block_idx in range(num_blocks):
            q_start = q_offset + block_idx * block_size
            q_end = q_start + block_size
            prefix_start = kv_offset + block_idx * block_size
            prefix_end = prefix_start + block_size
            decoder_start = kv_offset + seq_len + block_idx * block_size
            decoder_end = decoder_start + block_size

            if block_idx > 0:
                q_ranges.append((q_start, q_end))
                k_ranges.append((kv_offset, prefix_start))
                attn_types.append(MAGI_ATTN_FULL)

            if block_size > 1:
                q_ranges.append((q_start + 1, q_end))
                k_ranges.append((prefix_start, prefix_end - 1))
                attn_types.append(MAGI_ATTN_CAUSAL)

            q_ranges.append((q_start, q_end))
            k_ranges.append((decoder_start, decoder_end))
            attn_types.append(MAGI_ATTN_CAUSAL)

    return _magi_mask(
        q_ranges,
        k_ranges,
        attn_types,
        max_seqlen_q=block_size,
        q_len=seq_len,
        kv_len=fused_kv_len,
        batch_size=batch_size,
        device=device,
    )


def make_decoder_prefix_bidirectional_magi_attention_mask(
    seq_len: int, block_size: int, batch_size: int, device=None
) -> MagiAttentionMask:
    """Return Magi ranges for ar-prefix correction over fused [prefix | decoder] keys."""
    if seq_len % block_size != 0:
        raise ValueError(f"seq_len={seq_len} must be divisible by block_size={block_size}")

    q_ranges: list[tuple[int, int]] = []
    k_ranges: list[tuple[int, int]] = []
    attn_types: list[int] = []
    num_blocks = seq_len // block_size
    fused_kv_len = 2 * seq_len

    for batch_idx in range(batch_size):
        q_offset = batch_idx * seq_len
        kv_offset = batch_idx * fused_kv_len
        for block_idx in range(num_blocks):
            q_start = q_offset + block_idx * block_size
            q_end = q_start + block_size
            prefix_start = kv_offset + block_idx * block_size
            prefix_end = prefix_start + block_size
            decoder_start = kv_offset + seq_len + block_idx * block_size
            decoder_end = decoder_start + block_size

            q_ranges.append((q_start, q_end))
            k_ranges.append((prefix_start, prefix_end))
            attn_types.append(MAGI_ATTN_FULL)

            q_ranges.append((q_start, q_end))
            k_ranges.append((decoder_start, decoder_end))
            attn_types.append(MAGI_ATTN_CAUSAL)

    return _magi_mask(
        q_ranges,
        k_ranges,
        attn_types,
        max_seqlen_q=block_size,
        q_len=seq_len,
        kv_len=fused_kv_len,
        batch_size=batch_size,
        device=device,
    )


def make_decoder_full_prefix_bidirectional_magi_attention_mask(
    seq_len: int, block_size: int, batch_size: int, device=None
) -> MagiAttentionMask:
    """Return Magi ranges for full-prefix correction over fused [prefix | decoder] keys."""
    if seq_len % block_size != 0:
        raise ValueError(f"seq_len={seq_len} must be divisible by block_size={block_size}")

    q_ranges: list[tuple[int, int]] = []
    k_ranges: list[tuple[int, int]] = []
    attn_types: list[int] = []
    num_blocks = seq_len // block_size
    fused_kv_len = 2 * seq_len

    for batch_idx in range(batch_size):
        q_offset = batch_idx * seq_len
        kv_offset = batch_idx * fused_kv_len
        for block_idx in range(num_blocks):
            q_start = q_offset + block_idx * block_size
            q_end = q_start + block_size
            decoder_start = kv_offset + seq_len + block_idx * block_size
            decoder_end = decoder_start + block_size

            q_ranges.append((q_start, q_end))
            k_ranges.append((kv_offset, kv_offset + seq_len))
            attn_types.append(MAGI_ATTN_FULL)

            q_ranges.append((q_start, q_end))
            k_ranges.append((decoder_start, decoder_end))
            attn_types.append(MAGI_ATTN_CAUSAL)

    return _magi_mask(
        q_ranges,
        k_ranges,
        attn_types,
        max_seqlen_q=block_size,
        q_len=seq_len,
        kv_len=fused_kv_len,
        batch_size=batch_size,
        device=device,
    )


def make_decoder_clean_stream_magi_attention_mask(
    seq_len: int,
    block_size: int,
    compression_rate: int,
    batch_size: int,
    *,
    clean_seq_len: int | None = None,
    noisy_position_offset: int = 0,
    bidirectional_prefix: bool = False,
    device=None,
) -> MagiAttentionMask:
    """Return Magi ranges for decoder Q=[clean|noisy], KV=[prefix|clean|noisy]."""
    if clean_seq_len is None:
        clean_seq_len = seq_len
    _validate_clean_stream_mask_args(
        seq_len,
        block_size,
        compression_rate,
        clean_seq_len,
        noisy_position_offset,
    )

    clean_len = clean_seq_len // compression_rate
    compressed_block_size = block_size // compression_rate
    q_len = clean_len + seq_len
    kv_len = seq_len + clean_len + seq_len
    num_clean_blocks = clean_seq_len // block_size
    num_noisy_blocks = seq_len // block_size

    q_ranges: list[tuple[int, int]] = []
    k_ranges: list[tuple[int, int]] = []
    attn_types: list[int] = []

    for batch_idx in range(batch_size):
        q_offset = batch_idx * q_len
        kv_offset = batch_idx * kv_len
        prefix_offset = kv_offset
        clean_offset = kv_offset + seq_len
        noisy_offset = clean_offset + clean_len

        for block_idx in range(num_clean_blocks):
            q_start = q_offset + block_idx * compressed_block_size
            q_end = q_start + compressed_block_size
            q_ranges.append((q_start, q_end))
            k_ranges.append((clean_offset, clean_offset + (block_idx + 1) * compressed_block_size))
            attn_types.append(MAGI_ATTN_FULL)

        for local_block_idx in range(num_noisy_blocks):
            local_start = local_block_idx * block_size
            local_end = local_start + block_size
            abs_block_idx = (noisy_position_offset + local_start) // block_size
            q_start = q_offset + clean_len + local_start
            q_end = q_offset + clean_len + local_end
            prefix_start = prefix_offset + local_start
            prefix_end = prefix_offset + local_end
            noisy_start = noisy_offset + local_start
            noisy_end = noisy_offset + local_end

            clean_k_end = min(clean_offset + abs_block_idx * compressed_block_size, clean_offset + clean_len)
            if clean_k_end > clean_offset:
                q_ranges.append((q_start, q_end))
                k_ranges.append((clean_offset, clean_k_end))
                attn_types.append(MAGI_ATTN_FULL)

            if bidirectional_prefix:
                q_ranges.append((q_start, q_end))
                k_ranges.append((prefix_start, prefix_end))
                attn_types.append(MAGI_ATTN_FULL)
            elif block_size > 1:
                q_ranges.append((q_start + 1, q_end))
                k_ranges.append((prefix_start, prefix_end - 1))
                attn_types.append(MAGI_ATTN_CAUSAL)

            q_ranges.append((q_start, q_end))
            k_ranges.append((noisy_start, noisy_end))
            attn_types.append(MAGI_ATTN_CAUSAL)

    return _magi_mask(
        q_ranges,
        k_ranges,
        attn_types,
        max_seqlen_q=max(block_size, compressed_block_size),
        q_len=q_len,
        kv_len=kv_len,
        batch_size=batch_size,
        device=device,
    )


def make_decoder_causal_clean_stream_magi_attention_mask(
    seq_len: int,
    block_size: int,
    batch_size: int,
    *,
    clean_seq_len: int | None = None,
    noisy_position_offset: int = 0,
    bidirectional_prefix: bool = False,
    device=None,
) -> MagiAttentionMask:
    """Return Magi ranges for causal-clean APCS Q=[clean|noisy], KV=[prefix|clean|noisy]."""
    if clean_seq_len is None:
        clean_seq_len = seq_len
    _validate_clean_stream_mask_args(
        seq_len,
        block_size,
        1,
        clean_seq_len,
        noisy_position_offset,
    )

    clean_len = clean_seq_len
    q_len = clean_len + seq_len
    kv_len = seq_len + clean_len + seq_len
    num_clean_blocks = clean_seq_len // block_size
    num_noisy_blocks = seq_len // block_size

    q_ranges: list[tuple[int, int]] = []
    k_ranges: list[tuple[int, int]] = []
    attn_types: list[int] = []

    for batch_idx in range(batch_size):
        q_offset = batch_idx * q_len
        kv_offset = batch_idx * kv_len
        prefix_offset = kv_offset
        clean_offset = kv_offset + seq_len
        noisy_offset = clean_offset + clean_len

        for block_idx in range(num_clean_blocks):
            q_start = q_offset + block_idx * block_size
            q_end = q_start + block_size
            clean_k_start = clean_offset + block_idx * block_size
            clean_k_end = clean_k_start + block_size
            if block_idx > 0:
                q_ranges.append((q_start, q_end))
                k_ranges.append((clean_offset, clean_k_start))
                attn_types.append(MAGI_ATTN_FULL)

            q_ranges.append((q_start, q_end))
            k_ranges.append((clean_k_start, clean_k_end))
            attn_types.append(MAGI_ATTN_CAUSAL)

        for local_block_idx in range(num_noisy_blocks):
            local_start = local_block_idx * block_size
            local_end = local_start + block_size
            abs_block_idx = (noisy_position_offset + local_start) // block_size
            q_start = q_offset + clean_len + local_start
            q_end = q_offset + clean_len + local_end
            prefix_start = prefix_offset + local_start
            prefix_end = prefix_offset + local_end
            noisy_start = noisy_offset + local_start
            noisy_end = noisy_offset + local_end

            clean_k_end = min(clean_offset + abs_block_idx * block_size, clean_offset + clean_len)
            if clean_k_end > clean_offset:
                q_ranges.append((q_start, q_end))
                k_ranges.append((clean_offset, clean_k_end))
                attn_types.append(MAGI_ATTN_FULL)

            if bidirectional_prefix:
                q_ranges.append((q_start, q_end))
                k_ranges.append((prefix_start, prefix_end))
                attn_types.append(MAGI_ATTN_FULL)
            elif block_size > 1:
                q_ranges.append((q_start + 1, q_end))
                k_ranges.append((prefix_start, prefix_end - 1))
                attn_types.append(MAGI_ATTN_CAUSAL)

            q_ranges.append((q_start, q_end))
            k_ranges.append((noisy_start, noisy_end))
            attn_types.append(MAGI_ATTN_CAUSAL)

    return _magi_mask(
        q_ranges,
        k_ranges,
        attn_types,
        max_seqlen_q=block_size,
        q_len=q_len,
        kv_len=kv_len,
        batch_size=batch_size,
        device=device,
    )


def make_decoder_causal_clean_stream_bidirectional_magi_attention_mask(
    seq_len: int,
    block_size: int,
    batch_size: int,
    *,
    clean_seq_len: int | None = None,
    noisy_position_offset: int = 0,
    device=None,
) -> MagiAttentionMask:
    return make_decoder_causal_clean_stream_magi_attention_mask(
        seq_len,
        block_size,
        batch_size,
        clean_seq_len=clean_seq_len,
        noisy_position_offset=noisy_position_offset,
        bidirectional_prefix=True,
        device=device,
    )


def make_decoder_clean_stream_bidirectional_magi_attention_mask(
    seq_len: int,
    block_size: int,
    compression_rate: int,
    batch_size: int,
    *,
    clean_seq_len: int | None = None,
    noisy_position_offset: int = 0,
    device=None,
) -> MagiAttentionMask:
    return make_decoder_clean_stream_magi_attention_mask(
        seq_len,
        block_size,
        compression_rate,
        batch_size,
        clean_seq_len=clean_seq_len,
        noisy_position_offset=noisy_position_offset,
        bidirectional_prefix=True,
        device=device,
    )


def make_decoder_prefix_clean_latent_magi_attention_mask(
    seq_len: int,
    block_size: int,
    compression_rate: int,
    batch_size: int,
    device=None,
) -> MagiAttentionMask:
    """Return Magi ranges for [clean_latents | prefix | decoder] KV."""
    if seq_len % block_size != 0:
        raise ValueError(f"seq_len={seq_len} must be divisible by block_size={block_size}")
    if compression_rate <= 0:
        raise ValueError("compression_rate must be positive")
    if seq_len % compression_rate != 0:
        raise ValueError(f"seq_len={seq_len} must be divisible by compression_rate={compression_rate}")
    if block_size % compression_rate != 0:
        raise ValueError(
            f"block_size={block_size} must be divisible by compression_rate={compression_rate}"
        )

    clean_len = seq_len // compression_rate
    compressed_block_size = block_size // compression_rate
    fused_kv_len = clean_len + 2 * seq_len
    num_blocks = seq_len // block_size

    q_ranges: list[tuple[int, int]] = []
    k_ranges: list[tuple[int, int]] = []
    attn_types: list[int] = []

    for batch_idx in range(batch_size):
        q_offset = batch_idx * seq_len
        kv_offset = batch_idx * fused_kv_len
        prefix_offset = kv_offset + clean_len
        decoder_offset = prefix_offset + seq_len
        for block_idx in range(num_blocks):
            q_start = q_offset + block_idx * block_size
            q_end = q_start + block_size
            if block_idx > 0:
                q_ranges.append((q_start, q_end))
                k_ranges.append((kv_offset, kv_offset + block_idx * compressed_block_size))
                attn_types.append(MAGI_ATTN_FULL)

            prefix_start = prefix_offset + block_idx * block_size
            prefix_end = prefix_start + block_size
            if block_size > 1:
                q_ranges.append((q_start + 1, q_end))
                k_ranges.append((prefix_start, prefix_end - 1))
                attn_types.append(MAGI_ATTN_CAUSAL)

            decoder_start = decoder_offset + block_idx * block_size
            decoder_end = decoder_start + block_size
            q_ranges.append((q_start, q_end))
            k_ranges.append((decoder_start, decoder_end))
            attn_types.append(MAGI_ATTN_CAUSAL)

    return _magi_mask(
        q_ranges,
        k_ranges,
        attn_types,
        max_seqlen_q=block_size,
        q_len=seq_len,
        kv_len=fused_kv_len,
        batch_size=batch_size,
        device=device,
    )


def make_decoder_full_latents_magi_attention_mask(
    seq_len: int,
    block_size: int,
    compression_rate: int,
    batch_size: int,
    *,
    bidirectional_prefix: bool = False,
    device=None,
) -> MagiAttentionMask:
    """Return Magi ranges for [clean_latents | noisy_latents | prefix | decoder] KV."""
    if seq_len % block_size != 0:
        raise ValueError(f"seq_len={seq_len} must be divisible by block_size={block_size}")
    if compression_rate <= 0:
        raise ValueError("compression_rate must be positive")
    if seq_len % compression_rate != 0:
        raise ValueError(f"seq_len={seq_len} must be divisible by compression_rate={compression_rate}")
    if block_size % compression_rate != 0:
        raise ValueError(
            f"block_size={block_size} must be divisible by compression_rate={compression_rate}"
        )

    clean_len = seq_len // compression_rate
    compressed_block_size = block_size // compression_rate
    fused_kv_len = clean_len + 3 * seq_len
    num_blocks = seq_len // block_size

    q_ranges: list[tuple[int, int]] = []
    k_ranges: list[tuple[int, int]] = []
    attn_types: list[int] = []

    for batch_idx in range(batch_size):
        q_offset = batch_idx * seq_len
        kv_offset = batch_idx * fused_kv_len
        noisy_offset = kv_offset + clean_len
        prefix_offset = noisy_offset + seq_len
        decoder_offset = prefix_offset + seq_len
        for block_idx in range(num_blocks):
            q_start = q_offset + block_idx * block_size
            q_end = q_start + block_size
            if block_idx > 0:
                q_ranges.append((q_start, q_end))
                k_ranges.append((kv_offset, kv_offset + block_idx * compressed_block_size))
                attn_types.append(MAGI_ATTN_FULL)

            noisy_start = noisy_offset + block_idx * block_size
            noisy_end = noisy_start + block_size
            q_ranges.append((q_start, q_end))
            k_ranges.append((noisy_start, noisy_end))
            attn_types.append(MAGI_ATTN_FULL)

            prefix_start = prefix_offset + block_idx * block_size
            prefix_end = prefix_start + block_size
            if bidirectional_prefix:
                q_ranges.append((q_start, q_end))
                k_ranges.append((prefix_start, prefix_end))
                attn_types.append(MAGI_ATTN_FULL)
            elif block_size > 1:
                q_ranges.append((q_start + 1, q_end))
                k_ranges.append((prefix_start, prefix_end - 1))
                attn_types.append(MAGI_ATTN_CAUSAL)

            decoder_start = decoder_offset + block_idx * block_size
            decoder_end = decoder_start + block_size
            q_ranges.append((q_start, q_end))
            k_ranges.append((decoder_start, decoder_end))
            attn_types.append(MAGI_ATTN_CAUSAL)

    return _magi_mask(
        q_ranges,
        k_ranges,
        attn_types,
        max_seqlen_q=block_size,
        q_len=seq_len,
        kv_len=fused_kv_len,
        batch_size=batch_size,
        device=device,
    )


def make_decoder_tf_full_cross_magi_attention_mask(
    seq_len: int,
    block_size: int,
    compression_rate: int,
    batch_size: int,
    device=None,
) -> MagiAttentionMask:
    """Return Magi ranges for [clean_latents | noisy_encoder | decoder] KV."""
    if seq_len % block_size != 0:
        raise ValueError(f"seq_len={seq_len} must be divisible by block_size={block_size}")
    if compression_rate <= 0:
        raise ValueError("compression_rate must be positive")
    if seq_len % compression_rate != 0:
        raise ValueError(f"seq_len={seq_len} must be divisible by compression_rate={compression_rate}")
    if block_size % compression_rate != 0:
        raise ValueError(
            f"block_size={block_size} must be divisible by compression_rate={compression_rate}"
        )

    clean_len = seq_len // compression_rate
    compressed_block_size = block_size // compression_rate
    fused_kv_len = clean_len + 2 * seq_len
    num_blocks = seq_len // block_size

    q_ranges: list[tuple[int, int]] = []
    k_ranges: list[tuple[int, int]] = []
    attn_types: list[int] = []

    for batch_idx in range(batch_size):
        q_offset = batch_idx * seq_len
        kv_offset = batch_idx * fused_kv_len
        noisy_offset = kv_offset + clean_len
        decoder_offset = noisy_offset + seq_len
        for block_idx in range(num_blocks):
            q_start = q_offset + block_idx * block_size
            q_end = q_start + block_size
            if block_idx > 0:
                q_ranges.append((q_start, q_end))
                k_ranges.append((kv_offset, kv_offset + block_idx * compressed_block_size))
                attn_types.append(MAGI_ATTN_FULL)

            noisy_start = noisy_offset + block_idx * block_size
            noisy_end = noisy_start + block_size
            q_ranges.append((q_start, q_end))
            k_ranges.append((noisy_start, noisy_end))
            attn_types.append(MAGI_ATTN_FULL)

            decoder_start = decoder_offset + block_idx * block_size
            decoder_end = decoder_start + block_size
            q_ranges.append((q_start, q_end))
            k_ranges.append((decoder_start, decoder_end))
            attn_types.append(MAGI_ATTN_CAUSAL)

    return _magi_mask(
        q_ranges,
        k_ranges,
        attn_types,
        max_seqlen_q=block_size,
        q_len=seq_len,
        kv_len=fused_kv_len,
        batch_size=batch_size,
        device=device,
    )


def make_decoder_prefix_clean_latent_bidirectional_magi_attention_mask(
    seq_len: int,
    block_size: int,
    compression_rate: int,
    batch_size: int,
    device=None,
) -> MagiAttentionMask:
    """Return corrector Magi ranges with previous clean latents and full prefix."""
    if seq_len % block_size != 0:
        raise ValueError(f"seq_len={seq_len} must be divisible by block_size={block_size}")
    if compression_rate <= 0:
        raise ValueError("compression_rate must be positive")
    if seq_len % compression_rate != 0:
        raise ValueError(f"seq_len={seq_len} must be divisible by compression_rate={compression_rate}")
    if block_size % compression_rate != 0:
        raise ValueError(
            f"block_size={block_size} must be divisible by compression_rate={compression_rate}"
        )

    clean_len = seq_len // compression_rate
    compressed_block_size = block_size // compression_rate
    fused_kv_len = clean_len + 2 * seq_len
    num_blocks = seq_len // block_size

    q_ranges: list[tuple[int, int]] = []
    k_ranges: list[tuple[int, int]] = []
    attn_types: list[int] = []

    for batch_idx in range(batch_size):
        q_offset = batch_idx * seq_len
        kv_offset = batch_idx * fused_kv_len
        prefix_offset = kv_offset + clean_len
        decoder_offset = prefix_offset + seq_len
        for block_idx in range(num_blocks):
            q_start = q_offset + block_idx * block_size
            q_end = q_start + block_size
            if block_idx > 0:
                q_ranges.append((q_start, q_end))
                k_ranges.append((kv_offset, kv_offset + block_idx * compressed_block_size))
                attn_types.append(MAGI_ATTN_FULL)

            prefix_start = prefix_offset + block_idx * block_size
            prefix_end = prefix_start + block_size
            q_ranges.append((q_start, q_end))
            k_ranges.append((prefix_start, prefix_end))
            attn_types.append(MAGI_ATTN_FULL)

            decoder_start = decoder_offset + block_idx * block_size
            decoder_end = decoder_start + block_size
            q_ranges.append((q_start, q_end))
            k_ranges.append((decoder_start, decoder_end))
            attn_types.append(MAGI_ATTN_CAUSAL)

    return _magi_mask(
        q_ranges,
        k_ranges,
        attn_types,
        max_seqlen_q=block_size,
        q_len=seq_len,
        kv_len=fused_kv_len,
        batch_size=batch_size,
        device=device,
    )


def make_decoder_full_latents_bidirectional_magi_attention_mask(
    seq_len: int,
    block_size: int,
    compression_rate: int,
    batch_size: int,
    device=None,
) -> MagiAttentionMask:
    return make_decoder_full_latents_magi_attention_mask(
        seq_len,
        block_size,
        compression_rate,
        batch_size,
        bidirectional_prefix=True,
        device=device,
    )


# NOTE: new decoder mask for full encoder hidden states
def make_decoder_magi_attention_mask_full(
    seq_len: int, block_size: int, batch_size: int, device=None
) -> MagiAttentionMask:
    """Return Magi ranges for decoder attention over fused [encoder | decoder] keys."""
    if seq_len % block_size != 0:
        raise ValueError(f"seq_len={seq_len} must be divisible by block_size={block_size}")

    q_ranges: list[tuple[int, int]] = []
    k_ranges: list[tuple[int, int]] = []
    attn_types: list[int] = []
    num_blocks = seq_len // block_size
    fused_kv_len = 3 * seq_len

    for batch_idx in range(batch_size):
        q_offset = batch_idx * seq_len
        kv_offset = batch_idx * fused_kv_len
        for block_idx in range(num_blocks):
            q_start = q_offset + block_idx * block_size
            q_end = q_start + block_size

            if block_idx > 0:
                q_ranges.append((q_start, q_end))
                k_ranges.append((kv_offset, kv_offset + block_idx * block_size))
                attn_types.append(MAGI_ATTN_FULL)

            q_ranges.append((q_start, q_end))
            k_ranges.append((kv_offset + seq_len + block_idx * block_size, kv_offset + seq_len + (block_idx + 1) * block_size))
            attn_types.append(MAGI_ATTN_FULL)

            q_ranges.append((q_start, q_end))
            k_ranges.append((
                kv_offset + 2 * seq_len + block_idx * block_size,
                kv_offset + 2 * seq_len + (block_idx + 1) * block_size,
            ))
            attn_types.append(MAGI_ATTN_CAUSAL)

    return _magi_mask(
        q_ranges,
        k_ranges,
        attn_types,
        max_seqlen_q=block_size,
        q_len=seq_len,
        kv_len=fused_kv_len,
        batch_size=batch_size,
        device=device,
    )


