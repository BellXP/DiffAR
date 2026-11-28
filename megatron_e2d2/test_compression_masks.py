"""Sanity checks for Megatron E2D2 clean-compression masks.

Run:
    python megatron_e2d2/test_compression_masks.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "nanoGPT"))

from megatron_e2d2.masks import (  # noqa: E402
    MAGI_ATTN_CAUSAL,
    make_causal_clean_encoder_allowed_mask,
    make_causal_clean_encoder_magi_attention_mask,
    make_compressed_encoder_allowed_mask,
    make_compressed_encoder_magi_attention_mask,
    make_decoder_causal_clean_stream_allowed_mask,
    make_decoder_causal_clean_stream_magi_attention_mask,
    make_decoder_full_prefix_allowed_mask,
    make_decoder_full_prefix_bidirectional_allowed_mask,
    make_decoder_full_prefix_bidirectional_magi_attention_mask,
    make_decoder_full_prefix_magi_attention_mask,
    make_decoder_full_latents_allowed_mask,
    make_decoder_full_latents_magi_attention_mask,
    make_decoder_clean_stream_allowed_mask,
    make_decoder_clean_stream_magi_attention_mask,
    make_decoder_prefix_clean_latent_allowed_mask,
    make_decoder_prefix_clean_latent_bidirectional_allowed_mask,
    make_decoder_prefix_clean_latent_bidirectional_magi_attention_mask,
    make_decoder_prefix_clean_latent_magi_attention_mask,
    make_encoder_allowed_mask,
)
from model_e2d2_ar import make_compressed_encoder_mask_with_offsets  # noqa: E402


def check(name: str, condition: bool) -> bool:
    print(f"  {'PASS' if condition else 'FAIL'}  {name}")
    return bool(condition)


def magi_union(mask, batch_index: int = 0) -> torch.Tensor:
    q_offset = batch_index * mask.q_len
    kv_offset = batch_index * mask.kv_len
    allowed = torch.zeros(mask.q_len, mask.kv_len, dtype=torch.bool, device=mask.q_ranges.device)
    for q_range, k_range, attn_type in zip(
        mask.q_ranges.tolist(),
        mask.k_ranges.tolist(),
        mask.attn_type_map.tolist(),
        strict=True,
    ):
        qs, qe = q_range
        ks, ke = k_range
        if not (q_offset <= qs and qe <= q_offset + mask.q_len):
            continue
        if not (kv_offset <= ks and ke <= kv_offset + mask.kv_len):
            continue
        local_qs, local_qe = qs - q_offset, qe - q_offset
        local_ks, local_ke = ks - kv_offset, ke - kv_offset
        if attn_type == MAGI_ATTN_CAUSAL:
            q_idx = torch.arange(local_qe - local_qs, device=allowed.device).unsqueeze(1)
            k_idx = torch.arange(local_ke - local_ks, device=allowed.device).unsqueeze(0)
            allowed[local_qs:local_qe, local_ks:local_ke] |= q_idx >= k_idx
        else:
            allowed[local_qs:local_qe, local_ks:local_ke] = True
    return allowed


def main() -> None:
    seq_len = 32
    block_size = 8
    batch_size = 2
    device = torch.device("cpu")

    ok = True
    print("=== Dense mask parity ===")
    rate1 = make_compressed_encoder_allowed_mask(seq_len, block_size, 1, device=device)
    base = make_encoder_allowed_mask(seq_len, block_size, device=device)
    ok &= check("rate=1 equals uncompressed encoder mask", torch.equal(rate1, base))

    for rate in (2, 4, 8):
        megatron_mask = make_compressed_encoder_allowed_mask(seq_len, block_size, rate, device=device)
        nanogpt_mask = make_compressed_encoder_mask_with_offsets(
            clean_len=seq_len // rate,
            noisy_len=seq_len,
            block_size=block_size,
            compression_rate=rate,
            clean_pos_offset=0,
            noisy_pos_offset=0,
            device=device,
        )
        expected_shape = (seq_len // rate + seq_len, seq_len // rate + seq_len)
        ok &= check(f"rate={rate} dense shape", tuple(megatron_mask.shape) == expected_shape)
        ok &= check(f"rate={rate} matches nanoGPT mask", torch.equal(megatron_mask, nanogpt_mask))

    print("\n=== Magi range parity ===")
    for rate in (1, 2, 4, 8):
        dense_mask = make_compressed_encoder_allowed_mask(seq_len, block_size, rate, device=device)
        magi_mask = make_compressed_encoder_magi_attention_mask(
            seq_len,
            block_size,
            rate,
            batch_size,
            device=device,
        )
        ok &= check(f"rate={rate} magi q_len", magi_mask.q_len == dense_mask.size(0))
        ok &= check(f"rate={rate} magi kv_len", magi_mask.kv_len == dense_mask.size(1))
        ok &= check(f"rate={rate} magi union matches dense", torch.equal(magi_union(magi_mask), dense_mask))

    print("\n=== Full-prefix decoder mask parity ===")
    dense_full_prefix = make_decoder_full_prefix_allowed_mask(seq_len, block_size, device=device)
    ok &= check(
        "full-prefix sees previous-block prefix tokens",
        bool(dense_full_prefix[block_size + 2, 3]),
    )
    ok &= check(
        "full-prefix blocks current prefix token",
        not bool(dense_full_prefix[block_size + 2, block_size + 2]),
    )
    ok &= check(
        "full-prefix blocks future prefix token",
        not bool(dense_full_prefix[block_size + 2, block_size + 3]),
    )
    ok &= check(
        "full-prefix keeps decoder self block-causal",
        bool(dense_full_prefix[block_size + 2, seq_len + block_size + 2])
        and not bool(dense_full_prefix[block_size + 2, seq_len + block_size + 3])
        and not bool(dense_full_prefix[block_size + 2, seq_len + 1]),
    )
    for prefix_block_size in (1, block_size):
        dense_mask = make_decoder_full_prefix_allowed_mask(
            seq_len,
            prefix_block_size,
            device=device,
        )
        magi_mask = make_decoder_full_prefix_magi_attention_mask(
            seq_len,
            prefix_block_size,
            batch_size,
            device=device,
        )
        ok &= check(
            f"block={prefix_block_size} full-prefix magi union matches dense",
            torch.equal(magi_union(magi_mask), dense_mask),
        )

        dense_bidir = make_decoder_full_prefix_bidirectional_allowed_mask(
            seq_len,
            prefix_block_size,
            device=device,
        )
        magi_bidir = make_decoder_full_prefix_bidirectional_magi_attention_mask(
            seq_len,
            prefix_block_size,
            batch_size,
            device=device,
        )
        ok &= check(
            f"block={prefix_block_size} full-prefix bidir magi union matches dense",
            torch.equal(magi_union(magi_bidir), dense_bidir),
        )

    print("\n=== Clean-latent decoder mask parity ===")
    for rate in (1, 2, 4, 8):
        dense_mask = make_decoder_prefix_clean_latent_allowed_mask(
            seq_len,
            block_size,
            rate,
            device=device,
        )
        magi_mask = make_decoder_prefix_clean_latent_magi_attention_mask(
            seq_len,
            block_size,
            rate,
            batch_size,
            device=device,
        )
        expected_shape = (seq_len, seq_len // rate + 2 * seq_len)
        ok &= check(f"rate={rate} clean-latent dense shape", tuple(dense_mask.shape) == expected_shape)
        ok &= check(f"rate={rate} clean-latent magi q_len", magi_mask.q_len == dense_mask.size(0))
        ok &= check(f"rate={rate} clean-latent magi kv_len", magi_mask.kv_len == dense_mask.size(1))
        ok &= check(
            f"rate={rate} clean-latent magi union matches dense",
            torch.equal(magi_union(magi_mask), dense_mask),
        )

        dense_bidir = make_decoder_prefix_clean_latent_bidirectional_allowed_mask(
            seq_len,
            block_size,
            rate,
            device=device,
        )
        magi_bidir = make_decoder_prefix_clean_latent_bidirectional_magi_attention_mask(
            seq_len,
            block_size,
            rate,
            batch_size,
            device=device,
        )
        ok &= check(
            f"rate={rate} clean-latent bidir magi union matches dense",
            torch.equal(magi_union(magi_bidir), dense_bidir),
        )

    print("\n=== Full-latents decoder mask parity ===")
    for rate in (1, 2, 4, 8):
        dense_mask = make_decoder_full_latents_allowed_mask(
            seq_len,
            block_size,
            rate,
            device=device,
        )
        magi_mask = make_decoder_full_latents_magi_attention_mask(
            seq_len,
            block_size,
            rate,
            batch_size,
            device=device,
        )
        clean_len = seq_len // rate
        noisy_offset = clean_len
        prefix_offset = clean_len + seq_len
        decoder_offset = clean_len + 2 * seq_len
        q = block_size + 2
        expected_shape = (seq_len, clean_len + 3 * seq_len)
        ok &= check(f"rate={rate} full-latents dense shape", tuple(dense_mask.shape) == expected_shape)
        ok &= check(
            f"rate={rate} full-latents sees previous clean blocks only",
            bool(dense_mask[q, 0]) and not bool(dense_mask[q, block_size // rate]),
        )
        ok &= check(
            f"rate={rate} full-latents sees same-block noisy latents",
            bool(dense_mask[q, noisy_offset + block_size])
            and bool(dense_mask[q, noisy_offset + block_size + 3])
            and not bool(dense_mask[q, noisy_offset + 1]),
        )
        ok &= check(
            f"rate={rate} full-latents keeps prefix/self causal",
            bool(dense_mask[q, prefix_offset + block_size + 1])
            and not bool(dense_mask[q, prefix_offset + block_size + 2])
            and bool(dense_mask[q, decoder_offset + block_size + 2])
            and not bool(dense_mask[q, decoder_offset + block_size + 3]),
        )
        ok &= check(f"rate={rate} full-latents magi q_len", magi_mask.q_len == dense_mask.size(0))
        ok &= check(f"rate={rate} full-latents magi kv_len", magi_mask.kv_len == dense_mask.size(1))
        ok &= check(
            f"rate={rate} full-latents magi union matches dense",
            torch.equal(magi_union(magi_mask), dense_mask),
        )

        dense_bidir = make_decoder_full_latents_allowed_mask(
            seq_len,
            block_size,
            rate,
            bidirectional_prefix=True,
            device=device,
        )
        magi_bidir = make_decoder_full_latents_magi_attention_mask(
            seq_len,
            block_size,
            rate,
            batch_size,
            bidirectional_prefix=True,
            device=device,
        )
        ok &= check(
            f"rate={rate} full-latents bidir magi union matches dense",
            torch.equal(magi_union(magi_bidir), dense_bidir),
        )

    print("\n=== Clean-stream decoder mask parity ===")
    rate = 2
    dense_clean_stream = make_decoder_clean_stream_allowed_mask(
        seq_len,
        block_size,
        rate,
        device=device,
    )
    clean_len = seq_len // rate
    clean_q = block_size // rate + 1
    noisy_q = clean_len + block_size + 2
    prefix_offset = 0
    clean_k_offset = seq_len
    noisy_k_offset = seq_len + clean_len
    ok &= check(
        "clean-stream clean queries only see clean stream",
        bool(dense_clean_stream[clean_q, clean_k_offset + 1])
        and not bool(dense_clean_stream[clean_q, prefix_offset + 1])
        and not bool(dense_clean_stream[clean_q, noisy_k_offset + block_size + 1]),
    )
    ok &= check(
        "clean-stream noisy queries see only previous clean blocks",
        bool(dense_clean_stream[noisy_q, clean_k_offset + 2])
        and not bool(dense_clean_stream[noisy_q, clean_k_offset + block_size // rate]),
    )
    ok &= check(
        "clean-stream prefix is strict same-block causal",
        bool(dense_clean_stream[noisy_q, block_size + 1])
        and not bool(dense_clean_stream[noisy_q, block_size + 2])
        and not bool(dense_clean_stream[noisy_q, 1]),
    )
    ok &= check(
        "clean-stream noisy self attention is same-block causal",
        bool(dense_clean_stream[noisy_q, noisy_k_offset + block_size + 2])
        and not bool(dense_clean_stream[noisy_q, noisy_k_offset + block_size + 3])
        and not bool(dense_clean_stream[noisy_q, noisy_k_offset + 2]),
    )
    dense_clean_stream_bidir = make_decoder_clean_stream_allowed_mask(
        seq_len,
        block_size,
        rate,
        bidirectional_prefix=True,
        device=device,
    )
    ok &= check(
        "clean-stream bidir corrector only relaxes same-block prefix",
        bool(dense_clean_stream_bidir[noisy_q, block_size + 2])
        and not bool(dense_clean_stream_bidir[clean_q, block_size + 2])
        and not bool(dense_clean_stream_bidir[noisy_q, clean_k_offset + block_size // rate]),
    )

    for rate in (1, 2, 8):
        dense_mask = make_decoder_clean_stream_allowed_mask(
            seq_len,
            block_size,
            rate,
            device=device,
        )
        magi_mask = make_decoder_clean_stream_magi_attention_mask(
            seq_len,
            block_size,
            rate,
            batch_size,
            device=device,
        )
        expected_shape = (seq_len // rate + seq_len, seq_len + seq_len // rate + seq_len)
        ok &= check(f"rate={rate} clean-stream dense shape", tuple(dense_mask.shape) == expected_shape)
        ok &= check(f"rate={rate} clean-stream magi q_len", magi_mask.q_len == dense_mask.size(0))
        ok &= check(f"rate={rate} clean-stream magi kv_len", magi_mask.kv_len == dense_mask.size(1))
        ok &= check(
            f"rate={rate} clean-stream magi union matches dense",
            torch.equal(magi_union(magi_mask), dense_mask),
        )

        dense_bidir = make_decoder_clean_stream_allowed_mask(
            seq_len,
            block_size,
            rate,
            bidirectional_prefix=True,
            device=device,
        )
        magi_bidir = make_decoder_clean_stream_magi_attention_mask(
            seq_len,
            block_size,
            rate,
            batch_size,
            bidirectional_prefix=True,
            device=device,
        )
        ok &= check(
            f"rate={rate} clean-stream bidir magi union matches dense",
            torch.equal(magi_union(magi_bidir), dense_bidir),
        )

    generation_dense = make_decoder_clean_stream_allowed_mask(
        block_size,
        block_size,
        2,
        clean_seq_len=block_size,
        noisy_position_offset=block_size,
        device=device,
    )
    generation_magi = make_decoder_clean_stream_magi_attention_mask(
        block_size,
        block_size,
        2,
        batch_size,
        clean_seq_len=block_size,
        noisy_position_offset=block_size,
        device=device,
    )
    ok &= check(
        "clean-stream generation-offset magi union matches dense",
        torch.equal(magi_union(generation_magi), generation_dense),
    )

    print("\n=== Causal clean-stream mask parity ===")
    causal_encoder = make_causal_clean_encoder_allowed_mask(seq_len, block_size, device=device)
    causal_encoder_magi = make_causal_clean_encoder_magi_attention_mask(
        seq_len,
        block_size,
        batch_size,
        device=device,
    )
    ok &= check(
        "causal-clean encoder blocks future clean tokens",
        bool(causal_encoder[block_size + 2, block_size + 2])
        and not bool(causal_encoder[block_size + 2, block_size + 3]),
    )
    ok &= check(
        "causal-clean encoder keeps noisy previous-clean rule",
        bool(causal_encoder[seq_len + block_size + 2, 2])
        and not bool(causal_encoder[seq_len + block_size + 2, block_size + 2]),
    )
    ok &= check(
        "causal-clean encoder magi union matches dense",
        torch.equal(magi_union(causal_encoder_magi), causal_encoder),
    )

    causal_decoder = make_decoder_causal_clean_stream_allowed_mask(
        seq_len,
        block_size,
        device=device,
    )
    causal_decoder_magi = make_decoder_causal_clean_stream_magi_attention_mask(
        seq_len,
        block_size,
        batch_size,
        device=device,
    )
    clean_k_offset = seq_len
    noisy_k_offset = 2 * seq_len
    clean_q = block_size + 2
    noisy_q = seq_len + block_size + 2
    ok &= check(
        "causal-clean decoder clean query blocks future clean stream",
        bool(causal_decoder[clean_q, clean_k_offset + clean_q])
        and not bool(causal_decoder[clean_q, clean_k_offset + clean_q + 1])
        and not bool(causal_decoder[clean_q, clean_q]),
    )
    ok &= check(
        "causal-clean decoder noisy query keeps APCS access",
        bool(causal_decoder[noisy_q, clean_k_offset + 2])
        and not bool(causal_decoder[noisy_q, clean_k_offset + block_size + 2])
        and bool(causal_decoder[noisy_q, block_size + 1])
        and not bool(causal_decoder[noisy_q, block_size + 2])
        and bool(causal_decoder[noisy_q, noisy_k_offset + block_size + 2]),
    )
    ok &= check(
        "causal-clean decoder magi union matches dense",
        torch.equal(magi_union(causal_decoder_magi), causal_decoder),
    )

    causal_decoder_bidir = make_decoder_causal_clean_stream_allowed_mask(
        seq_len,
        block_size,
        bidirectional_prefix=True,
        device=device,
    )
    causal_decoder_bidir_magi = make_decoder_causal_clean_stream_magi_attention_mask(
        seq_len,
        block_size,
        batch_size,
        bidirectional_prefix=True,
        device=device,
    )
    ok &= check(
        "causal-clean bidir magi union matches dense",
        torch.equal(magi_union(causal_decoder_bidir_magi), causal_decoder_bidir),
    )

    print("\n=== Invalid configs ===")
    invalid_cases = [(32, 8, 16), (32, 8, 3), (30, 8, 2)]
    for args in invalid_cases:
        try:
            make_compressed_encoder_allowed_mask(*args, device=device)
        except ValueError:
            passed = True
        else:
            passed = False
        ok &= check(f"invalid mask args rejected: {args}", passed)

    print(f"\n{'ALL TESTS PASSED' if ok else 'SOME TESTS FAILED'}")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
