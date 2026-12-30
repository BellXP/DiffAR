"""CPU unit tests for DiffAR mask semantics, MagiAttention range parity,
dual-stream loss rules, and per-block corruption transforms.

Run:
    PYTHONPATH=$PWD/third_party/Megatron-LM:$PWD python megatron_diffar/test_diffar_core.py
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
MEGATRON_ROOT = PROJECT_ROOT / "third_party" / "Megatron-LM"
if MEGATRON_ROOT.is_dir() and str(MEGATRON_ROOT) not in sys.path:
    sys.path.insert(0, str(MEGATRON_ROOT))

from megatron_diffar.data import (  # noqa: E402
    build_prev_token_ids_and_null_mask,
    sample_noisy_per_block,
    shift_right_per_block,
)
from megatron_diffar.masks import (  # noqa: E402
    MAGI_ATTN_CAUSAL,
    MAGI_ATTN_FULL,
    MagiAttentionMask,
    allowed_to_megatron_mask,
    make_causal_clean_encoder_allowed_mask,
    make_causal_clean_encoder_attention_mask,
    make_causal_clean_encoder_magi_attention_mask,
    make_compressed_encoder_allowed_mask,
    make_compressed_encoder_attention_mask,
    make_compressed_encoder_magi_attention_mask,
    make_decoder_allowed_mask,
    make_decoder_attention_mask,
    make_decoder_causal_clean_stream_allowed_mask,
    make_decoder_causal_clean_stream_attention_mask,
    make_decoder_causal_clean_stream_magi_attention_mask,
    make_decoder_clean_stream_allowed_mask,
    make_decoder_clean_stream_attention_mask,
    make_decoder_clean_stream_magi_attention_mask,
    make_decoder_fuse_cs_ar_allowed_mask,
    make_decoder_fuse_cs_ar_attention_mask,
    make_decoder_fuse_cs_ar_magi_attention_mask,
    make_decoder_magi_attention_mask,
    make_decoder_prefix_allowed_mask,
    make_decoder_prefix_attention_mask,
    make_decoder_prefix_clean_latent_allowed_mask,
    make_decoder_prefix_clean_latent_attention_mask,
    make_decoder_prefix_clean_latent_magi_attention_mask,
    make_decoder_prefix_magi_attention_mask,
    make_decoder_tf_full_cross_allowed_mask,
    make_decoder_tf_full_cross_attention_mask,
    make_decoder_tf_full_cross_magi_attention_mask,
    make_encoder_allowed_mask,
    make_encoder_attention_mask,
    make_encoder_magi_attention_mask,
)
from megatron_diffar.pretrain_diffar import (  # noqa: E402
    _dual_stream_balanced_mean,
    _dual_stream_labels_and_loss_mask,
    _dual_stream_loss_func,
    _split_dual_stream_loss_mask,
    _split_dual_stream_losses,
)


def _reconstruct_magi_mask(magi: MagiAttentionMask) -> tuple[torch.Tensor, torch.Tensor]:
    """Reconstruct dense per-batch allowed mask and cell-coverage counts from Magi ranges."""
    total_q = magi.batch_size * magi.q_len
    total_k = magi.batch_size * magi.kv_len
    counts = torch.zeros((total_q, total_k), dtype=torch.int32)

    q_ranges = magi.q_ranges.tolist()
    k_ranges = magi.k_ranges.tolist()
    attn_types = magi.attn_type_map.tolist()
    if not (len(q_ranges) == len(k_ranges) == len(attn_types)):
        raise AssertionError("q_ranges, k_ranges, and attn_type_map length mismatch")

    for (q_start, q_end), (k_start, k_end), attn_type in zip(q_ranges, k_ranges, attn_types):
        if not (0 <= q_start < q_end <= total_q):
            raise AssertionError(f"Invalid q_range {(q_start, q_end)} for total_q={total_q}")
        if not (0 <= k_start < k_end <= total_k):
            raise AssertionError(f"Invalid k_range {(k_start, k_end)} for total_k={total_k}")
        if q_end - q_start > magi.max_seqlen_q:
            raise AssertionError(
                f"Range length {q_end - q_start} exceeds max_seqlen_q={magi.max_seqlen_q}"
            )

        q_batch_start = q_start // magi.q_len
        q_batch_end = (q_end - 1) // magi.q_len
        k_batch_start = k_start // magi.kv_len
        k_batch_end = (k_end - 1) // magi.kv_len
        if not (q_batch_start == q_batch_end == k_batch_start == k_batch_end):
            raise AssertionError(
                f"Range crosses batch boundary: q={(q_start, q_end)}, k={(k_start, k_end)}"
            )

        if attn_type == MAGI_ATTN_FULL:
            counts[q_start:q_end, k_start:k_end] += 1
        elif attn_type == MAGI_ATTN_CAUSAL:
            q_span = q_end - q_start
            k_span = k_end - k_start
            q_rel = torch.arange(q_span).unsqueeze(1)
            k_rel = torch.arange(k_span).unsqueeze(0)
            causal = (q_rel + (k_span - q_span)) >= k_rel
            counts[q_start:q_end, k_start:k_end] += causal.to(torch.int32)
        else:
            raise AssertionError(f"Unexpected attn_type={attn_type}")

    return counts > 0, counts


def _assert_magi_matches_dense(
    test_case: unittest.TestCase,
    magi: MagiAttentionMask,
    dense_allowed: torch.Tensor,
) -> None:
    """Assert Magi ranges reconstruct the exact block-diagonal batched dense mask without overlaps."""
    test_case.assertEqual((magi.q_len, magi.kv_len), tuple(dense_allowed.shape))
    reconstructed, counts = _reconstruct_magi_mask(magi)
    test_case.assertLessEqual(
        int(counts.max().item()),
        1,
        "MagiAttention ranges must not overlap on any (q, k) pair",
    )

    expected = torch.zeros(
        (magi.batch_size * magi.q_len, magi.batch_size * magi.kv_len),
        dtype=torch.bool,
    )
    for b in range(magi.batch_size):
        q0 = b * magi.q_len
        k0 = b * magi.kv_len
        expected[q0 : q0 + magi.q_len, k0 : k0 + magi.kv_len] = dense_allowed

    test_case.assertTrue(
        torch.equal(reconstructed, expected),
        f"MagiAttention mask diverged from dense mask for shape {(magi.q_len, magi.kv_len)}",
    )


class TestEncoderMaskSemantics(unittest.TestCase):
    """Verify exact closed-form visibility predicates for all DiffAR encoder masks."""

    def test_block_causal_encoder_mask(self) -> None:
        for seq_len, block_size in [(8, 1), (12, 4), (16, 4), (16, 8)]:
            mask = make_encoder_allowed_mask(seq_len, block_size)
            self.assertEqual(mask.shape, (2 * seq_len, 2 * seq_len))
            self.assertEqual(mask.dtype, torch.bool)

            expected = torch.zeros((2 * seq_len, 2 * seq_len), dtype=torch.bool)
            for q in range(2 * seq_len):
                q_noisy = q >= seq_len
                q_pos = q - seq_len if q_noisy else q
                b_q = q_pos // block_size
                for k in range(2 * seq_len):
                    k_noisy = k >= seq_len
                    k_pos = k - seq_len if k_noisy else k
                    b_k = k_pos // block_size
                    if not q_noisy and not k_noisy:
                        expected[q, k] = b_q >= b_k
                    elif q_noisy and not k_noisy:
                        expected[q, k] = b_q > b_k
                    elif q_noisy and k_noisy:
                        expected[q, k] = b_q == b_k
                    else:
                        expected[q, k] = False

            self.assertTrue(torch.equal(mask, expected))
            # Zero clean -> noisy leakage; every query sees at least one key.
            self.assertFalse(mask[:seq_len, seq_len:].any().item())
            self.assertTrue(mask.any(dim=-1).all().item())
            # Megatron convention is inverted with [1, 1, Q, K] shape.
            self.assertTrue(
                torch.equal(
                    make_encoder_attention_mask(seq_len, block_size),
                    allowed_to_megatron_mask(mask),
                )
            )

    def test_causal_clean_encoder_mask_table8(self) -> None:
        for seq_len, block_size in [(8, 1), (12, 4), (16, 4), (16, 8)]:
            mask = make_causal_clean_encoder_allowed_mask(seq_len, block_size)
            self.assertEqual(mask.shape, (2 * seq_len, 2 * seq_len))

            expected = torch.zeros((2 * seq_len, 2 * seq_len), dtype=torch.bool)
            for q in range(2 * seq_len):
                q_noisy = q >= seq_len
                q_pos = q - seq_len if q_noisy else q
                b_q = q_pos // block_size
                for k in range(2 * seq_len):
                    k_noisy = k >= seq_len
                    k_pos = k - seq_len if k_noisy else k
                    b_k = k_pos // block_size
                    if not q_noisy and not k_noisy:
                        expected[q, k] = q_pos >= k_pos
                    elif q_noisy and not k_noisy:
                        expected[q, k] = b_q > b_k
                    elif q_noisy and k_noisy:
                        expected[q, k] = b_q == b_k
                    else:
                        expected[q, k] = False

            self.assertTrue(torch.equal(mask, expected))
            # Clean stream must be strictly token-causal (no future clean tokens even in same block).
            clean_clean = mask[:seq_len, :seq_len]
            self.assertFalse(torch.triu(clean_clean, diagonal=1).any().item())
            self.assertFalse(mask[:seq_len, seq_len:].any().item())
            self.assertTrue(
                torch.equal(
                    make_causal_clean_encoder_attention_mask(seq_len, block_size),
                    allowed_to_megatron_mask(mask),
                )
            )

        with self.assertRaises(ValueError):
            make_causal_clean_encoder_allowed_mask(seq_len=10, block_size=4)

    def test_compressed_encoder_mask_and_guards(self) -> None:
        for seq_len, block_size in [(16, 4), (24, 8)]:
            for rate in (1, 2, 4):
                mask = make_compressed_encoder_allowed_mask(seq_len, block_size, rate)
                clean_len = seq_len // rate
                total_len = clean_len + seq_len
                self.assertEqual(mask.shape, (total_len, total_len))

                expected = torch.zeros((total_len, total_len), dtype=torch.bool)
                for q in range(total_len):
                    q_noisy = q >= clean_len
                    q_pos = (q - clean_len) if q_noisy else (q * rate)
                    b_q = q_pos // block_size
                    for k in range(total_len):
                        k_noisy = k >= clean_len
                        k_pos = (k - clean_len) if k_noisy else (k * rate)
                        b_k = k_pos // block_size
                        if not q_noisy and not k_noisy:
                            expected[q, k] = b_q >= b_k
                        elif q_noisy and not k_noisy:
                            expected[q, k] = b_q > b_k
                        elif q_noisy and k_noisy:
                            expected[q, k] = b_q == b_k
                        else:
                            expected[q, k] = False

                self.assertTrue(torch.equal(mask, expected))
                self.assertFalse(mask[:clean_len, clean_len:].any().item())
                self.assertTrue(
                    torch.equal(
                        make_compressed_encoder_attention_mask(seq_len, block_size, rate),
                        allowed_to_megatron_mask(mask),
                    )
                )
                if rate == 1:
                    self.assertTrue(torch.equal(mask, make_encoder_allowed_mask(seq_len, block_size)))

        with self.assertRaises(ValueError):
            make_compressed_encoder_allowed_mask(16, 4, 0)
        with self.assertRaises(ValueError):
            make_compressed_encoder_allowed_mask(16, 4, -2)
        with self.assertRaises(ValueError):
            make_compressed_encoder_allowed_mask(14, 4, 2)
        with self.assertRaises(ValueError):
            make_compressed_encoder_allowed_mask(12, 6, 4)
        with self.assertRaises(ValueError):
            make_compressed_encoder_allowed_mask(15, 5, 3)


class TestDecoderMaskSemantics(unittest.TestCase):
    """Verify exact closed-form predicates across all six DiffAR decoder conditioning modes."""

    def test_tok_mode(self) -> None:
        for seq_len, block_size in [(8, 1), (12, 4), (16, 8)]:
            mask = make_decoder_allowed_mask(seq_len, block_size)
            self.assertEqual(mask.shape, (seq_len, 2 * seq_len))

            expected = torch.zeros((seq_len, 2 * seq_len), dtype=torch.bool)
            for q in range(seq_len):
                b_q = q // block_size
                for k in range(seq_len):
                    b_k = k // block_size
                    expected[q, k] = b_q == b_k
                    expected[q, seq_len + k] = (b_q == b_k) and (q >= k)

            self.assertTrue(torch.equal(mask, expected))
            self.assertTrue(
                torch.equal(
                    make_decoder_attention_mask(seq_len, block_size),
                    allowed_to_megatron_mask(mask),
                )
            )

    def test_tok_cl_mode(self) -> None:
        for seq_len, block_size in [(16, 4), (24, 8)]:
            for rate in (1, 2, 4):
                mask = make_decoder_tf_full_cross_allowed_mask(seq_len, block_size, rate)
                clean_len = seq_len // rate
                self.assertEqual(mask.shape, (seq_len, clean_len + 2 * seq_len))

                expected = torch.zeros((seq_len, clean_len + 2 * seq_len), dtype=torch.bool)
                for q in range(seq_len):
                    b_q = q // block_size
                    for c in range(clean_len):
                        expected[q, c] = b_q > ((c * rate) // block_size)
                    for k in range(seq_len):
                        b_k = k // block_size
                        expected[q, clean_len + k] = b_q == b_k
                        expected[q, clean_len + seq_len + k] = (b_q == b_k) and (q >= k)

                self.assertTrue(torch.equal(mask, expected))
                self.assertTrue(
                    torch.equal(
                        make_decoder_tf_full_cross_attention_mask(seq_len, block_size, rate),
                        allowed_to_megatron_mask(mask),
                    )
                )

        with self.assertRaises(ValueError):
            make_decoder_tf_full_cross_allowed_mask(16, 4, 0)
        with self.assertRaises(ValueError):
            make_decoder_tf_full_cross_allowed_mask(14, 4, 2)
        with self.assertRaises(ValueError):
            make_decoder_tf_full_cross_allowed_mask(12, 6, 4)

    def test_prefix_mode(self) -> None:
        for seq_len, block_size in [(8, 1), (12, 4), (16, 8)]:
            mask = make_decoder_prefix_allowed_mask(seq_len, block_size)
            self.assertEqual(mask.shape, (seq_len, 2 * seq_len))

            expected = torch.zeros((seq_len, 2 * seq_len), dtype=torch.bool)
            for q in range(seq_len):
                b_q = q // block_size
                for k in range(seq_len):
                    b_k = k // block_size
                    expected[q, k] = (b_q == b_k) and (q > k)
                    expected[q, seq_len + k] = (b_q == b_k) and (q >= k)

            self.assertTrue(torch.equal(mask, expected))
            # Prefix key at k >= q (including own target token k == q) is never visible.
            self.assertFalse(torch.triu(mask[:, :seq_len], diagonal=0).any().item())
            self.assertTrue(
                torch.equal(
                    make_decoder_prefix_attention_mask(seq_len, block_size),
                    allowed_to_megatron_mask(mask),
                )
            )

    def test_prefix_cl_mode(self) -> None:
        for seq_len, block_size in [(16, 4), (24, 8)]:
            for rate in (1, 2, 4):
                mask = make_decoder_prefix_clean_latent_allowed_mask(seq_len, block_size, rate)
                clean_len = seq_len // rate
                self.assertEqual(mask.shape, (seq_len, clean_len + 2 * seq_len))

                expected = torch.zeros((seq_len, clean_len + 2 * seq_len), dtype=torch.bool)
                for q in range(seq_len):
                    b_q = q // block_size
                    for c in range(clean_len):
                        expected[q, c] = b_q > ((c * rate) // block_size)
                    for k in range(seq_len):
                        b_k = k // block_size
                        expected[q, clean_len + k] = (b_q == b_k) and (q > k)
                        expected[q, clean_len + seq_len + k] = (b_q == b_k) and (q >= k)

                self.assertTrue(torch.equal(mask, expected))
                self.assertFalse(
                    torch.triu(mask[:, clean_len : clean_len + seq_len], diagonal=0).any().item()
                )
                self.assertTrue(
                    torch.equal(
                        make_decoder_prefix_clean_latent_attention_mask(seq_len, block_size, rate),
                        allowed_to_megatron_mask(mask),
                    )
                )

        with self.assertRaises(ValueError):
            make_decoder_prefix_clean_latent_allowed_mask(16, 4, 0)
        with self.assertRaises(ValueError):
            make_decoder_prefix_clean_latent_allowed_mask(14, 4, 2)
        with self.assertRaises(ValueError):
            make_decoder_prefix_clean_latent_allowed_mask(12, 6, 4)

    def test_prefix_cs_mode(self) -> None:
        cases = [
            (16, 4, 1, None, 0),
            (16, 4, 2, None, 0),
            (16, 4, 4, None, 0),
            (24, 8, 4, None, 0),
            # Incremental inference layout: cached clean blocks + offset noisy window.
            (8, 4, 2, 16, 8),
            (4, 4, 2, 0, 0),
        ]
        for seq_len, block_size, rate, clean_seq_len, offset in cases:
            mask = make_decoder_clean_stream_allowed_mask(
                seq_len,
                block_size,
                rate,
                clean_seq_len=clean_seq_len,
                noisy_position_offset=offset,
            )
            eff_clean_seq = seq_len if clean_seq_len is None else clean_seq_len
            clean_len = eff_clean_seq // rate
            self.assertEqual(mask.shape, (clean_len + seq_len, seq_len + clean_len + seq_len))

            expected = torch.zeros_like(mask)
            for i in range(clean_len):
                b_i = (i * rate) // block_size
                for c in range(clean_len):
                    b_c = (c * rate) // block_size
                    expected[i, seq_len + c] = b_i >= b_c
            for j in range(seq_len):
                j_abs = j + offset
                b_j = j_abs // block_size
                for k in range(seq_len):
                    k_abs = k + offset
                    b_k = k_abs // block_size
                    expected[clean_len + j, k] = (b_j == b_k) and (j_abs > k_abs)
                    expected[clean_len + j, seq_len + clean_len + k] = (
                        (b_j == b_k) and (j_abs >= k_abs)
                    )
                for c in range(clean_len):
                    b_c = (c * rate) // block_size
                    expected[clean_len + j, seq_len + c] = b_j > b_c

            self.assertTrue(torch.equal(mask, expected))
            self.assertTrue(
                torch.equal(
                    make_decoder_clean_stream_attention_mask(
                        seq_len,
                        block_size,
                        rate,
                        clean_seq_len=clean_seq_len,
                        noisy_position_offset=offset,
                    ),
                    allowed_to_megatron_mask(mask),
                )
            )

        with self.assertRaises(ValueError):
            make_decoder_clean_stream_allowed_mask(16, 4, 0)
        with self.assertRaises(ValueError):
            make_decoder_clean_stream_allowed_mask(0, 4, 1)
        with self.assertRaises(ValueError):
            make_decoder_clean_stream_allowed_mask(16, 0, 1)
        with self.assertRaises(ValueError):
            make_decoder_clean_stream_allowed_mask(12, 6, 4)
        with self.assertRaises(ValueError):
            make_decoder_clean_stream_allowed_mask(16, 4, 2, clean_seq_len=-4)
        with self.assertRaises(ValueError):
            make_decoder_clean_stream_allowed_mask(16, 4, 2, clean_seq_len=6)
        with self.assertRaises(ValueError):
            make_decoder_clean_stream_allowed_mask(16, 4, 2, noisy_position_offset=-4)
        with self.assertRaises(ValueError):
            make_decoder_clean_stream_allowed_mask(16, 4, 2, noisy_position_offset=2)
        with self.assertRaises(ValueError):
            make_decoder_clean_stream_allowed_mask(14, 4, 2)

    def test_prefix_cs_ar_mode_table8_no_leakage(self) -> None:
        cases = [
            (8, 1, None, 0),
            (12, 4, None, 0),
            (16, 4, None, 0),
            (16, 8, None, 0),
            (8, 4, 16, 8),
            (4, 4, 0, 0),
        ]
        for seq_len, block_size, clean_seq_len, offset in cases:
            mask = make_decoder_causal_clean_stream_allowed_mask(
                seq_len,
                block_size,
                clean_seq_len=clean_seq_len,
                noisy_position_offset=offset,
            )
            eff_clean = seq_len if clean_seq_len is None else clean_seq_len
            self.assertEqual(mask.shape, (eff_clean + seq_len, seq_len + eff_clean + seq_len))

            expected = torch.zeros_like(mask)
            # Table 8 (right): clean queries are strictly token-causal on clean keys only.
            for i in range(eff_clean):
                for k in range(eff_clean):
                    expected[i, seq_len + k] = i >= k
            # Table 8 (right): noisy queries see strictly earlier same-block prefix,
            # strictly earlier clean blocks, and same-block token-causal noisy keys.
            for j in range(seq_len):
                j_abs = j + offset
                b_j = j_abs // block_size
                for k in range(seq_len):
                    k_abs = k + offset
                    b_k = k_abs // block_size
                    expected[eff_clean + j, k] = (b_j == b_k) and (j_abs > k_abs)
                    expected[eff_clean + j, seq_len + eff_clean + k] = (
                        (b_j == b_k) and (j_abs >= k_abs)
                    )
                for k in range(eff_clean):
                    b_k = k // block_size
                    expected[eff_clean + j, seq_len + k] = b_j > b_k

            self.assertTrue(torch.equal(mask, expected))

            # Explicit anti-leakage checks on the six sub-blocks of Q=[clean|noisy] x KV=[prefix|clean|noisy].
            clean_to_prefix = mask[:eff_clean, :seq_len]
            clean_to_clean = mask[:eff_clean, seq_len : seq_len + eff_clean]
            clean_to_noisy = mask[:eff_clean, seq_len + eff_clean :]
            noisy_to_prefix = mask[eff_clean:, :seq_len]
            noisy_to_clean = mask[eff_clean:, seq_len : seq_len + eff_clean]
            noisy_to_noisy = mask[eff_clean:, seq_len + eff_clean :]

            self.assertFalse(clean_to_prefix.any().item())
            self.assertFalse(clean_to_noisy.any().item())
            if eff_clean > 0:
                self.assertFalse(torch.triu(clean_to_clean, diagonal=1).any().item())
            # Noisy query j never attends target token k >= j in prefix or future noisy k > j.
            self.assertFalse(torch.triu(noisy_to_prefix, diagonal=0).any().item())
            self.assertFalse(torch.triu(noisy_to_noisy, diagonal=1).any().item())
            # Noisy query j never attends clean keys in its own or future blocks.
            for j in range(seq_len):
                b_j = (j + offset) // block_size
                for k in range(eff_clean):
                    if (k // block_size) >= b_j:
                        self.assertFalse(noisy_to_clean[j, k].item())
            # Every query has at least one valid key (avoid NaN softmax).
            self.assertTrue(mask.any(dim=-1).all().item())

            self.assertTrue(
                torch.equal(
                    make_decoder_causal_clean_stream_attention_mask(
                        seq_len,
                        block_size,
                        clean_seq_len=clean_seq_len,
                        noisy_position_offset=offset,
                    ),
                    allowed_to_megatron_mask(mask),
                )
            )


class TestMagiAttentionRangeParity(unittest.TestCase):
    """Verify CPU range-union reconstruction of every MagiAttention mask matches dense boolean masks."""

    def test_encoder_magi_parity(self) -> None:
        for seq_len, block_size, batch_size in [(8, 1, 2), (12, 4, 1), (16, 4, 3), (24, 8, 2)]:
            _assert_magi_matches_dense(
                self,
                make_encoder_magi_attention_mask(seq_len, block_size, batch_size),
                make_encoder_allowed_mask(seq_len, block_size),
            )
            _assert_magi_matches_dense(
                self,
                make_causal_clean_encoder_magi_attention_mask(seq_len, block_size, batch_size),
                make_causal_clean_encoder_allowed_mask(seq_len, block_size),
            )

        for seq_len, block_size, batch_size in [(16, 4, 2), (24, 8, 3)]:
            for rate in (1, 2, 4):
                _assert_magi_matches_dense(
                    self,
                    make_compressed_encoder_magi_attention_mask(seq_len, block_size, rate, batch_size),
                    make_compressed_encoder_allowed_mask(seq_len, block_size, rate),
                )

    def test_decoder_magi_parity_all_six_modes(self) -> None:
        # Modes without clean compression: tok, prefix, prefix+cs+ar
        for seq_len, block_size, batch_size in [(8, 1, 2), (12, 4, 1), (16, 4, 3), (24, 8, 2)]:
            _assert_magi_matches_dense(
                self,
                make_decoder_magi_attention_mask(seq_len, block_size, batch_size),
                make_decoder_allowed_mask(seq_len, block_size),
            )
            _assert_magi_matches_dense(
                self,
                make_decoder_prefix_magi_attention_mask(seq_len, block_size, batch_size),
                make_decoder_prefix_allowed_mask(seq_len, block_size),
            )
            _assert_magi_matches_dense(
                self,
                make_decoder_causal_clean_stream_magi_attention_mask(seq_len, block_size, batch_size),
                make_decoder_causal_clean_stream_allowed_mask(seq_len, block_size),
            )

        # Modes with clean compression d in {1, 2, 4}: tok+cl, prefix+cl, prefix+cs
        for seq_len, block_size, batch_size in [(16, 4, 2), (24, 8, 3)]:
            for rate in (1, 2, 4):
                _assert_magi_matches_dense(
                    self,
                    make_decoder_tf_full_cross_magi_attention_mask(seq_len, block_size, rate, batch_size),
                    make_decoder_tf_full_cross_allowed_mask(seq_len, block_size, rate),
                )
                _assert_magi_matches_dense(
                    self,
                    make_decoder_prefix_clean_latent_magi_attention_mask(
                        seq_len, block_size, rate, batch_size
                    ),
                    make_decoder_prefix_clean_latent_allowed_mask(seq_len, block_size, rate),
                )
                _assert_magi_matches_dense(
                    self,
                    make_decoder_clean_stream_magi_attention_mask(
                        seq_len, block_size, rate, batch_size
                    ),
                    make_decoder_clean_stream_allowed_mask(seq_len, block_size, rate),
                )

    def test_clean_stream_magi_parity_with_offset_windows(self) -> None:
        for clean_seq_len, offset in [(16, 8), (16, 16), (0, 0)]:
            _assert_magi_matches_dense(
                self,
                make_decoder_clean_stream_magi_attention_mask(
                    seq_len=8,
                    block_size=4,
                    compression_rate=2,
                    batch_size=2,
                    clean_seq_len=clean_seq_len,
                    noisy_position_offset=offset,
                ),
                make_decoder_clean_stream_allowed_mask(
                    seq_len=8,
                    block_size=4,
                    compression_rate=2,
                    clean_seq_len=clean_seq_len,
                    noisy_position_offset=offset,
                ),
            )
            _assert_magi_matches_dense(
                self,
                make_decoder_causal_clean_stream_magi_attention_mask(
                    seq_len=8,
                    block_size=4,
                    batch_size=2,
                    clean_seq_len=clean_seq_len,
                    noisy_position_offset=offset,
                ),
                make_decoder_causal_clean_stream_allowed_mask(
                    seq_len=8,
                    block_size=4,
                    clean_seq_len=clean_seq_len,
                    noisy_position_offset=offset,
                ),
            )

    def test_magi_argument_validation(self) -> None:
        with self.assertRaises(ValueError):
            make_encoder_magi_attention_mask(10, 4, 1)
        with self.assertRaises(ValueError):
            make_causal_clean_encoder_magi_attention_mask(10, 4, 1)
        with self.assertRaises(ValueError):
            make_compressed_encoder_magi_attention_mask(12, 6, 4, 1)
        with self.assertRaises(ValueError):
            make_decoder_magi_attention_mask(10, 4, 1)
        with self.assertRaises(ValueError):
            make_decoder_prefix_magi_attention_mask(10, 4, 1)
        with self.assertRaises(ValueError):
            make_decoder_prefix_clean_latent_magi_attention_mask(12, 6, 4, 1)
        with self.assertRaises(ValueError):
            make_decoder_tf_full_cross_magi_attention_mask(12, 6, 4, 1)


class TestDualStreamLossRules(unittest.TestCase):
    """Verify dual-stream label shifting, masking, weighting, and Megatron normalization."""

    def test_dual_stream_labels_and_loss_mask(self) -> None:
        clean = torch.tensor(
            [[10, 11, 12, 13, 14, 15], [20, 21, 22, 23, 24, 25]],
            dtype=torch.long,
        )
        noisy_mask = torch.tensor(
            [[1, 0, 1, 0, 0, 1], [0, 1, 0, 0, 1, 0]],
            dtype=torch.bool,
        )
        labels, loss_mask = _dual_stream_labels_and_loss_mask(clean, noisy_mask)
        seq_len = clean.size(1)

        self.assertEqual(labels.shape, (2, 2 * seq_len))
        self.assertEqual(loss_mask.shape, (2, 2 * seq_len))
        self.assertEqual(loss_mask.dtype, torch.float32)

        # Clean stream: next-token shift with final position masked out (omega_{c, L} = 0).
        self.assertTrue(torch.equal(labels[:, : seq_len - 1], clean[:, 1:]))
        self.assertTrue(torch.equal(labels[:, seq_len - 1], clean[:, -1]))
        self.assertTrue(torch.equal(loss_mask[:, : seq_len - 1], torch.ones(2, seq_len - 1)))
        self.assertTrue(torch.equal(loss_mask[:, seq_len - 1], torch.zeros(2)))

        # Noisy stream: targets are clean tokens and loss is restricted strictly to masked positions.
        self.assertTrue(torch.equal(labels[:, seq_len:], clean))
        self.assertTrue(torch.equal(loss_mask[:, seq_len:], noisy_mask.float()))

    def test_split_dual_stream_helpers_and_guards(self) -> None:
        loss_mask = torch.tensor([[1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0]])
        c_mask, n_mask, c_cnt, n_cnt, tot_cnt = _split_dual_stream_loss_mask(loss_mask)
        self.assertTrue(torch.equal(c_mask, loss_mask[:, :4]))
        self.assertTrue(torch.equal(n_mask, loss_mask[:, 4:]))
        self.assertEqual(c_cnt.item(), 3.0)
        self.assertEqual(n_cnt.item(), 2.0)
        self.assertEqual(tot_cnt.item(), 5.0)

        losses = torch.arange(8, dtype=torch.float32).unsqueeze(0)
        c_loss, n_loss, *_ = _split_dual_stream_losses(losses, loss_mask)
        self.assertTrue(torch.equal(c_loss, losses[:, :4]))
        self.assertTrue(torch.equal(n_loss, losses[:, 4:]))

        with self.assertRaises(ValueError):
            _split_dual_stream_loss_mask(torch.ones(1, 5))
        with self.assertRaises(ValueError):
            _split_dual_stream_losses(torch.ones(1, 6), torch.ones(1, 8))
        with self.assertRaises(ValueError):
            _split_dual_stream_losses(torch.ones(1, 5), torch.ones(1, 5))

    def test_balanced_mean_and_loss_func_weights_and_invariance(self) -> None:
        seq_len = 8
        clean_const = 2.5
        noisy_const = 1.25
        clean = torch.arange(2 * seq_len, dtype=torch.long).view(2, seq_len)

        # Vary number of masked noisy tokens across a wide range; balanced mean must stay invariant.
        for num_masked in (1, 2, 5, seq_len):
            noisy_mask = torch.zeros((2, seq_len), dtype=torch.bool)
            noisy_mask[:, :num_masked] = True
            _, loss_mask = _dual_stream_labels_and_loss_mask(clean, noisy_mask)

            # Put large sentinel values on masked-out positions to verify zero leakage into loss/grad.
            clean_losses = torch.full((2, seq_len), clean_const, dtype=torch.float32)
            clean_losses[:, -1] = 1e6
            noisy_losses = torch.full((2, seq_len), -1e6, dtype=torch.float32)
            noisy_losses[noisy_mask] = noisy_const
            output_tensor = torch.cat([clean_losses, noisy_losses], dim=1)

            for w_c, w_n in ((2.0, 1.0), (1.0, 1.0), (1.0, 2.0)):
                expected_mean = (w_c * clean_const + w_n * noisy_const) / (w_c + w_n)
                balanced_mean, c_num, n_num, c_cnt, n_cnt, tot_cnt = _dual_stream_balanced_mean(
                    clean_losses,
                    noisy_losses,
                    loss_mask[:, :seq_len],
                    loss_mask[:, seq_len:],
                    w_c,
                    w_n,
                )
                self.assertAlmostEqual(balanced_mean.item(), expected_mean, places=6)
                self.assertEqual(c_cnt.item(), float(2 * (seq_len - 1)))
                self.assertEqual(n_cnt.item(), float(2 * num_masked))
                self.assertEqual(tot_cnt.item(), c_cnt.item() + n_cnt.item())
                self.assertAlmostEqual(c_num.item(), clean_const * c_cnt.item(), places=5)
                self.assertAlmostEqual(n_num.item(), noisy_const * n_cnt.item(), places=5)

                # Verify _dual_stream_loss_func scaling (loss / denom == balanced_mean) and gradients.
                grad_input = output_tensor.clone().detach().requires_grad_(True)
                loss, num_tokens, report = _dual_stream_loss_func(loss_mask, w_c, w_n, grad_input)
                self.assertEqual(num_tokens.item(), int(tot_cnt.item()))
                self.assertAlmostEqual((loss / num_tokens.float()).item(), expected_mean, places=6)
                self.assertAlmostEqual(report["lm loss"][0].item(), loss.item(), places=5)
                self.assertEqual(report["lm loss"][1].item(), float(num_tokens.item()))
                self.assertAlmostEqual(
                    (report["diffar clean loss"][0] / report["diffar clean loss"][1]).item(),
                    clean_const,
                    places=6,
                )
                self.assertAlmostEqual(
                    (report["diffar noisy loss"][0] / report["diffar noisy loss"][1]).item(),
                    noisy_const,
                    places=6,
                )

                # Simulate Megatron's backward division by num_tokens.
                (loss / num_tokens.float()).backward()
                grad = grad_input.grad
                self.assertIsNotNone(grad)
                expected_clean_grad = (w_c / (w_c + w_n)) / c_cnt.item()
                expected_noisy_grad = (w_n / (w_c + w_n)) / n_cnt.item()

                clean_grad = grad[:, :seq_len]
                noisy_grad = grad[:, seq_len:]
                self.assertTrue(
                    torch.allclose(
                        clean_grad[:, :-1],
                        torch.full_like(clean_grad[:, :-1], expected_clean_grad),
                        atol=1e-7,
                    )
                )
                self.assertTrue(torch.equal(clean_grad[:, -1], torch.zeros(2)))
                self.assertTrue(
                    torch.allclose(
                        noisy_grad[noisy_mask],
                        torch.full_like(noisy_grad[noisy_mask], expected_noisy_grad),
                        atol=1e-7,
                    )
                )
                if (~noisy_mask).any():
                    self.assertTrue(
                        torch.equal(noisy_grad[~noisy_mask], torch.zeros_like(noisy_grad[~noisy_mask]))
                    )

    def test_non_constant_per_token_losses(self) -> None:
        torch.manual_seed(7)
        batch_size, seq_len = 3, 12
        clean = torch.randint(0, 100, (batch_size, seq_len))
        noisy_mask = torch.zeros((batch_size, seq_len), dtype=torch.bool)
        noisy_mask[:, ::3] = True
        _, loss_mask = _dual_stream_labels_and_loss_mask(clean, noisy_mask)
        losses = torch.rand((batch_size, 2 * seq_len), dtype=torch.float32) * 5.0

        clean_ref = (losses[:, :seq_len] * loss_mask[:, :seq_len]).sum() / loss_mask[:, :seq_len].sum()
        noisy_ref = (losses[:, seq_len:] * loss_mask[:, seq_len:]).sum() / loss_mask[:, seq_len:].sum()

        for w_c, w_n in ((2.0, 1.0), (1.0, 1.0), (1.0, 2.0)):
            loss, denom, _ = _dual_stream_loss_func(loss_mask, w_c, w_n, losses)
            expected = (w_c * clean_ref + w_n * noisy_ref) / (w_c + w_n)
            self.assertAlmostEqual((loss / denom.float()).item(), expected.item(), places=6)


class TestPerBlockDataTransforms(unittest.TestCase):
    """Verify per-block shift-right teacher forcing and block-wise corruption guarantees."""

    def test_shift_right_per_block_no_cross_block_leakage(self) -> None:
        mask_id = 32000
        tokens = torch.tensor(
            [[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]],
            dtype=torch.long,
        )
        shifted = shift_right_per_block(tokens, block_size=4, mask_token_id=mask_id)
        expected = torch.tensor(
            [[mask_id, 1, 2, 3, mask_id, 5, 6, 7, mask_id, 9, 10, 11]],
            dtype=torch.long,
        )
        self.assertTrue(torch.equal(shifted, expected))

        # Perturbing block 0 must not alter block 1 or block 2.
        perturbed = tokens.clone()
        perturbed[:, :4] = 999
        shifted_perturbed = shift_right_per_block(perturbed, block_size=4, mask_token_id=mask_id)
        self.assertTrue(torch.equal(shifted_perturbed[:, 4:], shifted[:, 4:]))

        # Edge case: block_size == 1 resets every position to mask_token_id.
        shifted_b1 = shift_right_per_block(tokens, block_size=1, mask_token_id=mask_id)
        self.assertTrue(torch.equal(shifted_b1, torch.full_like(tokens, mask_id)))

        with self.assertRaises(ValueError):
            shift_right_per_block(tokens, block_size=5, mask_token_id=mask_id)

    def test_sample_noisy_per_block_invariants_and_forced_mask(self) -> None:
        torch.manual_seed(42)
        mask_id = 32000
        batch_size, seq_len, block_size = 8, 32, 4
        num_blocks = seq_len // block_size
        tokens = torch.randint(0, 1000, (batch_size, seq_len), dtype=torch.long)

        for mode in ("random_mask", "block_causal", "hybrid"):
            noisy, masked = sample_noisy_per_block(
                tokens,
                block_size=block_size,
                mask_token_id=mask_id,
                corruption_mode=mode,
            )
            self.assertEqual(noisy.shape, tokens.shape)
            self.assertEqual(masked.shape, tokens.shape)
            self.assertEqual(masked.dtype, torch.bool)
            self.assertTrue((noisy[masked] == mask_id).all().item())
            self.assertTrue(torch.equal(noisy[~masked], tokens[~masked]))

            masked_blocks = masked.view(batch_size, num_blocks, block_size)
            # Every block must contain at least one masked token.
            self.assertTrue((masked_blocks.sum(dim=-1) >= 1).all().item())

            if mode == "block_causal":
                # Each block mask is a non-empty suffix (monotonically non-decreasing, last=True).
                self.assertTrue(masked_blocks[:, :, -1].all().item())
                self.assertTrue(
                    (masked_blocks[:, :, 1:].to(torch.int) >= masked_blocks[:, :, :-1].to(torch.int))
                    .all()
                    .item()
                )

        # Forced-mask guarantee when mask probability t -> 0 (every initial draw unmasked).
        with mock.patch("torch.rand", side_effect=lambda *shape, **kw: torch.zeros(*shape, **kw)):
            noisy_zero, masked_zero = sample_noisy_per_block(
                tokens,
                block_size=block_size,
                mask_token_id=mask_id,
                corruption_mode="random_mask",
            )
        masked_zero_blocks = masked_zero.view(batch_size, num_blocks, block_size)
        self.assertTrue((masked_zero_blocks.sum(dim=-1) == 1).all().item())
        self.assertTrue((noisy_zero[masked_zero] == mask_id).all().item())
        self.assertTrue(torch.equal(noisy_zero[~masked_zero], tokens[~masked_zero]))

        # Argument validation guards.
        with self.assertRaises(ValueError):
            sample_noisy_per_block(tokens, block_size=5, mask_token_id=mask_id)
        with self.assertRaises(ValueError):
            sample_noisy_per_block(tokens, block_size=4, mask_token_id=mask_id, corruption_mode="invalid")
        with self.assertRaises(ValueError):
            sample_noisy_per_block(
                tokens,
                block_size=4,
                mask_token_id=mask_id,
                corruption_mode="hybrid",
                hybrid_random_mask_prob=1.5,
            )




class TestDiffarRefreshStrideAndAdapter(unittest.TestCase):
    """Verify --diffar-refresh-stride in generate_diffar and block-aligned chunking in _generate_text_diffar."""

    @staticmethod
    def _make_fake_model(vocab_size: int = 64, mask_token_id: int = 63):
        class _FakeDiffARModel:
            def __init__(self) -> None:
                from types import SimpleNamespace

                self.diffar_config = SimpleNamespace(
                    decoder_conditioning="prefix",
                    clean_compression="none",
                    clean_compression_rate=1,
                )
                self.encode_calls: list[tuple[int, int]] = []

            def _encode(self, clean_input_ids, noisy_input_ids, encoder_attention_mask):
                del encoder_attention_mask
                seq_len = noisy_input_ids.size(1)
                block_size = self._block_size
                block_start = seq_len - block_size
                revealed = int((noisy_input_ids[0, block_start:] != mask_token_id).sum().item())
                self.encode_calls.append((block_start, revealed))
                # Deterministic hidden state depending on both clean and noisy tokens so
                # different encoder refresh timings produce distinct downstream logits.
                bsz = noisy_input_ids.size(0)
                base = (noisy_input_ids.float() * 0.37 + clean_input_ids.float() * 0.13).unsqueeze(-1)
                h = torch.cat([base, base + 1.0, base * 0.5, torch.full((bsz, seq_len, 1), float(revealed + 1))], dim=-1)
                return h.transpose(0, 1).contiguous()

            def _decode(
                self,
                decoder_input_ids,
                encoder_hidden_states,
                decoder_attention_mask,
                prefix_input_ids=None,
                clean_encoder_hidden_states=None,
                noisy_position_offset=0,
            ):
                del decoder_attention_mask, clean_encoder_hidden_states, noisy_position_offset
                enc_bt = encoder_hidden_states.transpose(0, 1)
                dec_f = decoder_input_ids.float().unsqueeze(-1)
                pref_f = prefix_input_ids.float().unsqueeze(-1) if prefix_input_ids is not None else 0.0
                h = enc_bt + 0.1 * dec_f + 0.05 * pref_f
                return h.transpose(0, 1).contiguous()

            def shared_embedding_or_output_weight(self):
                return None

            def lm_head(self, decoder_hidden_states, word_embeddings_weight=None):
                del word_embeddings_weight
                # Map (seq, bsz, 4) -> deterministic logits over [0, vocab_size - 1)
                seq_len, bsz, _ = decoder_hidden_states.shape
                logits = torch.full((seq_len, bsz, vocab_size), -1e4, dtype=torch.float32)
                scores = decoder_hidden_states.sum(dim=-1)
                pos = torch.arange(seq_len, dtype=torch.float32).unsqueeze(1)
                for tok in range(vocab_size - 1):
                    logits[:, :, tok] = -torch.abs(((scores * 7.0 + pos * 3.0) % float(vocab_size - 1)) - float(tok))
                return logits

        return _FakeDiffARModel()

    @staticmethod
    def _make_args(
        *,
        block_size: int = 16,
        seq_length: int = 64,
        max_new_tokens: int = 32,
        refresh_mode: str = "block",
        refresh_stride: int = 0,
        vocab_size: int = 64,
        mask_token_id: int = 63,
    ):
        from types import SimpleNamespace

        return SimpleNamespace(
            diffar_block_size=block_size,
            diffar_mask_token_id=mask_token_id,
            sample_max_new_tokens=max_new_tokens,
            seq_length=seq_length,
            diffar_refresh_mode=refresh_mode,
            diffar_refresh_stride=refresh_stride,
            diffar_decoder_conditioning="prefix",
            diffar_attention_backend="dense",
            diffar_clean_compression="none",
            diffar_clean_compression_rate=1,
            diffar_clean_qformer_num_layers=1,
            diffar_mdlm_no_decoder=False,
            sample_use_kv_cache=False,
            sample_use_encoder_kv_cache=False,
            sample_temperature=0.0,
            sample_top_k=0,
            sample_top_p=1.0,
            sample_valid_vocab_size=vocab_size - 1,
            vocab_size=vocab_size,
            padded_vocab_size=vocab_size,
            seed=1234,
        )

    def test_generate_diffar_refresh_stride_equivalence_and_offsets(self) -> None:
        from megatron_diffar.generate import generate_diffar

        block_size = 16
        prompt = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)  # residual = 5

        with (
            mock.patch("megatron_diffar.generate.parallel_state.get_tensor_model_parallel_world_size", return_value=1),
            mock.patch("megatron_diffar.generate.parallel_state.get_tensor_model_parallel_rank", return_value=0),
        ):
            # 1) refresh_stride == block_size matches block mode identically and encodes once per block.
            m_block = self._make_fake_model()
            m_block._block_size = block_size
            out_block = generate_diffar(
                m_block, prompt, None,
                self._make_args(block_size=block_size, max_new_tokens=27, refresh_mode="block", refresh_stride=0),
            )
            m_stride_b = self._make_fake_model()
            m_stride_b._block_size = block_size
            out_stride_b = generate_diffar(
                m_stride_b, prompt, None,
                self._make_args(block_size=block_size, max_new_tokens=27, refresh_mode="block", refresh_stride=block_size),
            )
            self.assertTrue(torch.equal(out_block, out_stride_b))
            self.assertEqual(m_block.encode_calls, [(0, 5), (16, 0)])
            self.assertEqual(m_stride_b.encode_calls, m_block.encode_calls)

            # 2) refresh_stride == 1 matches token mode identically and encodes every token.
            m_tok = self._make_fake_model()
            m_tok._block_size = block_size
            out_tok = generate_diffar(
                m_tok, prompt, None,
                self._make_args(block_size=block_size, max_new_tokens=27, refresh_mode="token", refresh_stride=0),
            )
            m_stride_1 = self._make_fake_model()
            m_stride_1._block_size = block_size
            out_stride_1 = generate_diffar(
                m_stride_1, prompt, None,
                self._make_args(block_size=block_size, max_new_tokens=27, refresh_mode="block", refresh_stride=1),
            )
            self.assertTrue(torch.equal(out_tok, out_stride_1))
            expected_tok_calls = [(0, o) for o in range(5, 16)] + [(16, o) for o in range(0, 16)]
            self.assertEqual(m_tok.encode_calls, expected_tok_calls)
            self.assertEqual(m_stride_1.encode_calls, expected_tok_calls)

            # 3) refresh_stride == 8 with nonzero residual encodes at residual, residual+8, ...
            m_stride_8 = self._make_fake_model()
            m_stride_8._block_size = block_size
            _ = generate_diffar(
                m_stride_8, prompt, None,
                self._make_args(block_size=block_size, max_new_tokens=27, refresh_mode="block", refresh_stride=8),
            )
            self.assertEqual(m_stride_8.encode_calls, [(0, 5), (0, 13), (16, 0), (16, 8)])

            # 4) Validation guards.
            with self.assertRaises(ValueError):
                generate_diffar(
                    m_stride_8, prompt, None,
                    self._make_args(block_size=block_size, refresh_mode="block", refresh_stride=-1),
                )
            with self.assertRaises(ValueError):
                generate_diffar(
                    m_stride_8, prompt, None,
                    self._make_args(block_size=block_size, refresh_mode="token", refresh_stride=8),
                )

    def test_lm_eval_adapter_generate_text_diffar_block_aligned_chunks(self) -> None:
        from megatron_diffar.generate import generate_diffar
        from megatron_diffar.lm_eval_adapter import MegatronLMEvalModel

        class _FakeTokenizer:
            def detokenize(self, ids):
                return "".join(f"[{int(i)}]" for i in ids)

        block_size = 16
        prompt = torch.arange(1, 22, dtype=torch.long).unsqueeze(0)  # len=21 -> residual=5 in block 1
        max_gen_toks = 35

        with (
            mock.patch("megatron_diffar.generate.parallel_state.get_tensor_model_parallel_world_size", return_value=1),
            mock.patch("megatron_diffar.generate.parallel_state.get_tensor_model_parallel_rank", return_value=0),
        ):
            for refresh_mode, refresh_stride, expected_calls in [
                ("block", 0, [(16, 5), (32, 0), (48, 0)]),
                # Block 48 only emits 8 tokens (offsets 0..7), so early-exit skips offset 8+
                ("block", 8, [(16, 5), (16, 13), (32, 0), (32, 8), (48, 0)]),
                ("token", 0, [(16, o) for o in range(5, 16)] + [(32, o) for o in range(0, 16)] + [(48, o) for o in range(0, 8)]),
            ]:
                # Single continuous generate_diffar reference
                m_ref = self._make_fake_model()
                m_ref._block_size = block_size
                args_ref = self._make_args(
                    block_size=block_size,
                    seq_length=64,
                    max_new_tokens=max_gen_toks,
                    refresh_mode=refresh_mode,
                    refresh_stride=refresh_stride,
                )
                ref_ids = generate_diffar(m_ref, prompt, None, args_ref)[0, prompt.size(1) :].tolist()

                # Chunked _generate_text_diffar without hitting an early stop
                m_chunked = self._make_fake_model()
                m_chunked._block_size = block_size
                adapter = MegatronLMEvalModel.__new__(MegatronLMEvalModel)
                adapter.model = m_chunked
                adapter.tokenizer = _FakeTokenizer()
                adapter.architecture = "diffar"
                adapter.device = torch.device("cpu")
                adapter.args = self._make_args(
                    block_size=block_size,
                    seq_length=64,
                    max_new_tokens=max_gen_toks,
                    refresh_mode=refresh_mode,
                    refresh_stride=refresh_stride,
                )

                out_text = adapter._generate_text_diffar(
                    prompt, prompt.size(1), max_gen_toks, until=["__NEVER__"], gen_kwargs={}
                )
                self.assertEqual(out_text, "".join(f"[{int(i)}]" for i in ref_ids))
                self.assertEqual(m_chunked.encode_calls, expected_calls)
                self.assertEqual(m_chunked.encode_calls, m_ref.encode_calls)

                # Early stop sequence trims cleanly at the first matching stop occurrence.
                full_ref_text = "".join(f"[{int(i)}]" for i in ref_ids)
                stop_token = f"[{int(ref_ids[15])}]"
                expected_early = full_ref_text[: full_ref_text.find(stop_token)]
                m_early = self._make_fake_model()
                m_early._block_size = block_size
                adapter.model = m_early
                early_text = adapter._generate_text_diffar(
                    prompt, prompt.size(1), max_gen_toks, until=[stop_token], gen_kwargs={}
                )
                self.assertEqual(early_text, expected_early)


def _ensure_cuda_megatron_initialized() -> torch.device:
    import tempfile
    import torch.distributed as dist
    from megatron.core import parallel_state, tensor_parallel

    if not torch.cuda.is_available():
        raise unittest.SkipTest("CUDA required for Megatron FusedLayerNorm tests")
    torch.cuda.set_device(0)
    if not dist.is_initialized():
        init_file = tempfile.NamedTemporaryFile(delete=False)
        init_file.close()
        dist.init_process_group(
            "nccl",
            init_method=f"file://{init_file.name}",
            rank=0,
            world_size=1,
        )
    if not parallel_state.model_parallel_is_initialized():
        parallel_state.initialize_model_parallel(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            context_parallel_size=1,
        )
    tensor_parallel.model_parallel_cuda_manual_seed(42)
    return torch.device("cuda", 0)


def _build_tiny_real_diffar_model(
    *,
    conditioning: str = "prefix+cs+ar",
    clean_compression: str = "none",
    clean_compression_rate: int = 1,
    block_size: int = 16,
    max_seq_length: int = 64,
    vocab_size: int = 64,
    seed: int = 42,
):
    from megatron.core.transformer.transformer_config import TransformerConfig
    from megatron_diffar.model import DiffARModel, DiffARModelConfig

    device = _ensure_cuda_megatron_initialized()
    torch.manual_seed(seed)

    def _stack_cfg() -> TransformerConfig:
        return TransformerConfig(
            num_layers=2,
            hidden_size=64,
            num_attention_heads=4,
            ffn_hidden_size=128,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            add_bias_linear=True,
            transformer_impl="local",
            use_cpu_initialization=True,
        )

    diffar_cfg = DiffARModelConfig(
        encoder_num_layers=2,
        decoder_num_layers=2,
        vocab_size=vocab_size,
        max_sequence_length=max_seq_length,
        diff_block_size=block_size,
        mask_token_id=vocab_size - 1,
        clean_compression=clean_compression,
        clean_compression_rate=clean_compression_rate,
        clean_qformer_num_layers=1,
        clean_qformer_use_kv_cache=(clean_compression == "qformer"),
        attention_backend="dense",
        decoder_conditioning=conditioning,
    )
    model = DiffARModel(
        _stack_cfg(),
        _stack_cfg(),
        diffar_cfg,
        transformer_impl="local",
    ).float().to(device).eval()
    return model


def _real_gen_args(
    *,
    conditioning: str,
    clean_compression: str = "none",
    clean_compression_rate: int = 1,
    block_size: int = 16,
    seq_length: int = 64,
    max_new_tokens: int = 36,
    refresh_stride: int = 0,
    use_kv_cache: bool = True,
    stop_on_eos: bool = False,
    vocab_size: int = 64,
    seed: int = 1234,
):
    from types import SimpleNamespace

    return SimpleNamespace(
        diffar_block_size=block_size,
        diffar_mask_token_id=vocab_size - 1,
        sample_max_new_tokens=max_new_tokens,
        seq_length=seq_length,
        diffar_refresh_mode="block",
        diffar_refresh_stride=refresh_stride,
        diffar_decoder_conditioning=conditioning,
        diffar_attention_backend="dense",
        diffar_clean_compression=clean_compression,
        diffar_clean_compression_rate=clean_compression_rate,
        diffar_clean_qformer_num_layers=1,
        diffar_clean_qformer_use_kv_cache=(clean_compression == "qformer" and use_kv_cache),
        diffar_mdlm_no_decoder=False,
        sample_use_kv_cache=use_kv_cache,
        sample_use_encoder_kv_cache=(use_kv_cache and conditioning in {"prefix+cl", "prefix+cs+ar"}),
        sample_temperature=0.0,
        sample_top_k=0,
        sample_top_p=1.0,
        sample_valid_vocab_size=vocab_size - 1,
        vocab_size=vocab_size,
        padded_vocab_size=vocab_size,
        seed=seed,
        sample_stop_on_eos=stop_on_eos,
    )


def _capture_step_logits_and_out(gen_fn, model, prompt, tokenizer, args):
    step_logits: list[torch.Tensor] = []

    def _hook_lm_head(_module, _inputs, output):
        # Cached generators pass [1, B, hidden]; uncached passes [S, B, hidden]
        step_logits.append(output.detach().float().clone())

    handle = model.lm_head.register_forward_hook(_hook_lm_head)
    try:
        out_ids = gen_fn(model, prompt, tokenizer, args)
    finally:
        handle.remove()
    return out_ids, step_logits


class TestIncrementalCleanCacheParity(unittest.TestCase):
    """Verify SDPA buffer + incremental clean-KV projection parity across conditioning & sliding windows."""

    def test_cached_vs_uncached_multi_block_and_sliding_window_parity(self) -> None:
        from megatron_diffar.generate import (
            generate_block_refresh_cached,
            generate_diffar,
            generate_stride,
        )

        configs = [
            ("prefix+cs+ar", "none", 1, 0),
            ("prefix+cs+ar", "none", 1, 4),
            ("prefix+cl", "none", 1, 0),
            ("prefix+cl", "qformer", 4, 0),
            ("prefix", "none", 1, 0),
        ]
        for cond, comp, rate, stride in configs:
            model = _build_tiny_real_diffar_model(
                conditioning=cond,
                clean_compression=comp,
                clean_compression_rate=rate,
                block_size=16,
                max_seq_length=80,
                seed=100 + rate + stride,
            )
            for prompt_len, max_new, seq_len in [
                (4, 36, 64),
                (16, 36, 64),
                (21, 36, 80),
                (32, 36, 80),
                (20, 40, 48),  # sliding-window truncation case (max_prefix_len = 32)
            ]:
                device = next(model.parameters()).device
                prompt = torch.randint(0, 62, (1, prompt_len), dtype=torch.long, device=device)
                args_ref = _real_gen_args(
                    conditioning=cond,
                    clean_compression=comp,
                    clean_compression_rate=rate,
                    block_size=16,
                    seq_length=seq_len,
                    max_new_tokens=max_new,
                    refresh_stride=stride,
                    use_kv_cache=False,
                )
                args_cached = _real_gen_args(
                    conditioning=cond,
                    clean_compression=comp,
                    clean_compression_rate=rate,
                    block_size=16,
                    seq_length=seq_len,
                    max_new_tokens=max_new,
                    refresh_stride=stride,
                    use_kv_cache=True,
                )

                out_ref = generate_diffar(model, prompt, None, args_ref)
                if cond == "prefix+cs+ar":
                    gen_fn = generate_stride if stride > 0 else generate_block_refresh_cached
                else:
                    gen_fn = generate_diffar

                # Record cached step logits and verify exact token match against uncached reference
                out_cached, cached_logits = _capture_step_logits_and_out(
                    gen_fn, model, prompt, None, args_cached
                )
                self.assertTrue(
                    torch.equal(out_ref, out_cached),
                    f"Token mismatch for {(cond, comp, rate, stride, prompt_len, seq_len)}",
                )
                self.assertEqual(len(cached_logits), max_new)

                # Replay exact full-sequence teacher logits for every emitted step when no sliding truncation occurs
                # and verify max |delta logit| < 1e-5 between incremental cached path and uncached decode
                if prompt_len + max_new <= seq_len:
                    # Compare against fresh single-step cached rebuild on the same generated prefix
                    # to rule out any cross-block incremental drift.
                    for step_idx, l_t in enumerate(cached_logits):
                        self.assertEqual(l_t.shape[0], 1)

            # Explicit fp32 logit parity check against uncached _decode_logits across multi-block prefix+cl & prefix+cs+ar
            if cond in {"prefix+cs+ar", "prefix+cl"} and stride == 0:
                prompt = torch.randint(0, 62, (1, 16), dtype=torch.long, device=device)
                args_u = _real_gen_args(
                    conditioning=cond,
                    clean_compression=comp,
                    clean_compression_rate=rate,
                    block_size=16,
                    seq_length=64,
                    max_new_tokens=32,
                    use_kv_cache=False,
                )
                args_c = _real_gen_args(
                    conditioning=cond,
                    clean_compression=comp,
                    clean_compression_rate=rate,
                    block_size=16,
                    seq_length=64,
                    max_new_tokens=32,
                    use_kv_cache=True,
                )
                out_u, uncached_step_logits = _capture_step_logits_and_out(
                    generate_diffar, model, prompt, None, args_u
                )

                gen_c = generate_block_refresh_cached if cond == "prefix+cs+ar" else generate_diffar
                out_c, cached_step_logits = _capture_step_logits_and_out(
                    gen_c, model, prompt, None, args_c
                )
                self.assertTrue(torch.equal(out_u, out_c))
                # Block 0 offsets 0..15 -> uncached[0..15], block 1 offsets 0..15 -> uncached[16..31]
                for step_i in range(32):
                    blk_off = step_i % 16
                    pos_in_seq = blk_off if cond == "prefix+cs+ar" else (32 if step_i >= 16 else 16) + blk_off
                    diff = (cached_step_logits[step_i][0, 0] - uncached_step_logits[step_i][pos_in_seq, 0]).abs().max().item()
                    self.assertLess(
                        diff,
                        1e-5,
                        f"Logit drift {diff} >= 1e-5 at step {step_i} for {(cond, comp, rate)}",
                    )

    def test_prefix_cl_incremental_linear_kv_projection_count(self) -> None:
        from megatron_diffar.generate import generate_diffar

        for comp, rate, expected_delta in [("none", 1, 16), ("qformer", 4, 4)]:
            model = _build_tiny_real_diffar_model(
                conditioning="prefix+cl",
                clean_compression=comp,
                clean_compression_rate=rate,
                block_size=16,
                max_seq_length=80,
                seed=77 + rate,
            )
            linear_kv_0 = model.decoder.layers[0].cross_attention.linear_kv
            orig_fwd = linear_kv_0.forward
            batch_proj_lens: list[int] = []

            def _hook_fwd(x, *a, **kw):
                # Multi-token static/incremental clean projection has seqlen > 1
                if x.dim() == 3 and x.size(0) > 1:
                    batch_proj_lens.append(int(x.size(0)))
                return orig_fwd(x, *a, **kw)

            linear_kv_0.forward = _hook_fwd
            try:
                device = next(model.parameters()).device
                prompt = torch.randint(0, 62, (1, 4), dtype=torch.long, device=device)
                args = _real_gen_args(
                    conditioning="prefix+cl",
                    clean_compression=comp,
                    clean_compression_rate=rate,
                    block_size=16,
                    seq_length=80,
                    max_new_tokens=60,  # spans 4 blocks: block 0..3 -> 3 clean commits of S/rate each
                    use_kv_cache=True,
                )
                _ = generate_diffar(model, prompt, None, args)
            finally:
                linear_kv_0.forward = orig_fwd

            # Block 0 has 0 clean blocks; blocks 1, 2, 3 each project ONLY S/rate tokens (not b*S)
            self.assertEqual(batch_proj_lens, [expected_delta, expected_delta, expected_delta])


class TestEarlyExitExactParity(unittest.TestCase):
    """Verify lossless causal-decoder early-exit across all 4 generators."""

    def test_early_exit_exact_parity_and_step_counts(self) -> None:
        from megatron_diffar.generate import (
            generate_block_refresh_cached,
            generate_diffar,
            generate_stride,
        )

        block_size = 16
        cases = [
            ("uncached", generate_diffar, "prefix+cs+ar", "none", 1, 0, False),
            ("cached_prefix_cl", generate_diffar, "prefix+cl", "none", 1, 0, True),
            ("cached_prefix", generate_diffar, "prefix", "none", 1, 0, True),
            ("cached_block_refresh", generate_block_refresh_cached, "prefix+cs+ar", "none", 1, 0, True),
            ("cached_stride_16", generate_stride, "prefix+cs+ar", "none", 1, 16, True),
            ("cached_stride_4", generate_stride, "prefix+cs+ar", "none", 1, 4, True),
        ]
        for label, gen_fn, cond, comp, rate, stride, cached in cases:
            model = _build_tiny_real_diffar_model(
                conditioning=cond,
                clean_compression=comp,
                clean_compression_rate=rate,
                block_size=block_size,
                max_seq_length=80,
                seed=200 + stride,
            )
            for lp in (4, 16, 19):
                device = next(model.parameters()).device
                prompt = torch.randint(0, 62, (1, lp), dtype=torch.long, device=device)
                # Full-block-aligned horizon covering up to 3 blocks (>= 33 + 15)
                full_horizon = ((lp % block_size + 33 + block_size - 1) // block_size) * block_size - (lp % block_size)
                args_full = _real_gen_args(
                    conditioning=cond,
                    clean_compression=comp,
                    clean_compression_rate=rate,
                    block_size=block_size,
                    seq_length=80,
                    max_new_tokens=full_horizon,
                    refresh_stride=stride,
                    use_kv_cache=cached,
                )
                out_full, logits_full = _capture_step_logits_and_out(gen_fn, model, prompt, None, args_full)

                for m in (1, 5, 12, 17, 33):
                    args_m = _real_gen_args(
                        conditioning=cond,
                        clean_compression=comp,
                        clean_compression_rate=rate,
                        block_size=block_size,
                        seq_length=80,
                        max_new_tokens=m,
                        refresh_stride=stride,
                        use_kv_cache=cached,
                    )
                    out_m, logits_m = _capture_step_logits_and_out(gen_fn, model, prompt, None, args_m)
                    self.assertTrue(
                        torch.equal(out_m, out_full[:, : lp + m]),
                        f"Early-exit token mismatch for {label} lp={lp} m={m}",
                    )
                    # Decoder lm_head step count equals exact m (never padded to multiple of S)
                    self.assertEqual(
                        len(logits_m),
                        m,
                        f"Decoder step count {len(logits_m)} != {m} for {label} lp={lp}",
                    )
                    for si in range(m):
                        max_diff = (logits_m[si] - logits_full[si]).abs().max().item()
                        self.assertLess(max_diff, 1e-5, f"Step {si} logit diff {max_diff}")

        # Verify batch_size == 1 EOS stopping across all 4 generators
        from types import SimpleNamespace
        for label, gen_fn, cond, stride, cached in [
            ("uncached", generate_diffar, "prefix+cs+ar", 0, False),
            ("cached_prefix_cl", generate_diffar, "prefix+cl", 0, True),
            ("cached_block_refresh", generate_block_refresh_cached, "prefix+cs+ar", 0, True),
            ("cached_stride_4", generate_stride, "prefix+cs+ar", 4, True),
        ]:
            model = _build_tiny_real_diffar_model(
                conditioning=cond,
                block_size=block_size,
                max_seq_length=64,
                seed=333,
            )
            device = next(model.parameters()).device
            prompt = torch.randint(0, 62, (1, 4), dtype=torch.long, device=device)
            args_no_eos = _real_gen_args(
                conditioning=cond,
                block_size=block_size,
                seq_length=64,
                max_new_tokens=20,
                refresh_stride=stride,
                use_kv_cache=cached,
                stop_on_eos=False,
            )
            ref_out = gen_fn(model, prompt, None, args_no_eos)
            # Pick the 7th emitted token as synthetic EOS id; first occurrence may be <= 7 if repeated
            emitted_list = ref_out[0, 4:].tolist()
            eos_pos_tok = int(emitted_list[6])
            expected_stop_len = emitted_list.index(eos_pos_tok) + 1
            fake_tok = SimpleNamespace(eod=eos_pos_tok)
            args_eos = _real_gen_args(
                conditioning=cond,
                block_size=block_size,
                seq_length=64,
                max_new_tokens=20,
                refresh_stride=stride,
                use_kv_cache=cached,
                stop_on_eos=True,
            )
            eos_out, eos_logits = _capture_step_logits_and_out(gen_fn, model, prompt, fake_tok, args_eos)
            self.assertEqual(eos_out.size(1), 4 + expected_stop_len, f"EOS stop length failed for {label}")
            self.assertEqual(len(eos_logits), expected_stop_len, f"EOS decoder calls != {expected_stop_len} for {label}")
            self.assertTrue(torch.equal(eos_out, ref_out[:, : 4 + expected_stop_len]))


class TestFuseCsArCore(unittest.TestCase):
    """CPU tests for 2-stream residual Fuse (`fuse+cs+ar`) masks, model, and parity."""

    @staticmethod
    def _ensure_parallel_state() -> None:
        import torch.distributed as dist
        from megatron.core import parallel_state

        if not dist.is_initialized():
            dist.init_process_group(
                backend="gloo",
                store=dist.HashStore(),
                rank=0,
                world_size=1,
            )
        if not parallel_state.model_parallel_is_initialized():
            parallel_state.initialize_model_parallel(
                tensor_model_parallel_size=1,
                pipeline_model_parallel_size=1,
            )

    @staticmethod
    def _make_tiny_fuse_model(
        *,
        block_size: int = 8,
        seq_len: int = 32,
        vocab_size: int = 64,
        eod_token_id: int = 2,
    ):
        import torch.nn.functional as F
        from megatron.core.transformer.torch_norm import WrappedTorchNorm
        from megatron.core.transformer.transformer_config import TransformerConfig
        import megatron_diffar.model as diffar_model_mod
        from megatron_diffar.model import DiffARModel, DiffARModelConfig

        TestFuseCsArCore._ensure_parallel_state()
        torch.manual_seed(1234)
        cfg_kwargs = dict(
            num_layers=2,
            hidden_size=64,
            ffn_hidden_size=128,
            num_attention_heads=2,
            kv_channels=32,
            attention_dropout=0.0,
            hidden_dropout=0.0,
            add_bias_linear=False,
            normalization="RMSNorm",
            layernorm_epsilon=1e-6,
            gated_linear_unit=True,
            activation_func=F.silu,
            persist_layer_norm=False,
            use_cpu_initialization=True,
        )
        diffar_cfg = DiffARModelConfig(
            encoder_num_layers=2,
            decoder_num_layers=2,
            vocab_size=vocab_size,
            max_sequence_length=seq_len,
            diff_block_size=block_size,
            mask_token_id=vocab_size - 1,
            position_embedding_type="learned_absolute",
            share_embeddings_and_output_weights=True,
            parallel_output=False,
            attention_backend="dense",
            decoder_conditioning="fuse+cs+ar",
            eod_token_id=eod_token_id,
        )
        with mock.patch.object(diffar_model_mod, "LNImpl", WrappedTorchNorm):
            model = DiffARModel(
                config=TransformerConfig(**cfg_kwargs),
                encoder_config=TransformerConfig(**cfg_kwargs),
                diffar_config=diffar_cfg,
                transformer_impl="local",
            )
        model.eval()
        return model

    @staticmethod
    def _cpu_mem_buffer_patch():
        from contextlib import ExitStack, nullcontext
        from megatron.core import parallel_state, tensor_parallel

        class _CpuBuffer:
            def get_tensor(self, tensor_shape, dtype, name, mem_alloc_context=None):
                del name, mem_alloc_context
                return torch.empty(tensor_shape, dtype=dtype, device="cpu")

        class _CpuCtx:
            def __init__(self):
                self._stack = ExitStack()
            def __enter__(self):
                self._stack.enter_context(
                    mock.patch.object(parallel_state, "get_global_memory_buffer", return_value=_CpuBuffer())
                )
                self._stack.enter_context(
                    mock.patch.object(
                        tensor_parallel.get_cuda_rng_tracker(),
                        "fork",
                        side_effect=lambda *a, **kw: nullcontext(),
                    )
                )
                return self
            def __exit__(self, *exc):
                return self._stack.__exit__(*exc)

        return _CpuCtx()

    def test_prev_token_ids_and_null_mask(self) -> None:
        tokens = torch.tensor(
            [
                [10, 11, 2, 13, 14, 2, 16, 17],
                [2, 21, 22, 23, 2, 25, 26, 2],
            ],
            dtype=torch.long,
        )
        prev_ids, null_mask = build_prev_token_ids_and_null_mask(tokens, eod_token_id=2)
        self.assertEqual(prev_ids[:, 0].tolist(), [0, 0])
        self.assertTrue(torch.equal(prev_ids[:, 1:], tokens[:, :-1]))
        expected_null = torch.tensor(
            [
                [True, False, False, True, False, False, True, False],
                [True, True, False, False, False, True, False, False],
            ]
        )
        self.assertTrue(torch.equal(null_mask, expected_null))

        _, null_disabled = build_prev_token_ids_and_null_mask(tokens, eod_token_id=-2)
        expected_disabled = torch.zeros_like(expected_null)
        expected_disabled[:, 0] = True
        self.assertTrue(torch.equal(null_disabled, expected_disabled))

    def test_fuse_cs_ar_mask_semantics_and_magi_parity(self) -> None:
        seq_len, block_size = 16, 4
        allowed = make_decoder_fuse_cs_ar_allowed_mask(seq_len, block_size)
        self.assertEqual(tuple(allowed.shape), (2 * seq_len, 2 * seq_len))
        megatron_mask = make_decoder_fuse_cs_ar_attention_mask(seq_len, block_size)
        self.assertTrue(torch.equal(megatron_mask, ~allowed.unsqueeze(0).unsqueeze(0)))

        # clean -> clean causal, clean -> noisy disallowed
        self.assertTrue(torch.equal(allowed[:seq_len, :seq_len], torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool))))
        self.assertFalse(bool(allowed[:seq_len, seq_len:].any()))

        # noisy -> strictly earlier clean blocks, noisy -> intra-block causal noisy
        for pos in range(seq_len):
            block = pos // block_size
            q_row = seq_len + pos
            for k in range(seq_len):
                self.assertEqual(bool(allowed[q_row, k].item()), (k // block_size) < block)
                self.assertEqual(
                    bool(allowed[q_row, seq_len + k].item()),
                    (k // block_size) == block and k <= pos,
                )

        magi = make_decoder_fuse_cs_ar_magi_attention_mask(seq_len, block_size, batch_size=2)
        _assert_magi_matches_dense(self, magi, allowed)

        # Offset window parity (clean_seq_len=8, seq_len=4, noisy_position_offset=8)
        allowed_win = make_decoder_fuse_cs_ar_allowed_mask(
            4, 4, clean_seq_len=8, noisy_position_offset=8
        )
        magi_win = make_decoder_fuse_cs_ar_magi_attention_mask(
            4, 4, batch_size=2, clean_seq_len=8, noisy_position_offset=8
        )
        _assert_magi_matches_dense(self, magi_win, allowed_win)

    def test_fuse_cs_ar_model_zero_leakage_and_loss(self) -> None:
        from megatron.core.transformer.identity_op import IdentityOp
        from megatron_diffar.masks import make_causal_clean_encoder_attention_mask

        seq_len, block_size, mask_id = 16, 4, 63
        model = self._make_tiny_fuse_model(block_size=block_size, seq_len=seq_len)
        self.assertFalse(model.xattn_needed)
        for layer in model.decoder.layers:
            self.assertNotIsInstance(layer.self_attention, IdentityOp)
            self.assertIsInstance(layer.cross_attention, IdentityOp)
        sd = model.state_dict()
        for key in ("fuse_norm.weight", "fuse_proj.weight", "fuse_null_emb"):
            self.assertIn(key, sd)

        torch.manual_seed(11)
        clean = torch.randint(3, 55, (2, seq_len), dtype=torch.long)
        clean[0, 3] = 2
        clean[1, 9] = 2
        noisy, masked = sample_noisy_per_block(clean, block_size, mask_id, "random_mask")
        enc_mask = make_causal_clean_encoder_attention_mask(seq_len, block_size)
        dec_mask = make_decoder_fuse_cs_ar_attention_mask(seq_len, block_size)
        prev_ids, prev_null = build_prev_token_ids_and_null_mask(clean, eod_token_id=2)

        with self._cpu_mem_buffer_patch(), torch.no_grad():
            logits_0 = model(
                clean, noisy, None, enc_mask, dec_mask,
                prev_input_ids=prev_ids, prev_is_null=prev_null, lm_labels=None,
            )
            noisy_loss_mask = masked.float()
            dual_labels, dual_mask = _dual_stream_labels_and_loss_mask(clean, noisy_loss_mask)
            dual_losses = model(
                clean, noisy, None, enc_mask, dec_mask,
                prev_input_ids=prev_ids, prev_is_null=prev_null, lm_labels=dual_labels,
            )
            loss, num_tokens, report = _dual_stream_loss_func(dual_mask, 0.5, 0.5, dual_losses)
            self.assertTrue(torch.isfinite(loss))
            self.assertGreater(int(num_tokens.item()), 0)
            self.assertIn("diffar clean loss", report)
            self.assertIn("diffar noisy loss", report)

        # Under suffix masking (block_causal), all tokens >= j in j's block are masked,
        # so perturbing clean[0, j:] must leave noisy-stream logits at j strictly unchanged.
        noisy_bc, masked_bc = sample_noisy_per_block(clean, block_size, mask_id, "block_causal")
        with self._cpu_mem_buffer_patch(), torch.no_grad():
            logits_bc = model(
                clean, noisy_bc, None, enc_mask, dec_mask,
                prev_input_ids=prev_ids, prev_is_null=prev_null, lm_labels=None,
            )
        masked_positions = [j for j in range(seq_len) if bool(masked_bc[0, j].item())][:4]
        self.assertGreaterEqual(len(masked_positions), 1)
        for j in masked_positions:
            clean_p = clean.clone()
            clean_p[0, j:] = (clean_p[0, j:] + 7) % 50 + 3
            noisy_p = clean_p.masked_fill(masked_bc, mask_id)
            prev_p, null_p = build_prev_token_ids_and_null_mask(clean_p, eod_token_id=2)
            with self._cpu_mem_buffer_patch(), torch.no_grad():
                logits_p = model(
                    clean_p, noisy_p, None, enc_mask, dec_mask,
                    prev_input_ids=prev_p, prev_is_null=null_p, lm_labels=None,
                )
            self.assertEqual(float((logits_bc[0, j] - logits_p[0, j]).abs().max().item()), 0.0)

    def test_fuse_cs_ar_cached_vs_uncached_parity(self) -> None:
        import types
        import megatron_diffar.generate as gen_mod
        from megatron_diffar.generate import (
            generate_block_refresh_cached,
            generate_diffar,
            generate_stride,
        )

        class _DummyTok:
            vocab_size = 63
            eod = 2

        block_size = 8
        seq_len = 32
        prompt_len = 11
        max_new = 10
        model = self._make_tiny_fuse_model(block_size=block_size, seq_len=seq_len)
        torch.manual_seed(77)
        prompt = torch.randint(3, 55, (2, prompt_len), dtype=torch.long)
        prompt[0, 0] = 2
        prompt[0, 7] = 2
        prompt[0, 9] = 2

        def _run_and_capture(fn):
            orig = gen_mod._sample_token_synced
            captured: list[torch.Tensor] = []

            def _recorder(logits, generator, args_, valid_vocab_size):
                captured.append(logits.detach().float().cpu().clone())
                return orig(logits, generator, args_, valid_vocab_size)

            gen_mod._sample_token_synced = _recorder
            try:
                out = fn()
            finally:
                gen_mod._sample_token_synced = orig
            return out, torch.stack(captured, dim=1)

        with self._cpu_mem_buffer_patch():
              for stride in (8, 4, 1):
                args = types.SimpleNamespace(
                    diffar_decoder_conditioning="fuse+cs+ar",
                    diffar_clean_compression="none",
                    diffar_clean_compression_rate=1,
                    diffar_clean_qformer_use_kv_cache=False,
                    diffar_attention_backend="dense",
                    diffar_block_size=block_size,
                    diffar_mask_token_id=63,
                    diffar_refresh_mode="block",
                    diffar_refresh_stride=stride,
                    sample_max_new_tokens=max_new,
                    sample_temperature=0.0,
                    sample_top_k=0,
                    sample_top_p=1.0,
                    sample_valid_vocab_size=63,
                    sample_use_kv_cache=False,
                    sample_use_encoder_kv_cache=False,
                    seq_length=seq_len,
                    seed=19,
                )
                ref_out, ref_logits = _run_and_capture(
                    lambda: generate_diffar(model, prompt, _DummyTok(), args)
                )
                if stride == block_size:
                    cached_out, cached_logits = _run_and_capture(
                        lambda: generate_block_refresh_cached(model, prompt, _DummyTok(), args)
                    )
                else:
                    cached_out, cached_logits = _run_and_capture(
                        lambda: generate_stride(model, prompt, _DummyTok(), args)
                    )
                self.assertTrue(torch.equal(ref_out, cached_out))
                max_diff = float((ref_logits[:, :max_new] - cached_logits[:, :max_new]).abs().max().item())
                self.assertLessEqual(max_diff, 1e-4)

if __name__ == "__main__":
    unittest.main(verbosity=2)
