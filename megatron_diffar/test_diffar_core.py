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

from megatron_diffar.data import sample_noisy_per_block, shift_right_per_block  # noqa: E402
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
