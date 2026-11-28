"""Unit tests for APCCS self-correction training helpers."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from megatron_e2d2.masks import (
    make_decoder_causal_clean_stream_attention_mask,
    make_decoder_causal_clean_stream_bidirectional_attention_mask,
)
from megatron_e2d2.pretrain_e2d2_ar import (
    _apccs_balanced_denoise_mean,
    _causal_clean_stream_correction_loss_func,
    _compute_y_pred,
    _get_corrector_decoder_mask,
    _mask_invalid_vocab_parallel_logits,
    _split_apccs_loss_mask,
)


class TestApccsCorrectorMask(unittest.TestCase):
    def test_dense_corrector_mask_matches_factory_bidirectional(self):
        seq_len, block_size = 16, 4
        device = torch.device("cpu")
        expected = make_decoder_causal_clean_stream_bidirectional_attention_mask(
            seq_len, block_size, device=device
        )
        actual = _get_corrector_decoder_mask(
            seq_len,
            block_size,
            batch_size=2,
            device=device,
            backend="dense",
            decoder_conditioning="ar_prefix_with_causal_clean_stream",
            corrector_attention="bidirectional",
            clean_compression_rate=1,
        )
        self.assertTrue(torch.equal(actual, expected))

    def test_dense_corrector_mask_matches_factory_causal(self):
        seq_len, block_size = 16, 4
        device = torch.device("cpu")
        expected = make_decoder_causal_clean_stream_attention_mask(
            seq_len, block_size, device=device
        )
        actual = _get_corrector_decoder_mask(
            seq_len,
            block_size,
            batch_size=2,
            device=device,
            backend="dense",
            decoder_conditioning="ar_prefix_with_causal_clean_stream",
            corrector_attention="causal",
            clean_compression_rate=1,
        )
        self.assertTrue(torch.equal(actual, expected))


class TestApccsLossHelpers(unittest.TestCase):
    def test_split_apccs_loss_mask(self):
        loss_mask = torch.tensor([[1.0, 1.0, 0.0, 1.0, 1.0, 0.0]])
        clean_mask, noisy_mask, n_clean, n_noisy, n_total = _split_apccs_loss_mask(loss_mask)
        self.assertEqual(float(n_clean), 2.0)
        self.assertEqual(float(n_noisy), 2.0)
        self.assertEqual(float(n_total), 4.0)
        self.assertEqual(clean_mask.shape[1], 3)
        self.assertEqual(noisy_mask.shape[1], 3)

    def test_correction_loss_backward_scaling(self):
        seq_len = 4
        loss_mask = torch.ones(1, 2 * seq_len)
        loss_mask[:, seq_len - 1] = 0.0
        loss_mask[:, seq_len:] = torch.tensor([1.0, 1.0, 0.0, 0.0])

        denoise_losses = torch.ones(1, 2 * seq_len)
        correction_losses = torch.full((1, seq_len), 2.0)
        correction_token_weight = torch.ones(1, seq_len)

        _, _, n_clean, n_noisy, n_total = _split_apccs_loss_mask(loss_mask)
        denoise_losses_scaled = denoise_losses
        clean_losses = denoise_losses_scaled[:, :seq_len]
        noisy_losses = denoise_losses_scaled[:, seq_len:]
        clean_mask, noisy_mask, _, _, _ = _split_apccs_loss_mask(loss_mask)
        balanced_mean, _, _, _, _, _ = _apccs_balanced_denoise_mean(
            clean_losses, noisy_losses, clean_mask, noisy_mask, 1.0, 1.0
        )

        lam = 1.0
        loss, num_tokens, report = _causal_clean_stream_correction_loss_func(
            loss_mask,
            1.0,
            1.0,
            correction_token_weight,
            lam,
            (denoise_losses, correction_losses),
        )
        correction_mean = 2.0
        expected_backward = balanced_mean + lam * correction_mean * (n_noisy / n_total)
        actual_backward = loss / num_tokens.float()
        self.assertTrue(torch.allclose(actual_backward, expected_backward, rtol=1e-5, atol=1e-5))

        corr_num, corr_den = report["e2d2 correction loss"]
        self.assertAlmostEqual(float(corr_num / corr_den), correction_mean, places=5)


class TestYpredModes(unittest.TestCase):
    def _args(self):
        return SimpleNamespace(
            e2d2_mask_token_id=10,
            padded_vocab_size=12,
            vocab_size=12,
            e2d2_correction_prediction_mode="argmax",
            e2d2_correction_sample_temperature=1.0,
            seed=0,
        )

    @mock.patch("megatron_e2d2.pretrain_e2d2_ar.parallel_state.get_tensor_model_parallel_world_size", return_value=1)
    @mock.patch("megatron_e2d2.pretrain_e2d2_ar.parallel_state.get_tensor_model_parallel_rank", return_value=0)
    def test_argmax_picks_valid_token(self, _rank, _world):
        args = self._args()
        logits = torch.zeros(1, 3, 4)
        logits[0, 1, 2] = 5.0
        y_pred = _compute_y_pred(logits, args)
        self.assertEqual(int(y_pred[0, 1]), 2)

    @mock.patch("megatron_e2d2.pretrain_e2d2_ar.parallel_state.get_tensor_model_parallel_world_size", return_value=1)
    @mock.patch("megatron_e2d2.pretrain_e2d2_ar.parallel_state.get_tensor_model_parallel_rank", return_value=0)
    def test_categorical_sampling_is_deterministic_with_seed(self, _rank, _world):
        args = self._args()
        args.e2d2_correction_prediction_mode = "categorical_sampling"
        logits = torch.tensor([[[0.1, 3.0, 0.2, 0.0], [2.0, 0.1, 0.1, 0.0], [0.0, 0.0, 0.0, 4.0]]])
        gen = torch.Generator(device="cpu")
        gen.manual_seed(123)
        first = _compute_y_pred(logits, args, gen)
        gen.manual_seed(123)
        second = _compute_y_pred(logits, args, gen)
        self.assertTrue(torch.equal(first, second))
        self.assertTrue((first < args.e2d2_mask_token_id).all())

    @mock.patch("megatron_e2d2.pretrain_e2d2_ar.parallel_state.get_tensor_model_parallel_world_size", return_value=1)
    @mock.patch("megatron_e2d2.pretrain_e2d2_ar.parallel_state.get_tensor_model_parallel_rank", return_value=0)
    def test_mask_invalid_vocab_parallel_logits(self, _rank, _world):
        args = self._args()
        args.e2d2_mask_token_id = 3
        logits = torch.zeros(1, 2, 4)
        masked = _mask_invalid_vocab_parallel_logits(logits, args)
        self.assertEqual(masked[0, 0, 3], float("-inf"))
        self.assertEqual(masked[0, 0, 2], 0.0)


if __name__ == "__main__":
    unittest.main()
