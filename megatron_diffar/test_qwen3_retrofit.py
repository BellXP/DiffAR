"""CPU verification gates for DiffAR v1.2 Qwen3-4B retrofit."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
MEGATRON_ROOT = PROJECT_ROOT / "third_party" / "Megatron-LM"
if MEGATRON_ROOT.is_dir() and str(MEGATRON_ROOT) not in sys.path:
    sys.path.insert(0, str(MEGATRON_ROOT))


from contextlib import contextmanager, nullcontext


@contextmanager
def _cpu_megatron_patch():
    from megatron.core import optimizer as megatron_opt_mod, tensor_parallel
    from megatron.core.optimizer import clip_grads as megatron_clip_mod
    from megatron.core.optimizer import optimizer as megatron_base_opt_mod

    orig_tensor = torch.tensor
    orig_zeros = torch.zeros
    orig_empty = torch.empty

    def _cpu_wrap(fn):
        def _inner(*args, **kwargs):
            dev = kwargs.get("device")
            if isinstance(dev, str) and dev.startswith("cuda"):
                kwargs["device"] = "cpu"
            elif isinstance(dev, torch.device) and dev.type == "cuda":
                kwargs["device"] = torch.device("cpu")
            return fn(*args, **kwargs)
        return _inner

    def _cpu_get_grad_norm_fp32(grads_for_norm, norm_type=2, grad_stats_parallel_group=None):
        if isinstance(grads_for_norm, torch.Tensor):
            grads_for_norm = [grads_for_norm]
        norm_type = float(norm_type)
        if not grads_for_norm:
            return 0.0
        if norm_type == float("inf"):
            val = torch.tensor([max(float(g.detach().abs().max()) for g in grads_for_norm)], dtype=torch.float32)
            if dist.is_initialized():
                dist.all_reduce(val, op=dist.ReduceOp.MAX, group=grad_stats_parallel_group)
            return float(val.item())
        accum = torch.zeros(1, dtype=torch.float32)
        for g in grads_for_norm:
            accum += g.detach().float().norm(norm_type) ** norm_type
        if dist.is_initialized():
            dist.all_reduce(accum, op=dist.ReduceOp.SUM, group=grad_stats_parallel_group)
        return float(accum.item() ** (1.0 / norm_type))

    def _cpu_clip_grad_by_total_norm_fp32(parameters, max_norm, total_norm, use_decoupled_grad=False):
        clip_coeff = float(max_norm) / (float(total_norm) + 1.0e-6)
        if clip_coeff < 1.0:
            for p in parameters:
                g = p.decoupled_grad if use_decoupled_grad else p.grad
                if g is not None:
                    g.detach().mul_(clip_coeff)

    with (
        mock.patch("torch.cuda.current_device", return_value=torch.device("cpu")),
        mock.patch("torch.cuda.synchronize", lambda *a, **kw: None),
        mock.patch("torch.tensor", side_effect=_cpu_wrap(orig_tensor)),
        mock.patch("torch.zeros", side_effect=_cpu_wrap(orig_zeros)),
        mock.patch("torch.empty", side_effect=_cpu_wrap(orig_empty)),
        mock.patch.object(
            tensor_parallel.get_cuda_rng_tracker(),
            "fork",
            side_effect=lambda *a, **kw: nullcontext(),
        ),
        mock.patch.object(megatron_opt_mod, "USING_PYTORCH_OPTIMIZER", True),
        mock.patch.object(megatron_base_opt_mod, "get_grad_norm_fp32", side_effect=_cpu_get_grad_norm_fp32),
        mock.patch.object(megatron_base_opt_mod, "clip_grad_by_total_norm_fp32", side_effect=_cpu_clip_grad_by_total_norm_fp32),
        mock.patch.object(megatron_clip_mod, "get_grad_norm_fp32", side_effect=_cpu_get_grad_norm_fp32),
        mock.patch.object(megatron_clip_mod, "clip_grad_by_total_norm_fp32", side_effect=_cpu_clip_grad_by_total_norm_fp32),
    ):
        yield


def _ensure_single_rank_megatron() -> None:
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


def _build_synthetic_hf_qwen3(hf_dir: Path, *, seed: int = 1234):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        hidden_act="silu",
        max_position_embeddings=128,
        rms_norm_eps=1e-6,
        rope_theta=1000000.0,
        tie_word_embeddings=True,
        attention_bias=False,
        torch_dtype=torch.float32,
    )
    hf_model = Qwen3ForCausalLM(cfg).eval()
    hf_dir.mkdir(parents=True, exist_ok=True)
    hf_model.save_pretrained(hf_dir)
    return hf_model, cfg


def _build_diffar_from_hf_cfg(
    hf_cfg,
    *,
    encoder_layers: int = 4,
    decoder_layers: int = 2,
    block_size: int = 4,
    max_seq_len: int = 32,
    valid_vocab_size: int = 240,
    mask_token_id: int = 240,
    lora_rank: int = 8,
    lora_alpha: float = 16.0,
    fuse_zero_init: bool = True,
):
    from megatron.core.transformer.transformer_config import TransformerConfig
    from megatron_diffar.model import DiffARModel, DiffARModelConfig

    common_kwargs = dict(
        hidden_size=int(hf_cfg.hidden_size),
        ffn_hidden_size=int(hf_cfg.intermediate_size),
        num_attention_heads=int(hf_cfg.num_attention_heads),
        num_query_groups=int(hf_cfg.num_key_value_heads),
        kv_channels=int(hf_cfg.head_dim),
        attention_dropout=0.0,
        hidden_dropout=0.0,
        add_bias_linear=False,
        normalization="RMSNorm",
        layernorm_epsilon=float(hf_cfg.rms_norm_eps),
        gated_linear_unit=True,
        activation_func=F.silu,
        persist_layer_norm=False,
        qk_layernorm=True,
        use_cpu_initialization=True,
        params_dtype=torch.float32,
    )
    rope_theta = int(
        getattr(hf_cfg, "rope_theta", None)
        or (getattr(hf_cfg, "rope_parameters", None) or {}).get("rope_theta", 1000000)
    )
    dec_cfg = TransformerConfig(num_layers=decoder_layers, **common_kwargs)
    enc_cfg = TransformerConfig(num_layers=encoder_layers, **common_kwargs)
    dec_cfg.rotary_base = rope_theta
    enc_cfg.rotary_base = rope_theta
    dcfg = DiffARModelConfig(
        encoder_num_layers=encoder_layers,
        decoder_num_layers=decoder_layers,
        vocab_size=int(hf_cfg.vocab_size),
        max_sequence_length=max_seq_len,
        diff_block_size=block_size,
        mask_token_id=mask_token_id,
        position_embedding_type="rope",
        share_embeddings_and_output_weights=True,
        parallel_output=False,
        attention_backend="dense",
        decoder_conditioning="fuse+cs+ar",
        eod_token_id=2,
        fuse_zero_init=fuse_zero_init,
        encoder_final_norm=False,
        trainable_mask_embedding=True,
        valid_vocab_size=valid_vocab_size,
        gated_lora=True,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        lora_clean_stream="off",
    )
    return DiffARModel(
        config=dec_cfg,
        encoder_config=enc_cfg,
        diffar_config=dcfg,
        transformer_impl="local",
    )


def _gloo_two_rank_worker(rank: int, world_size: int, port: int, tmp_dir_str: str, hf_dir_str: str, overlap_pg: bool) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)

    from megatron.core import dist_checkpointing, parallel_state
    from megatron.core.dist_checkpointing.strategies.base import StrategyAction, get_default_strategy
    from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
    from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
    from transformers import AutoConfig

    from megatron_diffar.data import (
        build_prev_token_ids_and_null_mask,
        sample_noisy_per_block,
        shift_right_per_block,
    )
    from megatron_diffar.hf_qwen3_bridge import (
        freeze_base_for_diffar_lora,
        load_hf_qwen3_into_diffar,
    )
    from megatron_diffar.masks import (
        make_causal_clean_encoder_attention_mask,
        make_decoder_fuse_cs_ar_attention_mask,
    )

    parallel_state.initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)
    torch.manual_seed(42)
    hf_cfg = AutoConfig.from_pretrained(hf_dir_str)
    model = _build_diffar_from_hf_cfg(hf_cfg, lora_rank=4, lora_alpha=8.0)
    load_hf_qwen3_into_diffar(model, hf_dir_str)
    freeze_base_for_diffar_lora(model)

    ddp_cfg = DistributedDataParallelConfig(
        grad_reduce_in_fp32=True,
        overlap_grad_reduce=True,
        overlap_param_gather=overlap_pg,
        use_distributed_optimizer=True,
    )
    with _cpu_megatron_patch():
        # Verify DistributedDataParallel with use_distributed_optimizer=True on an isolated model
        # (never wrap the same model twice with DDP or two backward hooks will race on param.grad).
        probe_model = _build_diffar_from_hf_cfg(hf_cfg, lora_rank=4, lora_alpha=8.0)
        freeze_base_for_diffar_lora(probe_model)
        ddp_dist_probe = DistributedDataParallel(probe_model.config, ddp_cfg, probe_model)
        assert len(ddp_dist_probe.params_with_grad) == 52
        assert all(p.requires_grad for p in ddp_dist_probe.params_with_grad)
        del ddp_dist_probe, probe_model

        ddp_cfg_cpu = DistributedDataParallelConfig(
            grad_reduce_in_fp32=True,
            overlap_grad_reduce=True,
            overlap_param_gather=False,
            use_distributed_optimizer=False,
        )
        ddp_model = DistributedDataParallel(model.config, ddp_cfg_cpu, model)
        opt_cfg = OptimizerConfig(
            optimizer="adam",
            lr=1e-2,
            min_lr=1e-2,
            weight_decay=0.0,
            adam_beta1=0.9,
            adam_beta2=0.95,
            use_distributed_optimizer=False,
            overlap_param_gather=False,
            params_dtype=torch.float32,
        )
        optimizer = get_megatron_optimizer(opt_cfg, [ddp_model])

        torch.manual_seed(100 + rank)
        clean = torch.randint(0, 240, (2, 16), dtype=torch.long)
        noisy, masked = sample_noisy_per_block(clean, 4, 240, "random_mask")
        dec_in = shift_right_per_block(clean, 4, 240)
        prev_ids, prev_null = build_prev_token_ids_and_null_mask(clean, eod_token_id=2)
        enc_mask = make_causal_clean_encoder_attention_mask(16, 4)
        dec_mask = make_decoder_fuse_cs_ar_attention_mask(16, 4)
        labels = torch.cat([clean, clean], dim=1)
        noisy_mask = masked.float()

        for _step in range(2):
            ddp_model.zero_grad_buffer()
            optimizer.zero_grad()
            loss_mat = ddp_model(
                clean_input_ids=clean,
                noisy_input_ids=noisy,
                decoder_input_ids=dec_in,
                encoder_attention_mask=enc_mask,
                decoder_attention_mask=dec_mask,
                lm_labels=labels,
                prev_input_ids=prev_ids,
                prev_is_null=prev_null,
            )
            noisy_losses = loss_mat[:, 16:]
            loss = (noisy_losses * noisy_mask).sum() / noisy_mask.sum().clamp_min(1.0)
            loss.backward()
            ddp_model.finish_grad_sync()
            optimizer.step()

    # Verify rank 0 and rank 1 trainable parameters (lora_AG, lora_B, fuse) are synced
    for param in (
        model.decoder.layers[0].mlp.linear_fc2.lora_AG,
        model.decoder.layers[0].mlp.linear_fc2.lora_B,
        model.fuse_null_emb,
    ):
        t = param.detach().clone()
        gathered = [torch.empty_like(t) for _ in range(world_size)]
        dist.all_gather(gathered, t)
        assert torch.allclose(gathered[0], gathered[1], atol=1e-6), "Rank 0 and Rank 1 diverged"

    # Save torch_dist checkpoint from rank 0 / all ranks
    ckpt_dir = Path(tmp_dir_str) / "iter_0000002"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    sharded = model.sharded_state_dict()
    save_strategy = get_default_strategy(StrategyAction.SAVE_SHARDED, "torch_dist", 1)
    with (
        mock.patch("torch.cuda.synchronize", lambda *a, **kw: None),
        mock.patch("torch.cuda.current_device", return_value=torch.device("cpu")),
    ):
        dist_checkpointing.save(sharded, str(ckpt_dir), sharded_strategy=save_strategy)

    if rank == 0:
        torch.save(
            {
                "args": argparse.Namespace(
                    encoder_num_layers=4,
                    decoder_num_layers=2,
                    diffar_block_size=4,
                    diffar_decoder_conditioning="fuse+cs+ar",
                    diffar_lora_rank=4,
                    diffar_lora_alpha=8.0,
                    diffar_lora_clean_stream="off",
                    diffar_mask_token_id=240,
                    diffar_valid_vocab_size=240,
                    diffar_eod_token_id=2,
                    diffar_no_encoder_final_norm=True,
                    diffar_trainable_mask_embedding=True,
                    diffar_fuse_zero_init=True,
                    diffar_init_from_hf=hf_dir_str,
                    vocab_size=256,
                    padded_vocab_size=256,
                    hidden_size=64,
                ),
                "iteration": 2,
            },
            ckpt_dir / "common.pt",
        )
    dist.barrier()

    # Reload into a fresh model across all ranks (torch_dist.load uses collective world comms)
    fresh = _build_diffar_from_hf_cfg(hf_cfg, lora_rank=4, lora_alpha=8.0)
    with torch.no_grad():
        for p in fresh.parameters():
            p.zero_()
    fresh_sharded = fresh.sharded_state_dict()
    load_strategy = get_default_strategy(StrategyAction.LOAD_SHARDED, "torch_dist", 1)
    with _cpu_megatron_patch():
        loaded_sd = dist_checkpointing.load(fresh_sharded, str(ckpt_dir), sharded_strategy=load_strategy)
    loaded_tensors = {k: v for k, v in loaded_sd.items() if isinstance(v, torch.Tensor)}
    fresh.load_state_dict(loaded_tensors, strict=False)
    fresh.eval()
    model.eval()
    with torch.no_grad(), _cpu_megatron_patch():
        l_orig = model(
            clean_input_ids=clean,
            noisy_input_ids=noisy,
            decoder_input_ids=dec_in,
            encoder_attention_mask=enc_mask,
            decoder_attention_mask=dec_mask,
            lm_labels=labels,
            prev_input_ids=prev_ids,
            prev_is_null=prev_null,
        )
        l_fresh = fresh(
            clean_input_ids=clean,
            noisy_input_ids=noisy,
            decoder_input_ids=dec_in,
            encoder_attention_mask=enc_mask,
            decoder_attention_mask=dec_mask,
            lm_labels=labels,
            prev_input_ids=prev_ids,
            prev_is_null=prev_null,
        )
    assert torch.allclose(l_orig, l_fresh, atol=1e-6), f"Reload loss diff: {(l_orig - l_fresh).abs().max()}"
    dist.barrier()
    parallel_state.destroy_model_parallel()
    dist.destroy_process_group()


def test_qwen3_step0_parity_and_valid_vocab_masking(tmp_path: Path, monkeypatch) -> None:
    from megatron.core import tensor_parallel
    monkeypatch.setattr(torch.cuda, "current_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **kw: None)
    monkeypatch.setattr(tensor_parallel.get_cuda_rng_tracker(), "fork", lambda *a, **kw: nullcontext())
    _ensure_single_rank_megatron()
    from megatron_diffar.data import (
        build_prev_token_ids_and_null_mask,
        sample_noisy_per_block,
        shift_right_per_block,
    )
    from megatron_diffar.hf_qwen3_bridge import load_hf_qwen3_into_diffar
    from megatron_diffar.masks import (
        make_causal_clean_encoder_attention_mask,
        make_decoder_fuse_cs_ar_attention_mask,
    )

    hf_dir = tmp_path / "hf_qwen3"
    hf_model, hf_cfg = _build_synthetic_hf_qwen3(hf_dir, seed=7)
    diffar_model = _build_diffar_from_hf_cfg(hf_cfg)
    info = load_hf_qwen3_into_diffar(diffar_model, hf_dir)
    assert info["total_layers"] == 6
    assert diffar_model.encoder.final_layernorm is None
    assert diffar_model.decoder.final_layernorm is not None

    diffar_model.eval()
    torch.manual_seed(42)
    clean = torch.randint(0, 240, (2, 16), dtype=torch.long)
    noisy, _ = sample_noisy_per_block(clean, 4, 240, "random_mask")
    dec_in = shift_right_per_block(clean, 4, 240)
    prev_ids, prev_null = build_prev_token_ids_and_null_mask(clean, eod_token_id=2)
    enc_mask = make_causal_clean_encoder_attention_mask(16, 4)
    dec_mask = make_decoder_fuse_cs_ar_attention_mask(16, 4)

    with torch.no_grad():
        hf_logits = hf_model(clean).logits
        clean_logits = diffar_model(
            clean_input_ids=clean,
            noisy_input_ids=noisy,
            decoder_input_ids=dec_in,
            encoder_attention_mask=enc_mask,
            decoder_attention_mask=dec_mask,
            return_clean_stream_logits=True,
            prev_input_ids=prev_ids,
            prev_is_null=prev_null,
        )
    max_diff = (clean_logits[..., :240] - hf_logits[..., :240]).abs().max().item()
    assert max_diff < 1e-5, f"Step-0 Clean-AR parity drift: {max_diff}"

    # Verify valid_vocab_size masking in forward loss + backward (0 NaNs, 0 grad on [240:])
    diffar_model.train()
    diffar_model.zero_grad()
    labels = torch.cat([clean, clean], dim=1)
    loss_mat, noisy_logits = diffar_model(
        clean_input_ids=clean,
        noisy_input_ids=noisy,
        decoder_input_ids=dec_in,
        encoder_attention_mask=enc_mask,
        decoder_attention_mask=dec_mask,
        lm_labels=labels,
        return_logits=True,
        prev_input_ids=prev_ids,
        prev_is_null=prev_null,
    )
    assert torch.isfinite(loss_mat).all()
    noisy_loss_ce = F.cross_entropy(
        noisy_logits[..., :240].reshape(-1, 240),
        clean.reshape(-1),
        reduction="none",
    ).view_as(clean)
    assert torch.allclose(loss_mat[:, 16:], noisy_loss_ce, atol=1e-5)

    loss_mat[:, 16:].mean().backward()
    emb_grad = diffar_model.embedding.word_embeddings.weight.grad
    assert emb_grad is not None
    assert torch.isfinite(emb_grad).all()
    assert emb_grad[240:].abs().max().item() == 0.0


def test_zero_clean_ar_drift_and_saddle_free(tmp_path: Path, monkeypatch) -> None:
    from megatron.core import tensor_parallel
    monkeypatch.setattr(torch.cuda, "current_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **kw: None)
    monkeypatch.setattr(tensor_parallel.get_cuda_rng_tracker(), "fork", lambda *a, **kw: nullcontext())
    _ensure_single_rank_megatron()
    from megatron_diffar.data import (
        build_prev_token_ids_and_null_mask,
        sample_noisy_per_block,
        shift_right_per_block,
    )
    from megatron_diffar.hf_qwen3_bridge import (
        freeze_base_for_diffar_lora,
        load_hf_qwen3_into_diffar,
    )
    from megatron_diffar.masks import (
        make_causal_clean_encoder_attention_mask,
        make_decoder_fuse_cs_ar_attention_mask,
    )

    hf_dir = tmp_path / "hf_qwen3_train"
    hf_model, hf_cfg = _build_synthetic_hf_qwen3(hf_dir, seed=11)
    model = _build_diffar_from_hf_cfg(hf_cfg)
    load_hf_qwen3_into_diffar(model, hf_dir)
    freeze_stats = freeze_base_for_diffar_lora(model)
    assert freeze_stats["trainable_params"] > 0
    assert freeze_stats["frozen_params"] > freeze_stats["trainable_params"]

    # Stream context safety: calling encoder without lora_stream_context must fail loudly
    with pytest.raises(RuntimeError, match="LoRA stream split clean_len must be set explicitly"):
        model.encoder.layers[0].self_attention.linear_qkv(torch.zeros(4, 1, 64))

    frozen_snapshot = {
        name: p.detach().clone()
        for name, p in model.named_parameters()
        if not p.requires_grad
    }

    torch.manual_seed(99)
    clean = torch.randint(0, 240, (2, 16), dtype=torch.long)
    noisy, masked = sample_noisy_per_block(clean, 4, 240, "random_mask")
    dec_in = shift_right_per_block(clean, 4, 240)
    prev_ids, prev_null = build_prev_token_ids_and_null_mask(clean, eod_token_id=2)
    enc_mask = make_causal_clean_encoder_attention_mask(16, 4)
    dec_mask = make_decoder_fuse_cs_ar_attention_mask(16, 4)
    labels = torch.cat([clean, clean], dim=1)
    noisy_mask = masked.float()

    model.eval()
    with torch.no_grad():
        hf_logits = hf_model(clean).logits
        clean_logits_0 = model(
            clean_input_ids=clean,
            noisy_input_ids=noisy,
            decoder_input_ids=dec_in,
            encoder_attention_mask=enc_mask,
            decoder_attention_mask=dec_mask,
            return_clean_stream_logits=True,
            prev_input_ids=prev_ids,
            prev_is_null=prev_null,
        )

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    losses = []
    model.train()
    for step in range(4):
        optimizer.zero_grad()
        loss_mat = model(
            clean_input_ids=clean,
            noisy_input_ids=noisy,
            decoder_input_ids=dec_in,
            encoder_attention_mask=enc_mask,
            decoder_attention_mask=dec_mask,
            lm_labels=labels,
            prev_input_ids=prev_ids,
            prev_is_null=prev_null,
        )
        noisy_loss = (loss_mat[:, 16:] * noisy_mask).sum() / noisy_mask.sum().clamp_min(1.0)
        noisy_loss.backward()
        losses.append(float(noisy_loss.item()))

        for name, p in model.named_parameters():
            if p.requires_grad:
                assert p.grad is not None, f"Missing grad on {name} at step {step}"
                assert torch.isfinite(p.grad).all(), f"Non-finite grad on {name} at step {step}"
        # Saddle-free verification: at step 0 lora_B.grad is non-zero; by step 1 lora_AG.grad is non-zero
        assert model.encoder.layers[0].self_attention.linear_qkv.lora_B.grad.abs().max().item() > 0.0
        if step >= 1:
            assert model.encoder.layers[0].self_attention.linear_qkv.lora_AG.grad.abs().max().item() > 0.0
        optimizer.step()

    assert losses[-1] < losses[0]
    assert all(losses[i + 1] <= losses[i] + 1e-6 for i in range(len(losses) - 1)), f"Non-monotonic losses: {losses}"

    # Verify LoRA, Fuse, and mask_embedding all updated
    assert model.encoder.layers[0].self_attention.linear_qkv.lora_B.abs().max().item() > 0.0
    assert model.encoder.layers[0].self_attention.linear_qkv.lora_AG[8:].abs().max().item() > 0.0
    assert model.fuse_proj.weight.abs().max().item() > 0.0
    assert model.mask_embedding.grad is not None

    # Verify 0.0 drift on all frozen params and 0.0 bit-for-bit Clean-AR drift
    for name, orig in frozen_snapshot.items():
        cur = dict(model.named_parameters())[name]
        assert torch.equal(cur.detach(), orig), f"Frozen param {name} changed!"

    model.eval()
    with torch.no_grad():
        clean_logits_4 = model(
            clean_input_ids=clean,
            noisy_input_ids=noisy,
            decoder_input_ids=dec_in,
            encoder_attention_mask=enc_mask,
            decoder_attention_mask=dec_mask,
            return_clean_stream_logits=True,
            prev_input_ids=prev_ids,
            prev_is_null=prev_null,
        )
    assert torch.equal(clean_logits_4, clean_logits_0), (
        f"Clean-AR logits drifted: max_diff={(clean_logits_4 - clean_logits_0).abs().max().item()}"
    )
    assert (clean_logits_4[..., :240] - hf_logits[..., :240]).abs().max().item() < 1e-5


def test_cached_generation_parity_with_nonzero_lora(tmp_path: Path, monkeypatch) -> None:
    from megatron.core import tensor_parallel
    monkeypatch.setattr(torch.cuda, "current_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **kw: None)
    monkeypatch.setattr(tensor_parallel.get_cuda_rng_tracker(), "fork", lambda *a, **kw: nullcontext())
    _ensure_single_rank_megatron()
    from megatron_diffar.generate import (
        generate_block_refresh_cached,
        generate_diffar,
        generate_stride,
    )
    from megatron_diffar.hf_qwen3_bridge import (
        freeze_base_for_diffar_lora,
        load_hf_qwen3_into_diffar,
    )

    hf_dir = tmp_path / "hf_qwen3_gen"
    _, hf_cfg = _build_synthetic_hf_qwen3(hf_dir, seed=23)
    model = _build_diffar_from_hf_cfg(hf_cfg, block_size=4, max_seq_len=32)
    load_hf_qwen3_into_diffar(model, hf_dir)
    freeze_base_for_diffar_lora(model)

    # Set non-zero LoRA (both A, W_g, and B) + Fuse + mask_embedding
    torch.manual_seed(77)
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.copy_(0.05 * torch.randn_like(p))
    model.eval()

    prompt = torch.randint(0, 240, (1, 6), dtype=torch.long)

    def _make_args(**kw):
        defaults = dict(
            diffar_block_size=4,
            diffar_mask_token_id=240,
            diffar_eod_token_id=2,
            diffar_attention_backend="dense",
            diffar_decoder_conditioning="fuse+cs+ar",
            diffar_clean_compression="none",
            diffar_clean_compression_rate=1,
            diffar_valid_vocab_size=240,
            sample_valid_vocab_size=None,
            sample_max_new_tokens=10,
            sample_temperature=0.0,
            sample_top_k=1,
            sample_top_p=1.0,
            sample_stop_on_eos=False,
            diffar_refresh_mode="block",
            diffar_refresh_stride=0,
            use_kv_cache=False,
            sample_use_kv_cache=False,
            sample_use_encoder_kv_cache=False,
            diffar_clean_qformer_use_kv_cache=False,
            seq_length=32,
            seed=1234,
            vocab_size=256,
        )
        defaults.update(kw)
        return argparse.Namespace(**defaults)

    import megatron_diffar.generate as gen_mod

    def _capture(fn, args_ns):
        recorded = []
        orig_sample = gen_mod._sample_token_synced

        def wrapped(logits, generator, args, valid_vocab_size):
            recorded.append(logits.detach().clone())
            return orig_sample(logits, generator, args, valid_vocab_size)

        with mock.patch.object(gen_mod, "_sample_token_synced", side_effect=wrapped):
            out = fn(model, prompt, None, args_ns)
        return out, recorded

    out_ref, logits_ref = _capture(generate_diffar, _make_args())
    out_blk, logits_blk = _capture(
        generate_block_refresh_cached,
        _make_args(use_kv_cache=True, sample_use_kv_cache=True, sample_use_encoder_kv_cache=True),
    )
    out_str, logits_str = _capture(
        generate_stride,
        _make_args(diffar_refresh_stride=2, use_kv_cache=True, sample_use_kv_cache=True, sample_use_encoder_kv_cache=True),
    )
    out_str_ref, _ = _capture(generate_diffar, _make_args(diffar_refresh_stride=2))

    assert torch.equal(out_ref, out_blk), "block_refresh_cached tokens differ from generate_diffar"
    assert torch.equal(out_str_ref, out_str), "generate_stride tokens differ from uncached stride reference"
    assert len(logits_ref) == len(logits_blk) == 10
    for step_idx, (lr, lc) in enumerate(zip(logits_ref, logits_blk)):
        diff = (lr - lc).abs().max().item()
        assert diff < 1e-5, f"Step {step_idx} cached vs uncached logit diff {diff}"


def test_two_rank_gloo_ddp_optimizer_ckpt_and_export(tmp_path: Path) -> None:
    from safetensors import safe_open
    import importlib.util

    hf_dir = tmp_path / "hf_qwen3_gloo"
    _build_synthetic_hf_qwen3(hf_dir, seed=31)

    ckpt_root = tmp_path / "ckpt_no_opg"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")
    mp.start_processes(
        _gloo_two_rank_worker,
        args=(2, 29561, str(ckpt_root), str(hf_dir), False),
        nprocs=2,
        join=True,
        start_method="spawn",
    )

    # Export v1.2 adapter and verify contents
    spec = importlib.util.spec_from_file_location(
        "export_v12_adapter", str(PROJECT_ROOT / "tools" / "export_v12_adapter.py")
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)

    out_dir = tmp_path / "exported_adapter"
    info = mod.export_v12_adapter(ckpt_root / "iter_0000002", out_dir)
    assert info["tensor_count"] == 6 * 4 * 2 + 4  # 6 layers * 4 targets * (lora_AG, lora_B) + 3 fuse + mask_embedding = 52
    cfg = json.loads((out_dir / "adapter_config.json").read_text())
    assert cfg["format"] == "diffar_v12_adapter"
    assert cfg["iteration"] == 2
    with safe_open(str(out_dir / "adapter_model.safetensors"), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        assert "mask_embedding" in keys
        assert "fuse_proj.weight" in keys
        assert "encoder.layers.0.self_attention.linear_qkv.lora_AG" in keys


def test_hybrid_memmap_blend_and_launcher_and_probe(tmp_path: Path) -> None:
    from megatron_diffar.data import HybridIndexedMemmapDataset, NonOverlappingMemmapChunkDataset

    # 1. Hybrid blend ratio + determinism
    bin_path = tmp_path / "extra_u32.bin"
    arr = np.arange(5000, dtype=np.uint32) + 10000
    arr.tofile(bin_path)

    class _DummyPrimary(torch.utils.data.Dataset):
        def __len__(self):
            return 2000

        def __getitem__(self, idx):
            return {"tokens": torch.full((16,), idx % 100, dtype=torch.long)}

    extra_train = NonOverlappingMemmapChunkDataset(str(bin_path), seq_len=16, split="train", dtype="uint32", val_tokens=320)
    extra_val = NonOverlappingMemmapChunkDataset(str(bin_path), seq_len=16, split="valid", dtype="uint32", val_tokens=320)
    assert len(extra_val) == 20
    assert extra_train[0]["tokens"][0].item() >= 10000
    assert extra_val[0]["tokens"][0].item() >= 10000 + (5000 - 320)

    hybrid = HybridIndexedMemmapDataset(_DummyPrimary(), extra_train, extra_weight=0.15, seed=1234)
    extra_hits = sum(1 for i in range(1000) if hybrid[i]["tokens"][0].item() >= 10000)
    assert 0.11 <= extra_hits / 1000.0 <= 0.19, f"Unexpected mix ratio: {extra_hits / 1000.0}"
    assert torch.equal(hybrid[42]["tokens"], hybrid[42]["tokens"])

    # 2. Launcher dry-run check
    launcher = PROJECT_ROOT / "scripts" / "pretrain" / "train_diffar_v12_qwen3_4b_e31d5_s16.sh"
    env = os.environ.copy()
    env["DIFFAR_LAUNCHER_DRY_RUN"] = "1"
    res = subprocess.run(["bash", str(launcher)], env=env, text=True, capture_output=True, check=True)
    assert "--diffar-no-encoder-final-norm" in res.stdout
    assert "--diffar-gated-lora" in res.stdout
    assert "--diffar-trainable-mask-embedding" in res.stdout
    assert "--diffar-valid-vocab-size" in res.stdout

    # 3. Real Qwen3-4B metadata + dataset existence if explicitly provided via env
    hf_env = os.environ.get("DIFFAR_TEST_HF_QWEN3_DIR")
    if hf_env and Path(hf_env).is_dir():
        from megatron_diffar.hf_qwen3_bridge import validate_hf_qwen3_layout

        validate_hf_qwen3_layout(
            Path(hf_env),
            encoder_num_layers=31,
            decoder_num_layers=5,
            hidden_size=2560,
            ffn_hidden_size=9728,
            num_attention_heads=32,
            num_query_groups=8,
            kv_channels=128,
            padded_vocab_size=151936,
        )
    nemotron_env = os.environ.get("DIFFAR_TEST_NEMOTRON_DIR")
    if nemotron_env and Path(nemotron_env).is_dir():
        nemotron_dir = Path(nemotron_env)
        for dom in ("chat", "stem", "math", "code"):
            assert (nemotron_dir / f"nemotron_{dom}_no_thinking_text_document.bin").is_file()
            assert (nemotron_dir / f"nemotron_{dom}_no_thinking_text_document.idx").is_file()
    open_pb_env = os.environ.get("DIFFAR_TEST_OPEN_PB_DIR")
    if open_pb_env and Path(open_pb_env).is_dir():
        assert (Path(open_pb_env) / "train_no_thinking_text_document.bin").is_file()
        assert (Path(open_pb_env) / "train_no_thinking_text_document.idx").is_file()
    fineweb_env = os.environ.get("DIFFAR_TEST_FINEWEB_BIN")
    if fineweb_env:
        assert Path(fineweb_env).is_file()


def test_launcher_dry_run_megatron_args_and_vocab_padding(monkeypatch) -> None:
    import subprocess
    import sys
    from megatron.core.enums import ModelType
    from megatron.training.arguments import core_transformer_config_from_args, parse_args, validate_args
    from megatron.training.global_vars import set_args
    from megatron.core.tokenizers.utils.build_tokenizer import build_tokenizer
    import megatron_diffar.pretrain_diffar as pre_mod

    launcher = PROJECT_ROOT / "scripts" / "pretrain" / "train_diffar_v12_qwen3_4b_e31d5_s16.sh"
    hf_qwen3_env = os.environ.get("DIFFAR_TEST_HF_QWEN3_DIR")
    hf_qwen3_dir = Path(hf_qwen3_env) if hf_qwen3_env else None
    has_real_tok = hf_qwen3_dir is not None and (
        (hf_qwen3_dir / "tokenizer.json").is_file() or (hf_qwen3_dir / "tokenizer_config.json").is_file()
    )

    for preset, expected_eod in (("fineweb_100b", 151643), ("fineweb_only", 151643), ("offpolicy_mix", 151643), ("blend", 151645), ("onpolicy_only", 151645)):
        env = os.environ.copy()
        env.update(
            {
                "DIFFAR_LAUNCHER_DRY_RUN": "1",
                "DATASET_PRESET": preset,
                "MASTER_ADDR": "127.0.0.1",
                "NNODES": "4",
                "NODE_RANK": "0",
                "GPUS_PER_NODE": "8",
            }
        )
        env.pop("DIFFAR_EOD_TOKEN_ID", None)
        env.pop("EOD_TOKEN_ID", None)
        res = subprocess.run(["bash", str(launcher)], env=env, capture_output=True, text=True, check=True)
        lines = [ln for ln in res.stdout.splitlines() if ln and not ln.startswith("=== DRY RUN")]
        assert "--num-layers" not in lines, f"Unexpected --num-layers in {preset}"
        assert "--encoder-num-layers" in lines
        assert "--padded-vocab-size" in lines

        with mock.patch.object(sys, "argv", ["pretrain_diffar.py"] + lines):
            args = parse_args(extra_args_provider=pre_mod.add_diffar_args)
        args.rank = 0
        args.world_size = 32
        args.model_type = ModelType.encoder_or_decoder
        validate_args(args)
        if has_real_tok:
            build_tokenizer(args)
        pre_mod._resolve_mask_and_vocab(args)
        pre_mod._validate_mdlm_args(args)
        pre_mod._validate_clean_compression_args(args)
        pre_mod._validate_fp8_diffar_args(args)
        pre_mod._validate_causal_clean_stream_loss_weights(args)
        pre_mod._validate_corruption_args(args)
        pre_mod._validate_moe_args(args)
        set_args(args)
        cfg = core_transformer_config_from_args(args)

        assert args.num_layers == 31
        assert args.decoder_num_layers == 5
        assert args.padded_vocab_size == 151936
        assert args.diffar_mask_token_id == 151669
        assert args.diffar_valid_vocab_size == 151669
        assert args.diffar_eod_token_id == expected_eod
        assert cfg.hidden_size == 2560
        assert args.diffar_noisy_loss_weight == 0.0
        assert args.diffar_distill_kl_weight == 1.0
        assert args.diffar_distill_rkl_weight == 0.0
        assert args.diffar_distill_tv_weight == 0.0
        assert args.diffar_corruption_mode == "bc_full50"
        assert args.diffar_lora_rank == 128
        assert args.diffar_lora_alpha == 256
        assert args.diffar_distill_temperature == 1.0
        assert args.diffar_distill_chunk_size == 512

    # Verify _resolve_mask_and_vocab protects against tokenizer-shrunk padded_vocab_size
    sim = argparse.Namespace(
        rank=0,
        vocab_size=151936,
        padded_vocab_size=151680,
        make_vocab_size_divisible_by=64,
        tensor_model_parallel_size=1,
        diffar_mask_token_id=151669,
        diffar_valid_vocab_size=151669,
    )
    pre_mod._resolve_mask_and_vocab(sim)
    assert sim.padded_vocab_size == 151936


def test_build_diffar_from_args_forwards_qwen3_rotary_base_inv_freq(monkeypatch) -> None:
    import subprocess
    import sys
    from megatron.core import tensor_parallel
    from megatron.core.enums import ModelType
    from megatron.training.arguments import core_transformer_config_from_args, parse_args, validate_args
    from megatron.training.global_vars import set_args
    from transformers import AutoConfig, AutoModelForCausalLM
    import megatron_diffar.pretrain_diffar as pre_mod
    from megatron_diffar.model import build_diffar_model_from_args

    hf_qwen3_env = os.environ.get("DIFFAR_TEST_HF_QWEN3_DIR")
    hf_qwen3_dir = Path(hf_qwen3_env) if hf_qwen3_env else None
    launcher = PROJECT_ROOT / "scripts" / "pretrain" / "train_diffar_v12_qwen3_4b_e31d5_s16.sh"
    env = os.environ.copy()
    env.update(
        {
            "DIFFAR_LAUNCHER_DRY_RUN": "1",
            "DATASET_PRESET": "blend",
            "MASTER_ADDR": "127.0.0.1",
            "NNODES": "4",
            "NODE_RANK": "0",
            "GPUS_PER_NODE": "8",
        }
    )
    res = subprocess.run(["bash", str(launcher)], env=env, capture_output=True, text=True, check=True)
    lines = [ln for ln in res.stdout.splitlines() if ln and not ln.startswith("=== DRY RUN")]
    with mock.patch.object(sys, "argv", ["pretrain_diffar.py"] + lines):
        args = parse_args(extra_args_provider=pre_mod.add_diffar_args)
    args.rank = 0
    args.world_size = 32
    args.model_type = ModelType.encoder_or_decoder
    validate_args(args)
    pre_mod._resolve_mask_and_vocab(args)
    set_args(args)
    cfg = core_transformer_config_from_args(args)
    assert not hasattr(cfg, "rotary_base")

    # Build lightweight DiffARModel via real build_diffar_model_from_args(args, cfg) on CPU (materialized inv_freq!)
    args.encoder_num_layers = 1
    args.decoder_num_layers = 1
    args.padded_vocab_size = 256
    args.diffar_mask_token_id = 240
    args.diffar_valid_vocab_size = 240
    args.transformer_impl = "local"
    cfg.hidden_size = 128
    cfg.ffn_hidden_size = 256
    cfg.num_attention_heads = 1
    cfg.num_query_groups = 1
    cfg.kv_channels = 128
    cfg.params_dtype = torch.float32
    cfg.bf16 = False
    cfg.persist_layer_norm = False
    cfg.bias_activation_fusion = False
    cfg.bias_dropout_fusion = False
    cfg.masked_softmax_fusion = False
    cfg.gradient_accumulation_fusion = False
    _ensure_single_rank_megatron()
    monkeypatch.setattr(torch.cuda, "current_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(tensor_parallel.get_cuda_rng_tracker(), "fork", lambda *a, **kw: nullcontext())
    diffar_model = build_diffar_model_from_args(args, cfg)
    rope_cpu = diffar_model.rotary_pos_emb
    assert diffar_model.diffar_config.rotary_base == 1000000.0
    if hf_qwen3_dir is not None and (hf_qwen3_dir / "config.json").is_file():
        hf_cfg = AutoConfig.from_pretrained(hf_qwen3_dir)
        # Verify exact inv_freq formula parity against Qwen3-4B rope_theta=1000000
        theta = float(hf_cfg.rope_parameters["rope_theta"]) if hasattr(hf_cfg, "rope_parameters") else float(hf_cfg.rope_theta)
        head_dim = int(hf_cfg.head_dim)
        hf_inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        inv_diff = (rope_cpu.inv_freq.detach().cpu().float() - hf_inv_freq).abs().max().item()
        assert inv_diff == 0.0, f"inv_freq mismatch vs Qwen3-4B: {inv_diff}"
        # Also verify against instantiated AutoModelForCausalLM config/inv_freq on meta/CPU if lightweight
        tiny_cfg = AutoConfig.from_pretrained(hf_qwen3_dir)
        tiny_cfg.num_hidden_layers = 1
        hf_tiny = AutoModelForCausalLM.from_config(tiny_cfg)
        real_inv_diff = (rope_cpu.inv_freq.detach().cpu().float() - hf_tiny.model.rotary_emb.inv_freq.detach().cpu().float()).abs().max().item()
        assert real_inv_diff == 0.0, f"inv_freq mismatch vs AutoModelForCausalLM: {real_inv_diff}"


def test_chunked_clean_to_noisy_distill_parity_and_detached_clean(tmp_path: Path, monkeypatch) -> None:
    from megatron.core import tensor_parallel
    from megatron_diffar.data import (
        build_prev_token_ids_and_null_mask,
        sample_noisy_per_block,
        shift_right_per_block,
    )
    from megatron_diffar.hf_qwen3_bridge import (
        freeze_base_for_diffar_lora,
        load_hf_qwen3_into_diffar,
    )
    from megatron_diffar.masks import (
        make_causal_clean_encoder_attention_mask,
        make_decoder_fuse_cs_ar_attention_mask,
    )
    from megatron_diffar.model import compute_chunked_clean_to_noisy_distill
    from megatron_diffar.pretrain_diffar import _dual_stream_labels_and_loss_mask, _dual_stream_loss_func

    # 1. Exact chunked vs dense unchunked parity (<1e-6) with valid_vocab slicing and tail NaN poison
    torch.manual_seed(7)
    batch, seq_len, vocab = 2, 10, 256
    valid_vocab = 240
    teacher = torch.randn(batch, seq_len, vocab, dtype=torch.bfloat16)
    student_base = torch.randn(batch, seq_len, vocab, dtype=torch.bfloat16)
    # Poison unused padding tail [240:] with NaNs/infs to prove it is never touched
    teacher[..., valid_vocab:] = float("nan")
    student_base[..., valid_vocab:] = float("-inf")

    mask = torch.zeros(batch, seq_len, dtype=torch.bool)
    mask[0, [0, 2, 3, 5, 7, 9]] = True
    mask[1, [1, 4, 6, 8, 9]] = True  # 11 masked tokens (not divisible by chunk_size=3)

    for temp in (1.0, 0.7):
        s_chunk = student_base.clone().requires_grad_(True)
        kl_c, rkl_c, tv_c, cnt_c = compute_chunked_clean_to_noisy_distill(
            teacher,
            s_chunk,
            mask,
            valid_vocab_size=valid_vocab,
            temperature=temp,
            chunk_size=3,
            compute_kl=True,
            compute_rkl=True,
            compute_tv=True,
            use_checkpoint=True,
        )
        assert int(cnt_c.item()) == 11
        loss_c = 1.0 * kl_c + 0.25 * rkl_c + 0.5 * tv_c
        loss_c.backward()

        # Dense unchunked fp32 reference on [..., :valid_vocab]
        s_ref = student_base.clone().requires_grad_(True)
        t_sel = teacher.detach()[mask, :valid_vocab].float() / temp
        s_sel = s_ref[mask, :valid_vocab].float() / temp
        log_p = F.log_softmax(t_sel, dim=-1)
        p = log_p.exp()
        log_q = F.log_softmax(s_sel, dim=-1)
        q = log_q.exp()
        kl_ref = (p * (log_p - log_q)).sum(dim=-1).mean()
        rkl_ref = (q * (log_q - log_p)).sum(dim=-1).mean()
        tv_ref = (0.5 * (q - p).abs().sum(dim=-1)).mean()
        loss_ref = 1.0 * kl_ref + 0.25 * rkl_ref + 0.5 * tv_ref
        loss_ref.backward()

        assert abs(kl_c.item() - kl_ref.item()) < 1e-6
        assert abs(rkl_c.item() - rkl_ref.item()) < 1e-6
        assert abs(tv_c.item() - tv_ref.item()) < 1e-6
        assert torch.isfinite(s_chunk.grad[..., :valid_vocab]).all()
        assert torch.allclose(s_chunk.grad[..., :valid_vocab].float(), s_ref.grad[..., :valid_vocab].float(), atol=1e-5, rtol=1e-4)
        assert (s_chunk.grad[..., valid_vocab:] == 0).all()

    # 2. Full DiffARModel pure self-distillation loop: detached Clean-AR + 0 base grad + 0 Clean-AR drift
    monkeypatch.setattr(torch.cuda, "current_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **kw: None)
    monkeypatch.setattr(tensor_parallel.get_cuda_rng_tracker(), "fork", lambda *a, **kw: nullcontext())
    _ensure_single_rank_megatron()

    hf_dir = tmp_path / "hf_qwen3_distill"
    _, hf_cfg = _build_synthetic_hf_qwen3(hf_dir, seed=23)
    model = _build_diffar_from_hf_cfg(hf_cfg)
    load_hf_qwen3_into_diffar(model, hf_dir)
    freeze_base_for_diffar_lora(model)

    torch.manual_seed(101)
    clean = torch.randint(0, 240, (2, 16), dtype=torch.long)
    noisy, masked = sample_noisy_per_block(clean, 4, 240, "random_mask")
    dec_in = shift_right_per_block(clean, 4, 240)
    prev_ids, prev_null = build_prev_token_ids_and_null_mask(clean, eod_token_id=2)
    enc_mask = make_causal_clean_encoder_attention_mask(16, 4)
    dec_mask = make_decoder_fuse_cs_ar_attention_mask(16, 4)
    labels, dual_mask = _dual_stream_labels_and_loss_mask(clean, masked.float())

    model.eval()
    with torch.no_grad():
        clean_logits_0 = model(
            clean_input_ids=clean,
            noisy_input_ids=noisy,
            decoder_input_ids=dec_in,
            encoder_attention_mask=enc_mask,
            decoder_attention_mask=dec_mask,
            return_clean_stream_logits=True,
            prev_input_ids=prev_ids,
            prev_is_null=prev_null,
        )

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    losses = []
    model.train()
    for step in range(4):
        optimizer.zero_grad()
        out = model(
            clean_input_ids=clean,
            noisy_input_ids=noisy,
            decoder_input_ids=dec_in,
            encoder_attention_mask=enc_mask,
            decoder_attention_mask=dec_mask,
            lm_labels=labels,
            prev_input_ids=prev_ids,
            prev_is_null=prev_null,
            distill_kl_weight=1.0,
            distill_rkl_weight=0.25,
            distill_tv_weight=0.5,
            distill_temperature=1.0,
            distill_chunk_size=5,
            distill_mask=masked,
            ce_requires_grad=False,
        )
        loss, num_tokens, report = _dual_stream_loss_func(
            dual_mask, 0.0, 0.0, out, distill_kl_weight=1.0, distill_rkl_weight=0.25, distill_tv_weight=0.5
        )
        assert torch.isfinite(loss)
        assert "diffar clean loss" in report
        assert "diffar noisy loss" in report
        assert "diffar distill kl" in report
        assert "diffar distill tv" in report
        assert "diffar distill rkl" in report
        (loss / num_tokens.clamp_min(1)).backward()
        for name, param in model.named_parameters():
            if not param.requires_grad:
                assert param.grad is None, f"Frozen param {name} received gradient"
        optimizer.step()
        losses.append(float((loss / num_tokens.clamp_min(1)).item()))

    assert losses[-1] < losses[0], f"Distill loss did not decrease: {losses}"
    model.eval()
    with torch.no_grad():
        clean_logits_after = model(
            clean_input_ids=clean,
            noisy_input_ids=noisy,
            decoder_input_ids=dec_in,
            encoder_attention_mask=enc_mask,
            decoder_attention_mask=dec_mask,
            return_clean_stream_logits=True,
            prev_input_ids=prev_ids,
            prev_is_null=prev_null,
        )
    assert torch.allclose(clean_logits_0, clean_logits_after, atol=1e-6)


# ---------------------------------------------------------------------------
# v1.2 pre-flight (Option A): full_mask / bc_full50 corruption + launcher safety/WSD
# ---------------------------------------------------------------------------


def test_full_mask_and_bc_full50_corruption_statistics() -> None:
    from megatron_diffar.data import sample_noisy_per_block

    mask_id = 151669
    block_size = 16

    # full_mask: 100% masked, noisy == mask everywhere.
    tokens = torch.randint(0, 1000, (4, 128), dtype=torch.long)
    noisy, masked = sample_noisy_per_block(tokens, block_size, mask_id, "full_mask")
    assert masked.dtype == torch.bool and masked.shape == tokens.shape
    assert masked.all().item()
    assert (noisy == mask_id).all().item()

    # bc_full50: block-causal suffix masks with boosted cut=0 rate.
    torch.manual_seed(2026)
    batch, seq_len = 64, 16 * 512  # 32,768 blocks
    tokens = torch.randint(0, 1000, (batch, seq_len), dtype=torch.long)
    noisy, masked = sample_noisy_per_block(tokens, block_size, mask_id, "bc_full50")
    assert masked.dtype == torch.bool and masked.shape == tokens.shape
    assert (noisy[masked] == mask_id).all().item()
    assert torch.equal(noisy[~masked], tokens[~masked])

    blocks = masked.view(batch, seq_len // block_size, block_size)
    # Monotone non-decreasing suffix mask; last offset always masked (non-empty).
    assert blocks[..., -1].all().item()
    assert (blocks[..., 1:].int() >= blocks[..., :-1].int()).all().item()

    cut = block_size - blocks.sum(dim=-1)  # first masked offset
    n = cut.numel()
    p0 = (cut == 0).float().mean().item()
    assert abs(p0 - 0.53125) < 0.015, f"P(cut=0)={p0}"
    # Offset-0 mask rate == P(cut=0).
    assert abs(blocks[..., 0].float().mean().item() - 0.53125) < 0.015
    counts = torch.bincount(cut.flatten(), minlength=block_size)
    assert counts.numel() == block_size
    assert (counts[1:] > 0).all().item(), f"Not all cuts 1..15 observed: {counts.tolist()}"
    for c in range(1, block_size):
        pc = counts[c].item() / n
        assert abs(pc - 0.03125) < 0.006, f"P(cut={c})={pc}"

    # Invalid-mode message lists the new modes.
    with pytest.raises(ValueError, match="bc_full50"):
        sample_noisy_per_block(tokens[:, :32], block_size, mask_id, "nope")


@pytest.mark.parametrize("mode", ["bc_full50", "full_mask"])
def test_new_corruption_modes_zero_clean_ar_drift(tmp_path: Path, monkeypatch, mode: str) -> None:
    from megatron.core import tensor_parallel
    monkeypatch.setattr(torch.cuda, "current_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **kw: None)
    monkeypatch.setattr(tensor_parallel.get_cuda_rng_tracker(), "fork", lambda *a, **kw: nullcontext())
    _ensure_single_rank_megatron()
    from megatron_diffar.data import (
        build_prev_token_ids_and_null_mask,
        sample_noisy_per_block,
        shift_right_per_block,
    )
    from megatron_diffar.hf_qwen3_bridge import freeze_base_for_diffar_lora, load_hf_qwen3_into_diffar
    from megatron_diffar.masks import (
        make_causal_clean_encoder_attention_mask,
        make_decoder_fuse_cs_ar_attention_mask,
    )

    hf_dir = tmp_path / f"hf_qwen3_{mode}"
    _, hf_cfg = _build_synthetic_hf_qwen3(hf_dir, seed=13)
    model = _build_diffar_from_hf_cfg(hf_cfg)
    load_hf_qwen3_into_diffar(model, hf_dir)
    freeze_base_for_diffar_lora(model)

    torch.manual_seed(7)
    clean = torch.randint(0, 240, (2, 16), dtype=torch.long)
    noisy, masked = sample_noisy_per_block(clean, 4, 240, mode)
    dec_in = shift_right_per_block(clean, 4, 240)
    prev_ids, prev_null = build_prev_token_ids_and_null_mask(clean, eod_token_id=2)
    enc_mask = make_causal_clean_encoder_attention_mask(16, 4)
    dec_mask = make_decoder_fuse_cs_ar_attention_mask(16, 4)
    labels = torch.cat([clean, clean], dim=1)
    noisy_mask = masked.float()
    kw = dict(
        clean_input_ids=clean,
        noisy_input_ids=noisy,
        decoder_input_ids=dec_in,
        encoder_attention_mask=enc_mask,
        decoder_attention_mask=dec_mask,
        prev_input_ids=prev_ids,
        prev_is_null=prev_null,
    )

    model.eval()
    with torch.no_grad():
        clean_logits_0 = model(return_clean_stream_logits=True, **kw)

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    model.train()
    losses = []
    for _ in range(2):
        optimizer.zero_grad()
        loss_mat = model(lm_labels=labels, **kw)
        loss = (loss_mat[:, 16:] * noisy_mask).sum() / noisy_mask.sum().clamp_min(1.0)
        loss.backward()
        assert torch.isfinite(loss)
        optimizer.step()
        losses.append(float(loss.item()))
    assert losses[-1] < losses[0]

    model.eval()
    with torch.no_grad():
        clean_logits_1 = model(return_clean_stream_logits=True, **kw)
    drift = (clean_logits_1 - clean_logits_0).abs().max().item()
    assert drift == 0.0, f"Clean-AR drift under {mode}: {drift}"


def _v12_launcher_dry_run(extra_env: dict) -> tuple[str, list[str]]:
    launcher = PROJECT_ROOT / "scripts" / "pretrain" / "train_diffar_v12_qwen3_4b_e31d5_s16.sh"
    env = os.environ.copy()
    for k in (
        "NODE_RANK", "RANK", "OUTPUT_ROOT", "LR_DECAY_STYLE", "LR_WSD_DECAY_ITERS", "LR_WSD_DECAY_TOKENS",
        "LR_WSD_DECAY_STYLE", "DISABLE_NAN_CHECK", "TRAIN_ITERS", "TRAIN_TOKENS", "DIFFAR_CORRUPTION_MODE",
        "DISTILL_TV_WEIGHT", "RUN_TAG", "LR_DECAY_ITERS", "LR_WARMUP_ITERS",
    ):
        env.pop(k, None)
    env.update({"DIFFAR_LAUNCHER_DRY_RUN": "1", "MASTER_ADDR": "127.0.0.1"})
    env.update(extra_env)
    res = subprocess.run(["bash", str(launcher)], env=env, capture_output=True, text=True, check=True)
    header = [ln for ln in res.stdout.splitlines() if ln.startswith("=== DRY RUN")][0]
    lines = [ln for ln in res.stdout.splitlines() if ln and not ln.startswith("=== DRY RUN")]
    return header, lines


def _arg_value(lines: list[str], flag: str) -> str:
    assert flag in lines, f"{flag} missing"
    return lines[lines.index(flag) + 1]


def test_launcher_nan_check_wsd_node_rank_output_root_megatron_parse() -> None:
    from megatron.core.enums import ModelType
    from megatron.training.arguments import parse_args, validate_args
    import megatron_diffar.pretrain_diffar as pre_mod

    # Default 100B launch: NaN check ON, WSD 15368 cosine, RANK fallback, output outside git tree.
    header, lines = _v12_launcher_dry_run({"RANK": "3", "NNODES": "8", "GPUS_PER_NODE": "8", "DIFFAR_CORRUPTION_MODE": "bc_full50"})
    assert "--no-check-for-nan-in-loss-and-grad" not in lines
    assert _arg_value(lines, "--lr-decay-style") == "WSD"
    assert _arg_value(lines, "--lr-wsd-decay-iters") == "15368"
    assert _arg_value(lines, "--lr-wsd-decay-style") == "cosine"
    assert _arg_value(lines, "--train-iters") == "95368"
    assert _arg_value(lines, "--rotary-base") == "1000000"
    assert _arg_value(lines, "--diffar-corruption-mode") == "bc_full50"
    assert "node_rank=3" in header
    ckpt = Path(_arg_value(lines, "--save")).resolve()
    assert ckpt.parent.parent == (PROJECT_ROOT.parent / "runs").resolve(), ckpt
    assert PROJECT_ROOT.resolve() not in ckpt.parents

    with mock.patch.object(sys, "argv", ["pretrain_diffar.py"] + lines):
        args = parse_args(extra_args_provider=pre_mod.add_diffar_args)
    args.rank = 0
    args.world_size = 64
    args.model_type = ModelType.encoder_or_decoder
    validate_args(args)
    pre_mod._validate_corruption_args(args)
    assert args.lr_decay_style == "WSD"
    assert args.lr_wsd_decay_iters == 15368
    assert args.lr_wsd_decay_style == "cosine"
    assert args.check_for_nan_in_loss_and_grad is True
    assert args.diffar_corruption_mode == "bc_full50"
    # Stable plateau ends exactly at iter 80000.
    assert args.train_iters - args.lr_wsd_decay_iters == 80000

    # full_mask also accepted by the CLI.
    _, lines_fm = _v12_launcher_dry_run({"DIFFAR_CORRUPTION_MODE": "full_mask"})
    with mock.patch.object(sys, "argv", ["pretrain_diffar.py"] + lines_fm):
        args_fm = parse_args(extra_args_provider=pre_mod.add_diffar_args)
    assert args_fm.diffar_corruption_mode == "full_mask"

    # NODE_RANK wins over RANK; DISABLE_NAN_CHECK=1 opt-out re-adds the flag.
    header, lines = _v12_launcher_dry_run({"NODE_RANK": "1", "RANK": "5", "DISABLE_NAN_CHECK": "1"})
    assert "node_rank=1" in header
    assert "--no-check-for-nan-in-loss-and-grad" in lines

    # LR_WSD_DECAY_TOKENS -> ceil(tokens / tokens_per_iter); 16113909760 / 1048576 = 15367.5 -> 15368.
    _, lines = _v12_launcher_dry_run({"LR_WSD_DECAY_TOKENS": "16113909760"})
    assert _arg_value(lines, "--lr-wsd-decay-iters") == "15368"
    # Explicit iters override.
    _, lines = _v12_launcher_dry_run({"LR_WSD_DECAY_ITERS": "1234"})
    assert _arg_value(lines, "--lr-wsd-decay-iters") == "1234"
    # Non-100B horizon -> (train - warmup) / 5.
    _, lines = _v12_launcher_dry_run({"TRAIN_ITERS": "500", "LR_WARMUP_ITERS": "50"})
    assert _arg_value(lines, "--lr-wsd-decay-iters") == "90"
    # Cosine opt-in drops the WSD flags.
    _, lines = _v12_launcher_dry_run({"LR_DECAY_STYLE": "cosine"})
    assert _arg_value(lines, "--lr-decay-style") == "cosine"
    assert "--lr-wsd-decay-iters" not in lines


# ---------------------------------------------------------------------------
# P2: standalone adapter export/load, cached token refresh, single-pass lm-eval
#     generation, WSD branch-anneal launcher hooks, offline eval suite helpers
# ---------------------------------------------------------------------------

import re  # noqa: E402


def _cpu_model_patches(monkeypatch) -> None:
    from megatron.core import tensor_parallel

    monkeypatch.setattr(torch.cuda, "current_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **kw: None)
    monkeypatch.setattr(tensor_parallel.get_cuda_rng_tracker(), "fork", lambda *a, **kw: nullcontext())
    _ensure_single_rank_megatron()


def _load_tool_module(rel: str, name: str):
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, str(PROJECT_ROOT / rel))
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _fuse_forward_inputs(seed: int = 3):
    from megatron_diffar.data import build_prev_token_ids_and_null_mask, sample_noisy_per_block, shift_right_per_block
    from megatron_diffar.masks import make_causal_clean_encoder_attention_mask, make_decoder_fuse_cs_ar_attention_mask

    torch.manual_seed(seed)
    clean = torch.randint(0, 240, (2, 16), dtype=torch.long)
    noisy, _ = sample_noisy_per_block(clean, 4, 240, "bc_full50")
    prev_ids, prev_null = build_prev_token_ids_and_null_mask(clean, eod_token_id=2)
    return dict(
        clean_input_ids=clean,
        noisy_input_ids=noisy,
        decoder_input_ids=shift_right_per_block(clean, 4, 240),
        encoder_attention_mask=make_causal_clean_encoder_attention_mask(16, 4),
        decoder_attention_mask=make_decoder_fuse_cs_ar_attention_mask(16, 4),
        prev_input_ids=prev_ids,
        prev_is_null=prev_null,
    )


def test_export_and_load_v12_adapter_standalone_parity(tmp_path: Path, monkeypatch) -> None:
    import hashlib
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint import FileSystemWriter

    _cpu_model_patches(monkeypatch)
    from megatron_diffar.hf_qwen3_bridge import (
        freeze_base_for_diffar_lora,
        is_v12_adapter_param_name,
        load_hf_qwen3_into_diffar,
        load_v12_adapter_into_diffar,
    )

    export_mod = _load_tool_module("tools/export_v12_adapter.py", "export_v12_adapter_p2")
    hf_dir = tmp_path / "hf_qwen3_export"
    _, hf_cfg = _build_synthetic_hf_qwen3(hf_dir, seed=41)
    model = _build_diffar_from_hf_cfg(hf_cfg, lora_rank=4, lora_alpha=8.0)
    load_hf_qwen3_into_diffar(model, hf_dir)
    freeze_base_for_diffar_lora(model)
    torch.manual_seed(5)
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.copy_(0.05 * torch.randn_like(p))
    adapter_sd = {k: p.detach().clone() for k, p in model.named_parameters() if is_v12_adapter_param_name(k)}
    assert len(adapter_sd) == 52
    assert all(dict(model.named_parameters())[k].requires_grad for k in adapter_sd)

    # Minimal torch_dist checkpoint (adapter tensors + common.pt with Megatron-style args).
    iter_dir = tmp_path / "ckpt" / "iter_0000007"
    iter_dir.mkdir(parents=True)
    dcp.save(adapter_sd, storage_writer=FileSystemWriter(str(iter_dir)))
    fake_base = "/mnt/fake_cluster/hf_models/Qwen3-4B"
    torch.save(
        {
            "iteration": 7,
            "args": argparse.Namespace(
                encoder_num_layers=4, decoder_num_layers=2, diffar_block_size=4,
                diffar_decoder_conditioning="fuse+cs+ar", diffar_gated_lora=True, diffar_lora_rank=4,
                diffar_lora_alpha=8.0, diffar_lora_clean_stream="off", diffar_mask_token_id=240,
                diffar_valid_vocab_size=240, diffar_eod_token_id=2, diffar_no_encoder_final_norm=True,
                diffar_trainable_mask_embedding=True, diffar_fuse_zero_init=True, diffar_init_from_hf=fake_base,
                diffar_corruption_mode="bc_full50", diffar_distill_kl_weight=1.0, diffar_distill_tv_weight=0.0,
                vocab_size=256, padded_vocab_size=256, hidden_size=64, ffn_hidden_size=128,
                num_attention_heads=4, group_query_attention=True, num_query_groups=2, kv_channels=16,
                rotary_base=1000000, rotary_percent=1.0, seq_length=32, max_position_embeddings=32,
                tokenizer_model=fake_base,
            ),
        },
        iter_dir / "common.pt",
    )

    out_dir = tmp_path / "adapter"
    info = export_mod.export_v12_adapter(tmp_path / "ckpt" / "iter_0000007", out_dir, write_model_card=True)
    assert info["tensor_count"] == 52
    cfg_text = (out_dir / "adapter_config.json").read_text()
    readme = (out_dir / "README.md").read_text()
    cfg = json.loads(cfg_text)
    assert cfg["format"] == "diffar_v12_adapter" and cfg["format_version"] == 2
    assert cfg["iteration"] == 7
    assert cfg["base_model_name_or_path"] == "Qwen/Qwen3-4B"
    assert cfg["rotary_base"] == 1000000 and cfg["lora_rank"] == 4 and cfg["lora_alpha"] == 8.0
    assert cfg["valid_vocab_size"] == 240 and cfg["mask_token_id"] == 240 and cfg["block_size"] == 4
    assert cfg["num_query_groups"] == 2 and cfg["no_encoder_final_norm"] is True
    assert cfg["distillation"]["corruption_mode"] == "bc_full50"
    for text in (cfg_text, readme):
        assert "/mnt" not in text and "fake_cluster" not in text
    assert '": "/' not in cfg_text
    sums = dict(reversed(line.split("  ")) for line in (out_dir / "SHA256SUMS").read_text().splitlines())
    for name in ("adapter_model.safetensors", "adapter_config.json", "README.md"):
        assert sums[name] == hashlib.sha256((out_dir / name).read_bytes()).hexdigest()

    # Standalone reload: HF base + adapter == trained model, bit-for-bit (noisy and Clean-AR streams).
    fwd = _fuse_forward_inputs()
    fresh = _build_diffar_from_hf_cfg(hf_cfg, lora_rank=4, lora_alpha=8.0)
    load_hf_qwen3_into_diffar(fresh, hf_dir)
    base_only = _build_diffar_from_hf_cfg(hf_cfg, lora_rank=4, lora_alpha=8.0)
    load_hf_qwen3_into_diffar(base_only, hf_dir)
    load_info = load_v12_adapter_into_diffar(fresh, out_dir, args=argparse.Namespace(rotary_base=1000000))
    assert load_info["loaded_adapter_tensors"] == 52 and load_info["iteration"] == 7
    for m in (model, fresh, base_only):
        m.eval()
    with torch.no_grad():
        noisy_ref, noisy_new, noisy_base = (m(**fwd) for m in (model, fresh, base_only))
        clean_ref, clean_new, clean_base = (m(return_clean_stream_logits=True, **fwd) for m in (model, fresh, base_only))
    assert (noisy_ref - noisy_new).abs().max().item() == 0.0
    assert (clean_ref - clean_new).abs().max().item() == 0.0
    assert torch.equal(clean_new, clean_base), "Clean-AR stream must be untouched by the adapter"
    assert not torch.equal(noisy_new, noisy_base), "adapter had no effect on the noisy stream"

    # Fail-fast guards: RoPE mismatch, architecture mismatch, legacy config without rotary_base.
    with pytest.raises(ValueError, match="rotary_base"):
        load_v12_adapter_into_diffar(fresh, out_dir, args=argparse.Namespace(rotary_base=10000))
    wrong_rank = _build_diffar_from_hf_cfg(hf_cfg, lora_rank=8, lora_alpha=16.0)
    with pytest.raises(ValueError, match="lora_rank"):
        load_v12_adapter_into_diffar(wrong_rank, out_dir)
    legacy_dir = tmp_path / "legacy_adapter"
    legacy_dir.mkdir()
    (legacy_dir / "adapter_model.safetensors").write_bytes((out_dir / "adapter_model.safetensors").read_bytes())
    legacy_cfg = {k: v for k, v in cfg.items() if k != "rotary_base"}
    legacy_cfg["model_args"] = {k: v for k, v in cfg["model_args"].items() if k != "rotary_base"}
    (legacy_dir / "adapter_config.json").write_text(json.dumps(legacy_cfg))
    with pytest.raises(ValueError, match="rotary_base"):
        load_v12_adapter_into_diffar(fresh, legacy_dir)
    load_v12_adapter_into_diffar(fresh, legacy_dir, strict_config=False)


def _gen_args(**kw):
    defaults = dict(
        diffar_block_size=4,
        diffar_mask_token_id=240,
        diffar_eod_token_id=2,
        diffar_attention_backend="dense",
        diffar_decoder_conditioning="fuse+cs+ar",
        diffar_clean_compression="none",
        diffar_clean_compression_rate=1,
        diffar_valid_vocab_size=240,
        sample_valid_vocab_size=None,
        sample_max_new_tokens=10,
        sample_temperature=0.0,
        sample_top_k=1,
        sample_top_p=1.0,
        sample_stop_on_eos=False,
        diffar_refresh_mode="block",
        diffar_refresh_stride=0,
        use_kv_cache=False,
        sample_use_kv_cache=False,
        sample_use_encoder_kv_cache=False,
        diffar_clean_qformer_use_kv_cache=False,
        seq_length=32,
        seed=1234,
        vocab_size=256,
    )
    defaults.update(kw)
    return argparse.Namespace(**defaults)


_CACHED = dict(use_kv_cache=True, sample_use_kv_cache=True, sample_use_encoder_kv_cache=True)


def _nonzero_adapter_gen_model(tmp_path: Path, seed: int):
    from megatron_diffar.hf_qwen3_bridge import freeze_base_for_diffar_lora, load_hf_qwen3_into_diffar

    hf_dir = tmp_path / f"hf_qwen3_gen_{seed}"
    _, hf_cfg = _build_synthetic_hf_qwen3(hf_dir, seed=seed)
    model = _build_diffar_from_hf_cfg(hf_cfg, block_size=4, max_seq_len=32)
    load_hf_qwen3_into_diffar(model, hf_dir)
    freeze_base_for_diffar_lora(model)
    torch.manual_seed(seed + 1)
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.copy_(0.05 * torch.randn_like(p))
    return model.eval()


def test_generate_fuse_token_refresh_cached_parity(tmp_path: Path, monkeypatch) -> None:
    _cpu_model_patches(monkeypatch)
    import megatron_diffar.generate as gen_mod
    from megatron_diffar.generate import generate_diffar

    model = _nonzero_adapter_gen_model(tmp_path, seed=29)
    prompt = torch.randint(0, 240, (1, 6), dtype=torch.long)

    def _capture(args_ns):
        recorded = []
        orig = gen_mod._sample_token_synced

        def wrapped(logits, generator, args, valid_vocab_size):
            recorded.append(logits.detach().clone())
            return orig(logits, generator, args, valid_vocab_size)

        with mock.patch.object(gen_mod, "_sample_token_synced", side_effect=wrapped):
            out = generate_diffar(model, prompt, None, args_ns)
        return out, recorded

    out_tok_ref, lg_tok_ref = _capture(_gen_args(diffar_refresh_mode="token"))
    with mock.patch.object(gen_mod, "generate_stride", wraps=gen_mod.generate_stride) as spy:
        out_tok_cached, lg_tok_cached = _capture(_gen_args(diffar_refresh_mode="token", **_CACHED))
    assert spy.call_count == 1, "cached token refresh must dispatch to generate_stride"
    out_s1_cached, _ = _capture(_gen_args(diffar_refresh_stride=1, **_CACHED))
    out_s1_ref, _ = _capture(_gen_args(diffar_refresh_stride=1))

    assert out_tok_ref.size(1) == 6 + 10
    assert torch.equal(out_tok_ref, out_tok_cached), "cached token refresh != uncached token refresh"
    assert torch.equal(out_tok_ref, out_s1_cached), "token refresh != block refresh stride 1 (cached)"
    assert torch.equal(out_tok_ref, out_s1_ref), "token refresh != block refresh stride 1 (uncached)"
    assert len(lg_tok_ref) == len(lg_tok_cached) == 10
    for step, (a, b) in enumerate(zip(lg_tok_ref, lg_tok_cached)):
        assert (a - b).abs().max().item() < 1e-5, f"step {step} cached token-refresh logit diff"

    for extra in ({}, _CACHED):
        with pytest.raises(ValueError, match="requires --diffar-refresh-mode block"):
            generate_diffar(model, prompt, None, _gen_args(diffar_refresh_mode="token", diffar_refresh_stride=2, **extra))

    # stop_callback halts at the first block boundary where it fires (cached and uncached).
    for extra in ({}, _CACHED):
        seen = []

        def _stop(new_tokens):
            seen.append(int(new_tokens.numel()))
            return int(new_tokens.numel()) >= 4

        out = generate_diffar(model, prompt, None, _gen_args(sample_max_new_tokens=12, **extra), stop_callback=_stop)
        assert seen == [2, 6] and out.size(1) == 6 + 6


class _BracketTokenizer:
    """Toy tokenizer: id i <-> "[i]" (unambiguous substring semantics for stop strings)."""

    eod = 239

    def tokenize(self, text: str) -> list[int]:
        return [int(x) for x in re.findall(r"\[(\d+)\]", text)]

    def detokenize(self, ids) -> str:
        return "".join(f"[{int(i)}]" for i in ids)


def test_lm_eval_diffar_single_pass_cached_until_stop(tmp_path: Path, monkeypatch) -> None:
    _cpu_model_patches(monkeypatch)
    import megatron_diffar.lm_eval_adapter as lea

    model = _nonzero_adapter_gen_model(tmp_path, seed=37)
    lm = object.__new__(lea.MegatronLMEvalModel)
    lm.model = model
    lm.tokenizer = _BracketTokenizer()
    lm.architecture = "diffar"
    lm.device = torch.device("cpu")
    lm._eot_token_id = 239
    lm._eot_from_tokenizer = True
    lm._eval_block_align_prefix = None
    lm.args = _gen_args(
        lm_eval_gen_max_tokens=12,
        lm_eval_cap_task_gen_max_tokens=False,
        lm_eval_keep_leading_bos=False,
        sample_eos_token_id=None,
    )
    torch.manual_seed(11)
    context = lm.tokenizer.detokenize(torch.randint(0, 200, (6,)).tolist())
    calls = []
    lengths = []
    real_generate = lea.generate_diffar

    def _spy(*a, **kw):
        calls.append(1)
        out = real_generate(*a, **kw)
        lengths.append(int(out.size(1)))
        return out

    # Reference: legacy chunked loop, only the implicit EOT stop.
    with mock.patch.object(lea, "generate_diffar", side_effect=_spy):
        full = lm._generate_text(context, {"max_gen_toks": 12, "until": []})
    full_ids = lm.tokenizer.tokenize(full)
    assert len(full_ids) == 12, f"reference generation ended early ({len(full_ids)} tokens); pick another seed"
    # Stop string inside the 3rd block (prompt len 6, S=4 -> generated idx 6..9 form block 3).
    stop = lm.tokenizer.detokenize(full_ids[6:8])
    assert full.find(stop) == len(lm.tokenizer.detokenize(full_ids[:6]))
    expected = full[: full.find(stop)]

    calls.clear(); lengths.clear()
    for k, v in _CACHED.items():
        setattr(lm.args, k, v)
    with mock.patch.object(lea, "generate_diffar", side_effect=_spy):
        cached = lm._generate_text(context, {"max_gen_toks": 12, "until": [stop]})
    assert len(calls) == 1, f"single-pass cached generation expected 1 call, got {len(calls)}"
    assert lengths == [6 + 10], f"generation should halt at the end of block 3, got {lengths}"
    assert cached == expected

    calls.clear()
    for k in _CACHED:
        setattr(lm.args, k, False)
    with mock.patch.object(lea, "generate_diffar", side_effect=_spy):
        legacy = lm._generate_text(context, {"max_gen_toks": 12, "until": [stop]})
    assert len(calls) == 3 and legacy == expected

    # Prefix budget + EOS stop overrides.
    assert lm._max_generation_prefix_length(12) == 32 - 4
    lm.args.sample_use_kv_cache = True
    assert lm._max_generation_prefix_length(12) == 32 - 12
    assert lm._max_generation_prefix_length(2) == 32 - 4
    ov = lm._generation_overrides({}, 12)
    assert ov["sample_stop_on_eos"] is True and ov["sample_eos_token_id"] == 239
    lm._eot_from_tokenizer = False
    assert "sample_stop_on_eos" not in lm._generation_overrides({}, 12)


def test_launcher_wsd_branch_anneal_from_iter_80000(tmp_path: Path) -> None:
    from megatron.core.enums import ModelType
    from megatron.core.optimizer_param_scheduler import OptimizerParamScheduler
    from megatron.training.arguments import parse_args, validate_args
    import megatron_diffar.pretrain_diffar as pre_mod

    src_ckpts = tmp_path / "run100b" / "checkpoints"
    anneal_root = tmp_path / "anneal"
    branch_env = {
        "LOAD_CHECKPOINT_PATH": str(src_ckpts),
        "CKPT_STEP": "80000",
        "OVERRIDE_OPT_PARAM_SCHEDULER": "1",
        "DATASET_PRESET": "blend",
        "EXTRA_MEMMAP_WEIGHT": "0.50",
        "TRAIN_ITERS": "83815",
        "LR_DECAY_ITERS": "83815",
        "LR_WSD_DECAY_ITERS": "3815",
        "OUTPUT_ROOT": str(anneal_root),
        "NNODES": "8",
        "GPUS_PER_NODE": "8",
    }
    header, lines = _v12_launcher_dry_run(branch_env)
    assert _arg_value(lines, "--load") == str(src_ckpts)
    assert _arg_value(lines, "--ckpt-step") == "80000"
    assert "--override-opt_param-scheduler" in lines
    assert "--finetune" not in lines
    assert _arg_value(lines, "--save") == str(anneal_root / "checkpoints")
    assert _arg_value(lines, "--lr-wsd-decay-iters") == "3815"
    assert _arg_value(lines, "--diffar-extra-memmap-weight") == "0.50"

    with mock.patch.object(sys, "argv", ["pretrain_diffar.py"] + lines):
        args = parse_args(extra_args_provider=pre_mod.add_diffar_args)
    args.rank, args.world_size, args.model_type = 0, 64, ModelType.encoder_or_decoder
    validate_args(args)
    assert args.ckpt_step == 80000 and args.override_opt_param_scheduler is True
    assert args.load == str(src_ckpts) and not args.finetune
    assert not args.use_checkpoint_opt_param_scheduler

    class _Opt:
        param_groups = [{"lr": 0.0, "weight_decay": 0.0}]

    gbs = int(args.global_batch_size)
    sched = OptimizerParamScheduler(
        _Opt(),
        init_lr=0.0,
        max_lr=float(args.lr),
        min_lr=float(args.min_lr),
        lr_warmup_steps=int(args.lr_warmup_iters) * gbs,
        lr_decay_steps=int(args.lr_decay_iters) * gbs,
        lr_decay_style=args.lr_decay_style,
        start_wd=float(args.weight_decay),
        end_wd=float(args.weight_decay),
        wd_incr_steps=int(args.train_iters) * gbs,
        wd_incr_style="constant",
        use_checkpoint_opt_param_scheduler=bool(args.use_checkpoint_opt_param_scheduler),
        override_opt_param_scheduler=bool(args.override_opt_param_scheduler),
        wsd_decay_steps=int(args.lr_wsd_decay_iters) * gbs,
        lr_wsd_decay_style=args.lr_wsd_decay_style,
    )

    def _lr_at(it: int) -> float:
        sched.num_steps = it * gbs
        return sched.get_lr(_Opt.param_groups[0])

    assert _lr_at(79000) == pytest.approx(2.5e-4)
    assert _lr_at(80000) == pytest.approx(2.5e-4)
    assert 2.0e-5 < _lr_at(81907) < 2.5e-4
    assert _lr_at(83815) == pytest.approx(2.0e-5)

    # Once the branch run has its own checkpoint, AUTO_RESUME resumes it in place (no branch flags).
    (anneal_root / "checkpoints").mkdir(parents=True)
    (anneal_root / "checkpoints" / "latest_checkpointed_iteration.txt").write_text("80500\n")
    header, lines = _v12_launcher_dry_run(branch_env)
    assert _arg_value(lines, "--load") == str(anneal_root / "checkpoints")
    assert "--ckpt-step" not in lines and "--override-opt_param-scheduler" not in lines

    # Default 100B launch: hooks are inert.
    _, lines = _v12_launcher_dry_run({"NNODES": "8", "GPUS_PER_NODE": "8"})
    assert "--ckpt-step" not in lines and "--override-opt_param-scheduler" not in lines and "--load" not in lines


def test_eval_v12_suite_helpers_and_cli(tmp_path: Path) -> None:
    suite = _load_tool_module("scripts/bench/eval_v12_suite.py", "eval_v12_suite_p2")
    assert suite.parse_int_list("1,4,8,16") == [1, 4, 8, 16]
    assert suite.parse_tasks("val_nll,gsm8k") == ["val_nll", "gsm8k"]
    with pytest.raises(ValueError):
        suite.parse_tasks("mmlu")
    assert suite.shard_rows(list(range(10)), 1, 4) == [1, 5, 9]
    assert sorted(sum((suite.shard_rows(list(range(10)), r, 3) for r in range(3)), [])) == list(range(10))

    assert suite.extract_last_boxed(r"so \boxed{\frac{1}{2}} and \boxed{18}") == "18"
    assert suite.extract_last_boxed(r"\boxed{\left( 3, \frac{\pi}{2} \right)}") == r"\left( 3, \frac{\pi}{2} \right)"
    assert suite.grade_gsm8k(r"... total is \boxed{1,800}.", "1800")
    assert suite.grade_gsm8k("The answer is 42", "42")
    assert not suite.grade_gsm8k(r"\boxed{41}", "42")
    assert suite.grade_math(r"\boxed{\dfrac{14}{3}}", r"\frac{14}{3}")
    assert not suite.grade_math("no box here", "9")

    prompt = "Write a solution:\n```python\ndef add(a, b):\n    \"\"\"Add.\"\"\"\n\n```"
    test = "\n\ndef check(candidate):\n    assert candidate(2, 3) == 5\n"
    good = "Here you go:\n```python\ndef add(a, b):\n    return a + b\n```"
    bad = "```python\ndef add(a, b):\n    return a - b\n```"
    truncated = "```python\ndef add(a, b):\n    return a + b\n"
    for resp, expect in ((good, True), (bad, False), (truncated, True)):
        program = suite.build_humaneval_program(prompt, resp, "add", test)
        ok, _ = suite.run_humaneval_program(program, timeout_s=20)
        assert ok is expect, (resp, program)
    ok, err = suite.run_humaneval_program("while True:\n    pass\n", timeout_s=1)
    assert not ok and err == "timeout"

    ds = tmp_path / "ds"
    ds.mkdir()
    (ds / "gsm8k.jsonl").write_text('{"turns": ["q1"], "gold": {"answer": "1"}}\n{"turns": ["q2"], "gold": {"answer": "2"}}\n')
    assert len(suite.load_jsonl(ds / "gsm8k.jsonl", limit=1)) == 1
    ok, extra = suite.grade_row("gsm8k", suite.load_jsonl(ds / "gsm8k.jsonl")[1], r"\boxed{2}")
    assert ok and extra["pred"] == "2"

    res = subprocess.run([sys.executable, str(PROJECT_ROOT / "scripts/bench/eval_v12_suite.py"), "--help"], capture_output=True, text=True)
    assert res.returncode == 0 and "--diffar-load-adapter" in res.stdout and "--eval-dataset-dir" in res.stdout
    a = suite.build_parser().parse_args(["--out-dir", str(tmp_path / "o"), "--diffar-init-from-hf", "hf", "--diffar-load-adapter", "ad",
                                         "--eval-dataset-dir", str(ds), "--val-bin", "v.bin", "--strides", "1,16"])
    suite.validate_cli(a)
    assert a.stride_list == [1, 16] and a.task_list == ["val_nll", "gsm8k", "math500", "humaneval"]
    with pytest.raises(SystemExit):
        suite.validate_cli(suite.build_parser().parse_args(["--out-dir", "o", "--diffar-init-from-hf", "hf", "--strides", "32"]))


# ---------------------------------------------------------------------------
# Tier 1 / Tier 2 / Tier 3 inference acceleration unit tests
# ---------------------------------------------------------------------------


def test_tier2_fused_gated_lora_eval_parity() -> None:
    from megatron_diffar.lora import LoRAStreamState, StreamRoutedGatedLoRALinear, lora_stream_context

    class _NormLinear(torch.nn.Module):
        def __init__(self, d_in: int, d_out: int) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.randn(d_out, d_in) * 0.05)
            self.layer_norm_weight = torch.nn.Parameter(torch.ones(d_in) + 0.1 * torch.randn(d_in))
            self.eps = 1e-6

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xn = F.rms_norm(x.float(), (x.size(-1),), self.layer_norm_weight.float(), self.eps).to(x.dtype)
            return F.linear(xn, self.weight)

    torch.manual_seed(123)
    state = LoRAStreamState(mode="off", clean_len=None)
    for base in (_NormLinear(64, 128), torch.nn.Linear(64, 128, bias=False)):
        wrapped = StreamRoutedGatedLoRALinear(base, rank=16, alpha=32.0, stream_state=state)
        with torch.no_grad():
            wrapped.lora_AG.copy_(0.05 * torch.randn_like(wrapped.lora_AG))
            wrapped.lora_B.copy_(0.05 * torch.randn_like(wrapped.lora_B))

        x = torch.randn(8, 2, 64, dtype=torch.float32)
        for clean_len in (0, 4, 8):
            with torch.enable_grad(), lora_stream_context(state, clean_len):
                y_train = wrapped(x).detach()
            with torch.inference_mode(), lora_stream_context(state, clean_len):
                y_eval = wrapped(x)
            diff = (y_train - y_eval).abs().max().item()
            assert diff < 1e-6, f"Tier 2 eval vs train LoRA diff={diff} (clean_len={clean_len})"
            if clean_len > 0:
                with torch.inference_mode():
                    y_base = base(x)
                assert torch.equal(y_eval[:clean_len], y_base[:clean_len]), "Clean-AR bypass drifted"


def test_tier1_parallel_prefill_static_bhsd_cache_parity(tmp_path: Path, monkeypatch) -> None:
    _cpu_model_patches(monkeypatch)
    import megatron_diffar.generate as gen_mod
    import megatron_diffar.lm_eval_adapter as lea

    model = _nonzero_adapter_gen_model(tmp_path, seed=61)
    # Multi-block prompts: aligned (12 = 3 blocks), unaligned (14 = 3 blocks + residual 2), and sliding (24 + 12 > 32).
    for plen, gen_len in ((12, 12), (14, 10), (24, 12)):
        torch.manual_seed(plen * 10 + gen_len)
        prompt = torch.randint(0, 240, (2 if plen == 12 else 1, plen), dtype=torch.long)
        for mode, stride in (("block", 0), ("block", 2), ("token", 0)):
            ref_args = _gen_args(
                diffar_refresh_mode=mode,
                diffar_refresh_stride=stride,
                sample_max_new_tokens=gen_len,
            )
            cac_args = _gen_args(
                diffar_refresh_mode=mode,
                diffar_refresh_stride=stride,
                sample_max_new_tokens=gen_len,
                sample_use_cuda_graph=False,
                **_CACHED,
            )
            ref_logits, cac_logits = [], []
            orig = gen_mod._sample_token_synced

            def _rec(bucket):
                def _w(logits, generator, args, valid_vocab_size):
                    bucket.append(logits.detach().clone())
                    return orig(logits, generator, args, valid_vocab_size)
                return _w

            with mock.patch.object(gen_mod, "_sample_token_synced", side_effect=_rec(ref_logits)):
                out_ref = gen_mod.generate_diffar(model, prompt, None, ref_args)
            with mock.patch.object(gen_mod, "_sample_token_synced", side_effect=_rec(cac_logits)):
                out_cac = gen_mod.generate_diffar(model, prompt, None, cac_args)

            assert torch.equal(out_ref, out_cac), f"Mismatch for plen={plen}, gen={gen_len}, mode={mode}, stride={stride}"
            assert len(ref_logits) == len(cac_logits) == gen_len
            for s, (a, b) in enumerate(zip(ref_logits, cac_logits)):
                d = (a - b).abs().max().item()
                assert d < 1e-5, f"Logit diff={d} at step {s} (plen={plen}, mode={mode}, stride={stride})"

    # Verify --sample-use-cuda-graph / --no-sample-use-cuda-graph CLI flags across all 3 entrypoints.
    p_gen = gen_mod._add_sampling_args(argparse.ArgumentParser())
    assert p_gen.parse_args([]).sample_use_cuda_graph is True
    assert p_gen.parse_args(["--no-sample-use-cuda-graph"]).sample_use_cuda_graph is False
    p_eval = lea._add_eval_args(argparse.ArgumentParser())
    assert p_eval.parse_args(["--eval-architecture", "diffar", "--lm-eval-output-path", "o"]).sample_use_cuda_graph is True
    assert p_eval.parse_args(
        ["--eval-architecture", "diffar", "--lm-eval-output-path", "o", "--no-sample-use-cuda-graph"]
    ).sample_use_cuda_graph is False
    suite = _load_tool_module("scripts/bench/eval_v12_suite.py", "eval_v12_suite_opt")
    assert suite.build_parser().parse_args(["--out-dir", "o"]).sample_use_cuda_graph is True
    assert suite.build_parser().parse_args(["--out-dir", "o", "--no-sample-use-cuda-graph"]).sample_use_cuda_graph is False


def test_wsd_override_syncs_param_group_min_and_max_lr() -> None:
    """[v1.2-M1] override_opt_param_scheduler must overwrite stale pg['min_lr']/['max_lr']."""
    from megatron.core.optimizer_param_scheduler import OptimizerParamScheduler

    class _Opt:
        def __init__(self) -> None:
            self.param_groups = [
                {"lr": 2.5e-4, "max_lr": 2.5e-4, "min_lr": 2.0e-5, "lr_mult": 1.0, "weight_decay": 0.01},
                {"lr": 5.0e-4, "max_lr": 5.0e-4, "min_lr": 4.0e-5, "lr_mult": 2.0, "weight_decay": 0.01},
            ]

    gbs = 512
    opt = _Opt()
    sched = OptimizerParamScheduler(
        opt,
        init_lr=0.0,
        max_lr=2.5e-4,
        min_lr=2.5e-6,
        lr_warmup_steps=954 * gbs,
        lr_decay_steps=60000 * gbs,
        lr_decay_style="WSD",
        start_wd=0.01,
        end_wd=0.01,
        wd_incr_steps=60000 * gbs,
        wd_incr_style="constant",
        use_checkpoint_opt_param_scheduler=False,
        override_opt_param_scheduler=True,
        wsd_decay_steps=30000 * gbs,
        lr_wsd_decay_style="cosine",
    )
    # Simulate loading a Run 1 checkpoint state with min_lr=2.0e-5
    ckpt_sd = {
        "max_lr": 2.5e-4,
        "min_lr": 2.0e-5,
        "lr_warmup_steps": 954 * gbs,
        "lr_decay_steps": 95368 * gbs,
        "lr_decay_style": "WSD",
        "num_steps": 30000 * gbs,
        "start_wd": 0.01,
        "end_wd": 0.01,
        "wd_incr_steps": 95368 * gbs,
        "wd_incr_style": "constant",
    }
    sched.load_state_dict(ckpt_sd)
    assert opt.param_groups[0]["min_lr"] == pytest.approx(2.5e-6)
    assert opt.param_groups[0]["max_lr"] == pytest.approx(2.5e-4)
    assert opt.param_groups[1]["min_lr"] == pytest.approx(5.0e-6)
    assert opt.param_groups[1]["max_lr"] == pytest.approx(5.0e-4)

    sched.num_steps = 60000 * gbs
    sched.step(0)
    assert opt.param_groups[0]["lr"] == pytest.approx(2.5e-6)
    assert opt.param_groups[1]["lr"] == pytest.approx(5.0e-6)


def test_eval_v12_suite_thinking_humaneval_slice_and_eod(tmp_path: Path) -> None:
    """[v1.2-M2] & [v1.2-M3] unit checks for thinking stripping, HumanEval, negative-slice guard, and eod sync."""
    from types import SimpleNamespace
    from megatron_diffar.hf_qwen3_bridge import diffar_adapter_fingerprint

    suite = _load_tool_module("scripts/bench/eval_v12_suite.py", "eval_v12_suite_v12_fixes")

    # <think>...</think> stripping & unclosed <think>
    assert suite.strip_thinking("<think>\nhelper 999\n</think>\n\nThe answer is \\boxed{42}.") == (
        "The answer is \\boxed{42}.",
        False,
    )
    assert suite.strip_thinking("<think>still thinking 42") == ("", True)
    assert suite.extract_gsm8k_answer("<think>fake 999</think>\\boxed{7}") == "7"
    assert suite.extract_gsm8k_answer("<think>no close 7") == ""
    assert suite.grade_gsm8k("<think>oops 42", "42") is False
    assert suite.grade_math("<think>wrong \\boxed{1}</think>\\boxed{2}", "2") is True
    assert suite.grade_math("<think>unclosed \\boxed{2}", "2") is False

    # Unfenced OpenAI HumanEval prompt + full def completion (relying on prompt imports)
    raw_prompt = (
        "from typing import List\n\n"
        "def has_pos(nums: List[float]) -> bool:\n"
        "    \"\"\"True if any element > 0.\"\"\"\n"
    )
    test = "\n\ndef check(candidate):\n    assert candidate([-1.0, 2.0]) is True\n    assert candidate([-1.0]) is False\n"
    full_resp = "<think>Check sign.</think>\n```python\ndef has_pos(nums: List[float]) -> bool:\n    return any(x > 0 for x in nums)\n```"
    body_resp = "```python\n    return any(x > 0 for x in nums)\n```"
    unclosed_resp = "<think>```python\ndef has_pos(nums): return True\n```"

    for resp, expected in ((full_resp, True), (body_resp, True)):
        prog = suite.build_humaneval_program(raw_prompt, resp, "has_pos", test)
        ok, err = suite.run_humaneval_program(prog, timeout_s=15)
        assert ok is expected, (resp, prog, err)
    assert suite.build_humaneval_program(raw_prompt, unclosed_resp, "has_pos", test) == ""
    ok_u, info_u = suite.grade_row(
        "humaneval", {"turns": [raw_prompt], "gold": {"entry_point": "has_pos", "test": test}}, unclosed_resp
    )
    assert ok_u is False and "unclosed" in info_u["stderr_tail"]

    # Negative-slice prompt guard & thinking-mode defaults
    assert suite.truncate_prompt_ids([1, 2, 3, 4, 5], seq_length=10, max_new_tokens=6) == [2, 3, 4, 5]
    assert suite.truncate_prompt_ids([1, 2, 3], seq_length=10, max_new_tokens=6) == [1, 2, 3]
    with pytest.raises(ValueError):
        suite.truncate_prompt_ids([1, 2, 3], seq_length=10, max_new_tokens=10)
    with pytest.raises(ValueError):
        suite.truncate_prompt_ids([1, 2, 3], seq_length=10, max_new_tokens=12)
    assert suite.resolve_thinking_modes("both") == ["no_thinking", "thinking"]
    assert suite.resolve_max_new_tokens("gsm8k", "thinking", None, 8192) == 4096
    with pytest.raises(ValueError):
        suite.resolve_max_new_tokens("gsm8k", "thinking", None, 2048)

    # eod_token_id inference, sync, and adapter fingerprint inclusion
    assert suite.infer_eod_token_id(None, {"eod_token_id": 151645}) == 151645
    assert suite.infer_eod_token_id(None, {}, ckpt_args=SimpleNamespace(diffar_eod_token_id=151643)) == 151643
    assert suite.infer_eod_token_id(151643, {"eod_token_id": 151645}) == 151643
    assert suite.infer_eod_token_id(None, None, None, dataset_preset="fineweb_only") == 151643
    assert suite.infer_eod_token_id(None, None, None, dataset_preset="blend") == 151645
    dummy_model = SimpleNamespace(
        diffar_config=SimpleNamespace(
            encoder_num_layers=31, decoder_num_layers=5, diff_block_size=16,
            decoder_conditioning="fuse+cs+ar", encoder_final_norm=False,
            gated_lora=True, lora_rank=128, lora_alpha=256.0, lora_clean_stream="bypass",
            valid_vocab_size=151669, mask_token_id=151669, eod_token_id=151643,
            vocab_size=151936, rotary_base=1000000.0,
        ),
        config=SimpleNamespace(
            hidden_size=2560, ffn_hidden_size=9728, num_attention_heads=32,
            num_query_groups=8, kv_channels=128, rotary_base=1000000.0,
        ),
    )
    dummy_args = SimpleNamespace(diffar_eod_token_id=151643)
    suite.sync_eod_token_id(dummy_model, dummy_args, 151645)
    assert dummy_model.diffar_config.eod_token_id == 151645
    assert dummy_args.diffar_eod_token_id == 151645
    fp = diffar_adapter_fingerprint(dummy_model)
    assert fp["eod_token_id"] == 151645

    # CLI flags present
    parsed = suite.build_parser().parse_args(
        ["--out-dir", str(tmp_path), "--thinking-mode", "thinking", "--eod-token-id", "151645"]
    )
    assert parsed.thinking_mode == "thinking"
    assert parsed.eod_token_id == 151645


def test_generate_batch_gt1_eos_stopping(tmp_path: Path, monkeypatch) -> None:
    """[v1.2-M4] B=2 halts once all rows hit EOS and pads earlier-finished rows with EOS."""
    _cpu_model_patches(monkeypatch)
    import megatron_diffar.generate as gen_mod

    eos = 7
    model = _nonzero_adapter_gen_model(tmp_path, seed=71)
    prompt = torch.randint(10, 200, (2, 8), dtype=torch.long)

    for mode, stride, cached in (("block", 0, False), ("block", 0, True), ("block", 2, True)):
        # Script emitted tokens: row 0 emits EOS at step 2; row 1 emits EOS at step 4 (max_new_tokens=12).
        step_counter = {"i": 0}
        script = {
            0: torch.tensor([[11], [21]]),
            1: torch.tensor([[12], [22]]),
            2: torch.tensor([[eos], [23]]),
            3: torch.tensor([[99], [24]]),   # row 0 must be padded with eos (not 99)
            4: torch.tensor([[88], [eos]]),  # both finished -> stop at length 5
            5: torch.tensor([[77], [66]]),   # must never be reached
        }

        def _scripted_sample(logits, generator, args, valid_vocab_size):
            idx = step_counter["i"]
            step_counter["i"] += 1
            return script[idx].to(device=logits.device, dtype=torch.long)

        args = _gen_args(
            diffar_refresh_mode=mode,
            diffar_refresh_stride=stride,
            sample_max_new_tokens=12,
            sample_stop_on_eos=True,
            sample_eos_token_id=eos,
            sample_use_cuda_graph=False,
            **(_CACHED if cached else {}),
        )
        with mock.patch.object(gen_mod, "_sample_token_synced", side_effect=_scripted_sample):
            out = gen_mod.generate_diffar(model, prompt, argparse.Namespace(eod=eos, eos_token_id=eos), args)

        gen = out[:, prompt.size(1) :]
        assert step_counter["i"] == 5, f"Expected early stop at 5 steps, got {step_counter['i']} ({mode},{stride},{cached})"
        assert gen.tolist() == [[11, 12, eos, eos, eos], [21, 22, 23, 24, eos]], gen.tolist()

