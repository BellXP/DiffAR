"""CUDA parity checks for E2D2 FlexAttention.

Run:
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/path/to/Megatron-LM:. python megatron_e2d2/test_flex_attention_parity.py
"""

from __future__ import annotations

import math
import tempfile
from copy import deepcopy

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.attention.flex_attention import flex_attention

from megatron.core import parallel_state
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.transformer_config import MLATransformerConfig, TransformerConfig

from megatron_e2d2.masks import (
    make_causal_clean_encoder_allowed_mask,
    make_causal_clean_encoder_attention_mask,
    make_causal_clean_encoder_flex_attention_mask,
    make_compressed_encoder_allowed_mask,
    make_compressed_encoder_attention_mask,
    make_compressed_encoder_flex_attention_mask,
    make_decoder_causal_clean_stream_allowed_mask,
    make_decoder_causal_clean_stream_attention_mask,
    make_decoder_causal_clean_stream_flex_attention_mask,
    make_decoder_clean_stream_allowed_mask,
    make_decoder_clean_stream_attention_mask,
    make_decoder_clean_stream_flex_attention_mask,
    make_decoder_full_latents_allowed_mask,
    make_decoder_full_latents_attention_mask,
    make_decoder_full_latents_flex_attention_mask,
    make_decoder_full_prefix_allowed_mask,
    make_decoder_full_prefix_attention_mask,
    make_decoder_full_prefix_flex_attention_mask,
    make_decoder_prefix_clean_latent_allowed_mask,
    make_decoder_prefix_clean_latent_attention_mask,
    make_decoder_prefix_clean_latent_bidirectional_allowed_mask,
    make_decoder_prefix_clean_latent_bidirectional_flex_attention_mask,
    make_decoder_prefix_clean_latent_flex_attention_mask,
)
from megatron_e2d2.model import E2D2ARModel, E2D2ModelConfig


def _init_distributed() -> None:
    if not dist.is_initialized():
        init_file = tempfile.NamedTemporaryFile(delete=False)
        init_file.close()
        dist.init_process_group(
            "gloo",
            rank=0,
            world_size=1,
            init_method=f"file://{init_file.name}",
        )
    if not parallel_state.model_parallel_is_initialized():
        parallel_state.initialize_model_parallel(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            context_parallel_size=1,
        )
    model_parallel_cuda_manual_seed(1234)


def _direct_flex_case(
    name: str,
    allowed_mask: torch.Tensor,
    flex_mask,
    batch_size: int = 2,
    num_heads: int = 3,
    head_dim: int = 16,
) -> None:
    q_len, kv_len = allowed_mask.shape
    q = torch.randn(batch_size, num_heads, q_len, head_dim, device="cuda")
    k = torch.randn(batch_size, num_heads, kv_len, head_dim, device="cuda")
    v = torch.randn(batch_size, num_heads, kv_len, head_dim, device="cuda")
    scale = 1.0 / math.sqrt(head_dim)

    dense = F.scaled_dot_product_attention(
        q,
        k,
        v,
        attn_mask=allowed_mask.unsqueeze(0).unsqueeze(0),
        dropout_p=0.0,
        scale=scale,
    )
    flex = flex_attention(q, k, v, block_mask=flex_mask.block_mask, scale=scale)
    diff = (dense - flex).abs().max().item()
    print(f"direct {name}: max_diff={diff:.3e}")
    assert diff < 5e-4, (name, diff)


def _base_config(config_cls, use_mla: bool):
    kwargs = dict(
        num_layers=1,
        hidden_size=64,
        num_attention_heads=4,
        num_query_groups=4,
        ffn_hidden_size=128,
        kv_channels=16,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        add_bias_linear=False,
        params_dtype=torch.float32,
        normalization="LayerNorm",
        transformer_impl="local",
        recompute_modules=[],
    )
    if use_mla:
        kwargs.update(
            multi_latent_attention=True,
            q_lora_rank=None,
            kv_lora_rank=32,
            qk_head_dim=8,
            qk_pos_emb_head_dim=8,
            v_head_dim=16,
            qk_layernorm=True,
            rope_type="rope",
            apply_rope_fusion=False,
        )
    return config_cls(**kwargs)


def _model_pair(use_mla: bool):
    config_cls = MLATransformerConfig if use_mla else TransformerConfig
    dense_config = _base_config(config_cls, use_mla)
    dense_encoder_config = deepcopy(dense_config)
    dense_e2d2_config = E2D2ModelConfig(
        encoder_num_layers=1,
        decoder_num_layers=1,
        vocab_size=128,
        max_sequence_length=16,
        diff_block_size=4,
        mask_token_id=127,
        attention_backend="dense",
        decoder_conditioning="ar_prefix_with_clean_latent",
        clean_compression="linear",
        clean_compression_rate=2,
    )
    flex_config = deepcopy(dense_config)
    flex_encoder_config = deepcopy(dense_encoder_config)
    flex_e2d2_config = E2D2ModelConfig(
        **{**dense_e2d2_config.__dict__, "attention_backend": "flex"}
    )

    dense_model = E2D2ARModel(
        dense_config,
        dense_encoder_config,
        dense_e2d2_config,
        transformer_impl="local",
    ).cuda().eval()
    flex_model = E2D2ARModel(
        flex_config,
        flex_encoder_config,
        flex_e2d2_config,
        transformer_impl="local",
    ).cuda().eval()
    flex_model.load_state_dict(dense_model.state_dict(), strict=True)
    return dense_model, flex_model


def _full_prefix_model_pair(use_mla: bool):
    config_cls = MLATransformerConfig if use_mla else TransformerConfig
    dense_config = _base_config(config_cls, use_mla)
    dense_encoder_config = deepcopy(dense_config)
    dense_e2d2_config = E2D2ModelConfig(
        encoder_num_layers=1,
        decoder_num_layers=1,
        vocab_size=128,
        max_sequence_length=16,
        diff_block_size=4,
        mask_token_id=127,
        attention_backend="dense",
        decoder_conditioning="ar_full_causal_prefix",
    )
    flex_config = deepcopy(dense_config)
    flex_encoder_config = deepcopy(dense_encoder_config)
    flex_e2d2_config = E2D2ModelConfig(
        **{**dense_e2d2_config.__dict__, "attention_backend": "flex"}
    )

    dense_model = E2D2ARModel(
        dense_config,
        dense_encoder_config,
        dense_e2d2_config,
        transformer_impl="local",
    ).cuda().eval()
    flex_model = E2D2ARModel(
        flex_config,
        flex_encoder_config,
        flex_e2d2_config,
        transformer_impl="local",
    ).cuda().eval()
    flex_model.load_state_dict(dense_model.state_dict(), strict=True)
    return dense_model, flex_model


def _full_latents_model_pair(use_mla: bool):
    config_cls = MLATransformerConfig if use_mla else TransformerConfig
    dense_config = _base_config(config_cls, use_mla)
    dense_encoder_config = deepcopy(dense_config)
    dense_e2d2_config = E2D2ModelConfig(
        encoder_num_layers=1,
        decoder_num_layers=1,
        vocab_size=128,
        max_sequence_length=16,
        diff_block_size=4,
        mask_token_id=127,
        attention_backend="dense",
        decoder_conditioning="ar_prefix_with_full_latents",
        clean_compression="linear",
        clean_compression_rate=2,
    )
    flex_config = deepcopy(dense_config)
    flex_encoder_config = deepcopy(dense_encoder_config)
    flex_e2d2_config = E2D2ModelConfig(
        **{**dense_e2d2_config.__dict__, "attention_backend": "flex"}
    )

    dense_model = E2D2ARModel(
        dense_config,
        dense_encoder_config,
        dense_e2d2_config,
        transformer_impl="local",
    ).cuda().eval()
    flex_model = E2D2ARModel(
        flex_config,
        flex_encoder_config,
        flex_e2d2_config,
        transformer_impl="local",
    ).cuda().eval()
    flex_model.load_state_dict(dense_model.state_dict(), strict=True)
    return dense_model, flex_model


def _clean_stream_model_pair(use_mla: bool):
    config_cls = MLATransformerConfig if use_mla else TransformerConfig
    dense_config = _base_config(config_cls, use_mla)
    dense_encoder_config = deepcopy(dense_config)
    dense_e2d2_config = E2D2ModelConfig(
        encoder_num_layers=1,
        decoder_num_layers=1,
        vocab_size=128,
        max_sequence_length=16,
        diff_block_size=4,
        mask_token_id=127,
        attention_backend="dense",
        decoder_conditioning="ar_prefix_with_clean_stream",
        clean_compression="linear",
        clean_compression_rate=2,
    )
    flex_config = deepcopy(dense_config)
    flex_encoder_config = deepcopy(dense_encoder_config)
    flex_e2d2_config = E2D2ModelConfig(
        **{**dense_e2d2_config.__dict__, "attention_backend": "flex"}
    )

    dense_model = E2D2ARModel(
        dense_config,
        dense_encoder_config,
        dense_e2d2_config,
        transformer_impl="local",
    ).cuda().eval()
    flex_model = E2D2ARModel(
        flex_config,
        flex_encoder_config,
        flex_e2d2_config,
        transformer_impl="local",
    ).cuda().eval()
    flex_model.load_state_dict(dense_model.state_dict(), strict=True)
    return dense_model, flex_model


def _causal_clean_stream_model_pair(use_mla: bool):
    config_cls = MLATransformerConfig if use_mla else TransformerConfig
    dense_config = _base_config(config_cls, use_mla)
    dense_encoder_config = deepcopy(dense_config)
    dense_e2d2_config = E2D2ModelConfig(
        encoder_num_layers=1,
        decoder_num_layers=1,
        vocab_size=128,
        max_sequence_length=16,
        diff_block_size=4,
        mask_token_id=127,
        attention_backend="dense",
        decoder_conditioning="ar_prefix_with_causal_clean_stream",
    )
    flex_config = deepcopy(dense_config)
    flex_encoder_config = deepcopy(dense_encoder_config)
    flex_e2d2_config = E2D2ModelConfig(
        **{**dense_e2d2_config.__dict__, "attention_backend": "flex"}
    )

    dense_model = E2D2ARModel(
        dense_config,
        dense_encoder_config,
        dense_e2d2_config,
        transformer_impl="local",
    ).cuda().eval()
    flex_model = E2D2ARModel(
        flex_config,
        flex_encoder_config,
        flex_e2d2_config,
        transformer_impl="local",
    ).cuda().eval()
    flex_model.load_state_dict(dense_model.state_dict(), strict=True)
    return dense_model, flex_model


def _model_case(name: str, use_mla: bool) -> None:
    torch.manual_seed(100 + int(use_mla))
    dense_model, flex_model = _model_pair(use_mla)
    clean = torch.randint(0, 127, (2, 16), device="cuda")
    noisy = clean.clone()
    noisy[:, 4:8] = 127
    prefix = clean.clone()
    decoder_input = clean.clone()

    dense_encoder_mask = make_compressed_encoder_attention_mask(16, 4, 2, device="cuda")
    dense_decoder_mask = make_decoder_prefix_clean_latent_attention_mask(16, 4, 2, device="cuda")
    flex_encoder_mask = make_compressed_encoder_flex_attention_mask(16, 4, 2, 2, device="cuda")
    flex_decoder_mask = make_decoder_prefix_clean_latent_flex_attention_mask(16, 4, 2, 2, device="cuda")

    with torch.no_grad():
        dense_logits = dense_model(
            clean,
            noisy,
            decoder_input,
            dense_encoder_mask,
            dense_decoder_mask,
            prefix_input_ids=prefix,
            return_logits=True,
        )
        flex_logits = flex_model(
            clean,
            noisy,
            decoder_input,
            flex_encoder_mask,
            flex_decoder_mask,
            prefix_input_ids=prefix,
            return_logits=True,
        )
    diff = (dense_logits - flex_logits).abs().max().item()
    print(f"model {name}: max_diff={diff:.3e}")
    assert diff < 1e-3, (name, diff)


def _full_prefix_model_case(name: str, use_mla: bool) -> None:
    torch.manual_seed(300 + int(use_mla))
    dense_model, flex_model = _full_prefix_model_pair(use_mla)
    clean = torch.randint(0, 127, (2, 16), device="cuda")
    noisy = clean.clone()
    noisy[:, 4:8] = 127
    prefix = clean.clone()
    decoder_input = clean.clone()

    dense_encoder_mask = make_compressed_encoder_attention_mask(16, 4, 1, device="cuda")
    dense_decoder_mask = make_decoder_full_prefix_attention_mask(16, 4, device="cuda")
    flex_encoder_mask = make_compressed_encoder_flex_attention_mask(16, 4, 1, 2, device="cuda")
    flex_decoder_mask = make_decoder_full_prefix_flex_attention_mask(16, 4, 2, device="cuda")

    with torch.no_grad():
        dense_logits = dense_model(
            clean,
            noisy,
            decoder_input,
            dense_encoder_mask,
            dense_decoder_mask,
            prefix_input_ids=prefix,
            return_logits=True,
        )
        flex_logits = flex_model(
            clean,
            noisy,
            decoder_input,
            flex_encoder_mask,
            flex_decoder_mask,
            prefix_input_ids=prefix,
            return_logits=True,
        )
    diff = (dense_logits - flex_logits).abs().max().item()
    print(f"model {name}: max_diff={diff:.3e}")
    assert diff < 1e-3, (name, diff)


def _full_latents_model_case(name: str, use_mla: bool) -> None:
    torch.manual_seed(350 + int(use_mla))
    dense_model, flex_model = _full_latents_model_pair(use_mla)
    clean = torch.randint(0, 127, (2, 16), device="cuda")
    noisy = clean.clone()
    noisy[:, 4:8] = 127
    prefix = clean.clone()
    decoder_input = clean.clone()

    dense_encoder_mask = make_compressed_encoder_attention_mask(16, 4, 2, device="cuda")
    dense_decoder_mask = make_decoder_full_latents_attention_mask(16, 4, 2, device="cuda")
    flex_encoder_mask = make_compressed_encoder_flex_attention_mask(16, 4, 2, 2, device="cuda")
    flex_decoder_mask = make_decoder_full_latents_flex_attention_mask(16, 4, 2, 2, device="cuda")

    with torch.no_grad():
        dense_logits = dense_model(
            clean,
            noisy,
            decoder_input,
            dense_encoder_mask,
            dense_decoder_mask,
            prefix_input_ids=prefix,
            return_logits=True,
        )
        flex_logits = flex_model(
            clean,
            noisy,
            decoder_input,
            flex_encoder_mask,
            flex_decoder_mask,
            prefix_input_ids=prefix,
            return_logits=True,
        )
        dense_loss, dense_loss_logits = dense_model(
            clean,
            noisy,
            decoder_input,
            dense_encoder_mask,
            dense_decoder_mask,
            prefix_input_ids=prefix,
            lm_labels=clean,
            return_logits=True,
        )
        flex_loss, flex_loss_logits = flex_model(
            clean,
            noisy,
            decoder_input,
            flex_encoder_mask,
            flex_decoder_mask,
            prefix_input_ids=prefix,
            lm_labels=clean,
            return_logits=True,
        )
    assert dense_logits.shape == (2, 16, 128)
    assert flex_logits.shape == (2, 16, 128)
    assert dense_loss_logits.shape == (2, 16, 128)
    assert flex_loss_logits.shape == (2, 16, 128)
    assert dense_loss.shape == (2, 16)
    assert flex_loss.shape == (2, 16)
    diff = (dense_logits - flex_logits).abs().max().item()
    loss_diff = (dense_loss - flex_loss).abs().max().item()
    print(f"model {name}: max_diff={diff:.3e}, loss_diff={loss_diff:.3e}")
    assert diff < 1e-3, (name, diff)
    assert loss_diff < 1e-3, (name, loss_diff)


def _clean_stream_model_case(name: str, use_mla: bool) -> None:
    torch.manual_seed(400 + int(use_mla))
    dense_model, flex_model = _clean_stream_model_pair(use_mla)
    clean = torch.randint(0, 127, (2, 16), device="cuda")
    noisy = clean.clone()
    noisy[:, 4:8] = 127
    prefix = clean.clone()
    decoder_input = clean.clone()

    dense_encoder_mask = make_compressed_encoder_attention_mask(16, 4, 2, device="cuda")
    dense_decoder_mask = make_decoder_clean_stream_attention_mask(16, 4, 2, device="cuda")
    flex_encoder_mask = make_compressed_encoder_flex_attention_mask(16, 4, 2, 2, device="cuda")
    flex_decoder_mask = make_decoder_clean_stream_flex_attention_mask(16, 4, 2, 2, device="cuda")

    with torch.no_grad():
        dense_logits = dense_model(
            clean,
            noisy,
            decoder_input,
            dense_encoder_mask,
            dense_decoder_mask,
            prefix_input_ids=prefix,
            return_logits=True,
        )
        flex_logits = flex_model(
            clean,
            noisy,
            decoder_input,
            flex_encoder_mask,
            flex_decoder_mask,
            prefix_input_ids=prefix,
            return_logits=True,
        )
        dense_loss, dense_loss_logits = dense_model(
            clean,
            noisy,
            decoder_input,
            dense_encoder_mask,
            dense_decoder_mask,
            prefix_input_ids=prefix,
            lm_labels=clean,
            return_logits=True,
        )
    assert dense_logits.shape == (2, 16, 128)
    assert flex_logits.shape == (2, 16, 128)
    assert dense_loss_logits.shape == (2, 16, 128)
    assert dense_loss.shape == (2, 16)
    diff = (dense_logits - flex_logits).abs().max().item()
    print(f"model {name}: max_diff={diff:.3e}")
    assert diff < 1e-3, (name, diff)


def _causal_clean_stream_model_case(name: str, use_mla: bool) -> None:
    torch.manual_seed(900 + int(use_mla))
    dense_model, flex_model = _causal_clean_stream_model_pair(use_mla)
    clean = torch.randint(0, 127, (2, 16), device="cuda")
    noisy = clean.clone()
    noisy[:, 4:8] = 127
    prefix = clean.clone()
    decoder_input = clean.clone()
    clean_labels = clean.clone()
    clean_labels[:, :-1] = clean[:, 1:]
    labels = torch.cat([clean_labels, clean], dim=1)

    dense_encoder_mask = make_causal_clean_encoder_attention_mask(16, 4, device="cuda")
    dense_decoder_mask = make_decoder_causal_clean_stream_attention_mask(16, 4, device="cuda")
    flex_encoder_mask = make_causal_clean_encoder_flex_attention_mask(16, 4, 2, device="cuda")
    flex_decoder_mask = make_decoder_causal_clean_stream_flex_attention_mask(
        16, 4, 2, device="cuda"
    )

    with torch.no_grad():
        dense_logits = dense_model(
            clean,
            noisy,
            decoder_input,
            dense_encoder_mask,
            dense_decoder_mask,
            prefix_input_ids=prefix,
            return_logits=True,
        )
        flex_logits = flex_model(
            clean,
            noisy,
            decoder_input,
            flex_encoder_mask,
            flex_decoder_mask,
            prefix_input_ids=prefix,
            return_logits=True,
        )
        dense_loss, dense_loss_logits = dense_model(
            clean,
            noisy,
            decoder_input,
            dense_encoder_mask,
            dense_decoder_mask,
            prefix_input_ids=prefix,
            lm_labels=labels,
            return_logits=True,
        )
        flex_loss, flex_loss_logits = flex_model(
            clean,
            noisy,
            decoder_input,
            flex_encoder_mask,
            flex_decoder_mask,
            prefix_input_ids=prefix,
            lm_labels=labels,
            return_logits=True,
        )
    assert dense_logits.shape == (2, 16, 128)
    assert flex_logits.shape == (2, 16, 128)
    assert dense_loss_logits.shape == (2, 16, 128)
    assert flex_loss_logits.shape == (2, 16, 128)
    assert dense_loss.shape == (2, 32)
    assert flex_loss.shape == (2, 32)
    diff = (dense_logits - flex_logits).abs().max().item()
    loss_diff = (dense_loss - flex_loss).abs().max().item()
    print(f"model {name}: max_diff={diff:.3e}, loss_diff={loss_diff:.3e}")
    assert diff < 1e-3, (name, diff)
    assert loss_diff < 1e-3, (name, loss_diff)


def _backward_smoke(name: str, use_mla: bool) -> None:
    torch.manual_seed(500 + int(use_mla))
    _, flex_model = _model_pair(use_mla)
    flex_model.train()
    clean = torch.randint(0, 127, (2, 16), device="cuda")
    noisy = clean.clone()
    noisy[:, 4:8] = 127
    prefix = clean.clone()
    decoder_input = clean.clone()
    encoder_mask = make_compressed_encoder_flex_attention_mask(16, 4, 2, 2, device="cuda")
    decoder_mask = make_decoder_prefix_clean_latent_flex_attention_mask(16, 4, 2, 2, device="cuda")

    logits = flex_model(
        clean,
        noisy,
        decoder_input,
        encoder_mask,
        decoder_mask,
        prefix_input_ids=prefix,
        return_logits=True,
    )
    loss = logits.float().mean()
    loss.backward()
    max_grad = 0.0
    for param in flex_model.parameters():
        if param.grad is not None:
            max_grad = max(max_grad, param.grad.float().abs().max().item())
    print(f"backward {name}: max_grad={max_grad:.3e}")
    assert math.isfinite(max_grad) and max_grad > 0.0, (name, max_grad)


def _full_prefix_backward_smoke(name: str, use_mla: bool) -> None:
    torch.manual_seed(700 + int(use_mla))
    _, flex_model = _full_prefix_model_pair(use_mla)
    flex_model.train()
    clean = torch.randint(0, 127, (2, 16), device="cuda")
    noisy = clean.clone()
    noisy[:, 4:8] = 127
    prefix = clean.clone()
    decoder_input = clean.clone()
    encoder_mask = make_compressed_encoder_flex_attention_mask(16, 4, 1, 2, device="cuda")
    decoder_mask = make_decoder_full_prefix_flex_attention_mask(16, 4, 2, device="cuda")

    logits = flex_model(
        clean,
        noisy,
        decoder_input,
        encoder_mask,
        decoder_mask,
        prefix_input_ids=prefix,
        return_logits=True,
    )
    loss = logits.float().mean()
    loss.backward()
    max_grad = 0.0
    for param in flex_model.parameters():
        if param.grad is not None:
            max_grad = max(max_grad, param.grad.float().abs().max().item())
    print(f"backward {name}: max_grad={max_grad:.3e}")
    assert math.isfinite(max_grad) and max_grad > 0.0, (name, max_grad)


def _full_latents_backward_smoke(name: str, use_mla: bool) -> None:
    torch.manual_seed(750 + int(use_mla))
    _, flex_model = _full_latents_model_pair(use_mla)
    flex_model.train()
    clean = torch.randint(0, 127, (2, 16), device="cuda")
    noisy = clean.clone()
    noisy[:, 4:8] = 127
    prefix = clean.clone()
    decoder_input = clean.clone()
    encoder_mask = make_compressed_encoder_flex_attention_mask(16, 4, 2, 2, device="cuda")
    decoder_mask = make_decoder_full_latents_flex_attention_mask(16, 4, 2, 2, device="cuda")

    logits = flex_model(
        clean,
        noisy,
        decoder_input,
        encoder_mask,
        decoder_mask,
        prefix_input_ids=prefix,
        return_logits=True,
    )
    assert logits.shape == (2, 16, 128)
    loss = logits.float().mean()
    loss.backward()
    max_grad = 0.0
    for param in flex_model.parameters():
        if param.grad is not None:
            max_grad = max(max_grad, param.grad.float().abs().max().item())
    print(f"backward {name}: max_grad={max_grad:.3e}")
    assert math.isfinite(max_grad) and max_grad > 0.0, (name, max_grad)


def _clean_stream_backward_smoke(name: str, use_mla: bool) -> None:
    torch.manual_seed(800 + int(use_mla))
    _, flex_model = _clean_stream_model_pair(use_mla)
    flex_model.train()
    clean = torch.randint(0, 127, (2, 16), device="cuda")
    noisy = clean.clone()
    noisy[:, 4:8] = 127
    prefix = clean.clone()
    decoder_input = clean.clone()
    encoder_mask = make_compressed_encoder_flex_attention_mask(16, 4, 2, 2, device="cuda")
    decoder_mask = make_decoder_clean_stream_flex_attention_mask(16, 4, 2, 2, device="cuda")

    logits = flex_model(
        clean,
        noisy,
        decoder_input,
        encoder_mask,
        decoder_mask,
        prefix_input_ids=prefix,
        return_logits=True,
    )
    assert logits.shape == (2, 16, 128)
    loss = logits.float().mean()
    loss.backward()
    max_grad = 0.0
    for param in flex_model.parameters():
        if param.grad is not None:
            max_grad = max(max_grad, param.grad.float().abs().max().item())
    print(f"backward {name}: max_grad={max_grad:.3e}")
    assert math.isfinite(max_grad) and max_grad > 0.0, (name, max_grad)


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("FlexAttention parity test requires CUDA")
    torch.cuda.set_device(0)
    _init_distributed()

    seq_len = 16
    block_size = 4
    compression_rate = 2
    batch_size = 2
    _direct_flex_case(
        "compressed_encoder",
        make_compressed_encoder_allowed_mask(seq_len, block_size, compression_rate, device="cuda"),
        make_compressed_encoder_flex_attention_mask(
            seq_len,
            block_size,
            compression_rate,
            batch_size,
            device="cuda",
        ),
    )
    _direct_flex_case(
        "causal_clean_encoder",
        make_causal_clean_encoder_allowed_mask(seq_len, block_size, device="cuda"),
        make_causal_clean_encoder_flex_attention_mask(
            seq_len,
            block_size,
            batch_size,
            device="cuda",
        ),
    )
    _direct_flex_case(
        "prefix_clean_latent",
        make_decoder_prefix_clean_latent_allowed_mask(
            seq_len,
            block_size,
            compression_rate,
            device="cuda",
        ),
        make_decoder_prefix_clean_latent_flex_attention_mask(
            seq_len,
            block_size,
            compression_rate,
            batch_size,
            device="cuda",
        ),
    )
    _direct_flex_case(
        "full_prefix",
        make_decoder_full_prefix_allowed_mask(seq_len, block_size, device="cuda"),
        make_decoder_full_prefix_flex_attention_mask(
            seq_len,
            block_size,
            batch_size,
            device="cuda",
        ),
    )
    _direct_flex_case(
        "full_latents",
        make_decoder_full_latents_allowed_mask(
            seq_len,
            block_size,
            compression_rate,
            device="cuda",
        ),
        make_decoder_full_latents_flex_attention_mask(
            seq_len,
            block_size,
            compression_rate,
            batch_size,
            device="cuda",
        ),
    )
    _direct_flex_case(
        "prefix_clean_latent_bidir",
        make_decoder_prefix_clean_latent_bidirectional_allowed_mask(
            seq_len,
            block_size,
            compression_rate,
            device="cuda",
        ),
        make_decoder_prefix_clean_latent_bidirectional_flex_attention_mask(
            seq_len,
            block_size,
            compression_rate,
            batch_size,
            device="cuda",
        ),
    )
    _direct_flex_case(
        "clean_stream",
        make_decoder_clean_stream_allowed_mask(
            seq_len,
            block_size,
            compression_rate,
            device="cuda",
        ),
        make_decoder_clean_stream_flex_attention_mask(
            seq_len,
            block_size,
            compression_rate,
            batch_size,
            device="cuda",
        ),
    )
    _direct_flex_case(
        "causal_clean_stream",
        make_decoder_causal_clean_stream_allowed_mask(
            seq_len,
            block_size,
            device="cuda",
        ),
        make_decoder_causal_clean_stream_flex_attention_mask(
            seq_len,
            block_size,
            batch_size,
            device="cuda",
        ),
    )
    _model_case("non_mla_dense_vs_flex", use_mla=False)
    _model_case("mla_dense_vs_flex", use_mla=True)
    _full_prefix_model_case("full_prefix_non_mla_dense_vs_flex", use_mla=False)
    _full_prefix_model_case("full_prefix_mla_dense_vs_flex", use_mla=True)
    _full_latents_model_case("full_latents_non_mla_dense_vs_flex", use_mla=False)
    _full_latents_model_case("full_latents_mla_dense_vs_flex", use_mla=True)
    _clean_stream_model_case("clean_stream_non_mla_dense_vs_flex", use_mla=False)
    _clean_stream_model_case("clean_stream_mla_dense_vs_flex", use_mla=True)
    _causal_clean_stream_model_case("causal_clean_stream_non_mla_dense_vs_flex", use_mla=False)
    _causal_clean_stream_model_case("causal_clean_stream_mla_dense_vs_flex", use_mla=True)
    _backward_smoke("non_mla_flex", use_mla=False)
    _backward_smoke("mla_flex", use_mla=True)
    _full_prefix_backward_smoke("full_prefix_non_mla_flex", use_mla=False)
    _full_prefix_backward_smoke("full_prefix_mla_flex", use_mla=True)
    _full_latents_backward_smoke("full_latents_non_mla_flex", use_mla=False)
    _full_latents_backward_smoke("full_latents_mla_flex", use_mla=True)
    _clean_stream_backward_smoke("clean_stream_non_mla_flex", use_mla=False)
    _clean_stream_backward_smoke("clean_stream_mla_flex", use_mla=True)

    parallel_state.destroy_model_parallel()
    dist.destroy_process_group()
    print("ALL FLEXATTENTION PARITY TESTS PASSED")


if __name__ == "__main__":
    main()
