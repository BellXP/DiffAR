"""Megatron-Core implementation of the DiffAR encoder-decoder LM."""

from __future__ import annotations

import os
from copy import deepcopy
from dataclasses import dataclass
from typing import Literal, Optional

import torch
import torch.nn as nn
from torch.nn import functional as F
from torch import Tensor

from megatron.core import parallel_state
from megatron.core.enums import ModelType
from megatron.core.fusions.fused_bias_dropout import get_bias_dropout_add
from megatron.core.models.backends import LocalSpecProvider
from megatron.core.models.gpt.gpt_layer_specs import get_mlp_module_spec_for_backend
from megatron.core.models.T5.t5_model import T5LMHead
from megatron.core.models.common.embeddings.language_model_embedding import LanguageModelEmbedding
from megatron.core.models.common.embeddings import apply_rotary_pos_emb
from megatron.core.models.common.embeddings.rotary_pos_embedding import RotaryEmbedding
from megatron.core.models.common.language_module.language_module import LanguageModule
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.layers import ColumnParallelLinear, RowParallelLinear
from megatron.core.tensor_parallel.mappings import (
    gather_from_tensor_model_parallel_region,
    scatter_to_sequence_parallel_region,
)
from megatron.core.transformer.attention import (
    CrossAttention,
    CrossAttentionSubmodules,
    SelfAttention,
    SelfAttentionSubmodules,
)
from megatron.core.transformer.dot_product_attention import DotProductAttention
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.identity_op import IdentityFuncOp, IdentityOp
from megatron.core.transformer.moe.moe_utils import (
    MoEAuxLossAutoScaler,
    save_to_aux_losses_tracker,
    z_loss_func,
)
from megatron.core.transformer.moe.router import TopKRouter
from megatron.core.transformer.multi_latent_attention import (
    MLASelfAttentionSubmodules,
    MultiLatentAttention,
)
from megatron.core.transformer.spec_utils import ModuleSpec, build_module
from megatron.core.transformer.transformer_block import TransformerBlock, TransformerBlockSubmodules
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.transformer_layer import TransformerLayer, TransformerLayerSubmodules
from megatron.core.typed_torch import apply_module
from megatron.core.utils import get_tensor_model_parallel_group_if_none

from megatron_diffar.data import build_prev_token_ids_and_null_mask
from megatron_diffar.lora import (
    LoRAStreamState,
    apply_stream_routed_gated_lora,
    lora_stream_context as _lora_stream_ctx,
)
from megatron_diffar.masks import FlexAttentionMask, MagiAttentionMask


DECODER_CONDITIONING_MODES = {
    "tok",
    "tok+cl",
    "self_condition",
    "prefix",
    "prefix+cl",
    "prefix+cs",
    "prefix+cs+ar",
    "fuse+cs+ar",
}
CLEAN_STREAM_CONDITIONING_MODES = {
    "prefix+cs",
    "prefix+cs+ar",
    "fuse+cs+ar",
}
CAUSAL_CLEAN_ENCODER_MODES = {
    "prefix+cs+ar",
    "fuse+cs+ar",
}
FUSE_CONDITIONING_MODES = {
    "fuse+cs+ar",
}
SELF_ATTN_DECODER_MODES = {
    "fuse+cs+ar",
}
CLEAN_COMPRESSION_MODES = {"none", "linear", "qformer"}

try:
    from megatron.core.extensions.transformer_engine import (
        TEColumnParallelLinear,
        TEDotProductAttention,
        TELayerNormColumnParallelLinear,
        TELinear,
        TENorm,
        TERowParallelLinear,
    )
    from megatron.core.extensions.transformer_engine_spec_provider import TESpecProvider

    HAVE_TE = True
except ImportError:
    TEColumnParallelLinear = None
    TEDotProductAttention = None
    TELayerNormColumnParallelLinear = None
    TELinear = None
    TENorm = None
    TERowParallelLinear = None
    TESpecProvider = None
    HAVE_TE = False

from megatron.core.transformer.torch_norm import WrappedTorchNorm

try:
    from megatron.core.fusions.fused_layer_norm import FusedLayerNorm

    LNImpl = FusedLayerNorm
except ImportError:
    LNImpl = WrappedTorchNorm


class _TypedWrappedTorchNorm:
    """WrappedTorchNorm honoring config.params_dtype (e.g. bfloat16 on CPU/GPU)."""

    def __new__(cls, config: TransformerConfig, hidden_size: int, eps: float = 1e-5, **kwargs):
        mod = WrappedTorchNorm(config, hidden_size, eps=eps, **kwargs)
        params_dtype = getattr(config, "params_dtype", None)
        if params_dtype is not None:
            mod = mod.to(dtype=params_dtype)
        return mod


def _local_norm_module(config: Optional[TransformerConfig]):
    if config is not None and getattr(config, "normalization", "LayerNorm") != "LayerNorm":
        config.persist_layer_norm = False
        return _TypedWrappedTorchNorm
    return LNImpl


def _check_te() -> None:
    if not HAVE_TE:
        raise ImportError(
            "--transformer-impl transformer_engine requires transformer_engine to be installed"
        )


class DiffARTopKRouter(TopKRouter):
    """Top-k MoE router that logs aux losses with full DiffAR layer numbering."""

    def _diffar_tracker_layer_number(self) -> int:
        layer_number = self.layer_number
        if self.is_mtp_layer:
            layer_number = layer_number + self.config.num_layers
        return layer_number + int(getattr(self.config, "diffar_moe_layer_offset", 0))

    def _diffar_tracker_num_layers(self) -> int:
        num_layers = int(getattr(self.config, "diffar_moe_total_num_layers", self.config.num_layers))
        if self.config.mtp_num_layers is not None:
            num_layers += self.config.mtp_num_layers
        return num_layers

    def attach_and_log_load_balancing_loss(
        self,
        activation: torch.Tensor,
        aux_loss_coeff: float,
        aux_loss: torch.Tensor,
        aux_loss_name: str,
        reduce_group: torch.distributed.ProcessGroup,
        reduce_group_has_dp: bool = False,
        valid_token_count: Optional[torch.Tensor | int] = None,
    ):
        if (
            self.is_mtp_layer
            and self.config.mtp_use_repeated_layer
            and self.config.mtp_num_layers is not None
        ):
            aux_loss = aux_loss / self.config.mtp_num_layers

        save_to_aux_losses_tracker(
            aux_loss_name,
            aux_loss / aux_loss_coeff,
            self._diffar_tracker_layer_number(),
            self._diffar_tracker_num_layers(),
            reduce_group=reduce_group,
            reduce_group_has_dp=reduce_group_has_dp,
        )
        if self.calculate_per_token_loss:
            num_tokens = valid_token_count if valid_token_count is not None else activation.shape[0]
            activation = MoEAuxLossAutoScaler.apply(activation, aux_loss * num_tokens)
        else:
            activation = MoEAuxLossAutoScaler.apply(activation, aux_loss)
        return activation

    def apply_z_loss(self, logits, padding_mask: Optional[torch.Tensor] = None):
        if self.config.moe_z_loss_coeff is not None and self.training and torch.is_grad_enabled():
            moe_z_loss_coeff = self.config.moe_z_loss_coeff / self.tp_cp_group.size()
            z_loss = z_loss_func(logits, moe_z_loss_coeff, padding_mask=padding_mask)
            if self.calculate_per_token_loss:
                num_tokens = (~padding_mask).sum() if padding_mask is not None else logits.shape[0]
                logits = MoEAuxLossAutoScaler.apply(logits, z_loss * num_tokens)
            else:
                logits = MoEAuxLossAutoScaler.apply(logits, z_loss)

            if (
                self.is_mtp_layer
                and self.config.mtp_use_repeated_layer
                and self.config.mtp_num_layers is not None
            ):
                z_loss = z_loss / self.config.mtp_num_layers

            save_to_aux_losses_tracker(
                "z_loss",
                z_loss / moe_z_loss_coeff,
                self._diffar_tracker_layer_number(),
                self._diffar_tracker_num_layers(),
            )
        return logits


class DiffARDecoderLayer(TransformerLayer):
    """Decoder layer with one fused attention over [context_hidden | decoder_hidden]."""

    def _forward_attention(
        self,
        hidden_states: Tensor,
        attention_mask: Optional[Tensor] = None,
        context: Optional[Tensor] = None,
        context_mask: Optional[Tensor] = None,
        rotary_pos_emb: Optional[tuple[Tensor, Tensor]] = None,
        **kwargs,
    ):
        if context is None:
            raise ValueError("DiffARDecoderLayer requires encoder context")
        if context_mask is None:
            raise ValueError("DiffARDecoderLayer requires fused decoder context_mask")

        normed_decoder = apply_module(self.input_layernorm)(hidden_states)
        if isinstance(normed_decoder, tuple):
            normed_decoder, residual = normed_decoder
        else:
            residual = hidden_states
        if self.config.fp32_residual_connection:
            residual = residual.float()

        kv_context = torch.cat([context, normed_decoder], dim=0)
        attention_output_with_bias = self.cross_attention(
            normed_decoder,
            attention_mask=context_mask,
            key_value_states=kv_context,
            rotary_pos_emb=rotary_pos_emb,
            inference_context=kwargs.get("inference_context", None),
            packed_seq_params=kwargs.get("packed_seq_params", None),
        )

        with self.bias_dropout_add_exec_handler():
            hidden_states = self.cross_attn_bda(self.training, self.config.bias_dropout_fusion)(
                attention_output_with_bias, residual, self.hidden_dropout
            )
        return hidden_states, context


class DiffARMagiDotProductAttention(DotProductAttention):
    """MagiAttention-backed dot-product attention for DiffAR's block-sparse masks."""

    def __init__(self, *args, attention_dropout: Optional[float] = None, **kwargs) -> None:
        super().__init__(*args, attention_dropout=attention_dropout, **kwargs)
        dropout = self.config.attention_dropout if attention_dropout is None else attention_dropout
        if dropout != 0.0:
            raise ValueError("--diffar-attention-backend magi requires --attention-dropout 0.0")
        if self.config.softmax_type != "vanilla":
            raise ValueError("--diffar-attention-backend magi currently supports vanilla softmax only")

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attention_mask: Optional[MagiAttentionMask],
        attn_mask_type: Optional[AttnMaskType] = None,
        attention_bias: Optional[Tensor] = None,
        packed_seq_params=None,
    ):
        del attn_mask_type
        if packed_seq_params is not None:
            raise ValueError("MagiAttention backend does not support packed sequences")
        if attention_bias is not None:
            raise ValueError("MagiAttention backend does not support attention bias")
        if not isinstance(attention_mask, MagiAttentionMask):
            raise TypeError("MagiAttention backend expects MagiAttentionMask range metadata")

        try:
            from magi_attention.functional import flex_flash_attn_func
        except ImportError as exc:
            raise ImportError(
                "MagiAttention backend requested, but magi_attention is not importable. "
                "Activate the Magi venv or add the MagiAttention checkout (MAGI_ROOT) to PYTHONPATH."
            ) from exc

        if self.num_attention_heads_per_partition // self.num_query_groups_per_partition > 1:
            repeat = self.num_attention_heads_per_partition // self.num_query_groups_per_partition
            key = key.repeat_interleave(repeat, dim=2)
            value = value.repeat_interleave(repeat, dim=2)

        q_len, batch_size, num_heads, head_dim = query.shape
        kv_len = key.size(0)
        if attention_mask.batch_size != batch_size:
            raise ValueError(
                f"MagiAttention mask batch_size={attention_mask.batch_size} "
                f"does not match query batch_size={batch_size}"
            )
        if attention_mask.q_len != q_len or attention_mask.kv_len != kv_len:
            raise ValueError(
                f"MagiAttention mask has q_len={attention_mask.q_len}, kv_len={attention_mask.kv_len}; "
                f"received q_len={q_len}, kv_len={kv_len}"
            )

        q = query.permute(1, 0, 2, 3).contiguous().view(batch_size * q_len, num_heads, head_dim)
        k = key.permute(1, 0, 2, 3).contiguous().view(batch_size * kv_len, num_heads, head_dim)
        v = value.permute(1, 0, 2, 3).contiguous().view(batch_size * kv_len, num_heads, head_dim)

        output, _ = flex_flash_attn_func(
            q,
            k,
            v,
            attention_mask.q_ranges,
            attention_mask.k_ranges,
            attention_mask.attn_type_map,
            softmax_scale=self.softmax_scale,
            max_seqlen_q=attention_mask.max_seqlen_q,
        )
        context = output.view(batch_size, q_len, num_heads, head_dim).permute(1, 0, 2, 3).contiguous()
        return context.view(q_len, batch_size, self.hidden_size_per_partition)


_COMPILED_FLEX_ATTENTION = None
_FLEX_LAYOUT_LOGGED = False


def _is_torch_compiling() -> bool:
    torch_compiler = getattr(torch, "compiler", None)
    if torch_compiler is not None and hasattr(torch_compiler, "is_compiling"):
        return bool(torch_compiler.is_compiling())
    return False


def _flex_attention_impl():
    global _COMPILED_FLEX_ATTENTION
    from torch.nn.attention.flex_attention import flex_attention

    if _is_torch_compiling():
        return flex_attention
    if _COMPILED_FLEX_ATTENTION is None:
        _COMPILED_FLEX_ATTENTION = torch.compile(flex_attention)
    return _COMPILED_FLEX_ATTENTION


def _is_fp8_tensor(tensor: Tensor) -> bool:
    return "float8" in str(tensor.dtype)


def _last_two_dims_column_major(tensor: Tensor) -> Tensor:
    """Return a view with column-major storage over the last two dimensions."""
    if tensor.dim() < 2:
        return tensor.contiguous()
    return tensor.transpose(-1, -2).contiguous().transpose(-1, -2)


def _log_flex_attention_layout_once(q: Tensor, k: Tensor, v: Tensor, *, fp8_value_layout: bool) -> None:
    global _FLEX_LAYOUT_LOGGED
    if _FLEX_LAYOUT_LOGGED:
        return
    if os.environ.get("DIFFAR_FLEX_LOG_LAYOUT", "1").lower() in {"0", "false", "no", "off"}:
        _FLEX_LAYOUT_LOGGED = True
        return
    _FLEX_LAYOUT_LOGGED = True

    if torch.distributed.is_available() and torch.distributed.is_initialized():
        if torch.distributed.get_rank() != 0:
            return

    def _layout(tensor: Tensor) -> str:
        row_major_last_dim = tensor.stride(-1) == 1
        column_major_last_two = tensor.dim() >= 2 and tensor.stride(-2) == 1
        return (
            f"dtype={tensor.dtype}, shape={tuple(tensor.shape)}, stride={tuple(tensor.stride())}, "
            f"row_major_last_dim={row_major_last_dim}, "
            f"column_major_last_two={column_major_last_two}"
        )

    print(
        "[DiffAR FlexAttention] "
        f"q({_layout(q)}), k({_layout(k)}), v({_layout(v)}), "
        f"fp8_value_column_major={fp8_value_layout}",
        flush=True,
    )


class DiffARFlexDotProductAttention(DotProductAttention):
    """PyTorch FlexAttention-backed core attention for DiffAR block-sparse masks."""

    def __init__(
        self,
        *args,
        attention_dropout: Optional[float] = None,
        k_channels: Optional[int] = None,
        v_channels: Optional[int] = None,
        **kwargs,
    ) -> None:
        super().__init__(*args, attention_dropout=attention_dropout, **kwargs)
        if k_channels is not None:
            self.hidden_size_per_attention_head = k_channels
        if v_channels is not None:
            self.hidden_size_per_partition = self.num_attention_heads_per_partition * v_channels
        dropout = self.config.attention_dropout if attention_dropout is None else attention_dropout
        if dropout != 0.0:
            raise ValueError("--diffar-attention-backend flex requires --attention-dropout 0.0")
        if self.config.softmax_type != "vanilla":
            raise ValueError("--diffar-attention-backend flex currently supports vanilla softmax only")

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attention_mask: Optional[FlexAttentionMask],
        attn_mask_type: Optional[AttnMaskType] = None,
        attention_bias: Optional[Tensor] = None,
        packed_seq_params=None,
    ):
        del attn_mask_type
        if packed_seq_params is not None:
            raise ValueError("FlexAttention backend does not support packed sequences")
        if attention_bias is not None:
            raise ValueError("FlexAttention backend does not support attention bias")
        if not isinstance(attention_mask, FlexAttentionMask):
            raise TypeError("FlexAttention backend expects FlexAttentionMask block metadata")

        if self.num_attention_heads_per_partition // self.num_query_groups_per_partition > 1:
            repeat = self.num_attention_heads_per_partition // self.num_query_groups_per_partition
            key = key.repeat_interleave(repeat, dim=2)
            value = value.repeat_interleave(repeat, dim=2)

        q_len, batch_size, num_heads, _ = query.shape
        kv_len = key.size(0)
        if attention_mask.batch_size != batch_size:
            raise ValueError(
                f"FlexAttention mask batch_size={attention_mask.batch_size} "
                f"does not match query batch_size={batch_size}"
            )
        if attention_mask.q_len != q_len or attention_mask.kv_len != kv_len:
            raise ValueError(
                f"FlexAttention mask has q_len={attention_mask.q_len}, "
                f"kv_len={attention_mask.kv_len}; received q_len={q_len}, kv_len={kv_len}"
            )

        q = query.permute(1, 2, 0, 3).contiguous()
        k = key.permute(1, 2, 0, 3).contiguous()
        v = value.permute(1, 2, 0, 3)
        fp8_value_layout = _is_fp8_tensor(v)
        v = _last_two_dims_column_major(v) if fp8_value_layout else v.contiguous()
        _log_flex_attention_layout_once(q, k, v, fp8_value_layout=fp8_value_layout)
        output = _flex_attention_impl()(
            q,
            k,
            v,
            block_mask=attention_mask.block_mask,
            scale=self.softmax_scale,
        )
        context = output.permute(2, 0, 1, 3).contiguous()
        return context.view(q_len, batch_size, self.hidden_size_per_partition)


class DiffARMLADotProductAttention(DotProductAttention):
    """Local DotProductAttention adapter for MLA's separate QK and V head dims."""

    def __init__(
        self,
        *args,
        k_channels: Optional[int] = None,
        v_channels: Optional[int] = None,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        if k_channels is not None:
            self.hidden_size_per_attention_head = k_channels
        if v_channels is not None:
            self.hidden_size_per_partition = self.num_attention_heads_per_partition * v_channels


class _DiffARMLABase(MultiLatentAttention):
    """MLA projection path with DiffAR-owned external RoPE layouts."""

    attention_type: str = "self"

    def __init__(
        self,
        config,
        submodules,
        layer_number: int,
        attn_mask_type=AttnMaskType.padding,
        cp_comm_type: Optional[str] = None,
        pg_collection: Optional[ProcessGroupCollection] = None,
    ):
        super().__init__(
            config=config,
            submodules=submodules,
            layer_number=layer_number,
            attn_mask_type=attn_mask_type,
            attention_type=self.__class__.attention_type,
            cp_comm_type=cp_comm_type,
            pg_collection=pg_collection,
        )
        self._build_projection_layers(submodules)

    def _down_proj_kwargs(self, module) -> tuple[dict, Optional[object]]:
        if HAVE_TE and TELinear is not None and module is TELinear:
            return {"parallel_mode": "duplicated"}, None
        return {"gather_output": False}, self.pg_collection.tp

    def _build_projection_layers(self, submodules: MLASelfAttentionSubmodules) -> None:
        if self.config.q_lora_rank is None:
            self.linear_q_proj = build_module(
                submodules.linear_q_proj,
                self.config.hidden_size,
                self.config.num_attention_heads * self.q_head_dim,
                config=self.config,
                init_method=self.config.init_method,
                gather_output=False,
                bias=False,
                skip_bias_add=False,
                is_expert=False,
                tp_comm_buffer_name="q_proj",
            )
        else:
            q_down_kwargs, q_down_tp_group = self._down_proj_kwargs(submodules.linear_q_down_proj)
            self.linear_q_down_proj = build_module(
                submodules.linear_q_down_proj,
                self.config.hidden_size,
                self.config.q_lora_rank,
                config=self.config,
                init_method=self.config.init_method,
                bias=False,
                skip_bias_add=False,
                is_expert=False,
                tp_comm_buffer_name="q_down_proj",
                skip_weight_param_allocation=False,
                tp_group=q_down_tp_group,
                **q_down_kwargs,
            )
            self.linear_q_up_proj = build_module(
                submodules.linear_q_up_proj,
                self.config.q_lora_rank,
                self.config.num_attention_heads * self.q_head_dim,
                config=self.config,
                init_method=self.config.init_method,
                gather_output=False,
                bias=False,
                skip_bias_add=False,
                is_expert=False,
                tp_comm_buffer_name="q_up_proj",
                tp_group=self.pg_collection.tp,
            )
            self.q_layernorm = submodules.q_layernorm(
                hidden_size=self.config.q_lora_rank,
                config=self.config,
                eps=self.config.layernorm_epsilon,
            )

        kv_down_kwargs, kv_down_tp_group = self._down_proj_kwargs(submodules.linear_kv_down_proj)
        self.linear_kv_down_proj = build_module(
            submodules.linear_kv_down_proj,
            self.config.hidden_size,
            self.config.kv_lora_rank + self.config.qk_pos_emb_head_dim,
            config=self.config,
            init_method=self.config.init_method,
            bias=False,
            skip_bias_add=False,
            is_expert=False,
            tp_comm_buffer_name="kv_down_proj",
            skip_weight_param_allocation=False,
            tp_group=kv_down_tp_group,
            **kv_down_kwargs,
        )
        self.linear_kv_up_proj = build_module(
            submodules.linear_kv_up_proj,
            self.config.kv_lora_rank,
            self.config.num_attention_heads * (self.config.qk_head_dim + self.config.v_head_dim),
            config=self.config,
            init_method=self.config.init_method,
            gather_output=False,
            bias=False,
            skip_bias_add=False,
            is_expert=False,
            tp_comm_buffer_name="kv_up_proj",
            tp_group=self.pg_collection.tp,
        )
        self.kv_layernorm = submodules.kv_layernorm(
            hidden_size=self.config.kv_lora_rank,
            config=self.config,
            eps=self.config.layernorm_epsilon,
        )

    def _validate_diffar_mla_inputs(
        self,
        hidden_states: Tensor,
        key_value_states: Optional[Tensor],
        rotary_pos_emb: Optional[tuple[Tensor, Tensor]],
        inference_context=None,
        packed_seq_params=None,
        attention_bias: Optional[Tensor] = None,
    ) -> tuple[Tensor, Tensor]:
        if inference_context is not None:
            raise ValueError("DiffAR MLA currently supports training/eval forwards only, not KV cache.")
        if packed_seq_params is not None:
            raise ValueError("DiffAR MLA does not support packed sequences yet.")
        if attention_bias is not None:
            raise ValueError("DiffAR MLA does not support attention_bias yet.")
        if rotary_pos_emb is None:
            raise ValueError("DiffAR MLA requires externally constructed DiffAR RoPE tensors.")
        if not isinstance(rotary_pos_emb, tuple) or len(rotary_pos_emb) != 2:
            raise TypeError("DiffAR MLA expects rotary_pos_emb=(query_rope, key_rope).")
        if self.config.cache_mla_latents:
            raise ValueError("DiffAR MLA training does not support cache_mla_latents.")
        if self.config.apply_rope_fusion:
            raise ValueError("DiffAR MLA currently requires unfused external RoPE application.")

        query_rope, key_rope = rotary_pos_emb
        if query_rope is None or key_rope is None:
            raise ValueError("DiffAR MLA requires non-None query and key RoPE tensors.")
        if query_rope.size(-1) != self.config.qk_pos_emb_head_dim:
            raise ValueError(
                "DiffAR MLA query RoPE dim must equal qk_pos_emb_head_dim: "
                f"{query_rope.size(-1)} != {self.config.qk_pos_emb_head_dim}"
            )
        if key_rope.size(-1) != self.config.qk_pos_emb_head_dim:
            raise ValueError(
                "DiffAR MLA key RoPE dim must equal qk_pos_emb_head_dim: "
                f"{key_rope.size(-1)} != {self.config.qk_pos_emb_head_dim}"
            )

        kv_states = hidden_states if key_value_states is None else key_value_states
        if query_rope.size(0) < hidden_states.size(0):
            raise ValueError("DiffAR MLA query RoPE is shorter than query sequence length.")
        if key_rope.size(0) < kv_states.size(0):
            raise ValueError("DiffAR MLA key RoPE is shorter than key/value sequence length.")
        return query_rope[: hidden_states.size(0)], key_rope[: kv_states.size(0)]

    def _project_query(self, hidden_states: Tensor) -> Tensor:
        if self.config.q_lora_rank is not None:
            q_compressed, _ = self.linear_q_down_proj(hidden_states)
            if q_compressed.size(-1) != self.config.q_lora_rank:
                q_compressed = gather_from_tensor_model_parallel_region(q_compressed)
                if self.config.sequence_parallel:
                    q_compressed = scatter_to_sequence_parallel_region(q_compressed)
            q_compressed = apply_module(self.q_layernorm)(q_compressed)
            query, _ = self.linear_q_up_proj(q_compressed)
        else:
            query, _ = self.linear_q_proj(hidden_states)

        return query.view(
            *query.size()[:-1],
            self.num_attention_heads_per_partition,
            self.q_head_dim,
        )

    def _project_key_value(self, key_value_states: Tensor) -> tuple[Tensor, Tensor]:
        kv_combined, _ = self.linear_kv_down_proj(key_value_states)
        expected_down_dim = self.config.kv_lora_rank + self.config.qk_pos_emb_head_dim
        if kv_combined.size(-1) != expected_down_dim:
            kv_combined = gather_from_tensor_model_parallel_region(kv_combined)
            if self.config.sequence_parallel:
                kv_combined = scatter_to_sequence_parallel_region(kv_combined)

        kv_compressed, k_pos_emb = torch.split(
            kv_combined,
            [self.config.kv_lora_rank, self.config.qk_pos_emb_head_dim],
            dim=-1,
        )
        kv_compressed = apply_module(self.kv_layernorm)(kv_compressed)

        kv, _ = self.linear_kv_up_proj(kv_compressed)
        kv = kv.view(
            *kv.size()[:-1],
            self.num_attention_heads_per_partition,
            self.config.qk_head_dim + self.config.v_head_dim,
        )
        k_no_pe, value = torch.split(
            kv,
            [self.config.qk_head_dim, self.config.v_head_dim],
            dim=-1,
        )
        return k_no_pe, k_pos_emb.unsqueeze(-2), value

    def _get_diffar_query_key_value_tensors(
        self,
        hidden_states: Tensor,
        key_value_states: Optional[Tensor],
        rotary_pos_emb: tuple[Tensor, Tensor],
    ) -> tuple[Tensor, Tensor, Tensor]:
        kv_states = hidden_states if key_value_states is None else key_value_states
        query_rope, key_rope = rotary_pos_emb

        query = self._project_query(hidden_states)
        k_no_pe, k_pos_emb, value = self._project_key_value(kv_states)

        q_no_pe, q_pos_emb = torch.split(
            query,
            [self.config.qk_head_dim, self.config.qk_pos_emb_head_dim],
            dim=-1,
        )
        q_pos_emb = apply_rotary_pos_emb(
            q_pos_emb,
            query_rope,
            config=self.config,
            cp_group=self.pg_collection.cp,
        )
        k_pos_emb = apply_rotary_pos_emb(
            k_pos_emb,
            key_rope,
            config=self.config,
            cp_group=self.pg_collection.cp,
        )
        k_pos_emb = k_pos_emb.expand(-1, -1, self.num_attention_heads_per_partition, -1)

        query = torch.cat([q_no_pe, q_pos_emb], dim=-1).contiguous()
        key = torch.cat([k_no_pe, k_pos_emb], dim=-1).contiguous()
        value = value.contiguous()
        return query, key, value

    def get_query_key_value_tensors(self, *args, **kwargs):
        raise RuntimeError(
            "DiffAR MLA does not support Megatron's native get_query_key_value_tensors() API, "
            "because that path applies native internal RoPE and self-attention KV assumptions. "
            "Use _get_diffar_query_key_value_tensors() with explicit DiffAR rotary_pos_emb instead."
        )

    def forward(
        self,
        hidden_states: Tensor,
        attention_mask,
        key_value_states: Optional[Tensor] = None,
        inference_context=None,
        rotary_pos_emb: Optional[tuple[Tensor, Tensor]] = None,
        rotary_pos_cos=None,
        rotary_pos_sin=None,
        rotary_pos_cos_sin=None,
        attention_bias: Optional[Tensor] = None,
        packed_seq_params=None,
        position_ids=None,
        sequence_len_offset=None,
        *,
        inference_params=None,
    ):
        del rotary_pos_cos, rotary_pos_sin, rotary_pos_cos_sin, position_ids, sequence_len_offset
        if inference_params is not None:
            inference_context = inference_params
        query_rope, key_rope = self._validate_diffar_mla_inputs(
            hidden_states,
            key_value_states,
            rotary_pos_emb,
            inference_context=inference_context,
            packed_seq_params=packed_seq_params,
            attention_bias=attention_bias,
        )
        query, key, value = self._get_diffar_query_key_value_tensors(
            hidden_states,
            key_value_states,
            (query_rope, key_rope),
        )

        if self.checkpoint_core_attention and self.training:
            core_attn_out = self._checkpointed_attention_forward(
                query,
                key,
                value,
                attention_mask,
                packed_seq_params=packed_seq_params,
            )
        else:
            core_attn_out = self.core_attention(
                query,
                key,
                value,
                attention_mask,
                packed_seq_params=packed_seq_params,
                attn_mask_type=self.attn_mask_type,
            )

        if getattr(self, "recompute_up_proj", False):
            raise ValueError("DiffAR MLA does not yet support recompute_modules containing mla_up_proj.")
        return self.linear_proj(core_attn_out)


class DiffARMLASelfAttention(_DiffARMLABase):
    """Encoder MLA self-attention with DiffAR fused-stream RoPE."""


class DiffARMLAFusedCrossAttention(_DiffARMLABase):
    """Decoder MLA attention over DiffAR's fused [context | decoder] KV layout."""

    attention_type = "cross"


def _core_attention_module(transformer_impl: str, attention_backend: str):
    if attention_backend == "magi":
        return DiffARMagiDotProductAttention
    if attention_backend == "flex":
        return DiffARFlexDotProductAttention
    if transformer_impl == "transformer_engine":
        return TEDotProductAttention
    return DotProductAttention


def _moe_enabled(config: TransformerConfig) -> bool:
    return getattr(config, "num_moe_experts", None) is not None


def _te_spec_provider():
    _check_te()
    if TESpecProvider is None:
        raise ImportError("Transformer Engine spec provider is unavailable")
    return TESpecProvider()


def _mlp_module_spec(
    transformer_impl: str,
    config: TransformerConfig,
    *,
    force_dense: bool = False,
) -> ModuleSpec:
    num_experts = None if force_dense else getattr(config, "num_moe_experts", None)
    if transformer_impl == "transformer_engine":
        backend = _te_spec_provider()
        mlp_spec = get_mlp_module_spec_for_backend(
            backend=backend,
            num_experts=num_experts,
            moe_grouped_gemm=getattr(config, "moe_grouped_gemm", False),
            use_te_activation_func=getattr(config, "use_te_activation_func", False),
        )
    else:
        mlp_spec = get_mlp_module_spec_for_backend(
            backend=LocalSpecProvider(),
            num_experts=num_experts,
            moe_grouped_gemm=getattr(config, "moe_grouped_gemm", False),
        )
    if num_experts is not None:
        mlp_spec.submodules.router = DiffARTopKRouter
    return mlp_spec


def _pre_mlp_layernorm_module(
    transformer_impl: str,
    config: TransformerConfig,
    *,
    is_moe_layer: bool,
    local_layernorm=LNImpl,
):
    if transformer_impl == "transformer_engine":
        return _te_spec_provider().layer_norm(has_residual=True) if is_moe_layer else IdentityOp
    return local_layernorm


def _moe_layer_pattern(
    config: TransformerConfig,
    *,
    stack_name: str,
    num_layers: int,
    stack_offset: int,
    total_layers: int,
) -> list[int]:
    if not _moe_enabled(config):
        return [0] * num_layers

    freq = getattr(config, "moe_layer_freq", 1)
    if isinstance(freq, int):
        if freq <= 0:
            raise ValueError(f"moe_layer_freq must be positive, got {freq}")
        return [
            1 if ((stack_offset + layer_idx) % freq == 0) else 0
            for layer_idx in range(num_layers)
        ]

    if isinstance(freq, list):
        pattern = [int(item) for item in freq]
        invalid_values = [item for item in pattern if item not in {0, 1}]
        if invalid_values:
            raise ValueError(
                "DiffAR MoE layer pattern values must be 0 or 1; "
                f"got invalid values {invalid_values}."
            )
        if len(pattern) == num_layers:
            return pattern
        if len(pattern) == total_layers:
            return pattern[stack_offset : stack_offset + num_layers]
        raise ValueError(
            "DiffAR MoE layer pattern length mismatch: "
            f"{stack_name} layers={num_layers}, total layers={total_layers}, "
            f"pattern length={len(pattern)}. Use an integer --moe-layer-freq, "
            "a per-stack pattern, or a full-depth DiffAR pattern."
        )

    raise ValueError(f"Unsupported moe_layer_freq type for DiffAR: {type(freq).__name__}")


def _layer_specs_from_pattern(dense_layer: ModuleSpec, moe_layer: ModuleSpec, pattern: list[int]):
    return [moe_layer if use_moe else dense_layer for use_moe in pattern]


def _local_encoder_layer_spec(config: TransformerConfig, attention_backend: str, *, force_dense: bool = False) -> ModuleSpec:
    is_moe_layer = _moe_enabled(config) and not force_dense
    sharded_state_dict_keys_map = {"input_layernorm.": "self_attention.linear_qkv.layer_norm_"}
    if not is_moe_layer:
        sharded_state_dict_keys_map["pre_mlp_layernorm."] = "mlp.linear_fc1.layer_norm_"
    norm_impl = _local_norm_module(config)
    qk_norm = norm_impl if getattr(config, "qk_layernorm", False) else IdentityOp
    return ModuleSpec(
        module=TransformerLayer,
        submodules=TransformerLayerSubmodules(
            input_layernorm=norm_impl,
            self_attention=ModuleSpec(
                module=SelfAttention,
                params={"attn_mask_type": AttnMaskType.arbitrary},
                submodules=SelfAttentionSubmodules(
                    linear_qkv=ColumnParallelLinear,
                    core_attention=_core_attention_module("local", attention_backend),
                    linear_proj=RowParallelLinear,
                    q_layernorm=qk_norm,
                    k_layernorm=qk_norm,
                ),
            ),
            self_attn_bda=get_bias_dropout_add,
            pre_mlp_layernorm=norm_impl,
            mlp=_mlp_module_spec("local", config, force_dense=force_dense),
            mlp_bda=get_bias_dropout_add,
            sharded_state_dict_keys_map=sharded_state_dict_keys_map,
        ),
    )


def _te_encoder_layer_spec(config: TransformerConfig, attention_backend: str, *, force_dense: bool = False) -> ModuleSpec:
    _check_te()
    is_moe_layer = _moe_enabled(config) and not force_dense
    qk_norm = TENorm if getattr(config, "qk_layernorm", False) else IdentityOp
    return ModuleSpec(
        module=TransformerLayer,
        submodules=TransformerLayerSubmodules(
            self_attention=ModuleSpec(
                module=SelfAttention,
                params={"attn_mask_type": AttnMaskType.arbitrary},
                submodules=SelfAttentionSubmodules(
                    linear_qkv=TELayerNormColumnParallelLinear,
                    core_attention=_core_attention_module("transformer_engine", attention_backend),
                    linear_proj=TERowParallelLinear,
                    q_layernorm=qk_norm,
                    k_layernorm=qk_norm,
                ),
            ),
            self_attn_bda=get_bias_dropout_add,
            pre_mlp_layernorm=_pre_mlp_layernorm_module(
                "transformer_engine", config, is_moe_layer=is_moe_layer
            ),
            mlp=_mlp_module_spec("transformer_engine", config, force_dense=force_dense),
            mlp_bda=get_bias_dropout_add,
        ),
    )


def _local_mla_attention_submodules(
    attention_backend: str, qk_layernorm: bool, config: Optional[TransformerConfig] = None
) -> MLASelfAttentionSubmodules:
    if attention_backend not in {"dense", "flex"}:
        raise ValueError("DiffAR MLA currently supports only --diffar-attention-backend dense or flex")
    qk_norm = _local_norm_module(config) if qk_layernorm else IdentityOp
    return MLASelfAttentionSubmodules(
        q_layernorm=qk_norm,
        kv_layernorm=qk_norm,
        linear_q_proj=ColumnParallelLinear,
        linear_q_down_proj=ColumnParallelLinear,
        linear_q_up_proj=ColumnParallelLinear,
        linear_kv_down_proj=ColumnParallelLinear,
        linear_kv_up_proj=ColumnParallelLinear,
        core_attention=(
            DiffARFlexDotProductAttention
            if attention_backend == "flex"
            else DiffARMLADotProductAttention
        ),
        linear_proj=RowParallelLinear,
    )


def _te_mla_attention_submodules(
    attention_backend: str, qk_layernorm: bool
) -> MLASelfAttentionSubmodules:
    _check_te()
    if attention_backend not in {"dense", "flex"}:
        raise ValueError("DiffAR MLA currently supports only --diffar-attention-backend dense or flex")
    qk_norm = TENorm if qk_layernorm else IdentityOp
    return MLASelfAttentionSubmodules(
        q_layernorm=qk_norm,
        kv_layernorm=qk_norm,
        linear_q_proj=TEColumnParallelLinear,
        linear_q_down_proj=TELinear,
        linear_q_up_proj=TEColumnParallelLinear,
        linear_kv_down_proj=TELinear,
        linear_kv_up_proj=TEColumnParallelLinear,
        core_attention=(
            DiffARFlexDotProductAttention if attention_backend == "flex" else TEDotProductAttention
        ),
        linear_proj=TERowParallelLinear,
    )


def _local_encoder_mla_layer_spec(
    config: TransformerConfig,
    attention_backend: str,
    qk_layernorm: bool,
    *,
    force_dense: bool = False,
) -> ModuleSpec:
    return ModuleSpec(
        module=TransformerLayer,
        submodules=TransformerLayerSubmodules(
            input_layernorm=_local_norm_module(config),
            self_attention=ModuleSpec(
                module=DiffARMLASelfAttention,
                params={"attn_mask_type": AttnMaskType.arbitrary},
                submodules=_local_mla_attention_submodules(attention_backend, qk_layernorm, config),
            ),
            self_attn_bda=get_bias_dropout_add,
            pre_mlp_layernorm=_local_norm_module(config),
            mlp=_mlp_module_spec("local", config, force_dense=force_dense),
            mlp_bda=get_bias_dropout_add,
        ),
    )


def _te_encoder_mla_layer_spec(
    config: TransformerConfig,
    attention_backend: str,
    qk_layernorm: bool,
    *,
    force_dense: bool = False,
) -> ModuleSpec:
    _check_te()
    is_moe_layer = _moe_enabled(config) and not force_dense
    return ModuleSpec(
        module=TransformerLayer,
        submodules=TransformerLayerSubmodules(
            input_layernorm=TENorm,
            self_attention=ModuleSpec(
                module=DiffARMLASelfAttention,
                params={"attn_mask_type": AttnMaskType.arbitrary},
                submodules=_te_mla_attention_submodules(attention_backend, qk_layernorm),
            ),
            self_attn_bda=get_bias_dropout_add,
            pre_mlp_layernorm=_pre_mlp_layernorm_module(
                "transformer_engine", config, is_moe_layer=is_moe_layer
            ),
            mlp=_mlp_module_spec("transformer_engine", config, force_dense=force_dense),
            mlp_bda=get_bias_dropout_add,
        ),
    )


def _local_decoder_layer_spec(
    config: TransformerConfig, attention_backend: str, *, force_dense: bool = False
) -> ModuleSpec:
    return ModuleSpec(
        module=DiffARDecoderLayer,
        submodules=TransformerLayerSubmodules(
            input_layernorm=_local_norm_module(config),
            self_attention=IdentityOp,
            self_attn_bda=IdentityFuncOp,
            pre_cross_attn_layernorm=IdentityOp,
            cross_attention=ModuleSpec(
                module=CrossAttention,
                params={"attn_mask_type": AttnMaskType.arbitrary},
                submodules=CrossAttentionSubmodules(
                    linear_q=ColumnParallelLinear,
                    linear_kv=ColumnParallelLinear,
                    core_attention=_core_attention_module("local", attention_backend),
                    linear_proj=RowParallelLinear,
                ),
            ),
            cross_attn_bda=get_bias_dropout_add,
            pre_mlp_layernorm=_local_norm_module(config),
            mlp=_mlp_module_spec("local", config, force_dense=force_dense),
            mlp_bda=get_bias_dropout_add,
        ),
    )


def _local_decoder_mla_layer_spec(
    config: TransformerConfig,
    attention_backend: str,
    qk_layernorm: bool,
    *,
    force_dense: bool = False,
) -> ModuleSpec:
    return ModuleSpec(
        module=DiffARDecoderLayer,
        submodules=TransformerLayerSubmodules(
            input_layernorm=_local_norm_module(config),
            self_attention=IdentityOp,
            self_attn_bda=IdentityFuncOp,
            pre_cross_attn_layernorm=IdentityOp,
            cross_attention=ModuleSpec(
                module=DiffARMLAFusedCrossAttention,
                params={"attn_mask_type": AttnMaskType.arbitrary},
                submodules=_local_mla_attention_submodules(attention_backend, qk_layernorm, config),
            ),
            cross_attn_bda=get_bias_dropout_add,
            pre_mlp_layernorm=_local_norm_module(config),
            mlp=_mlp_module_spec("local", config, force_dense=force_dense),
            mlp_bda=get_bias_dropout_add,
        ),
    )


def _te_decoder_layer_spec(
    config: TransformerConfig, attention_backend: str, *, force_dense: bool = False
) -> ModuleSpec:
    _check_te()
    is_moe_layer = _moe_enabled(config) and not force_dense
    return ModuleSpec(
        module=DiffARDecoderLayer,
        submodules=TransformerLayerSubmodules(
            input_layernorm=TENorm,
            self_attention=IdentityOp,
            self_attn_bda=IdentityFuncOp,
            pre_cross_attn_layernorm=IdentityOp,
            cross_attention=ModuleSpec(
                module=CrossAttention,
                params={"attn_mask_type": AttnMaskType.arbitrary},
                submodules=CrossAttentionSubmodules(
                    linear_q=TEColumnParallelLinear,
                    linear_kv=TEColumnParallelLinear,
                    core_attention=_core_attention_module("transformer_engine", attention_backend),
                    linear_proj=TERowParallelLinear,
                ),
            ),
            cross_attn_bda=get_bias_dropout_add,
            pre_mlp_layernorm=_pre_mlp_layernorm_module(
                "transformer_engine", config, is_moe_layer=is_moe_layer
            ),
            mlp=_mlp_module_spec("transformer_engine", config, force_dense=force_dense),
            mlp_bda=get_bias_dropout_add,
        ),
    )


def _te_decoder_mla_layer_spec(
    config: TransformerConfig,
    attention_backend: str,
    qk_layernorm: bool,
    *,
    force_dense: bool = False,
) -> ModuleSpec:
    _check_te()
    is_moe_layer = _moe_enabled(config) and not force_dense
    return ModuleSpec(
        module=DiffARDecoderLayer,
        submodules=TransformerLayerSubmodules(
            input_layernorm=TENorm,
            self_attention=IdentityOp,
            self_attn_bda=IdentityFuncOp,
            pre_cross_attn_layernorm=IdentityOp,
            cross_attention=ModuleSpec(
                module=DiffARMLAFusedCrossAttention,
                params={"attn_mask_type": AttnMaskType.arbitrary},
                submodules=_te_mla_attention_submodules(attention_backend, qk_layernorm),
            ),
            cross_attn_bda=get_bias_dropout_add,
            pre_mlp_layernorm=_pre_mlp_layernorm_module(
                "transformer_engine", config, is_moe_layer=is_moe_layer
            ),
            mlp=_mlp_module_spec("transformer_engine", config, force_dense=force_dense),
            mlp_bda=get_bias_dropout_add,
        ),
    )


def get_diffar_encoder_block_spec(
    num_layers: int,
    transformer_impl: str,
    attention_backend: str,
    config: TransformerConfig,
    use_mla: bool = False,
    qk_layernorm: bool = False,
    total_layers: Optional[int] = None,
) -> TransformerBlockSubmodules:
    total_layers = num_layers if total_layers is None else total_layers
    dense_layer = (
        _te_encoder_mla_layer_spec(config, attention_backend, qk_layernorm, force_dense=True)
        if transformer_impl == "transformer_engine" and use_mla
        else _te_encoder_layer_spec(config, attention_backend, force_dense=True)
        if transformer_impl == "transformer_engine"
        else _local_encoder_mla_layer_spec(
            config, attention_backend, qk_layernorm, force_dense=True
        )
        if use_mla
        else _local_encoder_layer_spec(config, attention_backend, force_dense=True)
    )
    if _moe_enabled(config):
        moe_layer = (
            _te_encoder_mla_layer_spec(config, attention_backend, qk_layernorm)
            if transformer_impl == "transformer_engine" and use_mla
            else _te_encoder_layer_spec(config, attention_backend)
            if transformer_impl == "transformer_engine"
            else _local_encoder_mla_layer_spec(config, attention_backend, qk_layernorm)
            if use_mla
            else _local_encoder_layer_spec(config, attention_backend)
        )
        pattern = _moe_layer_pattern(
            config,
            stack_name="encoder",
            num_layers=num_layers,
            stack_offset=0,
            total_layers=total_layers,
        )
        layers = _layer_specs_from_pattern(dense_layer, moe_layer, pattern)
    else:
        layers = [dense_layer] * num_layers
    layer_norm = TENorm if transformer_impl == "transformer_engine" else _local_norm_module(config)
    return TransformerBlockSubmodules(layers, layer_norm=layer_norm)


def get_diffar_decoder_block_spec(
    num_layers: int,
    transformer_impl: str,
    attention_backend: str,
    config: TransformerConfig,
    use_mla: bool = False,
    qk_layernorm: bool = False,
    stack_offset: int = 0,
    total_layers: Optional[int] = None,
    use_self_attention: bool = False,
) -> TransformerBlockSubmodules:
    total_layers = stack_offset + num_layers if total_layers is None else total_layers
    if use_self_attention:
        dense_layer = (
            _te_encoder_mla_layer_spec(config, attention_backend, qk_layernorm, force_dense=True)
            if transformer_impl == "transformer_engine" and use_mla
            else _te_encoder_layer_spec(config, attention_backend, force_dense=True)
            if transformer_impl == "transformer_engine"
            else _local_encoder_mla_layer_spec(
                config, attention_backend, qk_layernorm, force_dense=True
            )
            if use_mla
            else _local_encoder_layer_spec(config, attention_backend, force_dense=True)
        )
    else:
        dense_layer = (
            _te_decoder_mla_layer_spec(config, attention_backend, qk_layernorm, force_dense=True)
            if transformer_impl == "transformer_engine" and use_mla
            else _te_decoder_layer_spec(config, attention_backend, force_dense=True)
            if transformer_impl == "transformer_engine"
            else _local_decoder_mla_layer_spec(
                config, attention_backend, qk_layernorm, force_dense=True
            )
            if use_mla
            else _local_decoder_layer_spec(config, attention_backend, force_dense=True)
        )
    if _moe_enabled(config):
        if use_self_attention:
            moe_layer = (
                _te_encoder_mla_layer_spec(config, attention_backend, qk_layernorm)
                if transformer_impl == "transformer_engine" and use_mla
                else _te_encoder_layer_spec(config, attention_backend)
                if transformer_impl == "transformer_engine"
                else _local_encoder_mla_layer_spec(config, attention_backend, qk_layernorm)
                if use_mla
                else _local_encoder_layer_spec(config, attention_backend)
            )
        else:
            moe_layer = (
                _te_decoder_mla_layer_spec(config, attention_backend, qk_layernorm)
                if transformer_impl == "transformer_engine" and use_mla
                else _te_decoder_layer_spec(config, attention_backend)
                if transformer_impl == "transformer_engine"
                else _local_decoder_mla_layer_spec(config, attention_backend, qk_layernorm)
                if use_mla
                else _local_decoder_layer_spec(config, attention_backend)
            )
        pattern = _moe_layer_pattern(
            config,
            stack_name="decoder",
            num_layers=num_layers,
            stack_offset=stack_offset,
            total_layers=total_layers,
        )
        layers = _layer_specs_from_pattern(dense_layer, moe_layer, pattern)
    else:
        layers = [dense_layer] * num_layers
    layer_norm = TENorm if transformer_impl == "transformer_engine" else _local_norm_module(config)
    return TransformerBlockSubmodules(layers, layer_norm=layer_norm)


def diffar_position_ids(token_ids: Tensor) -> Tensor:
    seq_length = token_ids.size(1)
    position_ids = torch.arange(seq_length, dtype=torch.long, device=token_ids.device)
    return position_ids.unsqueeze(0).expand_as(token_ids)


def _init_linear(module: nn.Linear, config: TransformerConfig) -> None:
    init_method = getattr(config, "init_method", None)
    if callable(init_method):
        init_method(module.weight)
    else:
        nn.init.normal_(module.weight, mean=0.0, std=getattr(config, "init_method_std", 0.02))
    if module.bias is not None:
        nn.init.zeros_(module.bias)


class CleanLinearPooler(nn.Module):
    """Local learned pooling from d clean tokens to one clean latent."""

    def __init__(self, config: TransformerConfig, compression_rate: int) -> None:
        super().__init__()
        self.compression_rate = compression_rate
        self.proj = nn.Linear(
            compression_rate * config.hidden_size,
            config.hidden_size,
            bias=config.add_bias_linear,
        )
        _init_linear(self.proj, config)

    def forward(self, x: Tensor) -> Tensor:
        seq_len, batch_size, hidden_size = x.shape
        if seq_len == 0:
            return x
        if seq_len % self.compression_rate != 0:
            raise ValueError("Clean stream length must be divisible by clean compression rate.")
        x = x.transpose(0, 1).contiguous()
        x = x.reshape(batch_size, seq_len // self.compression_rate, self.compression_rate * hidden_size)
        return self.proj(x).transpose(0, 1).contiguous()


class LocalQFormerLayer(nn.Module):
    """Small local Q-Former layer for clean-stream compression."""

    def __init__(self, config: TransformerConfig, compression_rate: int, diff_block_size: int) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        if self.hidden_size % self.num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        self.head_dim = self.hidden_size // self.num_heads
        self.compression_rate = compression_rate
        self.diff_block_size = diff_block_size

        bias = config.add_bias_linear
        self.qkv_proj = nn.Linear(self.hidden_size, 3 * self.hidden_size, bias=bias)
        self.self_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=bias)
        self.cross_q_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=bias)
        self.cross_kv_proj = nn.Linear(self.hidden_size, 2 * self.hidden_size, bias=bias)
        self.cross_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=bias)
        self.mlp_fc1 = nn.Linear(self.hidden_size, config.ffn_hidden_size, bias=bias)
        self.mlp_fc2 = nn.Linear(config.ffn_hidden_size, self.hidden_size, bias=bias)
        for module in (
            self.qkv_proj,
            self.self_proj,
            self.cross_q_proj,
            self.cross_kv_proj,
            self.cross_proj,
            self.mlp_fc1,
            self.mlp_fc2,
        ):
            _init_linear(module, config)

        eps = getattr(config, "layernorm_epsilon", 1e-5)
        self.ln_self = nn.LayerNorm(self.hidden_size, eps=eps)
        self.ln_cross = nn.LayerNorm(self.hidden_size, eps=eps)
        self.ln_ctx = nn.LayerNorm(self.hidden_size, eps=eps)
        self.ln_mlp = nn.LayerNorm(self.hidden_size, eps=eps)
        self.dropout = float(config.hidden_dropout)

    def _split_heads(self, x: Tensor) -> Tensor:
        batch_size, seq_len, _ = x.shape
        return x.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

    def _merge_heads(self, x: Tensor) -> Tensor:
        batch_size, _, seq_len, _ = x.shape
        return x.transpose(1, 2).contiguous().view(batch_size, seq_len, self.hidden_size)

    def _self_attention_mask(
        self,
        query_len: int,
        key_len: Optional[int] = None,
        *,
        query_pos_offset: int = 0,
        key_pos_offset: int = 0,
        device: torch.device,
    ) -> Tensor:
        if key_len is None:
            key_len = query_len
        query_pos = (
            query_pos_offset + torch.arange(query_len, device=device) * self.compression_rate
        )
        key_pos = key_pos_offset + torch.arange(key_len, device=device) * self.compression_rate
        query_blocks = query_pos // self.diff_block_size
        key_blocks = key_pos // self.diff_block_size
        return query_blocks.unsqueeze(1) >= key_blocks.unsqueeze(0)

    def _self_attention(self, q: Tensor) -> Tensor:
        batch_size, seq_len, _ = q.shape
        qkv = self.qkv_proj(self.ln_self(q))
        q_proj, k_proj, v_proj = qkv.chunk(3, dim=-1)
        q_proj = self._split_heads(q_proj)
        k_proj = self._split_heads(k_proj)
        v_proj = self._split_heads(v_proj)
        mask = self._self_attention_mask(seq_len, device=q.device).unsqueeze(0).unsqueeze(0)
        attn_bias = torch.zeros(mask.shape, dtype=q_proj.dtype, device=q.device)
        attn_bias.masked_fill_(~mask, float("-inf"))
        y = F.scaled_dot_product_attention(
            q_proj,
            k_proj,
            v_proj,
            attn_mask=attn_bias,
            dropout_p=self.dropout if self.training else 0.0,
        )
        return self.self_proj(self._merge_heads(y))

    def _self_attention_cached(
        self,
        q: Tensor,
        *,
        cached_key: Optional[Tensor],
        cached_value: Optional[Tensor],
        query_pos_offset: int,
    ) -> tuple[Tensor, Tensor, Tensor]:
        batch_size, seq_len, _ = q.shape
        qkv = self.qkv_proj(self.ln_self(q))
        q_proj, k_proj, v_proj = qkv.chunk(3, dim=-1)
        q_proj = self._split_heads(q_proj)
        k_proj = self._split_heads(k_proj)
        v_proj = self._split_heads(v_proj)

        if cached_key is None:
            full_key = k_proj
            full_value = v_proj
            cached_query_len = 0
        else:
            if cached_value is None:
                raise ValueError("Q-Former cache is missing self-attention values.")
            cached_query_len = cached_key.size(2)
            full_key = torch.cat([cached_key, k_proj], dim=2)
            full_value = torch.cat([cached_value, v_proj], dim=2)
        if cached_query_len * self.compression_rate != query_pos_offset:
            raise ValueError("Q-Former self-attention cache does not match query offset.")

        mask = self._self_attention_mask(
            seq_len,
            full_key.size(2),
            query_pos_offset=query_pos_offset,
            device=q.device,
        ).unsqueeze(0).unsqueeze(0)
        attn_bias = torch.zeros(mask.shape, dtype=q_proj.dtype, device=q.device)
        attn_bias.masked_fill_(~mask, float("-inf"))
        y = F.scaled_dot_product_attention(
            q_proj,
            full_key,
            full_value,
            attn_mask=attn_bias,
            dropout_p=0.0,
        )
        return self.self_proj(self._merge_heads(y)), k_proj, v_proj

    def _local_cross_attention(self, q: Tensor, ctx: Tensor) -> Tensor:
        batch_size, n_query, _ = q.shape
        if ctx.size(1) != n_query * self.compression_rate:
            raise ValueError("Q-Former context length must equal queries * clean compression rate.")

        q_proj = self.cross_q_proj(self.ln_cross(q))
        ctx = self.ln_ctx(ctx).reshape(batch_size, n_query, self.compression_rate, self.hidden_size)
        k_proj, v_proj = self.cross_kv_proj(ctx).chunk(2, dim=-1)

        q_proj = q_proj.view(batch_size, n_query, self.num_heads, self.head_dim)
        k_proj = k_proj.view(batch_size, n_query, self.compression_rate, self.num_heads, self.head_dim)
        v_proj = v_proj.view(batch_size, n_query, self.compression_rate, self.num_heads, self.head_dim)

        scores = torch.einsum("bqhd,bqkhd->bhqk", q_proj, k_proj) / (self.head_dim ** 0.5)
        weights = torch.softmax(scores.float(), dim=-1).to(q_proj.dtype)
        if self.training and self.dropout > 0.0:
            weights = F.dropout(weights, p=self.dropout)
        y = torch.einsum("bhqk,bqkhd->bqhd", weights, v_proj)
        y = y.reshape(batch_size, n_query, self.hidden_size)
        return self.cross_proj(y)

    def forward(self, q: Tensor, ctx: Tensor) -> Tensor:
        q = q + self._self_attention(q)
        q = q + self._local_cross_attention(q, ctx)
        q = q + self.mlp_fc2(F.gelu(self.mlp_fc1(self.ln_mlp(q))))
        return q

    def forward_incremental(
        self,
        q: Tensor,
        ctx: Tensor,
        *,
        cached_key: Optional[Tensor],
        cached_value: Optional[Tensor],
        query_pos_offset: int,
    ) -> tuple[Tensor, Tensor, Tensor]:
        self_attention, key, value = self._self_attention_cached(
            q,
            cached_key=cached_key,
            cached_value=cached_value,
            query_pos_offset=query_pos_offset,
        )
        q = q + self_attention
        q = q + self._local_cross_attention(q, ctx)
        q = q + self.mlp_fc2(F.gelu(self.mlp_fc1(self.ln_mlp(q))))
        return q, key, value


class CleanQFormerCompressor(nn.Module):
    """Local Q-Former clean-stream compressor.

    Query i cross-attends only to clean tokens [i*d, (i+1)*d). Query
    self-attention is block-causal in original DiffAR block coordinates.
    """

    def __init__(
        self,
        config: TransformerConfig,
        max_sequence_length: int,
        compression_rate: int,
        diff_block_size: int,
        num_layers: int,
    ) -> None:
        super().__init__()
        self.compression_rate = compression_rate
        self.query_embed = nn.Embedding(max_sequence_length // compression_rate, config.hidden_size)
        nn.init.normal_(
            self.query_embed.weight,
            mean=0.0,
            std=getattr(config, "init_method_std", 0.02),
        )
        self.layers = nn.ModuleList(
            [
                LocalQFormerLayer(config, compression_rate, diff_block_size)
                for _ in range(num_layers)
            ]
        )

    def init_cache(self) -> dict:
        return {
            "cached_clean_len": 0,
            "cached_query_len": 0,
            "layer_keys": [None] * len(self.layers),
            "layer_values": [None] * len(self.layers),
        }

    def reset_cache(self, cache: dict) -> None:
        cache["cached_clean_len"] = 0
        cache["cached_query_len"] = 0
        for idx in range(len(self.layers)):
            cache["layer_keys"][idx] = None
            cache["layer_values"][idx] = None

    def forward(self, x: Tensor) -> Tensor:
        seq_len, batch_size, _ = x.shape
        if seq_len == 0:
            return x
        if seq_len % self.compression_rate != 0:
            raise ValueError("Clean stream length must be divisible by clean compression rate.")
        n_query = seq_len // self.compression_rate
        query_ids = torch.arange(n_query, dtype=torch.long, device=x.device)
        q = self.query_embed(query_ids).unsqueeze(0).expand(batch_size, -1, -1)
        ctx = x.transpose(0, 1).contiguous()
        for layer in self.layers:
            q = layer(q, ctx)
        return q.transpose(0, 1).contiguous()

    def forward_incremental(
        self,
        x: Tensor,
        cache: dict,
        *,
        pos_offset: Optional[int] = None,
        append: bool = True,
    ) -> Tensor:
        if self.training:
            raise ValueError("Q-Former KV cache is supported only in eval/inference mode.")
        seq_len, batch_size, _ = x.shape
        if seq_len == 0:
            return x
        if seq_len % self.compression_rate != 0:
            raise ValueError("Clean stream length must be divisible by clean compression rate.")
        if pos_offset is None:
            pos_offset = int(cache["cached_clean_len"])
        if pos_offset % self.compression_rate != 0:
            raise ValueError("Clean stream position offset must align with clean compression rate.")
        if append and pos_offset != int(cache["cached_clean_len"]):
            raise ValueError("Q-Former cache extension must be contiguous.")

        n_query = seq_len // self.compression_rate
        query_start = pos_offset // self.compression_rate
        query_ids = torch.arange(
            query_start,
            query_start + n_query,
            dtype=torch.long,
            device=x.device,
        )
        q = self.query_embed(query_ids).unsqueeze(0).expand(batch_size, -1, -1)
        ctx = x.transpose(0, 1).contiguous()

        new_keys = []
        new_values = []
        for layer_idx, layer in enumerate(self.layers):
            q, key, value = layer.forward_incremental(
                q,
                ctx,
                cached_key=cache["layer_keys"][layer_idx],
                cached_value=cache["layer_values"][layer_idx],
                query_pos_offset=pos_offset,
            )
            new_keys.append(key)
            new_values.append(value)

        if append:
            for layer_idx, (key, value) in enumerate(zip(new_keys, new_values, strict=True)):
                cache["layer_keys"][layer_idx] = (
                    key
                    if cache["layer_keys"][layer_idx] is None
                    else torch.cat([cache["layer_keys"][layer_idx], key], dim=2)
                )
                cache["layer_values"][layer_idx] = (
                    value
                    if cache["layer_values"][layer_idx] is None
                    else torch.cat([cache["layer_values"][layer_idx], value], dim=2)
                )
            cache["cached_clean_len"] = pos_offset + seq_len
            cache["cached_query_len"] = query_start + n_query

        return q.transpose(0, 1).contiguous()


@dataclass(frozen=True)
class DiffARModelConfig:
    encoder_num_layers: int
    decoder_num_layers: int
    vocab_size: int
    max_sequence_length: int
    diff_block_size: int
    mask_token_id: int
    position_embedding_type: Literal["learned_absolute", "rope"] = "rope"
    share_embeddings_and_output_weights: bool = True
    parallel_output: bool = True
    mdlm_no_decoder: bool = False
    attention_backend: Literal["dense", "magi", "flex"] = "dense"
    decoder_conditioning: Literal[
        "tok",
        "tok+cl",
        "self_condition",
        "prefix",
        "prefix+cl",
        "prefix+cs",
        "prefix+cs+ar",
        "fuse+cs+ar",
    ] = "tok"
    clean_compression: Literal["none", "linear", "qformer"] = "none"
    clean_compression_rate: int = 1
    clean_qformer_num_layers: int = 1
    clean_qformer_use_kv_cache: bool = False
    eod_token_id: int = -1
    fuse_zero_init: bool = False
    encoder_final_norm: bool = True
    trainable_mask_embedding: bool = False
    valid_vocab_size: int = -1
    gated_lora: bool = False
    lora_rank: int = 64
    lora_alpha: float = 128.0
    lora_clean_stream: Literal["off", "shared"] = "off"
    rotary_base: Optional[float] = None
    rotary_percent: Optional[float] = None
    seq_len_interpolation_factor: Optional[float] = None



def _distill_chunk_losses(
    noisy_chunk: Tensor,
    clean_chunk: Tensor,
    *,
    temperature: float,
    compute_kl: bool,
    compute_rkl: bool,
    compute_tv: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    inv_temp = 1.0 / float(temperature)
    with torch.no_grad():
        log_p = F.log_softmax(clean_chunk.float() * inv_temp, dim=-1)
        p = log_p.exp()
    log_q = F.log_softmax(noisy_chunk.float() * inv_temp, dim=-1)
    zero = noisy_chunk.new_zeros((), dtype=torch.float32)
    kl_sum = (p * (log_p - log_q)).sum() if compute_kl else zero
    if compute_rkl or compute_tv:
        q = log_q.exp()
        rkl_sum = (q * (log_q - log_p)).sum() if compute_rkl else zero
        tv_sum = (0.5 * (q - p).abs()).sum() if compute_tv else zero
    else:
        rkl_sum = zero
        tv_sum = zero
    return kl_sum, rkl_sum, tv_sum


def compute_chunked_clean_to_noisy_distill(
    teacher_logits: Tensor,
    student_logits: Tensor,
    mask: Optional[Tensor] = None,
    *,
    valid_vocab_size: int = -1,
    temperature: float = 1.0,
    chunk_size: int = 512,
    compute_kl: bool = True,
    compute_rkl: bool = False,
    compute_tv: bool = True,
    use_checkpoint: bool = True,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Compute token-chunked fp32 Forward KL, Reverse KL, and TV over valid vocab."""
    if float(temperature) <= 0.0:
        raise ValueError(f"distill temperature must be positive, got {temperature}")
    if int(chunk_size) <= 0:
        raise ValueError(f"distill chunk_size must be positive, got {chunk_size}")

    vocab_dim = int(student_logits.size(-1))
    if int(teacher_logits.size(-1)) != vocab_dim:
        raise ValueError("teacher_logits and student_logits vocab dimensions must match")
    v_limit = int(valid_vocab_size) if 0 < int(valid_vocab_size) < vocab_dim else vocab_dim

    t_flat = teacher_logits.detach().reshape(-1, vocab_dim)
    s_flat = student_logits.reshape(-1, vocab_dim)
    if mask is not None:
        flat_mask = mask.reshape(-1) > 0
        t_sel = t_flat[flat_mask, :v_limit]
        s_sel = s_flat[flat_mask, :v_limit]
    else:
        t_sel = t_flat[:, :v_limit]
        s_sel = s_flat[:, :v_limit]

    n_tok = int(s_sel.size(0))
    if n_tok == 0:
        zero = (student_logits.sum() * 0.0).float()
        count = student_logits.new_zeros((), dtype=torch.float32)
        return zero, zero, zero, count

    kl_acc = student_logits.new_zeros((), dtype=torch.float32)
    rkl_acc = student_logits.new_zeros((), dtype=torch.float32)
    tv_acc = student_logits.new_zeros((), dtype=torch.float32)
    step = int(chunk_size)
    ckpt_active = bool(use_checkpoint and s_sel.requires_grad and torch.is_grad_enabled())

    for start in range(0, n_tok, step):
        end = min(start + step, n_tok)
        c_chunk = t_sel[start:end]
        n_chunk = s_sel[start:end]
        if ckpt_active:
            from torch.utils.checkpoint import checkpoint

            kl_c, rkl_c, tv_c = checkpoint(
                _distill_chunk_losses,
                n_chunk,
                c_chunk,
                temperature=float(temperature),
                compute_kl=bool(compute_kl),
                compute_rkl=bool(compute_rkl),
                compute_tv=bool(compute_tv),
                use_reentrant=False,
            )
        else:
            kl_c, rkl_c, tv_c = _distill_chunk_losses(
                n_chunk,
                c_chunk,
                temperature=float(temperature),
                compute_kl=bool(compute_kl),
                compute_rkl=bool(compute_rkl),
                compute_tv=bool(compute_tv),
            )
        if compute_kl:
            kl_acc = kl_acc + kl_c
        if compute_rkl:
            rkl_acc = rkl_acc + rkl_c
        if compute_tv:
            tv_acc = tv_acc + tv_c

    denom = float(n_tok)
    count = student_logits.new_tensor(denom, dtype=torch.float32)
    return kl_acc / denom, rkl_acc / denom, tv_acc / denom, count


class DiffARModel(LanguageModule):
    """DiffAR model using Megatron-Core blocks and vocab-parallel loss."""

    @staticmethod
    def _validate_mla_config(
        config: TransformerConfig,
        encoder_config: TransformerConfig,
        diffar_config: DiffARModelConfig,
    ) -> None:
        decoder_mla = getattr(config, "multi_latent_attention", False)
        encoder_mla = getattr(encoder_config, "multi_latent_attention", False)
        if decoder_mla != encoder_mla:
            raise ValueError(
                "DiffAR requires encoder and decoder multi_latent_attention settings to match."
            )
        if not decoder_mla:
            return
        shared_mla_fields = (
            "num_attention_heads",
            "num_query_groups",
            "q_lora_rank",
            "kv_lora_rank",
            "qk_head_dim",
            "qk_pos_emb_head_dim",
            "v_head_dim",
            "qk_layernorm",
        )
        for field_name in shared_mla_fields:
            if getattr(config, field_name, None) != getattr(encoder_config, field_name, None):
                raise ValueError(
                    "DiffAR MLA requires encoder and decoder TransformerConfig "
                    f"{field_name} to match."
                )
        if diffar_config.attention_backend not in {"dense", "flex"}:
            raise ValueError(
                "DiffAR MLA currently supports only --diffar-attention-backend dense or flex."
            )
        if diffar_config.position_embedding_type != "rope":
            raise ValueError("DiffAR MLA requires --position-embedding-type rope")
        for stack_name, stack_config in (("decoder", config), ("encoder", encoder_config)):
            if getattr(stack_config, "cache_mla_latents", False):
                raise ValueError(
                    f"DiffAR MLA training does not support {stack_name} cache_mla_latents yet"
                )
            if getattr(stack_config, "apply_rope_fusion", False):
                raise ValueError(
                    f"DiffAR MLA currently requires unfused external RoPE for the {stack_name}"
                )
            if getattr(stack_config, "rope_type", "rope") != "rope":
                raise ValueError(f"DiffAR MLA currently supports only {stack_name} rope_type='rope'")
            if getattr(stack_config, "no_rope_freq", None) is not None:
                raise ValueError(f"DiffAR MLA does not yet support {stack_name} no_rope_freq")
            if stack_config.num_query_groups != stack_config.num_attention_heads:
                raise ValueError(
                    "DiffAR MLA does not support GQA; "
                    f"{stack_name} num_query_groups must equal heads"
                )
            if (
                getattr(stack_config, "recompute_granularity", None) == "selective"
                and "mla_up_proj" in getattr(stack_config, "recompute_modules", [])
            ):
                raise ValueError(
                    f"DiffAR MLA does not yet support {stack_name} recompute_modules "
                    "containing mla_up_proj"
                )

        required_positive = {
            "kv_lora_rank": getattr(config, "kv_lora_rank", None),
            "qk_head_dim": getattr(config, "qk_head_dim", None),
            "qk_pos_emb_head_dim": getattr(config, "qk_pos_emb_head_dim", None),
            "v_head_dim": getattr(config, "v_head_dim", None),
        }
        for name, value in required_positive.items():
            if value is None or int(value) <= 0:
                raise ValueError(f"DiffAR MLA requires positive TransformerConfig.{name}")
        q_lora_rank = getattr(config, "q_lora_rank", None)
        if q_lora_rank is not None and int(q_lora_rank) <= 0:
            raise ValueError("TransformerConfig.q_lora_rank must be positive or None")

    def __init__(
        self,
        config: TransformerConfig,
        encoder_config: TransformerConfig,
        diffar_config: DiffARModelConfig,
        transformer_impl: str,
        pre_process: bool = True,
        post_process: bool = True,
        fp16_lm_cross_entropy: bool = False,
        pg_collection: Optional[ProcessGroupCollection] = None,
    ) -> None:
        super().__init__(config=config)
        if config.sequence_parallel:
            raise ValueError("DiffARModel currently expects --sequence-parallel to be disabled")
        if diffar_config.max_sequence_length % diffar_config.diff_block_size != 0:
            raise ValueError("--seq-length must be divisible by --diffar-block-size")
        if diffar_config.decoder_conditioning not in DECODER_CONDITIONING_MODES:
            raise ValueError(
                "--diffar-decoder-conditioning must be one of "
                f"{sorted(DECODER_CONDITIONING_MODES)}, got {diffar_config.decoder_conditioning!r}"
            )
        if diffar_config.clean_compression not in CLEAN_COMPRESSION_MODES:
            raise ValueError(
                "--diffar-clean-compression must be one of "
                f"{sorted(CLEAN_COMPRESSION_MODES)}, got {diffar_config.clean_compression!r}"
            )
        if diffar_config.clean_compression_rate <= 0:
            raise ValueError("--diffar-clean-compression-rate must be positive")
        if diffar_config.clean_compression == "none" and diffar_config.clean_compression_rate != 1:
            raise ValueError("--diffar-clean-compression-rate must be 1 when compression is 'none'")
        if (
            diffar_config.decoder_conditioning in CAUSAL_CLEAN_ENCODER_MODES
            and diffar_config.clean_compression != "none"
        ):
            raise ValueError(
                f"--diffar-decoder-conditioning {diffar_config.decoder_conditioning} "
                "requires --diffar-clean-compression none"
            )
        if diffar_config.clean_compression != "none":
            if diffar_config.clean_compression_rate > diffar_config.diff_block_size:
                raise ValueError("--diffar-clean-compression-rate must not exceed block size")
            if diffar_config.diff_block_size % diffar_config.clean_compression_rate != 0:
                raise ValueError("--diffar-block-size must be divisible by compression rate")
            if diffar_config.max_sequence_length % diffar_config.clean_compression_rate != 0:
                raise ValueError("--seq-length must be divisible by compression rate")
            if diffar_config.clean_compression == "qformer" and diffar_config.clean_qformer_num_layers <= 0:
                raise ValueError("--diffar-clean-qformer-num-layers must be positive")
        if diffar_config.clean_qformer_use_kv_cache and diffar_config.clean_compression != "qformer":
            raise ValueError("Q-Former KV cache requires --diffar-clean-compression qformer")
        self._validate_mla_config(config, encoder_config, diffar_config)

        self.config = config
        self.encoder_config = encoder_config
        self.diffar_config = diffar_config
        self.pre_process = pre_process
        self.post_process = post_process
        self.fp16_lm_cross_entropy = fp16_lm_cross_entropy
        self.share_embeddings_and_output_weights = diffar_config.share_embeddings_and_output_weights
        self.parallel_output = diffar_config.parallel_output
        self.model_type = ModelType.encoder_or_decoder
        self.xattn_needed = diffar_config.decoder_conditioning not in SELF_ATTN_DECODER_MODES
        self.attention_backend = diffar_config.attention_backend

        if pg_collection is None:
            required_pgs = ["tp", "cp", "pp"]
            if _moe_enabled(config) or _moe_enabled(encoder_config):
                required_pgs.extend(
                    [
                        "tp_cp",
                        "tp_dp_cp",
                        "ep",
                        "expt_tp",
                        "tp_ep",
                        "tp_ep_pp",
                        "dp",
                        "dp_cp",
                        "expt_dp",
                    ]
                )
            pg_collection = ProcessGroupCollection.use_mpu_process_groups(required_pgs=required_pgs)
        self.pg_collection = pg_collection
        self.tp_group = get_tensor_model_parallel_group_if_none(pg_collection.tp)

        self.position_embedding_type = diffar_config.position_embedding_type
        self.position_embeddings = None
        if self.pre_process:
            self.embedding = LanguageModelEmbedding(
                config=self.config,
                vocab_size=diffar_config.vocab_size,
                max_sequence_length=diffar_config.max_sequence_length,
                position_embedding_type=self.position_embedding_type,
                scatter_to_sequence_parallel=False,
                tp_group=self.tp_group,
            )
            if self.position_embedding_type == "learned_absolute":
                self.position_embeddings = self.embedding.position_embeddings

        if self.position_embedding_type == "rope":
            rotary_kv_channels = (
                self.config.qk_pos_emb_head_dim
                if getattr(self.config, "multi_latent_attention", False)
                else self.config.kv_channels
            )
            rotary_base = (
                float(diffar_config.rotary_base)
                if diffar_config.rotary_base is not None
                else float(getattr(self.config, "rotary_base", 10000.0))
            )
            rotary_percent = (
                float(diffar_config.rotary_percent)
                if diffar_config.rotary_percent is not None
                else float(getattr(self.config, "rotary_percent", 1.0))
            )
            seq_len_interp = (
                diffar_config.seq_len_interpolation_factor
                if diffar_config.seq_len_interpolation_factor is not None
                else getattr(self.config, "seq_len_interpolation_factor", None)
            )
            self.rotary_pos_emb = RotaryEmbedding(
                kv_channels=rotary_kv_channels,
                rotary_percent=rotary_percent,
                rotary_interleaved=self.config.rotary_interleaved,
                seq_len_interpolation_factor=seq_len_interp,
                rotary_base=rotary_base,
                use_cpu_initialization=self.config.use_cpu_initialization,
                cp_group=pg_collection.cp,
            )

        if diffar_config.clean_compression == "linear":
            self.clean_compressor = CleanLinearPooler(config, diffar_config.clean_compression_rate)
        elif diffar_config.clean_compression == "qformer":
            self.clean_compressor = CleanQFormerCompressor(
                config=config,
                max_sequence_length=diffar_config.max_sequence_length,
                compression_rate=diffar_config.clean_compression_rate,
                diff_block_size=diffar_config.diff_block_size,
                num_layers=diffar_config.clean_qformer_num_layers,
            )
        else:
            self.clean_compressor = nn.Identity()

        self.encoder = TransformerBlock(
            config=self.encoder_config,
            spec=get_diffar_encoder_block_spec(
                diffar_config.encoder_num_layers,
                transformer_impl,
                diffar_config.attention_backend,
                self.encoder_config,
                use_mla=getattr(self.encoder_config, "multi_latent_attention", False),
                qk_layernorm=getattr(self.encoder_config, "qk_layernorm", False),
                total_layers=diffar_config.encoder_num_layers + diffar_config.decoder_num_layers,
            ),
            pre_process=True,
            post_process=diffar_config.encoder_final_norm,
            pg_collection=pg_collection,
        )
        self.decoder = TransformerBlock(
            config=self.config,
            spec=get_diffar_decoder_block_spec(
                diffar_config.decoder_num_layers,
                transformer_impl,
                diffar_config.attention_backend,
                self.config,
                use_mla=getattr(self.config, "multi_latent_attention", False),
                qk_layernorm=getattr(self.config, "qk_layernorm", False),
                stack_offset=diffar_config.encoder_num_layers,
                total_layers=diffar_config.encoder_num_layers + diffar_config.decoder_num_layers,
                use_self_attention=(diffar_config.decoder_conditioning in SELF_ATTN_DECODER_MODES),
            ),
            pre_process=True,
            post_process=True,
            pg_collection=pg_collection,
        )

        if diffar_config.decoder_conditioning in FUSE_CONDITIONING_MODES:
            hidden_size = self.config.hidden_size
            eps = float(getattr(self.config, "layernorm_epsilon", 1e-6))
            base_std = float(getattr(self.config, "init_method_std", 0.02))
            total_layers = max(1, diffar_config.encoder_num_layers + diffar_config.decoder_num_layers)
            param_dtype = getattr(self.config, "params_dtype", None)
            self.fuse_norm = nn.RMSNorm(hidden_size, eps=eps, dtype=param_dtype)
            self.fuse_proj = nn.Linear(hidden_size, hidden_size, bias=False, dtype=param_dtype)
            if diffar_config.fuse_zero_init:
                nn.init.zeros_(self.fuse_proj.weight)
            else:
                nn.init.normal_(
                    self.fuse_proj.weight,
                    mean=0.0,
                    std=base_std / ((2.0 * float(total_layers)) ** 0.5),
                )
            self.fuse_null_emb = nn.Parameter(torch.empty(hidden_size, dtype=param_dtype))
            nn.init.normal_(self.fuse_null_emb, mean=0.0, std=base_std)
        else:
            self.fuse_norm = None
            self.fuse_proj = None
            self.fuse_null_emb = None

        if self.post_process:
            self.lm_head = T5LMHead(
                config,
                self.parallel_output,
                diffar_config.vocab_size,
                self.pre_process,
                self.share_embeddings_and_output_weights,
                tp_group=self.tp_group,
            )
            self.output_layer = self.lm_head.output_layer

        if self.pre_process and diffar_config.trainable_mask_embedding:
            param_dtype = getattr(self.config, "params_dtype", None)
            self.mask_embedding = nn.Parameter(
                torch.empty(self.config.hidden_size, dtype=param_dtype)
            )
            nn.init.normal_(
                self.mask_embedding,
                mean=0.0,
                std=float(getattr(self.config, "init_method_std", 0.02)),
            )
        else:
            self.mask_embedding = None

        if self.pre_process or self.post_process:
            self.setup_embeddings_and_output_layer()

        if diffar_config.gated_lora:
            self.lora_stream_state: Optional[LoRAStreamState] = apply_stream_routed_gated_lora(
                self,
                rank=diffar_config.lora_rank,
                alpha=diffar_config.lora_alpha,
                clean_stream=diffar_config.lora_clean_stream,
            )
        else:
            self.lora_stream_state = None

    def set_input_tensor(self, input_tensor) -> None:
        """Compatibility hook for Megatron pipeline schedules."""
        self.input_tensor = input_tensor

    def lora_stream_context(self, clean_len: int):
        return _lora_stream_ctx(getattr(self, "lora_stream_state", None), clean_len)

    def _apply_mask_embedding(self, embedded: Tensor, input_ids: Tensor) -> Tensor:
        mask_param = getattr(self, "mask_embedding", None)
        if mask_param is None:
            return embedded
        is_mask = (input_ids == int(self.diffar_config.mask_token_id)).transpose(0, 1).unsqueeze(-1)
        mask_vec = mask_param.to(dtype=embedded.dtype, device=embedded.device)
        return torch.where(is_mask, mask_vec, embedded)

    def _embed(self, input_ids: Tensor) -> Tensor:
        position_ids = diffar_position_ids(input_ids)
        embedded = self.embedding(input_ids=input_ids, position_ids=position_ids)
        return self._apply_mask_embedding(embedded, input_ids)

    def _embed_with_position_offset(self, input_ids: Tensor, position_offset: int = 0) -> Tensor:
        if position_offset == 0:
            return self._embed(input_ids)
        position_ids = torch.arange(
            int(position_offset),
            int(position_offset) + input_ids.size(1),
            dtype=torch.long,
            device=input_ids.device,
        ).unsqueeze(0)
        embedded = self.embedding(input_ids=input_ids, position_ids=position_ids.expand_as(input_ids))
        return self._apply_mask_embedding(embedded, input_ids)

    def _rope(self, seq_len: int) -> Optional[Tensor]:
        if self.position_embedding_type != "rope":
            return None
        return self.rotary_pos_emb(seq_len)

    def _compress_clean(self, clean_input: Tensor) -> Tensor:
        if self.diffar_config.clean_compression == "none":
            return clean_input
        return self.clean_compressor(clean_input)

    def _init_clean_compression_cache(self) -> dict:
        if self.diffar_config.clean_compression != "qformer":
            raise ValueError("Clean-compression cache is currently supported only for qformer.")
        return self.clean_compressor.init_cache()

    def _reset_clean_compression_cache(self, cache: dict) -> None:
        if self.diffar_config.clean_compression != "qformer":
            raise ValueError("Clean-compression cache is currently supported only for qformer.")
        self.clean_compressor.reset_cache(cache)

    def _compress_clean_incremental(
        self,
        clean_input: Tensor,
        cache: dict,
        *,
        pos_offset: Optional[int] = None,
    ) -> Tensor:
        if self.diffar_config.clean_compression != "qformer":
            raise ValueError("Incremental clean compression is currently supported only for qformer.")
        return self.clean_compressor.forward_incremental(
            clean_input,
            cache,
            pos_offset=pos_offset,
            append=True,
        )

    def _encode_streams(
        self,
        clean_input_ids: Tensor,
        noisy_input_ids: Tensor,
        encoder_attention_mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        clean_input = self._embed(clean_input_ids)
        noisy_input = self._embed(noisy_input_ids)
        clean_input = self._compress_clean(clean_input)
        encoder_input = torch.cat([clean_input, noisy_input], dim=0)

        rotary_pos_emb = None
        if self.position_embedding_type == "rope":
            base_rope = self._rope(noisy_input_ids.size(1))
            if self.diffar_config.clean_compression == "none":
                clean_rope = base_rope
            else:
                clean_rope = base_rope[:: self.diffar_config.clean_compression_rate]
            encoder_rope = torch.cat([clean_rope, base_rope], dim=0)
            rotary_pos_emb = (encoder_rope, encoder_rope)

        with self.lora_stream_context(clean_input.size(0)):
            encoder_hidden = self.encoder(
                hidden_states=encoder_input,
                attention_mask=encoder_attention_mask,
                rotary_pos_emb=rotary_pos_emb,
            )
        clean_len = clean_input.size(0)
        return encoder_hidden[:clean_len], encoder_hidden[clean_len:]

    def _encode(
        self,
        clean_input_ids: Tensor,
        noisy_input_ids: Tensor,
        encoder_attention_mask: Tensor,
    ) -> Tensor:
        return self._encode_streams(clean_input_ids, noisy_input_ids, encoder_attention_mask)[1]

    def _fuse_noisy_hidden_from_embed(
        self,
        encoder_hidden_states: Tensor,
        prev_embed: Tensor,
        prev_is_null: Optional[Tensor] = None,
    ) -> Tensor:
        """Coordinate-preserving residual fusion: U_n^(0) = H_n + W_prev(RMSNorm(e_prev))."""
        if self.fuse_norm is None or self.fuse_proj is None or self.fuse_null_emb is None:
            raise RuntimeError("Residual fuse layers are only initialized for fuse+* conditioning modes")
        if prev_is_null is not None:
            if prev_is_null.shape == (encoder_hidden_states.size(1), encoder_hidden_states.size(0)):
                null_mask = prev_is_null.transpose(0, 1).unsqueeze(-1)
            elif prev_is_null.shape == (encoder_hidden_states.size(0), encoder_hidden_states.size(1)):
                null_mask = prev_is_null.unsqueeze(-1)
            else:
                raise ValueError(
                    f"prev_is_null shape {tuple(prev_is_null.shape)} does not match "
                    f"encoder_hidden_states {(encoder_hidden_states.size(0), encoder_hidden_states.size(1))}"
                )
            null_vec = self.fuse_null_emb.to(dtype=prev_embed.dtype, device=prev_embed.device)
            prev_embed = torch.where(null_mask, null_vec, prev_embed)
        return encoder_hidden_states + self.fuse_proj(self.fuse_norm(prev_embed))

    def _fuse_noisy_hidden(
        self,
        encoder_hidden_states: Tensor,
        prev_input_ids: Tensor,
        prev_is_null: Optional[Tensor] = None,
        noisy_position_offset: int = 0,
    ) -> Tensor:
        prev_embed = self._embed_with_position_offset(prev_input_ids, noisy_position_offset)
        return self._fuse_noisy_hidden_from_embed(encoder_hidden_states, prev_embed, prev_is_null)

    def _decode(
        self,
        decoder_input_ids: Optional[Tensor],
        encoder_hidden_states: Tensor,
        decoder_attention_mask: Tensor | FlexAttentionMask | MagiAttentionMask,
        prefix_input_ids: Optional[Tensor] = None,
        clean_encoder_hidden_states: Optional[Tensor] = None,
        noisy_position_offset: int = 0,
        prev_input_ids: Optional[Tensor] = None,
        prev_is_null: Optional[Tensor] = None,
    ) -> Tensor:
        conditioning = self.diffar_config.decoder_conditioning
        seq_len = encoder_hidden_states.size(0)
        clean_len = 0
        context: Optional[Tensor] = None

        if conditioning == "tok":
            if decoder_input_ids is None:
                raise ValueError("decoder_input_ids is required for tok conditioning")
            decoder_input = self._embed_with_position_offset(decoder_input_ids, noisy_position_offset)
            context = encoder_hidden_states
            seq_len = decoder_input_ids.size(1)
        elif conditioning == "tok+cl":
            if decoder_input_ids is None:
                raise ValueError(
                    "decoder_input_ids is required for tok+cl conditioning"
                )
            if clean_encoder_hidden_states is None:
                raise ValueError(
                    "clean_encoder_hidden_states is required for "
                    "tok+cl conditioning"
                )
            decoder_input = self._embed_with_position_offset(decoder_input_ids, noisy_position_offset)
            clean_len = clean_encoder_hidden_states.size(0)
            context = torch.cat([clean_encoder_hidden_states, encoder_hidden_states], dim=0)
            seq_len = decoder_input_ids.size(1)
        elif conditioning == "self_condition":
            decoder_input = encoder_hidden_states
            context = encoder_hidden_states
        elif conditioning == "prefix":
            if prefix_input_ids is None:
                raise ValueError(
                    f"prefix_input_ids is required for {conditioning} conditioning"
                )
            if prefix_input_ids.size(1) != seq_len:
                raise ValueError("prefix_input_ids must match encoder hidden sequence length")
            decoder_input = encoder_hidden_states
            context = self._embed_with_position_offset(prefix_input_ids, noisy_position_offset)
        elif conditioning in FUSE_CONDITIONING_MODES:
            if clean_encoder_hidden_states is None:
                raise ValueError(
                    "clean_encoder_hidden_states is required for "
                    f"{conditioning} conditioning"
                )
            if prev_input_ids is None:
                if prefix_input_ids is None:
                    raise ValueError(
                        f"prev_input_ids or prefix_input_ids is required for {conditioning} conditioning"
                    )
                if prefix_input_ids.size(1) != seq_len:
                    raise ValueError("prefix_input_ids must match encoder hidden sequence length")
                prev_input_ids, prev_is_null = build_prev_token_ids_and_null_mask(
                    prefix_input_ids, eod_token_id=self.diffar_config.eod_token_id
                )
            elif prev_input_ids.size(1) != seq_len:
                raise ValueError("prev_input_ids must match encoder hidden sequence length")
            fused_noisy = self._fuse_noisy_hidden(
                encoder_hidden_states,
                prev_input_ids,
                prev_is_null=prev_is_null,
                noisy_position_offset=noisy_position_offset,
            )
            clean_len = clean_encoder_hidden_states.size(0)
            decoder_input = torch.cat([clean_encoder_hidden_states, fused_noisy], dim=0)
            context = None
        elif conditioning in {"prefix+cl", "prefix+cs", "prefix+cs+ar"}:
            if prefix_input_ids is None:
                raise ValueError(
                    f"prefix_input_ids is required for {conditioning} conditioning"
                )
            if clean_encoder_hidden_states is None:
                raise ValueError(
                    "clean_encoder_hidden_states is required for "
                    f"{conditioning} conditioning"
                )
            if prefix_input_ids.size(1) != seq_len:
                raise ValueError("prefix_input_ids must match encoder hidden sequence length")
            clean_len = clean_encoder_hidden_states.size(0)
            if conditioning == "prefix+cl":
                decoder_input = encoder_hidden_states
                context = torch.cat(
                    [
                        clean_encoder_hidden_states,
                        self._embed_with_position_offset(prefix_input_ids, noisy_position_offset),
                    ],
                    dim=0,
                )
            else:
                decoder_input = torch.cat([clean_encoder_hidden_states, encoder_hidden_states], dim=0)
                context = self._embed_with_position_offset(prefix_input_ids, noisy_position_offset)
        else:
            raise ValueError(f"Unsupported decoder_conditioning={conditioning!r}")

        rotary_pos_emb = None
        if self.position_embedding_type == "rope":
            rope_len = int(noisy_position_offset) + seq_len
            if clean_len > 0:
                rope_len = max(rope_len, clean_len * self.diffar_config.clean_compression_rate)
            base_rope = self._rope(rope_len)
            noisy_rope = base_rope[int(noisy_position_offset) : int(noisy_position_offset) + seq_len]
            if conditioning in ({"prefix+cl", "tok+cl"} | CLEAN_STREAM_CONDITIONING_MODES):
                if self.diffar_config.clean_compression == "none":
                    clean_rope = base_rope[:clean_len]
                else:
                    clean_rope = base_rope[
                        : clean_len * self.diffar_config.clean_compression_rate :
                        self.diffar_config.clean_compression_rate
                    ]
                if conditioning == "fuse+cs+ar":
                    query_rope = torch.cat([clean_rope, noisy_rope], dim=0)
                    fused_kv_rope = query_rope
                elif conditioning in {"prefix+cl", "tok+cl"}:
                    query_rope = noisy_rope
                    fused_kv_rope = torch.cat([clean_rope, noisy_rope, noisy_rope], dim=0)
                else:
                    query_rope = torch.cat([clean_rope, noisy_rope], dim=0)
                    fused_kv_rope = torch.cat([noisy_rope, clean_rope, noisy_rope], dim=0)
            else:
                query_rope = noisy_rope
                fused_kv_rope = torch.cat([noisy_rope, noisy_rope], dim=0)
            rotary_pos_emb = (query_rope, fused_kv_rope)

        lora_clean_len = (
            clean_len
            if conditioning in (SELF_ATTN_DECODER_MODES | {"prefix+cs", "prefix+cs+ar"})
            else 0
        )
        with self.lora_stream_context(lora_clean_len):
            if conditioning in SELF_ATTN_DECODER_MODES:
                return self.decoder(
                    hidden_states=decoder_input,
                    attention_mask=decoder_attention_mask,
                    rotary_pos_emb=rotary_pos_emb,
                )
            return self.decoder(
                hidden_states=decoder_input,
                attention_mask=None,
                context=context,
                context_mask=decoder_attention_mask,
                rotary_pos_emb=rotary_pos_emb,
            )

    def forward(
        self,
        clean_input_ids: Tensor,
        noisy_input_ids: Tensor,
        decoder_input_ids: Tensor,
        encoder_attention_mask: Tensor,
        decoder_attention_mask: Tensor,
        prefix_input_ids: Optional[Tensor] = None,
        lm_labels: Optional[Tensor] = None,
        return_logits: bool = False,
        return_clean_stream_logits: bool = False,
        noisy_stream_only: bool = False,
        prev_input_ids: Optional[Tensor] = None,
        prev_is_null: Optional[Tensor] = None,
        distill_kl_weight: float = 0.0,
        distill_rkl_weight: float = 0.0,
        distill_tv_weight: float = 0.0,
        distill_temperature: float = 1.0,
        distill_chunk_size: int = 512,
        distill_mask: Optional[Tensor] = None,
        ce_requires_grad: bool = True,
    ) -> Tensor:
        conditioning = self.diffar_config.decoder_conditioning
        clean_stream_mode = conditioning in CLEAN_STREAM_CONDITIONING_MODES
        causal_clean_stream_mode = conditioning in CAUSAL_CLEAN_ENCODER_MODES
        if return_clean_stream_logits and not causal_clean_stream_mode:
            raise ValueError(
                "return_clean_stream_logits is only supported for "
                "prefix+cs+ar or fuse+cs+ar"
            )
        if self.diffar_config.decoder_conditioning in {"prefix+cl", "tok+cl"} | CLEAN_STREAM_CONDITIONING_MODES:
            clean_encoder_hidden_states, encoder_hidden_states = self._encode_streams(
                clean_input_ids,
                noisy_input_ids,
                encoder_attention_mask,
            )
        else:
            clean_encoder_hidden_states = None
            encoder_hidden_states = self._encode(clean_input_ids, noisy_input_ids, encoder_attention_mask)
        if (
            self.diffar_config.decoder_conditioning
            in {"prefix", "prefix+cl"}
            | CLEAN_STREAM_CONDITIONING_MODES
            and prefix_input_ids is None
        ):
            prefix_input_ids = clean_input_ids
        if getattr(self.diffar_config, "mdlm_no_decoder", False):
            # MDLM mode: no AR decoder; logits come straight from the
            # bidirectional encoder states over the noisy (masked) stream.
            decoder_hidden_states = encoder_hidden_states
        else:
            decoder_hidden_states = self._decode(
                decoder_input_ids,
                encoder_hidden_states,
                decoder_attention_mask,
                prefix_input_ids=prefix_input_ids,
                clean_encoder_hidden_states=clean_encoder_hidden_states,
                prev_input_ids=prev_input_ids,
                prev_is_null=prev_is_null,
            )
        dual_stream_decoder_logits = False
        if clean_stream_mode:
            if clean_encoder_hidden_states is None:
                raise ValueError("clean stream mode requires clean encoder hidden states")
            clean_hidden_len = clean_encoder_hidden_states.size(0)
            keep_clean_loss_stream = (
                causal_clean_stream_mode
                and not noisy_stream_only
                and (lm_labels is not None or return_clean_stream_logits)
            )
            if not keep_clean_loss_stream:
                decoder_hidden_states = decoder_hidden_states[clean_hidden_len:]
            else:
                dual_stream_decoder_logits = causal_clean_stream_mode
        else:
            clean_hidden_len = 0

        if noisy_stream_only:
            if not causal_clean_stream_mode:
                raise ValueError(
                    "noisy_stream_only is only valid for prefix+cs+ar or fuse+cs+ar"
                )
            if lm_labels is not None and lm_labels.size(1) != decoder_hidden_states.size(0):
                raise ValueError(
                    "noisy_stream_only requires lm_labels length == seq_len (not 2*seq_len)"
                )

        if not self.post_process:
            return decoder_hidden_states

        output_weight = self.shared_embedding_or_output_weight()
        distill_enabled = (
            float(distill_kl_weight) > 0.0
            or float(distill_rkl_weight) > 0.0
            or float(distill_tv_weight) > 0.0
        )
        valid_vocab_size = int(getattr(self.diffar_config, "valid_vocab_size", -1))
        tp_world = (
            parallel_state.get_tensor_model_parallel_world_size()
            if torch.distributed.is_initialized()
            else 1
        )
        if distill_enabled:
            if not dual_stream_decoder_logits or clean_hidden_len <= 1:
                raise ValueError(
                    "Clean->noisy self-distillation requires dual-stream logits with seq_len >= 2"
                )
            if tp_world != 1:
                raise ValueError(
                    "Clean->noisy self-distillation currently requires tensor_model_parallel_size == 1"
                )

        if lm_labels is None:
            lm_logits = self.lm_head(decoder_hidden_states, word_embeddings_weight=output_weight)
            if return_clean_stream_logits:
                lm_logits = lm_logits[:clean_hidden_len]
            return lm_logits.transpose(0, 1).contiguous()

        if distill_enabled and not ce_requires_grad:
            # Pure self-distillation: skip lm_head backward on clean stream and skip fp32 CE backward graph.
            with torch.no_grad():
                clean_lm_logits = self.lm_head(
                    decoder_hidden_states[:clean_hidden_len],
                    word_embeddings_weight=output_weight,
                )
            noisy_lm_logits = self.lm_head(
                decoder_hidden_states[clean_hidden_len:],
                word_embeddings_weight=output_weight,
            )
            aligned_mask = (
                distill_mask[:, 1:]
                if distill_mask is not None
                else None
            )
            kl_mean, rkl_mean, tv_mean, distill_count = compute_chunked_clean_to_noisy_distill(
                clean_lm_logits[:-1].transpose(0, 1),
                noisy_lm_logits[1:].transpose(0, 1),
                aligned_mask,
                valid_vocab_size=valid_vocab_size,
                temperature=float(distill_temperature),
                chunk_size=int(distill_chunk_size),
                compute_kl=float(distill_kl_weight) > 0.0,
                compute_rkl=float(distill_rkl_weight) > 0.0,
                compute_tv=float(distill_tv_weight) > 0.0,
                use_checkpoint=True,
            )
            with torch.no_grad():
                if 0 < valid_vocab_size < self.diffar_config.vocab_size and tp_world != 1:
                    raise ValueError(
                        "--diffar-valid-vocab-size masking currently requires tensor_model_parallel_size == 1"
                    )
                ce_chunks = []
                ce_step = max(1, int(distill_chunk_size))
                label_offset = 0
                for stream_logits in (clean_lm_logits, noisy_lm_logits.detach()):
                    stream_len = int(stream_logits.size(0))
                    for s_idx in range(0, stream_len, ce_step):
                        e_idx = min(s_idx + ce_step, stream_len)
                        chunk_logits = stream_logits[s_idx:e_idx]
                        if 0 < valid_vocab_size < self.diffar_config.vocab_size:
                            chunk_logits = chunk_logits.clone()
                            chunk_logits[..., valid_vocab_size:] = float("-inf")
                        chunk_labels = lm_labels[:, label_offset + s_idx : label_offset + e_idx]
                        ce_chunks.append(self.compute_language_model_loss(chunk_labels, chunk_logits))
                    label_offset += stream_len
                lm_loss = torch.cat(ce_chunks, dim=1)
            return lm_loss, kl_mean, rkl_mean, tv_mean, distill_count

        lm_logits = self.lm_head(decoder_hidden_states, word_embeddings_weight=output_weight)
        distill_outputs = None
        if distill_enabled:
            aligned_mask = (
                distill_mask[:, 1:]
                if distill_mask is not None
                else None
            )
            distill_outputs = compute_chunked_clean_to_noisy_distill(
                lm_logits[: clean_hidden_len - 1].transpose(0, 1),
                lm_logits[clean_hidden_len + 1 :].transpose(0, 1),
                aligned_mask,
                valid_vocab_size=valid_vocab_size,
                temperature=float(distill_temperature),
                chunk_size=int(distill_chunk_size),
                compute_kl=float(distill_kl_weight) > 0.0,
                compute_rkl=float(distill_rkl_weight) > 0.0,
                compute_tv=float(distill_tv_weight) > 0.0,
                use_checkpoint=True,
            )
        if 0 < valid_vocab_size < self.diffar_config.vocab_size:
            if tp_world != 1:
                raise ValueError(
                    "--diffar-valid-vocab-size masking currently requires tensor_model_parallel_size == 1"
                )
            lm_logits = lm_logits.clone()
            lm_logits[..., valid_vocab_size:] = float("-inf")
        if return_logits:
            returned_logits = lm_logits[clean_hidden_len:].clone() if dual_stream_decoder_logits else lm_logits.clone()
        lm_loss = self.compute_language_model_loss(lm_labels, lm_logits)
        if distill_outputs is not None:
            return (lm_loss, *distill_outputs)
        if return_logits:
            return lm_loss, returned_logits.transpose(0, 1).contiguous()
        return lm_loss

    def shared_embedding_or_output_weight(self) -> Tensor:
        if self.share_embeddings_and_output_weights and self.pre_process:
            return self.embedding.word_embeddings.weight
        if self.post_process:
            return self.lm_head.output_layer.weight
        if self.pre_process:
            return self.embedding.word_embeddings.weight
        return None


def build_diffar_model_from_args(args, config: TransformerConfig) -> DiffARModel:
    encoder_config = deepcopy(config)
    encoder_config.num_layers = args.encoder_num_layers or args.num_layers
    decoder_layers = args.decoder_num_layers if args.decoder_num_layers is not None \
        else args.num_layers
    config.num_layers = decoder_layers

    diffar_config = DiffARModelConfig(
        encoder_num_layers=encoder_config.num_layers,
        decoder_num_layers=decoder_layers,
        vocab_size=args.padded_vocab_size,
        max_sequence_length=args.seq_length,
        diff_block_size=args.diffar_block_size,
        mask_token_id=args.diffar_mask_token_id,
        position_embedding_type=args.position_embedding_type,
        share_embeddings_and_output_weights=not args.untie_embeddings_and_output_weights,
        parallel_output=True,
        attention_backend=args.diffar_attention_backend,
        decoder_conditioning=getattr(args, "diffar_decoder_conditioning", "tok"),
        clean_compression=getattr(args, "diffar_clean_compression", "none"),
        clean_compression_rate=getattr(args, "diffar_clean_compression_rate", 1),
        clean_qformer_num_layers=getattr(args, "diffar_clean_qformer_num_layers", 1),
        clean_qformer_use_kv_cache=getattr(args, "diffar_clean_qformer_use_kv_cache", False),
        mdlm_no_decoder=getattr(args, "diffar_mdlm_no_decoder", False),
        eod_token_id=int(getattr(args, "diffar_eod_token_id", -1)),
        fuse_zero_init=bool(getattr(args, "diffar_fuse_zero_init", False)),
        encoder_final_norm=not bool(getattr(args, "diffar_no_encoder_final_norm", False)),
        trainable_mask_embedding=bool(getattr(args, "diffar_trainable_mask_embedding", False)),
        valid_vocab_size=int(getattr(args, "diffar_valid_vocab_size", -1)),
        gated_lora=bool(getattr(args, "diffar_gated_lora", False)),
        lora_rank=int(getattr(args, "diffar_lora_rank", 64)),
        lora_alpha=float(getattr(args, "diffar_lora_alpha", 128.0)),
        lora_clean_stream=str(getattr(args, "diffar_lora_clean_stream", "off")),
        rotary_base=float(getattr(args, "rotary_base", getattr(config, "rotary_base", 10000.0))),
        rotary_percent=float(getattr(args, "rotary_percent", getattr(config, "rotary_percent", 1.0))),
        seq_len_interpolation_factor=getattr(
            args,
            "seq_len_interpolation_factor",
            getattr(config, "seq_len_interpolation_factor", None),
        ),
    )
    total_layers = diffar_config.encoder_num_layers + diffar_config.decoder_num_layers
    encoder_config.diffar_moe_layer_offset = 0
    encoder_config.diffar_moe_total_num_layers = total_layers
    config.diffar_moe_layer_offset = diffar_config.encoder_num_layers
    config.diffar_moe_total_num_layers = total_layers
    return DiffARModel(
        config=config,
        encoder_config=encoder_config,
        diffar_config=diffar_config,
        transformer_impl=args.transformer_impl,
        fp16_lm_cross_entropy=args.fp16_lm_cross_entropy,
    )
