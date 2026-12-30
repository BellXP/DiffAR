"""Stream-routed saddle-free gated LoRA for DiffAR clean/noisy stream separation."""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Literal, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from megatron.core import parallel_state
from megatron.core.transformer.utils import (
    ensure_metadata_has_dp_cp_group,
    make_sharded_tensors_for_checkpoint,
    sharded_state_dict_default,
)


@torch.jit.script
def _fused_gated_bottleneck(ag: Tensor, scale2: float) -> Tensor:
    """Fused inference gate: (2 * scaling) * sigmoid(g_fp32) * a (exact fp32 gate math)."""
    a_out, g_logits = ag.chunk(2, dim=-1)
    gate = (scale2 * torch.sigmoid(g_logits.float())).to(a_out.dtype)
    return gate * a_out


LORA_TARGET_PATHS = (
    ("self_attention", "linear_qkv"),
    ("self_attention", "linear_proj"),
    ("mlp", "linear_fc1"),
    ("mlp", "linear_fc2"),
)


@dataclass
class LoRAStreamState:
    """Shared stream-routing state read by all StreamRoutedGatedLoRALinear modules."""

    mode: Literal["off", "shared"] = "off"
    clean_len: Optional[int] = None


@contextmanager
def lora_stream_context(state: Optional[LoRAStreamState], clean_len: int):
    """Explicitly bind the clean/noisy sequence split for LoRA-wrapped forward calls."""
    if state is None:
        yield
        return
    prev = state.clean_len
    state.clean_len = int(clean_len)
    try:
        yield
    finally:
        state.clean_len = prev


class StreamRoutedGatedLoRALinear(nn.Module):
    """Saddle-free bottleneck-gated LoRA with exact zero-delta clean-stream routing."""

    def __init__(
        self,
        base: nn.Module,
        *,
        rank: int,
        alpha: float,
        stream_state: LoRAStreamState,
        config=None,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got {rank}")
        if not hasattr(base, "weight") or base.weight is None:
            raise ValueError(f"Expected wrapped linear module to have .weight, got {type(base).__name__}")
        if base.weight.dim() != 2:
            raise ValueError(f"Expected 2D weight matrix, got shape {tuple(base.weight.shape)}")

        self.base = base
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = float(alpha) / float(rank)
        self.stream_state = stream_state
        self.config = config

        d_out, d_in = base.weight.shape
        param_dtype = base.weight.dtype
        device = base.weight.device

        self.lora_AG = nn.Parameter(
            torch.empty((2 * self.rank, d_in), dtype=param_dtype, device=device)
        )
        with torch.no_grad():
            nn.init.kaiming_uniform_(self.lora_AG[: self.rank], a=math.sqrt(5))
            self.lora_AG[self.rank :].zero_()

        self.lora_B = nn.Parameter(
            torch.zeros((d_out, self.rank), dtype=param_dtype, device=device)
        )
        self._rms_norm_eps: float = float(
            getattr(
                base,
                "eps",
                getattr(config, "layernorm_epsilon", 1e-6) if config is not None else 1e-6,
            )
        )

    def forward(self, x: Tensor, *args, **kwargs):
        base_res = self.base(x, *args, **kwargs)
        is_tuple = isinstance(base_res, tuple)
        base_out, base_bias = base_res if is_tuple else (base_res, None)

        if self.stream_state.mode == "off":
            clean_len = self.stream_state.clean_len
            if clean_len is None:
                raise RuntimeError("LoRA stream split clean_len must be set explicitly")
            if clean_len >= x.size(0):
                return (base_out, base_bias) if is_tuple else base_out
            x_noisy = x[clean_len:]
        elif self.stream_state.mode == "shared":
            clean_len = 0
            x_noisy = x
        else:
            raise ValueError(f"Unsupported lora_clean_stream mode: {self.stream_state.mode!r}")

        ln_w = getattr(self.base, "layer_norm_weight", None)
        if not torch.is_grad_enabled():
            if ln_w is not None:
                if ln_w.dtype == x_noisy.dtype:
                    # Native ATen rms_norm accumulates in fp32 internally without allocating fp32 casts.
                    x_in = F.rms_norm(x_noisy, (x_noisy.size(-1),), ln_w, self._rms_norm_eps)
                else:
                    x_in = F.rms_norm(
                        x_noisy.float(),
                        (x_noisy.size(-1),),
                        ln_w.float(),
                        self._rms_norm_eps,
                    ).to(x_noisy.dtype)
            else:
                x_in = x_noisy

            lora_ag = self.lora_AG if self.lora_AG.dtype == x_in.dtype else self.lora_AG.to(dtype=x_in.dtype)
            lora_b = self.lora_B if self.lora_B.dtype == x_in.dtype else self.lora_B.to(dtype=x_in.dtype)

            # Fold scaling into the low-rank r bottleneck and fuse base_out + gated_h @ lora_B.T into addmm_.
            gated_h = _fused_gated_bottleneck(F.linear(x_in, lora_ag), 2.0 * self.scaling)
            if (
                clean_len == 0
                and base_out.is_contiguous()
                and base_out.dtype == lora_b.dtype
                and gated_h.dtype == lora_b.dtype
            ):
                base_out.view(-1, lora_b.size(0)).addmm_(
                    gated_h.reshape(-1, self.rank), lora_b.t()
                )
                out = base_out
            else:
                delta = F.linear(gated_h, lora_b)
                if clean_len == 0:
                    out = base_out + delta
                else:
                    out = torch.cat([base_out[:clean_len], base_out[clean_len:] + delta], dim=0)
            return (out, base_bias) if is_tuple else out

        if ln_w is not None:
            eps = float(
                getattr(
                    self.base,
                    "eps",
                    getattr(self.config, "layernorm_epsilon", 1e-6) if self.config is not None else 1e-6,
                )
            )
            x_in = F.rms_norm(
                x_noisy.float(),
                (x_noisy.size(-1),),
                ln_w.float(),
                eps,
            ).to(x_noisy.dtype)
        else:
            x_in = x_noisy

        lora_ag = self.lora_AG if self.lora_AG.dtype == x_in.dtype else self.lora_AG.to(dtype=x_in.dtype)
        lora_b = self.lora_B if self.lora_B.dtype == x_in.dtype else self.lora_B.to(dtype=x_in.dtype)

        ag = F.linear(x_in, lora_ag)
        a_out, g_logits = ag.chunk(2, dim=-1)
        gate = (2.0 * torch.sigmoid(g_logits.float())).to(a_out.dtype)
        gated_h = gate * a_out
        delta = F.linear(gated_h, lora_b) * self.scaling

        if clean_len == 0:
            out = base_out + delta
        else:
            out = torch.cat([base_out[:clean_len], base_out[clean_len:] + delta], dim=0)

        return (out, base_bias) if is_tuple else out

    def sharded_state_dict(
        self,
        prefix: str = "",
        sharded_offsets: tuple[tuple[int, int, int], ...] = (),
        metadata: Optional[dict] = None,
    ) -> dict:
        metadata = ensure_metadata_has_dp_cp_group(metadata)
        tp_group = getattr(self.base, "tp_group", None)
        if tp_group is None:
            tp_group = parallel_state.get_tensor_model_parallel_group()

        sharded_state_dict = sharded_state_dict_default(
            self.base,
            f"{prefix}base.",
            sharded_offsets,
            metadata,
            tp_group=tp_group,
        )
        lora_sd = {"lora_AG": self.lora_AG, "lora_B": self.lora_B}
        sharded_state_dict.update(
            make_sharded_tensors_for_checkpoint(
                lora_sd,
                prefix,
                sharded_offsets=sharded_offsets,
                tp_group=tp_group,
                dp_cp_group=metadata["dp_cp_group"],
            )
        )
        return sharded_state_dict

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            modules = self.__dict__.get("_modules", {})
            base = modules.get("base")
            if base is not None:
                return getattr(base, name)
            raise


def apply_stream_routed_gated_lora(
    model,
    *,
    rank: int,
    alpha: float,
    clean_stream: Literal["off", "shared"] = "off",
) -> LoRAStreamState:
    """Wrap attention and MLP linears across encoder and decoder stacks with StreamRoutedGatedLoRALinear."""
    tp_world = (
        parallel_state.get_tensor_model_parallel_world_size()
        if torch.distributed.is_initialized()
        else 1
    )
    if tp_world != 1:
        raise ValueError(
            "StreamRoutedGatedLoRALinear currently requires tensor_model_parallel_size == 1"
        )
    if clean_stream not in {"off", "shared"}:
        raise ValueError(f"Unsupported --diffar-lora-clean-stream={clean_stream!r}")

    state = LoRAStreamState(mode=clean_stream, clean_len=None)
    for stack_name in ("encoder", "decoder"):
        stack = getattr(model, stack_name, None)
        if stack is None:
            continue
        for layer in stack.layers:
            for parent_name, attr_name in LORA_TARGET_PATHS:
                parent = getattr(layer, parent_name, None)
                if parent is None:
                    continue
                child = getattr(parent, attr_name, None)
                if child is None or isinstance(child, StreamRoutedGatedLoRALinear):
                    continue
                wrapped = StreamRoutedGatedLoRALinear(
                    child,
                    rank=rank,
                    alpha=alpha,
                    stream_state=state,
                    config=getattr(layer, "config", None),
                )
                setattr(parent, attr_name, wrapped)
    return state
