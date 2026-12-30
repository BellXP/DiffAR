"""Configuration loader and validation for DiffAR v1.2 vLLM serving."""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .refresh_head import (
    DEFAULT_REFRESH_POLICY,
    DEFAULT_REFRESH_R_MAX,
    DEFAULT_REFRESH_TAU,
    VALID_REFRESH_POLICIES,
    read_refresh_head_meta,
    resolve_refresh_head_defaults,
    resolve_refresh_head_path,
)

ENV_ADAPTER_PATH = "DIFFAR_ADAPTER_PATH"
ENV_STRIDE_K = "DIFFAR_STRIDE_K"
ENV_ENABLE_CUDAGRAPH = "DIFFAR_ENABLE_CUDAGRAPH"
ENV_CUDAGRAPH_SIZES = "DIFFAR_CUDAGRAPH_SIZES"
ENV_COALESCE_HOLD_STEPS = "DIFFAR_COALESCE_HOLD_STEPS"

# Native-TV adaptive mid-block refresh controls
ENV_ADAPTIVE_MODE = "DIFFAR_ADAPTIVE_MODE"
ENV_ADAPTIVE_TAU = "DIFFAR_ADAPTIVE_TAU"
ENV_ADAPTIVE_R_MAX = "DIFFAR_ADAPTIVE_R_MAX"
ENV_REFRESH_HEAD_PATH = "DIFFAR_REFRESH_HEAD_PATH"
ENV_REFRESH_POLICY = "DIFFAR_REFRESH_POLICY"
ENV_REFRESH_COALESCE_HOLD = "DIFFAR_REFRESH_COALESCE_HOLD"

VALID_STRIDES = (1, 4, 8, 16)
VALID_ADAPTIVE_MODES = ("off", "age_entropy", "refresh_head")
DEFAULT_CUDAGRAPH_SIZES = (1, 2, 4, 8, 16, 32, 64, 128)
DEFAULT_COALESCE_HOLD_STEPS = 3
DEFAULT_REFRESH_COALESCE_HOLD = 3
DEFAULT_ADAPTIVE_MODE = "off"
DEFAULT_ADAPTIVE_R_MAX = DEFAULT_REFRESH_R_MAX
DEFAULT_AGE_ENTROPY_TAU = 0.375


def _extract_diffar_additional_config(additional_config: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(additional_config, dict):
        return {}
    nested = additional_config.get("diffar")
    if isinstance(nested, dict):
        return nested
    return {}


def get_coalesce_hold_steps(additional_config: dict[str, Any] | None = None) -> int:
    """Read bounded-delay block-phase coalescing window H from additional_config/env (0 disables)."""
    dcfg = _extract_diffar_additional_config(additional_config)
    if "coalesce_hold_steps" in dcfg and dcfg["coalesce_hold_steps"] is not None:
        val = int(dcfg["coalesce_hold_steps"])
    else:
        raw = os.environ.get(ENV_COALESCE_HOLD_STEPS, "").strip()
        val = int(raw) if raw else DEFAULT_COALESCE_HOLD_STEPS
    if val < 0:
        raise ValueError(f"{ENV_COALESCE_HOLD_STEPS} must be >= 0, got {val}")
    return val


def _looks_like_hf_repo_id(path_str: str) -> bool:
    if not path_str or path_str.startswith(("/", ".", "~")):
        return False
    parts = path_str.split("/")
    return len(parts) == 2 and all(bool(p) and not p.startswith(".") for p in parts)


def _resolve_adapter_dir_or_hub(raw_path: str) -> Path:
    """Resolve a local adapter path or auto-download an HF Hub repo ID (respecting HF_HUB_OFFLINE)."""
    p = Path(raw_path)
    if p.exists():
        return p
    if not _looks_like_hf_repo_id(raw_path):
        return p

    offline_raw = os.environ.get("HF_HUB_OFFLINE", os.environ.get("HF_OFFLINE", "0")).strip().lower()
    offline = offline_raw in ("1", "true", "yes", "on")
    from huggingface_hub import snapshot_download

    local_dir = snapshot_download(
        repo_id=raw_path,
        allow_patterns=["adapter_*", "refresh_head*"],
        local_files_only=offline,
    )
    return Path(local_dir)


@dataclass(frozen=True)
class DiffARServeConfig:
    """Validated runtime configuration for DiffAR v1.2 (Qwen3-4B 31/5, S=16, fuse+cs+ar)."""

    adapter_path: str
    stride_k: int = 16
    block_size: int = 16
    num_encoder_layers: int = 31
    num_decoder_layers: int = 5
    lora_rank: int = 128
    lora_alpha: float = 256.0
    lora_clean_stream: str = "off"
    mask_token_id: int = 151669
    valid_vocab_size: int = 151669
    padded_vocab_size: int = 151936
    eod_token_id: int = 151645
    hidden_size: int = 2560
    ffn_hidden_size: int = 9728
    num_attention_heads: int = 32
    num_kv_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    no_encoder_final_norm: bool = True
    decoder_conditioning: str = "fuse+cs+ar"
    gated_lora: bool = True
    expected_tensor_count: int = 292
    enable_cudagraph: bool = True
    cudagraph_sizes: tuple[int, ...] = DEFAULT_CUDAGRAPH_SIZES
    coalesce_hold_steps: int = DEFAULT_COALESCE_HOLD_STEPS
    # Native-TV adaptive mid-block refresh
    adaptive_mode: str = DEFAULT_ADAPTIVE_MODE
    adaptive_tau: float = 0.0
    adaptive_r_max: int = DEFAULT_ADAPTIVE_R_MAX
    refresh_head_path: str = ""
    refresh_policy: str = DEFAULT_REFRESH_POLICY
    refresh_coalesce_hold_steps: int = DEFAULT_REFRESH_COALESCE_HOLD

    @property
    def num_total_layers(self) -> int:
        return self.num_encoder_layers + self.num_decoder_layers

    @property
    def lora_scaling(self) -> float:
        return float(self.lora_alpha) / float(self.lora_rank)

    @property
    def lora_scale2(self) -> float:
        """Exact Megatron Gated-LoRA scale factor: 2 * (alpha / rank) = 4.0."""
        return 2.0 * self.lora_scaling

    @property
    def adapter_weights_file(self) -> Path:
        p = Path(self.adapter_path)
        if p.is_file():
            return p
        return p / "adapter_model.safetensors"

    @property
    def adapter_config_file(self) -> Path:
        p = Path(self.adapter_path)
        if p.is_file():
            return p.parent / "adapter_config.json"
        return p / "adapter_config.json"

    def validate(self) -> None:
        if not self.adapter_path:
            raise ValueError(
                f"DiffAR adapter path must be provided via argument or {ENV_ADAPTER_PATH}."
            )
        if not self.adapter_weights_file.is_file():
            raise FileNotFoundError(
                f"DiffAR adapter weights not found: {self.adapter_weights_file}"
            )
        if self.block_size != 16:
            raise ValueError(f"DiffAR v1.2 requires block_size == 16, got {self.block_size}")
        if self.stride_k not in VALID_STRIDES:
            raise ValueError(
                f"DiffAR stride_k must be in {VALID_STRIDES}, got {self.stride_k}"
            )
        if self.decoder_conditioning != "fuse+cs+ar":
            raise ValueError(
                f"Unsupported decoder_conditioning={self.decoder_conditioning!r}; "
                "expected 'fuse+cs+ar'."
            )
        if not self.gated_lora:
            raise ValueError("DiffAR v1.2 requires gated_lora=True.")
        if self.lora_clean_stream != "off":
            raise ValueError(
                f"DiffAR v1.2 requires lora_clean_stream='off', got {self.lora_clean_stream!r}."
            )
        if not self.no_encoder_final_norm:
            raise ValueError("DiffAR v1.2 requires no_encoder_final_norm=True.")
        if self.lora_rank <= 0:
            raise ValueError(f"lora_rank must be positive, got {self.lora_rank}")
        if self.num_encoder_layers <= 0 or self.num_decoder_layers <= 0:
            raise ValueError(
                f"Invalid layer split: encoder={self.num_encoder_layers}, "
                f"decoder={self.num_decoder_layers}"
            )
        if self.num_attention_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be divisible by "
                f"num_kv_heads ({self.num_kv_heads})."
            )
        if self.mask_token_id < self.valid_vocab_size or self.mask_token_id >= self.padded_vocab_size:
            raise ValueError(
                f"mask_token_id={self.mask_token_id} inconsistent with "
                f"valid_vocab_size={self.valid_vocab_size}, padded_vocab_size={self.padded_vocab_size}"
            )
        if self.coalesce_hold_steps < 0:
            raise ValueError(
                f"coalesce_hold_steps must be >= 0, got {self.coalesce_hold_steps}"
            )
        if self.refresh_coalesce_hold_steps < 0:
            raise ValueError(
                f"refresh_coalesce_hold_steps must be >= 0, got {self.refresh_coalesce_hold_steps}"
            )
        # Strict Native-TV adaptive validation
        if self.adaptive_mode not in VALID_ADAPTIVE_MODES:
            raise ValueError(
                f"Unsupported adaptive_mode={self.adaptive_mode!r}; "
                f"expected one of {VALID_ADAPTIVE_MODES}."
            )
        if self.refresh_policy not in VALID_REFRESH_POLICIES:
            raise ValueError(
                f"Unsupported refresh_policy={self.refresh_policy!r}; "
                f"expected one of {VALID_REFRESH_POLICIES}."
            )
        if self.adaptive_r_max < 0 or self.adaptive_r_max >= self.block_size:
            raise ValueError(
                f"adaptive_r_max must be in [0, {self.block_size - 1}], got {self.adaptive_r_max}"
            )
        if self.adaptive_mode != "off":
            if self.stride_k != self.block_size:
                raise ValueError(
                    f"adaptive_mode={self.adaptive_mode!r} requires stride_k == {self.block_size}, "
                    f"got stride_k={self.stride_k}."
                )
            if not math.isfinite(self.adaptive_tau) or self.adaptive_tau < 0.0:
                raise ValueError(
                    f"adaptive_tau must be finite and >= 0.0 for adaptive_mode={self.adaptive_mode!r}, "
                    f"got {self.adaptive_tau!r}."
                )
        if self.adaptive_mode == "refresh_head":
            if not self.refresh_head_path or not Path(self.refresh_head_path).is_file():
                raise FileNotFoundError(
                    f"adaptive_mode='refresh_head' requires a valid Native-TV refresh head checkpoint "
                    f"(via additional_config['diffar']['refresh_head_path'], {ENV_REFRESH_HEAD_PATH}, "
                    f"or refresh_head.safetensors inside adapter_path={self.adapter_path!r})."
                )

    @classmethod
    def from_adapter_dir(
        cls,
        adapter_path: str | os.PathLike[str] | None = None,
        *,
        stride_k: int | None = None,
        enable_cudagraph: bool | None = None,
        cudagraph_sizes: tuple[int, ...] | list[int] | None = None,
        adaptive_mode: str | None = None,
        adaptive_tau: float | None = None,
        adaptive_r_max: int | None = None,
        refresh_head_path: str | os.PathLike[str] | None = None,
        refresh_policy: str | None = None,
        refresh_coalesce_hold_steps: int | None = None,
        additional_config: dict[str, Any] | None = None,
        hf_config: Any = None,
    ) -> DiffARServeConfig:
        """Load DiffARServeConfig with arg > additional_config['diffar'] > env > head sidecar defaults."""
        dcfg = _extract_diffar_additional_config(additional_config)

        resolved_path = str(
            adapter_path
            or dcfg.get("adapter_path")
            or os.environ.get(ENV_ADAPTER_PATH, "")
        ).strip()
        if not resolved_path:
            raise ValueError(
                f"DiffAR adapter path not specified. Set {ENV_ADAPTER_PATH}, "
                "additional_config['diffar']['adapter_path'], or pass adapter_path."
            )

        path_obj = _resolve_adapter_dir_or_hub(resolved_path)
        cfg_file = path_obj.parent / "adapter_config.json" if path_obj.is_file() else path_obj / "adapter_config.json"
        raw: dict[str, Any] = {}
        if cfg_file.is_file():
            with cfg_file.open("r", encoding="utf-8") as f:
                raw = json.load(f)

        # Resolve stride_k: explicit arg > additional_config > env > default(16)
        if stride_k is not None:
            resolved_k = int(stride_k)
        elif dcfg.get("stride_k") is not None:
            resolved_k = int(dcfg["stride_k"])
        else:
            env_k = os.environ.get(ENV_STRIDE_K, "").strip()
            resolved_k = int(env_k) if env_k else 16

        # Resolve enable_cudagraph
        if enable_cudagraph is not None:
            resolved_cg = bool(enable_cudagraph)
        elif dcfg.get("enable_cudagraph") is not None:
            resolved_cg = bool(dcfg["enable_cudagraph"])
        else:
            env_cg = os.environ.get(ENV_ENABLE_CUDAGRAPH, "").strip().lower()
            if env_cg in ("0", "false", "no", "off"):
                resolved_cg = False
            elif env_cg in ("1", "true", "yes", "on"):
                resolved_cg = True
            else:
                resolved_cg = True

        # Resolve cudagraph_sizes
        if cudagraph_sizes is not None:
            resolved_sizes = tuple(sorted({int(x) for x in cudagraph_sizes}))
        elif dcfg.get("cudagraph_sizes") is not None:
            resolved_sizes = tuple(sorted({int(x) for x in dcfg["cudagraph_sizes"]}))
        else:
            env_sizes = os.environ.get(ENV_CUDAGRAPH_SIZES, "").strip()
            if env_sizes:
                resolved_sizes = tuple(sorted({int(x) for x in env_sizes.split(",") if x.strip()}))
            else:
                resolved_sizes = DEFAULT_CUDAGRAPH_SIZES

        # Resolve adaptive mode
        if adaptive_mode is not None:
            resolved_amode = str(adaptive_mode).strip()
        elif dcfg.get("adaptive_mode") is not None:
            resolved_amode = str(dcfg["adaptive_mode"]).strip()
        else:
            env_amode = os.environ.get(ENV_ADAPTIVE_MODE, "").strip()
            resolved_amode = env_amode if env_amode else DEFAULT_ADAPTIVE_MODE

        # Resolve refresh_head_path BEFORE tau/policy so sidecar default_tau / default_policy apply
        raw_head_path = (
            str(refresh_head_path).strip()
            if refresh_head_path is not None
            else str(dcfg.get("refresh_head_path") or os.environ.get(ENV_REFRESH_HEAD_PATH, "")).strip()
        )
        resolved_head_str = ""
        head_meta: dict[str, Any] = {}
        if resolved_amode == "refresh_head":
            resolved_head = resolve_refresh_head_path(raw_head_path or None, str(path_obj))
            resolved_head_str = str(resolved_head) if resolved_head is not None else ""
            head_meta = read_refresh_head_meta(resolved_head_str)
        elif raw_head_path:
            resolved_head_str = raw_head_path
            head_meta = read_refresh_head_meta(resolved_head_str)

        sidecar_tau, sidecar_policy = resolve_refresh_head_defaults(head_meta)

        # Resolve refresh_policy
        if refresh_policy is not None:
            resolved_pol = str(refresh_policy).strip()
        elif dcfg.get("refresh_policy") is not None:
            resolved_pol = str(dcfg["refresh_policy"]).strip()
        else:
            env_pol = os.environ.get(ENV_REFRESH_POLICY, "").strip()
            resolved_pol = env_pol if env_pol else sidecar_policy

        # Resolve adaptive_r_max
        if adaptive_r_max is not None:
            resolved_rmax = int(adaptive_r_max)
        elif dcfg.get("adaptive_r_max") is not None:
            resolved_rmax = int(dcfg["adaptive_r_max"])
        else:
            env_rmax = os.environ.get(ENV_ADAPTIVE_R_MAX, "").strip()
            resolved_rmax = int(env_rmax) if env_rmax else DEFAULT_ADAPTIVE_R_MAX

        # Resolve adaptive_tau
        raw_tau: Any = None
        if adaptive_tau is not None:
            raw_tau = adaptive_tau
        elif dcfg.get("adaptive_tau") is not None:
            raw_tau = dcfg["adaptive_tau"]
        else:
            env_tau = os.environ.get(ENV_ADAPTIVE_TAU, "").strip()
            if env_tau:
                raw_tau = env_tau

        if raw_tau is not None:
            resolved_tau = float(raw_tau)
        elif resolved_amode == "age_entropy":
            resolved_tau = DEFAULT_AGE_ENTROPY_TAU
        elif resolved_amode == "refresh_head":
            resolved_tau = sidecar_tau if head_meta else DEFAULT_REFRESH_TAU
        else:
            resolved_tau = 0.0

        # Resolve refresh_coalesce_hold_steps (P0-5, default H_ref=3, 0 disables)
        if refresh_coalesce_hold_steps is not None:
            resolved_ref_hold = int(refresh_coalesce_hold_steps)
        elif dcfg.get("refresh_coalesce_hold_steps") is not None:
            resolved_ref_hold = int(dcfg["refresh_coalesce_hold_steps"])
        else:
            env_ref_hold = os.environ.get(ENV_REFRESH_COALESCE_HOLD, "").strip()
            resolved_ref_hold = int(env_ref_hold) if env_ref_hold else DEFAULT_REFRESH_COALESCE_HOLD

        rms_eps = raw.get("norm_epsilon")
        if rms_eps is None and hf_config is not None:
            rms_eps = getattr(hf_config, "rms_norm_eps", 1e-6)
        if rms_eps is None:
            rms_eps = 1e-6

        cfg = cls(
            adapter_path=str(path_obj),
            stride_k=resolved_k,
            block_size=int(raw.get("block_size", 16)),
            num_encoder_layers=int(raw.get("encoder_num_layers", 31)),
            num_decoder_layers=int(raw.get("decoder_num_layers", 5)),
            lora_rank=int(raw.get("lora_rank", 128)),
            lora_alpha=float(raw.get("lora_alpha", 256.0)),
            lora_clean_stream=str(raw.get("lora_clean_stream", "off")),
            mask_token_id=int(raw.get("mask_token_id", 151669)),
            valid_vocab_size=int(raw.get("valid_vocab_size", 151669)),
            padded_vocab_size=int(raw.get("padded_vocab_size", raw.get("vocab_size", 151936))),
            eod_token_id=int(raw.get("eod_token_id", 151645)),
            hidden_size=int(raw.get("hidden_size", 2560)),
            ffn_hidden_size=int(raw.get("ffn_hidden_size", 9728)),
            num_attention_heads=int(raw.get("num_attention_heads", 32)),
            num_kv_heads=int(raw.get("num_query_groups", 8)),
            head_dim=int(raw.get("kv_channels", 128)),
            rms_norm_eps=float(rms_eps),
            no_encoder_final_norm=bool(raw.get("no_encoder_final_norm", True)),
            decoder_conditioning=str(raw.get("decoder_conditioning", "fuse+cs+ar")),
            gated_lora=bool(raw.get("gated_lora", True)),
            expected_tensor_count=int(raw.get("tensor_count", 292)),
            enable_cudagraph=resolved_cg,
            cudagraph_sizes=resolved_sizes,
            coalesce_hold_steps=get_coalesce_hold_steps(additional_config),
            adaptive_mode=resolved_amode,
            adaptive_tau=resolved_tau,
            adaptive_r_max=resolved_rmax,
            refresh_head_path=resolved_head_str,
            refresh_policy=resolved_pol,
            refresh_coalesce_hold_steps=resolved_ref_hold,
        )
        cfg.validate()
        return cfg
