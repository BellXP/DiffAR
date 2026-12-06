#!/usr/bin/env python3
"""Inspect DiffAR Megatron torch_dist checkpoints.

The DiffAR eval launchers read ``iter_*/common.pt`` inline in bash.  This helper
centralizes that metadata extraction for dry-runs, summaries, and server launch
scripts.  When ``common.pt`` is absent (safetensors export) the args namespace comes
from the ``diffar_metadata.json`` sidecar next to the shards.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch


ATTRS: tuple[tuple[str, str, Any], ...] = (
    ("CKPT_TP_SIZE", "tensor_model_parallel_size", 1),
    ("CKPT_PP_SIZE", "pipeline_model_parallel_size", 1),
    ("CKPT_CP_SIZE", "context_parallel_size", 1),
    ("CKPT_EP_SIZE", "expert_model_parallel_size", 1),
    ("CKPT_ETP_SIZE", "expert_tensor_parallel_size", 1),
    ("CKPT_ENCODER_LAYERS", "encoder_num_layers", 13),
    ("CKPT_DECODER_LAYERS", "decoder_num_layers", 14),
    ("CKPT_HIDDEN_SIZE", "hidden_size", 2048),
    ("CKPT_FFN_HIDDEN_SIZE", "ffn_hidden_size", 11264),
    ("CKPT_NUM_ATTENTION_HEADS", "num_attention_heads", 16),
    ("CKPT_KV_CHANNELS", "kv_channels", 128),
    ("CKPT_SEQ_LEN", "seq_length", 4096),
    ("CKPT_MAX_POSITION_EMBEDDINGS", "max_position_embeddings", 4096),
    ("CKPT_MAKE_VOCAB_DIVISIBLE_BY", "make_vocab_size_divisible_by", 128),
    ("CKPT_VOCAB_SIZE", "vocab_size", None),
    ("CKPT_PADDED_VOCAB_SIZE", "padded_vocab_size", None),
    ("CKPT_MASK_TOKEN_ID", "diffar_mask_token_id", None),
    ("CKPT_DIFFAR_BLOCK_SIZE", "diffar_block_size", 64),
    ("CKPT_DIFFAR_CORRUPTION_MODE", "diffar_corruption_mode", "random_mask"),
    ("CKPT_DIFFAR_HYBRID_RANDOM_MASK_PROB", "diffar_hybrid_random_mask_prob", 0.5),
    ("CKPT_DIFFAR_ATTENTION_BACKEND", "diffar_attention_backend", "flex"),
    ("CKPT_DIFFAR_DECODER_CONDITIONING", "diffar_decoder_conditioning", None),
    ("CKPT_DIFFAR_CLEAN_COMPRESSION", "diffar_clean_compression", "none"),
    ("CKPT_DIFFAR_CLEAN_COMPRESSION_RATE", "diffar_clean_compression_rate", 1),
    ("CKPT_DIFFAR_CLEAN_QFORMER_NUM_LAYERS", "diffar_clean_qformer_num_layers", 1),
    ("CKPT_MLA_QK_LAYERNORM", "qk_layernorm", 0),
    ("CKPT_MLA_KV_LORA_RANK", "kv_lora_rank", 512),
    ("CKPT_MLA_QK_HEAD_DIM", "qk_head_dim", 128),
    ("CKPT_MLA_QK_POS_EMB_HEAD_DIM", "qk_pos_emb_head_dim", 64),
    ("CKPT_MLA_V_HEAD_DIM", "v_head_dim", 128),
    ("CKPT_MLA_ROTARY_SCALING_FACTOR", "rotary_scaling_factor", 40),
    ("CKPT_MLA_MSCALE", "mscale", 1.0),
    ("CKPT_MLA_MSCALE_ALL_DIM", "mscale_all_dim", 1.0),
    ("CKPT_MOE_NUM_EXPERTS", "num_experts", 64),
    ("CKPT_MOE_LAYER_FREQ", "moe_layer_freq", "([0]+[1]*26)"),
    ("CKPT_MOE_FFN_HIDDEN_SIZE", "moe_ffn_hidden_size", 1408),
    ("CKPT_MOE_SHARED_EXPERT_INTERMEDIATE_SIZE", "moe_shared_expert_intermediate_size", 2816),
    ("CKPT_MOE_ROUTER_LOAD_BALANCING_TYPE", "moe_router_load_balancing_type", "seq_aux_loss"),
    ("CKPT_MOE_ROUTER_TOPK", "moe_router_topk", 6),
    ("CKPT_MOE_ROUTER_TOPK_SCALING_FACTOR", "moe_router_topk_scaling_factor", 2.446),
    ("CKPT_MOE_ROUTER_SCORE_FUNCTION", "moe_router_score_function", "sigmoid"),
    ("CKPT_MOE_ROUTER_ENABLE_EXPERT_BIAS", "moe_router_enable_expert_bias", 1),
    ("CKPT_MOE_ROUTER_BIAS_UPDATE_RATE", "moe_router_bias_update_rate", 1e-3),
    ("CKPT_MOE_ROUTER_DTYPE", "moe_router_dtype", "fp32"),
    ("CKPT_MOE_GROUPED_GEMM", "moe_grouped_gemm", 1),
    ("CKPT_MOE_ROUTER_FUSION", "moe_router_fusion", 1),
    ("CKPT_MOE_AUX_LOSS_COEFF", "moe_aux_loss_coeff", 1e-3),
    ("CKPT_MOE_TOKEN_DISPATCHER_TYPE", "moe_token_dispatcher_type", "alltoall"),
    ("CKPT_MOE_PERMUTE_FUSION", "moe_permute_fusion", 1),
)


def _format_value(value: Any) -> Any:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(str(item) for item in value) + "]"
    return value


def _iteration_tag(iteration: int | str) -> str:
    return f"iter_{int(str(iteration).strip()):07d}"


def _latest_iteration(checkpoint_path: Path) -> int:
    tracker = checkpoint_path / "latest_checkpointed_iteration.txt"
    if not tracker.is_file():
        raise FileNotFoundError(f"Missing checkpoint tracker file: {tracker}")
    return int(tracker.read_text(encoding="utf-8").strip())


def inspect_checkpoint(checkpoint_path: Path, iteration: int | None) -> dict[str, Any]:
    checkpoint_path = checkpoint_path.resolve()
    if not checkpoint_path.is_dir():
        raise FileNotFoundError(f"Checkpoint root not found: {checkpoint_path}")

    if iteration is None:
        iteration = _latest_iteration(checkpoint_path)
    iter_tag = _iteration_tag(iteration)
    iter_dir = checkpoint_path / iter_tag
    common_pt = iter_dir / "common.pt"
    metadata_json = iter_dir / "metadata.json"
    diffar_metadata = iter_dir / "diffar_metadata.json"
    if not iter_dir.is_dir():
        raise FileNotFoundError(f"Missing requested checkpoint: {iter_dir}")
    values: dict[str, Any] = {
        "CHECKPOINT_PATH": str(checkpoint_path),
        "CHECKPOINT_ITER": int(iteration),
        "CHECKPOINT_ITER_DIR": iter_tag,
        "COMMON_PT": str(common_pt) if common_pt.is_file() else "",
        "METADATA_JSON": str(metadata_json) if metadata_json.is_file() else "",
        "DIFFAR_METADATA_JSON": str(diffar_metadata) if diffar_metadata.is_file() else "",
    }
    if common_pt.is_file():
        obj = torch.load(common_pt, map_location="cpu", weights_only=False)
        args = obj.get("args")
    elif diffar_metadata.is_file():
        meta = json.loads(diffar_metadata.read_text(encoding="utf-8"))
        args = SimpleNamespace(**meta.get("args", {}))
    elif metadata_json.is_file():
        for name, _attr, default in ATTRS:
            if default is not None:
                values[name] = _format_value(default)
        args = None
    else:
        raise FileNotFoundError(
            f"Missing checkpoint metadata: expected {common_pt}, {diffar_metadata} or {metadata_json}"
        )

    if args is not None:
        for name, attr, default in ATTRS:
            value = getattr(args, attr, default)
            if value is not None:
                values[name] = _format_value(value)

    values["TP_SIZE"] = int(os.environ.get("TP_SIZE", os.environ.get("TENSOR_MODEL_PARALLEL_SIZE", values.get("CKPT_TP_SIZE", 1))))
    values["PP_SIZE"] = int(os.environ.get("PP_SIZE", os.environ.get("PIPELINE_MODEL_PARALLEL_SIZE", values.get("CKPT_PP_SIZE", 1))))
    values["CP_SIZE"] = int(os.environ.get("CP_SIZE", os.environ.get("CONTEXT_PARALLEL_SIZE", values.get("CKPT_CP_SIZE", 1))))
    values["EP_SIZE"] = int(os.environ.get("EP_SIZE", os.environ.get("EXPERT_MODEL_PARALLEL_SIZE", 1)))
    values["ETP_SIZE"] = int(os.environ.get("ETP_SIZE", os.environ.get("EXPERT_TENSOR_PARALLEL_SIZE", values.get("CKPT_ETP_SIZE", 1))))
    if "CKPT_DIFFAR_DECODER_CONDITIONING" not in values and "DIFFAR_DECODER_CONDITIONING" not in os.environ:
        raise SystemExit(
            f"{iter_dir} carries no diffar_decoder_conditioning (pre-rename checkpoint metadata); "
            "re-export the checkpoint with tools/export_safetensors.py or re-download it"
        )
    runtime_overrides = {
        "CKPT_DIFFAR_BLOCK_SIZE": "DIFFAR_BLOCK_SIZE",
        "CKPT_DIFFAR_ATTENTION_BACKEND": "DIFFAR_ATTENTION_BACKEND",
        "CKPT_DIFFAR_DECODER_CONDITIONING": "DIFFAR_DECODER_CONDITIONING",
    }
    for key, env_name in runtime_overrides.items():
        if env_name in os.environ:
            values[key] = os.environ[env_name]
    return values


def _emit_env(values: dict[str, Any]) -> None:
    for key in sorted(values):
        print(f"{key}={values[key]}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-path", required=True, type=Path)
    parser.add_argument("--iteration", type=int, default=None)
    parser.add_argument("--format", choices=["json", "env"], default="json")
    args = parser.parse_args()

    values = inspect_checkpoint(args.checkpoint_path, args.iteration)
    if args.format == "env":
        _emit_env(values)
    else:
        print(json.dumps(values, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
