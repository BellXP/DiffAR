"""Direct HuggingFace Qwen3 safetensors loader, freeze helper, and metadata validator."""

from __future__ import annotations

import json
from contextlib import ExitStack
from pathlib import Path
from typing import Dict, Iterable, Tuple

import torch
from safetensors import safe_open

from megatron.core import parallel_state
from megatron_diffar.lora import LORA_TARGET_PATHS


def _unwrap_lora_base(module):
    return getattr(module, "base", module)


def _iter_safetensor_readers(hf_dir: Path) -> tuple[dict[str, str], dict[str, object], ExitStack]:
    index_path = hf_dir / "model.safetensors.index.json"
    single_path = hf_dir / "model.safetensors"
    stack = ExitStack()
    readers: dict[str, object] = {}

    if index_path.is_file():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = dict(index_data["weight_map"])
        for fname in sorted(set(weight_map.values())):
            fpath = hf_dir / fname
            if not fpath.is_file():
                raise FileNotFoundError(f"Missing safetensors shard: {fpath}")
            readers[fname] = stack.enter_context(safe_open(str(fpath), framework="pt", device="cpu"))
        return weight_map, readers, stack

    if single_path.is_file():
        reader = stack.enter_context(safe_open(str(single_path), framework="pt", device="cpu"))
        weight_map = {k: "model.safetensors" for k in reader.keys()}
        readers["model.safetensors"] = reader
        return weight_map, readers, stack

    raise FileNotFoundError(f"Neither model.safetensors.index.json nor model.safetensors found in {hf_dir}")


def _copy_tensor(dst: torch.Tensor, src: torch.Tensor, name: str) -> None:
    if tuple(dst.shape) != tuple(src.shape):
        raise ValueError(
            f"Shape mismatch for {name}: expected {tuple(dst.shape)}, got {tuple(src.shape)}"
        )
    with torch.no_grad():
        dst.copy_(src.to(device=dst.device, dtype=dst.dtype))


def _interleave_gqa_qkv(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    hidden_size: int,
) -> torch.Tensor:
    if num_heads % num_kv_heads != 0:
        raise ValueError(f"num_heads={num_heads} must be divisible by num_kv_heads={num_kv_heads}")
    heads_per_group = num_heads // num_kv_heads
    q_g = q_proj.view(num_kv_heads, heads_per_group * head_dim, hidden_size)
    k_g = k_proj.view(num_kv_heads, head_dim, hidden_size)
    v_g = v_proj.view(num_kv_heads, head_dim, hidden_size)
    return torch.cat([q_g, k_g, v_g], dim=1).reshape(
        (num_heads + 2 * num_kv_heads) * head_dim, hidden_size
    )


def _resolve_local_or_hub_dir(path_or_repo: str | Path) -> Path:
    """Return local path if it exists; otherwise download a Hugging Face repo ID via snapshot_download."""
    p = Path(path_or_repo)
    if p.exists():
        return p
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=str(path_or_repo)))


def validate_hf_qwen3_layout(
    hf_dir: str | Path,
    *,
    encoder_num_layers: int,
    decoder_num_layers: int,
    hidden_size: int,
    ffn_hidden_size: int,
    num_attention_heads: int,
    num_query_groups: int,
    kv_channels: int,
    padded_vocab_size: int,
) -> dict:
    """Validate HF Qwen3 config.json and safetensors index shapes without loading full weights."""
    hf_path = _resolve_local_or_hub_dir(hf_dir)
    cfg = json.loads((hf_path / "config.json").read_text(encoding="utf-8"))
    total_layers = int(encoder_num_layers) + int(decoder_num_layers)
    checks = [
        ("num_hidden_layers", int(cfg["num_hidden_layers"]), total_layers),
        ("hidden_size", int(cfg["hidden_size"]), int(hidden_size)),
        ("intermediate_size", int(cfg["intermediate_size"]), int(ffn_hidden_size)),
        ("num_attention_heads", int(cfg["num_attention_heads"]), int(num_attention_heads)),
        ("num_key_value_heads", int(cfg["num_key_value_heads"]), int(num_query_groups)),
        ("head_dim", int(cfg["head_dim"]), int(kv_channels)),
        ("vocab_size", int(cfg["vocab_size"]), int(padded_vocab_size)),
    ]
    for name, got, expected in checks:
        if got != expected:
            raise ValueError(f"HF Qwen3 {name}={got} != DiffAR {expected}")

    weight_map, readers, stack = _iter_safetensor_readers(hf_path)
    with stack:
        def _shape(k: str) -> tuple[int, ...]:
            if k not in weight_map:
                raise KeyError(f"Missing key {k!r} in {hf_path}")
            return tuple(readers[weight_map[k]].get_slice(k).get_shape())

        assert _shape("model.embed_tokens.weight") == (padded_vocab_size, hidden_size)
        assert _shape("model.norm.weight") == (hidden_size,)
        for layer_idx in range(total_layers):
            pfx = f"model.layers.{layer_idx}"
            assert _shape(f"{pfx}.input_layernorm.weight") == (hidden_size,)
            assert _shape(f"{pfx}.post_attention_layernorm.weight") == (hidden_size,)
            assert _shape(f"{pfx}.self_attn.q_proj.weight") == (
                num_attention_heads * kv_channels,
                hidden_size,
            )
            assert _shape(f"{pfx}.self_attn.k_proj.weight") == (
                num_query_groups * kv_channels,
                hidden_size,
            )
            assert _shape(f"{pfx}.self_attn.v_proj.weight") == (
                num_query_groups * kv_channels,
                hidden_size,
            )
            assert _shape(f"{pfx}.self_attn.o_proj.weight") == (
                hidden_size,
                num_attention_heads * kv_channels,
            )
            assert _shape(f"{pfx}.self_attn.q_norm.weight") == (kv_channels,)
            assert _shape(f"{pfx}.self_attn.k_norm.weight") == (kv_channels,)
            assert _shape(f"{pfx}.mlp.gate_proj.weight") == (ffn_hidden_size, hidden_size)
            assert _shape(f"{pfx}.mlp.up_proj.weight") == (ffn_hidden_size, hidden_size)
            assert _shape(f"{pfx}.mlp.down_proj.weight") == (hidden_size, ffn_hidden_size)
    return cfg


def load_hf_qwen3_into_diffar(model, hf_dir: str | Path) -> dict[str, int]:
    """Memory-map HuggingFace Qwen3 safetensors into a DiffARModel (TP=1)."""
    tp_world = (
        parallel_state.get_tensor_model_parallel_world_size()
        if torch.distributed.is_initialized()
        else 1
    )
    if tp_world != 1:
        raise ValueError("load_hf_qwen3_into_diffar currently requires tensor_model_parallel_size == 1")

    hf_path = _resolve_local_or_hub_dir(hf_dir)
    cfg = json.loads((hf_path / "config.json").read_text(encoding="utf-8"))
    e_layers = int(model.diffar_config.encoder_num_layers)
    d_layers = int(model.diffar_config.decoder_num_layers)
    total_layers = e_layers + d_layers
    hidden_size = int(model.config.hidden_size)
    ffn_hidden = int(model.config.ffn_hidden_size)
    num_heads = int(model.config.num_attention_heads)
    num_kv_heads = int(model.config.num_query_groups or num_heads)
    head_dim = int(model.config.kv_channels)

    if int(cfg["num_hidden_layers"]) != total_layers:
        raise ValueError(
            f"HF num_hidden_layers={cfg['num_hidden_layers']} != E+D={total_layers}"
        )
    if int(cfg["hidden_size"]) != hidden_size:
        raise ValueError(f"HF hidden_size={cfg['hidden_size']} != {hidden_size}")
    if int(cfg["intermediate_size"]) != ffn_hidden:
        raise ValueError(f"HF intermediate_size={cfg['intermediate_size']} != {ffn_hidden}")
    if int(cfg["num_attention_heads"]) != num_heads:
        raise ValueError(f"HF num_attention_heads={cfg['num_attention_heads']} != {num_heads}")
    if int(cfg["num_key_value_heads"]) != num_kv_heads:
        raise ValueError(f"HF num_key_value_heads={cfg['num_key_value_heads']} != {num_kv_heads}")
    if int(cfg["head_dim"]) != head_dim:
        raise ValueError(f"HF head_dim={cfg['head_dim']} != {head_dim}")

    weight_map, readers, stack = _iter_safetensor_readers(hf_path)
    loaded_tensors = 0
    with stack:
        def _get(key: str) -> torch.Tensor:
            if key not in weight_map:
                raise KeyError(f"Missing key {key!r} in {hf_path}")
            return readers[weight_map[key]].get_tensor(key)

        embed_w = _get("model.embed_tokens.weight")
        _copy_tensor(model.embedding.word_embeddings.weight, embed_w, "model.embed_tokens.weight")
        loaded_tensors += 1

        if not model.share_embeddings_and_output_weights and getattr(model, "lm_head", None) is not None:
            lm_w = _get("lm_head.weight") if "lm_head.weight" in weight_map else embed_w
            _copy_tensor(model.lm_head.output_layer.weight, lm_w, "lm_head.weight")
            loaded_tensors += 1

        if getattr(model, "mask_embedding", None) is not None:
            valid_vocab = int(getattr(model.diffar_config, "valid_vocab_size", -1))
            valid_slice = embed_w[:valid_vocab] if 0 < valid_vocab <= embed_w.size(0) else embed_w
            w_f = valid_slice.float()
            mean_val = w_f.mean()
            std_val = w_f.std()
            gen = torch.Generator(device="cpu").manual_seed(42)
            mask_init = mean_val + std_val * torch.randn(
                hidden_size, generator=gen, dtype=torch.float32
            )
            _copy_tensor(model.mask_embedding, mask_init, "mask_embedding")

        all_layers = [(i, layer) for i, layer in enumerate(model.encoder.layers)] + [
            (e_layers + j, layer) for j, layer in enumerate(model.decoder.layers)
        ]
        for global_idx, layer in all_layers:
            pfx = f"model.layers.{global_idx}"
            qkv_mod = _unwrap_lora_base(layer.self_attention.linear_qkv)
            proj_mod = _unwrap_lora_base(layer.self_attention.linear_proj)
            fc1_mod = _unwrap_lora_base(layer.mlp.linear_fc1)
            fc2_mod = _unwrap_lora_base(layer.mlp.linear_fc2)

            # Input layernorm (local or TE fused on linear_qkv)
            in_ln_w = _get(f"{pfx}.input_layernorm.weight")
            if getattr(layer, "input_layernorm", None) is not None and hasattr(layer.input_layernorm, "weight"):
                _copy_tensor(layer.input_layernorm.weight, in_ln_w, f"{pfx}.input_layernorm.weight")
            elif getattr(qkv_mod, "layer_norm_weight", None) is not None:
                _copy_tensor(qkv_mod.layer_norm_weight, in_ln_w, f"{pfx}.input_layernorm.weight")
            else:
                raise RuntimeError(f"Could not locate input_layernorm weight on layer {global_idx}")
            loaded_tensors += 1

            # Post-attention / pre-MLP layernorm (local or TE fused on linear_fc1)
            mlp_ln_w = _get(f"{pfx}.post_attention_layernorm.weight")
            if getattr(layer, "pre_mlp_layernorm", None) is not None and hasattr(layer.pre_mlp_layernorm, "weight"):
                _copy_tensor(layer.pre_mlp_layernorm.weight, mlp_ln_w, f"{pfx}.post_attention_layernorm.weight")
            elif getattr(fc1_mod, "layer_norm_weight", None) is not None:
                _copy_tensor(fc1_mod.layer_norm_weight, mlp_ln_w, f"{pfx}.post_attention_layernorm.weight")
            else:
                raise RuntimeError(f"Could not locate pre_mlp_layernorm weight on layer {global_idx}")
            loaded_tensors += 1

            # QKV interleaved GQA
            q_w = _get(f"{pfx}.self_attn.q_proj.weight")
            k_w = _get(f"{pfx}.self_attn.k_proj.weight")
            v_w = _get(f"{pfx}.self_attn.v_proj.weight")
            qkv_w = _interleave_gqa_qkv(
                q_w,
                k_w,
                v_w,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                hidden_size=hidden_size,
            )
            _copy_tensor(qkv_mod.weight, qkv_w, f"{pfx}.self_attn.qkv_proj.weight")
            loaded_tensors += 3

            # Per-head q_norm / k_norm
            if getattr(layer.self_attention, "q_layernorm", None) is not None and hasattr(
                layer.self_attention.q_layernorm, "weight"
            ):
                _copy_tensor(
                    layer.self_attention.q_layernorm.weight,
                    _get(f"{pfx}.self_attn.q_norm.weight"),
                    f"{pfx}.self_attn.q_norm.weight",
                )
                loaded_tensors += 1
            if getattr(layer.self_attention, "k_layernorm", None) is not None and hasattr(
                layer.self_attention.k_layernorm, "weight"
            ):
                _copy_tensor(
                    layer.self_attention.k_layernorm.weight,
                    _get(f"{pfx}.self_attn.k_norm.weight"),
                    f"{pfx}.self_attn.k_norm.weight",
                )
                loaded_tensors += 1

            # Output projection
            _copy_tensor(
                proj_mod.weight,
                _get(f"{pfx}.self_attn.o_proj.weight"),
                f"{pfx}.self_attn.o_proj.weight",
            )
            loaded_tensors += 1

            # SwiGLU gate + up -> linear_fc1, down -> linear_fc2
            fc1_w = torch.cat(
                [_get(f"{pfx}.mlp.gate_proj.weight"), _get(f"{pfx}.mlp.up_proj.weight")],
                dim=0,
            )
            _copy_tensor(fc1_mod.weight, fc1_w, f"{pfx}.mlp.gate_up_proj.weight")
            _copy_tensor(
                fc2_mod.weight,
                _get(f"{pfx}.mlp.down_proj.weight"),
                f"{pfx}.mlp.down_proj.weight",
            )
            loaded_tensors += 3

        # Final RMSNorm -> decoder.final_layernorm
        if getattr(model.decoder, "final_layernorm", None) is None:
            raise RuntimeError("Expected model.decoder.final_layernorm to exist for Qwen3 parity")
        _copy_tensor(
            model.decoder.final_layernorm.weight,
            _get("model.norm.weight"),
            "model.norm.weight",
        )
        loaded_tensors += 1

    return {"loaded_hf_tensors": loaded_tensors, "total_layers": total_layers}


def freeze_base_for_diffar_lora(model) -> dict[str, int]:
    """Freeze all base weights and enable grad ONLY on LoRA, Fuse, and mask_embedding."""
    for param in model.parameters():
        param.requires_grad_(False)

    trainable_names: list[str] = []
    for stack_name in ("encoder", "decoder"):
        stack = getattr(model, stack_name, None)
        if stack is None:
            continue
        for layer_idx, layer in enumerate(stack.layers):
            for parent_name, attr_name in LORA_TARGET_PATHS:
                parent = getattr(layer, parent_name, None)
                mod = getattr(parent, attr_name, None) if parent is not None else None
                if mod is None:
                    continue
                for p_name in ("lora_AG", "lora_B"):
                    param = getattr(mod, p_name, None)
                    if isinstance(param, torch.nn.Parameter):
                        param.requires_grad_(True)
                        trainable_names.append(f"{stack_name}.layers.{layer_idx}.{parent_name}.{attr_name}.{p_name}")

    for attr_path in (("fuse_norm", "weight"), ("fuse_proj", "weight")):
        mod = getattr(model, attr_path[0], None)
        if mod is not None and hasattr(mod, attr_path[1]):
            param = getattr(mod, attr_path[1])
            if isinstance(param, torch.nn.Parameter):
                param.requires_grad_(True)
                trainable_names.append(".".join(attr_path))

    for direct_name in ("fuse_null_emb", "mask_embedding"):
        param = getattr(model, direct_name, None)
        if isinstance(param, torch.nn.Parameter):
            param.requires_grad_(True)
            trainable_names.append(direct_name)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params
    return {
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "frozen_params": int(frozen_params),
        "trainable_tensors": len(trainable_names),
    }


# ---------------------------------------------------------------------------
# Standalone DiffAR v1.2 adapter loader (HF Qwen3 base + adapter_model.safetensors)
# ---------------------------------------------------------------------------

V12_ADAPTER_EXACT_KEYS = ("fuse_norm.weight", "fuse_proj.weight", "fuse_null_emb", "mask_embedding")
V12_ADAPTER_SUFFIXES = (".lora_AG", ".lora_B")

# normalized adapter_config key -> legacy (format_version 1) model_args key
_V12_LEGACY_MODEL_ARG_KEYS = {
    "encoder_num_layers": "encoder_num_layers",
    "decoder_num_layers": "decoder_num_layers",
    "block_size": "diffar_block_size",
    "decoder_conditioning": "diffar_decoder_conditioning",
    "no_encoder_final_norm": "diffar_no_encoder_final_norm",
    "gated_lora": "diffar_gated_lora",
    "lora_rank": "diffar_lora_rank",
    "lora_alpha": "diffar_lora_alpha",
    "lora_clean_stream": "diffar_lora_clean_stream",
    "valid_vocab_size": "diffar_valid_vocab_size",
    "mask_token_id": "diffar_mask_token_id",
    "eod_token_id": "diffar_eod_token_id",
    "padded_vocab_size": "padded_vocab_size",
    "hidden_size": "hidden_size",
    "ffn_hidden_size": "ffn_hidden_size",
    "num_attention_heads": "num_attention_heads",
    "num_query_groups": "num_query_groups",
    "kv_channels": "kv_channels",
    "rotary_base": "rotary_base",
}


def is_v12_adapter_param_name(name: str) -> bool:
    return name in V12_ADAPTER_EXACT_KEYS or name.endswith(V12_ADAPTER_SUFFIXES)


def diffar_adapter_fingerprint(model) -> dict:
    """Architecture fields an adapter must agree with (read from the live DiffARModel)."""
    dc = model.diffar_config
    cfg = model.config
    rotary = dc.rotary_base if dc.rotary_base is not None else getattr(cfg, "rotary_base", None)
    num_heads = int(cfg.num_attention_heads)
    return {
        "encoder_num_layers": int(dc.encoder_num_layers),
        "decoder_num_layers": int(dc.decoder_num_layers),
        "block_size": int(dc.diff_block_size),
        "decoder_conditioning": str(dc.decoder_conditioning),
        "no_encoder_final_norm": not bool(dc.encoder_final_norm),
        "gated_lora": bool(dc.gated_lora),
        "lora_rank": int(dc.lora_rank),
        "lora_alpha": float(dc.lora_alpha),
        "lora_clean_stream": str(dc.lora_clean_stream),
        "valid_vocab_size": int(dc.valid_vocab_size),
        "mask_token_id": int(dc.mask_token_id),
        "eod_token_id": int(dc.eod_token_id),
        "padded_vocab_size": int(dc.vocab_size),
        "hidden_size": int(cfg.hidden_size),
        "ffn_hidden_size": int(cfg.ffn_hidden_size),
        "num_attention_heads": num_heads,
        "num_query_groups": int(cfg.num_query_groups or num_heads),
        "kv_channels": int(cfg.kv_channels) if getattr(cfg, "kv_channels", None) else None,
        "rotary_base": float(rotary) if rotary is not None else None,
    }


def _adapter_cfg_value(cfg: dict, key: str):
    if cfg.get(key) is not None:
        return cfg[key]
    legacy = (cfg.get("model_args") or {}).get(_V12_LEGACY_MODEL_ARG_KEYS.get(key, key))
    return legacy


def _cfg_values_equal(expected, actual) -> bool:
    if isinstance(expected, bool) or isinstance(actual, bool):
        return bool(expected) == bool(actual)
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return float(expected) == float(actual)
    return str(expected) == str(actual)


def _resolve_adapter_files(adapter_path: str | Path) -> tuple[Path, Path | None]:
    p = _resolve_local_or_hub_dir(adapter_path)
    if p.is_dir():
        weights = p / "adapter_model.safetensors"
        cfg = p / "adapter_config.json"
    else:
        weights = p
        cfg = p.parent / "adapter_config.json"
    if not weights.is_file():
        raise FileNotFoundError(f"DiffAR v1.2 adapter weights not found: {weights}")
    return weights, (cfg if cfg.is_file() else None)


def load_v12_adapter_into_diffar(
    model,
    adapter_path: str | Path,
    *,
    args=None,
    strict_config: bool = True,
) -> dict:
    """Load an exported DiffAR v1.2 adapter (LoRA + Fuse + mask_embedding) into a DiffARModel.

    Call AFTER ``load_hf_qwen3_into_diffar`` (the frozen base comes from HF). Fails fast on any
    architecture / RoPE mismatch (``strict_config``) and on any adapter key-set mismatch.
    """
    tp_world = (
        parallel_state.get_tensor_model_parallel_world_size()
        if torch.distributed.is_initialized() and parallel_state.model_parallel_is_initialized()
        else 1
    )
    if tp_world != 1:
        raise ValueError("load_v12_adapter_into_diffar currently requires tensor_model_parallel_size == 1")

    weights_path, cfg_path = _resolve_adapter_files(adapter_path)
    adapter_cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path is not None else {}
    if adapter_cfg and adapter_cfg.get("format") not in (None, "diffar_v12_adapter"):
        raise ValueError(f"Unsupported adapter format {adapter_cfg.get('format')!r} in {cfg_path}")

    fingerprint = diffar_adapter_fingerprint(model)
    mismatches: list[str] = []
    unchecked: list[str] = []
    if strict_config:
        if not adapter_cfg:
            raise ValueError(f"strict_config=True but no adapter_config.json next to {weights_path}")
        for key, expected in fingerprint.items():
            actual = _adapter_cfg_value(adapter_cfg, key)
            if actual is None or expected is None:
                unchecked.append(key)
                continue
            if not _cfg_values_equal(expected, actual):
                mismatches.append(f"{key}: model={expected!r} adapter={actual!r}")
        cfg_rotary = _adapter_cfg_value(adapter_cfg, "rotary_base")
        if cfg_rotary is None:
            raise ValueError(
                "adapter_config.json has no rotary_base (legacy export); re-export with "
                "tools/export_v12_adapter.py or pass strict_config=False"
            )
        if args is not None and getattr(args, "rotary_base", None) is not None:
            if float(args.rotary_base) != float(cfg_rotary):
                mismatches.append(f"rotary_base: args={args.rotary_base!r} adapter={cfg_rotary!r}")
        if mismatches:
            raise ValueError("DiffAR v1.2 adapter config mismatch: " + "; ".join(mismatches))

    params = dict(model.named_parameters())
    expected_keys = {k for k in params if is_v12_adapter_param_name(k)}
    with safe_open(str(weights_path), framework="pt", device="cpu") as reader:
        file_keys = set(reader.keys())
        missing = sorted(expected_keys - file_keys)
        unexpected = sorted(file_keys - expected_keys)
        if missing or unexpected:
            raise ValueError(
                f"DiffAR v1.2 adapter key mismatch for {weights_path}: "
                f"missing={missing[:8]} (+{max(0, len(missing) - 8)}), "
                f"unexpected={unexpected[:8]} (+{max(0, len(unexpected) - 8)})"
            )
        total_params = 0
        for key in sorted(expected_keys):
            src = reader.get_tensor(key)
            if not torch.isfinite(src).all():
                raise ValueError(f"Non-finite values in adapter tensor {key}")
            _copy_tensor(params[key], src, key)
            total_params += int(src.numel())
    return {
        "adapter_path": str(weights_path),
        "loaded_adapter_tensors": len(expected_keys),
        "loaded_adapter_params": total_params,
        "iteration": adapter_cfg.get("iteration"),
        "unchecked_config_keys": unchecked,
    }
