#!/usr/bin/env python
"""Export lightweight DiffAR v1.2 adapter weights (LoRA + Fuse + mask_embedding) from torch_dist.

Writes ``adapter_model.safetensors`` + a self-describing ``adapter_config.json`` (format_version 2:
architecture, RoPE, vocab, LoRA and distillation provenance; local filesystem paths are never
written). ``--write-model-card`` additionally emits a sanitized ``README.md`` and ``SHA256SUMS``.
Load standalone with ``megatron_diffar.hf_qwen3_bridge.load_v12_adapter_into_diffar`` or the
``--diffar-init-from-hf <hf_dir> --diffar-load-adapter <adapter_dir>`` CLI flags.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Iterable, Sequence, Set

import torch
from safetensors.torch import save_file
from torch.distributed.checkpoint import FileSystemReader
from torch.distributed.checkpoint.format_utils import _EmptyStateDictLoadPlanner
from torch.distributed.checkpoint.metadata import TensorStorageMetadata
from torch.distributed.checkpoint.state_dict_loader import _load_state_dict

FORMAT_VERSION = 2
ADAPTER_EXACT_KEYS = {
    "fuse_norm.weight",
    "fuse_proj.weight",
    "fuse_null_emb",
    "mask_embedding",
}
ADAPTER_SUFFIXES = (".lora_AG", ".lora_B")

# Megatron args captured verbatim into model_args (paths are sanitized before writing).
_CAPTURED_ARGS = (
    "encoder_num_layers",
    "decoder_num_layers",
    "diffar_block_size",
    "diffar_decoder_conditioning",
    "diffar_gated_lora",
    "diffar_lora_rank",
    "diffar_lora_alpha",
    "diffar_lora_clean_stream",
    "diffar_mask_token_id",
    "diffar_valid_vocab_size",
    "diffar_eod_token_id",
    "diffar_no_encoder_final_norm",
    "diffar_trainable_mask_embedding",
    "diffar_fuse_zero_init",
    "diffar_init_from_hf",
    "diffar_corruption_mode",
    "diffar_distill_kl_weight",
    "diffar_distill_rkl_weight",
    "diffar_distill_tv_weight",
    "diffar_distill_temperature",
    "vocab_size",
    "padded_vocab_size",
    "hidden_size",
    "ffn_hidden_size",
    "num_attention_heads",
    "group_query_attention",
    "num_query_groups",
    "kv_channels",
    "qk_layernorm",
    "normalization",
    "norm_epsilon",
    "swiglu",
    "position_embedding_type",
    "rotary_base",
    "rotary_percent",
    "rotary_interleaved",
    "seq_len_interpolation_factor",
    "seq_length",
    "max_position_embeddings",
)

_KNOWN_BASE_MODELS = {
    "Qwen3-4B": "Qwen/Qwen3-4B",
    "Qwen3-4B-Base": "Qwen/Qwen3-4B-Base",
    "Qwen3-4B-Instruct-2507": "Qwen/Qwen3-4B-Instruct-2507",
}
_ABS_PATH_RE = re.compile(r"(?:^|[\s`\"'(=])(?:/|~/)[\w.-]+/")


class _SubsetPlanner(_EmptyStateDictLoadPlanner):
    def __init__(self, keys: Iterable[str]) -> None:
        super().__init__()
        self.keys: Set[str] = set(keys)

    def _should_include_key(self, key: str, metadata) -> bool:  # noqa: D401
        return key in self.keys


def is_v12_adapter_key(key: str) -> bool:
    if key.startswith(("optimizer", "rng_state", "per_bucket_numel")):
        return False
    if "_extra_state" in key:
        return False
    return key in ADAPTER_EXACT_KEYS or key.endswith(ADAPTER_SUFFIXES)


def _resolve_iter_dir(src: Path) -> Path:
    if (src / ".metadata").is_file():
        return src
    latest_file = src / "latest_checkpointed_iteration.txt"
    if latest_file.is_file():
        raw = latest_file.read_text(encoding="utf-8").strip()
        if raw.isdigit():
            cand = src / f"iter_{int(raw):07d}"
            if (cand / ".metadata").is_file():
                return cand
        cand = src / raw
        if (cand / ".metadata").is_file():
            return cand
    raise FileNotFoundError(f"Could not locate torch_dist .metadata under {src}")


def _sanitize_base_model_id(raw) -> str | None:
    """Map a local base-model path to a public identifier (never leak local paths)."""
    if raw is None:
        return None
    s = str(raw).strip().rstrip("/\\")
    if not s:
        return None
    if "/" not in s and "\\" not in s:
        return _KNOWN_BASE_MODELS.get(s, s)
    looks_like_hub_id = (
        not s.startswith(("/", ".", "~"))
        and "\\" not in s
        and s.count("/") == 1
        and not os.path.exists(s)
    )
    if looks_like_hub_id:
        return s
    name = re.split(r"[\\/]", s)[-1]
    return _KNOWN_BASE_MODELS.get(name, name)


def _sanitize_value(value):
    if isinstance(value, str) and (value.startswith(("/", "~")) or "\\" in value):
        return re.split(r"[\\/]", value.rstrip("/\\"))[-1]
    if isinstance(value, (bool, int, float)) or value is None:
        return value
    if isinstance(value, str):
        return value
    return str(value)


def _assert_no_local_paths(text: str, what: str) -> None:
    m = _ABS_PATH_RE.search(text)
    if m is not None:
        raise RuntimeError(f"Refusing to write {what}: contains an absolute local path near {text[m.start():m.start() + 40]!r}")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _build_config(common_meta: dict, *, iteration, base_model_id, tensor_count, total_params, total_bytes) -> dict:
    g = common_meta.get
    num_heads = g("num_attention_heads")
    if g("group_query_attention") is False:
        num_query_groups = num_heads
    else:
        num_query_groups = g("num_query_groups") or num_heads
    no_enc_norm = g("diffar_no_encoder_final_norm")
    model_args = {k: _sanitize_value(v) for k, v in common_meta.items() if k != "diffar_init_from_hf"}
    model_args["base_model_name_or_path"] = base_model_id
    return {
        "format": "diffar_v12_adapter",
        "format_version": FORMAT_VERSION,
        "base_model_name_or_path": base_model_id,
        "base_model": base_model_id,
        "iteration": int(iteration) if iteration is not None else None,
        "encoder_num_layers": g("encoder_num_layers"),
        "decoder_num_layers": g("decoder_num_layers"),
        "block_size": g("diffar_block_size"),
        "decoder_conditioning": g("diffar_decoder_conditioning"),
        "no_encoder_final_norm": bool(no_enc_norm) if no_enc_norm is not None else None,
        "gated_lora": g("diffar_gated_lora"),
        "lora_rank": g("diffar_lora_rank"),
        "lora_alpha": g("diffar_lora_alpha"),
        "lora_clean_stream": g("diffar_lora_clean_stream"),
        "trainable_mask_embedding": g("diffar_trainable_mask_embedding"),
        "fuse_zero_init": g("diffar_fuse_zero_init"),
        "rotary_base": g("rotary_base"),
        "rotary_percent": g("rotary_percent"),
        "rotary_interleaved": g("rotary_interleaved"),
        "seq_len_interpolation_factor": g("seq_len_interpolation_factor"),
        "position_embedding_type": g("position_embedding_type"),
        "seq_length": g("seq_length"),
        "max_position_embeddings": g("max_position_embeddings"),
        "valid_vocab_size": g("diffar_valid_vocab_size"),
        "padded_vocab_size": g("padded_vocab_size"),
        "vocab_size": g("vocab_size"),
        "mask_token_id": g("diffar_mask_token_id"),
        "eod_token_id": g("diffar_eod_token_id"),
        "hidden_size": g("hidden_size"),
        "ffn_hidden_size": g("ffn_hidden_size"),
        "num_attention_heads": num_heads,
        "group_query_attention": g("group_query_attention"),
        "num_query_groups": num_query_groups,
        "kv_channels": g("kv_channels"),
        "qk_layernorm": g("qk_layernorm"),
        "normalization": g("normalization"),
        "norm_epsilon": g("norm_epsilon"),
        "swiglu": g("swiglu"),
        "distillation": {
            "corruption_mode": g("diffar_corruption_mode"),
            "kl_weight": g("diffar_distill_kl_weight"),
            "rkl_weight": g("diffar_distill_rkl_weight"),
            "tv_weight": g("diffar_distill_tv_weight"),
            "temperature": g("diffar_distill_temperature"),
        },
        "tensor_count": int(tensor_count),
        "total_params": int(total_params),
        "total_bytes": int(total_bytes),
        "model_args": model_args,
    }


def _model_card(config: dict, weights_sha256: str) -> str:
    c = config
    lines = [
        "# DiffAR v1.2 adapter",
        "",
        f"Base model: `{c['base_model_name_or_path']}` (frozen; load from HuggingFace).",
        f"Iteration: `{c['iteration']}`",
        "",
        "Adapter = stream-routed bottleneck-gated LoRA (noisy stream only) + Fuse projection + "
        "mask embedding. The Clean-AR stream is bit-identical to the base model.",
        "",
        "| field | value |",
        "|---|---|",
    ]
    for key in (
        "encoder_num_layers", "decoder_num_layers", "block_size", "decoder_conditioning",
        "lora_rank", "lora_alpha", "lora_clean_stream", "rotary_base", "valid_vocab_size",
        "mask_token_id", "eod_token_id", "tensor_count", "total_params", "total_bytes",
    ):
        lines.append(f"| {key} | `{c.get(key)}` |")
    dist = c.get("distillation") or {}
    lines.append(f"| distillation | `{json.dumps(dist, sort_keys=True)}` |")
    lines += [
        "",
        "## Usage",
        "",
        "```bash",
        "torchrun --nproc_per_node 1 -m megatron_diffar.generate <model/tokenizer args> \\",
        "  --diffar-init-from-hf <local Qwen3 HF dir> \\",
        "  --diffar-load-adapter <this directory> \\",
        "  --sample-use-kv-cache --sample-use-encoder-kv-cache",
        "```",
        "",
        "```python",
        "from megatron_diffar.hf_qwen3_bridge import load_hf_qwen3_into_diffar, load_v12_adapter_into_diffar",
        "load_hf_qwen3_into_diffar(model, hf_dir)",
        "load_v12_adapter_into_diffar(model, adapter_dir, args=args)  # strict config + RoPE guard",
        "```",
        "",
        f"`adapter_model.safetensors` sha256: `{weights_sha256}`",
        "",
    ]
    return "\n".join(lines)


def export_v12_adapter(
    src: str | Path,
    out: str | Path,
    *,
    base_model: str | None = None,
    write_model_card: bool = False,
) -> dict:
    iter_dir = _resolve_iter_dir(Path(src))
    reader = FileSystemReader(str(iter_dir))
    md = reader.read_metadata()
    adapter_keys = sorted(
        k
        for k, v in md.state_dict_metadata.items()
        if isinstance(v, TensorStorageMetadata) and is_v12_adapter_key(k)
    )
    if not adapter_keys:
        raise RuntimeError(f"No v1.2 adapter keys found in {iter_dir}")

    state_dict: dict[str, torch.Tensor] = {}
    _load_state_dict(
        state_dict,
        storage_reader=reader,
        planner=_SubsetPlanner(adapter_keys),
        no_dist=True,
    )
    missing = set(adapter_keys) - set(state_dict.keys())
    if missing:
        raise RuntimeError(f"Failed to load adapter keys from {iter_dir}: {sorted(missing)}")

    def _expand_key_and_tensor(k: str, t: torch.Tensor) -> list[tuple[str, torch.Tensor]]:
        for prefix in ("encoder.layers.", "decoder.layers."):
            if k.startswith(prefix):
                rest = k[len(prefix):]
                first_tok = rest.split(".", 1)[0]
                if not first_tok.isdigit():
                    return [
                        (f"{prefix}{idx}.{rest}", t[idx].detach().cpu().contiguous())
                        for idx in range(t.shape[0])
                    ]
        return [(k, t.detach().cpu().contiguous())]

    ordered = OrderedDict()
    total_bytes = 0
    total_params = 0
    for key in adapter_keys:
        raw_tensor = state_dict[key]
        if not torch.isfinite(raw_tensor).all():
            raise RuntimeError(f"Non-finite values in adapter tensor {key}")
        for out_key, tensor in _expand_key_and_tensor(key, raw_tensor):
            ordered[out_key] = tensor
            total_bytes += tensor.numel() * tensor.element_size()
            total_params += tensor.numel()

    common_meta: dict = {}
    common_path = iter_dir / "common.pt"
    iteration = None
    if common_path.is_file():
        common = torch.load(common_path, map_location="cpu", weights_only=False)
        iteration = common.get("iteration")
        args_ns = common.get("args")
        if args_ns is not None:
            for attr in _CAPTURED_ARGS:
                if hasattr(args_ns, attr):
                    common_meta[attr] = getattr(args_ns, attr)

    base_model_id = _sanitize_base_model_id(base_model or common_meta.get("diffar_init_from_hf"))
    config = _build_config(
        common_meta,
        iteration=iteration,
        base_model_id=base_model_id,
        tensor_count=len(ordered),
        total_params=total_params,
        total_bytes=total_bytes,
    )
    config_text = json.dumps(config, indent=2) + "\n"
    _assert_no_local_paths(config_text, "adapter_config.json")

    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_path = out_dir / "adapter_model.safetensors"
    save_file(ordered, str(weights_path), metadata={"format": "pt"})
    config_path = out_dir / "adapter_config.json"
    config_path.write_text(config_text, encoding="utf-8")

    info = {
        "weights_path": str(weights_path),
        "config_path": str(config_path),
        "tensor_count": len(ordered),
        "total_params": int(total_params),
        "total_bytes": int(total_bytes),
    }
    if write_model_card:
        weights_sha = _sha256(weights_path)
        card = _model_card(config, weights_sha)
        _assert_no_local_paths(card, "README.md")
        readme_path = out_dir / "README.md"
        readme_path.write_text(card, encoding="utf-8")
        sums = [f"{_sha256(p)}  {p.name}" for p in (weights_path, config_path, readme_path)]
        sums_path = out_dir / "SHA256SUMS"
        sums_path.write_text("\n".join(sums) + "\n", encoding="utf-8")
        info.update({"readme_path": str(readme_path), "sha256sums_path": str(sums_path), "weights_sha256": weights_sha})
    return info


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", required=True, help="torch_dist checkpoint dir or iter_XXXXXXX dir")
    p.add_argument("--out", required=True, help="Output directory for adapter_model.safetensors + adapter_config.json")
    p.add_argument(
        "--base-model",
        default=None,
        help="Public base model id (e.g. Qwen/Qwen3-4B). Defaults to the sanitized basename of the training --diffar-init-from-hf.",
    )
    p.add_argument(
        "--write-model-card",
        action="store_true",
        help="Also write a sanitized README.md and SHA256SUMS next to the adapter.",
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    info = export_v12_adapter(args.src, args.out, base_model=args.base_model, write_model_card=args.write_model_card)
    print(
        f"[export_v12_adapter] wrote {info['tensor_count']} tensors "
        f"({info['total_params']:,} params, {info['total_bytes'] / (1024**2):.2f} MiB) -> {info['weights_path']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
