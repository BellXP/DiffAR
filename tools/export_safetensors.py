#!/usr/bin/env python
"""Export a Megatron `torch_dist` checkpoint to HF-style safetensors (CPU only, no torchrun).

Example:
    python tools/export_safetensors.py --src <run>/checkpoints/iter_0047684 --out <hf>/1B-gpt \
        --name 1B-gpt --tokens 100B --max-shard-gb 5

Output layout (stock-loadable with `megatron_diffar` imported):
    <out>/latest_checkpointed_iteration.txt
    <out>/<iter_dir>/model-0000N-of-0000M.safetensors, model.safetensors.index.json,
                      metadata.json, diffar_metadata.json, README.md

Tensor keys are the raw Megatron fully qualified names; `optimizer.*`, `rng_state*`,
`per_bucket_numel*` and `*_extra_state` entries are dropped. Re-running the export on the same
checkpoint produces byte-identical shards (sorted keys, fixed shard limit).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Set, Tuple

import torch
from safetensors.torch import save_file
from torch.distributed.checkpoint import FileSystemReader
from torch.distributed.checkpoint.format_utils import _EmptyStateDictLoadPlanner
from torch.distributed.checkpoint.metadata import BytesStorageMetadata, TensorStorageMetadata
from torch.distributed.checkpoint.state_dict_loader import _load_state_dict

SIDECAR_FORMAT_VERSION = 2  # sidecar format of diffar_metadata.json (arg keys use the current names)
DROPPED_PREFIXES = ("optimizer", "rng_state", "per_bucket_numel")
DROPPED_SUBSTRINGS = ("_extra_state",)
SHARD_PATTERN = "model-{:05d}-of-{:05d}.safetensors"
MAX_BATCH_BYTES = 4 << 30  # ~4 GB per _load_state_dict call
DTYPE_NAMES = {torch.bfloat16: "bf16", torch.float16: "fp16", torch.float32: "fp32",
               torch.float64: "fp64", torch.int8: "int8", torch.uint8: "uint8",
               torch.int32: "int32", torch.int64: "int64", torch.bool: "bool"}
ARGS_DROP_SUFFIXES = ("_path", "save", "load")


class SubsetPlanner(_EmptyStateDictLoadPlanner):
    """Loads exactly the listed tensor keys from a torch_dist checkpoint (no_dist=True).

    The stock `_EmptyStateDictLoadPlanner(keys=...)` cannot be used: Megatron writes
    `metadata.planner_data = None` and `DefaultLoadPlanner._should_include_key` indexes it.
    """

    def __init__(self, keys: Iterable[str]):
        super().__init__()
        self.keys: Set[str] = set(keys)

    def _should_include_key(self, key: str, metadata) -> bool:  # noqa: D401
        return key in self.keys


def is_model_key(key: str) -> bool:
    return not key.startswith(DROPPED_PREFIXES) and not any(s in key for s in DROPPED_SUBSTRINGS)


def sharded_object_keys(md) -> List[str]:
    """Non-tensor objects of the checkpoint that are not optimizer/RNG bookkeeping (`*_extra_state`).

    They are not written to the shards; their keys are listed in `diffar_metadata.json` so the
    loader can declare them (Megatron's strict load compares key sets) and reconstruct the empty
    value the original checkpoints hold.
    """
    return sorted(k for k, v in md.state_dict_metadata.items()
                  if isinstance(v, BytesStorageMetadata) and not k.startswith(DROPPED_PREFIXES))


MANDATORY_LOAD_FLAGS = ["--no-load-optim", "--no-load-rng"]


def model_tensor_keys(md) -> List[str]:
    return sorted(k for k, v in md.state_dict_metadata.items()
                  if isinstance(v, TensorStorageMetadata) and is_model_key(k))


def storage_index(md, key: str) -> Tuple[str, int, int]:
    """(relative_path, offset, length) of the on-disk storage backing `key`."""
    for idx, info in md.storage_data.items():
        if idx.fqn == key:
            return (info.relative_path, info.offset, info.length)
    raise KeyError(f"no storage entry for tensor key {key!r}")


def top_level_group(key: str) -> str:
    parts = key.split(".")
    if len(parts) > 2 and parts[1] == "layers":
        return ".".join(parts[:3])
    return parts[0]


def load_subset(src: Path, keys: Sequence[str]) -> Dict[str, torch.Tensor]:
    sd: Dict[str, torch.Tensor] = {}
    _load_state_dict(sd, storage_reader=FileSystemReader(str(src)), planner=SubsetPlanner(keys), no_dist=True)
    return sd


def load_model_tensors(src: Path, md, keys: Sequence[str]) -> "OrderedDict[str, torch.Tensor]":
    """Load all `keys` batched by top-level group; tensors sharing storage get independent copies."""
    sizes = {k: md.state_dict_metadata[k].size.numel() * torch.empty((), dtype=md.state_dict_metadata[k].properties.dtype).element_size()
             for k in keys}
    seen: Dict[Tuple[str, int, int], str] = {}
    duplicate: Set[str] = set()
    for k in keys:
        s = storage_index(md, k)
        if s in seen:
            duplicate.update((k, seen[s]))
        else:
            seen[s] = k

    group_bytes: Dict[str, int] = {}
    for k in keys:
        group_bytes[top_level_group(k)] = group_bytes.get(top_level_group(k), 0) + sizes[k]
    batches: List[List[str]] = []
    current: List[str] = []
    current_bytes = 0
    group = None
    for k in keys:  # keys are sorted -> groups are contiguous
        g = top_level_group(k)
        if current and (g != group or current_bytes + group_bytes[g] > MAX_BATCH_BYTES):
            batches.append(current)
            current, current_bytes = [], 0
        group = g
        current.append(k)
        current_bytes += sizes[k]
    if current:
        batches.append(current)

    out: "OrderedDict[str, torch.Tensor]" = OrderedDict()
    for batch in batches:
        part = load_subset(src, batch)
        missing = [k for k in batch if k not in part]
        if missing:
            raise RuntimeError(f"keys requested but not returned by the loader: {missing}")
        for k in batch:
            t = part[k]
            if k in duplicate or not t.is_contiguous():
                t = t.contiguous().clone()
            out[k] = t.contiguous()
    return out


def tensor_sha256(t: torch.Tensor) -> str:
    return hashlib.sha256(t.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def tensor_record(t: torch.Tensor) -> dict:
    return {"dtype": DTYPE_NAMES.get(t.dtype, str(t.dtype)), "shape": list(t.shape), "sha256": tensor_sha256(t)}


def jsonable(value):
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    return str(value)


def exportable_args(args_ns) -> "OrderedDict[str, object]":
    out: "OrderedDict[str, object]" = OrderedDict()
    for k, v in sorted(vars(args_ns).items()):
        if k == "save" or k == "load" or k.endswith(ARGS_DROP_SUFFIXES):
            continue
        out[k] = jsonable(v)
    return out


def shard_name(i: int, n: int) -> str:
    return SHARD_PATTERN.format(i + 1, n)


def plan_shards(keys: Sequence[str], sizes: Dict[str, int], max_bytes: int) -> List[List[str]]:
    shards: List[List[str]] = [[]]
    used = 0
    for k in keys:
        if used and used + sizes[k] > max_bytes:
            shards.append([])
            used = 0
        shards[-1].append(k)
        used += sizes[k]
    return shards


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def derive_source(src: Path) -> str:
    src = Path(src).resolve()
    if src.parent.name == "checkpoints":
        return f"{src.parent.parent.name}/checkpoints/{src.name}"
    return src.name


def load_common(src: Path) -> dict:
    path = src / "common.pt"
    if not path.exists():
        raise FileNotFoundError(f"{path} is required (iteration and args come from common.pt)")
    return torch.load(str(path), map_location="cpu", weights_only=False)


def iter_dir_name(iteration: int) -> str:
    return f"iter_{iteration:07d}"


README_TEMPLATE = """# DiffAR checkpoint: {name}

| | |
|---|---|
| Model | `{name}` |
| Iteration | {iteration} |
| Tokens | {tokens} |
| Source run | `{source}` |
| Shards | {n_shards} (`model-*.safetensors`, {total_gb:.2f} GB) |

Weights are stored with **Megatron fully qualified names** (not HF `transformers` names) in
safetensors format; load them with the Megatron entry points of the DiffAR repository
(`torchrun -m megatron_diffar.generate`, `torchrun -m megatron_diffar.lm_eval_adapter`), which
register the `safetensors_dist` checkpoint backend (`megatron_diffar/hf_checkpoint.py`). `optimizer.*` and RNG
states are not included; the `*_extra_state` objects (empty in these checkpoints, no fp8 scales)
are listed in `diffar_metadata.json` and reconstructed as empty by the loader.

```bash
{env_lines}--load <repo>/{name} --ckpt-format torch_dist --auto-detect-ckpt-format \\
  {load_flags}
```

`--no-load-optim --no-load-rng` are mandatory; the remaining flags are the model flags copied
from the training launcher. Environment variables are for the repository launchers.

Resume training (not released weights' intended use): add `--finetune` to the flags above.
"""

def load_flags_text(flags: Sequence[str]) -> str:
    if not flags:
        return "(pass the flags of the training launcher of the run)"
    return "\\\n  ".join(f if f.startswith("--") else f"--{f}" for f in flags)


def env_lines_text(env: Dict[str, str]) -> str:
    return "".join(f"{k}={v} " for k, v in env.items())


def write_readme(path: Path, *, name: str, iteration: int, tokens: str, source: str, n_shards: int,
                 total_bytes: int, load_flags: Sequence[str], env: Dict[str, str], shard_hashes: Dict[str, str],
                 repo: str) -> None:
    text = README_TEMPLATE.format(name=name, iteration=iteration, tokens=tokens, source=source, n_shards=n_shards,
                                  total_gb=total_bytes / 1e9, load_flags=load_flags_text(load_flags),
                                  env_lines=env_lines_text(env), repo=repo)
    lines = [text.rstrip(), "", "## sha256", "", "| File | sha256 |", "|---|---|"]
    lines += [f"| `{f}` | `{h}` |" for f, h in shard_hashes.items()]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export(args: argparse.Namespace) -> int:
    src = Path(args.src)
    reader = FileSystemReader(str(src))
    md = reader.read_metadata()
    keys = model_tensor_keys(md)
    dtypes = sorted({DTYPE_NAMES.get(md.state_dict_metadata[k].properties.dtype, str(md.state_dict_metadata[k].properties.dtype)) for k in keys})
    total_bytes = sum(md.state_dict_metadata[k].size.numel() * torch.empty((), dtype=md.state_dict_metadata[k].properties.dtype).element_size() for k in keys)
    print(f"[export] {src}: {len(keys)} model tensor keys, dtypes {dtypes}, {total_bytes / 1e9:.3f} GB")

    if args.limit_keys:
        wanted = [k for k in args.limit_keys.split(",") if k]
        unknown = [k for k in wanted if k not in md.state_dict_metadata]
        if unknown:
            raise SystemExit(f"--limit-keys: not in checkpoint: {unknown}")
        tensors = load_model_tensors(src, md, wanted)
        print(json.dumps({k: tensor_record(tensors[k]) for k in wanted}, indent=2))
        return 0

    common = load_common(src)
    exported_args = exportable_args(common["args"])
    stale = sorted(k for k in exported_args if k.startswith("e2d2_"))
    if stale:
        raise SystemExit(f"source checkpoint predates the DiffAR rename (common.pt args {stale[:4]}...); re-export is not supported")
    iteration = int(common["iteration"])
    meta_common = {
        "iteration": iteration,
        "checkpoint_version": jsonable(common.get("checkpoint_version")),
        "num_floating_point_operations_so_far": jsonable(common.get("num_floating_point_operations_so_far")),
        "content_metadata": jsonable(common.get("content_metadata")),
    }
    diffar_meta = OrderedDict([
        ("format", "diffar-safetensors"),
        ("format_version", SIDECAR_FORMAT_VERSION),
        ("model", args.name),
        ("iteration", iteration),
        ("source", args.source or derive_source(src)),
        ("args", exported_args),
        ("common", meta_common),
        ("load_flags", MANDATORY_LOAD_FLAGS + [f for f in (args.load_flags or []) if f not in MANDATORY_LOAD_FLAGS]),
        ("env", OrderedDict(e.split("=", 1) for e in (args.env or []))),
        ("sharded_objects", sharded_object_keys(md)),
        ("paper_table", json.loads(Path(args.table).read_text()) if args.table else None),
    ])

    if args.dry_run:
        print(json.dumps({"n_keys": len(keys), "dtypes": dtypes, "total_bytes": total_bytes,
                          "iteration": iteration, "n_args": len(diffar_meta["args"]),
                          "n_sharded_objects": len(diffar_meta["sharded_objects"])}))
        return 0

    tensors = load_model_tensors(src, md, keys)
    loaded = set(tensors)
    if loaded != set(keys):
        raise RuntimeError(f"completeness check failed: missing {sorted(set(keys) - loaded)}, extra {sorted(loaded - set(keys))}")
    records: "OrderedDict[str, dict]" = OrderedDict()
    for k in keys:
        t, m = tensors[k], md.state_dict_metadata[k]
        if t.dtype != m.properties.dtype:
            raise RuntimeError(f"{k}: dtype {t.dtype} != metadata {m.properties.dtype}")
        if tuple(t.shape) != tuple(m.size):
            raise RuntimeError(f"{k}: shape {tuple(t.shape)} != metadata {tuple(m.size)}")
        if not torch.isfinite(t).all():
            raise RuntimeError(f"{k}: non-finite values")
        records[k] = tensor_record(t)
    diffar_meta["tensors"] = records
    diffar_meta["n_keys"] = len(keys)
    diffar_meta["total_bytes"] = total_bytes

    out = Path(args.out)
    iter_dir = out / iter_dir_name(iteration)
    iter_dir.mkdir(parents=True, exist_ok=True)
    for stale in iter_dir.glob("*.safetensors"):
        stale.unlink()
    sizes = {k: tensors[k].numel() * tensors[k].element_size() for k in keys}
    shards = plan_shards(keys, sizes, int(args.max_shard_gb * 1e9))
    n = len(shards)
    weight_map: "OrderedDict[str, str]" = OrderedDict()
    shard_hashes: "OrderedDict[str, str]" = OrderedDict()
    for i, shard in enumerate(shards):
        fname = shard_name(i, n)
        path = iter_dir / fname
        save_file(OrderedDict((k, tensors[k]) for k in shard), str(path), metadata={"format": "pt"})
        weight_map.update((k, fname) for k in shard)
        shard_hashes[fname] = file_sha256(path)
        print(f"[export] wrote {path} ({path.stat().st_size / 1e9:.3f} GB, {len(shard)} tensors)")
    index = {"metadata": {"total_size": total_bytes}, "weight_map": weight_map}
    (iter_dir / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")
    (iter_dir / "metadata.json").write_text(json.dumps({
        "sharded_backend": "safetensors_dist", "sharded_backend_version": 1,
        "common_backend": "torch", "common_backend_version": 1}) + "\n")
    (iter_dir / "diffar_metadata.json").write_text(json.dumps(diffar_meta, indent=2) + "\n")
    write_readme(iter_dir / "README.md", name=args.name, iteration=iteration, tokens=args.tokens,
                 source=diffar_meta["source"], n_shards=n, total_bytes=total_bytes,
                 load_flags=diffar_meta["load_flags"], env=diffar_meta["env"], shard_hashes=shard_hashes, repo="<repo>")
    (out / "latest_checkpointed_iteration.txt").write_text(f"{iteration}\n")
    print(f"[export] done: {n} shard(s), {len(keys)} tensors, {total_bytes / 1e9:.3f} GB -> {iter_dir}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", required=True, help="torch_dist iteration directory (containing .metadata, *.distcp, common.pt)")
    p.add_argument("--out", required=True, help="output checkpoint directory (receives latest_checkpointed_iteration.txt and iter_*/)")
    p.add_argument("--name", required=True, help="checkpoint name, e.g. 1B-gpt")
    p.add_argument("--max-shard-gb", type=float, default=5.0)
    p.add_argument("--tokens", default="n/a", help="training tokens of the checkpoint (README only)")
    p.add_argument("--source", default=None, help="source run path recorded in diffar_metadata.json (default: derived from --src)")
    p.add_argument("--table", default=None, help="JSON file with the paper-table row of this checkpoint")
    p.add_argument("--load-flags", action="append", default=None,
                   help="one model flag copied from the training launcher (repeatable; stored and shown in the README; "
                        "--no-load-optim --no-load-rng are always included)")
    p.add_argument("--env", action="append", default=None, metavar="KEY=VALUE",
                   help="environment variable the repository launchers need for this checkpoint (repeatable; "
                        "stored in diffar_metadata.json and shown in the README)")
    p.add_argument("--dry-run", action="store_true", help="read metadata and common.pt only, print the summary")
    p.add_argument("--limit-keys", default=None, help="comma-separated keys: load and print them (sha256/shape/dtype), write nothing")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    return export(build_parser().parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
