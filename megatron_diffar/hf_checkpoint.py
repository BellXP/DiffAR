"""Load DiffAR checkpoints exported as safetensors (`tools/export_safetensors.py`).

The exported directory keeps the Megatron `torch_dist` layout (`iter_XXXXXXXX/`,
`latest_checkpointed_iteration.txt`) but stores tensors as raw Megatron-fqn safetensors shards and
records the backend in `metadata.json`:

    {"sharded_backend": "safetensors_dist", "sharded_backend_version": 1, ...}

`install()` registers a `LOAD_SHARDED` strategy for that backend in Megatron-Core's strategy
registry (no change to `third_party/`), so `--ckpt-format torch_dist --auto-detect-ckpt-format`
keeps working and all MCore resharding of `TorchDistLoadShardedStrategy` is reused. It also makes
the common (non-tensor) state loadable from `diffar_metadata.json` when `common.pt` is absent
(Hub directories are pickle-free). `--no-load-optim --no-load-rng` are mandatory with such a
directory. `import megatron_diffar` activates both.
"""

from __future__ import annotations

import io
import json
import struct
import types
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union, cast

import torch
from torch.distributed._shard.sharded_tensor import ShardedTensor as TorchShardedTensor
from torch.distributed.checkpoint import FileSystemReader, load_state_dict
from torch.distributed.checkpoint.planner import LoadItemType
from torch.distributed.checkpoint.filesystem import _StorageInfo, narrow_tensor_by_index
from torch.distributed.checkpoint.metadata import (
    BytesStorageMetadata,
    ChunkStorageMetadata,
    Metadata,
    MetadataIndex,
    StorageMeta,
    TensorProperties,
    TensorStorageMetadata,
)
from torch.distributed.checkpoint.planner import LoadPlan, LoadPlanner, ReadItem
from torch.futures import Future

from megatron.core.dist_checkpointing.mapping import ShardedObject, ShardedTensor, ShardedStateDict, StateDict
from megatron.core.dist_checkpointing.strategies.common import TorchCommonLoadStrategy
from megatron.core.dist_checkpointing.strategies.base import (
    StrategyAction,
    get_default_strategy,
    register_default_strategy,
)
from megatron.core.dist_checkpointing.strategies.torch import (
    MCoreLoadPlanner,
    TorchDistLoadShardedStrategy,
    _replace_sharded_keys_with_state_dict_keys,
    _replace_state_dict_keys_with_sharded_keys,
    _restore_dict_types,
    _unwrap_pyt_sharded_tensor,
    mcore_to_pyt_state_dict,
    nested_values,
)

SHARDED_BACKEND = "safetensors_dist"
FORMAT_VERSION = 1  # version of the sharded-load strategy (Megatron registry)
SIDECAR_FORMAT_VERSION = 2  # sidecar format of diffar_metadata.json: arg keys use the current names
DIFFAR_FORMAT = "diffar-safetensors"
METADATA_FNAME = "metadata.json"
DIFFAR_METADATA_FNAME = "diffar_metadata.json"
COMMON_FNAME = "common.pt"
INDEX_FNAME = "model.safetensors.index.json"
COMMON_PASSTHROUGH_KEYS = ("checkpoint_version", "num_floating_point_operations_so_far", "content_metadata")

_ST_DTYPE = {
    "BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "F64": torch.float64,
    "I8": torch.int8, "U8": torch.uint8, "I16": torch.int16, "I32": torch.int32, "I64": torch.int64,
    "BOOL": torch.bool,
}


def _read_header(path: Path):
    """(data_start, header) of one safetensors file; `data_start` is the absolute byte offset of the data section."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n).decode("utf-8"))
    header.pop("__metadata__", None)
    return 8 + n, header


def load_sharded_object_keys(checkpoint_dir: Union[str, Path]) -> List[str]:
    """Keys of the non-tensor objects the export dropped (``*_extra_state``), from `diffar_metadata.json`."""
    path = Path(checkpoint_dir) / DIFFAR_METADATA_FNAME
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return list(meta.get("sharded_objects", []))


EMPTY_SHARDED_OBJECT_DATA = [torch.empty(0, dtype=torch.uint8)]
"""What the original checkpoints hold for every ``*_extra_state`` object: one empty uint8 tensor."""


def build_metadata(checkpoint_dir: Union[str, Path]) -> Metadata:
    """Build a torch-DCP `Metadata` from the safetensors shards of `checkpoint_dir`.

    Tensor entries come from the shard headers. The dropped non-tensor objects listed under
    `sharded_objects` in `diffar_metadata.json` are declared as `BytesStorageMetadata`, exactly as
    the original torch_dist metadata does, so Megatron's strict load sees every key the model asks for.

    Every tensor becomes one chunk covering the whole tensor. `_StorageInfo.offset` is the
    absolute byte offset of the tensor bytes in its shard: safetensors `data_offsets` are relative
    to the end of the file prefix (8-byte header length + header), which `_read_header` returns.
    `storage_data` is keyed by `MetadataIndex(fqn, chunk.offsets)`: the read items produced by
    `create_read_items_for_chunk_list` look the storage up with the checkpoint chunk offsets.
    """
    checkpoint_dir = Path(checkpoint_dir)
    with open(checkpoint_dir / INDEX_FNAME, "r", encoding="utf-8") as f:
        weight_map: Dict[str, str] = json.load(f)["weight_map"]

    data_starts: Dict[str, int] = {}
    headers: Dict[str, dict] = {}
    state_dict_metadata: Dict[str, Any] = {}
    storage_data: Dict[MetadataIndex, _StorageInfo] = {}
    for key in sorted(weight_map):
        shard = weight_map[key]
        if shard not in headers:
            data_starts[shard], headers[shard] = _read_header(checkpoint_dir / shard)
        entry = headers[shard].get(key)
        if entry is None:
            raise ValueError(f"{INDEX_FNAME}: key {key!r} not present in {shard}")
        dtype = _ST_DTYPE[entry["dtype"]]
        size = torch.Size(entry["shape"])
        nbytes = dtype.itemsize
        for d in size:
            nbytes *= d
        start, end = entry["data_offsets"]
        if end - start != nbytes:
            raise ValueError(f"{shard}: {key}: data_offsets span {end - start} bytes, tensor needs {nbytes}")
        chunk = ChunkStorageMetadata(offsets=torch.Size([0] * len(size)), sizes=size)
        state_dict_metadata[key] = TensorStorageMetadata(size=size, properties=TensorProperties(dtype=dtype), chunks=[chunk])
        storage_data[MetadataIndex(key, chunk.offsets, 0)] = _StorageInfo(shard, data_starts[shard] + start, nbytes)
    for key in load_sharded_object_keys(checkpoint_dir):
        state_dict_metadata[key] = BytesStorageMetadata()
    return Metadata(state_dict_metadata=state_dict_metadata, planner_data=None, storage_data=storage_data)


class SafetensorsReader(FileSystemReader):
    """A torch-DCP `StorageReader` over safetensors shards with the `FileSystemReader` interface.

    `read_metadata` builds the torch `Metadata` from the shard headers. `read_data` has to be
    replaced too: `FileSystemReader.read_data` `torch.load`s each byte range (the `.distcp`
    layout), while a safetensors data section is raw little-endian tensor bytes.
    """

    def __init__(self, path: Union[str, Path]):
        super().__init__(path)
        self._metadata: Optional[Metadata] = None

    def reset(self, checkpoint_id: Union[str, Path, None] = None) -> None:
        super().reset(checkpoint_id)
        self._metadata = None

    def read_metadata(self, *args: Any, **kwargs: Any) -> Metadata:
        if self._metadata is None:
            self._metadata = build_metadata(self.path)
        md = self._metadata
        if getattr(md, "storage_meta", None) is None:
            md.storage_meta = StorageMeta()
        md.storage_meta.load_id = self.load_id
        return md

    def read_data(self, plan: LoadPlan, planner: LoadPlanner) -> Future[None]:
        per_file: Dict[str, List[ReadItem]] = {}
        for read_item in plan.items:
            if read_item.type != LoadItemType.BYTE_IO:
                per_file.setdefault(self.storage_data[read_item.storage_index].relative_path, []).append(read_item)
        # Sharded objects (`*_extra_state`) have no bytes in the shards: their value in the original
        # checkpoints is one empty uint8 tensor (bf16 runs carry no fp8 scales). Torch's reader hands
        # BYTE_IO items to `planner.load_bytes` as a `torch.save`d stream, so rebuild exactly that.
        for req in plan.items:
            if req.type == LoadItemType.BYTE_IO:
                buffer = io.BytesIO()
                torch.save([torch.empty(0, dtype=torch.uint8)], buffer)
                buffer.seek(0)
                planner.load_bytes(req, buffer)
        for relative_path, reqs in per_file.items():
            path = self.fs.concat_path(self.path, relative_path)
            # Group slice requests that share the same stored tensor span so multi-expert
            # checkpoints read each full tensor once instead of once per expert slice.
            grouped_reqs: Dict[Tuple[int, int, str], List[ReadItem]] = {}
            for req in reqs:
                item_md = self.storage_data[req.storage_index]
                grouped_reqs.setdefault(
                    (item_md.offset, item_md.length, req.storage_index.fqn), []
                ).append(req)
            with self.fs.create_stream(path, "rb") as stream:
                for (offset, length, fqn), tensor_reqs in grouped_reqs.items():
                    tensor_md: TensorStorageMetadata = self._metadata.state_dict_metadata[fqn]
                    stream.seek(offset)
                    raw = stream.read(length)
                    if len(raw) != length:
                        raise IOError(f"short read at offset {offset}: {len(raw)} of {length} bytes")
                    base_tensor = torch.frombuffer(
                        bytearray(raw), dtype=tensor_md.properties.dtype
                    ).reshape(tensor_md.size)
                    for req in tensor_reqs:
                        slice_tensor = narrow_tensor_by_index(
                            base_tensor, req.storage_offsets, req.lengths
                        )
                        target_tensor = planner.resolve_tensor(req).detach()
                        if target_tensor.size() != slice_tensor.size():
                            raise AssertionError(
                                f"req {req.storage_index} mismatch sizes {target_tensor.size()} vs {slice_tensor.size()}"
                            )
                        target_tensor.copy_(slice_tensor)
                        planner.commit_tensor(req, target_tensor)
                    del base_tensor, raw
        fut: Future[None] = Future()
        fut.set_result(None)
        return fut



def is_safetensors_checkpoint(checkpoint_dir: Union[str, Path]) -> bool:
    """True when `metadata.json` names the safetensors backend."""
    path = Path(checkpoint_dir) / METADATA_FNAME
    if not path.exists():
        return False
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f).get("sharded_backend") == SHARDED_BACKEND
    except (ValueError, OSError):
        return False


class SafetensorsDistLoadShardedStrategy(TorchDistLoadShardedStrategy):
    """`TorchDistLoadShardedStrategy` with the `.distcp` reader swapped for `SafetensorsReader`."""

    def check_backend_compatibility(self, loaded_backend: str):
        if loaded_backend != SHARDED_BACKEND:
            raise ValueError(f"Expected {SHARDED_BACKEND} sharded backend but got {loaded_backend} instead")

    def load_tensors_metadata(self, checkpoint_dir: Path, metadata: Optional[Metadata] = None) -> ShardedStateDict:
        """Same as `TorchDistLoadShardedStrategy.load_tensors_metadata` (torch.py:835-851), reader swapped."""
        if metadata is None:
            metadata = SafetensorsReader(checkpoint_dir).read_metadata()
        sharded_metadata = {}
        for k, tp in metadata.state_dict_metadata.items():
            if not isinstance(tp, TensorStorageMetadata):
                continue  # load only tensors
            sharded_metadata[k] = ShardedTensor.from_rank_offsets(
                k, torch.empty(tp.size, **tp.properties.__dict__, device="meta")
            ).without_data()
        return sharded_metadata

    def load_sharded_metadata(self, checkpoint_dir: Path) -> ShardedStateDict:
        """Same as `TorchDistLoadShardedStrategy.load_sharded_metadata` (torch.py:853-866), reader swapped."""
        metadata = SafetensorsReader(checkpoint_dir).read_metadata()
        sharded_metadata = {}
        for metadata_key, storage_metadata in metadata.state_dict_metadata.items():
            if not isinstance(storage_metadata, BytesStorageMetadata):
                continue
            sh_obj = ShardedObject.empty_from_unique_key(metadata_key)
            sharded_metadata[sh_obj.unique_key] = sh_obj
        sharded_metadata.update(self.load_tensors_metadata(checkpoint_dir, metadata))
        return sharded_metadata

    def load(self, sharded_state_dict: ShardedStateDict, checkpoint_dir: Path) -> StateDict:
        """Translates MCore ShardedTensors to PyT ShardedTensors & loads from safetensors.

        Verbatim copy of `TorchDistLoadShardedStrategy.load`,
        `third_party/Megatron-LM/megatron/core/dist_checkpointing/strategies/torch.py:779-833`,
        with `_get_filesystem_reader(checkpoint_dir, cache_metadata=self.cache_metadata)` replaced
        by `SafetensorsReader(checkpoint_dir)` (the function is module-private). Re-diff against
        those lines on a vendored Megatron bump.
        """
        flexible_shape_sharded_tensors = [
            sh_ten
            for sh_ten in nested_values(sharded_state_dict)
            if isinstance(sh_ten, ShardedTensor) and not sh_ten.allow_shape_mismatch
        ]
        allow_shape_mismatch_sharded_tensors = {
            sh_ten.key: sh_ten
            for sh_ten in nested_values(sharded_state_dict)
            if isinstance(sh_ten, ShardedTensor) and sh_ten.allow_shape_mismatch
        }

        orig_sharded_state_dict = sharded_state_dict
        # MCore state dict to PyT Distributed compatible
        (sharded_state_dict, flat_mapping, rename_mapping) = (
            _replace_state_dict_keys_with_sharded_keys(sharded_state_dict)
        )
        pyt_state_dict = mcore_to_pyt_state_dict(sharded_state_dict, True)
        # Load safetensors shards through the torch-DCP reader interface
        fsr = SafetensorsReader(checkpoint_dir)
        load_state_dict(
            pyt_state_dict,
            fsr,
            planner=MCoreLoadPlanner(
                shapes_validation_sharded_tensors=flexible_shape_sharded_tensors,
                allow_shape_mismatch_sharded_tensors=allow_shape_mismatch_sharded_tensors,
                flatten_state_dict=False,
                flatten_sharded_tensors=False,
            ),
        )

        pyt_state_dict = cast(
            Dict[str, Union[TorchShardedTensor, List[io.BytesIO]]], pyt_state_dict
        )
        # Unwrap ShardedTensors and return to original state dict
        mcore_state_dict = {k: _unwrap_pyt_sharded_tensor(v) for k, v in pyt_state_dict.items()}
        mcore_state_dict = _replace_sharded_keys_with_state_dict_keys(
            mcore_state_dict, flat_mapping, rename_mapping  # type: ignore[arg-type]
        )
        _restore_dict_types(mcore_state_dict, orig_sharded_state_dict)
        return mcore_state_dict


def load_diffar_common_state_dict(checkpoint_dir: Union[str, Path]) -> Optional[StateDict]:
    """Common state rebuilt from `diffar_metadata.json`; None when `checkpoint_dir` is not an export."""
    meta_path = Path(checkpoint_dir) / DIFFAR_METADATA_FNAME
    if not meta_path.exists():
        return None
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    if meta.get("format") != DIFFAR_FORMAT:
        return None
    version = meta.get("format_version")
    if version != SIDECAR_FORMAT_VERSION:
        if isinstance(version, int) and version < SIDECAR_FORMAT_VERSION:
            raise ValueError(
                f"checkpoint metadata predates the DiffAR rename (format_version {version}); "
                "re-download the checkpoint"
            )
        raise ValueError(f"unsupported checkpoint metadata format_version {version!r} in {meta_path}")
    common = meta.get("common", {})
    state: StateDict = {
        "iteration": int(meta.get("iteration", common.get("iteration"))),
        "args": types.SimpleNamespace(**meta.get("args", {})),
        "optimizer": None,
        "opt_param_scheduler": None,
    }
    for key in COMMON_PASSTHROUGH_KEYS:
        if key in common:
            state[key] = common[key]
    return state


class DiffarCommonLoadStrategy(TorchCommonLoadStrategy):
    """Common load strategy that also serves exports: no ``common.pt``, state from ``diffar_metadata.json``.

    ``megatron.training.checkpointing.load_checkpoint`` reaches the common state through
    ``dist_checkpointing.load`` -> ``CommonLoadStrategy.load_common`` (strategies/common.py),
    not through ``serialization.load_common_state_dict``, so the fallback must live here.
    Sharded objects other than the common state are not exported: the ``*_extra_state`` objects
    listed under ``sharded_objects`` in `diffar_metadata.json` get the value the original
    checkpoints hold (`EMPTY_SHARDED_OBJECT_DATA`), any other object gets ``None``, so the caller
    must pass ``--no-load-rng``.
    """

    def load_common(self, checkpoint_dir: Union[str, Path]) -> StateDict:
        if not (Path(checkpoint_dir) / COMMON_FNAME).exists():
            state = load_diffar_common_state_dict(checkpoint_dir)
            if state is not None:
                return state
        return super().load_common(checkpoint_dir)

    def load_sharded_objects(self, sharded_objects_state_dict: ShardedStateDict, checkpoint_dir: Union[str, Path]):
        if (Path(checkpoint_dir) / DIFFAR_METADATA_FNAME).exists() and not (
            Path(checkpoint_dir) / COMMON_FNAME
        ).exists():
            exported = set(load_sharded_object_keys(checkpoint_dir))
            for sh_obj in sharded_objects_state_dict.values():
                sh_obj.data = list(EMPTY_SHARDED_OBJECT_DATA) if sh_obj.unique_key in exported else None
            return
        return super().load_sharded_objects(sharded_objects_state_dict, checkpoint_dir)


def is_installed() -> bool:
    try:
        sharded_ok = isinstance(
            get_default_strategy(StrategyAction.LOAD_SHARDED, SHARDED_BACKEND, FORMAT_VERSION),
            SafetensorsDistLoadShardedStrategy,
        )
        common_ok = isinstance(get_default_strategy(StrategyAction.LOAD_COMMON, "torch", 1), DiffarCommonLoadStrategy)
        return sharded_ok and common_ok
    except Exception:
        return False


def install() -> None:
    """Register the safetensors backend and the common-state fallback (idempotent)."""
    try:
        if not isinstance(
            get_default_strategy(StrategyAction.LOAD_SHARDED, SHARDED_BACKEND, FORMAT_VERSION),
            SafetensorsDistLoadShardedStrategy,
        ):
            raise LookupError
    except Exception:
        register_default_strategy(
            StrategyAction.LOAD_SHARDED, SHARDED_BACKEND, FORMAT_VERSION, SafetensorsDistLoadShardedStrategy()
        )
    # The common backend "torch" is the stock one for torch_dist; the subclass defers to it whenever
    # `common.pt` exists, so torch_dist loads are unchanged.
    try:
        if not isinstance(get_default_strategy(StrategyAction.LOAD_COMMON, "torch", 1), DiffarCommonLoadStrategy):
            raise LookupError
    except Exception:
        register_default_strategy(StrategyAction.LOAD_COMMON, "torch", 1, DiffarCommonLoadStrategy())
