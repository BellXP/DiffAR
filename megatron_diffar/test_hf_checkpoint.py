"""CPU tests for the safetensors checkpoint backend (`hf_checkpoint.py`) and the exporter
(`tools/export_safetensors.py`).

Run:
    PYTHONPATH=$PWD/third_party/Megatron-LM:$PWD python megatron_diffar/test_hf_checkpoint.py
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
import shutil
import types
import sys
import tempfile
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch.distributed.checkpoint import FileSystemReader, FileSystemWriter, save
from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner
from torch.distributed.checkpoint.state_dict_loader import _load_state_dict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import megatron_diffar  # noqa: E402  (installs the backend)
from megatron.core import dist_checkpointing  # noqa: E402
from megatron.core.dist_checkpointing.strategies.base import StrategyAction, get_default_strategy  # noqa: E402
from megatron.core.dist_checkpointing.strategies.torch import TorchDistLoadShardedStrategy  # noqa: E402
from megatron_diffar import hf_checkpoint  # noqa: E402
from megatron.core.dist_checkpointing.mapping import ShardedTensor  # noqa: E402
from megatron.core.dist_checkpointing.strategies.torch import nested_values  # noqa: E402
from megatron_diffar.hf_checkpoint import SHARDED_BACKEND, SafetensorsDistLoadShardedStrategy, SafetensorsReader  # noqa: E402


def _load_exporter():
    spec = importlib.util.spec_from_file_location("export_safetensors", PROJECT_ROOT / "tools" / "export_safetensors.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_index_and_metadata(out: Path, tensors: dict, shard: str) -> None:
    total = sum(t.numel() * t.element_size() for t in tensors.values())
    (out / hf_checkpoint.INDEX_FNAME).write_text(json.dumps({"metadata": {"total_size": total}, "weight_map": {k: shard for k in tensors}}))
    (out / hf_checkpoint.METADATA_FNAME).write_text(json.dumps({"sharded_backend": SHARDED_BACKEND, "sharded_backend_version": 1,
                                                                 "common_backend": "torch", "common_backend_version": 1}))


def test_reader_round_trip(tmp_path: Path) -> None:
    tmp = tmp_path
    """SafetensorsReader.read_metadata + DefaultLoadPlanner + _EmptyStateDictLoadPlanner -> identical tensors."""
    torch.manual_seed(0)
    out = tmp / "fake"
    out.mkdir()
    shared = torch.randn(5, 3, dtype=torch.bfloat16)
    tensors = {
        "decoder.layers.self_attention.linear_qkv.weight": torch.randn(19, 6144, 2048 // 512, dtype=torch.bfloat16),  # layer dim
        "decoder.layers.mlp.router.expert_bias": torch.randn(64, dtype=torch.float32),  # fp32
        "embedding.word_embeddings.weight": shared.clone(),
        "output_layer.weight": shared.clone(),  # duplicate of the embedding bytes, separate storage
        "decoder.final_layernorm.weight": torch.ones(2048, dtype=torch.bfloat16),
    }
    shard = "model-00001-of-00001.safetensors"
    save_file(tensors, str(out / shard), metadata={"format": "pt"})
    _write_index_and_metadata(out, tensors, shard)

    reader = SafetensorsReader(out)
    md = reader.read_metadata()
    assert sorted(md.state_dict_metadata) == sorted(tensors), sorted(md.state_dict_metadata)
    for k, t in tensors.items():
        m = md.state_dict_metadata[k]
        assert tuple(m.size) == tuple(t.shape) and m.properties.dtype == t.dtype, k
        assert len(m.chunks) == 1 and tuple(m.chunks[0].offsets) == (0,) * t.dim(), k
    assert reader.read_metadata() is md, "metadata must be cached per reader"

    keys = sorted(tensors)
    sd = {k: torch.empty_like(tensors[k]) for k in keys}
    _load_state_dict(sd, storage_reader=SafetensorsReader(out), planner=DefaultLoadPlanner(), no_dist=True)
    for k in keys:
        assert torch.equal(sd[k], tensors[k]) and sd[k].dtype == tensors[k].dtype, k
    assert sd["output_layer.weight"].data_ptr() != sd["embedding.word_embeddings.weight"].data_ptr()

    empty: dict = {}
    _load_state_dict(empty, storage_reader=SafetensorsReader(out), planner=_empty_planner(), no_dist=True)
    assert sorted(empty) == keys
    for k in keys:
        assert torch.equal(empty[k], tensors[k]), k

    # a multi-shard index round-trips as well
    multi = tmp / "multi"
    multi.mkdir()
    keys_a, keys_b = keys[:2], keys[2:]
    save_file({k: tensors[k] for k in keys_a}, str(multi / "model-00001-of-00002.safetensors"), metadata={"format": "pt"})
    save_file({k: tensors[k] for k in keys_b}, str(multi / "model-00002-of-00002.safetensors"), metadata={"format": "pt"})
    total = sum(t.numel() * t.element_size() for t in tensors.values())
    (multi / hf_checkpoint.INDEX_FNAME).write_text(json.dumps({
        "metadata": {"total_size": total},
        "weight_map": {**{k: "model-00001-of-00002.safetensors" for k in keys_a}, **{k: "model-00002-of-00002.safetensors" for k in keys_b}},
    }))
    sd2: dict = {}
    _load_state_dict(sd2, storage_reader=SafetensorsReader(multi), planner=_empty_planner(), no_dist=True)
    for k in keys:
        assert torch.equal(sd2[k], tensors[k]), k
    print("ok  reader round-trip (bf16 + fp32 + 3D layer-dim + duplicate keys, 1 and 2 shards)")


def _empty_planner():
    from torch.distributed.checkpoint.format_utils import _EmptyStateDictLoadPlanner

    return _EmptyStateDictLoadPlanner()


def test_registry() -> None:
    strategy = get_default_strategy(StrategyAction.LOAD_SHARDED, SHARDED_BACKEND, 1)
    assert isinstance(strategy, SafetensorsDistLoadShardedStrategy), type(strategy)
    assert isinstance(get_default_strategy(StrategyAction.LOAD_SHARDED, "torch_dist", 1), TorchDistLoadShardedStrategy)
    strategy.check_backend_compatibility(SHARDED_BACKEND)
    try:
        strategy.check_backend_compatibility("torch_dist")
    except ValueError:
        pass
    else:
        raise AssertionError("check_backend_compatibility accepted torch_dist")
    assert hf_checkpoint.is_installed()
    before = (get_default_strategy(StrategyAction.LOAD_SHARDED, SHARDED_BACKEND, 1), get_default_strategy(StrategyAction.LOAD_COMMON, "torch", 1))
    megatron_diffar._install_hf_checkpoint()
    after = (get_default_strategy(StrategyAction.LOAD_SHARDED, SHARDED_BACKEND, 1), get_default_strategy(StrategyAction.LOAD_COMMON, "torch", 1))
    assert before == after, "install() must be idempotent"
    assert hf_checkpoint.is_installed()
    print("ok  strategy registry (safetensors_dist registered, torch_dist unchanged, install idempotent)")


def test_common_state_wrapper(tmp_path: Path) -> None:
    tmp = tmp_path
    json_dir = tmp / "json"
    json_dir.mkdir()
    (json_dir / hf_checkpoint.DIFFAR_METADATA_FNAME).write_text(json.dumps({
        "format": "diffar-safetensors", "format_version": hf_checkpoint.SIDECAR_FORMAT_VERSION, "model": "t", "iteration": 47684,
        "args": {"tensor_model_parallel_size": 2, "padded_vocab_size": 32064},
        "common": {"iteration": 47684, "checkpoint_version": 3.0, "content_metadata": {"distrib_optim_sharding_type": "dp_reshardable"}},
    }))
    (json_dir / hf_checkpoint.METADATA_FNAME).write_text(json.dumps({  # as the exporter writes it
        "sharded_backend": SHARDED_BACKEND, "sharded_backend_version": 1, "common_backend": "torch", "common_backend_version": 1}))
    state = dist_checkpointing.load_common_state_dict(str(json_dir))
    assert state["iteration"] == 47684 and state["optimizer"] is None and state["opt_param_scheduler"] is None
    assert isinstance(state["args"], types.SimpleNamespace) and state["args"].tensor_model_parallel_size == 2
    assert state["checkpoint_version"] == 3.0 and state["content_metadata"] == {"distrib_optim_sharding_type": "dp_reshardable"}
    from megatron.core.dist_checkpointing import serialization
    assert serialization.load_common_state_dict(str(json_dir))["iteration"] == 47684, "serialization binding must be wrapped too"

    common_dir = tmp / "common"
    common_dir.mkdir()
    save({"w": torch.ones(2)}, storage_writer=FileSystemWriter(str(common_dir)), no_dist=True)
    (common_dir / hf_checkpoint.METADATA_FNAME).write_text(json.dumps({  # as Megatron writes it
        "sharded_backend": "torch_dist", "sharded_backend_version": 1, "common_backend": "torch", "common_backend_version": 1}))
    torch.save({"args": argparse.Namespace(tensor_model_parallel_size=1), "iteration": 3, "optimizer": {"x": 1},
                "opt_param_scheduler": {"y": 2}}, common_dir / "common.pt")
    (common_dir / hf_checkpoint.DIFFAR_METADATA_FNAME).write_text(json.dumps({"format": "diffar-safetensors", "iteration": 999, "args": {}}))
    orig = dist_checkpointing.load_common_state_dict(str(common_dir))
    assert orig["iteration"] == 3 and orig["optimizer"] == {"x": 1} and isinstance(orig["args"], argparse.Namespace)
    from megatron.core.dist_checkpointing import serialization
    from megatron.core.dist_checkpointing.strategies.common import TorchCommonLoadStrategy
    common_strategy = get_default_strategy(StrategyAction.LOAD_COMMON, "torch", 1)
    assert isinstance(common_strategy, hf_checkpoint.DiffarCommonLoadStrategy) and isinstance(common_strategy, TorchCommonLoadStrategy)
    assert common_strategy.load_common(str(json_dir))["iteration"] == 47684
    assert serialization.load_common_state_dict(str(json_dir))["args"].padded_vocab_size == 32064  # reaches the strategy
    print("ok  common state (JSON dir -> rebuilt dict via CommonLoadStrategy; common.pt dir -> original behaviour)")


def test_sidecar_format_version(tmp_path: Path) -> None:
    tmp = tmp_path
    """A pre-rename sidecar (format_version 1) carries old arg keys; the loader must refuse it with the
    re-download message instead of building a namespace without `diffar_*` keys."""
    old_dir = tmp / "old"
    old_dir.mkdir()
    sidecar = {
        "format": "diffar-safetensors", "format_version": 1, "model": "t", "iteration": 47684,
        "args": {"e2d2_decoder_conditioning": "ar_prefix_with_causal_clean_stream", "e2d2_diff_block_size": 128},
        "common": {"iteration": 47684, "checkpoint_version": 3.0},
    }
    (old_dir / hf_checkpoint.DIFFAR_METADATA_FNAME).write_text(json.dumps(sidecar))
    (old_dir / hf_checkpoint.METADATA_FNAME).write_text(json.dumps({
        "sharded_backend": SHARDED_BACKEND, "sharded_backend_version": 1, "common_backend": "torch", "common_backend_version": 1}))
    for loader in (hf_checkpoint.load_diffar_common_state_dict, dist_checkpointing.load_common_state_dict,
                   get_default_strategy(StrategyAction.LOAD_COMMON, "torch", 1).load_common):
        try:
            loader(str(old_dir))
        except ValueError as exc:
            assert "format_version 1" in str(exc) and "re-download the checkpoint" in str(exc), str(exc)
        else:
            raise AssertionError(f"{loader} accepted a format_version 1 sidecar")
    # the same sidecar at the current version loads, and an unknown future version is refused too
    sidecar["format_version"] = hf_checkpoint.SIDECAR_FORMAT_VERSION
    (old_dir / hf_checkpoint.DIFFAR_METADATA_FNAME).write_text(json.dumps(sidecar))
    assert hf_checkpoint.load_diffar_common_state_dict(str(old_dir))["iteration"] == 47684
    sidecar["format_version"] = hf_checkpoint.SIDECAR_FORMAT_VERSION + 1
    (old_dir / hf_checkpoint.DIFFAR_METADATA_FNAME).write_text(json.dumps(sidecar))
    try:
        hf_checkpoint.load_diffar_common_state_dict(str(old_dir))
    except ValueError as exc:
        assert "unsupported checkpoint metadata format_version" in str(exc), str(exc)
    else:
        raise AssertionError("an unknown format_version was accepted")
    print("ok  sidecar format_version (1 -> ValueError re-download; 2 -> loads; unknown -> ValueError)")


FIXTURE_EXTRA_STATE_KEY = "decoder.layers.self_attention._extra_state/shard_0_19"  # key/shard_<offset>_<shape>


def _write_torch_dist_fixture(src: Path) -> dict:
    torch.manual_seed(1)
    weights = {
        "embedding.word_embeddings.weight": torch.randn(320 // 16, 64, dtype=torch.bfloat16),
        "decoder.layers.self_attention.linear_qkv.weight": torch.randn(3, 32, 64, dtype=torch.bfloat16),
        "decoder.layers.mlp.router.expert_bias": torch.randn(8, dtype=torch.float32),
        "output_layer.weight": torch.randn(320 // 16, 64, dtype=torch.bfloat16),
    }
    state = dict(weights)
    state["optimizer.exp_avg"] = torch.randn_like(weights["output_layer.weight"].float())
    state["rng_state.shard_0"] = io.BytesIO(b"rng")
    state[FIXTURE_EXTRA_STATE_KEY] = io.BytesIO(b"extra")
    state["per_bucket_numel"] = torch.tensor([1, 2, 3])
    save(state, storage_writer=FileSystemWriter(str(src)), no_dist=True)
    torch.save({"args": argparse.Namespace(iteration=1, hidden_size=64, save="x", load="y", tensorboard_path="z", params_dtype=torch.bfloat16,
                                           data_path=["a"], world_size=1),
                "iteration": 1234, "optimizer": {}, "opt_param_scheduler": {}, "checkpoint_version": 3.0,
                "content_metadata": {"distrib_optim_sharding_type": "dp_reshardable"}, "num_floating_point_operations_so_far": 1.5},
               src / "common.pt")
    return weights


def _shard_paths(out: Path, iteration: int) -> list[Path]:
    return sorted((out / f"iter_{iteration:07d}").glob("*.safetensors"))


def test_exporter(tmp_path: Path) -> None:
    tmp = tmp_path
    exporter = _load_exporter()
    src = tmp / "src"
    src.mkdir()
    weights = _write_torch_dist_fixture(src)

    assert exporter.model_tensor_keys(FileSystemReader(str(src)).read_metadata()) == sorted(weights), "optimizer/rng/_extra_state/per_bucket keys must be dropped"

    # dry run: no tensor read, nothing written
    rc = exporter.main(["--src", str(src), "--out", str(tmp / "dry"), "--name", "tiny", "--dry-run"])
    assert rc == 0 and not (tmp / "dry").exists()

    out = tmp / "hf"
    rc = exporter.main(["--src", str(src), "--out", str(out), "--name", "tiny", "--max-shard-gb", "0.000008", "--tokens", "1T",
                        "--load-flags", "--num-layers 3", "--load-flags", "--hidden-size 64", "--load-flags=--finetune",
                        "--env", "DIFFAR_ENCODER_LAYERS=9", "--env", "DIFFAR_DECODER_LAYERS=10"])
    assert rc == 0
    iter_dir = out / "iter_0001234"
    assert (out / "latest_checkpointed_iteration.txt").read_text().strip() == "1234"
    index = json.loads((iter_dir / "model.safetensors.index.json").read_text())
    assert sorted(index["weight_map"]) == sorted(weights), index["weight_map"]
    total = sum(t.numel() * t.element_size() for t in weights.values())
    assert index["metadata"]["total_size"] == total
    shards = _shard_paths(out, 1234)
    assert len(shards) >= 2, "an 8 KB limit must split the 4 tensors (17 KB) into several shards"
    limit = int(0.000008 * 1e9)
    for p in shards:  # every shard fits the limit, except one holding a single oversized tensor
        tensors_in_shard = load_file(str(p))
        data = sum(t.numel() * t.element_size() for t in tensors_in_shard.values())
        assert data <= limit or len(tensors_in_shard) == 1, (p.name, data)
    assert all(index["weight_map"][k] == p.name for p in shards for k in load_file(str(p))), "index must point at the shard holding each key"
    assert json.loads((iter_dir / "metadata.json").read_text())["sharded_backend"] == SHARDED_BACKEND
    meta = json.loads((iter_dir / hf_checkpoint.DIFFAR_METADATA_FNAME).read_text())
    assert meta["iteration"] == 1234 and meta["model"] == "tiny" and meta["format"] == "diffar-safetensors"
    assert meta["format_version"] == hf_checkpoint.SIDECAR_FORMAT_VERSION == 2, "exporter and loader must flip together"
    assert not [k for k in meta["args"] if k.startswith("e2d2_")]
    assert hf_checkpoint.load_diffar_common_state_dict(iter_dir)["args"].hidden_size == 64
    assert sorted(meta["tensors"]) == sorted(weights)
    assert "save" not in meta["args"] and "load" not in meta["args"] and "tensorboard_path" not in meta["args"]
    assert meta["args"]["params_dtype"] == "torch.bfloat16" and meta["args"]["world_size"] == 1
    assert meta["common"]["checkpoint_version"] == 3.0 and meta["common"]["content_metadata"] == {"distrib_optim_sharding_type": "dp_reshardable"}
    assert meta["load_flags"] == ["--no-load-optim", "--no-load-rng", "--num-layers 3", "--hidden-size 64", "--finetune"]
    assert meta["env"] == {"DIFFAR_ENCODER_LAYERS": "9", "DIFFAR_DECODER_LAYERS": "10"}
    assert meta["sharded_objects"] == [FIXTURE_EXTRA_STATE_KEY], meta["sharded_objects"]
    for k, t in weights.items():
        rec = meta["tensors"][k]
        assert rec["shape"] == list(t.shape)
        assert rec["dtype"] == ("fp32" if t.dtype == torch.float32 else "bf16")
    readme = (iter_dir / "README.md").read_text()
    assert all(_sha256(p) in readme for p in shards)
    assert "--no-load-optim" in readme and "--num-layers 3" in readme and "--finetune" in readme and "DIFFAR_ENCODER_LAYERS=9 DIFFAR_DECODER_LAYERS=10 " in readme

    # values survive the export; the loader reads them back through the strategy reader
    loaded = {}
    for p in shards:
        loaded.update(load_file(str(p)))
    for k, t in weights.items():
        assert torch.equal(loaded[k], t) and loaded[k].dtype == t.dtype, k
    md = SafetensorsReader(iter_dir).read_metadata()
    assert sorted(k for k, v in md.state_dict_metadata.items() if isinstance(v, hf_checkpoint.TensorStorageMetadata)) == sorted(weights)
    assert isinstance(md.state_dict_metadata[FIXTURE_EXTRA_STATE_KEY], hf_checkpoint.BytesStorageMetadata)  # declared for the strict load
    sd = {k: torch.empty_like(t) for k, t in weights.items()}
    _load_state_dict(sd, storage_reader=SafetensorsReader(iter_dir), planner=DefaultLoadPlanner(), no_dist=True)
    assert all(torch.equal(sd[k], t) for k, t in weights.items())
    common = dist_checkpointing.load_common_state_dict(str(iter_dir))
    assert common["iteration"] == 1234 and common["args"].hidden_size == 64 and common["optimizer"] is None

    # determinism: re-export -> byte-identical shards and index
    first = {p.name: _sha256(p) for p in _shard_paths(out, 1234)}
    first_index = _sha256(iter_dir / "model.safetensors.index.json")
    first_meta = _sha256(iter_dir / hf_checkpoint.DIFFAR_METADATA_FNAME)
    out2 = tmp / "hf2"
    rc = exporter.main(["--src", str(src), "--out", str(out2), "--name", "tiny", "--max-shard-gb", "0.000008", "--tokens", "1T",
                        "--load-flags", "--num-layers 3", "--load-flags", "--hidden-size 64", "--load-flags=--finetune",
                        "--env", "DIFFAR_ENCODER_LAYERS=9", "--env", "DIFFAR_DECODER_LAYERS=10"])
    assert rc == 0
    second = {p.name: _sha256(p) for p in _shard_paths(out2, 1234)}
    assert first == second, (first, second)
    iter2 = out2 / "iter_0001234"
    assert first_index == _sha256(iter2 / "model.safetensors.index.json") and first_meta == _sha256(iter2 / hf_checkpoint.DIFFAR_METADATA_FNAME)
    # re-export into the same directory replaces the shards
    rc = exporter.main(["--src", str(src), "--out", str(out), "--name", "tiny", "--max-shard-gb", "0.000008"])
    assert {p.name: _sha256(p) for p in _shard_paths(out, 1234)} == first

    # --limit-keys loads the listed keys only and writes nothing
    out3 = tmp / "limit"
    rc = exporter.main(["--src", str(src), "--out", str(out3), "--name", "tiny",
                        "--limit-keys", "decoder.layers.mlp.router.expert_bias,decoder.layers.self_attention.linear_qkv.weight"])
    assert rc == 0 and not out3.exists()
    # a pre-rename source (common.pt args with e2d2_* keys) is refused
    legacy_src = tmp / "src_legacy"
    legacy_src.mkdir()
    _write_torch_dist_fixture(legacy_src)
    saved = torch.load(legacy_src / "common.pt", weights_only=False)
    saved["args"] = argparse.Namespace(**{**vars(saved["args"]), "e2d2_diff_block_size": 128})
    torch.save(saved, legacy_src / "common.pt")
    try:
        exporter.main(["--src", str(legacy_src), "--out", str(tmp / "legacy_out"), "--name", "tiny"])
    except SystemExit as exc:
        assert "predates the DiffAR rename" in str(exc), str(exc)
    else:
        raise AssertionError("exporter accepted a source with e2d2_* args")
    assert not (tmp / "legacy_out").exists()
    print(f"ok  exporter on a torch_dist fixture ({len(shards)} shards <= limit, filters non-model keys, deterministic re-export, --limit-keys, --dry-run)")


def test_strict_load_path(tmp_path: Path) -> None:
    tmp = tmp_path
    """The reader metadata declares the dropped `*_extra_state` objects, so Megatron's strict load
    (`load_sharded_metadata` -> key-set comparison against the model's sharded_state_dict) passes,
    and `DiffarCommonLoadStrategy.load_sharded_objects` reconstructs their original empty value."""
    from megatron.core.dist_checkpointing.mapping import ShardedObject
    from megatron.core.dist_checkpointing.strategies.torch import _replace_state_dict_keys_with_sharded_keys

    exporter = _load_exporter()
    src = tmp / "src_strict"
    src.mkdir()
    _write_torch_dist_fixture(src)
    out = tmp / "hf_strict"
    assert exporter.main(["--src", str(src), "--out", str(out), "--name", "tiny"]) == 0
    iter_dir = out / "iter_0001234"
    meta = json.loads((iter_dir / hf_checkpoint.DIFFAR_METADATA_FNAME).read_text())
    assert meta["sharded_objects"] == [FIXTURE_EXTRA_STATE_KEY]

    # what Megatron's strict check does: checkpoint metadata keys vs. the model's sharded_state_dict keys
    strategy = get_default_strategy(StrategyAction.LOAD_SHARDED, SHARDED_BACKEND, 1)
    ckpt_metadata = strategy.load_sharded_metadata(iter_dir)
    md = SafetensorsReader(iter_dir).read_metadata()
    model_sharded_sd = {
        "decoder.layers.self_attention.linear_qkv.weight": ShardedTensor.from_rank_offsets(
            "decoder.layers.self_attention.linear_qkv.weight", torch.empty(3, 32, 64, dtype=torch.bfloat16)),
        "decoder.layers.self_attention._extra_state": ShardedObject.empty_from_unique_key(FIXTURE_EXTRA_STATE_KEY),
    }
    flat_model_keys = {getattr(sh, "unique_key", None) or sh.key for sh in nested_values(_replace_state_dict_keys_with_sharded_keys(model_sharded_sd)[0])}
    missing = flat_model_keys - set(ckpt_metadata)
    assert not missing, f"strict load would fail on {missing}"
    assert isinstance(md.state_dict_metadata[FIXTURE_EXTRA_STATE_KEY], hf_checkpoint.BytesStorageMetadata)
    assert type(ckpt_metadata[FIXTURE_EXTRA_STATE_KEY]).__name__ == "ShardedObject"
    # a key the export never had is still reported missing (the check is not weakened)
    model_sharded_sd["decoder.layers.mlp._extra_state"] = ShardedObject.empty_from_unique_key("decoder.layers.mlp._extra_state/shard_0_19")
    flat_model_keys = {getattr(sh, "unique_key", None) or sh.key for sh in nested_values(_replace_state_dict_keys_with_sharded_keys(model_sharded_sd)[0])}
    assert flat_model_keys - set(ckpt_metadata) == {"decoder.layers.mlp._extra_state/shard_0_19"}, flat_model_keys - set(ckpt_metadata)

    # sharded objects get the original value (one empty uint8 tensor), other objects None
    common_strategy = get_default_strategy(StrategyAction.LOAD_COMMON, "torch", 1)
    from megatron.core.dist_checkpointing.dict_utils import extract_matching_values
    objs, _ = extract_matching_values(model_sharded_sd, lambda v: isinstance(v, ShardedObject), True)
    common_strategy.load_sharded_objects(objs, iter_dir)
    got = objs["decoder.layers.self_attention._extra_state"].data
    assert isinstance(got, list) and len(got) == 1 and got[0].dtype == torch.uint8 and got[0].shape == torch.Size([0]), got
    assert objs["decoder.layers.mlp._extra_state"].data is None

    # end to end through torch's load planner: the reader must serve the BYTE_IO item so that
    # `_replace_sharded_keys_with_state_dict_keys` sees a list, not a BytesIO (GPU V5 failure 3)
    import io as _io
    from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner
    from torch.distributed.checkpoint.state_dict_loader import _load_state_dict
    pyt_sd = {
        "decoder.layers.self_attention.linear_qkv.weight": torch.empty(3, 32, 64, dtype=torch.bfloat16),
        FIXTURE_EXTRA_STATE_KEY: _io.BytesIO(),  # a BytesIO value makes torch plan a BYTE_IO read
    }
    _load_state_dict(pyt_sd, storage_reader=SafetensorsReader(iter_dir), planner=DefaultLoadPlanner(flatten_state_dict=True), no_dist=True)
    got = pyt_sd[FIXTURE_EXTRA_STATE_KEY]
    assert isinstance(got, list) and len(got) == 1 and got[0].dtype == torch.uint8 and got[0].shape == torch.Size([0]), got
    assert pyt_sd["decoder.layers.self_attention.linear_qkv.weight"].shape == (3, 32, 64)
    print("ok  strict load path (dropped _extra_state keys declared by the reader, empty uint8 value reconstructed; BYTE_IO served through the planner)")


def test_fuse_cs_ar_round_trip(tmp_path: Path) -> None:
    """End-to-end tiny fuse+cs+ar model export -> safetensors reload -> 0.0 logit diff."""
    import torch.nn.functional as F
    from megatron.core import parallel_state
    from megatron.core.dist_checkpointing.dict_utils import extract_matching_values
    from unittest import mock
    from megatron.core.dist_checkpointing.mapping import ShardedObject
    from megatron.core.transformer.torch_norm import WrappedTorchNorm
    from megatron.core.transformer.transformer_config import TransformerConfig
    import megatron_diffar.model as diffar_model_mod
    from megatron_diffar.data import build_prev_token_ids_and_null_mask
    from megatron_diffar.masks import (
        make_causal_clean_encoder_attention_mask,
        make_decoder_fuse_cs_ar_attention_mask,
    )
    from megatron_diffar.model import DiffARModel, DiffARModelConfig

    import torch.distributed as dist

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

    def _build_tiny():
        cfg_kwargs = dict(
            num_layers=2,
            hidden_size=64,
            ffn_hidden_size=128,
            num_attention_heads=2,
            kv_channels=32,
            attention_dropout=0.0,
            hidden_dropout=0.0,
            add_bias_linear=False,
            normalization="RMSNorm",
            layernorm_epsilon=1e-6,
            gated_linear_unit=True,
            activation_func=F.silu,
            persist_layer_norm=False,
            use_cpu_initialization=True,
        )
        diffar_cfg = DiffARModelConfig(
            encoder_num_layers=2,
            decoder_num_layers=2,
            vocab_size=64,
            max_sequence_length=16,
            diff_block_size=4,
            mask_token_id=63,
            position_embedding_type="learned_absolute",
            share_embeddings_and_output_weights=True,
            parallel_output=False,
            attention_backend="dense",
            decoder_conditioning="fuse+cs+ar",
            eod_token_id=2,
        )
        with mock.patch.object(diffar_model_mod, "LNImpl", WrappedTorchNorm):
            m = DiffARModel(
                config=TransformerConfig(**cfg_kwargs),
                encoder_config=TransformerConfig(**cfg_kwargs),
                diffar_config=diffar_cfg,
                transformer_impl="local",
            )
        m.eval()
        return m

    torch.manual_seed(2026)
    src_model = _build_tiny()
    src_sharded = src_model.sharded_state_dict()
    src_dir = tmp_path / "src_fuse"
    src_dir.mkdir()
    save_strategy = get_default_strategy(StrategyAction.SAVE_SHARDED, "torch_dist", 1)
    with (
        mock.patch("torch.cuda.synchronize", lambda *a, **kw: None),
        mock.patch("torch.cuda.current_device", return_value=torch.device("cpu")),
    ):
        dist_checkpointing.save(src_sharded, str(src_dir), sharded_strategy=save_strategy)
    torch.save(
        {
            "args": argparse.Namespace(
                num_layers=4,
                encoder_num_layers=2,
                decoder_num_layers=2,
                diffar_decoder_conditioning="fuse+cs+ar",
                diffar_eod_token_id=2,
                diffar_fuse_zero_init=False,
                hidden_size=64,
            ),
            "iteration": 47684,
            "optimizer": {},
            "opt_param_scheduler": {},
        },
        src_dir / "common.pt",
    )

    exporter = _load_exporter()
    hf_dir = tmp_path / "hf_fuse"
    assert exporter.main(["--src", str(src_dir), "--out", str(hf_dir), "--name", "tiny-fuse"]) == 0
    iter_dir = hf_dir / "iter_0047684"

    strategy = get_default_strategy(StrategyAction.LOAD_SHARDED, SHARDED_BACKEND, 1)
    ckpt_meta = strategy.load_sharded_metadata(iter_dir)
    for fuse_key in ("fuse_norm.weight", "fuse_proj.weight", "fuse_null_emb"):
        assert fuse_key in ckpt_meta, f"missing {fuse_key} in exported metadata"

    dst_model = _build_tiny()
    with torch.no_grad():
        for p in dst_model.parameters():
            p.zero_()
    dst_sharded = dst_model.sharded_state_dict()
    loaded_sd = dist_checkpointing.load(dst_sharded, str(iter_dir), sharded_strategy=strategy)
    common = dist_checkpointing.load_common_state_dict(str(iter_dir))
    assert common["args"].diffar_decoder_conditioning == "fuse+cs+ar"
    assert common["args"].diffar_eod_token_id == 2
    assert common["args"].num_layers == 4
    # Reconstruct non-tensor _extra_state entries via CommonLoadStrategy just as Megatron does.
    objs, _ = extract_matching_values(dst_sharded, lambda v: isinstance(v, ShardedObject), True)
    get_default_strategy(StrategyAction.LOAD_COMMON, "torch", 1).load_sharded_objects(objs, iter_dir)

    # dist_checkpointing.load merges common.pt top-level keys into loaded_sd; strip them before load_state_dict.
    model_sd = {k: v for k, v in loaded_sd.items() if k not in common}
    missing, unexpected = dst_model.load_state_dict(model_sd, strict=False)
    assert not [k for k in missing if not k.endswith("_extra_state")], f"missing={missing}"
    assert not [k for k in unexpected if not k.endswith("_extra_state")], f"unexpected={unexpected}"

    clean = torch.randint(3, 55, (2, 16), dtype=torch.long)
    clean[0, 5] = 2
    noisy = clean.clone()
    noisy[:, 8:12] = 63
    enc_m = make_causal_clean_encoder_attention_mask(16, 4)
    dec_m = make_decoder_fuse_cs_ar_attention_mask(16, 4)
    prev_ids, prev_null = build_prev_token_ids_and_null_mask(clean, eod_token_id=2)
    class _CpuBuffer:
        def get_tensor(self, tensor_shape, dtype, name, mem_alloc_context=None):
            del name, mem_alloc_context
            return torch.empty(tensor_shape, dtype=dtype, device="cpu")

    from contextlib import nullcontext
    from megatron.core import tensor_parallel

    with (
        mock.patch.object(parallel_state, "get_global_memory_buffer", return_value=_CpuBuffer()),
        mock.patch.object(tensor_parallel.get_cuda_rng_tracker(), "fork", side_effect=lambda *a, **kw: nullcontext()),
        torch.no_grad(),
    ):
        logits_src = src_model(clean, noisy, None, enc_m, dec_m, prev_input_ids=prev_ids, prev_is_null=prev_null, lm_labels=None)
        logits_dst = dst_model(clean, noisy, None, enc_m, dec_m, prev_input_ids=prev_ids, prev_is_null=prev_null, lm_labels=None)
    assert float((logits_src - logits_dst).abs().max().item()) == 0.0
    print("ok  fuse+cs+ar safetensors round-trip (0 missing/unexpected keys, 0.0 logit diff)")


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="diffar_hf_test_", dir="/tmp"))
    try:
        test_registry()
        test_reader_round_trip(tmp)
        test_common_state_wrapper(tmp)
        test_sidecar_format_version(tmp)
        test_exporter(tmp)
        test_strict_load_path(tmp)
        test_fuse_cs_ar_round_trip(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("all hf_checkpoint tests passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
