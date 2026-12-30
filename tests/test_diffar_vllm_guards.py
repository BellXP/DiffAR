"""Pure-CPU unit tests for DiffAR v1.2 vLLM guards, packaging, and quickstart script."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_mock_vcfg(arch: str):
    return SimpleNamespace(
        model_config=SimpleNamespace(architecture=arch, architectures=[arch]),
        kernel_config=SimpleNamespace(
            ir_op_priority=SimpleNamespace(set_priority=lambda: _NullCtx())
        ),
    )


class _NullCtx:
    def __enter__(self):
        return None

    def __exit__(self, *args):
        return False


@pytest.fixture
def installed_hooks(monkeypatch):
    """Install DiffAR hooks against fresh stub vLLM classes without mutating real vLLM."""
    import diffar_vllm.plugin as plugin

    # Reset idempotency guard and stub the imported vLLM classes cleanly.
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.engine.input_processor import InputProcessor
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner
    from vllm.v1.worker.gpu_worker import Worker

    saved = (
        plugin._HOOKS_INSTALLED,
        GPUModelRunner.use_uniform_kv_cache,
        GPUModelRunner.initialize_kv_cache_tensors,
        GPUModelRunner._update_states,
        GPUModelRunner.execute_model,
        GPUModelRunner._bookkeeping_sync,
        GPUModelRunner.capture_model,
        Worker.compile_or_warm_up_model,
        Scheduler.schedule,
        Scheduler.add_request,
        InputProcessor.process_inputs,
    )

    monkeypatch.setattr(GPUModelRunner, "initialize_kv_cache_tensors", lambda self, cfg, kbs: {"k": 1})
    monkeypatch.setattr(GPUModelRunner, "_update_states", lambda self, so: None)
    monkeypatch.setattr(Scheduler, "add_request", lambda self, req: "added")
    monkeypatch.setattr(
        InputProcessor,
        "process_inputs",
        lambda self, request_id, prompt, params, *a, **kw: SimpleNamespace(
            sampling_params=params,
            prompt_embeds=prompt.get("prompt_embeds") if isinstance(prompt, dict) else None,
        ),
    )

    plugin._HOOKS_INSTALLED = False
    plugin.install_diffar_runner_hooks()

    yield {
        "GPUModelRunner": GPUModelRunner,
        "Scheduler": Scheduler,
        "InputProcessor": InputProcessor,
    }

    (
        plugin._HOOKS_INSTALLED,
        GPUModelRunner.use_uniform_kv_cache,
        GPUModelRunner.initialize_kv_cache_tensors,
        GPUModelRunner._update_states,
        GPUModelRunner.execute_model,
        GPUModelRunner._bookkeeping_sync,
        GPUModelRunner.capture_model,
        Worker.compile_or_warm_up_model,
        Scheduler.schedule,
        Scheduler.add_request,
        InputProcessor.process_inputs,
    ) = saved


def test_prompt_logprobs_and_embeds_rejected_at_input_and_scheduler(installed_hooks):
    InputProcessor = installed_hooks["InputProcessor"]
    Scheduler = installed_hooks["Scheduler"]

    ip = SimpleNamespace(vllm_config=_make_mock_vcfg("DiffARQwen3ForCausalLM"))
    # Normal request passes
    req = InputProcessor.process_inputs(ip, "r0", {"prompt_token_ids": [1, 2]}, SimpleNamespace(prompt_logprobs=None))
    assert req.prompt_embeds is None

    # prompt_logprobs rejected cleanly
    with pytest.raises(ValueError, match="prompt_logprobs / prompt_embeds"):
        InputProcessor.process_inputs(ip, "r1", {"prompt_token_ids": [1, 2]}, SimpleNamespace(prompt_logprobs=1))

    # prompt_embeds rejected cleanly
    with pytest.raises(ValueError, match="prompt_logprobs / prompt_embeds"):
        InputProcessor.process_inputs(
            ip, "r2", {"prompt_embeds": torch.zeros(2, 4)}, SimpleNamespace(prompt_logprobs=None)
        )

    # Stock non-DiffAR model unaffected
    stock_ip = SimpleNamespace(vllm_config=_make_mock_vcfg("Qwen3ForCausalLM"))
    ok = InputProcessor.process_inputs(stock_ip, "r3", {"prompt_embeds": torch.zeros(2, 4)}, SimpleNamespace(prompt_logprobs=1))
    assert ok.prompt_embeds is not None

    # Scheduler.add_request defense-in-depth
    sched = SimpleNamespace(vllm_config=_make_mock_vcfg("DiffARQwen3ForCausalLM"))
    with pytest.raises(ValueError, match="prompt_logprobs / prompt_embeds"):
        Scheduler.add_request(sched, SimpleNamespace(sampling_params=SimpleNamespace(prompt_logprobs=2), prompt_embeds=None))
    with pytest.raises(ValueError, match="prompt_logprobs / prompt_embeds"):
        Scheduler.add_request(sched, SimpleNamespace(sampling_params=SimpleNamespace(prompt_logprobs=None), prompt_embeds="emb"))


def test_update_states_clears_prompt_logprobs_and_rejects_prompt_embeds(monkeypatch, caplog):
    import diffar_vllm.plugin as plugin
    import diffar_vllm.runner as runner_mod
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.engine.input_processor import InputProcessor
    from vllm.v1.worker.gpu_worker import Worker

    saved = (
        plugin._HOOKS_INSTALLED,
        GPUModelRunner.use_uniform_kv_cache,
        GPUModelRunner.initialize_kv_cache_tensors,
        GPUModelRunner._update_states,
        GPUModelRunner.execute_model,
        GPUModelRunner._bookkeeping_sync,
        GPUModelRunner.capture_model,
        Worker.compile_or_warm_up_model,
        Scheduler.schedule,
        Scheduler.add_request,
        InputProcessor.process_inputs,
    )
    called = {"sync": 0}
    fake_ctrl = SimpleNamespace(sync_states_after_update=lambda so: called.__setitem__("sync", called["sync"] + 1))
    monkeypatch.setattr(GPUModelRunner, "_update_states", lambda self, so: None)
    monkeypatch.setattr(runner_mod, "is_diffar_runner", lambda r: True)
    monkeypatch.setattr(runner_mod, "get_or_create_ctrl", lambda r: fake_ctrl)
    plugin._HOOKS_INSTALLED = False
    plugin.install_diffar_runner_hooks()
    try:
        runner = SimpleNamespace(num_prompt_logprobs={"req-1": 1})
        so = SimpleNamespace(scheduled_new_reqs=[SimpleNamespace(prompt_embeds=None, prompt_token_ids=[1, 2, 3])])
        with caplog.at_level(logging.WARNING):
            GPUModelRunner._update_states(runner, so)
        assert runner.num_prompt_logprobs == {}
        assert called["sync"] == 1
        assert "Dropping unsupported prompt_logprobs" in caplog.text

        so_bad = SimpleNamespace(scheduled_new_reqs=[SimpleNamespace(prompt_embeds="bad", prompt_token_ids=None)])
        with pytest.raises(ValueError, match="prompt_logprobs / prompt_embeds"):
            GPUModelRunner._update_states(runner, so_bad)
    finally:
        (
            plugin._HOOKS_INSTALLED,
            GPUModelRunner.use_uniform_kv_cache,
            GPUModelRunner.initialize_kv_cache_tensors,
            GPUModelRunner._update_states,
            GPUModelRunner.execute_model,
            GPUModelRunner._bookkeeping_sync,
            GPUModelRunner.capture_model,
            Worker.compile_or_warm_up_model,
            Scheduler.schedule,
            Scheduler.add_request,
            InputProcessor.process_inputs,
        ) = saved


def test_missing_hf_overrides_warns_when_adapter_env_set(installed_hooks, monkeypatch, caplog):
    import diffar_vllm.runner as runner_mod

    GPUModelRunner = installed_hooks["GPUModelRunner"]
    monkeypatch.setattr(runner_mod, "is_diffar_runner", lambda r: False)
    monkeypatch.setenv("DIFFAR_ADAPTER_PATH", "/tmp/some-adapter")

    with caplog.at_level(logging.WARNING):
        out = GPUModelRunner.initialize_kv_cache_tensors(SimpleNamespace(), {}, [16])
    assert out == {"k": 1}
    assert "hf-overrides" in caplog.text
    assert "DIFFAR_ADAPTER_PATH=/tmp/some-adapter" in caplog.text

    # No warning when DIFFAR_ADAPTER_PATH is unset
    caplog.clear()
    monkeypatch.delenv("DIFFAR_ADAPTER_PATH", raising=False)
    with caplog.at_level(logging.WARNING):
        GPUModelRunner.initialize_kv_cache_tensors(SimpleNamespace(), {}, [16])
    assert "hf-overrides" not in caplog.text


def test_p12_and_p2_rope_positions_clamped_at_max_model_len(monkeypatch):
    from diffar_vllm.config import DiffARServeConfig
    from diffar_vllm.runner import DiffARRunnerController

    # max_model_len=25 -> max_pos=24 (not divisible by 16!)
    # Verify both P12 (aligned_len == S -> S + arange_s = 16..31) and P2 (block_start=16) clamp to 24.
    cfg = DiffARServeConfig(adapter_path="/tmp/dummy", stride_k=16, block_size=16)
    ctrl = DiffARRunnerController.__new__(DiffARRunnerController)
    ctrl.cfg = cfg
    ctrl.max_model_len = 25
    ctrl.max_num_reqs = 2
    ctrl._arange_s = np.arange(16, dtype=np.int64)
    ctrl.stats = {"steps": 0, "clean_commits": 0, "noisy_encodes": 0, "dec_rebuilds": 0}
    ctrl.b_priv = lambda rslot: 10 + rslot
    ctrl._set_slot_bt_full = lambda *a, **kw: None
    ctrl.dec_bt_cols = 4
    ctrl._update_slot_bt_commit = lambda *a, **kw: (0, 2)

    # Pinned-like CPU tensors (no CUDA needed)
    for name, shape, dt in [
        ("_p12_clean_ids", (32,), torch.long),
        ("_p12_clean_pos", (32,), torch.long),
        ("_p12_clean_slots", (32,), torch.int64),
        ("_p12_noisy_ids", (2, 16), torch.long),
        ("_p12_noisy_pos", (2, 16), torch.long),
        ("_p12_req_slots", (2,), torch.long),
        ("_p12_seq_lens", (2,), torch.int32),
        ("_p12_dec_pos", (34,), torch.long),
        ("_p12_dec_slots", (34,), torch.int64),
        ("_p12_prev_tok", (2,), torch.long),
        ("_p12_prev_null", (2,), torch.bool),
        ("_p12_dec_seq_lens", (2,), torch.int32),
        ("_p3r_target_offs", (2,), torch.long),
        ("_p2_noisy_ids", (2, 16), torch.long),
        ("_p2_positions", (2, 16), torch.long),
        ("_p2_req_slots", (2,), torch.long),
        ("_p2_prefix_lens", (2,), torch.int32),
        ("_p2r_noisy_ids", (2, 16), torch.long),
        ("_p2r_positions", (2, 16), torch.long),
        ("_p2r_req_slots", (2,), torch.long),
        ("_p2r_prefix_lens", (2,), torch.int32),
        ("_p3r_req_slots", (2,), torch.long),
        ("_p3r_block_starts", (2,), torch.int32),
        ("_p3r_prev_tok", (2, 16), torch.long),
        ("_p3r_prev_null", (2, 16), torch.bool),
        ("_p3r_positions", (2, 16), torch.long),
        ("_p3r_slots", (2, 16), torch.int64),
        ("_p4_req_slots", (2,), torch.long),
        ("_p4_offsets", (2,), torch.long),
        ("_p4_prev_tok", (2,), torch.long),
        ("_p4_prev_null", (2,), torch.bool),
        ("_p4_positions", (2,), torch.long),
        ("_p4_slots", (2,), torch.int64),
        ("_p4_seq_lens", (2,), torch.int32),
    ]:
        setattr(ctrl, name, torch.zeros(shape, dtype=dt))

    # Stop right after planning phase by throwing sentinel from _run_p12_fused_phase
    captured = {}
    def _stop_p12(*a, **kw):
        captured["p12_npos"] = ctrl._p12_noisy_pos[0].clone()
        raise RuntimeError("STOP_SENTINEL")
    def _stop_p2(*a, **kw):
        captured["p2_pos"] = ctrl._p2_positions[0].clone()
        raise RuntimeError("STOP_SENTINEL")
    def _stop_p234(*a, **kw):
        captured["p2_pos"] = ctrl._p2r_positions[0].clone()
        raise RuntimeError("STOP_SENTINEL")

    # Case 1: P12 on initial prefill (prompt len 16, aligned_len == S, max_pos == 24)
    st1 = SimpleNamespace(
        req_slot=0, is_prefilled=False, block_start=0, prompt_rem=0, offset=0,
        revealed_ids=[], prev_tok_hist=[], prev_null_hist=[], last_clean_tok=-1,
    )
    ctrl.states = {"r1": st1}
    ctrl.runner = SimpleNamespace(
        input_batch=SimpleNamespace(req_ids=["r1"]),
        discard_request_mask=SimpleNamespace(np=np.zeros(2, dtype=bool)),
        requests={"r1": SimpleNamespace(prompt_token_ids=list(range(16)), output_token_ids=[], block_ids=[[0, 1]])},
        vllm_config=_make_mock_vcfg("DiffARQwen3ForCausalLM"),
    )
    ctrl._exec_phase12_fused = _stop_p12
    ctrl._exec_phase2_noisy_enc = _stop_p2
    ctrl._exec_phase234_refresh = _stop_p234
    with pytest.raises(RuntimeError, match="STOP_SENTINEL"):
        ctrl._execute_diffar_step_inner(SimpleNamespace())
    assert int(captured["p12_npos"].max()) == 24
    assert int(captured["p12_npos"][0]) == 16

    # Case 2: P2 mid-block refresh (block_start=16, offset=4, k=4, max_pos=24)
    ctrl.cfg = DiffARServeConfig(adapter_path="/tmp/dummy", stride_k=4, block_size=16)
    st2 = SimpleNamespace(
        req_slot=0, is_prefilled=True, block_start=16, prompt_rem=0, offset=4,
        revealed_ids=[10, 11, 12, 13], prev_tok_hist=[9, 10, 11, 12], prev_null_hist=[False]*4, last_clean_tok=9,
    )
    ctrl.states = {"r2": st2}
    ctrl.runner = SimpleNamespace(
        input_batch=SimpleNamespace(req_ids=["r2"]),
        discard_request_mask=SimpleNamespace(np=np.zeros(2, dtype=bool)),
        requests={"r2": SimpleNamespace(prompt_token_ids=list(range(16)), output_token_ids=[10, 11, 12, 13], block_ids=[[0, 1]])},
        vllm_config=_make_mock_vcfg("DiffARQwen3ForCausalLM"),
    )
    with pytest.raises(RuntimeError, match="STOP_SENTINEL"):
        ctrl._execute_diffar_step_inner(SimpleNamespace())
    assert int(captured["p2_pos"].max()) == 24
    assert int(captured["p2_pos"][0]) == 16


def test_cudagraph_warns_when_max_num_reqs_exceeds_max_bucket(monkeypatch, caplog):
    from diffar_vllm.config import DiffARServeConfig
    from diffar_vllm.cudagraph import DiffARCUDAGraphManager

    mgr = DiffARCUDAGraphManager.__new__(DiffARCUDAGraphManager)
    mgr.cfg = DiffARServeConfig(
        adapter_path="/tmp/dummy",
        stride_k=16,
        block_size=16,
        enable_cudagraph=False,
        cudagraph_sizes=(1, 2, 4, 8),
    )
    mgr.max_num_reqs = 256
    mgr.warmed_up = False
    mgr.runner = SimpleNamespace(vllm_config=_make_mock_vcfg("DiffARQwen3ForCausalLM"), kv_caches=[torch.zeros(1)])
    mgr._warmup_triton_kernels = lambda: None
    mgr.graphs, mgr.p2_graphs, mgr.p12_graphs, mgr.p234_graphs = {}, {}, {}, {}
    mgr.p234_q_buckets = ()
    mgr.p12_enc31_graphs, mgr.p14_mix5l_graphs = {}, {}

    # Trigger only the bucket-selection warning by toggling enable_cudagraph=True and stopping at torch.cuda.synchronize
    mgr.cfg = DiffARServeConfig(
        adapter_path="/tmp/dummy",
        stride_k=16,
        block_size=16,
        enable_cudagraph=True,
        cudagraph_sizes=(1, 2, 4, 8),
    )
    monkeypatch.setattr("diffar_vllm.cudagraph._has_fa3_aot", lambda: False)
    monkeypatch.setattr("diffar_vllm.cudagraph.can_use_fa3_noisy_enc", lambda *a, **kw: False)
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: (_ for _ in ()).throw(RuntimeError("STOP_CG")))

    with caplog.at_level(logging.WARNING):
        with pytest.raises(RuntimeError, match="STOP_CG"):
            mgr.warmup_and_capture(
                num_gpu_blocks=16,
                dec_bt_cols=4,
                layer_names_all=[],
                layer_names_dec=[],
                attn_builder=None,
                h_n_buf=torch.zeros(1),
                slot_dec_bt_gpu=torch.zeros(1),
            )
    assert "max_num_reqs (256) exceeds max(cudagraph_sizes) (8)" in caplog.text


def test_quickstart_script_syntax_and_executable():
    script = REPO_ROOT / "examples" / "quickstart_v12_qwen3_4b.sh"
    assert script.is_file()
    assert os.access(script, os.X_OK)
    res = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_editable_install_exposes_both_packages(tmp_path):
    import shutil

    prefix = tmp_path / "pfx"
    build_dir = REPO_ROOT / "build"
    had_build = build_dir.exists()
    try:
        res = subprocess.run(
            [
                sys.executable, "-m", "pip", "install",
                "--no-build-isolation", "--no-deps",
                "--target", str(prefix),
                str(REPO_ROOT),
            ],
            capture_output=True, text=True,
        )
    finally:
        if not had_build and build_dir.exists():
            shutil.rmtree(build_dir, ignore_errors=True)
    assert res.returncode == 0, f"pip install failed:\n{res.stdout}\n{res.stderr}"
    # Verify both packages import cleanly from outside REPO_ROOT
    env = os.environ.copy()
    env["PYTHONPATH"] = str(prefix)
    chk = subprocess.run(
        [
            sys.executable, "-c",
            "import importlib.util; "
            "s1 = importlib.util.find_spec('diffar_vllm'); "
            "s2 = importlib.util.find_spec('megatron_diffar'); "
            "assert s1 and s1.origin and s2 and s2.origin, (s1, s2); "
            "print(s1.origin); print(s2.origin)",
        ],
        cwd="/tmp",
        env=env,
        capture_output=True, text=True,
    )
    assert chk.returncode == 0, f"import failed:\n{chk.stdout}\n{chk.stderr}"
    assert str(prefix) in chk.stdout
    # Also verify pyproject.toml includes both packages explicitly
    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert '"diffar_vllm*"' in pyproject and '"megatron_diffar*"' in pyproject
    assert '"torch"' in pyproject and '"triton"' in pyproject
    assert "vllm==0.21.0" in pyproject


def test_hf_qwen3_bridge_hub_id_fallback(tmp_path, monkeypatch):
    """Verify validate_hf_qwen3_layout, load_hf_qwen3_into_diffar, and _resolve_adapter_files use snapshot_download for Hub IDs."""
    import importlib.util
    import json
    import types

    bridge_path = REPO_ROOT / "megatron_diffar" / "hf_qwen3_bridge.py"
    spec = importlib.util.spec_from_file_location("hf_qwen3_bridge_unit", bridge_path)
    bridge = importlib.util.module_from_spec(spec)
    # Stub megatron.core.parallel_state if megatron isn't on PYTHONPATH in pure-CPU vLLM env
    fake_ps = types.SimpleNamespace(get_tensor_model_parallel_world_size=lambda: 1, model_parallel_is_initialized=lambda: False)
    fake_core = types.ModuleType("megatron.core")
    fake_core.parallel_state = fake_ps
    fake_meg = types.ModuleType("megatron")
    fake_meg.core = fake_core
    monkeypatch.setitem(sys.modules, "megatron", fake_meg)
    monkeypatch.setitem(sys.modules, "megatron.core", fake_core)
    monkeypatch.setitem(sys.modules, "megatron.core.parallel_state", fake_ps)
    fake_md = types.ModuleType("megatron_diffar")
    fake_md.__path__ = [str(REPO_ROOT / "megatron_diffar")]
    fake_lora = types.ModuleType("megatron_diffar.lora")
    fake_lora.LORA_TARGET_PATHS = ()
    monkeypatch.setitem(sys.modules, "megatron_diffar", fake_md)
    monkeypatch.setitem(sys.modules, "megatron_diffar.lora", fake_lora)
    spec.loader.exec_module(bridge)

    fake_hub_dir = tmp_path / "hub_cache"
    fake_hub_dir.mkdir()
    (fake_hub_dir / "config.json").write_text(json.dumps({"num_hidden_layers": 999, "hidden_size": 2560, "intermediate_size": 9728, "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128, "vocab_size": 151936}), encoding="utf-8")
    (fake_hub_dir / "adapter_model.safetensors").write_bytes(b"stub")
    (fake_hub_dir / "adapter_config.json").write_text("{}", encoding="utf-8")

    calls = []
    fake_hf_hub = types.ModuleType("huggingface_hub")
    def _fake_snapshot_download(repo_id):
        calls.append(repo_id)
        return str(fake_hub_dir)
    fake_hf_hub.snapshot_download = _fake_snapshot_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf_hub)

    # 1. _resolve_adapter_files on Hub ID -> calls snapshot_download
    w, c = bridge._resolve_adapter_files("BellXP/DiffAR-Qwen3-4B-Adapter")
    assert w == fake_hub_dir / "adapter_model.safetensors"
    assert c == fake_hub_dir / "adapter_config.json"
    assert calls[-1] == "BellXP/DiffAR-Qwen3-4B-Adapter"

    # 2. _resolve_adapter_files on existing local dir & local file -> does NOT call snapshot_download
    prev = len(calls)
    w2, c2 = bridge._resolve_adapter_files(fake_hub_dir)
    w3, c3 = bridge._resolve_adapter_files(fake_hub_dir / "adapter_model.safetensors")
    assert w2 == w3 == fake_hub_dir / "adapter_model.safetensors"
    assert c2 == c3 == fake_hub_dir / "adapter_config.json"
    assert len(calls) == prev

    # 3. load_hf_qwen3_into_diffar on Hub ID -> calls snapshot_download before reading config.json
    dummy_model = types.SimpleNamespace(
        diffar_config=types.SimpleNamespace(encoder_num_layers=31, decoder_num_layers=5),
        config=types.SimpleNamespace(
            hidden_size=2560, ffn_hidden_size=9728,
            num_attention_heads=32, num_query_groups=8, kv_channels=128,
        ),
    )
    with pytest.raises(ValueError, match="HF num_hidden_layers=999"):
        bridge.load_hf_qwen3_into_diffar(dummy_model, "Qwen/Qwen3-4B")
    assert calls[-1] == "Qwen/Qwen3-4B"

    # 4. validate_hf_qwen3_layout on Hub ID -> calls snapshot_download before reading config.json
    with pytest.raises(ValueError, match="HF Qwen3 num_hidden_layers=999"):
        bridge.validate_hf_qwen3_layout("Qwen/Qwen3-4B", encoder_num_layers=31, decoder_num_layers=5, hidden_size=2560, ffn_hidden_size=9728, num_attention_heads=32, num_query_groups=8, kv_channels=128, padded_vocab_size=151936)
    assert calls[-1] == "Qwen/Qwen3-4B"
    assert len(calls) == 3
