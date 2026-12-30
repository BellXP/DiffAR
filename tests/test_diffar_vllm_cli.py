"""Pure-CPU unit tests for diffar-serve CLI presets, override precedence, and quickstart script."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from diffar_vllm.cli import PRESETS, build_vllm_serve_cmd

REPO_ROOT = Path(__file__).resolve().parents[1]


def _extract_diffar_cfg(cmd: list[str]) -> dict:
    idx = cmd.index("--additional-config")
    return json.loads(cmd[idx + 1])["diffar"]


@pytest.mark.parametrize(
    ("preset", "expected_mode", "expected_tau", "expected_stride"),
    [
        ("max-speed", "off", None, 16),
        ("fast", "refresh_head", 0.3, 16),
        ("balanced", "refresh_head", 0.2, 16),
        ("quality", "refresh_head", 0.125, 16),
        ("zero-head", "age_entropy", 0.125, 16),
    ],
)
def test_all_five_presets(preset: str, expected_mode: str, expected_tau: float | None, expected_stride: int):
    assert preset in PRESETS
    cmd, env, dry_run = build_vllm_serve_cmd(
        ["--adapter-path", "BellXP/DiffAR-Qwen3-4B-Adapter", "--preset", preset, "--dry-run"]
    )
    assert dry_run is True
    cfg = _extract_diffar_cfg(cmd)
    assert cfg["adaptive_mode"] == expected_mode
    assert cfg["stride_k"] == expected_stride
    assert env["DIFFAR_ADAPTIVE_MODE"] == expected_mode
    assert env["DIFFAR_STRIDE_K"] == str(expected_stride)
    assert env["VLLM_PLUGINS"] == "diffar"
    if expected_tau is None:
        assert "adaptive_tau" not in cfg
        assert "DIFFAR_ADAPTIVE_TAU" not in env or env["DIFFAR_ADAPTIVE_TAU"] == os.environ.get("DIFFAR_ADAPTIVE_TAU")
    else:
        assert cfg["adaptive_tau"] == expected_tau
        assert env["DIFFAR_ADAPTIVE_TAU"] == str(expected_tau)


def test_explicit_flags_override_preset_and_passthrough_extra_args():
    # Override tau on balanced preset
    cmd, env, _ = build_vllm_serve_cmd([
        "--adapter-path", "BellXP/DiffAR-Qwen3-4B-Adapter",
        "--preset", "balanced",
        "--adaptive-tau", "0.15",
        "--generation-config", "vllm",
        "--max-model-len", "10240",
        "--port", "8000",
    ])
    cfg = _extract_diffar_cfg(cmd)
    assert cfg["adaptive_mode"] == "refresh_head"
    assert cfg["adaptive_tau"] == 0.15
    assert env["DIFFAR_ADAPTIVE_TAU"] == "0.15"
    assert cmd[-6:] == ["--generation-config", "vllm", "--max-model-len", "10240", "--port", "8000"]

    # Override adaptive-mode to off on balanced preset (drops preset tau)
    cmd, env, _ = build_vllm_serve_cmd([
        "--adapter-path", "BellXP/DiffAR-Qwen3-4B-Adapter",
        "--preset", "balanced",
        "--adaptive-mode", "off",
        "--stride-k", "8",
    ])
    cfg = _extract_diffar_cfg(cmd)
    assert cfg["adaptive_mode"] == "off"
    assert cfg["stride_k"] == 8
    assert "adaptive_tau" not in cfg
    assert env["DIFFAR_ADAPTIVE_MODE"] == "off"
    assert env["DIFFAR_STRIDE_K"] == "8"

    # Override adaptive-mode to age_entropy on balanced preset without explicit tau (resets to auto)
    cmd, _, _ = build_vllm_serve_cmd([
        "--adapter-path", "BellXP/DiffAR-Qwen3-4B-Adapter",
        "--preset", "balanced",
        "--adaptive-mode", "age_entropy",
    ])
    cfg = _extract_diffar_cfg(cmd)
    assert cfg["adaptive_mode"] == "age_entropy"
    assert "adaptive_tau" not in cfg

    # Override adaptive-mode + adaptive-tau on max-speed preset
    cmd, env, _ = build_vllm_serve_cmd([
        "--adapter-path", "BellXP/DiffAR-Qwen3-4B-Adapter",
        "--preset", "max-speed",
        "--adaptive-mode", "refresh_head",
        "--adaptive-tau", "0.25",
    ])
    cfg = _extract_diffar_cfg(cmd)
    assert cfg["adaptive_mode"] == "refresh_head"
    assert cfg["adaptive_tau"] == 0.25
    assert cfg["stride_k"] == 16
    assert env["DIFFAR_ADAPTIVE_TAU"] == "0.25"

    # Explicit stride-k on max-speed preset
    cmd, _, _ = build_vllm_serve_cmd([
        "--adapter-path", "BellXP/DiffAR-Qwen3-4B-Adapter",
        "--preset", "max-speed",
        "--stride-k", "4",
    ])
    cfg = _extract_diffar_cfg(cmd)
    assert cfg["adaptive_mode"] == "off"
    assert cfg["stride_k"] == 4


def test_default_without_preset_is_backward_compatible():
    cmd, _, dry_run = build_vllm_serve_cmd(["--adapter-path", "BellXP/DiffAR-Qwen3-4B-Adapter"])
    assert dry_run is False
    cfg = _extract_diffar_cfg(cmd)
    assert cfg["adaptive_mode"] == "off"
    assert cfg["stride_k"] == 16
    assert "adaptive_tau" not in cfg
    for flag in (
        "--block-size",
        "--no-enable-prefix-caching",
        "--no-enable-chunked-prefill",
        "--disable-cascade-attn",
        "--no-async-scheduling",
        "--enforce-eager",
        "--hf-overrides",
    ):
        assert flag in cmd


def test_cli_help_lists_presets_and_no_v13_or_l0():
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
    res = subprocess.run(
        [sys.executable, "-m", "diffar_vllm.cli", "--help"],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    assert "--preset" in res.stdout
    for name in ("max-speed", "fast", "balanced", "quality", "zero-head"):
        assert name in res.stdout
    assert "v1.3" not in res.stdout
    assert "L0" not in res.stdout


def test_quickstart_vllm_script_defaults_and_syntax():
    qs = REPO_ROOT / "examples" / "quickstart_vllm_qwen3_4b.sh"
    assert qs.is_file()
    assert os.access(qs, os.X_OK)
    subprocess.run(["bash", "-n", str(qs)], check=True)
    text = qs.read_text(encoding="utf-8")
    assert "10240" in text
    assert "--preset" in text
    assert "refresh-coalesce-hold" not in text
    assert "v1.3" not in text
