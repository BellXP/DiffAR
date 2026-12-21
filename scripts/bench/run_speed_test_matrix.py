#!/usr/bin/env python
"""Run length-2048 KV-cache speed tests for selected DiffAR/GPT checkpoints."""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path


# Paths come from the environment (see README, Quickstart); the required ones are
# checked in main().
def _env_path(*names: str) -> str:
    """First non-empty environment variable among `names`; "" when all are unset."""
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    return ""


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MEGATRON_ROOT = _env_path("MEGATRON_ROOT", "MEGATRON_PATH") or str(PROJECT_ROOT / "third_party" / "Megatron-LM")
MAGI_ROOT = _env_path("MAGI_ROOT")  # required only for the magi attention backend; "" otherwise
DEEPSEEK_PYTHON = _env_path("PYTHON") or os.path.join(_env_path("VENV_ROOT", "VENV_PATH"), "bin", "python")
MAGI_PYTHON = _env_path("MAGI_PYTHON") or os.path.join(MAGI_ROOT, ".venv-diffar", "bin", "python")
TOKENIZER_MODEL = _env_path("TOKENIZER_MODEL")


def _require_paths() -> None:
    if not MEGATRON_ROOT:
        raise SystemExit("Set MEGATRON_ROOT (or MEGATRON_PATH) to the Megatron-LM checkout (see README, Quickstart)")
    if not DEEPSEEK_PYTHON or DEEPSEEK_PYTHON == "/bin/python":
        raise SystemExit("Set PYTHON, VENV_ROOT or VENV_PATH to the Python interpreter (see README, Quickstart)")
    if not TOKENIZER_MODEL:
        raise SystemExit("Set TOKENIZER_MODEL to the LLaMA tokenizer snapshot directory (see README, Quickstart)")


DEFAULT_DIFFAR_FOLDERS = [
    "out/diffar_e14d5_s128_prefix-cl",
    "out/diffar_e14d5_s128_prefix",
    "out/diffar_e14d5c4_s128_prefix",
    "out/diffar_e14d5c8_s128_prefix",
    "out/diffar_e14d5c8_s128_prefix-cl",
    "out/diffar_e5d14_s128_prefix-cl",
    "out/diffar_e5d14_s128_prefix",
    "out/diffar_e5d14c4_s128_prefix",
    "out/diffar_e5d14c8_s128_prefix",
    "out/diffar_e5d14c8_s128_prefix-cl",
    "out/diffar_1b_e9d10_s128_prefix-cl",
    "out/diffar_1b_e9d10_s128_prefix_true",
    "out/diffar_1b_e9d10c4_s128_prefix",
    "out/diffar_1b_e9d10c8_s128_prefix",
    "out/diffar_1b_e9d10c8_s128_prefix-cl",
]
DEFAULT_GPT_FOLDERS = ["out/gpt_1b_fineweb100b"]


def _latest_ckpt_step(checkpoint_dir: Path) -> int:
    latest_path = checkpoint_dir / "latest_checkpointed_iteration.txt"
    if latest_path.is_file():
        text = latest_path.read_text(encoding="utf-8").strip()
        match = re.search(r"(\d+)", text)
        if match:
            return int(match.group(1))
    iterations = sorted(checkpoint_dir.glob("iter_*"))
    if not iterations:
        raise FileNotFoundError(f"No checkpoint iterations under {checkpoint_dir}")
    match = re.search(r"iter_(\d+)$", iterations[-1].name)
    if not match:
        raise ValueError(f"Could not parse checkpoint step from {iterations[-1]}")
    return int(match.group(1))


def _parse_diffar_folder(path: Path) -> dict[str, int | str | bool]:
    name = path.name
    match = re.match(
        r"^diffar_(?:1b_)?e(?P<encoder>\d+)d(?P<decoder>\d+)(?:c(?P<compression>\d+))?"
        r"_s(?P<block>\d+)_(?P<mode>tok-cl|tok|prefix-cl|prefix-cs|prefix(?:_true)?)"
        r"(?P<suffix>.*)$",
        name,
    )
    if match is None:
        raise ValueError(f"Unrecognized DiffAR folder name: {name}")

    mode_code = match.group("mode")
    decoder_conditioning = mode_code.replace("-", "+").replace("_true", "")

    compression_rate = match.group("compression")
    clean_compression = "qformer" if compression_rate is not None else "none"
    return {
        "encoder_layers": int(match.group("encoder")),
        "decoder_layers": int(match.group("decoder")),
        "block_size": int(match.group("block")),
        "decoder_conditioning": decoder_conditioning,
        "clean_compression": clean_compression,
        "clean_compression_rate": int(compression_rate or 1),
        "attention_backend": "flex" if "flex" in name else "magi",
        "qformer_kv_cache": clean_compression == "qformer",
    }


def _base_common_args(seq_length: int) -> list[str]:
    return [
        "--hidden-size",
        "2048",
        "--ffn-hidden-size",
        "5504",
        "--num-attention-heads",
        "16",
        "--kv-channels",
        "128",
        "--seq-length",
        str(seq_length),
        "--max-position-embeddings",
        str(seq_length),
        "--position-embedding-type",
        "rope",
        "--rotary-base",
        "10000",
        "--swiglu",
        "--normalization",
        "RMSNorm",
        "--norm-epsilon",
        "1e-6",
        "--disable-bias-linear",
        "--transformer-impl",
        "transformer_engine",
        "--attention-backend",
        "auto",
        "--attention-dropout",
        "0.0",
        "--hidden-dropout",
        "0.0",
        "--vocab-size",
        "32001",
        "--padded-vocab-size",
        "32064",
        "--make-vocab-size-divisible-by",
        "64",
        "--tensor-model-parallel-size",
        "1",
        "--pipeline-model-parallel-size",
        "1",
        "--context-parallel-size",
        "1",
        "--micro-batch-size",
        "1",
        "--global-batch-size",
        "1",
        "--bf16",
        "--skip-train",
        "--no-load-optim",
        "--no-load-rng",
        "--no-check-for-nan-in-loss-and-grad",
        "--ckpt-format",
        "torch_dist",
        "--auto-detect-ckpt-format",
        "--distributed-timeout-minutes",
        "60",
        "--tokenizer-type",
        "HuggingFaceTokenizer",
        "--tokenizer-model",
        TOKENIZER_MODEL,
        "--trust-remote-code",
        "--distributed-backend",
        "nccl",
    ]


def _torchrun_prefix(python: Path | str, master_port: int) -> list[str]:
    return [
        str(python),
        "-m",
        "torch.distributed.run",
        "--nproc_per_node",
        "1",
        "--nnodes",
        "1",
        "--node_rank",
        "0",
        "--master_addr",
        "127.0.0.1",
        "--master_port",
        str(master_port),
    ]


def _benchmark_args(
    *,
    label: str,
    length: int,
    repeats: int,
    warmup: int,
    output_path: Path,
) -> list[str]:
    return [
        "--benchmark-label",
        label,
        "--benchmark-lengths",
        str(length),
        "--benchmark-repeats",
        str(repeats),
        "--benchmark-warmup",
        str(warmup),
        "--benchmark-use-kv-cache",
        "--benchmark-output-path",
        str(output_path),
    ]


def _build_diffar_command(
    folder: Path,
    *,
    length: int,
    repeats: int,
    warmup: int,
    master_port: int,
) -> tuple[list[str], dict[str, str]]:
    cfg = _parse_diffar_folder(folder)
    checkpoint_dir = folder / "checkpoints"
    ckpt_step = _latest_ckpt_step(checkpoint_dir)
    speed_dir = folder / "speed_test"
    output_path = speed_dir / f"generation_speed_len{length}_kv.json"
    if cfg["attention_backend"] == "magi" and not MAGI_ROOT and not os.environ.get("MAGI_PYTHON"):
        raise SystemExit("Set MAGI_ROOT to the MagiAttention checkout (see README, Quickstart)")
    python = MAGI_PYTHON if cfg["attention_backend"] == "magi" else DEEPSEEK_PYTHON

    command = (
        _torchrun_prefix(python, master_port)
        + ["scripts/bench/benchmark_diffar_generation_speed.py"]
        + [
            "--encoder-num-layers",
            str(cfg["encoder_layers"]),
            "--decoder-num-layers",
            str(cfg["decoder_layers"]),
        ]
        + _base_common_args(seq_length=2048)
        + [
            "--diffar-block-size",
            str(cfg["block_size"]),
            "--diffar-mask-token-id",
            "32000",
            "--diffar-attention-backend",
            str(cfg["attention_backend"]),
            "--diffar-decoder-conditioning",
            str(cfg["decoder_conditioning"]),
            "--diffar-clean-compression",
            str(cfg["clean_compression"]),
            "--diffar-clean-compression-rate",
            str(cfg["clean_compression_rate"]),
            "--diffar-clean-qformer-num-layers",
            "1",
            "--diffar-refresh-mode",
            "block",
            "--load",
            str(checkpoint_dir),
            "--ckpt-step",
            str(ckpt_step),
        ]
    )
    if cfg["qformer_kv_cache"]:
        command.append("--diffar-clean-qformer-use-kv-cache")
    command += _benchmark_args(
        label=f"{folder.name} len{length} all KV-cache",
        length=length,
        repeats=repeats,
        warmup=warmup,
        output_path=output_path,
    )
    command.append("--benchmark-use-encoder-kv-cache")

    env = _child_env(cfg["attention_backend"] == "magi")
    return command, env


def _build_gpt_command(
    folder: Path,
    *,
    length: int,
    repeats: int,
    warmup: int,
    master_port: int,
) -> tuple[list[str], dict[str, str]]:
    checkpoint_dir = folder / "checkpoints"
    ckpt_step = _latest_ckpt_step(checkpoint_dir)
    speed_dir = folder / "speed_test"
    output_path = speed_dir / f"generation_speed_len{length}_kv.json"
    # GPT native KV cache requires prompt length + generated length <= seq_length.
    gpt_runtime_seq_length = max(4096, length + 128)
    command = (
        _torchrun_prefix(DEEPSEEK_PYTHON, master_port)
        + ["scripts/bench/benchmark_gpt_generation_speed.py"]
        + ["--use-mcore-models", "--num-layers", "19"]
        + _base_common_args(seq_length=gpt_runtime_seq_length)
        + [
            "--use-flash-attn",
            "--load",
            str(checkpoint_dir),
            "--ckpt-step",
            str(ckpt_step),
        ]
        + _benchmark_args(
            label=f"{folder.name} len{length} native KV-cache",
            length=length,
            repeats=repeats,
            warmup=warmup,
            output_path=output_path,
        )
    )
    return command, _child_env(use_magi=False)


def _child_env(use_magi: bool) -> dict[str, str]:
    env = os.environ.copy()
    paths = [str(PROJECT_ROOT), MEGATRON_ROOT]
    if use_magi:
        if not MAGI_ROOT:
            raise SystemExit("Set MAGI_ROOT to the MagiAttention checkout (see README, Quickstart)")
        paths.append(MAGI_ROOT)
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    env.setdefault("CUDA_DEVICE_MAX_CONNECTIONS", "1")
    env.setdefault("TORCH_NCCL_AVOID_RECORD_STREAMS", "1")
    env.setdefault("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "1")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    return env


def _run_one(command: list[str], env: dict[str, str], folder: Path, *, dry_run: bool) -> int:
    speed_dir = folder / "speed_test"
    speed_dir.mkdir(parents=True, exist_ok=True)
    command_path = speed_dir / "generation_speed_len2048_kv_command.json"
    log_path = speed_dir / "generation_speed_len2048_kv.log"
    command_path.write_text(json.dumps({"command": command, "env": _logged_env(env)}, indent=2), encoding="utf-8")
    print(f"\n=== {folder} ===", flush=True)
    print(" ".join(shlex.quote(part) for part in command), flush=True)
    if dry_run:
        return 0

    with log_path.open("w", encoding="utf-8") as log_file:
        process = subprocess.Popen(
            command,
            cwd=PROJECT_ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            log_file.write(line)
        return process.wait()


def _logged_env(env: dict[str, str]) -> dict[str, str]:
    keys = [
        "CUDA_VISIBLE_DEVICES",
        "PYTHONPATH",
        "CUDA_DEVICE_MAX_CONNECTIONS",
        "TORCH_NCCL_AVOID_RECORD_STREAMS",
        "NVTE_ALLOW_NONDETERMINISTIC_ALGO",
        "PYTORCH_CUDA_ALLOC_CONF",
    ]
    return {key: env[key] for key in keys if key in env}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--length", type=int, default=2048)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--master-port", type=int, default=6040)
    parser.add_argument("--cuda-visible-devices", default=os.environ.get("CUDA_VISIBLE_DEVICES", "6"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--only",
        action="append",
        default=None,
        help="Run only folders whose path or basename contains this substring. Repeatable.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    _require_paths()
    folders = [PROJECT_ROOT / item for item in DEFAULT_DIFFAR_FOLDERS + DEFAULT_GPT_FOLDERS]
    if args.only:
        folders = [
            folder
            for folder in folders
            if any(token in str(folder) or token in folder.name for token in args.only)
        ]
    if not folders:
        raise ValueError("No folders selected")

    exit_code = 0
    for idx, folder in enumerate(folders):
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(args.cuda_visible_devices)
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.cuda_visible_devices)
        if folder.name.startswith("gpt_"):
            command, child_env = _build_gpt_command(
                folder,
                length=args.length,
                repeats=args.repeats,
                warmup=args.warmup,
                master_port=args.master_port + idx,
            )
        else:
            command, child_env = _build_diffar_command(
                folder,
                length=args.length,
                repeats=args.repeats,
                warmup=args.warmup,
                master_port=args.master_port + idx,
            )
        child_env["CUDA_VISIBLE_DEVICES"] = env["CUDA_VISIBLE_DEVICES"]
        result = _run_one(command, child_env, folder, dry_run=args.dry_run)
        if result != 0:
            exit_code = result
            print(f"FAILED: {folder} exited with {result}", file=sys.stderr, flush=True)
            break
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
