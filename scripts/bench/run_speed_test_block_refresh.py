#!/usr/bin/env python
"""Run the Prefix+CS+AR (prefix+cs+ar) length-2048
KV-cache speed test for the two paper 1B checkpoints.

Mirrors run_speed_test_matrix.py (same directory) (same arg list, same env, same
protocol: 2048-token generation, 4-token prompt "Who are you?", KV cache both
sides, single GPU) but targets the block-refresh KV-cached sampler implemented in
scripts/bench/benchmark_diffar_generation_speed_cached.py and writes distinct output
files (generation_speed_len2048_kv_block_refresh.*) so nothing existing is touched.

Paper variants (verified against paper/data.json CTF-k1 evals @ iter 47684):
  * 9/10 Prefix+CS+AR (2:1)      -> out/diffar_1b_e9d10_s128_prefix-cs-ar_w2c1n
                                    (hellaswag acc_norm 53.43 = prefix-cs-ar_w2c1n)
  * 14/5 Prefix+CS+AR (0.5:0.5)  -> out/diffar_e14d5_s128_prefix-cs-ar_w1c1n
                                    (hellaswag acc_norm 51.44 = prefix-cs-ar_w1c1n)
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

from run_speed_test_matrix import (
    DEEPSEEK_PYTHON,
    MAGI_PYTHON,
    MAGI_ROOT,
    MEGATRON_ROOT,
    PROJECT_ROOT,
    TOKENIZER_MODEL,
    _base_common_args,
    _latest_ckpt_step,
    _logged_env,
    _torchrun_prefix,
)

BLOCK_REFRESH_FOLDERS = [
    # (folder, encoder layers, decoder layers)
    ("out/diffar_1b_e9d10_s128_prefix-cs-ar_w2c1n", 9, 10),
    ("out/diffar_e14d5_s128_prefix-cs-ar_w1c1n", 14, 5),
]

OUTPUT_SUFFIX = "_block_refresh"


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


def _build_block_refresh_command(
    folder: Path,
    *,
    encoder_layers: int,
    decoder_layers: int,
    length: int,
    repeats: int,
    warmup: int,
    master_port: int,
) -> tuple[list[str], dict[str, str]]:
    checkpoint_dir = folder / "checkpoints"
    ckpt_step = _latest_ckpt_step(checkpoint_dir)
    speed_dir = folder / "speed_test"
    output_path = speed_dir / f"generation_speed_len{length}_kv{OUTPUT_SUFFIX}.json"
    validation_path = speed_dir / f"generation_speed_len{length}_kv{OUTPUT_SUFFIX}_validation.json"

    command = (
        _torchrun_prefix(MAGI_PYTHON, master_port)
        + ["scripts/bench/benchmark_diffar_generation_speed_cached.py"]
        + [
            "--encoder-num-layers",
            str(encoder_layers),
            "--decoder-num-layers",
            str(decoder_layers),
        ]
        + _base_common_args(seq_length=2048)
        + [
            "--diffar-block-size",
            "128",
            "--diffar-mask-token-id",
            "32000",
            "--diffar-attention-backend",
            "magi",
            "--diffar-decoder-conditioning",
            "prefix+cs+ar",
            "--diffar-clean-compression",
            "none",
            "--diffar-clean-compression-rate",
            "1",
            "--diffar-clean-qformer-num-layers",
            "1",
            "--diffar-refresh-mode",
            "block",
            "--load",
            str(checkpoint_dir),
            "--ckpt-step",
            str(ckpt_step),
            "--validate-cached",
            "--validation-prompt-lengths",
            "4,32,128",
            "--validation-new-tokens",
            "256",
            "--validation-output-path",
            str(validation_path),
            "--benchmark-label",
            f"{folder.name} len{length} all KV-cache block refresh",
            "--benchmark-lengths",
            str(length),
            "--benchmark-repeats",
            str(repeats),
            "--benchmark-warmup",
            str(warmup),
            "--benchmark-use-kv-cache",
            "--benchmark-output-path",
            str(output_path),
            "--benchmark-use-encoder-kv-cache",
        ]
    )
    return command, _child_env(use_magi=True)


def _run_one(command: list[str], env: dict[str, str], folder: Path, *, dry_run: bool) -> int:
    speed_dir = folder / "speed_test"
    speed_dir.mkdir(parents=True, exist_ok=True)
    command_path = speed_dir / f"generation_speed_len2048_kv{OUTPUT_SUFFIX}_command.json"
    log_path = speed_dir / f"generation_speed_len2048_kv{OUTPUT_SUFFIX}.log"
    command_path.write_text(
        json.dumps({"command": command, "env": _logged_env(env)}, indent=2), encoding="utf-8"
    )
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


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--length", type=int, default=2048)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--master-port", type=int, default=6240)
    parser.add_argument(
        "--cuda-visible-devices", default=os.environ.get("CUDA_VISIBLE_DEVICES", "6")
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--only",
        action="append",
        default=None,
        help="Run only folders whose path or basename contains this substring.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    selected = list(BLOCK_REFRESH_FOLDERS)
    if args.only:
        selected = [
            item for item in selected if any(token in item[0] for token in args.only)
        ]
    if not selected:
        raise ValueError("No folders selected")

    exit_code = 0
    for idx, (folder_name, enc, dec) in enumerate(selected):
        folder = PROJECT_ROOT / folder_name
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.cuda_visible_devices)
        command, child_env = _build_block_refresh_command(
            folder,
            encoder_layers=enc,
            decoder_layers=dec,
            length=args.length,
            repeats=args.repeats,
            warmup=args.warmup,
            master_port=args.master_port + idx,
        )
        child_env["CUDA_VISIBLE_DEVICES"] = str(args.cuda_visible_devices)
        result = _run_one(command, child_env, folder, dry_run=args.dry_run)
        if result != 0:
            exit_code = result
            print(f"FAILED: {folder} exited with {result}", file=sys.stderr, flush=True)
            break
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
