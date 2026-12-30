"""CLI wrapper ``diffar-serve`` injecting all mandatory vLLM 0.21.0 flags for DiffAR v1.2."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence

from .config import (
    ENV_ADAPTER_PATH,
    ENV_ADAPTIVE_MODE,
    ENV_ADAPTIVE_R_MAX,
    ENV_ADAPTIVE_TAU,
    ENV_REFRESH_COALESCE_HOLD,
    ENV_REFRESH_HEAD_PATH,
    ENV_REFRESH_POLICY,
    ENV_STRIDE_K,
    VALID_ADAPTIVE_MODES,
)
from .refresh_head import VALID_REFRESH_POLICIES

PRESETS: dict[str, dict[str, object]] = {
    "max-speed": {"adaptive_mode": "off", "stride_k": 16},
    "fast": {"adaptive_mode": "refresh_head", "adaptive_tau": 0.3},
    "balanced": {"adaptive_mode": "refresh_head", "adaptive_tau": 0.2},
    "quality": {"adaptive_mode": "refresh_head", "adaptive_tau": 0.125},
    "zero-head": {"adaptive_mode": "age_entropy", "adaptive_tau": 0.125},
}


def build_vllm_serve_cmd(argv: Sequence[str] | None = None) -> tuple[list[str], dict[str, str], bool]:
    ap = argparse.ArgumentParser(
        prog="diffar-serve",
        description=(
            "Launch zero-patch vLLM 0.21.0 OpenAI-compatible server for DiffAR v1.2 "
            "with all 7 mandatory engine flags injected automatically. "
            "Any unrecognized flags are forwarded directly to `vllm serve`."
        ),
    )
    ap.add_argument("--model", default="Qwen/Qwen3-4B", help="Base HF model path or repo ID")
    ap.add_argument(
        "--adapter-path",
        default=os.environ.get(ENV_ADAPTER_PATH, ""),
        help=f"DiffAR v1.2 adapter directory or HF Hub repo ID (env: {ENV_ADAPTER_PATH})",
    )
    ap.add_argument(
        "--preset",
        default=None,
        choices=tuple(PRESETS.keys()),
        help=(
            "Named serving preset (overridable by explicit --stride-k / --adaptive-mode / --adaptive-tau): "
            "max-speed (off, k=16), fast (refresh_head, tau=0.3), balanced (refresh_head, tau=0.2), "
            "quality (refresh_head, tau=0.125), zero-head (age_entropy, tau=0.125)."
        ),
    )
    ap.add_argument("--stride-k", type=int, default=None, choices=(1, 4, 8, 16), help="Fixed refresh stride (default: 16)")
    ap.add_argument("--adaptive-mode", default=None, choices=VALID_ADAPTIVE_MODES, help="Adaptive refresh mode (default: off)")
    ap.add_argument("--adaptive-tau", type=float, default=None, help="Adaptive refresh trigger threshold")
    ap.add_argument("--adaptive-r-max", type=int, default=8, help="Max mid-block refreshes per block (default: 8)")
    ap.add_argument("--refresh-head-path", default="", help="Optional path to refresh_head.safetensors")
    ap.add_argument("--refresh-policy", default="", choices=("", *VALID_REFRESH_POLICIES), help="Refresh scoring policy")
    ap.add_argument(
        "--refresh-coalesce-hold",
        type=int,
        default=None,
        help="Bounded-delay refresh coalescing window H_ref in steps (default from config: 3; 0 disables)",
    )
    ap.add_argument("--max-num-batched-tokens", type=int, default=16384)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--dry-run", action="store_true", help="Print resolved command and exit")

    args, extra = ap.parse_known_args(argv)
    if not args.adapter_path:
        ap.error(f"--adapter-path (or {ENV_ADAPTER_PATH}) is required.")

    stride_k: int = 16
    adaptive_mode: str = "off"
    adaptive_tau: float | None = None

    if args.preset is not None:
        preset_cfg = PRESETS[args.preset]
        if "stride_k" in preset_cfg:
            stride_k = int(preset_cfg["stride_k"])  # type: ignore[arg-type]
        if "adaptive_mode" in preset_cfg:
            adaptive_mode = str(preset_cfg["adaptive_mode"])
        if "adaptive_tau" in preset_cfg:
            adaptive_tau = float(preset_cfg["adaptive_tau"])  # type: ignore[arg-type]

    # Explicit CLI flags always override preset defaults.
    if args.adaptive_mode is not None:
        if args.adaptive_mode != adaptive_mode and args.adaptive_tau is None:
            adaptive_tau = None
        adaptive_mode = args.adaptive_mode
    if args.stride_k is not None:
        stride_k = args.stride_k
    if args.adaptive_tau is not None:
        adaptive_tau = args.adaptive_tau

    diffar_cfg: dict[str, object] = {
        "adapter_path": args.adapter_path,
        "stride_k": stride_k,
        "adaptive_mode": adaptive_mode,
        "adaptive_r_max": args.adaptive_r_max,
    }
    if adaptive_tau is not None:
        diffar_cfg["adaptive_tau"] = adaptive_tau
    if args.refresh_head_path:
        diffar_cfg["refresh_head_path"] = args.refresh_head_path
    if args.refresh_policy:
        diffar_cfg["refresh_policy"] = args.refresh_policy
    if args.refresh_coalesce_hold is not None:
        diffar_cfg["refresh_coalesce_hold_steps"] = args.refresh_coalesce_hold

    cmd = [
        "vllm",
        "serve",
        args.model,
        "--dtype",
        args.dtype,
        "--block-size",
        "16",
        "--no-enable-prefix-caching",
        "--no-enable-chunked-prefill",
        "--disable-cascade-attn",
        "--no-async-scheduling",
        "--enforce-eager",
        "--max-num-batched-tokens",
        str(args.max_num_batched_tokens),
        "--hf-overrides",
        json.dumps({"architectures": ["DiffARQwen3ForCausalLM"]}),
        "--additional-config",
        json.dumps({"diffar": diffar_cfg}),
        *extra,
    ]

    env = os.environ.copy()
    env["VLLM_PLUGINS"] = "diffar"
    env[ENV_ADAPTER_PATH] = args.adapter_path
    env[ENV_STRIDE_K] = str(stride_k)
    env[ENV_ADAPTIVE_MODE] = adaptive_mode
    env[ENV_ADAPTIVE_R_MAX] = str(args.adaptive_r_max)
    if adaptive_tau is not None:
        env[ENV_ADAPTIVE_TAU] = str(adaptive_tau)
    if args.refresh_head_path:
        env[ENV_REFRESH_HEAD_PATH] = args.refresh_head_path
    if args.refresh_policy:
        env[ENV_REFRESH_POLICY] = args.refresh_policy
    if args.refresh_coalesce_hold is not None:
        env[ENV_REFRESH_COALESCE_HOLD] = str(args.refresh_coalesce_hold)

    return cmd, env, bool(args.dry_run)


def main(argv: Sequence[str] | None = None) -> int:
    cmd, env, dry_run = build_vllm_serve_cmd(argv)
    if dry_run:
        print("VLLM_PLUGINS=diffar", end=" ")
        print(" ".join(json.dumps(c) if any(ch in c for ch in " {}\"'[]") else c for c in cmd))
        return 0
    os.execvpe(cmd[0], cmd, env)
    return 0


if __name__ == "__main__":
    sys.exit(main())
