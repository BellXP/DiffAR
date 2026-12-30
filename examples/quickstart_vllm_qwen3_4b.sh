#!/usr/bin/env bash
# Zero-patch vLLM 0.21.0 quickstart for DiffAR v1.2 (Qwen3-4B 31/5, S=16, fuse+cs+ar)
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO}${PYTHONPATH:+:${PYTHONPATH}}"
export VLLM_PLUGINS=diffar
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

MODEL="${MODEL:-Qwen/Qwen3-4B}"
ADAPTER_PATH="${ADAPTER_PATH:-BellXP/DiffAR-Qwen3-4B-Adapter}"
PRESET="${PRESET:-balanced}"          # max-speed | fast | balanced | quality | zero-head
ADAPTIVE_MODE="${ADAPTIVE_MODE:-}"    # optional override: off | age_entropy | refresh_head
ADAPTIVE_TAU="${ADAPTIVE_TAU:-}"      # optional override for preset tau
STRIDE_K="${STRIDE_K:-}"              # optional override: 1 | 4 | 8 | 16
ADAPTIVE_R_MAX="${ADAPTIVE_R_MAX:-8}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-10240}"

ARGS=(
  --model "${MODEL}"
  --adapter-path "${ADAPTER_PATH}"
  --preset "${PRESET}"
  --adaptive-r-max "${ADAPTIVE_R_MAX}"
  --port "${PORT}"
  --max-model-len "${MAX_MODEL_LEN}"
  --generation-config vllm
)
if [[ -n "${STRIDE_K}" ]]; then
  ARGS+=(--stride-k "${STRIDE_K}")
fi
if [[ -n "${ADAPTIVE_MODE}" ]]; then
  ARGS+=(--adaptive-mode "${ADAPTIVE_MODE}")
fi
if [[ -n "${ADAPTIVE_TAU}" ]]; then
  ARGS+=(--adaptive-tau "${ADAPTIVE_TAU}")
fi
if [[ -n "${REFRESH_HEAD_PATH:-}" ]]; then
  ARGS+=(--refresh-head-path "${REFRESH_HEAD_PATH}")
fi
if [[ -n "${REFRESH_POLICY:-}" ]]; then
  ARGS+=(--refresh-policy "${REFRESH_POLICY}")
fi

exec python -m diffar_vllm.cli "${ARGS[@]}" "$@"
