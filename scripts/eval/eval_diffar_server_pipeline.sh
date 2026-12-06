#!/usr/bin/env bash
set -euo pipefail

# Thin wrapper for the unified DiffAR evaluation pipeline. It preserves the
# existing DeepSeek-lite Dolma3 defaults and delegates orchestration to
# tools/evaluation_diffar/run_eval.sh.

PROJECT_ROOT="${PROJECT_ROOT:-}"
: "${PROJECT_ROOT:?Set PROJECT_ROOT to the DiffAR repository checkout (see README, Quickstart)}"
VENV_PATH="${VENV_PATH:-${VENV_ROOT:-}}"
: "${VENV_PATH:?Set VENV_PATH to the Python virtual environment (see README, Quickstart)}"
MEGATRON_ROOT="${MEGATRON_ROOT:-${MEGATRON_PATH:-${PROJECT_ROOT}/third_party/Megatron-LM}}"
: "${MEGATRON_ROOT:?Set MEGATRON_ROOT to the Megatron-LM checkout (see README, Quickstart)}"
EMERGING_OPTIMIZERS_ROOT="${EMERGING_OPTIMIZERS_ROOT:-${PROJECT_ROOT}/third_party/Emerging-Optimizers}"

if [[ -n "${CHECKPOINT_PATH:-${CHECKPOINT_ROOT:-}}" && -z "${OUTPUT_ROOT:-${MODEL_DIR:-}}" ]]; then
    CHECKPOINT_PATH="${CHECKPOINT_PATH:-${CHECKPOINT_ROOT}}"
    OUTPUT_ROOT="$(cd "$(dirname "${CHECKPOINT_PATH}")" && pwd)"
else
    OUTPUT_ROOT="${OUTPUT_ROOT:-${MODEL_DIR:-${PROJECT_ROOT}/out/diffar_deepseek_v2_lite_alltoall_dolma3}}"
    CHECKPOINT_PATH="${CHECKPOINT_PATH:-${CHECKPOINT_ROOT:-${OUTPUT_ROOT}/checkpoints}}"
fi
RESULTS_ROOT="${RESULTS_ROOT:-${OUTPUT_ROOT}/evaluation_diffar}"

HF_HOME="${HF_HOME:-${HF_HUB_CACHE:+$(dirname "${HF_HUB_CACHE}")}}"
: "${HF_HOME:?Set HF_HOME to the Hugging Face cache (see README, Quickstart)}"
export HF_HOME
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"

DEEPSEEK_HF_CACHE="${DEEPSEEK_HF_CACHE:-${HF_HUB_CACHE}}"
LOCAL_DEEPSEEK_TOKENIZER_SNAPSHOT="${LOCAL_DEEPSEEK_TOKENIZER_SNAPSHOT:-${DEEPSEEK_HF_CACHE}/models--deepseek-ai--DeepSeek-V3/snapshots/e815299b0bcbac849fa540c768ef21845365c9eb}"
if [[ -z "${TOKENIZER_MODEL:-}" && -d "${LOCAL_DEEPSEEK_TOKENIZER_SNAPSHOT}" ]]; then
    TOKENIZER_MODEL="${LOCAL_DEEPSEEK_TOKENIZER_SNAPSHOT}"
fi

LM_EVAL_HF_OFFLINE="${LM_EVAL_HF_OFFLINE:-${HF_OFFLINE:-1}}"
if [[ "${LM_EVAL_HF_OFFLINE}" == "1" ]]; then
    export HF_HUB_OFFLINE=1
    export HF_DATASETS_OFFLINE=1
    export TRANSFORMERS_OFFLINE=1
fi
export HF_ALLOW_CODE_EVAL=1
export LM_EVAL_CONFIRM_RUN_UNSAFE_CODE="${LM_EVAL_CONFIRM_RUN_UNSAFE_CODE:-1}"

if [[ ! -d "${CHECKPOINT_PATH}" ]]; then
    echo "Checkpoint root not found: ${CHECKPOINT_PATH}" >&2
    exit 1
fi

ARGS=(
    --exp-path "${CHECKPOINT_PATH}"
    --gpus "${GPUS:-${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}}"
)

if [[ -n "${CHECKPOINT_ITER:-${CKPT_STEP:-}}" ]]; then
    ARGS+=(--iters "${CHECKPOINT_ITER:-${CKPT_STEP:-}}")
fi
if [[ -n "${TASKS:-}" ]]; then
    ARGS+=(--tasks "${TASKS}")
else
    ARGS+=(--task-subsets "${TASK_SUBSETS:-${TASK_SUITES:-default}}")
fi
if [[ -n "${LM_EVAL_LIMIT:-${LIMIT:-}}" ]]; then
    ARGS+=(--limit "${LM_EVAL_LIMIT:-${LIMIT:-}}")
fi
if [[ -n "${BASE_PORT:-}" ]]; then
    ARGS+=(--base-port "${BASE_PORT}")
fi
if [[ "${DRY_RUN:-0}" == "1" ]]; then
    ARGS+=(--dry-run)
fi
if [[ "${SKIP_RESULTS_UPDATE:-0}" == "1" ]]; then
    ARGS+=(--skip-results-update)
fi

export PROJECT_ROOT VENV_PATH MEGATRON_ROOT EMERGING_OPTIMIZERS_ROOT RESULTS_ROOT TOKENIZER_MODEL

exec bash "${PROJECT_ROOT}/tools/evaluation_diffar/run_eval.sh" "${ARGS[@]}" "$@"
