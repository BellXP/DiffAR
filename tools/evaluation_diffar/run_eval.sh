#!/bin/bash
# ==============================================================================
# Unified DiffAR evaluation entry point.
#
# Orchestrates DiffAR checkpoint discovery, task selection, in-process lm-eval
# tasks, optional generation-server tasks, and result summaries.
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_EVAL_LIB_DIR="${SCRIPT_DIR}/lib/run_eval"

source "${RUN_EVAL_LIB_DIR}/paths.sh"
source "${RUN_EVAL_LIB_DIR}/models.sh"
source "${RUN_EVAL_LIB_DIR}/tasks.sh"
source "${RUN_EVAL_LIB_DIR}/servers.sh"
source "${RUN_EVAL_LIB_DIR}/evaluation.sh"
source "${RUN_EVAL_LIB_DIR}/summary.sh"

PROJECT_ROOT="${PROJECT_ROOT:-}"
VENV_PATH="${VENV_PATH:-${VENV_ROOT:-}}"
MEGATRON_ROOT="${MEGATRON_ROOT:-${MEGATRON_PATH:-${PROJECT_ROOT}/third_party/Megatron-LM}}"
EMERGING_OPTIMIZERS_ROOT="${EMERGING_OPTIMIZERS_ROOT:-${PROJECT_ROOT}/third_party/Emerging-Optimizers}"
RESULTS_ROOT="${RESULTS_ROOT:-${SCRIPT_DIR}/results}"
GLOBAL_DEFAULT_SUITES="${GLOBAL_DEFAULT_SUITES:-default}"

ARG_EXP_PATHS=""
ARG_ITERS=""
ARG_GPUS="0,1,2,3,4,5,6,7"
ARG_TASKS=""
ARG_TASK_SUITES=""
ARG_LIMIT="${LM_EVAL_LIMIT:-}"
BASE_PORT="${BASE_PORT:-5016}"
SKIP_RESULTS_UPDATE=false
DRY_RUN_ONLY=false

usage() {
    cat <<EOF
Usage:
  bash run_eval.sh [OPTIONS]

Options:
  --exp-path PATH[,PATH...]           Experiment dir(s), or checkpoint dir(s). Required.
  --iters ITER[,ITER...]              Iterations to evaluate. Defaults to latest tracker.
  --gpus GPU[,GPU...]                 GPU ids. Default: ${ARG_GPUS}
  --tasks TASK[,TASK...]              Explicit tasks; uses batch sizes from all.yaml.
  --task-subsets NAME_OR_YAML[...]    Run task subset YAML(s). Default: ${GLOBAL_DEFAULT_SUITES}
  --task-registry YAML                Task registry YAML. Default: tools/evaluation_diffar/tasks/registry.yaml
  --base-port PORT                    First DiffAR generation-server port. Default: ${BASE_PORT}
  --limit N|none                      lm-eval sample limit. Default: LM_EVAL_LIMIT or none.
  --dry-run                           Parse and print the plan, then exit.
  --skip-results-update               Do not rewrite EVALUATION_RESULTS.md.
  -h, --help                          Show this help.

Useful environment variables:
  PROJECT_ROOT=${PROJECT_ROOT}
  VENV_PATH=${VENV_PATH}
  MEGATRON_ROOT=${MEGATRON_ROOT}
  RESULTS_ROOT=${RESULTS_ROOT}
  TASK_REGISTRY_YAML=/path/to/registry.yaml
  TASK_SUBSETS_DIR=/path/to/subsets
EOF
}

parse_args() {
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --exp-path|--experiment-path|--experiment-paths)
                ARG_EXP_PATHS="$2"
                shift 2
                ;;
            --iters)
                ARG_ITERS="$2"
                shift 2
                ;;
            --gpus)
                ARG_GPUS="$2"
                shift 2
                ;;
            --tasks)
                ARG_TASKS="$2"
                shift 2
                ;;
            --task-subsets|--task-suites)
                ARG_TASK_SUITES="$2"
                shift 2
                ;;
            --task-registry)
                TASK_REGISTRY_YAML="$2"
                shift 2
                ;;
            --base-port)
                BASE_PORT="$2"
                shift 2
                ;;
            --limit)
                ARG_LIMIT="$2"
                shift 2
                ;;
            --dry-run)
                DRY_RUN_ONLY=true
                shift
                ;;
            --skip-results-update|--skip-readme-update)
                SKIP_RESULTS_UPDATE=true
                shift
                ;;
            -h|--help)
                usage
                exit 0
                ;;
            *)
                echo "ERROR: Unknown argument: $1" >&2
                usage >&2
                exit 1
                ;;
        esac
    done
}

validate_environment() {
    : "${PROJECT_ROOT:?Set PROJECT_ROOT to the DiffAR repository checkout (see README, Quickstart)}"
    : "${VENV_PATH:?Set VENV_PATH to the Python virtual environment (see README, Quickstart)}"
    : "${MEGATRON_ROOT:?Set MEGATRON_ROOT to the Megatron-LM checkout (see README, Quickstart)}"
    if [[ ! -d "${PROJECT_ROOT}" ]]; then
        echo "ERROR: PROJECT_ROOT not found: ${PROJECT_ROOT}" >&2
        exit 1
    fi
    if [[ ! -f "${PROJECT_ROOT}/megatron_diffar/lm_eval_adapter.py" ]]; then
        echo "ERROR: missing megatron_diffar/lm_eval_adapter.py under ${PROJECT_ROOT}" >&2
        exit 1
    fi
    if [[ ! -d "${VENV_PATH}" ]]; then
        echo "ERROR: virtual environment not found: ${VENV_PATH}" >&2
        exit 1
    fi
    if [[ ! -f "${MEGATRON_ROOT}/pretrain_gpt.py" ]]; then
        echo "ERROR: Megatron root invalid: ${MEGATRON_ROOT}" >&2
        exit 1
    fi
}

configure_runtime_env() {
    source "${VENV_PATH}/bin/activate"
    export PYTHONPATH="${PROJECT_ROOT}:${MEGATRON_ROOT}:${PYTHONPATH:-}"
    if [[ -d "${EMERGING_OPTIMIZERS_ROOT}" ]]; then
        export PYTHONPATH="${EMERGING_OPTIMIZERS_ROOT}:${PYTHONPATH}"
    fi
    : "${HF_HOME:?Set HF_HOME to the Hugging Face cache (see README, Quickstart)}"
    export HF_HOME
    export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
    export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
    local deepseek_hf_cache local_deepseek_tokenizer_snapshot
    deepseek_hf_cache="${DEEPSEEK_HF_CACHE:-${HF_HUB_CACHE}}"
    local_deepseek_tokenizer_snapshot="${LOCAL_DEEPSEEK_TOKENIZER_SNAPSHOT:-${deepseek_hf_cache}/models--deepseek-ai--DeepSeek-V3/snapshots/e815299b0bcbac849fa540c768ef21845365c9eb}"
    if [[ -z "${TOKENIZER_MODEL:-}" && -d "${local_deepseek_tokenizer_snapshot}" ]]; then
        export TOKENIZER_MODEL="${local_deepseek_tokenizer_snapshot}"
    fi
    export TORCH_NCCL_AVOID_RECORD_STREAMS="${TORCH_NCCL_AVOID_RECORD_STREAMS:-1}"
    export NVTE_ALLOW_NONDETERMINISTIC_ALGO="${NVTE_ALLOW_NONDETERMINISTIC_ALGO:-1}"
    export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
    export NCCL_NVLS_ENABLE="${NCCL_NVLS_ENABLE:-0}"
    export PYTHONWARNINGS="${PYTHONWARNINGS:-ignore}"
    export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-1}"
    export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-eth0}"
    export HF_ALLOW_CODE_EVAL=1
    export LM_EVAL_CONFIRM_RUN_UNSAFE_CODE="${LM_EVAL_CONFIRM_RUN_UNSAFE_CODE:-1}"
}

main() {
    parse_args "$@"
    validate_environment
    configure_runtime_env

    IFS=',' read -ra GPU_IDS <<< "${ARG_GPUS}"
    NUM_GPUS=${#GPU_IDS[@]}
    if [[ ${NUM_GPUS} -eq 0 ]]; then
        echo "ERROR: --gpus must contain at least one GPU id." >&2
        exit 1
    fi

    init_model_registry
    init_task_registry
    resolve_models
    resolve_iterations
    resolve_tasks
    print_plan
    if ${DRY_RUN_ONLY}; then
        echo "[run_eval] Dry run complete. No eval work started."
        exit 0
    fi

    mkdir -p "${RESULTS_ROOT}"
    trap cleanup_servers EXIT
    run_evaluation_tasks
    update_results_doc
    print_results_summary
}

main "$@"
