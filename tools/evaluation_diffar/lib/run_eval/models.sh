#!/bin/bash

set -euo pipefail

init_model_registry() {
    declare -gA EXPERIMENT_PATH_BY_NAME=()
    declare -gA CHECKPOINT_PATH_BY_NAME=()
    declare -ga EXPERIMENT_NAMES=()
    declare -ga ITERATIONS=()
}

resolve_models() {
    EXPERIMENT_NAMES=()

    if [[ -z "${ARG_EXP_PATHS}" ]]; then
        echo "ERROR: --exp-path is required." >&2
        exit 1
    fi

    IFS=',' read -ra REQUESTED_EXPERIMENT_PATHS <<< "${ARG_EXP_PATHS}"
    local experiment_path
    for experiment_path in "${REQUESTED_EXPERIMENT_PATHS[@]}"; do
        experiment_path="$(echo "${experiment_path}" | xargs)"
        [[ -z "${experiment_path}" ]] && continue
        if [[ ! -d "${experiment_path}" ]]; then
            echo "ERROR: experiment path not found: ${experiment_path}" >&2
            exit 1
        fi

        local experiment_dir experiment_name checkpoint_dir
        experiment_dir="$(get_experiment_dir "${experiment_path}")"
        experiment_name="$(basename "${experiment_dir}")"
        checkpoint_dir="$(normalize_checkpoint_dir "${experiment_path}")"
        if [[ ! -d "${checkpoint_dir}" ]]; then
            echo "ERROR: checkpoint directory not found: ${checkpoint_dir}" >&2
            exit 1
        fi

        EXPERIMENT_NAMES+=("${experiment_name}")
        EXPERIMENT_PATH_BY_NAME["${experiment_name}"]="${experiment_dir}"
        CHECKPOINT_PATH_BY_NAME["${experiment_name}"]="${checkpoint_dir}"
    done

    if [[ ${#EXPERIMENT_NAMES[@]} -eq 0 ]]; then
        echo "ERROR: --exp-path did not contain any experiment directories." >&2
        exit 1
    fi
}

get_model_config() {
    local name="$1"

    if [[ -z "${EXPERIMENT_PATH_BY_NAME[$name]+_}" ]]; then
        echo "ERROR: unknown experiment: ${name}" >&2
        exit 1
    fi
    _EXPERIMENT_DIR="${EXPERIMENT_PATH_BY_NAME[$name]}"
    _CHECKPOINT_DIR="${CHECKPOINT_PATH_BY_NAME[$name]}"
}

resolve_iterations() {
    if [[ -n "${ARG_ITERS}" ]]; then
        IFS=',' read -ra ITERATIONS <<< "${ARG_ITERS}"
        return 0
    fi

    local first_name tracker
    first_name="${EXPERIMENT_NAMES[0]}"
    get_model_config "${first_name}"
    tracker="${_CHECKPOINT_DIR}/latest_checkpointed_iteration.txt"
    if [[ ! -f "${tracker}" ]]; then
        echo "ERROR: --iters not provided and missing tracker file: ${tracker}" >&2
        exit 1
    fi
    ITERATIONS=("$(tr -d '[:space:]' < "${tracker}")")
}

validate_checkpoint_iteration() {
    local checkpoint_dir="$1"
    local iteration="$2"
    python3 "${SCRIPT_DIR}/lib/diffar_checkpoint_env.py" \
        --checkpoint-path "${checkpoint_dir}" \
        --iteration "${iteration}" \
        --format env >/dev/null
}
