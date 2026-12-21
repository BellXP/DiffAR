#!/bin/bash

set -euo pipefail

init_task_registry() {
    TASK_REGISTRY_YAML="${TASK_REGISTRY_YAML:-${SCRIPT_DIR}/tasks/registry.yaml}"
    TASK_SUBSETS_DIR="${TASK_SUBSETS_DIR:-${SCRIPT_DIR}/tasks/subsets}"
    declare -ga TASKS=()
    declare -ga RESOLVED_TASK_NAMES=()
}

resolve_subset_path() {
    local subset="$1"
    if [[ -f "${subset}" ]]; then
        echo "${subset}"
        return 0
    fi
    if [[ -f "${TASK_SUBSETS_DIR}/${subset}.yaml" ]]; then
        echo "${TASK_SUBSETS_DIR}/${subset}.yaml"
        return 0
    fi
    echo "ERROR: Unknown task subset '${subset}'. Expected a file path or ${TASK_SUBSETS_DIR}/<name>.yaml" >&2
    exit 1
}

resolve_task_subset_paths() {
    local suites="${ARG_TASK_SUITES}"
    if [[ -n "${ARG_TASKS}" && -n "${ARG_TASK_SUITES}" ]]; then
        echo "ERROR: --tasks and --task-subsets are mutually exclusive." >&2
        exit 1
    fi
    if [[ -n "${ARG_TASKS}" ]]; then
        suites="all"
    fi
    if [[ -z "${suites}" ]]; then
        suites="${GLOBAL_DEFAULT_SUITES}"
    fi

    TASK_SUBSET_PATHS=()
    local suite subset_path
    IFS=',' read -ra REQUESTED_SUITES <<< "${suites}"
    for suite in "${REQUESTED_SUITES[@]}"; do
        suite="$(echo "${suite}" | xargs)"
        [[ -z "${suite}" ]] && continue
        subset_path="$(resolve_subset_path "${suite}")"
        TASK_SUBSET_PATHS+=("${subset_path}")
    done
}

resolve_tasks() {
    if [[ ! -f "${TASK_REGISTRY_YAML}" ]]; then
        echo "ERROR: Task registry not found: ${TASK_REGISTRY_YAML}" >&2
        exit 1
    fi

    TASKS=()
    RESOLVED_TASK_NAMES=()
    resolve_task_subset_paths

    local loader_args=("--registry" "${TASK_REGISTRY_YAML}" "--tasks" "${ARG_TASKS}")
    local subset_path
    for subset_path in "${TASK_SUBSET_PATHS[@]}"; do
        loader_args+=("--subset" "${subset_path}")
    done

    local line task_name
    while IFS= read -r line; do
        [[ -z "${line}" ]] && continue
        TASKS+=("${line}")
        IFS=$'\t' read -r task_name _ <<< "${line}"
        RESOLVED_TASK_NAMES+=("${task_name}")
    done < <(python3 "${RUN_EVAL_LIB_DIR}/load_tasks.py" "${loader_args[@]}")

    if [[ ${#TASKS[@]} -eq 0 ]]; then
        echo "ERROR: no enabled tasks resolved." >&2
        exit 1
    fi
}
