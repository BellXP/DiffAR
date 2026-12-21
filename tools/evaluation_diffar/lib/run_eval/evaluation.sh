#!/bin/bash

set -euo pipefail

_json_value() {
    local json="$1"
    local key="$2"
    python3 -c 'import json, sys; data=json.loads(sys.argv[1]); value=data.get(sys.argv[2]); print("" if value is None else value)' "${json}" "${key}"
}

run_inprocess_task() {
    local checkpoint_dir="$1"
    local experiment_dir="$2"
    local iteration="$3"
    local task_name="$4"
    local num_fewshot="$5"
    local task_batch_size="$6"
    local request_type="$7"
    local gen_kwargs_json="$8"
    local task_output="$9"

    local eval_script="${PROJECT_ROOT}/scripts/eval/eval_diffar_muon_deepseek_v2_lite_alltoall_dolma3.sh"
    if [[ ! -f "${eval_script}" ]]; then
        echo "ERROR: missing DiffAR eval script: ${eval_script}" >&2
        exit 1
    fi

    local lm_eval_gen_max_tokens="${LM_EVAL_GEN_MAX_TOKENS:-512}"
    if [[ "${gen_kwargs_json}" != "{}" ]]; then
        local maybe_max
        maybe_max="$(_json_value "${gen_kwargs_json}" "max_gen_toks")"
        if [[ -n "${maybe_max}" ]]; then
            lm_eval_gen_max_tokens="${maybe_max}"
        fi
    fi

    CUDA_VISIBLE_DEVICES="${ARG_GPUS}" \
    PROJECT_ROOT="${PROJECT_ROOT}" \
    VENV_PATH="${VENV_PATH}" \
    MEGATRON_ROOT="${MEGATRON_ROOT}" \
    EMERGING_OPTIMIZERS_ROOT="${EMERGING_OPTIMIZERS_ROOT}" \
    OUTPUT_ROOT="${experiment_dir}" \
    CHECKPOINT_PATH="${checkpoint_dir}" \
    CHECKPOINT_ITER="${iteration}" \
    DP_SIZE="${EVAL_DP_SIZE:-${NUM_GPUS}}" \
    HOST_GPU_NUM="${HOST_GPU_NUM:-${NUM_GPUS}}" \
    TASKS="${task_name}" \
    NUM_FEWSHOT="${num_fewshot}" \
    LM_EVAL_BATCH_SIZE="${task_batch_size}" \
    LM_EVAL_REQUEST_TYPE="${request_type}" \
    LM_EVAL_LIMIT="${ARG_LIMIT:-${LM_EVAL_LIMIT:-none}}" \
    LM_EVAL_GEN_MAX_TOKENS="${lm_eval_gen_max_tokens}" \
    LM_EVAL_CACHE_PATH="${LM_EVAL_CACHE_PATH:-none}" \
    LM_EVAL_CACHE_REQUESTS="${LM_EVAL_CACHE_REQUESTS:-false}" \
    LM_EVAL_BOOTSTRAP_ITERS="${LM_EVAL_BOOTSTRAP_ITERS:-${BOOTSTRAP_ITERS:-0}}" \
    RESULTS_DIR="${task_output}" \
    RESULTS_PATH="${task_output}/results.json" \
    LOG_FILE="${task_output}/eval.log" \
    bash "${eval_script}"
}

run_server_task() {
    local task_name="$1"
    local num_fewshot="$2"
    local task_batch_size="$3"
    local request_type="$4"
    local gen_kwargs_json="$5"
    local task_output="$6"

    if [[ "${request_type}" != "generate" ]]; then
        echo "ERROR: runner=diffar_server only supports generate tasks, got ${request_type} for ${task_name}" >&2
        exit 1
    fi

    python3 "${SCRIPT_DIR}/lib/eval_streaming_diffar.py" \
        --task "${task_name}" \
        --num_fewshot "${num_fewshot}" \
        --batch_size "${task_batch_size}" \
        --base_url "http://127.0.0.1:${BASE_PORT}/completions" \
        --num_servers "${NUM_GPUS}" \
        --tokenizer "${TOKENIZER_MODEL:-${TOKENIZER:-deepseek-ai/DeepSeek-V3}}" \
        --output_dir "${task_output}" \
        --limit "${ARG_LIMIT:-${LM_EVAL_LIMIT:-none}}" \
        --gen_kwargs "${gen_kwargs_json}"
}

run_evaluation_tasks() {
    echo "=== Phase 1: Evaluation ==="
    echo ""

    local total_start
    total_start="$(date +%s)"
    local current_server_key=""

    for iteration in "${ITERATIONS[@]}"; do
        local iter_tag
        iter_tag="$(printf 'iter_%07d' "${iteration}")"

        echo ""
        echo "################################################################"
        echo "# Iteration: ${iter_tag}"
        echo "################################################################"

        for name in "${EXPERIMENT_NAMES[@]}"; do
            get_model_config "${name}"
            validate_checkpoint_iteration "${_CHECKPOINT_DIR}" "${iteration}"

            local output_dir
            output_dir="${RESULTS_ROOT}/${name}/${iter_tag}"

            local entry task_name
            for entry in "${TASKS[@]}"; do
                local num_fewshot task_batch_size task_runner request_type gen_kwargs_json task_display_name task_metric
                IFS=$'\t' read -r task_name num_fewshot task_batch_size task_runner request_type gen_kwargs_json task_display_name task_metric <<< "${entry}"
                local task_output="${output_dir}/${task_name}"
                if [[ -f "${task_output}/results.json" ]]; then
                    echo "[eval] SKIP ${task_name} for ${name} / ${iter_tag}"
                    continue
                fi

                mkdir -p "${task_output}"
                echo ""
                echo "============================================="
                echo "[$(date '+%H:%M:%S')] ${task_name} | ${name} / ${iter_tag}"
                echo "  runner=${task_runner}  type=${request_type}  fewshot=${num_fewshot}  bs=${task_batch_size}"
                if [[ -n "${task_metric}" ]]; then
                    echo "  metric=${task_metric}"
                fi
                echo "============================================="

                local task_start task_end
                task_start="$(date +%s)"
                if [[ "${task_runner}" == "diffar_inprocess" ]]; then
                    if run_inprocess_task "${_CHECKPOINT_DIR}" "${_EXPERIMENT_DIR}" "${iteration}" "${task_name}" "${num_fewshot}" "${task_batch_size}" "${request_type}" "${gen_kwargs_json}" "${task_output}"; then
                        task_end="$(date +%s)"
                        echo "[eval] ${task_name} completed in $(( task_end - task_start ))s"
                    else
                        task_end="$(date +%s)"
                        echo "[eval] ${task_name} FAILED after $(( task_end - task_start ))s (continuing)"
                    fi
                elif [[ "${task_runner}" == "diffar_server" ]]; then
                    local server_key="${_CHECKPOINT_DIR}:${iteration}"
                    if [[ "${current_server_key}" != "${server_key}" ]]; then
                        start_servers "${_CHECKPOINT_DIR}" "${iteration}"
                        current_server_key="${server_key}"
                    fi
                    if run_server_task "${task_name}" "${num_fewshot}" "${task_batch_size}" "${request_type}" "${gen_kwargs_json}" "${task_output}" 2>&1 | tee "${task_output}/eval.log"; then
                        task_end="$(date +%s)"
                        echo "[eval] ${task_name} completed in $(( task_end - task_start ))s"
                    else
                        task_end="$(date +%s)"
                        echo "[eval] ${task_name} FAILED after $(( task_end - task_start ))s (continuing)"
                    fi
                else
                    echo "ERROR: unsupported task runner '${task_runner}' for ${task_name}" >&2
                    exit 1
                fi
            done
        done
    done

    cleanup_servers
    trap - EXIT

    local total_end
    total_end="$(date +%s)"
    echo ""
    echo "################################################################"
    echo "# Evaluation complete in $(( total_end - total_start ))s"
    echo "################################################################"
}

update_results_doc() {
    echo ""
    if ${SKIP_RESULTS_UPDATE}; then
        echo "=== Phase 2: Skipping results doc update ==="
        return 0
    fi

    echo "=== Phase 2: Updating results doc ==="
    python3 "${SCRIPT_DIR}/update_results_doc.py" \
        --results-root "${RESULTS_ROOT}" \
        --tasks-json "$(printf '%s\n' "${TASKS[@]}" | python3 -c 'import json, sys; print(json.dumps([line.rstrip("\n").split("\t") for line in sys.stdin if line.strip()]))')" \
        --experiments "$(IFS=,; echo "${EXPERIMENT_NAMES[*]}")" \
        --iterations "$(IFS=,; echo "${ITERATIONS[*]}")"
}
