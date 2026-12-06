#!/bin/bash

set -euo pipefail

print_plan() {
    echo "=== DiffAR Evaluation Plan ==="
    echo "  iterations: ${ITERATIONS[*]}"
    echo "  project_root: ${PROJECT_ROOT}"
    echo "  megatron_root: ${MEGATRON_ROOT}"
    echo "  experiments:"
    local name iteration
    for name in "${EXPERIMENT_NAMES[@]}"; do
        get_model_config "${name}"
        echo "    - ${name}"
        echo "      exp_path: ${_EXPERIMENT_DIR}"
        echo "      checkpoints: ${_CHECKPOINT_DIR}"
        for iteration in "${ITERATIONS[@]}"; do
            echo "      ${iteration}:"
            python3 "${SCRIPT_DIR}/lib/diffar_checkpoint_env.py" \
                --checkpoint-path "${_CHECKPOINT_DIR}" \
                --iteration "${iteration}" \
                --format json | python3 -c "
import json, sys
data = json.load(sys.stdin)
print(f\"        iter_dir: {data['CHECKPOINT_ITER_DIR']}\")
print(f\"        ckpt_parallelism: TP={data.get('CKPT_TP_SIZE', '?')} PP={data.get('CKPT_PP_SIZE', '?')} CP={data.get('CKPT_CP_SIZE', '?')} EP={data.get('CKPT_EP_SIZE', '?')} ETP={data.get('CKPT_ETP_SIZE', '?')}\")
print(f\"        layers: encoder={data.get('CKPT_ENCODER_LAYERS', '?')} decoder={data.get('CKPT_DECODER_LAYERS', '?')}\")
print(f\"        diffar: block={data.get('CKPT_DIFFAR_BLOCK_SIZE', '?')} conditioning={data.get('CKPT_DIFFAR_DECODER_CONDITIONING', '?')} backend={data.get('CKPT_DIFFAR_ATTENTION_BACKEND', '?')}\")
"
        done
    done
    echo "  tasks:"
    local entry task_name num_fewshot task_batch_size task_runner request_type gen_kwargs_json task_display_name task_metric
    for entry in "${TASKS[@]}"; do
        IFS=$'\t' read -r task_name num_fewshot task_batch_size task_runner request_type gen_kwargs_json task_display_name task_metric <<< "${entry}"
        echo "    - ${task_name}: type=${request_type}, runner=${task_runner}, shot=${num_fewshot}, bs=${task_batch_size}, metric=${task_metric}, gen_kwargs=${gen_kwargs_json}"
    done
    echo "  task_registry: ${TASK_REGISTRY_YAML}"
    echo "  task_subsets:"
    local subset_path
    for subset_path in "${TASK_SUBSET_PATHS[@]}"; do
        echo "    - ${subset_path}"
    done
    echo "  gpus: ${ARG_GPUS}"
    echo "  base_port: ${BASE_PORT}"
    echo "  results_root: ${RESULTS_ROOT}"
    echo ""
}

print_results_summary() {
    echo ""
    echo "=== Results Summary ==="
    local iteration iter_tag name entry task_name result_file output_dir
    for iteration in "${ITERATIONS[@]}"; do
        iter_tag="$(printf 'iter_%07d' "${iteration}")"
        echo ""
        echo "--- ${iter_tag} ---"
        for name in "${EXPERIMENT_NAMES[@]}"; do
            output_dir="${RESULTS_ROOT}/${name}/${iter_tag}"
            echo "  ${name}:"
            for entry in "${TASKS[@]}"; do
                local num_fewshot task_batch_size task_runner request_type gen_kwargs_json task_display_name task_metric
                IFS=$'\t' read -r task_name num_fewshot task_batch_size task_runner request_type gen_kwargs_json task_display_name task_metric <<< "${entry}"
                result_file="${output_dir}/${task_name}/results.json"
                if [[ -f "${result_file}" ]]; then
                    python3 -c '
import json, sys
result_file, expected_task, preferred_metric, display_name = sys.argv[1:5]
with open(result_file, encoding="utf-8") as f:
    data = json.load(f)
results = data.get("results") if isinstance(data.get("results"), dict) else data
top_key = expected_task
if top_key not in results and len(results) == 1:
    top_key = next(iter(results))
task_result = results.get(top_key, {})
candidates = [preferred_metric]
if preferred_metric.startswith("pass_at_1,"):
    candidates.append(preferred_metric.replace("pass_at_1,", "pass@1,"))
if preferred_metric.startswith("pass@1,"):
    candidates.append(preferred_metric.replace("pass@1,", "pass_at_1,"))
for metric_key in candidates:
    value = task_result.get(metric_key)
    if isinstance(value, (int, float)):
        print(f"    {display_name or expected_task}/{metric_key}: {value:.4f}")
        raise SystemExit
metric_label = preferred_metric or "<unset>"
print(f"    {display_name or expected_task}: metric {metric_label} missing")
' "${result_file}" "${task_name}" "${task_metric}" "${task_display_name}" 2>/dev/null || echo "    ${task_name}: (parse error)"
                else
                    echo "    ${task_name}: MISSING"
                fi
            done
        done
    done

    echo ""
    echo "=== Done ==="
}
