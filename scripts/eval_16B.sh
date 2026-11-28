#!/bin/bash
# Evaluate e2d2_16b_dolma3_muon_1200b_midtrain_sc_ctg1_cleancausal @ iter 10000.
#
# Verified checkpoint/training config:
#   decoder_conditioning=ar_prefix_with_causal_clean_stream
#   self_correction_loss_weight=1.0
#   corrector_attention=causal, corrector_prefix_source=clean_label
#
# The sampling validator requires clean_label correction to use
# corrector_update_mode=autoregressive.
set -euo pipefail

ROOT="${ROOT:-}"
: "${ROOT:?Set ROOT to the DiffAR repository checkout (see README Path mapping)}"
cd "${ROOT}"

PROJECT_ROOT="${PROJECT_ROOT:-${ROOT}}"
OUTPUT_ROOT=${PROJECT_ROOT}/out/e2d2_16b_dolma3_muon_1200b_midtrain_sc_ctg1_cleancausal
CHECKPOINT_PATH=${OUTPUT_ROOT}/checkpoints
CHECKPOINT_ITER=10000
printf -v CHECKPOINT_ITER_DIR "iter_%07d" "${CHECKPOINT_ITER}"
COMMON_PT="${CHECKPOINT_PATH}/${CHECKPOINT_ITER_DIR}/common.pt"
GPUS=5,6,7
IFS=',' read -ra GPU_IDS <<< "${GPUS}"
GPU_COUNT=${#GPU_IDS[@]}

# # 1) Likelihood-based benchmarks (HellaSwag, PIQA, WinoGrande, ARC, MMLU).
# # This legacy lm-eval launcher reads ${COMMON_PT}; cleancausal torch_dist
# # checkpoints on this machine currently only have metadata.json, so skip
# # instead of failing if common.pt is absent.
# if [[ -f "${COMMON_PT}" ]]; then
#   CUDA_VISIBLE_DEVICES=${GPUS} \
#   OUTPUT_ROOT=${OUTPUT_ROOT} \
#   CHECKPOINT_ITER=${CHECKPOINT_ITER} \
#   HOST_GPU_NUM=${GPU_COUNT} \
#   DP_SIZE=${GPU_COUNT} \
#   TASKS=hellaswag,piqa,winogrande,arc_easy,openbookqa,arc_challenge,mmlu \
#   NUM_FEWSHOT=0 \
#   LM_EVAL_REQUEST_TYPE=loglikelihood \
#   LM_EVAL_BATCH_SIZE=16 \
#   E2D2_DECODER_CONDITIONING=ar_prefix_with_causal_clean_stream \
#   E2D2_LIKELIHOOD_STREAM=noisy \
#   E2D2_EVAL_CORRUPTION_MODE=coarse_to_fine \
#   E2D2_COARSE_TO_FINE_STEP=1 \
#   E2D2_CORRECTOR_ATTENTION=causal \
#   E2D2_CORRECTOR_PREFIX_SOURCE=clean_label \
#   E2D2_CORRECTOR_UPDATE_MODE=autoregressive \
#   bash scripts/eval_e2d2_muon_deepseek_v2_lite_alltoall_dolma3.sh
# else
#   echo "Skipping likelihood benchmarks: missing ${COMMON_PT}"
# fi

# # 2) Generation benchmarks without inference-time self-correction.
# E2D2_ENCODER_REFRESH=token \
# E2D2_CORRECTOR_STEPS=0 \
# E2D2_CORRECTOR_ATTENTION=causal \
# E2D2_CORRECTOR_PREFIX_SOURCE=clean_label \
# E2D2_CORRECTOR_UPDATE_MODE=autoregressive \
# HOST_GPU_NUM=${GPU_COUNT} \
# EVAL_DP_SIZE=${GPU_COUNT} \
# MASTER_PORT_BASE=30700 \
# EVAL_LOG_DIR="${PROJECT_ROOT}/tools/evaluation_e2d2/logs/eval_16B_midtrain_cleancausal" \
# RESULTS_ROOT="${OUTPUT_ROOT}/evaluation_e2d2_full_generation_commonpt_token_refresh" \
# bash "${PROJECT_ROOT}/tools/evaluation_e2d2/run_eval.sh" \
#   --exp-path "${CHECKPOINT_PATH}" \
#   --gpus "${GPUS}" \
#   --iters "${CHECKPOINT_ITER}" \
#   --task-subsets generation \
#   --base-port 10086

# 3) Generation benchmarks with 1-step self-correction.
# Checkpoint-backed settings are attention=causal and prefix_source=clean_label.
E2D2_ENCODER_REFRESH=token \
E2D2_CORRECTOR_STEPS=1 \
E2D2_CORRECTOR_ATTENTION=causal \
E2D2_CORRECTOR_PREFIX_SOURCE=clean_label \
E2D2_CORRECTOR_UPDATE_MODE=autoregressive \
HOST_GPU_NUM=${GPU_COUNT} \
EVAL_DP_SIZE=${GPU_COUNT} \
MASTER_PORT_BASE=30800 \
EVAL_LOG_DIR="${PROJECT_ROOT}/tools/evaluation_e2d2/logs/eval_16B_midtrain_cleancausal_sc" \
RESULTS_ROOT="${OUTPUT_ROOT}/evaluation_e2d2_full_generation_commonpt_token_refresh_sc1" \
bash "${PROJECT_ROOT}/tools/evaluation_e2d2/run_eval.sh" \
  --exp-path "${CHECKPOINT_PATH}" \
  --gpus "${GPUS}" \
  --iters "${CHECKPOINT_ITER}" \
  --task-subsets generation \
  --base-port 10186
