#!/bin/bash
# Generation benchmarks of the 16B midtraining checkpoint (diffar_16b_dolma3_muon_1200b_midtrain_gen,
# Prefix+CS+AR, iter 10000) with token refresh.
set -euo pipefail

ROOT="${ROOT:-}"
: "${ROOT:?Set ROOT to the DiffAR repository checkout (see README, Quickstart)}"
cd "${ROOT}"

PROJECT_ROOT="${PROJECT_ROOT:-${ROOT}}"
OUTPUT_ROOT=${PROJECT_ROOT}/out/diffar_16b_dolma3_muon_1200b_midtrain_gen
CHECKPOINT_PATH=${OUTPUT_ROOT}/checkpoints
CHECKPOINT_ITER=10000
GPUS=5,6,7
IFS=',' read -ra GPU_IDS <<< "${GPUS}"
GPU_COUNT=${#GPU_IDS[@]}

DIFFAR_REFRESH_MODE=token \
HOST_GPU_NUM=${GPU_COUNT} \
EVAL_DP_SIZE=${GPU_COUNT} \
MASTER_PORT_BASE=30700 \
EVAL_LOG_DIR="${PROJECT_ROOT}/tools/evaluation_diffar/logs/eval_16b_midtrain_cleancausal" \
RESULTS_ROOT="${OUTPUT_ROOT}/evaluation_diffar_full_generation_commonpt_token_refresh" \
bash "${PROJECT_ROOT}/tools/evaluation_diffar/run_eval.sh" \
  --exp-path "${CHECKPOINT_PATH}" \
  --gpus "${GPUS}" \
  --iters "${CHECKPOINT_ITER}" \
  --task-subsets generation \
  --base-port 10086
