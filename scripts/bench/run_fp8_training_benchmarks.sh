#!/usr/bin/env bash
set -euo pipefail

# Short, repeatable BF16-vs-FP8 training checks for the Megatron DiffAR FP8 path.
# The default is intentionally tiny; override TRAIN_ITERS, EVAL_ITERS, and
# SAVE_INTERVAL when running longer throughput comparisons.

PROJECT_ROOT="${PROJECT_ROOT:-}"
: "${PROJECT_ROOT:?Set PROJECT_ROOT to the DiffAR repository checkout (see README, Quickstart)}"
OUTPUT_ROOT=${OUTPUT_ROOT:-${PROJECT_ROOT}/out/fp8_training_benchmarks}
DIFFAR_DATA_CACHE_PATH=${DIFFAR_DATA_CACHE_PATH:-${OUTPUT_ROOT}/diffar_data_cache}
TRAIN_ITERS=${TRAIN_ITERS:-5}
LR_WARMUP_ITERS=${LR_WARMUP_ITERS:-0}
SAVE_INTERVAL=${SAVE_INTERVAL:-${TRAIN_ITERS}}
EVAL_INTERVAL=${EVAL_INTERVAL:-1000000}
EVAL_ITERS=${EVAL_ITERS:-0}
LOG_INTERVAL=${LOG_INTERVAL:-1}
MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE:-1}
GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-1}
GPUS_PER_NODE=${GPUS_PER_NODE:-1}
HOST_GPU_NUM=${HOST_GPU_NUM:-${GPUS_PER_NODE}}

COMMON_ENV=(
  "PROJECT_ROOT=${PROJECT_ROOT}"
  "TRAIN_ITERS=${TRAIN_ITERS}"
  "LR_DECAY_ITERS=${TRAIN_ITERS}"
  "LR_WARMUP_ITERS=${LR_WARMUP_ITERS}"
  "SAVE_INTERVAL=${SAVE_INTERVAL}"
  "EVAL_INTERVAL=${EVAL_INTERVAL}"
  "EVAL_ITERS=${EVAL_ITERS}"
  "LOG_INTERVAL=${LOG_INTERVAL}"
  "MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE}"
  "GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE}"
  "GPUS_PER_NODE=${GPUS_PER_NODE}"
  "HOST_GPU_NUM=${HOST_GPU_NUM}"
)

run_case() {
  local name=$1
  shift
  echo "===== ${name} ====="
  env "${COMMON_ENV[@]}" "$@"
}

run_case "diffar-dense-bf16" \
  TRAIN_DTYPE=bf16 \
  DIFFAR_ATTENTION_BACKEND=dense \
  DATA_CACHE_PATH="${DIFFAR_DATA_CACHE_PATH}" \
  CHECKPOINT_PATH="${OUTPUT_ROOT}/diffar_dense_bf16" \
  TENSORBOARD_DIR="${OUTPUT_ROOT}/diffar_dense_bf16_tb" \
  bash "${PROJECT_ROOT}/scripts/pretrain/train_diffar_example_openwebtext.sh"

run_case "diffar-dense-fp8" \
  TRAIN_DTYPE=fp8 \
  DIFFAR_ATTENTION_BACKEND=dense \
  DATA_CACHE_PATH="${DIFFAR_DATA_CACHE_PATH}" \
  CHECKPOINT_PATH="${OUTPUT_ROOT}/diffar_dense_fp8" \
  TENSORBOARD_DIR="${OUTPUT_ROOT}/diffar_dense_fp8_tb" \
  bash "${PROJECT_ROOT}/scripts/pretrain/train_diffar_example_openwebtext.sh"

run_case "diffar-flex-bf16" \
  TRAIN_DTYPE=bf16 \
  DIFFAR_ATTENTION_BACKEND=flex \
  DATA_CACHE_PATH="${DIFFAR_DATA_CACHE_PATH}" \
  CHECKPOINT_PATH="${OUTPUT_ROOT}/diffar_flex_bf16" \
  TENSORBOARD_DIR="${OUTPUT_ROOT}/diffar_flex_bf16_tb" \
  bash "${PROJECT_ROOT}/scripts/pretrain/train_diffar_example_openwebtext.sh"

run_case "diffar-flex-fp8" \
  TRAIN_DTYPE=fp8 \
  DIFFAR_ATTENTION_BACKEND=flex \
  DATA_CACHE_PATH="${DIFFAR_DATA_CACHE_PATH}" \
  CHECKPOINT_PATH="${OUTPUT_ROOT}/diffar_flex_fp8" \
  TENSORBOARD_DIR="${OUTPUT_ROOT}/diffar_flex_fp8_tb" \
  bash "${PROJECT_ROOT}/scripts/pretrain/train_diffar_example_openwebtext.sh"

run_case "gpt-bf16" \
  TRAIN_DTYPE=bf16 \
  OUTPUT_ROOT="${OUTPUT_ROOT}/gpt_bf16" \
  bash "${PROJECT_ROOT}/scripts/pretrain/train_gpt_1b_fineweb100b.sh"

run_case "gpt-fp8" \
  TRAIN_DTYPE=fp8 \
  OUTPUT_ROOT="${OUTPUT_ROOT}/gpt_fp8" \
  bash "${PROJECT_ROOT}/scripts/pretrain/train_gpt_1b_fineweb100b.sh"
