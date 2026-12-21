#!/usr/bin/env bash
set -euo pipefail

# Managed validation entrypoint for Dolmino midtraining.
# MODEL=ar   -> baseline Megatron GPT AR (default for current workflow)
# MODEL=diffar -> DiffAR (Prefix+CS+AR) midtraining
#
# MODE=dryrun prints the launch command.
# MODE=smoke runs a short checkpoint-load/data smoke test.
# MODE=pilot runs a longer pre-full-run pilot.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-}"
: "${PROJECT_ROOT:?Set PROJECT_ROOT to the DiffAR repository checkout (see README, Quickstart)}"
DEEPSEEK_ROOT="${DEEPSEEK_ROOT:-}"
: "${DEEPSEEK_ROOT:?Set DEEPSEEK_ROOT to the DeepSeek training repository (see README, Quickstart)}"
MODEL="${MODEL:-ar}"
MODE="${MODE:-dryrun}"

case "${MODEL}" in
  ar)
    LAUNCHER="${LAUNCHER:-${SCRIPT_DIR}/train_ar_muon_deepseek_v2_lite_alltoall_dolmino_midtrain_multinode.sh}"
    DEFAULT_PRETRAIN_CKPT="${DEEPSEEK_ROOT}/outputs/dolma3-muon-1200b-lr7e-4/checkpoints"
    DEFAULT_SMOKE_OUTPUT="${DEEPSEEK_ROOT}/outputs/dolma3-muon-dolmino-100b-midtrain_smoke"
    DEFAULT_PILOT_OUTPUT="${DEEPSEEK_ROOT}/outputs/dolma3-muon-dolmino-100b-midtrain_pilot"
    ;;
  diffar)
    LAUNCHER="${LAUNCHER:-${SCRIPT_DIR}/train_diffar_muon_deepseek_v2_lite_alltoall_dolmino_midtrain_multinode.sh}"
    DEFAULT_PRETRAIN_CKPT="${PROJECT_ROOT}/out/diffar_16b_dolma3_muon_1200b/checkpoints"
    DEFAULT_SMOKE_OUTPUT="${PROJECT_ROOT}/out/diffar_16b_dolmino_midtrain_smoke"
    DEFAULT_PILOT_OUTPUT="${PROJECT_ROOT}/out/diffar_16b_dolmino_midtrain_pilot"
    ;;
  *)
    echo "Invalid MODEL=${MODEL}; expected ar or diffar." >&2
    exit 1
    ;;
esac

case "${MODE}" in
  dryrun)
    export DRY_RUN="${DRY_RUN:-1}"
    export PRINT_MODEL="${PRINT_MODEL:-0}"
    ;;
  smoke)
    export DRY_RUN="${DRY_RUN:-0}"
    export TRAINING_EXTRA_ARGS="${TRAINING_EXTRA_ARGS:---dist-ckpt-strictness log_all}"
    export TRAIN_ITERS="${TRAIN_ITERS:-20}"
    export LR_DECAY_ITERS="${LR_DECAY_ITERS:-${TRAIN_ITERS}}"
    export LR_WARMUP_ITERS="${LR_WARMUP_ITERS:-2}"
    export SAVE_INTERVAL="${SAVE_INTERVAL:-20}"
    export EVAL_INTERVAL="${EVAL_INTERVAL:-1000000}"
    export EVAL_ITERS="${EVAL_ITERS:-0}"
    export DATA_PREFIX_LIMIT="${DATA_PREFIX_LIMIT:-8}"
    export PRINT_MODEL="${PRINT_MODEL:-0}"
    export INIT_FROM_PRETRAIN="${INIT_FROM_PRETRAIN:-1}"
    export RESUME="${RESUME:-0}"
    export PRETRAIN_CHECKPOINT_DIR="${PRETRAIN_CHECKPOINT_DIR:-${DEFAULT_PRETRAIN_CKPT}}"
    export OUTPUT_DIR="${OUTPUT_DIR:-${DEFAULT_SMOKE_OUTPUT}}"
    ;;
  pilot)
    export DRY_RUN="${DRY_RUN:-0}"
    export TRAIN_ITERS="${TRAIN_ITERS:-1000}"
    export LR_DECAY_ITERS="${LR_DECAY_ITERS:-${TRAIN_ITERS}}"
    export LR_WARMUP_ITERS="${LR_WARMUP_ITERS:-120}"
    export SAVE_INTERVAL="${SAVE_INTERVAL:-500}"
    export EVAL_INTERVAL="${EVAL_INTERVAL:-100}"
    export EVAL_ITERS="${EVAL_ITERS:-8}"
    export INIT_FROM_PRETRAIN="${INIT_FROM_PRETRAIN:-1}"
    export RESUME="${RESUME:-0}"
    export PRETRAIN_CHECKPOINT_DIR="${PRETRAIN_CHECKPOINT_DIR:-${DEFAULT_PRETRAIN_CKPT}}"
    export OUTPUT_DIR="${OUTPUT_DIR:-${DEFAULT_PILOT_OUTPUT}}"
    ;;
  *)
    echo "Invalid MODE=${MODE}; expected dryrun, smoke, or pilot." >&2
    exit 1
    ;;
esac

echo "Validation model: ${MODEL}"
echo "Validation mode: ${MODE}"
echo "Launcher: ${LAUNCHER}"
echo "Output dir: ${OUTPUT_DIR:-<launcher default>}"
echo "Data root: ${DATA_ROOT:-<launcher default>}"
echo "Pretrain checkpoint dir: ${PRETRAIN_CHECKPOINT_DIR:-<launcher default>}"
if [[ -n "${TRAIN_ITERS:-}" ]]; then
  echo "Schedule iters: train=${TRAIN_ITERS}, decay=${LR_DECAY_ITERS:-<launcher default>}, warmup=${LR_WARMUP_ITERS:-<launcher default>}"
fi

exec bash "${LAUNCHER}"
