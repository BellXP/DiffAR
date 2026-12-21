#!/bin/bash
set -euo pipefail

export CUDA_DEVICE_MAX_CONNECTIONS=${CUDA_DEVICE_MAX_CONNECTIONS:-1}

PROJECT_ROOT="${PROJECT_ROOT:-}"
: "${PROJECT_ROOT:?Set PROJECT_ROOT to the DiffAR repository checkout (see README, Quickstart)}"
MEGATRON_ROOT="${MEGATRON_ROOT:-${PROJECT_ROOT}/third_party/Megatron-LM}"
: "${MEGATRON_ROOT:?Set MEGATRON_ROOT to the Megatron-LM checkout (see README, Quickstart)}"
DATA_ROOT="${DATA_ROOT:-}"
: "${DATA_ROOT:?Set DATA_ROOT to the tokenized-data directory (see README, Quickstart)}"
TRAIN_DTYPE=${TRAIN_DTYPE:-bf16}
case "${TRAIN_DTYPE}" in
  bf16|BF16) TRAIN_DTYPE=bf16 ;;
  fp8|FP8) TRAIN_DTYPE=fp8 ;;
  *)
    echo "Invalid TRAIN_DTYPE=${TRAIN_DTYPE}; expected bf16 or fp8." >&2
    exit 1
    ;;
esac
if [[ "${TRAIN_DTYPE}" == "fp8" ]]; then
  DIFFAR_ATTENTION_BACKEND=${DIFFAR_ATTENTION_BACKEND:-flex}
else
  DIFFAR_ATTENTION_BACKEND=${DIFFAR_ATTENTION_BACKEND:-dense}
fi
if [[ "${TRAIN_DTYPE}" == "fp8" && "${DIFFAR_ATTENTION_BACKEND}" == "magi" ]]; then
  echo "TRAIN_DTYPE=fp8 currently supports DIFFAR_ATTENTION_BACKEND=dense or flex, not magi." >&2
  exit 1
fi
DIFFAR_CLEAN_COMPRESSION=${DIFFAR_CLEAN_COMPRESSION:-none}
DIFFAR_CLEAN_COMPRESSION_RATE=${DIFFAR_CLEAN_COMPRESSION_RATE:-1}
DIFFAR_CLEAN_QFORMER_NUM_LAYERS=${DIFFAR_CLEAN_QFORMER_NUM_LAYERS:-1}
MAGI_ROOT="${MAGI_ROOT:-}"
if [[ "${DIFFAR_ATTENTION_BACKEND}" == "magi" ]]; then
  : "${MAGI_ROOT:?Set MAGI_ROOT to the MagiAttention checkout (see README, Quickstart)}"
  VENV_ROOT="${VENV_ROOT:-${VENV_PATH:-${MAGI_ROOT}/.venv-diffar}}"
else
  VENV_ROOT="${VENV_ROOT:-${VENV_PATH:-}}"
fi
: "${VENV_ROOT:?Set VENV_ROOT to the Python virtual environment (see README, Quickstart)}"
PYTHON="${PYTHON:-${VENV_ROOT}/bin/python}"
TORCHRUN=${TORCHRUN:-${VENV_ROOT}/bin/torchrun}
if [[ -x "${TORCHRUN}" ]]; then
  TORCH_LAUNCH=("${TORCHRUN}")
else
  TORCH_LAUNCH=("${PYTHON}" -m torch.distributed.run)
fi

GPUS_PER_NODE=${GPUS_PER_NODE:-1}
MASTER_ADDR=${MASTER_ADDR:-localhost}
MASTER_PORT=${MASTER_PORT:-6001}
NUM_NODES=${NUM_NODES:-1}
NODE_RANK=${NODE_RANK:-0}
MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE:-4}
GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-32}
TRAIN_ITERS=${TRAIN_ITERS:-50000}
LR_DECAY_ITERS=${LR_DECAY_ITERS:-${TRAIN_ITERS}}
LR_WARMUP_ITERS=${LR_WARMUP_ITERS:-2000}

if [[ "${TRAIN_DTYPE}" == "fp8" ]]; then
  DEFAULT_OUTPUT_ROOT="${PROJECT_ROOT}/out/diffar_ar_megatron_${DIFFAR_ATTENTION_BACKEND}_fp8"
else
  DEFAULT_OUTPUT_ROOT="${PROJECT_ROOT}/out/diffar_ar_megatron"
fi
CHECKPOINT_PATH=${CHECKPOINT_PATH:-${DEFAULT_OUTPUT_ROOT}}
TENSORBOARD_DIR=${TENSORBOARD_DIR:-${DEFAULT_OUTPUT_ROOT}_tb}
DATA_CACHE_PATH=${DATA_CACHE_PATH:-${DEFAULT_OUTPUT_ROOT}_data_cache}

export PYTHONPATH="${PROJECT_ROOT}:${MEGATRON_ROOT}:${PYTHONPATH:-}"
if [[ "${DIFFAR_ATTENTION_BACKEND}" == "magi" ]]; then
  export PYTHONPATH="${MAGI_ROOT}:${PYTHONPATH}"
fi

DISTRIBUTED_ARGS=(
  --nproc_per_node "${GPUS_PER_NODE}"
  --nnodes "${NUM_NODES}"
  --node_rank "${NODE_RANK}"
  --master_addr "${MASTER_ADDR}"
  --master_port "${MASTER_PORT}"
)

MODEL_ARGS=(
  --encoder-num-layers 10
  --decoder-num-layers 2
  --hidden-size 512
  --num-attention-heads 8
  --kv-channels 64
  --seq-length 1024
  --max-position-embeddings 1024
  --diffar-block-size 8
  --diffar-attention-backend "${DIFFAR_ATTENTION_BACKEND}"
  --diffar-clean-compression "${DIFFAR_CLEAN_COMPRESSION}"
  --diffar-clean-compression-rate "${DIFFAR_CLEAN_COMPRESSION_RATE}"
  --diffar-clean-qformer-num-layers "${DIFFAR_CLEAN_QFORMER_NUM_LAYERS}"
  --position-embedding-type rope
  --swiglu
  --normalization LayerNorm
  --transformer-impl transformer_engine
  --attention-backend auto
  --attention-dropout 0.0
  --tensor-model-parallel-size 1
  --pipeline-model-parallel-size 1
)

TRAIN_ARGS=(
  --micro-batch-size "${MICRO_BATCH_SIZE}"
  --global-batch-size "${GLOBAL_BATCH_SIZE}"
  --train-iters "${TRAIN_ITERS}"
  --lr 6e-4
  --min-lr 6e-5
  --lr-decay-style cosine
  --lr-decay-iters "${LR_DECAY_ITERS}"
  --lr-warmup-iters "${LR_WARMUP_ITERS}"
  --weight-decay 0.1
  --adam-beta1 0.9
  --adam-beta2 0.95
  --clip-grad 1.0
  --bf16
)

FP8_ARGS=()
if [[ "${TRAIN_DTYPE}" == "fp8" ]]; then
  FP8_FORMAT=${FP8_FORMAT:-hybrid}
  FP8_AMAX_HISTORY_LEN=${FP8_AMAX_HISTORY_LEN:-1024}
  FP8_AMAX_COMPUTE_ALGO=${FP8_AMAX_COMPUTE_ALGO:-max}
  FP8_ARGS=(
    --fp8-format "${FP8_FORMAT}"
    --fp8-amax-history-len "${FP8_AMAX_HISTORY_LEN}"
    --fp8-amax-compute-algo "${FP8_AMAX_COMPUTE_ALGO}"
  )
  if [[ -n "${FP8_RECIPE:-}" ]]; then
    FP8_ARGS+=(--fp8-recipe "${FP8_RECIPE}")
  fi
  case "${FP8_PARAM_GATHER:-0}" in
    1|true|TRUE|yes|YES|on|ON) FP8_ARGS+=(--fp8-param-gather) ;;
    0|false|FALSE|no|NO|off|OFF) ;;
    *)
      echo "Invalid FP8_PARAM_GATHER=${FP8_PARAM_GATHER}; expected boolean." >&2
      exit 1
      ;;
  esac
  case "${FP8_DOT_PRODUCT_ATTENTION:-0}" in
    1|true|TRUE|yes|YES|on|ON) FP8_ARGS+=(--fp8-dot-product-attention) ;;
    0|false|FALSE|no|NO|off|OFF) ;;
    *)
      echo "Invalid FP8_DOT_PRODUCT_ATTENTION=${FP8_DOT_PRODUCT_ATTENTION}; expected boolean." >&2
      exit 1
      ;;
  esac
fi
TRAIN_ARGS+=("${FP8_ARGS[@]}")

DATA_ARGS=(
  --diffar-data-format jsonl
  --diffar-data-path "${DATA_ROOT}/openwebtext_sample.jsonl"
  --diffar-text-key text
  --tokenizer-type GPT2BPETokenizer
  --vocab-file "${DATA_ROOT}/gpt2_vocab/gpt2-vocab.json"
  --merge-file "${DATA_ROOT}/gpt2_vocab/gpt2-merges.txt"
  --split 98,1,1
  --data-cache-path "${DATA_CACHE_PATH}"
  --dataloader-type cyclic
  --num-workers 0
)

OUTPUT_ARGS=(
  --log-interval "${LOG_INTERVAL:-10}"
  --eval-interval "${EVAL_INTERVAL:-500}"
  --eval-iters "${EVAL_ITERS:-10}"
  --save-interval "${SAVE_INTERVAL:-1000}"
  --save "${CHECKPOINT_PATH}"
  --tensorboard-dir "${TENSORBOARD_DIR}"
)

if [[ "${RESUME:-0}" == "1" ]]; then
  OUTPUT_ARGS+=(--load "${CHECKPOINT_PATH}")
fi

{
  echo "Launching DiffAR Megatron smoke"
  echo "Training dtype: ${TRAIN_DTYPE} fp8_args=${FP8_ARGS[*]:-<none>}"
  echo "DiffAR attention backend: ${DIFFAR_ATTENTION_BACKEND}"
  echo "DiffAR clean compression: ${DIFFAR_CLEAN_COMPRESSION} rate=${DIFFAR_CLEAN_COMPRESSION_RATE}"
  echo "Data cache path: ${DATA_CACHE_PATH}"
  echo "Train iters=${TRAIN_ITERS} micro_batch=${MICRO_BATCH_SIZE} global_batch=${GLOBAL_BATCH_SIZE}"
  printf '%q ' "${TORCH_LAUNCH[@]}" "${DISTRIBUTED_ARGS[@]}" \
    "${PROJECT_ROOT}/megatron_diffar/pretrain_diffar.py" \
    "${MODEL_ARGS[@]}" "${TRAIN_ARGS[@]}" "${DATA_ARGS[@]}" "${OUTPUT_ARGS[@]}" --distributed-backend nccl
  echo
}

"${TORCH_LAUNCH[@]}" "${DISTRIBUTED_ARGS[@]}" \
  "${PROJECT_ROOT}/megatron_diffar/pretrain_diffar.py" \
  "${MODEL_ARGS[@]}" \
  "${TRAIN_ARGS[@]}" \
  "${DATA_ARGS[@]}" \
  "${OUTPUT_ARGS[@]}" \
  --distributed-backend nccl
