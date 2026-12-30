#!/usr/bin/env bash
set -euo pipefail

# Clean 1B DiffAR (14 encoder + 5 decoder layers, block size 128) 100B-token launcher
# for both B0 (prefix+cs+ar) and S1 (fuse+cs+ar, 2-stream coordinate-preserving residual Fuse).

export CUDA_DEVICE_MAX_CONNECTIONS=${CUDA_DEVICE_MAX_CONNECTIONS:-1}
export TORCH_NCCL_AVOID_RECORD_STREAMS=${TORCH_NCCL_AVOID_RECORD_STREAMS:-1}
export NVTE_ALLOW_NONDETERMINISTIC_ALGO=${NVTE_ALLOW_NONDETERMINISTIC_ALGO:-1}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
MEGATRON_ROOT="${MEGATRON_ROOT:-${PROJECT_ROOT}/third_party/Megatron-LM}"
: "${MEGATRON_ROOT:?Set MEGATRON_ROOT to the Megatron-LM checkout}"

DIFFAR_ATTENTION_BACKEND=${DIFFAR_ATTENTION_BACKEND:-flex}
VENV_ROOT="${VENV_ROOT:-${VENV_PATH:-}}"
: "${VENV_ROOT:?Set VENV_ROOT to the Python virtual environment}"
PYTHON=${PYTHON:-${VENV_ROOT}/bin/python}
TORCHRUN=${TORCHRUN:-${VENV_ROOT}/bin/torchrun}
if [[ -x "${TORCHRUN}" ]]; then
  TORCH_LAUNCH=("${TORCHRUN}")
else
  TORCH_LAUNCH=("${PYTHON}" -m torch.distributed.run)
fi

DATA_BIN="${DATA_BIN:-}"
: "${DATA_BIN:?Set DATA_BIN to the FineWeb-Edu 100B Megatron .bin prefix}"
DATA_PREFIX=${DATA_PREFIX:-${DATA_BIN%.bin}}
if [[ "${DIFFAR_LAUNCHER_DRY_RUN:-0}" != "1" ]] && [[ ! -f "${DATA_PREFIX}.bin" || ! -f "${DATA_PREFIX}.idx" ]]; then
  echo "Missing dataset files: ${DATA_PREFIX}.bin/.idx" >&2
  exit 1
fi

LLAMA_HF_CACHE=${LLAMA_HF_CACHE:-${HF_HUB_CACHE:-${HF_HOME:+${HF_HOME}/hub}}}
TOKENIZER_MODEL=${TOKENIZER_MODEL:-}
if [[ -z "${TOKENIZER_MODEL}" ]]; then
  SNAP_ROOT="${LLAMA_HF_CACHE}/models--huggyllama--llama-7b/snapshots"
  if [[ -d "${SNAP_ROOT}" ]]; then
    for snapshot in "${SNAP_ROOT}"/*; do
      if [[ -d "${snapshot}" ]]; then
        TOKENIZER_MODEL="${snapshot}"
        break
      fi
    done
  fi
  TOKENIZER_MODEL=${TOKENIZER_MODEL:-huggyllama/llama-7b}
fi

NODE_RANK="${NODE_RANK:-0}"
HOST_GPU_NUM="${HOST_GPU_NUM:-${GPUS_PER_NODE:-8}}"
HOST_NUM="${HOST_NUM:-${NNODES:-${NUM_NODES:-1}}}"
MASTER_ADDR="${MASTER_ADDR:-}"
MASTER_PORT="${MASTER_PORT:-6011}"

GPUS_PER_NODE="${HOST_GPU_NUM}"
NNODES="${HOST_NUM}"

if [[ "${NNODES}" -gt 1 ]]; then
  if [[ -z "${MASTER_ADDR}" ]]; then
    echo "For multi-node run, MASTER_ADDR must be set (rank-0 hostname/IP)." >&2
    exit 1
  fi
  if ! [[ "${NODE_RANK}" =~ ^[0-9]+$ ]] || [[ "${NODE_RANK}" -ge "${NNODES}" ]]; then
    echo "Invalid NODE_RANK=${NODE_RANK}; expected integer in [0, $((NNODES - 1))]." >&2
    exit 1
  fi
else
  MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
fi

SEQ_LEN=${SEQ_LEN:-2048}
TRAIN_TOKENS=${TRAIN_TOKENS:-100000000000}
GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-1024}
MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE:-16}
TOKENS_PER_ITER=$(( GLOBAL_BATCH_SIZE * SEQ_LEN ))
TRAIN_ITERS=${TRAIN_ITERS:-$(( (TRAIN_TOKENS + TOKENS_PER_ITER - 1) / TOKENS_PER_ITER ))}
WARMUP_TOKENS=${WARMUP_TOKENS:-1000000000}
LR_WARMUP_ITERS=${LR_WARMUP_ITERS:-$(( (WARMUP_TOKENS + TOKENS_PER_ITER - 1) / TOKENS_PER_ITER ))}
LR_DECAY_ITERS=${LR_DECAY_ITERS:-${TRAIN_ITERS}}

TP_SIZE=${TP_SIZE:-1}
PP_SIZE=${PP_SIZE:-1}
CP_SIZE=${CP_SIZE:-1}

VOCAB_SIZE=${VOCAB_SIZE:-32001}
MASK_TOKEN_ID=${MASK_TOKEN_ID:-32000}
MAKE_VOCAB_DIVISIBLE_BY=${MAKE_VOCAB_DIVISIBLE_BY:-64}

DIFFAR_ENCODER_LAYERS=${DIFFAR_ENCODER_LAYERS:-14}
DIFFAR_DECODER_LAYERS=${DIFFAR_DECODER_LAYERS:-5}
DIFFAR_BLOCK_SIZE=${DIFFAR_BLOCK_SIZE:-128}
DIFFAR_DECODER_CONDITIONING=${DIFFAR_DECODER_CONDITIONING:-fuse+cs+ar}
DIFFAR_CORRUPTION_MODE=${DIFFAR_CORRUPTION_MODE:-random_mask}
DIFFAR_MASKED_LOSS_ONLY=${DIFFAR_MASKED_LOSS_ONLY:-1}
DIFFAR_CLEAN_LOSS_WEIGHT=${DIFFAR_CLEAN_LOSS_WEIGHT:-0.5}
DIFFAR_NOISY_LOSS_WEIGHT=${DIFFAR_NOISY_LOSS_WEIGHT:-0.5}
DIFFAR_EOD_TOKEN_ID=${DIFFAR_EOD_TOKEN_ID:--1}
DIFFAR_FUSE_ZERO_INIT=${DIFFAR_FUSE_ZERO_INIT:-0}

RUN_TAG="${RUN_TAG:-diffar_1b_e${DIFFAR_ENCODER_LAYERS}d${DIFFAR_DECODER_LAYERS}_s${DIFFAR_BLOCK_SIZE}_${DIFFAR_DECODER_CONDITIONING//+/-}}"
OUTPUT_ROOT=${OUTPUT_ROOT:-${PROJECT_ROOT}/out/${RUN_TAG}}
CHECKPOINT_PATH=${CHECKPOINT_PATH:-${OUTPUT_ROOT}/checkpoints}
TENSORBOARD_DIR=${TENSORBOARD_DIR:-${OUTPUT_ROOT}/tensorboard}
DATA_CACHE_PATH=${DATA_CACHE_PATH:-${OUTPUT_ROOT}/data_cache}
LOG_DIR=${LOG_DIR:-${OUTPUT_ROOT}/logs}
LOG_FILE=${LOG_FILE:-${LOG_DIR}/train_$(date +%Y%m%d_%H%M%S)_node${NODE_RANK}.log}

export PYTHONPATH="${PROJECT_ROOT}:${MEGATRON_ROOT}:${PYTHONPATH:-}"
if [[ "${DIFFAR_ATTENTION_BACKEND}" == "magi" ]]; then
  MAGI_ROOT="${MAGI_ROOT:-}"
  : "${MAGI_ROOT:?Set MAGI_ROOT when DIFFAR_ATTENTION_BACKEND=magi}"
  export PYTHONPATH="${MAGI_ROOT}:${PYTHONPATH}"
fi

DISTRIBUTED_ARGS=(
  --nproc_per_node "${GPUS_PER_NODE}"
  --nnodes "${NNODES}"
  --node_rank "${NODE_RANK}"
  --master_addr "${MASTER_ADDR}"
  --master_port "${MASTER_PORT}"
)

MODEL_ARGS=(
  --encoder-num-layers "${DIFFAR_ENCODER_LAYERS}"
  --decoder-num-layers "${DIFFAR_DECODER_LAYERS}"
  --hidden-size 2048
  --ffn-hidden-size 5504
  --num-attention-heads 16
  --kv-channels 128
  --seq-length "${SEQ_LEN}"
  --max-position-embeddings "${SEQ_LEN}"
  --position-embedding-type rope
  --rotary-base 10000
  --swiglu
  --normalization RMSNorm
  --norm-epsilon 1e-6
  --disable-bias-linear
  --transformer-impl transformer_engine
  --attention-backend auto
  --attention-dropout 0.0
  --hidden-dropout 0.0
  --diffar-block-size "${DIFFAR_BLOCK_SIZE}"
  --diffar-mask-token-id "${MASK_TOKEN_ID}"
  --diffar-eod-token-id "${DIFFAR_EOD_TOKEN_ID}"
  --diffar-corruption-mode "${DIFFAR_CORRUPTION_MODE}"
  --diffar-attention-backend "${DIFFAR_ATTENTION_BACKEND}"
  --diffar-decoder-conditioning "${DIFFAR_DECODER_CONDITIONING}"
  --diffar-clean-compression none
  --diffar-clean-compression-rate 1
  --diffar-clean-loss-weight "${DIFFAR_CLEAN_LOSS_WEIGHT}"
  --diffar-noisy-loss-weight "${DIFFAR_NOISY_LOSS_WEIGHT}"
  --vocab-size "${VOCAB_SIZE}"
  --make-vocab-size-divisible-by "${MAKE_VOCAB_DIVISIBLE_BY}"
  --tensor-model-parallel-size "${TP_SIZE}"
  --pipeline-model-parallel-size "${PP_SIZE}"
  --context-parallel-size "${CP_SIZE}"
)
if [[ "${DIFFAR_FUSE_ZERO_INIT}" == "1" ]]; then
  MODEL_ARGS+=(--diffar-fuse-zero-init)
fi

TRAIN_ARGS=(
  --micro-batch-size "${MICRO_BATCH_SIZE}"
  --global-batch-size "${GLOBAL_BATCH_SIZE}"
  --train-iters "${TRAIN_ITERS}"
  --lr "${LR:-3.0e-4}"
  --min-lr "${MIN_LR:-3.0e-5}"
  --lr-decay-style cosine
  --lr-decay-iters "${LR_DECAY_ITERS}"
  --lr-warmup-iters "${LR_WARMUP_ITERS}"
  --weight-decay 0.1
  --adam-beta1 0.9
  --adam-beta2 0.95
  --clip-grad 1.0
  --bf16
  --cross-entropy-loss-fusion
  --cross-entropy-fusion-impl native
  --manual-gc
  --manual-gc-interval 100
  --no-check-for-nan-in-loss-and-grad
  --use-distributed-optimizer
  --overlap-grad-reduce
  --overlap-param-gather
)
if [[ "${DIFFAR_MASKED_LOSS_ONLY}" == "1" ]]; then
  TRAIN_ARGS+=(--diffar-masked-loss-only)
fi

if [[ "${DIFFAR_LAUNCHER_DRY_RUN:-0}" == "1" ]]; then
  printf '%s
' "${MODEL_ARGS[@]}" "${TRAIN_ARGS[@]}"
  exit 0
fi

mkdir -p "${CHECKPOINT_PATH}" "${TENSORBOARD_DIR}" "${DATA_CACHE_PATH}" "${LOG_DIR}"

DATA_ARGS=(
  --diffar-data-format indexed
  --diffar-data-path "${DATA_PREFIX}"
  --data-path "${DATA_PREFIX}"
  --tokenizer-type HuggingFaceTokenizer
  --tokenizer-model "${TOKENIZER_MODEL}"
  --trust-remote-code
  --split 98,2,0
  --data-cache-path "${DATA_CACHE_PATH}"
  --no-create-attention-mask-in-dataloader
  --dataloader-type cyclic
  --num-workers "${NUM_WORKERS:-2}"
)

OUTPUT_ARGS=(
  --log-interval "${LOG_INTERVAL:-10}"
  --eval-interval "${EVAL_INTERVAL:-5000}"
  --eval-iters "${EVAL_ITERS:-10}"
  --save-interval "${SAVE_INTERVAL:-5000}"
  --save "${CHECKPOINT_PATH}"
  --tensorboard-dir "${TENSORBOARD_DIR}"
  --log-throughput
  --log-timers-to-tensorboard
  --log-validation-ppl-to-tensorboard
  --ckpt-format torch_dist
  --auto-detect-ckpt-format
  --distributed-timeout-minutes 60
)

AUTO_RESUME=${AUTO_RESUME:-1}
RESUME_STATUS="fresh"
if [[ "${AUTO_RESUME}" == "1" || "${RESUME:-0}" == "1" ]]; then
  if [[ -f "${CHECKPOINT_PATH}/latest_checkpointed_iteration.txt" ]]; then
    LATEST_ITER=$(tr -d '[:space:]' < "${CHECKPOINT_PATH}/latest_checkpointed_iteration.txt")
    if [[ -n "${LATEST_ITER}" ]]; then
      OUTPUT_ARGS+=(--load "${CHECKPOINT_PATH}")
      RESUME_STATUS="auto-resume(iter_${LATEST_ITER})"
    fi
  fi
fi

{
  echo "Launching DiffAR 1B e${DIFFAR_ENCODER_LAYERS}d${DIFFAR_DECODER_LAYERS} (${RUN_TAG}) [${RESUME_STATUS}]"
  echo "Conditioning=${DIFFAR_DECODER_CONDITIONING} Corruption=${DIFFAR_CORRUPTION_MODE} MaskedLossOnly=${DIFFAR_MASKED_LOSS_ONLY} BlockSize=${DIFFAR_BLOCK_SIZE}"
  echo "Layers=${DIFFAR_ENCODER_LAYERS}/${DIFFAR_DECODER_LAYERS} Backend=${DIFFAR_ATTENTION_BACKEND}"
  echo "Weights: clean=${DIFFAR_CLEAN_LOSS_WEIGHT} noisy=${DIFFAR_NOISY_LOSS_WEIGHT}"
  echo "Tokens=${TRAIN_TOKENS} (${TRAIN_ITERS} iters, warmup=${LR_WARMUP_ITERS}, gbs=${GLOBAL_BATCH_SIZE}, mbs=${MICRO_BATCH_SIZE})"
  echo "Output=${OUTPUT_ROOT}"
  printf '%q ' "${TORCH_LAUNCH[@]}" "${DISTRIBUTED_ARGS[@]}" "${PROJECT_ROOT}/megatron_diffar/pretrain_diffar.py"     "${MODEL_ARGS[@]}" "${TRAIN_ARGS[@]}" "${DATA_ARGS[@]}" "${OUTPUT_ARGS[@]}" --distributed-backend nccl
  echo
} | tee -a "${LOG_FILE}"

"${TORCH_LAUNCH[@]}" "${DISTRIBUTED_ARGS[@]}"   "${PROJECT_ROOT}/megatron_diffar/pretrain_diffar.py"   "${MODEL_ARGS[@]}"   "${TRAIN_ARGS[@]}"   "${DATA_ARGS[@]}"   "${OUTPUT_ARGS[@]}"   --distributed-backend nccl 2>&1 | tee -a "${LOG_FILE}"
