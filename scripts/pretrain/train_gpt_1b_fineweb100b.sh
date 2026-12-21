#!/usr/bin/env bash
set -euo pipefail

# Decoder-only AR baseline matched to pretrain/train_diffar_1b_fineweb100b.sh.
# Same hidden size, FFN size, total transformer layer count, tied embeddings,
# padded vocab, optimizer, token budget, batch size, tokenizer, and data prefix.

export CUDA_DEVICE_MAX_CONNECTIONS=${CUDA_DEVICE_MAX_CONNECTIONS:-1}
export TORCH_NCCL_AVOID_RECORD_STREAMS=${TORCH_NCCL_AVOID_RECORD_STREAMS:-1}
export NVTE_ALLOW_NONDETERMINISTIC_ALGO=${NVTE_ALLOW_NONDETERMINISTIC_ALGO:-1}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

PROJECT_ROOT="${PROJECT_ROOT:-}"
: "${PROJECT_ROOT:?Set PROJECT_ROOT to the DiffAR repository checkout (see README, Quickstart)}"
MEGATRON_ROOT="${MEGATRON_ROOT:-${PROJECT_ROOT}/third_party/Megatron-LM}"
: "${MEGATRON_ROOT:?Set MEGATRON_ROOT to the Megatron-LM checkout (see README, Quickstart)}"
TRAIN_DTYPE=${TRAIN_DTYPE:-bf16}
case "${TRAIN_DTYPE}" in
  bf16|BF16) TRAIN_DTYPE=bf16 ;;
  fp8|FP8) TRAIN_DTYPE=fp8 ;;
  *)
    echo "Invalid TRAIN_DTYPE=${TRAIN_DTYPE}; expected bf16 or fp8." >&2
    exit 1
    ;;
esac
VENV_ROOT="${VENV_ROOT:-${VENV_PATH:-}}"
: "${VENV_ROOT:?Set VENV_ROOT to the Python virtual environment (see README, Quickstart)}"
PYTHON="${PYTHON:-${VENV_ROOT}/bin/python}"
TORCHRUN=${TORCHRUN:-${VENV_ROOT}/bin/torchrun}
if [[ -x "${TORCHRUN}" ]]; then
  TORCH_LAUNCH=("${TORCHRUN}")
else
  TORCH_LAUNCH=("${PYTHON}" -m torch.distributed.run)
fi

DATA_BIN="${DATA_BIN:-}"
: "${DATA_BIN:?Set DATA_BIN to the FineWeb-Edu 100B Megatron .bin prefix (see README, Quickstart)}"
DATA_PREFIX=${DATA_PREFIX:-${DATA_BIN%.bin}}
if [[ ! -f "${DATA_PREFIX}.bin" || ! -f "${DATA_PREFIX}.idx" ]]; then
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

# Multi-node env mirrors scripts/09_train_muon_deepseek_v2_lite_alltoall_dolma3_multinode.sh:
# remote launcher sets HOST_GPU_NUM / HOST_NUM; GPUS_PER_NODE / NNODES / NUM_NODES remain fallbacks.
NODE_RANK="${NODE_RANK:-0}"
HOST_GPU_NUM="${HOST_GPU_NUM:-${GPUS_PER_NODE:-8}}"
HOST_NUM="${HOST_NUM:-${NNODES:-${NUM_NODES:-1}}}"
MASTER_ADDR="${MASTER_ADDR:-}"
MASTER_PORT="${MASTER_PORT:-6012}"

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
GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-192}
MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE:-4}
TOKENS_PER_ITER=$(( GLOBAL_BATCH_SIZE * SEQ_LEN ))
TRAIN_ITERS=${TRAIN_ITERS:-$(( (TRAIN_TOKENS + TOKENS_PER_ITER - 1) / TOKENS_PER_ITER ))}
WARMUP_TOKENS=${WARMUP_TOKENS:-1000000000}
LR_WARMUP_ITERS=${LR_WARMUP_ITERS:-$(( (WARMUP_TOKENS + TOKENS_PER_ITER - 1) / TOKENS_PER_ITER ))}
LR_DECAY_ITERS=${LR_DECAY_ITERS:-${TRAIN_ITERS}}

TP_SIZE=${TP_SIZE:-1}
PP_SIZE=${PP_SIZE:-1}
CP_SIZE=${CP_SIZE:-1}

# Keep the same effective padded vocab as DiffAR, where id 32000 is reserved for
# the mask token. GPT will simply leave that id unused by the tokenizer/data.
VOCAB_SIZE=${VOCAB_SIZE:-32001}
MAKE_VOCAB_DIVISIBLE_BY=${MAKE_VOCAB_DIVISIBLE_BY:-64}

if [[ "${TRAIN_DTYPE}" == "fp8" ]]; then
  DEFAULT_OUTPUT_ROOT="${PROJECT_ROOT}/out/gpt_1b_fineweb100b_fp8"
else
  DEFAULT_OUTPUT_ROOT="${PROJECT_ROOT}/out/gpt_1b_fineweb100b"
fi
OUTPUT_ROOT=${OUTPUT_ROOT:-${DEFAULT_OUTPUT_ROOT}}
CHECKPOINT_PATH=${CHECKPOINT_PATH:-${OUTPUT_ROOT}/checkpoints}
TENSORBOARD_DIR=${TENSORBOARD_DIR:-${OUTPUT_ROOT}/tensorboard}
DATA_CACHE_PATH=${DATA_CACHE_PATH:-${OUTPUT_ROOT}/data_cache}
LOG_DIR=${LOG_DIR:-${OUTPUT_ROOT}/logs}
mkdir -p "${CHECKPOINT_PATH}" "${TENSORBOARD_DIR}" "${DATA_CACHE_PATH}" "${LOG_DIR}"
LOG_FILE=${LOG_FILE:-${LOG_DIR}/train_$(date +%Y%m%d_%H%M%S).log}

export PYTHONPATH="${MEGATRON_ROOT}:${PYTHONPATH:-}"

DISTRIBUTED_ARGS=(
  --nproc_per_node "${GPUS_PER_NODE}"
  --nnodes "${NNODES}"
  --node_rank "${NODE_RANK}"
  --master_addr "${MASTER_ADDR}"
  --master_port "${MASTER_PORT}"
)

MODEL_ARGS=(
  --use-mcore-models
  --num-layers 19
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
  --use-flash-attn
  --attention-backend auto
  --attention-dropout 0.0
  --hidden-dropout 0.0
  --vocab-size "${VOCAB_SIZE}"
  --make-vocab-size-divisible-by "${MAKE_VOCAB_DIVISIBLE_BY}"
  --tensor-model-parallel-size "${TP_SIZE}"
  --pipeline-model-parallel-size "${PP_SIZE}"
  --context-parallel-size "${CP_SIZE}"
)

TRAIN_ARGS=(
  --micro-batch-size "${MICRO_BATCH_SIZE}"
  --global-batch-size "${GLOBAL_BATCH_SIZE}"
  --train-iters "${TRAIN_ITERS}"
  --lr 3.0e-4
  --min-lr 3.0e-5
  --lr-decay-style cosine
  --lr-decay-iters "${LR_DECAY_ITERS}"
  --lr-warmup-iters "${LR_WARMUP_ITERS}"
  --weight-decay 0.1
  --adam-beta1 0.9
  --adam-beta2 0.95
  --clip-grad 1.0
  --bf16
  --use-distributed-optimizer
  --overlap-grad-reduce
  --overlap-param-gather
  --cross-entropy-loss-fusion
  --cross-entropy-fusion-impl native
  --manual-gc
  --manual-gc-interval 100
  --no-check-for-nan-in-loss-and-grad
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
  --log-interval "${LOG_INTERVAL:-1}"
  --eval-interval "${EVAL_INTERVAL:-1000}"
  --eval-iters "${EVAL_ITERS:-10}"
  --save-interval "${SAVE_INTERVAL:-1000}"
  --save "${CHECKPOINT_PATH}"
  --tensorboard-dir "${TENSORBOARD_DIR}"
  --log-throughput
  --log-timers-to-tensorboard
  --log-validation-ppl-to-tensorboard
  --ckpt-format torch_dist
  --auto-detect-ckpt-format
  --distributed-timeout-minutes 60
)

if [[ "${RESUME:-0}" == "1" ]]; then
  OUTPUT_ARGS+=(--load "${CHECKPOINT_PATH}")
fi

{
  echo "Launching GPT 1B FineWeb-100B baseline"
  echo "Training dtype: ${TRAIN_DTYPE} fp8_args=${FP8_ARGS[*]:-<none>}"
  echo "Data prefix: ${DATA_PREFIX}"
  echo "Tokenizer: ${TOKENIZER_MODEL}"
  echo "Layers: decoder=10 hidden=2048 ffn=5504"
  echo "Tokens/iter=${TOKENS_PER_ITER} train_iters=${TRAIN_ITERS} warmup_iters=${LR_WARMUP_ITERS}"
  printf '%q ' "${TORCH_LAUNCH[@]}" "${DISTRIBUTED_ARGS[@]}" "${MEGATRON_ROOT}/pretrain_gpt.py" \
    "${MODEL_ARGS[@]}" "${TRAIN_ARGS[@]}" "${DATA_ARGS[@]}" "${OUTPUT_ARGS[@]}" --distributed-backend nccl
  echo
} | tee -a "${LOG_FILE}"

"${TORCH_LAUNCH[@]}" "${DISTRIBUTED_ARGS[@]}" \
  "${MEGATRON_ROOT}/pretrain_gpt.py" \
  "${MODEL_ARGS[@]}" \
  "${TRAIN_ARGS[@]}" \
  "${DATA_ARGS[@]}" \
  "${OUTPUT_ARGS[@]}" \
  --distributed-backend nccl 2>&1 | tee -a "${LOG_FILE}"
