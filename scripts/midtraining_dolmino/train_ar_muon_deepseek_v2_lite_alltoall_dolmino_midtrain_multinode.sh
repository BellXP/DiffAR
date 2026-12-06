#!/usr/bin/env bash
set -euo pipefail

# Multi-node Dolmino midtraining launcher for baseline AR (Megatron GPT) DeepSeek-V2-Lite.
# Defaults preserve the Dolma3 pretraining architecture and training setup from:
#   deepseek-v3-local/scripts/09_train_muon_deepseek_v2_lite_alltoall_dolma3_multinode.sh

DEEPSEEK_ROOT="${DEEPSEEK_ROOT:-}"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
: "${DEEPSEEK_ROOT:?Set DEEPSEEK_ROOT to the DeepSeek training repository (see README, Quickstart)}"
VENV_PATH="${VENV_PATH:-${VENV_ROOT:-${DEEPSEEK_ROOT}/.venv}}"
: "${VENV_PATH:?Set VENV_PATH to the Python virtual environment (see README, Quickstart)}"
MEGATRON_PATH="${MEGATRON_PATH:-${MEGATRON_ROOT:-${PROJECT_ROOT}/third_party/Megatron-LM}}"
: "${MEGATRON_PATH:?Set MEGATRON_PATH to the Megatron-LM checkout (see README, Quickstart)}"
DEEPSEEK_HF_CACHE="${DEEPSEEK_HF_CACHE:-${HF_HUB_CACHE:-${HF_HOME:+${HF_HOME}/hub}}}"
: "${DEEPSEEK_HF_CACHE:?Set DEEPSEEK_HF_CACHE (or HF_HOME) to the Hugging Face hub cache holding the DeepSeek-V3 tokenizer (see README, Quickstart)}"
NODE_RANK="${NODE_RANK:-0}"

OUTPUT_DIR="${OUTPUT_DIR:-${DEEPSEEK_ROOT}/outputs/dolma3-muon-dolmino-100b-midtrain}"
LOG_DIR="${LOG_DIR:-${OUTPUT_DIR}/logs}"
RUN_TS="$(date +%Y%m%d_%H%M%S)"
LOG_RUN_DIR="${LOG_RUN_DIR:-${LOG_DIR}/run_${RUN_TS}}"
LOG_FILE="${LOG_FILE:-${LOG_RUN_DIR}/train_node${NODE_RANK}.log}"
DRY_RUN="${DRY_RUN:-0}"
PRECISION="${PRECISION:-bf16}"

PRETRAIN_CHECKPOINT_DIR="${PRETRAIN_CHECKPOINT_DIR:-${DEEPSEEK_ROOT}/outputs/dolma3-muon-1200b-lr7e-4/checkpoints}"
INIT_FROM_PRETRAIN="${INIT_FROM_PRETRAIN:-1}"
RESUME="${RESUME:-0}"
PRETRAIN_CKPT_STEP="${PRETRAIN_CKPT_STEP:-}"

usage() {
  cat <<EOF
Usage: $0 [--dry-run] [-h|--help]

Key environment overrides:
  DATA_ROOT, PRETRAIN_CHECKPOINT_DIR, INIT_FROM_PRETRAIN, RESUME,
  TOTAL_TOKENS, WARMUP_TOKENS, LR, MIN_LR, SEQ_LEN, OUTPUT_DIR.
EOF
}

is_enabled() {
  case "${1,,}" in
    1|true|yes|on) return 0 ;;
    0|false|no|off|"") return 1 ;;
    *)
      echo "Expected boolean value, got: $1" >&2
      exit 1
      ;;
  esac
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      DRY_RUN="1"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

if is_enabled "${INIT_FROM_PRETRAIN}" && is_enabled "${RESUME}"; then
  echo "INIT_FROM_PRETRAIN=1 and RESUME=1 are mutually exclusive." >&2
  exit 1
fi

mkdir -p "${OUTPUT_DIR}/checkpoints" "${OUTPUT_DIR}/tensorboard" "${OUTPUT_DIR}/data_cache" "${LOG_RUN_DIR}"
exec > >(tee -a "${LOG_FILE}") 2>&1

if [[ ! -d "${VENV_PATH}" ]]; then
  echo "Virtual environment not found at ${VENV_PATH}" >&2
  exit 1
fi
if [[ ! -f "${MEGATRON_PATH}/pretrain_gpt.py" ]]; then
  echo "Cannot find pretrain_gpt.py under ${MEGATRON_PATH}" >&2
  exit 1
fi

MOCK_DATA="${MOCK_DATA:-0}"
DATA_ROOT="${DATA_ROOT:-}"
DATA_CACHE_PATH="${DATA_CACHE_PATH:-${OUTPUT_DIR}/data_cache}"
if is_enabled "${MOCK_DATA}"; then
  DATA_PREFIXES=("${MOCK_DATA_PREFIX:-mock}")
  echo "MOCK_DATA=1; skipping dataset shard scan."
else
  : "${DATA_ROOT:?Set DATA_ROOT to the Megatron indexed dataset directory (see README, Quickstart)}"
  if [[ ! -d "${DATA_ROOT}" ]]; then
    echo "Missing dataset directory: ${DATA_ROOT}" >&2
    echo "Run scripts/midtraining_dolmino/prepare_dolmino_megatron_data.sh first, or set DATA_ROOT." >&2
    exit 1
  fi

  echo "Scanning dataset shards under: ${DATA_ROOT}"
  mapfile -t DATA_PREFIXES < <("${VENV_PATH}/bin/python" - <<'PY' "${DATA_ROOT}" "${DATA_PREFIX_LIMIT:-0}"
import os
import sys

data_root = sys.argv[1]
limit = int(sys.argv[2])
prefixes = []
for root, _, files in os.walk(data_root):
    for name in files:
        if name.endswith(".idx"):
            prefixes.append(os.path.join(root, name[:-4]))

for p in sorted(prefixes)[: limit or None]:
    print(p)
PY
  )
fi
if [[ "${#DATA_PREFIXES[@]}" -eq 0 ]]; then
  echo "No Megatron dataset shards found under ${DATA_ROOT}" >&2
  exit 1
fi

if ! is_enabled "${MOCK_DATA}"; then
  for prefix in "${DATA_PREFIXES[@]}"; do
    if [[ ! -f "${prefix}.bin" || ! -f "${prefix}.idx" ]]; then
      echo "Missing dataset files for shard prefix: ${prefix}" >&2
      exit 1
    fi
  done
fi

if is_enabled "${INIT_FROM_PRETRAIN}"; then
  if [[ ! -d "${PRETRAIN_CHECKPOINT_DIR}" ]]; then
    echo "Missing PRETRAIN_CHECKPOINT_DIR: ${PRETRAIN_CHECKPOINT_DIR}" >&2
    exit 1
  fi
  if [[ ! -f "${PRETRAIN_CHECKPOINT_DIR}/latest_checkpointed_iteration.txt" && -z "${PRETRAIN_CKPT_STEP}" ]]; then
    echo "PRETRAIN_CHECKPOINT_DIR lacks latest_checkpointed_iteration.txt; set PRETRAIN_CKPT_STEP if this is intentional." >&2
    exit 1
  fi
fi

source "${VENV_PATH}/bin/activate"
PYTHON="${PYTHON:-${VENV_PATH}/bin/python}"
export PYTHONPATH="${MEGATRON_PATH}:${PYTHONPATH:-}"

export TORCH_NCCL_AVOID_RECORD_STREAMS=1
export NVTE_ALLOW_NONDETERMINISTIC_ALGO=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_NVLS_ENABLE=1
export PYTHONWARNINGS=ignore
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-32}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-eth0}"

HOST_GPU_NUM="${HOST_GPU_NUM:-${GPUS_PER_NODE:-8}}"
HOST_NUM="${HOST_NUM:-${NNODES:-1}}"
MASTER_ADDR="${MASTER_ADDR:-}"
MASTER_PORT="${MASTER_PORT:-6000}"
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

WORLD_SIZE=$(( GPUS_PER_NODE * NNODES ))

EP_SIZE="${EP_SIZE:-8}"
SEQ_LEN="${SEQ_LEN:-4096}"
MBS="${MBS:-4}"
GBS="${GBS:-2048}"
INIT_METHOD_STD="${INIT_METHOD_STD:-0.006}"
OVERWRITE_MUONS_SCALE_FACTOR="${OVERWRITE_MUONS_SCALE_FACTOR:-}"
MUON_EXTRA_SCALE_FACTOR="${MUON_EXTRA_SCALE_FACTOR:-0.2}"
TOTAL_TOKENS="${TOTAL_TOKENS:-100000000000}"
TOKENS_PER_ITER=$(( GBS * SEQ_LEN ))
TRAIN_ITERS="${TRAIN_ITERS:-$(( (TOTAL_TOKENS + TOKENS_PER_ITER - 1) / TOKENS_PER_ITER ))}"
LR_DECAY_ITERS="${LR_DECAY_ITERS:-${TRAIN_ITERS}}"
WARMUP_TOKENS="${WARMUP_TOKENS:-1000000000}"
LR_WARMUP_ITERS="${LR_WARMUP_ITERS:-$(( (WARMUP_TOKENS + TOKENS_PER_ITER - 1) / TOKENS_PER_ITER ))}"
if (( LR_DECAY_ITERS > TRAIN_ITERS )); then
  LR_DECAY_ITERS="${TRAIN_ITERS}"
fi
if (( LR_WARMUP_ITERS >= LR_DECAY_ITERS )); then
  LR_WARMUP_ITERS=$(( LR_DECAY_ITERS > 1 ? LR_DECAY_ITERS - 1 : 0 ))
fi
if (( LR_WARMUP_ITERS >= LR_DECAY_ITERS )); then
  echo "Invalid LR schedule: train-iters=${TRAIN_ITERS}, decay-iters=${LR_DECAY_ITERS}, warmup-iters=${LR_WARMUP_ITERS}" >&2
  echo "Megatron requires lr-warmup-iters < lr-decay-iters <= train-iters." >&2
  exit 1
fi
OPTIMIZER="${OPTIMIZER:-dist_muon}"
PRINT_MODEL="${PRINT_MODEL:-1}"

case "${PRECISION}" in
  bf16|fp8) ;;
  *)
    echo "Invalid PRECISION=${PRECISION}; expected bf16 or fp8." >&2
    exit 1
    ;;
esac

export HF_HOME="${HF_HOME:-$(dirname "${DEEPSEEK_HF_CACHE}")}"

LOCAL_DEEPSEEK_TOKENIZER_SNAPSHOT="${LOCAL_DEEPSEEK_TOKENIZER_SNAPSHOT:-${DEEPSEEK_HF_CACHE}/models--deepseek-ai--DeepSeek-V3/snapshots/e815299b0bcbac849fa540c768ef21845365c9eb}"
TOKENIZER_MODEL="${TOKENIZER_MODEL:-${LOCAL_DEEPSEEK_TOKENIZER_SNAPSHOT}}"
if [[ -z "${TOKENIZER_MODEL}" ]]; then
  TOKENIZER_MODEL="deepseek-ai/DeepSeek-V3"
fi

if [[ "${NNODES}" -gt 1 && ! -d "${TOKENIZER_MODEL}" ]]; then
  if [[ "${ALLOW_REMOTE_HF_TOKENIZER:-0}" != "1" ]]; then
    echo "Multi-node runs need TOKENIZER_MODEL to be a local directory on every node: ${TOKENIZER_MODEL}" >&2
    exit 1
  fi
fi

DISTRIBUTED_ARGS=(
  --nproc_per_node "${GPUS_PER_NODE}"
  --nnodes "${NNODES}"
  --node_rank "${NODE_RANK}"
  --master_addr "${MASTER_ADDR}"
  --master_port "${MASTER_PORT}"
)

MODEL_ARGS=(
  --use-mcore-models
  --transformer-impl transformer_engine
  --use-flash-attn
  --num-layers 27
  --hidden-size 2048
  --ffn-hidden-size 11264
  --num-attention-heads 16
  --kv-channels 128
  --seq-length "${SEQ_LEN}"
  --max-position-embeddings "${SEQ_LEN}"
  --position-embedding-type rope
  --rotary-base 10000
  --init-method-std "${INIT_METHOD_STD}"
  --normalization RMSNorm
  --norm-epsilon 1e-6
  --swiglu
  --disable-bias-linear
  --untie-embeddings-and-output-weights
  --multi-latent-attention
  --qk-layernorm
  --make-vocab-size-divisible-by 128
)

MOE_ARGS=(
  --num-experts 64
  --expert-model-parallel-size "${EP_SIZE}"
  --expert-tensor-parallel-size 1
  --moe-layer-freq "([0]+[1]*26)"
  --moe-ffn-hidden-size 1408
  --moe-shared-expert-intermediate-size 2816
  --moe-router-load-balancing-type seq_aux_loss
  --moe-router-topk 6
  --moe-router-topk-scaling-factor 2.446
  --moe-router-score-function sigmoid
  --moe-router-enable-expert-bias
  --moe-router-bias-update-rate 1e-3
  --moe-router-dtype fp32
  --moe-grouped-gemm
  --moe-router-fusion
  --moe-aux-loss-coeff 1e-3
  --moe-token-dispatcher-type alltoall
  --moe-permute-fusion
)

MLA_ARGS=(
  --kv-lora-rank 512
  --qk-head-dim 128
  --qk-pos-emb-head-dim 64
  --v-head-dim 128
  --rotary-scaling-factor 40
  --mscale 1.0
  --mscale-all-dim 1.0
)

TRAINING_ARGS=(
  --micro-batch-size "${MBS}"
  --global-batch-size "${GBS}"
  --train-iters "${TRAIN_ITERS}"
  --lr-decay-iters "${LR_DECAY_ITERS}"
  --optimizer "${OPTIMIZER}"
  --muons-projection-mode tp_local
  --muon-extra-scale-factor "${MUON_EXTRA_SCALE_FACTOR}"
  --muons-include-router-params
  --lr "${LR:-7e-5}"
  --min-lr "${MIN_LR:-7e-6}"
  --lr-decay-style cosine
  --lr-warmup-iters "${LR_WARMUP_ITERS}"
  --adam-beta1 0.9
  --adam-beta2 0.95
  --weight-decay 0.1
  --clip-grad 1.0
  --bf16
  --attention-dropout 0.0
  --hidden-dropout 0.0
  --overlap-grad-reduce
  --overlap-moe-expert-parallel-comm
  --disable-muons-linear-replacement
  --cross-entropy-loss-fusion
  --cross-entropy-fusion-impl native
  --manual-gc
  --manual-gc-interval 10
  --no-check-for-nan-in-loss-and-grad
  --tensor-model-parallel-size 1
  --pipeline-model-parallel-size 1
  --context-parallel-size 1
  --enable-experimental
)

if [[ "${PRINT_MODEL}" == "1" ]]; then
  TRAINING_ARGS+=(--print-model --print-model-max-lines 4000)
fi

case "${OPTIMIZER}" in
  muon|muons|dist_muon|dist_muons) ;;
  *)
    TRAINING_ARGS+=(--use-distributed-optimizer --overlap-param-gather)
    ;;
esac

if [[ -n "${OVERWRITE_MUONS_SCALE_FACTOR}" ]]; then
  TRAINING_ARGS+=(--muons-overwrite-scale-factor "${OVERWRITE_MUONS_SCALE_FACTOR}")
fi
if [[ -n "${TRAINING_EXTRA_ARGS:-}" ]]; then
  read -r -a TRAINING_EXTRA_ARGS_ARRAY <<< "${TRAINING_EXTRA_ARGS}"
  TRAINING_ARGS+=("${TRAINING_EXTRA_ARGS_ARRAY[@]}")
fi

DATA_ARGS=(
  --data-path
  "${DATA_PREFIXES[@]}"
  --tokenizer-type HuggingFaceTokenizer
  --tokenizer-model "${TOKENIZER_MODEL}"
  --trust-remote-code
  --split "${MEGATRON_SPLIT:-${DATA_SPLIT:-99.9,0.1,0}}"
  --data-cache-path "${DATA_CACHE_PATH}"
  --no-create-attention-mask-in-dataloader
  --num-workers "${NUM_WORKERS:-1}"
)
if is_enabled "${MOCK_DATA}"; then
  DATA_ARGS+=(--mock-data)
fi
if [[ -n "${DATA_EXTRA_ARGS:-}" ]]; then
  read -r -a DATA_EXTRA_ARGS_ARRAY <<< "${DATA_EXTRA_ARGS}"
  DATA_ARGS+=("${DATA_EXTRA_ARGS_ARRAY[@]}")
fi

LOGGING_ARGS=(
  --log-interval "${LOG_INTERVAL:-1}"
  --eval-iters "${EVAL_ITERS:-8}"
  --eval-interval "${EVAL_INTERVAL:-1000}"
  --save-interval "${SAVE_INTERVAL:-5000}"
  --log-throughput
  --log-timers-to-tensorboard
  --log-memory-to-tensorboard
  --log-validation-ppl-to-tensorboard
  --tensorboard-dir "${OUTPUT_DIR}/tensorboard"
  --save "${OUTPUT_DIR}/checkpoints"
  --ckpt-format torch_dist
  --auto-detect-ckpt-format
  --distributed-timeout-minutes 60
)

if is_enabled "${RESUME}"; then
  LOGGING_ARGS+=(--load "${OUTPUT_DIR}/checkpoints")
  LOAD_MODE="resume-midtraining"
elif is_enabled "${INIT_FROM_PRETRAIN}"; then
  LOGGING_ARGS+=(--load "${PRETRAIN_CHECKPOINT_DIR}" --finetune --no-load-optim --no-load-rng --ckpt-fully-parallel-load)
  LOAD_MODE="init-from-pretrain-weights"
  if [[ -n "${PRETRAIN_CKPT_STEP}" ]]; then
    LOGGING_ARGS+=(--ckpt-step "${PRETRAIN_CKPT_STEP}")
  fi
else
  LOGGING_ARGS+=(--finetune --no-load-optim --no-load-rng)
  LOAD_MODE="fresh-midtraining"
fi

cd "${MEGATRON_PATH}"

"${PYTHON}" - <<'PY'
import megatron
print("Using megatron from:", list(megatron.__path__))
PY

PRETRAIN_TRACKER="${PRETRAIN_CHECKPOINT_DIR}/latest_checkpointed_iteration.txt"
if [[ -n "${PRETRAIN_CKPT_STEP}" ]]; then
  PRETRAIN_ITERATION="${PRETRAIN_CKPT_STEP}"
elif [[ -f "${PRETRAIN_TRACKER}" ]]; then
  PRETRAIN_ITERATION="$(python - <<'PY' "${PRETRAIN_TRACKER}"
import sys
print(open(sys.argv[1], encoding="utf-8").read().strip().rstrip("}"))
PY
)"
else
  PRETRAIN_ITERATION="<unknown>"
fi

echo "Launching baseline AR Dolmino midtraining..."
echo "Load mode: ${LOAD_MODE}"
echo "Pretrain checkpoint dir: ${PRETRAIN_CHECKPOINT_DIR}"
echo "Pretrain checkpoint iteration: ${PRETRAIN_ITERATION}"
echo "Output dir: ${OUTPUT_DIR}"
echo "Data root: ${DATA_ROOT}"
echo "Mock data: ${MOCK_DATA}"
echo "Data cache: ${DATA_CACHE_PATH}"
echo "Dataset shards: ${#DATA_PREFIXES[@]}"
echo "Tokenizer: ${TOKENIZER_MODEL}"
echo "Nodes(HOST_NUM): ${HOST_NUM}, GPUs/node(HOST_GPU_NUM): ${HOST_GPU_NUM}, world-size: ${WORLD_SIZE}"
echo "Node rank: ${NODE_RANK}, master: ${MASTER_ADDR}:${MASTER_PORT}"
echo "EP: ${EP_SIZE}, iters: ${TRAIN_ITERS}, seq: ${SEQ_LEN}"
echo "Global batch: ${GBS}, micro batch: ${MBS}, tokens/iter: ${TOKENS_PER_ITER}, target tokens: ${TOTAL_TOKENS}"
echo "Precision: ${PRECISION}"
echo "Init method std: ${INIT_METHOD_STD}"
echo "Log file: ${LOG_FILE}"
echo "LR config: lr=${LR:-7e-5}, min-lr=${MIN_LR:-7e-6}, warmup-iters=${LR_WARMUP_ITERS}, warmup-tokens=${WARMUP_TOKENS}, decay-iters=${LR_DECAY_ITERS}"
echo "Launch command:"
printf '%q ' "${PYTHON}" -m torch.distributed.run "${DISTRIBUTED_ARGS[@]}" pretrain_gpt.py \
  "${MODEL_ARGS[@]}" "${MOE_ARGS[@]}" "${MLA_ARGS[@]}" "${TRAINING_ARGS[@]}" "${DATA_ARGS[@]}" "${LOGGING_ARGS[@]}"
echo

if is_enabled "${DRY_RUN}"; then
  echo "DRY_RUN=1; launch command printed without starting training."
  exit 0
fi

"${PYTHON}" -m torch.distributed.run "${DISTRIBUTED_ARGS[@]}" pretrain_gpt.py \
  "${MODEL_ARGS[@]}" \
  "${MOE_ARGS[@]}" \
  "${MLA_ARGS[@]}" \
  "${TRAINING_ARGS[@]}" \
  "${DATA_ARGS[@]}" \
  "${LOGGING_ARGS[@]}"
