#!/usr/bin/env bash
set -euo pipefail

# Multi-node Dolmino midtraining launcher for the E2D2 DeepSeek-V2-Lite run.
# Defaults preserve the logged Dolma3 pretraining architecture and objective.

PROJECT_ROOT="${PROJECT_ROOT:-}"
: "${PROJECT_ROOT:?Set PROJECT_ROOT to the DiffAR repository checkout (see README, Quickstart)}"
VENV_PATH="${VENV_PATH:-${VENV_ROOT:-}}"
: "${VENV_PATH:?Set VENV_PATH to the Python virtual environment (see README, Quickstart)}"
MEGATRON_PATH="${MEGATRON_PATH:-${MEGATRON_ROOT:-${PROJECT_ROOT}/third_party/Megatron-LM}}"
: "${MEGATRON_PATH:?Set MEGATRON_PATH to the Megatron-LM checkout (see README, Quickstart)}"
EMERGING_OPTIMIZERS_ROOT="${EMERGING_OPTIMIZERS_ROOT:-${PROJECT_ROOT}/third_party/Emerging-Optimizers}"
DEEPSEEK_HF_CACHE="${DEEPSEEK_HF_CACHE:-${HF_HUB_CACHE:-${HF_HOME:+${HF_HOME}/hub}}}"
: "${DEEPSEEK_HF_CACHE:?Set DEEPSEEK_HF_CACHE (or HF_HOME) to the Hugging Face hub cache holding the DeepSeek-V3 tokenizer (see README, Quickstart)}"
NODE_RANK="${NODE_RANK:-0}"

OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_ROOT}/out/e2d2_16b_dolmino_midtrain_from_dolma3_1200b}"
LOG_DIR="${LOG_DIR:-${OUTPUT_DIR}/logs}"
RUN_TS="$(date +%Y%m%d_%H%M%S)"
LOG_RUN_DIR="${LOG_RUN_DIR:-${LOG_DIR}/run_${RUN_TS}}"
LOG_FILE="${LOG_FILE:-${LOG_RUN_DIR}/train_node${NODE_RANK}.log}"
DRY_RUN="${DRY_RUN:-0}"

PRETRAIN_CHECKPOINT_DIR="${PRETRAIN_CHECKPOINT_DIR:-${PROJECT_ROOT}/out/e2d2_16b_dolma3_muon_1200b/checkpoints}"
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

append_bool_flag() {
  local value="$1"
  local flag="$2"
  local name="$3"
  case "${value,,}" in
    1|true|yes|on) BOOL_FLAGS+=("${flag}") ;;
    0|false|no|off|"") ;;
    *)
      echo "Invalid ${name}=${value}; expected boolean." >&2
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
if [[ ! -f "${PROJECT_ROOT}/megatron_e2d2/pretrain_e2d2_ar.py" ]]; then
  echo "Cannot find E2D2 pretrain script under ${PROJECT_ROOT}" >&2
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
export PYTHONPATH="${PROJECT_ROOT}:${MEGATRON_PATH}:${PYTHONPATH:-}"
if [[ -d "${EMERGING_OPTIMIZERS_ROOT}" ]]; then
  export PYTHONPATH="${EMERGING_OPTIMIZERS_ROOT}:${PYTHONPATH}"
fi

export TORCH_NCCL_AVOID_RECORD_STREAMS=1
export NVTE_ALLOW_NONDETERMINISTIC_ALGO=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_NVLS_ENABLE=1
export PYTHONWARNINGS=ignore
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-1}"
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
ETP_SIZE="${ETP_SIZE:-1}"
TP_SIZE="${TP_SIZE:-1}"
PP_SIZE="${PP_SIZE:-1}"
CP_SIZE="${CP_SIZE:-1}"
SEQ_LEN="${SEQ_LEN:-4096}"
MAX_POSITION_EMBEDDINGS="${MAX_POSITION_EMBEDDINGS:-${SEQ_LEN}}"
MBS="${MBS:-2}"
GBS="${GBS:-2048}"
INIT_METHOD_STD="${INIT_METHOD_STD:-0.006}"
OVERWRITE_MUONS_SCALE_FACTOR="${OVERWRITE_MUONS_SCALE_FACTOR:-${MUONS_OVERWRITE_SCALE_FACTOR:-}}"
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
DISABLE_NAN_CHECK="${DISABLE_NAN_CHECK:-1}"

E2_LAYERS="${E2_LAYERS:-13}"
D2_LAYERS="${D2_LAYERS:-14}"
if [[ $(( E2_LAYERS + D2_LAYERS )) -ne 27 && "${MOE_LAYER_FREQ:-([0]+[1]*26)}" == "([0]+[1]*26)" ]]; then
  echo "Default DeepSeek MoE layer pattern requires E2_LAYERS + D2_LAYERS == 27, got $(( E2_LAYERS + D2_LAYERS ))." >&2
  exit 1
fi

if (( SEQ_LEN % ${E2D2_DIFF_BLOCK_SIZE:-64} != 0 )); then
  echo "SEQ_LEN=${SEQ_LEN} must be divisible by E2D2_DIFF_BLOCK_SIZE=${E2D2_DIFF_BLOCK_SIZE:-64}." >&2
  exit 1
fi

E2D2_ATTENTION_BACKEND="${E2D2_ATTENTION_BACKEND:-flex}"
E2D2_DIFF_BLOCK_SIZE="${E2D2_DIFF_BLOCK_SIZE:-64}"
E2D2_CORRUPTION_MODE="${E2D2_CORRUPTION_MODE:-random_mask}"
E2D2_HYBRID_RANDOM_MASK_PROB="${E2D2_HYBRID_RANDOM_MASK_PROB:-0.5}"
E2D2_DECODER_CONDITIONING="${E2D2_DECODER_CONDITIONING:-ar_prefix_with_causal_clean_stream}"
E2D2_CLEAN_COMPRESSION="${E2D2_CLEAN_COMPRESSION:-none}"
E2D2_CLEAN_COMPRESSION_RATE="${E2D2_CLEAN_COMPRESSION_RATE:-1}"
E2D2_CLEAN_QFORMER_NUM_LAYERS="${E2D2_CLEAN_QFORMER_NUM_LAYERS:-1}"
E2D2_CLEAN_STREAM_LOSS_WEIGHT="${E2D2_CLEAN_STREAM_LOSS_WEIGHT:-2.0}"
E2D2_NOISY_STREAM_LOSS_WEIGHT="${E2D2_NOISY_STREAM_LOSS_WEIGHT:-1.0}"
E2D2_SELF_CORRECTION_LOSS_WEIGHT="${E2D2_SELF_CORRECTION_LOSS_WEIGHT:-0.0}"
E2D2_SELF_CORRECTION_WEIGHT_MODE="${E2D2_SELF_CORRECTION_WEIGHT_MODE:-mask_probability}"
E2D2_CORRECTOR_ATTENTION="${E2D2_CORRECTOR_ATTENTION:-bidirectional}"
E2D2_CORRECTOR_PREFIX_SOURCE="${E2D2_CORRECTOR_PREFIX_SOURCE:-y_pred}"
E2D2_CORRECTION_LOSS_MODE="${E2D2_CORRECTION_LOSS_MODE:-all_ce}"
E2D2_CORRECTION_PREDICTION_MODE="${E2D2_CORRECTION_PREDICTION_MODE:-argmax}"
E2D2_CORRECTION_SAMPLE_TEMPERATURE="${E2D2_CORRECTION_SAMPLE_TEMPERATURE:-1.0}"
E2D2_MASKED_LOSS_ONLY="${E2D2_MASKED_LOSS_ONLY:-1}"
MOE_OVERLAP_EXPERT_PARALLEL_COMM="${MOE_OVERLAP_EXPERT_PARALLEL_COMM:-0}"
CROSS_ENTROPY_FUSION_IMPL="${CROSS_ENTROPY_FUSION_IMPL:-native}"

case "${OPTIMIZER}" in
  adam|sgd|muon|muons|dist_muon|dist_muons) ;;
  *)
    echo "Invalid OPTIMIZER=${OPTIMIZER}; expected adam, sgd, muon, muons, dist_muon, or dist_muons." >&2
    exit 1
    ;;
esac

if [[ "${E2D2_ATTENTION_BACKEND}" == "magi" ]]; then
  echo "This launcher preserves the DeepSeek comparison MLA path; choose E2D2_ATTENTION_BACKEND=dense or flex, not magi." >&2
  exit 1
fi
if is_enabled "${MOE_OVERLAP_EXPERT_PARALLEL_COMM}"; then
  echo "E2D2 cannot enable --overlap-moe-expert-parallel-comm with this model path." >&2
  exit 1
fi
case "${E2D2_CORRECTION_PREDICTION_MODE}" in
  argmax|categorical_sampling) ;;
  *)
    echo "Invalid E2D2_CORRECTION_PREDICTION_MODE=${E2D2_CORRECTION_PREDICTION_MODE}; expected argmax or categorical_sampling." >&2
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

if [[ -z "${VOCAB_SIZE:-}" || -z "${MASK_TOKEN_ID:-}" ]]; then
  mapfile -t TOKENIZER_META < <(python - <<'PY' "${TOKENIZER_MODEL}"
import json
import os
import sys
from pathlib import Path
from transformers import AutoTokenizer, PreTrainedTokenizerFast

tokenizer_model = sys.argv[1]
path = Path(tokenizer_model)

def content(value):
    if isinstance(value, dict):
        return value.get("content")
    return value

def prefer_tokenizer_json(path):
    tokenizer_json = path / "tokenizer.json"
    tokenizer_config = path / "tokenizer_config.json"
    if not tokenizer_json.exists() or not tokenizer_config.exists():
        return False
    cfg = json.loads(tokenizer_config.read_text(encoding="utf-8"))
    tok = json.loads(tokenizer_json.read_text(encoding="utf-8"))
    return (
        cfg.get("tokenizer_class") in {"LlamaTokenizer", "LlamaTokenizerFast"}
        and tok.get("model", {}).get("type") == "BPE"
        and tok.get("decoder", {}).get("type") == "ByteLevel"
    )

if path.is_dir() and prefer_tokenizer_json(path):
    cfg = json.loads((path / "tokenizer_config.json").read_text(encoding="utf-8"))
    tok = PreTrainedTokenizerFast(
        tokenizer_file=str(path / "tokenizer.json"),
        bos_token=content(cfg.get("bos_token")),
        eos_token=content(cfg.get("eos_token")),
        pad_token=content(cfg.get("pad_token")),
        unk_token=content(cfg.get("unk_token")),
        clean_up_tokenization_spaces=cfg.get("clean_up_tokenization_spaces", False),
    )
else:
    tok = AutoTokenizer.from_pretrained(tokenizer_model, trust_remote_code=True, use_fast=True)

canary = tok("The capital of France is", add_special_tokens=False).input_ids
expected = [671, 6102, 294, 8760, 344]
if canary != expected:
    raise SystemExit(f"DeepSeek tokenizer canary failed: expected {expected}, got {canary}")

base_vocab = max(int(getattr(tok, "vocab_size", 0) or 0), len(tok))
if base_vocab <= 0:
    raise SystemExit(f"Could not infer tokenizer vocab size from {tokenizer_model!r}")
print(f"TOKENIZER_BASE_VOCAB_SIZE={base_vocab}")
print(f"DEFAULT_MASK_TOKEN_ID={base_vocab}")
print(f"DEFAULT_E2D2_VOCAB_SIZE={base_vocab + 1}")
PY
)
  for item in "${TOKENIZER_META[@]}"; do
    case "${item}" in
      TOKENIZER_BASE_VOCAB_SIZE=*) TOKENIZER_BASE_VOCAB_SIZE="${item#*=}" ;;
      DEFAULT_MASK_TOKEN_ID=*) DEFAULT_MASK_TOKEN_ID="${item#*=}" ;;
      DEFAULT_E2D2_VOCAB_SIZE=*) DEFAULT_E2D2_VOCAB_SIZE="${item#*=}" ;;
    esac
  done
  VOCAB_SIZE="${VOCAB_SIZE:-${DEFAULT_E2D2_VOCAB_SIZE}}"
  MASK_TOKEN_ID="${MASK_TOKEN_ID:-${DEFAULT_MASK_TOKEN_ID}}"
else
  TOKENIZER_BASE_VOCAB_SIZE="${TOKENIZER_BASE_VOCAB_SIZE:-unknown}"
fi

DISTRIBUTED_ARGS=(
  --nproc_per_node "${GPUS_PER_NODE}"
  --nnodes "${NNODES}"
  --node_rank "${NODE_RANK}"
  --master_addr "${MASTER_ADDR}"
  --master_port "${MASTER_PORT}"
)

MODEL_ARGS=(
  --transformer-impl transformer_engine
  --encoder-num-layers "${E2_LAYERS}"
  --decoder-num-layers "${D2_LAYERS}"
  --hidden-size 2048
  --ffn-hidden-size 11264
  --num-attention-heads 16
  --kv-channels 128
  --seq-length "${SEQ_LEN}"
  --max-position-embeddings "${MAX_POSITION_EMBEDDINGS}"
  --position-embedding-type rope
  --rotary-base 10000
  --init-method-std "${INIT_METHOD_STD}"
  --normalization RMSNorm
  --norm-epsilon 1e-6
  --swiglu
  --disable-bias-linear
  --untie-embeddings-and-output-weights
  --attention-backend auto
  --multi-latent-attention
  --rope-type rope
  --no-rope-fusion
  --make-vocab-size-divisible-by 128
  --vocab-size "${VOCAB_SIZE}"
  --e2d2-mask-token-id "${MASK_TOKEN_ID}"
  --e2d2-diff-block-size "${E2D2_DIFF_BLOCK_SIZE}"
  --e2d2-corruption-mode "${E2D2_CORRUPTION_MODE}"
  --e2d2-hybrid-random-mask-prob "${E2D2_HYBRID_RANDOM_MASK_PROB}"
  --e2d2-attention-backend "${E2D2_ATTENTION_BACKEND}"
  --e2d2-decoder-conditioning "${E2D2_DECODER_CONDITIONING}"
  --e2d2-clean-compression "${E2D2_CLEAN_COMPRESSION}"
  --e2d2-clean-compression-rate "${E2D2_CLEAN_COMPRESSION_RATE}"
  --e2d2-clean-qformer-num-layers "${E2D2_CLEAN_QFORMER_NUM_LAYERS}"
  --e2d2-clean-stream-loss-weight "${E2D2_CLEAN_STREAM_LOSS_WEIGHT}"
  --e2d2-noisy-stream-loss-weight "${E2D2_NOISY_STREAM_LOSS_WEIGHT}"
  --e2d2-self-correction-loss-weight "${E2D2_SELF_CORRECTION_LOSS_WEIGHT}"
  --e2d2-self-correction-weight-mode "${E2D2_SELF_CORRECTION_WEIGHT_MODE}"
  --e2d2-corrector-attention "${E2D2_CORRECTOR_ATTENTION}"
  --e2d2-corrector-prefix-source "${E2D2_CORRECTOR_PREFIX_SOURCE}"
  --e2d2-correction-loss-mode "${E2D2_CORRECTION_LOSS_MODE}"
  --e2d2-correction-prediction-mode "${E2D2_CORRECTION_PREDICTION_MODE}"
  --e2d2-correction-sample-temperature "${E2D2_CORRECTION_SAMPLE_TEMPERATURE}"
)

BOOL_FLAGS=()
append_bool_flag "${E2D2_MASKED_LOSS_ONLY}" "--e2d2-masked-loss-only" "E2D2_MASKED_LOSS_ONLY"
MODEL_ARGS+=("${BOOL_FLAGS[@]}")

MOE_ARGS=(
  --num-experts "${MOE_NUM_EXPERTS:-64}"
  --expert-model-parallel-size "${EP_SIZE}"
  --expert-tensor-parallel-size "${ETP_SIZE}"
  --moe-layer-freq "${MOE_LAYER_FREQ:-([0]+[1]*26)}"
  --moe-ffn-hidden-size "${MOE_FFN_HIDDEN_SIZE:-1408}"
  --moe-shared-expert-intermediate-size "${MOE_SHARED_EXPERT_INTERMEDIATE_SIZE:-2816}"
  --moe-router-load-balancing-type "${MOE_ROUTER_LOAD_BALANCING_TYPE:-seq_aux_loss}"
  --moe-router-topk "${MOE_ROUTER_TOPK:-6}"
  --moe-router-topk-scaling-factor "${MOE_ROUTER_TOPK_SCALING_FACTOR:-2.446}"
  --moe-router-score-function "${MOE_ROUTER_SCORE_FUNCTION:-sigmoid}"
  --moe-router-bias-update-rate "${MOE_ROUTER_BIAS_UPDATE_RATE:-1e-3}"
  --moe-router-dtype "${MOE_ROUTER_DTYPE:-fp32}"
  --moe-aux-loss-coeff "${MOE_AUX_LOSS_COEFF:-1e-3}"
  --moe-token-dispatcher-type "${MOE_TOKEN_DISPATCHER_TYPE:-alltoall}"
)

BOOL_FLAGS=()
append_bool_flag "${MOE_ROUTER_ENABLE_EXPERT_BIAS:-1}" "--moe-router-enable-expert-bias" "MOE_ROUTER_ENABLE_EXPERT_BIAS"
append_bool_flag "${MOE_GROUPED_GEMM:-1}" "--moe-grouped-gemm" "MOE_GROUPED_GEMM"
append_bool_flag "${MOE_ROUTER_FUSION:-1}" "--moe-router-fusion" "MOE_ROUTER_FUSION"
append_bool_flag "${MOE_PERMUTE_FUSION:-1}" "--moe-permute-fusion" "MOE_PERMUTE_FUSION"
MOE_ARGS+=("${BOOL_FLAGS[@]}")

MLA_ARGS=(
  --kv-lora-rank "${MLA_KV_LORA_RANK:-512}"
  --qk-head-dim "${MLA_QK_HEAD_DIM:-128}"
  --qk-pos-emb-head-dim "${MLA_QK_POS_EMB_HEAD_DIM:-64}"
  --v-head-dim "${MLA_V_HEAD_DIM:-128}"
  --rotary-scaling-factor "${MLA_ROTARY_SCALING_FACTOR:-40}"
  --mscale "${MLA_MSCALE:-1.0}"
  --mscale-all-dim "${MLA_MSCALE_ALL_DIM:-1.0}"
)

TRAINING_ARGS=(
  --micro-batch-size "${MBS}"
  --global-batch-size "${GBS}"
  --train-iters "${TRAIN_ITERS}"
  --lr-decay-iters "${LR_DECAY_ITERS}"
  --optimizer "${OPTIMIZER}"
  --muons-projection-mode "${MUONS_PROJECTION_MODE:-tp_local}"
  --muon-extra-scale-factor "${MUON_EXTRA_SCALE_FACTOR}"
  --muons-include-router-params
  --lr "${LR:-7e-5}"
  --min-lr "${MIN_LR:-1e-5}"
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
  --disable-muons-linear-replacement
  --cross-entropy-loss-fusion
  --cross-entropy-fusion-impl "${CROSS_ENTROPY_FUSION_IMPL}"
  --manual-gc
  --manual-gc-interval 10
  --tensor-model-parallel-size "${TP_SIZE}"
  --pipeline-model-parallel-size "${PP_SIZE}"
  --context-parallel-size "${CP_SIZE}"
  --enable-experimental
)

if is_enabled "${DISABLE_NAN_CHECK}"; then
  TRAINING_ARGS+=(--no-check-for-nan-in-loss-and-grad)
fi
if [[ -n "${RECOMPUTE_GRANULARITY:-}" ]]; then
  TRAINING_ARGS+=(--recompute-granularity "${RECOMPUTE_GRANULARITY}")
fi
if [[ -n "${RECOMPUTE_METHOD:-}" ]]; then
  TRAINING_ARGS+=(--recompute-method "${RECOMPUTE_METHOD}")
fi
if [[ -n "${RECOMPUTE_NUM_LAYERS:-}" ]]; then
  TRAINING_ARGS+=(--recompute-num-layers "${RECOMPUTE_NUM_LAYERS}")
fi
if [[ -n "${RECOMPUTE_MODULES:-}" ]]; then
  read -r -a RECOMPUTE_MODULES_ARRAY <<< "${RECOMPUTE_MODULES}"
  TRAINING_ARGS+=(--recompute-modules "${RECOMPUTE_MODULES_ARRAY[@]}")
fi
if [[ "${PRINT_MODEL}" == "1" ]]; then
  TRAINING_ARGS+=(--print-model --print-model-max-lines 4000)
fi

case "${OPTIMIZER}" in
  muon|muons|dist_muon|dist_muons) ;;
  *) TRAINING_ARGS+=(--use-distributed-optimizer --overlap-param-gather) ;;
esac
if [[ -n "${OVERWRITE_MUONS_SCALE_FACTOR}" ]]; then
  TRAINING_ARGS+=(--muons-overwrite-scale-factor "${OVERWRITE_MUONS_SCALE_FACTOR}")
fi
if [[ -n "${TRAINING_EXTRA_ARGS:-}" ]]; then
  read -r -a TRAINING_EXTRA_ARGS_ARRAY <<< "${TRAINING_EXTRA_ARGS}"
  TRAINING_ARGS+=("${TRAINING_EXTRA_ARGS_ARRAY[@]}")
fi

DATA_ARGS=(
  --e2d2-data-format indexed
  --e2d2-data-path "${DATA_PREFIXES[0]}"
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
else
  DATA_ARGS+=(--data-path "${DATA_PREFIXES[@]}")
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
  LOGGING_ARGS+=(--load "${PRETRAIN_CHECKPOINT_DIR}" --finetune --no-load-optim --no-load-rng)
  LOAD_MODE="init-from-pretrain-weights"
  if [[ -n "${PRETRAIN_CKPT_STEP}" ]]; then
    LOGGING_ARGS+=(--ckpt-step "${PRETRAIN_CKPT_STEP}")
  fi
else
  LOGGING_ARGS+=(--finetune --no-load-optim --no-load-rng)
  LOAD_MODE="fresh-midtraining"
fi

cd "${PROJECT_ROOT}"

python - <<'PY'
import megatron
import megatron_e2d2
print("Using megatron from:", list(megatron.__path__))
print("Using megatron_e2d2 from:", getattr(megatron_e2d2, "__file__", "<namespace>"))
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

echo "Launching E2D2 Dolmino midtraining..."
echo "Load mode: ${LOAD_MODE}"
echo "Pretrain checkpoint dir: ${PRETRAIN_CHECKPOINT_DIR}"
echo "Pretrain checkpoint iteration: ${PRETRAIN_ITERATION}"
if [[ "${PRETRAIN_ITERATION}" == "125000" ]]; then
  echo "WARNING: visible pretraining checkpoint is 125000, while the logged 1.2T schedule target was 143052. Verify this is the intended source."
fi
echo "Output dir: ${OUTPUT_DIR}"
echo "Data root: ${DATA_ROOT}"
echo "Mock data: ${MOCK_DATA}"
echo "Data cache: ${DATA_CACHE_PATH}"
echo "Dataset shards: ${#DATA_PREFIXES[@]}"
echo "Primary E2D2 dataset path arg: ${DATA_PREFIXES[0]}"
echo "Tokenizer: ${TOKENIZER_MODEL}"
echo "Tokenizer base vocab: ${TOKENIZER_BASE_VOCAB_SIZE}"
echo "E2D2 vocab size: ${VOCAB_SIZE}, mask token id: ${MASK_TOKEN_ID}, make-vocab-divisible-by=128"
echo "Nodes(HOST_NUM): ${HOST_NUM}, GPUs/node(HOST_GPU_NUM): ${HOST_GPU_NUM}, world-size: ${WORLD_SIZE}"
echo "Node rank: ${NODE_RANK}, master: ${MASTER_ADDR}:${MASTER_PORT}"
echo "Parallelism: TP=${TP_SIZE}, PP=${PP_SIZE}, CP=${CP_SIZE}, EP=${EP_SIZE}, ETP=${ETP_SIZE}"
echo "Layers: encoder=${E2_LAYERS}, decoder=${D2_LAYERS}, total=$((E2_LAYERS + D2_LAYERS)), hidden=2048, dense_ffn=11264"
echo "E2D2: block=${E2D2_DIFF_BLOCK_SIZE}, backend=${E2D2_ATTENTION_BACKEND}, conditioning=${E2D2_DECODER_CONDITIONING}, masked_loss_only=${E2D2_MASKED_LOSS_ONLY}"
echo "E2D2 loss weights: clean=${E2D2_CLEAN_STREAM_LOSS_WEIGHT}, noisy=${E2D2_NOISY_STREAM_LOSS_WEIGHT}"
echo "E2D2 self correction: weight=${E2D2_SELF_CORRECTION_LOSS_WEIGHT}, mode=${E2D2_SELF_CORRECTION_WEIGHT_MODE}, attention=${E2D2_CORRECTOR_ATTENTION}, prefix_source=${E2D2_CORRECTOR_PREFIX_SOURCE}, loss_mode=${E2D2_CORRECTION_LOSS_MODE}, prediction_mode=${E2D2_CORRECTION_PREDICTION_MODE}, sample_temperature=${E2D2_CORRECTION_SAMPLE_TEMPERATURE}"
echo "MoE args: ${MOE_ARGS[*]}"
echo "MLA args: ${MLA_ARGS[*]}"
echo "Recompute: granularity=${RECOMPUTE_GRANULARITY:-<none>} method=${RECOMPUTE_METHOD:-<none>} num_layers=${RECOMPUTE_NUM_LAYERS:-<none>} modules=${RECOMPUTE_MODULES:-<none>}"
echo "Cross entropy fusion impl: ${CROSS_ENTROPY_FUSION_IMPL}"
echo "Optimizer: ${OPTIMIZER}, Muon extra scale=${MUON_EXTRA_SCALE_FACTOR}, overwrite=${OVERWRITE_MUONS_SCALE_FACTOR:-<none>}"
echo "Iters: ${TRAIN_ITERS}, seq: ${SEQ_LEN}, global batch: ${GBS}, micro batch: ${MBS}, tokens/iter: ${TOKENS_PER_ITER}, target tokens: ${TOTAL_TOKENS}"
echo "Precision: bf16"
echo "Init method std: ${INIT_METHOD_STD}"
echo "Log file: ${LOG_FILE}"
echo "LR config: lr=${LR:-7e-5}, min-lr=${MIN_LR:-1e-5}, warmup-iters=${LR_WARMUP_ITERS}, warmup-tokens=${WARMUP_TOKENS}, decay-iters=${LR_DECAY_ITERS}"
echo "Launch command:"
printf '%q ' python -m torch.distributed.run "${DISTRIBUTED_ARGS[@]}" "${PROJECT_ROOT}/megatron_e2d2/pretrain_e2d2_ar.py" \
  "${MODEL_ARGS[@]}" "${MOE_ARGS[@]}" "${MLA_ARGS[@]}" "${TRAINING_ARGS[@]}" "${DATA_ARGS[@]}" "${LOGGING_ARGS[@]}" --distributed-backend nccl
echo

if is_enabled "${DRY_RUN}"; then
  echo "DRY_RUN=1; launch command printed without starting training."
  exit 0
fi

python -m torch.distributed.run "${DISTRIBUTED_ARGS[@]}" \
  "${PROJECT_ROOT}/megatron_e2d2/pretrain_e2d2_ar.py" \
  "${MODEL_ARGS[@]}" \
  "${MOE_ARGS[@]}" \
  "${MLA_ARGS[@]}" \
  "${TRAINING_ARGS[@]}" \
  "${DATA_ARGS[@]}" \
  "${LOGGING_ARGS[@]}" \
  --distributed-backend nccl
