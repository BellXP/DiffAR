#!/usr/bin/env bash
set -euo pipefail

# DiffAR encoder-decoder 1B-class run on the 100B-token FineWeb-Edu LLaMA dataset.
# Parameter match target with the GPT baseline:
#   hidden=2048, ffn=5504, total transformer layers=19, tied embeddings,
#   effective padded vocab=35200 (32000 LLaMA tokens + 1 DiffAR mask token, padded).
# DiffAR uses 14 encoder layers + 5 decoder layers.

export CUDA_DEVICE_MAX_CONNECTIONS=${CUDA_DEVICE_MAX_CONNECTIONS:-1}
export TORCH_NCCL_AVOID_RECORD_STREAMS=${TORCH_NCCL_AVOID_RECORD_STREAMS:-1}
export NVTE_ALLOW_NONDETERMINISTIC_ALGO=${NVTE_ALLOW_NONDETERMINISTIC_ALGO:-1}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

PROJECT_ROOT="${PROJECT_ROOT:-}"
: "${PROJECT_ROOT:?Set PROJECT_ROOT to the DiffAR repository checkout (see README, Quickstart)}"
MEGATRON_ROOT="${MEGATRON_ROOT:-${PROJECT_ROOT}/third_party/Megatron-LM}"
: "${MEGATRON_ROOT:?Set MEGATRON_ROOT to the Megatron-LM checkout (see README, Quickstart)}"
EMERGING_OPTIMIZERS_ROOT="${EMERGING_OPTIMIZERS_ROOT:-${PROJECT_ROOT}/third_party/Emerging-Optimizers}"
TRAIN_DTYPE=${TRAIN_DTYPE:-bf16}
case "${TRAIN_DTYPE}" in
  bf16|BF16) TRAIN_DTYPE=bf16 ;;
  fp8|FP8) TRAIN_DTYPE=fp8 ;;
  *)
    echo "Invalid TRAIN_DTYPE=${TRAIN_DTYPE}; expected bf16 or fp8." >&2
    exit 1
    ;;
esac
DIFFAR_USE_MLA=${DIFFAR_USE_MLA:-0}
case "${DIFFAR_USE_MLA}" in
  1|true|TRUE|yes|YES|on|ON) DIFFAR_USE_MLA=1 ;;
  0|false|FALSE|no|NO|off|OFF) DIFFAR_USE_MLA=0 ;;
  *)
    echo "Invalid DIFFAR_USE_MLA=${DIFFAR_USE_MLA}; expected 0/1, true/false, yes/no, or on/off." >&2
    exit 1
    ;;
esac
DIFFAR_USE_MOE=${DIFFAR_USE_MOE:-0}
case "${DIFFAR_USE_MOE}" in
  1|true|TRUE|yes|YES|on|ON) DIFFAR_USE_MOE=1 ;;
  0|false|FALSE|no|NO|off|OFF) DIFFAR_USE_MOE=0 ;;
  *)
    echo "Invalid DIFFAR_USE_MOE=${DIFFAR_USE_MOE}; expected 0/1, true/false, yes/no, or on/off." >&2
    exit 1
    ;;
esac
if [[ "${TRAIN_DTYPE}" == "fp8" ]]; then
  DIFFAR_ATTENTION_BACKEND=${DIFFAR_ATTENTION_BACKEND:-flex}
elif [[ "${DIFFAR_USE_MLA}" == "1" ]]; then
  DIFFAR_ATTENTION_BACKEND=${DIFFAR_ATTENTION_BACKEND:-flex}
else
  DIFFAR_ATTENTION_BACKEND=${DIFFAR_ATTENTION_BACKEND:-magi}
fi
if [[ "${TRAIN_DTYPE}" == "fp8" && "${DIFFAR_ATTENTION_BACKEND}" == "magi" ]]; then
  echo "TRAIN_DTYPE=fp8 currently supports DIFFAR_ATTENTION_BACKEND=dense or flex, not magi." >&2
  exit 1
fi
MAGI_ROOT="${MAGI_ROOT:-}"
if [[ "${DIFFAR_ATTENTION_BACKEND}" == "magi" ]]; then
  : "${MAGI_ROOT:?Set MAGI_ROOT to the MagiAttention checkout (see README, Quickstart)}"
  VENV_ROOT="${VENV_ROOT:-${VENV_PATH:-${MAGI_ROOT}/.venv-diffar}}"
else
  VENV_ROOT="${VENV_ROOT:-${VENV_PATH:-}}"
fi
: "${VENV_ROOT:?Set VENV_ROOT to the Python virtual environment (see README, Quickstart)}"
PYTHON=${PYTHON:-${VENV_ROOT}/bin/python}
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

# Multi-node env mirrors scripts/pretrain/train_diffar_muon_deepseek_v2_lite_alltoall_dolma3_multinode.sh:
# remote launcher sets HOST_GPU_NUM / HOST_NUM; GPUS_PER_NODE / NNODES / NUM_NODES remain fallbacks.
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
EP_SIZE=${EP_SIZE:-1}
ETP_SIZE=${ETP_SIZE:-1}

VOCAB_SIZE=${VOCAB_SIZE:-32001}
MASK_TOKEN_ID=${MASK_TOKEN_ID:-32000}
MAKE_VOCAB_DIVISIBLE_BY=${MAKE_VOCAB_DIVISIBLE_BY:-64}
DIFFAR_BLOCK_SIZE=${DIFFAR_BLOCK_SIZE:-64}
DIFFAR_CORRUPTION_MODE=${DIFFAR_CORRUPTION_MODE:-random_mask}
DIFFAR_HYBRID_RANDOM_MASK_PROB=${DIFFAR_HYBRID_RANDOM_MASK_PROB:-0.5}
DIFFAR_DECODER_CONDITIONING=${DIFFAR_DECODER_CONDITIONING:-tok}
DIFFAR_CLEAN_COMPRESSION=${DIFFAR_CLEAN_COMPRESSION:-none}
DIFFAR_CLEAN_COMPRESSION_RATE=${DIFFAR_CLEAN_COMPRESSION_RATE:-1}
DIFFAR_CLEAN_QFORMER_NUM_LAYERS=${DIFFAR_CLEAN_QFORMER_NUM_LAYERS:-1}
DIFFAR_CLEAN_LOSS_WEIGHT=${DIFFAR_CLEAN_LOSS_WEIGHT:-0.5}
DIFFAR_NOISY_LOSS_WEIGHT=${DIFFAR_NOISY_LOSS_WEIGHT:-0.5}
OPTIMIZER=${OPTIMIZER:-adam}
case "${OPTIMIZER}" in
  adam|sgd|muon|muons|dist_muon|dist_muons) ;;
  *)
    echo "Invalid OPTIMIZER=${OPTIMIZER}; expected adam, sgd, muon, muons, dist_muon, or dist_muons." >&2
    exit 1
    ;;
esac

DIFFAR_ENCODER_LAYERS=${DIFFAR_ENCODER_LAYERS:-9}
DIFFAR_DECODER_LAYERS=${DIFFAR_DECODER_LAYERS:-10}

if [[ "${TRAIN_DTYPE}" == "fp8" ]]; then
  DEFAULT_OUTPUT_ROOT="${PROJECT_ROOT}/out/diffar_1b_fineweb100b_bs${DIFFAR_BLOCK_SIZE}_${DIFFAR_ATTENTION_BACKEND}_fp8"
else
  DEFAULT_OUTPUT_ROOT="${PROJECT_ROOT}/out/diffar_1b_fineweb100b_bs${DIFFAR_BLOCK_SIZE}"
fi
OUTPUT_ROOT=${OUTPUT_ROOT:-${DEFAULT_OUTPUT_ROOT}}
CHECKPOINT_PATH=${CHECKPOINT_PATH:-${OUTPUT_ROOT}/checkpoints}
TENSORBOARD_DIR=${TENSORBOARD_DIR:-${OUTPUT_ROOT}/tensorboard}
DATA_CACHE_PATH=${DATA_CACHE_PATH:-${OUTPUT_ROOT}/data_cache}
LOG_DIR=${LOG_DIR:-${OUTPUT_ROOT}/logs}
mkdir -p "${CHECKPOINT_PATH}" "${TENSORBOARD_DIR}" "${DATA_CACHE_PATH}" "${LOG_DIR}"
LOG_FILE=${LOG_FILE:-${LOG_DIR}/train_$(date +%Y%m%d_%H%M%S).log}

export PYTHONPATH="${PROJECT_ROOT}:${MEGATRON_ROOT}:${PYTHONPATH:-}"
if [[ "${DIFFAR_ATTENTION_BACKEND}" == "magi" ]]; then
  export PYTHONPATH="${MAGI_ROOT}:${PYTHONPATH}"
fi
case "${OPTIMIZER}" in
  muon|muons|dist_muon|dist_muons)
    if [[ -d "${EMERGING_OPTIMIZERS_ROOT}" ]]; then
      export PYTHONPATH="${EMERGING_OPTIMIZERS_ROOT}:${PYTHONPATH}"
    fi
    ;;
esac

DISTRIBUTED_ARGS=(
  --nproc_per_node "${GPUS_PER_NODE}"
  --nnodes "${NNODES}"
  --node_rank "${NODE_RANK}"
  --master_addr "${MASTER_ADDR}"
  --master_port "${MASTER_PORT}"
)

MODEL_ARGS=(
  --encoder-num-layers ${DIFFAR_ENCODER_LAYERS}
  --decoder-num-layers ${DIFFAR_DECODER_LAYERS}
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
  --diffar-corruption-mode "${DIFFAR_CORRUPTION_MODE}"
  --diffar-hybrid-random-mask-prob "${DIFFAR_HYBRID_RANDOM_MASK_PROB}"
  --diffar-attention-backend "${DIFFAR_ATTENTION_BACKEND}"
  --diffar-decoder-conditioning "${DIFFAR_DECODER_CONDITIONING}"
  --diffar-clean-compression "${DIFFAR_CLEAN_COMPRESSION}"
  --diffar-clean-compression-rate "${DIFFAR_CLEAN_COMPRESSION_RATE}"
  --diffar-clean-qformer-num-layers "${DIFFAR_CLEAN_QFORMER_NUM_LAYERS}"
  --diffar-clean-loss-weight "${DIFFAR_CLEAN_LOSS_WEIGHT}"
  --diffar-noisy-loss-weight "${DIFFAR_NOISY_LOSS_WEIGHT}"
  --vocab-size "${VOCAB_SIZE}"
  --make-vocab-size-divisible-by "${MAKE_VOCAB_DIVISIBLE_BY}"
  --tensor-model-parallel-size "${TP_SIZE}"
  --pipeline-model-parallel-size "${PP_SIZE}"
  --context-parallel-size "${CP_SIZE}"
)

MLA_ARGS=()
if [[ "${DIFFAR_USE_MLA}" == "1" ]]; then
  if [[ "${DIFFAR_ATTENTION_BACKEND}" != "dense" && "${DIFFAR_ATTENTION_BACKEND}" != "flex" ]]; then
    echo "DiffAR MLA currently requires DIFFAR_ATTENTION_BACKEND=dense or flex." >&2
    exit 1
  fi
  MLA_ARGS=(
    --multi-latent-attention
    --rope-type rope
    --no-rope-fusion
    # --q-lora-rank 512
    --kv-lora-rank 1024
    --qk-head-dim 128
    --qk-pos-emb-head-dim 64
    --v-head-dim 128
    --qk-layernorm
  )
fi

append_bool_flag() {
  local value="$1"
  local flag="$2"
  local name="$3"
  case "${value}" in
    1|true|TRUE|yes|YES|on|ON) OPT_BOOL_FLAGS+=("${flag}") ;;
    0|false|FALSE|no|NO|off|OFF) ;;
    *)
      echo "Invalid ${name}=${value}; expected boolean." >&2
      exit 1
      ;;
  esac
}

OPT_BOOL_FLAGS=()
MOE_ARGS=()
if [[ "${DIFFAR_USE_MOE}" == "1" ]]; then
  MOE_LAYER_FREQ_VALUE=${MOE_LAYER_FREQ:-"([0]+[1]*26)"}
  if [[ "${MOE_LAYER_FREQ_VALUE}" == "([0]+[1]*26)" && $(( DIFFAR_ENCODER_LAYERS + DIFFAR_DECODER_LAYERS )) -ne 27 ]]; then
    echo "Default DeepSeek MoE layer pattern ${MOE_LAYER_FREQ_VALUE} requires DIFFAR_ENCODER_LAYERS + DIFFAR_DECODER_LAYERS == 27, got $(( DIFFAR_ENCODER_LAYERS + DIFFAR_DECODER_LAYERS ))." >&2
    echo "Set DIFFAR_ENCODER_LAYERS/DIFFAR_DECODER_LAYERS to a 27-layer split, or override MOE_LAYER_FREQ." >&2
    exit 1
  fi
  MOE_ARGS=(
    --num-experts "${MOE_NUM_EXPERTS:-64}"
    --expert-model-parallel-size "${EP_SIZE}"
    --expert-tensor-parallel-size "${ETP_SIZE}"
    --moe-layer-freq "${MOE_LAYER_FREQ_VALUE}"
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
  OPT_BOOL_FLAGS=()
  append_bool_flag "${MOE_ROUTER_ENABLE_EXPERT_BIAS:-1}" "--moe-router-enable-expert-bias" "MOE_ROUTER_ENABLE_EXPERT_BIAS"
  append_bool_flag "${MOE_GROUPED_GEMM:-1}" "--moe-grouped-gemm" "MOE_GROUPED_GEMM"
  append_bool_flag "${MOE_ROUTER_FUSION:-1}" "--moe-router-fusion" "MOE_ROUTER_FUSION"
  append_bool_flag "${MOE_PERMUTE_FUSION:-1}" "--moe-permute-fusion" "MOE_PERMUTE_FUSION"
  append_bool_flag "${MOE_ENABLE_EXPERIMENTAL:-1}" "--enable-experimental" "MOE_ENABLE_EXPERIMENTAL"
  MOE_ARGS+=("${OPT_BOOL_FLAGS[@]}")
  if [[ -z "${MOE_OVERLAP_EXPERT_PARALLEL_COMM:-}" ]]; then
    MOE_OVERLAP_EXPERT_PARALLEL_COMM=0
  fi
  if [[ "${MOE_OVERLAP_EXPERT_PARALLEL_COMM,,}" =~ ^(1|true|yes|on)$ ]]; then
    cat <<EOF >&2
DiffAR currently cannot enable --overlap-moe-expert-parallel-comm.
Megatron's EP-overlap combined 1F1B scheduler requires GPTModel.build_schedule_plan
and asserts that the unwrapped model is GPTModel. DiffAR uses DiffARARModel, so use
the regular native Megatron MoE alltoall path instead.
EOF
    exit 1
  fi
  OPT_BOOL_FLAGS=()
  append_bool_flag "${MOE_OVERLAP_EXPERT_PARALLEL_COMM}" "--overlap-moe-expert-parallel-comm" "MOE_OVERLAP_EXPERT_PARALLEL_COMM"
  MOE_ARGS+=("${OPT_BOOL_FLAGS[@]}")
  if [[ -n "${MOE_EXTRA_ARGS:-}" ]]; then
    read -r -a MOE_EXTRA_ARGS_ARRAY <<< "${MOE_EXTRA_ARGS}"
    MOE_ARGS+=("${MOE_EXTRA_ARGS_ARRAY[@]}")
  fi
fi

OPTIMIZER_ARGS=(--optimizer "${OPTIMIZER}")
case "${OPTIMIZER}" in
  muon|muons|dist_muon|dist_muons)
    OPTIMIZER_ARGS+=(
      --muon-momentum "${MUON_MOMENTUM:-0.9}"
      --muon-scale-mode "${MUON_SCALE_MODE:-spectral}"
      --muon-fp32-matmul-prec "${MUON_FP32_MATMUL_PREC:-medium}"
      --muon-num-ns-steps "${MUON_NUM_NS_STEPS:-5}"
      --muon-tp-mode "${MUON_TP_MODE:-blockwise}"
      --muon-extra-scale-factor "${MUON_EXTRA_SCALE_FACTOR:-0.2}"
      --muons-projection-mode "${MUONS_PROJECTION_MODE:-tp_local}"
      --disable-muons-linear-replacement
    )
    if [[ -n "${MUONS_OVERWRITE_SCALE_FACTOR:-}" ]]; then
      OPTIMIZER_ARGS+=(--muons-overwrite-scale-factor "${MUONS_OVERWRITE_SCALE_FACTOR}")
    fi
    OPT_BOOL_FLAGS=()
    append_bool_flag "${MUON_USE_NESTEROV:-0}" "--muon-use-nesterov" "MUON_USE_NESTEROV"
    case "${MUON_SPLIT_QKV:-1}" in
      1|true|TRUE|yes|YES|on|ON) ;;
      0|false|FALSE|no|NO|off|OFF) OPTIMIZER_ARGS+=(--muon-no-split-qkv) ;;
      *)
        echo "Invalid MUON_SPLIT_QKV=${MUON_SPLIT_QKV}; expected boolean." >&2
        exit 1
        ;;
    esac
    append_bool_flag "${MUONS_INCLUDE_ROUTER_PARAMS:-1}" "--muons-include-router-params" "MUONS_INCLUDE_ROUTER_PARAMS"
    append_bool_flag "${MUONS_INCLUDE_OUTPUT_HEAD_PARAMS:-0}" "--muons-include-output-head-params" "MUONS_INCLUDE_OUTPUT_HEAD_PARAMS"
    append_bool_flag "${MUONS_EXCLUDE_MLA_PARAMS:-0}" "--muons-exclude-mla-params" "MUONS_EXCLUDE_MLA_PARAMS"
    append_bool_flag "${MUONS_DISABLE_PROJECTION_FOR_DENSE_FFN:-0}" "--muons-disable-projection-for-dense-ffn" "MUONS_DISABLE_PROJECTION_FOR_DENSE_FFN"
    append_bool_flag "${MUONS_DISABLE_PROJECTION_FOR_MLA:-0}" "--muons-disable-projection-for-mla" "MUONS_DISABLE_PROJECTION_FOR_MLA"
    OPTIMIZER_ARGS+=("${OPT_BOOL_FLAGS[@]}")
    ;;
esac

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
  --cross-entropy-loss-fusion
  --cross-entropy-fusion-impl native
  --manual-gc
  --manual-gc-interval 100
  --no-check-for-nan-in-loss-and-grad
  --diffar-masked-loss-only
)

case "${OPTIMIZER}" in
  muon|muons)
    ;;
  dist_muon|dist_muons)
    TRAIN_ARGS+=(--overlap-grad-reduce)
    case "${OVERLAP_PARAM_GATHER:-0}" in
      1|true|TRUE|yes|YES|on|ON) TRAIN_ARGS+=(--overlap-param-gather) ;;
      0|false|FALSE|no|NO|off|OFF) ;;
      *)
        echo "Invalid OVERLAP_PARAM_GATHER=${OVERLAP_PARAM_GATHER}; expected boolean." >&2
        exit 1
        ;;
    esac
    ;;
  *)
    TRAIN_ARGS+=(--use-distributed-optimizer --overlap-grad-reduce)
    case "${OVERLAP_PARAM_GATHER:-1}" in
      1|true|TRUE|yes|YES|on|ON) TRAIN_ARGS+=(--overlap-param-gather) ;;
      0|false|FALSE|no|NO|off|OFF) ;;
      *)
        echo "Invalid OVERLAP_PARAM_GATHER=${OVERLAP_PARAM_GATHER}; expected boolean." >&2
        exit 1
        ;;
    esac
    ;;
esac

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
    1|true|TRUE|yes|YES|on|ON)
      case "${OPTIMIZER}" in
        muon|muons|dist_muon|dist_muons)
          echo "--fp8-param-gather is not supported with Muon/MuonS optimizers in this launcher." >&2
          exit 1
          ;;
        *) FP8_ARGS+=(--fp8-param-gather) ;;
      esac
      ;;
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

if [[ "${RESUME:-0}" == "1" ]]; then
  OUTPUT_ARGS+=(--load "${CHECKPOINT_PATH}")
fi

{
  echo "Launching DiffAR 1B FineWeb-100B"
  echo "Training dtype: ${TRAIN_DTYPE} fp8_args=${FP8_ARGS[*]:-<none>}"
  echo "Data prefix: ${DATA_PREFIX}"
  echo "Tokenizer: ${TOKENIZER_MODEL}"
  echo "Layers: encoder=${DIFFAR_ENCODER_LAYERS} decoder=${DIFFAR_DECODER_LAYERS} total=$((DIFFAR_ENCODER_LAYERS + DIFFAR_DECODER_LAYERS)) hidden=2048 ffn=5504"
  echo "DiffAR corruption mode: ${DIFFAR_CORRUPTION_MODE}"
  echo "DiffAR hybrid random mask probability: ${DIFFAR_HYBRID_RANDOM_MASK_PROB}"
  echo "DiffAR attention backend: ${DIFFAR_ATTENTION_BACKEND}"
  echo "DiffAR decoder conditioning: ${DIFFAR_DECODER_CONDITIONING}"
  echo "DiffAR clean compression: ${DIFFAR_CLEAN_COMPRESSION} rate=${DIFFAR_CLEAN_COMPRESSION_RATE}"
  echo "DiffAR dual-stream loss weights: clean=${DIFFAR_CLEAN_LOSS_WEIGHT} noisy=${DIFFAR_NOISY_LOSS_WEIGHT}"
  echo "DiffAR MLA: enabled=${DIFFAR_USE_MLA} args=${MLA_ARGS[*]:-<none>}"
  echo "DiffAR MoE: enabled=${DIFFAR_USE_MOE} args=${MOE_ARGS[*]:-<none>}"
  echo "Optimizer: ${OPTIMIZER} args=${OPTIMIZER_ARGS[*]:-<none>}"
  echo "Tokens/iter=${TOKENS_PER_ITER} train_iters=${TRAIN_ITERS} warmup_iters=${LR_WARMUP_ITERS}"
  printf '%q ' "${TORCH_LAUNCH[@]}" "${DISTRIBUTED_ARGS[@]}" "${PROJECT_ROOT}/megatron_diffar/pretrain_diffar.py" \
    "${MODEL_ARGS[@]}" "${MLA_ARGS[@]}" "${MOE_ARGS[@]}" "${OPTIMIZER_ARGS[@]}" "${TRAIN_ARGS[@]}" "${DATA_ARGS[@]}" "${OUTPUT_ARGS[@]}" --distributed-backend nccl
  echo
} | tee -a "${LOG_FILE}"

"${TORCH_LAUNCH[@]}" "${DISTRIBUTED_ARGS[@]}" \
  "${PROJECT_ROOT}/megatron_diffar/pretrain_diffar.py" \
  "${MODEL_ARGS[@]}" \
  "${MLA_ARGS[@]}" \
  "${MOE_ARGS[@]}" \
  "${OPTIMIZER_ARGS[@]}" \
  "${TRAIN_ARGS[@]}" \
  "${DATA_ARGS[@]}" \
  "${OUTPUT_ARGS[@]}" \
  --distributed-backend nccl 2>&1 | tee -a "${LOG_FILE}"
