#!/usr/bin/env bash
set -euo pipefail

# E2D2 encoder-decoder 1B-class run on the 100B-token FineWeb-Edu LLaMA dataset.
# Parameter match target with the GPT baseline:
#   hidden=2048, ffn=5504, total transformer layers=19, tied embeddings,
#   effective padded vocab=35200 (32000 LLaMA tokens + 1 E2D2 mask token, padded).
# E2D2 uses 14 encoder layers + 5 decoder layers.

export CUDA_DEVICE_MAX_CONNECTIONS=${CUDA_DEVICE_MAX_CONNECTIONS:-1}
export TORCH_NCCL_AVOID_RECORD_STREAMS=${TORCH_NCCL_AVOID_RECORD_STREAMS:-1}
export NVTE_ALLOW_NONDETERMINISTIC_ALGO=${NVTE_ALLOW_NONDETERMINISTIC_ALGO:-1}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

PROJECT_ROOT="${PROJECT_ROOT:-}"
: "${PROJECT_ROOT:?Set PROJECT_ROOT to the DiffAR repository checkout (see README Path mapping)}"
MEGATRON_ROOT="${MEGATRON_ROOT:-${PROJECT_ROOT}/third_party/Megatron-LM}"
: "${MEGATRON_ROOT:?Set MEGATRON_ROOT to the Megatron-LM checkout (see README Path mapping)}"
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
E2D2_USE_MLA=${E2D2_USE_MLA:-0}
case "${E2D2_USE_MLA}" in
  1|true|TRUE|yes|YES|on|ON) E2D2_USE_MLA=1 ;;
  0|false|FALSE|no|NO|off|OFF) E2D2_USE_MLA=0 ;;
  *)
    echo "Invalid E2D2_USE_MLA=${E2D2_USE_MLA}; expected 0/1, true/false, yes/no, or on/off." >&2
    exit 1
    ;;
esac
E2D2_USE_MOE=${E2D2_USE_MOE:-0}
case "${E2D2_USE_MOE}" in
  1|true|TRUE|yes|YES|on|ON) E2D2_USE_MOE=1 ;;
  0|false|FALSE|no|NO|off|OFF) E2D2_USE_MOE=0 ;;
  *)
    echo "Invalid E2D2_USE_MOE=${E2D2_USE_MOE}; expected 0/1, true/false, yes/no, or on/off." >&2
    exit 1
    ;;
esac
if [[ "${TRAIN_DTYPE}" == "fp8" ]]; then
  E2D2_ATTENTION_BACKEND=${E2D2_ATTENTION_BACKEND:-flex}
elif [[ "${E2D2_USE_MLA}" == "1" ]]; then
  E2D2_ATTENTION_BACKEND=${E2D2_ATTENTION_BACKEND:-flex}
else
  E2D2_ATTENTION_BACKEND=${E2D2_ATTENTION_BACKEND:-magi}
fi
if [[ "${TRAIN_DTYPE}" == "fp8" && "${E2D2_ATTENTION_BACKEND}" == "magi" ]]; then
  echo "TRAIN_DTYPE=fp8 currently supports E2D2_ATTENTION_BACKEND=dense or flex, not magi." >&2
  exit 1
fi
MAGI_ROOT="${MAGI_ROOT:-}"
if [[ "${E2D2_ATTENTION_BACKEND}" == "magi" ]]; then
  : "${MAGI_ROOT:?Set MAGI_ROOT to the MagiAttention checkout (see README Path mapping)}"
  VENV_ROOT="${VENV_ROOT:-${VENV_PATH:-${MAGI_ROOT}/.venv-e2d2}}"
else
  VENV_ROOT="${VENV_ROOT:-${VENV_PATH:-}}"
fi
: "${VENV_ROOT:?Set VENV_ROOT to the Python virtual environment (see README Path mapping)}"
PYTHON=${PYTHON:-${VENV_ROOT}/bin/python}
TORCHRUN=${TORCHRUN:-${VENV_ROOT}/bin/torchrun}
if [[ -x "${TORCHRUN}" ]]; then
  TORCH_LAUNCH=("${TORCHRUN}")
else
  TORCH_LAUNCH=("${PYTHON}" -m torch.distributed.run)
fi

DATA_BIN="${DATA_BIN:-}"
: "${DATA_BIN:?Set DATA_BIN to the FineWeb-Edu 100B Megatron .bin prefix (see README Path mapping)}"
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
E2D2_DIFF_BLOCK_SIZE=${E2D2_DIFF_BLOCK_SIZE:-64}
E2D2_CORRUPTION_MODE=${E2D2_CORRUPTION_MODE:-random_mask}
E2D2_HYBRID_RANDOM_MASK_PROB=${E2D2_HYBRID_RANDOM_MASK_PROB:-0.5}
E2D2_DECODER_CONDITIONING=${E2D2_DECODER_CONDITIONING:-teacher_forcing}
E2D2_CLEAN_COMPRESSION=${E2D2_CLEAN_COMPRESSION:-none}
E2D2_CLEAN_COMPRESSION_RATE=${E2D2_CLEAN_COMPRESSION_RATE:-1}
E2D2_CLEAN_QFORMER_NUM_LAYERS=${E2D2_CLEAN_QFORMER_NUM_LAYERS:-1}
E2D2_CLEAN_STREAM_LOSS_WEIGHT=${E2D2_CLEAN_STREAM_LOSS_WEIGHT:-0.5}
E2D2_NOISY_STREAM_LOSS_WEIGHT=${E2D2_NOISY_STREAM_LOSS_WEIGHT:-0.5}
E2D2_SELF_CORRECTION_LOSS_WEIGHT=${E2D2_SELF_CORRECTION_LOSS_WEIGHT:-0.0}
E2D2_SELF_CORRECTION_WEIGHT_MODE=${E2D2_SELF_CORRECTION_WEIGHT_MODE:-mask_probability}
E2D2_CORRECTOR_ATTENTION=${E2D2_CORRECTOR_ATTENTION:-bidirectional}
E2D2_CORRECTOR_PREFIX_SOURCE=${E2D2_CORRECTOR_PREFIX_SOURCE:-y_pred}
E2D2_CORRECTION_LOSS_MODE=${E2D2_CORRECTION_LOSS_MODE:-all_ce}
OPTIMIZER=${OPTIMIZER:-adam}
case "${OPTIMIZER}" in
  adam|sgd|muon|muons|dist_muon|dist_muons) ;;
  *)
    echo "Invalid OPTIMIZER=${OPTIMIZER}; expected adam, sgd, muon, muons, dist_muon, or dist_muons." >&2
    exit 1
    ;;
esac

E2_LAYERS=${E2_LAYERS:-9}
D2_LAYERS=${D2_LAYERS:-10}

if [[ "${TRAIN_DTYPE}" == "fp8" ]]; then
  DEFAULT_OUTPUT_ROOT="${PROJECT_ROOT}/out/e2d2_1b_fineweb100b_bs${E2D2_DIFF_BLOCK_SIZE}_${E2D2_ATTENTION_BACKEND}_fp8"
else
  DEFAULT_OUTPUT_ROOT="${PROJECT_ROOT}/out/e2d2_1b_fineweb100b_bs${E2D2_DIFF_BLOCK_SIZE}"
fi
OUTPUT_ROOT=${OUTPUT_ROOT:-${DEFAULT_OUTPUT_ROOT}}
CHECKPOINT_PATH=${CHECKPOINT_PATH:-${OUTPUT_ROOT}/checkpoints}
TENSORBOARD_DIR=${TENSORBOARD_DIR:-${OUTPUT_ROOT}/tensorboard}
DATA_CACHE_PATH=${DATA_CACHE_PATH:-${OUTPUT_ROOT}/data_cache}
LOG_DIR=${LOG_DIR:-${OUTPUT_ROOT}/logs}
mkdir -p "${CHECKPOINT_PATH}" "${TENSORBOARD_DIR}" "${DATA_CACHE_PATH}" "${LOG_DIR}"
LOG_FILE=${LOG_FILE:-${LOG_DIR}/train_$(date +%Y%m%d_%H%M%S).log}

export PYTHONPATH="${PROJECT_ROOT}:${MEGATRON_ROOT}:${PYTHONPATH:-}"
if [[ "${E2D2_ATTENTION_BACKEND}" == "magi" ]]; then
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
  --encoder-num-layers ${E2_LAYERS}
  --decoder-num-layers ${D2_LAYERS}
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
  --e2d2-diff-block-size "${E2D2_DIFF_BLOCK_SIZE}"
  --e2d2-mask-token-id "${MASK_TOKEN_ID}"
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
  --vocab-size "${VOCAB_SIZE}"
  --make-vocab-size-divisible-by "${MAKE_VOCAB_DIVISIBLE_BY}"
  --tensor-model-parallel-size "${TP_SIZE}"
  --pipeline-model-parallel-size "${PP_SIZE}"
  --context-parallel-size "${CP_SIZE}"
)

MLA_ARGS=()
if [[ "${E2D2_USE_MLA}" == "1" ]]; then
  if [[ "${E2D2_ATTENTION_BACKEND}" != "dense" && "${E2D2_ATTENTION_BACKEND}" != "flex" ]]; then
    echo "E2D2 MLA currently requires E2D2_ATTENTION_BACKEND=dense or flex." >&2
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
if [[ "${E2D2_USE_MOE}" == "1" ]]; then
  MOE_LAYER_FREQ_VALUE=${MOE_LAYER_FREQ:-"([0]+[1]*26)"}
  if [[ "${MOE_LAYER_FREQ_VALUE}" == "([0]+[1]*26)" && $(( E2_LAYERS + D2_LAYERS )) -ne 27 ]]; then
    echo "Default DeepSeek MoE layer pattern ${MOE_LAYER_FREQ_VALUE} requires E2_LAYERS + D2_LAYERS == 27, got $(( E2_LAYERS + D2_LAYERS ))." >&2
    echo "Set E2_LAYERS/D2_LAYERS to a 27-layer split, or override MOE_LAYER_FREQ." >&2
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
E2D2 currently cannot enable --overlap-moe-expert-parallel-comm.
Megatron's EP-overlap combined 1F1B scheduler requires GPTModel.build_schedule_plan
and asserts that the unwrapped model is GPTModel. E2D2 uses E2D2ARModel, so use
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
  --e2d2-masked-loss-only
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
  --e2d2-data-format indexed
  --e2d2-data-path "${DATA_PREFIX}"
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
  echo "Launching E2D2 1B FineWeb-100B"
  echo "Training dtype: ${TRAIN_DTYPE} fp8_args=${FP8_ARGS[*]:-<none>}"
  echo "Data prefix: ${DATA_PREFIX}"
  echo "Tokenizer: ${TOKENIZER_MODEL}"
  echo "Layers: encoder=${E2_LAYERS} decoder=${D2_LAYERS} total=$((E2_LAYERS + D2_LAYERS)) hidden=2048 ffn=5504"
  echo "E2D2 corruption mode: ${E2D2_CORRUPTION_MODE}"
  echo "E2D2 hybrid random mask probability: ${E2D2_HYBRID_RANDOM_MASK_PROB}"
  echo "E2D2 attention backend: ${E2D2_ATTENTION_BACKEND}"
  echo "E2D2 decoder conditioning: ${E2D2_DECODER_CONDITIONING}"
  echo "E2D2 clean compression: ${E2D2_CLEAN_COMPRESSION} rate=${E2D2_CLEAN_COMPRESSION_RATE}"
  echo "E2D2 APCCS stream loss weights: clean=${E2D2_CLEAN_STREAM_LOSS_WEIGHT} noisy=${E2D2_NOISY_STREAM_LOSS_WEIGHT}"
  echo "E2D2 MLA: enabled=${E2D2_USE_MLA} args=${MLA_ARGS[*]:-<none>}"
  echo "E2D2 MoE: enabled=${E2D2_USE_MOE} args=${MOE_ARGS[*]:-<none>}"
  echo "Optimizer: ${OPTIMIZER} args=${OPTIMIZER_ARGS[*]:-<none>}"
  echo "E2D2 self correction: weight=${E2D2_SELF_CORRECTION_LOSS_WEIGHT} mode=${E2D2_SELF_CORRECTION_WEIGHT_MODE} attention=${E2D2_CORRECTOR_ATTENTION} prefix_source=${E2D2_CORRECTOR_PREFIX_SOURCE} loss_mode=${E2D2_CORRECTION_LOSS_MODE}"
  echo "Tokens/iter=${TOKENS_PER_ITER} train_iters=${TRAIN_ITERS} warmup_iters=${LR_WARMUP_ITERS}"
  printf '%q ' "${TORCH_LAUNCH[@]}" "${DISTRIBUTED_ARGS[@]}" "${PROJECT_ROOT}/megatron_e2d2/pretrain_e2d2_ar.py" \
    "${MODEL_ARGS[@]}" "${MLA_ARGS[@]}" "${MOE_ARGS[@]}" "${OPTIMIZER_ARGS[@]}" "${TRAIN_ARGS[@]}" "${DATA_ARGS[@]}" "${OUTPUT_ARGS[@]}" --distributed-backend nccl
  echo
} | tee -a "${LOG_FILE}"

"${TORCH_LAUNCH[@]}" "${DISTRIBUTED_ARGS[@]}" \
  "${PROJECT_ROOT}/megatron_e2d2/pretrain_e2d2_ar.py" \
  "${MODEL_ARGS[@]}" \
  "${MLA_ARGS[@]}" \
  "${MOE_ARGS[@]}" \
  "${OPTIMIZER_ARGS[@]}" \
  "${TRAIN_ARGS[@]}" \
  "${DATA_ARGS[@]}" \
  "${OUTPUT_ARGS[@]}" \
  --distributed-backend nccl 2>&1 | tee -a "${LOG_FILE}"
