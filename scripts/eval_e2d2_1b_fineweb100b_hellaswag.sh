#!/usr/bin/env bash
set -euo pipefail

# Evaluate the Megatron E2D2-AR 1B FineWeb-100B checkpoint with lm-eval tasks.

export CUDA_DEVICE_MAX_CONNECTIONS=${CUDA_DEVICE_MAX_CONNECTIONS:-1}
export TORCH_NCCL_AVOID_RECORD_STREAMS=${TORCH_NCCL_AVOID_RECORD_STREAMS:-1}
export NVTE_ALLOW_NONDETERMINISTIC_ALGO=${NVTE_ALLOW_NONDETERMINISTIC_ALGO:-1}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

PROJECT_ROOT="${PROJECT_ROOT:-}"
: "${PROJECT_ROOT:?Set PROJECT_ROOT to the DiffAR repository checkout (see README Path mapping)}"
MEGATRON_ROOT="${MEGATRON_ROOT:-${PROJECT_ROOT}/third_party/Megatron-LM}"
: "${MEGATRON_ROOT:?Set MEGATRON_ROOT to the Megatron-LM checkout (see README Path mapping)}"
E2D2_USE_MLA=${E2D2_USE_MLA:-${USE_MLA:-0}}
case "${E2D2_USE_MLA}" in
  1|true|TRUE|yes|YES|on|ON) E2D2_USE_MLA=1 ;;
  0|false|FALSE|no|NO|off|OFF) E2D2_USE_MLA=0 ;;
  *)
    echo "Invalid E2D2_USE_MLA=${E2D2_USE_MLA}; expected 0/1, true/false, yes/no, or on/off." >&2
    exit 1
    ;;
esac
bool_env_enabled() {
  case "${1:-0}" in
    1|true|TRUE|yes|YES|on|ON) return 0 ;;
    *) return 1 ;;
  esac
}
if [[ "${E2D2_USE_MLA}" == "1" ]]; then
  E2D2_ATTENTION_BACKEND=${E2D2_ATTENTION_BACKEND:-flex}
else
  E2D2_ATTENTION_BACKEND=${E2D2_ATTENTION_BACKEND:-magi}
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

HF_HOME="${HF_HOME:-${HF_HUB_CACHE:+$(dirname "${HF_HUB_CACHE}")}}"
: "${HF_HOME:?Set HF_HOME to the Hugging Face cache (see README Path mapping)}"
export HF_HOME
export HF_HUB_CACHE=${HF_HUB_CACHE:-${HF_HOME}/hub}
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-${HF_HOME}/datasets}
# Default to offline: use cached hub models and datasets only (set HF_OFFLINE=0 to allow remote).
if [[ "${HF_OFFLINE:-1}" == "1" ]]; then
  export HF_HUB_OFFLINE=1
  export HF_DATASETS_OFFLINE=1
  export TRANSFORMERS_OFFLINE=1
fi

LLAMA_HF_CACHE=${LLAMA_HF_CACHE:-${HF_HUB_CACHE}}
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
TP_SIZE=${TP_SIZE:-1}
PP_SIZE=${PP_SIZE:-1}
CP_SIZE=${CP_SIZE:-1}
DP_SIZE=${DP_SIZE:-${EVAL_DP_SIZE:-8}}
DEFAULT_GPUS_PER_NODE=$(( TP_SIZE * DP_SIZE ))
HOST_GPU_NUM="${HOST_GPU_NUM:-${GPUS_PER_NODE:-${DEFAULT_GPUS_PER_NODE}}}"
HOST_NUM="${HOST_NUM:-${NNODES:-${NUM_NODES:-1}}}"
MASTER_ADDR="${MASTER_ADDR:-}"
MASTER_PORT="${MASTER_PORT:-6022}"

GPUS_PER_NODE="${HOST_GPU_NUM}"
NNODES="${HOST_NUM}"
WORLD_SIZE=$(( GPUS_PER_NODE * NNODES ))
EXPECTED_WORLD_SIZE=$(( TP_SIZE * DP_SIZE ))
if [[ "${WORLD_SIZE}" -ne "${EXPECTED_WORLD_SIZE}" ]]; then
  echo "Set HOST_GPU_NUM*HOST_NUM == TP_SIZE*DP_SIZE for lm-eval." >&2
  echo "Got WORLD_SIZE=${WORLD_SIZE}, TP_SIZE=${TP_SIZE}, DP_SIZE=${DP_SIZE}." >&2
  exit 1
fi
if [[ "${DP_SIZE}" -gt 1 && ( "${TP_SIZE}" -ne 1 || "${PP_SIZE}" -ne 1 || "${CP_SIZE}" -ne 1 ) ]]; then
  echo "Data-parallel lm-eval requires TP_SIZE=PP_SIZE=CP_SIZE=1." >&2
  exit 1
fi

if [[ "${NNODES}" -gt 1 ]]; then
  if [[ -z "${MASTER_ADDR}" ]]; then
    echo "For multi-node run, MASTER_ADDR must be set (rank-0 hostname/IP)." >&2
    exit 1
  fi
else
  MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
fi

E2_LAYERS=${E2_LAYERS:-14}
D2_LAYERS=${D2_LAYERS:-5}

SEQ_LEN=${SEQ_LEN:-2048}
VOCAB_SIZE=${VOCAB_SIZE:-32001}
PADDED_VOCAB_SIZE=${PADDED_VOCAB_SIZE:-32064}
MASK_TOKEN_ID=${MASK_TOKEN_ID:-32000}
MAKE_VOCAB_DIVISIBLE_BY=${MAKE_VOCAB_DIVISIBLE_BY:-64}
E2D2_DIFF_BLOCK_SIZE=${E2D2_DIFF_BLOCK_SIZE:-64}
E2D2_CORRUPTION_MODE=${E2D2_CORRUPTION_MODE:-block_causal}
E2D2_HYBRID_RANDOM_MASK_PROB=${E2D2_HYBRID_RANDOM_MASK_PROB:-0.5}
E2D2_EVAL_CORRUPTION_MODE=${E2D2_EVAL_CORRUPTION_MODE:-coarse_to_fine}
# Optional: prepend N tokens (per block: last N-1 tokens from a training doc + </s>) so short
# prompts start in later diffusion blocks. 0=off.
E2D2_EVAL_BLOCK_ALIGN_TOKENS=${E2D2_EVAL_BLOCK_ALIGN_TOKENS:-0}
E2D2_EVAL_BLOCK_ALIGN_DATA_PATH="${E2D2_EVAL_BLOCK_ALIGN_DATA_PATH:-}"
E2D2_EVAL_BLOCK_ALIGN_SEED="${E2D2_EVAL_BLOCK_ALIGN_SEED:-1234}"
if [[ "${E2D2_EVAL_BLOCK_ALIGN_TOKENS}" != "0" && -z "${E2D2_EVAL_BLOCK_ALIGN_DATA_PATH}" ]]; then
  echo "Set E2D2_EVAL_BLOCK_ALIGN_DATA_PATH to an indexed dataset prefix when E2D2_EVAL_BLOCK_ALIGN_TOKENS is nonzero." >&2
  exit 1
fi
E2D2_COARSE_TO_FINE_STEP=${E2D2_COARSE_TO_FINE_STEP:-1}
E2D2_MONTE_CARLO_SAMPLES=${E2D2_MONTE_CARLO_SAMPLES:-4}
E2D2_MONTE_CARLO_SEED=${E2D2_MONTE_CARLO_SEED:-1234}
E2D2_DECODER_CONDITIONING=${E2D2_DECODER_CONDITIONING:-teacher_forcing}
E2D2_CLEAN_COMPRESSION=${E2D2_CLEAN_COMPRESSION:-none}
E2D2_CLEAN_COMPRESSION_RATE=${E2D2_CLEAN_COMPRESSION_RATE:-1}
E2D2_CLEAN_QFORMER_NUM_LAYERS=${E2D2_CLEAN_QFORMER_NUM_LAYERS:-1}

# OUTPUT_ROOT=${OUTPUT_ROOT:-${PROJECT_ROOT}/out/e2d2_1b_fineweb100b}
OUTPUT_ROOT=${OUTPUT_ROOT:-${PROJECT_ROOT}/out/e2d2_1b_fineweb100b_bs${E2D2_DIFF_BLOCK_SIZE}_encoder-out-full}
# OUTPUT_ROOT=${OUTPUT_ROOT:-${PROJECT_ROOT}/out/e2d2_1b_fineweb100b_bs${E2D2_DIFF_BLOCK_SIZE}}
CHECKPOINT_PATH=${CHECKPOINT_PATH:-${OUTPUT_ROOT}/checkpoints}
LOG_DIR=${LOG_DIR:-${OUTPUT_ROOT}/logs}
EVAL_OUTPUT_DIR=${EVAL_OUTPUT_DIR:-${OUTPUT_ROOT}/lm_eval}
mkdir -p "${LOG_DIR}" "${EVAL_OUTPUT_DIR}"

if [[ ! -f "${CHECKPOINT_PATH}/latest_checkpointed_iteration.txt" ]]; then
  echo "Missing latest checkpoint marker under ${CHECKPOINT_PATH}" >&2
  exit 1
fi
CHECKPOINT_ITER=${CHECKPOINT_ITER:-${CKPT_STEP:-}}
if [[ -n "${CHECKPOINT_ITER}" ]]; then
  printf -v CHECKPOINT_ITER_DIR "iter_%07d" "${CHECKPOINT_ITER}"
  if [[ ! -d "${CHECKPOINT_PATH}/${CHECKPOINT_ITER_DIR}" ]]; then
    echo "Missing requested checkpoint: ${CHECKPOINT_PATH}/${CHECKPOINT_ITER_DIR}" >&2
    exit 1
  fi
  EVAL_ITER="${CHECKPOINT_ITER}"
else
  EVAL_ITER=$(<"${CHECKPOINT_PATH}/latest_checkpointed_iteration.txt")
fi

TASKS=${TASKS:-hellaswag}
NUM_FEWSHOT=${NUM_FEWSHOT:-0}
LM_EVAL_BATCH_SIZE=${LM_EVAL_BATCH_SIZE:-64}
EFFECTIVE_GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-$(( LM_EVAL_BATCH_SIZE * DP_SIZE ))}
LM_EVAL_LIMIT=${LM_EVAL_LIMIT:-none}
LM_EVAL_CACHE_REQUESTS=${LM_EVAL_CACHE_REQUESTS:-false}
LM_EVAL_BOOTSTRAP_ITERS=${LM_EVAL_BOOTSTRAP_ITERS:-100000}
LM_EVAL_LOG_SAMPLES=${LM_EVAL_LOG_SAMPLES:-false}
LM_EVAL_KEEP_LEADING_BOS=${LM_EVAL_KEEP_LEADING_BOS:-false}
LM_EVAL_REQUEST_TYPE=${LM_EVAL_REQUEST_TYPE:-loglikelihood}
LM_EVAL_GEN_MAX_TOKENS=${LM_EVAL_GEN_MAX_TOKENS:-64}
SAMPLE_TEMPERATURE=${SAMPLE_TEMPERATURE:-0.0}
SAMPLE_TOP_K=${SAMPLE_TOP_K:-0}
SAMPLE_TOP_P=${SAMPLE_TOP_P:-1.0}
SAMPLE_VALID_VOCAB_SIZE=${SAMPLE_VALID_VOCAB_SIZE:-none}
SAMPLE_USE_KV_CACHE=${SAMPLE_USE_KV_CACHE:-0}
SAMPLE_USE_ENCODER_KV_CACHE=${SAMPLE_USE_ENCODER_KV_CACHE:-0}
E2D2_ENCODER_REFRESH=${E2D2_ENCODER_REFRESH:-block}
E2D2_CONFIDENCE_REFINEMENT_STEPS=${E2D2_CONFIDENCE_REFINEMENT_STEPS:-16}
E2D2_CLEAN_QFORMER_USE_KV_CACHE=${E2D2_CLEAN_QFORMER_USE_KV_CACHE:-0}
E2D2_CORRECTOR_STEPS=${E2D2_CORRECTOR_STEPS:-0}
E2D2_CORRECTOR_ATTENTION=${E2D2_CORRECTOR_ATTENTION:-bidirectional}
E2D2_CORRECTOR_PREFIX_SOURCE=${E2D2_CORRECTOR_PREFIX_SOURCE:-y_pred}
E2D2_CORRECTOR_UPDATE_MODE=${E2D2_CORRECTOR_UPDATE_MODE:-parallel}
E2D2_SELF_CORRECTION_LOSS_WEIGHT=${E2D2_SELF_CORRECTION_LOSS_WEIGHT:-0.0}
E2D2_SELF_CORRECTION_WEIGHT_MODE=${E2D2_SELF_CORRECTION_WEIGHT_MODE:-mask_probability}
RESULTS_SUFFIX=${RESULTS_SUFFIX:-}
if [[ -z "${RESULTS_SUFFIX}" ]]; then
  if [[ "${NUM_FEWSHOT}" != "0" ]]; then
    RESULTS_SUFFIX="_${NUM_FEWSHOT}shot"
  fi
  if [[ "${LM_EVAL_REQUEST_TYPE}" != "generate" ]]; then
    if [[ "${E2D2_EVAL_CORRUPTION_MODE}" == "monte_carlo" ]]; then
      RESULTS_SUFFIX="${RESULTS_SUFFIX}_${E2D2_EVAL_CORRUPTION_MODE}_mc${E2D2_MONTE_CARLO_SAMPLES}"
    elif [[ "${E2D2_EVAL_CORRUPTION_MODE}" == "coarse_to_fine" ]]; then
      RESULTS_SUFFIX="${RESULTS_SUFFIX}_${E2D2_EVAL_CORRUPTION_MODE}_k${E2D2_COARSE_TO_FINE_STEP}"
    elif [[ "${E2D2_EVAL_CORRUPTION_MODE}" == "full_mask_with_correct" ]]; then
      RESULTS_SUFFIX="${RESULTS_SUFFIX}_${E2D2_EVAL_CORRUPTION_MODE}"
    fi
  fi
fi
DEFAULT_CACHE_PATH="${EVAL_OUTPUT_DIR}/cache_${TASKS//,/_}_iter${EVAL_ITER}${RESULTS_SUFFIX}.sqlite"
LM_EVAL_CACHE_PATH=${LM_EVAL_CACHE_PATH:-${DEFAULT_CACHE_PATH}}
LM_EVAL_CACHE_PATH="none"
RESULTS_PATH=${RESULTS_PATH:-${EVAL_OUTPUT_DIR}/${TASKS//,/_}_iter${EVAL_ITER}${RESULTS_SUFFIX}.json}
LOG_FILE=${LOG_FILE:-${LOG_DIR}/eval_lm_eval_${TASKS//,/_}_$(date +%Y%m%d_%H%M%S).log}

export PYTHONPATH="${PROJECT_ROOT}:${MEGATRON_ROOT}:${PYTHONPATH:-}"
if [[ "${E2D2_ATTENTION_BACKEND}" == "magi" ]]; then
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
  --eval-architecture e2d2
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
  --e2d2-attention-backend "${E2D2_ATTENTION_BACKEND}"
  --e2d2-decoder-conditioning "${E2D2_DECODER_CONDITIONING}"
  --e2d2-clean-compression "${E2D2_CLEAN_COMPRESSION}"
  --e2d2-clean-compression-rate "${E2D2_CLEAN_COMPRESSION_RATE}"
  --e2d2-clean-qformer-num-layers "${E2D2_CLEAN_QFORMER_NUM_LAYERS}"
  --e2d2-corruption-mode "${E2D2_CORRUPTION_MODE}"
  --e2d2-hybrid-random-mask-prob "${E2D2_HYBRID_RANDOM_MASK_PROB}"
  --vocab-size "${VOCAB_SIZE}"
  --padded-vocab-size "${PADDED_VOCAB_SIZE}"
  --make-vocab-size-divisible-by "${MAKE_VOCAB_DIVISIBLE_BY}"
  --tensor-model-parallel-size "${TP_SIZE}"
  --pipeline-model-parallel-size "${PP_SIZE}"
  --context-parallel-size "${CP_SIZE}"
)
if [[ "${LM_EVAL_REQUEST_TYPE}" != "generate" ]]; then
  MODEL_ARGS+=(
    --e2d2-eval-corruption-mode "${E2D2_EVAL_CORRUPTION_MODE}"
    --e2d2-coarse-to-fine-step "${E2D2_COARSE_TO_FINE_STEP}"
    --e2d2-monte-carlo-samples "${E2D2_MONTE_CARLO_SAMPLES}"
    --e2d2-monte-carlo-seed "${E2D2_MONTE_CARLO_SEED}"
  )
  if [[ "${E2D2_EVAL_BLOCK_ALIGN_TOKENS}" != "0" ]]; then
    MODEL_ARGS+=(
      --e2d2-eval-block-align-tokens "${E2D2_EVAL_BLOCK_ALIGN_TOKENS}"
      --e2d2-eval-block-align-data-path "${E2D2_EVAL_BLOCK_ALIGN_DATA_PATH}"
      --e2d2-eval-block-align-seed "${E2D2_EVAL_BLOCK_ALIGN_SEED}"
    )
  fi
fi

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

RUNTIME_ARGS=(
  --micro-batch-size "${LM_EVAL_BATCH_SIZE}"
  --global-batch-size "${EFFECTIVE_GLOBAL_BATCH_SIZE}"
  --bf16
  --skip-train
  --no-load-optim
  --no-load-rng
  --no-check-for-nan-in-loss-and-grad
  --load "${CHECKPOINT_PATH}"
  --ckpt-format torch_dist
  --auto-detect-ckpt-format
  --distributed-timeout-minutes 60
  --tokenizer-type HuggingFaceTokenizer
  --tokenizer-model "${TOKENIZER_MODEL}"
  --trust-remote-code
)
# The released 1B DiffAR checkpoint (e2d2_e9d10_bs128_apccs-balance2o1, iter 47684) is a first-generation
# checkpoint: its args store num_layers = encoder count (9) while the model is built with
# --num-layers = encoder + decoder (19), so Megatron's check_checkpoint_args() aborts. --finetune skips
# only that metadata comparison; the weights still load strictly. Not needed for the GPT-1B baseline.
if [[ "${E2D2_LEGACY_NUM_LAYERS:-0}" == "1" ]]; then
  RUNTIME_ARGS+=(--finetune)
fi
if [[ -n "${CHECKPOINT_ITER}" ]]; then
  RUNTIME_ARGS+=(--ckpt-step "${CHECKPOINT_ITER}")
fi

GENERATION_ARGS=(
  --lm-eval-gen-max-tokens "${LM_EVAL_GEN_MAX_TOKENS}"
  --sample-temperature "${SAMPLE_TEMPERATURE}"
  --sample-top-k "${SAMPLE_TOP_K}"
  --sample-top-p "${SAMPLE_TOP_P}"
  --e2d2-encoder-refresh "${E2D2_ENCODER_REFRESH}"
  --e2d2-confidence-refinement-steps "${E2D2_CONFIDENCE_REFINEMENT_STEPS}"
  --e2d2-corrector-steps "${E2D2_CORRECTOR_STEPS}"
  --e2d2-corrector-attention "${E2D2_CORRECTOR_ATTENTION}"
  --e2d2-corrector-prefix-source "${E2D2_CORRECTOR_PREFIX_SOURCE}"
  --e2d2-corrector-update-mode "${E2D2_CORRECTOR_UPDATE_MODE}"
  --e2d2-self-correction-loss-weight "${E2D2_SELF_CORRECTION_LOSS_WEIGHT}"
  --e2d2-self-correction-weight-mode "${E2D2_SELF_CORRECTION_WEIGHT_MODE}"
)
if [[ "${SAMPLE_VALID_VOCAB_SIZE}" != "none" ]]; then
  GENERATION_ARGS+=(--sample-valid-vocab-size "${SAMPLE_VALID_VOCAB_SIZE}")
fi
if bool_env_enabled "${SAMPLE_USE_KV_CACHE}"; then
  GENERATION_ARGS+=(--sample-use-kv-cache)
fi
if bool_env_enabled "${SAMPLE_USE_ENCODER_KV_CACHE}"; then
  GENERATION_ARGS+=(--sample-use-encoder-kv-cache)
fi
if bool_env_enabled "${E2D2_CLEAN_QFORMER_USE_KV_CACHE}"; then
  GENERATION_ARGS+=(--e2d2-clean-qformer-use-kv-cache)
fi

EVAL_ARGS=(
  --lm-eval-tasks "${TASKS}"
  --lm-eval-num-fewshot "${NUM_FEWSHOT}"
  --lm-eval-batch-size "${LM_EVAL_BATCH_SIZE}"
  --lm-eval-limit "${LM_EVAL_LIMIT}"
  --lm-eval-output-path "${RESULTS_PATH}"
  --lm-eval-cache-path "${LM_EVAL_CACHE_PATH}"
  --lm-eval-cache-requests "${LM_EVAL_CACHE_REQUESTS}"
  --lm-eval-bootstrap-iters "${LM_EVAL_BOOTSTRAP_ITERS}"
  --lm-eval-log-samples "${LM_EVAL_LOG_SAMPLES}"
  --lm-eval-keep-leading-bos "${LM_EVAL_KEEP_LEADING_BOS}"
)

{
  echo "Launching lm-eval for E2D2-AR 1B FineWeb-100B"
  echo "Checkpoint: ${CHECKPOINT_PATH} (iteration ${EVAL_ITER})"
  echo "Tokenizer: ${TOKENIZER_MODEL}"
  echo "Attention backend: ${E2D2_ATTENTION_BACKEND}"
  echo "E2D2 MLA: enabled=${E2D2_USE_MLA} args=${MLA_ARGS[*]:-<none>}"
  echo "E2D2 decoder conditioning: ${E2D2_DECODER_CONDITIONING}"
  echo "E2D2 training corruption mode: ${E2D2_CORRUPTION_MODE}"
  echo "E2D2 hybrid random mask probability: ${E2D2_HYBRID_RANDOM_MASK_PROB}"
  if [[ "${LM_EVAL_REQUEST_TYPE}" == "generate" ]]; then
    echo "Generation: max_tokens=${LM_EVAL_GEN_MAX_TOKENS}, temperature=${SAMPLE_TEMPERATURE}, top_k=${SAMPLE_TOP_K}, top_p=${SAMPLE_TOP_P}, encoder_refresh=${E2D2_ENCODER_REFRESH}"
  else
    echo "E2D2 eval corruption mode: ${E2D2_EVAL_CORRUPTION_MODE} (coarse_to_fine_step=${E2D2_COARSE_TO_FINE_STEP}, mc_samples=${E2D2_MONTE_CARLO_SAMPLES})"
    if [[ "${E2D2_EVAL_CORRUPTION_MODE}" == "full_mask_with_correct" ]]; then
      echo "E2D2 corrector likelihood: attention=${E2D2_CORRECTOR_ATTENTION}, prefix_source=${E2D2_CORRECTOR_PREFIX_SOURCE}, update_mode=${E2D2_CORRECTOR_UPDATE_MODE}"
    fi
  fi
  echo "Tokenizer keep leading BOS: ${LM_EVAL_KEEP_LEADING_BOS}"
  echo "Parallelism: tensor=${TP_SIZE}, data=${DP_SIZE}, gpus_per_node=${GPUS_PER_NODE}, nodes=${NNODES}"
  echo "Tasks: ${TASKS}, num_fewshot=${NUM_FEWSHOT}, per_gpu_batch_size=${LM_EVAL_BATCH_SIZE}"
  echo "Results: ${RESULTS_PATH}"
  printf '%q ' "${TORCH_LAUNCH[@]}" "${DISTRIBUTED_ARGS[@]}" "${PROJECT_ROOT}/scripts/lm_eval_megatron.py" \
    "${MODEL_ARGS[@]}" "${MLA_ARGS[@]}" "${RUNTIME_ARGS[@]}" "${GENERATION_ARGS[@]}" "${EVAL_ARGS[@]}" --distributed-backend nccl
  echo
} | tee -a "${LOG_FILE}"

"${TORCH_LAUNCH[@]}" "${DISTRIBUTED_ARGS[@]}" \
  "${PROJECT_ROOT}/scripts/lm_eval_megatron.py" \
  "${MODEL_ARGS[@]}" \
  "${MLA_ARGS[@]}" \
  "${RUNTIME_ARGS[@]}" \
  "${GENERATION_ARGS[@]}" \
  "${EVAL_ARGS[@]}" \
  --distributed-backend nccl 2>&1 | tee -a "${LOG_FILE}"
