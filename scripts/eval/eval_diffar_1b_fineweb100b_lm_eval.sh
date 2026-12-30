#!/usr/bin/env bash
set -euo pipefail

# Evaluate the Megatron DiffAR 1B FineWeb-100B checkpoint with lm-eval tasks.

export CUDA_DEVICE_MAX_CONNECTIONS=${CUDA_DEVICE_MAX_CONNECTIONS:-1}
export TORCH_NCCL_AVOID_RECORD_STREAMS=${TORCH_NCCL_AVOID_RECORD_STREAMS:-1}
export NVTE_ALLOW_NONDETERMINISTIC_ALGO=${NVTE_ALLOW_NONDETERMINISTIC_ALGO:-1}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

PROJECT_ROOT="${PROJECT_ROOT:-}"
: "${PROJECT_ROOT:?Set PROJECT_ROOT to the DiffAR repository checkout (see README, Quickstart)}"
MEGATRON_ROOT="${MEGATRON_ROOT:-${PROJECT_ROOT}/third_party/Megatron-LM}"
: "${MEGATRON_ROOT:?Set MEGATRON_ROOT to the Megatron-LM checkout (see README, Quickstart)}"
DIFFAR_USE_MLA=${DIFFAR_USE_MLA:-${USE_MLA:-0}}
case "${DIFFAR_USE_MLA}" in
  1|true|TRUE|yes|YES|on|ON) DIFFAR_USE_MLA=1 ;;
  0|false|FALSE|no|NO|off|OFF) DIFFAR_USE_MLA=0 ;;
  *)
    echo "Invalid DIFFAR_USE_MLA=${DIFFAR_USE_MLA}; expected 0/1, true/false, yes/no, or on/off." >&2
    exit 1
    ;;
esac
bool_env_enabled() {
  case "${1:-0}" in
    1|true|TRUE|yes|YES|on|ON) return 0 ;;
    *) return 1 ;;
  esac
}
if [[ "${DIFFAR_USE_MLA}" == "1" ]]; then
  DIFFAR_ATTENTION_BACKEND=${DIFFAR_ATTENTION_BACKEND:-flex}
else
  DIFFAR_ATTENTION_BACKEND=${DIFFAR_ATTENTION_BACKEND:-magi}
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

HF_HOME="${HF_HOME:-${HF_HUB_CACHE:+$(dirname "${HF_HUB_CACHE}")}}"
: "${HF_HOME:?Set HF_HOME to the Hugging Face cache (see README, Quickstart)}"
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

DIFFAR_ENCODER_LAYERS=${DIFFAR_ENCODER_LAYERS:-14}
DIFFAR_DECODER_LAYERS=${DIFFAR_DECODER_LAYERS:-5}

SEQ_LEN=${SEQ_LEN:-2048}
VOCAB_SIZE=${VOCAB_SIZE:-32001}
PADDED_VOCAB_SIZE=${PADDED_VOCAB_SIZE:-32064}
MASK_TOKEN_ID=${MASK_TOKEN_ID:-32000}
MAKE_VOCAB_DIVISIBLE_BY=${MAKE_VOCAB_DIVISIBLE_BY:-64}
DIFFAR_BLOCK_SIZE=${DIFFAR_BLOCK_SIZE:-64}
DIFFAR_CORRUPTION_MODE=${DIFFAR_CORRUPTION_MODE:-block_causal}
DIFFAR_HYBRID_RANDOM_MASK_PROB=${DIFFAR_HYBRID_RANDOM_MASK_PROB:-0.5}
# Optional: prepend N tokens (per block: last N-1 tokens from a training doc + </s>) so short
# prompts start in later diffusion blocks. 0=off.
DIFFAR_EVAL_BLOCK_ALIGN_TOKENS=${DIFFAR_EVAL_BLOCK_ALIGN_TOKENS:-0}
DIFFAR_EVAL_BLOCK_ALIGN_DATA_PATH="${DIFFAR_EVAL_BLOCK_ALIGN_DATA_PATH:-}"
DIFFAR_EVAL_BLOCK_ALIGN_SEED="${DIFFAR_EVAL_BLOCK_ALIGN_SEED:-1234}"
if [[ "${DIFFAR_EVAL_BLOCK_ALIGN_TOKENS}" != "0" && -z "${DIFFAR_EVAL_BLOCK_ALIGN_DATA_PATH}" ]]; then
  echo "Set DIFFAR_EVAL_BLOCK_ALIGN_DATA_PATH to an indexed dataset prefix when DIFFAR_EVAL_BLOCK_ALIGN_TOKENS is nonzero." >&2
  exit 1
fi
DIFFAR_CTF_STEP=${DIFFAR_CTF_STEP:-1}
DIFFAR_DECODER_CONDITIONING=${DIFFAR_DECODER_CONDITIONING:-tok}
DIFFAR_CLEAN_COMPRESSION=${DIFFAR_CLEAN_COMPRESSION:-none}
DIFFAR_CLEAN_COMPRESSION_RATE=${DIFFAR_CLEAN_COMPRESSION_RATE:-1}
DIFFAR_CLEAN_QFORMER_NUM_LAYERS=${DIFFAR_CLEAN_QFORMER_NUM_LAYERS:-1}

# OUTPUT_ROOT=${OUTPUT_ROOT:-${PROJECT_ROOT}/out/diffar_1b_fineweb100b}
OUTPUT_ROOT=${OUTPUT_ROOT:-${PROJECT_ROOT}/out/diffar_1b_fineweb100b_bs${DIFFAR_BLOCK_SIZE}_encoder-out-full}
# OUTPUT_ROOT=${OUTPUT_ROOT:-${PROJECT_ROOT}/out/diffar_1b_fineweb100b_bs${DIFFAR_BLOCK_SIZE}}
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
DIFFAR_REFRESH_MODE=${DIFFAR_REFRESH_MODE:-block}
DIFFAR_EOD_TOKEN_ID=${DIFFAR_EOD_TOKEN_ID:-}
DIFFAR_CLEAN_QFORMER_USE_KV_CACHE=${DIFFAR_CLEAN_QFORMER_USE_KV_CACHE:-0}
RESULTS_SUFFIX=${RESULTS_SUFFIX:-}
if [[ -z "${RESULTS_SUFFIX}" ]]; then
  if [[ "${NUM_FEWSHOT}" != "0" ]]; then
    RESULTS_SUFFIX="_${NUM_FEWSHOT}shot"
  fi
  if [[ "${LM_EVAL_REQUEST_TYPE}" != "generate" ]]; then
    RESULTS_SUFFIX="${RESULTS_SUFFIX}_coarse_to_fine_k${DIFFAR_CTF_STEP}"
  fi
fi
DEFAULT_CACHE_PATH="${EVAL_OUTPUT_DIR}/cache_${TASKS//,/_}_iter${EVAL_ITER}${RESULTS_SUFFIX}.sqlite"
LM_EVAL_CACHE_PATH=${LM_EVAL_CACHE_PATH:-${DEFAULT_CACHE_PATH}}
LM_EVAL_CACHE_PATH="none"
RESULTS_PATH=${RESULTS_PATH:-${EVAL_OUTPUT_DIR}/${TASKS//,/_}_iter${EVAL_ITER}${RESULTS_SUFFIX}.json}
LOG_FILE=${LOG_FILE:-${LOG_DIR}/eval_lm_eval_${TASKS//,/_}_$(date +%Y%m%d_%H%M%S).log}

export PYTHONPATH="${PROJECT_ROOT}:${MEGATRON_ROOT}:${PYTHONPATH:-}"
if [[ "${DIFFAR_ATTENTION_BACKEND}" == "magi" ]]; then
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
  --eval-architecture diffar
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
  --diffar-attention-backend "${DIFFAR_ATTENTION_BACKEND}"
  --diffar-decoder-conditioning "${DIFFAR_DECODER_CONDITIONING}"
  --diffar-clean-compression "${DIFFAR_CLEAN_COMPRESSION}"
  --diffar-clean-compression-rate "${DIFFAR_CLEAN_COMPRESSION_RATE}"
  --diffar-clean-qformer-num-layers "${DIFFAR_CLEAN_QFORMER_NUM_LAYERS}"
  --diffar-corruption-mode "${DIFFAR_CORRUPTION_MODE}"
  --diffar-hybrid-random-mask-prob "${DIFFAR_HYBRID_RANDOM_MASK_PROB}"
  --vocab-size "${VOCAB_SIZE}"
  --padded-vocab-size "${PADDED_VOCAB_SIZE}"
  --make-vocab-size-divisible-by "${MAKE_VOCAB_DIVISIBLE_BY}"
  --tensor-model-parallel-size "${TP_SIZE}"
  --pipeline-model-parallel-size "${PP_SIZE}"
  --context-parallel-size "${CP_SIZE}"
)
if [[ "${LM_EVAL_REQUEST_TYPE}" != "generate" ]]; then
  MODEL_ARGS+=(
    --diffar-ctf-step "${DIFFAR_CTF_STEP}"
  )
  if [[ "${DIFFAR_EVAL_BLOCK_ALIGN_TOKENS}" != "0" ]]; then
    MODEL_ARGS+=(
      --diffar-eval-block-align-tokens "${DIFFAR_EVAL_BLOCK_ALIGN_TOKENS}"
      --diffar-eval-block-align-data-path "${DIFFAR_EVAL_BLOCK_ALIGN_DATA_PATH}"
      --diffar-eval-block-align-seed "${DIFFAR_EVAL_BLOCK_ALIGN_SEED}"
    )
  fi
fi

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
# The released 1B DiffAR checkpoint (diffar_1b_e9d10_s128_prefix-cs-ar_w2c1n, iter 47684) is a first-generation
# checkpoint: its args store num_layers = encoder count (9) while the model is built with
# --num-layers = encoder + decoder (19), so Megatron's check_checkpoint_args() aborts. --finetune skips
# only that metadata comparison; the weights still load strictly. The flag is shipped in the
# checkpoint sidecar's load_flags (diffar_metadata.json next to the safetensors shards) and picked up
# here when common.pt is absent. The GPT-1B baseline needs no extra flag.
SIDECAR_LOAD_FLAGS=()
SIDECAR_ITER="${CHECKPOINT_ITER:-$(<"${CHECKPOINT_PATH}/latest_checkpointed_iteration.txt")}"
printf -v CKPT_ITER_DIR "iter_%07d" "${SIDECAR_ITER}"
CKPT_ITER_DIR="${CHECKPOINT_PATH}/${CKPT_ITER_DIR}"
if [[ ! -f "${CKPT_ITER_DIR}/common.pt" && -f "${CKPT_ITER_DIR}/diffar_metadata.json" ]]; then
    mapfile -t SIDECAR_LOAD_FLAGS < <("${PYTHON}" -c '
import json, sys
flags = json.load(open(sys.argv[1])).get("load_flags", [])
for flag in flags:
    if flag not in ("--no-load-optim", "--no-load-rng"):
        print(flag)
' "${CKPT_ITER_DIR}/diffar_metadata.json")
fi
RUNTIME_ARGS+=("${SIDECAR_LOAD_FLAGS[@]}")
if [[ -n "${CHECKPOINT_ITER}" ]]; then
  RUNTIME_ARGS+=(--ckpt-step "${CHECKPOINT_ITER}")
fi

GENERATION_ARGS=(
  --lm-eval-gen-max-tokens "${LM_EVAL_GEN_MAX_TOKENS}"
  --sample-temperature "${SAMPLE_TEMPERATURE}"
  --sample-top-k "${SAMPLE_TOP_K}"
  --sample-top-p "${SAMPLE_TOP_P}"
  --diffar-refresh-mode "${DIFFAR_REFRESH_MODE}"
)
if [[ -n "${DIFFAR_EOD_TOKEN_ID}" ]]; then
  GENERATION_ARGS+=(--diffar-eod-token-id "${DIFFAR_EOD_TOKEN_ID}")
fi
if [[ "${SAMPLE_VALID_VOCAB_SIZE}" != "none" ]]; then
  GENERATION_ARGS+=(--sample-valid-vocab-size "${SAMPLE_VALID_VOCAB_SIZE}")
fi
if bool_env_enabled "${SAMPLE_USE_KV_CACHE}"; then
  GENERATION_ARGS+=(--sample-use-kv-cache)
fi
if bool_env_enabled "${SAMPLE_USE_ENCODER_KV_CACHE}"; then
  GENERATION_ARGS+=(--sample-use-encoder-kv-cache)
fi
if bool_env_enabled "${DIFFAR_CLEAN_QFORMER_USE_KV_CACHE}"; then
  GENERATION_ARGS+=(--diffar-clean-qformer-use-kv-cache)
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
  echo "Launching lm-eval for DiffAR 1B FineWeb-100B"
  echo "Checkpoint: ${CHECKPOINT_PATH} (iteration ${EVAL_ITER})"
  echo "Tokenizer: ${TOKENIZER_MODEL}"
  echo "Attention backend: ${DIFFAR_ATTENTION_BACKEND}"
  echo "DiffAR MLA: enabled=${DIFFAR_USE_MLA} args=${MLA_ARGS[*]:-<none>}"
  echo "DiffAR decoder conditioning: ${DIFFAR_DECODER_CONDITIONING}"
  echo "DiffAR training corruption mode: ${DIFFAR_CORRUPTION_MODE}"
  echo "DiffAR hybrid random mask probability: ${DIFFAR_HYBRID_RANDOM_MASK_PROB}"
  if [[ "${LM_EVAL_REQUEST_TYPE}" == "generate" ]]; then
    echo "Generation: max_tokens=${LM_EVAL_GEN_MAX_TOKENS}, temperature=${SAMPLE_TEMPERATURE}, top_k=${SAMPLE_TOP_K}, top_p=${SAMPLE_TOP_P}, encoder_refresh=${DIFFAR_REFRESH_MODE}"
  else
    echo "DiffAR likelihood scoring: coarse-to-fine step k=${DIFFAR_CTF_STEP}"
  fi
  echo "Tokenizer keep leading BOS: ${LM_EVAL_KEEP_LEADING_BOS}"
  echo "Parallelism: tensor=${TP_SIZE}, data=${DP_SIZE}, gpus_per_node=${GPUS_PER_NODE}, nodes=${NNODES}"
  echo "Tasks: ${TASKS}, num_fewshot=${NUM_FEWSHOT}, per_gpu_batch_size=${LM_EVAL_BATCH_SIZE}"
  echo "Results: ${RESULTS_PATH}"
  printf '%q ' "${TORCH_LAUNCH[@]}" "${DISTRIBUTED_ARGS[@]}" -m megatron_diffar.lm_eval_adapter \
    "${MODEL_ARGS[@]}" "${MLA_ARGS[@]}" "${RUNTIME_ARGS[@]}" "${GENERATION_ARGS[@]}" "${EVAL_ARGS[@]}" --distributed-backend nccl
  echo
} | tee -a "${LOG_FILE}"

"${TORCH_LAUNCH[@]}" "${DISTRIBUTED_ARGS[@]}" \
  -m megatron_diffar.lm_eval_adapter \
  "${MODEL_ARGS[@]}" \
  "${MLA_ARGS[@]}" \
  "${RUNTIME_ARGS[@]}" \
  "${GENERATION_ARGS[@]}" \
  "${EVAL_ARGS[@]}" \
  --distributed-backend nccl 2>&1 | tee -a "${LOG_FILE}"
