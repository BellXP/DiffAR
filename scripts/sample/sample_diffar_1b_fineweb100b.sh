#!/usr/bin/env bash
set -euo pipefail

# Sample from the Megatron DiffAR 1B FineWeb-100B checkpoint.

export CUDA_DEVICE_MAX_CONNECTIONS=${CUDA_DEVICE_MAX_CONNECTIONS:-1}
export TORCH_NCCL_AVOID_RECORD_STREAMS=${TORCH_NCCL_AVOID_RECORD_STREAMS:-1}
export NVTE_ALLOW_NONDETERMINISTIC_ALGO=${NVTE_ALLOW_NONDETERMINISTIC_ALGO:-1}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

PROJECT_ROOT="${PROJECT_ROOT:-}"
: "${PROJECT_ROOT:?Set PROJECT_ROOT to the DiffAR repository checkout (see README, Quickstart)}"
MEGATRON_ROOT="${MEGATRON_ROOT:-${PROJECT_ROOT}/third_party/Megatron-LM}"
: "${MEGATRON_ROOT:?Set MEGATRON_ROOT to the Megatron-LM checkout (see README, Quickstart)}"
MAGI_ROOT="${MAGI_ROOT:-}"
DIFFAR_ATTENTION_BACKEND=${DIFFAR_ATTENTION_BACKEND:-magi}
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

HF_HOME="${HF_HOME:-${HF_HUB_CACHE:+$(dirname "${HF_HUB_CACHE}")}}"
: "${HF_HOME:?Set HF_HOME to the Hugging Face cache (see README, Quickstart)}"
export HF_HOME
export HF_HUB_CACHE=${HF_HUB_CACHE:-${HF_HOME}/hub}
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-${HF_HOME}/datasets}
if [[ "${HF_OFFLINE:-0}" == "1" ]]; then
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
HOST_GPU_NUM="${HOST_GPU_NUM:-${GPUS_PER_NODE:-${TP_SIZE}}}"
HOST_NUM="${HOST_NUM:-${NNODES:-${NUM_NODES:-1}}}"
MASTER_ADDR="${MASTER_ADDR:-}"
MASTER_PORT="${MASTER_PORT:-6024}"

GPUS_PER_NODE="${HOST_GPU_NUM}"
NNODES="${HOST_NUM}"
WORLD_SIZE=$(( GPUS_PER_NODE * NNODES ))
if [[ "${WORLD_SIZE}" -ne "${TP_SIZE}" ]]; then
  echo "Sampling expects HOST_GPU_NUM*HOST_NUM == TP_SIZE (data parallel size 1)." >&2
  echo "Got WORLD_SIZE=${WORLD_SIZE}, TP_SIZE=${TP_SIZE}." >&2
  exit 1
fi
if [[ "${PP_SIZE}" -ne 1 || "${CP_SIZE}" -ne 1 ]]; then
  echo "Sampling requires PP_SIZE=1 and CP_SIZE=1." >&2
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

SEQ_LEN=${SEQ_LEN:-2048}
VOCAB_SIZE=${VOCAB_SIZE:-32001}
PADDED_VOCAB_SIZE=${PADDED_VOCAB_SIZE:-32064}
MASK_TOKEN_ID=${MASK_TOKEN_ID:-32000}
MAKE_VOCAB_DIVISIBLE_BY=${MAKE_VOCAB_DIVISIBLE_BY:-64}
DIFFAR_BLOCK_SIZE=${DIFFAR_BLOCK_SIZE:-64}
DIFFAR_DECODER_CONDITIONING=${DIFFAR_DECODER_CONDITIONING:-tok}
DIFFAR_CLEAN_COMPRESSION=${DIFFAR_CLEAN_COMPRESSION:-none}
DIFFAR_CLEAN_COMPRESSION_RATE=${DIFFAR_CLEAN_COMPRESSION_RATE:-1}
DIFFAR_CLEAN_QFORMER_NUM_LAYERS=${DIFFAR_CLEAN_QFORMER_NUM_LAYERS:-1}
DIFFAR_ENCODER_LAYERS=${DIFFAR_ENCODER_LAYERS:-14}
DIFFAR_DECODER_LAYERS=${DIFFAR_DECODER_LAYERS:-5}

OUTPUT_ROOT=${OUTPUT_ROOT:-${PROJECT_ROOT}/out/diffar_1b_fineweb100b_bs${DIFFAR_BLOCK_SIZE}}
CHECKPOINT_PATH=${CHECKPOINT_PATH:-${OUTPUT_ROOT}/checkpoints}
LOG_DIR=${LOG_DIR:-${OUTPUT_ROOT}/logs}
SAMPLE_OUTPUT_DIR=${SAMPLE_OUTPUT_DIR:-${OUTPUT_ROOT}/samples}
mkdir -p "${LOG_DIR}" "${SAMPLE_OUTPUT_DIR}"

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
  SAMPLE_ITER="${CHECKPOINT_ITER}"
else
  SAMPLE_ITER=$(<"${CHECKPOINT_PATH}/latest_checkpointed_iteration.txt")
fi

PROMPT=${PROMPT:-"Who are you?"}
PROMPT_FILE=${PROMPT_FILE:-}
NUM_SAMPLES=${NUM_SAMPLES:-2}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-128}
TEMPERATURE=${TEMPERATURE:-1.0}
TOP_K=${TOP_K:-10}
TOP_P=${TOP_P:-1.0}
SEED=${SEED:-1234}
DIFFAR_REFRESH_MODE=${DIFFAR_REFRESH_MODE:-block}
DIFFAR_EOD_TOKEN_ID=${DIFFAR_EOD_TOKEN_ID:-}
ANNOTATE_BLOCK_BOUNDARIES=${ANNOTATE_BLOCK_BOUNDARIES:-1}
BLOCK_BOUNDARY_ANNOTATION=${BLOCK_BOUNDARY_ANNOTATION:-"<|diffar_block_boundary|>"}
PRINT_FULL_TEXT=${PRINT_FULL_TEXT:-0}
PRINT_TOKEN_IDS=${PRINT_TOKEN_IDS:-0}
KEEP_LEADING_BOS=${KEEP_LEADING_BOS:-0}
SAMPLE_OUTPUT_PATH=${SAMPLE_OUTPUT_PATH:-${SAMPLE_OUTPUT_DIR}/sample_iter${SAMPLE_ITER}.json}
LOG_FILE=${LOG_FILE:-${LOG_DIR}/sample_$(date +%Y%m%d_%H%M%S).log}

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
  --vocab-size "${VOCAB_SIZE}"
  --padded-vocab-size "${PADDED_VOCAB_SIZE}"
  --make-vocab-size-divisible-by "${MAKE_VOCAB_DIVISIBLE_BY}"
  --tensor-model-parallel-size "${TP_SIZE}"
  --pipeline-model-parallel-size "${PP_SIZE}"
  --context-parallel-size "${CP_SIZE}"
)

RUNTIME_ARGS=(
  --micro-batch-size "${NUM_SAMPLES}"
  --global-batch-size "${NUM_SAMPLES}"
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
  --seed "${SEED}"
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

SAMPLE_ARGS=(
  --sample-prompt "${PROMPT}"
  --sample-num-samples "${NUM_SAMPLES}"
  --sample-max-new-tokens "${MAX_NEW_TOKENS}"
  --sample-temperature "${TEMPERATURE}"
  --sample-top-k "${TOP_K}"
  --sample-top-p "${TOP_P}"
  --diffar-refresh-mode "${DIFFAR_REFRESH_MODE}"
  --sample-output-path "${SAMPLE_OUTPUT_PATH}"
)
if [[ -n "${DIFFAR_EOD_TOKEN_ID}" ]]; then
  SAMPLE_ARGS+=(--diffar-eod-token-id "${DIFFAR_EOD_TOKEN_ID}")
fi
if [[ -n "${PROMPT_FILE}" ]]; then
  SAMPLE_ARGS+=(--sample-prompt-file "${PROMPT_FILE}")
fi
if [[ "${ANNOTATE_BLOCK_BOUNDARIES}" == "1" ]]; then
  SAMPLE_ARGS+=(--sample-block-boundary-annotation "${BLOCK_BOUNDARY_ANNOTATION}")
fi
if [[ "${PRINT_FULL_TEXT}" == "1" ]]; then
  SAMPLE_ARGS+=(--sample-print-full-text)
fi
if [[ "${PRINT_TOKEN_IDS}" == "1" ]]; then
  SAMPLE_ARGS+=(--sample-print-token-ids)
fi
if [[ "${KEEP_LEADING_BOS}" == "1" ]]; then
  SAMPLE_ARGS+=(--sample-keep-leading-bos)
fi

{
  echo "Launching DiffAR sampling"
  echo "Checkpoint: ${CHECKPOINT_PATH} (iteration ${SAMPLE_ITER})"
  echo "Tokenizer: ${TOKENIZER_MODEL}"
  echo "Attention backend: ${DIFFAR_ATTENTION_BACKEND}"
  echo "DiffAR decoder conditioning: ${DIFFAR_DECODER_CONDITIONING}"
  echo "Prompt: ${PROMPT}"
  echo "Sampling: num_samples=${NUM_SAMPLES}, max_new_tokens=${MAX_NEW_TOKENS}, temperature=${TEMPERATURE}, top_k=${TOP_K}, top_p=${TOP_P}, refresh=${DIFFAR_REFRESH_MODE}"
  echo "Block boundaries: annotate=${ANNOTATE_BLOCK_BOUNDARIES}, marker=${BLOCK_BOUNDARY_ANNOTATION}"
  echo "Printing: full_text=${PRINT_FULL_TEXT}, token_ids=${PRINT_TOKEN_IDS}, keep_leading_bos=${KEEP_LEADING_BOS}"
  echo "Parallelism: tensor=${TP_SIZE}, gpus_per_node=${GPUS_PER_NODE}, nodes=${NNODES}"
  echo "Samples: ${SAMPLE_OUTPUT_PATH}"
  printf '%q ' "${TORCH_LAUNCH[@]}" "${DISTRIBUTED_ARGS[@]}" -m megatron_diffar.generate \
    "${MODEL_ARGS[@]}" "${RUNTIME_ARGS[@]}" "${SAMPLE_ARGS[@]}" --distributed-backend nccl
  echo
} | tee -a "${LOG_FILE}"

"${TORCH_LAUNCH[@]}" "${DISTRIBUTED_ARGS[@]}" \
  -m megatron_diffar.generate \
  "${MODEL_ARGS[@]}" \
  "${RUNTIME_ARGS[@]}" \
  "${SAMPLE_ARGS[@]}" \
  --distributed-backend nccl 2>&1 | tee -a "${LOG_FILE}"
