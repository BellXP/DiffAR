#!/usr/bin/env bash
set -euo pipefail

# DiffAR v1.2 Qwen3-4B (31 encoder + 5 decoder, S=16, fuse+cs+ar) 4-node launcher.
# Stream-routed saddle-free gated LoRA + standalone mask_embedding + frozen Clean-AR base.

export CUDA_DEVICE_MAX_CONNECTIONS=${CUDA_DEVICE_MAX_CONNECTIONS:-1}
export TORCH_NCCL_AVOID_RECORD_STREAMS=${TORCH_NCCL_AVOID_RECORD_STREAMS:-1}
export NVTE_ALLOW_NONDETERMINISTIC_ALGO=${NVTE_ALLOW_NONDETERMINISTIC_ALGO:-1}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
MEGATRON_ROOT="${MEGATRON_ROOT:-${PROJECT_ROOT}/third_party/Megatron-LM}"
export PYTHONPATH="${PROJECT_ROOT}:${MEGATRON_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

VENV_ROOT="${VENV_ROOT:-${VENV_PATH:-}}"
if [[ "${DIFFAR_LAUNCHER_DRY_RUN:-0}" == "1" && -z "${VENV_ROOT}" ]]; then
  PYTHON="${PYTHON:-$(command -v python3 || echo python)}"
  TORCH_LAUNCH=("${PYTHON}" -m torch.distributed.run)
else
  : "${VENV_ROOT:?Set VENV_ROOT to the Python virtual environment}"
  PYTHON=${PYTHON:-${VENV_ROOT}/bin/python}
  BASE_PY_BIN="$(dirname "$(readlink -f "${PYTHON}")")"
  export PATH="${VENV_ROOT}/bin:${BASE_PY_BIN}:${PATH}"
  TORCHRUN=${TORCHRUN:-${VENV_ROOT}/bin/torchrun}
  if [[ -x "${TORCHRUN}" ]]; then
    TORCH_LAUNCH=("${TORCHRUN}")
  else
    TORCH_LAUNCH=("${PYTHON}" -m torch.distributed.run)
  fi
fi

HF_QWEN3_PATH="${HF_QWEN3_PATH:-Qwen/Qwen3-4B}"
TOKENIZER_MODEL="${TOKENIZER_MODEL:-${HF_QWEN3_PATH}}"
ONPOLICY_U32_BIN="${ONPOLICY_U32_BIN:-${PROJECT_ROOT}/../data/onpolicy_qwen3_4b_dualmode_unpadded_u32.bin}"
FINEWEB_100B_U32_BIN="${FINEWEB_100B_U32_BIN:-}"
FINEWEB_U32_BIN="${FINEWEB_U32_BIN:-}"
C4_U32_BIN="${C4_U32_BIN:-}"
if [[ "${DIFFAR_LAUNCHER_DRY_RUN:-0}" == "1" ]]; then
  FINEWEB_100B_U32_BIN="${FINEWEB_100B_U32_BIN:-<FINEWEB_100B_U32_BIN>}"
  FINEWEB_U32_BIN="${FINEWEB_U32_BIN:-<FINEWEB_U32_BIN>}"
  C4_U32_BIN="${C4_U32_BIN:-<C4_U32_BIN>}"
fi

DATASET_PRESET="${DATASET_PRESET:-fineweb_100b}"
EXTRA_MEMMAP_WEIGHT="${EXTRA_MEMMAP_WEIGHT:-0.25}"
OFFPOLICY_C4_WEIGHT="${OFFPOLICY_C4_WEIGHT:-0.28}"

if [[ "${DIFFAR_LAUNCHER_DRY_RUN:-0}" != "1" ]]; then
  if [[ ! -d "${HF_QWEN3_PATH}" ]]; then
    echo "Missing HF Qwen3 directory: ${HF_QWEN3_PATH}" >&2
    exit 1
  fi
  if [[ "${DATASET_PRESET}" == "blend" || "${DATASET_PRESET}" == "onpolicy_only" ]]; then
    if [[ ! -f "${ONPOLICY_U32_BIN}" ]]; then
      echo "Missing unpacked-stripped on-policy uint32 memmap file: ${ONPOLICY_U32_BIN}" >&2
      echo "Build it first with: python scripts/data/pack_unpadded_qwen3_rollouts.py --out-bin ${ONPOLICY_U32_BIN}" >&2
      exit 1
    fi
  fi
  if [[ "${DATASET_PRESET}" == "blend" || "${DATASET_PRESET}" == "fineweb_only" || "${DATASET_PRESET}" == "offpolicy_mix" ]]; then
    if [[ ! -f "${FINEWEB_U32_BIN}" ]]; then
      echo "Missing FineWeb uint32 memmap file: ${FINEWEB_U32_BIN}" >&2
      exit 1
    fi
  fi
  if [[ "${DATASET_PRESET}" == "fineweb_100b" ]]; then
    if [[ ! -f "${FINEWEB_100B_U32_BIN}" ]]; then
      echo "Missing FineWeb-100B uint32 memmap file: ${FINEWEB_100B_U32_BIN}" >&2
      exit 1
    fi
  fi
  if [[ "${DATASET_PRESET}" == "offpolicy_mix" ]]; then
    if [[ ! -f "${C4_U32_BIN}" ]]; then
      echo "Missing C4-En uint32 memmap file: ${C4_U32_BIN}" >&2
      exit 1
    fi
  fi
fi

# Accept either platform-injected NODE_RANK or RANK (node index) on multi-node clusters.
NODE_RANK="${NODE_RANK:-${RANK:-0}}"
HOST_GPU_NUM="${HOST_GPU_NUM:-${GPUS_PER_NODE:-8}}"
HOST_NUM="${HOST_NUM:-${NNODES:-${NUM_NODES:-8}}}"
MASTER_ADDR="${MASTER_ADDR:-}"
MASTER_PORT="${MASTER_PORT:-6012}"

GPUS_PER_NODE="${HOST_GPU_NUM}"
NNODES="${HOST_NUM}"

if [[ "${NNODES}" -gt 1 && "${DIFFAR_LAUNCHER_DRY_RUN:-0}" != "1" ]]; then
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
GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-512}
MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE:-4}
TOKENS_PER_ITER=$(( GLOBAL_BATCH_SIZE * SEQ_LEN ))
TRAIN_ITERS=${TRAIN_ITERS:-$(( (TRAIN_TOKENS + TOKENS_PER_ITER - 1) / TOKENS_PER_ITER ))}
WARMUP_TOKENS=${WARMUP_TOKENS:-1000000000}
LR_WARMUP_ITERS=${LR_WARMUP_ITERS:-$(( (WARMUP_TOKENS + TOKENS_PER_ITER - 1) / TOKENS_PER_ITER ))}
LR_DECAY_ITERS=${LR_DECAY_ITERS:-${TRAIN_ITERS}}

# LR schedule: native Megatron WSD (warmup -> stable -> decay) by default.
LR_DECAY_STYLE="${LR_DECAY_STYLE:-WSD}"
LR_WSD_DECAY_STYLE="${LR_WSD_DECAY_STYLE:-cosine}"
if [[ "${LR_DECAY_STYLE}" == "WSD" ]]; then
  WSD_MAX_DECAY_ITERS=$(( LR_DECAY_ITERS - LR_WARMUP_ITERS ))
  if [[ "${WSD_MAX_DECAY_ITERS}" -lt 1 ]]; then
    echo "WSD requires LR_DECAY_ITERS (${LR_DECAY_ITERS}) > LR_WARMUP_ITERS (${LR_WARMUP_ITERS})." >&2
    exit 1
  fi
  if [[ -n "${LR_WSD_DECAY_ITERS:-}" ]]; then
    # Explicit user override: validate but do not silently rewrite.
    if ! [[ "${LR_WSD_DECAY_ITERS}" =~ ^[0-9]+$ ]] || [[ "${LR_WSD_DECAY_ITERS}" -lt 1 ]] || [[ "${LR_WSD_DECAY_ITERS}" -gt "${WSD_MAX_DECAY_ITERS}" ]]; then
      echo "Invalid LR_WSD_DECAY_ITERS=${LR_WSD_DECAY_ITERS}; expected integer in [1, ${WSD_MAX_DECAY_ITERS}]." >&2
      exit 1
    fi
  else
    if [[ -n "${LR_WSD_DECAY_TOKENS:-}" ]]; then
      LR_WSD_DECAY_ITERS=$(( (LR_WSD_DECAY_TOKENS + TOKENS_PER_ITER - 1) / TOKENS_PER_ITER ))
    elif [[ "${TRAIN_ITERS}" -eq 95368 ]]; then
      # 100B @ GBS=512 x 2048: stable plateau ends exactly at iter_0080000.
      LR_WSD_DECAY_ITERS=15368
    else
      LR_WSD_DECAY_ITERS=$(( (TRAIN_ITERS - LR_WARMUP_ITERS) / 5 ))
    fi
    if [[ "${LR_WSD_DECAY_ITERS}" -lt 1 ]]; then LR_WSD_DECAY_ITERS=1; fi
    if [[ "${LR_WSD_DECAY_ITERS}" -gt "${WSD_MAX_DECAY_ITERS}" ]]; then LR_WSD_DECAY_ITERS="${WSD_MAX_DECAY_ITERS}"; fi
  fi
fi

TP_SIZE=${TP_SIZE:-1}
PP_SIZE=${PP_SIZE:-1}
CP_SIZE=${CP_SIZE:-1}

VOCAB_SIZE=${VOCAB_SIZE:-151936}
VALID_VOCAB_SIZE=${VALID_VOCAB_SIZE:-151669}
MASK_TOKEN_ID=${MASK_TOKEN_ID:-151669}
if [[ -n "${DIFFAR_EOD_TOKEN_ID:-}" ]]; then
  EOD_TOKEN_ID="${DIFFAR_EOD_TOKEN_ID}"
elif [[ -n "${EOD_TOKEN_ID:-}" ]]; then
  :
elif [[ "${DATASET_PRESET}" == "fineweb_100b" || "${DATASET_PRESET}" == "fineweb_only" || "${DATASET_PRESET}" == "offpolicy_mix" ]]; then
  EOD_TOKEN_ID=151643
else
  EOD_TOKEN_ID=151645
fi
MAKE_VOCAB_DIVISIBLE_BY=${MAKE_VOCAB_DIVISIBLE_BY:-64}

DIFFAR_ENCODER_LAYERS=${DIFFAR_ENCODER_LAYERS:-31}
DIFFAR_DECODER_LAYERS=${DIFFAR_DECODER_LAYERS:-5}
DIFFAR_BLOCK_SIZE=${DIFFAR_BLOCK_SIZE:-16}
DIFFAR_DECODER_CONDITIONING=${DIFFAR_DECODER_CONDITIONING:-fuse+cs+ar}
# distill_micro_v2 winner (k16/k8/k4/res7 NLL): bc_full50 + KL-only distillation.
DIFFAR_CORRUPTION_MODE=${DIFFAR_CORRUPTION_MODE:-bc_full50}
DIFFAR_ATTENTION_BACKEND=${DIFFAR_ATTENTION_BACKEND:-flex}
TRANSFORMER_IMPL=${TRANSFORMER_IMPL:-transformer_engine}

LORA_RANK=${LORA_RANK:-128}
LORA_ALPHA=${LORA_ALPHA:-256}

NOISY_CE_WEIGHT=${NOISY_CE_WEIGHT:-0.0}
DISTILL_KL_WEIGHT=${DISTILL_KL_WEIGHT:-1.0}
DISTILL_RKL_WEIGHT=${DISTILL_RKL_WEIGHT:-0.0}
DISTILL_TV_WEIGHT=${DISTILL_TV_WEIGHT:-0.0}
DISTILL_TEMPERATURE=${DISTILL_TEMPERATURE:-1.0}
DISTILL_CHUNK_SIZE=${DISTILL_CHUNK_SIZE:-512}

RUN_TAG="${RUN_TAG:-diffar_v12_qwen3_4b_e${DIFFAR_ENCODER_LAYERS}d${DIFFAR_DECODER_LAYERS}_s${DIFFAR_BLOCK_SIZE}_r${LORA_RANK}_${DATASET_PRESET}}"
# Default outputs live OUTSIDE the git working tree (updates/v12_qwen3_31_5/runs/<RUN_TAG>).
OUTPUT_ROOT=${OUTPUT_ROOT:-${PROJECT_ROOT}/../runs/${RUN_TAG}}
CHECKPOINT_PATH=${CHECKPOINT_PATH:-${OUTPUT_ROOT}/checkpoints}
TENSORBOARD_DIR=${TENSORBOARD_DIR:-${OUTPUT_ROOT}/tensorboard}
DATA_CACHE_PATH=${DATA_CACHE_PATH:-${OUTPUT_ROOT}/data_cache}
LOG_DIR=${LOG_DIR:-${OUTPUT_ROOT}/logs}
LOG_FILE=${LOG_FILE:-${LOG_DIR}/train_node${NODE_RANK}.log}

DISTRIBUTED_ARGS=(
  --nproc_per_node "${GPUS_PER_NODE}"
  --nnodes "${NNODES}"
  --node_rank "${NODE_RANK}"
  --master_addr "${MASTER_ADDR}"
  --master_port "${MASTER_PORT}"
)

MODEL_ARGS=(
  --transformer-impl "${TRANSFORMER_IMPL}"
  --encoder-num-layers "${DIFFAR_ENCODER_LAYERS}"
  --decoder-num-layers "${DIFFAR_DECODER_LAYERS}"
  --hidden-size 2560
  --ffn-hidden-size 9728
  --num-attention-heads 32
  --group-query-attention
  --num-query-groups 8
  --kv-channels 128
  --qk-layernorm
  --normalization RMSNorm
  --norm-epsilon 1e-6
  --swiglu
  --disable-bias-linear
  --position-embedding-type rope
  --rotary-base 1000000
  --seq-length "${SEQ_LEN}"
  --max-position-embeddings "${SEQ_LEN}"
  --attention-dropout 0.0
  --hidden-dropout 0.0
  --vocab-size "${VOCAB_SIZE}"
  --padded-vocab-size "${VOCAB_SIZE}"
  --make-vocab-size-divisible-by "${MAKE_VOCAB_DIVISIBLE_BY}"
  --diffar-valid-vocab-size "${VALID_VOCAB_SIZE}"
  --diffar-mask-token-id "${MASK_TOKEN_ID}"
  --diffar-eod-token-id "${EOD_TOKEN_ID}"
  --diffar-block-size "${DIFFAR_BLOCK_SIZE}"
  --diffar-decoder-conditioning "${DIFFAR_DECODER_CONDITIONING}"
  --diffar-fuse-zero-init
  --diffar-no-encoder-final-norm
  --diffar-init-from-hf "${HF_QWEN3_PATH}"
  --diffar-freeze-base
  --diffar-gated-lora
  --diffar-lora-rank "${LORA_RANK}"
  --diffar-lora-alpha "${LORA_ALPHA}"
  --diffar-lora-clean-stream off
  --diffar-trainable-mask-embedding
  --diffar-clean-loss-weight 0.0
  --diffar-noisy-loss-weight "${NOISY_CE_WEIGHT}"
  --diffar-distill-kl-weight "${DISTILL_KL_WEIGHT}"
  --diffar-distill-rkl-weight "${DISTILL_RKL_WEIGHT}"
  --diffar-distill-tv-weight "${DISTILL_TV_WEIGHT}"
  --diffar-distill-temperature "${DISTILL_TEMPERATURE}"
  --diffar-distill-chunk-size "${DISTILL_CHUNK_SIZE}"
  --diffar-masked-loss-only
  --diffar-corruption-mode "${DIFFAR_CORRUPTION_MODE}"
  --diffar-attention-backend "${DIFFAR_ATTENTION_BACKEND}"
  --diffar-clean-compression none
  --diffar-clean-compression-rate 1
  --tensor-model-parallel-size "${TP_SIZE}"
  --pipeline-model-parallel-size "${PP_SIZE}"
  --context-parallel-size "${CP_SIZE}"
)

TRAIN_ARGS=(
  --micro-batch-size "${MICRO_BATCH_SIZE}"
  --global-batch-size "${GLOBAL_BATCH_SIZE}"
  --train-iters "${TRAIN_ITERS}"
  --lr "${LR:-2.5e-4}"
  --min-lr "${MIN_LR:-2.0e-5}"
  --lr-decay-style "${LR_DECAY_STYLE}"
  --lr-decay-iters "${LR_DECAY_ITERS}"
  --lr-warmup-iters "${LR_WARMUP_ITERS}"
  --weight-decay "${WEIGHT_DECAY:-0.01}"
  --adam-beta1 0.9
  --adam-beta2 0.95
  --clip-grad 1.0
  --bf16
  --cross-entropy-loss-fusion
  --cross-entropy-fusion-impl native
  --manual-gc
  --manual-gc-interval 100
  --use-distributed-optimizer
  --overlap-grad-reduce
)
if [[ "${LR_DECAY_STYLE}" == "WSD" ]]; then
  TRAIN_ARGS+=(--lr-wsd-decay-iters "${LR_WSD_DECAY_ITERS}" --lr-wsd-decay-style "${LR_WSD_DECAY_STYLE}")
fi
# Megatron's NaN/Inf loss+grad check stays ON by default; opt out only explicitly.
if [[ "${DISABLE_NAN_CHECK:-0}" == "1" ]]; then
  TRAIN_ARGS+=(--no-check-for-nan-in-loss-and-grad)
fi

if [[ "${DATASET_PRESET}" == "blend" ]]; then
  DATA_ARGS=(
    --diffar-data-format packed_memmap
    --diffar-data-path "${ONPOLICY_U32_BIN}"
    --diffar-extra-memmap-path "${FINEWEB_U32_BIN}"
    --diffar-extra-memmap-weight "${EXTRA_MEMMAP_WEIGHT}"
    --diffar-memmap-dtype uint32
  )
elif [[ "${DATASET_PRESET}" == "onpolicy_only" ]]; then
  DATA_ARGS=(
    --diffar-data-format packed_memmap
    --diffar-data-path "${ONPOLICY_U32_BIN}"
    --diffar-memmap-dtype uint32
  )
elif [[ "${DATASET_PRESET}" == "fineweb_100b" ]]; then
  DATA_ARGS=(
    --diffar-data-format packed_memmap
    --diffar-data-path "${FINEWEB_100B_U32_BIN}"
    --diffar-memmap-dtype uint32
  )
elif [[ "${DATASET_PRESET}" == "fineweb_only" ]]; then
  DATA_ARGS=(
    --diffar-data-format packed_memmap
    --diffar-data-path "${FINEWEB_U32_BIN}"
    --diffar-memmap-dtype uint32
  )
elif [[ "${DATASET_PRESET}" == "offpolicy_mix" ]]; then
  DATA_ARGS=(
    --diffar-data-format packed_memmap
    --diffar-data-path "${FINEWEB_U32_BIN}"
    --diffar-extra-memmap-path "${C4_U32_BIN}"
    --diffar-extra-memmap-weight "${OFFPOLICY_C4_WEIGHT}"
    --diffar-memmap-dtype uint32
  )
else
  echo "Unsupported DATASET_PRESET=${DATASET_PRESET} (expected fineweb_100b|fineweb_only|offpolicy_mix|blend|onpolicy_only)" >&2
  exit 1
fi

DATA_ARGS+=(
  --tokenizer-type HuggingFaceTokenizer
  --tokenizer-model "${TOKENIZER_MODEL}"
  --trust-remote-code
  --no-create-attention-mask-in-dataloader
  --dataloader-type cyclic
  --num-workers "${NUM_WORKERS:-2}"
)

OUTPUT_ARGS=(
  --log-interval "${LOG_INTERVAL:-10}"
  --eval-interval "${EVAL_INTERVAL:-1000}"
  --eval-iters "${EVAL_ITERS:-10}"
  --save-interval "${SAVE_INTERVAL:-10000}"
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
    LATEST_ITER=$(tr -d "[:space:]" < "${CHECKPOINT_PATH}/latest_checkpointed_iteration.txt")
    if [[ -n "${LATEST_ITER}" ]]; then
      OUTPUT_ARGS+=(--load "${CHECKPOINT_PATH}")
      RESUME_STATUS="auto-resume(iter_${LATEST_ITER})"
    fi
  fi
fi

# Optional WSD branch-anneal: start a NEW run (fresh CHECKPOINT_PATH) from another run's checkpoint,
# e.g. LOAD_CHECKPOINT_PATH=<100b_run>/checkpoints CKPT_STEP=80000 OVERRIDE_OPT_PARAM_SCHEDULER=1,
# keeping iteration/consumed-samples and Adam moments (no --finetune). Only used while this run has no
# checkpoint of its own; afterwards AUTO_RESUME above resumes the branch in place. No-op when unset.
LOAD_CHECKPOINT_PATH="${LOAD_CHECKPOINT_PATH:-}"
if [[ -n "${LOAD_CHECKPOINT_PATH}" && ! -f "${CHECKPOINT_PATH}/latest_checkpointed_iteration.txt" ]]; then
  OUTPUT_ARGS+=(--load "${LOAD_CHECKPOINT_PATH}")
  if [[ -n "${CKPT_STEP:-}" ]]; then
    OUTPUT_ARGS+=(--ckpt-step "${CKPT_STEP}")
  fi
  if [[ "${OVERRIDE_OPT_PARAM_SCHEDULER:-0}" == "1" ]]; then
    OUTPUT_ARGS+=(--override-opt_param-scheduler)
  fi
  RESUME_STATUS="branch(${LOAD_CHECKPOINT_PATH}@${CKPT_STEP:-latest})"
fi

if [[ "${DIFFAR_LAUNCHER_DRY_RUN:-0}" == "1" ]]; then
  echo "=== DRY RUN (${RUN_TAG}, preset=${DATASET_PRESET}, nnodes=${NNODES}, gpus_per_node=${GPUS_PER_NODE}, train_iters=${TRAIN_ITERS}, warmup_iters=${LR_WARMUP_ITERS}, lr_decay_style=${LR_DECAY_STYLE}, wsd_decay_iters=${LR_WSD_DECAY_ITERS:-n/a}, node_rank=${NODE_RANK}, output_root=${OUTPUT_ROOT}) ==="
  printf "%s
" "${MODEL_ARGS[@]}" "${TRAIN_ARGS[@]}" "${DATA_ARGS[@]}" "${OUTPUT_ARGS[@]}"
  exit 0
fi

mkdir -p "${CHECKPOINT_PATH}" "${TENSORBOARD_DIR}" "${DATA_CACHE_PATH}" "${LOG_DIR}"

{
  echo "Launching DiffAR v1.2 Qwen3-4B e${DIFFAR_ENCODER_LAYERS}d${DIFFAR_DECODER_LAYERS} (${RUN_TAG}) [${RESUME_STATUS}]"
  echo "Preset=${DATASET_PRESET} BlockSize=${DIFFAR_BLOCK_SIZE} Rank=${LORA_RANK} Alpha=${LORA_ALPHA}"
  echo "Tokens=${TRAIN_TOKENS} (${TRAIN_ITERS} iters, warmup=${LR_WARMUP_ITERS}, gbs=${GLOBAL_BATCH_SIZE}, mbs=${MICRO_BATCH_SIZE})"
  echo "LR schedule=${LR_DECAY_STYLE} (wsd_decay_iters=${LR_WSD_DECAY_ITERS:-n/a}, wsd_style=${LR_WSD_DECAY_STYLE}) NaN-check=$([[ "${DISABLE_NAN_CHECK:-0}" == "1" ]] && echo off || echo on)"
  echo "Corruption=${DIFFAR_CORRUPTION_MODE} KL=${DISTILL_KL_WEIGHT} TV=${DISTILL_TV_WEIGHT}"
  echo "Output=${OUTPUT_ROOT}"
  printf "%q " "${TORCH_LAUNCH[@]}" "${DISTRIBUTED_ARGS[@]}" "${PROJECT_ROOT}/megatron_diffar/pretrain_diffar.py"     "${MODEL_ARGS[@]}" "${TRAIN_ARGS[@]}" "${DATA_ARGS[@]}" "${OUTPUT_ARGS[@]}" --distributed-backend nccl
  echo
} | tee -a "${LOG_FILE}"

"${TORCH_LAUNCH[@]}" "${DISTRIBUTED_ARGS[@]}"   "${PROJECT_ROOT}/megatron_diffar/pretrain_diffar.py"   "${MODEL_ARGS[@]}"   "${TRAIN_ARGS[@]}"   "${DATA_ARGS[@]}"   "${OUTPUT_ARGS[@]}"   --distributed-backend nccl 2>&1 | tee -a "${LOG_FILE}"
