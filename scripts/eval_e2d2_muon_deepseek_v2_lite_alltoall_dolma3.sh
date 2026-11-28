#!/usr/bin/env bash
set -euo pipefail

# -----------------------------------------------------------------------------
# lm-eval harness for E2D2 checkpoints produced by:
#   scripts/train_e2d2_muon_deepseek_v2_lite_alltoall_dolma3_multinode.sh
#
# This mirrors the AR Dolma3 lm-eval launcher while using the local E2D2
# lm-eval bridge. Defaults match the E2D2 DeepSeek-V3-style Dolma3 training
# script: DeepSeek tokenizer, MLA, DeepSeek-style MoE, block size 64, and the
# 13/14 encoder/decoder layer split.
# -----------------------------------------------------------------------------

PROJECT_ROOT="${PROJECT_ROOT:-}"
: "${PROJECT_ROOT:?Set PROJECT_ROOT to the DiffAR repository checkout (see README Path mapping)}"
VENV_PATH="${VENV_PATH:-${VENV_ROOT:-}}"
: "${VENV_PATH:?Set VENV_PATH to the Python virtual environment (see README Path mapping)}"
MEGATRON_ROOT="${MEGATRON_ROOT:-${MEGATRON_PATH:-${PROJECT_ROOT}/third_party/Megatron-LM}}"
: "${MEGATRON_ROOT:?Set MEGATRON_ROOT to the Megatron-LM checkout (see README Path mapping)}"
EMERGING_OPTIMIZERS_ROOT="${EMERGING_OPTIMIZERS_ROOT:-${PROJECT_ROOT}/third_party/Emerging-Optimizers}"

if [[ ! -d "${VENV_PATH}" ]]; then
  echo "Virtual environment not found at ${VENV_PATH}" >&2
  exit 1
fi

if [[ ! -f "${PROJECT_ROOT}/scripts/lm_eval_megatron.py" ]]; then
  echo "Cannot find lm_eval_megatron.py under ${PROJECT_ROOT}" >&2
  exit 1
fi

if [[ ! -f "${MEGATRON_ROOT}/pretrain_gpt.py" ]]; then
  echo "Cannot find pretrain_gpt.py under ${MEGATRON_ROOT}" >&2
  exit 1
fi

source "${VENV_PATH}/bin/activate"
PYTHON="${PYTHON:-${VENV_PATH}/bin/python}"
TORCHRUN="${TORCHRUN:-${VENV_PATH}/bin/torchrun}"
if [[ -x "${TORCHRUN}" ]]; then
  TORCH_LAUNCH=("${TORCHRUN}")
else
  TORCH_LAUNCH=("${PYTHON}" -m torch.distributed.run)
fi

export PYTHONPATH="${PROJECT_ROOT}:${MEGATRON_ROOT}:${PYTHONPATH:-}"
if [[ -d "${EMERGING_OPTIMIZERS_ROOT}" ]]; then
  export PYTHONPATH="${EMERGING_OPTIMIZERS_ROOT}:${PYTHONPATH}"
fi

export TORCH_NCCL_AVOID_RECORD_STREAMS="${TORCH_NCCL_AVOID_RECORD_STREAMS:-1}"
export NVTE_ALLOW_NONDETERMINISTIC_ALGO="${NVTE_ALLOW_NONDETERMINISTIC_ALGO:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export NCCL_NVLS_ENABLE="${NCCL_NVLS_ENABLE:-0}"
export PYTHONWARNINGS="${PYTHONWARNINGS:-ignore}"
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-1}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-eth0}"

HF_HOME="${HF_HOME:-${HF_HUB_CACHE:+$(dirname "${HF_HUB_CACHE}")}}"
: "${HF_HOME:?Set HF_HOME to the Hugging Face cache (see README Path mapping)}"
export HF_HOME
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
mkdir -p "${HF_HUB_CACHE}" "${HF_DATASETS_CACHE}"

LM_EVAL_PREFETCH_DATASETS="${LM_EVAL_PREFETCH_DATASETS:-0}"
if [[ "${LM_EVAL_PREFETCH_DATASETS}" == "1" ]]; then
  echo "Prefetching common lm-eval datasets into ${HF_DATASETS_CACHE}"
  HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 TRANSFORMERS_OFFLINE=0 "${PYTHON}" - <<'PY'
from datasets import load_dataset

dataset_specs = [
    ("EleutherAI/hellaswag", None),
    ("ybisk/piqa", None),
    ("allenai/winogrande", "winogrande_xl"),
    ("allenai/ai2_arc", "ARC-Easy"),
    ("allenai/ai2_arc", "ARC-Challenge"),
    ("openbookqa", "main"),
    ("cais/mmlu", "all"),
]

for dataset_path, dataset_name in dataset_specs:
    pretty_name = dataset_name if dataset_name is not None else "default"
    print(f"Downloading {dataset_path} [{pretty_name}]")
    load_dataset(dataset_path, dataset_name, download_mode="reuse_cache_if_exists")
PY
fi

LM_EVAL_HF_OFFLINE="${LM_EVAL_HF_OFFLINE:-${HF_OFFLINE:-1}}"
if [[ "${LM_EVAL_HF_OFFLINE}" == "1" ]]; then
  export HF_HUB_OFFLINE=1
  export HF_DATASETS_OFFLINE=1
  export TRANSFORMERS_OFFLINE=1
fi
export HF_ALLOW_CODE_EVAL=1
export LM_EVAL_CONFIRM_RUN_UNSAFE_CODE="${LM_EVAL_CONFIRM_RUN_UNSAFE_CODE:-1}"

bool_env_enabled() {
  case "${1:-0}" in
    1|true|TRUE|yes|YES|on|ON) return 0 ;;
    *) return 1 ;;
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

trim_spaces() {
  local value="$1"
  value="${value//$'\r'/}"
  value="${value#"${value%%[![:space:]]*}"}"
  value="${value%"${value##*[![:space:]]}"}"
  printf '%s' "${value}"
}

OUTPUT_ROOT="${OUTPUT_ROOT:-${MODEL_DIR:-${PROJECT_ROOT}/out/e2d2_deepseek_v2_lite_alltoall_dolma3}}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-${CHECKPOINT_ROOT:-${OUTPUT_ROOT}/checkpoints}}"
CHECKPOINT_PATH="${CHECKPOINT_PATH%\}}"
if [[ ! -d "${CHECKPOINT_PATH}" ]]; then
  echo "Checkpoint root not found: ${CHECKPOINT_PATH}" >&2
  exit 1
fi

CHECKPOINT_ITER="${CHECKPOINT_ITER:-${CKPT_STEP:-}}"
if [[ -z "${CHECKPOINT_ITER}" ]]; then
  TRACKER_FILE="${CHECKPOINT_PATH}/latest_checkpointed_iteration.txt"
  if [[ ! -f "${TRACKER_FILE}" ]]; then
    echo "Missing checkpoint tracker file: ${TRACKER_FILE}" >&2
    exit 1
  fi
  CHECKPOINT_ITER="$(<"${TRACKER_FILE}")"
fi
CHECKPOINT_ITER="$(trim_spaces "${CHECKPOINT_ITER}")"
CHECKPOINT_ITER="${CHECKPOINT_ITER%\}}"
printf -v CHECKPOINT_ITER_DIR "iter_%07d" "${CHECKPOINT_ITER}"
if [[ ! -d "${CHECKPOINT_PATH}/${CHECKPOINT_ITER_DIR}" ]]; then
  echo "Missing requested checkpoint: ${CHECKPOINT_PATH}/${CHECKPOINT_ITER_DIR}" >&2
  exit 1
fi
COMMON_PT="${CHECKPOINT_PATH}/${CHECKPOINT_ITER_DIR}/common.pt"
DIFFAR_META="${CHECKPOINT_PATH}/${CHECKPOINT_ITER_DIR}/diffar_metadata.json"
if [[ ! -f "${COMMON_PT}" && ! -f "${DIFFAR_META}" ]]; then
  echo "Missing checkpoint common metadata (${COMMON_PT} or ${DIFFAR_META})" >&2
  exit 1
fi
EVAL_ITER="${CHECKPOINT_ITER}"

readarray -t CKPT_ENV < <("${PYTHON}" - <<'PY' "${COMMON_PT}"
import sys
import torch

import json, types
from pathlib import Path
path = Path(sys.argv[1])
if path.exists():
    obj = torch.load(str(path), map_location="cpu", weights_only=False)
    args = obj.get("args")
else:
    # safetensors export: the args namespace is in the sidecar next to the shards
    meta = json.loads((path.parent / "diffar_metadata.json").read_text())
    args = types.SimpleNamespace(**meta.get("args", {}))
if args is None:
    raise SystemExit(0)

def emit(name, attr, default=None):
    value = getattr(args, attr, default)
    if value is None:
        return
    if isinstance(value, bool):
        value = int(value)
    elif isinstance(value, (list, tuple)):
        value = "[" + ",".join(str(item) for item in value) + "]"
    print(f"{name}={value}")

emit("CKPT_TP_SIZE", "tensor_model_parallel_size", 1)
emit("CKPT_PP_SIZE", "pipeline_model_parallel_size", 1)
emit("CKPT_CP_SIZE", "context_parallel_size", 1)
emit("CKPT_EP_SIZE", "expert_model_parallel_size", 1)
emit("CKPT_ETP_SIZE", "expert_tensor_parallel_size", 1)
emit("CKPT_E2_LAYERS", "encoder_num_layers", 13)
emit("CKPT_D2_LAYERS", "decoder_num_layers", 14)
emit("CKPT_HIDDEN_SIZE", "hidden_size", 2048)
emit("CKPT_FFN_HIDDEN_SIZE", "ffn_hidden_size", 11264)
emit("CKPT_NUM_ATTENTION_HEADS", "num_attention_heads", 16)
emit("CKPT_KV_CHANNELS", "kv_channels", 128)
emit("CKPT_SEQ_LEN", "seq_length", 4096)
emit("CKPT_MAX_POSITION_EMBEDDINGS", "max_position_embeddings", 4096)
emit("CKPT_MAKE_VOCAB_DIVISIBLE_BY", "make_vocab_size_divisible_by", 128)
emit("CKPT_VOCAB_SIZE", "vocab_size", None)
emit("CKPT_PADDED_VOCAB_SIZE", "padded_vocab_size", None)
emit("CKPT_MASK_TOKEN_ID", "e2d2_mask_token_id", None)
emit("CKPT_E2D2_DIFF_BLOCK_SIZE", "e2d2_diff_block_size", 64)
emit("CKPT_E2D2_CORRUPTION_MODE", "e2d2_corruption_mode", "random_mask")
emit("CKPT_E2D2_HYBRID_RANDOM_MASK_PROB", "e2d2_hybrid_random_mask_prob", 0.5)
emit("CKPT_E2D2_ATTENTION_BACKEND", "e2d2_attention_backend", "flex")
emit("CKPT_E2D2_DECODER_CONDITIONING", "e2d2_decoder_conditioning", "teacher_forcing")
emit("CKPT_E2D2_CLEAN_COMPRESSION", "e2d2_clean_compression", "none")
emit("CKPT_E2D2_CLEAN_COMPRESSION_RATE", "e2d2_clean_compression_rate", 1)
emit("CKPT_E2D2_CLEAN_QFORMER_NUM_LAYERS", "e2d2_clean_qformer_num_layers", 1)
emit("CKPT_E2D2_CORRECTOR_ATTENTION", "e2d2_corrector_attention", "bidirectional")
emit("CKPT_E2D2_CORRECTOR_PREFIX_SOURCE", "e2d2_corrector_prefix_source", "y_pred")
emit("CKPT_E2D2_SELF_CORRECTION_LOSS_WEIGHT", "e2d2_self_correction_loss_weight", 0.0)
emit("CKPT_E2D2_SELF_CORRECTION_WEIGHT_MODE", "e2d2_self_correction_weight_mode", "mask_probability")
emit("CKPT_MLA_QK_LAYERNORM", "qk_layernorm", 0)
emit("CKPT_MLA_KV_LORA_RANK", "kv_lora_rank", 512)
emit("CKPT_MLA_QK_HEAD_DIM", "qk_head_dim", 128)
emit("CKPT_MLA_QK_POS_EMB_HEAD_DIM", "qk_pos_emb_head_dim", 64)
emit("CKPT_MLA_V_HEAD_DIM", "v_head_dim", 128)
emit("CKPT_MLA_ROTARY_SCALING_FACTOR", "rotary_scaling_factor", 40)
emit("CKPT_MLA_MSCALE", "mscale", 1.0)
emit("CKPT_MLA_MSCALE_ALL_DIM", "mscale_all_dim", 1.0)
emit("CKPT_MOE_NUM_EXPERTS", "num_experts", 64)
emit("CKPT_MOE_LAYER_FREQ", "moe_layer_freq", "([0]+[1]*26)")
emit("CKPT_MOE_FFN_HIDDEN_SIZE", "moe_ffn_hidden_size", 1408)
emit("CKPT_MOE_SHARED_EXPERT_INTERMEDIATE_SIZE", "moe_shared_expert_intermediate_size", 2816)
emit("CKPT_MOE_ROUTER_LOAD_BALANCING_TYPE", "moe_router_load_balancing_type", "seq_aux_loss")
emit("CKPT_MOE_ROUTER_TOPK", "moe_router_topk", 6)
emit("CKPT_MOE_ROUTER_TOPK_SCALING_FACTOR", "moe_router_topk_scaling_factor", 2.446)
emit("CKPT_MOE_ROUTER_SCORE_FUNCTION", "moe_router_score_function", "sigmoid")
emit("CKPT_MOE_ROUTER_ENABLE_EXPERT_BIAS", "moe_router_enable_expert_bias", 1)
emit("CKPT_MOE_ROUTER_BIAS_UPDATE_RATE", "moe_router_bias_update_rate", 1e-3)
emit("CKPT_MOE_ROUTER_DTYPE", "moe_router_dtype", "fp32")
emit("CKPT_MOE_GROUPED_GEMM", "moe_grouped_gemm", 1)
emit("CKPT_MOE_ROUTER_FUSION", "moe_router_fusion", 1)
emit("CKPT_MOE_AUX_LOSS_COEFF", "moe_aux_loss_coeff", 1e-3)
emit("CKPT_MOE_TOKEN_DISPATCHER_TYPE", "moe_token_dispatcher_type", "alltoall")
emit("CKPT_MOE_PERMUTE_FUSION", "moe_permute_fusion", 1)
PY
)

for item in "${CKPT_ENV[@]}"; do
  case "${item}" in
    CKPT_TP_SIZE=*) CKPT_TP_SIZE="${item#*=}" ;;
    CKPT_PP_SIZE=*) CKPT_PP_SIZE="${item#*=}" ;;
    CKPT_CP_SIZE=*) CKPT_CP_SIZE="${item#*=}" ;;
    CKPT_EP_SIZE=*) CKPT_EP_SIZE="${item#*=}" ;;
    CKPT_ETP_SIZE=*) CKPT_ETP_SIZE="${item#*=}" ;;
    CKPT_E2_LAYERS=*) CKPT_E2_LAYERS="${item#*=}" ;;
    CKPT_D2_LAYERS=*) CKPT_D2_LAYERS="${item#*=}" ;;
    CKPT_HIDDEN_SIZE=*) CKPT_HIDDEN_SIZE="${item#*=}" ;;
    CKPT_FFN_HIDDEN_SIZE=*) CKPT_FFN_HIDDEN_SIZE="${item#*=}" ;;
    CKPT_NUM_ATTENTION_HEADS=*) CKPT_NUM_ATTENTION_HEADS="${item#*=}" ;;
    CKPT_KV_CHANNELS=*) CKPT_KV_CHANNELS="${item#*=}" ;;
    CKPT_SEQ_LEN=*) CKPT_SEQ_LEN="${item#*=}" ;;
    CKPT_MAX_POSITION_EMBEDDINGS=*) CKPT_MAX_POSITION_EMBEDDINGS="${item#*=}" ;;
    CKPT_MAKE_VOCAB_DIVISIBLE_BY=*) CKPT_MAKE_VOCAB_DIVISIBLE_BY="${item#*=}" ;;
    CKPT_VOCAB_SIZE=*) CKPT_VOCAB_SIZE="${item#*=}" ;;
    CKPT_PADDED_VOCAB_SIZE=*) CKPT_PADDED_VOCAB_SIZE="${item#*=}" ;;
    CKPT_MASK_TOKEN_ID=*) CKPT_MASK_TOKEN_ID="${item#*=}" ;;
    CKPT_E2D2_DIFF_BLOCK_SIZE=*) CKPT_E2D2_DIFF_BLOCK_SIZE="${item#*=}" ;;
    CKPT_E2D2_CORRUPTION_MODE=*) CKPT_E2D2_CORRUPTION_MODE="${item#*=}" ;;
    CKPT_E2D2_HYBRID_RANDOM_MASK_PROB=*) CKPT_E2D2_HYBRID_RANDOM_MASK_PROB="${item#*=}" ;;
    CKPT_E2D2_ATTENTION_BACKEND=*) CKPT_E2D2_ATTENTION_BACKEND="${item#*=}" ;;
    CKPT_E2D2_DECODER_CONDITIONING=*) CKPT_E2D2_DECODER_CONDITIONING="${item#*=}" ;;
    CKPT_E2D2_CLEAN_COMPRESSION=*) CKPT_E2D2_CLEAN_COMPRESSION="${item#*=}" ;;
    CKPT_E2D2_CLEAN_COMPRESSION_RATE=*) CKPT_E2D2_CLEAN_COMPRESSION_RATE="${item#*=}" ;;
    CKPT_E2D2_CLEAN_QFORMER_NUM_LAYERS=*) CKPT_E2D2_CLEAN_QFORMER_NUM_LAYERS="${item#*=}" ;;
    CKPT_E2D2_CORRECTOR_ATTENTION=*) CKPT_E2D2_CORRECTOR_ATTENTION="${item#*=}" ;;
    CKPT_E2D2_CORRECTOR_PREFIX_SOURCE=*) CKPT_E2D2_CORRECTOR_PREFIX_SOURCE="${item#*=}" ;;
    CKPT_E2D2_SELF_CORRECTION_LOSS_WEIGHT=*) CKPT_E2D2_SELF_CORRECTION_LOSS_WEIGHT="${item#*=}" ;;
    CKPT_E2D2_SELF_CORRECTION_WEIGHT_MODE=*) CKPT_E2D2_SELF_CORRECTION_WEIGHT_MODE="${item#*=}" ;;
    CKPT_MLA_QK_LAYERNORM=*) CKPT_MLA_QK_LAYERNORM="${item#*=}" ;;
    CKPT_MLA_KV_LORA_RANK=*) CKPT_MLA_KV_LORA_RANK="${item#*=}" ;;
    CKPT_MLA_QK_HEAD_DIM=*) CKPT_MLA_QK_HEAD_DIM="${item#*=}" ;;
    CKPT_MLA_QK_POS_EMB_HEAD_DIM=*) CKPT_MLA_QK_POS_EMB_HEAD_DIM="${item#*=}" ;;
    CKPT_MLA_V_HEAD_DIM=*) CKPT_MLA_V_HEAD_DIM="${item#*=}" ;;
    CKPT_MLA_ROTARY_SCALING_FACTOR=*) CKPT_MLA_ROTARY_SCALING_FACTOR="${item#*=}" ;;
    CKPT_MLA_MSCALE=*) CKPT_MLA_MSCALE="${item#*=}" ;;
    CKPT_MLA_MSCALE_ALL_DIM=*) CKPT_MLA_MSCALE_ALL_DIM="${item#*=}" ;;
    CKPT_MOE_NUM_EXPERTS=*) CKPT_MOE_NUM_EXPERTS="${item#*=}" ;;
    CKPT_MOE_LAYER_FREQ=*) CKPT_MOE_LAYER_FREQ="${item#*=}" ;;
    CKPT_MOE_FFN_HIDDEN_SIZE=*) CKPT_MOE_FFN_HIDDEN_SIZE="${item#*=}" ;;
    CKPT_MOE_SHARED_EXPERT_INTERMEDIATE_SIZE=*) CKPT_MOE_SHARED_EXPERT_INTERMEDIATE_SIZE="${item#*=}" ;;
    CKPT_MOE_ROUTER_LOAD_BALANCING_TYPE=*) CKPT_MOE_ROUTER_LOAD_BALANCING_TYPE="${item#*=}" ;;
    CKPT_MOE_ROUTER_TOPK=*) CKPT_MOE_ROUTER_TOPK="${item#*=}" ;;
    CKPT_MOE_ROUTER_TOPK_SCALING_FACTOR=*) CKPT_MOE_ROUTER_TOPK_SCALING_FACTOR="${item#*=}" ;;
    CKPT_MOE_ROUTER_SCORE_FUNCTION=*) CKPT_MOE_ROUTER_SCORE_FUNCTION="${item#*=}" ;;
    CKPT_MOE_ROUTER_ENABLE_EXPERT_BIAS=*) CKPT_MOE_ROUTER_ENABLE_EXPERT_BIAS="${item#*=}" ;;
    CKPT_MOE_ROUTER_BIAS_UPDATE_RATE=*) CKPT_MOE_ROUTER_BIAS_UPDATE_RATE="${item#*=}" ;;
    CKPT_MOE_ROUTER_DTYPE=*) CKPT_MOE_ROUTER_DTYPE="${item#*=}" ;;
    CKPT_MOE_GROUPED_GEMM=*) CKPT_MOE_GROUPED_GEMM="${item#*=}" ;;
    CKPT_MOE_ROUTER_FUSION=*) CKPT_MOE_ROUTER_FUSION="${item#*=}" ;;
    CKPT_MOE_AUX_LOSS_COEFF=*) CKPT_MOE_AUX_LOSS_COEFF="${item#*=}" ;;
    CKPT_MOE_TOKEN_DISPATCHER_TYPE=*) CKPT_MOE_TOKEN_DISPATCHER_TYPE="${item#*=}" ;;
    CKPT_MOE_PERMUTE_FUSION=*) CKPT_MOE_PERMUTE_FUSION="${item#*=}" ;;
  esac
done

DEEPSEEK_HF_CACHE="${DEEPSEEK_HF_CACHE:-${HF_HUB_CACHE}}"
LOCAL_DEEPSEEK_TOKENIZER_SNAPSHOT="${LOCAL_DEEPSEEK_TOKENIZER_SNAPSHOT:-${DEEPSEEK_HF_CACHE}/models--deepseek-ai--DeepSeek-V3/snapshots/e815299b0bcbac849fa540c768ef21845365c9eb}"
if [[ -z "${TOKENIZER_MODEL:-}" ]]; then
  if [[ -d "${LOCAL_DEEPSEEK_TOKENIZER_SNAPSHOT}" ]]; then
    TOKENIZER_MODEL="${LOCAL_DEEPSEEK_TOKENIZER_SNAPSHOT}"
  else
    TOKENIZER_MODEL="deepseek-ai/DeepSeek-V3"
  fi
fi

if [[ -z "${VOCAB_SIZE:-}" || -z "${MASK_TOKEN_ID:-}" ]]; then
  if [[ -n "${CKPT_VOCAB_SIZE:-}" && -n "${CKPT_MASK_TOKEN_ID:-}" ]]; then
    VOCAB_SIZE="${VOCAB_SIZE:-${CKPT_VOCAB_SIZE}}"
    MASK_TOKEN_ID="${MASK_TOKEN_ID:-${CKPT_MASK_TOKEN_ID}}"
    TOKENIZER_BASE_VOCAB_SIZE="${TOKENIZER_BASE_VOCAB_SIZE:-unknown}"
  else
    mapfile -t TOKENIZER_META < <("${PYTHON}" - <<'PY' "${TOKENIZER_MODEL}"
import sys
from transformers import AutoTokenizer

tokenizer_model = sys.argv[1]
tok = AutoTokenizer.from_pretrained(tokenizer_model, trust_remote_code=True)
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
  fi
else
  TOKENIZER_BASE_VOCAB_SIZE="${TOKENIZER_BASE_VOCAB_SIZE:-unknown}"
fi

MAKE_VOCAB_DIVISIBLE_BY="${MAKE_VOCAB_DIVISIBLE_BY:-${CKPT_MAKE_VOCAB_DIVISIBLE_BY:-128}}"
PADDED_VOCAB_SIZE="${PADDED_VOCAB_SIZE:-${CKPT_PADDED_VOCAB_SIZE:-}}"
if [[ -z "${PADDED_VOCAB_SIZE}" ]]; then
  PADDED_VOCAB_SIZE=$(( ((VOCAB_SIZE + MAKE_VOCAB_DIVISIBLE_BY - 1) / MAKE_VOCAB_DIVISIBLE_BY) * MAKE_VOCAB_DIVISIBLE_BY ))
fi

TASKS="${TASKS:-hellaswag,piqa,winogrande,arc_easy,openbookqa,arc_challenge,mmlu}"
# Generation tasks are supported through generate_until, but they are slower:
#   TASKS=gsm8k,mbpp LM_EVAL_REQUEST_TYPE=generate bash ...
IFS=',' read -r -a TASK_LIST <<< "${TASKS}"
declare -A GENERATION_HEAVY_TASKS=(
  [gsm8k]=1
  [humaneval]=1
  [mbpp]=1
  [triviaqa]=1
)
GENERATION_ONLY_TASKSET=1
for raw_task in "${TASK_LIST[@]}"; do
  task="${raw_task#"${raw_task%%[![:space:]]*}"}"
  task="${task%"${task##*[![:space:]]}"}"
  [[ -z "${task}" ]] && continue
  if [[ -z "${GENERATION_HEAVY_TASKS[$task]+x}" ]]; then
    GENERATION_ONLY_TASKSET=0
    break
  fi
done

NUM_FEWSHOT="${NUM_FEWSHOT:-0}"
LM_EVAL_BATCH_SIZE="${LM_EVAL_BATCH_SIZE:-16}"
LM_EVAL_LIMIT="${LM_EVAL_LIMIT:-${LIMIT:-none}}"
LM_EVAL_CACHE_REQUESTS="${LM_EVAL_CACHE_REQUESTS:-false}"
LM_EVAL_BOOTSTRAP_ITERS="${LM_EVAL_BOOTSTRAP_ITERS:-${BOOTSTRAP_ITERS:-0}}"
LM_EVAL_LOG_SAMPLES="${LM_EVAL_LOG_SAMPLES:-false}"
LM_EVAL_KEEP_LEADING_BOS="${LM_EVAL_KEEP_LEADING_BOS:-false}"
if [[ -z "${LM_EVAL_REQUEST_TYPE:-}" ]]; then
  if [[ "${GENERATION_ONLY_TASKSET}" == "1" ]]; then
    LM_EVAL_REQUEST_TYPE="generate"
  else
    LM_EVAL_REQUEST_TYPE="loglikelihood"
  fi
fi
LM_EVAL_GEN_MAX_TOKENS="${LM_EVAL_GEN_MAX_TOKENS:-512}"
LM_EVAL_CAP_TASK_GEN_MAX_TOKENS="${LM_EVAL_CAP_TASK_GEN_MAX_TOKENS:-0}"
SAMPLE_TEMPERATURE="${SAMPLE_TEMPERATURE:-0.0}"
SAMPLE_TOP_K="${SAMPLE_TOP_K:-0}"
SAMPLE_TOP_P="${SAMPLE_TOP_P:-1.0}"
SAMPLE_VALID_VOCAB_SIZE="${SAMPLE_VALID_VOCAB_SIZE:-${MASK_TOKEN_ID}}"
SAMPLE_USE_KV_CACHE="${SAMPLE_USE_KV_CACHE:-0}"
SAMPLE_USE_ENCODER_KV_CACHE="${SAMPLE_USE_ENCODER_KV_CACHE:-0}"

TP_SIZE="${TP_SIZE:-${TENSOR_MODEL_PARALLEL_SIZE:-${CKPT_TP_SIZE:-1}}}"
PP_SIZE="${PP_SIZE:-${PIPELINE_MODEL_PARALLEL_SIZE:-${CKPT_PP_SIZE:-1}}}"
CP_SIZE="${CP_SIZE:-${CONTEXT_PARALLEL_SIZE:-${CKPT_CP_SIZE:-1}}}"
# Match the AR eval launcher default: reshard MoE checkpoints to EP=1 unless overridden.
EP_SIZE="${EP_SIZE:-${EXPERT_MODEL_PARALLEL_SIZE:-1}}"
ETP_SIZE="${ETP_SIZE:-${EXPERT_TENSOR_PARALLEL_SIZE:-${CKPT_ETP_SIZE:-1}}}"
DP_SIZE="${DP_SIZE:-${EVAL_DP_SIZE:-8}}"

NODE_RANK="${NODE_RANK:-0}"
MASTER_ADDR="${MASTER_ADDR:-}"
MASTER_PORT="${MASTER_PORT:-6023}"
DEFAULT_GPUS_PER_NODE=$(( TP_SIZE * PP_SIZE * CP_SIZE * EP_SIZE * DP_SIZE ))
HOST_GPU_NUM="${HOST_GPU_NUM:-${GPUS_PER_NODE:-${DEFAULT_GPUS_PER_NODE}}}"
HOST_NUM="${HOST_NUM:-${NNODES:-${NUM_NODES:-1}}}"
GPUS_PER_NODE="${HOST_GPU_NUM}"
NNODES="${HOST_NUM}"
WORLD_SIZE=$(( GPUS_PER_NODE * NNODES ))
EXPECTED_WORLD_SIZE=$(( TP_SIZE * PP_SIZE * CP_SIZE * EP_SIZE * DP_SIZE ))
if [[ "${WORLD_SIZE}" -ne "${EXPECTED_WORLD_SIZE}" ]]; then
  echo "Set HOST_GPU_NUM*HOST_NUM == TP_SIZE*PP_SIZE*CP_SIZE*EP_SIZE*DP_SIZE for lm-eval." >&2
  echo "Got WORLD_SIZE=${WORLD_SIZE}, TP_SIZE=${TP_SIZE}, PP_SIZE=${PP_SIZE}, CP_SIZE=${CP_SIZE}, EP_SIZE=${EP_SIZE}, DP_SIZE=${DP_SIZE}." >&2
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
  if ! [[ "${NODE_RANK}" =~ ^[0-9]+$ ]] || [[ "${NODE_RANK}" -ge "${NNODES}" ]]; then
    echo "Invalid NODE_RANK=${NODE_RANK}; expected integer in [0, $((NNODES - 1))]." >&2
    exit 1
  fi
else
  MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
fi

E2_LAYERS="${E2_LAYERS:-${CKPT_E2_LAYERS:-13}}"
D2_LAYERS="${D2_LAYERS:-${CKPT_D2_LAYERS:-14}}"
HIDDEN_SIZE="${HIDDEN_SIZE:-${CKPT_HIDDEN_SIZE:-2048}}"
FFN_HIDDEN_SIZE="${FFN_HIDDEN_SIZE:-${CKPT_FFN_HIDDEN_SIZE:-11264}}"
NUM_ATTENTION_HEADS="${NUM_ATTENTION_HEADS:-${CKPT_NUM_ATTENTION_HEADS:-16}}"
KV_CHANNELS="${KV_CHANNELS:-${CKPT_KV_CHANNELS:-128}}"
SEQ_LEN="${SEQ_LEN:-${CKPT_SEQ_LEN:-4096}}"
MAX_POSITION_EMBEDDINGS="${MAX_POSITION_EMBEDDINGS:-${CKPT_MAX_POSITION_EMBEDDINGS:-4096}}"
ROTARY_BASE="${ROTARY_BASE:-10000}"
ATTENTION_BACKEND="${ATTENTION_BACKEND:-auto}"

E2D2_ATTENTION_BACKEND="${E2D2_ATTENTION_BACKEND:-${CKPT_E2D2_ATTENTION_BACKEND:-flex}}"
if [[ "${E2D2_ATTENTION_BACKEND}" == "magi" ]]; then
  echo "This DeepSeek E2D2 eval script uses MLA; choose E2D2_ATTENTION_BACKEND=dense or flex, not magi." >&2
  exit 1
fi
E2D2_DIFF_BLOCK_SIZE="${E2D2_DIFF_BLOCK_SIZE:-${CKPT_E2D2_DIFF_BLOCK_SIZE:-64}}"
E2D2_CORRUPTION_MODE="${E2D2_CORRUPTION_MODE:-${CKPT_E2D2_CORRUPTION_MODE:-random_mask}}"
E2D2_HYBRID_RANDOM_MASK_PROB="${E2D2_HYBRID_RANDOM_MASK_PROB:-${CKPT_E2D2_HYBRID_RANDOM_MASK_PROB:-0.5}}"
E2D2_EVAL_CORRUPTION_MODE="${E2D2_EVAL_CORRUPTION_MODE:-coarse_to_fine}"
E2D2_LIKELIHOOD_STREAM="${E2D2_LIKELIHOOD_STREAM:-noisy}"
E2D2_EVAL_BLOCK_ALIGN_TOKENS="${E2D2_EVAL_BLOCK_ALIGN_TOKENS:-0}"
E2D2_EVAL_BLOCK_ALIGN_DATA_PATH="${E2D2_EVAL_BLOCK_ALIGN_DATA_PATH:-}"
E2D2_EVAL_BLOCK_ALIGN_SEED="${E2D2_EVAL_BLOCK_ALIGN_SEED:-1234}"
if [[ "${E2D2_EVAL_BLOCK_ALIGN_TOKENS}" != "0" && -z "${E2D2_EVAL_BLOCK_ALIGN_DATA_PATH}" ]]; then
  echo "Set E2D2_EVAL_BLOCK_ALIGN_DATA_PATH to a Dolma3 indexed dataset prefix when E2D2_EVAL_BLOCK_ALIGN_TOKENS is nonzero." >&2
  exit 1
fi
E2D2_COARSE_TO_FINE_STEP="${E2D2_COARSE_TO_FINE_STEP:-1}"
E2D2_MONTE_CARLO_SAMPLES="${E2D2_MONTE_CARLO_SAMPLES:-4}"
E2D2_MONTE_CARLO_SEED="${E2D2_MONTE_CARLO_SEED:-1234}"
E2D2_DECODER_CONDITIONING="${E2D2_DECODER_CONDITIONING:-${CKPT_E2D2_DECODER_CONDITIONING:-teacher_forcing}}"
E2D2_CLEAN_COMPRESSION="${E2D2_CLEAN_COMPRESSION:-${CKPT_E2D2_CLEAN_COMPRESSION:-none}}"
E2D2_CLEAN_COMPRESSION_RATE="${E2D2_CLEAN_COMPRESSION_RATE:-${CKPT_E2D2_CLEAN_COMPRESSION_RATE:-1}}"
E2D2_CLEAN_QFORMER_NUM_LAYERS="${E2D2_CLEAN_QFORMER_NUM_LAYERS:-${CKPT_E2D2_CLEAN_QFORMER_NUM_LAYERS:-1}}"
if [[ "${E2D2_LIKELIHOOD_STREAM}" != "noisy" && "${E2D2_LIKELIHOOD_STREAM}" != "clean" ]]; then
  echo "E2D2_LIKELIHOOD_STREAM must be 'noisy' or 'clean'." >&2
  exit 1
fi
if [[ "${E2D2_LIKELIHOOD_STREAM}" == "clean" && "${E2D2_DECODER_CONDITIONING}" != "ar_prefix_with_causal_clean_stream" ]]; then
  echo "E2D2_LIKELIHOOD_STREAM=clean requires E2D2_DECODER_CONDITIONING=ar_prefix_with_causal_clean_stream." >&2
  exit 1
fi
E2D2_ENCODER_REFRESH="${E2D2_ENCODER_REFRESH:-block}"
E2D2_CONFIDENCE_REFINEMENT_STEPS="${E2D2_CONFIDENCE_REFINEMENT_STEPS:-16}"
E2D2_CLEAN_QFORMER_USE_KV_CACHE="${E2D2_CLEAN_QFORMER_USE_KV_CACHE:-0}"
E2D2_CORRECTOR_STEPS="${E2D2_CORRECTOR_STEPS:-0}"
E2D2_CORRECTOR_ATTENTION="${E2D2_CORRECTOR_ATTENTION:-${CKPT_E2D2_CORRECTOR_ATTENTION:-bidirectional}}"
E2D2_CORRECTOR_PREFIX_SOURCE="${E2D2_CORRECTOR_PREFIX_SOURCE:-${CKPT_E2D2_CORRECTOR_PREFIX_SOURCE:-y_pred}}"
E2D2_CORRECTOR_UPDATE_MODE="${E2D2_CORRECTOR_UPDATE_MODE:-parallel}"
E2D2_SELF_CORRECTION_LOSS_WEIGHT="${E2D2_SELF_CORRECTION_LOSS_WEIGHT:-${CKPT_E2D2_SELF_CORRECTION_LOSS_WEIGHT:-0.0}}"
E2D2_SELF_CORRECTION_WEIGHT_MODE="${E2D2_SELF_CORRECTION_WEIGHT_MODE:-${CKPT_E2D2_SELF_CORRECTION_WEIGHT_MODE:-mask_probability}}"

MOE_NUM_EXPERTS="${MOE_NUM_EXPERTS:-${CKPT_MOE_NUM_EXPERTS:-64}}"
MOE_LAYER_FREQ="${MOE_LAYER_FREQ:-${CKPT_MOE_LAYER_FREQ:-([0]+[1]*26)}}"
MOE_FFN_HIDDEN_SIZE="${MOE_FFN_HIDDEN_SIZE:-${CKPT_MOE_FFN_HIDDEN_SIZE:-1408}}"
MOE_SHARED_EXPERT_INTERMEDIATE_SIZE="${MOE_SHARED_EXPERT_INTERMEDIATE_SIZE:-${CKPT_MOE_SHARED_EXPERT_INTERMEDIATE_SIZE:-2816}}"
MOE_ROUTER_LOAD_BALANCING_TYPE="${MOE_ROUTER_LOAD_BALANCING_TYPE:-${CKPT_MOE_ROUTER_LOAD_BALANCING_TYPE:-seq_aux_loss}}"
MOE_ROUTER_TOPK="${MOE_ROUTER_TOPK:-${CKPT_MOE_ROUTER_TOPK:-6}}"
MOE_ROUTER_TOPK_SCALING_FACTOR="${MOE_ROUTER_TOPK_SCALING_FACTOR:-${CKPT_MOE_ROUTER_TOPK_SCALING_FACTOR:-2.446}}"
MOE_ROUTER_SCORE_FUNCTION="${MOE_ROUTER_SCORE_FUNCTION:-${CKPT_MOE_ROUTER_SCORE_FUNCTION:-sigmoid}}"
MOE_ROUTER_ENABLE_EXPERT_BIAS="${MOE_ROUTER_ENABLE_EXPERT_BIAS:-${CKPT_MOE_ROUTER_ENABLE_EXPERT_BIAS:-1}}"
MOE_ROUTER_BIAS_UPDATE_RATE="${MOE_ROUTER_BIAS_UPDATE_RATE:-${CKPT_MOE_ROUTER_BIAS_UPDATE_RATE:-1e-3}}"
MOE_ROUTER_DTYPE="${MOE_ROUTER_DTYPE:-${CKPT_MOE_ROUTER_DTYPE:-fp32}}"
MOE_GROUPED_GEMM="${MOE_GROUPED_GEMM:-${CKPT_MOE_GROUPED_GEMM:-1}}"
MOE_ROUTER_FUSION="${MOE_ROUTER_FUSION:-${CKPT_MOE_ROUTER_FUSION:-1}}"
MOE_AUX_LOSS_COEFF="${MOE_AUX_LOSS_COEFF:-${CKPT_MOE_AUX_LOSS_COEFF:-1e-3}}"
MOE_TOKEN_DISPATCHER_TYPE="${MOE_TOKEN_DISPATCHER_TYPE:-${CKPT_MOE_TOKEN_DISPATCHER_TYPE:-alltoall}}"
MOE_PERMUTE_FUSION="${MOE_PERMUTE_FUSION:-${CKPT_MOE_PERMUTE_FUSION:-1}}"

MLA_KV_LORA_RANK="${MLA_KV_LORA_RANK:-${CKPT_MLA_KV_LORA_RANK:-512}}"
MLA_QK_HEAD_DIM="${MLA_QK_HEAD_DIM:-${CKPT_MLA_QK_HEAD_DIM:-128}}"
MLA_QK_POS_EMB_HEAD_DIM="${MLA_QK_POS_EMB_HEAD_DIM:-${CKPT_MLA_QK_POS_EMB_HEAD_DIM:-64}}"
MLA_V_HEAD_DIM="${MLA_V_HEAD_DIM:-${CKPT_MLA_V_HEAD_DIM:-128}}"
MLA_ROTARY_SCALING_FACTOR="${MLA_ROTARY_SCALING_FACTOR:-${CKPT_MLA_ROTARY_SCALING_FACTOR:-40}}"
MLA_MSCALE="${MLA_MSCALE:-${CKPT_MLA_MSCALE:-1.0}}"
MLA_MSCALE_ALL_DIM="${MLA_MSCALE_ALL_DIM:-${CKPT_MLA_MSCALE_ALL_DIM:-1.0}}"
MLA_QK_LAYERNORM="${MLA_QK_LAYERNORM:-${CKPT_MLA_QK_LAYERNORM:-0}}"

RESULTS_DIR="${RESULTS_DIR:-${EVAL_OUTPUT_DIR:-${OUTPUT_ROOT}/lm_eval}}"
LOG_DIR="${LOG_DIR:-${OUTPUT_ROOT}/logs}"
mkdir -p "${RESULTS_DIR}" "${LOG_DIR}"
RUN_TS="$(date +%Y%m%d_%H%M%S)"
RESULTS_SUFFIX="${RESULTS_SUFFIX:-}"
if [[ -z "${RESULTS_SUFFIX}" ]]; then
  if [[ "${NUM_FEWSHOT}" != "0" ]]; then
    RESULTS_SUFFIX="_${NUM_FEWSHOT}shot"
  fi
  if [[ "${LM_EVAL_REQUEST_TYPE}" != "generate" ]]; then
    if [[ "${E2D2_LIKELIHOOD_STREAM}" == "clean" ]]; then
      RESULTS_SUFFIX="${RESULTS_SUFFIX}_clean_stream"
    elif [[ "${E2D2_EVAL_CORRUPTION_MODE}" == "monte_carlo" ]]; then
      RESULTS_SUFFIX="${RESULTS_SUFFIX}_${E2D2_EVAL_CORRUPTION_MODE}_mc${E2D2_MONTE_CARLO_SAMPLES}"
    elif [[ "${E2D2_EVAL_CORRUPTION_MODE}" == "coarse_to_fine" ]]; then
      RESULTS_SUFFIX="${RESULTS_SUFFIX}_${E2D2_EVAL_CORRUPTION_MODE}_k${E2D2_COARSE_TO_FINE_STEP}"
    elif [[ "${E2D2_EVAL_CORRUPTION_MODE}" == "full_mask_with_correct" ]]; then
      RESULTS_SUFFIX="${RESULTS_SUFFIX}_${E2D2_EVAL_CORRUPTION_MODE}"
    fi
  fi
fi
TASKS_SAFE="${TASKS//,/_}"
LM_EVAL_CACHE_PATH="${LM_EVAL_CACHE_PATH:-none}"
RESULTS_PATH="${RESULTS_PATH:-${OUTPUT_PATH:-${RESULTS_DIR}/${TASKS_SAFE}_iter${EVAL_ITER}${RESULTS_SUFFIX}.json}}"
LOG_FILE="${LOG_FILE:-${RESULTS_DIR}/eval_lm_eval_${TASKS_SAFE}_iter${EVAL_ITER}_${RUN_TS}.log}"
EFFECTIVE_GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-$(( LM_EVAL_BATCH_SIZE * DP_SIZE ))}"
DRY_RUN="${DRY_RUN:-0}"

DISTRIBUTED_ARGS=(
  --nproc_per_node "${GPUS_PER_NODE}"
  --nnodes "${NNODES}"
  --node_rank "${NODE_RANK}"
  --master_addr "${MASTER_ADDR}"
  --master_port "${MASTER_PORT}"
)

MODEL_ARGS=(
  --eval-architecture e2d2
  --encoder-num-layers "${E2_LAYERS}"
  --decoder-num-layers "${D2_LAYERS}"
  --hidden-size "${HIDDEN_SIZE}"
  --ffn-hidden-size "${FFN_HIDDEN_SIZE}"
  --num-attention-heads "${NUM_ATTENTION_HEADS}"
  --kv-channels "${KV_CHANNELS}"
  --seq-length "${SEQ_LEN}"
  --max-position-embeddings "${MAX_POSITION_EMBEDDINGS}"
  --position-embedding-type rope
  --rotary-base "${ROTARY_BASE}"
  --swiglu
  --normalization RMSNorm
  --norm-epsilon 1e-6
  --disable-bias-linear
  --untie-embeddings-and-output-weights
  --transformer-impl transformer_engine
  --attention-backend "${ATTENTION_BACKEND}"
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
    --e2d2-likelihood-stream "${E2D2_LIKELIHOOD_STREAM}"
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

MOE_ARGS=(
  --num-experts "${MOE_NUM_EXPERTS}"
  --expert-model-parallel-size "${EP_SIZE}"
  --expert-tensor-parallel-size "${ETP_SIZE}"
  --moe-layer-freq "${MOE_LAYER_FREQ}"
  --moe-ffn-hidden-size "${MOE_FFN_HIDDEN_SIZE}"
  --moe-shared-expert-intermediate-size "${MOE_SHARED_EXPERT_INTERMEDIATE_SIZE}"
  --moe-router-load-balancing-type "${MOE_ROUTER_LOAD_BALANCING_TYPE}"
  --moe-router-topk "${MOE_ROUTER_TOPK}"
  --moe-router-topk-scaling-factor "${MOE_ROUTER_TOPK_SCALING_FACTOR}"
  --moe-router-score-function "${MOE_ROUTER_SCORE_FUNCTION}"
  --moe-router-bias-update-rate "${MOE_ROUTER_BIAS_UPDATE_RATE}"
  --moe-router-dtype "${MOE_ROUTER_DTYPE}"
  --moe-aux-loss-coeff "${MOE_AUX_LOSS_COEFF}"
  --moe-token-dispatcher-type "${MOE_TOKEN_DISPATCHER_TYPE}"
)
BOOL_FLAGS=()
append_bool_flag "${MOE_ROUTER_ENABLE_EXPERT_BIAS}" "--moe-router-enable-expert-bias" "MOE_ROUTER_ENABLE_EXPERT_BIAS"
append_bool_flag "${MOE_GROUPED_GEMM}" "--moe-grouped-gemm" "MOE_GROUPED_GEMM"
append_bool_flag "${MOE_ROUTER_FUSION}" "--moe-router-fusion" "MOE_ROUTER_FUSION"
append_bool_flag "${MOE_PERMUTE_FUSION}" "--moe-permute-fusion" "MOE_PERMUTE_FUSION"
MOE_ARGS+=("${BOOL_FLAGS[@]}")

MLA_ARGS=(
  --multi-latent-attention
  --rope-type rope
  --no-rope-fusion
  --kv-lora-rank "${MLA_KV_LORA_RANK}"
  --qk-head-dim "${MLA_QK_HEAD_DIM}"
  --qk-pos-emb-head-dim "${MLA_QK_POS_EMB_HEAD_DIM}"
  --v-head-dim "${MLA_V_HEAD_DIM}"
  --rotary-scaling-factor "${MLA_ROTARY_SCALING_FACTOR}"
  --mscale "${MLA_MSCALE}"
  --mscale-all-dim "${MLA_MSCALE_ALL_DIM}"
)
BOOL_FLAGS=()
append_bool_flag "${MLA_QK_LAYERNORM}" "--qk-layernorm" "MLA_QK_LAYERNORM"
MLA_ARGS+=("${BOOL_FLAGS[@]}")

RUNTIME_ARGS=(
  --micro-batch-size "${LM_EVAL_BATCH_SIZE}"
  --global-batch-size "${EFFECTIVE_GLOBAL_BATCH_SIZE}"
  --bf16
  --skip-train
  --no-load-optim
  --no-load-rng
  --no-check-for-nan-in-loss-and-grad
  --load "${CHECKPOINT_PATH}"
  --ckpt-step "${CHECKPOINT_ITER}"
  --ckpt-format torch_dist
  --auto-detect-ckpt-format
  --ckpt-fully-parallel-load
  --ckpt-assume-constant-structure
  --dist-ckpt-strictness log_unexpected
  --distributed-timeout-minutes 60
  --tokenizer-type HuggingFaceTokenizer
  --tokenizer-model "${TOKENIZER_MODEL}"
  --trust-remote-code
)

GENERATION_ARGS=(
  --lm-eval-gen-max-tokens "${LM_EVAL_GEN_MAX_TOKENS}"
  --lm-eval-cap-task-gen-max-tokens "${LM_EVAL_CAP_TASK_GEN_MAX_TOKENS}"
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

EXTRA_ARGS=()
if [[ -n "${EXTRA_MEGATRON_ARGS:-}" ]]; then
  read -r -a EXTRA_MEGATRON_ARGS_ARR <<< "${EXTRA_MEGATRON_ARGS}"
  EXTRA_ARGS+=("${EXTRA_MEGATRON_ARGS_ARR[@]}")
fi
EXTRA_ARGS+=("$@")

{
  echo "Launching lm-eval for E2D2 Dolma3 / DeepSeek tokenizer checkpoint"
  echo "HF_HOME: ${HF_HOME}"
  echo "Output root: ${OUTPUT_ROOT}"
  echo "Checkpoint root: ${CHECKPOINT_PATH}"
  echo "Checkpoint step: ${EVAL_ITER}"
  echo "Checkpoint dir: ${CHECKPOINT_PATH}/${CHECKPOINT_ITER_DIR}"
  echo "Tokenizer: ${TOKENIZER_MODEL}"
  echo "Tokenizer base vocab: ${TOKENIZER_BASE_VOCAB_SIZE}"
  echo "E2D2 vocab size: ${VOCAB_SIZE}, padded vocab size: ${PADDED_VOCAB_SIZE}, mask token id: ${MASK_TOKEN_ID}"
  echo "Seq / inference max len: ${SEQ_LEN}"
  echo "Layers: encoder=${E2_LAYERS}, decoder=${D2_LAYERS}, total=$(( E2_LAYERS + D2_LAYERS ))"
  echo "Parallelism: TP=${TP_SIZE}, PP=${PP_SIZE}, CP=${CP_SIZE}, EP=${EP_SIZE}, ETP=${ETP_SIZE}, DP=${DP_SIZE}"
  echo "Checkpoint parallelism: TP=${CKPT_TP_SIZE:-unknown}, PP=${CKPT_PP_SIZE:-unknown}, CP=${CKPT_CP_SIZE:-unknown}, EP=${CKPT_EP_SIZE:-unknown}, ETP=${CKPT_ETP_SIZE:-unknown}"
  echo "Distributed workers: ${WORLD_SIZE} (${GPUS_PER_NODE}/node x ${NNODES} node(s))"
  echo "E2D2: block=${E2D2_DIFF_BLOCK_SIZE}, backend=${E2D2_ATTENTION_BACKEND}, conditioning=${E2D2_DECODER_CONDITIONING}"
  if [[ "${LM_EVAL_REQUEST_TYPE}" == "generate" ]]; then
    echo "Generation: max_tokens=${LM_EVAL_GEN_MAX_TOKENS}, cap_task_max=${LM_EVAL_CAP_TASK_GEN_MAX_TOKENS}, temperature=${SAMPLE_TEMPERATURE}, top_k=${SAMPLE_TOP_K}, top_p=${SAMPLE_TOP_P}, encoder_refresh=${E2D2_ENCODER_REFRESH}"
  else
    echo "E2D2 likelihood stream: ${E2D2_LIKELIHOOD_STREAM}"
    echo "E2D2 eval corruption mode: ${E2D2_EVAL_CORRUPTION_MODE} (coarse_to_fine_step=${E2D2_COARSE_TO_FINE_STEP}, mc_samples=${E2D2_MONTE_CARLO_SAMPLES})"
  fi
  echo "MoE args: ${MOE_ARGS[*]}"
  echo "MLA args: ${MLA_ARGS[*]}"
  echo "Tasks: ${TASKS}, num_fewshot=${NUM_FEWSHOT}, per-rank batch=${LM_EVAL_BATCH_SIZE}, bootstrap_iters=${LM_EVAL_BOOTSTRAP_ITERS}"
  echo "Output: ${RESULTS_PATH}"
  echo "Log: ${LOG_FILE}"
  echo "Launch command:"
  printf '%q ' "${TORCH_LAUNCH[@]}" "${DISTRIBUTED_ARGS[@]}" "${PROJECT_ROOT}/scripts/lm_eval_megatron.py" \
    "${MODEL_ARGS[@]}" "${MOE_ARGS[@]}" "${MLA_ARGS[@]}" "${RUNTIME_ARGS[@]}" "${GENERATION_ARGS[@]}" "${EVAL_ARGS[@]}" "${EXTRA_ARGS[@]}" --distributed-backend nccl
  echo
} | tee -a "${LOG_FILE}"

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "DRY_RUN=1; launch command printed without starting evaluation." | tee -a "${LOG_FILE}"
  exit 0
fi

cd "${PROJECT_ROOT}"
"${TORCH_LAUNCH[@]}" "${DISTRIBUTED_ARGS[@]}" \
  "${PROJECT_ROOT}/scripts/lm_eval_megatron.py" \
  "${MODEL_ARGS[@]}" \
  "${MOE_ARGS[@]}" \
  "${MLA_ARGS[@]}" \
  "${RUNTIME_ARGS[@]}" \
  "${GENERATION_ARGS[@]}" \
  "${EVAL_ARGS[@]}" \
  "${EXTRA_ARGS[@]}" \
  --distributed-backend nccl 2>&1 | tee -a "${LOG_FILE}"
