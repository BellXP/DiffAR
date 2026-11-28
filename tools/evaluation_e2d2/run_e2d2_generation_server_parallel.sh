#!/bin/bash
# Launch one E2D2 generation server per GPU.
set -euo pipefail

if [[ $# -lt 2 || $# -gt 4 ]]; then
    echo "Usage: bash run_e2d2_generation_server_parallel.sh <checkpoint_dir> <iteration> [BASE_PORT] [GPU_LIST]" >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/lib/run_eval/paths.sh"

CHECKPOINT_PATH="$(normalize_checkpoint_dir "$1")"
CHECKPOINT_ITER="$2"
BASE_PORT="${3:-5016}"
GPU_LIST="${4:-0,1,2,3,4,5,6,7}"

PROJECT_ROOT="${PROJECT_ROOT:-}"
: "${PROJECT_ROOT:?Set PROJECT_ROOT to the DiffAR repository checkout (see README Path mapping)}"
VENV_PATH="${VENV_PATH:-${VENV_ROOT:-}}"
: "${VENV_PATH:?Set VENV_PATH to the Python virtual environment (see README Path mapping)}"
MEGATRON_ROOT="${MEGATRON_ROOT:-${MEGATRON_PATH:-${PROJECT_ROOT}/third_party/Megatron-LM}}"
: "${MEGATRON_ROOT:?Set MEGATRON_ROOT to the Megatron-LM checkout (see README Path mapping)}"
EMERGING_OPTIMIZERS_ROOT="${EMERGING_OPTIMIZERS_ROOT:-${PROJECT_ROOT}/third_party/Emerging-Optimizers}"
LOG_DIR="${EVAL_LOG_DIR:-${SCRIPT_DIR}/logs}"
MASTER_PORT_BASE="${MASTER_PORT_BASE:-30600}"

source "${VENV_PATH}/bin/activate"
TORCHRUN=(python -m torch.distributed.run)
export PYTHONPATH="${PROJECT_ROOT}:${PROJECT_ROOT}/scripts:${MEGATRON_ROOT}:${PYTHONPATH:-}"
if [[ -d "${EMERGING_OPTIMIZERS_ROOT}" ]]; then
    export PYTHONPATH="${EMERGING_OPTIMIZERS_ROOT}:${PYTHONPATH}"
fi

export TORCH_NCCL_AVOID_RECORD_STREAMS="${TORCH_NCCL_AVOID_RECORD_STREAMS:-1}"
export NVTE_ALLOW_NONDETERMINISTIC_ALGO="${NVTE_ALLOW_NONDETERMINISTIC_ALGO:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export NCCL_NVLS_ENABLE="${NCCL_NVLS_ENABLE:-0}"
export PYTHONWARNINGS="${PYTHONWARNINGS:-ignore}"
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-1}"

append_bool_flag() {
    local value="$1"
    local flag="$2"
    case "${value,,}" in
        1|true|yes|on) BOOL_FLAGS+=("${flag}") ;;
        0|false|no|off|"") ;;
        *) echo "Invalid boolean ${flag}: ${value}" >&2; exit 1 ;;
    esac
}

while IFS= read -r item; do
    case "${item}" in
        CKPT_TP_SIZE=*) CKPT_TP_SIZE="${item#*=}" ;;
        CKPT_PP_SIZE=*) CKPT_PP_SIZE="${item#*=}" ;;
        CKPT_CP_SIZE=*) CKPT_CP_SIZE="${item#*=}" ;;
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
done < <(python3 "${SCRIPT_DIR}/lib/e2d2_checkpoint_env.py" --checkpoint-path "${CHECKPOINT_PATH}" --iteration "${CHECKPOINT_ITER}" --format env)

DEEPSEEK_HF_CACHE="${DEEPSEEK_HF_CACHE:-${HF_HUB_CACHE:-${HF_HOME:+${HF_HOME}/hub}}}"
: "${DEEPSEEK_HF_CACHE:?Set DEEPSEEK_HF_CACHE (or HF_HOME) to the Hugging Face hub cache holding the DeepSeek-V3 tokenizer (see README Path mapping)}"
LOCAL_DEEPSEEK_TOKENIZER_SNAPSHOT="${LOCAL_DEEPSEEK_TOKENIZER_SNAPSHOT:-${DEEPSEEK_HF_CACHE}/models--deepseek-ai--DeepSeek-V3/snapshots/e815299b0bcbac849fa540c768ef21845365c9eb}"
if [[ -z "${TOKENIZER_MODEL:-}" ]]; then
    if [[ -d "${LOCAL_DEEPSEEK_TOKENIZER_SNAPSHOT}" ]]; then
        TOKENIZER_MODEL="${LOCAL_DEEPSEEK_TOKENIZER_SNAPSHOT}"
    else
        TOKENIZER_MODEL="deepseek-ai/DeepSeek-V3"
    fi
fi

VOCAB_SIZE="${VOCAB_SIZE:-${CKPT_VOCAB_SIZE:-129281}}"
MASK_TOKEN_ID="${MASK_TOKEN_ID:-${CKPT_MASK_TOKEN_ID:-129280}}"
MAKE_VOCAB_DIVISIBLE_BY="${MAKE_VOCAB_DIVISIBLE_BY:-${CKPT_MAKE_VOCAB_DIVISIBLE_BY:-128}}"
PADDED_VOCAB_SIZE="${PADDED_VOCAB_SIZE:-${CKPT_PADDED_VOCAB_SIZE:-$(( ((VOCAB_SIZE + MAKE_VOCAB_DIVISIBLE_BY - 1) / MAKE_VOCAB_DIVISIBLE_BY) * MAKE_VOCAB_DIVISIBLE_BY ))}}"

E2_LAYERS="${E2_LAYERS:-${CKPT_E2_LAYERS:-13}}"
D2_LAYERS="${D2_LAYERS:-${CKPT_D2_LAYERS:-14}}"
HIDDEN_SIZE="${HIDDEN_SIZE:-${CKPT_HIDDEN_SIZE:-2048}}"
FFN_HIDDEN_SIZE="${FFN_HIDDEN_SIZE:-${CKPT_FFN_HIDDEN_SIZE:-11264}}"
NUM_ATTENTION_HEADS="${NUM_ATTENTION_HEADS:-${CKPT_NUM_ATTENTION_HEADS:-16}}"
KV_CHANNELS="${KV_CHANNELS:-${CKPT_KV_CHANNELS:-128}}"
SEQ_LEN="${SEQ_LEN:-${CKPT_SEQ_LEN:-4096}}"
MAX_POSITION_EMBEDDINGS="${MAX_POSITION_EMBEDDINGS:-${CKPT_MAX_POSITION_EMBEDDINGS:-4096}}"
E2D2_DIFF_BLOCK_SIZE="${E2D2_DIFF_BLOCK_SIZE:-${CKPT_E2D2_DIFF_BLOCK_SIZE:-64}}"
E2D2_ATTENTION_BACKEND="${E2D2_ATTENTION_BACKEND:-${CKPT_E2D2_ATTENTION_BACKEND:-flex}}"
E2D2_DECODER_CONDITIONING="${E2D2_DECODER_CONDITIONING:-${CKPT_E2D2_DECODER_CONDITIONING:-teacher_forcing}}"
E2D2_CLEAN_COMPRESSION="${E2D2_CLEAN_COMPRESSION:-${CKPT_E2D2_CLEAN_COMPRESSION:-none}}"
E2D2_CLEAN_COMPRESSION_RATE="${E2D2_CLEAN_COMPRESSION_RATE:-${CKPT_E2D2_CLEAN_COMPRESSION_RATE:-1}}"
E2D2_CLEAN_QFORMER_NUM_LAYERS="${E2D2_CLEAN_QFORMER_NUM_LAYERS:-${CKPT_E2D2_CLEAN_QFORMER_NUM_LAYERS:-1}}"
E2D2_CORRUPTION_MODE="${E2D2_CORRUPTION_MODE:-${CKPT_E2D2_CORRUPTION_MODE:-random_mask}}"
E2D2_HYBRID_RANDOM_MASK_PROB="${E2D2_HYBRID_RANDOM_MASK_PROB:-${CKPT_E2D2_HYBRID_RANDOM_MASK_PROB:-0.5}}"
E2D2_ENCODER_REFRESH="${E2D2_ENCODER_REFRESH:-block}"
E2D2_CONFIDENCE_REFINEMENT_STEPS="${E2D2_CONFIDENCE_REFINEMENT_STEPS:-16}"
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
    --rotary-base "${ROTARY_BASE:-10000}"
    --swiglu
    --normalization RMSNorm
    --norm-epsilon 1e-6
    --disable-bias-linear
    --untie-embeddings-and-output-weights
    --transformer-impl transformer_engine
    --attention-backend "${ATTENTION_BACKEND:-auto}"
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
    --tensor-model-parallel-size 1
    --pipeline-model-parallel-size 1
    --context-parallel-size 1
)

MOE_ARGS=(
    --num-experts "${MOE_NUM_EXPERTS}"
    --expert-model-parallel-size 1
    --expert-tensor-parallel-size "${ETP_SIZE:-${CKPT_ETP_SIZE:-1}}"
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
append_bool_flag "${MOE_ROUTER_ENABLE_EXPERT_BIAS}" "--moe-router-enable-expert-bias"
append_bool_flag "${MOE_GROUPED_GEMM}" "--moe-grouped-gemm"
append_bool_flag "${MOE_ROUTER_FUSION}" "--moe-router-fusion"
append_bool_flag "${MOE_PERMUTE_FUSION}" "--moe-permute-fusion"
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
append_bool_flag "${MLA_QK_LAYERNORM}" "--qk-layernorm"
MLA_ARGS+=("${BOOL_FLAGS[@]}")

RUNTIME_ARGS=(
    --micro-batch-size 1
    --global-batch-size 1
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
    --lm-eval-tasks server_generation
    --lm-eval-num-fewshot 0
    --lm-eval-batch-size 1
    --lm-eval-output-path /tmp/e2d2_generation_server_results.json
    --lm-eval-bootstrap-iters 0
    --lm-eval-gen-max-tokens "${LM_EVAL_GEN_MAX_TOKENS:-512}"
    --lm-eval-cap-task-gen-max-tokens "${LM_EVAL_CAP_TASK_GEN_MAX_TOKENS:-0}"
    --sample-temperature "${SAMPLE_TEMPERATURE:-0.0}"
    --sample-top-k "${SAMPLE_TOP_K:-0}"
    --sample-top-p "${SAMPLE_TOP_P:-1.0}"
    --sample-valid-vocab-size "${SAMPLE_VALID_VOCAB_SIZE:-${MASK_TOKEN_ID}}"
    --e2d2-encoder-refresh "${E2D2_ENCODER_REFRESH}"
    --e2d2-confidence-refinement-steps "${E2D2_CONFIDENCE_REFINEMENT_STEPS}"
    --e2d2-corrector-steps "${E2D2_CORRECTOR_STEPS}"
    --e2d2-corrector-attention "${E2D2_CORRECTOR_ATTENTION}"
    --e2d2-corrector-prefix-source "${E2D2_CORRECTOR_PREFIX_SOURCE}"
    --e2d2-corrector-update-mode "${E2D2_CORRECTOR_UPDATE_MODE}"
    --e2d2-self-correction-loss-weight "${E2D2_SELF_CORRECTION_LOSS_WEIGHT}"
    --e2d2-self-correction-weight-mode "${E2D2_SELF_CORRECTION_WEIGHT_MODE}"
)

IFS=',' read -ra GPU_IDS <<< "${GPU_LIST}"
NUM_GPUS=${#GPU_IDS[@]}
mkdir -p "${LOG_DIR}"

SERVER_PIDS=()
cleanup_all() {
    echo "[parallel-e2d2] Stopping all servers..."
    for pid in "${SERVER_PIDS[@]}"; do
        kill "${pid}" 2>/dev/null || true
    done
    wait 2>/dev/null || true
}
trap cleanup_all EXIT

for idx in $(seq 0 $(( NUM_GPUS - 1 ))); do
    gpu_id=${GPU_IDS[$idx]}
    port=$(( BASE_PORT + idx ))
    master_port=$(( MASTER_PORT_BASE + idx ))
    cmd=(
        "${TORCHRUN[@]}"
        --nproc_per_node 1
        --nnodes 1
        --node_rank 0
        --master_addr localhost
        --master_port "${master_port}"
        "${SCRIPT_DIR}/e2d2_generation_server.py"
        "${MODEL_ARGS[@]}"
        "${MOE_ARGS[@]}"
        "${MLA_ARGS[@]}"
        "${RUNTIME_ARGS[@]}"
        "${GENERATION_ARGS[@]}"
        --port "${port}"
        --server-batch-size "${E2D2_SERVER_BATCH_SIZE:-1}"
        --distributed-backend nccl
    )

    printf '[parallel-e2d2] Command GPU %s:' "${gpu_id}"
    printf ' CUDA_VISIBLE_DEVICES=%q' "${gpu_id}"
    printf ' %q' "${cmd[@]}"
    printf '\n'

    if [[ "${DRY_RUN:-0}" == "1" ]]; then
        continue
    fi

    CUDA_VISIBLE_DEVICES="${gpu_id}" "${cmd[@]}" > "${LOG_DIR}/e2d2_server_gpu${gpu_id}.log" 2>&1 &
    SERVER_PIDS+=($!)
    echo "[parallel-e2d2] GPU ${gpu_id} -> port ${port} (PID ${SERVER_PIDS[-1]})"
done

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "DRY_RUN=1, not launching E2D2 servers."
    exit 0
fi

wait
