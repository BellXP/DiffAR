#!/usr/bin/env bash
# 1B task-SFT (R12): identical corpus/budget for the GPT-1B baseline and DiffAR-1B
# quality config, both loaded from the ORIGINAL iter_47684 checkpoints.
# Original checkpoint directories are READ-ONLY: --save always points to out/sft_r12.
# Usage: run_sft_1b.sh <arch: gpt|e2d2> <task: sudoku|zebra>
set -euo pipefail
ARCH=${1:?arch: gpt|e2d2}
TASK=${2:?task: sudoku|zebra}

PYTHON="${PYTHON:-}"
[[ -n "${PYTHON}" ]] || PYTHON="${VENV_ROOT:-${VENV_PATH:?Set PYTHON, VENV_ROOT or VENV_PATH to the Python interpreter (see README Path mapping)}}/bin/python"
: "${MEGATRON_ROOT:?Set MEGATRON_ROOT to the Megatron-LM checkout (see README Path mapping)}"
ROOT="${ROOT:-}"
: "${ROOT:?Set ROOT to the DiffAR repository checkout (see README Path mapping)}"
export PYTHONPATH="${MEGATRON_ROOT}:${ROOT}:${PYTHONPATH:-}"
MEGATRON_ROOT="${MEGATRON_ROOT:-${MEGATRON_PATH:-${ROOT}/third_party/Megatron-LM}}"
HF_HOME="${HF_HOME:-${HF_HUB_CACHE:+$(dirname "${HF_HUB_CACHE}")}}"
: "${HF_HOME:?Set HF_HOME to the Hugging Face cache (see README Path mapping)}"
export HF_HOME
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1

SFT_ROOT=${ROOT}/out/sft_r12
GPU=${GPU:-2}
case "${ARCH}" in gpt) MASTER_PORT=${MASTER_PORT:-6131} ;; e2d2) MASTER_PORT=${MASTER_PORT:-6132} ;; esac
DATA_PREFIX=${SFT_ROOT}/data/${TASK}_llama_text_document
TRAIN_ITERS=${TRAIN_ITERS:-5000}
# When the queue injects CUDA_VISIBLE_DEVICES=<claimed card>, keep it untouched: the
# claimed card is then the only visible device. Only pin GPU when nothing is injected
# (local launches keep their GPU=<n> behaviour).
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then GPU=""; fi
LR=${LR:-1e-5}
LR_MIN=${LR_MIN:-${LR}}
LR_DECAY=${LR_DECAY:-constant}
MBS=${MBS:-8}
GAS=${GAS:-4}
SAVE_DIR=${SFT_ROOT}/${NAME:-${ARCH}_${TASK}}/checkpoints
NAME=${NAME:-${ARCH}_${TASK}}

# --- checkpoint safety guard -------------------------------------------------
if [ "${ARCH}" = "gpt" ]; then
  LOAD=${LOAD:-${ROOT}/out/gpt_1b_fineweb100b/checkpoints}
else
  LOAD=${LOAD:-${ROOT}/out/e2d2_e9d10_bs128_apccs-balance2o1/checkpoints}
fi
CLEAN_W=${CLEAN_W:-0.66}
NOISY_W=${NOISY_W:-0.33}
case "${SAVE_DIR}" in
  ${SFT_ROOT}/*) ;;
  *) echo "REFUSING: save dir outside ${SFT_ROOT}: ${SAVE_DIR}" >&2; exit 1 ;;
esac
if [ "${SAVE_DIR}" = "${LOAD}" ]; then
  echo "REFUSING: save dir equals load dir" >&2
  exit 1
fi
if [ ! -d "${LOAD}" ]; then echo "Missing load dir ${LOAD}" >&2; exit 1; fi
if [ ! -f "${DATA_PREFIX}.bin" ] || [ ! -f "${DATA_PREFIX}.idx" ]; then
  echo "Missing corpus ${DATA_PREFIX}.bin/.idx - run prep_probe_sft_data.sh first" >&2
  exit 1
fi
mkdir -p "${SAVE_DIR}"
# -----------------------------------------------------------------------------

TOK="${TOK:-${TOKENIZER_MODEL:?Set TOKENIZER_MODEL to the LLaMA tokenizer snapshot directory (see README Path mapping)}}"

COMMON_ARGS=(
  --hidden-size 2048 --ffn-hidden-size 5504 --num-attention-heads 16 --kv-channels 128
  --seq-length 2048 --max-position-embeddings 2048 --position-embedding-type rope
  --rotary-base 10000 --swiglu --normalization RMSNorm --norm-epsilon 1e-6
  --disable-bias-linear --transformer-impl transformer_engine
  --attention-backend auto --attention-dropout 0.0 --hidden-dropout 0.0
  --vocab-size 32001 --padded-vocab-size 32064 --make-vocab-size-divisible-by 64
  --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 --context-parallel-size 1
  --micro-batch-size "${MBS}" --global-batch-size $(( MBS * GAS ))
  --train-iters "${TRAIN_ITERS}"
  --lr "${LR}" --min-lr "${LR_MIN}" --lr-decay-style "${LR_DECAY}" --lr-decay-iters "${TRAIN_ITERS}" --lr-warmup-iters 100
  --weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.95 --clip-grad 1.0
  --bf16 --use-distributed-optimizer --overlap-grad-reduce --overlap-param-gather
  --cross-entropy-loss-fusion --cross-entropy-fusion-impl native
  --manual-gc --manual-gc-interval 100 --no-check-for-nan-in-loss-and-grad
  --no-create-attention-mask-in-dataloader
  --tokenizer-type HuggingFaceTokenizer --tokenizer-model "${TOK}" --trust-remote-code
  --data-path "${DATA_PREFIX}" --split 98,2,0
  --data-cache-path "${SFT_ROOT}/${NAME}/data_cache"
  --dataloader-type cyclic --num-workers 2
  --eval-interval 2500 --eval-iters 5
  --save-interval 2500 --save "${SAVE_DIR}"
  --log-interval 50
  --ckpt-format torch_dist --auto-detect-ckpt-format --distributed-timeout-minutes 60
  --distributed-backend nccl
  --load "${LOAD}" --ckpt-step 47684 --finetune --no-load-optim --no-load-rng
)

if [[ -n "${GPU}" ]]; then export CUDA_VISIBLE_DEVICES=${GPU}; fi
cd "${ROOT}"

if [ "${ARCH}" = "gpt" ]; then
  ENTRY="${MEGATRON_ROOT}/pretrain_gpt.py"
  exec "${PYTHON}" -m torch.distributed.run --nproc_per_node 1 --nnodes 1 \
    --node_rank 0 --master_addr 127.0.0.1 --master_port "${MASTER_PORT}" \
    "${ENTRY}" --use-mcore-models --num-layers 19 \
    "${COMMON_ARGS[@]}"
else
  ENTRY=${ROOT}/megatron_e2d2/pretrain_e2d2_ar.py
  exec "${PYTHON}" -m torch.distributed.run --nproc_per_node 1 --nnodes 1 \
    --node_rank 0 --master_addr 127.0.0.1 --master_port "${MASTER_PORT}" \
    "${ENTRY}" \
    --encoder-num-layers 9 --decoder-num-layers 10 \
    --e2d2-diff-block-size 128 --e2d2-mask-token-id 32000 \
    --e2d2-corruption-mode random_mask --e2d2-hybrid-random-mask-prob 1 \
    --e2d2-attention-backend flex \
    --e2d2-decoder-conditioning ar_prefix_with_causal_clean_stream \
    --e2d2-clean-compression none --e2d2-clean-compression-rate 1 \
    --e2d2-clean-qformer-num-layers 1 \
    --e2d2-clean-stream-loss-weight "${CLEAN_W}" --e2d2-noisy-stream-loss-weight "${NOISY_W}" \
    --e2d2-self-correction-loss-weight 0 \
    --e2d2-self-correction-weight-mode mask_probability \
    --e2d2-corrector-attention bidirectional \
    --e2d2-corrector-prefix-source y_pred --e2d2-correction-loss-mode all_ce \
    --e2d2-masked-loss-only \
    --e2d2-data-format indexed --e2d2-data-path "${DATA_PREFIX}" \
    "${COMMON_ARGS[@]}"
fi
