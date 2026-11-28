#!/usr/bin/env bash
# 1B DiffAR ablation-variant sudoku in-context probe (R12).
# Per-variant flags extracted from each checkpoint's common.pt (iter_47684):
#   tf        cond=teacher_forcing                 backend=magi
#   apf       cond=ar_full_causal_prefix           backend=flex (main)
#   apc       cond=ar_prefix_with_clean_latent     backend=magi
#   apcs      cond=ar_prefix_with_clean_stream     backend=flex (main)
#   tff       cond=teacher_forcing_full_cross      backend=flex (main)
#   balance1o2/balanced: identical flags to main; only checkpoint dir differs.
# Usage: run_probe_1b_e2d2_variant.sh <variant> <task> [n]
set -euo pipefail
VARIANT=${1:?variant: tf|apf|apc|apcs|tff|balance1o2|balanced}
TASK=${2:-sudoku}
N=${3:-512}
FEWSHOT=${FEWSHOT:-8}
GPU=${GPU:-5}
MASTER_PORT=${MASTER_PORT:-6131}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-160}
CKPT_STEP=${CKPT_STEP:-47684}
TAG=${TAG:-abl${VARIANT}_}
REFRESH=${REFRESH:-block}
CRSTEPS=${CRSTEPS:-16}

PYTHON="${PYTHON:-}"
[[ -n "${PYTHON}" ]] || PYTHON="${VENV_ROOT:-${VENV_PATH:?Set PYTHON, VENV_ROOT or VENV_PATH to the Python interpreter (see README Path mapping)}}/bin/python"
: "${MEGATRON_ROOT:?Set MEGATRON_ROOT to the Megatron-LM checkout (see README Path mapping)}"
MAGI_ROOT="${MAGI_ROOT:-}"
: "${MAGI_ROOT:?Set MAGI_ROOT to the MagiAttention checkout (see README Path mapping)}"
export PYTHONPATH="${MEGATRON_ROOT}:${MAGI_ROOT}:${PYTHONPATH:-}"
HF_HOME="${HF_HOME:-${HF_HUB_CACHE:+$(dirname "${HF_HUB_CACHE}")}}"
: "${HF_HOME:?Set HF_HOME to the Hugging Face cache (see README Path mapping)}"
export HF_HOME
TOK="${TOK:-${TOKENIZER_MODEL:?Set TOKENIZER_MODEL to the LLaMA tokenizer snapshot directory (see README Path mapping)}}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_VISIBLE_DEVICES=${GPU}

ROOT="${ROOT:-}"
: "${ROOT:?Set ROOT to the DiffAR repository checkout (see README Path mapping)}"
CKPT_DIR=${CKPT_DIR:-${ROOT}/out/e2d2_e9d10_bs128_${VARIANT}/checkpoints}
MEGATRON_ROOT="${MEGATRON_ROOT:-${MEGATRON_PATH:-${ROOT}/third_party/Megatron-LM}}"
case "${VARIANT}" in
  balance1o2|balanced) CKPT_DIR=${ROOT}/out/e2d2_e9d10_bs128_apccs-${VARIANT}/checkpoints ;;
esac
PROBE_DIR=${ROOT}/out/probe_lm1b
mkdir -p "${PROBE_DIR}"
# E2D2_LEGACY_NUM_LAYERS=1 adds --finetune (first-generation checkpoints: args store num_layers = encoder count).
LEGACY_ARGS=()
if [[ "${E2D2_LEGACY_NUM_LAYERS:-0}" == "1" ]]; then LEGACY_ARGS=(--finetune); fi

COND=ar_prefix_with_causal_clean_stream
BACKEND=flex
case "${VARIANT}" in
  tf)  COND=teacher_forcing; BACKEND=magi ;;
  apf) COND=ar_full_causal_prefix ;;
  apc) COND=ar_prefix_with_clean_latent; BACKEND=magi ;;
  apcs) COND=ar_prefix_with_clean_stream ;;
  tff) COND=teacher_forcing_full_cross ;;
esac

"${PYTHON}" -m torch.distributed.run --nproc_per_node 1 --nnodes 1 --node_rank 0 \
  --master_addr 127.0.0.1 --master_port "${MASTER_PORT}" \
  "${ROOT}/scripts/eval_probe_megatron.py" \
  --probe-architecture e2d2 \
  --encoder-num-layers 9 --decoder-num-layers 10 --hidden-size 2048 \
  --ffn-hidden-size 5504 --num-attention-heads 16 --kv-channels 128 \
  --seq-length 2048 --max-position-embeddings 2048 --position-embedding-type rope \
  --rotary-base 10000 --swiglu --normalization RMSNorm --norm-epsilon 1e-6 \
  --disable-bias-linear --transformer-impl transformer_engine \
  --attention-backend auto --attention-dropout 0.0 --hidden-dropout 0.0 \
  --e2d2-diff-block-size 128 --e2d2-mask-token-id 32000 \
  --e2d2-attention-backend "${BACKEND}" \
  --e2d2-decoder-conditioning "${COND}" \
  --e2d2-clean-compression none --e2d2-clean-compression-rate 1 \
  --e2d2-clean-qformer-num-layers 1 \
  --vocab-size 32001 --padded-vocab-size 32064 --make-vocab-size-divisible-by 64 \
  --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 --context-parallel-size 1 \
  --micro-batch-size 1 --global-batch-size 1 --bf16 --skip-train --no-load-optim --no-load-rng \
  --no-check-for-nan-in-loss-and-grad \
  --load "${CKPT_DIR}" \
  --ckpt-format torch_dist --auto-detect-ckpt-format --distributed-timeout-minutes 60 \
  --ckpt-step "${CKPT_STEP}" \
  "${LEGACY_ARGS[@]}" \
  --tokenizer-type HuggingFaceTokenizer \
  --tokenizer-model "${TOK}" \
  --trust-remote-code \
  --e2d2-encoder-refresh "${REFRESH}" --e2d2-confidence-refinement-steps "${CRSTEPS}" \
  --e2d2-corrector-steps 0 --e2d2-corrector-attention bidirectional \
  --e2d2-corrector-prefix-source y_pred --e2d2-corrector-update-mode parallel \
  --e2d2-self-correction-loss-weight 0.0 --e2d2-self-correction-weight-mode mask_probability \
  --sample-max-new-tokens "${MAX_NEW_TOKENS}" --sample-temperature 0.0 --sample-top-k 0 --sample-top-p 1.0 \
  --probe-task "${TASK}" \
  --probe-file "${PROBE_DIR}/${TASK}_puzzles_640.jsonl" \
  --probe-max-examples "${N}" --probe-fewshot "${FEWSHOT}" \
  --probe-output-path "${PROBE_DIR}/diffar1b_${TAG}${TASK}_n${N}.json" \
  --distributed-backend nccl
