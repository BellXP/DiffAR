#!/usr/bin/env bash
# 1B GPT-AR baseline probe (Sudoku / Zebra). Params copied from the iter_47684 lm-eval run.
# Usage: run_probe_1b_gpt.sh <task: sudoku|zebra> [n_targets]
set -euo pipefail
TASK=${1:?task: sudoku|zebra}
N=${2:-512}
FEWSHOT=${FEWSHOT:-3}
GPU=${GPU:-5}; if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then GPU=""; fi
MASTER_PORT=${MASTER_PORT:-6123}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-160}

PYTHON="${PYTHON:-}"
[[ -n "${PYTHON}" ]] || PYTHON="${VENV_ROOT:-${VENV_PATH:?Set PYTHON, VENV_ROOT or VENV_PATH to the Python interpreter (see README Path mapping)}}/bin/python"
: "${MEGATRON_ROOT:?Set MEGATRON_ROOT to the Megatron-LM checkout (see README Path mapping)}"
export PYTHONPATH="${MEGATRON_ROOT}:${PYTHONPATH:-}"
HF_HOME="${HF_HOME:-${HF_HUB_CACHE:+$(dirname "${HF_HUB_CACHE}")}}"
: "${HF_HOME:?Set HF_HOME to the Hugging Face cache (see README Path mapping)}"
export HF_HOME
TOK="${TOK:-${TOKENIZER_MODEL:?Set TOKENIZER_MODEL to the LLaMA tokenizer snapshot directory (see README Path mapping)}}"
# Triton/inductor compile caches are left at torch defaults (TRITON_CACHE_DIR / TORCHINDUCTOR_CACHE_DIR
# may be exported by the caller).
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
if [[ -n "${GPU}" ]]; then export CUDA_VISIBLE_DEVICES=${GPU}; fi

ROOT="${ROOT:-}"
: "${ROOT:?Set ROOT to the DiffAR repository checkout (see README Path mapping)}"
CKPT_DIR=${CKPT_DIR:-}
MEGATRON_ROOT="${MEGATRON_ROOT:-${MEGATRON_PATH:-${ROOT}/third_party/Megatron-LM}}"
CKPT_STEP=${CKPT_STEP:-47684}
TAG=${TAG:-}
PROBE_DIR=${ROOT}/out/probe_lm1b
PROBE_FILE=${PROBE_FILE:-${PROBE_DIR}/${TASK}_puzzles_640.jsonl}
mkdir -p "${PROBE_DIR}"

"${PYTHON}" -m torch.distributed.run --nproc_per_node 1 --nnodes 1 --node_rank 0 \
  --master_addr 127.0.0.1 --master_port "${MASTER_PORT}" \
  "${ROOT}/scripts/eval_probe_megatron.py" \
  --probe-architecture gpt \
  --use-mcore-models --num-layers 19 --hidden-size 2048 \
  --ffn-hidden-size 5504 --num-attention-heads 16 --kv-channels 128 \
  --seq-length 2048 --max-position-embeddings 2048 --position-embedding-type rope \
  --rotary-base 10000 --swiglu --normalization RMSNorm --norm-epsilon 1e-6 \
  --disable-bias-linear --transformer-impl transformer_engine --use-flash-attn \
  --attention-backend auto --attention-dropout 0.0 --hidden-dropout 0.0 \
  --vocab-size 32001 --padded-vocab-size 32064 --make-vocab-size-divisible-by 64 \
  --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 --context-parallel-size 1 \
  --micro-batch-size 1 --global-batch-size 1 --bf16 --skip-train --no-load-optim --no-load-rng \
  --no-check-for-nan-in-loss-and-grad \
  --load "${CKPT_DIR:-${ROOT}/out/gpt_1b_fineweb100b/checkpoints}" \
  --ckpt-format torch_dist --auto-detect-ckpt-format --distributed-timeout-minutes 60 \
  --ckpt-step "${CKPT_STEP}" \
  --tokenizer-type HuggingFaceTokenizer \
  --tokenizer-model "${TOK}" \
  --trust-remote-code \
  --sample-max-new-tokens "${MAX_NEW_TOKENS}" --sample-temperature 0.0 --sample-top-k 0 --sample-top-p 1.0 \
  --probe-task "${TASK}" \
  --probe-file "${PROBE_FILE}" \
  --probe-max-examples "${N}" --probe-fewshot "${FEWSHOT}" \
  --probe-output-path "${PROBE_DIR}/gpt1b_${TAG}${TASK}_n${N}.json" \
  --distributed-backend nccl
