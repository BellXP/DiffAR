#!/usr/bin/env bash
# 1B DiffAR (E2D2-AR 9/10 Prefix+CS+AR 2:1) probe (Sudoku / Zebra).
# Params copied verbatim from the iter_47684 lm-eval run of
# out/e2d2_e9d10_bs128_apccs-balance2o1 (quality-mode generation: block refresh,
# 16 confidence-refinement steps, no corrector).
# Usage: run_probe_1b_e2d2.sh <task: sudoku|zebra> [n_targets]
set -euo pipefail
TASK=${1:?task: sudoku|zebra}
N=${2:-512}
FEWSHOT=${FEWSHOT:-3}
GPU=${GPU:-5}; if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then GPU=""; fi
MASTER_PORT=${MASTER_PORT:-6127}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-160}
# Decode-mode switch for the round-13 contrast: block = blockwise left-to-right rollout
# (the lm-eval protocol, default), confidence = per-block parallel refinement (the toy
# line's 80.1% decoder). Eval-only; training is untouched.
E2D2_REFRESH=${E2D2_REFRESH:-block}
# Second, independent axis: with E2D2_REFRESH=confidence, also make the DECODER forward
# whole-block parallel (one forward per refinement step) instead of left-to-right rollout.
# This is the toy line's exact recipe; it mismatches the AR decoder's causal training mask,
# so it is a contrast arm, not the protocol. Requires E2D2_REFRESH=confidence.
E2D2_PARALLEL_DECODE=${E2D2_PARALLEL_DECODE:-0}
PARALLEL_FLAG=()
if [[ "${E2D2_PARALLEL_DECODE}" == "1" ]]; then
  [[ "${E2D2_REFRESH}" == "confidence" ]] || { echo "E2D2_PARALLEL_DECODE=1 needs E2D2_REFRESH=confidence" >&2; exit 2; }
  PARALLEL_FLAG=(--e2d2-parallel-decode)
fi

PYTHON="${PYTHON:-}"
[[ -n "${PYTHON}" ]] || PYTHON="${VENV_ROOT:-${VENV_PATH:?Set PYTHON, VENV_ROOT or VENV_PATH to the Python interpreter (see README Path mapping)}}/bin/python"
ROOT="${ROOT:-}"
: "${ROOT:?Set ROOT to the DiffAR repository checkout (see README Path mapping)}"
# repo root on PYTHONPATH: the e2d2 probe imports megatron_e2d2 from the checkout, and
# the queue runs specs with cwd = its own checkout root, so cwd-implicit import is gone.
MEGATRON_ROOT="${MEGATRON_ROOT:-${MEGATRON_PATH:-${ROOT}/third_party/Megatron-LM}}"
: "${MEGATRON_ROOT:?Set MEGATRON_ROOT to the Megatron-LM checkout (see README Path mapping)}"
export PYTHONPATH="${MEGATRON_ROOT}:${ROOT}:${PYTHONPATH:-}"
# Triton/inductor compile caches are left at torch defaults (TRITON_CACHE_DIR / TORCHINDUCTOR_CACHE_DIR
# may be exported by the caller, e.g. to a warm shared mount).
HF_HOME="${HF_HOME:-${HF_HUB_CACHE:+$(dirname "${HF_HUB_CACHE}")}}"
: "${HF_HOME:?Set HF_HOME to the Hugging Face cache (see README Path mapping)}"
export HF_HOME
TOK="${TOK:-${TOKENIZER_MODEL:?Set TOKENIZER_MODEL to the LLaMA tokenizer snapshot directory (see README Path mapping)}}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
if [[ -n "${GPU}" ]]; then export CUDA_VISIBLE_DEVICES=${GPU}; fi

CKPT_DIR=${CKPT_DIR:-}
CKPT_STEP=${CKPT_STEP:-47684}
# E2D2_LEGACY_NUM_LAYERS=1 adds --finetune for first-generation checkpoints whose args store
# num_layers = encoder count (the released iter-47684 checkpoint); --finetune skips only the
# checkpoint-args comparison, the weights still load strictly.
LEGACY_ARGS=()
if [[ "${E2D2_LEGACY_NUM_LAYERS:-0}" == "1" ]]; then LEGACY_ARGS=(--finetune); fi
TAG=${TAG:-}
PROBE_DIR=${ROOT}/out/probe_lm1b
PROBE_FILE=${PROBE_FILE:-${PROBE_DIR}/${TASK}_puzzles_640.jsonl}
mkdir -p "${PROBE_DIR}"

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
  --e2d2-attention-backend flex \
  --e2d2-decoder-conditioning ar_prefix_with_causal_clean_stream \
  --e2d2-clean-compression none --e2d2-clean-compression-rate 1 \
  --e2d2-clean-qformer-num-layers 1 \
  --vocab-size 32001 --padded-vocab-size 32064 --make-vocab-size-divisible-by 64 \
  --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 --context-parallel-size 1 \
  --micro-batch-size 1 --global-batch-size 1 --bf16 --skip-train --no-load-optim --no-load-rng \
  --no-check-for-nan-in-loss-and-grad \
  --load "${CKPT_DIR:-${ROOT}/out/e2d2_e9d10_bs128_apccs-balance2o1/checkpoints}" \
  --ckpt-format torch_dist --auto-detect-ckpt-format --distributed-timeout-minutes 60 \
  --ckpt-step "${CKPT_STEP}" \
  "${LEGACY_ARGS[@]}" \
  --tokenizer-type HuggingFaceTokenizer \
  --tokenizer-model "${TOK}" \
  --trust-remote-code \
  --e2d2-encoder-refresh "${E2D2_REFRESH}" --e2d2-confidence-refinement-steps 16 \
  "${PARALLEL_FLAG[@]}" \
  --e2d2-corrector-steps 0 --e2d2-corrector-attention bidirectional \
  --e2d2-corrector-prefix-source y_pred --e2d2-corrector-update-mode parallel \
  --e2d2-self-correction-loss-weight 0.0 --e2d2-self-correction-weight-mode mask_probability \
  --sample-max-new-tokens "${MAX_NEW_TOKENS}" --sample-temperature 0.0 --sample-top-k 0 --sample-top-p 1.0 \
  --probe-task "${TASK}" \
  --probe-file "${PROBE_FILE}" \
  --probe-max-examples "${N}" --probe-fewshot "${FEWSHOT}" \
  --probe-output-path "${PROBE_DIR}/diffar1b_${TAG}${TASK}_n${N}.json" \
  --distributed-backend nccl
