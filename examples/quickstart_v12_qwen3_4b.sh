#!/usr/bin/env bash
# End-to-end single-GPU quickstart for DiffAR v1.2 (Qwen3-4B 31/5, S=16, fuse+cs+ar, r=128 Gated-LoRA)
# using the Megatron-DiffAR reference path.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO}/third_party/Megatron-LM:${REPO}${PYTHONPATH:+:${PYTHONPATH}}"
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

PYTHON="${PYTHON:-python}"
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3-4B}"
ADAPTER_REPO="${ADAPTER_REPO:-BellXP/DiffAR-Qwen3-4B-Adapter}"
STRIDE="${STRIDE:-16}"
PROMPT="${PROMPT:-Explain the difference between synchronous and asynchronous I/O in two sentences.}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-128}"
MASTER_PORT="${MASTER_PORT:-6128}"

resolve_hf_dir() {
  local target="$1"
  if [[ -d "${target}" ]]; then
    echo "${target}"
    return 0
  fi
  if [[ "${HF_HUB_OFFLINE:-${HF_OFFLINE:-0}}" == "1" ]]; then
    echo "Local directory not found and HF_HUB_OFFLINE=1: ${target}" >&2
    exit 1
  fi
  "${PYTHON}" -c 'import sys; from huggingface_hub import snapshot_download; print(snapshot_download(repo_id=sys.argv[1]))' "${target}"
}

BASE_DIR="$(resolve_hf_dir "${BASE_MODEL}")"
ADAPTER_DIR="$(resolve_hf_dir "${ADAPTER_REPO}")"

echo "== DiffAR v1.2 Megatron quickstart: base=${BASE_DIR}, adapter=${ADAPTER_DIR}, stride k=${STRIDE}"
"${PYTHON}" -m torch.distributed.run --nproc_per_node 1 --nnodes 1 --node_rank 0   --master_addr 127.0.0.1 --master_port "${MASTER_PORT}"   -m megatron_diffar.generate   --transformer-impl transformer_engine   --encoder-num-layers 31   --decoder-num-layers 5   --hidden-size 2560   --ffn-hidden-size 9728   --num-attention-heads 32   --group-query-attention   --num-query-groups 8   --kv-channels 128   --qk-layernorm   --normalization RMSNorm   --norm-epsilon 1e-6   --swiglu   --disable-bias-linear   --position-embedding-type rope   --rotary-base 1000000   --seq-length 2048   --max-position-embeddings 2048   --attention-dropout 0.0   --hidden-dropout 0.0   --vocab-size 151936   --padded-vocab-size 151936   --make-vocab-size-divisible-by 64   --diffar-valid-vocab-size 151669   --diffar-mask-token-id 151669   --diffar-eod-token-id 151645   --diffar-block-size 16   --diffar-decoder-conditioning fuse+cs+ar   --diffar-refresh-mode block   --diffar-refresh-stride "${STRIDE}"   --diffar-attention-backend flex   --diffar-fuse-zero-init   --diffar-no-encoder-final-norm   --diffar-trainable-mask-embedding   --diffar-gated-lora   --diffar-lora-rank 128   --diffar-lora-alpha 256.0   --diffar-lora-clean-stream off   --bf16   --skip-train   --tensor-model-parallel-size 1   --pipeline-model-parallel-size 1   --context-parallel-size 1   --tokenizer-type HuggingFaceTokenizer   --tokenizer-model "${BASE_DIR}"   --trust-remote-code   --diffar-init-from-hf "${BASE_DIR}"   --diffar-load-adapter "${ADAPTER_DIR}"   --micro-batch-size 1   --global-batch-size 1   --sample-prompt "${PROMPT}"   --sample-num-samples 1   --sample-max-new-tokens "${MAX_NEW_TOKENS}"   --sample-temperature 0.0   --sample-top-k 0   --sample-top-p 1.0   --sample-use-kv-cache   --sample-use-encoder-kv-cache
