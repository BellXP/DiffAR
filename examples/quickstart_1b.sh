#!/usr/bin/env bash
# Quickstart for the released DiffAR 1B checkpoint: load, sample (block and token refresh), lm-eval.
#
#   bash examples/quickstart_1b.sh
#
# Needs one GPU, the Python environment of README "Installation" and the LLaMA-1 tokenizer snapshot.
# Set CKPT_DIR to an existing copy of 1B-diffar to run without network access.
set -euo pipefail

run() { printf '+ '; printf '%q ' "$@"; printf '\n'; "$@"; }

REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
: "${VENV_ROOT:?Set VENV_ROOT to the Python virtual environment (see README, Quickstart)}"
: "${HF_HOME:?Set HF_HOME to the Hugging Face cache (see README, Quickstart)}"
export HF_HOME
PYTHON="${PYTHON:-${VENV_ROOT}/bin/python}"
MEGATRON_ROOT="${MEGATRON_ROOT:-${REPO}/third_party/Megatron-LM}"
export PROJECT_ROOT="${PROJECT_ROOT:-${REPO}}"
export PYTHONPATH="${MEGATRON_ROOT}:${REPO}:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# Tokenizer: the snapshot directory, else the hub cache, else the hub id (needs network unless cached).
TOKENIZER_MODEL="${TOKENIZER_MODEL:-}"
if [[ -z "${TOKENIZER_MODEL}" ]]; then
  TOKENIZER_MODEL="huggyllama/llama-7b"
  for snapshot in "${HF_HOME}/hub/models--huggyllama--llama-7b/snapshots"/*; do
    if [[ -d "${snapshot}" ]]; then TOKENIZER_MODEL="${snapshot}"; break; fi
  done
fi

# Checkpoint: CKPT_DIR, else the local copy under $HF_HOME/diffar, else download from the hub.
ckpt_ok() { [[ -f "$1/latest_checkpointed_iteration.txt" ]]; }
CKPT_DIR="${CKPT_DIR:-}"
if [[ -z "${CKPT_DIR}" ]]; then
  CKPT_DIR="${HF_HOME}/diffar/1B-diffar"
  if ! ckpt_ok "${CKPT_DIR}"; then
    if [[ "${HF_HUB_OFFLINE:-${HF_OFFLINE:-0}}" == "1" ]]; then
      echo "No checkpoint at ${CKPT_DIR} and the hub is offline; set CKPT_DIR to a copy of 1B-diffar." >&2
      exit 1
    fi
    run "${PYTHON}" -c 'import sys; from huggingface_hub import snapshot_download; snapshot_download(repo_id="BellXP/DiffAR", allow_patterns=["1B-diffar/*"], local_dir=sys.argv[1])' "${HF_HOME}/diffar"
  fi
fi
: "${CKPT_DIR:?}"
if ! ckpt_ok "${CKPT_DIR}"; then
  echo "CKPT_DIR=${CKPT_DIR} has no latest_checkpointed_iteration.txt" >&2
  exit 1
fi
CKPT_ITER=$(<"${CKPT_DIR}/latest_checkpointed_iteration.txt")
OUT_DIR="${OUT_DIR:-${REPO}/out/quickstart_1b}"
mkdir -p "${OUT_DIR}"

# Model flags of the released 1B checkpoint (README, "1B inference").
MODEL_ARGS=(
  --encoder-num-layers 9 --decoder-num-layers 10 --hidden-size 2048 --ffn-hidden-size 5504
  --num-attention-heads 16 --kv-channels 128 --seq-length 2048 --max-position-embeddings 2048
  --position-embedding-type rope --rotary-base 10000 --swiglu --normalization RMSNorm --norm-epsilon 1e-6
  --disable-bias-linear --transformer-impl transformer_engine --attention-backend auto
  --attention-dropout 0.0 --hidden-dropout 0.0
  --diffar-block-size 128 --diffar-mask-token-id 32000 --diffar-attention-backend flex
  --diffar-decoder-conditioning prefix+cs+ar
  --diffar-clean-compression none --diffar-clean-compression-rate 1 --diffar-clean-qformer-num-layers 1
  --vocab-size 32001 --padded-vocab-size 32064 --make-vocab-size-divisible-by 64
  --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 --context-parallel-size 1
)
RUNTIME_ARGS=(
  --micro-batch-size 1 --global-batch-size 1 --bf16 --finetune --skip-train --no-load-optim --no-load-rng
  --load "${CKPT_DIR}" --ckpt-format torch_dist --auto-detect-ckpt-format --ckpt-step "${CKPT_ITER}"
  --tokenizer-type HuggingFaceTokenizer --tokenizer-model "${TOKENIZER_MODEL}" --trust-remote-code
  --distributed-backend nccl
)

# (ii) Sampling: two greedy completions per refresh mode.
PROMPT="${PROMPT:-"Who are you?"}"
for MODE in block token; do
  echo "== Sampling: refresh=${MODE}, prompt=\"${PROMPT}\", num_samples=2, max_new_tokens=64 (greedy)"
  run "${PYTHON}" -m torch.distributed.run --nproc_per_node 1 --nnodes 1 --node_rank 0 \
    --master_addr 127.0.0.1 --master_port "${MASTER_PORT:-6127}" -m megatron_diffar.generate \
    "${MODEL_ARGS[@]}" "${RUNTIME_ARGS[@]}" \
    --diffar-refresh-mode "${MODE}" \
    --sample-prompt "${PROMPT}" --sample-num-samples 2 --sample-max-new-tokens 64 \
    --sample-temperature 0.0 --sample-top-k 0 --sample-top-p 1.0 \
    --sample-output-path "${OUT_DIR}/samples_${MODE}.json" 2>&1 | grep -v -E "FutureWarning|load_state_dict|DTensor|device = getattr|and md.size"
done

# (iii) lm-eval: HellaSwag on 20 examples, likelihood scoring with --diffar-ctf-step 1 (token refresh).
echo "== lm-eval: hellaswag, limit=20, 0-shot, --diffar-ctf-step 1"
TASKS=hellaswag NUM_FEWSHOT=0 LM_EVAL_LIMIT=20 LM_EVAL_LOG_SAMPLES=true DIFFAR_CTF_STEP=1 DP_SIZE=1 \
  DIFFAR_ENCODER_LAYERS=9 DIFFAR_DECODER_LAYERS=10 DIFFAR_BLOCK_SIZE=128 \
  DIFFAR_DECODER_CONDITIONING=prefix+cs+ar DIFFAR_ATTENTION_BACKEND=flex \
  OUTPUT_ROOT="${OUT_DIR}" CHECKPOINT_PATH="${CKPT_DIR}" \
  run bash "${REPO}/scripts/eval/eval_diffar_1b_fineweb100b_lm_eval.sh" 2>&1 \
  | grep -v -E "FutureWarning|load_state_dict|DTensor|device = getattr|and md.size"

echo "== Results"
"${PYTHON}" - "${OUT_DIR}" "${CKPT_ITER}" <<'EOF'
import json, sys
out, it = sys.argv[1], sys.argv[2]
for mode in ("block", "token"):
    recs = json.load(open(f"{out}/samples_{mode}.json"))
    print(f"samples_{mode}.json: {len(recs)} completions ({mode} refresh, greedy) -> {out}/samples_{mode}.json")
r = json.load(open(f"{out}/lm_eval/hellaswag_iter{it}_coarse_to_fine_k1.json"))["results"]["hellaswag"]
print(f"hellaswag (limit 20, ctf_step 1): acc={r['acc,none']:.4f} acc_norm={r['acc_norm,none']:.4f}")
EOF
