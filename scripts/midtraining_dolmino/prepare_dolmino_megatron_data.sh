#!/usr/bin/env bash
set -euo pipefail

# Export allenai/dolma3_dolmino_mix-100B-1125 and convert it to Megatron .bin/.idx.
# Use MAX_DOCUMENTS for sampled smoke conversions; leave it at 0 for the full split.

PROJECT_ROOT="${PROJECT_ROOT:-}"
: "${PROJECT_ROOT:?Set PROJECT_ROOT to the DiffAR repository checkout (see README Path mapping)}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_PATH="${VENV_PATH:-${VENV_ROOT:-}}"
: "${VENV_PATH:?Set VENV_PATH to the Python virtual environment (see README Path mapping)}"
MEGATRON_PATH="${MEGATRON_PATH:-${MEGATRON_ROOT:-${PROJECT_ROOT}/third_party/Megatron-LM}}"
: "${MEGATRON_PATH:?Set MEGATRON_PATH to the Megatron-LM checkout (see README Path mapping)}"
DATASET_NAME="${DATASET_NAME:-allenai/dolma3_dolmino_mix-100B-1125}"
SPLIT="${SPLIT:-train}"
DOLMINO_FILE_REGEX="${DOLMINO_FILE_REGEX:-^data/ingredient1-.*\\.jsonl\\.zst$}"
DEEPSEEK_HF_CACHE="${DEEPSEEK_HF_CACHE:-${HF_HUB_CACHE:-${HF_HOME:+${HF_HOME}/hub}}}"
: "${DEEPSEEK_HF_CACHE:?Set DEEPSEEK_HF_CACHE (or HF_HOME) to the Hugging Face hub cache holding the DeepSeek-V3 tokenizer (see README Path mapping)}"
LOCAL_DEEPSEEK_TOKENIZER_SNAPSHOT="${LOCAL_DEEPSEEK_TOKENIZER_SNAPSHOT:-${DEEPSEEK_HF_CACHE}/models--deepseek-ai--DeepSeek-V3/snapshots/e815299b0bcbac849fa540c768ef21845365c9eb}"
TOKENIZER_MODEL="${TOKENIZER_MODEL:-${LOCAL_DEEPSEEK_TOKENIZER_SNAPSHOT}}"

RAW_JSONL_DIR="${RAW_JSONL_DIR:-}"
RAW_ZST_DIR="${RAW_ZST_DIR:-}"
DATA_ROOT="${DATA_ROOT:-}"
: "${DATA_ROOT:?Set DATA_ROOT to the output directory for the Megatron-indexed Dolmino dataset (see README Path mapping)}"
: "${RAW_JSONL_DIR:?Set RAW_JSONL_DIR to the exported JSONL directory (see README Path mapping)}"
: "${RAW_ZST_DIR:?Set RAW_ZST_DIR to the downloaded .jsonl.zst shard directory (see README Path mapping)}"
DOLMINO_FILE_LIST_CACHE="${DOLMINO_FILE_LIST_CACHE:-${RAW_JSONL_DIR}/hf_file_list.txt}"
RAW_SHARDS="${RAW_SHARDS:-256}"
MAX_FILES="${MAX_FILES:-0}"
MAX_FILES_PER_SOURCE="${MAX_FILES_PER_SOURCE:-0}"
MAX_DOCUMENTS="${MAX_DOCUMENTS:-0}"
MAX_DOCUMENTS_PER_FILE="${MAX_DOCUMENTS_PER_FILE:-0}"
WORKERS="${WORKERS:-16}"
PARTITIONS="${PARTITIONS:-1}"
PREPROCESS_JOBS="${PREPROCESS_JOBS:-1}"
DOWNLOAD_WORKERS="${DOWNLOAD_WORKERS:-8}"
LOG_INTERVAL="${LOG_INTERVAL:-10000}"
DRY_RUN="${DRY_RUN:-0}"
SKIP_DOWNLOAD="${SKIP_DOWNLOAD:-0}"
SKIP_EXPORT="${SKIP_EXPORT:-0}"
SKIP_PREPROCESS="${SKIP_PREPROCESS:-0}"

is_enabled() {
  case "${1,,}" in
    1|true|yes|on) return 0 ;;
    0|false|no|off|"") return 1 ;;
    *)
      echo "Expected boolean value, got: $1" >&2
      exit 1
      ;;
  esac
}

if [[ ! -d "${VENV_PATH}" ]]; then
  echo "Virtual environment not found at ${VENV_PATH}" >&2
  exit 1
fi
if [[ ! -f "${MEGATRON_PATH}/tools/preprocess_data.py" ]]; then
  echo "Missing Megatron preprocess script under ${MEGATRON_PATH}" >&2
  exit 1
fi
if [[ ! -d "${TOKENIZER_MODEL}" && "${ALLOW_REMOTE_HF_TOKENIZER:-0}" != "1" ]]; then
  echo "TOKENIZER_MODEL must be a local DeepSeek-V3 tokenizer directory for reproducible preprocessing: ${TOKENIZER_MODEL}" >&2
  exit 1
fi
if (( PARTITIONS < 1 || WORKERS < 1 || PREPROCESS_JOBS < 1 || RAW_SHARDS < 1 )); then
  echo "PARTITIONS, WORKERS, PREPROCESS_JOBS, and RAW_SHARDS must be positive." >&2
  exit 1
fi

source "${VENV_PATH}/bin/activate"
export PYTHONPATH="${PROJECT_ROOT}:${MEGATRON_PATH}:${PYTHONPATH:-}"
export HF_HOME="${HF_HOME:-$(dirname "${DEEPSEEK_HF_CACHE}")}"

mkdir -p "${RAW_JSONL_DIR}" "${RAW_ZST_DIR}" "${DATA_ROOT}"

echo "Dataset: ${DATASET_NAME} split=${SPLIT}"
echo "Tokenizer: ${TOKENIZER_MODEL}"
echo "Raw ZST dir: ${RAW_ZST_DIR}"
echo "Raw JSONL dir: ${RAW_JSONL_DIR}"
echo "Megatron DATA_ROOT: ${DATA_ROOT}"
echo "File regex: ${DOLMINO_FILE_REGEX}"
echo "File-list cache: ${DOLMINO_FILE_LIST_CACHE}"
echo "Raw shards: ${RAW_SHARDS}, max files: ${MAX_FILES}, max files/source: ${MAX_FILES_PER_SOURCE}, max documents: ${MAX_DOCUMENTS}, max docs/file: ${MAX_DOCUMENTS_PER_FILE}"
echo "Download workers: ${DOWNLOAD_WORKERS}"

if ! is_enabled "${SKIP_DOWNLOAD}"; then
  DOWNLOAD_CMD=(
    python "${SCRIPT_DIR}/download_dolmino_zst.py"
    --dataset-name "${DATASET_NAME}"
    --file-regex "${DOLMINO_FILE_REGEX}"
    --file-list-cache "${DOLMINO_FILE_LIST_CACHE}"
    --output-dir "${RAW_ZST_DIR}"
    --max-files "${MAX_FILES}"
    --max-files-per-source "${MAX_FILES_PER_SOURCE}"
    --num-workers "${DOWNLOAD_WORKERS}"
  )
  echo "Download command:"
  printf '%q ' "${DOWNLOAD_CMD[@]}"
  echo
  if ! is_enabled "${DRY_RUN}"; then
    "${DOWNLOAD_CMD[@]}"
  fi
fi

if ! is_enabled "${SKIP_EXPORT}"; then
  EXPORT_CMD=(
    python "${SCRIPT_DIR}/export_dolmino_hf_jsonl.py"
    --dataset-name "${DATASET_NAME}"
    --split "${SPLIT}"
    --file-regex "${DOLMINO_FILE_REGEX}"
    --file-list-cache "${DOLMINO_FILE_LIST_CACHE}"
    --local-data-dir "${RAW_ZST_DIR}"
    --max-files "${MAX_FILES}"
    --max-files-per-source "${MAX_FILES_PER_SOURCE}"
    --output-dir "${RAW_JSONL_DIR}"
    --shards "${RAW_SHARDS}"
    --max-documents "${MAX_DOCUMENTS}"
    --max-documents-per-file "${MAX_DOCUMENTS_PER_FILE}"
  )
  echo "Export command:"
  printf '%q ' "${EXPORT_CMD[@]}"
  echo
  if ! is_enabled "${DRY_RUN}"; then
    "${EXPORT_CMD[@]}"
  fi
fi

MANIFEST="${RAW_JSONL_DIR}/manifest.jsonl"
if is_enabled "${DRY_RUN}"; then
  echo "DRY_RUN=1; preprocessing and counting commands will be printed only."
fi

if ! is_enabled "${SKIP_PREPROCESS}"; then
  if [[ ! -f "${MANIFEST}" ]] && ! is_enabled "${DRY_RUN}"; then
    echo "Missing manifest: ${MANIFEST}" >&2
    exit 1
  fi

  if [[ -f "${MANIFEST}" ]]; then
    mapfile -t RAW_FILES < <(python - <<'PY' "${MANIFEST}"
import json
import sys
with open(sys.argv[1], encoding="utf-8") as handle:
    for line in handle:
        if line.strip():
            print(json.loads(line)["path"])
PY
)
  else
    RAW_FILES=("${RAW_JSONL_DIR}/dolmino_00000.jsonl")
  fi

  running=0
  for raw_file in "${RAW_FILES[@]}"; do
    base="$(basename "${raw_file%.jsonl}")"
    output_prefix="${DATA_ROOT}/${base}"
    PREPROCESS_CMD=(
      python "${MEGATRON_PATH}/tools/preprocess_data.py"
      --input "${raw_file}"
      --output-prefix "${output_prefix}"
      --json-keys text
      --tokenizer-type HuggingFaceTokenizer
      --tokenizer-model "${TOKENIZER_MODEL}"
      --trust-remote-code
      --append-eod
      --workers "${WORKERS}"
      --partitions "${PARTITIONS}"
      --log-interval "${LOG_INTERVAL}"
    )
    printf '%q ' "${PREPROCESS_CMD[@]}"
    echo
    if ! is_enabled "${DRY_RUN}"; then
      "${PREPROCESS_CMD[@]}" &
      running=$(( running + 1 ))
      if (( running >= PREPROCESS_JOBS )); then
        wait -n
        running=$(( running - 1 ))
      fi
    fi
  done
  if ! is_enabled "${DRY_RUN}" && (( running > 0 )); then
    wait
  fi
fi

COUNT_CMD=(
  python "${SCRIPT_DIR}/count_megatron_indexed_tokens.py"
  "${DATA_ROOT}"
  --megatron-path "${MEGATRON_PATH}"
  --output-json "${DATA_ROOT}/token_count.json"
)
echo "Count command:"
printf '%q ' "${COUNT_CMD[@]}"
echo
if ! is_enabled "${DRY_RUN}"; then
  "${COUNT_CMD[@]}"
fi
