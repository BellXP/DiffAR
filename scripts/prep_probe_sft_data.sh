#!/usr/bin/env bash
# Idempotent SFT corpus preparation with post-build verification (R12 finding 5).
# Usage: prep_probe_sft_data.sh <task: sudoku|zebra|chem_balance|dna_design> <n_docs>
# Rebuilds .bin/.idx from scratch every time, then decodes random documents and
# asserts they are valid (sudoku: puzzle has zeros and solution does not and
# puzzle != solution; others: Solution section present).
set -euo pipefail
TASK=${1:?task}
N_DOCS=${2:-520000}
ROOT="${ROOT:-}"
: "${ROOT:?Set ROOT to the DiffAR repository checkout (see README Path mapping)}"
DATA_DIR=${ROOT}/out/sft_r12/data
PY="${PY:-${PYTHON:-}}"
: "${PY:?Set PY to the Python interpreter for the corpus generators (see README Path mapping)}"
SFT_PY="${SFT_PY:-}"
[[ -n "${SFT_PY}" ]] || SFT_PY="${VENV_ROOT:-${VENV_PATH:?Set SFT_PY, VENV_ROOT or VENV_PATH to the venv Python interpreter (see README Path mapping)}}/bin/python"
TOK="${TOK:-${TOKENIZER_MODEL:?Set TOKENIZER_MODEL to the LLaMA tokenizer snapshot directory (see README Path mapping)}}"
MEGATRON_ROOT="${MEGATRON_ROOT:-${MEGATRON_PATH:-${ROOT}/third_party/Megatron-LM}}"
: "${MEGATRON_ROOT:?Set MEGATRON_ROOT to the Megatron-LM checkout (see README Path mapping)}"
export PYTHONPATH="${MEGATRON_ROOT}:${PYTHONPATH:-}"

GEN_SRC=${ROOT}/out/sft_r12/${TASK}_sft_src.jsonl
RAW=${DATA_DIR}/${TASK}_docs.jsonl
PREFIX=${DATA_DIR}/${TASK}_llama
mkdir -p "${DATA_DIR}"
rm -f "${PREFIX}.bin" "${PREFIX}.idx" "${PREFIX}_text_document.bin" "${PREFIX}_text_document.idx" "${DATA_DIR}/${TASK}_llama_text_document.bin" "${DATA_DIR}/${TASK}_llama_text_document.idx" "${DATA_DIR}/${TASK}_llama_text_document_text_document.bin" "${DATA_DIR}/${TASK}_llama_text_document_text_document.idx"

if [ ! -f "${GEN_SRC}" ]; then echo "Missing source puzzles ${GEN_SRC}" >&2; exit 1; fi

case "${TASK}" in
  sudoku) EXCLUDE="${ROOT}/out/probe_lm1b/sudoku_puzzles_640.jsonl" ;;
  zebra)  EXCLUDE="${ROOT}/out/probe_lm1b/zebra_puzzles_640.jsonl" ;;
  chem_balance) EXCLUDE="${ROOT}/out/probe_lm1b/chem_balance_puzzles_640.jsonl ${ROOT}/out/probe_lm1b/chem_balance_easy_264.jsonl ${ROOT}/out/probe_lm1b/chem_balance_mid_264.jsonl ${ROOT}/out/probe_lm1b/chem_balance_hard_264.jsonl" ;;
  dna_design) EXCLUDE="${ROOT}/out/probe_lm1b/dna_design_puzzles_640.jsonl ${ROOT}/out/probe_lm1b/dna_design_easy_264.jsonl ${ROOT}/out/probe_lm1b/dna_design_mid_264.jsonl ${ROOT}/out/probe_lm1b/dna_design_hard_264.jsonl" ;;
  *)      EXCLUDE="" ;;
esac
if [ -n "${EXCLUDE}" ]; then
  # shellcheck disable=SC2086  # intentional word split: EXCLUDE is a file list
  "${PY}" "${ROOT}/scripts/pack_probe_corpus.py" --task "${TASK}" --input "${GEN_SRC}" \
    --output "${RAW}" --max-docs "${N_DOCS}" --exclude ${EXCLUDE}
else
  "${PY}" "${ROOT}/scripts/pack_probe_corpus.py" --task "${TASK}" --input "${GEN_SRC}" \
    --output "${RAW}" --max-docs "${N_DOCS}"
fi

"${SFT_PY}" "${MEGATRON_ROOT}/tools/preprocess_data.py" \
  --input "${RAW}" --output-prefix "${PREFIX}" --json-keys text \
  --tokenizer-type HuggingFaceTokenizer --tokenizer-model "${TOK}" \
  --trust-remote-code --append-eod --workers 8 --log-interval 200000

# post-build verification: decode documents back from .bin/.idx
"${SFT_PY}" - <<PYEOF
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("${TOK}", trust_remote_code=True)
from megatron.core.datasets import indexed_dataset
ds = indexed_dataset.IndexedDataset("${PREFIX}_text_document")
n = min(len(ds), 50)
bad = 0
for i in range(0, n, max(1, n // 12)):
    ids = [int(t) for t in ds[i]]
    text = tok.decode(ids)
    doc = text.replace("<|endoftext|>", "").replace("</s>", "")
    if "${TASK}" == "sudoku":
        puz = doc.split("Puzzle:\n")[1].split("\n")[0].replace("/", "")
        sol = doc.split("Solution:\n")[1].split("\n")[0].replace("/", "")
        ok = ("0" in puz) and ("0" not in sol) and (puz != sol) and len(sol) == 81
    else:
        ok = "Solution:" in doc and len(doc.split("Solution:")[1].strip()) > 20
    if not ok:
        bad += 1
        print("BAD DOC", i, doc[:120])
assert bad == 0, f"{bad} bad documents in rebuilt corpus"
print(f"corpus verification passed: {n} sampled docs OK")
PYEOF
echo "prep_probe_sft_data: ${TASK} done"
