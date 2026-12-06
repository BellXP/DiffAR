#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-}"
: "${ROOT:?Set ROOT to the DiffAR repository checkout (see README, Quickstart)}"
cd "${ROOT}"

DIFFAR_REFRESH_MODE=token \
MASTER_PORT_BASE=30600 \
EVAL_LOG_DIR="${ROOT}/tools/evaluation_diffar/logs/eval_16B_gen" \
RESULTS_ROOT="${ROOT}/out/diffar_16b_dolma3_muon_1200b/evaluation_diffar_full_generation_commonpt_token_refresh" \
bash "${ROOT}/tools/evaluation_diffar/run_eval.sh" \
  --exp-path "${ROOT}/out/diffar_16b_dolma3_muon_1200b/checkpoints" \
  --gpus 0,1,2,3,4,5,6,7 \
  --iters 130000,115000,100000,90000,75000 \
  --task-subsets generation \
  --base-port 5086
