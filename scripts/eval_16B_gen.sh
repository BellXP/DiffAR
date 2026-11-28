#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-}"
: "${ROOT:?Set ROOT to the DiffAR repository checkout (see README Path mapping)}"
cd "${ROOT}"

E2D2_ENCODER_REFRESH=token \
MASTER_PORT_BASE=30600 \
EVAL_LOG_DIR="${ROOT}/tools/evaluation_e2d2/logs/eval_16B_gen" \
RESULTS_ROOT="${ROOT}/out/e2d2_16b_dolma3_muon_1200b/evaluation_e2d2_full_generation_commonpt_token_refresh" \
bash "${ROOT}/tools/evaluation_e2d2/run_eval.sh" \
  --exp-path "${ROOT}/out/e2d2_16b_dolma3_muon_1200b/checkpoints" \
  --gpus 0,1,2,3,4,5,6,7 \
  --iters 130000,115000,100000,90000,75000 \
  --task-subsets generation \
  --base-port 5086
