#!/usr/bin/env bash
# R12 science SFT orchestrator v2: staged launches with shared GPU state file.
# Launches: gpt chem (>=50GiB free), e2d2 dna (>=85GiB), e2d2 chem (>=85GiB).
# Every launch registers its GPU in the shared state file so concurrent
# orchestrators (stage-2 loss ablation) never double-book a card.
# Chem corpus + prep are already done (data/chem_balance_llama_text_document.*).
set -u
ROOT="${ROOT:-}"
: "${ROOT:?Set ROOT to the DiffAR repository checkout (see README Path mapping)}"
STATE=/tmp/r12_sft_gpu_state.txt
touch "${STATE}"

gpu_with_free() {
  nvidia-smi --query-gpu=index,memory.total,memory.used --format=csv,noheader,nounits \
    | awk -F', ' -v need="$1" '{ free = $2 - $3; if (free >= need) { print $1; exit } }'
}

launch_sft() {  # $1=arch $2=task $3=need_free_mib $4=port
  local arch=$1 task=$2 need=$3 port=$4 gpu
  while true; do
    gpu=$(gpu_with_free "${need}")
    if [ -n "${gpu}" ] && ! grep -qx "${gpu}" "${STATE}"; then
      echo "${gpu}" >> "${STATE}"
      GPU=${gpu} MASTER_PORT=${port} TRAIN_ITERS=20000 \
        setsid nohup bash "${ROOT}/scripts/run_sft_1b.sh" "${arch}" "${task}" \
        > "/tmp/sft_${arch}_${task}.log" 2>&1 &
      echo "[orch] launched ${arch} ${task} on GPU${gpu} (port ${port}) pid $! $(date '+%T')"
      return 0
    fi
    sleep 120
  done
}

echo "[orch] v2 staged launches started $(date '+%T')"
launch_sft gpt chem_balance 50000 6222
launch_sft e2d2 dna_design 85000 6223
launch_sft e2d2 chem_balance 85000 6224
echo "[orch] all three remaining SFT runs staged $(date '+%T')"
