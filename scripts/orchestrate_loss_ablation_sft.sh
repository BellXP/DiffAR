#!/usr/bin/env bash
# R12 stage-2: loss-axis ablation SFT on apccs variants (balanced 1:1, balance1o2 1:2)
# for chem_balance + dna_design. Queues 4 e2d2 runs, each waiting for a clean GPU
# (>=85GiB free) not already used by a stage-1/stage-2 launch (state file).
set -u
ROOT="${ROOT:-}"
: "${ROOT:?Set ROOT to the DiffAR repository checkout (see README Path mapping)}"
STATE=/tmp/r12_sft_gpu_state.txt
touch "${STATE}"

gpu_with_free() {
  nvidia-smi --query-gpu=index,memory.total,memory.used --format=csv,noheader,nounits \
    | awk -F', ' -v need="$1" '{ free = $2 - $3; if (free >= need) { print $1; exit } }'
}

launch_variant() {  # $1=variant_dir_suffix $2=loss(clean:noisy) $3=task $4=port
  local var=$1 cw=$2 nw=$3 task=$4 port=$5
  local gpu
  while true; do
    gpu=$(gpu_with_free 85000)
    if [ -n "${gpu}" ] && ! grep -qx "${gpu}" "${STATE}"; then
      echo "${gpu}" >> "${STATE}"
      NAME="e2d2_${var}_${task}" LOAD="${ROOT}/out/e2d2_e9d10_bs128_${var}/checkpoints" \
      CLEAN_W="${cw}" NOISY_W="${nw}" GPU=${gpu} MASTER_PORT=${port} TRAIN_ITERS=20000 \
        setsid nohup bash "${ROOT}/scripts/run_sft_1b.sh" e2d2 "${task}" \
        > "/tmp/sft_e2d2_${var}_${task}.log" 2>&1 &
      echo "[abl] launched ${var} ${task} on GPU${gpu} (port ${port}, clean:noisy=${cw}:${nw}) pid $! $(date '+%T')"
      return 0
    fi
    sleep 120
  done
}

echo "[abl] stage-2 loss-axis ablation queue started $(date '+%T')"
launch_variant apccs-balanced   0.5  0.5  chem_balance 6241
launch_variant apccs-balanced   0.5  0.5  dna_design   6242
launch_variant apccs-balance1o2 0.33 0.66 chem_balance 6243
launch_variant apccs-balance1o2 0.33 0.66 dna_design   6244
echo "[abl] all four ablation SFT runs staged $(date '+%T')"
