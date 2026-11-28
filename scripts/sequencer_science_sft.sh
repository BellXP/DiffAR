#!/usr/bin/env bash
# R12 stage-2 v2: completion-signal sequencer (deterministic, no memory polling).
# Waits for OUR runs to hit iteration 20000, then launches the next queued SFT
# on the SAME GPU that just freed. Liveness check 5 min after each launch.
set -u
ROOT="${ROOT:-}"
: "${ROOT:?Set ROOT to the DiffAR repository checkout (see README Path mapping)}"
SFT_ROOT=${ROOT}/out/sft_r12

wait_done() {  # $1 = run dir name (e.g. gpt_dna_design)
  while true; do
    f="${SFT_ROOT}/${1}/checkpoints/latest_checkpointed_iteration.txt"
    [ -f "$f" ] && [ "$(cat "$f" 2>/dev/null)" = "20000" ] && return 0
    sleep 120
  done
}

# real launcher (uses run_sft_1b.sh which now supports LOAD/NAME/CLEAN_W/NOISY_W)
launch2() {  # $1=variant_dir_suffix $2=cw $3=nw $4=task $5=gpu $6=port
  local var=$1 cw=$2 nw=$3 task=$4 gpu=$5 port=$6
  local log="/tmp/sft_e2d2_${var}_${task}.log"
  local before before_p
  NAME="e2d2_${var}_${task}" LOAD="${ROOT}/out/e2d2_e9d10_bs128_${var}/checkpoints" \
  CLEAN_W="${cw}" NOISY_W="${nw}" GPU=${gpu} MASTER_PORT=${port} TRAIN_ITERS=20000 \
    setsid nohup bash "${ROOT}/scripts/run_sft_1b.sh" e2d2 "${task}" > "${log}" 2>&1 &
  echo "[seq] launched ${var} ${task} on GPU${gpu} (port ${port}) pid $! $(date '+%T')"
  sleep 300
  before=$(stat -c %s "${log}" 2>/dev/null || echo 0)
  sleep 60
  before_p=$(stat -c %s "${log}" 2>/dev/null || echo 0)
  if [ "${before_p}" -le "${before}" ] && ! grep -q "iteration" "${log}" 2>/dev/null; then
    echo "[seq] WARNING: ${var} ${task} log shows no progress after 6 min — inspect ${log}"
  else
    echo "[seq] liveness OK for ${var} ${task}"
  fi
}

echo "[seq] stage-2 v2 sequencer started $(date '+%T')"

wait_done gpt_dna_design
echo "[seq] gpt dna done -> balanced-chem on GPU4 $(date '+%T')"
launch2 apccs-balanced 0.5 0.5 chem_balance 4 6261

wait_done e2d2_dna_design
echo "[seq] e2d2 dna done -> 1o2-chem on GPU2 $(date '+%T')"
launch2 apccs-balance1o2 0.33 0.66 chem_balance 2 6262

wait_done e2d2_chem_balance
echo "[seq] e2d2 chem done -> 1o2-dna on GPU5 $(date '+%T')"
launch2 apccs-balance1o2 0.33 0.66 dna_design 5 6263

echo "[seq] all queued ablation runs staged $(date '+%T')"
