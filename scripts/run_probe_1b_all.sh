#!/usr/bin/env bash
set -u
ROOT="${ROOT:-}"
: "${ROOT:?Set ROOT to the DiffAR repository checkout (see README Path mapping)}"
cd "${ROOT}"
export FEWSHOT=8
for spec in "gpt sudoku" "e2d2 sudoku" "gpt zebra" "e2d2 zebra"; do
  set -- $spec
  echo "=== $1 $2 n=512 $(date '+%T') ==="
  if [ "$1" = "gpt" ]; then
    bash scripts/run_probe_1b_gpt.sh "$2" 512 || echo "FAILED $1 $2"
  else
    bash scripts/run_probe_1b_e2d2.sh "$2" 512 || echo "FAILED $1 $2"
  fi
done
echo ALL_PROBES_DONE
