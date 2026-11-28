#!/bin/bash

set -euo pipefail

normalize_checkpoint_dir() {
    local input_path="${1:?checkpoint or experiment path required}"

    if [[ -d "${input_path}/checkpoints" ]]; then
        printf '%s\n' "${input_path}/checkpoints"
        return 0
    fi

    printf '%s\n' "${input_path}"
}

get_experiment_dir() {
    local checkpoint_dir
    checkpoint_dir="$(normalize_checkpoint_dir "$1")"
    printf '%s\n' "$(dirname "${checkpoint_dir}")"
}

get_experiment_name() {
    local experiment_dir
    experiment_dir="$(get_experiment_dir "$1")"
    printf '%s\n' "$(basename "${experiment_dir}")"
}
