#!/bin/bash

set -euo pipefail

SERVER_PIDS=()

cleanup_servers() {
    if [[ ${#SERVER_PIDS[@]} -eq 0 ]]; then
        return
    fi
    echo "[eval] Stopping DiffAR generation servers..."
    for pid in "${SERVER_PIDS[@]}"; do
        kill "${pid}" 2>/dev/null || true
    done
    sleep 3
    for pid in "${SERVER_PIDS[@]}"; do
        kill -9 "${pid}" 2>/dev/null || true
    done
    SERVER_PIDS=()
    sleep 2
}

wait_for_servers() {
    local max_wait="${SERVER_STARTUP_TIMEOUT:-300}"
    local waited=0
    echo "[eval] Waiting for ${NUM_GPUS} DiffAR servers (ports ${BASE_PORT}..$(( BASE_PORT + NUM_GPUS - 1 )))..."
    while true; do
        local pid stat
        for pid in "${SERVER_PIDS[@]}"; do
            stat="$(ps -p "${pid}" -o stat= 2>/dev/null | xargs || true)"
            if [[ -z "${stat}" || "${stat}" == Z* ]]; then
                echo "[eval] ERROR: DiffAR server launcher exited before readiness (pid ${pid}, stat=${stat:-gone})" >&2
                return 1
            fi
        done

        local ready=0
        local idx
        for idx in $(seq 0 $(( NUM_GPUS - 1 ))); do
            local port=$(( BASE_PORT + idx ))
            if python3 -c 'import sys, urllib.request; urllib.request.urlopen(f"http://127.0.0.1:{sys.argv[1]}/health", timeout=10)' "${port}" 2>/dev/null; then
                ready=$(( ready + 1 ))
            fi
        done
        if [[ ${ready} -eq ${NUM_GPUS} ]]; then
            echo "[eval] All ${NUM_GPUS} DiffAR servers ready (waited ${waited}s)"
            return 0
        fi
        sleep 5
        waited=$(( waited + 5 ))
        if [[ ${waited} -ge ${max_wait} ]]; then
            echo "[eval] ERROR: Only ${ready}/${NUM_GPUS} DiffAR servers after ${max_wait}s" >&2
            return 1
        fi
        printf "\r[eval] ${ready}/${NUM_GPUS} ready (${waited}s)..."
    done
}

start_servers() {
    local checkpoint_dir="$1"
    local iteration="$2"

    cleanup_servers

    echo ""
    echo "------------------------------------------------------------"
    echo "[eval] Starting ${NUM_GPUS} DiffAR generation servers for iter_${iteration}"
    echo "------------------------------------------------------------"

    setsid bash "${SCRIPT_DIR}/run_diffar_generation_server_parallel.sh" \
        "${checkpoint_dir}" "${iteration}" "${BASE_PORT}" "${ARG_GPUS}" \
        > /dev/null 2>&1 &
    SERVER_PIDS+=($!)

    wait_for_servers
}
