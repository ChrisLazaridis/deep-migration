#!/usr/bin/env bash

set -Eeuo pipefail

SCRIPT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_ROOT/../lib/jobs.sh"

force=0
stage=""
for argument in "$@"; do
    case "$argument" in
        --force) force=1 ;;
        hpo|training|evaluation|all) stage="$argument" ;;
        *) echo "usage: $0 [--force] {hpo|training|evaluation|all}" >&2; exit 2 ;;
    esac
done
[[ -n "$stage" ]] || { echo "usage: $0 [--force] {hpo|training|evaluation|all}" >&2; exit 2; }

stop_one() {
    local selected_stage="$1"
    local path
    path="$(pid_file_for "$selected_stage" driver)"
    if [[ ! -f "$path" ]]; then
        printf '%s: no driver PID file\n' "$selected_stage"
        return 0
    fi
    if [[ "$(pid_value "$path" uid 2>/dev/null || true)" != "$(id -u)" ]]; then
        printf '%s: refusing PID owned by another user\n' "$selected_stage" >&2
        return 1
    fi
    if ! pid_record_matches_owner "$path"; then
        printf '%s: stale driver PID file; no signal sent\n' "$selected_stage"
        return 0
    fi
    printf '%s: SIGINT process group %s\n' "$selected_stage" "$(pid_value "$path" pgid)"
    signal_pid_record "$path" INT
    local waited=0
    while pid_record_matches_owner "$path" && (( waited < STOP_GRACE_SECONDS )); do
        sleep 1
        ((waited += 1))
    done
    if pid_record_matches_owner "$path"; then
        printf '%s: grace expired; SIGTERM process group %s\n' "$selected_stage" "$(pid_value "$path" pgid)"
        signal_pid_record "$path" TERM
    fi

    # The driver normally propagates termination to its child groups. Inspect
    # child PID records as a second safety net, always ownership-checked.
    shopt -s nullglob
    local child_path
    for child_path in "$PID_ROOT/${selected_stage}_"*.pid; do
        [[ "$child_path" == "$path" ]] && continue
        if [[ "$(pid_value "$child_path" uid 2>/dev/null || true)" == "$(id -u)" ]]; then
            signal_pid_record "$child_path" INT
        fi
    done
    shopt -u nullglob

    if (( force )); then
        printf '%s: --force requested; SIGKILL only for still-live owned groups\n' "$selected_stage"
        signal_pid_record "$path" KILL
        shopt -s nullglob
        for child_path in "$PID_ROOT/${selected_stage}_"*.pid; do
            [[ "$(pid_value "$child_path" uid 2>/dev/null || true)" == "$(id -u)" ]] && signal_pid_record "$child_path" KILL
        done
        shopt -u nullglob
    else
        printf '%s: normal stop completed without SIGKILL\n' "$selected_stage"
    fi
}

if [[ "$stage" == all ]]; then
    stop_one hpo
    stop_one training
    stop_one evaluation
else
    stop_one "$stage"
fi

