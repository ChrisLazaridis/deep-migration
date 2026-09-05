#!/usr/bin/env bash

set -euo pipefail

JOBS_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$JOBS_ROOT/common.sh"

declare -Ag JOB_PIDS=()

pid_file_for() {
    local stage="$1"
    local job="${2:-driver}"
    printf '%s/%s_%s.pid\n' "$PID_ROOT" "$stage" "$job"
}

status_file_for() {
    local stage="$1"
    local job="$2"
    printf '%s/%s/%s.status\n' "$STATE_ROOT" "$stage" "$job"
}

write_status() {
    local stage="$1"
    local job="$2"
    local state="$3"
    local exit_code="${4:-}"
    local detail="${5:-}"
    local path
    path="$(status_file_for "$stage" "$job")"
    mkdir -p "$(dirname -- "$path")"
    {
        printf 'stage=%s\n' "$stage"
        printf 'job=%s\n' "$job"
        printf 'state=%s\n' "$state"
        printf 'exit_code=%s\n' "$exit_code"
        printf 'updated_at=%s\n' "$(iso_now)"
        printf 'detail=%s\n' "$detail"
    } > "$path"
}

status_value() {
    local stage="$1"
    local job="$2"
    local key="$3"
    local path
    path="$(status_file_for "$stage" "$job")"
    [[ -f "$path" ]] || return 1
    awk -F= -v key="$key" '$1 == key {sub(/^[^=]*=/, ""); print; exit}' "$path"
}

write_pid_record() {
    local path="$1"
    local pid="$2"
    local pgid uid etimes
    pgid="$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' ' || true)"
    uid="$(ps -o uid= -p "$pid" 2>/dev/null | tr -d ' ' || true)"
    etimes="$(ps -o etimes= -p "$pid" 2>/dev/null | tr -d ' ' || true)"
    [[ -n "$pgid" && -n "$uid" && -n "$etimes" ]] || die "cannot inspect PID $pid"
    {
        printf 'pid=%s\n' "$pid"
        printf 'pgid=%s\n' "$pgid"
        printf 'uid=%s\n' "$uid"
        printf 'start_epoch=%s\n' "$(( $(date +%s) - etimes ))"
    } > "$path"
}

pid_value() {
    local path="$1"
    local key="$2"
    awk -F= -v key="$key" '$1 == key {print $2; exit}' "$path"
}

pid_record_matches_owner() {
    local path="$1"
    [[ -f "$path" ]] || return 1
    local pid recorded_pgid recorded_uid recorded_start actual_pgid actual_uid actual_start now
    pid="$(pid_value "$path" pid)"
    recorded_pgid="$(pid_value "$path" pgid)"
    recorded_uid="$(pid_value "$path" uid)"
    recorded_start="$(pid_value "$path" start_epoch)"
    [[ "$pid" =~ ^[0-9]+$ && "$recorded_pgid" =~ ^[0-9]+$ && "$recorded_uid" =~ ^[0-9]+$ ]] || return 1
    kill -0 "$pid" 2>/dev/null || return 1
    actual_pgid="$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' ')"
    actual_uid="$(ps -o uid= -p "$pid" 2>/dev/null | tr -d ' ')"
    [[ "$actual_pgid" == "$recorded_pgid" && "$actual_uid" == "$(id -u)" ]] || return 1
    now="$(date +%s)"
    actual_start="$(( now - $(ps -o etimes= -p "$pid" | tr -d ' ') ))"
    (( actual_start >= recorded_start - 3 && actual_start <= recorded_start + 3 ))
}

claim_driver() {
    local stage="$1"
    local path
    path="$(pid_file_for "$stage" driver)"
    if [[ -f "$path" ]]; then
        if pid_record_matches_owner "$path"; then
            die "stage $stage already has a live driver: PID $(pid_value "$path" pid)"
        fi
        mv -- "$path" "$path.stale.$(date +%s)"
    fi
    write_pid_record "$path" "$$"
    write_status "$stage" driver running "" "command=$0 $*; config=$CONFIG; output_root=$OUTPUT_ROOT; device=$LOGICAL_DEVICE; physical_gpu=$PHYSICAL_GPU; host=$(hostname)"
}

release_driver() {
    local stage="$1"
    local path
    path="$(pid_file_for "$stage" driver)"
    if [[ -f "$path" ]] && pid_record_matches_owner "$path"; then
        rm -f -- "$path"
    fi
}

launch_job() {
    local stage="$1"
    local job="$2"
    local device="$3"
    local runtime_config="$4"
    shift 4
    local log_path
    log_path="$(log_file_for "$stage" "$job")"
    mkdir -p "$(dirname -- "$log_path")" "$JOB_ROOT/$stage/$job"
    write_status "$stage" "$job" pending "" "device=$device config=$runtime_config"
    setsid --wait "$OPS_ROOT/lib/job_exec.sh" \
        "$stage" "$job" "$device" "$runtime_config" "$@" \
        > "$log_path" 2>&1 &
    local pid="$!"
    JOB_PIDS["$job"]="$pid"
    write_pid_record "$(pid_file_for "$stage" "$job")" "$pid"
    log_msg "$stage" driver INFO "launched job=$job pid=$pid device=$device config=$runtime_config"
}

signal_pid_record() {
    local path="$1"
    local signal="$2"
    if ! pid_record_matches_owner "$path"; then
        return 0
    fi
    local pgid
    pgid="$(pid_value "$path" pgid)"
    kill "-$signal" -- "-$pgid" 2>/dev/null || true
}

stop_active_jobs() {
    local stage="$1"
    local signal="${2:-INT}"
    local job path state
    for job in "${!JOB_PIDS[@]}"; do
        state="$(status_value "$stage" "$job" state 2>/dev/null || true)"
        if [[ "$state" != completed && "$state" != failed && "$state" != stopped && "$state" != timeout ]]; then
            path="$(pid_file_for "$stage" "$job")"
            signal_pid_record "$path" "$signal"
        fi
    done
}

wait_job() {
    local stage="$1"
    local job="$2"
    local pid="${JOB_PIDS[$job]:-}"
    [[ -n "$pid" ]] || return 1
    local status
    set +e
    wait "$pid"
    status="$?"
    set -e
    if [[ "$status" -ne 0 ]]; then
        log_msg "$stage" driver ERROR "job=$job exited status=$status"
        return "$status"
    fi
    log_msg "$stage" driver INFO "job=$job completed"
    return 0
}

wait_group() {
    local stage="$1"
    shift
    local -a jobs=("$@")
    local complete failed job state
    while true; do
        complete=0
        failed=0
        for job in "${jobs[@]}"; do
            state="$(status_value "$stage" "$job" state 2>/dev/null || true)"
            case "$state" in
                completed) ((complete += 1)) ;;
                failed|stopped|timeout) ((failed += 1)); ((complete += 1)) ;;
            esac
        done
        if (( failed > 0 )); then
            log_msg "$stage" driver ERROR "a parallel job failed; stopping remaining jobs"
            stop_active_jobs "$stage" INT
            sleep "$STOP_GRACE_SECONDS"
            stop_active_jobs "$stage" TERM
            break
        fi
        (( complete == ${#jobs[@]} )) && break
        sleep 2
    done
    local overall=0
    for job in "${jobs[@]}"; do
        wait_job "$stage" "$job" || overall=1
    done
    return "$overall"
}

