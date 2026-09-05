#!/usr/bin/env bash

set -Eeuo pipefail

JOB_ROOT_SCRIPT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$JOB_ROOT_SCRIPT/common.sh"
source "$JOB_ROOT_SCRIPT/jobs.sh"

[[ $# -ge 5 ]] || die "usage: job_exec.sh STAGE JOB DEVICE CONFIG COMMAND..."
stage="$1"
job="$2"
device="$3"
runtime_config="$4"
shift 4

stop_requested=0
on_signal() {
    stop_requested=1
    log_msg "$stage" "$job" WARN "received termination signal"
    exit 130
}
on_exit() {
    local status="$?"
    local state=failed
    local level=ERROR
    if (( stop_requested )) || [[ "$status" == 130 || "$status" == 143 ]]; then
        state=stopped
    elif [[ "$status" == 0 ]]; then
        state=completed
        level=INFO
    fi
    write_status "$stage" "$job" "$state" "$status" "device=$device config=$runtime_config"
    log_msg "$stage" "$job" "$level" "finished state=$state exit_code=$status"
}
trap on_signal INT TERM HUP
trap on_exit EXIT

write_status "$stage" "$job" running "" "pid=$$ pgid=$(ps -o pgid= -p $$ | tr -d ' ') device=$device config=$runtime_config"
log_msg "$stage" "$job" INFO "starting command=$* config=$runtime_config device=$device logical_device=$device physical_gpu=$PHYSICAL_GPU host=$(hostname)"

set +e
run_managed_stream "$stage" "$job" "$device" "$@"
status="$?"
set -e
exit "$status"
