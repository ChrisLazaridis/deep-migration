#!/usr/bin/env bash

set -Eeuo pipefail

SCRIPT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_ROOT/../lib/common.sh"

stage="${1:-}"
case "$stage" in
    hpo|training|evaluation) ;;
    *) echo "usage: $0 {hpo|training|evaluation}" >&2; exit 2 ;;
esac

[[ -d "$PROJECT_ROOT" && -d "$CODE_ROOT" && -d "$DATA_ROOT" ]] || die "project, code, or graph-data root is missing"
[[ -f "$CONFIG" ]] || die "config is missing: $CONFIG"
if [[ "$EXECUTION_BACKEND" == singularity ]]; then
    [[ -f "$IMAGE" || -d "$IMAGE" ]] || die "Singularity image is missing: $IMAGE"
    command -v singularity >/dev/null 2>&1 || die "singularity is unavailable"
    [[ -n "$CONTAINER_PYTHON" ]] || die "CONTAINER_PYTHON is required for Singularity execution"
else
    if [[ "$PYTHON_BIN" == */* ]]; then
        [[ -x "$PYTHON_BIN" ]] || die "configured PYTHON_BIN is not executable: $PYTHON_BIN"
    else
        command -v "$PYTHON_BIN" >/dev/null 2>&1 || die "configured PYTHON_BIN is unavailable: $PYTHON_BIN"
    fi
fi
command -v setsid >/dev/null 2>&1 || die "setsid is unavailable"
# Creating the intended empty output directory is an operational writability
# check only; no scientific artifact is created here.
mkdir -p "$OUTPUT_ROOT"

requested_device=cpu
container_device=cpu
if [[ "$stage" != evaluation ]]; then
    requested_device=cuda:0
    container_device=cuda:0
fi

LOG_SINK="$(log_file_for "$stage" driver)"
job="preflight_$stage"
runtime_config="$JOB_ROOT/validate/$job/runtime_config.json"
mkdir -p "$(dirname -- "$runtime_config")"
make_runtime_config validate "$job" "$requested_device" >/dev/null

log_msg "$stage" driver INFO "preflight command=$0 $stage config=$runtime_config output_root=$OUTPUT_ROOT requested_device=$requested_device physical_gpu=$PHYSICAL_GPU logical_device=$requested_device host=$(hostname)"
set +e
run_managed_stream "$stage" "$job" "$container_device" \
    "$OPS_ROOT/lib/preflight.py" \
    --stage "$stage" \
    --config "$runtime_config" \
    --data-root "$DATA_ROOT" \
    --output-root "$OUTPUT_ROOT" \
    --device "$requested_device"
status="$?"
set -e
if [[ "$status" -ne 0 ]]; then
    log_msg "$stage" driver ERROR "preflight blocked exit_code=$status"
    exit "$status"
fi
log_msg "$stage" driver INFO "preflight passed"
