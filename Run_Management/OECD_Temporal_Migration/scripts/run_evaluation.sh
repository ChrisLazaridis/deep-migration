#!/usr/bin/env bash

set -Eeuo pipefail

SCRIPT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_ROOT/../lib/jobs.sh"

ensure_driver_group "$@"
action="${1:-}"
case "$action" in
    validate)
        exec "$SCRIPT_ROOT/validate.sh" evaluation
        ;;
    run|resume)
        ;;
    *)
        echo "usage: $0 {validate|run|resume}" >&2
        exit 2
        ;;
esac

claim_driver evaluation
LOG_SINK="$(log_file_for evaluation driver)"

stop_and_wait() {
    stop_active_jobs evaluation INT
    sleep "$STOP_GRACE_SECONDS"
    stop_active_jobs evaluation TERM
    local job
    for job in "${!JOB_PIDS[@]}"; do
        wait_job evaluation "$job" || true
    done
}

on_signal() {
    log_msg evaluation driver WARN "driver received termination signal"
    stop_and_wait
    exit 130
}

on_exit() {
    local status="$?"
    local state=failed
    [[ "$status" == 0 ]] && state=completed
    write_status evaluation driver "$state" "$status" "run_id=oecd_temporal_migration; retraining=false"
    release_driver evaluation
}
trap on_signal INT TERM HUP
trap on_exit EXIT

log_msg evaluation driver INFO "starting canonical audit/finalization action=$action config=$CONFIG output_root=$OUTPUT_ROOT host=$(hostname)"
log_msg evaluation driver INFO "evaluation consumes completed rolling artifacts; no retraining"

"$SCRIPT_ROOT/validate.sh" evaluation

cfg="$(make_runtime_config evaluation evaluation cpu)"
[[ -f "$cfg" ]] || die "evaluation runtime config was not created: $cfg"

launch_job evaluation audit cpu "$cfg" \
    -m Evaluation.run_rolling audit \
    --config "$cfg" --output-root "$OUTPUT_ROOT" --data-root "$DATA_ROOT" --device cpu
if ! wait_group evaluation audit; then
    die "rolling audit failed; finalization is not launched"
fi

launch_job evaluation finalize cpu "$cfg" \
    -m Evaluation.run_rolling finalize \
    --config "$cfg" --output-root "$OUTPUT_ROOT" --data-root "$DATA_ROOT" --device cpu
if ! wait_group evaluation finalize; then
    die "rolling finalization failed"
fi

log_msg evaluation driver INFO "canonical rolling audit and finalization complete"
exit 0
