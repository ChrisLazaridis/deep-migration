#!/usr/bin/env bash

set -Eeuo pipefail

SCRIPT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_ROOT/../lib/jobs.sh"

ensure_driver_group "$@"
action="${1:-}"
case "$action" in
    validate)
        exec "$SCRIPT_ROOT/validate.sh" training
        ;;
    run|resume)
        ;;
    *)
        echo "usage: $0 {validate|run|resume}" >&2
        exit 2
        ;;
esac

claim_driver training
LOG_SINK="$(log_file_for training driver)"

stop_and_wait() {
    stop_active_jobs training INT
    sleep "$STOP_GRACE_SECONDS"
    stop_active_jobs training TERM
    local job
    for job in "${!JOB_PIDS[@]}"; do
        wait_job training "$job" || true
    done
}

on_signal() {
    log_msg training driver WARN "driver received termination signal"
    stop_and_wait
    exit 130
}

on_exit() {
    local status="$?"
    local state=failed
    [[ "$status" == 0 ]] && state=completed
    write_status training driver "$state" "$status" "run_id=oecd_temporal_migration; chronology=fresh_target_local_fit_predict_reveal"
    release_driver training
}
trap on_signal INT TERM HUP
trap on_exit EXIT

log_msg training driver INFO "starting canonical rolling training action=$action config=$CONFIG output_root=$OUTPUT_ROOT physical_gpu=$PHYSICAL_GPU logical_device=cuda:0 host=$(hostname)"
log_msg training driver INFO "training means fresh annual fitting plus prediction/reveal; Python owns chronological barriers"

"$SCRIPT_ROOT/validate.sh" training

cfg="$JOB_ROOT/training/rolling/runtime_config.json"
mkdir -p "$(dirname -- "$cfg")"
make_runtime_config training rolling cuda:0 >/dev/null
launch_job training rolling cuda:0 "$cfg" \
    -m Evaluation.run_rolling run \
    --config "$cfg" --output-root "$OUTPUT_ROOT" --data-root "$DATA_ROOT" --device cuda:0
if ! wait_group training rolling; then
    die "canonical rolling run failed; completed terminal units are retained"
fi

log_msg training driver INFO "canonical rolling training/prediction/reveal run complete"
exit 0

