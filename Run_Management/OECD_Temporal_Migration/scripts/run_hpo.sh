#!/usr/bin/env bash

set -Eeuo pipefail

SCRIPT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_ROOT/../lib/jobs.sh"

ensure_driver_group "$@"

action="${1:-}"
case "$action" in
    validate)
        exec "$SCRIPT_ROOT/validate.sh" hpo
        ;;
    run|resume)
        ;;
    *)
        echo "usage: $0 {validate|run|resume}" >&2
        exit 2
        ;;
esac

claim_driver hpo
LOG_SINK="$(log_file_for hpo driver)"
driver_status=1

stop_and_wait() {
    stop_active_jobs hpo INT
    sleep "$STOP_GRACE_SECONDS"
    stop_active_jobs hpo TERM
    local job
    for job in "${!JOB_PIDS[@]}"; do
        wait_job hpo "$job" || true
    done
}

on_signal() {
    log_msg hpo driver WARN "driver received termination signal"
    stop_and_wait
    exit 130
}

on_exit() {
    local status="$?"
    local state=failed
    [[ "$status" == 0 ]] && state=completed
    write_status hpo driver "$state" "$status" "run_id=oecd_temporal_migration"
    release_driver hpo
}
trap on_signal INT TERM HUP
trap on_exit EXIT

check_selection() {
    local key="${1:-}"
    local label="selection_${key//:/_}"
    run_managed_stream hpo "$label" cpu \
        "$OPS_ROOT/lib/check_selection.py" \
        --output-root "$OUTPUT_ROOT" --key "$key" \
        --expected-run-id oecd_temporal_migration
}

run_one() {
    local job="$1"
    local family="$2"
    local device="$3"
    local cfg="$JOB_ROOT/hpo/$job/runtime_config.json"
    mkdir -p "$(dirname -- "$cfg")"
    make_runtime_config hpo "$job" "$device" >/dev/null
    launch_job hpo "$job" "$device" "$cfg" \
        -m Tuning.run_hpo "$family" run --config "$cfg"
}

run_fusion() {
    local cfg="$JOB_ROOT/hpo/fusion/runtime_config.json"
    mkdir -p "$(dirname -- "$cfg")"
    make_runtime_config hpo fusion cuda:0 >/dev/null
    launch_job hpo fusion cuda:0 "$cfg" \
        -m Tuning.run_fusion_hpo run --config "$cfg"
}

log_msg hpo driver INFO "starting canonical HPO action=$action config=$CONFIG output_root=$OUTPUT_ROOT physical_gpu=$PHYSICAL_GPU logical_gpu=cuda:0 host=$(hostname)"
log_msg hpo driver INFO "H1 random_forest CPU first; H2 tower_a/tower_b/tower_c concurrent; H3 Minakawa 2+1; H4 paired Fusion"

"$SCRIPT_ROOT/validate.sh" hpo

# H1: RF is deliberately configured with a CPU runtime copy. The current
# Fusion implementation creates cutoff-specific RF teachers internally; no
# standalone legacy teacher ledger is run.
run_one random_forest random_forest cpu
if ! wait_group hpo random_forest; then
    die "H1 random_forest failed; later HPO stages are not launched"
fi
check_selection random_forest

# H2: all three neural towers share the inherited configured GPU mask and
# receive isolated temporary directories and process groups.
run_one tower_a tower_a cuda:0
run_one tower_b tower_b cuda:0
run_one tower_c tower_c cuda:0
if ! wait_group hpo tower_a tower_b tower_c; then
    die "H2 tower HPO failed; Fusion is not launched"
fi
check_selection tower_a
check_selection tower_b
check_selection tower_c

# H3: deterministic 2+1 GPU order chosen to match the requested default.
run_one minakawa_ggae_gravity minakawa_ggae_gravity cuda:0
run_one minakawa_mlp_paper minakawa_mlp_paper cuda:0
if ! wait_group hpo minakawa_ggae_gravity minakawa_mlp_paper; then
    die "H3 first Minakawa pair failed"
fi
run_one minakawa_mlp_rich minakawa_mlp_rich cuda:0
if ! wait_group hpo minakawa_mlp_rich; then
    die "H3 minakawa_mlp_rich failed"
fi
check_selection minakawa_ggae_gravity
check_selection minakawa_mlp_paper
check_selection minakawa_mlp_rich

# H4: current paired Fusion CLI; both conditions are produced by one study.
run_fusion
if ! wait_group hpo fusion; then
    die "H4 paired Fusion HPO failed"
fi
check_selection fusion:rolling
check_selection fusion:rf_distill

# H5: complete registry is the only completion criterion.  Python owns
# Optuna/study resume validity; shell never edits study state.
run_managed_stream hpo selection_registry_audit cpu \
    "$OPS_ROOT/lib/check_selection.py" \
    --output-root "$OUTPUT_ROOT" --complete \
    --expected-run-id oecd_temporal_migration

driver_status=0
log_msg hpo driver INFO "canonical HPO complete; selection registry is complete"
exit 0
