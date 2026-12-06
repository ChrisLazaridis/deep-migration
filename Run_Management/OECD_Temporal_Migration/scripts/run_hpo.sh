#!/usr/bin/env bash

set -Eeuo pipefail

SCRIPT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_ROOT/../lib/jobs.sh"

ensure_driver_group "$@"

action="${1:-}"
shift || true
with_neural_hpo=0
while (($#)); do
    case "$1" in
        --with-neural-hpo)
            [[ "$with_neural_hpo" == "0" ]] || die "--with-neural-hpo may only be specified once."
            [[ "$action" != "validate" ]] || die "--with-neural-hpo applies to run or resume."
            with_neural_hpo=1
            ;;
        *) die "unknown HPO option: $1" ;;
    esac
    shift
done
case "$action" in
    validate)
        exec "$SCRIPT_ROOT/validate.sh" hpo
        ;;
    run|resume)
        ;;
    *)
        echo "usage: $0 {validate|run|resume} [--with-neural-hpo]" >&2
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

log_msg hpo driver INFO "starting canonical HPO action=$action config=$CONFIG output_root=$OUTPUT_ROOT physical_gpu=$PHYSICAL_GPU logical_gpu=cuda:0 neural_hpo=$with_neural_hpo host=$(hostname)"
log_msg hpo driver INFO "H1 Random Forest and surge classifier on CPU; H2 optional tower searches; H3 Minakawa 2+1; H4 optional paired Fusion"

"$SCRIPT_ROOT/validate.sh" hpo

# H1: RF is deliberately configured with a CPU runtime copy. The current
# Fusion implementation creates cutoff-specific RF teachers internally; no
# standalone legacy teacher ledger is run.
run_one random_forest random_forest cpu
if ! wait_group hpo random_forest; then
    die "H1 random_forest failed; later HPO stages are not launched"
fi
check_selection random_forest
run_one surge_logistic surge_logistic cpu
if ! wait_group hpo surge_logistic; then
    die "H1 surge_logistic HPO failed; later HPO stages are not launched"
fi
check_selection surge_logistic

if [[ "$with_neural_hpo" == "1" ]]; then
    # Each tower HPO remains separate so Fusion can reuse the selected checkpoints.
    run_one tower_a tower_a cuda:0
    run_one tower_b tower_b cuda:0
    run_one tower_c tower_c cuda:0
    if ! wait_group hpo tower_a tower_b tower_c; then
        die "H2 tower HPO failed; Fusion is not launched"
    fi
    check_selection tower_a
    check_selection tower_b
    check_selection tower_c
fi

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

if [[ "$with_neural_hpo" == "1" ]]; then
    # The paired study still selects rolling and RF distillation independently.
    run_fusion
    if ! wait_group hpo fusion; then
        die "H4 paired Fusion HPO failed"
    fi
    check_selection fusion:rolling
    check_selection fusion:rf_distill
fi

# Python owns selection compatibility and Optuna resume validity.
selection_scope=--mandatory
if [[ "$with_neural_hpo" == "1" ]]; then
    selection_scope=--complete
fi
run_managed_stream hpo selection_registry_audit cpu \
    "$OPS_ROOT/lib/check_selection.py" \
    --output-root "$OUTPUT_ROOT" "$selection_scope" \
    --expected-run-id oecd_temporal_migration

driver_status=0
log_msg hpo driver INFO "canonical HPO complete; mandatory comparison selections are complete (neural_hpo=$with_neural_hpo)"
exit 0
