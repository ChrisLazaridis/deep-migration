#!/usr/bin/env bash

set -Eeuo pipefail

SCRIPT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_ROOT/../../.." && pwd)"
TEST_BASE="$PROJECT_ROOT/.runtime/oecd_temporal_migration/tests"
mkdir -p "$TEST_BASE"
TEST_ROOT="$(mktemp -d "$TEST_BASE/hpo_runner.XXXXXX")"
trap 'rm -rf -- "$TEST_ROOT"' EXIT

mkdir -p "$TEST_ROOT/scripts" "$TEST_ROOT/lib" "$TEST_ROOT/ops"
cp "$SCRIPT_ROOT/run_hpo.sh" "$TEST_ROOT/scripts/run_hpo.sh"
cp "$SCRIPT_ROOT/resume.sh" "$TEST_ROOT/scripts/resume.sh"
cat > "$TEST_ROOT/scripts/validate.sh" <<'EOF'
#!/usr/bin/env bash
exit 0
EOF
chmod +x "$TEST_ROOT/scripts/validate.sh"
cat > "$TEST_ROOT/lib/jobs.sh" <<'EOF'
set -Eeuo pipefail

ensure_driver_group() { return 0; }
claim_driver() { return 0; }
release_driver() { return 0; }
write_status() { return 0; }
stop_active_jobs() { return 0; }
wait_job() { return 0; }
log_file_for() { printf '%s/%s-%s.log\n' "$TEST_ROOT" "$1" "$2"; }
log_msg() { printf 'LOG %s\n' "$*"; }
make_runtime_config() {
    local stage="$1" job="$2"
    mkdir -p "$JOB_ROOT/$stage/$job"
    : > "$JOB_ROOT/$stage/$job/runtime_config.json"
    printf '%s\n' "$JOB_ROOT/$stage/$job/runtime_config.json"
}
launch_job() { printf 'LAUNCH %s\n' "$*" >> "$TRACE"; }
wait_group() { printf 'WAIT %s\n' "$*" >> "$TRACE"; }
run_managed_stream() { printf 'MANAGED %s\n' "$*" >> "$TRACE"; }
die() { echo "ERROR: $*" >&2; return 1; }
EOF
cat > "$TEST_ROOT/scripts/run_evaluation.sh" <<'EOF'
#!/usr/bin/env bash
printf 'evaluation %s\n' "$*"
EOF
cat > "$TEST_ROOT/scripts/run_training.sh" <<'EOF'
#!/usr/bin/env bash
printf 'training %s\n' "$*"
EOF
chmod +x "$TEST_ROOT/scripts/run_evaluation.sh" "$TEST_ROOT/scripts/run_training.sh"

export TEST_ROOT TRACE="$TEST_ROOT/trace.txt" JOB_ROOT="$TEST_ROOT/jobs"
export OUTPUT_ROOT="$TEST_ROOT/results" LOG_ROOT="$TEST_ROOT/logs"
export OPS_ROOT="$TEST_ROOT/ops" PROJECT_ROOT TMP_ROOT="$TEST_ROOT/runtime"
export CONFIG="$TEST_ROOT/config.json"
export PHYSICAL_GPU=0

bash "$TEST_ROOT/scripts/run_hpo.sh" run > "$TEST_ROOT/default.out"
rg -Fq 'LAUNCH hpo random_forest cpu' "$TRACE" || die "default run omitted Random Forest HPO"
rg -Fq 'LAUNCH hpo surge_logistic cpu' "$TRACE" || die "default run omitted surge classifier HPO"
rg -Fq 'LAUNCH hpo minakawa_ggae_gravity cuda:0' "$TRACE" || die "default run omitted Minakawa HPO"
! rg -Fq 'LAUNCH hpo tower_a cuda:0' "$TRACE" || die "default run launched optional tower HPO"
! rg -Fq 'LAUNCH hpo fusion cuda:0' "$TRACE" || die "default run launched optional Fusion HPO"
rg -Fq -- '--mandatory' "$TRACE" || die "default run omitted mandatory selection audit"

: > "$TRACE"
bash "$TEST_ROOT/scripts/run_hpo.sh" resume --with-neural-hpo > "$TEST_ROOT/neural.out"
rg -Fq 'LAUNCH hpo tower_a cuda:0' "$TRACE" || die "neural HPO resume omitted Tower A"
rg -Fq 'LAUNCH hpo tower_b cuda:0' "$TRACE" || die "neural HPO resume omitted Tower B"
rg -Fq 'LAUNCH hpo tower_c cuda:0' "$TRACE" || die "neural HPO resume omitted Tower C"
rg -Fq 'LAUNCH hpo fusion cuda:0' "$TRACE" || die "neural HPO resume omitted paired Fusion"
rg -Fq -- '--complete' "$TRACE" || die "neural HPO resume omitted complete selection audit"

mkdir -p "$TEST_ROOT/resume-probe"
cp "$TEST_ROOT/scripts/resume.sh" "$TEST_ROOT/resume-probe/resume.sh"
cat > "$TEST_ROOT/resume-probe/run_hpo.sh" <<'EOF'
#!/usr/bin/env bash
printf 'resume %s\n' "$*"
EOF
chmod +x "$TEST_ROOT/resume-probe/run_hpo.sh"
resume_output="$(bash "$TEST_ROOT/resume-probe/resume.sh" hpo --with-neural-hpo)"
[[ "$resume_output" == *"resume --with-neural-hpo"* ]] || \
    die "resume wrapper dropped neural HPO option"

printf '%s\n' 'HPO defaults, optional neural searches, and resume flags passed'
