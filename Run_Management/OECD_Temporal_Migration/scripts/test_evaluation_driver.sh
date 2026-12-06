#!/usr/bin/env bash

set -Eeuo pipefail

SCRIPT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_ROOT/../../.." && pwd)"
TEST_BASE="$PROJECT_ROOT/.runtime/oecd_temporal_migration/tests"
mkdir -p "$TEST_BASE"
TEST_ROOT="$(mktemp -d "$TEST_BASE/evaluation_driver.XXXXXX")"
trap 'rm -rf -- "$TEST_ROOT"' EXIT

export PROJECT_ROOT
export TMP_ROOT="$TEST_ROOT/runtime"
export DGX_ENV_FILE="$TEST_ROOT/no-dgx-policy"
export CONFIG="$TMP_ROOT/config.json"
export DATA_ROOT="$TMP_ROOT/data"
export OUTPUT_ROOT="$TMP_ROOT/output"
export LOG_ROOT="$TMP_ROOT/logs"
export PID_ROOT="$TMP_ROOT/pids"
export STATE_ROOT="$TMP_ROOT/state"

source "$SCRIPT_ROOT/../lib/common.sh"

managed_python evaluation_fixture fixture cpu \
    "$CODE_ROOT/tests/build_bounded_rolling_fixture.py" \
    --config "$CONFIG" --data-root "$DATA_ROOT" --output-root "$OUTPUT_ROOT"

bash "$SCRIPT_ROOT/run_evaluation.sh" run

cfg="$JOB_ROOT/evaluation/evaluation/runtime_config.json"
[[ -f "$cfg" ]] || die "evaluation driver did not retain its runtime config: $cfg"
[[ -f "$OUTPUT_ROOT/ROLLING_COMPLETION_AUDIT.json" ]] || \
    die "bounded evaluation audit artifact is missing"
[[ -f "$OUTPUT_ROOT/ROLLING_FINALIZATION.json" ]] || \
    die "bounded evaluation finalization artifact is missing"

managed_python evaluation_driver_verify verify cpu -c '
from pathlib import Path
import sys

config, audit_log, finalize_log = map(Path, sys.argv[1:])
for path in (audit_log, finalize_log):
    text = path.read_text(encoding="utf-8")
    assert f"config={config}" in text, path
' "$cfg" "$LOG_ROOT/evaluation/audit.log" "$LOG_ROOT/evaluation/finalize.log"

scored="$OUTPUT_ROOT/predictions/random_forest/default/seed101/2001.parquet"
[[ -f "$scored" ]] || die "bounded scored artifact is missing: $scored"
managed_python evaluation_fixture_corrupt corrupt cpu -c '
from pathlib import Path
import sys

path = Path(sys.argv[1])
path.write_bytes(path.read_bytes() + b"\nintentional corruption")
' "$scored"

set +e
audit_output="$(managed_python evaluation_corrupt_audit audit cpu \
    -m Evaluation.run_rolling audit --config "$cfg" \
    --output-root "$OUTPUT_ROOT" --data-root "$DATA_ROOT" --device cpu 2>&1)"
audit_status="$?"
finalize_output="$(managed_python evaluation_corrupt_finalize finalize cpu \
    -m Evaluation.run_rolling finalize --config "$cfg" \
    --output-root "$OUTPUT_ROOT" --data-root "$DATA_ROOT" --device cpu 2>&1)"
finalize_status="$?"
set -e

printf '%s\n' "$audit_output" "$finalize_output"
(( audit_status != 0 )) || die "corrupted scored artifact was accepted by audit"
(( finalize_status != 0 )) || die "corrupted scored artifact was accepted by finalization"
printf '%s\n' 'bounded evaluation driver, audit, finalize, and fail-closed corruption checks passed'
