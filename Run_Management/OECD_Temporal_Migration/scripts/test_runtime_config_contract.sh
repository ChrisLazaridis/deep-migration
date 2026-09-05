#!/usr/bin/env bash

set -Eeuo pipefail

SCRIPT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_ROOT/../../.." && pwd)"
TEST_BASE="${TMP_ROOT:-${OECD_MIGRATION_TMP_ROOT:-${TMPDIR:-$PROJECT_ROOT/.runtime/oecd_temporal_migration}}}"
mkdir -p "$TEST_BASE"
TEST_ROOT="$(mktemp -d "$TEST_BASE/runtime_config_contract.XXXXXX")"
trap 'rm -rf -- "$TEST_ROOT"' EXIT

(
    unset EXECUTION_BACKEND PYTHON_BIN PHYSICAL_GPU LOGICAL_DEVICE
    unset TMP_ROOT OECD_MIGRATION_TMP_ROOT TMPDIR LOG_ROOT PID_ROOT STATE_ROOT JOB_ROOT
    unset CONFIG DATA_ROOT OUTPUT_ROOT
    export PROJECT_ROOT
    export TMP_ROOT="$TEST_ROOT/defaults"
    export OECD_MIGRATION_TMP_ROOT="$TEST_ROOT/legacy"
    export TMPDIR="$TEST_ROOT/system"
    source "$SCRIPT_ROOT/../lib/common.sh"
    [[ "$EXECUTION_BACKEND" == local ]] || die "local backend is not the default"
    [[ "$PYTHON_BIN" == python ]] || die "python is not the default local executable"
    [[ "$PHYSICAL_GPU" == 0 ]] || die "physical GPU 0 is not the default"
    [[ "$LOG_ROOT" == "$TMP_ROOT/logs" ]] || die "log root escaped TMP_ROOT"
    [[ "$PID_ROOT" == "$TMP_ROOT/pids" ]] || die "PID root escaped TMP_ROOT"
    [[ "$STATE_ROOT" == "$TMP_ROOT/state" ]] || die "state root escaped TMP_ROOT"
    [[ "$JOB_ROOT" == "$TMP_ROOT/jobs" ]] || die "job root escaped TMP_ROOT"
)

export PROJECT_ROOT
export TMP_ROOT="$TEST_ROOT/runtime"
export CONFIG="$TMP_ROOT/config.json"
export DATA_ROOT="$TMP_ROOT/data"
export OUTPUT_ROOT="$TMP_ROOT/output"
export LOG_ROOT="$TMP_ROOT/logs"
export PID_ROOT="$TMP_ROOT/pids"
export STATE_ROOT="$TMP_ROOT/state"

source "$SCRIPT_ROOT/../lib/common.sh"

managed_python runtime_config_contract setup cpu -c '
from pathlib import Path
import sys

Path(sys.argv[1]).write_text("{}\n", encoding="utf-8")
' "$CONFIG"

assert_config() {
    local stage="$1"
    local job="$2"
    local device="$3"
    local cfg expected

    cfg="$(make_runtime_config "$stage" "$job" "$device")"
    expected="$JOB_ROOT/$stage/$job/runtime_config.json"
    [[ "$cfg" == "$expected" ]] || {
        printf 'wrong runtime-config path for %s/%s: %s != %s\n' \
            "$stage" "$job" "$cfg" "$expected" >&2
        return 1
    }
    [[ -f "$cfg" ]] || die "runtime config was not created: $cfg"

    managed_python "$stage" "$job" cpu -c '
import json
from pathlib import Path
import sys

path, data_root, output_root, device = sys.argv[1:]
payload = json.loads(Path(path).read_text(encoding="utf-8"))
assert payload["data_root"] == data_root
assert payload["output_root"] == output_root
assert payload["device"] == device
print(path)
' "$cfg" "$DATA_ROOT" "$OUTPUT_ROOT" "$device"
}

assert_config training rolling cuda:0
assert_config evaluation evaluation cpu
assert_config hpo random_forest cpu
assert_config validate preflight_evaluation cpu

printf '%s\n' 'runtime config contract passed for training, evaluation, HPO, and validation'
