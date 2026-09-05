#!/usr/bin/env bash

# One operator environment for the current methodology_v2 commands.
# Scientific code receives absolute runtime-config copies made under TMP_ROOT;
# this file is not a source of scientific identity or provenance.

set -euo pipefail

RUN_MANAGEMENT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd -- "$RUN_MANAGEMENT_ROOT/../.." && pwd)}"
CODE_ROOT="${CODE_ROOT:-$PROJECT_ROOT/Code}"
CONFIG="${CONFIG:-$CODE_ROOT/configs/oecd_methodology.json}"
DATA_ROOT="${DATA_ROOT:-$CODE_ROOT/Graph_data}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$PROJECT_ROOT/Results/oecd_temporal_migration}"
EXECUTION_BACKEND="${EXECUTION_BACKEND:-local}"
PYTHON_BIN="${PYTHON_BIN:-python}"
IMAGE="${IMAGE:-}"
CONTAINER_PYTHON="${CONTAINER_PYTHON:-}"

case "$EXECUTION_BACKEND" in
    local|singularity) ;;
    *)
        echo "ERROR: EXECUTION_BACKEND must be local or singularity: $EXECUTION_BACKEND" >&2
        return 1 2>/dev/null || exit 1
        ;;
esac

# Physical placement is an operator concern. Inside a correctly masked
# Singularity process the selected physical GPU is logical cuda:0.
PHYSICAL_GPU="${PHYSICAL_GPU:-0}"
LOGICAL_DEVICE="${LOGICAL_DEVICE:-cuda:0}"

TMP_ROOT="${TMP_ROOT:-${OECD_MIGRATION_TMP_ROOT:-${TMPDIR:-$PROJECT_ROOT/.runtime/oecd_temporal_migration}}}"
if [[ "$TMP_ROOT" != /* ]]; then
    TMP_ROOT="$PROJECT_ROOT/$TMP_ROOT"
fi
[[ "$TMP_ROOT" == "/" ]] || TMP_ROOT="${TMP_ROOT%/}"

OPS_ROOT="${OPS_ROOT:-$RUN_MANAGEMENT_ROOT}"
LOG_ROOT="${LOG_ROOT:-$TMP_ROOT/logs}"
PID_ROOT="${PID_ROOT:-$TMP_ROOT/pids}"
STATE_ROOT="${STATE_ROOT:-$TMP_ROOT/state}"
JOB_ROOT="${JOB_ROOT:-$TMP_ROOT/jobs}"

TMPDIR="$TMP_ROOT/session"
TMP="$TMPDIR"
TEMP="$TMPDIR"
OECD_MIGRATION_TMP_ROOT="$TMP_ROOT"
XDG_CACHE_HOME="${XDG_CACHE_HOME:-$TMP_ROOT/xdg-cache}"
TORCH_HOME="${TORCH_HOME:-$TMP_ROOT/torch-cache}"
MPLCONFIGDIR="${MPLCONFIGDIR:-$TMP_ROOT/matplotlib}"
NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-$TMP_ROOT/numba}"
CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$TMP_ROOT/cuda-cache}"
JOBLIB_TEMP_FOLDER="${JOBLIB_TEMP_FOLDER:-$TMP_ROOT/joblib}"
SINGULARITY_CACHEDIR="$TMP_ROOT/singularity-cache"
SINGULARITY_TMPDIR="$TMP_ROOT/singularity-tmp"
APPTAINER_CACHEDIR="$SINGULARITY_CACHEDIR"
APPTAINER_TMPDIR="$SINGULARITY_TMPDIR"

# Canonical cuBLAS policy for deterministic CUDA jobs. CPU-only container
# calls remain CUDA-neutral because common.sh passes this only for CUDA jobs.
CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
if [[ "$CUBLAS_WORKSPACE_CONFIG" != ":4096:8" ]]; then
    echo "ERROR: CUBLAS_WORKSPACE_CONFIG must be :4096:8 for canonical jobs." >&2
    return 1 2>/dev/null || exit 1
fi
export CUBLAS_WORKSPACE_CONFIG

for managed_path in "$LOG_ROOT" "$PID_ROOT" "$STATE_ROOT" "$JOB_ROOT" \
    "$TMPDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$MPLCONFIGDIR" \
    "$NUMBA_CACHE_DIR" "$CUDA_CACHE_PATH" "$JOBLIB_TEMP_FOLDER"; do
    case "$managed_path" in
        "$TMP_ROOT"|"$TMP_ROOT"/*) ;;
        *)
            echo "ERROR: runtime path must be below TMP_ROOT=$TMP_ROOT: $managed_path" >&2
            return 1 2>/dev/null || exit 1
            ;;
    esac
done

export RUN_MANAGEMENT_ROOT PROJECT_ROOT CODE_ROOT CONFIG IMAGE DATA_ROOT OUTPUT_ROOT
export EXECUTION_BACKEND PYTHON_BIN CONTAINER_PYTHON
export PHYSICAL_GPU LOGICAL_DEVICE TMP_ROOT OPS_ROOT LOG_ROOT PID_ROOT STATE_ROOT JOB_ROOT
export TMPDIR TMP TEMP OECD_MIGRATION_TMP_ROOT
export XDG_CACHE_HOME TORCH_HOME MPLCONFIGDIR NUMBA_CACHE_DIR CUDA_CACHE_PATH JOBLIB_TEMP_FOLDER
export SINGULARITY_CACHEDIR SINGULARITY_TMPDIR
export APPTAINER_CACHEDIR APPTAINER_TMPDIR
export PYTHONPATH="$CODE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1

STOP_GRACE_SECONDS="${STOP_GRACE_SECONDS:-30}"
export STOP_GRACE_SECONDS

mkdir -p \
    "$LOG_ROOT" "$LOG_ROOT/hpo" "$LOG_ROOT/training" "$LOG_ROOT/evaluation" \
    "$PID_ROOT" "$STATE_ROOT" "$STATE_ROOT/hpo" "$STATE_ROOT/training" \
    "$STATE_ROOT/evaluation" "$TMP_ROOT" "$JOB_ROOT" \
    "$TMPDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$MPLCONFIGDIR" \
    "$NUMBA_CACHE_DIR" "$CUDA_CACHE_PATH" "$JOBLIB_TEMP_FOLDER" \
    "$SINGULARITY_CACHEDIR" "$SINGULARITY_TMPDIR"
