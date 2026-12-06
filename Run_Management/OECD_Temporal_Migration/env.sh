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
DEFAULT_EXPERIMENT_TAG="concat"
EXPERIMENT_TAG="${EXPERIMENT_TAG:-$DEFAULT_EXPERIMENT_TAG}"
if [[ ! "$EXPERIMENT_TAG" =~ ^[a-z0-9_-]+$ ]]; then
    echo "ERROR: EXPERIMENT_TAG must contain only lowercase letters, digits, '_' or '-'." >&2
    return 1 2>/dev/null || exit 1
fi
OUTPUT_ROOT="${OUTPUT_ROOT:-$PROJECT_ROOT/Results/oecd_temporal_migration/$EXPERIMENT_TAG}"
EXECUTION_BACKEND="${EXECUTION_BACKEND:-local}"
PYTHON_BIN="${PYTHON_BIN:-python}"
IMAGE="${IMAGE:-}"
CONTAINER_PYTHON="${CONTAINER_PYTHON:-}"
DGX_ENV_FILE="${DGX_ENV_FILE:-$RUN_MANAGEMENT_ROOT/.env.dgx-gpu}"

if [[ -f "$DGX_ENV_FILE" ]]; then
    # This ignored host-only file keeps cluster allocation identifiers out of Git.
    source "$DGX_ENV_FILE"
    DGX_GPU_UUID="${CUDA_VISIBLE_DEVICES:-}"
    if [[ ! "$DGX_GPU_UUID" =~ ^GPU-[[:xdigit:]]{8}-[[:xdigit:]]{4}-[[:xdigit:]]{4}-[[:xdigit:]]{4}-[[:xdigit:]]{12}$ ]]; then
        echo "ERROR: DGX CUDA_VISIBLE_DEVICES must contain one GPU UUID." >&2
        return 1 2>/dev/null || exit 1
    fi
    for policy_name in \
        SINGULARITYENV_CUDA_VISIBLE_DEVICES \
        APPTAINERENV_CUDA_VISIBLE_DEVICES NVIDIA_VISIBLE_DEVICES; do
        if [[ "${!policy_name:-}" != "$DGX_GPU_UUID" ]]; then
            echo "ERROR: $policy_name must match CUDA_VISIBLE_DEVICES from $DGX_ENV_FILE." >&2
            return 1 2>/dev/null || exit 1
        fi
    done
    for policy_name in CUDA_DEVICE_ORDER SINGULARITYENV_CUDA_DEVICE_ORDER APPTAINERENV_CUDA_DEVICE_ORDER; do
        if [[ "${!policy_name:-}" != "PCI_BUS_ID" ]]; then
            echo "ERROR: $policy_name must be PCI_BUS_ID in $DGX_ENV_FILE." >&2
            return 1 2>/dev/null || exit 1
        fi
    done
    DGX_GPU_POLICY=1
    PHYSICAL_GPU="$DGX_GPU_UUID"
else
    DGX_GPU_POLICY=0
    PHYSICAL_GPU="${PHYSICAL_GPU:-0}"
fi

case "$EXECUTION_BACKEND" in
    local|singularity) ;;
    *)
        echo "ERROR: EXECUTION_BACKEND must be local or singularity: $EXECUTION_BACKEND" >&2
        return 1 2>/dev/null || exit 1
        ;;
esac

# Inside a correctly masked process the selected physical GPU is logical cuda:0.
LOGICAL_DEVICE="${LOGICAL_DEVICE:-cuda:0}"

TMP_ROOT="${TMP_ROOT:-${OECD_MIGRATION_TMP_ROOT:-$PROJECT_ROOT/.runtime/oecd_temporal_migration/$EXPERIMENT_TAG}}"
PROJECT_ROOT="$(realpath -m -- "$PROJECT_ROOT")"
if [[ "$TMP_ROOT" != /* ]]; then
    TMP_ROOT="$PROJECT_ROOT/$TMP_ROOT"
fi
TMP_ROOT="$(realpath -m -- "$TMP_ROOT")"
case "$TMP_ROOT" in
    "$PROJECT_ROOT"/*) ;;
    *)
        echo "ERROR: TMP_ROOT must be a child of PROJECT_ROOT=$PROJECT_ROOT: $TMP_ROOT" >&2
        return 1 2>/dev/null || exit 1
        ;;
esac
[[ "$TMP_ROOT" == "/" ]] || TMP_ROOT="${TMP_ROOT%/}"
mkdir -p "$TMP_ROOT"

OPS_ROOT="${OPS_ROOT:-$RUN_MANAGEMENT_ROOT}"
LOG_ROOT="${LOG_ROOT:-$TMP_ROOT/logs}"
PID_ROOT="${PID_ROOT:-$TMP_ROOT/pids}"
STATE_ROOT="${STATE_ROOT:-$TMP_ROOT/state}"
JOB_ROOT="${JOB_ROOT:-$TMP_ROOT/jobs}"

TMPDIR="$TMP_ROOT/session"
TMP="$TMPDIR"
TEMP="$TMPDIR"
OECD_MIGRATION_TMP_ROOT="$TMP_ROOT"
XDG_CACHE_HOME="$TMP_ROOT/xdg-cache"
TORCH_HOME="$TMP_ROOT/torch-cache"
MPLCONFIGDIR="$TMP_ROOT/matplotlib"
NUMBA_CACHE_DIR="$TMP_ROOT/numba"
CUDA_CACHE_PATH="$TMP_ROOT/cuda-cache"
JOBLIB_TEMP_FOLDER="$TMP_ROOT/joblib"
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
    managed_path="$(realpath -m -- "$managed_path")"
    case "$managed_path" in
        "$TMP_ROOT"|"$TMP_ROOT"/*) ;;
        *)
            echo "ERROR: runtime path must be below TMP_ROOT=$TMP_ROOT: $managed_path" >&2
            return 1 2>/dev/null || exit 1
            ;;
    esac
done

export RUN_MANAGEMENT_ROOT PROJECT_ROOT CODE_ROOT CONFIG IMAGE DATA_ROOT OUTPUT_ROOT
export DEFAULT_EXPERIMENT_TAG EXPERIMENT_TAG DGX_ENV_FILE DGX_GPU_POLICY
export EXECUTION_BACKEND PYTHON_BIN CONTAINER_PYTHON
export PHYSICAL_GPU LOGICAL_DEVICE TMP_ROOT OPS_ROOT LOG_ROOT PID_ROOT STATE_ROOT JOB_ROOT
if [[ "$DGX_GPU_POLICY" == "1" ]]; then
    export DGX_GPU_UUID CUDA_VISIBLE_DEVICES CUDA_DEVICE_ORDER NVIDIA_VISIBLE_DEVICES
    export SINGULARITYENV_CUDA_VISIBLE_DEVICES SINGULARITYENV_CUDA_DEVICE_ORDER
    export APPTAINERENV_CUDA_VISIBLE_DEVICES APPTAINERENV_CUDA_DEVICE_ORDER
fi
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
