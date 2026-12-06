#!/usr/bin/env bash

set -euo pipefail

COMMON_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$COMMON_ROOT/../env.sh"

die() {
    echo "ERROR: $*" >&2
    return 1 2>/dev/null || exit 1
}

iso_now() {
    date --iso-8601=seconds
}

log_file_for() {
    local stage="$1"
    local job="${2:-driver}"
    if [[ "$job" == "driver" ]]; then
        printf '%s/%s.log\n' "$LOG_ROOT" "$stage"
    else
        printf '%s/%s/%s.log\n' "$LOG_ROOT" "$stage" "$job"
    fi
}

log_msg() {
    local stage="$1"
    local job="$2"
    local level="$3"
    shift 3
    local line
    line="$(iso_now) $level stage=$stage job=$job message=$*"
    if [[ -n "${LOG_SINK:-}" ]]; then
        mkdir -p "$(dirname -- "$LOG_SINK")"
        printf '%s\n' "$line" | tee -a "$LOG_SINK"
    else
        printf '%s\n' "$line"
    fi
}

ensure_driver_group() {
    if [[ "${OCD_DRIVER_GROUP:-0}" == "1" ]]; then
        return 0
    fi
    command -v setsid >/dev/null 2>&1 || die "setsid is required for process-group ownership."
    export OCD_DRIVER_GROUP=1
    exec setsid --wait "$0" "$@"
}

managed_python() {
    local stage="$1"
    local job="$2"
    local device="$3"
    shift 3
    local job_dir="$JOB_ROOT/$stage/$job"
    mkdir -p "$job_dir/tmp" "$job_dir/xdg-cache" "$job_dir/torch-cache" \
        "$job_dir/matplotlib" "$job_dir/numba" "$job_dir/cuda-cache" "$job_dir/joblib"

    local mask=""
    local cublas_workspace_config=""
    local -a cpu_environment_unset=(
        -u CUDA_VISIBLE_DEVICES -u CUDA_DEVICE_ORDER -u CUBLAS_WORKSPACE_CONFIG
        -u NVIDIA_VISIBLE_DEVICES
        -u SINGULARITYENV_CUDA_VISIBLE_DEVICES -u SINGULARITYENV_CUDA_DEVICE_ORDER
        -u APPTAINERENV_CUDA_VISIBLE_DEVICES -u APPTAINERENV_CUDA_DEVICE_ORDER
    )
    local -a singularity_args=(exec --cleanenv)
    if [[ "$device" == cuda:* ]]; then
        singularity_args+=(--nv)
        if [[ "$DGX_GPU_POLICY" == "1" ]]; then
            mask="$DGX_GPU_UUID"
        elif [[ -n "${CUDA_VISIBLE_DEVICES+x}" ]]; then
            mask="$CUDA_VISIBLE_DEVICES"
        else
            mask="${SINGULARITYENV_CUDA_VISIBLE_DEVICES:-$PHYSICAL_GPU}"
        fi
        [[ -n "$mask" ]] || die "GPU job has an empty visibility mask."
        cublas_workspace_config="$CUBLAS_WORKSPACE_CONFIG"
        [[ "$cublas_workspace_config" == ":4096:8" ]] || \
            die "CUBLAS_WORKSPACE_CONFIG must be :4096:8 for canonical GPU jobs."
        # Export in this host process before constructing singularity's exec
        # command; CPU-only container calls never require this CUDA policy.
        export CUBLAS_WORKSPACE_CONFIG="$cublas_workspace_config"
    fi

    local -a runtime_env=(
        "PYTHONPATH=$PYTHONPATH"
        "PYTHONUNBUFFERED=1"
        "PYTHONDONTWRITEBYTECODE=1"
        "TMPDIR=$job_dir/tmp" "TMP=$job_dir/tmp" "TEMP=$job_dir/tmp"
        "XDG_CACHE_HOME=$job_dir/xdg-cache"
        "TORCH_HOME=$job_dir/torch-cache"
        "MPLCONFIGDIR=$job_dir/matplotlib"
        "NUMBA_CACHE_DIR=$job_dir/numba"
        "CUDA_CACHE_PATH=$job_dir/cuda-cache"
        "JOBLIB_TEMP_FOLDER=$job_dir/joblib"
        "OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}"
        "MKL_NUM_THREADS=${MKL_NUM_THREADS:-2}"
        "OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-2}"
        "NUMEXPR_NUM_THREADS=${NUMEXPR_NUM_THREADS:-2}"
    )
    if [[ "$device" == cuda:* ]]; then
        runtime_env+=(
            "CUDA_VISIBLE_DEVICES=$mask"
            "CUBLAS_WORKSPACE_CONFIG=$cublas_workspace_config"
        )
        if [[ -n "${CUDA_DEVICE_ORDER:-}" ]]; then
            runtime_env+=("CUDA_DEVICE_ORDER=$CUDA_DEVICE_ORDER")
        fi
        if [[ "$DGX_GPU_POLICY" == "1" ]]; then
            runtime_env+=(
                "SINGULARITYENV_CUDA_VISIBLE_DEVICES=$mask"
                "SINGULARITYENV_CUDA_DEVICE_ORDER=$CUDA_DEVICE_ORDER"
                "NVIDIA_VISIBLE_DEVICES=$NVIDIA_VISIBLE_DEVICES"
                "APPTAINERENV_CUDA_VISIBLE_DEVICES=$mask"
                "APPTAINERENV_CUDA_DEVICE_ORDER=$CUDA_DEVICE_ORDER"
            )
        fi
    else
        runtime_env+=("CUDA_VISIBLE_DEVICES=")
    fi

    if [[ "$EXECUTION_BACKEND" == local ]]; then
        if [[ "$PYTHON_BIN" == */* ]]; then
            [[ -x "$PYTHON_BIN" ]] || die "configured PYTHON_BIN is not executable: $PYTHON_BIN"
        else
            command -v "$PYTHON_BIN" >/dev/null 2>&1 || die "configured PYTHON_BIN is unavailable: $PYTHON_BIN"
        fi
        if [[ "$device" == cuda:* ]]; then
            env "${runtime_env[@]}" "$PYTHON_BIN" "$@"
        else
            env "${cpu_environment_unset[@]}" "${runtime_env[@]}" "$PYTHON_BIN" "$@"
        fi
        return
    fi

    [[ -n "$IMAGE" ]] || die "IMAGE is required for EXECUTION_BACKEND=singularity."
    [[ -e "$IMAGE" ]] || die "Singularity image is missing: $IMAGE"
    [[ -n "$CONTAINER_PYTHON" ]] || die "CONTAINER_PYTHON is required for EXECUTION_BACKEND=singularity."
    command -v singularity >/dev/null 2>&1 || die "singularity is unavailable"

    singularity_args+=(
        --bind "$PROJECT_ROOT:$PROJECT_ROOT"
        --bind "$TMP_ROOT:$TMP_ROOT"
    )
    if [[ "$device" == cuda:* ]]; then
        singularity_args+=(
            --env "CUDA_VISIBLE_DEVICES=$mask"
            --env "CUBLAS_WORKSPACE_CONFIG=$cublas_workspace_config"
        )
        if [[ -n "${CUDA_DEVICE_ORDER:-}" ]]; then
            singularity_args+=(--env "CUDA_DEVICE_ORDER=$CUDA_DEVICE_ORDER")
        fi
        if [[ "$DGX_GPU_POLICY" == "1" ]]; then
            singularity_args+=(
                --env "NVIDIA_VISIBLE_DEVICES=$NVIDIA_VISIBLE_DEVICES"
                --env "SINGULARITYENV_CUDA_VISIBLE_DEVICES=$mask"
                --env "SINGULARITYENV_CUDA_DEVICE_ORDER=$CUDA_DEVICE_ORDER"
                --env "APPTAINERENV_CUDA_VISIBLE_DEVICES=$mask"
                --env "APPTAINERENV_CUDA_DEVICE_ORDER=$CUDA_DEVICE_ORDER"
            )
        fi
    fi
    if [[ -n "${EXTRA_BINDS:-}" ]]; then
        local bind_spec
        local -a extra_bind_list
        IFS=',' read -r -a extra_bind_list <<< "$EXTRA_BINDS"
        for bind_spec in "${extra_bind_list[@]}"; do
            [[ -n "$bind_spec" ]] && singularity_args+=(--bind "$bind_spec")
        done
    fi

    local -a container_env=(
        "PYTHONPATH=$PYTHONPATH"
        "PYTHONUNBUFFERED=1"
        "PYTHONDONTWRITEBYTECODE=1"
        "TMPDIR=$job_dir/tmp" "TMP=$job_dir/tmp" "TEMP=$job_dir/tmp"
        "XDG_CACHE_HOME=$job_dir/xdg-cache"
        "TORCH_HOME=$job_dir/torch-cache"
        "MPLCONFIGDIR=$job_dir/matplotlib"
        "NUMBA_CACHE_DIR=$job_dir/numba"
        "CUDA_CACHE_PATH=$job_dir/cuda-cache"
        "JOBLIB_TEMP_FOLDER=$job_dir/joblib"
        "OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}"
        "MKL_NUM_THREADS=${MKL_NUM_THREADS:-2}"
        "OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-2}"
        "NUMEXPR_NUM_THREADS=${NUMEXPR_NUM_THREADS:-2}"
    )
    if [[ "$device" == cuda:* ]]; then
        container_env+=(
            "CUDA_VISIBLE_DEVICES=$mask"
            "CUBLAS_WORKSPACE_CONFIG=$cublas_workspace_config"
        )
        if [[ -n "${CUDA_DEVICE_ORDER:-}" ]]; then
            container_env+=("CUDA_DEVICE_ORDER=$CUDA_DEVICE_ORDER")
        fi
        if [[ "$DGX_GPU_POLICY" == "1" ]]; then
            container_env+=(
                "SINGULARITYENV_CUDA_VISIBLE_DEVICES=$mask"
                "SINGULARITYENV_CUDA_DEVICE_ORDER=$CUDA_DEVICE_ORDER"
                "NVIDIA_VISIBLE_DEVICES=$NVIDIA_VISIBLE_DEVICES"
                "APPTAINERENV_CUDA_VISIBLE_DEVICES=$mask"
                "APPTAINERENV_CUDA_DEVICE_ORDER=$CUDA_DEVICE_ORDER"
            )
        fi
    else
        container_env+=("CUDA_VISIBLE_DEVICES=")
    fi

    if [[ "$device" == cuda:* ]]; then
        env "${runtime_env[@]}" singularity "${singularity_args[@]}" "$IMAGE" env \
            "${container_env[@]}" "$CONTAINER_PYTHON" "$@"
    else
        env "${cpu_environment_unset[@]}" singularity "${singularity_args[@]}" "$IMAGE" env \
            "${container_env[@]}" "$CONTAINER_PYTHON" "$@"
    fi
}

make_runtime_config() {
    local stage="$1"
    local job="$2"
    local requested_device="$3"
    local job_dir="$JOB_ROOT/$stage/$job"
    local target="$job_dir/runtime_config.json"
    mkdir -p "$job_dir"

    managed_python "$stage" "$job" cpu -c \
        'import json, sys; from pathlib import Path; source, destination, data_root, output_root = map(Path, sys.argv[1:5]); device = sys.argv[5]; payload = json.loads(source.read_text(encoding="utf-8")); payload["data_root"] = str(data_root); payload["output_root"] = str(output_root); payload["device"] = device; destination.parent.mkdir(parents=True, exist_ok=True); destination.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")' \
        "$CONFIG" "$target" "$DATA_ROOT" "$OUTPUT_ROOT" "$requested_device"
    printf '%s\n' "$target"
}

run_managed_stream() {
    local stage="$1"
    local job="$2"
    local device="$3"
    shift 3
    local status
    set +e
    managed_python "$stage" "$job" "$device" "$@" 2>&1 |
        while IFS= read -r line; do
            [[ -n "$line" ]] && log_msg "$stage" "$job" INFO "$line"
        done
    status="${PIPESTATUS[0]}"
    set -e
    return "$status"
}
