#!/usr/bin/env bash

set -Eeuo pipefail

SCRIPT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_ROOT/../lib/common.sh"

[[ "$DGX_GPU_POLICY" == "1" ]] || die "DGX CUDA smoke requires .env.dgx-gpu"
[[ "$EXECUTION_BACKEND" == "singularity" ]] || \
    die "set EXECUTION_BACKEND=singularity for the managed DGX CUDA smoke"
command -v nvidia-smi >/dev/null 2>&1 || die "nvidia-smi is unavailable on the DGX host"

gpu_matches="$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader,nounits |
    awk -F, -v wanted="$DGX_GPU_UUID" \
        '{gsub(/ /, "", $2)} $2 == wanted {print $1 "," $2}')"
[[ -n "$gpu_matches" ]] || die "configured DGX UUID is absent from nvidia-smi"
[[ "$(printf '%s\n' "$gpu_matches" | wc -l)" == 1 ]] || \
    die "configured DGX UUID maps to more than one host GPU"
printf 'DGX UUID mapping: %s\n' "$gpu_matches"

managed_python dgx_cuda_smoke dgx_cuda_smoke cuda:0 \
    -m Evaluation.run_plan3_gpu_smoke
