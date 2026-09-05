#!/usr/bin/env bash

set -Eeuo pipefail

SCRIPT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_ROOT/../lib/common.sh"

if [[ "${RUN_CUDA_SMOKE:-0}" != "1" ]]; then
    printf '%s\n' 'CUDA fusion warning smoke test skipped; set RUN_CUDA_SMOKE=1 to run it.'
    exit 0
fi

set +e
smoke_output="$(managed_python fusion_cuda_warning fusion_cuda_warning cuda:0 \
    -m pytest -q "$CODE_ROOT/tests/Methodology/test_fusion_cuda_row_payload.py" \
    -k test_cuda_row_payload_runs_fit_and_both_paired_conditions 2>&1)"
status="$?"
set -e

printf '%s\n' "$smoke_output"

if [[ "$smoke_output" == *"Deterministic behavior was enabled"* \
    || "$smoke_output" == *"CUBLAS_WORKSPACE_CONFIG"* \
    || "$smoke_output" == *"operation is not deterministic because it uses CuBLAS"* ]]; then
    printf '%s\n' "ERROR: forbidden deterministic CuBLAS warning detected." >&2
    exit 1
fi

exit "$status"
