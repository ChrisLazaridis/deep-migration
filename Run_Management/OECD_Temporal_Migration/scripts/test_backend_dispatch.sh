#!/usr/bin/env bash

set -Eeuo pipefail

SCRIPT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_ROOT/../../.." && pwd)"
TEST_BASE="$PROJECT_ROOT/.runtime/oecd_temporal_migration/tests"
mkdir -p "$TEST_BASE"
TEST_ROOT="$(mktemp -d "$TEST_BASE/backend_dispatch.XXXXXX")"
trap 'rm -rf -- "$TEST_ROOT"' EXIT

FAKE_BIN="$TEST_ROOT/bin"
mkdir -p "$FAKE_BIN"
FAKE_SINGULARITY="$FAKE_BIN/singularity"
printf '%s\n' '#!/usr/bin/env bash' 'printf "%s\n" "$@"' > "$FAKE_SINGULARITY"
chmod +x "$FAKE_SINGULARITY"

export PROJECT_ROOT
export TMP_ROOT="$TEST_ROOT/runtime"
export DGX_ENV_FILE="$TEST_ROOT/no-dgx-policy"
export EXECUTION_BACKEND=singularity
export IMAGE="$TEST_ROOT/torch.sif"
export CONTAINER_PYTHON=/container/python
export CUDA_VISIBLE_DEVICES=7
export PATH="$FAKE_BIN:$PATH"
touch "$IMAGE"

source "$SCRIPT_ROOT/../lib/common.sh"

command_output="$(managed_python backend_dispatch smoke cuda:0 -c 'pass')"
[[ "$command_output" == *"--nv"* ]] || die "Singularity CUDA flag was not constructed"
[[ "$command_output" == *"CUDA_VISIBLE_DEVICES=7"* ]] || \
    die "CUDA visibility mask was not propagated"
[[ "$command_output" == *"CUBLAS_WORKSPACE_CONFIG=:4096:8"* ]] || \
    die "CUDA deterministic workspace policy was not propagated"
[[ "$command_output" == *"/container/python"* ]] || \
    die "configured container Python was not used"

printf '%s\n' 'Singularity backend command construction passed'
