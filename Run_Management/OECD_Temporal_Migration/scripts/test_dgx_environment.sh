#!/usr/bin/env bash

set -Eeuo pipefail

SCRIPT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_ROOT/../../.." && pwd)"
TEST_BASE="$PROJECT_ROOT/.runtime/oecd_temporal_migration/tests"
mkdir -p "$TEST_BASE"
TEST_ROOT="$(mktemp -d "$TEST_BASE/dgx_environment.XXXXXX")"
trap 'rm -rf -- "$TEST_ROOT"' EXIT

GPU_UUID="GPU-12345678-1234-1234-1234-123456789abc"
POLICY_FILE="$TEST_ROOT/dgx-gpu.env"
cat > "$POLICY_FILE" <<EOF
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=$GPU_UUID
export SINGULARITYENV_CUDA_DEVICE_ORDER=PCI_BUS_ID
export SINGULARITYENV_CUDA_VISIBLE_DEVICES=$GPU_UUID
export APPTAINERENV_CUDA_DEVICE_ORDER=PCI_BUS_ID
export APPTAINERENV_CUDA_VISIBLE_DEVICES=$GPU_UUID
export NVIDIA_VISIBLE_DEVICES=$GPU_UUID
EOF

unset CUDA_VISIBLE_DEVICES CUDA_DEVICE_ORDER NVIDIA_VISIBLE_DEVICES
unset SINGULARITYENV_CUDA_VISIBLE_DEVICES SINGULARITYENV_CUDA_DEVICE_ORDER
unset APPTAINERENV_CUDA_VISIBLE_DEVICES APPTAINERENV_CUDA_DEVICE_ORDER
export PROJECT_ROOT TMP_ROOT="$TEST_ROOT/runtime" OUTPUT_ROOT="$TEST_ROOT/results"
export DGX_ENV_FILE="$POLICY_FILE" EXECUTION_BACKEND=local PYTHON_BIN=python3
source "$SCRIPT_ROOT/../lib/common.sh"

[[ "$DGX_GPU_POLICY" == "1" ]] || die "private DGX policy was not loaded"
[[ "$PHYSICAL_GPU" == "$GPU_UUID" ]] || die "physical GPU metadata did not retain the UUID"
[[ "$TMP_ROOT" == "$TEST_ROOT/runtime" ]] || die "test runtime root changed"

sed "s/export NVIDIA_VISIBLE_DEVICES=$GPU_UUID/export NVIDIA_VISIBLE_DEVICES=GPU-aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa/" \
    "$POLICY_FILE" > "$TEST_ROOT/inconsistent-policy.env"
if PROJECT_ROOT="$PROJECT_ROOT" TMP_ROOT="$TEST_ROOT/rejected-runtime" \
    DGX_ENV_FILE="$TEST_ROOT/inconsistent-policy.env" \
    bash -c 'source "$1"' _ "$SCRIPT_ROOT/../env.sh" 2>/dev/null; then
    die "inconsistent device masks were accepted"
fi
[[ ! -e "$TEST_ROOT/rejected-runtime" ]] || \
    die "invalid DGX policy created its runtime root"

managed_python dgx_environment cuda_probe cuda:0 -c '
import os

expected = os.environ["DGX_GPU_UUID"]
assert os.environ["CUDA_VISIBLE_DEVICES"] == expected
assert os.environ["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
assert os.environ["SINGULARITYENV_CUDA_VISIBLE_DEVICES"] == expected
assert os.environ["SINGULARITYENV_CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
assert os.environ["APPTAINERENV_CUDA_VISIBLE_DEVICES"] == expected
assert os.environ["APPTAINERENV_CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
assert os.environ["NVIDIA_VISIBLE_DEVICES"] == expected
'

managed_python dgx_environment cpu_probe cpu -c '
import os

for name in (
    "CUDA_DEVICE_ORDER", "CUBLAS_WORKSPACE_CONFIG",
    "NVIDIA_VISIBLE_DEVICES", "SINGULARITYENV_CUDA_VISIBLE_DEVICES",
    "SINGULARITYENV_CUDA_DEVICE_ORDER", "APPTAINERENV_CUDA_VISIBLE_DEVICES",
    "APPTAINERENV_CUDA_DEVICE_ORDER",
):
    assert name not in os.environ, name
assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
'

if PROJECT_ROOT="$PROJECT_ROOT" TMP_ROOT="$PROJECT_ROOT/../outside-runtime" \
    DGX_ENV_FILE="$TEST_ROOT/missing.env" \
    bash -c 'source "$1"' _ "$SCRIPT_ROOT/../env.sh" 2>/dev/null; then
    die "external scratch override was accepted"
fi
[[ ! -e "$PROJECT_ROOT/../outside-runtime" ]] || \
    die "external scratch validation created the rejected directory"

mkdir -p "$TEST_ROOT/external"
ln -s "$TEST_ROOT/external" "$TEST_ROOT/runtime/external-link"
if PROJECT_ROOT="$PROJECT_ROOT" TMP_ROOT="$TEST_ROOT/runtime" \
    LOG_ROOT="$TEST_ROOT/runtime/external-link/logs" \
    DGX_ENV_FILE="$TEST_ROOT/missing.env" \
    bash -c 'source "$1"' _ "$SCRIPT_ROOT/../env.sh" 2>/dev/null; then
    die "symlinked managed path outside TMP_ROOT was accepted"
fi
[[ ! -e "$TEST_ROOT/external/logs" ]] || \
    die "managed path validation created the rejected symlink target"

FAKE_BIN="$TEST_ROOT/bin"
CAPTURE="$TEST_ROOT/singularity-args.txt"
mkdir -p "$FAKE_BIN"
cat > "$FAKE_BIN/singularity" <<'EOF'
#!/usr/bin/env bash
printf 'arg=%s\n' "$@" >> "$CAPTURE"
printf 'host_cuda=%s\n' "${CUDA_VISIBLE_DEVICES:-}" >> "$CAPTURE"
printf 'host_order=%s\n' "${CUDA_DEVICE_ORDER:-}" >> "$CAPTURE"
EOF
chmod +x "$FAKE_BIN/singularity"
cat > "$FAKE_BIN/nvidia-smi" <<EOF
#!/usr/bin/env bash
if [[ "\$*" == *--query-gpu* ]]; then
    printf '6, $GPU_UUID, 10, 500, 81920\\n'
    printf '7, GPU-aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa, 20, 600, 81920\\n'
fi
EOF
chmod +x "$FAKE_BIN/nvidia-smi"
export PATH="$FAKE_BIN:$PATH" CAPTURE
export EXECUTION_BACKEND=singularity IMAGE="$TEST_ROOT/test.sif"
export CONTAINER_PYTHON=/container/python
touch "$IMAGE"

source "$SCRIPT_ROOT/../lib/status.sh"
status_output="$(show_gpu)"
[[ "$status_output" == *"gpu=6 $GPU_UUID"* ]] || \
    die "GPU status did not map the configured UUID to nvidia-smi output"
[[ "$status_output" != *"gpu=7, GPU-aaaaaaaa"* ]] || \
    die "GPU status showed a non-allocated device"

managed_python dgx_environment singularity_cuda cuda:0 -c 'pass'
for expected in \
    "arg=--nv" \
    "arg=CUDA_VISIBLE_DEVICES=$GPU_UUID" \
    "arg=CUDA_DEVICE_ORDER=PCI_BUS_ID" \
    "arg=NVIDIA_VISIBLE_DEVICES=$GPU_UUID" \
    "arg=APPTAINERENV_CUDA_VISIBLE_DEVICES=$GPU_UUID" \
    "host_cuda=$GPU_UUID" \
    "host_order=PCI_BUS_ID"; do
    rg -Fq -- "$expected" "$CAPTURE" || die "Singularity GPU policy omitted $expected"
done

: > "$CAPTURE"
managed_python dgx_environment singularity_cpu cpu -c 'pass'
! rg -Fq -- "arg=--nv" "$CAPTURE" || die "CPU container received --nv"
! rg -Fq -- "arg=CUDA_VISIBLE_DEVICES=$GPU_UUID" "$CAPTURE" || \
    die "CPU container received the GPU mask"
rg -Fq -- 'arg=CUDA_VISIBLE_DEVICES=' "$CAPTURE" || \
    die "CPU container did not clear the CUDA visibility mask"
rg -Fq -- 'host_cuda=' "$CAPTURE" || die "CPU launcher did not clear the host GPU mask"

printf '%s\n' 'DGX UUID policy, CPU neutrality, and Singularity propagation passed'
