#!/usr/bin/env bash

set -Eeuo pipefail

SCRIPT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_ROOT/../lib/common.sh"

cpu_probe_output="$(managed_python deterministic_launch deterministic_launch_cpu cpu -c '
import os

assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") is None
print("cpu_container_workspace=unset")
')"

if [[ "${RUN_CUDA_SMOKE:-0}" != "1" ]]; then
    printf '%s\n' "$cpu_probe_output"
    printf '%s\n' 'CUDA deterministic launch smoke test skipped; set RUN_CUDA_SMOKE=1 to run it.'
    exit 0
fi

probe_output="$(managed_python deterministic_launch deterministic_launch cuda:0 -c '
import json
import os

expected = ":4096:8"
assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") == expected

import torch

from Training.deterministic_runtime import configure_torch_runtime

configure_torch_runtime(require_cuda_workspace=True)
assert torch.cuda.is_available()
assert torch.cuda.current_device() == 0
assert torch.are_deterministic_algorithms_enabled() is True
assert torch.backends.cudnn.deterministic is True
assert torch.backends.cudnn.benchmark is False
print(json.dumps({
    "cublas_workspace_config_before_torch": expected,
    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    "logical_device": "cuda:0",
    "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
    "cudnn_deterministic": torch.backends.cudnn.deterministic,
    "cudnn_benchmark": torch.backends.cudnn.benchmark,
}, sort_keys=True))
')"

printf '%s\n' "$cpu_probe_output"
printf '%s\n' "$probe_output"
