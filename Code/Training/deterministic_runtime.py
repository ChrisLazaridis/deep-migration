"""Shared Torch seeding and deterministic CUDA-runtime policy."""
from __future__ import annotations

import os
import random
from typing import Any

import numpy as np
import torch

from Scientific_Protocol.methodology_artifacts import ArtifactError


EXPECTED_CUBLAS_WORKSPACE_CONFIG = ":4096:8"


def _validate_cublas_workspace_config() -> None:
    observed = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if observed != EXPECTED_CUBLAS_WORKSPACE_CONFIG:
        raise ArtifactError(
            "Deterministic CUDA runtime requires "
            f"CUBLAS_WORKSPACE_CONFIG={EXPECTED_CUBLAS_WORKSPACE_CONFIG!r} "
            f"at process start; observed {observed!r}. "
            "Use the Run_Management launcher instead of repairing this in Python."
        )


def configure_torch_runtime(
    *, deterministic: bool = True, require_cuda_workspace: bool | None = None,
) -> None:
    """Set and validate Torch policy before deterministic CUDA work."""
    if not deterministic:
        return
    if require_cuda_workspace is None:
        require_cuda_workspace = bool(torch.cuda.is_available())
    if require_cuda_workspace:
        _validate_cublas_workspace_config()
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError as exc:
        if torch.cuda.is_available():
            raise ArtifactError(
                "Production deterministic Torch setup is unavailable."
            ) from exc


def seed_torch_runtime(
    seed: int, *, deterministic: bool = True,
    require_cuda_workspace: bool | None = None,
) -> None:
    """Apply the final-training Torch runtime policy for one allowed caller seed."""
    configure_torch_runtime(
        deterministic=deterministic,
        require_cuda_workspace=require_cuda_workspace,
    )
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def torch_determinism_policy() -> dict[str, Any]:
    """Return the stable runtime-policy fields recorded by Fusion callers."""
    return {
        "deterministic_algorithms": bool(
            torch.are_deterministic_algorithms_enabled()
        ),
        "cudnn_deterministic": bool(
            getattr(torch.backends.cudnn, "deterministic", False)
        ),
        "cudnn_benchmark": bool(
            getattr(torch.backends.cudnn, "benchmark", False)
        ),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }
