"""Ordinary device resolution for the canonical methodology."""
from __future__ import annotations

import os
from typing import Any

from Scientific_Protocol.methodology_artifacts import ArtifactError


def resolve_device(requested_device: str) -> dict[str, Any]:
    """Resolve CPU/CUDA device without machine, GPU-count, or path policies."""
    import torch

    requested = str(requested_device).strip()
    if not requested:
        raise ArtifactError("A device string is required.")
    try:
        device = torch.device(requested)
    except (TypeError, RuntimeError) as exc:
        raise ArtifactError(f"Invalid PyTorch device string: {requested}") from exc
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ArtifactError("CUDA was requested but is unavailable.")
        index = 0 if device.index is None else int(device.index)
        if index < 0 or index >= torch.cuda.device_count():
            raise ArtifactError(f"Requested CUDA device is unavailable: {requested}")
        resolved = f"cuda:{index}"
    elif device.type == "cpu":
        resolved = "cpu"
    else:
        raise ArtifactError(f"Unsupported PyTorch device type: {device.type}")
    return {
        "requested": requested,
        "resolved": resolved,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
