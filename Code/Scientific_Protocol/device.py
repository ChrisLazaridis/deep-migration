"""Fail-closed execution-device contract for Plan-1."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from .artifacts import ArtifactError


NEURAL_FAMILIES = {
    "tower_a",
    "tower_b",
    "tower_c",
    "minakawa_ggae_gravity",
    "minakawa_mlp_paper",
    "minakawa_mlp_rich",
    "fusion",
    "fusion_shared",
}


@dataclass(frozen=True)
class DeviceRecord:
    requested_device: str
    resolved_device: str
    cuda_visible_devices: str | None
    cuda_device_count: int
    cuda_available: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "requested_device": self.requested_device,
            "resolved_device": self.resolved_device,
            "cuda_visible_devices": self.cuda_visible_devices,
            "cuda_device_count": self.cuda_device_count,
            "cuda_available": self.cuda_available,
        }


def resolve_execution_device(study_key: str, requested_device: str) -> DeviceRecord:
    """Resolve once, before feature construction or trial creation."""
    import torch

    requested = str(requested_device).strip().lower()
    if study_key == "random_forest":
        if requested != "cpu":
            raise ArtifactError("Random Forest is CPU-only; request --device cpu.")
        resolved = "cpu"
    else:
        if study_key not in NEURAL_FAMILIES:
            raise ArtifactError(f"Unknown Plan-1 device family: {study_key}")
        if requested == "cuda":
            requested = "cuda:0"
        if requested not in {"cpu", "cuda:0"}:
            raise ArtifactError("Neural Plan-1 execution accepts only cpu or logical cuda:0.")
        if requested == "cuda:0":
            if not torch.cuda.is_available():
                raise ArtifactError("CUDA was requested but is unavailable; no trial was started.")
            if int(torch.cuda.device_count()) != 1:
                raise ArtifactError(
                    "CUDA Plan-1 execution must see exactly one logical device (cuda:0)."
                )
        resolved = requested
    return DeviceRecord(
        requested_device=str(requested_device),
        resolved_device=resolved,
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        cuda_device_count=int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
        cuda_available=bool(torch.cuda.is_available()),
    )
