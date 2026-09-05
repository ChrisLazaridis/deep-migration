"""Shared mechanics for concrete adapters.

Adapters own model state only.  Fold truth for validation is obtained by the
orchestrator's scorer, never from an adapter field or callback.
"""
from __future__ import annotations

import hashlib
import io
import random
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import torch

from Scientific_Protocol.artifacts import ArtifactError
from Scientific_Protocol.constants import MODEL_INTERFACE_VERSION
from Scientific_Protocol.features import FoldFeatureBundle
from Scientific_Protocol.folds import FoldAdapterCapability
from Tuning.trajectory import ValidationTrajectory


def seed_everything(seed: int) -> None:
    # HPO callers enforce Plan-1 seed roles at their protocol boundary.  The
    # same adapters are reused by fresh outer fits with the locked final seeds.
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))


def checkpoint_hash(state: Mapping[str, Any]) -> str:
    buffer = io.BytesIO()
    torch.save(dict(state), buffer)
    return hashlib.sha256(buffer.getvalue()).hexdigest()


def validate_prediction_matrix(
    prediction: np.ndarray,
    capability: FoldAdapterCapability,
    *,
    require_finite: bool = True,
) -> np.ndarray:
    value = np.asarray(prediction, dtype=np.float64)
    expected = capability.prediction.prediction_eligible.shape
    if value.shape != expected:
        raise ArtifactError("Adapter prediction is not aligned with the inference universe.")
    if require_finite and not np.all(np.isfinite(value[capability.prediction.prediction_eligible])):
        raise ArtifactError("Adapter prediction is not finite and aligned with the inference universe.")
    return value


def effective_rank_ratio(values: np.ndarray) -> float:
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2 or min(matrix.shape) < 1:
        return 0.0
    singular = np.linalg.svd(matrix - matrix.mean(axis=0, keepdims=True), compute_uv=False)
    if not len(singular) or singular[0] <= 0:
        return 0.0
    return float(np.count_nonzero(singular > singular[0] * 1e-8) / min(matrix.shape))


def pair_representation(z: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    source = np.asarray(z, dtype=np.float64)[rows]
    destination = np.asarray(z, dtype=np.float64)[cols]
    return np.concatenate([source, destination, destination - source, destination * source], axis=1)


@dataclass
class ConcreteAdapter:
    features: FoldFeatureBundle
    device: str = "cpu"
    interface_version: str = MODEL_INTERFACE_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.features, FoldFeatureBundle):
            raise TypeError("Concrete adapters require a fold-scoped FoldFeatureBundle.")
        scope_mode = str(getattr(self.features, "scope_mode", "development"))
        if scope_mode not in {"development", "expanding"}:
            raise ArtifactError(f"Unsupported feature scope mode: {scope_mode!r}.")
        if (
            self.features.production_eligible
            and scope_mode == "development"
            and any(year >= 2019 for year in self.features.years)
        ):
            raise ArtifactError("Production feature bundle contains outer-test years.")
        self.torch_device = torch.device(self.device)

    def _trajectory(self, prediction: np.ndarray, capability: FoldAdapterCapability, state: Mapping[str, Any], diagnostics: Mapping[str, Any] | None = None) -> ValidationTrajectory:
        prediction = validate_prediction_matrix(
            prediction,
            capability,
            require_finite=not bool(
                getattr(self, "requires_finite_validation_predictions", False)
            ),
        )
        rows, cols = np.where(capability.prediction.prediction_eligible)
        corridors = tuple(f"{int(s)}->{int(d)}" for s, d in zip(rows, cols))
        return ValidationTrajectory(
            pred_log=prediction,
            corridor_ids=corridors,
            checkpoint_sha256=checkpoint_hash(state),
            diagnostics=dict(diagnostics or {}),
            checkpoint_state={
                key: (value.detach().cpu().clone() if hasattr(value, "detach") else value)
                for key, value in state.items()
            },
        )


def rows_for_training(capability: FoldAdapterCapability, target_index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    training = capability.training
    if target_index <= 0 or target_index >= len(training.years):
        raise ValueError("Training target index has no prior state.")
    eligible = (
        training.training_edge_mask
        & training.observed_mask[target_index]
        & training.observed_mask[target_index - 1]
        & np.isfinite(training.raw_targets[target_index])
        & np.isfinite(training.raw_targets[target_index - 1])
    )
    rows, cols = np.where(eligible)
    target = np.log1p(training.raw_targets[target_index, rows, cols])
    return rows, cols, target
