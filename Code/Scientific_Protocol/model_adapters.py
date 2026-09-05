"""Narrow adapter protocols; no adapter may resolve legacy/global paths."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Protocol, Sequence

import numpy as np

from .artifacts import ArtifactError
from .constants import MODEL_INTERFACE_VERSION, assert_plan1_seed
from .folds import FoldAdapterCapability


class ScopedTrainingAdapter(Protocol):
    interface_version: str

    def fit_trajectory(self, fold: FoldAdapterCapability, *, config: Mapping[str, Any], model_seed: int,
                       checkpoint_epochs: Sequence[int]) -> Mapping[int, Any]: ...


class ScopedProbeAdapter(Protocol):
    interface_version: str

    def predict_validation(self, fold: FoldAdapterCapability, state: Any) -> np.ndarray: ...


@dataclass(frozen=True)
class AdapterContext:
    fold: FoldAdapterCapability
    config: Mapping[str, Any]
    model_seed: int

    def __post_init__(self) -> None:
        assert_plan1_seed(self.model_seed)
        if getattr(self.fold.fold_manifest, "no_outer_test_access", False) is not True:
            raise ArtifactError("Adapter context is not proven outer-test safe.")


def validate_adapter_interface(adapter: Any) -> None:
    if getattr(adapter, "interface_version", MODEL_INTERFACE_VERSION) != MODEL_INTERFACE_VERSION:
        raise ArtifactError("Model adapter interface version mismatch.")
    forbidden = ("GRAPH_DATA_DIR", "GRAPH_DATA", "GraphArtifacts", "tower_weight_path", "fusion_weight_path")
    adapter_module = getattr(adapter.__class__, "__module__", "")
    if any(token in adapter_module for token in ("project_paths", "Temporal_Evaluation")):
        raise ArtifactError("Adapter module is coupled to a legacy/global artifact resolver.")
    if any(hasattr(adapter, name) for name in ("repository", "graph_dir", "source_path", "scoring", "scorer")):
        raise ArtifactError("Adapter owns a repository/path/scoring handle.")
    source = getattr(adapter, "__source_text__", "")
    if any(token in str(source) for token in forbidden):
        raise ArtifactError("Adapter source contains a forbidden global path dependency.")
