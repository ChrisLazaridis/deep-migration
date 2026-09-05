"""Frozen-evaluation identities and target-isolated adapter contracts."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Protocol

import numpy as np

from Scientific_Protocol.artifacts import ArtifactError


EVALUATION_PROTOCOL_VERSION = "scientific_evaluation_v1"
EVALUATION_RUN_SCHEMA = "scientific_evaluation_run_manifest_v1"
RAW_LEDGER_SCHEMA = "scientific_raw_prediction_ledger_v1"
SCORED_LEDGER_SCHEMA = "scientific_scored_prediction_ledger_v1"
EVALUATION_REGISTRY_SCHEMA = "scientific_final_evaluation_registry_v1"
TEST_OPEN_AUTHORIZATION_SCHEMA = "scientific_test_open_authorization_v1"
NUMERICAL_DIVERGENCE_SCHEMA = "scientific_numerical_divergence_v1"
TRAJECTORY_TERMINAL_SCHEMA = "scientific_evaluation_trajectory_terminal_v1"
FORBIDDEN_ADAPTER_CAPABILITY_TOKENS = (
    "truth",
    "target",
    "observed",
    "eligib",
    "world",
    "mass",
    "score",
)


@dataclass(frozen=True)
class ModelDescriptor:
    family: str
    condition: str
    seed: int | None
    seed_invariant: bool
    model_identity: str
    slug: str
    checkpoint_sha256: str | None
    selected_config_hash: str | None
    feature_hash: str | None
    pairing_lineage_id: str | None
    artifact_kind: str
    artifact_sha256: str
    model_definition_sha256: str | None
    entry: Mapping[str, Any]

    @classmethod
    def from_registry_entry(cls, entry: Mapping[str, Any]) -> "ModelDescriptor":
        family = str(entry["family"])
        condition = str(entry["condition"])
        seed = None if entry.get("seed") is None else int(entry["seed"])
        seed_label = (
            "seed_invariant"
            if family == "gm_large"
            and condition == "comparison"
            and seed is None
            and bool(entry.get("seed_invariant"))
            else "deterministic" if seed is None else str(seed)
        )
        identity = str(entry["model_identity"])
        expected = f"{family}:{condition}:{seed_label}"
        if identity != expected:
            raise ArtifactError("Registry model identity is not canonical.")
        artifact_kind = str(entry.get("artifact_kind", "learned_checkpoint"))
        checkpoint_sha256 = entry.get("checkpoint_sha256")
        if artifact_kind == "learned_checkpoint" and (
            not isinstance(checkpoint_sha256, str) or len(checkpoint_sha256) != 64
        ):
            raise ArtifactError("Learned registry entry lacks a checkpoint hash.")
        if artifact_kind == "deterministic_rule_spec" and checkpoint_sha256 is not None:
            raise ArtifactError("Deterministic baseline must not declare a checkpoint.")
        if artifact_kind not in {"learned_checkpoint", "deterministic_rule_spec"}:
            raise ArtifactError("Registry entry has an unknown artifact kind.")
        artifact_sha256 = str(
            entry.get("artifact_sha256", checkpoint_sha256)
        )
        if len(artifact_sha256) != 64:
            raise ArtifactError("Registry entry has a malformed artifact hash.")
        return cls(
            family=family,
            condition=condition,
            seed=seed,
            seed_invariant=bool(entry["seed_invariant"]),
            model_identity=identity,
            slug=f"{family}__{condition}__{seed_label}",
            checkpoint_sha256=(
                None if checkpoint_sha256 is None else str(checkpoint_sha256)
            ),
            selected_config_hash=(
                None
                if entry.get("selected_config_hash") is None
                else str(entry["selected_config_hash"])
            ),
            feature_hash=(
                None if entry.get("feature_hash") is None else str(entry["feature_hash"])
            ),
            pairing_lineage_id=(
                None
                if entry.get("pairing_lineage_id") is None
                else str(entry["pairing_lineage_id"])
            ),
            artifact_kind=artifact_kind,
            artifact_sha256=artifact_sha256,
            model_definition_sha256=(
                None
                if entry.get("model_definition_sha256") is None
                else str(entry["model_definition_sha256"])
            ),
            entry=dict(entry),
        )


@dataclass(frozen=True)
class AdapterCapability:
    """Prediction-time values only. Field names are adversarially audited."""

    calendar: tuple[int, ...]
    node_labels: tuple[str, ...]
    prediction_mask: np.ndarray
    graph_structure_mask: np.ndarray

    def __post_init__(self) -> None:
        names = tuple(self.__dataclass_fields__)
        for name in names:
            if any(token in name.lower() for token in FORBIDDEN_ADAPTER_CAPABILITY_TOKENS):
                raise ArtifactError(f"Forbidden adapter capability field: {name}.")
        mask = np.asarray(self.prediction_mask, dtype=bool)
        structure = np.asarray(self.graph_structure_mask, dtype=bool)
        if mask.shape != structure.shape or mask.shape != (
            len(self.node_labels),
            len(self.node_labels),
        ):
            raise ArtifactError("Adapter capability masks/node universe differ.")
        if np.any(np.diag(mask)):
            raise ArtifactError("Adapter prediction universe contains diagonal rows.")


@dataclass(frozen=True)
class PredictionRequest:
    target_index: int
    target_year: int
    source_indices: np.ndarray
    destination_indices: np.ndarray
    state_before: np.ndarray

    def __post_init__(self) -> None:
        state = np.asarray(self.state_before, dtype=np.float64)
        if (
            state.ndim != 3
            or not 0 < self.target_index <= state.shape[0]
            or not np.all(np.isfinite(state[: self.target_index]))
            or np.any(state[: self.target_index] < 0)
        ):
            raise ArtifactError("Prediction request state history is malformed.")

    @property
    def state_history(self) -> np.ndarray:
        """Immutable prior private-state view; excludes target and future truth."""
        history = np.array(self.state_before[: self.target_index], copy=True)
        history.setflags(write=False)
        return history


@dataclass(frozen=True)
class PredictionOutput:
    pred_log: np.ndarray
    support_status: np.ndarray | None = None
    reference_log: np.ndarray | None = None
    predicted_residual: np.ndarray | None = None


class FrozenAdapter(Protocol):
    descriptor: ModelDescriptor
    capability: AdapterCapability

    def predict(self, request: PredictionRequest) -> PredictionOutput:
        """Return predictions only; no fit, target, metric, or selection input."""


def audit_adapter_surface(adapter: Any) -> None:
    """Reject training/selection APIs and forbidden capability fields."""
    forbidden_methods = (
        "fit",
        "fit_predict",
        "partial_fit",
        "train_model",
        "optimize",
        "select_checkpoint",
    )
    exposed = {
        name
        for name in dir(adapter)
        if not name.startswith("__") and callable(getattr(adapter, name, None))
    }
    conflict = sorted(set(forbidden_methods) & exposed)
    if conflict:
        raise ArtifactError(f"Frozen adapter exposes training APIs: {conflict}")
    capability = getattr(adapter, "capability", None)
    if not isinstance(capability, AdapterCapability):
        raise ArtifactError("Frozen adapter lacks the audited AdapterCapability.")
    for name in vars(capability):
        if any(token in name.lower() for token in FORBIDDEN_ADAPTER_CAPABILITY_TOKENS):
            raise ArtifactError(f"Frozen adapter can access forbidden field {name}.")
