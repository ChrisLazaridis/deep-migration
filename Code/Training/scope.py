"""Hash-free bounded target/state scope for expanding-window fits."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from Scientific_Protocol.methodology_artifacts import ArtifactError
from configs.methodology import ExperimentConfig


def _start_year(root: Path) -> int:
    metadata = root / "dataset_metadata.txt"
    if not metadata.is_file():
        return 1995
    for line in metadata.read_text(encoding="utf-8").splitlines():
        if line.startswith("START_YEAR="):
            return int(line.split("=", 1)[1])
    return 1995


@dataclass(frozen=True)
class ExpandingTrainingScope:
    target_year: int
    cutoff_year: int
    years: tuple[int, ...]
    raw_targets: np.ndarray
    observed_mask: np.ndarray
    finite_state: np.ndarray
    training_edge_mask: np.ndarray
    reporting_expectation_mask: np.ndarray
    inference_mask: np.ndarray
    node_labels: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.cutoff_year != self.target_year - 1:
            raise ArtifactError("Expanding scope cutoff must be target year minus one.")
        if not self.years or self.years[-1] != self.cutoff_year:
            raise ArtifactError("Expanding scope calendar does not end at its cutoff.")
        if self.raw_targets.shape != self.observed_mask.shape or self.raw_targets.shape != self.finite_state.shape:
            raise ArtifactError("Expanding target, observation, and state arrays must align.")
        if self.raw_targets.shape[0] != len(self.years):
            raise ArtifactError("Expanding scope array/calendar lengths differ.")
        nodes = self.raw_targets.shape[1:]
        if len(nodes) != 2 or nodes[0] != nodes[1]:
            raise ArtifactError("Expanding targets must have shape [year, node, node].")
        masks = (
            self.training_edge_mask, self.reporting_expectation_mask,
            self.inference_mask,
        )
        if any(mask.shape != nodes for mask in masks):
            raise ArtifactError("Expanding scope masks do not match target node dimensions.")
        if len(self.node_labels) != nodes[0] or len(set(self.node_labels)) != len(self.node_labels):
            raise ArtifactError("Expanding scope node identities must be unique and aligned.")
        if np.any(np.diag(self.training_edge_mask)) or np.any(np.diag(self.reporting_expectation_mask)):
            raise ArtifactError("Causal masks may not contain diagonal corridors.")
        if np.any(self.training_edge_mask & ~self.inference_mask) or np.any(self.reporting_expectation_mask & ~self.inference_mask):
            raise ArtifactError("Causal masks must remain inside the static inference universe.")
        if np.any(self.observed_mask & ~np.isfinite(self.raw_targets)):
            raise ArtifactError("Observed expanding-scope targets must be finite.")
        if not np.all(np.isfinite(self.finite_state)):
            raise ArtifactError("Expanding-scope finite state contains non-finite values.")

    @property
    def training_row_count(self) -> int:
        eligible = self.training_edge_mask[None, :, :] & self.observed_mask
        eligible &= np.isfinite(self.raw_targets)
        if len(eligible):
            eligible[0] = False
        return int(eligible.sum())


def build_expanding_scope(config: ExperimentConfig, target_year: int) -> ExpandingTrainingScope:
    """Load only target history through `target_year - 1` and derive causal masks."""
    target = int(target_year)
    if target not in config.outer_evaluation_years:
        raise ArtifactError("Target year is not enabled by this experiment configuration.")
    return _build_expanding_scope_from_root(config.data_root, target)


def build_expanding_scope_from_root(data_root: Path | str, target_year: int) -> ExpandingTrainingScope:
    """Build an expanding scope for providers with arbitrary configured horizons."""
    return _build_expanding_scope_from_root(Path(data_root), int(target_year))


def _build_expanding_scope_from_root(root: Path, target: int) -> ExpandingTrainingScope:
    cutoff = target - 1
    paths = {
        "raw": root / "bilateral_target_flows.npy",
        "observed": root / "bilateral_target_observed_mask.npy",
        "legacy": root / "adj_matrices.npy",
        "inference": root / "inference_edge_mask.npy",
        "labels": root / "node_labels.npy",
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise ArtifactError(f"Expanding scope requires graph artifacts: {missing}")
    raw_store = np.load(paths["raw"], mmap_mode="r")
    observed_store = np.load(paths["observed"], mmap_mode="r")
    legacy_store = np.load(paths["legacy"], mmap_mode="r")
    start = _start_year(root)
    cutoff_index = cutoff - start
    if cutoff_index < 0 or cutoff_index >= raw_store.shape[0]:
        raise ArtifactError("Target cutoff is outside graph-data year coverage.")
    raw = np.array(raw_store[:cutoff_index + 1], dtype=np.float64, copy=True)
    observed = np.array(observed_store[:cutoff_index + 1], dtype=bool, copy=True)
    legacy = np.array(legacy_store[:cutoff_index + 1], dtype=np.float64, copy=True)
    inference = np.array(np.load(paths["inference"]), dtype=bool, copy=True)
    labels = tuple(np.asarray(np.load(paths["labels"], allow_pickle=True)).astype(str).tolist())
    if not (raw.shape == observed.shape == legacy.shape):
        raise ArtifactError("Graph target/observation/fallback arrays have incompatible shapes.")
    if inference.shape != raw.shape[1:]:
        raise ArtifactError("Graph inference mask does not match target node dimensions.")
    if np.any(np.diag(inference)):
        raise ArtifactError("Static inference universe contains diagonal corridors.")
    # Causal membership comes only from direct observed B.1 data. The finite
    # fallback is used for model state but never creates a train/report edge.
    observed_positive = observed & np.isfinite(raw) & (raw > 0.0)
    training = observed_positive.any(axis=0) & inference
    reporting = observed.any(axis=0) & inference
    np.fill_diagonal(training, False)
    np.fill_diagonal(reporting, False)
    finite_state = np.where(observed, raw, legacy).astype(np.float64, copy=False)
    return ExpandingTrainingScope(
        target_year=target,
        cutoff_year=cutoff,
        years=tuple(range(start, cutoff + 1)),
        raw_targets=raw,
        observed_mask=observed,
        finite_state=finite_state,
        training_edge_mask=training,
        reporting_expectation_mask=reporting,
        inference_mask=inference,
        node_labels=labels,
    )
