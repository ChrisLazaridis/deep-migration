"""Final-through-2018 training capability.

The returned capability contains only historical training arrays and
creator-owned cutoff-2018 masks.  It deliberately has no validation, test,
scoring, World-total, or repository attributes.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from .artifacts import ArtifactError, sha256_array, sha256_json
from .constants import START_YEAR
from .preprocessing import FittedPreprocessorBundle
from .scoped_data import ScopedRepository


FINAL_SCOPE_SCHEMA = "scientific_final_scope_v1"


@dataclass(frozen=True)
class FinalTrainingCapability:
    """Historical-only data projection consumed by final trainers."""

    schema_version: str
    cutoff_year: int
    years: tuple[int, ...]
    raw_targets: np.ndarray
    observed_mask: np.ndarray
    finite_state: np.ndarray
    training_edge_mask: np.ndarray
    reporting_expectation_mask: np.ndarray
    inference_mask: np.ndarray
    node_labels: tuple[str, ...]
    node_order_hash: str
    data_hash: str
    training_mask_hash: str
    reporting_mask_hash: str
    inference_universe_hash: str
    training_row_count: int

    def __post_init__(self) -> None:
        if self.schema_version != FINAL_SCOPE_SCHEMA or int(self.cutoff_year) != 2018:
            raise ArtifactError("Final scope is not the fixed through-2018 contract.")
        arrays = (
            self.raw_targets, self.observed_mask, self.finite_state,
        )
        if any(np.asarray(value).ndim != 3 for value in arrays):
            raise ArtifactError("Final target/state arrays must be [year, source, destination].")
        if not (self.raw_targets.shape == self.observed_mask.shape == self.finite_state.shape):
            raise ArtifactError("Final target/state shapes differ.")
        if self.raw_targets.shape[0] != len(self.years) or max(self.years, default=2018) > 2018:
            raise ArtifactError("Final scope contains a post-2018 year.")
        if any(np.asarray(value).shape != self.raw_targets.shape[1:] for value in (
            self.training_edge_mask, self.reporting_expectation_mask, self.inference_mask,
        )):
            raise ArtifactError("Final masks do not match the node universe.")
        if np.any(np.diag(self.training_edge_mask)) or np.any(np.diag(self.reporting_expectation_mask)):
            raise ArtifactError("Final creator-owned masks contain diagonal corridors.")
        if np.any(self.training_edge_mask & ~self.inference_mask) or np.any(self.reporting_expectation_mask & ~self.inference_mask):
            raise ArtifactError("Final causal masks escape the inference universe.")
        if not np.all(np.isfinite(self.finite_state)):
            raise ArtifactError("Final finite state contains non-finite values.")

    @property
    def feature_hash(self) -> str:
        return sha256_json({
            "schema_version": self.schema_version,
            "cutoff_year": self.cutoff_year,
            "node_order_hash": self.node_order_hash,
            "data_hash": self.data_hash,
            "training_mask_hash": self.training_mask_hash,
            "reporting_mask_hash": self.reporting_mask_hash,
            "inference_universe_hash": self.inference_universe_hash,
        })

    def training_rows(self, *, include_target_zero: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return eligible historical rows and log targets; never opens new data."""
        eligible = self.training_edge_mask[None, :, :] & self.observed_mask
        eligible &= np.isfinite(self.raw_targets)
        if not include_target_zero:
            eligible[0] = False
        year_indices, source_indices, destination_indices = np.where(eligible)
        values = np.log1p(self.raw_targets[year_indices, source_indices, destination_indices])
        return (
            np.column_stack((year_indices, source_indices, destination_indices)).astype(np.int64),
            values.astype(np.float32),
            np.asarray(self.years, dtype=np.int64)[year_indices],
        )


def build_final_scope(graph_dir: Path | str, *, cutoff_year: int = 2018) -> FinalTrainingCapability:
    """Build the one permitted final training scope.

    ``ScopedRepository`` performs creator-owned universe/mask validation.  We
    call only historical slice APIs and never its scoring/prediction views.
    """
    if int(cutoff_year) != 2018:
        raise ArtifactError("Plan-2 final training is fixed to cutoff year 2018.")
    repository = ScopedRepository(graph_dir, max_allowed_year=2018)
    raw = repository.load_year_slice("raw_targets", START_YEAR, cutoff_year)
    observed = repository.load_year_slice("observed_mask", START_YEAR, cutoff_year).astype(bool)
    legacy = repository.load_year_slice("legacy_state", START_YEAR, cutoff_year)
    inference = repository.load_static("inference_mask").astype(bool)
    training_mask = repository.load_causal_mask("training", cutoff_year).astype(bool)
    reporting_mask = repository.load_causal_mask("reporting", cutoff_year).astype(bool)
    if raw.shape[1:] != inference.shape:
        raise ArtifactError("Final targets and inference universe differ.")
    finite_state = np.where(observed, raw, legacy).astype(np.float32, copy=False)
    if not np.all(np.isfinite(finite_state)):
        raise ArtifactError("Final historical state contains non-finite values.")
    training_rows = (
        training_mask[None, :, :] & observed & np.isfinite(raw)
    )
    training_rows[0] = False
    years = tuple(range(START_YEAR, cutoff_year + 1))
    return FinalTrainingCapability(
        schema_version=FINAL_SCOPE_SCHEMA,
        cutoff_year=int(cutoff_year), years=years,
        raw_targets=np.array(raw, copy=True), observed_mask=np.array(observed, copy=True),
        finite_state=np.array(finite_state, copy=True),
        training_edge_mask=np.array(training_mask, copy=True),
        reporting_expectation_mask=np.array(reporting_mask, copy=True),
        inference_mask=np.array(inference, copy=True),
        node_labels=tuple(repository.node_universe.labels),
        node_order_hash=sha256_json(list(repository.node_universe.labels)),
        data_hash=sha256_array(np.asarray(raw)),
        training_mask_hash=sha256_array(training_mask),
        reporting_mask_hash=sha256_array(reporting_mask),
        inference_universe_hash=sha256_array(inference),
        training_row_count=int(training_rows.sum()),
    )


def fit_final_preprocessor(values: np.ndarray, *, feature_names: Iterable[str], fit_years: Iterable[int]) -> FittedPreprocessorBundle:
    """Fit preprocessing on historical training values exactly once."""
    years = tuple(int(year) for year in fit_years)
    if not years or max(years) > 2018:
        raise ArtifactError("Final preprocessing may fit only through 2018.")
    return FittedPreprocessorBundle.fit_training_only(
        np.asarray(values), feature_names=feature_names, fit_years=years,
    )
