"""Fold-local masks and capability-separated development bundles."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from .artifacts import ArtifactError, sha256_array, sha256_json
from .constants import DevelopmentFold, PROTOCOL_ID, SCHEMA_VERSION
from .scoped_data import (
    AdapterPredictionView,
    AdapterTrainingView,
    PredictionView,
    ScoringView,
    ScopedRepository,
    TrainingView,
)


@dataclass(frozen=True)
class FoldManifest:
    schema_version: str
    protocol_version: str
    fold_id: str
    train_end_year: int
    validation_year: int
    allowed_read_start_year: int
    allowed_read_end_year: int
    node_order_hash: str
    mask_hashes: dict[str, str]
    mask_counts: dict[str, int]
    data_hash: str
    preprocessor_input_boundary: int
    no_outer_test_access: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "protocol_version": self.protocol_version,
            "fold_id": self.fold_id,
            "train_end_year": self.train_end_year,
            "validation_year": self.validation_year,
            "allowed_read_range": [self.allowed_read_start_year, self.allowed_read_end_year],
            "node_order_hash": self.node_order_hash,
            "mask_hashes": dict(sorted(self.mask_hashes.items())),
            "mask_counts": dict(sorted(self.mask_counts.items())),
            "data_hash": self.data_hash,
            "preprocessor_input_boundary": self.preprocessor_input_boundary,
            "no_outer_test_access": self.no_outer_test_access,
        }


@dataclass(frozen=True)
class FoldAdapterCapability:
    """The only fold object a model adapter may receive.

    This is a deliberately constructed projection rather than a wrapper around
    ``FoldBundle``.  It has no repository, path, scorer, validation truth,
    validation mask, or target-year metric eligibility.
    """

    fold_id: str
    train_end_year: int
    validation_year: int
    training: AdapterTrainingView
    prediction: AdapterPredictionView
    fold_manifest: FoldManifest


class FoldScorer:
    """Orchestration-only scorer authority.

    Validation arrays are opened only after a prediction has been materialized.
    No instance is referenced by ``FoldAdapterCapability``.
    """

    def __init__(self, repository: ScopedRepository, fold: DevelopmentFold, *, prediction_eligible: np.ndarray,
                 training_edge_mask: np.ndarray, previous_observed: np.ndarray) -> None:
        self._repository = repository
        self._fold = fold
        self._prediction_eligible = np.asarray(prediction_eligible, dtype=bool).copy()
        self._training_edge_mask = np.asarray(training_edge_mask, dtype=bool).copy()
        self._previous_observed = np.asarray(previous_observed, dtype=bool).copy()

    def score(self, prediction_log: np.ndarray) -> ScoringView:
        prediction = np.asarray(prediction_log, dtype=np.float64)
        expected_shape = self._prediction_eligible.shape
        if prediction.shape != expected_shape:
            raise ArtifactError("Materialized validation prediction has the wrong shape.")
        # The scoring authority, not the adapter, loads withheld truth.
        raw = self._repository.load_year_slice(
            "raw_targets", self._fold.validation_year, self._fold.validation_year
        )[0]
        observed = self._repository.load_year_slice(
            "observed_mask", self._fold.validation_year, self._fold.validation_year
        )[0].astype(bool)
        eligible = (
            self._prediction_eligible
            & self._training_edge_mask
            & observed
            & self._previous_observed
            & np.isfinite(raw)
            & np.isfinite(prediction)
        )
        if np.any(eligible & ~observed):
            raise AssertionError("Scorer produced an eligibility mask outside observed validation truth.")
        return ScoringView(
            validation_year=self._fold.validation_year,
            raw_targets=raw,
            observed_mask=observed,
            metric_eligible=eligible,
            evaluation_edge_mask=np.array(self._training_edge_mask, copy=True),
            scoring_mode="development",
        )


@dataclass(frozen=True)
class FoldBundle:
    """Orchestration bundle; adapters receive only ``adapter_capability``."""

    fold: DevelopmentFold
    training: TrainingView
    prediction: PredictionView
    prediction_eligible: np.ndarray
    training_edge_mask: np.ndarray
    reporting_expectation_mask: np.ndarray
    fold_manifest: FoldManifest
    _scorer: FoldScorer

    def adapter_capability(self) -> FoldAdapterCapability:
        """Return a detached training/prediction projection for adapters."""
        training = AdapterTrainingView(
            years=tuple(self.training.years),
            raw_targets=np.array(self.training.raw_targets, copy=True),
            observed_mask=np.array(self.training.observed_mask, copy=True),
            finite_state=np.array(self.training.finite_state, copy=True),
            training_edge_mask=np.array(self.training_edge_mask, copy=True),
            node_labels=tuple(self.training.node_labels),
        )
        prediction = AdapterPredictionView(
            target_year=self.prediction.target_year,
            previous_year=self.prediction.previous_year,
            state_before=np.array(self.prediction.state_before, copy=True),
            prediction_eligible=np.array(self.prediction_eligible, copy=True),
            node_labels=tuple(self.prediction.node_labels),
            previous_lag_source=np.where(
                np.asarray(self.training.observed_mask[-1], dtype=bool),
                "observed", "pretest_finite_state",
            ),
        )
        return FoldAdapterCapability(
            fold_id=self.fold.fold_id,
            train_end_year=self.fold.train_end_year,
            validation_year=self.fold.validation_year,
            training=training,
            prediction=prediction,
            fold_manifest=self.fold_manifest,
        )

    def open_scoring(self, *, predictions_materialized: bool, prediction_log: np.ndarray | None = None) -> ScoringView:
        """Compatibility facade for orchestration callers only.

        New code must pass the actual materialized prediction.  The legacy
        boolean-only form is retained for existing fixtures and uses an
        explicit zero matrix solely to expose the same sealed truth schema;
        adapters never receive this method or its owning bundle.
        """
        if not predictions_materialized:
            raise ArtifactError("Scoring view is sealed until validation predictions are materialized.")
        if prediction_log is None:
            prediction_log = np.zeros_like(self.prediction_eligible, dtype=np.float64)
        return self._scorer.score(prediction_log)


def _mask_record(masks: dict[str, np.ndarray]) -> tuple[dict[str, str], dict[str, int]]:
    return (
        {key: sha256_array(value) for key, value in sorted(masks.items())},
        {key: int(np.asarray(value, dtype=bool).sum()) for key, value in sorted(masks.items())},
    )


def build_fold_artifacts(repository: ScopedRepository, fold: DevelopmentFold) -> FoldBundle:
    if fold.validation_year >= 2019:
        raise ArtifactError("Plan-1 folds cannot validate on outer-test years.")
    training = repository.open_training_view(fold)
    prediction = repository.open_prediction_view(fold)
    inference = np.asarray(training.inference_mask, dtype=bool)
    if inference.shape != training.training_edge_mask.shape:
        raise ArtifactError("Fold inference and training mask shapes differ.")

    # Reporting expectation is creator-owned historical observation, not a
    # local reconstruction.  Thus an observed zero counts while a finite
    # fallback/missing value cannot make a corridor reported.
    reporting = repository.load_causal_mask("reporting", fold.train_end_year)
    prediction_eligible = inference.copy()

    masks = {
        "prediction_eligible": prediction_eligible,
        "training_edge_mask": training.training_edge_mask,
        "reporting_expectation_mask": reporting,
    }
    mask_hashes, mask_counts = _mask_record(masks)
    node_order_hash = sha256_json(list(training.node_labels))
    manifest = FoldManifest(
        schema_version=SCHEMA_VERSION,
        protocol_version=PROTOCOL_ID,
        fold_id=fold.fold_id,
        train_end_year=fold.train_end_year,
        validation_year=fold.validation_year,
        allowed_read_start_year=training.years[0],
        allowed_read_end_year=fold.validation_year,
        node_order_hash=node_order_hash,
        mask_hashes=mask_hashes,
        mask_counts=mask_counts,
        data_hash=repository.data_fingerprint(
            start_year=training.years[0], end_year=fold.validation_year,
            mask_cutoff_year=fold.train_end_year,
        ),
        preprocessor_input_boundary=fold.train_end_year,
        no_outer_test_access=True,
    )
    # The scorer is constructed only in the orchestration layer.  It is not
    # reachable from the detached capability returned above.
    scorer = FoldScorer(
        repository, fold, prediction_eligible=prediction_eligible,
        training_edge_mask=training.training_edge_mask,
        previous_observed=training.observed_mask[-1],
    )
    bundle = FoldBundle(
        fold=fold,
        training=training,
        prediction=prediction,
        prediction_eligible=prediction_eligible,
        training_edge_mask=training.training_edge_mask,
        reporting_expectation_mask=reporting,
        fold_manifest=manifest,
        _scorer=scorer,
    )
    return bundle


def fold_manifest_payload(bundle: FoldBundle) -> dict[str, Any]:
    payload = bundle.fold_manifest.to_dict()
    payload["capabilities"] = {
        "training": ["raw_targets_through_train_end", "finite_state_through_train_end"],
        "prediction": ["target_free_state_before_validation", "prediction_eligible"],
        "scoring": ["withheld_validation_truth_after_prediction"],
    }
    payload["adapter_boundary"] = {
        "object": "FoldAdapterCapability",
        "excludes": [
            "validation_truth", "validation_observation_mask", "metric_eligible",
            "scoring_authority", "repository", "path_handles",
        ],
    }
    return payload
