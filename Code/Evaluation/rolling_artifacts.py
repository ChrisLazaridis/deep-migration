"""Prediction-only and scored rolling artifact contracts."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from Comparison.io import atomic_parquet_write, parquet_read_checked
from Comparison.contracts import SURGE_PROBABILITY_THRESHOLD
from Scientific_Protocol.artifacts import ArtifactError
from Evaluation.flow import FlowReconstructionError, canonical_log_to_flow


PREDICTION_ONLY_SCHEMA = "methodology_v2_prediction_only_rolling_v3"
PREDICTION_ONLY_COLUMNS = (
    "schema_version",
    "model_family",
    "condition",
    "seed",
    "target_year",
    "training_cutoff",
    "selected_config_name",
    "year_idx",
    "source_idx",
    "destination_idx",
    "nationality",
    "destination",
    "corridor",
    "predicted_log",
    "predicted_flow",
    "prediction_kind",
    "surge_probability",
    "predicted_surge",
    "inference_eligible",
    "training_edge",
    "previous_log",
    "prev_log_used",
    "prev_flow",
    "prev_flow_used",
    "prev_lag_source",
    "used_recursive_lag",
    "inference_status",
)
PREDICTION_ONLY_FORBIDDEN_COLUMNS = frozenset({
    "true_flow",
    "true_log",
    "target_observed",
    "current_year_observed",
    "current_year_observed_country",
    "current_year_observed_mask",
    "metric_eligible",
    "eligible",
    "evaluation_edge_eligible",
    "per_corridor_eval_eligible",
    "world_total",
    "world_total_available",
    "world_mass_eval_eligible",
    "mass_truth",
    "mass_truth_available",
    "mass_truth_source",
    "mass_prediction_eligible",
    "expected_bilateral_corridor",
    "expected_corridor_count",
    "observed_expected_corridor_count",
    "missing_expected_corridor_count",
    "destination_reporting_complete",
})


def _scalar_identity(frame: pd.DataFrame, name: str) -> Any:
    values = frame[name].drop_duplicates().tolist()
    if len(values) != 1:
        raise ArtifactError(f"Prediction-only artifact field {name!r} is not scalar.")
    return values[0]


def _same_identity(actual: Any, expected: Any) -> bool:
    if actual is None and expected is None:
        return True
    try:
        if bool(pd.isna(actual)) and bool(pd.isna(expected)):
            return True
    except (TypeError, ValueError):
        pass
    return actual == expected


def validate_prediction_only_frame(
    frame: pd.DataFrame,
    *,
    expected: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """Validate immutable flow or classifier rows without opening target truth.

    Args:
        frame: Prediction rows covering one inference universe, [M].
        expected: Optional scalar identity fields to require.

    Returns:
        Copy of the frame projected to the locked schema.

    Raises:
        ArtifactError: If schema, prediction kind, probabilities, or identity is invalid.
    """
    if not isinstance(frame, pd.DataFrame):
        raise ArtifactError("Prediction-only artifact must be a DataFrame.")
    if set(frame.columns) != set(PREDICTION_ONLY_COLUMNS):
        missing = sorted(set(PREDICTION_ONLY_COLUMNS) - set(frame.columns))
        extra = sorted(set(frame.columns) - set(PREDICTION_ONLY_COLUMNS))
        raise ArtifactError(
            f"Prediction-only artifact schema mismatch: missing={missing}, extra={extra}."
        )
    forbidden = PREDICTION_ONLY_FORBIDDEN_COLUMNS & set(frame.columns)
    if forbidden:
        raise ArtifactError(f"Prediction-only artifact contains target-derived fields: {sorted(forbidden)}.")
    if frame.empty:
        raise ArtifactError("Prediction-only artifact has no inference rows.")
    if set(frame["schema_version"].astype(str)) != {PREDICTION_ONLY_SCHEMA}:
        raise ArtifactError("Prediction-only artifact schema version is unsupported.")
    if not frame["inference_eligible"].astype(bool).all():
        raise ArtifactError("Prediction-only artifact contains non-inference rows.")
    if not frame["training_edge"].isin([True, False]).all():
        raise ArtifactError("Prediction-only artifact contains non-boolean training-edge values.")
    pair_columns = ["target_year", "source_idx", "destination_idx"]
    if frame.duplicated(pair_columns).any():
        raise ArtifactError("Prediction-only artifact contains duplicate prediction keys.")
    kinds = set(frame["prediction_kind"].astype(str))
    if not kinds <= {"log_flow", "surge_probability"} or len(kinds) != 1:
        raise ArtifactError("Prediction-only artifact mixes or lacks prediction kinds.")
    families = set(frame["model_family"].astype(str))
    if len(families) != 1:
        raise ArtifactError("Prediction-only artifact mixes model families.")
    kind = next(iter(kinds))
    family = next(iter(families))
    if (family == "surge_logistic") != (kind == "surge_probability"):
        raise ArtifactError("Prediction kind does not match the model family.")
    for name in ("previous_log", "prev_flow_used"):
        if not np.all(np.isfinite(frame[name].to_numpy(dtype=np.float64))):
            raise ArtifactError(f"Prediction-only artifact contains non-finite {name}.")
    if kind == "log_flow":
        for name in ("predicted_log", "predicted_flow"):
            if not np.all(np.isfinite(frame[name].to_numpy(dtype=np.float64))):
                raise ArtifactError(f"Prediction-only artifact contains non-finite {name}.")
        if frame["surge_probability"].notna().any():
            raise ArtifactError("Flow predictions cannot include classifier probabilities.")
    else:
        probabilities = frame["surge_probability"].to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(probabilities)) or np.any(
            (probabilities < 0.0) | (probabilities > 1.0)
        ):
            raise ArtifactError("Classifier predictions must have probabilities in [0, 1].")
        if frame[["predicted_log", "predicted_flow"]].notna().any().any():
            raise ArtifactError("Classifier artifacts cannot contain flow predictions.")
        if not frame["predicted_surge"].isin([True, False]).all():
            raise ArtifactError("Classifier predictions must contain binary decisions.")
        expected_decisions = probabilities >= SURGE_PROBABILITY_THRESHOLD
        if not np.array_equal(
            frame["predicted_surge"].to_numpy(dtype=bool), expected_decisions,
        ):
            raise ArtifactError("Classifier decisions disagree with the locked 0.5 cutoff.")
    if frame["target_year"].astype(int).nunique() != 1:
        raise ArtifactError("Prediction-only artifact contains multiple target years.")
    if frame["training_cutoff"].astype(int).nunique() != 1:
        raise ArtifactError("Prediction-only artifact contains multiple training cutoffs.")
    if int(_scalar_identity(frame, "training_cutoff")) >= int(_scalar_identity(frame, "target_year")):
        raise ArtifactError("Prediction-only artifact training cutoff reaches its target year.")
    if expected is not None:
        for name, value in expected.items():
            if name not in frame:
                raise ArtifactError(f"Prediction-only artifact lacks identity field {name!r}.")
            actual = _scalar_identity(frame, name)
            if not _same_identity(actual, value):
                raise ArtifactError(
                    f"Prediction-only artifact identity mismatch in {name}: {actual!r} != {value!r}."
                )
    return frame.loc[:, list(PREDICTION_ONLY_COLUMNS)].copy()


def build_prediction_only_frame(
    *,
    capability: Any,
    prediction: Any | None,
    model_family: str,
    condition: str | None,
    seed: int | None,
    training_cutoff: int,
    selected_config_name: str,
    prediction_kind: str = "log_flow",
    surge_probabilities: Any | None = None,
    predicted_surge: Any | None = None,
) -> pd.DataFrame:
    """Build cutoff-safe flow or classifier predictions and their prior state.

    Args:
        capability: Sealed provider capability for the target year.
        prediction: Log-flow matrix, [nodes, nodes], or null for a classifier.
        model_family: Registry family name.
        condition: Model condition recorded in the unit identity.
        seed: Model seed, or null for a deterministic model.
        training_cutoff: Last year visible to model fitting.
        selected_config_name: Resolved selection source name.
        prediction_kind: Either ``log_flow`` or ``surge_probability``.
        surge_probabilities: Pair-aligned positive-class probabilities, [M].
        predicted_surge: Pair-aligned binary decisions, [M].

    Returns:
        Prediction-only rows covering the exact inference universe.

    Raises:
        ArtifactError: If predictions do not match the inference contract.
    """
    inference = np.asarray(capability.prediction.prediction_eligible, dtype=bool)  # [N, N]
    if prediction_kind not in {"log_flow", "surge_probability"}:
        raise ArtifactError("Unsupported prediction-only kind.")
    rows, columns = np.where(inference)
    if prediction_kind == "log_flow":
        predicted = np.asarray(prediction, dtype=np.float64)  # [N, N]
        if predicted.shape != inference.shape:
            raise ArtifactError("Prediction-only matrix does not match the inference universe.")
        if not np.all(np.isfinite(predicted[inference])):
            raise ArtifactError("Prediction-only matrix is non-finite on the inference universe.")
        try:
            predicted_flow = canonical_log_to_flow(
                predicted[rows, columns], context="rolling prediction-only artifact"
            )  # [M]
        except FlowReconstructionError as exc:
            raise ArtifactError(str(exc)) from exc
        probability_values = np.full(len(rows), np.nan, dtype=np.float64)  # [M]
        decision_values = np.zeros(len(rows), dtype=bool)  # [M]
        predicted_log_values = predicted[rows, columns]  # [M]
    else:
        if prediction is not None or surge_probabilities is None or predicted_surge is None:
            raise ArtifactError("Classifier rows require probabilities and decisions only.")
        probability_values = np.asarray(surge_probabilities, dtype=np.float64).reshape(-1)  # [M]
        raw_decisions = np.asarray(predicted_surge).reshape(-1)  # [M]
        if (
            raw_decisions.shape != (len(rows),)
            or not np.isin(raw_decisions, (False, True, 0, 1)).all()
        ):
            raise ArtifactError("Classifier decisions must be binary and pair-aligned.")
        decision_values = raw_decisions.astype(bool)  # [M]
        if probability_values.shape != (len(rows),):
            raise ArtifactError("Classifier predictions do not cover the inference universe.")
        if (
            not np.all(np.isfinite(probability_values))
            or np.any((probability_values < 0.0) | (probability_values > 1.0))
        ):
            raise ArtifactError("Classifier probabilities are not finite values in [0, 1].")
        if not np.array_equal(
            decision_values, probability_values >= SURGE_PROBABILITY_THRESHOLD,
        ):
            raise ArtifactError("Classifier decisions disagree with the locked 0.5 cutoff.")
        predicted_log_values = np.full(len(rows), np.nan, dtype=np.float64)  # [M]
        predicted_flow = np.full(len(rows), np.nan, dtype=np.float64)  # [M]
    if not len(rows):
        raise ArtifactError("Prediction-only artifact has an empty inference universe.")
    labels = tuple(str(value) for value in capability.prediction.node_labels)
    if len(labels) != inference.shape[0]:
        raise ArtifactError("Prediction-only node labels do not match prediction geometry.")
    previous_flow = np.asarray(capability.prediction.state_before, dtype=np.float64)[rows, columns]
    previous_log = np.log1p(np.maximum(previous_flow, 0.0))
    training_edge = np.asarray(capability.training.training_edge_mask, dtype=bool)
    if training_edge.shape != inference.shape:
        raise ArtifactError("Prediction-only training-edge mask does not match the inference universe.")
    previous_source = getattr(capability.prediction, "previous_lag_source", None)
    if previous_source is None:
        observed_history = getattr(capability.training, "observed_mask", None)
        if observed_history is not None and np.asarray(observed_history).ndim == 3:
            previous_observed = np.asarray(observed_history, dtype=bool)[-1, rows, columns]
            private_state = bool(getattr(capability.prediction, "private_state_applied", False))
            previous_source = np.where(
                previous_observed,
                "observed",
                "recursive_model_prediction" if private_state else "pretest_finite_state",
            )
        else:
            previous_source = np.full(len(rows), "pretest_finite_state", dtype=object)
    else:
        previous_source = np.asarray(previous_source).astype(str)
        if previous_source.shape == inference.shape:
            previous_source = previous_source[rows, columns]
        elif previous_source.shape != (len(rows),):
            raise ArtifactError("Prediction-only lag-source field is not pair-aligned.")
    frame = pd.DataFrame({
        "schema_version": PREDICTION_ONLY_SCHEMA,
        "model_family": str(model_family),
        "condition": condition,
        "seed": seed,
        "target_year": int(capability.prediction.target_year),
        "training_cutoff": int(training_cutoff),
        "selected_config_name": str(selected_config_name),
        "year_idx": int(len(tuple(capability.training.years))),
        "source_idx": rows.astype(np.int64),
        "destination_idx": columns.astype(np.int64),
        "nationality": [labels[index] for index in rows],
        "destination": [labels[index] for index in columns],
        "corridor": [f"{source}_{destination}" for source, destination in zip(rows, columns)],
        "predicted_log": predicted_log_values,
        "predicted_flow": predicted_flow,
        "prediction_kind": np.full(len(rows), prediction_kind, dtype=object),
        "surge_probability": probability_values,
        "predicted_surge": decision_values,
        "inference_eligible": np.ones(len(rows), dtype=bool),
        "training_edge": training_edge[rows, columns],
        "previous_log": previous_log,
        "prev_log_used": previous_log,
        "prev_flow": previous_flow,
        "prev_flow_used": previous_flow,
        "prev_lag_source": previous_source,
        "used_recursive_lag": previous_source == "recursive_model_prediction",
        "inference_status": np.full(len(rows), "predicted", dtype=object),
    })
    return validate_prediction_only_frame(frame)


def write_prediction_only_frame(path: Path | str, frame: pd.DataFrame) -> tuple[Path, str]:
    validated = validate_prediction_only_frame(frame)
    destination = Path(path)
    digest = atomic_parquet_write(destination, validated)
    return destination, digest


def read_prediction_only_frame(
    path: Path | str,
    *,
    expected_sha256: str | None = None,
    expected: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    frame = parquet_read_checked(path, expected_sha256)
    return validate_prediction_only_frame(frame, expected=expected)


def prediction_matrix_from_frame(frame: pd.DataFrame, capability: Any) -> np.ndarray:
    """Build the finite matrix used to cross the held-out truth barrier.

    For classification models the prior log-flow reference authorizes the same
    observed-lag cohort while the model's probabilities remain the only output.

    Args:
        frame: Validated prediction-only rows.
        capability: Sealed target-year provider capability.

    Returns:
        Log-flow predictions or prior references, [nodes, nodes], float64.
    """
    validated = validate_prediction_only_frame(frame)
    inference = np.asarray(capability.prediction.prediction_eligible, dtype=bool)
    source_values = validated["source_idx"].to_numpy(dtype=int)
    destination_values = validated["destination_idx"].to_numpy(dtype=int)
    if (
        np.any(source_values < 0)
        or np.any(destination_values < 0)
        or np.any(source_values >= inference.shape[0])
        or np.any(destination_values >= inference.shape[1])
    ):
        raise ArtifactError("Prediction-only artifact contains out-of-bounds prediction keys.")
    rows, columns = np.where(inference)
    actual = set(zip(
        source_values, destination_values,
    ))
    expected = set(zip(rows.astype(int), columns.astype(int)))
    if actual != expected:
        raise ArtifactError("Prediction-only artifact does not exactly cover the inference universe.")
    matrix = np.zeros_like(inference, dtype=np.float64)
    kind = str(validated["prediction_kind"].iloc[0])
    matrix_values = (
        validated["predicted_log"].to_numpy(dtype=np.float64)
        if kind == "log_flow"
        else validated["previous_log"].to_numpy(dtype=np.float64)
    )
    matrix[source_values, destination_values] = matrix_values
    if not np.all(np.isfinite(matrix[inference])):
        raise ArtifactError("Prediction-only artifact reconstructs non-finite inference values.")
    return matrix
