"""Pure classification baseline for the project's annual surge event."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from Comparison.contracts import SURGE_PROBABILITY_THRESHOLD, SURGE_THRESHOLD
from Scientific_Protocol.methodology_artifacts import ArtifactError
from Tuning.families import SURGE_C_VALUES
from Tuning.selection_registry import (
    registry_path,
    selection_record,
    write_selection_registry,
)


PROBABILITY_THRESHOLD = SURGE_PROBABILITY_THRESHOLD


def surge_labels(target_log: Any, previous_log: Any) -> np.ndarray:
    """Classify annual log-flow changes using the locked surge threshold.

    Args:
        target_log: Observed target log-flow values, [N], float64.
        previous_log: Prior-state log-flow values, [N], float64.

    Returns:
        Binary surge labels, [N], int64.

    Raises:
        ArtifactError: If the arrays differ in shape or contain non-finite values.
    """
    target = np.asarray(target_log, dtype=np.float64).reshape(-1)  # [N]
    previous = np.asarray(previous_log, dtype=np.float64).reshape(-1)  # [N]
    if target.shape != previous.shape or not (
        np.all(np.isfinite(target)) and np.all(np.isfinite(previous))
    ):
        raise ArtifactError("Surge labels require aligned finite log-flow arrays.")
    return (target - previous > SURGE_THRESHOLD).astype(np.int64)  # [N]


def fit_classifier(
    features: Any,
    labels: Any,
    *,
    regularization: float,
) -> tuple[LogisticRegression | None, int | None]:
    """Fit a class-balanced logistic model or retain a constant training class.

    Args:
        features: Lagged log-flow feature matrix, [N, 1], float64.
        labels: Binary surge labels aligned to features, [N], integer.
        regularization: Positive inverse L2 penalty selected from the fixed grid.

    Returns:
        A logistic estimator and null constant class, or a null estimator and
        the sole class when the training rows contain one class.

    Raises:
        ArtifactError: If shapes, values, labels, or regularization are invalid.
    """
    x = np.asarray(features, dtype=np.float64)  # [N, 1]
    y = np.asarray(labels, dtype=np.int64).reshape(-1)  # [N]
    if (
        x.ndim != 2 or x.shape[1] != 1 or len(x) != len(y) or len(y) == 0
        or not np.all(np.isfinite(x)) or not np.isin(y, (0, 1)).all()
        or float(regularization) not in SURGE_C_VALUES
    ):
        raise ArtifactError("Surge logistic training data or regularization is invalid.")
    classes = np.unique(y)
    if len(classes) == 1:
        return None, int(classes[0])
    estimator = LogisticRegression(
        C=float(regularization),
        class_weight="balanced",
        random_state=0,
        solver="lbfgs",
        max_iter=1000,
    )
    estimator.fit(x, y)
    return estimator, None


def predict_probabilities(
    estimator: LogisticRegression | None,
    constant_class: int | None,
    features: Any,
) -> np.ndarray:
    """Return positive-class probabilities for lagged log-flow features.

    Args:
        estimator: Fitted binary logistic estimator, or null for a constant fit.
        constant_class: Sole class when ``estimator`` is null.
        features: Lagged log-flow feature matrix, [N, 1], float64.

    Returns:
        Positive-class probabilities, [N], float64.

    Raises:
        ArtifactError: If the model or input feature contract is malformed.
    """
    x = np.asarray(features, dtype=np.float64)  # [N, 1]
    if x.ndim != 2 or x.shape[1] != 1 or not np.all(np.isfinite(x)):
        raise ArtifactError("Surge inference features must be finite with one column.")
    if estimator is None:
        if constant_class not in (0, 1):
            raise ArtifactError("Constant surge model lacks its binary class.")
        return np.full(len(x), float(constant_class), dtype=np.float64)  # [N]
    probabilities = np.asarray(estimator.predict_proba(x)[:, 1], dtype=np.float64)  # [N]
    if probabilities.shape != (len(x),) or not np.all(np.isfinite(probabilities)):
        raise ArtifactError("Surge logistic model produced invalid probabilities.")
    return probabilities


def binary_surge_metrics(true_labels: Any, predicted_labels: Any) -> dict[str, float | int]:
    """Calculate binary surge precision, recall, F1, and class counts.

    Args:
        true_labels: Observed binary labels, [N], integer.
        predicted_labels: Thresholded binary predictions, [N], integer.

    Returns:
        Precision, recall, F1, true count, and predicted count.

    Raises:
        ArtifactError: If labels do not align or are not binary.
    """
    truth = np.asarray(true_labels, dtype=np.int64).reshape(-1)  # [N]
    prediction = np.asarray(predicted_labels, dtype=np.int64).reshape(-1)  # [N]
    if (
        truth.shape != prediction.shape
        or not np.isin(truth, (0, 1)).all()
        or not np.isin(prediction, (0, 1)).all()
    ):
        raise ArtifactError("Surge metric inputs must be aligned binary labels.")
    true_positive = int(np.sum((truth == 1) & (prediction == 1)))
    predicted_count = int(np.sum(prediction == 1))
    true_count = int(np.sum(truth == 1))
    precision = true_positive / predicted_count if predicted_count else 0.0
    recall = true_positive / true_count if true_count else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "surge_precision": precision,
        "surge_recall": recall,
        "surge_f1": f1,
        "surge_count_true": true_count,
        "surge_count_predicted": predicted_count,
    }


def _fold_component(payload: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return the validated classifier component from one fold payload."""
    components = payload.get("components")
    component = components.get("surge_logistic") if isinstance(components, Mapping) else None
    if not isinstance(component, Mapping) or component.get("status") != "ready":
        raise ArtifactError("Surge HPO fold lacks its ready logistic provider component.")
    return component


def select_regularization(
    fold_payloads: Mapping[str, Mapping[str, Any]],
) -> tuple[float, dict[str, list[float]]]:
    """Select C by mean observed-lag surge F1 over expanding validation folds.

    Args:
        fold_payloads: Cutoff-safe provider payloads keyed by development fold.

    Returns:
        The selected C and each grid value's per-fold F1 scores.

    Raises:
        ArtifactError: If a fold has invalid training data or truth-gate behavior.
    """
    from Tuning.runners import _family_objects

    scores = {value: [] for value in SURGE_C_VALUES}
    for payload in fold_payloads.values():
        component = _fold_component(payload)
        features, capability, _ = _family_objects(component, "surge_logistic")
        train_x = np.asarray(features.rf_train_x, dtype=np.float64)  # [N, 1]
        train_y = surge_labels(
            features.rf_train_y, train_x[:, 0],
        )  # [N]
        validation_x = np.asarray(features.rf_validation_x, dtype=np.float64)  # [M, 1]
        pairs = np.asarray(features.rf_validation_pairs, dtype=np.int64)  # [M, 2]
        if len(validation_x) != len(pairs) or not len(pairs):
            raise ArtifactError("Surge HPO validation arrays do not align.")
        probabilities: dict[float, np.ndarray] = {}
        for value in SURGE_C_VALUES:
            model, constant = fit_classifier(train_x, train_y, regularization=value)
            probabilities[value] = predict_probabilities(model, constant, validation_x)

        inference = np.asarray(capability.prediction.prediction_eligible, dtype=bool)
        rows, columns = np.where(inference)
        if set(zip(pairs[:, 0].tolist(), pairs[:, 1].tolist())) != set(
            zip(rows.tolist(), columns.tolist())
        ):
            raise ArtifactError("Surge HPO validation rows differ from the inference universe.")
        barrier = np.zeros(inference.shape, dtype=np.float64)  # [nodes, nodes]
        barrier[pairs[:, 0], pairs[:, 1]] = probabilities[SURGE_C_VALUES[0]]
        scoring = component["scoring"]["truth_gate"].open_after_prediction(barrier)
        if int(getattr(component["scoring"]["truth_gate"], "reveal_count", 0)) != 1:
            raise ArtifactError("Surge HPO did not open its fold truth once after prediction.")
        eligible = np.asarray(scoring.metric_eligible, dtype=bool)[pairs[:, 0], pairs[:, 1]]  # [M]
        observed = np.asarray(scoring.observed_mask, dtype=bool)[pairs[:, 0], pairs[:, 1]]  # [M]
        raw = np.asarray(scoring.raw_targets, dtype=np.float64)[pairs[:, 0], pairs[:, 1]]  # [M]
        previous_log = np.log1p(
            np.asarray(capability.prediction.state_before, dtype=np.float64)[
                pairs[:, 0], pairs[:, 1]
            ]
        )  # [M]
        usable = eligible & observed & np.isfinite(raw) & np.isfinite(previous_log)
        if not usable.any():
            raise ArtifactError("Surge HPO development fold has no observed-lag labels.")
        truth = surge_labels(np.log1p(raw[usable]), previous_log[usable])  # [K]
        for value, fold_probabilities in probabilities.items():
            predicted = (fold_probabilities[usable] >= PROBABILITY_THRESHOLD).astype(np.int64)  # [K]
            scores[value].append(float(f1_score(truth, predicted, zero_division=0)))

    if not fold_payloads:
        raise ArtifactError("Surge HPO received no expanding development folds.")
    means = {value: float(np.mean(value_scores)) for value, value_scores in scores.items()}
    selected = min(SURGE_C_VALUES, key=lambda value: (-means[value], value))
    return selected, {str(value): scores[value] for value in SURGE_C_VALUES}


def run_hpo(config: Any, fold_payloads: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Select and publish the canonical class-balanced surge logistic C value.

    Args:
        config: Frozen experiment configuration containing output root and run ID.
        fold_payloads: Validated broad-phase expanding-fold payloads.

    Returns:
        Selection summary and registry path.
    """
    selected, fold_scores = select_regularization(fold_payloads)
    protocol = {
        "event": "target_log - previous_log > 0.35",
        "feature": "lag_log1p_flow",
        "candidates": list(SURGE_C_VALUES),
        "selection_metric": "mean_observed_lag_surge_f1",
        "tie_break": "smallest_C",
        "probability_threshold": PROBABILITY_THRESHOLD,
        "class_weight": "balanced",
        "fold_scores": fold_scores,
    }
    record = selection_record(
        family="surge_logistic",
        parameters={"C": selected},
        selected_trial=str(SURGE_C_VALUES.index(selected)),
        hpo_protocol=protocol,
        source_selection="expanding_development_fold_surge_f1",
    )
    path = registry_path(config.output_root)
    registry = write_selection_registry(
        path,
        run_id=config.run_id,
        selections={"surge_logistic": record},
        protocol_metadata={"surge_logistic": protocol},
    )
    return {
        "family": "surge_logistic",
        "selected_parameters": {"C": selected},
        "fold_scores": fold_scores,
        "completion_status": "selected",
        "selection_registry_path": str(path),
        "registry_completion_status": registry["completion_status"],
    }


def evaluate_surge_predictions(
    ledger: Any,
    *,
    threshold: float = PROBABILITY_THRESHOLD,
) -> dict[str, Any]:
    """Summarize class predictions over the canonical observed-lag cohort.

    Args:
        ledger: Classification-only scored ledger.
        threshold: Probability threshold used to assign the positive class.

    Returns:
        Summary counts and event metrics for the eligible cohort.

    Raises:
        ArtifactError: If the ledger lacks valid probabilities or labels.
    """
    if not 0.0 <= float(threshold) <= 1.0:
        raise ArtifactError("Surge probability threshold must be in [0, 1].")
    eligible = np.asarray(ledger["eligible"], dtype=bool)
    true_labels = np.asarray(ledger.loc[eligible, "true_surge"], dtype=np.int64)  # [K]
    probabilities = np.asarray(
        ledger.loc[eligible, "surge_probability"], dtype=np.float64,
    )  # [K]
    if not np.all(np.isfinite(probabilities)) or np.any(
        (probabilities < 0.0) | (probabilities > 1.0)
    ):
        raise ArtifactError("Surge result probabilities are outside [0, 1].")
    predicted_labels = (probabilities >= float(threshold)).astype(np.int64)  # [K]
    recorded_labels = np.asarray(
        ledger.loc[eligible, "predicted_surge"], dtype=np.int64,
    )  # [K]
    if not np.array_equal(recorded_labels, predicted_labels):
        raise ArtifactError("Surge decisions disagree with their recorded probability cutoff.")
    return {
        **binary_surge_metrics(true_labels, predicted_labels),
        "probability_threshold": float(threshold),
        "eligible_observed_lag_count": int(eligible.sum()),
        "prediction_row_count": int(len(ledger)),
    }
