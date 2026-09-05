"""Frozen, parameter-free causal baseline rules for Plan-3 evaluation."""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from Models.fusion_parliament import rolling_log_reference_from_state
from Scientific_Protocol.artifacts import ArtifactError, sha256_json

from .contracts import AdapterCapability, ModelDescriptor, PredictionOutput, PredictionRequest, audit_adapter_surface


BASELINE_SPEC_SCHEMA = "scientific_deterministic_baseline_spec_v1"
BASELINE_CONDITIONS = (
    "persistence",
    "rolling_mean_3",
    "rolling_mean_5",
    "rolling_median_5",
    "linear_drift_5",
    "exponentially_weighted_mean_5",
    "residual_anchor",
    "destination_scaled_persistence",
)


def _formula(condition: str) -> dict[str, Any]:
    formulas = {
        "persistence": {
            "predict_log": "log1p(x_state[t-1])",
            "window": 1,
        },
        "rolling_mean_3": {
            "predict_log": "mean(log1p(x_state[t-3:t]))",
            "window": 3,
        },
        "rolling_mean_5": {
            "predict_log": "canonical_rolling_log_reference_from_state(window=5)",
            "window": 5,
            "canonical_dependency": "Models.fusion_parliament.rolling_log_reference_from_state",
        },
        "rolling_median_5": {
            "predict_log": "median(log1p(x_state[t-5:t]))",
            "window": 5,
        },
        "linear_drift_5": {
            "predict_log": "OLS(log1p(x_state[t-5:t]), time=-4..0).predict(1)",
            "window": 5,
            "minimum_observations": 3,
            "fallback": "persistence",
        },
        "exponentially_weighted_mean_5": {
            "predict_log": "weighted_mean(log1p(x_state[t-5:t]), weights=1,2,4,8,16)",
            "window": 5,
            "weights_oldest_to_newest": [1, 2, 4, 8, 16],
        },
        "residual_anchor": {
            "predict_log": "canonical_rolling_log_reference_from_state(window=5)",
            "window": 5,
            "mathematically_equivalent_to": "rolling_mean_5",
            "canonical_dependency": "Models.fusion_parliament.rolling_log_reference_from_state",
        },
        "destination_scaled_persistence": {
            "predict_flow": "x_state[t-1,i,j] * sum_i(x_state[t-1,i,j]) / sum_i(x_state[t-2,i,j])",
            "fallback": "persistence_when_prior_destination_total_nonpositive",
        },
    }
    try:
        return formulas[condition]
    except KeyError as exc:
        raise ArtifactError(f"Unknown deterministic baseline {condition}.") from exc


def build_baseline_spec(*, test_fixture: bool = False) -> dict[str, Any]:
    """Return immutable rule metadata; this has no fitted state or parameters."""
    rules = []
    for condition in BASELINE_CONDITIONS:
        family = "rolling_mean" if condition.startswith("rolling_mean_") else condition
        formula = _formula(condition)
        rules.append(
            {
                "family": "naive_baseline",
                "condition": condition,
                "predictor_family_id": family,
                "formula_schema": formula,
                "mathematically_equivalent_to": formula.get(
                    "mathematically_equivalent_to"
                ),
                "primary_result": formula.get("mathematically_equivalent_to") is None,
            }
        )
    payload = {
        "schema_version": BASELINE_SPEC_SCHEMA,
        "rules": rules,
        "state_contract": {
            "contract_scope": "historical_frozen_v1_reference_only",
            "private_causal_state_only": True,
            "direct_observation_updates_state": True,
            "missing_inference_uses_own_prediction": True,
            "missing_non_inference_uses_carry_forward": True,
            "observed_zero_is_observed": True,
            "target_year_truth_available_to_adapter": False,
        },
        "training_required": False,
        "hpo_required": False,
        "production_eligible": not test_fixture,
        "evaluation_eligible": not test_fixture,
        "test_fixture": bool(test_fixture),
        "outer_test_accessed": False,
    }
    return {**payload, "specification_hash": sha256_json(payload)}


def validate_baseline_spec(
    spec: Mapping[str, Any], *, production: bool = True
) -> dict[str, Any]:
    value = dict(spec)
    expected_hash = value.pop("specification_hash", None)
    if (
        value.get("schema_version") != BASELINE_SPEC_SCHEMA
        or tuple(rule.get("condition") for rule in value.get("rules", ()))
        != BASELINE_CONDITIONS
        or sha256_json(value) != expected_hash
    ):
        raise ArtifactError("Deterministic baseline specification is malformed.")
    rules = value["rules"]
    families = {str(rule["predictor_family_id"]) for rule in rules}
    if len(families) != 7:
        raise ArtifactError("Baseline specification must contain seven families.")
    aliases = [rule for rule in rules if rule.get("mathematically_equivalent_to")]
    if aliases != [
        next(rule for rule in rules if rule["condition"] == "residual_anchor")
    ] or aliases[0]["mathematically_equivalent_to"] != "rolling_mean_5":
        raise ArtifactError("Residual-anchor alias declaration is invalid.")
    if any(
        not isinstance(rule.get("primary_result"), bool)
        or rule["primary_result"]
        != (rule.get("mathematically_equivalent_to") is None)
        for rule in rules
    ):
        raise ArtifactError("Deterministic primary-result annotations are invalid.")
    if production and (
        value.get("test_fixture") is True
        or value.get("production_eligible") is not True
        or value.get("evaluation_eligible") is not True
    ):
        raise ArtifactError("Production evaluation rejects fixture baseline manifests.")
    return dict(spec)


def baseline_descriptor_entries(spec: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Create distinct rule identities without inventing checkpoints or seeds."""
    validated = validate_baseline_spec(spec, production=False)
    entries = []
    for rule in validated["rules"]:
        condition = str(rule["condition"])
        definition_hash = sha256_json(rule)
        entries.append(
            {
                "artifact_kind": "deterministic_rule_spec",
                "artifact_sha256": validated["specification_hash"],
                "model_definition_sha256": definition_hash,
                "artifact_owner": "evaluation",
                "family": "naive_baseline",
                "condition": condition,
                "seed": None,
                "seed_invariant": True,
                "model_identity": f"naive_baseline:{condition}:deterministic",
                "checkpoint_sha256": None,
                "selected_config_hash": None,
                "feature_hash": None,
                "pairing_lineage_id": None,
                "formula_schema": dict(rule["formula_schema"]),
                "mathematically_equivalent_to": rule.get(
                    "mathematically_equivalent_to"
                ),
                "primary_result": bool(rule["primary_result"]),
                "training_required": False,
                "hpo_required": False,
                "comparison_included": True,
                "ablation_included": False,
                "production_eligible": validated["production_eligible"],
                "evaluation_eligible": validated["evaluation_eligible"],
                "test_fixture": validated["test_fixture"],
                "completion_status": "completed",
            }
        )
    return entries


class DeterministicBaselineAdapter:
    """Formula-only adapter consuming only the request's model-private state."""

    def __init__(self, descriptor: ModelDescriptor, capability: AdapterCapability) -> None:
        self.descriptor = descriptor
        self.capability = capability
        self._condition = descriptor.condition
        if descriptor.entry.get("artifact_kind") != "deterministic_rule_spec":
            raise ArtifactError("Deterministic adapter requires a rule-spec descriptor.")
        audit_adapter_surface(self)

    @staticmethod
    def _persistence(request: PredictionRequest) -> np.ndarray:
        return np.log1p(
            request.state_history[-1, request.source_indices, request.destination_indices]
        )

    def _rolling(self, request: PredictionRequest, *, window: int, median: bool) -> tuple[np.ndarray, np.ndarray]:
        if len(request.state_history) < window:
            return self._persistence(request), np.full(
                len(request.source_indices), "insufficient_history_persistence", dtype=object
            )
        values = np.log1p(
            request.state_history[-window:, request.source_indices, request.destination_indices]
        )
        reducer = np.median if median else np.mean
        return reducer(values, axis=0), np.full(len(values[0]), "formula", dtype=object)

    def _linear_drift(self, request: PredictionRequest) -> tuple[np.ndarray, np.ndarray]:
        history = request.state_history[-5:]
        if len(history) < 3:
            return self._persistence(request), np.full(
                len(request.source_indices), "persistence_fallback_insufficient_history", dtype=object
            )
        values = np.log1p(history[:, request.source_indices, request.destination_indices])
        time = np.arange(-len(history) + 1, 1, dtype=np.float64)
        centered = time - time.mean()
        slope = (centered[:, None] * (values - values.mean(axis=0))).sum(axis=0) / np.square(centered).sum()
        return values.mean(axis=0) + slope * (1.0 - time.mean()), np.full(
            len(request.source_indices), "formula", dtype=object
        )

    def _destination_scaled(self, request: PredictionRequest) -> tuple[np.ndarray, np.ndarray]:
        history = request.state_history
        previous = history[-1]
        if len(history) < 2:
            return self._persistence(request), np.full(
                len(request.source_indices), "persistence_fallback_insufficient_history", dtype=object
            )
        prior = history[-2]
        mask = self.capability.prediction_mask
        previous_totals = np.where(mask, previous, 0.0).sum(axis=0)
        prior_totals = np.where(mask, prior, 0.0).sum(axis=0)
        denominator_positive = prior_totals > 0
        growth = np.ones_like(previous_totals, dtype=np.float64)
        growth[denominator_positive] = (
            previous_totals[denominator_positive] / prior_totals[denominator_positive]
        )
        values = previous[request.source_indices, request.destination_indices] * growth[
            request.destination_indices
        ]
        status = np.where(
            denominator_positive[request.destination_indices],
            "formula",
            "persistence_fallback_zero_destination_total",
        )
        return np.log1p(np.maximum(values, 0.0)), status.astype(object)

    def predict(self, request: PredictionRequest) -> PredictionOutput:
        condition = self._condition
        if condition == "persistence":
            prediction, status = self._persistence(request), np.full(
                len(request.source_indices), "formula", dtype=object
            )
        elif condition == "rolling_mean_3":
            prediction, status = self._rolling(request, window=3, median=False)
        elif condition == "rolling_median_5":
            prediction, status = self._rolling(request, window=5, median=True)
        elif condition in {"rolling_mean_5", "residual_anchor"}:
            if len(request.state_history) < 5:
                prediction, status = self._persistence(request), np.full(
                    len(request.source_indices), "insufficient_history_persistence", dtype=object
                )
            else:
                reference = rolling_log_reference_from_state(
                    request.state_before, request.target_index, window=5
                )
                prediction = reference[request.source_indices, request.destination_indices]
                status = np.full(len(prediction), "canonical_reference", dtype=object)
        elif condition == "linear_drift_5":
            prediction, status = self._linear_drift(request)
        elif condition == "exponentially_weighted_mean_5":
            if len(request.state_history) < 5:
                prediction, status = self._persistence(request), np.full(
                    len(request.source_indices), "insufficient_history_persistence", dtype=object
                )
            else:
                values = np.log1p(
                    request.state_history[-5:, request.source_indices, request.destination_indices]
                )
                prediction = np.average(values, axis=0, weights=np.asarray([1, 2, 4, 8, 16]))
                status = np.full(len(prediction), "formula", dtype=object)
        elif condition == "destination_scaled_persistence":
            prediction, status = self._destination_scaled(request)
        else:
            raise ArtifactError(f"Unknown deterministic baseline condition {condition}.")
        return PredictionOutput(
            pred_log=np.asarray(prediction, dtype=np.float64),
            support_status=status,
            reference_log=(
                np.asarray(prediction, dtype=np.float64)
                if condition in {"rolling_mean_5", "residual_anchor"}
                else None
            ),
            predicted_residual=(
                np.zeros(len(prediction), dtype=np.float64)
                if condition in {"rolling_mean_5", "residual_anchor"}
                else None
            ),
        )
