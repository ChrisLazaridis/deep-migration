from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from Evaluation.contracts import AdapterCapability, ModelDescriptor, PredictionRequest
from Evaluation.deterministic_baselines import (
    DeterministicBaselineAdapter,
    baseline_descriptor_entries,
    build_baseline_spec,
    validate_baseline_spec,
)
from Scientific_Protocol.artifacts import ArtifactError


def _state() -> np.ndarray:
    values = np.expm1(np.arange(7, dtype=np.float64))
    state = np.zeros((7, 2, 2), dtype=np.float64)
    state[:, 0, 1] = values
    state[:, 1, 0] = np.expm1(np.arange(7, dtype=np.float64) + np.log(2.0))
    return state


def _request(state: np.ndarray, *, target: int = 5) -> PredictionRequest:
    return PredictionRequest(
        target_index=target,
        target_year=2100 + target,
        source_indices=np.asarray([0, 1]),
        destination_indices=np.asarray([1, 0]),
        state_before=state.copy(),
    )


def _adapter(condition: str) -> DeterministicBaselineAdapter:
    entry = next(
        item
        for item in baseline_descriptor_entries(build_baseline_spec())
        if item["condition"] == condition
    )
    descriptor = ModelDescriptor.from_registry_entry(entry)
    capability = AdapterCapability(
        calendar=tuple(range(2100, 2107)),
        node_labels=("AAA", "BBB"),
        prediction_mask=np.asarray([[False, True], [True, False]]),
        graph_structure_mask=np.asarray([[False, True], [True, False]]),
    )
    return DeterministicBaselineAdapter(descriptor, capability)


def test_formula_rules_match_hand_calculated_log_arrays():
    request = _request(_state())
    logs = np.arange(5, dtype=np.float64)
    assert np.allclose(_adapter("persistence").predict(request).pred_log, [4.0, 4.0 + np.log(2)])
    assert np.allclose(_adapter("rolling_mean_3").predict(request).pred_log, [3.0, 3.0 + np.log(2)])
    assert np.allclose(_adapter("rolling_mean_5").predict(request).pred_log, [2.0, 2.0 + np.log(2)])
    assert np.allclose(_adapter("rolling_median_5").predict(request).pred_log, [2.0, 2.0 + np.log(2)])
    assert np.allclose(_adapter("linear_drift_5").predict(request).pred_log, [5.0, 5.0 + np.log(2)])
    weighted = np.average(logs, weights=[1, 2, 4, 8, 16])
    assert np.allclose(
        _adapter("exponentially_weighted_mean_5").predict(request).pred_log,
        [weighted, weighted + np.log(2)],
    )


def test_residual_anchor_is_explicit_rolling_mean_five_alias():
    spec = build_baseline_spec()
    anchor = next(rule for rule in spec["rules"] if rule["condition"] == "residual_anchor")
    assert anchor["mathematically_equivalent_to"] == "rolling_mean_5"
    request = _request(_state())
    reference = _adapter("rolling_mean_5").predict(request)
    anchor_output = _adapter("residual_anchor").predict(request)
    assert np.array_equal(reference.pred_log, anchor_output.pred_log)
    assert np.array_equal(anchor_output.reference_log, anchor_output.pred_log)
    assert np.array_equal(anchor_output.predicted_residual, np.zeros(2))


def test_linear_and_destination_fallbacks_and_destination_scaling():
    state = _state()
    state[3, :, 1] = [4.0, 6.0]
    state[4, :, 1] = [8.0, 12.0]
    request = _request(state)
    scaled = _adapter("destination_scaled_persistence").predict(request)
    assert scaled.pred_log[0] == pytest.approx(np.log1p(16.0))
    zero_denom = state.copy()
    zero_denom[3, :, 1] = 0.0
    fallback = _adapter("destination_scaled_persistence").predict(_request(zero_denom))
    assert fallback.support_status[0] == "persistence_fallback_zero_destination_total"
    assert fallback.pred_log[0] == pytest.approx(np.log1p(8.0))
    short = _request(_state(), target=2)
    linear = _adapter("linear_drift_5").predict(short)
    assert linear.support_status[0] == "persistence_fallback_insufficient_history"
    assert linear.pred_log[0] == pytest.approx(1.0)


def test_rule_predictions_use_only_immutable_prior_private_state():
    original = _state()
    changed = original.copy()
    changed[5:, :, :] = 999999.0
    changed[5, 0, 1] = 0.0
    adapter = _adapter("rolling_mean_5")
    first = adapter.predict(_request(original))
    second = adapter.predict(_request(changed))
    assert np.array_equal(first.pred_log, second.pred_log)
    assert not _request(original).state_history.flags.writeable


def test_baseline_spec_rejects_fixture_in_production():
    fixture = build_baseline_spec(test_fixture=True)
    with pytest.raises(ArtifactError, match="rejects fixture"):
        validate_baseline_spec(fixture, production=True)
