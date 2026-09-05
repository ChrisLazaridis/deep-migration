from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from Comparison.contracts import FINAL_SEEDS
from Comparison.io import atomic_parquet_write
from Evaluation.aggregation import aggregate_seed_metrics
from Evaluation.contracts import (
    AdapterCapability,
    ModelDescriptor,
    PredictionOutput,
    PredictionRequest,
)
from Evaluation.fixtures import synthetic_graph_artifacts
from Evaluation.metrics import (
    build_secondary_ensembles,
    calculate_model_results,
)
from Evaluation.paths import EvaluationRunLayout
from Evaluation.sequential_engine import (
    run_frozen_model,
    validate_ledger_parity,
)
from Scientific_Protocol.artifacts import ArtifactError
from Temporal_Evaluation import SequentialState


class LagAdapter:
    def __init__(self, descriptor, capability, offset=0.1):
        self.descriptor = descriptor
        self.capability = capability
        self.offset = float(offset)

    def predict(self, request: PredictionRequest) -> PredictionOutput:
        previous = request.state_before[
            request.target_index - 1,
            request.source_indices,
            request.destination_indices,
        ]
        return PredictionOutput(
            pred_log=self.offset + 0.8 * np.log1p(previous)
        )


def _descriptor(seed=101):
    seed_label = "deterministic" if seed is None else str(seed)
    family = "gm_large" if seed is None else "random_forest"
    condition = "deterministic" if seed is None else "final"
    return ModelDescriptor.from_registry_entry(
        {
            "model_identity": f"{family}:{condition}:{seed_label}",
            "family": family,
            "condition": condition,
            "seed": seed,
            "seed_invariant": seed is None,
            "checkpoint_sha256": "a" * 64,
            "selected_config_hash": "b" * 64,
            "feature_hash": "c" * 64,
            "pairing_lineage_id": None,
        }
    )


def _capability(artifacts):
    return AdapterCapability(
        calendar=tuple(artifacts.years),
        node_labels=tuple(artifacts.node_labels.astype(str)),
        prediction_mask=artifacts.inference_edge_mask.copy(),
        graph_structure_mask=artifacts.training_edge_mask.copy(),
    )


def _run(tmp_path: Path):
    artifacts = synthetic_graph_artifacts()
    descriptor = _descriptor()
    layout = EvaluationRunLayout.from_root(
        results_root=tmp_path, evaluation_run_id="state-missingness"
    )
    run_frozen_model(
        artifacts=artifacts,
        adapter=LagAdapter(descriptor, _capability(artifacts)),
        descriptor=descriptor,
        target_years=(2101, 2102, 2103),
        layout=layout,
        evaluation_identity_hash="d" * 64,
        outer_test_identity_hash="0" * 64,
        test_open_authorization_id="e" * 64,
        inference_code_hash="f" * 64,
    )
    return (
        artifacts,
        descriptor,
        pd.read_parquet(layout.scored_ledger(descriptor.slug)),
    )


def test_sequential_state_observed_recursive_future_safe_and_ordered():
    artifacts = synthetic_graph_artifacts()
    state = SequentialState(artifacts, "fixture", test_start_idx=1)
    before = state.state_before(1)
    assert np.array_equal(before[1:], before[[0, 0, 0]])
    prediction = np.zeros(artifacts.inference_edge_mask.shape)
    prediction[artifacts.inference_edge_mask] = np.log1p(7.0)
    state.update_after_prediction(1, prediction)
    observed = artifacts.observed_mask[1]
    recursive = (~observed) & artifacts.inference_edge_mask
    assert np.array_equal(
        state.state_flow[1][observed], artifacts.raw_targets[1][observed]
    )
    assert np.allclose(state.state_flow[1][recursive], 7.0)
    assert set(state.lag_source[1][observed]) == {SequentialState.OBSERVED}
    assert set(state.lag_source[1][recursive]) == {SequentialState.RECURSIVE}
    with pytest.raises(AssertionError, match="expected target index"):
        state.state_before(3)
    with pytest.raises(AssertionError, match="chronological"):
        state.update_after_prediction(3, prediction)


def test_non_inference_state_carries_forward_and_ignores_legacy_poison():
    artifacts = synthetic_graph_artifacts()
    mask = artifacts.inference_edge_mask
    observed = artifacts.observed_mask[1]
    candidates = np.argwhere((~mask) & (~observed))
    assert len(candidates)
    row, column = candidates[0]
    legacy = artifacts.legacy_finite_state.copy()
    legacy[1, row, column] = 123456.0
    legacy[2, row, column] = 654321.0
    from dataclasses import replace

    poisoned = replace(artifacts, legacy_finite_state=legacy)
    state = SequentialState(poisoned, "poison-test", test_start_idx=1)
    carried = state.state_flow[0, row, column]
    prediction = np.zeros(mask.shape)
    prediction[mask] = np.log1p(7.0)
    state.update_after_prediction(1, prediction)
    assert state.state_flow[1, row, column] == carried
    assert (
        state.lag_source[1, row, column]
        == SequentialState.CARRIED_FORWARD
    )


def test_missing_zero_recursive_and_comparable_mass_modes(tmp_path: Path):
    _, _, scored = _run(tmp_path)
    first = scored.loc[scored["Year"].astype(int) == 2101]
    observed_zero = first.loc[
        (first["Source_Index"] == 1) & (first["Destination_Index"] == 0)
    ].iloc[0]
    assert bool(observed_zero["Target_Observed"])
    assert observed_zero["True_Flow"] == 0.0
    missing = first.loc[
        (first["Source_Index"] == 0) & (first["Destination_Index"] == 1)
    ].iloc[0]
    assert not bool(missing["Target_Observed"])
    assert np.isnan(missing["True_Flow"])
    assert not bool(missing["Per_Corridor_Eval_Eligible"])
    assert missing["Mass_Truth_Source"] == (
        "world_fallback_incomplete_bilateral"
    )
    assert bool(missing["Mass_Prediction_Eligible"])
    recursive = scored.loc[
        (scored["Year"].astype(int) == 2102)
        & (scored["Source_Index"] == 0)
        & (scored["Destination_Index"] == 1)
    ].iloc[0]
    assert recursive["Prev_Lag_Source"] == SequentialState.RECURSIVE
    assert bool(recursive["Used_Recursive_Lag"])

    complete = first.loc[first["Destination_Index"] == 0]
    assert set(complete["Mass_Truth_Source"]) == {"complete_bilateral_sum"}
    assert complete["Mass_Truth_Available"].all()
    assert complete["Mass_Prediction_Eligible"].all()
    fallback = first.loc[first["Destination_Index"] == 1]
    assert set(fallback["Mass_Truth_Source"]) == {
        "world_fallback_incomplete_bilateral"
    }
    assert fallback["Mass_Prediction_Eligible"].all()
    excluded = first.loc[first["Destination_Index"] == 2]
    assert set(excluded["Mass_Truth_Source"]) == {"mass_truth_unavailable"}
    assert not excluded["Mass_Truth_Available"].any()
    assert not excluded["Mass_Prediction_Eligible"].any()
    no_reporting = first.loc[first["Destination_Index"] == 3]
    assert set(no_reporting["Mass_Truth_Source"]) == {
        "mass_truth_unavailable_no_pretest_reporting"
    }
    assert not no_reporting["Expected_Bilateral_Corridor"].any()
    assert not no_reporting["Mass_Prediction_Eligible"].any()


def test_metric_support_per_year_threshold_and_truth_inventory_parity(
    tmp_path: Path,
):
    _, descriptor, scored = _run(tmp_path)
    results = calculate_model_results(scored, descriptor)
    bilateral = results["bilateral"]
    assert set(bilateral["Surge_Threshold"]) == {0.35}
    assert {"All", "Year"} <= set(bilateral["Aggregation"].astype(str))
    assert (
        bilateral.loc[
            bilateral["Aggregation"].astype(str) == "Year", "Year"
        ].astype(int).unique().tolist()
        == [2101, 2102, 2103]
    )
    assert (bilateral["N"].dropna().astype(int) > 0).all()
    peers = {"one": scored.copy(), "two": scored.copy()}
    parity = validate_ledger_parity(peers)
    assert parity["validated"] is True
    peers["two"].loc[0, "Per_Corridor_Eval_Eligible"] = not bool(
        peers["two"].loc[0, "Per_Corridor_Eval_Eligible"]
    )
    with pytest.raises(ArtifactError, match="parity differs"):
        validate_ledger_parity(peers)


def test_optional_prediction_ensemble_is_separate_from_primary_seed_summary(
    tmp_path: Path,
):
    _, original, scored = _run(tmp_path)
    descriptors = {}
    ledgers = {}
    metric_blocks = []
    source_log = f"Pred_Log_{original.slug}"
    source_flow = f"Pred_Flow_{original.slug}"
    for index, seed in enumerate(FINAL_SEEDS):
        descriptor = _descriptor(seed)
        frame = scored.copy()
        frame = frame.rename(
            columns={
                source_log: f"Pred_Log_{descriptor.slug}",
                source_flow: f"Pred_Flow_{descriptor.slug}",
            }
        )
        frame[f"Pred_Log_{descriptor.slug}"] += index * 0.01
        frame[f"Pred_Flow_{descriptor.slug}"] = np.maximum(
            np.expm1(frame[f"Pred_Log_{descriptor.slug}"]), 0.0
        )
        descriptors[descriptor.model_identity] = descriptor
        ledgers[descriptor.model_identity] = frame
        metric_blocks.append(
            calculate_model_results(frame, descriptor)["bilateral"]
        )
    primary = aggregate_seed_metrics(metric_blocks)
    normalized, ensemble_ledgers, inventory = build_secondary_ensembles(
        scored_ledgers=ledgers, descriptors=descriptors
    )
    assert len(inventory) == 1
    ensemble_identity = inventory[0]["ensemble_identity"]
    assert ensemble_identity in ensemble_ledgers
    assert not normalized["Primary_Result"].any()
    assert normalized["Secondary_Prediction_Ensemble"].all()
    atomic_parquet_write(
        tmp_path / "secondary-ensemble.parquet", normalized
    )
    assert ensemble_identity not in set(
        primary.get("Model_Identity", pd.Series(dtype=str)).astype(str)
    )
