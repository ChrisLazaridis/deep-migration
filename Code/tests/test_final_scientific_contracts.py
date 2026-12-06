from __future__ import annotations

import json
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from Evaluation.fixtures import synthetic_graph_artifacts
from Evaluation.canonical_finalization import finalize_evaluation
from Evaluation.rolling import (
    DETERMINISTIC_BASELINES,
    RollingEvaluationEngine,
    build_rolling_roster,
)
from Evaluation.rolling_artifacts import build_prediction_only_frame, write_prediction_only_frame
from Metrics.core import (
    calculate_all_results, calculate_comparable_mass_results,
    calculate_world_total_results,
)
from Scientific_Protocol.folds import AdapterPredictionView, AdapterTrainingView, FoldAdapterCapability
from Scientific_Protocol.methodology_artifacts import ArtifactError, read_json_object
from Scientific_Protocol.scoped_data import ScoringView
from Temporal_Evaluation import SequentialState, build_prediction_ledger
from Tuning.runners import _rolling_gm_large_result, _rolling_ledger, _family_objects
from Training.providers import SyntheticCutoffProvider, validate_provider_payload
from Comparison.contracts import FINAL_SEEDS, KNOCKOUT_TOWERS, PARENT_FUSION_CONDITIONS


def test_canonical_oecd_roster_has_two_remaining_knockouts_per_condition():
    """Keep both structural knockouts and one seed-invariant classifier per year."""
    # 1. Count the Fusion conditions separately from the benchmark roster.
    config = json.loads(open("Code/configs/oecd_methodology.json", encoding="utf-8").read())
    target_years = tuple(config["outer_evaluation_years"])
    units = build_rolling_roster(
        enabled_model_families=config["enabled_model_families"],
        target_years=target_years,
        final_seeds=config["final_seeds"],
    )
    fusion_parents = len(PARENT_FUSION_CONDITIONS) * len(FINAL_SEEDS)
    fusion_knockouts = fusion_parents * len(KNOCKOUT_TOWERS)
    seed_invariant_comparisons = {"gm_large", "surge_logistic"}
    comparison_families = tuple(
        family for family in config["enabled_model_families"]
        if family not in {"tower_fusion", "fusion", "deterministic_baselines", *seed_invariant_comparisons}
    )
    comparison_units = len(comparison_families) * len(FINAL_SEEDS) + len(seed_invariant_comparisons)
    expected_per_year = (
        fusion_parents + fusion_knockouts + comparison_units
        + len(DETERMINISTIC_BASELINES)
    )
    assert len(units) == expected_per_year * len(target_years)
    counts = Counter(unit.target_year for unit in units)
    assert set(counts.values()) == {expected_per_year}
    # 2. Verify each deterministic benchmark is represented by one comparison unit.
    for family in seed_invariant_comparisons:
        family_units = [unit for unit in units if unit.model_family == family]
        assert len(family_units) == len(target_years)
        assert all(unit.seed is None and unit.role == "comparison" for unit in family_units)
    assert Counter(unit.role for unit in units if unit.target_year == target_years[0]) == Counter({
        "principal": fusion_parents,
        "knockout": fusion_knockouts,
        "comparison": comparison_units,
        "deterministic": len(DETERMINISTIC_BASELINES),
    })


def test_synthetic_gm_panel_and_raw_prediction_path(tmp_path):
    provider = SyntheticCutoffProvider()
    payload = validate_provider_payload(
        provider, family="gm_large", train_cutoff_year=1997,
        validation_year=1998, phase="rolling",
    )
    component = payload["components"]["gm_large"]
    training = pd.DataFrame(component["training_panel"])
    prediction = pd.DataFrame(component["prediction_panel"])
    assert training["Year"].max() <= 1997
    assert set(prediction["Feature_Year"]) == {1997}
    assert set(prediction["Year"]) == {1998}
    result = _rolling_gm_large_result(
        provider_payload=payload,
        parameters={"canonical_model": "CABALLERO_REINA_GM_AVAILABLE_LARGE"},
        seed=None, condition=None, train_cutoff_year=1997, validation_year=1998,
        checkpoint_path=tmp_path / "gm.joblib", prediction_path=tmp_path / "gm.parquet",
    )
    ledger = pd.read_parquet(result["prediction_path"])
    assert {"predicted_log", "predicted_flow", "world_total", "mass_truth_source"} <= set(ledger)
    assert np.all(np.isfinite(ledger["predicted_log"]))


def test_canonical_rolling_state_is_shared_and_nonrecursive_after_target_barrier(tmp_path):
    class MissingSyntheticProvider(SyntheticCutoffProvider):
        @staticmethod
        def _arrays(train_cutoff_year: int, validation_year: int):
            arrays = SyntheticCutoffProvider._arrays(train_cutoff_year, validation_year)
            for index, year in enumerate(arrays["train_years"]):
                if int(year) == 1998:
                    arrays["observed"][index, 0, 1] = False
                    arrays["raw"][index, 0, 1] = 999.0
                    arrays["finite"][index, 0, 1] = 123.0
            return arrays

    provider = MissingSyntheticProvider()
    provider_history = provider.initial_observed_history(1997)
    engine = RollingEvaluationEngine(
        output_root=tmp_path,
        observed_history=provider_history,
        selected_configurations={"random_forest": {"name": "synthetic_rf"}},
        provider=provider,
    )
    units = build_rolling_roster(
        enabled_model_families=["random_forest"], target_years=[1998, 1999],
        final_seeds=[101, 202], include_knockouts=False,
    )
    target_states: dict[tuple[int, int], np.ndarray] = {}
    ledgers: dict[tuple[int, int], pd.DataFrame] = {}

    def fit(_request):
        return {}

    def evaluate(request, _result):
        component = request.cutoff_payload["components"]["random_forest"]
        target_states[(request.unit.target_year, request.unit.seed)] = np.asarray(
            component["training"]["finite_state"], dtype=float
        ).copy()
        _, capability, _ = _family_objects(component, "random_forest")
        prediction = np.zeros_like(capability.prediction.prediction_eligible, dtype=float)
        prediction[capability.prediction.prediction_eligible] = np.log1p(
            7.0 if request.unit.seed == 101 else 7000.0
        )
        frame = build_prediction_only_frame(
            capability=capability, prediction=prediction,
            model_family=request.unit.model_family, condition=request.unit.condition,
            seed=request.unit.seed, training_cutoff=request.unit.training_cutoff,
            selected_config_name=request.selected_config_name,
        )
        path, _ = write_prediction_only_frame(
            engine._prediction_only_path(request.unit), frame,
        )
        ledgers[(request.unit.target_year, request.unit.seed)] = frame
        return {"prediction_only_path": path}

    results = engine.run(units, fit_unit=fit, evaluate_unit=evaluate)
    assert [item["status"] for item in results] == ["evaluated"] * 4
    first = target_states[(1998, 101)]
    second = target_states[(1998, 202)]
    np.testing.assert_array_equal(first, second)
    next_a = target_states[(1999, 101)]
    next_b = target_states[(1999, 202)]
    np.testing.assert_array_equal(next_a, next_b)
    revealed = provider.reveal_target(1998)
    observed = np.asarray(revealed["observed_mask"], dtype=bool)
    raw = np.asarray(revealed["raw_targets"], dtype=float)
    np.testing.assert_array_equal(next_a[-1][observed], raw[observed])
    assert next_a[-1, 0, 1] == 123.0
    assert next_a[-1, 0, 1] not in {7.0, 7000.0, 999.0}
    for ledger in ledgers.values():
        assert not ledger["used_recursive_lag"].astype(bool).any()
        assert "recursive_model_prediction" not in set(ledger["prev_lag_source"].astype(str))


def _write_callback_prediction(engine, request, *, value: float = 1.0, omit_last: bool = False):
    component = request.cutoff_payload["components"]["random_forest"]
    _, capability, _ = _family_objects(component, "random_forest")
    prediction = np.zeros_like(capability.prediction.prediction_eligible, dtype=float)
    prediction[capability.prediction.prediction_eligible] = np.log1p(value)
    frame = build_prediction_only_frame(
        capability=capability, prediction=prediction,
        model_family=request.unit.model_family, condition=request.unit.condition,
        seed=request.unit.seed, training_cutoff=request.unit.training_cutoff,
        selected_config_name=request.selected_config_name,
    )
    if omit_last:
        frame = frame.iloc[:-1].copy()
    path, _ = write_prediction_only_frame(engine._prediction_only_path(request.unit), frame)
    return {"prediction_only_path": path}


def test_cohort_barrier_rejects_incomplete_prediction_without_revealing_truth(tmp_path):
    provider = SyntheticCutoffProvider()
    engine = RollingEvaluationEngine(
        output_root=tmp_path,
        observed_history=provider.initial_observed_history(1997),
        selected_configurations={"random_forest": {"name": "synthetic_rf"}},
        provider=provider,
    )
    unit = build_rolling_roster(
        enabled_model_families=["random_forest"], target_years=[1998],
        final_seeds=[101], include_knockouts=False,
    )[0]
    requests = []

    def fit(request):
        requests.append(request)
        return {}

    def evaluate(request, _result):
        return _write_callback_prediction(engine, request, omit_last=True)

    with pytest.raises(ArtifactError, match="exactly cover"):
        engine.run((unit,), fit_unit=fit, evaluate_unit=evaluate)
    gate = requests[0].cutoff_payload["components"]["random_forest"]["scoring"]["truth_gate"]
    assert gate.reveal_count == 0
    record = read_json_object(
        engine._unit_paths(unit)[0], label="incomplete prediction unit",
    )
    assert record["status"] == "failed"


def test_pretruth_failed_cohort_retries_and_divergence_does_not_block_later_year(tmp_path):
    provider = SyntheticCutoffProvider()
    engine = RollingEvaluationEngine(
        output_root=tmp_path,
        observed_history=provider.initial_observed_history(1997),
        selected_configurations={"random_forest": {"name": "synthetic_rf"}},
        provider=provider,
    )
    units = build_rolling_roster(
        enabled_model_families=["random_forest"], target_years=[1998, 1999],
        final_seeds=[101, 202], include_knockouts=False,
    )
    fail_once = True
    fits = []

    def fit(request):
        nonlocal fail_once
        fits.append((request.unit.target_year, request.unit.seed))
        if fail_once:
            fail_once = False
            raise RuntimeError("retryable pretruth failure")
        if request.unit.target_year == 1998 and request.unit.seed == 101:
            from Evaluation.rolling import NumericalDivergence
            raise NumericalDivergence("synthetic divergence")
        return {}

    def evaluate(request, _result):
        return _write_callback_prediction(engine, request)

    with pytest.raises(RuntimeError, match="retryable"):
        engine.run(units, fit_unit=fit, evaluate_unit=evaluate)
    results = engine.run(units, fit_unit=fit, evaluate_unit=evaluate)
    assert [item["status"] for item in results] == [
        "numerical_divergence", "evaluated", "evaluated", "evaluated",
    ]
    assert fits.count((1998, 202)) == 1
    assert (1999, 101) in fits and (1999, 202) in fits


def test_numerical_domain_failure_is_terminal_for_one_unit_before_truth_barrier(tmp_path):
    provider = SyntheticCutoffProvider()
    engine = RollingEvaluationEngine(
        output_root=tmp_path,
        observed_history=provider.initial_observed_history(1997),
        selected_configurations={"random_forest": {"name": "synthetic_rf"}},
        provider=provider,
    )
    units = build_rolling_roster(
        enabled_model_families=["random_forest"], target_years=[1998],
        final_seeds=[101, 202], include_knockouts=False,
    )

    def fit(_request):
        return {}

    def evaluate(request, _result):
        if request.unit.seed == 101:
            component = request.cutoff_payload["components"]["random_forest"]
            _, capability, _ = _family_objects(component, "random_forest")
            prediction = np.zeros_like(capability.prediction.prediction_eligible, dtype=float)
            prediction[capability.prediction.prediction_eligible] = np.inf
            return {"prediction": prediction}
        return _write_callback_prediction(engine, request)

    results = engine.run(units, fit_unit=fit, evaluate_unit=evaluate)
    assert [item["status"] for item in results] == ["numerical_divergence", "evaluated"]
    divergent = read_json_object(
        engine._unit_paths(units[0])[0], label="numerical divergence unit",
    )
    assert divergent["numerical_diagnostics"]["reason_codes"] == [
        "NONFINITE_PREDICTED_LOG",
    ]


def test_rolling_ledger_matches_legacy_scientific_ledger_on_fixture():
    artifacts = synthetic_graph_artifacts()
    target_idx = 2
    state = SequentialState(artifacts, "legacy", target_idx)
    prediction = np.zeros_like(artifacts.training_edge_mask, dtype=np.float64)
    rows, columns = np.where(artifacts.inference_edge_mask)
    prediction[rows, columns] = np.log1p(3.0 + rows + columns)
    legacy = build_prediction_ledger(
        artifacts, "legacy", target_idx, state, prediction,
    )

    observed = artifacts.observed_mask[target_idx]
    previous_observed = artifacts.observed_mask[target_idx - 1]
    evaluation = artifacts.training_edge_mask
    metric_eligible = (
        observed & evaluation & previous_observed
        & np.isfinite(artifacts.raw_targets[target_idx])
        & np.isfinite(prediction)
    )
    target_world = artifacts.world_totals[target_idx]
    target_world_available = artifacts.world_available_mask[target_idx]
    target_mass = artifacts.comparable_mass_truth[target_idx]
    target_mass_available = artifacts.comparable_mass_truth_available_mask[target_idx]
    target_mass_source = artifacts.comparable_mass_truth_source[target_idx]
    target_mask_type = artifacts.comparable_mass_prediction_mask_type[target_idx]
    target_expected = artifacts.expected_bilateral_reporting_mask
    target_current_observed = observed & artifacts.inference_edge_mask
    target_mass_prediction = target_mass_available[None, :] & (
        ((target_mass_source[None, :] == "complete_bilateral_sum") & target_current_observed)
        | ((target_mass_source[None, :] == "world_fallback_incomplete_bilateral") & artifacts.inference_edge_mask)
    )

    scoring_view = ScoringView(
        validation_year=artifacts.years[target_idx],
        raw_targets=artifacts.raw_targets[target_idx],
        observed_mask=observed,
        metric_eligible=metric_eligible,
        evaluation_edge_mask=evaluation,
        inference_eligible=artifacts.inference_edge_mask,
        world_total=np.broadcast_to(target_world[None, :], evaluation.shape),
        world_total_available=np.broadcast_to(target_world_available[None, :], evaluation.shape),
        world_mass_eval_eligible=np.broadcast_to(target_world_available[None, :], evaluation.shape),
        mass_truth=np.broadcast_to(target_mass[None, :], evaluation.shape),
        mass_truth_available=np.broadcast_to(target_mass_available[None, :], evaluation.shape),
        mass_truth_source=np.broadcast_to(target_mass_source[None, :], evaluation.shape),
        mass_prediction_eligible=target_mass_prediction,
        mass_prediction_mask_type=np.broadcast_to(target_mask_type[None, :], evaluation.shape),
        expected_corridor_count=np.broadcast_to(
            artifacts.comparable_mass_expected_corridor_count[target_idx][None, :], evaluation.shape,
        ),
        observed_expected_corridor_count=np.broadcast_to(
            artifacts.comparable_mass_observed_expected_corridor_count[target_idx][None, :], evaluation.shape,
        ),
        missing_expected_corridor_count=np.broadcast_to(
            artifacts.comparable_mass_missing_expected_corridor_count[target_idx][None, :], evaluation.shape,
        ),
        expected_bilateral_corridor=target_expected,
        current_year_observed_country=target_current_observed,
        current_year_observed_corridor_count=np.broadcast_to(
            target_current_observed.sum(axis=0)[None, :], evaluation.shape,
        ),
        previous_lag_source=state.lag_source[target_idx - 1],
    )

    class _FixtureGate:
        def open_after_prediction(self, materialized):
            assert np.all(np.isfinite(materialized[artifacts.inference_edge_mask]))
            return scoring_view

    capability = FoldAdapterCapability(
        fold_id="fold_fixture",
        train_end_year=artifacts.years[target_idx - 1],
        validation_year=artifacts.years[target_idx],
        training=AdapterTrainingView(
            years=tuple(artifacts.years[:target_idx]),
            raw_targets=artifacts.raw_targets[:target_idx],
            observed_mask=artifacts.observed_mask[:target_idx],
            finite_state=state.state_flow[:target_idx],
            training_edge_mask=artifacts.training_edge_mask,
            node_labels=tuple(artifacts.node_labels),
        ),
        prediction=AdapterPredictionView(
            target_year=artifacts.years[target_idx],
            previous_year=artifacts.years[target_idx - 1],
            state_before=state.state_flow[target_idx - 1],
            prediction_eligible=artifacts.inference_edge_mask,
            node_labels=tuple(artifacts.node_labels),
        ),
        fold_manifest=SimpleNamespace(fold_id="fold_fixture"),
    )
    rolling = _rolling_ledger(
        capability=capability, scoring=_FixtureGate(), prediction=prediction,
    )

    pairs = {
        "target_year": "Year",
        "year_idx": "Year_Idx",
        "source_idx": "Source_Index",
        "destination_idx": "Destination_Index",
        "nationality": "Nationality",
        "destination": "Destination",
        "corridor": "Corridor",
        "predicted_log": "Pred_Log_legacy",
        "predicted_flow": "Pred_Flow_legacy",
        "true_log": "True_Log",
        "true_flow": "True_Flow",
        "target_observed": "Target_Observed",
        "training_edge": "Training_Edge",
        "inference_eligible": "Inference_Eligible",
        "eligible": "Per_Corridor_Eval_Eligible",
        "world_mass_eval_eligible": "World_Mass_Eval_Eligible",
        "expected_bilateral_corridor": "Expected_Bilateral_Corridor",
        "current_year_observed_country": "Current_Year_Observed_Country",
        "destination_reporting_complete": "Destination_Reporting_Complete",
        "expected_corridor_count": "Expected_Corridor_Count",
        "observed_expected_corridor_count": "Observed_Expected_Corridor_Count",
        "missing_expected_corridor_count": "Missing_Expected_Corridor_Count",
        "current_year_observed_corridor_count": "Current_Year_Observed_Corridor_Count",
        "mass_truth": "Mass_Truth",
        "mass_truth_available": "Mass_Truth_Available",
        "mass_truth_source": "Mass_Truth_Source",
        "mass_prediction_eligible": "Mass_Prediction_Eligible",
        "mass_prediction_mask_type": "Mass_Prediction_Mask_Type",
        "previous_log": "Prev_Log_Used",
        "prev_flow": "Prev_Flow_Used",
        "prev_lag_source": "Prev_Lag_Source",
        "used_recursive_lag": "Used_Recursive_Lag",
        "world_total": "World_Total",
        "world_total_available": "World_Total_Available",
        "inference_status": "Inference_Status",
    }
    for rolling_name, legacy_name in pairs.items():
        left = rolling[rolling_name].to_numpy()
        right = legacy[legacy_name].to_numpy()
        if np.issubdtype(left.dtype, np.number) and np.issubdtype(right.dtype, np.number):
            np.testing.assert_allclose(left, right, equal_nan=True)
        else:
            np.testing.assert_array_equal(left, right)

    finalized = finalize_evaluation(
        ledgers={"fixture": rolling}, surge_threshold=0.35,
        bootstrap_seed=17, bootstrap_repetitions=16,
        model_metadata={"fixture": {"family": "random_forest", "role": "comparison"}},
        require_full_domain_contract=True,
    )
    old_world = calculate_world_total_results(legacy, ["legacy"])
    old_comparable = calculate_comparable_mass_results(legacy, ["legacy"])
    old_bilateral = calculate_all_results(
        legacy, ["legacy"], threshold=0.35, include_corridor_metrics=True,
    )

    def assert_table_parity(left: pd.DataFrame, right: pd.DataFrame) -> None:
        left = left.drop(columns=["Model"], errors="ignore")
        right = right.drop(columns=["Model"], errors="ignore")
        assert set(left.columns) == set(right.columns)
        columns = sorted(left.columns)
        left = left[columns].sort_values(columns, kind="mergesort").reset_index(drop=True)
        right = right[columns].sort_values(columns, kind="mergesort").reset_index(drop=True)
        pd.testing.assert_frame_equal(left, right, check_dtype=False, check_exact=False, rtol=1e-12, atol=1e-12)

    final_record = finalized["per_seed_metrics"]["fixture"]
    assert final_record["world_totals"] is not None
    assert final_record["comparable_mass"] is not None
    assert_table_parity(
        old_world["destination_year"],
        pd.DataFrame(final_record["world_totals"]["destination_year"]),
    )
    assert_table_parity(
        old_world["metrics"],
        pd.DataFrame(final_record["world_totals"]["metrics"]),
    )
    assert_table_parity(
        old_comparable["destination_year"],
        pd.DataFrame(final_record["comparable_mass"]["destination_year"]),
    )
    assert_table_parity(
        old_comparable["metrics"],
        pd.DataFrame(final_record["comparable_mass"]["metrics"]),
    )
    assert_table_parity(
        old_comparable["global_by_year"],
        pd.DataFrame(final_record["comparable_mass"]["global_by_year"]),
    )
    assert_table_parity(
        old_bilateral["metrics"],
        pd.DataFrame(finalized["scientific_tables"]["fixture"]["bilateral"]),
    )
