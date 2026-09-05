from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import Training.expanding_features as expanding_features_module
import Training.scope as scope_module
from Comparison.contracts import FINAL_SEEDS, OUTER_TEST_YEARS
from Evaluation.canonical_finalization import finalize_evaluation
from Scientific_Protocol.artifacts import ArtifactError
from Training.expanding_features import TargetTruthGate
from Training.providers import SyntheticCutoffProvider, validate_provider_payload
from Training.scope import build_expanding_scope_from_root
from Tuning.runners import _family_objects, _rolling_ledger


def _write_graph(root: Path, *, years: int = 3) -> np.ndarray:
    root.mkdir(parents=True, exist_ok=True)
    raw = np.zeros((years, 2, 2), dtype=np.float64)
    observed = np.zeros_like(raw, dtype=bool)
    for index in range(years):
        raw[index, 0, 1] = 10.0 + index
        raw[index, 1, 0] = 20.0 + index
        observed[index, 0, 1] = True
        observed[index, 1, 0] = True
    inference = ~np.eye(2, dtype=bool)
    valid = np.zeros((2, 2), dtype=bool)
    valid[0, 1] = True
    np.save(root / "bilateral_target_flows.npy", raw)
    np.save(root / "bilateral_target_observed_mask.npy", observed)
    np.save(root / "adj_matrices.npy", raw)
    np.save(root / "inference_edge_mask.npy", inference)
    np.save(root / "valid_edge_mask.npy", valid)
    np.save(root / "node_labels.npy", np.asarray(["AAA", "BBB"]))
    (root / "dataset_metadata.txt").write_text("START_YEAR=1995\n", encoding="utf-8")
    return valid


def test_expanding_scope_does_not_open_fixed_evaluation_mask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_graph(tmp_path)
    loaded: list[str] = []
    original_load = np.load

    def spy_load(file, *args, **kwargs):
        loaded.append(Path(file).name)
        return original_load(file, *args, **kwargs)

    monkeypatch.setattr(scope_module.np, "load", spy_load)
    scope = build_expanding_scope_from_root(tmp_path, 1997)

    assert scope.cutoff_year == 1996
    assert "valid_edge_mask.npy" not in loaded


def test_truth_gate_opens_fixed_mask_only_after_finite_prediction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixed = _write_graph(tmp_path)
    inference = ~np.eye(2, dtype=bool)
    previous_observed = np.ones((2, 2), dtype=bool)
    gate = TargetTruthGate(
        tmp_path, 1996, 1995, inference, inference, previous_observed,
        scoring_mode="rolling_outer",
    )
    loaded: list[str] = []
    original_load = np.load

    def spy_load(file, *args, **kwargs):
        loaded.append(Path(file).name)
        return original_load(file, *args, **kwargs)

    monkeypatch.setattr(expanding_features_module.np, "load", spy_load)
    invalid = np.zeros((2, 2), dtype=np.float64)
    invalid[0, 1] = np.nan
    with pytest.raises(ArtifactError, match="finite prediction"):
        gate.open_after_prediction(invalid)
    assert loaded == []
    assert not gate.opened

    prediction = np.zeros((2, 2), dtype=np.float64)
    prediction[inference] = np.log1p(5.0)
    scoring = gate.open_after_prediction(prediction)

    assert loaded == [
        "valid_edge_mask.npy",
        "bilateral_target_flows.npy",
        "bilateral_target_observed_mask.npy",
    ]
    np.testing.assert_array_equal(scoring.evaluation_edge_mask, fixed)
    expected = (
        inference & fixed & previous_observed & scoring.observed_mask
        & np.isfinite(scoring.raw_targets) & np.isfinite(prediction)
    )
    np.testing.assert_array_equal(scoring.metric_eligible, expected)


def test_development_truth_gate_uses_training_mask_and_never_opens_fixed_mask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_graph(tmp_path)
    inference = ~np.eye(2, dtype=bool)
    training = inference.copy()
    training[0, 1] = False
    fixed = np.zeros((2, 2), dtype=bool)
    fixed[0, 1] = True
    previous_observed = np.ones((2, 2), dtype=bool)
    gate = TargetTruthGate(
        tmp_path, 1996, 1995, inference, training, previous_observed,
        scoring_mode="development",
    )
    loaded: list[str] = []
    original_load = np.load

    def spy_load(file, *args, **kwargs):
        loaded.append(Path(file).name)
        return original_load(file, *args, **kwargs)

    monkeypatch.setattr(expanding_features_module.np, "load", spy_load)
    invalid = np.zeros((2, 2), dtype=np.float64)
    invalid[1, 0] = np.nan
    with pytest.raises(ArtifactError, match="finite prediction"):
        gate.open_after_prediction(invalid)
    assert loaded == []
    assert not gate.opened

    prediction = np.zeros((2, 2), dtype=np.float64)
    prediction[inference] = np.log1p(5.0)
    scoring = gate.open_after_prediction(prediction)

    assert loaded == [
        "bilateral_target_flows.npy",
        "bilateral_target_observed_mask.npy",
    ]
    assert not np.array_equal(training, fixed)
    np.testing.assert_array_equal(scoring.evaluation_edge_mask, training)
    expected = (
        inference & training & previous_observed & scoring.observed_mask
        & np.isfinite(scoring.raw_targets) & np.isfinite(prediction)
    )
    np.testing.assert_array_equal(scoring.metric_eligible, expected)
    assert scoring.world_total is None
    assert scoring.mass_truth is None


def test_provider_capability_and_rolling_ledger_keep_mask_post_prediction() -> None:
    components = {}
    for family in ("tower_a", "random_forest", "fusion"):
        payload = validate_provider_payload(
            SyntheticCutoffProvider(), family=family,
            train_cutoff_year=1997, validation_year=1998, phase="rolling",
        )
        component = payload["components"][family]
        components[family] = component
        assert "evaluation_edge_mask" not in component["prediction"]
        _, capability, _ = _family_objects(component, family)
        assert not hasattr(capability.prediction, "evaluation_edge_mask")

    component = components["random_forest"]
    _, capability, _ = _family_objects(component, "random_forest")
    prediction = np.zeros_like(capability.prediction.prediction_eligible, dtype=float)
    prediction[capability.prediction.prediction_eligible] = np.log1p(3.0)
    ledger = _rolling_ledger(
        capability=capability, scoring=component["scoring"], prediction=prediction,
    )
    assert "evaluation_edge_eligible" in ledger
    rows = ledger["source_idx"].to_numpy(dtype=int)
    columns = ledger["destination_idx"].to_numpy(dtype=int)
    expected = component["scoring"]["truth_gate"].evaluation_mask[rows, columns]
    np.testing.assert_array_equal(ledger["evaluation_edge_eligible"].to_numpy(dtype=bool), expected)


def _ledger(years: tuple[int, ...], offset: float = 0.0) -> pd.DataFrame:
    rows = []
    for year in years:
        for source, destination, truth in ((0, 1, 10.0 + year), (1, 0, 20.0 + year)):
            rows.append({
                "target_year": year,
                "source_idx": source,
                "destination_idx": destination,
                "corridor": f"{source}_{destination}",
                "true_log": np.log1p(truth),
                "predicted_log": np.log1p(truth + offset),
                "previous_log": np.log1p(truth - 1.0),
                "eligible": True,
                "target_observed": True,
            })
    return pd.DataFrame(rows)


def _metadata(family: str, condition: str, seed: int) -> dict[str, object]:
    return {
        "family": family,
        "condition": condition,
        "role": "comparison",
        "model_group": "learned_comparison_model",
        "seed": seed,
        "seed_invariant": False,
    }


def _coverage_records(result: dict[str, object]) -> dict[tuple[str, str, str], dict[str, object]]:
    return {
        (
            str(row["seed_coverage_key"]["family"]),
            str(row["seed_coverage_key"]["condition"]),
            str(row["seed_coverage_key"]["model_group"]),
        ): row
        for row in result["seed_aggregates"]
        if "seed_coverage_key" in row
    }


def test_seed_coverage_separates_fusion_conditions_and_missing_seed() -> None:
    ledgers: dict[str, pd.DataFrame] = {}
    metadata: dict[str, dict[str, object]] = {}
    for condition in ("rolling", "rf_distill"):
        seeds = FINAL_SEEDS if condition == "rolling" else FINAL_SEEDS[:-1]
        for seed in seeds:
            identity = f"fusion:{condition}:seed{seed}"
            ledgers[identity] = _ledger((2019, 2020), float(seed) / 1000.0)
            metadata[identity] = _metadata("fusion", condition, seed)

    result = finalize_evaluation(
        ledgers=ledgers, surge_threshold=0.35, bootstrap_seed=1,
        bootstrap_repetitions=8, model_metadata=metadata,
    )
    coverage = _coverage_records(result)
    assert set(coverage) == {
        ("fusion", "rolling", "learned_comparison_model"),
        ("fusion", "rf_distill", "learned_comparison_model"),
    }
    assert coverage[("fusion", "rolling", "learned_comparison_model")]["coverage"] == 1.0
    assert coverage[("fusion", "rf_distill", "learned_comparison_model")]["coverage"] == 0.8
    assert coverage[("fusion", "rolling", "learned_comparison_model")]["Status"] == "complete"
    assert coverage[("fusion", "rf_distill", "learned_comparison_model")]["Status"] == "incomplete_seed_coverage"


def test_explicit_rolling_coverage_rejects_missing_ordinary_seed() -> None:
    ledgers: dict[str, pd.DataFrame] = {}
    metadata: dict[str, dict[str, object]] = {}
    condition_coverage: dict[str, dict[str, object]] = {}
    for seed in FINAL_SEEDS[:-1]:
        identity = f"fusion:rolling:seed{seed}"
        ledgers[identity] = _ledger((2019, 2020))
        metadata[identity] = _metadata("fusion", "rolling", seed)
        condition_coverage[identity] = {
            "planned_target_years": list(OUTER_TEST_YEARS),
            "evaluated_target_years": [2019, 2020],
            "divergent_target_years": [2021, 2022, 2023],
            "horizon_complete": False,
        }

    with pytest.raises(ArtifactError, match="missing ordinary seeds"):
        finalize_evaluation(
            ledgers=ledgers,
            surge_threshold=0.35,
            bootstrap_seed=1,
            bootstrap_repetitions=8,
            condition_coverage=condition_coverage,
            model_metadata=metadata,
        )


def test_incomplete_horizon_affects_only_its_family_condition_group() -> None:
    ledgers: dict[str, pd.DataFrame] = {}
    metadata: dict[str, dict[str, object]] = {}
    condition_coverage: dict[str, dict[str, object]] = {}
    for condition in ("rolling", "rf_distill"):
        for seed in FINAL_SEEDS:
            identity = f"fusion:{condition}:seed{seed}"
            incomplete = condition == "rolling" and seed == 101
            years = (2019,) if incomplete else (2019, 2020)
            ledgers[identity] = _ledger(years)
            metadata[identity] = _metadata("fusion", condition, seed)
            condition_coverage[identity] = {
                "planned_years": [2019, 2020],
                "evaluated_years": list(years),
                "divergent_years": [2020] if incomplete else [],
                "horizon_complete": not incomplete,
            }

    result = finalize_evaluation(
        ledgers=ledgers, surge_threshold=0.35, bootstrap_seed=1,
        bootstrap_repetitions=8, condition_coverage=condition_coverage,
        model_metadata=metadata,
    )
    coverage = _coverage_records(result)
    rolling = coverage[("fusion", "rolling", "learned_comparison_model")]
    rf_distill = coverage[("fusion", "rf_distill", "learned_comparison_model")]
    assert rolling["coverage"] == 0.8
    assert rolling["present_seed_count"] == 5
    assert rolling["complete_horizon_seed_count"] == 4
    assert rolling["incomplete_horizon_seed_count"] == 1
    assert rolling["present_seeds"] == list(FINAL_SEEDS)
    assert rolling["complete_horizon_seeds"] == [202, 303, 404, 505]
    assert rolling["incomplete_horizon_seeds"] == [101]
    assert rolling["divergent_seeds"] == [101]
    assert rolling["presence_coverage"] == 1.0
    assert rolling["Status"] == "incomplete_seed_coverage"
    assert rolling["status"] == "incomplete_horizon_coverage"
    assert rf_distill["coverage"] == 1.0
    assert rf_distill["Status"] == "complete"


def test_rf_minakawa_and_invariant_models_get_distinct_coverage_semantics() -> None:
    ledgers: dict[str, pd.DataFrame] = {}
    metadata: dict[str, dict[str, object]] = {}
    families = (
        "random_forest", "minakawa_ggae_gravity",
        "minakawa_mlp_paper", "minakawa_mlp_rich",
    )
    for family in families:
        for seed in FINAL_SEEDS:
            identity = f"{family}:comparison:seed{seed}"
            ledgers[identity] = _ledger((2019, 2020))
            metadata[identity] = _metadata(family, "comparison", seed)

    gm_identity = "gm_large:comparison:deterministic"
    ledgers[gm_identity] = _ledger((2019, 2020))
    metadata[gm_identity] = {
        "family": "gm_large", "condition": "comparison", "role": "comparison",
        "model_group": "learned_comparison_model", "seed": None,
        "seed_invariant": True, "primary_result": True,
    }
    deterministic_identity = "naive_baseline:persistence:deterministic"
    ledgers[deterministic_identity] = _ledger((2019, 2020))
    metadata[deterministic_identity] = {
        "family": "naive_baseline", "condition": "persistence", "role": "deterministic",
        "model_group": "deterministic_naive_baseline", "seed": None,
        "seed_invariant": True, "primary_result": True,
    }

    result = finalize_evaluation(
        ledgers=ledgers, surge_threshold=0.35, bootstrap_seed=1,
        bootstrap_repetitions=8, model_metadata=metadata,
    )
    coverage = _coverage_records(result)
    assert {
        key[0] for key in coverage
    } == set(families)
    assert not any(key[0] == "gm_large" for key in coverage)
    assert not any(key[0] == "naive_baseline" for key in coverage)
