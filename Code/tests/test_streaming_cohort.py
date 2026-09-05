from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from Evaluation.rolling import (
    DETERMINISTIC_BASELINES,
    NumericalDivergence,
    RollingEvaluationEngine,
    RollingUnit,
)
from Evaluation.rolling_artifacts import (
    build_prediction_only_frame,
    write_prediction_only_frame,
)
from Scientific_Protocol.methodology_artifacts import read_json_object
from Training.providers import SyntheticCutoffProvider, validate_provider_payload
from Tuning.orchestration import default_configuration
from Tuning.runners import (
    _family_objects,
    _rolling_ledger,
    score_prediction_only_frame,
)


LOCKED_SEEDS = (101, 202, 303, 404, 505)
TARGET_YEAR = 2019


def _record(name: str, parameters: dict[str, Any], budget: int | None = 1) -> dict[str, Any]:
    return {
        "selected_configuration_name": name,
        "selected_parameters": dict(parameters),
        "final_epoch_budget": budget,
    }


def _canonical_selections() -> dict[str, dict[str, Any]]:
    fusion = default_configuration("fusion")
    selections = {
        "tower_a": _record("stream_tower_a", default_configuration("tower_a")),
        "tower_b": _record("stream_tower_b", default_configuration("tower_b")),
        "tower_c": _record("stream_tower_c", default_configuration("tower_c")),
        "random_forest": _record(
            "stream_random_forest", default_configuration("random_forest"), None,
        ),
        "minakawa_ggae_gravity": _record(
            "stream_minakawa_ggae_gravity",
            default_configuration("minakawa_ggae_gravity"),
        ),
        "minakawa_mlp_paper": _record(
            "stream_minakawa_mlp_paper", default_configuration("minakawa_mlp_paper"),
        ),
        "minakawa_mlp_rich": _record(
            "stream_minakawa_mlp_rich", default_configuration("minakawa_mlp_rich"),
        ),
        "fusion:rolling": _record(
            "stream_fusion_rolling", {**fusion, "condition": "rolling"},
        ),
        "fusion:rf_distill": _record(
            "stream_fusion_rf_distill", {**fusion, "condition": "rf_distill"},
        ),
        "gm_large": _record(
            "gm_large_canonical",
            {
                "canonical_model": "CABALLERO_REINA_GM_AVAILABLE_LARGE",
                "feature_lag": 1,
            },
            None,
        ),
    }
    for condition in DETERMINISTIC_BASELINES:
        selections[condition] = _record(
            f"stream_{condition}", {"condition": condition}, None,
        )
    return selections


def _prediction_for_request(
    engine: RollingEvaluationEngine, request: Any, *, output_root: Path,
) -> Path:
    unit = request.unit
    family = (
        "deterministic_baselines"
        if unit.model_family in DETERMINISTIC_BASELINES
        else "fusion" if unit.is_fusion else unit.model_family
    )
    payload = request.cutoff_payload["fusion"] if unit.is_fusion else request.cutoff_payload
    component = payload["components"][family]
    _, capability, _ = _family_objects(component, family)
    prediction = np.zeros_like(
        capability.prediction.prediction_eligible, dtype=np.float64,
    )
    prediction[capability.prediction.prediction_eligible] = np.log1p(
        2.0 + 0.001 * (unit.seed or 0),
    )
    frame = build_prediction_only_frame(
        capability=capability,
        prediction=prediction,
        model_family=unit.model_family,
        condition=unit.condition,
        seed=unit.seed,
        training_cutoff=unit.training_cutoff,
        selected_config_name=request.selected_config_name,
    )
    path = (
        output_root / "prediction_only" / unit.model_family
        / (unit.condition or "default")
        / ("deterministic" if unit.seed is None else f"seed{unit.seed}")
        / f"{unit.target_year}.parquet"
    )
    write_prediction_only_frame(path, frame)
    return path


def test_prediction_frame_scorer_matches_legacy_gate_path() -> None:
    first_provider = SyntheticCutoffProvider()
    first_payload = validate_provider_payload(
        first_provider,
        family="random_forest",
        train_cutoff_year=2018,
        validation_year=2019,
        phase="rolling",
    )
    first_component = first_payload["components"]["random_forest"]
    _, first_capability, _ = _family_objects(first_component, "random_forest")
    prediction = np.zeros_like(
        first_capability.prediction.prediction_eligible, dtype=np.float64,
    )
    prediction[first_capability.prediction.prediction_eligible] = np.log1p(3.0)
    legacy = _rolling_ledger(
        capability=first_capability,
        scoring=first_component["scoring"],
        prediction=prediction,
    )

    second_provider = SyntheticCutoffProvider()
    second_payload = validate_provider_payload(
        second_provider,
        family="random_forest",
        train_cutoff_year=2018,
        validation_year=2019,
        phase="rolling",
    )
    second_component = second_payload["components"]["random_forest"]
    _, second_capability, _ = _family_objects(second_component, "random_forest")
    frame = build_prediction_only_frame(
        capability=second_capability,
        prediction=prediction,
        model_family="random_forest",
        condition=None,
        seed=101,
        training_cutoff=2018,
        selected_config_name="random_forest",
    )
    view = second_component["scoring"]["truth_gate"].open_after_prediction(prediction)
    streamed = score_prediction_only_frame(frame, view)
    pd.testing.assert_frame_equal(
        legacy.reset_index(drop=True), streamed.reset_index(drop=True),
        check_dtype=True,
    )


def test_all_divergent_cohort_records_causal_history_without_truth_snapshot(
    tmp_path: Path,
) -> None:
    provider = SyntheticCutoffProvider()
    engine = RollingEvaluationEngine(
        output_root=tmp_path,
        observed_history=provider.initial_observed_history(2018),
        selected_configurations={
            "random_forest": _record("synthetic_rf", {"n_estimators": 1}, None),
        },
        provider=provider,
    )
    unit = RollingUnit("random_forest", None, 101, TARGET_YEAR, "comparison")
    fit_calls = 0

    def fit(_request: Any) -> dict[str, Any]:
        nonlocal fit_calls
        fit_calls += 1
        raise NumericalDivergence("all-divergent smoke")

    def evaluate(_request: Any, _result: Any) -> dict[str, Any]:
        raise AssertionError("all-divergent cohorts must not materialize predictions")

    result = engine.run((unit,), fit_unit=fit, evaluate_unit=evaluate)
    assert [item["status"] for item in result] == ["numerical_divergence"]
    assert fit_calls == 1
    cohort_path, snapshot_path = engine._cohort_paths(TARGET_YEAR)
    cohort = read_json_object(cohort_path, label="all-divergent cohort")
    assert cohort["status"] == "failed"
    assert cohort["prediction_barrier_complete"] is True
    assert cohort["truth_revealed"] is False
    assert cohort["scoring_complete"] is False
    assert cohort["history_advanced"] is False
    assert cohort["causal_history_advanced"] is True
    assert cohort["causal_history_source"] == "provider.initial_observed_history"
    assert cohort.get("truth_snapshot_path") is None
    assert not snapshot_path.exists()
    assert TARGET_YEAR in engine.observed_history

    engine.run((unit,), fit_unit=fit, evaluate_unit=evaluate)
    assert fit_calls == 1


def test_resume_after_truth_opening_failure_does_not_reopen_truth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = SyntheticCutoffProvider()
    output_root = tmp_path / "truth_resume"
    engine = RollingEvaluationEngine(
        output_root=output_root,
        observed_history=provider.initial_observed_history(2018),
        selected_configurations={
            "random_forest": _record("synthetic_rf", {"n_estimators": 1}, None),
        },
        provider=provider,
    )
    unit = RollingUnit("random_forest", None, 101, TARGET_YEAR, "comparison")

    def fit(_request: Any) -> dict[str, Any]:
        import torch

        checkpoint = engine._unit_paths(unit)[1]
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": {"weight": torch.ones(1)}}, checkpoint)
        return {"checkpoint_path": checkpoint}

    def materialize(request: Any, _result: Any) -> dict[str, Any]:
        return {"prediction_only_path": _prediction_for_request(
            engine, request, output_root=output_root,
        )}

    from Tuning import runners as runner_module

    original_score = runner_module.score_repository_rolling_prediction

    def fail_scoring(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("simulated scoring crash")

    monkeypatch.setattr(runner_module, "score_repository_rolling_prediction", fail_scoring)
    with pytest.raises(RuntimeError, match="simulated scoring crash"):
        engine.run((unit,), fit_unit=fit, evaluate_unit=materialize)

    cohort_path, snapshot_path = engine._cohort_paths(TARGET_YEAR)
    interrupted = read_json_object(cohort_path, label="interrupted rolling cohort")
    assert interrupted["status"] == "failed"
    assert interrupted["truth_revealed"] is True
    assert interrupted["truth_open_count"] == 1
    assert snapshot_path.is_file()
    build_count = len(provider.calls)

    monkeypatch.setattr(runner_module, "score_repository_rolling_prediction", original_score)
    resumed = engine.run((unit,), fit_unit=fit, evaluate_unit=materialize)
    assert [item["status"] for item in resumed] == ["evaluated"]
    assert len(provider.calls) == build_count
    completed = read_json_object(cohort_path, label="resumed rolling cohort")
    assert completed["status"] == "history_advanced"
    assert completed["truth_open_count"] == 1
    assert completed["truth_revealed"] is True
