from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from Scientific_Protocol.artifacts import sha256_file
from Scientific_Protocol.methodology_artifacts import ArtifactError, build_unit_record, write_unit_record
from Evaluation.rolling import (
    NumericalDivergence,
    RollingEvaluationEngine,
    assert_causal_teacher_rows,
    build_rolling_roster,
    deterministic_history_window,
)


def _engine(tmp_path):
    return RollingEvaluationEngine(
        output_root=tmp_path,
        observed_history={2018: "obs2018", 2019: "obs2019", 2020: "obs2020"},
        selected_configurations={
            "rolling": {"selected_configuration_name": "fusion_rolling", "parameters": {"name": "rolling"}},
            "rf_distill": {"selected_configuration_name": "fusion_rf_distill", "parameters": {"name": "distill"}},
            "random_forest": {"name": "rf"},
        },
    )


def test_rolling_requests_are_expanding_observed_and_fresh(tmp_path):
    engine = _engine(tmp_path)
    units = build_rolling_roster(
        enabled_model_families=["tower_fusion"], target_years=[2019, 2020],
        final_seeds=[101], include_knockouts=False,
    )
    observed = []

    def fit(request):
        observed.append(request)
        assert request.previous_outer_checkpoint is None
        checkpoint = tmp_path / f"{request.unit.target_year}.pt"
        torch.save({"state_dict": {"weight": torch.ones(1)}}, checkpoint)
        return {"checkpoint_path": checkpoint, "tensor_dimensions": {}}

    def evaluate(request, result):
        prediction = tmp_path / f"{request.unit.target_year}.parquet"
        prediction.write_bytes(b"fixture")
        return {"prediction_path": prediction}

    results = engine.run(units, fit_unit=fit, evaluate_unit=evaluate)
    assert len(results) == 4  # two conditions x two targets, derived from config
    by_year = {request.unit.target_year: request for request in observed if request.unit.condition == "rolling"}
    assert by_year[2019].training_years == (2018,)
    assert by_year[2020].training_years == (2018, 2019)
    assert 2019 not in by_year[2019].training_years
    assert by_year[2020].observed_history[2019] == "obs2019"
    assert by_year[2020].trainable_components == ("tower_a", "tower_b", "tower_c", "fusion")


def test_year_local_divergence_does_not_block_later_refit(tmp_path):
    engine = _engine(tmp_path)
    units = build_rolling_roster(
        enabled_model_families=["random_forest"], target_years=[2019, 2020],
        final_seeds=[101], include_knockouts=False,
    )
    fits = []

    def fit(request):
        fits.append(request.unit.target_year)
        if request.unit.target_year == 2019:
            raise NumericalDivergence("synthetic")
        checkpoint = tmp_path / "2020.pt"
        torch.save({"state_dict": {"weight": torch.ones(1)}}, checkpoint)
        return {"checkpoint_path": checkpoint}

    def evaluate(request, result):
        prediction = tmp_path / "2020.parquet"
        prediction.write_bytes(b"fixture")
        return {"prediction_path": prediction}

    results = engine.run(units, fit_unit=fit, evaluate_unit=evaluate)
    assert fits == [2019, 2020]
    assert [item["status"] for item in results] == ["numerical_divergence", "evaluated"]


def test_teacher_and_deterministic_history_are_causal():
    assert_causal_teacher_rows(
        [{"target_year": 2019, "fit_cutoff_year": 2018}], target_year=2020,
    )
    with pytest.raises(ArtifactError, match="own target"):
        assert_causal_teacher_rows(
            [{"target_year": 2020, "fit_cutoff_year": 2020}], target_year=2020,
        )
    assert deterministic_history_window(
        [1.0, 2.0, 3.0], target_year=2020, source_years=[2018, 2019, 2020], window=5,
    ) == (1.0, 2.0)


def test_resume_reuses_plain_metadata_without_refit(tmp_path):
    engine = _engine(tmp_path)
    units = build_rolling_roster(
        enabled_model_families=["random_forest"], target_years=[2019],
        final_seeds=[101], include_knockouts=False,
    )
    calls = 0

    def fit(request):
        nonlocal calls
        calls += 1
        checkpoint = tmp_path / "model.pt"
        torch.save({"state_dict": {"weight": torch.ones(1)}}, checkpoint)
        return {"checkpoint_path": checkpoint}

    def evaluate(request, result):
        prediction = tmp_path / "prediction.parquet"
        prediction.write_bytes(b"fixture")
        return {"prediction_path": prediction}

    engine.run(units, fit_unit=fit, evaluate_unit=evaluate)
    assert calls == 1
    engine.run(units, fit_unit=fit, evaluate_unit=evaluate)
    assert calls == 1


def test_condition_specific_configs_and_knockouts_inherit_parent(tmp_path):
    engine = _engine(tmp_path)
    units = build_rolling_roster(
        enabled_model_families=["tower_fusion"], target_years=[2019],
        final_seeds=[101], include_knockouts=True,
    )
    requests = []

    def fit(request):
        requests.append(request)
        checkpoint = tmp_path / f"{request.unit.condition}.pt"
        torch.save({"state_dict": {"weight": torch.ones(1)}}, checkpoint)
        return {"checkpoint_path": checkpoint}

    def evaluate(request, result):
        prediction = tmp_path / f"{request.unit.condition}.parquet"
        prediction.write_bytes(b"fixture")
        return {"prediction_path": prediction}

    engine.run(units, fit_unit=fit, evaluate_unit=evaluate)
    rolling = [item for item in requests if item.unit.condition.startswith("rolling")]
    distill = [item for item in requests if item.unit.condition.startswith("rf_distill")]
    assert rolling and distill
    assert {item.selected_config_name for item in rolling} == {"fusion_rolling"}
    assert {item.selected_config_name for item in distill} == {"fusion_rf_distill"}
    assert {item.selected_configuration["name"] for item in rolling} == {"rolling"}
    assert {item.selected_configuration["name"] for item in distill} == {"distill"}


def test_trained_resume_preserves_tensor_metadata(tmp_path):
    engine = _engine(tmp_path)
    units = build_rolling_roster(
        enabled_model_families=["random_forest"], target_years=[2019],
        final_seeds=[101], include_knockouts=False,
    )
    unit = units[0]
    metadata_path, checkpoint_path, prediction_path = engine._unit_paths(unit)
    checkpoint_path.parent.mkdir(parents=True)
    torch.save({"state_dict": {"weight": torch.ones(2, 3)}}, checkpoint_path)
    record = build_unit_record(
        model_family="random_forest", condition=None, seed=101,
        target_year=2019, training_cutoff=2018,
        selected_config_name="random_forest", checkpoint_path=str(checkpoint_path),
        prediction_path=str(prediction_path), tensor_dimensions={"weight": [2, 3]},
        status="trained", configuration={"name": "rf"},
        checkpoint_sha256=sha256_file(checkpoint_path),
    )
    write_unit_record(metadata_path, record)

    def fit(_request):
        raise AssertionError("trained unit must not refit")

    def evaluate(_request, _result):
        prediction_path.parent.mkdir(parents=True)
        prediction_path.write_bytes(b"fixture")
        return {"prediction_path": prediction_path}

    engine.run(units, fit_unit=fit, evaluate_unit=evaluate)
    persisted = json.loads(metadata_path.read_text())
    assert persisted["tensor_dimensions"] == {"weight": [2, 3]}
    assert persisted["configuration"] == {"name": "rf"}
