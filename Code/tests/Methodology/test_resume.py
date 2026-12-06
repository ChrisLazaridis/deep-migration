from __future__ import annotations

import json

import pytest
import torch

from Scientific_Protocol.methodology_artifacts import (
    ArtifactError,
    build_run_manifest,
    build_unit_record,
    validate_run_manifest,
    write_unit_record,
)
from configs.methodology import experiment_config_from_mapping
from Evaluation.resume import reusable_unit


def _config(tmp_path):
    return experiment_config_from_mapping(
        {
            "run_id": "test-v2",
            "data_root": str(tmp_path / "data"),
            "output_root": str(tmp_path / "out"),
            "hpo_folds": [{"fold_id": "hist", "train_end_year": 2017, "validation_year": 2018}],
            "outer_evaluation_years": [2019, 2020],
            "hpo_trial_budgets": {"fusion": 1},
            "broad_seed": 42,
            "confirmation_seeds": [11, 42, 73],
            "final_seeds": [101, 202, 303, 404, 505],
            "enabled_model_families": ["tower_fusion"],
            "bootstrap_seed": 314159,
            "bootstrap_repetitions": 2,
            "surge_threshold": 0.35,
            "device": "cpu",
        }
    )


def test_v2_manifest_and_pending_unit_metadata_have_no_hash_contract(tmp_path):
    config = _config(tmp_path)
    manifest = build_run_manifest(
        config=config.manifest_config(), device={"requested": "cpu", "resolved": "cpu"},
        model_roster=[],
    )
    validate_run_manifest(manifest)
    encoded = json.dumps(manifest).lower()
    assert "hash" not in encoded
    assert "digest" not in encoded

    unit = build_unit_record(
        model_family="fusion", condition="rolling", seed=101,
        target_year=2019, training_cutoff=2018,
        selected_config_name="fusion_v2", checkpoint_path=str(tmp_path / "model.pt"),
        prediction_path=str(tmp_path / "predictions.parquet"),
        tensor_dimensions={"hidden": 4},
    )
    assert "hash" not in json.dumps(unit).lower()
    assert unit["unit_id"] == "fusion__rolling__seed101__target2019"


def test_v2_resume_uses_metadata_and_loadability_for_fixture(tmp_path):
    model = torch.nn.Linear(2, 1)
    checkpoint = tmp_path / "model.pt"
    torch.save({"state_dict": model.state_dict(), "tensor_dimensions": {"input": 2}}, checkpoint)
    prediction = tmp_path / "prediction.parquet"
    prediction.write_bytes(b"fixture")
    metadata = tmp_path / "unit.json"
    unit = build_unit_record(
        model_family="fusion", condition="rolling", seed=101,
        target_year=2019, training_cutoff=2018,
        selected_config_name="fusion_v2", checkpoint_path=str(checkpoint),
        prediction_path=str(prediction), tensor_dimensions={"input": 2}, status="evaluated",
        test_fixture=True,
    )
    write_unit_record(metadata, unit)
    resumed = reusable_unit(
        metadata,
        expected={"model_family": "fusion", "target_year": 2019, "training_cutoff": 2018},
        model=model,
    )
    assert resumed is not None
    checkpoint.write_bytes(checkpoint.read_bytes())
    assert reusable_unit(metadata, expected={"target_year": 2019}, model=model) is not None


def test_partial_and_failed_units_fail_closed(tmp_path):
    metadata = tmp_path / "unit.json"
    partial = build_unit_record(
        model_family="fusion", condition="rolling", seed=101,
        target_year=2019, training_cutoff=2018,
        selected_config_name="fusion_v2", checkpoint_path=str(tmp_path / "missing.pt"),
        prediction_path=str(tmp_path / "prediction.parquet"), tensor_dimensions={}, status="training",
    )
    write_unit_record(metadata, partial)
    with pytest.raises(ArtifactError, match="partial"):
        reusable_unit(metadata, expected={"target_year": 2019})

    failed = {**partial, "status": "failed"}
    write_unit_record(metadata, failed)
    with pytest.raises(ArtifactError, match="failed"):
        reusable_unit(metadata, expected={"target_year": 2019})


def test_resume_rejects_selected_configuration_change(tmp_path):
    """Resume validation rejects a changed Fusion selection identity."""
    model = torch.nn.Linear(2, 1)
    checkpoint = tmp_path / "model.pt"
    torch.save({"state_dict": model.state_dict(), "tensor_dimensions": {"input": 2}}, checkpoint)
    prediction = tmp_path / "prediction.parquet"
    prediction.write_bytes(b"fixture")
    metadata = tmp_path / "unit.json"
    unit = build_unit_record(
        model_family="fusion", condition="rolling", seed=101,
        target_year=2019, training_cutoff=2018,
        selected_config_name="fusion_rolling", checkpoint_path=str(checkpoint),
        prediction_path=str(prediction), tensor_dimensions={"input": 2}, status="evaluated",
        configuration={"head_geometry": "64x32"},
        test_fixture=True,
    )
    write_unit_record(metadata, unit)
    with pytest.raises(ArtifactError, match="selected_config_name"):
        reusable_unit(
            metadata,
            expected={"selected_config_name": "fusion_rf_distill", "configuration": {"head_geometry": "128x64"}},
            model=model,
        )


def test_resume_rejects_wrong_checkpoint_structure(tmp_path):
    """Resume validation rejects state keys from an incompatible model."""
    model = torch.nn.Linear(2, 1)
    checkpoint = tmp_path / "model.pt"
    torch.save({"state_dict": {"wrong": torch.ones(1)}}, checkpoint)
    prediction = tmp_path / "prediction.parquet"
    prediction.write_bytes(b"fixture")
    metadata = tmp_path / "unit.json"
    unit = build_unit_record(
        model_family="fusion", condition="rolling", seed=101,
        target_year=2019, training_cutoff=2018,
        selected_config_name="fusion_rolling", checkpoint_path=str(checkpoint),
        prediction_path=str(prediction), tensor_dimensions={}, status="trained",
        configuration={"head_geometry": "64x32"},
        test_fixture=True,
    )
    write_unit_record(metadata, unit)
    with pytest.raises(ArtifactError, match="state-dict keys"):
        reusable_unit(metadata, expected={"target_year": 2019}, model=model)


def test_hpo_cannot_use_outer_years(tmp_path):
    with pytest.raises(ArtifactError, match="outer evaluation"):
        experiment_config_from_mapping(
            {
                "run_id": "bad", "data_root": str(tmp_path), "output_root": str(tmp_path / "out"),
                "hpo_folds": [{"fold_id": "bad", "train_end_year": 2018, "validation_year": 2019}],
                "outer_evaluation_years": [2019], "hpo_trial_budgets": {"fusion": 1},
                "broad_seed": 42, "confirmation_seeds": [11], "final_seeds": [101],
                "enabled_model_families": ["tower_fusion"], "bootstrap_seed": 1,
                "bootstrap_repetitions": 2, "surge_threshold": 0.35, "device": "cpu",
            }
        )
