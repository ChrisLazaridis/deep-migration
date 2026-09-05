from __future__ import annotations

from pathlib import Path

from Evaluation.resume import reusable_unit
from Evaluation.rolling import RollingEvaluationEngine, RollingUnit
from Scientific_Protocol.artifacts import sha256_file
from Scientific_Protocol.methodology_artifacts import (
    build_unit_record, read_json_object, write_unit_record,
)
from Training.providers import SyntheticCutoffProvider, validate_provider_payload
from Tuning.orchestration import default_configuration
from Tuning.runners import _rolling_gm_large_result


def test_gm_large_joblib_checkpoint_is_resumable(tmp_path: Path):
    provider = SyntheticCutoffProvider()
    payload = validate_provider_payload(
        provider, family="gm_large", train_cutoff_year=1997,
        validation_year=1998, phase="rolling",
    )
    checkpoint_path = tmp_path / "gm.joblib"
    prediction_only_path = tmp_path / "gm.prediction.parquet"
    prediction_path = tmp_path / "gm.parquet"
    result = _rolling_gm_large_result(
        provider_payload=payload,
        parameters={"canonical_model": "CABALLERO_REINA_GM_AVAILABLE_LARGE"},
        family="gm_large", selected_config_name="gm_large_canonical",
        seed=None, condition=None, train_cutoff_year=1997, validation_year=1998,
        checkpoint_path=checkpoint_path, prediction_path=prediction_path,
        prediction_only_path=prediction_only_path,
    )
    prediction_path.write_bytes(b"scored fixture")
    metadata_path = tmp_path / "unit.json"
    write_unit_record(metadata_path, build_unit_record(
        model_family="gm_large", condition=None, seed=None,
        target_year=1998, training_cutoff=1997,
        selected_config_name="gm_large_canonical",
        checkpoint_path=str(checkpoint_path), prediction_path=str(prediction_path),
        tensor_dimensions={}, status="evaluated",
            configuration={"canonical_model": "CABALLERO_REINA_GM_AVAILABLE_LARGE"},
            checkpoint_schema=result["checkpoint_schema"],
            checkpoint_components=result["checkpoint_components"],
            checkpoint_sha256=sha256_file(checkpoint_path),
            prediction_artifact_path=str(result["prediction_artifact_path"]),
            prediction_artifact_sha256=str(result["prediction_artifact_sha256"]),
            prediction_artifact_schema=str(result["prediction_artifact_schema"]),
            prediction_artifact_columns=result["prediction_artifact_columns"],
            prediction_artifact_row_count=int(result["prediction_artifact_row_count"]),
            scored_artifact_sha256=sha256_file(prediction_path),
        ))

    reusable = reusable_unit(
        metadata_path,
        expected={
            "model_family": "gm_large", "condition": None, "seed": None,
            "target_year": 1998, "training_cutoff": 1997,
        },
    )
    assert reusable is not None
    assert reusable["status"] == "evaluated"


def test_deterministic_unit_resume_does_not_require_checkpoint(tmp_path: Path):
    provider = SyntheticCutoffProvider()
    unit = RollingUnit("persistence", "persistence", None, 2001, "deterministic")
    engine = RollingEvaluationEngine(
        output_root=tmp_path,
        observed_history=provider.initial_observed_history(2000),
        selected_configurations={
            "persistence": {
                "selected_configuration_name": "persistence",
                "selected_parameters": {"condition": "persistence"},
            },
        },
        provider=provider,
    )

    first = engine.run_repository((unit,), device="cpu")
    assert [item["status"] for item in first] == ["evaluated"]
    metadata_path, _, _ = engine._unit_paths(unit)
    metadata = read_json_object(metadata_path, label="deterministic unit")
    assert metadata["checkpoint_path"] == ""

    second = engine.run_repository((unit,), device="cpu")
    assert [item["status"] for item in second] == ["evaluated"]


def test_repository_resume_reconstructs_prediction_from_checkpoint(tmp_path: Path):
    provider = SyntheticCutoffProvider()
    engine = RollingEvaluationEngine(
        output_root=tmp_path,
        observed_history=provider.initial_observed_history(2000),
        selected_configurations={
            "random_forest": {
                "selected_configuration_name": "resume_random_forest",
                "selected_parameters": default_configuration("random_forest"),
                "final_epoch_budget": None,
            },
        },
        provider=provider,
    )
    unit = RollingUnit("random_forest", None, 101, 2001, "comparison")
    first = engine.run_repository((unit,), device="cpu")
    assert [item["status"] for item in first] == ["evaluated"]

    metadata_path, checkpoint_path, scored_path = engine._unit_paths(unit)
    metadata = read_json_object(metadata_path, label="resume unit")
    checkpoint_bytes = checkpoint_path.read_bytes()
    checkpoint_digest = sha256_file(checkpoint_path)
    for key in (
        "prediction_artifact_path", "prediction_artifact_sha256",
        "prediction_artifact_schema", "prediction_artifact_columns",
        "prediction_artifact_row_count", "scored_artifact_sha256",
    ):
        metadata.pop(key, None)
    metadata["status"] = "trained"
    write_unit_record(metadata_path, metadata)
    engine._cohort_paths(2001)[0].unlink()
    engine._cohort_paths(2001)[1].unlink()
    engine._prediction_only_path(unit).unlink()
    scored_path.unlink()

    resumed = engine.run_repository((unit,), device="cpu")
    assert [item["status"] for item in resumed] == ["evaluated"]
    assert checkpoint_path.read_bytes() == checkpoint_bytes
    assert sha256_file(checkpoint_path) == checkpoint_digest


def test_repository_fusion_resume_reuses_full_checkpoint_state(tmp_path: Path):
    provider = SyntheticCutoffProvider()

    def selection(name: str, parameters: dict, budget: int | None):
        return {
            "selected_configuration_name": name,
            "selected_parameters": dict(parameters),
            "final_epoch_budget": budget,
        }

    tower_selections = {
        family: selection(f"resume_{family}", default_configuration(family), 1)
        for family in ("tower_a", "tower_b", "tower_c")
    }
    fusion_parameters = {**default_configuration("fusion"), "condition": "rolling"}
    selections = {
        **tower_selections,
        "random_forest": selection(
            "resume_random_forest", default_configuration("random_forest"), None,
        ),
        "fusion:rolling": selection("resume_fusion_rolling", fusion_parameters, 1),
    }
    engine = RollingEvaluationEngine(
        output_root=tmp_path,
        observed_history=provider.initial_observed_history(2000),
        selected_configurations={
            **tower_selections, "fusion:rolling": selections["fusion:rolling"],
        },
        provider=provider,
        selection_registry={"selections": selections},
    )
    unit = RollingUnit("fusion", "rolling", 101, 2001, "principal")
    first = engine.run_repository((unit,), device="cpu")
    assert [item["status"] for item in first] == ["evaluated"]

    metadata_path, checkpoint_path, scored_path = engine._unit_paths(unit)
    metadata = read_json_object(metadata_path, label="fusion resume unit")
    checkpoint_bytes = checkpoint_path.read_bytes()
    checkpoint_digest = sha256_file(checkpoint_path)
    for key in (
        "prediction_artifact_path", "prediction_artifact_sha256",
        "prediction_artifact_schema", "prediction_artifact_columns",
        "prediction_artifact_row_count", "scored_artifact_sha256",
    ):
        metadata.pop(key, None)
    metadata["status"] = "trained"
    write_unit_record(metadata_path, metadata)
    engine._cohort_paths(2001)[0].unlink()
    engine._cohort_paths(2001)[1].unlink()
    engine._prediction_only_path(unit).unlink()
    scored_path.unlink()

    resumed = engine.run_repository((unit,), device="cpu")
    assert [item["status"] for item in resumed] == ["evaluated"]
    assert checkpoint_path.read_bytes() == checkpoint_bytes
    assert sha256_file(checkpoint_path) == checkpoint_digest
