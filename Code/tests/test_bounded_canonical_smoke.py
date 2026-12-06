from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

from Evaluation.run_rolling import audit_rolling_run, finalize_rolling_run
from Evaluation.rolling_artifacts import build_prediction_only_frame, write_prediction_only_frame
from Evaluation.rolling import DETERMINISTIC_BASELINES, RollingEvaluationEngine, build_rolling_roster
from Scientific_Protocol.methodology_artifacts import (
    ArtifactError,
    CandidateInfeasible,
    read_json_object,
)
from Training.fusion_trainer import state_identity
from Training.providers import SyntheticCutoffProvider
from Tuning.runners import (
    _family_objects,
    _rolling_deterministic_result,
    _rolling_gm_large_result,
    _teacher_for_component,
)


LOCKED_SEEDS = (101, 202, 303, 404, 505)
TARGET_YEARS = (2019, 2020, 2021, 2022, 2023)


def _selected_configurations() -> dict[str, dict[str, Any]]:
    """Return minimal selected comparison and concat configurations.

    Returns:
        Test-only selections keyed by model family and Fusion condition.
    """
    rf = {
        "n_estimators": 1000,
        "criterion": "squared_error",
        "bootstrap": True,
        "max_depth": 8,
        "min_samples_leaf": 1,
        "min_samples_split": 2,
        "max_features": 1.0,
        "max_samples": 0.6,
    }
    selections: dict[str, dict[str, Any]] = {
        "random_forest": {
            "selected_configuration_name": "synthetic_rf_selected",
            "selected_parameters": rf,
            "final_epoch_budget": None,
        },
        "gm_large": {
            "selected_configuration_name": "gm_large_canonical",
            "selected_parameters": {
                "canonical_model": "CABALLERO_REINA_GM_AVAILABLE_LARGE",
                "feature_lag": 1,
            },
        },
        "fusion:rolling": {
            "selected_configuration_name": "synthetic_fusion_rolling",
            "selected_parameters": {"head_geometry": "64x32"},
            "final_epoch_budget": 1,
        },
        "fusion:rf_distill": {
            "selected_configuration_name": "synthetic_fusion_rf_distill",
            "selected_parameters": {"head_geometry": "64x32"},
            "final_epoch_budget": 1,
        },
    }
    for condition in DETERMINISTIC_BASELINES:
        selections[condition] = {
            "selected_configuration_name": f"{condition}_canonical",
            "selected_parameters": {"condition": condition},
        }
    return selections


def test_bounded_synthetic_canonical_rolling_smoke(tmp_path: Path) -> None:
    provider = SyntheticCutoffProvider()
    selections = _selected_configurations()
    output_root = tmp_path / "rolling"
    config = {
        "provider": "synthetic",
        "enabled_model_families": [
            "tower_fusion", "random_forest", "gm_large", "deterministic_baselines",
        ],
        "target_years": list(TARGET_YEARS),
        "final_seeds": list(LOCKED_SEEDS),
        "include_knockouts": False,
        "observed_history": provider.initial_observed_history(2018),
        "selected_configurations": selections,
        "selection_registry": {"selections": selections},
        "surge_threshold": 0.35,
        "bootstrap_seed": 17,
        "bootstrap_repetitions": 8,
        "require_full_evaluation_contract": True,
    }
    engine = RollingEvaluationEngine(
        output_root=output_root,
        observed_history=config["observed_history"],
        selected_configurations=selections,
        provider=provider,
        selection_registry=config["selection_registry"],
    )
    units = build_rolling_roster(
        enabled_model_families=config["enabled_model_families"],
        target_years=TARGET_YEARS,
        final_seeds=LOCKED_SEEDS,
        include_knockouts=False,
    )
    assert len(units) == 120
    assert engine.selection_registry == {"selections": selections}

    fit_calls: list[tuple[str, str | None, int | None, int]] = []
    teacher_frames: dict[int, pd.DataFrame] = {}
    paired: dict[tuple[int, int], dict[str, Any]] = {}

    def fit(request):
        request.validate()
        unit = request.unit
        assert request.cutoff_payload is not None
        assert request.previous_outer_checkpoint is None
        assert max(request.training_years) <= unit.training_cutoff
        fit_calls.append((unit.model_family, unit.condition, unit.seed, unit.target_year))

        if unit.is_fusion:
            for family in ("fusion", "tower_a", "tower_b", "tower_c", "random_forest"):
                component = request.cutoff_payload[family]["components"][family]
                assert not component.get("private_state_applied", False)
                lag_source = np.asarray(
                    component["prediction"]["previous_lag_source"], dtype=str,
                )
                assert "recursive_model_prediction" not in set(lag_source.ravel())
            if unit.target_year not in teacher_frames:
                component = request.cutoff_payload["random_forest"]["components"]["random_forest"]
                teacher_frames[unit.target_year] = _teacher_for_component(
                    component,
                    selected_rf_configuration=selections["random_forest"]["selected_parameters"],
                    target_year=unit.target_year,
                )
            teacher = teacher_frames[unit.target_year]
            assert (teacher["fit_cutoff_year"].astype(int) < teacher["target_year"].astype(int)).all()

            key = (unit.target_year, int(unit.seed))
            identity = state_identity({
                "synthetic_tower_state": np.asarray([unit.target_year, unit.seed], dtype=np.int64),
            })
            sampler_identity = f"synthetic_sampler:{unit.target_year}:{unit.seed}"
            pair = paired.setdefault(key, {
                "initial_state_identity": identity,
                "sampler_plan_identity": sampler_identity,
                "conditions": set(),
            })
            assert pair["initial_state_identity"] == identity
            assert pair["sampler_plan_identity"] == sampler_identity
            pair["conditions"].add(request.parent_condition)
            if unit.condition == "rolling" and unit.seed == 101 and unit.target_year == 2021:
                raise CandidateInfeasible("bounded synthetic Fusion candidate divergence")

        checkpoint_path = engine._unit_paths(unit)[1]
        if unit.model_family not in DETERMINISTIC_BASELINES:
            torch.save({"state_dict": {"weight": torch.ones(1)}}, checkpoint_path)
        return {
            "checkpoint_path": (
                checkpoint_path
                if unit.model_family not in DETERMINISTIC_BASELINES else None
            ),
            "fit_cutoff_year": unit.training_cutoff,
            "fresh_fit": True,
            "fresh_components": list(request.trainable_components),
            "event_log": ["fresh_fit"],
        }

    def evaluate(request, fit_result):
        unit = request.unit
        assert request.cutoff_payload is not None
        kwargs = {
            "provider_payload": request.cutoff_payload,
            "parameters": dict(request.selected_configuration),
            "seed": unit.seed,
            "condition": unit.condition,
            "train_cutoff_year": unit.training_cutoff,
            "validation_year": unit.target_year,
            "checkpoint_path": engine._unit_paths(unit)[1],
            "prediction_path": engine._unit_paths(unit)[2],
            "prediction_only_path": engine._prediction_only_path(unit),
            "family": (
                "deterministic_baselines" if unit.model_family in DETERMINISTIC_BASELINES
                else "fusion" if unit.is_fusion else unit.model_family
            ),
            "selected_config_name": request.selected_config_name,
        }
        if unit.model_family == "gm_large":
            return _rolling_gm_large_result(**kwargs)
        if unit.model_family in DETERMINISTIC_BASELINES:
            return _rolling_deterministic_result(**kwargs)

        family = "fusion" if unit.is_fusion else unit.model_family
        payload = request.cutoff_payload[family] if unit.is_fusion else request.cutoff_payload
        component = payload["components"][family]
        _, capability, _ = _family_objects(component, family)
        prediction = np.zeros_like(capability.prediction.prediction_eligible, dtype=np.float64)
        prediction[capability.prediction.prediction_eligible] = np.log1p(
            2.0 + 0.01 * (unit.target_year - TARGET_YEARS[0]) + 0.001 * (unit.seed or 0)
        )
        frame = build_prediction_only_frame(
            capability=capability, prediction=prediction,
            model_family=unit.model_family, condition=unit.condition,
            seed=unit.seed, training_cutoff=unit.training_cutoff,
            selected_config_name=request.selected_config_name,
        )
        prediction_path, _ = write_prediction_only_frame(
            engine._prediction_only_path(unit), frame,
        )
        return {"prediction_only_path": prediction_path}

    results = engine.run(units, fit_unit=fit, evaluate_unit=evaluate)
    statuses = Counter(str(item["status"]) for item in results)
    assert statuses == Counter({"evaluated": 119, "numerical_divergence": 1})
    assert ("fusion", "rolling", 101, 2022) in fit_calls
    assert ("fusion", "rolling", 101, 2023) in fit_calls
    assert len(teacher_frames) == len(TARGET_YEARS)
    assert all(set(value["conditions"]) == {"rolling", "rf_distill"} for value in paired.values())
    assert provider.calls and {call["phase"] for call in provider.calls} == {"rolling"}

    ledgers = list((output_root / "predictions").rglob("*.parquet"))
    assert len(ledgers) == 119
    for path in ledgers:
        frame = pd.read_parquet(path)
        assert not frame["used_recursive_lag"].astype(bool).any()
        assert np.isfinite(frame["predicted_log"].to_numpy(dtype=float)).all()

    result = finalize_rolling_run(
        output_root=output_root, config=config, data_root=tmp_path / "unused-data-root",
    )
    assert result["rolling_audit"]["complete"] is True
    assert len(result["model_year_inventory"]) == 120
    assert len(result["divergence_inventory"]) == 1
    assert result["condition_coverage"]["fusion:rolling:seed101"]["horizon_complete"] is False
    assert result["secondary_ensembles"]["fusion:rolling"]["ensemble_status"] == "partial_year_inventory"
    assert result["seed_aggregates"]
    assert result["unpaired_comparisons"]
    assert all(not row["Paired"] for row in result["unpaired_comparisons"])


def test_incomplete_rolling_audit_counts_only_terminal_units(tmp_path: Path) -> None:
    config = {
        "provider": "synthetic",
        "enabled_model_families": ["random_forest"],
        "target_years": [2019],
        "final_seeds": list(LOCKED_SEEDS),
        "include_knockouts": False,
        "selected_configurations": _selected_configurations(),
    }

    output_root = tmp_path / "rolling"
    with pytest.raises(ArtifactError, match="lacks terminal coverage"):
        audit_rolling_run(
            output_root=output_root,
            config=config,
            data_root=tmp_path / "unused-data-root",
        )
    result = read_json_object(
        output_root / "ROLLING_COMPLETION_AUDIT.json",
        label="rolling completion audit",
    )

    assert result["complete"] is False
    assert result["terminal_unit_count"] == 0
    assert result["incomplete_units"][0] == "cohort:target2019"
    assert len(result["incomplete_units"]) == 1 + len(LOCKED_SEEDS)
