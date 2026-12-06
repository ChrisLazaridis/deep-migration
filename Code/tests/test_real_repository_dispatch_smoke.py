from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from Evaluation.rolling import (
    DETERMINISTIC_BASELINES,
    RollingEvaluationEngine,
    RollingUnit,
    build_rolling_roster,
)
from Evaluation.canonical_finalization import finalize_evaluation
from Evaluation.run_rolling import _model_id, _unit_metadata
from Scientific_Protocol.methodology_artifacts import read_json_object
from Training.providers import SyntheticCutoffProvider, validate_provider_payload
from Tuning.orchestration import default_configuration
from Tuning.runners import _teacher_for_component


def _record(name: str, parameters: dict, budget: int | None = None) -> dict:
    return {
        "selected_configuration_name": name,
        "selected_parameters": dict(parameters),
        "final_epoch_budget": budget,
    }


def _real_smoke_selections() -> dict[str, dict]:
    fusion = default_configuration("fusion")
    return {
        "tower_a": _record("smoke_tower_a", default_configuration("tower_a"), 1),
        "tower_b": _record("smoke_tower_b", default_configuration("tower_b"), 1),
        "tower_c": _record("smoke_tower_c", default_configuration("tower_c"), 1),
        "random_forest": _record("smoke_random_forest", default_configuration("random_forest"), None),
        "minakawa_ggae_gravity": _record(
            "smoke_minakawa_ggae_gravity",
            default_configuration("minakawa_ggae_gravity"),
            1,
        ),
        "minakawa_mlp_paper": _record(
            "smoke_minakawa_mlp_paper",
            default_configuration("minakawa_mlp_paper"),
            1,
        ),
        "minakawa_mlp_rich": _record(
            "smoke_minakawa_mlp_rich",
            default_configuration("minakawa_mlp_rich"),
            1,
        ),
        "fusion:rolling": _record("smoke_fusion_rolling", {**fusion, "condition": "rolling"}, 1),
        "fusion:rf_distill": _record(
            "smoke_fusion_rf_distill", {**fusion, "condition": "rf_distill"}, 1
        ),
        "gm_large": _record(
            "gm_large_canonical",
            {"canonical_model": "CABALLERO_REINA_GM_AVAILABLE_LARGE", "feature_lag": 1},
            None,
        ),
    }


def test_bounded_real_repository_dispatch_smoke(tmp_path: Path) -> None:
    """Exercise the production repository boundary on a tiny synthetic cutoff."""
    # 1. Build the target-local roster and mandatory selected records.
    provider = SyntheticCutoffProvider()
    selections = _real_smoke_selections()
    for condition in DETERMINISTIC_BASELINES:
        selections[condition] = _record(
            f"smoke_{condition}", {"condition": condition}, None
        )
    output_root = tmp_path / "real_repository_smoke"
    engine = RollingEvaluationEngine(
        output_root=output_root,
        observed_history=provider.initial_observed_history(2000),
        selected_configurations={
            key: value for key, value in selections.items()
            if key in {"tower_a", "tower_b", "tower_c", "random_forest",
                       "minakawa_ggae_gravity", "minakawa_mlp_paper", "minakawa_mlp_rich", "gm_large", *DETERMINISTIC_BASELINES,
                       "fusion:rolling", "fusion:rf_distill"}
        },
        provider=provider,
        selection_registry={
            "selections": selections,
            "completion_status": "partial",
        },
    )
    units = (
        RollingUnit("random_forest", None, 101, 2001, "comparison"),
        RollingUnit("random_forest", None, 202, 2001, "comparison"),
        RollingUnit("tower_a", None, 101, 2001, "comparison"),
        RollingUnit("tower_b", None, 101, 2001, "comparison"),
        RollingUnit("tower_c", None, 101, 2001, "comparison"),
        RollingUnit("minakawa_ggae_gravity", None, 101, 2001, "comparison"),
        RollingUnit("minakawa_mlp_paper", None, 101, 2001, "comparison"),
        RollingUnit("minakawa_mlp_rich", None, 101, 2001, "comparison"),
        RollingUnit("fusion", "rolling", 101, 2001, "principal"),
        RollingUnit("fusion", "rf_distill", 101, 2001, "principal"),
        RollingUnit("fusion", "rolling_knockout_tower_c", 101, 2001, "knockout"),
        RollingUnit("gm_large", None, None, 2001, "comparison"),
        *(RollingUnit(condition, condition, None, 2001, "deterministic")
          for condition in DETERMINISTIC_BASELINES),
    )

    # 2. Fit and strict-resume each bounded unit before checking its artifacts.
    results = engine.run_repository(units, device="cpu")
    assert len(results) == len(units)
    assert {item["status"] for item in results} == {"evaluated"}
    assert provider.calls and {call["phase"] for call in provider.calls} == {"rolling"}
    assert 2001 in engine.observed_history

    resumed = engine.run_repository(units, device="cpu")
    assert [item["status"] for item in resumed] == ["evaluated"] * len(units)

    fresh_fusion_payload = validate_provider_payload(
        provider, family="fusion", train_cutoff_year=2000,
        validation_year=2001, phase="rolling",
    )
    for family in ("fusion", "tower_a", "tower_b", "tower_c", "random_forest"):
        assert fresh_fusion_payload["components"][family].get("private_state_applied") is not True

    # 3. Check only active Tower fits and prediction-before-reveal ordering.
    rf_checkpoints = []
    actual_ledgers = {}
    actual_metadata = {}
    actual_coverage = {}
    for unit in units:
        metadata_path, checkpoint_path, prediction_path = engine._unit_paths(unit)
        metadata = read_json_object(metadata_path, label="real smoke unit")
        assert metadata["status"] == "evaluated"
        assert metadata["training_cutoff"] == 2000
        assert prediction_path.is_file()
        ledger = pd.read_parquet(prediction_path)
        assert np.isfinite(ledger["predicted_log"].to_numpy(dtype=float)).all()
        assert not ledger["used_recursive_lag"].astype(bool).any()
        model_id = _model_id(unit)
        actual_ledgers[model_id] = ledger
        actual_metadata[model_id] = _unit_metadata(unit)
        actual_coverage[model_id] = {
            "status": "complete",
            "planned_target_years": [2001],
            "evaluated_target_years": [2001],
            "divergent_target_years": [],
            "horizon_complete": True,
        }
        if unit.model_family == "random_forest":
            assert metadata["final_epoch_budget"] is None
            assert metadata["random_state"] == unit.seed
            assert metadata["event_log"][:2] == ["fit random_forest", "prediction_materialized"]
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            estimator = checkpoint["state_dict"]["estimator"]
            assert estimator.random_state == unit.seed
            rf_checkpoints.append(estimator)
        if unit.model_family == "fusion":
            excluded = (
                unit.condition.split("_knockout_", 1)[1]
                if unit.condition and "_knockout_" in unit.condition else None
            )
            active_towers = tuple(
                family for family in ("tower_a", "tower_b", "tower_c")
                if family != excluded
            )
            for family in active_towers:
                assert f"fit {family}" in metadata["event_log"]
            if excluded is not None:
                assert f"fit {excluded}" not in metadata["event_log"]
            assert metadata["checkpoint_components"].get(excluded) is not True
            assert metadata["event_log"].index("prediction_materialized") < metadata["event_log"].index("target_truth_opened")

    # 4. Preserve distinct RF seeds and finalize the common observed cohort.
    assert len(rf_checkpoints) == 2
    assert rf_checkpoints[0] is not rf_checkpoints[1]
    assert rf_checkpoints[0].random_state != rf_checkpoints[1].random_state

    teacher_payload = validate_provider_payload(
        provider, family="random_forest", train_cutoff_year=2000,
        validation_year=2001, phase="rolling",
    )
    teacher = _teacher_for_component(
        teacher_payload["components"]["random_forest"],
        selected_rf_configuration=selections["random_forest"]["selected_parameters"],
        target_year=2001,
    )
    assert set(teacher["rf_random_state"].astype(int)) == {42}

    full_roster = build_rolling_roster(
        enabled_model_families=(
            "tower_fusion", "random_forest", "gm_large", "deterministic_baselines",
            "minakawa_ggae_gravity", "minakawa_mlp_paper", "minakawa_mlp_rich",
        ),
        target_years=(2019, 2020, 2021, 2022, 2023),
        final_seeds=(101, 202, 303, 404, 505),
    )
    target_years = (2019, 2020, 2021, 2022, 2023)
    per_year_counts = {
        sum(unit.target_year == year for unit in full_roster)
        for year in target_years
    }
    assert len(per_year_counts) == 1
    assert len(full_roster) == len(target_years) * per_year_counts.pop()

    finalized = finalize_evaluation(
        ledgers=actual_ledgers,
        surge_threshold=0.35,
        bootstrap_seed=17,
        bootstrap_repetitions=4,
        condition_coverage=actual_coverage,
        model_metadata=actual_metadata,
        require_full_domain_contract=False,
    )
    assert len(finalized["per_seed_metrics"]) == len(actual_ledgers)
    assert finalized["scientific_tables"]
