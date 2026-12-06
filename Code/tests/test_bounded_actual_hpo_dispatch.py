from __future__ import annotations

from pathlib import Path

import optuna
import pytest

from Scientific_Protocol.artifacts import ArtifactError
from Scientific_Protocol.methodology_artifacts import read_json_object
from Scientific_Protocol.methodology_artifacts import CandidateInfeasible
from Training.providers import SyntheticCutoffProvider, validate_provider_payload
from Tuning.canonical_hpo import (
    _final_epoch_budget,
    _paired_row,
    _read_paired_confirmation_unit,
    _write_paired_confirmation_unit,
)
from Tuning.fusion import suggest_fusion_parameters
from Tuning.runners import (
    SharedTowerInitializationInfeasible,
    repository_family_runner,
    repository_paired_fusion_runner,
)
from Tuning.search_spaces import suggest_parameters
from Tuning.selection_registry import selection_record, write_selection_registry
from configs.methodology import HPOFold


def _payloads(provider: SyntheticCutoffProvider, *, phase: str = "broad") -> dict:
    fold = HPOFold("fold_2016", 2015, 2016)
    return {
        family: validate_provider_payload(
            provider, family=family, train_cutoff_year=fold.train_end_year,
            validation_year=fold.validation_year, phase=phase,
        )
        for family in ("fusion", "tower_a", "tower_b", "tower_c", "random_forest")
    }


def test_bounded_actual_optuna_repository_hpo_smoke(tmp_path: Path) -> None:
    """Run concrete adapters through real Optuna on a synthetic fold only."""
    provider = SyntheticCutoffProvider()
    fold = HPOFold("fold_2016", 2015, 2016)
    payloads = _payloads(provider)

    tower_study = optuna.create_study(
        study_name="bounded_tower_a", direction="minimize",
        storage=f"sqlite:///{tmp_path / 'tower.sqlite'}", load_if_exists=False,
    )
    tower_results = []

    def tower_objective(trial):
        parameters = suggest_parameters(trial, "tower_a")
        result = repository_family_runner(
            family="tower_a", provider_payload=payloads["tower_a"],
            parameters=parameters, seed=42, device="cpu", checkpoint_calendar=(1,),
        )
        tower_results.append((parameters, result))
        return float(result["point_score"])

    tower_study.optimize(tower_objective, n_trials=1)
    assert len(tower_study.trials) == 1
    tower_parameters, tower_result = tower_results[0]
    confirmation_rows = []
    for seed in (11, 42, 73):
        for confirmation_fold in (
            HPOFold("fold_2016", 2015, 2016),
            HPOFold("fold_2017", 2016, 2017),
            HPOFold("fold_2018", 2017, 2018),
        ):
            confirmation_payload = validate_provider_payload(
                provider, family="tower_a",
                train_cutoff_year=confirmation_fold.train_end_year,
                validation_year=confirmation_fold.validation_year,
                phase="confirmation",
            )
            result = repository_family_runner(
                family="tower_a", provider_payload=confirmation_payload,
                parameters=tower_parameters, seed=seed, device="cpu",
                checkpoint_calendar=(1,),
            )
            confirmation_rows.append({
                "selected_epoch": result["selected_epoch"],
                "point_score": result["point_score"],
            })
    derived_budget = _final_epoch_budget(confirmation_rows, family="tower_a")
    assert derived_budget == 5

    rf_study = optuna.create_study(
        study_name="bounded_random_forest", direction="minimize",
        storage=f"sqlite:///{tmp_path / 'random_forest.sqlite'}", load_if_exists=False,
    )
    rf_results = []

    def rf_objective(trial):
        parameters = suggest_parameters(trial, "random_forest")
        result = repository_family_runner(
            family="random_forest", provider_payload=payloads["random_forest"],
            parameters=parameters, seed=42, device="cpu",
        )
        rf_results.append((parameters, result))
        return float(result["point_score"])

    rf_study.optimize(rf_objective, n_trials=1)
    assert len(rf_study.trials) == 1
    rf_parameters, rf_result = rf_results[0]
    assert rf_result["selected_epoch"] == 1

    selections = {
        "tower_a": selection_record(
            family="tower_a", parameters=tower_parameters,
            selected_trial=int(tower_study.best_trial.number),
            final_epoch_budget=derived_budget,
        ),
        "tower_b": selection_record(
            family="tower_b", parameters={
                "economic_hidden_dim": 4, "conflict_hidden_dim": 4,
                "social_hidden_dim": 4, "sequence_length": 3, "dropout": 0.1,
                "lr": 1e-3, "weight_decay": 1e-6, "batch_size": 2048,
                "gradient_clip_norm": 1.0,
            }, final_epoch_budget=1,
        ),
        "tower_c": selection_record(
            family="tower_c", parameters={
                "hidden_dim": 16, "sequence_length": 5, "dropout": 0.1,
                "lr": 1e-3, "weight_decay": 1e-6, "batch_size": 2048,
                "shock_weight": 5.0, "reconstruction_weight": 0.3,
                "variance_weight": 5.0, "covariance_weight": 5.0,
            }, final_epoch_budget=1,
        ),
        "random_forest": selection_record(
            family="random_forest", parameters=rf_parameters,
            selected_trial=int(rf_study.best_trial.number), final_epoch_budget=None,
        ),
    }
    fusion_parameters = {
        "head_geometry": "64x32", "head_1": 64, "head_2": 32,
        "head_dropout": 0.1, "weight_decay": 1e-6, "cagrad_alpha": 0.4,
        "auxiliary_absolute_log_coefficient": 0.1,
        "burn_in_epochs": 25, "kd_coefficient": 0.3,
        "tower_a_lr": 1e-4, "tower_b_lr": 1e-4, "tower_c_lr": 1e-4,
        "fusion_lr": 1e-3,
    }
    fusion_study = optuna.create_study(
        study_name="bounded_fusion", direction="minimize",
        storage=f"sqlite:///{tmp_path / 'fusion.sqlite'}", load_if_exists=False,
    )
    fusion_results = []
    fusion_payloads = _payloads(provider, phase="confirmation")

    def fusion_objective(trial):
        """Run one fixed valid concatenation candidate through paired fits.

        Args:
            trial: Optuna trial sampling the fixed smoke head geometry.

        Returns:
            Mean point score across the rolling and RF distillation conditions.
        """
        # Optuna owns the candidate; the test fixes the chosen valid point only
        # to keep this smoke bounded while still executing the real paired runner.
        trial.suggest_categorical("head_geometry", ["64x32"])
        parameters = dict(fusion_parameters)
        result = repository_paired_fusion_runner(
            family="fusion", condition="rolling", parameters=parameters, seed=11,
            device="cpu", provider_payload=fusion_payloads["fusion"],
            provider_payloads=fusion_payloads, selection_registry={"selections": selections},
            checkpoint_calendar=(1,),
        )
        fusion_results.append(result)
        scores = [float(result[condition]["point_score"]) for condition in ("rolling", "rf_distill")]
        return sum(scores) / len(scores)

    fusion_study.optimize(fusion_objective, n_trials=1)
    assert len(fusion_study.trials) == 1
    paired = fusion_results[0]
    assert paired["rolling"]["status"] == "completed"
    assert paired["rf_distill"]["status"] == "completed"
    assert paired["rolling"]["pairing"]["initial_state_identity"] == paired["rf_distill"]["pairing"]["initial_state_identity"]
    assert paired["rolling"]["pairing"]["sampler_plan_identity"] == paired["rf_distill"]["pairing"]["sampler_plan_identity"]

    confirmation_root = tmp_path / "fusion_confirmation"
    confirmation_outcomes = {
        condition: {
            "status": "completed",
            "row": _paired_row(
                paired, condition=condition, fold=fold, seed=11,
                parameters=fusion_parameters,
            ),
            "pairing": paired[condition]["pairing"],
        }
        for condition in ("rolling", "rf_distill")
    }
    _write_paired_confirmation_unit(
        confirmation_root, trial_number=0, parameters=fusion_parameters,
        fold=fold, seed=11, conditions=confirmation_outcomes,
    )
    persisted = _read_paired_confirmation_unit(
        confirmation_root, trial_number=0, parameters=fusion_parameters,
        fold=fold, seed=11,
    )
    assert persisted is not None
    assert persisted["conditions"]["rolling"]["completion_status"] == "completed"
    assert persisted["conditions"]["rf_distill"]["completion_status"] == "completed"

    registry_path = tmp_path / "selection_registry.json"
    registry = write_selection_registry(
        registry_path, run_id="bounded_actual_hpo", selections={
            "tower_a": selections["tower_a"],
            "tower_b": selections["tower_b"],
            "tower_c": selections["tower_c"],
            "random_forest": selections["random_forest"],
            "fusion:rolling": selection_record(
                family="fusion", condition="rolling", parameters=fusion_parameters,
                selected_trial=0, final_epoch_budget=1,
            ),
            "fusion:rf_distill": selection_record(
                family="fusion", condition="rf_distill", parameters={**fusion_parameters, "condition": "rf_distill"},
                selected_trial=0, final_epoch_budget=1,
            ),
        }, protocol_metadata={"test_only": True}, completion_status="partial",
    )
    assert registry["selections"]["random_forest"]["final_epoch_budget"] is None
    assert registry["selections"]["tower_a"]["final_epoch_budget"] == derived_budget
    assert read_json_object(registry_path, label="bounded selection registry")["run_id"] == "bounded_actual_hpo"


def test_shared_tower_initialization_failure_is_atomic_and_structural(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = SyntheticCutoffProvider()
    payloads = _payloads(provider)
    selections = {
        "tower_a": selection_record(family="tower_a", parameters={"x": 1}, final_epoch_budget=1),
        "tower_b": selection_record(family="tower_b", parameters={"x": 1}, final_epoch_budget=1),
        "tower_c": selection_record(family="tower_c", parameters={"x": 1}, final_epoch_budget=1),
        "random_forest": selection_record(family="random_forest", parameters={"x": 1}),
    }

    def candidate_failure(**_kwargs):
        raise CandidateInfeasible("tower numerical failure")

    import Training.tower_initialization_builder as builder

    monkeypatch.setattr(builder, "build_tower_initialization", candidate_failure)
    with pytest.raises(SharedTowerInitializationInfeasible, match="shared_tower_initialization"):
        repository_paired_fusion_runner(
            family="fusion", condition="rolling", parameters={}, seed=11, device="cpu",
            provider_payload=payloads["fusion"], provider_payloads=payloads,
            selection_registry={"selections": selections}, checkpoint_calendar=(1,),
        )

    def structural_failure(**_kwargs):
        raise ArtifactError("malformed tower artifact")

    monkeypatch.setattr(builder, "build_tower_initialization", structural_failure)
    with pytest.raises(ArtifactError, match="malformed tower artifact"):
        repository_paired_fusion_runner(
            family="fusion", condition="rolling", parameters={}, seed=11, device="cpu",
            provider_payload=payloads["fusion"], provider_payloads=payloads,
            selection_registry={"selections": selections}, checkpoint_calendar=(1,),
        )

    from Tuning.canonical_hpo import _read_paired_confirmation_unit, _write_paired_confirmation_unit

    fold = HPOFold("fold_2016", 2015, 2016)
    reason = "shared_tower_initialization: tower numerical failure"
    failure_pairing = {
        "condition": "rolling",
        "seed": 11,
        "pairing_validation_status": "shared_initialization_infeasible",
        "shared_initialization_failure": True,
        "failure_scope": "shared_tower_initialization",
        "initial_state_structurally_equal": None,
        "sampler_plan_structurally_equal": None,
        "initial_state_identity": None,
        "sampler_plan_identity": None,
        "status": "scientifically_infeasible",
        "reason": reason,
    }
    outcomes = {
        condition: {
            "status": "scientifically_infeasible", "reason": reason,
            "pairing": {**failure_pairing, "condition": condition},
        }
        for condition in ("rolling", "rf_distill")
    }
    _write_paired_confirmation_unit(
        tmp_path, trial_number=0, parameters={"candidate": 1},
        fold=fold, seed=11, conditions=outcomes,
    )
    persisted = _read_paired_confirmation_unit(
        tmp_path, trial_number=0, parameters={"candidate": 1}, fold=fold, seed=11,
    )
    assert persisted["completion_status"] == "scientifically_infeasible"
    assert persisted["failure_scope"] == "shared_tower_initialization"
    assert persisted["reason"] == reason
    for condition in ("rolling", "rf_distill"):
        record = persisted["conditions"][condition]
        assert record["completion_status"] == "scientifically_infeasible"
        assert record["reason"] == reason
        assert record["pairing"]["initial_state_identity"] is None
