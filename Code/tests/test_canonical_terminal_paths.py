from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from Scientific_Protocol.artifacts import canonical_json_bytes
from Training.providers import SyntheticCutoffProvider
from Tuning import canonical_hpo
from Tuning.canonical_hpo import frozen_experiment_config, run_canonical_hpo
from Tuning.selection_registry import (
    load_selection_registry,
    registry_path,
    selection_record,
    write_selection_registry,
)


ORDINARY_FAMILIES = (
    "random_forest",
    "tower_a",
    "tower_b",
    "tower_c",
    "minakawa_ggae_gravity",
    "minakawa_mlp_paper",
    "minakawa_mlp_rich",
)


def _bounded_config(tmp_path: Path, family: str):
    base = frozen_experiment_config()
    budgets = dict(base.hpo_trial_budgets)
    budgets[family] = 30 if family == "fusion" else 5
    return replace(
        base,
        run_id=f"bounded_terminal_{family}",
        data_root=tmp_path / "synthetic_data",
        output_root=tmp_path / family,
        hpo_trial_budgets=budgets,
        device="cpu",
    )


def _rf_parameters(index: int) -> dict[str, Any]:
    return {
        "n_estimators": 1000,
        "criterion": "squared_error",
        "bootstrap": True,
        "max_depth": (8, 12, 16, 24, None)[index],
        "min_samples_leaf": (1, 2, 4, 8, 16)[index],
        "min_samples_split": 2,
        "max_features": (1.0, 0.75, 0.50, 0.25, "sqrt")[index],
        "max_samples": (0.60, 0.80, 1.0, 0.60, 0.80)[index],
    }


def _fusion_parameters(index: int) -> dict[str, Any]:
    """Return a deterministic concat-search candidate for a bounded HPO run.

    Args:
        index: Zero-based position used to select a head geometry and dropout.

    Returns:
        Complete fixed Fusion candidate parameters for one bounded trial.
    """
    geometry = ("64x32", "64x64", "128x32", "128x64", "128x128")[index % 5]
    head_1, head_2 = (int(value) for value in geometry.split("x"))
    return {
        "head_geometry": geometry,
        "head_1": head_1,
        "head_2": head_2,
        "head_dropout": 0.10 + 0.01 * index,
        "weight_decay": 1e-6,
        "cagrad_alpha": 0.4,
        "auxiliary_absolute_log_coefficient": 0.1,
        "burn_in_epochs": 25,
        "kd_coefficient": 0.3,
        "tower_a_lr": 1e-4,
        "tower_b_lr": 1e-4,
        "tower_c_lr": 1e-4,
        "fusion_lr": 1e-3,
    }


def _install_bounded_runners(monkeypatch: pytest.MonkeyPatch):
    parameter_indices: dict[bytes, int] = {}
    parameters_by_trial: dict[int, dict[str, Any]] = {}

    def suggest(trial: Any, *, family: str, condition: str | None) -> dict[str, Any]:
        del condition
        index = int(trial.number)
        parameters = (
            _rf_parameters(index)
            if family == "random_forest"
            else _fusion_parameters(index)
            if family == "fusion"
            else {"bounded_candidate_index": index}
        )
        parameter_indices[canonical_json_bytes(parameters)] = index
        parameters_by_trial[index] = dict(parameters)
        return parameters

    def family_runner(
        *, family: str, condition: str | None, parameters: dict[str, Any],
        seed: int, device: str, provider_payload: dict[str, Any], **_: Any,
    ) -> dict[str, Any]:
        seed_value = int(seed)
        del condition, device
        index = parameter_indices[canonical_json_bytes(parameters)]
        validation_year = int(provider_payload["validation_year"])
        result: dict[str, Any] = {
            "configuration_used": dict(parameters),
            "trajectory_complete": True,
            "point_score": float(index + validation_year / 100000.0),
            "selected_epoch": 5,
        }
        if family == "random_forest":
            point = 1.0 + index / 1000.0
            result.update({
                "point_score": point,
                "bootstrap_replicates": (
                    point + np.linspace(-0.05, 0.05, 500)
                ).tolist(),
                "bootstrap_provenance": {
                    "bootstrap_plan_id": f"bounded-plan-{validation_year}",
                    "ordered_universe_hash": f"bounded-universe-{validation_year}",
                    "validation_fold": f"fold-{validation_year}",
                    "condition": "rf",
                    "seed": seed_value,
                    "replicate_count": 500,
                },
            })
        return result

    pairing = {
        "pairing_validation_status": "validated",
        "initial_state_structurally_equal": True,
        "sampler_plan_structurally_equal": True,
        "initial_state_identity": "bounded-initial-state",
        "sampler_plan_identity": "bounded-sampler-plan",
    }

    def paired_runner(
        *, family: str, condition: str | None, parameters: dict[str, Any],
        seed: int, device: str, provider_payload: dict[str, Any], **_: Any,
    ) -> dict[str, Any]:
        del family, condition, seed, device, provider_payload
        index = parameter_indices[canonical_json_bytes(parameters)]
        result: dict[str, Any] = {}
        for name in ("rolling", "rf_distill"):
            point = 1.0 + (
                index if name == "rolling" else 4 - index
            ) / 100.0
            result[name] = {
                "status": "completed",
                "configuration_used": dict(parameters),
                "trajectory_complete": True,
                "training_loss_finite": True,
                "validation_prediction_finite": True,
                "model_state_finite": True,
                "gradient_state_finite": True,
                "real_reconstruction_finite": True,
                "wape": point,
                "flow_weighted_log_mae": point,
                "complexity": float(index + 1),
                "selected_epoch": 5,
                "pairing": {**pairing, "condition": name},
            }
        return result

    monkeypatch.setattr(canonical_hpo, "_suggest", suggest)
    monkeypatch.setattr(canonical_hpo, "repository_family_runner", family_runner)
    monkeypatch.setattr(canonical_hpo, "repository_paired_fusion_runner", paired_runner)
    return parameters_by_trial


def _assert_ordinary_selection(
    config: Any, family: str, parameters_by_trial: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    selection_path = config.output_root / "canonical_hpo" / family / "selection.json"
    payload = json.loads(selection_path.read_text(encoding="utf-8"))
    registry = load_selection_registry(registry_path(config.output_root))
    selected_trial = payload["selected_trial"]

    assert payload["family"] == family
    assert isinstance(selected_trial, int)
    assert payload["selected_parameters"] == parameters_by_trial[selected_trial]
    assert payload["selection"]["trial_number"] == selected_trial
    assert "selected_trial" not in payload["selection"]
    assert payload["completion_status"] == "selected"
    assert registry["selections"][family]["family"] == family
    assert registry["selections"][family]["selected_trial"] == selected_trial
    return payload


@pytest.mark.parametrize("family", ORDINARY_FAMILIES)
def test_canonical_terminal_selection_path_for_every_ordinary_family(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, family: str,
) -> None:
    config = _bounded_config(tmp_path, family)
    parameters_by_trial = _install_bounded_runners(monkeypatch)
    result = run_canonical_hpo(
        config, family=family, provider=SyntheticCutoffProvider(), device=None,
    )

    payload = _assert_ordinary_selection(config, family, parameters_by_trial)
    assert result["selected_trial"] == payload["selected_trial"]
    assert payload["broad_budget"] == 5
    assert payload["top_k"] == 5
    assert payload["confirmation_budget"] == 45
    confirmation_status = json.loads(
        (config.output_root / "canonical_hpo" / family / "confirmation_status.json")
        .read_text(encoding="utf-8")
    )
    assert len(confirmation_status["candidates"]) == 5
    if family == "random_forest":
        assert payload["final_epoch_budget"] is None
        assert payload["selection"]["selection_mode"] == (
            "completed_three_seed_shortlist_best_plus_2se_then_simplicity"
        )
        assert payload["selection"]["best_candidate_id"] == "trial_0"
        assert payload["selection"]["selected_candidate_id"] == "trial_4"
        assert len(payload["selection"]["qualifying_candidate_ids"]) == 5


def test_canonical_fusion_shared_paired_terminal_selection_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Publish both winners from the paired search with their prerequisite settings."""
    from Tuning.neural_presets import FUSION_ARCHITECTURE
    from Tuning.selection_registry import fusion_hpo_training_inputs

    # 1. Run the bounded paired search with recorded prerequisite selections.
    config = _bounded_config(tmp_path, "fusion")
    parameters_by_trial = _install_bounded_runners(monkeypatch)
    write_selection_registry(
        registry_path(config.output_root),
        run_id=config.run_id,
        selections={
            family: selection_record(
                family=family, parameters={"fixture_family": family},
                selected_trial=0, final_epoch_budget=None if family == "random_forest" else 5,
            )
            for family in ("tower_a", "tower_b", "tower_c", "random_forest")
        },
        protocol_metadata={"bounded_test": True},
        completion_status="partial",
    )

    result = run_canonical_hpo(
        config, family="fusion", provider=SyntheticCutoffProvider(), device=None,
    )

    # 2. Compare the condition winners, budgets, and full study protocol.
    fusion_root = canonical_hpo._study_root(config, "fusion", None)
    selection_path = fusion_root / "selection.json"
    payload = json.loads(selection_path.read_text(encoding="utf-8"))
    registry = load_selection_registry(registry_path(config.output_root))
    assert result["shared_study"] is True
    assert payload["family"] == "fusion"
    assert payload["shared_study"] is True
    assert set(payload["conditions"]) == {"rolling", "rf_distill"}
    confirmation_status = json.loads(
        (fusion_root / "confirmation_status.json")
        .read_text(encoding="utf-8")
    )
    assert len(confirmation_status["candidates"]) == 3
    assert set(registry["selections"]) == {
        "tower_a", "tower_b", "tower_c", "random_forest",
        "fusion:rolling", "fusion:rf_distill",
    }
    for condition in ("rolling", "rf_distill"):
        selected = payload["conditions"][condition]
        selected_trial = selected["selected_trial"]
        assert isinstance(selected_trial, int)
        assert selected["selected_parameters"] == parameters_by_trial[selected_trial]
        assert selected["final_epoch_budget"] == 5
        assert registry["selections"][f"fusion:{condition}"]["selected_trial"] == selected_trial
        assert registry["selections"][f"fusion:{condition}"]["hpo_protocol"] == {
            "shared_study": True,
            "fusion_architecture": FUSION_ARCHITECTURE,
            "training_inputs": fusion_hpo_training_inputs(registry["selections"]),
            "joint_broad_objective": "mean(condition_score)",
            "tower_a_gather_impl": "vectorized_v1",
            "torch_determinism_policy": "deterministic_v2",
            "broad_budget": 30,
            "broad_fold_ids": ["fold_2017", "fold_2018"],
            "confirmation_top_k": 3,
            "confirmation_folds": ["fold_2016", "fold_2017", "fold_2018"],
            "confirmation_seeds": [11, 42, 73],
        }
    assert not (config.output_root / "canonical_hpo" / "fusion").exists()
