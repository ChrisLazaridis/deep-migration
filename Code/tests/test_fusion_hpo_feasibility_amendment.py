from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import optuna
import pytest

from Scientific_Protocol.methodology_artifacts import ArtifactError
from Training.providers import SyntheticCutoffProvider
from Tuning import canonical_hpo
from Tuning.canonical_hpo import (
    CANONICAL_TOP_K,
    FUSION_BROAD_BUDGET,
    FUSION_BROAD_FOLD_IDS,
    FUSION_CONFIRMATION_TOP_K,
    FUSION_TOWER_A_GATHER_IMPL,
    FUSION_TORCH_DETERMINISM_POLICY,
    _open_study,
    _persist_sampler_state,
    _study_metadata,
    _study_name,
    _study_root,
    frozen_experiment_config,
    run_canonical_hpo,
    validate_frozen_config,
)
from Tuning.selection_registry import registry_path, selection_record, write_selection_registry


def _fusion_config(root: Path):
    base = frozen_experiment_config()
    budgets = dict(base.hpo_trial_budgets)
    budgets["fusion"] = FUSION_BROAD_BUDGET
    return replace(
        base,
        run_id="fusion_feasibility_amendment",
        data_root=root / "data",
        output_root=root / "output",
        device="cpu",
        hpo_trial_budgets=budgets,
    )


def _install_selected_prerequisites(config: Any) -> None:
    write_selection_registry(
        registry_path(config.output_root),
        run_id=config.run_id,
        selections={
            family: selection_record(
                family=family,
                parameters={"selected": family},
                selected_trial=0,
                final_epoch_budget=None if family == "random_forest" else 5,
            )
            for family in ("tower_a", "tower_b", "tower_c", "random_forest")
        },
        completion_status="partial",
    )


def _paired_result(parameters: dict[str, Any]) -> dict[str, Any]:
    trial_number = int(parameters["candidate"])
    pairing = {
        "pairing_validation_status": "validated",
        "initial_state_structurally_equal": True,
        "sampler_plan_structurally_equal": True,
        "initial_state_identity": f"state-{trial_number}",
        "sampler_plan_identity": f"plan-{trial_number}",
    }
    return {
        condition: {
            "status": "completed",
            "configuration_used": dict(parameters),
            "trajectory_complete": True,
            "training_loss_finite": True,
            "validation_prediction_finite": True,
            "model_state_finite": True,
            "gradient_state_finite": True,
            "real_reconstruction_finite": True,
            "wape": 0.1 + trial_number / 1000.0,
            "flow_weighted_log_mae": 0.2 + trial_number / 1000.0,
            "complexity": 1.0,
            "selected_epoch": 5,
            "pairing": {**pairing, "condition": condition},
        }
        for condition in ("rolling", "rf_distill")
    }


def test_fusion_amendment_uses_two_broad_folds_and_three_confirmed_candidates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _fusion_config(tmp_path)
    _install_selected_prerequisites(config)
    calls: list[tuple[str, int, int]] = []

    def suggest(trial: Any, *, family: str, condition: str | None) -> dict[str, Any]:
        assert family == "fusion"
        assert condition == "rolling"
        return {"candidate": int(trial.number)}

    def paired_runner(**kwargs: Any) -> dict[str, Any]:
        payload = kwargs["provider_payload"]
        calls.append((
            str(kwargs["hpo_phase"]),
            int(kwargs["seed"]),
            int(payload["validation_year"]),
        ))
        return _paired_result(dict(kwargs["parameters"]))

    monkeypatch.setattr(canonical_hpo, "_suggest", suggest)
    monkeypatch.setattr(canonical_hpo, "repository_paired_fusion_runner", paired_runner)
    provider = SyntheticCutoffProvider()
    result = run_canonical_hpo(config, family="fusion", provider=provider)

    broad_calls = [item for item in calls if item[0] == "broad"]
    confirmation_calls = [item for item in calls if item[0] == "confirmation"]
    assert len(broad_calls) == 30 * 2
    assert len(confirmation_calls) == 3 * 3 * 3
    assert {year for _, _, year in broad_calls} == {2017, 2018}
    assert {seed for _, seed, _ in broad_calls} == {42}
    assert {year for _, _, year in confirmation_calls} == {2016, 2017, 2018}
    assert {seed for _, seed, _ in confirmation_calls} == {11, 42, 73}
    assert len(broad_calls) * 2 == 120
    assert len(confirmation_calls) * 2 == 54
    assert len(broad_calls) * 2 + len(confirmation_calls) * 2 == 174
    assert result["shared_study"] is True

    broad_provider_calls = [call for call in provider.calls if call["phase"] == "broad"]
    confirmation_provider_calls = [call for call in provider.calls if call["phase"] == "confirmation"]
    assert {call["validation_year"] for call in broad_provider_calls} == {2017, 2018}
    assert {call["validation_year"] for call in confirmation_provider_calls} == {2016, 2017, 2018}

    selection = result["conditions"]
    assert {value["selected_trial"] for value in selection.values()} <= {0, 1, 2}
    study = _open_study(config, family="fusion", condition=None)
    assert len(study.trials) == 30
    assert study.user_attrs["broad_budget"] == 30
    assert study.user_attrs["fusion_broad_fold_ids"] == ["fold_2017", "fold_2018"]
    assert study.user_attrs["fusion_confirmation_top_k"] == 3
    assert study.user_attrs["fusion_confirmation_fold_ids"] == [
        "fold_2016", "fold_2017", "fold_2018",
    ]
    assert study.user_attrs["fusion_confirmation_seeds"] == [11, 42, 73]
    assert study.user_attrs["tower_a_gather_impl"] == FUSION_TOWER_A_GATHER_IMPL
    assert study.user_attrs["torch_determinism_policy"] == FUSION_TORCH_DETERMINISM_POLICY
    assert CANONICAL_TOP_K == 5
    assert tuple(fold.fold_id for fold in config.hpo_folds) == (
        "fold_2016", "fold_2017", "fold_2018",
    )


@pytest.mark.parametrize(
    "changed",
    (
        {"fusion_broad_fold_ids": ("fold_2016", "fold_2018")},
        {"fusion_confirmation_top_k": 5},
        {"hpo_trial_budgets": {"fusion": 31}},
    ),
)
def test_fusion_study_metadata_rejects_future_protocol_drift(
    tmp_path: Path, changed: dict[str, Any],
) -> None:
    config = _fusion_config(tmp_path)
    _open_study(config, family="fusion", condition=None)
    if "hpo_trial_budgets" in changed:
        budgets = dict(config.hpo_trial_budgets)
        budgets.update(changed["hpo_trial_budgets"])
        changed = {"hpo_trial_budgets": budgets}
    with pytest.raises(ArtifactError, match="metadata is incompatible"):
        _open_study(replace(config, **changed), family="fusion", condition=None)


def test_fusion_protocol_validation_is_exact_and_ordinary_top_k_is_unchanged(tmp_path: Path) -> None:
    config = _fusion_config(tmp_path)
    validate_frozen_config(config, family="fusion")
    with pytest.raises(ArtifactError, match="broad folds"):
        validate_frozen_config(
            replace(config, fusion_broad_fold_ids=("fold_2016", "fold_2018")),
            family="fusion",
        )
    with pytest.raises(ArtifactError, match="top-k"):
        validate_frozen_config(
            replace(config, fusion_confirmation_top_k=5), family="fusion",
        )
    assert FUSION_BROAD_FOLD_IDS == ("fold_2017", "fold_2018")
    assert FUSION_CONFIRMATION_TOP_K == 3
    assert CANONICAL_TOP_K == 5


def test_deterministic_vectorized_fusion_study_starts_fresh_without_touching_prior_study(
    tmp_path: Path,
) -> None:
    """Keep the old study and initialize a separate architecture-specific study."""
    from Tuning.neural_presets import FUSION_ARCHITECTURE

    # 1. Seed an earlier study where the architecture was implicit.
    config = _fusion_config(tmp_path)
    legacy_root = (
        config.output_root
        / "canonical_hpo"
        / "fusion_tower_a_gather_vectorized_v1"
    )
    legacy_root.mkdir(parents=True)
    legacy = optuna.create_study(
        study_name=f"{config.run_id}_canonical_fusion_tower_a_gather_vectorized_v1",
        direction="minimize",
        storage=f"sqlite:///{legacy_root / 'optuna.sqlite3'}",
    )
    legacy_trial = legacy.ask()
    legacy.tell(legacy_trial, 1.0)

    # 2. Compare the new study identity and verify that the old trial survives.
    study = _open_study(config, family="fusion", condition=None)
    root = _study_root(config, "fusion", None)
    assert root.name == (
        f"fusion_{FUSION_ARCHITECTURE}_tower_a_gather_vectorized_v1_"
        "torch_determinism_deterministic_v2"
    )
    assert study.study_name == _study_name(config, "fusion", None)
    assert study.user_attrs["tower_a_gather_impl"] == FUSION_TOWER_A_GATHER_IMPL
    assert study.user_attrs["torch_determinism_policy"] == FUSION_TORCH_DETERMINISM_POLICY
    trial = study.ask()
    assert trial.number == 0
    _persist_sampler_state(
        study=study,
        root=root,
        config=config,
        family="fusion",
        condition=None,
        next_trial_number=1,
    )
    study.tell(trial, 1.0)
    resumed = _open_study(config, family="fusion", condition=None)
    assert len(resumed.trials) == 1
    assert len(legacy.trials) == 1
    assert legacy.trials[0].number == 0


def test_warning_producing_deterministic_v1_study_is_not_resumed(
    tmp_path: Path,
) -> None:
    config = _fusion_config(tmp_path)
    legacy_root = (
        config.output_root
        / "canonical_hpo"
        / "fusion_tower_a_gather_vectorized_v1_torch_determinism_deterministic_v1"
    )
    legacy_root.mkdir(parents=True)
    legacy = optuna.create_study(
        study_name=(
            f"{config.run_id}_canonical_fusion_tower_a_gather_vectorized_v1_"
            "torch_determinism_deterministic_v1"
        ),
        direction="minimize",
        storage=f"sqlite:///{legacy_root / 'optuna.sqlite3'}",
    )
    trial = legacy.ask()
    legacy.tell(trial, 1.0)

    fresh = _open_study(config, family="fusion", condition=None)

    assert fresh.study_name.endswith("torch_determinism_deterministic_v2")
    assert len(fresh.trials) == 0
    assert len(legacy.trials) == 1


def test_fusion_study_without_gather_identity_fails_closed(tmp_path: Path) -> None:
    config = _fusion_config(tmp_path)
    root = _study_root(config, "fusion", None)
    root.mkdir(parents=True)
    study = optuna.create_study(
        study_name=_study_name(config, "fusion", None),
        direction="minimize",
        storage=f"sqlite:///{root / 'optuna.sqlite3'}",
    )

    with pytest.raises(ArtifactError, match="lacks gather/determinism"):
        _open_study(config, family="fusion", condition=None)
    assert study.user_attrs == {}


def test_fusion_study_rejects_scalar_gather_identity_without_mutation(
    tmp_path: Path,
) -> None:
    config = _fusion_config(tmp_path)
    root = _study_root(config, "fusion", None)
    root.mkdir(parents=True)
    study = optuna.create_study(
        study_name=_study_name(config, "fusion", None),
        direction="minimize",
        storage=f"sqlite:///{root / 'optuna.sqlite3'}",
    )
    expected = _study_metadata(config, family="fusion", condition=None)
    for key, value in expected.items():
        study.set_user_attr(
            key,
            "scalar_v1" if key == "tower_a_gather_impl" else value,
        )
    attrs_before = dict(study.user_attrs)

    with pytest.raises(ArtifactError, match="metadata is incompatible"):
        _open_study(config, family="fusion", condition=None)
    assert study.user_attrs == attrs_before


@pytest.mark.parametrize(
    ("field", "invalid"),
    (
        ("tower_a_gather_impl", "scalar_v1"),
        ("torch_determinism_policy", "nondeterministic_v0"),
    ),
)
def test_fusion_resume_rejects_implementation_identity_mismatch(
    tmp_path: Path,
    field: str,
    invalid: str,
) -> None:
    config = _fusion_config(tmp_path)
    study = _open_study(config, family="fusion", condition=None)
    root = _study_root(config, "fusion", None)
    trial = study.ask()
    _persist_sampler_state(
        study=study,
        root=root,
        config=config,
        family="fusion",
        condition=None,
        next_trial_number=1,
    )
    study.tell(trial, 1.0)
    metadata_path = root / "sampler_state.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata[field] = invalid
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(ArtifactError, match="sampler state is incompatible"):
        _open_study(config, family="fusion", condition=None)
