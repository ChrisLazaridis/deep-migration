from __future__ import annotations

import json
from dataclasses import replace

import optuna
import pytest

from Scientific_Protocol.methodology_artifacts import ArtifactError
from Tuning.canonical_hpo import (
    _open_study,
    _persist_sampler_state,
    _restore_sampler_state,
    _validate_existing_broad_study,
    frozen_experiment_config,
)


def _config(root, budget: int):
    base = frozen_experiment_config()
    budgets = dict(base.hpo_trial_budgets)
    budgets["random_forest"] = int(budget)
    return replace(base, output_root=root, device="cpu", hpo_trial_budgets=budgets)


def _prepare(config):
    study = _open_study(config, family="random_forest", condition=None)
    budget = int(config.hpo_trial_budgets["random_forest"])
    _validate_existing_broad_study(study, budget)
    _restore_sampler_state(
        study=study,
        root=config.output_root / "canonical_hpo" / "random_forest",
        config=config,
        family="random_forest",
        condition=None,
    )
    return study


def _sample(study, config, count: int) -> None:
    root = config.output_root / "canonical_hpo" / "random_forest"
    for _ in range(count):
        trial = study.ask()
        parameters = {
            "x": trial.suggest_float("x", -1.0, 1.0),
            "width": trial.suggest_int("width", 1, 16),
        }
        trial.set_user_attr("canonical_parameters", parameters)
        _persist_sampler_state(
            study=study,
            root=root,
            config=config,
            family="random_forest",
            condition=None,
            next_trial_number=int(trial.number) + 1,
        )
        study.tell(trial, float(parameters["x"] ** 2 + parameters["width"] / 100.0))


def _inventory(config):
    study = _open_study(config, family="random_forest", condition=None)
    return [
        (int(trial.number), dict(trial.params), trial.state.name)
        for trial in study.trials
    ]


@pytest.mark.parametrize("total, split", [(30, 15), (10, 5)])
def test_tpe_candidate_stream_is_identical_after_sqlite_restart(tmp_path, total, split):
    uninterrupted = _config(tmp_path / "uninterrupted", total)
    uninterrupted_study = _prepare(uninterrupted)
    _sample(uninterrupted_study, uninterrupted, total)

    interrupted = _config(tmp_path / "interrupted", total)
    interrupted_study = _prepare(interrupted)
    _sample(interrupted_study, interrupted, split)
    del interrupted_study
    resumed_study = _prepare(interrupted)
    _sample(resumed_study, interrupted, total - split)

    assert _inventory(uninterrupted) == _inventory(interrupted)
    state = json.loads(
        (
            interrupted.output_root
            / "canonical_hpo"
            / "random_forest"
            / "sampler_state.json"
        ).read_text(encoding="utf-8")
    )
    assert state["next_trial_number"] == total
    assert state["study_name"] == interrupted.run_id + "_canonical_random_forest"


@pytest.mark.parametrize("bad_state", ["RUNNING", "WAITING", "FAIL"])
def test_invalid_existing_trial_state_fails_before_runner_invocation(tmp_path, bad_state):
    config = _config(tmp_path / bad_state.lower(), 3)
    study = _open_study(config, family="random_forest", condition=None)
    if bad_state == "RUNNING":
        study.ask()
    elif bad_state == "WAITING":
        study.enqueue_trial({"x": 0.0, "width": 1})
    else:
        trial = study.ask()
        study.tell(trial, state=optuna.trial.TrialState.FAIL)

    calls = 0

    def runner():
        nonlocal calls
        calls += 1

    with pytest.raises(ArtifactError):
        _validate_existing_broad_study(study, 3)
    assert calls == 0


def test_pruned_and_scientifically_infeasible_fail_are_valid_attempts(tmp_path):
    config = _config(tmp_path / "allowed", 3)
    study = _open_study(config, family="random_forest", condition=None)
    pruned = study.ask()
    study.tell(pruned, state=optuna.trial.TrialState.PRUNED)
    infeasible = study.ask()
    infeasible.set_user_attr("infeasible", True)
    infeasible.set_user_attr("infeasibility_reason", "test-only infeasible candidate")
    study.tell(infeasible, state=optuna.trial.TrialState.FAIL)

    assert _validate_existing_broad_study(study, 3) == 2


def test_completed_study_without_sampler_state_fails_closed(tmp_path):
    config = _config(tmp_path / "missing", 3)
    study = _open_study(config, family="random_forest", condition=None)
    trial = study.ask()
    trial.suggest_float("x", -1.0, 1.0)
    study.tell(trial, 0.0)

    with pytest.raises(ArtifactError, match="no compatible persisted sampler state"):
        _restore_sampler_state(
            study=study,
            root=config.output_root / "canonical_hpo" / "random_forest",
            config=config,
            family="random_forest",
            condition=None,
        )
