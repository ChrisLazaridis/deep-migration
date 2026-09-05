"""Common deterministic broad/shortlist study helpers."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping

from Scientific_Protocol.artifacts import ArtifactError, sha256_json
from Scientific_Protocol.constants import (
    BROAD_MODEL_SEED, LOCKED_SEARCH_SPACES, MODEL_INTERFACE_VERSION, PROTOCOL_ID,
    SAMPLER_SEED, SHORTLIST_SEEDS, TUNER_CONTRACTS, assert_plan1_seed,
)
from Tuning.stability import InfeasibleTrialError


@dataclass(frozen=True)
class StudyRun:
    study_key: str
    protocol_run_id: str
    objective_direction: str = "minimize"

    @property
    def contract(self):
        if self.study_key not in TUNER_CONTRACTS:
            raise KeyError(self.study_key)
        return TUNER_CONTRACTS[self.study_key]


def create_optuna_study(run: StudyRun, *, storage: str | None = None, optuna_module: Any | None = None) -> Any:
    try:
        optuna = optuna_module or __import__("optuna")
    except ImportError as exc:
        raise ArtifactError("Optuna is required only when a bounded HPO study is explicitly launched.") from exc
    sampler = optuna.samplers.TPESampler(seed=SAMPLER_SEED)
    # NopPruner is intentional: the protocol only admits complete trajectories
    # and does not allow unspecified pruning to alter the shortlist population.
    study = optuna.create_study(
        study_name=f"{run.protocol_run_id}_{run.study_key}", direction=run.objective_direction,
        storage=storage, sampler=sampler, pruner=optuna.pruners.NopPruner(), load_if_exists=False,
    )
    for key, value in study_compatibility(run).items():
        study.set_user_attr(key, value)
    return study


def create_or_resume_optuna_study(
    run: StudyRun,
    *,
    storage: str,
    fold_hashes: Mapping[str, str] | None = None,
    source_hashes: Mapping[str, str] | None = None,
    data_hashes: Mapping[str, str] | None = None,
    optuna_module: Any | None = None,
) -> Any:
    """Create or safely resume the exact named protocol study."""
    try:
        optuna = optuna_module or __import__("optuna")
    except ImportError as exc:
        raise ArtifactError("Optuna is required for a Plan-1 study.") from exc
    sampler = optuna.samplers.TPESampler(seed=SAMPLER_SEED)
    study = optuna.create_study(
        study_name=f"{run.protocol_run_id}_{run.study_key}", direction=run.objective_direction,
        storage=storage, sampler=sampler, pruner=optuna.pruners.NopPruner(), load_if_exists=True,
    )
    expected = study_compatibility(
        run,
        fold_hashes=fold_hashes,
        source_hashes=source_hashes,
        data_hashes=data_hashes,
    )
    attrs = study.user_attrs
    if attrs:
        incompatible = {
            key: (attrs.get(key), value)
            for key, value in expected.items()
            if attrs.get(key) != value
        }
        if incompatible:
            raise ArtifactError(
                f"Existing Optuna study metadata is incompatible with the locked protocol: {incompatible}"
            )
    for key, value in expected.items():
        study.set_user_attr(key, value)
    return study


def run_broad_trials(run: StudyRun, objective: Callable[[Any, int], float], *, study: Any) -> Any:
    contract = run.contract
    def wrapped(trial: Any) -> float:
        try:
            value = objective(trial, BROAD_MODEL_SEED)
        except InfeasibleTrialError as exc:
            trial.set_user_attr("infeasible", True)
            trial.set_user_attr("infeasibility_reason", exc.reason)
            trial.set_user_attr("infeasibility_diagnostics", dict(exc.diagnostics))
            raise
        assert_plan1_seed(BROAD_MODEL_SEED)
        return float(value)
    trials = list(study.trials)
    states = [
        getattr(trial.state, "name", str(trial.state).split(".")[-1]).upper()
        for trial in trials
    ]
    stale_states = {state for state in states if state in {"RUNNING", "WAITING"}}
    if stale_states:
        raise ArtifactError(
            "Optuna study has stale active trials; locked broad-trial budget cannot be resumed: "
            f"{sorted(stale_states)}."
        )
    consumed_states = {"COMPLETE", "COMPLETED", "PRUNED"}
    known_states = consumed_states | {"FAIL"}
    unknown_states = set(states) - known_states
    if unknown_states:
        raise ArtifactError(
            "Optuna study has unknown trial states; locked broad-trial budget cannot be resumed: "
            f"{sorted(unknown_states)}."
        )
    consumed = sum(state in consumed_states for state in states)
    for trial, state in zip(trials, states):
        if state != "FAIL":
            continue
        attrs = getattr(trial, "user_attrs", {})
        reason = attrs.get("infeasibility_reason") if isinstance(attrs, Mapping) else None
        if attrs.get("infeasible") is not True or not isinstance(reason, str) or not reason.strip():
            trial_number = getattr(trial, "number", "unknown")
            raise ArtifactError(
                "Optuna study contains an unexpected failed trial that cannot automatically be "
                f"counted as a scientific HPO attempt: trial {trial_number}."
            )
        consumed += 1
    remaining = int(contract.broad_trials) - int(consumed)
    if remaining < 0:
        raise ArtifactError("Optuna study already exceeds the locked broad-trial budget.")
    if remaining:
        # Check stale states before adding intentional Minakawa anchor queues.
        # Enqueued anchors are inside the same locked attempt budget.
        _enqueue_minakawa_anchors_once(study, run)
        study.optimize(wrapped, n_trials=remaining, catch=(InfeasibleTrialError,))
    return study


def search_space_fingerprint(study_key: str) -> str:
    if study_key == "fusion":
        space = LOCKED_SEARCH_SPACES["fusion"]
    elif study_key.startswith("minakawa_"):
        variant = study_key.removeprefix("minakawa_")
        space = {
            **LOCKED_SEARCH_SPACES["minakawa_common"],
            **LOCKED_SEARCH_SPACES[f"minakawa_{variant}"],
        }
    else:
        space = LOCKED_SEARCH_SPACES[study_key]
    return sha256_json(dict(space))


def study_compatibility(
    run: StudyRun,
    *,
    fold_hashes: Mapping[str, str] | None = None,
    source_hashes: Mapping[str, str] | None = None,
    data_hashes: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    return {
        "protocol_id": PROTOCOL_ID,
        "study_key": run.study_key,
        "sampler_seed": SAMPLER_SEED,
        "objective_direction": run.objective_direction,
        "search_space_fingerprint": search_space_fingerprint(run.study_key),
        "fold_hashes": sha256_json(dict(sorted((fold_hashes or {}).items()))),
        "source_hashes": sha256_json(dict(sorted((source_hashes or {}).items()))),
        "data_hashes": sha256_json(dict(sorted((data_hashes or {}).items()))),
        "model_interface_version": MODEL_INTERFACE_VERSION,
    }


def _minakawa_anchor_config(study_key: str, encoder_layers: int) -> dict[str, Any]:
    variant = study_key.removeprefix("minakawa_")
    common = {
        "encoder_layers": int(encoder_layers),
        "learning_rate": 0.01,
        "weight_decay": 1e-8,
        "dropout": 0.0,
        "feature_lag": 1,
        "mlp_depth": 3,
        "encoder_activation": "relu",
    }
    variant_fields = {
        "ggae_gravity": {"embedding_dim": 1},
        "mlp_paper": {"embedding_dim": 4, "hidden_width": 32},
        "mlp_rich": {"embedding_dim": 16, "hidden_width": 64},
    }
    return {**common, **variant_fields[variant]}


def _enqueue_minakawa_anchors_once(study: Any, run: StudyRun) -> None:
    if not run.study_key.startswith("minakawa_"):
        return
    anchors = []
    existing = {
        int(trial.user_attrs["anchor_index"]): dict(
            trial.params
            or getattr(trial, "system_attrs", {}).get("fixed_params", {})
        )
        for trial in study.trials
        if getattr(trial, "user_attrs", {}).get("is_minakawa_anchor")
    }
    for anchor_index, layers in enumerate((1, 2)):
        config = _minakawa_anchor_config(run.study_key, layers)
        if anchor_index in existing:
            if existing[anchor_index] != config:
                raise ArtifactError("Existing Minakawa anchor differs from locked configuration.")
        else:
            study.enqueue_trial(
                config,
                user_attrs={
                    "is_minakawa_anchor": True,
                    "anchor_index": anchor_index,
                    "variant": run.study_key.removeprefix("minakawa_"),
                    "counts_inside_locked_budget": True,
                },
            )
        anchors.append(config)
    study.set_user_attr("minakawa_anchor_configurations", anchors)
    study.set_user_attr("minakawa_anchors_enqueued", True)


def run_shortlist_trials(configurations: Iterable[Mapping[str, Any]], objective: Callable[[Mapping[str, Any], int, str], Any]) -> list[Any]:
    results = []
    for configuration in configurations:
        for seed in SHORTLIST_SEEDS:
            assert_plan1_seed(seed)
            for fold_id in ("fold_2016", "fold_2017", "fold_2018"):
                results.append(objective(configuration, seed, fold_id))
    return results
