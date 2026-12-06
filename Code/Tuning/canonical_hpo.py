"""Provider-only canonical HPO execution.

Providers own data access; repository runners own fitting and trajectories;
the Scientific Protocol owns the frozen candidate-selection rules.
"""
from __future__ import annotations

import math
import pickle
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from Scientific_Protocol.methodology_artifacts import (
    ArtifactError,
    CandidateInfeasible,
    atomic_write_json,
    read_json_object,
)
from Scientific_Protocol.artifacts import (
    atomic_write_bytes,
    canonical_json_bytes,
    sha256_bytes,
    sha256_json,
)
from Scientific_Protocol.constants import SAMPLER_SEED
from Training.methodology_device import resolve_device
from Training.providers import CutoffFeatureProvider, validate_provider_payload
from Tuning.families import SURGE_C_VALUES, validate_hpo_family
from Tuning.fusion import (
    score_fusion_candidate,
    select_fusion_candidate,
    suggest_fusion_parameters,
    validate_fusion_parameters,
)
from Tuning.runners import (
    repository_family_runner, repository_fusion_runner,
    repository_paired_fusion_runner, SharedTowerInitializationInfeasible,
    FusionHPOPreparationCache,
)
from Tuning.search_spaces import suggest_minakawa_parameters, suggest_parameters
from configs.methodology import ExperimentConfig, HPOFold, load_experiment_config
from Scientific_Protocol.selection import select_rf_shortlist
from Tuning.neural_presets import FUSION_ARCHITECTURE
from Tuning.selection_registry import (
    fusion_hpo_training_inputs, registry_path, selection_record, write_selection_registry,
)


CANONICAL_FOLDS = (
    HPOFold("fold_2016", 2015, 2016),
    HPOFold("fold_2017", 2016, 2017),
    HPOFold("fold_2018", 2017, 2018),
)
CANONICAL_BROAD_SEED = 42
CANONICAL_CONFIRMATION_SEEDS = (11, 42, 73)
CANONICAL_TOP_K = 5
FUSION_BROAD_FOLD_IDS = ("fold_2017", "fold_2018")
FUSION_CONFIRMATION_TOP_K = 3
FUSION_BROAD_BUDGET = 30
FUSION_TOWER_A_GATHER_IMPL = "vectorized_v1"
FUSION_TORCH_DETERMINISM_POLICY = "deterministic_v2"
_PHASES = ("broad", "confirmation")
_FUSION_CONDITIONS = ("rolling", "rf_distill")
_SAMPLER_STATE_SCHEMA = "canonical_tpe_sampler_state_v1"


def _resolve_config_path(path: Path) -> Path:
    value = Path(path).expanduser()
    if value.is_absolute():
        return value.resolve()
    candidates = (
        Path.cwd() / value,
        value,
        Path(__file__).resolve().parents[1] / value,
        Path(__file__).resolve().parents[2] / value,
        Path(__file__).resolve().parents[3] / value,
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise ArtifactError(f"Experiment config does not exist: {path}")


def _resolve_config_root(config_path: Path, configured: Path, *, must_exist: bool) -> Path:
    if configured.is_absolute():
        return configured.resolve()
    candidates = (
        config_path.parent / configured,
        config_path.parent.parent / configured,
        config_path.parent.parent.parent / configured,
        Path.cwd() / configured,
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    if must_exist:
        raise ArtifactError(f"Configured root does not exist: {configured}")
    return (config_path.parent.parent.parent / configured).resolve()


def configured_experiment_config(path: Path | str) -> ExperimentConfig:
    """Load one caller-selected config and resolve its roots without server paths."""
    config_path = _resolve_config_path(Path(path))
    config = load_experiment_config(config_path)
    return replace(
        config,
        data_root=_resolve_config_root(config_path, config.data_root, must_exist=True),
        output_root=_resolve_config_root(config_path, config.output_root, must_exist=False),
    )


def frozen_experiment_config(path: Path | str | None = None) -> ExperimentConfig:
    """Load checked-in OECD config only when no explicit path is supplied."""
    code_root = Path(__file__).resolve().parents[1]
    return configured_experiment_config(
        path or (code_root / "configs" / "oecd_methodology.json")
    )


def validate_frozen_config(config: ExperimentConfig, *, family: str) -> None:
    """Reject configuration drift before a provider or optimizer is touched."""
    config.validate()
    family = validate_hpo_family(family)
    if tuple(config.hpo_folds) != CANONICAL_FOLDS:
        raise ArtifactError("Canonical HPO requires the frozen 2015/16/17 cutoff folds.")
    if int(config.broad_seed) != CANONICAL_BROAD_SEED:
        raise ArtifactError("Canonical HPO requires broad seed 42.")
    if int(config.sampler_seed) != SAMPLER_SEED:
        raise ArtifactError(f"Canonical HPO requires sampler seed {SAMPLER_SEED}.")
    if tuple(config.confirmation_seeds) != CANONICAL_CONFIRMATION_SEEDS:
        raise ArtifactError("Canonical HPO requires confirmation seeds (11, 42, 73).")
    if family not in config.hpo_trial_budgets:
        raise ArtifactError(f"Frozen ExperimentConfig has no HPO budget for {family}.")
    if family == "fusion":
        if tuple(config.fusion_broad_fold_ids) != FUSION_BROAD_FOLD_IDS:
            raise ArtifactError(
                "Fusion broad folds must be exactly fold_2017 and fold_2018."
            )
        if int(config.fusion_confirmation_top_k) != FUSION_CONFIRMATION_TOP_K:
            raise ArtifactError("Fusion confirmation top-k must be exactly three.")
        if int(config.hpo_trial_budgets[family]) != FUSION_BROAD_BUDGET:
            raise ArtifactError("Fusion broad budget must be exactly 30.")
    elif int(config.hpo_trial_budgets[family]) < CANONICAL_TOP_K:
        raise ArtifactError("Canonical HPO budget must leave at least five broad candidates.")
    enabled = set(config.enabled_model_families)
    if family in {"tower_a", "tower_b", "tower_c", "fusion"}:
        allowed = bool({"tower_fusion", "fusion"} & enabled)
    else:
        allowed = family in enabled
    if not allowed:
        raise ArtifactError(f"Frozen ExperimentConfig does not enable {family}.")


def _fusion_broad_folds(config: ExperimentConfig) -> tuple[HPOFold, ...]:
    folds = {fold.fold_id: fold for fold in config.hpo_folds}
    try:
        return tuple(folds[fold_id] for fold_id in config.fusion_broad_fold_ids)
    except KeyError as exc:
        raise ArtifactError("Fusion broad fold is absent from the global HPO folds.") from exc


def validate_provider_payloads(
    config: ExperimentConfig,
    *,
    family: str,
    provider: CutoffFeatureProvider,
) -> dict[str, dict[str, Mapping[str, Any]]]:
    """Validate one sealed data-only payload for every phase and frozen fold."""
    validate_frozen_config(config, family=family)
    payloads: dict[str, dict[str, Mapping[str, Any]]] = {}
    for phase in _PHASES:
        phase_payloads: dict[str, Mapping[str, Any]] = {}
        folds = (
            _fusion_broad_folds(config)
            if family == "fusion" and phase == "broad"
            else config.hpo_folds
        )
        for fold in folds:
            phase_payloads[fold.fold_id] = validate_provider_payload(
                provider,
                family=family,
                train_cutoff_year=fold.train_end_year,
                validation_year=fold.validation_year,
                phase=phase,
            )
        payloads[phase] = phase_payloads
    return payloads


def validation_summary(
    config: ExperimentConfig,
    *,
    family: str,
    device: Mapping[str, Any],
) -> dict[str, Any]:
    """Describe the selected family protocol for a validation or dry run.

    Args:
        config: Frozen experiment configuration.
        family: HPO family key.
        device: Resolved device metadata.

    Returns:
        JSON-compatible protocol metadata without fitting a model.
    """
    if family == "surge_logistic":
        return {
            "schema_version": "canonical_hpo_v1",
            "family": family,
            "folds": [asdict(fold) for fold in config.hpo_folds],
            "phases": ["expanding_development_folds"],
            "candidates": list(SURGE_C_VALUES),
            "selection_metric": "mean_observed_lag_surge_f1",
            "probability_threshold": 0.5,
            "class_weight": "balanced",
            "tie_break": "smallest_C",
            "device": dict(device),
        }
    summary = {
        "schema_version": "canonical_hpo_v1",
        "family": family,
        "folds": [asdict(fold) for fold in config.hpo_folds],
        "phases": list(_PHASES),
        "broad_seed": config.broad_seed,
        "sampler_seed": config.sampler_seed,
        "confirmation_seeds": list(config.confirmation_seeds),
        "top_k": (
            FUSION_CONFIRMATION_TOP_K if family == "fusion" else CANONICAL_TOP_K
        ),
        "broad_budget": int(config.hpo_trial_budgets[family]),
        "device": dict(device),
    }
    if family == "fusion":
        summary.update({
            "fusion_broad_fold_ids": list(config.fusion_broad_fold_ids),
            "fusion_confirmation_folds": [
                fold.fold_id for fold in config.hpo_folds
            ],
            "fusion_confirmation_top_k": int(config.fusion_confirmation_top_k),
            "tower_a_gather_impl": FUSION_TOWER_A_GATHER_IMPL,
            "torch_determinism_policy": FUSION_TORCH_DETERMINISM_POLICY,
        })
    return summary


def _study_suffix(family: str, condition: str | None) -> str:
    """Return a study name suffix for a family and optional Fusion condition."""
    suffix = family if condition is None else f"{family}_{condition}"
    if family == "fusion":
        suffix = f"{suffix}_{FUSION_ARCHITECTURE}_tower_a_gather_{FUSION_TOWER_A_GATHER_IMPL}"
        suffix = f"{suffix}_torch_determinism_{FUSION_TORCH_DETERMINISM_POLICY}"
    return suffix


def _study_name(config: ExperimentConfig, family: str, condition: str | None) -> str:
    suffix = _study_suffix(family, condition)
    return f"{config.run_id}_canonical_{suffix}"


def _study_root(config: ExperimentConfig, family: str, condition: str | None) -> Path:
    suffix = _study_suffix(family, condition)
    return config.output_root / "canonical_hpo" / suffix


def _study_metadata(
    config: ExperimentConfig, *, family: str, condition: str | None,
) -> dict[str, Any]:
    metadata = {
        "schema_version": "canonical_hpo_v1",
        "family": family,
        "condition": condition,
        "run_id": config.run_id,
        "sampler_seed": int(config.sampler_seed),
        "broad_seed": int(config.broad_seed),
        "confirmation_seeds": list(config.confirmation_seeds),
        "folds": [asdict(fold) for fold in config.hpo_folds],
        "broad_budget": int(config.hpo_trial_budgets[family]),
    }
    if family == "fusion":
        metadata.update({
            "fusion_broad_fold_ids": list(config.fusion_broad_fold_ids),
            "fusion_confirmation_top_k": int(config.fusion_confirmation_top_k),
            "fusion_confirmation_fold_ids": [
                fold.fold_id for fold in config.hpo_folds
            ],
            "fusion_confirmation_seeds": list(config.confirmation_seeds),
            "tower_a_gather_impl": FUSION_TOWER_A_GATHER_IMPL,
            "torch_determinism_policy": FUSION_TORCH_DETERMINISM_POLICY,
        })
    return metadata


def _sampler_class_name(sampler: Any) -> str:
    cls = type(sampler)
    return f"{cls.__module__}.{cls.__qualname__}"


def _sampler_state_paths(root: Path) -> tuple[Path, Path]:
    return root / "sampler_state.pkl", root / "sampler_state.json"


def _sampler_state_metadata(
    config: ExperimentConfig,
    *,
    family: str,
    condition: str | None,
    sampler: Any,
    next_trial_number: int,
    sampler_pickle_sha256: str | None = None,
) -> dict[str, Any]:
    import optuna

    metadata: dict[str, Any] = {
        "schema_version": _SAMPLER_STATE_SCHEMA,
        "study_name": _study_name(config, family, condition),
        "family": family,
        "condition": condition,
        "sampler_class": _sampler_class_name(sampler),
        "sampler_seed": int(config.sampler_seed),
        "next_trial_number": int(next_trial_number),
        "optuna_version": str(optuna.__version__),
    }
    if sampler_pickle_sha256 is not None:
        metadata["sampler_pickle_sha256"] = sampler_pickle_sha256
    if family == "fusion":
        metadata["tower_a_gather_impl"] = FUSION_TOWER_A_GATHER_IMPL
        metadata["torch_determinism_policy"] = FUSION_TORCH_DETERMINISM_POLICY
    return metadata


def _load_persisted_sampler(
    root: Path,
    *,
    config: ExperimentConfig,
    family: str,
    condition: str | None,
    fallback_sampler: Any,
) -> tuple[Any, dict[str, Any]] | None:
    pickle_path, metadata_path = _sampler_state_paths(root)
    pickle_exists = pickle_path.is_file()
    metadata_exists = metadata_path.is_file()
    if not pickle_exists and not metadata_exists:
        return None
    if pickle_exists != metadata_exists:
        raise ArtifactError(
            "Canonical HPO sampler state is incomplete; both sampler_state.pkl "
            "and sampler_state.json are required."
        )
    metadata = read_json_object(metadata_path, label="canonical HPO sampler state")
    expected = _sampler_state_metadata(
        config,
        family=family,
        condition=condition,
        sampler=fallback_sampler,
        next_trial_number=0,
    )
    required_keys = (
        "schema_version",
        "study_name",
        "family",
        "condition",
        "sampler_class",
        "sampler_seed",
        "optuna_version",
    )
    if family == "fusion":
        required_keys += (
            "tower_a_gather_impl",
            "torch_determinism_policy",
        )
    for key in required_keys:
        if metadata.get(key) != expected[key]:
            raise ArtifactError(
                f"Canonical HPO sampler state is incompatible in {key!r}."
            )
    next_trial_number = metadata.get("next_trial_number")
    if (
        not isinstance(next_trial_number, int)
        or isinstance(next_trial_number, bool)
        or next_trial_number < 0
    ):
        raise ArtifactError("Canonical HPO sampler state has an invalid next_trial_number.")
    try:
        payload = pickle_path.read_bytes()
        restored = pickle.loads(payload)
    except (OSError, pickle.PickleError, EOFError, ImportError, AttributeError) as exc:
        raise ArtifactError("Cannot load canonical HPO sampler state pickle.") from exc
    if type(restored) is not type(fallback_sampler):
        raise ArtifactError("Canonical HPO sampler state has an incompatible sampler class.")
    stored_hash = metadata.get("sampler_pickle_sha256")
    if stored_hash is not None and stored_hash != sha256_bytes(payload):
        raise ArtifactError("Canonical HPO sampler state pickle hash does not match metadata.")
    return restored, metadata


def _persist_sampler_state(
    *,
    study: Any,
    root: Path,
    config: ExperimentConfig,
    family: str,
    condition: str | None,
    next_trial_number: int,
) -> None:
    """Publish sampler state before any expensive work for the candidate."""
    sampler = study.sampler
    payload = pickle.dumps(sampler, protocol=pickle.HIGHEST_PROTOCOL)
    pickle_path, metadata_path = _sampler_state_paths(root)
    atomic_write_bytes(pickle_path, payload)
    atomic_write_json(
        metadata_path,
        _sampler_state_metadata(
            config,
            family=family,
            condition=condition,
            sampler=sampler,
            next_trial_number=next_trial_number,
            sampler_pickle_sha256=sha256_bytes(payload),
        ),
    )


def _restore_sampler_state(
    *,
    study: Any,
    root: Path,
    config: ExperimentConfig,
    family: str,
    condition: str | None,
) -> None:
    persisted = _load_persisted_sampler(
        root,
        config=config,
        family=family,
        condition=condition,
        fallback_sampler=study.sampler,
    )
    if not study.trials:
        if persisted is not None:
            raise ArtifactError(
                "Canonical HPO sampler state exists for an empty SQLite study."
            )
        return
    if persisted is None:
        raise ArtifactError(
            "Canonical HPO study has trials but no compatible persisted sampler state."
        )
    sampler, metadata = persisted
    if metadata["next_trial_number"] != len(study.trials):
        raise ArtifactError(
            "Canonical HPO sampler state does not match the SQLite trial inventory."
        )
    study.sampler = sampler


def _open_study(
    config: ExperimentConfig, *, family: str, condition: str | None,
) -> Any:
    try:
        import optuna
    except ImportError as exc:  # pragma: no cover - dependency declared by project
        raise ArtifactError("Optuna is required for canonical HPO execution.") from exc
    root = _study_root(config, family, condition)
    root.mkdir(parents=True, exist_ok=True)
    seeded_sampler = optuna.samplers.TPESampler(seed=int(config.sampler_seed))
    sqlite_path = root / "optuna.sqlite3"
    sqlite_existed = sqlite_path.exists()
    if sqlite_existed:
        persisted = _load_persisted_sampler(
            root,
            config=config,
            family=family,
            condition=condition,
            fallback_sampler=seeded_sampler,
        )
        sampler = seeded_sampler if persisted is None else persisted[0]
    else:
        pickle_path, metadata_path = _sampler_state_paths(root)
        if pickle_path.exists() or metadata_path.exists():
            raise ArtifactError(
                "Canonical HPO sampler state exists without its SQLite study."
            )
        sampler = seeded_sampler
    study = optuna.create_study(
        study_name=_study_name(config, family, condition),
        direction="minimize",
        storage=f"sqlite:///{root / 'optuna.sqlite3'}",
        sampler=sampler,
        pruner=optuna.pruners.NopPruner(),
        load_if_exists=True,
    )
    expected = _study_metadata(config, family=family, condition=condition)
    attrs = dict(study.user_attrs)
    if family == "fusion" and sqlite_existed and not attrs:
        raise ArtifactError(
            "Existing Fusion Optuna study lacks gather/determinism metadata and "
            "cannot be resumed."
        )
    if attrs:
        mismatches = {
            key: (attrs.get(key), value) for key, value in expected.items()
            if attrs.get(key) != value
        }
        if mismatches:
            raise ArtifactError(f"Canonical Optuna study metadata is incompatible: {mismatches}")
    for key, value in expected.items():
        study.set_user_attr(key, value)
    return study


def _suggest(trial: Any, *, family: str, condition: str | None) -> dict[str, Any]:
    if family == "fusion":
        return validate_fusion_parameters(suggest_fusion_parameters(trial, condition=str(condition)))
    if family.startswith("minakawa_"):
        return suggest_minakawa_parameters(trial, family.removeprefix("minakawa_"))
    return suggest_parameters(trial, family)


def _trial_parameters(trial: Any) -> dict[str, Any]:
    """Return complete normalized parameters, including derived fields."""
    value = trial.user_attrs.get("canonical_parameters")
    return dict(value) if isinstance(value, Mapping) else dict(trial.params)


def _parameter_identity(parameters: Mapping[str, Any]) -> bytes:
    """Canonical parameter identity used for unique broad candidates."""
    return canonical_json_bytes(dict(parameters))


def _require_runner_row(
    result: Mapping[str, Any], *, fold: HPOFold, seed: int,
    parameters: Mapping[str, Any], condition: str | None,
) -> dict[str, Any]:
    if not isinstance(result, Mapping):
        raise ArtifactError("Repository HPO runner must return a mapping.")
    used = result.get("configuration_used")
    if not isinstance(used, Mapping) or dict(used) != dict(parameters):
        raise ArtifactError("Runner did not confirm the exact Optuna configuration used.")
    if not bool(result.get("trajectory_complete", False)):
        raise CandidateInfeasible("Runner returned an incomplete trajectory.")
    value = dict(result)
    value.update({
        "fold_id": fold.fold_id,
        "train_end_year": fold.train_end_year,
        "validation_year": fold.validation_year,
        "seed": int(seed),
        "condition": condition,
        "configuration_used": dict(parameters),
    })
    return value


def _paired_row(
    pair: Mapping[str, Any], *, condition: str, fold: HPOFold, seed: int,
    parameters: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate one condition result without losing paired terminal metadata."""
    value = pair.get(condition)
    if not isinstance(value, Mapping):
        raise ArtifactError(f"Paired Fusion runner lacks {condition} result.")
    status = str(value.get("status", "completed"))
    if status == "scientifically_infeasible":
        reason = value.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise ArtifactError(f"Paired Fusion {condition} failure lacks a reason.")
        raise CandidateInfeasible(f"{condition}: {reason}")
    if status != "completed":
        raise ArtifactError(f"Paired Fusion {condition} result is not terminal.")
    row = _require_runner_row(
        value, fold=fold, seed=seed, parameters=parameters, condition=condition,
    )
    pairing = value.get("pairing")
    if not isinstance(pairing, Mapping):
        pairing = pair.get("pairing", {}).get(condition) if isinstance(pair.get("pairing"), Mapping) else None
    if not isinstance(pairing, Mapping):
        raise ArtifactError(f"Paired Fusion {condition} result lacks pairing metadata.")
    if (
        pairing.get("pairing_validation_status") != "validated"
        or pairing.get("initial_state_structurally_equal") is not True
        or pairing.get("sampler_plan_structurally_equal") is not True
        or not str(pairing.get("initial_state_identity", "")).strip()
        or not str(pairing.get("sampler_plan_identity", "")).strip()
    ):
        raise ArtifactError(f"Paired Fusion {condition} pairing metadata is incomplete.")
    row["pairing"] = dict(pairing)
    return row


def _run_rows(
    *,
    config: ExperimentConfig,
    family: str,
    condition: str | None,
    parameters: Mapping[str, Any],
    seed: int,
    phase: str,
    payloads: Mapping[str, Mapping[str, Any]],
    device: str,
    runner: Callable[..., Mapping[str, Any]],
) -> list[dict[str, Any]]:
    rows = []
    for fold in config.hpo_folds:
        try:
            result = runner(
                family=family,
                condition=condition,
                parameters=dict(parameters),
                seed=int(seed),
                device=device,
                provider_payload=payloads[fold.fold_id],
            )
        except CandidateInfeasible:
            raise
        rows.append(_require_runner_row(
            result, fold=fold, seed=seed, parameters=parameters, condition=condition,
        ))
    return rows


def _finite_score(rows: Sequence[Mapping[str, Any]]) -> float:
    try:
        values = np.asarray([float(row["point_score"]) for row in rows], dtype=np.float64)
    except (KeyError, TypeError, ValueError) as exc:
        raise ArtifactError("Repository HPO runner lacks finite point scores.") from exc
    if not np.all(np.isfinite(values)):
        raise CandidateInfeasible("Repository HPO runner returned a non-finite point score.")
    return float(values.mean())


def _tower_stability_score(rows: Sequence[Mapping[str, Any]]) -> tuple[float, float, float]:
    """Frozen Tower-A/B confirmation ranking: mean + 0.5 population SD."""
    if len(rows) != len(CANONICAL_FOLDS) * len(CANONICAL_CONFIRMATION_SEEDS):
        raise CandidateInfeasible("Tower confirmation does not contain all nine trajectories.")
    values = np.asarray([float(row["point_score"]) for row in rows], dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise CandidateInfeasible("Tower confirmation contains a non-finite validation loss.")
    return (
        float(values.mean() + 0.5 * values.std(ddof=0)),
        float(values.max()),
        float(values.std(ddof=0)),
    )


def _final_epoch_budget(rows: Sequence[Mapping[str, Any]], *, family: str) -> int | None:
    """Derive final epoch from all nine selected confirmation trajectories."""
    from Scientific_Protocol.constants import TUNER_CONTRACTS

    contract = TUNER_CONTRACTS[family]
    if contract.max_epochs is None:
        return None
    epochs = [int(row["selected_epoch"]) for row in rows]
    if len(epochs) != 9:
        raise CandidateInfeasible("Final epoch derivation requires nine trajectories.")
    if any(epoch < 1 or epoch > int(contract.max_epochs) for epoch in epochs):
        raise ArtifactError("Selected checkpoint epoch is outside the locked budget.")
    median = float(np.median(np.asarray(epochs, dtype=np.float64)))
    interval = int(contract.checkpoint_interval)
    rounded = int(math.floor(median / interval + 0.5) * interval)
    return int(min(max(interval, rounded), int(contract.max_epochs)))


def _write_trial_rows(
    root: Path, *, trial_number: int, phase: str, rows: Sequence[Mapping[str, Any]],
    parameters: Mapping[str, Any], condition: str | None,
) -> None:
    atomic_write_json(root / "trials" / f"trial_{trial_number}" / f"{phase}_rows.json", {
        "schema_version": "canonical_hpo_rows_v1",
        "phase": phase,
        "condition": condition,
        "trial_number": int(trial_number),
        "parameters": dict(parameters),
        "rows": [dict(row) for row in rows],
        "completion_status": "completed",
    })


def _rf_confirmation_candidate(
    item: Mapping[str, Any],
) -> dict[str, Any]:
    """Aggregate one RF candidate's exact 3-year x 3-seed inventory."""
    from Scientific_Protocol.bootstrap import aggregate_shortlist_bootstrap

    rows = list(item["rows"])
    expected = {(year, seed) for year in (2016, 2017, 2018) for seed in (11, 42, 73)}
    records: dict[tuple[int, int], dict[str, Any]] = {}
    point_scores: list[float] = []
    for row in rows:
        year = int(row["validation_year"])
        seed = int(row["seed"])
        key = (year, seed)
        if key in records:
            raise ArtifactError("RF confirmation candidate contains duplicate fold/seed rows.")
        if key not in expected:
            raise ArtifactError("RF confirmation candidate has an unexpected fold/seed row.")
        provenance = row.get("bootstrap_provenance")
        if not isinstance(provenance, Mapping):
            raise ArtifactError("RF confirmation row lacks bootstrap provenance.")
        records[key] = {
            "replicates": row.get("bootstrap_replicates"),
            "bootstrap_plan_id": provenance.get("bootstrap_plan_id"),
            "ordered_universe_hash": provenance.get("ordered_universe_hash"),
            "validation_fold": provenance.get("validation_fold"),
            "condition": provenance.get("condition", "rf"),
            "seed": provenance.get("seed", seed),
            "replicate_count": provenance.get("replicate_count"),
        }
        point_scores.append(float(row["point_score"]))
    if set(records) != expected or len(point_scores) != len(expected):
        raise ArtifactError("RF confirmation requires exactly nine complete trajectories.")
    aggregate = aggregate_shortlist_bootstrap(records)
    metadata = aggregate["year_metadata"]
    return {
        "candidate_id": f"trial_{int(item['trial'].number)}",
        "trial_number": int(item["trial"].number),
        "completed": True,
        "selected_seed": None,
        "point_score": float(np.mean(np.asarray(point_scores, dtype=np.float64))),
        "bootstrap_replicates": aggregate["replicates"],
        "bootstrap_provenance": {
            "bootstrap_plan_id": sha256_json(metadata),
            "ordered_universe_hash": sha256_json(metadata),
            "validation_fold": "fold_2016_2018_equal_year",
            "condition": "rf",
            "seed": 42,
            "model_seeds": [11, 42, 73],
            "replicate_count": int(aggregate["replicate_count"]),
        },
        "config": _trial_parameters(item["trial"]),
    }


def _read_trial_rows(
    root: Path, *, trial_number: int, phase: str, parameters: Mapping[str, Any],
    condition: str | None,
) -> list[dict[str, Any]] | None:
    path = root / "trials" / f"trial_{trial_number}" / f"{phase}_rows.json"
    if not path.exists():
        return None
    payload = read_json_object(path, label="canonical HPO trial rows")
    if (
        payload.get("completion_status") != "completed"
        or payload.get("phase") != phase
        or payload.get("condition") != condition
        or payload.get("parameters") != dict(parameters)
        or not isinstance(payload.get("rows"), list)
    ):
        raise ArtifactError("Canonical HPO trial rows are incomplete or incompatible.")
    return [dict(row) for row in payload["rows"]]


_CONFIRMATION_UNIT_SCHEMA = "canonical_hpo_confirmation_unit_v2"
_PAIRED_CONFIRMATION_UNIT_SCHEMA = "canonical_hpo_paired_confirmation_unit_v2"
_CONFIRMATION_STATUS_SCHEMA = "canonical_hpo_confirmation_status_v2"


def _unit_path(
    root: Path, *, trial_number: int, fold_id: str, seed: int, paired: bool,
) -> Path:
    directory = "paired_confirmation_units" if paired else "confirmation_units"
    return (
        root / "trials" / f"trial_{int(trial_number)}" / directory
        / str(fold_id) / f"seed_{int(seed)}.json"
    )


def _assert_no_partial_unit(path: Path) -> None:
    partials = sorted(path.parent.glob("*.partial")) if path.parent.exists() else []
    if partials:
        raise ArtifactError(
            "Canonical confirmation trajectory has a partial artifact: "
            + ", ".join(str(item) for item in partials)
        )


def _reject_legacy_confirmation_files(
    trial_root: Path, *, phase: str, status_path: Path,
) -> None:
    legacy_rows = trial_root / f"{phase}_rows.json"
    if legacy_rows.exists():
        raise ArtifactError(
            "Legacy candidate-level confirmation rows cannot authorize resume."
        )
    if status_path.exists():
        _assert_no_partial_unit(status_path)
        status = read_json_object(status_path, label="canonical HPO confirmation status")
        if status.get("schema_version") != _CONFIRMATION_STATUS_SCHEMA:
            raise ArtifactError(
                "Legacy candidate-level confirmation status cannot authorize resume."
            )


def _validate_confirmation_row_identity(
    row: Mapping[str, Any], *, fold: HPOFold, seed: int,
    parameters: Mapping[str, Any], condition: str | None,
) -> dict[str, Any]:
    expected = {
        "fold_id": fold.fold_id,
        "train_end_year": fold.train_end_year,
        "validation_year": fold.validation_year,
        "seed": int(seed),
        "condition": condition,
        "configuration_used": dict(parameters),
    }
    for key, value in expected.items():
        if row.get(key) != value:
            raise ArtifactError(f"Canonical confirmation row mismatch in {key}.")
    return dict(row)


def _read_confirmation_unit(
    root: Path, *, trial_number: int, family: str, condition: str | None,
    parameters: Mapping[str, Any], fold: HPOFold, seed: int,
) -> dict[str, Any] | None:
    path = _unit_path(
        root, trial_number=trial_number, fold_id=fold.fold_id, seed=seed, paired=False,
    )
    if not path.exists():
        _assert_no_partial_unit(path)
        return None
    _assert_no_partial_unit(path)
    payload = read_json_object(path, label="canonical confirmation trajectory")
    expected = {
        "schema_version": _CONFIRMATION_UNIT_SCHEMA,
        "phase": "confirmation",
        "family": family,
        "condition": condition,
        "trial_number": int(trial_number),
        "parameters": dict(parameters),
        "fold_id": fold.fold_id,
        "train_end_year": fold.train_end_year,
        "validation_year": fold.validation_year,
        "seed": int(seed),
    }
    if any(payload.get(key) != value for key, value in expected.items()):
        raise ArtifactError("Canonical confirmation trajectory identity is incompatible.")
    status = payload.get("completion_status")
    if status == "completed":
        row = payload.get("row")
        if not isinstance(row, Mapping):
            raise ArtifactError("Completed confirmation trajectory lacks its row.")
        payload["row"] = _validate_confirmation_row_identity(
            row, fold=fold, seed=seed, parameters=parameters, condition=condition,
        )
    elif status == "scientifically_infeasible":
        reason = payload.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise ArtifactError("Infeasible confirmation trajectory lacks a reason.")
    else:
        raise ArtifactError("Confirmation trajectory is not terminal.")
    return payload


def _write_confirmation_unit(
    root: Path, *, trial_number: int, family: str, condition: str | None,
    parameters: Mapping[str, Any], fold: HPOFold, seed: int,
    status: str, row: Mapping[str, Any] | None = None, reason: str | None = None,
) -> dict[str, Any]:
    if status not in {"completed", "scientifically_infeasible"}:
        raise ArtifactError("Confirmation trajectory status is not terminal.")
    if status == "completed" and not isinstance(row, Mapping):
        raise ArtifactError("Completed confirmation trajectory requires a row.")
    if status == "scientifically_infeasible" and (
        not isinstance(reason, str) or not reason.strip()
    ):
        raise ArtifactError("Infeasible confirmation trajectory requires a reason.")
    payload: dict[str, Any] = {
        "schema_version": _CONFIRMATION_UNIT_SCHEMA,
        "phase": "confirmation",
        "family": family,
        "condition": condition,
        "trial_number": int(trial_number),
        "parameters": dict(parameters),
        "fold_id": fold.fold_id,
        "train_end_year": int(fold.train_end_year),
        "validation_year": int(fold.validation_year),
        "seed": int(seed),
        "completion_status": status,
    }
    if status == "completed":
        payload["row"] = _validate_confirmation_row_identity(
            row or {}, fold=fold, seed=seed, parameters=parameters, condition=condition,
        )
    else:
        payload["reason"] = str(reason)
    atomic_write_json(
        _unit_path(root, trial_number=trial_number, fold_id=fold.fold_id, seed=seed, paired=False),
        payload,
    )
    return payload


def _confirmation_status_payload(
    *, family: str, condition: str | None, trial_number: int,
    parameters: Mapping[str, Any], units: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    statuses = [dict(unit) for unit in units]
    infeasible = [item for item in statuses if item.get("completion_status") == "scientifically_infeasible"]
    payload = {
        "schema_version": _CONFIRMATION_STATUS_SCHEMA,
        "phase": "confirmation",
        "family": family,
        "condition": condition,
        "trial_number": int(trial_number),
        "parameters": dict(parameters),
        "required_trajectory_count": len(statuses),
        "trajectory_statuses": [
            {
                "fold_id": item.get("fold_id"), "seed": item.get("seed"),
                "completion_status": item.get("completion_status"),
                **({"reason": item["reason"]} if "reason" in item else {}),
            }
            for item in statuses
        ],
        "completion_status": (
            "scientifically_infeasible" if infeasible else "completed"
        ),
    }
    if infeasible:
        payload["reason"] = "; ".join(
            str(item.get("reason", "")) for item in infeasible
        )
    return payload


def _validate_pairing_record(value: Mapping[str, Any], *, condition: str) -> dict[str, Any]:
    required = (
        "pairing_validation_status", "initial_state_structurally_equal",
        "sampler_plan_structurally_equal", "initial_state_identity",
        "sampler_plan_identity",
    )
    if any(key not in value for key in required):
        raise ArtifactError(f"Paired Fusion {condition} trajectory lacks pairing identity.")
    status = value.get("pairing_validation_status")
    normal_pairing = (
        status == "validated"
        and value.get("initial_state_structurally_equal") is True
        and value.get("sampler_plan_structurally_equal") is True
        and bool(str(value.get("initial_state_identity", "")).strip())
        and bool(str(value.get("sampler_plan_identity", "")).strip())
    )
    shared_failure_pairing = (
        status == "shared_initialization_infeasible"
        and value.get("shared_initialization_failure") is True
        and value.get("failure_scope") == "shared_tower_initialization"
        and value.get("initial_state_structurally_equal") is None
        and value.get("sampler_plan_structurally_equal") is None
        and value.get("initial_state_identity") is None
        and value.get("sampler_plan_identity") is None
    )
    if not (normal_pairing or shared_failure_pairing):
        raise ArtifactError(f"Paired Fusion {condition} trajectory has invalid pairing identity.")
    return dict(value)


def _shared_initialization_failure_pairing(
    *, condition: str, fold: HPOFold, seed: int, reason: str,
) -> dict[str, Any]:
    """Persist an honest paired identity when no Tower state was materialized."""
    return {
        "condition": condition,
        "seed": int(seed),
        "pairing_validation_status": "shared_initialization_infeasible",
        "shared_initialization_failure": True,
        "failure_scope": "shared_tower_initialization",
        "initial_state_structurally_equal": None,
        "sampler_plan_structurally_equal": None,
        "initial_state_identity": None,
        "sampler_plan_identity": None,
        "status": "scientifically_infeasible",
        "reason": str(reason),
    }


def _read_paired_confirmation_unit(
    root: Path, *, trial_number: int, parameters: Mapping[str, Any],
    fold: HPOFold, seed: int,
) -> dict[str, Any] | None:
    path = _unit_path(
        root, trial_number=trial_number, fold_id=fold.fold_id, seed=seed, paired=True,
    )
    if not path.exists():
        _assert_no_partial_unit(path)
        return None
    _assert_no_partial_unit(path)
    payload = read_json_object(path, label="paired Fusion confirmation trajectory")
    expected = {
        "schema_version": _PAIRED_CONFIRMATION_UNIT_SCHEMA,
        "phase": "confirmation", "family": "fusion", "condition": "paired",
        "trial_number": int(trial_number), "parameters": dict(parameters),
        "fold_id": fold.fold_id, "train_end_year": fold.train_end_year,
        "validation_year": fold.validation_year, "seed": int(seed),
    }
    if any(payload.get(key) != value for key, value in expected.items()):
        raise ArtifactError("Paired Fusion confirmation trajectory identity is incompatible.")
    conditions = payload.get("conditions")
    pairing = payload.get("pairing")
    if not isinstance(conditions, Mapping) or set(conditions) != set(_FUSION_CONDITIONS):
        raise ArtifactError("Paired Fusion confirmation trajectory lacks both conditions.")
    if not isinstance(pairing, Mapping) or set(pairing) != set(_FUSION_CONDITIONS):
        raise ArtifactError("Paired Fusion confirmation trajectory lacks shared pairing records.")
    identities = []
    for condition in _FUSION_CONDITIONS:
        record = conditions[condition]
        if not isinstance(record, Mapping):
            raise ArtifactError("Paired Fusion condition record is not a mapping.")
        record = dict(record)
        conditions[condition] = record
        record_pairing = record.get("pairing")
        if not isinstance(record_pairing, Mapping):
            raise ArtifactError(f"Paired Fusion {condition} record lacks pairing metadata.")
        if not isinstance(pairing[condition], Mapping):
            raise ArtifactError("Paired Fusion top-level pairing record is malformed.")
        normalized_pairing = _validate_pairing_record(record_pairing, condition=condition)
        if dict(pairing[condition]) != normalized_pairing:
            raise ArtifactError("Paired Fusion condition/top-level pairing records differ.")
        identities.append((
            normalized_pairing["initial_state_identity"],
            normalized_pairing["sampler_plan_identity"],
        ))
        status = record.get("completion_status")
        if status == "completed":
            row = record.get("row")
            if not isinstance(row, Mapping):
                raise ArtifactError("Completed paired Fusion trajectory lacks its row.")
            record["row"] = _validate_confirmation_row_identity(
                row, fold=fold, seed=seed, parameters=parameters, condition=condition,
            )
            if dict(record["row"].get("pairing", {})) != normalized_pairing:
                raise ArtifactError("Paired Fusion row pairing metadata differs from unit metadata.")
        elif status == "scientifically_infeasible":
            reason = record.get("reason")
            if not isinstance(reason, str) or not reason.strip():
                raise ArtifactError("Infeasible paired Fusion trajectory lacks a reason.")
        else:
            raise ArtifactError("Paired Fusion confirmation trajectory is not terminal.")
    if len(set(identities)) != 1:
        raise ArtifactError("Paired Fusion conditions do not share initialization or sampler identity.")
    return payload


def _write_paired_confirmation_unit(
    root: Path, *, trial_number: int, parameters: Mapping[str, Any],
    fold: HPOFold, seed: int, conditions: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    if set(conditions) != set(_FUSION_CONDITIONS):
        raise ArtifactError("Paired Fusion confirmation unit must contain both conditions.")
    normalized: dict[str, dict[str, Any]] = {}
    pairing: dict[str, dict[str, Any]] = {}
    for condition in _FUSION_CONDITIONS:
        value = conditions[condition]
        if not isinstance(value, Mapping):
            raise ArtifactError("Paired Fusion condition outcome is not a mapping.")
        record_pairing = value.get("pairing")
        if not isinstance(record_pairing, Mapping):
            raise ArtifactError(f"Paired Fusion {condition} outcome lacks pairing metadata.")
        pairing_value = _validate_pairing_record(record_pairing, condition=condition)
        pairing[condition] = pairing_value
        status = str(value.get("status", value.get("completion_status", "completed")))
        if status == "completed":
            row = value.get("row", value)
            if not isinstance(row, Mapping):
                raise ArtifactError("Completed paired Fusion outcome lacks its row.")
            normalized[condition] = {
                "completion_status": "completed",
                "row": _validate_confirmation_row_identity(
                    row, fold=fold, seed=seed, parameters=parameters, condition=condition,
                ),
                "pairing": pairing_value,
            }
        elif status == "scientifically_infeasible":
            reason = value.get("reason")
            if not isinstance(reason, str) or not reason.strip():
                raise ArtifactError(f"Infeasible paired Fusion {condition} outcome lacks a reason.")
            normalized[condition] = {
                "completion_status": "scientifically_infeasible",
                "reason": str(reason), "pairing": pairing_value,
            }
        else:
            raise ArtifactError("Paired Fusion outcome is not terminal.")
    identities = [
        (value["initial_state_identity"], value["sampler_plan_identity"])
        for value in pairing.values()
    ]
    if len(set(identities)) != 1:
        raise ArtifactError("Paired Fusion confirmation conditions are not paired.")
    payload = {
        "schema_version": _PAIRED_CONFIRMATION_UNIT_SCHEMA,
        "phase": "confirmation", "family": "fusion", "condition": "paired",
        "trial_number": int(trial_number), "parameters": dict(parameters),
        "fold_id": fold.fold_id, "train_end_year": int(fold.train_end_year),
        "validation_year": int(fold.validation_year), "seed": int(seed),
        "completion_status": (
            "completed"
            if all(
                item["completion_status"] == "completed"
                for item in normalized.values()
            )
            else "scientifically_infeasible"
        ),
        "pairing": pairing, "conditions": normalized,
    }
    failure_scopes = {
        str(value.get("failure_scope"))
        for value in pairing.values()
        if value.get("failure_scope") is not None
    }
    if failure_scopes:
        if failure_scopes != {"shared_tower_initialization"}:
            raise ArtifactError("Paired Fusion failure scope is inconsistent.")
        payload["failure_scope"] = "shared_tower_initialization"
        reasons = {
            str(value.get("reason"))
            for value in normalized.values()
            if value.get("reason") is not None
        }
        if len(reasons) == 1:
            payload["reason"] = next(iter(reasons))
    atomic_write_json(
        _unit_path(root, trial_number=trial_number, fold_id=fold.fold_id, seed=seed, paired=True),
        payload,
    )
    return payload


def _paired_confirmation_status_payload(
    *, trial_number: int, parameters: Mapping[str, Any],
    units: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    condition_statuses = {}
    for condition in _FUSION_CONDITIONS:
        condition_statuses[condition] = (
            "completed"
            if all(
                unit["conditions"][condition]["completion_status"] == "completed"
                for unit in units
            )
            else "scientifically_infeasible"
        )
    return {
        "schema_version": _CONFIRMATION_STATUS_SCHEMA,
        "phase": "confirmation", "family": "fusion", "condition": "paired",
        "trial_number": int(trial_number), "parameters": dict(parameters),
        "required_trajectory_count": len(units),
        "condition_statuses": condition_statuses,
        "trajectory_statuses": [
            {
                "fold_id": unit.get("fold_id"), "seed": unit.get("seed"),
                "conditions": {
                    condition: unit["conditions"][condition]["completion_status"]
                    for condition in _FUSION_CONDITIONS
                },
            }
            for unit in units
        ],
        "completion_status": (
            "completed"
            if all(status == "completed" for status in condition_statuses.values())
            else "scientifically_infeasible"
        ),
    }


def _validate_existing_broad_study(study: Any, budget: int) -> int:
    """Validate all persisted attempts before a resumed optimizer can ask."""
    trials = list(study.trials)
    states = [getattr(trial.state, "name", str(trial.state)).upper() for trial in trials]
    if any(state in {"RUNNING", "WAITING"} for state in states):
        raise ArtifactError("Canonical Optuna study has stale active trials.")
    if any(state not in {"COMPLETE", "PRUNED", "FAIL"} for state in states):
        raise ArtifactError("Canonical Optuna study has an unsupported trial state.")
    numbers = [int(getattr(trial, "number", index)) for index, trial in enumerate(trials)]
    if numbers != list(range(len(trials))):
        raise ArtifactError("Canonical Optuna study trial inventory is not contiguous.")
    for trial, state in zip(trials, states):
        if state != "FAIL":
            continue
        attrs = trial.user_attrs
        reason = attrs.get("infeasibility_reason") if isinstance(attrs, Mapping) else None
        if (
            not isinstance(attrs, Mapping)
            or attrs.get("infeasible") is not True
            or not isinstance(reason, str)
            or not reason.strip()
        ):
            raise ArtifactError("Canonical Optuna study contains an unexplained failed trial.")
    if len(trials) > int(budget):
        raise ArtifactError("Canonical Optuna study exceeds its frozen broad budget.")
    return len(trials)


def _completed_trials(study: Any, *, budget: int) -> list[Any]:
    _validate_existing_broad_study(study, budget)
    return [
        trial
        for trial in study.trials
        if getattr(trial.state, "name", str(trial.state)).upper() == "COMPLETE"
    ]


def _ranked_top_five(
    study: Any, *, root: Path, family: str, condition: str | None,
) -> list[Any]:
    if family == "fusion":
        raise ArtifactError("Shared Fusion HPO owns its separate top-three shortlist.")
    del root, condition
    trials = _completed_trials(study, budget=len(study.trials))
    if len(trials) < CANONICAL_TOP_K:
        raise ArtifactError("Canonical HPO requires five completed broad trials before confirmation.")
    ranked = sorted(trials, key=lambda trial: (float(trial.value), int(trial.number)))
    chosen: list[Any] = []
    seen: set[bytes] = set()
    for trial in ranked:
        identity = _parameter_identity(_trial_parameters(trial))
        if identity in seen:
            continue
        chosen.append(trial)
        seen.add(identity)
        if len(chosen) == CANONICAL_TOP_K:
            break
    if len(chosen) < CANONICAL_TOP_K:
        raise ArtifactError(
            "Fewer than five unique completed feasible HPO configurations are available."
        )
    return chosen


def _complexity(rows: Sequence[Mapping[str, Any]]) -> float:
    values = {float(row["complexity"]) for row in rows if "complexity" in row}
    if len(values) != 1 or not all(math.isfinite(value) for value in values):
        raise ArtifactError("Fusion runner must report one finite candidate complexity.")
    return values.pop()


def _run_condition(
    *,
    config: ExperimentConfig,
    family: str,
    condition: str | None,
    payloads: Mapping[str, Mapping[str, Mapping[str, Any]]],
    device: Mapping[str, Any],
    runner: Callable[..., Mapping[str, Any]],
) -> dict[str, Any]:
    root = _study_root(config, family, condition)
    study = _open_study(config, family=family, condition=condition)
    budget = int(config.hpo_trial_budgets[family])
    _validate_existing_broad_study(study, budget)
    _restore_sampler_state(
        study=study,
        root=root,
        config=config,
        family=family,
        condition=condition,
    )
    remaining = budget - len(study.trials)

    def objective(trial: Any) -> float:
        try:
            parameters = _suggest(trial, family=family, condition=condition)
            trial.set_user_attr("canonical_parameters", dict(parameters))
            _persist_sampler_state(
                study=study,
                root=root,
                config=config,
                family=family,
                condition=condition,
                next_trial_number=int(trial.number) + 1,
            )
            rows = _run_rows(
                config=config, family=family, condition=condition, parameters=parameters,
                seed=CANONICAL_BROAD_SEED, phase="broad", payloads=payloads["broad"],
                device=str(device["resolved"]), runner=runner,
            )
            if family == "fusion":
                complexity = _complexity(rows)
                trial.set_user_attr("complexity", complexity)
                score = score_fusion_candidate(
                    candidate_id=f"trial_{trial.number}", rows=rows,
                    required_folds=[fold.fold_id for fold in config.hpo_folds],
                    required_seeds=(CANONICAL_BROAD_SEED,), complexity=complexity,
                    trial_order=int(trial.number), expected_parameters=parameters,
                )
                if score is None:
                    raise CandidateInfeasible("Fusion broad candidate is infeasible.")
                objective_value = score.score
            elif family in {"tower_a", "tower_b"}:
                values = np.asarray(
                    [float(row["point_score"]) for row in rows], dtype=np.float64,
                )
                if not np.all(np.isfinite(values)):
                    raise CandidateInfeasible("Tower broad candidate has non-finite validation loss.")
                objective_value = float(values.mean() + 0.5 * values.std(ddof=0))
                trial.set_user_attr("broad_stability_score", objective_value)
                trial.set_user_attr("broad_worst_validation_loss", float(values.max()))
            else:
                objective_value = _finite_score(rows)
            _write_trial_rows(
                root, trial_number=int(trial.number), phase="broad", rows=rows,
                parameters=parameters, condition=condition,
            )
            return float(objective_value)
        except CandidateInfeasible as exc:
            trial.set_user_attr("infeasible", True)
            trial.set_user_attr("infeasibility_reason", str(exc))
            raise

    if remaining:
        study.optimize(objective, n_trials=remaining, catch=(CandidateInfeasible,))
    _validate_existing_broad_study(study, budget)
    trials = _completed_trials(study, budget=budget)
    if len(study.trials) != budget:
        raise ArtifactError("Canonical Optuna study did not consume its frozen broad budget.")
    shortlist = _ranked_top_five(study, root=root, family=family, condition=condition)
    confirmation: list[dict[str, Any]] = []
    confirmation_status: list[dict[str, Any]] = []
    for trial in shortlist:
        parameters = _trial_parameters(trial)
        trial_root = root / "trials" / f"trial_{int(trial.number)}"
        status_path = trial_root / "confirmation_status.json"
        _reject_legacy_confirmation_files(
            trial_root, phase="confirmation", status_path=status_path,
        )
        persisted_status = (
            read_json_object(status_path, label="canonical HPO confirmation status")
            if status_path.exists() else None
        )
        if persisted_status is not None:
            expected_status = {
                "schema_version": _CONFIRMATION_STATUS_SCHEMA,
                "phase": "confirmation", "family": family,
                "condition": condition,
                "trial_number": int(trial.number), "parameters": parameters,
            }
            if any(persisted_status.get(key) != value for key, value in expected_status.items()):
                raise ArtifactError("Canonical HPO confirmation status is incompatible with its trial.")

        units: list[dict[str, Any]] = []
        rows: list[dict[str, Any]] = []
        for seed in config.confirmation_seeds:
            for fold in config.hpo_folds:
                unit = _read_confirmation_unit(
                    root, trial_number=int(trial.number), family=family,
                    condition=condition, parameters=parameters, fold=fold, seed=int(seed),
                )
                if unit is None:
                    try:
                        result = runner(
                            family=family, condition=condition,
                            parameters=dict(parameters), seed=int(seed),
                            device=str(device["resolved"]),
                            provider_payload=payloads["confirmation"][fold.fold_id],
                        )
                        row = _require_runner_row(
                            result, fold=fold, seed=int(seed),
                            parameters=parameters, condition=condition,
                        )
                    except CandidateInfeasible as exc:
                        unit = _write_confirmation_unit(
                            root, trial_number=int(trial.number), family=family,
                            condition=condition, parameters=parameters, fold=fold,
                            seed=int(seed), status="scientifically_infeasible",
                            reason=str(exc),
                        )
                    else:
                        unit = _write_confirmation_unit(
                            root, trial_number=int(trial.number), family=family,
                            condition=condition, parameters=parameters, fold=fold,
                            seed=int(seed), status="completed", row=row,
                        )
                units.append(unit)
                if unit["completion_status"] == "completed":
                    rows.append(dict(unit["row"]))
        status = _confirmation_status_payload(
            family=family, condition=condition, trial_number=int(trial.number),
            parameters=parameters, units=units,
        )
        if persisted_status is not None:
            if (
                persisted_status.get("completion_status") != status["completion_status"]
                or persisted_status.get("trajectory_statuses") != status["trajectory_statuses"]
            ):
                raise ArtifactError("Canonical confirmation status disagrees with trajectory units.")
        else:
            atomic_write_json(status_path, status)
        confirmation_status.append(status)
        if status["completion_status"] == "completed":
            if len(rows) != len(config.confirmation_seeds) * len(config.hpo_folds):
                raise ArtifactError("Completed confirmation candidate lacks all trajectory rows.")
            confirmation.append({"trial": trial, "rows": rows})
    atomic_write_json(
        root / "confirmation_status.json",
        {"schema_version": _CONFIRMATION_STATUS_SCHEMA, "candidates": confirmation_status},
    )
    if not confirmation:
        raise ArtifactError(
            f"No scientifically feasible confirmed candidate remains for {family}"
            + (f"/{condition}" if condition else ".")
        )
    if family == "fusion":
        scores = []
        for item in confirmation:
            trial = item["trial"]
            scores.append(score_fusion_candidate(
                candidate_id=f"trial_{trial.number}", rows=item["rows"],
                required_folds=[fold.fold_id for fold in config.hpo_folds],
                required_seeds=config.confirmation_seeds,
                complexity=_complexity(item["rows"]), trial_order=int(trial.number),
                expected_parameters=_trial_parameters(trial),
            ))
        selected_score = select_fusion_candidate([score for score in scores if score is not None])
        selected_trial = next(
            item["trial"] for item in confirmation
            if f"trial_{item['trial'].number}" == selected_score.candidate_id
        )
        selection = {"score": selected_score.__dict__, "trial_number": int(selected_trial.number)}
    elif family in {"tower_a", "tower_b"}:
        ranked = []
        for item in confirmation:
            try:
                stability, worst, std = _tower_stability_score(item["rows"])
            except CandidateInfeasible:
                continue
            ranked.append((stability, worst, int(item["trial"].number), std, item["trial"]))
        if not ranked:
            raise ArtifactError("No scientifically feasible Tower confirmation candidate exists.")
        stability, worst, _, std, selected_trial = min(ranked)
        selection = {
            "score": stability,
            "worst_validation_loss": worst,
            "validation_loss_std_ddof0": std,
            "trial_number": int(selected_trial.number),
            "selection_rule": "mean_validation_loss_plus_0.5_population_std",
        }
    elif family == "random_forest":
        candidates = [_rf_confirmation_candidate(item) for item in confirmation]
        first_payload = payloads["confirmation"][config.hpo_folds[0].fold_id]
        component = first_payload.get("components", {}).get(family, {})
        train_x = np.asarray(component.get("train_x", np.empty((0, 1))))
        if train_x.ndim != 2 or train_x.shape[1] < 1:
            raise ArtifactError("RF confirmation cannot determine its feature count.")
        selected = select_rf_shortlist(
            candidates, total_feature_count=int(train_x.shape[1])
        )
        selected_trial = next(
            item["trial"] for item in confirmation
            if f"trial_{int(item['trial'].number)}" == selected["selected_candidate_id"]
        )
        selection = selected
        selection["trial_number"] = int(selected_trial.number)
    else:
        ranked = []
        for item in confirmation:
            value = _finite_score(item["rows"])
            ranked.append((value, int(item["trial"].number), item["trial"]))
        _, _, selected_trial = min(ranked)
        selection = {"score": min(ranked)[0], "trial_number": int(selected_trial.number)}
    selected_rows = next(
        item["rows"] for item in confirmation if item["trial"] is selected_trial
    )
    payload = {
        "schema_version": "canonical_hpo_selection_v1",
        "family": family,
        "condition": condition,
        "broad_budget": budget,
        "top_k": CANONICAL_TOP_K,
        "confirmation_budget": CANONICAL_TOP_K * len(config.confirmation_seeds) * len(config.hpo_folds),
        "selected_trial": selection["trial_number"],
        "selected_parameters": _trial_parameters(selected_trial),
        "confirmation_rows": [dict(row) for row in selected_rows],
        "final_epoch_budget": _final_epoch_budget(selected_rows, family=family),
        "selection": selection,
        "completion_status": "selected",
    }
    atomic_write_json(root / "selection.json", payload)
    registry_key = family if condition is None else f"{family}:{condition}"
    write_selection_registry(
        registry_path(config.output_root),
        run_id=config.run_id,
        selections={registry_key: selection_record(
            family=family,
            condition=condition,
            parameters=payload["selected_parameters"],
            selected_trial=payload["selected_trial"],
            final_epoch_budget=payload["final_epoch_budget"],
            hpo_protocol={
                "schema_version": "canonical_hpo_v1",
                "folds": [asdict(fold) for fold in config.hpo_folds],
                "broad_seed": int(config.broad_seed),
                "confirmation_seeds": list(config.confirmation_seeds),
                "top_k": CANONICAL_TOP_K,
            },
        )},
        protocol_metadata={"config_path_driven": True},
    )
    return payload


def _validate_fusion_provider_payloads(
    config: ExperimentConfig, *, provider: CutoffFeatureProvider,
) -> dict[str, dict[str, dict[str, Mapping[str, Any]]]]:
    """Validate one fold payload per required family for shared Fusion HPO."""
    families = ("fusion", "tower_a", "tower_b", "tower_c", "random_forest")
    result: dict[str, dict[str, dict[str, Mapping[str, Any]]]] = {}
    for phase in _PHASES:
        result[phase] = {}
        folds = _fusion_broad_folds(config) if phase == "broad" else config.hpo_folds
        for fold in folds:
            result[phase][fold.fold_id] = {}
            for family in families:
                result[phase][fold.fold_id][family] = validate_provider_payload(
                    provider, family=family, train_cutoff_year=fold.train_end_year,
                    validation_year=fold.validation_year, phase=phase,
                )
    return result


def validate_fusion_provider_payloads(
    config: ExperimentConfig, *, provider: CutoffFeatureProvider,
) -> dict[str, dict[str, dict[str, Mapping[str, Any]]]]:
    """Validate every family payload required by paired Fusion HPO."""
    return _validate_fusion_provider_payloads(config, provider=provider)


def _shared_fusion_hpo(
    *,
    config: ExperimentConfig,
    payloads: Mapping[str, Mapping[str, Mapping[str, Mapping[str, Any]]]],
    device: Mapping[str, Any],
) -> dict[str, Any]:
    """Run the architecture-bound study and select both Fusion conditions.

    Args:
        config: Frozen study settings and output path.
        payloads: Validated fold inputs by provider family and component.
        device: Resolved device metadata for study trajectories.

    Returns:
        The two selected condition records and their shared study marker.

    Raises:
        ArtifactError: If prerequisites, persisted study inputs, or candidates are invalid.
    """
    # 1. Bind the study to its tower initialization and RF teacher settings.
    from Tuning.selection_registry import load_selection_registry

    registry = load_selection_registry(
        registry_path(config.output_root),
        require_complete=False,
        expected_run_id=config.run_id,
    )
    required = {"tower_a", "tower_b", "tower_c", "random_forest"}
    missing = sorted(required - set(registry.get("selections", {})))
    if missing:
        raise ArtifactError(f"Fusion HPO requires completed Tower/RF selections: {missing}")
    broad_folds = _fusion_broad_folds(config)
    preparation_cache = FusionHPOPreparationCache(
        scope=f"{config.run_id}:shared_fusion_hpo",
    )
    root = _study_root(config, "fusion", None)
    study = _open_study(config, family="fusion", condition=None)
    training_inputs = fusion_hpo_training_inputs(registry["selections"])
    persisted_inputs = study.user_attrs.get("fusion_training_inputs")
    if persisted_inputs is None:
        study.set_user_attr("fusion_training_inputs", training_inputs)
    elif persisted_inputs != training_inputs:
        raise ArtifactError("Fusion HPO prerequisites changed. Choose a fresh output root.")
    budget = int(config.hpo_trial_budgets["fusion"])
    _validate_existing_broad_study(study, budget)
    _restore_sampler_state(
        study=study,
        root=root,
        config=config,
        family="fusion",
        condition=None,
    )

    def broad_objective(trial: Any) -> float:
        try:
            parameters = _suggest(trial, family="fusion", condition="rolling")
            trial.set_user_attr("canonical_parameters", dict(parameters))
            _persist_sampler_state(
                study=study,
                root=root,
                config=config,
                family="fusion",
                condition=None,
                next_trial_number=int(trial.number) + 1,
            )
            condition_rows = {condition: [] for condition in _FUSION_CONDITIONS}
            for fold in broad_folds:
                pair = repository_paired_fusion_runner(
                    family="fusion", condition="rolling", parameters=parameters,
                    seed=CANONICAL_BROAD_SEED, device=str(device["resolved"]),
                    provider_payload=payloads["broad"][fold.fold_id]["fusion"],
                    provider_payloads=payloads["broad"][fold.fold_id],
                    selection_registry=registry,
                    hpo_preparation_cache=preparation_cache,
                    hpo_phase="broad",
                )
                for condition in _FUSION_CONDITIONS:
                    condition_rows[condition].append(_paired_row(
                        pair, condition=condition, fold=fold,
                        seed=CANONICAL_BROAD_SEED, parameters=parameters,
                    ))
            scores = {}
            for condition in _FUSION_CONDITIONS:
                score = score_fusion_candidate(
                    candidate_id=f"trial_{trial.number}", rows=condition_rows[condition],
                    required_folds=[fold.fold_id for fold in broad_folds],
                    required_seeds=(CANONICAL_BROAD_SEED,),
                    complexity=float(max(row["complexity"] for row in condition_rows[condition])),
                    trial_order=int(trial.number), expected_parameters=parameters,
                )
                if score is None:
                    raise CandidateInfeasible(
                        f"Fusion candidate is infeasible under {condition}."
                    )
                scores[condition] = score
            joint = float(np.mean([score.score for score in scores.values()]))
            trial.set_user_attr("joint_broad_score", joint)
            trial.set_user_attr("condition_scores", {
                condition: score.score for condition, score in scores.items()
            })
            _write_trial_rows(
                root, trial_number=int(trial.number), phase="broad_pair",
                rows=[{"condition": condition, "rows": rows} for condition, rows in condition_rows.items()],
                parameters=parameters, condition="paired",
            )
            return joint
        except CandidateInfeasible as exc:
            trial.set_user_attr("infeasible", True)
            trial.set_user_attr("infeasibility_reason", str(exc))
            raise

    remaining = budget - len(study.trials)
    if remaining:
        study.optimize(broad_objective, n_trials=remaining, catch=(CandidateInfeasible,))
    _validate_existing_broad_study(study, budget)
    trials = _completed_trials(study, budget=budget)
    if len(study.trials) != budget:
        raise ArtifactError("Shared Fusion study did not consume its frozen broad budget.")
    feasible = sorted(
        trials,
        key=lambda trial: (float(trial.user_attrs.get("joint_broad_score", np.inf)), int(trial.number)),
    )
    unique_feasible: list[Any] = []
    seen_parameters: set[bytes] = set()
    for trial in feasible:
        identity = _parameter_identity(_trial_parameters(trial))
        if identity in seen_parameters:
            continue
        unique_feasible.append(trial)
        seen_parameters.add(identity)
        if len(unique_feasible) == int(config.fusion_confirmation_top_k):
            break
    if len(unique_feasible) < int(config.fusion_confirmation_top_k):
        raise ArtifactError("Fewer than three unique paired-feasible Fusion broad candidates remain.")
    shortlist = unique_feasible
    confirmation: dict[str, dict[int, list[dict[str, Any]]]] = {
        condition: {} for condition in _FUSION_CONDITIONS
    }
    statuses: list[dict[str, Any]] = []
    for trial in shortlist:
        parameters = _trial_parameters(trial)
        trial_root = root / "trials" / f"trial_{int(trial.number)}"
        status_path = trial_root / "paired_confirmation_status.json"
        for condition in _FUSION_CONDITIONS:
            if (trial_root / f"confirmation_{condition}_rows.json").exists():
                raise ArtifactError(
                    "Legacy paired Fusion confirmation rows cannot authorize resume."
                )
        if status_path.exists():
            _assert_no_partial_unit(status_path)
            persisted_status = read_json_object(
                status_path, label="paired Fusion confirmation status"
            )
            expected_status = {
                "schema_version": _CONFIRMATION_STATUS_SCHEMA,
                "phase": "confirmation", "family": "fusion",
                "condition": "paired", "trial_number": int(trial.number),
                "parameters": parameters,
            }
            if any(persisted_status.get(key) != value for key, value in expected_status.items()):
                raise ArtifactError(
                    "Paired Fusion confirmation status is incompatible with its trial."
                )
        else:
            persisted_status = None

        units: list[dict[str, Any]] = []
        rows_by_condition = {condition: [] for condition in _FUSION_CONDITIONS}
        for seed in config.confirmation_seeds:
            for fold in config.hpo_folds:
                unit = _read_paired_confirmation_unit(
                    root, trial_number=int(trial.number), parameters=parameters,
                    fold=fold, seed=int(seed),
                )
                if unit is None:
                    outcomes: dict[str, Mapping[str, Any]] = {}
                    try:
                        pair = repository_paired_fusion_runner(
                            family="fusion", condition="rolling", parameters=parameters,
                            seed=int(seed), device=str(device["resolved"]),
                            provider_payload=payloads["confirmation"][fold.fold_id]["fusion"],
                            provider_payloads=payloads["confirmation"][fold.fold_id],
                            selection_registry=registry,
                            hpo_preparation_cache=preparation_cache,
                            hpo_phase="confirmation",
                        )
                    except SharedTowerInitializationInfeasible as exc:
                        reason = str(exc)
                        for condition in _FUSION_CONDITIONS:
                            pairing = _shared_initialization_failure_pairing(
                                condition=condition, fold=fold, seed=int(seed), reason=reason,
                            )
                            outcomes[condition] = {
                                "status": "scientifically_infeasible",
                                "reason": reason, "pairing": pairing,
                            }
                    else:
                        for condition in _FUSION_CONDITIONS:
                            value = pair.get(condition)
                            if not isinstance(value, Mapping):
                                raise ArtifactError(
                                    f"Paired Fusion runner lacks {condition} outcome."
                                )
                            if str(value.get("status", "completed")) == "completed":
                                row = _paired_row(
                                    pair, condition=condition, fold=fold,
                                    seed=int(seed), parameters=parameters,
                                )
                                outcomes[condition] = {
                                    "status": "completed", "row": row,
                                    "pairing": row["pairing"],
                                }
                            elif str(value.get("status")) == "scientifically_infeasible":
                                outcomes[condition] = {
                                    "status": "scientifically_infeasible",
                                    "reason": str(value.get("reason", "")),
                                    "pairing": value.get("pairing"),
                                }
                            else:
                                raise ArtifactError(
                                    f"Paired Fusion {condition} outcome is not terminal."
                                )
                    unit = _write_paired_confirmation_unit(
                        root, trial_number=int(trial.number), parameters=parameters,
                        fold=fold, seed=int(seed), conditions=outcomes,
                    )
                units.append(unit)
                for condition in _FUSION_CONDITIONS:
                    record = unit["conditions"][condition]
                    if record["completion_status"] == "completed":
                        rows_by_condition[condition].append(dict(record["row"]))
        status = _paired_confirmation_status_payload(
            trial_number=int(trial.number), parameters=parameters, units=units,
        )
        if persisted_status is not None:
            if (
                persisted_status.get("completion_status") != status["completion_status"]
                or persisted_status.get("condition_statuses") != status["condition_statuses"]
                or persisted_status.get("trajectory_statuses") != status["trajectory_statuses"]
            ):
                raise ArtifactError(
                    "Paired Fusion confirmation status disagrees with trajectory units."
                )
        else:
            atomic_write_json(status_path, status)
        statuses.append(status)
        for condition in _FUSION_CONDITIONS:
            if status["condition_statuses"][condition] == "completed":
                if len(rows_by_condition[condition]) != len(config.confirmation_seeds) * len(config.hpo_folds):
                    raise ArtifactError(
                        f"Completed paired Fusion {condition} candidate lacks all trajectory rows."
                    )
                confirmation[condition][int(trial.number)] = rows_by_condition[condition]
    atomic_write_json(
        root / "confirmation_status.json",
        {"schema_version": _CONFIRMATION_STATUS_SCHEMA, "candidates": statuses},
    )
    if not any(confirmation.values()):
        raise ArtifactError("No feasible confirmed Fusion candidate remains.")

    selected: dict[str, Any] = {}
    for condition in _FUSION_CONDITIONS:
        scores = []
        for trial_number, rows in confirmation[condition].items():
            score = score_fusion_candidate(
                candidate_id=f"trial_{trial_number}", rows=rows,
                required_folds=[fold.fold_id for fold in config.hpo_folds],
                required_seeds=config.confirmation_seeds,
                complexity=float(max(row["complexity"] for row in rows)),
                trial_order=int(trial_number),
                expected_parameters=_trial_parameters(next(item for item in shortlist if int(item.number) == trial_number)),
            )
            if score is not None:
                scores.append(score)
        if not scores:
            raise ArtifactError(f"No feasible confirmed Fusion candidate remains for {condition}.")
        chosen = select_fusion_candidate(scores)
        trial = next(item for item in shortlist if f"trial_{item.number}" == chosen.candidate_id)
        rows = confirmation[condition][int(trial.number)]
        budget_value = _final_epoch_budget(rows, family="fusion")
        selected[condition] = {
            "schema_version": "canonical_hpo_selection_v1",
            "family": "fusion", "condition": condition,
            "selected_trial": int(trial.number),
            "selected_parameters": _trial_parameters(trial),
            "confirmation_rows": rows,
            "final_epoch_budget": budget_value,
            "selection": chosen.__dict__, "completion_status": "selected",
        }
    fusion_hpo_protocol = {
        "shared_study": True,
        "fusion_architecture": FUSION_ARCHITECTURE,
        "training_inputs": training_inputs,
        "joint_broad_objective": "mean(condition_score)",
        "tower_a_gather_impl": FUSION_TOWER_A_GATHER_IMPL,
        "torch_determinism_policy": FUSION_TORCH_DETERMINISM_POLICY,
        "broad_budget": budget,
        "broad_fold_ids": [fold.fold_id for fold in broad_folds],
        "confirmation_top_k": int(config.fusion_confirmation_top_k),
        "confirmation_folds": [fold.fold_id for fold in config.hpo_folds],
        "confirmation_seeds": list(config.confirmation_seeds),
    }
    registry_entries = {
        f"fusion:{condition}": selection_record(
            family="fusion", condition=condition,
            parameters=selected[condition]["selected_parameters"],
            selected_trial=selected[condition]["selected_trial"],
            final_epoch_budget=selected[condition]["final_epoch_budget"],
            hpo_protocol=fusion_hpo_protocol,
        ) for condition in _FUSION_CONDITIONS
    }
    write_selection_registry(
        registry_path(config.output_root), run_id=config.run_id,
        selections=registry_entries, protocol_metadata={"fusion_shared_study": True},
    )
    atomic_write_json(root / "selection.json", {
        "schema_version": "canonical_fusion_shared_selection_v1",
        "family": "fusion", "conditions": selected,
        "shared_study": True,
        "hpo_protocol": fusion_hpo_protocol,
        "completion_status": "selected",
    })
    return {"family": "fusion", "conditions": selected, "shared_study": True}


def run_canonical_hpo(
    config: ExperimentConfig,
    *,
    family: str,
    provider: CutoffFeatureProvider,
    device: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one frozen provider-only HPO protocol after full payload validation."""
    validate_frozen_config(config, family=family)
    resolved_device = resolve_device(config.device)
    if device is not None and dict(device) != resolved_device:
        raise ArtifactError("Canonical HPO device must match Training.methodology_device resolution.")
    device = resolved_device
    if family == "fusion":
        payloads = _validate_fusion_provider_payloads(config, provider=provider)
        return _shared_fusion_hpo(config=config, payloads=payloads, device=device)
    payloads = validate_provider_payloads(config, family=family, provider=provider)
    if family == "surge_logistic":
        from Tuning.surge_logistic import run_hpo

        return run_hpo(config, payloads["broad"])
    return _run_condition(
        config=config, family=family, condition=None, payloads=payloads,
        device=device, runner=repository_family_runner,
    )
