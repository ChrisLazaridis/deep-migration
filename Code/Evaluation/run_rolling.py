"""Canonical repository-owned rolling evaluation command.

The command deliberately accepts configuration and cutoff data only.  It never
imports a runner callback, so fitting can cross the production boundary only
through ``Tuning.runners.run_repository_rolling``.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

from Scientific_Protocol.artifacts import sha256_file
from Scientific_Protocol.methodology_artifacts import (
    ArtifactError,
    atomic_write_json,
    methodology_json_dumps,
    read_json_object,
    validate_cohort_record,
    validate_unit_record,
)
from Comparison.contracts import KNOCKOUT_TOWERS
from Training.providers import OECDCutoffProvider, SyntheticCutoffProvider
from Tuning.canonical_hpo import configured_experiment_config
from Tuning.selection_registry import registry_path, resolve_experiment_selections

from .canonical_finalization import build_secondary_ensemble_ledgers, finalize_evaluation
from .rolling import (
    DETERMINISTIC_BASELINES,
    RollingEvaluationEngine,
    RollingUnit,
    _unit_id,
    _load_scoring_view,
    build_rolling_roster,
)
from .rolling_artifacts import read_prediction_only_frame
from .resume import reusable_unit


ROSTER_FILE = "ROLLING_MODEL_ROSTER.json"
AUDIT_FILE = "ROLLING_COMPLETION_AUDIT.json"
FINALIZATION_FILE = "ROLLING_FINALIZATION.json"
TERMINAL_STATUSES = frozenset({"evaluated", "numerical_divergence"})
LOCKED_ENSEMBLE_SEEDS = (101, 202, 303, 404, 505)


def _load_config(path: Path, *, output_root: Path | None = None) -> dict[str, Any]:
    """Load a rolling config and resolve the selections used by managed runs.

    Args:
        path: The experiment configuration JSON file.
        output_root: Location of the HPO registry if selections are not embedded.

    Returns:
        Configuration with target years and the selections needed by the engine.

    Raises:
        ArtifactError: If required configuration or benchmark selections are absent.
    """
    # 1. Accept the existing configuration and target-calendar forms.
    value = read_json_object(path, label="rolling configuration")
    if "target_years" not in value and "outer_evaluation_years" in value:
        value["target_years"] = list(value["outer_evaluation_years"])
    required = {"enabled_model_families", "target_years", "final_seeds"}
    missing = sorted(required - set(value))
    if missing:
        raise ArtifactError(f"Rolling configuration lacks fields: {missing}")
    # 2. Resolve a coherent neural source and retain it for the resume guard.
    if "selected_configurations" not in value:
        if output_root is None:
            raise ArtifactError("Rolling configuration needs a selection registry or output root.")
        expected_run_id = value.get("run_id")
        registry = resolve_experiment_selections(
            registry_path(output_root),
            expected_run_id=(str(expected_run_id) if expected_run_id is not None else None),
        )
        value["selected_configurations"] = registry["selections"]
        value["selection_registry"] = registry
        value["effective_selection"] = registry["effective_selection"]
    if not isinstance(value["selected_configurations"], Mapping):
        raise ArtifactError("Rolling selected_configurations must be a mapping.")
    return value


def _unit_metadata(unit: RollingUnit) -> dict[str, Any]:
    """Return the model role, seed, and outcome metadata for publication.

    Args:
        unit: One model-year entry in the locked rolling roster.

    Returns:
        The publication identity shared by that model's yearly units.

    Raises:
        ArtifactError: If the unit lacks its required role or seed metadata.
    """
    # 1. Validate roles and the seed-invariant model contracts.
    role = unit.role
    if role not in {"principal", "knockout", "comparison", "deterministic"}:
        raise ArtifactError(
            f"Rolling unit lacks an explicit final-table role: {unit.model_family}/{unit.condition}."
        )
    if unit.model_family == "gm_large":
        if unit.seed is not None or role != "comparison":
            raise ArtifactError("GM-Large metadata must be comparison, seed-null, and seed-invariant.")
        return {
            "family": "gm_large",
            "condition": "comparison",
            "role": "comparison",
            "model_group": "learned_comparison_model",
            "seed": None,
            "seed_invariant": True,
        }
    if unit.model_family == "surge_logistic":
        if unit.seed is not None or role != "comparison":
            raise ArtifactError("Surge logistic metadata must be comparison, seed-null, and seed-invariant.")
        return {
            "family": "surge_logistic", "condition": unit.condition,
            "role": role, "model_group": "learned_comparison_model",
            "seed": None, "seed_invariant": True, "primary_result": True,
            "artifact_kind": "learned_classifier_checkpoint",
            "prediction_kind": "surge_probability",
        }
    # 2. Assign publication roles to flow models and temporal reference rules.
    if role == "deterministic":
        alias = "rolling_mean_5" if unit.condition == "residual_anchor" else None
        return {
            "family": unit.model_family,
            "condition": unit.condition,
            "role": role,
            "model_group": "deterministic_naive_baseline",
            "seed": unit.seed,
            "seed_invariant": unit.seed is None,
            "mathematically_equivalent_to": alias,
            "primary_result": alias is None,
        }
    model_group = (
        "learned_principal_model" if role == "principal"
        else "controlled_ablation" if role == "knockout"
        else "learned_comparison_model"
    )
    return {
        "family": unit.model_family,
        "condition": unit.condition,
        "role": role,
        "model_group": model_group,
        "seed": unit.seed,
        "seed_invariant": unit.seed is None,
        "primary_result": True,
    }


def _model_id(unit: RollingUnit) -> str:
    if unit.model_family == "gm_large":
        return "gm_large:comparison:seed_invariant"
    condition = (
        unit.condition or "default"
    )
    seed = "deterministic" if unit.seed is None else f"seed{unit.seed}"
    return f"{unit.model_family}:{condition}:{seed}"


def _roster_payload(units: Sequence[RollingUnit]) -> dict[str, Any]:
    by_year: dict[str, dict[str, int]] = {}
    for unit in units:
        counts = by_year.setdefault(str(unit.target_year), {})
        key = (
            "gm_large" if unit.model_family == "gm_large"
            else "deterministic" if unit.model_family in DETERMINISTIC_BASELINES
            else "fusion" if unit.is_fusion else "comparison"
        )
        counts[key] = counts.get(key, 0) + 1
    return {
        "schema_version": "methodology_v2_rolling_roster_v1",
        "planned_units_per_target_year": by_year,
        "units": [
            {
                "model_family": unit.model_family,
                "condition": unit.condition,
                "seed": unit.seed,
                "target_year": unit.target_year,
                "training_cutoff": unit.training_cutoff,
                "model_id": _model_id(unit),
                "metadata": _unit_metadata(unit),
            }
            for unit in units
        ],
    }


def _write_or_validate_roster(
    output_root: Path, units: Sequence[RollingUnit], *,
    effective_selection: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Persist the run roster and reject changes to the execution contract on resume.

    Args:
        output_root: Directory shared by training, evaluation, and resume.
        units: Ordered model-year roster.
        effective_selection: Resolved HPO or preset metadata for a managed run.

    Returns:
        The manifest used for the rolling run.

    Raises:
        ArtifactError: If the existing roster or selections differ.
    """
    path = output_root / ROSTER_FILE
    payload = _roster_payload(units)
    if effective_selection is not None:
        payload["effective_selection"] = dict(effective_selection)
    if path.exists():
        existing = read_json_object(path, label="rolling roster")
        if existing != payload:
            raise ArtifactError("Existing rolling roster differs from the requested run. Choose a fresh output root.")
    else:
        atomic_write_json(path, payload)
    return payload


def _engine(config: Mapping[str, Any], *, output_root: Path, data_root: Path) -> tuple[RollingEvaluationEngine, tuple[RollingUnit, ...]]:
    seeds = tuple(int(seed) for seed in config["final_seeds"])
    if tuple(sorted(seeds)) != LOCKED_ENSEMBLE_SEEDS:
        raise ArtifactError("Canonical rolling requires exactly the locked five seeds 101,202,303,404,505.")
    units = build_rolling_roster(
        enabled_model_families=config["enabled_model_families"],
        target_years=config["target_years"], final_seeds=seeds,
        include_knockouts=bool(config.get("include_knockouts", True)),
    )
    provider = (
        SyntheticCutoffProvider()
        if str(config.get("provider", "oecd")) == "synthetic"
        else OECDCutoffProvider(data_root)
    )
    observed = config.get("observed_history")
    if not isinstance(observed, Mapping):
        first_cutoff = min(int(year) for year in config["target_years"]) - 1
        observed = provider.initial_observed_history(first_cutoff)
    registry = {"selections": config["selected_configurations"]}
    if isinstance(config.get("selection_registry"), Mapping):
        registry = dict(config["selection_registry"])
    return RollingEvaluationEngine(
        output_root=output_root,
        observed_history={int(year): value for year, value in observed.items()},
        selected_configurations=config["selected_configurations"],
        provider=provider,
        selection_registry=registry,
    ), units


def audit_rolling_run(*, output_root: Path, config: Mapping[str, Any], data_root: Path) -> dict[str, Any]:
    """Verify terminal rolling units and the audited configuration of their run.

    Args:
        output_root: Directory containing the roster, cohorts, and model artifacts.
        config: Rolling settings including resolved HPO or preset metadata.
        data_root: Graph-data directory passed to the cutoff provider.

    Returns:
        Completion and coverage records for each planned target year and model.

    Raises:
        ArtifactError: If run identity, stored artifacts, or terminal coverage fail validation.
    """
    # 1. Bind the audit to the execution roster and validate each cohort.
    engine, units = _engine(config, output_root=output_root, data_root=data_root)
    roster = _write_or_validate_roster(output_root, units, effective_selection=config.get("effective_selection"))
    records: list[dict[str, Any]] = []
    incomplete: list[str] = []
    cohorts: dict[int, dict[str, Any]] = {}
    for target_year in sorted({int(unit.target_year) for unit in units}):
        cohort_path, snapshot_path = engine._cohort_paths(target_year)
        cohort_identity = f"cohort:target{target_year}"
        if not cohort_path.is_file():
            incomplete.append(cohort_identity)
            continue
        cohort = validate_cohort_record(
            read_json_object(cohort_path, label="rolling cohort record"),
        )
        expected_ids = [
            _unit_id(unit) for unit in units if int(unit.target_year) == target_year
        ]
        if cohort["unit_ids"] != expected_ids:
            raise ArtifactError(f"Rolling cohort unit inventory differs for target {target_year}.")
        if cohort["status"] != "history_advanced":
            incomplete.append(cohort_identity)
        if not cohort["history_advanced"]:
            incomplete.append(cohort_identity)
        else:
            _load_scoring_view(
                Path(str(cohort["truth_snapshot_path"])),
                str(cohort["truth_snapshot_sha256"]),
            )
        cohorts[target_year] = cohort
    # 2. Verify each terminal artifact against the model year and effective settings.
    for unit in units:
        metadata_path, _, _ = engine._unit_paths(unit)
        identity = f"{_model_id(unit)}:target{unit.target_year}"
        if not metadata_path.is_file():
            records.append({"identity": identity, "status": "missing"})
            incomplete.append(identity)
            continue
        record = read_json_object(metadata_path, label="rolling model-year record")
        selected_parameters, selected_name, parent_condition = engine._configuration_for_unit(unit)
        expected = {
            "model_family": unit.model_family, "condition": unit.condition,
            "seed": unit.seed, "target_year": unit.target_year,
            "training_cutoff": unit.training_cutoff,
            "selected_config_name": selected_name,
            "configuration": selected_parameters,
            "parent_condition": parent_condition,
        }
        try:
            record = validate_unit_record(record, expected=expected)
        except ArtifactError as exc:
            raise ArtifactError(f"Rolling record is invalid for {identity}: {exc}") from exc
        status = str(record.get("status"))
        cohort = cohorts.get(int(unit.target_year))
        if cohort is not None and cohort["unit_statuses"].get(_unit_id(unit)) != status:
            raise ArtifactError(f"Rolling cohort/unit status mismatch for {identity}.")
        if status == "evaluated":
            reusable_unit(metadata_path, expected=expected)
            prediction_expected = {
                "model_family": unit.model_family, "condition": unit.condition,
                "seed": unit.seed, "target_year": unit.target_year,
                "training_cutoff": unit.training_cutoff,
                "selected_config_name": record["selected_config_name"],
            }
            read_prediction_only_frame(
                record["prediction_artifact_path"],
                expected_sha256=record["prediction_artifact_sha256"],
                expected=prediction_expected,
            )
            scored_path = Path(record["prediction_path"])
            if not scored_path.is_file() or sha256_file(scored_path) != record["scored_artifact_sha256"]:
                raise ArtifactError(f"Scored rolling artifact is missing or stale for {identity}.")
        records.append({"identity": identity, "status": status, "unit_path": str(metadata_path)})
        if status not in TERMINAL_STATUSES:
            incomplete.append(identity)
    # 3. Publish the completion inventory, including any units still pending.
    result = {
        "schema_version": "methodology_v2_rolling_completion_audit_v1",
        "planned_unit_count": len(roster["units"]),
        "terminal_unit_count": sum(
            str(record.get("status")) in TERMINAL_STATUSES for record in records
        ),
        "complete": not incomplete,
        "incomplete_units": incomplete,
        "units": records,
        "cohorts": cohorts,
    }
    atomic_write_json(output_root / AUDIT_FILE, result)
    if incomplete:
        raise ArtifactError("Rolling roster lacks terminal coverage: " + ", ".join(incomplete))
    return result


def finalize_rolling_run(*, output_root: Path, config: Mapping[str, Any], data_root: Path) -> dict[str, Any]:
    """Audit and publish rolling flow and classifier results across target years.

    Args:
        output_root: Location of unit artifacts and finalization output.
        config: Rolling experiment settings and effective selections.
        data_root: Directory containing the experiment's graph data.

    Returns:
        The finalization payload written to the experiment output root.

    Raises:
        ArtifactError: If planned outcomes or scored artifacts do not pass audit.
    """
    # 1. Verify and collect sealed predictions and scored rows for each model.
    audit = audit_rolling_run(output_root=output_root, config=config, data_root=data_root)
    engine, units = _engine(config, output_root=output_root, data_root=data_root)
    planned_years = tuple(sorted(int(year) for year in config["target_years"]))
    ledgers: dict[str, pd.DataFrame] = {}
    metadata: dict[str, dict[str, Any]] = {}
    surge_prediction_artifacts: list[dict[str, Any]] = []
    coverage: dict[str, Any] = {}
    divergent: list[dict[str, Any]] = []
    model_year_inventory: list[dict[str, Any]] = []
    by_model: dict[str, list[RollingUnit]] = {}
    for unit in units:
        by_model.setdefault(_model_id(unit), []).append(unit)
    for model_id, model_units in sorted(by_model.items()):
        metadata[model_id] = _unit_metadata(model_units[0])
        frames = []
        statuses = []
        for unit in model_units:
            metadata_path, _, prediction_path = engine._unit_paths(unit)
            record = read_json_object(metadata_path, label="rolling model-year record")
            statuses.append({"target_year": unit.target_year, "status": record["status"]})
            model_year_inventory.append({
                "model_id": model_id, "target_year": int(unit.target_year),
                "status": str(record["status"]), "unit_path": str(metadata_path),
            })
            if record["status"] == "numerical_divergence":
                divergent.append({"model_id": model_id, "target_year": unit.target_year, "reason": record.get("reason")})
            elif record["status"] == "evaluated":
                path = Path(record.get("prediction_path", prediction_path))
                if not path.is_file():
                    raise ArtifactError(f"Evaluated rolling unit lacks ledger: {model_id}/{unit.target_year}.")
                read_prediction_only_frame(
                    record["prediction_artifact_path"],
                    expected_sha256=record["prediction_artifact_sha256"],
                    expected={
                        "model_family": unit.model_family,
                        "condition": unit.condition,
                        "seed": unit.seed,
                        "target_year": unit.target_year,
                        "training_cutoff": unit.training_cutoff,
                        "selected_config_name": record["selected_config_name"],
                    },
                )
                if sha256_file(path) != record["scored_artifact_sha256"]:
                    raise ArtifactError(
                        f"Scored rolling artifact hash mismatch: {model_id}/{unit.target_year}."
                    )
                frame = pd.read_parquet(path)
                if "target_year" in frame and set(frame["target_year"].astype(int)) != {int(unit.target_year)}:
                    raise ArtifactError(
                        f"Rolling ledger target-year inventory disagrees with unit metadata: {model_id}/{unit.target_year}."
                    )
                frames.append(frame)
                if unit.model_family == "surge_logistic":
                    surge_prediction_artifacts.append({
                        "model_id": model_id, "target_year": int(unit.target_year),
                        "scored_prediction_path": str(path.resolve().relative_to(output_root.resolve())),
                    })
        evaluated_years = sorted(
            int(item["target_year"]) for item in statuses if item["status"] == "evaluated"
        )
        divergent_years = sorted(
            int(item["target_year"]) for item in statuses if item["status"] == "numerical_divergence"
        )
        horizon_complete = evaluated_years == list(planned_years)
        coverage[model_id] = {
            "status": "complete" if horizon_complete else "numerical_divergence" if divergent_years else "incomplete",
            "units": statuses,
            "planned_target_years": list(planned_years),
            "evaluated_target_years": evaluated_years,
            "divergent_target_years": divergent_years,
            "horizon_complete": bool(horizon_complete),
        }
        if frames:
            ledgers[model_id] = pd.concat(frames, ignore_index=True)
    if not ledgers:
        raise ArtifactError("No evaluated rolling ledgers are available for canonical finalization.")

    # 2. Assemble stochastic flow ensembles and predeclared Fusion pairs.
    ensembles: dict[str, Any] = {}
    for key in sorted({(unit.model_family, unit.condition) for unit in units if unit.seed is not None}):
        family, condition = key
        year_frames: list[pd.DataFrame] = []
        year_inventory: list[dict[str, Any]] = []
        for target_year in planned_years:
            year_seed_ledgers: dict[int, pd.DataFrame] = {}
            divergent_seeds: set[int] = set()
            for unit in units:
                if unit.model_family != family or unit.condition != condition or unit.seed is None:
                    continue
                unit_id = _model_id(unit)
                record = read_json_object(
                    engine._unit_paths(unit)[0], label="rolling model-year record"
                )
                if int(unit.target_year) != target_year:
                    continue
                if record["status"] == "numerical_divergence":
                    divergent_seeds.add(int(unit.seed))
                elif record["status"] == "evaluated" and unit_id in ledgers:
                    frame = ledgers[unit_id]
                    year_frame = frame.loc[frame["target_year"].astype(int) == target_year].copy()
                    if not year_frame.empty:
                        year_seed_ledgers[int(unit.seed)] = year_frame
            ensemble, inventory = build_secondary_ensemble_ledgers(
                year_seed_ledgers, planned_seeds=LOCKED_ENSEMBLE_SEEDS,
                divergent_seeds=divergent_seeds,
            )
            inventory = {"target_year": target_year, **inventory}
            year_inventory.append(inventory)
            if ensemble is not None:
                year_frames.append(ensemble)
        ensemble_key = f"{family}:{condition}"
        ensembles[ensemble_key] = {
            "target_years": year_inventory,
            "ensemble_status": (
                "constructed_all_years" if len(year_frames) == len(planned_years)
                else "partial_year_inventory"
            ),
        }
        if year_frames:
            ensemble_id = f"{family}:{condition}:secondary_ensemble"
            ledgers[ensemble_id] = pd.concat(year_frames, ignore_index=True)
            metadata[ensemble_id] = {
                "family": family, "condition": condition,
                "role": "secondary_ensemble", "seed": None,
                "seed_invariant": True, "model_group": "secondary_ensemble",
            }
            coverage[ensemble_id] = {
                "status": "constructed_per_target_year",
                "target_years": year_inventory,
                "horizon_complete": len(year_frames) == len(planned_years),
            }

    def planned_pairs() -> list[tuple[str, str]]:
        result: list[tuple[str, str]] = []
        for seed in LOCKED_ENSEMBLE_SEEDS:
            result.append((
                f"fusion:rolling:seed{seed}",
                f"fusion:rf_distill:seed{seed}",
            ))
            for condition in ("rolling", "rf_distill"):
                parent = f"fusion:{condition}:seed{seed}"
                for tower in KNOCKOUT_TOWERS:
                    result.append((parent, f"fusion:{condition}_knockout_{tower}:seed{seed}"))
        return result

    pair_inventory: list[dict[str, Any]] = []
    available_pairs: list[tuple[str, str]] = []
    for left_id, right_id in planned_pairs():
        left_coverage = coverage.get(left_id, {})
        right_coverage = coverage.get(right_id, {})
        available_by_year = []
        for target_year in planned_years:
            left_status = next(
                (item["status"] for item in left_coverage.get("units", []) if int(item["target_year"]) == target_year),
                "missing",
            )
            right_status = next(
                (item["status"] for item in right_coverage.get("units", []) if int(item["target_year"]) == target_year),
                "missing",
            )
            available_by_year.append({
                "target_year": target_year, "left_status": left_status,
                "right_status": right_status,
                "available": left_status == right_status == "evaluated",
            })
        available = all(item["available"] for item in available_by_year)
        item = {
            "left_model": left_id, "right_model": right_id,
            "target_years": available_by_year,
            "status": "available" if available else "unavailable",
            "reason": None if available else "constituent_missing_or_divergent",
        }
        pair_inventory.append(item)
        if available and left_id in ledgers and right_id in ledgers:
            available_pairs.append((left_id, right_id))

    # 3. Publish compatible metrics and the row-level surge artifact inventory.
    result = finalize_evaluation(
        ledgers=ledgers,
        surge_threshold=float(config.get("surge_threshold", 0.0)),
        bootstrap_seed=int(config.get("bootstrap_seed", 0)),
        bootstrap_repetitions=int(config.get("bootstrap_repetitions", 1000)),
        condition_coverage=coverage,
        divergence_inventory=divergent,
        model_metadata=metadata,
        paired_model_pairs=available_pairs,
        stats_n_jobs=config.get("stats_n_jobs"),
        require_full_domain_contract=bool(config.get("require_full_evaluation_contract", True)),
    )
    result["rolling_audit"] = audit
    result["secondary_ensembles"] = ensembles
    result["model_year_inventory"] = model_year_inventory
    if surge_prediction_artifacts:
        result["surge_prediction_artifacts"] = surge_prediction_artifacts
    result["paired_comparison_inventory"] = {
        "planned_pair_count": len(pair_inventory),
        "available_pair_count": len(available_pairs),
        "pairs": pair_inventory,
    }
    atomic_write_json(output_root / FINALIZATION_FILE, result)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    """Run the selected rolling command and return its CLI exit code.

    Args:
        argv: Optional arguments to parse. Defaults to the process arguments.

    Returns:
        Zero after the validation, run, audit, or publication succeeds.

    Raises:
        ArtifactError: If the selected command fails its experiment contract.
    """
    # 1. Resolve the caller's configuration, graph root, and output directory.
    parser = argparse.ArgumentParser(description="Canonical repository-owned rolling evaluation")
    parser.add_argument("command", choices=("validate", "dry-run", "run", "audit", "finalize"))
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-root", required=False, type=Path)
    parser.add_argument("--data-root", required=False, type=Path)
    parser.add_argument("--device", default="cpu")
    arguments = parser.parse_args(argv)
    raw_config = read_json_object(arguments.config, label="rolling configuration")
    config_roots = configured_experiment_config(arguments.config) if "hpo_folds" in raw_config else None
    config = _load_config(
        arguments.config,
        output_root=(arguments.output_root or (config_roots.output_root if config_roots else None)),
    )
    output_root = (arguments.output_root or Path(config.get("output_root", "Results/rolling"))).expanduser().resolve()
    data_root = (arguments.data_root or Path(config.get("data_root", "Code/Graph_data"))).expanduser().resolve()
    engine, units = _engine(config, output_root=output_root, data_root=data_root)
    # 2. Validate or dispatch against that same resolved run contract.
    if arguments.command in {"validate", "dry-run"}:
        from Training.preflight import validate_canonical_preflight

        preflight = validate_canonical_preflight(
            config,
            data_root=data_root,
            output_root=output_root,
            units=units,
            provider=engine.provider,
            requested_device=arguments.device,
        )
        _write_or_validate_roster(output_root, units, effective_selection=config.get("effective_selection"))
        for unit in units:
            engine._request(unit)
            engine.provider.assert_cutoff_safe(
                family=("deterministic_baselines" if unit.model_family in DETERMINISTIC_BASELINES else "fusion" if unit.is_fusion else unit.model_family),
                cutoff_year=unit.training_cutoff,
            )
        print(methodology_json_dumps({
            "status": "validated",
            "planned_unit_count": len(units),
            "preflight": preflight,
        }))
        return 0
    if arguments.command == "run":
        _write_or_validate_roster(output_root, units, effective_selection=config.get("effective_selection"))
        result = engine.run_repository(units, device=arguments.device)
        print(methodology_json_dumps({"statuses": [item["status"] for item in result]}))
        return 0
    if arguments.command == "audit":
        result = audit_rolling_run(output_root=output_root, config=config, data_root=data_root)
    else:
        result = finalize_rolling_run(output_root=output_root, config=config, data_root=data_root)
    print(methodology_json_dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
