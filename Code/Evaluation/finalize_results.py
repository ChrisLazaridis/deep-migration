"""Finalize frozen ledgers into metrics, statistics, tables, audit, and registry."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from Metrics.core import calculate_all_results
from Scientific_Protocol.artifacts import (
    ArtifactError,
    atomic_write_json,
    sha256_file,
    sha256_json,
    utc_now,
)
from Scientific_Protocol.constants import BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED
from Scientific_Protocol.plan3_dependencies import (
    plan3_component_hash,
)

from Comparison.io import atomic_parquet_write, parquet_read_checked
from Comparison.paths import ComparisonRunLayout
from Comparison.registry import validate_final_comparison_registry
from Comparison.contracts import METRIC_DEFINITION_VERSION, OUTER_TEST_YEARS

from .aggregation import aggregate_seed_metrics, build_condition_coverage
from .comparisons import (
    build_all_paired_comparisons,
    build_unpaired_comparisons,
)
from .contracts import ModelDescriptor
from .deterministic_baselines import validate_baseline_spec
from .evaluation_roster import validate_evaluation_roster
from .metrics import build_secondary_ensembles, calculate_model_results
from .numerical_divergence import validate_divergent_prediction_ledger
from .paths import EvaluationRunLayout
from .provenance import (
    MODEL_PRODUCING_COMPONENTS,
    validate_model_production_lineage,
)
from .registry import (
    artifact_record,
    build_evaluation_registry,
    publish_evaluation_registry,
    validate_evaluation_registry,
)
from .reporting import generate_plots, generate_tables
from .runtime_compatibility import validate_runtime_compatibility
from .sequential_engine import validate_ledger_parity


def _model_unit_record(
    layout: EvaluationRunLayout,
    descriptor: ModelDescriptor,
    *,
    outer_test_identity_hash: str,
    evaluation_identity_hash: str | None = None,
    test_open_authorization_id: str | None = None,
    evaluation_roster_hash: str | None = None,
    evaluation_code_hash: str | None = None,
    repair_authorization_hash: str | None = None,
    target_years: Sequence[int] = OUTER_TEST_YEARS,
) -> dict[str, Any]:
    terminal_path = layout.trajectory_terminal(descriptor.slug)
    if terminal_path.is_file():
        try:
            terminal = json.loads(terminal_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ArtifactError(f"Malformed trajectory terminal artifact: {exc}") from exc
        if (
            terminal.get("schema_version")
            != "scientific_evaluation_trajectory_terminal_v1"
            or terminal.get("status") != "numerical_divergence"
            or terminal.get("completion_status") != "numerical_divergence"
            or terminal.get("model_identity") != descriptor.model_identity
            or terminal.get("model_slug") != descriptor.slug
            or terminal.get("outer_test_identity_hash") != outer_test_identity_hash
        ):
            raise ArtifactError("Trajectory terminal identity is malformed.")
        divergence_rel = terminal.get("divergence_artifact_path")
        if not isinstance(divergence_rel, str):
            raise ArtifactError("Trajectory terminal lacks a divergence artifact path.")
        divergence_path = layout.owned_result(divergence_rel)
        if (
            not divergence_path.is_file()
            or sha256_file(divergence_path)
            != terminal.get("divergence_artifact_sha256")
        ):
            raise ArtifactError("Trajectory divergence artifact hash mismatch.")
        try:
            divergence = json.loads(divergence_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ArtifactError(f"Malformed numerical-divergence artifact: {exc}") from exc
        expected_identity: dict[str, Any] = {
            "model_identity": descriptor.model_identity,
            "model_slug": descriptor.slug,
            "status": "numerical_divergence",
            "completion_status": "numerical_divergence",
            "outer_test_identity_hash": outer_test_identity_hash,
        }
        if evaluation_identity_hash is not None:
            expected_identity.update(
                {
                    "run_identity_hash": evaluation_identity_hash,
                    "evaluation_identity_hash": evaluation_identity_hash,
                }
            )
        if test_open_authorization_id is not None:
            expected_identity["test_open_authorization_id"] = test_open_authorization_id
        if evaluation_roster_hash is not None:
            expected_identity["evaluation_roster_hash"] = evaluation_roster_hash
        if evaluation_code_hash is not None:
            expected_identity["evaluation_code_hash"] = evaluation_code_hash
        if repair_authorization_hash is not None:
            expected_identity["repair_authorization_hash"] = repair_authorization_hash
        if any(
            divergence.get(key) != value
            for key, value in expected_identity.items()
        ):
            raise ArtifactError("Numerical-divergence identity is malformed.")
        if (
            divergence.get("outer_test_status") != "opened"
            or divergence.get("outer_test_2019_2023_accessed") is not True
        ):
            raise ArtifactError("Numerical-divergence truth-access status is malformed.")
        failed_year = int(divergence.get("failed_year", -1))
        years = tuple(int(value) for value in target_years)
        if failed_year not in years:
            raise ArtifactError("Numerical-divergence year is outside the target calendar.")
        raw_rel = divergence.get("prediction_ledger_path")
        raw_hash = divergence.get("prediction_ledger_sha256")
        diagnostics = divergence.get("numerical_diagnostics")
        if not isinstance(raw_rel, str) or not isinstance(raw_hash, str) or not isinstance(
            diagnostics, Mapping
        ):
            raise ArtifactError("Numerical-divergence ledger identity is malformed.")
        raw = layout.raw_year_ledger(descriptor.slug, failed_year)
        if raw_rel != raw.relative_to(layout.results_root).as_posix():
            raise ArtifactError("Numerical-divergence prediction ledger path mismatch.")
        validate_divergent_prediction_ledger(
            raw_path=raw,
            expected_sha256=raw_hash,
            expected_diagnostics=diagnostics,
        )
        expected_completed = [year for year in years if year < failed_year]
        expected_downstream = [year for year in years if year > failed_year]
        if (
            terminal.get("first_divergent_year") != failed_year
            or terminal.get("normally_completed_years") != expected_completed
            or terminal.get("downstream_years_not_run") != expected_downstream
            or terminal.get("divergence_artifact_path")
            != divergence_path.relative_to(layout.results_root).as_posix()
            or terminal.get("outer_test_status") != "opened"
            or terminal.get("outer_test_2019_2023_accessed") is not True
        ):
            raise ArtifactError("Trajectory terminal chronology is malformed.")
        terminal_identity: dict[str, Any] = {
            "model_identity": descriptor.model_identity,
            "model_slug": descriptor.slug,
            "status": "numerical_divergence",
            "completion_status": "numerical_divergence",
            "outer_test_identity_hash": outer_test_identity_hash,
        }
        if evaluation_identity_hash is not None:
            terminal_identity.update(
                {
                    "run_identity_hash": evaluation_identity_hash,
                    "evaluation_identity_hash": evaluation_identity_hash,
                }
            )
        if evaluation_roster_hash is not None:
            terminal_identity["evaluation_roster_hash"] = evaluation_roster_hash
        if evaluation_code_hash is not None:
            terminal_identity["evaluation_code_hash"] = evaluation_code_hash
        if repair_authorization_hash is not None:
            terminal_identity["repair_authorization_hash"] = repair_authorization_hash
        if any(
            terminal.get(key) != value
            for key, value in terminal_identity.items()
        ):
            raise ArtifactError("Trajectory terminal provenance is malformed.")
        for path in (
            layout.scored_year_ledger(descriptor.slug, failed_year),
            layout.state_snapshot(descriptor.slug, failed_year),
            layout.year_completion(descriptor.slug, failed_year),
        ):
            if path.exists():
                raise ArtifactError("Divergent year contains a normal scored artifact.")
        for future_year in expected_downstream:
            if any(
                path.exists()
                for path in (
                    layout.raw_year_ledger(descriptor.slug, future_year),
                    layout.scored_year_ledger(descriptor.slug, future_year),
                    layout.state_snapshot(descriptor.slug, future_year),
                    layout.year_completion(descriptor.slug, future_year),
                    layout.numerical_divergence(descriptor.slug, future_year),
                )
            ):
                raise ArtifactError("Trajectory has artifacts after numerical divergence.")
        return {
            "model_identity": descriptor.model_identity,
            "model_slug": descriptor.slug,
            "trajectory_status": "numerical_divergence",
            "completion_status": "numerical_divergence",
            "completed_years": terminal.get("normally_completed_years", []),
            "completed_year_count": len(terminal.get("normally_completed_years", [])),
            "divergent_year": failed_year,
            "downstream_years_not_run": terminal.get("downstream_years_not_run", []),
            "raw_ledger_path": raw_rel,
            "raw_ledger_sha256": raw_hash,
            "divergence_artifact_path": divergence_rel,
            "divergence_artifact_sha256": terminal["divergence_artifact_sha256"],
            "trajectory_terminal_path": terminal_path.relative_to(
                layout.results_root
            ).as_posix(),
            "trajectory_terminal_sha256": sha256_file(terminal_path),
            "prediction_materialized_before_truth": True,
            "outer_test_identity_hash": outer_test_identity_hash,
            "outer_test_status": "opened",
            "outer_test_2019_2023_accessed": True,
            "artifact_kind": descriptor.artifact_kind,
            "artifact_sha256": descriptor.artifact_sha256,
            "checkpoint_sha256": descriptor.checkpoint_sha256,
            "production_eligible": descriptor.entry.get("production_eligible") is True,
            "evaluation_eligible": descriptor.entry.get(
                "evaluation_eligible",
                descriptor.entry.get("production_eligible") is True,
            ),
            "test_fixture": descriptor.entry.get("test_fixture") is True,
        }
    raw = layout.raw_ledger(descriptor.slug)
    scored = layout.scored_ledger(descriptor.slug)
    audit = layout.protocol_audit(descriptor.slug)
    if not raw.is_file() or not scored.is_file() or not audit.is_file():
        raise ArtifactError(
            f"Frozen evaluation unit is incomplete: {descriptor.model_identity}."
        )
    return {
        "model_identity": descriptor.model_identity,
        "model_slug": descriptor.slug,
        "trajectory_status": "completed",
        "completion_status": "completed",
        "completed_years": [2019, 2020, 2021, 2022, 2023],
        "completed_year_count": 5,
        "divergent_year": None,
        "raw_ledger_path": raw.relative_to(layout.results_root).as_posix(),
        "raw_ledger_sha256": sha256_file(raw),
        "scored_ledger_path": scored.relative_to(layout.results_root).as_posix(),
        "scored_ledger_sha256": sha256_file(scored),
        "protocol_audit_path": audit.relative_to(layout.results_root).as_posix(),
        "protocol_audit_sha256": sha256_file(audit),
        "outer_test_identity_hash": outer_test_identity_hash,
        "prediction_materialized_before_truth": True,
        "artifact_kind": descriptor.artifact_kind,
        "artifact_sha256": descriptor.artifact_sha256,
        "checkpoint_sha256": descriptor.checkpoint_sha256,
    }


def _outer_test_identity_record(
    *,
    layout: EvaluationRunLayout,
    evaluation_identity_hash: str,
    test_open_authorization_id: str,
) -> dict[str, Any]:
    if not layout.outer_test_identity.is_file():
        raise ArtifactError("Frozen outer-test identity artifact is missing.")
    try:
        payload = json.loads(
            layout.outer_test_identity.read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactError(
            f"Frozen outer-test identity artifact is malformed: {exc}"
        ) from exc
    identity = payload.get("identity")
    if (
        payload.get("schema_version")
        != "scientific_outer_test_identity_v1"
        or not isinstance(identity, Mapping)
        or payload.get("evaluation_identity_hash") != evaluation_identity_hash
        or payload.get("test_open_authorization_id")
        != test_open_authorization_id
        or payload.get("outer_test_identity_hash")
        != sha256_json(identity)
    ):
        raise ArtifactError(
            "Frozen outer-test identity artifact does not match this evaluation."
        )
    return {
        **artifact_record(
            layout.outer_test_identity, root=layout.results_root
        ),
        "outer_test_identity_hash": payload["outer_test_identity_hash"],
    }


def _write_metrics(
    *,
    layout: EvaluationRunLayout,
    scored_ledgers: Mapping[str, pd.DataFrame],
    descriptors: Mapping[str, ModelDescriptor],
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    dict[str, Mapping[str, Any]],
]:
    empty = pd.DataFrame(
        columns=[
            "Metric_Domain",
            "Model_Family",
            "Condition",
            "Model_Seed",
            "Seed_Invariant",
            "Model_Identity",
            "Model_Group",
            "Eval_Set",
            "Aggregation",
            "Year",
            "Metric",
            "Mean",
            "Sample_SD",
            "Primary_Result",
        ]
    )
    if not scored_ledgers:
        paths = {
            "per_seed_metrics": (layout.per_seed_metrics, empty),
            "per_seed_world_metrics": (layout.per_seed_world_metrics, empty),
            "per_seed_comparable_mass_metrics": (
                layout.per_seed_comparable_metrics,
                empty,
            ),
            "comparable_mass_destination_year": (
                layout.comparable_diagnostics,
                empty,
            ),
            "bilateral_corridor_metrics": (
                layout.results_root / "metrics" / "per_model" / "bilateral_corridor_metrics.parquet",
                empty,
            ),
            "bilateral_destination_total_diagnostics": (
                layout.destination_total_diagnostics,
                empty,
            ),
        }
        records = {}
        for name, (path, frame) in paths.items():
            atomic_parquet_write(path, frame)
            records[name] = artifact_record(path, root=layout.results_root, row_count=0)
        return empty, empty.copy(), empty.copy(), empty.copy(), empty.copy(), empty.copy(), records
    bilateral_blocks = []
    world_blocks = []
    comparable_blocks = []
    comparable_diagnostic_blocks = []
    corridor_blocks = []
    destination_total_diagnostic_blocks = []
    for identity in sorted(descriptors):
        results = calculate_model_results(
            scored_ledgers[identity], descriptors[identity]
        )
        for result_name, result_frame in results.items():
            numeric = result_frame.select_dtypes(include=[np.number])
            if not numeric.empty and np.isinf(numeric.to_numpy()).any():
                raise ArtifactError(
                    f"Non-finite infinite {result_name} metrics for {identity}."
                )
        bilateral_blocks.append(results["bilateral"])
        world_blocks.append(results["world"])
        comparable_blocks.append(results["comparable"])
        comparable_diagnostic_blocks.append(results["comparable_diagnostics"])
        corridor_blocks.append(results["corridor"])
        destination_total_diagnostic_blocks.append(
            results["destination_total_diagnostics"]
        )
    bilateral = pd.concat(bilateral_blocks, ignore_index=True, sort=False)
    world = pd.concat(world_blocks, ignore_index=True, sort=False)
    comparable = pd.concat(comparable_blocks, ignore_index=True, sort=False)
    comparable_diagnostics = pd.concat(
        comparable_diagnostic_blocks, ignore_index=True, sort=False
    )
    corridor = pd.concat(corridor_blocks, ignore_index=True, sort=False)
    destination_total_diagnostics = pd.concat(
        destination_total_diagnostic_blocks, ignore_index=True, sort=False
    )
    paths = {
        "per_seed_metrics": (layout.per_seed_metrics, bilateral),
        "per_seed_world_metrics": (layout.per_seed_world_metrics, world),
        "per_seed_comparable_mass_metrics": (
            layout.per_seed_comparable_metrics,
            comparable,
        ),
        "comparable_mass_destination_year": (
            layout.comparable_diagnostics,
            comparable_diagnostics,
        ),
        "bilateral_corridor_metrics": (
            layout.results_root
            / "metrics"
            / "per_model"
            / "bilateral_corridor_metrics.parquet",
            corridor,
        ),
        "bilateral_destination_total_diagnostics": (
            layout.destination_total_diagnostics,
            destination_total_diagnostics,
        ),
    }
    records = {}
    for name, (path, frame) in paths.items():
        atomic_parquet_write(path, frame)
        records[name] = artifact_record(
            path, root=layout.results_root, row_count=len(frame)
        )
    return (
        bilateral,
        world,
        comparable,
        comparable_diagnostics,
        corridor,
        destination_total_diagnostics,
        records,
    )


def finalize_evaluation(
    *,
    layout: EvaluationRunLayout,
    descriptors: Mapping[str, ModelDescriptor],
    input_identity: Mapping[str, Any],
    evaluation_identity_hash: str,
    test_open_authorization_id: str,
    include_secondary_ensembles: bool,
    bootstrap_replicates: int = BOOTSTRAP_REPLICATES,
    production: bool = True,
    test_fixture: bool = False,
    runtime_environment_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Consume only completed frozen ledgers; never load or train a model."""
    if production and int(bootstrap_replicates) != BOOTSTRAP_REPLICATES:
        raise ArtifactError("Production bootstrap replicate count is locked at 500.")
    if not production and not test_fixture:
        raise ArtifactError("Reduced bootstrap is restricted to test_fixture=True.")
    if int(bootstrap_replicates) < 2:
        raise ArtifactError("Paired bootstrap requires at least two replicates.")
    if production and not isinstance(input_identity.get("evaluation_roster_hash"), str):
        raise ArtifactError("Production finalization lacks a frozen evaluation roster.")
    if production:
        frozen_code = input_identity.get("evaluation_code_dependency_manifest")
        frozen_environment = runtime_environment_metadata
        if not isinstance(frozen_code, Mapping) or not isinstance(frozen_environment, Mapping):
            raise ArtifactError(
                "Frozen evaluation identity lacks code/environment manifests."
            )
        current_code, _, runtime_warnings = validate_runtime_compatibility(
            frozen_manifest=frozen_code,
            frozen_environment=frozen_environment,
            required_components=(
                "frozen_inference_and_state",
                "metrics_and_comparable_mass",
                "aggregation_statistics_and_reporting",
                "artifact_and_registry_infrastructure",
            ),
        )
        frozen_upstream = input_identity.get(
            "frozen_upstream_plan3_code_dependency_manifest"
        )
        if not isinstance(frozen_upstream, Mapping):
            raise ArtifactError(
                "Frozen evaluation identity lacks upstream Plan-3 code manifest."
            )
        upstream_components = validate_model_production_lineage(
            current_manifest=current_code,
            frozen_manifest=frozen_upstream,
        )
        if upstream_components != input_identity.get(
            "upstream_model_production_code_components"
        ):
            raise ArtifactError("Recorded upstream model-production code identity differs.")
        if input_identity.get("inference_state_code_hash") != plan3_component_hash(
            current_code, "frozen_inference_and_state"
        ):
            raise ArtifactError("Frozen inference/state code hash is inconsistent.")
        current_metric_hash = sha256_json(
            {
                name: plan3_component_hash(current_code, name)
                for name in (
                    "metrics_and_comparable_mass",
                    "aggregation_statistics_and_reporting",
                )
            }
        )
        if input_identity.get("metric_finalization_code_hash") != current_metric_hash:
            raise ArtifactError("Frozen metric/finalization code hash is inconsistent.")
        if (
            input_identity.get("metric_definition_version")
            != METRIC_DEFINITION_VERSION
            or float(input_identity.get("surge_threshold", -1)) != 0.35
        ):
            raise ArtifactError("Frozen metric definition or surge threshold changed.")
    else:
        runtime_warnings = []
    if production and (
        layout.final_registry.exists() or layout.final_completion.exists()
    ):
        return validate_evaluation_registry(
            layout, production=True, require_files=True
        )
    outer_test_identity_artifact = _outer_test_identity_record(
        layout=layout,
        evaluation_identity_hash=evaluation_identity_hash,
        test_open_authorization_id=test_open_authorization_id,
    )
    units = [
        _model_unit_record(
            layout,
            descriptor,
            outer_test_identity_hash=outer_test_identity_artifact[
                "outer_test_identity_hash"
            ],
            evaluation_identity_hash=(evaluation_identity_hash if production else None),
            test_open_authorization_id=(
                test_open_authorization_id if production else None
            ),
            evaluation_roster_hash=(
                input_identity.get("evaluation_roster_hash") if production else None
            ),
            evaluation_code_hash=(
                input_identity.get("evaluation_code_hash") if production else None
            ),
            repair_authorization_hash=(
                sha256_file(layout.repair_authorization)
                if production
                else None
            ),
        )
        for descriptor in descriptors.values()
    ]
    divergent_identities = {
        unit["model_identity"]
        for unit in units
        if unit.get("trajectory_status") == "numerical_divergence"
    }
    completed_descriptors = {
        identity: descriptor
        for identity, descriptor in descriptors.items()
        if identity not in divergent_identities
    }
    scored_ledgers = {
        identity: parquet_read_checked(
            layout.scored_ledger(descriptor.slug),
            next(
                unit["scored_ledger_sha256"]
                for unit in units
                if unit["model_identity"] == identity
            ),
        )
        for identity, descriptor in completed_descriptors.items()
    }
    parity = (
        validate_ledger_parity(scored_ledgers)
        if scored_ledgers
        else {
            "validated": False,
            "model_count": 0,
            "reason": "all_trajectories_numerically_divergent",
        }
    )
    condition_coverage = build_condition_coverage(
        descriptors=descriptors,
        model_units=units,
    )
    incomplete_conditions = {
        (str(row["Model_Family"]), str(row["Condition"]))
        for _, row in condition_coverage.iterrows()
        if not bool(row["primary_aggregate_eligible"])
    }
    (
        bilateral,
        world,
        comparable,
        comparable_diagnostics,
        corridor,
        destination_total_diagnostics,
        metric_artifacts,
    ) = _write_metrics(
        layout=layout,
        scored_ledgers=scored_ledgers,
        descriptors=completed_descriptors,
    )
    if scored_ledgers:
        seed_summary = aggregate_seed_metrics(
            [bilateral, world, comparable],
            incomplete_conditions=incomplete_conditions,
        )
    else:
        seed_summary = pd.DataFrame(
            columns=[
                "Metric_Domain",
                "Model_Family",
                "Condition",
                "Model_Seed",
                "Seed_Invariant",
                "Model_Identity",
                "Model_Group",
                "Eval_Set",
                "Aggregation",
                "Year",
                "Metric",
                "Mean",
                "Sample_SD",
                "Primary_Result",
                "N_Independent_Runs",
                "Seed_List",
            ]
        )
    atomic_parquet_write(layout.seed_summary, seed_summary)
    metric_artifacts["model_seed_summary"] = artifact_record(
        layout.seed_summary,
        root=layout.results_root,
        row_count=len(seed_summary),
    )
    atomic_parquet_write(layout.condition_coverage, condition_coverage)
    metric_artifacts["condition_coverage"] = artifact_record(
        layout.condition_coverage,
        root=layout.results_root,
        row_count=len(condition_coverage),
    )
    paired, bootstrap = build_all_paired_comparisons(
        descriptors=descriptors,
        ledgers=scored_ledgers,
        replicate_count=int(bootstrap_replicates),
        divergent_identities=divergent_identities,
    )
    if production:
        paired_seed_rows = paired.loc[
            paired["Comparison_Type"] == "lineage_valid_paired"
        ]

        expected_bootstrap_fields = {
            "Bootstrap_Seed": BOOTSTRAP_SEED,
            "Bootstrap_Replicate_Count": BOOTSTRAP_REPLICATES,
            "Bootstrap_Grouping": "corridor_cluster",
            "Bootstrap_SD_DDOF": 1,
        }

        for artifact_name, frame in (
            ("paired seed differences", paired_seed_rows),
            ("paired bootstrap replicates", bootstrap),
        ):
            if frame.empty:
                continue
            missing = set(expected_bootstrap_fields) - set(frame.columns)
            if missing:
                raise ArtifactError(
                    f"{artifact_name} lacks bootstrap provenance fields: "
                    f"{sorted(missing)}"
                )

            for field, expected in expected_bootstrap_fields.items():
                actual = set(frame[field].dropna().tolist())
                if actual != {expected}:
                    raise ArtifactError(
                        f"{artifact_name} has invalid {field}: "
                        f"expected {expected!r}, found {sorted(actual)!r}."
                    )

            plan_hashes = frame["Corridor_Bootstrap_Plan_Hash"].astype(str)
            if not plan_hashes.str.fullmatch(r"[0-9a-f]{64}").all():
                raise ArtifactError(
                    f"{artifact_name} contains an invalid bootstrap plan hash."
                )
    unpaired = build_unpaired_comparisons(seed_summary)
    atomic_parquet_write(layout.paired_differences, paired)
    atomic_parquet_write(layout.paired_bootstrap, bootstrap)
    atomic_parquet_write(layout.unpaired_comparisons, unpaired)
    comparison_artifacts = {
        "paired_seed_differences": artifact_record(
            layout.paired_differences,
            root=layout.results_root,
            row_count=len(paired),
        ),
        "paired_corridor_bootstrap": artifact_record(
            layout.paired_bootstrap,
            root=layout.results_root,
            row_count=len(bootstrap),
        ),
        "unpaired_between_family": artifact_record(
            layout.unpaired_comparisons,
            root=layout.results_root,
            row_count=len(unpaired),
        ),
    }
    ensemble_artifacts: dict[str, Mapping[str, Any]] = {}
    ensemble_metric_frame = pd.DataFrame(
        columns=[
            "Ensemble_Identity",
            "Metric",
            "Primary_Result",
            "Secondary_Prediction_Ensemble",
        ]
    )
    ensemble_inventory: list[dict[str, Any]] = []
    if include_secondary_ensembles:
        normalized, ensemble_ledgers, ensemble_inventory = build_secondary_ensembles(
            scored_ledgers=scored_ledgers,
            descriptors=descriptors,
            divergent_identities=divergent_identities,
        )
        atomic_parquet_write(layout.ensemble_ledgers, normalized)
        ensemble_artifacts["secondary_prediction_ensembles"] = artifact_record(
            layout.ensemble_ledgers,
            root=layout.results_root,
            row_count=len(normalized),
        )
        metric_blocks = []
        for inventory in ensemble_inventory:
            if inventory.get("ensemble_status") != "constructed":
                continue
            identity = inventory["ensemble_identity"]
            slug = inventory["ensemble_slug"]
            result = calculate_all_results(
                ensemble_ledgers[identity],
                [slug],
                threshold=0.35,
                include_corridor_metrics=False,
            )["metrics"]
            result.insert(0, "Ensemble_Identity", identity)
            result["Primary_Result"] = False
            result["Secondary_Prediction_Ensemble"] = True
            metric_blocks.append(result)
        ensemble_metric_frame = (
            pd.concat(metric_blocks, ignore_index=True, sort=False)
            if metric_blocks
            else ensemble_metric_frame
        )
        ensemble_metric_path = (
            layout.results_root
            / "ensembles"
            / "optional_prediction_ensemble_metrics.parquet"
        )
        atomic_parquet_write(ensemble_metric_path, ensemble_metric_frame)
        ensemble_artifacts["secondary_prediction_ensemble_metrics"] = artifact_record(
            ensemble_metric_path,
            root=layout.results_root,
            row_count=len(ensemble_metric_frame),
        )
    unit_by_identity = {unit["model_identity"]: unit for unit in units}
    inventory = pd.DataFrame(
        [
            {
                "Model_Identity": descriptor.model_identity,
                "Family": descriptor.family,
                "Condition": descriptor.condition,
                "Seed": descriptor.seed,
                "Seed_Invariant": descriptor.seed_invariant,
                "Artifact_Kind": descriptor.artifact_kind,
                "Artifact_SHA256": descriptor.artifact_sha256,
                "Checkpoint_SHA256": descriptor.checkpoint_sha256,
                "Mathematically_Equivalent_To": descriptor.entry.get(
                    "mathematically_equivalent_to"
                ),
                "Model_Group": (
                    "deterministic_naive_baseline"
                    if descriptor.family == "naive_baseline"
                    else (
                        "controlled_ablation"
                        if descriptor.entry.get("ablation_included") is True
                        else (
                            "learned_principal_model"
                            if descriptor.family == "fusion"
                            else "learned_comparison_model"
                        )
                    )
                ),
                "Trajectory_Status": unit_by_identity[descriptor.model_identity][
                    "trajectory_status"
                ],
                "Completed_Years": json.dumps(
                    unit_by_identity[descriptor.model_identity].get(
                        "completed_years", []
                    )
                ),
                "Divergent_Year": unit_by_identity[descriptor.model_identity].get(
                    "divergent_year"
                ),
                "Raw_Ledger_SHA256": unit_by_identity[descriptor.model_identity].get(
                    "raw_ledger_sha256"
                ),
                "Scored_Ledger_SHA256": unit_by_identity[descriptor.model_identity].get(
                    "scored_ledger_sha256"
                ),
                "Divergence_Artifact_SHA256": unit_by_identity[
                    descriptor.model_identity
                ].get("divergence_artifact_sha256"),
            }
            for descriptor in sorted(
                descriptors.values(), key=lambda value: value.model_identity
            )
        ]
    )
    table_artifacts = generate_tables(
        layout=layout,
        seed_summary=seed_summary,
        per_seed_metrics=bilateral,
        comparable_metrics=comparable,
        paired=paired,
        unpaired=unpaired,
        inventory=inventory,
        ensemble_metrics=ensemble_metric_frame,
        destination_total_diagnostics=destination_total_diagnostics,
        condition_coverage=condition_coverage,
    )
    plot_artifacts = generate_plots(
        layout=layout,
        seed_summary=seed_summary,
        paired=paired,
    )
    roster_artifacts = (
        {
            "deterministic_baseline_specification": artifact_record(
                layout.deterministic_baseline_spec, root=layout.results_root
            ),
            "evaluation_model_roster": artifact_record(
                layout.evaluation_roster, root=layout.results_root
            ),
        }
        if production
        else {}
    )
    provenance_artifacts = (
        {
            "evaluation_code_dependency_manifest": artifact_record(
                layout.evaluation_code_dependency_manifest,
                root=layout.results_root,
            ),
            "evaluation_repair_authorization": artifact_record(
                layout.repair_authorization,
                root=layout.results_root,
            ),
        }
        if production
        else {}
    )
    audit = {
        "schema_version": "scientific_final_completion_audit_v1",
        "evaluation_run_id": layout.evaluation_run_id,
        "evaluation_identity_hash": evaluation_identity_hash,
        "test_open_authorization_id": test_open_authorization_id,
        "outer_test_identity_hash": outer_test_identity_artifact[
            "outer_test_identity_hash"
        ],
        "outer_test_identity_artifact": outer_test_identity_artifact,
        "frozen_model_count": len(descriptors),
        "frozen_trajectory_count": len(descriptors),
        "normally_completed_trajectory_count": len(completed_descriptors),
        "divergent_trajectory_count": len(divergent_identities),
        "all_planned_trajectories_terminal": True,
        "all_trajectories_finite": not bool(divergent_identities),
        "evaluation_outcome_status": (
            "completed_with_numerical_divergence"
            if divergent_identities
            else "completed_finite"
        ),
        "primary_analysis_complete": not bool(divergent_identities),
        "primary_analysis_eligible": not bool(divergent_identities),
        "divergence_inventory": [
            {
                "model_identity": unit["model_identity"],
                "first_divergent_year": unit["divergent_year"],
                "divergence_artifact_path": unit["divergence_artifact_path"],
                "divergence_artifact_sha256": unit[
                    "divergence_artifact_sha256"
                ],
                "condition": descriptors[unit["model_identity"]].condition,
            }
            for unit in units
            if unit.get("trajectory_status") == "numerical_divergence"
        ],
        "conditions_affected_by_divergence": sorted(
            {
                f"{descriptors[unit['model_identity']].family}:{descriptors[unit['model_identity']].condition}"
                for unit in units
                if unit.get("trajectory_status") == "numerical_divergence"
            }
        ),
        "deterministic_baseline_count": sum(
            descriptor.family == "naive_baseline"
            for descriptor in descriptors.values()
        ),
        "evaluation_roster_hash": input_identity.get("evaluation_roster_hash"),
        "deterministic_baseline_specification_hash": input_identity.get(
            "deterministic_baseline_specification_hash"
        ),
        "model_inventory": inventory.to_dict(orient="records"),
        "ledger_parity": parity,
        "metric_definition_version": METRIC_DEFINITION_VERSION,
        "metric_universe": sorted(
            seed_summary["Metric"].astype(str).unique().tolist()
        ),
        "metric_domain_universe": sorted(
            seed_summary["Metric_Domain"].astype(str).unique().tolist()
        ),
        "surge_threshold": 0.35,
        "stochastic_seed_inventory": [101, 202, 303, 404, 505],
        "gm_large_seed_invariant": True,
        "no_fit_evaluator_assertion": True,
        "prediction_materialized_before_truth": all(
            unit["prediction_materialized_before_truth"] for unit in units
        ),
        "paired_statistics_lineage_gated": True,
        "paired_bootstrap_replicates": int(bootstrap_replicates),
        "paired_bootstrap_seed": BOOTSTRAP_SEED,
        "paired_bootstrap_grouping": "corridor_cluster",
        "sample_sd_convention": "ddof_1",
        "runtime_compatibility_warnings": runtime_warnings,
        "p_values_computed": False,
        "secondary_ensembles_requested": bool(include_secondary_ensembles),
        "secondary_ensembles_excluded_from_primary": True,
        "secondary_ensemble_inventory": ensemble_inventory,
        "secondary_ensembles_omitted_due_to_divergence": [
            item["ensemble_identity"]
            for item in ensemble_inventory
            if item.get("ensemble_status")
            == "not_constructed_constituent_divergence"
        ],
        "condition_coverage_artifact": metric_artifacts["condition_coverage"],
        "metric_artifacts": metric_artifacts,
        "comparison_artifacts": comparison_artifacts,
        "table_artifacts": table_artifacts,
        "plot_artifacts": plot_artifacts,
        "ensemble_artifacts": ensemble_artifacts,
        "roster_artifacts": roster_artifacts,
        "provenance_artifacts": provenance_artifacts,
        "production_eligible": bool(production),
        "evaluation_eligible": bool(production),
        "test_fixture": not production,
        "outer_test_2019_2023_accessed": bool(production),
        "status": "completed" if production else "fixture_completed",
        "completed_at_utc": utc_now(),
    }
    atomic_write_json(layout.final_audit, audit)
    audit_with_hash = {**audit, "audit_sha256": sha256_file(layout.final_audit)}
    registry = build_evaluation_registry(
        evaluation_run_id=layout.evaluation_run_id,
        evaluation_identity_hash=evaluation_identity_hash,
        input_identity=input_identity,
        outer_test_identity_artifact=outer_test_identity_artifact,
        model_units=units,
        metric_artifacts=metric_artifacts,
        comparison_artifacts=comparison_artifacts,
        table_artifacts=table_artifacts,
        plot_artifacts=plot_artifacts,
        ensemble_artifacts=ensemble_artifacts,
        ensemble_inventory=ensemble_inventory,
        provenance_artifacts=provenance_artifacts,
        roster_artifacts=roster_artifacts,
        final_audit=audit_with_hash,
        production=production,
    )
    return publish_evaluation_registry(layout, registry, production=production)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Finalize already-completed frozen Plan-3 ledgers."
    )
    parser.add_argument("--evaluation-results-root", type=Path, required=True)
    parser.add_argument("--evaluation-run-id", required=True)
    parser.add_argument("--comparison-weights-root", type=Path, required=True)
    parser.add_argument("--comparison-results-root", type=Path, required=True)
    parser.add_argument("--comparison-run-id", required=True)
    parser.add_argument("--with-secondary-ensembles", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    layout = EvaluationRunLayout.from_root(
        results_root=arguments.evaluation_results_root,
        evaluation_run_id=arguments.evaluation_run_id,
    )
    comparison_layout = ComparisonRunLayout.from_roots(
        weights_root=arguments.comparison_weights_root,
        results_root=arguments.comparison_results_root,
        comparison_run_id=arguments.comparison_run_id,
    )
    comparison_registry = validate_final_comparison_registry(
        comparison_layout, require_files=True
    )
    try:
        run_manifest = json.loads(layout.run_manifest.read_text(encoding="utf-8"))
        authorization = json.loads(
            layout.test_open_authorization.read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactError(f"Evaluation run identity is missing/malformed: {exc}") from exc
    identity = run_manifest.get("identity")
    if (
        run_manifest.get("schema_version")
        != "scientific_evaluation_run_manifest_v1"
        or run_manifest.get("evaluation_run_id") != layout.evaluation_run_id
        or not isinstance(identity, Mapping)
        or identity.get("evaluation_run_id") != layout.evaluation_run_id
        or run_manifest.get("evaluation_identity_hash") != sha256_json(identity)
    ):
        raise ArtifactError("Evaluation run manifest identity is inconsistent.")
    if (
        bool(identity.get("secondary_ensembles_requested"))
        != bool(arguments.with_secondary_ensembles)
        or int(identity.get("bootstrap_replicates", -1))
        != BOOTSTRAP_REPLICATES
    ):
        raise ArtifactError(
            "Finalization options differ from the frozen evaluation run identity."
        )
    input_identity = identity.get("input_identity")
    if not isinstance(input_identity, Mapping):
        raise ArtifactError("Evaluation run lacks its frozen input identity.")
    if (
        input_identity.get("comparison_registry_hash")
        != sha256_file(comparison_layout.final_registry)
        or input_identity.get("comparison_registry_marker_hash")
        != sha256_file(comparison_layout.final_completion)
    ):
        raise ArtifactError(
            "Comparison registry changed after the evaluation identity was frozen."
        )
    frozen_intake = comparison_registry.get("intake_identity")
    if not isinstance(frozen_intake, Mapping):
        raise ArtifactError("Comparison registry lacks frozen upstream intake identity.")
    for field in (
        "plan1_selection_registry_hash",
        "plan1_teacher_ledger_hash",
        "plan2_final_registry_hash",
        "plan2_registry_marker_hash",
        "plan3_source_tree_hash",
    ):
        expected = frozen_intake.get(field)
        actual = input_identity.get(field)
        if expected is None or actual is None or actual != expected:
            raise ArtifactError(
                f"Frozen evaluation upstream identity differs in {field}."
            )
    frozen_code_manifest = frozen_intake.get("plan3_code_dependency_manifest")
    recorded_components = input_identity.get(
        "upstream_model_production_code_components"
    )
    if not isinstance(frozen_code_manifest, Mapping) or not isinstance(
        recorded_components, Mapping
    ):
        raise ArtifactError("Frozen evaluation lacks model-production code identity.")
    for component in MODEL_PRODUCING_COMPONENTS:
        frozen_hash = plan3_component_hash(frozen_code_manifest, component)
        record = recorded_components.get(component)
        if (
            not isinstance(record, Mapping)
            or record.get("frozen_sha256") != frozen_hash
            or record.get("current_sha256") != frozen_hash
            or record.get("unchanged") is not True
        ):
            raise ArtifactError(
                f"Frozen model-production code identity differs in {component}."
            )
    if (
        authorization.get("schema_version")
        != "scientific_test_open_authorization_v1"
        or authorization.get("evaluation_identity_hash")
        != run_manifest["evaluation_identity_hash"]
        or authorization.get("all_model_registries_validated") is not True
        or authorization.get("all_frozen_adapters_loaded_and_audited") is not True
    ):
        raise ArtifactError("Test-open authorization is invalid.")
    try:
        baseline_spec = json.loads(
            layout.deterministic_baseline_spec.read_text(encoding="utf-8")
        )
        frozen_roster = json.loads(
            layout.evaluation_roster.read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactError("Frozen deterministic baseline roster is missing/malformed.") from exc
    validate_baseline_spec(baseline_spec, production=True)
    validate_evaluation_roster(frozen_roster, baseline_spec=baseline_spec)
    if (
        frozen_roster.get("learned_registry_sha256")
        != sha256_file(comparison_layout.final_registry)
        or frozen_roster.get("roster_hash") != input_identity.get("evaluation_roster_hash")
        or baseline_spec.get("specification_hash")
        != input_identity.get("deterministic_baseline_specification_hash")
    ):
        raise ArtifactError("Frozen evaluation roster differs from run identity.")
    descriptors = {
        entry["model_identity"]: ModelDescriptor.from_registry_entry(entry)
        for entry in frozen_roster["entries"]
    }
    result = finalize_evaluation(
        layout=layout,
        descriptors=descriptors,
        input_identity=input_identity,
        evaluation_identity_hash=run_manifest["evaluation_identity_hash"],
        test_open_authorization_id=authorization["authorization_id"],
        include_secondary_ensembles=arguments.with_secondary_ensembles,
        bootstrap_replicates=BOOTSTRAP_REPLICATES,
        production=True,
        runtime_environment_metadata=run_manifest.get("environment_metadata"),
    )
    print(json.dumps(result, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
