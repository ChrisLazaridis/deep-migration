"""Immutable final evaluation registry and artifact-hash audit."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Mapping

from Scientific_Protocol.artifacts import ArtifactError, sha256_file, sha256_json

from Comparison.io import publish_registry, validate_registry

from .contracts import EVALUATION_REGISTRY_SCHEMA
from .paths import EvaluationRunLayout


def artifact_record(path: Path, *, root: Path, row_count: int | None = None) -> dict[str, Any]:
    try:
        relative = path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError as exc:
        raise ArtifactError("Evaluation artifact escapes its result root.") from exc
    value: dict[str, Any] = {"path": relative, "sha256": sha256_file(path)}
    if row_count is not None:
        value["row_count"] = int(row_count)
    return value


def build_evaluation_registry(
    *,
    evaluation_run_id: str,
    evaluation_identity_hash: str,
    input_identity: Mapping[str, Any],
    outer_test_identity_artifact: Mapping[str, Any],
    model_units: Iterable[Mapping[str, Any]],
    metric_artifacts: Mapping[str, Mapping[str, Any]],
    comparison_artifacts: Mapping[str, Mapping[str, Any]],
    table_artifacts: Mapping[str, Mapping[str, Any]],
    plot_artifacts: Mapping[str, Mapping[str, Any]],
    ensemble_artifacts: Mapping[str, Mapping[str, Any]],
    roster_artifacts: Mapping[str, Mapping[str, Any]] | None = None,
    ensemble_inventory: Iterable[Mapping[str, Any]] = (),
    provenance_artifacts: Mapping[str, Mapping[str, Any]] | None = None,
    final_audit: Mapping[str, Any],
    production: bool,
) -> dict[str, Any]:
    outer_record = dict(outer_test_identity_artifact)
    if not {
        "path",
        "sha256",
        "outer_test_identity_hash",
    } <= set(outer_record):
        raise ArtifactError("Final evaluation lacks its outer-test identity artifact.")
    units = sorted(
        [dict(value) for value in model_units],
        key=lambda value: value["model_identity"],
    )
    if len({value["model_identity"] for value in units}) != len(units):
        raise ArtifactError("Final evaluation registry has duplicate model units.")
    for unit in units:
        required = {
            "model_identity",
            "outer_test_identity_hash",
            "prediction_materialized_before_truth",
            "trajectory_status",
            "completion_status",
        }
        if not required <= set(unit):
            raise ArtifactError("Final evaluation model unit is incomplete.")
        if unit["prediction_materialized_before_truth"] is not True:
            raise ArtifactError("Evaluation unit did not prove raw-before-truth ordering.")
        if (
            unit["outer_test_identity_hash"]
            != outer_record["outer_test_identity_hash"]
        ):
            raise ArtifactError(
                "Evaluation unit outer-test identity differs from the run artifact."
            )
        if unit["trajectory_status"] == "completed":
            required_completed = {
                "raw_ledger_path",
                "raw_ledger_sha256",
                "scored_ledger_path",
                "scored_ledger_sha256",
                "protocol_audit_path",
                "protocol_audit_sha256",
            }
            if not required_completed <= set(unit):
                raise ArtifactError("Completed evaluation model unit is incomplete.")
        elif unit["trajectory_status"] == "numerical_divergence":
            required_divergent = {
                "divergent_year",
                "raw_ledger_path",
                "raw_ledger_sha256",
                "divergence_artifact_path",
                "divergence_artifact_sha256",
                "trajectory_terminal_path",
                "trajectory_terminal_sha256",
            }
            if not required_divergent <= set(unit):
                raise ArtifactError("Divergent evaluation model unit is incomplete.")
        else:
            raise ArtifactError("Evaluation model unit has an unknown terminal status.")
    if final_audit.get("status") != (
        "completed" if production else "fixture_completed"
    ):
        raise ArtifactError("Final audit status differs from registry mode.")
    return {
        "schema_version": EVALUATION_REGISTRY_SCHEMA,
        "protocol_version": "scientific_evaluation_v1",
        "evaluation_run_id": evaluation_run_id,
        "evaluation_identity_hash": evaluation_identity_hash,
        "input_identity": dict(input_identity),
        "outer_test_identity_artifact": outer_record,
        "outer_test_years": [2019, 2020, 2021, 2022, 2023] if production else [],
        "model_units": units,
        "metric_artifacts": dict(metric_artifacts),
        "statistical_comparison_artifacts": dict(comparison_artifacts),
        "table_artifacts": dict(table_artifacts),
        "plot_artifacts": dict(plot_artifacts),
        "ensemble_artifacts": dict(ensemble_artifacts),
        "secondary_ensemble_inventory": [
            dict(value) for value in ensemble_inventory
        ],
        "roster_artifacts": dict(roster_artifacts or {}),
        "provenance_artifacts": dict(provenance_artifacts or {}),
        "final_audit_sha256": str(final_audit["audit_sha256"]),
        "production_eligible": bool(production),
        "evaluation_eligible": bool(production),
        "test_fixture": not production,
        "completion_status": "completed" if production else "fixture_completed",
        "evaluation_outcome_status": final_audit.get(
            "evaluation_outcome_status", "completed_finite"
        ),
        "all_planned_trajectories_terminal": final_audit.get(
            "all_planned_trajectories_terminal", True
        ),
        "all_trajectories_finite": final_audit.get(
            "all_trajectories_finite", True
        ),
        "primary_analysis_complete": final_audit.get(
            "primary_analysis_complete", True
        ),
    }


def publish_evaluation_registry(
    layout: EvaluationRunLayout,
    payload: Mapping[str, Any],
    *,
    production: bool,
) -> dict[str, Any]:
    marker = (
        layout.final_completion
        if production
        else layout.final_registry.parent / "FIXTURE_COMPLETED.json"
    )
    if not production and layout.final_completion.exists():
        raise ArtifactError("Fixture evaluation cannot publish a production completion marker.")
    return publish_registry(
        layout.final_registry, marker, payload, production=production
    )


def validate_evaluation_registry(
    layout: EvaluationRunLayout,
    *,
    production: bool,
    require_files: bool = True,
) -> dict[str, Any]:
    marker = (
        layout.final_completion
        if production
        else layout.final_registry.parent / "FIXTURE_COMPLETED.json"
    )
    payload = validate_registry(
        layout.final_registry, marker, production=production
    )
    if payload.get("schema_version") != EVALUATION_REGISTRY_SCHEMA:
        raise ArtifactError("Evaluation registry schema mismatch.")
    if production and payload.get("outer_test_years") != [2019, 2020, 2021, 2022, 2023]:
        raise ArtifactError("Production evaluation registry has wrong test years.")
    units = payload.get("model_units", [])
    statuses = [unit.get("trajectory_status") for unit in units]
    if any(status not in {"completed", "numerical_divergence"} for status in statuses):
        raise ArtifactError("Evaluation registry has an unknown trajectory status.")
    if payload.get("all_planned_trajectories_terminal") is not True:
        raise ArtifactError("Evaluation registry does not prove terminal trajectory coverage.")
    if payload.get("all_trajectories_finite") is False and not any(
        status == "numerical_divergence" for status in statuses
    ):
        raise ArtifactError("Evaluation registry claims divergence without inventory.")
    outer_record = payload.get("outer_test_identity_artifact")
    if not isinstance(outer_record, Mapping) or not {
        "path",
        "sha256",
        "outer_test_identity_hash",
    } <= set(outer_record):
        raise ArtifactError("Evaluation registry lacks its outer-test identity artifact.")
    if require_files:
        records = []
        records.extend(payload.get("model_units", []))
        records.append(outer_record)
        for group in (
            "metric_artifacts",
            "statistical_comparison_artifacts",
            "table_artifacts",
            "plot_artifacts",
            "ensemble_artifacts",
            "roster_artifacts",
            "provenance_artifacts",
        ):
            records.extend(payload.get(group, {}).values())
        for record in records:
            for prefix in ("raw_ledger", "scored_ledger", "protocol_audit"):
                path_field = f"{prefix}_path"
                hash_field = f"{prefix}_sha256"
                if path_field in record:
                    path = layout.owned_result(record[path_field])
                    if not path.is_file() or sha256_file(path) != record[hash_field]:
                        raise ArtifactError("Evaluation model-unit artifact hash mismatch.")
            if "path" in record:
                path = layout.owned_result(record["path"])
                if not path.is_file() or sha256_file(path) != record["sha256"]:
                    raise ArtifactError("Evaluation result artifact hash mismatch.")
            for prefix in ("divergence_artifact", "trajectory_terminal"):
                path_field = f"{prefix}_path"
                hash_field = f"{prefix}_sha256"
                if path_field in record:
                    path = layout.owned_result(record[path_field])
                    if (
                        not path.is_file()
                        or sha256_file(path) != record.get(hash_field)
                    ):
                        raise ArtifactError(
                            "Evaluation terminal artifact hash mismatch."
                        )
        if not layout.final_audit.is_file():
            raise ArtifactError("Final evaluation audit is missing.")
        if sha256_file(layout.final_audit) != payload["final_audit_sha256"]:
            raise ArtifactError("Final evaluation audit hash mismatch.")
        try:
            outer_payload = json.loads(
                layout.owned_result(outer_record["path"]).read_text(
                    encoding="utf-8"
                )
            )
        except (OSError, json.JSONDecodeError) as exc:
            raise ArtifactError(
                f"Outer-test identity artifact is malformed: {exc}"
            ) from exc
        outer_identity = outer_payload.get("identity")
        if (
            outer_payload.get("schema_version")
            != "scientific_outer_test_identity_v1"
            or not isinstance(outer_identity, Mapping)
            or outer_payload.get("evaluation_identity_hash")
            != payload["evaluation_identity_hash"]
            or outer_payload.get("outer_test_identity_hash")
            != outer_record["outer_test_identity_hash"]
            or outer_payload.get("outer_test_identity_hash")
            != sha256_json(outer_identity)
        ):
            raise ArtifactError(
                "Outer-test identity artifact is inconsistent with the registry."
            )
    return payload
