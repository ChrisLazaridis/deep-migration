"""Immutable Plan-3 comparison/ablation registry construction and validation."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Mapping

from Scientific_Protocol.artifacts import ArtifactError, sha256_file, sha256_json

from .contracts import (
    COMPARISON_REGISTRY_SCHEMA,
    COMPARISON_STAGE_REGISTRY_SCHEMA,
    FINAL_SEEDS,
    KNOCKOUT_CONDITIONS,
    KNOCKOUT_TOWERS,
    PARENT_FUSION_CONDITIONS,
    comparison_identities,
    exact_roster_hash,
    knockout_roster,
    parent_fusion_identities,
)
from .io import (
    publish_registry,
    validate_registry,
    validate_unit_manifest,
)
from .paths import ComparisonRunLayout


def _feature_manifest_record(
    record: Mapping[str, Any],
    comparison_entries: Iterable[Mapping[str, Any]],
) -> dict[str, str]:
    value = dict(record)
    if set(value) != {"path", "sha256", "feature_hash"}:
        raise ArtifactError("Comparison feature-manifest record is incomplete.")
    path = Path(str(value["path"]))
    if path.is_absolute() or ".." in path.parts:
        raise ArtifactError("Comparison feature-manifest path is unsafe.")
    for field in ("sha256", "feature_hash"):
        if not isinstance(value[field], str) or len(value[field]) != 64:
            raise ArtifactError(
                f"Comparison feature-manifest {field} is malformed."
            )
    entries = list(comparison_entries)
    feature_hashes = {
        str(entry.get("feature_hash")) for entry in entries
    }
    if entries and feature_hashes != {value["feature_hash"]}:
        raise ArtifactError(
            "Comparison entries and serialized feature manifest disagree."
        )
    return {
        "path": path.as_posix(),
        "sha256": value["sha256"],
        "feature_hash": value["feature_hash"],
    }


def model_entry_from_manifest(
    *,
    manifest: Mapping[str, Any],
    checkpoint_path: Path,
    manifest_path: Path,
    log_path: Path,
    layout: ComparisonRunLayout,
) -> dict[str, Any]:
    if not log_path.is_file():
        raise ArtifactError("Completed comparison model lacks its training log.")
    payload = dict(manifest)
    return {
        "model_identity": (
            f"{payload['family']}:{payload['condition']}:"
            f"{'deterministic' if payload.get('seed') is None else int(payload['seed'])}"
        ),
        "artifact_owner": "plan3",
        "family": payload["family"],
        "condition": payload["condition"],
        "seed": payload.get("seed"),
        "seed_invariant": payload["seed_invariant"],
        "n_runs": payload["n_runs"],
        "checkpoint_path": checkpoint_path.resolve().relative_to(
            layout.weights_root.resolve()
        ).as_posix(),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "manifest_path": manifest_path.resolve().relative_to(
            layout.results_root.resolve()
        ).as_posix(),
        "manifest_sha256": sha256_file(manifest_path),
        "training_log_path": log_path.resolve().relative_to(
            layout.results_root.resolve()
        ).as_posix(),
        "training_log_sha256": sha256_file(log_path),
        "selected_config_hash": payload["selected_config_hash"],
        "selected_record_hash": payload["selected_record_hash"],
        "selected_artifact_hash": payload["selected_artifact_hash"],
        "final_epoch_budget": payload["final_epoch_budget"],
        "feature_hash": payload["feature_hash"],
        "comparison_included": payload["comparison_included"],
        "ablation_included": payload["ablation_included"],
        "production_eligible": payload["production_eligible"],
        "test_fixture": payload["test_fixture"],
        "run_identity_hash": payload["run_identity_hash"],
        "completion_status": payload["completion_status"],
    }


def parent_entry_from_plan2(
    entry: Mapping[str, Any],
    *,
    plan2_registry_hash: str,
    manifest_payload: Mapping[str, Any],
) -> dict[str, Any]:
    condition = str(entry.get("condition"))
    seed = int(entry.get("seed", -1))
    if condition not in PARENT_FUSION_CONDITIONS or seed not in FINAL_SEEDS:
        raise ArtifactError("Cannot import a non-principal Plan-2 Fusion entry.")
    if (
        manifest_payload.get("family") != "fusion"
        or manifest_payload.get("condition") != condition
        or int(manifest_payload.get("seed", -1)) != seed
        or manifest_payload.get("checkpoint_sha256") != entry.get("checkpoint_sha256")
    ):
        raise ArtifactError("Plan-2 parent manifest/registry identity mismatch.")
    return {
        "model_identity": f"fusion:{condition}:{seed}",
        "artifact_owner": "plan2",
        "family": "fusion",
        "condition": condition,
        "seed": seed,
        "seed_invariant": False,
        "n_runs": 1,
        "checkpoint_path": str(entry["checkpoint_path"]),
        "checkpoint_sha256": str(entry["checkpoint_sha256"]),
        "manifest_path": str(entry["manifest_path"]),
        "manifest_sha256": str(entry["manifest_sha256"]),
        "training_log_path": str(entry["training_history_path"]),
        "training_log_sha256": str(entry["training_history_sha256"]),
        "selected_config_hash": str(entry["selected_config_hash"]),
        "selected_record_hash": str(entry["selected_record_hash"]),
        "selected_artifact_hash": manifest_payload.get("selected_artifact_hash"),
        "final_epoch_budget": int(manifest_payload["post_burn_in_epochs"]),
        "feature_hash": str(manifest_payload["preprocessor_hash"]),
        "comparison_included": True,
        "ablation_included": False,
        "production_eligible": True,
        "test_fixture": False,
        "run_identity_hash": plan2_registry_hash,
        "pairing_lineage_id": str(entry["pairing_lineage_id"]),
        "tower_bundle_hash": str(entry["tower_bundle_hash"]),
        "initial_student_state_hash": str(entry["initial_student_state_hash"]),
        "sampler_plan_hash": str(entry["sampler_plan_hash"]),
        "randomness_plan_hash": str(entry["randomness_plan_hash"]),
        "teacher_ledger_hash": entry.get("teacher_ledger_hash"),
        "parent_plan2_registry_hash": plan2_registry_hash,
        "completion_status": "completed",
    }


def knockout_entry_from_manifest(
    *,
    manifest: Mapping[str, Any],
    checkpoint_path: Path,
    manifest_path: Path,
    log_path: Path,
    layout: ComparisonRunLayout,
) -> dict[str, Any]:
    """Build a registry entry for a structurally ablated Fusion fit.

    Args:
        manifest: Completed knockout manifest with active Tower and lineage data.
        checkpoint_path: Absolute path to the completed model checkpoint.
        manifest_path: Absolute path to its completion manifest.
        log_path: Absolute path to its training history.
        layout: Comparison layout that owns all three artifacts.

    Returns:
        Registry-safe artifact and structural contract fields.

    Raises:
        ArtifactError: If the manifest or condition identity is incomplete.
    """
    payload = dict(manifest)
    required = {
        "family",
        "condition",
        "seed",
        "parent_condition",
        "representation_knockout_component",
        "selected_config_hash",
        "selected_record_hash",
        "final_epoch_budget",
        "feature_hash",
        "pairing_lineage_id",
        "ablation_pairing_lineage_id",
        "parent_pairing_lineage_id",
        "active_towers",
        "tower_bundle_hash",
        "initial_student_state_hash",
        "sampler_plan_hash",
        "randomness_plan_hash",
        "checkpoint_sha256",
    }
    missing = sorted(required - set(payload))
    if missing:
        raise ArtifactError(f"Knockout manifest is incomplete: {missing}")
    parent = str(payload["parent_condition"])
    tower = str(payload["representation_knockout_component"])
    seed = int(payload["seed"])
    condition = f"{parent}_knockout_{tower}"
    if payload["condition"] != condition or condition not in KNOCKOUT_CONDITIONS:
        raise ArtifactError("Knockout condition/tower identity mismatch.")
    return {
        "model_identity": f"fusion:{condition}:{seed}",
        "artifact_owner": "plan3",
        "family": "fusion",
        "condition": condition,
        "seed": seed,
        "seed_invariant": False,
        "n_runs": 1,
        "checkpoint_path": checkpoint_path.resolve().relative_to(
            layout.weights_root.resolve()
        ).as_posix(),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "manifest_path": manifest_path.resolve().relative_to(
            layout.results_root.resolve()
        ).as_posix(),
        "manifest_sha256": sha256_file(manifest_path),
        "training_log_path": log_path.resolve().relative_to(
            layout.results_root.resolve()
        ).as_posix(),
        "training_log_sha256": sha256_file(log_path),
        "selected_config_hash": payload["selected_config_hash"],
        "selected_record_hash": payload["selected_record_hash"],
        "selected_artifact_hash": payload.get("selected_artifact_hash"),
        "final_epoch_budget": int(payload["final_epoch_budget"]),
        "feature_hash": payload["feature_hash"],
        "comparison_included": True,
        "ablation_included": True,
        "production_eligible": True,
        "test_fixture": False,
        "run_identity_hash": payload["run_identity_hash"],
        "parent_condition": parent,
        "parent_model_identity": payload["parent_model_identity"],
        "representation_knockout_component": tower,
        "representation_knockout_semantics": "tower_absent_from_model",
        "active_towers": list(payload["active_towers"]),
        "parent_pairing_lineage_id": payload["parent_pairing_lineage_id"],
        "pairing_lineage_id": payload["pairing_lineage_id"],
        "ablation_pairing_lineage_id": payload["ablation_pairing_lineage_id"],
        "tower_bundle_hash": payload["tower_bundle_hash"],
        "initial_student_state_hash": payload["initial_student_state_hash"],
        "sampler_plan_hash": payload["sampler_plan_hash"],
        "randomness_plan_hash": payload["randomness_plan_hash"],
        "teacher_ledger_hash": payload.get("teacher_ledger_hash"),
        "completion_status": "completed",
    }


def build_stage_registry(
    *,
    comparison_run_id: str,
    run_identity_hash: str,
    intake_identity: Mapping[str, Any],
    comparison_feature_manifest: Mapping[str, Any],
    entries: Iterable[Mapping[str, Any]],
    comparison_boundary_payload: Mapping[str, Any],
    comparison_boundary_hash: str,
) -> dict[str, Any]:
    normalized = [dict(value) for value in entries]
    expected = {identity.key for identity in comparison_identities()}
    actual = {str(value.get("model_identity")) for value in normalized}
    if actual != expected or len(normalized) != len(expected):
        raise ArtifactError(
            "Comparison stage registry must contain the exact 20 stochastic fits "
            "and one deterministic GM fit."
        )
    _validate_entries(normalized, stage=True)
    feature_record = _feature_manifest_record(
        comparison_feature_manifest, normalized
    )
    if not isinstance(comparison_boundary_payload, Mapping):
        raise ArtifactError("Comparison boundary payload is malformed.")

    boundary_payload = dict(comparison_boundary_payload)

    if (
        boundary_payload.get("schema_version")
        != "scientific_comparison_boundary_v1"
        or boundary_payload.get("outer_test_access_assertion") is not False
    ):
        raise ArtifactError("Comparison boundary payload is not canonical.")

    if (
        not isinstance(comparison_boundary_hash, str)
        or len(comparison_boundary_hash) != 64
        or sha256_json(boundary_payload) != comparison_boundary_hash
    ):
        raise ArtifactError("Comparison boundary hash mismatch.")
    return {
        "schema_version": COMPARISON_STAGE_REGISTRY_SCHEMA,
        "protocol_version": "scientific_comparisons_v1",
        "comparison_run_id": comparison_run_id,
        "run_identity_hash": run_identity_hash,
        "intake_identity": dict(intake_identity),
        "comparison_feature_manifest": feature_record,
        "roster_hash": exact_roster_hash(),
        "entries": sorted(normalized, key=lambda row: row["model_identity"]),
        "comparison_training_fit_count": 21,
        "stochastic_fit_count": 20,
        "deterministic_fit_count": 1,
        "outer_test_accessed": False,
        "production_eligible": True,
        "evaluation_eligible": False,
        "comparison_boundary_payload": boundary_payload,
        "comparison_boundary_hash": comparison_boundary_hash,
        "test_fixture": False,
        "completion_status": "completed",
    }


def structural_knockout_lineage(parent: Mapping[str, Any], knockout: Mapping[str, Any]) -> str:
    """Compute the existing registry lineage for a fitted structural knockout.

    Args:
        parent: Principal Fusion record with its model and pairing identities.
        knockout: Reduced model record with its component and initialization.

    Returns:
        The canonical identifier binding the reduced fit to its parent.
    """
    return sha256_json({
        "parent_pairing_lineage_id": parent["pairing_lineage_id"],
        "parent_model_identity": parent["model_identity"],
        "representation_knockout_component": knockout["representation_knockout_component"],
        "ablation_pairing_lineage_id": knockout["pairing_lineage_id"],
        "initial_student_state_hash": knockout["initial_student_state_hash"],
    })


def validate_structural_knockout_pair(parent: Mapping[str, Any], knockout: Mapping[str, Any]) -> None:
    """Validate the common experimental inputs and separate fitted lineage.

    Args:
        parent: Principal Fusion registry entry.
        knockout: Structural B or C knockout registry entry.

    Raises:
        ArtifactError: If the topology, shared inputs, or pairing identity is invalid.
    """
    # 1. Match the fixed study design while allowing a different student topology.
    for field in (
        "selected_config_hash", "final_epoch_budget", "feature_hash",
        "tower_bundle_hash", "sampler_plan_hash", "randomness_plan_hash", "teacher_ledger_hash",
    ):
        if knockout.get(field) != parent.get(field) or (field != "teacher_ledger_hash" and not parent.get(field)):
            raise ArtifactError(f"Knockout {knockout.get('model_identity')} differs from parent in {field}.")

    # 2. Require the exact retained inventory and the canonical parent link.
    component = knockout.get("representation_knockout_component")
    expected_active = [family for family in ("tower_a", "tower_b", "tower_c") if family != component]
    if (
        component not in KNOCKOUT_TOWERS
        or knockout.get("parent_model_identity") != parent.get("model_identity")
        or knockout.get("parent_condition") != parent.get("condition")
        or knockout.get("representation_knockout_semantics") != "tower_absent_from_model"
        or knockout.get("active_towers") != expected_active
        or not parent.get("pairing_lineage_id")
        or knockout.get("parent_pairing_lineage_id") != parent["pairing_lineage_id"]
        or not knockout.get("initial_student_state_hash")
        or not knockout.get("pairing_lineage_id")
    ):
        raise ArtifactError("Knockout structural or parent pairing contract is invalid.")
    if knockout.get("ablation_pairing_lineage_id") != structural_knockout_lineage(parent, knockout):
        raise ArtifactError("Knockout ablation-pairing lineage is not canonical.")


def build_final_registry(
    *,
    comparison_run_id: str,
    run_identity_hash: str,
    knockout_run_identity_hash: str | None = None,
    intake_identity: Mapping[str, Any],
    comparison_feature_manifest: Mapping[str, Any],
    comparison_entries: Iterable[Mapping[str, Any]],
    parent_entries: Iterable[Mapping[str, Any]],
    knockout_entries: Iterable[Mapping[str, Any]],
) -> dict[str, Any]:
    """Validate and assemble comparison, parent and structural knockout fits.

    Args:
        comparison_run_id: Frozen Plan-3 comparison run identifier.
        run_identity_hash: Identity shared by the comparison stage.
        knockout_run_identity_hash: Optional distinct knockout-stage identity.
        intake_identity: Provenance identity of Plan-1, Plan-2 and Plan-3 inputs.
        comparison_feature_manifest: Serialized feature artifact descriptor.
        comparison_entries: Completed Plan-3 baseline model entries.
        parent_entries: Completed principal Fusion model entries from Plan 2.
        knockout_entries: Completed structurally ablated Fusion entries.

    Returns:
        Complete final comparison registry payload.

    Raises:
        ArtifactError: If inventories, pairing or ablation contracts disagree.
    """
    models = [dict(value) for value in comparison_entries]
    parents = [dict(value) for value in parent_entries]
    knockouts = [dict(value) for value in knockout_entries]
    expected_models = {identity.key for identity in comparison_identities()}
    expected_parents = {identity.key for identity in parent_fusion_identities()}
    expected_knockouts = {identity.key for identity in knockout_roster()}
    if {value.get("model_identity") for value in models} != expected_models:
        raise ArtifactError("Final registry comparison-model inventory mismatch.")
    if {value.get("model_identity") for value in parents} != expected_parents:
        raise ArtifactError("Final registry Plan-2 parent inventory mismatch.")
    declared_knockouts = {value.get("model_identity") for value in knockouts}
    if (
        len(declared_knockouts) != len(knockouts)
        or not declared_knockouts <= expected_knockouts
    ):
        raise ArtifactError("Final registry has an invalid declared knockout inventory.")
    _validate_entries(models, stage=True)
    _validate_entries(parents, stage=False)
    _validate_entries(knockouts, stage=False)
    feature_record = _feature_manifest_record(
        comparison_feature_manifest, models
    )
    parent_by_key = {
        (value["condition"], int(value["seed"])): value for value in parents
    }
    for knockout in knockouts:
        parent = parent_by_key[
            (knockout["parent_condition"], int(knockout["seed"]))
        ]
        validate_structural_knockout_pair(parent, knockout)
    all_entries = sorted(
        [*parents, *models, *knockouts], key=lambda row: row["model_identity"]
    )
    knockout_hash = (
        str(knockout_run_identity_hash)
        if knockout_run_identity_hash is not None
        else str(run_identity_hash)
    )
    return {
        "schema_version": COMPARISON_REGISTRY_SCHEMA,
        "protocol_version": "scientific_comparisons_v1",
        "comparison_run_id": comparison_run_id,
        "run_identity_hash": run_identity_hash,
        "comparison_run_identity_hash": run_identity_hash,
        "knockout_run_identity_hash": knockout_hash,
        "intake_identity": dict(intake_identity),
        "comparison_feature_manifest": feature_record,
        "roster_hash": sha256_json(
            {
                "required_learned": exact_roster_hash(),
                "declared_knockouts": sorted(declared_knockouts),
            }
        ),
        "entries": all_entries,
        "principal_parent_count": 10,
        "comparison_training_fit_count": 21,
        "representation_knockout_fit_count": len(knockouts),
        "outer_test_accessed": False,
        "production_eligible": True,
        "evaluation_eligible": True,
        "test_fixture": False,
        "completion_status": "completed",
    }


def _validate_entries(entries: list[dict[str, Any]], *, stage: bool) -> None:
    identities: set[str] = set()
    for entry in entries:
        identity = str(entry.get("model_identity", ""))
        if not identity or identity in identities:
            raise ArtifactError("Registry contains a missing/duplicate model identity.")
        identities.add(identity)
        required = {
            "artifact_owner",
            "family",
            "condition",
            "seed",
            "seed_invariant",
            "checkpoint_path",
            "checkpoint_sha256",
            "manifest_path",
            "manifest_sha256",
            "training_log_path",
            "training_log_sha256",
            "selected_config_hash",
            "selected_record_hash",
            "final_epoch_budget",
            "feature_hash",
            "comparison_included",
            "ablation_included",
            "production_eligible",
            "test_fixture",
            "completion_status",
        }
        if not required <= set(entry):
            raise ArtifactError(f"Registry entry {identity} is incomplete.")
        if (
            entry["production_eligible"] is not True
            or entry["test_fixture"] is True
            or entry["completion_status"] != "completed"
        ):
            raise ArtifactError(f"Registry entry {identity} is not production-complete.")
        if entry["family"] == "gm_large":
            if entry["seed"] is not None or entry["seed_invariant"] is not True:
                raise ArtifactError("GM-Large must be one seed-invariant entry.")
        else:
            if int(entry["seed"]) not in FINAL_SEEDS or entry["seed_invariant"] is not False:
                raise ArtifactError(f"Registry entry {identity} has an invalid seed.")
        for field in (
            "checkpoint_path",
            "manifest_path",
            "training_log_path",
        ):
            path = Path(str(entry[field]))
            if path.is_absolute() or ".." in path.parts:
                raise ArtifactError(f"Registry entry {identity} has an unsafe {field}.")
        for field in (
            "checkpoint_sha256",
            "manifest_sha256",
            "training_log_sha256",
        ):
            if not isinstance(entry[field], str) or len(entry[field]) != 64:
                raise ArtifactError(f"Registry entry {identity} has a malformed {field}.")
        if stage and entry["artifact_owner"] != "plan3":
            raise ArtifactError("Comparison stage registry may contain only Plan-3 fits.")


def publish_stage_registry(
    layout: ComparisonRunLayout, payload: Mapping[str, Any]
) -> dict[str, Any]:
    return publish_registry(
        layout.stage_registry,
        layout.stage_completion,
        payload,
        production=True,
    )


def publish_final_registry(
    layout: ComparisonRunLayout, payload: Mapping[str, Any]
) -> dict[str, Any]:
    return publish_registry(
        layout.final_registry,
        layout.final_completion,
        payload,
        production=True,
    )


def _validate_plan3_files(
    layout: ComparisonRunLayout, entries: Iterable[Mapping[str, Any]]
) -> None:
    for entry in entries:
        if entry.get("artifact_owner") != "plan3":
            continue
        checkpoint = layout.owned_weight(entry["checkpoint_path"])
        manifest = layout.owned_result(entry["manifest_path"])
        log = layout.owned_result(entry["training_log_path"])
        payload = validate_unit_manifest(
            checkpoint_path=checkpoint, manifest_path=manifest
        )
        if (
            sha256_file(checkpoint) != entry["checkpoint_sha256"]
            or sha256_file(manifest) != entry["manifest_sha256"]
            or not log.is_file()
            or sha256_file(log) != entry["training_log_sha256"]
            or payload.get("run_identity_hash") != entry.get("run_identity_hash")
        ):
            raise ArtifactError(
                f"Registry artifact hash/identity mismatch: {entry['model_identity']}."
            )


def _validate_feature_manifest_file(
    layout: ComparisonRunLayout, record: Mapping[str, Any]
) -> None:
    normalized = _feature_manifest_record(record, ())
    path = layout.owned_result(normalized["path"])
    if not path.is_file() or sha256_file(path) != normalized["sha256"]:
        raise ArtifactError("Comparison feature-manifest hash mismatch.")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactError(
            f"Malformed comparison feature manifest: {exc}"
        ) from exc
    if (
        payload.get("schema_version")
        != "scientific_comparison_feature_bundle_v1"
        or payload.get("feature_hash") != normalized["feature_hash"]
        or payload.get("cutoff_year") != 2018
        or payload.get("production_eligible") is not True
        or payload.get("evaluation_eligible") is not True
        or payload.get("test_fixture") is True
        or payload.get("outer_test_accessed") is not False
    ):
        raise ArtifactError("Comparison feature manifest is not frozen production input.")


def validate_stage_registry(
    layout: ComparisonRunLayout, *, require_files: bool = True
) -> dict[str, Any]:
    payload = validate_registry(
        layout.stage_registry, layout.stage_completion, production=True
    )
    if payload.get("schema_version") != COMPARISON_STAGE_REGISTRY_SCHEMA:
        raise ArtifactError("Comparison stage registry schema mismatch.")
    rebuilt = build_stage_registry(
        comparison_run_id=payload["comparison_run_id"],
        run_identity_hash=payload["run_identity_hash"],
        intake_identity=payload["intake_identity"],
        comparison_feature_manifest=payload["comparison_feature_manifest"],
        comparison_boundary_payload=payload.get("comparison_boundary_payload"),
        comparison_boundary_hash=payload.get("comparison_boundary_hash"),
        entries=payload["entries"],
    )
    if rebuilt != payload:
        raise ArtifactError("Comparison stage registry is not self-consistent.")
    if require_files:
        _validate_plan3_files(layout, payload["entries"])
        _validate_feature_manifest_file(
            layout, payload["comparison_feature_manifest"]
        )
    return payload


def validate_final_comparison_registry(
    layout: ComparisonRunLayout,
    *,
    expected_plan2_registry_hash: str | None = None,
    require_files: bool = True,
) -> dict[str, Any]:
    payload = validate_registry(
        layout.final_registry, layout.final_completion, production=True
    )
    if payload.get("schema_version") != COMPARISON_REGISTRY_SCHEMA:
        raise ArtifactError("Final comparison registry schema mismatch.")
    entries = payload.get("entries", [])
    models = [
        value
        for value in entries
        if value["artifact_owner"] == "plan3"
        and value["family"] != "fusion"
    ]
    parents = [
        value for value in entries if value["artifact_owner"] == "plan2"
    ]
    knockouts = [
        value
        for value in entries
        if value["artifact_owner"] == "plan3"
        and value["family"] == "fusion"
    ]
    rebuilt = build_final_registry(
        comparison_run_id=payload["comparison_run_id"],
        run_identity_hash=payload["run_identity_hash"],
        knockout_run_identity_hash=payload.get("knockout_run_identity_hash"),
        intake_identity=payload["intake_identity"],
        comparison_feature_manifest=payload["comparison_feature_manifest"],
        comparison_entries=models,
        parent_entries=parents,
        knockout_entries=knockouts,
    )
    if rebuilt != payload:
        raise ArtifactError("Final comparison registry is not self-consistent.")
    plan2_hash = payload["intake_identity"].get("plan2_final_registry_hash")
    if expected_plan2_registry_hash is not None and plan2_hash != expected_plan2_registry_hash:
        raise ArtifactError("Final comparison registry points to a different Plan-2 registry.")
    if require_files:
        _validate_plan3_files(layout, entries)
        _validate_feature_manifest_file(
            layout, payload["comparison_feature_manifest"]
        )
    return payload
