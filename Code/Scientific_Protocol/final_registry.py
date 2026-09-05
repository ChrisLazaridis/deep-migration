"""Immutable Plan-2 final-model registry and safe-resume validation."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Mapping

from .artifacts import ArtifactError, atomic_write_json, sha256_file, sha256_json
from .constants import FINAL_REPORTING_SEEDS, MODEL_INTERFACE_VERSION
from .final_paths import FINAL_ARTIFACT_VERSION, FinalRunLayout, _validate_relative
from .model_io import (
    FINAL_FUSION_CHECKPOINT_SCHEMA,
    completion_path_for_manifest,
    validate_model_manifest,
)
from .fusion_initialization import validate_pair_lineage
from .fusion_initialization import load_initialization
from .final_tower_bundle import load_final_tower_bundle


FINAL_REGISTRY_SCHEMA = "scientific_final_registry_v1"
TOWER_FAMILIES = ("tower_a", "tower_b", "tower_c")
PRIMARY_CONDITIONS = ("rolling", "rf_distill")


def _entry_key(family: str, condition: str | None, seed: int) -> str:
    return f"{family}:{condition or 'none'}:{int(seed)}"


def build_final_registry(
    *,
    final_run_id: str,
    plan1: Mapping[str, Any],
    entries: Iterable[Mapping[str, Any]],
    source_hashes: Mapping[str, str],
    data_hashes: Mapping[str, str],
    device: Mapping[str, Any],
) -> dict[str, Any]:
    normalized = [dict(entry) for entry in entries]
    expected = {
        _entry_key(family, None, seed)
        for family in TOWER_FAMILIES for seed in FINAL_REPORTING_SEEDS
    } | {
        _entry_key("fusion", condition, seed)
        for condition in PRIMARY_CONDITIONS for seed in FINAL_REPORTING_SEEDS
    }
    actual = set()
    for entry in normalized:
        family = str(entry.get("family", ""))
        condition = entry.get("condition")
        seed = int(entry.get("seed", -1))
        key = _entry_key(family, condition, seed)
        if key in actual or key not in expected:
            raise ArtifactError(f"Final registry has duplicate or unexpected entry: {key}")
        actual.add(key)
        required = {
            "family", "condition", "seed", "checkpoint_path", "manifest_path",
            "checkpoint_sha256", "manifest_sha256", "selected_config_hash",
            "selected_record_hash", "model_interface_version",
            "comparison_included", "seed_invariant",
            "training_history_path", "training_history_sha256",
            "training_summary_path", "training_summary_sha256",
            "scope_eligible_row_count", "training_sample_count",
        }
        if not required <= set(entry):
            raise ArtifactError(f"Final registry entry {key} is incomplete.")
        if seed not in FINAL_REPORTING_SEEDS or entry["model_interface_version"] != MODEL_INTERFACE_VERSION:
            raise ArtifactError(f"Final registry entry {key} has invalid seed/interface.")
        if entry["seed_invariant"] is not False:
            raise ArtifactError("Plan-2 neural entries must set seed_invariant=false.")
        if family == "fusion" and condition in PRIMARY_CONDITIONS and entry["comparison_included"] is not True:
            raise ArtifactError("Primary Fusion entries must be comparison-included.")
        if family == "fusion":
            fusion_required = {
                "tower_bundle_hash", "initial_student_state_hash",
                "sampler_plan_hash", "randomness_plan_hash",
                "pairing_lineage_id", "pairing_validation_status",
                "tower_bundle_manifest_path", "tower_bundle_manifest_sha256",
                "initialization_manifest_path", "initialization_manifest_sha256",
                "initial_state_path", "initial_state_sha256",
                "sampler_plan_path", "sampler_plan_sha256",
                "randomness_plan_path", "randomness_plan_sha256",
                "fusion_checkpoint_schema", "condition_reference_semantics",
            }
            if not fusion_required <= set(entry):
                raise ArtifactError(
                    f"Final Fusion entry {key} lacks explicit lineage references."
                )
            for field in (
                "tower_bundle_manifest_path", "initialization_manifest_path",
                "initial_state_path", "sampler_plan_path", "randomness_plan_path",
            ):
                _validate_relative(entry[field], label=f"{key}.{field}")
            for field in ("training_history_path", "training_summary_path"):
                _validate_relative(entry[field], label=f"{key}.{field}")
            if condition == "rolling" and entry.get("teacher_ledger_hash") is not None:
                raise ArtifactError("Rolling Fusion must have null teacher hash.")
            if (
                entry.get("fusion_checkpoint_schema")
                != FINAL_FUSION_CHECKPOINT_SCHEMA
                or entry.get("condition_reference_semantics")
                != "rolling_five_year_reference_log"
            ):
                raise ArtifactError(
                    "Final Fusion checkpoint/reference schema mismatch."
                )
            if condition == "rf_distill":
                if (
                    entry.get("teacher_ledger_hash") != plan1.get("teacher_ledger_hash")
                    or not entry.get("teacher_ledger_path")
                    or not entry.get("teacher_ledger_file_sha256")
                ):
                    raise ArtifactError("RF-distillation teacher reference mismatch.")
                _validate_relative(
                    entry["teacher_ledger_path"],
                    label=f"{key}.teacher_ledger_path",
                )
        elif family == "tower_a":
            projector_required = {
                "projector_path", "projector_sha256", "projector_schema",
            }
            if not projector_required <= set(entry):
                raise ArtifactError(
                    f"Final Tower-A entry {key} lacks projector contract."
                )
            _validate_relative(
                entry["projector_path"], label=f"{key}.projector_path",
            )
        _validate_relative(entry["checkpoint_path"], label=f"{key}.checkpoint_path")
        _validate_relative(entry["manifest_path"], label=f"{key}.manifest_path")
        for field in ("training_history_path", "training_summary_path"):
            _validate_relative(entry[field], label=f"{key}.{field}")
        if entry.get("validation_used") is not False or entry.get("test_accessed") is not False:
            raise ArtifactError(f"Final registry entry {key} records forbidden access.")
    if actual != expected:
        missing = sorted(expected - actual)
        raise ArtifactError(f"Final registry inventory is incomplete; missing {missing[:5]}")
    by_pair: dict[tuple[int, str], dict[str, Mapping[str, Any]]] = {}
    for entry in normalized:
        if entry["family"] == "fusion" and entry["condition"] in PRIMARY_CONDITIONS:
            by_pair.setdefault((int(entry["seed"]), "fusion"), {})[str(entry["condition"])] = entry
    for seed in FINAL_REPORTING_SEEDS:
        pair = by_pair[(seed, "fusion")]
        validate_pair_lineage(pair["rolling"], pair["rf_distill"])
        if pair["rolling"]["checkpoint_path"] == pair["rf_distill"]["checkpoint_path"]:
            raise ArtifactError("Paired Fusion conditions cannot share a checkpoint path.")
        if pair["rolling"]["checkpoint_sha256"] == pair["rf_distill"]["checkpoint_sha256"]:
            raise ArtifactError("Paired Fusion conditions must have distinct final state hashes.")
    return {
        "schema_version": FINAL_REGISTRY_SCHEMA,
        "artifact_version": FINAL_ARTIFACT_VERSION,
        "final_run_id": str(final_run_id),
        "plan1_protocol_root": plan1.get("protocol_root"),
        "plan1_source_tree_hash": plan1.get("plan1_source_tree_hash", plan1.get("source_tree_hash")),
        "selection_registry_hash": plan1.get("selection_registry_hash"),
        "teacher_ledger_hash": plan1.get("teacher_ledger_hash"),
        "cutoff_year": 2018,
        "expected_seeds": list(FINAL_REPORTING_SEEDS),
        "seed_invariant": False,
        "production_eligible": True,
        "test_fixture": False,
        "validation_used": False,
        "test_accessed": False,
        "source_hashes": dict(source_hashes),
        "data_hashes": dict(data_hashes),
        "device": dict(device),
        "entries": sorted(normalized, key=lambda value: (value["family"], str(value.get("condition")), int(value["seed"]))),
        "completion_status": "completed",
    }


def write_final_registry(layout: FinalRunLayout, payload: Mapping[str, Any]) -> dict[str, Any]:
    path = layout.registry_path()
    marker = layout.registry_completion_path()
    if path.exists() or marker.exists():
        if not path.exists() or not marker.exists():
            raise ArtifactError("Final registry is partially present.")
        return validate_final_registry(layout)
    atomic_write_json(path, dict(payload))
    atomic_write_json(marker, {
        "schema_version": FINAL_REGISTRY_SCHEMA,
        "completion_status": "completed",
        "registry_sha256": sha256_file(path),
    })
    return dict(payload)


def validate_final_registry(layout: FinalRunLayout, *, require_files: bool = True) -> dict[str, Any]:
    path = layout.registry_path()
    marker_path = layout.registry_completion_path()
    if not path.is_file() or not marker_path.is_file():
        raise ArtifactError("Final registry requires registry JSON and completion marker.")
    payload = json.loads(path.read_text(encoding="utf-8"))
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    if marker.get("registry_sha256") != sha256_file(path) or marker.get("completion_status") != "completed":
        raise ArtifactError("Final registry completion hash mismatch.")
    if payload.get("schema_version") != FINAL_REGISTRY_SCHEMA or payload.get("artifact_version") != FINAL_ARTIFACT_VERSION:
        raise ArtifactError("Final registry schema/version mismatch.")
    if payload.get("production_eligible") is not True or payload.get("test_fixture") is True:
        raise ArtifactError("Final registry is not production eligible.")
    if payload.get("cutoff_year") != 2018 or payload.get("expected_seeds") != list(FINAL_REPORTING_SEEDS):
        raise ArtifactError("Final registry cutoff/seed contract mismatch.")
    if payload.get("validation_used") is not False or payload.get("test_accessed") is not False:
        raise ArtifactError("Final registry records forbidden validation/test access.")
    entries = payload.get("entries", [])
    # Re-run inventory/lineage checks without rebuilding metadata.
    rebuilt = build_final_registry(
        final_run_id=payload["final_run_id"], plan1={"protocol_root": payload.get("plan1_protocol_root"), "selection_registry_hash": payload.get("selection_registry_hash"), "teacher_ledger_hash": payload.get("teacher_ledger_hash"), "source_tree_hash": payload.get("plan1_source_tree_hash")},
        entries=entries, source_hashes=payload.get("source_hashes", {}), data_hashes=payload.get("data_hashes", {}), device=payload.get("device", {}),
    )
    if sha256_json({key: value for key, value in rebuilt.items() if key != "completion_status"}) != sha256_json({key: value for key, value in payload.items() if key != "completion_status"}):
        raise ArtifactError("Final registry content is not self-consistent.")
    if require_files:
        for entry in entries:
            checkpoint = layout.owned_weights_path(entry["checkpoint_path"])
            manifest = layout.owned_results_path(entry["manifest_path"])
            validate_model_manifest(checkpoint, manifest, completion_path_for_manifest(manifest))
            if sha256_file(checkpoint) != entry["checkpoint_sha256"] or sha256_file(manifest) != entry["manifest_sha256"]:
                raise ArtifactError(f"Final registry artifact hash mismatch: {entry['family']}:{entry['seed']}")
            manifest_payload = validate_model_manifest(
                checkpoint, manifest, completion_path_for_manifest(manifest)
            )
            for field in (
                "tower_bundle_hash", "initial_student_state_hash",
                "sampler_plan_hash", "randomness_plan_hash",
                "pairing_lineage_id", "teacher_ledger_hash",
                "fusion_checkpoint_schema", "condition_reference_semantics",
                "training_history_path", "training_history_sha256",
                "training_summary_path", "training_summary_sha256",
                "scope_eligible_row_count", "training_sample_count",
            ):
                if entry.get(field) != manifest_payload.get(field):
                    raise ArtifactError(
                        f"Final registry/manifest mismatch in {field}."
                    )
            if entry["family"] == "tower_a":
                projector = layout.owned_weights_path(entry["projector_path"])
                if (
                    sha256_file(projector) != entry["projector_sha256"]
                    or entry.get("projector_schema")
                    != manifest_payload.get("projector_schema")
                    or entry.get("projector_sha256")
                    != manifest_payload.get("projector_sha256")
                ):
                    raise ArtifactError(
                        "Final registry Tower-A projector mismatch."
                    )
            if entry["family"] != "fusion":
                continue
            reference_fields = (
                ("tower_bundle_manifest", "tower_bundle_manifest_path"),
                ("initialization_manifest", "initialization_manifest_path"),
                ("initial_state", "initial_state_path"),
                ("sampler_plan", "sampler_plan_path"),
                ("randomness_plan", "randomness_plan_path"),
            )
            for prefix, path_field in reference_fields:
                path = layout.owned_weights_path(entry[path_field])
                if sha256_file(path) != entry[f"{prefix}_sha256"]:
                    raise ArtifactError(
                        f"Final registry reference hash mismatch: {prefix}."
                    )
            bundle = load_final_tower_bundle(
                layout.owned_weights_path(entry["tower_bundle_manifest_path"]),
                weights_root=layout.weights_root,
                results_root=layout.results_root,
            )
            if bundle["bundle_hash"] != entry["tower_bundle_hash"]:
                raise ArtifactError("Final registry TowerStateBundle hash mismatch.")
            init_manifest = layout.owned_weights_path(
                entry["initialization_manifest_path"]
            )
            initialization = load_initialization(init_manifest.parent)
            for field in (
                "initial_student_state_hash", "tower_bundle_hash",
                "sampler_plan_hash", "randomness_plan_hash",
                "pairing_lineage_id",
            ):
                if initialization.get(field) != entry.get(field):
                    raise ArtifactError(
                        f"Final registry initialization mismatch in {field}."
                    )
            if entry["condition"] == "rf_distill":
                teacher = (
                    Path(payload["plan1_protocol_root"])
                    / entry["teacher_ledger_path"]
                ).resolve()
                try:
                    teacher.relative_to(
                        Path(payload["plan1_protocol_root"]).resolve()
                    )
                except ValueError as exc:
                    raise ArtifactError("Teacher reference escapes Plan-1 root.") from exc
                if sha256_file(teacher) != entry["teacher_ledger_file_sha256"]:
                    raise ArtifactError("RF teacher ledger file hash mismatch.")
    return payload


def audit_partial_run(layout: FinalRunLayout) -> dict[str, Any]:
    """Audit completed units only; never resumes or creates output."""
    result = {"final_run_id": layout.final_run_id, "completed_units": [], "invalid_units": [], "registry_valid": False}
    for manifest in sorted(layout.manifests_root.rglob("*.json")) if layout.manifests_root.exists() else ():
        if manifest.name in {"final_model_registry.json", "COMPLETED.json"} or manifest.name.endswith(".COMPLETED.json"):
            continue
        marker = manifest.parent / "COMPLETED.json"
        try:
            payload = json.loads(manifest.read_text(encoding="utf-8"))
            family = payload.get("family")
            seed = int(payload.get("seed"))
            if family == "fusion":
                checkpoint = layout.fusion_checkpoint(seed, payload.get("condition"))
            else:
                checkpoint = layout.tower_checkpoint(seed, family)
            validate_model_manifest(checkpoint, manifest, completion_path_for_manifest(manifest))
            result["completed_units"].append(str(manifest.relative_to(layout.results_root)))
        except Exception as exc:  # audit reports all bad units instead of continuing them
            result["invalid_units"].append({"path": str(manifest), "error": str(exc)})
    if layout.registry_path().exists() and layout.registry_completion_path().exists():
        try:
            validate_final_registry(layout)
            result["registry_valid"] = True
        except Exception as exc:
            result["registry_error"] = str(exc)
    return result


def build_bounded_fixture_registry(
    *,
    seed: int,
    entries: Iterable[Mapping[str, Any]],
    tower_bundle_hash: str,
) -> dict[str, Any]:
    """Construct a one-seed real-artifact registry for bounded smoke only.

    This intentionally cannot satisfy or publish the production five-seed
    inventory and must never receive a production completion marker.
    """
    if int(seed) not in FINAL_REPORTING_SEEDS:
        raise ArtifactError("Fixture registry seed must retain a final-seed role.")
    normalized = [dict(entry) for entry in entries]
    expected = {
        _entry_key(family, None, seed) for family in TOWER_FAMILIES
    } | {
        _entry_key("fusion", condition, seed) for condition in PRIMARY_CONDITIONS
    }
    actual = {
        _entry_key(entry.get("family"), entry.get("condition"), entry.get("seed"))
        for entry in normalized
    }
    if actual != expected:
        raise ArtifactError("Bounded fixture registry inventory is incomplete.")
    fusion = {
        entry["condition"]: entry
        for entry in normalized if entry["family"] == "fusion"
    }
    validate_pair_lineage(fusion["rolling"], fusion["rf_distill"])
    if any(
        entry.get("validation_used") is not False
        or entry.get("test_accessed") is not False
        for entry in normalized
    ):
        raise ArtifactError("Bounded fixture registry records forbidden access.")
    if any(
        entry["family"] == "fusion"
        and entry.get("tower_bundle_hash") != tower_bundle_hash
        for entry in normalized
    ):
        raise ArtifactError("Bounded fixture registry TowerStateBundle mismatch.")
    return {
        "schema_version": "scientific_final_fixture_registry_v1",
        "artifact_version": FINAL_ARTIFACT_VERSION,
        "expected_seeds": [int(seed)],
        "entries": sorted(
            normalized,
            key=lambda value: (
                value["family"], str(value.get("condition")), int(value["seed"])
            ),
        ),
        "production_eligible": False,
        "test_fixture": True,
        "validation_used": False,
        "test_accessed": False,
        "completion_status": "bounded_smoke_only",
    }
