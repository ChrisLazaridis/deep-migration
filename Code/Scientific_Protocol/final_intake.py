"""Strict Plan-1 intake gate for Plan-2 final training.

Validation is pure/read-only.  It must complete before a final output root is
created.  The abandoned Plan-1 run identified during this implementation is
explicitly rejected so it cannot become an accidental authority.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from .artifacts import ArtifactError, sha256_file, sha256_json
from .constants import FINAL_REPORTING_SEEDS, MODEL_INTERFACE_VERSION, PROTOCOL_ID, SCHEMA_VERSION
from .manifest import validate_protocol_manifest
from .protocol_paths import resolve_protocol_artifact
from .registry import validate_selection_registry
from .teacher_ledger import validate_teacher_ledger


ABANDONED_PLAN1_RUN_IDS = frozenset({"plan1_oecd_pretest_prod_20260724"})
FINAL_INTAKE_SCHEMA = "scientific_final_intake_v1"


@dataclass(frozen=True)
class ValidatedPlan1Inputs:
    protocol_root: Path
    protocol_manifest: Mapping[str, Any]
    selection_registry_path: Path
    selection_registry: Mapping[str, Any]
    teacher_root: Path
    teacher_manifest: Mapping[str, Any]
    plan1_source_tree_hash: str
    node_universe_hash: str
    selection_registry_hash: str
    teacher_ledger_hash: str


def _reject_fixture(value: Any, *, where: str) -> None:
    if isinstance(value, Mapping):
        if value.get("test_fixture") is True or value.get("fixture_schema_version"):
            raise ArtifactError(f"Production Plan-2 intake rejects test fixture at {where}.")
        if value.get("production_eligible") is False:
            raise ArtifactError(f"Production Plan-2 intake rejects non-production artifact at {where}.")
        for key, item in value.items():
            _reject_fixture(item, where=f"{where}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _reject_fixture(item, where=f"{where}[{index}]")


def _require_relative(path_value: Any, *, where: str) -> str:
    path = Path(str(path_value))
    if path.is_absolute() or ".." in path.parts:
        raise ArtifactError(f"{where} must be protocol-root-relative without traversal.")
    return path.as_posix()


def _validate_closed_fields(value: Mapping[str, Any], allowed: set[str], *, where: str) -> None:
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ArtifactError(f"{where} contains unknown fields: {unknown}")


def validate_plan1_inputs(
    protocol_root: Path | str,
    *,
    selection_registry_path: Path | str | None = None,
    expected_source_tree_hash: str | None = None,
    expected_node_universe_hash: str | None = None,
) -> ValidatedPlan1Inputs:
    """Validate all immutable Plan-1 dependencies, with no output creation."""
    root = Path(protocol_root).expanduser().resolve()
    if root.name in ABANDONED_PLAN1_RUN_IDS:
        raise ArtifactError(f"Plan-1 run {root.name!r} is explicitly abandoned and untrusted.")
    if not root.is_dir():
        raise ArtifactError(f"Plan-1 protocol root is missing: {root}")
    manifest = validate_protocol_manifest(root / "PROTOCOL_MANIFEST.json")
    marker = root / "PROTOCOL_MANIFEST.sha256"
    if not marker.is_file() or json.loads(marker.read_text(encoding="utf-8")).get("sha256") != sha256_file(root / "PROTOCOL_MANIFEST.json"):
        raise ArtifactError("Plan-1 protocol manifest sidecar hash is missing or stale.")
    if int(manifest.get("max_allowed_year", 2018)) != 2018:
        raise ArtifactError("Plan-1 protocol is not the through-2018 contract.")
    if expected_source_tree_hash is not None and manifest.get("source_tree_hash") != expected_source_tree_hash:
        raise ArtifactError("Plan-1 source-tree hash differs from requested final run.")
    if expected_node_universe_hash is not None and manifest.get("node_universe_hash") != expected_node_universe_hash:
        raise ArtifactError("Plan-1 node-universe hash differs from requested final run.")

    registry_path = Path(selection_registry_path).expanduser().resolve() if selection_registry_path else root / "selection" / "selection_registry.json"
    try:
        registry_path.relative_to(root)
    except ValueError as exc:
        raise ArtifactError("Selection registry must be owned by the Plan-1 protocol root.") from exc
    if not registry_path.is_file():
        raise ArtifactError(f"Missing completed Plan-1 selection registry: {registry_path}")
    registry_marker = registry_path.parent / "COMPLETED.json"
    if not registry_marker.is_file():
        raise ArtifactError("Plan-1 selection registry completion marker is missing.")
    registry = validate_selection_registry(registry_path)
    _reject_fixture(registry, where="selection_registry")
    allowed_registry_fields = {
        "schema_version", "protocol_version", "created_at_utc", "producer_command",
        "git_commit_or_tree_hash", "source_hashes", "data_hashes", "fold_hash",
        "completion_status", "status", "selected_configurations", "teacher_ledger",
        "registry_hash_policy", "production_eligible", "test_fixture", "run_id",
    }
    _validate_closed_fields(registry, allowed_registry_fields, where="selection_registry")
    if registry.get("production_eligible") is not True or registry.get("test_fixture") is True:
        raise ArtifactError("Plan-2 requires an explicitly production-eligible Plan-1 registry.")
    configs = registry.get("selected_configurations", {})
    for family, config in configs.items():
        if config.get("production_eligible") is not True or config.get("test_fixture") is True:
            raise ArtifactError(f"Selected configuration {family} is not explicitly production-eligible.")
        if config.get("model_interface_version", MODEL_INTERFACE_VERSION) != MODEL_INTERFACE_VERSION:
            raise ArtifactError(f"Selected configuration {family} model-interface version mismatch.")
        if config.get("selected_seed") is not None or config.get("seed_manifest", {}).get("selected_seed") is not None:
            raise ArtifactError(f"Selected configuration {family} selected a seed.")
        _reject_fixture(config, where=f"selected_configurations.{family}")

    teacher_ref = registry.get("teacher_ledger", {})
    teacher_rel = _require_relative(teacher_ref.get("path"), where="teacher_ledger.path")
    teacher_path = resolve_protocol_artifact(root, teacher_rel, expected_sha256=teacher_ref.get("sha256"))
    teacher_root = teacher_path.parent
    teacher_manifest_path = teacher_root / "teacher_manifest.json"
    teacher_marker = teacher_root / "COMPLETED.json"
    if not teacher_manifest_path.is_file() or not teacher_marker.is_file():
        raise ArtifactError("Plan-1 teacher ledger completion artifacts are incomplete.")
    teacher_manifest = json.loads(teacher_manifest_path.read_text(encoding="utf-8"))
    _reject_fixture(teacher_manifest, where="teacher_manifest")
    rf_config_hash = sha256_json(dict(configs["random_forest"]["selected_parameters"]))
    validate_teacher_ledger(teacher_root, selected_rf_config_hash=rf_config_hash)
    if teacher_manifest.get("test_accessed") is not False or max(teacher_manifest.get("allowed_target_years", [2018])) > 2018:
        raise ArtifactError("Teacher ledger is not historical-only.")
    if teacher_manifest.get("source_tree_hash", manifest.get("source_tree_hash")) != manifest.get("source_tree_hash"):
        raise ArtifactError("Teacher ledger source-tree provenance differs from Plan-1 manifest.")
    return ValidatedPlan1Inputs(
        protocol_root=root,
        protocol_manifest=manifest,
        selection_registry_path=registry_path,
        selection_registry=registry,
        teacher_root=teacher_root,
        teacher_manifest=teacher_manifest,
        plan1_source_tree_hash=str(manifest.get("source_tree_hash")),
        node_universe_hash=str(manifest.get("node_universe_hash")),
        selection_registry_hash=sha256_file(registry_path),
        teacher_ledger_hash=str(teacher_manifest.get("ledger_sha256")),
    )

