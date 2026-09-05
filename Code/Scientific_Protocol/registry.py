"""Plan-2 intake contracts produced by Plan-1 selection."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from .artifacts import ArtifactError, atomic_write_json, sha256_file, sha256_json, utc_now
from .constants import LOCKED_SEARCH_SPACES, PROTOCOL_ID, SCHEMA_VERSION, TUNER_CONTRACTS
from .fusion_parameters import normalize_fusion_parameters
from .protocol_paths import resolve_protocol_artifact, store_protocol_artifact
from .selection import derive_final_epoch, locked_search_space_for_family

SELECTED_FAMILIES = (
    "tower_a", "tower_b", "tower_c", "minakawa_ggae_gravity", "minakawa_mlp_paper",
    "minakawa_mlp_rich", "random_forest", "fusion_shared",
)
LEGACY_MARKERS = ("best_params", "Grid_Search", "Weights/Towers", "Weights/Fusion", "tuning_")


def validate_selected_configuration(
    value: Mapping[str, Any],
    *,
    family: str | None = None,
    protocol_root: Path | str | None = None,
) -> None:
    required = {
        "schema_version", "protocol_version", "model_family", "selected_parameters", "search_space_version",
        "shortlist_result", "source_hashes", "data_hashes", "fold_hashes", "final_epoch_budget",
        "seed_manifest", "status", "selected_artifact_sha256", "git_commit_or_tree_hash",
        "completion_status", "search_space_fingerprint", "broad_trial_reference",
    }
    missing = sorted(required - set(value))
    if missing:
        raise ArtifactError(f"Selected configuration missing: {missing}")
    if value["schema_version"] != SCHEMA_VERSION or value["protocol_version"] != PROTOCOL_ID:
        raise ArtifactError("Selected configuration schema/protocol mismatch.")
    if family is not None and value["model_family"] != family:
        raise ArtifactError("Selected configuration family mismatch.")
    if value["status"] != "completed":
        raise ArtifactError("Selected configuration is not completed.")
    if value.get("selected_seed") is not None or value.get("seed_manifest", {}).get("selected_seed") is not None:
        raise ArtifactError("Plan-1 cannot select a seed.")
    if any(marker in str(value.get("selected_artifact_path", "")) for marker in LEGACY_MARKERS):
        raise ArtifactError("Selected configuration points to an untrusted legacy artifact.")
    if value["model_family"] == "random_forest" and value["final_epoch_budget"] is not None:
        raise ArtifactError("RF selected configuration must have null final_epoch_budget.")
    expected_key = "fusion" if value["model_family"] == "fusion_shared" else value["model_family"]
    expected_fingerprint = sha256_json(
        locked_search_space_for_family(value["model_family"])
    )
    if value["search_space_fingerprint"] != expected_fingerprint:
        raise ArtifactError("Selected configuration search-space fingerprint mismatch.")
    shortlist = value["shortlist_result"]
    trial_ids = set(shortlist.get("trial_ids", ()))
    config_hashes = set(shortlist.get("config_hashes", ()))
    if len(trial_ids) != 5 or len(config_hashes) != 5:
        raise ArtifactError("Selected configuration is not tied to a five-trial completed shortlist.")
    reference = value["broad_trial_reference"]
    if reference.get("selected_trial_id") not in trial_ids and reference.get("config_hash") not in config_hashes:
        raise ArtifactError("Selected configuration does not belong to its completed shortlist.")
    rerank = shortlist.get("reranking_rows", shortlist.get("seed_fold_rows", ()))
    if len(rerank) != 9:
        raise ArtifactError("Selected configuration requires all 3 seeds x 3 folds reranking rows.")
    if value["model_family"] == "fusion_shared":
        normalized = normalize_fusion_parameters(value["selected_parameters"])
        if dict(value["selected_parameters"]) != normalized:
            raise ArtifactError("Fusion selected parameters are not canonical.")
        if reference.get("config_hash") != sha256_json(normalized):
            raise ArtifactError("Fusion selected configuration hash is not canonical.")
        checkpoints = value.get("selected_checkpoint_decisions", {})
        budget = value.get("final_epoch_budget", {})
        if set(checkpoints) != {"rolling", "rf_distill"} or set(budget) != {"rolling", "rf_distill"}:
            raise ArtifactError("Fusion requires condition-specific checkpoints and final budgets.")
        contract = TUNER_CONTRACTS["fusion"]
        for condition in ("rolling", "rf_distill"):
            if len(checkpoints[condition]) != 9:
                raise ArtifactError("Fusion requires nine checkpoint decisions per condition.")
            expected_epoch = derive_final_epoch(
                [int(row["selected_epoch"]) for row in checkpoints[condition]],
                interval=int(contract.checkpoint_interval),
                maximum_epoch=int(contract.max_epochs),
            )
            if int(budget[condition]) != expected_epoch:
                raise ArtifactError("Fusion final epoch budget does not recompute per condition.")
    elif value["model_family"] != "random_forest":
        checkpoints = value.get("selected_checkpoint_decisions", ())
        if len(checkpoints) != 9:
            raise ArtifactError("Neural selected configuration requires nine checkpoint decisions.")
        contract = TUNER_CONTRACTS[expected_key]
        expected_epoch = derive_final_epoch(
            [int(row["selected_epoch"]) for row in checkpoints],
            interval=int(contract.checkpoint_interval), maximum_epoch=int(contract.max_epochs),
        )
        if int(value["final_epoch_budget"]) != expected_epoch:
            raise ArtifactError("Final epoch budget does not recompute from nine selected epochs.")
    for label in ("source_hashes", "data_hashes", "fold_hashes"):
        if not value[label] or any(not str(item) for item in value[label].values()):
            raise ArtifactError(f"Selected configuration has incomplete {label}.")
    artifact_path = value.get("selected_artifact_path")
    artifact_hash = str(value.get("selected_artifact_sha256", ""))
    if not artifact_path or len(artifact_hash) != 64:
        raise ArtifactError("Selected configuration requires a hashed artifact path.")
    path = Path(artifact_path)
    if protocol_root is not None:
        resolve_protocol_artifact(
            protocol_root, path, expected_sha256=artifact_hash
        )
    elif path.is_absolute():
        if not path.exists() or sha256_file(path) != artifact_hash:
            raise ArtifactError("Selected artifact is missing or its hash does not match.")
    elif ".." in path.parts:
        raise ArtifactError("Selected artifact path contains traversal.")
    else:
        raise ArtifactError(
            "A protocol root is required to validate a relative selected artifact."
        )


def write_selected_configuration(
    path: Path | str,
    value: Mapping[str, Any],
    *,
    protocol_root: Path | str | None = None,
) -> str:
    path = Path(path)
    validate_selected_configuration(value, protocol_root=protocol_root)
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        validate_selected_configuration(existing, protocol_root=protocol_root)
        identity_fields = (
            "model_family", "selected_parameters", "selected_artifact_sha256",
            "final_epoch_budget", "selected_checkpoint_decisions",
            "search_space_fingerprint",
        )
        if any(existing.get(field) != value.get(field) for field in identity_fields):
            raise ArtifactError(
                "Immutable selected configuration differs from requested inputs."
            )
        return sha256_file(path)
    return atomic_write_json(path, dict(value))


def write_selection_registry(path: Path | str, configurations: Mapping[str, Mapping[str, Any]], *,
                            teacher_ledger_reference: Mapping[str, Any], source_tree_hash: str,
                            git_commit_or_tree_hash: str) -> str:
    path = Path(path)
    marker_path = path.parent / "COMPLETED.json"
    if path.exists() or marker_path.exists():
        if not path.exists() or not marker_path.exists():
            raise ArtifactError("Selection registry is only partially present.")
        existing = validate_selection_registry(path)
        requested_artifacts = {
            family: value["selected_artifact_sha256"]
            for family, value in configurations.items()
        }
        existing_artifacts = {
            family: value["selected_artifact_sha256"]
            for family, value in existing["selected_configurations"].items()
        }
        if (
            requested_artifacts != existing_artifacts
            or existing.get("teacher_ledger", {}).get("sha256")
            != teacher_ledger_reference.get("sha256")
            or existing.get("source_hashes", {}).get("source_tree")
            != source_tree_hash
        ):
            raise ArtifactError("Immutable selection registry differs from requested inputs.")
        return sha256_file(path)
    if set(configurations) != set(SELECTED_FAMILIES):
        raise ArtifactError("Selection registry must contain exactly all Plan-1 selected families.")
    protocol_root = path.parent.parent
    for family in SELECTED_FAMILIES:
        validate_selected_configuration(
            configurations[family], family=family, protocol_root=protocol_root
        )
    teacher = dict(teacher_ledger_reference)
    if not teacher.get("path") or not teacher.get("sha256"):
        raise ArtifactError("Selection registry requires immutable RF teacher reference.")
    if any(marker in str(teacher["path"]) for marker in LEGACY_MARKERS):
        raise ArtifactError("Selection registry teacher reference points to legacy output.")
    teacher["path"] = store_protocol_artifact(protocol_root, teacher["path"])
    payload = {
        "schema_version": SCHEMA_VERSION, "protocol_version": PROTOCOL_ID,
        "created_at_utc": utc_now(), "producer_command": "selection.py",
        "git_commit_or_tree_hash": git_commit_or_tree_hash,
        "source_hashes": {"source_tree": source_tree_hash}, "data_hashes": {}, "fold_hash": "registry",
        "completion_status": "completed", "status": "completed",
        "selected_configurations": {family: dict(configurations[family]) for family in SELECTED_FAMILIES},
        "teacher_ledger": teacher,
        "production_eligible": True,
        "test_fixture": False,
        "registry_hash_policy": "relative_paths_and_sha256_only",
    }
    registry_hash = atomic_write_json(path, payload)
    atomic_write_json(path.parent / "COMPLETED.json", {
        "schema_version": SCHEMA_VERSION, "protocol_version": PROTOCOL_ID,
        "completion_status": "completed", "registry_sha256": registry_hash,
    })
    return registry_hash


def validate_selection_registry(path: Path | str) -> dict[str, Any]:
    path = Path(path)
    marker = path.parent / "COMPLETED.json"
    if not path.exists() or not marker.exists():
        raise ArtifactError("Selection registry requires its completion marker.")
    value = json.loads(path.read_text(encoding="utf-8"))
    completion = json.loads(marker.read_text(encoding="utf-8"))
    if completion.get("registry_sha256") != sha256_file(path):
        raise ArtifactError("Selection registry completion hash mismatch.")
    if value.get("schema_version") != SCHEMA_VERSION or value.get("protocol_version") != PROTOCOL_ID:
        raise ArtifactError("Selection registry schema/protocol mismatch.")
    configs = value.get("selected_configurations", {})
    if set(configs) != set(SELECTED_FAMILIES):
        raise ArtifactError("Selection registry family inventory mismatch.")
    for family in SELECTED_FAMILIES:
        config = dict(configs[family])
        validate_selected_configuration(
            config, family=family, protocol_root=path.parent.parent
        )
    teacher = value.get("teacher_ledger", {})
    if not teacher.get("path") or not teacher.get("sha256"):
        raise ArtifactError("Selection registry has no immutable teacher reference.")
    teacher_path = resolve_protocol_artifact(
        path.parent.parent, teacher["path"], expected_sha256=teacher["sha256"]
    )
    if teacher_path.name.endswith(".parquet"):
        from .teacher_ledger import validate_teacher_ledger
        rf_hash = sha256_json(
            dict(configs["random_forest"]["selected_parameters"])
        )
        validate_teacher_ledger(teacher_path.parent, selected_rf_config_hash=rf_hash)
    return value
