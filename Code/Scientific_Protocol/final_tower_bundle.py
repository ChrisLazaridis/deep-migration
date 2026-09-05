"""Seed-local Tower A/B/C bundle for final Fusion and Plan 3."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from .artifacts import ArtifactError, atomic_write_json, sha256_file, sha256_json
from .constants import MODEL_INTERFACE_VERSION
from .final_paths import FINAL_ARTIFACT_VERSION, FINAL_SEEDS, _owned, _validate_relative
from .model_io import completion_path_for_manifest, validate_model_manifest


FAMILIES = ("tower_a", "tower_b", "tower_c")
FINAL_TOWER_BUNDLE_SCHEMA = "scientific_final_tower_bundle_v1"


@dataclass(frozen=True)
class FinalTowerStateBundle:
    seed: int
    tower_records: Mapping[str, Mapping[str, Any]]
    selected_config_hashes: Mapping[str, str]
    node_order_hash: str
    data_hash: str
    preprocessor_hash: str
    mask_hash: str
    source_tree_hash: str
    bundle_hash: str
    serialization_version: str = FINAL_ARTIFACT_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": FINAL_TOWER_BUNDLE_SCHEMA,
            "serialization_version": self.serialization_version,
            "seed": self.seed,
            "tower_records": {key: dict(value) for key, value in sorted(self.tower_records.items())},
            "selected_config_hashes": dict(sorted(self.selected_config_hashes.items())),
            "node_order_hash": self.node_order_hash,
            "data_hash": self.data_hash,
            "preprocessor_hash": self.preprocessor_hash,
            "mask_hash": self.mask_hash,
            "source_tree_hash": self.source_tree_hash,
            "bundle_hash": self.bundle_hash,
        }


def build_final_tower_bundle(
    *,
    seed: int,
    tower_records: Mapping[str, Mapping[str, Any]],
    selected_config_hashes: Mapping[str, str],
    node_order_hash: str,
    data_hash: str,
    preprocessor_hash: str,
    mask_hash: str,
    source_tree_hash: str,
) -> FinalTowerStateBundle:
    if int(seed) not in FINAL_SEEDS:
        raise ArtifactError("Final TowerStateBundle seed is not one of the five locked seeds.")
    if set(tower_records) != set(FAMILIES) or set(selected_config_hashes) != set(FAMILIES):
        raise ArtifactError("Final TowerStateBundle requires exactly Tower A/B/C.")
    normalized: dict[str, dict[str, Any]] = {}
    for family in FAMILIES:
        record = dict(tower_records[family])
        required = {"checkpoint_path", "checkpoint_sha256", "manifest_path", "manifest_sha256", "model_interface_version", "seed"}
        if not required <= set(record):
            raise ArtifactError(f"Final {family} record is incomplete.")
        if int(record["seed"]) != int(seed):
            raise ArtifactError(f"Final {family} record has the wrong seed.")
        if record["model_interface_version"] != MODEL_INTERFACE_VERSION:
            raise ArtifactError(f"Final {family} interface version mismatch.")
        _validate_relative(record["checkpoint_path"], label=f"{family}.checkpoint_path")
        _validate_relative(record["manifest_path"], label=f"{family}.manifest_path")
        normalized[family] = record
    identity = {
        "schema_version": FINAL_TOWER_BUNDLE_SCHEMA,
        "serialization_version": FINAL_ARTIFACT_VERSION,
        "seed": int(seed),
        "tower_records": normalized,
        "selected_config_hashes": dict(sorted((str(key), str(value)) for key, value in selected_config_hashes.items())),
        "node_order_hash": str(node_order_hash), "data_hash": str(data_hash),
        "preprocessor_hash": str(preprocessor_hash), "mask_hash": str(mask_hash),
        "source_tree_hash": str(source_tree_hash),
    }
    return FinalTowerStateBundle(
        seed=int(seed), tower_records=normalized,
        selected_config_hashes=identity["selected_config_hashes"],
        node_order_hash=str(node_order_hash), data_hash=str(data_hash),
        preprocessor_hash=str(preprocessor_hash), mask_hash=str(mask_hash),
        source_tree_hash=str(source_tree_hash), bundle_hash=sha256_json(identity),
    )


def write_final_tower_bundle(path: Path | str, bundle: FinalTowerStateBundle) -> dict[str, Any]:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    marker = destination.parent / "COMPLETED.json"
    payload = bundle.to_dict()
    if destination.exists() or marker.exists():
        if not destination.exists() or not marker.exists():
            raise ArtifactError("Final TowerStateBundle is partially present.")
        existing = load_final_tower_bundle(destination)
        if existing != payload:
            raise ArtifactError("Immutable Final TowerStateBundle differs from requested identity.")
        return existing
    atomic_write_json(destination, payload)
    atomic_write_json(marker, {
        "schema_version": FINAL_TOWER_BUNDLE_SCHEMA,
        "completion_status": "completed",
        "bundle_hash": bundle.bundle_hash,
        "manifest_sha256": sha256_file(destination),
    })
    return payload


def load_final_tower_bundle(path: Path | str, *, weights_root: Path | str | None = None, results_root: Path | str | None = None) -> dict[str, Any]:
    destination = Path(path)
    marker_path = destination.parent / "COMPLETED.json"
    if not destination.is_file() or not marker_path.is_file():
        raise ArtifactError("Final TowerStateBundle requires manifest and completion marker.")
    payload = json.loads(destination.read_text(encoding="utf-8"))
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != FINAL_TOWER_BUNDLE_SCHEMA or payload.get("serialization_version") != FINAL_ARTIFACT_VERSION:
        raise ArtifactError("Final TowerStateBundle schema mismatch.")
    if marker.get("manifest_sha256") != sha256_file(destination) or marker.get("bundle_hash") != payload.get("bundle_hash"):
        raise ArtifactError("Final TowerStateBundle completion hash mismatch.")
    if int(payload.get("seed", -1)) not in FINAL_SEEDS:
        raise ArtifactError("Final TowerStateBundle has an invalid seed.")
    if set(payload.get("tower_records", {})) != set(FAMILIES):
        raise ArtifactError("Final TowerStateBundle family inventory mismatch.")
    root = Path(weights_root).expanduser().resolve() if weights_root is not None else None
    result_root = Path(results_root).expanduser().resolve() if results_root is not None else None
    for family, record in payload["tower_records"].items():
        checkpoint = _owned(root, record["checkpoint_path"], label=f"{family}.checkpoint_path") if root else None
        manifest = _owned(result_root, record["manifest_path"], label=f"{family}.manifest_path") if result_root else None
        if checkpoint is not None and manifest is not None:
            validate_model_manifest(checkpoint, manifest, completion_path_for_manifest(manifest))
            if sha256_file(checkpoint) != record["checkpoint_sha256"] or sha256_file(manifest) != record["manifest_sha256"]:
                raise ArtifactError(f"Final {family} bundle reference hash mismatch.")
    identity = dict(payload)
    identity.pop("bundle_hash", None)
    if sha256_json(identity) != payload.get("bundle_hash"):
        raise ArtifactError("Final TowerStateBundle identity hash mismatch.")
    return payload
