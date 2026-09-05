"""Versioned fold/seed-specific Tower A/B/C state bundles for Fusion HPO."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, Mapping

import torch

from .artifacts import ArtifactError, atomic_write_json, sha256_file, sha256_json
from .pairing import initial_student_state_hash


SCHEMA_VERSION = "tower_state_bundle_v1"
FAMILIES = ("tower_a", "tower_b", "tower_c")


def build_tower_state_bundle(
    *,
    states: Mapping[str, Mapping[str, Any]],
    configs: Mapping[str, Mapping[str, Any]],
    feature_hash: str,
    fold_id: str,
    seed: int,
    node_order_hash: str,
    preprocessor_hash: str,
) -> dict[str, Any]:
    if set(states) != set(FAMILIES) or set(configs) != set(FAMILIES):
        raise ArtifactError("TowerStateBundle requires exactly Tower A/B/C.")
    state_hashes = {
        family: initial_student_state_hash(states[family]) for family in FAMILIES
    }
    config_hashes = {
        family: sha256_json(dict(configs[family])) for family in FAMILIES
    }
    identity = {
        "schema_version": SCHEMA_VERSION,
        "state_hashes": state_hashes,
        "config_hashes": config_hashes,
        "feature_hash": str(feature_hash),
        "fold_id": str(fold_id),
        "seed": int(seed),
        "node_order_hash": str(node_order_hash),
        "preprocessor_hash": str(preprocessor_hash),
    }
    return {
        **identity,
        "bundle_hash": sha256_json(identity),
        "states": {
            family: {
                name: value.detach().cpu().clone()
                if hasattr(value, "detach")
                else value
                for name, value in states[family].items()
            }
            for family in FAMILIES
        },
        "configs": {family: dict(configs[family]) for family in FAMILIES},
    }


def write_tower_state_bundle(root: Path | str, bundle: Mapping[str, Any]) -> dict[str, Any]:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    state_path = root / "tower_states.pt"
    manifest_path = root / "tower_bundle.json"
    marker_path = root / "COMPLETED.json"
    if any(path.exists() for path in (state_path, manifest_path, marker_path)):
        existing = load_tower_state_bundle(root)
        if existing["bundle_hash"] != bundle.get("bundle_hash"):
            raise ArtifactError(
                "Existing TowerStateBundle differs from the requested fold/seed inputs."
            )
        return existing
    fd, temporary_name = tempfile.mkstemp(prefix=".tower_states.", dir=root)
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        torch.save(dict(bundle["states"]), temporary)
        with temporary.open("r+b") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, state_path)
    finally:
        temporary.unlink(missing_ok=True)
    manifest = {
        key: value for key, value in bundle.items() if key != "states"
    }
    manifest["state_file"] = state_path.name
    manifest["state_file_sha256"] = sha256_file(state_path)
    atomic_write_json(manifest_path, manifest)
    atomic_write_json(marker_path, {
        "schema_version": SCHEMA_VERSION,
        "completion_status": "completed",
        "bundle_hash": bundle["bundle_hash"],
        "manifest_sha256": sha256_file(manifest_path),
        "state_file_sha256": sha256_file(state_path),
    })
    return dict(bundle)


def load_tower_state_bundle(root: Path | str) -> dict[str, Any]:
    root = Path(root)
    state_path = root / "tower_states.pt"
    manifest_path = root / "tower_bundle.json"
    marker_path = root / "COMPLETED.json"
    if not (state_path.exists() and manifest_path.exists() and marker_path.exists()):
        raise ArtifactError("TowerStateBundle is incomplete.")
    import json

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    if (
        marker.get("manifest_sha256") != sha256_file(manifest_path)
        or marker.get("state_file_sha256") != sha256_file(state_path)
        or marker.get("bundle_hash") != manifest.get("bundle_hash")
    ):
        raise ArtifactError("TowerStateBundle completion hashes mismatch.")
    states = torch.load(state_path, map_location="cpu", weights_only=False)
    rebuilt = build_tower_state_bundle(
        states=states,
        configs=manifest["configs"],
        feature_hash=manifest["feature_hash"],
        fold_id=manifest["fold_id"],
        seed=int(manifest["seed"]),
        node_order_hash=manifest["node_order_hash"],
        preprocessor_hash=manifest["preprocessor_hash"],
    )
    if rebuilt["bundle_hash"] != manifest["bundle_hash"]:
        raise ArtifactError("TowerStateBundle identity mismatch.")
    return rebuilt
