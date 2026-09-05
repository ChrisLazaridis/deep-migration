"""Protocol-run manifest creation and validation."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .artifacts import ArtifactError, atomic_write_json, sha256_file, sha256_json, utc_now
from .protocol_paths import canonical_protocol_root
from .constants import (
    PROTOCOL_ID, SCHEMA_VERSION, TOWER_AB_HPO_STABILITY_POLICY,
    protocol_manifest_payload,
)


def write_protocol_manifest(root: Path | str, *, source_tree_hash: str, node_universe_hash: str,
                            created_at_utc: str | None = None, producer_command: str = "Code/Tuning/run_hpo.py") -> Path:
    root = canonical_protocol_root(root)
    root.mkdir(parents=True, exist_ok=True)
    destination = root / "PROTOCOL_MANIFEST.json"
    if destination.exists():
        raise ArtifactError("Protocol manifest is immutable and already exists.")
    payload = protocol_manifest_payload(
        source_tree_hash=source_tree_hash, node_universe_hash=node_universe_hash,
        created_at_utc=created_at_utc or utc_now(), producer_command=producer_command,
    )
    resolved_root = root
    payload["protocol_root"] = str(resolved_root)
    payload["protocol_root_identity"] = sha256_json({
        "protocol_version": payload["protocol_version"],
        "source_tree_hash": source_tree_hash,
        "node_universe_hash": node_universe_hash,
        "created_at_utc": payload["created_at_utc"],
    })
    atomic_write_json(destination, payload)
    atomic_write_json(root / "PROTOCOL_MANIFEST.sha256", {"sha256": sha256_file(destination)})
    return destination


def validate_protocol_manifest(path: Path | str) -> dict[str, Any]:
    destination = Path(path)
    if not destination.exists():
        raise ArtifactError(f"Missing protocol manifest: {destination}")
    value = json.loads(destination.read_text(encoding="utf-8"))
    if value.get("schema_version") != SCHEMA_VERSION or value.get("protocol_version") != PROTOCOL_ID:
        raise ArtifactError("Protocol manifest schema/protocol mismatch.")
    if tuple(value.get("prohibited_years", ())) != (2019, 2020, 2021, 2022, 2023):
        raise ArtifactError("Protocol manifest prohibited-year contract mismatch.")
    if "plus 2 * bootstrap SE" not in value.get("checkpoint_rule_correction", ""):
        raise ArtifactError("Protocol manifest does not record the plus-2-SE checkpoint rule.")
    if value.get("tower_ab_hpo_stability_policy") != dict(TOWER_AB_HPO_STABILITY_POLICY):
        raise ArtifactError("Protocol manifest Tower-A/B stability policy mismatch.")
    recorded_root = value.get("protocol_root")
    if not recorded_root or canonical_protocol_root(recorded_root) != destination.parent.resolve():
        raise ArtifactError("Protocol manifest root ownership mismatch.")
    expected_identity = sha256_json({
        "protocol_version": value["protocol_version"],
        "source_tree_hash": value.get("source_tree_hash"),
        "node_universe_hash": value.get("node_universe_hash"),
        "created_at_utc": value.get("created_at_utc"),
    })
    if value.get("protocol_root_identity") != expected_identity:
        raise ArtifactError("Protocol manifest root identity mismatch.")
    return value
