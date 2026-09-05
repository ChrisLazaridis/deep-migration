"""Byte-identical paired Fusion initialization and sampler lineage."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from .artifacts import ArtifactError, atomic_write_json, sha256_file, sha256_json
from .final_paths import FINAL_ARTIFACT_VERSION, FINAL_SEEDS
from .model_io import cpu_state_dict, serialize_torch
from .pairing import PairingLineage, initial_student_state_hash, sampler_plan_hash


INITIALIZATION_SCHEMA = "scientific_final_fusion_initialization_v1"


def _state_bytes(state: Mapping[str, Any]) -> bytes:
    return serialize_torch(cpu_state_dict(state))


def build_initialization_record(
    *, seed: int, state: Mapping[str, Any], tower_bundle_hash: str,
    sampler_plan: Any, randomness_plan: Any, lineage_namespace: str,
) -> dict[str, Any]:
    if int(seed) not in FINAL_SEEDS:
        raise ArtifactError("Fusion initialization seed is not one of the five locked seeds.")
    if not state:
        raise ArtifactError("Fusion initialization state is empty.")
    lineage = PairingLineage.create(
        state=state, tower_bundle_hash=str(tower_bundle_hash),
        sampler_plan=sampler_plan, seed=int(seed), lineage_namespace=lineage_namespace,
    )
    randomness_hash = sha256_json(randomness_plan)
    final_lineage_id = sha256_json({
        "base_pairing_lineage_id": lineage.pairing_lineage_id,
        "randomness_plan_hash": randomness_hash,
    })
    return {
        "schema_version": INITIALIZATION_SCHEMA,
        "serialization_version": FINAL_ARTIFACT_VERSION,
        "seed": int(seed),
        "state": cpu_state_dict(state),
        "initial_student_state_hash": lineage.initial_student_state_hash,
        "tower_bundle_hash": str(tower_bundle_hash),
        "sampler_plan": sampler_plan,
        "sampler_plan_hash": lineage.sampler_plan_hash,
        "randomness_plan": randomness_plan,
        "randomness_plan_hash": randomness_hash,
        "pairing_lineage_id": final_lineage_id,
        "pairing_validation_status": "validated",
    }


def write_initialization(root: Path | str, record: Mapping[str, Any]) -> dict[str, Any]:
    destination = Path(root)
    destination.mkdir(parents=True, exist_ok=True)
    state_path = destination / "initial_student_state.pt"
    sampler_path = destination / "sampler_plan.json"
    randomness_path = destination / "randomness_plan.json"
    manifest_path = destination / "initialization.json"
    marker_path = destination / "COMPLETED.json"
    if any(path.exists() for path in (state_path, sampler_path, randomness_path, manifest_path, marker_path)):
        if not all(path.exists() for path in (state_path, sampler_path, randomness_path, manifest_path, marker_path)):
            raise ArtifactError("Fusion initialization is partially present.")
        return load_initialization(destination)
    payload = dict(record)
    state = payload.pop("state")
    sampler = payload.pop("sampler_plan")
    randomness = payload.pop("randomness_plan")
    state_hash = initial_student_state_hash(state)
    if state_hash != payload.get("initial_student_state_hash"):
        raise ArtifactError("Fusion initialization state hash mismatch before publication.")
    from .artifacts import atomic_write_bytes
    atomic_write_bytes(state_path, _state_bytes(state))
    atomic_write_json(sampler_path, sampler)
    atomic_write_json(randomness_path, randomness)
    payload.update({
        "state_path": state_path.name,
        "state_file_sha256": sha256_file(state_path),
        "sampler_plan_path": sampler_path.name,
        "randomness_plan_path": randomness_path.name,
    })
    atomic_write_json(manifest_path, payload)
    atomic_write_json(marker_path, {
        "schema_version": INITIALIZATION_SCHEMA,
        "completion_status": "completed",
        "manifest_sha256": sha256_file(manifest_path),
        "state_file_sha256": payload["state_file_sha256"],
    })
    return payload


def load_initialization(root: Path | str) -> dict[str, Any]:
    destination = Path(root)
    manifest_path = destination / "initialization.json"
    marker_path = destination / "COMPLETED.json"
    state_path = destination / "initial_student_state.pt"
    sampler_path = destination / "sampler_plan.json"
    randomness_path = destination / "randomness_plan.json"
    if not all(path.is_file() for path in (manifest_path, marker_path, state_path, sampler_path, randomness_path)):
        raise ArtifactError("Fusion initialization is incomplete.")
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != INITIALIZATION_SCHEMA or payload.get("serialization_version") != FINAL_ARTIFACT_VERSION:
        raise ArtifactError("Fusion initialization schema mismatch.")
    if marker.get("manifest_sha256") != sha256_file(manifest_path) or marker.get("state_file_sha256") != sha256_file(state_path):
        raise ArtifactError("Fusion initialization completion hash mismatch.")
    sampler = json.loads(sampler_path.read_text(encoding="utf-8"))
    randomness = json.loads(randomness_path.read_text(encoding="utf-8"))
    if sampler_plan_hash(sampler) != payload.get("sampler_plan_hash") or sha256_json(randomness) != payload.get("randomness_plan_hash"):
        raise ArtifactError("Fusion initialization plan hash mismatch.")
    state = __import__("torch").load(state_path, map_location="cpu", weights_only=False)
    if initial_student_state_hash(state) != payload.get("initial_student_state_hash"):
        raise ArtifactError("Fusion initialization student-state hash mismatch.")
    return {**payload, "state": state, "sampler_plan": sampler, "randomness_plan": randomness}


def validate_pair_lineage(*records: Mapping[str, Any]) -> None:
    if len(records) < 2:
        raise ArtifactError("Paired Fusion validation requires at least two condition records.")
    fields = ("seed", "initial_student_state_hash", "tower_bundle_hash", "sampler_plan_hash", "randomness_plan_hash", "pairing_lineage_id")
    first = records[0]
    for record in records:
        if record.get("pairing_validation_status") != "validated":
            raise ArtifactError("Fusion pairing lineage is not validated.")
        for field in fields:
            if not record.get(field) or record.get(field) != first.get(field):
                raise ArtifactError(f"Fusion pairing mismatch in {field}.")
