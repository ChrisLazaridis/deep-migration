"""Frozen evaluation roster composed from learned artifacts and rule specs."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from Comparison.contracts import parent_fusion_identities
from Scientific_Protocol.artifacts import ArtifactError, atomic_write_json, sha256_json

from .deterministic_baselines import baseline_descriptor_entries, validate_baseline_spec


EVALUATION_ROSTER_SCHEMA = "scientific_evaluation_model_roster_v1"


def build_evaluation_roster(
    *,
    learned_registry: Mapping[str, Any],
    learned_registry_sha256: str,
    baseline_spec: Mapping[str, Any],
) -> dict[str, Any]:
    """Make one complete declared evaluator roster without changing training roster."""
    validate_baseline_spec(baseline_spec, production=True)
    learned = [dict(entry) for entry in learned_registry.get("entries", ())]
    if not learned:
        raise ArtifactError("Evaluation roster requires completed learned entries.")
    required_parents = {identity.key for identity in parent_fusion_identities()}
    present = {str(entry.get("model_identity")) for entry in learned}
    if not required_parents <= present:
        raise ArtifactError("Evaluation roster lacks required principal learned models.")
    for entry in learned:
        if (
            entry.get("completion_status") != "completed"
            or entry.get("production_eligible") is not True
            or entry.get("artifact_owner") not in {"plan2", "plan3"}
        ):
            raise ArtifactError("Evaluation roster contains an incomplete learned artifact.")
        entry["artifact_kind"] = "learned_checkpoint"
        entry["artifact_sha256"] = entry["checkpoint_sha256"]
    entries = [*learned, *baseline_descriptor_entries(baseline_spec)]
    identities = [str(entry.get("model_identity")) for entry in entries]
    if len(identities) != len(set(identities)):
        raise ArtifactError("Evaluation roster contains duplicate model identities.")
    payload = {
        "schema_version": EVALUATION_ROSTER_SCHEMA,
        "learned_registry_sha256": str(learned_registry_sha256),
        "baseline_specification_hash": baseline_spec["specification_hash"],
        "entries": sorted(entries, key=lambda entry: entry["model_identity"]),
        "learned_model_count": len(learned),
        "deterministic_baseline_count": len(entries) - len(learned),
        "outer_test_accessed": False,
        "production_eligible": True,
        "evaluation_eligible": True,
        "test_fixture": False,
    }
    return {**payload, "roster_hash": sha256_json(payload)}


def validate_evaluation_roster(
    roster: Mapping[str, Any], *, baseline_spec: Mapping[str, Any]
) -> dict[str, Any]:
    value = dict(roster)
    expected_hash = value.pop("roster_hash", None)
    if (
        value.get("schema_version") != EVALUATION_ROSTER_SCHEMA
        or sha256_json(value) != expected_hash
        or value.get("baseline_specification_hash")
        != baseline_spec.get("specification_hash")
    ):
        raise ArtifactError("Frozen evaluation roster is malformed.")
    expected_baselines = {
        entry["model_identity"] for entry in baseline_descriptor_entries(baseline_spec)
    }
    entries = value.get("entries", [])
    actual_baselines = {
        entry.get("model_identity")
        for entry in entries
        if entry.get("artifact_kind") == "deterministic_rule_spec"
    }
    if actual_baselines != expected_baselines:
        raise ArtifactError("Evaluation roster baseline inventory differs from its specification.")
    return dict(roster)


def write_or_validate_evaluation_roster(
    *,
    roster_path: Path,
    baseline_spec_path: Path,
    roster: Mapping[str, Any],
    baseline_spec: Mapping[str, Any],
) -> None:
    """Publish both pre-test artifacts once; completed runs only revalidate bytes."""
    for path, payload, label in (
        (baseline_spec_path, baseline_spec, "deterministic baseline specification"),
        (roster_path, roster, "evaluation roster"),
    ):
        if path.exists():
            try:
                existing = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ArtifactError(f"{label} is malformed: {exc}") from exc
            if sha256_json(existing) != sha256_json(dict(payload)):
                raise ArtifactError(f"Existing {label} differs from frozen input.")
        else:
            atomic_write_json(path, dict(payload))
    persisted_spec = json.loads(baseline_spec_path.read_text(encoding="utf-8"))
    persisted_roster = json.loads(roster_path.read_text(encoding="utf-8"))
    validate_baseline_spec(persisted_spec, production=True)
    validate_evaluation_roster(persisted_roster, baseline_spec=persisted_spec)
