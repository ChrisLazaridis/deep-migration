"""Canonical hash-free bridge between HPO, Fusion HPO, and rolling."""
from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Mapping

if os.name == "nt":
    import msvcrt
else:
    import fcntl

from Scientific_Protocol.methodology_artifacts import (
    ArtifactError,
    atomic_write_json,
    read_json_object,
)


SELECTION_REGISTRY_SCHEMA = "canonical_selection_registry_v1"
SELECTION_REGISTRY_FILE = "selection_registry.json"
REQUIRED_SELECTION_KEYS = (
    "tower_a", "tower_b", "tower_c", "random_forest",
    "minakawa_ggae_gravity", "minakawa_mlp_paper", "minakawa_mlp_rich",
    "fusion:rolling", "fusion:rf_distill",
)


@contextmanager
def _exclusive_lock(handle: Any):
    if os.name == "nt":
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write("0")
            handle.flush()
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
        try:
            yield
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        return

    fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
    try:
        yield
    finally:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def selection_record(
    *,
    family: str,
    parameters: Mapping[str, Any],
    selected_trial: int | str | None = None,
    final_epoch_budget: int | None = None,
    hpo_protocol: Mapping[str, Any] | None = None,
    completion_status: str = "selected",
    condition: str | None = None,
    source_selection: str | None = None,
) -> dict[str, Any]:
    if not isinstance(parameters, Mapping):
        raise ArtifactError(f"Selection parameters for {family} must be a mapping.")
    if final_epoch_budget is not None and int(final_epoch_budget) < 1:
        raise ArtifactError(f"Selection epoch budget for {family} must be positive.")
    return {
        "family": str(family),
        "condition": None if condition is None else str(condition),
        "selected_parameters": dict(parameters),
        "selected_trial": selected_trial,
        "final_epoch_budget": None if final_epoch_budget is None else int(final_epoch_budget),
        "hpo_protocol": dict(hpo_protocol or {}),
        "completion_status": str(completion_status),
        "source_selection": source_selection,
    }


def _normalize_entry(key: str, value: Mapping[str, Any]) -> dict[str, Any]:
    parameters = value.get("selected_parameters", value.get("parameters"))
    if not isinstance(parameters, Mapping):
        raise ArtifactError(f"Selection registry entry {key} lacks selected parameters.")
    return selection_record(
        family=str(value.get("family", key.split(":", 1)[0])),
        condition=value.get("condition"),
        parameters=parameters,
        selected_trial=value.get("selected_trial", value.get("trial_number")),
        final_epoch_budget=value.get("final_epoch_budget"),
        hpo_protocol=value.get("hpo_protocol", value.get("protocol_metadata", {})),
        completion_status=str(value.get("completion_status", "selected")),
        source_selection=value.get("source_selection"),
    )


def validate_selection_registry(
    value: Mapping[str, Any], *, require_complete: bool = False,
    expected_run_id: str | None = None,
) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ArtifactError("Canonical selection registry must be a mapping.")
    if value.get("schema_version") != SELECTION_REGISTRY_SCHEMA:
        raise ArtifactError("Unsupported canonical selection registry schema.")
    run_id = value.get("run_id")
    if not isinstance(run_id, str) or not run_id.strip():
        raise ArtifactError("Canonical selection registry lacks a valid run_id.")
    if expected_run_id is not None and run_id != str(expected_run_id):
        raise ArtifactError(
            f"Canonical selection registry run_id {run_id!r} does not match "
            f"expected {str(expected_run_id)!r}."
        )
    selections = value.get("selections")
    if not isinstance(selections, Mapping):
        raise ArtifactError("Canonical selection registry lacks selections mapping.")
    normalized = {}
    for key, raw in selections.items():
        if not isinstance(raw, Mapping):
            raise ArtifactError(f"Selection registry entry {key} is not a mapping.")
        entry = _normalize_entry(str(key), raw)
        if entry["completion_status"] not in {"selected", "completed"}:
            raise ArtifactError(f"Selection registry entry {key} is not complete.")
        normalized[str(key)] = entry
    if require_complete:
        missing = sorted(set(REQUIRED_SELECTION_KEYS) - set(normalized))
        if missing:
            raise ArtifactError(f"Selection registry is incomplete: {missing}")
    result = dict(value)
    result["selections"] = normalized
    return result


def build_selection_registry(
    *,
    run_id: str,
    selections: Mapping[str, Mapping[str, Any]],
    protocol_metadata: Mapping[str, Any] | None = None,
    completion_status: str | None = None,
) -> dict[str, Any]:
    normalized = {
        str(key): _normalize_entry(str(key), value)
        for key, value in selections.items()
    }
    if completion_status is None:
        completion_status = "completed" if set(REQUIRED_SELECTION_KEYS) <= set(normalized) else "partial"
    payload = {
        "schema_version": SELECTION_REGISTRY_SCHEMA,
        "run_id": str(run_id),
        "completion_status": str(completion_status),
        "required_selection_keys": list(REQUIRED_SELECTION_KEYS),
        "protocol_metadata": dict(protocol_metadata or {}),
        "selections": normalized,
    }
    return validate_selection_registry(payload)


def write_selection_registry(
    path: Path | str,
    *,
    run_id: str,
    selections: Mapping[str, Mapping[str, Any]],
    protocol_metadata: Mapping[str, Any] | None = None,
    completion_status: str | None = None,
) -> dict[str, Any]:
    destination = Path(path)
    # H2 intentionally runs Tower A/B/C concurrently.  Each completed study
    # merges its selection into one registry, so the read/merge/write sequence
    # must be serialized independently of the atomic replacement of the JSON
    # file itself.  The lock is operational metadata, not scientific identity.
    destination.parent.mkdir(parents=True, exist_ok=True)
    lock_path = destination.with_name(f".{destination.name}.lock")
    with lock_path.open("a+") as lock_handle:
        with _exclusive_lock(lock_handle):
            if destination.exists():
                existing = validate_selection_registry(
                    read_json_object(destination, label="canonical selection registry")
                )
                if existing["run_id"] != str(run_id):
                    raise ArtifactError(
                        f"Canonical selection registry belongs to run_id "
                        f"{existing['run_id']!r}, not {str(run_id)!r}."
                    )
                existing_selections = dict(existing.get("selections", {}))
                existing_selections.update({str(key): dict(value) for key, value in selections.items()})
                selections = existing_selections
                if completion_status is None and existing.get("completion_status") != "partial":
                    completion_status = existing.get("completion_status")
            payload = build_selection_registry(
                run_id=run_id,
                selections=selections,
                protocol_metadata=protocol_metadata,
                completion_status=completion_status,
            )
            atomic_write_json(destination, payload)
            return payload


def load_selection_registry(
    path: Path | str, *, require_complete: bool = False,
    expected_run_id: str | None = None,
) -> dict[str, Any]:
    return validate_selection_registry(
        read_json_object(path, label="canonical selection registry"),
        require_complete=require_complete, expected_run_id=expected_run_id,
    )


def selected_parameters(
    registry: Mapping[str, Any], key: str, *, require_complete: bool = True,
) -> dict[str, Any]:
    value = validate_selection_registry(registry, require_complete=False)
    entry = value["selections"].get(str(key))
    if not isinstance(entry, Mapping):
        raise ArtifactError(f"Selection registry lacks {key}.")
    if require_complete and entry.get("completion_status") not in {"selected", "completed"}:
        raise ArtifactError(f"Selection registry entry {key} is incomplete.")
    return dict(entry["selected_parameters"])


def registry_path(output_root: Path | str) -> Path:
    return Path(output_root) / SELECTION_REGISTRY_FILE
