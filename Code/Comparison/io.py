"""Atomic Plan-3 model, table, manifest, and resume primitives."""
from __future__ import annotations

import io
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

from Scientific_Protocol.artifacts import (
    ArtifactError,
    atomic_write_bytes,
    atomic_write_json,
    canonical_json_bytes,
    sha256_file,
)
from Scientific_Protocol.model_io import completion_path_for_manifest


def relative_to(path: Path | str, root: Path | str, *, label: str) -> str:
    try:
        return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError as exc:
        raise ArtifactError(f"{label} escapes its owned root.") from exc


def atomic_joblib_dump(path: Path | str, value: Any) -> str:
    import joblib

    buffer = io.BytesIO()
    joblib.dump(value, buffer, compress=3)
    return atomic_write_bytes(path, buffer.getvalue())


def joblib_load_checked(path: Path | str, expected_sha256: str | None = None) -> Any:
    import joblib

    source = Path(path)
    if not source.is_file():
        raise ArtifactError(f"Missing joblib checkpoint: {source}")
    if expected_sha256 is not None and sha256_file(source) != expected_sha256:
        raise ArtifactError(f"Joblib checkpoint hash mismatch: {source}")
    with source.open("rb") as handle:
        return joblib.load(handle)


def atomic_parquet_write(path: Path | str, frame: pd.DataFrame) -> str:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Canonical metric frames intentionally mix integer years with labels such
    # as "All" and "2019-2023".  PyArrow rejects mixed scalar object columns;
    # normalize only those columns to strings, preserving list-valued bootstrap
    # columns and ordinary homogeneous object columns.
    serialized = frame.copy()
    for column in serialized.select_dtypes(include=["object"]).columns:
        values = [
            value
            for value in serialized[column].tolist()
            if value is not None
            and not (
                isinstance(value, (float, np.floating))
                and np.isnan(value)
            )
        ]
        value_types = {type(value) for value in values}
        scalar_types = (str, bytes, int, float, bool, np.generic)
        if len(value_types) > 1 and all(
            isinstance(value, scalar_types) for value in values
        ):
            serialized[column] = serialized[column].map(
                lambda value: (
                    None
                    if value is None
                    or (
                        isinstance(value, (float, np.floating))
                        and np.isnan(value)
                    )
                    else str(value)
                )
            )
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".parquet", dir=destination.parent
    )
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        serialized.to_parquet(temporary, index=False)
        with temporary.open("rb+") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return sha256_file(destination)


def parquet_read_checked(path: Path | str, expected_sha256: str | None = None) -> pd.DataFrame:
    source = Path(path)
    if not source.is_file():
        raise ArtifactError(f"Missing Parquet artifact: {source}")
    if expected_sha256 is not None and sha256_file(source) != expected_sha256:
        raise ArtifactError(f"Parquet artifact hash mismatch: {source}")
    return pd.read_parquet(source)


def atomic_jsonl_write(path: Path | str, rows: Iterable[Mapping[str, Any]]) -> str:
    payload = b"".join(canonical_json_bytes(dict(row)) for row in rows)
    return atomic_write_bytes(path, payload)


def publish_unit_manifest(
    *,
    checkpoint_path: Path | str,
    manifest_path: Path | str,
    manifest: Mapping[str, Any],
) -> dict[str, Any]:
    checkpoint = Path(checkpoint_path)
    destination = Path(manifest_path)
    marker = completion_path_for_manifest(destination)
    if not checkpoint.is_file():
        raise ArtifactError("Cannot publish a model manifest before its checkpoint.")
    payload = dict(manifest)
    payload["checkpoint_sha256"] = sha256_file(checkpoint)
    if destination.exists() or marker.exists():
        if not destination.is_file() or not marker.is_file():
            raise ArtifactError("Plan-3 unit is partially published.")
        existing = validate_unit_manifest(
            checkpoint_path=checkpoint, manifest_path=destination
        )
        if existing != payload:
            raise ArtifactError("Completed Plan-3 unit differs from requested identity.")
        return existing
    atomic_write_json(destination, payload)
    atomic_write_json(
        marker,
        {
            "schema_version": payload.get("schema_version"),
            "completion_status": "completed",
            "manifest_sha256": sha256_file(destination),
            "checkpoint_sha256": sha256_file(checkpoint),
        },
    )
    return payload


def validate_unit_manifest(
    *,
    checkpoint_path: Path | str,
    manifest_path: Path | str,
    expected: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    checkpoint = Path(checkpoint_path)
    manifest = Path(manifest_path)
    marker = completion_path_for_manifest(manifest)
    if not checkpoint.is_file() or not manifest.is_file() or not marker.is_file():
        raise ArtifactError("Completed Plan-3 unit requires checkpoint, manifest, and marker.")
    try:
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        completion = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactError(f"Malformed Plan-3 unit artifact: {exc}") from exc
    checkpoint_hash = sha256_file(checkpoint)
    if (
        completion.get("completion_status") != "completed"
        or completion.get("manifest_sha256") != sha256_file(manifest)
        or completion.get("checkpoint_sha256") != checkpoint_hash
        or payload.get("checkpoint_sha256") != checkpoint_hash
        or payload.get("completion_status") != "completed"
    ):
        raise ArtifactError("Plan-3 model unit hash/completion mismatch.")
    if expected is not None:
        for key, value in expected.items():
            if payload.get(key) != value:
                raise ArtifactError(f"Plan-3 resume identity mismatch in {key}.")
    return payload


def publish_registry(
    path: Path | str,
    marker_path: Path | str,
    payload: Mapping[str, Any],
    *,
    production: bool,
) -> dict[str, Any]:
    destination = Path(path)
    marker = Path(marker_path)
    value = dict(payload)
    if destination.exists() or marker.exists():
        if not destination.is_file() or not marker.is_file():
            raise ArtifactError("Registry publication is partial.")
        existing = validate_registry(destination, marker, production=production)
        if existing != value:
            raise ArtifactError("Immutable registry differs from requested content.")
        return existing
    atomic_write_json(destination, value)
    atomic_write_json(
        marker,
        {
            "schema_version": value.get("schema_version"),
            "completion_status": "completed" if production else "fixture_completed",
            "registry_sha256": sha256_file(destination),
            "production_eligible": bool(production),
            "test_fixture": not production,
        },
    )
    return value


def validate_registry(
    path: Path | str,
    marker_path: Path | str,
    *,
    production: bool,
) -> dict[str, Any]:
    destination = Path(path)
    marker = Path(marker_path)
    if not destination.is_file() or not marker.is_file():
        raise ArtifactError("Registry and completion marker are required.")
    try:
        value = json.loads(destination.read_text(encoding="utf-8"))
        completion = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactError(f"Cannot read registry: {exc}") from exc
    expected_status = "completed" if production else "fixture_completed"
    if (
        completion.get("completion_status") != expected_status
        or completion.get("registry_sha256") != sha256_file(destination)
        or completion.get("production_eligible") is not bool(production)
        or completion.get("test_fixture") is bool(production)
    ):
        raise ArtifactError("Registry completion marker mismatch.")
    if production and (
        value.get("production_eligible") is not True
        or value.get("test_fixture") is True
    ):
        raise ArtifactError("Production registry contains fixture status.")
    if not production and (
        value.get("production_eligible") is not False
        or value.get("test_fixture") is not True
    ):
        raise ArtifactError("Fixture registry lacks non-production status.")
    return value
