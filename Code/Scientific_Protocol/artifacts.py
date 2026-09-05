"""Hash-addressed, atomic artifact primitives used by every Plan-1 producer."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

from .constants import PROTOCOL_ID, SCHEMA_VERSION


class ArtifactError(RuntimeError):
    """Raised when a scientific artifact is malformed, stale, or incomplete."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    return sha256_bytes(canonical_json_bytes(value))


def sha256_array(value: Any) -> str:
    """Hash array bytes, shape, dtype, and order; never hash a source file."""
    import numpy as np

    array = np.ascontiguousarray(value)
    header = canonical_json_bytes({"dtype": str(array.dtype), "shape": list(array.shape)})
    return sha256_bytes(header + array.tobytes(order="C"))


def atomic_write_bytes(path: Path | str, payload: bytes) -> str:
    """Write bytes durably and replace destination atomically."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{destination.name}.", dir=destination.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        return sha256_bytes(payload)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_write_json(path: Path | str, value: Any) -> str:
    return atomic_write_bytes(path, canonical_json_bytes(value))


def _contains_outer_year(value: Any) -> bool:
    if isinstance(value, Mapping):
        return any(_contains_outer_year(key) or _contains_outer_year(item) for key, item in value.items())
    if isinstance(value, (list, tuple, set)):
        return any(_contains_outer_year(item) for item in value)
    if isinstance(value, int) and not isinstance(value, bool):
        return 2019 <= value <= 2023
    if isinstance(value, str):
        return any(str(year) in value for year in range(2019, 2024))
    return False


def assert_no_outer_test_years(value: Any, *, path: str = "artifact", allow_keys: Iterable[str] = ()) -> None:
    """Reject scientific payloads containing outer-test years.

    ``allow_keys`` is intentionally narrow and only permits protocol metadata
    such as ``prohibited_years``; callers should not use it for data or metrics.
    """
    allowed = set(allow_keys)
    if isinstance(value, Mapping):
        for key, item in value.items():
            if str(key) in allowed:
                continue
            if _contains_outer_year(key) or _contains_outer_year(item):
                raise ArtifactError(f"{path}.{key} contains prohibited outer-test year data.")
    elif _contains_outer_year(value):
        raise ArtifactError(f"{path} contains prohibited outer-test year data.")


REQUIRED_RECORD_FIELDS = (
    "schema_version", "protocol_version", "created_at_utc", "producer_command",
    "git_commit_or_tree_hash", "source_hashes", "data_hashes", "fold_hash", "completion_status",
)


def validate_record(record: Mapping[str, Any], *, required: Iterable[str] = REQUIRED_RECORD_FIELDS,
                    artifact_name: str = "artifact", reject_unknown: bool = False,
                    allowed_fields: Iterable[str] | None = None) -> None:
    missing = sorted(set(required) - set(record))
    if missing:
        raise ArtifactError(f"{artifact_name} missing required fields: {missing}")
    if record.get("schema_version") != SCHEMA_VERSION:
        raise ArtifactError(f"{artifact_name} has unsupported schema_version {record.get('schema_version')!r}.")
    if record.get("protocol_version") != PROTOCOL_ID:
        raise ArtifactError(f"{artifact_name} has unsupported protocol_version {record.get('protocol_version')!r}.")
    if record.get("completion_status") not in {"manifested", "completed", "in_progress"}:
        raise ArtifactError(f"{artifact_name} has invalid completion_status.")
    if reject_unknown and allowed_fields is not None:
        unknown = sorted(set(record) - set(allowed_fields))
        if unknown:
            raise ArtifactError(f"{artifact_name} contains unknown fields: {unknown}")


def completed_marker_payload(*, artifact_path: Path | str, artifact_sha256: str,
                             schema_version: str = SCHEMA_VERSION,
                             protocol_version: str = PROTOCOL_ID) -> dict[str, Any]:
    return {
        "schema_version": schema_version,
        "protocol_version": protocol_version,
        "completion_status": "completed",
        "artifact": str(Path(artifact_path).name),
        "artifact_sha256": artifact_sha256,
    }


def publish_json_artifact(path: Path | str, record: Mapping[str, Any], *, marker_name: str = "COMPLETED.json",
                          required: Iterable[str] = REQUIRED_RECORD_FIELDS) -> str:
    """Publish record, then completion marker last."""
    validate_record(record, required=required, artifact_name=str(path))
    payload = dict(record)
    artifact_hash = atomic_write_json(path, payload)
    marker = Path(path).parent / marker_name
    atomic_write_json(marker, completed_marker_payload(artifact_path=Path(path), artifact_sha256=artifact_hash))
    return artifact_hash


def validate_completed_artifact(path: Path | str, *, marker_name: str = "COMPLETED.json") -> dict[str, Any]:
    destination = Path(path)
    marker = destination.parent / marker_name
    if not destination.exists() or not marker.exists():
        raise ArtifactError(f"Incomplete artifact: {destination} and its completion marker are required.")
    try:
        value = json.loads(destination.read_text(encoding="utf-8"))
        completion = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactError(f"Cannot read completed artifact {destination}: {exc}") from exc
    expected = sha256_json(value)
    if completion.get("artifact_sha256") != expected:
        raise ArtifactError(f"Completion marker hash mismatch for {destination}.")
    if completion.get("completion_status") != "completed":
        raise ArtifactError(f"Completion marker is not completed for {destination}.")
    return value


def validate_resume_directory(directory: Path | str, expected_hashes: Mapping[str, str]) -> None:
    """Resume only from complete, hash-matching child artifacts."""
    root = Path(directory)
    for relative, expected in expected_hashes.items():
        path = root / relative
        validate_completed_artifact(path)
        actual = sha256_file(path)
        if actual != expected:
            raise ArtifactError(f"Resume hash mismatch for {relative}.")
