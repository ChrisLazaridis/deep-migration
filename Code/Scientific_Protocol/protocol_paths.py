"""Authoritative protocol-root-relative artifact ownership and resolution."""
from __future__ import annotations

from pathlib import Path, PurePosixPath

from .artifacts import ArtifactError, sha256_file


LEGACY_PATH_PARTS = {
    "Grid_Search",
    "best_params",
    "Weights",
}


def canonical_protocol_root(protocol_root: Path | str) -> Path:
    return Path(protocol_root).expanduser().resolve()


def _reject_legacy(path_text: str) -> None:
    parts = set(PurePosixPath(path_text.replace("\\", "/")).parts)
    if parts & LEGACY_PATH_PARTS or "best_params" in path_text or "tuning_" in path_text:
        raise ArtifactError("Protocol artifact path points to an untrusted legacy location.")


def store_protocol_artifact(protocol_root: Path | str, artifact_path: Path | str) -> str:
    """Return one normalized path relative to the protocol root."""
    root = canonical_protocol_root(protocol_root)
    path = Path(artifact_path).expanduser()
    path = path.resolve() if path.is_absolute() else (root / path).resolve()
    try:
        relative = path.relative_to(root)
    except ValueError as exc:
        raise ArtifactError("Artifact is outside the approved protocol root.") from exc
    text = relative.as_posix()
    if not text or text == "." or ".." in relative.parts:
        raise ArtifactError("Protocol artifact path is empty or traverses its root.")
    _reject_legacy(text)
    return text


def resolve_protocol_artifact(
    protocol_root: Path | str,
    stored_relative_path: Path | str,
    *,
    expected_sha256: str | None = None,
) -> Path:
    """Resolve and optionally hash-check one protocol-owned artifact."""
    root = canonical_protocol_root(protocol_root)
    stored = Path(stored_relative_path)
    if stored.is_absolute():
        candidate = stored.resolve()
    else:
        if ".." in stored.parts:
            raise ArtifactError("Protocol artifact path contains '..' traversal.")
        candidate = (root / stored).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ArtifactError("Artifact resolves outside the approved protocol root.") from exc
    _reject_legacy(candidate.relative_to(root).as_posix())
    if not candidate.is_file():
        raise ArtifactError(f"Protocol artifact is missing: {candidate}")
    if expected_sha256 is not None and sha256_file(candidate) != str(expected_sha256):
        raise ArtifactError("Protocol artifact hash mismatch.")
    return candidate
