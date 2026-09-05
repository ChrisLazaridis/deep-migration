"""Compact, atomic, hash-validated Plan-2 training logs."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Mapping

from .artifacts import (
    ArtifactError,
    atomic_write_bytes,
    atomic_write_json,
    canonical_json_bytes,
    sha256_file,
)


TRAINING_HISTORY_SCHEMA = "scientific_final_training_history_v1"
TRAINING_SUMMARY_SCHEMA = "scientific_final_training_summary_v1"


def _results_root(manifest_path: Path) -> Path:
    for parent in manifest_path.resolve().parents:
        if parent.name == "manifests":
            return parent.parent
    return manifest_path.resolve().parent


def training_log_paths(
    manifest_path: Path | str,
    *,
    family: str,
    seed: int,
    condition: str | None = None,
) -> tuple[Path, Path, Path]:
    manifest = Path(manifest_path).resolve()
    root = _results_root(manifest)
    parts = ["training_logs", str(family)]
    if condition is not None:
        parts.append(str(condition))
    parts.append(str(int(seed)))
    directory = root.joinpath(*parts)
    return root, directory / "history.jsonl", directory / "training_summary.json"


def _relative(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError as exc:
        raise ArtifactError("Training log path escapes final results root.") from exc


def _compact_record(record: Mapping[str, Any]) -> dict[str, Any]:
    value = dict(record)
    if "epoch" not in value:
        raise ArtifactError("Training history record lacks epoch.")
    if any(key.lower().startswith(("validation", "val_", "test")) for key in value):
        raise ArtifactError("Training history contains validation/test diagnostics.")
    return value


def publish_training_logs(
    *,
    manifest_path: Path | str,
    family: str,
    condition: str | None,
    seed: int,
    history: Iterable[Mapping[str, Any]],
    exact_budget: Any,
    actual_epoch_count: int,
    scope_eligible_row_count: int | None = None,
    training_sample_count: int | None = None,
    training_row_count: int | None = None,
    selected_parameter_hash: str,
    checkpoint_sha256: str,
) -> dict[str, Any]:
    records = [_compact_record(record) for record in history]
    epochs = int(actual_epoch_count)
    if epochs < 1 or len(records) != epochs:
        raise ArtifactError("Training history line count differs from actual epoch count.")
    if [int(record["epoch"]) for record in records] != list(range(1, epochs + 1)):
        raise ArtifactError("Training history epochs are not contiguous and one-based.")

    root, history_path, summary_path = training_log_paths(
        manifest_path, family=family, condition=condition, seed=seed,
    )
    history_bytes = b"".join(canonical_json_bytes(record) for record in records)
    if history_path.exists():
        if history_path.read_bytes() != history_bytes:
            raise ArtifactError("Existing training history differs; refusing resume.")
    else:
        atomic_write_bytes(history_path, history_bytes)
    history_hash = sha256_file(history_path)
    if scope_eligible_row_count is None:
        scope_eligible_row_count = training_row_count
    if training_sample_count is None:
        training_sample_count = training_row_count
    if scope_eligible_row_count is None or training_sample_count is None:
        raise ArtifactError("Training logs require scope and native sample counts.")
    summary = {
        "schema_version": TRAINING_SUMMARY_SCHEMA,
        "family": str(family),
        "condition": condition,
        "seed": int(seed),
        "exact_budget": exact_budget,
        "actual_epoch_count": epochs,
        "scope_eligible_row_count": int(scope_eligible_row_count),
        "training_sample_count": int(training_sample_count),
        "selected_parameter_hash": str(selected_parameter_hash),
        "checkpoint_sha256": str(checkpoint_sha256),
        "history_sha256": history_hash,
        "history_line_count": len(records),
        "no_validation_assertion": True,
        "no_test_assertion": True,
        "completion_status": "completed",
    }
    if summary_path.exists():
        try:
            existing = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ArtifactError(f"Existing training summary is malformed: {exc}") from exc
        if existing != summary:
            raise ArtifactError("Existing training summary differs; refusing resume.")
    else:
        atomic_write_json(summary_path, summary)
    return {
        "training_history_path": _relative(history_path, root),
        "training_history_sha256": history_hash,
        "training_summary_path": _relative(summary_path, root),
        "training_summary_sha256": sha256_file(summary_path),
    }


def validate_training_logs(
    manifest: Mapping[str, Any],
    *,
    manifest_path: Path | str,
) -> dict[str, Any]:
    required = {
        "training_history_path", "training_history_sha256",
        "training_summary_path", "training_summary_sha256",
    }
    if not required <= set(manifest):
        raise ArtifactError("Completed model manifest lacks required training logs.")
    root = _results_root(Path(manifest_path))

    def resolve(relative: Any) -> Path:
        path = Path(str(relative))
        if path.is_absolute() or ".." in path.parts:
            raise ArtifactError("Training log reference must be a safe relative path.")
        destination = (root / path).resolve()
        try:
            destination.relative_to(root.resolve())
        except ValueError as exc:
            raise ArtifactError("Training log reference escapes results root.") from exc
        return destination

    history_path = resolve(manifest["training_history_path"])
    summary_path = resolve(manifest["training_summary_path"])
    if not history_path.is_file() or not summary_path.is_file():
        raise ArtifactError("Required training log artifact is missing.")
    if sha256_file(history_path) != manifest["training_history_sha256"]:
        raise ArtifactError("Training history hash mismatch.")
    if sha256_file(summary_path) != manifest["training_summary_sha256"]:
        raise ArtifactError("Training summary hash mismatch.")
    try:
        lines = history_path.read_text(encoding="utf-8").splitlines()
        records = [json.loads(line) for line in lines]
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactError(f"Malformed training log: {exc}") from exc
    expected_epochs = int(manifest.get("exact_epoch_count", -1))
    expected_budget = (
        {
            "burn_in_epochs": int(manifest.get("burn_in_epochs", -1)),
            "post_burn_in_epochs": int(
                manifest.get("post_burn_in_epochs", -1)
            ),
            "total_epochs": expected_epochs,
        }
        if manifest.get("family") in {"fusion", "fusion_fixture"}
        else int(manifest.get("final_epoch_budget", -1))
    )
    if (
        expected_epochs < 1
        or len(records) != expected_epochs
        or [record.get("epoch") for record in records]
        != list(range(1, expected_epochs + 1))
    ):
        raise ArtifactError("Training history epoch inventory mismatch.")
    if (
        summary.get("schema_version") != TRAINING_SUMMARY_SCHEMA
        or summary.get("completion_status") != "completed"
        or summary.get("history_sha256") != manifest["training_history_sha256"]
        or summary.get("checkpoint_sha256") != manifest.get("checkpoint_sha256")
        or summary.get("actual_epoch_count") != expected_epochs
        or summary.get("exact_budget") != expected_budget
        or summary.get("history_line_count") != expected_epochs
        or summary.get("family") != manifest.get("family")
        or summary.get("condition") != manifest.get("condition")
        or summary.get("seed") != manifest.get("seed")
        or summary.get("selected_parameter_hash")
        != manifest.get("selected_config_hash")
        or summary.get("scope_eligible_row_count")
        != manifest.get("scope_eligible_row_count")
        or summary.get("training_sample_count")
        != manifest.get("training_sample_count")
        or summary.get("no_validation_assertion") is not True
        or summary.get("no_test_assertion") is not True
    ):
        raise ArtifactError("Training summary contract mismatch.")
    return summary
