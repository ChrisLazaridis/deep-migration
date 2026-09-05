"""Mandatory checkpoint schedules and manifest records."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from .artifacts import ArtifactError, atomic_write_json, sha256_file, sha256_json, utc_now
from .bootstrap import checkpoint_epochs
from .constants import PROTOCOL_ID, SCHEMA_VERSION


@dataclass(frozen=True)
class CheckpointRecord:
    epoch: int
    reason: str
    checkpoint_path: str
    checkpoint_sha256: str
    validation_ledger_path: str | None
    point_log_mae: float | None
    bootstrap_plan_id: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch": self.epoch, "reason": self.reason, "checkpoint_path": self.checkpoint_path,
            "checkpoint_sha256": self.checkpoint_sha256, "validation_ledger_path": self.validation_ledger_path,
            "point_log_mae": self.point_log_mae, "bootstrap_plan_id": self.bootstrap_plan_id,
        }


def required_checkpoint_schedule(maximum_epoch: int, interval: int) -> tuple[tuple[int, str], ...]:
    epochs = checkpoint_epochs(maximum_epoch, interval)
    return tuple((epoch, "epoch_1" if epoch == 1 else "final" if epoch == maximum_epoch else "interval") for epoch in epochs)


def write_checkpoint_manifest(path: Path | str, *, study_key: str, trial_id: str, fold_id: str,
                             model_seed: int, maximum_epoch: int, interval: int,
                             records: list[CheckpointRecord], source_hashes: Mapping[str, str],
                             data_hashes: Mapping[str, str], fold_hash: str,
                             git_commit_or_tree_hash: str) -> str:
    expected = {epoch for epoch, _ in required_checkpoint_schedule(maximum_epoch, interval)}
    actual = {record.epoch for record in records}
    if expected != actual:
        raise ArtifactError(f"Checkpoint schedule mismatch: expected {sorted(expected)}, got {sorted(actual)}")
    payload = {
        "schema_version": SCHEMA_VERSION,
        "protocol_version": PROTOCOL_ID,
        "created_at_utc": utc_now(),
        "producer_command": "checkpoint_runner",
        "git_commit_or_tree_hash": git_commit_or_tree_hash,
        "source_hashes": dict(source_hashes), "data_hashes": dict(data_hashes), "fold_hash": fold_hash,
        "completion_status": "completed",
        "study_key": study_key, "trial_id": trial_id, "fold_id": fold_id, "model_seed": int(model_seed),
        "maximum_epoch": int(maximum_epoch), "checkpoint_interval": int(interval),
        "checkpoints": [record.to_dict() for record in sorted(records, key=lambda item: item.epoch)],
        "contains_outer_test_metrics": False,
    }
    return atomic_write_json(path, payload)
