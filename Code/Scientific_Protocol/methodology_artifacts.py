"""Small structural artifacts shared by canonical execution stages.

Records contain explicit scientific metadata, completion state, and durable
artifact identities required for production resume.
"""
from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .artifacts import ArtifactError

class CandidateInfeasible(ArtifactError):
    """Candidate-local scientific failure that consumes one HPO attempt."""

    def __init__(self, reason: str, diagnostics: Mapping[str, Any] | None = None):
        self.reason = str(reason)
        self.diagnostics = dict(diagnostics or {})
        super().__init__(self.reason)


UNIT_STATUSES = frozenset(
    {
        "pending", "training", "trained", "prediction_committed", "evaluated",
        "numerical_divergence", "failed",
    }
)

COHORT_STATUSES = frozenset({
    "prediction_phase", "prediction_barrier_complete", "truth_opening", "truth_revealed",
    "scoring_complete", "history_advanced", "failed",
})

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _require_sha256(value: Any, *, label: str) -> None:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise ArtifactError(f"{label} must be a lowercase SHA-256 digest.")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def methodology_json_dumps(value: Any, *, indent: int | None = None) -> str:
    """Serialize structured runtime values without hiding unsupported types."""
    def default(item: Any) -> Any:
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, np.generic):
            return item.item()
        if isinstance(item, Path):
            return str(item)
        raise TypeError(f"Object is not JSON serializable: {type(item).__name__}")

    return json.dumps(value, indent=indent, sort_keys=True, default=default)


def _json_bytes(value: Any) -> bytes:
    return (methodology_json_dumps(value, indent=2) + "\n").encode("utf-8")


def atomic_write_json(path: Path | str, value: Any) -> None:
    """Write a human-readable JSON record then atomically replace its target."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(f".{destination.name}.partial")
    try:
        with partial.open("wb") as handle:
            handle.write(_json_bytes(value))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(partial, destination)
    finally:
        partial.unlink(missing_ok=True)


def read_json_object(path: Path | str, *, label: str) -> dict[str, Any]:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactError(f"Cannot read {label}: {exc}") from exc
    if not isinstance(value, dict):
        raise ArtifactError(f"{label} must be a JSON object.")
    return value


def build_run_manifest(
    *,
    config: Mapping[str, Any],
    device: Mapping[str, Any],
    model_roster: list[Mapping[str, Any]],
    software_versions: Mapping[str, str] | None = None,
    status: str = "pending",
) -> dict[str, Any]:
    """Create a short, inspectable run manifest without recursive provenance."""
    if status not in UNIT_STATUSES:
        raise ArtifactError(f"Unsupported run status: {status}")
    return {
        "schema_version": "methodology_v2_run_manifest_v1",
        "protocol_name": str(config["protocol_name"]),
        "protocol_version": str(config["protocol_version"]),
        "run_id": str(config["run_id"]),
        "input_paths": dict(config["input_paths"]),
        "output_path": str(config["output_root"]),
        "historical_hpo_folds": list(config["historical_hpo_folds"]),
        "evaluation_years": list(config["outer_evaluation_years"]),
        "seeds": dict(config["seeds"]),
        "selected_configurations": dict(config.get("selected_configurations", {})),
        "model_roster": [dict(unit) for unit in model_roster],
        "bootstrap": dict(config["bootstrap"]),
        "surge_threshold": float(config["surge_threshold"]),
        "device": dict(device),
        "software_versions": dict(software_versions or {}),
        "completion_status": status,
        "created_at_utc": utc_now(),
    }


def validate_run_manifest(value: Mapping[str, Any]) -> dict[str, Any]:
    required = {
        "schema_version", "protocol_name", "protocol_version", "run_id",
        "input_paths", "output_path", "historical_hpo_folds",
        "evaluation_years", "seeds", "model_roster", "bootstrap",
        "surge_threshold", "device", "completion_status",
    }
    missing = sorted(required - set(value))
    if missing:
        raise ArtifactError(f"Run manifest lacks fields: {missing}")
    if value["schema_version"] != "methodology_v2_run_manifest_v1":
        raise ArtifactError("Unsupported run manifest schema.")
    if value["completion_status"] not in UNIT_STATUSES:
        raise ArtifactError("Run manifest has invalid completion status.")
    if len(set(value["evaluation_years"])) != len(value["evaluation_years"]):
        raise ArtifactError("Run manifest evaluation years must be unique.")
    return dict(value)


def unit_identity(
    *, family: str, condition: str | None, seed: int | None, target_year: int,
) -> str:
    parts = [str(family)]
    if condition:
        parts.append(str(condition))
    if seed is not None:
        parts.append(f"seed{int(seed)}")
    parts.append(f"target{int(target_year)}")
    return "__".join(parts)


def validate_unit_record(
    value: Mapping[str, Any], *, expected: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    required = {
        "schema_version", "unit_id", "model_family", "condition", "seed",
        "target_year", "training_cutoff", "selected_config_name", "status",
        "checkpoint_path", "prediction_path", "tensor_dimensions",
        "configuration",
    }
    missing = sorted(required - set(value))
    if missing:
        raise ArtifactError(f"Model-year unit lacks fields: {missing}")
    if value["schema_version"] != "methodology_v2_model_unit_v1":
        raise ArtifactError("Unsupported model-year unit schema.")
    if value["status"] not in UNIT_STATUSES:
        raise ArtifactError("Model-year unit has invalid status.")
    if int(value["training_cutoff"]) >= int(value["target_year"]):
        raise ArtifactError("A model-year unit includes its target year in training.")
    if not isinstance(value["tensor_dimensions"], Mapping):
        raise ArtifactError("Model-year tensor dimensions must be explicit metadata.")
    if not isinstance(value["configuration"], Mapping):
        raise ArtifactError("Model-year selected configuration must be explicit metadata.")
    unit = dict(value)
    test_fixture = unit.get("test_fixture") is True
    if unit["status"] in {"prediction_committed", "evaluated"} and not test_fixture:
        required_prediction = {
            "prediction_artifact_path", "prediction_artifact_sha256",
            "prediction_artifact_schema", "prediction_artifact_columns",
            "prediction_artifact_row_count",
        }
        missing_prediction = sorted(required_prediction - set(unit))
        if missing_prediction:
            raise ArtifactError(
                f"Model-year prediction state lacks fields: {missing_prediction}"
            )
        if not isinstance(unit["prediction_artifact_columns"], list):
            raise ArtifactError("Prediction artifact columns must be a list.")
        if int(unit["prediction_artifact_row_count"]) < 1:
            raise ArtifactError("Prediction artifact row count must be positive.")
        _require_sha256(
            unit["prediction_artifact_sha256"], label="Prediction artifact hash",
        )
    if unit["status"] in {"trained", "prediction_committed", "evaluated"} and not test_fixture:
        checkpoint = str(unit.get("checkpoint_path", ""))
        if checkpoint not in {"", "None"}:
            if "checkpoint_sha256" not in unit:
                raise ArtifactError("Completed model-year unit lacks checkpoint hash metadata.")
            if not unit["checkpoint_sha256"]:
                raise ArtifactError("Completed model-year unit has an empty checkpoint hash.")
            _require_sha256(unit["checkpoint_sha256"], label="Checkpoint hash")
    if unit["status"] == "evaluated" and not test_fixture:
        scored_path = str(unit.get("prediction_path", ""))
        if not scored_path or scored_path == "None":
            raise ArtifactError("Evaluated model-year unit lacks a scored artifact path.")
        if not unit.get("scored_artifact_sha256"):
            raise ArtifactError("Evaluated model-year unit lacks scored artifact hash metadata.")
        _require_sha256(unit["scored_artifact_sha256"], label="Scored artifact hash")
    if "event_log" in unit:
        if (
            not isinstance(unit["event_log"], list)
            or not all(isinstance(item, str) for item in unit["event_log"])
        ):
            raise ArtifactError("Model-year event_log must be a list of strings.")
    if expected is not None:
        for key, requested in expected.items():
            if unit.get(key) != requested:
                raise ArtifactError(f"Model-year unit mismatch in {key}.")
    return unit


def write_unit_record(path: Path | str, value: Mapping[str, Any]) -> dict[str, Any]:
    unit = validate_unit_record(value)
    atomic_write_json(path, unit)
    return unit


def build_unit_record(
    *,
    model_family: str,
    condition: str | None,
    seed: int | None,
    target_year: int,
    training_cutoff: int,
    selected_config_name: str,
    checkpoint_path: str,
    prediction_path: str,
    tensor_dimensions: Mapping[str, int | list[int]],
    status: str = "pending",
    configuration: Mapping[str, Any] | None = None,
    checkpoint_schema: str | None = None,
    checkpoint_components: Mapping[str, Any] | None = None,
    tensor_dtypes: Mapping[str, str] | None = None,
    parent_selected_config_name: str | None = None,
    parent_condition: str | None = None,
    event_log: Sequence[str] | None = None,
    prediction_artifact_path: str | None = None,
    prediction_artifact_sha256: str | None = None,
    prediction_artifact_schema: str | None = None,
    prediction_artifact_columns: Sequence[str] | None = None,
    prediction_artifact_row_count: int | None = None,
    scored_artifact_sha256: str | None = None,
    checkpoint_sha256: str | None = None,
    test_fixture: bool = False,
) -> dict[str, Any]:
    record = {
        "schema_version": "methodology_v2_model_unit_v1",
        "unit_id": unit_identity(
            family=model_family, condition=condition, seed=seed,
            target_year=target_year,
        ),
        "model_family": str(model_family),
        "condition": None if condition is None else str(condition),
        "seed": None if seed is None else int(seed),
        "target_year": int(target_year),
        "training_cutoff": int(training_cutoff),
        "selected_config_name": str(selected_config_name),
        "status": str(status),
        "checkpoint_path": str(checkpoint_path),
        "prediction_path": str(prediction_path),
        "tensor_dimensions": dict(tensor_dimensions),
        "configuration": dict(configuration or {}),
        "updated_at_utc": utc_now(),
    }
    if checkpoint_schema is not None:
        record["checkpoint_schema"] = str(checkpoint_schema)
    if checkpoint_components is not None:
        record["checkpoint_components"] = dict(checkpoint_components)
    if tensor_dtypes is not None:
        record["tensor_dtypes"] = {str(key): str(value) for key, value in tensor_dtypes.items()}
    if parent_selected_config_name is not None:
        record["parent_selected_config_name"] = str(parent_selected_config_name)
    if parent_condition is not None:
        record["parent_condition"] = str(parent_condition)
    if event_log is not None:
        record["event_log"] = [str(item) for item in event_log]
    if prediction_artifact_path is not None:
        record["prediction_artifact_path"] = str(prediction_artifact_path)
    if prediction_artifact_sha256 is not None:
        record["prediction_artifact_sha256"] = str(prediction_artifact_sha256)
    if prediction_artifact_schema is not None:
        record["prediction_artifact_schema"] = str(prediction_artifact_schema)
    if prediction_artifact_columns is not None:
        record["prediction_artifact_columns"] = [str(value) for value in prediction_artifact_columns]
    if prediction_artifact_row_count is not None:
        record["prediction_artifact_row_count"] = int(prediction_artifact_row_count)
    if scored_artifact_sha256 is not None:
        record["scored_artifact_sha256"] = str(scored_artifact_sha256)
    if checkpoint_sha256 is not None:
        record["checkpoint_sha256"] = str(checkpoint_sha256)
    if test_fixture:
        record["test_fixture"] = True
    return validate_unit_record(record)


def validate_cohort_record(value: Mapping[str, Any]) -> dict[str, Any]:
    required = {
        "schema_version", "target_year", "training_cutoff", "unit_ids",
        "unit_statuses", "status", "prediction_barrier_complete",
        "truth_revealed", "scoring_complete", "history_advanced",
        "truth_open_count",
    }
    missing = sorted(required - set(value))
    if missing:
        raise ArtifactError(f"Rolling cohort record lacks fields: {missing}")
    if value["schema_version"] != "methodology_v2_rolling_cohort_v1":
        raise ArtifactError("Unsupported rolling cohort schema.")
    if value["status"] not in COHORT_STATUSES:
        raise ArtifactError("Rolling cohort has invalid status.")
    unit_ids = value["unit_ids"]
    statuses = value["unit_statuses"]
    if not isinstance(unit_ids, list) or len(set(unit_ids)) != len(unit_ids):
        raise ArtifactError("Rolling cohort unit IDs must be unique.")
    if not isinstance(statuses, Mapping) or set(statuses) != set(unit_ids):
        raise ArtifactError("Rolling cohort unit status inventory is incomplete.")
    if any(status not in UNIT_STATUSES for status in statuses.values()):
        raise ArtifactError("Rolling cohort contains an invalid unit status.")
    flags = {
        "prediction_barrier_complete": bool(value["prediction_barrier_complete"]),
        "truth_revealed": bool(value["truth_revealed"]),
        "scoring_complete": bool(value["scoring_complete"]),
        "history_advanced": bool(value["history_advanced"]),
    }
    if flags["truth_revealed"] and not flags["prediction_barrier_complete"]:
        raise ArtifactError("Rolling cohort truth was revealed before its prediction barrier.")
    if flags["scoring_complete"] and not flags["truth_revealed"]:
        raise ArtifactError("Rolling cohort scoring completed before truth reveal.")
    if flags["history_advanced"] and not flags["scoring_complete"]:
        raise ArtifactError("Rolling cohort history advanced before scoring completed.")
    try:
        truth_open_count = int(value["truth_open_count"])
    except (TypeError, ValueError) as exc:
        raise ArtifactError("Rolling cohort truth-open count is invalid.") from exc
    if truth_open_count not in {0, 1}:
        raise ArtifactError("Rolling cohort target truth must open at most once.")
    if value["status"] != "truth_opening" and flags["truth_revealed"] != (truth_open_count == 1):
        raise ArtifactError("Rolling cohort truth-open metadata is inconsistent.")
    if value["status"] == "truth_opening" and truth_open_count != 1:
        raise ArtifactError("Rolling cohort truth-opening state must reserve one truth open.")
    terminal = {"prediction_committed", "evaluated", "numerical_divergence"}
    if flags["prediction_barrier_complete"] and any(
        statuses[unit_id] not in terminal for unit_id in unit_ids
    ):
        raise ArtifactError("Rolling cohort prediction barrier has incomplete units.")
    if flags["scoring_complete"] and any(
        statuses[unit_id] not in {"evaluated", "numerical_divergence"}
        for unit_id in unit_ids
    ):
        raise ArtifactError("Rolling cohort scoring state has incomplete units.")
    if value["status"] == "prediction_barrier_complete" and not flags["prediction_barrier_complete"]:
        raise ArtifactError("Rolling cohort barrier status is missing its completion flag.")
    if value["status"] == "truth_revealed" and not flags["truth_revealed"]:
        raise ArtifactError("Rolling cohort truth-revealed status is missing its completion flag.")
    if value["status"] == "scoring_complete" and not flags["scoring_complete"]:
        raise ArtifactError("Rolling cohort scoring status is missing its completion flag.")
    if value["status"] == "history_advanced" and not flags["history_advanced"]:
        raise ArtifactError("Rolling cohort history status is missing its completion flag.")
    phase_flags = {
        "prediction_phase": (False, False, False, False),
        "prediction_barrier_complete": (True, False, False, False),
        "truth_opening": (True, False, False, False),
        "truth_revealed": (True, True, False, False),
        "scoring_complete": (True, True, True, False),
        "history_advanced": (True, True, True, True),
    }
    if value["status"] in phase_flags:
        expected_flags = phase_flags[value["status"]]
        actual_flags = tuple(flags[name] for name in (
            "prediction_barrier_complete", "truth_revealed",
            "scoring_complete", "history_advanced",
        ))
        if actual_flags != expected_flags:
            raise ArtifactError("Rolling cohort status does not match its phase flags.")
    snapshot_path = value.get("truth_snapshot_path")
    snapshot_hash = value.get("truth_snapshot_sha256")
    causal_history_advanced = bool(value.get("causal_history_advanced", False))
    if causal_history_advanced:
        if (
            value["status"] != "failed"
            or not flags["prediction_barrier_complete"]
            or flags["truth_revealed"]
            or flags["scoring_complete"]
            or flags["history_advanced"]
            or any(statuses[unit_id] != "numerical_divergence" for unit_id in unit_ids)
            or truth_open_count != 0
            or snapshot_path is not None
            or not value.get("causal_history_source")
        ):
            raise ArtifactError("All-divergent causal-history metadata is inconsistent.")
    if flags["truth_revealed"]:
        if not snapshot_path or not snapshot_hash:
            raise ArtifactError("Rolling cohort truth reveal lacks a durable snapshot identity.")
        _require_sha256(snapshot_hash, label="Rolling cohort truth snapshot hash")
    elif snapshot_hash is not None:
        raise ArtifactError("A sealed rolling cohort may not publish a truth snapshot hash.")
    if value["status"] == "truth_opening" and snapshot_path is None:
        raise ArtifactError("Rolling truth-opening state lacks its reserved snapshot path.")
    return dict(value)


def build_cohort_record(
    *, target_year: int, training_cutoff: int, unit_ids: Sequence[str],
    unit_statuses: Mapping[str, str], status: str = "prediction_phase",
    prediction_barrier_complete: bool = False, truth_revealed: bool = False,
    scoring_complete: bool = False, history_advanced: bool = False,
    truth_open_count: int = 0, truth_snapshot_path: str | None = None,
    truth_snapshot_sha256: str | None = None,
    causal_history_advanced: bool = False,
    causal_history_source: str | None = None,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "schema_version": "methodology_v2_rolling_cohort_v1",
        "target_year": int(target_year),
        "training_cutoff": int(training_cutoff),
        "unit_ids": [str(value) for value in unit_ids],
        "unit_statuses": {str(key): str(value) for key, value in unit_statuses.items()},
        "status": str(status),
        "prediction_barrier_complete": bool(prediction_barrier_complete),
        "truth_revealed": bool(truth_revealed),
        "scoring_complete": bool(scoring_complete),
        "history_advanced": bool(history_advanced),
        "truth_open_count": int(truth_open_count),
        "updated_at_utc": utc_now(),
    }
    if truth_snapshot_path is not None:
        record["truth_snapshot_path"] = str(truth_snapshot_path)
    if truth_snapshot_sha256 is not None:
        record["truth_snapshot_sha256"] = str(truth_snapshot_sha256)
    if causal_history_advanced:
        record["causal_history_advanced"] = True
        record["causal_history_source"] = str(
            causal_history_source or "provider.initial_observed_history"
        )
    return validate_cohort_record(record)


def write_cohort_record(path: Path | str, value: Mapping[str, Any]) -> dict[str, Any]:
    record = validate_cohort_record(value)
    atomic_write_json(path, record)
    return record
