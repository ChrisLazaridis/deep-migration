"""Immutable rolling-origin RF teacher ledger for historical Fusion HPO."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import pandas as pd

from .artifacts import ArtifactError, atomic_write_json, sha256_file, sha256_json, utc_now
from .constants import PROTOCOL_ID, SCHEMA_VERSION

TEACHER_REQUIRED_COLUMNS = {
    "target_year", "source_idx", "destination_idx", "pred_log", "generated_mask", "fitted_mask",
    "available_mask", "fit_cutoff_year", "train_start_year", "train_row_count", "selected_rf_config_hash",
    "rf_random_state",
}


def _readable_frame(value: pd.DataFrame | Path | str) -> pd.DataFrame:
    if isinstance(value, pd.DataFrame):
        return value.copy()
    return pd.read_parquet(value)


def validate_teacher_frame(frame: pd.DataFrame, *, selected_rf_config_hash: str | None = None) -> None:
    missing = sorted(TEACHER_REQUIRED_COLUMNS - set(frame.columns))
    if missing:
        raise ArtifactError(f"RF teacher ledger missing columns: {missing}")
    if frame.empty:
        raise ArtifactError("RF teacher ledger is empty.")
    if frame.duplicated(["target_year", "source_idx", "destination_idx"]).any():
        raise ArtifactError("RF teacher ledger contains duplicate target-year corridor keys.")
    years = frame["target_year"].astype(int)
    cutoff = frame["fit_cutoff_year"].astype(int)
    if (years > 2018).any() or (cutoff >= years).any():
        raise ArtifactError("RF teacher ledger contains outer/future or non-causal rows.")
    if not (frame["rf_random_state"].astype(int) == 42).all():
        raise ArtifactError("RF teacher ledger random state must be exactly 42.")
    for column in ("generated_mask", "fitted_mask", "available_mask"):
        if frame[column].dtype.kind not in "bui":
            raise ArtifactError(f"Teacher mask {column} must be boolean/integer.")
    available = frame["available_mask"].astype(bool)
    if (available & ~frame["generated_mask"].astype(bool)).any() or (available & ~frame["fitted_mask"].astype(bool)).any():
        raise ArtifactError("Available teacher rows must be generated and fitted.")
    if selected_rf_config_hash is not None and not (frame["selected_rf_config_hash"] == selected_rf_config_hash).all():
        raise ArtifactError("Teacher rows reference a different selected RF configuration.")
    if frame.loc[available, "pred_log"].isna().any() or not np.isfinite(frame.loc[available, "pred_log"].to_numpy(dtype=float)).all():
        raise ArtifactError("Available teacher predictions must be finite.")
    unavailable = ~available
    if np.isfinite(frame.loc[unavailable, "pred_log"].to_numpy(dtype=float)).any():
        raise ArtifactError("Unavailable teacher rows must retain a missing prediction.")


def generate_teacher_frame(*, rows: pd.DataFrame, target_years: list[int],
                           fit_predict: Callable[[pd.DataFrame, pd.DataFrame], np.ndarray],
                           selected_rf_config_hash: str, train_start_year: int,
                           key_columns: tuple[str, ...] = ("source_idx", "destination_idx")) -> pd.DataFrame:
    """Generate rolling-origin predictions; callback never receives target-year rows for fitting."""
    required = {"year", *key_columns, "fitted_feature_eligible"}
    if not required <= set(rows.columns):
        raise ArtifactError(f"Teacher source rows missing {sorted(required - set(rows.columns))}")
    output: list[pd.DataFrame] = []
    requested_years = sorted({int(year) for year in target_years})
    for target_year in requested_years:
        if target_year > 2018:
            raise ArtifactError("Teacher target years cannot include outer test.")
        fit_rows = rows.loc[(rows["year"] < target_year) & rows["fitted_feature_eligible"].astype(bool)].copy()
        target_rows = rows.loc[rows["year"] == target_year].copy()
        if target_rows.empty:
            raise ArtifactError(f"Teacher source lacks intended target-year inventory for {target_year}.")
        if fit_rows.empty:
            raise ArtifactError(f"No eligible historical RF rows precede target year {target_year}.")
        callback_result = fit_predict(fit_rows, target_rows)
        fitted = np.ones(len(target_rows), dtype=bool)
        available = np.ones(len(target_rows), dtype=bool)
        if isinstance(callback_result, Mapping):
            prediction = np.asarray(callback_result["pred_log"], dtype=np.float64).reshape(-1)
            fitted = np.asarray(callback_result.get("fitted_mask", fitted), dtype=bool).reshape(-1)
            available = np.asarray(callback_result.get("available_mask", available), dtype=bool).reshape(-1)
        elif isinstance(callback_result, tuple) and len(callback_result) == 3:
            prediction = np.asarray(callback_result[0], dtype=np.float64).reshape(-1)
            fitted = np.asarray(callback_result[1], dtype=bool).reshape(-1)
            available = np.asarray(callback_result[2], dtype=bool).reshape(-1)
        else:
            prediction = np.asarray(callback_result, dtype=np.float64).reshape(-1)
        if any(array.shape != (len(target_rows),) for array in (prediction, fitted, available)):
            raise ArtifactError("RF teacher callback returned malformed predictions/masks.")
        if np.any(available & ~fitted):
            raise ArtifactError("Available teacher rows must be fitted.")
        if np.any(available & ~np.isfinite(prediction)):
            raise ArtifactError("Available RF teacher predictions must be finite.")
        prediction = prediction.astype(np.float64, copy=True)
        prediction[~available] = np.nan
        result = target_rows.loc[:, list(key_columns)].copy()
        result["target_year"] = target_year
        result["pred_log"] = prediction
        result["generated_mask"] = np.isfinite(prediction)
        result["fitted_mask"] = fitted
        result["available_mask"] = available
        result["fit_cutoff_year"] = target_year - 1
        result["train_start_year"] = int(train_start_year)
        result["train_row_count"] = int(len(fit_rows))
        result["selected_rf_config_hash"] = selected_rf_config_hash
        result["rf_random_state"] = 42
        output.append(result)
    if not output:
        raise ArtifactError("Rolling-origin teacher generation produced no rows.")
    frame = pd.concat(output, ignore_index=True)
    validate_teacher_frame(frame, selected_rf_config_hash=selected_rf_config_hash)
    return frame


def write_teacher_ledger(frame: pd.DataFrame, root: Path | str, *, selected_rf_config_hash: str,
                         source_hashes: Mapping[str, str], data_hashes: Mapping[str, str],
                         fold_hash: str, git_commit_or_tree_hash: str) -> dict[str, Any]:
    validate_teacher_frame(frame, selected_rf_config_hash=selected_rf_config_hash)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    data_path = root / "teacher_predictions.parquet"
    existing = [data_path, root / "teacher_manifest.json", root / "COMPLETED.json"]
    if any(path.exists() for path in existing):
        if not all(path.exists() for path in existing):
            raise ArtifactError("Refusing to resume an incomplete immutable teacher ledger.")
        existing_frame = validate_teacher_ledger(root, selected_rf_config_hash=selected_rf_config_hash)
        manifest = json.loads((root / "teacher_manifest.json").read_text(encoding="utf-8"))
        if len(existing_frame) != len(frame):
            raise ArtifactError("Existing immutable teacher ledger differs from requested rows.")
        left = existing_frame.sort_values(list(TEACHER_REQUIRED_COLUMNS)).reset_index(drop=True)
        right = frame.sort_values(list(TEACHER_REQUIRED_COLUMNS)).reset_index(drop=True)
        if not left.equals(right):
            raise ArtifactError("Existing immutable teacher ledger content differs from requested rows.")
        requested_manifest_hash = sha256_json({"source_hashes": dict(source_hashes), "data_hashes": dict(data_hashes), "fold_hash": fold_hash})
        if manifest.get("provenance_request_hash") != requested_manifest_hash:
            raise ArtifactError("Existing immutable teacher ledger provenance differs from requested inputs.")
        return manifest
    try:
        temporary = root / ".teacher_predictions.parquet.tmp"
        frame.to_parquet(temporary, index=False)
        with temporary.open("r+b") as handle:
            os.fsync(handle.fileno())
        temporary.replace(data_path)
    except (ImportError, OSError, ValueError) as exc:
        raise ArtifactError("Writing immutable teacher ledger requires a Parquet engine.") from exc
    ledger_hash = sha256_file(data_path)
    causal_columns = {
        "causal_training_mask_cutoff", "causal_training_mask_hash",
        "causal_reporting_mask_cutoff", "causal_reporting_mask_hash",
    }
    if causal_columns & set(frame.columns) and not causal_columns <= set(frame.columns):
        raise ArtifactError("Teacher causal-mask provenance columns are incomplete.")
    per_target_causal_masks = None
    if causal_columns <= set(frame.columns):
        per_target_causal_masks = {
            str(int(year)): {
                key: (int(group[key].iloc[0]) if key.endswith("cutoff") else str(group[key].iloc[0]))
                for key in sorted(causal_columns | ({"prediction_universe_hash"} if "prediction_universe_hash" in frame.columns else set()))
            }
            for year, group in frame.groupby("target_year", sort=True)
        }
    manifest = {
        "schema_version": SCHEMA_VERSION, "protocol_version": PROTOCOL_ID,
        "created_at_utc": utc_now(), "producer_command": "Code/Tuning/generate_rf_teacher_ledger.py",
        "git_commit_or_tree_hash": git_commit_or_tree_hash,
        "source_hashes": dict(source_hashes), "data_hashes": dict(data_hashes), "fold_hash": fold_hash,
        "completion_status": "completed", "ledger_sha256": ledger_hash,
        "allowed_target_years": sorted(frame["target_year"].astype(int).unique().tolist()),
        "row_count": int(len(frame)), "selected_rf_config_hash": selected_rf_config_hash,
        "rf_random_state": 42, "test_accessed": False,
        "provenance_request_hash": sha256_json({"source_hashes": dict(source_hashes), "data_hashes": dict(data_hashes), "fold_hash": fold_hash}),
        "per_target_causal_masks": per_target_causal_masks,
    }
    atomic_write_json(root / "teacher_manifest.json", manifest)
    atomic_write_json(root / "COMPLETED.json", {
        "schema_version": SCHEMA_VERSION, "protocol_version": PROTOCOL_ID,
        "completion_status": "completed", "ledger_sha256": ledger_hash,
        "manifest_sha256": sha256_file(root / "teacher_manifest.json"),
    })
    return manifest


def validate_teacher_ledger(root: Path | str, *, selected_rf_config_hash: str) -> pd.DataFrame:
    root = Path(root)
    data_path = root / "teacher_predictions.parquet"
    manifest_path = root / "teacher_manifest.json"
    marker_path = root / "COMPLETED.json"
    if not data_path.exists() or not manifest_path.exists() or not marker_path.exists():
        raise ArtifactError("RF teacher ledger requires data, manifest, and completion marker.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    ledger_hash = sha256_file(data_path)
    if manifest.get("ledger_sha256") != ledger_hash or marker.get("ledger_sha256") != ledger_hash:
        raise ArtifactError("RF teacher ledger hash mismatch.")
    if manifest.get("selected_rf_config_hash") != selected_rf_config_hash or manifest.get("rf_random_state") != 42:
        raise ArtifactError("RF teacher ledger provenance mismatch.")
    if manifest.get("completion_status") != "completed" or manifest.get("test_accessed") is not False:
        raise ArtifactError("RF teacher ledger completion/protocol status is invalid.")
    frame = pd.read_parquet(data_path)
    validate_teacher_frame(frame, selected_rf_config_hash=selected_rf_config_hash)
    if int(manifest.get("row_count", -1)) != len(frame):
        raise ArtifactError("RF teacher ledger row count mismatch.")
    if sorted(frame["target_year"].astype(int).unique().tolist()) != sorted(manifest.get("allowed_target_years", [])):
        raise ArtifactError("RF teacher ledger allowed-year inventory mismatch.")
    return frame
