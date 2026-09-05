"""Causal, hash-free RF teacher generation for Fusion RF-distillation."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from Scientific_Protocol.methodology_artifacts import ArtifactError


RF_TEACHER_COLUMNS = (
    "target_year", "source_idx", "destination_idx", "pred_log",
    "generated_mask", "fitted_mask", "available_mask", "fit_cutoff_year",
    "train_start_year", "train_row_count", "rf_random_state",
)
RF_TEACHER_KEY = ("target_year", "source_idx", "destination_idx")


def _json_config(value: Mapping[str, Any]) -> str:
    return json.dumps(dict(value), sort_keys=True, separators=(",", ":"), default=str)


@dataclass(frozen=True)
class CausalRFTeacher:
    frame: pd.DataFrame
    selected_configuration: Mapping[str, Any]
    random_state: int = 42

    def __post_init__(self) -> None:
        validate_causal_rf_teacher_frame(
            self.frame,
            selected_configuration=self.selected_configuration,
            random_state=self.random_state,
        )

    @property
    def target_years(self) -> tuple[int, ...]:
        return tuple(sorted(self.frame["target_year"].astype(int).unique().tolist()))

    def copy(self) -> "CausalRFTeacher":
        return CausalRFTeacher(
            self.frame.copy(deep=True), dict(self.selected_configuration), int(self.random_state)
        )


def _frame_config_matches(frame: pd.DataFrame, selected_configuration: Mapping[str, Any]) -> bool:
    expected = _json_config(selected_configuration)
    if "rf_configuration" in frame:
        return bool((frame["rf_configuration"].astype(str) == expected).all())
    return True


def validate_causal_rf_teacher_frame(
    frame: pd.DataFrame,
    *,
    selected_configuration: Mapping[str, Any] | None = None,
    random_state: int = 42,
    target_years: Sequence[int] | None = None,
) -> None:
    """Validate explicit keys, masks, finite cells, and causal fit cutoffs."""
    if not isinstance(frame, pd.DataFrame):
        raise ArtifactError("Causal RF teacher must be a pandas DataFrame.")
    missing = sorted(set(RF_TEACHER_COLUMNS) - set(frame.columns))
    if missing:
        raise ArtifactError(f"Causal RF teacher is missing columns: {missing}")
    if frame.empty:
        raise ArtifactError("Causal RF teacher frame is empty.")
    if frame.duplicated(list(RF_TEACHER_KEY)).any():
        raise ArtifactError("Causal RF teacher has duplicate target-year corridor keys.")
    years = frame["target_year"].astype(int)
    cutoffs = frame["fit_cutoff_year"].astype(int)
    if (cutoffs >= years).any():
        raise ArtifactError("Causal RF teacher fit cutoff must precede target year.")
    if (frame["rf_random_state"].astype(int) != int(random_state)).any() or int(random_state) != 42:
        raise ArtifactError("Causal RF teacher random state must remain exactly 42.")
    if target_years is not None and tuple(sorted(set(years))) != tuple(sorted(set(map(int, target_years)))):
        raise ArtifactError("Causal RF teacher target-year inventory differs from requested inventory.")
    for column in ("generated_mask", "fitted_mask", "available_mask"):
        if frame[column].dtype.kind not in "biu":
            raise ArtifactError(f"Causal RF teacher mask {column} must be boolean or integer.")
    generated = frame["generated_mask"].astype(bool).to_numpy()
    fitted = frame["fitted_mask"].astype(bool).to_numpy()
    available = frame["available_mask"].astype(bool).to_numpy()
    if np.any(available & ~generated) or np.any(available & ~fitted):
        raise ArtifactError("Available RF teacher cells must be generated and fitted.")
    predictions = frame["pred_log"].to_numpy(dtype=np.float64)
    if np.any(available & ~np.isfinite(predictions)):
        raise ArtifactError("Available RF teacher predictions must be finite.")
    if np.any(~available & np.isfinite(predictions)):
        raise ArtifactError("Unavailable RF teacher cells must remain NaN.")
    if selected_configuration is not None and not _frame_config_matches(frame, selected_configuration):
        raise ArtifactError("RF teacher rows use a different selected configuration.")


def _fit_estimator(configuration: Mapping[str, Any], *, random_state: int) -> Any:
    from Tuning.tuners.rf import build_estimator

    return build_estimator(configuration, random_state=int(random_state), n_jobs=1)


def generate_causal_rf_teacher_frame(
    *,
    rows: pd.DataFrame,
    target_years: Sequence[int],
    selected_configuration: Mapping[str, Any],
    random_state: int = 42,
    feature_columns: Sequence[str] | None = None,
    train_start_year: int | None = None,
) -> pd.DataFrame:
    """Fit one RF per target year on rows strictly earlier than that target."""
    if int(random_state) != 42:
        raise ArtifactError("Canonical RF teacher random state must be 42.")
    required = {"year", "source_idx", "destination_idx", "target_available"}
    if not required <= set(rows.columns):
        raise ArtifactError(f"RF teacher source rows lack {sorted(required - set(rows.columns))}")
    features = tuple(feature_columns or (
        column for column in rows.columns
        if column not in {"year", "source_idx", "destination_idx", "target_log", "target_available", "fitted_feature_eligible"}
    ))
    if not features:
        raise ArtifactError("RF teacher source rows contain no feature columns.")
    if any(column not in rows.columns for column in features):
        raise ArtifactError("RF teacher feature column is absent from source rows.")
    source = rows.copy()
    source["year"] = source["year"].astype(int)
    source["target_available"] = source["target_available"].astype(bool)
    eligible_column = source.get("fitted_feature_eligible", True)
    source["fitted_feature_eligible"] = np.asarray(eligible_column, dtype=bool)
    output: list[pd.DataFrame] = []
    requested = tuple(sorted(set(map(int, target_years))))
    for target_year in requested:
        fit_rows = source.loc[
            (source["year"] < target_year)
            & source["fitted_feature_eligible"]
            & source["target_available"]
        ].copy()
        target_rows = source.loc[source["year"] == target_year].copy()
        if target_rows.empty:
            raise ArtifactError(f"RF teacher source lacks target-year inventory for {target_year}.")
        if fit_rows.empty:
            raise ArtifactError(f"RF teacher has no legal fit rows before {target_year}.")
        if (fit_rows["year"] >= target_year).any():
            raise ArtifactError("RF teacher fit rows include target/future years.")
        estimator = _fit_estimator(selected_configuration, random_state=random_state)
        estimator.fit(fit_rows.loc[:, features], fit_rows["target_log"].to_numpy(dtype=np.float64))
        finite_features = np.isfinite(target_rows.loc[:, features].to_numpy(dtype=np.float64)).all(axis=1)
        available = finite_features
        prediction = np.full(len(target_rows), np.nan, dtype=np.float64)
        if np.any(available):
            prediction[available] = estimator.predict(target_rows.loc[available, features])
        result = target_rows.loc[:, list(RF_TEACHER_KEY[1:])].copy()
        result.insert(0, "target_year", int(target_year))
        result["pred_log"] = prediction
        result["generated_mask"] = np.isfinite(prediction)
        result["fitted_mask"] = True
        result["available_mask"] = available
        result["fit_cutoff_year"] = int(target_year) - 1
        result["train_start_year"] = int(train_start_year if train_start_year is not None else fit_rows["year"].min())
        result["train_row_count"] = int(len(fit_rows))
        result["rf_random_state"] = int(random_state)
        result["rf_configuration"] = _json_config(selected_configuration)
        output.append(result)
    if not output:
        raise ArtifactError("Causal RF teacher generation produced no rows.")
    frame = pd.concat(output, ignore_index=True)
    validate_causal_rf_teacher_frame(
        frame,
        selected_configuration=selected_configuration,
        random_state=random_state,
        target_years=requested,
    )
    return frame


def validate_causal_rf_teacher(
    value: CausalRFTeacher | pd.DataFrame,
    *,
    selected_configuration: Mapping[str, Any] | None = None,
    random_state: int = 42,
) -> CausalRFTeacher:
    if isinstance(value, CausalRFTeacher):
        value_frame = value.frame
        value_config = value.selected_configuration
        value_state = value.random_state
    else:
        value_frame = value
        value_config = selected_configuration or {}
        value_state = random_state
    validate_causal_rf_teacher_frame(
        value_frame, selected_configuration=value_config, random_state=value_state
    )
    return CausalRFTeacher(value_frame.copy(deep=True), dict(value_config), int(value_state))


# Short aliases keep call sites readable and provide one canonical public API.
build_causal_rf_teacher = generate_causal_rf_teacher_frame
validate_teacher_frame = validate_causal_rf_teacher_frame
