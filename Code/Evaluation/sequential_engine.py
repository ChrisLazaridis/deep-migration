"""Raw-before-truth chronological inference with hash-chained safe resume."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from Scientific_Protocol.artifacts import (
    ArtifactError,
    atomic_write_json,
    sha256_array,
    sha256_file,
    sha256_json,
    utc_now,
)
from Temporal_Evaluation import (
    GraphArtifacts,
    SequentialState,
    build_prediction_ledger,
    summarize_prediction_ledger,
)

from Comparison.io import (
    atomic_joblib_dump,
    atomic_parquet_write,
    joblib_load_checked,
    parquet_read_checked,
)

from .contracts import (
    RAW_LEDGER_SCHEMA,
    SCORED_LEDGER_SCHEMA,
    FrozenAdapter,
    ModelDescriptor,
    PredictionRequest,
    audit_adapter_surface,
)
from .numerical_divergence import (
    NumericalDivergenceError,
    validate_prediction_domain,
    validate_divergent_prediction_ledger,
    write_once_json,
)
from .paths import EvaluationRunLayout
from .flow import canonical_log_to_flow, FlowReconstructionError


RAW_KEY_COLUMNS = (
    "Model_Identity",
    "Year_Idx",
    "Source_Index",
    "Destination_Index",
)
FORBIDDEN_RAW_COLUMNS = {
    "True_Log",
    "True_Flow",
    "Target_Observed",
    "Per_Corridor_Eval_Eligible",
    "World_Mass_Eval_Eligible",
    "Mass_Truth",
    "Mass_Truth_Available",
    "Mass_Prediction_Eligible",
    "World_Total",
    "World_Total_Available",
}


def _artifact_status(
    descriptor: ModelDescriptor, *, outer_test_accessed: bool = False
) -> dict[str, bool]:
    fixture = descriptor.entry.get("test_fixture") is True
    return {
        "test_fixture": fixture,
        "production_eligible": (
            False if fixture else descriptor.entry.get("production_eligible") is True
        ),
        "evaluation_eligible": (
            False
            if fixture
            else descriptor.entry.get(
                "evaluation_eligible",
                descriptor.entry.get("production_eligible") is True,
            )
        ),
        "outer_test_2019_2023_accessed": bool(outer_test_accessed),
    }


def _prediction_matrix(
    artifacts: GraphArtifacts,
    source: np.ndarray,
    destination: np.ndarray,
    values: np.ndarray,
) -> np.ndarray:
    matrix = np.zeros(artifacts.inference_edge_mask.shape, dtype=np.float64)
    matrix[source, destination] = values
    return matrix


def _reconstruct_real_flow(values: np.ndarray) -> np.ndarray:
    """Use canonical conversion; invalid rows remain explicit divergence evidence."""
    try:
        return canonical_log_to_flow(values, context="sequential prediction")
    except FlowReconstructionError:
        # The failed-year raw ledger is diagnostic evidence, not a scored metric
        # frame. Preserve overflow as inf rather than hiding it as NaN or clipping.
        with np.errstate(over="ignore", invalid="ignore"):
            return np.expm1(np.asarray(values, dtype=np.float64))


def _raw_ledger(
    *,
    artifacts: GraphArtifacts,
    descriptor: ModelDescriptor,
    target_index: int,
    state: SequentialState,
    pred_log: np.ndarray,
    support_status: np.ndarray | None,
    reference_log: np.ndarray | None,
    predicted_residual: np.ndarray | None,
    test_open_authorization_id: str,
    inference_code_hash: str,
) -> pd.DataFrame:
    """Construct prediction-only rows without reading current-year truth."""
    rows, columns = np.where(artifacts.inference_edge_mask)
    values = np.asarray(pred_log, dtype=np.float64).reshape(-1)
    if values.shape != (len(rows),):
        raise ArtifactError("Frozen adapter returned a malformed prediction inventory.")
    previous_flow = state.state_flow[target_index - 1, rows, columns]
    previous_source = state.lag_source[target_index - 1, rows, columns]
    status = (
        np.full(len(rows), "predicted", dtype=object)
        if support_status is None
        else np.asarray(support_status).astype(str)
    )
    if status.shape != (len(rows),):
        raise ArtifactError("Frozen adapter support-status inventory mismatch.")
    reference = (
        np.full(len(rows), np.nan, dtype=np.float64)
        if reference_log is None
        else np.asarray(reference_log, dtype=np.float64)
    )
    residual = (
        np.full(len(rows), np.nan, dtype=np.float64)
        if predicted_residual is None
        else np.asarray(predicted_residual, dtype=np.float64)
    )
    if reference.shape != (len(rows),) or residual.shape != (len(rows),):
        raise ArtifactError("Frozen adapter reference/residual inventory mismatch.")
    frame = pd.DataFrame(
        {
            "Schema_Version": RAW_LEDGER_SCHEMA,
            "Model_Family": descriptor.family,
            "Condition": descriptor.condition,
            "Model_Seed": descriptor.seed,
            "Seed_Invariant": descriptor.seed_invariant,
            "Model_Identity": descriptor.model_identity,
            "Year": int(artifacts.years[target_index]),
            "Year_Idx": int(target_index),
            "Source_Index": rows,
            "Destination_Index": columns,
            "Nationality": artifacts.node_labels[rows],
            "Destination": artifacts.node_labels[columns],
            "Corridor": [f"{source}_{destination}" for source, destination in zip(rows, columns)],
            "Predicted_Log_Flow": values,
            "Predicted_Real_Flow": _reconstruct_real_flow(values),
            "Reference_Log": reference,
            "Predicted_Residual": residual,
            "Prediction_Universe": np.ones(len(rows), dtype=bool),
            "Prev_Flow_Used": previous_flow,
            "Prev_Log_Used": np.log1p(previous_flow),
            "Prev_Lag_Source": previous_source,
            "Used_Recursive_Lag": previous_source == SequentialState.RECURSIVE,
            "Inference_Status": status,
            "Artifact_Kind": descriptor.artifact_kind,
            "Artifact_SHA256": descriptor.artifact_sha256,
            "Checkpoint_SHA256": descriptor.checkpoint_sha256,
            "Selected_Config_Hash": descriptor.selected_config_hash,
            "Feature_State_Hash": sha256_array(
                np.asarray(state.state_flow[:target_index], dtype=np.float64)
            ),
            "Inference_Code_Hash": inference_code_hash,
            "Test_Open_Authorization_ID": test_open_authorization_id,
            **_artifact_status(descriptor),
        }
    )
    if FORBIDDEN_RAW_COLUMNS & set(frame):
        raise ArtifactError("Raw prediction ledger contains evaluator-owned truth/scoring fields.")
    if frame.duplicated(list(RAW_KEY_COLUMNS)).any():
        raise ArtifactError("Raw prediction ledger contains duplicate model/year/corridor keys.")
    return frame


def _score_materialized_prediction(
    *,
    artifacts: GraphArtifacts,
    descriptor: ModelDescriptor,
    target_index: int,
    state: SequentialState,
    raw: pd.DataFrame,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray | None]:
    """Open current-year truth only after the raw ledger exists on disk."""
    model_label = descriptor.slug
    rows = raw["Source_Index"].to_numpy(dtype=int)
    columns = raw["Destination_Index"].to_numpy(dtype=int)
    values = raw["Predicted_Log_Flow"].to_numpy(dtype=np.float64)
    matrix = _prediction_matrix(artifacts, rows, columns, values)
    status = raw["Inference_Status"].astype(str).to_numpy()
    scored = build_prediction_ledger(
        artifacts,
        model_label,
        target_index,
        state,
        matrix,
        support_status=status,
    )
    canonical_keys = scored[
        ["Year_Idx", "Source_Index", "Destination_Index"]
    ].to_numpy(dtype=int)
    raw_keys = raw[
        ["Year_Idx", "Source_Index", "Destination_Index"]
    ].to_numpy(dtype=int)
    if not np.array_equal(canonical_keys, raw_keys):
        raise ArtifactError("Raw/scored ledger key ordering differs.")
    prediction_column = f"Pred_Log_{model_label}"
    if not np.array_equal(
        scored[prediction_column].to_numpy(dtype=np.float64), values
    ):
        raise ArtifactError("Scoring changed a materialized frozen prediction.")
    scored.insert(0, "Schema_Version", SCORED_LEDGER_SCHEMA)
    scored["Model_Family"] = descriptor.family
    scored["Condition"] = descriptor.condition
    scored["Model_Seed"] = descriptor.seed
    scored["Seed_Invariant"] = descriptor.seed_invariant
    scored["Model_Identity"] = descriptor.model_identity
    scored["Artifact_Kind"] = descriptor.artifact_kind
    scored["Artifact_SHA256"] = descriptor.artifact_sha256
    scored["Checkpoint_SHA256"] = descriptor.checkpoint_sha256
    scored["Selected_Config_Hash"] = descriptor.selected_config_hash
    scored["Raw_Prediction_Ledger_SHA256"] = sha256_json(
        raw.to_dict(orient="list")
    )
    for name, value in _artifact_status(
        descriptor, outer_test_accessed=True
    ).items():
        scored[name] = value
    return scored, matrix, status


def _state_payload(
    state: SequentialState,
    *,
    descriptor: ModelDescriptor,
    target_year: int,
    predecessor_state_hash: str,
) -> dict[str, Any]:
    return {
        "schema_version": "scientific_sequential_state_snapshot_v1",
        "model_identity": descriptor.model_identity,
        "artifact_kind": descriptor.artifact_kind,
        "artifact_sha256": descriptor.artifact_sha256,
        "target_year": int(target_year),
        "next_target_index": int(state._next_target_idx),
        "predecessor_state_hash": predecessor_state_hash,
        "state_flow": np.asarray(state.state_flow),
        "lag_source": np.asarray(state.lag_source),
        "prediction_log": np.asarray(state.prediction_log),
        "support_status": np.asarray(state.support_status),
        "future_safe_state": np.asarray(state._future_safe_state),
        **_artifact_status(descriptor, outer_test_accessed=True),
    }


def _restore_state(
    state: SequentialState,
    payload: Mapping[str, Any],
    *,
    descriptor: ModelDescriptor,
    expected_year: int,
    predecessor_state_hash: str,
) -> None:
    if (
        payload.get("schema_version")
        != "scientific_sequential_state_snapshot_v1"
        or payload.get("model_identity") != descriptor.model_identity
        or payload.get("artifact_kind") != descriptor.artifact_kind
        or payload.get("artifact_sha256") != descriptor.artifact_sha256
        or int(payload.get("target_year", -1)) != int(expected_year)
        or payload.get("predecessor_state_hash") != predecessor_state_hash
    ):
        raise ArtifactError("Sequential resume snapshot identity mismatch.")
    shape = state.artifacts.shape
    for field in (
        "state_flow",
        "lag_source",
        "prediction_log",
        "support_status",
        "future_safe_state",
    ):
        if np.asarray(payload[field]).shape != shape:
            raise ArtifactError(f"Sequential resume snapshot {field} shape mismatch.")
    state.state_flow = np.asarray(payload["state_flow"]).copy()
    state.lag_source = np.asarray(payload["lag_source"]).copy()
    state.prediction_log = np.asarray(payload["prediction_log"]).copy()
    state.support_status = np.asarray(payload["support_status"]).copy()
    state._future_safe_state = np.asarray(payload["future_safe_state"]).copy()
    state._next_target_idx = int(payload["next_target_index"])


def _read_json(path: Path, *, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactError(f"Malformed {label}: {exc}") from exc
    if not isinstance(value, dict):
        raise ArtifactError(f"{label} must be a JSON object.")
    return value


def _divergence_payload(
    *,
    layout: EvaluationRunLayout,
    descriptor: ModelDescriptor,
    year: int,
    target_years: Sequence[int],
    raw_path: Path,
    raw_hash: str,
    report: Any,
    predecessor_hash: str,
    evaluation_identity_hash: str,
    outer_test_identity_hash: str,
    test_open_authorization_id: str,
    evaluation_roster_hash: str | None,
    evaluation_code_hash: str | None,
    repair_authorization_hash: str | None,
) -> dict[str, Any]:
    downstream = [int(value) for value in target_years if int(value) > int(year)]
    diagnostics = report.to_dict()
    return {
        "schema_version": "scientific_numerical_divergence_v1",
        "status": "numerical_divergence",
        "completion_status": "numerical_divergence",
        "model_identity": descriptor.model_identity,
        "model_slug": descriptor.slug,
        "family": descriptor.family,
        "condition": descriptor.condition,
        "seed": descriptor.seed,
        "artifact_kind": descriptor.artifact_kind,
        "artifact_sha256": descriptor.artifact_sha256,
        "checkpoint_sha256": descriptor.checkpoint_sha256,
        "selected_config_hash": descriptor.selected_config_hash,
        "failed_year": int(year),
        "reason_code": report.reason_codes[0],
        "reason_codes": list(report.reason_codes),
        "prediction_ledger_path": raw_path.relative_to(layout.results_root).as_posix(),
        "prediction_ledger_sha256": raw_hash,
        "numerical_diagnostics": diagnostics,
        "predicted_log_finite": report.predicted_log_finite,
        "max_finite_predicted_log": report.max_finite_predicted_log,
        "min_finite_predicted_log": report.min_finite_predicted_log,
        "count_outside_real_flow_representable_range": (
            report.count_outside_real_flow_representable_range
        ),
        "numerical_representability_threshold": (
            report.numerical_representability_threshold
        ),
        "run_identity_hash": evaluation_identity_hash,
        "evaluation_identity_hash": evaluation_identity_hash,
        "evaluation_roster_hash": evaluation_roster_hash,
        "evaluation_code_hash": evaluation_code_hash,
        "repair_authorization_hash": repair_authorization_hash,
        "outer_test_identity_hash": outer_test_identity_hash,
        "test_open_authorization_id": test_open_authorization_id,
        "outer_test_status": "opened",
        "outer_test_2019_2023_accessed": True,
        "production_eligible": descriptor.entry.get("production_eligible") is True,
        "evaluation_eligible": descriptor.entry.get(
            "evaluation_eligible",
            descriptor.entry.get("production_eligible") is True,
        ),
        "test_fixture": descriptor.entry.get("test_fixture") is True,
        "predecessor_state_hash": predecessor_hash,
        "state_continuation_defined": False,
        "downstream_years_not_run": downstream,
        "downstream_years_reason_code": (
            "recursive_state_undefined_after_numerical_divergence"
        ),
        "created_at_utc": utc_now(),
    }


def _trajectory_terminal_payload(
    *,
    layout: EvaluationRunLayout,
    descriptor: ModelDescriptor,
    completed_years: Sequence[int],
    divergence: Mapping[str, Any],
    divergence_hash: str,
    evaluation_identity_hash: str,
    evaluation_roster_hash: str | None,
    evaluation_code_hash: str | None,
    repair_authorization_hash: str | None,
) -> dict[str, Any]:
    failed_year = int(divergence["failed_year"])
    downstream = [
        int(value)
        for value in divergence["downstream_years_not_run"]
    ]
    divergence_path = layout.numerical_divergence(descriptor.slug, failed_year)
    return {
        "schema_version": "scientific_evaluation_trajectory_terminal_v1",
        "status": "numerical_divergence",
        "completion_status": "numerical_divergence",
        "model_identity": descriptor.model_identity,
        "model_slug": descriptor.slug,
        "family": descriptor.family,
        "condition": descriptor.condition,
        "seed": descriptor.seed,
        "first_divergent_year": failed_year,
        "normally_completed_years": [int(value) for value in completed_years],
        "downstream_years_not_run": downstream,
        "downstream_years_reason_code": (
            "recursive_state_undefined_after_numerical_divergence"
        ),
        "divergence_artifact_path": divergence_path.relative_to(
            layout.results_root
        ).as_posix(),
        "divergence_artifact_sha256": divergence_hash,
        "run_identity_hash": evaluation_identity_hash,
        "evaluation_identity_hash": evaluation_identity_hash,
        "evaluation_roster_hash": evaluation_roster_hash,
        "evaluation_code_hash": evaluation_code_hash,
        "repair_authorization_hash": repair_authorization_hash,
        "outer_test_identity_hash": divergence["outer_test_identity_hash"],
        "outer_test_status": "opened",
        "outer_test_2019_2023_accessed": True,
        "production_eligible": divergence["production_eligible"],
        "evaluation_eligible": divergence["evaluation_eligible"],
        "test_fixture": divergence["test_fixture"],
        "created_at_utc": divergence["created_at_utc"],
    }


def _validate_divergence_resume(
    *,
    layout: EvaluationRunLayout,
    descriptor: ModelDescriptor,
    target_year: int,
    target_years: Sequence[int],
    completed_years: Sequence[int],
    predecessor_hash: str,
    evaluation_identity_hash: str,
    outer_test_identity_hash: str,
    test_open_authorization_id: str,
    evaluation_roster_hash: str | None,
    evaluation_code_hash: str | None,
    repair_authorization_hash: str | None,
) -> tuple[dict[str, Any], dict[str, Any], str, str]:
    divergence_path = layout.numerical_divergence(descriptor.slug, target_year)
    terminal_path = layout.trajectory_terminal(descriptor.slug)
    if not divergence_path.is_file() or not terminal_path.is_file():
        raise ArtifactError("Numerical-divergence trajectory publication is partial.")
    divergence = _read_json(divergence_path, label="numerical-divergence artifact")
    terminal = _read_json(terminal_path, label="trajectory terminal artifact")
    expected_identity = {
        "model_identity": descriptor.model_identity,
        "model_slug": descriptor.slug,
        "failed_year": int(target_year),
        "run_identity_hash": evaluation_identity_hash,
        "evaluation_identity_hash": evaluation_identity_hash,
        "evaluation_roster_hash": evaluation_roster_hash,
        "evaluation_code_hash": evaluation_code_hash,
        "repair_authorization_hash": repair_authorization_hash,
        "outer_test_identity_hash": outer_test_identity_hash,
        "test_open_authorization_id": test_open_authorization_id,
        "status": "numerical_divergence",
        "completion_status": "numerical_divergence",
    }
    if any(divergence.get(key) != value for key, value in expected_identity.items()):
        raise ArtifactError("Numerical-divergence artifact identity mismatch.")
    if divergence.get("predecessor_state_hash") != predecessor_hash:
        raise ArtifactError("Numerical-divergence predecessor-state hash mismatch.")
    raw_path = layout.raw_year_ledger(descriptor.slug, target_year)
    if (
        divergence.get("prediction_ledger_path")
        != raw_path.relative_to(layout.results_root).as_posix()
        or not raw_path.is_file()
        or sha256_file(raw_path) != divergence.get("prediction_ledger_sha256")
    ):
        raise ArtifactError("Numerical-divergence prediction ledger hash mismatch.")
    for path in (
        layout.scored_year_ledger(descriptor.slug, target_year),
        layout.state_snapshot(descriptor.slug, target_year),
        layout.year_completion(descriptor.slug, target_year),
    ):
        if path.exists():
            raise ArtifactError(
                "Numerical-divergence year contains a normal scoring artifact."
            )
    validate_divergent_prediction_ledger(
        raw_path=raw_path,
        expected_sha256=divergence["prediction_ledger_sha256"],
        expected_diagnostics=divergence["numerical_diagnostics"],
    )
    if divergence.get("evaluation_roster_hash") != evaluation_roster_hash:
        raise ArtifactError("Numerical-divergence roster identity mismatch.")
    if (
        divergence.get("evaluation_code_hash") != evaluation_code_hash
        or divergence.get("repair_authorization_hash") != repair_authorization_hash
    ):
        raise ArtifactError("Numerical-divergence evaluator provenance mismatch.")
    expected_terminal = {
        "model_identity": descriptor.model_identity,
        "model_slug": descriptor.slug,
        "first_divergent_year": int(target_year),
        "normally_completed_years": [int(value) for value in completed_years],
        "downstream_years_not_run": [
            int(value) for value in target_years if int(value) > int(target_year)
        ],
        "divergence_artifact_path": divergence_path.relative_to(
            layout.results_root
        ).as_posix(),
        "divergence_artifact_sha256": sha256_file(divergence_path),
        "run_identity_hash": evaluation_identity_hash,
        "evaluation_identity_hash": evaluation_identity_hash,
        "outer_test_identity_hash": outer_test_identity_hash,
        "status": "numerical_divergence",
        "completion_status": "numerical_divergence",
    }
    if any(terminal.get(key) != value for key, value in expected_terminal.items()):
        raise ArtifactError("Trajectory terminal identity mismatch.")
    if terminal.get("evaluation_roster_hash") != evaluation_roster_hash:
        raise ArtifactError("Trajectory terminal roster identity mismatch.")
    if (
        terminal.get("evaluation_code_hash") != evaluation_code_hash
        or terminal.get("repair_authorization_hash") != repair_authorization_hash
    ):
        raise ArtifactError("Trajectory terminal evaluator provenance mismatch.")
    for future_year in target_years:
        if int(future_year) <= int(target_year):
            continue
        future_paths = (
            layout.raw_year_ledger(descriptor.slug, future_year),
            layout.scored_year_ledger(descriptor.slug, future_year),
            layout.state_snapshot(descriptor.slug, future_year),
            layout.year_completion(descriptor.slug, future_year),
            layout.numerical_divergence(descriptor.slug, future_year),
        )
        if any(path.exists() for path in future_paths):
            raise ArtifactError("Trajectory has artifacts after numerical divergence.")
    return (
        divergence,
        terminal,
        sha256_file(divergence_path),
        sha256_file(terminal_path),
    )


def _divergent_unit_record(
    *,
    layout: EvaluationRunLayout,
    descriptor: ModelDescriptor,
    completed_years: Sequence[int],
    divergence: Mapping[str, Any],
    divergence_hash: str,
    terminal_hash: str,
    events: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    return {
        "model_identity": descriptor.model_identity,
        "model_slug": descriptor.slug,
        "trajectory_status": "numerical_divergence",
        "completion_status": "numerical_divergence",
        "completed_years": [int(value) for value in completed_years],
        "completed_year_count": len(completed_years),
        "divergent_year": int(divergence["failed_year"]),
        "downstream_years_not_run": list(divergence["downstream_years_not_run"]),
        "raw_ledger_path": divergence["prediction_ledger_path"],
        "raw_ledger_sha256": divergence["prediction_ledger_sha256"],
        "divergence_artifact_path": layout.numerical_divergence(
            descriptor.slug, int(divergence["failed_year"])
        ).relative_to(layout.results_root).as_posix(),
        "divergence_artifact_sha256": divergence_hash,
        "trajectory_terminal_path": layout.trajectory_terminal(
            descriptor.slug
        ).relative_to(layout.results_root).as_posix(),
        "trajectory_terminal_sha256": terminal_hash,
        "prediction_materialized_before_truth": True,
        "outer_test_identity_hash": divergence["outer_test_identity_hash"],
        "outer_test_status": "opened",
        "outer_test_2019_2023_accessed": True,
        "artifact_kind": descriptor.artifact_kind,
        "artifact_sha256": descriptor.artifact_sha256,
        "checkpoint_sha256": descriptor.checkpoint_sha256,
        "production_eligible": divergence["production_eligible"],
        "evaluation_eligible": divergence["evaluation_eligible"],
        "test_fixture": divergence["test_fixture"],
        "event_log": list(events),
        "completed_at_utc": utc_now(),
    }


def run_frozen_model(
    *,
    artifacts: GraphArtifacts,
    adapter: FrozenAdapter,
    descriptor: ModelDescriptor,
    target_years: Sequence[int],
    layout: EvaluationRunLayout,
    evaluation_identity_hash: str,
    outer_test_identity_hash: str,
    test_open_authorization_id: str,
    inference_code_hash: str,
    evaluation_roster_hash: str | None = None,
    evaluation_code_hash: str | None = None,
    repair_authorization_hash: str | None = None,
) -> dict[str, Any]:
    """Predict/score one model chronologically with completed-year resume only."""
    audit_adapter_surface(adapter)
    years = tuple(int(value) for value in target_years)
    indices = tuple(artifacts.year_index(year) for year in years)
    if indices != tuple(range(indices[0], indices[0] + len(indices))):
        raise ArtifactError("Frozen evaluation years must be chronological and contiguous.")
    state = SequentialState(artifacts, descriptor.model_identity, indices[0])
    predecessor_hash = sha256_json(
        {
            "model_identity": descriptor.model_identity,
            "initial_state": sha256_array(state.state_flow[: indices[0]]),
            "initial_lag_source": sha256_array(
                state.lag_source[: indices[0]].astype("S30")
            ),
        }
    )
    rows, columns = np.where(artifacts.inference_edge_mask)
    raw_blocks: list[pd.DataFrame] = []
    scored_blocks: list[pd.DataFrame] = []
    events: list[dict[str, Any]] = []
    completed_years: list[int] = []
    for target_index, year in zip(indices, years):
        raw_path = layout.raw_year_ledger(descriptor.slug, year)
        scored_path = layout.scored_year_ledger(descriptor.slug, year)
        snapshot_path = layout.state_snapshot(descriptor.slug, year)
        marker_path = layout.year_completion(descriptor.slug, year)
        divergence_path = layout.numerical_divergence(descriptor.slug, year)
        terminal_path = layout.trajectory_terminal(descriptor.slug)
        terminal_applies = False
        if terminal_path.exists():
            terminal_probe = _read_json(
                terminal_path, label="trajectory terminal artifact"
            )
            try:
                first_divergent_year = int(
                    terminal_probe["first_divergent_year"]
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise ArtifactError("Trajectory terminal lacks first divergent year.") from exc
            if year > first_divergent_year:
                raise ArtifactError(
                    "Trajectory execution continued after numerical divergence."
                )
            terminal_applies = year == first_divergent_year
        if divergence_path.exists():
            terminal_applies = True
        if terminal_applies:
            if not terminal_path.exists() or not divergence_path.exists():
                raise ArtifactError(
                    "Numerical-divergence trajectory publication is partial."
                )
            divergence, _, divergence_hash, terminal_hash = _validate_divergence_resume(
                layout=layout,
                descriptor=descriptor,
                target_year=year,
                target_years=years,
                completed_years=completed_years,
                predecessor_hash=predecessor_hash,
                evaluation_identity_hash=evaluation_identity_hash,
                outer_test_identity_hash=outer_test_identity_hash,
                test_open_authorization_id=test_open_authorization_id,
                evaluation_roster_hash=evaluation_roster_hash,
                evaluation_code_hash=evaluation_code_hash,
                repair_authorization_hash=repair_authorization_hash,
            )
            events.append(
                {
                    "year": year,
                    "event": "validated_resume_numerical_divergence",
                    "divergence_artifact_sha256": divergence_hash,
                }
            )
            return _divergent_unit_record(
                layout=layout,
                descriptor=descriptor,
                completed_years=completed_years,
                divergence=divergence,
                divergence_hash=divergence_hash,
                terminal_hash=terminal_hash,
                events=events,
            )
        present = (
            raw_path.exists(),
            scored_path.exists(),
            snapshot_path.exists(),
            marker_path.exists(),
        )
        if any(present) and not all(present):
            raise ArtifactError(f"Evaluation year unit is partial: {descriptor.slug}/{year}.")
        if all(present):
            try:
                marker = json.loads(marker_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ArtifactError(f"Malformed evaluation year marker: {exc}") from exc
            expected_marker = {
                "schema_version": "scientific_evaluation_year_completion_v1",
                "completion_status": "completed",
                "model_identity": descriptor.model_identity,
                "target_year": year,
                "artifact_kind": descriptor.artifact_kind,
                "artifact_sha256": descriptor.artifact_sha256,
                "checkpoint_sha256": descriptor.checkpoint_sha256,
                "evaluation_identity_hash": evaluation_identity_hash,
                "outer_test_identity_hash": outer_test_identity_hash,
                "predecessor_state_hash": predecessor_hash,
                "raw_ledger_sha256": sha256_file(raw_path),
                "scored_ledger_sha256": sha256_file(scored_path),
                "state_snapshot_sha256": sha256_file(snapshot_path),
                "prediction_materialized_before_truth": True,
                **_artifact_status(descriptor, outer_test_accessed=True),
            }
            if marker != expected_marker:
                raise ArtifactError("Evaluation resume marker/lineage mismatch.")
            raw = parquet_read_checked(raw_path, marker["raw_ledger_sha256"])
            scored = parquet_read_checked(
                scored_path, marker["scored_ledger_sha256"]
            )
            for frame, label in ((raw, "raw"), (scored, "scored")):
                if (
                    set(frame["Model_Identity"].astype(str))
                    != {descriptor.model_identity}
                    or set(frame["Artifact_Kind"].astype(str))
                    != {descriptor.artifact_kind}
                    or set(frame["Artifact_SHA256"].astype(str))
                    != {descriptor.artifact_sha256}
                    or set(frame["Selected_Config_Hash"].astype(str))
                    != {str(descriptor.selected_config_hash)}
                ):
                    raise ArtifactError(
                        f"Evaluation resume {label} ledger model/config identity mismatch."
                    )
            snapshot = joblib_load_checked(
                snapshot_path, marker["state_snapshot_sha256"]
            )
            _restore_state(
                state,
                snapshot,
                descriptor=descriptor,
                expected_year=year,
                predecessor_state_hash=predecessor_hash,
            )
            predecessor_hash = marker["state_snapshot_sha256"]
            raw_blocks.append(raw)
            scored_blocks.append(scored)
            completed_years.append(year)
            events.append({"year": year, "event": "validated_resume"})
            continue

        state_before = state.state_before(target_index)
        request = PredictionRequest(
            target_index=target_index,
            target_year=year,
            source_indices=rows.copy(),
            destination_indices=columns.copy(),
            state_before=state_before,
        )
        output = adapter.predict(request)
        raw = _raw_ledger(
            artifacts=artifacts,
            descriptor=descriptor,
            target_index=target_index,
            state=state,
            pred_log=output.pred_log,
            support_status=output.support_status,
            reference_log=output.reference_log,
            predicted_residual=output.predicted_residual,
            test_open_authorization_id=test_open_authorization_id,
            inference_code_hash=inference_code_hash,
        )
        raw_hash = atomic_parquet_write(raw_path, raw)
        events.append(
            {
                "year": year,
                "event": "prediction_ledger_materialized",
                "raw_ledger_sha256": raw_hash,
            }
        )
        # Force scoring to consume the immutable bytes just published.
        materialized_raw = parquet_read_checked(raw_path, raw_hash)
        try:
            report = validate_prediction_domain(
                materialized_raw["Predicted_Log_Flow"].to_numpy(dtype=np.float64),
                prediction_keys=materialized_raw[
                    ["Source_Index", "Destination_Index"]
                ].to_numpy(dtype=np.int64),
                auxiliary_outputs={
                    "reference_log": output.reference_log,
                    "predicted_residual": output.predicted_residual,
                },
            )
        except NumericalDivergenceError as exc:
            divergence = _divergence_payload(
                layout=layout,
                descriptor=descriptor,
                year=year,
                target_years=years,
                raw_path=raw_path,
                raw_hash=raw_hash,
                report=exc.report,
                predecessor_hash=predecessor_hash,
                evaluation_identity_hash=evaluation_identity_hash,
                outer_test_identity_hash=outer_test_identity_hash,
                test_open_authorization_id=test_open_authorization_id,
                evaluation_roster_hash=evaluation_roster_hash,
                evaluation_code_hash=evaluation_code_hash,
                repair_authorization_hash=repair_authorization_hash,
            )
            divergence_hash = write_once_json(
                divergence_path,
                divergence,
                label="numerical-divergence artifact",
            )
            terminal = _trajectory_terminal_payload(
                layout=layout,
                descriptor=descriptor,
                completed_years=completed_years,
                divergence=divergence,
                divergence_hash=divergence_hash,
                evaluation_identity_hash=evaluation_identity_hash,
                evaluation_roster_hash=evaluation_roster_hash,
                evaluation_code_hash=evaluation_code_hash,
                repair_authorization_hash=repair_authorization_hash,
            )
            terminal_hash = write_once_json(
                terminal_path,
                terminal,
                label="trajectory terminal artifact",
            )
            events.append(
                {
                    "year": year,
                    "event": "numerical_divergence",
                    "divergence_artifact_sha256": divergence_hash,
                    "downstream_years_not_run": divergence[
                        "downstream_years_not_run"
                    ],
                }
            )
            return _divergent_unit_record(
                layout=layout,
                descriptor=descriptor,
                completed_years=completed_years,
                divergence=divergence,
                divergence_hash=divergence_hash,
                terminal_hash=terminal_hash,
                events=events,
            )
        scored, prediction_matrix, status = _score_materialized_prediction(
            artifacts=artifacts,
            descriptor=descriptor,
            target_index=target_index,
            state=state,
            raw=materialized_raw,
        )
        events.append({"year": year, "event": "current_year_truth_opened"})
        scored_hash = atomic_parquet_write(scored_path, scored)
        state.update_after_prediction(
            target_index, prediction_matrix, support_status=status
        )
        snapshot = _state_payload(
            state,
            descriptor=descriptor,
            target_year=year,
            predecessor_state_hash=predecessor_hash,
        )
        state_hash = atomic_joblib_dump(snapshot_path, snapshot)
        marker = {
            "schema_version": "scientific_evaluation_year_completion_v1",
            "completion_status": "completed",
            "model_identity": descriptor.model_identity,
            "target_year": year,
            "artifact_kind": descriptor.artifact_kind,
            "artifact_sha256": descriptor.artifact_sha256,
            "checkpoint_sha256": descriptor.checkpoint_sha256,
            "evaluation_identity_hash": evaluation_identity_hash,
            "outer_test_identity_hash": outer_test_identity_hash,
            "predecessor_state_hash": predecessor_hash,
            "raw_ledger_sha256": raw_hash,
            "scored_ledger_sha256": scored_hash,
            "state_snapshot_sha256": state_hash,
            "prediction_materialized_before_truth": True,
            **_artifact_status(descriptor, outer_test_accessed=True),
        }
        atomic_write_json(marker_path, marker)
        predecessor_hash = state_hash
        raw_blocks.append(materialized_raw)
        scored_blocks.append(scored)
        completed_years.append(year)
    raw_all = pd.concat(raw_blocks, ignore_index=True)
    scored_all = pd.concat(scored_blocks, ignore_index=True)
    if raw_all.duplicated(list(RAW_KEY_COLUMNS)).any():
        raise ArtifactError("Consolidated raw ledger has duplicate keys.")
    raw_hash = atomic_parquet_write(layout.raw_ledger(descriptor.slug), raw_all)
    scored_hash = atomic_parquet_write(
        layout.scored_ledger(descriptor.slug), scored_all
    )
    audit = summarize_prediction_ledger(scored_all, descriptor.slug)
    audit["Model_Identity"] = descriptor.model_identity
    audit["Artifact_Kind"] = descriptor.artifact_kind
    audit["Artifact_SHA256"] = descriptor.artifact_sha256
    audit["Checkpoint_SHA256"] = descriptor.checkpoint_sha256
    for name, value in _artifact_status(
        descriptor, outer_test_accessed=True
    ).items():
        audit[name] = value
    audit_path = layout.protocol_audit(descriptor.slug)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit.to_csv(audit_path, index=False)
    return {
        "model_identity": descriptor.model_identity,
        "model_slug": descriptor.slug,
        "trajectory_status": "completed",
        "completion_status": "completed",
        "completed_years": [int(value) for value in completed_years],
        "completed_year_count": len(completed_years),
        "divergent_year": None,
        "raw_ledger_path": layout.raw_ledger(descriptor.slug)
        .relative_to(layout.results_root)
        .as_posix(),
        "raw_ledger_sha256": raw_hash,
        "scored_ledger_path": layout.scored_ledger(descriptor.slug)
        .relative_to(layout.results_root)
        .as_posix(),
        "scored_ledger_sha256": scored_hash,
        "protocol_audit_path": audit_path.relative_to(
            layout.results_root
        ).as_posix(),
        "protocol_audit_sha256": sha256_file(audit_path),
        "prediction_materialized_before_truth": True,
        "outer_test_identity_hash": outer_test_identity_hash,
        "event_log": events,
        "final_state_snapshot_sha256": predecessor_hash,
        "completed_at_utc": utc_now(),
        **_artifact_status(descriptor, outer_test_accessed=True),
    }


def validate_ledger_parity(
    ledgers: Mapping[str, pd.DataFrame],
) -> dict[str, Any]:
    """Require identical keys and truth-defined scoring/mass inventories."""
    if not ledgers:
        raise ArtifactError("Ledger parity requires at least one model.")
    key_columns = ["Year_Idx", "Source_Index", "Destination_Index"]
    parity_columns = [
        "Target_Observed",
        "True_Log",
        "True_Flow",
        "Inference_Eligible",
        "Per_Corridor_Eval_Eligible",
        "World_Mass_Eval_Eligible",
        "World_Total",
        "World_Total_Available",
        "Expected_Bilateral_Corridor",
        "Current_Year_Observed_Country",
        "Destination_Reporting_Complete",
        "Expected_Corridor_Count",
        "Observed_Expected_Corridor_Count",
        "Missing_Expected_Corridor_Count",
        "Mass_Truth_Available",
        "Mass_Truth",
        "Mass_Truth_Source",
        "Mass_Prediction_Mask_Type",
        "Mass_Prediction_Eligible",
    ]
    reference_name, reference = next(iter(ledgers.items()))
    ordered = reference.sort_values(key_columns).reset_index(drop=True)
    signature = ordered[key_columns + parity_columns]
    for name, frame in ledgers.items():
        candidate = frame.sort_values(key_columns).reset_index(drop=True)
        if candidate.duplicated(key_columns).any():
            raise ArtifactError(f"{name} scored ledger has duplicate keys.")
        if not signature.equals(candidate[key_columns + parity_columns]):
            raise ArtifactError(
                f"Ledger key/eligibility/mass parity differs: {reference_name} vs {name}."
            )
    return {
        "validated": True,
        "model_count": len(ledgers),
        "row_count_per_model": len(ordered),
        "key_signature_hash": sha256_json(
            ordered[key_columns].to_dict(orient="list")
        ),
        "eligibility_signature_hash": sha256_json(
            ordered[key_columns + parity_columns].to_dict(orient="list")
        ),
    }
