"""Shared missingness-aware temporal evaluation contract.

This module deliberately contains no estimator or neural-network code.  It is
the single owner of the distinction between OECD B.1 nationality-destination
truth, finite model state, sequential recursion, and evaluation ledgers.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd

from Evaluation.flow import canonical_log_to_flow, FlowReconstructionError


ARTIFACT_FILENAMES = {
    "raw_targets": "bilateral_target_flows.npy",
    "observed_mask": "bilateral_target_observed_mask.npy",
    "training_mask": "training_edge_mask.npy",
    "inference_mask": "inference_edge_mask.npy",
    "world_totals": "world_inflow_totals.npy",
    "world_available": "world_inflow_available_mask.npy",
    "expected_reporting_mask": "expected_bilateral_reporting_mask.npy",
    "comparable_mass_truth": "comparable_mass_truth.npy",
    "comparable_mass_available": "comparable_mass_truth_available_mask.npy",
    "comparable_mass_source": "comparable_mass_truth_source.npy",
    "comparable_mass_prediction_mask_type": "comparable_mass_prediction_mask_type.npy",
    "comparable_mass_expected_count": "comparable_mass_expected_corridor_count.npy",
    "comparable_mass_observed_expected_count": "comparable_mass_observed_expected_corridor_count.npy",
    "comparable_mass_missing_expected_count": "comparable_mass_missing_expected_corridor_count.npy",
    "labels": "node_labels.npy",
    "legacy_state": "adj_matrices.npy",
    "metadata": "dataset_metadata.txt",
}


def _metadata_years(path: Path, time_steps: int) -> list[int]:
    start_year = 1995
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("START_YEAR="):
                start_year = int(line.split("=", 1)[1])
                break
    return list(range(start_year, start_year + time_steps))


def _require_finite(name: str, values: np.ndarray, mask: np.ndarray | None = None) -> None:
    checked = values if mask is None else values[mask]
    if not np.all(np.isfinite(checked)):
        raise AssertionError(f"{name} contains a non-finite value where a finite value is required.")


@dataclass(frozen=True)
class GraphArtifacts:
    """Validated raw-truth and model-state inputs for one graph dataset."""

    graph_dir: Path
    node_labels: np.ndarray
    years: list[int]
    raw_targets: np.ndarray
    observed_mask: np.ndarray
    training_edge_mask: np.ndarray
    inference_edge_mask: np.ndarray
    world_totals: np.ndarray
    world_available_mask: np.ndarray
    expected_bilateral_reporting_mask: np.ndarray
    comparable_mass_truth: np.ndarray
    comparable_mass_truth_available_mask: np.ndarray
    comparable_mass_truth_source: np.ndarray
    comparable_mass_prediction_mask_type: np.ndarray
    comparable_mass_expected_corridor_count: np.ndarray
    comparable_mass_observed_expected_corridor_count: np.ndarray
    comparable_mass_missing_expected_corridor_count: np.ndarray
    legacy_finite_state: np.ndarray

    @classmethod
    def load(cls, graph_dir: Path | str) -> "GraphArtifacts":
        graph_dir = Path(graph_dir)
        paths = {key: graph_dir / value for key, value in ARTIFACT_FILENAMES.items()}
        missing = [str(path) for key, path in paths.items() if key != "metadata" and not path.exists()]
        if missing:
            raise FileNotFoundError(
                "Missing missingness-aware graph artifacts. Run "
                "build_data.py graph before training or evaluation. "
                f"Missing: {', '.join(missing)}"
            )

        raw_targets = np.load(paths["raw_targets"]).astype(np.float64, copy=False)
        observed_mask = np.load(paths["observed_mask"]).astype(bool, copy=False)
        training_edge_mask = np.load(paths["training_mask"]).astype(bool, copy=False)
        inference_edge_mask = np.load(paths["inference_mask"]).astype(bool, copy=False)
        world_totals = np.load(paths["world_totals"]).astype(np.float64, copy=False)
        world_available_mask = np.load(paths["world_available"]).astype(bool, copy=False)
        expected_bilateral_reporting_mask = np.load(paths["expected_reporting_mask"]).astype(bool, copy=False)
        comparable_mass_truth = np.load(paths["comparable_mass_truth"]).astype(np.float64, copy=False)
        comparable_mass_truth_available_mask = np.load(paths["comparable_mass_available"]).astype(bool, copy=False)
        comparable_mass_truth_source = np.asarray(np.load(paths["comparable_mass_source"])).astype(str)
        comparable_mass_prediction_mask_type = np.asarray(
            np.load(paths["comparable_mass_prediction_mask_type"])
        ).astype(str)
        comparable_mass_expected_corridor_count = np.load(
            paths["comparable_mass_expected_count"]
        ).astype(np.int64, copy=False)
        comparable_mass_observed_expected_corridor_count = np.load(
            paths["comparable_mass_observed_expected_count"]
        ).astype(np.int64, copy=False)
        comparable_mass_missing_expected_corridor_count = np.load(
            paths["comparable_mass_missing_expected_count"]
        ).astype(np.int64, copy=False)
        legacy_finite_state = np.load(paths["legacy_state"]).astype(np.float64, copy=False)
        node_labels = np.asarray(np.load(paths["labels"], allow_pickle=True)).astype(str)
        years = _metadata_years(paths["metadata"], raw_targets.shape[0])

        artifact = cls(
            graph_dir=graph_dir,
            node_labels=node_labels,
            years=years,
            raw_targets=raw_targets,
            observed_mask=observed_mask,
            training_edge_mask=training_edge_mask,
            inference_edge_mask=inference_edge_mask,
            world_totals=world_totals,
            world_available_mask=world_available_mask,
            expected_bilateral_reporting_mask=expected_bilateral_reporting_mask,
            comparable_mass_truth=comparable_mass_truth,
            comparable_mass_truth_available_mask=comparable_mass_truth_available_mask,
            comparable_mass_truth_source=comparable_mass_truth_source,
            comparable_mass_prediction_mask_type=comparable_mass_prediction_mask_type,
            comparable_mass_expected_corridor_count=comparable_mass_expected_corridor_count,
            comparable_mass_observed_expected_corridor_count=(
                comparable_mass_observed_expected_corridor_count
            ),
            comparable_mass_missing_expected_corridor_count=(
                comparable_mass_missing_expected_corridor_count
            ),
            legacy_finite_state=legacy_finite_state,
        )
        artifact.assert_valid()
        return artifact

    @property
    def shape(self) -> tuple[int, int, int]:
        return tuple(self.raw_targets.shape)

    @property
    def num_nodes(self) -> int:
        return int(self.raw_targets.shape[1])

    @property
    def reporting_destination_mask(self) -> np.ndarray:
        return self.inference_edge_mask.any(axis=0)

    def year_index(self, year: int) -> int:
        try:
            return self.years.index(int(year))
        except ValueError as exc:
            raise ValueError(f"Year {year} is outside artifact range {self.years[0]}-{self.years[-1]}.") from exc

    def assert_valid(self) -> None:
        t, n, n_second = self.raw_targets.shape
        if n != n_second:
            raise AssertionError("Raw bilateral target tensor must have shape (T, N, N).")
        if self.observed_mask.shape != self.raw_targets.shape:
            raise AssertionError("Raw target tensor and observed-target mask shapes differ.")
        if self.legacy_finite_state.shape != self.raw_targets.shape:
            raise AssertionError("Legacy finite state shape differs from raw target tensor.")
        if self.training_edge_mask.shape != (n, n):
            raise AssertionError("Training-edge mask must have shape (N, N).")
        if self.inference_edge_mask.shape != (n, n):
            raise AssertionError("Inference-edge mask must have shape (N, N).")
        if self.world_totals.shape != (t, n):
            raise AssertionError("World-total tensor must have shape (T, N).")
        if self.world_available_mask.shape != self.world_totals.shape:
            raise AssertionError("World-total availability mask shape differs from world totals.")
        if self.expected_bilateral_reporting_mask.shape != (n, n):
            raise AssertionError("Expected bilateral reporting mask must have shape (N, N).")
        comparable_shapes = {
            "truth": self.comparable_mass_truth.shape,
            "availability": self.comparable_mass_truth_available_mask.shape,
            "source": self.comparable_mass_truth_source.shape,
            "prediction mask type": self.comparable_mass_prediction_mask_type.shape,
            "expected count": self.comparable_mass_expected_corridor_count.shape,
            "observed expected count": self.comparable_mass_observed_expected_corridor_count.shape,
            "missing expected count": self.comparable_mass_missing_expected_corridor_count.shape,
        }
        malformed = [name for name, shape in comparable_shapes.items() if shape != (t, n)]
        if malformed:
            raise AssertionError(f"Comparable mass artifacts have invalid shapes: {malformed}")
        if len(self.node_labels) != n or len(self.years) != t:
            raise AssertionError("Node or year labels are not aligned with target tensors.")
        if np.any(self.observed_mask & ~np.isfinite(self.raw_targets)):
            raise AssertionError("A missing bilateral cell was marked observed.")
        if np.any(~self.observed_mask & np.isfinite(self.raw_targets)):
            raise AssertionError("An unobserved bilateral target must remain NaN.")
        if not np.array_equal(self.world_available_mask, np.isfinite(self.world_totals)):
            raise AssertionError("World-total availability must exactly equal finite World totals.")
        if np.any(np.diag(self.inference_edge_mask)):
            raise AssertionError("A destination's own nationality cannot enter foreign-inflow mass.")
        if np.any(np.diag(self.expected_bilateral_reporting_mask)):
            raise AssertionError("Expected reporting cannot include self-nationality.")
        if np.any(self.expected_bilateral_reporting_mask & ~self.inference_edge_mask):
            raise AssertionError("Expected reporting must be a subset of the inference universe.")
        if not np.array_equal(
            self.comparable_mass_truth_available_mask,
            np.isfinite(self.comparable_mass_truth),
        ):
            raise AssertionError("Comparable mass availability must equal finite comparable truth.")
        valid_sources = {
            "complete_bilateral_sum",
            "world_fallback_incomplete_bilateral",
            "mass_truth_unavailable",
            "mass_truth_unavailable_no_pretest_reporting",
        }
        if not set(np.unique(self.comparable_mass_truth_source)).issubset(valid_sources):
            raise AssertionError("Comparable mass source artifact contains an unknown source.")
        complete = self.comparable_mass_truth_source == "complete_bilateral_sum"
        fallback = self.comparable_mass_truth_source == "world_fallback_incomplete_bilateral"
        unavailable = self.comparable_mass_truth_source == "mass_truth_unavailable"
        no_pretest_reporting = (
            self.comparable_mass_truth_source == "mass_truth_unavailable_no_pretest_reporting"
        )
        if np.any(complete & (self.comparable_mass_missing_expected_corridor_count != 0)):
            raise AssertionError("Complete bilateral mass has a missing expected corridor.")
        if np.any(complete & (self.comparable_mass_expected_corridor_count <= 0)):
            raise AssertionError("Complete bilateral mass requires at least one expected corridor.")
        if np.any(complete & (self.comparable_mass_prediction_mask_type != "current_year_observed_country_mask")):
            raise AssertionError("Complete bilateral mass must use the current-year observed-country mask.")
        if np.any(fallback & ~self.world_available_mask):
            raise AssertionError("World fallback lacks a raw World/Total value.")
        if np.any(fallback & (self.comparable_mass_missing_expected_corridor_count <= 0)):
            raise AssertionError("World fallback requires at least one missing expected corridor.")
        if np.any(fallback & (self.comparable_mass_prediction_mask_type != "inference_edge_mask")):
            raise AssertionError("World fallback must use the full inference mask.")
        if np.any(unavailable & self.comparable_mass_truth_available_mask):
            raise AssertionError("Unavailable comparable mass cannot expose truth.")
        if np.any(no_pretest_reporting & self.comparable_mass_truth_available_mask):
            raise AssertionError("No-pretest-reporting mass cannot expose comparable truth.")
        if np.any(no_pretest_reporting & (self.comparable_mass_expected_corridor_count != 0)):
            raise AssertionError("No-pretest-reporting mass must have zero expected corridors.")
        _require_finite("legacy finite model state", self.legacy_finite_state)

    def finite_state_template(self) -> np.ndarray:
        """Return finite state: observed B.1 values, legacy fallback otherwise.

        The legacy array is never treated as truth.  It only supplies the
        documented pre-test finite fallback for cells with no B.1 observation.
        """
        state = np.where(self.observed_mask, self.raw_targets, self.legacy_finite_state)
        _require_finite("model-state template", state)
        if np.any(state[self.observed_mask] != self.raw_targets[self.observed_mask]):
            raise AssertionError("An observed finite B.1 target was overwritten in model state.")
        return state.astype(np.float64, copy=False)


@dataclass(frozen=True)
class PredictionBatch:
    """One model's target-year prediction for every requested inference pair."""

    pred_log: np.ndarray
    support_status: np.ndarray | None = None


@dataclass
class SequentialRun:
    model_name: str
    prediction_log: np.ndarray
    ledger: pd.DataFrame
    state: "SequentialState"


class SequentialState:
    """Finite, model-private temporal state for the outer test sequence."""

    OBSERVED = "observed"
    RECURSIVE = "recursive_model_prediction"
    PRETEST = "pretest_finite_state"
    CARRIED_FORWARD = "carried_forward_non_inference"
    UNAVAILABLE = "unavailable/error"

    def __init__(self, artifacts: GraphArtifacts, model_name: str, test_start_idx: int):
        if test_start_idx <= 0 or test_start_idx >= artifacts.shape[0]:
            raise ValueError("Sequential test start must be within the artifact time axis.")
        self.artifacts = artifacts
        self.model_name = str(model_name)
        self.test_start_idx = int(test_start_idx)
        self.state_flow = artifacts.finite_state_template().copy()
        # Future rows must not expose their observed test targets before their
        # own prediction/update step.  Some legacy matrices retain observed
        # post-2018 training cells, so they are not a safe future placeholder.
        # Repeat the last pre-test finite state instead; it is available at
        # prediction time and is never bilateral truth for a future target.
        self._future_safe_state = np.broadcast_to(
            self.state_flow[self.test_start_idx - 1], artifacts.shape,
        ).copy()
        self.state_flow[self.test_start_idx :] = self._future_safe_state[self.test_start_idx :]
        self.lag_source = np.full(artifacts.shape, self.UNAVAILABLE, dtype="<U30")
        self.lag_source[: self.test_start_idx][artifacts.observed_mask[: self.test_start_idx]] = self.OBSERVED
        pretest_missing = ~artifacts.observed_mask[: self.test_start_idx]
        self.lag_source[: self.test_start_idx][pretest_missing] = self.PRETEST
        self.prediction_log = np.full(artifacts.shape, np.nan, dtype=np.float64)
        self.support_status = np.full(artifacts.shape, "not_predicted", dtype="<U48")
        self._next_target_idx = self.test_start_idx
        _require_finite("initial sequential model state", self.state_flow)

    def state_before(self, target_idx: int) -> np.ndarray:
        if target_idx != self._next_target_idx:
            raise AssertionError(
                f"{self.model_name}: expected target index {self._next_target_idx}, received {target_idx}."
            )
        if target_idx <= 0:
            raise AssertionError("A target year requires a previous finite state row.")
        # Full-shape consumers (Tower A/C) get a finite array, but current and
        # future rows contain only the pre-test safe placeholder.  This blocks
        # accidental current-target reads even if legacy adjacencies contain it.
        state = self.state_flow.copy()
        state[target_idx:] = self._future_safe_state[target_idx:]
        _require_finite(f"{self.model_name} pre-prediction state", state)
        return state

    def update_after_prediction(
        self,
        target_idx: int,
        pred_log: np.ndarray,
        inference_mask: np.ndarray | None = None,
        support_status: np.ndarray | None = None,
    ) -> None:
        if target_idx != self._next_target_idx:
            raise AssertionError("Recursive state was updated out of chronological order.")
        mask = self.artifacts.inference_edge_mask if inference_mask is None else np.asarray(inference_mask, dtype=bool)
        if mask.shape != self.artifacts.training_edge_mask.shape:
            raise AssertionError("Prediction mask shape differs from graph masks.")
        pred_log = np.asarray(pred_log, dtype=np.float64)
        if pred_log.shape == self.artifacts.shape:
            target_pred_log = pred_log[target_idx]
        elif pred_log.shape == mask.shape:
            target_pred_log = pred_log
        else:
            raise AssertionError("Prediction array must be (T,N,N) or (N,N).")
        _require_finite(f"{self.model_name} inference predictions", target_pred_log, mask)
        try:
            pred_flow = np.zeros_like(target_pred_log, dtype=np.float64)
            pred_flow[mask] = canonical_log_to_flow(
                target_pred_log[mask], context=f"{self.model_name} recursive prediction"
            )
        except FlowReconstructionError as exc:
            raise AssertionError(str(exc)) from exc
        _require_finite(f"{self.model_name} inference flows", pred_flow, mask)

        observed = self.artifacts.observed_mask[target_idx]
        raw = self.artifacts.raw_targets[target_idx]
        # Causal carry-forward: start from the immediately preceding private
        # model state.  Never seed a missing target-year cell from the legacy
        # target row, which may contain post-cutoff information.
        updated = self.state_flow[target_idx - 1].copy()
        updated[observed] = raw[observed]
        recursive = (~observed) & mask
        updated[recursive] = pred_flow[recursive]
        carried = (~observed) & (~mask)
        _require_finite(f"{self.model_name} updated state", updated)
        if np.any(updated[observed] != raw[observed]):
            raise AssertionError("Observed target was overwritten during recursive state update.")

        self.state_flow[target_idx] = updated
        self.prediction_log[target_idx, mask] = target_pred_log[mask]
        self.lag_source[target_idx, observed] = self.OBSERVED
        self.lag_source[target_idx, recursive] = self.RECURSIVE
        self.lag_source[target_idx, carried] = self.CARRIED_FORWARD
        if support_status is None:
            self.support_status[target_idx, mask] = "predicted"
        else:
            status = np.asarray(support_status).astype(str)
            if status.shape == mask.shape:
                self.support_status[target_idx, mask] = status[mask]
            elif status.shape == (int(mask.sum()),):
                self.support_status[target_idx, mask] = status
            else:
                raise AssertionError("Support-status shape does not match inference pairs.")
        self._next_target_idx += 1


def build_prediction_ledger(
    artifacts: GraphArtifacts,
    model_name: str,
    target_idx: int,
    state: SequentialState,
    pred_log: np.ndarray,
    inference_mask: np.ndarray | None = None,
    support_status: np.ndarray | None = None,
) -> pd.DataFrame:
    """Build one pre-update ledger block without fabricating bilateral truth."""
    if target_idx != state._next_target_idx:
        raise AssertionError("Ledger must be recorded before that target year updates recursive state.")
    mask = artifacts.inference_edge_mask if inference_mask is None else np.asarray(inference_mask, dtype=bool)
    rows, cols = np.where(mask)
    pred_log = np.asarray(pred_log, dtype=np.float64)
    if pred_log.shape == artifacts.shape:
        pred_log = pred_log[target_idx]
    if pred_log.shape != mask.shape:
        raise AssertionError("Ledger prediction matrix has the wrong shape.")
    _require_finite(f"{model_name} ledger predictions", pred_log, mask)

    observed = artifacts.observed_mask[target_idx, rows, cols]
    true_flow = artifacts.raw_targets[target_idx, rows, cols].astype(np.float64, copy=True)
    true_flow[~observed] = np.nan
    true_log = np.full(len(rows), np.nan, dtype=np.float64)
    true_log[observed] = np.log1p(true_flow[observed])
    prev_flow = state.state_flow[target_idx - 1, rows, cols]
    prev_log = np.log1p(prev_flow)
    prev_source = state.lag_source[target_idx - 1, rows, cols]
    pred_log_values = pred_log[rows, cols]
    try:
        pred_flow = canonical_log_to_flow(
            pred_log_values, context=f"{model_name} prediction ledger"
        )
    except FlowReconstructionError as exc:
        raise AssertionError(str(exc)) from exc
    if support_status is None:
        status_values = np.full(len(rows), "predicted", dtype=object)
    else:
        status = np.asarray(support_status).astype(str)
        status_values = status[rows, cols] if status.shape == mask.shape else status
        if status_values.shape != (len(rows),):
            raise AssertionError("Ledger support-status values do not match inference pairs.")

    per_corridor = (
        observed
        & artifacts.training_edge_mask[rows, cols]
        & artifacts.observed_mask[target_idx - 1, rows, cols]
        & (prev_source == SequentialState.OBSERVED)
        & np.isfinite(true_flow)
        & np.isfinite(true_log)
        & np.isfinite(pred_flow)
        & np.isfinite(pred_log_values)
    )
    world_available = artifacts.world_available_mask[target_idx, cols]
    expected_bilateral = artifacts.expected_bilateral_reporting_mask[rows, cols]
    current_year_observed_country = observed & artifacts.inference_edge_mask[rows, cols]
    current_observed_count_by_destination = (
        artifacts.observed_mask[target_idx] & artifacts.inference_edge_mask
    ).sum(axis=0)
    mass_truth = artifacts.comparable_mass_truth[target_idx, cols]
    mass_truth_available = artifacts.comparable_mass_truth_available_mask[target_idx, cols]
    mass_truth_source = artifacts.comparable_mass_truth_source[target_idx, cols]
    mass_prediction_mask_type = artifacts.comparable_mass_prediction_mask_type[target_idx, cols]
    complete_destination = mass_truth_source == "complete_bilateral_sum"
    world_fallback_destination = mass_truth_source == "world_fallback_incomplete_bilateral"
    mass_prediction_eligible = mass_truth_available & (
        (complete_destination & current_year_observed_country)
        | (world_fallback_destination & mask[rows, cols])
    )
    year = artifacts.years[target_idx]
    frame = pd.DataFrame(
        {
            "Year": year,
            "Year_Idx": target_idx,
            "Source_Index": rows,
            "Destination_Index": cols,
            "Nationality": artifacts.node_labels[rows],
            "Destination": artifacts.node_labels[cols],
            "Corridor": [f"{s}_{d}" for s, d in zip(rows, cols)],
            f"Pred_Log_{model_name}": pred_log_values,
            f"Pred_Flow_{model_name}": pred_flow,
            "True_Log": true_log,
            "True_Flow": true_flow,
            "Target_Observed": observed,
            "Training_Edge": artifacts.training_edge_mask[rows, cols],
            "Inference_Eligible": np.ones(len(rows), dtype=bool),
            "Per_Corridor_Eval_Eligible": per_corridor,
            "World_Mass_Eval_Eligible": world_available,
            "Expected_Bilateral_Corridor": expected_bilateral,
            "Current_Year_Observed_Country": current_year_observed_country,
            "Destination_Reporting_Complete": complete_destination,
            "Expected_Corridor_Count": artifacts.comparable_mass_expected_corridor_count[target_idx, cols],
            "Observed_Expected_Corridor_Count": (
                artifacts.comparable_mass_observed_expected_corridor_count[target_idx, cols]
            ),
            "Missing_Expected_Corridor_Count": (
                artifacts.comparable_mass_missing_expected_corridor_count[target_idx, cols]
            ),
            "Current_Year_Observed_Corridor_Count": current_observed_count_by_destination[cols],
            "Mass_Truth": mass_truth,
            "Mass_Truth_Available": mass_truth_available,
            "Mass_Truth_Source": mass_truth_source,
            "Mass_Prediction_Mask_Type": mass_prediction_mask_type,
            "Mass_Prediction_Eligible": mass_prediction_eligible,
            "Prev_Flow_Used": prev_flow,
            "Prev_Log_Used": prev_log,
            "Prev_Flow": prev_flow,
            "Prev_Log": prev_log,
            "Prev_Lag_Source": prev_source,
            "Used_Recursive_Lag": prev_source == SequentialState.RECURSIVE,
            "World_Total": artifacts.world_totals[target_idx, cols],
            "World_Total_Available": world_available,
            "Inference_Status": status_values,
        }
    )
    if frame["Corridor"].duplicated().any():
        raise AssertionError("A target-year prediction ledger contains duplicate corridors.")
    return frame


def run_sequential(
    artifacts: GraphArtifacts,
    model_name: str,
    predictor: Callable[[int, np.ndarray, np.ndarray, np.ndarray], PredictionBatch],
    target_indices: Sequence[int],
) -> SequentialRun:
    """Run a target-free model adapter chronologically over inference pairs.

    ``predictor`` receives ``(target_idx, rows, cols, finite_state_before)``
    and returns log predictions in inference-pair order.  The runner records
    the ledger before state mutation and never shares state between models.
    """
    target_indices = tuple(int(t) for t in target_indices)
    if not target_indices:
        raise ValueError("Sequential inference needs at least one target year.")
    state = SequentialState(artifacts, model_name, target_indices[0])
    rows, cols = np.where(artifacts.inference_edge_mask)
    ledgers: list[pd.DataFrame] = []
    for target_idx in target_indices:
        state_before = state.state_before(target_idx)
        batch = predictor(target_idx, rows, cols, state_before)
        values = np.asarray(batch.pred_log, dtype=np.float64)
        if values.shape != (len(rows),):
            raise AssertionError("Sequential predictor must return one log prediction per inference pair.")
        matrix = np.zeros(artifacts.training_edge_mask.shape, dtype=np.float64)
        matrix[rows, cols] = values
        status_values = batch.support_status
        ledgers.append(
            build_prediction_ledger(
                artifacts, model_name, target_idx, state, matrix,
                support_status=status_values,
            )
        )
        state.update_after_prediction(target_idx, matrix, support_status=status_values)
    return SequentialRun(
        model_name=model_name,
        prediction_log=state.prediction_log.astype(np.float32),
        ledger=pd.concat(ledgers, ignore_index=True),
        state=state,
    )


def summarize_prediction_ledger(ledger: pd.DataFrame, model_name: str) -> pd.DataFrame:
    """Create a compact reproducibility audit from one canonical model ledger."""
    required = {
        "Year", "Inference_Eligible", "Per_Corridor_Eval_Eligible",
        "World_Mass_Eval_Eligible", "Mass_Prediction_Eligible", "Mass_Truth_Available",
        "Prev_Lag_Source", "Inference_Status",
        "Destination",
    }
    missing = sorted(required - set(ledger.columns))
    if missing:
        raise KeyError(f"Cannot audit incomplete prediction ledger: {missing}")
    rows = []
    for year, frame in ledger.groupby("Year", sort=True):
        status = frame["Inference_Status"].astype(str)
        world_frame = frame.loc[frame["World_Mass_Eval_Eligible"].astype(bool)]
        rows.append({
            "Model": model_name,
            "Year": int(year),
            "Prediction_Rows": int(len(frame)),
            "Inference_Pairs": int(frame["Inference_Eligible"].astype(bool).sum()),
            "Per_Corridor_Evaluation_Rows": int(frame["Per_Corridor_Eval_Eligible"].astype(bool).sum()),
            "World_Mass_Prediction_Rows": int(len(world_frame)),
            "World_Destination_Year_Count": int(world_frame["Destination"].nunique()),
            "Comparable_Mass_Prediction_Rows": int(
                frame["Mass_Prediction_Eligible"].astype(bool).sum()
            ),
            "Comparable_Mass_Destination_Year_Count": int(
                frame.loc[frame["Mass_Truth_Available"].astype(bool), "Destination"].nunique()
            ),
            "Recursive_Lag_Count": int((frame["Prev_Lag_Source"] == SequentialState.RECURSIVE).sum()),
            "Pretest_Fallback_Count": int((frame["Prev_Lag_Source"] == SequentialState.PRETEST).sum()),
            "Unsupported_Or_Fallback_Count": int((~status.isin(["predicted", "fitted"])).sum()),
        })
    return pd.DataFrame(rows)
