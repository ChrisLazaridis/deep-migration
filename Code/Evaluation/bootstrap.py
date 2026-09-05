"""NumPy-first paired corridor bootstrap for METHODOLOGY-V2."""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from Scientific_Protocol.artifacts import ArtifactError


BOOTSTRAP_METRICS = (
    "MAE", "MSE", "RMSE", "R2", "WAPE", "CPC", "Log_MAE", "Log_MSE",
    "Log_RMSE", "Flow_Weighted_Log_MAE", "Surge_Precision", "Surge_Recall",
    "Surge_F1", "Decline_Precision", "Decline_Recall", "Decline_F1",
)


def bootstrap_count_matrix(
    cluster_count: int, replicate_count: int, seed: int,
) -> np.ndarray:
    """Draw every paired corridor bootstrap once as a `[B, G]` count matrix."""
    if cluster_count < 1 or replicate_count < 2:
        raise ArtifactError("Bootstrap requires at least one cluster and two replicates.")
    draws = np.random.default_rng(int(seed)).integers(
        0, int(cluster_count), size=(int(replicate_count), int(cluster_count)), endpoint=False,
    )
    counts = np.zeros((int(replicate_count), int(cluster_count)), dtype=np.int64)
    np.add.at(
        counts,
        (np.repeat(np.arange(int(replicate_count)), int(cluster_count)), draws.reshape(-1)),
        1,
    )
    return counts


def _group_sum(values: np.ndarray, inverse: np.ndarray, groups: int) -> np.ndarray:
    return np.bincount(inverse, weights=values, minlength=groups).astype(np.float64)


def _safe_ratio(numerator: np.ndarray, denominator: np.ndarray, *, zero: float = 0.0) -> np.ndarray:
    result = np.full(np.asarray(numerator).shape, float(zero), dtype=np.float64)
    valid = denominator != 0
    result[valid] = np.asarray(numerator, dtype=np.float64)[valid] / denominator[valid]
    return result


def _r2(n: np.ndarray, sum_y: np.ndarray, sum_y2: np.ndarray, sse: np.ndarray) -> np.ndarray:
    value = np.full(n.shape, np.nan, dtype=np.float64)
    valid_n = n >= 2
    sst = sum_y2 - np.square(sum_y) / np.maximum(n, 1.0)
    nonconstant = valid_n & (sst != 0)
    value[nonconstant] = 1.0 - sse[nonconstant] / sst[nonconstant]
    constant = valid_n & ~nonconstant
    value[constant] = np.where(sse[constant] == 0.0, 1.0, 0.0)
    return value


@dataclass(frozen=True)
class CorridorSufficientStatistics:
    """Additive row statistics grouped once by stable corridor ID."""

    clusters: tuple[str, ...]
    n: np.ndarray
    sum_y: np.ndarray
    sum_y2: np.ndarray
    sum_pred: np.ndarray
    abs_error: np.ndarray
    squared_error: np.ndarray
    min_flow: np.ndarray
    log_abs_error: np.ndarray
    log_squared_error: np.ndarray
    weighted_log_abs_error: np.ndarray
    surge_tp: np.ndarray
    surge_fp: np.ndarray
    surge_fn: np.ndarray
    decline_tp: np.ndarray
    decline_fp: np.ndarray
    decline_fn: np.ndarray

    @classmethod
    def from_arrays(
        cls,
        *,
        corridor: Sequence[str] | np.ndarray,
        true_flow: Sequence[float] | np.ndarray,
        predicted_flow: Sequence[float] | np.ndarray,
        true_log: Sequence[float] | np.ndarray,
        predicted_log: Sequence[float] | np.ndarray,
        previous_log: Sequence[float] | np.ndarray,
        surge_threshold: float,
    ) -> "CorridorSufficientStatistics":
        cluster_values = np.asarray(corridor, dtype=str)
        arrays = [
            np.asarray(value, dtype=np.float64).reshape(-1)
            for value in (true_flow, predicted_flow, true_log, predicted_log, previous_log)
        ]
        if not len(cluster_values) or any(len(value) != len(cluster_values) for value in arrays):
            raise ArtifactError("Bootstrap arrays must be non-empty and have equal row counts.")
        if not all(np.all(np.isfinite(value)) for value in arrays):
            raise ArtifactError("Bootstrap input arrays must be finite.")
        clusters, inverse = np.unique(cluster_values, return_inverse=True)
        group_count = len(clusters)
        y, prediction, y_log, pred_log, previous = arrays
        error = y - prediction
        log_error = y_log - pred_log
        true_surge = y_log - previous > float(surge_threshold)
        predicted_surge = pred_log - previous > float(surge_threshold)
        true_decline = y_log - previous < -float(surge_threshold)
        predicted_decline = pred_log - previous < -float(surge_threshold)
        count = np.bincount(inverse, minlength=group_count).astype(np.float64)
        return cls(
            clusters=tuple(clusters.tolist()),
            n=count,
            sum_y=_group_sum(y, inverse, group_count),
            sum_y2=_group_sum(y * y, inverse, group_count),
            sum_pred=_group_sum(prediction, inverse, group_count),
            abs_error=_group_sum(np.abs(error), inverse, group_count),
            squared_error=_group_sum(error * error, inverse, group_count),
            min_flow=_group_sum(np.minimum(y, prediction), inverse, group_count),
            log_abs_error=_group_sum(np.abs(log_error), inverse, group_count),
            log_squared_error=_group_sum(log_error * log_error, inverse, group_count),
            weighted_log_abs_error=_group_sum(y * np.abs(log_error), inverse, group_count),
            surge_tp=_group_sum((true_surge & predicted_surge).astype(float), inverse, group_count),
            surge_fp=_group_sum((~true_surge & predicted_surge).astype(float), inverse, group_count),
            surge_fn=_group_sum((true_surge & ~predicted_surge).astype(float), inverse, group_count),
            decline_tp=_group_sum((true_decline & predicted_decline).astype(float), inverse, group_count),
            decline_fp=_group_sum((~true_decline & predicted_decline).astype(float), inverse, group_count),
            decline_fn=_group_sum((true_decline & ~predicted_decline).astype(float), inverse, group_count),
        )

    def metrics(self, counts: np.ndarray) -> dict[str, np.ndarray]:
        """Reconstruct exact non-linear metrics after weighted additive sums."""
        weights = np.asarray(counts, dtype=np.float64)
        if weights.ndim == 1:
            weights = weights.reshape(1, -1)
        if weights.ndim != 2 or weights.shape[1] != len(self.clusters):
            raise ArtifactError("Bootstrap count matrix has incompatible corridor dimension.")
        total = lambda value: weights @ value
        n = total(self.n)
        sum_y = total(self.sum_y)
        sum_y2 = total(self.sum_y2)
        sum_pred = total(self.sum_pred)
        abs_error = total(self.abs_error)
        squared_error = total(self.squared_error)
        log_abs_error = total(self.log_abs_error)
        log_squared_error = total(self.log_squared_error)
        true_positive = total(self.surge_tp)
        false_positive = total(self.surge_fp)
        false_negative = total(self.surge_fn)
        decline_tp = total(self.decline_tp)
        decline_fp = total(self.decline_fp)
        decline_fn = total(self.decline_fn)
        precision = _safe_ratio(true_positive, true_positive + false_positive)
        recall = _safe_ratio(true_positive, true_positive + false_negative)
        decline_precision = _safe_ratio(decline_tp, decline_tp + decline_fp)
        decline_recall = _safe_ratio(decline_tp, decline_tp + decline_fn)
        return {
            "MAE": abs_error / n,
            "MSE": squared_error / n,
            "RMSE": np.sqrt(squared_error / n),
            "R2": _r2(n, sum_y, sum_y2, squared_error),
            "WAPE": _safe_ratio(abs_error, sum_y),
            "CPC": _safe_ratio(2.0 * total(self.min_flow), sum_y + sum_pred),
            "Log_MAE": log_abs_error / n,
            "Log_MSE": log_squared_error / n,
            "Log_RMSE": np.sqrt(log_squared_error / n),
            "Flow_Weighted_Log_MAE": _safe_ratio(total(self.weighted_log_abs_error), sum_y, zero=np.nan),
            "Surge_Precision": precision,
            "Surge_Recall": recall,
            "Surge_F1": _safe_ratio(2.0 * precision * recall, precision + recall),
            "Decline_Precision": decline_precision,
            "Decline_Recall": decline_recall,
            "Decline_F1": _safe_ratio(2.0 * decline_precision * decline_recall, decline_precision + decline_recall),
        }


def paired_bootstrap_vectorized(
    *,
    left: CorridorSufficientStatistics,
    right: CorridorSufficientStatistics,
    count_matrix: np.ndarray,
) -> dict[str, dict[str, np.ndarray | float]]:
    """Return paired point and replicate deltas using shared precomputed draws."""
    if left.clusters != right.clusters:
        raise ArtifactError("Paired bootstrap models must have the same ordered corridor clusters.")
    replicate_counts = np.asarray(count_matrix, dtype=np.int64)
    if replicate_counts.ndim != 2 or replicate_counts.shape[1] != len(left.clusters):
        raise ArtifactError("Bootstrap draw matrix does not match paired cluster universe.")
    point_counts = np.ones((1, len(left.clusters)), dtype=np.int64)
    left_point = left.metrics(point_counts)
    right_point = right.metrics(point_counts)
    left_rep = left.metrics(replicate_counts)
    right_rep = right.metrics(replicate_counts)
    result: dict[str, dict[str, np.ndarray | float]] = {}
    for metric in BOOTSTRAP_METRICS:
        values = left_rep[metric] - right_rep[metric]
        result[metric] = {
            "point": float((left_point[metric] - right_point[metric])[0]),
            "replicates": values,
            "standard_error": float(values.std(ddof=1)),
            "ci_lower": float(np.quantile(values, 0.025)),
            "ci_upper": float(np.quantile(values, 0.975)),
        }
    return result


def default_stats_n_jobs() -> int:
    return min(8, max(1, os.cpu_count() or 1))


def run_pairwise_statistics(
    work: Iterable[Callable[[], Mapping[str, Any]]], *, stats_n_jobs: int | None = None,
) -> list[Mapping[str, Any]]:
    """Optionally parallelize independent pre-indexed pair calculations by threads."""
    functions = list(work)
    workers = default_stats_n_jobs() if stats_n_jobs is None else max(1, int(stats_n_jobs))
    if workers == 1 or len(functions) < 2:
        return [function() for function in functions]
    with ThreadPoolExecutor(max_workers=min(workers, len(functions))) as pool:
        return list(pool.map(lambda function: function(), functions))
