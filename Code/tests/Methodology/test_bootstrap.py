from __future__ import annotations

import time
import json

import numpy as np

from Evaluation.bootstrap import (
    BOOTSTRAP_METRICS,
    CorridorSufficientStatistics,
    bootstrap_count_matrix,
    paired_bootstrap_vectorized,
)


def _metrics(true_flow, predicted_flow, true_log, predicted_log, previous_log, threshold=0.35):
    error = true_flow - predicted_flow
    log_error = true_log - predicted_log
    n = len(true_flow)
    sse = np.square(error).sum()
    sst = np.square(true_flow - true_flow.mean()).sum()
    r2 = 1.0 - sse / sst if sst != 0 else (1.0 if sse == 0 else 0.0)
    true_surge = true_log - previous_log > threshold
    pred_surge = predicted_log - previous_log > threshold
    true_decline = true_log - previous_log < -threshold
    pred_decline = predicted_log - previous_log < -threshold

    def event(left, right):
        tp = np.count_nonzero(left & right)
        fp = np.count_nonzero(~left & right)
        fn = np.count_nonzero(left & ~right)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        return precision, recall, 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    surge = event(true_surge, pred_surge)
    decline = event(true_decline, pred_decline)
    return {
        "MAE": np.abs(error).mean(), "MSE": np.square(error).mean(),
        "RMSE": np.sqrt(np.square(error).mean()), "R2": r2,
        "WAPE": np.abs(error).sum() / true_flow.sum() if true_flow.sum() else 0.0,
        "CPC": 2 * np.minimum(true_flow, predicted_flow).sum() / (true_flow.sum() + predicted_flow.sum()),
        "Log_MAE": np.abs(log_error).mean(), "Log_MSE": np.square(log_error).mean(),
        "Log_RMSE": np.sqrt(np.square(log_error).mean()),
        "Flow_Weighted_Log_MAE": (true_flow * np.abs(log_error)).sum() / true_flow.sum(),
        "Surge_Precision": surge[0], "Surge_Recall": surge[1], "Surge_F1": surge[2],
        "Decline_Precision": decline[0], "Decline_Recall": decline[1], "Decline_F1": decline[2],
    }


def _reference_old_style(corridor, true_flow, left_flow, right_flow, true_log, left_log, right_log, previous_log, draws):
    values = {metric: [] for metric in BOOTSTRAP_METRICS}
    clusters = np.unique(corridor)
    for selected in draws:
        mask = np.concatenate([np.flatnonzero(corridor == cluster) for cluster in selected])
        left = _metrics(true_flow[mask], left_flow[mask], true_log[mask], left_log[mask], previous_log[mask])
        right = _metrics(true_flow[mask], right_flow[mask], true_log[mask], right_log[mask], previous_log[mask])
        for metric in values:
            values[metric].append(left[metric] - right[metric])
    return {metric: np.asarray(value) for metric, value in values.items()}


def test_vectorized_bootstrap_matches_reference_for_every_supported_metric():
    rng = np.random.default_rng(7)
    corridor = np.repeat(np.array(["a", "b", "c", "d"]), 5)
    true_flow = rng.uniform(1.0, 20.0, size=len(corridor))
    previous_log = np.log1p(rng.uniform(0.0, 15.0, size=len(corridor)))
    true_log = previous_log + rng.normal(0.0, 0.5, size=len(corridor))
    true_flow = np.expm1(np.maximum(true_log, 0.01))
    left_log = true_log + rng.normal(0.0, 0.2, size=len(corridor))
    right_log = true_log + rng.normal(0.0, 0.3, size=len(corridor))
    left_flow = np.maximum(np.expm1(left_log), 0.0)
    right_flow = np.maximum(np.expm1(right_log), 0.0)
    left = CorridorSufficientStatistics.from_arrays(
        corridor=corridor, true_flow=true_flow, predicted_flow=left_flow,
        true_log=true_log, predicted_log=left_log, previous_log=previous_log, surge_threshold=0.35,
    )
    right = CorridorSufficientStatistics.from_arrays(
        corridor=corridor, true_flow=true_flow, predicted_flow=right_flow,
        true_log=true_log, predicted_log=right_log, previous_log=previous_log, surge_threshold=0.35,
    )
    counts = bootstrap_count_matrix(4, 31, 314159)
    # Recreate the sampled IDs from the count matrix for the deliberately slow
    # reference. Row order is irrelevant to every supported statistic.
    sampled = [np.repeat(np.array(left.clusters), row) for row in counts]
    reference = _reference_old_style(
        corridor, true_flow, left_flow, right_flow, true_log, left_log, right_log,
        previous_log, sampled,
    )
    fast = paired_bootstrap_vectorized(left=left, right=right, count_matrix=counts)
    for metric in BOOTSTRAP_METRICS:
        np.testing.assert_allclose(fast[metric]["replicates"], reference[metric], rtol=1e-10, atol=1e-10)
        assert np.isclose(fast[metric]["ci_lower"], np.quantile(reference[metric], 0.025))
        assert np.isclose(fast[metric]["ci_upper"], np.quantile(reference[metric], 0.975))


def synthetic_benchmark() -> dict[str, float]:
    rng = np.random.default_rng(11)
    corridor = np.repeat(np.arange(80).astype(str), 30)
    true = rng.uniform(1.0, 100.0, size=len(corridor))
    previous = np.log1p(rng.uniform(0.0, 100.0, size=len(corridor)))
    truth_log = np.log1p(true)
    left_log = truth_log + rng.normal(0, 0.2, len(corridor))
    right_log = truth_log + rng.normal(0, 0.25, len(corridor))
    left_flow, right_flow = np.maximum(np.expm1(left_log), 0), np.maximum(np.expm1(right_log), 0)
    left = CorridorSufficientStatistics.from_arrays(corridor=corridor, true_flow=true, predicted_flow=left_flow, true_log=truth_log, predicted_log=left_log, previous_log=previous, surge_threshold=0.35)
    right = CorridorSufficientStatistics.from_arrays(corridor=corridor, true_flow=true, predicted_flow=right_flow, true_log=truth_log, predicted_log=right_log, previous_log=previous, surge_threshold=0.35)
    counts = bootstrap_count_matrix(80, 50, 8)
    sampled = [np.repeat(np.array(left.clusters), row) for row in counts]
    started = time.perf_counter()
    _reference_old_style(corridor, true, left_flow, right_flow, truth_log, left_log, right_log, previous, sampled)
    reference_seconds = time.perf_counter() - started
    started = time.perf_counter()
    paired_bootstrap_vectorized(left=left, right=right, count_matrix=counts)
    fast_seconds = time.perf_counter() - started
    return {
        "reference_seconds": reference_seconds,
        "vectorized_seconds": fast_seconds,
        "speedup": reference_seconds / fast_seconds,
        "rows": float(len(corridor)),
        "clusters": 80.0,
        "replicates": 50.0,
    }


def test_vectorized_bootstrap_benchmark_fixture_is_substantially_faster():
    result = synthetic_benchmark()
    assert result["vectorized_seconds"] < result["reference_seconds"]


if __name__ == "__main__":
    print(json.dumps(synthetic_benchmark(), sort_keys=True))
