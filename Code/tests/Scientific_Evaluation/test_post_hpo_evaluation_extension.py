from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from Evaluation.aggregation import aggregate_seed_metrics
from Metrics.core import calculate_all_results


def _ledger(*, zero_flow: bool = False) -> pd.DataFrame:
    true = np.asarray([10.0, 20.0, 5.0, 8.0])
    pred = np.asarray([15.0, 10.0, 5.0, 12.0])
    previous = np.asarray([5.0, 20.0, 5.0, 16.0])
    if zero_flow:
        true = np.zeros(4)
        pred = np.zeros(4)
        previous = np.zeros(4)
    return pd.DataFrame(
        {
            "Year": [2019, 2019, 2020, 2020],
            "Destination": ["AAA", "AAA", "BBB", "BBB"],
            "Corridor": ["X_A", "Y_A", "X_B", "Y_B"],
            "True_Flow": true,
            "Pred_Flow_model": pred,
            "Prev_Flow": previous,
            "True_Log": np.log1p(true),
            "Pred_Log_model": np.log1p(pred),
            "Prev_Log": np.log1p(previous),
            "Per_Corridor_Eval_Eligible": [True] * 4,
            "Used_Recursive_Lag": [False] * 4,
        }
    )


def _global_all(result: dict) -> pd.Series:
    return result["metrics"].loc[
        (result["metrics"]["Eval_Set"] == "Global")
        & (result["metrics"]["Aggregation"] == "All")
    ].iloc[0]


def test_hand_calculated_new_bilateral_metrics_and_destination_totals():
    result = calculate_all_results(_ledger(), ["model"])
    row = _global_all(result)
    truth = np.asarray([10.0, 20.0, 5.0, 8.0])
    pred = np.asarray([15.0, 10.0, 5.0, 12.0])
    expected_weighted = np.sum(
        truth * np.abs(np.log1p(truth) - np.log1p(pred))
    ) / truth.sum()
    assert row["Flow_Weighted_Log_MAE"] == pytest.approx(expected_weighted)
    assert row["Flow_Weighted_Log_Weight_Sum"] == 43.0
    assert row["Flow_Weighted_Log_N"] == 4
    assert row["Direction_Total_Count"] == 4
    assert row["Direction_True_Increase_Count"] == 1
    assert row["Direction_True_Stable_Count"] == 2
    assert row["Direction_True_Decline_Count"] == 1
    assert row["Direction_Pred_Increase_Count"] == 1
    assert row["Direction_Pred_Stable_Count"] == 1
    assert row["Direction_Pred_Decline_Count"] == 2
    assert row["Surge_Count_True"] == 1
    assert row["Decline_Count_True"] == 1
    assert row["Decline_Count_Pred"] == 1
    assert row["Spearman_Rho"] == pytest.approx(0.4)
    assert row["Spearman_Status"] == "valid"
    assert row["Spearman_N"] == 4
    diagnostics = result["destination_total_diagnostics"]
    first = diagnostics.loc[
        (diagnostics["Eval_Set"] == "Global")
        & (diagnostics["Year"] == 2019)
        & (diagnostics["Destination"] == "AAA")
    ].iloc[0]
    assert first["True_Destination_Total"] == 30.0
    assert first["Predicted_Destination_Total"] == 25.0
    assert first["Destination_Total_Signed_Error"] == -5.0
    assert first["Destination_Total_Absolute_Error"] == 5.0
    assert first["Destination_Total_Relative_Error"] == pytest.approx(-1 / 6)
    assert first["Corridor_Count"] == 2
    assert row["Destination_Total_MAE"] == pytest.approx(4.5)
    assert row["Destination_Total_RMSE"] == pytest.approx(np.sqrt((25 + 16) / 2))
    assert row["Destination_Total_WAPE"] == pytest.approx(9 / 43)
    assert row["Destination_Total_Signed_Bias"] == pytest.approx(-0.5)
    assert row["Destination_Total_Mass_Ratio"] == pytest.approx(42 / 43)
    assert row["Destination_Total_N"] == 2


def test_new_metrics_cover_year_sets_corridors_and_zero_weight():
    coverage = _ledger()
    for column in ("True_Flow", "Pred_Flow_model", "Prev_Flow"):
        coverage[column] *= 100.0
    coverage["True_Log"] = np.log1p(coverage["True_Flow"])
    coverage["Pred_Log_model"] = np.log1p(coverage["Pred_Flow_model"])
    coverage["Prev_Log"] = np.log1p(coverage["Prev_Flow"])
    coverage["Corridor"] = ["X_A", "Y_A", "X_A", "Y_A"]
    result = calculate_all_results(coverage, ["model"])
    metrics = result["metrics"]
    assert set(metrics["Eval_Set"]) == {
        "Global",
        "Stable_Corridors",
        "HighVolume_Corridors",
        "Shock_Corridors",
    }
    for evaluation_set in metrics["Eval_Set"].unique():
        rows = metrics.loc[metrics["Eval_Set"] == evaluation_set]
        assert {"All", "Year"} <= set(rows["Aggregation"])
        assert {2019, 2020} <= set(rows.loc[rows["Aggregation"] == "Year", "Year"])
    assert not result["corridor_metrics"].empty
    zero = _global_all(calculate_all_results(_ledger(zero_flow=True), ["model"]))
    assert np.isnan(zero["Flow_Weighted_Log_MAE"])
    assert zero["Flow_Weighted_Log_Weight_Sum"] == 0.0
    assert zero["Flow_Weighted_Log_N"] == 4
    assert zero["Spearman_Status"] == "constant_input"


@pytest.mark.parametrize(
    ("truth", "prediction", "expected"),
    [
        ([1.0, 2.0, 3.0], [4.0, 5.0, 6.0], 1.0),
        ([1.0, 2.0, 3.0], [6.0, 5.0, 4.0], -1.0),
        ([1.0, 1.0, 2.0, 2.0], [3.0, 3.0, 4.0, 4.0], 1.0),
    ],
)
def test_spearman_ties_perfect_and_reversed(truth, prediction, expected):
    frame = _ledger().iloc[: len(truth)].copy()
    frame["True_Flow"] = truth
    frame["Pred_Flow_model"] = prediction
    frame["True_Log"] = np.log1p(truth)
    frame["Pred_Log_model"] = np.log1p(prediction)
    row = _global_all(calculate_all_results(frame, ["model"]))
    assert row["Spearman_Rho"] == pytest.approx(expected)
    assert row["Spearman_Status"] == "valid"


def test_new_numeric_metrics_aggregate_with_seed_invariant_baseline_without_fake_sd():
    rows = []
    for seed, value in zip((101, 202, 303, 404, 505), (1, 2, 3, 4, 5)):
        rows.append(
            {
                "Metric_Domain": "bilateral",
                "Model_Group": "learned_comparison_model",
                "Model_Family": "random_forest",
                "Condition": "final",
                "Model_Seed": seed,
                "Seed_Invariant": False,
                "Primary_Result": True,
                "Eval_Set": "Global",
                "Aggregation": "All",
                "Year": "All",
                "Flow_Weighted_Log_MAE": float(value),
                "Direction_Accuracy": float(value) / 10,
            }
        )
    rows.append(
        {
            "Metric_Domain": "bilateral",
            "Model_Group": "deterministic_naive_baseline",
            "Model_Family": "naive_baseline",
            "Condition": "persistence",
            "Model_Seed": None,
            "Seed_Invariant": True,
            "Artifact_Kind": "deterministic_rule_spec",
            "Primary_Result": True,
            "Eval_Set": "Global",
            "Aggregation": "All",
            "Year": "All",
            "Flow_Weighted_Log_MAE": 2.5,
            "Direction_Accuracy": 0.5,
        }
    )
    summary = aggregate_seed_metrics([pd.DataFrame(rows)])
    baseline = summary.loc[
        (summary["Model_Family"] == "naive_baseline")
        & (summary["Metric"] == "Flow_Weighted_Log_MAE")
    ].iloc[0]
    assert baseline["N_Independent_Runs"] == 1
    assert np.isnan(baseline["Sample_SD"])
    assert baseline["Seed_List"] == "[]"
