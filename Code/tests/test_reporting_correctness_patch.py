from __future__ import annotations

import numpy as np
import pandas as pd

from Comparison.contracts import FINAL_SEEDS
from Evaluation.aggregation import aggregate_seed_metrics
from Evaluation.canonical_finalization import finalize_evaluation
from Evaluation.comparisons import build_unpaired_comparisons
from Evaluation.deterministic_baselines import baseline_descriptor_entries, build_baseline_spec
from Evaluation.rolling import RollingUnit
from Evaluation.run_rolling import _unit_metadata


def _assert_same(left, right) -> None:
    if isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _assert_same(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for left_item, right_item in zip(left, right):
            _assert_same(left_item, right_item)
    elif isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right)
    else:
        assert left == right


def _ledger(offset: float = 0.0) -> pd.DataFrame:
    rows = []
    for year in (2019, 2020):
        for source, destination in ((0, 1), (1, 0)):
            truth = float(year - 2010 + source + destination)
            prediction = truth + offset
            rows.append(
                {
                    "target_year": year,
                    "source_idx": source,
                    "destination_idx": destination,
                    "corridor": f"{source}_{destination}",
                    "true_flow": truth,
                    "predicted_flow": prediction,
                    "true_log": np.log1p(truth),
                    "predicted_log": np.log1p(prediction),
                    "previous_log": np.log1p(truth - 0.25),
                }
            )
    return pd.DataFrame(rows)


def test_residual_anchor_primary_result_is_explicitly_non_primary():
    entries = baseline_descriptor_entries(build_baseline_spec())
    by_condition = {entry["condition"]: entry for entry in entries}
    assert by_condition["rolling_mean_5"]["primary_result"] is True
    assert by_condition["residual_anchor"]["primary_result"] is False
    assert by_condition["residual_anchor"]["mathematically_equivalent_to"] == "rolling_mean_5"

    alias = _unit_metadata(
        RollingUnit("residual_anchor", "residual_anchor", None, 2019, "deterministic")
    )
    primary = _unit_metadata(
        RollingUnit("rolling_mean_5", "rolling_mean_5", None, 2019, "deterministic")
    )
    assert alias["primary_result"] is False
    assert alias["mathematically_equivalent_to"] == "rolling_mean_5"
    assert primary["primary_result"] is True


def test_controlled_ablation_is_aggregated_paired_and_not_unpaired():
    frames = []
    for seed in FINAL_SEEDS:
        frames.append(
            pd.DataFrame(
                [
                    {
                        "Metric_Domain": "bilateral",
                        "Model_Group": "controlled_ablation",
                        "Model_Family": "fusion",
                        "Condition": "rolling_knockout_tower_b",
                        "Role": "knockout",
                        "Model_Seed": seed,
                        "Seed_Invariant": False,
                        "Eval_Set": "Global",
                        "Metric_Level": "Global",
                        "Truth_Source": "observed",
                        "Aggregation": "All",
                        "Year": "All",
                        "MAE": float(seed) / 100.0,
                        "Primary_Result": True,
                    }
                ]
            )
        )
    aggregate = aggregate_seed_metrics(frames)
    assert set(aggregate["Model_Group"]) == {"controlled_ablation"}
    assert aggregate.iloc[0]["N_Independent_Runs"] == 5

    summary = pd.DataFrame(
        [
            {
                "Metric_Domain": "bilateral",
                "Model_Group": "learned_principal_model",
                "Model_Family": "fusion",
                "Condition": "rolling",
                "Seed_Invariant": False,
                "Primary_Result": True,
                "Status": "complete",
                "Eval_Set": "Global",
                "Metric_Level": "Global",
                "Truth_Source": "observed",
                "Aggregation": "All",
                "Year": "All",
                "Metric": "MAE",
                "Mean": 1.0,
                "Sample_SD": 0.1,
            },
            {
                "Metric_Domain": "bilateral",
                "Model_Group": "controlled_ablation",
                "Model_Family": "fusion",
                        "Condition": "rolling_knockout_tower_b",
                "Seed_Invariant": False,
                "Primary_Result": True,
                "Status": "complete",
                "Eval_Set": "Global",
                "Metric_Level": "Global",
                "Truth_Source": "observed",
                "Aggregation": "All",
                "Year": "All",
                "Metric": "MAE",
                "Mean": 1.2,
                "Sample_SD": 0.1,
            },
            {
                "Metric_Domain": "bilateral",
                "Model_Group": "learned_comparison_model",
                "Model_Family": "random_forest",
                "Condition": "final",
                "Seed_Invariant": False,
                "Primary_Result": True,
                "Status": "complete",
                "Eval_Set": "Global",
                "Metric_Level": "Global",
                "Truth_Source": "observed",
                "Aggregation": "All",
                "Year": "All",
                "Metric": "MAE",
                "Mean": 1.4,
                "Sample_SD": 0.1,
            },
        ]
    )
    unpaired = build_unpaired_comparisons(summary)
    assert not unpaired.apply(
        lambda row: "knockout" in str(row["Left_Model_Group"])
        or "knockout" in str(row["Right_Model_Group"]),
        axis=1,
    ).any()


def test_canonical_finalization_keeps_knockout_pair_and_categories_and_stats_deterministic():
    ledgers = {}
    metadata = {}
    for seed in FINAL_SEEDS:
        parent = f"fusion:rolling:{seed}"
        knockout = f"fusion:rolling_knockout_tower_b:{seed}"
        comparison = f"random_forest:final:{seed}"
        ledgers[parent] = _ledger(0.1)
        ledgers[knockout] = _ledger(0.2)
        ledgers[comparison] = _ledger(0.3)
        metadata[parent] = {
            "family": "fusion", "condition": "rolling", "role": "principal",
            "model_group": "learned_principal_model", "seed": seed,
            "seed_invariant": False,
        }
        metadata[knockout] = {
            "family": "fusion", "condition": "rolling_knockout_tower_b", "role": "knockout",
            "model_group": "learned_comparison_model", "seed": seed,
            "seed_invariant": False,
        }
        metadata[comparison] = {
            "family": "random_forest", "condition": "final", "role": "comparison",
            "model_group": "learned_comparison_model", "seed": seed,
            "seed_invariant": False,
        }

    pairs = [("fusion:rolling:101", "fusion:rolling_knockout_tower_b:101")]
    result_one = finalize_evaluation(
        ledgers=ledgers, surge_threshold=0.35, bootstrap_seed=314159,
        bootstrap_repetitions=8, paired_model_pairs=pairs,
        stats_n_jobs=1, model_metadata=metadata,
    )
    result_two = finalize_evaluation(
        ledgers=ledgers, surge_threshold=0.35, bootstrap_seed=314159,
        bootstrap_repetitions=8, paired_model_pairs=pairs,
        stats_n_jobs=2, model_metadata=metadata,
    )
    _assert_same(result_one["paired_comparisons"], result_two["paired_comparisons"])
    assert set(result_one["controlled_ablation_results"]) == {
        f"fusion:rolling_knockout_tower_b:{seed}" for seed in FINAL_SEEDS
    }
    assert set(result_one["learned_comparison_results"]) == {
        f"random_forest:final:{seed}" for seed in FINAL_SEEDS
    }
    assert result_one["paired_comparisons"][0]["left_model"] == "fusion:rolling:101"
    assert result_one["paired_comparisons"][0]["right_model"] == (
        "fusion:rolling_knockout_tower_b:101"
    )
    assert all(
        "knockout" not in str(row.get("Left_Model_Group", ""))
        and "knockout" not in str(row.get("Right_Model_Group", ""))
        for row in result_one["unpaired_comparisons"]
    )
