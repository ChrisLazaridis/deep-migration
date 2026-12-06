"""Verify direct surge output in the canonical scientific tables."""

import pandas as pd

from Evaluation.canonical_finalization import finalize_evaluation
from Evaluation.rolling import RollingUnit
from Evaluation.run_rolling import _unit_metadata


def test_surge_finalization_publishes_only_event_metrics():
    """Publish the classifier as one deterministic run on observed-lag rows."""
    # 1. Include one missing-lag row with a positive decision in the fixture.
    unit = RollingUnit("surge_logistic", "final", None, 2019, "comparison")
    model_id = "surge_logistic:final:deterministic"
    ledger = pd.DataFrame({
        "target_year": [2019, 2019, 2020, 2020],
        "source_idx": [0, 1, 0, 1],
        "destination_idx": [2, 2, 2, 2],
        "corridor": ["0_2", "1_2", "0_2", "1_2"],
        "eligible": [True, False, True, True],
        "prediction_kind": ["surge_probability"] * 4,
        "surge_probability": [0.9, 0.8, 0.5, 0.1],
        "predicted_surge": [True, True, True, False],
        "true_surge": [True, None, False, True],
    })

    # 2. Compare the pooled event scores and the canonical table inventory.
    result = finalize_evaluation(
        ledgers={model_id: ledger}, surge_threshold=0.35,
        bootstrap_seed=17, bootstrap_repetitions=4,
        model_metadata={model_id: _unit_metadata(unit)},
        require_full_domain_contract=True,
    )
    global_metrics = result["global_metrics"][model_id]
    assert global_metrics == {
        "Surge_Precision": 0.5, "Surge_Recall": 0.5, "Surge_F1": 0.5,
        "Surge_Count_True": 2, "Surge_Count_Pred": 2,
    }
    assert [row["target_year"] for row in result["per_year_metrics"][model_id]] == [2019, 2020]
    assert set(result["scientific_tables"][model_id]) == {"bilateral"}
    pooled = [row for row in result["seed_aggregates"] if row["Aggregation"] == "All"]
    assert {row["Metric"] for row in pooled} == global_metrics.keys()
    assert all(row["N_Independent_Runs"] == 1 and row["Seed_Invariant"] for row in pooled)
