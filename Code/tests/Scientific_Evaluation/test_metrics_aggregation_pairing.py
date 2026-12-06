from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from Evaluation.aggregation import aggregate_seed_metrics
from Evaluation.comparisons import _validate_pair, paired_bootstrap
from Evaluation.contracts import ModelDescriptor
from Metrics.core import (
    eval_log_regression_metrics,
    eval_regression_metrics,
    eval_shock_metrics,
)
from Scientific_Protocol.artifacts import ArtifactError
from Scientific_Protocol.constants import BOOTSTRAP_SEED, SAMPLER_SEED


def test_canonical_metric_values_and_negative_r2():
    truth = np.asarray([1.0, 2.0, 3.0])
    prediction = np.asarray([3.0, 3.0, 3.0])
    level = eval_regression_metrics(truth, prediction)
    log = eval_log_regression_metrics(np.log1p(truth), np.log1p(prediction))
    surge = eval_shock_metrics(
        np.asarray([0.4, 0.0, 0.7]),
        np.asarray([0.5, 0.4, 0.1]),
        threshold=0.35,
    )
    assert level["MAE"] == pytest.approx(1.0)
    assert level["RMSE"] == pytest.approx(np.sqrt(5 / 3))
    assert level["R2"] < 0
    assert level["CPC"] == pytest.approx(12 / 15)
    assert log["Log_RMSE"] > 0
    assert surge["Threshold"] == 0.35
    assert surge["Surge_F1"] == pytest.approx(0.5)


def _metric_rows(family, condition, values, invariant=False):
    rows = []
    seeds = [None] if invariant else [101, 202, 303, 404, 505]
    for seed, value in zip(seeds, values):
        rows.append(
            {
                "Metric_Domain": "bilateral",
                "Model_Family": family,
                "Condition": condition,
                "Model_Seed": seed,
                "Seed_Invariant": invariant,
                "Model_Identity": f"{family}:{condition}:{seed}",
                "Eval_Set": "Global",
                "Aggregation": "All",
                "Year": "All",
                "MAE": value,
            }
        )
    return rows


def test_five_seed_mean_sample_sd_and_deterministic_null_sd():
    frame = pd.DataFrame(
        _metric_rows("random_forest", "final", [1, 2, 3, 4, 5])
        + _metric_rows("gm_large", "comparison", [2.5], invariant=True)
    )
    summary = aggregate_seed_metrics([frame])
    rf = summary.loc[
        (summary["Model_Family"] == "random_forest")
        & (summary["Metric"] == "MAE")
    ].iloc[0]
    gm = summary.loc[
        (summary["Model_Family"] == "gm_large")
        & (summary["Metric"] == "MAE")
    ].iloc[0]
    assert rf["Mean"] == 3
    assert rf["Sample_SD"] == pytest.approx(np.std([1, 2, 3, 4, 5], ddof=1))
    assert rf["N_Independent_Runs"] == 5
    assert gm["N_Independent_Runs"] == 1
    assert np.isnan(gm["Sample_SD"])


def test_aggregation_rejects_missing_seed():
    frame = pd.DataFrame(
        _metric_rows("random_forest", "final", [1, 2, 3, 4, 5])[:-1]
    )
    with pytest.raises(ArtifactError, match="exact stochastic seeds"):
        aggregate_seed_metrics([frame])


def _fusion_descriptor(condition, seed, lineage, parent=None):
    """Build a descriptor whose structural knockout has its own fitted lineage."""
    from Comparison.registry import structural_knockout_lineage

    # 1. Set the common experimental inputs on both types of model.
    entry = {
        "model_identity": f"fusion:{condition}:{seed}",
        "family": "fusion",
        "condition": condition,
        "seed": seed,
        "seed_invariant": False,
        "checkpoint_sha256": "a" * 64,
        "selected_config_hash": "b" * 64,
        "feature_hash": "c" * 64,
        "pairing_lineage_id": lineage,
        "tower_bundle_hash": "d" * 64,
        "initial_student_state_hash": "e" * 64,
        "sampler_plan_hash": "f" * 64,
        "randomness_plan_hash": "1" * 64,
        "teacher_ledger_hash": "2" * 64 if "rf_distill" in condition else None,
        "final_epoch_budget": 3,
    }
    if parent:
        # 2. Record the reduced model's actual tower set and parent identity.
        entry.update({
            "parent_model_identity": parent,
            "parent_condition": parent.split(":")[1],
            "parent_pairing_lineage_id": lineage,
            "representation_knockout_component": "tower_b",
            "representation_knockout_semantics": "tower_absent_from_model",
            "active_towers": ["tower_a", "tower_c"],
            "pairing_lineage_id": "reduced_lineage",
            "initial_student_state_hash": "reduced_weights",
        })
        entry["ablation_pairing_lineage_id"] = structural_knockout_lineage(
            {"model_identity": parent, "pairing_lineage_id": lineage}, entry,
        )
    return ModelDescriptor.from_registry_entry(entry)


def test_pairing_requires_lineage_not_numeric_seed():
    parent = _fusion_descriptor("rolling", 101, "lineage")
    knockout = _fusion_descriptor(
        "rolling_knockout_tower_b",
        101,
        "lineage",
        parent=parent.model_identity,
    )
    assert _validate_pair(parent, knockout) == "parent_vs_single_representation_knockout"
    unrelated_entry = {
        **parent.entry,
        "model_identity": "random_forest:final:101",
        "family": "random_forest",
        "condition": "final",
    }
    unrelated = ModelDescriptor.from_registry_entry(unrelated_entry)
    with pytest.raises(ArtifactError, match="Numeric seeds"):
        _validate_pair(parent, unrelated)

def _paired_test_ledger(
    descriptor: ModelDescriptor,
    predicted_flow: list[float],
) -> pd.DataFrame:
    true_flow = np.asarray([10.0, 5.0, 12.0, 4.0], dtype=np.float64)
    previous_flow = np.asarray([8.0, 4.0, 10.0, 5.0], dtype=np.float64)
    predicted_flow_array = np.asarray(predicted_flow, dtype=np.float64)

    return pd.DataFrame(
        {
            "Year_Idx": [0, 0, 1, 1],
            "Source_Index": [0, 1, 0, 1],
            "Destination_Index": [1, 0, 1, 0],
            "Corridor": ["0->1", "1->0", "0->1", "1->0"],
            "True_Flow": true_flow,
            "True_Log": np.log1p(true_flow),
            "Prev_Flow": previous_flow,
            "Prev_Log": np.log1p(previous_flow),
            "Per_Corridor_Eval_Eligible": [True, True, True, True],
            f"Pred_Flow_{descriptor.slug}": predicted_flow_array,
            f"Pred_Log_{descriptor.slug}": np.log1p(predicted_flow_array),
        }
    )


def test_paired_bootstrap_uses_dedicated_bootstrap_seed_and_records_contract():
    # This assertion makes the original bug detectable: the two seeds must
    # represent different scientific purposes.
    assert SAMPLER_SEED != BOOTSTRAP_SEED
    assert BOOTSTRAP_SEED == 314159

    left = _fusion_descriptor("rolling", 101, "shared-lineage")
    right = _fusion_descriptor("rf_distill", 101, "shared-lineage")

    left_ledger = _paired_test_ledger(left, [9.0, 6.0, 11.0, 5.0])
    right_ledger = _paired_test_ledger(right, [8.0, 7.0, 10.0, 6.0])

    paired_one, bootstrap_one = paired_bootstrap(
        left=left,
        right=right,
        left_ledger=left_ledger,
        right_ledger=right_ledger,
        replicate_count=8,
    )

    assert set(paired_one["Bootstrap_Seed"]) == {BOOTSTRAP_SEED}
    assert set(bootstrap_one["Bootstrap_Seed"]) == {BOOTSTRAP_SEED}
    assert set(paired_one["Bootstrap_Replicate_Count"]) == {8}
    assert set(bootstrap_one["Bootstrap_Replicate_Count"]) == {8}
    assert set(paired_one["Bootstrap_Grouping"]) == {"corridor_cluster"}
    assert set(bootstrap_one["Bootstrap_Grouping"]) == {"corridor_cluster"}
    assert set(paired_one["Bootstrap_SD_DDOF"]) == {1}
    assert set(bootstrap_one["Bootstrap_SD_DDOF"]) == {1}

    # One corridor universe and one bootstrap contract should produce one plan
    # hash across every metric.
    assert paired_one["Corridor_Bootstrap_Plan_Hash"].nunique() == 1
    assert bootstrap_one["Corridor_Bootstrap_Plan_Hash"].nunique() == 1

    # Identical inputs and seed must reproduce identical replicate arrays.
    _, bootstrap_two = paired_bootstrap(
        left=left,
        right=right,
        left_ledger=left_ledger,
        right_ledger=right_ledger,
        replicate_count=8,
    )

    assert (
        bootstrap_one["Bootstrap_Replicate_Values"].tolist()
        == bootstrap_two["Bootstrap_Replicate_Values"].tolist()
    )
    assert (
        bootstrap_one["Corridor_Bootstrap_Plan_Hash"].tolist()
        == bootstrap_two["Corridor_Bootstrap_Plan_Hash"].tolist()
    )

    # A fixture-specific seed must be recorded honestly and must change the
    # bootstrap plan identity.
    _, fixture_bootstrap = paired_bootstrap(
        left=left,
        right=right,
        left_ledger=left_ledger,
        right_ledger=right_ledger,
        replicate_count=8,
        bootstrap_seed=17,
    )

    assert set(fixture_bootstrap["Bootstrap_Seed"]) == {17}
    assert (
        fixture_bootstrap["Corridor_Bootstrap_Plan_Hash"].iloc[0]
        != bootstrap_one["Corridor_Bootstrap_Plan_Hash"].iloc[0]
    )


def test_paired_bootstrap_rejects_single_replicate():
    left = _fusion_descriptor("rolling", 101, "shared-lineage")
    right = _fusion_descriptor("rf_distill", 101, "shared-lineage")

    with pytest.raises(ArtifactError, match="at least two"):
        paired_bootstrap(
            left=left,
            right=right,
            left_ledger=_paired_test_ledger(left, [9.0, 6.0, 11.0, 5.0]),
            right_ledger=_paired_test_ledger(right, [8.0, 7.0, 10.0, 6.0]),
            replicate_count=1,
        )
