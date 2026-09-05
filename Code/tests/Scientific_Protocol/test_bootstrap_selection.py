import numpy as np
import pytest

from Scientific_Protocol.artifacts import ArtifactError
from Scientific_Protocol.bootstrap import BootstrapPlan, grouped_bootstrap
from Scientific_Protocol.selection import (
    BroadTrialRecord, effective_rf_feature_count, select_fusion_candidate,
    select_rf_shortlist,
)


def _pair(lineage):
    return {
        "rolling": {"initial_student_state_hash": "s", "tower_bundle_hash": "t", "sampler_plan_hash": "p", "pairing_lineage_id": lineage, "pairing_validation_status": "validated"},
        "rf_distill": {"initial_student_state_hash": "s", "tower_bundle_hash": "t", "sampler_plan_hash": "p", "pairing_lineage_id": lineage, "pairing_validation_status": "validated"},
    }


def test_bootstrap_reuses_corridor_multiplicity_and_is_deterministic():
    corridors = ["A", "A", "B"]
    values = [1.0, 3.0, 100.0]
    plan = BootstrapPlan.create(corridors, replicates=500)
    one = grouped_bootstrap(values, corridors, plan=plan)
    two = grouped_bootstrap(values, corridors, plan=plan)
    np.testing.assert_array_equal(one, two)
    assert plan.ordered_corridors == ("A", "B")


def test_broad_shortlist_excludes_pruned_and_incomplete():
    records = [
        BroadTrialRecord(str(i), i, {"x": i}, float(i), "COMPLETE", i != 5, pruned=i == 6)
        for i in range(8)
    ]
    from Scientific_Protocol.selection import select_top_five_completed
    shortlist = select_top_five_completed(records)
    assert len(shortlist["trial_ids"]) == 5
    assert shortlist["selected_seed"] is None
    assert "5" not in shortlist["trial_ids"] and "6" not in shortlist["trial_ids"]

def test_broad_shortlist_uses_five_unique_configurations():
    from Scientific_Protocol.selection import select_top_five_completed

    records = [
        BroadTrialRecord(
            f"dup_{index}",
            index,
            {"x": 0},
            0.01 + index * 1e-6,
            "COMPLETE",
            True,
        )
        for index in range(6)
    ]

    records.extend(
        BroadTrialRecord(
            f"unique_{index}",
            10 + index,
            {"x": index},
            0.02 + index,
            "COMPLETE",
            True,
        )
        for index in range(1, 6)
    )

    shortlist = select_top_five_completed(records)

    assert len(shortlist["trial_ids"]) == 5
    assert len(set(shortlist["config_hashes"])) == 5
    assert shortlist["trial_ids"][0] == "dup_0"

    assert all(
        trial_id not in shortlist["trial_ids"]
        for trial_id in (
            "dup_1",
            "dup_2",
            "dup_3",
            "dup_4",
            "dup_5",
        )
    )


def test_broad_shortlist_rejects_fewer_than_five_unique_configurations():
    from Scientific_Protocol.selection import select_top_five_completed

    records = [
        BroadTrialRecord(
            str(index),
            index,
            {"x": index % 4},
            float(index),
            "COMPLETE",
            True,
        )
        for index in range(12)
    ]

    with pytest.raises(ArtifactError, match="five unique"):
        select_top_five_completed(records)

def test_rf_simplicity_is_applied_after_shortlist_equivalence():
    candidates = []
    provenance = {"bootstrap_plan_id": "plan", "ordered_universe_hash": "universe", "validation_fold": "fold_2016", "condition": "rf", "seed": 42, "replicate_count": 500}
    for i, leaf in enumerate((1, 8)):
        candidates.append({
            "candidate_id": str(i), "trial_number": i, "completed": True, "selected_seed": None,
            "point_score": 1.0, "bootstrap_replicates": np.ones(500),
            "bootstrap_provenance": provenance,
            "config": {"n_estimators": 1000, "criterion": "squared_error", "bootstrap": True,
                       "max_depth": 8, "min_samples_leaf": leaf, "min_samples_split": 2,
                       "max_features": 0.25, "max_samples": 0.8},
        })
    result = select_rf_shortlist(candidates, total_feature_count=10)
    assert result["selected_candidate_id"] == "1"
    assert effective_rf_feature_count(0.25, 10) == 2
    assert effective_rf_feature_count("sqrt", 10) == 3


def test_fusion_plus_two_se_and_s_joint_restriction():
    reps = np.zeros(500)
    rolling_provenance = {"bootstrap_plan_id": "plan", "ordered_universe_hash": "universe", "validation_fold": "fold_2016", "seed": 42, "replicate_count": 500}
    distill_provenance = dict(rolling_provenance)
    candidates = [
        # Candidate A best rolling; candidate B best distill; C is in both and
        # has the best average. D has an attractive average but lies outside S_joint.
        __import__("Scientific_Protocol.selection", fromlist=["FusionCandidate"]).FusionCandidate("A", 1.0, 2.0, reps + 1.0, reps + 2.0, 100, (16, 64, 32, 1), _pair("a"), 1, True, rolling_provenance, distill_provenance),
        __import__("Scientific_Protocol.selection", fromlist=["FusionCandidate"]).FusionCandidate("B", 2.0, 1.0, reps + 2.0, reps + 1.0, 100, (16, 64, 32, 2), _pair("b"), 2, True, rolling_provenance, distill_provenance),
        __import__("Scientific_Protocol.selection", fromlist=["FusionCandidate"]).FusionCandidate("C", 1.0, 1.0, reps + 1.0, reps + 1.0, 50, (8, 64, 32, 3), _pair("c"), 3, True, rolling_provenance, distill_provenance),
    ]
    result = select_fusion_candidate(candidates)
    assert result["s_joint"] == ["C"]
    assert result["selected_candidate_id"] == "C"
    assert result["selection_mode"] == "S_joint_plus_2se_simplicity"


def test_fusion_pairing_mismatch_fails_closed():
    from Scientific_Protocol.selection import FusionCandidate
    provenance = {"bootstrap_plan_id": "plan", "ordered_universe_hash": "universe", "validation_fold": "fold_2016", "seed": 42, "replicate_count": 500}
    candidate = FusionCandidate("x", 1, 1, np.ones(500), np.ones(500), 1, (), _pair("x"), 0, True, provenance, provenance)
    bad = {"rolling": _pair("x")["rolling"], "rf_distill": dict(_pair("x")["rf_distill"], tower_bundle_hash="different")}
    bad_candidate = FusionCandidate("bad", 1, 1, np.ones(500), np.ones(500), 1, (), bad, 0, True, provenance, dict(provenance, ordered_universe_hash="different"))
    with pytest.raises(ArtifactError):
        select_fusion_candidate([candidate, bad_candidate])
