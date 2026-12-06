from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from Comparison.io import atomic_parquet_write
from Comparison.registry import structural_knockout_lineage
from Evaluation.aggregation import aggregate_seed_metrics, build_condition_coverage
from Evaluation.comparisons import build_all_paired_comparisons
from Evaluation.contracts import AdapterCapability, ModelDescriptor, PredictionOutput
from Evaluation.fixtures import synthetic_graph_artifacts
from Evaluation.metrics import build_secondary_ensembles
from Evaluation.numerical_divergence import (
    FLOAT64_EXPM1_LOG_LIMIT,
    NumericalDivergenceError,
    assess_prediction_domain,
)
from Evaluation.paths import EvaluationRunLayout
from Evaluation.registry import (
    artifact_record,
    build_evaluation_registry,
    publish_evaluation_registry,
    validate_evaluation_registry,
)
from Evaluation.finalize_results import _model_unit_record
from Evaluation.sequential_engine import run_frozen_model
from Scientific_Protocol.artifacts import ArtifactError, atomic_write_json
from Scientific_Protocol.plan3_dependencies import build_plan3_code_dependency_manifest
from Evaluation.provenance import (
    build_evaluation_code_identity,
    validate_model_production_lineage,
)


def _descriptor(seed: int = 101, *, family: str = "random_forest"):
    condition = "final"
    return ModelDescriptor.from_registry_entry(
        {
            "model_identity": f"{family}:{condition}:{seed}",
            "family": family,
            "condition": condition,
            "seed": seed,
            "seed_invariant": False,
            "checkpoint_sha256": "a" * 64,
            "selected_config_hash": "b" * 64,
            "feature_hash": "c" * 64,
            "pairing_lineage_id": None,
            "production_eligible": True,
            "evaluation_eligible": True,
            "test_fixture": True,
        }
    )


def _capability(artifacts):
    return AdapterCapability(
        calendar=tuple(artifacts.years),
        node_labels=tuple(artifacts.node_labels.astype(str)),
        prediction_mask=artifacts.inference_edge_mask.copy(),
        graph_structure_mask=artifacts.training_edge_mask.copy(),
    )


class _ScheduledAdapter:
    def __init__(self, descriptor, capability, divergent_index: int | None = None, value=None):
        self.descriptor = descriptor
        self.capability = capability
        self.divergent_index = divergent_index
        self.value = value
        self.calls: list[int] = []

    def predict(self, request):
        self.calls.append(request.target_index)
        value = self.value
        if request.target_index == self.divergent_index:
            value = FLOAT64_EXPM1_LOG_LIMIT + 1.0
        if value is None:
            value = 0.25
        return PredictionOutput(
            pred_log=np.full(len(request.source_indices), value, dtype=np.float64)
        )


def _run_divergent(tmp_path: Path, *, value=None):
    artifacts = synthetic_graph_artifacts()
    descriptor = _descriptor()
    layout = EvaluationRunLayout.from_root(
        results_root=tmp_path, evaluation_run_id="divergence"
    )
    adapter = _ScheduledAdapter(
        descriptor,
        _capability(artifacts),
        divergent_index=2,
        value=value,
    )
    result = run_frozen_model(
        artifacts=artifacts,
        adapter=adapter,
        descriptor=descriptor,
        target_years=(2101, 2102, 2103),
        layout=layout,
        evaluation_identity_hash="d" * 64,
        outer_test_identity_hash="e" * 64,
        test_open_authorization_id="f" * 64,
        inference_code_hash="a" * 64,
        evaluation_roster_hash="b" * 64,
    )
    return artifacts, descriptor, layout, adapter, result


def test_float64_domain_boundary_and_nonfinite_inputs():
    normal = assess_prediction_domain(np.asarray([0.0, FLOAT64_EXPM1_LOG_LIMIT]))
    assert normal.valid
    assert np.isfinite(np.expm1(FLOAT64_EXPM1_LOG_LIMIT))

    above = assess_prediction_domain(
        np.asarray([np.nextafter(FLOAT64_EXPM1_LOG_LIMIT, np.inf)])
    )
    assert not above.valid
    assert "REAL_SCALE_FLOAT64_OVERFLOW" in above.reason_codes

    nonfinite = assess_prediction_domain(np.asarray([0.0, np.nan, np.inf, -np.inf]))
    assert not nonfinite.valid
    assert "NONFINITE_PREDICTED_LOG" in nonfinite.reason_codes
    auxiliary = assess_prediction_domain(
        np.asarray([0.0, 1.0]),
        auxiliary_outputs={"reference_log": np.asarray([0.0, np.nan])},
    )
    assert not auxiliary.valid
    assert auxiliary.auxiliary_nonfinite_count == 1
    assert "NONFINITE_AUXILIARY_PREDICTION_OUTPUT" in auxiliary.reason_codes
    with pytest.raises(NumericalDivergenceError):
        from Evaluation.numerical_divergence import validate_prediction_domain

        validate_prediction_domain(np.asarray([np.nan]))


def test_divergence_is_terminal_without_clipping_or_future_prediction(tmp_path: Path):
    _, descriptor, layout, adapter, result = _run_divergent(tmp_path)
    assert result["trajectory_status"] == "numerical_divergence"
    assert result["completed_years"] == [2101]
    assert result["divergent_year"] == 2102
    assert adapter.calls == [1, 2]

    raw = pd.read_parquet(layout.raw_year_ledger(descriptor.slug, 2102))
    assert raw["Predicted_Log_Flow"].max() == FLOAT64_EXPM1_LOG_LIMIT + 1.0
    assert np.isinf(raw["Predicted_Real_Flow"]).any()
    assert not bool(raw["outer_test_2019_2023_accessed"].any())
    scored = pd.read_parquet(layout.scored_year_ledger(descriptor.slug, 2101))
    assert bool(scored["outer_test_2019_2023_accessed"].all())
    assert not layout.scored_year_ledger(descriptor.slug, 2102).exists()
    assert not layout.state_snapshot(descriptor.slug, 2102).exists()
    assert not layout.year_completion(descriptor.slug, 2102).exists()
    assert not layout.raw_year_ledger(descriptor.slug, 2103).exists()

    divergence = json.loads(
        layout.numerical_divergence(descriptor.slug, 2102).read_text()
    )
    assert divergence["status"] == "numerical_divergence"
    assert divergence["count_outside_real_flow_representable_range"] > 0
    assert len(divergence["prediction_ledger_sha256"]) == 64


def test_finalization_keeps_failed_raw_ledger_first_class_and_fail_closed(
    tmp_path: Path,
):
    _, descriptor, layout, _, _ = _run_divergent(tmp_path)
    record = _model_unit_record(
        layout,
        descriptor,
        outer_test_identity_hash="e" * 64,
        target_years=(2101, 2102, 2103),
    )
    assert record["raw_ledger_path"] == (
        layout.raw_year_ledger(descriptor.slug, 2102)
        .relative_to(layout.results_root)
        .as_posix()
    )
    assert len(record["raw_ledger_sha256"]) == 64

    raw_path = layout.raw_year_ledger(descriptor.slug, 2102)
    raw_path.write_bytes(raw_path.read_bytes() + b"tampered")
    with pytest.raises(ArtifactError, match="prediction ledger hash mismatch"):
        _model_unit_record(
            layout,
            descriptor,
            outer_test_identity_hash="e" * 64,
            target_years=(2101, 2102, 2103),
        )


def test_nonfinite_prediction_is_terminal_and_next_model_runs(tmp_path: Path):
    artifacts = synthetic_graph_artifacts()
    bad_descriptor = _descriptor(101)
    bad_layout = EvaluationRunLayout.from_root(
        results_root=tmp_path / "bad", evaluation_run_id="bad"
    )
    bad = _ScheduledAdapter(
        bad_descriptor,
        _capability(artifacts),
        divergent_index=1,
        value=0.25,
    )
    bad.value = np.nan
    bad_result = run_frozen_model(
        artifacts=artifacts,
        adapter=bad,
        descriptor=bad_descriptor,
        target_years=(2101, 2102),
        layout=bad_layout,
        evaluation_identity_hash="d" * 64,
        outer_test_identity_hash="e" * 64,
        test_open_authorization_id="f" * 64,
        inference_code_hash="a" * 64,
        evaluation_roster_hash="b" * 64,
    )
    assert bad_result["trajectory_status"] == "numerical_divergence"
    assert bad.calls == [1]

    good_descriptor = _descriptor(202)
    good_layout = EvaluationRunLayout.from_root(
        results_root=tmp_path / "good", evaluation_run_id="good"
    )
    good = _ScheduledAdapter(good_descriptor, _capability(artifacts), value=0.25)
    good_result = run_frozen_model(
        artifacts=artifacts,
        adapter=good,
        descriptor=good_descriptor,
        target_years=(2101, 2102),
        layout=good_layout,
        evaluation_identity_hash="d" * 64,
        outer_test_identity_hash="e" * 64,
        test_open_authorization_id="f" * 64,
        inference_code_hash="a" * 64,
        evaluation_roster_hash="b" * 64,
    )
    assert good_result["trajectory_status"] == "completed"
    assert good.calls == [1, 2]


def test_valid_divergence_resume_and_corruption_fail_closed(tmp_path: Path):
    artifacts, descriptor, layout, _, first = _run_divergent(tmp_path)
    rerun = _ScheduledAdapter(descriptor, _capability(artifacts), value=0.25)
    resumed = run_frozen_model(
        artifacts=artifacts,
        adapter=rerun,
        descriptor=descriptor,
        target_years=(2101, 2102, 2103),
        layout=layout,
        evaluation_identity_hash="d" * 64,
        outer_test_identity_hash="e" * 64,
        test_open_authorization_id="f" * 64,
        inference_code_hash="a" * 64,
        evaluation_roster_hash="b" * 64,
    )
    assert resumed["trajectory_status"] == first["trajectory_status"]
    assert rerun.calls == []

    path = layout.numerical_divergence(descriptor.slug, 2102)
    payload = json.loads(path.read_text())
    payload["status"] = "tampered"
    atomic_write_json(path, payload)
    with pytest.raises(ArtifactError, match="identity mismatch"):
        run_frozen_model(
            artifacts=artifacts,
            adapter=rerun,
            descriptor=descriptor,
            target_years=(2101, 2102, 2103),
            layout=layout,
            evaluation_identity_hash="d" * 64,
            outer_test_identity_hash="e" * 64,
            test_open_authorization_id="f" * 64,
            inference_code_hash="a" * 64,
            evaluation_roster_hash="b" * 64,
        )


def test_incomplete_condition_has_explicit_coverage_and_no_n5_aggregate():
    descriptors = {
        descriptor.model_identity: descriptor
        for descriptor in (_descriptor(seed) for seed in (101, 202, 303, 404, 505))
    }
    units = [
        {
            "model_identity": descriptor.model_identity,
            "trajectory_status": (
                "numerical_divergence" if descriptor.seed == 404 else "completed"
            ),
        }
        for descriptor in descriptors.values()
    ]
    coverage = build_condition_coverage(
        descriptors=descriptors,
        model_units=units,
    ).iloc[0]
    assert coverage["planned_seed_count"] == 5
    assert coverage["present_seed_count"] == 5
    assert coverage["complete_horizon_seed_count"] == 4
    assert coverage["incomplete_horizon_seed_count"] == 1
    assert coverage["present_seeds"] == [101, 202, 303, 404, 505]
    assert coverage["complete_horizon_seeds"] == [101, 202, 303, 505]
    assert coverage["incomplete_horizon_seeds"] == [404]
    assert coverage["coverage"] == pytest.approx(0.8)
    assert coverage["presence_coverage"] == pytest.approx(1.0)
    assert coverage["completed_seed_count"] == 4
    assert coverage["divergent_seed_count"] == 1
    assert coverage["divergence_rate"] == pytest.approx(0.2)
    assert not bool(coverage["complete_seed_set"])
    assert not bool(coverage["primary_aggregate_eligible"])

    rows = []
    for seed in (101, 202, 303, 404):
        rows.append(
            {
                "Model_Family": "random_forest",
                "Condition": "final",
                "Model_Seed": seed,
                "Seed_Invariant": False,
                "Metric_Domain": "bilateral",
                "Eval_Set": "Global",
                "Aggregation": "All",
                "Year": "All",
                "MAE": float(seed),
            }
        )
    summary = aggregate_seed_metrics(
        [pd.DataFrame(rows)],
        incomplete_conditions={("random_forest", "final")},
    )
    assert summary.empty
    assert "n=5" not in str(summary.to_dict())


def test_secondary_ensemble_requires_all_five_members():
    descriptors = {
        descriptor.model_identity: descriptor
        for descriptor in (_descriptor(seed) for seed in (101, 202, 303, 404, 505))
    }
    base = pd.DataFrame(
        {
            "Year_Idx": [0],
            "Year": [2101],
            "Source_Index": [0],
            "Destination_Index": [1],
            "True_Log": [1.0],
            "True_Flow": [1.0],
            "Per_Corridor_Eval_Eligible": [True],
            "Mass_Truth": [1.0],
            "Mass_Truth_Source": ["complete_bilateral_sum"],
            "Mass_Prediction_Eligible": [True],
        }
    )
    ledgers = {}
    for descriptor in descriptors.values():
        frame = base.copy()
        frame[f"Pred_Log_{descriptor.slug}"] = 1.0
        frame[f"Pred_Flow_{descriptor.slug}"] = np.expm1(1.0)
        ledgers[descriptor.model_identity] = frame
    missing = descriptors["random_forest:final:404"].model_identity
    ledgers.pop(missing)
    normalized, ensemble_ledgers, inventory = build_secondary_ensembles(
        scored_ledgers=ledgers,
        descriptors=descriptors,
        divergent_identities={missing},
    )
    assert normalized.empty
    assert not ensemble_ledgers
    assert inventory[0]["ensemble_status"] == (
        "not_constructed_constituent_divergence"
    )
    assert inventory[0]["divergent_constituent_model_identities"] == [missing]


def _fusion_descriptor(condition: str, seed: int, parent: str | None = None):
    """Build a Fusion comparison fixture with the structural parent link."""
    parent_condition = condition if parent is None else parent.split(":")[1]
    entry = {
        "model_identity": f"fusion:{condition}:{seed}",
        "family": "fusion",
        "condition": condition,
        "seed": seed,
        "seed_invariant": False,
        "checkpoint_sha256": "a" * 64,
        "selected_config_hash": "b" * 64,
        "feature_hash": "c" * 64,
        "pairing_lineage_id": f"lineage-{seed}",
        "tower_bundle_hash": "d" * 64,
        "initial_student_state_hash": "e" * 64,
        "sampler_plan_hash": "f" * 64,
        "randomness_plan_hash": "1" * 64,
        "teacher_ledger_hash": "2" * 64 if parent_condition == "rf_distill" else None,
        "final_epoch_budget": 3,
        "production_eligible": True,
        "evaluation_eligible": True,
        "test_fixture": True,
    }
    if parent is not None:
        removed = condition.rsplit("_knockout_", 1)[1]
        parent_lineage = entry["pairing_lineage_id"]
        entry.update({
            "parent_model_identity": parent,
            "parent_condition": parent_condition,
            "parent_pairing_lineage_id": parent_lineage,
            "representation_knockout_component": removed,
            "representation_knockout_semantics": "tower_absent_from_model",
            "active_towers": [
                tower for tower in ("tower_a", "tower_b", "tower_c") if tower != removed
            ],
            "pairing_lineage_id": f"{parent_lineage}:{removed}",
            "initial_student_state_hash": f"reduced-{removed}",
        })
        entry["ablation_pairing_lineage_id"] = structural_knockout_lineage(
            {"model_identity": parent, "pairing_lineage_id": parent_lineage}, entry,
        )
    return ModelDescriptor.from_registry_entry(entry)


def _paired_ledger(descriptor: ModelDescriptor) -> pd.DataFrame:
    true_flow = np.asarray([10.0, 5.0, 12.0, 4.0])
    previous_flow = np.asarray([8.0, 4.0, 10.0, 5.0])
    predicted_flow = np.asarray([9.0, 6.0, 11.0, 5.0])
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
            f"Pred_Flow_{descriptor.slug}": predicted_flow,
            f"Pred_Log_{descriptor.slug}": np.log1p(predicted_flow),
        }
    )


def test_planned_paired_comparison_is_unavailable_for_divergent_seed():
    descriptors = {}
    ledgers = {}
    for seed in (101, 202, 303, 404, 505):
        rolling = _fusion_descriptor("rolling", seed)
        distill = _fusion_descriptor("rf_distill", seed)
        descriptors[rolling.model_identity] = rolling
        descriptors[distill.model_identity] = distill
        ledgers[rolling.model_identity] = _paired_ledger(rolling)
        ledgers[distill.model_identity] = _paired_ledger(distill)
        for parent_condition in ("rolling", "rf_distill"):
            parent = descriptors[f"fusion:{parent_condition}:{seed}"]
            for tower in ("tower_b", "tower_c"):
                descriptor = _fusion_descriptor(
                    f"{parent_condition}_knockout_{tower}",
                    seed,
                    parent=parent.model_identity,
                )
                descriptors[descriptor.model_identity] = descriptor
                ledgers[descriptor.model_identity] = _paired_ledger(descriptor)
    divergent = {"fusion:rf_distill_knockout_tower_b:404"}
    paired, bootstrap = build_all_paired_comparisons(
        descriptors=descriptors,
        ledgers=ledgers,
        replicate_count=2,
        divergent_identities=divergent,
    )
    unavailable = paired.loc[
        paired["Comparison_Type"] == "unavailable_numerical_divergence"
    ]
    assert not unavailable.empty
    affected = unavailable.loc[
        (unavailable["Left_Model_Group"] == "fusion:rf_distill")
        & (
            unavailable["Right_Model_Group"]
            == "fusion:rf_distill_knockout_tower_b"
        )
    ]
    assert len(affected) == 1
    assert json.loads(affected.iloc[0]["Missing_Seeds"]) == [404]
    assert affected.iloc[0]["Matched_Seed_Count"] == 4
    assert not bootstrap.empty
    summaries = paired.loc[
        (paired["Left_Model_Group"] == "fusion:rf_distill")
        & (
            paired["Right_Model_Group"]
            == "fusion:rf_distill_knockout_tower_b"
        )
        & paired["Comparison_Type"].astype(str).str.startswith("five_seed")
    ]
    assert summaries.empty


def test_upstream_training_identity_survives_evaluation_only_manifest_change():
    current = build_plan3_code_dependency_manifest()
    frozen = json.loads(json.dumps(current))
    changed = json.loads(json.dumps(current))
    changed["components"]["frozen_inference_and_state"]["sha256"] = "f" * 64
    lineage = validate_model_production_lineage(
        current_manifest=changed,
        frozen_manifest=frozen,
    )
    assert all(value["unchanged"] for value in lineage.values())
    identity = build_evaluation_code_identity(changed)
    assert identity["evaluation_code_hash"]
    assert identity["inference_state_code_hash"] == "f" * 64


def test_final_registry_accepts_explicit_divergence_and_reports_inventory(tmp_path: Path):
    root = tmp_path / "results"
    layout = EvaluationRunLayout.from_root(
        results_root=root, evaluation_run_id="fixture"
    )
    root.mkdir(parents=True)
    outer = root / "OUTER_TEST_IDENTITY.json"
    atomic_write_json(outer, {"identity": {"fixture": True}})
    outer_record = artifact_record(outer, root=root)
    outer_record["outer_test_identity_hash"] = "a" * 64
    normal_files = {}
    for name in ("raw", "scored", "audit"):
        path = root / f"{name}.bin"
        path.write_bytes(name.encode())
        normal_files[name] = path
    div_file = root / "NUMERICAL_DIVERGENCE.json"
    terminal_file = root / "TRAJECTORY_TERMINAL.json"
    div_file.write_text("{}", encoding="utf-8")
    terminal_file.write_text("{}", encoding="utf-8")
    normal = {
        "model_identity": "random_forest:final:101",
        "model_slug": "random_forest__final__101",
        "trajectory_status": "completed",
        "completion_status": "completed",
        "raw_ledger_path": "raw.bin",
        "raw_ledger_sha256": artifact_record(normal_files["raw"], root=root)["sha256"],
        "scored_ledger_path": "scored.bin",
        "scored_ledger_sha256": artifact_record(normal_files["scored"], root=root)["sha256"],
        "protocol_audit_path": "audit.bin",
        "protocol_audit_sha256": artifact_record(normal_files["audit"], root=root)["sha256"],
        "outer_test_identity_hash": "a" * 64,
        "prediction_materialized_before_truth": True,
    }
    divergent = {
        "model_identity": "random_forest:final:202",
        "model_slug": "random_forest__final__202",
        "trajectory_status": "numerical_divergence",
        "completion_status": "numerical_divergence",
        "divergent_year": 2102,
        "raw_ledger_path": "raw.bin",
        "raw_ledger_sha256": artifact_record(normal_files["raw"], root=root)[
            "sha256"
        ],
        "divergence_artifact_path": "NUMERICAL_DIVERGENCE.json",
        "divergence_artifact_sha256": artifact_record(div_file, root=root)["sha256"],
        "trajectory_terminal_path": "TRAJECTORY_TERMINAL.json",
        "trajectory_terminal_sha256": artifact_record(terminal_file, root=root)["sha256"],
        "outer_test_identity_hash": "a" * 64,
        "prediction_materialized_before_truth": True,
    }
    audit_path = root / "FINAL_COMPLETION_AUDIT.json"
    audit_path.write_text("{}", encoding="utf-8")
    audit = {
        "status": "completed",
        "audit_sha256": artifact_record(audit_path, root=root)["sha256"],
        "evaluation_outcome_status": "completed_with_numerical_divergence",
        "all_planned_trajectories_terminal": True,
        "all_trajectories_finite": False,
    }
    payload = build_evaluation_registry(
        evaluation_run_id="fixture",
        evaluation_identity_hash="b" * 64,
        input_identity={},
        outer_test_identity_artifact=outer_record,
        model_units=[normal, divergent],
        metric_artifacts={},
        comparison_artifacts={},
        table_artifacts={},
        plot_artifacts={},
        ensemble_artifacts={},
        final_audit=audit,
        production=True,
    )
    assert payload["all_trajectories_finite"] is False
    assert {unit["trajectory_status"] for unit in payload["model_units"]} == {
        "completed",
        "numerical_divergence",
    }
