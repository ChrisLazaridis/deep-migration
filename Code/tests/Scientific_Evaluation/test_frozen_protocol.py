from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from Scientific_Protocol.artifacts import ArtifactError, sha256_json

from Comparison.io import atomic_joblib_dump, joblib_load_checked
from Evaluation.contracts import (
    AdapterCapability,
    ModelDescriptor,
    PredictionOutput,
    PredictionRequest,
    audit_adapter_surface,
)
from Evaluation.fixtures import synthetic_graph_artifacts
from Evaluation.paths import EvaluationRunLayout
from Evaluation.run_frozen_backtest import (
    _write_or_validate_outer_test_identity,
)
from Evaluation.sequential_engine import (
    FORBIDDEN_RAW_COLUMNS,
    run_frozen_model,
)


class CausalAdapter:
    def __init__(self, descriptor, capability):
        self.descriptor = descriptor
        self.capability = capability
        audit_adapter_surface(self)

    def predict(self, request: PredictionRequest) -> PredictionOutput:
        previous = request.state_before[
            request.target_index - 1,
            request.source_indices,
            request.destination_indices,
        ]
        return PredictionOutput(pred_log=0.1 + 0.8 * np.log1p(previous))


def _descriptor():
    entry = {
        "model_identity": "random_forest:final:101",
        "family": "random_forest",
        "condition": "final",
        "seed": 101,
        "seed_invariant": False,
        "checkpoint_sha256": "a" * 64,
        "selected_config_hash": "b" * 64,
        "feature_hash": "c" * 64,
        "pairing_lineage_id": None,
    }
    return ModelDescriptor.from_registry_entry(entry)


def _capability(artifacts):
    return AdapterCapability(
        calendar=tuple(artifacts.years),
        node_labels=tuple(artifacts.node_labels),
        prediction_mask=artifacts.inference_edge_mask,
        graph_structure_mask=artifacts.training_edge_mask,
    )


def test_adapter_capability_has_no_truth_or_scoring_surface():
    artifacts = synthetic_graph_artifacts()
    capability = _capability(artifacts)
    forbidden = ("truth", "target", "observed", "eligible", "world", "mass", "score")
    assert not any(
        token in field.lower()
        for field in capability.__dataclass_fields__
        for token in forbidden
    )
    adapter = CausalAdapter(_descriptor(), capability)
    assert not hasattr(adapter, "fit")


def test_outer_test_identity_is_immutable_on_resume(tmp_path: Path):
    artifacts = synthetic_graph_artifacts()
    layout = EvaluationRunLayout.from_root(
        results_root=tmp_path, evaluation_run_id="fixture"
    )
    kwargs = {
        "layout": layout,
        "artifacts": artifacts,
        "evaluation_identity_hash": "d" * 64,
        "authorization_id": "e" * 64,
        "target_years": (2101, 2102, 2103),
    }
    identity_hash = _write_or_validate_outer_test_identity(**kwargs)
    assert _write_or_validate_outer_test_identity(**kwargs) == identity_hash
    changed_raw = artifacts.raw_targets.copy()
    changed_raw[1, 1, 0] += 1.0
    changed = replace(artifacts, raw_targets=changed_raw)
    changed.assert_valid()
    with pytest.raises(ArtifactError, match="identity changed"):
        _write_or_validate_outer_test_identity(
            **{**kwargs, "artifacts": changed}
        )


def test_raw_before_truth_and_recursive_missingness(tmp_path: Path):
    artifacts = synthetic_graph_artifacts()
    descriptor = _descriptor()
    layout = EvaluationRunLayout.from_root(
        results_root=tmp_path, evaluation_run_id="fixture"
    )
    result = run_frozen_model(
        artifacts=artifacts,
        adapter=CausalAdapter(descriptor, _capability(artifacts)),
        descriptor=descriptor,
        target_years=(2101, 2102, 2103),
        layout=layout,
        evaluation_identity_hash="d" * 64,
        outer_test_identity_hash="0" * 64,
        test_open_authorization_id="e" * 64,
        inference_code_hash="f" * 64,
    )
    raw = pd.read_parquet(layout.raw_ledger(descriptor.slug))
    scored = pd.read_parquet(layout.scored_ledger(descriptor.slug))
    assert not (FORBIDDEN_RAW_COLUMNS & set(raw))
    assert {"True_Flow", "Target_Observed", "Mass_Truth"} <= set(scored)
    assert scored["Used_Recursive_Lag"].any()
    observed_zero = scored["Target_Observed"].astype(bool) & (scored["True_Flow"] == 0)
    assert observed_zero.any()
    events = [
        event["event"]
        for event in result["event_log"]
        if event["year"] == 2101
    ]
    assert events == [
        "prediction_ledger_materialized",
        "current_year_truth_opened",
    ]


def test_current_truth_mutation_cannot_change_same_year_prediction(tmp_path: Path):
    original = synthetic_graph_artifacts()
    mutated_raw = original.raw_targets.copy()
    mutated_raw[1, 1, 0] = 99.0
    mutated = replace(original, raw_targets=mutated_raw)
    mutated.assert_valid()
    descriptor = _descriptor()
    ledgers = []
    scores = []
    for name, artifacts in (("original", original), ("mutated", mutated)):
        layout = EvaluationRunLayout.from_root(
            results_root=tmp_path / name, evaluation_run_id=name
        )
        run_frozen_model(
            artifacts=artifacts,
            adapter=CausalAdapter(descriptor, _capability(artifacts)),
            descriptor=descriptor,
            target_years=(2101,),
            layout=layout,
            evaluation_identity_hash=sha256_json({"name": name}),
            outer_test_identity_hash="0" * 64,
            test_open_authorization_id="e" * 64,
            inference_code_hash="f" * 64,
        )
        ledgers.append(pd.read_parquet(layout.raw_ledger(descriptor.slug)))
        scores.append(pd.read_parquet(layout.scored_ledger(descriptor.slug)))
    assert np.array_equal(
        ledgers[0]["Predicted_Log_Flow"], ledgers[1]["Predicted_Log_Flow"]
    )
    assert not np.array_equal(scores[0]["True_Flow"], scores[1]["True_Flow"])


def test_resume_rejects_changed_earlier_ledger(tmp_path: Path):
    artifacts = synthetic_graph_artifacts()
    descriptor = _descriptor()
    layout = EvaluationRunLayout.from_root(
        results_root=tmp_path, evaluation_run_id="fixture"
    )
    kwargs = {
        "artifacts": artifacts,
        "adapter": CausalAdapter(descriptor, _capability(artifacts)),
        "descriptor": descriptor,
        "target_years": (2101, 2102, 2103),
        "layout": layout,
        "evaluation_identity_hash": "d" * 64,
        "outer_test_identity_hash": "0" * 64,
        "test_open_authorization_id": "e" * 64,
        "inference_code_hash": "f" * 64,
    }
    run_frozen_model(**kwargs)
    path = layout.raw_year_ledger(descriptor.slug, 2101)
    frame = pd.read_parquet(path)
    frame.loc[0, "Predicted_Log_Flow"] += 1
    frame.to_parquet(path, index=False)
    with pytest.raises(ArtifactError, match="resume marker"):
        run_frozen_model(**kwargs)


def test_resume_hash_chain_rejects_changed_earlier_state(tmp_path: Path):
    artifacts = synthetic_graph_artifacts()
    descriptor = _descriptor()
    layout = EvaluationRunLayout.from_root(
        results_root=tmp_path, evaluation_run_id="fixture"
    )
    kwargs = {
        "artifacts": artifacts,
        "adapter": CausalAdapter(descriptor, _capability(artifacts)),
        "descriptor": descriptor,
        "target_years": (2101, 2102, 2103),
        "layout": layout,
        "evaluation_identity_hash": "d" * 64,
        "outer_test_identity_hash": "0" * 64,
        "test_open_authorization_id": "e" * 64,
        "inference_code_hash": "f" * 64,
    }
    run_frozen_model(**kwargs)
    snapshot_path = layout.state_snapshot(descriptor.slug, 2101)
    marker_path = layout.year_completion(descriptor.slug, 2101)
    marker = __import__("json").loads(marker_path.read_text(encoding="utf-8"))
    snapshot = joblib_load_checked(
        snapshot_path, marker["state_snapshot_sha256"]
    )
    snapshot["state_flow"][1, 0, 1] += 5.0
    marker["state_snapshot_sha256"] = atomic_joblib_dump(
        snapshot_path, snapshot
    )
    from Scientific_Protocol.artifacts import atomic_write_json

    atomic_write_json(marker_path, marker)
    with pytest.raises(ArtifactError, match="resume marker"):
        run_frozen_model(**kwargs)


def test_resume_rejects_changed_evaluator_or_checkpoint_identity(
    tmp_path: Path,
):
    artifacts = synthetic_graph_artifacts()
    descriptor = _descriptor()
    layout = EvaluationRunLayout.from_root(
        results_root=tmp_path, evaluation_run_id="fixture"
    )
    base = {
        "artifacts": artifacts,
        "adapter": CausalAdapter(descriptor, _capability(artifacts)),
        "descriptor": descriptor,
        "target_years": (2101, 2102, 2103),
        "layout": layout,
        "evaluation_identity_hash": "d" * 64,
        "outer_test_identity_hash": "0" * 64,
        "test_open_authorization_id": "e" * 64,
        "inference_code_hash": "f" * 64,
    }
    run_frozen_model(**base)
    with pytest.raises(ArtifactError, match="resume marker"):
        run_frozen_model(
            **{**base, "evaluation_identity_hash": "9" * 64}
        )
    with pytest.raises(ArtifactError, match="resume marker"):
        run_frozen_model(
            **{**base, "outer_test_identity_hash": "7" * 64}
        )
    changed_entry = {
        **descriptor.entry,
        "checkpoint_sha256": "8" * 64,
    }
    changed_descriptor = ModelDescriptor.from_registry_entry(changed_entry)
    with pytest.raises(ArtifactError, match="resume marker"):
        run_frozen_model(
            **{
                **base,
                "descriptor": changed_descriptor,
                "adapter": CausalAdapter(
                    changed_descriptor, _capability(artifacts)
                ),
            }
        )
