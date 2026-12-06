from __future__ import annotations

import inspect
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from Ablations.repository_backend import RepositoryKnockoutBackend
from Comparison.contracts import FINAL_SEEDS, KNOCKOUT_TOWERS, PARENT_FUSION_CONDITIONS
from Comparison.paths import ComparisonRunLayout
from Comparison.registry import structural_knockout_lineage
from Evaluation.comparisons import _validate_pair, build_unpaired_comparisons
from Evaluation.contracts import (
    AdapterCapability,
    ModelDescriptor,
    PredictionOutput,
    PredictionRequest,
    audit_adapter_surface,
)
from Evaluation.fixtures import synthetic_graph_artifacts
from Evaluation.frozen_features import FrozenFeatureProvider
from Evaluation.paths import EvaluationRunLayout
from Evaluation.sequential_engine import run_frozen_model
from Scientific_Protocol.artifacts import ArtifactError


def _fusion_descriptor(
    condition: str,
    *,
    seed: int = 101,
    lineage: str = "lineage",
    parent: str | None = None,
    overrides: dict | None = None,
) -> ModelDescriptor:
    """Build a principal or structurally ablated Fusion descriptor for pairing checks."""
    # 1. Set the shared seeds, budgets, and source settings.
    parent_condition = (
        parent.split(":")[1] if parent is not None else condition
    )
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
        "teacher_ledger_hash": (
            "2" * 64 if "rf_distill" in parent_condition else None
        ),
        "final_epoch_budget": 3,
    }
    if parent is not None:
        # 2. Give the reduced model its own state and preserve the parent link.
        entry.update({
            "parent_model_identity": parent,
            "parent_condition": parent_condition,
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
    entry.update(overrides or {})
    return ModelDescriptor.from_registry_entry(entry)


def test_both_authorized_pair_classes_and_every_shared_lineage_field():
    """Check shared full-model state and distinct structural state under controlled pairing."""
    # 1. Approve both the shared full model and the separate structural initialization.
    rolling = _fusion_descriptor("rolling")
    distill = _fusion_descriptor(
        "rf_distill",
        overrides={"teacher_ledger_hash": "2" * 64},
    )
    assert _validate_pair(
        rolling, distill
    ) == "plan2_shared_fusion_initialization"
    knockout = _fusion_descriptor(
        "rolling_knockout_tower_b",
        parent=rolling.model_identity,
    )
    assert _validate_pair(
        rolling, knockout
    ) == "parent_vs_single_representation_knockout"
    # 2. Reject a changed study input or inconsistent structural lineage.
    for field in (
        "tower_bundle_hash",
        "sampler_plan_hash",
        "randomness_plan_hash",
        "selected_config_hash",
        "final_epoch_budget",
        "feature_hash",
        "teacher_ledger_hash",
    ):
        value = 99 if field == "final_epoch_budget" else "9" * 64
        altered = _fusion_descriptor(
            "rolling_knockout_tower_b",
            parent=rolling.model_identity,
            overrides={field: value},
        )
        with pytest.raises(ArtifactError, match=field):
            _validate_pair(rolling, altered)
    altered_state = _fusion_descriptor(
        "rolling_knockout_tower_b", parent=rolling.model_identity,
        overrides={"initial_student_state_hash": "different_state"},
    )
    with pytest.raises(ArtifactError, match="ablation-pairing lineage"):
        _validate_pair(rolling, altered_state)
    unrelated = ModelDescriptor.from_registry_entry(
        {
            **rolling.entry,
            "model_identity": "random_forest:final:101",
            "family": "random_forest",
            "condition": "final",
        }
    )
    with pytest.raises(ArtifactError, match="Numeric seeds"):
        _validate_pair(rolling, unrelated)


@pytest.mark.parametrize("knockout", ("tower_b", "tower_c"))
def test_frozen_fusion_prepares_only_active_tower_windows(knockout):
    """The frozen feature path works with the inactive source data absent."""
    from torch_geometric.data import Data

    class FixtureTowerA(torch.nn.Module):
        """Return the provided synthetic node embeddings."""

        def forward(self, nodes, _edges, _edge_features):
            """Return input features [nodes, width] on the caller's device."""
            return nodes  # [nodes, width]

    # 1. Supply only the histories available to the structurally reduced model.
    model = SimpleNamespace(
        tower_a=FixtureTowerA(), variant="rolling",
        tower_sequence_lengths={family: depth for family, depth in (("tower_b", 2), ("tower_c", 3)) if family != knockout},
    )
    snapshot = Data(
        x=torch.ones((2, 4)), edge_index=torch.tensor([[0], [1]]), edge_attr=torch.ones((1, 1)),
    )
    provider = SimpleNamespace(tower_a_snapshot=lambda **_kwargs: snapshot)
    if knockout != "tower_b":
        provider.tower_b = {name: np.ones((2, 6, 2)) for name in ("x_econ", "x_conf", "x_soc")}
    if knockout != "tower_c":
        provider.tower_c_static = np.ones((2, 2, 4))  # [nodes, nodes, static_features]
        provider.tower_c_dynamic = lambda _state: np.ones((2, 2, 6, 3))

    # 2. Verify the retained feature slices and the shared reference dimensions.
    batch, reference = FrozenFeatureProvider.fusion_batch(
        provider, model=model, target_index=5,
        source_indices=np.array([0]), destination_indices=np.array([1]),
        state_before=np.ones((6, 2, 2)), device=torch.device("cpu"),
    )
    shared = {"z_a_src", "z_a_dst", "prob_feats"}
    assert set(batch) == shared | (
        {"c_stat", "c_dyn"} if knockout == "tower_b"
        else {f"{branch}_{side}" for branch in ("be", "bc", "bs") for side in ("src", "dst")}
    )
    assert batch["prob_feats"].shape == (1, 4)
    assert reference.shape == (1,)


def test_deterministic_gm_is_explicitly_reused_unpaired_reference():
    seed_summary = pd.DataFrame(
        [
            {
                "Metric_Domain": "bilateral",
                "Model_Family": "random_forest",
                "Condition": "final",
                "Seed_Invariant": False,
                "Eval_Set": "Global",
                "Aggregation": "All",
                "Year": "All",
                "Metric": "MAE",
                "Mean": 2.0,
                "Sample_SD": 0.2,
            },
            {
                "Metric_Domain": "bilateral",
                "Model_Family": "gm_large",
                "Condition": "deterministic",
                "Seed_Invariant": True,
                "Eval_Set": "Global",
                "Aggregation": "All",
                "Year": "All",
                "Metric": "MAE",
                "Mean": 2.5,
                "Sample_SD": np.nan,
            },
        ]
    )
    comparison = build_unpaired_comparisons(seed_summary)
    assert len(comparison) == 1
    assert comparison.iloc[0]["Comparison_Type"] == (
        "fixed_deterministic_reference"
    )
    assert bool(comparison.iloc[0]["Deterministic_Reused"])
    assert not bool(comparison.iloc[0]["Paired"])
    assert comparison.iloc[0]["P_Value"] is None


class FrozenOnlyAdapter:
    def __init__(self, descriptor, capability):
        self.descriptor = descriptor
        self.capability = capability

    def predict(self, request: PredictionRequest) -> PredictionOutput:
        return PredictionOutput(
            pred_log=np.full(len(request.source_indices), 0.25)
        )


class UnsafeFitAdapter(FrozenOnlyAdapter):
    def fit(self):
        raise AssertionError("must never be callable")


def _rf_descriptor():
    return ModelDescriptor.from_registry_entry(
        {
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
    )


def test_frozen_evaluator_runs_when_training_and_selection_apis_raise(
    tmp_path: Path, monkeypatch,
):
    import optuna
    import torch
    from sklearn.ensemble import RandomForestRegressor

    def forbidden(*_args, **_kwargs):
        raise AssertionError("training/selection API was invoked")

    monkeypatch.setattr(RandomForestRegressor, "fit", forbidden)
    monkeypatch.setattr(torch.optim, "Adam", forbidden)
    monkeypatch.setattr(optuna, "create_study", forbidden)
    artifacts = synthetic_graph_artifacts()
    descriptor = _rf_descriptor()
    capability = AdapterCapability(
        calendar=tuple(artifacts.years),
        node_labels=tuple(artifacts.node_labels.astype(str)),
        prediction_mask=artifacts.inference_edge_mask.copy(),
        graph_structure_mask=artifacts.training_edge_mask.copy(),
    )
    layout = EvaluationRunLayout.from_root(
        results_root=tmp_path, evaluation_run_id="frozen-only"
    )
    result = run_frozen_model(
        artifacts=artifacts,
        adapter=FrozenOnlyAdapter(descriptor, capability),
        descriptor=descriptor,
        target_years=(2101, 2102, 2103),
        layout=layout,
        evaluation_identity_hash="d" * 64,
        outer_test_identity_hash="0" * 64,
        test_open_authorization_id="e" * 64,
        inference_code_hash="f" * 64,
    )
    assert result["prediction_materialized_before_truth"] is True
    with pytest.raises(ArtifactError, match="training APIs"):
        audit_adapter_surface(UnsafeFitAdapter(descriptor, capability))


def test_knockout_runner_has_no_retuning_surface_and_uses_distinct_paths(
    tmp_path: Path,
):
    assert set(inspect.signature(RepositoryKnockoutBackend.run).parameters) == {
        "self",
        "requested_device",
    }
    layout = ComparisonRunLayout.from_roots(
        weights_root=tmp_path / "weights",
        results_root=tmp_path / "results",
        comparison_run_id="run",
    )
    paths = {
        layout.knockout_checkpoint(parent, tower, seed)
        for parent in PARENT_FUSION_CONDITIONS
        for tower in KNOCKOUT_TOWERS
        for seed in FINAL_SEEDS
    }
    assert len(paths) == (
        len(PARENT_FUSION_CONDITIONS) * len(KNOCKOUT_TOWERS) * len(FINAL_SEEDS)
    )
