from __future__ import annotations

import pytest
import torch
from torch_geometric.data import Data

from Scientific_Protocol.methodology_artifacts import ArtifactError
from Tuning.fusion import (
    FUSION_SEARCH_SPACE,
    score_fusion_candidate,
    validate_fusion_parameters,
)
from Training.fusion_trainer import (
    FusionTrainer,
    build_fusion_checkpoint,
    states_equal,
)
from Tuning.fusion import build_fusion_optimizer
from Evaluation.resume import validate_checkpoint
from test_fusion_residual import _model


def _parameters() -> dict[str, object]:
    """Return a complete low-level fixture for both concatenation conditions."""
    return {
        "head_geometry": "64x32",
        "head_1": 64,
        "head_2": 32,
        "head_dropout": 0.1,
        "weight_decay": 1e-6,
        "cagrad_alpha": 0.4,
        "auxiliary_absolute_log_coefficient": 0.1,
        "burn_in_epochs": 25,
        "kd_coefficient": 0.3,
        "tower_a_lr": 1e-4,
        "tower_b_lr": 2e-4,
        "tower_c_lr": 3e-4,
        "fusion_lr": 1e-3,
    }


def _live_batch():
    """Build two graph snapshots and six paired live modality rows.

    Returns:
        A batch with two Tower A graphs, node and edge histories shaped
        ``[6, sequence, features]``, and reference features shaped ``[6, 4]``.
    """
    snapshots = [
        Data(
            x=torch.randn(3, 4),
            edge_index=torch.tensor([[0, 1, 2], [1, 2, 0]]),
            edge_attr=torch.randn(3, 2),
        ),
        Data(
            x=torch.randn(3, 4),
            edge_index=torch.tensor([[0, 2, 1], [2, 1, 0]]),
            edge_attr=torch.randn(3, 2),
        ),
    ]
    return {
        "tower_a_snapshots": snapshots,
        "tower_a_snapshot_index": torch.tensor([0, 0, 0, 1, 1, 1]),
        "tower_a_source_index": torch.tensor([0, 1, 2, 0, 1, 2]),
        "tower_a_destination_index": torch.tensor([1, 2, 0, 2, 0, 1]),
        "be_src": torch.randn(6, 5, 2),
        "bc_src": torch.randn(6, 5, 2),
        "bs_src": torch.randn(6, 5, 2),
        "be_dst": torch.randn(6, 5, 2),
        "bc_dst": torch.randn(6, 5, 2),
        "bs_dst": torch.randn(6, 5, 2),
        "c_stat": torch.randn(6, 4),
        "c_dyn": torch.randn(6, 7, 3),
        "prob_feats": torch.randn(6, 4),
        "reference": torch.rand(6),
        "previous_log": torch.rand(6),
        "true_log": torch.rand(6),
    }


def _live_model():
    """Build the shared live-input fixture as a concatenation model."""
    return _model()


def test_live_multi_snapshot_tower_a_receives_downstream_gradient():
    """Plain concatenation propagates useful gradients through all live towers."""
    torch.manual_seed(17)
    model = _live_model().train()
    trainer = FusionTrainer(model)
    initialization = trainer.build_paired_initialization(
        _parameters(), seed=42, sample_count=1, total_epochs=2,
    )
    assert initialization.metadata["sampler_plan_equal"] is True
    first, second = _live_batch(), _live_batch()
    # Separate graph values make each update exercise the direct A/B/C path.
    optimizer = build_fusion_optimizer(model, _parameters())
    for batch in (first, second):
        optimizer.zero_grad(set_to_none=True)
        prediction, auxiliary = model(batch)
        (prediction.square().mean() + auxiliary.square().mean()).backward()
        optimizer.step()
    for family in model.active_towers:
        assert any(
            parameter.grad is not None
            and torch.count_nonzero(parameter.grad) > 0
            for parameter in getattr(model, family).parameters()
        ), family


def test_canonical_trainer_records_concatenation_training_contract():
    """The trainer records finite concatenation epochs and active tower state."""
    trainer = FusionTrainer(_live_model())
    result = trainer.fit(
        config=_parameters(), condition="rolling", train_batches=[_live_batch()],
        validation_batches=None, seed=42, post_burn_in_epochs=1,
    )
    assert result.history[0]["architecture"] == "plain_concatenation"
    assert result.history[-1]["architecture"] == "plain_concatenation"
    assert result.history[-1]["active_towers"] == list(result.model.active_towers)
    assert result.history[-1]["head_input_dim"] == result.model.head_input_dim
    assert result.history[-1]["gradient_state_finite"] is True
    assert torch.isfinite(torch.tensor(result.history[-1]["main_huber_loss"]))
    for family in result.model.active_towers:
        assert any(
            parameter.grad is not None
            and torch.count_nonzero(parameter.grad) > 0
            for parameter in getattr(result.model, family).parameters()
        ), family


def test_paired_initialization_is_directly_equal_without_hash_identity():
    """Paired conditions share tensors and sampler plans without hash identity."""
    trainer = FusionTrainer(_live_model())
    initialization = trainer.build_paired_initialization(
        _parameters(), seed=73, sample_count=2, total_epochs=3,
    )
    assert states_equal(initialization.state, initialization.state)
    assert initialization.metadata["sampler_plan_equal"] is True
    assert "hash" not in str(initialization.metadata).lower()


def test_duplicate_or_extra_hpo_coverage_is_rejected():
    """Fusion candidate scoring rejects duplicate fold/seed coverage and old knobs."""
    row = {
        "fold_id": "f1", "seed": 11, "wape": 0.1,
        "flow_weighted_log_mae": 0.2,
        "training_loss_finite": True, "validation_prediction_finite": True,
        "model_state_finite": True, "gradient_state_finite": True,
        "real_reconstruction_finite": True, "trajectory_complete": True,
    }
    with pytest.raises(ArtifactError, match="exactly one"):
        score_fusion_candidate(
            candidate_id="duplicate", rows=[row, dict(row)],
            required_folds=["f1"], required_seeds=[11], complexity=1, trial_order=0,
        )
    assert {"gate_width", "beta_max", "entropy_coefficient"}.isdisjoint(FUSION_SEARCH_SPACE)
    for retired in ("gate_width", "beta_max", "entropy_coefficient"):
        with pytest.raises(ArtifactError, match="Retired Fusion parameters"):
            validate_fusion_parameters({**_parameters(), retired: 0.1})


def test_concat_checkpoint_tracks_active_architecture_and_rejects_wrong_structure(tmp_path):
    """Concat checkpoints store active architecture state and reject gate state."""
    model = _live_model()
    checkpoint = build_fusion_checkpoint(
        model, condition="rolling", seed=101, target_year=2020,
        cutoff_year=2019, selected_config_name="fusion_rolling",
        configuration=_parameters(),
    )
    assert checkpoint["architecture"] == "plain_concatenation"
    assert checkpoint["active_towers"] == ["tower_a", "tower_b", "tower_c"]
    assert checkpoint["head_input_dim"] == model.head_input_dim
    path = tmp_path / "fusion.pt"
    torch.save(checkpoint, path)
    state = validate_checkpoint(
        path, model=model, expected_schema="methodology_v2_fusion_checkpoint_v2",
        expected_identity={
            "family": "fusion", "condition": "rolling", "seed": 101,
            "target_year": 2020, "cutoff_year": 2019,
            "selected_config_name": "fusion_rolling", "configuration": _parameters(),
        },
    )
    assert "tower_a.project_in.weight" in state
    assert all("gate" not in key and "beta_logit" not in key for key in state)
    assert all("tower_a_projection" not in key for key in state)
    broken = dict(checkpoint)
    broken["state_dict"] = {"gate.bad": torch.ones(1)}
    torch.save(broken, path)
    with pytest.raises(ArtifactError):
        validate_checkpoint(path, model=model)
