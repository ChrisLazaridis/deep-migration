from __future__ import annotations

import numpy as np
import pytest
import torch
from torch_geometric.data import Data

from Scientific_Protocol.methodology_artifacts import ArtifactError
from Training.fusion_trainer import FusionTrainer, _move_value, _row_batch
from test_fusion_residual import _model


def _parameters() -> dict[str, object]:
    """Return complete low-level settings for both Fusion conditions."""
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


def _live_model():
    """Build a live-input concatenation model for trainer payload checks."""
    return _model()


def _row_payload(device: torch.device, *, teacher: bool) -> dict[str, object]:
    snapshots = (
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
    )
    rows: dict[str, object] = {
        "tower_a_snapshots": snapshots,
        "tower_a_snapshot_index": torch.tensor([0, 0, 0, 1, 1, 1], device=device),
        "tower_a_source_index": torch.tensor([0, 1, 2, 0, 1, 2], device=device),
        "tower_a_destination_index": torch.tensor([1, 2, 0, 2, 0, 1], device=device),
        "be_src": torch.randn(6, 5, 2, device=device),
        "bc_src": torch.randn(6, 5, 2, device=device),
        "bs_src": torch.randn(6, 5, 2, device=device),
        "be_dst": torch.randn(6, 5, 2, device=device),
        "bc_dst": torch.randn(6, 5, 2, device=device),
        "bs_dst": torch.randn(6, 5, 2, device=device),
        "c_stat": torch.randn(6, 4, device=device),
        "c_dyn": torch.randn(6, 7, 3, device=device),
        "prob_feats": torch.randn(6, 4, device=device),
        "reference": torch.rand(6, device=device),
        "previous_log": torch.rand(6, device=device),
        "true_log": torch.rand(6, device=device),
        "target_year": torch.full((6,), 2015, dtype=torch.long, device=device),
        "source_idx": torch.tensor([0, 1, 2, 0, 1, 2], device=device),
        "destination_idx": torch.tensor([1, 2, 0, 2, 0, 1], device=device),
        "eligible": torch.ones(6, dtype=torch.bool, device=device),
    }
    if teacher:
        rows["teacher_residual"] = torch.zeros(6, device=device)
        rows["teacher_available"] = torch.ones(6, dtype=torch.bool, device=device)
    return rows


def test_row_batch_and_paired_universe_accept_cpu_torch_rows():
    left = {
        "true_log": torch.tensor([1.0, float("nan")]),
        "previous_log": np.array([0.5, 0.25]),
        "target_year": np.array([2015, 2016]),
    }
    right = {
        "true_log": np.array([1.0, float("nan")]),
        "previous_log": torch.tensor([0.5, 0.25]),
        "target_year": torch.tensor([2015, 2016]),
    }
    selected = _row_batch(left, [1])

    assert torch.isnan(selected["true_log"]).all()
    FusionTrainer._validate_paired_batch_universe(left, right)
    with pytest.raises(ArtifactError, match="NumPy array or Torch tensor"):
        FusionTrainer._validate_paired_batch_universe(
            {"true_log": [1.0]}, {"true_log": torch.tensor([1.0])}
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for this regression")
def test_cuda_row_payload_runs_fit_and_both_paired_conditions():
    """Managed CUDA rows train plain concatenation under both conditions."""
    device = torch.device("cuda:0")
    assert torch.cuda.is_available()
    assert torch.cuda.current_device() == 0

    rolling = _row_payload(device, teacher=False)
    rf_distill = _row_payload(device, teacher=True)
    for field in (
        "true_log", "previous_log", "reference", "target_year",
        "source_idx", "destination_idx", "eligible",
    ):
        rf_distill[field] = rolling[field]

    selected = _row_batch(rolling, [1, 4])
    assert selected["true_log"].device == device
    assert selected["reference"].device == device

    trainer = FusionTrainer(_live_model(), device=device)
    direct = trainer.fit(
        config=_parameters(), condition="rolling", train_batches=rolling,
        validation_batches=None, seed=42, post_burn_in_epochs=1,
        checkpoint_epochs=(1,),
    )
    assert direct.history[-1]["architecture"] == "plain_concatenation"
    assert direct.history[-1]["active_towers"] == ["tower_a", "tower_b", "tower_c"]
    assert direct.checkpoints

    outcomes, _ = trainer.fit_paired_condition_outcomes(
        config=_parameters(), rolling_train_batches=rolling,
        rf_distill_train_batches=rf_distill,
        rolling_validation_batches=None, rf_distill_validation_batches=None,
        seed=42, post_burn_in_epochs=1, checkpoint_epochs=(1,),
    )
    assert outcomes["rolling"]["status"] == "completed"
    assert outcomes["rf_distill"]["status"] == "completed"
    assert outcomes["rolling"]["result"].history[-1]["architecture"] == "plain_concatenation"
    assert outcomes["rf_distill"]["result"].history[-1]["architecture"] == "plain_concatenation"
