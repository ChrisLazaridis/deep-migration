from __future__ import annotations

import torch

from Tuning.fusion import (
    build_fusion_optimizer,
    score_fusion_candidate,
    select_fusion_candidate,
)
from Models.fusion_parliament import GravityGatedNet
from test_fusion_residual import _batch, _model


def _parameters():
    return {
        "tower_a_lr": 1e-4,
        "tower_b_lr": 2e-4,
        "tower_c_lr": 3e-4,
        "fusion_lr": 1e-3,
        "beta_max": 0.20,
        "weight_decay": 1e-6,
        "cagrad_alpha": 0.4,
        "entropy_coefficient": 0.01,
        "auxiliary_absolute_log_coefficient": 0.1,
        "kd_coefficient": 0.3,
    }


def _rows(wape, log_mae):
    return [
        {
            "fold_id": fold, "seed": seed, "wape": value,
            "flow_weighted_log_mae": log_mae,
            "training_loss_finite": True, "validation_prediction_finite": True,
            "model_state_finite": True, "gradient_state_finite": True,
            "real_reconstruction_finite": True, "trajectory_complete": True,
        }
        for fold, seed, value in (("f1", 11, wape[0]), ("f2", 11, wape[1]))
    ]


def test_optimizer_groups_are_disjoint_and_all_towers_trainable():
    model = _model()
    optimizer = build_fusion_optimizer(model, _parameters())
    names = [group["name"] for group in optimizer.param_groups]
    assert names == ["tower_a", "tower_b", "tower_c", "fusion"]
    assert [group["lr"] for group in optimizer.param_groups] == [1e-4, 2e-4, 3e-4, 1e-3]
    parameters = [parameter for group in optimizer.param_groups for parameter in group["params"]]
    assert len({id(parameter) for parameter in parameters}) == len(parameters)
    assert {id(parameter) for parameter in parameters} == {
        id(parameter) for parameter in model.parameters()
    }
    assert all(parameter.requires_grad for parameter in parameters)


def test_live_tower_a_path_receives_gradients_after_beta_update():
    torch.manual_seed(6)
    model = _model().train()
    model._tower_representations = __import__("types").MethodType(
        GravityGatedNet._tower_representations, model
    )
    optimizer = build_fusion_optimizer(model, _parameters())
    snapshot = model.tower_a
    graph = {
        "tower_a_x": torch.randn(3, 4),
        "tower_a_edge_index": torch.tensor([[0, 1, 2], [1, 2, 0]]),
        "tower_a_edge_attr": torch.randn(3, 2),
        "tower_a_source_index": torch.tensor([0, 1, 2, 0, 1, 2]),
        "tower_a_destination_index": torch.tensor([1, 2, 0, 2, 0, 1]),
        "be_src": torch.randn(6, 5, 2), "bc_src": torch.randn(6, 5, 2),
        "bs_src": torch.randn(6, 5, 2), "be_dst": torch.randn(6, 5, 2),
        "bc_dst": torch.randn(6, 5, 2), "bs_dst": torch.randn(6, 5, 2),
        "c_stat": torch.randn(6, 4), "c_dyn": torch.randn(6, 7, 3),
        "prob_feats": torch.randn(6, 4),
    }
    # The first exact-zero-beta update moves beta; the second proves Tower A and
    # its projection receive the intended live Fusion gradient.
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        prediction, _, auxiliary = model(graph)
        (prediction.square().mean() + auxiliary.square().mean()).backward()
        optimizer.step()
    assert model.beta_logit.grad is not None and torch.count_nonzero(model.beta_logit.grad) > 0
    assert model.tower_a_projection.weight.grad is not None
    assert torch.count_nonzero(model.tower_a_projection.weight.grad) > 0
    assert snapshot.project_in.weight.grad is not None
    assert torch.count_nonzero(snapshot.project_in.weight.grad) > 0
    assert model.tower_b.gru_econ.weight_ih_l0.grad is not None
    assert model.tower_c.gru.weight_ih_l0.grad is not None
    assert model.head[0].weight.grad is not None


def test_fusion_hpo_uses_wape_ddof_zero_and_declared_tie_breaks():
    first = score_fusion_candidate(
        candidate_id="first", rows=_rows([0.2, 0.4], 0.5),
        required_folds=["f1", "f2"], required_seeds=[11], complexity=20, trial_order=2,
    )
    second = score_fusion_candidate(
        candidate_id="second", rows=_rows([0.3, 0.3], 0.4),
        required_folds=["f1", "f2"], required_seeds=[11], complexity=10, trial_order=1,
    )
    assert first is not None and second is not None
    assert abs(first.score - 0.35) < 1e-12
    assert second.score == 0.3
    assert select_fusion_candidate([first, second]).candidate_id == "second"


def test_nonfinite_or_incomplete_fold_is_hard_infeasible():
    rows = _rows([0.2, 0.3], 0.4)
    rows[1]["trajectory_complete"] = False
    assert score_fusion_candidate(
        candidate_id="bad", rows=rows, required_folds=["f1", "f2"],
        required_seeds=[11], complexity=1, trial_order=1,
    ) is None
