from __future__ import annotations

import numpy as np
import pytest
import torch
from torch_geometric.data import Data

from Models.fusion_parliament import GravityGatedNet
from Models.tower_a import DEFAULT_RESIDUAL_ALPHA, ResidualGATEncoder
from Models.tower_b import NodeExpertNetwork
from Models.tower_c import EdgeExpertNetwork


def _model(knockout=None, variant="rolling"):
    """Build a small live-input Fusion model for both training conditions."""
    snapshot = Data(
        x=torch.ones((3, 4)),
        edge_index=torch.tensor([[0, 1, 2], [1, 2, 0]]),
        edge_attr=torch.ones((3, 2)),
    )
    factory_data = {
        "Tower_A": [snapshot],
        "Tower_B": {
            "x_econ": np.ones((3, 5, 2), dtype=np.float32),
            "x_conf": np.ones((3, 5, 2), dtype=np.float32),
            "x_soc": np.ones((3, 5, 2), dtype=np.float32),
        },
        "Tower_C": {
            "c_static": np.ones((3, 3, 4), dtype=np.float32),
            "c_dynamic": np.ones((3, 3, 7, 3), dtype=np.float32),
        },
    }
    tower_a = ResidualGATEncoder(
        4, 4, 3, num_layers=2, heads=2, dropout=0.0,
        alpha=DEFAULT_RESIDUAL_ALPHA, edge_dim=2, device="cpu",
    )
    tower_b = NodeExpertNetwork(2, 2, 2, 2, 2, 2, dropout=0.0)
    tower_c = EdgeExpertNetwork(4, 3, 4, 7, dropout=0.0)
    model = GravityGatedNet(
        factory_data,
        "cpu",
        gate_layers=[8],
        head_layers=[8],
        head_dropout=0.0,
        tower_bundle={
            "bundle_hash": "fixture-towers",
            "states": {
                "tower_a": tower_a.state_dict(),
                "tower_b": tower_b.state_dict(),
                "tower_c": tower_c.state_dict(),
            },
            "configs": {
                "tower_a": {
                    "hidden_dim": 4, "output_dim": 3, "gat_heads": 2,
                    "layers": 2, "dropout": 0.0,
                    "residual_alpha": DEFAULT_RESIDUAL_ALPHA,
                },
                "tower_b": {
                    "economic_hidden_dim": 2, "conflict_hidden_dim": 2,
                    "social_hidden_dim": 2, "sequence_length": 5, "dropout": 0.0,
                },
                "tower_c": {"hidden_dim": 4, "sequence_length": 7, "dropout": 0.0},
            },
        },
        variant=variant,
        representation_knockout=knockout,
        beta_max=0.20,
    )
    return model


def _batch(model, *, count=5):
    """Create live Tower inputs and pair-aligned reference features.

    Args:
        model: Model whose active Tower dimensions determine optional inputs.
        count: Number of paired examples, ``[batch_size]``.

    Returns:
        Input tensors with A nodes ``[3, 4]``, B histories
        ``[batch_size, 5, 2]``, C histories ``[batch_size, 7, 3]``, and
        probabilistic features ``[batch_size, 4]``.
    """
    graph = Data(
        x=torch.arange(12, dtype=torch.float32).reshape(3, 4) / 10.0,
        edge_index=torch.tensor([[0, 1, 2], [1, 2, 0]]),
        edge_attr=torch.ones((3, 2)),
    )
    source = torch.arange(count) % 3  # [batch_size]
    destination = (source + 1) % 3  # [batch_size]
    return {
        "tower_a_snapshots": (graph,),
        "tower_a_snapshot_index": torch.zeros(count, dtype=torch.long),  # [batch_size]
        "tower_a_source_index": source,  # [batch_size]
        "tower_a_destination_index": destination,  # [batch_size]
        "be_src": torch.randn(count, 5, 2),  # [batch_size, 5, 2]
        "bc_src": torch.randn(count, 5, 2),  # [batch_size, 5, 2]
        "bs_src": torch.randn(count, 5, 2),  # [batch_size, 5, 2]
        "be_dst": torch.randn(count, 5, 2),  # [batch_size, 5, 2]
        "bc_dst": torch.randn(count, 5, 2),  # [batch_size, 5, 2]
        "bs_dst": torch.randn(count, 5, 2),  # [batch_size, 5, 2]
        "c_stat": torch.randn(count, 4),  # [batch_size, 4]
        "c_dyn": torch.randn(count, 7, 3),  # [batch_size, 7, 3]
        "prob_feats": torch.randn(count, 4),
    }


def test_tower_a_residual_matches_formula_and_is_norm_bounded():
    """The Tower A residual stays aligned and norm-bounded."""
    torch.manual_seed(2)
    model = _model().eval()
    with torch.no_grad():
        model.beta_logit.fill_(0.7)
    batch = _batch(model)
    components = model._fusion_components(batch)
    expected = (
        components["beta"]
        * torch.linalg.vector_norm(components["h_bc"], dim=1, keepdim=True)
        * components["u_a"]
        / (torch.linalg.vector_norm(components["u_a"], dim=1, keepdim=True) + model.residual_eps)
    )
    torch.testing.assert_close(components["delta_a"], expected)
    assert torch.all(components["contribution_ratio"] <= model.beta_max + 1e-6)

    with torch.no_grad():
        model.tower_a_projection.weight.mul_(1_000_000.0)
    scaled = model._fusion_components(batch)
    assert torch.all(scaled["contribution_ratio"] <= model.beta_max + 1e-6)


def test_beta_zero_is_exact_bc_parent_and_a_cannot_change_backbone():
    """A has no backbone path while its residual scale is exactly zero."""
    torch.manual_seed(3)
    model = _model().eval()
    batch = _batch(model)
    first = model._fusion_components(batch)
    changed_snapshot = {
        **batch["tower_a_snapshots"][0].to_dict(),
        "x": batch["tower_a_snapshots"][0].x * 100.0 + 20.0,
    }
    changed_a = {**batch, "tower_a_snapshots": (Data(**changed_snapshot),)}
    second = model._fusion_components(changed_a)
    torch.testing.assert_close(first["h_bc"], second["h_bc"])
    assert torch.count_nonzero(first["delta_a"]) == 0
    output, _, auxiliary, _ = model.forward_with_representations(batch)
    manual = model.head(torch.cat([first["h_bc"], batch["prob_feats"]], dim=1))
    manual_aux = model.auxiliary_head(torch.cat([first["h_bc"], batch["prob_feats"]], dim=1))
    torch.testing.assert_close(output, manual)
    torch.testing.assert_close(auxiliary, manual_aux)


@pytest.mark.parametrize("condition", ("rolling", "rf_distill"))
@pytest.mark.parametrize("tower", ("tower_b", "tower_c"))
def test_knockout_removes_tower_and_sizes_surviving_fusion_path(condition, tower):
    """Knockouts omit disabled state and train each retained Tower directly."""
    torch.manual_seed(4)
    knockout = _model(tower, variant=condition).train()
    with torch.no_grad():
        knockout.beta_logit.fill_(0.5)
    batch = _batch(knockout, count=6)
    parts = knockout._fusion_components(batch)
    survivor = "tower_c" if tower == "tower_b" else "tower_b"
    survivor_width = 4 if survivor == "tower_c" else 24
    assert tower not in knockout.active_towers
    assert not hasattr(knockout, tower)
    assert not hasattr(knockout, f"fusion_norm_{tower[-1]}")
    assert not hasattr(knockout, "gate")
    assert tower not in parts["boundary_representations"]
    assert parts["weights"] is None
    assert set(parts["boundary_representations"]) == set(knockout.active_towers)
    assert parts["h_bc"].shape == (6, survivor_width)
    assert knockout.tower_a_projection.in_features == 12
    assert knockout.tower_a_projection.out_features == survivor_width
    assert knockout.head[0].in_features == survivor_width + 4
    assert knockout.auxiliary_head[0].in_features == survivor_width + 4
    assert all(tower not in key for key in knockout.state_dict())
    assert torch.count_nonzero(parts["delta_a"]) > 0
    prediction, _, auxiliary = knockout(batch)
    (prediction.square().mean() + auxiliary.square().mean()).backward()
    for family in knockout.active_towers:
        assert any(
            parameter.grad is not None
            and torch.count_nonzero(parameter.grad) > 0
            for parameter in getattr(knockout, family).parameters()
        ), family


def test_residual_branch_is_trainable_after_beta_leaves_zero():
    """Tower A and its residual projection receive gradients after beta moves."""
    torch.manual_seed(5)
    model = _model().train()
    with torch.no_grad():
        model.beta_logit.fill_(0.2)
    batch = _batch(model, count=6)
    prediction, _, auxiliary, _ = model.forward_with_representations(batch)
    (prediction.square().mean() + auxiliary.square().mean()).backward()
    assert model.fusion_norm_a.weight.grad is not None
    assert torch.count_nonzero(model.fusion_norm_a.weight.grad) > 0
    assert model.tower_a_projection.weight.grad is not None
    assert torch.count_nonzero(model.tower_a_projection.weight.grad) > 0
    assert model.beta_logit.grad is not None
    assert model.head[0].weight.grad is not None
