from __future__ import annotations

import types

import numpy as np
import pytest
import torch
from torch_geometric.data import Data

from Models.fusion_parliament import GravityGatedNet
from Models.tower_a import DEFAULT_RESIDUAL_ALPHA, ResidualGATEncoder
from Models.tower_b import NodeExpertNetwork
from Models.tower_c import EdgeExpertNetwork


def _model(knockout=None):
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
            "bundle_id": "fixture-towers",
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
        representation_knockout=knockout,
        beta_max=0.20,
    )

    def representations(self, batch):
        return batch["raw_a"], batch["raw_b"], batch["raw_c"]

    model._tower_representations = types.MethodType(representations, model)
    return model


def _batch(model, *, count=5):
    return {
        "raw_a": torch.randn(count, model.fusion_norm_a.normalized_shape[0], requires_grad=True),
        "raw_b": torch.randn(count, model.fusion_norm_b.normalized_shape[0], requires_grad=True),
        "raw_c": torch.randn(count, model.fusion_norm_c.normalized_shape[0], requires_grad=True),
        "prob_feats": torch.randn(count, 4),
    }


def test_tower_a_residual_matches_formula_and_is_norm_bounded():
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
    torch.manual_seed(3)
    model = _model().eval()
    batch = _batch(model)
    first = model._fusion_components(batch)
    changed_a = {**batch, "raw_a": batch["raw_a"] * 100.0 + 20.0}
    second = model._fusion_components(changed_a)
    torch.testing.assert_close(first["h_bc"], second["h_bc"])
    assert torch.count_nonzero(first["delta_a"]) == 0
    output, _, auxiliary, _ = model.forward_with_representations(batch)
    manual = model.head(torch.cat([first["h_bc"], batch["prob_feats"]], dim=1))
    manual_aux = model.auxiliary_head(torch.cat([first["h_bc"], batch["prob_feats"]], dim=1))
    torch.testing.assert_close(output, manual)
    torch.testing.assert_close(auxiliary, manual_aux)


@pytest.mark.parametrize("tower", ("tower_b", "tower_c"))
def test_knockouts_zero_fusion_boundary_without_hidden_path(tower):
    torch.manual_seed(4)
    parent = _model().eval()
    knockout = _model(tower).eval()
    knockout.load_state_dict(parent.state_dict())
    with torch.no_grad():
        parent.beta_logit.fill_(0.5)
        knockout.beta_logit.fill_(0.5)
    batch = _batch(parent)
    parts = knockout._fusion_components(batch)
    index = {"tower_b": 1, "tower_c": 2}[tower]
    assert torch.count_nonzero(parts["boundary_representations"][index]) == 0
    assert torch.count_nonzero(parts["boundary_representations"][0]) > 0
    assert torch.count_nonzero(parts["delta_a"]) > 0


def test_residual_branch_is_trainable_after_beta_leaves_zero():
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
