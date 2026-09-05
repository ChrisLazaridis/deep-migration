from __future__ import annotations

import types

import numpy as np
import pytest
import torch
from torch_geometric.data import Data

from Comparison.contracts import (
    FINAL_SEEDS,
    KNOCKOUT_CONDITIONS,
    KNOCKOUT_TOWERS,
    PARENT_FUSION_CONDITIONS,
    knockout_roster,
)
from Models.fusion_parliament import GravityGatedNet
from Models.tower_a import DEFAULT_RESIDUAL_ALPHA, ResidualGATEncoder
from Models.tower_b import NodeExpertNetwork
from Models.tower_c import EdgeExpertNetwork


def _model(knockout):
    snapshot = Data(
        x=torch.ones((3, 4)),
        edge_index=torch.tensor([[0, 1, 2], [1, 2, 0]]),
        edge_attr=torch.ones((3, 2)),
    )
    data = {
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
        4, 128, 32, num_layers=3, heads=8, dropout=0.2,
        alpha=DEFAULT_RESIDUAL_ALPHA, edge_dim=2, device="cpu",
    )
    tower_b = NodeExpertNetwork(2, 2, 2, 4, 4, 4, dropout=0.0)
    tower_c = EdgeExpertNetwork(4, 3, 32, 7, dropout=0.1)
    tower_bundle = {
        "bundle_id": "fixture-bundle",
        "states": {
            "tower_a": tower_a.state_dict(),
            "tower_b": tower_b.state_dict(),
            "tower_c": tower_c.state_dict(),
        },
        "configs": {
            "tower_a": {
                "hidden_dim": 128, "output_dim": 32, "gat_heads": 8,
                "layers": 3, "dropout": 0.2,
                "residual_alpha": DEFAULT_RESIDUAL_ALPHA,
            },
            "tower_b": {
                "economic_hidden_dim": 4, "conflict_hidden_dim": 4,
                "social_hidden_dim": 4, "sequence_length": 5,
                "dropout": 0.0,
            },
            "tower_c": {
                "hidden_dim": 32, "sequence_length": 7, "dropout": 0.1,
            },
        },
    }
    model = GravityGatedNet(
        data,
        "cpu",
        gate_layers=[8],
        head_layers=[8],
        head_dropout=0.0,
        variant="rolling",
        tower_bundle=tower_bundle,
        representation_knockout=knockout,
    ).eval()
    fixed = (
        torch.arange(256, dtype=torch.float32).reshape(2, 128),
        torch.arange(96, dtype=torch.float32).reshape(2, 48) + 1000,
        torch.arange(64, dtype=torch.float32).reshape(2, 32) + 2000,
    )

    def representations(self, batch):
        return tuple(value.clone() for value in fixed)

    model._tower_representations = types.MethodType(representations, model)
    return model, fixed


@pytest.mark.parametrize(
    ("tower", "index"), (("tower_b", 1), ("tower_c", 2))
)
def test_exactly_one_representation_zeroed_immediately_before_gate(tower, index):
    model, fixed = _model(tower)
    captured = {}

    def capture(_, inputs):
        captured["gate_input"] = inputs[0].detach().clone()

    hook = model.gate.register_forward_pre_hook(capture)
    batch = {"prob_feats": torch.zeros((2, 4))}
    with torch.no_grad():
        components = model._fusion_components(batch)
    hook.remove()
    representations = components["boundary_representations"]
    assert representations[index].shape == fixed[index].shape
    assert torch.count_nonzero(representations[index]) == 0
    gate_input = captured["gate_input"]
    assert gate_input.shape[1] == 48 + 32
    start, end = ((0, 48) if tower == "tower_b" else (48, 80))
    assert torch.count_nonzero(gate_input[:, start:end]) == 0
    assert model.last_representation_knockout_diagnostics["applied_at"] == (
        "post_fusion_layernorm_before_first_fusion_use"
    )


def test_parent_fusion_keeps_tower_a_active_and_functional():
    parent, fixed = _model(None)
    batch = {"prob_feats": torch.zeros((2, 4))}
    with torch.no_grad():
        parent_components = parent._fusion_components(batch)
        parent_result = parent.forward_with_representations(batch)
    assert parent_result[0].shape == (2, 1)
    assert parent.representation_knockout is None
    assert torch.count_nonzero(parent_components["boundary_representations"][0]) > 0
    assert any(parameter.requires_grad for parameter in parent.tower_a.parameters())


def test_canonical_knockout_roster_contains_only_b_and_c_for_both_conditions():
    roster = knockout_roster()
    expected_conditions = {
        f"{parent}_knockout_{tower}"
        for parent in PARENT_FUSION_CONDITIONS
        for tower in KNOCKOUT_TOWERS
    }
    assert len(roster) == len(expected_conditions) * len(FINAL_SEEDS)
    assert set(KNOCKOUT_TOWERS) == {"tower_b", "tower_c"}
    assert {item.condition for item in roster} == expected_conditions
    assert {item.condition for item in roster} == set(KNOCKOUT_CONDITIONS)
    assert {item.seed for item in roster} == set(FINAL_SEEDS)
