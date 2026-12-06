from __future__ import annotations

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
from Models.fusion_parliament import ConcatFusionNet
from Models.tower_a import DEFAULT_RESIDUAL_ALPHA, ResidualGATEncoder
from Models.tower_b import NodeExpertNetwork
from Models.tower_c import EdgeExpertNetwork


def _model(knockout=None, variant="rolling"):
    """Build a CPU concatenation model with explicit Tower initialization.

    Args:
        knockout: Structurally excluded Tower B/C family, or None.
        variant: Fusion condition, either ``rolling`` or ``rf_distill``.

    Returns:
        Model with live synthetic graph and history inputs.
    """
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
        4, 4, 3, num_layers=2, heads=2, dropout=0.0,
        alpha=DEFAULT_RESIDUAL_ALPHA, edge_dim=2, device="cpu",
    )
    tower_b = NodeExpertNetwork(2, 2, 2, 2, 2, 2, dropout=0.0)
    tower_c = EdgeExpertNetwork(4, 3, 4, 7, dropout=0.0)
    tower_bundle = {
        "bundle_hash": "fixture-bundle",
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
                "social_hidden_dim": 2, "sequence_length": 5,
                "dropout": 0.0,
            },
            "tower_c": {
                "hidden_dim": 4, "sequence_length": 7, "dropout": 0.0,
            },
        },
    }
    model = ConcatFusionNet(
        data,
        "cpu",
        head_layers=[8],
        head_dropout=0.0,
        variant=variant,
        tower_bundle=tower_bundle,
        representation_knockout=knockout,
    ).eval()
    return model


@pytest.mark.parametrize("condition", ("rolling", "rf_distill"))
@pytest.mark.parametrize("tower", ("tower_b", "tower_c"))
def test_knockout_removes_disabled_module_and_representation(condition, tower):
    """Check both Fusion conditions use only active knockout modules."""
    model = _model(tower, variant=condition)
    batch = _live_batch()
    with torch.no_grad():
        components = model._fusion_components(batch)
    survivor = "tower_c" if tower == "tower_b" else "tower_b"
    width = 4 if survivor == "tower_c" else 24
    assert model.active_towers == ("tower_a", survivor)
    assert not hasattr(model, tower)
    assert not hasattr(model, f"fusion_norm_{tower[-1]}")
    assert tower not in components["boundary_representations"]
    assert set(components["boundary_representations"]) == set(model.active_towers)
    assert components["fused"].shape == (2, model.total_raw)
    assert components["fused"].shape[1] == model.tower_dims["tower_a"] + width
    assert model.head_input_dim == model.tower_dims["tower_a"] + width + 4
    assert model.head[0].in_features == model.head_input_dim
    assert model.auxiliary_head[0].in_features == model.head_input_dim
    assert not hasattr(model, "gate")
    assert not hasattr(model, "tower_a_projection")
    assert not hasattr(model, "beta_logit")
    assert all(tower not in key for key in model.state_dict())
    diagnostics = model.last_representation_knockout_diagnostics
    assert diagnostics["architecture"] == "plain_concatenation"
    assert diagnostics["active_towers"] == ["tower_a", survivor]
    assert diagnostics["head_input_dim"] == model.head_input_dim
    assert diagnostics["inactive_tower_has_representation"] is False


def test_parent_fusion_concatenates_all_active_towers_and_references():
    """The complete model concatenates A/B/C representations before references."""
    parent = _model(None)
    batch = _live_batch()
    with torch.no_grad():
        prediction, auxiliary, representations = parent.forward_with_representations(batch)
    assert prediction.shape == auxiliary.shape == (2, 1)
    assert parent.representation_knockout is None
    assert parent.active_towers == ("tower_a", "tower_b", "tower_c")
    assert tuple(representations) == parent.active_towers
    joined = torch.cat(
        [representations[family] for family in parent.active_towers] + [batch["prob_feats"]],
        dim=1,
    )  # [batch_size, concatenated A/B/C widths + 4 reference features]
    torch.testing.assert_close(prediction, parent.head(joined))
    torch.testing.assert_close(auxiliary, parent.auxiliary_head(joined))
    assert not hasattr(parent, "gate")
    assert not hasattr(parent, "tower_a_projection")
    assert not hasattr(parent, "beta_logit")
    assert torch.count_nonzero(representations["tower_a"]) > 0
    assert any(parameter.requires_grad for parameter in parent.tower_a.parameters())


def test_canonical_knockout_roster_contains_only_b_and_c_for_both_conditions():
    """The fixed roster contains both B/C knockouts for each parent and seed."""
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


def _live_batch():
    """Build two synthetic live graph, node-history and edge-history pairs.

    Returns:
        Features with A nodes ``[3, 4]``, B histories ``[2, 5, 2]``, C
        histories ``[2, 7, 3]``, and reference features ``[2, 4]``.
    """
    snapshot = Data(
        x=torch.arange(12, dtype=torch.float32).reshape(3, 4) / 10.0,
        edge_index=torch.tensor([[0, 1, 2], [1, 2, 0]]),
        edge_attr=torch.ones((3, 2)),
    )
    return {
        "tower_a_snapshots": (snapshot,),
        "tower_a_snapshot_index": torch.zeros(2, dtype=torch.long),  # [2]
        "tower_a_source_index": torch.tensor([0, 1]),  # [2]
        "tower_a_destination_index": torch.tensor([1, 2]),  # [2]
        "be_src": torch.randn(2, 5, 2),  # [2, 5, 2]
        "bc_src": torch.randn(2, 5, 2),  # [2, 5, 2]
        "bs_src": torch.randn(2, 5, 2),  # [2, 5, 2]
        "be_dst": torch.randn(2, 5, 2),  # [2, 5, 2]
        "bc_dst": torch.randn(2, 5, 2),  # [2, 5, 2]
        "bs_dst": torch.randn(2, 5, 2),  # [2, 5, 2]
        "c_stat": torch.randn(2, 4),  # [2, 4]
        "c_dyn": torch.randn(2, 7, 3),  # [2, 7, 3]
        "prob_feats": torch.zeros(2, 4),  # [2, 4]
    }
