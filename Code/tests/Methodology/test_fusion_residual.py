from __future__ import annotations

import numpy as np
import pytest
import torch
from torch_geometric.data import Data

from Evaluation.run_plan3_gpu_smoke import fusion_parameter_counts
from Models.fusion_parliament import ConcatFusionNet
from Models.tower_a import DEFAULT_RESIDUAL_ALPHA, ResidualGATEncoder
from Models.tower_b import NodeExpertNetwork
from Models.tower_c import EdgeExpertNetwork


def _model(knockout: str | None = None, variant: str = "rolling") -> ConcatFusionNet:
    """Build a small live-input concatenation model for one Fusion topology.

    Args:
        knockout: Tower family structurally excluded from construction, either
            ``tower_b``, ``tower_c``, or None.
        variant: Training condition, ``rolling`` or ``rf_distill``.

    Returns:
        CPU model with synthetic Tower A graph inputs shaped ``[3, 4]`` node
        features and Tower B/C sequence lengths 5 and 7.
    """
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
    return ConcatFusionNet(
        factory_data,
        "cpu",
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
    )


def _batch(count: int = 5) -> dict[str, object]:
    """Create live Tower inputs and pair-aligned reference features.

    Args:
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
        "prob_feats": torch.randn(count, 4),  # [batch_size, 4]
    }


def test_full_model_heads_receive_active_representations_then_references() -> None:
    """Both heads consume active normalized representations in A/B/C order."""
    model = _model().eval()
    batch = _batch()
    with torch.no_grad():
        prediction, auxiliary, representations = model.forward_with_representations(batch)
    expected_order = ("tower_a", "tower_b", "tower_c")
    assert tuple(representations) == expected_order
    joined = torch.cat(
        [representations[family] for family in expected_order] + [batch["prob_feats"]],
        dim=1,
    )  # [batch_size, sum(active representation widths) + 4 reference features]
    assert model.head_input_dim == joined.shape[1]
    assert model.head[0].in_features == joined.shape[1]
    assert model.auxiliary_head[0].in_features == joined.shape[1]
    torch.testing.assert_close(prediction, model.head(joined))
    torch.testing.assert_close(auxiliary, model.auxiliary_head(joined))
    assert not hasattr(model, "gate")
    assert not hasattr(model, "tower_a_projection")
    assert not hasattr(model, "beta_logit")
    assert not any("gate" in key or "beta_logit" in key for key in model.state_dict())


def test_fixed_full_concat_preset_uses_fewer_parameters_than_measured_gated_model() -> None:
    """The preset concatenation model removes 1,307 trainable gated parameters."""
    counts = fusion_parameter_counts()
    assert counts["full"] == 179272
    assert counts["full"] < 180579
    assert counts["full"] == 180579 - 1307


@pytest.mark.parametrize("condition", ("rolling", "rf_distill"))
@pytest.mark.parametrize("tower", ("tower_b", "tower_c"))
def test_knockout_removes_tower_and_concats_only_survivors(
    condition: str, tower: str,
) -> None:
    """Structural knockouts omit disabled state and train each retained tower."""
    torch.manual_seed(4)
    model = _model(tower, variant=condition).train()
    batch = _batch(count=6)
    prediction, auxiliary, representations = model.forward_with_representations(batch)
    survivor = "tower_c" if tower == "tower_b" else "tower_b"
    survivor_width = 4 if survivor == "tower_c" else 24
    assert model.active_towers == ("tower_a", survivor)
    assert tower not in representations
    assert tuple(representations) == model.active_towers
    assert representations[survivor].shape == (6, survivor_width)
    assert not hasattr(model, tower)
    assert not hasattr(model, f"fusion_norm_{tower[-1]}")
    assert not hasattr(model, "gate")
    assert not hasattr(model, "tower_a_projection")
    assert not hasattr(model, "beta_logit")
    assert model.head_input_dim == survivor_width + model.tower_dims["tower_a"] + 4
    assert model.head[0].in_features == model.head_input_dim
    assert model.auxiliary_head[0].in_features == model.head_input_dim
    assert all(tower not in key for key in model.state_dict())
    assert all("gate" not in key and "beta_logit" not in key for key in model.state_dict())
    assert prediction.shape == auxiliary.shape == (6, 1)
    (prediction.square().mean() + auxiliary.square().mean()).backward()
    for family in model.active_towers:
        assert any(
            parameter.grad is not None
            and torch.count_nonzero(parameter.grad) > 0
            for parameter in getattr(model, family).parameters()
        ), family
