"""Fixture-only canonical Fusion representation-knockout GPU smoke."""
from __future__ import annotations

import json
import types
from typing import Any, Sequence

import numpy as np
import torch
from torch_geometric.data import Data

from Models.fusion_parliament import GravityGatedNet
from Models.tower_a import ResidualGATEncoder
from Models.tower_b import NodeExpertNetwork
from Models.tower_c import EdgeExpertNetwork
from Scientific_Protocol.artifacts import ArtifactError, sha256_json


def _fixture() -> tuple[dict[str, Any], dict[str, Any]]:
    snapshot = Data(
        x=torch.ones((3, 4), dtype=torch.float32),
        edge_index=torch.tensor([[0, 1, 2], [1, 2, 0]], dtype=torch.long),
        edge_attr=torch.ones((3, 2), dtype=torch.float32),
    )
    factory_data = {
        "Tower_A": [snapshot],
        "Tower_B": {
            "x_econ": np.ones((3, 3, 2), dtype=np.float32),
            "x_conf": np.ones((3, 3, 2), dtype=np.float32),
            "x_soc": np.ones((3, 3, 2), dtype=np.float32),
        },
        "Tower_C": {
            "c_static": np.ones((3, 3, 4), dtype=np.float32),
            "c_dynamic": np.ones((3, 3, 3, 3), dtype=np.float32),
        },
    }
    configs = {
        "tower_a": {
            "hidden_dim": 4,
            "output_dim": 4,
            "gat_heads": 1,
            "layers": 2,
            "dropout": 0.0,
            "residual_alpha": 0.25,
        },
        "tower_b": {
            "economic_hidden_dim": 2,
            "conflict_hidden_dim": 2,
            "social_hidden_dim": 2,
            "sequence_length": 2,
            "dropout": 0.0,
        },
        "tower_c": {
            "hidden_dim": 4,
            "sequence_length": 2,
            "dropout": 0.0,
        },
    }
    tower_a = ResidualGATEncoder(
        4,
        4,
        4,
        num_layers=2,
        heads=1,
        dropout=0.0,
        alpha=0.25,
        edge_dim=2,
        device="cpu",
    )
    tower_b = NodeExpertNetwork(
        2,
        2,
        2,
        hidden_econ=2,
        hidden_conf=2,
        hidden_soc=2,
        dropout=0.0,
    )
    tower_c = EdgeExpertNetwork(4, 3, 4, 2, dropout=0.0)
    tower_bundle = {
        "schema_version": "scientific_plan3_gpu_smoke_bundle_v1",
        "bundle_hash": sha256_json(
            {"fixture": True, "tower_dimensions": [16, 24, 4]}
        ),
        "seed": 101,
        "states": {
            "tower_a": tower_a.state_dict(),
            "tower_b": tower_b.state_dict(),
            "tower_c": tower_c.state_dict(),
        },
        "configs": configs,
        "test_fixture": True,
        "production_eligible": False,
        "evaluation_eligible": False,
    }
    return factory_data, tower_bundle


def run_gpu_smoke() -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise ArtifactError("Plan-3 GPU smoke requires inherited logical cuda:0.")
    if torch.cuda.device_count() < 1:
        raise ArtifactError("GPU smoke requires an available logical cuda:0.")
    device = torch.device("cuda:0")
    factory_data, tower_bundle = _fixture()
    model = GravityGatedNet(
        factory_data,
        device,
        gate_layers=[8],
        head_layers=[8],
        head_dropout=0.0,
        variant="rolling",
        tower_bundle=tower_bundle,
        representation_knockout=None,
    ).to(device).eval()
    fixed = (
        torch.arange(32, dtype=torch.float32, device=device).reshape(2, 16),
        torch.arange(48, dtype=torch.float32, device=device).reshape(2, 24)
        + 100.0,
        torch.arange(8, dtype=torch.float32, device=device).reshape(2, 4)
        + 200.0,
    )

    def representations(self, _batch):
        return tuple(value.clone() for value in fixed)

    model._tower_representations = types.MethodType(representations, model)
    state_before = {
        name: tensor.detach().clone()
        for name, tensor in model.state_dict().items()
    }
    diagnostics = {}
    with torch.no_grad():
        for tower, index in (("tower_b", 1), ("tower_c", 2)):
            model.representation_knockout = tower
            output, _, auxiliary, represented = model.forward_with_representations(
                {"prob_feats": torch.zeros((2, 4), device=device)}
            )
            if (
                output.device != device
                or output.shape != (2, 1)
                or auxiliary.device != device
                or auxiliary.shape != (2, 1)
            ):
                raise ArtifactError("Canonical knockout GPU forward is malformed.")
            if torch.count_nonzero(represented[index]).item() != 0:
                raise ArtifactError(f"{tower} representation was not zeroed.")
            for other in set(range(3)) - {index}:
                if not torch.equal(represented[other], fixed[other]):
                    raise ArtifactError(
                        f"{tower} changed an unrelated representation."
                    )
            current = model.last_representation_knockout_diagnostics
            if (
                current.get("component") != tower
                or current.get("applied_immediately_before_gate") is not True
            ):
                raise ArtifactError("Canonical pre-gate knockout audit failed.")
            diagnostics[tower] = current
    if any(
        not torch.equal(state_before[name], tensor)
        for name, tensor in model.state_dict().items()
    ):
        raise ArtifactError("GPU knockout forward mutated model parameters.")
    torch.cuda.synchronize(device)
    result = {
        "schema_version": "scientific_plan3_gpu_smoke_v1",
        "logical_device": str(device),
        "visible_device_count": torch.cuda.device_count(),
        "visible_device_name": torch.cuda.get_device_name(device),
        "conditions_exercised_sequentially": list(diagnostics),
        "zeroing_diagnostics": diagnostics,
        "parameter_state_unchanged": True,
        "outer_test_2019_2023_accessed": False,
        "full_training_launched": False,
        "test_fixture": True,
        "production_eligible": False,
        "evaluation_eligible": False,
        "process_detached": False,
    }
    del model
    torch.cuda.empty_cache()
    return result


def main(argv: Sequence[str] | None = None) -> int:
    if argv:
        raise ArtifactError("The Plan-3 GPU smoke accepts no arguments.")
    print(json.dumps(run_gpu_smoke(), sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
