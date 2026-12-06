"""Run a live Fusion CUDA smoke over the full and structural knockout models."""
from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data

from Models.fusion_parliament import ConcatFusionNet
from Models.tower_a import ResidualGATEncoder
from Models.tower_b import NodeExpertNetwork
from Models.tower_c import EdgeExpertNetwork
from Scientific_Protocol.methodology_artifacts import ArtifactError
from Training.tower_initialization import TowerInitialization
from Tuning.neural_presets import FUSION_PRESET, TOWER_PRESETS

TOWERS = ("tower_a", "tower_b", "tower_c")
KNOCKOUTS = (None, "tower_b", "tower_c")
CONDITIONS = ("rolling", "rf_distill")
SMOKE_SEED = 101
SMOKE_BATCH_SIZE = 4
SMOKE_NODE_COUNT = 6


def _reference_tower_states(factory_data: dict[str, Any]) -> dict[str, dict[str, torch.Tensor]]:
    """Build deterministic reference states using the checked-in tower presets.

    Args:
        factory_data: Feature metadata; Tower A x is [nodes, node_features],
            Tower A edge_attr is [edges, edge_features], Tower B histories are
            [nodes, sequence, features], and Tower C histories are
            [nodes, nodes, sequence, features].

    Returns:
        CPU state dictionaries keyed by active tower family.
    """
    configs = TOWER_PRESETS
    tower_a_data = factory_data["Tower_A"][0]
    tower_b_data = factory_data["Tower_B"]
    tower_c_data = factory_data["Tower_C"]
    a_config = configs["tower_a"]
    b_config = configs["tower_b"]
    c_config = configs["tower_c"]

    # Keep initialization deterministic without changing the caller's RNG state.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(SMOKE_SEED)
        tower_a = ResidualGATEncoder(
            int(tower_a_data.x.shape[1]),
            int(a_config["hidden_dim"]),
            int(a_config["output_dim"]),
            num_layers=int(a_config["layers"]),
            heads=int(a_config["gat_heads"]),
            dropout=float(a_config["dropout"]),
            alpha=float(a_config["residual_alpha"]),
            edge_dim=int(tower_a_data.edge_attr.shape[1]),
            device="cpu",
        )
        tower_b = NodeExpertNetwork(
            int(tower_b_data["x_econ"].shape[2]),
            int(tower_b_data["x_conf"].shape[2]),
            int(tower_b_data["x_soc"].shape[2]),
            hidden_econ=int(b_config["economic_hidden_dim"]),
            hidden_conf=int(b_config["conflict_hidden_dim"]),
            hidden_soc=int(b_config["social_hidden_dim"]),
            dropout=float(b_config["dropout"]),
        )
        tower_c = EdgeExpertNetwork(
            int(tower_c_data["c_static"].shape[-1]),
            int(tower_c_data["c_dynamic"].shape[-1]),
            int(c_config["hidden_dim"]),
            int(c_config["sequence_length"]),
            dropout=float(c_config["dropout"]),
        )

    return {
        "tower_a": {name: value.detach().cpu().clone() for name, value in tower_a.state_dict().items()},
        "tower_b": {name: value.detach().cpu().clone() for name, value in tower_b.state_dict().items()},
        "tower_c": {name: value.detach().cpu().clone() for name, value in tower_c.state_dict().items()},
    }


def build_smoke_case(
    condition: str = "rolling",
    knockout: str | None = None,
    device: torch.device | str = "cpu",
) -> tuple[ConcatFusionNet, dict[str, Any]]:
    """Build one live-graph Fusion model and its active-tower minibatch.

    Args:
        condition: Fusion training condition, ``rolling`` or ``rf_distill``.
        knockout: Structurally excluded tower, ``tower_b``, ``tower_c``, or None.
        device: Runtime device for model weights and minibatch tensors.

    Returns:
        A model and batch. Tower A inputs include one live PyG graph with node
        features [6, 4], edge indices [2, 12], and edge attributes [12, 2].
        Active Tower B and C inputs have shapes [4, 3, 2] and [4, 5, 3],
        respectively; probability features have shape [4, 4].

    Raises:
        ArtifactError: If the requested condition or knockout is unsupported.
    """
    if condition not in CONDITIONS:
        raise ArtifactError(f"Unsupported Fusion smoke condition: {condition}.")
    if knockout not in KNOCKOUTS:
        raise ArtifactError(f"Unsupported Fusion smoke knockout: {knockout}.")
    runtime_device = torch.device(device)
    active_towers = tuple(family for family in TOWERS if family != knockout)

    # 1. Create small, varied feature arrays with the preset sequence lengths.
    rng = np.random.default_rng(SMOKE_SEED)
    node_features = rng.normal(size=(SMOKE_NODE_COUNT, 4)).astype(np.float32)  # [nodes, 4]
    edge_index = torch.tensor(
        [[0, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 0],
         [1, 2, 3, 4, 5, 0, 0, 1, 2, 3, 4, 5]],
        dtype=torch.long,
    )  # [2, 12]
    edge_features = rng.normal(size=(12, 2)).astype(np.float32)  # [edges, 2]
    snapshot = Data(
        x=torch.from_numpy(node_features),
        edge_index=edge_index,
        edge_attr=torch.from_numpy(edge_features),
    )
    b_sequence = int(TOWER_PRESETS["tower_b"]["sequence_length"])
    c_sequence = int(TOWER_PRESETS["tower_c"]["sequence_length"])
    tower_b_data = {
        name: rng.normal(size=(SMOKE_NODE_COUNT, b_sequence, 2)).astype(np.float32)
        for name in ("x_econ", "x_conf", "x_soc")
    }  # each history: [nodes, 3, 2]
    tower_c_data = {
        "c_static": rng.normal(size=(SMOKE_NODE_COUNT, SMOKE_NODE_COUNT, 4)).astype(np.float32),
        "c_dynamic": rng.normal(
            size=(SMOKE_NODE_COUNT, SMOKE_NODE_COUNT, c_sequence, 3)
        ).astype(np.float32),
    }  # static: [nodes, nodes, 4]; dynamic: [nodes, nodes, 5, 3]
    factory_data = {
        "Tower_A": [snapshot],
        "Tower_B": tower_b_data,
        "Tower_C": tower_c_data,
    }
    reference_states = _reference_tower_states(factory_data)
    selected_configs = {family: dict(TOWER_PRESETS[family]) for family in active_towers}
    tower_initialization = TowerInitialization.create(
        fold_id="gpu_smoke",
        train_cutoff_year=2018,
        seed=SMOKE_SEED,
        selected_configurations=selected_configs,
        epoch_budgets={family: 1 for family in active_towers},
        state_dicts={family: reference_states[family] for family in active_towers},
        structural_metadata={"test_fixture": True, "production_eligible": False},
        active_towers=active_towers,
    )

    # 2. Build the model with the same widths and dropout as the fixed preset.
    head_widths = [int(width) for width in FUSION_PRESET["head_geometry"].split("x")]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(SMOKE_SEED)
        model = ConcatFusionNet(
            factory_data,
            runtime_device,
            head_layers=head_widths,
            head_dropout=float(FUSION_PRESET["head_dropout"]),
            variant=condition,
            tower_initialization=tower_initialization,
            representation_knockout=knockout,
        ).to(runtime_device)

    # 3. Prepare one varied minibatch; only active B/C feature paths are present.
    sources = np.asarray([0, 1, 2, 3], dtype=np.int64)  # [batch]
    destinations = np.asarray([1, 3, 4, 5], dtype=np.int64)  # [batch]
    batch: dict[str, Any] = {
        "tower_a_snapshots": [snapshot.to(runtime_device)],
        "tower_a_snapshot_index": torch.zeros(SMOKE_BATCH_SIZE, dtype=torch.long),  # [batch]
        "tower_a_source_index": torch.as_tensor(sources, dtype=torch.long),  # [batch]
        "tower_a_destination_index": torch.as_tensor(destinations, dtype=torch.long),  # [batch]
        "prob_feats": torch.tensor(
            [[0.10, 0.0, 0.10, 0.10], [0.25, 0.0, 0.25, 0.25],
             [0.45, 0.0, 0.45, 0.45], [0.70, 0.0, 0.70, 0.70]],
            dtype=torch.float32,
            device=runtime_device,
        ),  # [batch, 4]
    }
    if "tower_b" in active_towers:
        for feature_name, short_name in (("x_econ", "be"), ("x_conf", "bc"), ("x_soc", "bs")):
            histories = tower_b_data[feature_name]
            batch[f"{short_name}_src"] = torch.as_tensor(
                histories[sources], dtype=torch.float32, device=runtime_device,
            )  # [batch, 3, 2]
            batch[f"{short_name}_dst"] = torch.as_tensor(
                histories[destinations], dtype=torch.float32, device=runtime_device,
            )  # [batch, 3, 2]
    if "tower_c" in active_towers:
        batch["c_stat"] = torch.as_tensor(
            tower_c_data["c_static"][sources, destinations],
            dtype=torch.float32,
            device=runtime_device,
        )  # [batch, 4]
        batch["c_dyn"] = torch.as_tensor(
            tower_c_data["c_dynamic"][sources, destinations],
            dtype=torch.float32,
            device=runtime_device,
        )  # [batch, 5, 3]
    return model, batch


def count_trainable_parameters(model: torch.nn.Module) -> int:
    """Count scalar trainable parameters in one constructed Fusion model.

    Args:
        model: A constructed Fusion model.

    Returns:
        The number of trainable scalar weights and biases.
    """
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def fusion_parameter_counts(device: torch.device | str = "cpu") -> dict[str, int]:
    """Return preset-sized concatenation-model parameter counts for each topology.

    Args:
        device: Device on which to instantiate each model; defaults to CPU.

    Returns:
        Trainable parameter counts keyed by ``full``, ``without_tower_b`` and
        ``without_tower_c``.
    """
    results: dict[str, int] = {}
    for knockout in KNOCKOUTS:
        model, _ = build_smoke_case("rolling", knockout, device)
        key = "full" if knockout is None else f"without_{knockout}"
        results[key] = count_trainable_parameters(model)
        del model
    if results["full"] != 179272 or results["full"] >= 180579:
        raise ArtifactError(
            "The fixed full concatenation preset must have 179272 trainable parameters, "
            "below the measured gated preset count of 180579."
        )
    return results


def _verify_topology(
    model: ConcatFusionNet,
    knockout: str | None,
    active_towers: tuple[str, ...],
) -> dict[str, int]:
    """Assert structural module, state-key, and concatenation-width contracts.

    Args:
        model: A constructed model to inspect.
        knockout: Tower removed from this model, or None for the full model.
        active_towers: Ordered tower inventory expected in representations.

    Returns:
        Expected active representation widths keyed by tower family.

    Raises:
        ArtifactError: If an ablated module/state or width remains present or a
            removed gate/residual parameter is found.
    """
    for family in TOWERS:
        should_exist = family in active_towers
        if hasattr(model, family) != should_exist:
            raise ArtifactError(f"{family} module presence disagrees with active tower inventory.")
        norm_name = f"fusion_norm_{family[-1]}"
        if hasattr(model, norm_name) != should_exist:
            raise ArtifactError(f"{norm_name} presence disagrees with active tower inventory.")
    state_names = tuple(model.state_dict())
    for family in TOWERS:
        if family not in active_towers and any(name.startswith(f"{family}.") for name in state_names):
            raise ArtifactError(f"Disabled tower {family} still has state keys.")
        if family not in active_towers and any(
            name.startswith(f"fusion_norm_{family[-1]}.") for name in state_names
        ):
            raise ArtifactError(f"Disabled tower {family} normalization still has state keys.")
    if any(hasattr(model, attribute) for attribute in (
        "gate", "tower_a_projection", "beta_logit", "beta_max",
    )):
        raise ArtifactError("Concatenation Fusion retained a removed gate or residual parameter.")
    if any(
        any(token in name for token in ("gate", "beta_logit", "tower_a_projection"))
        for name in model.state_dict()
    ):
        raise ArtifactError("Concatenation Fusion state contains removed gate or residual keys.")
    if knockout is not None and model.representation_knockout_contract().get("removed_from_model") is not True:
        raise ArtifactError("Structural knockout contract did not mark the tower as removed.")

    widths = {
        "tower_a": int(TOWER_PRESETS["tower_a"]["output_dim"]) * 4,
        "tower_b": sum(int(TOWER_PRESETS["tower_b"][key]) for key in (
            "economic_hidden_dim", "conflict_hidden_dim", "social_hidden_dim",
        )) * 4,
        "tower_c": int(TOWER_PRESETS["tower_c"]["hidden_dim"]),
    }
    active_widths = {family: widths[family] for family in active_towers}
    expected_head_input = sum(active_widths.values()) + 4
    if model.tower_dims != active_widths or model.total_raw != sum(active_widths.values()):
        raise ArtifactError("Fusion representation widths do not match the active towers.")
    if model.head_input_dim != expected_head_input or model.head[0].in_features != expected_head_input:
        raise ArtifactError("Primary head input width does not match active representations and references.")
    if model.auxiliary_head[0].in_features != expected_head_input:
        raise ArtifactError("Auxiliary head input width does not match active representations and references.")
    return active_widths


def _exercise_case(
    condition: str,
    knockout: str | None,
    device: torch.device,
) -> dict[str, Any]:
    """Run live forward, backward, and two optimizer updates for one topology.

    Args:
        condition: Fusion condition to exercise.
        knockout: Structurally absent Tower B/C family, or None.
        device: CPU verification device or the single managed CUDA device.

    Returns:
        JSON-safe output, gradient, and optimizer verification details.

    Raises:
        ArtifactError: If outputs, gradients, or parameter updates are invalid.
    """
    model, batch = build_smoke_case(condition, knockout, device)
    active_towers = tuple(family for family in TOWERS if family != knockout)
    active_widths = _verify_topology(model, knockout, active_towers)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=float(FUSION_PRESET["fusion_lr"]))
    initial_tower_parameters = {
        family: {
            name: parameter.detach().clone()
            for name, parameter in getattr(model, family).named_parameters()
        }
        for family in active_towers
    }
    batch_size = int(batch["prob_feats"].shape[0])
    target_log = torch.tensor(
        [[0.35], [0.75], [1.05], [1.45]], dtype=torch.float32, device=device,
    )  # [batch, 1]
    reference_log = batch["prob_feats"][:, :1]  # [batch, 1]
    auxiliary_coefficient = float(FUSION_PRESET["auxiliary_absolute_log_coefficient"])
    kd_coefficient = float(FUSION_PRESET["kd_coefficient"])
    final_outputs: tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]] | None = None

    # A first step learns the initially zero residual scale; the second verifies
    # gradients reach every active tower through plain concatenation.
    model.eval()
    with torch.no_grad():
        check_raw, check_auxiliary, check_representations = model.forward_with_representations(batch)
        joined = torch.cat(
            [check_representations[family] for family in active_towers]
            + [batch["prob_feats"]],
            dim=1,
        )  # [batch, active representation width + 4 reference features]
        torch.testing.assert_close(check_raw, model.head(joined))
        torch.testing.assert_close(check_auxiliary, model.auxiliary_head(joined))
    model.train()
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        raw_shock, auxiliary, representations = model.forward_with_representations(batch)
        if not isinstance(representations, dict) or set(representations) != set(active_towers):
            raise ArtifactError("Forward returned a representation for an inactive tower or omitted an active one.")
        if raw_shock.shape != (batch_size, 1) or auxiliary.shape != (batch_size, 1):
            raise ArtifactError("Fusion prediction head output shape is invalid.")
        for family, value in representations.items():
            if value.shape != (batch_size, active_widths[family]):
                raise ArtifactError(f"{family} representation has an unexpected width or batch shape.")
        if torch.isfinite(raw_shock).logical_not().any() or torch.isfinite(auxiliary).logical_not().any():
            raise ArtifactError("Fusion predictions contain non-finite values.")
        if any(torch.isfinite(value).logical_not().any() for value in representations.values()):
            raise ArtifactError("Fusion representations contain non-finite values.")
        shock_loss = F.smooth_l1_loss(raw_shock, target_log - reference_log)
        auxiliary_loss = F.mse_loss(auxiliary, target_log)
        loss = shock_loss + auxiliary_coefficient * auxiliary_loss
        if condition == "rf_distill":
            teacher_log = target_log + torch.tensor(
                [[0.05], [-0.03], [0.04], [-0.02]], dtype=torch.float32, device=device,
            )  # [batch, 1], bounded synthetic teacher signal for the smoke
            loss = loss + kd_coefficient * F.mse_loss(auxiliary, teacher_log)
        if not torch.isfinite(loss):
            raise ArtifactError("Fusion smoke loss is non-finite.")
        loss.backward()
        if step == 1:
            for family in active_towers:
                gradients = [parameter.grad for parameter in getattr(model, family).parameters()]
                finite_gradients = [gradient for gradient in gradients if gradient is not None]
                if not finite_gradients or any(not torch.isfinite(gradient).all() for gradient in finite_gradients):
                    raise ArtifactError(f"{family} has missing or non-finite gradients.")
                if not any(torch.count_nonzero(gradient).item() for gradient in finite_gradients):
                    raise ArtifactError(f"{family} received no useful gradient.")
            for parameter in model.parameters():
                if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                    raise ArtifactError("Fusion contains a non-finite parameter gradient.")
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
        optimizer.step()
        final_outputs = (
            raw_shock.detach(), auxiliary.detach(),
            {key: value.detach() for key, value in representations.items()},
        )

    torch_device = next(model.parameters()).device
    if torch_device != device:
        raise ArtifactError(f"Model parameters landed on {torch_device}, expected {device}.")
    updated_towers: list[str] = []
    for family in active_towers:
        changed = any(
            not torch.equal(initial_tower_parameters[family][name], parameter.detach())
            for name, parameter in getattr(model, family).named_parameters()
        )
        if not changed:
            raise ArtifactError(f"Optimizer did not update active {family} parameters.")
        updated_towers.append(family)
    if final_outputs is None:
        raise ArtifactError("Fusion smoke completed no optimizer steps.")
    result = {
        "condition": condition,
        "knockout": knockout,
        "active_towers": list(active_towers),
        "active_representation_widths": active_widths,
        "head_input_width": int(model.head[0].in_features),
        "fusion_method": "plain_concatenation",
        "prediction_shape": list(final_outputs[0].shape),
        "auxiliary_shape": list(final_outputs[1].shape),
        "trainable_parameters": count_trainable_parameters(model),
        "tower_parameter_updates": updated_towers,
        "loss_finite": True,
        "gradients_finite_and_nonzero": True,
        "inactive_modules_and_state_absent": True,
    }
    del model, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def run_cpu_smoke() -> dict[str, Any]:
    """Run the same six live topology/condition checks on CPU for local testing.

    Returns:
        A JSON-safe summary of full, Tower B knockout, and Tower C knockout
        forward/backward/update checks under both Fusion conditions.
    """
    device = torch.device("cpu")
    cases = [
        _exercise_case(condition, knockout, device)
        for condition in CONDITIONS
        for knockout in KNOCKOUTS
    ]
    return {
        "device": str(device),
        "architecture": "plain_concatenation",
        "cases": cases,
        "parameter_counts": fusion_parameter_counts(device),
        "test_fixture": True,
        "production_eligible": False,
        "evaluation_eligible": False,
    }


def run_gpu_smoke() -> dict[str, Any]:
    """Run live Fusion forward/backward/update checks on logical cuda:0.

    Returns:
        Device details and results for all six condition/topology combinations.

    Raises:
        ArtifactError: If CUDA is unavailable, the managed one-GPU contract is
            not satisfied, or any model operation fails its direct assertions.
    """
    if not torch.cuda.is_available():
        raise ArtifactError("Plan-3 GPU smoke requires an available CUDA runtime.")
    visible_count = int(torch.cuda.device_count())
    if visible_count != 1:
        raise ArtifactError(f"Plan-3 GPU smoke requires exactly one visible CUDA device; found {visible_count}.")
    device = torch.device("cuda:0")
    cases = [
        _exercise_case(condition, knockout, device)
        for condition in CONDITIONS
        for knockout in KNOCKOUTS
    ]
    torch.cuda.synchronize(device)
    return {
        "schema_version": "scientific_plan3_live_gpu_smoke_v3",
        "architecture": "plain_concatenation",
        "logical_device": str(device),
        "visible_device_count": visible_count,
        "visible_device_name": torch.cuda.get_device_name(device),
        "current_device_index": int(torch.cuda.current_device()),
        "conditions_exercised": list(CONDITIONS),
        "structural_topologies_exercised": ["full", "without_tower_b", "without_tower_c"],
        "cases": cases,
        "outer_test_2019_2023_accessed": False,
        "full_training_launched": False,
        "test_fixture": True,
        "production_eligible": False,
        "evaluation_eligible": False,
        "process_detached": False,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Run the strict CUDA-only smoke CLI and print its JSON result.

    Args:
        argv: Optional command-line argument sequence; arguments are rejected.

    Returns:
        Zero after the GPU smoke succeeds.

    Raises:
        ArtifactError: If arguments are supplied or the GPU smoke fails.
    """
    if argv:
        raise ArtifactError("The Plan-3 GPU smoke accepts no arguments.")
    print(json.dumps(run_gpu_smoke(), sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
