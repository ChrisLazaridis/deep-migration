from __future__ import annotations

import copy
import types
from typing import Any, Mapping

import pytest
import torch
import torch.nn.functional as F

from Models.fusion_parliament import fusion_objective_targets
from Training.fusion_trainer import (
    _apply_cagrad,
    _move_value,
    calculate_multi_threshold_surge_losses,
)
from test_fusion_integration import _live_batch, _live_model, _parameters


def _legacy_tower_a_pairs(
    model: torch.nn.Module, batch_data: Mapping[str, Any],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Test-only scalar oracle for the retired row-gather implementation."""
    snapshots = batch_data["tower_a_snapshots"]
    snapshot_ids = torch.as_tensor(
        batch_data["tower_a_snapshot_index"], dtype=torch.long,
    )
    embeddings = {}
    for snapshot_id in torch.unique(snapshot_ids, sorted=True).tolist():
        snapshot = snapshots[int(snapshot_id)]
        if isinstance(snapshot, Mapping):
            x = snapshot["x"]
            edge_index = snapshot["edge_index"]
            edge_attr = snapshot["edge_attr"]
        else:
            x = snapshot.x
            edge_index = snapshot.edge_index
            edge_attr = snapshot.edge_attr
        embeddings[int(snapshot_id)] = model.tower_a(x, edge_index, edge_attr)
    source_indices = torch.as_tensor(
        batch_data["tower_a_source_index"], dtype=torch.long,
    )
    destination_indices = torch.as_tensor(
        batch_data["tower_a_destination_index"], dtype=torch.long,
    )
    za_src = torch.stack([
        embeddings[int(snapshot_id)][int(source)]
        for snapshot_id, source in zip(snapshot_ids.tolist(), source_indices.tolist())
    ])
    za_dst = torch.stack([
        embeddings[int(snapshot_id)][int(destination)]
        for snapshot_id, destination in zip(
            snapshot_ids.tolist(), destination_indices.tolist(),
        )
    ])
    return za_src, za_dst


def _legacy_tower_representations(
    model: torch.nn.Module, batch_data: Mapping[str, Any],
) -> dict[str, torch.Tensor]:
    """Return test-only scalar-gathered raw tower representations.

    Args:
        model: Live concatenation model with Tower A/B/C modules.
        batch_data: Live inputs with Tower A pair indices ``[batch_size]`` and
            tower-specific history arrays.

    Returns:
        Raw A/B/C mappings, each shaped ``[batch_size, tower_width]``.
    """
    za_src, za_dst = _legacy_tower_a_pairs(model, batch_data)
    raw_a = torch.cat([za_src, za_dst, za_dst - za_src, za_dst * za_src], dim=1)
    _, hb_src = model.tower_b(
        batch_data["be_src"], batch_data["bc_src"], batch_data["bs_src"],
    )
    _, hb_dst = model.tower_b(
        batch_data["be_dst"], batch_data["bc_dst"], batch_data["bs_dst"],
    )
    raw_b = torch.cat([hb_src, hb_dst, hb_dst - hb_src, hb_dst * hb_src], dim=1)
    _, _, h_c = model.tower_c(batch_data["c_stat"], batch_data["c_dyn"])
    return {"tower_a": raw_a, "tower_b": raw_b, "tower_c": h_c}


def _rows(
    snapshot_ids: tuple[int, ...],
    source_indices: tuple[int, ...],
    destination_indices: tuple[int, ...],
) -> dict[str, Any]:
    batch = _live_batch()
    count = len(snapshot_ids)
    reference_count = int(batch["true_log"].shape[0])
    selected = torch.arange(count, dtype=torch.long) % reference_count
    result = {
        key: (
            value.index_select(0, selected)
            if isinstance(value, torch.Tensor) and value.ndim and value.shape[0] == reference_count
            else value
        )
        for key, value in batch.items()
    }
    result.update({
        "tower_a_snapshot_index": torch.tensor(snapshot_ids, dtype=torch.long),
        "tower_a_source_index": torch.tensor(source_indices, dtype=torch.long),
        "tower_a_destination_index": torch.tensor(destination_indices, dtype=torch.long),
        "source_idx": torch.tensor(source_indices, dtype=torch.long),
        "destination_idx": torch.tensor(destination_indices, dtype=torch.long),
    })
    return result


_ROW_CASES = (
    ("one_snapshot_unique", (0, 0, 0), (0, 1, 2), (1, 2, 0)),
    ("one_snapshot_duplicate_source", (0, 0, 0, 0), (1, 1, 1, 2), (0, 1, 2, 0)),
    ("one_snapshot_duplicate_destination", (0, 0, 0, 0), (0, 1, 2, 0), (2, 2, 2, 1)),
    (
        "multi_snapshot_repeated_and_shuffled",
        (1, 0, 1, 0, 1, 0, 1, 0),
        (2, 1, 2, 0, 0, 1, 2, 0),
        (1, 2, 1, 2, 0, 2, 1, 0),
    ),
)


@pytest.mark.parametrize("_name,snapshot_ids,source_indices,destination_indices", _ROW_CASES)
def test_vectorized_tower_a_gather_matches_scalar_row_mapping(
    _name: str,
    snapshot_ids: tuple[int, ...],
    source_indices: tuple[int, ...],
    destination_indices: tuple[int, ...],
) -> None:
    """Verify Tower A pair rows match the scalar gather for each snapshot layout.

    Args:
        _name: Descriptive name for the parameterized row layout.
        snapshot_ids: Snapshot index per batch row, [batch_size].
        source_indices: Source node index per batch row, [batch_size].
        destination_indices: Destination node index per batch row, [batch_size].
    """
    model = _live_model().eval()
    batch = _rows(snapshot_ids, source_indices, destination_indices)

    with torch.no_grad():
        raw_a = model._tower_representations(batch)["tower_a"]  # [batch_size, tower_a_pair_width]
        expected_src, expected_dst = _legacy_tower_a_pairs(model, batch)

    width = int(expected_src.shape[1])
    assert torch.equal(raw_a[:, :width], expected_src)
    assert torch.equal(raw_a[:, width:2 * width], expected_dst)
    assert torch.equal(raw_a[:, 2 * width:3 * width], expected_dst - expected_src)
    assert torch.equal(raw_a[:, 3 * width:], expected_dst * expected_src)


def _task_losses(
    model: torch.nn.Module, batch: Mapping[str, Any],
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    """Build the regression, surge-threshold and auxiliary objective tensors.

    Args:
        model: Concatenation Fusion model that returns ``[batch, 1]`` heads.
        batch: Training rows including log-flow fields shaped ``[batch]``.

    Returns:
        Raw prediction ``[batch]``, auxiliary prediction ``[batch, 1]``, and
        the list of scalar CAGrad task losses.
    """
    prediction, auxiliary = model(batch)
    prediction = prediction.reshape(-1)
    true_log = torch.as_tensor(batch["true_log"], dtype=torch.float32, device=prediction.device)
    reference = torch.as_tensor(batch["reference"], dtype=torch.float32, device=prediction.device)
    previous_log = torch.as_tensor(
        batch["previous_log"], dtype=torch.float32, device=prediction.device,
    )
    target_residual = true_log - reference
    delta = torch.median(
        torch.abs(prediction.detach() - target_residual.detach()),
    ).clamp(min=1e-4)
    main_loss = F.huber_loss(prediction, target_residual, delta=float(delta.item()))
    _, pred_delta, true_delta = fusion_objective_targets(
        prediction, target_residual, true_log, reference, previous_log, variant="rolling",
    )
    tasks = [
        main_loss,
        *calculate_multi_threshold_surge_losses(pred_delta, true_delta),
        0.1 * F.mse_loss(auxiliary.reshape(-1), true_log),
    ]
    return prediction, auxiliary, tasks


def _gradient_snapshot(
    model: torch.nn.Module,
) -> dict[str, torch.Tensor | None]:
    return {
        name: None if parameter.grad is None else parameter.grad.detach().clone()
        for name, parameter in model.named_parameters()
    }


def _combined_gradients(
    model: torch.nn.Module, batch: Mapping[str, Any],
) -> tuple[torch.Tensor, dict[str, torch.Tensor | None]]:
    """Apply CAGrad to concatenation task losses and snapshot gradients.

    Args:
        model: Concatenation Fusion model.
        batch: Live training rows used to construct the objective tasks.

    Returns:
        Prediction ``[batch]`` and copied parameter gradients by state name.
    """
    model.zero_grad(set_to_none=True)
    prediction, _, tasks = _task_losses(model, batch)
    _apply_cagrad(model, tasks, alpha=0.4)
    return prediction.detach(), _gradient_snapshot(model)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for this regression")
def test_vectorized_gather_preserves_local_gradient_contract_on_cuda() -> None:
    """CUDA vectorized and scalar Tower A gather give matching model gradients."""
    device = torch.device("cuda:0")
    assert torch.cuda.current_device() == 0
    batch = _move_value(
        _rows(
            (1, 0, 1, 0, 1, 0, 1, 0),
            (2, 1, 2, 0, 0, 1, 2, 0),
            (1, 2, 1, 2, 0, 2, 1, 0),
        ),
        device,
    )
    vectorized = _live_model().to(device).train()
    legacy = _live_model().to(device).train()
    legacy.load_state_dict(copy.deepcopy(vectorized.state_dict()), strict=True)
    legacy._tower_representations = types.MethodType(
        _legacy_tower_representations, legacy,
    )
    torch.manual_seed(17)
    vector_prediction, vector_gradients = _combined_gradients(vectorized, batch)
    torch.manual_seed(17)
    legacy_prediction, legacy_gradients = _combined_gradients(legacy, batch)

    assert torch.equal(vector_prediction, legacy_prediction)
    assert set(vector_gradients) == set(legacy_gradients)
    maximum_difference = 0.0
    for name in vector_gradients:
        vector_gradient = vector_gradients[name]
        legacy_gradient = legacy_gradients[name]
        assert (vector_gradient is None) == (legacy_gradient is None)
        if vector_gradient is None:
            continue
        assert torch.isfinite(vector_gradient).all(), name
        assert torch.isfinite(legacy_gradient).all(), name
        maximum_difference = max(
            maximum_difference,
            float((vector_gradient - legacy_gradient).abs().max().item()),
        )
        torch.testing.assert_close(vector_gradient, legacy_gradient, rtol=1e-4, atol=1e-6)

    assert maximum_difference < 1e-6
    assert vector_gradients["tower_a.project_in.weight"] is not None
    assert torch.count_nonzero(vector_gradients["tower_a.project_in.weight"]) > 0
    assert torch.count_nonzero(vector_gradients["tower_b.gru_econ.weight_ih_l0"]) > 0
    assert torch.count_nonzero(vector_gradients["tower_c.gru.weight_ih_l0"]) > 0
