"""Authoritative real-model Tower A/B/C fixed-budget training."""
from __future__ import annotations

import os
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

import numpy as np
import torch
import torch.nn.functional as F

from Scientific_Protocol.artifacts import ArtifactError, sha256_json
from Scientific_Protocol.constants import FINAL_REPORTING_SEEDS, MODEL_INTERFACE_VERSION
from Scientific_Protocol.final_config import FinalSelectedConfiguration
from Scientific_Protocol.final_features import FinalFeatureBundle
from Scientific_Protocol.final_paths import FINAL_CUTOFF_YEAR
from Scientific_Protocol.model_io import publish_model_manifest, write_model
from Scientific_Protocol.training_logs import publish_training_logs
from Models.tower_a import ResidualGATEncoder, VICRegLoss, VICRegProjector
from Models.tower_b import NodeExpertNetwork
from Models.tower_c import EdgeExpertNetwork
from Tuning.stability import assert_finite_module_state
from Training.deterministic_runtime import seed_torch_runtime


FixtureTowerModelFactory = Callable[[Mapping[str, Any], torch.device], torch.nn.Module]
FixtureLossFunction = Callable[[torch.nn.Module, Any], torch.Tensor | float]


@dataclass(frozen=True)
class FixedTrainingResult:
    family: str
    seed: int
    epoch_count: int
    state: Mapping[str, Any]
    history: tuple[Mapping[str, Any], ...]
    checkpoint_sha256: str
    manifest: Mapping[str, Any]


def set_final_seed(
    seed: int, *, device: str | torch.device | None = None,
    deterministic: bool = True,
) -> None:
    if int(seed) not in FINAL_REPORTING_SEEDS:
        raise ArtifactError("Final trainer received a non-final seed.")
    require_cuda_workspace = (
        None if device is None else torch.device(device).type == "cuda"
    )
    seed_torch_runtime(
        int(seed), deterministic=deterministic,
        require_cuda_workspace=require_cuda_workspace,
    )


def final_randomness_record(seed: int, device: torch.device) -> dict[str, Any]:
    return {
        "python_seed": int(seed),
        "numpy_seed": int(seed),
        "torch_cpu_seed": int(seed),
        "torch_cuda_seed": int(seed) if device.type == "cuda" else None,
        "deterministic_algorithms": bool(
            torch.are_deterministic_algorithms_enabled()
        ),
        "cudnn_deterministic": bool(
            getattr(torch.backends.cudnn, "deterministic", False)
        ),
        "cudnn_benchmark": bool(
            getattr(torch.backends.cudnn, "benchmark", False)
        ),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "logical_device": str(device),
        "cuda_device_count": int(torch.cuda.device_count()),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "torch_version": torch.__version__,
        "cuda_runtime_version": torch.version.cuda,
    }


def fixed_budget_loop_fixture_only(
    model: torch.nn.Module,
    *,
    epochs: int,
    batches: Iterable[Any] | Callable[[int], Iterable[Any]],
    loss_fn: FixtureLossFunction,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scheduler: Any = None,
) -> tuple[tuple[Mapping[str, Any], ...], dict[str, Any]]:
    """Run exactly ``epochs`` training epochs; no held-out loader exists."""
    if int(epochs) < 1:
        raise ArtifactError("Final fixed epoch budget must be positive.")
    history: list[Mapping[str, Any]] = []
    for epoch in range(1, int(epochs) + 1):
        model.train()
        losses: list[float] = []
        current_batches = batches(epoch) if callable(batches) else batches
        count = 0
        for batch in current_batches:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model, batch)
            if not torch.is_tensor(loss):
                loss = torch.as_tensor(float(loss), dtype=torch.float32, device=device)
            if loss.ndim != 0 or not torch.isfinite(loss):
                raise ArtifactError("Final training loss is non-finite or non-scalar.")
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
            count += 1
        if count == 0:
            raise ArtifactError("Final trainer received no training batches.")
        if scheduler is not None:
            scheduler.step()
        history.append({"epoch": epoch, "training_loss": float(np.mean(losses)), "batch_count": count})
    return tuple(history), {"exact_epoch_count": int(epochs), "last_training_loss": history[-1]["training_loss"]}


def _drop_edges(
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor,
    probability: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    keep = torch.rand(edge_index.shape[1], device=edge_index.device) >= probability
    if not bool(keep.any()):
        keep[torch.randint(edge_index.shape[1], (1,), device=edge_index.device)] = True
    return edge_index[:, keep], edge_attr[keep]


def _covariance_penalty(embedding: torch.Tensor) -> torch.Tensor:
    if embedding.shape[0] < 2:
        return torch.zeros((), device=embedding.device)
    centered = embedding - embedding.mean(dim=0)
    covariance = centered.T @ centered / (embedding.shape[0] - 1)
    n = covariance.shape[0]
    off = covariance.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()
    return off.square().sum() / max(1, n)


def _tower_manifest(
    *,
    family: str,
    seed: int,
    selected: FinalSelectedConfiguration,
    epoch_budget: int,
    checkpoint_hash: str,
    provenance: Mapping[str, Any],
    diagnostics: Mapping[str, Any],
    device: torch.device,
    training_sample_count: int,
) -> dict[str, Any]:
    return {
        "schema_version": "scientific_final_model_manifest_v1",
        "artifact_version": "scientific_final_v1",
        "family": family,
        "condition": None,
        "seed": int(seed),
        "model_interface_version": MODEL_INTERFACE_VERSION,
        "selected_config_hash": selected.selected_parameters_hash,
        "selected_parameters_hash": selected.selected_parameters_hash,
        "selected_record_hash": selected.selected_record_hash,
        "selected_artifact_path": selected.selected_artifact_path,
        "selected_artifact_hash": selected.selected_artifact_hash,
        "final_budget_derivation_hash": selected.final_budget_derivation_hash,
        "final_epoch_budget": int(epoch_budget),
        "exact_epoch_count": int(epoch_budget),
        "training_year_range": [1995, FINAL_CUTOFF_YEAR],
        "training_only": True,
        "validation_used": False,
        "test_accessed": False,
        "no_validation_assertion": True,
        "no_test_assertion": True,
        "device": str(device),
        "scope_eligible_row_count": int(
            provenance.get(
                "scope_eligible_row_count",
                provenance.get("training_row_count", 0),
            )
        ),
        "training_sample_count": int(training_sample_count),
        "source_hashes": dict(provenance.get("source_hashes", {})),
        "data_hashes": dict(provenance.get("data_hashes", {})),
        "node_order_hash": provenance.get("node_order_hash"),
        "preprocessor_hash": provenance.get("preprocessor_hash"),
        "mask_hash": provenance.get("mask_hash"),
        "feature_contract": dict(provenance.get("feature_contract", {})),
        "randomness": final_randomness_record(seed, device),
        "training_diagnostics": dict(diagnostics),
        "checkpoint_sha256": checkpoint_hash,
    }


def train_final_tower_a(
    *,
    seed: int,
    selected: FinalSelectedConfiguration,
    features: FinalFeatureBundle,
    epoch_budget: int,
    checkpoint_path: Path | str,
    manifest_path: Path | str,
    provenance: Mapping[str, Any],
    device: str | torch.device,
) -> FixedTrainingResult:
    if selected.family != "tower_a" or epoch_budget < 1:
        raise ArtifactError("Tower A requires its typed selection and positive budget.")
    torch_device = torch.device(device)
    set_final_seed(seed, device=torch_device)
    params = selected.parameters
    snapshots = features.tower_a_snapshots
    encoder = ResidualGATEncoder(
        int(snapshots[0].x.shape[1]), int(params["hidden_dim"]),
        int(params["output_dim"]), num_layers=int(params["layers"]),
        heads=int(params["gat_heads"]), dropout=float(params["dropout"]),
        alpha=float(params["residual_alpha"]),
        edge_dim=int(snapshots[0].edge_attr.shape[1]), device=torch_device,
    ).to(torch_device)
    projector = VICRegProjector(
        int(params["output_dim"]), expand_dim=int(params["projector_dim"]),
        device=torch_device,
    ).to(torch_device)
    criterion = VICRegLoss(
        sim_coeff=float(params["vicreg_similarity"]),
        std_coeff=float(params["vicreg_variance"]),
        cov_coeff=float(params["vicreg_covariance"]), device=torch_device,
    )
    optimizer = torch.optim.Adam(
        [*encoder.parameters(), *projector.parameters()],
        lr=float(params["lr"]), weight_decay=float(params["weight_decay"]),
    )
    gradient_clip_norm = float(params["gradient_clip_norm"])
    history: list[Mapping[str, Any]] = []
    for epoch in range(1, int(epoch_budget) + 1):
        encoder.train()
        projector.train()
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for first, second in zip(snapshots[:-1], snapshots[1:]):
            x1 = first.x.to(torch_device)
            x2 = second.x.to(torch_device)
            x1 = x1 + float(params["augmentation_noise"]) * torch.randn_like(x1)
            x2 = x2 + float(params["augmentation_noise"]) * torch.randn_like(x2)
            e1, a1 = _drop_edges(
                first.edge_index.to(torch_device), first.edge_attr.to(torch_device),
                float(params["edge_dropout"]),
            )
            e2, a2 = _drop_edges(
                second.edge_index.to(torch_device), second.edge_attr.to(torch_device),
                float(params["edge_dropout"]),
            )
            losses.append(criterion(projector(encoder(x1, e1, a1)), projector(encoder(x2, e2, a2)))["loss"])
        loss = torch.stack(losses).mean()
        if not torch.isfinite(loss):
            raise ArtifactError("Tower A produced a non-finite training loss.")
        loss.backward()
        try:
            preclip_norm = torch.nn.utils.clip_grad_norm_(
                [*encoder.parameters(), *projector.parameters()], gradient_clip_norm,
                error_if_nonfinite=True,
            )
        except RuntimeError as exc:
            raise ArtifactError("Tower A produced a non-finite gradient.") from exc
        optimizer.step()
        assert_finite_module_state(encoder, label="final_tower_a_encoder")
        assert_finite_module_state(projector, label="final_tower_a_projector")
        assert_finite_module_state(optimizer, label="final_tower_a_optimizer")
        history.append({
            "epoch": epoch, "phase": "fixed_budget",
            "training_vicreg_loss": float(loss.detach().cpu()),
            "batch_count": len(losses), "finite_assertions_passed": True,
            "preclip_gradient_norm": float(preclip_norm.detach().cpu()),
            "gradient_clip_norm": gradient_clip_norm,
            "optimizer_group_lrs": {
                "default": float(optimizer.param_groups[0]["lr"])
            },
        })
    checkpoint = Path(checkpoint_path)
    checkpoint_hash = write_model(checkpoint, encoder)
    projector_path = checkpoint.with_name("projector.pt")
    projector_hash = write_model(projector_path, projector)
    snapshot_count = len(snapshots)
    snapshot_pair_count = snapshot_count - 1
    scope_count = int(provenance.get(
        "scope_eligible_row_count", provenance.get("training_row_count", 0),
    ))
    log_refs = publish_training_logs(
        manifest_path=manifest_path, family="tower_a", condition=None, seed=seed,
        history=history, exact_budget=int(epoch_budget),
        actual_epoch_count=int(epoch_budget),
        scope_eligible_row_count=scope_count,
        training_sample_count=snapshot_pair_count,
        selected_parameter_hash=selected.selected_parameters_hash,
        checkpoint_sha256=checkpoint_hash,
    )
    diagnostics = {
        "canonical_encoder_class": "Models.tower_a.ResidualGATEncoder",
        "canonical_projector_class": "Models.tower_a.VICRegProjector",
        "canonical_loss_class": "Models.tower_a.VICRegLoss",
        "snapshot_count": snapshot_count,
        "snapshot_pair_count": snapshot_pair_count,
        "vicreg_sample_unit": "consecutive_snapshot_pair",
        "snapshot_pairs_processed_per_epoch": snapshot_pair_count,
    }
    payload = _tower_manifest(
        family="tower_a", seed=seed, selected=selected, epoch_budget=epoch_budget,
        checkpoint_hash=checkpoint_hash, provenance=provenance,
        diagnostics=diagnostics, device=torch_device,
        training_sample_count=snapshot_pair_count,
    )
    payload.update({
        "projector_path": projector_path.name,
        "projector_sha256": projector_hash,
        "projector_schema": "scientific_final_tower_a_projector_v1",
        "projector_input_dim": int(params["output_dim"]),
        "projector_dimension": int(params["projector_dim"]),
        "projector_selected_config_hash": selected.selected_parameters_hash,
        "projector_seed": int(seed),
    })
    payload.update(log_refs)
    published = publish_model_manifest(
        model_path=checkpoint, manifest_path=manifest_path, manifest=payload,
    )
    return FixedTrainingResult(
        "tower_a", seed, epoch_budget, encoder.state_dict(), tuple(history),
        checkpoint_hash, published,
    )


def train_final_tower_b(
    *,
    seed: int,
    selected: FinalSelectedConfiguration,
    features: FinalFeatureBundle,
    epoch_budget: int,
    checkpoint_path: Path | str,
    manifest_path: Path | str,
    provenance: Mapping[str, Any],
    device: str | torch.device,
) -> FixedTrainingResult:
    if selected.family != "tower_b" or epoch_budget < 1:
        raise ArtifactError("Tower B requires its typed selection and positive budget.")
    torch_device = torch.device(device)
    set_final_seed(seed, device=torch_device)
    params = selected.parameters
    branches = tuple(
        torch.as_tensor(features.tower_b[key], dtype=torch.float32, device=torch_device)
        for key in ("x_econ", "x_conf", "x_soc")
    )
    sequence_length = int(params["sequence_length"])
    sequences = tuple(torch.cat([
        branch[:, target - sequence_length:target]
        for target in range(sequence_length, len(features.years))
    ]) for branch in branches)
    targets = tuple(torch.cat([
        branch[:, target] for target in range(sequence_length, len(features.years))
    ]) for branch in branches)
    model = NodeExpertNetwork(
        int(branches[0].shape[-1]), int(branches[1].shape[-1]),
        int(branches[2].shape[-1]),
        hidden_econ=int(params["economic_hidden_dim"]),
        hidden_conf=int(params["conflict_hidden_dim"]),
        hidden_soc=int(params["social_hidden_dim"]),
        dropout=float(params["dropout"]),
    ).to(torch_device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=float(params["lr"]),
        weight_decay=float(params["weight_decay"]),
    )
    gradient_clip_norm = float(params["gradient_clip_norm"])
    batch_size = int(params["batch_size"])
    sample_count = int(sequences[0].shape[0])
    branch_sample_counts = {
        name: int(value.shape[0])
        for name, value in zip(("economic", "conflict", "social"), sequences)
    }
    target_time_count = len(features.years) - sequence_length
    node_count = int(branches[0].shape[0])
    scope_count = int(provenance.get(
        "scope_eligible_row_count", provenance.get("training_row_count", 0),
    ))
    history: list[Mapping[str, Any]] = []
    for epoch in range(1, int(epoch_budget) + 1):
        model.train()
        order = torch.randperm(sample_count, device=torch_device)
        batch_losses = []
        preclip_norms = []
        for start in range(0, sample_count, batch_size):
            selected_rows = order[start:start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            predictions, _ = model(*(branch[selected_rows] for branch in sequences))
            loss = sum(
                F.mse_loss(prediction, target[selected_rows])
                for prediction, target in zip(predictions, targets)
            )
            if not torch.isfinite(loss):
                raise ArtifactError("Tower B produced a non-finite training loss.")
            loss.backward()
            try:
                preclip_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), gradient_clip_norm, error_if_nonfinite=True,
                )
            except RuntimeError as exc:
                raise ArtifactError("Tower B produced a non-finite gradient.") from exc
            optimizer.step()
            assert_finite_module_state(model, label="final_tower_b_model")
            assert_finite_module_state(optimizer, label="final_tower_b_optimizer")
            batch_losses.append(float(loss.detach().cpu()))
            preclip_norms.append(float(preclip_norm.detach().cpu()))
        history.append({
            "epoch": epoch, "phase": "fixed_budget",
            "training_next_step_loss": float(np.mean(batch_losses)),
            "batch_count": len(batch_losses), "finite_assertions_passed": True,
            "preclip_gradient_norm": float(np.mean(preclip_norms)),
            "gradient_clip_norm": gradient_clip_norm,
            "optimizer_group_lrs": {
                "default": float(optimizer.param_groups[0]["lr"])
            },
        })
    checkpoint = Path(checkpoint_path)
    checkpoint_hash = write_model(checkpoint, model)
    log_refs = publish_training_logs(
        manifest_path=manifest_path, family="tower_b", condition=None, seed=seed,
        history=history, exact_budget=int(epoch_budget),
        actual_epoch_count=int(epoch_budget),
        scope_eligible_row_count=scope_count,
        training_sample_count=sample_count,
        selected_parameter_hash=selected.selected_parameters_hash,
        checkpoint_sha256=checkpoint_hash,
    )
    payload = _tower_manifest(
        family="tower_b", seed=seed, selected=selected, epoch_budget=epoch_budget,
        checkpoint_hash=checkpoint_hash, provenance=provenance,
        diagnostics={
            "canonical_model_class": "Models.tower_b.NodeExpertNetwork",
            "objectives": [
                "economic_next_step_mse", "conflict_next_step_mse",
                "social_next_step_mse",
            ],
            "sequence_sample_count": sample_count,
            "selected_sequence_length": sequence_length,
            "node_count": node_count,
            "target_time_count": target_time_count,
            "concatenated_sequence_sample_count": sample_count,
            "branch_sample_counts": branch_sample_counts,
            "batch_size": batch_size,
        },
        device=torch_device, training_sample_count=sample_count,
    )
    payload.update(log_refs)
    published = publish_model_manifest(
        model_path=checkpoint, manifest_path=manifest_path, manifest=payload,
    )
    return FixedTrainingResult(
        "tower_b", seed, epoch_budget, model.state_dict(), tuple(history),
        checkpoint_hash, published,
    )


def train_final_tower_c(
    *,
    seed: int,
    selected: FinalSelectedConfiguration,
    features: FinalFeatureBundle,
    scope: Any,
    epoch_budget: int,
    checkpoint_path: Path | str,
    manifest_path: Path | str,
    provenance: Mapping[str, Any],
    device: str | torch.device,
) -> FixedTrainingResult:
    if selected.family != "tower_c" or epoch_budget < 1:
        raise ArtifactError("Tower C requires its typed selection and positive budget.")
    torch_device = torch.device(device)
    set_final_seed(seed, device=torch_device)
    params = selected.parameters
    sequence_length = int(params["sequence_length"])
    static_blocks: list[np.ndarray] = []
    dynamic_blocks: list[np.ndarray] = []
    target_blocks: list[np.ndarray] = []
    previous_blocks: list[np.ndarray] = []
    for target in range(sequence_length, len(features.years)):
        eligible = (
            scope.training_edge_mask
            & scope.observed_mask[target]
            & scope.observed_mask[target - sequence_length:target].all(axis=0)
            & np.isfinite(scope.raw_targets[target])
            & np.isfinite(scope.raw_targets[target - sequence_length:target]).all(axis=0)
        )
        rows, cols = np.where(eligible)
        if not len(rows):
            continue
        static_blocks.append(features.tower_c_static[rows, cols])
        dynamic_blocks.append(
            features.tower_c_dynamic[
                rows, cols, target - sequence_length:target, :
            ]
        )
        target_blocks.append(np.log1p(scope.raw_targets[target, rows, cols]))
        previous_blocks.append(np.log1p(scope.raw_targets[target - 1, rows, cols]))
    if not static_blocks:
        raise ArtifactError("Tower C has no complete-history training samples.")
    static = torch.as_tensor(
        np.concatenate(static_blocks), dtype=torch.float32, device=torch_device,
    )
    dynamic = torch.as_tensor(
        np.concatenate(dynamic_blocks), dtype=torch.float32, device=torch_device,
    )
    target = torch.as_tensor(
        np.concatenate(target_blocks), dtype=torch.float32, device=torch_device,
    )
    previous = torch.as_tensor(
        np.concatenate(previous_blocks), dtype=torch.float32, device=torch_device,
    )
    model = EdgeExpertNetwork(
        int(static.shape[-1]), int(dynamic.shape[-1]), int(params["hidden_dim"]),
        sequence_length, dropout=float(params["dropout"]),
    ).to(torch_device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=float(params["lr"]),
        weight_decay=float(params["weight_decay"]),
    )
    sample_count = len(static)
    batch_size = int(params["batch_size"])
    batch_count = int(np.ceil(sample_count / batch_size))
    scope_count = int(provenance.get(
        "scope_eligible_row_count", provenance.get("training_row_count", 0),
    ))
    history: list[Mapping[str, Any]] = []
    for epoch in range(1, int(epoch_budget) + 1):
        model.train()
        order = torch.randperm(sample_count, device=torch_device)
        losses = []
        for start in range(0, sample_count, batch_size):
            rows = order[start:start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            prediction, reconstruction, embedding = model(static[rows], dynamic[rows])
            prediction = prediction.reshape(-1)
            shock_weights = 1.0 + float(params["shock_weight"]) * torch.abs(
                target[rows] - previous[rows]
            )
            prediction_loss = (
                F.huber_loss(prediction, target[rows], reduction="none")
                * shock_weights
            ).mean()
            reconstruction_loss = F.mse_loss(reconstruction, dynamic[rows])
            std = torch.sqrt(embedding.var(dim=0, unbiased=False) + 1e-4)
            variance_loss = torch.relu(1.0 - std).mean()
            covariance_loss = _covariance_penalty(embedding)
            loss = (
                prediction_loss
                + float(params["reconstruction_weight"]) * reconstruction_loss
                + float(params["variance_weight"]) * variance_loss
                + float(params["covariance_weight"]) * covariance_loss
            )
            if not torch.isfinite(loss):
                raise ArtifactError("Tower C produced a non-finite training loss.")
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        history.append({
            "epoch": epoch, "phase": "fixed_budget",
            "training_composite_loss": float(np.mean(losses)),
            "batch_count": len(losses), "finite_assertions_passed": True,
            "optimizer_group_lrs": {
                "default": float(optimizer.param_groups[0]["lr"])
            },
        })
    checkpoint = Path(checkpoint_path)
    checkpoint_hash = write_model(checkpoint, model)
    log_refs = publish_training_logs(
        manifest_path=manifest_path, family="tower_c", condition=None, seed=seed,
        history=history, exact_budget=int(epoch_budget),
        actual_epoch_count=int(epoch_budget),
        scope_eligible_row_count=scope_count,
        training_sample_count=sample_count,
        selected_parameter_hash=selected.selected_parameters_hash,
        checkpoint_sha256=checkpoint_hash,
    )
    payload = _tower_manifest(
        family="tower_c", seed=seed, selected=selected, epoch_budget=epoch_budget,
        checkpoint_hash=checkpoint_hash, provenance=provenance,
        diagnostics={
            "canonical_model_class": "Models.tower_c.EdgeExpertNetwork",
            "prediction_objective": "shock_weighted_huber_unstandardized_log_flow",
            "regularizers": ["reconstruction", "variance", "covariance"],
            "complete_history_required": True,
            "sequence_sample_count": sample_count,
            "selected_sequence_length": sequence_length,
            "complete_history_eligible_corridor_year_count": sample_count,
            "constructed_sample_count": sample_count,
            "batch_count_per_epoch": batch_count,
            "batch_size": batch_size,
        },
        device=torch_device, training_sample_count=sample_count,
    )
    payload.update(log_refs)
    published = publish_model_manifest(
        model_path=checkpoint, manifest_path=manifest_path, manifest=payload,
    )
    return FixedTrainingResult(
        "tower_c", seed, epoch_budget, model.state_dict(), tuple(history),
        checkpoint_hash, published,
    )


def train_final_tower_fixture_only(
    *,
    family: str,
    seed: int,
    selected_config: Mapping[str, Any],
    final_epoch_budget: int,
    model_factory: FixtureTowerModelFactory,
    batches: Iterable[Any] | Callable[[int], Iterable[Any]],
    loss_fn: FixtureLossFunction,
    checkpoint_path: Path | str,
    manifest_path: Path | str,
    provenance: Mapping[str, Any],
    device: str | torch.device = "cpu",
    optimizer_factory: Callable[[Iterable[torch.nn.Parameter], Mapping[str, Any]], torch.optim.Optimizer] | None = None,
    scheduler_factory: Callable[[torch.optim.Optimizer, Mapping[str, Any]], Any] | None = None,
) -> FixedTrainingResult:
    """Test-only arbitrary-injection trainer; unreachable from production CLI."""
    if family not in {"tower_a", "tower_b", "tower_c"}:
        raise ArtifactError("Final Tower trainer accepts only Tower A/B/C.")
    if int(seed) not in FINAL_REPORTING_SEEDS:
        raise ArtifactError("Final Tower trainer received an invalid final seed.")
    if int(final_epoch_budget) < 1:
        raise ArtifactError("Final Tower epoch budget must be positive.")
    if any(str(key).lower() in {"validation", "test", "early_stopping", "checkpoint_selection"} for key in selected_config):
        raise ArtifactError("Final Tower configuration contains forbidden validation/test controls.")
    torch_device = torch.device(device)
    set_final_seed(int(seed), device=torch_device)
    if torch_device.type == "cuda" and str(torch_device) != "cuda:0":
        raise ArtifactError("Final neural training must address logical cuda:0.")
    model = model_factory(dict(selected_config), torch_device).to(torch_device)
    if not isinstance(model, torch.nn.Module):
        raise TypeError("Tower model factory must return torch.nn.Module.")
    optimizer = (
        optimizer_factory(model.parameters(), selected_config)
        if optimizer_factory is not None
        else torch.optim.Adam(model.parameters(), lr=float(selected_config.get("lr", selected_config.get("learning_rate", 1e-3))), weight_decay=float(selected_config.get("weight_decay", 0.0)))
    )
    scheduler = scheduler_factory(optimizer, selected_config) if scheduler_factory is not None else None
    history, diagnostics = fixed_budget_loop_fixture_only(
        model, epochs=int(final_epoch_budget), batches=batches, loss_fn=loss_fn,
        optimizer=optimizer, device=torch_device, scheduler=scheduler,
    )
    checkpoint = Path(checkpoint_path)
    manifest = Path(manifest_path)
    checkpoint_hash = write_model(checkpoint, model)
    selected_hash = sha256_json(dict(selected_config))
    fixture_count = int(provenance.get("training_row_count", 0))
    log_refs = publish_training_logs(
        manifest_path=manifest, family=family, condition=None, seed=int(seed),
        history=history, exact_budget=int(final_epoch_budget),
        actual_epoch_count=int(final_epoch_budget),
        scope_eligible_row_count=fixture_count,
        training_sample_count=fixture_count,
        selected_parameter_hash=selected_hash,
        checkpoint_sha256=checkpoint_hash,
    )
    payload = {
        "schema_version": "scientific_final_model_manifest_v1",
        "artifact_version": "scientific_final_v1",
        "family": family,
        "condition": None,
        "seed": int(seed),
        "model_interface_version": MODEL_INTERFACE_VERSION,
        "selected_config_hash": selected_hash,
        "final_epoch_budget": int(final_epoch_budget),
        "exact_epoch_count": int(final_epoch_budget),
        "training_year_range": [1995, FINAL_CUTOFF_YEAR],
        "training_only": True,
        "validation_used": False,
        "test_accessed": False,
        "no_validation_assertion": True,
        "no_test_assertion": True,
        "device": str(torch_device),
        "scope_eligible_row_count": fixture_count,
        "training_sample_count": fixture_count,
        "source_hashes": dict(provenance.get("source_hashes", {})),
        "data_hashes": dict(provenance.get("data_hashes", {})),
        "node_order_hash": provenance.get("node_order_hash"),
        "preprocessor_hash": provenance.get("preprocessor_hash"),
        "mask_hash": provenance.get("mask_hash"),
        "training_diagnostics": dict(diagnostics),
        "test_fixture": True,
        "production_eligible": False,
        **log_refs,
        "checkpoint_sha256": checkpoint_hash,
    }
    published = publish_model_manifest(model_path=checkpoint, manifest_path=manifest, manifest=payload)
    return FixedTrainingResult(family, int(seed), int(final_epoch_budget), model.state_dict(), history, checkpoint_hash, published)
