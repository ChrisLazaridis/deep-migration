"""Concrete fixed-budget final trainers for all three Minakawa variants."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F

from Models.minakawa_core import MinakawaGGAESpec, MinakawaTorchGGAE
from Scientific_Protocol.artifacts import (
    ArtifactError,
    atomic_write_bytes,
    atomic_write_json,
    sha256_file,
    sha256_json,
    utc_now,
)
from Scientific_Protocol.model_io import cpu_state_dict, serialize_torch

from Comparison.contracts import FINAL_SEEDS
from Comparison.features import (
    ComparisonFeatureBundle,
    MINAKAWA_EDGE_FEATURE_ORDER,
    MINAKAWA_FAMILY_TO_VARIANT,
    MINAKAWA_NODE_FEATURE_ORDER,
)
from Comparison.intake import SelectedComparisonConfiguration


MINAKAWA_CHECKPOINT_SCHEMA = "scientific_minakawa_final_checkpoint_v1"
MINAKAWA_MANIFEST_SCHEMA = "scientific_comparison_model_manifest_v1"


def _seed_everything(seed: int) -> None:
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _spec(
    family: str,
    config: SelectedComparisonConfiguration,
    *,
    seed: int,
) -> MinakawaGGAESpec:
    values = config.parameters
    variant = MINAKAWA_FAMILY_TO_VARIANT[family]
    decoder = "gravity" if variant == "ggae_gravity" else "mlp"
    return MinakawaGGAESpec(
        name={
            "ggae_gravity": "Minakawa_GGAE_GCN2",
            "mlp_paper": "Minakawa_GGAE_GCN2_MLP",
            "mlp_rich": "Minakawa_GGAE_GCN2_MLP_Rich",
        }[variant],
        encoder_layers=int(values["encoder_layers"]),
        decoder=decoder,
        embedding_dim=int(values["embedding_dim"]),
        mlp_hidden_dim=int(values.get("hidden_width", 32)),
        lr=float(values["learning_rate"]),
        weight_decay=float(values["weight_decay"]),
        dropout=float(values["dropout"]),
        seed=int(seed),
    )


def _training_batches(
    *,
    family: str,
    features: ComparisonFeatureBundle,
    scope: Any,
    device: torch.device,
) -> list[dict[str, torch.Tensor]]:
    variant = MINAKAWA_FAMILY_TO_VARIANT[family]
    batches: list[dict[str, torch.Tensor]] = []
    for target_index in range(1, len(features.years)):
        eligible = (
            np.asarray(scope.training_edge_mask, dtype=bool)
            & np.asarray(scope.observed_mask[target_index], dtype=bool)
            & np.isfinite(scope.raw_targets[target_index])
        )
        if variant == "mlp_rich":
            eligible &= np.asarray(scope.observed_mask[target_index - 1], dtype=bool)
        rows, columns = np.where(eligible)
        if len(rows) == 0:
            continue
        state = np.asarray(scope.finite_state[target_index - 1], dtype=np.float64)
        graph_rows, graph_columns = np.where(
            (state > 0) & np.asarray(scope.training_edge_mask, dtype=bool)
        )
        if len(graph_rows) == 0:
            graph_rows, graph_columns = np.where(scope.training_edge_mask)
        if len(graph_rows) == 0:
            raise ArtifactError("Minakawa final graph has no training edges.")
        node = np.asarray(
            features.minakawa_nodes[variant][target_index - 1], dtype=np.float32
        )
        edge = np.asarray(
            features.minakawa_edges[variant][target_index - 1, rows, columns],
            dtype=np.float32,
        )
        target = np.log1p(
            np.asarray(scope.raw_targets[target_index, rows, columns], dtype=np.float64)
        ).astype(np.float32)
        if not (
            np.all(np.isfinite(node))
            and np.all(np.isfinite(edge))
            and np.all(np.isfinite(target))
        ):
            raise ArtifactError("Minakawa final batch contains non-finite values.")
        batches.append(
            {
                "x": torch.as_tensor(node, dtype=torch.float32, device=device),
                "graph_edge_index": torch.as_tensor(
                    np.stack([graph_rows, graph_columns]),
                    dtype=torch.long,
                    device=device,
                ),
                "pair_index": torch.as_tensor(
                    np.stack([rows, columns]), dtype=torch.long, device=device
                ),
                "edge_attr": torch.as_tensor(edge, dtype=torch.float32, device=device),
                "target": torch.as_tensor(target, dtype=torch.float32, device=device),
            }
        )
    if not batches:
        raise ArtifactError(f"{family} final training has no eligible batches.")
    return batches


def validate_minakawa_construction(
    *,
    family: str,
    selected: SelectedComparisonConfiguration,
    features: ComparisonFeatureBundle,
    scope: Any,
) -> dict[str, Any]:
    """Instantiate the selected production architecture without fitting it."""
    if (
        selected.family != family
        or selected.epoch_budget is None
        or isinstance(selected.epoch_budget, bool)
        or int(selected.epoch_budget) < 1
        or selected.parameters_hash != sha256_json(dict(selected.parameters))
    ):
        raise ArtifactError(f"{family} selected configuration/budget identity mismatch.")
    specification = _spec(family, selected, seed=FINAL_SEEDS[0])
    batches = _training_batches(
        family=family, features=features, scope=scope, device=torch.device("cpu")
    )
    variant = MINAKAWA_FAMILY_TO_VARIANT[family]
    node_dim = int(batches[0]["x"].shape[1])
    edge_dim = int(batches[0]["edge_attr"].shape[1])
    if (
        node_dim != len(MINAKAWA_NODE_FEATURE_ORDER[variant])
        or edge_dim != len(MINAKAWA_EDGE_FEATURE_ORDER[variant])
        or any(
            int(batch["x"].shape[1]) != node_dim
            or int(batch["edge_attr"].shape[1]) != edge_dim
            for batch in batches
        )
    ):
        raise ArtifactError(f"{family} feature dimensions violate the locked contract.")
    model = MinakawaTorchGGAE(
        node_dim,
        edge_dim,
        specification,
    )
    return {
        "family": family,
        "node_dim": node_dim,
        "edge_dim": edge_dim,
        "batch_count": len(batches),
        "row_count": int(sum(batch["target"].numel() for batch in batches)),
        "epoch_budget": int(selected.epoch_budget or 0),
        "parameter_count": int(sum(value.numel() for value in model.parameters())),
    }


def train_minakawa(
    *,
    family: str,
    seed: int,
    selected: SelectedComparisonConfiguration,
    features: ComparisonFeatureBundle,
    scope: Any,
    checkpoint_path: Path,
    log_path: Path,
    device: str,
    run_identity_hash: str,
    test_fixture: bool = False,
) -> dict[str, Any]:
    """Train one actual Minakawa model for its exact fixed final budget."""
    if family not in MINAKAWA_FAMILY_TO_VARIANT:
        raise ArtifactError(f"Unknown Minakawa family: {family}.")
    if int(seed) not in FINAL_SEEDS:
        raise ArtifactError("Minakawa final seed is outside the locked inventory.")
    if selected.family != family or selected.epoch_budget is None:
        raise ArtifactError("Minakawa selected configuration identity mismatch.")
    torch_device = torch.device(device)
    _seed_everything(seed)
    specification = _spec(family, selected, seed=seed)
    batches = _training_batches(
        family=family, features=features, scope=scope, device=torch_device
    )
    model = MinakawaTorchGGAE(
        int(batches[0]["x"].shape[1]),
        int(batches[0]["edge_attr"].shape[1]),
        specification,
    ).to(torch_device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=specification.lr,
        weight_decay=specification.weight_decay,
    )
    history: list[dict[str, Any]] = []
    for epoch in range(1, int(selected.epoch_budget) + 1):
        model.train()
        optimizer.zero_grad()
        losses = []
        for batch in batches:
            encoded = model.encode(batch["x"], batch["graph_edge_index"])
            prediction = model.decode(
                encoded, batch["pair_index"], batch["edge_attr"]
            )
            losses.append(F.mse_loss(prediction, batch["target"]))
        loss = torch.stack(losses).mean()
        if not torch.isfinite(loss):
            raise ArtifactError(f"{family}/{seed} produced a non-finite loss.")
        loss.backward()
        optimizer.step()
        history.append({"epoch": epoch, "training_mse_log1p": float(loss.detach().cpu())})
    checkpoint = {
        "schema_version": MINAKAWA_CHECKPOINT_SCHEMA,
        "family": family,
        "variant": MINAKAWA_FAMILY_TO_VARIANT[family],
        "seed": int(seed),
        "selected_config_hash": selected.parameters_hash,
        "feature_hash": features.feature_hash,
        "node_dim": int(batches[0]["x"].shape[1]),
        "edge_dim": int(batches[0]["edge_attr"].shape[1]),
        "spec": {
            "name": specification.name,
            "encoder_layers": specification.encoder_layers,
            "decoder": specification.decoder,
            "embedding_dim": specification.embedding_dim,
            "mlp_hidden_dim": specification.mlp_hidden_dim,
            "lr": specification.lr,
            "weight_decay": specification.weight_decay,
            "dropout": specification.dropout,
            "seed": specification.seed,
        },
        "state": cpu_state_dict(model),
        "test_fixture": bool(test_fixture),
        "production_eligible": not bool(test_fixture),
        "evaluation_eligible": not bool(test_fixture),
        "outer_test_2019_2023_accessed": False,
    }
    atomic_write_bytes(checkpoint_path, serialize_torch(checkpoint))
    log = {
        "schema_version": "scientific_comparison_training_log_v1",
        "family": family,
        "condition": "final",
        "seed": int(seed),
        "objective": "MSE_log1p_flow",
        "optimizer": "Adam",
        "validation_used": False,
        "test_accessed": False,
        "epochs_completed": int(selected.epoch_budget),
        "training_year_range": [int(features.years[0] + 1), 2018],
        "training_batch_count": len(batches),
        "training_sample_count": int(
            sum(batch["target"].numel() for batch in batches)
        ),
        "history": history,
        "run_identity_hash": run_identity_hash,
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "completion_status": "completed",
        "test_fixture": bool(test_fixture),
        "production_eligible": not bool(test_fixture),
        "evaluation_eligible": not bool(test_fixture),
        "outer_test_2019_2023_accessed": False,
    }
    atomic_write_json(log_path, log)
    return {
        "schema_version": MINAKAWA_MANIFEST_SCHEMA,
        "family": family,
        "condition": "final",
        "seed": int(seed),
        "seed_invariant": False,
        "n_runs": 1,
        "selected_config_hash": selected.parameters_hash,
        "selected_record_hash": selected.record_hash,
        "selected_artifact_hash": selected.artifact_hash,
        "final_epoch_budget": int(selected.epoch_budget),
        "feature_hash": features.feature_hash,
        "preprocessor_hashes": {
            name: value.fingerprint
            for name, value in features.minakawa_preprocessors.items()
            if MINAKAWA_FAMILY_TO_VARIANT[family] == "mlp_rich"
        },
        "training_log_sha256": sha256_file(log_path),
        "training_year_range": [int(features.years[0] + 1), 2018],
        "training_sample_count": log["training_sample_count"],
        "model_interface_version": selected.model_interface_version,
        "objective": "MSE_log1p_flow",
        "optimizer": "Adam",
        "validation_used": False,
        "test_accessed": False,
        "comparison_included": True,
        "ablation_included": False,
        "production_eligible": not bool(test_fixture),
        "evaluation_eligible": not bool(test_fixture),
        "test_fixture": bool(test_fixture),
        "outer_test_2019_2023_accessed": False,
        "run_identity_hash": run_identity_hash,
        "created_at_utc": utc_now(),
        "completion_status": "completed",
    }
