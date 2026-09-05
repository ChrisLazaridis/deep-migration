"""Concrete temporal Minakawa GGAE adapters for all three variants."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from Scientific_Protocol.artifacts import ArtifactError
from Scientific_Protocol.folds import FoldAdapterCapability
from Models.minakawa_core import MinakawaGGAESpec, MinakawaTorchGGAE
from .base import ConcreteAdapter, effective_rank_ratio, seed_everything


class MinakawaAdapter(ConcreteAdapter):
    """Use the repository GGAE encoder/decoders with fold-scoped tensors."""

    def __init__(self, features, variant: str, device: str = "cpu") -> None:
        super().__init__(features, device=device)
        if variant not in {"ggae_gravity", "mlp_paper", "mlp_rich"}:
            raise ValueError(variant)
        self.variant = variant

    def _spec(self, config: Mapping[str, Any]) -> MinakawaGGAESpec:
        base = {
            "ggae_gravity": MinakawaGGAESpec(name="Minakawa_GGAE_GCN2", encoder_layers=2, decoder="gravity", embedding_dim=1, mlp_hidden_dim=32, lr=0.01, weight_decay=0.0, dropout=0.0),
            "mlp_paper": MinakawaGGAESpec(name="Minakawa_GGAE_GCN2_MLP", encoder_layers=2, decoder="mlp", embedding_dim=1, mlp_hidden_dim=32, lr=0.01, weight_decay=0.0, dropout=0.0),
            "mlp_rich": MinakawaGGAESpec(name="Minakawa_GGAE_GCN2_MLP_Rich", encoder_layers=2, decoder="mlp", embedding_dim=16, mlp_hidden_dim=64, lr=0.01, weight_decay=0.0, dropout=0.0),
        }[self.variant]
        decoder = "gravity" if self.variant == "ggae_gravity" else "mlp"
        return MinakawaGGAESpec(
            name=base.name, encoder_layers=int(config.get("encoder_layers", base.encoder_layers)),
            decoder=decoder, embedding_dim=int(config.get("embedding_dim", base.embedding_dim)),
            mlp_hidden_dim=int(config.get("hidden_width", config.get("mlp_hidden_dim", base.mlp_hidden_dim))),
            lr=float(config.get("learning_rate", base.lr)), weight_decay=float(config.get("weight_decay", base.weight_decay)),
            dropout=float(config.get("dropout", base.dropout)), seed=42,
        )

    def _feature_at(self, value: np.ndarray, index: int, *, node: bool) -> np.ndarray:
        array = np.asarray(value)
        if node:
            if array.ndim == 3:
                # Accept either (N,T,F) or (T,N,F), determined by node count.
                n = int(self.features.tower_c_static.shape[0])
                if array.shape[0] == n:
                    return array[:, index]
                return array[index]
            return array
        if array.ndim == 4:
            n = int(self.features.tower_c_static.shape[0])
            # Accept (N,N,T,F) and (T,N,N,F).
            return array[:, :, index] if array.shape[0] == n else array[index]
        return array

    def _batch(self, fold: FoldAdapterCapability, target_index: int, rows: np.ndarray, cols: np.ndarray,
               state: np.ndarray, spec: MinakawaGGAESpec, *, training: bool):
        feature_index = target_index - 1
        node_source = self.features.minakawa_variant_node_features.get(self.variant, self.features.minakawa_node_features)
        edge_source = self.features.minakawa_variant_edge_features.get(self.variant, self.features.minakawa_edge_features)
        x = self._feature_at(node_source, feature_index, node=True)
        edge_all = self._feature_at(edge_source, feature_index, node=False)
        x = np.nan_to_num(np.asarray(x, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        edge = np.nan_to_num(np.asarray(edge_all[rows, cols], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        graph_mask = (np.asarray(state) > 0) & fold.training.training_edge_mask
        graph_rows, graph_cols = np.where(graph_mask)
        if len(graph_rows) == 0:
            graph_rows, graph_cols = np.where(fold.training.training_edge_mask)
        if len(graph_rows) == 0:
            raise ArtifactError("Minakawa graph has no training edges.")
        target = np.log1p(fold.training.raw_targets[target_index, rows, cols]).astype(np.float32) if training else np.zeros(len(rows), dtype=np.float32)
        return {
            "x": torch.as_tensor(x, dtype=torch.float32, device=self.torch_device),
            "graph_edge_index": torch.as_tensor(np.stack([graph_rows, graph_cols]), dtype=torch.long, device=self.torch_device),
            "pair_index": torch.as_tensor(np.stack([rows, cols]), dtype=torch.long, device=self.torch_device),
            "edge_attr": torch.as_tensor(edge, dtype=torch.float32, device=self.torch_device),
            "target": torch.as_tensor(target, dtype=torch.float32, device=self.torch_device),
        }

    def fit_trajectory(self, fold: FoldAdapterCapability, *, config: Mapping[str, Any], model_seed: int,
                       checkpoint_epochs: Sequence[int]):
        seed_everything(model_seed)
        spec = self._spec(config)
        train_count = len(fold.training.years)
        # Establish dimensions from the first complete observed training year.
        first = None
        for target_index in range(1, train_count):
            rows, cols = np.where(fold.training.training_edge_mask & fold.training.observed_mask[target_index])
            if len(rows):
                first = self._batch(fold, target_index, rows, cols, fold.training.finite_state[target_index - 1], spec, training=True)
                break
        if first is None:
            raise ArtifactError("Minakawa has no observed fold-training anchors.")
        model = MinakawaTorchGGAE(first["x"].shape[1], first["edge_attr"].shape[1], spec).to(self.torch_device)
        optimizer = torch.optim.Adam(model.parameters(), lr=spec.lr, weight_decay=spec.weight_decay)
        batches = []
        for target_index in range(1, train_count):
            eligible = fold.training.training_edge_mask & fold.training.observed_mask[target_index]
            if self.variant == "mlp_rich":
                eligible &= fold.training.observed_mask[target_index - 1]
            rows, cols = np.where(eligible & np.isfinite(fold.training.raw_targets[target_index]))
            if len(rows):
                batches.append(self._batch(fold, target_index, rows, cols, fold.training.finite_state[target_index - 1], spec, training=True))
        if not batches:
            raise ArtifactError("Minakawa has no complete fold-training batches.")
        max_epoch = max(int(epoch) for epoch in checkpoint_epochs)
        trajectories = {}
        losses = []
        for epoch in range(1, max_epoch + 1):
            model.train(); optimizer.zero_grad(); batch_losses = []
            for batch in batches:
                z = model.encode(batch["x"], batch["graph_edge_index"])
                pred = model.decode(z, batch["pair_index"], batch["edge_attr"])
                batch_losses.append(F.mse_loss(pred, batch["target"]))
            total = torch.stack(batch_losses).mean(); total.backward(); optimizer.step()
            losses.append(float(total.detach().cpu()))
            if epoch not in checkpoint_epochs:
                continue
            model.eval()
            val_idx = train_count
            rows, cols = np.where(fold.prediction.prediction_eligible)
            val_batch = self._batch(fold, val_idx, rows, cols, fold.prediction.state_before, spec, training=False)
            with torch.no_grad():
                z = model.encode(val_batch["x"], val_batch["graph_edge_index"])
                pred = model.decode(z, val_batch["pair_index"], val_batch["edge_attr"])
            rank = effective_rank_ratio(z.detach().cpu().numpy())
            # Plan-1 does not prune Minakawa trials on an embedding-rank
            # heuristic; incomplete/pruned trials are excluded by trajectory
            # completion, while the native rank diagnostic is persisted.
            prediction = np.zeros_like(fold.prediction.prediction_eligible, dtype=np.float64)
            prediction[rows, cols] = pred.detach().cpu().numpy()
            trajectories[epoch] = self._trajectory(
                prediction, fold, model.state_dict(),
                diagnostics={"family": f"minakawa_{self.variant}", "loss": losses[-1],
                             "objective": "MSE_log1p_flow", "feature_lag": 1,
                             "embedding_rank_ratio": rank, "anchor_trials_counted_in_budget": True,
                             "checkpoint_epoch": epoch},
            )
        return trajectories
