"""Concrete Tower-C edge-history adapter."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from Scientific_Protocol.artifacts import ArtifactError
from Scientific_Protocol.folds import FoldAdapterCapability
from Models.tower_c import EdgeExpertNetwork
from Evaluation.flow import canonical_log_to_flow
from .base import ConcreteAdapter, effective_rank_ratio, seed_everything


class TowerCAdapter(ConcreteAdapter):
    """Train shock-Huber/reconstruction/geometry losses and use direct head."""

    def _samples(self, fold: FoldAdapterCapability, seq_len: int):
        static = np.asarray(self.features.tower_c_static, dtype=np.float32)
        dynamic = np.asarray(self.features.tower_c_dynamic, dtype=np.float32)
        if dynamic.ndim != 4 or static.ndim != 3:
            raise ArtifactError("Tower C feature tensors have invalid rank.")
        train_count = len(fold.training.years)
        if dynamic.shape[2] < train_count:
            raise ArtifactError("Tower C feature tensor lacks target-free history.")
        blocks = []
        for target_index in range(seq_len, train_count):
            history_observed = fold.training.observed_mask[
                target_index - seq_len:target_index
            ].all(axis=0)
            eligible = (
                fold.training.training_edge_mask
                & fold.training.observed_mask[target_index]
                & history_observed
                & np.isfinite(fold.training.raw_targets[target_index])
                & np.isfinite(
                    fold.training.raw_targets[target_index - seq_len:target_index]
                ).all(axis=0)
            )
            rows, cols = np.where(eligible)
            if len(rows):
                blocks.append((
                    static[rows, cols],
                    dynamic[rows, cols, target_index - seq_len:target_index, :],
                    np.log1p(fold.training.raw_targets[target_index, rows, cols]),
                    np.log1p(fold.training.raw_targets[target_index - 1, rows, cols]),
                ))
        if not blocks:
            raise ArtifactError("Tower C has no eligible shock-training rows.")
        return tuple(np.concatenate([block[i] for block in blocks], axis=0) for i in range(4))

    @staticmethod
    def _covariance_penalty(embedding: torch.Tensor) -> torch.Tensor:
        centered = embedding - embedding.mean(dim=0)
        if embedding.shape[0] < 2:
            return torch.zeros((), device=embedding.device)
        covariance = centered.T @ centered / (embedding.shape[0] - 1)
        n = covariance.shape[0]
        off = covariance.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()
        return off.pow(2).sum() / max(1, n)

    def fit_trajectory(self, fold: FoldAdapterCapability, *, config: Mapping[str, Any], model_seed: int,
                       checkpoint_epochs: Sequence[int]):
        seed_everything(model_seed)
        seq_len = int(config.get("sequence_length", 5))
        static_train, dynamic_train, target_train, previous_train = self._samples(fold, seq_len)
        static = torch.as_tensor(static_train, dtype=torch.float32, device=self.torch_device)
        dynamic = torch.as_tensor(dynamic_train, dtype=torch.float32, device=self.torch_device)
        target = torch.as_tensor(target_train, dtype=torch.float32, device=self.torch_device).view(-1, 1)
        previous_log = torch.as_tensor(
            previous_train, dtype=torch.float32, device=self.torch_device
        ).view(-1, 1)
        model = EdgeExpertNetwork(
            static_dim=static.shape[-1], dynamic_dim=dynamic.shape[-1],
            hidden_dim=int(config.get("hidden_dim", 32)), seq_len=seq_len,
            dropout=float(config.get("dropout", 0.1)),
        ).to(self.torch_device)
        optimizer = torch.optim.Adam(
            model.parameters(), lr=float(config.get("lr", 1e-3)),
            weight_decay=float(config.get("weight_decay", 1e-6)),
        )
        shock_weight = float(config.get("shock_weight", 5.0))
        recon_weight = float(config.get("reconstruction_weight", 0.3))
        variance_weight = float(config.get("variance_weight", 5.0))
        covariance_weight = float(config.get("covariance_weight", 5.0))
        batch_size = int(config.get("batch_size", 2048))
        if batch_size <= 0:
            raise ArtifactError("Tower C batch size must be positive.")
        max_epoch = max(int(epoch) for epoch in checkpoint_epochs)
        trajectories = {}
        for epoch in range(1, max_epoch + 1):
            model.train()
            permutation = torch.randperm(len(target), device=self.torch_device)
            epoch_terms = []
            for start in range(0, len(target), batch_size):
                selected = permutation[start:start + batch_size]
                optimizer.zero_grad()
                pred, recon, embedding = model(static[selected], dynamic[selected])
                # Both quantities are unstandardized log-flow values.  The
                # standardized dynamic channel is never used as shock truth.
                shock_delta = torch.abs(target[selected] - previous_log[selected])
                weights = 1.0 + shock_weight * shock_delta
                loss_pred = (
                    F.huber_loss(pred, target[selected], reduction="none") * weights
                ).mean()
                loss_recon = F.mse_loss(recon, dynamic[selected])
                std = torch.sqrt(embedding.var(dim=0, unbiased=False) + 1e-4)
                loss_variance = F.relu(1.0 - std).mean()
                loss_covariance = self._covariance_penalty(embedding)
                total = (
                    loss_pred
                    + recon_weight * loss_recon
                    + variance_weight * loss_variance
                    + covariance_weight * loss_covariance
                )
                total.backward()
                optimizer.step()
                epoch_terms.append((
                    float(loss_pred.detach().cpu()),
                    float(loss_recon.detach().cpu()),
                    float(loss_variance.detach().cpu()),
                    float(loss_covariance.detach().cpu()),
                ))
            if epoch not in checkpoint_epochs:
                continue
            model.eval()
            with torch.no_grad():
                train_pred, train_recon, train_embedding = model(static, dynamic)
            train_rank = effective_rank_ratio(train_embedding.detach().cpu().numpy())
            if train_rank < 0.10:
                raise ArtifactError(f"Tower C embedding collapsed: effective rank ratio {train_rank:.3f}.")
            pred_np = train_pred.detach().cpu().numpy().reshape(-1)
            target_np = target.detach().cpu().numpy().reshape(-1)
            previous_np = previous_log.detach().cpu().numpy().reshape(-1)
            threshold = 0.35
            true_surge = target_np - previous_np > threshold
            pred_surge = pred_np - previous_np > threshold
            true_positive = int(np.count_nonzero(true_surge & pred_surge))
            false_positive = int(np.count_nonzero(~true_surge & pred_surge))
            false_negative = int(np.count_nonzero(true_surge & ~pred_surge))
            precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
            recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            true_flow = canonical_log_to_flow(target_np, context="Tower C validation truth")
            pred_flow = canonical_log_to_flow(pred_np, context="Tower C validation prediction")
            real_mae = float(np.mean(np.abs(pred_flow - true_flow)))
            cpc_denominator = float(pred_flow.sum() + true_flow.sum())
            cpc = (
                float(2.0 * np.minimum(pred_flow, true_flow).sum() / cpc_denominator)
                if cpc_denominator
                else 0.0
            )
            val_index = len(fold.training.years)
            val_dynamic = np.asarray(self.features.tower_c_dynamic)[:, :, val_index - seq_len:val_index, :]
            rows, cols = np.where(fold.prediction.prediction_eligible)
            val_static = torch.as_tensor(np.asarray(self.features.tower_c_static)[rows, cols], dtype=torch.float32, device=self.torch_device)
            val_seq = torch.as_tensor(val_dynamic[rows, cols], dtype=torch.float32, device=self.torch_device)
            with torch.no_grad():
                pred_val, _, _ = model(val_static, val_seq)
            prediction = np.zeros_like(fold.prediction.prediction_eligible, dtype=np.float64)
            prediction[rows, cols] = pred_val.detach().cpu().numpy().reshape(-1)
            trajectories[epoch] = self._trajectory(
                prediction, fold, model.state_dict(),
                diagnostics={"family": "tower_c",
                             "shock_huber_loss": float(np.mean([item[0] for item in epoch_terms])),
                             "reconstruction_loss": float(F.mse_loss(train_recon, dynamic).detach().cpu()),
                             "variance_regularization": float(np.mean([item[2] for item in epoch_terms])),
                             "covariance_regularization": float(np.mean([item[3] for item in epoch_terms])),
                             "embedding_rank_ratio": train_rank, "checkpoint_epoch": epoch,
                             "log_rmse": float(np.sqrt(np.mean((pred_np - target_np) ** 2))),
                             "surge_f1": float(f1), "surge_recall": float(recall),
                             "real_space_mae": real_mae, "real_space_cpc": cpc,
                             "batch_size": batch_size,
                             "complete_history_required": True,
                             "shock_comparison_scale": "log1p_flow_unstandardized",
                             "r2_pruning": False},
            )
        return trajectories
