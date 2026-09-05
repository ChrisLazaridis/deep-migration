"""Concrete Tower-A ResidualGAT/VICReg adapter."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from Scientific_Protocol.artifacts import ArtifactError
from Scientific_Protocol.folds import FoldAdapterCapability
from Models.tower_a import DEFAULT_RESIDUAL_ALPHA, ResidualGATEncoder, VICRegLoss, VICRegProjector
from Tuning.stability import (
    InfeasibleTrialError,
    assert_finite_module_state,
    assert_finite_tensor,
    norm_summary,
)
from .base import ConcreteAdapter, effective_rank_ratio, pair_representation, rows_for_training, seed_everything


class TowerAAdapter(ConcreteAdapter):
    """Train on fold-history snapshot pairs and probe target-free embeddings."""

    requires_finite_validation_predictions = True

    def _snapshots(self, capability: FoldAdapterCapability):
        supplied = list(self.features.tower_a_snapshots)
        if supplied:
            return supplied
        from torch_geometric.data import Data
        states = np.concatenate([
            capability.training.finite_state,
            capability.prediction.state_before[None, :, :],
        ])
        snapshots = []
        for year, state in zip((*capability.training.years, capability.validation_year), states):
            rows, cols = np.where(state > 0)
            if len(rows) == 0:
                rows = np.arange(state.shape[0] - 1, dtype=int)
                cols = rows + 1
            x = np.column_stack([
                state.sum(axis=1), state.sum(axis=0),
                (state > 0).sum(axis=1), (state > 0).sum(axis=0),
            ]).astype(np.float32)
            edge = np.stack([np.log1p(np.maximum(state[rows, cols], 0.0)), np.ones(len(rows))], axis=1).astype(np.float32)
            snapshots.append(Data(
                x=torch.as_tensor(x), edge_index=torch.as_tensor(np.stack([rows, cols]), dtype=torch.long),
                edge_attr=torch.as_tensor(edge), year=int(year),
            ))
        return snapshots

    def _encode_all(self, model: ResidualGATEncoder, snapshots: Sequence[Any]) -> tuple[list[np.ndarray], dict[str, Any]]:
        model.eval()
        output = []
        raw_representations, normalized_representations = [], []
        with torch.no_grad():
            for snapshot in snapshots:
                x = snapshot.x.to(self.torch_device)
                edge_index = snapshot.edge_index.to(self.torch_device)
                edge_attr = snapshot.edge_attr.to(self.torch_device)
                raw, normalized = model.forward_representations(x, edge_index, edge_attr)
                assert_finite_tensor(raw, label="tower_a_raw_representation")
                assert_finite_tensor(normalized, label="tower_a_normalized_representation")
                raw_representations.append(raw.detach())
                normalized_representations.append(normalized.detach())
                output.append(normalized.cpu().numpy())
        return output, {
            "raw": norm_summary(torch.cat(raw_representations, dim=0)),
            "normalized": norm_summary(torch.cat(normalized_representations, dim=0)),
        }

    @staticmethod
    def _gradient_diagnostics(epoch: int, values: Sequence[float], threshold: float) -> dict[str, Any]:
        norms = np.asarray(values, dtype=np.float64)
        finite = bool(np.all(np.isfinite(norms)))
        return {
            "epoch": int(epoch),
            "threshold": float(threshold),
            "finite": finite,
            "preclip_grad_norm": {
                "mean": float(norms.mean()) if len(norms) else None,
                "std": float(norms.std()) if len(norms) else None,
                "median": float(np.median(norms)) if len(norms) else None,
                "p95": float(np.quantile(norms, 0.95)) if len(norms) else None,
                "max": float(norms.max()) if len(norms) else None,
                "finite": finite,
            },
        }

    @staticmethod
    def _drop_edges(edge_index: torch.Tensor, edge_attr: torch.Tensor, probability: float):
        if not 0.0 <= probability <= 1.0:
            raise ArtifactError("Tower A edge dropout must be in [0, 1].")
        edge_count = int(edge_index.shape[1])
        if probability == 0.0 or edge_count <= 1:
            return edge_index, edge_attr, edge_count
        keep = torch.rand(edge_count, device=edge_index.device) >= probability
        if not bool(keep.any()):
            keep[torch.randint(edge_count, (1,), device=edge_index.device)] = True
        return edge_index[:, keep], edge_attr[keep], int(keep.sum().item())

    def _probe(self, capability: FoldAdapterCapability, embeddings: Sequence[np.ndarray], train_end: int):
        x_rows, y_values = [], []
        for target_index in range(1, len(capability.training.years)):
            rows, cols, target = rows_for_training(capability, target_index)
            if len(rows):
                x_rows.append(pair_representation(embeddings[target_index - 1], rows, cols))
                y_values.append(target)
        if not x_rows:
            raise ArtifactError("Tower A has no eligible pre-validation probe rows.")
        x_train = np.vstack(x_rows)
        y_train = np.concatenate(y_values)
        if not np.all(np.isfinite(x_train)):
            raise ArtifactError("Tower A probe inputs are non-finite.")
        if np.std(x_train, axis=0).max() <= 0:
            raise InfeasibleTrialError(
                "zero_variance_probe_representation",
                {"probe_train_rows": int(len(x_train)), "probe_feature_count": int(x_train.shape[1])},
            )
        probe = Pipeline([("scale", StandardScaler()), ("ridge", Ridge(alpha=1.0))])
        probe.fit(x_train, y_train)
        return probe, x_train

    def fit_trajectory(self, fold: FoldAdapterCapability, *, config: Mapping[str, Any], model_seed: int,
                       checkpoint_epochs: Sequence[int]):
        seed_everything(model_seed)
        snapshots = self._snapshots(fold)
        train_count = len(fold.training.years)
        if len(snapshots) != train_count + 1:
            raise ArtifactError("Tower A feature bundle lacks exactly one target-free validation snapshot.")
        in_dim = int(snapshots[0].x.shape[1])
        edge_dim = int(snapshots[0].edge_attr.shape[1])
        hidden = int(config.get("hidden_dim", 64))
        output = int(config.get("output_dim", 16))
        heads = int(config.get("gat_heads", 4))
        layers = int(config.get("layers", 2))
        model = ResidualGATEncoder(
            in_dim, hidden, output, num_layers=layers, heads=heads,
            dropout=float(config.get("dropout", 0.2)),
            alpha=float(config.get("residual_alpha", DEFAULT_RESIDUAL_ALPHA)),
            edge_dim=edge_dim, device=self.torch_device,
        ).to(self.torch_device)
        projector = VICRegProjector(output, expand_dim=int(config.get("projector_dim", 128)), device=self.torch_device).to(self.torch_device)
        loss_fn = VICRegLoss(
            sim_coeff=float(config.get("vicreg_similarity", 25.0)),
            std_coeff=float(config.get("vicreg_variance", 25.0)),
            cov_coeff=float(config.get("vicreg_covariance", 1.0)), device=self.torch_device,
        )
        optimizer = torch.optim.Adam(
            list(model.parameters()) + list(projector.parameters()),
            lr=float(config.get("lr", 1e-3)), weight_decay=float(config.get("weight_decay", 1e-6)),
        )
        max_epoch = max(int(epoch) for epoch in checkpoint_epochs)
        trajectories = {}
        training_losses = []
        edge_dropout = float(config.get("edge_dropout", 0.1))
        augmentation_noise = float(config.get("augmentation_noise", 0.1))
        gradient_clip = float(config.get("gradient_clip_norm", 1.0))
        if not np.isfinite(gradient_clip) or gradient_clip <= 0.0:
            raise ArtifactError("Tower A gradient clip norm must be finite and positive.")
        retained_edge_counts: list[int] = []
        gradient_epochs: list[dict[str, Any]] = []
        assert_finite_module_state(model, label="tower_a_model")
        assert_finite_module_state(projector, label="tower_a_projector")
        assert_finite_module_state(optimizer, label="tower_a_optimizer")
        for epoch in range(1, max_epoch + 1):
            model.train(); projector.train(); optimizer.zero_grad()
            losses = []
            for idx in range(1, train_count):
                first, second = snapshots[idx - 1], snapshots[idx]
                x1 = first.x.to(self.torch_device)
                x2 = second.x.to(self.torch_device)
                x1 = x1 + augmentation_noise * torch.randn_like(x1)
                x2 = x2 + augmentation_noise * torch.randn_like(x2)
                first_index, first_attr, kept_first = self._drop_edges(
                    first.edge_index.to(self.torch_device),
                    first.edge_attr.to(self.torch_device),
                    edge_dropout,
                )
                second_index, second_attr, kept_second = self._drop_edges(
                    second.edge_index.to(self.torch_device),
                    second.edge_attr.to(self.torch_device),
                    edge_dropout,
                )
                retained_edge_counts.extend((kept_first, kept_second))
                raw_z1, z1 = model.forward_representations(x1, first_index, first_attr)
                raw_z2, z2 = model.forward_representations(x2, second_index, second_attr)
                assert_finite_tensor(raw_z1, label="tower_a_raw_representation_first")
                assert_finite_tensor(raw_z2, label="tower_a_raw_representation_second")
                assert_finite_tensor(z1, label="tower_a_normalized_representation_first")
                assert_finite_tensor(z2, label="tower_a_normalized_representation_second")
                projected_z1, projected_z2 = projector(z1), projector(z2)
                assert_finite_tensor(projected_z1, label="tower_a_projected_representation_first")
                assert_finite_tensor(projected_z2, label="tower_a_projected_representation_second")
                loss = loss_fn(projected_z1, projected_z2)["loss"]
                assert_finite_tensor(loss, label="tower_a_vicreg_loss")
                losses.append(loss)
            if not losses:
                raise ArtifactError("Tower A requires at least one fold-training snapshot pair.")
            total = torch.stack(losses).mean()
            assert_finite_tensor(total, label="tower_a_total_loss")
            total.backward()
            try:
                preclip_norm = torch.nn.utils.clip_grad_norm_(
                    list(model.parameters()) + list(projector.parameters()),
                    gradient_clip,
                    error_if_nonfinite=True,
                )
            except RuntimeError as exc:
                raise InfeasibleTrialError("nonfinite_gradient", {"epoch": epoch, "threshold": gradient_clip}) from exc
            preclip_value = float(preclip_norm.detach().cpu())
            if not np.isfinite(preclip_value):
                raise InfeasibleTrialError("nonfinite_gradient", {"epoch": epoch, "threshold": gradient_clip})
            optimizer.step()
            assert_finite_module_state(model, label="tower_a_model")
            assert_finite_module_state(projector, label="tower_a_projector")
            assert_finite_module_state(optimizer, label="tower_a_optimizer")
            gradient_epochs.append(self._gradient_diagnostics(epoch, [preclip_value], gradient_clip))
            training_losses.append(float(total.detach().cpu()))
            if epoch not in checkpoint_epochs:
                continue
            embeddings, representation_l2 = self._encode_all(model, snapshots)
            rank = effective_rank_ratio(np.vstack(embeddings[:-1]))
            if rank < 0.10:
                raise InfeasibleTrialError(
                    "embedding_collapse",
                    {"effective_rank_ratio": float(rank), "threshold": 0.10},
                )
            probe, probe_x = self._probe(fold, embeddings, fold.train_end_year)
            rows, cols = np.where(fold.prediction.prediction_eligible)
            pred = np.zeros_like(fold.prediction.prediction_eligible, dtype=np.float64)
            pred[rows, cols] = probe.predict(pair_representation(embeddings[-1], rows, cols))
            trajectories[epoch] = self._trajectory(
                pred, fold, model.state_dict(),
                diagnostics={"family": "tower_a", "train_vicreg_loss": training_losses[-1],
                              "embedding_rank_ratio": rank, "probe_train_rows": len(probe_x),
                              "probe": "StandardScaler+Ridge(alpha=1.0)", "checkpoint_epoch": epoch,
                              "representation_l2": representation_l2,
                              "gradient_clipping": {"threshold": gradient_clip, "epochs": list(gradient_epochs)}},
            )
            trajectories[epoch].diagnostics.update({
                "augmentation_noise": augmentation_noise,
                "edge_dropout": edge_dropout,
                "retained_edge_count_min": min(retained_edge_counts),
                "retained_edge_count_max": max(retained_edge_counts),
            })
        return trajectories
