"""Concrete Tower-B three-branch GRU adapter."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from Scientific_Protocol.artifacts import ArtifactError
from Scientific_Protocol.folds import FoldAdapterCapability
from Models.tower_b import NodeExpertNetwork
from Tuning.stability import (
    InfeasibleTrialError,
    assert_finite_module_state,
    assert_finite_tensor,
    norm_summary,
)
from .base import ConcreteAdapter, effective_rank_ratio, pair_representation, rows_for_training, seed_everything


class TowerBAdapter(ConcreteAdapter):
    """Fit next-step economic/conflict/social branches on history only."""

    requires_finite_validation_predictions = True

    def _inputs(self):
        try:
            return tuple(torch.as_tensor(self.features.tower_b[key], dtype=torch.float32, device=self.torch_device)
                         for key in ("x_econ", "x_conf", "x_soc"))
        except KeyError as exc:
            raise ArtifactError("Tower B feature bundle lacks all three branches.") from exc

    @staticmethod
    def _branch_diagnostics(branches: Mapping[str, tuple[torch.Tensor, torch.Tensor]], *, label: str) -> dict[str, Any]:
        diagnostics = {}
        for branch, (raw, normalized) in branches.items():
            assert_finite_tensor(raw, label=f"{label}_{branch}_raw_representation")
            assert_finite_tensor(normalized, label=f"{label}_{branch}_normalized_representation")
            diagnostics[branch] = {"raw": norm_summary(raw), "normalized": norm_summary(normalized)}
        return diagnostics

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

    def _embedding(self, model: NodeExpertNetwork, inputs: tuple[torch.Tensor, ...], end: int, length: int) -> tuple[np.ndarray, dict[str, Any]]:
        if end < length:
            raise ArtifactError("Tower B history is shorter than the configured sequence length.")
        batch = tuple(value[:, end - length:end, :] for value in inputs)
        model.eval()
        with torch.no_grad():
            _, embedding, branches = model.forward_with_branch_representations(*batch)
        assert_finite_tensor(embedding, label="tower_b_concatenated_representation")
        return embedding.detach().cpu().numpy(), self._branch_diagnostics(branches, label="tower_b")

    def _probe(self, fold: FoldAdapterCapability, model: NodeExpertNetwork, inputs, sequence_length: int):
        x_blocks, y_blocks, embeddings = [], [], []
        for target_index in range(sequence_length, len(fold.training.years)):
            rows, cols, target = rows_for_training(fold, target_index)
            if not len(rows):
                continue
            embedding, _ = self._embedding(model, inputs, target_index, sequence_length)
            embeddings.append(embedding)
            x_blocks.append(pair_representation(embedding, rows, cols))
            y_blocks.append(target)
        if not x_blocks:
            raise ArtifactError("Tower B has no eligible next-step probe rows.")
        x_train = np.vstack(x_blocks); y_train = np.concatenate(y_blocks)
        rank = effective_rank_ratio(np.vstack(embeddings))
        if rank < 0.10:
            raise InfeasibleTrialError(
                "embedding_collapse",
                {"effective_rank_ratio": float(rank), "threshold": 0.10},
            )
        probe = Pipeline([("scale", StandardScaler()), ("ridge", Ridge(alpha=1.0))])
        probe.fit(x_train, y_train)
        return probe, x_train, rank

    def fit_trajectory(self, fold: FoldAdapterCapability, *, config: Mapping[str, Any], model_seed: int,
                       checkpoint_epochs: Sequence[int]):
        seed_everything(model_seed)
        inputs = self._inputs()
        train_count = len(fold.training.years)
        sequence_length = int(config.get("sequence_length", 5))
        if any(value.shape[1] < train_count for value in inputs):
            raise ArtifactError("Tower B fold feature tensor does not cover target-free history.")
        model = NodeExpertNetwork(
            inputs[0].shape[-1], inputs[1].shape[-1], inputs[2].shape[-1],
            hidden_econ=int(config.get("economic_hidden_dim", 8)),
            hidden_conf=int(config.get("conflict_hidden_dim", 8)),
            hidden_soc=int(config.get("social_hidden_dim", 8)),
            dropout=float(config.get("dropout", 0.1)),
        ).to(self.torch_device)
        optimizer = torch.optim.Adam(
            model.parameters(), lr=float(config.get("lr", 1e-3)),
            weight_decay=float(config.get("weight_decay", 1e-6)),
        )
        batch_size = int(config.get("batch_size", 2048))
        if batch_size <= 0:
            raise ArtifactError("Tower B batch size must be positive.")
        sequence_blocks = [[], [], []]
        target_blocks = [[], [], []]
        for target_index in range(sequence_length, train_count):
            for branch_index, value in enumerate(inputs):
                sequence_blocks[branch_index].append(
                    value[:, target_index - sequence_length:target_index, :]
                )
                target_blocks[branch_index].append(value[:, target_index, :])
        if not sequence_blocks[0]:
            raise ArtifactError("Tower B requires enough historical steps for its sequence length.")
        sequence_rows = tuple(torch.cat(values, dim=0) for values in sequence_blocks)
        target_rows = tuple(torch.cat(values, dim=0) for values in target_blocks)
        sample_count = int(sequence_rows[0].shape[0])
        max_epoch = max(int(epoch) for epoch in checkpoint_epochs)
        trajectories = {}
        gradient_clip = float(config.get("gradient_clip_norm", 1.0))
        if not np.isfinite(gradient_clip) or gradient_clip <= 0.0:
            raise ArtifactError("Tower B gradient clip norm must be finite and positive.")
        gradient_epochs: list[dict[str, Any]] = []
        assert_finite_module_state(model, label="tower_b_model")
        assert_finite_module_state(optimizer, label="tower_b_optimizer")
        for epoch in range(1, max_epoch + 1):
            model.train()
            permutation = torch.randperm(sample_count, device=self.torch_device)
            losses = []
            branch_losses = [[], [], []]
            preclip_norms = []
            for start in range(0, sample_count, batch_size):
                selected = permutation[start:start + batch_size]
                optimizer.zero_grad()
                batch = tuple(value[selected] for value in sequence_rows)
                target = tuple(value[selected] for value in target_rows)
                (pred_econ, pred_conf, pred_soc), embedding, branches = model.forward_with_branch_representations(*batch)
                self._branch_diagnostics(branches, label="tower_b_training")
                assert_finite_tensor(embedding, label="tower_b_training_concatenated_representation")
                economic_loss = F.mse_loss(pred_econ, target[0])
                conflict_loss = F.mse_loss(pred_conf, target[1])
                social_loss = F.mse_loss(pred_soc, target[2])
                loss = economic_loss + conflict_loss + social_loss
                assert_finite_tensor(loss, label="tower_b_branch_loss")
                loss.backward()
                try:
                    preclip_norm = torch.nn.utils.clip_grad_norm_(
                        model.parameters(), gradient_clip, error_if_nonfinite=True,
                    )
                except RuntimeError as exc:
                    raise InfeasibleTrialError("nonfinite_gradient", {"epoch": epoch, "threshold": gradient_clip}) from exc
                preclip_value = float(preclip_norm.detach().cpu())
                if not np.isfinite(preclip_value):
                    raise InfeasibleTrialError("nonfinite_gradient", {"epoch": epoch, "threshold": gradient_clip})
                optimizer.step()
                assert_finite_module_state(model, label="tower_b_model")
                assert_finite_module_state(optimizer, label="tower_b_optimizer")
                preclip_norms.append(preclip_value)
                losses.append(float(loss.detach().cpu()))
                for values, branch_loss in zip(
                    branch_losses, (economic_loss, conflict_loss, social_loss)
                ):
                    values.append(float(branch_loss.detach().cpu()))
            total_value = float(np.mean(losses))
            branch_loss_values = {
                name: float(np.mean(values))
                for name, values in zip(("economic", "conflict", "social"), branch_losses)
            }
            gradient_epochs.append(self._gradient_diagnostics(epoch, preclip_norms, gradient_clip))
            if epoch not in checkpoint_epochs:
                continue
            probe, probe_x, rank = self._probe(fold, model, inputs, sequence_length)
            # Validation node history ends at the last training year.  No
            # validation-year exogenous row is opened for this diagnostic.
            embedding, branch_representation_l2 = self._embedding(model, inputs, train_count, sequence_length)
            native_losses = {
                "native_validation_economic_mse": None,
                "native_validation_conflict_mse": None,
                "native_validation_social_mse": None,
                "native_validation_status": "deferred_no_target_year_exogenous_read",
            }
            rows, cols = np.where(fold.prediction.prediction_eligible)
            pred = np.zeros_like(fold.prediction.prediction_eligible, dtype=np.float64)
            pred[rows, cols] = probe.predict(pair_representation(embedding, rows, cols))
            trajectories[epoch] = self._trajectory(
                pred, fold, model.state_dict(),
                diagnostics={"family": "tower_b", "branch_train_loss": total_value,
                               "branch_auxiliary_loss": branch_loss_values,
                               "embedding_rank_ratio": rank, "probe_train_rows": len(probe_x),
                               "branch_objective": "next_step_MSE_all_three_branches",
                               "branch_targets_scale_normalized_training_only": True,
                               "dropout": {
                                   "type": "ordinary_representation_dropout",
                                   "probability": float(config.get("dropout", 0.1)),
                                   "variational_dropout_added": False,
                               },
                              "batch_size": batch_size, "optimization_sample_count": sample_count,
                              "checkpoint_epoch": epoch,
                              "branch_representation_l2": branch_representation_l2,
                              "gradient_clipping": {"threshold": gradient_clip, "epochs": list(gradient_epochs)},
                              **native_losses},
            )
        return trajectories
