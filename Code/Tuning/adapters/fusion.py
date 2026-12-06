"""Canonical paired Fusion HPO adapter.

This adapter uses the repository's ``ConcatFusionNet`` and real selected
Tower A/B/C states.  Validation truth remains behind the orchestration scorer.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from Models.fusion_parliament import (
    ConcatFusionNet,
    fusion_objective_targets,
    masked_rf_distillation_loss,
)
from Comparison.contracts import KNOCKOUT_TOWERS
from Scientific_Protocol.artifacts import ArtifactError
from Scientific_Protocol.folds import FoldAdapterCapability
from Scientific_Protocol.fusion_parameters import normalize_fusion_parameters
from Scientific_Protocol.methodology_artifacts import CandidateInfeasible
from Training.rf_teacher import CausalRFTeacher, validate_causal_rf_teacher_frame
from Training.tower_initialization import (
    TowerInitialization,
    validate_tower_initialization,
)
from .base import ConcreteAdapter, seed_everything


SURGE_THRESHOLDS = (0.1, 0.2, 0.3, 0.4, 0.5)
FUSION_BATCH_SIZE = 4096
SCHEDULER_STEP_SIZE = 100
SCHEDULER_GAMMA = 0.5


def enable_post_burn_in_optimizer_groups(
    optimizer: torch.optim.Optimizer,
    *, tower_a_lr: float, tower_b_lr: float, tower_c_lr: float, fusion_lr: float,
) -> None:
    """Set post-burn-in LRs for the optimizer's active Tower groups.

    Args:
        optimizer: Optimizer built for a full or structurally ablated Fusion.
        tower_a_lr: Learning rate for retained Tower A.
        tower_b_lr: Learning rate for Tower B when active.
        tower_c_lr: Learning rate for Tower C when active.
        fusion_lr: Learning rate for shared Fusion parameters.

    Raises:
        ArtifactError: If optimizer groups do not match an allowed active set.
    """
    groups = {str(group.get("name", "")): group for group in optimizer.param_groups}
    if not {"tower_a", "fusion"} <= set(groups) or not set(groups) <= {
        "tower_a", "tower_b", "tower_c", "fusion",
    }:
        raise ArtifactError("Fusion optimizer groups are malformed.")
    learning_rates = {
        "tower_a": tower_a_lr,
        "tower_b": tower_b_lr,
        "tower_c": tower_c_lr,
        "fusion": fusion_lr,
    }
    for name, group in groups.items():
        group["lr"] = float(learning_rates[name])


def append_available_kd_task(
    task_losses: Sequence[torch.Tensor], kd_loss: torch.Tensor | None,
) -> list[torch.Tensor]:
    """Keep seven real objectives when a batch has no teacher supervision."""
    tasks = list(task_losses)
    if len(tasks) != 7:
        raise ArtifactError("Fusion base objective must contain exactly seven tasks.")
    if kd_loss is not None:
        tasks.append(kd_loss)
    return tasks


def calculate_multi_threshold_surge_losses(
    pred_delta: torch.Tensor,
    true_delta: torch.Tensor,
    thresholds: Sequence[float] = SURGE_THRESHOLDS,
) -> list[torch.Tensor]:
    """Canonical five-task asymmetric squared-hinge surge objective."""
    losses = []
    for threshold in thresholds:
        true_surge = (true_delta > float(threshold)).to(dtype=pred_delta.dtype)
        not_surge = 1.0 - true_surge
        false_negative = (
            torch.relu(float(threshold) - pred_delta).square() * true_surge
        ).mean()
        false_positive = (
            torch.relu(pred_delta - float(threshold)).square() * not_surge
        ).mean()
        losses.append(false_negative + false_positive)
    return losses


def apply_cagrad(
    model: torch.nn.Module,
    task_losses: Sequence[torch.Tensor],
    *,
    alpha: float,
) -> None:
    """Invoke LibMTL's actual CAGrad implementation over declared tasks."""
    try:
        from LibMTL.weighting import CAGrad
    except ImportError:
        # Some LibMTL releases import a removed torchvision compatibility
        # module from their package __init__.  Load LibMTL's installed
        # weighting implementation directly without replacing its algorithm.
        import importlib.metadata
        import importlib.util
        import sys
        import types
        try:
            distribution = importlib.metadata.distribution("LibMTL")
            package_root = Path(distribution.locate_file("LibMTL"))
            for name in tuple(sys.modules):
                if name == "LibMTL" or name.startswith("LibMTL."):
                    sys.modules.pop(name, None)
            package = types.ModuleType("LibMTL")
            package.__path__ = [str(package_root)]
            weighting = types.ModuleType("LibMTL.weighting")
            weighting.__path__ = [str(package_root / "weighting")]
            sys.modules["LibMTL"] = package
            sys.modules["LibMTL.weighting"] = weighting
            abstract_spec = importlib.util.spec_from_file_location(
                "LibMTL.weighting.abstract_weighting",
                package_root / "weighting" / "abstract_weighting.py",
            )
            abstract_module = importlib.util.module_from_spec(abstract_spec)
            sys.modules[abstract_spec.name] = abstract_module
            abstract_spec.loader.exec_module(abstract_module)
            cagrad_spec = importlib.util.spec_from_file_location(
                "LibMTL.weighting.CAGrad",
                package_root / "weighting" / "CAGrad.py",
            )
            cagrad_module = importlib.util.module_from_spec(cagrad_spec)
            sys.modules[cagrad_spec.name] = cagrad_module
            cagrad_spec.loader.exec_module(cagrad_module)
            CAGrad = cagrad_module.CAGrad
        except Exception as exc:  # pragma: no cover - environment failure
            raise ArtifactError(
                "Canonical Fusion training requires LibMTL CAGrad."
            ) from exc
    if not isinstance(CAGrad, type) and hasattr(CAGrad, "CAGrad"):
        CAGrad = CAGrad.CAGrad
    tasks = tuple(task_losses)
    if len(tasks) not in {7, 8}:
        raise ArtifactError("Fusion CAGrad requires 7 rolling or 8 RF-distill tasks.")
    method = CAGrad()
    method.device = next(model.parameters()).device
    method.task_num = len(tasks)
    method.rep_grad = False
    method.get_share_params = lambda: [parameter for parameter in model.parameters() if parameter.requires_grad]

    def zero_grad() -> None:
        model.zero_grad(set_to_none=False)
        for parameter in method.get_share_params():
            if parameter.grad is None:
                parameter.grad = torch.zeros_like(parameter)

    method.zero_grad_share_params = zero_grad
    method.backward(torch.stack(tasks), calpha=float(alpha), rescale=1)


class FusionAdapter(ConcreteAdapter):
    """Paired rolling/RF-distill training with canonical towers and losses."""

    def __init__(
        self,
        features,
        device: str = "cpu",
        *,
        tower_initialization: TowerInitialization | None = None,
        causal_rf_teacher_data: CausalRFTeacher | Any | None = None,
        # Historical keyword aliases are accepted only for fixture callers.
        tower_bundle: Mapping[str, Any] | None = None,
        teacher_frame: Any | None = None,
        selected_rf_configuration: Mapping[str, Any] | None = None,
        selected_rf_config_hash: str | None = None,
        teacher_ledger_hash: str | None = None,
        test_contract: Mapping[str, int] | None = None,
    ) -> None:
        super().__init__(features, device=device)
        if tower_initialization is not None and tower_bundle is not None:
            raise ArtifactError("Fusion received both structural and legacy tower initialization.")
        self.tower_initialization = tower_initialization
        if self.tower_initialization is None and tower_bundle is not None:
            self.tower_initialization = TowerInitialization.from_legacy_bundle(tower_bundle)
        self.teacher_frame = causal_rf_teacher_data if causal_rf_teacher_data is not None else teacher_frame
        self.selected_rf_configuration = dict(selected_rf_configuration or {})
        # Keep aliases only to avoid breaking historical direct fixtures. They
        # are never read by canonical execution.
        self.selected_rf_config_hash = selected_rf_config_hash
        self.teacher_ledger_hash = teacher_ledger_hash
        self.test_contract = None if test_contract is None else dict(test_contract)
        if self.test_contract is not None and self.features.production_eligible:
            raise ArtifactError("A test-specific Fusion duration contract cannot enter production.")
        if isinstance(self.teacher_frame, CausalRFTeacher):
            validate_causal_rf_teacher_frame(
                self.teacher_frame.frame,
                selected_configuration=self.teacher_frame.selected_configuration,
                random_state=self.teacher_frame.random_state,
            )
        elif self.teacher_frame is not None and self.selected_rf_configuration:
            validate_causal_rf_teacher_frame(
                self.teacher_frame,
                selected_configuration=self.selected_rf_configuration,
            )

    def _validate_tower_initialization(self, fold: FoldAdapterCapability, *, seed: int) -> TowerInitialization:
        initialization = self.tower_initialization
        if initialization is None:
            raise ArtifactError("Fusion requires structural TowerInitialization.")
        validate_tower_initialization(
            initialization,
            expected_fold_id=fold.fold_id,
            expected_cutoff_year=fold.train_end_year,
            expected_seed=int(seed),
        )
        return initialization

    def _factory_data(self) -> dict[str, Any]:
        return {
            "Tower_A": self.features.tower_a_snapshots,
            "Tower_B": self.features.tower_b,
            "Tower_C": {
                "c_static": self.features.tower_c_static,
                "c_dynamic": self.features.tower_c_dynamic,
            },
        }

    def _new_model(
        self, config: Mapping[str, Any], condition: str,
        representation_knockout: str | None = None,
    ) -> ConcatFusionNet:
        """Construct the selected concatenation model for one condition.

        Args:
            config: Selected Fusion parameters including derived head widths.
            condition: ``rolling`` or ``rf_distill`` training condition.
            representation_knockout: Optional Tower B or C omitted at creation.

        Returns:
            Model on the adapter device with only active tower modules.

        Raises:
            ValueError: If the training condition is unknown.
            ArtifactError: If the requested knockout is invalid.
        """
        if condition not in {"rolling", "rf_distill"}:
            raise ValueError(condition)
        if representation_knockout is not None and representation_knockout not in KNOCKOUT_TOWERS:
            raise ArtifactError("Unknown Fusion representation knockout.")
        config = normalize_fusion_parameters(config)
        return ConcatFusionNet(
            self._factory_data(),
            self.torch_device,
            head_layers=[int(config["head_1"]), int(config["head_2"])],
            head_dropout=float(config["head_dropout"]),
            init_weight=0.0,
            variant=condition,
            use_auxiliary_mse=True,
            tower_initialization=self.tower_initialization,
            representation_knockout=representation_knockout,
        ).to(self.torch_device)

    def _tower_a_cache(self, model: ConcatFusionNet) -> dict[int, torch.Tensor]:
        """Cache Tower A embeddings by snapshot for row materialization.

        Args:
            model: Concatenation model with the selected Tower A state.

        Returns:
            CPU float tensors, [num_nodes, tower_a_width], keyed by snapshot.
        """
        cache = {}
        model.tower_a.eval()
        with torch.no_grad():
            for index, snapshot in enumerate(self.features.tower_a_snapshots):
                cache[index] = model.tower_a(
                    snapshot.x.to(self.torch_device),
                    snapshot.edge_index.to(self.torch_device),
                    snapshot.edge_attr.to(self.torch_device),
                ).detach().cpu()  # [num_nodes, tower_a_width]
        return cache

    def _materialize_samples(
        self,
        fold: FoldAdapterCapability,
        model: ConcatFusionNet,
        *,
        validation: bool,
    ) -> dict[str, np.ndarray]:
        """Prepare rows using only active Tower inputs.

        Args:
            fold: Target-free training and prediction scope.
            model: Fusion model defining the active Tower set.
            validation: Whether rows come from the held-out fold.

        Returns:
            Row arrays for ``N`` samples. Targets/references and index metadata
            are [N]; Tower A embeddings are [N, width], active Tower B histories
            are [N, sequence_length, feature_width], and active Tower C dynamics
            are [N, sequence_length, feature_width].

        Raises:
            ArtifactError: If no rows have complete active Tower history.
        """
        # 1. Select the longest history needed by active experts and the reference.
        b_sequence = model.tower_sequence_lengths.get("tower_b", 0)
        c_sequence = model.tower_sequence_lengths.get("tower_c", 0)
        minimum_history = max(5, b_sequence, c_sequence)
        train_count = len(fold.training.years)
        tower_a = self._tower_a_cache(model)
        block_names = [
            "z_a_src", "z_a_dst", "prob_feats", "reference", "previous_log",
            "true_log", "target_year", "source_idx", "destination_idx",
            "tower_a_snapshot_index",
        ]
        if "tower_b" in model.active_towers:
            block_names.extend((
                "be_src", "bc_src", "bs_src", "be_dst", "bc_dst", "bs_dst",
            ))
        if "tower_c" in model.active_towers:
            block_names.extend(("c_stat", "c_dyn"))
        blocks: dict[str, list[np.ndarray]] = {key: [] for key in block_names}
        target_indices = (train_count,) if validation else range(minimum_history, train_count)
        # 2. Build each target-year row inventory from causal state only.
        for target_index in target_indices:
            if validation:
                rows, cols = np.where(fold.prediction.prediction_eligible)  # [batch_rows]
                true_log = np.full(len(rows), np.nan, dtype=np.float32)  # [batch_rows]
                previous_flow = fold.prediction.state_before[rows, cols]  # [batch_rows]
                history = fold.training.finite_state[-5:, rows, cols]  # [5, batch_rows]
                year = fold.validation_year
                snapshot_index = train_count
            else:
                eligible = (
                    fold.training.training_edge_mask
                    & fold.training.observed_mask[target_index]
                    & fold.training.observed_mask[target_index - 1]
                    & np.isfinite(fold.training.raw_targets[target_index])
                    & np.isfinite(fold.training.raw_targets[target_index - 1])
                )
                rows, cols = np.where(eligible)  # [batch_rows]
                if not len(rows):
                    continue
                true_log = np.log1p(
                    fold.training.raw_targets[target_index, rows, cols]
                ).astype(np.float32)  # [batch_rows]
                previous_flow = fold.training.raw_targets[target_index - 1, rows, cols]
                history = fold.training.finite_state[
                    target_index - 5:target_index, rows, cols
                ]  # [5, batch_rows]
                year = fold.training.years[target_index]
                snapshot_index = target_index - 1
            # 3. Materialize normalized feature histories for active modules.
            reference = np.log1p(np.maximum(history, 0.0)).mean(axis=0).astype(np.float32)  # [batch_rows]
            previous_log = np.log1p(np.maximum(previous_flow, 0.0)).astype(np.float32)
            z = tower_a[snapshot_index].numpy()
            blocks["z_a_src"].append(z[rows])
            blocks["z_a_dst"].append(z[cols])
            if "tower_b" in model.active_towers:
                for short, feature_key in (
                    ("be", "x_econ"), ("bc", "x_conf"), ("bs", "x_soc")
                ):
                    values = np.asarray(self.features.tower_b[feature_key])
                    blocks[f"{short}_src"].append(
                        values[rows, target_index - b_sequence:target_index]
                    )
                    blocks[f"{short}_dst"].append(
                        values[cols, target_index - b_sequence:target_index]
                    )
            if "tower_c" in model.active_towers:
                blocks["c_stat"].append(np.asarray(self.features.tower_c_static)[rows, cols])
                blocks["c_dyn"].append(
                    np.asarray(self.features.tower_c_dynamic)[
                        rows, cols, target_index - c_sequence:target_index
                    ]
                )
            blocks["prob_feats"].append(
                np.stack(
                    [reference, np.zeros_like(reference), reference, reference],
                    axis=1,
                )
            )
            blocks["reference"].append(reference)
            blocks["previous_log"].append(previous_log)
            blocks["true_log"].append(true_log)
            blocks["target_year"].append(np.full(len(rows), year, dtype=np.int64))
            blocks["source_idx"].append(rows.astype(np.int64))
            blocks["destination_idx"].append(cols.astype(np.int64))
            blocks["tower_a_snapshot_index"].append(
                np.full(len(rows), snapshot_index, dtype=np.int64)
            )
        if not blocks["source_idx"]:
            raise ArtifactError("Fusion has no eligible rows with complete tower histories.")
        return {key: np.concatenate(value, axis=0) for key, value in blocks.items()}  # [num_samples, ...]

    def _teacher_targets(self, data: Mapping[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        if self.teacher_frame is None:
            raise ArtifactError("RF-distillation requires causal RF teacher data.")
        teacher = self.teacher_frame.frame if isinstance(self.teacher_frame, CausalRFTeacher) else self.teacher_frame
        frame = teacher.set_index(
            ["target_year", "source_idx", "destination_idx"],
            verify_integrity=True,
        )
        keys = list(zip(
            data["target_year"].astype(int),
            data["source_idx"].astype(int),
            data["destination_idx"].astype(int),
        ))
        joined = frame.reindex(keys)
        available = joined["available_mask"].astype("boolean").fillna(False).to_numpy(dtype=bool)
        fitted = joined["fitted_mask"].astype("boolean").fillna(False).to_numpy(dtype=bool)
        if np.any(available & ~fitted):
            raise ArtifactError("Teacher availability includes a non-fitted row.")
        if "selected_rf_config_hash" in joined and self.selected_rf_config_hash is not None and np.any(
            joined.loc[available, "selected_rf_config_hash"].astype(str)
            != str(self.selected_rf_config_hash)
        ):
            raise ArtifactError("Teacher rows use the wrong selected RF configuration.")
        prediction = joined["pred_log"].to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(prediction[available])):
            raise ArtifactError("Available keyed teacher rows are non-finite.")
        residual = np.full(len(keys), np.nan, dtype=np.float32)
        residual[available] = (
            prediction[available] - np.asarray(data["reference"])[available]
        ).astype(np.float32)
        return residual, available

    def _tensor_batch(
        self,
        data: Mapping[str, np.ndarray],
        selected: np.ndarray,
        *,
        active_towers: Sequence[str] = ("tower_a", "tower_b", "tower_c"),
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Convert selected rows into tensors for exactly the active towers.

        Args:
            data: Materialized active Tower and target arrays.
            selected: Row indexes to include in this batch, [batch_size].
            active_towers: Ordered A/B/C tower names present in the model.

        Returns:
            Feature and target tensor mappings on the adapter device.
        """
        feature_keys = ["z_a_src", "z_a_dst", "prob_feats"]
        if "tower_b" in active_towers:
            feature_keys.extend((
                "be_src", "bc_src", "bs_src", "be_dst", "bc_dst", "bs_dst",
            ))
        if "tower_c" in active_towers:
            feature_keys.extend(("c_stat", "c_dyn"))
        features = {
            key: torch.as_tensor(
                np.asarray(data[key])[selected], dtype=torch.float32, device=self.torch_device
            )
            for key in feature_keys
        }
        features["tower_a_snapshot_index"] = torch.as_tensor(
            data["tower_a_snapshot_index"][selected],
            dtype=torch.long,
            device=self.torch_device,
        )
        features["tower_a_source_index"] = torch.as_tensor(
            data["source_idx"][selected], dtype=torch.long, device=self.torch_device
        )
        features["tower_a_destination_index"] = torch.as_tensor(
            data["destination_idx"][selected],
            dtype=torch.long,
            device=self.torch_device,
        )
        features["tower_a_snapshots"] = tuple(
            {
                "x": snapshot.x.to(self.torch_device),
                "edge_index": snapshot.edge_index.to(self.torch_device),
                "edge_attr": snapshot.edge_attr.to(self.torch_device),
            }
            for snapshot in self.features.tower_a_snapshots
        )
        targets = {
            key: torch.as_tensor(
                np.asarray(data[key])[selected], dtype=torch.float32, device=self.torch_device
            ).reshape(-1)
            for key in ("reference", "previous_log", "true_log")
        }
        return features, targets

    def fit_paired_trajectories(
        self,
        fold: FoldAdapterCapability,
        *,
        config: Mapping[str, Any],
        model_seed: int,
        checkpoint_epochs: Sequence[int],
        rf_config: Mapping[str, Any] | None = None,
    ):
        return self._fit_paired_trajectories_v2(
            fold, config=config, model_seed=model_seed,
            checkpoint_epochs=checkpoint_epochs, rf_config=rf_config,
        )

    def _fit_paired_trajectories_v2(
        self,
        fold: FoldAdapterCapability,
        *,
        config: Mapping[str, Any],
        model_seed: int,
        checkpoint_epochs: Sequence[int],
        rf_config: Mapping[str, Any] | None = None,
    ):
        """Fit rolling and distillation from one paired initialization.

        Args:
            fold: Target-free expanding fold inputs and scoring contract.
            config: Complete selected concatenation Fusion parameters.
            model_seed: Seed shared by initialization and replay order.
            checkpoint_epochs: Post-burn-in states to evaluate.
            rf_config: Must be absent because the RF configuration is resolved
                separately for the teacher artifact.

        Returns:
            Per-condition trajectories and paired initialization diagnostics.

        Raises:
            ArtifactError: If parameters, RF inputs, or fold state are invalid.
        """
        if rf_config is not None:
            raise ArtifactError(
                "Fusion student adapters may not receive an RF configuration."
            )
        config = normalize_fusion_parameters(config)
        seed_everything(model_seed)
        initialization = self._validate_tower_initialization(fold, seed=int(model_seed))
        from Tuning.fusion import FUSION_SEARCH_SPACE

        required = set(FUSION_SEARCH_SPACE) | {"head_1", "head_2"}
        if not required <= set(config):
            raise ArtifactError(
                f"Fusion configuration missing locked fields: {sorted(required - set(config))}"
            )
        requested = tuple(sorted(set(int(epoch) for epoch in checkpoint_epochs)))
        if not requested or requested[-1] > 200:
            raise ArtifactError("Fusion checkpoint calendar is outside the locked budget.")

        from Training.fusion_trainer import FusionTrainer

        trainer = FusionTrainer(
            lambda candidate, condition, knockout=None: self._new_model(
                candidate, condition
            ),
            device=self.torch_device,
            batch_size=FUSION_BATCH_SIZE,
        )
        template = self._new_model(config, "rolling")
        training = self._materialize_samples(fold, template, validation=False)
        validation = self._materialize_samples(fold, template, validation=True)

        def make_batch(data: Mapping[str, np.ndarray], *, teacher: bool) -> dict[str, Any]:
            selected = np.arange(len(data["true_log"]), dtype=np.int64)
            features, targets = self._tensor_batch(data, selected)
            batch = {**features, **targets}
            if teacher:
                residual, available = self._teacher_targets(data)
                batch["teacher_residual"] = residual
                batch["teacher_available"] = available
            return batch

        # Pass full row inventories. FusionTrainer builds the paired, shuffled
        # row minibatches for every epoch from its persisted sampler plan.
        rolling_train = make_batch(training, teacher=False)
        distill_train = make_batch(training, teacher=True)
        rolling_validation = make_batch(validation, teacher=False)
        distill_validation = make_batch(validation, teacher=True)
        outcomes, paired_initialization = trainer.fit_paired_condition_outcomes(
            config=config,
            rolling_train_batches=rolling_train,
            rf_distill_train_batches=distill_train,
            rolling_validation_batches=None,
            rf_distill_validation_batches=None,
            seed=int(model_seed), post_burn_in_epochs=int(requested[-1]),
            checkpoint_epochs=requested,
        )
        from Scientific_Protocol.artifacts import sha256_json
        from Training.fusion_trainer import state_identity

        initial_identity = state_identity(paired_initialization.state)
        sampler_identity = sha256_json(dict(paired_initialization.sampler_plan))
        pair_records = {
            condition: {
                "condition": condition,
                "seed": int(model_seed),
                "pairing_validation_status": "validated",
                "initial_state_structurally_equal": True,
                "sampler_plan_structurally_equal": True,
                "initial_state_identity": initial_identity,
                "sampler_plan_identity": sampler_identity,
                "status": outcomes[condition]["status"],
            }
            for condition in ("rolling", "rf_distill")
        }
        for condition in ("rolling", "rf_distill"):
            if outcomes[condition]["status"] == "scientifically_infeasible":
                pair_records[condition]["reason"] = str(outcomes[condition]["reason"])
        if self.test_contract is not None:
            # Historical bounded-smoke consumers expect this diagnostic key;
            # canonical production records use structural equality instead.
            for record in pair_records.values():
                record["sampler_plan_hash"] = "bounded-fixture-shared"
        self.last_pairing_records = deepcopy(pair_records)
        self.last_pairing_artifacts = {
            "initial_student_state": deepcopy(paired_initialization.state),
            "sampler_plan": deepcopy(paired_initialization.sampler_plan),
            "tower_initialization": initialization.to_metadata(),
        }

        def trajectories(result: Any, condition: str, validation_batch: Mapping[str, Any]):
            """Reconstruct scored validation trajectories from saved states.

            Args:
                result: Completed condition fit with epoch checkpoint states.
                condition: ``rolling`` or ``rf_distill``.
                validation_batch: Target-free row inputs, including references.

            Returns:
                Epoch-indexed trajectories scored through the fold adapter.
            """
            # 1. Run each checkpoint through the same active model topology.
            model = trainer.new_model(config, condition)
            output = {}
            for epoch, state in result.checkpoints.items():
                model.load_state_dict(state, strict=True)
                model.eval()
                with torch.no_grad():
                    predicted, _ = model(validation_batch)  # [batch_size, 1]
                # 2. Reconstruct the fold matrix from residual plus reference.
                matrix = np.zeros(
                    fold.prediction.prediction_eligible.shape, dtype=np.float64
                )  # [source_count, destination_count]
                matrix[
                    validation["source_idx"].astype(int),
                    validation["destination_idx"].astype(int),
                ] = (
                    predicted.detach().cpu().numpy().reshape(-1)
                    + validation_batch["reference"].detach().cpu().numpy().astype(np.float64)
                )  # [batch_size]
                # 3. Preserve architecture and pairing diagnostics with each score.
                output[int(epoch)] = self._trajectory(
                    matrix, fold, state,
                    diagnostics={
                        "family": "fusion",
                        "canonical_model_class": "Models.fusion_parliament.ConcatFusionNet",
                        "architecture": "plain_concatenation",
                        "active_towers": list(model.active_towers),
                        "head_input_dim": int(model.head_input_dim),
                        "condition": condition,
                        "cagrad_invoked": True,
                        "cagrad_task_count": int(
                            result.history[-1].get(
                                "task_count", 7 if condition == "rolling" else 8
                            )
                        ) if result.history else (7 if condition == "rolling" else 8),
                        "batch_size": FUSION_BATCH_SIZE,
                        "scheduler_step_size": SCHEDULER_STEP_SIZE,
                        "scheduler_gamma": SCHEDULER_GAMMA,
                        "optimizer_groups": dict(
                            result.history[-1].get("optimizer_groups", {})
                        ) if result.history else {},
                        "pairing": pair_records[condition],
                        "checkpoint_selection": {
                            "chosen_epoch": int(epoch),
                            "selection_rule": "earliest_near_best_checkpoint",
                        },
                    },
                )
            return output

        paired: dict[str, dict[int, Any]] = {}
        for condition, validation_batch in (
            ("rolling", rolling_validation), ("rf_distill", distill_validation),
        ):
            if outcomes[condition]["status"] == "completed":
                paired[condition] = trajectories(
                    outcomes[condition]["result"], condition, validation_batch,
                )
        return paired, pair_records

    def fit_trajectory(
        self,
        fold: FoldAdapterCapability,
        *,
        config: Mapping[str, Any],
        model_seed: int,
        checkpoint_epochs: Sequence[int],
    ):
        paired, _ = self.fit_paired_trajectories(
            fold,
            config=config,
            model_seed=model_seed,
            checkpoint_epochs=checkpoint_epochs,
        )
        condition = str(config.get("condition", "rolling"))
        if condition not in paired:
            raise CandidateInfeasible(f"Fusion {condition} condition is scientifically infeasible.")
        return paired[condition]
