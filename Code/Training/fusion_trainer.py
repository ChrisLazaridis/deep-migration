"""Reusable executable Fusion trainer.

This module is deliberately independent of the hash-bound Plan-1/Plan-2
modules.  It owns both historical candidate fits and target-local final fits;
callers provide cutoff-bounded data, not alternate training callbacks.
"""
from __future__ import annotations

import copy
import hashlib
import random
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from Models.fusion_parliament import (
    fusion_objective_targets,
    masked_rf_distillation_loss,
)
from Comparison.contracts import KNOCKOUT_TOWERS
from Training.deterministic_runtime import configure_torch_runtime, seed_torch_runtime

from Scientific_Protocol.methodology_artifacts import ArtifactError, CandidateInfeasible
from Evaluation.flow import canonical_log_to_flow, FlowReconstructionError
from Tuning.fusion import build_fusion_optimizer, residual_epoch_diagnostics, validate_fusion_parameters


FUSION_BATCH_SIZE = 4096
SURGE_THRESHOLDS = (0.1, 0.2, 0.3, 0.4, 0.5)
SCHEDULER_STEP_SIZE = 100
SCHEDULER_GAMMA = 0.5
FUSION_CHECKPOINT_SCHEMA = "methodology_v2_fusion_checkpoint_v1"


def _cpu_state(value: Mapping[str, Any]) -> dict[str, Any]:
    return {
        str(name): tensor.detach().cpu().clone()
        if hasattr(tensor, "detach") else copy.deepcopy(tensor)
        for name, tensor in value.items()
    }


def states_equal(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    """Compare paired initialization tensors directly, without identity hashes."""
    if set(left) != set(right):
        return False
    for name in left:
        a, b = left[name], right[name]
        if hasattr(a, "shape") or hasattr(b, "shape"):
            if (
                not hasattr(a, "shape")
                or not hasattr(b, "shape")
                or tuple(a.shape) != tuple(b.shape)
                or getattr(a, "dtype", None) != getattr(b, "dtype", None)
                or not torch.equal(torch.as_tensor(a), torch.as_tensor(b))
            ):
                return False
        elif a != b:
            return False
    return True


def state_identity(state: Mapping[str, Any]) -> str:
    """Return a content identity for a paired initialization state."""
    digest = hashlib.sha256()
    for name in sorted(state):
        value = state[name]
        digest.update(str(name).encode("utf-8"))
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        array = np.ascontiguousarray(value)
        digest.update(str(array.dtype).encode("utf-8"))
        digest.update(repr(tuple(array.shape)).encode("ascii"))
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


@contextmanager
def isolated_rng(seed: int, *, require_cuda_workspace: bool | None = None):
    """Seed every initialization RNG, then restore ambient RNG history."""
    configure_torch_runtime(
        deterministic=True,
        require_cuda_workspace=require_cuda_workspace,
    )
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    seed_torch_runtime(
        int(seed), deterministic=True,
        require_cuda_workspace=require_cuda_workspace,
    )
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def build_sampler_plan(
    sample_count: int, total_epochs: int, seed: int, *, batch_size: int = FUSION_BATCH_SIZE,
) -> dict[str, Any]:
    if int(sample_count) < 1 or int(total_epochs) < 1 or int(batch_size) < 1:
        raise ArtifactError("Fusion sampler plan requires positive sample/epoch counts.")
    rng = np.random.default_rng(int(seed))
    permutations = [
        rng.permutation(int(sample_count)).astype(np.int64).tolist()
        for _ in range(int(total_epochs))
    ]
    return {
        "schema_version": "fusion_row_minibatch_sampler_plan_v2",
        "sample_count": int(sample_count),
        "total_epochs": int(total_epochs),
        "batch_size": int(batch_size),
        "epoch_permutations": permutations,
        "epoch_batches": [
            [batch.astype(np.int64).tolist() for batch in _batch_slices(order, batch_size)]
            for order in permutations
        ],
        "batch_seeds": rng.integers(
            0, 2**31 - 1, size=int(total_epochs), dtype=np.int64,
        ).tolist(),
    }


def _batch_slices(order: Sequence[int], batch_size: int) -> list[np.ndarray]:
    values = np.asarray(order, dtype=np.int64)
    if len(values) < 1:
        raise ArtifactError("Fusion training has no minibatches.")
    return [
        values[start:start + int(batch_size)]
        for start in range(0, len(values), int(batch_size))
    ]


def _row_count(value: Any, *, label: str) -> int:
    """Read row inventory size without changing tensor device or ownership."""
    if not isinstance(value, (np.ndarray, torch.Tensor)):
        raise ArtifactError(
            f"Fusion {label} must be a NumPy array or Torch tensor; "
            f"got {type(value).__name__}."
        )
    if value.ndim == 0:
        raise ArtifactError(f"Fusion {label} must have a row dimension.")
    return int(value.shape[0])


def _row_values_equal(left: Any, right: Any, *, label: str) -> bool:
    """Compare row metadata across NumPy/Torch without mutating training data."""
    supported = (np.ndarray, torch.Tensor)
    if not isinstance(left, supported) or not isinstance(right, supported):
        raise ArtifactError(
            f"Fusion paired field {label} must be a NumPy array or Torch tensor."
        )
    if tuple(left.shape) != tuple(right.shape):
        return False

    def host_array(value: np.ndarray | torch.Tensor) -> np.ndarray:
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().numpy()
        return value

    return bool(np.array_equal(host_array(left), host_array(right), equal_nan=True))


def _row_batch(rows: Mapping[str, Any], selected: Sequence[int]) -> dict[str, Any]:
    """Select actual minibatch rows while retaining shared graph snapshots."""
    indices = np.asarray(selected, dtype=np.int64)
    sample_count = _row_count(rows["true_log"], label="true_log row inventory")

    def select(value: Any) -> Any:
        if isinstance(value, np.ndarray) and value.ndim and len(value) == sample_count:
            return value[indices]
        if isinstance(value, torch.Tensor) and value.ndim and len(value) == sample_count:
            return value[torch.as_tensor(indices, device=value.device)]
        return value

    return {str(key): select(value) for key, value in rows.items()}


def calculate_multi_threshold_surge_losses(
    pred_delta: torch.Tensor,
    true_delta: torch.Tensor,
    thresholds: Sequence[float] = SURGE_THRESHOLDS,
) -> list[torch.Tensor]:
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


def append_available_kd_task(
    task_losses: Sequence[torch.Tensor], kd_loss: torch.Tensor | None,
) -> list[torch.Tensor]:
    if len(task_losses) != 7:
        raise ArtifactError("Fusion base objective must contain exactly seven tasks.")
    return [*task_losses, kd_loss] if kd_loss is not None else list(task_losses)


def _apply_cagrad(
    model: torch.nn.Module, task_losses: Sequence[torch.Tensor], *, alpha: float,
) -> None:
    """Invoke the existing LibMTL CAGrad implementation over live parameters."""
    try:
        from LibMTL.weighting import CAGrad
    except ImportError:  # pragma: no cover - environment-specific
        # Some locked LibMTL/torchvision combinations fail in LibMTL's package
        # initializer even though its weighting implementation is present.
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
                "LibMTL.weighting.CAGrad", package_root / "weighting" / "CAGrad.py"
            )
            cagrad_module = importlib.util.module_from_spec(cagrad_spec)
            sys.modules[cagrad_spec.name] = cagrad_module
            cagrad_spec.loader.exec_module(cagrad_module)
            CAGrad = cagrad_module.CAGrad
        except Exception as exc:
            raise ArtifactError("Fusion training requires LibMTL CAGrad.") from exc
    if not isinstance(CAGrad, type) and hasattr(CAGrad, "CAGrad"):
        CAGrad = CAGrad.CAGrad
    method = CAGrad()
    method.device = next(model.parameters()).device
    method.task_num = len(task_losses)
    method.rep_grad = False
    method.get_share_params = lambda: [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]

    def zero_grad() -> None:
        model.zero_grad(set_to_none=False)
        for parameter in method.get_share_params():
            if parameter.grad is None:
                parameter.grad = torch.zeros_like(parameter)

    method.zero_grad_share_params = zero_grad
    method.backward(torch.stack(tuple(task_losses)), calpha=float(alpha), rescale=1)


def _move_value(value: Any, device: torch.device) -> Any:
    if hasattr(value, "to") and (
        hasattr(value, "shape") or hasattr(value, "edge_index")
    ):
        return value.to(device)
    if isinstance(value, np.ndarray):
        return torch.as_tensor(value, device=device)
    if isinstance(value, Mapping):
        return {key: _move_value(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [_move_value(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(_move_value(item, device) for item in value)
    return value


def _finite_model_state(model: torch.nn.Module) -> bool:
    values = [
        value.detach() for value in model.state_dict().values()
        if hasattr(value, "detach")
    ]
    return _all_finite(values)


def _finite_gradients(model: torch.nn.Module) -> bool:
    return _all_finite([
        parameter.grad.detach() for parameter in model.parameters()
        if parameter.grad is not None
    ])


def _all_finite(values: Sequence[torch.Tensor]) -> bool:
    """Combine device finite flags before the one required host decision."""
    if not values:
        return True
    return bool(torch.stack([torch.isfinite(value).all() for value in values]).all())


def _nonzero_gradient_flag(
    parameters: Iterable[torch.nn.Parameter], *, device: torch.device,
) -> torch.Tensor:
    flags = [
        torch.count_nonzero(parameter.grad.detach()).ne(0)
        if parameter.grad is not None
        else torch.zeros((), dtype=torch.bool, device=device)
        for parameter in parameters
    ]
    if not flags:
        return torch.zeros((), dtype=torch.bool, device=device)
    return torch.stack(flags).any()


def _required_prediction_metrics(
    prediction_log: np.ndarray,
    true_log: np.ndarray,
) -> dict[str, float]:
    if prediction_log.shape != true_log.shape or not np.all(np.isfinite(prediction_log)):
        raise ArtifactError("Fusion validation reconstruction is non-finite or misaligned.")
    try:
        prediction_flow = canonical_log_to_flow(
            prediction_log, context="fusion validation prediction"
        )
        true_flow = canonical_log_to_flow(true_log, context="fusion validation truth")
    except FlowReconstructionError as exc:
        raise CandidateInfeasible(str(exc)) from exc
    error = np.abs(true_flow - prediction_flow)
    wape = float(error.sum() / true_flow.sum()) if true_flow.sum() else 0.0
    return {
        "wape": wape,
        "flow_weighted_log_mae": float(
            (true_flow * np.abs(true_log - prediction_log)).sum() / true_flow.sum()
        ) if true_flow.sum() else float("nan"),
        "validation_log_mae": float(np.abs(true_log - prediction_log).mean()),
    }


@dataclass(frozen=True)
class FusionInitialization:
    state: Mapping[str, Any]
    sampler_plan: Mapping[str, Any]
    metadata: Mapping[str, Any]


@dataclass
class FusionFitResult:
    model: torch.nn.Module
    condition: str
    seed: int
    history: list[dict[str, Any]]
    checkpoints: dict[int, dict[str, Any]]
    validation_metrics: dict[str, float]
    initialization: FusionInitialization
    checkpoint_metrics: dict[int, dict[str, float]] = field(default_factory=dict)

    def checkpoint(self, *, target_year: int | None = None, cutoff_year: int | None = None,
                   selected_config_name: str | None = None,
                   configuration: Mapping[str, Any] | None = None) -> dict[str, Any]:
        return build_fusion_checkpoint(
            self.model,
            condition=self.condition,
            seed=self.seed,
            target_year=target_year,
            cutoff_year=cutoff_year,
            selected_config_name=selected_config_name,
            configuration=configuration,
        )


def build_fusion_checkpoint(
    model: torch.nn.Module,
    *,
    condition: str,
    seed: int,
    target_year: int | None,
    cutoff_year: int | None,
    selected_config_name: str | None,
    configuration: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Create a checkpoint manifest matching the model's active modules.

    Args:
        model: Fitted full or structurally ablated Fusion model.
        condition: ``rolling`` or ``rf_distill``.
        seed: Model seed.
        target_year: Held-out prediction year, if target-local.
        cutoff_year: Last training year, if target-local.
        selected_config_name: Name of the selected configuration.
        configuration: Selected parameters retained for replay.

    Returns:
        JSON-safe checkpoint metadata with CPU state tensors.

    Raises:
        ArtifactError: If the condition or model state is invalid.
    """
    if condition not in {"rolling", "rf_distill"}:
        raise ArtifactError("Unknown Fusion checkpoint condition.")
    state = _cpu_state(model.state_dict())
    if not state or not _finite_model_state(model):
            raise ArtifactError("Cannot checkpoint a non-finite Fusion model.")
    return {
        "schema_version": FUSION_CHECKPOINT_SCHEMA,
        "family": "fusion",
        "condition": condition,
        "seed": int(seed),
        "target_year": None if target_year is None else int(target_year),
        "cutoff_year": None if cutoff_year is None else int(cutoff_year),
        "selected_config_name": selected_config_name,
        "configuration": dict(configuration or {}),
        "components": {name: True for name in model.fusion_state_components},
        "active_towers": list(model.active_towers),
        "representation_knockout": model.representation_knockout,
        "tensor_schema": {
            name: {
                "shape": list(value.shape),
                "dtype": str(value.dtype),
            }
            for name, value in state.items()
        },
        "state_dict": state,
    }


class FusionTrainer:
    """Single trainer used by historical HPO and target-local final fits."""

    def __init__(
        self,
        model_factory_or_model: Callable[..., torch.nn.Module] | torch.nn.Module,
        *,
        device: str | torch.device = "cpu",
        batch_size: int = FUSION_BATCH_SIZE,
    ) -> None:
        self.device = torch.device(device)
        # Validate launch-time cuBLAS policy before any GPU model construction.
        configure_torch_runtime(
            deterministic=True,
            require_cuda_workspace=self.device.type == "cuda",
        )
        self.batch_size = int(batch_size)
        if self.batch_size < 1:
            raise ArtifactError("Fusion batch size must be positive.")
        if isinstance(model_factory_or_model, torch.nn.Module):
            template = model_factory_or_model
            self._factory = lambda config, condition, representation_knockout=None: copy.deepcopy(template)
        elif callable(model_factory_or_model):
            self._factory = model_factory_or_model
        else:
            raise TypeError("FusionTrainer requires a model or model factory.")

    def new_model(
        self,
        config: Mapping[str, Any],
        condition: str,
        representation_knockout: str | None = None,
    ) -> torch.nn.Module:
        """Construct the selected full or structurally ablated Fusion model.

        Args:
            config: Selected Fusion training parameters.
            condition: ``rolling`` or ``rf_distill`` objective.
            representation_knockout: Optional Tower B or C omitted at creation.

        Returns:
            Model on the trainer device with only active modules registered.

        Raises:
            ArtifactError: If the configuration or knockout is invalid.
        """
        validate_fusion_parameters(config)
        if representation_knockout is not None and representation_knockout not in KNOCKOUT_TOWERS:
            raise ArtifactError("Unknown Fusion representation knockout.")
        model = self._factory(dict(config), condition, representation_knockout)
        if not isinstance(model, torch.nn.Module):
            raise ArtifactError("Fusion model factory did not return a torch module.")
        model = model.to(self.device)
        model.set_beta_max(float(config["beta_max"]))
        return model

    def build_paired_initialization(
        self,
        config: Mapping[str, Any],
        *,
        seed: int,
        sample_count: int,
        total_epochs: int,
        representation_knockout: str | None = None,
    ) -> FusionInitialization:
        """Initialize a matching Fusion topology and shared sample plan.

        Args:
            config: Selected Fusion training parameters.
            seed: Seed used for module initialization and row permutations.
            sample_count: Number of active training rows.
            total_epochs: Burn-in plus post-burn-in duration.
            representation_knockout: Optional tower omitted from this fit.

        Returns:
            Initial model state and deterministic sample-order plan.
        """
        with isolated_rng(
            int(seed), require_cuda_workspace=self.device.type == "cuda",
        ):
            model = self.new_model(config, "rolling", representation_knockout)
            beta = float(model.beta_max) * torch.tanh(model.beta_logit.detach())
            if beta.item() != 0.0:
                raise ArtifactError("Fresh Fusion beta must initialize exactly at zero.")
            state = _cpu_state(model.state_dict())
            sampler_plan = build_sampler_plan(
                sample_count, total_epochs, seed, batch_size=self.batch_size,
            )
        return FusionInitialization(
            state=state,
            sampler_plan=sampler_plan,
            metadata={
                "seed": int(seed),
                "tower_a_state_equal": True,
                "tower_b_state_equal": "tower_b" in model.active_towers,
                "tower_c_state_equal": "tower_c" in model.active_towers,
                "active_towers": list(model.active_towers),
                "sampler_plan_equal": True,
                "initial_beta_exact_zero": True,
            },
        )

    def _load_initialization(
        self, model: torch.nn.Module, initialization: FusionInitialization,
    ) -> None:
        state = initialization.state
        if not states_equal(_cpu_state(model.state_dict()), state):
            # Fresh factories can include a different condition label but must
            # still have the exact candidate topology/state before training.
            try:
                model.load_state_dict(state, strict=True)
            except Exception as exc:
                raise ArtifactError(f"Paired Fusion initialization is incompatible: {exc}") from exc
        else:
            model.load_state_dict(state, strict=True)

    @staticmethod
    def _set_burn_in_semantics(model: torch.nn.Module, *, in_burn_in: bool) -> None:
        """Freeze active decoder parameters during burn-in only.

        Args:
            model: Full or structurally ablated Fusion model.
            in_burn_in: Whether the current epoch is within burn-in.
        """
        # 1. Decoder BatchNorm and dropout stay fixed while active towers learn.
        decoder_modules = [model.head, model.auxiliary_head]
        if hasattr(model, "gate"):
            decoder_modules.append(model.gate)
        for module in decoder_modules:
            module.train(not in_burn_in)
            for parameter in module.parameters():
                parameter.requires_grad_(not in_burn_in)
        # 2. Only registered active towers and their boundary norms can train.
        for name in model.active_towers:
            module = getattr(model, name)
            module.train(True)
            for parameter in module.parameters():
                parameter.requires_grad_(True)
            norm = getattr(model, f"fusion_norm_{name[-1]}")
            for parameter in norm.parameters():
                parameter.requires_grad_(True)
        model.tower_a_projection.train(True)
        for parameter in model.tower_a_projection.parameters():
            parameter.requires_grad_(True)
        model.beta_logit.requires_grad_(True)

    def fit(
        self,
        *,
        config: Mapping[str, Any],
        condition: str,
        train_batches: Sequence[Mapping[str, Any]] | Mapping[str, Any],
        validation_batches: Sequence[Mapping[str, Any]] | None,
        seed: int,
        post_burn_in_epochs: int,
        checkpoint_epochs: Iterable[int] = (),
        initialization: FusionInitialization | None = None,
        representation_knockout: str | None = None,
    ) -> FusionFitResult:
        """Fit one fresh Fusion trajectory with its requested active Towers.

        Args:
            config: Selected training values and epoch settings.
            condition: ``rolling`` or ``rf_distill`` training objective.
            train_batches: Live batch sequence or row arrays used for fitting.
            validation_batches: Optional validation batches for checkpoint metrics.
            seed: Random seed shared by initialization and replay order.
            post_burn_in_epochs: Number of epochs after decoder burn-in.
            checkpoint_epochs: Post-burn-in epochs whose states are retained.
            initialization: Optional state and sampler plan matching this topology.
            representation_knockout: Tower B or C omitted from this fit.

        Returns:
            Fitted checkpoints, metrics and trajectory diagnostics.

        Raises:
            ArtifactError: If the selected fit contract is incomplete or invalid.
            CandidateInfeasible: If training produces non-finite numeric state.
        """
        config = validate_fusion_parameters(config)
        # 1. Resolve the row inventory and an initialization matching its topology.
        row_source = isinstance(train_batches, Mapping)
        if row_source:
            train_rows = dict(train_batches)
            if "true_log" not in train_rows:
                raise ArtifactError("Fusion row payload lacks true_log.")
            sample_count = _row_count(train_rows["true_log"], label="true_log row inventory")
            if sample_count < 1:
                raise ArtifactError("Fusion row payload has no training rows.")
            train_batches = ()
        else:
            train_rows = None
            train_batches = tuple(train_batches)
            sample_count = len(train_batches)
        validation_batches = None if validation_batches is None else tuple(validation_batches)
        if condition not in {"rolling", "rf_distill"}:
            raise ArtifactError("Unknown Fusion training condition.")
        if not row_source and not train_batches:
            raise ArtifactError("Fusion received no training minibatches.")
        if condition == "rf_distill" and (
            (row_source and (
                "teacher_residual" not in train_rows
                or "teacher_available" not in train_rows
            )) or (not row_source and any(
                "teacher_residual" not in batch or "teacher_available" not in batch
                for batch in train_batches
            ))
        ):
            raise ArtifactError("RF-distill Fusion requires keyed causal teacher data.")
        post_epochs = int(post_burn_in_epochs)
        if post_epochs < 1:
            raise ArtifactError("Fusion post-burn-in epoch budget must be positive.")
        burn_in = int(config["burn_in_epochs"])
        total_epochs = burn_in + post_epochs
        initialization = initialization or self.build_paired_initialization(
            config, seed=seed, sample_count=sample_count, total_epochs=total_epochs,
            representation_knockout=representation_knockout,
        )
        if int(initialization.metadata.get("seed", seed)) != int(seed):
            raise ArtifactError("Fusion initialization seed mismatch.")
        if len(initialization.sampler_plan.get("epoch_permutations", ())) < total_epochs:
            raise ArtifactError("Fusion initialization sampler plan is too short.")
        with isolated_rng(
            int(seed), require_cuda_workspace=self.device.type == "cuda",
        ):
            model = self.new_model(config, condition, representation_knockout)
        self._load_initialization(model, initialization)
        optimizer = build_fusion_optimizer(model, config)
        requested_checkpoints = {int(epoch) for epoch in checkpoint_epochs}
        if not requested_checkpoints <= set(range(1, post_epochs + 1)):
            raise ArtifactError("Fusion checkpoint epoch is outside post-burn-in budget.")
        history: list[dict[str, Any]] = []
        # 2. Replay the fixed batches and preserve gate entropy only when a gate exists.
        checkpoints: dict[int, dict[str, Any]] = {}
        checkpoint_metrics: dict[int, dict[str, float]] = {}
        beta_gradient_seen = False
        beta_moved = False
        tower_a_gradient_after_beta = False
        projection_gradient_after_beta = False
        beta_gradient_seen_flag = torch.zeros((), dtype=torch.bool, device=self.device)
        beta_moved_flag = torch.zeros((), dtype=torch.bool, device=self.device)
        tower_a_gradient_after_beta_flag = torch.zeros(
            (), dtype=torch.bool, device=self.device,
        )
        projection_gradient_after_beta_flag = torch.zeros(
            (), dtype=torch.bool, device=self.device,
        )
        scheduler: torch.optim.lr_scheduler.StepLR | None = None
        for total_epoch in range(1, total_epochs + 1):
            in_burn_in = total_epoch <= burn_in
            self._set_burn_in_semantics(model, in_burn_in=in_burn_in)
            if not in_burn_in and scheduler is None:
                scheduler = torch.optim.lr_scheduler.StepLR(
                    optimizer, step_size=SCHEDULER_STEP_SIZE, gamma=SCHEDULER_GAMMA,
                )
            order = initialization.sampler_plan["epoch_permutations"][total_epoch - 1]
            if sorted(order) != list(range(sample_count)):
                raise ArtifactError("Fusion sampler permutation is invalid.")
            epoch_seed = int(initialization.sampler_plan["batch_seeds"][total_epoch - 1])
            epoch_loss_sum = torch.zeros((), dtype=torch.float64, device=self.device)
            last_task_count = 0
            actual_batches = (
                _batch_slices(order, self.batch_size)
                if row_source else [np.asarray([batch_index]) for batch_index in order]
            )
            # Each condition consumes the same row permutation and boundaries.
            for batch_number, selected_rows in enumerate(actual_batches):
                torch.manual_seed(epoch_seed + batch_number)
                # Training must use graph inputs.  z_a_src/z_a_dst are a
                # validation-only representation interface and are rejected.
                batch = (
                    _row_batch(train_rows, selected_rows)
                    if row_source else dict(train_batches[int(selected_rows[0])])
                )
                if not ({
                    "tower_a_x", "tower_a_edge_index", "tower_a_edge_attr",
                    "tower_a_source_index", "tower_a_destination_index",
                } <= set(batch) or {
                    "tower_a_snapshots", "tower_a_snapshot_index",
                    "tower_a_source_index", "tower_a_destination_index",
                } <= set(batch)):
                        raise ArtifactError(
                            "Fusion training batch lacks live Tower-A graph inputs."
                        )
                batch = _move_value(batch, self.device)
                optimizer.zero_grad(set_to_none=False)
                prediction, weights, auxiliary = model(batch)
                prediction = prediction.reshape(-1)
                true_log = torch.as_tensor(batch["true_log"], dtype=torch.float32, device=self.device).reshape(-1)
                reference = torch.as_tensor(
                    batch.get("reference", batch.get("reference_log")),
                    dtype=torch.float32, device=self.device,
                ).reshape(-1)
                previous_log = torch.as_tensor(batch["previous_log"], dtype=torch.float32, device=self.device).reshape(-1)
                target_residual = true_log - reference
                delta = torch.median(torch.abs(prediction.detach() - target_residual.detach())).clamp(min=1e-4)
                main_loss = F.huber_loss(prediction, target_residual, delta=float(delta.item()))
                _, pred_delta, true_delta = fusion_objective_targets(
                    prediction, target_residual, true_log, reference,
                    previous_log, variant=condition,
                )
                auxiliary_target = true_log
                tasks = [
                    main_loss,
                    *calculate_multi_threshold_surge_losses(pred_delta, true_delta),
                    float(config["auxiliary_absolute_log_coefficient"])
                    * F.mse_loss(auxiliary.reshape(-1), auxiliary_target),
                ]
                if condition == "rf_distill":
                    teacher_residual = torch.as_tensor(
                        batch["teacher_residual"], dtype=torch.float32, device=self.device,
                    ).reshape(-1)
                    teacher_available = torch.as_tensor(
                        batch["teacher_available"], dtype=torch.bool, device=self.device,
                    ).reshape(-1)
                    kd_loss = masked_rf_distillation_loss(
                        prediction, teacher_residual, teacher_available,
                        kd_lambda=float(config["kd_coefficient"]),
                    )
                    tasks = append_available_kd_task(tasks, kd_loss)
                if hasattr(model, "gate"):
                    entropy = model.get_attention_entropy(weights)
                    if not _all_finite([*tasks, entropy]):
                        raise CandidateInfeasible("Fusion training loss is non-finite.")
                    (-float(config["entropy_coefficient"]) * entropy).backward(retain_graph=True)
                    entropy_gradients = {
                        name: None if parameter.grad is None else parameter.grad.detach().clone()
                        for name, parameter in model.named_parameters()
                    }
                else:
                    if not _all_finite(tasks):
                        raise CandidateInfeasible("Fusion training loss is non-finite.")
                    entropy_gradients = {}
                optimizer.zero_grad(set_to_none=False)
                _apply_cagrad(model, tasks, alpha=float(config["cagrad_alpha"]))
                for name, parameter in model.named_parameters():
                    gradient = entropy_gradients.get(name)
                    if gradient is not None and parameter.requires_grad:
                        if parameter.grad is None:
                            parameter.grad = gradient
                        else:
                            parameter.grad.add_(gradient)
                if not _finite_gradients(model):
                    raise CandidateInfeasible("Fusion gradient state is non-finite.")
                beta_gradient_seen_flag.logical_or_(_nonzero_gradient_flag(
                    (model.beta_logit,), device=self.device,
                ))
                optimizer.step()
                current_beta = model.beta_max * torch.tanh(model.beta_logit.detach())
                beta_moved_flag.logical_or_(current_beta.ne(0.0))
                tower_a_gradient_after_beta_flag.logical_or_(
                    beta_moved_flag & _nonzero_gradient_flag(
                        tuple(model.tower_a.parameters()), device=self.device,
                    )
                )
                projection_gradient_after_beta_flag.logical_or_(
                    beta_moved_flag & _nonzero_gradient_flag(
                        tuple(model.tower_a_projection.parameters()), device=self.device,
                    )
                )
                if not _finite_model_state(model):
                    raise CandidateInfeasible("Fusion model state is non-finite.")
                epoch_loss_sum.add_(main_loss.detach().to(dtype=torch.float64))
                last_task_count = len(tasks)
            if scheduler is not None:
                scheduler.step()
            post_epoch = total_epoch - burn_in
            if post_epoch in requested_checkpoints:
                checkpoints[post_epoch] = _cpu_state(model.state_dict())
                if validation_batches:
                    checkpoint_metrics[post_epoch] = self.evaluate(
                        model, validation_batches
                    )
            epoch_summary = torch.stack([
                epoch_loss_sum / len(actual_batches),
                beta_gradient_seen_flag.to(dtype=torch.float64),
                beta_moved_flag.to(dtype=torch.float64),
                tower_a_gradient_after_beta_flag.to(dtype=torch.float64),
                projection_gradient_after_beta_flag.to(dtype=torch.float64),
            ]).detach().cpu().tolist()
            beta_gradient_seen = bool(epoch_summary[1])
            beta_moved = bool(epoch_summary[2])
            tower_a_gradient_after_beta = bool(epoch_summary[3])
            projection_gradient_after_beta = bool(epoch_summary[4])
            history.append({
                "epoch": total_epoch,
                "phase": "burn_in" if in_burn_in else "post_burn_in",
                "post_burn_in_epoch": max(0, post_epoch),
                "main_huber_loss": float(epoch_summary[0]),
                "task_count": int(last_task_count),
                "optimizer_groups": {
                    str(group["name"]): float(group["lr"])
                    for group in optimizer.param_groups
                },
                "initial_beta_exact_zero": True,
                "beta_gradient_seen": bool(beta_gradient_seen),
                "beta_moved": bool(beta_moved),
                "tower_a_gradient_after_beta": bool(tower_a_gradient_after_beta),
                "tower_a_projection_gradient_after_beta": bool(projection_gradient_after_beta),
                "burn_in_decoder_parameters_frozen": bool(in_burn_in),
                "burn_in_decoder_eval": bool(in_burn_in),
                "burn_in_towers_trainable": True,
                "burn_in_beta_lr": float(config["fusion_lr"]),
                "scheduler_step_size": SCHEDULER_STEP_SIZE,
                "scheduler_gamma": SCHEDULER_GAMMA,
                "row_permutation": list(order),
                "minibatch_boundaries": [
                    np.asarray(batch, dtype=np.int64).tolist()
                    for batch in actual_batches
                ],
                "residual": residual_epoch_diagnostics(model),
            })
        if not beta_gradient_seen:
            raise CandidateInfeasible("Fusion beta_logit never received a gradient.")
        if beta_moved and not (tower_a_gradient_after_beta and projection_gradient_after_beta):
                raise CandidateInfeasible(
                "Fusion beta moved but live Tower-A/projection gradients were absent."
            )
        metrics = self.evaluate(model, validation_batches or ()) if validation_batches else {}
        return FusionFitResult(
            model=model, condition=condition, seed=int(seed), history=history,
            checkpoints=checkpoints, validation_metrics=metrics,
            initialization=initialization, checkpoint_metrics=checkpoint_metrics,
        )

    def fit_paired_conditions(
        self,
        *,
        config: Mapping[str, Any],
        rolling_train_batches: Sequence[Mapping[str, Any]] | Mapping[str, Any],
        rf_distill_train_batches: Sequence[Mapping[str, Any]] | Mapping[str, Any],
        rolling_validation_batches: Sequence[Mapping[str, Any]] | None,
        rf_distill_validation_batches: Sequence[Mapping[str, Any]] | None,
        seed: int,
        post_burn_in_epochs: int,
        checkpoint_epochs: Iterable[int] = (),
    ) -> tuple[FusionFitResult, FusionFitResult]:
        """Fit both conditions from one direct-equal candidate initialization.

        This compatibility method retains its all-or-nothing return contract.
        Canonical paired orchestration uses ``fit_paired_condition_outcomes`` so
        one condition can terminate scientifically infeasible while the other
        completes from the same paired state and sampler plan.
        """
        outcomes, _initialization = self.fit_paired_condition_outcomes(
            config=config,
            rolling_train_batches=rolling_train_batches,
            rf_distill_train_batches=rf_distill_train_batches,
            rolling_validation_batches=rolling_validation_batches,
            rf_distill_validation_batches=rf_distill_validation_batches,
            seed=seed,
            post_burn_in_epochs=post_burn_in_epochs,
            checkpoint_epochs=checkpoint_epochs,
        )
        failed = [
            condition for condition in ("rolling", "rf_distill")
            if outcomes[condition]["status"] == "scientifically_infeasible"
        ]
        if failed:
            condition = failed[0]
            raise CandidateInfeasible(
                f"Fusion {condition} condition is scientifically infeasible: "
                f"{outcomes[condition]['reason']}"
            )
        return outcomes["rolling"]["result"], outcomes["rf_distill"]["result"]

    def fit_paired_condition_outcomes(
        self,
        *,
        config: Mapping[str, Any],
        rolling_train_batches: Sequence[Mapping[str, Any]] | Mapping[str, Any],
        rf_distill_train_batches: Sequence[Mapping[str, Any]] | Mapping[str, Any],
        rolling_validation_batches: Sequence[Mapping[str, Any]] | None,
        rf_distill_validation_batches: Sequence[Mapping[str, Any]] | None,
        seed: int,
        post_burn_in_epochs: int,
        checkpoint_epochs: Iterable[int] = (),
    ) -> tuple[dict[str, dict[str, Any]], FusionInitialization]:
        """Return terminal outcomes while preserving one paired execution.

        Both condition fits receive deep copies of one initialization object.
        Candidate-local numerical failures are recorded per condition; structural
        artifact failures still propagate immediately.
        """
        rolling_rows = isinstance(rolling_train_batches, Mapping)
        distill_rows = isinstance(rf_distill_train_batches, Mapping)
        if rolling_rows != distill_rows:
            raise ArtifactError("Paired Fusion conditions must use the same row payload form.")
        if rolling_rows:
            rolling_train_batches = dict(rolling_train_batches)
            rf_distill_train_batches = dict(rf_distill_train_batches)
            if "true_log" not in rolling_train_batches or "true_log" not in rf_distill_train_batches:
                raise ArtifactError("Paired Fusion row payloads must contain true_log.")
            sample_count = _row_count(
                rolling_train_batches["true_log"], label="rolling true_log row inventory"
            )
        else:
            rolling_train_batches = tuple(rolling_train_batches)
            rf_distill_train_batches = tuple(rf_distill_train_batches)
            sample_count = len(rolling_train_batches)
        rolling_validation_batches = (
            None if rolling_validation_batches is None else tuple(rolling_validation_batches)
        )
        rf_distill_validation_batches = (
            None if rf_distill_validation_batches is None else tuple(rf_distill_validation_batches)
        )
        total_epochs = int(validate_fusion_parameters(config)["burn_in_epochs"]) + int(
            post_burn_in_epochs
        )
        if sample_count < 1 or (
            rolling_rows and sample_count != _row_count(
                rf_distill_train_batches["true_log"],
                label="rf_distill true_log row inventory",
            )
        ) or (not rolling_rows and len(rolling_train_batches) != len(rf_distill_train_batches)):
            raise ArtifactError("Paired Fusion trajectories have different minibatch inventories.")
        initialization = self.build_paired_initialization(
            config, seed=seed, sample_count=sample_count,
            total_epochs=total_epochs,
        )
        self._validate_paired_batch_universe(rolling_train_batches, rf_distill_train_batches)
        outcomes: dict[str, dict[str, Any]] = {}
        for condition, train_batches, validation_batches in (
            ("rolling", rolling_train_batches, rolling_validation_batches),
            ("rf_distill", rf_distill_train_batches, rf_distill_validation_batches),
        ):
            try:
                result = self.fit(
                    config=config, condition=condition, train_batches=train_batches,
                    validation_batches=validation_batches, seed=seed,
                    post_burn_in_epochs=post_burn_in_epochs,
                    checkpoint_epochs=checkpoint_epochs,
                    initialization=copy.deepcopy(initialization),
                )
            except CandidateInfeasible as exc:
                outcomes[condition] = {
                    "status": "scientifically_infeasible",
                    "reason": str(exc),
                }
            else:
                outcomes[condition] = {"status": "completed", "result": result}

        completed = [
            outcomes[condition]["result"]
            for condition in ("rolling", "rf_distill")
            if outcomes[condition]["status"] == "completed"
        ]
        for result in completed:
            if not states_equal(result.initialization.state, initialization.state):
                raise ArtifactError("Paired Fusion conditions do not share initial tensor state.")
            if result.initialization.sampler_plan != initialization.sampler_plan:
                raise ArtifactError("Paired Fusion conditions do not share sampler plan.")
        return outcomes, initialization

    @staticmethod
    def _validate_paired_batch_universe(
        left_batches: Sequence[Mapping[str, Any]] | Mapping[str, Any],
        right_batches: Sequence[Mapping[str, Any]] | Mapping[str, Any],
    ) -> None:
        fields = (
            "target_year", "source_idx", "destination_idx", "true_log",
            "previous_log", "eligible",
        )
        if isinstance(left_batches, Mapping) and isinstance(right_batches, Mapping):
            pairs = [(left_batches, right_batches)]
        elif not isinstance(left_batches, Mapping) and not isinstance(right_batches, Mapping):
            pairs = list(zip(left_batches, right_batches))
        else:
            raise ArtifactError("Paired Fusion batches have incompatible forms.")
        for index, (left, right) in enumerate(pairs):
            present = [field for field in fields if field in left or field in right]
            for field in present:
                if field not in left or field not in right:
                    raise ArtifactError(f"Paired batch {index} lacks exact field {field}.")
                if not _row_values_equal(left[field], right[field], label=field):
                    raise ArtifactError(f"Paired batch {index} differs in {field}.")

    def evaluate(
        self,
        model: torch.nn.Module,
        batches: Sequence[Mapping[str, Any]],
    ) -> dict[str, float]:
        if not batches:
            return {}
        model.eval()
        predictions, truths = [], []
        with torch.no_grad():
            for item in batches:
                batch = _move_value(dict(item), self.device)
                prediction, _, _ = model(batch)
                reference = torch.as_tensor(
                    batch.get("reference", batch.get("reference_log")),
                    dtype=torch.float32, device=self.device,
                )
                true_log = torch.as_tensor(
                    batch["true_log"], dtype=torch.float32, device=self.device,
                )
                predictions.append((prediction.reshape(-1) + reference.reshape(-1)).cpu().numpy())
                truths.append(true_log.reshape(-1).cpu().numpy())
        return _required_prediction_metrics(
            np.concatenate(predictions), np.concatenate(truths),
        )


def save_fusion_checkpoint(path: Path | str, checkpoint: Mapping[str, Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(checkpoint), destination)


def hpo_diagnostic_row(
    result: FusionFitResult, *, fold_id: str, seed: int,
) -> dict[str, Any]:
    """Translate one canonical fit into the HPO feasibility/score contract."""
    history = result.history
    if not history:
            raise CandidateInfeasible("Fusion HPO trajectory is empty.")
    checkpoint_metrics = {
        int(epoch): dict(values)
        for epoch, values in result.checkpoint_metrics.items()
    }
    if checkpoint_metrics:
        selected_epoch = min(
            checkpoint_metrics,
            key=lambda epoch: (
                float(checkpoint_metrics[epoch].get("validation_log_mae", np.inf)),
                int(epoch),
            ),
        )
        metrics = checkpoint_metrics[selected_epoch]
        checkpoint_selection = {
            "chosen_epoch": int(selected_epoch),
            "candidate_epochs": sorted(checkpoint_metrics),
            "selection_rule": "earliest_near_best_checkpoint",
        }
    else:
        selected_epoch = None
        metrics = result.validation_metrics
        checkpoint_selection = None
    required = {
        "training_loss_finite": all(np.isfinite(item["main_huber_loss"]) for item in history),
        "validation_prediction_finite": bool(metrics) and all(
            np.isfinite(value) for value in metrics.values()
        ),
        "model_state_finite": _finite_model_state(result.model),
        "gradient_state_finite": all(
            bool(item.get("beta_gradient_seen", False)) for item in history
        ),
        "real_reconstruction_finite": bool(metrics)
        and np.isfinite(metrics.get("wape", np.nan)),
        "trajectory_complete": [int(item.get("epoch", 0)) for item in history]
        == list(range(1, len(history) + 1)),
        "selected_epoch": selected_epoch,
        "checkpoint_selection": checkpoint_selection,
        "checkpoint_selected": selected_epoch is not None,
    }
    return {
        "fold_id": str(fold_id),
        "seed": int(seed),
        "wape": float(metrics.get("wape", np.nan)),
        "flow_weighted_log_mae": float(metrics.get("flow_weighted_log_mae", np.nan)),
        **required,
        "burn_in_semantics": {
            "initial_beta_exact_zero": True,
            "beta_gradient_seen": bool(history[-1]["beta_gradient_seen"]),
            "beta_moved": bool(history[-1]["beta_moved"]),
            "tower_a_gradient_after_beta": bool(history[-1]["tower_a_gradient_after_beta"]),
            "tower_a_projection_gradient_after_beta": bool(
                history[-1]["tower_a_projection_gradient_after_beta"]
            ),
        },
    }
