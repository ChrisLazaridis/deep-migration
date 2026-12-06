"""Canonical Fusion parameters, optimizer ownership, and HPO scoring."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch

from Scientific_Protocol.methodology_artifacts import ArtifactError


BETA_MAX_VALUES = (0.05, 0.10, 0.20, 0.50)
TOWER_LR_RANGE = (1e-5, 3e-4)
FUSION_LR_RANGE = (3e-4, 3e-3)
HEAD_GEOMETRIES = (
    "64x32", "64x64", "128x32", "128x64", "128x128",
    "256x32", "256x64", "256x128",
)
GATE_WIDTHS = (8, 16, 32)
BURN_IN_EPOCHS = (25, 50, 75, 100)

# This mapping is the only canonical Fusion search-space declaration.
FUSION_SEARCH_SPACE: dict[str, dict[str, Any]] = {
    "gate_width": {"kind": "categorical", "values": GATE_WIDTHS},
    "head_geometry": {"kind": "categorical", "values": HEAD_GEOMETRIES},
    "head_dropout": {"kind": "float", "low": 0.10, "high": 0.40, "log": False},
    "weight_decay": {"kind": "float", "low": 1e-7, "high": 1e-4, "log": True},
    "cagrad_alpha": {"kind": "float", "low": 0.20, "high": 0.80, "log": False},
    "entropy_coefficient": {"kind": "float", "low": 0.00, "high": 0.03, "log": False},
    "auxiliary_absolute_log_coefficient": {
        "kind": "float", "low": 0.03, "high": 0.30, "log": True,
    },
    "burn_in_epochs": {"kind": "categorical", "values": BURN_IN_EPOCHS},
    "kd_coefficient": {"kind": "float", "low": 0.10, "high": 0.70, "log": False},
    "tower_a_lr": {"kind": "float", "low": 1e-5, "high": 3e-4, "log": True},
    "tower_b_lr": {"kind": "float", "low": 1e-5, "high": 3e-4, "log": True},
    "tower_c_lr": {"kind": "float", "low": 1e-5, "high": 3e-4, "log": True},
    "fusion_lr": {"kind": "float", "low": 3e-4, "high": 3e-3, "log": True},
    "beta_max": {"kind": "categorical", "values": BETA_MAX_VALUES},
}

_RETIRED_FUSION_KEYS = frozenset({"head_lr", "encoder_finetune_lr"})
_REQUIRED_FUSION_KEYS = frozenset(FUSION_SEARCH_SPACE)
_OPTIMIZER_DEFAULTS: dict[str, Any] = {
    "gate_width": 8,
    "head_geometry": "64x32",
    "head_dropout": 0.1,
    "burn_in_epochs": 25,
}


def _derived_head_geometry(value: Mapping[str, Any]) -> dict[str, Any]:
    geometry = value.get("head_geometry")
    if not isinstance(geometry, str) or geometry not in HEAD_GEOMETRIES:
        raise ArtifactError(
            f"Fusion head_geometry must be one of {HEAD_GEOMETRIES}; got {geometry!r}."
        )
    first, second = geometry.split("x", 1)
    result = {"head_1": int(first), "head_2": int(second)}
    for name, expected in result.items():
        if name in value and int(value[name]) != expected:
            raise ArtifactError(f"{name} contradicts head_geometry={geometry!r}.")
    return result


def validate_fusion_parameters(
    parameters: Mapping[str, Any], *, require_complete: bool = True,
) -> dict[str, Any]:
    """Validate one complete selected Fusion configuration.

    ``require_complete=False`` exists only for low-level fixture optimizers;
    HPO candidates and selected configurations always use the strict default.
    """
    if not isinstance(parameters, Mapping):
        raise ArtifactError("Fusion parameters must be a mapping.")
    retired = sorted(_RETIRED_FUSION_KEYS & set(parameters))
    if retired:
        raise ArtifactError(f"Retired Fusion-v1 parameters are forbidden: {retired}.")
    value = dict(parameters)
    if require_complete:
        missing = sorted(_REQUIRED_FUSION_KEYS - set(value))
        if missing:
            raise ArtifactError(f"Fusion configuration lacks: {missing}")
    else:
        for name, default in _OPTIMIZER_DEFAULTS.items():
            value.setdefault(name, default)
    if "head_geometry" in value:
        value.update(_derived_head_geometry(value))
    for name in ("tower_a_lr", "tower_b_lr", "tower_c_lr"):
        if name in value:
            lr = float(value[name])
            if not TOWER_LR_RANGE[0] <= lr <= TOWER_LR_RANGE[1]:
                raise ArtifactError(f"{name} is outside the approved log range.")
    if "fusion_lr" in value:
        fusion_lr = float(value["fusion_lr"])
        if not FUSION_LR_RANGE[0] <= fusion_lr <= FUSION_LR_RANGE[1]:
            raise ArtifactError("fusion_lr is outside the approved log range.")
    if "beta_max" in value and float(value["beta_max"]) not in BETA_MAX_VALUES:
        raise ArtifactError("beta_max is outside the canonical categorical space.")
    if "gate_width" in value and int(value["gate_width"]) not in GATE_WIDTHS:
        raise ArtifactError("gate_width is outside the canonical categorical space.")
    if "burn_in_epochs" in value and int(value["burn_in_epochs"]) not in BURN_IN_EPOCHS:
        raise ArtifactError("burn_in_epochs is outside the canonical burn-in calendar.")
    for name in (
        "head_dropout", "weight_decay", "cagrad_alpha", "entropy_coefficient",
        "auxiliary_absolute_log_coefficient", "kd_coefficient",
    ):
        if name not in value:
            continue
        spec = FUSION_SEARCH_SPACE[name]
        number = float(value[name])
        if not float(spec["low"]) <= number <= float(spec["high"]):
            raise ArtifactError(f"{name} is outside the canonical Fusion range.")
    return value


def optimizer_fixture_parameters(parameters: Mapping[str, Any]) -> dict[str, Any]:
    """Complete low-level optimizer fixtures without weakening selection checks."""
    return validate_fusion_parameters(parameters, require_complete=False)


def fusion_parameter_groups(
    model: torch.nn.Module, parameters: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Build exhaustive optimizer groups for the towers present in a fit.

    Args:
        model: Full or structurally ablated Fusion model.
        parameters: Validated per-tower and Fusion learning rates.

    Returns:
        Disjoint parameter groups covering every trainable model parameter.

    Raises:
        ArtifactError: If a group is empty, duplicated, or incomplete.
    """
    # 1. Keep disabled tower modules and their optimizer slots out of the fit.
    config = optimizer_fixture_parameters(parameters)
    groups = []
    for family in model.active_towers:
        groups.append({
            "name": family,
            "params": list(getattr(model, family).parameters()),
            "lr": float(config[f"{family}_lr"]),
        })
    fusion_modules = [model.head, model.auxiliary_head, model.fusion_norm_a, model.tower_a_projection]
    if hasattr(model, "gate"):
        fusion_modules.append(model.gate)
    fusion_modules.extend(
        getattr(model, f"fusion_norm_{family[-1]}")
        for family in model.active_towers if family != "tower_a"
    )
    groups.append({
        "name": "fusion",
        "params": [model.beta_logit, *(
            parameter for module in fusion_modules for parameter in module.parameters()
        )],
        "lr": float(config["fusion_lr"]),
    })

    # 2. Verify each model parameter has one optimizer owner.
    seen: set[int] = set()
    owned: set[int] = set()
    for group in groups:
        if not group["params"]:
            raise ArtifactError(f"Fusion optimizer group {group['name']} is empty.")
        for parameter in group["params"]:
            if id(parameter) in seen:
                raise ArtifactError("Fusion optimizer parameter appears in more than one group.")
            seen.add(id(parameter))
            owned.add(id(parameter))
            parameter.requires_grad_(True)
    intended = {id(parameter) for parameter in model.parameters()}
    if owned != intended:
        missing = len(intended - owned)
        extra = len(owned - intended)
        raise ArtifactError(
            f"Fusion optimizer parameter ownership is incomplete (missing={missing}, extra={extra})."
        )
    model.set_beta_max(float(config["beta_max"]))
    return groups


def build_fusion_optimizer(
    model: torch.nn.Module, parameters: Mapping[str, Any],
) -> torch.optim.Optimizer:
    config = optimizer_fixture_parameters(parameters)
    return torch.optim.Adam(
        fusion_parameter_groups(model, config),
        weight_decay=float(config["weight_decay"]),
    )


def suggest_fusion_parameters(trial: Any, *, condition: str) -> dict[str, Any]:
    """Suggest one candidate through the canonical Optuna trial interface."""
    if condition not in {"rolling", "rf_distill"}:
        raise ArtifactError(f"Unknown Fusion HPO condition: {condition}")

    def categorical(name: str, values: Sequence[Any]) -> Any:
        return trial.suggest_categorical(name, list(values))

    def floating(name: str, low: float, high: float, *, log: bool = False) -> float:
        return float(trial.suggest_float(name, float(low), float(high), log=log))

    geometry = str(categorical("head_geometry", HEAD_GEOMETRIES))
    head_1, head_2 = (int(item) for item in geometry.split("x"))
    return {
        "gate_width": int(categorical("gate_width", GATE_WIDTHS)),
        "head_geometry": geometry,
        "head_1": head_1,
        "head_2": head_2,
        "head_dropout": floating("head_dropout", 0.10, 0.40),
        "weight_decay": floating("weight_decay", 1e-7, 1e-4, log=True),
        "cagrad_alpha": floating("cagrad_alpha", 0.20, 0.80),
        "entropy_coefficient": floating("entropy_coefficient", 0.00, 0.03),
        "auxiliary_absolute_log_coefficient": floating(
            "auxiliary_absolute_log_coefficient", 0.03, 0.30, log=True,
        ),
        "burn_in_epochs": int(categorical("burn_in_epochs", BURN_IN_EPOCHS)),
        "kd_coefficient": floating("kd_coefficient", 0.10, 0.70),
        "tower_a_lr": floating("tower_a_lr", *TOWER_LR_RANGE, log=True),
        "tower_b_lr": floating("tower_b_lr", *TOWER_LR_RANGE, log=True),
        "tower_c_lr": floating("tower_c_lr", *TOWER_LR_RANGE, log=True),
        "fusion_lr": floating("fusion_lr", *FUSION_LR_RANGE, log=True),
        "beta_max": float(categorical("beta_max", BETA_MAX_VALUES)),
    }


def residual_epoch_diagnostics(model: torch.nn.Module) -> dict[str, float]:
    diagnostics = getattr(model, "last_residual_diagnostics", None)
    if not isinstance(diagnostics, Mapping):
        raise ArtifactError("Fusion has no residual diagnostic from this epoch.")
    value = {name: float(item) for name, item in diagnostics.items()}
    if value["max_contribution_ratio"] > value["beta_max"] + max(1e-6, value["beta_max"] * 1e-5):
        raise ArtifactError("Recorded Tower-A contribution exceeds beta_max.")
    return value


@dataclass(frozen=True)
class FusionHPOScore:
    candidate_id: str
    score: float
    worst_wape: float
    mean_flow_weighted_log_mae: float
    worst_flow_weighted_log_mae: float
    complexity: float
    trial_order: int


def _required_coverage(
    rows: Sequence[Mapping[str, Any]], *, required_folds: Iterable[str], required_seeds: Iterable[int],
) -> None:
    folds = tuple(str(fold) for fold in required_folds)
    seeds = tuple(int(seed) for seed in required_seeds)
    expected = [(fold, seed) for fold in folds for seed in seeds]
    observed = [
        (str(row.get("fold_id")), int(row.get("seed", -1)))
        for row in rows
    ]
    if Counter(observed) != Counter(expected) or len(observed) != len(expected):
        raise ArtifactError(
            "Fusion candidate must contain exactly one row for every required fold/seed pair."
        )


def score_fusion_candidate(
    *,
    candidate_id: str,
    rows: Sequence[Mapping[str, Any]],
    required_folds: Iterable[str],
    required_seeds: Iterable[int],
    complexity: float,
    trial_order: int,
    expected_parameters: Mapping[str, Any] | None = None,
) -> FusionHPOScore | None:
    """Score feasible real-space trajectories with frozen deterministic ties."""
    _required_coverage(rows, required_folds=required_folds, required_seeds=required_seeds)
    required_finite = (
        "training_loss_finite", "validation_prediction_finite", "model_state_finite",
        "gradient_state_finite", "real_reconstruction_finite", "trajectory_complete",
    )
    if any(
        row.get("status") in {"failed", "numerical_divergence", "infeasible", "diverged"}
        or bool(row.get("numerical_divergence", False))
        or any(not bool(row.get(name, False)) for name in required_finite)
        for row in rows
    ):
        return None
    if expected_parameters is not None:
        for row in rows:
            used = row.get("configuration_used")
            if used is not None and dict(used) != dict(expected_parameters):
                raise ArtifactError(
                    "Fusion candidate configuration differs from its Optuna trial."
                )
    try:
        wape = np.asarray([float(row["wape"]) for row in rows], dtype=np.float64)
        weighted_log_mae = np.asarray(
            [float(row["flow_weighted_log_mae"]) for row in rows], dtype=np.float64
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ArtifactError("Fusion HPO result lacks numeric WAPE/log-MAE diagnostics.") from exc
    if not (np.all(np.isfinite(wape)) and np.all(np.isfinite(weighted_log_mae))):
        return None
    return FusionHPOScore(
        candidate_id=str(candidate_id),
        score=float(wape.mean() + 0.5 * wape.std(ddof=0)),
        worst_wape=float(wape.max()),
        mean_flow_weighted_log_mae=float(weighted_log_mae.mean()),
        worst_flow_weighted_log_mae=float(weighted_log_mae.max()),
        complexity=float(complexity),
        trial_order=int(trial_order),
    )


def select_fusion_candidate(scores: Sequence[FusionHPOScore]) -> FusionHPOScore:
    if not scores:
        raise ArtifactError("No numerically feasible Fusion candidate exists.")
    # Exact frozen order: stability score, worst WAPE, mean/worst weighted
    # log-MAE, deterministic complexity, then trial order.
    return min(
        scores,
        key=lambda value: (
            value.score,
            value.worst_wape,
            value.mean_flow_weighted_log_mae,
            value.worst_flow_weighted_log_mae,
            value.complexity,
            value.trial_order,
        ),
    )
