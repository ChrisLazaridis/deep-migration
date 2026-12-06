"""Canonical Fusion parameters, optimizer ownership, and HPO scoring."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch

from Scientific_Protocol.constants import LOCKED_SEARCH_SPACES
from Scientific_Protocol.fusion_parameters import normalize_fusion_parameters
from Scientific_Protocol.methodology_artifacts import ArtifactError
from Tuning.search_spaces import suggest_parameters


FUSION_SEARCH_SPACE = LOCKED_SEARCH_SPACES["fusion"]
_OPTIMIZER_DEFAULTS: dict[str, Any] = {
    "head_geometry": "64x32",
    "head_dropout": 0.1,
    "burn_in_epochs": 25,
}


def validate_fusion_parameters(
    parameters: Mapping[str, Any], *, require_complete: bool = True,
) -> dict[str, Any]:
    """Validate settings shared by concatenation Fusion fits and HPO.

    Args:
        parameters: Model architecture and training settings from a selection.
        require_complete: Require every sampled field. Low-level optimizer
            fixtures may supply only the settings they use.

    Returns:
        Validated settings with the derived head widths.

    Raises:
        ArtifactError: If a required field is missing, retired, or out of range.
    """
    # 1. Complete low-level fixtures before normalizing the shared schema.
    if not isinstance(parameters, Mapping):
        raise ArtifactError("Fusion parameters must be a mapping.")
    if require_complete:
        missing = sorted(FUSION_SEARCH_SPACE.keys() - parameters.keys())
        if missing:
            raise ArtifactError(f"Fusion configuration lacks: {missing}")
        values = normalize_fusion_parameters(parameters)
    else:
        values = normalize_fusion_parameters({**_OPTIMIZER_DEFAULTS, **parameters})

    # 2. Compare sampled values to the same distributions used by Optuna.
    for name in FUSION_SEARCH_SPACE.keys() & values.keys():
        spec = FUSION_SEARCH_SPACE[name]
        if spec["kind"] == "categorical":
            valid = values[name] in spec["values"]
        else:
            valid = type(values[name]) in (int, float) and spec["low"] <= values[name] <= spec["high"]
        if not valid:
            raise ArtifactError(f"{name} is outside the canonical Fusion range.")
    return values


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
    fusion_modules = [model.head]
    if model.use_auxiliary_mse:
        fusion_modules.append(model.auxiliary_head)
    fusion_modules.extend(
        getattr(model, f"fusion_norm_{family[-1]}") for family in model.active_towers
    )
    groups.append({
        "name": "fusion",
        "params": [parameter for module in fusion_modules for parameter in module.parameters()],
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
    """Sample one configuration shared by the two Fusion conditions.

    Args:
        trial: Optuna trial exposing categorical and float sampling methods.
        condition: Either ``rolling`` or ``rf_distill``.

    Returns:
        The sampled concatenation Fusion settings and derived head widths.

    Raises:
        ArtifactError: If the Fusion condition or sampled parameters are invalid.
    """
    if condition not in {"rolling", "rf_distill"}:
        raise ArtifactError(f"Unknown Fusion HPO condition: {condition}")
    return validate_fusion_parameters(suggest_parameters(trial, "fusion"))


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
