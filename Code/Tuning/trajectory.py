"""Common trial/checkpoint runner used by every neural Plan-1 tuner."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

import numpy as np

from Scientific_Protocol.artifacts import ArtifactError
from Scientific_Protocol.bootstrap import (
    BootstrapPlan, CheckpointScore, load_or_create_metric_plan, metric_corridor_universe,
    score_checkpoint, select_earliest_bootstrap_2se,
)
from Scientific_Protocol.constants import MODEL_INTERFACE_VERSION, assert_plan1_seed
from Scientific_Protocol.folds import FoldAdapterCapability
from Tuning.stability import InfeasibleTrialError, assert_finite_module_state


@dataclass(frozen=True)
class ValidationTrajectory:
    """Adapter output at one mandatory checkpoint.

    The adapter returns predictions only.  Validation truth is joined by the
    orchestration scorer after this object has crossed the adapter boundary.
    """

    pred_log: np.ndarray
    corridor_ids: tuple[str, ...]
    checkpoint_sha256: str
    diagnostics: Mapping[str, Any] | None = None
    checkpoint_state: Mapping[str, Any] | None = None


class TrajectoryAdapter(Protocol):
    interface_version: str

    def fit_trajectory(self, fold: FoldAdapterCapability, *, config: Mapping[str, Any], model_seed: int,
                       checkpoint_epochs: Sequence[int]) -> Mapping[int, ValidationTrajectory]: ...


@dataclass(frozen=True)
class NeuralTrialResult:
    scores: tuple[CheckpointScore, ...]
    checkpoint_selection: Any
    full_trajectory_complete: bool
    model_seed: int
    checkpoint_states: Mapping[int, Mapping[str, Any]] | None = None
    checkpoint_diagnostics: Mapping[int, Mapping[str, Any]] | None = None
    validation_predictions: Mapping[int, np.ndarray] | None = None
    validation_corridor_ids: Mapping[int, tuple[str, ...]] | None = None
    bootstrap_plan: BootstrapPlan | None = None


@dataclass(frozen=True)
class FixedBudgetFitResult:
    """One fresh fixed-budget fit used by final/rolling evaluation.

    This result deliberately contains no scorer, bootstrap plan, or selected
    checkpoint.  The sole checkpoint is the requested terminal epoch.
    """

    epoch_budget: int
    model_seed: int
    checkpoint_state: Mapping[str, Any]
    prediction: np.ndarray
    corridor_ids: tuple[str, ...]
    checkpoint_sha256: str
    diagnostics: Mapping[str, Any]


def run_fixed_budget_fit(
    adapter: TrajectoryAdapter,
    fold: FoldAdapterCapability,
    *,
    config: Mapping[str, Any],
    model_seed: int,
    epoch_budget: int,
    enforce_plan1_seed: bool = False,
) -> FixedBudgetFitResult:
    """Fit from scratch for exactly ``epoch_budget`` epochs.

    Outer evaluation must not inherit HPO checkpoint selection or touch target
    truth during fitting.  ``fit_trajectory`` supplies only model state and a
    prediction; scoring remains the caller's post-prediction responsibility.
    """
    if enforce_plan1_seed:
        assert_plan1_seed(model_seed)
    if getattr(adapter, "interface_version", MODEL_INTERFACE_VERSION) != MODEL_INTERFACE_VERSION:
        raise ArtifactError("Trajectory adapter interface version mismatch.")
    budget = int(epoch_budget)
    if budget < 1 or budget != epoch_budget:
        raise ArtifactError("Fixed-budget epoch budget must be a positive integer.")
    trajectories = adapter.fit_trajectory(
        fold,
        config=dict(config),
        model_seed=int(model_seed),
        checkpoint_epochs=(budget,),
    )
    if set(trajectories) != {budget}:
        raise ArtifactError("Adapter did not emit exactly the fixed-budget trajectory.")
    trajectory = trajectories[budget]
    if trajectory.checkpoint_state is None:
        raise InfeasibleTrialError("incomplete_checkpoint", {"epoch": budget})
    state = dict(trajectory.checkpoint_state)
    assert_finite_module_state(state, label=f"fixed_budget_epoch_{budget}")
    prediction = np.asarray(trajectory.pred_log, dtype=np.float64).copy()
    required = np.asarray(fold.prediction.prediction_eligible, dtype=bool)
    if prediction.shape != required.shape:
        raise ArtifactError("Fixed-budget prediction is not aligned with the inference universe.")
    if not np.all(np.isfinite(prediction[required])):
        raise InfeasibleTrialError(
            "nonfinite_validation_prediction",
            {"epoch": budget, "required_prediction_count": int(np.count_nonzero(required))},
        )
    return FixedBudgetFitResult(
        epoch_budget=budget,
        model_seed=int(model_seed),
        checkpoint_state=state,
        prediction=prediction,
        corridor_ids=tuple(trajectory.corridor_ids),
        checkpoint_sha256=str(trajectory.checkpoint_sha256),
        diagnostics=dict(trajectory.diagnostics or {}),
    )


def run_neural_trial(adapter: TrajectoryAdapter, fold: FoldAdapterCapability, *, config: Mapping[str, Any], model_seed: int,
                     checkpoint_epochs: Sequence[int], bootstrap_plan: BootstrapPlan | None, scorer: Any,
                     bootstrap_plan_root: Path | str | None = None,
                     enforce_plan1_seed: bool = True) -> NeuralTrialResult:
    if enforce_plan1_seed:
        assert_plan1_seed(model_seed)
    if getattr(adapter, "interface_version", MODEL_INTERFACE_VERSION) != MODEL_INTERFACE_VERSION:
        raise ArtifactError("Trajectory adapter interface version mismatch.")
    if tuple(sorted(checkpoint_epochs)) != tuple(dict.fromkeys(checkpoint_epochs)):
        raise ArtifactError("Checkpoint epochs must be sorted and unique.")
    trajectories = adapter.fit_trajectory(
        fold, config=dict(config), model_seed=int(model_seed), checkpoint_epochs=tuple(checkpoint_epochs)
    )
    expected = set(int(epoch) for epoch in checkpoint_epochs)
    if set(trajectories) != expected:
        raise ArtifactError("Adapter did not emit every mandatory checkpoint trajectory.")
    scores = []
    canonical_plan = bootstrap_plan
    for epoch in sorted(expected):
        trajectory = trajectories[epoch]
        if trajectory.checkpoint_state is None:
            raise InfeasibleTrialError("incomplete_checkpoint", {"epoch": int(epoch)})
        assert_finite_module_state(
            trajectory.checkpoint_state, label=f"checkpoint_epoch_{int(epoch)}"
        )
        prediction_matrix = np.asarray(trajectory.pred_log, dtype=np.float64)
        if bool(getattr(adapter, "requires_finite_validation_predictions", False)):
            required = np.asarray(fold.prediction.prediction_eligible, dtype=bool)
            if prediction_matrix.shape != required.shape:
                raise ArtifactError(
                    "Tower-A/B validation prediction has the wrong prediction-eligible shape."
                )
            nonfinite_count = int(np.count_nonzero(~np.isfinite(prediction_matrix[required])))
            if nonfinite_count:
                raise InfeasibleTrialError(
                    "nonfinite_validation_prediction",
                    {
                        "fold_id": getattr(fold, "fold_id", None),
                        "nonfinite_required_prediction_count": nonfinite_count,
                        "required_prediction_count": int(np.count_nonzero(required)),
                    },
                )
        scoring = scorer.score(prediction_matrix)
        rows, cols = np.where(scoring.metric_eligible)
        truth = np.log1p(scoring.raw_targets[rows, cols])
        prediction = prediction_matrix[rows, cols]
        corridors = metric_corridor_universe(scoring)
        if canonical_plan is None:
            canonical_plan = load_or_create_metric_plan(
                scoring, fold_id=fold.fold_id, root=bootstrap_plan_root,
            )
        if (
            tuple(canonical_plan.ordered_corridors) != corridors
            or canonical_plan.validation_fold not in {"", fold.fold_id}
            or canonical_plan.metric_universe_row_count not in {0, len(corridors)}
        ):
            raise ArtifactError(
                "Bootstrap plan universe does not equal the scorer's metric-eligible universe."
            )
        checkpoint_score = score_checkpoint(
            epoch, prediction, truth, corridors, plan=canonical_plan,
            eligible=None, ledger_hash=trajectory.checkpoint_sha256,
        )
        if not np.isfinite(checkpoint_score.point_log_mae):
            raise InfeasibleTrialError(
                "nonfinite_validation_loss", {"epoch": int(epoch)}
            )
        scores.append(checkpoint_score)
    scores = tuple(scores)
    if canonical_plan is None:
        raise ArtifactError("Neural trial did not establish a canonical bootstrap plan.")
    return NeuralTrialResult(
        scores, select_earliest_bootstrap_2se(scores), True, int(model_seed),
        checkpoint_states={int(epoch): dict(trajectories[epoch].checkpoint_state or {}) for epoch in expected},
        checkpoint_diagnostics={
            int(epoch): dict(trajectories[epoch].diagnostics or {}) for epoch in expected
        },
        validation_predictions={
            int(epoch): np.asarray(trajectories[epoch].pred_log, dtype=np.float64).copy()
            for epoch in expected
        },
        validation_corridor_ids={
            int(epoch): tuple(trajectories[epoch].corridor_ids) for epoch in expected
        },
        bootstrap_plan=canonical_plan,
    )
