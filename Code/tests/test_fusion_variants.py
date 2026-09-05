"""Focused protocol tests for explicit Fusion variants and RF distillation."""

from __future__ import annotations

import numpy as np
import torch


from Models.fusion_parliament import (
    ValidationMetricAccumulator,
    build_rf_teacher_residuals,
    fusion_objective_targets,
    fusion_reference_and_prob_features,
    masked_rf_distillation_loss,
)
from project_paths import (
    FUSION_VARIANTS,
    fusion_cagrad_task_count,
)


def test_selection_log_mae_is_global_reconstructed_metric_and_partition_invariant():
    pred_residual = torch.tensor([0.30, -0.50, 0.20, 1.10, -0.20])
    reference = torch.tensor([1.00, 2.00, 0.50, 1.50, 0.80])
    true_log = torch.tensor([1.10, 1.10, 0.90, 2.40, 0.20])
    previous_log = torch.tensor([0.80, 1.00, 0.40, 1.20, 0.10])

    whole = ValidationMetricAccumulator()
    whole.update(pred_residual, reference, true_log, previous_log)

    partitioned = ValidationMetricAccumulator()
    partitioned.update(pred_residual[:2], reference[:2], true_log[:2], previous_log[:2])
    partitioned.update(pred_residual[2:], reference[2:], true_log[2:], previous_log[2:])

    expected = torch.abs(reference + pred_residual - true_log).sum().item() / len(true_log)
    assert np.isclose(whole.as_dict()["selection_log_mae"], expected)
    assert whole.as_dict() == partitioned.as_dict()


def test_rf_distill_uses_same_rolling_reference_and_ground_truth_targets_as_rolling():
    rolling_reference = torch.tensor(2.25)
    no_reference, no_features = fusion_reference_and_prob_features(
        "rolling", rolling_reference_log=rolling_reference
    )
    kd_reference, kd_features = fusion_reference_and_prob_features(
        "rf_distill", rolling_reference_log=rolling_reference
    )
    assert torch.equal(kd_reference, no_reference)
    assert torch.equal(kd_features, no_features)
    assert torch.equal(kd_features, torch.tensor([2.25, 0.0, 2.25, 2.25]))

    pred = torch.tensor([0.2, -0.1])
    target = torch.tensor([0.3, 0.4])
    true_log = torch.tensor([2.55, 2.65])
    previous_log = torch.tensor([1.2, 1.5])
    no_targets = fusion_objective_targets(
        pred, target, true_log, torch.tensor([2.25, 2.25]), previous_log, variant="rolling"
    )
    kd_targets = fusion_objective_targets(
        pred, target, true_log, torch.tensor([2.25, 2.25]), previous_log, variant="rf_distill"
    )
    for observed, expected in zip(kd_targets, no_targets):
        assert torch.equal(observed, expected)


def test_rf_teacher_requires_generated_and_fitted_masks_without_zero_targets():
    teacher_log = np.array([10.0, 0.0, 30.0], dtype=np.float32)
    rolling_reference = np.array([6.0, 7.0, 8.0], dtype=np.float32)
    generated = np.array([True, False, True])
    fitted = np.array([True, False, False])

    residual, available = build_rf_teacher_residuals(
        teacher_log, rolling_reference, generated, fitted,
    )
    np.testing.assert_array_equal(available, np.array([True, False, False]))
    assert residual[0] == 4.0
    assert np.isnan(residual[1])
    assert np.isnan(residual[2])

    kd = masked_rf_distillation_loss(
        torch.tensor([4.0, 100.0, -100.0]),
        torch.tensor(residual),
        torch.tensor(available),
        kd_lambda=0.1,
    )
    assert kd is not None and kd.item() == 0.0
    assert masked_rf_distillation_loss(
        torch.tensor([1.0]), torch.tensor([float("nan")]), torch.tensor([False]), kd_lambda=0.1
    ) is None


def test_two_condition_cagrad_counts_are_exact():
    assert FUSION_VARIANTS == ("rolling", "rf_distill")
    assert fusion_cagrad_task_count("rolling") == 7
    assert fusion_cagrad_task_count("rf_distill") == 8
    assert fusion_cagrad_task_count("rf_distill", kd_available=False) == 7
