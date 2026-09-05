"""Regression tests for active uniform RF distillation and its diagnostics."""
from __future__ import annotations

import torch


from Models.fusion_parliament import masked_rf_distillation_loss
from project_paths import FUSION_VARIANTS, fusion_cagrad_task_count


def test_active_variants_and_uniform_rf_paths_are_exact():
    assert tuple(FUSION_VARIANTS) == ("rolling", "rf_distill")
    assert fusion_cagrad_task_count("rolling") == 7
    assert fusion_cagrad_task_count("rf_distill", kd_available=True) == 8
    assert fusion_cagrad_task_count("rf_distill", kd_available=False) == 7


def test_uniform_masked_kd_excludes_unavailable_nan_teacher_rows():
    loss = masked_rf_distillation_loss(
        torch.tensor([2.0, -999.0]), torch.tensor([2.0, float("nan")]), torch.tensor([True, False]), kd_lambda=0.1
    )
    assert loss is not None and loss.item() == 0.0
    assert masked_rf_distillation_loss(torch.tensor([1.0]), torch.tensor([float("nan")]), torch.tensor([False]), kd_lambda=0.1) is None
