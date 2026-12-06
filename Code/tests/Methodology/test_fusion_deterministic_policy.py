from __future__ import annotations

import os

import pytest
import torch

from Scientific_Protocol.methodology_artifacts import ArtifactError
from Training.deterministic_runtime import (
    EXPECTED_CUBLAS_WORKSPACE_CONFIG,
    torch_determinism_policy,
)
from Training.final_trainers.towers import set_final_seed
from Training import fusion_trainer
from Training.fusion_trainer import FusionTrainer, isolated_rng
from Tuning.orchestration import default_configuration


def test_fusion_hpo_and_final_training_request_the_same_torch_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", EXPECTED_CUBLAS_WORKSPACE_CONFIG)
    with isolated_rng(42):
        hpo_policy = torch_determinism_policy()
    set_final_seed(101, device="cpu")
    final_policy = torch_determinism_policy()

    assert hpo_policy == final_policy
    assert hpo_policy["deterministic_algorithms"] is True
    assert hpo_policy["cudnn_deterministic"] is True
    assert hpo_policy["cudnn_benchmark"] is False


def test_final_seed_validation_remains_separate_from_fusion_hpo_seeds() -> None:
    with pytest.raises(ArtifactError, match="non-final seed"):
        set_final_seed(42)


def test_fusion_rejects_missing_cublas_policy_before_cuda_rng_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed_workspace_values: list[str | None] = []
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    monkeypatch.setattr(fusion_trainer.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        fusion_trainer.torch.cuda,
        "get_rng_state_all",
        lambda: observed_workspace_values.append(
            os.environ.get("CUBLAS_WORKSPACE_CONFIG")
        ) or [],
    )
    monkeypatch.setattr(fusion_trainer.torch.cuda, "set_rng_state_all", lambda _states: None)
    monkeypatch.setattr(fusion_trainer.torch.cuda, "manual_seed_all", lambda _seed: None)

    with pytest.raises(ArtifactError, match="CUBLAS_WORKSPACE_CONFIG"):
        with isolated_rng(42, require_cuda_workspace=True):
            pass

    assert observed_workspace_values == []


def test_fusion_trainer_configures_runtime_before_factory_model_creation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The trainer sets deterministic CUDA policy before creating a model.

    Args:
        monkeypatch: Pytest environment patcher used to set the workspace policy.
    """
    observed_workspace_values: list[str | None] = []
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", EXPECTED_CUBLAS_WORKSPACE_CONFIG)

    class ProbeModel(torch.nn.Module):
        """Minimal model used to observe deterministic factory timing."""

        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(()))

    def factory(_config, _condition, _knockout=None) -> ProbeModel:
        observed_workspace_values.append(os.environ.get("CUBLAS_WORKSPACE_CONFIG"))
        return ProbeModel()

    trainer = FusionTrainer(factory)
    trainer.new_model(default_configuration("fusion"), "rolling")

    assert observed_workspace_values == [EXPECTED_CUBLAS_WORKSPACE_CONFIG]
