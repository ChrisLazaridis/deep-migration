from __future__ import annotations

import pytest

from Comparison.contracts import parent_fusion_identities
from Evaluation.deterministic_baselines import build_baseline_spec
from Evaluation.evaluation_roster import (
    build_evaluation_roster,
    validate_evaluation_roster,
)
from Evaluation import runtime_compatibility
from Scientific_Protocol.artifacts import ArtifactError
from Training.run_final_training import resolve_final_device


def _learned_entries():
    return [
        {
            "model_identity": identity.key,
            "artifact_owner": "plan2",
            "family": identity.family,
            "condition": identity.condition,
            "seed": identity.seed,
            "seed_invariant": False,
            "checkpoint_sha256": "a" * 64,
            "completion_status": "completed",
            "production_eligible": True,
        }
        for identity in parent_fusion_identities()
    ]


def test_evaluation_roster_requires_principal_learned_models_and_exact_baselines():
    spec = build_baseline_spec()
    roster = build_evaluation_roster(
        learned_registry={"entries": _learned_entries()},
        learned_registry_sha256="b" * 64,
        baseline_spec=spec,
    )
    assert roster["learned_model_count"] == 10
    assert roster["deterministic_baseline_count"] == 8
    assert len(roster["entries"]) == 18
    assert validate_evaluation_roster(roster, baseline_spec=spec) == roster
    with pytest.raises(ArtifactError, match="required principal"):
        build_evaluation_roster(
            learned_registry={"entries": _learned_entries()[1:]},
            learned_registry_sha256="b" * 64,
            baseline_spec=spec,
        )


def test_runtime_patch_drift_is_warned_but_missing_library_fails(monkeypatch):
    frozen_code = {"components": {"metric": {"sha256": "a" * 64}}}
    base = {
        "python": "3.10.1",
        "numpy": "2.0.1",
        "pandas": "2.2.1",
        "scikit_learn": "1.5.1",
        "pytorch": "2.4.1",
        "cuda_runtime": "12.1.1",
        "torch_geometric": None,
        "libmtl": None,
        "joblib": "1.4.1",
        "parquet_engine": {"name": "pyarrow", "version": "16.1.0"},
        "python_abi": "cpython-310",
    }
    current = {**base, "python": "3.10.9", "numpy": "2.0.5"}
    monkeypatch.setattr(runtime_compatibility, "build_plan3_code_dependency_manifest", lambda: frozen_code)
    monkeypatch.setattr(runtime_compatibility, "build_plan3_environment_identity", lambda: current)
    monkeypatch.setattr(
        runtime_compatibility,
        "plan3_component_hash",
        lambda manifest, component: manifest["components"][component]["sha256"],
    )
    _, _, warnings = runtime_compatibility.validate_runtime_compatibility(
        frozen_manifest=frozen_code,
        frozen_environment=base,
        required_components=("metric",),
    )
    assert {warning["field"] for warning in warnings} == {"python", "numpy"}
    monkeypatch.setattr(
        runtime_compatibility,
        "build_plan3_environment_identity",
        lambda: {**current, "numpy": None},
    )
    with pytest.raises(ArtifactError, match="missing"):
        runtime_compatibility.validate_runtime_compatibility(
            frozen_manifest=frozen_code,
            frozen_environment=base,
            required_components=("metric",),
        )


def test_final_device_accepts_multiple_visible_logical_devices(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: "other-gpu")
    record = resolve_final_device("cuda")
    assert record.resolved_device == "cuda:0"
    assert record.cuda_device_count == 2
    assert record.cuda_device_name == "other-gpu"
