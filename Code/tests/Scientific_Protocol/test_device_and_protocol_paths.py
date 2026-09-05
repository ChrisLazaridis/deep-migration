from pathlib import Path

import pytest

from Scientific_Protocol.artifacts import ArtifactError, sha256_file
from Scientific_Protocol.device import resolve_execution_device
from Scientific_Protocol.manifest import (
    validate_protocol_manifest,
    write_protocol_manifest,
)
from Scientific_Protocol.protocol_paths import (
    resolve_protocol_artifact,
    store_protocol_artifact,
)


def test_device_contract_fails_closed_and_rf_is_cpu(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    with pytest.raises(ArtifactError, match="unavailable"):
        resolve_execution_device("tower_a", "cuda:0")
    with pytest.raises(ArtifactError, match="CPU-only"):
        resolve_execution_device("random_forest", "cuda:0")
    record = resolve_execution_device("random_forest", "cpu")
    assert record.resolved_device == "cpu"


def test_cuda_contract_accepts_only_one_logical_cuda_zero(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    record = resolve_execution_device("tower_b", "cuda")
    assert record.resolved_device == "cuda:0"
    with pytest.raises(ArtifactError, match="logical cuda:0"):
        resolve_execution_device("tower_b", "cuda:1")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    with pytest.raises(ArtifactError, match="exactly one"):
        resolve_execution_device("tower_b", "cuda:0")


def test_adapter_dispatch_propagates_neural_device_and_forces_rf_cpu(monkeypatch):
    import Tuning.orchestration as orchestration

    captured = {}

    def fake_neural(features, *, device):
        captured["neural"] = device
        return object()

    def fake_rf(features, *, device):
        captured["rf"] = device
        return object()

    monkeypatch.setattr(orchestration, "TowerAAdapter", fake_neural)
    monkeypatch.setattr(orchestration, "RandomForestAdapter", fake_rf)
    orchestration.adapter_for("tower_a", object(), device="cuda:0")
    orchestration.adapter_for("random_forest", object(), device="cuda:0")
    assert captured == {"neural": "cuda:0", "rf": "cpu"}


def test_protocol_relative_paths_survive_cwd_change(tmp_path, monkeypatch):
    launch_dir = tmp_path / "launch"
    other_dir = tmp_path / "other"
    launch_dir.mkdir()
    other_dir.mkdir()
    monkeypatch.chdir(launch_dir)
    protocol_root = Path("relative-output")
    manifest = write_protocol_manifest(
        protocol_root, source_tree_hash="tree", node_universe_hash="nodes"
    )
    resolved_root = protocol_root.resolve()
    artifact = resolved_root / "studies/tower_a/selected.pt"
    artifact.parent.mkdir(parents=True)
    artifact.write_bytes(b"selected")
    stored = store_protocol_artifact(resolved_root, artifact)
    assert stored == "studies/tower_a/selected.pt"

    monkeypatch.chdir(other_dir)
    assert validate_protocol_manifest(manifest)["protocol_root"] == str(resolved_root)
    assert resolve_protocol_artifact(
        resolved_root, stored, expected_sha256=sha256_file(artifact)
    ) == artifact


def test_protocol_paths_reject_escape_legacy_and_hash_mismatch(tmp_path):
    root = tmp_path / "run"
    root.mkdir()
    outside = tmp_path / "outside.pt"
    outside.write_bytes(b"x")
    with pytest.raises(ArtifactError, match="outside"):
        store_protocol_artifact(root, outside)
    with pytest.raises(ArtifactError, match="traversal"):
        resolve_protocol_artifact(root, "../outside.pt")
    legacy = root / "Weights/Towers/model.pt"
    legacy.parent.mkdir(parents=True)
    legacy.write_bytes(b"x")
    with pytest.raises(ArtifactError, match="legacy"):
        store_protocol_artifact(root, legacy)
    artifact = root / "studies/rf/model.pt"
    artifact.parent.mkdir(parents=True)
    artifact.write_bytes(b"x")
    with pytest.raises(ArtifactError, match="hash"):
        resolve_protocol_artifact(root, "studies/rf/model.pt", expected_sha256="0" * 64)
