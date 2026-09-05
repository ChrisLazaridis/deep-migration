import numpy as np
import pytest

from Scientific_Protocol.artifacts import ArtifactError, atomic_write_json, sha256_file
from Scientific_Protocol.pairing import PairingLineage, validate_pairing_records


def test_pairing_lineage_is_byte_stable_and_condition_records_match():
    state = {"gate.weight": np.arange(6, dtype=np.float32).reshape(2, 3), "head.bias": np.ones(2)}
    first = PairingLineage.create(state=state, tower_bundle_hash="tower", sampler_plan={"order": [1, 2]}, seed=42, lineage_namespace="fixture")
    second = PairingLineage.create(state=state, tower_bundle_hash="tower", sampler_plan={"order": [1, 2]}, seed=42, lineage_namespace="fixture")
    assert first == second
    validate_pairing_records(first.condition_record("rolling"), first.condition_record("rf_distill"))
    with pytest.raises(ArtifactError):
        validate_pairing_records(first.condition_record("rolling"), dict(first.condition_record("rf_distill"), sampler_plan_hash="bad"))


def test_completion_hash_mismatch_is_detectable(tmp_path):
    path = tmp_path / "artifact.json"
    atomic_write_json(path, {"value": 1})
    marker = path.parent / "COMPLETED.json"
    atomic_write_json(marker, {"completion_status": "completed", "artifact_sha256": "bad"})
    from Scientific_Protocol.artifacts import validate_completed_artifact
    with pytest.raises(ArtifactError):
        validate_completed_artifact(path)
