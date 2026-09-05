from __future__ import annotations

import json
from pathlib import Path

import pytest

from Scientific_Protocol.artifacts import ArtifactError
from Scientific_Protocol.final_fixtures import FIXTURE_SCHEMA_VERSION, run_bounded_final_smoke, write_fixture_record
from Scientific_Protocol.final_intake import validate_plan1_inputs
from Scientific_Protocol.final_paths import FinalRunLayout
from Scientific_Protocol.fusion_initialization import (
    build_initialization_record,
    load_initialization,
    validate_pair_lineage,
    write_initialization,
)


def test_bounded_final_smoke_is_fixture_only(tmp_path):
    result = run_bounded_final_smoke(tmp_path)
    assert result["test_fixture"] is True
    assert result["production_eligible"] is False
    assert result["fixture_schema_version"] == FIXTURE_SCHEMA_VERSION
    assert result["rolling_epochs"] == 1
    assert result["rf_distill_epochs"] == 1
    assert result["separate_checkpoints"] is True
    assert result["production_completed_marker"] is False


def test_fixture_record_carries_nonproduction_contract(tmp_path):
    path = write_fixture_record(tmp_path / "fixture.json", {"kind": "selection"})
    payload = json.loads(path.read_text())
    assert payload["test_fixture"] is True
    assert payload["production_eligible"] is False
    assert (tmp_path / "COMPLETED.json").exists()


def test_abandoned_plan1_run_is_rejected_before_any_output(tmp_path):
    # The repository's abandoned run is checked by name, with no mutation.
    root = tmp_path / "plan1_oecd_pretest_prod_20260724"
    root.mkdir()
    with pytest.raises(ArtifactError, match="abandoned"):
        validate_plan1_inputs(root)


def test_final_paths_reject_escape_and_legacy_paths(tmp_path):
    layout = FinalRunLayout.from_roots(
        weights_root=tmp_path / "weights", results_root=tmp_path / "results", final_run_id="run_v1"
    )
    with pytest.raises(ArtifactError):
        layout.owned_weights_path("../outside/model.pt")
    with pytest.raises(ArtifactError):
        layout.owned_results_path("Grid_Search/model.json")


def test_initialization_roundtrip_and_lineage(tmp_path):
    import torch

    model = torch.nn.Linear(2, 1)
    record = build_initialization_record(
        seed=101, state=model.state_dict(), tower_bundle_hash="tower",
        sampler_plan={"epoch_1": [1, 0]}, randomness_plan={"seed": 101},
        lineage_namespace="test",
    )
    write_initialization(tmp_path, record)
    loaded = load_initialization(tmp_path)
    assert loaded["initial_student_state_hash"] == record["initial_student_state_hash"]
    assert loaded["sampler_plan_hash"] == record["sampler_plan_hash"]
    validate_pair_lineage(
        {**loaded, "condition": "rolling", "pairing_validation_status": "validated"},
        {**loaded, "condition": "rf_distill", "pairing_validation_status": "validated"},
    )


def test_initialization_rejects_changed_sampler(tmp_path):
    import torch

    model = torch.nn.Linear(2, 1)
    record = build_initialization_record(
        seed=101, state=model.state_dict(), tower_bundle_hash="tower",
        sampler_plan={"epoch_1": [1, 0]}, randomness_plan={"seed": 101},
        lineage_namespace="test",
    )
    write_initialization(tmp_path, record)
    sampler = tmp_path / "sampler_plan.json"
    sampler.write_text('{"epoch_1":[0,1]}')
    with pytest.raises(ArtifactError):
        load_initialization(tmp_path)

