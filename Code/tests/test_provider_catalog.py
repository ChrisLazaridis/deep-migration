from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from Scientific_Protocol.methodology_artifacts import ArtifactError
from Training.providers import (
    OECDCutoffProvider, SyntheticCutoffProvider, load_source_availability_catalog,
    validate_provider_payload,
)
from Tuning.families import PROVIDER_FAMILIES, required_sources_for_family
from Tuning.runners import _family_objects


def _catalog() -> dict:
    path = Path(__file__).resolve().parents[1] / "configs" / "source_availability_catalog.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_catalog_has_only_explicit_safe_or_blocked_records():
    records = load_source_availability_catalog()
    assert records
    safe = {record.source_name for record in records if record.proven_cutoff_safe}
    assert safe == {record.source_name for record in records}
    assert {
        record.availability_class for record in records
    } >= {"retrospective_fixed_snapshot_cutoff_safe", "proven_static_cutoff_invariant"}
    assert all(record.availability_class != "unresolved_blocked" for record in records)
    assert all({
        "source_location", "availability_evidence", "approval_reference",
        "approved_by", "approved_at_utc",
    } <= set(record.to_dict()) for record in records)


def test_retrospective_approval_does_not_require_publication_vintage_fields():
    catalog = _catalog()
    record = next(
        value for value in catalog["sources"]
        if value["source_name"] == "gravity_dataset_C_annual"
    )
    assert record["classification"] == "retrospective_fixed_snapshot_cutoff_safe"
    assert "publication-vintage" in record["reason"] or "publication" in record["reason"]


def test_approved_source_contract_rejects_missing_or_invalid_static_artifact(tmp_path: Path):
    catalog = _catalog()
    for record in catalog["sources"]:
        if record["source_name"] == "gravity_geo_matrix":
            record["source_location"] = "bad_geo.csv"
    path = tmp_path / "availability.json"
    path.write_text(json.dumps(catalog), encoding="utf-8")
    bad = tmp_path / "bad_geo.csv"
    bad.write_text("source_iso,target_iso\nAAA,BBB\n", encoding="utf-8")
    provider = OECDCutoffProvider(tmp_path, catalog_path=path)
    with pytest.raises(ArtifactError, match="required columns"):
        provider._assert_approved_source_files_present("tower_a")
    bad.unlink()
    provider = OECDCutoffProvider(tmp_path, catalog_path=path)
    with pytest.raises(ArtifactError, match="missing its physical file"):
        provider._assert_approved_source_files_present("tower_a")


def test_unresolved_causal_source_still_blocks_its_family(tmp_path: Path):
    catalog = _catalog()
    for record in catalog["sources"]:
        if record["source_name"] == "gravity_culture_religion":
            record.update({
                "status": "unresolved",
                "scientifically_approved": False,
                "availability_evidence": "",
                "approval_reference": "",
                "approved_by": "",
                "approved_at_utc": "",
                "classification": "unresolved_blocked",
            })
    path = tmp_path / "availability.json"
    path.write_text(json.dumps(catalog), encoding="utf-8")
    provider = OECDCutoffProvider(tmp_path, catalog_path=path)
    with pytest.raises(ArtifactError, match="retrospective cutoff-safe availability"):
        provider.assert_cutoff_safe(family="tower_b", cutoff_year=2018)


def test_catalog_approval_is_configuration_only(tmp_path: Path):
    catalog = _catalog()
    for record in catalog["sources"]:
        record.update({
            "status": "approved",
            "scientifically_approved": True,
            "availability_evidence": "archived release calendar",
            "approval_reference": "doi:example",
            "approved_by": "scientific-review",
            "approved_at_utc": "2026-08-10T00:00:00Z",
            "classification": "historical_annual_proven_causal_cutoff",
        })
    path = tmp_path / "availability.json"
    path.write_text(json.dumps(catalog), encoding="utf-8")
    assert all(record.proven_cutoff_safe for record in load_source_availability_catalog(path))


@pytest.mark.parametrize(
    ("family", "source"),
    (
        ("tower_a", "gravity_geo_matrix"),
        ("tower_c", "gravity_geo_matrix"),
        ("minakawa_ggae_gravity", "gravity_geo_matrix"),
        ("minakawa_mlp_paper", "gravity_geo_matrix"),
    ),
)
def test_geo_matrix_dependencies_match_feature_construction(family: str, source: str):
    assert source in required_sources_for_family(family)
    if family == "tower_a":
        assert "gravity_resistance_static" not in required_sources_for_family(family)


def test_component_packaging_covers_every_family_without_executables():
    matrix = np.ones((2, 2), dtype=np.float64)
    training = SimpleNamespace(
        years=(2015, 2016), raw_targets=np.stack([matrix, matrix]),
        observed_mask=np.stack([matrix.astype(bool), matrix.astype(bool)]),
        finite_state=np.stack([matrix, matrix]), training_edge_mask=matrix.astype(bool),
        node_labels=("AAA", "BBB"),
    )
    prediction = SimpleNamespace(
        target_year=2017, previous_year=2016, state_before=matrix,
        prediction_eligible=matrix.astype(bool), node_labels=("AAA", "BBB"),
    )
    capability = SimpleNamespace(
        fold_id="fold_2017", training=training, prediction=prediction,
        fold_manifest=SimpleNamespace(to_dict=lambda: {"fold_id": "fold_2017"}),
    )
    snapshot = SimpleNamespace(
        x=matrix, edge_index=np.array([[0], [1]]), edge_attr=np.ones((1, 2)), year=2016,
    )
    feature = SimpleNamespace(
        feature_hash="a" * 64, years=(2015, 2016, 2017), provenance={},
        tower_a_snapshots=(snapshot,),
        tower_b={"x_econ": matrix, "x_conf": matrix, "x_soc": matrix},
        tower_c_static=np.ones((2, 2, 2)), tower_c_dynamic=np.ones((2, 2, 3, 2)),
        rf_train_x=np.ones((2, 1)), rf_train_y=np.ones(2), rf_train_years=np.array([2015, 2016]),
        rf_validation_x=np.ones((2, 1)), rf_validation_pairs=np.array([[0, 1], [1, 0]]),
        minakawa_variant_node_features={key: np.ones((3, 2, 1)) for key in ("ggae_gravity", "mlp_paper", "mlp_rich")},
        minakawa_variant_edge_features={key: np.ones((3, 2, 2, 1)) for key in ("ggae_gravity", "mlp_paper", "mlp_rich")},
    )
    components = OECDCutoffProvider("unused")._components(capability, feature)
    assert set(components) == set(PROVIDER_FAMILIES)
    assert all(component["status"] == "ready" for component in components.values())
    assert components["deterministic_baselines"]["state_history"].shape == (2, 2, 2)
    assert {
        "snapshots", "x_econ", "x_conf", "x_soc", "static", "dynamic",
        "train_x", "train_y", "train_years", "validation_x", "validation_pairs",
    } <= set(components["fusion"])


def test_runner_reconstructs_non_fusion_bundle_from_provider_arrays():
    matrix = np.ones((2, 2), dtype=np.float64)
    component = {
        "status": "ready",
        "fold_id": "fold_2017",
        "fold_manifest": {"fold_id": "fold_2017"},
        "feature_identity": {
            "feature_hash": "fixture_feature_hash", "scope_mode": "development",
        },
        "private_state_applied": False,
        "training": {
            "years": (2015, 2016),
            "raw_targets": np.stack([matrix, matrix]),
            "observed_mask": np.stack([matrix.astype(bool), matrix.astype(bool)]),
            "finite_state": np.stack([matrix, matrix]),
            "training_edge_mask": matrix.astype(bool),
            "node_labels": ("AAA", "BBB"),
        },
        "prediction": {
            "target_year": 2017,
            "previous_year": 2016,
            "state_before": matrix,
            "prediction_eligible": np.array([[False, True], [True, False]]),
            "node_labels": ("AAA", "BBB"),
        },
        "scoring": {
            "validation_year": 2017,
            "raw_targets": matrix,
            "observed_mask": matrix.astype(bool),
            "metric_eligible": np.array([[False, True], [True, False]]),
        },
        "state_history": np.stack([matrix, matrix]),
    }

    features, capability, scorer = _family_objects(component, "deterministic_baselines")

    assert features.feature_hash == "fixture_feature_hash"
    assert capability.fold_id == "fold_2017"
    assert scorer.score(np.zeros_like(matrix)).validation_year == 2017


@pytest.mark.parametrize(
    ("family", "field"),
    (
        ("tower_a", "snapshots"),
        ("tower_b", "x_econ"),
        ("tower_c", "static"),
        ("random_forest", "train_x"),
        ("minakawa_ggae_gravity", "node_features"),
        ("minakawa_mlp_paper", "node_features"),
        ("minakawa_mlp_rich", "node_features"),
        ("fusion", "snapshots"),
        ("gm_large", "training_panel"),
        ("deterministic_baselines", "state_history"),
    ),
)
def test_runner_rejects_missing_family_specific_payload_fields(family: str, field: str):
    payload = validate_provider_payload(
        SyntheticCutoffProvider(), family=family,
        train_cutoff_year=1997, validation_year=1998, phase="rolling",
    )
    component = dict(payload["components"][family])
    component.pop(field)

    with pytest.raises(ArtifactError, match="required fields"):
        _family_objects(component, family)
