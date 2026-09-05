from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from build_data import _stage_root, _validate_graph_contract
from Scientific_Protocol.artifacts import ArtifactError
from project_paths import (
    DATA_DIR,
    GRAVITY_CSV_DIR,
    GRAVITY_RAW_DIR,
    GRAPH_DATA_DIR,
    ISO_LOOKUP_PATH,
    PROJECT_ROOT,
    configured_temporary_root,
)


def test_canonical_data_paths_and_graph_contract():
    assert PROJECT_ROOT == Path(__file__).resolve().parents[2]
    assert DATA_DIR == PROJECT_ROOT / "Data"
    assert ISO_LOOKUP_PATH == DATA_DIR / "Iso_code_lookup.csv"
    assert GRAPH_DATA_DIR == PROJECT_ROOT / "Code" / "Graph_data"
    assert GRAVITY_RAW_DIR == DATA_DIR / "Gravity" / "raw_downloads"
    assert GRAVITY_CSV_DIR == PROJECT_ROOT / "Code" / "Gravity" / "csvs"
    assert not (PROJECT_ROOT / "Code" / "Temporal_Migration_Network_Creator_OECD.py").exists()

    result = _validate_graph_contract(GRAPH_DATA_DIR)
    assert result["file_count"] == 89
    assert (result["node_count"], result["destination_count"], result["corridor_count"]) == (
        221,
        38,
        8360,
    )
    assert result["causal_cutoffs"] == list(range(1995, 2019))


def test_data_relocations_preserve_serving_bytes_and_approval_statuses():
    def sha256(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    assert sha256(ISO_LOOKUP_PATH) == "9fbeebdcc2a88d5a5df8fc9a1b5f17547fda7667916cb91bd1f012336e2ead21"
    assert sha256(GRAVITY_RAW_DIR / "UCDP/organizedviolencecy_v25_1.csv") == "38d8f78630528d8f8da1a7bffeb027bb99ecc9690a74b46607e18f75900c5fc0"
    expected_serving = {
        "gravity_dataset_C_annual.csv": "53ad0e36dcaec79e4dd3e3fc5f3768d597610ec17d32fc8fdbd0dac41d4f6f5d",
        "gravity_culture_religion.csv": "1e2b15d8dfbb55db70d020f272abf4cbf07ffbab26920fe2b67c7d6cb9190e8c",
        "gravity_geo_matrix.csv": "7fcff4847af74c1e49dbe5456dff5e3f5c97df9e01be7f6ee127996c347fba95",
        "gravity_resistance_static.csv": "741d7bebf934803f9fdba4124fcf7f40c872adc345855d996799dee6554b4fdf",
        "gravity_policy_dynamic.csv": "f3e9583ea8add851e102e0ac10d20f521bc063d666b867a9861c1fc03353368f",
    }
    assert {
        name: sha256(GRAVITY_CSV_DIR / name) for name in expected_serving
    } == expected_serving

    catalog = json.loads(
        (PROJECT_ROOT / "Code/configs/source_availability_catalog.json").read_text(
            encoding="utf-8"
        )
    )
    statuses = {
        record["source_name"]: (
            record["status"],
            record["scientifically_approved"],
            record["classification"],
            record["approval_reference"],
            record["approved_by"],
        )
        for record in catalog["sources"]
    }
    assert statuses == {
        "bilateral_target_flows": ("approved", True, "historical_annual_proven_causal_cutoff", "repository graph-artifact contract", "methodology review"),
        "tower_a_snapshots_and_centralities": ("approved", True, "historical_annual_proven_causal_cutoff", "repository graph-artifact contract", "methodology review"),
        "gravity_dataset_C_annual": ("approved", True, "retrospective_fixed_snapshot_cutoff_safe", "retrospective source audit 2026-08-12", "methodology review"),
        "UCDP_conflict": ("approved", True, "retrospective_fixed_snapshot_cutoff_safe", "retrospective source audit 2026-08-12", "methodology review"),
        "gravity_culture_religion": ("approved", True, "retrospective_fixed_snapshot_cutoff_safe", "religion causality audit 2026-08-12", "methodology review"),
        "gravity_geo_matrix": ("approved", True, "proven_static_cutoff_invariant", "retrospective source audit 2026-08-12", "methodology review"),
        "gravity_resistance_static": ("approved", True, "proven_static_cutoff_invariant", "retrospective source audit 2026-08-12", "methodology review"),
        "gravity_policy_dynamic": ("approved", True, "retrospective_fixed_snapshot_cutoff_safe", "retrospective source audit 2026-08-12", "methodology review"),
        "OECD_Stocks": ("approved", True, "retrospective_fixed_snapshot_cutoff_safe", "retrospective source audit 2026-08-12", "methodology review"),
        "RF_comparison_features": ("approved", True, "historical_annual_proven_causal_cutoff", "Scientific_Protocol.features.build_rf_feature_rows", "methodology review"),
    }


def test_temporary_root_contract_is_portable_and_fail_closed(tmp_path, monkeypatch):
    preferred = tmp_path / "preferred"
    fallback = tmp_path / "fallback"
    monkeypatch.setenv("OECD_MIGRATION_TMP_ROOT", str(preferred))
    monkeypatch.setenv("TMPDIR", str(fallback))
    assert configured_temporary_root() == preferred.resolve()

    monkeypatch.delenv("OECD_MIGRATION_TMP_ROOT")
    assert configured_temporary_root() == fallback.resolve()
    with pytest.raises(ArtifactError, match="configured temporary root"):
        _stage_root(tmp_path / "outside", "test")
