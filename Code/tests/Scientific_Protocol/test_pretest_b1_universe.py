from pathlib import Path

import numpy as np
import pandas as pd

from Scientific_Protocol.pretest_b1 import (
    derive_pretest_universe,
    materialize_pretest_extract,
)
from Scientific_Protocol.scoped_data import ScopedRepository
from build_data import (
    write_causal_masks_from_pretest_extract,
)


REPO_ROOT = Path(__file__).resolve().parents[3]


def _write_mixed_fixture(path):
    rows = [
        {
            "REF_AREA": "BBB",
            "CITIZENSHIP": "AAA",
            "MEASURE": "B11",
            "UNIT_MEASURE": "PS",
            "UNIT_MULT": 0,
            "TIME_PERIOD": 2018,
            "OBS_VALUE": 5,
        },
        {
            "REF_AREA": "CRI",
            "CITIZENSHIP": "W",
            "MEASURE": "B11",
            "UNIT_MEASURE": "PS",
            "UNIT_MULT": 0,
            "TIME_PERIOD": 2015,
            "OBS_VALUE": 10,
        },
        {
            "REF_AREA": "DDD",
            "CITIZENSHIP": "AAA",
            "MEASURE": "B11",
            "UNIT_MEASURE": "PS",
            "UNIT_MULT": 0,
            "TIME_PERIOD": 2019,
            "OBS_VALUE": 99,
        },
    ]
    pd.DataFrame(rows).to_csv(path, index=False)


def test_world_total_reporter_is_destination_only_and_never_activates_corridors(
    tmp_path,
):
    mixed = tmp_path / "mixed.csv"
    _write_mixed_fixture(mixed)
    metadata = tmp_path / "iso.csv"
    metadata.write_text(
        "Alpha-3 code\nAAA\nBBB\nCRI\nDDD\n", encoding="utf-8"
    )
    frozen = materialize_pretest_extract(mixed, tmp_path / "frozen")
    universe = derive_pretest_universe(frozen, metadata)

    assert "CRI" in universe["destination_labels"]
    assert universe["destination_provenance"]["CRI"] == "world_total_only"
    assert "DDD" not in universe["destination_labels"]
    assert "W" not in universe["node_labels"]
    cri = universe["node_labels"].index("CRI")
    assert universe["mask"][:, cri].sum() == len(universe["node_labels"]) - 1

    masks = write_causal_masks_from_pretest_extract(
        frozen_root=frozen,
        static_metadata=metadata,
        graph_dir=tmp_path / "graph",
        output_root=tmp_path / "graph" / "causal_masks_v1",
        cutoffs=(2015, 2018),
    )
    for year in (2015, 2018):
        training = np.load(
            tmp_path
            / "graph"
            / "causal_masks_v1"
            / "training"
            / f"training_edge_mask_{year}.npy"
        )
        reporting = np.load(
            tmp_path
            / "graph"
            / "causal_masks_v1"
            / "reporting"
            / f"reporting_expectation_mask_{year}.npy"
        )
        assert not training[:, cri].any()
        assert not reporting[:, cri].any()
    assert masks["source_kind"] == "pretest_b1_identifier_inventory"


def test_production_pretest_extract_reproduces_locked_universe(tmp_path):
    frozen = materialize_pretest_extract(
        REPO_ROOT / "Data" / "OECD.csv", tmp_path / "frozen"
    )
    universe = derive_pretest_universe(
        frozen, REPO_ROOT / "Data" / "Iso_code_lookup.csv"
    )
    assert (
        universe["node_count"],
        universe["destination_count"],
        universe["corridor_count"],
    ) == (221, 38, 8360)
    assert universe["destination_provenance"]["CRI"] == "world_total_only"
    assert universe["post_2018_access_proof"]["outer_test_rows_present"] is False


def test_published_production_universe_and_masks_are_exactly_hash_linked(
    monkeypatch,
):
    graph_dir = REPO_ROOT / "Code" / "Graph_data"
    original_load = np.load

    def reject_legacy(path, *args, **kwargs):
        assert Path(path).name != "training_edge_mask.npy"
        return original_load(path, *args, **kwargs)

    monkeypatch.setattr(np, "load", reject_legacy)
    repository = ScopedRepository(graph_dir)
    assert repository.node_universe.source_kind == "pretest_b1_identifier_inventory"
    assert repository.node_universe.max_source_year == 2018
    manifest = repository._causal_mask_manifest
    assert manifest["node_universe_hash"] == repository.node_universe.provenance_hash
    assert (
        manifest["inference_universe_hash"]
        == __import__("json").loads(
            (graph_dir / "inference_universe_manifest.json").read_text()
        )["inference_universe_hash"]
    )
    assert max(map(int, manifest["supported_cutoff_years"])) == 2018
    assert not list((graph_dir / "causal_masks_v1").rglob("*2019*.npy"))
    cri = repository.node_universe.labels.index("CRI")
    for year in range(1995, 2019):
        assert not repository.load_causal_mask("training", year)[:, cri].any()
        assert not repository.load_causal_mask("reporting", year)[:, cri].any()


def test_plan1_consumers_do_not_reference_mixed_oecd_source():
    consumers = (
        REPO_ROOT / "Code" / "Tuning" / "run_hpo.py",
        REPO_ROOT / "Code" / "Tuning" / "run_fusion_hpo.py",
        REPO_ROOT / "Code" / "Tuning" / "generate_rf_teacher_ledger.py",
        REPO_ROOT / "Code" / "Tuning" / "orchestration.py",
        REPO_ROOT / "Code" / "Scientific_Protocol" / "scoped_data.py",
    )
    for path in consumers:
        source = path.read_text(encoding="utf-8")
        assert "Data/OECD.csv" not in source
        assert "INPUT_CSV" not in source
