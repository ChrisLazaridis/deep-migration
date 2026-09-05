from __future__ import annotations

import multiprocessing as mp
from pathlib import Path

import pandas as pd
import pytest

from Scientific_Protocol.methodology_artifacts import ArtifactError


def test_religion_loader_does_not_backfill_before_first_observation(tmp_path, monkeypatch):
    from Gravity import downloader

    raw = tmp_path / "raw"
    output = tmp_path / "output"
    raw.mkdir()
    output.mkdir()
    pd.DataFrame(
        [
            {"name": "AAA", "year": 2000, "chrstgen": 80, "judgen": 20},
            {"name": "AAA", "year": 2002, "chrstgen": 60, "judgen": 40},
        ]
    ).to_csv(raw / "WRP_national.csv", index=False)

    monkeypatch.setattr(downloader, "RAW_DIR", raw)
    monkeypatch.setattr(downloader, "CSV_DIR", output)
    monkeypatch.setattr(downloader, "get_iso_mapping", lambda: {})

    downloader.process_cow_religion(["AAA"])
    result = pd.read_csv(output / "gravity_culture_religion.csv")
    by_year = result.set_index("year")

    # 1990 predates the first observation and must remain unavailable.  2001
    # is safely forward-filled from 2000; later years use the last known value.
    assert pd.isna(by_year.loc[1990, "pct_christian"])
    assert by_year.loc[2001, "pct_christian"] == 0.8
    assert by_year.loc[2002, "pct_christian"] == 0.6
    assert by_year.loc[2024, "pct_christian"] == 0.6


def test_religion_mapping_retains_nauru_and_kosovo_with_current_wb_names(tmp_path, monkeypatch):
    from Gravity import downloader

    raw = tmp_path / "raw"
    output = tmp_path / "output"
    raw.mkdir()
    output.mkdir()
    pd.DataFrame(
        [
            {"name": "NAU", "year": 2000, "chrstgen": 80, "judgen": 0},
            {"name": "NAU", "year": 2005, "chrstgen": 70, "judgen": 0},
            {"name": "KOS", "year": 2010, "chrstgen": 10, "islmgen": 90},
        ]
    ).to_csv(raw / "WRP_national.csv", index=False)

    monkeypatch.setattr(downloader, "RAW_DIR", raw)
    monkeypatch.setattr(downloader, "CSV_DIR", output)
    monkeypatch.setattr(
        downloader,
        "get_iso_mapping",
        lambda: {"Naoero": "NRU", "Kosovo": "XKX"},
    )

    downloader.process_cow_religion(["NRU", "XKX"])
    result = pd.read_csv(output / "gravity_culture_religion.csv")

    assert set(result["iso3"]) == {"NRU", "XKX"}
    assert result.groupby("iso3").size().to_dict() == {"NRU": 35, "XKX": 35}
    by_key = result.set_index(["iso3", "year"])
    assert pd.isna(by_key.loc[("NRU", 1995), "pct_christian"])
    assert by_key.loc[("NRU", 2001), "pct_christian"] == 1.0
    assert pd.isna(by_key.loc[("XKX", 2005), "pct_muslim"])
    assert by_key.loc[("XKX", 2010), "pct_muslim"] == 0.9


def _write_registry_entry(path, family, ready):
    from Tuning.selection_registry import selection_record, write_selection_registry

    ready.wait()
    write_selection_registry(
        path,
        run_id="concurrency-test",
        selections={
            family: selection_record(
                family=family,
                parameters={"value": family},
                final_epoch_budget=None if family == "random_forest" else 1,
            )
        },
    )


def test_selection_registry_merges_concurrent_hpo_writes(tmp_path):
    from Tuning.selection_registry import load_selection_registry

    path = tmp_path / "selection_registry.json"
    ready = mp.Event()
    workers = [
        mp.Process(target=_write_registry_entry, args=(path, "tower_a", ready)),
        mp.Process(target=_write_registry_entry, args=(path, "tower_b", ready)),
    ]
    for worker in workers:
        worker.start()
    ready.set()
    for worker in workers:
        worker.join(timeout=30)
        assert worker.exitcode == 0

    registry = load_selection_registry(path)
    assert set(registry["selections"]) == {"tower_a", "tower_b"}


def test_selection_registry_rejects_cross_run_merge(tmp_path):
    from Tuning.selection_registry import (
        load_selection_registry,
        selection_record,
        write_selection_registry,
    )

    path = tmp_path / "selection_registry.json"
    write_selection_registry(
        path,
        run_id="run-a",
        selections={"tower_a": selection_record(
            family="tower_a", parameters={"value": "a"}, final_epoch_budget=1,
        )},
    )
    before = path.read_bytes()

    with pytest.raises(ArtifactError, match="belongs to run_id"):
        write_selection_registry(
            path,
            run_id="run-b",
            selections={"tower_b": selection_record(
                family="tower_b", parameters={"value": "b"}, final_epoch_budget=1,
            )},
        )

    assert path.read_bytes() == before
    with pytest.raises(ArtifactError, match="does not match expected"):
        load_selection_registry(path, expected_run_id="run-b")


def test_stock_future_columns_are_masked_before_interpolation(monkeypatch):
    from Gravity import get

    index = pd.MultiIndex.from_tuples(
        [("AAA", "BBB")], names=["origin_iso", "dest_iso"]
    )
    monkeypatch.setattr(
        get,
        "_OECD_STOCKS_CACHE",
        pd.DataFrame([[1.0, float("nan"), 3.0]], index=index, columns=[1995, 1996, 1997]),
    )

    matrix = get.get_migration_stock_matrix(["AAA", "BBB"], year=1996, as_of_year=1996)

    # Without the future-column mask, interpolation would use the 1997 value
    # and return 2.0 for 1996. Causal masking leaves the last known value 1.0.
    assert matrix[0, 1] == 1.0


def test_versioned_religion_artifact_has_no_pre_observation_model_values():
    root = Path(__file__).resolve().parents[2]
    artifact = pd.read_csv(root / "Code/Gravity/csvs/gravity_culture_religion.csv")
    features = [column for column in artifact.columns if column not in {"iso3", "year"}]
    first_observation = {"KIR": 2000, "NRU": 2000, "TLS": 2005, "TON": 2000, "TUV": 2000}

    assert "XKX" in set(artifact["iso3"])
    for iso, first_year in first_observation.items():
        pre = artifact.loc[
            artifact["iso3"].eq(iso)
            & artifact["year"].between(1995, first_year - 1),
            features,
        ]
        assert pre.notna().sum().sum() == 0
