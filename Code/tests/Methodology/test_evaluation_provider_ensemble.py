from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from Scientific_Protocol.methodology_artifacts import ArtifactError
from Training.methodology_device import resolve_device
from Evaluation.canonical_finalization import (
    build_secondary_ensemble_ledgers,
    finalize_evaluation,
    validate_exact_scored_observation_universe,
)
from Training.providers import (
    OECD_SOURCE_AVAILABILITY,
    require_cutoff_safe_production_provider,
)


def _ledger(years=(2019, 2020)):
    rows = []
    for year in years:
        for source, destination in ((0, 1), (1, 0)):
            true = float(year - 2010 + source + destination)
            rows.append({
                "target_year": year,
                "source_idx": source,
                "destination_idx": destination,
                "corridor": f"{source}_{destination}",
                "true_flow": true,
                "predicted_flow": true + 0.5,
                "true_log": np.log1p(true),
                "predicted_log": np.log1p(true + 0.5),
                "previous_log": np.log1p(true - 0.25),
            })
    return pd.DataFrame(rows)


def test_paired_rows_with_same_corridors_but_different_year_coverage_rejected():
    left = _ledger((2019, 2020))
    right = _ledger((2019,))
    with pytest.raises(ArtifactError, match="universes differ"):
        validate_exact_scored_observation_universe(left, right)


def test_vectorized_statistics_is_called_for_finalization_and_reuses_pair_draws():
    left = _ledger()
    right = left.copy()
    right["predicted_flow"] += 0.2
    right["predicted_log"] = np.log1p(right["predicted_flow"])
    result = finalize_evaluation(
        ledgers={"left": left, "right": right}, surge_threshold=0.35,
        bootstrap_seed=314159, bootstrap_repetitions=5,
        paired_model_pairs=[("left", "right")], stats_n_jobs=2,
        model_metadata={
            "left": {"family": "fusion", "role": "principal", "condition": "rolling"},
            "right": {"family": "fusion", "role": "principal", "condition": "rf_distill"},
        },
    )
    assert set(result["global_metrics"]) == {"left", "right"}
    assert len(result["paired_comparisons"]) == 1
    assert result["paired_comparisons"][0]["count_matrix_shape"] == [5, 2]
    assert "WAPE" in result["paired_comparisons"][0]["metrics"]


def test_secondary_ensemble_requires_all_five_constituents():
    ledgers = {seed: _ledger() for seed in (101, 202, 303, 404)}
    with pytest.raises(ArtifactError, match="ordinary constituents"):
        build_secondary_ensemble_ledgers(ledgers)
    ensemble, inventory = build_secondary_ensemble_ledgers(
        ledgers, divergent_seeds=[505]
    )
    assert ensemble is None
    assert inventory["reason"] == "not_constructed_constituent_divergence"
    assert inventory["divergent_seeds"] == [505]
    ledgers[505] = _ledger()
    ensemble, inventory = build_secondary_ensemble_ledgers(ledgers)
    assert ensemble is not None
    assert inventory["constituent_count"] == 5
    assert inventory["primary_result"] is False


def test_oecd_production_provider_uses_retrospective_table_and_table_is_explicit():
    assert {record.source_name for record in OECD_SOURCE_AVAILABILITY} >= {
        "gravity_dataset_C_annual", "UCDP_conflict", "OECD_Stocks",
    }
    assert require_cutoff_safe_production_provider("unused") is None


def test_cuda_resolution_has_no_exactly_one_visible_device_policy(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    resolved = resolve_device("cuda:0")
    assert resolved["resolved"] == "cuda:0"
    assert resolved["cuda_available"] is True
