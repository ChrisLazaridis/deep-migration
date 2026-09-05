from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from Evaluation.flow import canonical_log_to_flow
from Scientific_Protocol.artifacts import ArtifactError
from Scientific_Protocol.bootstrap import (
    BootstrapPlan,
    metric_corridor_universe,
    point_log_mae,
    score_checkpoint,
    select_earliest_bootstrap_2se,
)
from Scientific_Protocol.constants import DevelopmentFold
from Scientific_Protocol.folds import FoldScorer, build_fold_artifacts
from Scientific_Protocol.scoped_data import ScopedRepository
from Training.providers import (
    OECDCutoffProvider,
    SyntheticCutoffProvider,
    validate_provider_payload,
)


class _HistoricalRepository:
    def __init__(self, target_arrays: dict[int, tuple[np.ndarray, np.ndarray]]) -> None:
        self._target_arrays = target_arrays

    def load_year_slice(self, name: str, start_year: int, end_year: int) -> np.ndarray:
        assert start_year == end_year
        raw, observed = self._target_arrays[int(start_year)]
        if name == "raw_targets":
            return raw[None, ...].copy()
        if name == "observed_mask":
            return observed[None, ...].copy()
        raise AssertionError(f"unexpected historical repository field: {name}")


def _prediction(raw: np.ndarray, inference: np.ndarray) -> np.ndarray:
    value = np.zeros_like(raw, dtype=np.float64)
    rows, columns = np.where(inference)
    value[rows, columns] = np.log1p(1.0 + np.arange(len(rows), dtype=np.float64))
    return value


def _reference_view(
    target_year: int,
    provider_arrays: dict[str, object],
    prediction: np.ndarray,
    repository: _HistoricalRepository,
):
    fold = DevelopmentFold(
        fold_id=f"fold_{target_year}",
        train_end_year=target_year - 1,
        validation_year=target_year,
    )
    scorer = FoldScorer(
        repository,
        fold,
        prediction_eligible=np.asarray(provider_arrays["inference"], dtype=bool),
        training_edge_mask=np.asarray(provider_arrays["training_edge_mask"], dtype=bool),
        previous_observed=np.asarray(provider_arrays["observed"], dtype=bool)[-1],
    )
    return scorer.score(prediction)


def _point_score(view, prediction: np.ndarray) -> float:
    eligible = np.asarray(view.metric_eligible, dtype=bool)
    return point_log_mae(
        prediction[eligible],
        np.log1p(np.asarray(view.raw_targets, dtype=np.float64)[eligible]),
    )


def _checkpoint_selection(view, *, fold_id: str):
    eligible = np.asarray(view.metric_eligible, dtype=bool)
    rows, columns = np.where(eligible)
    corridors = tuple(f"{int(row)}->{int(column)}" for row, column in zip(rows, columns))
    truth = np.log1p(np.asarray(view.raw_targets, dtype=np.float64)[eligible])
    plan = BootstrapPlan.create(
        corridors,
        seed=777,
        replicates=16,
        validation_fold=fold_id,
        metric_universe_row_count=len(corridors),
    )
    first = score_checkpoint(
        1, truth + 0.01, truth, corridors, plan=plan,
    )
    second = score_checkpoint(
        2, truth + 0.25, truth, corridors, plan=plan,
    )
    return plan, select_earliest_bootstrap_2se((first, second))


def _fusion_metrics(view, prediction: np.ndarray) -> tuple[float, float]:
    eligible = np.asarray(view.metric_eligible, dtype=bool)
    true_log = np.log1p(np.asarray(view.raw_targets, dtype=np.float64)[eligible])
    predicted_log = prediction[eligible]
    true_flow = canonical_log_to_flow(true_log, context="historical parity truth")
    predicted_flow = canonical_log_to_flow(predicted_log, context="historical parity prediction")
    total = float(true_flow.sum())
    return (
        float(np.abs(true_flow - predicted_flow).sum() / total),
        float((true_flow * np.abs(true_log - predicted_log)).sum() / total),
    )


def test_canonical_development_scorer_matches_fold_scorer_all_historical_folds() -> None:
    provider = SyntheticCutoffProvider()
    for target_year in (2016, 2017, 2018):
        arrays = provider._arrays(target_year - 1, target_year)
        target_arrays = provider._arrays(target_year, target_year + 1)
        raw = np.asarray(target_arrays["raw"], dtype=np.float64)[-1]
        observed = np.asarray(target_arrays["observed"], dtype=bool)[-1]
        repository = _HistoricalRepository({target_year: (raw, observed)})
        prediction = _prediction(raw, np.asarray(arrays["inference"], dtype=bool))

        historical = _reference_view(target_year, arrays, prediction, repository)
        development_payload = validate_provider_payload(
            provider,
            family="random_forest",
            train_cutoff_year=target_year - 1,
            validation_year=target_year,
            phase="broad",
        )
        component = development_payload["components"]["random_forest"]
        gate = component["scoring"]["truth_gate"]
        canonical = gate.open_after_prediction(prediction)

        np.testing.assert_array_equal(
            component["prediction"]["prediction_eligible"],
            arrays["inference"],
        )
        for field in (
            "evaluation_edge_mask", "metric_eligible", "raw_targets", "observed_mask",
        ):
            np.testing.assert_array_equal(getattr(historical, field), getattr(canonical, field))
        assert canonical.scoring_mode == "development"
        np.testing.assert_array_equal(
            historical.evaluation_edge_mask, arrays["training_edge_mask"],
        )
        assert _point_score(historical, prediction) == _point_score(canonical, prediction)
        assert metric_corridor_universe(historical) == metric_corridor_universe(canonical)

        historical_plan, historical_selection = _checkpoint_selection(
            historical, fold_id=f"fold_{target_year}",
        )
        canonical_plan, canonical_selection = _checkpoint_selection(
            canonical, fold_id=f"fold_{target_year}",
        )
        assert historical_plan.ordered_corridors == canonical_plan.ordered_corridors
        assert historical_plan.seed == canonical_plan.seed == 777
        assert historical_plan.plan_id == canonical_plan.plan_id
        np.testing.assert_array_equal(
            historical_plan.sampled_positions, canonical_plan.sampled_positions,
        )
        assert historical_selection == canonical_selection
        assert historical_selection.chosen_epoch == 1

        confirmation_payload = validate_provider_payload(
            provider,
            family="random_forest",
            train_cutoff_year=target_year - 1,
            validation_year=target_year,
            phase="confirmation",
        )
        confirmation = confirmation_payload["components"]["random_forest"]["scoring"]["truth_gate"].open_after_prediction(
            prediction
        )
        assert confirmation.scoring_mode == "development"
        assert metric_corridor_universe(confirmation) == metric_corridor_universe(historical)

        fusion_payload = validate_provider_payload(
            provider,
            family="fusion",
            train_cutoff_year=target_year - 1,
            validation_year=target_year,
            phase="broad",
        )
        fusion = fusion_payload["components"]["fusion"]["scoring"]["truth_gate"].open_after_prediction(
            prediction
        )
        np.testing.assert_array_equal(fusion.metric_eligible, historical.metric_eligible)
        assert _fusion_metrics(historical, prediction) == _fusion_metrics(fusion, prediction)

def test_synthetic_scoring_modes_keep_training_and_outer_masks_distinct() -> None:
    provider = SyntheticCutoffProvider()
    development = validate_provider_payload(
        provider,
        family="random_forest",
        train_cutoff_year=2017,
        validation_year=2018,
        phase="broad",
    )
    rolling = validate_provider_payload(
        provider,
        family="random_forest",
        train_cutoff_year=2017,
        validation_year=2018,
        phase="rolling",
    )
    dev_component = development["components"]["random_forest"]
    outer_component = rolling["components"]["random_forest"]
    training = np.asarray(dev_component["training"]["training_edge_mask"], dtype=bool)
    fixed = np.asarray(outer_component["scoring"]["truth_gate"].evaluation_mask, dtype=bool)
    assert not np.array_equal(training, fixed)
    assert dev_component["scoring"]["truth_gate"].scoring_mode == "development"
    assert outer_component["scoring"]["truth_gate"].scoring_mode == "rolling_outer"


def test_real_oecd_provider_development_gate_matches_fold_scorer() -> None:
    data_root = Path(__file__).resolve().parents[2] / "Graph_data"
    required = (
        "bilateral_target_flows.npy", "bilateral_target_observed_mask.npy",
        "adj_matrices.npy", "inference_edge_mask.npy", "node_labels.npy",
        "node_universe_manifest.json", "inference_universe_manifest.json",
        "pretest_b1_identifier_inventory_v1/versions/"
        "a75728b097851a92657029fbf24ff82e20f4219422c5121fbdb03693afe05778/"
        "b1_pretest_through_2018.csv",
    )
    repo_root = data_root.parents[1]
    if not all((data_root / name).is_file() for name in required) or not (
        repo_root / "Data" / "Iso_code_lookup.csv"
    ).is_file():
        pytest.skip("repository-relative Graph_data artifacts unavailable")

    try:
        repository = ScopedRepository(data_root)
    except ArtifactError as exc:
        pytest.skip(f"repository Graph_data provenance unavailable: {exc}")
    provider = OECDCutoffProvider(data_root)
    for target_year in (2016, 2017, 2018):
        fold = DevelopmentFold(
            fold_id=f"fold_{target_year}",
            train_end_year=target_year - 1,
            validation_year=target_year,
        )
        bundle = build_fold_artifacts(repository, fold)
        payload = validate_provider_payload(
            provider,
            family="random_forest",
            train_cutoff_year=target_year - 1,
            validation_year=target_year,
            phase="broad",
        )
        component = payload["components"]["random_forest"]
        prediction = np.zeros_like(bundle.prediction_eligible, dtype=np.float64)
        rows, columns = np.where(bundle.prediction_eligible)
        prediction[rows, columns] = np.log1p(
            1.0 + np.arange(len(rows), dtype=np.float64)
        )
        historical = bundle.open_scoring(
            predictions_materialized=True, prediction_log=prediction,
        )
        canonical = component["scoring"]["truth_gate"].open_after_prediction(prediction)
        np.testing.assert_array_equal(
            component["prediction"]["prediction_eligible"],
            bundle.prediction_eligible,
        )
        for field in (
            "evaluation_edge_mask", "metric_eligible", "raw_targets", "observed_mask",
        ):
            np.testing.assert_array_equal(getattr(historical, field), getattr(canonical, field))
        assert canonical.scoring_mode == "development"
