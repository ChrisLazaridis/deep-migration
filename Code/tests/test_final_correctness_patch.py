from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from Evaluation.canonical_finalization import finalize_evaluation
from Evaluation.aggregation import aggregate_seed_metrics
from Evaluation.rolling import NumericalDivergence, RollingEvaluationEngine, build_rolling_roster
from Evaluation.rolling_artifacts import build_prediction_only_frame, write_prediction_only_frame
from Scientific_Protocol.artifacts import ArtifactError
from Scientific_Protocol.constants import MODEL_INTERFACE_VERSION
from Scientific_Protocol.methodology_artifacts import (
    ArtifactError as MethodologyArtifactError,
    CandidateInfeasible,
)
from Scientific_Protocol.preprocessing import FittedPreprocessorBundle
from Training.preflight import validate_canonical_preflight
from Training.providers import SyntheticCutoffProvider, validate_provider_payload
from Tuning.canonical_hpo import (
    _completed_trials,
    _read_confirmation_unit,
    _read_paired_confirmation_unit,
    _write_confirmation_unit,
    _write_paired_confirmation_unit,
)
from Tuning.stability import InfeasibleTrialError
from Tuning.trajectory import ValidationTrajectory, run_fixed_budget_fit
from Tuning.runners import _family_objects, _rolling_ledger, _teacher_for_component
from configs.methodology import HPOFold


@pytest.mark.parametrize("fit_to, validation_year", ((2018, 2019), (2019, 2020), (2022, 2023)))
def test_reusable_preprocessor_accepts_expanding_cutoffs_and_rejects_target(
    fit_to: int, validation_year: int,
) -> None:
    years = tuple(range(1995, fit_to + 1))
    values = np.column_stack((np.arange(1.0, len(years) + 1.0), np.arange(2.0, len(years) + 2.0)))
    fitted = FittedPreprocessorBundle.fit_for_fold(
        values, feature_names=("a", "b"), fit_years=years, validation_year=validation_year,
    )
    assert fitted.fit_years == years
    np.testing.assert_allclose(fitted.mean, values.mean(axis=0))
    with pytest.raises(ArtifactError, match="validation-year"):
        FittedPreprocessorBundle.fit_for_fold(
            values, feature_names=("a", "b"),
            fit_years=(*years, validation_year), validation_year=validation_year,
        )


def test_preprocessor_parameters_ignore_perturbed_validation_values() -> None:
    train = np.asarray([[1.0, 4.0], [3.0, 8.0]], dtype=np.float64)
    first = FittedPreprocessorBundle.fit(train, feature_names=("a", "b"), fit_years=(2018,))
    second = FittedPreprocessorBundle.fit(train, feature_names=("a", "b"), fit_years=(2018,))
    np.testing.assert_allclose(first.mean, second.mean)
    np.testing.assert_allclose(first.scale, second.scale)


def test_fixed_budget_fit_requests_only_terminal_epoch_and_never_scores(monkeypatch: pytest.MonkeyPatch) -> None:
    import Tuning.trajectory as trajectory

    class SpyAdapter:
        interface_version = MODEL_INTERFACE_VERSION

        def __init__(self) -> None:
            self.calls: list[tuple[int, ...]] = []

        def fit_trajectory(self, fold, *, config, model_seed, checkpoint_epochs):
            del config, model_seed
            self.calls.append(tuple(checkpoint_epochs))
            epoch = int(checkpoint_epochs[0])
            return {
                epoch: ValidationTrajectory(
                    pred_log=np.ones((2, 2), dtype=np.float64),
                    corridor_ids=("0->1",), checkpoint_sha256="fixture",
                    diagnostics={"actual_epoch_count": epoch},
                    checkpoint_state={"weight": torch.ones(1)},
                )
            }

    def forbidden_hpo(*args, **kwargs):
        raise AssertionError("fixed-budget fitting must not invoke run_neural_trial")

    monkeypatch.setattr(trajectory, "run_neural_trial", forbidden_hpo)
    adapter = SpyAdapter()
    fold = SimpleNamespace(
        prediction=SimpleNamespace(prediction_eligible=np.ones((2, 2), dtype=bool)),
    )
    result = run_fixed_budget_fit(
        adapter, fold, config={"lr": 1e-3}, model_seed=101, epoch_budget=7,
    )
    assert adapter.calls == [(7,)]
    assert result.epoch_budget == 7
    assert "scores" not in result.__dict__
    assert result.diagnostics["actual_epoch_count"] == 7


def test_partial_horizon_withholds_pooled_results_and_whole_horizon_pairs() -> None:
    rows = []
    for year in (2019, 2020, 2022, 2023):
        for source, destination in ((0, 1), (1, 0)):
            true = 10.0 + year - 2019 + source
            rows.append({
                "target_year": year, "source_idx": source, "destination_idx": destination,
                "corridor": f"{source}_{destination}", "true_log": np.log1p(true),
                "predicted_log": np.log1p(true + 1.0), "previous_log": np.log1p(true - 1.0),
                "eligible": True,
            })
    ledger = pd.DataFrame(rows)
    coverage = {
        "model": {
            "planned_years": [2019, 2020, 2021, 2022, 2023],
            "evaluated_years": [2019, 2020, 2022, 2023],
            "divergent_years": [2021], "status": "numerical_divergence",
            "horizon_complete": False,
        }
    }
    result = finalize_evaluation(
        ledgers={"model": ledger}, surge_threshold=0.35,
        bootstrap_seed=1, bootstrap_repetitions=8,
        paired_model_pairs=(("model", "model"),), condition_coverage=coverage,
        model_metadata={"model": {"family": "tower_a", "role": "comparison", "seed": 101}},
    )
    record = result["per_seed_metrics"]["model"]
    assert record["global"] is None
    assert record["global_status"]["status"] == "unavailable_incomplete_horizon_numerical_divergence"
    assert {row["target_year"] for row in record["per_year"]} == {2019, 2020, 2022, 2023}
    assert all(row["Aggregation"] == "Year" for row in result["scientific_tables"]["model"]["bilateral"])
    assert result["paired_comparisons"][0]["status"] == "unavailable_incomplete_horizon"
    assert result["seed_aggregates"][0]["status"] == "incomplete_horizon_coverage"


def _write_minimal_preflight_graph(root) -> None:
    root.mkdir(parents=True, exist_ok=True)
    years = 29
    nodes = 2
    raw = np.zeros((years, nodes, nodes), dtype=np.float32)
    observed = np.ones_like(raw, dtype=bool)
    diagonal = np.arange(nodes)
    observed[:, diagonal, diagonal] = False
    inference = ~np.eye(nodes, dtype=bool)
    np.save(root / "bilateral_target_flows.npy", raw)
    np.save(root / "bilateral_target_observed_mask.npy", observed)
    np.save(root / "adj_matrices.npy", raw)
    np.save(root / "inference_edge_mask.npy", inference)
    np.save(root / "node_labels.npy", np.asarray(["AAA", "BBB"]))
    (root / "dataset_metadata.txt").write_text("START_YEAR=1995\nEND_YEAR=2023\n", encoding="utf-8")


def _preflight_config() -> dict:
    selections = {}
    keys = (
        "tower_a", "tower_b", "tower_c", "random_forest",
        "minakawa_ggae_gravity", "minakawa_mlp_paper", "minakawa_mlp_rich",
        "fusion:rolling", "fusion:rf_distill",
    )
    for key in keys:
        selections[key] = {
            "completion_status": "selected", "selected_parameters": {},
            "final_epoch_budget": None if key == "random_forest" else 1,
        }
    return {
        "protocol_name": "test", "protocol_version": "methodology_v2",
        "run_id": "preflight_test", "hpo_folds": [
            {"fold_id": "fold_2016", "train_end_year": 2015, "validation_year": 2016},
        ],
        "outer_evaluation_years": [2019, 2020], "target_years": [2019, 2020],
        "hpo_trial_budgets": {"tower_a": 1}, "broad_seed": 42,
        "confirmation_seeds": [11, 42, 73], "final_seeds": [101, 202, 303, 404, 505],
        "enabled_model_families": ["random_forest", "gm_large"], "bootstrap_seed": 1,
        "bootstrap_repetitions": 8, "surge_threshold": 0.35, "device": "cpu",
        "provider": "synthetic", "selected_configurations": selections,
    }


def test_canonical_preflight_is_structural_and_fails_on_missing_artifact(tmp_path) -> None:
    from Evaluation.rolling import build_rolling_roster

    data_root = tmp_path / "graph"
    _write_minimal_preflight_graph(data_root)
    config = _preflight_config()
    target_years = config.pop("target_years")
    units = build_rolling_roster(
        enabled_model_families=config["enabled_model_families"],
        target_years=target_years, final_seeds=config["final_seeds"],
        include_knockouts=False,
    )
    report = validate_canonical_preflight(
        config, data_root=data_root, output_root=tmp_path / "output", units=units,
        provider=SyntheticCutoffProvider(), requested_device="cpu",
    )
    assert report["status"] == "validated"
    assert report["target_truth_values_opened"] is False
    assert set(report["provider_payload_contracts"]) == {
        "random_forest", "gm_large",
    }
    assert all(
        set(value["required_component_fields"]) <= set(value["component_fields"])
        and value["target_truth_opened"] is False
        for value in report["provider_payload_contracts"].values()
    )
    (data_root / "bilateral_target_flows.npy").unlink()
    with pytest.raises(MethodologyArtifactError, match="required files|Graph data contract"):
        validate_canonical_preflight(
            config, data_root=data_root, output_root=tmp_path / "output2", units=units,
            provider=SyntheticCutoffProvider(), requested_device="cpu",
        )


def test_candidate_infeasibility_has_one_canonical_hierarchy() -> None:
    from Scientific_Protocol.artifacts import ArtifactError as RootArtifactError

    assert MethodologyArtifactError is RootArtifactError
    assert issubclass(CandidateInfeasible, RootArtifactError)
    assert issubclass(InfeasibleTrialError, CandidateInfeasible)
    assert InfeasibleTrialError("direct_fit_failure").reason == "direct_fit_failure"


class _FakeTrial:
    def __init__(self, attrs):
        self.state = SimpleNamespace(name="FAIL")
        self.user_attrs = dict(attrs)


class _FakeStudy:
    def __init__(self, trials):
        self.trials = list(trials)


@pytest.mark.parametrize(
    "attrs, accepted",
    [
        ({"infeasible": True, "infeasibility_reason": "overflow"}, True),
        ({"infeasible": True}, False),
        ({"infeasible": True, "infeasibility_reason": ""}, False),
        ({"infeasible": False, "infeasibility_reason": "overflow"}, False),
        ({}, False),
    ],
)
def test_optuna_failed_trial_requires_boolean_and_nonempty_reason(attrs, accepted) -> None:
    study = _FakeStudy([_FakeTrial(attrs)])
    if accepted:
        assert _completed_trials(study, budget=1) == []
    else:
        with pytest.raises(ArtifactError, match="unexplained failed"):
            _completed_trials(study, budget=1)


def _confirmation_fold() -> HPOFold:
    return HPOFold("fold_2016", 2015, 2016)


def _confirmation_row(*, condition=None, seed=11, parameters=None, pairing=None):
    row = {
        "fold_id": "fold_2016", "train_end_year": 2015,
        "validation_year": 2016, "seed": seed, "condition": condition,
        "configuration_used": dict(parameters or {"width": 2}),
        "point_score": 0.1, "trajectory_complete": True,
    }
    if pairing is not None:
        row["pairing"] = dict(pairing)
    return row


def test_confirmation_units_are_atomic_and_resume_only_missing(tmp_path) -> None:
    parameters = {"width": 2}
    fold = _confirmation_fold()
    for seed in range(1, 9):
        _write_confirmation_unit(
            tmp_path, trial_number=3, family="tower_a", condition=None,
            parameters=parameters, fold=fold, seed=seed,
            status="completed", row=_confirmation_row(seed=seed, parameters=parameters),
        )
    assert _read_confirmation_unit(
        tmp_path, trial_number=3, family="tower_a", condition=None,
        parameters=parameters, fold=fold, seed=1,
    )["completion_status"] == "completed"
    assert _read_confirmation_unit(
        tmp_path, trial_number=3, family="tower_a", condition=None,
        parameters=parameters, fold=fold, seed=9,
    ) is None
    partial = (
        tmp_path / "trials" / "trial_3" / "confirmation_units" / "fold_2016"
        / ".seed_1.json.partial"
    )
    partial.parent.mkdir(parents=True, exist_ok=True)
    partial.write_text("partial", encoding="utf-8")
    with pytest.raises(ArtifactError, match="partial"):
        _read_confirmation_unit(
            tmp_path, trial_number=3, family="tower_a", condition=None,
            parameters=parameters, fold=fold, seed=9,
        )


def test_paired_confirmation_unit_keeps_condition_terminal_statuses(tmp_path) -> None:
    parameters = {"width": 2}
    fold = _confirmation_fold()
    pairing = {
        "pairing_validation_status": "validated",
        "initial_state_structurally_equal": True,
        "sampler_plan_structurally_equal": True,
        "initial_state_identity": "state-identity",
        "sampler_plan_identity": "sampler-identity",
    }
    _write_paired_confirmation_unit(
        tmp_path, trial_number=4, parameters=parameters, fold=fold, seed=11,
        conditions={
            "rolling": {
                "status": "completed",
                "row": _confirmation_row(
                    condition="rolling", parameters=parameters, pairing=pairing,
                ),
                "pairing": pairing,
            },
            "rf_distill": {
                "status": "scientifically_infeasible", "reason": "teacher overflow",
                "pairing": pairing,
            },
        },
    )
    unit = _read_paired_confirmation_unit(
        tmp_path, trial_number=4, parameters=parameters, fold=fold, seed=11,
    )
    assert unit["conditions"]["rolling"]["completion_status"] == "completed"
    assert unit["conditions"]["rf_distill"]["completion_status"] == "scientifically_infeasible"
    assert unit["conditions"]["rf_distill"]["reason"] == "teacher overflow"


def test_rf_teacher_rebuild_is_independent_of_prior_fusion_predictions() -> None:
    provider = SyntheticCutoffProvider()
    first = validate_provider_payload(
        provider, family="random_forest", train_cutoff_year=1998,
        validation_year=1999, phase="rolling",
    )
    second = validate_provider_payload(
        provider, family="random_forest", train_cutoff_year=1998,
        validation_year=1999, phase="rolling",
    )
    configuration = {
        "n_estimators": 1000, "criterion": "squared_error", "bootstrap": True,
        "max_depth": 8, "min_samples_leaf": 1, "min_samples_split": 2,
        "max_features": 1.0, "max_samples": 0.6,
    }
    teacher_one = _teacher_for_component(
        first["components"]["random_forest"],
        selected_rf_configuration=configuration, target_year=1999,
    )
    teacher_two = _teacher_for_component(
        second["components"]["random_forest"],
        selected_rf_configuration=configuration, target_year=1999,
    )
    pd.testing.assert_frame_equal(teacher_one, teacher_two)
    poisoned = dict(first["components"]["random_forest"])
    poisoned["private_state_applied"] = True
    with pytest.raises(ArtifactError, match="model-private"):
        _teacher_for_component(
            poisoned, selected_rf_configuration=configuration, target_year=1999,
        )


def test_direct_fusion_candidate_failure_is_year_local_and_later_year_runs(tmp_path) -> None:
    provider = SyntheticCutoffProvider()
    engine = RollingEvaluationEngine(
        output_root=tmp_path,
        observed_history=provider.initial_observed_history(1997),
        selected_configurations={"random_forest": {"name": "synthetic_rf"}},
        provider=provider,
    )
    units = build_rolling_roster(
        enabled_model_families=["random_forest"], target_years=[1998, 1999],
        final_seeds=[101], include_knockouts=False,
    )
    fit_years = []

    def fit(request):
        fit_years.append(request.unit.target_year)
        if request.unit.target_year == 1998:
            raise CandidateInfeasible("direct FusionTrainer.fit numerical failure")
        return {}

    def evaluate(request, _result):
        component = request.cutoff_payload["components"]["random_forest"]
        _, capability, _ = _family_objects(component, "random_forest")
        prediction = np.zeros_like(capability.prediction.prediction_eligible, dtype=float)
        prediction[capability.prediction.prediction_eligible] = np.log1p(1.0)
        frame = build_prediction_only_frame(
            capability=capability, prediction=prediction,
            model_family=request.unit.model_family, condition=request.unit.condition,
            seed=request.unit.seed, training_cutoff=request.unit.training_cutoff,
            selected_config_name=request.selected_config_name,
        )
        path, _ = write_prediction_only_frame(
            engine._prediction_only_path(request.unit), frame,
        )
        return {"prediction_only_path": path}

    results = engine.run(units, fit_unit=fit, evaluate_unit=evaluate)
    assert fit_years == [1998, 1999]
    assert [result["status"] for result in results] == [
        "numerical_divergence", "evaluated",
    ]
    assert results[0]["reason"] == "direct FusionTrainer.fit numerical failure"


def _aggregation_ledger(prediction_shift: float = 0.0) -> pd.DataFrame:
    rows = []
    for year in (2019, 2020):
        for source, destination, truth in ((0, 1, 110.0 + year - 2019), (1, 0, 90.0 + year - 2019)):
            rows.append({
                "target_year": year, "source_idx": source,
                "destination_idx": destination,
                "corridor": f"{source}_{destination}",
                "destination": f"D{destination}",
                "true_log": np.log1p(truth),
                "predicted_log": np.log1p(truth + prediction_shift),
                "previous_log": np.log1p(truth - 1.0),
                "eligible": True, "target_observed": True,
                "world_total": truth,
                "world_total_available": True,
                "inference_eligible": True,
                "world_mass_eval_eligible": True,
                "mass_truth": truth,
                "mass_truth_available": True,
                "mass_truth_source": "complete_bilateral_sum",
                "mass_prediction_eligible": True,
                "mass_prediction_mask_type": "current_year_observed_country_mask",
                "expected_corridor_count": 1,
                "observed_expected_corridor_count": 1,
                "missing_expected_corridor_count": 0,
                "expected_bilateral_corridor": True,
                "current_year_observed_country": True,
                "current_year_observed_corridor_count": 1,
                "used_recursive_lag": False,
                "previous_lag_source": "observed",
            })
    return pd.DataFrame(rows)


def test_canonical_seed_aggregation_covers_domains_sets_and_unpaired_output() -> None:
    ledgers = {}
    metadata = {}
    for family, shift in (("random_forest", 0.5), ("tower_a", 1.0)):
        for seed in (101, 202, 303, 404, 505):
            identity = f"{family}:final:seed{seed}"
            ledgers[identity] = _aggregation_ledger(shift + seed / 1000.0)
            metadata[identity] = {
                "family": family, "condition": "final", "role": "comparison",
                "model_group": "learned_comparison_model", "seed": seed,
                "seed_invariant": False,
            }
    result = finalize_evaluation(
        ledgers=ledgers, surge_threshold=0.35, bootstrap_seed=1,
        bootstrap_repetitions=8, model_metadata=metadata,
    )
    aggregate = pd.DataFrame(result["seed_aggregates"])
    assert {"bilateral", "world", "comparable_mass"} <= set(aggregate["Metric_Domain"].dropna())
    bilateral = aggregate.loc[aggregate["Metric_Domain"] == "bilateral"]
    assert {"Global", "Stable_Corridors", "HighVolume_Corridors", "Shock_Corridors"} <= set(
        bilateral["Eval_Set"].dropna()
    )
    assert {"Mean", "Sample_SD", "Median", "Coverage"} <= set(aggregate.columns)
    assert (bilateral["Coverage"].dropna() == 1.0).all()
    assert result["unpaired_comparisons"]
    assert all(not row["Paired"] for row in result["unpaired_comparisons"])


def test_canonical_seed_aggregation_marks_incomplete_year_and_global_coverage() -> None:
    ledgers = {}
    metadata = {}
    coverage = {}
    for seed in (101, 202, 303, 404, 505):
        identity = f"random_forest:final:seed{seed}"
        frame = _aggregation_ledger(0.5)
        if seed == 101:
            frame = frame.loc[frame["target_year"] == 2019].copy()
            coverage[identity] = {
                "planned_years": [2019, 2020], "evaluated_years": [2019],
                "divergent_years": [2020], "horizon_complete": False,
            }
        else:
            coverage[identity] = {
                "planned_years": [2019, 2020], "evaluated_years": [2019, 2020],
                "divergent_years": [], "horizon_complete": True,
            }
        ledgers[identity] = frame
        metadata[identity] = {
            "family": "random_forest", "condition": "final", "role": "comparison",
            "model_group": "learned_comparison_model", "seed": seed,
            "seed_invariant": False,
        }
    result = finalize_evaluation(
        ledgers=ledgers, surge_threshold=0.35, bootstrap_seed=1,
        bootstrap_repetitions=8, condition_coverage=coverage,
        model_metadata=metadata,
    )
    aggregate = pd.DataFrame(result["seed_aggregates"])
    year_2019 = aggregate.loc[
        (aggregate.get("Metric_Domain") == "bilateral")
        & (aggregate.get("Eval_Set") == "Global")
        & (aggregate.get("Aggregation") == "Year")
        & (aggregate.get("Year") == 2019)
        & (aggregate.get("Metric") == "MAE")
    ]
    year_2020 = aggregate.loc[
        (aggregate.get("Metric_Domain") == "bilateral")
        & (aggregate.get("Eval_Set") == "Global")
        & (aggregate.get("Aggregation") == "Year")
        & (aggregate.get("Year") == 2020)
        & (aggregate.get("Metric") == "MAE")
    ]
    assert year_2019.iloc[0]["Status"] == "complete"
    assert year_2020.iloc[0]["Status"] == "incomplete_seed_coverage"
    whole = aggregate.loc[
        (aggregate.get("Metric_Domain") == "bilateral")
        & (aggregate.get("Eval_Set") == "Global")
        & (aggregate.get("Aggregation") == "All")
        & (aggregate.get("Metric") == "MAE")
    ]
    assert whole.iloc[0]["Status"] == "incomplete_seed_coverage"
    assert whole.iloc[0]["Coverage"] == pytest.approx(0.8)
