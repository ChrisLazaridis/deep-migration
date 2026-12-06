from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

import numpy as np
import pandas as pd
import pytest

from Comparison.contracts import SURGE_PROBABILITY_THRESHOLD, comparison_identities
from Evaluation.rolling import RollingEvaluationEngine, build_rolling_roster
from Evaluation.run_rolling import _model_id, _unit_metadata
from Evaluation.rolling_artifacts import (
    build_prediction_only_frame,
    prediction_matrix_from_frame,
    validate_prediction_only_frame,
    write_prediction_only_frame,
)
from Scientific_Protocol.artifacts import sha256_file
from Scientific_Protocol.methodology_artifacts import (
    ArtifactError,
    build_unit_record,
    write_unit_record,
)
from Training.providers import SyntheticCutoffProvider
from Tuning.runners import (
    _rolling_surge_logistic_result,
    resume_repository_rolling_prediction,
    run_repository_rolling,
)
from Tuning.surge_logistic import (
    PROBABILITY_THRESHOLD,
    binary_surge_metrics,
    evaluate_surge_predictions,
    fit_classifier,
    predict_probabilities,
    select_regularization,
    surge_labels,
)


def _capability() -> Any:
    """Build a two-node capability for artifact-contract checks.

    Returns:
        Capability with prediction and prior-flow matrices shaped [2, 2].
    """
    inference = np.asarray([[False, True], [True, False]], dtype=bool)  # [2, 2]
    state = np.asarray([[0.0, 3.0], [8.0, 0.0]], dtype=np.float64)  # [2, 2]
    training = SimpleNamespace(
        years=(2017, 2018),
        training_edge_mask=inference.copy(),
        observed_mask=np.ones((2, 2, 2), dtype=bool),  # [2, 2, 2]
    )
    prediction = SimpleNamespace(
        prediction_eligible=inference,
        node_labels=("A", "B"),
        target_year=2019,
        state_before=state,
        previous_lag_source=np.full((2, 2), "observed", dtype=object),
    )
    return SimpleNamespace(training=training, prediction=prediction)


def test_surge_definition_is_strict_and_classifiers_handle_single_class() -> None:
    """Check the event boundary, deterministic fit, and constant-class path."""
    previous = np.asarray([0.0, 0.0, 0.0], dtype=np.float64)  # [3]
    target = np.asarray([0.35, 0.350001, -0.1], dtype=np.float64)  # [3]
    labels = surge_labels(target, previous)
    assert labels.tolist() == [0, 1, 0]

    x = np.asarray([[0.0], [1.0], [2.0], [3.0]], dtype=np.float64)  # [4, 1]
    balanced, constant = fit_classifier(x, [0, 0, 0, 1], regularization=1.0)
    assert constant is None
    assert balanced is not None
    assert balanced.class_weight == "balanced"
    probabilities = predict_probabilities(balanced, constant, x)
    repeated = predict_probabilities(
        fit_classifier(x, [0, 0, 0, 1], regularization=1.0)[0], None, x,
    )
    np.testing.assert_array_equal(probabilities, repeated)

    constant_model, constant_class = fit_classifier(x, [1, 1, 1, 1], regularization=1.0)
    assert constant_model is None
    assert constant_class == 1
    assert predict_probabilities(constant_model, constant_class, x).tolist() == [1.0] * 4
    assert binary_surge_metrics([1, 0, 1], [1, 1, 0]) == {
        "surge_precision": 0.5,
        "surge_recall": 0.5,
        "surge_f1": 0.5,
        "surge_count_true": 2,
        "surge_count_predicted": 2,
    }


def test_classifier_prediction_artifact_contains_no_flow_output() -> None:
    """Keep classifier probabilities separate while preserving lag barrier data."""
    capability = _capability()
    frame = build_prediction_only_frame(
        capability=capability,
        prediction=None,
        model_family="surge_logistic",
        condition="final",
        seed=None,
        training_cutoff=2018,
        selected_config_name="surge_fixed",
        prediction_kind="surge_probability",
        surge_probabilities=[0.2, 0.8],
        predicted_surge=[False, True],
    )
    assert frame["prediction_kind"].tolist() == ["surge_probability"] * 2
    assert frame["predicted_log"].isna().all()
    assert frame["predicted_flow"].isna().all()
    np.testing.assert_array_equal(frame["predicted_surge"], [False, True])
    np.testing.assert_allclose(
        prediction_matrix_from_frame(frame, capability)[capability.prediction.prediction_eligible],
        frame["previous_log"],
    )

    invalid = frame.copy()
    invalid.loc[0, "predicted_surge"] = True
    with pytest.raises(ArtifactError, match="locked 0.5 cutoff"):
        validate_prediction_only_frame(invalid)

    wrong_family = frame.copy()
    wrong_family["model_family"] = "random_forest"
    with pytest.raises(ArtifactError, match="does not match the model family"):
        validate_prediction_only_frame(wrong_family)


def test_surge_grid_selects_lowest_c_on_ties(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use each expanding fold's post-prediction gate and select C by mean F1."""
    import Tuning.runners as runners

    inference = np.asarray([[False, True], [True, False]], dtype=bool)  # [2, 2]
    pairs = np.asarray([[0, 1], [1, 0]], dtype=np.int64)  # [2, 2]
    train_x = np.asarray([[0.0], [1.0]], dtype=np.float64)  # [2, 1]
    features = SimpleNamespace(
        rf_train_x=train_x,
        rf_train_y=np.asarray([0.1, 0.2], dtype=np.float64),  # [2]
        rf_validation_x=np.asarray([[0.5], [0.7]], dtype=np.float64),  # [2, 1]
        rf_validation_pairs=pairs,
    )
    capability = SimpleNamespace(
        prediction=SimpleNamespace(
            prediction_eligible=inference,
            state_before=np.asarray([[0.0, 2.0], [1.0, 0.0]], dtype=np.float64),  # [2, 2]
        ),
    )

    class Gate:
        """Tiny single-open scoring gate for expanding-fold selection."""

        def __init__(self) -> None:
            """Start with sealed synthetic validation truth."""
            self.reveal_count = 0

        def open_after_prediction(self, prediction: Any) -> Any:
            """Open once after receiving a finite pair-reference matrix."""
            assert self.reveal_count == 0
            matrix = np.asarray(prediction, dtype=np.float64)  # [2, 2]
            assert matrix.shape == inference.shape
            assert np.all(np.isfinite(matrix[inference]))
            self.reveal_count = 1
            return SimpleNamespace(
                metric_eligible=inference.copy(),
                observed_mask=inference.copy(),
                raw_targets=np.asarray([[0.0, 0.0], [0.0, 0.0]], dtype=np.float64),  # [2, 2]
            )

    gates = [Gate() for _ in range(3)]
    payloads = {
        str(index): {
            "components": {
                "surge_logistic": {
                    "status": "ready",
                    "scoring": {"truth_gate": gate},
                },
            },
        }
        for index, gate in enumerate(gates)
    }
    monkeypatch.setattr(
        runners,
        "_family_objects",
        lambda _component, _family: (features, capability, None),
    )
    selected, fold_scores = select_regularization(payloads)
    assert selected == 0.01
    assert all(value == [0.0, 0.0, 0.0] for value in fold_scores.values())
    assert [gate.reveal_count for gate in gates] == [1, 1, 1]


def test_surge_roster_is_seed_invariant() -> None:
    """Register one deterministic surge unit per target year."""
    units = build_rolling_roster(
        enabled_model_families=("surge_logistic",),
        target_years=(2019, 2020),
        final_seeds=(101, 202),
    )
    assert [(unit.seed, unit.condition) for unit in units] == [
        (None, "final"), (None, "final"),
    ]
    assert {_model_id(unit) for unit in units} == {"surge_logistic:final:deterministic"}
    assert all(_unit_metadata(unit)["seed_invariant"] for unit in units)
    assert all(identity.family != "surge_logistic" for identity in comparison_identities())


def test_bounded_surge_rolling_resume_keeps_prediction_before_reveal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Run classifier fit, resume its checkpoint, then open truth and score once."""
    provider = SyntheticCutoffProvider()
    target_year = 2001
    unit = build_rolling_roster(
        enabled_model_families=("surge_logistic",),
        target_years=(target_year,),
        final_seeds=(101, 202),
    )[0]
    selections = {
        "surge_logistic": {
            "selected_configuration_name": "surge_test",
            "selected_parameters": {"C": 1.0},
            "final_epoch_budget": None,
        },
    }
    engine = RollingEvaluationEngine(
        output_root=tmp_path / "rolling",
        observed_history=provider.initial_observed_history(target_year - 1),
        selected_configurations=selections,
        provider=provider,
    )
    barrier_gates: list[Any] = []
    original_gate_method = RollingEvaluationEngine._truth_gate_for_request.__func__

    def capture_barrier_gate(cls: Any, request_value: Any) -> Any:
        """Record the gate selected for post-prediction target reveal."""
        result_gate = original_gate_method(cls, request_value)
        barrier_gates.append(result_gate)
        return result_gate

    monkeypatch.setattr(
        RollingEvaluationEngine,
        "_truth_gate_for_request",
        classmethod(capture_barrier_gate),
    )
    request = engine._request_with_provider_payload(unit)
    assert request.cutoff_payload is not None
    component = request.cutoff_payload["components"]["surge_logistic"]
    gate = component["scoring"]["truth_gate"]
    initial_gate = gate
    assert gate.reveal_count == 0
    unit_paths = engine._unit_paths(unit)
    metadata_path, checkpoint_path, prediction_path = unit_paths
    result = _rolling_surge_logistic_result(
        provider_payload=request.cutoff_payload,
        parameters=request.selected_configuration,
        family="surge_logistic",
        condition=unit.condition,
        seed=unit.seed,
        train_cutoff_year=unit.training_cutoff,
        validation_year=unit.target_year,
        checkpoint_path=checkpoint_path,
        prediction_path=prediction_path,
        prediction_only_path=engine._prediction_only_path(unit),
        device="cpu",
        selected_config_name=request.selected_config_name,
    )
    assert gate.reveal_count == 0
    prediction = pd.read_parquet(engine._prediction_only_path(unit))
    assert prediction["prediction_kind"].eq("surge_probability").all()
    assert prediction["predicted_log"].isna().all()
    assert prediction["predicted_flow"].isna().all()
    assert len(prediction) > 0

    trained = build_unit_record(
        model_family=unit.model_family,
        condition=unit.condition,
        seed=unit.seed,
        target_year=unit.target_year,
        training_cutoff=unit.training_cutoff,
        selected_config_name=request.selected_config_name,
        checkpoint_path=str(checkpoint_path),
        prediction_path=str(prediction_path),
        tensor_dimensions={},
        status="trained",
        configuration=request.selected_configuration,
        checkpoint_schema=result["checkpoint_schema"],
        checkpoint_components=result["checkpoint_components"],
        event_log=result["event_log"],
        checkpoint_sha256=sha256_file(checkpoint_path),
    )
    write_unit_record(metadata_path, trained)

    def no_fit(_request: Any) -> Mapping[str, Any]:
        """Fail if the engine does not reuse its committed classifier checkpoint."""
        raise AssertionError("resume path unexpectedly performed a fresh fit")

    resume_calls: list[int] = []
    active_gates: list[Any] = []

    def resume(request_value: Any, record: Mapping[str, Any]) -> Mapping[str, Any]:
        """Regenerate probabilities before the target-year truth gate opens."""
        active_gate = request_value.cutoff_payload["components"]["surge_logistic"]["scoring"]["truth_gate"]
        assert active_gate.reveal_count == 0
        active_gates.append(active_gate)
        resume_calls.append(1)
        return resume_repository_rolling_prediction(
            record=record,
            provider_payload=request_value.cutoff_payload,
            parameters=request_value.selected_configuration,
            family="surge_logistic",
            condition=request_value.unit.condition,
            seed=request_value.unit.seed,
            train_cutoff_year=request_value.unit.training_cutoff,
            validation_year=request_value.unit.target_year,
            checkpoint_path=checkpoint_path,
            prediction_path=prediction_path,
            prediction_only_path=engine._prediction_only_path(request_value.unit),
            selected_config_name=request_value.selected_config_name,
        )

    def materialize(_request: Any, fit_result: Mapping[str, Any]) -> Mapping[str, Any]:
        """Keep the prediction-only artifact unchanged before cohort truth opens."""
        assert active_gates[0].reveal_count == 0
        return dict(fit_result)

    completed = engine.run(
        (unit,), fit_unit=no_fit, evaluate_unit=materialize, resume_unit=resume,
    )
    assert len(completed) == 1 and completed[0]["status"] == "evaluated"
    assert resume_calls == [1]
    assert initial_gate.reveal_count == 0
    assert active_gates[0].reveal_count == 0
    assert len(barrier_gates) == 1 and barrier_gates[0].reveal_count == 1
    scored = pd.read_parquet(prediction_path)
    assert scored["prediction_kind"].eq("surge_probability").all()
    assert scored["surge_probability"].between(0.0, 1.0).all()
    assert scored["predicted_surge"].equals(
        scored["surge_probability"] >= SURGE_PROBABILITY_THRESHOLD,
    )
    assert not {"predicted_log", "predicted_flow", "true_flow"} & set(scored.columns)
    summary = evaluate_surge_predictions(scored)
    assert summary["prediction_row_count"] == len(scored)
    assert summary["eligible_observed_lag_count"] == int(scored["eligible"].sum())
    assert PROBABILITY_THRESHOLD == 0.5
