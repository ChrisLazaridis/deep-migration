from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from Evaluation.rolling import (
    DETERMINISTIC_BASELINES, RollingEvaluationEngine, build_rolling_roster,
)
from Evaluation.rolling_artifacts import build_prediction_only_frame, write_prediction_only_frame
from Scientific_Protocol.methodology_artifacts import atomic_write_json
from Training.providers import SyntheticCutoffProvider
from Tuning.orchestration import default_configuration
from Tuning.runners import (
    _rolling_deterministic_result,
    _rolling_gm_large_result,
    _rolling_random_forest_result,
)
from Tuning.selection_registry import (
    resolve_experiment_selections, selection_record, write_selection_registry,
)


TARGET_YEAR = 2001
LOCKED_SEEDS = (101, 202, 303, 404, 505)
ENABLED_FAMILIES = (
    "tower_fusion", "random_forest", "gm_large", "deterministic_baselines",
)


def _write_graph_fixture(data_root: Path) -> None:
    arrays = SyntheticCutoffProvider._arrays(TARGET_YEAR, TARGET_YEAR + 1)
    data_root.mkdir(parents=True, exist_ok=True)
    np.save(data_root / "bilateral_target_flows.npy", arrays["raw"])
    np.save(data_root / "bilateral_target_observed_mask.npy", arrays["observed"])
    np.save(data_root / "adj_matrices.npy", arrays["finite"])
    np.save(data_root / "inference_edge_mask.npy", arrays["inference"])
    np.save(data_root / "node_labels.npy", np.asarray(arrays["labels"]))
    (data_root / "dataset_metadata.txt").write_text(
        "START_YEAR=1995\n", encoding="utf-8",
    )


def _write_config(config_path: Path, *, data_root: Path, output_root: Path) -> None:
    atomic_write_json(config_path, {
        "protocol_name": "bounded_evaluation_driver_fixture",
        "protocol_version": "methodology_v2",
        "run_id": "bounded_evaluation_driver",
        "data_root": str(data_root),
        "output_root": str(output_root),
        "required_data_files": [
            "bilateral_target_flows.npy",
            "bilateral_target_observed_mask.npy",
            "adj_matrices.npy",
            "inference_edge_mask.npy",
            "node_labels.npy",
        ],
        "hpo_folds": [
            {"fold_id": "fold_1999", "train_end_year": 1998, "validation_year": 1999},
        ],
        "outer_evaluation_years": [TARGET_YEAR],
        "hpo_trial_budgets": {
            "tower_a": 1, "tower_b": 1, "tower_c": 1,
            "random_forest": 1, "minakawa_ggae_gravity": 1,
            "minakawa_mlp_paper": 1, "minakawa_mlp_rich": 1, "fusion": 1,
        },
        "broad_seed": 42,
        "sampler_seed": 20260723,
        "confirmation_seeds": [11, 42, 73],
        "final_seeds": list(LOCKED_SEEDS),
        "enabled_model_families": list(ENABLED_FAMILIES),
        "bootstrap_seed": 17,
        "bootstrap_repetitions": 4,
        "surge_threshold": 0.35,
        "device": "cpu",
        "stats_n_jobs": 1,
        "provider": "synthetic",
        "include_knockouts": False,
        "require_full_evaluation_contract": True,
    })


def _write_selection_registry(output_root: Path) -> dict[str, Any]:
    """Publish fixture comparison records and resolve the managed neural defaults.

    Args:
        output_root: The temporary root for the bounded rolling fixture.

    Returns:
        The same effective selection registry used by audit and finalization.
    """
    # 1. Create schema-valid benchmark records without running expensive searches.
    selections: dict[str, Mapping[str, Any]] = {}
    for family in ("minakawa_ggae_gravity", "minakawa_mlp_paper", "minakawa_mlp_rich"):
        selections[family] = selection_record(
            family=family, parameters=default_configuration(family), final_epoch_budget=1,
        )
    selections["random_forest"] = selection_record(
        family="random_forest", parameters=default_configuration("random_forest"),
    )
    selections["surge_logistic"] = selection_record(
        family="surge_logistic", parameters={"C": 1.0},
    )
    selections["gm_large"] = selection_record(
        family="gm_large",
        parameters={
            "canonical_model": "CABALLERO_REINA_GM_AVAILABLE_LARGE",
            "feature_lag": 1,
        },
    )
    for condition in DETERMINISTIC_BASELINES:
        selections[condition] = selection_record(
            family=condition, parameters={"condition": condition},
        )
    # 2. Use the same fallback and provenance as the production evaluation CLI.
    path = output_root / "selection_registry.json"
    write_selection_registry(
        path,
        run_id="bounded_evaluation_driver",
        selections=selections,
        protocol_metadata={"test_fixture": True},
    )
    return resolve_experiment_selections(path, expected_run_id="bounded_evaluation_driver")


def _runner_kwargs(
    engine: RollingEvaluationEngine, request: Any,
) -> dict[str, Any]:
    unit = request.unit
    metadata_path, checkpoint_path, prediction_path = engine._unit_paths(unit)
    del metadata_path
    payload = request.cutoff_payload
    if unit.is_fusion:
        if not isinstance(payload, Mapping):
            raise RuntimeError("fixture fusion request lacks provider payloads")
        provider_payload = payload["fusion"]
        provider_payloads = payload
    else:
        provider_payload = payload
        provider_payloads = None
    return {
        "provider_payload": provider_payload,
        "provider_payloads": provider_payloads,
        "parameters": dict(request.selected_configuration),
        "family": (
            "deterministic_baselines"
            if unit.model_family in DETERMINISTIC_BASELINES
            else "fusion" if unit.is_fusion else unit.model_family
        ),
        "condition": unit.condition,
        "seed": unit.seed,
        "train_cutoff_year": unit.training_cutoff,
        "validation_year": unit.target_year,
        "checkpoint_path": checkpoint_path,
        "prediction_path": prediction_path,
        "prediction_only_path": engine._prediction_only_path(unit),
        "device": "cpu",
        "selected_config_name": request.selected_config_name,
    }


def _build_fixture_artifacts(output_root: Path) -> None:
    provider = SyntheticCutoffProvider()
    registry = _write_selection_registry(output_root)
    engine = RollingEvaluationEngine(
        output_root=output_root,
        observed_history=provider.initial_observed_history(TARGET_YEAR - 1),
        selected_configurations=registry["selections"],
        provider=provider,
        selection_registry=registry,
    )
    units = build_rolling_roster(
        enabled_model_families=ENABLED_FAMILIES,
        target_years=(TARGET_YEAR,),
        final_seeds=LOCKED_SEEDS,
        include_knockouts=False,
    )

    def fit(request: Any) -> Mapping[str, Any]:
        request.validate()
        kwargs = _runner_kwargs(engine, request)
        if kwargs["family"] == "random_forest":
            return _rolling_random_forest_result(**kwargs)
        if kwargs["family"] == "gm_large":
            return _rolling_gm_large_result(**kwargs)
        if kwargs["family"] == "deterministic_baselines":
            return _rolling_deterministic_result(**kwargs)
        checkpoint_path = Path(str(kwargs["checkpoint_path"]))
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": {"fixture_weight": torch.ones(1)}}, checkpoint_path)
        return {
            "checkpoint_path": checkpoint_path,
            "fit_cutoff_year": request.unit.training_cutoff,
            "fresh_fit": True,
            "fresh_components": list(request.trainable_components),
            "event_log": ["fixture_fit"],
        }

    def materialize(request: Any, fit_result: Mapping[str, Any]) -> Mapping[str, Any]:
        if "prediction_artifact_path" in fit_result or "prediction_only_path" in fit_result:
            return dict(fit_result)
        capability = RollingEvaluationEngine._capability_for_request(request)
        prediction = np.zeros_like(
            capability.prediction.prediction_eligible, dtype=np.float64,
        )
        prediction[capability.prediction.prediction_eligible] = (
            0.05 + float(request.unit.seed or 0) / 100000.0
        )
        path, _ = write_prediction_only_frame(
            engine._prediction_only_path(request.unit),
            build_prediction_only_frame(
                capability=capability,
                prediction=prediction,
                model_family=request.unit.model_family,
                condition=request.unit.condition,
                seed=request.unit.seed,
                training_cutoff=request.unit.training_cutoff,
                selected_config_name=request.selected_config_name,
            ),
        )
        return {"prediction_only_path": path}

    results = engine.run(units, fit_unit=fit, evaluate_unit=materialize)
    if len(results) != len(units) or {item["status"] for item in results} != {"evaluated"}:
        raise RuntimeError("bounded rolling fixture did not reach evaluated status for every unit")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()

    _write_graph_fixture(args.data_root)
    _write_config(args.config, data_root=args.data_root, output_root=args.output_root)
    _build_fixture_artifacts(args.output_root)
    print("bounded rolling fixture created")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
