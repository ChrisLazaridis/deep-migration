from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any, Mapping

import numpy as np
import pandas as pd
import pytest
import torch

from Scientific_Protocol.methodology_artifacts import ArtifactError
from Training.providers import SyntheticCutoffProvider, validate_provider_payload
from Training.tower_initialization import TowerInitialization
from Tuning import runners
from Tuning.selection_registry import selection_record


def _registry() -> dict[str, Any]:
    return {
        "run_id": "cache_test",
        "selections": {
            "tower_a": selection_record(
                family="tower_a", parameters={"tower": "a"}, final_epoch_budget=1,
            ),
            "tower_b": selection_record(
                family="tower_b", parameters={"tower": "b"}, final_epoch_budget=1,
            ),
            "tower_c": selection_record(
                family="tower_c", parameters={"tower": "c"}, final_epoch_budget=1,
            ),
            "random_forest": selection_record(
                family="random_forest", parameters={"trees": 1000}, final_epoch_budget=None,
            ),
        },
    }


def _payloads(provider: SyntheticCutoffProvider, *, cutoff: int) -> dict[str, Mapping[str, Any]]:
    return {
        family: validate_provider_payload(
            provider,
            family=family,
            train_cutoff_year=cutoff,
            validation_year=cutoff + 1,
            phase="broad",
        )
        for family in ("fusion", "tower_a", "tower_b", "tower_c", "random_forest")
    }


def _teacher_frame(configuration: Mapping[str, Any], *, target_year: int) -> pd.DataFrame:
    return pd.DataFrame({
        "target_year": [target_year],
        "source_idx": [0],
        "destination_idx": [1],
        "pred_log": [0.5],
        "generated_mask": [True],
        "fitted_mask": [True],
        "available_mask": [True],
        "fit_cutoff_year": [target_year - 1],
        "train_start_year": [1995],
        "train_row_count": [1],
        "rf_random_state": [42],
        "rf_configuration": [
            json.dumps(dict(configuration), sort_keys=True, separators=(",", ":"))
        ],
    })


def _initialization(
    *, registry: Mapping[str, Any], fold_id: str, cutoff: int, seed: int,
) -> TowerInitialization:
    configurations, budgets = runners._selected_tower_contract(registry)
    return TowerInitialization.create(
        fold_id=fold_id,
        train_cutoff_year=cutoff,
        seed=seed,
        selected_configurations=configurations,
        epoch_budgets=budgets,
        state_dicts={
            family: {"weight": torch.tensor([float(seed)], dtype=torch.float32)}
            for family in ("tower_a", "tower_b", "tower_c")
        },
    )


def test_hpo_preparation_cache_reuses_validated_copies_and_keeps_scopes_isolated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry = _registry()
    provider = SyntheticCutoffProvider()
    first_payloads = _payloads(provider, cutoff=2016)
    second_payloads = _payloads(provider, cutoff=2017)
    same_fold_new_origin_payloads = _payloads(provider, cutoff=2016)
    confirmation_payloads = _payloads(provider, cutoff=2016)
    uncached_payloads = _payloads(provider, cutoff=2016)
    build_calls: list[tuple[str, int, int]] = []
    teacher_calls: list[int] = []
    handed_to_candidates: list[tuple[TowerInitialization, Any]] = []
    initial_preparation_reveal_counts: list[int] = []
    preparation_reveal_deltas: list[int] = []

    def build_towers(**kwargs: Any) -> TowerInitialization:
        counts_before = [
            int(payload["components"][family]["scoring"]["truth_gate"].reveal_count)
            for family, payload in kwargs["provider_payloads"].items()
        ]
        if not initial_preparation_reveal_counts:
            initial_preparation_reveal_counts.extend(counts_before)
        build_calls.append((
            str(kwargs["fold_id"]), int(kwargs["train_cutoff_year"]), int(kwargs["seed"]),
        ))
        initialization = _initialization(
            registry=kwargs["selection_registry"],
            fold_id=str(kwargs["fold_id"]),
            cutoff=int(kwargs["train_cutoff_year"]),
            seed=int(kwargs["seed"]),
        )
        counts_after = [
            int(payload["components"][family]["scoring"]["truth_gate"].reveal_count)
            for family, payload in kwargs["provider_payloads"].items()
        ]
        preparation_reveal_deltas.extend(
            after - before for before, after in zip(counts_before, counts_after)
        )
        return initialization

    def build_teacher(
        _component: Mapping[str, Any], *, selected_rf_configuration: Mapping[str, Any], target_year: int,
    ) -> pd.DataFrame:
        reveal_count = int(_component["scoring"]["truth_gate"].reveal_count)
        if not initial_preparation_reveal_counts:
            initial_preparation_reveal_counts.append(reveal_count)
        teacher_calls.append(int(target_year))
        frame = _teacher_frame(selected_rf_configuration, target_year=target_year)
        preparation_reveal_deltas.append(
            int(_component["scoring"]["truth_gate"].reveal_count) - reveal_count
        )
        return frame

    class FakeFusionAdapter:
        def __init__(self, _features: Any, *, tower_initialization: TowerInitialization,
                     causal_rf_teacher_data: Any, **_kwargs: Any) -> None:
            handed_to_candidates.append((tower_initialization, causal_rf_teacher_data))

        def fit_paired_trajectories(self, _capability: Any, **_kwargs: Any):
            pairing = {
                condition: {
                    "condition": condition,
                    "seed": 42,
                    "pairing_validation_status": "validated",
                    "initial_state_structurally_equal": True,
                    "sampler_plan_structurally_equal": True,
                    "initial_state_identity": "shared-state",
                    "sampler_plan_identity": "shared-plan",
                    "status": "completed",
                }
                for condition in ("rolling", "rf_distill")
            }
            return (
                {condition: {1: object()} for condition in pairing},
                pairing,
            )

    def fake_trial(_adapter: Any, capability: Any, **_kwargs: Any) -> Any:
        shape = np.asarray(capability.prediction.prediction_eligible).shape
        score = SimpleNamespace(
            epoch=1, point_log_mae=0.1, bootstrap_replicates=np.asarray([0.1, 0.1]),
        )
        selection = SimpleNamespace(
            chosen_epoch=1,
            minimum_epoch=1,
            minimum_point_log_mae=0.1,
            minimum_bootstrap_se=0.0,
            threshold=0.1,
            candidate_epochs=(1,),
        )
        plan = SimpleNamespace(
            plan_id="cache-plan", universe_hash="cache-universe",
            validation_fold=capability.fold_id, replicates=2,
        )
        return SimpleNamespace(
            checkpoint_selection=selection,
            scores=(score,),
            bootstrap_plan=plan,
            checkpoint_diagnostics={1: {}},
            full_trajectory_complete=True,
            validation_predictions={1: np.zeros(shape, dtype=np.float64)},
            checkpoint_states={1: {"weight": np.ones(1, dtype=np.float64)}},
        )

    monkeypatch.setattr(
        "Training.tower_initialization_builder.build_tower_initialization", build_towers,
    )
    monkeypatch.setattr(runners, "_teacher_for_component", build_teacher)
    monkeypatch.setattr("Tuning.adapters.fusion.FusionAdapter", FakeFusionAdapter)
    monkeypatch.setattr("Tuning.trajectory.run_neural_trial", fake_trial)

    cache = runners.FusionHPOPreparationCache(scope="one_shared_fusion_hpo")

    def run(payloads: Mapping[str, Mapping[str, Any]], *, seed: int, phase: str = "broad", cache_value: Any = cache):
        return runners.repository_paired_fusion_runner(
            family="fusion",
            condition="rolling",
            parameters={"candidate": len(handed_to_candidates)},
            seed=seed,
            device="cpu",
            provider_payload=payloads["fusion"],
            provider_payloads=payloads,
            selection_registry=registry,
            checkpoint_calendar=(1,),
            hpo_preparation_cache=cache_value,
            hpo_phase=phase,
        )

    run(first_payloads, seed=42)
    first_initialization, first_teacher = handed_to_candidates[-1]
    first_initialization.state_dicts["tower_a"]["weight"].add_(99.0)
    first_teacher.frame.loc[:, "pred_log"] = 99.0
    run(first_payloads, seed=42)
    second_initialization, second_teacher = handed_to_candidates[-1]

    assert build_calls == [("fold_2017", 2016, 42)]
    assert teacher_calls == [2017]
    assert first_initialization is not second_initialization
    assert first_teacher is not second_teacher
    assert second_initialization.state_dicts["tower_a"]["weight"].item() == 42.0
    assert second_teacher.frame["pred_log"].tolist() == [0.5]
    assert (second_teacher.frame["fit_cutoff_year"] < second_teacher.frame["target_year"]).all()
    assert set(second_teacher.frame["rf_random_state"].astype(int)) == {42}
    assert second_teacher.frame["available_mask"].tolist() == [True]
    assert second_teacher.frame["generated_mask"].tolist() == [True]
    assert second_teacher.frame["fitted_mask"].tolist() == [True]

    run(first_payloads, seed=73)
    run(second_payloads, seed=42)
    run(same_fold_new_origin_payloads, seed=42)
    run(confirmation_payloads, seed=42, phase="confirmation")
    run(confirmation_payloads, seed=42, phase="confirmation")
    assert build_calls == [
        ("fold_2017", 2016, 42),
        ("fold_2017", 2016, 73),
        ("fold_2018", 2017, 42),
        ("fold_2017", 2016, 42),
        ("fold_2017", 2016, 42),
    ]
    assert teacher_calls == [2017, 2018, 2017, 2017]
    assert initial_preparation_reveal_counts and not any(initial_preparation_reveal_counts)
    assert preparation_reveal_deltas and not any(preparation_reveal_deltas)

    uncached = run(uncached_payloads, seed=42, cache_value=None)
    uncached_initialization = uncached["tower_initialization"]
    torch.testing.assert_close(
        uncached_initialization.state_dicts["tower_a"]["weight"],
        second_initialization.state_dicts["tower_a"]["weight"],
    )
    pd.testing.assert_frame_equal(
        handed_to_candidates[-1][1].frame.reset_index(drop=True),
        second_teacher.frame.reset_index(drop=True),
    )

    configurations, budgets = runners._selected_tower_contract(registry)
    key = runners._tower_cache_key(
        phase="broad", fold_id="fold_2017", train_cutoff_year=2016,
        validation_year=2017, seed=42, device="cpu", registry_run_id="cache_test",
        payload_identity=tuple(
            id(first_payloads.get(family))
            for family in ("fusion", "tower_a", "tower_b", "tower_c")
        ),
        selected_configurations=configurations, epoch_budgets=budgets,
    )
    changed_configurations = {**configurations, "tower_a": {"tower": "changed"}}
    with pytest.raises(ArtifactError, match="configuration differs"):
        cache.get_tower_initialization(
            key,
            fold_id="fold_2017",
            train_cutoff_year=2016,
            seed=42,
            selected_configurations=changed_configurations,
            epoch_budgets=budgets,
        )
    changed_budgets = {**budgets, "tower_a": 2}
    with pytest.raises(ArtifactError, match="epoch budgets differ"):
        cache.get_tower_initialization(
            key,
            fold_id="fold_2017",
            train_cutoff_year=2016,
            seed=42,
            selected_configurations=configurations,
            epoch_budgets=changed_budgets,
        )
    with pytest.raises(ArtifactError, match="canonical HPO phase"):
        run(first_payloads, seed=42, phase="rolling")
