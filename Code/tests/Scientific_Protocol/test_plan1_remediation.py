from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest
import torch

from Models.tower_b import NodeExpertNetwork
from Models.tower_c import EdgeExpertNetwork
from Scientific_Protocol.artifacts import ArtifactError, sha256_json
from Scientific_Protocol.bootstrap import (
    BootstrapPlan, CheckpointScore, CheckpointSelection,
    load_or_create_metric_plan,
)
from Scientific_Protocol.features import RF_FEATURE_COLUMNS, build_rf_feature_rows
from Scientific_Protocol.tower_bundle import (
    build_tower_state_bundle,
    load_tower_state_bundle,
    write_tower_state_bundle,
)
from Tuning.adapters.fusion import (
    append_available_kd_task,
    apply_cagrad,
    enable_post_burn_in_optimizer_groups,
)
from Tuning.orchestration import default_configuration
from Tuning.study import (
    StudyRun,
    run_broad_trials,
    search_space_fingerprint,
    study_compatibility,
)
from Tuning.stability import InfeasibleTrialError
from Tuning.trajectory import NeuralTrialResult


def test_metric_bootstrap_plan_uses_exact_scored_universe_and_persists(tmp_path):
    eligible = np.array([[False, True, False], [False, False, True], [False, False, False]])
    scoring = SimpleNamespace(metric_eligible=eligible)
    first = load_or_create_metric_plan(scoring, fold_id="fold_2016", root=tmp_path)
    second = load_or_create_metric_plan(scoring, fold_id="fold_2016", root=tmp_path)
    assert first.plan_id == second.plan_id
    assert first.ordered_corridors == ("0->1", "1->2")
    assert first.metric_universe_row_count == 2
    assert first.validation_fold == "fold_2016"


def test_metric_bootstrap_plan_rejects_partial_persistence(tmp_path):
    scoring = SimpleNamespace(metric_eligible=np.array([[False, True], [False, False]]))
    plan = BootstrapPlan.create(
        ["0->1"], validation_fold="fold_2016", metric_universe_row_count=1
    )
    directory = tmp_path / "fold_2016"
    directory.mkdir()
    (directory / f"{plan.universe_hash}.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ArtifactError, match="partially present"):
        load_or_create_metric_plan(scoring, fold_id="fold_2016", root=tmp_path)


def test_broad_objective_helper_uses_2se_selected_not_final_checkpoint():
    from Tuning.orchestration import _selected_checkpoint_score

    plan = BootstrapPlan.create(["0->1"])
    result = NeuralTrialResult(
        scores=(
            CheckpointScore(1, 0.10, np.full(500, 0.10), 0.0, plan.plan_id),
            CheckpointScore(5, 0.40, np.full(500, 0.40), 0.0, plan.plan_id),
        ),
        checkpoint_selection=CheckpointSelection(1, 1, 0.10, 0.0, 0.10, (1,)),
        full_trajectory_complete=True,
        model_seed=42,
        bootstrap_plan=plan,
    )
    assert _selected_checkpoint_score(result).epoch == 1
    assert _selected_checkpoint_score(result).point_log_mae == 0.10
    assert result.scores[-1].point_log_mae == 0.40


def test_generic_production_dispatch_rejects_single_condition_fusion(tmp_path):
    from Tuning.orchestration import run_production_study

    with pytest.raises(ArtifactError, match="run_joint_fusion_study"):
        run_production_study(
            "fusion",
            protocol_run_id="run",
            output_root=tmp_path,
            graph_dir=tmp_path,
            node_universe_hash="nodes",
        )


def test_rf_hpo_and_teacher_builder_share_exact_ordered_schema():
    raw = np.array([
        [[np.nan, 2.0], [1.0, np.nan]],
        [[np.nan, 3.0], [0.0, np.nan]],
        [[np.nan, 4.0], [2.0, np.nan]],
    ])
    observed = np.isfinite(raw)
    state = np.where(observed, raw, 0.0)
    mask = np.array([[False, True], [True, False]])
    first = build_rf_feature_rows(
        raw_targets=raw,
        observed_mask=observed,
        finite_state=state,
        training_edge_mask=mask,
        years=(1995, 1996, 1997),
    )
    second = build_rf_feature_rows(
        raw_targets=raw.copy(),
        observed_mask=observed.copy(),
        finite_state=state.copy(),
        training_edge_mask=mask.copy(),
        years=(1995, 1996, 1997),
    )
    assert RF_FEATURE_COLUMNS == ("lag_log1p_flow",)
    assert first.columns.tolist() == second.columns.tolist()
    np.testing.assert_allclose(
        first[list(RF_FEATURE_COLUMNS)], second[list(RF_FEATURE_COLUMNS)]
    )


def test_single_layer_tower_dropout_is_operational():
    tower_b = NodeExpertNetwork(2, 2, 2, 3, 3, 3, dropout=0.8)
    inputs = torch.ones(16, 4, 2)
    tower_b.train()
    first = tower_b(inputs, inputs, inputs)[1]
    second = tower_b(inputs, inputs, inputs)[1]
    assert not torch.equal(first, second)
    tower_b.eval()
    assert torch.equal(
        tower_b(inputs, inputs, inputs)[1],
        tower_b(inputs, inputs, inputs)[1],
    )

    tower_c = EdgeExpertNetwork(2, 2, 4, 3, dropout=0.8)
    static = torch.ones(16, 2)
    dynamic = torch.ones(16, 3, 2)
    tower_c.train()
    assert not torch.equal(
        tower_c(static, dynamic)[2],
        tower_c(static, dynamic)[2],
    )


def test_tower_a_edge_dropout_changes_actual_message_passing_edges():
    from Tuning.adapters.tower_a import TowerAAdapter

    edge_index = torch.tensor([[0, 0, 1, 2], [1, 2, 2, 0]])
    edge_attr = torch.ones(4, 2)
    unchanged_index, unchanged_attr, unchanged_count = TowerAAdapter._drop_edges(
        edge_index, edge_attr, 0.0
    )
    assert unchanged_count == 4
    assert torch.equal(unchanged_index, edge_index)
    torch.manual_seed(3)
    dropped_index, dropped_attr, dropped_count = TowerAAdapter._drop_edges(
        edge_index, edge_attr, 0.75
    )
    assert 1 <= dropped_count < 4
    assert dropped_index.shape[1] == dropped_attr.shape[0] == dropped_count


def test_tower_c_requires_complete_context_and_uses_raw_previous_log():
    from Tuning.adapters.tower_c import TowerCAdapter

    adapter = object.__new__(TowerCAdapter)
    adapter.features = SimpleNamespace(
        tower_c_static=np.ones((2, 2, 1)),
        tower_c_dynamic=np.ones((2, 2, 4, 1)),
    )
    raw = np.full((3, 2, 2), np.nan)
    observed = np.zeros_like(raw, dtype=bool)
    raw[:, 0, 1] = [1.0, 3.0, 7.0]
    observed[:, 0, 1] = True
    fold = SimpleNamespace(training=SimpleNamespace(
        years=(1995, 1996, 1997),
        raw_targets=raw,
        observed_mask=observed,
        training_edge_mask=np.array([[False, True], [False, False]]),
    ))
    _, _, target_log, previous_log = adapter._samples(fold, 2)
    np.testing.assert_allclose(target_log, [np.log1p(7.0)])
    np.testing.assert_allclose(previous_log, [np.log1p(3.0)])
    fold.training.observed_mask[0, 0, 1] = False
    with pytest.raises(ArtifactError, match="no eligible"):
        adapter._samples(fold, 2)


def test_tower_bundle_roundtrip_and_hash_validation(tmp_path):
    states = {
        family: {"weight": torch.tensor([index], dtype=torch.float32)}
        for index, family in enumerate(("tower_a", "tower_b", "tower_c"))
    }
    configs = {
        family: {"width": index + 1}
        for index, family in enumerate(("tower_a", "tower_b", "tower_c"))
    }
    bundle = build_tower_state_bundle(
        states=states,
        configs=configs,
        feature_hash="feature",
        fold_id="fold_2016",
        seed=42,
        node_order_hash="nodes",
        preprocessor_hash="pre",
    )
    write_tower_state_bundle(tmp_path, bundle)
    loaded = load_tower_state_bundle(tmp_path)
    assert loaded["bundle_hash"] == bundle["bundle_hash"]
    assert loaded["state_hashes"] == bundle["state_hashes"]


def test_study_fingerprint_covers_minakawa_common_and_variant_fields():
    expected = sha256_json({
        **__import__(
            "Scientific_Protocol.constants", fromlist=["LOCKED_SEARCH_SPACES"]
        ).LOCKED_SEARCH_SPACES["minakawa_common"],
        **__import__(
            "Scientific_Protocol.constants", fromlist=["LOCKED_SEARCH_SPACES"]
        ).LOCKED_SEARCH_SPACES["minakawa_mlp_rich"],
    })
    assert search_space_fingerprint("minakawa_mlp_rich") == expected
    run = StudyRun("tower_a", "run")
    first = study_compatibility(run, source_hashes={"x": "one"})
    second = study_compatibility(run, source_hashes={"x": "two"})
    assert first["source_hashes"] != second["source_hashes"]


def test_resume_runs_only_unconsumed_locked_budget():
    class State:
        def __init__(self, name):
            self.name = name

    class Study:
        def __init__(self):
            self.trials = [
                SimpleNamespace(state=State("COMPLETE")),
                SimpleNamespace(state=State("PRUNED")),
            ]
            self.requested = None

        def optimize(self, objective, n_trials, catch):
            self.requested = n_trials

    study = Study()
    run_broad_trials(StudyRun("tower_a", "run"), lambda *_: 0.0, study=study)
    assert study.requested == StudyRun("tower_a", "run").contract.broad_trials - 2


def test_explicitly_infeasible_failed_trials_consume_locked_broad_budget():
    class State:
        def __init__(self, name):
            self.name = name

    class Study:
        def __init__(self, trials):
            self.trials = trials
            self.requested = None

        def optimize(self, objective, n_trials, catch):
            self.requested = n_trials

    def trial(state, attrs=None):
        return SimpleNamespace(state=State(state), user_attrs=attrs or {})

    infeasible = {"infeasible": True, "infeasibility_reason": "nonfinite_gradient"}
    complete_budget = Study([trial("COMPLETE") for _ in range(40)] + [
        trial("FAIL", infeasible) for _ in range(10)
    ])
    run_broad_trials(StudyRun("tower_a", "run"), lambda *_: 0.0, study=complete_budget)
    assert complete_budget.requested is None

    partial_budget = Study([trial("COMPLETE") for _ in range(35)] + [
        trial("FAIL", infeasible) for _ in range(5)
    ])
    run_broad_trials(StudyRun("tower_a", "run"), lambda *_: 0.0, study=partial_budget)
    assert partial_budget.requested == 10


@pytest.mark.parametrize(
    ("attrs", "trial_count"),
    [
        ({}, 41),
        ({"infeasible": False}, 1),
        ({"infeasible": True}, 1),
        ({"infeasible": True, "infeasibility_reason": ""}, 1),
    ],
    ids=("missing_metadata", "explicitly_feasible", "missing_reason", "empty_reason"),
)
def test_unexpected_failed_trials_fail_closed_before_broad_resume(attrs, trial_count):
    class State:
        def __init__(self, name):
            self.name = name

    class Study:
        def __init__(self):
            self.trials = [
                *[SimpleNamespace(state=State("COMPLETE"), user_attrs={}) for _ in range(trial_count - 1)],
                SimpleNamespace(state=State("FAIL"), user_attrs=attrs),
            ]

        def optimize(self, objective, n_trials, catch):
            raise AssertionError("unexpected failed studies must not launch replacement trials")

    with pytest.raises(ArtifactError, match="unexpected failed trial"):
        run_broad_trials(StudyRun("tower_a", "run"), lambda *_: 0.0, study=Study())


def test_infeasible_broad_objective_marks_real_optuna_failure_for_resume():
    optuna = pytest.importorskip("optuna")
    study = optuna.create_study(direction="minimize")
    for _ in range(StudyRun("tower_a", "run").contract.broad_trials - 1):
        study.add_trial(optuna.trial.create_trial(state=optuna.trial.TrialState.COMPLETE, value=0.0))

    def objective(trial, seed):
        raise InfeasibleTrialError("nonfinite_gradient", {"epoch": 1})

    run_broad_trials(StudyRun("tower_a", "run"), objective, study=study)
    failed = study.trials[-1]
    assert failed.state == optuna.trial.TrialState.FAIL
    assert failed.user_attrs == {
        "infeasible": True,
        "infeasibility_reason": "nonfinite_gradient",
        "infeasibility_diagnostics": {"epoch": 1},
    }


def test_artifact_error_failure_blocks_real_optuna_study_resume():
    optuna = pytest.importorskip("optuna")
    study = optuna.create_study(direction="minimize")
    for _ in range(StudyRun("tower_a", "run").contract.broad_trials - 1):
        study.add_trial(optuna.trial.create_trial(state=optuna.trial.TrialState.COMPLETE, value=0.0))

    def failing_objective(trial, seed):
        raise ArtifactError("operational failure")

    with pytest.raises(ArtifactError, match="operational failure"):
        run_broad_trials(StudyRun("tower_a", "run"), failing_objective, study=study)
    assert study.trials[-1].state == optuna.trial.TrialState.FAIL
    with pytest.raises(ArtifactError, match="unexpected failed trial"):
        run_broad_trials(StudyRun("tower_a", "run"), lambda *_: 0.0, study=study)


@pytest.mark.parametrize("state", ("RUNNING", "WAITING"))
def test_stale_optuna_states_fail_closed_before_broad_budget_changes(state):
    class State:
        def __init__(self, name):
            self.name = name

    class Study:
        trials = [SimpleNamespace(state=State(state))]

        def optimize(self, objective, n_trials, catch):
            raise AssertionError("stale studies must not launch replacement trials")

    with pytest.raises(ArtifactError, match="stale active trials"):
        run_broad_trials(StudyRun("tower_a", "run"), lambda *_: 0.0, study=Study())


def test_minakawa_anchors_are_enqueued_once_inside_locked_budget():
    from Tuning.study import _enqueue_minakawa_anchors_once

    class Study:
        def __init__(self):
            self.trials = []
            self.user_attrs = {}

        def enqueue_trial(self, params, user_attrs):
            self.trials.append(SimpleNamespace(
                params={},
                system_attrs={"fixed_params": dict(params)},
                user_attrs=dict(user_attrs),
            ))

        def set_user_attr(self, key, value):
            self.user_attrs[key] = value

    study = Study()
    run = StudyRun("minakawa_mlp_rich", "run")
    _enqueue_minakawa_anchors_once(study, run)
    _enqueue_minakawa_anchors_once(study, run)
    assert len(study.trials) == 2
    assert {trial.system_attrs["fixed_params"]["encoder_layers"] for trial in study.trials} == {1, 2}
    assert all(
        trial.user_attrs["counts_inside_locked_budget"] is True
        for trial in study.trials
    )


def test_actual_libmtl_cagrad_populates_parameter_gradients():
    model = torch.nn.Linear(2, 1)
    x = torch.tensor([[1.0, 2.0], [2.0, 1.0]])
    prediction = model(x).reshape(-1)
    losses = [
        ((prediction - float(offset)) ** 2).mean()
        for offset in range(7)
    ]
    apply_cagrad(model, losses, alpha=0.4)
    assert all(parameter.grad is not None for parameter in model.parameters())
    assert all(torch.isfinite(parameter.grad).all() for parameter in model.parameters())


def test_fusion_post_burn_in_lrs_decay_without_manual_reset():
    tower_a = torch.nn.Parameter(torch.tensor(1.0))
    tower_b = torch.nn.Parameter(torch.tensor(1.0))
    tower_c = torch.nn.Parameter(torch.tensor(1.0))
    fusion = torch.nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.SGD([
        {"name": "tower_a", "params": [tower_a], "lr": 0.0},
        {"name": "tower_b", "params": [tower_b], "lr": 0.0},
        {"name": "tower_c", "params": [tower_c], "lr": 0.0},
        {"name": "fusion", "params": [fusion], "lr": 0.0},
    ])
    enable_post_burn_in_optimizer_groups(
        optimizer, tower_a_lr=0.0001, tower_b_lr=0.0002,
        tower_c_lr=0.0003, fusion_lr=0.002,
    )
    assert [group["lr"] for group in optimizer.param_groups] == [0.0001, 0.0002, 0.0003, 0.002]
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.5)
    for _ in range(100):
        optimizer.step()
        scheduler.step()
    assert [group["lr"] for group in optimizer.param_groups] == [0.00005, 0.0001, 0.00015, 0.001]


def test_fusion_cagrad_uses_seven_or_eight_real_tasks_only():
    base = [torch.tensor(float(index), requires_grad=True) for index in range(7)]
    assert len(append_available_kd_task(base, None)) == 7
    assert len(append_available_kd_task(base, torch.tensor(1.0, requires_grad=True))) == 8


def test_fusion_teacher_join_is_keyed_and_student_has_no_rf_estimator():
    import pandas as pd
    import Tuning.adapters.fusion as fusion_module
    from Tuning.adapters.fusion import FusionAdapter

    assert not hasattr(fusion_module, "build_estimator")
    adapter = object.__new__(FusionAdapter)
    adapter.selected_rf_config_hash = "rf-config"
    adapter.teacher_frame = pd.DataFrame([
        {
            "target_year": 2001, "source_idx": 1, "destination_idx": 0,
            "pred_log": 9.0, "available_mask": True, "fitted_mask": True,
            "selected_rf_config_hash": "rf-config",
        },
        {
            "target_year": 2000, "source_idx": 0, "destination_idx": 1,
            "pred_log": 4.0, "available_mask": True, "fitted_mask": True,
            "selected_rf_config_hash": "rf-config",
        },
    ])
    residual, available = adapter._teacher_targets({
        "target_year": np.array([2000, 2001]),
        "source_idx": np.array([0, 1]),
        "destination_idx": np.array([1, 0]),
        "reference": np.array([1.0, 2.0]),
    })
    np.testing.assert_allclose(residual, [3.0, 7.0])
    assert available.tolist() == [True, True]


def test_trial_artifact_roundtrip_is_hash_checked_and_resumable(tmp_path):
    from Tuning.orchestration import (
        _load_completed_trial_result,
        _trial_fold_root,
        _write_trial_fold_artifacts,
    )

    class Manifest:
        node_order_hash = "nodes"
        data_hash = "data"

        def to_dict(self):
            return {"fold_id": "fold_2016", "data_hash": self.data_hash}

    class Scorer:
        def score(self, prediction):
            return SimpleNamespace(
                raw_targets=np.array([[np.nan, 2.0], [np.nan, np.nan]]),
                observed_mask=np.array([[False, True], [False, False]]),
                metric_eligible=np.array([[False, True], [False, False]]),
            )

    fold = SimpleNamespace(fold_id="fold_2016", validation_year=2016)
    bundle = SimpleNamespace(
        prediction_eligible=np.array([[False, True], [False, False]]),
        fold_manifest=Manifest(),
        _scorer=Scorer(),
    )
    features = SimpleNamespace(
        feature_hash="feature",
        production_eligible=False,
        provenance={},
        preprocessors={},
    )
    plan = BootstrapPlan.create(
        ["0->1"], validation_fold="fold_2016", metric_universe_row_count=1
    )
    bootstrap_root = tmp_path / "bootstrap_plans"
    plan_dir = bootstrap_root / "fold_2016"
    plan.save(
        plan_dir / f"{plan.universe_hash}.npz",
        plan_dir / f"{plan.universe_hash}.json",
    )
    result = NeuralTrialResult(
        scores=(
            CheckpointScore(1, 0.1, np.full(500, 0.1), 0.0, plan.plan_id, "state"),
        ),
        checkpoint_selection=CheckpointSelection(1, 1, 0.1, 0.0, 0.1, (1,)),
        full_trajectory_complete=True,
        model_seed=42,
        checkpoint_states={1: {"weight": torch.ones(1)}},
        checkpoint_diagnostics={1: {"ok": True}},
        validation_predictions={1: np.array([[0.0, 1.0], [0.0, 0.0]])},
        validation_corridor_ids={1: ("0->1",)},
        bootstrap_plan=plan,
    )
    study_root = tmp_path / "studies" / "tower_a"
    _write_trial_fold_artifacts(
        study_root=study_root,
        trial_number=3,
        config={"x": 1},
        fold=fold,
        bundle=bundle,
        features=features,
        seed=42,
        result=result,
        condition="shortlist",
    )
    run_root = _trial_fold_root(
        study_root,
        trial_number=3,
        fold_id="fold_2016",
        seed=42,
        condition="shortlist",
    )
    loaded = _load_completed_trial_result(
        run_root, bootstrap_plan_root=bootstrap_root
    )
    assert loaded.checkpoint_selection.chosen_epoch == 1
    assert torch.equal(loaded.checkpoint_states[1]["weight"], torch.ones(1))
    prediction_path = next(
        (run_root / "validation_predictions").glob("*.parquet")
    )
    prediction_path.write_bytes(b"corrupt")
    with pytest.raises(ArtifactError, match="prediction-ledger hash"):
        _load_completed_trial_result(run_root, bootstrap_plan_root=bootstrap_root)


def test_plan1_finalizer_publishes_only_complete_hash_valid_registry(tmp_path, monkeypatch):
    import pandas as pd

    from Scientific_Protocol.artifacts import atomic_write_json, sha256_file
    from Scientific_Protocol.constants import TUNER_CONTRACTS
    from Scientific_Protocol.manifest import write_protocol_manifest
    from Scientific_Protocol.registry import (
        SELECTED_FAMILIES,
        validate_selection_registry,
        write_selected_configuration,
    )
    from Scientific_Protocol.selection import (
        build_selected_configuration,
        derive_final_epoch,
    )
    from Scientific_Protocol.teacher_ledger import write_teacher_ledger
    from Scientific_Protocol.protocol_paths import store_protocol_artifact
    from Tuning.finalize_plan1 import finalize

    protocol_root = tmp_path / "run"
    write_protocol_manifest(
        protocol_root, source_tree_hash="tree", node_universe_hash="nodes"
    )
    shortlist_base = {
        "trial_ids": [f"trial_{index}" for index in range(5)],
        "config_hashes": [sha256_json({"index": index}) for index in range(5)],
        "selected_trial_id": "trial_0",
    }
    configurations = {}
    for family in SELECTED_FAMILIES:
        study_key = "fusion" if family == "fusion_shared" else family
        study_dir = protocol_root / "studies" / study_key
        artifact = study_dir / "selected.pt"
        artifact.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"family": family}, artifact)
        if family == "random_forest":
            decisions = []
            final_budget = None
        elif family == "fusion_shared":
            rows = [
                {"fold_id": f"fold_{year}", "seed": seed, "selected_epoch": 5}
                for seed in (11, 42, 73) for year in (2016, 2017, 2018)
            ]
            decisions = {"rolling": rows, "rf_distill": rows}
            final_budget = {"rolling": 5, "rf_distill": 5}
        else:
            contract = TUNER_CONTRACTS[study_key]
            epoch = int(contract.checkpoint_interval)
            decisions = [
                {"fold_id": f"fold_{year}", "seed": seed, "selected_epoch": epoch}
                for seed in (11, 42, 73) for year in (2016, 2017, 2018)
            ]
            final_budget = derive_final_epoch(
                [epoch] * 9,
                interval=epoch,
                maximum_epoch=int(contract.max_epochs),
            )
        reranking = [
            {"fold_id": f"fold_{year}", "seed": seed}
            for seed in (11, 42, 73) for year in (2016, 2017, 2018)
        ]
        shortlist = {
            **shortlist_base,
            "reranking_rows": reranking,
            "selected_checkpoint_decisions": decisions,
        }
        selected = build_selected_configuration(
            model_family=family,
            selected_parameters=(
                default_configuration("fusion")
                if family == "fusion_shared"
                else {}
            ),
            shortlist_result=shortlist,
            final_epoch_budget=final_budget,
            seed_manifest={"selected_seed": None},
            source_hashes={"source": "x"},
            data_hashes={"fold": "data"},
            fold_hashes={"fold": "hash"},
            selected_artifact_sha256=sha256_file(artifact),
            git_commit_or_tree_hash="tree",
            selected_artifact_path=store_protocol_artifact(protocol_root, artifact),
        )
        write_selected_configuration(
            study_dir / "selected_configuration.json",
            selected,
            protocol_root=protocol_root,
        )
        atomic_write_json(study_dir / "study_manifest.json", {"family": family})
        atomic_write_json(study_dir / "COMPLETED.json", {
            "study_manifest_sha256": sha256_file(study_dir / "study_manifest.json"),
            "selected_configuration_sha256": sha256_file(
                study_dir / "selected_configuration.json"
            ),
        })
        configurations[family] = selected
    rf_hash = sha256_json(
        configurations["random_forest"]["selected_parameters"]
    )
    teacher_root = protocol_root / "teacher_ledgers" / "rf_selected_v1"
    teacher = pd.DataFrame([{
        "target_year": 1996, "source_idx": 0, "destination_idx": 1,
        "pred_log": 1.0, "generated_mask": True, "fitted_mask": True,
        "available_mask": True, "fit_cutoff_year": 1995,
        "train_start_year": 1995, "train_row_count": 1,
        "selected_rf_config_hash": rf_hash, "rf_random_state": 42,
    }])
    write_teacher_ledger(
        teacher,
        teacher_root,
        selected_rf_config_hash=rf_hash,
        source_hashes={"source": "x"},
        data_hashes={"data": "x"},
        fold_hash="fold",
        git_commit_or_tree_hash="tree",
    )
    other_cwd = tmp_path / "different-cwd"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)
    registry_path = finalize(
        protocol_root=protocol_root, teacher_ledger_root=teacher_root
    )
    registry = validate_selection_registry(registry_path)
    assert set(registry["selected_configurations"]) == set(SELECTED_FAMILIES)
    assert all(
        not Path(config["selected_artifact_path"]).is_absolute()
        for config in registry["selected_configurations"].values()
    )
    assert not Path(registry["teacher_ledger"]["path"]).is_absolute()
