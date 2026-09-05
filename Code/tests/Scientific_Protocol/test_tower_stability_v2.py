import numpy as np
import pytest
import torch
from torch import nn

from Models.tower_b import NodeExpertNetwork, TowerB_NodeExpert
from Scientific_Protocol.artifacts import ArtifactError
from Scientific_Protocol.constants import (
    DEVELOPMENT_FOLDS, MODEL_INTERFACE_VERSION, OUTER_TEST_YEARS,
    SHORTLIST_SEEDS, TOWER_AB_HPO_STABILITY_POLICY, protocol_manifest_payload,
)
from Scientific_Protocol.selection import select_stable_candidate, stability_summary
from Tuning.stability import InfeasibleTrialError, assert_finite_tensor, norm_summary
from Tuning.study import run_shortlist_trials
from Tuning.trajectory import ValidationTrajectory, run_neural_trial


def test_tower_a_boundary_layernorm_is_affine_checkpointed_and_used():
    pytest.importorskip("torch_geometric")
    from Models.tower_a import ResidualGATEncoder, VICRegProjector

    model = ResidualGATEncoder(3, 2, 4, num_layers=2, heads=1, dropout=0.0, device="cpu")
    x = torch.randn(3, 3)
    edge_index = torch.tensor([[0, 1, 2], [1, 2, 0]])
    edge_attr = torch.ones(3, 2)
    raw, normalized = model.forward_representations(x, edge_index, edge_attr)
    assert isinstance(model.representation_norm, nn.LayerNorm)
    assert model.representation_norm.elementwise_affine
    assert model.representation_norm.weight.requires_grad
    assert "representation_norm.weight" in model.state_dict()
    assert torch.equal(model(x, edge_index, edge_attr), normalized)
    projector = VICRegProjector(4, expand_dim=4, device="cpu")
    assert projector(normalized).shape == (3, 4)
    assert not torch.equal(raw, normalized)


def test_finite_raw_norm_has_no_feasibility_cutoff():
    summary = norm_summary(torch.full((4, 3), 1e30))
    assert summary["finite"] is True
    assert summary["max"] > 1e30


def test_nonfinite_gradient_path_is_infeasible():
    parameter = nn.Parameter(torch.tensor(1.0))
    parameter.grad = torch.tensor(float("inf"))
    with pytest.raises(RuntimeError):
        torch.nn.utils.clip_grad_norm_([parameter], 1.0, error_if_nonfinite=True)
    with pytest.raises(InfeasibleTrialError, match="nonfinite_tensor"):
        assert_finite_tensor(parameter.grad, label="gradient")


def test_tower_b_branch_norms_are_independent_and_outside_gru_cells():
    model = NodeExpertNetwork(2, 3, 4, 5, 6, 7, dropout=0.0)
    assert all(isinstance(value, nn.LayerNorm) for value in (
        model.norm_econ, model.norm_conf, model.norm_soc,
    ))
    assert len({id(model.norm_econ), id(model.norm_conf), id(model.norm_soc)}) == 3
    assert not any(isinstance(module, nn.LayerNorm) for module in model.gru_econ.modules())
    assert {"norm_econ.weight", "norm_conf.weight", "norm_soc.weight"} <= set(model.state_dict())


def test_tower_b_ordinary_dropout_remains_deterministic_inference():
    model = NodeExpertNetwork(2, 2, 2, 3, 3, 3, dropout=0.8)
    x = torch.ones(8, 4, 2)
    assert model.gru_econ.dropout == 0.0
    assert isinstance(model.representation_dropout, nn.Dropout)
    model.eval()
    assert torch.equal(model(x, x, x)[1], model(x, x, x)[1])


def test_tower_b_clip_runs_before_optimizer_step(monkeypatch):
    trainer = TowerB_NodeExpert(2, 2, 2, 3, 3, 3, dropout=0.0, device="cpu")
    calls = []
    original_clip = torch.nn.utils.clip_grad_norm_
    original_step = trainer.optimizer.step

    def clip(parameters, maximum, *, error_if_nonfinite):
        assert any(parameter.grad is not None for parameter in parameters)
        calls.append("clip")
        return original_clip(parameters, maximum, error_if_nonfinite=error_if_nonfinite)

    def step(*args, **kwargs):
        calls.append("step")
        return original_step(*args, **kwargs)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", clip)
    monkeypatch.setattr(trainer.optimizer, "step", step)
    inputs = {name: torch.ones(4, 3, 2) for name in ("x_econ", "x_conf", "x_soc")}
    targets = {name: torch.ones(4, 2) for name in ("x_econ", "x_conf", "x_soc")}
    trainer.fit(inputs, targets, epochs=1, batch_size=4)
    assert calls == ["clip", "step"]


def test_locked_stability_score_and_worst_tie_break():
    summary = stability_summary([1.0, 2.0, 3.0])
    assert summary["mean_validation_loss"] == 2.0
    assert summary["validation_loss_std"] == pytest.approx(np.std([1.0, 2.0, 3.0], ddof=0))
    assert summary["stability_score"] == pytest.approx(2.0 + 0.5 * np.std([1.0, 2.0, 3.0], ddof=0))
    selected = select_stable_candidate([
        {"candidate_id": "lucky", "trial_number": 1, "feasible": True, "validation_losses": [0.7, 1.7]},
        {"candidate_id": "stable", "trial_number": 2, "feasible": True, "validation_losses": [1.05, 1.05]},
    ])
    assert selected["selected_candidate_id"] == "stable"
    tied = select_stable_candidate([
        {"candidate_id": "worse", "trial_number": 1, "feasible": True, "validation_losses": [1.0, 3.0]},
        {"candidate_id": "better", "trial_number": 2, "feasible": True, "validation_losses": [1.75, 2.75]},
    ])
    assert tied["selected_candidate_id"] == "better"


def test_infeasible_candidate_cannot_win_and_all_infeasible_fails():
    selected = select_stable_candidate([
        {"candidate_id": "failed", "trial_number": 1, "feasible": False, "validation_losses": [0.0]},
        {"candidate_id": "valid", "trial_number": 2, "feasible": True, "validation_losses": [3.0]},
    ])
    assert selected["selected_candidate_id"] == "valid"
    with pytest.raises(Exception, match="Every Tower-A/B candidate is infeasible"):
        select_stable_candidate([{"candidate_id": "failed", "feasible": False, "validation_losses": []}])


def test_confirmation_uses_locked_three_seed_by_three_fold_protocol():
    seen = []
    run_shortlist_trials([{"x": 1}], lambda config, seed, fold: seen.append((seed, fold)))
    assert {seed for seed, _ in seen} == set(SHORTLIST_SEEDS)
    assert {fold for _, fold in seen} == {"fold_2016", "fold_2017", "fold_2018"}
    assert len(seen) == 9


def test_tower_hpo_development_folds_exclude_outer_test_years():
    assert max(fold.validation_year for fold in DEVELOPMENT_FOLDS) < min(OUTER_TEST_YEARS)


def test_tower_hpo_manifest_freezes_stability_policy():
    payload = protocol_manifest_payload(
        source_tree_hash="source", node_universe_hash="nodes", created_at_utc="now",
    )
    assert payload["tower_ab_hpo_stability_policy"] == dict(TOWER_AB_HPO_STABILITY_POLICY)
    assert payload["tower_ab_hpo_stability_policy"] == {
        "numerical_feasibility": "mandatory",
        "score_formula": "mean_validation_loss + 0.5 * validation_loss_std",
        "stability_lambda": 0.5,
        "validation_loss_std": "population_std_ddof_0",
        "broad_model_seed": 42,
        "confirmation_seeds": [11, 42, 73],
        "infeasible_required_fold_or_seed": "disqualifies_candidate",
        "first_tie_break_after_stability_score": "worst_validation_loss",
    }


def _probe_capability():
    eligible = np.array([[False, True], [False, False]])
    raw = np.full((3, 2, 2), np.nan)
    raw[:, 0, 1] = (1.0, 2.0, 3.0)
    observed = np.isfinite(raw)
    training = type("Training", (), {
        "years": (1995, 1996, 1997),
        "raw_targets": raw,
        "observed_mask": observed,
        "training_edge_mask": eligible,
    })()
    prediction = type("Prediction", (), {"prediction_eligible": eligible})()
    return type("Capability", (), {
        "fold_id": "fold_2016", "training": training, "prediction": prediction,
    })()


def test_nonfinite_required_tower_prediction_is_infeasible_before_scoring():
    fold = _probe_capability()
    fold.prediction.prediction_eligible = np.array([[False, True], [True, False]])

    class Adapter:
        interface_version = MODEL_INTERFACE_VERSION
        requires_finite_validation_predictions = True

        def fit_trajectory(self, *_args, **_kwargs):
            # One required prediction is NaN while another is finite and exact.
            prediction = np.zeros((2, 2), dtype=np.float64)
            prediction[0, 1] = np.nan
            return {1: ValidationTrajectory(
                prediction, ("0->1",), "checkpoint", checkpoint_state={},
            )}

    class Scorer:
        def score(self, prediction):
            raise AssertionError("nonfinite required predictions must not reach scorer")

    with pytest.raises(InfeasibleTrialError) as error:
        run_neural_trial(
            Adapter(), fold, config={}, model_seed=42, checkpoint_epochs=(1,),
            bootstrap_plan=None, scorer=Scorer(),
        )
    assert error.value.reason == "nonfinite_validation_prediction"
    assert error.value.diagnostics == {
        "fold_id": "fold_2016",
        "nonfinite_required_prediction_count": 1,
        "required_prediction_count": 2,
    }


def test_tower_a_candidate_representation_collapse_is_infeasible():
    from Tuning.adapters.tower_a import TowerAAdapter

    adapter = object.__new__(TowerAAdapter)
    fold = _probe_capability()
    with pytest.raises(InfeasibleTrialError) as error:
        adapter._probe(fold, [np.zeros((2, 2)), np.zeros((2, 2))], train_end=1997)
    assert error.value.reason == "zero_variance_probe_representation"


def test_tower_a_embedding_collapse_is_infeasible(monkeypatch):
    pytest.importorskip("torch_geometric")
    from torch_geometric.data import Data
    from Tuning.adapters.tower_a import TowerAAdapter

    adapter = object.__new__(TowerAAdapter)
    adapter.torch_device = torch.device("cpu")
    snapshots = [
        Data(
            x=torch.ones(2, 2),
            edge_index=torch.tensor([[0, 1], [1, 0]]),
            edge_attr=torch.ones(2, 2),
        )
        for _ in range(4)
    ]
    monkeypatch.setattr(adapter, "_snapshots", lambda _fold: snapshots)
    monkeypatch.setattr(
        adapter,
        "_encode_all",
        lambda *_args: ([np.zeros((2, 2)) for _ in snapshots], {}),
    )
    with pytest.raises(InfeasibleTrialError) as error:
        adapter.fit_trajectory(
            _probe_capability(),
            config={
                "hidden_dim": 2, "output_dim": 2, "gat_heads": 1, "layers": 2,
                "projector_dim": 2, "dropout": 0.0, "edge_dropout": 0.0,
                "augmentation_noise": 0.0, "gradient_clip_norm": 1.0,
            },
            model_seed=42,
            checkpoint_epochs=(1,),
        )
    assert error.value.reason == "embedding_collapse"
    assert error.value.diagnostics["effective_rank_ratio"] == 0.0


def test_tower_b_candidate_embedding_collapse_is_infeasible():
    from Tuning.adapters.tower_b import TowerBAdapter

    adapter = object.__new__(TowerBAdapter)
    adapter._embedding = lambda *_args, **_kwargs: (np.zeros((2, 2)), {})
    with pytest.raises(InfeasibleTrialError) as error:
        adapter._probe(_probe_capability(), model=None, inputs=None, sequence_length=1)
    assert error.value.reason == "embedding_collapse"
    assert error.value.diagnostics["effective_rank_ratio"] == 0.0


def test_structural_probe_failure_remains_artifact_error():
    from Tuning.adapters.tower_a import TowerAAdapter

    adapter = object.__new__(TowerAAdapter)
    fold = _probe_capability()
    fold.training.training_edge_mask = np.zeros((2, 2), dtype=bool)
    with pytest.raises(ArtifactError) as error:
        adapter._probe(fold, [np.zeros((2, 2)), np.zeros((2, 2))], train_end=1997)
    assert type(error.value) is ArtifactError


def _shortlist_study():
    state = type("State", (), {"name": "COMPLETE"})
    return type("Study", (), {"trials": [
        type("Trial", (), {"number": index, "state": state(), "params": {"index": index}, "value": float(index), "user_attrs": {}})()
        for index in range(5)
    ]})()


def _shortlist_inputs():
    fold = type("Fold", (), {"fold_id": "fold_2016", "validation_year": 2016})()
    bundle = type("Bundle", (), {
        "adapter_capability": lambda self: object(), "_scorer": object(),
    })()
    return [(fold, bundle)], {"fold_2016": object()}


def test_shortlist_infeasible_error_is_candidate_local(monkeypatch, tmp_path):
    import Tuning.orchestration as orchestration

    folds, features = _shortlist_inputs()
    calls = []
    monkeypatch.setattr(orchestration, "_load_completed_trial_result", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(orchestration, "adapter_for", lambda *_args, **_kwargs: object())

    def run_trial(*_args, **_kwargs):
        calls.append(True)
        if len(calls) == 1:
            raise InfeasibleTrialError("embedding_collapse", {"effective_rank_ratio": 0.0})
        raise ArtifactError("stop after confirming continuation")

    monkeypatch.setattr(orchestration, "run_neural_trial", run_trial)
    with pytest.raises(ArtifactError, match="stop after confirming continuation"):
        orchestration._run_shortlist_and_publish(
            "tower_a", study=_shortlist_study(), folds=folds, features=features,
            output_root=tmp_path, protocol_run_id="run", bootstrap_plan_root=tmp_path / "plans",
            protocol_root=tmp_path, device="cpu", device_record={"resolved_device": "cpu"},
        )
    assert len(calls) == 2
    assert (tmp_path / "shortlist_runs" / "trial_0" / "fold_2016" / "seed_11" / "shortlist" / "INFEASIBLE.json").exists()


def test_shortlist_artifact_error_fails_closed(monkeypatch, tmp_path):
    import Tuning.orchestration as orchestration

    folds, features = _shortlist_inputs()
    monkeypatch.setattr(orchestration, "_load_completed_trial_result", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(orchestration, "adapter_for", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(
        orchestration, "run_neural_trial",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(ArtifactError("protocol invariant failed")),
    )
    with pytest.raises(ArtifactError, match="protocol invariant failed"):
        orchestration._run_shortlist_and_publish(
            "tower_a", study=_shortlist_study(), folds=folds, features=features,
            output_root=tmp_path, protocol_run_id="run", bootstrap_plan_root=tmp_path / "plans",
            protocol_root=tmp_path, device="cpu", device_record={"resolved_device": "cpu"},
        )
    assert not (tmp_path / "shortlist_runs").exists()
