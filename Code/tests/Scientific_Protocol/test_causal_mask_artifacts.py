import json

import numpy as np
import pytest

from build_data import (
    causal_reporting_expectation_mask,
    causal_training_edge_mask,
    write_causal_mask_artifacts,
)


def _fixture(tmp_path):
    years = (2014, 2015, 2016, 2017, 2018)
    n = 5
    flows = np.full((len(years), n, n), np.nan, dtype=np.float64)
    observed = np.zeros_like(flows, dtype=bool)
    universe = np.ones((n, n), dtype=bool)
    np.fill_diagonal(universe, False)
    universe[3, 4] = False

    # A: directly observed historical positive.  B: first positive in 2017.
    flows[0, 0, 1] = 4.0; observed[0, 0, 1] = True
    flows[3, 0, 2] = 7.0; observed[3, 0, 2] = True
    # C: observed zero.  D: finite legacy-looking value without observation.
    flows[0, 1, 2] = 0.0; observed[0, 1, 2] = True
    flows[0, 2, 3] = 99.0
    flows[0, 3, 3] = 3.0; observed[0, 3, 3] = True
    flows[0, 3, 4] = 5.0; observed[0, 3, 4] = True

    flow_path = tmp_path / "bilateral_target_flows.npy"
    observed_path = tmp_path / "bilateral_target_observed_mask.npy"
    static_path = tmp_path / "static_prediction_universe.npy"
    labels_path = tmp_path / "node_labels.npy"
    np.save(flow_path, flows); np.save(observed_path, observed)
    np.save(static_path, universe); np.save(labels_path, np.array(["A", "B", "C", "D", "E"]))
    return years, flows, observed, universe, flow_path, observed_path, static_path, labels_path


def test_creator_owned_masks_respect_direct_observation_and_cutoff(tmp_path):
    years, flows, observed, universe, flow_path, observed_path, static_path, labels_path = _fixture(tmp_path)
    root = tmp_path / "causal_masks_v1"
    manifest = write_causal_mask_artifacts(
        flows=flows, observed_mask=observed, static_prediction_universe=universe,
        years=years, node_labels=np.load(labels_path).tolist(), output_root=root,
        input_flow_path=flow_path, observation_mask_path=observed_path,
        static_prediction_universe_path=static_path, node_order_path=labels_path,
        cutoffs=(2015, 2016, 2017, 2018),
    )
    train_2015 = np.load(root / "training" / "training_edge_mask_2015.npy")
    train_2016 = np.load(root / "training" / "training_edge_mask_2016.npy")
    train_2017 = np.load(root / "training" / "training_edge_mask_2017.npy")
    report_2015 = np.load(root / "reporting" / "reporting_expectation_mask_2015.npy")
    report_2017 = np.load(root / "reporting" / "reporting_expectation_mask_2017.npy")

    assert train_2015[0, 1] and train_2016[0, 1]              # A
    assert not train_2015[0, 2] and not train_2016[0, 2]
    assert train_2017[0, 2]                                  # B only from 2017
    assert not train_2017[1, 2] and not train_2017[2, 3]     # C zero, D fallback
    assert not train_2017[3, 3] and not train_2017[3, 4]     # diagonal, outside universe
    assert report_2015[0, 1] and report_2015[1, 2]           # A and observed-zero C
    assert not report_2015[0, 2] and not report_2015[2, 3]   # B future, D fallback
    assert report_2017[0, 2]
    assert np.all(train_2015 <= train_2016) and np.all(train_2016 <= train_2017)
    assert np.all(report_2015 <= report_2017)
    assert manifest["finite_fallback_used"] is False
    assert manifest["missing_interpreted_as_zero"] is False
    assert (root / "COMPLETED.json").exists()
    completion = json.loads((root / "COMPLETED.json").read_text())
    assert completion["completion_status"] == "complete"
    assert manifest["counts"]["training"]["2017"] == int(train_2017.sum())


def test_masks_are_pure_and_completed_artifacts_are_not_overwritten(tmp_path):
    years, flows, observed, universe, flow_path, observed_path, static_path, labels_path = _fixture(tmp_path)
    assert not causal_training_edge_mask(flows, observed, universe, years, 2016)[2, 3]
    assert causal_reporting_expectation_mask(observed, universe, years, 2015)[1, 2]
    root = tmp_path / "causal_masks_v1"
    kwargs = dict(
        flows=flows, observed_mask=observed, static_prediction_universe=universe,
        years=years, node_labels=np.load(labels_path).tolist(), output_root=root,
        input_flow_path=flow_path, observation_mask_path=observed_path,
        static_prediction_universe_path=static_path, node_order_path=labels_path,
        cutoffs=(2015,),
    )
    write_causal_mask_artifacts(**kwargs)
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        write_causal_mask_artifacts(**kwargs)


def test_creator_rejects_arrays_that_do_not_match_declared_artifacts(tmp_path):
    years, flows, observed, universe, flow_path, observed_path, static_path, labels_path = _fixture(tmp_path)
    tampered = flows.copy(); tampered[0, 0, 1] = 123.0
    with pytest.raises(ValueError, match="do not match the declared input-flow"):
        write_causal_mask_artifacts(
            flows=tampered, observed_mask=observed, static_prediction_universe=universe,
            years=years, node_labels=np.load(labels_path).tolist(), output_root=tmp_path / "out",
            input_flow_path=flow_path, observation_mask_path=observed_path,
            static_prediction_universe_path=static_path, node_order_path=labels_path, cutoffs=(2015,),
        )


def test_fusion_geometry_uses_one_invariant_optuna_distribution():
    optuna = pytest.importorskip("optuna")
    from Tuning.search_spaces import suggest_fusion_parameters

    seen = []
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=7))

    def objective(trial):
        params = suggest_fusion_parameters(trial)
        seen.append(params)
        return float(params["head_1"] + params["head_2"])

    study.optimize(objective, n_trials=12)
    assert len(seen) == 12
    assert all(params["head_2"] <= params["head_1"] for params in seen)
    assert all("head_geometry" in params for params in seen)
    assert "head_2" not in study.trials[0].params
    assert set(study.trials[0].distributions) >= {"head_geometry", "kd_coefficient"}
