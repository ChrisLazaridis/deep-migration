from __future__ import annotations

import json

import numpy as np

from configs.methodology import experiment_config_from_mapping
from Training.scope import build_expanding_scope


def _config(root):
    return experiment_config_from_mapping(
        {
            "run_id": "scope", "data_root": str(root), "output_root": str(root / "out"),
            "hpo_folds": [{"fold_id": "hist", "train_end_year": 1996, "validation_year": 1997}],
            "outer_evaluation_years": [1998, 1999], "hpo_trial_budgets": {"fusion": 1},
            "broad_seed": 42, "confirmation_seeds": [11], "final_seeds": [101],
            "enabled_model_families": ["tower_fusion"], "bootstrap_seed": 1,
            "bootstrap_repetitions": 2, "surge_threshold": 0.35, "device": "cpu",
        }
    )


def test_expanding_scope_uses_only_cutoff_history_and_grows_causal_masks(tmp_path):
    raw = np.full((5, 3, 3), np.nan)
    observed = np.zeros((5, 3, 3), dtype=bool)
    observed[:3, 0, 1] = True
    raw[:3, 0, 1] = [1.0, 0.0, 2.0]
    observed[3, 1, 2] = True
    raw[3, 1, 2] = 3.0
    legacy = np.ones((5, 3, 3))
    np.save(tmp_path / "bilateral_target_flows.npy", raw)
    np.save(tmp_path / "bilateral_target_observed_mask.npy", observed)
    np.save(tmp_path / "adj_matrices.npy", legacy)
    inference = np.ones((3, 3), dtype=bool)
    np.fill_diagonal(inference, False)
    np.save(tmp_path / "inference_edge_mask.npy", inference)
    np.save(tmp_path / "node_labels.npy", np.array(["A", "B", "C"]))
    (tmp_path / "dataset_metadata.txt").write_text("START_YEAR=1995\n")
    config = _config(tmp_path)

    scope_1998 = build_expanding_scope(config, 1998)
    scope_1999 = build_expanding_scope(config, 1999)
    assert scope_1998.years == (1995, 1996, 1997)
    assert 1998 not in scope_1998.years
    assert scope_1998.training_edge_mask[0, 1]
    assert not scope_1998.training_edge_mask[1, 2]
    assert scope_1999.years == (1995, 1996, 1997, 1998)
    assert scope_1999.training_edge_mask[1, 2]
    assert not np.any(np.diag(scope_1999.training_edge_mask))
    assert scope_1998.training_row_count < scope_1999.training_row_count
    assert "hash" not in str(scope_1999.__dict__).lower()
