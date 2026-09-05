import json

import pytest

from Scientific_Protocol.artifacts import ArtifactError, sha256_file
from Scientific_Protocol.fusion_parameters import normalize_fusion_parameters
from Scientific_Protocol.registry import write_selected_configuration
from Scientific_Protocol.selection import build_selected_configuration
from Tuning.orchestration import reconstruct_fusion_shortlist
from Tuning.search_spaces import suggest_fusion_parameters


def _completed_fusion_study():
    optuna = pytest.importorskip("optuna")
    study = optuna.create_study(direction="minimize")
    geometries = ("64x32", "64x64", "128x32", "128x64", "256x128")
    for index, geometry in enumerate(geometries):
        study.enqueue_trial({"head_geometry": geometry})

        def objective(trial, score=float(index)):
            suggest_fusion_parameters(trial)
            return score

        study.optimize(objective, n_trials=1)
    return study


def test_normalize_fusion_parameters_rejects_malformed_and_contradictory_values():
    assert normalize_fusion_parameters({"head_geometry": "128x64"}) == {
        "head_1": 128,
        "head_2": 64,
        "head_geometry": "128x64",
    }
    with pytest.raises(ArtifactError, match="Unsupported locked"):
        normalize_fusion_parameters({"head_geometry": "96x48"})
    with pytest.raises(ArtifactError, match="contradicts"):
        normalize_fusion_parameters(
            {"head_geometry": "128x64", "head_1": 64, "head_2": 64}
        )


def test_stored_optuna_params_flow_through_shortlist_reranking_and_selection(tmp_path):
    study = _completed_fusion_study()
    assert all("head_1" not in trial.params for trial in study.trials)
    assert all("head_2" not in trial.params for trial in study.trials)

    broad, shortlist, configs = reconstruct_fusion_shortlist(study)
    assert len(broad) == 5
    assert len(shortlist["trial_ids"]) == 5
    selected_id = shortlist["trial_ids"][0]
    selected = configs[selected_id]
    assert selected["head_geometry"] == "64x32"
    assert (selected["head_1"], selected["head_2"]) == (64, 32)

    artifact = tmp_path / "selected.pt"
    artifact.write_bytes(b"bounded integration artifact")
    decisions = [
        {"fold_id": f"fold_{year}", "seed": seed, "selected_epoch": 5}
        for seed in (11, 42, 73)
        for year in (2016, 2017, 2018)
    ]
    shortlist_result = {
        **shortlist,
        "selected_trial_id": selected_id,
        "reranking_rows": [
            {"fold_id": row["fold_id"], "seed": row["seed"]}
            for row in decisions
        ],
        "selected_checkpoint_decisions": {
            "rolling": decisions,
            "rf_distill": decisions,
        },
    }
    record = build_selected_configuration(
        model_family="fusion_shared",
        selected_parameters=study.trials[0].params,
        shortlist_result=shortlist_result,
        final_epoch_budget={"rolling": 5, "rf_distill": 5},
        seed_manifest={"selected_seed": None},
        source_hashes={"features": "features"},
        data_hashes={"fold": "data"},
        fold_hashes={"fold": "fold"},
        selected_artifact_sha256=sha256_file(artifact),
        selected_artifact_path=str(artifact),
        git_commit_or_tree_hash="bounded-test",
    )
    selected_path = tmp_path / "selected_configuration.json"
    write_selected_configuration(selected_path, record)
    serialized = json.loads(selected_path.read_text())
    assert serialized["selected_parameters"]["head_geometry"] == "64x32"
    assert serialized["selected_parameters"]["head_1"] == 64
    assert serialized["selected_parameters"]["head_2"] == 32
