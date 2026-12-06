from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from torch_geometric.data import Data

from Models.tower_a import ResidualGATEncoder
from Models.tower_b import NodeExpertNetwork
from Models.tower_c import EdgeExpertNetwork
from Scientific_Protocol.artifacts import (
    ArtifactError, atomic_write_json, sha256_array, sha256_file, sha256_json,
)
from Scientific_Protocol.constants import MODEL_INTERFACE_VERSION
from Scientific_Protocol.final_config import FinalSelectedConfiguration
from Scientific_Protocol.final_features import FinalFeatureBundle
from Scientific_Protocol.final_paths import FinalRunLayout
from Scientific_Protocol.features import FeatureProvenance
from Scientific_Protocol.preprocessing import FittedPreprocessorBundle
from Scientific_Protocol.final_registry import build_final_registry
from Scientific_Protocol.constants import FINAL_REPORTING_SEEDS
from Training.final_trainers.fusion import (
    _batch_indices,
    batch_partition_sizes,
    build_replay_plans,
    build_final_fusion_initialization,
    build_fusion_model,
    condition_reference_and_prob_features,
    join_teacher_rows,
    train_final_fusion_condition,
)
from Scientific_Protocol.model_io import (
    completion_path_for_manifest,
    extract_final_fusion_state,
    load_model,
    strict_load_final_fusion_state,
    strict_load_fusion_initial_student_state,
    validate_final_fusion_checkpoint,
    validate_model_manifest,
)
from Scientific_Protocol.training_logs import validate_training_logs
from Training.final_trainers.towers import (
    train_final_tower_a,
    train_final_tower_b,
    train_final_tower_c,
)
from Training.repository_backend import RepositoryFinalTrainingBackend
from Training.repository_backend import RepositoryBackendTestContract
from Training.run_final_training import _execute_with_repository_backend
from Training.run_final_training import build_parser
from Training.run_final_training import _validate_unit_identity


def _record(family: str, parameters: dict, budget):
    return {
        "selected_parameters": parameters,
        "final_epoch_budget": budget,
        "selected_artifact_path": f"selection/{family}.json",
        "selected_artifact_sha256": "a" * 64,
        "final_budget_derivation": {"selected": budget},
        "source_hashes": {"source": "b" * 64},
        "data_hashes": {"data": "c" * 64},
        "fold_hash": "d" * 64,
        "model_interface_version": MODEL_INTERFACE_VERSION,
        "production_eligible": True,
    }


PARAMETERS = {
    "tower_a": {
        "hidden_dim": 64, "output_dim": 16, "gat_heads": 4, "layers": 2,
        "dropout": 0.1, "residual_alpha": 0.15, "projector_dim": 128,
        "lr": 3e-4, "weight_decay": 1e-7, "augmentation_noise": 0.05,
        "edge_dropout": 0.05, "vicreg_similarity": 10.0,
        "vicreg_variance": 10.0, "vicreg_covariance": 1.0,
        "gradient_clip_norm": 1.0,
    },
    "tower_b": {
        "economic_hidden_dim": 4, "conflict_hidden_dim": 4,
        "social_hidden_dim": 4, "sequence_length": 3, "dropout": 0.0,
        "lr": 5e-5, "weight_decay": 1e-8, "batch_size": 2048,
        "gradient_clip_norm": 1.0,
    },
    "tower_c": {
        "hidden_dim": 16, "sequence_length": 5, "dropout": 0.1,
        "lr": 3e-4, "weight_decay": 1e-8, "batch_size": 2048,
        "shock_weight": 1.0, "reconstruction_weight": 0.05,
        "variance_weight": 0.5, "covariance_weight": 0.5,
    },
    "fusion_shared": {
        "head_geometry": "64x32", "head_dropout": 0.1,
        "weight_decay": 1e-7, "cagrad_alpha": 0.2,
        "auxiliary_absolute_log_coefficient": 0.03,
        "burn_in_epochs": 25, "kd_coefficient": 0.1,
        "tower_a_lr": 1e-5, "tower_b_lr": 1e-5,
        "tower_c_lr": 1e-5, "fusion_lr": 3e-4,
    },
    "random_forest": {
        "n_estimators": 1000, "criterion": "squared_error", "bootstrap": True,
        "max_depth": 8, "min_samples_leaf": 1, "min_samples_split": 2,
        "max_features": 0.25, "max_samples": 0.6,
    },
}


def _selected(family: str) -> FinalSelectedConfiguration:
    budget = (
        {"rolling": 1, "rf_distill": 1}
        if family == "fusion_shared"
        else None if family == "random_forest" else 1
    )
    return FinalSelectedConfiguration.from_record(
        family, _record(family, PARAMETERS[family], budget)
    )


def _features() -> tuple[FinalFeatureBundle, SimpleNamespace]:
    rng = np.random.default_rng(7)
    years = tuple(range(1995, 2019))
    node_count = 4
    snapshots = []
    edge_index = torch.tensor(
        [[0, 1, 2, 3, 0, 2], [1, 2, 3, 0, 2, 0]], dtype=torch.long
    )
    for year in years:
        snapshots.append(Data(
            x=torch.tensor(rng.normal(size=(node_count, 4)), dtype=torch.float32),
            edge_index=edge_index,
            edge_attr=torch.tensor(rng.normal(size=(6, 2)), dtype=torch.float32),
            year=year,
        ))
    tower_b = {
        "x_econ": rng.normal(size=(node_count, len(years), 5)).astype(np.float32),
        "x_conf": rng.normal(size=(node_count, len(years), 3)).astype(np.float32),
        "x_soc": rng.normal(size=(node_count, len(years), 11)).astype(np.float32),
    }
    static = rng.normal(size=(node_count, node_count, 4)).astype(np.float32)
    dynamic = rng.normal(
        size=(node_count, node_count, len(years), 3)
    ).astype(np.float32)
    raw = np.exp(rng.normal(size=(len(years), node_count, node_count))).astype(
        np.float32
    )
    observed = np.ones_like(raw, dtype=bool)
    for index in range(node_count):
        observed[:, index, index] = False
        raw[:, index, index] = np.nan
    finite = np.where(observed, raw, 0.0)
    mask = np.ones((node_count, node_count), dtype=bool)
    np.fill_diagonal(mask, False)
    blocks = {key: [] for key in (
        "target_index", "target_year", "source_idx", "destination_idx",
        "reference_log", "previous_log", "true_log",
    )}
    for target in range(5, len(years)):
        sources, destinations = np.where(mask)
        history = finite[target - 5:target, sources, destinations]
        blocks["target_index"].append(np.full(len(sources), target))
        blocks["target_year"].append(np.full(len(sources), years[target]))
        blocks["source_idx"].append(sources)
        blocks["destination_idx"].append(destinations)
        blocks["reference_log"].append(np.log1p(history).mean(axis=0))
        blocks["previous_log"].append(np.log1p(raw[target - 1, sources, destinations]))
        blocks["true_log"].append(np.log1p(raw[target, sources, destinations]))
    fusion_rows = {
        key: np.concatenate(value).astype(
            np.int64 if key in {
                "target_index", "target_year", "source_idx", "destination_idx"
            } else np.float32
        )
        for key, value in blocks.items()
    }
    pre = {}
    provenance = {}
    arrays = {
        "tower_a_node": np.stack([item.x.numpy() for item in snapshots]),
        "tower_b_econ": tower_b["x_econ"],
        "tower_b_conf": tower_b["x_conf"],
        "tower_b_social": tower_b["x_soc"],
        "tower_c_static": static,
        "tower_c_dynamic": dynamic,
    }
    for name, value in arrays.items():
        flat = value.reshape(-1, value.shape[-1])
        bundle = FittedPreprocessorBundle.fit_training_only(
            flat, feature_names=[f"{name}_{i}" for i in range(flat.shape[1])],
            fit_years=years,
        )
        pre[name] = bundle
        provenance[name] = FeatureProvenance(
            name=name, temporal_meaning="fixture", earliest_available_year=1995,
            latest_available_year=2018, validation_prediction_time_available=False,
            fit_transform_boundary=2018, missingness_policy="fixture",
            scaler_fit_rows=len(flat), feature_order=bundle.feature_names,
            source_identifier="fixture", source_hash=sha256_array(value),
            fold_derived_hash=bundle.fingerprint,
        )
    contracts = {
        "tower_a": {}, "tower_b": {}, "tower_c": {}, "fusion": {},
    }
    feature_bundle = FinalFeatureBundle(
        years, tuple(snapshots), tower_b, static, dynamic, fusion_rows,
        pre, provenance, contracts, sha256_json({"fixture": True}),
    )
    scope = SimpleNamespace(
        raw_targets=raw, observed_mask=observed, finite_state=finite,
        training_edge_mask=mask, training_row_count=int(observed.sum()),
        data_hash=sha256_array(np.nan_to_num(raw)), node_order_hash="node",
        training_mask_hash=sha256_array(mask),
    )
    return feature_bundle, scope


def _provenance(features: FinalFeatureBundle):
    return {
        "training_row_count": 1, "source_hashes": {"fixture": "source"},
        "data_hashes": {"fixture": "data"}, "node_order_hash": "node",
        "preprocessor_hash": features.feature_hash,
        "mask_hash": sha256_array(np.ones((2, 2), dtype=bool)),
        "feature_contract": {}, "test_fixture": True,
    }


def test_production_cli_has_repository_backend_and_no_backend_argument():
    assert RepositoryFinalTrainingBackend.__name__ == "RepositoryFinalTrainingBackend"
    with pytest.raises(SystemExit):
        build_parser().parse_args([
            "run", "--plan1-root", "p", "--graph-dir", "g",
            "--weights-root", "w", "--results-root", "r",
            "--final-run-id", "x", "--backend", "evil:Backend",
        ])


def test_typed_selection_rejects_missing_locked_and_never_exposes_record():
    record = _record("tower_a", PARAMETERS["tower_a"], 1)
    record["selected_parameters"] = dict(record["selected_parameters"])
    record["selected_parameters"].pop("hidden_dim")
    with pytest.raises(ArtifactError, match="hidden_dim"):
        FinalSelectedConfiguration.from_record("tower_a", record)
    selected = _selected("tower_a")
    assert "selected_parameters" not in selected.parameters
    assert "final_epoch_budget" not in selected.parameters
    assert selected.parameters["hidden_dim"] == 64


def test_real_tower_a_one_epoch_exports_encoder_and_projector(tmp_path):
    features, _ = _features()
    result = train_final_tower_a(
        seed=101, selected=_selected("tower_a"), features=features,
        epoch_budget=1, checkpoint_path=tmp_path / "a.pt",
        manifest_path=tmp_path / "a.json", provenance=_provenance(features),
        device="cpu",
    )
    assert result.epoch_count == 1
    assert (tmp_path / "projector.pt").is_file()
    assert result.manifest["training_diagnostics"]["snapshot_pair_count"] == 23
    assert result.manifest["training_sample_count"] == 23
    assert result.manifest["scope_eligible_row_count"] == 1
    assert result.manifest["projector_schema"] == (
        "scientific_final_tower_a_projector_v1"
    )


def _rewrite_manifest_marker(manifest_path: Path, payload):
    atomic_write_json(manifest_path, payload)
    marker_path = completion_path_for_manifest(manifest_path)
    marker = __import__("json").loads(marker_path.read_text())
    marker["manifest_sha256"] = sha256_file(manifest_path)
    atomic_write_json(marker_path, marker)


def test_tower_a_projector_completion_rejects_missing_corrupt_shape_and_traversal(
    tmp_path, monkeypatch,
):
    features, _ = _features()
    checkpoint = tmp_path / "a.pt"
    manifest = tmp_path / "a.json"
    result = train_final_tower_a(
        seed=101, selected=_selected("tower_a"), features=features,
        epoch_budget=1, checkpoint_path=checkpoint, manifest_path=manifest,
        provenance=_provenance(features), device="cpu",
    )
    marker = completion_path_for_manifest(manifest)
    monkeypatch.chdir(tmp_path.parent)
    validate_model_manifest(checkpoint, manifest, marker)
    projector = tmp_path / "projector.pt"
    original = projector.read_bytes()
    projector.unlink()
    with pytest.raises(ArtifactError, match="missing"):
        validate_model_manifest(checkpoint, manifest, marker)
    projector.write_bytes(original + b"corrupt")
    with pytest.raises(ArtifactError, match="hash"):
        validate_model_manifest(checkpoint, manifest, marker)
    projector.write_bytes(original)
    payload = dict(result.manifest)
    payload["projector_dimension"] += 1
    _rewrite_manifest_marker(manifest, payload)
    with pytest.raises(ArtifactError, match="selected model interface"):
        validate_model_manifest(checkpoint, manifest, marker)
    payload["projector_dimension"] -= 1
    payload["projector_path"] = "../projector.pt"
    _rewrite_manifest_marker(manifest, payload)
    with pytest.raises(ArtifactError, match="sibling"):
        validate_model_manifest(checkpoint, manifest, marker)


def test_real_tower_b_one_epoch_uses_three_native_objectives(tmp_path):
    features, _ = _features()
    result = train_final_tower_b(
        seed=101, selected=_selected("tower_b"), features=features,
        epoch_budget=1, checkpoint_path=tmp_path / "b.pt",
        manifest_path=tmp_path / "b.json", provenance=_provenance(features),
        device="cpu",
    )
    assert len(result.manifest["training_diagnostics"]["objectives"]) == 3
    assert result.manifest["training_sample_count"] == 84
    assert result.manifest["scope_eligible_row_count"] == 1


def test_real_tower_c_one_epoch_uses_unstandardized_log_huber(tmp_path):
    features, scope = _features()
    scope.reporting_mask_hash = "reporting"
    scope.inference_universe_hash = "inference"
    result = train_final_tower_c(
        seed=101, selected=_selected("tower_c"), features=features, scope=scope,
        epoch_budget=1, checkpoint_path=tmp_path / "c.pt",
        manifest_path=tmp_path / "c.json", provenance=_provenance(features),
        device="cpu",
    )
    diagnostics = result.manifest["training_diagnostics"]
    assert diagnostics["prediction_objective"].endswith("unstandardized_log_flow")
    assert diagnostics["complete_history_required"] is True
    assert result.manifest["training_sample_count"] != 1
    assert result.manifest["training_sample_count"] == diagnostics[
        "constructed_sample_count"
    ]


@pytest.mark.parametrize(
    ("sample_count", "expected_sizes"),
    [
        (2, [2]), (4095, [4095]), (4096, [4096]),
        (4097, [4097]), (8192, [4096, 4096]),
        (8193, [4096, 4097]),
    ],
)
def test_fusion_replay_partition_matches_runtime(sample_count, expected_sizes):
    sizes = list(batch_partition_sizes(sample_count))
    batches = _batch_indices(np.arange(sample_count))
    assert sizes == expected_sizes
    assert [len(batch) for batch in batches] == expected_sizes
    assert np.concatenate(batches).tolist() == list(range(sample_count))
    assert all(len(batch) > 1 for batch in batches)
    sampler, randomness = build_replay_plans(
        sample_count=sample_count, burn_in_epochs=1,
        rolling_post_epochs=1, rf_distill_post_epochs=1, seed=101,
    )
    assert sampler["batch_sizes"] == expected_sizes
    assert sampler["batch_count"] == len(expected_sizes)
    assert all(
        len(seeds) == sampler["batch_count"]
        for seeds in randomness["batch_seeds"]
    )


def test_read_only_boundary_builds_real_models_rows_and_teacher_coverage(tmp_path):
    features, scope = _features()
    selected = {
        family: _selected(family) for family in (
            "tower_a", "tower_b", "tower_c", "fusion_shared", "random_forest",
        )
    }
    layout = FinalRunLayout.from_roots(
        weights_root=tmp_path / "never_weights",
        results_root=tmp_path / "never_results",
        final_run_id="validation_only",
    )
    backend = RepositoryFinalTrainingBackend(
        graph_dir=tmp_path, layout=layout, plan1=SimpleNamespace(),
        selected=selected, test_contract=RepositoryBackendTestContract(),
    )
    backend._features = features
    rows = features.fusion_rows
    teacher = pd.DataFrame({
        "target_year": rows["target_year"],
        "source_idx": rows["source_idx"],
        "destination_idx": rows["destination_idx"],
        "pred_log": rows["true_log"],
        "available_mask": True,
        "fit_cutoff_year": rows["target_year"] - 1,
    })
    backend._teacher = (teacher, "teacher")
    report = backend.validate_production_boundary(scope)
    assert report["model_construction_status"]["status"] == "validated"
    assert report["fusion_row_count"] > 0
    assert report["teacher_coverage"]["matched_row_count"] == report[
        "fusion_row_count"
    ]
    assert report["final_feature_hash"] == features.feature_hash
    assert not layout.weights_root.exists()
    assert not layout.results_root.exists()


def _boundary_execution_fixture(tmp_path):
    features, scope = _features()
    scope.reporting_mask_hash = "reporting"
    scope.inference_universe_hash = "inference"
    selected = {
        family: _selected(family) for family in (
            "tower_a", "tower_b", "tower_c", "fusion_shared", "random_forest",
        )
    }
    layout = FinalRunLayout.from_roots(
        weights_root=tmp_path / "weights",
        results_root=tmp_path / "results",
        final_run_id="fixture_boundary",
    )
    protocol = tmp_path / "plan1"
    protocol.mkdir()
    (protocol / "PROTOCOL_MANIFEST.json").write_text("{}")
    plan1 = SimpleNamespace(
        protocol_root=protocol, selection_registry_hash="selection",
        teacher_ledger_hash="teacher", plan1_source_tree_hash="plan1-source",
        teacher_root=protocol / "teacher",
    )
    backend = RepositoryFinalTrainingBackend(
        graph_dir=tmp_path, layout=layout, plan1=plan1, selected=selected,
        test_contract=RepositoryBackendTestContract(),
    )
    backend._features = features
    rows = features.fusion_rows
    teacher = pd.DataFrame({
        "target_year": rows["target_year"],
        "source_idx": rows["source_idx"],
        "destination_idx": rows["destination_idx"],
        "pred_log": rows["true_log"],
        "available_mask": True,
        "fit_cutoff_year": rows["target_year"] - 1,
    })
    backend._teacher = (teacher, "teacher")
    return backend, layout, plan1, selected, scope


@pytest.mark.parametrize("failure", ["missing_teacher", "noncausal_teacher"])
def test_production_execution_boundary_teacher_failures_create_no_output(
    tmp_path, monkeypatch, failure,
):
    backend, layout, plan1, selected, scope = _boundary_execution_fixture(
        tmp_path
    )
    monkeypatch.setattr(
        "Training.run_final_training.build_final_scope", lambda _: scope,
    )
    teacher = backend._teacher[0].copy()
    if failure == "missing_teacher":
        teacher = teacher.iloc[1:].copy()
    else:
        teacher.loc[teacher.index[0], "fit_cutoff_year"] = teacher.loc[
            teacher.index[0], "target_year"
        ]
    backend._teacher = (teacher, "teacher")
    with pytest.raises(ArtifactError):
        _execute_with_repository_backend(
            plan1=plan1, graph_dir=tmp_path, layout=layout, backend=backend,
            selected=selected, device="cpu",
        )
    assert not layout.weights_root.exists()
    assert not layout.results_root.exists()


def test_production_execution_boundary_rejects_incompatible_selected_model(
    tmp_path, monkeypatch,
):
    backend, layout, plan1, selected, scope = _boundary_execution_fixture(
        tmp_path
    )
    monkeypatch.setattr(
        "Training.run_final_training.build_final_scope", lambda _: scope,
    )
    incompatible = replace(
        selected["tower_b"],
        parameters={**selected["tower_b"].parameters, "sequence_length": 25},
    )
    selected["tower_b"] = incompatible
    backend.selected["tower_b"] = incompatible
    with pytest.raises(ArtifactError, match="sequence exceeds"):
        _execute_with_repository_backend(
            plan1=plan1, graph_dir=tmp_path, layout=layout, backend=backend,
            selected=selected, device="cpu",
        )
    assert not layout.weights_root.exists()
    assert not layout.results_root.exists()


def test_valid_production_boundary_reaches_next_stage_as_fixture(
    tmp_path, monkeypatch,
):
    backend, layout, plan1, selected, scope = _boundary_execution_fixture(
        tmp_path
    )
    monkeypatch.setattr(
        "Training.run_final_training.build_final_scope", lambda _: scope,
    )
    monkeypatch.setattr(
        backend, "train_tower",
        lambda **_: (_ for _ in ()).throw(RuntimeError("next production stage")),
    )
    with pytest.raises(RuntimeError, match="next production stage"):
        _execute_with_repository_backend(
            plan1=plan1, graph_dir=tmp_path, layout=layout, backend=backend,
            selected=selected, device="cpu",
        )
    manifest = __import__("json").loads(layout.run_manifest_path.read_text())
    assert manifest["test_fixture"] is True
    assert manifest["production_eligible"] is False
    assert manifest["production_boundary_hash"] == manifest["identity"][
        "production_boundary_hash"
    ]
    assert not layout.registry_completion_path().exists()


def _materialized(features: FinalFeatureBundle):
    configs = {
        family: dict(_selected(family).parameters)
        for family in ("tower_a", "tower_b", "tower_c")
    }
    a = ResidualGATEncoder(
        4, 64, 16, num_layers=2, heads=4, dropout=0.1, alpha=0.15,
        edge_dim=2, device="cpu",
    )
    b = NodeExpertNetwork(5, 3, 11, 4, 4, 4, dropout=0.0)
    c = EdgeExpertNetwork(4, 3, 16, 5, dropout=0.1)
    return {
        "bundle_hash": "bundle",
        "seed": 101,
        "states": {
            "tower_a": a.state_dict(), "tower_b": b.state_dict(),
            "tower_c": c.state_dict(),
        },
        "configs": configs,
    }


def test_canonical_fusion_replays_plans_and_invokes_seven_eight_task_cagrad(tmp_path):
    """Final fits share replay plans and preserve seven/eight CAGrad tasks.

    Args:
        tmp_path: Temporary artifact directory for checkpoints and manifests.
    """
    features, _ = _features()
    selected = _selected("fusion_shared")
    bundle = _materialized(features)
    initialization, rows = build_final_fusion_initialization(
        seed=101, selected=selected, features=features, tower_bundle=bundle,
        device="cpu", rolling_post_epochs=1, rf_distill_post_epochs=1,
        test_burn_in_epochs=1,
    )
    rows = {key: value[:16] for key, value in rows.items()}
    from Training.final_trainers.fusion import build_replay_plans
    from Scientific_Protocol.fusion_initialization import build_initialization_record
    sampler, randomness = build_replay_plans(
        sample_count=16, burn_in_epochs=1, rolling_post_epochs=1,
        rf_distill_post_epochs=1, seed=101,
    )
    initialization = build_initialization_record(
        seed=101, state=initialization["state"], tower_bundle_hash="bundle",
        sampler_plan=sampler, randomness_plan=randomness,
        lineage_namespace="fixture",
    )
    keys = ["target_year", "source_idx", "destination_idx"]
    teacher = pd.DataFrame({key: rows[key] for key in keys})
    teacher["pred_log"] = rows["true_log"] + 0.05
    teacher["generated_mask"] = True
    teacher["fitted_mask"] = True
    teacher["available_mask"] = True
    teacher["fit_cutoff_year"] = teacher["target_year"] - 1
    teacher["train_start_year"] = 1995
    teacher["train_row_count"] = 10
    rf_hash = _selected("random_forest").selected_parameters_hash
    teacher["selected_rf_config_hash"] = rf_hash
    teacher["rf_random_state"] = 42
    rolling = train_final_fusion_condition(
        condition="rolling", seed=101, selected=selected,
        initialization=initialization, tower_bundle=bundle, features=features,
        rows=rows, epoch_budget=1, checkpoint_path=tmp_path / "rolling.pt",
        manifest_path=tmp_path / "rolling.json", provenance=_provenance(features),
        device="cpu", test_burn_in_epochs=1,
    )
    distill = train_final_fusion_condition(
        condition="rf_distill", seed=101, selected=selected,
        initialization=initialization, tower_bundle=bundle, features=features,
        rows=rows, epoch_budget=1, checkpoint_path=tmp_path / "distill.pt",
        manifest_path=tmp_path / "distill.json", provenance=_provenance(features),
        device="cpu", teacher_frame=teacher, teacher_hash="teacher",
        selected_rf_config_hash=rf_hash, test_burn_in_epochs=1,
    )
    assert rolling.manifest["training_diagnostics"]["cagrad_task_counts"] == [7]
    assert distill.manifest["training_diagnostics"]["cagrad_task_counts"] == [8]
    assert rolling.manifest["randomness_plan_hash"] == distill.manifest["randomness_plan_hash"]
    assert rolling.manifest["training_diagnostics"]["optimizer_groups"] == [
        "tower_a", "tower_b", "tower_c", "fusion"
    ]
    assert rolling.checkpoint_sha256 != distill.checkpoint_sha256
    assert rolling.manifest["fusion_checkpoint_schema"] == (
        "scientific_final_fusion_checkpoint_v2"
    )
    assert rolling.manifest["condition_reference_semantics"] == (
        "rolling_five_year_reference_log"
    )
    assert "history" not in rolling.manifest["training_diagnostics"]
    assert validate_training_logs(
        rolling.manifest, manifest_path=tmp_path / "rolling.json",
    )["actual_epoch_count"] == 2
    assert len((tmp_path / rolling.manifest["training_history_path"]).read_text().splitlines()) == 2
    rolling_checkpoint = load_model(tmp_path / "rolling.pt")
    distill_checkpoint = load_model(tmp_path / "distill.pt")
    assert rolling_checkpoint["condition"] == "rolling"
    assert distill_checkpoint["condition"] == "rf_distill"
    assert rolling_checkpoint["state"].keys() == distill_checkpoint["state"].keys()


def test_training_log_corruption_and_missing_resume_are_rejected(
    tmp_path, monkeypatch,
):
    features, _ = _features()
    result = train_final_tower_b(
        seed=101, selected=_selected("tower_b"), features=features,
        epoch_budget=1, checkpoint_path=tmp_path / "b.pt",
        manifest_path=tmp_path / "b.json", provenance=_provenance(features),
        device="cpu",
    )
    history = tmp_path / result.manifest["training_history_path"]
    assert history.read_text(encoding="utf-8").count("\n") == 1
    assert not any(path.name.startswith(".history.jsonl.") for path in history.parent.iterdir())
    monkeypatch.chdir(tmp_path.parent)
    validate_training_logs(result.manifest, manifest_path=tmp_path / "b.json")
    original = history.read_bytes()
    history.write_bytes(original + b"{}\n")
    with pytest.raises(ArtifactError, match="history hash"):
        validate_training_logs(result.manifest, manifest_path=tmp_path / "b.json")
    history.write_bytes(original)
    history.unlink()
    with pytest.raises(ArtifactError, match="missing"):
        validate_training_logs(result.manifest, manifest_path=tmp_path / "b.json")


def test_keyed_teacher_join_rejects_noncausal_and_never_positional():
    rows = pd.DataFrame({
        "target_year": [2001], "source_idx": [1], "destination_idx": [2],
    })
    teacher = rows.assign(
        pred_log=[1.0], available_mask=[True], fit_cutoff_year=[2001],
    )
    with pytest.raises(ArtifactError, match="non-causal"):
        join_teacher_rows(rows, teacher)


def test_condition_reference_contract_is_shared_and_explicit():
    rows = {
        "target_year": np.array([2001, 2001]),
        "source_idx": np.array([0, 1]),
        "destination_idx": np.array([1, 0]),
        "reference_log": np.array([1.0, 2.0], dtype=np.float32),
        "true_log": np.array([4.0, 5.0], dtype=np.float32),
    }
    rolling_ref, rolling_prob = condition_reference_and_prob_features(
        condition="rolling", rows=rows,
    )
    rf_ref, _ = condition_reference_and_prob_features(
        condition="rf_distill", rows=rows,
    )
    np.testing.assert_array_equal(rolling_ref, rows["reference_log"])
    np.testing.assert_array_equal(rf_ref, rows["reference_log"])
    np.testing.assert_array_equal(rolling_prob[:, 0], rolling_ref)
    np.testing.assert_array_equal(
        rows["true_log"] - rolling_ref,
        rows["true_log"] - condition_reference_and_prob_features(
            condition="rolling", rows=rows,
        )[0],
    )
    np.testing.assert_array_equal(
        rows["true_log"] - rf_ref,
        rows["true_log"] - condition_reference_and_prob_features(
            condition="rf_distill", rows=rows,
        )[0],
    )


def _fusion_batch(rows, probability, count=8):
    keys = (
        "z_a_src", "z_a_dst", "be_src", "bc_src", "bs_src",
        "be_dst", "bc_dst", "bs_dst", "c_stat", "c_dyn",
    )
    batch = {
        key: torch.as_tensor(rows[key][:count], dtype=torch.float32)
        for key in keys
    }
    batch["prob_feats"] = torch.as_tensor(
        probability[:count], dtype=torch.float32,
    )
    return batch


def test_explicit_concat_checkpoint_preserves_initialized_tower_a_and_rejects_raw():
    """Concat checkpoint roundtrips changed heads/norms and preserves Tower A."""
    features, _ = _features()
    selected = _selected("fusion_shared")
    bundle = _materialized(features)
    initialization, rows = build_final_fusion_initialization(
        seed=101, selected=selected, features=features, tower_bundle=bundle,
        device="cpu", rolling_post_epochs=1, rf_distill_post_epochs=1,
        test_burn_in_epochs=1,
    )
    model = build_fusion_model(
        selected=selected, features=features, tower_bundle=bundle,
        condition="rolling", device="cpu",
    )
    strict_load_fusion_initial_student_state(model, initialization["state"])
    with torch.no_grad():
        for module in (
            model.fusion_norm_a, model.fusion_norm_b, model.fusion_norm_c,
            model.head, model.auxiliary_head,
            model.tower_b, model.tower_c,
        ):
            for parameter in module.parameters():
                parameter.add_(0.01)
    checkpoint = extract_final_fusion_state(
        model, condition="rolling", seed=101, tower_bundle=bundle,
        initial_student_state_hash=initialization["initial_student_state_hash"],
        shared_config_hash=selected.selected_parameters_hash,
    )
    assert "tower_a" in checkpoint["state"]
    fresh = build_fusion_model(
        selected=selected, features=features, tower_bundle=bundle,
        condition="rolling", device="cpu",
    )
    strict_load_final_fusion_state(
        fresh, checkpoint, initialization=initialization,
        tower_bundle=bundle, condition="rolling", seed=101,
        shared_config_hash=selected.selected_parameters_hash,
    )
    _, probability = condition_reference_and_prob_features(
        condition="rolling", rows=rows,
    )
    batch = _fusion_batch(rows, probability)
    model.eval()
    fresh.eval()
    with torch.no_grad():
        expected = model(batch)[0]
        actual = fresh(batch)[0]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for name in (
        "fusion_norm_a", "fusion_norm_b", "fusion_norm_c",
        "head", "auxiliary_head", "tower_b", "tower_c",
    ):
        for key, value in getattr(model, name).state_dict().items():
            torch.testing.assert_close(
                getattr(fresh, name).state_dict()[key], value, rtol=0, atol=0,
            )
    for key, value in bundle["states"]["tower_a"].items():
        torch.testing.assert_close(
            fresh.tower_a.state_dict()[key], value, rtol=0, atol=0,
        )
    with pytest.raises(ArtifactError, match="legacy raw"):
        validate_final_fusion_checkpoint(model.state_dict())
    with pytest.raises(ArtifactError, match="seed"):
        strict_load_final_fusion_state(
            fresh, checkpoint, initialization=initialization,
            tower_bundle=bundle, condition="rolling", seed=202,
            shared_config_hash=selected.selected_parameters_hash,
        )
    wrong_condition = dict(checkpoint)
    wrong_condition["condition"] = "rf_distill"
    with pytest.raises(ArtifactError, match="condition"):
        strict_load_final_fusion_state(
            fresh, wrong_condition, initialization=initialization,
            tower_bundle=bundle, condition="rolling", seed=101,
            shared_config_hash=selected.selected_parameters_hash,
        )
    missing = {**checkpoint, "state": dict(checkpoint["state"])}
    missing["state"].pop("tower_c")
    with pytest.raises(ArtifactError, match="component inventory"):
        validate_final_fusion_checkpoint(missing)
    bad_shape = {**checkpoint, "state": {
        key: dict(value) for key, value in checkpoint["state"].items()
    }}
    first_key = next(iter(bad_shape["state"]["head"]))
    bad_shape["state"]["head"][first_key] = torch.zeros(1)
    shape_target = build_fusion_model(
        selected=selected, features=features, tower_bundle=bundle,
        condition="rolling", device="cpu",
    )
    with pytest.raises(ArtifactError, match="head state"):
        strict_load_final_fusion_state(
            shape_target, bad_shape, initialization=initialization,
            tower_bundle=bundle, condition="rolling", seed=101,
            shared_config_hash=selected.selected_parameters_hash,
        )


def _registry_entries():
    """Build synthetic registry rows for final model families and seeds.

    Returns:
        Test-only comparison and Fusion registry entries.
    """
    entries = []
    for seed in FINAL_REPORTING_SEEDS:
        for family in ("tower_a", "tower_b", "tower_c"):
            entries.append({
                "family": family, "condition": None, "seed": seed,
                "checkpoint_path": f"towers/{seed}/{family}/model.pt",
                "manifest_path": f"manifests/towers/{seed}/{family}.json",
                "checkpoint_sha256": f"{family}-{seed}",
                "manifest_sha256": f"manifest-{family}-{seed}",
                "selected_config_hash": family,
                "selected_record_hash": f"record-{family}",
                "model_interface_version": MODEL_INTERFACE_VERSION,
                "comparison_included": True, "seed_invariant": False,
                "validation_used": False, "test_accessed": False,
                "training_history_path": f"training_logs/{family}/{seed}/history.jsonl",
                "training_history_sha256": f"history-{family}-{seed}",
                "training_summary_path": f"training_logs/{family}/{seed}/training_summary.json",
                "training_summary_sha256": f"summary-{family}-{seed}",
                "scope_eligible_row_count": 100,
                "training_sample_count": 10,
                **({
                    "projector_path": f"towers/{seed}/tower_a/projector.pt",
                    "projector_sha256": f"projector-{seed}",
                    "projector_schema": "scientific_final_tower_a_projector_v1",
                } if family == "tower_a" else {}),
            })
        shared = {
            "seed": seed, "selected_config_hash": "fusion",
            "selected_record_hash": "record-fusion",
            "model_interface_version": MODEL_INTERFACE_VERSION,
            "tower_bundle_hash": f"bundle-{seed}",
            "initial_student_state_hash": f"state-{seed}",
            "sampler_plan_hash": f"sampler-{seed}",
            "randomness_plan_hash": f"randomness-{seed}",
            "pairing_lineage_id": f"pair-{seed}",
            "pairing_validation_status": "validated",
            "comparison_included": True, "seed_invariant": False,
            "validation_used": False, "test_accessed": False,
            "tower_bundle_manifest_path": f"towers/{seed}/tower_bundle.json",
            "tower_bundle_manifest_sha256": f"bundle-file-{seed}",
            "initialization_manifest_path": f"fusion_initialization/{seed}/initialization.json",
            "initialization_manifest_sha256": f"init-{seed}",
            "initial_state_path": f"fusion_initialization/{seed}/initial_student_state.pt",
            "initial_state_sha256": f"state-file-{seed}",
            "sampler_plan_path": f"fusion_initialization/{seed}/sampler_plan.json",
            "sampler_plan_sha256": f"sampler-file-{seed}",
            "randomness_plan_path": f"fusion_initialization/{seed}/randomness_plan.json",
            "randomness_plan_sha256": f"randomness-file-{seed}",
            "fusion_checkpoint_schema": "scientific_final_fusion_checkpoint_v2",
            "condition_reference_semantics": "rolling_five_year_reference_log",
            "training_history_path": f"training_logs/fusion/rolling/{seed}/history.jsonl",
            "training_history_sha256": f"history-fusion-{seed}",
            "training_summary_path": f"training_logs/fusion/rolling/{seed}/training_summary.json",
            "training_summary_sha256": f"summary-fusion-{seed}",
            "scope_eligible_row_count": 100,
            "training_sample_count": 20,
        }
        entries.append({
            **shared, "family": "fusion", "condition": "rolling",
            "checkpoint_path": f"fusion/rolling/{seed}/model.pt",
            "manifest_path": f"manifests/fusion/rolling/{seed}.json",
            "checkpoint_sha256": f"rolling-{seed}",
            "manifest_sha256": f"rolling-manifest-{seed}",
            "teacher_ledger_hash": None,
        })
        entries.append({
            **shared, "family": "fusion", "condition": "rf_distill",
            "checkpoint_path": f"fusion/rf_distill/{seed}/model.pt",
            "manifest_path": f"manifests/fusion/rf_distill/{seed}.json",
            "checkpoint_sha256": f"distill-{seed}",
            "manifest_sha256": f"distill-manifest-{seed}",
            "teacher_ledger_hash": "teacher",
            "teacher_ledger_path": "teacher/teacher_predictions.parquet",
            "teacher_ledger_file_sha256": "teacher",
            "training_history_path": f"training_logs/fusion/rf_distill/{seed}/history.jsonl",
            "training_summary_path": f"training_logs/fusion/rf_distill/{seed}/training_summary.json",
        })
    return entries


def test_real_registry_construction_requires_randomness_and_teacher_lineage():
    entries = _registry_entries()
    registry = build_final_registry(
        final_run_id="final", plan1={
            "protocol_root": "/plan1", "source_tree_hash": "source",
            "selection_registry_hash": "selection",
            "teacher_ledger_hash": "teacher",
        }, entries=entries, source_hashes={"source": "hash"},
        data_hashes={"data": "hash"}, device={"resolved_device": "cuda:0"},
    )
    assert len(registry["entries"]) == 25
    assert all(
        entry.get("randomness_plan_hash")
        for entry in registry["entries"] if entry["family"] == "fusion"
    )
    broken = _registry_entries()
    broken[3].pop("randomness_plan_hash")
    with pytest.raises(ArtifactError, match="lineage references"):
        build_final_registry(
            final_run_id="final", plan1={
                "protocol_root": "/plan1", "source_tree_hash": "source",
                "selection_registry_hash": "selection",
                "teacher_ledger_hash": "teacher",
            }, entries=broken, source_hashes={"source": "hash"},
            data_hashes={"data": "hash"}, device={},
        )


def test_resume_rejects_changed_source_tree_and_data_hash():
    selected = _selected("tower_a")
    scope = SimpleNamespace(
        node_order_hash="node", training_mask_hash="mask", data_hash="data",
    )
    payload = {
        "family": "tower_a", "condition": None, "seed": 101,
        "selected_config_hash": selected.selected_parameters_hash,
        "selected_record_hash": selected.selected_record_hash,
        "node_order_hash": "node", "preprocessor_hash": "features",
        "mask_hash": "mask", "validation_used": False, "test_accessed": False,
        "final_epoch_budget": 1,
        "source_hashes": {"plan2_source_tree": "old"},
        "data_hashes": {"final_scope": "data", "final_features": "features"},
    }
    with pytest.raises(ArtifactError, match="source-tree"):
        _validate_unit_identity(
            payload, family="tower_a", condition=None, seed=101,
            selected=selected, budget=1, scope=scope, feature_hash="features",
            plan2_source_tree_hash="new",
        )
