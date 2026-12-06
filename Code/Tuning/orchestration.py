"""Locked Plan-1 study dispatch and bounded smoke orchestration."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from Scientific_Protocol.artifacts import (
    ArtifactError, atomic_write_bytes, atomic_write_json, sha256_file, sha256_json,
    utc_now,
)
from Scientific_Protocol.bootstrap import (
    BootstrapPlan, CheckpointScore, CheckpointSelection, checkpoint_epochs,
    load_or_create_metric_plan, score_checkpoint,
)
from Scientific_Protocol.constants import (
    BROAD_MODEL_SEED, DEVELOPMENT_FOLDS, SHORTLIST_SEEDS, TUNER_CONTRACTS,
)
from Scientific_Protocol.features import ScopedFeatureRepository, synthetic_feature_bundle
from Scientific_Protocol.folds import FoldScorer, build_fold_artifacts
from Scientific_Protocol.fusion_parameters import normalize_fusion_parameters
from Scientific_Protocol.pairing import initial_student_state_hash
from Scientific_Protocol.device import resolve_execution_device
from Scientific_Protocol.protocol_paths import (
    resolve_protocol_artifact,
    store_protocol_artifact,
)
from Scientific_Protocol.scoped_data import NodeUniverseManifest, ScopedRepository
from Scientific_Protocol.selection import (
    BroadTrialRecord, FusionCandidate, aggregate_shortlist_scores,
    build_selected_configuration, derive_final_epoch, select_fusion_candidate,
    select_rf_shortlist, select_stable_candidate, select_top_five_completed,
    shared_module_parameter_count, stability_summary,
)
from Scientific_Protocol.registry import (
    validate_selected_configuration, write_selected_configuration,
)
from Scientific_Protocol.tower_bundle import build_tower_state_bundle, write_tower_state_bundle
from Tuning.study import (
    StudyRun, create_or_resume_optuna_study, run_broad_trials,
    search_space_fingerprint,
)
from Tuning.trajectory import NeuralTrialResult, run_neural_trial
from Tuning.stability import InfeasibleTrialError
from Tuning.adapters import (
    FusionAdapter, MinakawaAdapter, RandomForestAdapter, TowerAAdapter,
    TowerBAdapter, TowerCAdapter,
)
from build_data import write_causal_mask_artifacts
from project_paths import configured_temporary_root


def default_configuration(study_key: str) -> dict[str, Any]:
    """Return the bounded fixture configuration for a registered study family."""
    # 1. Keep the fixture values independent of the experiment's fixed preset.
    defaults = {
        "tower_a": {"hidden_dim": 64, "output_dim": 16, "gat_heads": 4, "layers": 2, "dropout": 0.1, "residual_alpha": 0.15, "projector_dim": 128, "lr": 1e-3, "weight_decay": 1e-6, "augmentation_noise": 0.1, "edge_dropout": 0.1, "vicreg_similarity": 25.0, "vicreg_variance": 25.0, "vicreg_covariance": 1.0, "gradient_clip_norm": 1.0},
        "tower_b": {"economic_hidden_dim": 4, "conflict_hidden_dim": 4, "social_hidden_dim": 4, "sequence_length": 3, "dropout": 0.1, "lr": 1e-3, "weight_decay": 1e-6, "batch_size": 2048, "gradient_clip_norm": 1.0},
        "tower_c": {"hidden_dim": 16, "sequence_length": 5, "dropout": 0.1, "lr": 1e-3, "weight_decay": 1e-6, "batch_size": 2048, "shock_weight": 5.0, "reconstruction_weight": 0.3, "variance_weight": 5.0, "covariance_weight": 5.0},
        "minakawa_ggae_gravity": {"encoder_layers": 1, "embedding_dim": 1, "learning_rate": 1e-3, "weight_decay": 1e-6, "dropout": 0.1, "feature_lag": 1, "mlp_depth": 3, "encoder_activation": "relu"},
        "minakawa_mlp_paper": {"encoder_layers": 1, "embedding_dim": 4, "hidden_width": 16, "learning_rate": 1e-3, "weight_decay": 1e-6, "dropout": 0.1, "feature_lag": 1, "mlp_depth": 3, "encoder_activation": "relu"},
        "minakawa_mlp_rich": {"encoder_layers": 1, "embedding_dim": 8, "hidden_width": 32, "learning_rate": 1e-3, "weight_decay": 1e-6, "dropout": 0.1, "feature_lag": 1, "mlp_depth": 3, "encoder_activation": "relu"},
        "random_forest": {"n_estimators": 1000, "criterion": "squared_error", "bootstrap": True, "max_depth": 8, "min_samples_leaf": 1, "min_samples_split": 2, "max_features": 1.0, "max_samples": 1.0},
        "fusion": {
            "head_geometry": "64x32", "head_dropout": 0.1,
            "weight_decay": 1e-6, "cagrad_alpha": 0.4,
            "auxiliary_absolute_log_coefficient": 0.1, "burn_in_epochs": 25,
            "kd_coefficient": 0.3, "tower_a_lr": 1e-4, "tower_b_lr": 1e-4,
            "tower_c_lr": 1e-4, "fusion_lr": 1e-3, "condition": "rolling",
        },
    }
    # 2. Derive head widths through the same normalization used by the studies.
    if study_key not in defaults:
        raise KeyError(study_key)
    values = dict(defaults[study_key])
    return normalize_fusion_parameters(values) if study_key == "fusion" else values


def adapter_for(study_key: str, features, *, device: str = "cpu", **kwargs):
    if study_key == "tower_a":
        return TowerAAdapter(features, device=device)
    if study_key == "tower_b":
        return TowerBAdapter(features, device=device)
    if study_key == "tower_c":
        return TowerCAdapter(features, device=device)
    if study_key.startswith("minakawa_"):
        return MinakawaAdapter(features, variant=study_key.removeprefix("minakawa_"), device=device)
    if study_key == "random_forest":
        return RandomForestAdapter(features, device="cpu")
    if study_key == "fusion":
        return FusionAdapter(features, device=device, **kwargs)
    raise KeyError(study_key)


def _selected_checkpoint_score(result: NeuralTrialResult) -> CheckpointScore:
    selected_epoch = int(result.checkpoint_selection.chosen_epoch)
    matches = [score for score in result.scores if score.epoch == selected_epoch]
    if len(matches) != 1:
        raise ArtifactError("Selected checkpoint is absent or duplicated in trajectory.")
    return matches[0]


def _smoke_graph(root: Path) -> ScopedRepository:
    root.mkdir(parents=True, exist_ok=True)
    years = tuple(range(1995, 2019))
    n = 4
    raw = np.full((len(years), n, n), np.nan, dtype=np.float32)
    observed = np.zeros_like(raw, dtype=bool)
    for t in range(len(years)):
        for src in range(n):
            for dst in range(n):
                if src != dst:
                    raw[t, src, dst] = float(2 + src + 2 * dst + t)
                    observed[t, src, dst] = True
    legacy = np.where(observed, raw, 0.0).astype(np.float32)
    inference = np.ones((n, n), dtype=bool); np.fill_diagonal(inference, False)
    for name, value in {
        "bilateral_target_flows.npy": raw, "bilateral_target_observed_mask.npy": observed,
        "adj_matrices.npy": legacy, "inference_edge_mask.npy": inference,
        "world_inflow_totals.npy": np.ones((len(years), n), dtype=np.float32),
        "world_inflow_available_mask.npy": np.ones((len(years), n), dtype=bool),
    }.items():
        np.save(root / name, value)
    labels = tuple(f"N{i}" for i in range(n))
    np.save(root / "node_labels.npy", np.asarray(labels))
    static_universe = root / "static_prediction_universe.npy"
    np.save(static_universe, inference)
    write_causal_mask_artifacts(
        flows=raw, observed_mask=observed, static_prediction_universe=inference,
        years=years, node_labels=labels, output_root=root / "causal_masks_v1",
        input_flow_path=root / "bilateral_target_flows.npy",
        observation_mask_path=root / "bilateral_target_observed_mask.npy",
        static_prediction_universe_path=static_universe, node_order_path=root / "node_labels.npy",
        cutoffs=(2015, 2016, 2017),
    )
    manifest = NodeUniverseManifest.from_labels(labels, "bounded_smoke_fixture")
    return ScopedRepository(root, node_universe=manifest)


def run_bounded_smoke(
    study_key: str,
    *,
    output_root: Path,
    configuration: Mapping[str, Any] | None = None,
    device: str = "cpu",
) -> dict[str, Any]:
    """Run one real adapter on an isolated temporary fixture.

    The returned result is explicitly non-production and never receives a
    completion marker accepted by the selection registry.
    """
    temporary_root = configured_temporary_root()
    temporary_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="scientific_hpo_smoke_", dir=temporary_root) as temp:
        temp_root = Path(temp)
        repository = _smoke_graph(temp_root / "graph")
        fold = DEVELOPMENT_FOLDS[0]
        bundle = build_fold_artifacts(repository, fold)
        features = synthetic_feature_bundle(bundle)
        capability = bundle.adapter_capability()
        scorer = bundle._scorer
        contract = TUNER_CONTRACTS[study_key]
        epochs = (1, 2) if contract.max_epochs is not None else (1,)
        config = (
            dict(configuration)
            if configuration is not None
            else default_configuration(study_key)
        )
        if study_key == "fusion":
            config = normalize_fusion_parameters(config)
        if study_key == "fusion":
            tower_states = {}
            tower_configs = {}
            for tower_key in ("tower_a", "tower_b", "tower_c"):
                tower_config = default_configuration(tower_key)
                tower_adapter = adapter_for(tower_key, features, device=device)
                trajectory = tower_adapter.fit_trajectory(
                    capability, config=tower_config, model_seed=42, checkpoint_epochs=(1,)
                )[1]
                tower_states[tower_key] = trajectory.checkpoint_state
                tower_configs[tower_key] = tower_config
            tower_bundle = build_tower_state_bundle(
                states=tower_states, configs=tower_configs,
                feature_hash=features.feature_hash, fold_id=fold.fold_id, seed=42,
                node_order_hash=bundle.fold_manifest.node_order_hash,
                preprocessor_hash=sha256_json({}),
            )
            teacher_hash = "smoke-rf-config"
            teacher_rows = []
            for target_index in range(1, len(capability.training.years)):
                eligible = (
                    capability.training.training_edge_mask
                    & capability.training.observed_mask[target_index]
                    & np.isfinite(capability.training.raw_targets[target_index])
                )
                for source, destination in zip(*np.where(eligible)):
                    teacher_rows.append({
                        "target_year": capability.training.years[target_index],
                        "source_idx": int(source), "destination_idx": int(destination),
                        "pred_log": float(np.log1p(capability.training.raw_targets[target_index, source, destination])),
                        "generated_mask": True, "fitted_mask": True, "available_mask": True,
                        "fit_cutoff_year": capability.training.years[target_index] - 1,
                        "train_start_year": capability.training.years[0],
                        "train_row_count": max(1, target_index),
                        "selected_rf_config_hash": teacher_hash, "rf_random_state": 42,
                    })
            adapter = adapter_for(
                "fusion", features, tower_bundle=tower_bundle,
                device=device,
                teacher_frame=pd.DataFrame(teacher_rows),
                selected_rf_config_hash=teacher_hash,
                teacher_ledger_hash="bounded-smoke-ledger",
                test_contract={"burn_in_epochs": 1, "max_post_burn_in_epochs": 2},
            )
            smoke_model = adapter._new_model(config, "rolling")
            complexity = shared_module_parameter_count(
                dict(smoke_model.named_parameters()),
                tower_prefixes=("tower_a", "tower_b", "tower_c"),
            )
            head_linear_widths = [
                int(module.out_features)
                for module in smoke_model.head
                if hasattr(module, "out_features")
            ]
            config["condition"] = "rolling"
            score = run_neural_trial(
                adapter, capability, config=config, model_seed=42,
                checkpoint_epochs=epochs, bootstrap_plan=None, scorer=scorer,
            )
            pairing = adapter.last_pairing_records
            conditions = ["rf_distill", "rolling"]
        else:
            complexity = None
            head_linear_widths = None
            adapter = adapter_for(study_key, features, device=device)
            result = run_neural_trial(
                adapter, capability, config=config, model_seed=42,
                checkpoint_epochs=epochs, bootstrap_plan=None, scorer=scorer,
            )
            score = result
            pairing = None
            conditions = None
        payload = {
            "schema_version": "smoke_v1", "study_key": study_key, "production_eligible": False,
            "protocol_run_id": "bounded_smoke", "fold_id": fold.fold_id,
            "epochs": list(epochs), "selected_epoch": int(score.checkpoint_selection.chosen_epoch),
            "scores": [float(item.point_log_mae) for item in score.scores],
            "conditions": conditions, "pairing": pairing,
            "configuration": config,
            "shared_parameter_complexity": complexity,
            "head_linear_widths": head_linear_widths,
            "selected_checkpoint_diagnostics": dict(
                (score.checkpoint_diagnostics or {}).get(
                    int(score.checkpoint_selection.chosen_epoch), {}
                )
            ),
            "bootstrap_plan_id": score.bootstrap_plan.plan_id,
            "metric_universe_row_count": score.bootstrap_plan.metric_universe_row_count,
            "feature_hash": features.feature_hash, "test_accessed": False,
            "resolved_device": adapter.device,
        }
        output_root.mkdir(parents=True, exist_ok=True)
        atomic_write_json(output_root / f"SMOKE_{study_key}.json", payload)
        return payload


def reconstruct_fusion_shortlist(
    study: Any,
) -> tuple[list[BroadTrialRecord], dict[str, Any], dict[str, Any]]:
    """Reconstruct canonical Fusion configs from persisted Optuna trials."""
    broad_records: list[BroadTrialRecord] = []
    by_id: dict[str, Any] = {}
    for trial in study.trials:
        if trial.value is None:
            continue
        state = getattr(trial.state, "name", str(trial.state)).upper()
        trial_id = f"trial_{trial.number}"
        by_id[trial_id] = trial
        broad_records.append(BroadTrialRecord(
            trial_id=trial_id,
            trial_number=int(trial.number),
            config=normalize_fusion_parameters(trial.params),
            broad_score=float(trial.value),
            state=state,
            full_trajectory_complete=state == "COMPLETE",
            pruned=state == "PRUNED",
        ))
    shortlist = select_top_five_completed(broad_records)
    configs = {
        trial_id: normalize_fusion_parameters(by_id[trial_id].params)
        for trial_id in shortlist["trial_ids"]
    }
    return broad_records, shortlist, configs


def _atomic_torch_save(path: Path, value: Any) -> str:
    import os
    import tempfile
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        torch.save(value, temporary)
        with temporary.open("r+b") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return sha256_file(path)


def _write_or_validate_selected_artifact(
    path: Path,
    payload: Mapping[str, Any],
    *,
    state_container: str,
) -> str:
    import torch

    if not path.exists():
        return _atomic_torch_save(path, dict(payload))
    existing = torch.load(path, map_location="cpu", weights_only=False)
    for field in ("study_key", "selected_trial_id", "config"):
        if existing.get(field) != payload.get(field):
            raise ArtifactError("Existing selected artifact identity differs.")
    existing_states = existing.get(state_container, {})
    requested_states = payload.get(state_container, {})
    if set(existing_states) != set(requested_states):
        raise ArtifactError("Existing selected artifact state inventory differs.")
    for key in requested_states:
        existing_record = existing_states[key]
        requested_record = requested_states[key]
        if (
            existing_record.get("checkpoint_sha256")
            and existing_record.get("checkpoint_sha256")
            == requested_record.get("checkpoint_sha256")
        ):
            continue
        existing_state = existing_record.get(
            "state", existing_record.get("checkpoint_state")
        )
        requested_state = requested_record.get(
            "state", requested_record.get("checkpoint_state")
        )
        if (
            existing_state is None
            or requested_state is None
            or initial_student_state_hash(existing_state)
            != initial_student_state_hash(requested_state)
        ):
            raise ArtifactError("Existing selected artifact checkpoint differs.")
    return sha256_file(path)


def _write_trial_fold_artifacts(
    *,
    study_root: Path,
    trial_number: int,
    config: Mapping[str, Any],
    fold: Any,
    bundle: Any,
    features: Any,
    seed: int,
    result: Any,
    condition: str | None,
    device_record: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Persist every checkpoint before any trial can be considered complete."""
    namespace = (
        "shortlist_runs"
        if str(condition or "").startswith("shortlist")
        else "trials"
    )
    run_root = (
        study_root / namespace / f"trial_{trial_number}" / fold.fold_id
        / f"seed_{seed}" / (condition or "broad")
    )
    run_root.mkdir(parents=True, exist_ok=True)
    protocol_root = study_root.parents[1]
    atomic_write_json(run_root / "fold_manifest.json", bundle.fold_manifest.to_dict())
    atomic_write_json(run_root / "feature_manifest.json", {
        "feature_hash": features.feature_hash,
        "production_eligible": bool(features.production_eligible),
        "provenance": {
            name: record.to_dict() for name, record in features.provenance.items()
        },
    })
    atomic_write_json(run_root / "preprocessors.json", {
        name: preprocessor.to_dict()
        for name, preprocessor in features.preprocessors.items()
    })

    score_by_epoch = {int(score.epoch): score for score in result.scores}
    metric_rows = []
    checkpoint_files = {}
    prediction_files = {}
    for epoch in sorted(score_by_epoch):
        state = (result.checkpoint_states or {}).get(epoch)
        if state is None:
            raise ArtifactError("Checkpoint state missing from trial result.")
        checkpoint_path = run_root / "checkpoints" / f"epoch_{epoch}.pt"
        checkpoint_sha256 = _atomic_torch_save(checkpoint_path, state)
        checkpoint_files[str(epoch)] = {
            "path": store_protocol_artifact(protocol_root, checkpoint_path),
            "sha256": checkpoint_sha256,
        }
        prediction = np.asarray((result.validation_predictions or {}).get(epoch))
        if prediction.shape != bundle.prediction_eligible.shape:
            raise ArtifactError("Validation prediction ledger has the wrong shape.")
        scoring = bundle._scorer.score(prediction)
        rows, cols = np.where(bundle.prediction_eligible)
        frame = pd.DataFrame({
            "validation_year": int(fold.validation_year),
            "source_idx": rows.astype(int),
            "destination_idx": cols.astype(int),
            "pred_log": prediction[rows, cols],
            "truth_available": scoring.observed_mask[rows, cols].astype(bool),
            "metric_eligible": scoring.metric_eligible[rows, cols].astype(bool),
        })
        ledger_path = run_root / "validation_predictions" / f"epoch_{epoch}.parquet"
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = ledger_path.with_name(f".{ledger_path.name}.tmp")
        frame.to_parquet(temporary_path, index=False)
        import os
        with temporary_path.open("r+b") as handle:
            os.fsync(handle.fileno())
        temporary_path.replace(ledger_path)
        prediction_files[str(epoch)] = {
            "path": store_protocol_artifact(protocol_root, ledger_path),
            "sha256": sha256_file(ledger_path),
            "row_count": int(len(frame)),
            "metric_row_count": int(frame["metric_eligible"].sum()),
        }
        score = score_by_epoch[epoch]
        metric_rows.append({
            "epoch": epoch,
            "reason": (
                "epoch_1" if epoch == 1
                else "final" if epoch == max(score_by_epoch)
                else "interval"
            ),
            "point_log_mae": float(score.point_log_mae),
            "bootstrap_se": float(score.bootstrap_se),
            "bootstrap_replicates": np.asarray(score.bootstrap_replicates).tolist(),
            "bootstrap_plan_id": score.plan_id,
            "prediction_ledger_sha256": prediction_files[str(epoch)]["sha256"],
            "checkpoint_file_sha256": checkpoint_files[str(epoch)]["sha256"],
            "checkpoint_state_hash": score.ledger_hash,
            "metric_eligible_rows": prediction_files[str(epoch)]["metric_row_count"],
            "diagnostics": dict((result.checkpoint_diagnostics or {}).get(epoch, {})),
        })
    atomic_write_bytes(
        run_root / "checkpoint_metrics.jsonl",
        b"".join(
            (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
            for row in metric_rows
        ),
    )
    decision = result.checkpoint_selection
    atomic_write_json(run_root / "checkpoint_selection.json", {
        "chosen_epoch": int(decision.chosen_epoch),
        "minimum_epoch": int(decision.minimum_epoch),
        "minimum_point_log_mae": float(decision.minimum_point_log_mae),
        "minimum_bootstrap_se": float(decision.minimum_bootstrap_se),
        "threshold": float(decision.threshold),
        "candidate_epochs": list(decision.candidate_epochs),
        "selection_rule": "earliest_checkpoint_within_best_plus_2_bootstrap_se",
    })
    manifest = {
        "schema_version": "trial_fold_v1",
        "created_at_utc": utc_now(),
        "trial_number": int(trial_number),
        "fold_id": fold.fold_id,
        "validation_year": int(fold.validation_year),
        "seed": int(seed),
        "condition": condition or "broad",
        "config": dict(config),
        "config_hash": sha256_json(dict(config)),
        "full_trajectory_complete": bool(result.full_trajectory_complete),
        "mandatory_checkpoint_epochs": sorted(score_by_epoch),
        "checkpoint_files": checkpoint_files,
        "prediction_files": prediction_files,
        "bootstrap_plan": result.bootstrap_plan.to_dict(),
        "execution_device": dict(device_record or {"resolved_device": "cpu"}),
        "completion_status": "completed",
    }
    atomic_write_json(run_root / "trial_fold_manifest.json", manifest)
    atomic_write_json(run_root / "COMPLETED.json", {
        "completion_status": "completed",
        "trial_fold_manifest_sha256": sha256_file(run_root / "trial_fold_manifest.json"),
    })
    return manifest


def _trial_fold_root(
    study_root: Path,
    *,
    trial_number: int,
    fold_id: str,
    seed: int,
    condition: str | None,
) -> Path:
    namespace = (
        "shortlist_runs"
        if str(condition or "").startswith("shortlist")
        else "trials"
    )
    return (
        study_root / namespace / f"trial_{trial_number}" / fold_id
        / f"seed_{seed}" / (condition or "broad")
    )


def _write_infeasible_trial_fold_artifact(
    *,
    study_root: Path,
    trial_number: int,
    config: Mapping[str, Any],
    fold: Any,
    seed: int,
    condition: str | None,
    error: InfeasibleTrialError,
) -> None:
    """Persist an auditable failure without fabricating a finite loss."""
    root = _trial_fold_root(
        study_root, trial_number=trial_number, fold_id=fold.fold_id,
        seed=seed, condition=condition,
    )
    root.mkdir(parents=True, exist_ok=True)
    atomic_write_json(root / "INFEASIBLE.json", {
        "schema_version": "trial_fold_infeasible_v2",
        "trial_number": int(trial_number), "fold_id": fold.fold_id,
        "validation_year": int(fold.validation_year), "seed": int(seed),
        "condition": condition or "broad", "config": dict(config),
        "infeasible": True, "reason": error.reason,
        "diagnostics": dict(error.diagnostics),
    })


def _load_completed_trial_result(
    run_root: Path,
    *,
    bootstrap_plan_root: Path,
) -> NeuralTrialResult | None:
    marker_path = run_root / "COMPLETED.json"
    manifest_path = run_root / "trial_fold_manifest.json"
    if not marker_path.exists() and not manifest_path.exists():
        return None
    if not marker_path.exists() or not manifest_path.exists():
        raise ArtifactError("Shortlist resume found a partial fold artifact.")
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    if marker.get("trial_fold_manifest_sha256") != sha256_file(manifest_path):
        raise ArtifactError("Shortlist resume fold-manifest hash mismatch.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    study_root = run_root.parents[4]
    protocol_root = study_root.parents[1]
    for record in manifest["prediction_files"].values():
        try:
            resolve_protocol_artifact(
                protocol_root, record["path"], expected_sha256=record["sha256"]
            )
        except ArtifactError as exc:
            raise ArtifactError(
                "Shortlist resume prediction-ledger hash mismatch."
            ) from exc
    plan_meta = manifest["bootstrap_plan"]
    plan = BootstrapPlan.load(
        bootstrap_plan_root / manifest["fold_id"] / f'{plan_meta["universe_hash"]}.npz',
        bootstrap_plan_root / manifest["fold_id"] / f'{plan_meta["universe_hash"]}.json',
    )
    metrics = [
        json.loads(line)
        for line in (run_root / "checkpoint_metrics.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]
    scores = tuple(
        CheckpointScore(
            epoch=int(row["epoch"]),
            point_log_mae=float(row["point_log_mae"]),
            bootstrap_replicates=np.asarray(
                row["bootstrap_replicates"], dtype=np.float64
            ),
            bootstrap_se=float(row["bootstrap_se"]),
            plan_id=str(row["bootstrap_plan_id"]),
            ledger_hash=row.get("checkpoint_state_hash"),
        )
        for row in metrics
    )
    decision_value = json.loads(
        (run_root / "checkpoint_selection.json").read_text(encoding="utf-8")
    )
    decision = CheckpointSelection(
        chosen_epoch=int(decision_value["chosen_epoch"]),
        minimum_epoch=int(decision_value["minimum_epoch"]),
        minimum_point_log_mae=float(decision_value["minimum_point_log_mae"]),
        minimum_bootstrap_se=float(decision_value["minimum_bootstrap_se"]),
        threshold=float(decision_value["threshold"]),
        candidate_epochs=tuple(map(int, decision_value["candidate_epochs"])),
    )
    import torch

    states = {}
    for epoch, record in manifest["checkpoint_files"].items():
        try:
            path = resolve_protocol_artifact(
                protocol_root, record["path"], expected_sha256=record["sha256"]
            )
        except ArtifactError as exc:
            raise ArtifactError("Shortlist resume checkpoint hash mismatch.") from exc
        states[int(epoch)] = torch.load(
            path, map_location="cpu", weights_only=False
        )
    return NeuralTrialResult(
        scores=scores,
        checkpoint_selection=decision,
        full_trajectory_complete=bool(manifest["full_trajectory_complete"]),
        model_seed=int(manifest["seed"]),
        checkpoint_states=states,
        checkpoint_diagnostics={
            int(row["epoch"]): dict(row.get("diagnostics", {}))
            for row in metrics
        },
        bootstrap_plan=plan,
    )


def _anchor_records(study: Any) -> list[dict[str, Any]]:
    records = []
    for trial in study.trials:
        attrs = dict(getattr(trial, "user_attrs", {}) or {})
        if attrs.get("is_minakawa_anchor"):
            records.append({
                "trial_number": int(trial.number),
                "state": getattr(trial.state, "name", str(trial.state)),
                "config": dict(trial.params),
                "anchor_index": int(attrs["anchor_index"]),
                "counts_inside_locked_budget": True,
            })
    return sorted(records, key=lambda row: row["anchor_index"])


def _write_broad_trial_manifest(
    *,
    study_root: Path,
    trial: Any,
    config: Mapping[str, Any],
    seed: int,
    fold_ids: list[str],
    objective_value: float,
    extra: Mapping[str, Any] | None = None,
    device_record: Mapping[str, Any] | None = None,
) -> None:
    trial_root = study_root / "trials" / f"trial_{int(trial.number)}"
    required_markers = [
        trial_root / fold_id / f"seed_{seed}" / condition / "COMPLETED.json"
        for fold_id in fold_ids
        for condition in (
            ("rolling", "rf_distill")
            if study_root.name == "fusion"
            else ("broad",)
        )
    ]
    if not all(path.exists() for path in required_markers):
        raise ArtifactError("A broad trial cannot complete before every fold artifact.")
    atomic_write_json(trial_root / "trial_manifest.json", {
        "schema_version": "trial_v1",
        "created_at_utc": utc_now(),
        "trial_number": int(trial.number),
        "config": dict(config),
        "config_hash": sha256_json(dict(config)),
        "broad_seed": int(seed),
        "fold_ids": fold_ids,
        "objective_value": float(objective_value),
        "search_space_fingerprint": search_space_fingerprint(study_root.name),
        "full_trajectory_complete": True,
        "execution_device": dict(device_record or {"resolved_device": "cpu"}),
        "completion_status": "completed",
        **dict(extra or {}),
    })
    atomic_write_json(trial_root / "COMPLETED.json", {
        "completion_status": "completed",
        "trial_manifest_sha256": sha256_file(trial_root / "trial_manifest.json"),
    })


def _completed_study_payload(
    study_root: Path,
    *,
    selected_family: str,
) -> dict[str, Any] | None:
    marker_path = study_root / "COMPLETED.json"
    manifest_path = study_root / "study_manifest.json"
    selected_path = study_root / "selected_configuration.json"
    existing = [path.exists() for path in (marker_path, manifest_path, selected_path)]
    if not any(existing):
        return None
    if not all(existing):
        raise ArtifactError("Study completion artifacts are only partially present.")
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    if (
        marker.get("study_manifest_sha256") != sha256_file(manifest_path)
        or marker.get("selected_configuration_sha256") != sha256_file(selected_path)
    ):
        raise ArtifactError("Study completion hashes do not match.")
    selected = json.loads(selected_path.read_text(encoding="utf-8"))
    validate_selected_configuration(
        selected, family=selected_family, protocol_root=study_root.parents[1]
    )
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def run_production_study(study_key: str, *, protocol_run_id: str, output_root: Path,
                         graph_dir: Path, node_universe_hash: str,
                         device: str = "cpu",
                         device_record: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Run persistent repository-owned Plan-1 family HPO."""
    if study_key == "fusion":
        raise ArtifactError(
            "Fusion must use run_joint_fusion_study; generic single-condition dispatch is forbidden."
        )
    verified_device = resolve_execution_device(study_key, device)
    if device_record is not None and device_record.get("resolved_device") != verified_device.resolved_device:
        raise ArtifactError("Caller device record differs from fail-closed device resolution.")
    device_record = dict(device_record or verified_device.to_dict())
    # The production path deliberately requires the future-safe universe
    # manifest in ScopedRepository.  It will fail closed before any trial if
    # the canonical B.1-derived mask has not been replaced/audited.
    repository = ScopedRepository(graph_dir)
    if repository.node_universe.provenance_hash != str(node_universe_hash):
        raise ArtifactError("CLI node-universe hash does not match the audited repository manifest.")
    folds = [(fold, build_fold_artifacts(repository, fold)) for fold in DEVELOPMENT_FOLDS]
    features = {
        fold.fold_id: ScopedFeatureRepository(repository).build(bundle)
        for fold, bundle in folds
    }
    run = StudyRun(study_key, protocol_run_id)
    study_root = output_root / "studies" / study_key
    study_root.mkdir(parents=True, exist_ok=True)
    study_path = study_root / "optuna.sqlite3"
    fold_hashes = {
        fold.fold_id: sha256_json(bundle.fold_manifest.to_dict()) for fold, bundle in folds
    }
    data_hashes = {
        fold.fold_id: bundle.fold_manifest.data_hash for fold, bundle in folds
    }
    source_hashes = {
        fold_id: value.feature_hash for fold_id, value in features.items()
    }
    completed = _completed_study_payload(
        study_root, selected_family=study_key
    )
    if completed is not None:
        selected = json.loads(
            (study_root / "selected_configuration.json").read_text(encoding="utf-8")
        )
        if (
            selected["source_hashes"].get("feature_bundle")
            != sha256_json(source_hashes)
            or selected["source_hashes"].get("execution_device")
            != sha256_json(device_record)
            or dict(selected["data_hashes"]) != data_hashes
            or dict(selected["fold_hashes"]) != fold_hashes
        ):
            raise ArtifactError("Completed study provenance is stale.")
        return completed
    study = create_or_resume_optuna_study(
        run,
        storage=f"sqlite:///{study_path}",
        fold_hashes=fold_hashes,
        source_hashes={
            **source_hashes,
            "execution_device": sha256_json(device_record),
        },
        data_hashes=data_hashes,
    )
    contract = run.contract

    def objective(trial, seed):
        # Optuna samples the locked parameters; epoch budgets remain contract
        # constants and are never exposed as trial parameters.
        from Tuning.search_spaces import suggest_parameters, suggest_minakawa_parameters, suggest_fusion_parameters
        if study_key.startswith("minakawa_"):
            config = suggest_minakawa_parameters(trial, study_key.removeprefix("minakawa_"))
        elif study_key == "fusion":
            config = suggest_fusion_parameters(trial)
        else:
            config = suggest_parameters(trial, study_key)
        year_scores = {}
        for fold, bundle in folds:
            feature_bundle = features[fold.fold_id]
            adapter = adapter_for(study_key, feature_bundle, device=device)
            capability = bundle.adapter_capability()
            scorer = bundle._scorer
            epochs = checkpoint_epochs(contract.max_epochs, contract.checkpoint_interval) if contract.max_epochs else (1,)
            try:
                result = run_neural_trial(
                    adapter, capability, config=config, model_seed=seed,
                    checkpoint_epochs=epochs, bootstrap_plan=None, scorer=scorer,
                    bootstrap_plan_root=output_root / "bootstrap_plans",
                )
            except InfeasibleTrialError as exc:
                _write_infeasible_trial_fold_artifact(
                    study_root=study_root, trial_number=int(trial.number), config=config,
                    fold=fold, seed=seed, condition=None, error=exc,
                )
                trial.set_user_attr("infeasible", True)
                trial.set_user_attr("infeasibility_reason", exc.reason)
                trial.set_user_attr("infeasibility_diagnostics", dict(exc.diagnostics))
                raise
            chosen = _selected_checkpoint_score(result)
            year_scores[fold.validation_year] = float(chosen.point_log_mae)
            _write_trial_fold_artifacts(
                study_root=study_root, trial_number=int(trial.number),
                config=config, fold=fold, bundle=bundle, features=feature_bundle,
                seed=seed, result=result, condition=None,
                device_record=device_record,
            )
        if study_key in {"tower_a", "tower_b"}:
            summary = stability_summary(list(year_scores.values()))
            objective_value = float(summary["stability_score"])
            for key, value in summary.items():
                trial.set_user_attr(f"stability_{key}", value)
            trial.set_user_attr("infeasible", False)
            extra = {
                "stability": summary,
                "stability_lambda": 0.5,
                "std_ddof": 0,
                "infeasibility_count": 0,
            }
        else:
            from Scientific_Protocol.bootstrap import aggregate_equal_year
            objective_value = aggregate_equal_year(year_scores)
            extra = None
        _write_broad_trial_manifest(
            study_root=study_root,
            trial=trial,
            config=config,
            seed=seed,
            fold_ids=[fold.fold_id for fold, _ in folds],
            objective_value=objective_value,
            extra=extra,
            device_record=device_record,
        )
        return objective_value

    run_broad_trials(run, objective, study=study)
    selection = _run_shortlist_and_publish(
        study_key, study=study, folds=folds, features=features,
        output_root=study_root, protocol_run_id=protocol_run_id,
        bootstrap_plan_root=output_root / "bootstrap_plans",
        protocol_root=output_root,
        device=device,
        device_record=device_record,
    )
    payload = {
        "study_key": study_key, "protocol_run_id": protocol_run_id,
        "broad_trials": contract.broad_trials, "sampler_seed": 20260723,
        "shortlist_seeds": list(SHORTLIST_SEEDS), "production_eligible": True,
        "search_space_fingerprint": search_space_fingerprint(study_key),
        "optuna_database": store_protocol_artifact(output_root, study_path),
        "anchors": _anchor_records(study),
        "completion_status": "selected_configuration_published",
        "execution_device": dict(device_record),
        "selected_configuration": selection,
    }
    atomic_write_json(study_root / "study_manifest.json", payload)
    atomic_write_json(study_root / "COMPLETED.json", {
        "completion_status": "completed",
        "study_key": study_key,
        "study_manifest_sha256": sha256_file(study_root / "study_manifest.json"),
        "selected_configuration_sha256": sha256_file(study_root / "selected_configuration.json"),
    })
    return payload


def _run_shortlist_and_publish(study_key: str, *, study: Any, folds: list[tuple[Any, Any]],
                               features: Mapping[str, Any], output_root: Path,
                               protocol_run_id: str,
                               bootstrap_plan_root: Path,
                               protocol_root: Path,
                               device: str,
                               device_record: Mapping[str, Any]) -> dict[str, Any]:
    """Complete top-five, 3x3 reranking, checkpoint, and artifact publication."""
    broad_records = []
    for trial in study.trials:
        state = getattr(
            trial.state, "name", str(trial.state).split(".")[-1]
        ).upper()
        attrs = dict(getattr(trial, "user_attrs", {}) or {})
        broad_records.append(BroadTrialRecord(
            trial_id=f"trial_{trial.number}",
            trial_number=int(trial.number),
            config=dict(trial.params),
            broad_score=float(trial.value) if trial.value is not None else None,
            state=state,
            full_trajectory_complete=state == "COMPLETE",
            pruned=state == "PRUNED",
            feasible=not bool(attrs.get("infeasible", False)),
            validation_loss_mean=attrs.get("stability_mean_validation_loss"),
            validation_loss_std=attrs.get("stability_validation_loss_std"),
            worst_validation_loss=attrs.get("stability_worst_validation_loss"),
            infeasibility_count=1 if bool(attrs.get("infeasible", False)) else 0,
        ))
    shortlist = select_top_five_completed(broad_records)
    by_trial = {f"trial_{trial.number}": trial for trial in study.trials}
    atomic_write_json(output_root / "broad_rankings.json", {
        "study_key": study_key,
        "records": [record.__dict__ | {"config_hash": record.config_hash} for record in broad_records],
    })
    atomic_write_json(output_root / "shortlist.json", shortlist)
    reranked = []
    for trial_id in shortlist["trial_ids"]:
        trial = by_trial[trial_id]
        config = dict(trial.params)
        for seed in SHORTLIST_SEEDS:
            for fold, bundle in folds:
                feature_bundle = features[fold.fold_id]
                contract = TUNER_CONTRACTS[study_key]
                epochs = checkpoint_epochs(contract.max_epochs, contract.checkpoint_interval) if contract.max_epochs else (1,)
                run_root = _trial_fold_root(
                    output_root,
                    trial_number=int(trial.number),
                    fold_id=fold.fold_id,
                    seed=seed,
                    condition="shortlist",
                )
                try:
                    result = _load_completed_trial_result(
                        run_root, bootstrap_plan_root=bootstrap_plan_root
                    )
                    if result is None:
                        adapter = adapter_for(study_key, feature_bundle, device=device)
                        capability = bundle.adapter_capability()
                        result = run_neural_trial(
                            adapter, capability, config=config, model_seed=seed,
                            checkpoint_epochs=epochs, bootstrap_plan=None, scorer=bundle._scorer,
                            bootstrap_plan_root=bootstrap_plan_root,
                        )
                        _write_trial_fold_artifacts(
                            study_root=output_root,
                            trial_number=int(trial.number),
                            config=config, fold=fold, bundle=bundle, features=feature_bundle,
                            seed=seed, result=result, condition="shortlist",
                            device_record=device_record,
                        )
                except InfeasibleTrialError as exc:
                    _write_infeasible_trial_fold_artifact(
                        study_root=output_root, trial_number=int(trial.number), config=config,
                        fold=fold, seed=seed, condition="shortlist", error=exc,
                    )
                    reranked.append({
                        "trial_id": trial_id, "trial_number": int(trial.number),
                        "config": config, "seed": int(seed), "fold_id": fold.fold_id,
                        "validation_year": fold.validation_year, "feasible": False,
                        "infeasibility_reason": exc.reason,
                        "infeasibility_diagnostics": dict(exc.diagnostics),
                    })
                    continue
                plan = result.bootstrap_plan
                chosen = _selected_checkpoint_score(result)
                reranked.append({
                    "trial_id": trial_id, "trial_number": int(trial.number), "config": config,
                    "seed": int(seed), "fold_id": fold.fold_id, "validation_year": fold.validation_year,
                    "point_score": float(chosen.point_log_mae), "selected_epoch": None if contract.max_epochs is None else int(result.checkpoint_selection.chosen_epoch),
                    "bootstrap_replicates": np.asarray(chosen.bootstrap_replicates).tolist(),
                    "bootstrap_provenance": {
                        "bootstrap_plan_id": chosen.plan_id, "ordered_universe_hash": plan.universe_hash,
                        "validation_fold": fold.fold_id, "condition": "rf" if study_key == "random_forest" else "log_mae",
                        "seed": int(seed), "replicate_count": int(plan.replicates),
                    },
                    "feasible": True, "checkpoint_sha256": chosen.ledger_hash,
                    "checkpoint_state": result.checkpoint_states.get(int(result.checkpoint_selection.chosen_epoch), {}) if result.checkpoint_states else {},
                })
    grouped = {}
    for row in reranked:
        if not row.get("feasible", True):
            continue
        grouped.setdefault(row["trial_id"], {}).setdefault(row["validation_year"], []).append(row)
    aggregate_scores = {
        trial_id: float(np.mean([row["point_score"] for rows_by_year in years.values() for row in rows_by_year]))
        for trial_id, years in grouped.items()
    }
    if study_key in {"tower_a", "tower_b"}:
        candidates = []
        for trial_id in shortlist["trial_ids"]:
            rows = [row for row in reranked if row["trial_id"] == trial_id]
            valid_rows = [row for row in rows if row.get("feasible", True)]
            candidates.append({
                "candidate_id": trial_id,
                "trial_number": int(by_trial[trial_id].number),
                "feasible": len(rows) == 9 and len(valid_rows) == 9,
                "validation_losses": [row["point_score"] for row in valid_rows],
                "infeasibility_count": len(rows) - len(valid_rows),
            })
        selected = select_stable_candidate(candidates)
        selected_id = str(selected["selected_candidate_id"])
        aggregate_scores = {
            str(candidate["candidate_id"]): float(summary["stability_score"])
            for candidate, summary in (
                (candidate, stability_summary(candidate["validation_losses"]))
                for candidate in candidates if candidate["feasible"]
            )
        }
    elif study_key == "random_forest":
        candidates = []
        for trial_id, years in grouped.items():
            # Average seed replicates within each validation year only after
            # each row carries its exact plan provenance.
            records = {}
            for row in reranked:
                if row["trial_id"] == trial_id:
                    provenance = row["bootstrap_provenance"]
                    records[(int(row["validation_year"]), int(row["seed"]))] = {
                        "replicates": row["bootstrap_replicates"],
                        "bootstrap_plan_id": provenance["bootstrap_plan_id"],
                        "ordered_universe_hash": provenance["ordered_universe_hash"],
                        "validation_fold": provenance["validation_fold"],
                        "condition": provenance["condition"],
                        "seed": provenance["seed"],
                        "replicate_count": provenance["replicate_count"],
                    }
            from Scientific_Protocol.bootstrap import aggregate_shortlist_bootstrap
            aggregate = aggregate_shortlist_bootstrap(records)
            candidates.append({
                "candidate_id": trial_id, "trial_number": next(row["trial_number"] for row in reranked if row["trial_id"] == trial_id),
                "completed": True, "selected_seed": None, "point_score": aggregate_scores[trial_id],
                "bootstrap_replicates": aggregate["replicates"], "bootstrap_provenance": {
                    "bootstrap_plan_id": sha256_json(aggregate["year_metadata"]), "ordered_universe_hash": sha256_json(aggregate["year_metadata"]),
                    "validation_fold": "fold_2016_2018_equal_year", "condition": "rf",
                    "seed": 42, "model_seeds": list(SHORTLIST_SEEDS),
                    "replicate_count": 500,
                }, "config": dict(next(row["config"] for row in reranked if row["trial_id"] == trial_id)),
            })
        selected = select_rf_shortlist(
            candidates,
            total_feature_count=int(next(iter(features.values())).rf_train_x.shape[1]),
        )
        selected_id = selected["selected_candidate_id"]
    else:
        selected_id = min(aggregate_scores, key=lambda trial_id: (aggregate_scores[trial_id], trial_id))
        selected = {"selected_candidate_id": selected_id, "equal_year_score": aggregate_scores[selected_id]}
    selected_rows = [
        row for row in reranked
        if row["trial_id"] == selected_id and row.get("feasible", True)
    ]
    selected_epochs = [int(row["selected_epoch"]) for row in selected_rows if row["selected_epoch"] is not None]
    contract = TUNER_CONTRACTS[study_key]
    final_epoch = None if contract.max_epochs is None else derive_final_epoch(
        selected_epochs, interval=int(contract.checkpoint_interval), maximum_epoch=int(contract.max_epochs), require_nine=True,
    )
    artifact_dir = output_root / "selected_artifacts"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = artifact_dir / f"{study_key}_selected_checkpoint.pt"
    selected_states = {}
    for row in sorted(selected_rows, key=lambda value: (value["seed"], value["validation_year"])):
        provenance_key = f'{row["fold_id"]}_seed_{row["seed"]}_epoch_{row["selected_epoch"]}'
        if provenance_key in selected_states or row.get("checkpoint_state") is None:
            raise ArtifactError("Selected checkpoint provenance is missing or duplicated.")
        selected_states[provenance_key] = {
            "fold_id": row["fold_id"], "validation_year": row["validation_year"],
            "seed": row["seed"], "selected_epoch": row["selected_epoch"],
            "checkpoint_sha256": row["checkpoint_sha256"],
            "state": row["checkpoint_state"],
        }
    # Persist all nine explicitly keyed states.  No append-order state can
    # masquerade as the selected artifact.
    artifact_hash = _write_or_validate_selected_artifact(artifact_path, {
        "study_key": study_key, "selected_trial_id": selected_id,
        "config": selected_rows[0]["config"],
        "checkpoint_states_by_provenance": selected_states,
    }, state_container="checkpoint_states_by_provenance")
    selected_config = build_selected_configuration(
        model_family="fusion_shared" if study_key == "fusion" else study_key,
        selected_parameters=selected_rows[0]["config"],
        shortlist_result={
            **shortlist, "selected_trial_id": selected_id, "reranking_rows": [
                {key: value for key, value in row.items() if key not in {"checkpoint_state", "bootstrap_replicates"}}
                for row in selected_rows
            ], "selected_checkpoint_decisions": [
                {"fold_id": row["fold_id"], "seed": row["seed"], "selected_epoch": row["selected_epoch"]}
                for row in selected_rows
            ],
        },
        final_epoch_budget=final_epoch, seed_manifest={"broad_seed": 42, "shortlist_seeds": list(SHORTLIST_SEEDS), "selected_seed": None},
        source_hashes={
            "feature_bundle": sha256_json({
                fold.fold_id: features[fold.fold_id].feature_hash
                for fold, _ in folds
            }),
            "execution_device": sha256_json(device_record),
        },
        data_hashes={fold.fold_id: bundle.fold_manifest.data_hash for fold, bundle in folds},
        fold_hashes={fold.fold_id: sha256_json(bundle.fold_manifest.to_dict()) for fold, bundle in folds},
        selected_artifact_sha256=artifact_hash, git_commit_or_tree_hash=protocol_run_id,
        selected_artifact_path=store_protocol_artifact(protocol_root, artifact_path),
    )
    atomic_write_json(output_root / "shortlist_results.json", {
        "study_key": study_key,
        "selection": selected,
        "rows": [
            {key: value for key, value in row.items() if key != "checkpoint_state"}
            for row in reranked
        ],
    })
    config_path = output_root / "selected_configuration.json"
    write_selected_configuration(
        config_path, selected_config, protocol_root=protocol_root
    )
    return {
        "selected_trial_id": selected_id,
        "selected_artifact_path": store_protocol_artifact(protocol_root, artifact_path),
        "selected_artifact_sha256": artifact_hash,
        "final_epoch_budget": final_epoch,
    }


class _FixedTrajectoryAdapter:
    """Expose one already-trained paired condition to the common scorer."""

    from Scientific_Protocol.constants import MODEL_INTERFACE_VERSION as interface_version

    def __init__(self, trajectories: Mapping[int, Any]) -> None:
        self.trajectories = dict(trajectories)

    def fit_trajectory(self, fold, *, config, model_seed, checkpoint_epochs):
        if set(map(int, checkpoint_epochs)) != set(self.trajectories):
            raise ArtifactError("Fixed Fusion trajectory checkpoint inventory mismatch.")
        return self.trajectories


def _load_selected_family(protocol_root: Path, family: str) -> dict[str, Any]:
    path = protocol_root / "studies" / family / "selected_configuration.json"
    if not path.exists():
        raise ArtifactError(f"Selected {family} configuration is not complete.")
    value = json.loads(path.read_text(encoding="utf-8"))
    validate_selected_configuration(
        value, family=family, protocol_root=protocol_root
    )
    return value


def _selected_state_for(
    config: Mapping[str, Any],
    fold_id: str,
    seed: int,
    *,
    protocol_root: Path,
) -> Mapping[str, Any]:
    import torch

    artifact_path = resolve_protocol_artifact(
        protocol_root,
        config["selected_artifact_path"],
        expected_sha256=config["selected_artifact_sha256"],
    )
    artifact = torch.load(artifact_path, map_location="cpu", weights_only=False)
    states = artifact.get("checkpoint_states_by_provenance", {})
    candidates = [
        value for value in states.values()
        if value.get("fold_id") == fold_id and int(value.get("seed", -1)) == int(seed)
    ]
    if len(candidates) != 1:
        raise ArtifactError(
            f"Selected tower artifact must contain one {fold_id}/seed-{seed} state."
        )
    return candidates[0]["state"]


def _fusion_tower_bundle(
    *,
    protocol_root: Path,
    fusion_root: Path,
    selected_towers: Mapping[str, Mapping[str, Any]],
    fold: Any,
    bundle: Any,
    features: Any,
    seed: int,
) -> Mapping[str, Any]:
    preprocessor_hash = sha256_json({
        name: preprocessor.to_dict()
        for name, preprocessor in features.preprocessors.items()
    })
    tower_bundle = build_tower_state_bundle(
        states={
            family: _selected_state_for(
                selected_towers[family], fold.fold_id, seed,
                protocol_root=protocol_root,
            )
            for family in ("tower_a", "tower_b", "tower_c")
        },
        configs={
            family: selected_towers[family]["selected_parameters"]
            for family in ("tower_a", "tower_b", "tower_c")
        },
        feature_hash=features.feature_hash,
        fold_id=fold.fold_id,
        seed=seed,
        node_order_hash=bundle.fold_manifest.node_order_hash,
        preprocessor_hash=preprocessor_hash,
    )
    return write_tower_state_bundle(
        fusion_root / "tower_bundles" / fold.fold_id / f"seed_{seed}",
        tower_bundle,
    )


def _score_paired_fusion(
    *,
    adapter: FusionAdapter,
    capability: Any,
    bundle: Any,
    config: Mapping[str, Any],
    seed: int,
    epochs: tuple[int, ...],
    bootstrap_root: Path,
) -> tuple[dict[str, Any], Mapping[str, Any]]:
    paired, pairing = adapter.fit_paired_trajectories(
        capability,
        config=config,
        model_seed=seed,
        checkpoint_epochs=epochs,
    )
    results = {}
    shared_plan = None
    for condition in ("rolling", "rf_distill"):
        condition_config = {**dict(config), "condition": condition}
        result = run_neural_trial(
            _FixedTrajectoryAdapter(paired[condition]),
            capability,
            config=condition_config,
            model_seed=seed,
            checkpoint_epochs=epochs,
            bootstrap_plan=shared_plan,
            scorer=bundle._scorer,
            bootstrap_plan_root=bootstrap_root,
        )
        if shared_plan is None:
            shared_plan = result.bootstrap_plan
        results[condition] = result
    return results, pairing


def _chosen_row(result: Any, *, condition: str, fold: Any, seed: int) -> dict[str, Any]:
    epoch = int(result.checkpoint_selection.chosen_epoch)
    chosen = _selected_checkpoint_score(result)
    return {
        "condition": condition,
        "fold_id": fold.fold_id,
        "validation_year": int(fold.validation_year),
        "seed": int(seed),
        "point_score": float(chosen.point_log_mae),
        "selected_epoch": epoch,
        "bootstrap_replicates": np.asarray(chosen.bootstrap_replicates).tolist(),
        "bootstrap_provenance": {
            "bootstrap_plan_id": chosen.plan_id,
            "ordered_universe_hash": result.bootstrap_plan.universe_hash,
            "validation_fold": fold.fold_id,
            "condition": condition,
            "seed": int(seed),
            "replicate_count": int(result.bootstrap_plan.replicates),
        },
        "checkpoint_sha256": chosen.ledger_hash,
        "checkpoint_state": result.checkpoint_states[epoch],
    }


def _aggregate_fusion_condition(rows: list[dict[str, Any]], condition: str) -> tuple[float, np.ndarray, dict[str, Any]]:
    from Scientific_Protocol.bootstrap import aggregate_shortlist_bootstrap

    records = {}
    for row in rows:
        provenance = row["bootstrap_provenance"]
        records[(row["validation_year"], row["seed"])] = {
            "replicates": row["bootstrap_replicates"],
            **provenance,
        }
    aggregate = aggregate_shortlist_bootstrap(records)
    point = float(np.mean([row["point_score"] for row in rows]))
    paired_plan_identity = sha256_json([
        {
            "validation_year": row["validation_year"],
            "seed": row["seed"],
            "bootstrap_plan_id": row["bootstrap_provenance"]["bootstrap_plan_id"],
            "ordered_universe_hash": row["bootstrap_provenance"]["ordered_universe_hash"],
            "validation_fold": row["bootstrap_provenance"]["validation_fold"],
        }
        for row in sorted(rows, key=lambda value: (value["validation_year"], value["seed"]))
    ])
    provenance = {
        "bootstrap_plan_id": paired_plan_identity,
        "ordered_universe_hash": paired_plan_identity,
        "validation_fold": "fold_2016_2018_equal_year_equal_seed",
        "condition": condition,
        "seed": 42,
        "model_seeds": list(SHORTLIST_SEEDS),
        "replicate_count": int(aggregate["replicate_count"]),
    }
    return point, np.asarray(aggregate["replicates"]), provenance


def run_joint_fusion_study(
    *,
    protocol_run_id: str,
    protocol_root: Path,
    output_root: Path,
    graph_dir: Path,
    teacher_ledger: Path,
    node_universe_hash: str,
    device: str = "cpu",
    device_record: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run persistent paired HPO for concatenation Fusion.

    Args:
        protocol_run_id: The immutable Plan-1 run identifier.
        protocol_root: Root containing validated prerequisite selections.
        output_root: The same protocol root used for study outputs.
        graph_dir: Directory containing the scoped model data.
        teacher_ledger: Causal Random Forest predictions for distillation.
        node_universe_hash: Required provenance identifier for the node universe.
        device: Runtime device requested for the study.
        device_record: Optional existing device resolution to check.

    Returns:
        The persisted Fusion selection and study result information.

    Raises:
        ArtifactError: If provenance, device, candidates, or study state is invalid.
    """
    # 1. Resolve device, prerequisite selections, and development data.
    from Scientific_Protocol.teacher_ledger import validate_teacher_ledger
    from Tuning.search_spaces import suggest_fusion_parameters
    verified_device = resolve_execution_device("fusion", device)
    if device_record is not None and device_record.get("resolved_device") != verified_device.resolved_device:
        raise ArtifactError("Caller device record differs from fail-closed device resolution.")
    device_record = dict(device_record or verified_device.to_dict())

    if protocol_root.resolve() != output_root.resolve():
        raise ArtifactError(
            "Fusion output_root must be the same immutable Plan-1 protocol root."
        )
    store_protocol_artifact(
        protocol_root, teacher_ledger / "teacher_predictions.parquet"
    )
    selected_towers = {
        family: _load_selected_family(protocol_root, family)
        for family in ("tower_a", "tower_b", "tower_c")
    }
    selected_rf = _load_selected_family(protocol_root, "random_forest")
    selected_rf_hash = sha256_json(dict(selected_rf["selected_parameters"]))
    teacher_frame = validate_teacher_ledger(
        teacher_ledger, selected_rf_config_hash=selected_rf_hash
    )
    teacher_hash = sha256_file(teacher_ledger / "teacher_predictions.parquet")
    repository = ScopedRepository(graph_dir)
    if repository.node_universe.provenance_hash != str(node_universe_hash):
        raise ArtifactError("Fusion node-universe hash does not match repository provenance.")
    folds = [(fold, build_fold_artifacts(repository, fold)) for fold in DEVELOPMENT_FOLDS]
    features = {
        fold.fold_id: ScopedFeatureRepository(repository).build(bundle)
        for fold, bundle in folds
    }
    fusion_root = output_root / "studies" / "fusion"
    fusion_root.mkdir(parents=True, exist_ok=True)
    run = StudyRun("fusion", protocol_run_id)
    fold_hashes = {
        fold.fold_id: sha256_json(bundle.fold_manifest.to_dict())
        for fold, bundle in folds
    }
    data_hashes = {
        fold.fold_id: bundle.fold_manifest.data_hash for fold, bundle in folds
    }
    source_hashes = {
        fold_id: feature.feature_hash for fold_id, feature in features.items()
    }
    current_feature_bundle_hash = sha256_json(source_hashes)
    for family, selected in selected_towers.items():
        if selected["source_hashes"].get("feature_bundle") != current_feature_bundle_hash:
            raise ArtifactError(f"Selected {family} feature provenance is stale.")
        if dict(selected["data_hashes"]) != data_hashes or dict(selected["fold_hashes"]) != fold_hashes:
            raise ArtifactError(f"Selected {family} fold/data provenance is stale.")
    if dict(selected_rf["data_hashes"]) != data_hashes or dict(selected_rf["fold_hashes"]) != fold_hashes:
        raise ArtifactError("Selected RF fold/data provenance is stale.")
    completed = _completed_study_payload(
        fusion_root, selected_family="fusion_shared"
    )
    if completed is not None:
        selected_fusion = json.loads(
            (fusion_root / "selected_configuration.json").read_text(
                encoding="utf-8"
            )
        )
        if (
            selected_fusion["source_hashes"].get("feature_bundle")
            != current_feature_bundle_hash
            or selected_fusion["source_hashes"].get("teacher_ledger")
            != teacher_hash
            or selected_fusion["source_hashes"].get("execution_device")
            != sha256_json(device_record)
            or dict(selected_fusion["data_hashes"]) != data_hashes
            or dict(selected_fusion["fold_hashes"]) != fold_hashes
        ):
            raise ArtifactError("Completed Fusion study provenance is stale.")
        return completed
    study = create_or_resume_optuna_study(
        run,
        storage=f"sqlite:///{fusion_root / 'optuna.sqlite3'}",
        fold_hashes=fold_hashes,
        source_hashes={
            **source_hashes,
            "teacher_ledger": teacher_hash,
            "execution_device": sha256_json(device_record),
            "selected_towers": sha256_json({
                key: value["selected_artifact_sha256"]
                for key, value in selected_towers.items()
            }),
        },
        data_hashes=data_hashes,
    )
    epochs = checkpoint_epochs(
        run.contract.max_epochs, run.contract.checkpoint_interval
    )

    def make_adapter(fold, bundle, seed):
        feature_bundle = features[fold.fold_id]
        tower_bundle = _fusion_tower_bundle(
            protocol_root=protocol_root,
            fusion_root=fusion_root,
            selected_towers=selected_towers,
            fold=fold,
            bundle=bundle,
            features=feature_bundle,
            seed=seed,
        )
        return FusionAdapter(
            feature_bundle,
            device=device,
            tower_bundle=tower_bundle,
            teacher_frame=teacher_frame,
            selected_rf_config_hash=selected_rf_hash,
            teacher_ledger_hash=teacher_hash,
        )

    def objective(trial, seed):
        config = suggest_fusion_parameters(trial)
        condition_year_scores = {"rolling": {}, "rf_distill": {}}
        pairings = []
        for fold, bundle in folds:
            adapter = make_adapter(fold, bundle, seed)
            results, pairing = _score_paired_fusion(
                adapter=adapter,
                capability=bundle.adapter_capability(),
                bundle=bundle,
                config=config,
                seed=seed,
                epochs=epochs,
                bootstrap_root=output_root / "bootstrap_plans",
            )
            pairings.append({"fold_id": fold.fold_id, "pairing": pairing})
            for condition in ("rolling", "rf_distill"):
                row = _chosen_row(
                    results[condition], condition=condition, fold=fold, seed=seed
                )
                condition_year_scores[condition][fold.validation_year] = row["point_score"]
                _write_trial_fold_artifacts(
                    study_root=fusion_root,
                    trial_number=int(trial.number),
                    config={**config, "condition": condition},
                    fold=fold,
                    bundle=bundle,
                    features=features[fold.fold_id],
                    seed=seed,
                    result=results[condition],
                    condition=condition,
                    device_record=device_record,
                )
        from Scientific_Protocol.bootstrap import aggregate_equal_year
        means = {
            condition: aggregate_equal_year(scores)
            for condition, scores in condition_year_scores.items()
        }
        joint = float((means["rolling"] + means["rf_distill"]) / 2.0)
        trial.set_user_attr("rolling_equal_year_mean", means["rolling"])
        trial.set_user_attr("rf_distill_equal_year_mean", means["rf_distill"])
        trial.set_user_attr("broad_joint_score", joint)
        trial.set_user_attr("pairing_records", pairings)
        _write_broad_trial_manifest(
            study_root=fusion_root,
            trial=trial,
            config=config,
            seed=seed,
            fold_ids=[fold.fold_id for fold, _ in folds],
            objective_value=joint,
            extra={
                "rolling_equal_year_mean": means["rolling"],
                "rf_distill_equal_year_mean": means["rf_distill"],
                "broad_joint_score": joint,
                "pairing_records": pairings,
            },
            device_record=device_record,
        )
        return joint

    run_broad_trials(run, objective, study=study)
    broad_records, shortlist, shortlist_configs = reconstruct_fusion_shortlist(
        study
    )
    by_id = {f"trial_{trial.number}": trial for trial in study.trials}
    atomic_write_json(fusion_root / "broad_rankings.json", {
        "ranking_metric": "broad_joint_score",
        "records": [
            record.__dict__ | {"config_hash": record.config_hash}
            for record in broad_records
        ],
    })
    atomic_write_json(fusion_root / "shortlist.json", shortlist)

    rows_by_candidate: dict[str, list[dict[str, Any]]] = {}
    pairing_by_candidate: dict[str, list[dict[str, Any]]] = {}
    complexity_by_candidate: dict[str, dict[str, Any]] = {}
    for trial_id in shortlist["trial_ids"]:
        trial = by_id[trial_id]
        config = shortlist_configs[trial_id]
        rows_by_candidate[trial_id] = []
        pairing_by_candidate[trial_id] = []
        for seed in SHORTLIST_SEEDS:
            for fold, bundle in folds:
                resume_results = {
                    condition: _load_completed_trial_result(
                        _trial_fold_root(
                            fusion_root,
                            trial_number=int(trial.number),
                            fold_id=fold.fold_id,
                            seed=seed,
                            condition=f"shortlist_{condition}",
                        ),
                        bootstrap_plan_root=output_root / "bootstrap_plans",
                    )
                    for condition in ("rolling", "rf_distill")
                }
                if any(value is None for value in resume_results.values()):
                    if any(value is not None for value in resume_results.values()):
                        raise ArtifactError(
                            "Fusion shortlist resume found only one paired condition."
                        )
                    adapter = make_adapter(fold, bundle, seed)
                    results, pairing = _score_paired_fusion(
                        adapter=adapter,
                        capability=bundle.adapter_capability(),
                        bundle=bundle,
                        config=config,
                        seed=seed,
                        epochs=epochs,
                        bootstrap_root=output_root / "bootstrap_plans",
                    )
                    for condition in ("rolling", "rf_distill"):
                        _write_trial_fold_artifacts(
                            study_root=fusion_root,
                            trial_number=int(trial.number),
                            config={**config, "condition": condition},
                            fold=fold,
                            bundle=bundle,
                            features=features[fold.fold_id],
                            seed=seed,
                            result=results[condition],
                            condition=f"shortlist_{condition}",
                            device_record=device_record,
                        )
                else:
                    results = resume_results
                    pairing = {
                        condition: dict(
                            results[condition].checkpoint_diagnostics[
                                int(results[condition].checkpoint_selection.chosen_epoch)
                            ]["pairing"]
                        )
                        for condition in ("rolling", "rf_distill")
                    }
                pairing_by_candidate[trial_id].append({
                    "fold_id": fold.fold_id, "seed": int(seed), "pairing": pairing,
                })
                for condition in ("rolling", "rf_distill"):
                    row = _chosen_row(
                        results[condition],
                        condition=condition,
                        fold=fold,
                        seed=seed,
                    )
                    rows_by_candidate[trial_id].append(row)
                if trial_id not in complexity_by_candidate:
                    adapter = make_adapter(fold, bundle, seed)
                    model = adapter._new_model(config, "rolling")
                    named = dict(model.named_parameters())
                    complexity_by_candidate[trial_id] = shared_module_parameter_count(
                        named,
                        tower_prefixes=("tower_a", "tower_b", "tower_c"),
                    )

    candidates = []
    aggregates = {}
    for trial_id in shortlist["trial_ids"]:
        trial = by_id[trial_id]
        condition_values = {}
        for condition in ("rolling", "rf_distill"):
            condition_rows = [
                row for row in rows_by_candidate[trial_id]
                if row["condition"] == condition
            ]
            condition_values[condition] = _aggregate_fusion_condition(
                condition_rows, condition
            )
        aggregates[trial_id] = condition_values
        config = shortlist_configs[trial_id]
        candidates.append(FusionCandidate(
            candidate_id=trial_id,
            trial_number=int(trial.number),
            rolling_point=condition_values["rolling"][0],
            distill_point=condition_values["rf_distill"][0],
            rolling_replicates=condition_values["rolling"][1],
            distill_replicates=condition_values["rf_distill"][1],
            rolling_bootstrap_provenance=condition_values["rolling"][2],
            distill_bootstrap_provenance=condition_values["rf_distill"][2],
            shared_parameter_count=complexity_by_candidate[trial_id]["total"],
            tie_tuple=(
                int(config["head_1"]), int(config["head_2"]), int(trial.number),
            ),
            pairing=pairing_by_candidate[trial_id][0]["pairing"],
        ))
    # 3. Select the confirmed configuration and publish its fixed budgets.
    selection = select_fusion_candidate(candidates)
    selected_id = selection["selected_candidate_id"]
    selected_trial = by_id[selected_id]
    selected_config = normalize_fusion_parameters(selected_trial.params)
    selected_rows = rows_by_candidate[selected_id]
    decisions = {
        condition: [
            {
                "fold_id": row["fold_id"],
                "seed": row["seed"],
                "selected_epoch": row["selected_epoch"],
            }
            for row in selected_rows if row["condition"] == condition
        ]
        for condition in ("rolling", "rf_distill")
    }
    final_budgets = {
        condition: derive_final_epoch(
            [row["selected_epoch"] for row in decisions[condition]],
            interval=int(run.contract.checkpoint_interval),
            maximum_epoch=int(run.contract.max_epochs),
            require_nine=True,
        )
        for condition in ("rolling", "rf_distill")
    }
    selected_states = {
        f'{row["condition"]}_{row["fold_id"]}_seed_{row["seed"]}_epoch_{row["selected_epoch"]}': {
            key: value for key, value in row.items()
            if key not in {"bootstrap_replicates", "bootstrap_provenance"}
        }
        for row in selected_rows
    }
    artifact_path = fusion_root / "selected_artifacts" / "fusion_selected_checkpoint.pt"
    artifact_hash = _write_or_validate_selected_artifact(artifact_path, {
        "study_key": "fusion",
        "selected_trial_id": selected_id,
        "config": selected_config,
        "condition_checkpoint_states_by_provenance": selected_states,
    }, state_container="condition_checkpoint_states_by_provenance")
    paired_rows = []
    for seed in SHORTLIST_SEEDS:
        for fold, _ in folds:
            pair = {
                condition: next(
                    row for row in selected_rows
                    if row["condition"] == condition
                    and row["fold_id"] == fold.fold_id
                    and row["seed"] == seed
                )
                for condition in ("rolling", "rf_distill")
            }
            paired_rows.append({
                "fold_id": fold.fold_id,
                "validation_year": fold.validation_year,
                "seed": seed,
                "rolling_point": pair["rolling"]["point_score"],
                "rf_distill_point": pair["rf_distill"]["point_score"],
                "rolling_selected_epoch": pair["rolling"]["selected_epoch"],
                "rf_distill_selected_epoch": pair["rf_distill"]["selected_epoch"],
            })
    shortlist_result = {
        **shortlist,
        "selected_trial_id": selected_id,
        "reranking_rows": paired_rows,
        "selected_checkpoint_decisions": decisions,
        "fusion_selection": selection,
        "pairing_records": pairing_by_candidate[selected_id],
        "shared_parameter_complexity": complexity_by_candidate[selected_id],
    }
    selected_record = build_selected_configuration(
        model_family="fusion_shared",
        selected_parameters=selected_config,
        shortlist_result=shortlist_result,
        final_epoch_budget=final_budgets,
        seed_manifest={
            "broad_seed": 42,
            "shortlist_seeds": list(SHORTLIST_SEEDS),
            "selected_seed": None,
        },
        source_hashes={
            "feature_bundle": sha256_json(source_hashes),
            "teacher_ledger": teacher_hash,
            "execution_device": sha256_json(device_record),
            **{
                family: config["selected_artifact_sha256"]
                for family, config in selected_towers.items()
            },
        },
        data_hashes=data_hashes,
        fold_hashes=fold_hashes,
        selected_artifact_sha256=artifact_hash,
        git_commit_or_tree_hash=protocol_run_id,
        selected_artifact_path=store_protocol_artifact(protocol_root, artifact_path),
    )
    atomic_write_json(fusion_root / "shortlist_results.json", {
        "selection": selection,
        "condition_aggregates": {
            trial_id: {
                condition: {
                    "point": values[0],
                    "replicates": values[1].tolist(),
                    "provenance": values[2],
                }
                for condition, values in conditions.items()
            }
            for trial_id, conditions in aggregates.items()
        },
        "pairing_records": pairing_by_candidate,
        "complexity": complexity_by_candidate,
    })
    write_selected_configuration(
        fusion_root / "selected_configuration.json",
        selected_record,
        protocol_root=protocol_root,
    )
    payload = {
        "study_key": "fusion",
        "protocol_run_id": protocol_run_id,
        "broad_trials": run.contract.broad_trials,
        "paired_conditions": ["rolling", "rf_distill"],
        "teacher_ledger_sha256": teacher_hash,
        "selected_trial_id": selected_id,
        "condition_final_epoch_budgets": final_budgets,
        "completion_status": "selected_configuration_published",
        "production_eligible": True,
        "execution_device": dict(device_record),
    }
    atomic_write_json(fusion_root / "study_manifest.json", payload)
    atomic_write_json(fusion_root / "COMPLETED.json", {
        "completion_status": "completed",
        "study_manifest_sha256": sha256_file(fusion_root / "study_manifest.json"),
        "selected_configuration_sha256": sha256_file(
            fusion_root / "selected_configuration.json"
        ),
    })
    return payload
