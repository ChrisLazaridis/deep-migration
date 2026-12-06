"""Bounded real-data, real-model, explicitly non-production Plan-2 smoke."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import torch

from Scientific_Protocol.artifacts import (
    ArtifactError,
    atomic_write_json,
    sha256_file,
    sha256_json,
)
from Scientific_Protocol.constants import MODEL_INTERFACE_VERSION
from Scientific_Protocol.final_config import FinalSelectedConfiguration
from Scientific_Protocol.final_paths import FinalRunLayout
from Scientific_Protocol.final_registry import build_bounded_fixture_registry
from Scientific_Protocol.final_scope import build_final_scope
from Scientific_Protocol.final_tower_bundle import (
    build_final_tower_bundle,
    write_final_tower_bundle,
)
from Scientific_Protocol.fusion_initialization import (
    load_initialization,
    write_initialization,
)
from Scientific_Protocol.model_io import (
    completion_path_for_manifest,
    load_model,
    strict_load_final_fusion_state,
    validate_model_manifest,
)
from Training.final_trainers.fusion import build_fusion_model
from Training.repository_backend import (
    RepositoryBackendTestContract,
    RepositoryFinalTrainingBackend,
)




def _parameters() -> dict[str, dict]:
    """Return the bounded smoke configurations for all final model families."""
    return {
        "tower_a": {
            "hidden_dim": 64, "output_dim": 16, "gat_heads": 4, "layers": 2,
            "dropout": 0.1, "residual_alpha": 0.15, "projector_dim": 128,
            "lr": 3e-4, "weight_decay": 1e-7, "augmentation_noise": 0.05,
            "edge_dropout": 0.05, "vicreg_similarity": 10.0,
            "vicreg_variance": 10.0, "vicreg_covariance": 1.0,
        },
        "tower_b": {
            "economic_hidden_dim": 4, "conflict_hidden_dim": 4,
            "social_hidden_dim": 4, "sequence_length": 3, "dropout": 0.0,
            "lr": 5e-5, "weight_decay": 1e-8, "batch_size": 2048,
        },
        "tower_c": {
            "hidden_dim": 16, "sequence_length": 5, "dropout": 0.1,
            "lr": 3e-4, "weight_decay": 1e-8, "batch_size": 2048,
            "shock_weight": 1.0, "reconstruction_weight": 0.05,
            "variance_weight": 0.5, "covariance_weight": 0.5,
        },
        "fusion_shared": {
            "head_geometry": "64x32", "head_dropout": 0.1,
            "tower_a_lr": 1e-5, "tower_b_lr": 1e-5,
            "tower_c_lr": 1e-5, "fusion_lr": 3e-4,
            "weight_decay": 1e-7, "cagrad_alpha": 0.2,
            "auxiliary_absolute_log_coefficient": 0.03,
            "burn_in_epochs": 25, "kd_coefficient": 0.1,
        },
        "random_forest": {
            "n_estimators": 1000, "criterion": "squared_error",
            "bootstrap": True, "max_depth": 8, "min_samples_leaf": 1,
            "min_samples_split": 2, "max_features": 0.25,
            "max_samples": 0.6,
        },
    }


def _selected() -> dict[str, FinalSelectedConfiguration]:
    output = {}
    for family, parameters in _parameters().items():
        budget = (
            {"rolling": 1, "rf_distill": 1}
            if family == "fusion_shared"
            else None if family == "random_forest" else 1
        )
        record = {
            "selected_parameters": parameters,
            "final_epoch_budget": budget,
            "selected_artifact_path": f"fixture_selection/{family}.json",
            "selected_artifact_sha256": "a" * 64,
            "final_budget_derivation": {"fixture_budget": budget},
            "source_hashes": {"fixture": "b" * 64},
            "data_hashes": {"fixture": "c" * 64},
            "fold_hash": "d" * 64,
            "model_interface_version": MODEL_INTERFACE_VERSION,
            # Parsing is identical to production; emitted smoke artifacts are
            # separately and unconditionally non-production.
            "production_eligible": True,
        }
        output[family] = FinalSelectedConfiguration.from_record(family, record)
    return output


def _entry(
    *,
    family: str,
    condition: str | None,
    seed: int,
    checkpoint: Path,
    manifest: Path,
) -> dict:
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    return {
        "family": family, "condition": condition, "seed": seed,
        "checkpoint_path": str(checkpoint),
        "manifest_path": str(manifest),
        "checkpoint_sha256": sha256_file(checkpoint),
        "manifest_sha256": sha256_file(manifest),
        "selected_config_hash": payload["selected_config_hash"],
        "selected_record_hash": payload["selected_record_hash"],
        "model_interface_version": payload["model_interface_version"],
        "tower_bundle_hash": payload.get("tower_bundle_hash"),
        "initial_student_state_hash": payload.get("initial_student_state_hash"),
        "sampler_plan_hash": payload.get("sampler_plan_hash"),
        "randomness_plan_hash": payload.get("randomness_plan_hash"),
        "pairing_lineage_id": payload.get("pairing_lineage_id"),
        "pairing_validation_status": payload.get("pairing_validation_status"),
        "teacher_ledger_hash": payload.get("teacher_ledger_hash"),
        "validation_used": payload["validation_used"],
        "test_accessed": payload["test_accessed"],
        "comparison_included": payload.get("comparison_included", True),
        "seed_invariant": False,
    }


def run_smoke(
    *,
    graph_dir: Path | str,
    output_root: Path | str,
    device: str = "cuda:0",
) -> dict:
    if device != "cuda:0":
        raise ArtifactError("GPU smoke must use logical cuda:0.")
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise ArtifactError("GPU smoke requires an available logical cuda:0.")
    root = Path(output_root).expanduser().resolve()
    if root.exists() and any(root.iterdir()):
        raise ArtifactError("GPU smoke output root must be new or empty.")
    layout = FinalRunLayout.from_roots(
        weights_root=root / "weights", results_root=root / "results",
        final_run_id="bounded_real_gpu_smoke",
    )
    selected = _selected()
    plan1 = SimpleNamespace(
        teacher_root=root / "fixture_teacher",
        teacher_ledger_hash="fixture_teacher",
    )
    backend = RepositoryFinalTrainingBackend(
        graph_dir=graph_dir, layout=layout, plan1=plan1, selected=selected,
        test_contract=RepositoryBackendTestContract(
            tower_epochs=1, burn_in_epochs=1,
            post_burn_in_epochs=1, max_fusion_rows=512,
        ),
    )
    scope = build_final_scope(graph_dir)
    features = backend.feature_bundle(scope)
    seed = 101
    tower_records = {}
    entries = []
    for family in ("tower_a", "tower_b", "tower_c"):
        checkpoint = layout.tower_checkpoint(seed, family)
        manifest = layout.tower_manifest(seed, family)
        backend.train_tower(
            family=family, seed=seed, selected_config=selected[family],
            epoch_budget=selected[family].budget_for(), scope=scope,
            checkpoint_path=checkpoint, manifest_path=manifest, device=device,
        )
        entry = _entry(
            family=family, condition=None, seed=seed,
            checkpoint=checkpoint, manifest=manifest,
        )
        entries.append(entry)
        tower_records[family] = {
            "checkpoint_path": checkpoint.relative_to(
                layout.weights_root
            ).as_posix(),
            "checkpoint_sha256": entry["checkpoint_sha256"],
            "manifest_path": manifest.relative_to(
                layout.results_root
            ).as_posix(),
            "manifest_sha256": entry["manifest_sha256"],
            "model_interface_version": MODEL_INTERFACE_VERSION,
            "seed": seed,
        }
    bundle = build_final_tower_bundle(
        seed=seed, tower_records=tower_records,
        selected_config_hashes={
            family: selected[family].selected_parameters_hash
            for family in ("tower_a", "tower_b", "tower_c")
        },
        node_order_hash=scope.node_order_hash, data_hash=scope.data_hash,
        preprocessor_hash=features.feature_hash,
        mask_hash=scope.training_mask_hash, source_tree_hash="fixture_smoke",
    )
    bundle_payload = write_final_tower_bundle(
        layout.tower_bundle_manifest(seed), bundle,
    )
    initialization = backend.build_initialization(
        seed=seed, selected_config=selected["fusion_shared"],
        tower_bundle=bundle_payload, scope=scope,
        initialization_root=layout.initialization_root / str(seed),
        device=device,
    )
    write_initialization(layout.initialization_root / str(seed), initialization)
    initialization = load_initialization(layout.initialization_root / str(seed))
    rolling_checkpoint = layout.fusion_checkpoint(seed, "rolling")
    rolling_manifest = layout.fusion_manifest(seed, "rolling")
    backend.train_rolling(
        seed=seed, selected_config=selected["fusion_shared"],
        initialization=initialization, tower_bundle=bundle_payload, scope=scope,
        checkpoint_path=rolling_checkpoint, manifest_path=rolling_manifest,
        device=device,
    )
    validate_model_manifest(
        rolling_checkpoint, rolling_manifest,
        completion_path_for_manifest(rolling_manifest),
    )
    reconstructed = build_fusion_model(
        selected=selected["fusion_shared"], features=features,
        tower_bundle=backend._materialized_by_seed[seed],
        condition="rolling", device=device,
    )
    strict_load_final_fusion_state(
        reconstructed, load_model(rolling_checkpoint, map_location=device),
        initialization=initialization,
        tower_bundle=backend._materialized_by_seed[seed],
        condition="rolling", seed=seed,
        shared_config_hash=selected["fusion_shared"].selected_parameters_hash,
    )
    entries.append(_entry(
        family="fusion", condition="rolling", seed=seed,
        checkpoint=rolling_checkpoint, manifest=rolling_manifest,
    ))
    rows = backend._rows(seed)
    teacher = pd.DataFrame({
        "target_year": rows["target_year"],
        "source_idx": rows["source_idx"],
        "destination_idx": rows["destination_idx"],
        "pred_log": rows["true_log"] + 0.05,
    })
    teacher["generated_mask"] = True
    teacher["fitted_mask"] = True
    teacher["available_mask"] = True
    teacher["fit_cutoff_year"] = teacher["target_year"] - 1
    teacher["train_start_year"] = 1995
    teacher["train_row_count"] = len(teacher)
    teacher["selected_rf_config_hash"] = selected[
        "random_forest"
    ].selected_parameters_hash
    teacher["rf_random_state"] = 42
    teacher_hash = sha256_json(
        teacher.sort_index(axis=1).to_dict(orient="list")
    )
    backend._teacher = (teacher, teacher_hash)
    backend.plan1.teacher_ledger_hash = teacher_hash
    distill_checkpoint = layout.fusion_checkpoint(seed, "rf_distill")
    distill_manifest = layout.fusion_manifest(seed, "rf_distill")
    backend.train_rf_distill(
        seed=seed, selected_config=selected["fusion_shared"],
        initialization=initialization, tower_bundle=bundle_payload, scope=scope,
        teacher_root=backend.plan1.teacher_root,
        checkpoint_path=distill_checkpoint, manifest_path=distill_manifest,
        device=device,
    )
    entries.append(_entry(
        family="fusion", condition="rf_distill", seed=seed,
        checkpoint=distill_checkpoint, manifest=distill_manifest,
    ))
    registry = build_bounded_fixture_registry(
        seed=seed, entries=entries, tower_bundle_hash=bundle.bundle_hash,
    )
    registry_path = root / "fixture_final_registry.json"
    atomic_write_json(registry_path, registry)
    report = {
        "schema_version": "scientific_final_real_gpu_smoke_v1",
        "production_eligible": False,
        "test_fixture": True,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "logical_device": "cuda:0",
        "seed": seed,
        "tower_epochs": {"tower_a": 1, "tower_b": 1, "tower_c": 1},
        "fusion_epochs": {
            "burn_in": 1, "rolling_post_burn_in": 1,
            "rf_distill_post_burn_in": 1,
        },
        "feature_hash": features.feature_hash,
        "fusion_row_count": len(rows["true_log"]),
        "tower_bundle_hash": bundle.bundle_hash,
        "sampler_plan_hash": initialization["sampler_plan_hash"],
        "randomness_plan_hash": initialization["randomness_plan_hash"],
        "rolling_checkpoint_sha256": sha256_file(rolling_checkpoint),
        "rf_distill_checkpoint_sha256": sha256_file(distill_checkpoint),
        "explicit_checkpoint_reconstruction": True,
        "compact_training_logs_validated": True,
        "fixture_registry_path": registry_path.name,
        "fixture_registry_sha256": sha256_file(registry_path),
        "production_registry_completion_marker": False,
        "validation_used": False,
        "test_accessed": False,
    }
    atomic_write_json(root / "SMOKE_REPORT.json", report)
    if (layout.registry_root / "COMPLETED.json").exists():
        raise ArtifactError("Bounded smoke created a forbidden production completion marker.")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph-dir", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)
    print(json.dumps(run_smoke(
        graph_dir=args.graph_dir, output_root=args.output_root,
        device=args.device,
    ), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
