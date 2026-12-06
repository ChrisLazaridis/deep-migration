"""Explicitly non-production Plan-2 fixture factory.

This module is for bounded tests only.  Every emitted record is tagged with a
fixture schema and cannot pass ``final_intake.validate_plan1_inputs``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from .artifacts import ArtifactError, atomic_write_json, sha256_file
from .final_tower_bundle import build_final_tower_bundle, write_final_tower_bundle
from .fusion_initialization import build_initialization_record, load_initialization, write_initialization
from .model_io import cpu_state_dict


FIXTURE_SCHEMA_VERSION = "scientific_final_test_fixture_v1"


def write_fixture_record(path: Path | str, payload: dict[str, Any]) -> Path:
    destination = Path(path)
    value = dict(payload)
    value.update({
        "fixture_schema_version": FIXTURE_SCHEMA_VERSION,
        "test_fixture": True,
        "production_eligible": False,
    })
    atomic_write_json(destination, value)
    atomic_write_json(destination.parent / "COMPLETED.json", {
        "fixture_schema_version": FIXTURE_SCHEMA_VERSION,
        "test_fixture": True,
        "production_eligible": False,
        "completion_status": "completed",
        "artifact_sha256": sha256_file(destination),
    })
    return destination


def run_bounded_final_smoke(root: Path | str) -> dict[str, Any]:
    """Run one tiny CPU seed through fixed tower and paired Fusion contracts.

    Args:
        root: Directory for synthetic model checkpoints and result artifacts.

    Returns:
        The fixture's checkpoint, initialization, and result metadata.
    """
    # 1. Train and bundle one seed's fixture towers.
    from Training.final_trainers.towers import train_final_tower_fixture_only
    from Training.final_trainers.fusion import train_paired_fusion_fixture_only

    root = Path(root)
    weights = root / "fixture_weights"
    results = root / "fixture_results"
    seed = 101
    x = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)
    y = torch.tensor([[0.5], [0.25]], dtype=torch.float32)

    def tower_factory(config, device):
        return torch.nn.Linear(2, 1).to(device)

    def tower_loss(model, batch):
        bx, by = batch
        return torch.nn.functional.mse_loss(model(bx), by)

    records = {}
    for family in ("tower_a", "tower_b", "tower_c"):
        checkpoint = weights / "towers" / str(seed) / family / "model.pt"
        manifest = results / "manifests" / "towers" / str(seed) / f"{family}.json"
        config = {"lr": 0.01, "weight_decay": 0.0, "fixture_schema_version": FIXTURE_SCHEMA_VERSION}
        result = train_final_tower_fixture_only(
            family=family, seed=seed, selected_config=config, final_epoch_budget=1,
            model_factory=tower_factory, batches=[(x, y)], loss_fn=tower_loss,
            checkpoint_path=checkpoint, manifest_path=manifest,
            provenance={"training_row_count": 2, "source_hashes": {"fixture": "fixture"}, "data_hashes": {"fixture": "fixture"}, "node_order_hash": "fixture", "preprocessor_hash": "fixture", "mask_hash": "fixture"},
            device="cpu",
        )
        records[family] = {
            "checkpoint_path": checkpoint.relative_to(weights).as_posix(),
            "checkpoint_sha256": result.checkpoint_sha256,
            "manifest_path": manifest.relative_to(results).as_posix(),
            "manifest_sha256": sha256_file(manifest),
            "model_interface_version": result.manifest["model_interface_version"],
            "seed": seed,
        }
    bundle = build_final_tower_bundle(
        seed=seed, tower_records=records,
        selected_config_hashes={family: "fixture" for family in records},
        node_order_hash="fixture", data_hash="fixture", preprocessor_hash="fixture",
        mask_hash="fixture", source_tree_hash="fixture",
    )
    bundle_root = weights / "towers" / str(seed)
    write_final_tower_bundle(bundle_root / "tower_bundle.json", bundle)
    # 2. Record the shared initialization and train the paired fixture models.
    model = torch.nn.Linear(2, 1)
    initial_record = build_initialization_record(
        seed=seed, state=cpu_state_dict(model), tower_bundle_hash=bundle.bundle_hash,
        sampler_plan={"epochs": {"rolling": [[0, 1]], "rf_distill": [[0, 1]]}},
        randomness_plan={"seed": seed, "augmentation": "fixture_none"},
        lineage_namespace="fixture_final",
    )
    init_root = weights / "fusion_initialization" / str(seed)
    write_initialization(init_root, initial_record)
    initialization = load_initialization(init_root)
    fusion_config = {
        "tower_a_lr": 0.001, "tower_b_lr": 0.001,
        "tower_c_lr": 0.001, "fusion_lr": 0.01,
        "weight_decay": 0.0, "burn_in_epochs": 0,
        "rolling_post_burn_in_epochs": 1, "rf_distill_post_burn_in_epochs": 1,
        "kd_coefficient": 0.1,
    }
    teacher = pd.DataFrame([{
        "target_year": 1996, "source_idx": 0, "destination_idx": 1,
        "pred_log": 0.2, "available_mask": True, "fit_cutoff_year": 1995,
    }])

    def fusion_factory(config, tower_bundle, device):
        return torch.nn.Linear(2, 1).to(device)

    def fusion_loss(model, batch, condition, teacher_frame):
        bx, by = batch
        target = by if condition == "rolling" else by + 0.1
        return torch.nn.functional.mse_loss(model(bx), target)

    rolling_kwargs = {
        "seed": seed, "selected_config": fusion_config, "initialization": initialization,
        "tower_bundle": bundle.to_dict(), "model_factory": fusion_factory,
        "batches": [(x, y)], "loss_fn": fusion_loss,
        "checkpoint_path": weights / "fusion" / "rolling" / str(seed) / "model.pt",
        "manifest_path": results / "manifests" / "fusion" / "rolling" / f"{seed}.json",
        "provenance": {"training_row_count": 2, "source_hashes": {"fixture": "fixture"}, "data_hashes": {"fixture": "fixture"}, "node_order_hash": "fixture", "preprocessor_hash": "fixture", "mask_hash": "fixture"},
        "device": "cpu",
    }
    distill_kwargs = {**rolling_kwargs,
        "checkpoint_path": weights / "fusion" / "rf_distill" / str(seed) / "model.pt",
        "manifest_path": results / "manifests" / "fusion" / "rf_distill" / f"{seed}.json",
        "teacher_provider": teacher,
    }
    rolling, distill = train_paired_fusion_fixture_only(
        rolling_kwargs=rolling_kwargs, distill_kwargs=distill_kwargs
    )
    fixture_marker = write_fixture_record(root / "fixture_manifest.json", {
        "smoke": "bounded_final_training",
        "seed": seed,
        "tower_bundle_hash": bundle.bundle_hash,
        "rolling_checkpoint_sha256": rolling.checkpoint_sha256,
        "rf_distill_checkpoint_sha256": distill.checkpoint_sha256,
    })
    return {
        "fixture_schema_version": FIXTURE_SCHEMA_VERSION,
        "test_fixture": True,
        "production_eligible": False,
        "fixture_manifest": str(fixture_marker),
        "tower_bundle_hash": bundle.bundle_hash,
        "rolling_epochs": rolling.epoch_count,
        "rf_distill_epochs": distill.epoch_count,
        "separate_checkpoints": rolling_kwargs["checkpoint_path"] != distill_kwargs["checkpoint_path"],
        "distinct_checkpoint_hashes": rolling.checkpoint_sha256 != distill.checkpoint_sha256,
        "production_completed_marker": (results / "registry" / "COMPLETED.json").exists(),
    }
