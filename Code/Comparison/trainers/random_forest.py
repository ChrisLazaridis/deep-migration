"""Concrete 1000-tree selected Random Forest final trainer."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from Scientific_Protocol.artifacts import (
    ArtifactError,
    atomic_write_json,
    sha256_file,
    sha256_json,
    utc_now,
)
from Scientific_Protocol.features import RF_FEATURE_COLUMNS
from Tuning.tuners.rf import build_estimator, validate_config

from Comparison.contracts import FINAL_SEEDS
from Comparison.features import ComparisonFeatureBundle
from Comparison.intake import SelectedComparisonConfiguration
from Comparison.io import atomic_joblib_dump


RF_MANIFEST_SCHEMA = "scientific_comparison_model_manifest_v1"
RF_CHECKPOINT_SCHEMA = "scientific_random_forest_final_checkpoint_v1"


def validate_random_forest_construction(
    selected: SelectedComparisonConfiguration,
    features: ComparisonFeatureBundle,
    *,
    n_jobs: int = 1,
) -> dict[str, Any]:
    if (
        selected.family != "random_forest"
        or selected.epoch_budget is not None
        or selected.parameters_hash != sha256_json(dict(selected.parameters))
    ):
        raise ArtifactError("Random Forest selected configuration identity mismatch.")
    values = dict(selected.parameters)
    validate_config(values)
    if int(n_jobs) < 1:
        raise ArtifactError("Random Forest n_jobs must be positive.")
    estimator = build_estimator(
        values, random_state=FINAL_SEEDS[0], n_jobs=int(n_jobs)
    )
    if int(estimator.n_estimators) != 1000:
        raise ArtifactError("Production Random Forest must use exactly 1,000 trees.")
    if len(features.rf_y) < 1 or not (
        np.isfinite(features.rf_x).all() and np.isfinite(features.rf_y).all()
    ):
        raise ArtifactError("Random Forest has no finite family-native rows.")
    return {
        "row_count": int(len(features.rf_y)),
        "feature_count": int(features.rf_x.shape[1]),
        "estimator_parameters": estimator.get_params(deep=False),
    }


def train_random_forest(
    *,
    seed: int,
    selected: SelectedComparisonConfiguration,
    features: ComparisonFeatureBundle,
    checkpoint_path: Path,
    log_path: Path,
    run_identity_hash: str,
    n_jobs: int = 1,
    test_fixture: bool = False,
) -> dict[str, Any]:
    """Fit one selected RF directly on all eligible log1p targets through 2018."""
    if int(seed) not in FINAL_SEEDS or selected.family != "random_forest":
        raise ArtifactError("Random Forest seed/configuration identity mismatch.")
    values = dict(selected.parameters)
    validate_config(values)
    estimator = build_estimator(values, random_state=int(seed), n_jobs=int(n_jobs))
    estimator.fit(features.rf_x, features.rf_y)
    checkpoint = {
        "schema_version": RF_CHECKPOINT_SCHEMA,
        "family": "random_forest",
        "condition": "final",
        "seed": int(seed),
        "selected_config_hash": selected.parameters_hash,
        "feature_hash": features.feature_hash,
        "feature_columns": list(RF_FEATURE_COLUMNS),
        "target": "log1p_flow",
        "estimator": estimator,
        "test_fixture": bool(test_fixture),
        "production_eligible": not bool(test_fixture),
        "evaluation_eligible": not bool(test_fixture),
        "outer_test_2019_2023_accessed": False,
    }
    atomic_joblib_dump(checkpoint_path, checkpoint)
    log = {
        "schema_version": "scientific_comparison_training_log_v1",
        "family": "random_forest",
        "condition": "final",
        "seed": int(seed),
        "training_year_range": [int(features.rf_years.min()), 2018],
        "training_sample_count": int(len(features.rf_y)),
        "selected_parameters": values,
        "random_state": int(seed),
        "n_jobs": int(n_jobs),
        "validation_used": False,
        "test_accessed": False,
        "run_identity_hash": run_identity_hash,
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "completion_status": "completed",
        "test_fixture": bool(test_fixture),
        "production_eligible": not bool(test_fixture),
        "evaluation_eligible": not bool(test_fixture),
        "outer_test_2019_2023_accessed": False,
    }
    atomic_write_json(log_path, log)
    return {
        "schema_version": RF_MANIFEST_SCHEMA,
        "family": "random_forest",
        "condition": "final",
        "seed": int(seed),
        "seed_invariant": False,
        "n_runs": 1,
        "selected_config_hash": selected.parameters_hash,
        "selected_record_hash": selected.record_hash,
        "selected_artifact_hash": selected.artifact_hash,
        "final_epoch_budget": None,
        "feature_hash": features.feature_hash,
        "feature_columns": list(RF_FEATURE_COLUMNS),
        "selected_parameters": values,
        "training_log_sha256": sha256_file(log_path),
        "training_year_range": [int(features.rf_years.min()), 2018],
        "training_sample_count": int(len(features.rf_y)),
        "model_interface_version": selected.model_interface_version,
        "validation_used": False,
        "test_accessed": False,
        "comparison_included": True,
        "ablation_included": False,
        "production_eligible": not bool(test_fixture),
        "evaluation_eligible": not bool(test_fixture),
        "test_fixture": bool(test_fixture),
        "outer_test_2019_2023_accessed": False,
        "run_identity_hash": run_identity_hash,
        "created_at_utc": utc_now(),
        "completion_status": "completed",
    }
