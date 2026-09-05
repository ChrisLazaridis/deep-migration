"""Concrete deterministic canonical GM-Large final trainer."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

from Models.ablation_models import CABALLERO_REINA_GM_AVAILABLE_LARGE
from Scientific_Protocol.artifacts import (
    ArtifactError,
    atomic_write_json,
    sha256_file,
    sha256_json,
    utc_now,
)

from Comparison.features import ComparisonFeatureBundle, GM_BASE_COLUMNS
from Comparison.io import atomic_joblib_dump


GM_CHECKPOINT_SCHEMA = "scientific_gm_large_final_checkpoint_v1"
GM_MANIFEST_SCHEMA = "scientific_comparison_model_manifest_v1"


def _design(panel: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    missing = sorted(set(GM_BASE_COLUMNS) - set(panel))
    if missing:
        raise ArtifactError(f"GM-Large panel lacks canonical columns: {missing}")
    design = panel[list(GM_BASE_COLUMNS)].copy()
    design["period"] = panel["period"].astype(str)
    design = pd.get_dummies(design, columns=["period"], dtype=float)
    return design, list(design.columns)


def validate_gm_large_construction(
    features: ComparisonFeatureBundle,
) -> dict[str, Any]:
    design, columns = _design(features.gm_panel)
    target = features.gm_panel["True_Log"].to_numpy(dtype=float)
    values = design.to_numpy(dtype=float)
    if len(target) < 1 or not (
        np.isfinite(values).all() and np.isfinite(target).all()
    ):
        raise ArtifactError("GM-Large design or targets are non-finite/empty.")
    return {
        "row_count": int(len(target)),
        "design_columns": columns,
        "design_column_hash": sha256_json(columns),
        "feature_count": int(values.shape[1]),
    }


def train_gm_large(
    *,
    features: ComparisonFeatureBundle,
    checkpoint_path: Path,
    log_path: Path,
    run_identity_hash: str,
    test_fixture: bool = False,
) -> dict[str, Any]:
    """Fit the canonical fixed GM-Large exactly once; never fabricate seed replicas."""
    spec = CABALLERO_REINA_GM_AVAILABLE_LARGE
    if (
        not spec.include_contiguity
        or not spec.include_common_language
        or not spec.include_unemployment
        or not spec.include_lagged_flow
        or not spec.include_migrant_stock
        or not spec.include_period_fixed_effects
        or spec.feature_lag != 1
    ):
        raise ArtifactError("Canonical CABALLERO_REINA_GM_AVAILABLE_LARGE changed.")
    design, design_columns = _design(features.gm_panel)
    target = features.gm_panel["True_Log"].to_numpy(dtype=float)
    estimator = LinearRegression()
    estimator.fit(design.to_numpy(dtype=float), target)
    spec_payload = dict(spec.__dict__)
    checkpoint = {
        "schema_version": GM_CHECKPOINT_SCHEMA,
        "family": "gm_large",
        "condition": "comparison",
        "seed": None,
        "seed_invariant": True,
        "canonical_spec": spec_payload,
        "canonical_spec_hash": sha256_json(spec_payload),
        "feature_hash": features.feature_hash,
        "base_feature_columns": list(GM_BASE_COLUMNS),
        "design_columns": design_columns,
        "estimator": estimator,
        "test_fixture": bool(test_fixture),
        "production_eligible": not bool(test_fixture),
        "evaluation_eligible": not bool(test_fixture),
        "outer_test_2019_2023_accessed": False,
    }
    atomic_joblib_dump(checkpoint_path, checkpoint)
    log = {
        "schema_version": "scientific_comparison_training_log_v1",
        "family": "gm_large",
        "condition": "comparison",
        "seed": None,
        "seed_invariant": True,
        "n_runs": 1,
        "training_year_range": [
            int(features.gm_panel["Year"].min()),
            int(features.gm_panel["Year"].max()),
        ],
        "training_sample_count": int(len(features.gm_panel)),
        "design_columns": design_columns,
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
        "schema_version": GM_MANIFEST_SCHEMA,
        "family": "gm_large",
        "condition": "comparison",
        "seed": None,
        "seed_invariant": True,
        "n_runs": 1,
        "selected_config_hash": sha256_json(spec_payload),
        "selected_record_hash": sha256_json(
            {"canonical_repository_constant": "CABALLERO_REINA_GM_AVAILABLE_LARGE"}
        ),
        "selected_artifact_hash": sha256_json(
            {"module": "Models.ablation_models", "constant": spec_payload}
        ),
        "final_epoch_budget": None,
        "feature_hash": features.feature_hash,
        "canonical_spec": spec_payload,
        "canonical_spec_hash": sha256_json(spec_payload),
        "base_feature_columns": list(GM_BASE_COLUMNS),
        "design_columns": design_columns,
        "training_log_sha256": sha256_file(log_path),
        "training_year_range": log["training_year_range"],
        "training_sample_count": int(len(features.gm_panel)),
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
