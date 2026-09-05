"""Stage-local evaluation provenance kept separate from model-production lineage."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from Scientific_Protocol.artifacts import ArtifactError, sha256_file, sha256_json
from Scientific_Protocol.plan3_dependencies import plan3_component_hash

from .numerical_divergence import (
    FLOAT64_EXPM1_LOG_LIMIT,
    NUMERICAL_DIVERGENCE_POLICY_VERSION,
)


MODEL_PRODUCING_COMPONENTS = (
    "plan1_hpo",
    "plan1_rf_teacher",
    "plan1_fusion_hpo",
    "plan1_finalization",
    "plan2_final_training",
    "comparison_training",
    "knockout_training",
)

EVALUATION_COMPONENTS = (
    "frozen_inference_and_state",
    "metrics_and_comparable_mass",
    "aggregation_statistics_and_reporting",
    "artifact_and_registry_infrastructure",
)


def validate_model_production_lineage(
    *,
    current_manifest: Mapping[str, Any],
    frozen_manifest: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    """Compare only recorded model-producing components; never rewrite upstream bytes."""
    result: dict[str, dict[str, Any]] = {}
    for component in MODEL_PRODUCING_COMPONENTS:
        frozen_hash = plan3_component_hash(frozen_manifest, component)
        current_hash = plan3_component_hash(current_manifest, component)
        if current_hash != frozen_hash:
            raise ArtifactError(
                f"Current model-producing {component} code differs from frozen identity."
            )
        result[component] = {
            "frozen_sha256": frozen_hash,
            "current_sha256": current_hash,
            "unchanged": True,
        }
    return result


def build_evaluation_code_dependency_manifest(
    current_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Freeze complete current evaluation closures, including shared runtime files."""
    components = {
        component: {
            "files": list(current_manifest["components"][component]["files"]),
            "sha256": plan3_component_hash(current_manifest, component),
        }
        for component in EVALUATION_COMPONENTS
    }
    records_by_path = {
        record["path"]: record for record in current_manifest.get("files", ())
    }
    paths = sorted(
        {
            path
            for value in components.values()
            for path in value["files"]
        }
    )
    records = []
    for path in paths:
        record = records_by_path.get(path)
        if not isinstance(record, Mapping) or not isinstance(record.get("sha256"), str):
            raise ArtifactError(
                f"Evaluation dependency manifest lacks file record: {path}."
            )
        records.append(
            {
                "path": path,
                "sha256": record["sha256"],
                "components": sorted(
                    component
                    for component, value in components.items()
                    if path in value["files"]
                ),
                "discovery": record.get("discovery"),
            }
        )
    payload = {
        "schema_version": "scientific_evaluation_code_dependency_manifest_v1",
        "source_plan3_manifest_schema": current_manifest.get("schema_version"),
        "inventory_policy": "current_plan3_evaluation_component_closures",
        "components": components,
        "files": records,
        "evaluation_component_names": list(EVALUATION_COMPONENTS),
    }
    return {
        **payload,
        "combined_evaluation_code_hash": sha256_json(
            [{"path": record["path"], "sha256": record["sha256"]} for record in records]
        ),
    }


def build_evaluation_code_identity(
    current_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    manifest = build_evaluation_code_dependency_manifest(current_manifest)
    divergence_policy = {
        "version": NUMERICAL_DIVERGENCE_POLICY_VERSION,
        "float_dtype": "float64",
        "expm1_log_limit": FLOAT64_EXPM1_LOG_LIMIT,
        "expm1_log_limit_hex": FLOAT64_EXPM1_LOG_LIMIT.hex(),
        "reason_codes": [
            "NONFINITE_PREDICTED_LOG",
            "REAL_SCALE_FLOAT64_OVERFLOW",
            "NONFINITE_RECONSTRUCTED_FLOW",
            "NONFINITE_AUXILIARY_PREDICTION_OUTPUT",
        ],
    }
    return {
        "schema_version": "scientific_evaluation_code_identity_v1",
        "evaluation_code_dependency_manifest": manifest,
        "evaluation_code_hash": manifest["combined_evaluation_code_hash"],
        "inference_state_code_hash": plan3_component_hash(
            manifest, "frozen_inference_and_state"
        ),
        "metric_code_hash": plan3_component_hash(
            manifest, "metrics_and_comparable_mass"
        ),
        "metric_finalization_code_hash": sha256_json(
            {
                name: plan3_component_hash(manifest, name)
                for name in (
                    "metrics_and_comparable_mass",
                    "aggregation_statistics_and_reporting",
                )
            }
        ),
        "artifact_registry_code_hash": plan3_component_hash(
            manifest, "artifact_and_registry_infrastructure"
        ),
        "divergence_policy": divergence_policy,
        "divergence_policy_hash": sha256_json(divergence_policy),
    }


def historical_evaluation_change_inventory(
    historical_manifest: Mapping[str, Any],
    current_manifest: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Return source-byte changes between failed and repaired evaluation identities."""
    old_records = {
        str(record["path"]): str(record["sha256"])
        for record in historical_manifest.get("files", ())
        if isinstance(record, Mapping) and "path" in record and "sha256" in record
    }
    current_records = {
        str(record["path"]): str(record["sha256"])
        for record in current_manifest.get("files", ())
        if isinstance(record, Mapping) and "path" in record and "sha256" in record
    }
    return [
        {
            "path": path,
            "historical_sha256": old_records.get(path),
            "current_sha256": current_records.get(path),
        }
        for path in sorted(set(old_records) | set(current_records))
        if old_records.get(path) != current_records.get(path)
    ]


def load_historical_evaluation_manifest(path: Path) -> tuple[dict[str, Any], str]:
    if not path.is_file():
        raise ArtifactError(f"Historical evaluation run manifest is missing: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactError(f"Historical evaluation run manifest is malformed: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise ArtifactError("Historical evaluation run manifest must be an object.")
    input_identity = payload.get("identity", {}).get("input_identity", {})
    dependency_manifest = input_identity.get("plan3_code_dependency_manifest")
    if not isinstance(dependency_manifest, Mapping):
        raise ArtifactError("Historical evaluation manifest lacks its code dependency identity.")
    return dict(dependency_manifest), sha256_file(path)
