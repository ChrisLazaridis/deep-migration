"""HISTORICAL V1 REFERENCE / NON-CANONICAL.

Retained frozen-backtest source CLI.  Canonical evaluation uses
``Evaluation.run_rolling``; this module remains only for historical parity.
"""
from __future__ import annotations

import argparse
import gc
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from Scientific_Protocol.artifacts import (
    ArtifactError,
    atomic_write_json,
    sha256_array,
    sha256_file,
    sha256_json,
    utc_now,
)
from Scientific_Protocol.constants import BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED
from Scientific_Protocol.final_features import build_final_feature_bundle
from Scientific_Protocol.final_scope import build_final_scope
from Temporal_Evaluation import GraphArtifacts
from Training.run_final_training import resolve_final_device

from Comparison.contracts import (
    METRIC_DEFINITION_VERSION,
    OUTER_TEST_YEARS,
)
from Comparison.intake import ValidatedPlan3Inputs, validate_plan3_inputs
from Comparison.paths import ComparisonRunLayout
from Comparison.registry import validate_final_comparison_registry

from .contracts import (
    EVALUATION_PROTOCOL_VERSION,
    EVALUATION_RUN_SCHEMA,
    TEST_OPEN_AUTHORIZATION_SCHEMA,
    AdapterCapability,
    ModelDescriptor,
    audit_adapter_surface,
)
from .deterministic_baselines import build_baseline_spec
from .evaluation_roster import (
    build_evaluation_roster,
    validate_evaluation_roster,
    write_or_validate_evaluation_roster,
)
from .runtime_compatibility import environment_compatibility_identity
from .finalize_results import finalize_evaluation
from .numerical_divergence import write_once_json
from .frozen_adapters import (
    FrozenAdapterFactory,
    load_minakawa_preprocessors,
)
from .frozen_features import FrozenFeatureProvider
from .paths import EvaluationRunLayout
from .provenance import (
    build_evaluation_code_identity,
    historical_evaluation_change_inventory,
    load_historical_evaluation_manifest,
    validate_model_production_lineage,
)
from .registry import validate_evaluation_registry
from .sequential_engine import run_frozen_model


@dataclass(frozen=True)
class PreparedEvaluation:
    intake: ValidatedPlan3Inputs
    comparison_layout: ComparisonRunLayout
    comparison_registry: Mapping[str, Any]
    descriptors: Mapping[str, ModelDescriptor]
    capability: AdapterCapability
    historical_scope: Any
    historical_features: Any
    provider: FrozenFeatureProvider
    factory: FrozenAdapterFactory
    device_record: Any
    input_identity: Mapping[str, Any]
    baseline_spec: Mapping[str, Any]
    evaluation_roster: Mapping[str, Any]


def _write_or_validate_outer_test_identity(
    *,
    layout: EvaluationRunLayout,
    artifacts: GraphArtifacts,
    evaluation_identity_hash: str,
    authorization_id: str,
    target_years: Sequence[int] = OUTER_TEST_YEARS,
) -> str:
    years = tuple(int(year) for year in target_years)
    indices = [artifacts.year_index(year) for year in years]
    outer = np.asarray(indices, dtype=np.int64)
    identity = {
        "outer_test_years": list(years),
        "node_labels": list(artifacts.node_labels.astype(str)),
        "raw_targets": sha256_array(artifacts.raw_targets[outer]),
        "observed_mask": sha256_array(artifacts.observed_mask[outer]),
        "training_edge_mask": sha256_array(artifacts.training_edge_mask),
        "inference_edge_mask": sha256_array(artifacts.inference_edge_mask),
        "expected_bilateral_reporting_mask": sha256_array(
            artifacts.expected_bilateral_reporting_mask
        ),
        "world_totals": sha256_array(artifacts.world_totals[outer]),
        "world_available_mask": sha256_array(
            artifacts.world_available_mask[outer]
        ),
        "comparable_mass_truth": sha256_array(
            artifacts.comparable_mass_truth[outer]
        ),
        "comparable_mass_truth_available_mask": sha256_array(
            artifacts.comparable_mass_truth_available_mask[outer]
        ),
        "comparable_mass_truth_source": sha256_array(
            artifacts.comparable_mass_truth_source[outer].astype("U64")
        ),
        "comparable_mass_prediction_mask_type": sha256_array(
            artifacts.comparable_mass_prediction_mask_type[outer].astype("U64")
        ),
        "comparable_mass_expected_corridor_count": sha256_array(
            artifacts.comparable_mass_expected_corridor_count[outer]
        ),
        "comparable_mass_observed_expected_corridor_count": sha256_array(
            artifacts.comparable_mass_observed_expected_corridor_count[outer]
        ),
        "comparable_mass_missing_expected_corridor_count": sha256_array(
            artifacts.comparable_mass_missing_expected_corridor_count[outer]
        ),
    }
    outer_hash = sha256_json(identity)
    payload = {
        "schema_version": "scientific_outer_test_identity_v1",
        "evaluation_identity_hash": evaluation_identity_hash,
        "test_open_authorization_id": authorization_id,
        "identity": identity,
        "outer_test_identity_hash": outer_hash,
    }
    if layout.outer_test_identity.exists():
        try:
            existing = json.loads(
                layout.outer_test_identity.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError) as exc:
            raise ArtifactError(f"Malformed outer-test identity: {exc}") from exc
        if existing != payload:
            raise ArtifactError(
                "Outer-test truth/mask identity changed during evaluation resume."
            )
    else:
        atomic_write_json(layout.outer_test_identity, payload)
    return outer_hash


def _descriptor_inventory(
    registry: Mapping[str, Any],
    *,
    baseline_spec: Mapping[str, Any] | None = None,
    learned_registry_sha256: str | None = None,
) -> dict[str, ModelDescriptor]:
    spec = build_baseline_spec() if baseline_spec is None else dict(baseline_spec)
    roster = build_evaluation_roster(
        learned_registry=registry,
        learned_registry_sha256=(
            sha256_json(dict(registry))
            if learned_registry_sha256 is None
            else learned_registry_sha256
        ),
        baseline_spec=spec,
    )
    validate_evaluation_roster(roster, baseline_spec=spec)
    descriptors = {
        entry["model_identity"]: ModelDescriptor.from_registry_entry(entry)
        for entry in roster["entries"]
    }
    if len(descriptors) != len(roster["entries"]):
        raise ArtifactError("Frozen evaluation roster has duplicate model identities.")
    return descriptors


def prepare_evaluation(
    *,
    intake: ValidatedPlan3Inputs,
    comparison_layout: ComparisonRunLayout,
    graph_dir: Path | str,
    requested_device: str,
) -> PreparedEvaluation:
    """Validate/load frozen models without opening outer truth or scoring masks."""
    registry = validate_final_comparison_registry(
        comparison_layout,
        expected_plan2_registry_hash=intake.plan2_registry_hash,
        require_files=True,
    )
    frozen_plan3_manifest = registry.get("intake_identity", {}).get(
        "plan3_code_dependency_manifest"
    )
    if not isinstance(frozen_plan3_manifest, Mapping):
        raise ArtifactError(
            "Comparison registry lacks frozen Plan-3 code dependency identity."
        )
    current_plan3_manifest = intake.plan3_code_dependency_manifest
    training_code_components = validate_model_production_lineage(
        current_manifest=current_plan3_manifest,
        frozen_manifest=frozen_plan3_manifest,
    )
    evaluation_code_identity = build_evaluation_code_identity(
        current_plan3_manifest
    )
    baseline_spec = build_baseline_spec()
    evaluation_roster = build_evaluation_roster(
        learned_registry=registry,
        learned_registry_sha256=sha256_file(comparison_layout.final_registry),
        baseline_spec=baseline_spec,
    )
    validate_evaluation_roster(evaluation_roster, baseline_spec=baseline_spec)
    descriptors = {
        entry["model_identity"]: ModelDescriptor.from_registry_entry(entry)
        for entry in evaluation_roster["entries"]
    }
    scope = build_final_scope(graph_dir)
    expected = intake.plan2_run_manifest["identity"]["graph_universe_mask_hashes"]
    actual = {
        "node_order": scope.node_order_hash,
        "data": scope.data_hash,
        "training_mask": scope.training_mask_hash,
        "reporting_mask": scope.reporting_mask_hash,
        "inference_universe": scope.inference_universe_hash,
    }
    if actual != expected:
        raise ArtifactError("Evaluation historical graph boundary differs from Plan 2.")
    historical_features = build_final_feature_bundle(scope, str(Path(graph_dir).resolve()))
    if historical_features.feature_hash != intake.plan2_feature_contract["feature_hash"]:
        raise ArtifactError("Evaluation Plan-2 feature reconstruction differs.")
    device = resolve_final_device(requested_device)
    calendar = tuple(range(int(scope.years[0]), OUTER_TEST_YEARS[-1] + 1))
    capability = AdapterCapability(
        calendar=calendar,
        node_labels=tuple(scope.node_labels),
        prediction_mask=scope.inference_mask.copy(),
        graph_structure_mask=scope.training_edge_mask.copy(),
    )
    feature_record = registry["comparison_feature_manifest"]
    minakawa_preprocessors = load_minakawa_preprocessors(
        comparison_layout.owned_result(feature_record["path"]),
        expected_sha256=feature_record["sha256"],
        expected_feature_hash=feature_record["feature_hash"],
    )
    provider = FrozenFeatureProvider.build(
        calendar=calendar,
        node_labels=scope.node_labels,
        fusion_preprocessors=historical_features.preprocessors,
        minakawa_preprocessors=minakawa_preprocessors,
    )
    factory = FrozenAdapterFactory(
        intake=intake,
        comparison_layout=comparison_layout,
        capability=capability,
        historical_features=historical_features,
        provider=provider,
        device=device.resolved_device,
    )
    # Construct and audit every concrete checkpoint before test authorization.
    for descriptor in descriptors.values():
        adapter = factory.create(descriptor)
        audit_adapter_surface(adapter)
        del adapter
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    input_identity = {
        "plan1_selection_registry_hash": intake.plan1.selection_registry_hash,
        "plan1_teacher_ledger_hash": intake.plan1.teacher_ledger_hash,
        "plan2_final_registry_path": str(intake.plan2_layout.registry_path()),
        "plan2_final_registry_hash": intake.plan2_registry_hash,
        "plan2_registry_marker_hash": intake.plan2_registry_marker_hash,
        "comparison_registry_path": str(comparison_layout.final_registry),
        "comparison_registry_hash": sha256_file(comparison_layout.final_registry),
        "comparison_registry_marker_hash": sha256_file(
            comparison_layout.final_completion
        ),
        "comparison_feature_manifest_hash": feature_record["sha256"],
        "frozen_exogenous_feature_hash": provider.feature_state_hash,
        "graph_universe_mask_hashes": actual,
        # Historical combined hash remains recorded, but is not used as a
        # training-lineage gate because it includes evaluation-only code.
        "plan3_source_tree_hash": frozen_plan3_manifest.get(
            "combined_plan3_executable_code_hash"
        ),
        "frozen_upstream_plan3_code_dependency_manifest": dict(
            frozen_plan3_manifest
        ),
        "upstream_model_production_code_components": training_code_components,
        "plan3_code_dependency_manifest": dict(
            evaluation_code_identity["evaluation_code_dependency_manifest"]
        ),
        "evaluation_code_dependency_manifest": dict(
            evaluation_code_identity["evaluation_code_dependency_manifest"]
        ),
        "evaluation_code_hash": evaluation_code_identity["evaluation_code_hash"],
        "metric_code_hash": evaluation_code_identity["metric_code_hash"],
        "plan3_environment_compatibility": environment_compatibility_identity(
            intake.plan3_environment_identity
        ),
        "inference_state_code_hash": evaluation_code_identity[
            "inference_state_code_hash"
        ],
        "metric_finalization_code_hash": evaluation_code_identity[
            "metric_finalization_code_hash"
        ],
        "artifact_registry_code_hash": evaluation_code_identity[
            "artifact_registry_code_hash"
        ],
        "divergence_policy_version": evaluation_code_identity[
            "divergence_policy"
        ]["version"],
        "divergence_policy_hash": evaluation_code_identity[
            "divergence_policy_hash"
        ],
        "metric_definition_version": METRIC_DEFINITION_VERSION,
        "surge_threshold": 0.35,
        "outer_test_years": list(OUTER_TEST_YEARS),
        "deterministic_baseline_specification_hash": baseline_spec[
            "specification_hash"
        ],
        "evaluation_roster_hash": evaluation_roster["roster_hash"],
        "evaluation_roster_learned_registry_hash": evaluation_roster[
            "learned_registry_sha256"
        ],
        "model_inventory_hash": sha256_json(
            [
                {
                    "model_identity": descriptor.model_identity,
                    "artifact_kind": descriptor.artifact_kind,
                    "artifact_sha256": descriptor.artifact_sha256,
                    "selected_config_hash": descriptor.selected_config_hash,
                }
                for descriptor in sorted(
                    descriptors.values(), key=lambda value: value.model_identity
                )
            ]
        ),
    }
    return PreparedEvaluation(
        intake=intake,
        comparison_layout=comparison_layout,
        comparison_registry=registry,
        descriptors=descriptors,
        capability=capability,
        historical_scope=scope,
        historical_features=historical_features,
        provider=provider,
        factory=factory,
        device_record=device,
        input_identity=input_identity,
        baseline_spec=baseline_spec,
        evaluation_roster=evaluation_roster,
    )


def validate_only(
    *,
    prepared: PreparedEvaluation,
    evaluation_run_id: str,
    include_secondary_ensembles: bool,
    bootstrap_replicates: int,
) -> dict[str, Any]:
    if int(bootstrap_replicates) != BOOTSTRAP_REPLICATES:
        raise ArtifactError("Production bootstrap replicate count is locked at 500.")
    return {
        "schema_version": "scientific_frozen_evaluation_validation_v1",
        "evaluation_run_id": evaluation_run_id,
        "input_identity": dict(prepared.input_identity),
        "frozen_model_count": len(prepared.descriptors),
        "deterministic_baseline_count": prepared.evaluation_roster[
            "deterministic_baseline_count"
        ],
        "device_policy": prepared.device_record.to_dict(),
        "device_compatibility": prepared.device_record.compatibility_identity(),
        "outer_test_years_declared_but_not_opened": list(OUTER_TEST_YEARS),
        "secondary_ensembles_requested": bool(include_secondary_ensembles),
        "bootstrap_replicates": int(bootstrap_replicates),
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_grouping": "corridor_cluster",
        "sample_sd_convention": "ddof_1",
        "adapter_capability_fields": list(
            prepared.capability.__dataclass_fields__
        ),
        "no_fit_adapter_audit": True,
        "outer_test_accessed": False,
        "outer_test_outcomes_accessed": False,
        "outer_test_scoring_masks_accessed": False,
        "outer_test_exogenous_features_loaded": True,
        "production_eligible": True,
        "test_fixture": False,
        "output_created": False,
    }


def _write_or_validate_run_identity(
    *,
    layout: EvaluationRunLayout,
    prepared: PreparedEvaluation,
    include_secondary_ensembles: bool,
    bootstrap_replicates: int,
) -> tuple[dict[str, Any], str, str]:
    if int(bootstrap_replicates) != BOOTSTRAP_REPLICATES:
        raise ArtifactError("Production bootstrap replicate count is locked at 500.")
    identity = {
        "evaluation_run_id": layout.evaluation_run_id,
        "input_identity": dict(prepared.input_identity),
        "device_compatibility": prepared.device_record.compatibility_identity(),
        "secondary_ensembles_requested": bool(include_secondary_ensembles),
        "bootstrap_replicates": int(bootstrap_replicates),
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_grouping": "corridor_cluster",
        "sample_sd_convention": "ddof_1",
        "resume_boundary": "completed_model_seed_year_only",
    }
    identity_hash = sha256_json(identity)
    evaluation_code_manifest = prepared.input_identity[
        "evaluation_code_dependency_manifest"
    ]
    historical_run_root = (
        layout.results_root.parent / "oecd_temporal_migration_evaluation_v1"
    )
    historical_manifest_path = historical_run_root / "EVALUATION_RUN_MANIFEST.json"
    historical_record: dict[str, Any]
    changed_files: list[dict[str, Any]] = []
    if historical_manifest_path.is_file():
        historical_code_manifest, historical_manifest_hash = (
            load_historical_evaluation_manifest(historical_manifest_path)
        )
        historical_payload = json.loads(
            historical_manifest_path.read_text(encoding="utf-8")
        )
        historical_input = historical_payload.get("identity", {}).get(
            "input_identity", {}
        )
        historical_record = {
            "present": True,
            "run_id": historical_payload.get("evaluation_run_id"),
            "run_manifest_path": str(historical_manifest_path),
            "run_manifest_sha256": historical_manifest_hash,
            "evaluation_identity_hash": historical_payload.get(
                "evaluation_identity_hash"
            ),
            "combined_plan3_executable_code_hash": historical_input.get(
                "plan3_code_dependency_manifest", {}
            ).get("combined_plan3_executable_code_hash"),
        }
        evaluation_paths = {
            str(record["path"])
            for record in evaluation_code_manifest.get("files", ())
            if isinstance(record, Mapping) and "path" in record
        }
        historical_evaluation_manifest = {
            **historical_code_manifest,
            "files": [
                record
                for record in historical_code_manifest.get("files", ())
                if isinstance(record, Mapping)
                and str(record.get("path")) in evaluation_paths
            ],
        }
        changed_files = historical_evaluation_change_inventory(
            historical_evaluation_manifest,
            evaluation_code_manifest,
        )
    else:
        historical_record = {
            "present": False,
            "run_id": "oecd_temporal_migration_evaluation_v1",
            "run_manifest_path": str(historical_manifest_path),
            "run_manifest_sha256": None,
            "evaluation_identity_hash": None,
            "combined_plan3_executable_code_hash": None,
        }
    evaluation_manifest_hash = sha256_json(evaluation_code_manifest)
    repair_authorization = {
        "schema_version": "scientific_evaluation_repair_authorization_v1",
        "post_test_incident_repair": True,
        "repair_scope": "evaluation_layer_numerical_divergence_terminal_handling",
        "historical_evaluation_attempt": historical_record,
        "historical_model_production_component_hashes": prepared.input_identity[
            "upstream_model_production_code_components"
        ],
        "historical_frozen_plan3_combined_hash": prepared.input_identity[
            "plan3_source_tree_hash"
        ],
        "current_evaluation_code_manifest_hash": evaluation_manifest_hash,
        "current_evaluation_code_hash": prepared.input_identity[
            "evaluation_code_hash"
        ],
        "changed_file_allowlist": [record["path"] for record in changed_files],
        "changed_files": changed_files,
        "divergence_policy_version": prepared.input_identity[
            "divergence_policy_version"
        ],
        "divergence_policy_hash": prepared.input_identity[
            "divergence_policy_hash"
        ],
        "frozen_roster_hash": prepared.evaluation_roster["roster_hash"],
        "production_eligible": True,
        "test_fixture": False,
    }
    manifest = {
        "schema_version": EVALUATION_RUN_SCHEMA,
        "protocol_version": EVALUATION_PROTOCOL_VERSION,
        "evaluation_run_id": layout.evaluation_run_id,
        "identity": identity,
        "device_metadata": prepared.device_record.to_dict(),
        "environment_metadata": dict(prepared.intake.plan3_environment_identity),
        "evaluation_identity_hash": identity_hash,
        "evaluation_code_hash": prepared.input_identity["evaluation_code_hash"],
        "evaluation_code_dependency_manifest_path": (
            "EVALUATION_CODE_DEPENDENCY_MANIFEST.json"
        ),
        "repair_authorization_path": "EVALUATION_REPAIR_AUTHORIZATION.json",
        "historical_evaluation_attempt": historical_record,
        "frozen_roster_before_test": [
            descriptor.model_identity
            for descriptor in sorted(
                prepared.descriptors.values(),
                key=lambda value: value.model_identity,
            )
        ],
        "evaluation_roster_hash": prepared.evaluation_roster["roster_hash"],
        "deterministic_baseline_specification_hash": prepared.baseline_spec[
            "specification_hash"
        ],
        "training_api_available": False,
        "checkpoint_selection_api_available": False,
        "production_eligible": True,
        "test_fixture": False,
        "created_at_utc": utc_now(),
    }
    if layout.run_manifest.exists():
        try:
            existing = json.loads(layout.run_manifest.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ArtifactError(f"Malformed evaluation run manifest: {exc}") from exc
        if (
            existing.get("identity") != identity
            or existing.get("evaluation_identity_hash") != identity_hash
        ):
            raise ArtifactError("Evaluation resume identity differs.")
        manifest = existing
    else:
        atomic_write_json(layout.run_manifest, manifest)
    write_once_json(
        layout.evaluation_code_dependency_manifest,
        evaluation_code_manifest,
        label="evaluation code dependency manifest",
    )
    write_once_json(
        layout.repair_authorization,
        repair_authorization,
        label="evaluation repair authorization",
    )
    authorization_id = sha256_json(
        {
            "evaluation_identity_hash": identity_hash,
            "comparison_registry_hash": prepared.input_identity[
                "comparison_registry_hash"
            ],
            "outer_test_years": list(OUTER_TEST_YEARS),
        }
    )
    authorization = {
        "schema_version": TEST_OPEN_AUTHORIZATION_SCHEMA,
        "authorization_id": authorization_id,
        "evaluation_identity_hash": identity_hash,
        "all_model_registries_validated": True,
        "all_frozen_adapters_loaded_and_audited": True,
        "evaluation_roster_hash": prepared.evaluation_roster["roster_hash"],
        "outer_test_years": list(OUTER_TEST_YEARS),
        "authorized_at_utc": utc_now(),
    }
    if layout.test_open_authorization.exists():
        try:
            existing = json.loads(
                layout.test_open_authorization.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError) as exc:
            raise ArtifactError(f"Malformed test authorization: {exc}") from exc
        for field in (
            "authorization_id",
            "evaluation_identity_hash",
            "all_model_registries_validated",
            "all_frozen_adapters_loaded_and_audited",
            "evaluation_roster_hash",
            "outer_test_years",
        ):
            if existing.get(field) != authorization.get(field):
                raise ArtifactError("Existing test-open authorization differs.")
    else:
        atomic_write_json(layout.test_open_authorization, authorization)
    return manifest, identity_hash, authorization_id


def run_production(
    *,
    prepared: PreparedEvaluation,
    layout: EvaluationRunLayout,
    graph_dir: Path | str,
    include_secondary_ensembles: bool,
    bootstrap_replicates: int,
) -> dict[str, Any]:
    if int(bootstrap_replicates) != BOOTSTRAP_REPLICATES:
        raise ArtifactError("Production bootstrap replicate count is locked at 500.")
    if layout.results_root.name != layout.evaluation_run_id:
        raise ArtifactError(
            "Production evaluation results_root must be a run-specific directory "
            "named exactly evaluation_run_id."
        )
    if layout.final_registry.exists() or layout.final_completion.exists():
        if (
            not layout.run_manifest.is_file()
            or not layout.test_open_authorization.is_file()
        ):
            raise ArtifactError(
                "Completed evaluation lacks its frozen run/authorization identity."
            )
        _, expected_identity_hash, _ = _write_or_validate_run_identity(
            layout=layout,
            prepared=prepared,
            include_secondary_ensembles=include_secondary_ensembles,
            bootstrap_replicates=bootstrap_replicates,
        )
        completed = validate_evaluation_registry(
            layout, production=True, require_files=True
        )
        if (
            completed.get("evaluation_identity_hash")
            != expected_identity_hash
            or completed.get("input_identity") != dict(prepared.input_identity)
        ):
            raise ArtifactError(
                "Completed evaluation registry differs from current frozen inputs."
            )
        return completed
    # prepare_evaluation has already validated every upstream byte and loaded
    # every model without touching the outer outcomes. Output starts only now.
    layout.results_root.mkdir(parents=True, exist_ok=True)
    write_or_validate_evaluation_roster(
        roster_path=layout.evaluation_roster,
        baseline_spec_path=layout.deterministic_baseline_spec,
        roster=prepared.evaluation_roster,
        baseline_spec=prepared.baseline_spec,
    )
    run_manifest, identity_hash, authorization_id = _write_or_validate_run_identity(
        layout=layout,
        prepared=prepared,
        include_secondary_ensembles=include_secondary_ensembles,
        bootstrap_replicates=bootstrap_replicates,
    )
    # This is the sole production opening of 2019-2023 outcomes/masks/World data.
    artifacts = GraphArtifacts.load(graph_dir)
    if tuple(year for year in artifacts.years if year in OUTER_TEST_YEARS) != OUTER_TEST_YEARS:
        raise ArtifactError(
            "Approved graph artifact lacks the exact 2019-2023 test calendar."
        )

    scope = prepared.historical_scope
    historical_count = len(scope.years)

    historical_raw = artifacts.raw_targets[:historical_count]

    if (
        tuple(artifacts.years[:historical_count]) != tuple(scope.years)
        or not np.array_equal(
            historical_raw,
            np.asarray(scope.raw_targets, dtype=historical_raw.dtype),
            equal_nan=True,
        )
        or sha256_array(artifacts.inference_edge_mask)
        != scope.inference_universe_hash
        or sha256_array(artifacts.expected_bilateral_reporting_mask)
        != scope.reporting_mask_hash
        or tuple(artifacts.node_labels.astype(str)) != tuple(scope.node_labels)
    ):
        raise ArtifactError(
            "Outer-test artifact disagrees with frozen historical identity."
        )

    # GraphArtifacts loads the legacy root training_edge_mask.npy.
    # Plan-2/Plan-3 instead freeze the creator-owned causal cutoff-2018
    # training mask. Evaluation and per-corridor eligibility must use
    # that exact frozen causal mask.
    artifacts = replace(
        artifacts,
        training_edge_mask=np.array(
            scope.training_edge_mask,
            dtype=bool,
            copy=True,
        ),
    )
    outer_test_identity_hash = _write_or_validate_outer_test_identity(
        layout=layout,
        artifacts=artifacts,
        evaluation_identity_hash=identity_hash,
        authorization_id=authorization_id,
    )
    model_units = []
    for descriptor in sorted(
        prepared.descriptors.values(), key=lambda value: value.model_identity
    ):
        adapter = prepared.factory.create(descriptor)
        model_units.append(
            run_frozen_model(
                artifacts=artifacts,
                adapter=adapter,
                descriptor=descriptor,
                target_years=OUTER_TEST_YEARS,
                layout=layout,
                evaluation_identity_hash=identity_hash,
                outer_test_identity_hash=outer_test_identity_hash,
                test_open_authorization_id=authorization_id,
                inference_code_hash=prepared.input_identity[
                    "inference_state_code_hash"
                ],
                evaluation_roster_hash=prepared.evaluation_roster["roster_hash"],
                evaluation_code_hash=prepared.input_identity["evaluation_code_hash"],
                repair_authorization_hash=sha256_file(
                    layout.repair_authorization
                ),
            )
        )
        del adapter
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    atomic_write_json(
        layout.model_unit_index,
        {
            "schema_version": "scientific_evaluation_model_unit_index_v1",
            "evaluation_identity_hash": identity_hash,
            "model_units": model_units,
            "completion_status": "completed",
            "evaluation_outcome_status": (
                "completed_with_numerical_divergence"
                if any(
                    unit.get("trajectory_status") == "numerical_divergence"
                    for unit in model_units
                )
                else "completed_finite"
            ),
            "all_trajectories_terminal": True,
        },
    )
    return finalize_evaluation(
        layout=layout,
        descriptors=prepared.descriptors,
        input_identity=prepared.input_identity,
        evaluation_identity_hash=identity_hash,
        test_open_authorization_id=authorization_id,
        include_secondary_ensembles=include_secondary_ensembles,
        bootstrap_replicates=bootstrap_replicates,
        production=True,
        runtime_environment_metadata=run_manifest["environment_metadata"],
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="HISTORICAL V1 REFERENCE / NON-CANONICAL frozen Plan-3 sequential evaluation"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("validate", "run"):
        command = subparsers.add_parser(name)
        command.add_argument("--plan1-root", type=Path, required=True)
        command.add_argument("--plan1-selection-registry", type=Path)
        command.add_argument("--plan2-weights-root", type=Path, required=True)
        command.add_argument("--plan2-results-root", type=Path, required=True)
        command.add_argument("--plan2-run-id", required=True)
        command.add_argument("--comparison-weights-root", type=Path, required=True)
        command.add_argument("--comparison-results-root", type=Path, required=True)
        command.add_argument("--comparison-run-id", required=True)
        command.add_argument("--evaluation-results-root", type=Path, required=True)
        command.add_argument("--evaluation-run-id", required=True)
        command.add_argument("--graph-dir", type=Path, required=True)
        command.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
        command.add_argument("--with-secondary-ensembles", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    intake = validate_plan3_inputs(
        plan1_root=arguments.plan1_root,
        selection_registry_path=arguments.plan1_selection_registry,
        plan2_weights_root=arguments.plan2_weights_root,
        plan2_results_root=arguments.plan2_results_root,
        plan2_run_id=arguments.plan2_run_id,
    )
    comparison_layout = ComparisonRunLayout.from_roots(
        weights_root=arguments.comparison_weights_root,
        results_root=arguments.comparison_results_root,
        comparison_run_id=arguments.comparison_run_id,
    )
    evaluation_layout = EvaluationRunLayout.from_root(
        results_root=arguments.evaluation_results_root,
        evaluation_run_id=arguments.evaluation_run_id,
    )
    prepared = prepare_evaluation(
        intake=intake,
        comparison_layout=comparison_layout,
        graph_dir=arguments.graph_dir,
        requested_device=arguments.device,
    )
    result = (
        validate_only(
            prepared=prepared,
            evaluation_run_id=arguments.evaluation_run_id,
            include_secondary_ensembles=arguments.with_secondary_ensembles,
            bootstrap_replicates=BOOTSTRAP_REPLICATES,
        )
        if arguments.command == "validate"
        else run_production(
            prepared=prepared,
            layout=evaluation_layout,
            graph_dir=arguments.graph_dir,
            include_secondary_ensembles=arguments.with_secondary_ensembles,
            bootstrap_replicates=BOOTSTRAP_REPLICATES,
        )
    )
    print(json.dumps(result, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
