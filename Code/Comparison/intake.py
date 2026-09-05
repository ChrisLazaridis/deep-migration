"""Fail-closed, read-only Plan-1/Plan-2 intake for production Plan 3."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

from Scientific_Protocol.artifacts import ArtifactError, sha256_file, sha256_json
from Scientific_Protocol.constants import LOCKED_SEARCH_SPACES, MODEL_INTERFACE_VERSION
from Scientific_Protocol.final_config import FinalSelectedConfiguration
from Scientific_Protocol.final_intake import ValidatedPlan1Inputs, validate_plan1_inputs
from Scientific_Protocol.final_paths import FINAL_ARTIFACT_VERSION, FinalRunLayout
from Scientific_Protocol.final_registry import validate_final_registry
from Scientific_Protocol.final_tower_bundle import load_final_tower_bundle
from Scientific_Protocol.fusion_initialization import load_initialization
from Scientific_Protocol.model_io import FINAL_FUSION_CHECKPOINT_SCHEMA
from Scientific_Protocol.plan3_dependencies import (
    build_plan3_code_dependency_manifest,
    build_plan3_environment_identity,
)
from Scientific_Protocol.selection import locked_search_space_for_family

from .contracts import (
    FINAL_SEEDS,
    MINAKAWA_FAMILIES,
    PARENT_FUSION_CONDITIONS,
    exact_roster_hash,
    require_exact_final_seeds,
)


PLAN3_INTAKE_SCHEMA = "scientific_plan3_intake_v1"
REQUIRED_SELECTED_FAMILIES = (*MINAKAWA_FAMILIES, "random_forest", "fusion_shared")


@dataclass(frozen=True)
class SelectedComparisonConfiguration:
    """A closed, immutable view of one Plan-1 comparison selection."""

    family: str
    parameters: Mapping[str, Any]
    parameters_hash: str
    record_hash: str
    artifact_path: str
    artifact_hash: str
    epoch_budget: int | None
    model_interface_version: str

    @classmethod
    def from_record(
        cls, family: str, record: Mapping[str, Any]
    ) -> "SelectedComparisonConfiguration":
        if family not in (*MINAKAWA_FAMILIES, "random_forest"):
            raise ArtifactError(f"Unsupported Plan-3 comparison family: {family}.")
        parameters = record.get("selected_parameters")
        if not isinstance(parameters, Mapping):
            raise ArtifactError(f"{family} lacks selected_parameters.")
        values = dict(parameters)
        expected = set(locked_search_space_for_family(family))
        if set(values) != expected:
            raise ArtifactError(
                f"{family} selected parameter fields differ from the locked contract; "
                f"missing={sorted(expected - set(values))}, "
                f"unexpected={sorted(set(values) - expected)}."
            )
        for name, specification in locked_search_space_for_family(family).items():
            value = values[name]
            if specification["kind"] == "categorical":
                if value not in specification["values"]:
                    raise ArtifactError(
                        f"{family}.{name}={value!r} is outside the locked values."
                    )
            else:
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ArtifactError(f"{family}.{name} must be numeric.")
                if not float(specification["low"]) <= float(value) <= float(
                    specification["high"]
                ):
                    raise ArtifactError(f"{family}.{name} is outside the locked range.")
        if family.startswith("minakawa_"):
            locked = {
                "feature_lag": 1,
                "mlp_depth": 3,
                "encoder_activation": "relu",
            }
            if any(values.get(name) != value for name, value in locked.items()):
                raise ArtifactError(f"{family} altered a fixed Minakawa method field.")
            budget = record.get("final_epoch_budget")
            if isinstance(budget, bool) or not isinstance(budget, int) or budget < 1:
                raise ArtifactError(f"{family} lacks a positive fixed final epoch budget.")
            epoch_budget: int | None = int(budget)
        else:
            from Tuning.tuners.rf import validate_config

            validate_config(values)
            if record.get("final_epoch_budget") is not None:
                raise ArtifactError("Random Forest must not carry a neural epoch budget.")
            epoch_budget = None
        artifact_path = str(record.get("selected_artifact_path", ""))
        artifact_hash = str(record.get("selected_artifact_sha256", ""))
        if (
            not artifact_path
            or Path(artifact_path).is_absolute()
            or ".." in Path(artifact_path).parts
            or len(artifact_hash) != 64
        ):
            raise ArtifactError(f"{family} has an unsafe selected artifact reference.")
        interface = str(record.get("model_interface_version", ""))
        if interface != MODEL_INTERFACE_VERSION:
            raise ArtifactError(f"{family} model-interface version mismatch.")
        if record.get("production_eligible") is not True or record.get("test_fixture") is True:
            raise ArtifactError(f"{family} is not a production selection.")
        return cls(
            family=family,
            parameters=MappingProxyType(values),
            parameters_hash=sha256_json(values),
            record_hash=sha256_json(dict(record)),
            artifact_path=artifact_path,
            artifact_hash=artifact_hash,
            epoch_budget=epoch_budget,
            model_interface_version=interface,
        )


@dataclass(frozen=True)
class ValidatedPlan3Inputs:
    """All production identities required before Plan-3 output allocation."""

    plan1: ValidatedPlan1Inputs
    plan2_layout: FinalRunLayout
    plan2_run_manifest: Mapping[str, Any]
    plan2_registry: Mapping[str, Any]
    plan2_registry_hash: str
    plan2_registry_marker_hash: str
    plan2_feature_contract: Mapping[str, Any]
    plan2_feature_contract_hash: str
    selected: Mapping[str, SelectedComparisonConfiguration]
    tower_selected: Mapping[str, FinalSelectedConfiguration]
    fusion_selected: FinalSelectedConfiguration
    plan3_source_tree_hash: str
    plan3_code_dependency_manifest: Mapping[str, Any]
    plan3_environment_identity: Mapping[str, Any]
    parent_entries: Mapping[str, Mapping[str, Any]]
    tower_bundles: Mapping[int, Mapping[str, Any]]
    initializations: Mapping[int, Mapping[str, Any]]

    def identity_payload(self) -> dict[str, Any]:
        identity = self.plan2_run_manifest["identity"]
        return {
            "schema_version": PLAN3_INTAKE_SCHEMA,
            "plan1_protocol_root": str(self.plan1.protocol_root),
            "plan1_selection_registry_hash": self.plan1.selection_registry_hash,
            "plan1_teacher_ledger_hash": self.plan1.teacher_ledger_hash,
            "plan1_source_tree_hash": self.plan1.plan1_source_tree_hash,
            "node_universe_hash": self.plan1.node_universe_hash,
            "plan2_final_run_id": self.plan2_layout.final_run_id,
            "plan2_final_registry_hash": self.plan2_registry_hash,
            "plan2_registry_marker_hash": self.plan2_registry_marker_hash,
            "plan2_source_tree_hash": identity["plan2_source_tree_hash"],
            "plan2_feature_contract_hash": self.plan2_feature_contract_hash,
            "plan3_source_tree_hash": self.plan3_source_tree_hash,
            "plan3_code_dependency_manifest": dict(
                self.plan3_code_dependency_manifest
            ),
            "plan3_environment_identity": dict(self.plan3_environment_identity),
            "graph_universe_mask_hashes": dict(identity["graph_universe_mask_hashes"]),
            "selected_configurations": {
                family: {
                    "parameters_hash": config.parameters_hash,
                    "record_hash": config.record_hash,
                    "artifact_hash": config.artifact_hash,
                    "epoch_budget": config.epoch_budget,
                }
                for family, config in sorted(self.selected.items())
            },
            "fusion_selected_configuration": {
                "parameters_hash": self.fusion_selected.selected_parameters_hash,
                "record_hash": self.fusion_selected.selected_record_hash,
                "budgets": dict(self.fusion_selected.final_epoch_budget),
            },
            "tower_selected_configuration_hashes": {
                family: configuration.selected_parameters_hash
                for family, configuration in sorted(self.tower_selected.items())
            },
            "final_seeds": list(FINAL_SEEDS),
            "roster_hash": exact_roster_hash(),
            "outer_test_accessed": False,
            "production_eligible": True,
            "test_fixture": False,
        }


def plan3_source_tree_hash() -> str:
    """Compatibility alias for the complete versioned executable-code hash."""
    return str(
        build_plan3_code_dependency_manifest()[
            "combined_plan3_executable_code_hash"
        ]
    )


def _load_json(path: Path, *, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise ArtifactError(f"Missing {label}: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactError(f"Malformed {label}: {exc}") from exc
    if not isinstance(value, dict):
        raise ArtifactError(f"{label} must be a JSON object.")
    return value


def _validate_plan2_manifest(
    layout: FinalRunLayout,
    registry: Mapping[str, Any],
    plan1: ValidatedPlan1Inputs,
) -> dict[str, Any]:
    manifest = _load_json(layout.run_manifest_path, label="Plan-2 final run manifest")
    if (
        manifest.get("schema_version") != FINAL_ARTIFACT_VERSION
        or manifest.get("artifact_version") != FINAL_ARTIFACT_VERSION
        or manifest.get("production_eligible") is not True
        or manifest.get("test_fixture") is True
        or manifest.get("test_accessed") is not False
        or manifest.get("validation_used") is not False
    ):
        raise ArtifactError("Plan-2 final run manifest is not a production final run.")
    identity = manifest.get("identity")
    if not isinstance(identity, Mapping):
        raise ArtifactError("Plan-2 final run identity is missing.")
    if identity.get("final_run_id") != layout.final_run_id:
        raise ArtifactError("Plan-2 final run ID mismatch.")
    require_exact_final_seeds(identity.get("final_seeds"), where="Plan-2 run manifest")
    if (
        identity.get("plan1_selection_registry_hash")
        != plan1.selection_registry_hash
        or registry.get("selection_registry_hash")
        != plan1.selection_registry_hash
        or identity.get("teacher_ledger_hash") != plan1.teacher_ledger_hash
        or registry.get("teacher_ledger_hash") != plan1.teacher_ledger_hash
    ):
        raise ArtifactError("Plan-1/Plan-2 registry lineage mismatch.")
    if registry.get("plan1_source_tree_hash") != plan1.plan1_source_tree_hash:
        raise ArtifactError("Plan-1/Plan-2 source-tree lineage mismatch.")
    hashes = identity.get("graph_universe_mask_hashes")
    required_hashes = {
        "node_order", "data", "training_mask", "reporting_mask",
        "inference_universe",
    }
    if not isinstance(hashes, Mapping) or set(hashes) != required_hashes:
        raise ArtifactError("Plan-2 graph/universe/mask identity is incomplete.")
    if any(not isinstance(value, str) or len(value) != 64 for value in hashes.values()):
        raise ArtifactError("Plan-2 graph/universe/mask hash is malformed.")
    return manifest


def _validate_parent_inventory(
    layout: FinalRunLayout,
    registry: Mapping[str, Any],
) -> tuple[
    dict[str, Mapping[str, Any]],
    dict[int, Mapping[str, Any]],
    dict[int, Mapping[str, Any]],
]:
    entries = registry.get("entries")
    if not isinstance(entries, list):
        raise ArtifactError("Plan-2 final registry entry inventory is malformed.")
    parents: dict[str, Mapping[str, Any]] = {}
    bundles: dict[int, Mapping[str, Any]] = {}
    initializations: dict[int, Mapping[str, Any]] = {}
    for seed in FINAL_SEEDS:
        seed_entries = [
            entry for entry in entries
            if entry.get("family") == "fusion"
            and entry.get("condition") in PARENT_FUSION_CONDITIONS
            and int(entry.get("seed", -1)) == seed
        ]
        if len(seed_entries) != 2:
            raise ArtifactError(f"Plan-2 lacks both principal Fusion parents for seed {seed}.")
        for entry in seed_entries:
            condition = str(entry["condition"])
            if (
                entry.get("comparison_included") is not True
                or entry.get("seed_invariant") is not False
                or entry.get("fusion_checkpoint_schema")
                != FINAL_FUSION_CHECKPOINT_SCHEMA
            ):
                raise ArtifactError(f"Invalid Plan-2 principal parent {condition}/{seed}.")
            parents[f"{condition}:{seed}"] = MappingProxyType(dict(entry))
        rolling = parents[f"rolling:{seed}"]
        distill = parents[f"rf_distill:{seed}"]
        for field in (
            "tower_bundle_hash", "initial_student_state_hash",
            "sampler_plan_hash", "randomness_plan_hash", "pairing_lineage_id",
        ):
            if not rolling.get(field) or rolling.get(field) != distill.get(field):
                raise ArtifactError(f"Plan-2 paired parents differ in {field} for seed {seed}.")
        bundle_path = layout.owned_weights_path(rolling["tower_bundle_manifest_path"])
        bundle = load_final_tower_bundle(
            bundle_path,
            weights_root=layout.weights_root,
            results_root=layout.results_root,
        )
        initialization = load_initialization(
            layout.owned_weights_path(rolling["initialization_manifest_path"]).parent
        )
        for field in (
            "tower_bundle_hash", "initial_student_state_hash",
            "sampler_plan_hash", "randomness_plan_hash", "pairing_lineage_id",
        ):
            source = bundle.get("bundle_hash") if field == "tower_bundle_hash" else initialization.get(field)
            if source != rolling.get(field):
                raise ArtifactError(
                    f"Plan-2 bundle/initialization differs in {field} for seed {seed}."
                )
        bundles[seed] = MappingProxyType(dict(bundle))
        initializations[seed] = MappingProxyType(dict(initialization))
    return parents, bundles, initializations


def validate_plan3_inputs(
    *,
    plan1_root: Path | str,
    plan2_weights_root: Path | str,
    plan2_results_root: Path | str,
    plan2_run_id: str,
    selection_registry_path: Path | str | None = None,
) -> ValidatedPlan3Inputs:
    """Validate genuine upstream production artifacts without creating output."""
    plan1 = validate_plan1_inputs(
        plan1_root, selection_registry_path=selection_registry_path
    )
    records = plan1.selection_registry.get("selected_configurations")
    if not isinstance(records, Mapping):
        raise ArtifactError("Plan-1 selected configuration inventory is malformed.")
    missing = sorted(set(REQUIRED_SELECTED_FAMILIES) - set(records))
    if missing:
        raise ArtifactError(f"Plan-1 registry lacks Plan-3 selections: {missing}")
    selected = {
        family: SelectedComparisonConfiguration.from_record(family, records[family])
        for family in (*MINAKAWA_FAMILIES, "random_forest")
    }
    fusion_selected = FinalSelectedConfiguration.from_record(
        "fusion_shared", records["fusion_shared"]
    )
    tower_selected = {
        family: FinalSelectedConfiguration.from_record(family, records[family])
        for family in ("tower_a", "tower_b", "tower_c")
    }
    if set(fusion_selected.final_epoch_budget) != set(PARENT_FUSION_CONDITIONS):
        raise ArtifactError("Plan-1 Fusion budgets are not the two principal conditions.")

    layout = FinalRunLayout.from_roots(
        weights_root=plan2_weights_root,
        results_root=plan2_results_root,
        final_run_id=plan2_run_id,
    )
    registry = validate_final_registry(layout, require_files=True)
    require_exact_final_seeds(
        registry.get("expected_seeds"), where="Plan-2 final registry"
    )
    manifest = _validate_plan2_manifest(layout, registry, plan1)
    feature_path = layout.results_root / "final_feature_bundle.json"
    feature_contract = _load_json(feature_path, label="Plan-2 final feature contract")
    identity = manifest["identity"]
    if (
        feature_contract.get("feature_hash")
        != identity.get("final_feature_preprocessor_hash")
        or feature_contract.get("cutoff_year") != 2018
        or feature_contract.get("production_eligible") is not True
        or feature_contract.get("test_fixture") is True
    ):
        raise ArtifactError("Plan-2 final feature contract differs from run identity.")
    parent_entries, bundles, initializations = _validate_parent_inventory(
        layout, registry
    )
    code_manifest = build_plan3_code_dependency_manifest()
    environment_identity = build_plan3_environment_identity()
    return ValidatedPlan3Inputs(
        plan1=plan1,
        plan2_layout=layout,
        plan2_run_manifest=MappingProxyType(dict(manifest)),
        plan2_registry=MappingProxyType(dict(registry)),
        plan2_registry_hash=sha256_file(layout.registry_path()),
        plan2_registry_marker_hash=sha256_file(layout.registry_completion_path()),
        plan2_feature_contract=MappingProxyType(dict(feature_contract)),
        plan2_feature_contract_hash=sha256_file(feature_path),
        selected=MappingProxyType(selected),
        tower_selected=MappingProxyType(tower_selected),
        fusion_selected=fusion_selected,
        plan3_source_tree_hash=str(
            code_manifest["combined_plan3_executable_code_hash"]
        ),
        plan3_code_dependency_manifest=MappingProxyType(code_manifest),
        plan3_environment_identity=MappingProxyType(environment_identity),
        parent_entries=MappingProxyType(parent_entries),
        tower_bundles=MappingProxyType(bundles),
        initializations=MappingProxyType(initializations),
    )
