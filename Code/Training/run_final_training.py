"""HISTORICAL V1 REFERENCE / NON-CANONICAL.

Retained Plan-2 final-training source CLI.  Canonical execution uses the
provider-owned HPO and rolling commands documented by the methodology.
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import torch

from Scientific_Protocol.artifacts import (
    ArtifactError,
    atomic_write_json,
    sha256_file,
    sha256_json,
    utc_now,
)
from Scientific_Protocol.constants import (
    FINAL_REPORTING_SEEDS,
    MODEL_INTERFACE_VERSION,
)
from Scientific_Protocol.final_config import FinalSelectedConfiguration
from Scientific_Protocol.final_intake import (
    ValidatedPlan1Inputs,
    validate_plan1_inputs,
)
from Scientific_Protocol.final_paths import FINAL_ARTIFACT_VERSION, FinalRunLayout
from Scientific_Protocol.final_registry import (
    audit_partial_run,
    build_final_registry,
    validate_final_registry,
    write_final_registry,
)
from Scientific_Protocol.final_scope import FinalTrainingCapability, build_final_scope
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
    validate_model_manifest,
)
from Scientific_Protocol.plan3_dependencies import production_import_component_hash
from Training.repository_backend import RepositoryFinalTrainingBackend


@dataclass(frozen=True)
class FinalDeviceRecord:
    requested_device: str
    resolved_device: str
    cuda_visible_devices: str | None
    cuda_device_count: int
    cuda_available: bool
    cuda_device_name: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "requested_device": self.requested_device,
            "resolved_device": self.resolved_device,
            "cuda_visible_devices": self.cuda_visible_devices,
            "cuda_device_count": self.cuda_device_count,
            "cuda_available": self.cuda_available,
            "cuda_device_name": self.cuda_device_name,
        }

    def compatibility_identity(self) -> dict[str, str]:
        """Device hardware is operational metadata, not scientific identity."""
        return {"runtime_device_policy": "portable_cpu_or_logical_cuda0_v1"}


def resolve_final_device(requested_device: str) -> FinalDeviceRecord:
    requested = str(requested_device).strip().lower()
    if requested == "cuda":
        requested = "cuda:0"
    if requested not in {"cpu", "cuda:0"}:
        raise ArtifactError("Final neural training accepts only cpu or logical cuda:0.")
    available = bool(torch.cuda.is_available())
    count = int(torch.cuda.device_count()) if available else 0
    if requested == "cuda:0" and (not available or count < 1):
        raise ArtifactError(
            "CUDA final training requires an available logical cuda:0."
        )
    device_name = None
    if available:
        try:
            device_name = str(torch.cuda.get_device_name(0))
        except (RuntimeError, AssertionError):
            device_name = None
    return FinalDeviceRecord(
        requested_device=str(requested_device),
        resolved_device=requested,
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        cuda_device_count=count,
        cuda_available=available,
        cuda_device_name=device_name,
    )


def _typed_selected_configs(
    plan1: ValidatedPlan1Inputs,
) -> dict[str, FinalSelectedConfiguration]:
    records = plan1.selection_registry.get("selected_configurations", {})
    required = {"tower_a", "tower_b", "tower_c", "fusion_shared", "random_forest"}
    if not isinstance(records, Mapping) or not required <= set(records):
        raise ArtifactError(
            f"Plan-1 registry lacks final families: {sorted(required - set(records))}"
        )
    return {
        family: FinalSelectedConfiguration.from_record(family, records[family])
        for family in sorted(required)
    }


def _plan2_source_tree_hash() -> str:
    return production_import_component_hash(
        "plan2_final_training", Path(__file__).resolve().parents[1]
    )


def validate_only(
    *,
    plan1_root: Path | str,
    graph_dir: Path | str,
    selection_registry: Path | str | None = None,
    source_tree_hash: str | None = None,
    node_universe_hash: str | None = None,
) -> dict[str, Any]:
    plan1 = validate_plan1_inputs(
        plan1_root, selection_registry_path=selection_registry,
        expected_source_tree_hash=source_tree_hash,
        expected_node_universe_hash=node_universe_hash,
    )
    selected = _typed_selected_configs(plan1)
    scope = build_final_scope(graph_dir)
    validation_layout = FinalRunLayout.from_roots(
        weights_root=Path(graph_dir).resolve() / "__validation_only_weights__",
        results_root=Path(graph_dir).resolve() / "__validation_only_results__",
        final_run_id="read_only_validation",
    )
    backend = RepositoryFinalTrainingBackend(
        graph_dir=graph_dir, layout=validation_layout, plan1=plan1,
        selected=selected,
    )
    boundary = backend.validate_production_boundary(scope)
    return {
        "plan1_protocol_root": str(plan1.protocol_root),
        "protocol_manifest_hash": sha256_file(
            plan1.protocol_root / "PROTOCOL_MANIFEST.json"
        ),
        "selection_registry_hash": plan1.selection_registry_hash,
        "teacher_ledger_hash": plan1.teacher_ledger_hash,
        "selected_parameter_hashes": {
            key: value.selected_parameters_hash for key, value in selected.items()
        },
        "cutoff_year": scope.cutoff_year,
        "training_year_range": [scope.years[0], scope.years[-1]],
        "training_row_count": scope.training_row_count,
        "node_order_hash": scope.node_order_hash,
        "data_hash": scope.data_hash,
        "plan2_source_tree_hash": _plan2_source_tree_hash(),
        **boundary,
        "outer_test_accessed": False,
        "production_eligible": True,
        "output_created": False,
    }


def _run_identity(
    *,
    plan1: ValidatedPlan1Inputs,
    scope: FinalTrainingCapability,
    selected: Mapping[str, FinalSelectedConfiguration],
    feature_hash: str,
    final_run_id: str,
    plan2_source_tree_hash: str,
    device: FinalDeviceRecord,
    production_boundary_hash: str,
) -> dict[str, Any]:
    return {
        "final_run_id": final_run_id,
        "plan1_protocol_root": str(plan1.protocol_root),
        "plan1_protocol_manifest_hash": sha256_file(
            plan1.protocol_root / "PROTOCOL_MANIFEST.json"
        ),
        "plan1_selection_registry_hash": plan1.selection_registry_hash,
        "teacher_ledger_hash": plan1.teacher_ledger_hash,
        "plan2_source_tree_hash": plan2_source_tree_hash,
        "model_interface_version": MODEL_INTERFACE_VERSION,
        "graph_universe_mask_hashes": {
            "node_order": scope.node_order_hash,
            "data": scope.data_hash,
            "training_mask": scope.training_mask_hash,
            "reporting_mask": scope.reporting_mask_hash,
            "inference_universe": scope.inference_universe_hash,
        },
        "final_feature_preprocessor_hash": feature_hash,
        "final_seeds": list(FINAL_REPORTING_SEEDS),
        "selected_configuration_hashes": {
            family: {
                "parameters": config.selected_parameters_hash,
                "record": config.selected_record_hash,
                "artifact": config.selected_artifact_hash,
                "budget_derivation": config.final_budget_derivation_hash,
            }
            for family, config in sorted(selected.items())
        },
        "budgets": {
            family: (
                dict(config.final_epoch_budget)
                if isinstance(config.final_epoch_budget, Mapping)
                else config.final_epoch_budget
            )
            for family, config in sorted(selected.items())
            if family in {"tower_a", "tower_b", "tower_c", "fusion_shared"}
        },
        "device_compatibility": device.compatibility_identity(),
        "production_boundary_hash": str(production_boundary_hash),
    }


def _write_or_validate_immutable_json(
    path: Path, payload: Mapping[str, Any], *, label: str,
) -> None:
    if path.exists():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ArtifactError(f"{label} is malformed: {exc}") from exc
        if sha256_json(existing) != sha256_json(dict(payload)):
            raise ArtifactError(f"Existing {label} differs from requested identity.")
        return
    atomic_write_json(path, dict(payload))


def _validate_unit_identity(
    payload: Mapping[str, Any],
    *,
    family: str,
    condition: str | None,
    seed: int,
    selected: FinalSelectedConfiguration,
    budget: int,
    scope: FinalTrainingCapability,
    feature_hash: str,
    plan2_source_tree_hash: str,
    tower_bundle_hash: str | None = None,
    initialization: Mapping[str, Any] | None = None,
    teacher_hash: str | None = None,
) -> None:
    """Reject completed artifacts that differ from their selected run unit.

    Args:
        payload: Previously published model manifest.
        family: Model family being resumed or skipped.
        condition: Selected Fusion condition, or None for a tower.
        seed: Expected model initialization seed.
        selected: Typed selected parameters for this family.
        budget: Expected final epoch budget for this unit.
        scope: Final training capability and data identity.
        feature_hash: Expected feature/preprocessor identity.
        plan2_source_tree_hash: Expected implementation identity.
        tower_bundle_hash: Expected TowerStateBundle identity for Fusion.
        initialization: Expected Fusion paired initialization metadata.
        teacher_hash: Expected RF teacher identity for distillation.

    Raises:
        ArtifactError: If any artifact identity or architecture differs.
    """
    expected = {
        "family": family,
        "condition": condition,
        "seed": int(seed),
        "selected_config_hash": selected.selected_parameters_hash,
        "selected_record_hash": selected.selected_record_hash,
        "node_order_hash": scope.node_order_hash,
        "preprocessor_hash": feature_hash,
        "mask_hash": scope.training_mask_hash,
        "validation_used": False,
        "test_accessed": False,
    }
    for key, value in expected.items():
        if payload.get(key) != value:
            raise ArtifactError(f"Completed unit identity mismatch in {key}.")
    if (
        payload.get("source_hashes", {}).get("plan2_source_tree")
        != plan2_source_tree_hash
    ):
        raise ArtifactError("Completed unit Plan-2 source-tree hash mismatch.")
    expected_data_hashes = {
        "final_scope": scope.data_hash,
        "final_features": feature_hash,
    }
    if payload.get("data_hashes") != expected_data_hashes:
        raise ArtifactError("Completed unit data/feature hashes mismatch.")
    if family == "fusion":
        if payload.get("fusion_checkpoint_schema") != (
            "scientific_final_fusion_checkpoint_v2"
        ):
            raise ArtifactError("Completed Fusion checkpoint schema mismatch.")
        if payload.get("fusion_architecture") != "plain_concatenation":
            raise ArtifactError("Completed Fusion architecture is incompatible.")
        if tuple(payload.get("active_towers", ())) != (
            "tower_a", "tower_b", "tower_c",
        ):
            raise ArtifactError("Completed Fusion active tower set is incompatible.")
        if payload.get("condition_reference_semantics") != (
            "rolling_five_year_reference_log"
        ):
            raise ArtifactError("Completed Fusion condition-reference mismatch.")
        if int(payload.get("post_burn_in_epochs", -1)) != int(budget):
            raise ArtifactError("Completed Fusion budget mismatch.")
        if payload.get("tower_bundle_hash") != tower_bundle_hash:
            raise ArtifactError("Completed Fusion TowerStateBundle mismatch.")
        for field in (
            "initial_student_state_hash", "sampler_plan_hash",
            "randomness_plan_hash", "pairing_lineage_id",
        ):
            if payload.get(field) != initialization.get(field):
                raise ArtifactError(f"Completed Fusion initialization mismatch in {field}.")
        if payload.get("teacher_ledger_hash") != teacher_hash:
            raise ArtifactError("Completed Fusion teacher identity mismatch.")
    elif int(payload.get("final_epoch_budget", -1)) != int(budget):
        raise ArtifactError("Completed Tower budget mismatch.")


def _completed_or_absent(checkpoint: Path, manifest: Path) -> bool:
    marker = completion_path_for_manifest(manifest)
    present = (checkpoint.exists(), manifest.exists(), marker.exists())
    if any(present) and not all(present):
        raise ArtifactError(
            f"Final unit is partially present; refusing overwrite: {manifest}"
        )
    return all(present)


def _entry_from_manifest(
    *,
    family: str,
    condition: str | None,
    seed: int,
    checkpoint: Path,
    manifest: Path,
    layout: FinalRunLayout,
    plan1: ValidatedPlan1Inputs,
) -> dict[str, Any]:
    payload = validate_model_manifest(
        checkpoint, manifest, completion_path_for_manifest(manifest)
    )
    entry = {
        "family": family,
        "condition": condition,
        "seed": int(seed),
        "checkpoint_path": checkpoint.resolve().relative_to(
            layout.weights_root.resolve()
        ).as_posix(),
        "manifest_path": manifest.resolve().relative_to(
            layout.results_root.resolve()
        ).as_posix(),
        "checkpoint_sha256": sha256_file(checkpoint),
        "manifest_sha256": sha256_file(manifest),
        "selected_config_hash": payload.get("selected_config_hash"),
        "selected_record_hash": payload.get("selected_record_hash"),
        "model_interface_version": payload.get("model_interface_version"),
        "tower_bundle_hash": payload.get("tower_bundle_hash"),
        "initial_student_state_hash": payload.get("initial_student_state_hash"),
        "sampler_plan_hash": payload.get("sampler_plan_hash"),
        "randomness_plan_hash": payload.get("randomness_plan_hash"),
        "pairing_lineage_id": payload.get("pairing_lineage_id"),
        "pairing_validation_status": payload.get("pairing_validation_status"),
        "teacher_ledger_hash": payload.get("teacher_ledger_hash"),
        "validation_used": payload.get("validation_used"),
        "test_accessed": payload.get("test_accessed"),
        "comparison_included": payload.get("comparison_included", True),
        "training_history_path": payload.get("training_history_path"),
        "training_history_sha256": payload.get("training_history_sha256"),
        "training_summary_path": payload.get("training_summary_path"),
        "training_summary_sha256": payload.get("training_summary_sha256"),
        "scope_eligible_row_count": payload.get("scope_eligible_row_count"),
        "training_sample_count": payload.get("training_sample_count"),
        "seed_invariant": False,
    }
    if family == "tower_a":
        projector = checkpoint.parent / str(payload.get("projector_path", ""))
        entry.update({
            "projector_path": projector.resolve().relative_to(
                layout.weights_root.resolve()
            ).as_posix(),
            "projector_sha256": payload.get("projector_sha256"),
            "projector_schema": payload.get("projector_schema"),
        })
    if family == "fusion":
        entry.update({
            "fusion_checkpoint_schema": payload.get("fusion_checkpoint_schema"),
            "condition_reference_semantics": payload.get(
                "condition_reference_semantics"
            ),
        })
        bundle_path = layout.tower_bundle_manifest(seed)
        init_root = layout.initialization_root / str(seed)
        referenced = {
            "tower_bundle_manifest": bundle_path,
            "initialization_manifest": init_root / "initialization.json",
            "initial_state": init_root / "initial_student_state.pt",
            "sampler_plan": init_root / "sampler_plan.json",
            "randomness_plan": init_root / "randomness_plan.json",
        }
        for label, path in referenced.items():
            entry[f"{label}_path"] = path.resolve().relative_to(
                layout.weights_root.resolve()
            ).as_posix()
            entry[f"{label}_sha256"] = sha256_file(path)
        if condition == "rf_distill":
            teacher = plan1.teacher_root / "teacher_predictions.parquet"
            entry["teacher_ledger_path"] = teacher.relative_to(
                plan1.protocol_root
            ).as_posix()
            entry["teacher_ledger_file_sha256"] = sha256_file(teacher)
    return entry


def _execute_with_repository_backend(
    *,
    plan1: ValidatedPlan1Inputs,
    graph_dir: Path | str,
    layout: FinalRunLayout,
    backend: RepositoryFinalTrainingBackend,
    selected: Mapping[str, FinalSelectedConfiguration],
    device: str,
) -> dict[str, Any]:
    # All reads, typed parsing, feature construction, validation, and identities
    # precede mkdir.
    scope = build_final_scope(graph_dir)
    features = backend.feature_bundle(scope)
    device_record = resolve_final_device(device)
    boundary = backend.validate_production_boundary(scope)
    boundary_payload = {
        "final_feature_hash": boundary["final_feature_hash"],
        "selected_parameter_hashes": {
            family: config.selected_parameters_hash
            for family, config in sorted(selected.items())
        },
        "model_construction_status": boundary["model_construction_status"],
        "fusion_row_count": boundary["fusion_row_count"],
        "fusion_row_key_hash": boundary["fusion_row_key_hash"],
        "teacher_coverage": boundary["teacher_coverage"],
        "outer_test_accessed": False,
    }
    production_boundary_hash = sha256_json(boundary_payload)
    source_tree_hash = _plan2_source_tree_hash()
    backend.plan2_source_tree_hash = source_tree_hash
    identity = _run_identity(
        plan1=plan1, scope=scope, selected=selected,
        feature_hash=features.feature_hash, final_run_id=layout.final_run_id,
        plan2_source_tree_hash=source_tree_hash, device=device_record,
        production_boundary_hash=production_boundary_hash,
    )
    run_manifest = {
        "schema_version": FINAL_ARTIFACT_VERSION,
        "artifact_version": FINAL_ARTIFACT_VERSION,
        "identity": identity,
        "device_metadata": device_record.to_dict(),
        "production_boundary": boundary_payload,
        "production_boundary_hash": production_boundary_hash,
        "test_access": "forbidden",
        "validation_used": False,
        "test_accessed": False,
        "production_eligible": backend.production_eligible,
        "test_fixture": not backend.production_eligible,
        "created_at_utc": utc_now(),
    }
    if layout.run_manifest_path.exists():
        existing = json.loads(layout.run_manifest_path.read_text(encoding="utf-8"))
        if existing.get("identity") != identity:
            raise ArtifactError("Existing FINAL_RUN_MANIFEST identity mismatch.")
        if (
            existing.get("production_boundary_hash")
            != production_boundary_hash
            or existing.get("production_boundary") != boundary_payload
        ):
            raise ArtifactError("Existing production-boundary identity mismatch.")
        if (
            layout.registry_path().exists()
            and layout.registry_completion_path().exists()
        ):
            return validate_final_registry(layout)
    else:
        layout.results_root.mkdir(parents=True, exist_ok=True)
        layout.weights_root.mkdir(parents=True, exist_ok=True)
        atomic_write_json(layout.run_manifest_path, run_manifest)

    feature_artifact = layout.results_root / "final_feature_bundle.json"
    _write_or_validate_immutable_json(
        feature_artifact, backend.feature_artifact_payload(scope),
        label="final feature bundle",
    )
    entries: list[dict[str, Any]] = []
    teacher_hash = plan1.teacher_ledger_hash
    for seed in FINAL_REPORTING_SEEDS:
        tower_records: dict[str, dict[str, Any]] = {}
        selected_hashes = {
            family: selected[family].selected_parameters_hash
            for family in ("tower_a", "tower_b", "tower_c")
        }
        for family in ("tower_a", "tower_b", "tower_c"):
            config = selected[family]
            budget = config.budget_for()
            checkpoint = layout.tower_checkpoint(seed, family)
            manifest = layout.tower_manifest(seed, family)
            marker = completion_path_for_manifest(manifest)
            if _completed_or_absent(checkpoint, manifest):
                payload = validate_model_manifest(checkpoint, manifest, marker)
                _validate_unit_identity(
                    payload, family=family, condition=None, seed=seed,
                    selected=config, budget=budget, scope=scope,
                    feature_hash=features.feature_hash,
                    plan2_source_tree_hash=source_tree_hash,
                )
            else:
                backend.train_tower(
                    family=family, seed=seed, selected_config=config,
                    epoch_budget=budget, scope=scope,
                    checkpoint_path=checkpoint, manifest_path=manifest,
                    device=device_record.resolved_device,
                )
            record = _entry_from_manifest(
                family=family, condition=None, seed=seed,
                checkpoint=checkpoint, manifest=manifest, layout=layout,
                plan1=plan1,
            )
            entries.append(record)
            tower_records[family] = {
                "checkpoint_path": record["checkpoint_path"],
                "checkpoint_sha256": record["checkpoint_sha256"],
                "manifest_path": record["manifest_path"],
                "manifest_sha256": record["manifest_sha256"],
                "model_interface_version": record["model_interface_version"],
                "seed": seed,
            }
        bundle = build_final_tower_bundle(
            seed=seed, tower_records=tower_records,
            selected_config_hashes=selected_hashes,
            node_order_hash=scope.node_order_hash, data_hash=scope.data_hash,
            preprocessor_hash=features.feature_hash,
            mask_hash=scope.training_mask_hash,
            source_tree_hash=source_tree_hash,
        )
        bundle_payload = write_final_tower_bundle(
            layout.tower_bundle_manifest(seed), bundle,
        )
        init_root = layout.initialization_root / str(seed)
        if (init_root / "COMPLETED.json").exists():
            initialization = load_initialization(init_root)
            backend.restore_initialization_context(
                seed=seed, tower_bundle=bundle_payload, scope=scope,
                initialization=initialization,
                device=device_record.resolved_device,
            )
        else:
            initialization = backend.build_initialization(
                seed=seed, selected_config=selected["fusion_shared"],
                tower_bundle=bundle_payload, scope=scope,
                initialization_root=init_root,
                device=device_record.resolved_device,
            )
            write_initialization(init_root, initialization)
            initialization = load_initialization(init_root)
        for condition in ("rolling", "rf_distill"):
            config = selected["fusion_shared"]
            budget = config.budget_for(condition)
            checkpoint = layout.fusion_checkpoint(seed, condition)
            manifest = layout.fusion_manifest(seed, condition)
            marker = completion_path_for_manifest(manifest)
            if _completed_or_absent(checkpoint, manifest):
                payload = validate_model_manifest(checkpoint, manifest, marker)
                _validate_unit_identity(
                    payload, family="fusion", condition=condition, seed=seed,
                    selected=config, budget=budget, scope=scope,
                    feature_hash=features.feature_hash,
                    plan2_source_tree_hash=source_tree_hash,
                    tower_bundle_hash=bundle.bundle_hash,
                    initialization=initialization,
                    teacher_hash=teacher_hash if condition == "rf_distill" else None,
                )
            elif condition == "rolling":
                backend.train_rolling(
                    seed=seed, selected_config=config,
                    initialization=initialization, tower_bundle=bundle_payload,
                    scope=scope, checkpoint_path=checkpoint,
                    manifest_path=manifest, device=device_record.resolved_device,
                )
            else:
                backend.train_rf_distill(
                    seed=seed, selected_config=config,
                    initialization=initialization, tower_bundle=bundle_payload,
                    scope=scope, teacher_root=plan1.teacher_root,
                    checkpoint_path=checkpoint, manifest_path=manifest,
                    device=device_record.resolved_device,
                )
            entries.append(_entry_from_manifest(
                family="fusion", condition=condition, seed=seed,
                checkpoint=checkpoint, manifest=manifest, layout=layout,
                plan1=plan1,
            ))
    registry = build_final_registry(
        final_run_id=layout.final_run_id,
        plan1={
            "protocol_root": str(plan1.protocol_root),
            "plan1_source_tree_hash": plan1.plan1_source_tree_hash,
            "selection_registry_hash": plan1.selection_registry_hash,
            "teacher_ledger_hash": plan1.teacher_ledger_hash,
        },
        entries=entries,
        source_hashes={
            "plan1_source_tree": plan1.plan1_source_tree_hash,
            "plan2_source_tree": source_tree_hash,
            "final_features": features.feature_hash,
        },
        data_hashes=identity["graph_universe_mask_hashes"],
        device=device_record.to_dict(),
    )
    write_final_registry(layout, registry)
    return validate_final_registry(layout)


def execute_final_run(
    *,
    plan1: ValidatedPlan1Inputs,
    graph_dir: Path | str,
    layout: FinalRunLayout,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Historical V1 execution. No injectable backend is accepted."""
    selected = _typed_selected_configs(plan1)
    backend = RepositoryFinalTrainingBackend(
        graph_dir=graph_dir, layout=layout, plan1=plan1, selected=selected,
    )
    return _execute_with_repository_backend(
        plan1=plan1, graph_dir=graph_dir, layout=layout, backend=backend,
        selected=selected, device=device,
    )


def _layout_from_args(args: argparse.Namespace) -> FinalRunLayout:
    if not args.weights_root:
        raise ArtifactError(
            "--weights-root is required; Plan 2 never infers a legacy weights path."
        )
    return FinalRunLayout.from_roots(
        weights_root=args.weights_root, results_root=args.results_root,
        final_run_id=args.final_run_id,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="HISTORICAL V1 REFERENCE / NON-CANONICAL Plan-2 final training and model export"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def common(command: str) -> argparse.ArgumentParser:
        child = sub.add_parser(command)
        child.add_argument("--plan1-root", required=True)
        child.add_argument("--graph-dir", required=True)
        child.add_argument("--selection-registry")
        child.add_argument("--source-tree-hash")
        child.add_argument("--node-universe-hash")
        return child

    common("validate")
    run = common("run")
    run.add_argument("--weights-root", required=True)
    run.add_argument("--results-root", required=True)
    run.add_argument("--final-run-id", required=True)
    run.add_argument("--device", default="cuda:0")
    audit = sub.add_parser("audit")
    audit.add_argument("--weights-root", required=True)
    audit.add_argument("--results-root", required=True)
    audit.add_argument("--final-run-id", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "validate":
        print(json.dumps(validate_only(
            plan1_root=args.plan1_root, graph_dir=args.graph_dir,
            selection_registry=args.selection_registry,
            source_tree_hash=args.source_tree_hash,
            node_universe_hash=args.node_universe_hash,
        ), indent=2, sort_keys=True))
        return 0
    if args.command == "audit":
        print(json.dumps(
            audit_partial_run(_layout_from_args(args)), indent=2, sort_keys=True,
        ))
        return 0
    plan1 = validate_plan1_inputs(
        args.plan1_root, selection_registry_path=args.selection_registry,
        expected_source_tree_hash=args.source_tree_hash,
        expected_node_universe_hash=args.node_universe_hash,
    )
    result = execute_final_run(
        plan1=plan1, graph_dir=args.graph_dir, layout=_layout_from_args(args),
        device=args.device,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
