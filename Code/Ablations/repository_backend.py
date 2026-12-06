"""Concrete controlled Fusion representation-knockout orchestration."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from Models.tower_a import ResidualGATEncoder
from Models.tower_b import NodeExpertNetwork
from Models.tower_c import EdgeExpertNetwork
from Scientific_Protocol.artifacts import (
    ArtifactError,
    atomic_write_json,
    sha256_file,
    sha256_json,
    utc_now,
)
from Scientific_Protocol.final_features import build_final_feature_bundle
from Scientific_Protocol.final_scope import build_final_scope
from Scientific_Protocol.model_io import (
    completion_path_for_manifest,
    load_model,
    strict_load,
)
from Scientific_Protocol.plan3_dependencies import plan3_component_hash
from Scientific_Protocol.teacher_ledger import validate_teacher_ledger
from Scientific_Protocol.training_logs import training_log_paths
from Training.final_trainers.fusion import (
    build_fusion_model,
    join_teacher_rows,
    materialize_fusion_rows,
    train_final_fusion_condition,
)
from Training.run_final_training import resolve_final_device

from Comparison.contracts import (
    FINAL_SEEDS,
    KNOCKOUT_TOWERS,
    PARENT_FUSION_CONDITIONS,
)
from Comparison.intake import ValidatedPlan3Inputs
from Comparison.io import publish_unit_manifest, validate_unit_manifest
from Comparison.paths import ComparisonRunLayout
from Comparison.registry import (
    build_final_registry,
    knockout_entry_from_manifest,
    parent_entry_from_plan2,
    publish_final_registry,
    validate_final_comparison_registry,
    validate_stage_registry,
)


class RepositoryKnockoutBackend:
    """Replay Plan-2 Fusion inputs with one Tower removed from each fit."""

    def __init__(
        self,
        *,
        graph_dir: Path | str,
        intake: ValidatedPlan3Inputs,
        layout: ComparisonRunLayout,
    ) -> None:
        self.graph_dir = Path(graph_dir).expanduser().resolve()
        self.intake = intake
        self.layout = layout

    def _prepare(self) -> tuple[Any, Any]:
        stage = validate_stage_registry(self.layout, require_files=True)
        if stage.get("intake_identity") != self.intake.identity_payload():
            raise ArtifactError("Comparison stage and knockout intake identities differ.")
        scope = build_final_scope(self.graph_dir)
        expected = self.intake.plan2_run_manifest["identity"][
            "graph_universe_mask_hashes"
        ]
        actual = {
            "node_order": scope.node_order_hash,
            "data": scope.data_hash,
            "training_mask": scope.training_mask_hash,
            "reporting_mask": scope.reporting_mask_hash,
            "inference_universe": scope.inference_universe_hash,
        }
        if actual != expected:
            raise ArtifactError("Knockout graph scope differs from Plan 2.")
        features = build_final_feature_bundle(scope, str(self.graph_dir))
        if (
            features.feature_hash
            != self.intake.plan2_feature_contract.get("feature_hash")
        ):
            raise ArtifactError("Rebuilt knockout features differ from Plan-2 features.")
        return scope, features

    def _materialize_tower_bundle(
        self, *, seed: int, features: Any
    ) -> dict[str, Any]:
        bundle = self.intake.tower_bundles[seed]
        states: dict[str, Mapping[str, Any]] = {}
        configurations: dict[str, Mapping[str, Any]] = {}
        for family in ("tower_a", "tower_b", "tower_c"):
            record = bundle["tower_records"][family]
            checkpoint = self.intake.plan2_layout.owned_weights_path(
                record["checkpoint_path"]
            )
            selected = self.intake.tower_selected[family]
            parameters = selected.parameters
            if family == "tower_a":
                snapshot = features.tower_a_snapshots[0]
                model = ResidualGATEncoder(
                    int(snapshot.x.shape[1]),
                    int(parameters["hidden_dim"]),
                    int(parameters["output_dim"]),
                    num_layers=int(parameters["layers"]),
                    heads=int(parameters["gat_heads"]),
                    dropout=float(parameters["dropout"]),
                    alpha=float(parameters["residual_alpha"]),
                    edge_dim=int(snapshot.edge_attr.shape[1]),
                    device="cpu",
                )
            elif family == "tower_b":
                model = NodeExpertNetwork(
                    features.tower_b["x_econ"].shape[-1],
                    features.tower_b["x_conf"].shape[-1],
                    features.tower_b["x_soc"].shape[-1],
                    hidden_econ=int(parameters["economic_hidden_dim"]),
                    hidden_conf=int(parameters["conflict_hidden_dim"]),
                    hidden_soc=int(parameters["social_hidden_dim"]),
                    dropout=float(parameters["dropout"]),
                )
            else:
                model = EdgeExpertNetwork(
                    features.tower_c_static.shape[-1],
                    features.tower_c_dynamic.shape[-1],
                    int(parameters["hidden_dim"]),
                    int(parameters["sequence_length"]),
                    dropout=float(parameters["dropout"]),
                )
            strict_load(model, checkpoint, expected_hash=record["checkpoint_sha256"])
            states[family] = load_model(checkpoint)
            configurations[family] = dict(parameters)
        return {
            "schema_version": "scientific_final_materialized_tower_bundle_v1",
            "bundle_hash": bundle["bundle_hash"],
            "seed": int(seed),
            "states": states,
            "configs": configurations,
            "tower_records": bundle["tower_records"],
        }

    def validate_only(self, *, requested_device: str) -> dict[str, Any]:
        """Check every parent/knockout topology before writing fit artifacts.

        Args:
            requested_device: Device requested for constructor validation.

        Returns:
            Validation report for both parent conditions and B/C knockouts.

        Raises:
            ArtifactError: If any knockout retains its excluded Tower module.
        """
        scope, features = self._prepare()
        device = resolve_final_device(requested_device)
        for seed in FINAL_SEEDS:
            bundle = self._materialize_tower_bundle(seed=seed, features=features)
            for parent in PARENT_FUSION_CONDITIONS:
                for tower in KNOCKOUT_TOWERS:
                    model = build_fusion_model(
                        selected=self.intake.fusion_selected,
                        features=features,
                        tower_bundle=bundle,
                        condition=parent,
                        device=device.resolved_device,
                        representation_knockout=tower,
                    )
                    if (
                        model.representation_knockout != tower
                        or tower in model.active_towers
                        or hasattr(model, tower)
                        or hasattr(model, f"fusion_norm_{tower[-1]}")
                        or hasattr(model, "gate")
                    ):
                        raise ArtifactError("Canonical Fusion rejected the knockout contract.")
        return {
            "schema_version": "scientific_knockout_validation_v1",
            "comparison_run_id": self.layout.comparison_run_id,
            "conditions": [
                f"{parent}_knockout_{tower}"
                for parent in PARENT_FUSION_CONDITIONS
                for tower in KNOCKOUT_TOWERS
            ],
            "seeds": list(FINAL_SEEDS),
            "fit_count": len(PARENT_FUSION_CONDITIONS) * len(KNOCKOUT_TOWERS) * len(FINAL_SEEDS),
            "sole_difference": "selected tower, normalization and representation absent from model",
            "scope_data_hash": scope.data_hash,
            "feature_hash": features.feature_hash,
            "device_policy": device.to_dict(),
            "outer_test_accessed": False,
            "production_eligible": True,
            "test_fixture": False,
            "output_created": False,
        }

    def _complete_preflight(
        self, *, requested_device: str
    ) -> tuple[Any, Any, Any, Mapping[int, Any], Mapping[str, Any], pd.DataFrame]:
        """Validate all knockout inputs/constructors before output publication."""
        scope, features = self._prepare()
        stage = validate_stage_registry(self.layout, require_files=True)
        device = resolve_final_device(requested_device)
        teacher_frame = validate_teacher_ledger(
            self.intake.plan1.teacher_root,
            selected_rf_config_hash=self.intake.selected[
                "random_forest"
            ].parameters_hash,
        )
        materialized: dict[int, Any] = {}
        rows_by_hash: dict[str, Any] = {}
        for seed in FINAL_SEEDS:
            bundle = self._materialize_tower_bundle(seed=seed, features=features)
            materialized[seed] = bundle
            row_model = build_fusion_model(
                selected=self.intake.fusion_selected,
                features=features,
                tower_bundle=bundle,
                condition="rolling",
                device=device.resolved_device,
            )
            rows = materialize_fusion_rows(
                model=row_model, features=features, device=device.resolved_device
            )
            keys = pd.DataFrame(
                {
                    "target_year": rows["target_year"],
                    "source_idx": rows["source_idx"],
                    "destination_idx": rows["destination_idx"],
                }
            )
            # Structurally absent origin-mask keys are unavailable KD rows;
            # teacher corruption remains rejected by immutable ledger validation.
            join_teacher_rows(
                keys, teacher_frame, missing_key_policy="unavailable"
            )
            key_hash = sha256_json(
                keys.astype(int).to_dict(orient="records")
            )
            rows_by_hash.setdefault(key_hash, rows)
            for parent in PARENT_FUSION_CONDITIONS:
                budget = self.intake.fusion_selected.budget_for(parent)
                if int(budget) < 1:
                    raise ArtifactError("Knockout parent budget must be positive.")
                for tower in KNOCKOUT_TOWERS:
                    model = build_fusion_model(
                        selected=self.intake.fusion_selected,
                        features=features,
                        tower_bundle=bundle,
                        condition=parent,
                        device=device.resolved_device,
                        representation_knockout=tower,
                    )
                    if model.representation_knockout != tower:
                        raise ArtifactError("Knockout constructor mismatch.")
        if len(rows_by_hash) != 1:
            raise ArtifactError("Canonical Fusion row inventory differs by seed.")
        row_hash, rows = next(iter(rows_by_hash.items()))
        return scope, features, device, materialized, {
            "row_count": int(len(rows["true_log"])),
            "key_hash": row_hash,
            "rows": rows,
            "stage": stage,
        }, teacher_frame

    def _knockout_identity(
        self,
        *,
        scope: Any,
        features: Any,
        device: Any,
        materialized: Mapping[int, Any],
        diagnostics: Mapping[str, Any],
    ) -> dict[str, Any]:
        stage = diagnostics["stage"]
        conditions = [
            f"{parent}_knockout_{tower}"
            for parent in PARENT_FUSION_CONDITIONS
            for tower in KNOCKOUT_TOWERS
        ]
        return {
            "schema_version": "scientific_knockout_run_identity_v1",
            "comparison_run_id": self.layout.comparison_run_id,
            "comparison_stage_registry_path": str(self.layout.stage_registry),
            "comparison_stage_registry_hash": sha256_file(self.layout.stage_registry),
            "comparison_stage_completion_marker_hash": sha256_file(
                self.layout.stage_completion
            ),
            "comparison_stage_run_identity_hash": stage["run_identity_hash"],
            "plan1_selection_registry_hash": self.intake.plan1.selection_registry_hash,
            "plan1_teacher_ledger_hash": self.intake.plan1.teacher_ledger_hash,
            "plan2_final_registry_hash": self.intake.plan2_registry_hash,
            "final_feature_hash": features.feature_hash,
            "canonical_fusion_row_count": diagnostics["row_count"],
            "canonical_fusion_row_key_hash": diagnostics["key_hash"],
            "conditions": conditions,
            "final_seeds": list(FINAL_SEEDS),
            "selected_fusion_configuration_hash": (
                self.intake.fusion_selected.selected_parameters_hash
            ),
            "condition_budgets": {
                parent: self.intake.fusion_selected.budget_for(parent)
                for parent in PARENT_FUSION_CONDITIONS
            },
            "tower_bundle_hashes": {
                str(seed): materialized[seed]["bundle_hash"] for seed in FINAL_SEEDS
            },
            "initialization_state_hashes": {
                str(seed): self.intake.initializations[seed][
                    "initial_student_state_hash"
                ]
                for seed in FINAL_SEEDS
            },
            "sampler_plan_hashes": {
                str(seed): self.intake.initializations[seed]["sampler_plan_hash"]
                for seed in FINAL_SEEDS
            },
            "randomness_plan_hashes": {
                str(seed): self.intake.initializations[seed]["randomness_plan_hash"]
                for seed in FINAL_SEEDS
            },
            "teacher_ledger_hash": self.intake.plan1.teacher_ledger_hash,
            "device_compatibility": device.compatibility_identity(),
            "knockout_training_code_hash": plan3_component_hash(
                self.intake.plan3_code_dependency_manifest, "knockout_training"
            ),
            "combined_plan3_code_hash": self.intake.plan3_source_tree_hash,
            "environment_identity": dict(self.intake.plan3_environment_identity),
            "scope_hashes": {
                "data": scope.data_hash,
                "node_order": scope.node_order_hash,
                "training_mask": scope.training_mask_hash,
            },
        }

    def _write_or_validate_knockout_manifest(
        self, identity: Mapping[str, Any]
    ) -> str:
        identity_hash = sha256_json(identity)
        payload = {
            "schema_version": "scientific_knockout_run_manifest_v1",
            "comparison_run_id": self.layout.comparison_run_id,
            "identity": dict(identity),
            "knockout_run_identity_hash": identity_hash,
            "production_eligible": True,
            "evaluation_eligible": False,
            "test_fixture": False,
            "outer_test_accessed": False,
            "created_at_utc": utc_now(),
        }
        path = self.layout.knockout_run_manifest
        if path.exists():
            current = json.loads(path.read_text(encoding="utf-8"))
            if current.get("identity") != dict(identity) or current.get(
                "knockout_run_identity_hash"
            ) != identity_hash:
                raise ArtifactError("Existing knockout run identity differs.")
        else:
            atomic_write_json(path, payload)
        return identity_hash

    @staticmethod
    def _completed_or_absent(
        *,
        checkpoint: Path,
        manifest: Path,
        history: Path,
        summary: Path,
    ) -> bool:
        marker = completion_path_for_manifest(manifest)
        present = (
            checkpoint.exists(),
            manifest.exists(),
            marker.exists(),
            history.exists(),
            summary.exists(),
        )
        if any(present) and not all(present):
            raise ArtifactError(
                f"Knockout unit is partially present; refusing overwrite: {manifest}"
            )
        return all(present)

    def _parent_manifest(self, parent: str, seed: int) -> dict[str, Any]:
        entry = self.intake.parent_entries[f"{parent}:{seed}"]
        path = self.intake.plan2_layout.owned_results_path(entry["manifest_path"])
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ArtifactError(f"Malformed Plan-2 parent manifest: {exc}") from exc
        if sha256_file(path) != entry["manifest_sha256"]:
            raise ArtifactError("Plan-2 parent manifest changed after intake.")
        return value

    def _train_or_resume(
        self,
        *,
        parent: str,
        tower: str,
        seed: int,
        scope: Any,
        features: Any,
        rows: Mapping[str, Any],
        tower_bundle: Mapping[str, Any],
        requested_device: str,
        run_identity_hash: str,
        teacher_frame: pd.DataFrame | None,
    ) -> dict[str, Any]:
        """Fit or validate one architecture-matched structural ablation.

        Args:
            parent: ``rolling`` or ``rf_distill`` principal condition.
            tower: Tower B or C removed from this model.
            seed: Seed shared with the matching parent fit.
            scope: Final causal data scope.
            features: Final feature bundle with source rows and Tower inputs.
            rows: Parent-aligned Fusion row inventory.
            tower_bundle: Seed-local retained-Tower initialization bundle.
            requested_device: Validated runtime device.
            run_identity_hash: Frozen identity of the knockout run.
            teacher_frame: Causal RF teacher rows for distillation only.

        Returns:
            Published manifest for the completed knockout fit.

        Raises:
            ArtifactError: If the parent, fit, or artifact contract is invalid.
        """
        checkpoint = self.layout.knockout_checkpoint(parent, tower, seed)
        manifest_path = self.layout.knockout_manifest(parent, tower, seed)
        condition = f"{parent}_knockout_{tower}"
        _, history_path, summary_path = training_log_paths(
            manifest_path,
            family="fusion",
            condition=condition,
            seed=seed,
        )
        expected = {
            "family": "fusion",
            "condition": condition,
            "seed": int(seed),
            "parent_condition": parent,
            "representation_knockout_component": tower,
            "run_identity_hash": run_identity_hash,
            "knockout_run_identity_hash": run_identity_hash,
            "production_eligible": True,
            "test_fixture": False,
        }
        if self._completed_or_absent(
            checkpoint=checkpoint,
            manifest=manifest_path,
            history=history_path,
            summary=summary_path,
        ):
            return validate_unit_manifest(
                checkpoint_path=checkpoint,
                manifest_path=manifest_path,
                expected=expected,
            )
        initialization = self.intake.initializations[seed]
        parent_entry = self.intake.parent_entries[f"{parent}:{seed}"]
        epoch_budget = self.intake.fusion_selected.budget_for(parent)
        provenance = {
            "source_hashes": {
                "plan3_source_tree": self.intake.plan3_source_tree_hash,
                "plan2_source_tree": self.intake.plan2_run_manifest["identity"][
                    "plan2_source_tree_hash"
                ],
            },
            "data_hashes": {
                "final_scope": scope.data_hash,
                "final_features": features.feature_hash,
            },
            "node_order_hash": scope.node_order_hash,
            "preprocessor_hash": features.feature_hash,
            "mask_hash": scope.training_mask_hash,
            "scope_eligible_row_count": int(len(rows["true_log"])),
            "test_fixture": False,
        }
        result = train_final_fusion_condition(
            condition=parent,
            seed=seed,
            selected=self.intake.fusion_selected,
            initialization=initialization,
            tower_bundle=tower_bundle,
            features=features,
            rows=rows,
            epoch_budget=epoch_budget,
            checkpoint_path=checkpoint,
            manifest_path=manifest_path,
            provenance=provenance,
            device=requested_device,
            teacher_frame=teacher_frame if parent == "rf_distill" else None,
            teacher_hash=(
                self.intake.plan1.teacher_ledger_hash
                if parent == "rf_distill"
                else None
            ),
            selected_rf_config_hash=(
                self.intake.selected["random_forest"].parameters_hash
                if parent == "rf_distill"
                else None
            ),
            representation_knockout=tower,
            training_log_condition=condition,
        )
        parent_manifest = self._parent_manifest(parent, seed)
        ablation_lineage = sha256_json(
            {
                "parent_pairing_lineage_id": parent_entry["pairing_lineage_id"],
                "parent_model_identity": f"fusion:{parent}:{seed}",
                "representation_knockout_component": tower,
                "ablation_pairing_lineage_id": result.manifest["pairing_lineage_id"],
                "initial_student_state_hash": result.manifest[
                    "initial_student_state_hash"
                ],
            }
        )
        payload = {
            **dict(result.manifest),
            "schema_version": "scientific_comparison_model_manifest_v1",
            "family": "fusion",
            "condition": condition,
            "parent_condition": parent,
            "parent_model_identity": f"fusion:{parent}:{seed}",
            "seed": int(seed),
            "seed_invariant": False,
            "n_runs": 1,
            "selected_config_hash": parent_manifest["selected_config_hash"],
            "selected_record_hash": parent_manifest["selected_record_hash"],
            "selected_artifact_hash": parent_manifest["selected_artifact_hash"],
            "final_epoch_budget": int(epoch_budget),
            "feature_hash": parent_manifest["preprocessor_hash"],
            "representation_knockout_component": tower,
            "representation_knockout_semantics": "tower_absent_from_model",
            "active_towers": list(result.manifest["active_towers"]),
            "parent_pairing_lineage_id": parent_entry["pairing_lineage_id"],
            "pairing_lineage_id": result.manifest["pairing_lineage_id"],
            "ablation_pairing_lineage_id": ablation_lineage,
            "tower_bundle_hash": parent_entry["tower_bundle_hash"],
            "initial_student_state_hash": result.manifest[
                "initial_student_state_hash"
            ],
            "sampler_plan_hash": parent_entry["sampler_plan_hash"],
            "randomness_plan_hash": parent_entry["randomness_plan_hash"],
            "teacher_ledger_hash": parent_entry.get("teacher_ledger_hash"),
            "comparison_included": True,
            "ablation_included": True,
            "production_eligible": True,
            "evaluation_eligible": True,
            "test_fixture": False,
            "validation_used": False,
            "test_accessed": False,
            "run_identity_hash": run_identity_hash,
            "knockout_run_identity_hash": run_identity_hash,
            "checkpoint_path": checkpoint.relative_to(
                self.layout.weights_root
            ).as_posix(),
            "training_log_path": history_path.relative_to(
                self.layout.results_root
            ).as_posix(),
            "completion_status": "completed",
        }
        return publish_unit_manifest(
            checkpoint_path=checkpoint,
            manifest_path=manifest_path,
            manifest=payload,
        )

    def run(
        self, *, requested_device: str
    ) -> dict[str, Any]:
        """Run/resume all configured exact-lineage knockouts and publish final registry."""
        (
            scope,
            features,
            device,
            materialized_by_seed,
            diagnostics,
            teacher_frame,
        ) = self._complete_preflight(requested_device=requested_device)
        stage = diagnostics["stage"]
        knockout_identity = self._knockout_identity(
            scope=scope,
            features=features,
            device=device,
            materialized=materialized_by_seed,
            diagnostics=diagnostics,
        )
        run_identity_hash = sha256_json(knockout_identity)
        if self.layout.final_registry.exists() or self.layout.final_completion.exists():
            completed = validate_final_comparison_registry(
                self.layout,
                expected_plan2_registry_hash=self.intake.plan2_registry_hash,
                require_files=True,
            )
            if completed.get("knockout_run_identity_hash") != run_identity_hash:
                raise ArtifactError("Completed knockout stage has a different identity.")
            return completed
        # This is the first knockout-stage output. All configured units and
        # teacher coverage have already passed preflight.
        self._write_or_validate_knockout_manifest(knockout_identity)
        knockout_manifests: list[dict[str, Any]] = []
        for seed in FINAL_SEEDS:
            materialized = materialized_by_seed[seed]
            rows = diagnostics["rows"]
            for parent in PARENT_FUSION_CONDITIONS:
                for tower in KNOCKOUT_TOWERS:
                    knockout_manifests.append(
                        self._train_or_resume(
                            parent=parent,
                            tower=tower,
                            seed=seed,
                            scope=scope,
                            features=features,
                            rows=rows,
                            tower_bundle=materialized,
                            requested_device=device.resolved_device,
                            run_identity_hash=run_identity_hash,
                            teacher_frame=teacher_frame,
                        )
                    )
        knockout_entries = []
        for payload in knockout_manifests:
            parent = str(payload["parent_condition"])
            tower = str(payload["representation_knockout_component"])
            seed = int(payload["seed"])
            history_path = self.layout.owned_result(payload["training_history_path"])
            knockout_entries.append(
                knockout_entry_from_manifest(
                    manifest=payload,
                    checkpoint_path=self.layout.knockout_checkpoint(
                        parent, tower, seed
                    ),
                    manifest_path=self.layout.knockout_manifest(
                        parent, tower, seed
                    ),
                    log_path=history_path,
                    layout=self.layout,
                )
            )
        parent_entries = []
        for parent in PARENT_FUSION_CONDITIONS:
            for seed in FINAL_SEEDS:
                entry = self.intake.parent_entries[f"{parent}:{seed}"]
                parent_entries.append(
                    parent_entry_from_plan2(
                        entry,
                        plan2_registry_hash=self.intake.plan2_registry_hash,
                        manifest_payload=self._parent_manifest(parent, seed),
                    )
                )
        registry = build_final_registry(
            comparison_run_id=self.layout.comparison_run_id,
            run_identity_hash=str(stage["run_identity_hash"]),
            knockout_run_identity_hash=run_identity_hash,
            intake_identity=self.intake.identity_payload(),
            comparison_feature_manifest=stage[
                "comparison_feature_manifest"
            ],
            comparison_entries=stage["entries"],
            parent_entries=parent_entries,
            knockout_entries=knockout_entries,
        )
        return publish_final_registry(self.layout, registry)
