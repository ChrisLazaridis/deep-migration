"""Concrete repository-owned Plan-2 production training backend."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import torch

from Models.tower_a import ResidualGATEncoder
from Models.tower_b import NodeExpertNetwork
from Models.tower_c import EdgeExpertNetwork
from Scientific_Protocol.artifacts import ArtifactError, sha256_array, sha256_file, sha256_json
from Scientific_Protocol.final_config import FinalSelectedConfiguration
from Scientific_Protocol.final_features import FinalFeatureBundle, build_final_feature_bundle
from Scientific_Protocol.final_intake import ValidatedPlan1Inputs
from Scientific_Protocol.final_paths import FinalRunLayout
from Scientific_Protocol.final_scope import FinalTrainingCapability
from Scientific_Protocol.fusion_initialization import build_initialization_record
from Scientific_Protocol.model_io import checkpoint_hash, load_model, strict_load
from Scientific_Protocol.teacher_ledger import validate_teacher_ledger
from Training.final_trainers.fusion import (
    build_final_fusion_initialization,
    build_fusion_model,
    condition_reference_and_prob_features,
    join_teacher_rows,
    materialize_fusion_rows,
    train_final_fusion_condition,
)
from Training.final_trainers.towers import (
    train_final_tower_a,
    train_final_tower_b,
    train_final_tower_c,
)


@dataclass(frozen=True)
class RepositoryBackendTestContract:
    """Bounded fixture-only duration/sample contract; never exposed by CLI."""

    tower_epochs: int = 1
    burn_in_epochs: int = 1
    post_burn_in_epochs: int = 1
    max_fusion_rows: int = 512

    def __post_init__(self) -> None:
        if min(
            self.tower_epochs, self.burn_in_epochs,
            self.post_burn_in_epochs, self.max_fusion_rows,
        ) < 1:
            raise ValueError("Bounded backend test contract must be positive.")


class RepositoryFinalTrainingBackend:
    """Authoritative backend using repository features, models, and objectives."""

    def __init__(
        self,
        *,
        graph_dir: Path | str,
        layout: FinalRunLayout,
        plan1: ValidatedPlan1Inputs,
        selected: Mapping[str, FinalSelectedConfiguration],
        test_contract: RepositoryBackendTestContract | None = None,
    ) -> None:
        self.graph_dir = Path(graph_dir).expanduser().resolve()
        self.layout = layout
        self.plan1 = plan1
        self.selected = dict(selected)
        self.test_contract = test_contract
        self.plan2_source_tree_hash: str | None = None
        self._features: FinalFeatureBundle | None = None
        self._rows_by_seed: dict[int, Mapping[str, Any]] = {}
        self._materialized_by_seed: dict[int, Mapping[str, Any]] = {}
        self._teacher: tuple[pd.DataFrame, str] | None = None

    @property
    def production_eligible(self) -> bool:
        return self.test_contract is None

    def feature_bundle(self, scope: FinalTrainingCapability) -> FinalFeatureBundle:
        if self._features is None:
            self._features = build_final_feature_bundle(scope, str(self.graph_dir))
        return self._features

    def feature_artifact_payload(
        self, scope: FinalTrainingCapability,
    ) -> dict[str, Any]:
        features = self.feature_bundle(scope)
        return {
            "schema_version": "scientific_final_feature_bundle_v1",
            "cutoff_year": 2018,
            "years": list(features.years),
            "feature_hash": features.feature_hash,
            "feature_contracts": {
                key: dict(value) for key, value in features.feature_contracts.items()
            },
            "preprocessors": {
                key: value.to_dict()
                for key, value in sorted(features.preprocessors.items())
            },
            "provenance": {
                key: {
                    "source_hash": value.source_hash,
                    "feature_order": list(value.feature_order),
                    "fit_years": list(features.preprocessors[key].fit_years),
                    "fit_row_count": features.preprocessors[key].fit_row_count,
                    "preprocessor_hash": features.preprocessors[key].fingerprint,
                }
                for key, value in sorted(features.provenance.items())
            },
            "source_hashes": {
                key: value.source_hash
                for key, value in sorted(features.provenance.items())
            },
            "production_eligible": self.production_eligible,
            "test_fixture": not self.production_eligible,
        }

    def _validate_teacher_origin_inventory(
        self,
        *,
        scope: FinalTrainingCapability,
        teacher: pd.DataFrame,
    ) -> None:
        """Distinguish causal-mask absence from a truncated immutable teacher."""
        if self.test_contract is not None:
            return
        required = {
            "causal_training_mask_cutoff",
            "causal_training_mask_hash",
        }
        if not required <= set(teacher):
            raise ArtifactError("Production teacher lacks causal-mask provenance.")
        from Scientific_Protocol.scoped_data import ScopedRepository

        repository = ScopedRepository(self.graph_dir, max_allowed_year=2018)
        keys = ["target_year", "source_idx", "destination_idx"]
        for target_year, group in teacher.groupby("target_year", sort=True):
            year = int(target_year)
            if year not in scope.years or year - 1 < min(scope.years):
                raise ArtifactError("Teacher target year is outside final historical scope.")
            mask = repository.load_causal_mask("training", year - 1).astype(bool)
            target_index = scope.years.index(year)
            expected = (
                mask
                & np.isfinite(scope.finite_state[target_index - 1])
                & (scope.finite_state[target_index - 1] >= 0)
            )
            rows, columns = np.where(expected)
            expected_keys = pd.DataFrame(
                {
                    "target_year": np.full(len(rows), year, dtype=np.int64),
                    "source_idx": rows,
                    "destination_idx": columns,
                }
            )
            actual_keys = group[keys].astype(np.int64).sort_values(keys).reset_index(drop=True)
            if not actual_keys.equals(expected_keys.sort_values(keys).reset_index(drop=True)):
                raise ArtifactError(
                    f"Teacher inventory is incomplete or non-causal for target year {year}."
                )
            if (
                set(group["causal_training_mask_cutoff"].astype(int)) != {year - 1}
                or set(group["causal_training_mask_hash"].astype(str))
                != {sha256_array(mask)}
            ):
                raise ArtifactError("Teacher causal-mask provenance differs from graph artifacts.")

    def validate_production_boundary(
        self,
        scope: FinalTrainingCapability,
    ) -> dict[str, Any]:
        """Validate final feature coverage and construct each selected model.

        Args:
            scope: Final training capability defining the permitted rows.

        Returns:
            Read-only report with feature contracts, concat geometry, and
            teacher coverage counts.

        Raises:
            ArtifactError: If construction, keyed rows or teacher coverage fail.
        """
        features = self.feature_bundle(scope)
        params_a = self.selected["tower_a"].parameters
        params_b = self.selected["tower_b"].parameters
        params_c = self.selected["tower_c"].parameters
        snapshots = features.tower_a_snapshots
        tower_a = ResidualGATEncoder(
            int(snapshots[0].x.shape[1]), int(params_a["hidden_dim"]),
            int(params_a["output_dim"]), num_layers=int(params_a["layers"]),
            heads=int(params_a["gat_heads"]), dropout=float(params_a["dropout"]),
            alpha=float(params_a["residual_alpha"]),
            edge_dim=int(snapshots[0].edge_attr.shape[1]), device="cpu",
        )
        tower_b = NodeExpertNetwork(
            features.tower_b["x_econ"].shape[-1],
            features.tower_b["x_conf"].shape[-1],
            features.tower_b["x_soc"].shape[-1],
            hidden_econ=int(params_b["economic_hidden_dim"]),
            hidden_conf=int(params_b["conflict_hidden_dim"]),
            hidden_soc=int(params_b["social_hidden_dim"]),
            dropout=float(params_b["dropout"]),
        )
        tower_c = EdgeExpertNetwork(
            features.tower_c_static.shape[-1],
            features.tower_c_dynamic.shape[-1],
            int(params_c["hidden_dim"]), int(params_c["sequence_length"]),
            dropout=float(params_c["dropout"]),
        )
        if int(params_b["sequence_length"]) > len(features.years) or int(
            params_c["sequence_length"]
        ) > len(features.years):
            raise ArtifactError("Selected Tower sequence exceeds available history.")
        states = {
            "tower_a": tower_a.state_dict(),
            "tower_b": tower_b.state_dict(),
            "tower_c": tower_c.state_dict(),
        }
        bundle_hash = sha256_json({
            "seed": 101,
            "selected_config_hashes": {
                family: self.selected[family].selected_parameters_hash
                for family in ("tower_a", "tower_b", "tower_c")
            },
            "state_hashes": {
                family: checkpoint_hash(state)
                for family, state in states.items()
            },
        })
        bundle = {
            "bundle_hash": bundle_hash, "seed": 101, "states": states,
            "configs": {
                "tower_a": dict(params_a), "tower_b": dict(params_b),
                "tower_c": dict(params_c),
            },
        }
        fusion = build_fusion_model(
            selected=self.selected["fusion_shared"], features=features,
            tower_bundle=bundle, condition="rolling", device="cpu",
        )
        rows = materialize_fusion_rows(
            model=fusion, features=features, device="cpu",
        )
        keys = ["target_year", "source_idx", "destination_idx"]
        key_frame = pd.DataFrame({key: rows[key] for key in keys})
        if key_frame.duplicated(keys).any():
            raise ArtifactError("Final Fusion row-key inventory is not unique.")
        teacher, _ = self._teacher_ledger()
        self._validate_teacher_origin_inventory(scope=scope, teacher=teacher)
        joined_teacher = join_teacher_rows(
            key_frame,
            teacher,
            missing_key_policy=(
                "error" if self.test_contract is not None else "unavailable"
            ),
        )
        teacher_available = joined_teacher["available_mask"].astype(bool)
        fusion_params = self.selected["fusion_shared"].parameters
        return {
            "final_feature_hash": features.feature_hash,
            "family_feature_contracts": {
                key: dict(value)
                for key, value in features.feature_contracts.items()
            },
            "model_construction_status": {
                "tower_a": type(tower_a).__name__,
                "tower_b": type(tower_b).__name__,
                "tower_c": type(tower_c).__name__,
                "fusion": type(fusion).__name__,
                "status": "validated",
            },
            "fusion_geometry": {
                key: fusion_params[key] for key in (
                    "head_geometry", "head_1", "head_2", "head_dropout",
                    "tower_a_lr", "tower_b_lr", "tower_c_lr", "fusion_lr",
                    "weight_decay", "cagrad_alpha",
                    "auxiliary_absolute_log_coefficient", "kd_coefficient",
                    "burn_in_epochs",
                )
            },
            "fusion_architecture": "plain_concatenation",
            "fusion_row_count": len(key_frame),
            "fusion_row_key_hash": sha256_json(
                key_frame.astype(int).to_dict(orient="list")
            ),
            "teacher_coverage": {
                "intended_row_count": len(key_frame),
                "matched_row_count": int(joined_teacher["_teacher_key_present"].sum()),
                "structurally_absent_row_count": int(
                    (~joined_teacher["_teacher_key_present"].astype(bool)).sum()
                ),
                "available_row_count": int(teacher_available.sum()),
                "unavailable_row_count": int((~teacher_available).sum()),
            },
        }

    def _provenance(
        self, scope: FinalTrainingCapability, family: str,
    ) -> dict[str, Any]:
        features = self.feature_bundle(scope)
        if not self.plan2_source_tree_hash:
            if self.test_contract is None:
                raise ArtifactError("Plan-2 source-tree hash was not bound to backend.")
            self.plan2_source_tree_hash = "fixture_smoke"
        source_hashes = {
            key: value.source_hash for key, value in features.provenance.items()
        }
        source_hashes["plan2_source_tree"] = self.plan2_source_tree_hash
        if getattr(self.plan1, "plan1_source_tree_hash", None):
            source_hashes["plan1_source_tree"] = self.plan1.plan1_source_tree_hash
        return {
            "scope_eligible_row_count": scope.training_row_count,
            # Compatibility alias for fixture-only callers. Production
            # manifests use the two explicit count fields.
            "training_row_count": scope.training_row_count,
            "source_hashes": source_hashes,
            "data_hashes": {
                "final_scope": scope.data_hash,
                "final_features": features.feature_hash,
            },
            "node_order_hash": scope.node_order_hash,
            "preprocessor_hash": features.feature_hash,
            "mask_hash": scope.training_mask_hash,
            "feature_contract": dict(features.feature_contracts[family]),
            "test_fixture": not self.production_eligible,
        }

    def _tower_budget(
        self, selected: FinalSelectedConfiguration, requested: int,
    ) -> int:
        locked = selected.budget_for()
        if int(requested) != locked:
            raise ArtifactError("Orchestrator supplied a non-locked Tower budget.")
        return (
            locked if self.test_contract is None
            else int(self.test_contract.tower_epochs)
        )

    def train_tower(
        self,
        *,
        family: str,
        seed: int,
        selected_config: FinalSelectedConfiguration,
        epoch_budget: int,
        scope: FinalTrainingCapability,
        checkpoint_path: Path,
        manifest_path: Path,
        device: str,
    ) -> Mapping[str, Any]:
        if selected_config is not self.selected.get(family):
            raise ArtifactError("Backend received an unrecognized typed selection.")
        budget = self._tower_budget(selected_config, epoch_budget)
        common = {
            "seed": seed, "selected": selected_config,
            "features": self.feature_bundle(scope), "epoch_budget": budget,
            "checkpoint_path": checkpoint_path, "manifest_path": manifest_path,
            "provenance": self._provenance(scope, family), "device": device,
        }
        if family == "tower_a":
            return train_final_tower_a(**common).manifest
        if family == "tower_b":
            return train_final_tower_b(**common).manifest
        if family == "tower_c":
            return train_final_tower_c(scope=scope, **common).manifest
        raise ArtifactError(f"Unsupported final Tower family: {family}.")

    def materialize_tower_bundle(
        self, *, seed: int, tower_bundle: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        if int(tower_bundle.get("seed", -1)) != int(seed):
            raise ArtifactError("Cross-seed TowerStateBundle substitution.")
        if tower_bundle.get("bundle_hash") is None:
            raise ArtifactError("TowerStateBundle hash is missing.")
        expected_hashes = {
            family: self.selected[family].selected_parameters_hash
            for family in ("tower_a", "tower_b", "tower_c")
        }
        if tower_bundle.get("selected_config_hashes") != expected_hashes:
            raise ArtifactError("TowerStateBundle selected-parameter hashes differ.")
        features = self._features
        if features is None:
            raise ArtifactError("Final feature bundle must exist before tower materialization.")
        states: dict[str, Mapping[str, Any]] = {}
        configs: dict[str, Mapping[str, Any]] = {}
        records = tower_bundle.get("tower_records", {})
        for family in ("tower_a", "tower_b", "tower_c"):
            record = records.get(family, {})
            checkpoint = self.layout.owned_weights_path(record["checkpoint_path"])
            manifest = self.layout.owned_results_path(record["manifest_path"])
            if sha256_file(checkpoint) != record.get("checkpoint_sha256"):
                raise ArtifactError(f"{family} checkpoint hash differs from bundle.")
            if sha256_file(manifest) != record.get("manifest_sha256"):
                raise ArtifactError(f"{family} manifest hash differs from bundle.")
            params = self.selected[family].parameters
            if family == "tower_a":
                snapshots = features.tower_a_snapshots
                model = ResidualGATEncoder(
                    int(snapshots[0].x.shape[1]), int(params["hidden_dim"]),
                    int(params["output_dim"]), num_layers=int(params["layers"]),
                    heads=int(params["gat_heads"]), dropout=float(params["dropout"]),
                    alpha=float(params["residual_alpha"]),
                    edge_dim=int(snapshots[0].edge_attr.shape[1]), device="cpu",
                )
            elif family == "tower_b":
                model = NodeExpertNetwork(
                    features.tower_b["x_econ"].shape[-1],
                    features.tower_b["x_conf"].shape[-1],
                    features.tower_b["x_soc"].shape[-1],
                    hidden_econ=int(params["economic_hidden_dim"]),
                    hidden_conf=int(params["conflict_hidden_dim"]),
                    hidden_soc=int(params["social_hidden_dim"]),
                    dropout=float(params["dropout"]),
                )
            else:
                model = EdgeExpertNetwork(
                    features.tower_c_static.shape[-1],
                    features.tower_c_dynamic.shape[-1],
                    int(params["hidden_dim"]), int(params["sequence_length"]),
                    dropout=float(params["dropout"]),
                )
            strict_load(model, checkpoint, expected_hash=record["checkpoint_sha256"])
            states[family] = load_model(checkpoint)
            configs[family] = dict(params)
        materialized = {
            "schema_version": "scientific_final_materialized_tower_bundle_v1",
            "bundle_hash": str(tower_bundle["bundle_hash"]),
            "seed": int(seed), "states": states, "configs": configs,
            "tower_records": records,
        }
        self._materialized_by_seed[seed] = materialized
        return materialized

    def build_initialization(
        self,
        *,
        seed: int,
        selected_config: FinalSelectedConfiguration,
        tower_bundle: Mapping[str, Any],
        scope: FinalTrainingCapability,
        initialization_root: Path,
        device: str,
    ) -> Mapping[str, Any]:
        del initialization_root
        materialized = self.materialize_tower_bundle(
            seed=seed, tower_bundle=tower_bundle,
        )
        test = self.test_contract
        record, rows = build_final_fusion_initialization(
            seed=seed, selected=selected_config,
            features=self.feature_bundle(scope), tower_bundle=materialized,
            device=device,
            rolling_post_epochs=None if test is None else test.post_burn_in_epochs,
            rf_distill_post_epochs=None if test is None else test.post_burn_in_epochs,
            test_burn_in_epochs=None if test is None else test.burn_in_epochs,
        )
        if test is not None and len(rows["true_log"]) > test.max_fusion_rows:
            selected_rows = slice(0, test.max_fusion_rows)
            rows = {key: value[selected_rows] for key, value in rows.items()}
            # Rebuild plans/state against the bounded inventory.
            record, _ = build_final_fusion_initialization(
                seed=seed, selected=selected_config,
                features=self.feature_bundle(scope), tower_bundle=materialized,
                device=device,
                rolling_post_epochs=test.post_burn_in_epochs,
                rf_distill_post_epochs=test.post_burn_in_epochs,
                test_burn_in_epochs=test.burn_in_epochs,
            )
            from Training.final_trainers.fusion import build_replay_plans
            sampler, randomness = build_replay_plans(
                sample_count=len(rows["true_log"]),
                burn_in_epochs=test.burn_in_epochs,
                rolling_post_epochs=test.post_burn_in_epochs,
                rf_distill_post_epochs=test.post_burn_in_epochs,
                seed=seed,
            )
            record = build_initialization_record(
                seed=seed, state=record["state"],
                tower_bundle_hash=materialized["bundle_hash"],
                sampler_plan=sampler, randomness_plan=randomness,
                lineage_namespace="scientific_final_fixture_smoke_v1",
            )
        self._rows_by_seed[seed] = rows
        return record

    def _rows(self, seed: int) -> Mapping[str, Any]:
        try:
            return self._rows_by_seed[seed]
        except KeyError as exc:
            raise ArtifactError("Fusion rows were not materialized for this seed.") from exc

    def restore_initialization_context(
        self,
        *,
        seed: int,
        tower_bundle: Mapping[str, Any],
        scope: FinalTrainingCapability,
        initialization: Mapping[str, Any],
        device: str,
    ) -> None:
        materialized = self.materialize_tower_bundle(
            seed=seed, tower_bundle=tower_bundle,
        )
        model = build_fusion_model(
            selected=self.selected["fusion_shared"],
            features=self.feature_bundle(scope), tower_bundle=materialized,
            condition="rolling", device=device,
        )
        rows = materialize_fusion_rows(
            model=model, features=self.feature_bundle(scope), device=device,
        )
        if self.test_contract is not None:
            rows = {
                key: value[:self.test_contract.max_fusion_rows]
                for key, value in rows.items()
            }
        if int(initialization["sampler_plan"]["sample_count"]) != len(rows["true_log"]):
            raise ArtifactError("Existing initialization inventory differs from final features.")
        self._rows_by_seed[seed] = rows

    def _fusion_budget(
        self, selected: FinalSelectedConfiguration, condition: str,
    ) -> int:
        locked = selected.budget_for(condition)
        return (
            locked if self.test_contract is None
            else self.test_contract.post_burn_in_epochs
        )

    def train_rolling(
        self,
        *,
        seed: int,
        selected_config: FinalSelectedConfiguration,
        initialization: Mapping[str, Any],
        tower_bundle: Mapping[str, Any],
        scope: FinalTrainingCapability,
        checkpoint_path: Path,
        manifest_path: Path,
        device: str,
    ) -> Mapping[str, Any]:
        materialized = self._materialized_by_seed[seed]
        return train_final_fusion_condition(
            condition="rolling", seed=seed, selected=selected_config,
            initialization=initialization, tower_bundle=materialized,
            features=self.feature_bundle(scope), rows=self._rows(seed),
            epoch_budget=self._fusion_budget(selected_config, "rolling"),
            checkpoint_path=checkpoint_path, manifest_path=manifest_path,
            provenance=self._provenance(scope, "fusion"), device=device,
            test_burn_in_epochs=(
                None if self.test_contract is None
                else self.test_contract.burn_in_epochs
            ),
        ).manifest

    def _teacher_ledger(self) -> tuple[pd.DataFrame, str]:
        if self._teacher is None:
            rf_hash = self.selected["random_forest"].selected_parameters_hash
            frame = validate_teacher_ledger(
                self.plan1.teacher_root, selected_rf_config_hash=rf_hash,
            )
            data_path = self.plan1.teacher_root / "teacher_predictions.parquet"
            digest = sha256_file(data_path)
            if digest != self.plan1.teacher_ledger_hash:
                raise ArtifactError("RF teacher ledger differs from Plan-1 intake.")
            self._teacher = frame, digest
        return self._teacher

    def train_rf_distill(
        self,
        *,
        seed: int,
        selected_config: FinalSelectedConfiguration,
        initialization: Mapping[str, Any],
        tower_bundle: Mapping[str, Any],
        scope: FinalTrainingCapability,
        teacher_root: Path,
        checkpoint_path: Path,
        manifest_path: Path,
        device: str,
    ) -> Mapping[str, Any]:
        if Path(teacher_root).resolve() != self.plan1.teacher_root:
            raise ArtifactError("RF-distillation received a different teacher root.")
        frame, digest = self._teacher_ledger()
        return train_final_fusion_condition(
            condition="rf_distill", seed=seed, selected=selected_config,
            initialization=initialization,
            tower_bundle=self._materialized_by_seed[seed],
            features=self.feature_bundle(scope), rows=self._rows(seed),
            epoch_budget=self._fusion_budget(selected_config, "rf_distill"),
            checkpoint_path=checkpoint_path, manifest_path=manifest_path,
            provenance=self._provenance(scope, "fusion"), device=device,
            teacher_frame=frame, teacher_hash=digest,
            selected_rf_config_hash=self.selected[
                "random_forest"
            ].selected_parameters_hash,
            test_burn_in_epochs=(
                None if self.test_contract is None
                else self.test_contract.burn_in_epochs
            ),
        ).manifest
