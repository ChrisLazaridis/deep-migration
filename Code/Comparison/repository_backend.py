"""Concrete repository-backed Plan-3 comparison-training orchestration."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from Scientific_Protocol.artifacts import (
    ArtifactError,
    atomic_write_json,
    sha256_file,
    sha256_json,
    utc_now,
)
from Scientific_Protocol.final_scope import build_final_scope
from Scientific_Protocol.model_io import completion_path_for_manifest
from Training.run_final_training import resolve_final_device

from .contracts import FINAL_SEEDS, MINAKAWA_FAMILIES
from .features import ComparisonFeatureBundle, build_comparison_features
from .intake import SelectedComparisonConfiguration, ValidatedPlan3Inputs
from .io import publish_unit_manifest, validate_unit_manifest
from .paths import ComparisonRunLayout
from .registry import (
    build_stage_registry,
    model_entry_from_manifest,
    publish_stage_registry,
    validate_stage_registry,
)
from .trainers import (
    train_gm_large,
    train_minakawa,
    train_random_forest,
    validate_gm_large_construction,
    validate_minakawa_construction,
    validate_random_forest_construction,
)


@dataclass(frozen=True)
class ComparisonPreflight:
    scope: Any
    features: ComparisonFeatureBundle
    device: Any
    intake_identity: Mapping[str, Any]
    construction: Mapping[str, Any]
    boundary_payload: Mapping[str, Any]
    boundary_hash: str


class RepositoryComparisonBackend:
    """The only production comparison backend; contains no outer-test capability."""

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

    def prepare(self) -> tuple[Any, ComparisonFeatureBundle]:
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
            raise ArtifactError("Plan-3 graph scope differs from the completed Plan-2 run.")
        features = build_comparison_features(scope)
        return scope, features

    def _complete_preflight(
        self, requested_device: str, *, n_jobs: int = 1
    ) -> ComparisonPreflight:
        """Execute the complete constructor boundary before any output exists."""
        intake_identity = self.intake.identity_payload()
        if (
            intake_identity.get("production_eligible") is not True
            or intake_identity.get("test_fixture") is True
            or intake_identity.get("outer_test_accessed") is not False
        ):
            raise ArtifactError("Plan-3 comparison intake is not production eligible.")
        scope, features = self.prepare()
        device = resolve_final_device(requested_device)
        selected_hashes = {}
        selected_budgets = {}
        for family, selected in sorted(self.intake.selected.items()):
            normalized = SelectedComparisonConfiguration.from_record(
                family,
                {
                    "selected_parameters": dict(selected.parameters),
                    "final_epoch_budget": selected.epoch_budget,
                    "selected_artifact_path": selected.artifact_path,
                    "selected_artifact_sha256": selected.artifact_hash,
                    "model_interface_version": selected.model_interface_version,
                    "production_eligible": True,
                    "test_fixture": False,
                },
            )
            normalized_hash = sha256_json(dict(selected.parameters))
            if (
                normalized_hash != selected.parameters_hash
                or normalized.parameters_hash != selected.parameters_hash
                or normalized.epoch_budget != selected.epoch_budget
            ):
                raise ArtifactError(f"{family} selected parameter normalization changed.")
            selected_hashes[family] = normalized_hash
            selected_budgets[family] = selected.epoch_budget
        construction = {
            family: validate_minakawa_construction(
                family=family,
                selected=self.intake.selected[family],
                features=features,
                scope=scope,
            )
            for family in MINAKAWA_FAMILIES
        }
        construction["random_forest"] = validate_random_forest_construction(
            self.intake.selected["random_forest"], features, n_jobs=n_jobs
        )
        construction["gm_large"] = validate_gm_large_construction(features)
        boundary_payload = {
            "schema_version": "scientific_comparison_boundary_v1",
            "scope_hashes": {
                "node_order": scope.node_order_hash,
                "data": scope.data_hash,
                "training_mask": scope.training_mask_hash,
                "reporting_mask": scope.reporting_mask_hash,
                "inference_universe": scope.inference_universe_hash,
            },
            "comparison_feature_hash": features.feature_hash,
            "comparison_feature_contract_hash": sha256_json(features.contracts),
            "family_native_inventory": {
                family: {
                    "batch_count": int(construction[family]["batch_count"]),
                    "row_count": int(construction[family]["row_count"]),
                }
                for family in MINAKAWA_FAMILIES
            }
            | {
                "random_forest": {
                    "row_count": int(construction["random_forest"]["row_count"]),
                    "feature_count": int(
                        construction["random_forest"]["feature_count"]
                    ),
                },
                "gm_large": {
                    "row_count": int(construction["gm_large"]["row_count"]),
                    "feature_count": int(construction["gm_large"]["feature_count"]),
                },
            },
            "selected_parameter_hashes": selected_hashes,
            "selected_epoch_budgets": selected_budgets,
            "model_construction": {
                family: {
                    "parameter_count": int(construction[family]["parameter_count"]),
                    "node_dim": int(construction[family]["node_dim"]),
                    "edge_dim": int(construction[family]["edge_dim"]),
                }
                for family in MINAKAWA_FAMILIES
            },
            "rf_estimator_parameters": dict(
                construction["random_forest"]["estimator_parameters"]
            ),
            "gm_design_dimensions": {
                "row_count": int(construction["gm_large"]["row_count"]),
                "feature_count": int(construction["gm_large"]["feature_count"]),
            },
            "gm_design_column_hash": construction["gm_large"][
                "design_column_hash"
            ],
            "device_compatibility": device.compatibility_identity(),
            "outer_test_access_assertion": False,
        }
        return ComparisonPreflight(
            scope=scope,
            features=features,
            device=device,
            intake_identity=intake_identity,
            construction=construction,
            boundary_payload=boundary_payload,
            boundary_hash=sha256_json(boundary_payload),
        )

    def validate_only(
        self, *, requested_device: str, n_jobs: int = 1
    ) -> dict[str, Any]:
        preflight = self._complete_preflight(requested_device, n_jobs=n_jobs)
        scope = preflight.scope
        features = preflight.features
        return {
            "schema_version": "scientific_comparison_validation_v1",
            "comparison_run_id": self.layout.comparison_run_id,
            "intake_identity": dict(preflight.intake_identity),
            "scope": {
                "cutoff_year": scope.cutoff_year,
                "training_year_range": [scope.years[0], scope.years[-1]],
                "training_row_count": scope.training_row_count,
                "data_hash": scope.data_hash,
                "node_order_hash": scope.node_order_hash,
            },
            "comparison_feature_hash": features.feature_hash,
            "comparison_feature_contracts": dict(features.contracts),
            "device_compatibility": preflight.device.compatibility_identity(),
            "model_construction_diagnostics": dict(preflight.construction),
            "comparison_boundary_payload": dict(preflight.boundary_payload),
            "comparison_boundary_hash": preflight.boundary_hash,
            "device_metadata": preflight.device.to_dict(),
            "fit_inventory": {
                "stochastic": 20,
                "deterministic": 1,
                "minakawa_families": list(MINAKAWA_FAMILIES),
                "seeds": list(FINAL_SEEDS),
            },
            "outer_test_accessed": False,
            "production_eligible": True,
            "test_fixture": False,
            "output_created": False,
        }

    def _run_identity(
        self,
        *,
        preflight: ComparisonPreflight,
    ) -> dict[str, Any]:
        return {
            **dict(preflight.intake_identity),
            "comparison_run_id": self.layout.comparison_run_id,
            "comparison_feature_hash": preflight.features.feature_hash,
            "comparison_feature_contract_hash": sha256_json(
                preflight.features.contracts
            ),
            "scope_hashes": dict(preflight.boundary_payload["scope_hashes"]),
            "device_compatibility": preflight.device.compatibility_identity(),
            "comparison_boundary_payload": dict(preflight.boundary_payload),
            "comparison_boundary_hash": preflight.boundary_hash,
        }

    def _write_or_validate_manifest(
        self, payload: Mapping[str, Any]
    ) -> None:
        path = self.layout.run_manifest
        if path.exists():
            try:
                existing = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ArtifactError(f"Malformed comparison run manifest: {exc}") from exc
            stable_existing = {
                key: value
                for key, value in existing.items()
                if key != "created_at_utc"
            }
            stable_requested = {
                key: value
                for key, value in dict(payload).items()
                if key != "created_at_utc"
            }
            if stable_existing != stable_requested:
                raise ArtifactError("Existing comparison run identity differs.")
            return
        atomic_write_json(path, dict(payload))

    def _write_or_validate_features(
        self, features: ComparisonFeatureBundle
    ) -> None:
        payload = {
            "schema_version": "scientific_comparison_feature_bundle_v1",
            "cutoff_year": 2018,
            "years": list(features.years),
            "node_labels": list(features.node_labels),
            "feature_hash": features.feature_hash,
            "contracts": dict(features.contracts),
            "preprocessors": {
                name: preprocessor.to_dict()
                for name, preprocessor in sorted(
                    features.minakawa_preprocessors.items()
                )
            },
            "production_eligible": True,
            "evaluation_eligible": True,
            "test_fixture": False,
            "outer_test_accessed": False,
        }
        path = self.layout.feature_manifest
        if path.exists():
            try:
                existing = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ArtifactError(f"Malformed comparison feature manifest: {exc}") from exc
            if existing != payload:
                raise ArtifactError("Existing comparison feature contract differs.")
        else:
            atomic_write_json(path, payload)

    @staticmethod
    def _completed_or_absent(
        *, checkpoint: Path, manifest: Path, log: Path
    ) -> bool:
        marker = completion_path_for_manifest(manifest)
        present = (
            checkpoint.exists(),
            manifest.exists(),
            marker.exists(),
            log.exists(),
        )
        if any(present) and not all(present):
            raise ArtifactError(
                f"Comparison unit is partially present; refusing overwrite: {manifest}"
            )
        return all(present)

    def _train_or_resume(
        self,
        *,
        family: str,
        seed: int | None,
        scope: Any,
        features: ComparisonFeatureBundle,
        device: str,
        run_identity_hash: str,
        n_jobs: int,
    ) -> dict[str, Any]:
        checkpoint = self.layout.comparison_checkpoint(family, seed)
        manifest_path = self.layout.comparison_manifest(family, seed)
        log_path = self.layout.comparison_log(family, seed)
        expected = {
            "family": family,
            "condition": "comparison" if family == "gm_large" else "final",
            "seed": seed,
            "feature_hash": features.feature_hash,
            "run_identity_hash": run_identity_hash,
            "production_eligible": True,
            "test_fixture": False,
        }
        if self._completed_or_absent(
            checkpoint=checkpoint, manifest=manifest_path, log=log_path
        ):
            payload = validate_unit_manifest(
                checkpoint_path=checkpoint,
                manifest_path=manifest_path,
                expected=expected,
            )
            if (
                payload.get("training_log_sha256") != sha256_file(log_path)
                or payload.get("completion_status") != "completed"
            ):
                raise ArtifactError("Completed comparison unit has a corrupt training log.")
            return payload
        if family in MINAKAWA_FAMILIES:
            payload = train_minakawa(
                family=family,
                seed=int(seed),
                selected=self.intake.selected[family],
                features=features,
                scope=scope,
                checkpoint_path=checkpoint,
                log_path=log_path,
                device=device,
                run_identity_hash=run_identity_hash,
            )
        elif family == "random_forest":
            payload = train_random_forest(
                seed=int(seed),
                selected=self.intake.selected["random_forest"],
                features=features,
                checkpoint_path=checkpoint,
                log_path=log_path,
                run_identity_hash=run_identity_hash,
                n_jobs=n_jobs,
            )
        elif family == "gm_large":
            payload = train_gm_large(
                features=features,
                checkpoint_path=checkpoint,
                log_path=log_path,
                run_identity_hash=run_identity_hash,
            )
        else:
            raise ArtifactError(f"Unknown comparison family: {family}.")
        payload = {
            **payload,
            "checkpoint_path": checkpoint.relative_to(
                self.layout.weights_root
            ).as_posix(),
            "training_log_path": log_path.relative_to(
                self.layout.results_root
            ).as_posix(),
        }
        return publish_unit_manifest(
            checkpoint_path=checkpoint,
            manifest_path=manifest_path,
            manifest=payload,
        )

    def run(
        self,
        *,
        requested_device: str,
        n_jobs: int = 1,
    ) -> dict[str, Any]:
        """Run/resume all 21 comparison fits; publish the stage registry last."""
        # All upstream validation, graph reads, feature materialization, and
        # device validation happen before any output root is allocated.
        preflight = self._complete_preflight(requested_device, n_jobs=n_jobs)
        scope = preflight.scope
        features = preflight.features
        device = preflight.device
        identity = self._run_identity(preflight=preflight)
        identity_hash = sha256_json(identity)
        manifest = {
            "schema_version": "scientific_comparison_run_manifest_v1",
            "protocol_version": "scientific_comparisons_v1",
            "comparison_run_id": self.layout.comparison_run_id,
            "identity": identity,
            "run_identity_hash": identity_hash,
            "comparison_boundary_payload": dict(preflight.boundary_payload),
            "comparison_boundary_hash": preflight.boundary_hash,
            "device_metadata": device.to_dict(),
            "roster_frozen_before_test": True,
            "cutoff_year": 2018,
            "test_access": "forbidden",
            "outer_test_accessed": False,
            "production_eligible": True,
            "evaluation_eligible": False,
            "test_fixture": False,
            "created_at_utc": utc_now(),
        }
        if self.layout.stage_registry.exists() or self.layout.stage_completion.exists():
            existing = validate_stage_registry(self.layout, require_files=True)
            if existing.get("run_identity_hash") != identity_hash:
                raise ArtifactError("Completed comparison stage has a different run identity.")
            return existing
        self.layout.results_root.mkdir(parents=True, exist_ok=True)
        self.layout.weights_root.mkdir(parents=True, exist_ok=True)
        self._write_or_validate_manifest(manifest)
        self._write_or_validate_features(features)
        manifests: list[dict[str, Any]] = []
        for family in MINAKAWA_FAMILIES:
            for seed in FINAL_SEEDS:
                manifests.append(
                    self._train_or_resume(
                        family=family,
                        seed=seed,
                        scope=scope,
                        features=features,
                        device=device.resolved_device,
                        run_identity_hash=identity_hash,
                        n_jobs=n_jobs,
                    )
                )
        for seed in FINAL_SEEDS:
            manifests.append(
                self._train_or_resume(
                    family="random_forest",
                    seed=seed,
                    scope=scope,
                    features=features,
                    device=device.resolved_device,
                    run_identity_hash=identity_hash,
                    n_jobs=n_jobs,
                )
            )
        manifests.append(
            self._train_or_resume(
                family="gm_large",
                seed=None,
                scope=scope,
                features=features,
                device=device.resolved_device,
                run_identity_hash=identity_hash,
                n_jobs=n_jobs,
            )
        )
        entries = []
        for payload in manifests:
            family = str(payload["family"])
            seed = payload.get("seed")
            entries.append(
                model_entry_from_manifest(
                    manifest=payload,
                    checkpoint_path=self.layout.comparison_checkpoint(family, seed),
                    manifest_path=self.layout.comparison_manifest(family, seed),
                    log_path=self.layout.comparison_log(family, seed),
                    layout=self.layout,
                )
            )
        registry = build_stage_registry(
            comparison_run_id=self.layout.comparison_run_id,
            run_identity_hash=identity_hash,
            intake_identity=self.intake.identity_payload(),
            comparison_feature_manifest={
                "path": self.layout.feature_manifest.relative_to(
                    self.layout.results_root
                ).as_posix(),
                "sha256": sha256_file(self.layout.feature_manifest),
                "feature_hash": features.feature_hash,
            },
            comparison_boundary_payload=preflight.boundary_payload,
            comparison_boundary_hash=preflight.boundary_hash,
            entries=entries,
        )
        return publish_stage_registry(self.layout, registry)
