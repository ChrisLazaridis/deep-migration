"""Bounded end-to-end Plan-3 artifact-chain smoke using repository models.

The smoke is deliberately non-production. It trains a tiny concrete model
inventory, reloads those exact checkpoints through ``FrozenAdapterFactory``,
and passes their predictions through the real sequential evaluator/finalizer.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

from Models.tower_a import ResidualGATEncoder
from Models.tower_b import NodeExpertNetwork
from Models.tower_c import EdgeExpertNetwork
from Scientific_Protocol.artifacts import (
    ArtifactError,
    atomic_write_json,
    sha256_array,
    sha256_file,
    sha256_json,
)
from Scientific_Protocol.constants import MODEL_INTERFACE_VERSION
from Scientific_Protocol.features import FeatureProvenance
from Scientific_Protocol.final_config import FinalSelectedConfiguration
from Scientific_Protocol.final_features import FinalFeatureBundle
from Scientific_Protocol.final_paths import FinalRunLayout
from Scientific_Protocol.model_io import (
    load_model,
    strict_load_final_fusion_state,
    write_model,
)
from Scientific_Protocol.plan3_dependencies import (
    build_plan3_code_dependency_manifest,
    build_production_local_import_closure,
)
from Scientific_Protocol.preprocessing import FittedPreprocessorBundle
from Temporal_Evaluation import GraphArtifacts, SequentialState
from Training.final_trainers.fusion import (
    build_final_fusion_initialization,
    build_fusion_model,
    train_final_fusion_condition,
)

from Comparison.features import ComparisonFeatureBundle, GM_BASE_COLUMNS
from Comparison.intake import SelectedComparisonConfiguration
from Comparison.io import (
    atomic_parquet_write,
    joblib_load_checked,
    publish_registry,
)
from Comparison.paths import ComparisonRunLayout
from Comparison.trainers.gm_large import train_gm_large
from Comparison.trainers.minakawa import train_minakawa
from Comparison.trainers.random_forest import train_random_forest

from .aggregation import aggregate_seed_metrics
from .comparisons import build_unpaired_comparisons, paired_bootstrap
from .contracts import AdapterCapability, ModelDescriptor, PredictionRequest
from .fixtures import (
    fixture_status,
    synthetic_graph_artifacts,
    validate_fixture_upstream,
    write_fixture_upstream,
)
from .frozen_adapters import FrozenAdapterFactory, FusionFrozenAdapter
from .frozen_features import FrozenFeatureProvider
from .metrics import calculate_model_results
from .paths import EvaluationRunLayout
from .registry import (
    artifact_record,
    build_evaluation_registry,
    publish_evaluation_registry,
    validate_evaluation_registry,
)
from .reporting import generate_plots, generate_tables
from .sequential_engine import run_frozen_model, validate_ledger_parity


SMOKE_SCHEMA = "scientific_plan3_integrated_artifact_smoke_v2"
TRAINING_YEARS = tuple(range(1995, 2019))
EVALUATION_CALENDAR = tuple(range(2095, 2104))
TARGET_YEARS = (2101, 2102, 2103)
SEED = 101
EXERCISED_PRODUCTION_FILES = {
    "Comparison/trainers/minakawa.py",
    "Comparison/trainers/random_forest.py",
    "Comparison/trainers/gm_large.py",
    "Training/final_trainers/fusion.py",
    "Models/fusion_parliament.py",
    "Evaluation/frozen_adapters.py",
    "Evaluation/frozen_features.py",
    "Evaluation/sequential_engine.py",
    "Evaluation/metrics.py",
    "Evaluation/aggregation.py",
    "Evaluation/comparisons.py",
    "Evaluation/reporting.py",
    "Evaluation/registry.py",
}


def _status_record(value: Mapping[str, Any]) -> dict[str, Any]:
    return {**dict(value), **fixture_status()}


def _selected_comparison(family: str) -> SelectedComparisonConfiguration:
    common = {
        "encoder_layers": 1,
        "learning_rate": 0.001,
        "weight_decay": 1e-6,
        "dropout": 0.0,
        "feature_lag": 1,
        "mlp_depth": 3,
        "encoder_activation": "relu",
    }
    parameters = {
        "minakawa_ggae_gravity": {**common, "embedding_dim": 4},
        "random_forest": {
            "n_estimators": 1000,
            "criterion": "squared_error",
            "bootstrap": True,
            "max_depth": 8,
            "min_samples_leaf": 1,
            "min_samples_split": 2,
            "max_features": 1.0,
            "max_samples": 0.6,
        },
    }[family]
    return SelectedComparisonConfiguration(
        family=family,
        parameters=MappingProxyType(parameters),
        parameters_hash=sha256_json(parameters),
        record_hash=sha256_json({"fixture_selected_family": family}),
        artifact_path=f"fixture_selection/{family}.json",
        artifact_hash=sha256_json({"fixture_artifact": family}),
        epoch_budget=1 if family.startswith("minakawa_") else None,
        model_interface_version=MODEL_INTERFACE_VERSION,
    )


FINAL_PARAMETERS = {
    "tower_a": {
        "hidden_dim": 64,
        "output_dim": 16,
        "gat_heads": 4,
        "layers": 2,
        "dropout": 0.1,
        "residual_alpha": 0.15,
        "projector_dim": 128,
        "lr": 3e-4,
        "weight_decay": 1e-7,
        "augmentation_noise": 0.05,
        "edge_dropout": 0.05,
        "vicreg_similarity": 10.0,
        "vicreg_variance": 10.0,
        "vicreg_covariance": 1.0,
        "gradient_clip_norm": 1.0,
    },
    "tower_b": {
        "economic_hidden_dim": 4,
        "conflict_hidden_dim": 4,
        "social_hidden_dim": 4,
        "sequence_length": 3,
        "dropout": 0.0,
        "lr": 5e-5,
        "weight_decay": 1e-8,
        "batch_size": 2048,
        "gradient_clip_norm": 1.0,
    },
    "tower_c": {
        "hidden_dim": 16,
        "sequence_length": 5,
        "dropout": 0.1,
        "lr": 3e-4,
        "weight_decay": 1e-8,
        "batch_size": 2048,
        "shock_weight": 1.0,
        "reconstruction_weight": 0.05,
        "variance_weight": 0.5,
        "covariance_weight": 0.5,
    },
    "fusion_shared": {
        "gate_width": 8,
        "head_geometry": "64x32",
        "head_dropout": 0.1,
        "tower_a_lr": 1e-5,
        "tower_b_lr": 1e-5,
        "tower_c_lr": 1e-5,
        "fusion_lr": 3e-4,
        "beta_max": 0.1,
        "weight_decay": 1e-7,
        "cagrad_alpha": 0.2,
        "entropy_coefficient": 0.0,
        "auxiliary_absolute_log_coefficient": 0.03,
        "burn_in_epochs": 25,
        "kd_coefficient": 0.1,
    },
}


def _selected_final(family: str) -> FinalSelectedConfiguration:
    budget: int | Mapping[str, int] = (
        {"rolling": 1, "rf_distill": 1}
        if family == "fusion_shared"
        else 1
    )
    return FinalSelectedConfiguration.from_record(
        family,
        {
            "selected_parameters": FINAL_PARAMETERS[family],
            "final_epoch_budget": budget,
            "selected_artifact_path": f"fixture_selection/{family}.json",
            "selected_artifact_sha256": sha256_json(
                {"fixture_selection": family}
            ),
            "final_budget_derivation": {"fixture_reduced_budget": budget},
            "source_hashes": {"fixture_source": sha256_json(family)},
            "data_hashes": {"fixture_data": sha256_json({"family": family})},
            "fold_hash": sha256_json({"fixture_fold": family}),
            "model_interface_version": MODEL_INTERFACE_VERSION,
            # Typed constructors require a valid selected configuration. The
            # serialized fixture selection below is explicitly ineligible.
            "production_eligible": True,
        },
    )


def _fit_preprocessor(
    values: np.ndarray, name: str
) -> FittedPreprocessorBundle:
    array = np.asarray(values, dtype=np.float64)
    flat = array.reshape(-1, array.shape[-1])
    return FittedPreprocessorBundle.fit_training_only(
        flat,
        feature_names=[f"{name}_{index}" for index in range(array.shape[-1])],
        fit_years=TRAINING_YEARS,
    )


def _build_final_features() -> tuple[FinalFeatureBundle, dict[str, np.ndarray]]:
    rng = np.random.default_rng(9102)
    node_count = 4
    edge_index = torch.as_tensor(
        np.stack(np.where(~np.eye(node_count, dtype=bool))), dtype=torch.long
    )
    snapshots = []
    for year in TRAINING_YEARS:
        snapshots.append(
            Data(
                x=torch.as_tensor(
                    rng.normal(size=(node_count, 8)), dtype=torch.float32
                ),
                edge_index=edge_index,
                edge_attr=torch.as_tensor(
                    rng.normal(size=(edge_index.shape[1], 2)),
                    dtype=torch.float32,
                ),
                year=year,
            )
        )
    tower_b = {
        "x_econ": rng.normal(
            size=(node_count, len(TRAINING_YEARS), 5)
        ).astype(np.float32),
        "x_conf": rng.normal(
            size=(node_count, len(TRAINING_YEARS), 3)
        ).astype(np.float32),
        "x_soc": rng.normal(
            size=(node_count, len(TRAINING_YEARS), 11)
        ).astype(np.float32),
    }
    tower_c_static = rng.normal(size=(node_count, node_count, 4)).astype(
        np.float32
    )
    tower_c_dynamic = rng.normal(
        size=(node_count, node_count, len(TRAINING_YEARS), 3)
    ).astype(np.float32)
    mask = ~np.eye(node_count, dtype=bool)
    source, destination = np.where(mask)
    sample_count = len(source)
    fusion_rows = {
        "target_index": np.full(sample_count, 5, dtype=np.int64),
        "target_year": np.full(sample_count, 2000, dtype=np.int64),
        "source_idx": source.astype(np.int64),
        "destination_idx": destination.astype(np.int64),
        "reference_log": rng.uniform(0.2, 1.2, size=sample_count).astype(
            np.float32
        ),
        "previous_log": rng.uniform(0.2, 1.2, size=sample_count).astype(
            np.float32
        ),
        "true_log": rng.uniform(0.2, 1.2, size=sample_count).astype(np.float32),
    }
    preprocessor_inputs = {
        "tower_a_node": np.stack(
            [snapshot.x.numpy() for snapshot in snapshots]
        ),
        "tower_b_econ": tower_b["x_econ"],
        "tower_b_conf": tower_b["x_conf"],
        "tower_b_social": tower_b["x_soc"],
        "tower_c_static": tower_c_static,
        "tower_c_dynamic": tower_c_dynamic,
    }
    preprocessors = {
        name: _fit_preprocessor(values, name)
        for name, values in preprocessor_inputs.items()
    }
    provenance = {
        name: FeatureProvenance(
            name=name,
            temporal_meaning="synthetic fixture-only causal feature",
            earliest_available_year=1995,
            latest_available_year=2018,
            validation_prediction_time_available=False,
            fit_transform_boundary=2018,
            missingness_policy="synthetic_fixture",
            scaler_fit_rows=preprocessors[name].fit_row_count,
            feature_order=preprocessors[name].feature_names,
            source_identifier="integrated_smoke_fixture",
            source_hash=sha256_array(values),
            fold_derived_hash=preprocessors[name].fingerprint,
        )
        for name, values in preprocessor_inputs.items()
    }
    feature_hash = sha256_json(
        {
            "fixture_final_features": {
                name: sha256_array(values)
                for name, values in preprocessor_inputs.items()
            },
            "fusion_rows": {
                name: sha256_array(values)
                for name, values in fusion_rows.items()
            },
        }
    )
    bundle = FinalFeatureBundle(
        years=TRAINING_YEARS,
        tower_a_snapshots=tuple(snapshots),
        tower_b=tower_b,
        tower_c_static=tower_c_static,
        tower_c_dynamic=tower_c_dynamic,
        fusion_rows=fusion_rows,
        preprocessors=preprocessors,
        provenance=provenance,
        feature_contracts={
            "fusion": {
                "fixture": True,
                "row_count": sample_count,
                "target_years": [2000],
            }
        },
        feature_hash=feature_hash,
    )
    return bundle, preprocessor_inputs


def _build_comparison_features() -> tuple[ComparisonFeatureBundle, Any]:
    rng = np.random.default_rng(1307)
    years = (2016, 2017, 2018)
    node_count = 4
    mask = ~np.eye(node_count, dtype=bool)
    raw = np.stack(
        [
            np.where(
                mask,
                1.0 + index + np.arange(node_count)[:, None],
                np.nan,
            )
            for index in range(len(years))
        ]
    )
    observed = np.broadcast_to(mask, raw.shape).copy()
    scope = SimpleNamespace(
        training_edge_mask=mask,
        observed_mask=observed,
        raw_targets=raw,
        finite_state=np.nan_to_num(raw, nan=0.0),
    )
    minakawa_nodes = {
        "ggae_gravity": rng.normal(size=(3, node_count, 1)),
    }
    minakawa_edges = {
        "ggae_gravity": rng.normal(size=(3, node_count, node_count, 1)),
    }
    gm_rows = []
    for year in years[1:]:
        for source, destination in zip(*np.where(mask)):
            gm_rows.append(
                {
                    "Year": year,
                    "period": str(year),
                    "True_Log": float(np.log1p(2 + source + destination)),
                    **{
                        column: float(1 + source + destination)
                        for column in GM_BASE_COLUMNS
                    },
                }
            )
    rf_x = np.arange(12, dtype=float).reshape(-1, 1) / 10.0
    rf_y = 0.2 + 0.8 * rf_x.reshape(-1)
    feature_hash = sha256_json(
        {
            "rf_x": sha256_array(rf_x),
            "rf_y": sha256_array(rf_y),
            "minakawa_nodes": sha256_array(
                minakawa_nodes["ggae_gravity"]
            ),
            "minakawa_edges": sha256_array(
                minakawa_edges["ggae_gravity"]
            ),
            "gm": gm_rows,
        }
    )
    return (
        ComparisonFeatureBundle(
            years=years,
            node_labels=("AAA", "BBB", "CCC", "DDD"),
            rf_x=rf_x,
            rf_y=rf_y,
            rf_years=np.repeat([2017, 2018], 6),
            minakawa_nodes=minakawa_nodes,
            minakawa_edges=minakawa_edges,
            minakawa_preprocessors={},
            gm_panel=pd.DataFrame(gm_rows),
            feature_hash=feature_hash,
            contracts={"fixture_only": True},
        ),
        scope,
    )


def _extended_graph_artifacts() -> GraphArtifacts:
    base = synthetic_graph_artifacts()
    prefix_count = len(EVALUATION_CALENDAR) - len(base.years)

    def extend(values: np.ndarray) -> np.ndarray:
        prefix = np.repeat(values[[0]], prefix_count, axis=0)
        return np.concatenate([prefix, values], axis=0)

    inference = base.inference_edge_mask.copy()
    # Off-diagonal training/state corridor deliberately excluded from inference.
    inference[3, 2] = False
    artifact = replace(
        base,
        years=list(EVALUATION_CALENDAR),
        raw_targets=extend(base.raw_targets),
        observed_mask=extend(base.observed_mask),
        inference_edge_mask=inference,
        world_totals=extend(base.world_totals),
        world_available_mask=extend(base.world_available_mask),
        comparable_mass_truth=extend(base.comparable_mass_truth),
        comparable_mass_truth_available_mask=extend(
            base.comparable_mass_truth_available_mask
        ),
        comparable_mass_truth_source=extend(
            base.comparable_mass_truth_source
        ),
        comparable_mass_prediction_mask_type=extend(
            base.comparable_mass_prediction_mask_type
        ),
        comparable_mass_expected_corridor_count=extend(
            base.comparable_mass_expected_corridor_count
        ),
        comparable_mass_observed_expected_corridor_count=extend(
            base.comparable_mass_observed_expected_corridor_count
        ),
        comparable_mass_missing_expected_corridor_count=extend(
            base.comparable_mass_missing_expected_corridor_count
        ),
        legacy_finite_state=extend(base.legacy_finite_state),
    )
    artifact.assert_valid()
    return artifact


def _write_tower_bundle(
    *,
    plan2_layout: FinalRunLayout,
    final_features: FinalFeatureBundle,
    selected: Mapping[str, FinalSelectedConfiguration],
) -> tuple[dict[str, Any], dict[str, Any]]:
    snapshot = final_features.tower_a_snapshots[0]
    models = {
        "tower_a": ResidualGATEncoder(
            int(snapshot.x.shape[1]),
            64,
            16,
            num_layers=2,
            heads=4,
            dropout=0.1,
            alpha=0.15,
            edge_dim=int(snapshot.edge_attr.shape[1]),
            device="cpu",
        ),
        "tower_b": NodeExpertNetwork(5, 3, 11, 4, 4, 4, dropout=0.0),
        "tower_c": EdgeExpertNetwork(4, 3, 16, 5, dropout=0.1),
    }
    records = {}
    states = {}
    configs = {}
    for family, model in models.items():
        path = plan2_layout.tower_checkpoint(SEED, family)
        digest = write_model(path, model)
        relative = path.relative_to(plan2_layout.weights_root).as_posix()
        states[family] = load_model(path)
        configs[family] = dict(selected[family].parameters)
        records[family] = {
            "checkpoint_path": relative,
            "checkpoint_sha256": digest,
            "selected_config_hash": selected[
                family
            ].selected_parameters_hash,
            **fixture_status(),
        }
        atomic_write_json(
            plan2_layout.tower_manifest(SEED, family),
            {
                "schema_version": "scientific_fixture_tower_manifest_v1",
                "family": family,
                "seed": SEED,
                **records[family],
            },
        )
    bundle_hash = sha256_json(
        {
            family: {
                "checkpoint_sha256": records[family]["checkpoint_sha256"],
                "selected_config_hash": records[family]["selected_config_hash"],
            }
            for family in sorted(records)
        }
    )
    serialized = {
        "schema_version": "scientific_fixture_tower_bundle_v1",
        "seed": SEED,
        "bundle_hash": bundle_hash,
        "tower_records": records,
        **fixture_status(),
    }
    atomic_write_json(plan2_layout.tower_bundle_manifest(SEED), serialized)
    materialized = {
        "seed": SEED,
        "bundle_hash": bundle_hash,
        "tower_records": records,
        "states": states,
        "configs": configs,
    }
    return serialized, materialized


def _provider(
    final_features: FinalFeatureBundle,
    artifacts: GraphArtifacts,
) -> FrozenFeatureProvider:
    rng = np.random.default_rng(771)
    node_count = len(artifacts.node_labels)
    time_count = len(artifacts.years)
    tower_b = {
        "x_econ": rng.normal(size=(node_count, time_count, 5)).astype(
            np.float32
        ),
        "x_conf": rng.normal(size=(node_count, time_count, 3)).astype(
            np.float32
        ),
        "x_soc": rng.normal(size=(node_count, time_count, 11)).astype(
            np.float32
        ),
    }
    visa = rng.normal(size=(time_count, node_count, node_count)).astype(
        np.float32
    )
    stock = np.abs(
        rng.normal(size=(time_count, node_count, node_count))
    ).astype(np.float32)
    distance = 1.0 + np.add.outer(
        np.arange(node_count), np.arange(node_count)
    ).astype(np.float64)
    feature_state_hash = sha256_json(
        {
            "tower_b": {
                name: sha256_array(values) for name, values in tower_b.items()
            },
            "visa": sha256_array(visa),
            "stock": sha256_array(stock),
            "distance": sha256_array(distance),
        }
    )
    return FrozenFeatureProvider(
        calendar=tuple(artifacts.years),
        node_labels=tuple(artifacts.node_labels.astype(str)),
        fusion_preprocessors=final_features.preprocessors,
        minakawa_preprocessors={},
        tower_b=tower_b,
        tower_c_static=np.asarray(
            final_features.tower_c_static, dtype=np.float32
        ),
        tower_c_visa=visa,
        tower_c_stock=stock,
        static_distance=distance,
        feature_state_hash=feature_state_hash,
    )


def _entry(
    *,
    family: str,
    condition: str,
    seed: int | None,
    artifact_owner: str,
    checkpoint_path: str,
    checkpoint_hash: str,
    selected_hash: str,
    feature_hash: str,
    manifest_path: str,
    manifest_hash: str,
    pairing_lineage_id: str | None = None,
    parent_model_identity: str | None = None,
    representation_knockout_component: str | None = None,
) -> dict[str, Any]:
    seed_label = (
        "seed_invariant"
        if family == "gm_large" and condition == "comparison" and seed is None
        else "deterministic" if seed is None else str(seed)
    )
    value = {
        "model_identity": f"{family}:{condition}:{seed_label}",
        "artifact_owner": artifact_owner,
        "family": family,
        "condition": condition,
        "seed": seed,
        "seed_invariant": seed is None,
        "checkpoint_path": checkpoint_path,
        "checkpoint_sha256": checkpoint_hash,
        "manifest_path": manifest_path,
        "manifest_sha256": manifest_hash,
        "selected_config_hash": selected_hash,
        "feature_hash": feature_hash,
        "pairing_lineage_id": pairing_lineage_id,
        **fixture_status(),
    }
    if parent_model_identity is not None:
        value["parent_model_identity"] = parent_model_identity
        value["parent_condition"] = parent_model_identity.split(":")[1]
        value[
            "representation_knockout_component"
        ] = representation_knockout_component
    return value


def _publish_fixture_registry(
    path: Path, payload: Mapping[str, Any]
) -> tuple[dict[str, Any], Path]:
    marker = path.with_name(f"{path.stem}.FIXTURE_COMPLETED.json")
    published = publish_registry(path, marker, payload, production=False)
    return published, marker


def _artifact_with_status(
    path: Path, *, root: Path, row_count: int | None = None
) -> dict[str, Any]:
    return {
        **artifact_record(path, root=root, row_count=row_count),
        **fixture_status(),
    }


def _evaluate_and_finalize(
    *,
    root: Path,
    artifacts: GraphArtifacts,
    descriptors: Mapping[str, ModelDescriptor],
    factory: FrozenAdapterFactory,
    upstream: Mapping[str, Any],
    comparison_registry: Mapping[str, Any],
    code_hash: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    layout = EvaluationRunLayout.from_root(
        results_root=root / "evaluation",
        evaluation_run_id="plan3_integrated_fixture",
    )
    input_identity = {
        "fixture_upstream": dict(upstream),
        "comparison_fixture_registry_hash": sha256_json(comparison_registry),
        "target_years": list(TARGET_YEARS),
        **fixture_status(),
    }
    evaluation_identity_hash = sha256_json(input_identity)
    authorization_id = sha256_json(
        {
            "fixture": True,
            "evaluation_identity_hash": evaluation_identity_hash,
        }
    )
    fixture_outer_identity = {
        "fixture_target_years": list(TARGET_YEARS),
        "node_labels": list(artifacts.node_labels.astype(str)),
        "raw_targets": sha256_array(
            artifacts.raw_targets[
                [artifacts.year_index(year) for year in TARGET_YEARS]
            ]
        ),
        "observed_mask": sha256_array(
            artifacts.observed_mask[
                [artifacts.year_index(year) for year in TARGET_YEARS]
            ]
        ),
        "training_edge_mask": sha256_array(artifacts.training_edge_mask),
        "inference_edge_mask": sha256_array(artifacts.inference_edge_mask),
    }
    outer_hash = sha256_json(fixture_outer_identity)
    atomic_write_json(
        layout.outer_test_identity,
        {
            "schema_version": "scientific_outer_test_identity_v1",
            "evaluation_identity_hash": evaluation_identity_hash,
            "test_open_authorization_id": authorization_id,
            "identity": fixture_outer_identity,
            "outer_test_identity_hash": outer_hash,
            **fixture_status(),
        },
    )
    outer_record = {
        **_artifact_with_status(
            layout.outer_test_identity, root=layout.results_root
        ),
        "outer_test_identity_hash": outer_hash,
    }
    capability = factory.capability
    units = []
    scored_ledgers: dict[str, pd.DataFrame] = {}
    metric_frames: dict[str, dict[str, pd.DataFrame]] = {}
    loaded_hashes = {}
    for descriptor in sorted(
        descriptors.values(), key=lambda value: value.model_identity
    ):
        adapter = factory.create(descriptor)
        if adapter.capability is not capability:
            raise ArtifactError("Frozen adapter did not retain audited capability.")
        loaded_hashes[descriptor.model_identity] = descriptor.checkpoint_sha256
        unit = run_frozen_model(
            artifacts=artifacts,
            adapter=adapter,
            descriptor=descriptor,
            target_years=TARGET_YEARS,
            layout=layout,
            evaluation_identity_hash=evaluation_identity_hash,
            outer_test_identity_hash=outer_hash,
            test_open_authorization_id=authorization_id,
            inference_code_hash=code_hash,
        )
        units.append(unit)
        scored = pd.read_parquet(layout.scored_ledger(descriptor.slug))
        scored_ledgers[descriptor.model_identity] = scored
        metric_frames[descriptor.model_identity] = calculate_model_results(
            scored, descriptor
        )
    parity = validate_ledger_parity(scored_ledgers)
    primary = (
        "minakawa_ggae_gravity:final:101",
        "random_forest:final:101",
        "gm_large:comparison:seed_invariant",
    )
    bilateral = pd.concat(
        [metric_frames[name]["bilateral"] for name in primary],
        ignore_index=True,
        sort=False,
    )
    world = pd.concat(
        [metric_frames[name]["world"] for name in primary],
        ignore_index=True,
        sort=False,
    )
    comparable = pd.concat(
        [metric_frames[name]["comparable"] for name in primary],
        ignore_index=True,
        sort=False,
    )
    seed_summary = aggregate_seed_metrics(
        [bilateral, world, comparable], test_fixture=True
    )
    for frame in (bilateral, world, comparable):
        for name, value in fixture_status().items():
            frame[name] = value
    for name, value in fixture_status().items():
        seed_summary[name] = value
    metric_values = {
        "per_seed_metrics": bilateral,
        "per_seed_world_metrics": world,
        "per_seed_comparable_mass_metrics": comparable,
        "model_seed_summary": seed_summary,
    }
    metric_paths = {
        "per_seed_metrics": layout.per_seed_metrics,
        "per_seed_world_metrics": layout.per_seed_world_metrics,
        "per_seed_comparable_mass_metrics": layout.per_seed_comparable_metrics,
        "model_seed_summary": layout.seed_summary,
    }
    metric_artifacts = {}
    for name, path in metric_paths.items():
        atomic_parquet_write(path, metric_values[name])
        metric_artifacts[name] = _artifact_with_status(
            path, root=layout.results_root, row_count=len(metric_values[name])
        )
    parent = descriptors["fusion:rolling:101"]
    knockout = descriptors["fusion:rolling_knockout_tower_b:101"]
    paired, bootstrap = paired_bootstrap(
        left=parent,
        right=knockout,
        left_ledger=scored_ledgers[parent.model_identity],
        right_ledger=scored_ledgers[knockout.model_identity],
        replicate_count=8,
        bootstrap_seed=17,
    )
    unpaired = build_unpaired_comparisons(seed_summary)
    for frame in (paired, bootstrap, unpaired):
        for name, value in fixture_status().items():
            frame[name] = value
    atomic_parquet_write(layout.paired_differences, paired)
    atomic_parquet_write(layout.paired_bootstrap, bootstrap)
    atomic_parquet_write(layout.unpaired_comparisons, unpaired)
    comparison_artifacts = {
        "paired_seed_differences": _artifact_with_status(
            layout.paired_differences,
            root=layout.results_root,
            row_count=len(paired),
        ),
        "paired_corridor_bootstrap": _artifact_with_status(
            layout.paired_bootstrap,
            root=layout.results_root,
            row_count=len(bootstrap),
        ),
        "unpaired_between_family": _artifact_with_status(
            layout.unpaired_comparisons,
            root=layout.results_root,
            row_count=len(unpaired),
        ),
    }
    inventory = pd.DataFrame(
        [
            {
                "Model_Identity": descriptor.model_identity,
                "Family": descriptor.family,
                "Condition": descriptor.condition,
                "Seed": descriptor.seed,
                "Seed_Invariant": descriptor.seed_invariant,
                **fixture_status(),
            }
            for descriptor in descriptors.values()
        ]
    )
    table_artifacts = {
        name: _status_record(record)
        for name, record in generate_tables(
            layout=layout,
            seed_summary=seed_summary,
            per_seed_metrics=bilateral,
            comparable_metrics=comparable,
            paired=paired,
            unpaired=unpaired,
            inventory=inventory,
        ).items()
    }
    plot_artifacts = {
        name: _status_record(record)
        for name, record in generate_plots(
            layout=layout, seed_summary=seed_summary, paired=paired
        ).items()
    }
    final_snapshot = joblib_load_checked(
        layout.state_snapshot(parent.slug, TARGET_YEARS[-1])
    )
    last_index = artifacts.year_index(TARGET_YEARS[-1])
    non_inference_carried = (
        final_snapshot["lag_source"][last_index, 3, 2]
        == SequentialState.CARRIED_FORWARD
    )
    audit = {
        "schema_version": "scientific_final_completion_audit_v1",
        "evaluation_run_id": layout.evaluation_run_id,
        "evaluation_identity_hash": evaluation_identity_hash,
        "outer_test_identity_hash": outer_hash,
        "ledger_parity": parity,
        "observed_zero_preserved": bool(
            any(
                (
                    frame["Target_Observed"].astype(bool)
                    & (frame["True_Flow"] == 0)
                ).any()
                for frame in scored_ledgers.values()
            )
        ),
        "recursive_state_exercised": bool(
            any(
                frame["Used_Recursive_Lag"].astype(bool).any()
                for frame in scored_ledgers.values()
            )
        ),
        "non_inference_carry_forward_exercised": bool(
            non_inference_carried
        ),
        "comparable_modes": sorted(
            pd.concat(scored_ledgers.values())["Mass_Truth_Source"]
            .astype(str)
            .unique()
            .tolist()
        ),
        "prediction_materialized_before_truth": True,
        "frozen_adapter_factory_loaded_checkpoint_hashes": loaded_hashes,
        "metric_artifacts": metric_artifacts,
        "comparison_artifacts": comparison_artifacts,
        "table_artifacts": table_artifacts,
        "plot_artifacts": plot_artifacts,
        "status": "fixture_completed",
        **fixture_status(),
    }
    required_truth_modes = {
        "complete_bilateral_sum",
        "world_fallback_incomplete_bilateral",
        "mass_truth_unavailable",
        "mass_truth_unavailable_no_pretest_reporting",
    }
    if (
        not audit["observed_zero_preserved"]
        or not audit["recursive_state_exercised"]
        or not audit["non_inference_carry_forward_exercised"]
        or not required_truth_modes <= set(audit["comparable_modes"])
    ):
        raise ArtifactError("Integrated sequential/missingness smoke coverage failed.")
    atomic_write_json(layout.final_audit, audit)
    registry = build_evaluation_registry(
        evaluation_run_id=layout.evaluation_run_id,
        evaluation_identity_hash=evaluation_identity_hash,
        input_identity=input_identity,
        outer_test_identity_artifact=outer_record,
        model_units=units,
        metric_artifacts=metric_artifacts,
        comparison_artifacts=comparison_artifacts,
        table_artifacts=table_artifacts,
        plot_artifacts=plot_artifacts,
        ensemble_artifacts={},
        final_audit={
            **audit,
            "audit_sha256": sha256_file(layout.final_audit),
        },
        production=False,
    )
    registry["outer_test_2019_2023_accessed"] = False
    published = publish_evaluation_registry(layout, registry, production=False)
    if layout.final_completion.exists():
        raise ArtifactError("Integrated fixture wrote production COMPLETED.json.")
    return published, {
        "layout": layout,
        "units": units,
        "audit": audit,
        "loaded_hashes": loaded_hashes,
        "metric_artifacts": metric_artifacts,
    }


def run_production_equivalent_smoke(
    output_root: Path | str,
) -> dict[str, Any]:
    """Exercise the bounded final and frozen evaluation artifact chain on CPU.

    Args:
        output_root: The empty destination for isolated fixture artifacts.

    Returns:
        The exercised model, artifact inventory, and validation results.

    Raises:
        ArtifactError: If fixture setup, training, or an artifact contract fails.
    """
    # 1. Prepare an isolated fixture and verify its production dependency coverage.
    root = Path(output_root).expanduser().resolve()
    if root.name in {"", ".", ".."}:
        raise ArtifactError("Fixture smoke output root must be a specific path.")
    if root.exists() and any(root.iterdir()):
        raise ArtifactError("Integrated smoke output root must be empty.")

    code_root = Path(__file__).resolve().parents[1]
    closure = build_production_local_import_closure(code_root)
    dependency_manifest = build_plan3_code_dependency_manifest(code_root)
    inventory = {record["path"] for record in dependency_manifest["files"]}
    if not set(closure["files"]) <= inventory:
        raise ArtifactError("Production import closure exceeds dependency inventory.")
    if not EXERCISED_PRODUCTION_FILES <= inventory:
        raise ArtifactError("Integrated smoke exercises an unbound production file.")
    closure_report = {
        "closure_file_count": len(closure["files"]),
        "dependency_inventory_file_count": len(inventory),
        "closure_files_sha256": sha256_json(closure["files"]),
        "exercised_production_files": sorted(EXERCISED_PRODUCTION_FILES),
        "exercised_files_covered": True,
        "intentional_exclusions": closure["intentional_exclusions"],
        **fixture_status(),
    }
    atomic_write_json(root / "IMPORT_CLOSURE_REPORT.json", closure_report)

    upstream = validate_fixture_upstream(write_fixture_upstream(root))
    selection_root = root / "fixture_selection"
    selected_comparison = {
        family: _selected_comparison(family)
        for family in ("minakawa_ggae_gravity", "random_forest")
    }
    selected_final = {
        family: _selected_final(family)
        for family in ("tower_a", "tower_b", "tower_c", "fusion_shared")
    }
    for family, selected in {
        **selected_comparison,
        **selected_final,
    }.items():
        parameters = dict(selected.parameters)
        atomic_write_json(
            selection_root / f"{family}.json",
            {
                "schema_version": "scientific_fixture_selected_config_v1",
                "family": family,
                "selected_parameters": parameters,
                "selected_parameters_hash": sha256_json(parameters),
                **fixture_status(),
            },
        )

    artifact_root = root / "artifact_chain"
    comparison_layout = ComparisonRunLayout.from_roots(
        weights_root=artifact_root / "plan3_weights",
        results_root=artifact_root / "plan3_results",
        comparison_run_id="integrated_fixture",
    )
    plan2_layout = FinalRunLayout.from_roots(
        weights_root=artifact_root / "plan2_weights",
        results_root=artifact_root / "plan2_results",
        final_run_id="integrated_fixture_plan2",
    )
    comparison_features, comparison_scope = _build_comparison_features()
    run_identity_hash = sha256_json(
        {
            "integrated_fixture": True,
            "comparison_feature_hash": comparison_features.feature_hash,
        }
    )
    trained_manifests: dict[str, tuple[dict[str, Any], Path]] = {}
    minakawa_checkpoint = comparison_layout.comparison_checkpoint(
        "minakawa_ggae_gravity", SEED
    )
    minakawa_log = comparison_layout.comparison_log(
        "minakawa_ggae_gravity", SEED
    )
    minakawa_manifest = train_minakawa(
        family="minakawa_ggae_gravity",
        seed=SEED,
        selected=selected_comparison["minakawa_ggae_gravity"],
        features=comparison_features,
        scope=comparison_scope,
        checkpoint_path=minakawa_checkpoint,
        log_path=minakawa_log,
        device="cpu",
        run_identity_hash=run_identity_hash,
        test_fixture=True,
    )
    minakawa_manifest_path = comparison_layout.comparison_manifest(
        "minakawa_ggae_gravity", SEED
    )
    atomic_write_json(minakawa_manifest_path, minakawa_manifest)
    trained_manifests["minakawa_ggae_gravity:final:101"] = (
        minakawa_manifest,
        minakawa_manifest_path,
    )

    rf_checkpoint = comparison_layout.comparison_checkpoint(
        "random_forest", SEED
    )
    rf_log = comparison_layout.comparison_log("random_forest", SEED)
    rf_manifest = train_random_forest(
        seed=SEED,
        selected=selected_comparison["random_forest"],
        features=comparison_features,
        checkpoint_path=rf_checkpoint,
        log_path=rf_log,
        run_identity_hash=run_identity_hash,
        n_jobs=1,
        test_fixture=True,
    )
    rf_manifest_path = comparison_layout.comparison_manifest(
        "random_forest", SEED
    )
    atomic_write_json(rf_manifest_path, rf_manifest)
    trained_manifests["random_forest:final:101"] = (
        rf_manifest,
        rf_manifest_path,
    )
    rf_payload = joblib_load_checked(rf_checkpoint)
    if int(rf_payload["estimator"].n_estimators) != 1000:
        raise ArtifactError("Integrated RF did not retain the 1,000-tree contract.")

    gm_checkpoint = comparison_layout.comparison_checkpoint("gm_large", None)
    gm_log = comparison_layout.comparison_log("gm_large", None)
    gm_manifest = train_gm_large(
        features=comparison_features,
        checkpoint_path=gm_checkpoint,
        log_path=gm_log,
        run_identity_hash=run_identity_hash,
        test_fixture=True,
    )
    gm_manifest_path = comparison_layout.comparison_manifest("gm_large", None)
    atomic_write_json(gm_manifest_path, gm_manifest)
    trained_manifests["gm_large:comparison:seed_invariant"] = (
        gm_manifest,
        gm_manifest_path,
    )

    # 2. Build the actual parent and structural knockout with their own learned states.
    final_features, _ = _build_final_features()
    tower_bundle_record, tower_bundle = _write_tower_bundle(
        plan2_layout=plan2_layout,
        final_features=final_features,
        selected=selected_final,
    )
    initialization, fusion_rows = build_final_fusion_initialization(
        seed=SEED,
        selected=selected_final["fusion_shared"],
        features=final_features,
        tower_bundle=tower_bundle,
        device="cpu",
        rolling_post_epochs=1,
        rf_distill_post_epochs=1,
        test_burn_in_epochs=1,
    )
    provenance = {
        "scope_eligible_row_count": int(len(fusion_rows["true_log"])),
        "source_hashes": {"fixture": sha256_json("fixture_source")},
        "data_hashes": {"fixture": sha256_json("fixture_data")},
        "node_order_hash": sha256_json(["AAA", "BBB", "CCC", "DDD"]),
        "preprocessor_hash": final_features.feature_hash,
        "mask_hash": sha256_array(~np.eye(4, dtype=bool)),
        **fixture_status(),
    }
    parent_checkpoint = plan2_layout.fusion_checkpoint(SEED, "rolling")
    parent_manifest_path = plan2_layout.fusion_manifest(SEED, "rolling")
    parent_result = train_final_fusion_condition(
        condition="rolling",
        seed=SEED,
        selected=selected_final["fusion_shared"],
        initialization=initialization,
        tower_bundle=tower_bundle,
        features=final_features,
        rows=fusion_rows,
        epoch_budget=1,
        checkpoint_path=parent_checkpoint,
        manifest_path=parent_manifest_path,
        provenance=provenance,
        device="cpu",
        test_burn_in_epochs=1,
    )
    parent_manifest = dict(parent_result.manifest)
    trained_manifests["fusion:rolling:101"] = (
        parent_manifest,
        parent_manifest_path,
    )

    knockout_checkpoint = comparison_layout.knockout_checkpoint(
        "rolling", "tower_b", SEED
    )
    knockout_manifest_path = comparison_layout.knockout_manifest(
        "rolling", "tower_b", SEED
    )
    knockout_result = train_final_fusion_condition(
        condition="rolling",
        seed=SEED,
        selected=selected_final["fusion_shared"],
        initialization=initialization,
        tower_bundle=tower_bundle,
        features=final_features,
        rows=fusion_rows,
        epoch_budget=1,
        checkpoint_path=knockout_checkpoint,
        manifest_path=knockout_manifest_path,
        provenance=provenance,
        device="cpu",
        test_burn_in_epochs=1,
        representation_knockout="tower_b",
        training_log_condition="rolling_knockout_tower_b",
    )
    knockout_manifest = {
        **dict(knockout_result.manifest),
        "condition": "rolling_knockout_tower_b",
        "parent_condition": "rolling",
        "parent_model_identity": "fusion:rolling:101",
        **fixture_status(),
    }
    atomic_write_json(knockout_manifest_path, knockout_manifest)
    trained_manifests["fusion:rolling_knockout_tower_b:101"] = (
        knockout_manifest,
        knockout_manifest_path,
    )

    parent_model = build_fusion_model(
        selected=selected_final["fusion_shared"],
        features=final_features,
        tower_bundle=tower_bundle,
        condition="rolling",
        device="cpu",
    )
    strict_load_final_fusion_state(
        parent_model,
        load_model(parent_checkpoint),
        initialization=initialization,
        tower_bundle=tower_bundle,
        condition="rolling",
        seed=SEED,
        shared_config_hash=selected_final[
            "fusion_shared"
        ].selected_parameters_hash,
    )
    plan2_registry_payload = {
        "schema_version": "scientific_plan2_fixture_artifact_registry_v1",
        "parent_checkpoint_sha256": sha256_file(parent_checkpoint),
        "parent_manifest_sha256": sha256_file(parent_manifest_path),
        "tower_bundle": tower_bundle_record,
        "initialization_hashes": {
            "initial_student_state_hash": initialization[
                "initial_student_state_hash"
            ],
            "sampler_plan_hash": initialization["sampler_plan_hash"],
            "randomness_plan_hash": initialization["randomness_plan_hash"],
        },
        **fixture_status(),
    }
    plan2_registry, _ = _publish_fixture_registry(
        plan2_layout.results_root / "registry" / "fixture_model_registry.json",
        plan2_registry_payload,
    )

    # 3. Publish and replay the fitted models with their exact artifact identities.
    from Comparison.registry import structural_knockout_lineage

    entries = {}
    for identity, (manifest, manifest_path) in trained_manifests.items():
        family, condition, seed_label = identity.split(":")
        seed = None if seed_label in {"deterministic", "seed_invariant"} else int(seed_label)
        if family == "fusion" and condition == "rolling":
            checkpoint = parent_checkpoint
            owner = "plan2"
            checkpoint_relative = checkpoint.relative_to(
                plan2_layout.weights_root
            ).as_posix()
            manifest_relative = manifest_path.relative_to(
                plan2_layout.results_root
            ).as_posix()
            pairing = manifest["pairing_lineage_id"]
            parent_identity = None
            knockout_component = None
            feature_hash = final_features.feature_hash
        elif family == "fusion":
            checkpoint = knockout_checkpoint
            owner = "plan3"
            checkpoint_relative = checkpoint.relative_to(
                comparison_layout.weights_root
            ).as_posix()
            manifest_relative = manifest_path.relative_to(
                comparison_layout.results_root
            ).as_posix()
            pairing = manifest["pairing_lineage_id"]
            parent_identity = "fusion:rolling:101"
            knockout_component = "tower_b"
            feature_hash = final_features.feature_hash
        else:
            checkpoint = comparison_layout.comparison_checkpoint(
                family, seed
            )
            owner = "plan3"
            checkpoint_relative = checkpoint.relative_to(
                comparison_layout.weights_root
            ).as_posix()
            manifest_relative = manifest_path.relative_to(
                comparison_layout.results_root
            ).as_posix()
            pairing = None
            parent_identity = None
            knockout_component = None
            feature_hash = comparison_features.feature_hash
        entries[identity] = _entry(
            family=family,
            condition=condition,
            seed=seed,
            artifact_owner=owner,
            checkpoint_path=checkpoint_relative,
            checkpoint_hash=sha256_file(checkpoint),
            selected_hash=str(manifest["selected_config_hash"]),
            feature_hash=feature_hash,
            manifest_path=manifest_relative,
            manifest_hash=sha256_file(manifest_path),
            pairing_lineage_id=pairing,
            parent_model_identity=parent_identity,
            representation_knockout_component=knockout_component,
        )
        if family == "fusion":
            entries[identity].update(
                {
                    "tower_bundle_hash": initialization["tower_bundle_hash"],
                    "initial_student_state_hash": manifest["initial_student_state_hash"],
                    "sampler_plan_hash": initialization["sampler_plan_hash"],
                    "randomness_plan_hash": initialization[
                        "randomness_plan_hash"
                    ],
                    "final_epoch_budget": 1,
                    "teacher_ledger_hash": None,
                }
            )
        if knockout_component is not None:
            parent_entry = entries[parent_identity]
            entry = entries[identity]
            entry.update({
                "representation_knockout_semantics": manifest["representation_knockout_semantics"],
                "active_towers": list(manifest["active_towers"]),
                "parent_pairing_lineage_id": parent_entry["pairing_lineage_id"],
            })
            entry["ablation_pairing_lineage_id"] = structural_knockout_lineage(parent_entry, entry)
    comparison_registry_payload = {
        "schema_version": "scientific_plan3_fixture_comparison_registry_v1",
        "comparison_run_id": comparison_layout.comparison_run_id,
        "entries": sorted(entries.values(), key=lambda row: row["model_identity"]),
        "plan2_fixture_registry_hash": sha256_json(plan2_registry),
        **fixture_status(),
    }
    comparison_registry, comparison_registry_marker = _publish_fixture_registry(
        comparison_layout.results_root
        / "registry"
        / "fixture_comparison_registry.json",
        comparison_registry_payload,
    )

    artifacts = _extended_graph_artifacts()
    capability = AdapterCapability(
        calendar=tuple(artifacts.years),
        node_labels=tuple(artifacts.node_labels.astype(str)),
        prediction_mask=artifacts.inference_edge_mask.copy(),
        graph_structure_mask=artifacts.training_edge_mask.copy(),
    )
    provider = _provider(final_features, artifacts)
    intake = SimpleNamespace(
        plan2_layout=plan2_layout,
        tower_bundles={SEED: tower_bundle_record},
        tower_selected={
            family: selected_final[family]
            for family in ("tower_a", "tower_b", "tower_c")
        },
        fusion_selected=selected_final["fusion_shared"],
        initializations={SEED: initialization},
    )
    factory = FrozenAdapterFactory(
        intake=intake,
        comparison_layout=comparison_layout,
        capability=capability,
        historical_features=final_features,
        provider=provider,
        device="cpu",
    )
    descriptors = {
        identity: ModelDescriptor.from_registry_entry(entry)
        for identity, entry in entries.items()
    }

    request_state = artifacts.finite_state_template().copy()
    start_index = artifacts.year_index(TARGET_YEARS[0])
    request_state[start_index:] = 0.0
    source, destination = np.where(artifacts.inference_edge_mask)
    request = PredictionRequest(
        target_index=start_index,
        target_year=TARGET_YEARS[0],
        source_indices=source,
        destination_indices=destination,
        state_before=request_state,
    )
    in_memory_model = build_fusion_model(
        selected=selected_final["fusion_shared"],
        features=final_features,
        tower_bundle=tower_bundle,
        condition="rolling",
        device="cpu",
    )
    strict_load_final_fusion_state(
        in_memory_model,
        parent_result.state,
        initialization=initialization,
        tower_bundle=tower_bundle,
        condition="rolling",
        seed=SEED,
        shared_config_hash=selected_final[
            "fusion_shared"
        ].selected_parameters_hash,
    )
    in_memory_adapter = FusionFrozenAdapter(
        descriptors["fusion:rolling:101"],
        capability,
        in_memory_model,
        provider,
        device=torch.device("cpu"),
    )
    serialized_adapter = factory.create(descriptors["fusion:rolling:101"])
    in_memory_prediction = in_memory_adapter.predict(request).pred_log
    serialized_prediction = serialized_adapter.predict(request).pred_log
    if not np.allclose(
        in_memory_prediction, serialized_prediction, rtol=0.0, atol=0.0
    ):
        raise ArtifactError("Fusion checkpoint serialization changed predictions.")
    serialization_prediction_hash = sha256_array(serialized_prediction)

    evaluation_registry, evaluation_details = _evaluate_and_finalize(
        root=root,
        artifacts=artifacts,
        descriptors=descriptors,
        factory=factory,
        upstream=upstream,
        comparison_registry=comparison_registry,
        code_hash=dependency_manifest[
            "combined_plan3_executable_code_hash"
        ],
    )
    production_rejections = {}
    try:
        from Comparison.io import validate_registry

        validate_registry(
            comparison_layout.results_root
            / "registry"
            / "fixture_comparison_registry.json",
            comparison_registry_marker,
            production=True,
        )
    except ArtifactError:
        production_rejections["comparison_registry"] = True
    else:
        production_rejections["comparison_registry"] = False
    try:
        validate_evaluation_registry(
            evaluation_details["layout"], production=True, require_files=False
        )
    except ArtifactError:
        production_rejections["evaluation_registry"] = True
    else:
        production_rejections["evaluation_registry"] = False
    if not all(production_rejections.values()):
        raise ArtifactError("Production intake accepted an integrated smoke artifact.")

    unit_by_identity = {
        unit["model_identity"]: unit for unit in evaluation_details["units"]
    }
    lineage = {}
    for identity, descriptor in descriptors.items():
        manifest_path = trained_manifests[identity][1]
        unit = unit_by_identity[identity]
        lineage[identity] = {
            "trained_checkpoint_sha256": descriptor.checkpoint_sha256,
            "model_manifest_sha256": sha256_file(manifest_path),
            "comparison_registry_entry_sha256": sha256_json(entries[identity]),
            "frozen_adapter_loaded_checkpoint_sha256": evaluation_details[
                "loaded_hashes"
            ][identity],
            "raw_ledger_sha256": unit["raw_ledger_sha256"],
            "scored_ledger_sha256": unit["scored_ledger_sha256"],
            "metric_artifact_sha256": (
                evaluation_details["metric_artifacts"]["model_seed_summary"][
                    "sha256"
                ]
            ),
            "final_fixture_registry_sha256": sha256_json(evaluation_registry),
        }
    result = {
        "schema_version": SMOKE_SCHEMA,
        "import_closure_report": closure_report,
        "concrete_models": {
            "minakawa_ggae_gravity": {
                "epochs": 1,
                "trained_and_reloaded": True,
            },
            "random_forest": {
                "n_estimators": 1000,
                "trained_and_reloaded": True,
            },
            "gm_large": {
                "deterministic": True,
                "trained_and_reloaded": True,
            },
            "fusion_parent": {
                "class": "GravityGatedNet",
                "condition": "rolling",
                "trained_and_reloaded": True,
            },
            "fusion_knockout": {
                "class": "GravityGatedNet",
                "representation_knockout": "tower_b",
                "trained_and_reloaded": True,
            },
        },
        "serialization_prediction_hash": serialization_prediction_hash,
        "artifact_lineage": lineage,
        "comparison_fixture_registry_path": str(
            comparison_layout.results_root
            / "registry"
            / "fixture_comparison_registry.json"
        ),
        "evaluation_fixture_registry_path": str(
            evaluation_details["layout"].final_registry
        ),
        "sequential_audit": evaluation_details["audit"],
        "production_intake_rejections": production_rejections,
        "production_completion_marker_written": False,
        "full_production_training_launched": False,
        **fixture_status(),
    }
    if (
        comparison_layout.final_completion.exists()
        or evaluation_details["layout"].final_completion.exists()
        or plan2_layout.registry_completion_path().exists()
    ):
        raise ArtifactError("Integrated smoke wrote a production-stage completion marker.")
    atomic_write_json(root / "INTEGRATED_SMOKE_REPORT.json", result)
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run bounded concrete Plan-3 artifact-chain integration smoke."
    )
    parser.add_argument("--output-root", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    print(
        json.dumps(
            run_production_equivalent_smoke(arguments.output_root),
            sort_keys=True,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
