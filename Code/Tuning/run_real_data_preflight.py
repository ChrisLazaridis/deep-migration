"""Bounded, non-production Plan-1 preflight against approved real data."""
from __future__ import annotations

import argparse
import json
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
from Scientific_Protocol.constants import DEVELOPMENT_FOLDS
from Scientific_Protocol.device import resolve_execution_device
from Scientific_Protocol.features import ScopedFeatureRepository
from Scientific_Protocol.folds import build_fold_artifacts
from Scientific_Protocol.scoped_data import ScopedRepository
from Tuning.orchestration import adapter_for, default_configuration
from Tuning.trajectory import run_neural_trial


PREFLIGHT_FAMILIES = (
    "tower_a",
    "tower_b",
    "tower_c",
    "minakawa_ggae_gravity",
    "minakawa_mlp_paper",
    "minakawa_mlp_rich",
    "random_forest",
)


def gravity_source_inventory(code_root: Path) -> dict[str, dict[str, str]]:
    gravity_csv_dir = code_root / "Gravity" / "csvs"
    gravity_raw_dir = code_root.parent / "Data" / "Gravity" / "raw_downloads"
    sources = {
        "economic_and_social": gravity_csv_dir / "gravity_dataset_C_annual.csv",
        "conflict": gravity_raw_dir / "UCDP/organizedviolencecy_v25_1.csv",
        "culture": gravity_csv_dir / "gravity_culture_religion.csv",
        "distance_and_contiguity": gravity_csv_dir / "gravity_geo_matrix.csv",
        "language_and_colony": gravity_csv_dir / "gravity_resistance_static.csv",
        "visa": gravity_csv_dir / "gravity_policy_dynamic.csv",
        "migration_stock": code_root.parent / "Data/OECD_Stocks.csv",
    }
    result = {}
    for name, path in sources.items():
        if not path.is_file():
            raise ArtifactError(f"Required real feature source is missing: {path}")
        result[name] = {
            "path": str(path.resolve()),
            "sha256": sha256_file(path),
        }
    return result


def _shape(value: Any) -> list[int]:
    return list(np.asarray(value).shape)


def _feature_summary(feature: Any, fold: Any) -> dict[str, Any]:
    feature.assert_fold_safe(fold)
    if feature.production_eligible is not True:
        raise ArtifactError("Real-data feature construction unexpectedly produced a fixture bundle.")
    preprocessors = {}
    for name, preprocessor in feature.preprocessors.items():
        if not preprocessor.fit_years or max(preprocessor.fit_years) >= fold.validation_year:
            raise ArtifactError(f"Preprocessor {name} crossed the validation boundary.")
        if len(preprocessor.feature_names) != len(set(preprocessor.feature_names)):
            raise ArtifactError(f"Preprocessor {name} feature order is not unique.")
        preprocessors[name] = {
            "feature_order": list(preprocessor.feature_names),
            "fit_years": list(preprocessor.fit_years),
            "fit_row_count": int(preprocessor.fit_row_count),
            "fit_data_hash": preprocessor.fit_data_hash,
            "fingerprint": preprocessor.fingerprint,
        }
    provenance = {}
    for name, record in feature.provenance.items():
        payload = record.to_dict()
        if len(payload["source_hash"]) != 64 or len(payload["fold_derived_hash"]) != 64:
            raise ArtifactError(f"Feature provenance hash is malformed: {name}")
        if payload["latest_available_year"] > fold.validation_year:
            raise ArtifactError(f"Feature provenance exceeds fold calendar: {name}")
        provenance[name] = payload
    return {
        "fold_id": fold.fold_id,
        "years": list(feature.years),
        "feature_hash": feature.feature_hash,
        "production_eligible_at_source": True,
        "preprocessors": preprocessors,
        "provenance": provenance,
        "shapes": {
            "tower_a_snapshots": len(feature.tower_a_snapshots),
            "tower_a_node_features": _shape(feature.tower_a_snapshots[0].x),
            "tower_b_economic": _shape(feature.tower_b["x_econ"]),
            "tower_b_conflict": _shape(feature.tower_b["x_conf"]),
            "tower_b_social": _shape(feature.tower_b["x_soc"]),
            "tower_c_static": _shape(feature.tower_c_static),
            "tower_c_dynamic": _shape(feature.tower_c_dynamic),
            "minakawa_ggae_nodes": _shape(feature.minakawa_variant_node_features["ggae_gravity"]),
            "minakawa_ggae_edges": _shape(feature.minakawa_variant_edge_features["ggae_gravity"]),
            "minakawa_paper_nodes": _shape(feature.minakawa_variant_node_features["mlp_paper"]),
            "minakawa_paper_edges": _shape(feature.minakawa_variant_edge_features["mlp_paper"]),
            "minakawa_rich_nodes": _shape(feature.minakawa_variant_node_features["mlp_rich"]),
            "minakawa_rich_edges": _shape(feature.minakawa_variant_edge_features["mlp_rich"]),
            "rf_train_x": _shape(feature.rf_train_x),
            "rf_train_y": _shape(feature.rf_train_y),
            "rf_validation_x": _shape(feature.rf_validation_x),
            "rf_validation_pairs": _shape(feature.rf_validation_pairs),
        },
    }


def run_preflight(
    *,
    graph_dir: Path,
    output_root: Path,
    requested_device: str,
) -> dict[str, Any]:
    output_root = output_root.resolve()
    lowered = str(output_root).lower()
    if any(marker in lowered for marker in ("/weights", "/grid_search", "/scientific_hpo/v1/")):
        raise ArtifactError("Real-data preflight root must not be a production artifact root.")
    if (output_root / "COMPLETED.json").exists():
        raise ArtifactError("Preflight root contains a production completion marker.")

    neural_device = resolve_execution_device("tower_a", requested_device)
    code_root = Path(__file__).resolve().parents[1]
    sources = gravity_source_inventory(code_root)
    repository = ScopedRepository(graph_dir)
    folds = [(fold, build_fold_artifacts(repository, fold)) for fold in DEVELOPMENT_FOLDS]
    feature_repository = ScopedFeatureRepository(repository)
    features = {}
    fold_summaries = {}
    for fold, bundle in folds:
        feature = feature_repository.build(bundle)
        features[fold.fold_id] = feature
        fold_summaries[fold.fold_id] = {
            **_feature_summary(feature, fold),
            "fold_manifest": bundle.fold_manifest.to_dict(),
            "mask_hashes": dict(bundle.fold_manifest.mask_hashes),
            "mask_counts": dict(bundle.fold_manifest.mask_counts),
            "node_order_hash": bundle.fold_manifest.node_order_hash,
            "calendar_assertion": "1995 through validation year; no 2019-2023 outcome or mask",
        }

    # One bounded real fold per family. All three folds were constructed above.
    fold, bundle = folds[0]
    feature = features[fold.fold_id]
    adapter_results = {}
    for family in PREFLIGHT_FAMILIES:
        record = (
            resolve_execution_device("random_forest", "cpu")
            if family == "random_forest"
            else resolve_execution_device(family, requested_device)
        )
        adapter = adapter_for(family, feature, device=record.resolved_device)
        config = default_configuration(family)
        result = run_neural_trial(
            adapter,
            bundle.adapter_capability(),
            config=config,
            model_seed=42,
            checkpoint_epochs=(1,),
            bootstrap_plan=None,
            scorer=bundle._scorer,
        )
        selected = next(
            score for score in result.scores
            if int(score.epoch) == int(result.checkpoint_selection.chosen_epoch)
        )
        adapter_results[family] = {
            "fold_id": fold.fold_id,
            "test_only_epochs": 1 if family != "random_forest" else None,
            "production_constants_unchanged": True,
            "requested_device": record.requested_device,
            "resolved_device": record.resolved_device,
            "point_log_mae": float(selected.point_log_mae),
            "metric_rows": int(result.bootstrap_plan.metric_universe_row_count),
            "checkpoint_sha256": selected.ledger_hash,
        }

    payload = {
        "schema_version": "real_data_preflight_v1",
        "created_at_utc": utc_now(),
        "production_eligible": False,
        "selection_eligible": False,
        "finalization_eligible": False,
        "writes_production_completed_marker": False,
        "graph_dir": str(graph_dir.resolve()),
        "node_universe_hash": repository.node_universe.provenance_hash,
        "gravity_sources": sources,
        "gravity_source_inventory_hash": sha256_json(sources),
        "folds": fold_summaries,
        "adapter_results": adapter_results,
        "fusion": {
            "status": "deferred",
            "reason": (
                "Actual-data paired Fusion preflight requires selected tower states "
                "and a causal keyed RF teacher; neither production prerequisite exists."
            ),
        },
        "device": neural_device.to_dict(),
        "outer_test_outcomes_or_masks_used": False,
        "full_hpo_launched": False,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    atomic_write_json(output_root / "REAL_DATA_PREFLIGHT.json", payload)
    if (output_root / "COMPLETED.json").exists():
        raise ArtifactError("Preflight must never create production COMPLETED.json.")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    payload = run_preflight(
        graph_dir=args.graph_dir,
        output_root=args.output_root,
        requested_device=args.device,
    )
    print(json.dumps(payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
