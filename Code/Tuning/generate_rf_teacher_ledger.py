"""Generate or validate the immutable rolling-origin RF teacher ledger."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from Scientific_Protocol.artifacts import ArtifactError, sha256_array, sha256_json
from Scientific_Protocol.features import RF_FEATURE_COLUMNS, build_rf_feature_rows
from Scientific_Protocol.registry import validate_selected_configuration
from Scientific_Protocol.scoped_data import ScopedRepository
from Scientific_Protocol.protocol_paths import store_protocol_artifact
from Scientific_Protocol.plan3_dependencies import production_import_component_hash
from Scientific_Protocol.teacher_ledger import (
    generate_teacher_frame, validate_teacher_ledger, write_teacher_ledger,
)
from Tuning.tuners.rf import build_estimator


def _historical_rf_rows(
    repository: ScopedRepository, *, target_year: int,
) -> tuple[pd.DataFrame, dict[str, str], dict[str, object]]:
    """Build one teacher origin with exactly its causal creator-owned mask.

    This intentionally does not open ``training_edge_mask.npy``.  A target
    year y is fit with mask cutoff y-1; no other cutoff file is opened/hashed.
    """
    target_year = int(target_year)
    cutoff = target_year - 1
    raw = repository.load_year_slice("raw_targets", 1995, target_year)
    observed = repository.load_year_slice("observed_mask", 1995, target_year).astype(bool)
    state = repository.load_year_slice("legacy_state", 1995, target_year)
    training = repository.load_causal_mask("training", cutoff)
    reporting = repository.load_causal_mask("reporting", cutoff)
    finite_state = np.where(observed, raw, state)
    frame = build_rf_feature_rows(
        raw_targets=raw, observed_mask=observed, finite_state=finite_state,
        training_edge_mask=training, years=tuple(range(1995, target_year + 1)),
    )
    hashes = {
        f"raw_1995_{target_year}": sha256_array(np.asarray(raw)),
        f"observed_1995_{target_year}": sha256_array(np.asarray(observed)),
        f"state_1995_{target_year}": sha256_array(np.asarray(state)),
        "causal_training_mask": sha256_array(training),
        "causal_reporting_mask": sha256_array(reporting),
        "rf_feature_schema": sha256_json(list(RF_FEATURE_COLUMNS)),
    }
    provenance = {
        "fit_cutoff_year": cutoff,
        "causal_training_mask_cutoff": cutoff,
        "causal_training_mask_hash": hashes["causal_training_mask"],
        "causal_reporting_mask_cutoff": cutoff,
        "causal_reporting_mask_hash": hashes["causal_reporting_mask"],
        "prediction_universe_hash": sha256_array(repository.load_static("inference_mask")),
    }
    return frame, hashes, provenance


def _load_selected_rf(protocol_root: Path) -> dict:
    path = protocol_root / "studies" / "random_forest" / "selected_configuration.json"
    if not path.exists():
        raise ArtifactError("Selected RF configuration is not complete in the protocol root.")
    rf = json.loads(path.read_text(encoding="utf-8"))
    validate_selected_configuration(
        rf, family="random_forest", protocol_root=protocol_root
    )
    return rf


def generate_from_protocol(*, protocol_root: Path, graph_dir: Path, ledger_root: Path) -> dict:
    store_protocol_artifact(
        protocol_root, ledger_root / "teacher_predictions.parquet"
    )
    rf = _load_selected_rf(protocol_root)
    config = rf["selected_parameters"]
    selected_hash = sha256_json(dict(config))
    repository = ScopedRepository(graph_dir)
    records: list[pd.DataFrame] = []
    per_target: dict[str, dict[str, object]] = {}

    def fit_predict(fit_rows: pd.DataFrame, target_rows: pd.DataFrame):
        eligible = fit_rows["target_log"].notna() & fit_rows["fitted_feature_eligible"].astype(bool)
        if not eligible.any():
            # The first historical origin can legitimately predate the first
            # usable lagged RF row.  Preserve keyed unavailable rows rather
            # than fabricating a model or silently dropping a target year.
            return {
                "pred_log": np.full(len(target_rows), np.nan, dtype=np.float64),
                "fitted_mask": np.zeros(len(target_rows), dtype=bool),
                "available_mask": np.zeros(len(target_rows), dtype=bool),
            }
        estimator = build_estimator(config, random_state=42, n_jobs=1)
        estimator.fit(
            fit_rows.loc[eligible, list(RF_FEATURE_COLUMNS)],
            fit_rows.loc[eligible, "target_log"],
        )
        feature_eligible = target_rows["fitted_feature_eligible"].astype(bool).to_numpy()
        prediction = np.full(len(target_rows), np.nan, dtype=np.float64)
        if feature_eligible.any():
            prediction[feature_eligible] = estimator.predict(
                target_rows.loc[feature_eligible, list(RF_FEATURE_COLUMNS)]
            )
        return {
            "pred_log": prediction,
            "fitted_mask": feature_eligible,
            "available_mask": feature_eligible & np.isfinite(prediction),
        }

    for target_year in range(1996, 2019):
        rows, hashes, provenance = _historical_rf_rows(repository, target_year=target_year)
        fit_rows = rows.loc[rows["year"] < target_year].copy()
        target_rows = rows.loc[rows["year"] == target_year].copy()
        if target_rows.empty:
            raise ArtifactError(f"RF teacher origin {target_year} has no generated target rows.")
        output = fit_predict(fit_rows, target_rows)
        result = target_rows.loc[:, ["source_idx", "destination_idx"]].copy()
        result["target_year"] = target_year
        result["pred_log"] = output["pred_log"]
        result["generated_mask"] = np.isfinite(output["pred_log"])
        result["fitted_mask"] = output["fitted_mask"]
        result["available_mask"] = output["available_mask"]
        result["fit_cutoff_year"] = target_year - 1
        result["train_start_year"] = 1995
        result["train_row_count"] = int(
            (fit_rows["target_log"].notna() & fit_rows["fitted_feature_eligible"].astype(bool)).sum()
        )
        result["selected_rf_config_hash"] = selected_hash
        result["rf_random_state"] = 42
        for key, value in provenance.items():
            result[key] = value
        records.append(result)
        per_target[str(target_year)] = {**provenance, **hashes, "training_row_count": int(result["train_row_count"].iloc[0])}
    frame = pd.concat(records, ignore_index=True)
    manifest = write_teacher_ledger(
        frame, ledger_root, selected_rf_config_hash=selected_hash,
        source_hashes={
            "source_tree": production_import_component_hash(
                "plan1_rf_teacher", Path(__file__).resolve().parents[1]
            )
        },
        data_hashes={
            "rf_feature_schema": sha256_json(list(RF_FEATURE_COLUMNS)),
            "per_target_causal_provenance": sha256_json(per_target),
        },
        fold_hash=sha256_json(dict(rf["fold_hashes"])),
        git_commit_or_tree_hash=str(rf.get("git_commit_or_tree_hash", "unknown")),
    )
    manifest["causal_mask_provenance_by_target"] = per_target
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate/validate the selected RF rolling teacher ledger.")
    parser.add_argument("--protocol-root", type=Path, required=True)
    parser.add_argument("--ledger-root", type=Path, required=True)
    parser.add_argument("--graph-dir", type=Path)
    parser.add_argument("--generate", action="store_true", help="Generate from scoped 1995--2018 RF rows.")
    args = parser.parse_args(argv)
    rf = _load_selected_rf(args.protocol_root)
    selected_hash = sha256_json(dict(rf["selected_parameters"]))
    if not args.generate:
        validate_teacher_ledger(args.ledger_root, selected_rf_config_hash=selected_hash)
        print(f"Validated immutable RF teacher ledger: {args.ledger_root}")
        return 0
    if args.graph_dir is None:
        raise ArtifactError("--graph-dir is required with --generate.")
    manifest = generate_from_protocol(
        protocol_root=args.protocol_root, graph_dir=args.graph_dir, ledger_root=args.ledger_root,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
