"""Executable parity audit for historical and expanding feature consumers.

The audit is intentionally independent of HPO and model fitting.  It compares
only arrays consumed before each historical validation target and records the
one intentional exception: established bundles also materialize unused
validation-year exogenous rows.
"""
from __future__ import annotations

import argparse
import json
import importlib
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from Comparison.features import (
    GM_BASE_COLUMNS,
    MINAKAWA_VARIANTS,
    build_gm_panel,
    build_minakawa_year_features,
    fit_minakawa_preprocessors,
)
from Scientific_Protocol.artifacts import ArtifactError, atomic_write_json
from Scientific_Protocol.constants import DevelopmentFold
from Scientific_Protocol.features import ScopedFeatureRepository
from Scientific_Protocol.folds import build_fold_artifacts
from Scientific_Protocol.scoped_data import ScopedRepository
from Training.expanding_features import ExpandingFeatureBuilder
from Training.scope import build_expanding_scope_from_root


PARITY_YEARS = (2016, 2017, 2018)
PARITY_TOLERANCE = 5.1e-7


def _install_audit_source_cache() -> Any:
    """Memoize immutable source reads for this audit process only.

    GM panel construction revisits the same OECD stock matrix from the
    historical and expanding consumers.  The production source function is
    untouched; this wrapper only avoids repeating its expensive interpolation
    during one parity run and returns a fresh array to every caller.
    """
    gravity_module = importlib.import_module("Gravity.get")
    comparison_module = importlib.import_module("Comparison.features")
    original = gravity_module.get_migration_stock_matrix

    @lru_cache(maxsize=None)
    def cached(
        labels: tuple[str, ...], year: int, as_of_year: int | None,
        allow_leading_backfill: bool,
    ) -> np.ndarray:
        return np.asarray(
            original(
                list(labels), int(year), as_of_year=as_of_year,
                allow_leading_backfill=allow_leading_backfill,
            ),
            dtype=np.float32,
        ).copy()

    def wrapper(
        labels: Any, year: int, as_of_year: int | None = None,
        allow_leading_backfill: bool = False,
    ) -> np.ndarray:
        value = cached(
            tuple(str(label) for label in labels), int(year),
            None if as_of_year is None else int(as_of_year),
            bool(allow_leading_backfill),
        )
        return value.copy()

    gravity_module.get_migration_stock_matrix = wrapper
    comparison_module.get_migration_stock_matrix = wrapper

    def restore() -> None:
        gravity_module.get_migration_stock_matrix = original
        comparison_module.get_migration_stock_matrix = original

    return restore


def _compare(
    report: dict[str, Any], name: str, left: Any, right: Any, *, tolerance: float,
) -> None:
    left_array = np.asarray(left)
    right_array = np.asarray(right)
    if left_array.shape != right_array.shape:
        raise ArtifactError(
            f"Historical feature parity shape mismatch for {name}: "
            f"{left_array.shape} != {right_array.shape}."
        )
    if np.issubdtype(left_array.dtype, np.number) or np.issubdtype(right_array.dtype, np.number):
        left_float = left_array.astype(np.float64)
        right_float = right_array.astype(np.float64)
        if left_float.size:
            delta = float(np.nanmax(np.abs(left_float - right_float)))
        else:
            delta = 0.0
        if not np.allclose(left_float, right_float, rtol=1e-7, atol=float(tolerance), equal_nan=True):
            raise ArtifactError(f"Historical feature parity values differ for {name}; max_abs_diff={delta}.")
    else:
        if not np.array_equal(left_array, right_array):
            raise ArtifactError(f"Historical feature parity values differ for {name}.")
        delta = 0.0
    report["checks"] += 1
    report["max_abs_diff"] = max(float(report["max_abs_diff"]), float(delta))


def _compare_preprocessor(
    report: dict[str, Any], name: str, left: Any, right: Any, *, tolerance: float,
) -> None:
    if left is None or right is None:
        raise ArtifactError(f"Historical feature parity lacks preprocessor {name}.")
    _compare(report, f"{name}.mean", left.mean, right.mean, tolerance=tolerance)
    _compare(report, f"{name}.scale", left.scale, right.scale, tolerance=tolerance)
    _compare(report, f"{name}.fit_years", left.fit_years, right.fit_years, tolerance=tolerance)
    _compare(report, f"{name}.fit_row_count", [left.fit_row_count], [right.fit_row_count], tolerance=tolerance)


def _compare_frame(
    report: dict[str, Any], name: str, left: pd.DataFrame, right: pd.DataFrame,
    columns: list[str], *, tolerance: float,
) -> None:
    left_value = left[columns].sort_values(columns[:4], kind="mergesort").reset_index(drop=True)
    right_value = right[columns].sort_values(columns[:4], kind="mergesort").reset_index(drop=True)
    if len(left_value) != len(right_value):
        raise ArtifactError(f"Historical feature parity row mismatch for {name}.")
    for column in columns:
        _compare(report, f"{name}.{column}", left_value[column].to_numpy(), right_value[column].to_numpy(), tolerance=tolerance)


def _eligible_gm(panel: pd.DataFrame) -> pd.DataFrame:
    return panel.loc[
        panel["Target_Observed"].astype(bool)
        & panel["Prev_Target_Observed"].astype(bool)
        & np.isfinite(panel["True_Log"])
    ].reset_index(drop=True)


def _audit_fold(
    *,
    data_root: Path,
    repository: ScopedRepository,
    historical_repository: ScopedFeatureRepository,
    target_year: int,
    tolerance: float,
) -> dict[str, Any]:
    fold = DevelopmentFold(
        fold_id=f"fold_{int(target_year)}",
        train_end_year=int(target_year) - 1,
        validation_year=int(target_year),
    )
    bundle = build_fold_artifacts(repository, fold)
    historical = historical_repository.build(bundle)
    scope = build_expanding_scope_from_root(data_root, int(target_year))
    expanding_builder = ExpandingFeatureBuilder(data_root)
    expanding_fusion = expanding_builder.build(
        family="fusion", scope=scope, validation_year=int(target_year)
    )
    report: dict[str, Any] = {"target_year": int(target_year), "checks": 0, "max_abs_diff": 0.0}
    train_len = len(scope.years)

    if tuple(expanding_fusion.features.years) != tuple(historical.years):
        raise ArtifactError(f"Historical/expanding calendars differ for {target_year}.")
    for index, (left_snapshot, right_snapshot) in enumerate(
        zip(expanding_fusion.features.tower_a_snapshots, historical.tower_a_snapshots)
    ):
        for field in ("x", "edge_index", "edge_attr"):
            _compare(
                report, f"tower_a[{index}].{field}",
                getattr(left_snapshot, field).detach().cpu().numpy(),
                getattr(right_snapshot, field).detach().cpu().numpy(),
                tolerance=tolerance,
            )
        _compare(report, f"tower_a[{index}].year", [left_snapshot.year], [right_snapshot.year], tolerance=tolerance)
    _compare_preprocessor(
        report, "tower_a_node",
        expanding_fusion.features.preprocessors.get("tower_a_node"),
        historical.preprocessors.get("tower_a_node"), tolerance=tolerance,
    )

    for name in ("x_econ", "x_conf", "x_soc"):
        _compare(
            report, f"tower_b.{name}", expanding_fusion.features.tower_b[name],
            historical.tower_b[name][:, :train_len], tolerance=tolerance,
        )
    for name in ("tower_b_econ", "tower_b_conf", "tower_b_social"):
        _compare_preprocessor(
            report, name,
            expanding_fusion.features.preprocessors.get(name),
            historical.preprocessors.get(name), tolerance=tolerance,
        )

    _compare(
        report, "tower_c_static", expanding_fusion.features.tower_c_static,
        historical.tower_c_static, tolerance=tolerance,
    )
    _compare(
        report, "tower_c_dynamic", expanding_fusion.features.tower_c_dynamic,
        historical.tower_c_dynamic[:, :, :train_len], tolerance=tolerance,
    )
    for name in ("tower_c_static", "tower_c_dynamic"):
        _compare_preprocessor(
            report, name,
            expanding_fusion.features.preprocessors.get(name),
            historical.preprocessors.get(name), tolerance=tolerance,
        )

    for family, variant in (
        ("minakawa_ggae_gravity", "ggae_gravity"),
        ("minakawa_mlp_paper", "mlp_paper"),
        ("minakawa_mlp_rich", "mlp_rich"),
    ):
        expanding = expanding_builder.build(
            family=family, scope=scope, validation_year=int(target_year)
        ).features
        _compare(
            report, f"{variant}.nodes", expanding.minakawa_variant_node_features[variant],
            historical.minakawa_variant_node_features[variant][:train_len], tolerance=tolerance,
        )
        _compare(
            report, f"{variant}.edges", expanding.minakawa_variant_edge_features[variant],
            historical.minakawa_variant_edge_features[variant][:train_len], tolerance=tolerance,
        )

    raw_nodes: dict[str, list[np.ndarray]] = {variant: [] for variant in MINAKAWA_VARIANTS}
    raw_edges: dict[str, list[np.ndarray]] = {variant: [] for variant in MINAKAWA_VARIANTS}
    for index, year in enumerate(scope.years):
        nodes, edges = build_minakawa_year_features(
            node_labels=scope.node_labels,
            feature_year=int(year),
            lag_state=scope.finite_state[index],
        )
        for variant in MINAKAWA_VARIANTS:
            raw_nodes[variant].append(nodes[variant])
            raw_edges[variant].append(edges[variant])
    _, _, historical_minakawa_preprocessors = fit_minakawa_preprocessors(
        {variant: np.stack(values, axis=0) for variant, values in raw_nodes.items()},
        {variant: np.stack(values, axis=0) for variant, values in raw_edges.items()},
        years=scope.years,
    )
    expanding_rich = expanding_builder.build(
        family="minakawa_mlp_rich", scope=scope, validation_year=int(target_year)
    ).features
    for name, reference in historical_minakawa_preprocessors.items():
        _compare_preprocessor(
            report, name, expanding_rich.preprocessors.get(name), reference,
            tolerance=tolerance,
        )

    expanding_rf = expanding_fusion.features
    _compare(report, "rf.train_x", expanding_rf.rf_train_x, historical.rf_train_x, tolerance=tolerance)
    _compare(report, "rf.train_y", expanding_rf.rf_train_y, historical.rf_train_y, tolerance=tolerance)
    _compare(report, "rf.train_years", expanding_rf.rf_train_years, historical.rf_train_years, tolerance=tolerance)
    _compare(report, "rf.validation_x", expanding_rf.rf_validation_x, historical.rf_validation_x, tolerance=tolerance)
    _compare(report, "rf.validation_pairs", expanding_rf.rf_validation_pairs, historical.rf_validation_pairs, tolerance=tolerance)

    expanding_gm = expanding_builder.build(
        family="gm_large", scope=scope, validation_year=int(target_year)
    ).features
    gm_years = (*tuple(scope.years), int(target_year))
    gm_state = np.concatenate([scope.finite_state, scope.finite_state[-1:]], axis=0)
    reference_train = _eligible_gm(build_gm_panel(
        node_labels=scope.node_labels, years=scope.years,
        target_indices=range(1, len(scope.years)), pair_mask=scope.training_edge_mask,
        state_flow=scope.finite_state, raw_targets=scope.raw_targets,
        observed_mask=scope.observed_mask,
    ))
    reference_prediction = build_gm_panel(
        node_labels=scope.node_labels, years=gm_years,
        target_indices=(len(scope.years),), pair_mask=scope.inference_mask,
        state_flow=gm_state,
    )
    gm_columns = [
        "Year", "Feature_Year", "Source_Index", "Destination_Index", *GM_BASE_COLUMNS, "period",
    ]
    _compare_frame(report, "gm.training", expanding_gm.gm_training_panel, reference_train, gm_columns, tolerance=tolerance)
    _compare_frame(report, "gm.prediction", expanding_gm.gm_prediction_panel, reference_prediction, gm_columns, tolerance=tolerance)
    report["intentional_unused_target_exogenous_difference"] = (
        "Established historical bundles also materialize validation-year exogenous rows; "
        "parity compares only cutoff-legal training arrays and target-free consumed prediction arrays."
    )
    return report


def run_historical_feature_parity(
    data_root: Path | str, *, tolerance: float = PARITY_TOLERANCE,
) -> dict[str, Any]:
    """Run the three-fold feature audit without HPO or model training."""
    root = Path(data_root).resolve()
    repository = ScopedRepository(root)
    historical_repository = ScopedFeatureRepository(repository)
    restore_source_cache = _install_audit_source_cache()
    try:
        folds = [
            _audit_fold(
                data_root=root, repository=repository, historical_repository=historical_repository,
                target_year=year, tolerance=float(tolerance),
            )
            for year in PARITY_YEARS
        ]
    finally:
        restore_source_cache()
    return {
        "schema_version": "historical_feature_parity_audit_v1",
        "status": "passed",
        "data_root": str(root),
        "folds": folds,
        "checks": int(sum(fold["checks"] for fold in folds)),
        "max_abs_diff": float(max(fold["max_abs_diff"] for fold in folds)),
        "tolerance": float(tolerance),
        "provenance_hashes_compared": False,
        "production_hpo_or_training_launched": False,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tolerance", type=float, default=PARITY_TOLERANCE)
    args = parser.parse_args(argv)
    result = run_historical_feature_parity(args.data_root, tolerance=args.tolerance)
    atomic_write_json(args.output, result)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
