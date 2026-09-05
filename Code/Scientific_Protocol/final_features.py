"""Authoritative, through-2018-only Tower/Fusion feature construction."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from .artifacts import ArtifactError, sha256_array, sha256_json
from .preprocessing import FittedPreprocessorBundle
from .features import FeatureProvenance, ScopedFeatureRepository, _finite_fill


@dataclass(frozen=True)
class FinalFeatureBundle:
    years: tuple[int, ...]
    tower_a_snapshots: tuple[Any, ...]
    tower_b: Mapping[str, np.ndarray]
    tower_c_static: np.ndarray
    tower_c_dynamic: np.ndarray
    fusion_rows: Mapping[str, np.ndarray]
    preprocessors: Mapping[str, FittedPreprocessorBundle]
    provenance: Mapping[str, FeatureProvenance]
    feature_contracts: Mapping[str, Mapping[str, Any]]
    feature_hash: str

    def __post_init__(self) -> None:
        if not self.years or max(self.years) != 2018 or min(self.years) != 1995:
            raise ArtifactError("Final feature bundle must be exactly the 1995--2018 calendar.")
        if any(p.fit_years[-1] > 2018 for p in self.preprocessors.values()):
            raise ArtifactError("Final feature preprocessing escaped the 2018 cutoff.")
        required_rows = {
            "target_index", "target_year", "source_idx", "destination_idx",
            "reference_log", "previous_log", "true_log",
        }
        if not required_rows <= set(self.fusion_rows):
            raise ArtifactError("Final Fusion row inventory is incomplete.")
        lengths = {len(np.asarray(self.fusion_rows[key])) for key in required_rows}
        if lengths == {0} or len(lengths) != 1:
            raise ArtifactError("Final Fusion row inventory is empty or misaligned.")
        if int(np.max(self.fusion_rows["target_year"])) > 2018:
            raise ArtifactError("Final Fusion rows contain a post-2018 target.")


def _pre(values: np.ndarray, name: str, years: tuple[int, ...]) -> tuple[np.ndarray, FittedPreprocessorBundle]:
    flat = _finite_fill(values).reshape(-1, values.shape[-1])
    names = tuple(f"{name}_{i}" for i in range(values.shape[-1]))
    pre = FittedPreprocessorBundle.fit_training_only(flat, feature_names=names, fit_years=years)
    return pre.transform(flat, feature_names=names).reshape(values.shape), pre


def build_final_feature_bundle(scope: Any, graph_dir: str) -> FinalFeatureBundle:
    """Build final inputs using Plan-1 feature sources, fitted on all final data.

    No fold/validation capability is constructed.  The final fit boundary is
    2018 because every eligible historical row is training data in Plan 2.
    """
    from .scoped_data import ScopedRepository
    from Gravity.get import get_dyadic_resistance, get_migration_stock_matrix
    from torch_geometric.data import Data
    from Centralities.core import compute_node_centralities, compute_node_centralities_directed
    import torch

    years = tuple(int(y) for y in scope.years)
    if years != tuple(range(1995, 2019)):
        raise ArtifactError("Final feature builder requires the complete 1995--2018 scope.")
    source = ScopedFeatureRepository(ScopedRepository(graph_dir, max_allowed_year=2018))
    econ, conf, social = source._load_node_features(years)
    econ_s, econ_p = _pre(econ, "tower_b_econ", years)
    conf_s, conf_p = _pre(conf, "tower_b_conf", years)
    social_s, social_p = _pre(social, "tower_b_social", years)
    tower_b = {"x_econ": econ_s.transpose(1, 0, 2), "x_conf": conf_s.transpose(1, 0, 2), "x_soc": social_s.transpose(1, 0, 2)}

    labels = list(scope.node_labels)
    resistance = _finite_fill(get_dyadic_resistance(labels, 2000))
    resistance[:, :, 0] = np.log1p(np.maximum(resistance[:, :, 0], 0.0))
    static, static_p = _pre(resistance[:, :, :4], "tower_c_static", years)
    dynamic = []
    for index, year in enumerate(years):
        current = _finite_fill(get_dyadic_resistance(labels, year))
        stock = np.log1p(np.maximum(_finite_fill(get_migration_stock_matrix(labels, year)), 0.0))
        dynamic.append(np.stack([np.log1p(np.maximum(scope.finite_state[index], 0.0)), current[:, :, 4], stock], axis=-1))
    dyn_raw = np.stack(dynamic, axis=2)
    dyn, dyn_p = _pre(dyn_raw, "tower_c_dynamic", years)

    topo, edge_rows = [], []
    static_distance = resistance[:, :, 0]
    for state in scope.finite_state:
        binary = (state > 0).astype(np.float64)
        topo.append(_finite_fill(np.hstack([compute_node_centralities(binary, use_weights=False), compute_node_centralities_directed(state, use_weights=True)])))
        rows, cols = np.where(binary > 0)
        if not len(rows):
            raise ArtifactError("Final Tower-A snapshot has no edges.")
        edge_rows.append((rows, cols, np.log1p(np.maximum(state[rows, cols], 0.0)), static_distance[rows, cols]))
    topo_raw = np.stack(topo)
    topo_s, topo_p = _pre(topo_raw, "tower_a_node", years)
    snapshots = []
    for year, node_values, (rows, cols, flow, distance) in zip(years, topo_s, edge_rows):
        flow_scale, distance_scale = flow.std() or 1.0, distance.std() or 1.0
        edge_attr = np.stack([(flow - flow.mean()) / flow_scale, (distance - distance.mean()) / distance_scale], axis=1)
        snapshots.append(Data(x=torch.as_tensor(node_values, dtype=torch.float32), edge_index=torch.as_tensor(np.stack([rows, cols]), dtype=torch.long), edge_attr=torch.as_tensor(edge_attr, dtype=torch.float32), year=year))

    fusion_blocks: dict[str, list[np.ndarray]] = {
        key: [] for key in (
            "target_index", "target_year", "source_idx", "destination_idx",
            "reference_log", "previous_log", "true_log",
        )
    }
    for target_index in range(5, len(years)):
        eligible = (
            np.asarray(scope.training_edge_mask, dtype=bool)
            & np.asarray(scope.observed_mask[target_index], dtype=bool)
            & np.asarray(scope.observed_mask[target_index - 1], dtype=bool)
            & np.isfinite(scope.raw_targets[target_index])
            & np.isfinite(scope.raw_targets[target_index - 1])
        )
        rows, cols = np.where(eligible)
        if not len(rows):
            continue
        history = np.asarray(
            scope.finite_state[target_index - 5:target_index, rows, cols],
            dtype=np.float64,
        )
        if not np.all(np.isfinite(history)) or np.any(history < 0):
            raise ArtifactError("Final rolling-reference history is invalid.")
        fusion_blocks["target_index"].append(
            np.full(len(rows), target_index, dtype=np.int64)
        )
        fusion_blocks["target_year"].append(
            np.full(len(rows), years[target_index], dtype=np.int64)
        )
        fusion_blocks["source_idx"].append(rows.astype(np.int64))
        fusion_blocks["destination_idx"].append(cols.astype(np.int64))
        fusion_blocks["reference_log"].append(
            np.log1p(history).mean(axis=0).astype(np.float32)
        )
        fusion_blocks["previous_log"].append(
            np.log1p(scope.raw_targets[target_index - 1, rows, cols]).astype(np.float32)
        )
        fusion_blocks["true_log"].append(
            np.log1p(scope.raw_targets[target_index, rows, cols]).astype(np.float32)
        )
    if not fusion_blocks["target_index"]:
        raise ArtifactError("Final feature builder found no eligible Fusion rows.")
    fusion_rows = {
        key: np.concatenate(blocks, axis=0) for key, blocks in fusion_blocks.items()
    }
    preprocessors = {"tower_a_node": topo_p, "tower_b_econ": econ_p, "tower_b_conf": conf_p, "tower_b_social": social_p, "tower_c_static": static_p, "tower_c_dynamic": dyn_p}
    values = {"tower_a_node": topo_s, "tower_b_econ": tower_b["x_econ"], "tower_b_conf": tower_b["x_conf"], "tower_b_social": tower_b["x_soc"], "tower_c_static": static, "tower_c_dynamic": dyn}
    provenance = {name: FeatureProvenance(name=name, temporal_meaning="final through-2018 training feature", earliest_available_year=1995, latest_available_year=2018, validation_prediction_time_available=False, fit_transform_boundary=2018, missingness_policy="finite_source_or_zero_with_audit", scaler_fit_rows=preprocessors[name].fit_row_count, feature_order=preprocessors[name].feature_names, source_identifier=str(graph_dir), source_hash=sha256_array(value), fold_derived_hash=sha256_json({"name": name, "preprocessor": preprocessors[name].fingerprint})) for name, value in values.items()}
    contracts: dict[str, Mapping[str, Any]] = {
        "tower_a": {
            "node_feature_order": list(topo_p.feature_names),
            "edge_feature_order": ["standardized_log_flow", "standardized_log_distance"],
            "snapshot_years": list(years),
        },
        "tower_b": {
            "branch_order": ["economic", "conflict", "social"],
            "feature_order": {
                "economic": list(econ_p.feature_names),
                "conflict": list(conf_p.feature_names),
                "social": list(social_p.feature_names),
            },
        },
        "tower_c": {
            "static_feature_order": list(static_p.feature_names),
            "dynamic_feature_order": list(dyn_p.feature_names),
            "dynamic_axis": "source,destination,time,feature",
        },
        "fusion": {
            "key_order": ["target_year", "source_idx", "destination_idx"],
            "rolling_reference": "mean(log1p(finite_state[t-5:t]))",
            "row_count": int(len(fusion_rows["target_year"])),
            "target_years": sorted(
                np.unique(fusion_rows["target_year"]).astype(int).tolist()
            ),
        },
    }
    feature_hash = sha256_json({
        "features": {
            name: {
                "source": p.source_hash,
                "preprocessor": preprocessors[name].fingerprint,
            }
            for name, p in provenance.items()
        },
        "fusion_rows": {
            key: sha256_array(value) for key, value in sorted(fusion_rows.items())
        },
        "contracts": contracts,
    })
    return FinalFeatureBundle(
        years, tuple(snapshots), tower_b, static, dyn, fusion_rows,
        preprocessors, provenance, contracts, feature_hash,
    )
