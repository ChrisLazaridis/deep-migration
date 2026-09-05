"""Fold-scoped feature construction for Plan-1 model families.

This module is the HPO data boundary: it materializes only 1995 through the
fold validation year and fits every transform on years strictly before that
validation year.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .artifacts import ArtifactError, sha256_array, sha256_json
from .constants import DevelopmentFold, START_YEAR
from .folds import FoldBundle
from .preprocessing import FittedPreprocessorBundle
from .scoped_data import ScopedRepository

RF_FEATURE_COLUMNS = ("lag_log1p_flow",)


def rf_feature_matrix(previous_flow: np.ndarray) -> np.ndarray:
    values = np.asarray(previous_flow, dtype=np.float64).reshape(-1)
    if np.any(~np.isfinite(values)) or np.any(values < 0):
        raise ArtifactError("RF lag feature requires finite non-negative prior state.")
    return np.log1p(values).reshape(-1, 1)


def build_rf_feature_rows(
    *,
    raw_targets: np.ndarray,
    observed_mask: np.ndarray,
    finite_state: np.ndarray,
    training_edge_mask: np.ndarray,
    years: Sequence[int],
) -> Any:
    """Authoritative RF row builder shared by HPO and teacher production."""
    import pandas as pd

    raw = np.asarray(raw_targets)
    observed = np.asarray(observed_mask, dtype=bool)
    state = np.asarray(finite_state)
    mask = np.asarray(training_edge_mask, dtype=bool)
    year_values = tuple(int(year) for year in years)
    if not (raw.shape == observed.shape == state.shape):
        raise ArtifactError("RF source tensors have incompatible shapes.")
    if raw.shape[0] != len(year_values) or raw.shape[1:] != mask.shape:
        raise ArtifactError("RF source calendar/mask has incompatible shape.")
    records = []
    for target_index in range(1, len(year_values)):
        previous = state[target_index - 1]
        rows, cols = np.where(mask & np.isfinite(previous) & (previous >= 0))
        features = rf_feature_matrix(previous[rows, cols])
        for offset, (source, destination) in enumerate(zip(rows, cols)):
            target_available = bool(
                observed[target_index, source, destination]
                and np.isfinite(raw[target_index, source, destination])
            )
            records.append({
                "year": year_values[target_index],
                "source_idx": int(source),
                "destination_idx": int(destination),
                RF_FEATURE_COLUMNS[0]: float(features[offset, 0]),
                "target_log": (
                    float(np.log1p(raw[target_index, source, destination]))
                    if target_available
                    else np.nan
                ),
                "target_available": target_available,
                "fitted_feature_eligible": True,
            })
    frame = pd.DataFrame.from_records(records)
    if frame.empty:
        raise ArtifactError("Authoritative RF feature builder produced no rows.")
    return frame


@dataclass(frozen=True)
class FeatureProvenance:
    name: str
    temporal_meaning: str
    earliest_available_year: int
    latest_available_year: int
    validation_prediction_time_available: bool
    fit_transform_boundary: int
    missingness_policy: str
    scaler_fit_rows: int
    feature_order: tuple[str, ...]
    source_identifier: str
    source_hash: str
    fold_derived_hash: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "temporal_meaning": self.temporal_meaning,
            "earliest_available_year": self.earliest_available_year,
            "latest_available_year": self.latest_available_year,
            "validation_prediction_time_available": self.validation_prediction_time_available,
            "fit_transform_boundary": self.fit_transform_boundary,
            "missingness_policy": self.missingness_policy,
            "scaler_fit_rows": self.scaler_fit_rows,
            "feature_order": list(self.feature_order),
            "source_identifier": self.source_identifier,
            "source_hash": self.source_hash,
            "fold_derived_hash": self.fold_derived_hash,
        }


@dataclass(frozen=True)
class FoldFeatureBundle:
    """All target-free model inputs for one fold."""

    fold_id: str
    years: tuple[int, ...]
    tower_a_snapshots: tuple[Any, ...]
    tower_b: Mapping[str, np.ndarray]
    tower_c_static: np.ndarray
    tower_c_dynamic: np.ndarray
    minakawa_node_features: np.ndarray
    minakawa_edge_features: np.ndarray
    minakawa_variant_node_features: Mapping[str, np.ndarray]
    minakawa_variant_edge_features: Mapping[str, np.ndarray]
    rf_train_x: np.ndarray
    rf_train_y: np.ndarray
    rf_train_years: np.ndarray
    rf_validation_x: np.ndarray
    rf_validation_pairs: np.ndarray
    preprocessors: Mapping[str, FittedPreprocessorBundle]
    provenance: Mapping[str, FeatureProvenance]
    # Optional diagnostic only.  Canonical execution validates structural
    # metadata, never equality of a content identity string.
    feature_hash: str = ""
    production_eligible: bool = True
    scope_mode: str = "development"
    structural_metadata: Mapping[str, Any] | None = None
    # Optional rolling comparison payload.  Keeping this on the data bundle
    # lets the sealed provider publish the exact GM panel without importing a
    # trainer or reopening target truth.
    gm_training_panel: Any | None = None
    gm_prediction_panel: Any | None = None

    def assert_fold_safe(self, fold: DevelopmentFold) -> None:
        if self.fold_id != fold.fold_id:
            raise ArtifactError("Feature bundle belongs to a different fold.")
        if self.scope_mode == "development" and any(year >= 2019 for year in self.years):
            raise ArtifactError("Feature bundle includes prohibited outer-test years.")
        for record in self.provenance.values():
            if record.latest_available_year > fold.validation_year:
                raise ArtifactError(f"Feature {record.name} reads after validation year.")
            if record.fit_transform_boundary >= fold.validation_year:
                raise ArtifactError(f"Feature {record.name} fits at or after validation year.")


def _finite_fill(values: np.ndarray, *, fill: float = 0.0) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64)
    return np.nan_to_num(result, nan=fill, posinf=fill, neginf=fill)


class ScopedFeatureRepository:
    """Build real feature tensors without constructing a full-period factory."""

    def __init__(self, repository: ScopedRepository, *, feature_root: Path | str | None = None) -> None:
        self.repository = repository
        self.feature_root = Path(feature_root) if feature_root is not None else Path(__file__).resolve().parents[1]
        self.labels = tuple(repository.node_universe.labels)

    @property
    def graph_dir(self) -> Path:
        return self.repository.graph_dir

    def _years(self, fold: DevelopmentFold, *, include_validation: bool = True) -> tuple[int, ...]:
        end = fold.validation_year if include_validation else fold.train_end_year
        if end >= 2019:
            raise ArtifactError("Feature construction cannot request outer-test years.")
        return tuple(range(START_YEAR, end + 1))

    def _load_node_features(self, years: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Load Tower-B branches from one year at a time."""
        try:
            from Gravity.get import get_conflict_data, get_gravity_data, get_node_culture
        except ImportError as exc:  # pragma: no cover - environment diagnostic
            raise ArtifactError("Gravity feature dependencies are unavailable.") from exc

        econ_names = ("GDP_per_capita", "Inflation", "Unemployment", "FDI_Inflows", "Trade_Perc_GDP")
        conf_names = ("conflict_deaths_log", "is_war", "is_conflict")
        social_names = ("Population", "Urban_Pop_Perc", "Fem_Labor_Part", "Under5_Mortality_Rate", "Life_Expectancy_WDI")
        econ, conf, social = [], [], []
        conflict_all = get_conflict_data()
        for year in years:
            cols = list(dict.fromkeys((*econ_names, *social_names)))
            gravity = get_gravity_data(countries=list(self.labels), features=cols, year=int(year))
            if gravity is None or gravity.empty:
                gravity = None
            if gravity is None:
                grav = np.zeros((len(self.labels), len(cols)), dtype=np.float64)
                grav_columns = cols
            else:
                gravity = gravity.set_index("iso3").reindex(self.labels)
                grav_columns = [column for column in cols if column in gravity.columns]
                grav = _finite_fill(gravity.reindex(columns=cols).to_numpy(dtype=np.float64))
            col_index = {name: idx for idx, name in enumerate(cols)}
            for name in ("GDP_per_capita", "Population"):
                if name in col_index:
                    idx = col_index[name]
                    grav[:, idx] = np.log1p(np.maximum(grav[:, idx], 0.0))
            econ.append(grav[:, [col_index[name] for name in econ_names]])
            social_grav = grav[:, [col_index[name] for name in social_names]]
            culture = _finite_fill(get_node_culture(list(self.labels), int(year)), fill=0.0)
            social.append(np.hstack([social_grav, culture]))
            if conflict_all is None or len(conflict_all) == 0:
                conf.append(np.zeros((len(self.labels), len(conf_names)), dtype=np.float64))
            else:
                current = conflict_all.loc[conflict_all["year"].astype(int) == int(year)].set_index("iso3")
                conf.append(_finite_fill(current.reindex(self.labels).reindex(columns=conf_names).to_numpy(dtype=np.float64)))
        return np.stack(econ), np.stack(conf), np.stack(social)

    def _fit_transform_branches(self, branches: tuple[np.ndarray, ...], years: tuple[int, ...], fold: DevelopmentFold):
        out, preprocessors = [], {}
        train_len = fold.train_end_year - START_YEAR + 1
        for name, values in zip(("tower_b_econ", "tower_b_conf", "tower_b_social"), branches):
            # Values are (time, node, feature).  Fit only the training years.
            raw = _finite_fill(values)
            train_rows = raw[:train_len].reshape(-1, raw.shape[-1])
            names = tuple(f"{name}_{i}" for i in range(raw.shape[-1]))
            pre = FittedPreprocessorBundle.fit_for_fold(
                train_rows, feature_names=names, fit_years=years[:train_len], validation_year=fold.validation_year,
            )
            transformed = pre.transform(raw.reshape(-1, raw.shape[-1]), feature_names=names).reshape(raw.shape)
            out.append(transformed.transpose(1, 0, 2))  # (node,time,feature)
            preprocessors[name] = pre
        return tuple(out), preprocessors

    def _load_static_resistance(self) -> np.ndarray:
        from Gravity.get import get_dyadic_resistance
        resistance = _finite_fill(get_dyadic_resistance(list(self.labels), 2000))
        resistance[:, :, 0] = np.log1p(np.maximum(resistance[:, :, 0], 0.0))
        return resistance

    def _build_tower_a(self, states: np.ndarray, years: tuple[int, ...], train_end_idx: int):
        from torch_geometric.data import Data
        from Centralities.core import compute_node_centralities, compute_node_centralities_directed
        from Gravity.get import get_static_distance_matrix
        topo_raw, edge_raw = [], []
        static_distance = _finite_fill(get_static_distance_matrix(list(self.labels)))
        static_distance = np.log1p(np.maximum(static_distance, 0.0))
        for state in states:
            binary = (state > 0).astype(np.float64)
            topo = np.hstack([
                compute_node_centralities(binary, use_weights=False),
                compute_node_centralities_directed(state, use_weights=True),
            ])
            topo_raw.append(_finite_fill(topo))
            rows, cols = np.where(binary > 0)
            flow = np.log1p(np.maximum(state[rows, cols], 0.0))
            dist = static_distance[rows, cols]
            edge_raw.append((rows, cols, flow, dist))
        topo_train = np.vstack(topo_raw[:train_end_idx + 1])
        names = tuple(f"tower_a_node_{i}" for i in range(topo_train.shape[1]))
        pre = FittedPreprocessorBundle.fit_for_fold(
            topo_train, feature_names=names, fit_years=years[:train_end_idx + 1], validation_year=years[-1],
        )
        snapshots = []
        for year, node_values, edge in zip(years, topo_raw, edge_raw):
            rows, cols, flow, dist = edge
            node_scaled = pre.transform(node_values, feature_names=names)
            flow_mean, flow_scale = flow[:].mean(), flow[:].std() or 1.0
            dist_mean, dist_scale = dist[:].mean(), dist[:].std() or 1.0
            edge_attr = np.stack([(flow - flow_mean) / flow_scale, (dist - dist_mean) / dist_scale], axis=1)
            snapshots.append(Data(
                x=__import__("torch").as_tensor(node_scaled, dtype=__import__("torch").float32),
                edge_index=__import__("torch").as_tensor(np.stack([rows, cols]), dtype=__import__("torch").long),
                edge_attr=__import__("torch").as_tensor(edge_attr, dtype=__import__("torch").float32),
                year=int(year),
            ))
        return tuple(snapshots), pre

    def _build_minakawa_features(self, years: tuple[int, ...], states: np.ndarray, fold: DevelopmentFold):
        """Build the exact paper/rich feature sets used by the repository model."""
        from Gravity.get import get_conflict_data, get_dyadic_resistance, get_gravity_data, get_migration_stock_matrix, get_node_culture
        node_paper, node_rich, edge_paper, edge_rich = [], [], [], []
        conflict_all = get_conflict_data()
        node_names = ("GDP_per_capita", "Population", "Inflation", "Unemployment", "FDI_Inflows", "Trade_Perc_GDP", "Urban_Pop_Perc", "Fem_Labor_Part", "Under5_Mortality_Rate", "Life_Expectancy_WDI")
        for idx, year in enumerate(years):
            frame = get_gravity_data(countries=list(self.labels), year=int(year), features=list(node_names))
            if frame is None or frame.empty:
                frame = __import__("pandas").DataFrame({"iso3": self.labels})
            frame = frame.set_index("iso3").reindex(self.labels)
            columns = {}
            for name in node_names:
                value = __import__("pandas").to_numeric(frame[name], errors="coerce") if name in frame else __import__("pandas").Series(np.nan, index=self.labels)
                finite = value.replace([np.inf, -np.inf], np.nan).dropna()
                columns[name] = value.replace([np.inf, -np.inf], np.nan).fillna(float(finite.median()) if len(finite) else 0.0).to_numpy(dtype=np.float64)
            log_gdp = np.log(np.maximum(columns["GDP_per_capita"], 1e-9))
            log_pop = np.log(np.maximum(columns["Population"], 1e-9))
            log_mass = log_gdp + log_pop
            node_paper.append(log_mass[:, None])
            rich = [log_mass, log_gdp, log_pop, columns["Inflation"], columns["Unemployment"],
                    np.sign(columns["FDI_Inflows"]) * np.log1p(np.abs(columns["FDI_Inflows"])),
                    np.sign(columns["Trade_Perc_GDP"]) * np.log1p(np.abs(columns["Trade_Perc_GDP"])),
                    columns["Urban_Pop_Perc"], columns["Fem_Labor_Part"],
                    np.sign(columns["Under5_Mortality_Rate"]) * np.log1p(np.abs(columns["Under5_Mortality_Rate"])),
                    columns["Life_Expectancy_WDI"]]
            if conflict_all is not None and len(conflict_all):
                current = conflict_all.loc[conflict_all["year"].astype(int) == int(year)].set_index("iso3").reindex(self.labels)
            else:
                current = __import__("pandas").DataFrame(index=self.labels)
            for name in ("conflict_deaths_log", "is_conflict", "is_war"):
                if name not in current:
                    current[name] = 0.0
                rich.append(__import__("pandas").to_numeric(current[name], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64))
            culture = _finite_fill(get_node_culture(list(self.labels), int(year)))
            rich.extend([culture[:, column] for column in range(culture.shape[1])])
            node_rich.append(np.nan_to_num(np.stack(rich, axis=1), nan=0.0, posinf=0.0, neginf=0.0))

            resistance = _finite_fill(get_dyadic_resistance(list(self.labels), int(year)))
            log_distance = np.log(np.maximum(resistance[:, :, 0], 1e-9))
            node_state = states[idx]
            stock = np.log1p(np.maximum(_finite_fill(get_migration_stock_matrix(list(self.labels), int(year))), 0.0))
            rich_edge = np.stack([
                log_distance, resistance[:, :, 1], resistance[:, :, 2], resistance[:, :, 3], resistance[:, :, 4],
                stock, np.log1p(np.maximum(node_state, 0.0)),
            ], axis=-1)
            edge_paper.append(log_distance[:, :, None])
            edge_rich.append(np.nan_to_num(rich_edge, nan=0.0, posinf=0.0, neginf=0.0))
        node_values = {
            "ggae_gravity": np.stack(node_paper, axis=0),
            "mlp_paper": np.stack(node_paper, axis=0),
            "mlp_rich": np.stack(node_rich, axis=0),
        }
        edge_values = {
            "ggae_gravity": np.stack(edge_paper, axis=0),
            "mlp_paper": np.stack(edge_paper, axis=0),
            "mlp_rich": np.stack(edge_rich, axis=0),
        }
        # Rich scalers fit only historical feature years, then transform the
        # target-free validation-year feature slice.
        rich_node = node_values["mlp_rich"]
        rich_edge = edge_values["mlp_rich"]
        node_names_out = tuple(f"minakawa_rich_node_{i}" for i in range(rich_node.shape[-1]))
        edge_names_out = tuple(f"minakawa_rich_edge_{i}" for i in range(rich_edge.shape[-1]))
        node_pre = FittedPreprocessorBundle.fit_for_fold(
            rich_node[:-1].reshape(-1, rich_node.shape[-1]), feature_names=node_names_out,
            fit_years=years[:-1], validation_year=fold.validation_year,
        )
        edge_pre = FittedPreprocessorBundle.fit_for_fold(
            rich_edge[:-1].reshape(-1, rich_edge.shape[-1]), feature_names=edge_names_out,
            fit_years=years[:-1], validation_year=fold.validation_year,
        )
        node_values["mlp_rich"] = node_pre.transform(rich_node.reshape(-1, rich_node.shape[-1]), feature_names=node_names_out).reshape(rich_node.shape)
        edge_values["mlp_rich"] = edge_pre.transform(rich_edge.reshape(-1, rich_edge.shape[-1]), feature_names=edge_names_out).reshape(rich_edge.shape)
        return node_values, edge_values

    def build(self, fold_bundle: FoldBundle) -> FoldFeatureBundle:
        fold = fold_bundle.fold
        fold_bundle_capability = fold_bundle.adapter_capability()
        years = self._years(fold, include_validation=True)
        if years[-1] != fold.validation_year:
            raise ArtifactError("Scoped feature calendar does not reach validation year.")
        econ, conf, social = self._load_node_features(years)
        (econ_t, conf_t, social_t), preprocessors = self._fit_transform_branches((econ, conf, social), years, fold)

        train_state = fold_bundle.training.finite_state
        validation_state = fold_bundle.prediction.state_before
        states = np.concatenate([train_state, validation_state[None, :, :]], axis=0)
        # train_state already ends at train_end; the appended state is the
        # target-free prediction-time state for validation.
        resistance = self._load_static_resistance()
        static = resistance[:, :, :4]
        static_flat = static.reshape(-1, static.shape[-1])
        static_pre = FittedPreprocessorBundle.fit_for_fold(
            static_flat, feature_names=tuple(f"tower_c_static_{i}" for i in range(static.shape[-1])),
            fit_years=years[:-1], validation_year=fold.validation_year,
        )
        static_scaled = static_pre.transform(static_flat, feature_names=static_pre.feature_names).reshape(static.shape)
        preprocessors["tower_c_static"] = static_pre

        dyn = []
        for idx, year in enumerate(years):
            # Visa/policy is a prediction-time exogenous covariate; flow is
            # always the model-private state, never target truth for val.
            from Gravity.get import get_dyadic_resistance, get_migration_stock_matrix
            resistance_year = _finite_fill(get_dyadic_resistance(list(self.labels), int(year)))
            stock = np.log1p(np.maximum(_finite_fill(get_migration_stock_matrix(list(self.labels), int(year))), 0.0))
            dyn.append(np.stack([np.log1p(np.maximum(states[idx], 0.0)), resistance_year[:, :, 4], stock], axis=-1))
        dyn = np.stack(dyn, axis=0).transpose(1, 2, 0, 3)
        dyn_train = dyn[:, :, : len(years) - 1].reshape(-1, 3)
        dyn_pre = FittedPreprocessorBundle.fit_for_fold(
            dyn_train, feature_names=("log_state", "visa", "log_stock"), fit_years=years[:-1], validation_year=fold.validation_year,
        )
        dyn_scaled = dyn_pre.transform(dyn.reshape(-1, 3), feature_names=dyn_pre.feature_names).reshape(dyn.shape)
        preprocessors["tower_c_dynamic"] = dyn_pre

        tower_a, tower_a_pre = self._build_tower_a(states, years, len(years) - 2)
        preprocessors["tower_a_node"] = tower_a_pre
        minakawa_nodes, minakawa_edges = self._build_minakawa_features(years, states, fold)

        # HPO and teacher generation share this exact ordered RF schema.
        rf_frame = build_rf_feature_rows(
            raw_targets=fold_bundle.training.raw_targets,
            observed_mask=fold_bundle.training.observed_mask,
            finite_state=fold_bundle.training.finite_state,
            training_edge_mask=fold_bundle.training_edge_mask,
            years=fold_bundle.training.years,
        )
        fitted = rf_frame["target_available"].astype(bool).to_numpy()
        if not fitted.any():
            raise ArtifactError("Fold has no eligible RF training rows.")
        rf_x = rf_frame.loc[fitted, list(RF_FEATURE_COLUMNS)].to_numpy(dtype=np.float64)
        rf_y = rf_frame.loc[fitted, "target_log"].to_numpy(dtype=np.float64)
        rf_year = rf_frame.loc[fitted, "year"].to_numpy(dtype=int)
        src_v, dst_v = np.where(fold_bundle.prediction_eligible)
        rf_val_x = rf_feature_matrix(
            fold_bundle.prediction.state_before[src_v, dst_v]
        )
        rf_pairs = np.stack([src_v, dst_v], axis=1).astype(np.int64)

        node_features = np.concatenate([econ_t[:, :-1], conf_t[:, :-1], social_t[:, :-1]], axis=-1)
        edge_features = np.concatenate([static_scaled[:, :, None, :].repeat(len(years), axis=2), dyn_scaled], axis=-1)
        provenance: dict[str, FeatureProvenance] = {}
        for name, values, order, meaning in (
            ("tower_b_econ", econ_t, tuple(f"econ_{i}" for i in range(econ_t.shape[-1])), "annual destination-node economic covariates"),
            ("tower_b_conf", conf_t, tuple(f"conf_{i}" for i in range(conf_t.shape[-1])), "annual destination-node conflict covariates"),
            ("tower_b_social", social_t, tuple(f"social_{i}" for i in range(social_t.shape[-1])), "annual destination-node social/culture covariates"),
            ("tower_c_static", static_scaled, tuple(f"static_{i}" for i in range(static_scaled.shape[-1])), "time-invariant dyadic resistance"),
            ("tower_c_dynamic", dyn_scaled, ("log_state", "visa", "log_stock"), "causal edge history and known policy/stock features"),
            ("rf_lag", rf_x, RF_FEATURE_COLUMNS, "one-year lagged model-state flow"),
        ):
            source_hash = sha256_json({"name": name, "years": list(years), "values": sha256_array(values)})
            provenance[name] = FeatureProvenance(
                name=name, temporal_meaning=meaning, earliest_available_year=years[0],
                latest_available_year=years[-1], validation_prediction_time_available=True,
                fit_transform_boundary=fold.train_end_year, missingness_policy="finite_source_or_zero_with_audit",
                scaler_fit_rows=int(preprocessors.get(name, preprocessors.get("tower_c_dynamic", next(iter(preprocessors.values())))).fit_row_count),
                feature_order=order, source_identifier=str(self.feature_root), source_hash=source_hash,
                fold_derived_hash=sha256_json({"fold": fold.fold_id, "source": source_hash, "preprocessors": {k: v.fingerprint for k, v in preprocessors.items()}}),
            )
        minakawa_orders = {
            "ggae_gravity": (("log_gdp_plus_log_population",), ("log_distance",)),
            "mlp_paper": (("log_gdp_plus_log_population",), ("log_distance",)),
            "mlp_rich": (
                ("log_gdp_plus_log_population", "log_gdp_per_capita", "log_population", "inflation", "unemployment", "signed_log_fdi", "signed_log_trade", "urban_population", "female_labor", "signed_log_under5_mortality", "life_expectancy", "conflict_deaths_log", "is_conflict", "is_war", "culture_0", "culture_1", "culture_2", "culture_3", "culture_4", "culture_5"),
                ("log_distance", "border", "language", "colony", "visa", "log_stock", "lag_log_flow"),
            ),
        }
        for variant, (node_order, edge_order) in minakawa_orders.items():
            for suffix, values, order in (("node", minakawa_nodes[variant], node_order), ("edge", minakawa_edges[variant], edge_order)):
                source_hash = sha256_json({"name": f"minakawa_{variant}_{suffix}", "years": list(years), "values": sha256_array(values)})
                provenance[f"minakawa_{variant}_{suffix}"] = FeatureProvenance(
                    name=f"minakawa_{variant}_{suffix}", temporal_meaning="one-year-lagged gravity/GGAE feature", earliest_available_year=years[0], latest_available_year=years[-1],
                    validation_prediction_time_available=True, fit_transform_boundary=fold.train_end_year,
                    missingness_policy="per-year median for gravity, zero for conflict/culture, finite state fallback",
                    scaler_fit_rows=int(np.prod(values[:-1].shape[:-1])), feature_order=tuple(order), source_identifier=str(self.feature_root), source_hash=source_hash,
                    fold_derived_hash=sha256_json({"fold": fold.fold_id, "source": source_hash}),
                )
        feature_hash = sha256_json({"fold": fold.fold_id, "provenance": {k: v.to_dict() for k, v in provenance.items()}})
        bundle = FoldFeatureBundle(
            fold_id=fold.fold_id, years=years, tower_a_snapshots=tower_a,
            tower_b={"x_econ": econ_t, "x_conf": conf_t, "x_soc": social_t},
            tower_c_static=static_scaled, tower_c_dynamic=dyn_scaled,
            minakawa_node_features=node_features, minakawa_edge_features=edge_features,
            minakawa_variant_node_features=minakawa_nodes, minakawa_variant_edge_features=minakawa_edges,
            rf_train_x=rf_x, rf_train_y=rf_y, rf_train_years=rf_year,
            rf_validation_x=rf_val_x, rf_validation_pairs=rf_pairs,
            preprocessors=preprocessors, provenance=provenance, feature_hash=feature_hash,
        )
        bundle.assert_fold_safe(fold)
        return bundle


def synthetic_feature_bundle(fold_bundle: FoldBundle, *, seed: int = 7) -> FoldFeatureBundle:
    """Small explicit test-only feature bundle; never production eligible."""
    rng = np.random.default_rng(seed)
    cap = fold_bundle.adapter_capability()
    n = len(cap.training.node_labels)
    t = len(cap.training.years) + 1
    from torch_geometric.data import Data
    import torch
    states = np.concatenate([
        cap.training.finite_state,
        cap.prediction.state_before[None, :, :],
    ])
    snapshots = []
    for year, state in zip((*cap.training.years, cap.validation_year), states):
        rows, cols = np.where(state > 0)
        if len(rows) == 0:
            rows = np.arange(n - 1, dtype=int)
            cols = rows + 1
        node_values = np.column_stack([
            state.sum(axis=1), state.sum(axis=0),
            (state > 0).sum(axis=1), (state > 0).sum(axis=0),
        ]).astype(np.float32)
        edge_values = np.stack([
            np.log1p(np.maximum(state[rows, cols], 0.0)),
            np.ones(len(rows)),
        ], axis=1).astype(np.float32)
        snapshots.append(Data(
            x=torch.as_tensor(node_values),
            edge_index=torch.as_tensor(np.stack([rows, cols]), dtype=torch.long),
            edge_attr=torch.as_tensor(edge_values),
            year=int(year),
        ))
    pairs = np.array(np.where(cap.prediction.prediction_eligible)).T
    x = rng.normal(size=(max(8, len(pairs)), 1))
    y = rng.normal(size=len(x))
    provenance = {
        "synthetic": FeatureProvenance(
            name="synthetic", temporal_meaning="test fixture", earliest_available_year=START_YEAR,
            latest_available_year=cap.validation_year, validation_prediction_time_available=True,
            fit_transform_boundary=cap.train_end_year, missingness_policy="explicit_fixture",
            scaler_fit_rows=len(x), feature_order=("x",), source_identifier="test_fixture",
            source_hash=sha256_array(x), fold_derived_hash=sha256_json({"fold": cap.fold_id, "x": sha256_array(x)}),
        )
    }
    return FoldFeatureBundle(
        fold_id=cap.fold_id, years=tuple(range(START_YEAR, cap.validation_year + 1)),
        tower_a_snapshots=tuple(snapshots), tower_b={"x_econ": rng.normal(size=(n, t, 2)), "x_conf": rng.normal(size=(n, t, 2)), "x_soc": rng.normal(size=(n, t, 2))},
        tower_c_static=rng.normal(size=(n, n, 2)), tower_c_dynamic=rng.normal(size=(n, n, t, 2)),
        minakawa_node_features=rng.normal(size=(n, 3)), minakawa_edge_features=rng.normal(size=(n, n, 2)),
        minakawa_variant_node_features={"ggae_gravity": rng.normal(size=(t, n, 1)), "mlp_paper": rng.normal(size=(t, n, 1)), "mlp_rich": rng.normal(size=(t, n, 20))},
        minakawa_variant_edge_features={"ggae_gravity": rng.normal(size=(t, n, n, 1)), "mlp_paper": rng.normal(size=(t, n, n, 1)), "mlp_rich": rng.normal(size=(t, n, n, 7))},
        rf_train_x=x, rf_train_y=y, rf_train_years=np.full(len(x), cap.train_end_year),
        rf_validation_x=rng.normal(size=(len(pairs), 1)), rf_validation_pairs=pairs,
        preprocessors={}, provenance=provenance, feature_hash=sha256_json({"synthetic": True, "fold": cap.fold_id}),
        production_eligible=False,
    )
