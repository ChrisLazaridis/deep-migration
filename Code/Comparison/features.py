"""Authoritative Plan-3 comparison features built from the Plan-2 final scope."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from Models.ablation_models import CABALLERO_REINA_GM_AVAILABLE_LARGE
from Scientific_Protocol.artifacts import ArtifactError, sha256_array, sha256_json
from Scientific_Protocol.features import (
    RF_FEATURE_COLUMNS,
    _finite_fill,
    build_rf_feature_rows,
)
from Scientific_Protocol.preprocessing import FittedPreprocessorBundle


MINAKAWA_VARIANTS = ("ggae_gravity", "mlp_paper", "mlp_rich")
MINAKAWA_FAMILY_TO_VARIANT = {
    "minakawa_ggae_gravity": "ggae_gravity",
    "minakawa_mlp_paper": "mlp_paper",
    "minakawa_mlp_rich": "mlp_rich",
}
MINAKAWA_NODE_FEATURE_ORDER = {
    "ggae_gravity": ("log_gdp_plus_log_population",),
    "mlp_paper": ("log_gdp_plus_log_population",),
    "mlp_rich": (
        "log_gdp_plus_log_population",
        "log_gdp_per_capita",
        "log_population",
        "inflation",
        "unemployment",
        "signed_log_fdi",
        "signed_log_trade",
        "urban_population",
        "female_labor",
        "signed_log_under5_mortality",
        "life_expectancy",
        "conflict_deaths_log",
        "is_conflict",
        "is_war",
        "culture_0",
        "culture_1",
        "culture_2",
        "culture_3",
        "culture_4",
        "culture_5",
    ),
}
MINAKAWA_EDGE_FEATURE_ORDER = {
    "ggae_gravity": ("log_distance",),
    "mlp_paper": ("log_distance",),
    "mlp_rich": (
        "log_distance",
        "border",
        "language",
        "colony",
        "visa",
        "log_stock",
        "lag_log_flow",
    ),
}
GM_BASE_COLUMNS = (
    "log_population_origin",
    "log_population_destination",
    "log_gdp_pc_origin",
    "log_gdp_pc_destination",
    "log_distance",
    "log_lagged_flow",
    "log_migrant_stock",
    "contiguity",
    "common_official_language",
    "log_unemployment_origin",
    "log_unemployment_destination",
)


@dataclass(frozen=True)
class ComparisonFeatureBundle:
    """Historical-only arrays consumed by concrete final comparison trainers."""

    years: tuple[int, ...]
    node_labels: tuple[str, ...]
    rf_x: np.ndarray
    rf_y: np.ndarray
    rf_years: np.ndarray
    minakawa_nodes: Mapping[str, np.ndarray]
    minakawa_edges: Mapping[str, np.ndarray]
    minakawa_preprocessors: Mapping[str, FittedPreprocessorBundle]
    gm_panel: pd.DataFrame
    feature_hash: str
    contracts: Mapping[str, Any]


def _positive_imputed(values: pd.Series) -> np.ndarray:
    numeric = pd.to_numeric(values, errors="coerce").to_numpy(dtype=np.float64)
    finite_positive = numeric[np.isfinite(numeric) & (numeric > 0)]
    fill = float(np.median(finite_positive)) if len(finite_positive) else 1.0
    numeric[~np.isfinite(numeric) | (numeric <= 0)] = fill
    return numeric


def _signed_log(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    return np.sign(array) * np.log1p(np.abs(array))


def build_minakawa_year_features(
    *,
    node_labels: Sequence[str],
    feature_year: int,
    lag_state: np.ndarray,
    variant: str | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Build exact Minakawa channels for one feature year.

    ``variant`` is optional for the historical comparison bundle.  Rolling
    callers pass one variant so a paper/GGAE request cannot physically open
    rich-only conflict, culture, policy, or stock sources.
    """
    from Gravity.get import (
        get_conflict_data,
        get_dyadic_resistance,
        get_gravity_data,
        get_migration_stock_matrix,
        get_node_culture,
        get_static_distance_matrix,
    )

    if variant not in {None, *MINAKAWA_VARIANTS}:
        raise ArtifactError(f"Unknown Minakawa feature variant: {variant!r}.")

    labels = tuple(str(value) for value in node_labels)
    state = np.asarray(lag_state, dtype=np.float64)
    if state.shape != (len(labels), len(labels)):
        raise ArtifactError("Minakawa lag state and node universe differ.")
    if not np.all(np.isfinite(state)) or np.any(state < 0):
        raise ArtifactError("Minakawa lag state must be finite and non-negative.")
    node_names = (
        "GDP_per_capita",
        "Population",
        "Inflation",
        "Unemployment",
        "FDI_Inflows",
        "Trade_Perc_GDP",
        "Urban_Pop_Perc",
        "Fem_Labor_Part",
        "Under5_Mortality_Rate",
        "Life_Expectancy_WDI",
    )
    requested_node_names = (
        node_names if variant in {None, "mlp_rich"}
        else ("GDP_per_capita", "Population")
    )
    frame = get_gravity_data(
        countries=list(labels), year=int(feature_year), features=list(requested_node_names)
    )
    if frame is None or frame.empty:
        frame = pd.DataFrame({"iso3": labels})
    frame = frame.set_index("iso3").reindex(labels)
    columns: dict[str, np.ndarray] = {}
    for name in node_names:
        series = (
            frame[name]
            if name in frame
            else pd.Series(np.nan, index=labels, dtype=float)
        )
        numeric = pd.to_numeric(series, errors="coerce")
        finite = numeric.replace([np.inf, -np.inf], np.nan).dropna()
        fill = float(finite.median()) if len(finite) else 0.0
        columns[name] = (
            numeric.replace([np.inf, -np.inf], np.nan)
            .fillna(fill)
            .to_numpy(dtype=np.float64)
        )
    log_gdp = np.log(np.maximum(columns["GDP_per_capita"], 1e-9))
    log_population = np.log(np.maximum(columns["Population"], 1e-9))
    log_mass = log_gdp + log_population
    rich = [
        log_mass,
        log_gdp,
        log_population,
        columns["Inflation"],
        columns["Unemployment"],
        _signed_log(columns["FDI_Inflows"]),
        _signed_log(columns["Trade_Perc_GDP"]),
        columns["Urban_Pop_Perc"],
        columns["Fem_Labor_Part"],
        _signed_log(columns["Under5_Mortality_Rate"]),
        columns["Life_Expectancy_WDI"],
    ]
    # GGAE and paper MLP consume only gravity mass and static distance.
    if variant in {"ggae_gravity", "mlp_paper"}:
        distance = _finite_fill(get_static_distance_matrix(list(labels)))
        log_distance = np.log(np.maximum(distance, 1e-9))
        one_node = {"ggae_gravity": log_mass[:, None], "mlp_paper": log_mass[:, None]}
        one_edge = {"ggae_gravity": log_distance[:, :, None], "mlp_paper": log_distance[:, :, None]}
        if variant is not None:
            return {variant: one_node[variant]}, {variant: one_edge[variant]}
        return one_node, one_edge

    conflict = get_conflict_data()
    if conflict is not None and len(conflict):
        current = (
            conflict.loc[conflict["year"].astype(int) == int(feature_year)]
            .set_index("iso3")
            .reindex(labels)
        )
    else:
        current = pd.DataFrame(index=labels)
    for name in ("conflict_deaths_log", "is_conflict", "is_war"):
        series = (
            current[name]
            if name in current
            else pd.Series(0.0, index=labels, dtype=float)
        )
        rich.append(
            pd.to_numeric(series, errors="coerce")
            .fillna(0.0)
            .to_numpy(dtype=np.float64)
        )
    culture = _finite_fill(get_node_culture(list(labels), int(feature_year)))
    if culture.ndim != 2 or culture.shape[0] != len(labels) or culture.shape[1] != 6:
        raise ArtifactError("Minakawa culture feature contract changed.")
    rich.extend(culture[:, column] for column in range(culture.shape[1]))

    resistance = _finite_fill(
        get_dyadic_resistance(list(labels), int(feature_year), include_policy=True)
    )
    if resistance.shape[:2] != state.shape or resistance.shape[-1] < 5:
        raise ArtifactError("Minakawa dyadic resistance contract changed.")
    log_distance = np.log(np.maximum(resistance[:, :, 0], 1e-9))
    stock = np.log1p(
        np.maximum(
            _finite_fill(
                get_migration_stock_matrix(list(labels), int(feature_year))
            ),
            0.0,
        )
    )
    rich_edge = np.stack(
        [
            log_distance,
            resistance[:, :, 1],
            resistance[:, :, 2],
            resistance[:, :, 3],
            resistance[:, :, 4],
            stock,
            np.log1p(state),
        ],
        axis=-1,
    )
    nodes = {
        "ggae_gravity": log_mass[:, None],
        "mlp_paper": log_mass[:, None],
        "mlp_rich": np.nan_to_num(
            np.stack(rich, axis=1), nan=0.0, posinf=0.0, neginf=0.0
        ),
    }
    edges = {
        "ggae_gravity": log_distance[:, :, None],
        "mlp_paper": log_distance[:, :, None],
        "mlp_rich": np.nan_to_num(
            rich_edge, nan=0.0, posinf=0.0, neginf=0.0
        ),
    }
    if variant is not None:
        return {variant: nodes[variant]}, {variant: edges[variant]}
    return nodes, edges


def _log_positive(values: np.ndarray, *, floor: float = 1e-9) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    finite_positive = array[np.isfinite(array) & (array > floor)]
    fill = float(np.median(finite_positive)) if len(finite_positive) else 1.0
    array = np.where(np.isfinite(array) & (array > floor), array, fill)
    return np.log(np.maximum(array, floor))


def build_gm_panel(
    *,
    node_labels: Sequence[str],
    years: Sequence[int],
    target_indices: Sequence[int],
    pair_mask: np.ndarray,
    state_flow: np.ndarray,
    raw_targets: np.ndarray | None = None,
    observed_mask: np.ndarray | None = None,
) -> pd.DataFrame:
    """Canonical deterministic GM-Large panel; truth is explicitly optional."""
    from Gravity.get import (
        get_dyadic_resistance,
        get_gravity_data,
        get_migration_stock_matrix,
    )

    spec = CABALLERO_REINA_GM_AVAILABLE_LARGE
    if spec.feature_lag != 1:
        raise ArtifactError("Canonical GM-Large feature lag changed.")
    labels = tuple(str(value) for value in node_labels)
    year_values = tuple(int(value) for value in years)
    state = np.asarray(state_flow, dtype=np.float64)
    mask = np.asarray(pair_mask, dtype=bool)
    if state.shape != (len(year_values), len(labels), len(labels)):
        raise ArtifactError("GM state/calendar/node dimensions differ.")
    if mask.shape != state.shape[1:] or not np.all(np.isfinite(state)):
        raise ArtifactError("GM requires an aligned finite state and pair mask.")
    include_truth = raw_targets is not None or observed_mask is not None
    if include_truth:
        if raw_targets is None or observed_mask is None:
            raise ArtifactError("GM truth and observation mask must be supplied together.")
        raw = np.asarray(raw_targets, dtype=np.float64)
        observed = np.asarray(observed_mask, dtype=bool)
        if raw.shape != state.shape or observed.shape != state.shape:
            raise ArtifactError("GM historical truth tensors are misaligned.")
    rows, columns = np.where(mask)
    frames: list[pd.DataFrame] = []
    for target_index in tuple(int(value) for value in target_indices):
        if target_index <= 0 or target_index >= len(year_values):
            raise ArtifactError("GM target index lacks its one-year feature lag.")
        target_year = year_values[target_index]
        feature_year = target_year - spec.feature_lag
        gravity = get_gravity_data(
            countries=list(labels),
            year=feature_year,
            features=["Population", "GDP_per_capita", "Unemployment"],
        )
        if gravity is None or gravity.empty:
            gravity = pd.DataFrame({"iso3": labels})
        gravity = gravity.set_index("iso3").reindex(labels)
        node_values = {}
        for name in ("Population", "GDP_per_capita", "Unemployment"):
            series = (
                gravity[name]
                if name in gravity
                else pd.Series(np.nan, index=labels, dtype=float)
            )
            node_values[name] = _positive_imputed(series)
        resistance = _finite_fill(
            get_dyadic_resistance(list(labels), feature_year, include_policy=False)
        )
        stock = np.maximum(
            _finite_fill(get_migration_stock_matrix(list(labels), feature_year)),
            0.0,
        )
        previous_flow = state[target_index - 1, rows, columns]
        frame = pd.DataFrame(
            {
                "Year_Idx": target_index,
                "Year": target_year,
                "Feature_Year": feature_year,
                "Source_Index": rows,
                "Destination_Index": columns,
                "Corridor": [f"{source}_{destination}" for source, destination in zip(rows, columns)],
                "Prev_Flow": previous_flow,
                "Prev_Log": np.log1p(previous_flow),
                "log_population_origin": _log_positive(node_values["Population"][rows]),
                "log_population_destination": _log_positive(node_values["Population"][columns]),
                "log_gdp_pc_origin": _log_positive(node_values["GDP_per_capita"][rows]),
                "log_gdp_pc_destination": _log_positive(node_values["GDP_per_capita"][columns]),
                "log_distance": _log_positive(resistance[rows, columns, 0]),
                "log_lagged_flow": np.log1p(previous_flow),
                "log_migrant_stock": np.log1p(stock[rows, columns]),
                "contiguity": resistance[rows, columns, 1],
                "common_official_language": resistance[rows, columns, 2],
                "log_unemployment_origin": _log_positive(node_values["Unemployment"][rows]),
                "log_unemployment_destination": _log_positive(node_values["Unemployment"][columns]),
                "period": str(target_year),
            }
        )
        if include_truth:
            target_observed = observed[target_index, rows, columns]
            previous_observed = observed[target_index - 1, rows, columns]
            true = raw[target_index, rows, columns].copy()
            true[~target_observed] = np.nan
            frame["Target_Observed"] = target_observed
            frame["Prev_Target_Observed"] = previous_observed
            frame["True_Log"] = np.where(target_observed, np.log1p(true), np.nan)
        frames.append(frame)
    if not frames:
        raise ArtifactError("GM panel contains no target years.")
    return pd.concat(frames, ignore_index=True)


def fit_minakawa_preprocessors(
    node_values: Mapping[str, np.ndarray],
    edge_values: Mapping[str, np.ndarray],
    *,
    years: Sequence[int],
) -> tuple[
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, FittedPreprocessorBundle],
]:
    nodes = {name: np.asarray(value).copy() for name, value in node_values.items()}
    edges = {name: np.asarray(value).copy() for name, value in edge_values.items()}
    rich_node = nodes["mlp_rich"]
    rich_edge = edges["mlp_rich"]
    node_pre = FittedPreprocessorBundle.fit_training_only(
        rich_node.reshape(-1, rich_node.shape[-1]),
        feature_names=MINAKAWA_NODE_FEATURE_ORDER["mlp_rich"],
        fit_years=years,
    )
    edge_pre = FittedPreprocessorBundle.fit_training_only(
        rich_edge.reshape(-1, rich_edge.shape[-1]),
        feature_names=MINAKAWA_EDGE_FEATURE_ORDER["mlp_rich"],
        fit_years=years,
    )
    nodes["mlp_rich"] = node_pre.transform(
        rich_node.reshape(-1, rich_node.shape[-1]),
        feature_names=MINAKAWA_NODE_FEATURE_ORDER["mlp_rich"],
    ).reshape(rich_node.shape)
    edges["mlp_rich"] = edge_pre.transform(
        rich_edge.reshape(-1, rich_edge.shape[-1]),
        feature_names=MINAKAWA_EDGE_FEATURE_ORDER["mlp_rich"],
    ).reshape(rich_edge.shape)
    return nodes, edges, {
        "minakawa_mlp_rich_node": node_pre,
        "minakawa_mlp_rich_edge": edge_pre,
    }


def build_comparison_features(scope: Any) -> ComparisonFeatureBundle:
    """Build all comparison inputs from the validated through-2018 capability."""
    if int(scope.cutoff_year) != 2018 or max(scope.years) != 2018:
        raise ArtifactError("Comparison features require the through-2018 final scope.")
    years = tuple(int(value) for value in scope.years)
    rf = build_rf_feature_rows(
        raw_targets=scope.raw_targets,
        observed_mask=scope.observed_mask,
        finite_state=scope.finite_state,
        training_edge_mask=scope.training_edge_mask,
        years=years,
    )
    rf_eligible = rf["target_available"].astype(bool).to_numpy()
    rf_x = rf.loc[rf_eligible, list(RF_FEATURE_COLUMNS)].to_numpy(dtype=np.float64)
    rf_y = rf.loc[rf_eligible, "target_log"].to_numpy(dtype=np.float64)
    rf_years = rf.loc[rf_eligible, "year"].to_numpy(dtype=np.int64)
    if len(rf_x) == 0:
        raise ArtifactError("Comparison RF has no eligible through-2018 rows.")

    per_year_nodes = {variant: [] for variant in MINAKAWA_VARIANTS}
    per_year_edges = {variant: [] for variant in MINAKAWA_VARIANTS}
    for index, year in enumerate(years):
        nodes, edges = build_minakawa_year_features(
            node_labels=scope.node_labels,
            feature_year=year,
            lag_state=scope.finite_state[index],
        )
        for variant in MINAKAWA_VARIANTS:
            per_year_nodes[variant].append(nodes[variant])
            per_year_edges[variant].append(edges[variant])
    node_values = {
        variant: np.stack(values, axis=0)
        for variant, values in per_year_nodes.items()
    }
    edge_values = {
        variant: np.stack(values, axis=0)
        for variant, values in per_year_edges.items()
    }
    nodes, edges, preprocessors = fit_minakawa_preprocessors(
        node_values, edge_values, years=years
    )
    gm_panel = build_gm_panel(
        node_labels=scope.node_labels,
        years=years,
        target_indices=range(1, len(years)),
        pair_mask=scope.training_edge_mask,
        state_flow=scope.finite_state,
        raw_targets=scope.raw_targets,
        observed_mask=scope.observed_mask,
    )
    gm_panel = gm_panel.loc[
        gm_panel["Target_Observed"].astype(bool)
        & gm_panel["Prev_Target_Observed"].astype(bool)
        & np.isfinite(gm_panel["True_Log"])
    ].reset_index(drop=True)
    if gm_panel.empty:
        raise ArtifactError("GM-Large has no eligible through-2018 rows.")
    contracts = {
        "rf": {
            "feature_order": list(RF_FEATURE_COLUMNS),
            "target": "log1p_flow",
            "feature_lag": 1,
        },
        "minakawa": {
            variant: {
                "node_feature_order": list(MINAKAWA_NODE_FEATURE_ORDER[variant]),
                "edge_feature_order": list(MINAKAWA_EDGE_FEATURE_ORDER[variant]),
                "feature_lag": 1,
            }
            for variant in MINAKAWA_VARIANTS
        },
        "gm_large": {
            "canonical_spec": CABALLERO_REINA_GM_AVAILABLE_LARGE.__dict__,
            "base_feature_order": list(GM_BASE_COLUMNS),
            "period_fixed_effects": True,
            "feature_lag": 1,
        },
    }
    feature_hash = sha256_json(
        {
            "years": list(years),
            "node_labels": list(scope.node_labels),
            "scope_feature_hash": scope.feature_hash,
            "rf": {
                "x": sha256_array(rf_x),
                "y": sha256_array(rf_y),
                "years": sha256_array(rf_years),
            },
            "minakawa": {
                variant: {
                    "nodes": sha256_array(nodes[variant]),
                    "edges": sha256_array(edges[variant]),
                }
                for variant in MINAKAWA_VARIANTS
            },
            "preprocessors": {
                name: value.fingerprint for name, value in preprocessors.items()
            },
            "gm_panel": sha256_json(
                gm_panel[
                    [
                        "Year",
                        "Source_Index",
                        "Destination_Index",
                        *GM_BASE_COLUMNS,
                        "period",
                        "True_Log",
                    ]
                ].to_dict(orient="list")
            ),
            "contracts": contracts,
        }
    )
    return ComparisonFeatureBundle(
        years=years,
        node_labels=tuple(scope.node_labels),
        rf_x=rf_x,
        rf_y=rf_y,
        rf_years=rf_years,
        minakawa_nodes=nodes,
        minakawa_edges=edges,
        minakawa_preprocessors=preprocessors,
        gm_panel=gm_panel,
        feature_hash=feature_hash,
        contracts=contracts,
    )
