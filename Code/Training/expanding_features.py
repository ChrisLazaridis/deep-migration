"""Expanding-window feature construction without Plan-1 scope objects.

Builders are dispatched by family before any source loader is called.  This
keeps source approval boundaries physical rather than merely declarative.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

import numpy as np

from Scientific_Protocol.artifacts import ArtifactError
from Scientific_Protocol.features import (
    FoldFeatureBundle,
    build_rf_feature_rows,
    rf_feature_matrix,
)
from Scientific_Protocol.preprocessing import FittedPreprocessorBundle
from Training.scope import ExpandingTrainingScope


SCORING_MODES = frozenset({"development", "rolling_outer"})


def _validate_scoring_mode(value: str) -> str:
    mode = str(value)
    if mode not in SCORING_MODES:
        raise ArtifactError(
            f"Unsupported scoring mode {mode!r}; expected development or rolling_outer."
        )
    return mode


@dataclass
class TargetTruthGate:
    """Lazy scoring/reveal interface.  Target truth is opened after prediction."""

    data_root: Path
    target_year: int
    start_year: int
    prediction_eligible: np.ndarray
    training_edge_mask: np.ndarray
    previous_observed: np.ndarray
    scoring_mode: str = "development"
    _opened: bool = False
    _reveal_count: int = 0

    def __post_init__(self) -> None:
        self.scoring_mode = _validate_scoring_mode(self.scoring_mode)
        self._scoring_view = None
        prediction_mask = np.asarray(self.prediction_eligible, dtype=bool)
        expected = prediction_mask.shape
        for name in ("training_edge_mask", "previous_observed"):
            if np.asarray(getattr(self, name), dtype=bool).shape != expected:
                raise ArtifactError(
                    f"Target scoring {name} does not match the prediction universe."
                )
        training_mask = np.asarray(self.training_edge_mask, dtype=bool)
        if np.any(np.diag(training_mask)):
            raise ArtifactError("Target scoring training mask contains diagonal corridors.")
        if np.any(training_mask & ~prediction_mask):
            raise ArtifactError(
                "Target scoring training mask is not a subset of the prediction universe."
            )

    def open_after_prediction(self, prediction_log: np.ndarray) -> Any:
        from Scientific_Protocol.scoped_data import ScoringView

        prediction = np.asarray(prediction_log, dtype=np.float64)
        if prediction.shape != self.prediction_eligible.shape:
            raise ArtifactError("Target scoring prediction shape differs from prediction universe.")
        if self._opened or self._reveal_count:
            raise ArtifactError("Target truth gate was already opened.")
        if not np.all(np.isfinite(prediction[self.prediction_eligible])):
            raise ArtifactError("Target scoring cannot open before a finite prediction materializes.")
        if self.scoring_mode == "development":
            # Historical HPO is fold-local.  The cutoff-derived training mask
            # is the reference evaluation universe; outer reporting artifacts
            # are deliberately unreachable from this branch.
            evaluation_edge_mask = np.asarray(self.training_edge_mask, dtype=bool).copy()
        else:
            evaluation_path = self.data_root / "valid_edge_mask.npy"
            if not evaluation_path.is_file():
                raise ArtifactError(
                    f"Post-prediction scoring requires fixed evaluation artifact: {evaluation_path}"
                )
            evaluation_edge_mask = np.asarray(
                np.load(evaluation_path, allow_pickle=False), dtype=bool
            )
        if evaluation_edge_mask.shape != self.prediction_eligible.shape:
            raise ArtifactError("Scoring evaluation mask does not match the inference universe.")
        if np.any(np.diag(evaluation_edge_mask)):
            raise ArtifactError("Scoring evaluation mask contains diagonal corridors.")
        if np.any(evaluation_edge_mask & ~self.prediction_eligible):
            raise ArtifactError("Scoring evaluation mask is not a subset of the inference universe.")
        raw_store = np.load(self.data_root / "bilateral_target_flows.npy", mmap_mode="r")
        observed_store = np.load(self.data_root / "bilateral_target_observed_mask.npy", mmap_mode="r")
        index = int(self.target_year) - int(self.start_year)
        if index < 0 or index >= raw_store.shape[0]:
            raise ArtifactError("Target truth year is outside graph-data coverage.")
        raw = np.array(raw_store[index], dtype=np.float64, copy=True)
        observed = np.array(observed_store[index], dtype=bool, copy=True)
        eligible = (
            self.prediction_eligible
            & evaluation_edge_mask
            & self.previous_observed
            & observed
            & np.isfinite(raw)
            & np.isfinite(prediction)
        )
        domain = {}
        if self.scoring_mode == "rolling_outer":
            domain = _load_scoring_domain(
                self.data_root,
                target_index=index,
                inference_mask=self.prediction_eligible,
                evaluation_mask=evaluation_edge_mask,
                observed=observed,
            )
        self._opened = True
        self._reveal_count += 1
        scoring_view = ScoringView(
            validation_year=int(self.target_year), raw_targets=raw,
            observed_mask=observed, metric_eligible=eligible,
            evaluation_edge_mask=evaluation_edge_mask,
            scoring_mode=self.scoring_mode,
            **domain,
        )
        self._scoring_view = scoring_view
        return scoring_view

    def reveal_observed_history(self) -> dict[str, Any]:
        """Open direct observations only at the outer-year barrier."""
        if not self._opened:
            raise ArtifactError(
                "Target observations cannot open before post-prediction scoring."
            )
        raw_store = np.load(self.data_root / "bilateral_target_flows.npy", mmap_mode="r")
        observed_store = np.load(self.data_root / "bilateral_target_observed_mask.npy", mmap_mode="r")
        index = int(self.target_year) - int(self.start_year)
        if index < 0 or index >= raw_store.shape[0]:
            raise ArtifactError("Target reveal year is outside graph-data coverage.")
        raw = np.array(raw_store[index], dtype=np.float64, copy=True)
        observed = np.array(observed_store[index], dtype=bool, copy=True)
        self._opened = True
        self._reveal_count += 1
        return {"raw_targets": raw, "observed_mask": observed, "year": int(self.target_year)}

    @property
    def opened(self) -> bool:
        return bool(self._opened)

    @property
    def reveal_count(self) -> int:
        return int(self._reveal_count)

    @property
    def opened_scoring_view(self) -> Any:
        return self._scoring_view


@dataclass
class ExpandingFeatureResult:
    capability: Any
    features: FoldFeatureBundle
    scoring_gate: TargetTruthGate
    source_reads: tuple[str, ...]


def _start_year(data_root: Path) -> int:
    metadata = data_root / "dataset_metadata.txt"
    if metadata.is_file():
        for line in metadata.read_text(encoding="utf-8").splitlines():
            if line.startswith("START_YEAR="):
                return int(line.split("=", 1)[1])
    return 1995


def _load_scoring_domain(
    root: Path,
    *,
    target_index: int,
    inference_mask: np.ndarray,
    evaluation_mask: np.ndarray,
    observed: np.ndarray,
) -> dict[str, Any]:
    """Load the target-local World/comparable contract after prediction.

    Missing optional files remain explicit unavailable values for small
    fixtures.  A production finalizer can require their presence and fail
    closed; it must never infer World/comparable truth from bilateral rows.
    """
    n = int(inference_mask.shape[0])
    shape = tuple(inference_mask.shape)

    def load(name: str, *, dtype: Any, indexed: bool = True) -> np.ndarray | None:
        path = root / name
        if not path.is_file():
            return None
        value = np.asarray(np.load(path, allow_pickle=True), dtype=dtype)
        if indexed:
            if value.ndim < 1 or target_index >= value.shape[0]:
                raise ArtifactError(f"Scoring artifact {path} lacks target index {target_index}.")
            value = value[target_index]
        return np.array(value, copy=True)

    world = load("world_inflow_totals.npy", dtype=np.float64)
    world_available = load("world_inflow_available_mask.npy", dtype=bool)
    if world is None or world_available is None:
        world = np.full(n, np.nan, dtype=np.float64)
        world_available = np.zeros(n, dtype=bool)
    if world.shape != (n,) or world_available.shape != (n,):
        raise ArtifactError("World scoring artifacts do not match the node universe.")

    expected = load("expected_bilateral_reporting_mask.npy", dtype=bool, indexed=False)
    if expected is None:
        expected = np.asarray(evaluation_mask, dtype=bool)
    if expected.shape != shape:
        raise ArtifactError("Expected bilateral reporting mask is not pair-aligned.")
    current_observed = np.asarray(observed, dtype=bool) & np.asarray(inference_mask, dtype=bool)
    current_count = current_observed.sum(axis=0).astype(np.int64)

    mass_truth = load("comparable_mass_truth.npy", dtype=np.float64)
    mass_available = load("comparable_mass_truth_available_mask.npy", dtype=bool)
    mass_source = load("comparable_mass_truth_source.npy", dtype=str)
    mask_type = load("comparable_mass_prediction_mask_type.npy", dtype=str)
    expected_count = load("comparable_mass_expected_corridor_count.npy", dtype=np.int64)
    observed_count = load("comparable_mass_observed_expected_corridor_count.npy", dtype=np.int64)
    missing_count = load("comparable_mass_missing_expected_corridor_count.npy", dtype=np.int64)
    if mass_truth is None:
        mass_truth = np.full(n, np.nan, dtype=np.float64)
    if mass_available is None:
        mass_available = np.zeros(n, dtype=bool)
    if mass_source is None:
        mass_source = np.full(n, "mass_truth_unavailable", dtype=object)
    if mask_type is None:
        mask_type = np.full(n, "unavailable", dtype=object)
    if expected_count is None:
        expected_count = expected.sum(axis=0).astype(np.int64)
    if observed_count is None:
        observed_count = (expected & observed).sum(axis=0).astype(np.int64)
    if missing_count is None:
        missing_count = expected_count - observed_count
    for name, value in (
        ("comparable mass truth", mass_truth), ("comparable mass availability", mass_available),
        ("comparable mass source", mass_source), ("comparable mass mask type", mask_type),
        ("expected corridor count", expected_count), ("observed expected corridor count", observed_count),
        ("missing expected corridor count", missing_count),
    ):
        if np.asarray(value).shape != (n,):
            raise ArtifactError(f"{name} artifact is not destination-aligned.")
    complete = np.asarray(mass_source).astype(str) == "complete_bilateral_sum"
    fallback = np.asarray(mass_source).astype(str) == "world_fallback_incomplete_bilateral"
    mass_prediction = np.asarray(mass_available, dtype=bool)[None, :] & (
        (complete[None, :] & current_observed)
        | (fallback[None, :] & np.asarray(inference_mask, dtype=bool))
    )
    return {
        "inference_eligible": np.asarray(inference_mask, dtype=bool),
        "world_total": np.broadcast_to(world[None, :], shape).copy(),
        "world_total_available": np.broadcast_to(world_available[None, :], shape).copy(),
        "world_mass_eval_eligible": np.broadcast_to(world_available[None, :], shape).copy(),
        "mass_truth": np.broadcast_to(mass_truth[None, :], shape).copy(),
        "mass_truth_available": np.broadcast_to(mass_available[None, :], shape).copy(),
        "mass_truth_source": np.broadcast_to(mass_source[None, :], shape).copy(),
        "mass_prediction_eligible": mass_prediction,
        "mass_prediction_mask_type": np.broadcast_to(mask_type[None, :], shape).copy(),
        "expected_corridor_count": np.broadcast_to(expected_count[None, :], shape).copy(),
        "observed_expected_corridor_count": np.broadcast_to(observed_count[None, :], shape).copy(),
        "missing_expected_corridor_count": np.broadcast_to(missing_count[None, :], shape).copy(),
        "expected_bilateral_corridor": expected,
        "current_year_observed_country": current_observed,
        "current_year_observed_corridor_count": np.broadcast_to(current_count[None, :], shape).copy(),
    }


class ExpandingFeatureBuilder:
    """Build only one family’s tensors for one cutoff/target pair."""

    def __init__(self, data_root: Path | str):
        self.data_root = Path(data_root)
        self.code_root = Path(__file__).resolve().parents[1]
        self.graph_dir = self.data_root
        self.reads: list[str] = []

    def _mark(self, source: str) -> None:
        self.reads.append(str(source))

    def _exact_repository(self, labels: tuple[str, ...]) -> Any:
        """Create the exact feature-kernel facade without opening a fold."""
        from Scientific_Protocol.features import ScopedFeatureRepository

        repository = object.__new__(ScopedFeatureRepository)
        repository.labels = tuple(labels)
        repository.feature_root = self.code_root
        repository.repository = None
        return repository

    def _csv(self, source: str, relative: str) -> Any:
        import pandas as pd

        candidates = (
            self.code_root / relative,
            self.data_root / relative,
            self.code_root / "Gravity" / "csvs" / Path(relative).name,
        )
        path = next((candidate for candidate in candidates if candidate.is_file()), candidates[0])
        self._mark(source)
        if not path.is_file():
            return None
        try:
            return pd.read_csv(path)
        except Exception as exc:
            raise ArtifactError(f"Cannot read approved source {source}: {path}") from exc

    @staticmethod
    def _zeros_time(node_count: int, time_count: int, width: int) -> np.ndarray:
        return np.zeros((node_count, time_count, width), dtype=np.float32)

    def _tower_a_snapshots(self, scope: ExpandingTrainingScope, target_year: int) -> tuple[Any, Any]:
        self._mark("bilateral_target_flows")
        self._mark("tower_a_snapshots_and_centralities")
        self._mark("gravity_geo_matrix")
        repository = self._exact_repository(tuple(scope.node_labels))
        states = np.concatenate([scope.finite_state, scope.finite_state[-1:]], axis=0)
        snapshots, preprocessor = repository._build_tower_a(
            states, (*scope.years, int(target_year)), len(scope.years) - 1
        )
        return snapshots, preprocessor

    def _tower_b(self, labels: tuple[str, ...], years: tuple[int, ...], cutoff_year: int, validation_year: int) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        for source in ("gravity_dataset_C_annual", "UCDP_conflict", "gravity_culture_religion"):
            self._mark(source)
        repository = self._exact_repository(labels)
        branches = repository._load_node_features(years)
        transformed, preprocessors = repository._fit_transform_branches(
            branches, years,
            SimpleNamespace(train_end_year=int(cutoff_year), validation_year=int(validation_year)),
        )
        return {
            "x_econ": transformed[0],
            "x_conf": transformed[1],
            "x_soc": transformed[2],
        }, preprocessors

    def _tower_c(self, labels: tuple[str, ...], scope: ExpandingTrainingScope, years: tuple[int, ...], validation_year: int) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        for source in (
            "bilateral_target_flows", "gravity_geo_matrix", "gravity_resistance_static",
            "gravity_policy_dynamic", "OECD_Stocks",
        ):
            self._mark(source)
        repository = self._exact_repository(labels)
        from Gravity.get import get_dyadic_resistance, get_migration_stock_matrix

        states = np.asarray(scope.finite_state, dtype=np.float64)
        resistance = np.nan_to_num(
            get_dyadic_resistance(list(labels), 2000), nan=0.0, posinf=0.0, neginf=0.0
        )
        resistance[:, :, 0] = np.log1p(np.maximum(resistance[:, :, 0], 0.0))
        static = resistance[:, :, :4]
        static_names = tuple(f"tower_c_static_{i}" for i in range(static.shape[-1]))
        static_pre = FittedPreprocessorBundle.fit_for_fold(
            static.reshape(-1, static.shape[-1]), feature_names=static_names,
            fit_years=years, validation_year=int(validation_year),
        )
        static_scaled = static_pre.transform(
            static.reshape(-1, static.shape[-1]), feature_names=static_names
        ).reshape(static.shape)
        dynamic = []
        for index, year in enumerate(years):
            current = np.nan_to_num(
                get_dyadic_resistance(list(labels), int(year)),
                nan=0.0, posinf=0.0, neginf=0.0,
            )
            stock = np.log1p(np.maximum(
                np.nan_to_num(get_migration_stock_matrix(list(labels), int(year)), nan=0.0),
                0.0,
            ))
            dynamic.append(np.stack([
                np.log1p(np.maximum(states[index], 0.0)), current[:, :, 4], stock,
            ], axis=-1))
        dynamic = np.stack(dynamic, axis=0).transpose(1, 2, 0, 3)
        dynamic_names = ("log_state", "visa", "log_stock")
        dynamic_pre = FittedPreprocessorBundle.fit_for_fold(
            dynamic.reshape(-1, dynamic.shape[-1]),
            feature_names=dynamic_names, fit_years=years,
            validation_year=int(validation_year),
        )
        dynamic_scaled = dynamic_pre.transform(
            dynamic.reshape(-1, dynamic.shape[-1]), feature_names=dynamic_names
        ).reshape(dynamic.shape)
        return static_scaled, dynamic_scaled, {
            "tower_c_static": static_pre, "tower_c_dynamic": dynamic_pre,
        }

    def _minakawa(self, labels: tuple[str, ...], scope: ExpandingTrainingScope, years: tuple[int, ...], variant: str) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        self._mark("bilateral_target_flows")
        self._mark("gravity_dataset_C_annual")
        self._mark("gravity_geo_matrix")
        if variant == "mlp_rich":
            for source in (
                "UCDP_conflict", "gravity_culture_religion", "gravity_resistance_static",
                "gravity_policy_dynamic", "OECD_Stocks",
            ):
                self._mark(source)
        from Comparison.features import (
            MINAKAWA_EDGE_FEATURE_ORDER, MINAKAWA_NODE_FEATURE_ORDER,
            build_minakawa_year_features,
        )

        states = np.asarray(scope.finite_state, dtype=np.float64)
        node_rows, edge_rows = [], []
        for index, year in enumerate(years):
            nodes, edges = build_minakawa_year_features(
                node_labels=labels, feature_year=int(year), lag_state=states[index],
                variant=variant,
            )
            node_rows.append(nodes[variant])
            edge_rows.append(edges[variant])
        node_values = np.stack(node_rows, axis=0)
        edge_values = np.stack(edge_rows, axis=0)
        preprocessors: dict[str, Any] = {}
        if variant == "mlp_rich":
            node_names = MINAKAWA_NODE_FEATURE_ORDER[variant]
            edge_names = MINAKAWA_EDGE_FEATURE_ORDER[variant]
            node_pre = FittedPreprocessorBundle.fit_for_fold(
                node_values.reshape(-1, node_values.shape[-1]),
                feature_names=node_names, fit_years=years,
                validation_year=int(scope.target_year),
            )
            edge_pre = FittedPreprocessorBundle.fit_for_fold(
                edge_values.reshape(-1, edge_values.shape[-1]),
                feature_names=edge_names, fit_years=years,
                validation_year=int(scope.target_year),
            )
            node_values = node_pre.transform(
                node_values.reshape(-1, node_values.shape[-1]), feature_names=node_names
            ).reshape(node_values.shape)
            edge_values = edge_pre.transform(
                edge_values.reshape(-1, edge_values.shape[-1]), feature_names=edge_names
            ).reshape(edge_values.shape)
            preprocessors = {
                "minakawa_mlp_rich_node": node_pre,
                "minakawa_mlp_rich_edge": edge_pre,
            }
        return node_values, edge_values, preprocessors

    def _gm_panels(self, labels: tuple[str, ...], scope: ExpandingTrainingScope, validation_year: int) -> tuple[Any, Any]:
        for source in (
            "bilateral_target_flows", "gravity_dataset_C_annual", "gravity_geo_matrix",
            "gravity_resistance_static", "OECD_Stocks",
        ):
            self._mark(source)
        from Comparison.features import build_gm_panel

        train_years = tuple(int(year) for year in scope.years)
        training = build_gm_panel(
            node_labels=labels, years=train_years,
            target_indices=range(1, len(train_years)),
            pair_mask=scope.training_edge_mask,
            state_flow=scope.finite_state,
            raw_targets=scope.raw_targets,
            observed_mask=scope.observed_mask,
        )
        training = training.loc[
            training["Target_Observed"].astype(bool)
            & training["Prev_Target_Observed"].astype(bool)
            & np.isfinite(training["True_Log"])
        ].reset_index(drop=True)
        if training.empty:
            raise ArtifactError("GM-Large has no eligible rolling training rows.")
        target_years = (*train_years, int(validation_year))
        target_state = np.concatenate([scope.finite_state, scope.finite_state[-1:]], axis=0)
        prediction = build_gm_panel(
            node_labels=labels, years=target_years,
            target_indices=(len(train_years),), pair_mask=scope.inference_mask,
            state_flow=target_state,
        )
        return training, prediction

    def build(
        self, *, family: str, scope: ExpandingTrainingScope, validation_year: int,
        scoring_mode: str = "development",
    ) -> ExpandingFeatureResult:
        """Build cutoff-safe features and the sealed validation capability.

        Args:
            family: Tower, benchmark, or Fusion family whose features are needed.
            scope: Historical raw, observed, and finite arrays [years, nodes, nodes],
                with pair masks [nodes, nodes].
            validation_year: Target year following the scope's training cutoff.
            scoring_mode: Development or rolling policy for post-prediction truth.

        Returns:
            Prepared family features and a scoring gate that still holds target truth.

        Raises:
            ArtifactError: If the scoring mode or required source data is invalid.
        """
        # 1. Build the components that own their required cutoff-safe sources.
        scoring_mode = _validate_scoring_mode(scoring_mode)
        labels = tuple(scope.node_labels)
        train_years = tuple(int(year) for year in scope.years)
        years = (*train_years, int(validation_year))
        self.reads = []
        empty_nodes = np.empty((0,), dtype=np.float32)
        empty_edges = np.empty((0,), dtype=np.float32)
        snapshots: tuple[Any, ...] = ()
        tower_b = {"x_econ": empty_nodes, "x_conf": empty_nodes, "x_soc": empty_nodes}
        tower_c_static = empty_edges
        tower_c_dynamic = empty_edges
        preprocessors: dict[str, Any] = {}
        min_nodes: dict[str, np.ndarray] = {}
        min_edges: dict[str, np.ndarray] = {}
        gm_training_panel = None
        gm_prediction_panel = None
        if family in {"tower_a", "fusion"}:
            snapshots, tower_a_pre = self._tower_a_snapshots(scope, int(validation_year))
            preprocessors["tower_a_node"] = tower_a_pre
        if family in {"tower_b", "fusion"}:
            tower_b, tower_b_pre = self._tower_b(
                labels, train_years, scope.cutoff_year, int(validation_year)
            )
            preprocessors.update(tower_b_pre)
        if family in {"tower_c", "fusion"}:
            tower_c_static, tower_c_dynamic, tower_c_pre = self._tower_c(
                labels, scope, train_years, int(validation_year)
            )
            preprocessors.update(tower_c_pre)
        if family.startswith("minakawa_"):
            variant = family.removeprefix("minakawa_")
            nodes, edges, min_pre = self._minakawa(labels, scope, train_years, variant)
            min_nodes[variant] = nodes
            min_edges[variant] = edges
            preprocessors.update(min_pre)
        if family == "gm_large":
            gm_training_panel, gm_prediction_panel = self._gm_panels(
                labels, scope, int(validation_year)
            )
        if family == "deterministic_baselines":
            self._mark("bilateral_target_flows")
        if family == "fusion":
            # Fusion needs RF rows for its causal teacher, but no Minakawa data.
            pass
        rf_train_x = np.empty((0, 1), dtype=np.float64)
        rf_train_y = np.empty((0,), dtype=np.float64)
        # 2. Assemble the shared lag rows for Random Forest and surge detection.
        rf_train_years = np.empty((0,), dtype=np.int64)  # [training_rows]
        rf_validation_x = np.empty((0, 1), dtype=np.float64)
        rf_validation_pairs = np.empty((0, 2), dtype=np.int64)
        if family in {"random_forest", "surge_logistic", "fusion"}:
            self._mark("bilateral_target_flows")
            self._mark("RF_comparison_features")
            rf_frame = build_rf_feature_rows(
                raw_targets=scope.raw_targets,
                observed_mask=scope.observed_mask,
                finite_state=scope.finite_state,
                training_edge_mask=scope.training_edge_mask,
                years=train_years,
            )
            fitted = rf_frame["target_available"].astype(bool).to_numpy()
            if not np.any(fitted):
                raise ArtifactError("Expanding scope has no eligible RF training rows.")
            rf_train_x = rf_frame.loc[fitted, ["lag_log1p_flow"]].to_numpy(dtype=np.float64)
            rf_train_y = rf_frame.loc[fitted, "target_log"].to_numpy(dtype=np.float64)
            rf_train_years = rf_frame.loc[fitted, "year"].to_numpy(dtype=np.int64)
            rows, cols = np.where(scope.inference_mask)
            rf_validation_x = rf_feature_matrix(scope.finite_state[-1, rows, cols])
            rf_validation_pairs = np.stack([rows, cols], axis=1).astype(np.int64)
        n = len(labels)
        # Components are intentionally present as empty arrays for unrelated
        # fields; no unrelated source was read to create them.
        provenance = {}
        feature_identity = {
            "family": str(family), "fold_id": f"fold_{validation_year}",
            "training_cutoff_year": int(scope.cutoff_year),
            "validation_year": int(validation_year), "years": list(years),
            "feature_names": {
                "tower_b": list(tower_b),
                "rf": ["lag_log1p_flow"] if family in {"random_forest", "surge_logistic", "fusion"} else [],
            },
            "array_shapes": {
                "raw_targets": list(scope.raw_targets.shape),
                "prediction_eligible": list(scope.inference_mask.shape),
                "node_labels": [len(labels)],
            },
            "node_labels": list(labels), "node_order": list(labels),
            "preprocessing_fit_cutoff": int(scope.cutoff_year),
            "source_availability_classifications": {},
            "source_reads": list(self.reads),
            "scope_mode": "expanding",
            "preprocessors": {
                name: value.to_dict() for name, value in preprocessors.items()
            },
            "gm_base_feature_order": (
                list(gm_training_panel.columns) if gm_training_panel is not None else []
            ),
        }
        features = FoldFeatureBundle(
            fold_id=f"fold_{validation_year}", years=tuple(years),
            tower_a_snapshots=snapshots, tower_b=tower_b,
            tower_c_static=np.asarray(tower_c_static), tower_c_dynamic=np.asarray(tower_c_dynamic),
            minakawa_node_features=(next(iter(min_nodes.values())) if min_nodes else np.empty((0,))),
            minakawa_edge_features=(next(iter(min_edges.values())) if min_edges else np.empty((0,))),
            minakawa_variant_node_features=min_nodes, minakawa_variant_edge_features=min_edges,
            rf_train_x=rf_train_x, rf_train_y=rf_train_y, rf_train_years=rf_train_years,
            rf_validation_x=rf_validation_x, rf_validation_pairs=rf_validation_pairs,
            preprocessors=preprocessors, provenance=provenance, feature_hash="",
            production_eligible=True, scope_mode="expanding", structural_metadata=feature_identity,
            gm_training_panel=gm_training_panel, gm_prediction_panel=gm_prediction_panel,
        )
        capability = SimpleNamespace(
            fold_id=f"fold_{validation_year}", train_end_year=int(scope.cutoff_year),
            validation_year=int(validation_year),
            training=SimpleNamespace(
                years=train_years, raw_targets=np.array(scope.raw_targets, copy=True),
                observed_mask=np.array(scope.observed_mask, copy=True),
                finite_state=np.array(scope.finite_state, copy=True),
                training_edge_mask=np.array(scope.training_edge_mask, copy=True),
                node_labels=labels,
            ),
            prediction=SimpleNamespace(
                target_year=int(validation_year), previous_year=int(scope.cutoff_year),
                state_before=np.array(scope.finite_state[-1], copy=True),
                prediction_eligible=np.array(scope.inference_mask, copy=True),
                node_labels=labels,
            ),
            fold_manifest=SimpleNamespace(
                fold_id=f"fold_{validation_year}",
                train_end_year=int(scope.cutoff_year), validation_year=int(validation_year),
                node_labels=labels, scope_mode="expanding",
                to_dict=lambda: {
                    "fold_id": f"fold_{validation_year}",
                    "train_end_year": int(scope.cutoff_year),
                    "validation_year": int(validation_year),
                    "node_labels": list(labels), "scope_mode": "expanding",
                },
            ),
        )
        gate = TargetTruthGate(
            self.data_root, int(validation_year), _start_year(self.data_root),
            np.array(scope.inference_mask, copy=True), np.array(scope.training_edge_mask, copy=True),
            np.array(scope.observed_mask[-1], copy=True), scoring_mode=scoring_mode,
        )
        return ExpandingFeatureResult(capability, features, gate, tuple(self.reads))


def pd_to_numeric(value: Any) -> np.ndarray:
    import pandas as pd

    return np.nan_to_num(
        pd.to_numeric(value, errors="coerce").to_numpy(dtype=np.float64),
        nan=0.0, posinf=0.0, neginf=0.0,
    )
