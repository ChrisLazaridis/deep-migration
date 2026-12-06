"""Cutoff-bounded feature-provider contracts for the canonical methodology.

The OECD adapter is intentionally descriptive and fail-closed.  Canonical
execution uses fixed repository snapshots retrospectively: source publication
vintages are disclosed metadata, while value-year and loader contracts remain
the executable temporal gate.
"""
from __future__ import annotations

from collections.abc import Mapping as ABCMapping
from dataclasses import dataclass
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Protocol, Sequence

from Scientific_Protocol.methodology_artifacts import ArtifactError
from Tuning.families import PROVIDER_FAMILIES, required_sources_for_family


SCORING_MODES = frozenset({"development", "rolling_outer"})
_ROLLING_FUSION_PROVIDER_FAMILIES = (
    "fusion", "tower_a", "tower_b", "tower_c", "random_forest",
)
_PHASE_SCORING_MODES = {
    "broad": "development",
    "confirmation": "development",
    "rolling": "rolling_outer",
    "final": "rolling_outer",
}


def required_provider_families_for_rolling(
    enabled_model_families: Sequence[str],
) -> tuple[str, ...]:
    """Expand configured rolling families into every executable payload family."""
    result: list[str] = []
    for configured in enabled_model_families:
        family = str(configured)
        if family in {"fusion", "tower_fusion"}:
            candidates = _ROLLING_FUSION_PROVIDER_FAMILIES
        elif family == "deterministic_baselines":
            candidates = ("deterministic_baselines",)
        else:
            candidates = (family,)
        for candidate in candidates:
            if candidate not in result:
                result.append(candidate)
    return tuple(result)


def scoring_mode_for_phase(phase: str, scoring_mode: str | None = None) -> str:
    phase_name = str(phase)
    if phase_name not in _PHASE_SCORING_MODES:
        raise ArtifactError(f"Unknown provider phase: {phase_name!r}.")
    mode = _PHASE_SCORING_MODES[phase_name] if scoring_mode is None else str(scoring_mode)
    if mode not in SCORING_MODES:
        raise ArtifactError(
            f"Unsupported scoring mode {mode!r}; expected development or rolling_outer."
        )
    return mode


@dataclass(frozen=True)
class SourceAvailability:
    source_name: str
    time_field: str
    cutoff_rule: str
    pre_existing_lag: str
    preprocessing_order: str
    proven_cutoff_safe: bool
    reason: str
    required_families: tuple[str, ...] = ()
    status: str = "unresolved"
    scientifically_approved: bool = False
    source_location: str = ""
    availability_evidence: str = ""
    approval_reference: str = ""
    approved_by: str = ""
    approved_at_utc: str = ""
    classification: str = "unresolved_blocked"

    @property
    def availability_class(self) -> str:
        return self.classification

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_name": self.source_name,
            "time_field": self.time_field,
            "cutoff_rule": self.cutoff_rule,
            "pre_existing_lag": self.pre_existing_lag,
            "preprocessing_order": self.preprocessing_order,
            "proven_cutoff_safe": self.proven_cutoff_safe,
            "availability_class": self.availability_class,
            "reason": self.reason,
            "required_families": list(self.required_families),
            "status": self.status,
            "scientifically_approved": self.scientifically_approved,
            "source_location": self.source_location,
            "availability_evidence": self.availability_evidence,
            "approval_reference": self.approval_reference,
            "approved_by": self.approved_by,
            "approved_at_utc": self.approved_at_utc,
            "classification": self.classification,
        }


class CutoffFeatureProvider(Protocol):
    """Data-only provider.  It may not own model fitting or evaluation."""

    def availability_table(self) -> Sequence[SourceAvailability]: ...

    def build(
        self,
        *,
        family: str,
        train_cutoff_year: int,
        validation_year: int,
        phase: str,
        scoring_mode: str,
        state_override: Any | None = None,
    ) -> Mapping[str, Any]: ...

    def assert_cutoff_safe(self, *, family: str, cutoff_year: int) -> None: ...

    def initial_observed_history(self, cutoff_year: int) -> Mapping[int, Any]: ...

    def reveal_target(self, target_year: int) -> Any: ...


_CATALOG_PATH = Path(__file__).resolve().parents[1] / "configs" / "source_availability_catalog.json"
_CATALOG_FIELDS = (
    "source_name", "status", "scientifically_approved", "time_field", "cutoff_rule",
    "pre_existing_lag", "preprocessing_order", "source_location",
    "availability_evidence", "approval_reference", "approved_by", "approved_at_utc",
    "reason", "classification",
)
_AVAILABILITY_CLASSES = frozenset({
    "proven_static_cutoff_invariant",
    "historical_annual_proven_causal_cutoff",
    "publication_lagged_proven",
    "retrospective_fixed_snapshot_cutoff_safe",
    "unresolved_blocked",
})

_SOURCE_REQUIRED_COLUMNS = {
    "gravity_dataset_C_annual": {
        "iso3", "year", "GDP_per_capita", "Inflation", "Unemployment",
        "FDI_Inflows", "Trade_Perc_GDP", "Population", "Urban_Pop_Perc",
        "Fem_Labor_Part", "Under5_Mortality_Rate", "Life_Expectancy_WDI",
    },
    "gravity_culture_religion": {
        "iso3", "year", "pct_christian", "pct_judaism", "pct_muslim",
        "pct_hindu", "pct_buddhist", "pct_non_religious",
    },
    "gravity_geo_matrix": {"source_iso", "target_iso", "distance_km", "contiguity"},
    "gravity_resistance_static": {
        "source_iso", "target_iso", "comlang_off", "comlang_ethno", "colony", "dist",
    },
    "gravity_policy_dynamic": {"source_iso", "target_iso", "year", "visa"},
    "UCDP_conflict": {
        "country_id_cy", "year_cy", "sb_total_deaths_best_cy",
        "ns_total_deaths_best_cy", "os_total_deaths_best_cy",
    },
    "OECD_Stocks": {
        "REF_AREA", "BIRTH_COUNTRY", "SEX", "TIME_PERIOD", "OBS_VALUE", "OBS_STATUS",
    },
}

_SOURCE_KEY_COLUMNS = {
    "gravity_dataset_C_annual": ("iso3", "year"),
    "gravity_culture_religion": ("iso3", "year"),
    "gravity_geo_matrix": ("source_iso", "target_iso"),
    "gravity_resistance_static": ("source_iso", "target_iso"),
    "gravity_policy_dynamic": ("source_iso", "target_iso", "year"),
    "UCDP_conflict": ("country_id_cy", "year_cy"),
    "OECD_Stocks": ("REF_AREA", "BIRTH_COUNTRY", "SEX", "TIME_PERIOD"),
}


def load_source_availability_catalog(
    catalog_path: Path | str | None = None,
) -> tuple[SourceAvailability, ...]:
    """Load the scientific approval record; code never promotes a source."""
    path = _CATALOG_PATH if catalog_path is None else Path(catalog_path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactError(f"Cannot read source availability catalog: {path}") from exc
    if payload.get("schema_version") != "source_availability_catalog_v1":
        raise ArtifactError("Source availability catalog schema is unsupported.")
    records = payload.get("sources")
    if not isinstance(records, list) or not records:
        raise ArtifactError("Source availability catalog has no source records.")
    result = []
    for raw in records:
        missing = [] if isinstance(raw, Mapping) else list(_CATALOG_FIELDS)
        if isinstance(raw, Mapping):
            missing = [key for key in _CATALOG_FIELDS if key not in raw]
        if missing:
            raise ArtifactError(f"Source availability catalog record lacks fields: {missing}")
        name = str(raw["source_name"])
        classification = str(raw["classification"])
        if classification not in _AVAILABILITY_CLASSES:
            raise ArtifactError(
                f"Source availability catalog has unknown classification for {name}: "
                f"{classification!r}."
            )
        required_by = tuple(
            family for family in PROVIDER_FAMILIES
            if name in required_sources_for_family(family)
        )
        approved = (
            str(raw["status"]) == "approved"
            and bool(raw["scientifically_approved"])
            and all(str(raw[key]).strip() for key in (
                "availability_evidence", "approval_reference", "approved_by", "approved_at_utc",
            ))
        )
        if approved != (classification != "unresolved_blocked"):
            raise ArtifactError(
                f"Source availability catalog approval contradicts classification for {name}."
            )
        result.append(SourceAvailability(
            source_name=name,
            time_field=str(raw["time_field"]),
            cutoff_rule=str(raw["cutoff_rule"]),
            pre_existing_lag=str(raw["pre_existing_lag"]),
            preprocessing_order=str(raw["preprocessing_order"]),
            proven_cutoff_safe=approved,
            reason=str(raw["reason"]),
            required_families=required_by,
            status=str(raw["status"]),
            scientifically_approved=bool(raw["scientifically_approved"]),
            source_location=str(raw["source_location"]),
            availability_evidence=str(raw["availability_evidence"]),
            approval_reference=str(raw["approval_reference"]),
            approved_by=str(raw["approved_by"]),
            approved_at_utc=str(raw["approved_at_utc"]),
            classification=classification,
        ))
    names = [record.source_name for record in result]
    if len(names) != len(set(names)):
        raise ArtifactError("Source availability catalog contains duplicate source names.")
    required = {source for family in PROVIDER_FAMILIES for source in required_sources_for_family(family)}
    missing_sources = sorted(required - set(names))
    if missing_sources:
        raise ArtifactError(f"Source availability catalog lacks required sources: {missing_sources}")
    return tuple(result)


# Compatibility export. Provider instances reload the catalog so a documented
# approval can be applied by configuration without changing Python code.
OECD_SOURCE_AVAILABILITY = load_source_availability_catalog()


class OECDCutoffProvider:
    """Cutoff-bounded OECD data adapter with strict family gates."""

    def __init__(self, data_root: Path | str, *, catalog_path: Path | str | None = None):
        self.data_root = Path(data_root)
        self.catalog_path = _CATALOG_PATH if catalog_path is None else Path(catalog_path)
        self._availability = load_source_availability_catalog(self.catalog_path)
        self._validated_source_contracts: set[str] = set()

    def availability_table(self) -> tuple[SourceAvailability, ...]:
        return self._availability

    def initial_observed_history(self, cutoff_year: int) -> dict[int, dict[str, Any]]:
        """Load only direct observations through the first rolling cutoff."""
        import numpy as np

        metadata = self.data_root / "dataset_metadata.txt"
        start = 1995
        if metadata.is_file():
            for line in metadata.read_text(encoding="utf-8").splitlines():
                if line.startswith("START_YEAR="):
                    start = int(line.split("=", 1)[1])
        raw = np.load(self.data_root / "bilateral_target_flows.npy", mmap_mode="r")
        observed = np.load(self.data_root / "bilateral_target_observed_mask.npy", mmap_mode="r")
        end = min(int(cutoff_year), start + raw.shape[0] - 1)
        return {
            year: {
                "raw_targets": np.array(raw[year - start], dtype=np.float64, copy=True),
                "observed_mask": np.array(observed[year - start], dtype=bool, copy=True),
            }
            for year in range(start, end + 1)
        }

    def reveal_target(self, target_year: int) -> dict[str, Any]:
        """Open one target truth slice after its prediction barrier."""
        history = self.initial_observed_history(int(target_year))
        if int(target_year) not in history:
            raise ArtifactError(f"Target year {target_year} is outside observed graph coverage.")
        value = dict(history[int(target_year)])
        value["year"] = int(target_year)
        return value

    def assert_cutoff_safe(
        self, *, family: str | None = None, cutoff_year: int,
    ) -> None:
        del cutoff_year
        if family is None:
            required = set(record.source_name for record in self.availability_table())
        else:
            required = set(required_sources_for_family(family))
        unsafe = [
            record for record in self.availability_table()
            if record.source_name in required and not record.proven_cutoff_safe
        ]
        if unsafe:
            names = ", ".join(record.source_name for record in unsafe)
            raise ArtifactError(
                "retrospective cutoff-safe availability is unapproved for "
                f"{names}. Update the scientific source catalog with documented causal "
                "approval; publication-vintage uncertainty is not this protocol's gate."
            )

    @staticmethod
    def _validate_iso_columns(frame: Any, columns: tuple[str, ...], source: str) -> None:
        import pandas as pd

        for column in columns:
            values = frame[column].astype(str).str.strip()
            if values.eq("").any() or values.eq("nan").any():
                raise ArtifactError(f"{source} contains empty ISO keys in {column}.")
            if not values.str.fullmatch(r"[A-Z0-9]{3}").all():
                raise ArtifactError(f"{source} contains malformed ISO keys in {column}.")

    def _validate_source_contract(self, record: SourceAvailability, path: Path) -> None:
        """Check serving structure without asserting a historical release vintage."""
        import numpy as np
        import pandas as pd

        source = record.source_name
        required = _SOURCE_REQUIRED_COLUMNS.get(source)
        if required is None:
            raise ArtifactError(f"No executable source contract is defined for {source}.")
        try:
            frame = pd.read_csv(path, low_memory=False)
        except Exception as exc:
            raise ArtifactError(f"Cannot read approved source {source}: {path}: {exc}") from exc
        missing = sorted(required - set(frame.columns))
        if missing:
            raise ArtifactError(f"Approved source {source} lacks required columns: {missing}.")

        keys = _SOURCE_KEY_COLUMNS[source]
        if frame.duplicated(list(keys)).any():
            raise ArtifactError(f"Approved source {source} has duplicate keys: {keys}.")

        if source in {
            "gravity_dataset_C_annual", "gravity_culture_religion",
            "gravity_geo_matrix", "gravity_resistance_static", "gravity_policy_dynamic",
        }:
            iso_columns = ("iso3",) if "iso3" in frame else ("source_iso", "target_iso")
            self._validate_iso_columns(frame, iso_columns, source)

        if source in {"gravity_dataset_C_annual", "gravity_culture_religion", "gravity_policy_dynamic"}:
            years = pd.to_numeric(frame["year"], errors="coerce")
            if years.isna().any() or not np.equal(years, years.astype(int)).all():
                raise ArtifactError(f"{source} has invalid year keys.")
            if int(years.min()) < 1990 or int(years.max()) > 2024:
                raise ArtifactError(f"{source} year range is outside the frozen 1990-2024 panel.")

        if source in {"gravity_geo_matrix", "gravity_resistance_static"}:
            numeric = frame.select_dtypes(include=[np.number]).to_numpy(dtype=float)
            if not np.isfinite(numeric).all():
                raise ArtifactError(f"{source} contains nonfinite required static structure.")

        if source == "gravity_policy_dynamic":
            visa = pd.to_numeric(frame["visa"], errors="coerce")
            if visa.isna().any() or not np.isfinite(visa.to_numpy(dtype=float)).all():
                raise ArtifactError("gravity_policy_dynamic contains nonfinite visa states.")

        if source == "UCDP_conflict":
            year = pd.to_numeric(frame["year_cy"], errors="coerce")
            if year.isna().any() or not np.equal(year, year.astype(int)).all():
                raise ArtifactError("UCDP_conflict has invalid year keys.")
            from Gravity.conflict_loader import load_organized_violence

            loaded = load_organized_violence(path)
            if loaded is None or loaded.duplicated(["iso3", "year"]).any():
                raise ArtifactError("UCDP_conflict loader did not produce unique ISO-year rows.")
            loaded_numeric = loaded.select_dtypes(include=[np.number]).to_numpy(dtype=float)
            if not np.isfinite(loaded_numeric).all():
                raise ArtifactError("UCDP_conflict loader produced nonfinite required values.")

        if source == "OECD_Stocks":
            year = pd.to_numeric(frame["TIME_PERIOD"], errors="coerce")
            if year.isna().any() or not np.equal(year, year.astype(int)).all():
                raise ArtifactError("OECD_Stocks has invalid TIME_PERIOD keys.")
            observed = frame["OBS_VALUE"].notna()
            numeric = pd.to_numeric(frame["OBS_VALUE"], errors="coerce")
            if numeric.loc[observed].isna().any():
                raise ArtifactError("OECD_Stocks has nonnumeric observed values.")
            # Missing OBS_VALUE rows are an explicit existing zero assumption;
            # OBS_STATUS is retained for audit and is not treated as a release gate.

        self._validated_source_contracts.add(source)

    def _assert_approved_source_files_present(self, family: str) -> None:
        """Fail closed on missing or structurally invalid approved sources.

        Loader-level zero/empty fallbacks remain useful for explicit fixture
        builders, but are not admissible after a scientific source approval.
        Derived graph sources are validated by the expanding scope itself.
        """
        repo_root = Path(__file__).resolve().parents[2]
        derived = {
            "bilateral_target_flows",
            "tower_a_snapshots_and_centralities",
            "RF_comparison_features",
        }
        for record in self.availability_table():
            if record.source_name not in required_sources_for_family(family):
                continue
            if not record.proven_cutoff_safe or record.source_name in derived:
                continue
            location = Path(record.source_location)
            candidates = [
                repo_root / location,
                self.data_root / location,
                self.data_root / location.name,
            ]
            path = next((candidate for candidate in candidates if candidate.is_file()), None)
            if path is None:
                raise ArtifactError(
                    f"Approved source {record.source_name} is missing its physical file: "
                    f"{record.source_location}."
                )
            if record.source_name not in self._validated_source_contracts:
                self._validate_source_contract(record, path)

    @staticmethod
    def _array(value: Any) -> Any:
        """Detach framework tensors while preserving only serializable data values."""
        import numpy as np
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        return np.array(value, copy=True)

    def _build_fold_features(
        self, *, train_cutoff_year: int, validation_year: int,
        scoring_mode: str, state_override: Any | None = None,
    ) -> tuple[Any, Any, Any, Any]:
        """Construct one expanding, target-free scope and lazy truth gate."""
        import numpy as np
        from Training.expanding_features import ExpandingFeatureBuilder
        from Training.scope import build_expanding_scope_from_root

        scope = build_expanding_scope_from_root(self.data_root, int(validation_year))
        if int(scope.cutoff_year) != int(train_cutoff_year):
            raise ArtifactError("Expanding provider cutoff and target year disagree.")
        if state_override is not None:
            override = np.asarray(state_override, dtype=np.float64)
            if override.shape != scope.finite_state.shape or not np.all(np.isfinite(override)) or np.any(override < 0):
                raise ArtifactError("Model-private rolling state override is malformed.")
            from dataclasses import replace
            scope = replace(scope, finite_state=np.array(override, copy=True))
        result = ExpandingFeatureBuilder(self.data_root).build(
            family=str(getattr(self, "_building_family", "fusion")),
            scope=scope,
            validation_year=int(validation_year), scoring_mode=scoring_mode,
        )
        previous_source = np.where(
            np.asarray(scope.observed_mask[-1], dtype=bool),
            "observed",
            np.where(
                np.asarray(scope.inference_mask, dtype=bool),
                "recursive_model_prediction" if state_override is not None else "pretest_finite_state",
                "carried_forward_non_inference" if state_override is not None else "pretest_finite_state",
            ),
        )
        result.capability.prediction.previous_lag_source = previous_source
        family = str(getattr(self, "_building_family", "fusion"))
        expected_sources = set(required_sources_for_family(family))
        actual_sources = set(result.source_reads)
        if actual_sources != expected_sources:
            raise ArtifactError(
                f"{family} source-read inventory differs from its declared dependency set: "
                f"missing={sorted(expected_sources - actual_sources)}, "
                f"unexpected={sorted(actual_sources - expected_sources)}."
            )
        return (
            SimpleNamespace(
                fold_id=f"fold_{int(validation_year)}",
                train_end_year=int(train_cutoff_year),
                validation_year=int(validation_year),
            ),
            result.capability,
            result.features,
            result.scoring_gate,
        )

    def _shared_component_data(self, capability: Any, features: Any, scoring: Any) -> dict[str, Any]:
        import numpy as np
        feature_identity = getattr(features, "structural_metadata", None)
        if not isinstance(feature_identity, Mapping):
            feature_identity = {
                "family": str(getattr(self, "_building_family", "unknown")),
                "fold_id": str(capability.fold_id),
                "training_cutoff_year": int(getattr(
                    capability, "train_end_year", getattr(capability.training, "years", (0,))[-1]
                )),
                "validation_year": int(getattr(
                    capability, "validation_year", getattr(capability.prediction, "target_year", 0)
                )),
                "years": list(getattr(features, "years", ())),
                "feature_names": {}, "array_shapes": {},
                "node_labels": list(capability.training.node_labels),
                "node_order": list(capability.training.node_labels),
                "preprocessing_fit_cutoff": int(getattr(
                    capability, "train_end_year", getattr(capability.training, "years", (0,))[-1]
                )),
                "source_availability_classifications": {},
                "scope_mode": "expanding",
            }
        return {
            "fold_id": str(capability.fold_id),
            "fold_manifest": capability.fold_manifest.to_dict(),
            "training": {
                "years": tuple(int(year) for year in capability.training.years),
                "raw_targets": self._array(capability.training.raw_targets),
                "observed_mask": self._array(capability.training.observed_mask),
                "finite_state": self._array(capability.training.finite_state),
                "training_edge_mask": self._array(capability.training.training_edge_mask),
                "node_labels": tuple(capability.training.node_labels),
            },
            "prediction": {
                "target_year": int(capability.prediction.target_year),
                "previous_year": int(capability.prediction.previous_year),
                "state_before": self._array(capability.prediction.state_before),
                "prediction_eligible": self._array(capability.prediction.prediction_eligible),
                "previous_lag_source": self._array(getattr(
                    capability.prediction, "previous_lag_source",
                    np.where(
                        np.asarray(capability.training.observed_mask[-1], dtype=bool),
                        "observed", "pretest_finite_state",
                    ),
                )),
                "node_labels": tuple(capability.prediction.node_labels),
            },
            "feature_identity": {
                **dict(feature_identity),
                "years": tuple(int(year) for year in features.years),
                "provenance": {
                    name: record.to_dict() for name, record in features.provenance.items()
                },
            },
            # Scoring truth is held out from every feature tensor and is only
            # consumed after a trajectory emits a validation prediction.
            "scoring": {
                "validation_year": int(getattr(
                    scoring, "validation_year", getattr(
                        scoring, "target_year", capability.prediction.target_year,
                    )
                )),
                "scoring_mode": str(getattr(scoring, "scoring_mode", "development")),
                "truth_gate": scoring,
            },
        }

    def _components(
        self, capability: Any, features: Any, scoring: Any | None = None,
        *, private_state_applied: bool = False,
    ) -> dict[str, Mapping[str, Any]]:
        """Package cutoff-safe model inputs with the designated scoring gate.

        Args:
            capability: Sealed calendar and prediction masks [nodes, nodes].
            features: Prepared family arrays, including one-column lag matrices
                [rows, 1] for Random Forest and the surge classifier.
            scoring: Optional sealed evaluation object. A target-free placeholder
                is used for test-only direct packaging when it is omitted.
            private_state_applied: Whether a caller supplied model-private history.

        Returns:
            Read-only data components indexed by model family.
        """
        # 1. Resolve shared metadata and gates before packaging any features.
        import numpy as np

        if scoring is None:
            # Test-only direct packaging remains target-free; executable paths
            # always pass the sealed held-out scoring view above.
            class _NoTruthScoring:
                validation_year = capability.prediction.target_year
                raw_targets = np.full_like(capability.prediction.state_before, np.nan)
                observed_mask = np.zeros_like(capability.prediction.prediction_eligible, dtype=bool)
                metric_eligible = np.zeros_like(capability.prediction.prediction_eligible, dtype=bool)
            scoring = _NoTruthScoring()
        shared = self._shared_component_data(capability, features, scoring)
        shared["private_state_applied"] = bool(private_state_applied)
        # 2. Build family data views over the same sealed temporal boundary.
        tower_a = {
            **shared,
            "status": "ready",
            "snapshots": tuple({
                "x": self._array(snapshot.x),
                "edge_index": self._array(snapshot.edge_index),
                "edge_attr": self._array(snapshot.edge_attr),
                "year": int(snapshot.year),
            } for snapshot in features.tower_a_snapshots),
        }
        tower_b = {
            **shared,
            "status": "ready",
            "x_econ": self._array(features.tower_b["x_econ"]),
            "x_conf": self._array(features.tower_b["x_conf"]),
            "x_soc": self._array(features.tower_b["x_soc"]),
        }
        tower_c = {
            **shared,
            "status": "ready",
            "static": self._array(features.tower_c_static),
            "dynamic": self._array(features.tower_c_dynamic),
        }
        random_forest = {
            **shared,
            "status": "ready",
            "train_x": self._array(features.rf_train_x),
            "train_y": self._array(features.rf_train_y),
            "train_years": self._array(features.rf_train_years),
            "validation_x": self._array(features.rf_validation_x),
            "validation_pairs": self._array(features.rf_validation_pairs),
            "feature_names": ("lag_log1p_flow",),
        }
        surge_logistic = {
            **shared,
            "status": "ready",
            "train_x": random_forest["train_x"],
            "train_y": random_forest["train_y"],
            "train_years": random_forest["train_years"],
            "validation_x": random_forest["validation_x"],
            "validation_pairs": random_forest["validation_pairs"],
            "feature_names": ("lag_log1p_flow",),
        }
        minakawa = {}
        for family, variant in (
            ("minakawa_ggae_gravity", "ggae_gravity"),
            ("minakawa_mlp_paper", "mlp_paper"),
            ("minakawa_mlp_rich", "mlp_rich"),
        ):
            node_values = features.minakawa_variant_node_features.get(variant)
            edge_values = features.minakawa_variant_edge_features.get(variant)
            minakawa[family] = {
                **shared,
                "status": "ready" if node_values is not None and edge_values is not None else "not_requested",
                "variant": variant,
                "node_features": self._array(node_values) if node_values is not None else np.empty((0,)),
                "edge_features": self._array(edge_values) if edge_values is not None else np.empty((0,)),
            }
        fusion = {
            **shared,
            "status": "ready",
            # Fusion consumes the same raw arrays as the individual Towers.
            # Keep them at this component boundary so runners never need a
            # provider callback or nested feature object to materialize them.
            "snapshots": tower_a["snapshots"],
            "x_econ": tower_b["x_econ"],
            "x_conf": tower_b["x_conf"],
            "x_soc": tower_b["x_soc"],
            "static": tower_c["static"],
            "dynamic": tower_c["dynamic"],
            "train_x": random_forest["train_x"],
            "train_y": random_forest["train_y"],
            "train_years": random_forest["train_years"],
            "validation_x": random_forest["validation_x"],
            "validation_pairs": random_forest["validation_pairs"],
            "rf_feature_schema": dict(random_forest["feature_identity"]),
        }
        deterministic = {
            **shared,
            "status": "ready",
            "state_history": self._array(capability.training.finite_state),
        }
        gm_training = getattr(features, "gm_training_panel", None)
        gm_prediction = getattr(features, "gm_prediction_panel", None)
        def _panel_records(value: Any) -> list[dict[str, Any]]:
            if value is None:
                return []
            if hasattr(value, "to_dict"):
                return value.to_dict(orient="records")
            return [dict(row) for row in value]

        gm_large = {
            **shared,
            "status": "ready",
            "training_panel": _panel_records(gm_training),
            "prediction_panel": _panel_records(gm_prediction),
            "seed_invariant": True,
            "feature_lag": 1,
            "no_prediction_clipping": True,
        }
        return {
            "tower_a": tower_a,
            "tower_b": tower_b,
            "tower_c": tower_c,
            "random_forest": random_forest,
            "surge_logistic": surge_logistic,
            **minakawa,
            "fusion": fusion,
            "gm_large": gm_large,
            "deterministic_baselines": deterministic,
        }

    def build(
        self, *, family: str | None = None, train_cutoff_year: int | None = None,
        validation_year: int | None = None, phase: str = "broad",
        cutoff_year: int | None = None,
        scoring_mode: str | None = None,
        state_override: Any | None = None,
    ) -> Mapping[str, Any]:
        import numpy as np

        resolved_scoring_mode = scoring_mode_for_phase(phase, scoring_mode)
        if str(phase) == "rolling" and state_override is not None:
            raise ArtifactError(
                "Canonical rolling provider construction cannot consume model-private state."
            )
        # ``cutoff_year`` remains accepted only for old fixture probes.  All
        # provider callers use the explicit family/fold/phase contract.
        if train_cutoff_year is None:
            if cutoff_year is None:
                raise ArtifactError("Provider build requires a training cutoff year.")
            train_cutoff_year = int(cutoff_year)
        if validation_year is None:
            validation_year = int(train_cutoff_year) + 1
        if family is None:
            raise ArtifactError("Provider build requires an explicit family.")
        family = str(family)
        self.assert_cutoff_safe(
            family=family,
            cutoff_year=int(train_cutoff_year),
        )
        self._assert_approved_source_files_present(family)
        self._building_family = family
        fold, capability, features, scoring = self._build_fold_features(
            train_cutoff_year=int(train_cutoff_year), validation_year=int(validation_year),
            scoring_mode=resolved_scoring_mode, state_override=state_override,
        )
        components = self._components(
            capability, features, scoring,
            private_state_applied=state_override is not None,
        )
        return {
            "schema_version": "cutoff_data_payload_v3",
            "family": family,
            "train_cutoff_year": int(train_cutoff_year),
            "validation_year": int(validation_year),
            "phase": str(phase),
            "scoring_mode": resolved_scoring_mode,
            "required_sources": list(required_sources_for_family(family)),
            "components": {family: components[family]},
            "families": {family: {
                "training_cutoff_year": int(train_cutoff_year),
                "validation_year": int(validation_year),
                "phase": str(phase),
                "fold_id": fold.fold_id,
                "feature_hash": str(features.feature_hash),
            }},
        }


def source_availability_table(
    catalog_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    return [record.to_dict() for record in load_source_availability_catalog(catalog_path)]


def require_cutoff_safe_production_provider(
    data_root: Path | str, *, family: str | None = None, cutoff_year: int = 0,
) -> None:
    OECDCutoffProvider(data_root).assert_cutoff_safe(
        family=family, cutoff_year=int(cutoff_year)
    )


def _reject_executable_payload(value: Any, *, path: str, seen: set[int]) -> None:
    """Keep provider payloads data-only; fitting stays repository-owned."""
    identity = id(value)
    if identity in seen:
        return
    seen.add(identity)
    if callable(value):
        raise ArtifactError(f"Cutoff provider payload contains executable code at {path}.")
    if isinstance(value, ABCMapping):
        for key, item in value.items():
            _reject_executable_payload(key, path=f"{path}.<key>", seen=seen)
            _reject_executable_payload(item, path=f"{path}.{key}", seen=seen)
        return
    if isinstance(value, (list, tuple, set, frozenset)):
        for index, item in enumerate(value):
            _reject_executable_payload(item, path=f"{path}[{index}]", seen=seen)
        return
    if isinstance(value, (str, bytes, int, float, bool, type(None), Path)):
        return
    for attribute in ("fit", "step", "parameters", "state_dict"):
        if callable(getattr(value, attribute, None)):
            raise ArtifactError(
                f"Cutoff provider payload contains a model/trainer object at {path}."
            )


def _reject_pending_component(value: Any, *, path: str) -> None:
    if isinstance(value, ABCMapping):
        if "pending" in str(value.get("status", "")).lower():
            raise ArtifactError(f"Cutoff provider payload has a pending component at {path}.")
        for key, item in value.items():
            _reject_pending_component(item, path=f"{path}.{key}")
    elif isinstance(value, (list, tuple, set, frozenset)):
        for index, item in enumerate(value):
            _reject_pending_component(item, path=f"{path}[{index}]")


def validate_provider_payload(
    provider: CutoffFeatureProvider, *, family: str,
    train_cutoff_year: int, validation_year: int, phase: str,
    scoring_mode: str | None = None,
    required_families: Sequence[str] | None = None,
    state_override: Any | None = None,
) -> Mapping[str, Any]:
    expected_scoring_mode = scoring_mode_for_phase(phase, scoring_mode)
    if str(phase) == "rolling" and state_override is not None:
        raise ArtifactError(
            "Canonical rolling payloads may not use model-private state overrides."
        )
    provider.assert_cutoff_safe(family=str(family), cutoff_year=int(train_cutoff_year))
    build_kwargs = {
        "family": str(family), "train_cutoff_year": int(train_cutoff_year),
        "validation_year": int(validation_year), "phase": str(phase),
        "scoring_mode": expected_scoring_mode,
    }
    if state_override is not None:
        build_kwargs["state_override"] = state_override
    try:
        payload = provider.build(**build_kwargs)
    except TypeError as exc:
        if state_override is None:
            raise
        raise ArtifactError(
            "Provider does not implement the model-private rolling state contract."
        ) from exc
    if not isinstance(payload, Mapping):
        raise ArtifactError("Cutoff feature provider must return a mapping.")
    _reject_executable_payload(payload, path="payload", seen=set())
    _reject_pending_component(payload, path="payload")
    declared_cutoff = payload.get("train_cutoff_year", payload.get("cutoff_year"))
    if declared_cutoff is None or int(declared_cutoff) != int(train_cutoff_year):
        raise ArtifactError("Cutoff provider returned data for a different cutoff year.")
    if int(payload.get("validation_year", validation_year)) != int(validation_year):
        raise ArtifactError("Cutoff provider returned data for a different validation year.")
    if str(payload.get("family", family)) != str(family):
        raise ArtifactError("Cutoff provider returned data for a different family.")
    if str(payload.get("phase", phase)) != str(phase):
        raise ArtifactError("Cutoff provider returned data for a different phase.")
    if str(payload.get("scoring_mode", expected_scoring_mode)) != expected_scoring_mode:
        raise ArtifactError("Cutoff provider returned data for a different scoring mode.")
    required_families = tuple(required_families or (family,))
    families = payload.get("families")
    if not isinstance(families, Mapping):
        raise ArtifactError("Cutoff provider family payload must be a mapping.")
    missing = sorted(set(required_families) - set(families))
    if missing:
        raise ArtifactError(f"Cutoff provider payload lacks families: {missing}")
    components = payload.get("components")
    if not isinstance(components, Mapping):
        raise ArtifactError("Cutoff provider component payload must be a mapping.")
    missing_components = sorted(set(required_families) - set(components))
    if missing_components:
        raise ArtifactError(
            f"Cutoff provider payload lacks component contracts: {missing_components}"
        )
    expected_sources = list(required_sources_for_family(str(family)))
    if list(payload.get("required_sources", ())) != expected_sources:
        raise ArtifactError("Cutoff provider payload has the wrong family source dependencies.")
    for name in required_families:
        if components[name].get("status") != "ready":
            raise ArtifactError(f"Cutoff provider component is not ready: {name}.")
    return payload


class _SyntheticTruthGate:
    def __init__(
        self, raw: Any | None, observed: Any | None, target_year: int,
        inference_mask: Any | None = None, evaluation_mask: Any | None = None,
        previous_observed: Any | None = None, scoring_mode: str = "development",
        truth_loader: Any | None = None,
    ):
        import numpy as np

        if (raw is None) != (observed is None):
            raise ArtifactError("Synthetic truth gate requires both target arrays or neither.")
        if raw is None and not callable(truth_loader):
            raise ArtifactError("Synthetic truth gate lacks a lazy target loader.")
        self.raw = None if raw is None else np.asarray(raw, dtype=np.float64)
        self.observed = None if observed is None else np.asarray(observed, dtype=bool)
        self.target_year = int(target_year)
        if inference_mask is None:
            if self.raw is None:
                raise ArtifactError("Lazy synthetic truth gate requires an inference mask.")
            self.inference_mask = np.ones_like(self.raw, dtype=bool)
        else:
            self.inference_mask = np.asarray(inference_mask, dtype=bool)
        self.evaluation_mask = np.asarray(
            self.inference_mask if evaluation_mask is None else evaluation_mask,
            dtype=bool,
        )
        self.previous_observed = np.asarray(
            self.observed if previous_observed is None else previous_observed,
            dtype=bool,
        )
        self.scoring_mode = scoring_mode
        if self.scoring_mode not in SCORING_MODES:
            raise ArtifactError(f"Unsupported synthetic scoring mode: {self.scoring_mode!r}.")
        if self.evaluation_mask.shape != self.inference_mask.shape:
            raise ArtifactError("Synthetic scoring evaluation mask has the wrong shape.")
        if self.previous_observed.shape != self.inference_mask.shape:
            raise ArtifactError("Synthetic previous-observed mask has the wrong shape.")
        if np.any(np.diag(self.evaluation_mask)):
            raise ArtifactError("Synthetic scoring evaluation mask contains diagonal corridors.")
        if np.any(self.evaluation_mask & ~self.inference_mask):
            raise ArtifactError(
                "Synthetic scoring evaluation mask is not a subset of the inference universe."
            )
        self.opened = False
        self.reveal_count = 0
        self._truth_loader = truth_loader
        self._scoring_view = None

    def _load_truth(self) -> tuple[Any, Any]:
        import numpy as np

        if self.raw is None or self.observed is None:
            loader = self._truth_loader
            if not callable(loader):  # pragma: no cover - constructor validates this
                raise ArtifactError("Synthetic truth gate lost its lazy target loader.")
            raw, observed = loader()
            self.raw = np.asarray(raw, dtype=np.float64)
            self.observed = np.asarray(observed, dtype=bool)
        return self.raw, self.observed

    def open_after_prediction(self, prediction_log: Any) -> Any:
        import numpy as np
        from Scientific_Protocol.scoped_data import ScoringView

        prediction = np.asarray(prediction_log, dtype=np.float64)
        if prediction.shape != self.inference_mask.shape:
            raise ArtifactError("Synthetic scoring prediction has the wrong shape.")
        if self.opened or self.reveal_count:
            raise ArtifactError("Synthetic target truth gate was already opened.")
        if not np.all(np.isfinite(prediction[self.inference_mask])):
            raise ArtifactError("Synthetic scoring requires a finite materialized prediction.")
        raw, observed = self._load_truth()
        if raw.shape != self.inference_mask.shape or observed.shape != self.inference_mask.shape:
            raise ArtifactError("Synthetic scoring truth arrays have the wrong shape.")
        self.opened = True
        self.reveal_count += 1
        eligible = (
            self.inference_mask & self.evaluation_mask & self.previous_observed
            & observed & np.isfinite(raw) & np.isfinite(prediction)
        )
        if self.scoring_mode == "development":
            scoring_view = ScoringView(
                validation_year=self.target_year,
                raw_targets=raw.copy(), observed_mask=observed.copy(),
                metric_eligible=eligible,
                evaluation_edge_mask=self.evaluation_mask.copy(),
                scoring_mode=self.scoring_mode,
            )
            self._scoring_view = scoring_view
            return scoring_view
        expected = self.inference_mask.copy()
        world = np.where(
            np.isfinite(raw).any(axis=0),
            np.nansum(np.where(observed, raw, np.nan), axis=0),
            np.nan,
        )
        world_available = np.isfinite(world)
        observed_expected = (expected & observed).sum(axis=0)
        expected_count = expected.sum(axis=0)
        complete = observed_expected == expected_count
        mass = np.where(complete, world, np.nan)
        mass_source = np.where(complete, "complete_bilateral_sum", "mass_truth_unavailable")
        current_country = observed & self.inference_mask
        mass_prediction = np.broadcast_to(
            np.asarray(world_available & complete)[None, :], self.raw.shape
        ).copy() & current_country
        scoring_view = ScoringView(
            validation_year=self.target_year,
            raw_targets=raw.copy(), observed_mask=observed.copy(),
            metric_eligible=eligible,
            inference_eligible=self.inference_mask.copy(),
            evaluation_edge_mask=self.evaluation_mask.copy(),
            world_total=np.broadcast_to(world[None, :], self.raw.shape).copy(),
            world_total_available=np.broadcast_to(world_available[None, :], self.raw.shape).copy(),
            world_mass_eval_eligible=np.broadcast_to(world_available[None, :], self.raw.shape).copy(),
            mass_truth=np.broadcast_to(mass[None, :], self.raw.shape).copy(),
            mass_truth_available=np.broadcast_to(np.isfinite(mass)[None, :], self.raw.shape).copy(),
            mass_truth_source=np.broadcast_to(mass_source[None, :], self.raw.shape).copy(),
            mass_prediction_eligible=mass_prediction,
            mass_prediction_mask_type=np.full(self.raw.shape, "current_year_observed_country_mask", dtype=object),
            expected_corridor_count=np.broadcast_to(expected_count[None, :], self.raw.shape).copy(),
            observed_expected_corridor_count=np.broadcast_to(observed_expected[None, :], self.raw.shape).copy(),
            missing_expected_corridor_count=np.broadcast_to((expected_count - observed_expected)[None, :], self.raw.shape).copy(),
            expected_bilateral_corridor=expected,
            current_year_observed_country=current_country,
            current_year_observed_corridor_count=np.broadcast_to(current_country.sum(axis=0)[None, :], self.raw.shape).copy(),
            scoring_mode=self.scoring_mode,
        )
        self._scoring_view = scoring_view
        return scoring_view

    @property
    def opened_scoring_view(self) -> Any:
        return self._scoring_view

    def reveal_observed_history(self) -> dict[str, Any]:
        if not self.opened:
            raise ArtifactError(
                "Synthetic target observations cannot open before post-prediction scoring."
            )
        raw, observed = self._load_truth()
        return {
            "raw_targets": raw.copy(), "observed_mask": observed.copy(),
            "year": self.target_year,
        }


class SyntheticCutoffProvider:
    """Genuine small graph-temporal provider for bounded software smokes."""

    def availability_table(self) -> tuple[SourceAvailability, ...]:
        return tuple(
            SourceAvailability(
                family, "synthetic_year", "year <= cutoff", "explicit fixture",
                "construct fixture after cutoff validation", True,
                "synthetic test data",
            )
            for family in PROVIDER_FAMILIES
        )

    def initial_observed_history(self, cutoff_year: int) -> dict[int, dict[str, Any]]:
        arrays = self._arrays(int(cutoff_year), int(cutoff_year) + 1)
        return {
            int(year): {
                "raw_targets": arrays["raw"][index].copy(),
                "observed_mask": arrays["observed"][index].copy(),
            }
            for index, year in enumerate(arrays["train_years"])
        }

    def reveal_target(self, target_year: int) -> dict[str, Any]:
        # ``_arrays`` stores direct truth only through its training cutoff.
        # Build through the requested target so the barrier reveals that year,
        # never the preceding cutoff slice.
        arrays = self._arrays(int(target_year), int(target_year) + 1)
        return {
            "raw_targets": arrays["raw"][-1].copy(),
            "observed_mask": arrays["observed"][-1].copy(),
            "year": int(target_year),
        }

    def assert_cutoff_safe(
        self, *, family: str | None = None, cutoff_year: int,
    ) -> None:
        if int(cutoff_year) < 1:
            raise ArtifactError("Synthetic cutoff year must be positive.")
        if family is not None and family not in PROVIDER_FAMILIES:
            raise ArtifactError(f"Synthetic provider does not know family {family!r}.")

    @staticmethod
    def _arrays(train_cutoff_year: int, validation_year: int) -> dict[str, Any]:
        import numpy as np

        start = 1995
        n = 4
        train_years = tuple(range(start, int(train_cutoff_year) + 1))
        t = len(train_years)
        years = (*train_years, int(validation_year))
        raw = np.zeros((t, n, n), dtype=np.float64)
        for index, year in enumerate(train_years):
            for source in range(n):
                for destination in range(n):
                    if source != destination:
                        raw[index, source, destination] = float(
                            2.0 + ((year - start + source * 3 + destination) % 9)
                        )
        observed = np.ones_like(raw, dtype=bool)
        inference = ~np.eye(n, dtype=bool)
        training_edge_mask = inference.copy()
        training_edge_mask[0, 1] = False
        fixed_evaluation_mask = inference.copy()
        fixed_evaluation_mask[1, 0] = False
        finite = raw.copy()
        labels = tuple(f"S{index}" for index in range(n))
        rows, cols = np.where(inference)
        snapshots = []
        for index, year in enumerate(years):
            import torch
            from torch_geometric.data import Data

            state = raw[-1] if index == t else raw[index]
            x = np.column_stack([
                state.sum(axis=1), state.sum(axis=0),
                (state > 0).sum(axis=1), (state > 0).sum(axis=0),
            ]).astype(np.float32)
            edge = np.stack([
                np.log1p(state[rows, cols]), np.ones(len(rows), dtype=np.float64),
            ], axis=1).astype(np.float32)
            snapshots.append(Data(
                x=torch.as_tensor(x),
                edge_index=torch.as_tensor(np.stack([rows, cols]), dtype=torch.long),
                edge_attr=torch.as_tensor(edge), year=int(year),
            ))
        base = np.arange(n * (t + 1) * 2, dtype=np.float32).reshape(n, t + 1, 2) / 100.0
        tower_b = {
            "x_econ": base.copy(), "x_conf": (base + 0.2).copy(),
            "x_soc": (base + 0.4).copy(),
        }
        tower_c_static = np.stack([
            np.ones((n, n), dtype=np.float32),
            np.eye(n, dtype=np.float32),
        ], axis=-1)
        dynamic = np.zeros((n, n, t + 1, 2), dtype=np.float32)
        dynamic[:, :, :, 0] = np.log1p(np.concatenate([raw, raw[-1:]], axis=0)).transpose(1, 2, 0)
        dynamic[:, :, :, 1] = 0.1
        min_nodes = {
            "ggae_gravity": np.ones((t + 1, n, 1), dtype=np.float32),
            "mlp_paper": np.ones((t + 1, n, 2), dtype=np.float32),
            "mlp_rich": np.ones((t + 1, n, 20), dtype=np.float32),
        }
        min_edges = {
            "ggae_gravity": np.ones((t + 1, n, n, 1), dtype=np.float32),
            "mlp_paper": np.ones((t + 1, n, n, 2), dtype=np.float32),
            "mlp_rich": np.ones((t + 1, n, n, 7), dtype=np.float32),
        }
        train_x, train_y, train_year = [], [], []
        for index in range(1, t):
            for source, destination in zip(rows, cols):
                train_x.append([np.log1p(raw[index - 1, source, destination])])
                train_y.append(np.log1p(raw[index, source, destination]))
                train_year.append(train_years[index])
        return {
            "train_years": train_years, "years": years, "raw": raw,
            "observed": observed, "finite": finite, "inference": inference,
            "labels": labels, "snapshots": tuple(snapshots), "tower_b": tower_b,
            "training_edge_mask": training_edge_mask,
            "fixed_evaluation_mask": fixed_evaluation_mask,
            "tower_c_static": tower_c_static, "tower_c_dynamic": dynamic,
            "min_nodes": min_nodes, "min_edges": min_edges,
            "rf_train_x": np.asarray(train_x, dtype=np.float64),
            "rf_train_y": np.asarray(train_y, dtype=np.float64),
            "rf_train_years": np.asarray(train_year, dtype=np.int64),
            "rf_validation_x": np.log1p(raw[-1, rows, cols]).reshape(-1, 1),
            "rf_validation_pairs": np.stack([rows, cols], axis=1).astype(np.int64),
        }

    def build(
        self, *, family: str | None = None, train_cutoff_year: int | None = None,
        validation_year: int | None = None, phase: str = "broad",
        cutoff_year: int | None = None,
        scoring_mode: str | None = None,
        state_override: Any | None = None,
    ) -> Mapping[str, Any]:
        """Build a synthetic family payload with the real cutoff and truth contracts.

        Args:
            family: Requested model family, defaulting to Fusion.
            train_cutoff_year: Last observable training year.
            validation_year: Synthetic target year, defaulting to cutoff plus one.
            phase: Development or rolling execution stage.
            cutoff_year: Alternate cutoff argument when train_cutoff_year is absent.
            scoring_mode: Optional scoring-policy override supported by the phase.
            state_override: Optional finite history [years, nodes, nodes] for
                non-rolling test calls.

        Returns:
            Synthetic feature payload and a still-sealed target truth gate.

        Raises:
            ArtifactError: If the family, cutoff, stage, or history violates the contract.
        """
        # 1. Resolve the calendar and generate observations through the cutoff.
        import numpy as np

        resolved_scoring_mode = scoring_mode_for_phase(phase, scoring_mode)
        if str(phase) == "rolling" and state_override is not None:
            raise ArtifactError(
                "Canonical rolling provider construction cannot consume model-private state."
            )
        if train_cutoff_year is None:
            train_cutoff_year = cutoff_year
        if train_cutoff_year is None:
            raise ArtifactError("Synthetic provider requires a training cutoff year.")
        if validation_year is None:
            validation_year = int(train_cutoff_year) + 1
        family = str(family or "fusion")
        self.assert_cutoff_safe(family=family, cutoff_year=int(train_cutoff_year))
        self.calls.append({
            "family": family, "train_cutoff_year": int(train_cutoff_year),
            "validation_year": int(validation_year), "phase": str(phase),
            "scoring_mode": resolved_scoring_mode,
        })
        arrays = self._arrays(int(train_cutoff_year), int(validation_year))
        if state_override is not None:
            override = np.asarray(state_override, dtype=np.float64)
            if override.shape != arrays["finite"].shape or not np.all(np.isfinite(override)) or np.any(override < 0):
                raise ArtifactError("Synthetic model-private rolling state override is malformed.")
            arrays["finite"] = np.array(override, copy=True)
            arrays["tower_c_dynamic"] = np.array(arrays["tower_c_dynamic"], copy=True)
            arrays["tower_c_dynamic"][:, :, : len(arrays["train_years"]), 0] = np.log1p(
                arrays["finite"]
            ).transpose(1, 2, 0)
        # 2. Package the observed history and defer target truth to its gate.
        labels = arrays["labels"]
        def target_truth() -> tuple[Any, Any]:
            target_arrays = self._arrays(int(validation_year), int(validation_year) + 1)
            return target_arrays["raw"][-1], target_arrays["observed"][-1]
        shared = {
            "fold_id": f"fold_{int(validation_year)}",
            "fold_manifest": {
                "fold_id": f"fold_{int(validation_year)}",
                "train_end_year": int(train_cutoff_year),
                "validation_year": int(validation_year),
                "node_labels": list(labels), "scope_mode": "expanding",
            },
            "training": {
                "years": tuple(int(year) for year in arrays["train_years"]),
                "raw_targets": arrays["raw"], "observed_mask": arrays["observed"],
                "finite_state": arrays["finite"],
                "training_edge_mask": arrays["training_edge_mask"], "node_labels": labels,
            },
            "prediction": {
                "target_year": int(validation_year), "previous_year": int(train_cutoff_year),
                "state_before": arrays["finite"][-1],
                "prediction_eligible": arrays["inference"],
                "node_labels": labels,
                "previous_lag_source": np.where(
                    arrays["observed"][-1],
                    "observed",
                    np.where(
                        arrays["inference"],
                        "recursive_model_prediction" if state_override is not None else "pretest_finite_state",
                        "carried_forward_non_inference" if state_override is not None else "pretest_finite_state",
                    ),
                ),
            },
            "private_state_applied": state_override is not None,
            "feature_identity": {
                "family": family, "fold_id": f"fold_{int(validation_year)}",
                "training_cutoff_year": int(train_cutoff_year),
                "validation_year": int(validation_year), "years": list(arrays["years"]),
                "feature_names": {"rf": ["lag_log1p_flow"]},
                "array_shapes": {"raw_targets": list(arrays["raw"].shape), "nodes": [len(labels)]},
                "node_labels": list(labels), "node_order": list(labels),
                "preprocessing_fit_cutoff": int(train_cutoff_year),
                "source_availability_classifications": {"synthetic": "test_fixture"},
                "scope_mode": "expanding",
            },
            "scoring": {
                "validation_year": int(validation_year),
                "truth_gate": _SyntheticTruthGate(
                    None, None, int(validation_year), arrays["inference"], (
                        arrays["training_edge_mask"]
                        if resolved_scoring_mode == "development"
                        else arrays["fixed_evaluation_mask"]
                    ), arrays["observed"][-1], resolved_scoring_mode,
                    truth_loader=target_truth,
                ),
            },
        }
        snapshot_payload = tuple({
            "x": value.x.detach().cpu().numpy(),
            "edge_index": value.edge_index.detach().cpu().numpy(),
            "edge_attr": value.edge_attr.detach().cpu().numpy(),
            "year": int(value.year),
        } for value in arrays["snapshots"])
        components = {
            "tower_a": {**shared, "status": "ready", "snapshots": snapshot_payload},
            "tower_b": {**shared, "status": "ready", **arrays["tower_b"]},
            "tower_c": {
                **shared, "status": "ready", "static": arrays["tower_c_static"],
                "dynamic": arrays["tower_c_dynamic"],
            },
            "random_forest": {
                **shared, "status": "ready", "train_x": arrays["rf_train_x"],
                "train_y": arrays["rf_train_y"], "train_years": arrays["rf_train_years"],
                "validation_x": arrays["rf_validation_x"],
                "validation_pairs": arrays["rf_validation_pairs"],
                "feature_names": ("lag_log1p_flow",),
            },
            "surge_logistic": {
                **shared, "status": "ready", "train_x": arrays["rf_train_x"],
                "train_y": arrays["rf_train_y"], "train_years": arrays["rf_train_years"],
                "validation_x": arrays["rf_validation_x"],
                "validation_pairs": arrays["rf_validation_pairs"],
                "feature_names": ("lag_log1p_flow",),
            },
            "deterministic_baselines": {
                **shared, "status": "ready", "state_history": arrays["finite"],
            },
        }
        import pandas as pd
        gm_pairs = np.asarray(np.where(arrays["inference"])).T

        def gm_records(target_indices: Sequence[int], *, include_truth: bool) -> list[dict[str, Any]]:
            records: list[dict[str, Any]] = []
            for target_index in target_indices:
                target_index = int(target_index)
                target_year = int(arrays["years"][target_index])
                source = gm_pairs[:, 0]
                destination = gm_pairs[:, 1]
                previous = arrays["finite"][max(0, target_index - 1), source, destination]
                block: dict[str, Any] = {
                    "Year_Idx": target_index, "Year": target_year,
                    "Feature_Year": target_year - 1,
                    "Source_Index": source, "Destination_Index": destination,
                    "Corridor": [f"{a}_{b}" for a, b in zip(source, destination)],
                    "Prev_Flow": previous, "Prev_Log": np.log1p(previous),
                    "log_population_origin": np.log1p(source + 2.0),
                    "log_population_destination": np.log1p(destination + 2.0),
                    "log_gdp_pc_origin": np.log1p(source + 3.0),
                    "log_gdp_pc_destination": np.log1p(destination + 3.0),
                    "log_distance": np.log1p(np.abs(source - destination) + 1.0),
                    "log_lagged_flow": np.log1p(previous),
                    "log_migrant_stock": np.log1p(source + destination + 1.0),
                    "contiguity": (np.abs(source - destination) == 1).astype(float),
                    "common_official_language": (source % 2 == destination % 2).astype(float),
                    "log_unemployment_origin": np.log1p(source + 4.0),
                    "log_unemployment_destination": np.log1p(destination + 4.0),
                    "period": str(target_year),
                }
                if include_truth:
                    truth = arrays["raw"][target_index, source, destination]
                    target_observed = arrays["observed"][target_index, source, destination]
                    block.update({
                        "Target_Observed": target_observed,
                        "Prev_Target_Observed": arrays["observed"][target_index - 1, source, destination],
                        "True_Log": np.where(target_observed, np.log1p(truth), np.nan),
                    })
                records.extend(pd.DataFrame(block).to_dict(orient="records"))
            return records

        components["gm_large"] = {
            **shared, "status": "ready", "seed_invariant": True,
            "feature_lag": 1, "no_prediction_clipping": True,
            "training_panel": gm_records(range(1, len(arrays["train_years"])), include_truth=True),
            "prediction_panel": gm_records((len(arrays["train_years"]),), include_truth=False),
        }
        for family_name, variant in (
            ("minakawa_ggae_gravity", "ggae_gravity"),
            ("minakawa_mlp_paper", "mlp_paper"),
            ("minakawa_mlp_rich", "mlp_rich"),
        ):
            components[family_name] = {
                **shared, "status": "ready", "variant": variant,
                "node_features": arrays["min_nodes"][variant],
                "edge_features": arrays["min_edges"][variant],
            }
        components["fusion"] = {
            **shared, "status": "ready", "snapshots": snapshot_payload,
            **arrays["tower_b"], "static": arrays["tower_c_static"],
            "dynamic": arrays["tower_c_dynamic"],
            "train_x": arrays["rf_train_x"], "train_y": arrays["rf_train_y"],
            "train_years": arrays["rf_train_years"],
            "validation_x": arrays["rf_validation_x"],
            "validation_pairs": arrays["rf_validation_pairs"],
        }
        requested_components = components if family == "fusion" else {family: components[family]}
        return {
            "schema_version": "cutoff_data_payload_v3",
            "family": family,
            "train_cutoff_year": int(train_cutoff_year),
            "validation_year": int(validation_year),
            "phase": str(phase),
            "scoring_mode": resolved_scoring_mode,
            "required_sources": list(required_sources_for_family(family)),
            "components": requested_components,
            "families": {family: {
                "training_cutoff_year": int(train_cutoff_year),
                "validation_year": int(validation_year),
                "phase": str(phase),
            }},
        }

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
