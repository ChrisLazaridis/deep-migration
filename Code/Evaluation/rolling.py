"""Expanding-window rolling evaluation orchestration for the canonical methodology.

This module owns causal scheduling and resumability, not model mathematics.
Model-family fitters receive only the observed history allowed for their target
year and must build a fresh model from the selected frozen configuration.
"""
from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from Scientific_Protocol.artifacts import atomic_write_bytes, sha256_file
from Scientific_Protocol.methodology_artifacts import (
    ArtifactError, CandidateInfeasible, build_cohort_record, build_unit_record,
    read_json_object, unit_identity, write_cohort_record, write_unit_record,
)
from Comparison.contracts import KNOCKOUT_TOWERS
from Training.providers import CutoffFeatureProvider, validate_provider_payload
from .numerical_divergence import NumericalDivergenceError
from .resume import reusable_unit


FUSION_CONDITIONS = ("rolling", "rf_distill")
KNOCKOUTS = KNOCKOUT_TOWERS
DETERMINISTIC_BASELINES = (
    "persistence", "rolling_mean_3", "rolling_mean_5", "rolling_median_5",
    "linear_drift_5", "exponentially_weighted_mean_5", "residual_anchor",
    "destination_scaled_persistence",
)


class NumericalDivergence(ArtifactError):
    """A scientific target-year outcome, distinct from an operational failure."""

    def __init__(self, reason: str, diagnostics: Mapping[str, Any] | None = None) -> None:
        self.diagnostics = dict(diagnostics or {})
        super().__init__(str(reason))


@dataclass(frozen=True)
class RollingUnit:
    model_family: str
    condition: str | None
    seed: int | None
    target_year: int
    role: str | None = None

    @property
    def training_cutoff(self) -> int:
        return self.target_year - 1

    @property
    def is_fusion(self) -> bool:
        return self.model_family == "fusion"

    @property
    def trainable_components(self) -> tuple[str, ...]:
        """Return the modules physically constructed and fitted for this unit."""
        if self.is_fusion:
            excluded = (
                self.condition.split("_knockout_", 1)[1]
                if self.condition and "_knockout_" in self.condition else None
            )
            return tuple(
                family for family in ("tower_a", "tower_b", "tower_c")
                if family != excluded
            ) + ("fusion",)
        if self.model_family in DETERMINISTIC_BASELINES:
            return ()
        return (self.model_family,)


@dataclass(frozen=True)
class RollingFitRequest:
    unit: RollingUnit
    training_years: tuple[int, ...]
    observed_history: Mapping[int, Any]
    selected_configuration: Mapping[str, Any]
    selected_config_name: str
    parent_condition: str | None
    trainable_components: tuple[str, ...]
    previous_outer_checkpoint: None = None
    cutoff_payload: Mapping[str, Any] | None = None

    def validate(self) -> None:
        """Validate time boundaries and active-module inventory."""
        if not self.training_years:
            raise ArtifactError("A rolling fit has no historical training years.")
        if max(self.training_years) > self.unit.training_cutoff:
            raise ArtifactError("Rolling fit exposes data after its training cutoff.")
        if self.unit.target_year in self.training_years:
            raise ArtifactError("Rolling fit includes its target year in training.")
        if set(self.training_years) != set(self.observed_history):
            raise ArtifactError("Rolling fit history must be explicitly observed for every training year.")
        if self.previous_outer_checkpoint is not None:
            raise ArtifactError("Rolling fits may not initialize from a prior outer checkpoint.")
        if self.unit.is_fusion and self.trainable_components != self.unit.trainable_components:
            raise ArtifactError("Fusion rolling active modules differ from its knockout condition.")


def build_rolling_roster(
    *,
    enabled_model_families: Iterable[str],
    target_years: Iterable[int],
    final_seeds: Iterable[int],
    include_knockouts: bool = True,
) -> tuple[RollingUnit, ...]:
    """Derive model-year work units, treating logistic surge as seed invariant.

    Args:
        enabled_model_families: Configured family names.
        target_years: Sorted outer target years.
        final_seeds: Seed inventory for stochastic models.
        include_knockouts: Whether to include configured Fusion ablations.

    Returns:
        One seed-invariant surge classifier and configured units per target year.
    """
    families = tuple(str(name) for name in enabled_model_families)
    years = tuple(int(year) for year in target_years)
    seeds = tuple(int(seed) for seed in final_seeds)
    if len(set(years)) != len(years) or tuple(sorted(years)) != years:
        raise ArtifactError("Rolling roster target years must be sorted and unique.")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ArtifactError("Rolling roster final seeds must be unique and non-empty.")
    units: list[RollingUnit] = []
    for year in years:
        for family in families:
            if family in {"tower_fusion", "fusion"}:
                for condition in FUSION_CONDITIONS:
                    for seed in seeds:
                        units.append(RollingUnit("fusion", condition, seed, year, "principal"))
                        if include_knockouts:
                            units.extend(
                                RollingUnit(
                                    "fusion", f"{condition}_knockout_{tower}", seed, year,
                                    "knockout",
                                )
                                for tower in KNOCKOUTS
                            )
            elif family == "deterministic_baselines":
                units.extend(
                    RollingUnit(name, name, None, year, "deterministic")
                    for name in DETERMINISTIC_BASELINES
                )
            elif family == "gm_large":
                units.append(RollingUnit(family, None, None, year, "comparison"))
            elif family == "surge_logistic":
                units.append(RollingUnit(family, "final", None, year, "comparison"))
            else:
                units.extend(
                    RollingUnit(family, None, seed, year, "comparison")
                    for seed in seeds
                )
    identities = [
        (unit.model_family, unit.condition, unit.seed, unit.target_year) for unit in units
    ]
    if len(set(identities)) != len(identities):
        raise ArtifactError("Configured rolling roster contains duplicate model-year units.")
    return tuple(units)


def assert_causal_teacher_rows(rows: Iterable[Mapping[str, Any]], *, target_year: int) -> None:
    """Require RF teacher fits and teacher targets to precede the outer target."""
    for row in rows:
        teacher_target = int(row["target_year"])
        cutoff = int(row["fit_cutoff_year"])
        if cutoff >= teacher_target:
            raise ArtifactError("RF teacher row used its own target or future data.")
        if teacher_target > target_year - 1 or cutoff > target_year - 1:
            raise ArtifactError("RF teacher for an outer fit uses target-year information.")


def deterministic_history_window(
    history: Sequence[float], *, target_year: int, source_years: Sequence[int], window: int,
) -> tuple[float, ...]:
    """Return only observed values available before ``target_year``."""
    if len(history) != len(source_years):
        raise ArtifactError("Deterministic baseline history/year lengths differ.")
    allowed = [float(value) for year, value in zip(source_years, history) if year < target_year]
    if not allowed:
        raise ArtifactError("Deterministic baseline has no causal history.")
    return tuple(allowed[-int(window):])


FitUnit = Callable[[RollingFitRequest], Mapping[str, Any]]
EvaluateUnit = Callable[[RollingFitRequest, Mapping[str, Any]], Mapping[str, Any]]
ResumeUnit = Callable[[RollingFitRequest, Mapping[str, Any]], Mapping[str, Any]]


def _unit_id(unit: RollingUnit) -> str:
    return unit_identity(
        family=unit.model_family, condition=unit.condition,
        seed=unit.seed, target_year=unit.target_year,
    )


def _snapshot_scoring_view(path: Path, scoring_view: Any) -> str:
    """Persist the post-barrier truth view without pickle or executable state."""
    import dataclasses
    import numpy as np

    values: dict[str, np.ndarray] = {}
    for field in dataclasses.fields(scoring_view):
        value = getattr(scoring_view, field.name)
        if value is None:
            continue
        array = np.asarray(value)
        if array.dtype.kind == "O":
            array = array.astype(str)
        values[field.name] = np.array(array, copy=True)
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **values)
    return atomic_write_bytes(path, buffer.getvalue())


def _load_scoring_view(path: Path, expected_sha256: str) -> Any:
    """Load a durable scoring view only after its cohort state authorizes it."""
    import numpy as np
    from Scientific_Protocol.scoped_data import ScoringView

    if not path.is_file():
        raise ArtifactError(f"Rolling cohort truth snapshot is missing: {path}")
    if sha256_file(path) != str(expected_sha256):
        raise ArtifactError(f"Rolling cohort truth snapshot hash mismatch: {path}")
    try:
        with np.load(path, allow_pickle=False) as archive:
            values = {
                name: np.array(archive[name], copy=True)
                for name in archive.files
            }
    except Exception as exc:
        raise ArtifactError(f"Rolling cohort truth snapshot cannot be loaded: {path}") from exc
    allowed = {field.name for field in __import__("dataclasses").fields(ScoringView)}
    if not set(values) <= allowed:
        raise ArtifactError("Rolling cohort truth snapshot contains unknown fields.")
    if "validation_year" in values:
        values["validation_year"] = int(values["validation_year"].reshape(-1)[0])
    if "scoring_mode" in values:
        values["scoring_mode"] = str(values["scoring_mode"].reshape(-1)[0])
    return ScoringView(**values)


def fit_canonical_fusion_request(
    request: RollingFitRequest, **fit_kwargs: Any,
) -> Mapping[str, Any]:
    """Adapt one rolling unit into the shared concatenation Fusion trainer.

    Args:
        request: Target-local Fusion unit and its selected condition settings.
        **fit_kwargs: Repository-owned fit inputs and output paths.

    Returns:
        Checkpoint and active architecture metadata for managed publication.

    Raises:
        ArtifactError: If the unit, seed, or knockout identity is invalid.
    """
    if not request.unit.is_fusion:
        raise ArtifactError("Canonical Fusion fitter received a non-Fusion unit.")
    if request.unit.seed is None:
        raise ArtifactError("Canonical Fusion fitter requires a model seed.")
    from Training.fusion_final_fit import fit_fusion_unit
    from Training.fusion_trainer import FUSION_CHECKPOINT_SCHEMA

    condition = str(request.unit.condition)
    representation_knockout = (
        condition.split("_knockout_", 1)[1]
        if "_knockout_" in condition else None
    )
    if representation_knockout is not None and representation_knockout not in KNOCKOUTS:
        raise ArtifactError("Unknown Fusion representation knockout.")
    result = fit_fusion_unit(
        cutoff_year=request.unit.training_cutoff,
        selected_parent_condition_config={
            "selected_configuration_name": request.selected_config_name,
            "parameters": dict(request.selected_configuration),
        },
        seed=int(request.unit.seed),
        condition=request.parent_condition or condition,
        representation_knockout=representation_knockout,
        previous_outer_checkpoint=request.previous_outer_checkpoint,
        **fit_kwargs,
    )
    return {
        "checkpoint_path": fit_kwargs.get("checkpoint_path"),
        "tensor_dimensions": {
            name: list(value.shape)
            for name, value in result.model.state_dict().items()
            if hasattr(value, "shape")
        },
        "checkpoint_schema": FUSION_CHECKPOINT_SCHEMA,
        "checkpoint_components": {
            name: True for name in result.model.fusion_state_components
        },
        "architecture": "plain_concatenation",
        "active_towers": list(result.model.active_towers),
        "head_input_dim": int(result.model.head_input_dim),
        "tensor_dtypes": {
            name: str(value.dtype)
            for name, value in result.model.state_dict().items()
            if hasattr(value, "dtype")
        },
        "result": result,
    }


class RollingEvaluationEngine:
    """Run target-local fits while preserving year-local failure semantics."""

    def __init__(
        self,
        *,
        output_root: Path | str,
        observed_history: Mapping[int, Any],
        selected_configurations: Mapping[str, Mapping[str, Any]],
        provider: CutoffFeatureProvider | None = None,
        selection_registry: Mapping[str, Any] | None = None,
    ) -> None:
        self.output_root = Path(output_root)
        self.observed_history = {int(year): value for year, value in observed_history.items()}
        self.selected_configurations = {
            str(name): dict(value) for name, value in selected_configurations.items()
        }
        self.provider = provider
        self.selection_registry = None if selection_registry is None else dict(selection_registry)

    def _unit_paths(self, unit: RollingUnit) -> tuple[Path, Path, Path]:
        condition = unit.condition or "default"
        seed = "deterministic" if unit.seed is None else f"seed{unit.seed}"
        root = self.output_root / "models" / unit.model_family / condition / seed / str(unit.target_year)
        return root / "unit.json", root / "model.pt", self.output_root / "predictions" / unit.model_family / condition / seed / f"{unit.target_year}.parquet"

    def _prediction_only_path(self, unit: RollingUnit) -> Path:
        condition = unit.condition or "default"
        seed = "deterministic" if unit.seed is None else f"seed{unit.seed}"
        return (
            self.output_root / "prediction_only" / unit.model_family / condition
            / seed / f"{unit.target_year}.parquet"
        )

    def _cohort_paths(self, target_year: int) -> tuple[Path, Path]:
        root = self.output_root / "cohorts" / str(int(target_year))
        return root / "cohort.json", root / "truth_snapshot.npz"

    def _clear_partial_unit(self, unit: RollingUnit, record: Mapping[str, Any]) -> None:
        """Remove only this engine's pre-truth partial artifacts before retrying."""
        del record
        output_root = self.output_root.resolve()
        metadata_path, checkpoint_path, scored_path = self._unit_paths(unit)
        paths = (
            metadata_path, checkpoint_path, scored_path,
            self._prediction_only_path(unit),
        )
        for path in paths:
            resolved = path.resolve()
            if resolved == output_root or not resolved.is_relative_to(output_root):
                continue
            if resolved.is_file():
                resolved.unlink()
        if metadata_path.is_file():
            metadata_path.unlink()

    @staticmethod
    def _provider_family(unit: RollingUnit) -> str:
        return (
            "deterministic_baselines"
            if unit.model_family in DETERMINISTIC_BASELINES
            else "fusion" if unit.is_fusion else unit.model_family
        )

    @staticmethod
    def _payload_for_request(request: RollingFitRequest) -> Mapping[str, Any]:
        payload = request.cutoff_payload
        if not isinstance(payload, Mapping):
            raise ArtifactError("Rolling request lacks a provider payload.")
        if request.unit.is_fusion:
            payload = payload.get("fusion")
        if not isinstance(payload, Mapping):
            raise ArtifactError("Rolling request lacks its family provider payload.")
        return payload

    @classmethod
    def _capability_for_request(cls, request: RollingFitRequest) -> Any:
        from Tuning.runners import _family_objects

        payload = cls._payload_for_request(request)
        family = cls._provider_family(request.unit)
        return _family_objects(payload["components"][family], family)[1]

    @classmethod
    def _prediction_matrix_for_request(cls, request: RollingFitRequest, frame: Any) -> Any:
        from .rolling_artifacts import prediction_matrix_from_frame

        return prediction_matrix_from_frame(
            frame, cls._capability_for_request(request),
        )

    @classmethod
    def _truth_gate_for_request(cls, request: RollingFitRequest) -> Any:
        payload = cls._payload_for_request(request)
        family = cls._provider_family(request.unit)
        components = payload.get("components")
        if not isinstance(components, Mapping) or family not in components:
            raise ArtifactError(f"Rolling request lacks {family} scoring component.")
        scoring = components[family].get("scoring")
        gate = scoring.get("truth_gate") if isinstance(scoring, Mapping) else None
        if gate is None or not callable(getattr(gate, "open_after_prediction", None)):
            raise ArtifactError("Rolling provider lacks a post-prediction truth gate.")
        return gate

    @staticmethod
    def _gate_reveal_count(gate: Any) -> int:
        count = getattr(gate, "reveal_count", None)
        if count is None:
            count = getattr(gate, "_reveal_count", None)
        if count is None:
            raise ArtifactError("Rolling provider truth gate lacks an observable reveal count.")
        try:
            return int(count)
        except (TypeError, ValueError) as exc:
            raise ArtifactError("Rolling provider truth gate has an invalid reveal count.") from exc

    @classmethod
    def _request_gates(cls, request: RollingFitRequest) -> tuple[Any, ...]:
        """Return truth gates from exactly the providers needed by this fit."""
        payload = request.cutoff_payload
        if not isinstance(payload, Mapping):
            raise ArtifactError("Rolling request lacks provider payloads.")
        if request.unit.is_fusion:
            required = {
                "fusion", "random_forest",
                *(family for family in request.unit.trainable_components if family != "fusion"),
            }
            if set(payload) != required:
                raise ArtifactError(
                    "Fusion request lacks exactly its required family provider payloads."
                )
            candidates = tuple(payload[name] for name in sorted(required))
        else:
            candidates = (payload,)
        gates: list[Any] = []
        for candidate in candidates:
            if not isinstance(candidate, Mapping):
                raise ArtifactError("Rolling provider family payload is not a mapping.")
            components = candidate.get("components")
            if not isinstance(components, Mapping) or not components:
                raise ArtifactError("Rolling provider payload lacks component contracts.")
            for component in components.values():
                if not isinstance(component, Mapping):
                    raise ArtifactError("Rolling provider component contract is not a mapping.")
                scoring = component.get("scoring")
                gate = scoring.get("truth_gate") if isinstance(scoring, Mapping) else None
                if gate is None or not callable(getattr(gate, "open_after_prediction", None)):
                    raise ArtifactError("Rolling provider component lacks a truth gate.")
                cls._gate_reveal_count(gate)
                gates.append(gate)
        if not gates:
            raise ArtifactError("Rolling provider request exposes no truth gates.")
        return tuple(gates)

    @classmethod
    def _assert_request_gates_closed(cls, request: RollingFitRequest) -> None:
        for gate in cls._request_gates(request):
            if cls._gate_reveal_count(gate) != 0:
                raise ArtifactError(
                    "Target truth was opened before the cohort prediction barrier."
                )

    @classmethod
    def _assert_one_gate_open(
        cls, request: RollingFitRequest, opened_gate: Any,
    ) -> None:
        gates: dict[int, Any] = {}
        for gate in cls._request_gates(request):
            gates[id(gate)] = gate
        opened = [
            gate for gate in gates.values()
            if cls._gate_reveal_count(gate) != 0
        ]
        if len(opened) != 1 or opened[0] is not opened_gate:
            raise ArtifactError("Rolling cohort target truth did not open exactly once.")
        if cls._gate_reveal_count(opened_gate) != 1:
            raise ArtifactError("Rolling cohort target truth did not open exactly once.")

    @staticmethod
    def _prediction_expected(unit: RollingUnit, request: RollingFitRequest) -> dict[str, Any]:
        return {
            "model_family": unit.model_family,
            "condition": unit.condition,
            "seed": unit.seed,
            "target_year": unit.target_year,
            "training_cutoff": unit.training_cutoff,
            "selected_config_name": request.selected_config_name,
        }

    @staticmethod
    def _append_event(record: Mapping[str, Any], event: str) -> dict[str, Any]:
        updated = dict(record)
        events = list(updated.get("event_log", []))
        if event not in events:
            events.append(event)
        updated["event_log"] = events
        return updated

    def _write_cohort_state(
        self, path: Path, *, target_year: int, training_cutoff: int,
        units: Sequence[RollingUnit], statuses: Mapping[str, str],
        status: str, prediction_barrier_complete: bool,
        truth_revealed: bool, scoring_complete: bool, history_advanced: bool,
        truth_open_count: int, truth_snapshot_path: Path | None = None,
        truth_snapshot_sha256: str | None = None,
        causal_history_advanced: bool = False,
        causal_history_source: str | None = None,
    ) -> dict[str, Any]:
        record = build_cohort_record(
            target_year=target_year, training_cutoff=training_cutoff,
            unit_ids=[_unit_id(unit) for unit in units], unit_statuses=statuses,
            status=status, prediction_barrier_complete=prediction_barrier_complete,
            truth_revealed=truth_revealed, scoring_complete=scoring_complete,
            history_advanced=history_advanced, truth_open_count=truth_open_count,
            truth_snapshot_path=(str(truth_snapshot_path) if truth_snapshot_path else None),
            truth_snapshot_sha256=truth_snapshot_sha256,
            causal_history_advanced=causal_history_advanced,
            causal_history_source=causal_history_source,
        )
        return write_cohort_record(path, record)

    def _load_or_initialize_cohort(
        self, units: Sequence[RollingUnit], *, target_year: int,
    ) -> tuple[Path, Path, dict[str, Any]]:
        cohort_path, snapshot_path = self._cohort_paths(target_year)
        identities = [_unit_id(unit) for unit in units]
        if cohort_path.is_file():
            record = read_json_object(cohort_path, label="rolling cohort record")
            from Scientific_Protocol.methodology_artifacts import validate_cohort_record

            record = validate_cohort_record(record)
            if (
                int(record["target_year"]) != int(target_year)
                or int(record["training_cutoff"]) != int(target_year) - 1
                or record["unit_ids"] != identities
            ):
                raise ArtifactError("Existing rolling cohort differs from the requested unit cohort.")
            if record["truth_revealed"] and (
                not record.get("truth_snapshot_path")
                or not record.get("truth_snapshot_sha256")
            ):
                raise ArtifactError("Rolling cohort truth reveal lacks a durable snapshot identity.")
            if record.get("truth_snapshot_path"):
                recorded_snapshot = Path(str(record["truth_snapshot_path"])).resolve()
                if recorded_snapshot != snapshot_path.resolve():
                    raise ArtifactError("Rolling cohort truth snapshot escaped its cohort path.")
            return cohort_path, snapshot_path, record
        if snapshot_path.exists():
            raise ArtifactError("Rolling cohort has a truth snapshot without cohort state.")
        for unit in units:
            metadata_path, _, _ = self._unit_paths(unit)
            if not metadata_path.is_file():
                continue
            raw = read_json_object(metadata_path, label="rolling model-year metadata")
            raw_events = raw.get("event_log", ())
            events = set(raw_events) if isinstance(raw_events, list) else set()
            status = str(raw.get("status"))
            has_prediction_metadata = any(
                key in raw
                for key in (
                    "prediction_artifact_path", "prediction_artifact_sha256",
                    "prediction_artifact_schema", "prediction_artifact_columns",
                )
            )
            if status in {"prediction_committed", "evaluated"} or (
                has_prediction_metadata and events & {
                    "cohort_prediction_barrier", "target_truth_opened", "scoring_complete",
                    "history_advanced",
                }
            ):
                raise ArtifactError(
                    "Rolling cohort state is missing for a unit that passed the prediction barrier; "
                    "refusing to reconstruct or reopen target truth."
                )
        statuses = {identity: "pending" for identity in identities}
        record = self._write_cohort_state(
            cohort_path, target_year=target_year, training_cutoff=int(target_year) - 1,
            units=units, statuses=statuses, status="prediction_phase",
            prediction_barrier_complete=False, truth_revealed=False,
            scoring_complete=False, history_advanced=False, truth_open_count=0,
        )
        return cohort_path, snapshot_path, record

    def _commit_prediction_artifact(
        self, unit: RollingUnit, request: RollingFitRequest,
        result: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Seal and validate the target-year prediction before opening truth.

        Args:
            unit: Model-year unit that owns the prediction path.
            request: Fit inputs and the sealed prediction capability.
            result: Returned prediction or path to an already materialized artifact.

        Returns:
            Durable artifact path, identity, and prediction schema information.

        Raises:
            ArtifactError: If the artifact is missing or fails the unit contract.
            NumericalDivergence: If a flow forecast cannot be represented safely.
        """
        # 1. Validate direct flow forecasts before materializing their artifacts.
        from .rolling_artifacts import (
            build_prediction_only_frame, prediction_matrix_from_frame,
            read_prediction_only_frame, write_prediction_only_frame,
        )
        capability = None
        try:
            capability = self._capability_for_request(request)
            if result.get("prediction") is not None:
                import numpy as np
                from .numerical_divergence import assess_prediction_domain

                prediction = np.asarray(result["prediction"], dtype=np.float64)
                inference = np.asarray(capability.prediction.prediction_eligible, dtype=bool)
                if prediction.shape == inference.shape:
                    rows, columns = np.where(inference)
                    report = assess_prediction_domain(
                        prediction[inference],
                        prediction_keys=np.stack([rows, columns], axis=1),
                    )
                    if not report.valid:
                        raise NumericalDivergence(
                            "Rolling prediction failed numerical-domain validation.",
                            report.to_dict(),
                        )

            # 2. Materialize or verify the unit-owned prediction artifact.
            expected_path = self._prediction_only_path(unit).resolve()
            artifact_value = result.get("prediction_artifact_path", result.get("prediction_only_path"))
            if artifact_value is None and result.get("prediction") is not None:
                frame = build_prediction_only_frame(
                    capability=capability,
                    prediction=result["prediction"],
                    model_family=unit.model_family,
                    condition=unit.condition,
                    seed=unit.seed,
                    training_cutoff=unit.training_cutoff,
                    selected_config_name=request.selected_config_name,
                )
                artifact_path, digest = write_prediction_only_frame(expected_path, frame)
            else:
                if artifact_value is None:
                    raise ArtifactError(
                        "Canonical rolling prediction phase produced no prediction-only artifact."
                    )
                artifact_path = Path(str(artifact_value))
                if artifact_path.resolve() != expected_path:
                    raise ArtifactError(
                        "Canonical rolling prediction artifact escaped its unit-owned path."
                    )
                expected_digest = result.get("prediction_artifact_sha256")
                frame = read_prediction_only_frame(
                    artifact_path,
                    expected_sha256=(str(expected_digest) if expected_digest else None),
                    expected=self._prediction_expected(unit, request),
                )
                digest = str(expected_digest) if expected_digest else sha256_file(artifact_path)
            # 3. Re-read the sealed bytes so all commit metadata is
            # based on bytes actually durable on disk.
            frame = read_prediction_only_frame(
                artifact_path, expected_sha256=digest,
                expected=self._prediction_expected(unit, request),
            )
            prediction_matrix_from_frame(frame, capability)
            return {
                "prediction_artifact_path": str(artifact_path),
                "prediction_artifact_sha256": str(digest),
                "prediction_artifact_schema": str(frame["schema_version"].iloc[0]),
                "prediction_kind": str(frame["prediction_kind"].iloc[0]),
                "prediction_artifact_columns": [str(value) for value in frame.columns],
                "prediction_artifact_row_count": int(len(frame)),
            }
        finally:
            capability = None

    def _run_cohort(
        self, units: Sequence[RollingUnit], *, fit_unit: FitUnit,
        materialize_unit: EvaluateUnit, resume_unit: ResumeUnit | None = None,
    ) -> list[dict[str, Any]]:
        """Run one target-year cohort with an explicit prediction barrier."""
        import numpy as np
        from .rolling_artifacts import read_prediction_only_frame
        from Tuning.runners import score_repository_rolling_prediction

        if not units:
            return []
        target_year = int(units[0].target_year)
        if any(int(unit.target_year) != target_year for unit in units):
            raise ArtifactError("A rolling cohort may contain only one target year.")
        cohort_path, snapshot_path, cohort = self._load_or_initialize_cohort(
            units, target_year=target_year,
        )
        identities = [_unit_id(unit) for unit in units]
        statuses = {str(key): str(value) for key, value in cohort["unit_statuses"].items()}
        records: dict[str, dict[str, Any]] = {}

        if cohort["status"] == "truth_opening":
            if not snapshot_path.is_file():
                raise ArtifactError(
                    "Rolling cohort has an unfinished truth-opening transaction; "
                    "refusing to reopen truth."
                )
            try:
                recovered_digest = sha256_file(snapshot_path)
                _load_scoring_view(snapshot_path, recovered_digest)
            except Exception as exc:
                raise ArtifactError(
                    "Rolling cohort truth-opening transaction lacks a valid durable snapshot."
                ) from exc
            cohort = self._write_cohort_state(
                cohort_path, target_year=target_year,
                training_cutoff=target_year - 1, units=units, statuses=statuses,
                status="truth_revealed", prediction_barrier_complete=True,
                truth_revealed=True, scoring_complete=False,
                history_advanced=False, truth_open_count=1,
                truth_snapshot_path=snapshot_path,
                truth_snapshot_sha256=recovered_digest,
            )
        if cohort["history_advanced"]:
            truth_path = Path(str(cohort["truth_snapshot_path"]))
            scoring_view = _load_scoring_view(
                truth_path, str(cohort["truth_snapshot_sha256"])
            )
            self.observed_history[target_year] = {
                "raw_targets": np.array(scoring_view.raw_targets, copy=True),
                "observed_mask": np.array(scoring_view.observed_mask, copy=True),
                "year": target_year,
            }

        for unit in units:
            identity = _unit_id(unit)
            metadata_path, checkpoint_path, scored_path = self._unit_paths(unit)
            lightweight_request = self._request(unit)
            expected = {
                "model_family": unit.model_family,
                "condition": unit.condition,
                "seed": unit.seed,
                "target_year": unit.target_year,
                "training_cutoff": unit.training_cutoff,
                "selected_config_name": lightweight_request.selected_config_name,
                "configuration": dict(lightweight_request.selected_configuration),
                "parent_condition": lightweight_request.parent_condition,
            }
            existing = None
            if metadata_path.is_file():
                raw_existing = read_json_object(metadata_path, label="rolling model-year metadata")
                from Scientific_Protocol.methodology_artifacts import validate_unit_record

                validated_existing = validate_unit_record(raw_existing, expected=expected)
                raw_status = str(validated_existing["status"])
                if raw_status in {"pending", "training", "failed"} and not cohort["truth_revealed"]:
                    self._clear_partial_unit(unit, validated_existing)
                else:
                    existing = reusable_unit(metadata_path, expected=expected)
            if existing is not None and existing["status"] in {
                "prediction_committed", "evaluated", "numerical_divergence",
            }:
                records[identity] = existing
                statuses[identity] = str(existing["status"])
                continue
            if cohort["truth_revealed"]:
                raise ArtifactError(
                    f"Rolling cohort truth is already open but {identity} has no committed prediction."
                )
            if existing is not None and existing["status"] == "trained":
                if resume_unit is None:
                    raise ArtifactError(
                        f"{identity} is trained but lacks a checkpoint-only prediction resume path."
                    )
                pending = existing
                records[identity] = existing
                statuses[identity] = "trained"
            else:
                pending = build_unit_record(
                    model_family=unit.model_family, condition=unit.condition, seed=unit.seed,
                    target_year=unit.target_year, training_cutoff=unit.training_cutoff,
                    selected_config_name=lightweight_request.selected_config_name,
                    checkpoint_path=str(checkpoint_path), prediction_path=str(scored_path),
                    tensor_dimensions={}, status="training",
                    configuration=lightweight_request.selected_configuration,
                    parent_selected_config_name=(lightweight_request.selected_config_name if unit.is_fusion else None),
                    parent_condition=lightweight_request.parent_condition,
                )
                write_unit_record(metadata_path, pending)
            request: RollingFitRequest | None = None
            try:
                request = self._request_with_provider_payload(unit)
                self._assert_request_gates_closed(request)
                if existing is not None and existing["status"] == "trained":
                    assert resume_unit is not None
                    fit_result = dict(resume_unit(request, records.get(identity, pending)))
                    trained = dict(existing)
                else:
                    fit_result = dict(fit_unit(request))
                    self._assert_request_gates_closed(request)
                    fit_checkpoint = fit_result.get("checkpoint_path")
                    checkpoint_value = "" if fit_checkpoint is None else str(fit_checkpoint)
                    checkpoint_hash = (
                        sha256_file(checkpoint_value)
                        if checkpoint_value and Path(checkpoint_value).is_file()
                        else None
                    )
                    trained = build_unit_record(
                        model_family=unit.model_family, condition=unit.condition, seed=unit.seed,
                        target_year=unit.target_year, training_cutoff=unit.training_cutoff,
                        selected_config_name=request.selected_config_name,
                        checkpoint_path=checkpoint_value, prediction_path=str(scored_path),
                        tensor_dimensions=fit_result.get("tensor_dimensions", {}), status="trained",
                        configuration=request.selected_configuration,
                        checkpoint_schema=fit_result.get("checkpoint_schema"),
                        checkpoint_components=fit_result.get("checkpoint_components"),
                        tensor_dtypes=fit_result.get("tensor_dtypes"),
                        parent_selected_config_name=(request.selected_config_name if unit.is_fusion else None),
                        parent_condition=request.parent_condition,
                        event_log=fit_result.get("event_log"),
                        checkpoint_sha256=checkpoint_hash,
                    )
                    trained.update({
                        key: value for key, value in fit_result.items()
                        if key in {
                            "fresh_fit", "fresh_components", "fit_cutoff_year", "event_log",
                            "random_state", "final_epoch_budget", "estimator_type",
                        }
                    })
                    write_unit_record(metadata_path, trained)
                self._assert_request_gates_closed(request)
                materialized = dict(materialize_unit(request, fit_result))
                self._assert_request_gates_closed(request)
                materialized_checkpoint = materialized.get("checkpoint_path")
                if materialized_checkpoint is not None and trained.get("checkpoint_path") not in {"", "None", None}:
                    if Path(str(materialized_checkpoint)).resolve() != Path(
                        str(trained["checkpoint_path"])
                    ).resolve():
                        raise ArtifactError("Prediction materialization changed the unit checkpoint path.")
                    trained["checkpoint_sha256"] = sha256_file(trained["checkpoint_path"])
                    for key in (
                        "checkpoint_schema", "checkpoint_components", "tensor_dtypes",
                    ):
                        if key in materialized:
                            trained[key] = materialized[key]
                    write_unit_record(metadata_path, trained)
                prediction_metadata = self._commit_prediction_artifact(
                    unit, request, {**fit_result, **materialized},
                )
                self._assert_request_gates_closed(request)
                committed = {
                    **trained, **prediction_metadata, "status": "prediction_committed",
                }
                committed = self._append_event(committed, "prediction_materialized")
                write_unit_record(metadata_path, committed)
                records[identity] = committed
                statuses[identity] = "prediction_committed"
            except (CandidateInfeasible, NumericalDivergence, NumericalDivergenceError) as exc:
                if request is not None:
                    self._assert_request_gates_closed(request)
                divergent = {**pending, "status": "numerical_divergence", "reason": str(exc)}
                diagnostics = getattr(exc, "diagnostics", None)
                if diagnostics is None and isinstance(exc, NumericalDivergenceError):
                    diagnostics = exc.report.to_dict()
                if diagnostics:
                    divergent["numerical_diagnostics"] = dict(diagnostics)
                write_unit_record(metadata_path, divergent)
                records[identity] = divergent
                statuses[identity] = "numerical_divergence"
            except Exception as exc:
                write_unit_record(metadata_path, {**pending, "status": "failed", "reason": str(exc)})
                statuses[identity] = "failed"
                cohort = self._write_cohort_state(
                    cohort_path, target_year=target_year,
                    training_cutoff=target_year - 1, units=units, statuses=statuses,
                    status="failed",
                    prediction_barrier_complete=False,
                    truth_revealed=False, scoring_complete=False,
                    history_advanced=False, truth_open_count=0,
                )
                raise
            finally:
                request = None
                fit_result = None
                materialized = None
            cohort = self._write_cohort_state(
                cohort_path, target_year=target_year,
                training_cutoff=target_year - 1, units=units, statuses=statuses,
                status="prediction_phase", prediction_barrier_complete=False,
                truth_revealed=False, scoring_complete=False,
                history_advanced=False, truth_open_count=0,
            )

        terminal = {"prediction_committed", "evaluated", "numerical_divergence"}
        if any(statuses.get(identity) not in terminal for identity in identities):
            raise ArtifactError("Rolling cohort prediction barrier has incomplete units.")
        for identity, record in list(records.items()):
            if record["status"] in {"prediction_committed", "evaluated"}:
                updated = self._append_event(record, "cohort_prediction_barrier")
                write_unit_record(self._unit_paths(next(unit for unit in units if _unit_id(unit) == identity))[0], updated)
                records[identity] = updated
        if not cohort["prediction_barrier_complete"]:
            cohort = self._write_cohort_state(
                cohort_path, target_year=target_year,
                training_cutoff=target_year - 1, units=units, statuses=statuses,
                status="prediction_barrier_complete",
                prediction_barrier_complete=True, truth_revealed=False,
                scoring_complete=False, history_advanced=False, truth_open_count=0,
            )

        if cohort["truth_revealed"]:
            scoring_view = _load_scoring_view(
                Path(str(cohort["truth_snapshot_path"])),
                str(cohort["truth_snapshot_sha256"]),
            )
        else:
            first_prediction = next(
                (unit for unit in units if statuses[_unit_id(unit)] in {"prediction_committed", "evaluated"}),
                None,
            )
            if first_prediction is None:
                if all(statuses[_unit_id(unit)] == "numerical_divergence" for unit in units):
                    # There is no finite prediction from which to authorize a
                    # scoring truth reveal. Advance only causal history for
                    # later years, and record that exception separately from
                    # post-scoring history advancement.
                    if self.provider is None:
                        raise ArtifactError(
                            "Rolling provider cannot supply causal history after an all-divergent cohort."
                        )
                    self.observed_history.update(
                        self.provider.initial_observed_history(target_year)
                    )
                    self._write_cohort_state(
                        cohort_path, target_year=target_year,
                        training_cutoff=target_year - 1, units=units, statuses=statuses,
                        status="failed", prediction_barrier_complete=True,
                        truth_revealed=False, scoring_complete=False,
                        history_advanced=False, truth_open_count=0,
                        causal_history_advanced=True,
                        causal_history_source="provider.initial_observed_history",
                    )
                    return [records[_unit_id(unit)] for unit in units]
                raise ArtifactError(
                    "Rolling cohort has no committed finite prediction with which to "
                    "authorize target-truth opening."
                )
            first_identity = _unit_id(first_prediction)
            if statuses[first_identity] in {"prediction_committed", "evaluated"}:
                barrier_request: RollingFitRequest | None = None
                gate: Any = None
                prediction_frame = None
                materialized_prediction = None
                try:
                    barrier_request = self._request_with_provider_payload(first_prediction)
                    self._assert_request_gates_closed(barrier_request)
                    prediction_frame = read_prediction_only_frame(
                        self._prediction_only_path(first_prediction),
                        expected_sha256=str(
                            records[first_identity]["prediction_artifact_sha256"]
                        ),
                        expected=self._prediction_expected(first_prediction, barrier_request),
                    )
                    materialized_prediction = self._prediction_matrix_for_request(
                        barrier_request, prediction_frame,
                    )
                    self._assert_request_gates_closed(barrier_request)
                    cohort = self._write_cohort_state(
                        cohort_path, target_year=target_year,
                        training_cutoff=target_year - 1, units=units, statuses=statuses,
                        status="truth_opening", prediction_barrier_complete=True,
                        truth_revealed=False, scoring_complete=False,
                        history_advanced=False, truth_open_count=1,
                        truth_snapshot_path=snapshot_path,
                    )
                    gate = self._truth_gate_for_request(barrier_request)
                    if gate is None:
                        raise ArtifactError("Rolling provider did not expose a target-truth gate.")
                    if self._gate_reveal_count(gate) != 0:
                        raise ArtifactError("Rolling cohort truth gate was already open at its barrier.")
                    scoring_view = gate.open_after_prediction(materialized_prediction)
                    if self._gate_reveal_count(gate) != 1:
                        raise ArtifactError("Rolling cohort target truth did not open exactly once.")
                    self._assert_one_gate_open(barrier_request, gate)
                    snapshot_digest = _snapshot_scoring_view(snapshot_path, scoring_view)
                except Exception:
                    after = self._gate_reveal_count(gate) if gate is not None else 0
                    if after == 0 and not snapshot_path.exists():
                        cohort = self._write_cohort_state(
                            cohort_path, target_year=target_year,
                            training_cutoff=target_year - 1, units=units, statuses=statuses,
                            status="prediction_barrier_complete", prediction_barrier_complete=True,
                            truth_revealed=False, scoring_complete=False,
                            history_advanced=False, truth_open_count=0,
                        )
                    raise
                finally:
                    barrier_request = None
                    gate = None
                    prediction_frame = None
                    materialized_prediction = None
            else:
                raise ArtifactError(
                    "Rolling cohort has no committed finite prediction with which to "
                    "authorize target-truth opening."
                )
            cohort = self._write_cohort_state(
                cohort_path, target_year=target_year,
                training_cutoff=target_year - 1, units=units, statuses=statuses,
                status="truth_revealed", prediction_barrier_complete=True,
                truth_revealed=True, scoring_complete=False,
                history_advanced=False, truth_open_count=1,
                truth_snapshot_path=snapshot_path,
                truth_snapshot_sha256=snapshot_digest,
            )

        if int(scoring_view.validation_year) != target_year:
            raise ArtifactError("Rolling scoring view target year differs from its cohort.")
        if not cohort["scoring_complete"]:
            try:
                for unit in units:
                    identity = _unit_id(unit)
                    if statuses[identity] != "prediction_committed":
                        continue
                    scoring = score_repository_rolling_prediction(
                        prediction_only_path=self._prediction_only_path(unit),
                        prediction_path=self._unit_paths(unit)[2],
                        scoring_view=scoring_view,
                        expected={
                            "model_family": unit.model_family,
                            "condition": unit.condition,
                            "seed": unit.seed,
                            "target_year": unit.target_year,
                            "training_cutoff": unit.training_cutoff,
                            "selected_config_name": records[identity]["selected_config_name"],
                        },
                        prediction_artifact_sha256=str(
                            records[identity]["prediction_artifact_sha256"]
                        ),
                        event_log=list(records[identity].get("event_log", [])),
                    )
                    complete = {
                        **records[identity], **scoring, "status": "evaluated",
                    }
                    complete = self._append_event(complete, "scoring_complete")
                    write_unit_record(self._unit_paths(unit)[0], complete)
                    records[identity] = complete
                    statuses[identity] = "evaluated"
                    cohort = self._write_cohort_state(
                        cohort_path, target_year=target_year,
                        training_cutoff=target_year - 1, units=units, statuses=statuses,
                        status="truth_revealed", prediction_barrier_complete=True,
                        truth_revealed=True, scoring_complete=False,
                        history_advanced=False, truth_open_count=1,
                        truth_snapshot_path=Path(str(cohort["truth_snapshot_path"])),
                        truth_snapshot_sha256=str(cohort["truth_snapshot_sha256"]),
                    )
            except Exception:
                self._write_cohort_state(
                    cohort_path, target_year=target_year,
                    training_cutoff=target_year - 1, units=units, statuses=statuses,
                    status="failed", prediction_barrier_complete=True,
                    truth_revealed=True, scoring_complete=False,
                    history_advanced=False, truth_open_count=1,
                    truth_snapshot_path=Path(str(cohort["truth_snapshot_path"])),
                    truth_snapshot_sha256=str(cohort["truth_snapshot_sha256"]),
                )
                raise
            if any(statuses[identity] not in {"evaluated", "numerical_divergence"} for identity in identities):
                raise ArtifactError("Rolling cohort scoring did not cover every prediction.")
            cohort = self._write_cohort_state(
                cohort_path, target_year=target_year,
                training_cutoff=target_year - 1, units=units, statuses=statuses,
                status="scoring_complete", prediction_barrier_complete=True,
                truth_revealed=True, scoring_complete=True,
                history_advanced=False, truth_open_count=1,
                truth_snapshot_path=Path(str(cohort["truth_snapshot_path"])),
                truth_snapshot_sha256=str(cohort["truth_snapshot_sha256"]),
            )

        if not cohort["history_advanced"]:
            self.observed_history[target_year] = {
                "raw_targets": np.array(scoring_view.raw_targets, copy=True),
                "observed_mask": np.array(scoring_view.observed_mask, copy=True),
                "year": target_year,
            }
            for identity, record in list(records.items()):
                if record["status"] in {"evaluated", "numerical_divergence"}:
                    updated = self._append_event(record, "history_advanced")
                    unit = next(unit for unit in units if _unit_id(unit) == identity)
                    write_unit_record(self._unit_paths(unit)[0], updated)
                    records[identity] = updated
            cohort = self._write_cohort_state(
                cohort_path, target_year=target_year,
                training_cutoff=target_year - 1, units=units, statuses=statuses,
                status="history_advanced", prediction_barrier_complete=True,
                truth_revealed=True, scoring_complete=True,
                history_advanced=True, truth_open_count=1,
                truth_snapshot_path=Path(str(cohort["truth_snapshot_path"])),
                truth_snapshot_sha256=str(cohort["truth_snapshot_sha256"]),
            )
        return [records[_unit_id(unit)] for unit in units]

    def _configuration_for_unit(
        self, unit: RollingUnit,
    ) -> tuple[dict[str, Any], str, str | None]:
        config_key = unit.model_family
        parent_condition = None
        if unit.is_fusion:
            condition = str(unit.condition or "")
            if condition.startswith("rolling"):
                parent_condition = "rolling"
            elif condition.startswith("rf_distill"):
                parent_condition = "rf_distill"
            else:
                raise ArtifactError(f"Unknown Fusion condition {condition!r}.")
            if "_knockout_" in condition:
                knockout = condition.split("_knockout_", 1)[1]
                if knockout not in KNOCKOUTS:
                    raise ArtifactError("Unknown Fusion representation knockout.")
            config_key = f"fusion:{parent_condition}"
        if config_key not in self.selected_configurations:
            # Accept documented short condition keys, but never fall back to
            # one generic Fusion configuration for both parent conditions.
            aliases = (
                parent_condition,
                f"fusion_{parent_condition}" if parent_condition else None,
            )
            short_key = next(
                (candidate for candidate in aliases if candidate in self.selected_configurations),
                None,
            )
            if short_key is not None:
                config_key = short_key
            elif unit.model_family == "gm_large":
                # GM-Large is a locked canonical comparison, not an HPO
                # family.  Its model constant is the selected configuration.
                self.selected_configurations.setdefault(
                    "gm_large",
                    {
                        "selected_configuration_name": "gm_large_canonical",
                        "selected_parameters": {
                            "canonical_model": "CABALLERO_REINA_GM_AVAILABLE_LARGE",
                            "feature_lag": 1,
                        },
                    },
                )
                config_key = "gm_large"
            elif unit.model_family not in DETERMINISTIC_BASELINES:
                raise ArtifactError(f"No condition-specific selected configuration for {config_key}.")
        selected_record = self.selected_configurations.get(config_key, {})
        if not isinstance(selected_record, Mapping):
            raise ArtifactError(f"Selected configuration {config_key} is not a mapping.")
        selected_name = str(
            selected_record.get(
                "selected_configuration_name",
                f"fusion_{parent_condition}" if parent_condition else config_key,
            )
        )
        selected_parameters = selected_record.get(
            "selected_parameters", selected_record.get("parameters", selected_record)
        )
        if not isinstance(selected_parameters, Mapping):
            raise ArtifactError(f"Selected configuration {config_key} lacks parameters.")
        selected_parameters = dict(selected_parameters)
        budget = selected_record.get("final_epoch_budget")
        if budget is not None:
            selected_parameters["final_epoch_budget"] = int(budget)
        return selected_parameters, selected_name, parent_condition

    def _request(self, unit: RollingUnit) -> RollingFitRequest:
        history = {
            year: value for year, value in self.observed_history.items()
            if year <= unit.training_cutoff
        }
        if unit.training_cutoff not in history:
            raise ArtifactError(f"No observed history exists through rolling cutoff {unit.training_cutoff}.")
        selected_parameters, selected_name, parent_condition = self._configuration_for_unit(unit)
        request = RollingFitRequest(
            unit=unit,
            training_years=tuple(sorted(history)),
            observed_history=history,
            selected_configuration=selected_parameters,
            selected_config_name=selected_name,
            parent_condition=parent_condition,
            trainable_components=unit.trainable_components,
        )
        request.validate()
        return request

    def _request_with_provider_payload(self, unit: RollingUnit) -> RollingFitRequest:
        """Bind only active tower and shared Fusion source payloads to a request."""
        request = self._request(unit)
        if self.provider is None:
            return request
        if unit.is_fusion:
            cutoff_payload: Mapping[str, Any] = {
                family: validate_provider_payload(
                    self.provider, family=family,
                    train_cutoff_year=unit.training_cutoff,
                    validation_year=unit.target_year, phase="rolling",
                )
                for family in (
                    "fusion",
                    *(name for name in unit.trainable_components if name != "fusion"),
                    "random_forest",
                )
            }
        else:
            cutoff_payload = validate_provider_payload(
                self.provider,
                family=self._provider_family(unit),
                train_cutoff_year=unit.training_cutoff,
                validation_year=unit.target_year,
                phase="rolling",
            )
        return RollingFitRequest(
            **{**request.__dict__, "cutoff_payload": cutoff_payload}
        )

    def _run_units(
        self,
        units: Iterable[RollingUnit],
        *,
        fit_unit: FitUnit,
        evaluate_unit: EvaluateUnit,
    ) -> list[dict[str, Any]]:
        """Run each target unit using payloads for its active Tower set."""
        results: list[dict[str, Any]] = []
        for unit in units:
            request = self._request(unit)
            if self.provider is not None:
                provider_family = "deterministic_baselines" if unit.model_family in DETERMINISTIC_BASELINES else unit.model_family
                if unit.is_fusion:
                    family_payloads = {}
                    for family in (
                        "fusion",
                        *(name for name in unit.trainable_components if name != "fusion"),
                        "random_forest",
                    ):
                        family_payloads[family] = validate_provider_payload(
                            self.provider, family=family,
                            train_cutoff_year=unit.training_cutoff,
                            validation_year=unit.target_year, phase="rolling",
                        )
                    cutoff_payload = family_payloads
                else:
                    cutoff_payload = validate_provider_payload(
                        self.provider, family=provider_family,
                        train_cutoff_year=unit.training_cutoff,
                        validation_year=unit.target_year, phase="rolling",
                    )
                request = RollingFitRequest(
                    **{**request.__dict__, "cutoff_payload": cutoff_payload}
                )
            metadata_path, checkpoint_path, prediction_path = self._unit_paths(unit)
            expected = {
                "model_family": unit.model_family,
                "condition": unit.condition,
                "seed": unit.seed,
                "target_year": unit.target_year,
                "training_cutoff": unit.training_cutoff,
                "selected_config_name": request.selected_config_name,
                "configuration": dict(request.selected_configuration),
                "parent_condition": request.parent_condition,
            }
            existing = reusable_unit(metadata_path, expected=expected)
            if existing is not None and existing["status"] in {"evaluated", "numerical_divergence"}:
                results.append(existing)
                continue
            if existing is not None and existing["status"] == "trained":
                fit_result = dict(existing)
            else:
                pending = build_unit_record(
                    model_family=unit.model_family, condition=unit.condition, seed=unit.seed,
                    target_year=unit.target_year, training_cutoff=unit.training_cutoff,
                    selected_config_name=request.selected_config_name,
                    checkpoint_path=str(checkpoint_path), prediction_path=str(prediction_path),
                    tensor_dimensions={}, status="training",
                    configuration=request.selected_configuration,
                    parent_selected_config_name=request.selected_config_name if unit.is_fusion else None,
                    parent_condition=request.parent_condition,
                    test_fixture=True,
                )
                write_unit_record(metadata_path, pending)
                try:
                    fit_result = dict(fit_unit(request))
                except CandidateInfeasible as exc:
                    divergent = {**pending, "status": "numerical_divergence", "reason": str(exc)}
                    write_unit_record(metadata_path, divergent)
                    results.append(divergent)
                    continue
                except NumericalDivergence as exc:
                    divergent = {**pending, "status": "numerical_divergence", "reason": str(exc)}
                    write_unit_record(metadata_path, divergent)
                    results.append(divergent)
                    continue
                except Exception:
                    write_unit_record(metadata_path, {**pending, "status": "failed"})
                    raise
            if existing is not None and existing["status"] == "trained":
                trained = existing
                fit_result = {**fit_result, "checkpoint_path": existing["checkpoint_path"]}
            else:
                fit_checkpoint = fit_result.get("checkpoint_path")
                checkpoint_value = "" if fit_checkpoint is None else str(fit_checkpoint)
                checkpoint_hash = (
                    sha256_file(checkpoint_value)
                    if checkpoint_value and Path(checkpoint_value).is_file()
                    else None
                )
                trained = build_unit_record(
                    model_family=unit.model_family, condition=unit.condition, seed=unit.seed,
                    target_year=unit.target_year, training_cutoff=unit.training_cutoff,
                    selected_config_name=request.selected_config_name,
                    checkpoint_path=checkpoint_value,
                    prediction_path=str(prediction_path),
                    tensor_dimensions=fit_result.get("tensor_dimensions", {}), status="trained",
                    configuration=request.selected_configuration,
                    checkpoint_schema=fit_result.get("checkpoint_schema"),
                    checkpoint_components=fit_result.get("checkpoint_components"),
                    tensor_dtypes=fit_result.get("tensor_dtypes"),
                    parent_selected_config_name=request.selected_config_name if unit.is_fusion else None,
                    parent_condition=request.parent_condition,
                    event_log=fit_result.get("event_log"),
                    checkpoint_sha256=checkpoint_hash,
                    test_fixture=True,
                )
                trained.update({
                    key: value for key, value in fit_result.items()
                    if key in {
                        "fresh_fit", "fresh_components", "fit_cutoff_year", "event_log",
                        "random_state", "final_epoch_budget", "estimator_type",
                    }
                })
                write_unit_record(metadata_path, trained)
            try:
                evaluated = dict(evaluate_unit(request, fit_result))
            except NumericalDivergence as exc:
                divergent = {**trained, "status": "numerical_divergence", "reason": str(exc)}
                write_unit_record(metadata_path, divergent)
                results.append(divergent)
                continue
            except Exception:
                write_unit_record(metadata_path, {**trained, "status": "failed"})
                raise
            evaluated_path = evaluated.get("prediction_path")
            if evaluated_path is None or not Path(evaluated_path).is_file():
                write_unit_record(metadata_path, {**trained, "status": "failed"})
                raise ArtifactError("Evaluation did not produce a readable prediction ledger.")
            complete = {
                **trained, "status": "evaluated", "prediction_path": str(evaluated_path),
                "test_fixture": True,
            }
            write_unit_record(metadata_path, complete)
            results.append(complete)
        return results

    def _reveal_after_target(self, target_year: int) -> None:
        """Open direct observations only after every target-year unit finished."""
        if self.provider is None:
            return
        reveal = getattr(self.provider, "reveal_target", None)
        if not callable(reveal):
            raise ArtifactError("Rolling provider lacks post-prediction target reveal API.")
        self.observed_history[int(target_year)] = reveal(int(target_year))

    def run(
        self,
        units: Iterable[RollingUnit],
        *,
        fit_unit: FitUnit,
        evaluate_unit: EvaluateUnit,
        resume_unit: ResumeUnit | None = None,
    ) -> list[dict[str, Any]]:
        planned = tuple(units)
        if not planned:
            return []
        if self.provider is None:
            # Callback-only fixture callers have no provider truth boundary.
            # Preserve their small legacy contract; repository execution below
            # always takes the cohort path.
            return self._run_units(
                planned, fit_unit=fit_unit, evaluate_unit=evaluate_unit,
            )
        if self.provider is not None:
            first_cutoff = min(unit.training_cutoff for unit in planned)
            self.observed_history = {
                year: value for year, value in self.observed_history.items()
                if int(year) <= int(first_cutoff)
            }
        results: list[dict[str, Any]] = []
        for target_year in sorted({unit.target_year for unit in planned}):
            group = tuple(unit for unit in planned if unit.target_year == target_year)
            group_results = self._run_cohort(
                group, fit_unit=fit_unit, materialize_unit=evaluate_unit,
                resume_unit=resume_unit,
            )
            results.extend(group_results)
            if (
                group_results
                and all(item.get("status") == "numerical_divergence" for item in group_results)
            ):
                # _run_cohort records and advances this causal-only exception;
                # no scoring truth gate is opened for an all-divergent cohort.
                continue
        return results

    def run_repository(
        self, units: Iterable[RollingUnit], *, device: str = "cpu",
    ) -> list[dict[str, Any]]:
        """Execute the closed repository dispatcher; no caller callback is accepted."""
        from Tuning.runners import run_repository_rolling

        def fit(request: RollingFitRequest) -> Mapping[str, Any]:
            if request.cutoff_payload is None:
                raise ArtifactError("Repository rolling requires a cutoff provider payload.")
            family = (
                "deterministic_baselines"
                if request.unit.model_family in DETERMINISTIC_BASELINES
                else "fusion" if request.unit.is_fusion else request.unit.model_family
            )
            _, checkpoint_path, prediction_path = self._unit_paths(request.unit)
            return run_repository_rolling(
                family=family,
                provider_payload=(
                    request.cutoff_payload.get("fusion", request.cutoff_payload)
                    if family == "fusion" and isinstance(request.cutoff_payload, Mapping)
                    else request.cutoff_payload
                ),
                provider_payloads=(request.cutoff_payload if family == "fusion" else None),
                parameters=request.selected_configuration,
                condition=request.unit.condition,
                seed=request.unit.seed,
                train_cutoff_year=request.unit.training_cutoff,
                validation_year=request.unit.target_year,
                checkpoint_path=checkpoint_path,
                prediction_path=prediction_path,
                prediction_only_path=self._prediction_only_path(request.unit),
                device=device,
                selection_registry=self.selection_registry,
                selected_config_name=request.selected_config_name,
            )

        def materialize(_request: RollingFitRequest, result: Mapping[str, Any]) -> Mapping[str, Any]:
            # Repository dispatch writes only the prediction artifact.  Scoring
            # is performed by the cohort engine after its shared truth barrier.
            return result

        def resume(
            request: RollingFitRequest, record: Mapping[str, Any],
        ) -> Mapping[str, Any]:
            from Tuning.runners import resume_repository_rolling_prediction

            family = (
                "deterministic_baselines"
                if request.unit.model_family in DETERMINISTIC_BASELINES
                else "fusion" if request.unit.is_fusion else request.unit.model_family
            )
            _, checkpoint_path, prediction_path = self._unit_paths(request.unit)
            return resume_repository_rolling_prediction(
                record=record,
                family=family,
                provider_payload=(
                    request.cutoff_payload.get("fusion", request.cutoff_payload)
                    if family == "fusion" and isinstance(request.cutoff_payload, Mapping)
                    else request.cutoff_payload
                ),
                provider_payloads=(request.cutoff_payload if family == "fusion" else None),
                parameters=request.selected_configuration,
                condition=request.unit.condition,
                seed=request.unit.seed,
                train_cutoff_year=request.unit.training_cutoff,
                validation_year=request.unit.target_year,
                checkpoint_path=Path(str(record.get("checkpoint_path", checkpoint_path))),
                prediction_path=prediction_path,
                prediction_only_path=self._prediction_only_path(request.unit),
                device=device,
                selection_registry=self.selection_registry,
                selected_config_name=request.selected_config_name,
            )

        return self.run(
            units, fit_unit=fit, evaluate_unit=materialize, resume_unit=resume,
        )
