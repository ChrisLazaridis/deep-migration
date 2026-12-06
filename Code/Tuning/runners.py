"""Repository-owned HPO and rolling runner registry.

These runners are intentionally strict.  Test callbacks may still be injected
through Python APIs, but production CLI commands never import user callables.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

from Scientific_Protocol.artifacts import canonical_json_bytes
from Scientific_Protocol.artifacts import ArtifactError
from Scientific_Protocol.methodology_artifacts import CandidateInfeasible
from Comparison.contracts import KNOCKOUT_TOWERS
from Tuning.families import HPO_FAMILIES
from Evaluation.rolling_artifacts import (
    PREDICTION_ONLY_SCHEMA,
    build_prediction_only_frame,
    read_prediction_only_frame,
    write_prediction_only_frame,
)


class SharedTowerInitializationInfeasible(CandidateInfeasible):
    """Candidate-local failure before either paired Fusion condition exists."""


class FusionHPOPreparationCache:
    """One shared-Fusion-HPO invocation's non-persistent preparation cache."""

    def __init__(self, *, scope: str) -> None:
        if not str(scope).strip():
            raise ArtifactError("Fusion HPO preparation cache requires a scope.")
        self.scope = str(scope)
        self._tower_initializations: dict[tuple[Any, ...], Any] = {}
        self._rf_teachers: dict[tuple[Any, ...], Any] = {}

    def get_tower_initialization(
        self,
        key: tuple[Any, ...],
        *,
        fold_id: str,
        train_cutoff_year: int,
        seed: int,
        selected_configurations: Mapping[str, Mapping[str, Any]],
        epoch_budgets: Mapping[str, int | None],
    ) -> Any | None:
        initialization = self._tower_initializations.get(key)
        if initialization is None:
            return None
        initialization.validate(
            expected_fold_id=fold_id,
            expected_cutoff_year=train_cutoff_year,
            expected_seed=seed,
            expected_configurations=selected_configurations,
            expected_epoch_budgets=epoch_budgets,
        )
        return initialization.copy()

    def put_tower_initialization(self, key: tuple[Any, ...], initialization: Any) -> None:
        self._tower_initializations[key] = initialization.copy()

    def get_rf_teacher(
        self,
        key: tuple[Any, ...], *, selected_configuration: Mapping[str, Any],
    ) -> Any | None:
        teacher = self._rf_teachers.get(key)
        if teacher is None:
            return None
        from Training.rf_teacher import validate_causal_rf_teacher

        validated = validate_causal_rf_teacher(
            teacher,
            selected_configuration=selected_configuration,
            random_state=42,
        )
        return validated.copy()

    def put_rf_teacher(
        self,
        key: tuple[Any, ...], *, frame: Any, selected_configuration: Mapping[str, Any],
    ) -> None:
        from Training.rf_teacher import validate_causal_rf_teacher

        self._rf_teachers[key] = validate_causal_rf_teacher(
            frame,
            selected_configuration=selected_configuration,
            random_state=42,
        )


def _selected_tower_contract(
    registry: Mapping[str, Any],
) -> tuple[dict[str, Mapping[str, Any]], dict[str, int | None]]:
    selections = registry.get("selections", registry)
    if not isinstance(selections, Mapping):
        raise ArtifactError("Fusion HPO selection registry lacks Tower selections.")
    configurations: dict[str, Mapping[str, Any]] = {}
    budgets: dict[str, int | None] = {}
    for family in ("tower_a", "tower_b", "tower_c"):
        selected = selections.get(family)
        if not isinstance(selected, Mapping):
            raise ArtifactError(f"Canonical selection registry lacks {family}.")
        if selected.get("completion_status", "selected") not in {"selected", "completed"}:
            raise ArtifactError(f"Canonical selection registry entry {family} is incomplete.")
        parameters = selected.get("selected_parameters", selected.get("parameters"))
        budget_value = selected.get("final_epoch_budget")
        if not isinstance(parameters, Mapping):
            raise ArtifactError(f"Selected {family} record lacks parameters.")
        if budget_value is None:
            raise ArtifactError(f"Selected {family} final epoch budget is missing.")
        budget = int(budget_value)
        if budget < 1 or budget != budget_value:
            raise ArtifactError(f"Selected {family} final epoch budget is invalid.")
        configurations[family] = dict(parameters)
        budgets[family] = budget
    return configurations, budgets


def _selected_rf_configuration(registry: Mapping[str, Any]) -> dict[str, Any]:
    selections = registry.get("selections", registry)
    selected = selections.get("random_forest") if isinstance(selections, Mapping) else None
    if not isinstance(selected, Mapping):
        raise ArtifactError("Canonical selection registry lacks random_forest.")
    if selected.get("completion_status", "selected") not in {"selected", "completed"}:
        raise ArtifactError("Canonical selection registry entry random_forest is incomplete.")
    parameters = selected.get("selected_parameters", selected.get("parameters"))
    if not isinstance(parameters, Mapping):
        raise ArtifactError("Selected random_forest record lacks parameters.")
    return dict(parameters)


def _tower_cache_key(
    *,
    phase: str,
    fold_id: str,
    train_cutoff_year: int,
    validation_year: int,
    seed: int,
    device: str,
    registry_run_id: str,
    payload_identity: tuple[int, ...],
    selected_configurations: Mapping[str, Mapping[str, Any]],
    epoch_budgets: Mapping[str, int | None],
) -> tuple[Any, ...]:
    return (
        "tower_initialization", str(phase), str(fold_id), int(train_cutoff_year),
        int(validation_year), int(seed), str(device), str(registry_run_id),
        tuple(int(value) for value in payload_identity),
        tuple(
            (
                family,
                canonical_json_bytes(dict(selected_configurations[family])),
                epoch_budgets[family],
            )
            for family in ("tower_a", "tower_b", "tower_c")
        ),
    )


def _rf_teacher_cache_key(
    *,
    phase: str,
    fold_id: str,
    train_cutoff_year: int,
    validation_year: int,
    device: str,
    registry_run_id: str,
    payload_identity: int,
    selected_configuration: Mapping[str, Any],
) -> tuple[Any, ...]:
    return (
        "rf_teacher", str(phase), str(fold_id), int(train_cutoff_year),
        int(validation_year), str(device), str(registry_run_id), int(payload_identity), 42,
        canonical_json_bytes(dict(selected_configuration)),
    )


def _adapter_for(family: str, features: Any, *, device: str) -> Any:
    """Construct concrete adapters without entering legacy orchestration."""
    from Tuning.adapters import (
        MinakawaAdapter, RandomForestAdapter, TowerAAdapter, TowerBAdapter,
        TowerCAdapter,
    )

    if family == "tower_a":
        return TowerAAdapter(features, device=device)
    if family == "tower_b":
        return TowerBAdapter(features, device=device)
    if family == "tower_c":
        return TowerCAdapter(features, device=device)
    if family.startswith("minakawa_"):
        return MinakawaAdapter(
            features, variant=family.removeprefix("minakawa_"), device=device,
        )
    if family == "random_forest":
        return RandomForestAdapter(features, device="cpu")
    raise ArtifactError(f"No concrete adapter is registered for {family}.")


class _FixedTrajectoryAdapter:
    """Expose an already-trained Fusion condition to common trajectory scoring."""

    from Scientific_Protocol.constants import MODEL_INTERFACE_VERSION as interface_version

    def __init__(self, trajectories: Mapping[int, Any]) -> None:
        self.trajectories = dict(trajectories)

    def fit_trajectory(self, _fold: Any, *, config: Mapping[str, Any], model_seed: int,
                       checkpoint_epochs: Any) -> Mapping[int, Any]:
        del config, model_seed
        if set(map(int, checkpoint_epochs)) != set(self.trajectories):
            raise ArtifactError("Fixed Fusion trajectory checkpoint inventory mismatch.")
        return self.trajectories


def _component(payload: Mapping[str, Any], family: str) -> Mapping[str, Any]:
    components = payload.get("components")
    if not isinstance(components, Mapping) or family not in components:
        raise ArtifactError(f"Provider payload lacks executable {family} components.")
    value = components[family]
    if not isinstance(value, Mapping):
        raise ArtifactError(f"Provider component for {family} is not a mapping.")
    return value


_COMMON_COMPONENT_FIELDS = frozenset({
    "fold_id", "training", "prediction", "scoring", "feature_identity",
    "private_state_applied",
})
_FAMILY_COMPONENT_FIELDS = {
    "tower_a": frozenset({"snapshots"}),
    "tower_b": frozenset({"x_econ", "x_conf", "x_soc"}),
    "tower_c": frozenset({"static", "dynamic"}),
    "random_forest": frozenset({
        "train_x", "train_y", "train_years", "validation_x", "validation_pairs",
    }),
    "surge_logistic": frozenset({
        "train_x", "train_y", "train_years", "validation_x", "validation_pairs",
    }),
    "minakawa_ggae_gravity": frozenset({"variant", "node_features", "edge_features"}),
    "minakawa_mlp_paper": frozenset({"variant", "node_features", "edge_features"}),
    "minakawa_mlp_rich": frozenset({"variant", "node_features", "edge_features"}),
    "fusion": frozenset({
        "snapshots", "x_econ", "x_conf", "x_soc", "static", "dynamic",
    }),
    "gm_large": frozenset({"training_panel", "prediction_panel"}),
    "deterministic_baselines": frozenset({"state_history"}),
}


def _validate_component_schema(component: Mapping[str, Any], family: str) -> frozenset[str]:
    required = _COMMON_COMPONENT_FIELDS | _FAMILY_COMPONENT_FIELDS.get(family, frozenset())
    missing = sorted(name for name in required if name not in component or component[name] is None)
    if missing:
        raise ArtifactError(f"{family} provider component lacks required fields: {missing}.")
    for name in required:
        value = component[name]
        size = getattr(value, "size", None)
        if size is not None and not callable(size) and int(size) == 0:
            raise ArtifactError(f"{family} provider component has an empty required field: {name}.")
        if isinstance(value, (list, tuple, set, frozenset, str, bytes)) and not value:
            raise ArtifactError(f"{family} provider component has an empty required field: {name}.")
    if not isinstance(component["training"], Mapping):
        raise ArtifactError(f"{family} provider training section is not a mapping.")
    if not isinstance(component["prediction"], Mapping):
        raise ArtifactError(f"{family} provider prediction section is not a mapping.")
    if not isinstance(component["scoring"], Mapping):
        raise ArtifactError(f"{family} provider scoring section is not a mapping.")
    if not isinstance(component["feature_identity"], Mapping):
        raise ArtifactError(f"{family} provider feature identity is not a mapping.")
    return required


def rolling_payload_schema(family: str) -> dict[str, list[str]]:
    """Return the explicit component fields consumed by the rolling runner."""
    name = str(family)
    if name not in _FAMILY_COMPONENT_FIELDS:
        raise ArtifactError(f"No rolling payload schema is registered for {name}.")
    common = sorted(_COMMON_COMPONENT_FIELDS)
    family_specific = sorted(_FAMILY_COMPONENT_FIELDS[name])
    return {
        "common": common,
        "family_specific": family_specific,
        "required_component_fields": sorted((*common, *family_specific)),
    }


class _PayloadScorer:
    """Orchestration-side scorer backed by sealed provider data."""

    def __init__(self, value: Mapping[str, Any]) -> None:
        self._value = value
        self._opened_view = None

    @property
    def reveal_count(self) -> int:
        gate = self._value.get("truth_gate")
        return int(getattr(gate, "reveal_count", getattr(gate, "_reveal_count", 0)))

    def score(self, prediction_log: Any) -> Any:
        import numpy as np
        from Scientific_Protocol.folds import ScoringView

        prediction = np.asarray(prediction_log, dtype=np.float64)
        gate = self._value.get("truth_gate")
        if gate is not None:
            scoring_view = self._opened_view
            if scoring_view is None:
                scoring_view = getattr(gate, "opened_scoring_view", None)
                if scoring_view is not None:
                    self._opened_view = scoring_view
            if scoring_view is not None:
                raw = np.asarray(scoring_view.raw_targets)
                if prediction.shape != raw.shape:
                    raise ArtifactError("Provider scoring prediction shape differs from opened truth.")
                inference = getattr(gate, "inference_mask", None)
                if inference is None:
                    inference = getattr(gate, "prediction_eligible", None)
                if inference is None:
                    inference = np.ones(prediction.shape, dtype=bool)
                if not np.all(np.isfinite(prediction[np.asarray(inference, dtype=bool)])):
                    raise ArtifactError("Provider scoring requires a finite materialized prediction.")
                return scoring_view
            try:
                scoring_view = gate.open_after_prediction(prediction)
            except AttributeError as exc:
                raise ArtifactError("Provider truth gate lacks post-prediction opening API.") from exc
            self._opened_view = scoring_view
            return scoring_view
        raw = np.asarray(self._value["raw_targets"], dtype=np.float64)
        observed = np.asarray(self._value["observed_mask"], dtype=bool)
        eligible = np.asarray(self._value["metric_eligible"], dtype=bool)
        if prediction.shape != raw.shape or raw.shape != observed.shape:
            raise ArtifactError("Provider scoring arrays are not shape-aligned.")
        eligible = eligible & np.isfinite(raw) & np.isfinite(prediction)
        return ScoringView(
            validation_year=int(self._value["validation_year"]),
            raw_targets=raw,
            observed_mask=observed,
            metric_eligible=eligible,
        )


def _family_objects(component: Mapping[str, Any], family: str) -> tuple[Any, Any, Any]:
    """Read a sealed fold payload without accepting executable providers."""
    import numpy as np

    from Scientific_Protocol.features import FoldFeatureBundle
    from Scientific_Protocol.folds import (
        AdapterPredictionView, AdapterTrainingView, FoldAdapterCapability,
    )

    if component.get("status") not in {None, "ready"}:
        raise ArtifactError(
            f"{family} runner is available, but provider data is blocked: "
            f"{component.get('status')}."
        )
    required_fields = _validate_component_schema(component, family)
    training = component.get("training")
    prediction = component.get("prediction")
    scoring = component.get("scoring")
    if not all(isinstance(value, Mapping) for value in (training, prediction, scoring)):
        raise ArtifactError(f"{family} provider lacks data-only training/prediction/scoring sections.")
    years = tuple(int(year) for year in training["years"])
    raw_snapshots = tuple(
        component["snapshots"] if "snapshots" in required_fields
        else component.get("snapshots", ())
    )
    snapshots = ()
    if raw_snapshots:
        import torch
        from torch_geometric.data import Data

        snapshots = tuple(
            Data(
                x=torch.as_tensor(value["x"], dtype=torch.float32),
                edge_index=torch.as_tensor(value["edge_index"], dtype=torch.long),
                edge_attr=torch.as_tensor(value["edge_attr"], dtype=torch.float32),
                year=int(value["year"]),
            )
            for value in raw_snapshots
        )
    variant = str(component["variant"] if "variant" in required_fields else component.get("variant", ""))
    variant_nodes = {
        variant: np.asarray(component["node_features"], dtype=np.float32)
    } if variant else {}
    variant_edges = {
        variant: np.asarray(component["edge_features"], dtype=np.float32)
    } if variant else {}
    feature_identity = component.get("feature_identity", {})
    if not isinstance(feature_identity, Mapping):
        raise ArtifactError(f"{family} provider lacks structural feature metadata.")
    # Compatibility payloads may predate the structural metadata contract.
    # Derive only direct fold/calendar values; no content identity is checked.
    feature_identity = dict(feature_identity)
    feature_identity.setdefault("family", family)
    feature_identity.setdefault("fold_id", str(component.get("fold_id", "")))
    feature_identity.setdefault("training_cutoff_year", int(years[-1]))
    feature_identity.setdefault("validation_year", int(prediction["target_year"]))
    feature_identity.setdefault("years", years)
    feature_identity.setdefault("feature_names", {})
    feature_identity.setdefault("array_shapes", {})
    feature_identity.setdefault("node_labels", list(training["node_labels"]))
    feature_identity.setdefault("node_order", list(training["node_labels"]))
    feature_identity.setdefault("preprocessing_fit_cutoff", int(years[-1]))
    feature_identity.setdefault("source_availability_classifications", {})
    feature_identity.setdefault("scope_mode", "development")
    fold_manifest = component.get("fold_manifest", {})
    if not isinstance(fold_manifest, Mapping):
        raise ArtifactError(f"{family} provider fold manifest is not a mapping.")
    def array_field(name: str, default: Any, *, dtype: Any) -> Any:
        value = component[name] if name in required_fields else component.get(name, default)
        return np.asarray(value, dtype=dtype)

    features = FoldFeatureBundle(
        fold_id=str(component["fold_id"]), years=years,
        tower_a_snapshots=snapshots,
        tower_b={
            "x_econ": array_field("x_econ", np.empty((0,)), dtype=np.float32),
            "x_conf": array_field("x_conf", np.empty((0,)), dtype=np.float32),
            "x_soc": array_field("x_soc", np.empty((0,)), dtype=np.float32),
        },
        tower_c_static=array_field("static", np.empty((0,)), dtype=np.float32),
        tower_c_dynamic=array_field("dynamic", np.empty((0,)), dtype=np.float32),
        minakawa_node_features=array_field("node_features", np.empty((0,)), dtype=np.float32),
        minakawa_edge_features=array_field("edge_features", np.empty((0,)), dtype=np.float32),
        minakawa_variant_node_features=variant_nodes,
        minakawa_variant_edge_features=variant_edges,
        rf_train_x=array_field("train_x", np.empty((0, 1)), dtype=np.float64),
        rf_train_y=array_field("train_y", np.empty((0,)), dtype=np.float64),
        rf_train_years=array_field("train_years", np.empty((0,)), dtype=np.int64),
        rf_validation_x=array_field("validation_x", np.empty((0, 1)), dtype=np.float64),
        rf_validation_pairs=array_field("validation_pairs", np.empty((0, 2)), dtype=np.int64),
        preprocessors={}, provenance={},
        feature_hash=str(feature_identity.get("feature_hash", "")), production_eligible=True,
        scope_mode=str(feature_identity.get("scope_mode", "development")),
        structural_metadata=feature_identity,
    )
    capability = FoldAdapterCapability(
        fold_id=features.fold_id, train_end_year=int(years[-1]),
        validation_year=int(prediction["target_year"]),
        training=AdapterTrainingView(
            years=years, raw_targets=np.asarray(training["raw_targets"]),
            observed_mask=np.asarray(training["observed_mask"], dtype=bool),
            finite_state=np.asarray(training["finite_state"]),
            training_edge_mask=np.asarray(training["training_edge_mask"], dtype=bool),
            node_labels=tuple(str(label) for label in training["node_labels"]),
        ),
        prediction=AdapterPredictionView(
            target_year=int(prediction["target_year"]), previous_year=int(prediction["previous_year"]),
            state_before=np.asarray(prediction["state_before"]),
            prediction_eligible=np.asarray(prediction["prediction_eligible"], dtype=bool),
            node_labels=tuple(str(label) for label in prediction["node_labels"]),
            private_state_applied=bool(component["private_state_applied"]),
            previous_lag_source=(
                np.asarray(prediction["previous_lag_source"]).astype(str)
                if prediction.get("previous_lag_source") is not None else None
            ),
        ),
        fold_manifest=SimpleNamespace(
            fold_id=features.fold_id,
            **{
                str(name): value for name, value in fold_manifest.items()
                if str(name) != "fold_id"
            },
        ),
    )
    return features, capability, _PayloadScorer(scoring)


def _trajectory_diagnostics(
    result: Any, *, family: str, seed: int, configuration: Mapping[str, Any],
) -> Mapping[str, Any]:
    import numpy as np

    selected_epoch = int(result.checkpoint_selection.chosen_epoch)
    selected = next(
        score for score in result.scores if int(score.epoch) == selected_epoch
    )
    plan = result.bootstrap_plan
    if plan is None:
        raise ArtifactError(f"{family} trajectory did not establish a bootstrap plan.")
    diagnostics = dict((result.checkpoint_diagnostics or {}).get(selected_epoch, {}))
    return {
        "validation_loss": float(selected.point_log_mae),
        "point_score": float(selected.point_log_mae),
        "bootstrap_replicates": np.asarray(selected.bootstrap_replicates, dtype=np.float64),
        "bootstrap_provenance": {
            "bootstrap_plan_id": plan.plan_id,
            "ordered_universe_hash": plan.universe_hash,
            "validation_fold": plan.validation_fold,
            "condition": "rf" if family == "random_forest" else "log_mae",
            "seed": int(seed),
            "replicate_count": int(plan.replicates),
        },
        "training_loss_finite": True,
        "validation_prediction_finite": True,
        "model_state_finite": True,
        "gradient_state_finite": True,
        "trajectory_complete": bool(result.full_trajectory_complete),
        "checkpoint_selected": True,
        "selected_epoch": selected_epoch,
        "checkpoint_selection": {
            "chosen_epoch": selected_epoch,
            "minimum_epoch": int(result.checkpoint_selection.minimum_epoch),
            "minimum_point_log_mae": float(result.checkpoint_selection.minimum_point_log_mae),
            "minimum_bootstrap_se": float(result.checkpoint_selection.minimum_bootstrap_se),
            "threshold": float(result.checkpoint_selection.threshold),
            "candidate_epochs": list(result.checkpoint_selection.candidate_epochs),
            "selection_rule": "earliest_checkpoint_within_best_plus_2_bootstrap_se",
        },
        "checkpoint_diagnostics": diagnostics,
        "feature_count": int(configuration.get("feature_count", 1)),
        "configuration_used": dict(configuration),
    }


def _run_repository_family(**kwargs: Any) -> Mapping[str, Any]:
    import numpy as np
    from Scientific_Protocol.bootstrap import checkpoint_epochs
    from Scientific_Protocol.constants import TUNER_CONTRACTS
    from Tuning.trajectory import run_neural_trial

    family = str(kwargs["family"])
    component = _component(kwargs["provider_payload"], family)
    features, capability, scorer = _family_objects(component, family)
    adapter = _adapter_for(family, features, device=str(kwargs.get("device", "cpu")))
    contract = TUNER_CONTRACTS[family]
    calendar = kwargs.get("checkpoint_calendar")
    if calendar is None:
        calendar = (
            checkpoint_epochs(
                int(contract.max_epochs), int(contract.checkpoint_interval)
            ) if contract.max_epochs is not None else (1,)
        )
    else:
        calendar = tuple(sorted(set(int(epoch) for epoch in calendar)))
        if not calendar or any(epoch < 1 for epoch in calendar):
            raise ArtifactError("Repository HPO checkpoint calendar is invalid.")
        if contract.max_epochs is not None and calendar[-1] > int(contract.max_epochs):
            raise ArtifactError("Repository HPO checkpoint calendar exceeds its contract.")
    result = run_neural_trial(
        adapter, capability, config=kwargs["parameters"],
        model_seed=int(kwargs["seed"]),
        checkpoint_epochs=calendar,
        bootstrap_plan=None, scorer=scorer,
    )
    value = dict(_trajectory_diagnostics(
        result, family=family, seed=int(kwargs["seed"]),
        configuration=kwargs["parameters"],
    ))
    value["feature_count"] = int(features.rf_train_x.shape[1])
    return value


def repository_family_runner(**kwargs: Any) -> Mapping[str, Any]:
    """Run one repository-owned family trajectory from data-only payloads."""
    family = str(kwargs["family"])
    if family not in HPO_FAMILIES:
        raise ArtifactError(f"No repository runner is registered for {family}.")
    if family == "fusion":
        raise ArtifactError("Fusion must use the paired repository Fusion runner.")
    return _run_repository_family(**kwargs)


def _teacher_for_component(
    component: Mapping[str, Any], *, selected_rf_configuration: Mapping[str, Any],
    target_year: int,
) -> Any:
    """Generate keyed causal RF rows from the current cutoff scope."""
    import numpy as np
    import pandas as pd
    from Scientific_Protocol.features import build_rf_feature_rows
    from Training.rf_teacher import generate_causal_rf_teacher_frame

    _validate_component_schema(component, "random_forest")
    if "private_state_applied" not in component:
        raise ArtifactError("RF teacher source lacks private-state provenance.")
    if bool(component["private_state_applied"]):
        raise ArtifactError("RF teacher source may not use model-private rolling state.")
    prediction_metadata = component["prediction"]
    if isinstance(prediction_metadata, Mapping):
        lag_sources = prediction_metadata.get("previous_lag_source")
        if lag_sources is not None and np.any(
            np.asarray(lag_sources).astype(str) == "recursive_model_prediction"
        ):
            raise ArtifactError("RF teacher source contains a recursive model prediction lag.")
    training = component["training"]
    frame = build_rf_feature_rows(
        raw_targets=np.asarray(training["raw_targets"]),
        observed_mask=np.asarray(training["observed_mask"], dtype=bool),
        finite_state=np.asarray(training["finite_state"]),
        training_edge_mask=np.asarray(training["training_edge_mask"], dtype=bool),
        years=tuple(int(year) for year in training["years"]),
    )
    validation_x = np.asarray(component["validation_x"], dtype=np.float64)
    pairs = np.asarray(component["validation_pairs"], dtype=np.int64)
    if validation_x.ndim != 2 or pairs.ndim != 2 or pairs.shape[1] != 2:
        raise ArtifactError("RF teacher validation inventory is malformed.")
    target_rows = pd.DataFrame({
        "year": np.full(len(pairs), int(target_year), dtype=np.int64),
        "source_idx": pairs[:, 0], "destination_idx": pairs[:, 1],
        "lag_log1p_flow": validation_x[:, 0], "target_log": np.nan,
        "target_available": False, "fitted_feature_eligible": True,
    })
    source = pd.concat([frame, target_rows], ignore_index=True)
    source_years = sorted(set(source["year"].astype(int)))
    target_inventory = [year for year in source_years if year > source_years[0]]
    return generate_causal_rf_teacher_frame(
        rows=source,
        target_years=tuple(sorted(set(target_inventory + [int(target_year)]))),
        selected_configuration=selected_rf_configuration,
        random_state=42, feature_columns=("lag_log1p_flow",),
        train_start_year=int(min(frame["year"].astype(int))),
    )


def repository_paired_fusion_runner(**kwargs: Any) -> Mapping[str, Any]:
    """Run both Fusion conditions from one TowerInitialization and plan."""
    import numpy as np
    from Scientific_Protocol.bootstrap import checkpoint_epochs
    from Scientific_Protocol.constants import TUNER_CONTRACTS
    from Training.deterministic_runtime import configure_torch_runtime
    from Tuning.adapters.fusion import FusionAdapter
    from Training.tower_initialization_builder import build_tower_initialization
    from Tuning.trajectory import run_neural_trial

    payloads = kwargs.get("provider_payloads")
    if not isinstance(payloads, Mapping):
        payloads = {"fusion": kwargs["provider_payload"]}
    required_payload_families = ("fusion", "tower_a", "tower_b", "tower_c", "random_forest")
    missing_payloads = sorted(set(required_payload_families) - set(payloads))
    if missing_payloads:
        raise ArtifactError(f"Paired Fusion payloads lack required families: {missing_payloads}.")
    fusion_payload = payloads.get("fusion")
    if not isinstance(fusion_payload, Mapping):
        raise ArtifactError("Paired Fusion runner lacks fusion provider payload.")
    component = _component(fusion_payload, "fusion")
    features, capability, scorer = _family_objects(component, "fusion")
    registry = kwargs.get("selection_registry")
    if not isinstance(registry, Mapping):
        raise ArtifactError("Paired Fusion runner requires canonical Tower/RF selections.")
    device_name = str(kwargs.get("device", "cpu"))
    configure_torch_runtime(
        deterministic=True,
        require_cuda_workspace=device_name.startswith("cuda:"),
    )
    cache = kwargs.get("hpo_preparation_cache")
    if cache is not None and not isinstance(cache, FusionHPOPreparationCache):
        raise ArtifactError("Fusion HPO preparation cache has the wrong type.")
    phase = str(kwargs.get("hpo_phase", ""))
    if cache is not None and phase not in {"broad", "confirmation"}:
        raise ArtifactError("Fusion HPO preparation cache requires a canonical HPO phase.")
    tower_configurations, tower_budgets = _selected_tower_contract(registry)
    tower_key = _tower_cache_key(
        phase=phase,
        fold_id=str(capability.fold_id),
        train_cutoff_year=int(capability.train_end_year),
        validation_year=int(capability.validation_year),
        seed=int(kwargs["seed"]),
        device=device_name,
        registry_run_id=str(registry.get("run_id", "")),
        payload_identity=tuple(
            id(payloads.get(family))
            for family in ("fusion", "tower_a", "tower_b", "tower_c")
        ),
        selected_configurations=tower_configurations,
        epoch_budgets=tower_budgets,
    )
    initialization = (
        cache.get_tower_initialization(
            tower_key,
            fold_id=str(capability.fold_id),
            train_cutoff_year=int(capability.train_end_year),
            seed=int(kwargs["seed"]),
            selected_configurations=tower_configurations,
            epoch_budgets=tower_budgets,
        ) if cache is not None else None
    )
    if initialization is None:
        try:
            initialization = build_tower_initialization(
                provider_payloads=payloads, selection_registry=registry,
                fold_id=str(capability.fold_id),
                train_cutoff_year=int(capability.train_end_year),
                seed=int(kwargs["seed"]), device=device_name,
            )
        except CandidateInfeasible as exc:
            raise SharedTowerInitializationInfeasible(
                f"shared_tower_initialization: {exc}"
            ) from exc
        initialization.validate(
            expected_fold_id=str(capability.fold_id),
            expected_cutoff_year=int(capability.train_end_year),
            expected_seed=int(kwargs["seed"]),
            expected_configurations=tower_configurations,
            expected_epoch_budgets=tower_budgets,
        )
        if cache is not None:
            cache.put_tower_initialization(tower_key, initialization)
            initialization = cache.get_tower_initialization(
                tower_key,
                fold_id=str(capability.fold_id),
                train_cutoff_year=int(capability.train_end_year),
                seed=int(kwargs["seed"]),
                selected_configurations=tower_configurations,
                epoch_budgets=tower_budgets,
            )
            if initialization is None:  # pragma: no cover - defensive invariant
                raise ArtifactError("Fusion HPO Tower initialization cache lost its entry.")
    rf_parameters = _selected_rf_configuration(registry)
    rf_payload = payloads["random_forest"]
    if not isinstance(rf_payload, Mapping):
        raise ArtifactError("Paired Fusion payload lacks a random_forest mapping.")
    rf_component = _component(rf_payload, "random_forest")
    teacher_key = _rf_teacher_cache_key(
        phase=phase,
        fold_id=str(capability.fold_id),
        train_cutoff_year=int(capability.train_end_year),
        validation_year=int(capability.validation_year),
        device=device_name,
        registry_run_id=str(registry.get("run_id", "")),
        payload_identity=id(rf_payload),
        selected_configuration=rf_parameters,
    )
    teacher = (
        cache.get_rf_teacher(
            teacher_key, selected_configuration=rf_parameters,
        ) if cache is not None else None
    )
    if teacher is None:
        teacher_frame = _teacher_for_component(
            rf_component,
            selected_rf_configuration=rf_parameters,
            target_year=int(capability.validation_year),
        )
        if cache is None:
            from Training.rf_teacher import validate_causal_rf_teacher

            teacher = validate_causal_rf_teacher(
                teacher_frame,
                selected_configuration=rf_parameters,
                random_state=42,
            )
        else:
            cache.put_rf_teacher(
                teacher_key,
                frame=teacher_frame,
                selected_configuration=rf_parameters,
            )
            teacher = cache.get_rf_teacher(
                teacher_key, selected_configuration=rf_parameters,
            )
            if teacher is None:  # pragma: no cover - defensive invariant
                raise ArtifactError("Fusion HPO RF teacher cache lost its entry.")
    adapter = FusionAdapter(
        features, device=device_name,
        tower_initialization=initialization, causal_rf_teacher_data=teacher,
        selected_rf_configuration=rf_parameters,
    )
    calendar = kwargs.get("checkpoint_calendar") or checkpoint_epochs(
        int(TUNER_CONTRACTS["fusion"].max_epochs),
        int(TUNER_CONTRACTS["fusion"].checkpoint_interval),
    )
    paired, pairing = adapter.fit_paired_trajectories(
        capability, config=kwargs["parameters"], model_seed=int(kwargs["seed"]),
        checkpoint_epochs=tuple(int(epoch) for epoch in calendar),
    )
    result: dict[str, Any] = {}
    for condition in ("rolling", "rf_distill"):
        pairing_record = dict(pairing.get(condition, {}))
        if pairing_record.get("status") == "scientifically_infeasible":
            result[condition] = {
                "status": "scientifically_infeasible",
                "reason": str(pairing_record.get("reason", "Fusion condition is infeasible.")),
                "condition": condition,
                "pairing": pairing_record,
            }
            continue
        try:
            if condition not in paired:
                raise CandidateInfeasible(
                    f"Fusion {condition} condition produced no completed trajectory."
                )
            trial = run_neural_trial(
                _FixedTrajectoryAdapter(paired[condition]), capability,
                config=dict(kwargs["parameters"]), model_seed=int(kwargs["seed"]),
                checkpoint_epochs=tuple(int(epoch) for epoch in calendar),
                bootstrap_plan=None, scorer=scorer,
            )
            selected_epoch = int(trial.checkpoint_selection.chosen_epoch)
            prediction = np.asarray(
                (trial.validation_predictions or {}).get(selected_epoch), dtype=np.float64
            )
            scoring = scorer.score(prediction)
            eligible = np.asarray(scoring.metric_eligible, dtype=bool)
            raw = np.asarray(scoring.raw_targets, dtype=np.float64)
            if prediction.shape != raw.shape or not np.any(eligible):
                raise ArtifactError("Fusion scoring truth is not aligned with prediction.")
            true_log, predicted_log = np.log1p(raw[eligible]), prediction[eligible]
            from Evaluation.flow import FlowReconstructionError, canonical_log_to_flow
            try:
                true_flow = canonical_log_to_flow(
                    true_log, context="fusion validation truth"
                )
                predicted_flow = canonical_log_to_flow(
                    predicted_log, context="fusion validation prediction"
                )
            except FlowReconstructionError as exc:
                raise CandidateInfeasible(
                    f"Fusion real-space reconstruction failed: {exc}"
                ) from exc
            total = float(true_flow.sum())
            if not total > 0.0:
                raise ArtifactError("Fusion real-space scoring has zero observed flow.")
            wape = float(np.abs(true_flow - predicted_flow).sum() / total)
            weighted = float((true_flow * np.abs(true_log - predicted_log)).sum() / total)
            state = (trial.checkpoint_states or {}).get(selected_epoch)
            if not isinstance(state, Mapping):
                raise ArtifactError("Fusion trajectory lacks selected checkpoint state.")
            row = dict(_trajectory_diagnostics(
                trial, family="fusion", seed=int(kwargs["seed"]), configuration=kwargs["parameters"],
            ))
            row.update({
                "status": "completed",
                "wape": wape, "flow_weighted_log_mae": weighted,
                "real_reconstruction_finite": True,
                "complexity": float(sum(
                    int(np.asarray(value).size)
                    for value in state.values() if hasattr(value, "shape")
                )),
                "pairing": pairing_record, "condition": condition,
            })
            result[condition] = row
        except CandidateInfeasible as exc:
            result[condition] = {
                "status": "scientifically_infeasible",
                "reason": str(exc),
                "condition": condition,
                "pairing": pairing_record,
            }
    result["tower_initialization"] = initialization
    result["pairing"] = pairing
    return result


# Canonical condition-specific dispatch through the paired structural runner.
def repository_fusion_runner(**kwargs: Any) -> Mapping[str, Any]:
    condition = str(kwargs.get("condition", "rolling"))
    if condition not in {"rolling", "rf_distill"}:
        raise ArtifactError("Fusion condition must be rolling or rf_distill.")
    result = repository_paired_fusion_runner(**kwargs)[condition]
    if result.get("status") == "scientifically_infeasible":
        raise CandidateInfeasible(str(result.get("reason", "Fusion condition is infeasible.")))
    return result


def score_prediction_only_frame(
    prediction_frame: Any, scoring_view: Any, *, event_log: list[str] | None = None,
) -> Any:
    """Score flow or surge predictions against an opened cohort view.

    Args:
        prediction_frame: Immutable prediction rows, with pair keys [M].
        scoring_view: Opened cohort truth and evaluation masks, [N, N].
        event_log: Optional mutable lifecycle log updated after scoring.

    Returns:
        Per-corridor scored rows; surge rows contain classification fields only.
    """
    import numpy as np
    import pandas as pd
    from Evaluation.flow import canonical_log_to_flow, FlowReconstructionError

    from Evaluation.rolling_artifacts import validate_prediction_only_frame

    frame = validate_prediction_only_frame(prediction_frame)
    frame = frame.sort_values(
        ["source_idx", "destination_idx"], kind="mergesort",
    ).reset_index(drop=True)
    rows = frame["source_idx"].to_numpy(dtype=np.int64)
    columns = frame["destination_idx"].to_numpy(dtype=np.int64)
    if len(set(zip(rows.tolist(), columns.tolist()))) != len(frame):
        raise ArtifactError("Rolling prediction frame contains duplicate prediction keys.")

    if str(frame["prediction_kind"].iloc[0]) == "surge_probability":
        return _score_surge_prediction_frame(
            frame, scoring_view, rows=rows, columns=columns, event_log=event_log,
        )

    predicted_log = frame["predicted_log"].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(predicted_log)):
        raise ArtifactError("Rolling prediction contains non-finite values after target reveal.")
    try:
        predicted_flow = canonical_log_to_flow(
            predicted_log, context="rolling prediction ledger"
        )
    except FlowReconstructionError as exc:
        raise ArtifactError(str(exc)) from exc
    stored_predicted_flow = frame["predicted_flow"].to_numpy(dtype=np.float64)
    if not np.array_equal(stored_predicted_flow, predicted_flow):
        raise ArtifactError("Prediction-only predicted-flow values disagree with predicted logs.")

    eligible = np.asarray(scoring_view.metric_eligible, dtype=bool)
    raw = np.asarray(scoring_view.raw_targets, dtype=np.float64)
    inference = getattr(scoring_view, "inference_eligible", None)
    if inference is None:
        if raw.ndim != 2 or raw.shape[0] != raw.shape[1]:
            raise ArtifactError("Rolling scoring truth must be a square pair matrix.")
        inference = np.zeros(raw.shape, dtype=bool)
        if (
            np.any(rows < 0) or np.any(columns < 0)
            or np.any(rows >= raw.shape[0]) or np.any(columns >= raw.shape[1])
        ):
            raise ArtifactError("Prediction-only artifact contains out-of-bounds prediction keys.")
        inference[rows, columns] = True
    inference = np.asarray(inference, dtype=bool)
    evaluation = getattr(scoring_view, "evaluation_edge_mask", None)
    if evaluation is None:
        raise ArtifactError(
            "Rolling scoring view lacks the post-prediction fixed evaluation mask."
        )
    evaluation = np.asarray(evaluation, dtype=bool)
    if (
        raw.shape != inference.shape
        or eligible.shape != inference.shape
        or evaluation.shape != inference.shape
    ):
        raise ArtifactError("Rolling prediction/scoring arrays are not shape-aligned.")
    if np.any(rows < 0) or np.any(columns < 0) or np.any(rows >= inference.shape[0]) or np.any(columns >= inference.shape[1]):
        raise ArtifactError("Prediction-only artifact contains out-of-bounds prediction keys.")
    expected_rows, expected_columns = np.where(inference)
    if not np.array_equal(rows, expected_rows) or not np.array_equal(columns, expected_columns):
        raise ArtifactError("Prediction-only artifact does not exactly cover the inference universe.")
    if np.any(evaluation & ~inference):
        raise ArtifactError("Rolling scoring evaluation mask is outside the inference universe.")
    if np.any(eligible & ~evaluation):
        raise ArtifactError("Rolling metric eligibility is outside the fixed evaluation mask.")
    if not len(rows):
        raise ArtifactError("Rolling prediction frame exposes an empty inference universe.")
    if int(frame["target_year"].iloc[0]) != int(scoring_view.validation_year):
        raise ArtifactError("Rolling prediction target year differs from its scoring view.")

    previous_flow = frame["prev_flow_used"].to_numpy(dtype=np.float64)
    previous_log = frame["previous_log"].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(previous_flow)) or not np.all(np.isfinite(previous_log)):
        raise ArtifactError("Prediction-only previous state is non-finite.")
    expected_previous_log = np.log1p(np.maximum(previous_flow, 0.0))
    if not np.array_equal(previous_log, expected_previous_log):
        raise ArtifactError("Prediction-only previous log disagrees with previous flow.")
    prev_log_used = frame["prev_log_used"].to_numpy(dtype=np.float64)
    previous_flow_alias = frame["prev_flow"].to_numpy(dtype=np.float64)
    if not np.array_equal(prev_log_used, previous_log) or not np.array_equal(previous_flow_alias, previous_flow):
        raise ArtifactError("Prediction-only prior-state aliases are inconsistent.")
    labels_source = frame["nationality"].astype(str).to_numpy()
    labels_destination = frame["destination"].astype(str).to_numpy()
    training_mask = frame["training_edge"].to_numpy(dtype=bool)
    previous_source = frame["prev_lag_source"].astype(str).to_numpy()
    inference_status = frame["inference_status"].astype(str).to_numpy()

    def pairs(name: str, default: Any) -> np.ndarray:
        value = getattr(scoring_view, name, None)
        if value is None:
            value = default
        array = np.asarray(value)
        if array.shape == inference.shape:
            return array[rows, columns]
        if array.shape == (inference.shape[0],):
            return array[columns]
        if array.shape == (len(rows),):
            return array
        if array.ndim == 0:
            return np.full(len(rows), array.item())
        raise ArtifactError(f"Rolling scoring field {name!r} is not pair-aligned.")

    target_observed = np.asarray(scoring_view.observed_mask, dtype=bool)[rows, columns]
    true_flow = raw[rows, columns].copy()
    true_flow[~target_observed] = np.nan
    true_log = np.full(len(rows), np.nan, dtype=np.float64)
    finite_truth = target_observed & np.isfinite(true_flow)
    true_log[finite_truth] = np.log1p(true_flow[finite_truth])
    expected = pairs("expected_bilateral_corridor", evaluation)
    current_observed = pairs("current_year_observed_country", target_observed)
    world_available = pairs("world_total_available", False).astype(bool)
    world_mass_eligible = pairs("world_mass_eval_eligible", world_available).astype(bool)
    mass_available = pairs("mass_truth_available", False).astype(bool)
    mass_source = pairs(
        "mass_truth_source", np.full(len(rows), "mass_truth_unavailable", dtype=object)
    ).astype(str)
    complete_destination = mass_source == "complete_bilateral_sum"
    mass_prediction = pairs(
        "mass_prediction_eligible",
        mass_available & ((complete_destination & current_observed) | ~complete_destination),
    ).astype(bool)
    result = pd.DataFrame({
        "target_year": frame["target_year"].to_numpy(dtype=np.int64),
        "year_idx": frame["year_idx"].to_numpy(dtype=np.int64),
        "source_idx": rows.astype(np.int64),
        "destination_idx": columns.astype(np.int64),
        "nationality": labels_source,
        "destination": labels_destination,
        "corridor": [f"{source}_{destination}" for source, destination in zip(rows, columns)],
        "predicted_log": predicted_log,
        "predicted_flow": predicted_flow,
        "true_log": true_log,
        "true_flow": true_flow,
        "target_observed": target_observed,
        "training_edge": training_mask,
        "inference_eligible": np.ones(len(rows), dtype=bool),
        "evaluation_edge_eligible": evaluation[rows, columns],
        "eligible": eligible[rows, columns],
        "per_corridor_eval_eligible": eligible[rows, columns],
        "world_mass_eval_eligible": world_mass_eligible,
        "expected_bilateral_corridor": expected.astype(bool),
        "current_year_observed_country": current_observed.astype(bool),
        "destination_reporting_complete": complete_destination,
        "expected_corridor_count": pairs("expected_corridor_count", expected.astype(np.int64)),
        "observed_expected_corridor_count": pairs("observed_expected_corridor_count", np.zeros(len(rows), dtype=np.int64)),
        "missing_expected_corridor_count": pairs("missing_expected_corridor_count", np.zeros(len(rows), dtype=np.int64)),
        "current_year_observed_corridor_count": pairs("current_year_observed_corridor_count", np.zeros(len(rows), dtype=np.int64)),
        "mass_truth": pairs("mass_truth", np.nan),
        "mass_truth_available": mass_available,
        "mass_truth_source": mass_source,
        "mass_prediction_eligible": mass_prediction,
        "mass_prediction_mask_type": pairs("mass_prediction_mask_type", "unavailable").astype(str),
        "previous_log": previous_log,
        "prev_log_used": previous_log,
        "prev_flow": previous_flow,
        "prev_flow_used": previous_flow,
        "prev_lag_source": previous_source,
        "used_recursive_lag": previous_source == "recursive_model_prediction",
        "world_total": pairs("world_total", np.nan),
        "world_total_available": world_available,
        "inference_status": inference_status,
    })
    if result["corridor"].duplicated().any():
        raise ArtifactError("Rolling target-year ledger contains duplicate corridors.")
    if event_log is not None:
        event_log.append("score")
    return result


def _score_surge_prediction_frame(
    frame: Any,
    scoring_view: Any,
    *,
    rows: Any,
    columns: Any,
    event_log: list[str] | None = None,
) -> Any:
    """Score classifier probabilities on observed-lag bilateral corridors.

    Args:
        frame: Validated surge prediction rows, one row per inference pair [M].
        scoring_view: Opened truth, observed, inference, and evaluation masks [N, N].
        rows: Source indices for each row, [M], int64.
        columns: Destination indices for each row, [M], int64.
        event_log: Optional lifecycle log updated after scoring.

    Returns:
        Classification-only rows with truth null for missing current observations.

    Raises:
        ArtifactError: If cohort masks or prior state do not match the predictions.
    """
    import numpy as np
    import pandas as pd

    from Evaluation.rolling_artifacts import validate_prediction_only_frame
    from Tuning.surge_logistic import surge_labels

    frame = validate_prediction_only_frame(frame)
    raw = np.asarray(scoring_view.raw_targets, dtype=np.float64)  # [N, N]
    observed = np.asarray(scoring_view.observed_mask, dtype=bool)  # [N, N]
    eligible = np.asarray(scoring_view.metric_eligible, dtype=bool)  # [N, N]
    inference = getattr(scoring_view, "inference_eligible", None)
    if inference is None:
        inference = np.zeros(raw.shape, dtype=bool)  # [N, N]
        inference[rows, columns] = True
    inference = np.asarray(inference, dtype=bool)  # [N, N]
    evaluation = getattr(scoring_view, "evaluation_edge_mask", None)
    if evaluation is None:
        raise ArtifactError("Surge scoring view lacks its fixed evaluation mask.")
    evaluation = np.asarray(evaluation, dtype=bool)  # [N, N]
    if any(value.shape != raw.shape for value in (observed, eligible, inference, evaluation)):
        raise ArtifactError("Surge scoring truth and cohort masks are not shape-aligned.")
    expected_rows, expected_columns = np.where(inference)
    if not np.array_equal(rows, expected_rows) or not np.array_equal(columns, expected_columns):
        raise ArtifactError("Surge predictions do not exactly cover the inference universe.")
    if int(frame["target_year"].iloc[0]) != int(scoring_view.validation_year):
        raise ArtifactError("Surge prediction target year differs from its scoring view.")
    if np.any(eligible & ~evaluation) or np.any(evaluation & ~inference):
        raise ArtifactError("Surge scoring eligibility escapes the fixed bilateral cohort.")

    previous_log = frame["previous_log"].to_numpy(dtype=np.float64)  # [M]
    probabilities = frame["surge_probability"].to_numpy(dtype=np.float64)  # [M]
    decisions = frame["predicted_surge"].to_numpy(dtype=bool)  # [M]
    observed_rows = observed[rows, columns] & np.isfinite(raw[rows, columns])  # [M]
    score_rows = eligible[rows, columns] & observed_rows & np.isfinite(previous_log)  # [M]
    true_surge = np.full(len(rows), np.nan, dtype=np.float64)  # [M]
    true_surge[score_rows] = surge_labels(
        np.log1p(raw[rows[score_rows], columns[score_rows]]),
        previous_log[score_rows],
    )
    result = pd.DataFrame({
        "model_family": frame["model_family"].astype(str).to_numpy(),
        "prediction_kind": np.full(len(rows), "surge_probability", dtype=object),
        "condition": frame["condition"].to_numpy(),
        "seed": frame["seed"].to_numpy(),
        "target_year": frame["target_year"].to_numpy(dtype=np.int64),
        "year_idx": frame["year_idx"].to_numpy(dtype=np.int64),
        "source_idx": rows.astype(np.int64),
        "destination_idx": columns.astype(np.int64),
        "nationality": frame["nationality"].astype(str).to_numpy(),
        "destination": frame["destination"].astype(str).to_numpy(),
        "corridor": frame["corridor"].astype(str).to_numpy(),
        "surge_probability": probabilities,
        "predicted_surge": decisions,
        "true_surge": true_surge,
        "target_observed": observed_rows,
        "inference_eligible": np.ones(len(rows), dtype=bool),
        "evaluation_edge_eligible": evaluation[rows, columns],
        "eligible": score_rows,
        "previous_log": previous_log,
        "prev_flow": frame["prev_flow_used"].to_numpy(dtype=np.float64),
        "prev_lag_source": frame["prev_lag_source"].astype(str).to_numpy(),
        "training_edge": frame["training_edge"].to_numpy(dtype=bool),
    })
    if result["corridor"].duplicated().any():
        raise ArtifactError("Surge evaluation ledger contains duplicate corridors.")
    if event_log is not None:
        event_log.append("score")
    return result


def _score_prediction_ledger(
    *, prediction_frame: Any, scoring_view: Any,
    event_log: list[str] | None = None,
) -> Any:
    """Private compatibility name for frame-based rolling scoring."""
    return score_prediction_only_frame(
        prediction_frame, scoring_view, event_log=event_log,
    )


def _rolling_ledger(
    *, capability: Any, scoring: Mapping[str, Any] | Any, prediction: Any,
    event_log: list[str] | None = None,
) -> Any:
    """Legacy private helper that opens one unit truth gate before scoring.

    Canonical rolling dispatch does not call this compatibility helper.  It
    exists for historical fixture tests and must not be used as a cohort path.
    """
    import numpy as np
    from Evaluation.rolling_artifacts import build_prediction_only_frame

    predicted = np.asarray(prediction, dtype=np.float64)
    if not np.all(np.isfinite(predicted)):
        raise ArtifactError("Rolling prediction contains non-finite values before target reveal.")
    if event_log is not None:
        event_log.append("prediction_materialized")
    gate = scoring.get("truth_gate") if isinstance(scoring, Mapping) else scoring
    if gate is None:
        raise ArtifactError("Rolling evaluation requires an active post-prediction truth gate.")
    before = getattr(gate, "reveal_count", getattr(gate, "_reveal_count", None))
    if before is not None and int(before) != 0:
        raise ArtifactError("Rolling evaluation target truth gate was already opened.")
    scoring_view = gate.open_after_prediction(predicted)
    after = getattr(gate, "reveal_count", getattr(gate, "_reveal_count", None))
    if before is not None and (after is None or int(after) != 1):
        raise ArtifactError("Rolling evaluation must open target truth exactly once after prediction.")
    if event_log is not None:
        event_log.append("target_truth_opened")
    frame = build_prediction_only_frame(
        capability=capability, prediction=predicted,
        model_family="legacy", condition=None, seed=None,
        training_cutoff=int(capability.train_end_year),
        selected_config_name="legacy",
    )
    return score_prediction_only_frame(
        frame, scoring_view, event_log=event_log,
    )


def _write_rolling_prediction(
    *, capability: Any, prediction: Any, kwargs: Mapping[str, Any],
    event_log: list[str],
    prediction_kind: str = "log_flow",
    surge_probabilities: Any | None = None,
    predicted_surge: Any | None = None,
) -> Mapping[str, Any] | None:
    """Persist cutoff-safe flow or classifier outputs when requested.

    Args:
        capability: Provider capability with inference mask [N, N].
        prediction: Log-flow matrix [N, N], or null for a classifier.
        kwargs: Rolling identity and prediction-only destination.
        event_log: Lifecycle events appended after the artifact is written.
        prediction_kind: ``log_flow`` or ``surge_probability``.
        surge_probabilities: Pair-aligned positive probabilities [M].
        predicted_surge: Pair-aligned decisions [M].

    Returns:
        Artifact metadata, or null when no prediction-only path was requested.
    """
    import numpy as np

    destination = kwargs.get("prediction_only_path")
    if destination is None:
        return None
    model_family = str(kwargs["family"])
    if model_family == "deterministic_baselines":
        model_family = str(kwargs.get("condition", model_family))
    frame = build_prediction_only_frame(
        capability=capability, prediction=prediction,
        model_family=model_family,
        condition=kwargs.get("condition"), seed=kwargs.get("seed"),
        training_cutoff=int(kwargs["train_cutoff_year"]),
        selected_config_name=str(kwargs.get("selected_config_name", "")),
        prediction_kind=prediction_kind,
        surge_probabilities=surge_probabilities,
        predicted_surge=predicted_surge,
    )
    path, digest = write_prediction_only_frame(destination, frame)
    event_log.append("prediction_materialized")
    return {
        "prediction_only_path": path,
        "prediction_artifact_path": path,
        "prediction_artifact_sha256": digest,
        "prediction_artifact_schema": PREDICTION_ONLY_SCHEMA,
        "prediction_artifact_columns": list(frame.columns),
        "prediction_artifact_row_count": int(len(frame)),
        "prediction_kind": prediction_kind,
        "prediction": (
            np.asarray(prediction, dtype=np.float64)
            if prediction is not None else None
        ),
        "event_log": list(event_log),
    }


def _load_rolling_checkpoint(
    path: Path | str, *, expected_sha256: str | None = None,
    expected_schema: str | None = None,
) -> Mapping[str, Any]:
    import torch
    from Scientific_Protocol.artifacts import sha256_file

    source = Path(path)
    if not source.is_file():
        raise ArtifactError(f"Rolling checkpoint is missing: {source}")
    if expected_sha256 is not None and sha256_file(source) != str(expected_sha256):
        raise ArtifactError(f"Rolling checkpoint hash mismatch: {source}")
    try:
        checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise ArtifactError(f"Rolling checkpoint cannot be loaded: {source}") from exc
    if not isinstance(checkpoint, Mapping):
        raise ArtifactError("Rolling checkpoint must deserialize to a mapping.")
    if expected_schema is not None and checkpoint.get("schema_version") != expected_schema:
        raise ArtifactError("Rolling checkpoint schema differs from unit metadata.")
    return checkpoint


def _rolling_prediction_result(
    *, capability: Any, prediction: Any, kwargs: Mapping[str, Any],
    event_log: list[str], checkpoint_path: Path | None = None,
) -> Mapping[str, Any]:
    artifact = _write_rolling_prediction(
        capability=capability, prediction=prediction, kwargs=kwargs,
        event_log=event_log,
    )
    if artifact is None:
        raise ArtifactError("Checkpoint-only rolling resume requires a prediction-only destination.")
    result: dict[str, Any] = dict(artifact)
    if checkpoint_path is not None:
        result["checkpoint_path"] = checkpoint_path
    return result


def _resume_neural_rolling_prediction(**kwargs: Any) -> Mapping[str, Any]:
    import numpy as np
    import torch

    family = str(kwargs["family"])
    component = _component(kwargs["provider_payload"], family)
    features, capability, scorer = _family_objects(component, family)
    del scorer
    checkpoint = _load_rolling_checkpoint(
        kwargs["checkpoint_path"], expected_sha256=kwargs.get("checkpoint_sha256"),
        expected_schema=kwargs.get("checkpoint_schema"),
    )
    state = checkpoint.get("state_dict")
    if not isinstance(state, Mapping) or not state:
        raise ArtifactError(f"{family} rolling checkpoint lacks a state dictionary.")
    from Tuning.adapters.base import pair_representation

    adapter = _adapter_for(family, features, device=str(kwargs.get("device", "cpu")))
    config = dict(kwargs["parameters"])
    config.pop("final_epoch_budget", None)

    if family == "tower_a":
        from Models.tower_a import DEFAULT_RESIDUAL_ALPHA, ResidualGATEncoder

        snapshots = adapter._snapshots(capability)
        model = ResidualGATEncoder(
            int(snapshots[0].x.shape[1]), int(config.get("hidden_dim", 64)),
            int(config.get("output_dim", 16)),
            num_layers=int(config.get("layers", 2)),
            heads=int(config.get("gat_heads", 4)),
            dropout=float(config.get("dropout", 0.2)),
            alpha=float(config.get("residual_alpha", DEFAULT_RESIDUAL_ALPHA)),
            edge_dim=int(snapshots[0].edge_attr.shape[1]),
            device=adapter.torch_device,
        ).to(adapter.torch_device)
        model.load_state_dict(state, strict=True)
        embeddings, _ = adapter._encode_all(model, snapshots)
        probe, _ = adapter._probe(capability, embeddings, capability.train_end_year)
        rows, columns = np.where(capability.prediction.prediction_eligible)
        prediction = np.zeros_like(capability.prediction.prediction_eligible, dtype=np.float64)
        prediction[rows, columns] = probe.predict(
            pair_representation(embeddings[-1], rows, columns)
        )
    elif family == "tower_b":
        from Models.tower_b import NodeExpertNetwork

        inputs = adapter._inputs()
        model = NodeExpertNetwork(
            inputs[0].shape[-1], inputs[1].shape[-1], inputs[2].shape[-1],
            hidden_econ=int(config.get("economic_hidden_dim", 8)),
            hidden_conf=int(config.get("conflict_hidden_dim", 8)),
            hidden_soc=int(config.get("social_hidden_dim", 8)),
            dropout=float(config.get("dropout", 0.1)),
        ).to(adapter.torch_device)
        model.load_state_dict(state, strict=True)
        sequence_length = int(config.get("sequence_length", 5))
        embedding, _ = adapter._embedding(
            model, inputs, len(capability.training.years), sequence_length,
        )
        probe, _, _ = adapter._probe(capability, model, inputs, sequence_length)
        rows, columns = np.where(capability.prediction.prediction_eligible)
        prediction = np.zeros_like(capability.prediction.prediction_eligible, dtype=np.float64)
        prediction[rows, columns] = probe.predict(
            pair_representation(embedding, rows, columns)
        )
    elif family == "tower_c":
        from Models.tower_c import EdgeExpertNetwork

        sequence_length = int(config.get("sequence_length", 5))
        static = np.asarray(features.tower_c_static, dtype=np.float32)
        dynamic = np.asarray(features.tower_c_dynamic, dtype=np.float32)
        model = EdgeExpertNetwork(
            static_dim=static.shape[-1], dynamic_dim=dynamic.shape[-1],
            hidden_dim=int(config.get("hidden_dim", 32)),
            seq_len=sequence_length, dropout=float(config.get("dropout", 0.1)),
        ).to(adapter.torch_device)
        model.load_state_dict(state, strict=True)
        rows, columns = np.where(capability.prediction.prediction_eligible)
        validation_dynamic = dynamic[
            rows, columns, len(capability.training.years) - sequence_length:len(capability.training.years), :
        ]
        validation_static = torch.as_tensor(
            static[rows, columns], dtype=torch.float32, device=adapter.torch_device,
        )
        validation_sequence = torch.as_tensor(
            validation_dynamic, dtype=torch.float32, device=adapter.torch_device,
        )
        model.eval()
        with torch.no_grad():
            predicted, _, _ = model(validation_static, validation_sequence)
        prediction = np.zeros_like(capability.prediction.prediction_eligible, dtype=np.float64)
        prediction[rows, columns] = predicted.detach().cpu().numpy().reshape(-1)
    else:
        from Models.minakawa_core import MinakawaTorchGGAE

        rows, columns = np.where(capability.prediction.prediction_eligible)
        spec = adapter._spec(config)
        validation_batch = adapter._batch(
            capability, len(capability.training.years), rows, columns,
            capability.prediction.state_before, spec, training=False,
        )
        model = MinakawaTorchGGAE(
            validation_batch["x"].shape[1], validation_batch["edge_attr"].shape[1], spec,
        ).to(adapter.torch_device)
        model.load_state_dict(state, strict=True)
        model.eval()
        with torch.no_grad():
            embedding = model.encode(
                validation_batch["x"], validation_batch["graph_edge_index"],
            )
            predicted = model.decode(
                embedding, validation_batch["pair_index"], validation_batch["edge_attr"],
            )
        prediction = np.zeros_like(capability.prediction.prediction_eligible, dtype=np.float64)
        prediction[rows, columns] = predicted.detach().cpu().numpy().reshape(-1)

    return _rolling_prediction_result(
        capability=capability, prediction=prediction, kwargs=kwargs,
        event_log=[f"resume {family}"], checkpoint_path=Path(kwargs["checkpoint_path"]),
    )


def _resume_random_forest_rolling_prediction(**kwargs: Any) -> Mapping[str, Any]:
    import numpy as np

    component = _component(kwargs["provider_payload"], "random_forest")
    features, capability, _ = _family_objects(component, "random_forest")
    checkpoint = _load_rolling_checkpoint(
        kwargs["checkpoint_path"], expected_sha256=kwargs.get("checkpoint_sha256"),
        expected_schema=kwargs.get("checkpoint_schema"),
    )
    state = checkpoint.get("state_dict")
    estimator = state.get("estimator") if isinstance(state, Mapping) else None
    if not callable(getattr(estimator, "predict", None)):
        raise ArtifactError("Random Forest rolling checkpoint lacks its estimator.")
    values = np.asarray(estimator.predict(features.rf_validation_x), dtype=np.float64)
    pairs = np.asarray(features.rf_validation_pairs, dtype=np.int64)
    rows, columns = np.where(capability.prediction.prediction_eligible)
    expected_pairs = set(zip(rows.astype(int), columns.astype(int)))
    actual_pairs = set(zip(pairs[:, 0].astype(int), pairs[:, 1].astype(int)))
    if actual_pairs != expected_pairs or len(actual_pairs) != len(pairs):
        raise ArtifactError("Random Forest resume validation pairs do not cover the inference universe.")
    if values.shape != (len(pairs),) or not np.all(np.isfinite(values)):
        raise ArtifactError("Random Forest resume produced non-finite predictions.")
    prediction = np.zeros_like(capability.prediction.prediction_eligible, dtype=np.float64)
    prediction[pairs[:, 0], pairs[:, 1]] = values
    return _rolling_prediction_result(
        capability=capability, prediction=prediction, kwargs=kwargs,
        event_log=["resume random_forest"], checkpoint_path=Path(kwargs["checkpoint_path"]),
    )


def _resume_surge_logistic_rolling_prediction(**kwargs: Any) -> Mapping[str, Any]:
    """Recreate classifier probabilities from a committed rolling checkpoint.

    Args:
        kwargs: Committed checkpoint metadata and fresh target-free provider data.

    Returns:
        Prediction artifact metadata with pair-aligned probabilities and decisions.

    Raises:
        ArtifactError: If the checkpoint or selected C differs from the rolling unit.
    """
    import numpy as np

    from Tuning.surge_logistic import PROBABILITY_THRESHOLD, predict_probabilities

    component = _component(kwargs["provider_payload"], "surge_logistic")
    features, capability, _ = _family_objects(component, "surge_logistic")
    checkpoint = _load_rolling_checkpoint(
        kwargs["checkpoint_path"], expected_sha256=kwargs.get("checkpoint_sha256"),
        expected_schema=kwargs.get("checkpoint_schema"),
    )
    expected_configuration = dict(kwargs["parameters"])
    if (
        checkpoint.get("family") != "surge_logistic"
        or checkpoint.get("condition") != kwargs.get("condition")
        or checkpoint.get("seed") is not None
        or int(checkpoint.get("target_year", -1)) != int(kwargs["validation_year"])
        or checkpoint.get("configuration") != expected_configuration
        or int(checkpoint.get("cutoff_year", -1)) != int(kwargs["train_cutoff_year"])
        or int(checkpoint.get("training_cutoff", -1)) != int(kwargs["train_cutoff_year"])
        or int(checkpoint.get("validation_year", -1)) != int(kwargs["validation_year"])
        or checkpoint.get("selected_config_name") != str(kwargs.get("selected_config_name", ""))
        or checkpoint.get("feature_names") != ["lag_log1p_flow"]
        or checkpoint.get("probability_threshold") != PROBABILITY_THRESHOLD
    ):
        raise ArtifactError("Surge logistic checkpoint differs from its selected rolling unit.")
    state = checkpoint.get("state_dict")
    if not isinstance(state, Mapping):
        raise ArtifactError("Surge logistic rolling checkpoint lacks its state mapping.")
    estimator = state.get("estimator")
    constant_class = state.get("constant_class")
    if estimator is not None and constant_class is not None:
        raise ArtifactError("Surge logistic checkpoint mixes a fitted and constant model.")
    probabilities = predict_probabilities(
        estimator, constant_class, features.rf_validation_x,
    )  # [M]
    pairs = np.asarray(features.rf_validation_pairs, dtype=np.int64)  # [M, 2]
    rows, columns = np.where(capability.prediction.prediction_eligible)
    expected_pairs = set(zip(rows.astype(int), columns.astype(int)))
    actual_pairs = set(zip(pairs[:, 0].astype(int), pairs[:, 1].astype(int)))
    if actual_pairs != expected_pairs or len(actual_pairs) != len(pairs):
        raise ArtifactError("Surge logistic resume pairs do not cover the inference universe.")
    if probabilities.shape != (len(pairs),):
        raise ArtifactError("Surge logistic resume probabilities are not pair-aligned.")
    decisions = probabilities >= PROBABILITY_THRESHOLD  # [M]
    artifact = _write_rolling_prediction(
        capability=capability,
        prediction=None,
        kwargs=kwargs,
        event_log=["resume surge_logistic"],
        prediction_kind="surge_probability",
        surge_probabilities=probabilities,
        predicted_surge=decisions,
    )
    if artifact is None:
        raise ArtifactError("Surge logistic resume requires a prediction-only destination.")
    return {**artifact, "checkpoint_path": Path(kwargs["checkpoint_path"])}


def _resume_gm_large_rolling_prediction(**kwargs: Any) -> Mapping[str, Any]:
    import numpy as np
    import pandas as pd
    from Comparison.io import joblib_load_checked
    from Comparison.trainers.gm_large import _design

    component = _component(kwargs["provider_payload"], "gm_large")
    _, capability, _ = _family_objects(component, "gm_large")
    checkpoint = joblib_load_checked(
        kwargs["checkpoint_path"], expected_sha256=kwargs.get("checkpoint_sha256"),
    )
    if not isinstance(checkpoint, Mapping) or checkpoint.get("schema_version") != "scientific_gm_large_rolling_checkpoint_v1":
        raise ArtifactError("GM-Large resume checkpoint schema is invalid.")
    estimator = checkpoint.get("estimator")
    design_columns = checkpoint.get("design_columns")
    if not callable(getattr(estimator, "predict", None)) or not isinstance(design_columns, list):
        raise ArtifactError("GM-Large resume checkpoint lacks its estimator design.")
    panel = pd.DataFrame(component["prediction_panel"])
    if panel.empty or panel["Year"].nunique() != 1 or int(panel["Year"].iloc[0]) != int(kwargs["validation_year"]):
        raise ArtifactError("GM-Large resume prediction panel is not target-year scoped.")
    design, _ = _design(panel)
    values = np.asarray(
        estimator.predict(design.reindex(columns=design_columns, fill_value=0.0).to_numpy(dtype=float)),
        dtype=np.float64,
    )
    rows = panel["Source_Index"].to_numpy(dtype=int)
    columns = panel["Destination_Index"].to_numpy(dtype=int)
    expected_rows, expected_columns = np.where(capability.prediction.prediction_eligible)
    if set(zip(rows, columns)) != set(zip(expected_rows, expected_columns)):
        raise ArtifactError("GM-Large resume panel does not cover the inference universe.")
    if values.shape != (len(panel),) or not np.all(np.isfinite(values)):
        raise ArtifactError("GM-Large resume produced non-finite predictions.")
    prediction = np.zeros_like(capability.prediction.prediction_eligible, dtype=np.float64)
    prediction[rows, columns] = values
    return _rolling_prediction_result(
        capability=capability, prediction=prediction, kwargs=kwargs,
        event_log=["resume gm_large"], checkpoint_path=Path(kwargs["checkpoint_path"]),
    )


def _resume_fusion_rolling_prediction(**kwargs: Any) -> Mapping[str, Any]:
    """Rebuild one rolling Fusion prediction from a concat checkpoint.

    Args:
        **kwargs: Managed-run context, selected parameters, and artifact paths.

    Returns:
        Prediction publication metadata for the resumed target year.

    Raises:
        ArtifactError: If checkpoint architecture, active towers or settings differ.
    """
    import numpy as np
    import torch
    from Training.fusion_trainer import FUSION_CHECKPOINT_SCHEMA
    from Training.tower_initialization import TowerInitialization
    from Tuning.adapters.fusion import FusionAdapter

    payloads = kwargs.get("provider_payloads")
    registry = kwargs.get("selection_registry")
    if not isinstance(payloads, Mapping) or not isinstance(registry, Mapping):
        raise ArtifactError("Fusion checkpoint-only resume requires paired payloads and selections.")
    fusion_payload = payloads.get("fusion")
    if not isinstance(fusion_payload, Mapping):
        raise ArtifactError("Fusion checkpoint-only resume lacks its provider payload.")
    component = _component(fusion_payload, "fusion")
    features, capability, _ = _family_objects(component, "fusion")
    checkpoint = _load_rolling_checkpoint(
        kwargs["checkpoint_path"], expected_sha256=kwargs.get("checkpoint_sha256"),
        expected_schema=kwargs.get("checkpoint_schema"),
    )
    full_state = checkpoint.get("state_dict")
    if not isinstance(full_state, Mapping) or not full_state:
        raise ArtifactError("Fusion rolling checkpoint lacks its state dictionary.")
    if (
        checkpoint.get("schema_version") != FUSION_CHECKPOINT_SCHEMA
        or checkpoint.get("architecture") != "plain_concatenation"
    ):
        raise ArtifactError("Fusion rolling checkpoint schema or architecture is incompatible.")
    condition_label = str(kwargs.get("condition") or "rolling")
    parent_condition = "rf_distill" if condition_label.startswith("rf_distill") else "rolling"
    knockout = None
    if "_knockout_" in condition_label:
        knockout = condition_label.split("_knockout_", 1)[1]
        if knockout not in KNOCKOUT_TOWERS:
            raise ArtifactError("Unknown Fusion representation knockout.")
    active_towers = tuple(
        family for family in ("tower_a", "tower_b", "tower_c")
        if family != knockout
    )
    if tuple(checkpoint.get("active_towers", ())) != active_towers:
        raise ArtifactError("Fusion checkpoint active tower set differs from the request.")
    selected, budgets = _selected_tower_contract(registry)
    tower_states: dict[str, dict[str, Any]] = {}
    for family in active_towers:
        prefix = f"{family}."
        tower_states[family] = {
            str(name)[len(prefix):]: value
            for name, value in full_state.items()
            if str(name).startswith(prefix)
        }
        if not tower_states[family]:
            raise ArtifactError(f"Fusion checkpoint lacks {family} state.")
    initialization = TowerInitialization.create(
        fold_id=str(capability.fold_id),
        train_cutoff_year=int(capability.train_end_year),
        seed=int(kwargs["seed"]),
        selected_configurations={family: selected[family] for family in active_towers},
        epoch_budgets={family: budgets[family] for family in active_towers},
        state_dicts=tower_states,
        structural_metadata={"source": "fusion_checkpoint_resume"},
        active_towers=active_towers,
    )
    checkpoint_config = checkpoint.get("configuration")
    if not isinstance(checkpoint_config, Mapping):
        raise ArtifactError("Fusion rolling checkpoint lacks its configuration.")
    config = dict(checkpoint_config)
    selected_config = dict(kwargs["parameters"])
    selected_config.pop("final_epoch_budget", None)
    if config != selected_config:
        raise ArtifactError("Fusion checkpoint configuration differs from the selected configuration.")
    if checkpoint.get("condition") != parent_condition or checkpoint.get("seed") != int(kwargs["seed"]):
        raise ArtifactError("Fusion checkpoint condition or seed identity differs from the request.")
    adapter = FusionAdapter(
        features, device=str(kwargs.get("device", "cpu")),
        tower_initialization=initialization,
    )
    model = adapter._new_model(config, parent_condition, knockout)
    expected_components = {name: True for name in model.fusion_state_components}
    if checkpoint.get("components") != expected_components:
        raise ArtifactError("Fusion checkpoint component contract differs from the model.")
    if int(checkpoint.get("head_input_dim", -1)) != model.head_input_dim:
        raise ArtifactError("Fusion checkpoint head geometry differs from the model.")
    model.load_state_dict(full_state, strict=True)
    validation = adapter._materialize_samples(capability, model, validation=True)
    selected_rows = np.arange(len(validation["true_log"]), dtype=np.int64)
    validation_features, validation_targets = adapter._tensor_batch(validation, selected_rows)
    model.eval()
    with torch.no_grad():
        predicted, _ = model(validation_features)
    prediction = np.zeros_like(capability.prediction.prediction_eligible, dtype=np.float64)
    prediction[
        validation["source_idx"].astype(int), validation["destination_idx"].astype(int)
    ] = (
        predicted.detach().cpu().numpy().reshape(-1)
        + validation_targets["reference"].detach().cpu().numpy().reshape(-1)
    )
    return _rolling_prediction_result(
        capability=capability, prediction=prediction, kwargs=kwargs,
        event_log=["resume fusion"], checkpoint_path=Path(kwargs["checkpoint_path"]),
    )


def resume_repository_rolling_prediction(
    *, record: Mapping[str, Any], **kwargs: Any,
) -> Mapping[str, Any]:
    """Infer one committed model-year from its immutable checkpoint only."""
    family = str(kwargs["family"])
    merged = {**kwargs, **{
        "checkpoint_sha256": record.get("checkpoint_sha256"),
        "checkpoint_schema": record.get("checkpoint_schema"),
    }}
    if family == "deterministic_baselines":
        return _rolling_deterministic_result(**merged)
    if family == "random_forest":
        return _resume_random_forest_rolling_prediction(**merged)
    if family == "surge_logistic":
        return _resume_surge_logistic_rolling_prediction(**merged)
    if family == "gm_large":
        return _resume_gm_large_rolling_prediction(**merged)
    if family == "fusion":
        return _resume_fusion_rolling_prediction(**merged)
    return _resume_neural_rolling_prediction(**merged)


def score_repository_rolling_prediction(
    *, prediction_only_path: Path | str, prediction_path: Path | str,
    scoring_view: Any, expected: Mapping[str, Any],
    prediction_artifact_sha256: str | None = None,
    event_log: list[str] | None = None,
) -> Mapping[str, Any]:
    """Score one committed prediction without rebuilding provider state."""
    frame = read_prediction_only_frame(
        prediction_only_path,
        expected_sha256=prediction_artifact_sha256,
        expected=expected,
    )
    events = list(event_log or [])
    if "cohort_prediction_barrier" not in events:
        events.append("cohort_prediction_barrier")
    if "target_truth_opened" not in events:
        events.append("target_truth_opened")
    scored = _score_prediction_ledger(
        prediction_frame=frame, scoring_view=scoring_view, event_log=events,
    )
    from Comparison.io import atomic_parquet_write
    destination = Path(prediction_path)
    digest = atomic_parquet_write(destination, scored)
    return {
        "prediction_path": destination,
        "scored_artifact_sha256": digest,
        "event_log": events,
    }


def _rolling_family_result(**kwargs: Any) -> Mapping[str, Any]:
    """Fit a selected non-Fusion family and retain its selected trajectory state."""
    import torch
    from Scientific_Protocol.methodology_artifacts import CandidateInfeasible
    from Tuning.trajectory import run_fixed_budget_fit

    family = str(kwargs["family"])
    component = _component(kwargs["provider_payload"], family)
    features, capability, scorer = _family_objects(component, family)
    selected = dict(kwargs["parameters"])
    final_epoch = selected.pop("final_epoch_budget", None)
    if final_epoch is None:
        raise ArtifactError("Rolling selected final epoch budget is missing.")
    if int(final_epoch) < 1 or int(final_epoch) != final_epoch:
        raise ArtifactError("Rolling selected epoch budget must be positive.")
    adapter = _adapter_for(family, features, device=str(kwargs.get("device", "cpu")))
    try:
        result = run_fixed_budget_fit(
            adapter, capability, config=selected, model_seed=int(kwargs["seed"]),
            epoch_budget=int(final_epoch),
            enforce_plan1_seed=False,
        )
    except CandidateInfeasible as exc:
        # A numerically infeasible target remains a terminal scientific outcome;
        # the rolling engine records it and proceeds with later target years.
        from Evaluation.rolling import NumericalDivergence

        raise NumericalDivergence(str(exc)) from exc
    if int(getattr(scorer, "reveal_count", 0)) != 0:
        raise ArtifactError(f"Outer {family} fit opened target truth before prediction.")
    state = result.checkpoint_state
    prediction = result.prediction
    event_log = [f"fit {family}"]
    checkpoint_path = Path(kwargs["checkpoint_path"])
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": dict(state)}, checkpoint_path)
    prediction_path = Path(kwargs["prediction_path"])
    prediction_artifact = _write_rolling_prediction(
        capability=capability, prediction=prediction, kwargs=kwargs,
        event_log=event_log,
    )
    if prediction_artifact is None:
        # Compatibility-only path for direct historical fixture calls.
        ledger = _rolling_ledger(
            capability=capability, scoring=component["scoring"], prediction=prediction,
            event_log=event_log,
        )
        prediction_path.parent.mkdir(parents=True, exist_ok=True)
        ledger.to_parquet(prediction_path, index=False)
    dimensions = {
        str(name): list(value.shape)
        for name, value in state.items() if hasattr(value, "shape")
    }
    result_value = {
        "checkpoint_path": checkpoint_path,
        "tensor_dimensions": dimensions,
        "fit_cutoff_year": int(kwargs["train_cutoff_year"]),
        "fresh_fit": True,
        "fresh_components": [family],
        "event_log": event_log,
    }
    if prediction_artifact is None:
        result_value["prediction_path"] = prediction_path
    else:
        result_value.update(prediction_artifact)
    return result_value


def _rolling_random_forest_result(**kwargs: Any) -> Mapping[str, Any]:
    """Fit one cutoff-local RF unit under the null epoch-budget contract."""
    import io
    import numpy as np
    import torch
    from Scientific_Protocol.artifacts import atomic_write_bytes
    from Tuning.tuners.rf import build_estimator

    family = str(kwargs["family"])
    if family != "random_forest":
        raise ArtifactError("The dedicated rolling RF runner received another family.")
    component = _component(kwargs["provider_payload"], family)
    features, capability, scorer = _family_objects(component, family)
    selected = dict(kwargs["parameters"])
    final_epoch = selected.pop("final_epoch_budget", None)
    if final_epoch is not None:
        raise ArtifactError("Random Forest rolling does not accept an epoch budget.")
    seed = kwargs.get("seed")
    if seed is None:
        raise ArtifactError("Random Forest rolling requires an outer model seed.")
    random_state = int(seed)

    train_x = np.asarray(features.rf_train_x, dtype=np.float64)
    train_y = np.asarray(features.rf_train_y, dtype=np.float64)
    train_years = np.asarray(features.rf_train_years, dtype=np.int64)
    validation_x = np.asarray(features.rf_validation_x, dtype=np.float64)
    validation_pairs = np.asarray(features.rf_validation_pairs, dtype=np.int64)
    if (
        train_x.ndim != 2
        or train_y.ndim != 1
        or train_years.ndim != 1
        or len(train_x) != len(train_y)
        or len(train_y) != len(train_years)
        or len(train_x) < 1
        or not np.all(np.isfinite(train_x))
        or not np.all(np.isfinite(train_y))
        or validation_x.ndim != 2
        or validation_pairs.ndim != 2
        or validation_pairs.shape[1] != 2
        or len(validation_x) != len(validation_pairs)
        or len(validation_pairs) < 1
        or not np.all(np.isfinite(validation_x))
    ):
        raise ArtifactError("Random Forest rolling arrays are malformed or non-finite.")
    cutoff_year = int(kwargs["train_cutoff_year"])
    validation_year = int(kwargs["validation_year"])
    if np.any(train_years > cutoff_year) or np.any(train_years >= validation_year):
        raise ArtifactError("Random Forest rolling training rows cross the causal cutoff.")
    if np.any(validation_pairs < 0) or np.any(
        validation_pairs >= int(len(capability.prediction.node_labels))
    ):
        raise ArtifactError("Random Forest rolling validation pairs are out of bounds.")
    expected_pairs = {
        (int(source), int(destination))
        for source, destination in np.argwhere(
            capability.prediction.prediction_eligible
        )
    }
    actual_pairs = [
        (int(source), int(destination))
        for source, destination in validation_pairs
    ]
    if len(set(actual_pairs)) != len(actual_pairs) or set(actual_pairs) != expected_pairs:
        raise ArtifactError(
            "Random Forest rolling validation pairs do not exactly cover the inference universe."
        )

    estimator = build_estimator(selected, random_state=random_state, n_jobs=1)
    estimator.fit(train_x, train_y)
    predicted_values = np.asarray(estimator.predict(validation_x), dtype=np.float64)
    if predicted_values.shape != (len(validation_pairs),) or not np.all(
        np.isfinite(predicted_values)
    ):
        raise CandidateInfeasible("Random Forest produced non-finite inference predictions.")
    prediction = np.zeros_like(
        capability.prediction.prediction_eligible, dtype=np.float64
    )
    prediction[validation_pairs[:, 0], validation_pairs[:, 1]] = predicted_values
    if not np.all(
        np.isfinite(prediction[capability.prediction.prediction_eligible])
    ):
        raise CandidateInfeasible(
            "Random Forest produced non-finite required log predictions."
        )
    if int(getattr(scorer, "reveal_count", 0)) != 0:
        raise ArtifactError("Outer Random Forest fit opened target truth before prediction.")

    event_log = ["fit random_forest"]
    checkpoint_path = Path(kwargs["checkpoint_path"])
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "schema_version": "methodology_v2_random_forest_rolling_checkpoint_v1",
        "family": "random_forest",
        "condition": kwargs.get("condition"),
        "seed": random_state,
        "random_state": random_state,
        "final_epoch_budget": None,
        "training_cutoff": cutoff_year,
        "cutoff_year": cutoff_year,
        "validation_year": validation_year,
        "target_year": validation_year,
        "selected_config_name": str(kwargs.get("selected_config_name", "")),
        "configuration": dict(selected),
        "feature_names": ["lag_log1p_flow"],
        "estimator_type": type(estimator).__name__,
        "components": {
            "estimator": True,
            "structural_metadata": True,
        },
        "state_dict": {"estimator": estimator},
        "structural_metadata": {
            "feature_count": int(train_x.shape[1]),
            "train_row_count": int(len(train_x)),
            "train_year_min": int(np.min(train_years)),
            "train_year_max": int(np.max(train_years)),
            "validation_row_count": int(len(validation_pairs)),
            "causal_train_year_max": int(np.max(train_years)),
        },
    }
    buffer = io.BytesIO()
    torch.save(checkpoint, buffer)
    atomic_write_bytes(checkpoint_path, buffer.getvalue())

    prediction_path = Path(kwargs["prediction_path"])
    prediction_artifact = _write_rolling_prediction(
        capability=capability, prediction=prediction, kwargs=kwargs,
        event_log=event_log,
    )
    if prediction_artifact is None:
        # Compatibility-only path for direct historical fixture calls.
        ledger = _rolling_ledger(
            capability=capability, scoring=component["scoring"],
            prediction=prediction, event_log=event_log,
        )
        prediction_path.parent.mkdir(parents=True, exist_ok=True)
        ledger.to_parquet(prediction_path, index=False)
    result_value = {
        "checkpoint_path": checkpoint_path,
        "tensor_dimensions": {},
        "checkpoint_schema": checkpoint["schema_version"],
        "checkpoint_components": checkpoint["components"],
        "fit_cutoff_year": cutoff_year,
        "fresh_fit": True,
        "fresh_components": ["random_forest"],
        "event_log": event_log,
        "random_state": random_state,
        "final_epoch_budget": None,
        "estimator_type": checkpoint["estimator_type"],
    }
    if prediction_artifact is None:
        result_value["prediction_path"] = prediction_path
    else:
        result_value.update(prediction_artifact)
    return result_value


def _rolling_surge_logistic_result(**kwargs: Any) -> Mapping[str, Any]:
    """Fit one deterministic class-balanced annual surge classifier.

    Args:
        kwargs: Selected C, causal feature payload, paths, and rolling identity.

    Returns:
        Checkpoint and prediction-only artifact metadata for the surge model.

    Raises:
        ArtifactError: If feature pairs or cutoff boundaries are malformed.
    """
    import io
    import numpy as np
    import torch

    from Scientific_Protocol.artifacts import atomic_write_bytes
    from Tuning.surge_logistic import (
        PROBABILITY_THRESHOLD, fit_classifier, predict_probabilities, surge_labels,
    )

    component = _component(kwargs["provider_payload"], "surge_logistic")
    features, capability, scorer = _family_objects(component, "surge_logistic")
    configuration = dict(kwargs["parameters"])
    if set(configuration) != {"C"}:
        raise ArtifactError("Surge logistic rolling configuration must contain only C.")
    if kwargs.get("seed") is not None:
        raise ArtifactError("Surge logistic rolling fit must be seed invariant.")
    regularization = float(configuration["C"])
    train_x = np.asarray(features.rf_train_x, dtype=np.float64)  # [N, 1]
    train_years = np.asarray(features.rf_train_years, dtype=np.int64)  # [N]
    validation_x = np.asarray(features.rf_validation_x, dtype=np.float64)  # [M, 1]
    pairs = np.asarray(features.rf_validation_pairs, dtype=np.int64)  # [M, 2]
    cutoff_year = int(kwargs["train_cutoff_year"])
    validation_year = int(kwargs["validation_year"])
    if (
        train_x.ndim != 2 or train_x.shape[1] != 1
        or len(train_x) != len(features.rf_train_y) or len(train_x) != len(train_years)
        or not len(train_x) or not np.all(np.isfinite(train_x))
        or validation_x.ndim != 2 or validation_x.shape[1] != 1
        or pairs.ndim != 2 or pairs.shape[1] != 2
        or len(validation_x) != len(pairs) or not len(pairs)
        or not np.all(np.isfinite(validation_x))
        or np.any(train_years > cutoff_year) or np.any(train_years >= validation_year)
    ):
        raise ArtifactError("Surge logistic rolling features violate the causal data contract.")
    train_y = surge_labels(features.rf_train_y, train_x[:, 0])  # [N]
    rows, columns = np.where(capability.prediction.prediction_eligible)
    expected_pairs = set(zip(rows.astype(int), columns.astype(int)))
    actual_pairs = set(zip(pairs[:, 0].astype(int), pairs[:, 1].astype(int)))
    if actual_pairs != expected_pairs or len(actual_pairs) != len(pairs):
        raise ArtifactError("Surge logistic rolling pairs do not cover the inference universe.")
    estimator, constant_class = fit_classifier(
        train_x, train_y, regularization=regularization,
    )
    probabilities = predict_probabilities(estimator, constant_class, validation_x)  # [M]
    decisions = probabilities >= PROBABILITY_THRESHOLD  # [M]
    if int(getattr(scorer, "reveal_count", 0)) != 0:
        raise ArtifactError("Outer surge logistic fit opened target truth before prediction.")

    checkpoint_path = Path(kwargs["checkpoint_path"])
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "schema_version": "methodology_v2_surge_logistic_rolling_checkpoint_v1",
        "family": "surge_logistic",
        "condition": kwargs.get("condition"),
        "seed": None,
        "training_cutoff": cutoff_year,
        "cutoff_year": cutoff_year,
        "validation_year": validation_year,
        "target_year": validation_year,
        "selected_config_name": str(kwargs.get("selected_config_name", "")),
        "configuration": configuration,
        "feature_names": ["lag_log1p_flow"],
        "event_definition": "target_log - previous_log > 0.35",
        "probability_threshold": PROBABILITY_THRESHOLD,
        "estimator_type": type(estimator).__name__ if estimator is not None else "constant_class",
        "state_dict": {"estimator": estimator, "constant_class": constant_class},
        "components": {"estimator_or_constant": True},
        "structural_metadata": {
            "feature_count": int(train_x.shape[1]),
            "train_row_count": int(len(train_x)),
            "train_year_min": int(np.min(train_years)),
            "train_year_max": int(np.max(train_years)),
            "validation_row_count": int(len(pairs)),
            "causal_train_year_max": int(np.max(train_years)),
        },
    }
    buffer = io.BytesIO()
    torch.save(checkpoint, buffer)
    atomic_write_bytes(checkpoint_path, buffer.getvalue())
    event_log = ["fit surge_logistic"]
    artifact = _write_rolling_prediction(
        capability=capability,
        prediction=None,
        kwargs=kwargs,
        event_log=event_log,
        prediction_kind="surge_probability",
        surge_probabilities=probabilities,
        predicted_surge=decisions,
    )
    if artifact is None:
        raise ArtifactError("Surge logistic fit requires a prediction-only destination.")
    return {
        **artifact,
        "checkpoint_path": checkpoint_path,
        "checkpoint_schema": checkpoint["schema_version"],
        "checkpoint_components": {"estimator_or_constant": True},
        "fresh_fit": True,
        "fresh_components": ["surge_logistic"],
        "fit_cutoff_year": cutoff_year,
        "random_state": None,
        "final_epoch_budget": None,
        "estimator_type": checkpoint["estimator_type"],
    }


def _rolling_fusion_result(**kwargs: Any) -> Mapping[str, Any]:
    """Fit and score one target-local concatenation Fusion trajectory.

    Args:
        **kwargs: Managed-run context, selected parameters and artifact paths.

    Returns:
        Saved checkpoint and prediction artifact metadata.

    Raises:
        ArtifactError: If inputs, selections or model topology are incompatible.
        NumericalDivergence: If the fit becomes numerically infeasible.
    """
    import numpy as np
    import torch
    from Training.deterministic_runtime import configure_torch_runtime
    from Training.fusion_trainer import (
        FUSION_CHECKPOINT_SCHEMA, FusionTrainer, save_fusion_checkpoint,
    )
    from Tuning.adapters.fusion import FusionAdapter
    from Training.tower_initialization_builder import build_tower_initialization
    from Training.tower_initialization import validate_tower_initialization
    from Evaluation.rolling import NumericalDivergence

    # 1. Resolve active tower initialization and condition-specific training rows.
    payloads = kwargs.get("provider_payloads")
    if not isinstance(payloads, Mapping):
        raise ArtifactError("Fusion rolling requires family-specific provider payloads.")
    condition_label = str(kwargs.get("condition") or "rolling")
    parent_condition = "rf_distill" if condition_label.startswith("rf_distill") else "rolling"
    knockout = None
    if "_knockout_" in condition_label:
        knockout = condition_label.split("_knockout_", 1)[1]
        if knockout not in KNOCKOUT_TOWERS:
            raise ArtifactError("Unknown Fusion representation knockout.")
    active_towers = tuple(
        family for family in ("tower_a", "tower_b", "tower_c")
        if family != knockout
    )
    missing_payloads = sorted(
        set(("fusion", *active_towers, "random_forest"))
        - set(payloads)
    )
    if missing_payloads:
        raise ArtifactError(f"Fusion rolling payloads lack required families: {missing_payloads}.")
    device_name = str(kwargs.get("device", "cpu"))
    configure_torch_runtime(
        deterministic=True,
        require_cuda_workspace=device_name.startswith("cuda:"),
    )
    fusion_payload = payloads.get("fusion")
    if not isinstance(fusion_payload, Mapping):
        raise ArtifactError("Fusion rolling lacks fusion provider payload.")
    component = _component(fusion_payload, "fusion")
    features, capability, scorer = _family_objects(component, "fusion")
    registry = kwargs.get("selection_registry")
    if not isinstance(registry, Mapping):
        raise ArtifactError("Fusion rolling requires canonical selection registry.")
    seed = int(kwargs["seed"])
    event_log: list[str] = []
    initialization = build_tower_initialization(
        provider_payloads=payloads, selection_registry=registry,
        fold_id=str(capability.fold_id), train_cutoff_year=int(capability.train_end_year),
        seed=seed, device=str(kwargs.get("device", "cpu")), event_log=event_log,
        representation_knockout=knockout,
    )
    validate_tower_initialization(initialization, expected_seed=seed)
    selections = registry.get("selections", {})
    rf_parameters = _selected_rf_configuration(registry)
    teacher = _teacher_for_component(
        _component(payloads["random_forest"], "random_forest"),
        selected_rf_configuration=rf_parameters,
        target_year=int(capability.validation_year),
    )
    parameters = dict(kwargs["parameters"])
    post_budget = parameters.pop("final_epoch_budget", None)
    if post_budget is None:
        record = selections.get(f"fusion:{parent_condition}", selections.get(parent_condition, {}))
        post_budget = record.get("final_epoch_budget") if isinstance(record, Mapping) else None
    if post_budget is None or int(post_budget) < 1:
        raise ArtifactError("Selected Fusion post-burn-in epoch budget is missing.")
    adapter = FusionAdapter(
        features, device=str(kwargs.get("device", "cpu")),
        tower_initialization=initialization,
        causal_rf_teacher_data=teacher,
        selected_rf_configuration=rf_parameters,
    )
    training = adapter._materialize_samples(
        capability, adapter._new_model(parameters, parent_condition, knockout), validation=False,
    )
    validation = adapter._materialize_samples(
        capability, adapter._new_model(parameters, parent_condition, knockout), validation=True,
    )
    selected = np.arange(len(training["true_log"]), dtype=np.int64)
    train_features, train_targets = adapter._tensor_batch(
        training, selected, active_towers=initialization.active_towers,
    )
    train_batch = {**train_features, **train_targets}
    if parent_condition == "rf_distill":
        residual, available = adapter._teacher_targets(training)
        train_batch["teacher_residual"] = residual
        train_batch["teacher_available"] = available
    trainer = FusionTrainer(
        lambda candidate, condition, representation_knockout=None: adapter._new_model(
            candidate, condition, representation_knockout
        ),
        device=str(kwargs.get("device", "cpu")),
    )
    total_epochs = int(parameters["burn_in_epochs"]) + int(post_budget)
    initialization_pair = trainer.build_paired_initialization(
        parameters, seed=seed, sample_count=len(training["true_log"]),
        total_epochs=total_epochs, representation_knockout=knockout,
    )
    try:
        result = trainer.fit(
            config=parameters, condition=parent_condition, train_batches=train_batch,
            validation_batches=None, seed=seed, post_burn_in_epochs=int(post_budget),
            checkpoint_epochs=(int(post_budget),), initialization=initialization_pair,
            representation_knockout=knockout,
        )
    except (CandidateInfeasible, NumericalDivergence) as exc:
        raise NumericalDivergence(str(exc)) from exc
    if int(getattr(scorer, "reveal_count", 0)) != 0:
        raise ArtifactError("Fusion fit opened target truth before prediction.")
    event_log.append("fit fusion")
    state = result.checkpoints.get(int(post_budget))
    if not isinstance(state, Mapping):
        raise ArtifactError("Fresh Fusion fit did not retain selected checkpoint state.")
    model = trainer.new_model(parameters, parent_condition, knockout)
    model.load_state_dict(state, strict=True)
    validation_indices = np.arange(len(validation["true_log"]), dtype=np.int64)
    validation_features, validation_targets = adapter._tensor_batch(
        validation, validation_indices, active_towers=initialization.active_towers,
    )
    # 2. Score before revealing the target and rebuild the prediction matrix.
    with torch.no_grad():
        predicted, _ = model(validation_features)  # [batch_size, 1]
    matrix = np.zeros_like(capability.prediction.prediction_eligible, dtype=np.float64)  # [source_count, destination_count]
    matrix[validation["source_idx"].astype(int), validation["destination_idx"].astype(int)] = (
        predicted.detach().cpu().numpy().reshape(-1)
        + validation_targets["reference"].detach().cpu().numpy()
    )
    checkpoint_path = Path(kwargs["checkpoint_path"])
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    save_fusion_checkpoint(checkpoint_path, result.checkpoint(
        target_year=int(kwargs["validation_year"]), cutoff_year=int(kwargs["train_cutoff_year"]),
        selected_config_name=f"fusion_{parent_condition}",
        configuration=parameters,
    ))
    prediction_path = Path(kwargs["prediction_path"])
    prediction_artifact = _write_rolling_prediction(
        capability=capability, prediction=matrix, kwargs=kwargs,
        event_log=event_log,
    )
    if prediction_artifact is None:
        # Compatibility-only path for direct historical fixture calls.
        ledger = _rolling_ledger(
            capability=capability, scoring=component["scoring"], prediction=matrix,
            event_log=event_log,
        )
        prediction_path.parent.mkdir(parents=True, exist_ok=True)
        ledger.to_parquet(prediction_path, index=False)
    # 3. Publish the exact active checkpoint contract with the prediction.
    result_value = {
        "checkpoint_path": checkpoint_path,
        "tensor_dimensions": {str(name): list(value.shape) for name, value in state.items() if hasattr(value, "shape")},
        "checkpoint_schema": FUSION_CHECKPOINT_SCHEMA,
        "checkpoint_components": {
            name: True for name in model.fusion_state_components
        },
        "architecture": "plain_concatenation",
        "active_towers": list(model.active_towers),
        "head_input_dim": int(model.head_input_dim),
        "tensor_dtypes": {str(name): str(value.dtype) for name, value in state.items() if hasattr(value, "dtype")},
        "fit_cutoff_year": int(kwargs["train_cutoff_year"]),
        "fresh_fit": True,
        "fresh_components": [*model.active_towers, "fusion"],
        "event_log": event_log,
    }
    if prediction_artifact is None:
        result_value["prediction_path"] = prediction_path
    else:
        result_value.update(prediction_artifact)
    return result_value


def _rolling_deterministic_result(**kwargs: Any) -> Mapping[str, Any]:
    """Evaluate a frozen baseline rule from the provider's causal state array."""
    import numpy as np
    import pandas as pd
    from Evaluation.contracts import AdapterCapability, ModelDescriptor, PredictionRequest
    from Evaluation.deterministic_baselines import (
        DeterministicBaselineAdapter, baseline_descriptor_entries, build_baseline_spec,
    )

    component = _component(kwargs["provider_payload"], "deterministic_baselines")
    condition = str(kwargs["parameters"].get("condition", kwargs.get("condition", "")))
    # The rolling roster passes the rule name as the selected configuration key.
    if not condition:
        condition = str(kwargs.get("baseline", ""))
    entries = {
        str(entry["condition"]): entry
        for entry in baseline_descriptor_entries(build_baseline_spec())
    }
    if condition not in entries:
        raise ArtifactError(f"Unknown deterministic rolling condition {condition!r}.")
    features, capability, _ = _family_objects(component, "deterministic_baselines")
    history = np.asarray(component["state_history"], dtype=np.float64)
    if history.ndim != 3 or history.shape[1:] != capability.prediction.prediction_eligible.shape:
        raise ArtifactError("Deterministic provider state history is not shape-aligned.")
    if not np.all(np.isfinite(history)) or np.any(history < 0):
        raise ArtifactError("Deterministic provider state history must be finite and non-negative.")
    rows, columns = np.where(capability.prediction.prediction_eligible)
    descriptor = ModelDescriptor.from_registry_entry(entries[condition])
    adapter = DeterministicBaselineAdapter(
        descriptor,
        AdapterCapability(
            calendar=tuple(int(year) for year in features.years),
            node_labels=tuple(str(label) for label in capability.prediction.node_labels),
            prediction_mask=np.asarray(capability.prediction.prediction_eligible, dtype=bool),
            graph_structure_mask=np.asarray(capability.prediction.prediction_eligible, dtype=bool),
        ),
    )
    output = adapter.predict(PredictionRequest(
        target_index=len(history), target_year=int(kwargs["validation_year"]),
        source_indices=rows, destination_indices=columns, state_before=history,
    ))
    prediction = np.zeros_like(capability.prediction.state_before, dtype=np.float64)
    prediction[rows, columns] = output.pred_log
    event_log = ["fit deterministic"]
    prediction_path = Path(kwargs["prediction_path"])
    prediction_artifact = _write_rolling_prediction(
        capability=capability, prediction=prediction, kwargs=kwargs,
        event_log=event_log,
    )
    if prediction_artifact is None:
        # Compatibility-only path for direct historical fixture calls.
        ledger = _rolling_ledger(
            capability=capability, scoring=component["scoring"], prediction=prediction,
            event_log=event_log,
        )
        prediction_path.parent.mkdir(parents=True, exist_ok=True)
        ledger.to_parquet(prediction_path, index=False)
    result_value = {
        "checkpoint_path": None,
        "tensor_dimensions": {},
        "fit_cutoff_year": int(kwargs["train_cutoff_year"]),
        "fresh_fit": True,
        "fresh_components": [],
        "event_log": event_log,
    }
    if prediction_artifact is None:
        result_value["prediction_path"] = prediction_path
    else:
        result_value.update(prediction_artifact)
    return result_value


def _rolling_gm_large_result(**kwargs: Any) -> Mapping[str, Any]:
    """Fit one fresh, deterministic GM-Large model for one target year."""
    import numpy as np
    import pandas as pd
    from sklearn.linear_model import LinearRegression
    from Comparison.io import atomic_joblib_dump
    from Comparison.trainers.gm_large import _design

    component = _component(kwargs["provider_payload"], "gm_large")
    _validate_component_schema(component, "gm_large")
    training = pd.DataFrame(component["training_panel"])
    prediction_panel = pd.DataFrame(component["prediction_panel"])
    if training.empty or prediction_panel.empty:
        raise ArtifactError("GM-Large provider payload lacks non-empty train/prediction panels.")
    if int(prediction_panel["Year"].nunique()) != 1 or int(prediction_panel["Year"].iloc[0]) != int(kwargs["validation_year"]):
        raise ArtifactError("GM-Large prediction panel is not target-year scoped.")
    if "True_Log" not in training or not np.all(np.isfinite(training["True_Log"].to_numpy(dtype=float))):
        raise ArtifactError("GM-Large training truth is missing or non-finite.")
    train_design, design_columns = _design(training)
    prediction_design, _ = _design(prediction_panel)
    prediction_design = prediction_design.reindex(columns=design_columns, fill_value=0.0)
    estimator = LinearRegression()
    estimator.fit(train_design.to_numpy(dtype=float), training["True_Log"].to_numpy(dtype=float))
    predicted_values = np.asarray(estimator.predict(prediction_design.to_numpy(dtype=float)), dtype=np.float64)
    if not np.all(np.isfinite(predicted_values)):
        from Evaluation.rolling import NumericalDivergence
        raise NumericalDivergence("GM-Large produced a non-finite raw log prediction.")
    capability = _family_objects(component, "gm_large")[1]
    prediction = np.zeros_like(capability.prediction.prediction_eligible, dtype=np.float64)
    rows = prediction_panel["Source_Index"].to_numpy(dtype=int)
    columns = prediction_panel["Destination_Index"].to_numpy(dtype=int)
    prediction[rows, columns] = predicted_values
    event_log = ["fit gm_large"]
    checkpoint_path = Path(kwargs["checkpoint_path"])
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_joblib_dump(checkpoint_path, {
        "schema_version": "scientific_gm_large_rolling_checkpoint_v1",
        "family": "gm_large", "condition": "comparison", "seed": None,
        "seed_invariant": True, "feature_lag": 1,
        "design_columns": design_columns, "estimator": estimator,
        "no_prediction_clipping": True,
        "training_target_year_max": int(training["Year"].max()),
        "validation_year": int(kwargs["validation_year"]),
    })
    prediction_path = Path(kwargs["prediction_path"])
    prediction_artifact = _write_rolling_prediction(
        capability=capability, prediction=prediction, kwargs=kwargs,
        event_log=event_log,
    )
    if prediction_artifact is None:
        # Compatibility-only path for direct historical fixture calls.
        ledger = _rolling_ledger(
            capability=capability, scoring=component["scoring"], prediction=prediction,
            event_log=event_log,
        )
        prediction_path.parent.mkdir(parents=True, exist_ok=True)
        ledger.to_parquet(prediction_path, index=False)
    result_value = {
        "checkpoint_path": checkpoint_path,
        "tensor_dimensions": {}, "fit_cutoff_year": int(kwargs["train_cutoff_year"]),
        "checkpoint_schema": "scientific_gm_large_rolling_checkpoint_v1",
        "checkpoint_components": {"estimator": True, "structural_metadata": True},
        "fresh_fit": True, "fresh_components": ["gm_large"],
        "seed_invariant": True, "no_prediction_clipping": True,
        "event_log": event_log,
    }
    if prediction_artifact is None:
        result_value["prediction_path"] = prediction_path
    else:
        result_value.update(prediction_artifact)
    return result_value


def run_repository_rolling(**kwargs: Any) -> Mapping[str, Any]:
    """Run one selected rolling unit from a sealed cutoff payload.

    This is intentionally a closed dispatch table: providers supply data only,
    and no callback, model factory, or runner object can enter this boundary.
    Families whose provider payload has not published the required fold data fail
    at that payload boundary rather than being silently skipped.
    """
    allowed = {
        "family", "provider_payload", "parameters", "seed", "condition",
        "train_cutoff_year", "validation_year", "checkpoint_path",
        "prediction_path", "prediction_only_path", "device", "provider_payloads", "selection_registry",
        "selected_config_name",
    }
    unexpected = sorted(set(kwargs) - allowed)
    if unexpected:
        raise ArtifactError(
            "Repository rolling does not accept runner callbacks or extra dispatch "
            f"arguments: {unexpected}."
        )
    required = {
        "family", "provider_payload", "parameters", "seed", "train_cutoff_year",
        "validation_year", "checkpoint_path", "prediction_path", "prediction_only_path",
    }
    missing = sorted(key for key in required if key not in kwargs)
    if missing:
        raise ArtifactError(f"Repository rolling dispatch lacks arguments: {missing}.")
    family = str(kwargs["family"])
    if family not in (*HPO_FAMILIES, "gm_large", "deterministic_baselines"):
        raise ArtifactError(f"No repository rolling dispatcher is registered for {family}.")
    payload = kwargs.get("provider_payload")
    if not isinstance(payload, Mapping):
        raise ArtifactError("Repository rolling requires a validated provider payload.")
    component = _component(payload, family)
    _validate_component_schema(component, family)
    if family == "fusion":
        return _rolling_fusion_result(**kwargs)
    if component.get("status") not in {None, "ready"}:
        raise ArtifactError(
            f"{family} rolling payload is unavailable: {component.get('status')}."
        )
    if family == "deterministic_baselines":
        return _rolling_deterministic_result(**kwargs)
    if family == "gm_large":
        return _rolling_gm_large_result(**kwargs)
    if family == "random_forest":
        return _rolling_random_forest_result(**kwargs)
    if family == "surge_logistic":
        return _rolling_surge_logistic_result(**kwargs)
    return _rolling_family_result(**kwargs)
