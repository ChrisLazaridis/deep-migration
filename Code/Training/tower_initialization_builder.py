"""Build actual TowerInitialization objects from selected HPO records."""
from __future__ import annotations

from typing import Any, Mapping

from Scientific_Protocol.methodology_artifacts import ArtifactError
from Tuning.runners import _adapter_for, _component, _family_objects
from Tuning.trajectory import run_fixed_budget_fit
from Training.tower_initialization import TowerInitialization


def _selection(registry: Mapping[str, Any], family: str) -> Mapping[str, Any]:
    selections = registry.get("selections", registry)
    value = selections.get(family) if isinstance(selections, Mapping) else None
    if not isinstance(value, Mapping):
        raise ArtifactError(f"Canonical selection registry lacks {family}.")
    if value.get("completion_status", "selected") not in {"selected", "completed"}:
        raise ArtifactError(f"Canonical selection registry entry {family} is incomplete.")
    return value


def _payload_for_family(
    provider_payloads: Mapping[str, Mapping[str, Any]], family: str,
) -> Mapping[str, Any]:
    payload = provider_payloads.get(family)
    if isinstance(payload, Mapping):
        return payload
    fusion = provider_payloads.get("fusion")
    if isinstance(fusion, Mapping):
        components = fusion.get("components")
        if isinstance(components, Mapping) and family in components:
            return {
                **fusion,
                "family": family,
                "required_sources": fusion.get("required_sources", []),
                "components": {family: components[family]},
                "families": {family: fusion.get("families", {}).get(family, {})},
            }
    raise ArtifactError(f"Provider payloads lack selected {family} component.")


def build_tower_initialization(
    *,
    provider_payloads: Mapping[str, Mapping[str, Any]],
    selection_registry: Mapping[str, Any],
    fold_id: str,
    train_cutoff_year: int,
    seed: int,
    device: str = "cpu",
    event_log: list[str] | None = None,
    representation_knockout: str | None = None,
) -> TowerInitialization:
    """Pretrain only active Towers from scratch for one fold and seed.

    Args:
        provider_payloads: Target-free family payloads for tower pretraining.
        selection_registry: Selected tower settings and epoch budgets.
        fold_id: Current development or target-local fold identifier.
        train_cutoff_year: Last year included in pretraining features.
        seed: Shared initialization seed for active towers.
        device: Torch device used for pretraining.
        event_log: Optional list receiving completed active tower names.
        representation_knockout: Tower B or C to remove from this fit.

    Returns:
        A validated initialization containing only active tower states.

    Raises:
        ArtifactError: If selected settings or tower initialization are invalid.
    """
    # 1. Resolve the actual model inventory before loading or fitting any tower.
    if representation_knockout not in {None, "tower_b", "tower_c"}:
        raise ArtifactError("Unknown Fusion representation knockout.")
    active_towers = tuple(
        family for family in ("tower_a", "tower_b", "tower_c")
        if family != representation_knockout
    )
    configurations: dict[str, Mapping[str, Any]] = {}
    budgets: dict[str, int | None] = {}
    states: dict[str, Mapping[str, Any]] = {}
    effective_selection = selection_registry.get("effective_selection", {})
    source = (
        effective_selection.get("neural_selection_source", "hpo")
        if isinstance(effective_selection, Mapping) else "hpo"
    )
    metadata: dict[str, Any] = {
        "source": str(source),
        "fold_id": str(fold_id),
        "representation_knockout": representation_knockout,
        "active_towers": list(active_towers),
    }
    for family in active_towers:
        selected = _selection(selection_registry, family)
        parameters = selected.get("selected_parameters", selected.get("parameters"))
        if not isinstance(parameters, Mapping):
            raise ArtifactError(f"Selected {family} record lacks parameters.")
        budget_value = selected.get("final_epoch_budget")
        if budget_value is None:
            raise ArtifactError(f"Selected {family} final epoch budget is missing.")
        budget = int(budget_value)
        if budget < 1 or budget != budget_value:
            raise ArtifactError(f"Selected {family} final epoch budget is invalid.")
        payload = _payload_for_family(provider_payloads, family)
        component = _component(payload, family)
        features, capability, scorer = _family_objects(component, family)
        adapter = _adapter_for(family, features, device=device)
        result = run_fixed_budget_fit(
            adapter,
            capability,
            config=dict(parameters),
            model_seed=int(seed),
            epoch_budget=budget,
            enforce_plan1_seed=False,
        )
        if int(getattr(scorer, "reveal_count", 0)) != 0:
            raise ArtifactError(f"Tower {family} initialization opened target truth.")
        state = result.checkpoint_state
        if not isinstance(state, Mapping):
            raise ArtifactError(f"Selected {family} pretraining did not produce epoch {budget} state.")
        if event_log is not None:
            event_log.append(f"fit {family}")
        configurations[family] = dict(parameters)
        budgets[family] = budget
        states[family] = dict(state)
        metadata[f"{family}_feature_schema"] = {
            "years": list(features.years),
            "node_labels": list(capability.training.node_labels),
            "scope_mode": getattr(features, "scope_mode", "expanding"),
        }
    if event_log is not None:
        for family in active_towers:
            if f"fit {family}" not in event_log:
                raise ArtifactError(f"Tower initialization event log lacks fit {family}.")
    initialization = TowerInitialization.create(
        fold_id=str(fold_id), train_cutoff_year=int(train_cutoff_year), seed=int(seed),
        selected_configurations=configurations, epoch_budgets=budgets,
        state_dicts=states, structural_metadata=metadata,
        active_towers=active_towers,
    )
    initialization.validate(
        expected_fold_id=str(fold_id), expected_cutoff_year=int(train_cutoff_year),
        expected_seed=int(seed), expected_configurations=configurations,
        expected_epoch_budgets=budgets,
    )
    return initialization
