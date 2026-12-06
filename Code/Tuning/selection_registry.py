"""Canonical hash-free bridge between HPO, Fusion HPO, and rolling."""
from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Mapping

if os.name == "nt":
    import msvcrt
else:
    import fcntl

from Scientific_Protocol.methodology_artifacts import (
    ArtifactError,
    atomic_write_json,
    read_json_object,
)
from Scientific_Protocol.constants import LOCKED_SEARCH_SPACES, TUNER_CONTRACTS
from Scientific_Protocol.fusion_parameters import normalize_fusion_parameters
from Tuning.families import SURGE_C_VALUES
from Tuning.neural_presets import (
    FUSION_ARCHITECTURE, FUSION_POST_BURN_IN_EPOCHS, FUSION_PRESET,
    NEURAL_PRESET_VERSION, TOWER_EPOCHS, TOWER_PRESETS,
)


SELECTION_REGISTRY_SCHEMA = "canonical_selection_registry_v1"
SELECTION_REGISTRY_FILE = "selection_registry.json"
MANDATORY_SELECTION_KEYS = (
    "random_forest", "surge_logistic",
    "minakawa_ggae_gravity", "minakawa_mlp_paper", "minakawa_mlp_rich",
)
NEURAL_SELECTION_KEYS = (*TOWER_PRESETS, *(f"fusion:{c}" for c in FUSION_POST_BURN_IN_EPOCHS))
REQUIRED_SELECTION_KEYS = (*MANDATORY_SELECTION_KEYS, *NEURAL_SELECTION_KEYS)


@contextmanager
def _exclusive_lock(handle: Any):
    if os.name == "nt":
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write("0")
            handle.flush()
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
        try:
            yield
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        return

    fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
    try:
        yield
    finally:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def selection_record(
    *,
    family: str,
    parameters: Mapping[str, Any],
    selected_trial: int | str | None = None,
    final_epoch_budget: int | None = None,
    hpo_protocol: Mapping[str, Any] | None = None,
    completion_status: str = "selected",
    condition: str | None = None,
    source_selection: str | None = None,
) -> dict[str, Any]:
    if not isinstance(parameters, Mapping):
        raise ArtifactError(f"Selection parameters for {family} must be a mapping.")
    if final_epoch_budget is not None and int(final_epoch_budget) < 1:
        raise ArtifactError(f"Selection epoch budget for {family} must be positive.")
    return {
        "family": str(family),
        "condition": None if condition is None else str(condition),
        "selected_parameters": dict(parameters),
        "selected_trial": selected_trial,
        "final_epoch_budget": None if final_epoch_budget is None else int(final_epoch_budget),
        "hpo_protocol": dict(hpo_protocol or {}),
        "completion_status": str(completion_status),
        "source_selection": source_selection,
    }


def _normalize_entry(key: str, value: Mapping[str, Any]) -> dict[str, Any]:
    parameters = value.get("selected_parameters", value.get("parameters"))
    if not isinstance(parameters, Mapping):
        raise ArtifactError(f"Selection registry entry {key} lacks selected parameters.")
    return selection_record(
        family=str(value.get("family", key.split(":", 1)[0])),
        condition=value.get("condition"),
        parameters=parameters,
        selected_trial=value.get("selected_trial", value.get("trial_number")),
        final_epoch_budget=value.get("final_epoch_budget"),
        hpo_protocol=value.get("hpo_protocol", value.get("protocol_metadata", {})),
        completion_status=str(value.get("completion_status", "selected")),
        source_selection=value.get("source_selection"),
    )


def validate_selection_registry(
    value: Mapping[str, Any], *, require_complete: bool = False,
    expected_run_id: str | None = None,
) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ArtifactError("Canonical selection registry must be a mapping.")
    if value.get("schema_version") != SELECTION_REGISTRY_SCHEMA:
        raise ArtifactError("Unsupported canonical selection registry schema.")
    run_id = value.get("run_id")
    if not isinstance(run_id, str) or not run_id.strip():
        raise ArtifactError("Canonical selection registry lacks a valid run_id.")
    if expected_run_id is not None and run_id != str(expected_run_id):
        raise ArtifactError(
            f"Canonical selection registry run_id {run_id!r} does not match "
            f"expected {str(expected_run_id)!r}."
        )
    selections = value.get("selections")
    if not isinstance(selections, Mapping):
        raise ArtifactError("Canonical selection registry lacks selections mapping.")
    normalized = {}
    for key, raw in selections.items():
        if not isinstance(raw, Mapping):
            raise ArtifactError(f"Selection registry entry {key} is not a mapping.")
        entry = _normalize_entry(str(key), raw)
        if entry["completion_status"] not in {"selected", "completed"}:
            raise ArtifactError(f"Selection registry entry {key} is not complete.")
        normalized[str(key)] = entry
    if require_complete:
        missing = sorted(set(REQUIRED_SELECTION_KEYS) - set(normalized))
        if missing:
            raise ArtifactError(f"Selection registry is incomplete: {missing}")
    result = dict(value)
    result["selections"] = normalized
    return result


def build_selection_registry(
    *,
    run_id: str,
    selections: Mapping[str, Mapping[str, Any]],
    protocol_metadata: Mapping[str, Any] | None = None,
    completion_status: str | None = None,
) -> dict[str, Any]:
    normalized = {
        str(key): _normalize_entry(str(key), value)
        for key, value in selections.items()
    }
    if completion_status is None:
        completion_status = "completed" if set(REQUIRED_SELECTION_KEYS) <= set(normalized) else "partial"
    payload = {
        "schema_version": SELECTION_REGISTRY_SCHEMA,
        "run_id": str(run_id),
        "completion_status": str(completion_status),
        "required_selection_keys": list(REQUIRED_SELECTION_KEYS),
        "protocol_metadata": dict(protocol_metadata or {}),
        "selections": normalized,
    }
    return validate_selection_registry(payload)


def write_selection_registry(
    path: Path | str,
    *,
    run_id: str,
    selections: Mapping[str, Mapping[str, Any]],
    protocol_metadata: Mapping[str, Any] | None = None,
    completion_status: str | None = None,
) -> dict[str, Any]:
    destination = Path(path)
    # H2 intentionally runs Tower A/B/C concurrently.  Each completed study
    # merges its selection into one registry, so the read/merge/write sequence
    # must be serialized independently of the atomic replacement of the JSON
    # file itself.  The lock is operational metadata, not scientific identity.
    destination.parent.mkdir(parents=True, exist_ok=True)
    lock_path = destination.with_name(f".{destination.name}.lock")
    with lock_path.open("a+") as lock_handle:
        with _exclusive_lock(lock_handle):
            if destination.exists():
                existing = validate_selection_registry(
                    read_json_object(destination, label="canonical selection registry")
                )
                if existing["run_id"] != str(run_id):
                    raise ArtifactError(
                        f"Canonical selection registry belongs to run_id "
                        f"{existing['run_id']!r}, not {str(run_id)!r}."
                    )
                existing_selections = dict(existing.get("selections", {}))
                existing_selections.update({str(key): dict(value) for key, value in selections.items()})
                selections = existing_selections
                if completion_status is None and existing.get("completion_status") != "partial":
                    completion_status = existing.get("completion_status")
            payload = build_selection_registry(
                run_id=run_id,
                selections=selections,
                protocol_metadata=protocol_metadata,
                completion_status=completion_status,
            )
            atomic_write_json(destination, payload)
            return payload


def load_selection_registry(
    path: Path | str, *, require_complete: bool = False,
    expected_run_id: str | None = None,
) -> dict[str, Any]:
    return validate_selection_registry(
        read_json_object(path, label="canonical selection registry"),
        require_complete=require_complete, expected_run_id=expected_run_id,
    )


def selected_parameters(
    registry: Mapping[str, Any], key: str, *, require_complete: bool = True,
) -> dict[str, Any]:
    value = validate_selection_registry(registry, require_complete=False)
    entry = value["selections"].get(str(key))
    if not isinstance(entry, Mapping):
        raise ArtifactError(f"Selection registry lacks {key}.")
    if require_complete and entry.get("completion_status") not in {"selected", "completed"}:
        raise ArtifactError(f"Selection registry entry {key} is incomplete.")
    return dict(entry["selected_parameters"])


def registry_path(output_root: Path | str) -> Path:
    return Path(output_root) / SELECTION_REGISTRY_FILE


def fusion_hpo_training_inputs(selections: Mapping[str, Any]) -> dict[str, Any]:
    """Return the tower and RF settings on which both Fusion winners depend.

    Args:
        selections: Completed HPO records indexed by family.

    Returns:
        Mapping of prerequisite family keys to model settings and epoch budgets.
    """
    return {
        key: {
            "selected_parameters": dict(selections[key]["selected_parameters"]),
            "final_epoch_budget": selections[key]["final_epoch_budget"],
        }
        for key in (*TOWER_PRESETS, "random_forest")
    }


def _validate_experiment_entry(key: str, entry: Mapping[str, Any]) -> None:
    """Check a completed experiment selection against its locked family settings.

    Args:
        key: Family key, including a condition suffix for Fusion.
        entry: Normalized selection registry entry.

    Raises:
        ArtifactError: If the family, settings, or epoch budget is incompatible.
    """
    # 1. Check the family identity and budget that the final fit will use.
    family, _, condition = key.partition(":")
    if entry["family"] != family or entry["condition"] != (condition or None):
        raise ArtifactError(f"Selection {key} has a different family or condition.")
    budget = entry["final_epoch_budget"]
    maximum = None if family == "surge_logistic" else TUNER_CONTRACTS[family].max_epochs
    if (maximum is None and budget is not None) or (
        maximum is not None and (budget is None or not 1 <= budget <= maximum)
    ):
        raise ArtifactError(f"Selection {key} has an invalid final epoch budget.")

    # 2. Check sampled values before passing them to a fit or trusting a winner.
    parameters = entry["selected_parameters"]
    if family == "surge_logistic":
        value = parameters.get("C")
        if set(parameters) != {"C"} or type(value) not in (int, float) or value not in SURGE_C_VALUES:
            raise ArtifactError("Surge logistic selection requires a regularization C from its locked grid.")
        return
    space = LOCKED_SEARCH_SPACES[family]
    if family.startswith("minakawa_"):
        space = {**LOCKED_SEARCH_SPACES["minakawa_common"], **space}
    if family == "fusion":
        normalize_fusion_parameters(parameters)
    for name, spec in space.items():
        if name not in parameters:
            raise ArtifactError(f"Selection {key} lacks its {name!r} parameter.")
        value = parameters[name]
        if spec["kind"] == "categorical":
            valid = value in spec["values"]
        else:
            valid = type(value) in (float, int) and spec["low"] <= value <= spec["high"]
        if not valid:
            raise ArtifactError(f"Selection {key} has an invalid {name!r} parameter.")


def resolve_experiment_selections(
    path: Path | str, *, expected_run_id: str | None = None, require_neural: bool = False,
) -> dict[str, Any]:
    """Resolve mandatory HPO and one coherent source for neural settings.

    Args:
        path: Path to the persisted HPO selection registry.
        expected_run_id: Experiment identifier to require, when specified.
        require_neural: Require compatible neural winners for the optional HPO audit.

    Returns:
        In-memory registry with effective selections and neural source metadata.

    Raises:
        ArtifactError: If required benchmark records or a requested neural result are invalid.
    """
    # 1. Benchmark winners are prerequisites for either neural source.
    if not Path(path).is_file():
        raise ArtifactError(f"Mandatory comparison HPO has no selection registry at {path}.")
    registry = load_selection_registry(path, expected_run_id=expected_run_id)
    selections = registry["selections"]
    missing = sorted(set(MANDATORY_SELECTION_KEYS) - selections.keys())
    if missing:
        raise ArtifactError(f"Mandatory comparison HPO selections are missing: {missing}.")
    for key in MANDATORY_SELECTION_KEYS:
        _validate_experiment_entry(key, selections[key])

    # 2. Keep the paired winners and their tower choices together.
    source = "hpo"
    try:
        missing = sorted(set(NEURAL_SELECTION_KEYS) - selections.keys())
        if missing:
            raise ArtifactError(f"Neural HPO selections are missing: {missing}.")
        inputs = fusion_hpo_training_inputs(selections)
        for key in NEURAL_SELECTION_KEYS:
            entry = selections[key]
            _validate_experiment_entry(key, entry)
            protocol = entry["hpo_protocol"]
            if key.startswith("fusion:") and (
                protocol.get("fusion_architecture") != FUSION_ARCHITECTURE
                or protocol.get("training_inputs") != inputs
            ):
                raise ArtifactError(f"Selection {key} belongs to another Fusion architecture or training setup.")
    except ArtifactError:
        if require_neural:
            raise
        source = NEURAL_PRESET_VERSION
        for family, parameters in TOWER_PRESETS.items():
            selections[family] = selection_record(
                family=family, parameters=parameters, final_epoch_budget=TOWER_EPOCHS[family],
                source_selection=NEURAL_PRESET_VERSION,
            )
        for condition, budget in FUSION_POST_BURN_IN_EPOCHS.items():
            selections[f"fusion:{condition}"] = selection_record(
                family="fusion", condition=condition, parameters=FUSION_PRESET,
                final_epoch_budget=budget, source_selection=NEURAL_PRESET_VERSION,
            )
        for key in NEURAL_SELECTION_KEYS:
            _validate_experiment_entry(key, selections[key])

    # 3. Publish the choice in memory. HPO remains the only registry writer.
    registry["effective_selection"] = {
        "fusion_architecture": FUSION_ARCHITECTURE,
        "neural_selection_source": source,
        "selections": {key: selections[key] for key in REQUIRED_SELECTION_KEYS},
    }
    return registry
