"""Atomic, hash-checked model I/O for Plan 2.

No caller can publish a completion marker before the model and manifest hashes
have been written and checked.  This is intentionally separate from the
legacy checkpoint helpers.
"""
from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any, Mapping

import torch

from .artifacts import ArtifactError, atomic_write_bytes, atomic_write_json, sha256_file, sha256_json
from .constants import MODEL_INTERFACE_VERSION


FINAL_MODEL_SCHEMA = "scientific_final_model_manifest_v1"
FINAL_FUSION_CHECKPOINT_SCHEMA = "scientific_final_fusion_checkpoint_v2"
FINAL_FUSION_STATE_COMPONENTS = (
    "tower_a", "tower_b", "tower_c", "fusion_norm_a", "fusion_norm_b",
    "fusion_norm_c", "head", "auxiliary_head",
)
FINAL_FUSION_CHECKPOINT_FIELDS = {
    "schema_version", "model_interface_version", "condition", "seed",
    "tower_bundle_hash", "initial_student_state_hash", "shared_config_hash",
    "architecture", "active_towers", "state",
}


def completion_path_for_manifest(manifest_path: Path | str) -> Path:
    manifest = Path(manifest_path)
    return manifest.with_name(f"{manifest.stem}.COMPLETED.json")


def serialize_torch(value: Any) -> bytes:
    buffer = io.BytesIO()
    torch.save(value, buffer)
    return buffer.getvalue()


def checkpoint_hash(value: Any) -> str:
    return __import__("hashlib").sha256(serialize_torch(value)).hexdigest()


def _cpu_value(value: Any) -> Any:
    if hasattr(value, "detach"):
        return value.detach().cpu().clone()
    if isinstance(value, Mapping):
        return {str(key): _cpu_value(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_cpu_value(item) for item in value)
    if isinstance(value, list):
        return [_cpu_value(item) for item in value]
    return value


def cpu_state_dict(model_or_state: Any) -> dict[str, Any]:
    state = model_or_state.state_dict() if hasattr(model_or_state, "state_dict") else model_or_state
    if not isinstance(state, Mapping):
        raise TypeError("A final checkpoint must be a state-dict mapping.")
    result: dict[str, Any] = {}
    for key, value in state.items():
        result[str(key)] = _cpu_value(value)
    return result


def _module_state(module: Any) -> dict[str, Any]:
    return cpu_state_dict(module.state_dict())


def _component_state(model: Any, name: str) -> dict[str, Any]:
    """Copy one model component into CPU checkpoint state.

    Args:
        model: Model owning the named component.
        name: Active tower, normalization, or prediction-head attribute.

    Returns:
        Mapping of state keys to detached CPU tensors.
    """
    component = getattr(model, name)
    return _module_state(component)


def _states_identical(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    if set(left) != set(right):
        return False
    for key in left:
        a, b = left[key], right[key]
        if hasattr(a, "detach") and hasattr(b, "detach"):
            if a.shape != b.shape or a.dtype != b.dtype or not torch.equal(
                a.detach().cpu(), b.detach().cpu()
            ):
                return False
        elif a != b:
            return False
    return True


def _preflight_component_state(
    module: Any, state: Mapping[str, Any], *, label: str,
) -> None:
    expected = {"value": module} if hasattr(module, "detach") else module.state_dict()
    if set(state) != set(expected):
        missing = sorted(set(expected) - set(state))
        unexpected = sorted(set(state) - set(expected))
        raise ArtifactError(
            f"{label} keys mismatch; missing={missing[:5]}, "
            f"unexpected={unexpected[:5]}."
        )
    for key, expected_value in expected.items():
        value = state[key]
        if (
            not hasattr(value, "shape")
            or value.shape != expected_value.shape
            or getattr(value, "dtype", None) != expected_value.dtype
        ):
            raise ArtifactError(f"{label} shape/dtype mismatch at {key}.")


def _load_component_state(model: Any, name: str, state: Mapping[str, Any]) -> None:
    """Strictly load one active module's state into a reconstructed model.

    Args:
        model: Model receiving the component state.
        name: Active tower, normalization, or prediction-head attribute.
        state: Serialized module state mapping.

    Raises:
        ArtifactError: If the requested component is absent or incompatible.
    """
    component = getattr(model, name)
    component.load_state_dict(state, strict=True)


def extract_fusion_initial_student_state(model: Any) -> dict[str, Any]:
    """Serialize the shared initial prediction heads; towers live in the bundle.

    Args:
        model: Full or structurally ablated concatenation Fusion model.

    Returns:
        Flattened CPU state for the raw head and, when enabled, the auxiliary
        prediction head.

    Raises:
        ArtifactError: If the raw head or enabled auxiliary head is absent.
    """
    state: dict[str, Any] = {}
    names = ["head"]
    if model.use_auxiliary_mse:
        names.append("auxiliary_head")
    for name in names:
        module = getattr(model, name, None)
        if module is None:
            raise ArtifactError(f"Fusion model lacks required component {name}.")
        state.update({
            f"{name}.{key}": value
            for key, value in _module_state(module).items()
        })
    return cpu_state_dict(state)


def strict_load_fusion_initial_student_state(
    model: Any, state: Mapping[str, Any],
) -> None:
    """Strictly load the initial student components present in a model.

    Args:
        model: Full or structurally ablated Fusion model.
        state: Flattened initial-student module state.

    Raises:
        ArtifactError: If components, keys or tensor layouts differ.
    """
    if not isinstance(state, Mapping) or not state:
        raise ArtifactError("Fusion initialization state is missing.")
    expected_prefixes = {"head"}
    if model.use_auxiliary_mse:
        expected_prefixes.add("auxiliary_head")
    actual_prefixes = {str(key).split(".", 1)[0] for key in state}
    if actual_prefixes != expected_prefixes:
        raise ArtifactError(
            "Fusion initialization components differ from the active model."
        )
    for name in sorted(expected_prefixes):
        prefix = f"{name}."
        component = {
            str(key)[len(prefix):]: value
            for key, value in state.items() if str(key).startswith(prefix)
        }
        _preflight_component_state(
            getattr(model, name), component, label=f"Fusion initialization {name}",
        )
        try:
            getattr(model, name).load_state_dict(component, strict=True)
        except Exception as exc:
            raise ArtifactError(
                f"Fusion initialization {name} state is incompatible: {exc}"
            ) from exc


def extract_final_fusion_state(
    model: Any,
    *,
    condition: str,
    seed: int,
    tower_bundle: Mapping[str, Any],
    initial_student_state_hash: str,
    shared_config_hash: str,
) -> dict[str, Any]:
    """Export the exact active Tower and Fusion condition state.

    Args:
        model: Fitted full or structurally ablated Fusion model.
        condition: ``rolling`` or ``rf_distill`` training condition.
        seed: Final model seed.
        tower_bundle: Seed-local source bundle for active towers.
        initial_student_state_hash: Hash of this model's own initial head state.
        shared_config_hash: Identity of the selected Fusion configuration.

    Returns:
        CPU checkpoint mapping identifying the plain-concatenation architecture,
        its ordered active towers, and state for only those active components.

    Raises:
        ArtifactError: If model, bundle, or condition identities differ.
    """
    if condition not in {"rolling", "rf_distill"}:
        raise ArtifactError("Unknown final Fusion condition.")
    if int(tower_bundle.get("seed", -1)) != int(seed):
        raise ArtifactError("Fusion checkpoint seed/TowerStateBundle mismatch.")
    bundle_hash = str(tower_bundle.get("bundle_hash", ""))
    if not bundle_hash or getattr(model, "explicit_tower_bundle_hash", None) != bundle_hash:
        raise ArtifactError("Fusion model does not match the seed-local TowerStateBundle.")
    payload = {
        "schema_version": FINAL_FUSION_CHECKPOINT_SCHEMA,
        "model_interface_version": MODEL_INTERFACE_VERSION,
        "condition": condition,
        "seed": int(seed),
        "tower_bundle_hash": bundle_hash,
        "initial_student_state_hash": str(initial_student_state_hash),
        "shared_config_hash": str(shared_config_hash),
        "architecture": "plain_concatenation",
        "active_towers": list(model.active_towers),
        "state": {
            name: _component_state(model, name)
            for name in model.fusion_state_components
        },
    }
    return cpu_state_dict(payload)


def validate_final_fusion_checkpoint(
    checkpoint: Mapping[str, Any],
    *,
    condition: str | None = None,
    seed: int | None = None,
    tower_bundle_hash: str | None = None,
    initial_student_state_hash: str | None = None,
    shared_config_hash: str | None = None,
    expected_components: tuple[str, ...] = FINAL_FUSION_STATE_COMPONENTS,
) -> dict[str, Any]:
    """Validate concat checkpoint metadata and its active component inventory.

    Args:
        checkpoint: Serialized Fusion checkpoint mapping.
        condition: Optional expected training condition.
        seed: Optional expected model seed.
        tower_bundle_hash: Optional expected Tower bundle identity.
        initial_student_state_hash: Optional initial decoder state identity.
        shared_config_hash: Optional selected Fusion configuration identity.
        expected_components: Ordered active component names. Defaults to full model.

    Returns:
        Validated checkpoint mapping.

    Raises:
        ArtifactError: If fields, architecture, active towers, components, or
            identities differ.
    """
    value = dict(checkpoint)
    if set(value) != FINAL_FUSION_CHECKPOINT_FIELDS:
        raise ArtifactError(
            "Fusion checkpoint fields mismatch; legacy raw full-model states are rejected."
        )
    if (
        value.get("schema_version") != FINAL_FUSION_CHECKPOINT_SCHEMA
        or value.get("model_interface_version") != MODEL_INTERFACE_VERSION
    ):
        raise ArtifactError("Fusion checkpoint schema/model interface mismatch.")
    state = value.get("state")
    if not isinstance(state, Mapping) or set(state) != set(expected_components):
        raise ArtifactError("Fusion checkpoint component inventory mismatch.")
    expected_towers = tuple(
        name for name in ("tower_a", "tower_b", "tower_c")
        if name in expected_components
    )
    if value.get("architecture") != "plain_concatenation":
        raise ArtifactError("Fusion checkpoint architecture is incompatible.")
    if tuple(value.get("active_towers", ())) != expected_towers:
        raise ArtifactError("Fusion checkpoint active tower inventory mismatch.")
    if any(not isinstance(state[name], Mapping) or not state[name] for name in expected_components):
        raise ArtifactError("Fusion checkpoint has missing/empty component state.")
    expected = {
        "condition": condition, "seed": seed,
        "tower_bundle_hash": tower_bundle_hash,
        "initial_student_state_hash": initial_student_state_hash,
        "shared_config_hash": shared_config_hash,
    }
    for field, wanted in expected.items():
        if wanted is not None and value.get(field) != wanted:
            raise ArtifactError(f"Fusion checkpoint mismatch in {field}.")
    return value


def strict_load_final_fusion_state(
    model: Any,
    checkpoint: Mapping[str, Any],
    *,
    initialization: Mapping[str, Any],
    tower_bundle: Mapping[str, Any],
    condition: str,
    seed: int,
    shared_config_hash: str,
) -> None:
    """Reconstruct from TowerStateBundle + initialization + condition state."""
    if int(initialization.get("seed", -1)) != int(seed):
        raise ArtifactError("Fusion reconstruction initialization seed mismatch.")
    if initialization.get("tower_bundle_hash") != tower_bundle.get("bundle_hash"):
        raise ArtifactError("Fusion reconstruction initialization/bundle mismatch.")
    from .fusion_initialization import INITIALIZATION_SCHEMA
    from .pairing import initial_student_state_hash
    initial_state = initialization.get("state")
    if (
        initialization.get("schema_version") != INITIALIZATION_SCHEMA
        or not isinstance(initial_state, Mapping)
        or initial_student_state_hash(initial_state)
        != initialization.get("initial_student_state_hash")
    ):
        raise ArtifactError("Fusion reconstruction initialization schema/hash mismatch.")
    value = validate_final_fusion_checkpoint(
        checkpoint, condition=condition, seed=int(seed),
        tower_bundle_hash=str(tower_bundle.get("bundle_hash", "")),
        initial_student_state_hash=str(
            initialization.get("initial_student_state_hash", "")
        ),
        shared_config_hash=str(shared_config_hash),
        expected_components=tuple(model.fusion_state_components),
    )
    if getattr(model, "explicit_tower_bundle_hash", None) != tower_bundle.get("bundle_hash"):
        raise ArtifactError("Fresh Fusion model was not built from matching TowerStateBundle.")
    for name in model.active_towers:
        if not _states_identical(
            _module_state(getattr(model, name)),
            cpu_state_dict(tower_bundle["states"][name]),
        ):
            raise ArtifactError(
                f"Fresh Fusion {name} does not match TowerStateBundle."
            )
    strict_load_fusion_initial_student_state(model, initial_state)
    if not _states_identical(
        _module_state(model.tower_a),
        cpu_state_dict(tower_bundle["states"]["tower_a"]),
    ):
        raise ArtifactError("Tower A differs before condition-state reconstruction.")
    for name in model.fusion_state_components:
        _preflight_component_state(
            getattr(model, name), value["state"][name],
            label=f"Fusion checkpoint {name} state",
        )
    for name in model.fusion_state_components:
        try:
            _load_component_state(model, name, value["state"][name])
        except Exception as exc:
            raise ArtifactError(
                f"Fusion checkpoint {name} state is incompatible: {exc}"
            ) from exc


def write_model(path: Path | str, model_or_state: Any) -> str:
    """Atomically write a torch state and return its byte hash."""
    state = cpu_state_dict(model_or_state)
    payload = serialize_torch(state)
    return atomic_write_bytes(path, payload)


def load_model(path: Path | str, *, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    destination = Path(path)
    if not destination.is_file():
        raise ArtifactError(f"Final checkpoint is missing: {destination}")
    value = torch.load(destination, map_location=map_location, weights_only=False)
    if not isinstance(value, Mapping):
        raise ArtifactError("Final checkpoint must contain a state-dict mapping.")
    return dict(value)


def strict_load(model: Any, checkpoint_path: Path | str, *, expected_hash: str | None = None) -> None:
    path = Path(checkpoint_path)
    if expected_hash is not None and sha256_file(path) != str(expected_hash):
        raise ArtifactError("Final checkpoint hash mismatch.")
    state = load_model(path)
    try:
        model.load_state_dict(state, strict=True)
    except Exception as exc:  # torch raises several runtime/value error types
        raise ArtifactError(f"Final checkpoint does not match selected model interface: {exc}") from exc


def _validate_tower_a_projector(
    payload: Mapping[str, Any], *, model_path: Path,
) -> None:
    required = {
        "projector_path", "projector_sha256", "projector_schema",
        "projector_input_dim", "projector_dimension",
        "projector_selected_config_hash", "projector_seed",
    }
    if not required <= set(payload):
        raise ArtifactError("Tower-A manifest lacks owned projector contract.")
    relative = Path(str(payload["projector_path"]))
    if relative.is_absolute() or ".." in relative.parts or relative.name != str(relative):
        raise ArtifactError("Tower-A projector path must name a sibling artifact.")
    projector_path = (model_path.resolve().parent / relative).resolve()
    if projector_path.parent != model_path.resolve().parent:
        raise ArtifactError("Tower-A projector escapes its matching seed directory.")
    if (
        payload.get("projector_schema")
        != "scientific_final_tower_a_projector_v1"
        or int(payload.get("projector_seed", -1)) != int(payload.get("seed", -2))
        or payload.get("projector_selected_config_hash")
        != payload.get("selected_config_hash")
    ):
        raise ArtifactError("Tower-A projector seed/config identity mismatch.")
    if not projector_path.is_file():
        raise ArtifactError("Tower-A projector artifact is missing.")
    if sha256_file(projector_path) != payload.get("projector_sha256"):
        raise ArtifactError("Tower-A projector hash mismatch.")
    from Models.tower_a import VICRegProjector
    projector = VICRegProjector(
        int(payload["projector_input_dim"]),
        expand_dim=int(payload["projector_dimension"]),
        device="cpu",
    )
    strict_load(
        projector, projector_path,
        expected_hash=str(payload["projector_sha256"]),
    )


def publish_model_manifest(
    *,
    model_path: Path | str,
    manifest_path: Path | str,
    manifest: Mapping[str, Any],
    completion_path: Path | str | None = None,
) -> dict[str, Any]:
    """Write model, manifest, then completion marker; refuse completed overwrite."""
    model = Path(model_path)
    manifest_file = Path(manifest_path)
    marker = Path(completion_path) if completion_path is not None else completion_path_for_manifest(manifest_file)
    if manifest_file.exists() or marker.exists():
        if not (model.exists() and manifest_file.exists() and marker.exists()):
            raise ArtifactError("Final artifact is partially present; refusing overwrite.")
        existing = validate_model_manifest(model, manifest_file, marker)
        if sha256_json(dict(existing)) != sha256_json(dict(manifest)):
            raise ArtifactError("Completed final artifact differs from requested artifact.")
        return existing
    if not model.is_file():
        raise ArtifactError("Model must be written before its manifest is published.")
    payload = dict(manifest)
    payload.setdefault("schema_version", FINAL_MODEL_SCHEMA)
    payload.setdefault("model_interface_version", MODEL_INTERFACE_VERSION)
    payload["checkpoint_sha256"] = sha256_file(model)
    payload["completion_status"] = "completed"
    from .training_logs import validate_training_logs
    validate_training_logs(payload, manifest_path=manifest_file)
    if payload.get("family") == "fusion":
        validate_final_fusion_checkpoint(
            load_model(model),
            condition=payload.get("condition"),
            seed=payload.get("seed"),
            tower_bundle_hash=payload.get("tower_bundle_hash"),
            initial_student_state_hash=payload.get("initial_student_state_hash"),
            shared_config_hash=payload.get("shared_config_hash"),
        )
    elif payload.get("family") == "tower_a" and payload.get("test_fixture") is not True:
        _validate_tower_a_projector(payload, model_path=model)
    atomic_write_json(manifest_file, payload)
    atomic_write_json(marker, {
        "schema_version": FINAL_MODEL_SCHEMA,
        "completion_status": "completed",
        "manifest_sha256": sha256_file(manifest_file),
        "checkpoint_sha256": payload["checkpoint_sha256"],
    })
    return payload


def validate_model_manifest(model_path: Path | str, manifest_path: Path | str, marker_path: Path | str) -> dict[str, Any]:
    model = Path(model_path)
    manifest_file = Path(manifest_path)
    marker = Path(marker_path)
    if not all(path.is_file() for path in (model, manifest_file, marker)):
        raise ArtifactError("Final model requires checkpoint, manifest, and completion marker.")
    try:
        payload = json.loads(manifest_file.read_text(encoding="utf-8"))
        completion = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactError(f"Malformed final model artifact: {exc}") from exc
    model_hash = sha256_file(model)
    if payload.get("schema_version") != FINAL_MODEL_SCHEMA:
        raise ArtifactError("Final model manifest schema mismatch.")
    if payload.get("completion_status") != "completed" or completion.get("completion_status") != "completed":
        raise ArtifactError("Final model artifact is not completed.")
    if payload.get("checkpoint_sha256") != model_hash or completion.get("checkpoint_sha256") != model_hash:
        raise ArtifactError("Final model checkpoint hash mismatch.")
    if completion.get("manifest_sha256") != sha256_file(manifest_file):
        raise ArtifactError("Final model manifest hash mismatch.")
    from .training_logs import validate_training_logs
    validate_training_logs(payload, manifest_path=manifest_file)
    if payload.get("family") == "fusion":
        validate_final_fusion_checkpoint(
            load_model(model),
            condition=payload.get("condition"),
            seed=payload.get("seed"),
            tower_bundle_hash=payload.get("tower_bundle_hash"),
            initial_student_state_hash=payload.get("initial_student_state_hash"),
            shared_config_hash=payload.get("shared_config_hash"),
        )
    elif payload.get("family") == "tower_a" and payload.get("test_fixture") is not True:
        _validate_tower_a_projector(payload, model_path=model)
    return payload
