"""Hash-checked model-year resume checks for the canonical methodology."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Mapping

import torch

from Scientific_Protocol.artifacts import sha256_file
from Scientific_Protocol.methodology_artifacts import ArtifactError, read_json_object, validate_unit_record
from .rolling_artifacts import read_prediction_only_frame


_DETERMINISTIC_MODEL_FAMILIES = frozenset({
    "persistence", "rolling_mean_3", "rolling_mean_5", "rolling_median_5",
    "linear_drift_5", "exponentially_weighted_mean_5", "residual_anchor",
    "destination_scaled_persistence",
})
_GM_LARGE_CHECKPOINT_SCHEMA = "scientific_gm_large_rolling_checkpoint_v1"


def _validate_gm_large_checkpoint(
    checkpoint_path: Path | str, *, unit: Mapping[str, Any],
    expected_sha256: str | None = None,
) -> None:
    """Validate the joblib checkpoint format used by the locked GM runner."""
    from Comparison.io import joblib_load_checked

    try:
        checkpoint = joblib_load_checked(checkpoint_path, expected_sha256=expected_sha256)
    except Exception as exc:
        raise ArtifactError(f"GM-Large checkpoint cannot be loaded: {exc}") from exc
    if not isinstance(checkpoint, Mapping):
        raise ArtifactError("GM-Large checkpoint must deserialize to a mapping.")
    if checkpoint.get("schema_version") != _GM_LARGE_CHECKPOINT_SCHEMA:
        raise ArtifactError("GM-Large checkpoint schema does not match the selected trainer.")
    if checkpoint.get("family") != "gm_large":
        raise ArtifactError("GM-Large checkpoint family identity mismatch.")
    if checkpoint.get("validation_year") != int(unit["target_year"]):
        raise ArtifactError("GM-Large checkpoint target-year identity mismatch.")
    if checkpoint.get("training_target_year_max") != int(unit["training_cutoff"]):
        raise ArtifactError("GM-Large checkpoint cutoff identity mismatch.")
    if checkpoint.get("seed") is not None or checkpoint.get("seed_invariant") is not True:
        raise ArtifactError("GM-Large checkpoint is not seed-invariant.")
    if checkpoint.get("feature_lag") != 1 or checkpoint.get("no_prediction_clipping") is not True:
        raise ArtifactError("GM-Large checkpoint violates its locked feature contract.")
    columns = checkpoint.get("design_columns")
    if not isinstance(columns, list) or not columns or not all(isinstance(value, str) for value in columns):
        raise ArtifactError("GM-Large checkpoint lacks a valid design-column inventory.")
    if len(set(columns)) != len(columns):
        raise ArtifactError("GM-Large checkpoint design columns are not unique.")
    estimator = checkpoint.get("estimator")
    if not callable(getattr(estimator, "predict", None)):
        raise ArtifactError("GM-Large checkpoint lacks a predictive estimator.")
    feature_count = getattr(estimator, "n_features_in_", None)
    if feature_count is not None and int(feature_count) != len(columns):
        raise ArtifactError("GM-Large checkpoint estimator/design-column dimensions disagree.")


def _state_dict_from_checkpoint(value: Any) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ArtifactError("Checkpoint must deserialize to a mapping.")
    state = value.get("state_dict", value)
    if not isinstance(state, Mapping) or not state:
        raise ArtifactError("Checkpoint has no state dictionary.")
    return state


def validate_checkpoint(
    checkpoint_path: Path | str,
    *,
    model: torch.nn.Module | None = None,
    expected_dimensions: Mapping[str, int | list[int]] | None = None,
    expected_schema: str | None = None,
    expected_components: Mapping[str, Any] | None = None,
    expected_dtypes: Mapping[str, str] | None = None,
    expected_identity: Mapping[str, Any] | None = None,
    expected_sha256: str | None = None,
) -> Mapping[str, Any]:
    """Validate loadability and schema compatibility without checksumming bytes."""
    path = Path(checkpoint_path)
    if not path.is_file():
        raise ArtifactError(f"Checkpoint is missing: {path}")
    if expected_sha256 is not None and sha256_file(path) != str(expected_sha256):
        raise ArtifactError(f"Checkpoint hash mismatch: {path}")
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise ArtifactError(f"Checkpoint cannot be loaded: {exc}") from exc
    state = _state_dict_from_checkpoint(checkpoint)
    if expected_schema is not None and (
        not isinstance(checkpoint, Mapping)
        or checkpoint.get("schema_version") != expected_schema
    ):
        raise ArtifactError("Checkpoint schema does not match the selected trainer.")
    if expected_identity is not None and isinstance(checkpoint, Mapping):
        for field, expected in expected_identity.items():
            if checkpoint.get(field) != expected:
                raise ArtifactError(f"Checkpoint identity mismatch in {field}.")
    declared_components = checkpoint.get("components") if isinstance(checkpoint, Mapping) else None
    if expected_components is not None and declared_components != dict(expected_components):
        raise ArtifactError("Checkpoint component schema mismatch.")
    tensor_schema = checkpoint.get("tensor_schema") if isinstance(checkpoint, Mapping) else None
    if expected_schema is not None and isinstance(tensor_schema, Mapping):
        if set(tensor_schema) != set(state):
            raise ArtifactError("Checkpoint tensor schema keys do not match state keys.")
    if not all(
        hasattr(value, "detach") and bool(torch.isfinite(value.detach()).all())
        for value in state.values()
        if hasattr(value, "detach")
    ):
        raise ArtifactError("Checkpoint contains a non-finite tensor.")
    if model is not None:
        probe = copy.deepcopy(model).cpu()
        expected = probe.state_dict()
        if set(state) != set(expected):
            raise ArtifactError("Checkpoint state-dict keys do not match model.")
        for name, expected_value in expected.items():
            actual = state[name]
            if (
                not hasattr(actual, "shape")
                or tuple(actual.shape) != tuple(expected_value.shape)
                or getattr(actual, "dtype", None) != getattr(expected_value, "dtype", None)
            ):
                raise ArtifactError(f"Checkpoint tensor shape mismatch: {name}")
        try:
            probe.load_state_dict(state, strict=True)
        except Exception as exc:
            raise ArtifactError(f"Checkpoint state cannot load into model: {exc}") from exc
    if expected_dimensions is not None and isinstance(checkpoint, Mapping):
        declared = checkpoint.get("tensor_dimensions")
        if declared is not None and dict(declared) != dict(expected_dimensions):
            raise ArtifactError("Checkpoint tensor-dimension metadata mismatch.")
        tensor_schema = checkpoint.get("tensor_schema")
        if tensor_schema is not None and expected_dimensions:
            actual_dimensions = {
                str(name): list(value.get("shape", ()))
                for name, value in tensor_schema.items()
            }
            if dict(expected_dimensions) != actual_dimensions:
                raise ArtifactError("Checkpoint tensor-schema dimensions mismatch.")
    if expected_dimensions and model is None and set(expected_dimensions) == set(state):
        for name, shape in expected_dimensions.items():
            expected_shape = [int(shape)] if isinstance(shape, int) else list(shape)
            if not hasattr(state[name], "shape") or list(state[name].shape) != expected_shape:
                raise ArtifactError(f"Checkpoint tensor dimensions mismatch: {name}")
    if expected_dtypes is not None and isinstance(checkpoint, Mapping):
        tensor_schema = checkpoint.get("tensor_schema", {})
        actual_dtypes = {
            str(name): str(value.get("dtype"))
            for name, value in tensor_schema.items()
            if isinstance(value, Mapping)
        }
        if actual_dtypes and dict(expected_dtypes) != actual_dtypes:
            raise ArtifactError("Checkpoint tensor-schema dtypes mismatch.")
    return state


def _validate_prediction_artifact(
    unit: Mapping[str, Any], *, expected: Mapping[str, Any],
) -> None:
    path = Path(str(unit["prediction_artifact_path"]))
    digest = str(unit["prediction_artifact_sha256"])
    frame = read_prediction_only_frame(path, expected_sha256=digest, expected=expected)
    if str(unit["prediction_artifact_schema"]) != str(frame["schema_version"].iloc[0]):
        raise ArtifactError("Prediction artifact schema metadata does not match the artifact.")
    columns = [str(value) for value in unit["prediction_artifact_columns"]]
    if columns != [str(value) for value in frame.columns]:
        raise ArtifactError("Prediction artifact column metadata does not match the artifact.")
    if int(unit["prediction_artifact_row_count"]) != len(frame):
        raise ArtifactError("Prediction artifact row-count metadata does not match the artifact.")


def _validate_scored_artifact(unit: Mapping[str, Any]) -> None:
    path = Path(str(unit["prediction_path"]))
    if not path.is_file():
        raise ArtifactError("An evaluated model-year unit lacks its scored artifact.")
    expected = str(unit["scored_artifact_sha256"])
    if sha256_file(path) != expected:
        raise ArtifactError(f"Scored artifact hash mismatch: {path}")


def reusable_unit(
    metadata_path: Path | str,
    *,
    expected: Mapping[str, Any],
    model: torch.nn.Module | None = None,
) -> dict[str, Any] | None:
    """Return a completed compatible unit; reject partial and failed artifacts."""
    path = Path(metadata_path)
    if not path.exists():
        return None
    unit = validate_unit_record(read_json_object(path, label="model-year metadata"), expected=expected)
    status = unit["status"]
    if status in {"pending", "training"}:
        raise ArtifactError("A resumable model-year unit is partial.")
    if status == "failed":
        raise ArtifactError("A failed model-year unit cannot be silently resumed.")
    if status == "numerical_divergence":
        return unit
    if status not in {"trained", "prediction_committed", "evaluated"}:
        raise ArtifactError("Unknown completed model-year status.")
    prediction_expected = {
        key: unit[key]
        for key in (
            "model_family", "condition", "seed", "target_year",
            "training_cutoff", "selected_config_name",
        )
    }
    if status in {"prediction_committed", "evaluated"} and unit.get("test_fixture") is not True:
        _validate_prediction_artifact(unit, expected=prediction_expected)
        if status == "evaluated":
            _validate_scored_artifact(unit)
    if unit["model_family"] in _DETERMINISTIC_MODEL_FAMILIES:
        if unit.get("checkpoint_path") not in {None, "", "None"}:
            raise ArtifactError("Deterministic baseline must not declare a model checkpoint.")
        return unit
    if unit["model_family"] == "gm_large":
        _validate_gm_large_checkpoint(
            unit["checkpoint_path"], unit=unit,
            expected_sha256=unit.get("checkpoint_sha256"),
        )
        return unit
    checkpoint_identity = None
    if unit.get("checkpoint_schema"):
        checkpoint_configuration = dict(unit["configuration"])
        # The selected epoch budget controls checkpoint selection, not model
        # parameters, and is intentionally absent from Fusion checkpoints.
        checkpoint_configuration.pop("final_epoch_budget", None)
        checkpoint_identity = {
            "family": unit["model_family"],
            "condition": unit.get("parent_condition", unit["condition"]),
            "seed": unit["seed"],
            "target_year": unit["target_year"],
            "cutoff_year": unit["training_cutoff"],
            "selected_config_name": (
                f"fusion_{unit.get('parent_condition', unit['condition'])}"
                if unit["model_family"] == "fusion"
                else unit["selected_config_name"]
            ),
            "configuration": checkpoint_configuration,
        }
    validate_checkpoint(
        unit["checkpoint_path"], model=model,
        expected_dimensions=unit["tensor_dimensions"],
        expected_schema=unit.get("checkpoint_schema"),
        expected_components=unit.get("checkpoint_components"),
        expected_dtypes=unit.get("tensor_dtypes"),
        expected_identity=checkpoint_identity,
        expected_sha256=unit.get("checkpoint_sha256"),
    )
    return unit
