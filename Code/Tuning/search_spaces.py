"""Optuna-independent helpers for the locked search contracts."""
from __future__ import annotations

from typing import Any, Mapping

from Scientific_Protocol.artifacts import ArtifactError
from Scientific_Protocol.constants import LOCKED_SEARCH_SPACES, SAMPLER_SEED, TUNER_CONTRACTS
from Scientific_Protocol.fusion_parameters import normalize_fusion_parameters


def suggest_parameters(trial: Any, space_key: str) -> dict[str, Any]:
    if space_key not in LOCKED_SEARCH_SPACES:
        raise KeyError(space_key)
    values: dict[str, Any] = {}
    for name, spec in LOCKED_SEARCH_SPACES[space_key].items():
        if spec["kind"] == "categorical":
            values[name] = trial.suggest_categorical(name, spec["values"])
        elif spec["kind"] == "float":
            values[name] = trial.suggest_float(name, spec["low"], spec["high"], log=spec["log"])
        else:
            raise ArtifactError(f"Unknown locked search-space kind: {spec['kind']}")
    return values


def suggest_minakawa_parameters(trial: Any, variant: str) -> dict[str, Any]:
    if variant not in {"ggae_gravity", "mlp_paper", "mlp_rich"}:
        raise ValueError(f"Unknown Minakawa variant: {variant}")
    values = suggest_parameters(trial, "minakawa_common")
    values.update(suggest_parameters(trial, f"minakawa_{variant}"))
    if values["feature_lag"] != 1 or values["mlp_depth"] != 3 or values["encoder_activation"] != "relu":
        raise ArtifactError("Minakawa locked feature lag/depth/activation contract was altered.")
    return values


def suggest_fusion_parameters(trial: Any) -> dict[str, Any]:
    values = suggest_parameters(trial, "fusion_shared")
    values["kd_coefficient"] = trial.suggest_float("kd_coefficient", 0.10, 0.70)
    return normalize_fusion_parameters(values)


def assert_no_epoch_parameter(parameters: Mapping[str, Any]) -> None:
    if "epochs" in parameters or "max_epochs" in parameters or "checkpoint_interval" in parameters:
        raise ArtifactError("Epoch budget is fixed by the Plan-1 tuner contract, not sampled.")
