"""Typed, fail-closed Plan-1 selections used by Plan-2 training.

Plan-1 records contain provenance and budgets beside ``selected_parameters``.
Keeping those namespaces separate prevents a full record from accidentally
being passed to a model constructor (and silently selecting model defaults).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

from .artifacts import ArtifactError, sha256_json
from .constants import LOCKED_SEARCH_SPACES, MODEL_INTERFACE_VERSION
from .fusion_parameters import normalize_fusion_parameters


def _required_parameters(family: str) -> set[str]:
    if family == "fusion_shared":
        return set(LOCKED_SEARCH_SPACES["fusion_shared"]) | set(
            LOCKED_SEARCH_SPACES["fusion_rf_only"]
        )
    if family not in LOCKED_SEARCH_SPACES:
        raise ArtifactError(f"Unsupported final selected family: {family}.")
    return set(LOCKED_SEARCH_SPACES[family])


def _validate_locked_value(family: str, name: str, value: Any) -> None:
    if family == "fusion_shared":
        space = (
            LOCKED_SEARCH_SPACES["fusion_shared"].get(name)
            or LOCKED_SEARCH_SPACES["fusion_rf_only"].get(name)
        )
    else:
        space = LOCKED_SEARCH_SPACES[family].get(name)
    if space is None:
        raise ArtifactError(f"{family} has no locked parameter named {name!r}.")
    if space["kind"] == "categorical":
        if value not in space["values"]:
            raise ArtifactError(
                f"{family}.{name}={value!r} is outside locked values {space['values']}."
            )
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ArtifactError(f"{family}.{name} must be numeric.")
    numeric = float(value)
    if not float(space["low"]) <= numeric <= float(space["high"]):
        raise ArtifactError(
            f"{family}.{name}={value!r} is outside locked range "
            f"[{space['low']}, {space['high']}]."
        )


@dataclass(frozen=True)
class FinalSelectedConfiguration:
    """Immutable selection view.  ``parameters`` is model-constructor input."""

    family: str
    parameters: Mapping[str, Any]
    selected_parameters_hash: str
    selected_record_hash: str
    selected_artifact_path: str
    selected_artifact_hash: str
    final_epoch_budget: int | Mapping[str, int] | None
    final_budget_derivation_hash: str
    source_hashes: Mapping[str, str]
    data_hashes: Mapping[str, str]
    fold_hash: str | None
    model_interface_version: str
    production_eligible: bool

    @classmethod
    def from_record(cls, family: str, record: Mapping[str, Any]) -> "FinalSelectedConfiguration":
        if not isinstance(record, Mapping):
            raise ArtifactError(f"{family} selected configuration is not a mapping.")
        raw = dict(record)
        params = raw.get("selected_parameters")
        if not isinstance(params, Mapping):
            raise ArtifactError(f"{family} selected configuration lacks selected_parameters.")
        params = dict(params)
        missing = _required_parameters(family) - set(params)
        if missing:
            raise ArtifactError(f"{family} selected_parameters lacks locked fields: {sorted(missing)}")
        for name in sorted(_required_parameters(family)):
            _validate_locked_value(family, name, params[name])
        if family == "fusion_shared":
            params = normalize_fusion_parameters(params)
        budget = raw.get("final_epoch_budget")
        if not (family == "random_forest" and budget is None):
            if isinstance(budget, Mapping):
                budget = {str(k): int(v) for k, v in budget.items()}
                if not budget or any(v < 1 for v in budget.values()):
                    raise ArtifactError(f"{family} has invalid condition final budget.")
                if family != "fusion_shared" or set(budget) != {"rolling", "rf_distill"}:
                    raise ArtifactError(
                        f"{family} condition budget must contain exactly rolling/rf_distill."
                    )
            elif isinstance(budget, int) and not isinstance(budget, bool) and budget >= 1:
                budget = int(budget)
                if family == "fusion_shared":
                    raise ArtifactError(
                        "fusion_shared requires separate rolling/rf_distill final budgets."
                    )
            else:
                raise ArtifactError(f"{family} lacks a positive final_epoch_budget.")
        artifact = raw.get("selected_artifact", raw.get("artifact", {}))
        if not isinstance(artifact, Mapping):
            artifact = {}
        path = str(artifact.get("path", raw.get("selected_artifact_path", "")))
        digest = str(artifact.get("sha256", raw.get("selected_artifact_sha256", "")))
        if not path or Path(path).is_absolute() or ".." in Path(path).parts or not digest:
            raise ArtifactError(f"{family} selected artifact path/hash is required and must be relative.")
        interface = str(raw.get("model_interface_version", ""))
        if interface != MODEL_INTERFACE_VERSION:
            raise ArtifactError(f"{family} selected configuration interface mismatch.")
        if raw.get("production_eligible") is not True:
            raise ArtifactError(f"{family} selected configuration is not production eligible.")
        source_hashes = raw.get("source_hashes", {})
        data_hashes = raw.get("data_hashes", {})
        if not isinstance(source_hashes, Mapping) or not isinstance(data_hashes, Mapping):
            raise ArtifactError(f"{family} provenance hashes are malformed.")
        budget_derivation = raw.get("final_budget_derivation", {"final_epoch_budget": budget})
        return cls(
            family=str(family), parameters=MappingProxyType(dict(params)),
            selected_parameters_hash=sha256_json(params), selected_record_hash=sha256_json(raw),
            selected_artifact_path=path, selected_artifact_hash=digest,
            final_epoch_budget=budget, final_budget_derivation_hash=sha256_json(budget_derivation),
            source_hashes=MappingProxyType({str(k): str(v) for k, v in source_hashes.items()}),
            data_hashes=MappingProxyType({str(k): str(v) for k, v in data_hashes.items()}),
            fold_hash=None if raw.get("fold_hash") is None else str(raw["fold_hash"]),
            model_interface_version=interface, production_eligible=True,
        )

    def budget_for(self, condition: str | None = None) -> int:
        if self.final_epoch_budget is None:
            raise ArtifactError(f"{self.family} has no neural final epoch budget.")
        if isinstance(self.final_epoch_budget, Mapping):
            if condition is None or condition not in self.final_epoch_budget:
                raise ArtifactError(f"{self.family} requires a locked budget for {condition!r}.")
            return int(self.final_epoch_budget[condition])
        if condition is not None:
            raise ArtifactError(f"{self.family} has no condition-specific budget.")
        return int(self.final_epoch_budget)
