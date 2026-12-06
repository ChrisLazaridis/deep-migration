"""Structural, hash-free initialization for canonical Fusion fits.

This module is the active boundary between selected Tower HPO records and
Fusion.  It deliberately contains no provenance identity or content digest.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np
import torch

from Scientific_Protocol.methodology_artifacts import ArtifactError


TOWER_FAMILIES = ("tower_a", "tower_b", "tower_c")
TOWER_INITIALIZATION_SCHEMA = "tower_initialization_v1"


def _copy_state(state: Mapping[str, Any]) -> dict[str, Any]:
    copied: dict[str, Any] = {}
    for name, value in state.items():
        if hasattr(value, "detach"):
            copied[str(name)] = value.detach().cpu().clone()
        else:
            copied[str(name)] = deepcopy(value)
    return copied


def _is_finite_tensor(value: Any) -> bool:
    if not hasattr(value, "detach"):
        return False
    tensor = value.detach()
    return bool(torch.isfinite(tensor).all())


def _same_config(actual: Mapping[str, Any], expected: Mapping[str, Any]) -> bool:
    return dict(actual) == dict(expected)


@dataclass(frozen=True)
class TowerInitialization:
    """Selected active Tower states used to initialize one Fusion trajectory.

    Attributes:
        active_towers: Tower families that are trained and present in Fusion.
        selected_configurations: Selected configuration for each active tower.
        epoch_budgets: Pretraining budget for each active tower.
        state_dicts: Strictly loadable weights for each active tower.
    """

    schema_version: str
    fold_id: str
    train_cutoff_year: int
    seed: int
    selected_configurations: Mapping[str, Mapping[str, Any]]
    epoch_budgets: Mapping[str, int | None]
    state_dicts: Mapping[str, Mapping[str, Any]]
    structural_metadata: Mapping[str, Any] = field(default_factory=dict)
    active_towers: tuple[str, ...] = TOWER_FAMILIES

    def __post_init__(self) -> None:
        """Verify every active tower has finite, matching initialization fields.

        Raises:
            ArtifactError: If the schema, cutoff, active roster, or states are invalid.
        """
        # 1. Validate the initialization's protocol and historical cutoff.
        if self.schema_version != TOWER_INITIALIZATION_SCHEMA:
            raise ArtifactError("Unsupported TowerInitialization schema.")
        if not str(self.fold_id).strip():
            raise ArtifactError("TowerInitialization fold ID is required.")
        try:
            cutoff_year = int(self.train_cutoff_year)
        except (TypeError, ValueError) as exc:
            raise ArtifactError("TowerInitialization cutoff is malformed.") from exc
        compatibility = (
            self.structural_metadata.get("compatibility")
            if isinstance(self.structural_metadata, Mapping) else None
        )
        if cutoff_year < 0 and compatibility != "historical_bundle_adapter":
            raise ArtifactError("TowerInitialization cutoff is malformed.")
        # 2. Check that the selected configurations and tensors cover the active set.
        active = tuple(self.active_towers)
        if not active or len(set(active)) != len(active) or not set(active) <= set(TOWER_FAMILIES):
            raise ArtifactError("TowerInitialization active tower inventory is invalid.")
        if any(set(value) != set(active) for value in (
            self.selected_configurations, self.epoch_budgets, self.state_dicts,
        )):
            raise ArtifactError("TowerInitialization fields must match its active tower inventory.")
        object.__setattr__(self, "active_towers", active)
        for family in active:
            if not isinstance(self.selected_configurations[family], Mapping):
                raise ArtifactError(f"{family} TowerInitialization configuration is not a mapping.")
            budget = self.epoch_budgets[family]
            if budget is not None and int(budget) < 1:
                raise ArtifactError(f"{family} TowerInitialization epoch budget is not positive.")
            state = self.state_dicts[family]
            if not isinstance(state, Mapping) or not state:
                raise ArtifactError(f"{family} TowerInitialization state dictionary is empty.")
            if any(not _is_finite_tensor(value) for value in state.values()):
                raise ArtifactError(f"{family} TowerInitialization state contains non-finite values.")

    @classmethod
    def create(
        cls,
        *,
        fold_id: str,
        train_cutoff_year: int,
        seed: int,
        selected_configurations: Mapping[str, Mapping[str, Any]],
        epoch_budgets: Mapping[str, int | None],
        state_dicts: Mapping[str, Mapping[str, Any]],
        structural_metadata: Mapping[str, Any] | None = None,
        active_towers: tuple[str, ...] = TOWER_FAMILIES,
    ) -> "TowerInitialization":
        """Create a copied initialization record for the requested towers.

        Args:
            fold_id: Development or target-local training fold identifier.
            train_cutoff_year: Last year included in tower pretraining.
            seed: Seed shared by the fitted active towers.
            selected_configurations: Configuration keyed by active tower family.
            epoch_budgets: Positive pretraining budget keyed by active tower.
            state_dicts: Finite tower weights keyed by active tower.
            structural_metadata: Additional JSON-safe training context.
            active_towers: Ordered family inventory. Defaults to all towers.

        Returns:
            A defensive copy of the active tower configurations and weights.
        """
        active = tuple(active_towers)
        return cls(
            schema_version=TOWER_INITIALIZATION_SCHEMA,
            fold_id=str(fold_id),
            train_cutoff_year=int(train_cutoff_year),
            seed=int(seed),
            selected_configurations={family: dict(selected_configurations[family]) for family in active},
            epoch_budgets={family: epoch_budgets[family] for family in active},
            state_dicts={family: _copy_state(state_dicts[family]) for family in active},
            structural_metadata=dict(structural_metadata or {}),
            active_towers=active,
        )

    @classmethod
    def from_legacy_bundle(
        cls,
        bundle: Mapping[str, Any],
        *,
        fold_id: str | None = None,
        train_cutoff_year: int | None = None,
        seed: int | None = None,
    ) -> "TowerInitialization":
        """Read old fixture bundles without validating their identity fields.

        Only historical tests use this adapter.  Canonical execution never
        calls it and therefore never depends on legacy bundle fields.
        """
        states = bundle.get("states")
        configs = bundle.get("configs")
        if not isinstance(states, Mapping) or not isinstance(configs, Mapping):
            raise ArtifactError("Legacy Tower bundle lacks structural states/configurations.")
        legacy_fold_id = str(fold_id or bundle.get("fold_id", "legacy"))
        legacy_cutoff = bundle.get("train_cutoff_year")
        if legacy_cutoff is None and legacy_fold_id.startswith("fold_"):
            try:
                legacy_cutoff = int(legacy_fold_id.removeprefix("fold_")) - 1
            except ValueError:
                legacy_cutoff = 0
        return cls.create(
            fold_id=legacy_fold_id,
            train_cutoff_year=int(
                train_cutoff_year if train_cutoff_year is not None
                else legacy_cutoff if legacy_cutoff is not None else 0
            ),
            seed=int(seed if seed is not None else bundle.get("seed", 0)),
            selected_configurations={family: dict(configs[family]) for family in TOWER_FAMILIES},
            epoch_budgets={family: bundle.get("epoch_budgets", {}).get(family, None) for family in TOWER_FAMILIES},
            state_dicts={family: states[family] for family in TOWER_FAMILIES},
            structural_metadata={"compatibility": "historical_bundle_adapter"},
            active_towers=TOWER_FAMILIES,
        )

    def validate(
        self,
        *,
        expected_fold_id: str | None = None,
        expected_cutoff_year: int | None = None,
        expected_seed: int | None = None,
        expected_configurations: Mapping[str, Mapping[str, Any]] | None = None,
        expected_epoch_budgets: Mapping[str, int | None] | None = None,
        expected_modules: Mapping[str, torch.nn.Module] | None = None,
    ) -> None:
        """Validate direct scientific structure and strict model loadability."""
        if expected_fold_id is not None and self.fold_id != str(expected_fold_id):
            raise ArtifactError("TowerInitialization fold ID differs from expected fold.")
        if expected_cutoff_year is not None and self.train_cutoff_year != int(expected_cutoff_year):
            raise ArtifactError("TowerInitialization training cutoff differs from expected cutoff.")
        if expected_seed is not None and self.seed != int(expected_seed):
            raise ArtifactError("TowerInitialization seed differs from expected seed.")
        if expected_configurations is not None:
            if set(expected_configurations) != set(self.active_towers):
                raise ArtifactError("Expected tower configurations differ from active towers.")
            for family in self.active_towers:
                if not _same_config(self.selected_configurations[family], expected_configurations[family]):
                    raise ArtifactError(f"TowerInitialization {family} configuration differs from selected configuration.")
        if expected_epoch_budgets is not None:
            if dict(self.epoch_budgets) != dict(expected_epoch_budgets):
                raise ArtifactError("TowerInitialization epoch budgets differ from selected budgets.")
        if expected_modules is not None:
            if set(expected_modules) != set(self.active_towers):
                raise ArtifactError("Expected Tower module set differs from active towers.")
            for family in self.active_towers:
                module = expected_modules[family].cpu()
                expected_state = module.state_dict()
                actual_state = self.state_dicts[family]
                if set(actual_state) != set(expected_state):
                    raise ArtifactError(f"TowerInitialization {family} state keys differ from module keys.")
                for name, expected in expected_state.items():
                    actual = actual_state[name]
                    if tuple(getattr(actual, "shape", ())) != tuple(expected.shape):
                        raise ArtifactError(f"TowerInitialization {family} tensor shape differs at {name}.")
                    if getattr(actual, "dtype", None) != expected.dtype:
                        raise ArtifactError(f"TowerInitialization {family} tensor dtype differs at {name}.")
                try:
                    module.load_state_dict(actual_state, strict=True)
                except Exception as exc:
                    raise ArtifactError(
                        f"TowerInitialization {family} state cannot be loaded strictly: {exc}"
                    ) from exc

    def copy(self) -> "TowerInitialization":
        """Return an independent copy of the active tower states and settings."""
        return TowerInitialization.create(
            fold_id=self.fold_id,
            train_cutoff_year=self.train_cutoff_year,
            seed=self.seed,
            selected_configurations=self.selected_configurations,
            epoch_budgets=self.epoch_budgets,
            state_dicts=self.state_dicts,
            structural_metadata=self.structural_metadata,
            active_towers=self.active_towers,
        )

    def to_metadata(self) -> dict[str, Any]:
        """Return JSON-safe structural metadata; tensor states stay in checkpoints."""
        return {
            "schema_version": self.schema_version,
            "fold_id": self.fold_id,
            "train_cutoff_year": self.train_cutoff_year,
            "seed": self.seed,
            "selected_configurations": {
                family: dict(config) for family, config in self.selected_configurations.items()
            },
            "epoch_budgets": dict(self.epoch_budgets),
            "structural_metadata": dict(self.structural_metadata),
            "active_towers": list(self.active_towers),
        }


def validate_tower_initialization(value: TowerInitialization, **kwargs: Any) -> TowerInitialization:
    if not isinstance(value, TowerInitialization):
        raise ArtifactError("Expected a structural TowerInitialization object.")
    value.validate(**kwargs)
    return value
