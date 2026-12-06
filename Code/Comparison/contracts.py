"""Locked Plan-3 roster, schema, and identity contracts."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from Scientific_Protocol.artifacts import ArtifactError, sha256_json


COMPARISON_PROTOCOL_VERSION = "scientific_comparisons_v1"
COMPARISON_SCHEMA_VERSION = "scientific_comparison_schema_v1"
COMPARISON_REGISTRY_SCHEMA = "scientific_comparison_registry_v1"
COMPARISON_STAGE_REGISTRY_SCHEMA = "scientific_comparison_stage_registry_v1"
COMPARISON_RUN_MANIFEST_SCHEMA = "scientific_comparison_run_manifest_v1"
FINAL_SEEDS = (101, 202, 303, 404, 505)
FINAL_TRAINING_CUTOFF = 2018
OUTER_TEST_YEARS = (2019, 2020, 2021, 2022, 2023)
MINAKAWA_FAMILIES = (
    "minakawa_ggae_gravity",
    "minakawa_mlp_paper",
    "minakawa_mlp_rich",
)
STOCHASTIC_COMPARISON_FAMILIES = (*MINAKAWA_FAMILIES, "random_forest")
PRINCIPAL_COMPARISON_FAMILIES = (
    "fusion_rolling",
    "fusion_rf_distill",
    "gm_large",
    *MINAKAWA_FAMILIES,
    "random_forest",
    "surge_logistic",
)
PARENT_FUSION_CONDITIONS = ("rolling", "rf_distill")
KNOCKOUT_TOWERS = ("tower_b", "tower_c")
KNOCKOUT_CONDITIONS = tuple(
    f"{parent}_knockout_{tower}"
    for parent in PARENT_FUSION_CONDITIONS
    for tower in KNOCKOUT_TOWERS
)
SURGE_THRESHOLD = 0.35
SURGE_PROBABILITY_THRESHOLD = 0.5
METRIC_DEFINITION_VERSION = "scientific_evaluation_metrics_v2"


@dataclass(frozen=True)
class ModelIdentity:
    """Stable registry identity for one frozen model unit."""

    family: str
    condition: str
    seed: int | None
    seed_invariant: bool

    @property
    def key(self) -> str:
        seed_value = (
            "seed_invariant"
            if self.seed is None and self.seed_invariant and (
                (self.family == "gm_large" and self.condition == "comparison")
                or (self.family == "surge_logistic" and self.condition == "final")
            )
            else "deterministic" if self.seed is None else str(int(self.seed))
        )
        return f"{self.family}:{self.condition}:{seed_value}"

    @property
    def slug(self) -> str:
        seed_value = (
            "seed_invariant"
            if self.seed is None and self.seed_invariant and (
                (self.family == "gm_large" and self.condition == "comparison")
                or (self.family == "surge_logistic" and self.condition == "final")
            )
            else "deterministic" if self.seed is None else str(int(self.seed))
        )
        return f"{self.family}__{self.condition}__{seed_value}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "condition": self.condition,
            "seed": self.seed,
            "seed_invariant": self.seed_invariant,
            "model_identity": self.key,
        }


def comparison_identities() -> tuple[ModelIdentity, ...]:
    """Return the locked comparison roster with deterministic classifiers.

    Returns:
        Seed-specific comparison models and seed-invariant GM and surge models.
    """
    values: list[ModelIdentity] = []
    for family in STOCHASTIC_COMPARISON_FAMILIES:
        values.extend(
            ModelIdentity(family, "final", seed, False) for seed in FINAL_SEEDS
        )
    values.append(ModelIdentity("surge_logistic", "final", None, True))
    values.append(ModelIdentity("gm_large", "comparison", None, True))
    return tuple(values)


def knockout_identity(parent: str, tower: str, seed: int) -> ModelIdentity:
    if parent not in PARENT_FUSION_CONDITIONS:
        raise ArtifactError(f"Unknown Fusion parent condition: {parent}.")
    if tower not in KNOCKOUT_TOWERS:
        raise ArtifactError(f"Unknown representation knockout tower: {tower}.")
    if int(seed) not in FINAL_SEEDS:
        raise ArtifactError(f"Unknown final seed: {seed}.")
    return ModelIdentity("fusion", f"{parent}_knockout_{tower}", int(seed), False)


def knockout_roster() -> tuple[ModelIdentity, ...]:
    return tuple(
        knockout_identity(parent, tower, seed)
        for parent in PARENT_FUSION_CONDITIONS
        for tower in KNOCKOUT_TOWERS
        for seed in FINAL_SEEDS
    )


def parent_fusion_identities() -> tuple[ModelIdentity, ...]:
    return tuple(
        ModelIdentity("fusion", condition, seed, False)
        for condition in PARENT_FUSION_CONDITIONS
        for seed in FINAL_SEEDS
    )


def exact_roster_payload() -> dict[str, Any]:
    return {
        "final_seeds": list(FINAL_SEEDS),
        "comparison_training": [item.to_dict() for item in comparison_identities()],
        "plan2_parents": [item.to_dict() for item in parent_fusion_identities()],
        "representation_knockouts": [item.to_dict() for item in knockout_roster()],
    }


def exact_roster_hash() -> str:
    return sha256_json(exact_roster_payload())


def require_exact_final_seeds(values: Any, *, where: str) -> tuple[int, ...]:
    try:
        normalized = tuple(int(value) for value in values)
    except (TypeError, ValueError) as exc:
        raise ArtifactError(f"{where} has a malformed seed inventory.") from exc
    if normalized != FINAL_SEEDS:
        raise ArtifactError(
            f"{where} must contain exact ordered final seeds {list(FINAL_SEEDS)}."
        )
    return normalized


def require_production_artifact(value: Mapping[str, Any], *, where: str) -> None:
    if value.get("production_eligible") is not True:
        raise ArtifactError(f"{where} is not explicitly production eligible.")
    if value.get("test_fixture") is True or value.get("evaluation_eligible") is False:
        raise ArtifactError(f"{where} is a fixture/non-evaluation artifact.")


def condition_parts(condition: str) -> tuple[str, str]:
    for parent in PARENT_FUSION_CONDITIONS:
        prefix = f"{parent}_knockout_"
        if condition.startswith(prefix):
            tower = condition[len(prefix):]
            if tower in KNOCKOUT_TOWERS:
                return parent, tower
    raise ArtifactError(f"Condition is not a locked representation knockout: {condition}.")
