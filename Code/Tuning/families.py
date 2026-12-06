"""Canonical Plan-1 family names and source-component ownership."""
from __future__ import annotations

HPO_FAMILIES = (
    "tower_a",
    "tower_b",
    "tower_c",
    "random_forest",
    "surge_logistic",
    "minakawa_ggae_gravity",
    "minakawa_mlp_paper",
    "minakawa_mlp_rich",
    "fusion",
)

DETERMINISTIC_BASELINE_FAMILY = "deterministic_baselines"
GM_LARGE_FAMILY = "gm_large"
PROVIDER_FAMILIES = (*HPO_FAMILIES, GM_LARGE_FAMILY, DETERMINISTIC_BASELINE_FAMILY)

COMPARISON_FAMILIES = (
    "random_forest",
    "surge_logistic",
    "minakawa_ggae_gravity",
    "minakawa_mlp_paper",
    "minakawa_mlp_rich",
    GM_LARGE_FAMILY,
)

SURGE_C_VALUES = (0.01, 0.1, 1.0, 10.0, 100.0)

# Source names match SourceAvailability.source_name.  Keep this table explicit:
# a safe component must not inherit requirements from an unrelated family.
FAMILY_REQUIRED_SOURCES: dict[str, tuple[str, ...]] = {
    "tower_a": (
        "bilateral_target_flows",
        "tower_a_snapshots_and_centralities",
        "gravity_geo_matrix",
    ),
    "tower_b": (
        "gravity_dataset_C_annual",
        "UCDP_conflict",
        "gravity_culture_religion",
    ),
    "tower_c": (
        "gravity_geo_matrix",
        "gravity_resistance_static",
        "gravity_policy_dynamic",
        "OECD_Stocks",
        "bilateral_target_flows",
    ),
    "random_forest": (
        "bilateral_target_flows",
        "RF_comparison_features",
    ),
    "minakawa_ggae_gravity": (
        "gravity_dataset_C_annual",
        "gravity_geo_matrix",
        "bilateral_target_flows",
    ),
    "minakawa_mlp_paper": (
        "gravity_dataset_C_annual",
        "gravity_geo_matrix",
        "bilateral_target_flows",
    ),
    "minakawa_mlp_rich": (
        "gravity_dataset_C_annual",
        "UCDP_conflict",
        "gravity_culture_religion",
        "gravity_geo_matrix",
        "gravity_resistance_static",
        "gravity_policy_dynamic",
        "OECD_Stocks",
        "bilateral_target_flows",
    ),
}

FAMILY_REQUIRED_SOURCES["surge_logistic"] = FAMILY_REQUIRED_SOURCES["random_forest"]
FAMILY_REQUIRED_SOURCES["fusion"] = tuple(
    dict.fromkeys(
        FAMILY_REQUIRED_SOURCES["tower_a"]
        + FAMILY_REQUIRED_SOURCES["tower_b"]
        + FAMILY_REQUIRED_SOURCES["tower_c"]
        + FAMILY_REQUIRED_SOURCES["random_forest"]
    )
)
FAMILY_REQUIRED_SOURCES[DETERMINISTIC_BASELINE_FAMILY] = (
    "bilateral_target_flows",
)
FAMILY_REQUIRED_SOURCES[GM_LARGE_FAMILY] = (
    "gravity_dataset_C_annual",
    "gravity_geo_matrix",
    "gravity_resistance_static",
    "OECD_Stocks",
    "bilateral_target_flows",
)


def validate_hpo_family(family: str) -> str:
    value = str(family)
    if value not in HPO_FAMILIES:
        raise ValueError(
            f"Unsupported HPO family {value!r}; expected one of {HPO_FAMILIES}."
        )
    return value


def validate_provider_family(family: str) -> str:
    value = str(family)
    if value not in PROVIDER_FAMILIES:
        raise ValueError(
            f"Unsupported provider family {value!r}; expected one of {PROVIDER_FAMILIES}."
        )
    return value


def required_sources_for_family(family: str) -> tuple[str, ...]:
    value = validate_provider_family(family)
    return tuple(FAMILY_REQUIRED_SOURCES[value])
