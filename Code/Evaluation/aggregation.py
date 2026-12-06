"""Exact five-seed arithmetic mean/sample-SD aggregation."""
from __future__ import annotations

import json
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

from Scientific_Protocol.artifacts import ArtifactError

from Comparison.contracts import FINAL_SEEDS

from .contracts import ModelDescriptor


IDENTITY_COLUMNS = {
    "Metric_Domain",
    "Model_Family",
    "Condition",
    "Model_Seed",
    "Seed_Invariant",
    "Model_Identity",
    "Artifact_Kind",
    "Artifact_SHA256",
    "Checkpoint_SHA256",
    "Selected_Config_Hash",
    "Model",
}
STRUCTURAL_NUMERIC_COLUMNS = {
    "Model_Seed",
    "Year",
    "N",
    "Threshold",
    "Surge_Threshold",
}


def _group_columns(frame: pd.DataFrame) -> list[str]:
    preferred = (
        "Metric_Domain",
        "Model_Group",
        "Model_Family",
        "Condition",
        "Role",
        "Eval_Set",
        "Metric_Level",
        "Truth_Source",
        "Aggregation",
        "Year",
    )
    return [column for column in preferred if column in frame]


def aggregate_seed_metrics(
    frames: Iterable[pd.DataFrame],
    *,
    test_fixture: bool = False,
    incomplete_conditions: set[tuple[str, str]] | None = None,
    allow_incomplete: bool = False,
) -> pd.DataFrame:
    """Summarize stochastic metrics by seed and seed-invariant metrics directly.

    Args:
        frames: Publication metric frames with family, condition, and seed metadata.
        test_fixture: Permit the subset of seeds declared by a fixture.
        incomplete_conditions: Optional family/condition pairs to skip.
        allow_incomplete: Emit coverage status for missing stochastic seeds.

    Returns:
        Long-format metrics with means, sample SDs, and run counts.

    Raises:
        ArtifactError: If metric inputs or seed/identity coverage are inconsistent.
    """
    # 1. Identify metric values and group dimensions in the publication rows.
    combined = pd.concat([frame.copy() for frame in frames], ignore_index=True)
    if combined.empty:
        raise ArtifactError("Seed aggregation received no metric rows.")
    group_columns = _group_columns(combined)
    metric_columns = [
        column
        for column in combined.select_dtypes(include=[np.number]).columns
        if column not in IDENTITY_COLUMNS
        and column not in STRUCTURAL_NUMERIC_COLUMNS
    ]
    if not metric_columns:
        raise ArtifactError("Seed aggregation found no numeric metric columns.")
    rows: list[dict] = []
    # 2. Validate each family's seed inventory and deterministic artifact kinds.
    family_groups = combined.groupby(
        ["Model_Family", "Condition"], sort=True, dropna=False
    )
    for (family, condition), family_frame in family_groups:
        if incomplete_conditions and (family, condition) in incomplete_conditions:
            continue
        invariant_values = set(family_frame["Seed_Invariant"].astype(bool))
        if len(invariant_values) != 1:
            raise ArtifactError(f"{family}/{condition} mixes invariant/stochastic rows.")
        invariant = invariant_values.pop()
        seeds = sorted(
            int(value)
            for value in family_frame["Model_Seed"].dropna().unique()
        )
        if invariant:
            rule_kinds = set(family_frame.get("Artifact_Kind", pd.Series("learned_checkpoint", index=family_frame.index)).astype(str))
            classifier = family == "surge_logistic" and rule_kinds == {"learned_classifier_checkpoint"}
            if seeds or (
                family != "gm_large" and not classifier and rule_kinds != {"deterministic_rule_spec"}
            ):
                raise ArtifactError("Seed-invariant entries must be declared deterministic rules or learned classifiers.")
        elif not test_fixture and not allow_incomplete and seeds != list(FINAL_SEEDS):
            raise ArtifactError(
                f"{family}/{condition} lacks exact stochastic seeds {list(FINAL_SEEDS)}."
            )
        elif test_fixture and (not seeds or not set(seeds) <= set(FINAL_SEEDS)):
            raise ArtifactError(
                f"{family}/{condition} fixture seeds are outside the locked inventory."
            )
        # 3. Publish each metric cell with its exact seed coverage.
        for group_key, group in family_frame.groupby(
            [
                column
                for column in group_columns
                if column not in {"Model_Family", "Condition"}
            ],
            sort=True,
            dropna=False,
        ):
            remaining = [
                column
                for column in group_columns
                if column not in {"Model_Family", "Condition"}
            ]
            if not isinstance(group_key, tuple):
                group_key = (group_key,)
            dimensions = dict(zip(remaining, group_key))
            if invariant:
                if len(group) != 1:
                    raise ArtifactError("Deterministic metric row was duplicated.")
            elif not allow_incomplete and not test_fixture and (
                len(group) != 5
                or sorted(group["Model_Seed"].astype(int).tolist())
                != list(FINAL_SEEDS)
            ):
                raise ArtifactError(
                    f"{family}/{condition} metric cell lacks exactly five seed rows."
                )
            elif not allow_incomplete and test_fixture and (
                len(group) != len(seeds)
                or sorted(group["Model_Seed"].astype(int).tolist()) != seeds
            ):
                raise ArtifactError(
                    f"{family}/{condition} fixture metric cell seed rows differ."
                )
            for metric in metric_columns:
                values = group[metric].to_numpy(dtype=np.float64)
                valid = np.isfinite(values)
                if not valid.any():
                    continue
                finite_seeds = (
                    sorted(int(value) for value in group.loc[valid, "Model_Seed"].dropna().unique())
                    if not invariant else []
                )
                exact_coverage = invariant or finite_seeds == list(FINAL_SEEDS)
                if allow_incomplete and not invariant and (
                    not exact_coverage or not valid.all()
                ):
                    rows.append(
                        {
                            "Model_Family": family,
                            "Condition": condition,
                            **dimensions,
                            "Metric": metric,
                            "N_Independent_Runs": len(finite_seeds),
                            "Mean": np.nan,
                            "Sample_SD": np.nan,
                            "Median": np.nan,
                            "Coverage": float(len(finite_seeds) / len(FINAL_SEEDS)),
                            "N_Available": len(finite_seeds),
                            "Seed_List": json.dumps(finite_seeds),
                            "Planned_Seed_List": json.dumps(list(FINAL_SEEDS)),
                            "Seed_Invariant": False,
                            "Status": "incomplete_seed_coverage",
                            "Primary_Result": bool(group["Primary_Result"].iloc[0]) if "Primary_Result" in group else True,
                        }
                    )
                    continue
                if not invariant and not valid.all():
                    raise ArtifactError(
                        f"{family}/{condition}/{metric} has a missing seed metric."
                    )
                rows.append(
                    {
                        "Model_Family": family,
                        "Condition": condition,
                        **dimensions,
                        "Metric": metric,
                        "N_Independent_Runs": 1 if invariant else len(seeds),
                        "Mean": float(values[valid].mean()),
                        "Sample_SD": (
                            np.nan
                            if invariant or len(seeds) == 1
                            else float(values.std(ddof=1))
                        ),
                        "Median": float(np.median(values[valid])),
                        "Coverage": 1.0 if invariant else 1.0,
                        "N_Available": 1 if invariant else len(seeds),
                        "Seed_List": json.dumps([] if invariant else seeds),
                        "Planned_Seed_List": json.dumps([] if invariant else list(FINAL_SEEDS)),
                        "Seed_Invariant": invariant,
                        "Status": "complete",
                        "Primary_Result": bool(group["Primary_Result"].iloc[0]) if "Primary_Result" in group else True,
                        "Aggregation_Rule": (
                            "single_deterministic_estimate_sd_not_applicable"
                            if invariant
                            else (
                                "fixture_arithmetic_mean_sample_sd_if_multiple_seeds"
                                if test_fixture
                                else "arithmetic_mean_and_sample_sd_ddof_1_over_five_independent_fits"
                            )
                        ),
                    }
                )
    return pd.DataFrame(rows)


def build_condition_coverage(
    *,
    descriptors: Mapping[str, ModelDescriptor],
    model_units: Iterable[Mapping[str, object]],
) -> pd.DataFrame:
    """Expose terminal finite/divergent coverage without changing the estimand."""
    units = {str(unit["model_identity"]): unit for unit in model_units}
    groups: dict[tuple[str, str, str], list[ModelDescriptor]] = {}
    for descriptor in descriptors.values():
        model_group = str(descriptor.entry.get("model_group", ""))
        groups.setdefault(
            (descriptor.family, descriptor.condition, model_group), []
        ).append(descriptor)
    rows: list[dict[str, object]] = []
    for (family, condition, model_group), members in sorted(groups.items()):
        planned = len(members)
        completed = sorted(
            descriptor.model_identity
            for descriptor in members
            if units.get(descriptor.model_identity, {}).get("trajectory_status")
            == "completed"
        )
        divergent = sorted(
            descriptor.model_identity
            for descriptor in members
            if units.get(descriptor.model_identity, {}).get("trajectory_status")
            == "numerical_divergence"
        )
        terminal = len(completed) + len(divergent)
        if terminal != planned:
            raise ArtifactError(
                f"Condition {family}/{condition} has unresolved trajectories."
            )
        stochastic = not all(descriptor.seed_invariant for descriptor in members)
        planned_seed_count = len(FINAL_SEEDS) if stochastic else 1
        planned_seed_set = (
            list(FINAL_SEEDS)
            if stochastic
            else ["deterministic"]
        )
        completed_seed_set = sorted(
            descriptor.seed
            for descriptor in members
            if descriptor.model_identity in completed and descriptor.seed is not None
        )
        divergent_seed_set = sorted(
            descriptor.seed
            for descriptor in members
            if descriptor.model_identity in divergent and descriptor.seed is not None
        )
        if stochastic:
            if any(seed not in FINAL_SEEDS for seed in completed_seed_set + divergent_seed_set):
                raise ArtifactError(f"{family}/{condition} contains a seed outside the locked inventory.")
            if len(set(completed_seed_set + divergent_seed_set)) != len(completed_seed_set + divergent_seed_set):
                raise ArtifactError(f"{family}/{condition} contains duplicate seed identities.")
            planned_seeds = list(FINAL_SEEDS)
            present_seed_set = sorted(set(completed_seed_set) | set(divergent_seed_set))
            missing_seed_set = sorted(set(planned_seeds) - set(present_seed_set))
            if missing_seed_set:
                raise ArtifactError(
                    f"{family}/{condition}/{model_group} is missing ordinary seeds "
                    f"{missing_seed_set}; rolling finalization fails closed."
                )
            incomplete_horizon_seed_set = sorted(set(divergent_seed_set))
            complete_horizon_seed_set = sorted(set(present_seed_set) - set(incomplete_horizon_seed_set))
        else:
            planned_seeds = ["deterministic"]
            present_seed_set = ["deterministic"] if terminal else []
            incomplete_horizon_seed_set = ["deterministic"] if divergent else []
            complete_horizon_seed_set = ["deterministic"] if completed and not divergent else []
        planned_seed_count = len(planned_seeds)
        complete_seed_set = (
            complete_horizon_seed_set == planned_seeds
            if stochastic else complete_horizon_seed_set == ["deterministic"]
        )
        rows.append(
            {
                "Model_Family": family,
                "Condition": condition,
                "Model_Group": model_group,
                "planned_trajectory_count": planned,
                "completed_trajectory_count": len(completed),
                "finite_completed_trajectory_count": len(completed),
                "divergent_trajectory_count": len(divergent),
                "terminal_trajectory_count": terminal,
                "planned_seed_count": planned_seed_count,
                "present_seed_count": len(present_seed_set),
                "complete_horizon_seed_count": len(complete_horizon_seed_set),
                "incomplete_horizon_seed_count": len(incomplete_horizon_seed_set),
                "completed_seed_count": len(complete_horizon_seed_set),
                "divergent_seed_count": len(divergent_seed_set)
                if stochastic else len(divergent),
                "planned_seeds": planned_seeds,
                "present_seeds": present_seed_set,
                "complete_horizon_seeds": complete_horizon_seed_set,
                "incomplete_horizon_seeds": incomplete_horizon_seed_set,
                "presence_coverage": float(len(present_seed_set) / planned_seed_count),
                "coverage": float(len(complete_horizon_seed_set) / planned_seed_count),
                "divergence_rate": float(len(divergent) / planned),
                "finite_trajectory_rate": float(len(completed) / planned),
                "terminal_coverage_rate": float(terminal / planned),
                "complete_seed_set": complete_seed_set,
                "exact_planned_set_finite": complete_seed_set,
                "primary_aggregate_eligible": complete_seed_set,
                "locked_aggregation_eligible": complete_seed_set,
                "planned_seed_set": json.dumps(planned_seeds),
                "completed_seed_set": json.dumps(completed_seed_set),
                "divergent_seed_set": json.dumps(divergent_seed_set),
                "divergent_seeds": divergent_seed_set,
                "completed_model_identities": json.dumps(completed),
                "divergent_model_identities": json.dumps(divergent),
                "status": (
                    "complete"
                    if complete_seed_set
                    else "incomplete_due_to_numerical_divergence"
                ),
                "complete_case_only": False,
            }
        )
    return pd.DataFrame(rows)
