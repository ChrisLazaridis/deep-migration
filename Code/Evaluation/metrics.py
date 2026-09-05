"""Canonical bilateral, World, comparable-mass, and ensemble evaluation."""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from Metrics.core import (
    DEFAULT_LOG_SURGE_THRESHOLD,
    calculate_all_results,
    calculate_comparable_mass_results,
    calculate_world_total_results,
)
from .flow import canonical_log_to_flow, FlowReconstructionError
from Scientific_Protocol.artifacts import ArtifactError

from Comparison.contracts import SURGE_THRESHOLD

from .contracts import ModelDescriptor


def _annotate(
    frame: pd.DataFrame,
    *,
    descriptor: ModelDescriptor,
    domain: str,
) -> pd.DataFrame:
    value = frame.copy()
    value.insert(0, "Metric_Domain", domain)
    value.insert(1, "Model_Family", descriptor.family)
    value.insert(2, "Condition", descriptor.condition)
    value.insert(3, "Model_Seed", descriptor.seed)
    value.insert(4, "Seed_Invariant", descriptor.seed_invariant)
    value.insert(5, "Model_Identity", descriptor.model_identity)
    value["Artifact_Kind"] = descriptor.artifact_kind
    value["Artifact_SHA256"] = descriptor.artifact_sha256
    value["Checkpoint_SHA256"] = descriptor.checkpoint_sha256
    value["Selected_Config_Hash"] = descriptor.selected_config_hash
    value["Primary_Result"] = (
        descriptor.entry.get("mathematically_equivalent_to") is None
    )
    value["Model_Group"] = (
        "deterministic_naive_baseline"
        if descriptor.family == "naive_baseline"
        else (
            "controlled_ablation"
            if descriptor.entry.get("ablation_included") is True
            else (
                "learned_principal_model"
                if descriptor.family == "fusion"
                else "learned_comparison_model"
            )
        )
    )
    return value


def calculate_model_results(
    scored: pd.DataFrame,
    descriptor: ModelDescriptor,
) -> dict[str, pd.DataFrame]:
    """Run current canonical metric functions on one frozen scored ledger."""
    if (
        SURGE_THRESHOLD != 0.35
        or DEFAULT_LOG_SURGE_THRESHOLD != SURGE_THRESHOLD
    ):
        raise ArtifactError("The locked final surge threshold is not exactly 0.35.")
    label = descriptor.slug
    prediction_columns = {f"Pred_Log_{label}", f"Pred_Flow_{label}"}
    if not prediction_columns <= set(scored):
        raise ArtifactError("Scored ledger lacks its canonical prediction columns.")
    try:
        canonical_prediction = canonical_log_to_flow(
            scored[f"Pred_Log_{label}"].to_numpy(dtype=np.float64),
            context=f"{descriptor.model_identity} evaluation",
        )
    except FlowReconstructionError as exc:
        raise ArtifactError(str(exc)) from exc
    supplied_prediction = scored[f"Pred_Flow_{label}"].to_numpy(dtype=np.float64)
    if not np.allclose(
        supplied_prediction, canonical_prediction, rtol=1e-12, atol=1e-12, equal_nan=True
    ):
        raise ArtifactError(
            f"{descriptor.model_identity}: predicted flow is not canonical log-to-flow output."
        )
    bilateral = calculate_all_results(
        scored,
        [label],
        threshold=SURGE_THRESHOLD,
        include_corridor_metrics=True,
    )
    world = calculate_world_total_results(scored, [label])
    comparable = calculate_comparable_mass_results(scored, [label])
    metrics = _annotate(
        bilateral["metrics"], descriptor=descriptor, domain="bilateral"
    )
    metrics["Surge_Threshold"] = SURGE_THRESHOLD
    world_metrics = _annotate(
        world["metrics"], descriptor=descriptor, domain="world"
    )
    comparable_metrics = _annotate(
        comparable["metrics"], descriptor=descriptor, domain="comparable_mass"
    )
    comparable_diagnostics = _annotate(
        comparable["destination_year"],
        descriptor=descriptor,
        domain="comparable_mass_destination_year",
    )
    corridor_metrics = _annotate(
        bilateral["corridor_metrics"],
        descriptor=descriptor,
        domain="bilateral_corridor",
    )
    destination_total_diagnostics = _annotate(
        bilateral["destination_total_diagnostics"],
        descriptor=descriptor,
        domain="bilateral_destination_total",
    )
    return {
        "bilateral": metrics,
        "world": world_metrics,
        "comparable": comparable_metrics,
        "comparable_diagnostics": comparable_diagnostics,
        "corridor": corridor_metrics,
        "destination_total_diagnostics": destination_total_diagnostics,
    }


def build_secondary_ensembles(
    *,
    scored_ledgers: Mapping[str, pd.DataFrame],
    descriptors: Mapping[str, ModelDescriptor],
    divergent_identities: set[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], list[dict[str, Any]]]:
    """Pointwise five-seed averages, explicitly excluded from primary results."""
    groups: dict[tuple[str, str], list[ModelDescriptor]] = {}
    for descriptor in descriptors.values():
        if descriptor.seed_invariant:
            continue
        groups.setdefault(
            (descriptor.family, descriptor.condition), []
        ).append(descriptor)
    normalized_blocks: list[pd.DataFrame] = []
    metric_ledgers: dict[str, pd.DataFrame] = {}
    inventory: list[dict[str, Any]] = []
    divergent = set(divergent_identities or ())
    keys = ["Year_Idx", "Source_Index", "Destination_Index"]
    for (family, condition), members in sorted(groups.items()):
        members = sorted(members, key=lambda value: int(value.seed))
        if [member.seed for member in members] != [101, 202, 303, 404, 505]:
            raise ArtifactError(
                f"Secondary ensemble {family}/{condition} lacks exact five seeds."
            )
        missing = [
            member.model_identity
            for member in members
            if member.model_identity not in scored_ledgers
        ]
        if missing:
            if not set(missing) <= divergent:
                raise ArtifactError(
                    "Secondary ensemble lacks a non-divergent completed constituent."
                )
            inventory.append(
                {
                    "ensemble_identity": f"secondary_ensemble:{family}:{condition}",
                    "ensemble_slug": f"secondary_ensemble__{family}__{condition}",
                    "family": family,
                    "condition": condition,
                    "ensemble_status": "not_constructed_constituent_divergence",
                    "constituent_model_identities": [
                        member.model_identity for member in members
                    ],
                    "finite_constituent_model_identities": [
                        member.model_identity for member in members if member.model_identity not in missing
                    ],
                    "divergent_constituent_model_identities": sorted(missing),
                    "constituent_checkpoint_hashes": [
                        member.checkpoint_sha256 for member in members
                    ],
                    "primary_result": False,
                    "not_used_for_selection_or_paired_comparison": True,
                }
            )
            continue
        aligned: list[pd.DataFrame] = []
        for member in members:
            frame = scored_ledgers[member.model_identity].sort_values(
                keys
            ).reset_index(drop=True)
            aligned.append(frame)
        signature_columns = [
            *keys,
            "True_Log",
            "True_Flow",
            "Per_Corridor_Eval_Eligible",
            "Mass_Truth",
            "Mass_Truth_Source",
            "Mass_Prediction_Eligible",
        ]
        if any(
            not aligned[0][signature_columns].equals(frame[signature_columns])
            for frame in aligned[1:]
        ):
            raise ArtifactError("Secondary ensemble constituents lack ledger parity.")
        log_values = np.stack(
            [
                frame[f"Pred_Log_{member.slug}"].to_numpy(dtype=np.float64)
                for frame, member in zip(aligned, members)
            ]
        )
        pred_log = log_values.mean(axis=0)
        ensemble_id = f"secondary_ensemble:{family}:{condition}"
        ensemble_slug = f"secondary_ensemble__{family}__{condition}"
        ledger = aligned[0].copy()
        first_prediction_columns = [
            column
            for column in ledger
            if column.startswith("Pred_Log_") or column.startswith("Pred_Flow_")
        ]
        ledger = ledger.drop(columns=first_prediction_columns)
        ledger[f"Pred_Log_{ensemble_slug}"] = pred_log
        try:
            ledger[f"Pred_Flow_{ensemble_slug}"] = canonical_log_to_flow(
                pred_log, context=f"secondary ensemble {ensemble_id}"
            )
        except FlowReconstructionError as exc:
            raise ArtifactError(str(exc)) from exc
        ledger["Model_Identity"] = ensemble_id
        ledger["Model_Family"] = family
        ledger["Condition"] = condition
        ledger["Model_Seed"] = None
        ledger["Seed_Invariant"] = False
        ledger["Primary_Result"] = False
        ledger["Secondary_Prediction_Ensemble"] = True
        ledger["Not_Used_For_Selection_Or_Paired_Comparison"] = True
        metric_ledgers[ensemble_id] = ledger
        normalized = ledger[
            [
                "Year_Idx",
                "Year",
                "Source_Index",
                "Destination_Index",
                f"Pred_Log_{ensemble_slug}",
                f"Pred_Flow_{ensemble_slug}",
            ]
        ].copy()
        normalized = normalized.rename(
            columns={
                f"Pred_Log_{ensemble_slug}": "Predicted_Log_Flow",
                f"Pred_Flow_{ensemble_slug}": "Predicted_Real_Flow",
            }
        )
        normalized.insert(0, "Ensemble_Identity", ensemble_id)
        normalized["Primary_Result"] = False
        normalized["Secondary_Prediction_Ensemble"] = True
        normalized_blocks.append(normalized)
        inventory.append(
            {
                "ensemble_identity": ensemble_id,
                "ensemble_slug": ensemble_slug,
                "family": family,
                "condition": condition,
                "ensemble_status": "constructed",
                "constituent_model_identities": [
                    member.model_identity for member in members
                ],
                "constituent_checkpoint_hashes": [
                    member.checkpoint_sha256 for member in members
                ],
                "primary_result": False,
                "not_used_for_selection_or_paired_comparison": True,
            }
        )
    return (
        pd.concat(normalized_blocks, ignore_index=True)
        if normalized_blocks
        else pd.DataFrame(
            columns=[
                "Ensemble_Identity",
                "Year_Idx",
                "Year",
                "Source_Index",
                "Destination_Index",
                "Predicted_Log_Flow",
                "Predicted_Real_Flow",
                "Primary_Result",
                "Secondary_Prediction_Ensemble",
            ]
        ),
        metric_ledgers,
        inventory,
    )
